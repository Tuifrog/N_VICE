// Standalone D3D12 compute PSO diagnostic. No game data, no dispatch, no cache changes.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
static void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) throw std::runtime_error(std::string(what) + " HRESULT=" + std::to_string(static_cast<unsigned long>(hr)));
}
struct Sample { HRESULT hr = E_FAIL; long long us = 0; size_t blob = 0; };
static long long micros(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}
int wmain(int argc, wchar_t** argv) {
    try {
        if (argc != 7) throw std::runtime_error("usage: pso_probe.exe seed|cached|uncached count workers adapter_index output_dir csv_path");
        const std::wstring mode = argv[1];
        if (mode != L"seed" && mode != L"cached" && mode != L"uncached") throw std::runtime_error("bad mode");
        const unsigned count = std::stoul(argv[2]), workers = std::stoul(argv[3]), adapter_index = std::stoul(argv[4]);
        if (count < 1 || count > 1024 || workers < 1 || workers > 16 || workers > count) throw std::runtime_error("count/workers out of range");
        const fs::path dir = argv[5], csv = argv[6];
        fs::create_directories(dir);
        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapters1(adapter_index, &adapter), "EnumAdapters1");
        DXGI_ADAPTER_DESC1 ad{};
        check(adapter->GetDesc1(&ad), "GetDesc1");
        if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("software adapter rejected; select a physical GPU");
        std::wcout << L"Adapter: " << ad.Description << L" vendor=" << std::hex << ad.VendorId << L" device=" << ad.DeviceId << std::dec << L"\n";
        ComPtr<ID3D12Device> device;
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        D3D12_ROOT_PARAMETER param{};
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        param.Descriptor.ShaderRegister = 0;
        param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rs{};
        rs.NumParameters = 1; rs.pParameters = &param;
        ComPtr<ID3DBlob> signature, errors;
        check(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &errors), "SerializeRootSignature");
        ComPtr<ID3D12RootSignature> root;
        check(device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(), IID_PPV_ARGS(&root)), "CreateRootSignature");
        std::vector<ComPtr<ID3DBlob>> code(count);
        std::vector<std::vector<char>> blobs(count);
        // Shader compilation and file I/O are outside the measured driver phase.
        for (unsigned i = 0; i < count; ++i) {
            std::string src = "RWByteAddressBuffer dst : register(u0); [numthreads(64,1,1)] void main(uint3 id:SV_DispatchThreadID) { uint v=id.x; v=(v^" + std::to_string(i+1) + "u)*1664525u+1013904223u; dst.Store(id.x*4u,v); }";
            errors.Reset();
            check(D3DCompile(src.data(), src.size(), nullptr, nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code[i], &errors), "D3DCompile");
            if (mode == L"cached") {
                std::ifstream in(dir / (std::to_string(i)+".blob"), std::ios::binary | std::ios::ate);
                if (!in) throw std::runtime_error("missing seed blob");
                const auto len = in.tellg();
                if (len <= 0 || len > 64LL*1024*1024) throw std::runtime_error("invalid blob size");
                blobs[i].resize(static_cast<size_t>(len)); in.seekg(0);
                if (!in.read(blobs[i].data(), static_cast<std::streamsize>(blobs[i].size()))) throw std::runtime_error("blob read failed");
            }
        }
        std::vector<Sample> samples(count);
        std::vector<ComPtr<ID3D12PipelineState>> states(count);
        std::atomic<unsigned> next{0};
        // Threads wait for the start signal. jthread guarantees joining on exceptions.
        std::atomic<bool> go{false};
        std::vector<std::jthread> pool;
        pool.reserve(workers);
        auto task = [&](std::stop_token stop) {
            while (!go.load(std::memory_order_acquire)) { if (stop.stop_requested()) return; std::this_thread::yield(); }
            for (;;) {
                const unsigned i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) return;
                D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
                desc.pRootSignature = root.Get();
                desc.CS = {code[i]->GetBufferPointer(), code[i]->GetBufferSize()};
                if (!blobs[i].empty()) desc.CachedPSO = {blobs[i].data(), blobs[i].size()};
                const auto start = Clock::now();
                const auto hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&states[i]));
                samples[i] = {hr, micros(start), blobs[i].size()};
            }
        };
        for (unsigned i=0;i<workers;++i) pool.emplace_back(task);
        const auto start = Clock::now(); go.store(true, std::memory_order_release);
        for (auto& t:pool) t.join();
        const auto wall_us = micros(start);
        unsigned failed = 0;
        std::vector<long long> times;
        for (unsigned i=0;i<count;++i) {
            if (FAILED(samples[i].hr)) { ++failed; continue; }
            times.push_back(samples[i].us);
            if (mode == L"seed") {
                ComPtr<ID3DBlob> blob;
                check(states[i]->GetCachedBlob(&blob), "GetCachedBlob");
                if (!blob || !blob->GetBufferSize()) throw std::runtime_error("empty seed blob");
                std::ofstream out(dir / (std::to_string(i)+".blob"), std::ios::binary | std::ios::trunc);
                if (!out.write(static_cast<const char*>(blob->GetBufferPointer()), static_cast<std::streamsize>(blob->GetBufferSize()))) throw std::runtime_error("blob write failed");
            }
        }
        std::ofstream out(csv, std::ios::trunc);
        if (!out) throw std::runtime_error("CSV open failed");
        out << "mode,workers,adapter,vendor,device,index,hresult,driver_us,blob_bytes,wall_us\n";
        const std::string mode8(mode.begin(), mode.end());
        for (unsigned i=0;i<count;++i) out << mode8 << ',' << workers << ',' << adapter_index << ',' << ad.VendorId << ',' << ad.DeviceId << ',' << i << ',' << static_cast<unsigned long>(samples[i].hr) << ',' << samples[i].us << ',' << samples[i].blob << ',' << wall_us << '\n';
        out.flush(); if (!out) throw std::runtime_error("CSV write failed");
        std::sort(times.begin(),times.end());
        auto pct = [&](size_t p) { return times.empty() ? 0LL : times[(times.size()*p+99)/100-1]; };
        std::cout << "mode=" << mode8 << " workers=" << workers << " count=" << count << " failed=" << failed << " wall_us=" << wall_us << " p50_us=" << pct(50) << " p95_us=" << pct(95) << " p99_us=" << pct(99) << " max_us=" << pct(100) << '\n';
        return failed ? 2 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
