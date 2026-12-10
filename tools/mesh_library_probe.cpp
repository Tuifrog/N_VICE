// Standalone D3D12 Mesh PSO benchmark. No dispatch, no access to app caches.
#include <windows.h>
#include <d3d12.h>
#include <d3dcommon.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
using Microsoft::WRL::ComPtr;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static long long us(Clock::time_point t) {return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();}
static void check(HRESULT h,const char* msg) {if(FAILED(h)) throw std::runtime_error(std::string(msg)+" HRESULT="+std::to_string(static_cast<unsigned long>(h)));}
static std::vector<char> read(const fs::path& p) {
    std::ifstream f(p,std::ios::binary|std::ios::ate); if(!f) throw std::runtime_error("file open failed");
    auto n=f.tellg(); if(n<=0||n>512LL*1024*1024) throw std::runtime_error("invalid file length");
    std::vector<char> b(static_cast<size_t>(n)); f.seekg(0); if(!f.read(b.data(),static_cast<std::streamsize>(b.size()))) throw std::runtime_error("read failed"); return b;
}
static void write(const fs::path& p,const void* data,size_t size) {
    std::ofstream f(p,std::ios::binary|std::ios::trunc); if(!f.write(static_cast<const char*>(data),static_cast<std::streamsize>(size))) throw std::runtime_error("write failed");
}
template<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Tag,typename T> struct alignas(void*) Sub { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type=Tag; T value{}; };
struct Stream {
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,ID3D12RootSignature*> root;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,D3D12_SHADER_BYTECODE> ms;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,D3D12_SHADER_BYTECODE> ps;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,D3D12_BLEND_DESC> blend;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,D3D12_RASTERIZER_DESC> raster;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,D3D12_DEPTH_STENCIL_DESC> depth;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,UINT> mask;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,D3D12_RT_FORMAT_ARRAY> rtv;
    Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,DXGI_SAMPLE_DESC> sample;
};
struct Cached { Stream stream; Sub<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,D3D12_CACHED_PIPELINE_STATE> cached; };
int wmain(int argc,wchar_t** argv) {
 try {
    if(argc!=6) throw std::runtime_error("usage: mesh_library_probe seed|library|cached|uncached count adapter dir csv");
    std::wstring mode=argv[1]; unsigned count=std::stoul(argv[2]), ai=std::stoul(argv[3]); fs::path dir=argv[4];
    if(count<1||count>256|| (mode!=L"seed"&&mode!=L"library"&&mode!=L"cached"&&mode!=L"uncached")) throw std::runtime_error("invalid arguments");
    ComPtr<IDXGIFactory4> factory; check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"factory");
    ComPtr<IDXGIAdapter1> adapter; check(factory->EnumAdapters1(ai,&adapter),"adapter");
    DXGI_ADAPTER_DESC1 ad{}; check(adapter->GetDesc1(&ad),"adapter desc");
    if(ad.Flags&DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("software GPU not supported");
    std::wcout<<L"Adapter: "<<ad.Description<<L"\n";
    ComPtr<ID3D12Device2> device; check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)),"device");
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 opts{}; check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7,&opts,sizeof(opts)),"mesh feature");
    if(opts.MeshShaderTier==D3D12_MESH_SHADER_TIER_NOT_SUPPORTED) throw std::runtime_error("mesh shader not supported");
    D3D12_FEATURE_DATA_SHADER_CACHE caps{}; check(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_CACHE,&caps,sizeof(caps)),"cache feature");
    if(!(caps.SupportFlags&D3D12_SHADER_CACHE_SUPPORT_LIBRARY)) throw std::runtime_error("pipeline library not supported");
    if(!(caps.SupportFlags&D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO)) throw std::runtime_error("individual PSO blobs not supported");
    D3D12_ROOT_SIGNATURE_DESC rd{}; ComPtr<ID3DBlob> sig,err;
    check(D3D12SerializeRootSignature(&rd,D3D_ROOT_SIGNATURE_VERSION_1,&sig,&err),"root serialize");
    ComPtr<ID3D12RootSignature> root; check(device->CreateRootSignature(0,sig->GetBufferPointer(),sig->GetBufferSize(),IID_PPV_ARGS(&root)),"root");
    auto pixel=read(dir/L"pixel.dxil"); std::vector<std::vector<char>> meshes(count), blobs(count);
    for(unsigned i=0;i<count;i++){meshes[i]=read(dir/(std::to_wstring(i)+L".dxil"));if(mode==L"cached")blobs[i]=read(dir/(std::to_wstring(i)+L".blob"));}
    // D3D12 can borrow serialized library bytes for its lifetime; declare before the COM object.
    std::vector<char> library_bytes; ComPtr<ID3D12PipelineLibrary1> lib; long long library_open_us=0;
    if(mode==L"seed"||mode==L"library") {
        if(mode==L"library")library_bytes=read(dir/L"library.bin");
        auto t=Clock::now();check(device->CreatePipelineLibrary(library_bytes.empty()?nullptr:library_bytes.data(),library_bytes.size(),IID_PPV_ARGS(&lib)),"CreatePipelineLibrary");library_open_us=us(t);
    }
    std::ofstream csv(fs::path(argv[5]),std::ios::trunc);if(!csv)throw std::runtime_error("CSV open failed");
    csv<<"index,mode,driver_us,hresult,mesh_dxil_bytes,blob_bytes,library_open_us\n";
    unsigned failures=0;std::vector<long long> times;
    std::vector<ComPtr<ID3D12PipelineState>> states(count);
    for(unsigned i=0;i<count;i++) {
        Stream s{};s.root.value=root.Get();s.ms.value={meshes[i].data(),meshes[i].size()};s.ps.value={pixel.data(),pixel.size()};
        D3D12_RENDER_TARGET_BLEND_DESC target{};target.SrcBlend=D3D12_BLEND_ONE;target.DestBlend=D3D12_BLEND_ZERO;target.BlendOp=D3D12_BLEND_OP_ADD;target.SrcBlendAlpha=D3D12_BLEND_ONE;target.DestBlendAlpha=D3D12_BLEND_ZERO;target.BlendOpAlpha=D3D12_BLEND_OP_ADD;target.LogicOp=D3D12_LOGIC_OP_NOOP;target.RenderTargetWriteMask=D3D12_COLOR_WRITE_ENABLE_ALL;
        for(auto& rt:s.blend.value.RenderTarget)rt=target;
        s.raster.value.FillMode=D3D12_FILL_MODE_SOLID;s.raster.value.CullMode=D3D12_CULL_MODE_NONE;s.raster.value.DepthClipEnable=TRUE;
        s.depth.value.DepthWriteMask=D3D12_DEPTH_WRITE_MASK_ZERO;s.depth.value.DepthFunc=D3D12_COMPARISON_FUNC_ALWAYS;
        D3D12_DEPTH_STENCILOP_DESC face{D3D12_STENCIL_OP_KEEP,D3D12_STENCIL_OP_KEEP,D3D12_STENCIL_OP_KEEP,D3D12_COMPARISON_FUNC_ALWAYS};s.depth.value.FrontFace=face;s.depth.value.BackFace=face;
        s.mask.value=~0u;s.topology.value=D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;s.rtv.value.NumRenderTargets=1;s.rtv.value.RTFormats[0]=DXGI_FORMAT_R8G8B8A8_UNORM;s.sample.value={1,0};
        D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(s),&s};Cached cached{};
        if(mode==L"cached"){cached.stream=s;cached.cached.value={blobs[i].data(),blobs[i].size()};desc={sizeof(cached),&cached};}
        auto key=std::to_wstring(i);auto t=Clock::now();HRESULT hr;
        if(mode==L"library")hr=lib->LoadPipeline(key.c_str(),&desc,IID_PPV_ARGS(&states[i]));else hr=device->CreatePipelineState(&desc,IID_PPV_ARGS(&states[i]));
        auto elapsed=us(t);csv<<i<<','<<std::string(mode.begin(),mode.end())<<','<<elapsed<<','<<static_cast<unsigned long>(hr)<<','<<meshes[i].size()<<','<<blobs[i].size()<<','<<library_open_us<<'\n';
        if(FAILED(hr)){++failures;continue;}times.push_back(elapsed);
        if(mode==L"seed"){check(lib->StorePipeline(key.c_str(),states[i].Get()),"StorePipeline");ComPtr<ID3DBlob> blob;check(states[i]->GetCachedBlob(&blob),"GetCachedBlob");write(dir/(key+L".blob"),blob->GetBufferPointer(),blob->GetBufferSize());}
    }
    if(mode==L"seed"&&!failures){auto n=lib->GetSerializedSize();if(!n||n>512ULL*1024*1024)throw std::runtime_error("invalid serialized size");std::vector<char> out(n);auto t=Clock::now();check(lib->Serialize(out.data(),out.size()),"Serialize");std::cout<<"serialize_us="<<us(t)<<" bytes="<<n<<'\n';write(dir/L"library.bin",out.data(),out.size());}
    csv.flush();if(!csv)throw std::runtime_error("CSV write failed");std::sort(times.begin(),times.end());auto pct=[&](size_t p){return times.empty()?0LL:times[(times.size()*p+99)/100-1];};
    std::cout<<"count="<<count<<" failures="<<failures<<" p50_us="<<pct(50)<<" p95_us="<<pct(95)<<" max_us="<<pct(100)<<" library_open_us="<<library_open_us<<'\n';return failures?2:0;
 } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
