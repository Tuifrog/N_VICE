//! Synthetic readback for the validated fixtures emitted by readback_kernels.
//! Use a fresh directory populated by the shader test for this same build.
#[cfg(windows)]
use windows::{
    Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_12_0, Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[cfg(not(windows))]
fn main() {
    eprintln!("D3D12 required");
}

#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::path::PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("pass the kernel directory")?,
    );
    let kernel = std::fs::read(folder.join("sparse64.dxil"))?;
    let got = check(&kernel, &[u64::MAX; 4], false)?;
    // Expected binary16 results: 1, 1, 3, 32, 32, 64, 0, 2.
    // Preserve the upper half only where lane zero participates.
    let expected = [
        0x00003c00_5a5a3c00, 0x00005000_5a5a4200,
        0x5a5a5400_00005000, 0x00004000_5a5a0000,
    ];
    assert_eq!(got, expected, "sparse FP16 Wave64 readback");
    println!("Wave64: all eight FP16 readbacks match (including per-node rounding)");
    Ok(())
}

#[cfg(windows)]
fn check(code: &[u8], initial: &[u64; 4], pages: bool) -> windows::core::Result<[u64; 4]> {
    use std::mem::ManuallyDrop;
    // SAFETY: the root table describes one 32-byte raw UAV. All command
    // objects and buffers remain owned until the queue fence completes.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        let device = device.unwrap();
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
        let alloc: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            RegisterSpace: 1,
            ..Default::default()
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        Num32BitValues: 16,
                        ..Default::default()
                    },
                },
                ..Default::default()
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ..Default::default()
            },
        ];
        let paged_params = [
            params[0],
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 254,
                        RegisterSpace: 1,
                    },
                },
                ..Default::default()
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR {
                        ShaderRegister: 253,
                        RegisterSpace: 1,
                    },
                },
                ..Default::default()
            },
        ];
        let desc = if pages {
            D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 3,
                pParameters: paged_params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            }
        } else {
            D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 2,
                pParameters: params.as_ptr(),
                ..Default::default()
            }
        };
        let mut blob = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()),
        )?;
        let mut pipeline = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let state: windows::core::Result<ID3D12PipelineState> =
            device.CreateComputePipelineState(&pipeline);
        ManuallyDrop::drop(&mut pipeline.pRootSignature);
        let state = state?;
        let buffer = |kind, initial, flags| -> windows::core::Result<ID3D12Resource> {
            let mut r = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial,
                None,
                &mut r,
            )?;
            Ok(r.unwrap())
        };
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let data = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let readback = buffer(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let mut ptr = std::ptr::null_mut();
        let directory = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let faults = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        directory.Map(0, None, Some(&mut ptr))?;
        // Synthetic guest page 0 lives at heap index 1, offset 0.
        ptr.cast::<u64>().write(1);
        directory.Unmap(0, None);
        upload.Map(0, None, Some(&mut ptr))?;
        std::ptr::copy_nonoverlapping(initial.as_ptr(), ptr.cast(), 4);
        upload.Unmap(0, None);
        list.CopyBufferRegion(&data, 0, &upload, 0, 32);
        let transition = |before, after| {
            let mut barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(data.clone())),
                        Subresource: 0,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            list.ResourceBarrier(std::slice::from_ref(&barrier));
            ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
        };
        transition(
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 8,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let mut cpu = heap.GetCPUDescriptorHandleForHeapStart();
        if pages {
            device.CreateUnorderedAccessView(None, None, Some(&uav), cpu);
            cpu.ptr += device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
        }
        device.CreateUnorderedAccessView(&data, None, Some(&uav), cpu);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&state);
        list.SetComputeRoot32BitConstants(0, 16, [0u32; 16].as_ptr().cast(), 0);
        if pages {
            list.SetComputeRootShaderResourceView(1, directory.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, faults.GetGPUVirtualAddress());
        } else {
            list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        }
        list.Dispatch(1, 1, 1);
        transition(
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        list.CopyBufferRegion(&readback, 0, &data, 0, 32);
        list.Close()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        queue.Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())?;
        device.GetDeviceRemovedReason()?;
        assert_eq!(fence.GetCompletedValue(), 1);
        readback.Map(0, None, Some(&mut ptr))?;
        let mut result = [0u64; 4];
        std::ptr::copy_nonoverlapping(ptr.cast(), result.as_mut_ptr(), 4);
        readback.Unmap(0, None);
        Ok(result)
    }
}
