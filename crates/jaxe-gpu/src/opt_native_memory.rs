//! Observational native GPU memory telemetry. The DXGI/accounting difference
//! is NOT a pool and cannot be attributed exactly to individual D3D12 objects.
//! Counts and logical buffer footprints are separate from resident bytes.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::DXGI_SWAP_CHAIN_DESC1;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("N_VICE_NATIVE_MEMORY_PROFILE").as_deref(), Ok("0")))
}

// Successful creation events only; NOT live object counts or actual bytes.
static DESC_HEAPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static DESC_SLOTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static QUERY_HEAPS: AtomicU64 = AtomicU64::new(0);
static QUERY_SLOTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn descriptor(kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32, visible: bool) {
    if !enabled() { return; }
    let i = if visible && kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV { 0 }
        else if visible && kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER { 1 }
        else if visible { 2 } else { 3 };
    DESC_HEAPS[i].fetch_add(1, Relaxed);
    DESC_SLOTS[i].fetch_add(u64::from(count), Relaxed);
}

pub(crate) fn query(count: u32) {
    if enabled() {
        QUERY_HEAPS.fetch_add(1, Relaxed);
        QUERY_SLOTS.fetch_add(u64::from(count), Relaxed);
    }
}

// Existing DXGI observations at creation boundaries. Other threads and
// deferred driver allocations may contribute to the change; no subtraction
// from the residual or attribution of the difference to a single feature.
pub(crate) fn event(when: &str, own: [u64; 4], shared: [u64; 4]) {
    if !enabled() { return; }
    tracing::info!(phase = when, thread = ?std::thread::current().id(),
        frame = crate::frame::current(), local_used = own[1], local_budget = own[0],
        nonlocal_used = shared[1], nonlocal_budget = shared[0], "N_VICE_NATIVE_MEMORY_EVENT");
}

fn logical_swap_bytes(width: u32, height: u32, buffers: u32, format: i32) -> Option<u64> {
    // Only explicitly known, uncompressed present formats; no guessed layout.
    let bpp = match format { 10 => 8u64, 24 | 28 | 29 | 87 | 88 | 91 | 93 => 4, _ => return None };
    u64::from(width).checked_mul(u64::from(height))?.checked_mul(u64::from(buffers))?.checked_mul(bpp)
}

pub(crate) fn swap(desc: &DXGI_SWAP_CHAIN_DESC1, frame: u64) {
    if !enabled() { return; }
    let logical = logical_swap_bytes(desc.Width, desc.Height, desc.BufferCount, desc.Format.0);
    tracing::info!(frame, width=desc.Width, height=desc.Height, buffers=desc.BufferCount,
        format=desc.Format.0, logical_available=logical.is_some(), logical_bytes=logical.unwrap_or(0),
        "N_VICE_NATIVE_SWAP_LAYOUT");
}

fn residual(used: u64, accounted: u64) -> (u64, u64) {
    (used.saturating_sub(accounted), accounted.saturating_sub(used))
}

pub(crate) fn sample(groups: Option<[[u64;4];2]>, accounted: u64, pipelines: [u64;4], sample_ms: u64) {
    if !enabled() { return; }
    let [own, shared] = groups.unwrap_or_default();
    let (unattributed, account_excess) = if groups.is_some() { residual(own[1], accounted) } else { (0,0) };
    let target = if groups.is_some() { crate::cardmem::diagnostic_target(own[0]) } else { 0 };
    tracing::info!(sample_ms, dxgi_available=groups.is_some(), local_used=own[1], local_budget=own[0],
        nonlocal_used=shared[1], accounted_card=accounted, unattributed_local=unattributed,
        accounted_over_local=account_excess, policy_target=target,
        over_policy_target=if groups.is_some() { own[1].saturating_sub(target) } else { 0 },
        retained_graphics= pipelines[0], retained_compute=pipelines[1], released_warm_total=pipelines[2],
        pending=pipelines[3], view_heaps_created=DESC_HEAPS[0].load(Relaxed),
        view_slots_created=DESC_SLOTS[0].load(Relaxed), sampler_heaps_created=DESC_HEAPS[1].load(Relaxed),
        sampler_slots_created=DESC_SLOTS[1].load(Relaxed), other_visible_heaps_created=DESC_HEAPS[2].load(Relaxed),
        other_visible_slots_created=DESC_SLOTS[2].load(Relaxed), cpu_heaps_created=DESC_HEAPS[3].load(Relaxed),
        cpu_slots_created=DESC_SLOTS[3].load(Relaxed), query_heaps_created=QUERY_HEAPS.load(Relaxed),
        query_slots_created=QUERY_SLOTS.load(Relaxed), "N_VICE_NATIVE_MEMORY_SAMPLE");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn residual_is_not_negative() { assert_eq!(residual(120,100),(20,0)); assert_eq!(residual(100,120),(0,20)); }
    #[test] fn logical_sizes() { assert_eq!(logical_swap_bytes(1920,1080,3,28),Some(24_883_200)); assert_eq!(logical_swap_bytes(1,1,1,0),None); assert_eq!(logical_swap_bytes(u32::MAX,u32::MAX,3,10),None); }
}
