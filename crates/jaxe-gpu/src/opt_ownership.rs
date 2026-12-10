//! Read-only memory attribution. No page contents are inspected or modified.
//! VM classifications are address-space extents, not unique physical bytes.
//! A mapped section can have several aliases. Snapshots are not atomic.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const INTERVAL_MS: u64 = 30_000;
const MAX_REGIONS: u64 = 262_144;
static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
static RUNNING: AtomicBool = AtomicBool::new(false);

struct Running;
impl Drop for Running {
    fn drop(&mut self) { RUNNING.store(false, Ordering::Release); }
}

fn intersection(a: u64, b: u64, c: u64, d: u64) -> u64 {
    b.min(d).saturating_sub(a.max(c))
}

pub(crate) fn schedule(sample_ms: u64) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| !matches!(std::env::var("JAXE_OPT_OWNERSHIP_LOG").as_deref(), Ok("0"))) {
        return;
    }
    let last = LAST.load(Ordering::Relaxed);
    if last != u64::MAX && sample_ms.saturating_sub(last) < INTERVAL_MS { return; }
    if RUNNING.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_err() { return; }
    LAST.store(sample_ms, Ordering::Relaxed);
    if let Err(error) = std::thread::Builder::new().name("opt-memory-account".into()).spawn(move || {
        let _running = Running;
        sample(sample_ms);
    }) {
        RUNNING.store(false, Ordering::Release);
        tracing::warn!(%error, "JAXE_OPT_OWNERSHIP_WORKER_FAILED");
    }
}

fn sample(sample_ms: u64) {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE,
        MEM_PRIVATE, MEM_MAPPED, MEM_IMAGE,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    let start = Instant::now();
    let (arena_base, arena_size) = crate::pager::opt_arena();
    let arena_end = arena_base.saturating_add(arena_size);
    let pager = crate::pager::opt_ownership();
    let p = pager.unwrap_or_default();
    tracing::info!(sample_ms, available = pager.is_some(),
        cpu_block_commit = p[0], gpu_block_commit = p[1],
        cpu_block_reserved = p[2], gpu_block_reserved = p[3],
        cpu_small_commit = p[4], gpu_small_commit = p[5],
        cpu_small_used = p[6], gpu_small_used = p[7],
        resting_commit = p[8], pager_counted = p[9],
        pager_commit_accounted = crate::pager::opt_committed_bytes(),
        arena_reserved = arena_size, "JAXE_OPT_PAGER_OWNERSHIP");

    let mut system: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    unsafe { GetSystemInfo(&mut system) };
    let mut at = system.lpMinimumApplicationAddress as u64;
    let end = (system.lpMaximumApplicationAddress as u64).saturating_add(1);
    let mut committed = [0u64; 4];
    let mut arena = [0u64; 4];
    let (mut reserved, mut arena_reserved, mut regions) = (0u64, 0u64, 0u64);
    let mut largest_private = 0u64;
    let mut reason = "complete";
    while at < end {
        if regions >= MAX_REGIONS || start.elapsed() >= Duration::from_secs(2) {
            reason = "bounded";
            break;
        }
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) };
        if n == 0 { reason = "query_failed"; break; }
        let next = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64).min(end);
        if next <= at { reason = "no_progress"; break; }
        let len = next - at;
        let in_arena = intersection(at, next, arena_base, arena_end);
        if info.State == MEM_COMMIT {
            let k = match info.Type { MEM_PRIVATE => 0, MEM_MAPPED => 1, MEM_IMAGE => 2, _ => 3 };
            committed[k] += len;
            arena[k] += in_arena;
            if k == 0 { largest_private = largest_private.max(len); }
        } else if info.State == MEM_RESERVE {
            reserved += len;
            arena_reserved += in_arena;
        }
        at = next;
        regions += 1;
    }
    // A complete walk can still race with allocation changes. These totals
    // must not be added to DXGI usage or compared as physical copies.
    tracing::info!(sample_ms, complete = at == end, reason, regions,
        elapsed_ms = start.elapsed().as_millis() as u64,
        vm_private_commit = committed[0], vm_mapped_commit = committed[1],
        vm_image_commit = committed[2], vm_other_commit = committed[3],
        vm_reserved = reserved, largest_private_region = largest_private,
        arena_private_commit = arena[0], arena_mapped_commit = arena[1],
        arena_image_commit = arena[2], arena_other_commit = arena[3],
        arena_reserved_uncommitted = arena_reserved, "JAXE_OPT_VM_OWNERSHIP");
}

#[cfg(test)]
mod opt_ownership_tests {
    use super::intersection;

    #[test]
    fn overlap_is_clipped_and_disjoint_is_zero() {
        assert_eq!(intersection(0, 20, 10, 30), 10);
        assert_eq!(intersection(10, 20, 0, 30), 10);
        assert_eq!(intersection(0, 10, 10, 20), 0);
        assert_eq!(intersection(50, 100, 0, 20), 0);
        assert_eq!(intersection(0, u64::MAX, 1, 2), 1);
        assert_eq!(intersection(0, 100, 25, 25), 0);
    }
}
