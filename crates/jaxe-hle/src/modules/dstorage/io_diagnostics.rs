//! Bounded aggregate I/O diagnostics. No file names, offsets or payloads are logged.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const N: usize = 8;
struct Histogram {
    counts: [AtomicU64; N],
}
impl Histogram {
    const fn new() -> Self {
        Self { counts: [const { AtomicU64::new(0) }; N] }
    }
    fn add(&self, value: u64, bounds: &[u64; N - 1]) {
        let i = bounds.iter().position(|&bound| value <= bound).unwrap_or(N - 1);
        self.counts[i].fetch_add(1, Relaxed);
    }
    fn snapshot(&self) -> [u64; N] {
        self.counts.each_ref().map(|v| v.load(Relaxed))
    }
}
const SIZE: [u64; N - 1] = [4096,16384,65536,131072,262144,1048576,4194304];
const TIME: [u64; N - 1] = [100,1000,5000,10000,50000,100000,250000];
static FILE_SIZES: Histogram = Histogram::new();
static TEXTURE_SIZES: Histogram = Histogram::new();
static QUEUE_LATENCY: Histogram = Histogram::new();
static IO_LATENCY: Histogram = Histogram::new();
static FORWARD_GAPS: Histogram = Histogram::new();
static BACKWARD_DISTANCE: Histogram = Histogram::new();
static JOBS: AtomicU64 = AtomicU64::new(0);
static FILE_READS: AtomicU64 = AtomicU64::new(0);
static TEXTURE_READS: AtomicU64 = AtomicU64::new(0);
static HINT_READS: AtomicU64 = AtomicU64::new(0);
static ELIGIBLE: AtomicU64 = AtomicU64::new(0);
static NON_BC_HINTS: AtomicU64 = AtomicU64::new(0);
static IO_ACTIVE: AtomicU64 = AtomicU64::new(0);
static IO_PEAK: AtomicU64 = AtomicU64::new(0);
static IO_CALLS: AtomicU64 = AtomicU64::new(0);
static IO_ERRORS: AtomicU64 = AtomicU64::new(0);
static QUEUE_MAX: AtomicU64 = AtomicU64::new(0);
static QUEUE_TOTAL: AtomicU64 = AtomicU64::new(0);
static PLAN: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Plan {
    Disabled, Ineligible, TooLarge, InvalidRange, EmptyLane,
    CompletionBoundary, DifferentSource, NeighborIneligible,
    Backward, Gap, NeighborTooLarge, Planned, Other,
}
pub(super) fn plan(value: Plan) {
    PLAN[value as usize].fetch_add(1, Relaxed);
}
/// Offset-distance observation for the immediate comparable queued neighbor.
/// A negative/backward offset is not treated as a positive gap.
pub(super) fn distance(offset: u64, size: u64, next: u64) {
    if next < offset {
        BACKWARD_DISTANCE.add(offset - next, &SIZE);
    } else if let Some(end) = offset.checked_add(size) {
        FORWARD_GAPS.add(next.saturating_sub(end), &SIZE);
    }
}
pub(super) fn queue(us: u64) {
    JOBS.fetch_add(1, Relaxed);
    QUEUE_TOTAL.fetch_add(us, Relaxed);
    QUEUE_MAX.fetch_max(us, Relaxed);
    QUEUE_LATENCY.add(us, &TIME);
}
pub(super) fn source(texture: bool, bytes: u64, hint: bool, eligible: bool) {
    if eligible { ELIGIBLE.fetch_add(1, Relaxed); }
    if !texture && hint { NON_BC_HINTS.fetch_add(1, Relaxed); }
    FILE_READS.fetch_add(1, Relaxed);
    FILE_SIZES.add(bytes, &SIZE);
    if texture {
        TEXTURE_READS.fetch_add(1, Relaxed);
        TEXTURE_SIZES.add(bytes, &SIZE);
        if hint { HINT_READS.fetch_add(1, Relaxed); }
    }
}
// A full-range read closure may execute more than one OS read. Counts
// measure concurrent logical read calls, not physical disk queue depth.
pub(super) struct ReadGuard { start: Instant }
impl ReadGuard {
    pub(super) fn new() -> Self {
        let active = IO_ACTIVE.fetch_add(1, Relaxed) + 1;
        IO_PEAK.fetch_max(active, Relaxed);
        IO_CALLS.fetch_add(1, Relaxed);
        Self { start: Instant::now() }
    }
    pub(super) fn result(&self, ok: bool) {
        if !ok { IO_ERRORS.fetch_add(1, Relaxed); }
    }
}
impl Drop for ReadGuard {
    fn drop(&mut self) {
        let us = self.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        IO_LATENCY.add(us, &TIME);
        IO_ACTIVE.fetch_sub(1, Relaxed);
    }
}
pub(super) fn report() {
    let p = PLAN.each_ref().map(|v| v.load(Relaxed));
    tracing::info!(
        jobs_total = JOBS.load(Relaxed),
        queue_us_total = QUEUE_TOTAL.load(Relaxed),
        queue_us_max = QUEUE_MAX.load(Relaxed),
        queue_us_bins = ?QUEUE_LATENCY.snapshot(),
        file_requests = FILE_READS.load(Relaxed),
        bc_file_requests = TEXTURE_READS.load(Relaxed),
        bc_hint_reads = HINT_READS.load(Relaxed),
        coalescing_eligible_file_requests = ELIGIBLE.load(Relaxed),
        non_bc_hint_reads = NON_BC_HINTS.load(Relaxed),
        file_size_bins = ?FILE_SIZES.snapshot(),
        bc_size_bins = ?TEXTURE_SIZES.snapshot(),
        forward_gap_bins = ?FORWARD_GAPS.snapshot(),
        backward_distance_bins = ?BACKWARD_DISTANCE.snapshot(),
        read_calls = IO_CALLS.load(Relaxed),
        read_active = IO_ACTIVE.load(Relaxed),
        read_peak = IO_PEAK.load(Relaxed),
        read_errors = IO_ERRORS.load(Relaxed),
        read_us_bins = ?IO_LATENCY.snapshot(),
        disabled = p[0], ineligible = p[1], too_large = p[2],
        invalid_range = p[3], empty_lane = p[4], completion_boundary = p[5],
        different_source = p[6], neighbor_ineligible = p[7],
        backward = p[8], gap = p[9], neighbor_too_large = p[10],
        planned = p[11], other = p[12],
        "JAXE_OPT_IO_DIAGNOSTICS"
    );
}
#[cfg(test)]
mod opt_io_diagnostics_tests {
    use super::*;
    #[test]
    fn bins_include_upper_bound_and_overflow() {
        let h = Histogram::new();
        for n in [0,4096,4097,16384,16385,65536,65537,131072,131073,
                  262144,262145,1048576,1048577,4194304,4194305,u64::MAX] {
            h.add(n, &SIZE);
        }
        assert_eq!(h.snapshot(), [2; N]);
    }
}
