//! Low-overhead timing of frame origin and event waits.
//! These are CPU-side timings, not GPU execution times or present intervals.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

// An opt-in, bounded final wait. Never changes the event clock, token or
// timeout semantics, and never raises process or thread priority.
const PRECISION_GUARD: Duration = Duration::from_micros(250);
const PRECISION_MIN: Duration = Duration::from_millis(2);

fn precision_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("JAXE_OPT_PRECISE_FRAME_WAIT").as_deref() == Ok("1"))
}

fn sleep_prefix(wait: Duration, precise: bool) -> Duration {
    if precise && wait >= PRECISION_MIN {
        wait.saturating_sub(PRECISION_GUARD)
    } else {
        wait
    }
}

// Only for non-timeout event waits. The clock already computes an absolute
// next tick; use an elapsed duration here to avoid drift inside this wait.
pub(crate) fn sleep_event(wait: Duration) {
    let prefix = sleep_prefix(wait, precision_enabled());
    if prefix == wait {
        std::thread::sleep(wait);
        return;
    }
    let start = Instant::now();
    std::thread::sleep(prefix);
    // Do not spin after an oversleep. Bound active waiting even if the
    // scheduler preempts the thread. No GPU operation is reordered.
    let spin_start = Instant::now();
    while start.elapsed() < wait && spin_start.elapsed() < PRECISION_GUARD {
        std::hint::spin_loop();
    }
    // In the unlikely event of an early wake, still honor the event deadline.
    let remaining = wait.saturating_sub(start.elapsed());
    if !remaining.is_zero() {
        std::thread::sleep(remaining);
    }
}


static START: OnceLock<Instant> = OnceLock::new();
static LAST_ORIGIN: AtomicU64 = AtomicU64::new(0);
static LAST_REPORT: AtomicU64 = AtomicU64::new(0);
// Bounds in microseconds, including the upper bound.
const LIMITS: [u64; 8] = [16_667, 22_222, 33_333, 50_000, 100_000, 250_000, 1_000_000, u64::MAX];
static ORIGINS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static INTERVAL_MAX: AtomicU64 = AtomicU64::new(0);
static WAIT_N: AtomicU64 = AtomicU64::new(0);
static WAIT_PLANNED: AtomicU64 = AtomicU64::new(0);
static WAIT_ACTUAL: AtomicU64 = AtomicU64::new(0);
static WAIT_MAX: AtomicU64 = AtomicU64::new(0);
static OVERSLEEP_MAX: AtomicU64 = AtomicU64::new(0);

// Per event kind: origin, vblank, flip, other.
static EVENT_N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENT_PLANNED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENT_ACTUAL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENT_OVERSLEEP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENT_TIMEOUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EVENT_CATCH_UP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENT_N: AtomicU64 = AtomicU64::new(0);
static PRESENT_TOTAL: AtomicU64 = AtomicU64::new(0);
static PRESENT_MAX: AtomicU64 = AtomicU64::new(0);
static PRESENT_HIST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// CPU time in the existing presentation path, including integration hooks.
/// Not GPU execution, display scanout, or an indication of a successful flip.
pub(crate) fn present(elapsed: Duration) {
    if !enabled() { return; }
    let value = us(elapsed);
    PRESENT_N.fetch_add(1, Relaxed);
    PRESENT_TOTAL.fetch_add(value, Relaxed);
    PRESENT_MAX.fetch_max(value, Relaxed);
    PRESENT_HIST[bucket(value)].fetch_add(1, Relaxed);
}

fn drain<const N: usize>(values: &[AtomicU64; N]) -> [u64; N] {
    values.each_ref().map(|v| v.swap(0, Relaxed))
}

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("JAXE_OPT_FRAME_TIMING").as_deref() != Ok("0"))
}

fn us(d: Duration) -> u64 {
    d.as_micros().min(u128::from(u64::MAX)) as u64
}

fn bucket(value: u64) -> usize {
    LIMITS.partition_point(|&limit| limit < value)
}

pub(crate) fn wait(kind: u32, planned: Duration, actual: Duration, timed_out: bool, catch_up: bool) {
    let (planned, actual) = (us(planned), us(actual));
    WAIT_N.fetch_add(1, Relaxed);
    WAIT_PLANNED.fetch_add(planned, Relaxed);
    WAIT_ACTUAL.fetch_add(actual, Relaxed);
    WAIT_MAX.fetch_max(actual, Relaxed);
    let oversleep = actual.saturating_sub(planned);
    OVERSLEEP_MAX.fetch_max(oversleep, Relaxed);
    let i = kind.min(3) as usize;
    EVENT_N[i].fetch_add(1, Relaxed);
    EVENT_PLANNED[i].fetch_add(planned, Relaxed);
    EVENT_ACTUAL[i].fetch_add(actual, Relaxed);
    EVENT_OVERSLEEP[i].fetch_max(oversleep, Relaxed);
    if timed_out { EVENT_TIMEOUTS[i].fetch_add(1, Relaxed); }
    if catch_up { EVENT_CATCH_UP[i].fetch_add(1, Relaxed); }
}

pub(crate) fn origin() {
    if !enabled() { return; }
    // +1 reserves zero as "not observed". Concurrent origins are diagnostic
    // only; out-of-order samples do not make a negative duration.
    let now = us(START.get_or_init(Instant::now).elapsed()).saturating_add(1);
    let last = LAST_ORIGIN.fetch_max(now, Relaxed);
    if last != 0 && now > last {
        let interval = now - last;
        ORIGINS[bucket(interval)].fetch_add(1, Relaxed);
        INTERVAL_MAX.fetch_max(interval, Relaxed);
    }
    let report = LAST_REPORT.load(Relaxed);
    if now.saturating_sub(report) < 5_000_000
        || LAST_REPORT.compare_exchange(report, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let counts = ORIGINS.each_ref().map(|v| v.swap(0, Relaxed));
    tracing::info!(
        origin_intervals = ?counts,
        origin_bounds_us = ?LIMITS,
        origin_max_us = INTERVAL_MAX.swap(0, Relaxed),
        wait_calls = WAIT_N.swap(0, Relaxed),
        planned_wait_us = WAIT_PLANNED.swap(0, Relaxed),
        actual_wait_us = WAIT_ACTUAL.swap(0, Relaxed),
        max_wait_us = WAIT_MAX.swap(0, Relaxed),
        max_oversleep_us = OVERSLEEP_MAX.swap(0, Relaxed),
        "JAXE_OPT_FRAME_TIMING_SAMPLE"
    );
    // Like the existing counters, snapshots are approximate across threads.
    // Keep all legacy fields and use a separate marker for the new data.
    tracing::info!(
        precise_wait = precision_enabled(),
        event_order = "origin,vblank,flip,other",
        event_calls = ?drain(&EVENT_N),
        planned_us = ?drain(&EVENT_PLANNED),
        actual_us = ?drain(&EVENT_ACTUAL),
        max_oversleep_us = ?drain(&EVENT_OVERSLEEP),
        timeouts = ?drain(&EVENT_TIMEOUTS),
        catch_ups = ?drain(&EVENT_CATCH_UP),
        present_calls = PRESENT_N.swap(0, Relaxed),
        present_total_us = PRESENT_TOTAL.swap(0, Relaxed),
        present_max_us = PRESENT_MAX.swap(0, Relaxed),
        present_bounds_us = ?LIMITS,
        present_hist = ?drain(&PRESENT_HIST),
        "JAXE_OPT_FRAME_PACING_SAMPLE"
    );
}

#[cfg(test)]
mod opt_frame_timing_tests {
    use super::*;
    #[test]
    fn precision_sleep_prefix() {
        assert_eq!(sleep_prefix(Duration::ZERO, true), Duration::ZERO);
        assert_eq!(sleep_prefix(Duration::from_micros(1999), true), Duration::from_micros(1999));
        assert_eq!(sleep_prefix(Duration::from_millis(2), true), Duration::from_micros(1750));
        assert_eq!(sleep_prefix(Duration::from_micros(33333), true), Duration::from_micros(33083));
        assert_eq!(sleep_prefix(Duration::from_micros(33333), false), Duration::from_micros(33333));
    }

    #[test]
    fn bucket_edges() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(16_667), 0);
        assert_eq!(bucket(16_668), 1);
        assert_eq!(bucket(100_000), 4);
        assert_eq!(bucket(u64::MAX), 7);
    }
}
