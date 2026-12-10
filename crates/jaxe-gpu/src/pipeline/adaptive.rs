//! Optional runtime-only PSO admission policy. Does not change shader code,
//! cache keys, graphics state, or any required draw's completion semantics.
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use super::make::Pending;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JAXE_OPT_ADAPTIVE_PSO").is_some_and(|v| v == "1"))
}

/// Independent measurement, even when the scheduler is disabled.
pub(super) fn diagnostics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JAXE_OPT_PSO_DIAG").is_some_and(|v| v == "1"))
}

/// Optional live promotion. The legacy snapshot policy remains available for A/B tests.
pub(super) fn live_priority() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() &&
        !std::env::var_os("JAXE_OPT_PSO_LIVE_PRIORITY").is_some_and(|v| v == "0"))
}

fn cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let max = std::env::var("JAXE_OPT_DRIVER_PSO_LIMIT").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or((logical / 4).clamp(2, 4)).clamp(1, 16);
        tracing::info!(enabled = enabled(), live_priority = live_priority(), driver_limit = max, "JAXE_OPT_PSO_SCHEDULER");
        max
    })
}

fn clock_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}
static PRESSURE_UNTIL: AtomicU64 = AtomicU64::new(0);
pub(super) fn pressure() -> bool {
    enabled() && (WAIT_ACTIVE.load(Relaxed) > 0 || clock_ms() < PRESSURE_UNTIL.load(Relaxed))
}
pub(super) fn signal_pressure() {
    if enabled() {
        PRESSURE_UNTIL.fetch_max(clock_ms().saturating_add(2000), Relaxed);
    }
}
/// Leave one slot available for demand when the pool has multiple slots.
/// At least one background task is always eligible when nothing is active.
fn background_limit(max: usize, pressured: bool) -> usize {
    let normal = max.saturating_sub(1).max(1);
    if pressured { normal.min(2) } else { normal }
}
// While rendering is actually blocked, keep additional speculative CPU
// translation to one slot. Already running jobs finish normally; requested
// work bypasses this ceiling in Queue::pop. The existing two-slot pressure
// tail and the ordinary reservation policy are unchanged.
fn worker_limit(workers: usize, pressured: bool, blocked: bool) -> usize {
    if blocked { 1 } else { background_limit(workers.max(1), pressured) }
}
pub(super) fn worker_background_limit(workers: usize) -> usize {
    worker_limit(workers, pressure(), enabled() && WAIT_ACTIVE.load(Relaxed) > 0)
}

thread_local! {
    static URGENT: Cell<bool> = const { Cell::new(true) };
    static RECIPE: RefCell<Option<Arc<Pending>>> = const { RefCell::new(None) };
}
/// The recipe is held only for the synchronous host creation scope.
/// This guard must stay on its original thread.
pub(super) struct Priority {
    previous: bool,
    recipe: Option<Arc<Pending>>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
pub(super) fn priority(p: &Arc<Pending>) -> Priority {
    let previous = URGENT.with(|v| v.replace(p.requested()));
    let recipe = RECIPE.with(|v| v.replace((enabled() || diagnostics() || super::hot::enabled()).then(|| Arc::clone(p))));
    Priority { previous, recipe, _thread: std::marker::PhantomData }
}
impl Drop for Priority {
    fn drop(&mut self) {
        URGENT.with(|v| v.set(self.previous));
        RECIPE.with(|v| { let _ = v.replace(self.recipe.take()); });
    }
}
fn urgent_now() -> bool {
    URGENT.with(Cell::get) || (live_priority() &&
        RECIPE.with(|v| v.borrow().as_ref().is_some_and(|p| p.requested())))
}
/// Called after the first request becomes visible, outside the queue lock.
/// Taking the gate lock avoids losing the wake between checking and waiting.
pub(super) fn request_changed() {
    if live_priority() {
        let (lock, cv) = &GATE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_all();
    }
}

#[derive(Default)]
struct State { active: usize, urgent_waiters: usize, admission_waiters: usize }
static GATE: (Mutex<State>, Condvar) = (Mutex::new(State { active: 0, urgent_waiters: 0, admission_waiters: 0 }), Condvar::new());
static GATE_NS: AtomicU64 = AtomicU64::new(0);
static GATE_MAX_NS: AtomicU64 = AtomicU64::new(0);
static DRIVER_NS: AtomicU64 = AtomicU64::new(0);
static DRIVER_MAX_NS: AtomicU64 = AtomicU64::new(0);
static DRIVER_CALLS: AtomicU64 = AtomicU64::new(0);
static DRIVER_PEAK: AtomicU64 = AtomicU64::new(0);
static DRIVER_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static DRIVER_OBSERVED_PEAK: AtomicU64 = AtomicU64::new(0);

// Exclusive latency buckets, in microseconds. Every completed attempt is counted,
// including rejected cached blobs. No per-key allocation or unbounded history.
const LIMITS_US: [u64; 7] = [1000, 10000, 50000, 100000, 500000, 1000000, 5000000];
fn latency_bucket(us: u64) -> usize {
    LIMITS_US.iter().position(|&limit| us <= limit).unwrap_or(LIMITS_US.len())
}
struct AttemptStats {
    buckets: [AtomicU64; 8],
    ok: AtomicU64,
    failed: AtomicU64,
    driver_us: AtomicU64,
    admission_us: AtomicU64,
    driver_max_us: AtomicU64,
    admission_max_us: AtomicU64,
}
impl AttemptStats {
    const fn new() -> Self {
        Self { buckets: [const { AtomicU64::new(0) }; 8], ok: AtomicU64::new(0),
            failed: AtomicU64::new(0), driver_us: AtomicU64::new(0), admission_us: AtomicU64::new(0),
            driver_max_us: AtomicU64::new(0), admission_max_us: AtomicU64::new(0) }
    }
    fn record(&self, ok: bool, driver: u64, admission: u64) {
        self.buckets[latency_bucket(driver)].fetch_add(1, Relaxed);
        self.driver_us.fetch_add(driver, Relaxed);
        self.admission_us.fetch_add(admission, Relaxed);
        self.driver_max_us.fetch_max(driver, Relaxed);
        self.admission_max_us.fetch_max(admission, Relaxed);
        if ok { self.ok.fetch_add(1, Relaxed); } else { self.failed.fetch_add(1, Relaxed); }
    }
}
// Compute, mesh, graphics, other; each has uncached and cached attempts.
const ATTEMPT_KINDS: [&str; 4] = ["compute", "mesh", "graphics", "other"];
fn attempt_index(kind: &str, cached: bool) -> usize {
    let kind = ATTEMPT_KINDS.iter().position(|&k| k == kind).unwrap_or(3);
    kind * 2 + usize::from(cached)
}
static ATTEMPTS: [AttemptStats; 8] = [const { AttemptStats::new() }; 8];
struct ObservedCall;
impl ObservedCall {
    fn begin() -> Self {
        let active = DRIVER_IN_FLIGHT.fetch_add(1, Relaxed) + 1;
        DRIVER_OBSERVED_PEAK.fetch_max(active, Relaxed);
        Self
    }
}
impl Drop for ObservedCall {
    fn drop(&mut self) { DRIVER_IN_FLIGHT.fetch_sub(1, Relaxed); }
}
fn report_attempts() {
    for (index, stats) in ATTEMPTS.iter().enumerate() {
        let ok = stats.ok.load(Relaxed);
        let failed = stats.failed.load(Relaxed);
        if ok == 0 && failed == 0 { continue; }
        let buckets = stats.buckets.each_ref().map(|b| b.load(Relaxed));
        tracing::info!(kind = ATTEMPT_KINDS[index / 2], cached = index % 2 == 1,
            ok, failed, driver_us_total = stats.driver_us.load(Relaxed),
            admission_us_total = stats.admission_us.load(Relaxed),
            driver_us_max = stats.driver_max_us.load(Relaxed),
            admission_us_max = stats.admission_max_us.load(Relaxed),
            buckets_us = ?buckets, "JAXE_OPT_PSO_ATTEMPTS");
    }
}
static PROMOTED_WAITERS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_MAX_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_COUNT: AtomicU64 = AtomicU64::new(0);
static WAIT_SLOW: AtomicU64 = AtomicU64::new(0);
static WAIT_ACTIVE: AtomicU64 = AtomicU64::new(0);
static WAIT_UNREADY: AtomicU64 = AtomicU64::new(0);

pub(super) struct RenderWait(Instant);
pub(super) fn begin_wait() -> Option<RenderWait> {
    if !enabled() && !diagnostics() { return None; }
    WAIT_ACTIVE.fetch_add(1, Relaxed);
    signal_pressure();
    Some(RenderWait(Instant::now()))
}
impl RenderWait {
    pub(super) fn elapsed(&self) -> Duration { self.0.elapsed() }
}
impl Drop for RenderWait {
    fn drop(&mut self) { WAIT_ACTIVE.fetch_sub(1, Relaxed); }
}

fn ns(t: Duration) -> u64 { u64::try_from(t.as_nanos()).unwrap_or(u64::MAX) }
fn can_enter(active: usize, urgent_waiters: usize, urgent: bool, max: usize, pressured: bool) -> bool {
    active < max && (urgent || (urgent_waiters == 0 && active < background_limit(max, pressured)))
}

// Promotion is monotonic within one admission: count exactly once.
fn refresh_urgency(state: &mut State, urgent: &mut bool, requested: bool) -> bool {
    if !*urgent && requested {
        *urgent = true;
        state.urgent_waiters += 1;
        true
    } else { false }
}
struct Permit { urgent: bool }
impl Permit {
    fn acquire(mut urgent: bool) -> Self {
        let max = cap();
        let started = Instant::now();
        let (lock, cv) = &GATE;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.admission_waiters += 1;
        if urgent { state.urgent_waiters += 1; }
        loop {
            if refresh_urgency(&mut state, &mut urgent, urgent_now()) {
                PROMOTED_WAITERS.fetch_add(1, Relaxed);
            }
            if can_enter(state.active, state.urgent_waiters, urgent, max, pressure()) { break; }
            state = cv.wait_timeout(state, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner()).0;
        }
        state.admission_waiters -= 1;
        if urgent { state.urgent_waiters -= 1; }
        state.active += 1;
        DRIVER_PEAK.fetch_max(state.active as u64, Relaxed);
        drop(state);
        let waited = ns(started.elapsed());
        GATE_NS.fetch_add(waited, Relaxed);
        GATE_MAX_NS.fetch_max(waited, Relaxed);
        Self { urgent }
    }
}
impl Drop for Permit {
    fn drop(&mut self) {
        let (lock, cv) = &GATE;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(state.active > 0);
        state.active -= 1;
        cv.notify_all();
    }
}
/// Record only successful eligible PSO calls, after the permit is released.
pub(super) fn note_creation_cost(kind: &str, took: Duration) {
    if !super::hot::driver_cost_enabled(kind) { return; }
    RECIPE.with(|slot| {
        if let Some(recipe) = slot.borrow().as_ref() {
            recipe.record_driver_cost(took);
        }
    });
}
/// Limit actual D3D12 creation calls, not disk IO, shader translation,
/// queue locks, or GetCachedBlob. Guard releases the slot on every return.
pub(super) fn driver<T, E>(kind: &str, key: &str, cached: bool, create: impl FnOnce() -> Result<T, E>) -> (Result<T, E>, Duration) {
    let on = enabled();
    let urgent = urgent_now();
    let waiting = Instant::now();
    let permit = on.then(|| Permit::acquire(urgent));
    let urgent = permit.as_ref().map_or(urgent, |p| p.urgent);
    let admission = waiting.elapsed();
    let observed = on || diagnostics();
    let call = observed.then(ObservedCall::begin);
    let began = Instant::now();
    let value = create();
    let took = began.elapsed();
    drop(call);
    drop(permit);
    if observed {
        ATTEMPTS[attempt_index(kind, cached)].record(value.is_ok(), ns(took) / 1000, ns(admission) / 1000);
        let elapsed = ns(took);
        DRIVER_CALLS.fetch_add(1, Relaxed);
        DRIVER_NS.fetch_add(elapsed, Relaxed);
        DRIVER_MAX_NS.fetch_max(elapsed, Relaxed);
        if took >= Duration::from_millis(200) { signal_pressure(); }
        if (took >= Duration::from_millis(100) || admission >= Duration::from_millis(100))
            && log_slow(&LAST_DRIVER_LOG) {
            RECIPE.with(|slot| {
                let recipe = slot.borrow();
                tracing::info!(kind, key, recipe = recipe.as_ref().map_or("", |p| p.key()), cached, urgent, ok = value.is_ok(),
                    admission_us = admission.as_micros() as u64,
                    driver_us = took.as_micros() as u64,
                    "JAXE_OPT_PSO_DRIVER_SLOW");
            });
        }
    }
    (value, took)
}
static LAST_DRIVER_LOG: AtomicU64 = AtomicU64::new(0);
static LAST_WAIT_LOG: AtomicU64 = AtomicU64::new(0);
// Counters include all events. Limit detailed logs to avoid log IO stalls.
fn log_slow(last: &AtomicU64) -> bool {
    let now = clock_ms().saturating_add(250);
    let old = last.load(Relaxed);
    now.saturating_sub(old) >= 250 && last.compare_exchange(old, now, Relaxed, Relaxed).is_ok()
}
// Exact aggregation of slow wait events in a bounded reporting interval.
// These are summed waits, not necessarily wall-clock frame duration.
#[derive(Default)]
struct CriticalFrame { count: u64, by_kind_us: [u64; 4], max_us: u64 }
static CRITICAL_FRAMES: Mutex<std::collections::BTreeMap<u64, CriticalFrame>> = Mutex::new(std::collections::BTreeMap::new());
static CRITICAL_EVICTED: AtomicU64 = AtomicU64::new(0);
fn critical_wait(frame: u64, kind: &str, us: u64) {
    let mut frames = CRITICAL_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    if !frames.contains_key(&frame) && frames.len() >= 128 {
        frames.pop_first();
        CRITICAL_EVICTED.fetch_add(1, Relaxed);
    }
    let f = frames.entry(frame).or_default();
    let i = attempt_index(kind, false) / 2;
    f.count += 1;
    f.by_kind_us[i] = f.by_kind_us[i].saturating_add(us);
    f.max_us = f.max_us.max(us);
}
fn report_critical_frames() {
    let frames = {
        let mut lock = CRITICAL_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *lock)
    };
    let mut rows: Vec<_> = frames.into_iter().collect();
    rows.sort_unstable_by_key(|(frame, f)| (std::cmp::Reverse(f.by_kind_us.iter().sum::<u64>()), *frame));
    for (frame, f) in rows.iter().take(8) {
        tracing::info!(frame = *frame, waits = f.count, wait_us_total = f.by_kind_us.iter().sum::<u64>(),
            compute_us = f.by_kind_us[0], mesh_us = f.by_kind_us[1], graphics_us = f.by_kind_us[2],
            other_us = f.by_kind_us[3], max_us = f.max_us, "N_VICE_PSO_CRITICAL_FRAME");
    }
    if !rows.is_empty() {
        tracing::info!(frames = rows.len(), reported = rows.len().min(8),
            evicted_total = CRITICAL_EVICTED.load(Relaxed), "N_VICE_PSO_CRITICAL_WINDOW");
    }
}
pub(super) fn note_wait(kind: &str, key: &str, frame: u64, took: Duration, ready: bool, pending: u64, busy: u64) {
    if !enabled() && !diagnostics() { return; }
    let elapsed = ns(took);
    WAIT_COUNT.fetch_add(1, Relaxed);
    if !ready { WAIT_UNREADY.fetch_add(1, Relaxed); }
    WAIT_NS.fetch_add(elapsed, Relaxed);
    WAIT_MAX_NS.fetch_max(elapsed, Relaxed);
    if took >= Duration::from_millis(50) {
        WAIT_SLOW.fetch_add(1, Relaxed);
        critical_wait(frame, kind, elapsed / 1000);
        signal_pressure();
        if log_slow(&LAST_WAIT_LOG) {
            tracing::info!(kind, key, frame, ready, pending, busy,
                wait_us = took.as_micros() as u64, "JAXE_OPT_PSO_RENDER_WAIT");
        }
    }
}
// Measurements are overlapping phase totals, not a decomposition of frame time.
const STAGE_NAMES: [&str; 3] = ["translation_ready", "root_serialize_and_bindings", "host_total"];
static STAGE_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static STAGE_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static STAGE_MAX_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) fn stage_begin() -> Option<Instant> { diagnostics().then(Instant::now) }
pub(super) fn stage_end(stage: usize, began: Option<Instant>) {
    if let Some(began) = began {
        let us = ns(began.elapsed()) / 1000;
        STAGE_CALLS[stage].fetch_add(1, Relaxed);
        STAGE_US[stage].fetch_add(us, Relaxed);
        STAGE_MAX_US[stage].fetch_max(us, Relaxed);
    }
}
fn report_stages() {
    for (i, stage) in STAGE_NAMES.iter().enumerate() {
        let calls = STAGE_CALLS[i].load(Relaxed);
        if calls != 0 {
            tracing::info!(stage = *stage, calls, total_us = STAGE_US[i].load(Relaxed),
                max_us = STAGE_MAX_US[i].load(Relaxed), "N_VICE_PSO_HOST_STAGE");
        }
    }
}
static LAST_SAMPLE: AtomicU64 = AtomicU64::new(0);
pub(super) fn report(force: bool) {
    if !enabled() && !diagnostics() { return; }
    let now = clock_ms().saturating_add(5000);
    let last = LAST_SAMPLE.load(Relaxed);
    if !force && (now.saturating_sub(last) < 5000 ||
        LAST_SAMPLE.compare_exchange(last, now, Relaxed, Relaxed).is_err()) { return; }
    let max = cap();
    let (active, urgent_waiters, admission_waiters) = {
        let state = GATE.0.lock().unwrap_or_else(|e| e.into_inner());
        (state.active, state.urgent_waiters, state.admission_waiters)
    };
    report_attempts();
    super::blobs::report_hierarchy();
    super::hot::report();
    super::make::report_delivery();
    report_critical_frames();
    report_stages();
    super::translation_profile::report();
    super::native_metadata::report();
    super::library::report();
    super::root_cache::report();
    tracing::info!(scheduler_enabled = enabled(), driver_limit = max, live_priority = live_priority(),
        driver_in_flight = DRIVER_IN_FLIGHT.load(Relaxed), observed_driver_peak = DRIVER_OBSERVED_PEAK.load(Relaxed),
        promoted_waiters = PROMOTED_WAITERS.load(Relaxed), pressured = pressure(),
        worker_background_limit = worker_background_limit(super::make::worker_total()),
        driver_background_limit = background_limit(max, pressure()), active, urgent_waiters, admission_waiters,
        driver_peak = DRIVER_PEAK.load(Relaxed), driver_calls = DRIVER_CALLS.load(Relaxed),
        driver_us_total = DRIVER_NS.load(Relaxed) / 1000, driver_us_max = DRIVER_MAX_NS.load(Relaxed) / 1000,
        admission_us_total = GATE_NS.load(Relaxed) / 1000, admission_us_max = GATE_MAX_NS.load(Relaxed) / 1000,
        render_wait_count = WAIT_COUNT.load(Relaxed), render_wait_slow = WAIT_SLOW.load(Relaxed),
        render_wait_active = WAIT_ACTIVE.load(Relaxed), render_wait_unready = WAIT_UNREADY.load(Relaxed),
        render_wait_us_total = WAIT_NS.load(Relaxed) / 1000, render_wait_us_max = WAIT_MAX_NS.load(Relaxed) / 1000,
        pending = super::make::waiting(), busy = super::make::making_now(),
        "JAXE_OPT_PSO_SCHEDULER_SAMPLE");
}

#[cfg(test)]
mod opt_adaptive_tests {
    use super::*;
    #[test]
    fn critical_frame_keeps_mesh_and_graphics_separate() {
        let frame = u64::MAX - 1;
        critical_wait(frame, "mesh", 571_775);
        critical_wait(frame, "mesh", 903_621);
        critical_wait(frame, "graphics", 80_000);
        let mut frames = CRITICAL_FRAMES.lock().unwrap();
        let f = frames.remove(&frame).unwrap();
        assert_eq!(f.count, 3);
        assert_eq!(f.by_kind_us, [0, 1_475_396, 80_000, 0]);
        assert_eq!(f.max_us, 903_621);
    }
    #[test]
    fn attempt_buckets_and_kind_separation() {
        assert_eq!(latency_bucket(0), 0);
        assert_eq!(latency_bucket(1000), 0);
        assert_eq!(latency_bucket(1001), 1);
        assert_eq!(latency_bucket(5_000_000), 6);
        assert_eq!(latency_bucket(5_000_001), 7);
        assert_eq!(attempt_index("compute", false), 0);
        assert_eq!(attempt_index("compute", true), 1);
        assert_eq!(attempt_index("mesh", true), 3);
        assert_eq!(attempt_index("graphics", false), 4);
        assert_eq!(attempt_index("unknown", true), 7);
        let stats = AttemptStats::new();
        stats.record(true, 100, 200);
        stats.record(false, 600_000, 500);
        assert_eq!(stats.ok.load(Relaxed), 1);
        assert_eq!(stats.failed.load(Relaxed), 1);
        assert_eq!(stats.buckets[0].load(Relaxed), 1);
        assert_eq!(stats.buckets[5].load(Relaxed), 1);
        assert_eq!(stats.driver_us.load(Relaxed), 600_100);
        assert_eq!(stats.admission_max_us.load(Relaxed), 500);
    }
    #[test]
    fn reserves_urgent_capacity() {
        assert!(can_enter(2,0,false,4,false));
        assert!(!can_enter(3,0,false,4,false));
        assert!(can_enter(3,1,true,4,false));
        assert!(!can_enter(4,1,true,4,false));
    }
    #[test]
    fn pressure_reduces_background_admission() {
        assert_eq!(background_limit(8,false),7);
        assert_eq!(background_limit(8,true),2);
        assert!(can_enter(1,0,false,8,true));
        assert!(!can_enter(2,0,false,8,true));
        assert!(!can_enter(0,1,false,8,false));
    }
    #[test]
    fn blocked_renderer_restricts_only_background_workers() {
        for workers in 0..=32 {
            assert_eq!(worker_limit(workers, true, true), 1);
            assert_eq!(worker_limit(workers, false, true), 1);
            assert_eq!(worker_limit(workers, true, false), background_limit(workers.max(1), true));
            assert_eq!(worker_limit(workers, false, false), background_limit(workers.max(1), false));
        }
    }
    #[test]
    fn single_slot_makes_progress() {
        assert!(can_enter(0,0,false,1,true));
        assert!(can_enter(0,1,true,1,true));
        assert!(!can_enter(1,0,true,1,true));
    }
}

#[cfg(test)]
mod opt_live_priority_tests {
    use super::*;
    #[test]
    fn promotion_reserves_capacity_without_raising_cap() {
        let mut state = State { active: 3, urgent_waiters: 0, admission_waiters: 1 };
        let mut urgent = false;
        assert!(!can_enter(state.active, state.urgent_waiters, urgent, 4, false));
        assert!(refresh_urgency(&mut state, &mut urgent, true));
        assert!(can_enter(state.active, state.urgent_waiters, urgent, 4, false));
        assert!(!can_enter(4, state.urgent_waiters, urgent, 4, false));
    }
    #[test]
    fn promotion_is_counted_once_and_never_demoted() {
        let mut state = State::default();
        let mut urgent = false;
        assert!(!refresh_urgency(&mut state, &mut urgent, false));
        assert!(refresh_urgency(&mut state, &mut urgent, true));
        assert!(!refresh_urgency(&mut state, &mut urgent, true));
        assert!(!refresh_urgency(&mut state, &mut urgent, false));
        assert!(urgent);
        assert_eq!(state.urgent_waiters, 1);
    }
    #[test]
    fn urgent_waiter_blocks_new_background_admissions() {
        let mut state = State::default();
        let mut urgent = false;
        refresh_urgency(&mut state, &mut urgent, true);
        for limit in 1..=16 {
            assert!(!can_enter(0, state.urgent_waiters, false, limit, false));
            assert!(can_enter(0, state.urgent_waiters, urgent, limit, true));
        }
    }
}
