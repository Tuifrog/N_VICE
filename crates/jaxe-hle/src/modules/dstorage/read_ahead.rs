//! Bounded demand coalescing for immutable file handles.
//! Never changes request ordering, decode bytes, destination ownership or fences.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::HRESULT;

const SLOTS: usize = 8;
const WINDOW: usize = 256 * 1024;
const MAX_FLIGHTS: usize = 4;
const WAIT: Duration = Duration::from_millis(250);
const GENERIC_WAIT: Duration = Duration::from_millis(50);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(super) struct Source {
    id: u64,
    len: Option<u64>,
}

impl Source {
    pub(super) fn new(file: &std::fs::File) -> Self {
        Self { id: NEXT_ID.fetch_add(1, Relaxed), len: file.metadata().ok().map(|m| m.len()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode { Off, Bcpack, Generic }

impl Mode {
    pub(super) fn name(self) -> &'static str {
        match self { Self::Off => "off", Self::Bcpack => "bcpack", Self::Generic => "generic" }
    }

    pub(super) fn allows(self, texture: bool) -> bool {
        match self { Self::Off => false, Self::Bcpack => texture, Self::Generic => true }
    }
}

fn parse_mode(value: &str, hdd: bool) -> Mode {
    match value.trim() {
        "1" => Mode::Generic,
        "0" => Mode::Off,
        "bcpack" => Mode::Bcpack,
        _ if hdd => Mode::Generic,
        _ => Mode::Off,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_mode(
            &std::env::var("JAXE_OPT_TEXTURE_READAHEAD").unwrap_or_default(),
            super::opt_storage_profile(
                &std::env::var("JAXE_OPT_STORAGE_PROFILE").unwrap_or_default()
            ) == "hdd",
        )
    })
}

pub(super) fn enabled() -> bool { mode() != Mode::Off }

/// The union of contiguous/overlapping ranges already requested in queue order.
/// No guessed future bytes or gaps. A duplicate is a valid hint as well.
pub(super) fn demand_end(offset: u64, size: u64, next: impl IntoIterator<Item=(u64,u64)>) -> Option<u64> {
    if size == 0 || size > WINDOW as u64 { return None; }
    let mut end = offset.checked_add(size)?;
    let cap = offset.saturating_add(WINDOW as u64);
    let mut found = false;
    for (at, len) in next.into_iter().take(7) {
        let Some(stop) = at.checked_add(len) else { break };
        if len == 0 || at < offset || at > end || stop > cap { break; }
        end = end.max(stop);
        found = true;
    }
    found.then_some(end)
}

#[derive(Default)]
struct Cache {
    windows: VecDeque<Window>,
    flights: Vec<Flight>,
    next: u64,
}
struct Window { id: u64, start: u64, bytes: Vec<u8> }
struct Flight { token: u64, id: u64, start: u64, end: u64, wanted: bool }

#[derive(Default)]
struct Shared {
    state: Mutex<Cache>,
    changed: Condvar,
}
impl Cache {
    fn hit(&mut self, id: u64, offset: u64, out: &mut [u8]) -> bool {
        let Some(pos) = self.windows.iter().position(|w| {
            w.id == id && offset.checked_sub(w.start)
                .and_then(|n| usize::try_from(n).ok())
                .and_then(|n| n.checked_add(out.len()))
                .is_some_and(|end| end <= w.bytes.len())
        }) else { return false };
        let w = self.windows.remove(pos).expect("window index from this deque");
        let at = (offset - w.start) as usize;
        let end = at + out.len();
        out.copy_from_slice(&w.bytes[at..end]);
        self.windows.push_front(w);
        true
    }
    fn publish(&mut self, id: u64, start: u64, bytes: Vec<u8>) {
        debug_assert!(bytes.len() <= WINDOW);
        if self.windows.len() == SLOTS { self.windows.pop_back(); }
        self.windows.push_front(Window { id, start, bytes });
    }
}
/// Removes in-flight state even if a caller unwinds; never owns a GPU resource.
struct FlightGuard<'a> { shared: &'a Shared, token: u64, armed: bool }
impl FlightGuard<'_> {
    fn finish(mut self, owned: Option<Vec<u8>>, exact: Option<&[u8]>, retain: bool) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = state.flights.iter().position(|f| f.token == self.token) {
            let flight = state.flights.swap_remove(pos);
            let data = owned.or_else(|| {
                if flight.wanted || retain { exact.map(|b| b.to_vec()) } else { None }
            });
            if let Some(bytes) = data { state.publish(flight.id, flight.start, bytes); }
        }
        self.armed = false;
        drop(state);
        self.shared.changed.notify_all();
    }
}
impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.flights.retain(|f| f.token != self.token);
            drop(state);
            self.shared.changed.notify_all();
        }
    }
}
static CACHE: OnceLock<Shared> = OnceLock::new();
static API_CALLS: AtomicU64 = AtomicU64::new(0);
static JOINED: AtomicU64 = AtomicU64::new(0);
static JOIN_TIMEOUT: AtomicU64 = AtomicU64::new(0);
static JOIN_US: AtomicU64 = AtomicU64::new(0);
static PREP_N: AtomicU64 = AtomicU64::new(0);
static PREP_US: AtomicU64 = AtomicU64::new(0);
static PREP_MAX_US: AtomicU64 = AtomicU64::new(0);
static REQUESTS: AtomicU64 = AtomicU64::new(0);
static REQUEST_BYTES: AtomicU64 = AtomicU64::new(0);
static HIT: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static PREFETCH: AtomicU64 = AtomicU64::new(0);
static EXTRA_BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static API_BYTES: AtomicU64 = AtomicU64::new(0);
static SOURCE_US: AtomicU64 = AtomicU64::new(0);
static SOURCE_MAX_US: AtomicU64 = AtomicU64::new(0);
static STORE_LOOKUPS: AtomicU64 = AtomicU64::new(0);
static STORE_HITS: AtomicU64 = AtomicU64::new(0);
static STORE_US: AtomicU64 = AtomicU64::new(0);
static STORE_MAX_US: AtomicU64 = AtomicU64::new(0);

fn elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

pub(super) fn record_store(start: Instant, hit: bool) {
    let us = elapsed_us(start);
    STORE_LOOKUPS.fetch_add(1, Relaxed);
    STORE_HITS.fetch_add(u64::from(hit), Relaxed);
    STORE_US.fetch_add(us, Relaxed);
    STORE_MAX_US.fetch_max(us, Relaxed);
    maybe_report();
}

pub(super) fn record_preparation(start: Instant) {
    let us = elapsed_us(start);
    PREP_N.fetch_add(1, Relaxed);
    PREP_US.fetch_add(us, Relaxed);
    PREP_MAX_US.fetch_max(us, Relaxed);
    maybe_report();
}

// Cumulative counters, also emitted in builds without the diagnostics feature.
// The report is produced on request completion, not by an extra polling thread.
fn maybe_report() {
    static BEGIN: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = BEGIN.get_or_init(Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now.saturating_sub(last) < 5 ||
        LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() { return; }
    tracing::info!(
        enabled = enabled(),
        file_requests_total = REQUESTS.load(Relaxed),
        file_requested_bytes_total = REQUEST_BYTES.load(Relaxed),
        window_hits_total = HIT.load(Relaxed),
        window_hit_bytes_total = HIT_BYTES.load(Relaxed),
        prefetch_requests_total = PREFETCH.load(Relaxed),
        prefetch_extra_bytes_total = EXTRA_BYTES.load(Relaxed),
        prefetch_fallback_total = FALLBACK.load(Relaxed),
        file_api_requested_bytes_total = API_BYTES.load(Relaxed),
        file_api_calls_total = API_CALLS.load(Relaxed),
        coalescing_waits_total = JOINED.load(Relaxed),
        coalescing_timeouts_total = JOIN_TIMEOUT.load(Relaxed),
        coalescing_wait_us_total = JOIN_US.load(Relaxed),
        preparation_calls_total = PREP_N.load(Relaxed),
        preparation_us_total = PREP_US.load(Relaxed),
        preparation_us_max = PREP_MAX_US.load(Relaxed),
        source_us_total = SOURCE_US.load(Relaxed),
        source_us_max = SOURCE_MAX_US.load(Relaxed),
        store_lookups_total = STORE_LOOKUPS.load(Relaxed),
        store_hits_total = STORE_HITS.load(Relaxed),
        store_lookup_us_total = STORE_US.load(Relaxed),
        store_lookup_us_max = STORE_MAX_US.load(Relaxed),
        "JAXE_OPT_TEXTURE_IO_SAMPLE"
    );
    super::io_diagnostics::report();
}

// read_at must fill all of the given slice, or return an error.
pub(super) fn read(
    source: &Source, texture: bool, eligible: bool, offset: u64, out: &mut [u8],
    hint: Option<u64>,
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    let start = Instant::now();
    REQUESTS.fetch_add(1, Relaxed);
    REQUEST_BYTES.fetch_add(out.len() as u64, Relaxed);
    super::io_diagnostics::source(texture, out.len() as u64, hint.is_some(), eligible && !out.is_empty() && out.len() <= WINDOW);
    let mut counted_read = |at: u64, dst: &mut [u8]| {
        API_CALLS.fetch_add(1, Relaxed);
        API_BYTES.fetch_add(dst.len() as u64, Relaxed);
        let guard = super::io_diagnostics::ReadGuard::new();
        let result = read_at(at, dst);
        guard.result(result.is_ok());
        result
    };
    let result = if eligible && !out.is_empty() && out.len() <= WINDOW {
        // Retain the old duplicate-flight behavior for BCPack. Generic reads
        // without a demand hint can reuse existing windows/flights but do not
        // register a new flight for each tiny unrelated read.
        let policy = if texture { (WAIT, true) } else { (GENERIC_WAIT, false) };
        read_cached_policy(CACHE.get_or_init(Shared::default), source, offset, out, hint, policy, &mut counted_read)
    } else {
        counted_read(offset, out)
    };
    let us = elapsed_us(start);
    SOURCE_US.fetch_add(us, Relaxed);
    SOURCE_MAX_US.fetch_max(us, Relaxed);
    maybe_report();
    result
}


#[cfg(test)]
fn read_cached(
    shared: &Shared, source: &Source, offset: u64, out: &mut [u8], hint: Option<u64>,
    read_at: impl FnMut(u64, &mut [u8]) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    read_cached_policy(shared, source, offset, out, hint, (WAIT, true), read_at)
}

fn read_cached_policy(
    shared: &Shared, source: &Source, offset: u64, out: &mut [u8], hint: Option<u64>,
    (wait, track_unplanned): (Duration, bool),
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<(), HRESULT>,
) -> Result<(), HRESULT> {
    let Some(end) = offset.checked_add(out.len() as u64) else { return read_at(offset, out) };
    let Some(len) = source.len else { return read_at(offset, out) };
    if out.is_empty() || out.len() > WINDOW || end > len { return read_at(offset, out); }
    let planned = hint.filter(|h| *h >= end && *h <= len && *h - offset <= WINDOW as u64);
    let target = planned.unwrap_or(end);
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let mut waited = None;
    loop {
        if state.hit(source.id, offset, out) {
            drop(state);
            if let Some(start) = waited { JOIN_US.fetch_add(elapsed_us(start), Relaxed); }
            HIT.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(out.len() as u64, Relaxed);
            return Ok(());
        }
        // Only wait for a read which covers the *entire* requested range.
        // The leader owns no queue/cache mutex while in I/O.
        let Some(flight) = state.flights.iter_mut().find(|f| {
            f.id == source.id && f.start <= offset && f.end >= end
        }) else { break };
        flight.wanted = true;
        let start = *waited.get_or_insert_with(|| {
            JOINED.fetch_add(1, Relaxed);
            Instant::now()
        });
        let remaining = wait.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            drop(state);
            JOIN_TIMEOUT.fetch_add(1, Relaxed);
            JOIN_US.fetch_add(elapsed_us(start), Relaxed);
            return read_at(offset, out);
        }
        let (next, _) = shared.changed.wait_timeout(state, remaining)
            .unwrap_or_else(|e| e.into_inner());
        state = next;
    }
    if let Some(start) = waited { JOIN_US.fetch_add(elapsed_us(start), Relaxed); }
    if (!track_unplanned && planned.is_none()) || state.flights.len() >= MAX_FLIGHTS {
        drop(state);
        return read_at(offset, out);
    }
    let token = state.next;
    state.next = state.next.wrapping_add(1);
    state.flights.push(Flight { token, id: source.id, start: offset, end: target, wanted: false });
    drop(state);
    let guard = FlightGuard { shared, token, armed: true };
    if target > end {
        let size = (target - offset) as usize;
        let mut bytes = vec![0; size];
        PREFETCH.fetch_add(1, Relaxed);
        EXTRA_BYTES.fetch_add((size - out.len()) as u64, Relaxed);
        if read_at(offset, &mut bytes).is_ok() {
            out.copy_from_slice(&bytes[..out.len()]);
            guard.finish(Some(bytes), None, true);
            return Ok(());
        }
        FALLBACK.fetch_add(1, Relaxed);
        // Free speculative buffer before falling back to the exact request.
        drop(bytes);
    }
    let result = read_at(offset, out);
    guard.finish(None, result.is_ok().then_some(&*out), planned.is_some());
    result
}

#[cfg(test)]
mod opt_texture_io_tests {
    use super::*;
    fn source(id: u64) -> Source { Source { id, len: Some(1024 * 1024) } }
    fn fill(at: u64, out: &mut [u8]) {
        for (i, b) in out.iter_mut().enumerate() { *b = ((at + i as u64) % 251) as u8; }
    }
    #[test]
    fn plan_uses_only_requested_adjacent_ranges() {
        assert_eq!(demand_end(0,4096,[(4096,4096),(8192,4096)]),Some(12288));
        assert_eq!(demand_end(0,4096,[(8192,4096)]),None);
        assert_eq!(demand_end(0,4096,[(0,4096)]),Some(4096));
        assert_eq!(demand_end(4096,4096,[(0,4096)]),None);
        assert_eq!(demand_end(u64::MAX,2,[]),None);
        assert_eq!(demand_end(0,4096,[(4096,WINDOW as u64)]),None);
    }
    #[test]
    fn coalesces_actual_demand_and_preserves_bytes() {
        let cache = Shared::default();
        let s = source(1);
        let mut calls = Vec::new();
        let mut out = [0u8;4096];
        for (offset,hint) in [(0,Some(12288)),(4096,None),(8192,None),(12288,None)] {
            read_cached(&cache,&s,offset,&mut out,hint,|at,dst| {
                calls.push((at,dst.len())); fill(at,dst); Ok(())
            }).unwrap();
            let mut expected = [0u8;4096]; fill(offset,&mut expected);
            assert_eq!(out,expected);
        }
        assert_eq!(calls,vec![(0,12288),(12288,4096)]);
    }
    #[test]
    fn failure_falls_back_to_exact_and_isolates_handles() {
        let cache = Shared::default();
        let mut out = [0u8;4096];
        let mut calls = Vec::new();
        read_cached(&cache,&source(1),0,&mut out,Some(8192),|_,dst| {
            calls.push(dst.len()); if dst.len()>4096 { Err(-1) } else { dst.fill(7); Ok(()) }
        }).unwrap();
        assert_eq!(calls,vec![8192,4096]);
        assert_eq!(out,[7;4096]);
        read_cached(&cache,&source(2),0,&mut out,None,|_,dst| { dst.fill(3); Ok(()) }).unwrap();
        assert_eq!(out,[3;4096]);
    }
    #[test]
    fn random_unplanned_reads_do_not_retain_payload() {
        let cache=Shared::default();
        let s=source(1);
        let mut out=[0u8;4096];
        for at in [0,700000,8192,300000] {
            read_cached(&cache,&s,at,&mut out,None,|at,dst| { fill(at,dst);Ok(()) }).unwrap();
        }
        let state=cache.state.lock().unwrap();
        assert!(state.windows.is_empty());
        assert!(state.flights.is_empty());
    }
    #[test]
    fn bounded_windows_and_invalid_hint() {
        let cache=Shared::default();
        let mut out=[0u8;4096];
        for id in 1..=16 {
            read_cached(&cache,&source(id),0,&mut out,Some(8192),|at,dst| {fill(at,dst); Ok(())}).unwrap();
        }
        assert_eq!(cache.state.lock().unwrap().windows.len(),SLOTS);
        read_cached(&cache,&source(99),0,&mut out,Some(u64::MAX),|_,dst| {
            assert_eq!(dst.len(),4096); Ok(())
        }).unwrap();
    }
    #[test]
    fn concurrent_identical_reads_share_one_io() {
        use std::sync::atomic::AtomicUsize;
        let cache=Shared::default();
        let s=source(1);
        let calls=AtomicUsize::new(0);
        let (tx,rx)=std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let leader=scope.spawn(|| {
                let mut out=[0u8;4096];
                read_cached(&cache,&s,0,&mut out,None,|_,dst| {
                    calls.fetch_add(1,Relaxed);
                    tx.send(()).unwrap();
                    // Wait until a follower has registered, bounded for test failure.
                    let start=Instant::now();
                    while start.elapsed()<Duration::from_millis(150) {
                        if cache.state.lock().unwrap().flights.iter().any(|f| f.wanted) { break; }
                        std::thread::yield_now();
                    }
                    dst.fill(42); Ok(())
                }).unwrap();
                assert_eq!(out,[42;4096]);
            });
            rx.recv().unwrap();
            let mut out=[0u8;4096];
            read_cached(&cache,&s,0,&mut out,None,|_,dst| {
                calls.fetch_add(1,Relaxed); dst.fill(42); Ok(())
            }).unwrap();
            leader.join().unwrap();
            assert_eq!(out,[42;4096]);
        });
        assert_eq!(calls.load(Relaxed),1);
    }
}

#[cfg(test)]
mod opt_generic_io_tests {
    use super::*;

    #[test]
    fn mode_selection_is_explicit() {
        assert_eq!(parse_mode("auto", true), Mode::Generic);
        assert_eq!(parse_mode("auto", false), Mode::Off);
        assert_eq!(parse_mode("0", true), Mode::Off);
        assert_eq!(parse_mode("1", false), Mode::Generic);
        assert!(!parse_mode("bcpack", true).allows(false));
        assert!(parse_mode("bcpack", false).allows(true));
    }

    #[test]
    fn eight_contiguous_requests_fit_one_window() {
        let size = 16 * 1024;
        assert_eq!(demand_end(0, size, (1..10).map(|i| (i * size, size))), Some(8 * size));
    }

    #[test]
    fn generic_unplanned_reads_do_not_create_flights() {
        let shared = Shared::default();
        let source = Source { id: 1, len: Some(65536) };
        let mut out = [0; 4096];
        read_cached_policy(&shared, &source, 0, &mut out, None, (GENERIC_WAIT, false), |_, dst| {
            assert!(shared.state.lock().unwrap().flights.is_empty());
            dst.fill(7);
            Ok(())
        }).unwrap();
        assert_eq!(out, [7; 4096]);
        assert!(shared.state.lock().unwrap().windows.is_empty());
    }

    #[test]
    fn generic_group_failure_retries_exact_range() {
        let shared = Shared::default();
        let source = Source { id: 7, len: Some(65536) };
        let mut out = [0; 4096];
        let mut lengths = Vec::new();
        read_cached_policy(&shared, &source, 0, &mut out, Some(8192),
                           (GENERIC_WAIT, false), |_, dst| {
            lengths.push(dst.len());
            if dst.len() > 4096 { return Err(-1); }
            dst.fill(23);
            Ok(())
        }).unwrap();
        assert_eq!(lengths, vec![8192, 4096]);
        assert_eq!(out, [23; 4096]);
        assert!(shared.state.lock().unwrap().flights.is_empty());
    }

    #[test]
    fn generic_queued_ranges_reuse_exact_bytes() {
        let shared = Shared::default();
        let source = Source { id: 1, len: Some(256 * 1024) };
        let mut out = [0; 16384];
        let mut calls = 0;
        for i in 0..8u64 {
            let offset = i * 16384;
            let hint = (i == 0).then_some(131072);
            read_cached_policy(&shared, &source, offset, &mut out, hint, (GENERIC_WAIT, false), |at, dst| {
                calls += 1;
                for (n, b) in dst.iter_mut().enumerate() { *b = ((at + n as u64) % 251) as u8; }
                Ok(())
            }).unwrap();
            assert!(out.iter().enumerate().all(|(n, &b)| b == ((offset + n as u64) % 251) as u8));
        }
        assert_eq!(calls, 1);
    }
}
