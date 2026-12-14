//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

// Small pools start with smaller heaps. Busy pools grow back to the existing
// batch size to amortize CreateHeap calls. All pieces retain STEP alignment.
fn heap_size(adaptive: bool, card: bool, budget: u64, len: u64, live: usize) -> u64 {
    if !adaptive { return HEAP; }
    if card && crate::cardmem::compact_budget(budget) {
        return if len <= (8 << 20) { 32 << 20 } else { 64 << 20 };
    }
    match (card, live) {
        (false, 0) if len <= 8 << 20 => 32 << 20,
        (_, 0 | 1) => 64 << 20,
        _ => HEAP,
    }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    size: u64,
    empty_since: Option<Instant>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
    Pool { heaps: Vec::new(), refused: false },
]);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

// Called with POOLS held. A heap with too few free bytes cannot contain
// the requested interval. For mixed sizes, fill live heaps before spares.
impl Pool {
    fn reuse(&mut self, len: u64, adaptive: bool) -> Option<(ID3D12Heap, usize, u64)> {
        let mut best: Option<(bool, u64, usize, u64, u64)> = None;
        for (i, entry) in self.heaps.iter().enumerate() {
            let Some(h) = entry else { continue };
            let key = (adaptive && h.empty(), h.free_bytes);
            if h.free_bytes < len || best.is_some_and(|b| key >= (b.0, b.1)) { continue; }
            let fit = if adaptive {
                h.free.iter().filter(|&(_, &n)| n >= len).take(16).min_by_key(|&(_, &n)| n)
            } else {
                h.free.iter().find(|&(_, &n)| n >= len)
            };
            if let Some((&at, &n)) = fit {
                best = Some((key.0, key.1, i, at, n));
                if !key.0 && key.1 == len { break; }
            }
        }
        let (_, _, i, at, n) = best?;
        let h = self.heaps[i].as_mut()?;
        h.free.remove(&at);
        if n > len { h.free.insert(at + len, n - len); }
        h.free_bytes -= len;
        h.empty_since = None;
        Some((h.heap.clone(), i, at))
    }
}

/// Create outside the pool lock, then recheck for a concurrently returned
/// piece. Only installed heaps contribute to the reserved byte counter.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let budget = crate::cardmem::allocator_budget_hint();
    let adaptive = if kind == Kind::Card { crate::cardmem::compact_allocator() }
        else { crate::staging::opt_unified_enabled() };
    let size = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(piece) = pool.reuse(len, adaptive) { return Some(piece); }
        if pool.refused { return None; }
        let live = pool.heaps.iter().flatten().count();
        heap_size(adaptive, kind == Kind::Card, budget, len, live)
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let started = (kind == Kind::Card).then(Instant::now);
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    if let Some(started) = started {
        let us = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        OPT_CARD_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        OPT_CARD_CREATE_US.fetch_add(us, Ordering::Relaxed);
        OPT_CARD_CREATE_MAX_US.fetch_max(us, Ordering::Relaxed);
    }
    let Some(heap) = made.ok().and(heap) else {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(piece) = pool.reuse(len, adaptive) { return Some(piece); }
        if !pool.refused {
            pool.refused = true;
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    if kind == Kind::Card {
        OPT_CARD_CREATED.fetch_add(1, Ordering::Relaxed);
        OPT_CARD_CREATED_BYTES.fetch_add(size, Ordering::Relaxed);
    }
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let mut free = BTreeMap::new();
    if size > len {
        free.insert(len, size - len);
    }
    let made = Heap { heap: heap.clone(), free, free_bytes: size - len, size, empty_since: None };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    if adaptive && let Some(piece) = pool.reuse(len, adaptive) {
        // Release both local COM references after leaving the lock.
        drop(pools);
        return Some(piece);
    }
    crate::hostmem::heap_of_pieces(kind.place(), size);
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, mut at: u64, mut len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        if h.empty() { h.empty_since = Some(Instant::now()); }
        let other_empty = || pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty));
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty) && other_empty() {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

// Release only completely empty spares after a grace period. All active
// pieces retain their original lifetime. No explicit GPU wait.
const OPT_SPARE_AGE: Duration = Duration::from_secs(30);
static OPT_CPU_TRIMMED: AtomicU64 = AtomicU64::new(0);

fn can_trim(size: u64, free: u64, age: Option<Duration>, grace: Duration) -> bool {
    free == size && age.is_some_and(|a| a >= grace)
}

static OPT_CARD_CREATE_CALLS: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_CREATE_US: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_CREATE_MAX_US: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_CREATED: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_CREATED_BYTES: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_TRIMMED: AtomicU64 = AtomicU64::new(0);
static OPT_CARD_TRIM_COUNT: AtomicU64 = AtomicU64::new(0);
const CARD_SPARE_AGE: Duration = Duration::from_secs(5);

// Called from the once-a-second maintenance path, not from resource creation.
// Only a completely returned spare can be detached; never wait for a fence
// here or touch resources with outstanding pieces. Drop outside POOLS.
pub(crate) fn opt_trim_card_spare(system: u64, used: u64) {
    if !crate::cardmem::compact_allocator() { return; }
    let hint = crate::cardmem::allocator_budget_hint();
    let budget = if hint == 0 { system } else { system.min(hint) };
    let pressure = budget != 0 && used >= crate::cardmem::diagnostic_target(system);
    let grace = if pressure { CARD_SPARE_AGE } else { OPT_SPARE_AGE };
    let released = {
        let Ok(mut pools) = POOLS.try_lock() else { return; };
        let now = Instant::now();
        let pool = &mut pools[Kind::Card as usize];
        pool.heaps.iter_mut().find(|entry| entry.as_ref().is_some_and(|h| {
            can_trim(h.size, h.free_bytes, h.empty_since.map(|t| now.saturating_duration_since(t)), grace)
        })).and_then(Option::take)
    };
    if let Some(heap) = released {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Card, heap.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        OPT_CARD_TRIMMED.fetch_add(heap.size, Ordering::Relaxed);
        OPT_CARD_TRIM_COUNT.fetch_add(1, Ordering::Relaxed);
        drop(heap);
    }
}

// Exact logical suballocator accounting, not a measurement of residency.
// Separate wholly empty heaps from holes inside live heaps; the latter
// cannot be freed without resource relocation. Skip a busy lock.
pub(crate) fn opt_allocator_sample(sample_ms: u64) {
    let stats = {
        let Ok(pools) = POOLS.try_lock() else { return; };
        let mut s = [0u64; 7];
        for h in pools[Kind::Card as usize].heaps.iter().flatten() {
            s[0] += 1;
            s[1] += h.size;
            s[2] += h.free_bytes;
            if h.empty() { s[3] += h.size; }
            else {
                let largest = h.free.values().copied().max().unwrap_or(0);
                s[4] += h.free_bytes;
                s[5] += h.free_bytes.saturating_sub(largest);
                s[6] = s[6].max(largest);
            }
        }
        s
    };
    let [tex_reserved, tex_taken] = crate::texheap::bytes().unwrap_or_default();
    tracing::info!(sample_ms, adaptive = crate::cardmem::compact_allocator(), budget_hint = crate::cardmem::allocator_budget_hint(),
        card_heap_count = stats[0], card_heap_reserved = stats[1], card_heap_free = stats[2],
        card_heap_empty = stats[3], card_heap_partial_free = stats[4],
        card_heap_free_outside_largest_per_heap = stats[5], card_heap_largest_partial_range = stats[6],
        card_heap_create_calls = OPT_CARD_CREATE_CALLS.load(Ordering::Relaxed),
        card_heap_create_us = OPT_CARD_CREATE_US.load(Ordering::Relaxed),
        card_heap_create_max_us = OPT_CARD_CREATE_MAX_US.load(Ordering::Relaxed),
        card_heaps_created = OPT_CARD_CREATED.load(Ordering::Relaxed),
        card_heaps_created_bytes = OPT_CARD_CREATED_BYTES.load(Ordering::Relaxed),
        card_spares_trimmed = OPT_CARD_TRIM_COUNT.load(Ordering::Relaxed),
        card_spare_trim_bytes = OPT_CARD_TRIMMED.load(Ordering::Relaxed),
        texture_block_bytes = crate::texheap::block_size(), texture_heap_reserved = tex_reserved,
        texture_heap_taken = tex_taken, texture_heap_free = tex_reserved.saturating_sub(tex_taken),
        "N_VICE_GPU_ALLOCATOR");
}

pub(crate) fn opt_trim_cpu_spare() {
    if !crate::staging::opt_unified_enabled() { return; }
    let released = {
        let Ok(mut pools) = POOLS.try_lock() else { return; };
        let now = Instant::now();
        pools[1..].iter_mut().find_map(|pool| {
            let i = pool.heaps.iter().position(|entry| entry.as_ref().is_some_and(|h| {
                can_trim(h.size, h.free_bytes, h.empty_since.map(|t| now.saturating_duration_since(t)), OPT_SPARE_AGE)
            }))?;
            pool.heaps[i].take()
        })
    };
    if let Some(heap) = released {
        crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, heap.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        OPT_CPU_TRIMMED.fetch_add(heap.size, Ordering::Relaxed);
        drop(heap);
    }
}

pub(crate) fn opt_trimmed_bytes() -> u64 {
    OPT_CPU_TRIMMED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod opt_unified_tests {
    use super::*;
    #[test]
    fn only_fully_empty_aged_heaps_can_trim() {
        assert!(!can_trim(HEAP, HEAP, None, OPT_SPARE_AGE));
        assert!(!can_trim(HEAP, HEAP, Some(Duration::from_secs(29)), OPT_SPARE_AGE));
        assert!(can_trim(HEAP, HEAP, Some(Duration::from_secs(30)), OPT_SPARE_AGE));
        assert!(!can_trim(HEAP, HEAP - STEP, Some(Duration::from_secs(300)), OPT_SPARE_AGE));
        assert!(can_trim(32 << 20, 32 << 20, Some(CARD_SPARE_AGE), CARD_SPARE_AGE));
        assert!(!can_trim(64 << 20, 32 << 20, Some(CARD_SPARE_AGE), CARD_SPARE_AGE));
    }
    #[test]
    fn compact_sizes_keep_alignment_and_fit_every_supported_piece() {
        for len in (STEP..=MOST).step_by(STEP as usize) {
            for card in [false, true] {
                for live in [0, 1, 2, 20] {
                    for budget in [0, 7 << 30, 15 << 30] {
                        let size = heap_size(true, card, budget, len, live);
                        assert!(size >= len && size.is_multiple_of(STEP) && size <= HEAP);
                        assert_eq!(heap_size(false, card, budget, len, live), HEAP);
                    }
                }
            }
        }
        assert_eq!(heap_size(true, true, 7 << 30, 8 << 20, 5), 32 << 20);
        assert_eq!(heap_size(true, true, 7 << 30, MOST, 5), 64 << 20);
        assert_eq!(heap_size(true, true, 15 << 30, MOST, 2), HEAP);
    }

    // Run in a fresh process, as the allocator caches its settings once.
    #[test]
    #[ignore = "requires a D3D12 adapter and isolated allocator pools"]
    fn device_pool_probe() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap(); }
        let device = device.unwrap();
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1().unwrap() };
        let adapter: IDXGIAdapter3 = unsafe { factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap() };
        let usage = || unsafe {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info).unwrap();
            info.CurrentUsage
        };
        let mut group = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        let mut heap = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
        unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, (&raw mut group).cast(), size_of_val(&group) as u32).unwrap();
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, (&raw mut heap).cast(), size_of_val(&heap) as u32).unwrap();
            let name = adapter.GetDesc1().unwrap().Description;
            println!("adapter={} atomic64_group={} atomic64_heap={}", String::from_utf16_lossy(&name).trim_end_matches(char::from(0)),
                group.AtomicInt64OnGroupSharedSupported.as_bool(), heap.AtomicInt64OnDescriptorHeapResourceSupported.as_bool());
        }
        crate::cardmem::publish_allocator_budget(15 << 30);
        let before = usage();
        let mut bytes = [0; 4];
        for (kind, len) in [(Kind::Card, 4 << 20), (Kind::Upload, 4 << 20), (Kind::ReadBack, 1 << 20), (Kind::Shared, 16 << 20)] {
            let (heap, i, at) = take(&device, kind, len).expect("create heap");
            bytes[kind as usize] = unsafe { heap.GetDesc() }.SizeInBytes;
            let (_, j, b) = take(&device, kind, STEP).unwrap();
            assert_eq!((i, at, b), (j, 0, len));
            put_back(kind as usize, i, at, len);
            put_back(kind as usize, i, b, STEP);
            let pools = pools();
            let spare = pools[kind as usize].heaps[i].as_ref().unwrap();
            assert!(spare.empty());
            assert_eq!(spare.free.len(), 1);
        }
        println!("heap_bytes={bytes:?} dxgi_local_delta={}", usage().saturating_sub(before));
        assert_eq!(bytes[0], if crate::cardmem::compact_allocator() { 64 } else { 128 } << 20);
        assert_eq!(bytes[1..].iter().sum::<u64>(), if crate::staging::opt_unified_enabled() { 128 } else { 384 } << 20);
    }

    #[test]
    fn sparse_pool_reservations() {
        let requests = [(true, 4 << 20), (false, 4 << 20), (false, 1 << 20), (false, 16 << 20)];
        let total = |mode| requests.iter().map(|&(card, n)| heap_size(mode, card, 15 << 30, n, 0)).sum::<u64>();
        assert_eq!(total(false), 512 << 20);
        assert_eq!(total(true), 192 << 20);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}
