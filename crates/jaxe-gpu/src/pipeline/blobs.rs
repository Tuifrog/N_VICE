//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry is `blobs/<first two hex digits>/<the rest>` beside the
//!   library's file: a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - On native Windows with a valid driver key, a primary miss or damaged
//!   file may consult the upstream `blobs` folder. Its file is read-only;
//!   successful host creation permits optional promotion to the scoped
//!   namespace. Promotion never waits for capacity in the writer queue.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The cache's folder for pipelines: the entries in `blobs/` under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The entries' folder: one of its own with the GPU capture library in
/// the process, which the host takes no other run's pipelines with
/// (`crate::pix`), and under vkd3d-proton one for each host the blobs are
/// made for ([`vkd3d_host`]).
fn entries() -> Option<PathBuf> {
    static ENTRIES: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get()?;
    Some(
        ENTRIES
            .get_or_init(|| {
                if crate::pix::capturing() {
                    dir.join("blobs-pix")
                } else if let Some(host) = vkd3d_host() {
                    dir.join(format!("blobs-{host}"))
                } else if let Some(key) = native_driver_key() {
                    let folder = format!("blobs-win-{key}");
                    tracing::info!(%folder, legacy_fallback = legacy_enabled(), "JAXE_OPT_CACHE driver-scoped PSO storage");
                    dir.join(folder)
                } else {
                    tracing::info!("JAXE_OPT_CACHE legacy PSO storage (no driver inventory key)");
                    dir.join("blobs")
                }
            })
            .clone(),
    )
}

// The launcher hashes the installed display-driver inventory. Do not accept
// arbitrary path components; without it, retain upstream behavior.
fn native_driver_key() -> Option<String> {
    if crate::host::on_wine() { return None; }
    let key = std::env::var("JAXE_OPT_DRIVER_KEY").ok()?;
    valid_driver_key(&key).then(|| key.to_ascii_lowercase())
}
fn valid_driver_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

// Only native Windows driver-scoped storage may consult the upstream folder.
// Never mix PIX, Wine/vkd3d or different driver-scoped folders. With no key
// the existing upstream namespace remains the sole source and destination.
fn legacy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var_os("JAXE_OPT_LEGACY_PSO_CACHE").is_some_and(|v| v == "0"))
}

fn legacy_dir_for(primary: &Path) -> Option<PathBuf> {
    let key = primary.file_name()?.to_str()?.strip_prefix("blobs-win-")?;
    if !valid_driver_key(key) { return None; }
    Some(primary.parent()?.join("blobs"))
}

fn legacy_dir() -> Option<PathBuf> {
    if !legacy_enabled() { return None; }
    legacy_dir_for(&entries()?)
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes =
                unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    super::hot::save();
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
pub(crate) fn prepare_host() {
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] jaxe_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = jaxe_tracy::Zone::at(match what {
        "load" => jaxe_tracy::location!("pipeline: load"),
        _ => jaxe_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Whether the entry named `name` is queued for the writer or on disk at
/// its full header's length (a damaged one is found when it is read).
fn on_disk(name: &str) -> bool {
    if QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains_key(name)) {
        return true;
    }
    entries().is_some_and(|dir| std::fs::metadata(path_of(&dir, name)).is_ok_and(|m| m.len() > HEADER as u64))
}

// Keep the checked disk allocation intact until the driver returns. A
// promoted entry shares that allocation with the writer. Fresh driver blobs
// have no file header and still require one copy out of ID3DBlob.
#[derive(Clone)]
enum Payload {
    Disk(Arc<Vec<u8>>),
    Fresh(Arc<[u8]>),
}
impl std::ops::Deref for Payload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Disk(bytes) => &bytes[HEADER..],
            Self::Fresh(bytes) => bytes,
        }
    }
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Payload),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(name: &str) -> Found {
    if let Some(blob) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|q| q.get(name)) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = entries() else { return Found::Absent };
    read_entry(&dir, name)
}

// Both tiers share the same upstream key and integrity checks. A matching
// key/hash is not evidence of adapter compatibility; only create(Some(...))
// succeeding establishes that for the current pipeline/device.
fn decode_entry(bytes: Vec<u8>) -> Found {
    let whole = bytes.len() > HEADER
        && &bytes[..8] == TAG
        && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
        && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
    if whole { Found::Blob(Payload::Disk(Arc::new(bytes))) } else { Found::Damaged }
}

fn read_entry(dir: &Path, name: &str) -> Found {
    let _zone = jaxe_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let bytes = std::fs::read(path_of(dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => decode_entry(bytes),
    };
    COUNTS.read.add(began.elapsed());
    found
}

// Cumulative per-process cache hierarchy telemetry. No directory enumeration,
// in-memory index of every legacy file, or persistent negative cache.
static PRIMARY_FOUND: AtomicU64 = AtomicU64::new(0);
static PRIMARY_ABSENT: AtomicU64 = AtomicU64::new(0);
static PRIMARY_DAMAGED: AtomicU64 = AtomicU64::new(0);
static LEGACY_FOUND: AtomicU64 = AtomicU64::new(0);
static LEGACY_ABSENT: AtomicU64 = AtomicU64::new(0);
static LEGACY_DAMAGED: AtomicU64 = AtomicU64::new(0);
static LEGACY_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static LEGACY_REFUSED: AtomicU64 = AtomicU64::new(0);
static PROMOTION_QUEUED: AtomicU64 = AtomicU64::new(0);
static PROMOTION_SKIPPED: AtomicU64 = AtomicU64::new(0);
static LEGACY_READ: Timed = Timed::new();

fn lookup(name: &str) -> (Found, bool, bool) {
    let primary = read(name);
    let replace_primary = match primary {
        Found::Blob(blob) => {
            PRIMARY_FOUND.fetch_add(1, Relaxed);
            return (Found::Blob(blob), false, false);
        }
        Found::Absent => { PRIMARY_ABSENT.fetch_add(1, Relaxed); false }
        Found::Damaged => { PRIMARY_DAMAGED.fetch_add(1, Relaxed); true }
    };
    if let Some(dir) = legacy_dir() {
        let began = Instant::now();
        let found = read_entry(&dir, name);
        LEGACY_READ.add(began.elapsed());
        match found {
            Found::Blob(blob) => {
                LEGACY_FOUND.fetch_add(1, Relaxed);
                return (Found::Blob(blob), true, replace_primary);
            }
            Found::Absent => { LEGACY_ABSENT.fetch_add(1, Relaxed); }
            Found::Damaged => { LEGACY_DAMAGED.fetch_add(1, Relaxed); }
        }
    }
    (if replace_primary { Found::Damaged } else { Found::Absent }, false, replace_primary)
}

// A lost/reset/hung device, driver-internal failure or OOM is not a cache
// incompatibility. Do not introduce a new retry after a legacy attempt in
// these cases. The established primary-cache error policy is unchanged.
fn legacy_retryable(code: u32) -> bool {
    !matches!(code, 0x887a0005 | 0x887a0006 | 0x887a0007 | 0x887a0020 | 0x8007000e)
}

pub(super) fn report_hierarchy() {
    tracing::info!(
        primary_found = PRIMARY_FOUND.load(Relaxed), primary_absent = PRIMARY_ABSENT.load(Relaxed),
        primary_damaged = PRIMARY_DAMAGED.load(Relaxed), legacy_found = LEGACY_FOUND.load(Relaxed),
        legacy_absent = LEGACY_ABSENT.load(Relaxed), legacy_damaged = LEGACY_DAMAGED.load(Relaxed),
        legacy_accepted = LEGACY_ACCEPTED.load(Relaxed), legacy_refused = LEGACY_REFUSED.load(Relaxed),
        promotion_queued = PROMOTION_QUEUED.load(Relaxed), promotion_skipped = PROMOTION_SKIPPED.load(Relaxed),
        legacy_read = %LEGACY_READ.text(), writer_queue = COUNTS.queue.load(Relaxed),
        writer_queue_bytes = QUEUED_BYTES.load(Relaxed), "JAXE_OPT_PSO_CACHE_HIERARCHY"
    );
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Blobs handed to the writer and not on disk yet, by name: a second
/// pipeline of the same name meanwhile is given this one.
static QUEUED: Mutex<Option<HashMap<String, Payload>>> = Mutex::new(None);
// Charge the payload once (map/channel share its Arc). Bound queued payloads,
// not driver allocations or the transient blob held by each producer.
static QUEUED_BYTES: AtomicU64 = AtomicU64::new(0);
static QUEUED_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
static SPACE: Condvar = Condvar::new();
fn queue_limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mib = std::env::var("JAXE_OPT_BLOB_QUEUE_MIB").ok()
            .and_then(|s| s.parse::<u64>().ok()).unwrap_or(256).clamp(32, 2048);
        let bytes = mib * (1 << 20);
        tracing::info!(bytes, "JAXE_OPT_CACHE writer payload limit");
        bytes
    })
}
// An unusually large single blob can pass through an otherwise empty queue.
fn room(used: u64, incoming: u64, limit: u64) -> bool {
    used == 0 || used.checked_add(incoming).is_some_and(|sum| sum <= limit)
}
pub(crate) fn memory_stats() -> [u64; 6] {
    [QUEUED_BYTES.load(Relaxed), QUEUED_PEAK_BYTES.load(Relaxed),
     LOADED.load(Relaxed), MADE.load(Relaxed), COUNTS.written.load(Relaxed),
     COUNTS.write_failed.load(Relaxed)]
}

/// The existing blob-only skip policy, also usable before creating the
/// native root signature. Required and selected PSOs never take this path.
pub(super) fn warming() -> bool { WARMING.get().0 }

pub(super) fn skip_warm(name: &str, kind: &str) -> bool {
    if WARMING.get().0 && kind != "compute" && on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

// A repeat offline warm does not need to instantiate an already persisted
// compute PSO. Unlike the legacy graphics warm, require the full integrity
// check and a driver-scoped namespace; never trust a mere file length or a
// queued (not yet persisted) payload. Actual gameplay still asks the driver.
static OFFLINE_COMPUTE_REUSED: AtomicU64 = AtomicU64::new(0);
pub(super) fn offline_compute_reused() -> u64 { OFFLINE_COMPUTE_REUSED.load(Relaxed) }
pub(super) fn offline_compute_reuse_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !crate::pix::capturing() && native_driver_key().is_some()
        && !std::env::var_os("N_VICE_OFFLINE_REVALIDATE").is_some_and(|v| v == "1"))
}
fn offline_compute_allowed(offline: bool, warm: bool, scoped: bool) -> bool {
    offline && warm && scoped
}
pub(super) fn skip_offline_compute(name: &str) -> bool {
    let offline = super::make::offline_precompile();
    let warm = warming();
    let scoped = offline && warm && offline_compute_reuse_enabled();
    if !offline_compute_allowed(offline, warm, scoped) {
        return false;
    }
    let Some(dir) = entries() else { return false; };
    if !matches!(read_entry(&dir, name), Found::Blob(_)) { return false; }
    WARMING.set((true, true));
    OFFLINE_COMPUTE_REUSED.fetch_add(1, Relaxed);
    PASSED_OVER.fetch_add(1, Relaxed);
    true
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    if skip_warm(name, kind) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let (entry, from_legacy, replace_primary) = lookup(name);
    let (found, replace) = match entry {
        Found::Blob(blob) => {
            let (made, driver_elapsed) = super::adaptive::driver(KINDS[kind], name, true, || {
                let _call = call("load", name);
                create(Some(&blob))
            });
            match made {
                Ok(pso) => {
                    super::adaptive::note_creation_cost(KINDS[kind], driver_elapsed);
                    COUNTS.with_blob[kind].add(driver_elapsed);
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    if from_legacy {
                        LEGACY_ACCEPTED.fetch_add(1, Relaxed);
                        // Promote only after successful creation. Optional work must
                        // never wait for writer capacity or modify the legacy file.
                        if queue(name, blob, replace_primary, false) {
                            PROMOTION_QUEUED.fetch_add(1, Relaxed);
                        } else {
                            PROMOTION_SKIPPED.fetch_add(1, Relaxed);
                        }
                    }
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    if from_legacy {
                        LEGACY_REFUSED.fetch_add(1, Relaxed);
                        if !legacy_retryable(e.code().0 as u32) { return Err(e); }
                    }
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    // A primary driver rejection goes directly to the existing
                    // uncached path: trying a second possibly identical blob can
                    // add seconds of driver latency. A rejected legacy blob is
                    // never removed or overwritten.
                    (format!("{} blob refused: {e}", if from_legacy { "legacy" } else { "primary" }),
                     !from_legacy || replace_primary)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let (pso, driver_elapsed) = super::adaptive::driver(KINDS[kind], name, false, || {
        let _call = call("make", name);
        create(None)
    });
    let pso = pso?;
    super::adaptive::note_creation_cost(KINDS[kind], driver_elapsed);
    COUNTS.without[kind].add(driver_elapsed);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if DIR.get().is_none() {
        return Ok(pso);
    }
    let asked = Instant::now();
    let getting = jaxe_tracy::zone!("pipeline blob: get from the host");
    // SAFETY: a live pipeline; the blob is copied out before it is let go.
    let blob = unsafe { pso.GetCachedBlob() }.map(|blob| {
        // SAFETY: the blob's own bytes, alive until it is released.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        Payload::Fresh(Arc::<[u8]>::from(bytes))
    });
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => { let _ = queue(name, blob, replace, true); }
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { name: String, blob: Payload, replace: bool },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Hands `blob` to the writer.
fn queue(name: &str, blob: Payload, replace: bool, wait_for_space: bool) -> bool {
    let size = blob.len() as u64;
    let limit = queue_limit();
    let began = Instant::now();
    let mut queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if ENDING.load(Relaxed) { return false; }
        // The same name already has one writer job; do not overwrite its charge.
        if queued.as_ref().is_some_and(|q| q.contains_key(name)) { return false; }
        if !wait_for_space && size > limit { return false; }
        if room(QUEUED_BYTES.load(Relaxed), size, limit) { break; }
        if !wait_for_space { return false; }
        let left = Duration::from_secs(5).saturating_sub(began.elapsed());
        if left.is_zero() {
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!("JAXE_OPT_CACHE writer backpressure timed out; this blob will be regenerated next run");
            }
            return false;
        }
        queued = SPACE.wait_timeout(queued, left).unwrap_or_else(|e| e.into_inner()).0;
    }
    queued.get_or_insert_with(HashMap::new).insert(name.to_owned(), blob.clone());
    let bytes = QUEUED_BYTES.fetch_add(size, Relaxed) + size;
    QUEUED_PEAK_BYTES.fetch_max(bytes, Relaxed);
    COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    drop(queued);
    if !send(Job::Entry { name: name.to_owned(), blob, replace }) {
        forget(name);
        return false;
    }
    true
}

/// The entry named `name` is no longer in the queue.
fn forget(name: &str) {
    let mut queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(blob) = queued.as_mut().and_then(|q| q.remove(name)) {
        QUEUED_BYTES.fetch_sub(blob.len() as u64, Relaxed);
        COUNTS.queue.fetch_sub(1, Relaxed);
    }
    SPACE.notify_all();
}

/// Sends `job` to the writer, started on first use; whether it went.
fn send(job: Job) -> bool {
    // Ending: no new entries ([`end`]); their pipelines are made again by the next run.
    if ENDING.load(Relaxed) && matches!(job, Job::Entry { .. }) {
        return false;
    }
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("jaxe-pipeline-blobs".into()).spawn(move || {
            // At normal priority: at below normal it starved while every core compiled, its queue grew to
            // thousands, and a crash lost them all. A write is cheap next to a compile.
            let mut raised = false;
            for job in jobs {
                // At the end ([`end`]) the writer runs at normal priority: what it still holds is otherwise lost.
                if !raised && ENDING.load(Relaxed) {
                    raised = true;
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
                    }
                }
                match job {
                    Job::Entry { name, blob, replace } => {
                        write(&name, &blob, replace);
                        forget(&name);
                    }
                    Job::Created => {
                        save_created();
                        say("a save of the list");
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

/// Writes the entry named `name` (the writer's thread): to a temporary
/// name beside it, renamed over it when whole.
fn write(name: &str, blob: &[u8], replace: bool) {
    let Some(dir) = entries() else { return };
    let _zone = jaxe_tracy::zone!("pipeline blob: write");
    let path = path_of(&dir, name);
    if !replace && path.is_file() {
        return;
    }
    let began = Instant::now();
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    let nonce = NEXT_TMP.fetch_add(1, Relaxed);
    let tmp = path.with_extension(format!("tmp-{}-{nonce}", std::process::id()));
    let mut owns_tmp = false;
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            owns_tmp = true;
            file.write_all(&header(blob))?;
            file.write_all(blob)
        })
        .and_then(|()| std::fs::rename(&tmp, &path));
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            if owns_tmp { let _ = std::fs::remove_file(&tmp); }
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && !super::hot::dirty() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

/// Set at the end: the writer goes to normal priority.
static ENDING: AtomicBool = AtomicBool::new(false);

/// At the end (`end_title`): stops taking new entries (the workers still compiling would fill the queue for as long
/// as they run) and waits until what is queued is written: at most 15 s, given up after 3 s without progress.
pub(crate) fn end() {
    {
        let _queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
        ENDING.store(true, Relaxed);
        SPACE.notify_all();
    }
    let began = Instant::now();
    let at_start = COUNTS.queue.load(Relaxed);
    let mut last = (at_start, Instant::now());
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(20));
        let now = COUNTS.queue.load(Relaxed);
        if now < last.0 {
            last = (now, Instant::now());
        } else if last.1.elapsed() > Duration::from_secs(3) {
            break;
        }
    }
    tracing::info!(
        queued_at_the_end = at_start,
        left = COUNTS.queue.load(Relaxed),
        ms = began.elapsed().as_millis() as u64,
        "pipeline blobs: the writer's queue written before the end"
    );
    say("the end");
    report_hierarchy();
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::info!(
        at,
        queued_bytes = QUEUED_BYTES.load(Relaxed),
        queued_peak_bytes = QUEUED_PEAK_BYTES.load(Relaxed),
        compute_loaded = COUNTS.with_blob[0].n(), graphics_loaded = COUNTS.with_blob[1].n(), mesh_loaded = COUNTS.with_blob[2].n(),
        compute_made = COUNTS.without[0].n(), graphics_made = COUNTS.without[1].n(), mesh_made = COUNTS.without[2].n(),
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod opt_cache_tests {
    use super::*;
    #[test]
    fn queue_bounds() {
        assert!(room(0, 1000, 256));
        assert!(room(128, 128, 256));
        assert!(!room(128, 129, 256));
        assert!(!room(u64::MAX, 1, u64::MAX));
    }
    #[test]
    fn legacy_scope_is_native_only() {
        let base = Path::new("pipelines");
        let scoped = base.join(format!("blobs-win-{}", "a".repeat(64)));
        assert_eq!(legacy_dir_for(&scoped), Some(base.join("blobs")));
        for folder in ["blobs", "blobs-pix", "blobs-1234567890abcdef", "blobs-win-invalid"] {
            assert_eq!(legacy_dir_for(&base.join(folder)), None);
        }
    }
    #[test]
    fn driver_and_promotion_share_checked_file_bytes() {
        let data = vec![0x97; 1024*1024];
        let mut file = header(&data).to_vec();
        file.extend_from_slice(&data);
        let ptr = file[HEADER..].as_ptr();
        let Found::Blob(blob) = decode_entry(file) else { panic!("valid entry") };
        let queued = blob.clone();
        assert_eq!(blob.as_ptr(), ptr);
        drop(blob);
        assert_eq!(queued.as_ptr(), ptr);
        assert_eq!(&*queued, &data);
        assert_eq!(header(&queued), header(&data));
    }
    #[test]
    fn compute_reuse_is_offline_warm_and_driver_scoped_only() {
        for offline in [false,true] {
            for warm in [false,true] {
                for scoped in [false,true] {
                    assert_eq!(offline_compute_allowed(offline,warm,scoped),offline && warm && scoped);
                }
            }
        }
    }
    #[test]
    fn cache_header_validation() {
        let payload = b"synthetic test data, not a native PSO";
        let mut bytes = header(payload).to_vec();
        bytes.extend_from_slice(payload);
        match decode_entry(bytes.clone()) {
            Found::Blob(blob) => assert_eq!(&*blob, payload),
            _ => panic!("valid payload rejected"),
        }
        assert!(matches!(decode_entry(bytes[..HEADER - 1].to_vec()), Found::Damaged));
        assert!(matches!(decode_entry(header(&[]).to_vec()), Found::Damaged));
        bytes[HEADER] ^= 1;
        assert!(matches!(decode_entry(bytes.clone()), Found::Damaged));
        bytes[HEADER] ^= 1;
        bytes[0] ^= 1;
        assert!(matches!(decode_entry(bytes.clone()), Found::Damaged));
    }
    #[test]
    fn legacy_error_policy() {
        assert!(legacy_retryable(0x887e0001));
        assert!(legacy_retryable(0x887e0002));
        assert!(legacy_retryable(0x80070057));
        for code in [0x887a0005, 0x887a0006, 0x887a0007, 0x887a0020, 0x8007000e] {
            assert!(!legacy_retryable(code));
        }
    }
    #[test]
    fn driver_key_is_safe() {
        assert!(valid_driver_key(&"aF".repeat(32)));
        assert!(!valid_driver_key("../blobs"));
        assert!(!valid_driver_key(&"z".repeat(64)));
    }
}
