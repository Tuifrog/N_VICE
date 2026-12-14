//! Opt-in, bounded native Mesh PSO library. Individual blobs remain authoritative
//! fallback. No library writes or StorePipeline calls in the render path.
use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};
use std::time::{Duration, Instant};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Graphics::Direct3D12::*;

const LIMIT: usize = 256;
const MAX_BLOB: usize = 32 * 1024 * 1024;
const MAX_FILE: usize = MAX_BLOB + LIMIT * 32 + 44;
const TAG: &[u8; 8] = b"NVLIB001";
const MIN_COST: Duration = Duration::from_millis(20);
struct Library {
    // The library may borrow the serialized bytes until its release. Field
    // order ensures that the COM interface drops before the backing allocation.
    native: ID3D12PipelineLibrary1,
    _backing: Box<[u8]>,
    device: ID3D12Device,
    path: PathBuf,
    names: BTreeSet<String>,
    rejected: BTreeSet<String>,
    pending: HashMap<String, (Duration, ID3D12PipelineState)>,
}
#[derive(Default)]
struct State { attempted: bool, library: Option<Library> }
static STATE: OnceLock<Mutex<State>> = OnceLock::new();
// hits, misses, rejects, bypass busy, queued, stored, store failures,
// load us, max load us, saved bytes, open us, save us.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("N_VICE_MESH_LIBRARY").is_some_and(|s| s == "1"))
        && !crate::host::on_wine() && !crate::pix::capturing()
}
fn state() -> &'static Mutex<State> { STATE.get_or_init(|| Mutex::new(State::default())) }
fn valid_name(s: &str) -> bool { s.len() == 32 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) }
fn decode(mut source: impl Read, length: usize) -> Option<(BTreeSet<String>, Box<[u8]>)> {
    if !(45..=MAX_FILE).contains(&length) { return None; }
    let mut header = [0u8; 12];
    source.read_exact(&mut header).ok()?;
    if &header[..8] != TAG { return None; }
    let count = u32::from_le_bytes(header[8..].try_into().ok()?) as usize;
    if count > LIMIT { return None; }
    let size = length.checked_sub(44 + count * 32)?;
    if !(1..=MAX_BLOB).contains(&size) { return None; }
    let mut index = vec![0u8; count*32];
    source.read_exact(&mut index).ok()?;
    let mut names = BTreeSet::new();
    for name in index.chunks_exact(32) {
        let name = std::str::from_utf8(name).ok()?;
        if !valid_name(name) || !names.insert(name.to_owned()) { return None; }
    }
    // The native library can hold this address until its own destruction.
    let mut blob = vec![0u8; size].into_boxed_slice();
    source.read_exact(&mut blob).ok()?;
    let mut digest = [0u8; 32];
    source.read_exact(&mut digest).ok()?;
    if source.read(&mut [0u8; 1]).ok()? != 0 { return None; }
    let mut hash = blake3::Hasher::new();
    hash.update(&header).update(&index).update(&blob);
    if hash.finalize().as_bytes() != &digest { return None; }
    Some((names, blob))
}
fn prefix(names: &BTreeSet<String>, size: usize) -> Option<Vec<u8>> {
    if names.len() > LIMIT || size == 0 || size > MAX_BLOB || !names.iter().all(|s| valid_name(s)) { return None; }
    let mut out = Vec::with_capacity(12 + names.len()*32);
    out.extend_from_slice(TAG);
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    for n in names { out.extend_from_slice(n.as_bytes()); }
    Some(out)
}
fn encode(mut dest: impl Write, prefix: &[u8], blob: &[u8]) -> std::io::Result<()> {
    let mut hash = blake3::Hasher::new();
    hash.update(prefix).update(blob);
    dest.write_all(prefix)?;
    dest.write_all(blob)?;
    dest.write_all(hash.finalize().as_bytes())
}
fn read(path: &Path) -> Option<(BTreeSet<String>, Box<[u8]>)> {
    let file = std::fs::File::open(path).ok()?;
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    decode(file, len)
}
fn path(device: &ID3D12Device) -> Option<PathBuf> {
    let key = std::env::var("JAXE_OPT_DRIVER_KEY").ok()?;
    if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
    // LUID isolates adapters within a boot. A changed LUID uses a new library;
    // D3D12 itself also validates the serialized payload against the driver.
    let luid = unsafe { device.GetAdapterLuid() };
    Some(super::blobs::dir()?.join("mesh-library-v1").join(format!("{}-{:08x}{:08x}.bin", key.to_ascii_lowercase(), luid.HighPart as u32, luid.LowPart)))
}
fn open(device: &ID3D12Device) -> Option<Library> {
    let path = path(device)?;
    let began = Instant::now();
    let mut feature = D3D12_FEATURE_DATA_SHADER_CACHE::default();
    unsafe { device.CheckFeatureSupport(D3D12_FEATURE_SHADER_CACHE, (&mut feature as *mut D3D12_FEATURE_DATA_SHADER_CACHE).cast(), size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() as u32) }.ok()?;
    if feature.SupportFlags.0 & D3D12_SHADER_CACHE_SUPPORT_LIBRARY.0 == 0 { return None; }
    let dev = device.cast::<ID3D12Device1>().ok()?;
    let (mut names, mut backing) = read(&path).unwrap_or_default();
    let native: ID3D12PipelineLibrary1 = match unsafe { dev.CreatePipelineLibrary(&backing) } {
        Ok(library) => library,
        Err(e) if !backing.is_empty() && retryable(e.code().0 as u32) => {
            tracing::warn!(error = %e, "N_VICE_MESH_LIBRARY serialized library refused; starting empty");
            names.clear(); backing = Box::default();
            unsafe { dev.CreatePipelineLibrary(&backing) }.ok()?
        }
        Err(e) => { tracing::warn!(error = %e, "N_VICE_MESH_LIBRARY unavailable"); return None; }
    };
    STATS[10].store(began.elapsed().as_micros() as u64, Relaxed);
    tracing::info!(path = %path.display(), entries = names.len(), bytes = backing.len(), "N_VICE_MESH_LIBRARY_OPEN");
    Some(Library { native, _backing: backing, device: device.clone(), path, names, rejected: BTreeSet::new(), pending: HashMap::new() })
}
fn retryable(code: u32) -> bool {
    // E_INVALIDARG, D3D12_ERROR_ADAPTER_NOT_FOUND and DRIVER_VERSION_MISMATCH.
    matches!(code, 0x80070057 | 0x887e0001 | 0x887e0002)
}
fn wide(name: &str) -> Vec<u16> { name.encode_utf16().chain([0]).collect() }
/// Open before draw preparation when the cache is already configured.
pub(super) fn prepare(device: &ID3D12Device) {
    if !enabled() || super::blobs::dir().is_none() { return; }
    let Ok(mut s) = state().try_lock() else { return; };
    if !s.attempted { s.attempted = true; s.library = open(device); }
}
/// Only a known name is attempted. Busy library never delays unrelated calls.
/// The caller owns all pointers in desc until this synchronous call returns.
pub(super) fn load(device: &ID3D12Device, name: &str, desc: &D3D12_PIPELINE_STATE_STREAM_DESC) -> Option<windows::core::Result<ID3D12PipelineState>> {
    if !enabled() || super::blobs::warming() || !valid_name(name) { return None; }
    let Ok(mut s) = state().try_lock() else { STATS[3].fetch_add(1, Relaxed); return None; };
    if !s.attempted {
        if super::blobs::dir().is_none() { return None; }
        s.attempted = true; s.library = open(device);
    }
    let lib = s.library.as_mut()?;
    if lib.device.as_raw() != device.as_raw() { return None; }
    if !lib.names.contains(name) || lib.rejected.contains(name) { STATS[1].fetch_add(1, Relaxed); return None; }
    let w = wide(name);
    let (result, elapsed) = super::adaptive::driver("mesh", name, true, || {
        unsafe { lib.native.LoadPipeline::<_, ID3D12PipelineState>(PCWSTR(w.as_ptr()), desc) }
    });
    let us = elapsed.as_micros() as u64;
    STATS[7].fetch_add(us, Relaxed); STATS[8].fetch_max(us, Relaxed);
    match result {
        Ok(pso) => { STATS[0].fetch_add(1, Relaxed); Some(Ok(pso)) }
        Err(e) => {
            STATS[2].fetch_add(1, Relaxed);
            tracing::warn!(key=name, error=%e, "N_VICE_MESH_LIBRARY_LOAD_REFUSED");
            if retryable(e.code().0 as u32) { lib.rejected.insert(name.to_owned()); None } else { Some(Err(e)) }
        }
    }
}
/// Retain at most LIMIT costly, successfully created objects for optional
/// storage at normal shutdown. No StorePipeline or disk call here.
pub(super) fn remember(device: &ID3D12Device, name: &str, pso: &ID3D12PipelineState, elapsed: Duration) {
    if !enabled() || super::blobs::warming() || elapsed < MIN_COST || !valid_name(name) { return; }
    let Ok(mut s) = state().try_lock() else { return; };
    let Some(lib) = s.library.as_mut() else { return; };
    if lib.device.as_raw() != device.as_raw() || lib.names.contains(name) || lib.pending.contains_key(name) || lib.names.len() >= LIMIT { return; }
    if lib.names.len()+lib.pending.len() >= LIMIT {
        let Some((lowest, cost)) = lib.pending.iter().min_by_key(|(_, (cost, _))| *cost).map(|(key,(cost,_))| (key.clone(), *cost)) else { return; };
        if elapsed <= cost { return; }
        let _ = lib.pending.remove(&lowest);
    }
    let _ = lib.pending.insert(name.to_owned(), (elapsed, pso.clone()));
    STATS[4].fetch_add(1, Relaxed);
}
fn publish(path: &Path, prefix: &[u8], bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| std::io::Error::other("library path has no parent"))?;
    std::fs::create_dir_all(parent)?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&temp)?;
    let result = encode(&mut file, prefix, bytes).and_then(|_| file.sync_all());
    drop(file);
    let result = result.and_then(|_| std::fs::rename(&temp, path));
    if result.is_err() { let _ = std::fs::remove_file(&temp); }
    result
}
/// Normal shutdown only. Never invoked from device-removal/fatal reporting.
pub(super) fn save() {
    if !enabled() { return; }
    let Ok(mut s) = state().try_lock() else { tracing::info!("N_VICE_MESH_LIBRARY_SAVE busy; preserving previous file"); return; };
    let Some(lib) = s.library.as_mut() else { return; };
    if lib.pending.is_empty() || unsafe { lib.device.GetDeviceRemovedReason() }.is_err() { return; }
    let began = Instant::now();
    let pending = std::mem::take(&mut lib.pending);
    let mut added = 0;
    for (name, (_, pso)) in pending {
        if unsafe { lib.device.GetDeviceRemovedReason() }.is_err() { return; }
        let w = wide(&name);
        match unsafe { lib.native.StorePipeline(PCWSTR(w.as_ptr()), &pso) } {
            Ok(()) => { lib.names.insert(name); added += 1; STATS[5].fetch_add(1, Relaxed); }
            Err(e) => { STATS[6].fetch_add(1, Relaxed); if !retryable(e.code().0 as u32) { return; } }
        }
    }
    if added == 0 { return; }
    let size = unsafe { lib.native.GetSerializedSize() };
    if size == 0 || size > MAX_BLOB { tracing::warn!(size, "N_VICE_MESH_LIBRARY_SAVE over limit; preserving previous file"); return; }
    let mut bytes = vec![0u8; size];
    if let Err(e) = unsafe { lib.native.Serialize(&mut bytes) } { tracing::warn!(error=%e, "N_VICE_MESH_LIBRARY_SAVE serialize failed"); return; }
    if let Some(index) = prefix(&lib.names, bytes.len()) {
        match publish(&lib.path, &index, &bytes) {
            Ok(()) => { STATS[9].store((index.len() + bytes.len() + 32) as u64, Relaxed); }
            Err(e) => tracing::warn!(error=%e, "N_VICE_MESH_LIBRARY_SAVE publish failed"),
        }
    }
    STATS[11].store(began.elapsed().as_micros() as u64, Relaxed);
    report();
}
pub(super) fn report() {
    let [hits,misses,rejected,busy,queued,stored,store_failed,load_us,load_max_us,saved_bytes,open_us,save_us] = STATS.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(enabled=enabled(), hits,misses,rejected,busy,queued,stored,store_failed,load_us,load_max_us,saved_bytes,open_us,save_us,"N_VICE_MESH_LIBRARY");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn envelope_roundtrip() {
        let names = BTreeSet::from(["0123456789abcdef0123456789abcdef".to_owned()]);
        let mut bytes = Vec::new();
        let header = prefix(&names, 7).unwrap();
        encode(&mut bytes, &header, b"library").unwrap();
        let mut original = b"NVLIB001\x01\x00\x00\x000123456789abcdef0123456789abcdeflibrary".to_vec();
        original.extend_from_slice(blake3::hash(&original).as_bytes());
        assert_eq!(bytes, original);
        let decode = |data: &[u8]| super::decode(data, data.len());
        for i in 0..bytes.len() {
            assert!(super::decode(&bytes[..i], bytes.len()).is_none());
        }
        assert!(super::decode(&bytes[..], bytes.len() - 1).is_none());
        assert!(super::decode(&bytes[..], usize::MAX).is_none());
        let (got, payload) = decode(&bytes).unwrap();
        assert_eq!(got, names); assert_eq!(&*payload, b"library");
        let mut bad = bytes.clone(); bad[12] ^= 1; assert!(decode(&bad).is_none());
        assert!(decode(&bytes[..20]).is_none());
    }
    #[test] fn strict_fallback() {
        assert!(retryable(0x80070057)); assert!(retryable(0x887e0001));
        assert!(!retryable(0x887a0005)); assert!(!retryable(0x8007000e));
        assert!(prefix(&BTreeSet::from(["invalid".to_owned()]), 1).is_none());
    }
}
