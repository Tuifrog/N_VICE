//! Runtime-only reuse of byte-identical serialized root signatures. No change
//! to shader generation, persistent keys or the device's binding layout.
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

// A cap on extra retained references and serialized key bytes, not an
// estimate of native driver allocations. The host device is a singleton.
const MAX_ENTRIES: usize = 512;
const MAX_KEY_BYTES: usize = 4 * 1024 * 1024;
struct Bounded<T> {
    values: HashMap<Vec<u8>, T>,
    bytes: usize,
}
impl<T> Bounded<T> {
    fn new() -> Self { Self { values: HashMap::new(), bytes: 0 } }
    fn get(&self, bytes: &[u8]) -> Option<&T> { self.values.get(bytes) }
    fn insert(&mut self, bytes: &[u8], value: T) -> bool {
        if self.values.contains_key(bytes) || self.values.len() >= MAX_ENTRIES ||
            bytes.len() > MAX_KEY_BYTES.saturating_sub(self.bytes) { return false; }
        self.bytes += bytes.len();
        let _ = self.values.insert(bytes.to_vec(), value);
        true
    }
}
static ROOTS: OnceLock<Mutex<Bounded<ID3D12RootSignature>>> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static CREATES: AtomicU64 = AtomicU64::new(0);
static RACES: AtomicU64 = AtomicU64::new(0);
static UNCACHED: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static CREATE_US: AtomicU64 = AtomicU64::new(0);
static CREATE_MAX_US: AtomicU64 = AtomicU64::new(0);

fn reuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("N_VICE_ROOT_REUSE").is_some_and(|v| v == "1"))
}
pub(super) fn early_skip_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("N_VICE_EARLY_BLOB_SKIP").is_some_and(|v| v == "1"))
}
pub(super) fn note_skip() { SKIPPED.fetch_add(1, Relaxed); }
fn create(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let began = Instant::now();
    CREATES.fetch_add(1, Relaxed);
    // SAFETY: serialized root-signature bytes live for the duration of the call.
    let result = unsafe { device.CreateRootSignature(0, bytes) };
    let us = began.elapsed().as_micros().min(u64::MAX as u128) as u64;
    CREATE_US.fetch_add(us, Relaxed);
    CREATE_MAX_US.fetch_max(us, Relaxed);
    if result.is_err() { FAILURES.fetch_add(1, Relaxed); }
    result
}
/// Only successful native objects are retained. Never hold the cache lock
/// while calling D3D12; simultaneous misses may create duplicate objects,
/// but publication rechecks the exact key and returns the shared object.
pub(super) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    if !reuse_enabled() { return create(device, bytes); }
    let roots = ROOTS.get_or_init(|| Mutex::new(Bounded::new()));
    if let Some(root) = roots.lock().unwrap_or_else(|e| e.into_inner()).get(bytes).cloned() {
        HITS.fetch_add(1, Relaxed);
        return Ok(root);
    }
    let root = create(device, bytes)?;
    let mut cache = roots.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = cache.get(bytes).cloned() {
        RACES.fetch_add(1, Relaxed);
        return Ok(existing);
    }
    if !cache.insert(bytes, root.clone()) { UNCACHED.fetch_add(1, Relaxed); }
    Ok(root)
}
pub(super) fn report() {
    if !super::adaptive::diagnostics() { return; }
    let (entries, key_bytes) = ROOTS.get().map_or((0, 0), |r| {
        let c = r.lock().unwrap_or_else(|e| e.into_inner());
        (c.values.len(), c.bytes)
    });
    tracing::info!(reuse = reuse_enabled(), early_skip = early_skip_enabled(), entries, key_bytes,
        hits = HITS.load(Relaxed), creates = CREATES.load(Relaxed), concurrent_duplicates = RACES.load(Relaxed),
        uncached = UNCACHED.load(Relaxed), failures = FAILURES.load(Relaxed),
        early_blob_skips = SKIPPED.load(Relaxed), create_us = CREATE_US.load(Relaxed),
        create_max_us = CREATE_MAX_US.load(Relaxed), "N_VICE_ROOT_CACHE");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_bytes_and_no_replacement() {
        let mut cache = Bounded::new();
        assert!(cache.insert(b"abc", 1));
        assert!(!cache.insert(b"abc", 2));
        assert_eq!(cache.get(b"abc"), Some(&1));
        assert_eq!(cache.get(b"abd"), None);
        assert_eq!(cache.bytes, 3);
    }
    #[test]
    fn count_cap() {
        let mut cache = Bounded::new();
        for i in 0..MAX_ENTRIES { assert!(cache.insert(&i.to_le_bytes(), i)); }
        assert!(!cache.insert(&MAX_ENTRIES.to_le_bytes(), MAX_ENTRIES));
        assert_eq!(cache.values.len(), MAX_ENTRIES);
    }
    #[test]
    fn byte_cap() {
        let mut cache = Bounded::new();
        let full = vec![1; MAX_KEY_BYTES];
        assert!(cache.insert(&full, 1));
        assert!(!cache.insert(b"x", 2));
        assert_eq!(cache.bytes, MAX_KEY_BYTES);
    }
}
