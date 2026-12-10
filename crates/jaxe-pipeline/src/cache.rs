use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

static FLIGHT_SHARED: AtomicU64 = AtomicU64::new(0);
static FLIGHT_WAIT_US: AtomicU64 = AtomicU64::new(0);
static FLIGHT_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
static FLIGHT_CONVERTS: AtomicU64 = AtomicU64::new(0);
static DXIL_LOOKUPS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
fn dxil_timer(converter: &dyn Converter) -> Option<Instant> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    (matches!(converter.id(), "shader.dxil" | "shader-quad-mask.dxil") &&
        *ENABLED.get_or_init(|| std::env::var_os("JAXE_OPT_PSO_DIAG").is_some_and(|v| v == "1"))).then(Instant::now)
}
fn dxil_record(start: Option<Instant>, found: bool) {
    if let Some(start) = start {
        let at = if found { 0 } else { 3 };
        let us = start.elapsed().as_micros() as u64;
        DXIL_LOOKUPS[at].fetch_add(1, Relaxed);
        DXIL_LOOKUPS[at+1].fetch_add(us, Relaxed);
        DXIL_LOOKUPS[at+2].fetch_max(us, Relaxed);
    }
}
/// Path hashing and existence checks only; file reading/decoding remains in the caller.
pub fn report_dxil_lookup() {
    let [hits, hit_us, hit_max_us, misses, miss_us, miss_max_us] = DXIL_LOOKUPS.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(hits, hit_us, hit_max_us, misses, miss_us, miss_max_us, "N_VICE_DXIL_LOOKUP");
    tracing::info!(coalesced = FLIGHT_SHARED.load(Relaxed), conversions = FLIGHT_CONVERTS.load(Relaxed),
        wait_us = FLIGHT_WAIT_US.load(Relaxed), wait_max_us = FLIGHT_WAIT_MAX_US.load(Relaxed),
        "N_VICE_CACHE_SINGLEFLIGHT");
}


use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    flights: Arc<Flights>,
}

// The registry is held only to acquire/release a per-key lock. The actual
// conversion and disk writes run independently for different keys.
#[derive(Debug, Default)]
struct Flights(Mutex<HashMap<CacheKey, Weak<Mutex<()>>>>);
struct Flight<'a> {
    registry: &'a Flights,
    key: CacheKey,
    lock: Arc<Mutex<()>>,
}
impl Flights {
    fn acquire(&self, key: CacheKey) -> Flight<'_> {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let lock = map.get(&key).and_then(Weak::upgrade).unwrap_or_else(|| {
            let lock = Arc::new(Mutex::new(()));
            let _ = map.insert(key, Arc::downgrade(&lock));
            lock
        });
        Flight { registry: self, key, lock }
    }
}
impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut map = self.registry.0.lock().unwrap_or_else(|e| e.into_inner());
        // The per-key guard has already been dropped. Holding the registry
        // excludes acquisition of a new reference while testing this count.
        if Arc::strong_count(&self.lock) == 1 {
            let _ = map.remove(&self.key);
        }
    }
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        jaxe_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root, flights: Arc::new(Flights::default()) })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let started = dxil_timer(converter);
        let looking = jaxe_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = path.is_file();
        drop(looking);
        dxil_record(started, found);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        let flight = self.flights.acquire(key);
        let waiting = Instant::now();
        let _guard = flight.lock.lock().unwrap_or_else(|e| e.into_inner());
        let waited = waiting.elapsed().as_micros().min(u64::MAX as u128) as u64;
        FLIGHT_WAIT_US.fetch_add(waited, Relaxed);
        FLIGHT_WAIT_MAX_US.fetch_max(waited, Relaxed);
        // Recheck after acquiring: a different caller may have published
        // the result while we were waiting. An error releases the lock and
        // allows another caller to retry instead of caching the failure.
        if path.is_file() {
            FLIGHT_SHARED.fetch_add(1, Relaxed);
            return Ok(path);
        }
        FLIGHT_CONVERTS.fetch_add(1, Relaxed);
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = jaxe_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let written = file.write_all(&output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        published?;
        Ok(path)
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::Duration;
    struct Count(AtomicU64);
    impl Converter for Count {
        fn id(&self) -> &'static str { "test.singleflight" }
        fn version(&self) -> u32 { 1 }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            self.0.fetch_add(1, Relaxed);
            std::thread::sleep(Duration::from_millis(30));
            Ok(input.to_vec())
        }
    }
    #[test]
    fn simultaneous_misses_share_one_conversion() {
        let root = std::env::temp_dir().join(format!("nvice-flight-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let cache = Cache { root: root.clone(), flights: Arc::new(Flights::default()) };
        let count = Count(AtomicU64::new(0));
        let ready = Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let _ = scope.spawn(|| {
                    ready.wait();
                    let path = cache.get_or_convert(&count, b"same input").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"same input");
                });
            }
        });
        assert_eq!(count.0.load(Relaxed), 1);
        assert!(cache.flights.0.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(root);
    }
    #[test]
    fn different_keys_do_not_share_a_lock() {
        let flights = Flights::default();
        let count = Count(AtomicU64::new(0));
        let first = flights.acquire(CacheKey::new(&count, b"one"));
        let second = flights.acquire(CacheKey::new(&count, b"two"));
        let _a = first.lock.lock().unwrap();
        assert!(second.lock.try_lock().is_ok());
    }
}
