//! Optional first-use PSO history. Only keys and observed first-use wait scores
//! are stored; no shader bytes, driver objects or GPU resources are serialized.
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const FILE: &str = "opt-pso-hot-v1.txt";
const MESH_FILE: &str = "opt-pso-hot-mesh-v1.txt";
const HYBRID_FILE: &str = "opt-pso-hot-hybrid-v1.txt";

/// History is independent of eager preparation. Explicit opt-in for A/B.
pub(super) fn hybrid_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JAXE_OPT_HYBRID_HISTORY").is_some_and(|v| v == "1")
        && std::env::var_os("JAXE_PRELOAD").is_some_and(|v| v == "0")
        && !std::env::var_os("JAXE_OPT_DEMAND").is_some_and(|v| v == "1")
        && !std::env::var_os("JAXE_OPT_PREDICTIVE").is_some_and(|v| v == "1"))
}

pub(super) fn driver_cost_enabled(kind: &str) -> bool {
    (kind == "mesh" && mesh_cost_enabled()) || (kind == "graphics" && hybrid_enabled())
}

/// Optional: incorporate measured successful mesh creation cost in the
/// same bounded predictive ranking. Separate sidecar for legacy A/B.
pub(super) fn mesh_cost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() &&
        !std::env::var_os("JAXE_OPT_MESH_COST_HISTORY").is_some_and(|v| v == "0"))
}
fn history_file() -> &'static str {
    if hybrid_enabled() { HYBRID_FILE } else if mesh_cost_enabled() { MESH_FILE } else { FILE }
}
fn learned_score(previous: u64, wait_ms: u64, mesh_ms: u64, prewarmed: bool) -> u64 {
    let carry = if prewarmed { previous } else { previous / 2 };
    carry.max(wait_ms).max(mesh_ms).clamp(1, MAX_SCORE)
}
const MAX_HISTORY: usize = 4096;
const MAX_FILE: u64 = 512 * 1024;
const MAX_SCORE: u64 = 60_000;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        hybrid_enabled() || (std::env::var_os("JAXE_OPT_PREDICTIVE").is_some_and(|v| v == "1")
            && std::env::var_os("JAXE_PRELOAD").is_some_and(|v| v == "0")
            && !std::env::var_os("JAXE_OPT_DEMAND").is_some_and(|v| v == "1"))
    })
}

fn limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("JAXE_OPT_PSO_HOT_LIMIT").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(256usize).min(512))
}

fn valid_key(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

fn ranked(scores: &HashMap<String, u64>, limit: usize) -> Vec<(String, u64)> {
    let mut rows: Vec<_> = scores.iter().map(|(k, v)| (k.clone(), *v)).collect();
    rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows.truncate(limit);
    rows
}

pub(super) fn parse(s: &str) -> HashMap<String, u64> {
    let mut scores = HashMap::new();
    for line in s.lines().take(MAX_HISTORY * 2) {
        let Some((key, score)) = line.split_once(' ') else { continue };
        let Ok(score) = score.parse::<u64>() else { continue };
        if valid_key(key) && score > 0 {
            let score = score.min(MAX_SCORE);
            scores.entry(key.to_ascii_lowercase())
                .and_modify(|old: &mut u64| *old = (*old).max(score))
                .or_insert(score);
        }
    }
    ranked(&scores, MAX_HISTORY).into_iter().collect()
}

fn learn(scores: &mut HashMap<String, u64>, key: &str, score: u64) {
    if !valid_key(key) { return; }
    let score = score.clamp(1, MAX_SCORE);
    if let Some(old) = scores.get_mut(key) {
        *old = (*old).max(score);
        return;
    }
    if scores.len() >= MAX_HISTORY {
        let Some((worst, old)) = scores.iter().min_by(|a,b|
            a.1.cmp(b.1).then_with(|| b.0.cmp(a.0))) else { return };
        if *old >= score { return; }
        let worst = worst.clone();
        scores.remove(&worst);
    }
    scores.insert(key.to_owned(), score);
}

struct History {
    prior: HashMap<String, u64>,
    observed: HashMap<String, u64>,
    dirty: bool,
}

static HISTORY: OnceLock<Mutex<History>> = OnceLock::new();
static SAVE: Mutex<()> = Mutex::new(());
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static READY_FIRST: AtomicU64 = AtomicU64::new(0);
static FIRST_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static FIRST_WAIT_MAX_NS: AtomicU64 = AtomicU64::new(0);
static FIRST_SUCCESS: AtomicU64 = AtomicU64::new(0);
static MESH_COST_SAMPLES: AtomicU64 = AtomicU64::new(0);
static MESH_COST_MAX_MS: AtomicU64 = AtomicU64::new(0);
static MESH_COST_RAISED: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_COST_SAMPLES: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_COST_MAX_MS: AtomicU64 = AtomicU64::new(0);

fn history() -> &'static Mutex<History> {
    HISTORY.get_or_init(|| {
        let prior = super::blobs::dir()
            .and_then(|d| {
                let file = match std::fs::File::open(d.join(history_file())) {
                    Ok(file) => file,
                    Err(e) if hybrid_enabled() && e.kind() == std::io::ErrorKind::NotFound =>
                        std::fs::File::open(d.join(MESH_FILE)).or_else(|_| std::fs::File::open(d.join(FILE))).ok()?,
                    Err(e) if mesh_cost_enabled() && e.kind() == std::io::ErrorKind::NotFound =>
                        std::fs::File::open(d.join(FILE)).ok()?,
                    Err(_) => return None,
                };
                let mut data = String::new();
                file.take(MAX_FILE + 1).read_to_string(&mut data).ok()?;
                (data.len() as u64 <= MAX_FILE).then(|| parse(&data))
            }).unwrap_or_default();
        let plan = WarmPlan::from_scores(&prior, limit(), hybrid_enabled());
        tracing::info!(history_keys = prior.len(), selected = plan.hot.len(),
            focused = plan.focused, limit = limit(), mesh_cost_history = mesh_cost_enabled(),
            history_file = history_file(), "JAXE_OPT_PSO_PREWARM_HISTORY");
        let _ = PLAN.set(plan);
        Mutex::new(History { prior, observed: HashMap::new(), dirty: false })
    })
}

// Immutable for this run. Reading it on each title creation never
// contends with the history writer or with first-draw measurements.
static PLAN: OnceLock<WarmPlan> = OnceLock::new();
pub(super) struct WarmPlan {
    pub(super) hot: HashMap<String,u64>,
    known: std::collections::HashSet<String>,
    pub(super) focused: bool,
}
impl WarmPlan {
    pub(super) fn from_scores(prior: &HashMap<String,u64>, cap: usize, hybrid: bool) -> Self {
        let hot: HashMap<_,_> = ranked(prior, cap).into_iter()
            .filter(|(_,score)| !hybrid || *score >= 20).collect();
        let focused = hybrid && prior.len() >= 256 && hot.len() >= 32
            && !std::env::var_os("N_VICE_FOCUSED_WARM").is_some_and(|v| v == "0");
        Self { hot, focused, known: prior.keys().cloned().collect() }
    }

    pub(super) fn speculate(&self, key: &str) -> bool {
        !self.focused || self.known.contains(key)
    }
}
pub(super) fn plan() -> &'static WarmPlan {
    if let Some(plan) = PLAN.get() { return plan; }
    let _ = history();
    PLAN.get().expect("history publishes its immutable plan")
}
pub(super) fn selected_score(key: &str) -> Option<u64> {
    if !enabled() { return None; }
    plan().hot.get(key).copied()
}
pub(super) fn selected(key: &str) -> bool { selected_score(key).is_some() }

pub(super) fn admitted() {
    ADMITTED.fetch_add(1, Relaxed);
}

/// Called once on the first successful request of a graphics pipeline.
/// A prewarmed hit keeps its previous score, so successful predictions are
/// not forgotten just because their next first use became cheap.
pub(super) fn note(key: &str, elapsed: std::time::Duration, prewarmed: bool, kind: &str, driver_ms: u64) {
    if !enabled() || super::blobs::dir().is_none() { return; }
    let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    FIRST_WAIT_NS.fetch_add(ns, Relaxed);
    FIRST_WAIT_MAX_NS.fetch_max(ns, Relaxed);
    FIRST_SUCCESS.fetch_add(1, Relaxed);
    if prewarmed { READY_FIRST.fetch_add(1, Relaxed); }
    let ms = u64::try_from(elapsed.as_millis()).unwrap_or(MAX_SCORE);
    let mut h = history().lock().unwrap_or_else(|e| e.into_inner());
    let previous = h.prior.get(key).copied().unwrap_or(0);
    let cost = if driver_cost_enabled(kind) { driver_ms.min(MAX_SCORE) } else { 0 };
    let legacy = learned_score(previous, ms, 0, prewarmed);
    let score = learned_score(previous, ms, cost, prewarmed);
    if cost != 0 && kind == "mesh" {
        MESH_COST_SAMPLES.fetch_add(1, Relaxed);
        MESH_COST_MAX_MS.fetch_max(cost, Relaxed);
        if score > legacy { MESH_COST_RAISED.fetch_add(1, Relaxed); }
    } else if cost != 0 && kind == "graphics" {
        GRAPHICS_COST_SAMPLES.fetch_add(1, Relaxed);
        GRAPHICS_COST_MAX_MS.fetch_max(cost, Relaxed);
    }
    learn(&mut h.observed, key, score);
    h.dirty = true;
}

pub(super) fn report() {
    if !enabled() { return; }
    tracing::info!(hybrid = hybrid_enabled(), selected_admitted = ADMITTED.load(Relaxed),
        first_success = FIRST_SUCCESS.load(Relaxed), ready_first = READY_FIRST.load(Relaxed),
        first_wait_us_total = FIRST_WAIT_NS.load(Relaxed) / 1000,
        first_wait_us_max = FIRST_WAIT_MAX_NS.load(Relaxed) / 1000,
        mesh_cost_samples = MESH_COST_SAMPLES.load(Relaxed), mesh_cost_max_ms = MESH_COST_MAX_MS.load(Relaxed),
        graphics_cost_samples = GRAPHICS_COST_SAMPLES.load(Relaxed), graphics_cost_max_ms = GRAPHICS_COST_MAX_MS.load(Relaxed),
        "N_VICE_PSO_COST_HISTORY");
}

pub(super) fn dirty() -> bool {
    HISTORY.get().is_some_and(|h| h.lock().unwrap_or_else(|e| e.into_inner()).dirty)
}

/// Writer thread / orderly shutdown only. Replaces only the small history
/// sidecar, never the DXIL or PSO caches. I/O is outside the history lock.
pub(super) fn save() {
    let Some(history) = HISTORY.get() else { return };
    let Some(dir) = super::blobs::dir() else { return };
    let _save = SAVE.lock().unwrap_or_else(|e| e.into_inner());
    let rows = {
        let mut h = history.lock().unwrap_or_else(|e| e.into_inner());
        if !h.dirty { return; }
        let mut combined: HashMap<_,_> = h.prior.iter()
            .filter_map(|(k,v)| (*v > 1).then(|| (k.clone(), *v / 2))).collect();
        for (k,v) in &h.observed { combined.insert(k.clone(), *v); }
        h.dirty = false;
        ranked(&combined, MAX_HISTORY)
    };
    static NONCE: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!("{}.tmp-{}-{}", history_file(), std::process::id(), NONCE.fetch_add(1,Relaxed)));
    let mut ours = false;
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        ours = true;
        for (k,v) in &rows { writeln!(f, "{k} {v}")?; }
        f.sync_data()?;
        drop(f);
        std::fs::rename(&tmp, dir.join(history_file()))?;
        Ok(())
    })();
    if let Err(e) = result {
        if ours { let _ = std::fs::remove_file(&tmp); }
        history.lock().unwrap_or_else(|e| e.into_inner()).dirty = true;
        tracing::warn!(error = %e, "JAXE_OPT_PSO_PREWARM_SAVE_FAILED");
    } else {
        tracing::info!(saved_keys = rows.len(), admitted = ADMITTED.load(Relaxed),
            ready_first = READY_FIRST.load(Relaxed), first_success = FIRST_SUCCESS.load(Relaxed),
            first_wait_ms_total = FIRST_WAIT_NS.load(Relaxed) / 1_000_000,
            first_wait_ms_max = FIRST_WAIT_MAX_NS.load(Relaxed) / 1_000_000,
            mesh_cost_history = mesh_cost_enabled(), mesh_cost_samples = MESH_COST_SAMPLES.load(Relaxed),
            mesh_cost_max_ms = MESH_COST_MAX_MS.load(Relaxed),
            mesh_cost_raised = MESH_COST_RAISED.load(Relaxed),
            "JAXE_OPT_PSO_PREWARM_SAMPLE");
    }
}

#[cfg(test)]
mod opt_pipeline_tests {
    use super::*;
    fn key(n: u64) -> String { format!("{n:032x}") }
    #[test]
    fn invalid_and_duplicate_records() {
        let s = format!("{} 12\n{} 25\nbad 200\n{} 0\n{} 999999\n",
            key(1), key(1), key(2), key(3));
        let m = parse(&s);
        assert_eq!(m.len(), 2);
        assert_eq!(m[&key(1)],25);
        assert_eq!(m[&key(3)],MAX_SCORE);
    }
    #[test]
    fn selection_is_bounded_and_deterministic() {
        let mut m = HashMap::new();
        for i in 0..700 { learn(&mut m, &key(i), i + 1); }
        let r = ranked(&m, 256);
        assert_eq!(r.len(), 256);
        assert_eq!(r[0].0, key(699));
        assert_eq!(r[255].0, key(444));
    }
    #[test]
    fn learning_retains_higher_scores() {
        let mut m = HashMap::new();
        for i in 0..MAX_HISTORY as u64 { learn(&mut m, &key(i), 1); }
        learn(&mut m, &key(10000), 400);
        assert_eq!(m.len(),MAX_HISTORY);
        assert_eq!(m[&key(10000)],400);
        learn(&mut m, &key(10000),10);
        assert_eq!(m[&key(10000)],400);
    }
}

#[cfg(test)]
mod opt_mesh_cost_tests {
    use super::*;

    #[test]
    fn cost_can_rank_a_pipeline_that_was_ready_at_first_use() {
        assert_eq!(learned_score(100, 0, 1600, true), 1600);
        assert_eq!(learned_score(100, 0, 0, true), 100);
    }
    #[test]
    fn does_not_lower_first_use_wait_or_add_overlapping_times() {
        assert_eq!(learned_score(100, 1700, 1600, false), 1700);
        assert_eq!(learned_score(100, 0, 0, false), 50);
    }
    #[test]
    fn bounded_and_never_zero() {
        assert_eq!(learned_score(u64::MAX, u64::MAX, u64::MAX, true), MAX_SCORE);
        assert_eq!(learned_score(0, 0, 0, false), 1);
    }
}

#[cfg(test)]
mod focused_warm_tests {
    use super::*;

    #[test]
    fn incomplete_history_does_not_restrict_background_work() {
        let empty = WarmPlan::from_scores(&HashMap::new(),512,true);
        assert!(empty.speculate("not-seen"));
        let scores = (0..800).map(|n| (format!("{n:032x}"), 1)).collect();
        let sparse = WarmPlan::from_scores(&scores,512,true);
        assert!(sparse.hot.is_empty() && sparse.speculate("not-seen"));
    }

    #[test]
    fn slowest_first_and_known_cold_recipes_remain_eligible() {
        let scores = (1..=800u64).map(|n| (format!("{n:032x}"), n)).collect();
        let mut plan = WarmPlan::from_scores(&scores,512,true);
        assert_eq!(plan.hot.len(),512);
        assert!(plan.hot.values().all(|&v| v >= 289));
        plan.focused = true;
        assert!(plan.speculate(&format!("{:032x}",1)));
        assert!(!plan.speculate("not-seen"));
    }
}
