//! Wall-clock stages on the GPU host side, deliberately outside the shader
//! translator's source fingerprint so existing DXIL entries stay usable.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
const NAMES: [&str; 5] = ["shader_initialize", "shader_wait_other_thread", "native_parse",
    "dxil_cache_or_translate", "native_metadata_analysis"];
static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static TOTAL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static MAX: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) fn record(stage: usize, began: Instant) {
    if !super::adaptive::diagnostics() { return; }
    let us = began.elapsed().as_micros().min(u64::MAX as u128) as u64;
    CALLS[stage].fetch_add(1, Relaxed);
    TOTAL[stage].fetch_add(us, Relaxed);
    MAX[stage].fetch_max(us, Relaxed);
}
pub(super) fn measure<T>(stage: usize, f: impl FnOnce() -> T) -> T {
    if !super::adaptive::diagnostics() { return f(); }
    let began = Instant::now();
    let result = f();
    record(stage, began);
    result
}
pub(super) fn report() {
    if !super::adaptive::diagnostics() { return; }
    for (i, stage) in NAMES.iter().enumerate() {
        let calls = CALLS[i].load(Relaxed);
        if calls != 0 {
            tracing::info!(stage = *stage, calls, total_us = TOTAL[i].load(Relaxed),
                max_us = MAX[i].load(Relaxed), "N_VICE_TRANSLATION_STAGE");
        }
    }
    jaxe_pipeline::report_dxil_lookup();
    let (hits, misses) = crate::shader_cache::counts();
    tracing::info!(hits, misses, legacy_hits = crate::shader_cache::legacy_hits(), "N_VICE_TRANSLATION_CACHE");
}
