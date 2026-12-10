//! Narrow compatibility bridge for Preview 18 source fingerprints.
//! Only this reviewed optimizer implementation and unchanged encodings can
//! request the old namespace. Other translator files, rules, host properties,
//! version and settings continue to contribute to the original BLAKE3 key.
//! The .inc files are exact historical fingerprint inputs, not compiled code.
use std::sync::OnceLock;
const OPT: &str = include_str!("../../jaxe-shader/src/emit/bitcode/opt.rs");
const EMIT: &str = include_str!("../../jaxe-shader/src/emit/mod.rs");
const PREV_OPT: &str = include_str!("compat/preview22/optimizer.inc");
const PREV_EMIT: &str = include_str!("compat/preview22/emit.inc");
const PREV_CACHE: &str = include_str!("compat/preview22/shader_cache.inc");
const P23_OPT: &str = include_str!("compat/preview23/optimizer.inc");
const P23_EMIT: &str = include_str!("compat/preview23/emit.inc");
const P23_CACHE: &str = include_str!("compat/preview23/shader_cache.inc");
const CACHE: &str = include_str!("shader_cache.rs");
const META: &str = include_str!("pipeline/native_metadata.rs");
const OLD_OPT: &str = include_str!("compat/preview18/optimizer.inc");
const OLD_CACHE: &str = include_str!("compat/preview18/shader_cache.inc");
const OLD_META: &str = include_str!("compat/preview18/native_metadata.inc");
fn fingerprint(s: &str) -> (usize, u64) {
    let h = s.bytes().fold(0xcbf29ce484222325u64, |h, b|
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    (s.len(), h)
}
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let exact = FINGERPRINTS.iter().all(|(s, expected)| fingerprint(s) == *expected);
        let on = exact && !std::env::var_os("N_VICE_LEGACY_DXIL_READ").is_some_and(|v| v == "0");
        tracing::info!(enabled = on, exact_sources = exact, "N_VICE_CACHE_COMPATIBILITY");
        on
    })
}
pub(crate) fn shader_source(source: &'static str, legacy: bool) -> &'static str {
    if legacy && source == OPT { OLD_OPT } else if legacy && source == EMIT { PREV_EMIT } else { source }
}
pub(crate) fn previous_shader_source(source: &'static str) -> &'static str {
    if source == OPT { PREV_OPT } else if source == EMIT { PREV_EMIT } else { source }
}
pub(crate) fn preview23_shader_source(source: &'static str) -> &'static str {
    if source == OPT { P23_OPT } else if source == EMIT { P23_EMIT } else { source }
}
pub(crate) fn preview23_cache_source() -> &'static str { P23_CACHE }
pub(crate) fn previous_cache_source() -> &'static str { PREV_CACHE }
pub(crate) fn cache_source(legacy: bool) -> &'static str { if legacy { OLD_CACHE } else { CACHE } }
pub(crate) fn metadata_source(legacy: bool) -> &'static str { if legacy { OLD_META } else { META } }
const FINGERPRINTS: [(&str, (usize, u64)); 10] = [
    (OPT, (71547, 0x76016bf22f305a64)),
    (CACHE, (18777, 0xad56bb4d89191b2d)),
    (EMIT, (56697, 0x0a0a864927f1e803)),
    (PREV_OPT, (60224, 0x6aade71b5a520c87)),
    (PREV_EMIT, (55023, 0xcfd5a4fd22dc9742)),
    (PREV_CACHE, (16895, 0xf7c075a3dff844a5)),
    (META, (11760, 0x3047f87f41cf979d)),
    (P23_OPT, (65657, 0x5fee7589a28e3fe8)),
    (P23_EMIT, (55947, 0xa4e3f21bb3fd273a)),
    (P23_CACHE, (17842, 0xa2a582659fc59a1d)),
];
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compatibility_is_bound_to_reviewed_sources() {
        assert!(FINGERPRINTS.iter().all(|(s, expected)| fingerprint(s) == *expected));
        assert_ne!(fingerprint(OPT), fingerprint(OLD_OPT));
        assert_eq!(shader_source(OPT, true), OLD_OPT);
        assert_eq!(shader_source(OPT, false), OPT);
        assert_eq!(previous_shader_source(OPT), PREV_OPT);
        assert_eq!(previous_shader_source(EMIT), PREV_EMIT);
        assert_eq!(preview23_shader_source(OPT), P23_OPT);
        assert_eq!(preview23_shader_source(EMIT), P23_EMIT);
        assert_eq!(preview23_cache_source(), P23_CACHE);
        assert_eq!(shader_source("unrelated", true), "unrelated");
    }
}
