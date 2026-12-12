//! Narrow compatibility bridge for Preview 18 source fingerprints.
//! Only this reviewed optimizer implementation and unchanged encodings can
//! request the old namespace. Other translator files, rules, host properties,
//! version and settings continue to contribute to the original BLAKE3 key.
//! The .inc files are exact historical fingerprint inputs, not compiled code.
use std::sync::OnceLock;
const OPT: &str = include_str!("../../jaxe-shader/src/emit/bitcode/opt.rs");
// Reviewed order-preserving Preview 41 Merge rewrite only. Keep the exact
// Preview 40 fingerprint input; all other inputs retain their real identity.
const P40_OPT: &str = include_str!("compat/preview40/optimizer.inc");
const P41_MERGE: (usize,u64) = (72838, 0x329dd8875749775d);
const P40_MERGE: (usize,u64) = (71547, 0x76016bf22f305a64);
fn merge_equivalent() -> bool {
    static SAME: OnceLock<bool> = OnceLock::new();
    *SAME.get_or_init(|| {
        let same = fingerprint(OPT)==P41_MERGE && fingerprint(P40_OPT)==P40_MERGE;
        tracing::info!(reviewed_merge=same, "N_VICE_P40_MERGE_CACHE");
        same
    })
}

const PIXEL_HOST: &str = include_str!("../../jaxe-shader/src/emit/lower/host_policy.rs");
const PIXEL_SHADER: &str = include_str!("../../jaxe-shader/src/emit/shader.rs");
const PIXEL_RULES: &str = include_str!("../../jaxe-shader/src/emit/by_hash.rs");
// Only these exact reviewed edits are exempted from the global hash. Tag
// 8 of rules_for keys the altered shader containers separately. Any later
// edit to one of the three files falls back to the real source fingerprint.
fn pixel_identity()->Option<&'static [String;3]> {
    static OLD: OnceLock<Option<[String;3]>> = OnceLock::new();
    OLD.get_or_init(|| {
        let current=[PIXEL_HOST,PIXEL_SHADER,PIXEL_RULES];
        let expected=[(20356, 0x9201d1d340108091),(52708, 0xa1656992c4ea350f),(25907, 0xd1ad751bf930e03f)];
        if !current.iter().zip(expected).all(|(s,e)|fingerprint(s)==e) {return None;}
        let host=PIXEL_HOST.split_once("\n// N_VICE targeted RDNA pixel heap policy, revision 1.\n")?.0.to_owned();
        let shader=PIXEL_SHADER.replacen("let index = if super::lower::heap_first_lane_here()\n            && self.pixel","let index = if super::lower::heap_first_lane()\n            && self.pixel",1);
        let rules=PIXEL_RULES.replacen("    // Tag 8: targeted Windows AMD uniform-pixel scalarization v1.\n    if super::lower::targeted_pixel_heap(h) {\n        f.u64(8);\n        f.u64(1);\n        any = true;\n    }\n","",1);
        let old=[host,shader,rules];
        let expected=[(18591, 0x525fcdd90db63fdc),(52703, 0x21544a75784cc048),(25732, 0x641f56b102d481d9)];
        if !old.iter().zip(expected).all(|(s,e)|fingerprint(s)==e) {return None;}
        Some(old)
    }).as_ref()
}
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
        let exact = lower_identity().0 && merge_equivalent() && FINGERPRINTS.iter().all(|(s, expected)| fingerprint(s) == *expected);
        let on = exact && !std::env::var_os("N_VICE_LEGACY_DXIL_READ").is_some_and(|v| v == "0");
        tracing::info!(enabled = on, exact_sources = exact, "N_VICE_CACHE_COMPATIBILITY");
        on
    })
}
pub(crate) fn shader_source(source: &'static str, legacy: bool) -> &'static str {
    if legacy && source == OPT { OLD_OPT } else if legacy && source == EMIT { PREV_EMIT }
    else if source == OPT && merge_equivalent() { P40_OPT }
    else if source == PIXEL_SHADER && pixel_identity().is_some() { pixel_identity().unwrap()[1].as_str() }
    else if source == PIXEL_RULES && pixel_identity().is_some() { pixel_identity().unwrap()[2].as_str() }
    else { lower_source(source) }
}
pub(crate) fn previous_shader_source(source: &'static str) -> &'static str {
    if source == OPT { PREV_OPT } else if source == EMIT { PREV_EMIT } else { lower_source(source) }
}
pub(crate) fn preview23_shader_source(source: &'static str) -> &'static str {
    if source == OPT { P23_OPT } else if source == EMIT { P23_EMIT } else { lower_source(source) }
}
pub(crate) fn preview23_cache_source() -> &'static str { P23_CACHE }
pub(crate) fn previous_cache_source() -> &'static str { PREV_CACHE }
pub(crate) fn cache_source(legacy: bool) -> &'static str { if legacy { OLD_CACHE } else { CACHE } }
pub(crate) fn metadata_source(legacy: bool) -> &'static str { if legacy { OLD_META } else { META } }

// Preview 29 mechanically decomposes lower.rs in its original module scope.
// The reviewed wrapper and exact reconstructed original retain the old key.
// The manifest must include every fragment when adding more source files.
const LOWER: &str = include_str!("../../jaxe-shader/src/emit/lower.rs");
const LOWER_PARTS: &[(&str, bool, &str)] = &[
    ("analysis", false, include_str!("../../jaxe-shader/src/emit/lower/analysis.rs")),
    ("host_policy", false, include_str!("../../jaxe-shader/src/emit/lower/host_policy.rs")),
    ("signatures", false, include_str!("../../jaxe-shader/src/emit/lower/signatures.rs")),
    ("setup", true, include_str!("../../jaxe-shader/src/emit/lower/setup.rs")),
    ("inputs", true, include_str!("../../jaxe-shader/src/emit/lower/inputs.rs")),
    ("memory", true, include_str!("../../jaxe-shader/src/emit/lower/memory.rs")),
    ("operands", true, include_str!("../../jaxe-shader/src/emit/lower/operands.rs")),
    ("lane_control", true, include_str!("../../jaxe-shader/src/emit/lower/lane_control.rs")),
    ("writes", true, include_str!("../../jaxe-shader/src/emit/lower/writes.rs")),
    ("lds", true, include_str!("../../jaxe-shader/src/emit/lower/lds.rs")),
    ("dispatch", true, include_str!("../../jaxe-shader/src/emit/lower/dispatch.rs")),
    ("scalar", true, include_str!("../../jaxe-shader/src/emit/lower/scalar.rs")),
    ("resources", true, include_str!("../../jaxe-shader/src/emit/lower/resources.rs")),
    ("float_recipes", false, include_str!("../../jaxe-shader/src/emit/lower/float_recipes.rs")),
    ("vector", true, include_str!("../../jaxe-shader/src/emit/lower/vector.rs")),
    ("numeric_formats", true, include_str!("../../jaxe-shader/src/emit/lower/numeric_formats.rs")),
    ("integer_recipes", false, include_str!("../../jaxe-shader/src/emit/lower/integer_recipes.rs")),
    ("integer_compare", true, include_str!("../../jaxe-shader/src/emit/lower/integer_compare.rs")),
    ("interpolation", true, include_str!("../../jaxe-shader/src/emit/lower/interpolation.rs")),
    ("images", true, include_str!("../../jaxe-shader/src/emit/lower/images.rs")),
    ("buffers", true, include_str!("../../jaxe-shader/src/emit/lower/buffers.rs")),
    ("exports", true, include_str!("../../jaxe-shader/src/emit/lower/exports.rs")),
    ("control_flow", true, include_str!("../../jaxe-shader/src/emit/lower/control_flow.rs")),
    ("tail", false, include_str!("../../jaxe-shader/src/emit/lower/tail.rs")),
];
const LOWER_MARKER: &str = "// NTE 2.0: complete items included in the original module scope.\n";
const IMPL_OPEN: &str = "impl<'a> Lower<'a> {\n";
const IMPL_CLOSE: &str = "}\n";
const REVIEWED_LOWER_WRAPPER: (usize, u64) = (24427, 0x12289bc455e87819);
const REVIEWED_LOWER_ORIGINAL: (usize, u64) = (667034, 0x92489aab37eb4abc);

fn lower_manifest_matches() -> bool {
    let Some((_, includes)) = LOWER.split_once(LOWER_MARKER) else { return false };
    let mut lines = includes.lines();
    LOWER_PARTS.iter().all(|(name, _, _)| {
        let expected = format!("include!(\"lower/{name}.rs\");");
        lines.next() == Some(expected.as_str())
    }) && lines.next().is_none()
}

fn reconstruct_lower() -> Option<String> {
    if fingerprint(LOWER) != REVIEWED_LOWER_WRAPPER || !lower_manifest_matches() {
        return None;
    }
    let (header, _) = LOWER.split_once(LOWER_MARKER)?;
    let mut original = String::with_capacity(REVIEWED_LOWER_ORIGINAL.0);
    original.push_str(header);
    for &(name, inside_impl, source) in LOWER_PARTS {
        if name == "setup" { original.push_str(IMPL_OPEN); }
        if name == "tail" { original.push_str(IMPL_CLOSE); }
        let body = if inside_impl {
            source.strip_prefix(IMPL_OPEN)?.strip_suffix(IMPL_CLOSE)?
        } else { source };
        original.push_str(body);
    }
    (fingerprint(&original) == REVIEWED_LOWER_ORIGINAL).then_some(original)
}

fn lower_identity() -> &'static (bool, String) {
    static KEY: OnceLock<(bool, String)> = OnceLock::new();
    KEY.get_or_init(|| {
        if let Some(original) = reconstruct_lower() {
            return (true, original);
        }
        let mut changed = format!("N_VICE_NTE2_LOWER_CHANGED:{}:", LOWER.len());
        changed.push_str(LOWER);
        for &(name, _, source) in LOWER_PARTS {
            let source=if name=="host_policy" && source==PIXEL_HOST {
                pixel_identity().map_or(source,|old|old[0].as_str())
            } else {source};
            changed.push_str(&format!("{}:{}:", name, source.len()));
            changed.push_str(source);
        }
        (false, changed)
    })
}

fn lower_source(source: &'static str) -> &'static str {
    if source == LOWER { lower_identity().1.as_str() } else { source }
}

const FINGERPRINTS: [(&str, (usize, u64)); 10] = [
    (P40_OPT, (71547, 0x76016bf22f305a64)),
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
    fn targeted_pixel_identity_preserves_only_reviewed_sources() {
        let old=pixel_identity().expect("exact targeted pixel policy");
        assert_eq!(fingerprint(&old[0]),(18591, 0x525fcdd90db63fdc));
        assert_eq!(fingerprint(&old[1]),(52703, 0x21544a75784cc048));
        assert_eq!(fingerprint(&old[2]),(25732, 0x641f56b102d481d9));
        assert_eq!(shader_source(PIXEL_SHADER,false),old[1].as_str());
        assert_eq!(shader_source(PIXEL_RULES,false),old[2].as_str());
        assert!(lower_identity().1.contains(old[0].as_str()));
        assert!(!lower_identity().1.contains("N_VICE targeted RDNA pixel heap policy, revision 1."));
    }

    #[test]
    fn nte2_production_lower_has_new_identity() {
        assert!(lower_manifest_matches(), "lower.rs includes and cache manifest must match in order");
        let identity = &lower_identity().1;
        for &(name, _, source) in LOWER_PARTS {
            if matches!(name, "float_recipes" | "integer_recipes") {
                assert!(identity.contains(&format!("{name}:{}:", source.len())));
                assert!(identity.contains(source));
            }
        }
        for source in [
            include_str!("../../jaxe-shader/src/gfx10/operation.rs"),
            include_str!("../../jaxe-shader/src/gfx10/semantics.rs"),
        ] {
            assert!(jaxe_shader::sources().contains(&source), "typed decoder source missing from cache key");
        }
        assert!(reconstruct_lower().is_none(), "production rewrite is not a mechanical split");
        assert!(!lower_identity().0);
        assert!(lower_identity().1.starts_with("N_VICE_NTE2_LOWER_CHANGED:"));
        assert_ne!(fingerprint(&lower_identity().1), REVIEWED_LOWER_ORIGINAL);
        assert_eq!(shader_source(LOWER, false), lower_identity().1.as_str());
        assert_eq!(shader_source(LOWER, true), lower_identity().1.as_str());
        assert_eq!(previous_shader_source(LOWER), lower_identity().1.as_str());
        assert_eq!(preview23_shader_source(LOWER), lower_identity().1.as_str());
        assert_eq!(lower_source("unrelated"), "unrelated");
        assert!(!enabled());
    }

    #[test]
    fn compatibility_is_bound_to_reviewed_sources() {
        assert!(FINGERPRINTS.iter().all(|(s, expected)| fingerprint(s) == *expected));
        assert_ne!(fingerprint(OPT), fingerprint(OLD_OPT));
        assert_eq!(shader_source(OPT, true), OLD_OPT);
        assert!(merge_equivalent());
        assert_eq!(shader_source(OPT, false), P40_OPT);
        assert_ne!(OPT, P40_OPT);
        assert_eq!(previous_shader_source(OPT), PREV_OPT);
        assert_eq!(previous_shader_source(EMIT), PREV_EMIT);
        assert_eq!(preview23_shader_source(OPT), P23_OPT);
        assert_eq!(preview23_shader_source(EMIT), P23_EMIT);
        assert_eq!(preview23_cache_source(), P23_CACHE);
        assert_eq!(shader_source("unrelated", true), "unrelated");
    }
}
