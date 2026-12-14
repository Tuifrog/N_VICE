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
pub(crate) fn cache_source(legacy: bool) -> &'static str { if legacy { OLD_CACHE } else if reviewed_cache_runtime() { P75_CACHE } else { CACHE } }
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

// Preview 76.1: the codec stays identical. Preserve the original source
// input for the on-disk format, and key the new lowering separately.
// P74 migration is restricted to rule-free programs without any S_SETREG,
// so the P75 scratch-prologue change cannot affect any translation attempt.
const P75_CACHE: &str = include_str!("compat/preview75/shader_cache.inc");
const P761_CACHE_FINGERPRINT: (usize,u64) = (21469, 0xe13517da3497f400);
const P75_CACHE_FINGERPRINT: (usize,u64) = (18777, 0xad56bb4d89191b2d);
fn reviewed_cache_runtime() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| fingerprint(CACHE)==P761_CACHE_FINGERPRINT && fingerprint(P75_CACHE)==P75_CACHE_FINGERPRINT)
}
const P75_SOURCES: &[(usize,u64)] = &[
    (4693, 0xd93616016decc6b6), // bvh.rs
    (4495, 0xb6f5cd4a7ad96f38), // dxbc.rs
    (3840, 0xe81b576e63d94915), // dxil.rs
    (19060, 0x4a9a7c65a4ce8559), // emit/alike.rs
    (44106, 0xcd202bb13787c80b), // emit/bitcode.rs
    (93503, 0x379f734b35f46595), // emit/bitcode/opt.rs
    (37451, 0x4640117a32916463), // emit/bitcode/pairs.rs
    (25907, 0xd1ad751bf930e03f), // emit/by_hash.rs
    (13700, 0xf0cfca25ea016bfa), // emit/container.rs
    (8741, 0x8f9e4ef3c1e1582c), // emit/counted.rs
    (7948, 0x474ee13a18d0adb1), // emit/halves.rs
    (22900, 0x63ee81d58bafdad9), // emit/host.rs
    (23960, 0x62b28224727551bf), // emit/intersect.rs
    (24685, 0x17e43e57980b349d), // emit/lower.rs
    (27487, 0x016469d3e2023413), // emit/made.rs
    (56697, 0x0a0a864927f1e803), // emit/mod.rs
    (30482, 0x1dfa5bef634cc4d4), // emit/own_bits.rs
    (11064, 0x6cb52288f992e4cb), // emit/rect.rs
    (25833, 0x49195d76c8e385a8), // emit/rayquery.rs
    (2991, 0xbc43b4d61df6bc48), // emit/sampler.rs
    (53659, 0x72bccceeb3e862aa), // emit/shader.rs
    (135692, 0xdac6c3ea8d0a2b39), // emit/sites.rs
    (5258, 0x7291aa47bd014a11), // emit/threading.rs
    (7697, 0xd95b678e6053b525), // emit/validator.rs
    (29740, 0x155fa190f699034e), // emit/wave.rs
    (39813, 0xa7c9b18f2618f3b5), // gfx10/fields.rs
    (15613, 0x46d66e57ce2897d3), // gfx10/mod.rs
    (49449, 0x3413503895777608), // gfx10/opcodes.rs
    (48943, 0x22f72054ee88253c), // gfx10/operation.rs
    (38824, 0x9729a6c6f9b922cb), // gfx10/semantics.rs
    (20620, 0x746716b8cb90c538), // gfx10/sp3.rs
    (22820, 0xff99b98d8bc57494), // io.rs
    (143798, 0xaf11754180c97150), // ir.rs
    (3741, 0xdf0ab02813223b64), // lib.rs
    (25551, 0x5899494fc8ef2b82), // native.rs
    (96589, 0x126872d1dc6b338d), // resource.rs
    (11274, 0xbbb76d4d932f5d03), // spill.rs
    (71193, 0xb20cdc7835ce8509), // structure.rs
];
const P75_LOWER_FINGERPRINT: (usize,u64) = (1048309, 0x23056cf70a643113);
const P74_LOWER_FINGERPRINT: (usize,u64) = (1041621, 0x08506858ca44661d);

fn remove_once(source: &mut String, addition: &str) -> Option<()> {
    if source.matches(addition).count()!=1 { return None; }
    *source=source.replacen(addition,"",1);
    Some(())
}
const CONTAINER_SOURCE: &str = include_str!("../../jaxe-shader/src/emit/container.rs");
// The previous signature encoder is eligible for migration only when register
// order and component order cannot disagree. Keep the build fingerprint
// separate even when no old bytecode is found.
fn previous_container(source: &'static str) -> &'static str {
    static OLD: OnceLock<Option<String>> = OnceLock::new();
    if source != CONTAINER_SOURCE { return source; }
    OLD.get_or_init(|| {
        if fingerprint(source) != (14687, 0x3f56eca031ba305c) { return None; }
        let (program, _) = source.split_once("\n#[cfg(test)]\nmod packed_input_tests {")?;
        let original = program.replacen(r###"    // Preserve the metadata order when multiple elements share a row.
    // DXIL validation compares each declaration, including its usage bits.
    order.sort_by_key(|&i| elements[i].row.unwrap_or(u32::MAX));"###, r###"    order.sort_by_key(|&i| (elements[i].row.unwrap_or(u32::MAX), elements[i].col));"###, 1);
        (fingerprint(&original) == (13700, 0xf0cfca25ea016bfa)).then_some(original)
    }).as_deref().unwrap_or(source)
}

pub(crate) fn unpacked_signatures(dxil: &[u8]) -> bool {
    let Ok(c) = jaxe_shader::Container::parse(dxil) else { return false; };
    use jaxe_shader::FourCC;
    [FourCC::ISG1, FourCC::OSG1, FourCC::PSG1].iter().all(|&tag| {
        c.part(tag).is_none_or(|sig| unpacked_rows(sig.data))
    })
}
fn unpacked_rows(data: &[u8]) -> bool {
    if data.len() < 8 { return false; }
    let count = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
    let start = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    if start != 8 || count > (data.len() - start) / 32 { return false; }
    let mut last = None;
    for e in data[start..].chunks_exact(32).take(count) {
        let reg = u32::from_le_bytes(e[20..24].try_into().unwrap());
        if last.is_some_and(|prev| reg <= prev) { return false; }
        last = Some(reg);
    }
    true
}

// Reconstruct the reviewed P75/76 text only when both versions match.
// Any further edit (including a test-only edit) disables this bridge.
fn previous_setup(current: &str) -> Option<String> {
    if fingerprint(current) != NEW_SETUP { return None; }
    let (program, _) = current.split_once("\n#[cfg(test)]\nmod sparse_fp16_tests {")?;
    let start = program.find("    // A native wave can reach a whole-wave section")?;
    let end = program.find("    /// `WaveActiveSum` of 16-bit floats")?;
    let mut text = format!("{}{}", program.get(..start)?, program.get(end..)?);
    text = text.replace(
        "    /// The fast path needs every lane of the wave. Use a sparse tree on native waves where only part\n    /// runs. Refuse a thread group that does not fill its waves, and each half-wave on its",
        "    /// That needs every lane of a full wave there to be read: refused where not every lane\n    /// runs, in a thread group that does not fill its waves, and for each half-wave on its",
    );
    text = text.replace(
        "                return Err(WHERE);\n            }\n            // Native Wave64, one 64-lane guest wave. No cross-wave barrier.\n            return Ok(self.sparse_half_sum(x));",
        "            }\n            return Err(WHERE);",
    );
    remove_once(&mut text, "            if self.s.pixel { Self::align_unused_flat_inputs(&mut self.s.inputs); }\n")?;
    (fingerprint(&text) == OLD_SETUP).then_some(text)
}
const NEW_SETUP: (usize, u64) = (71633, 0x5cbe110df593426a);
const OLD_SETUP: (usize, u64) = (62168, 0xc7d82561732cd07c);

pub(crate) fn preview75_lower() -> Option<String> {
    let (_, _, setup) = LOWER_PARTS.iter().find(|x| x.0 == "setup")?;
    let old = previous_setup(setup)?;
    let lower = lower_identity().1.replacen(
        &format!("setup:{}:{}", setup.len(), setup),
        &format!("setup:{}:{}", old.len(), old), 1,
    );
    (fingerprint(&lower) == P75_LOWER_FINGERPRINT).then_some(lower)
}
pub(crate) fn preview75_shader_source<'a>(source: &'static str, old: &'a str) -> &'a str {
    if source == LOWER { old } else { shader_source(previous_container(source), false) }
}

pub(crate) fn unaffected_by_sparse_sum(container: &[u8]) -> bool {
    let Ok(c) = jaxe_shader::Container::parse(container) else { return false; };
    let Some(dxil) = c.part(jaxe_shader::FourCC::DXIL) else { return false; };
    let Ok(programs) = jaxe_shader::native_programs(dxil.data) else { return false; };
    !programs.is_empty() && programs.iter().all(|p| {
        p.stage != jaxe_shader::HwStage::Cs || !p.wave64
    })
}

fn preview74_lower() -> Option<&'static str> {
    static KEY: OnceLock<Option<String>> = OnceLock::new();
    KEY.get_or_init(|| {
        if !reviewed_cache_runtime() || preview75_lower().is_none()
            || jaxe_shader::sources().len()!=P75_SOURCES.len()
            || !jaxe_shader::sources().iter().zip(P75_SOURCES).all(|(s,e)| fingerprint(previous_container(s))==*e)
            || !lower_manifest_matches() { return None; }
        let mut wrapper=LOWER.to_owned();
        remove_once(&mut wrapper, r###"    // Per-attempt proof for the exact unused guest scratch prologue.
    scratch_init_proof: Option<bool>,
"###)?;
        let mut out=format!("N_VICE_NTE2_LOWER_CHANGED:{}:",wrapper.len());
        out.push_str(&wrapper);
        for &(name,_,source) in LOWER_PARTS {
            let mut text = if name == "setup" { previous_setup(source)? } else { source.to_owned() };
            match name {
                "setup" => {
                    remove_once(&mut text, r###"            scratch_init_proof: None,
"###)?;
                }
                "scalar" => {
                    remove_once(&mut text, r###"// The console emits this exact full-width FLAT_SCRATCH initialization in
// shader prologues, including programs that never access private scratch.
// It is not MODE and must not be accepted as a generic hardware-register no-op.
const NTE2_SCRATCH_LO: [u32; 2] = [0xba80f814, 0];
const NTE2_SCRATCH_HI: [u32; 2] = [0xba80f815, 0x400];

fn nte2_scratch_pair(p: &Program, block: usize, index: usize) -> bool {
    let insts = &p.blocks[block].insts;
    let matches = |i: &Inst, words: &[u32; 2]| {
        i.machine.operation() == Operation::SSetregImm32B32
            && i.machine.words.as_slice() == words.as_slice()
    };
    let inst = &insts[index];
    let lo = if matches(inst, &NTE2_SCRATCH_LO) { index }
        else if matches(inst, &NTE2_SCRATCH_HI) {
            let Some(prev) = index.checked_sub(1) else { return false; };
            prev
        } else { return false; };
    insts.get(lo + 1).is_some_and(|hi| {
        matches(&insts[lo], &NTE2_SCRATCH_LO) && matches(hi, &NTE2_SCRATCH_HI)
            && insts[lo].machine.offset.checked_add(8) == Some(hi.machine.offset)
    })
}

// GFX10 exposes the scratch base through S_GETREG and uses it for FLAT and
// SCRATCH instructions. The private aperture is not generally emulated by
// DXIL. Prove that neither base word can be observed before eliminating
// these writes. GLOBAL accesses are separate from the FLAT address space.
// Unknown hardware-register accesses, indirect stage exits and any possible
// private memory access fail closed, even when the current lowerer could
// translate some of them with its restricted scratch promotion.
fn nte2_scratch_may_observe(machine: &crate::gfx10::Instruction, fields: &Fields) -> bool {
    use crate::gfx10::Encoding;
    if matches!(machine.encoding, Encoding::Flat | Encoding::Scratch) {
        return true;
    }
    let Some(name) = machine.name() else { return true; };
    if name.starts_with("s_scratch_") || name == "s_endpgm_saved" {
        return true;
    }
    match machine.operation() {
        Operation::SGetregB32 => !matches!(fields, Fields::Sop { imm: Some(h), .. } if *h & 0x3f != 20 && *h & 0x3f != 21),
        Operation::SSetregB32 | Operation::SSetregImm32B32 => {
            if let Fields::Sop { imm: Some(h), .. } = fields {
                if !matches!(*h & 0x3f, 20 | 21) { return false; }
                machine.words.as_slice() != NTE2_SCRATCH_LO.as_slice()
                    && machine.words.as_slice() != NTE2_SCRATCH_HI.as_slice()
            } else { true }
        }
        _ => false,
    }
}

fn nte2_scratch_ir_unobserved(p: &Program) -> bool {
    p.blocks.iter().all(|block| {
        block.exit != Exit::Indirect && block.insts.iter().all(|i| {
            !nte2_scratch_may_observe(&i.machine, &i.fields)
        })
    })
}

fn nte2_scratch_native_unobserved(code: &[u8], wave64: bool) -> bool {
    // Inspect the actual decoded program as well as the SSA graph, so a
    // transformed IR (e.g. ray-query substitution) cannot conceal a use.
    crate::gfx10::decode(code).is_ok_and(|insts| insts.iter().all(|i| {
        !nte2_scratch_may_observe(i, &i.fields(wave64))
    }))
}

"###)?;
                    remove_once(&mut text, r###"            if matches!(id, 20 | 21) {
                let (b, i) = self.cur_site;
                if !nte2_scratch_pair(self.x.p, b, i) {
                    return Err("a noncanonical FLAT_SCRATCH register write");
                }
                let proof = if let Some(proof) = self.scratch_init_proof {
                    proof
                } else {
                    let proof = nte2_scratch_ir_unobserved(self.x.p)
                        && nte2_scratch_native_unobserved(&self.x.native.patched_code(), self.x.native.wave64);
                    self.scratch_init_proof = Some(proof);
                    proof
                };
                if !proof {
                    return Err("observable FLAT_SCRATCH base requires private memory semantics");
                }
                // A proven dead hardware-state write: host DXIL never observes it.
                return Ok(());
            }
"###)?;
                    remove_once(&mut text, r###"
#[cfg(test)]
mod nte2_scratch_prologue_tests {
    use super::*;
    use crate::gfx10::Encoding;

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn observed_prologue_is_admitted_only_as_a_complete_unused_pair() {
        let words = [0xba80f814, 0, 0xba80f815, 0x400, 0xbf810000];
        let bytes = code(&words);
        for wave64 in [false, true] {
            let p = crate::ir::build(&bytes, wave64, 8).unwrap();
            assert!(nte2_scratch_pair(&p, 0, 0));
            assert!(nte2_scratch_pair(&p, 0, 1));
            assert!(nte2_scratch_ir_unobserved(&p));
            assert!(nte2_scratch_native_unobserved(&bytes, wave64));
            let mut wrong = p.clone();
            wrong.blocks[0].insts[1].machine.words[1] = 0x401;
            assert!(!nte2_scratch_pair(&wrong, 0, 0));
            assert!(!nte2_scratch_pair(&wrong, 0, 1));
            let mut split = p.clone();
            split.blocks[0].insts[1].machine.offset += 4;
            assert!(!nte2_scratch_pair(&split, 0, 0));
            let mut indirect = p.clone();
            indirect.blocks[0].exit = Exit::Indirect;
            assert!(!nte2_scratch_ir_unobserved(&indirect));
        }
    }

    #[test]
    fn private_memory_and_getreg_are_not_silently_ignored() {
        for wave64 in [false, true] {
            for id in [20u32, 21] {
                let getreg = 0xb0000000 | (0x12 << 23) | (4 << 16) | (31 << 11) | id;
                let bytes = code(&[0xba80f814, 0, 0xba80f815, 0x400, getreg, 0xbf810000]);
                assert!(!nte2_scratch_native_unobserved(&bytes, wave64));
                let p = crate::ir::build(&bytes, wave64, 8).unwrap();
                assert!(!nte2_scratch_ir_unobserved(&p));
            }
            let bytes = code(&[0xba80f814, 0, 0xba80f815, 0x400, 0xbf810000]);
            let p = crate::ir::build(&bytes, wave64, 8).unwrap();
            for encoding in [Encoding::Flat, Encoding::Scratch] {
                let mut consumer = p.clone();
                let mut inst = consumer.blocks[0].insts[0].clone();
                inst.machine.encoding = encoding;
                consumer.blocks[0].insts.push(inst);
                assert!(!nte2_scratch_ir_unobserved(&consumer));
            }
            let bad = code(&[0xba80f814, 0, 0xba80f815, 0x401, 0xbf810000]);
            assert!(!nte2_scratch_native_unobserved(&bad, wave64));
        }
    }
}
"###)?;
                }
                _=>{}
            }
            out.push_str(&format!("{}:{}:",name,text.len()));
            out.push_str(&text);
        }
        (fingerprint(&out)==P74_LOWER_FINGERPRINT).then_some(out)
    }).as_deref()
}
pub(crate) fn incremental_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let reviewed=preview74_lower().is_some();
        let enabled=reviewed && !std::env::var_os("N_VICE_INCREMENTAL_CACHE").is_some_and(|v|v=="0");
        tracing::info!(enabled, reviewed, preserve_p75=reviewed_cache_runtime(), "N_VICE_INCREMENTAL_SHADER_CACHE");
        enabled
    })
}
pub(crate) fn preview74_shader_source(source: &'static str) -> &'static str {
    if source==LOWER { preview74_lower().unwrap_or_else(|| lower_source(source)) }
    else { shader_source(previous_container(source),false) }
}
fn no_hwreg_writes(code: &[u8]) -> bool {
    // Scan every aligned word as well as reachable decoded instructions:
    // a literal may conservatively look like a write, never the reverse.
    if code.len() % 4 != 0 || code.chunks_exact(4).any(|bytes| {
        let word=u32::from_le_bytes(bytes.try_into().unwrap());
        matches!(word & 0xff80_0000, 0xb980_0000 | 0xba80_0000)
    }) { return false; }
    jaxe_shader::gfx10::decode(code).is_ok_and(|insts| insts.iter().all(|i| {
        i.name().is_some_and(|name| !name.starts_with("s_setreg"))
    }))
}
pub(crate) fn scratch_independent(container: &[u8]) -> bool {
    // Fail closed for malformed data, unknown instructions, every HWREG write
    // and every program with per-hash rules (checked by the caller).
    let Ok(c)=jaxe_shader::Container::parse(container) else { return false; };
    let Some(dxil)=c.part(jaxe_shader::FourCC::DXIL) else { return false; };
    let Ok(programs)=jaxe_shader::native_programs(dxil.data) else { return false; };
    // No per-hash patches can apply here; pixel export patches are excluded below.
    let Some(p)=programs.iter().find(|p|matches!(p.stage,jaxe_shader::HwStage::Vs|jaxe_shader::HwStage::Ps|jaxe_shader::HwStage::Cs|jaxe_shader::HwStage::Ms)) else { return false; };
    // A pixel export patch is another possible code source. Conservatively
    // exclude pixel shaders from the migration rather than assuming it is safe.
    if p.stage==jaxe_shader::HwStage::Ps { return false; }
    no_hwreg_writes(&p.code)
}

const FINGERPRINTS: [(&str, (usize, u64)); 10] = [
    (P40_OPT, (71547, 0x76016bf22f305a64)),
    (CACHE, P761_CACHE_FINGERPRINT),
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
    fn incremental_fingerprints_match_reviewed_previews() {
        assert!(reviewed_cache_runtime());
        assert_eq!(cache_source(false), P75_CACHE);
        assert_eq!(fingerprint(preview75_lower().unwrap().as_str()), P75_LOWER_FINGERPRINT);
        assert_eq!(fingerprint(preview74_lower().unwrap()), P74_LOWER_FINGERPRINT);
        assert_ne!(fingerprint(&lower_identity().1), P75_LOWER_FINGERPRINT);
        assert!(previous_setup("unreviewed").is_none());
        assert!(!unaffected_by_sparse_sum(&[]));
        assert_ne!(previous_container(CONTAINER_SOURCE), CONTAINER_SOURCE);
        assert!(!unpacked_signatures(&[]));
        let mut rows = [0u8; 72];
        rows[0] = 2;
        rows[4] = 8;
        assert!(!unpacked_rows(&rows));
        rows[8 + 32 + 20] = 1;
        assert!(unpacked_rows(&rows));
        assert!(!unpacked_rows(&rows[..71]));
        assert_ne!(preview74_shader_source(LOWER), shader_source(LOWER,false));
    }
    #[test]
    fn incremental_hwreg_writes_fail_closed() {
        let bytes=|words:&[u32]| words.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>();
        assert!(no_hwreg_writes(&bytes(&[0xbf810000])));
        assert!(!no_hwreg_writes(&bytes(&[0xba80f814,0,0xba80f815,0x400,0xbf810000])));
        assert!(!no_hwreg_writes(&bytes(&[0xbf810000,0xba80f814,0])));
        assert!(!no_hwreg_writes(&[1,2,3]));
        assert!(!scratch_independent(b"invalid container"));
    }
    #[test]
    fn targeted_pixel_identity_preserves_only_reviewed_sources() {
        // The new binary64 feature metadata changes shader.rs, so the
        // historical exception must no longer match. Do not pretend the
        // changed emitter has the reviewed Preview 42 fingerprint.
        assert!(pixel_identity().is_none());
        assert_eq!(shader_source(PIXEL_SHADER,false),PIXEL_SHADER);
        assert_eq!(shader_source(PIXEL_RULES,false),PIXEL_RULES);
        assert!(lower_identity().1.contains(PIXEL_HOST));
    }

    #[test]
    fn nte2_production_lower_has_new_identity() {
        assert!(lower_manifest_matches(), "lower.rs includes and cache manifest must match in order");
        let identity = &lower_identity().1;
        for &(name, _, source) in LOWER_PARTS {
            if matches!(name, "float_recipes" | "integer_recipes" | "images") {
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
        assert!(!merge_equivalent());
        assert_eq!(shader_source(OPT, false), OPT);
        assert_ne!(OPT, P40_OPT);
        assert_eq!(previous_shader_source(OPT), PREV_OPT);
        assert_eq!(previous_shader_source(EMIT), PREV_EMIT);
        assert_eq!(preview23_shader_source(OPT), P23_OPT);
        assert_eq!(preview23_shader_source(EMIT), P23_EMIT);
        assert_eq!(preview23_cache_source(), P23_CACHE);
        assert_eq!(shader_source("unrelated", true), "unrelated");
    }
}
