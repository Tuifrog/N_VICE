/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static HOST_IS_AMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator whether the host GPU is AMD (`VendorId == 0x1002`),
/// enabling AMD-only workarounds (such as BVH builder atomic UAV fences)
/// without affecting NVIDIA GPUs.
pub fn set_host_amd(on: bool) {
    HOST_IS_AMD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether BVH builder (`is_spilled`) atomic instructions emit a UAV device
/// memory fence (`dx.op.barrier(2)`): on by default on AMD GPUs (port of
/// ported from GPL-3.0 code), off by default
/// on NVIDIA, and overrideable via `JAXE_BVH_FENCES=0|1`.
pub fn bvh_fences_enabled() -> bool {
    match std::env::var("JAXE_BVH_FENCES").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => HOST_IS_AMD.load(std::sync::atomic::Ordering::Relaxed),
    }
}

static HOST_RDNA2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator whether the host GPU looks like AMD RDNA 2 under Windows: an AMD card
/// whose driver reports no byte offset views (`D3D12_OPTIONS22`), which every RDNA 2 card that
/// lost the device did and no RDNA 3 or 4 card does.
pub fn set_host_rdna2(on: bool) {
    HOST_RDNA2.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a heap index that is not marked non-uniform is read as one value for the wave
/// (`WaveReadLaneFirst`) before its handle is made ([`super::shader::Shader::heap_handle`]):
/// on by default on [`set_host_rdna2`] hosts, else off; `JAXE_HEAP_FIRST_LANE=0|1` overrides.
///
/// Why: AMD's Windows driver for RDNA 2 (amdxc64, GFX10.3) makes a wrong address from
/// `createHandleFromHeap` with an index loaded per lane inside a pixel program's divergent
/// code (the quad's live lanes, `quad_live`): the card faults inside the view heap's range
/// although the index is clamped, a page fault outside every resource ("device hung" seconds
/// into the world). Read as one value it is a scalar there. Found and measured on an
/// RX 6750 XT by a tester (the pixel programs drawn with the indirect mesh draws that fault).
/// An index without the non-uniform mark is the same in every lane by D3D12's rules, so this
/// changes no result where the rules hold.
pub fn heap_first_lane() -> bool {
    match std::env::var("JAXE_HEAP_FIRST_LANE").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => {
            HOST_IS_AMD.load(std::sync::atomic::Ordering::Relaxed)
                && HOST_RDNA2.load(std::sync::atomic::Ordering::Relaxed)
        }
    }
}

/// Programs whose every non-constant heap index is marked non-uniform (`NonUniformResourceIndex`)
/// in [`super::shader::Shader::heap_handle`], by the 16-hex-digit hash the log names them by.
///
/// Why: in these compute programs jaxe's own lowering gives the lanes of one wave different
/// indices (a scalar joined behind a per-lane branch: the slot index in some lanes, 0 in the
/// others) without the mark, so the index may be read from one lane, ours or the driver's. On
/// RDNA 2 the wave then samples a slot that holds another kind of view: a page fault outside
/// every resource. 3e28ebd6128bd351 is the first-cutscene and damage-effect crash (issue #13,
/// where an RX 6650 XT compiled and ran it marked without the fault; the same program in
/// testers' Radeon GPU Detective captures).
///
/// On by default on [`set_host_rdna2`] AMD hosts with that one program. 3e7c51f5a390d0f0
/// (indirect light, running at the crash in #19) is not in the default: one RX 6800 XT run with
/// it marked (one tester report) is all there is, so testers opt in.
/// `JAXE_HEAP_NONUNIFORM`: unset, empty or `default` the host's default; `on`/`1` the default
/// list on any host; `off`/`0`/`none` none; or hashes of 16 hex digits (`0x` allowed) separated
/// by commas, which replace the list (`default` among them adds the default list). A value with
/// none of these keeps the default. Marking every index of non-pixel programs made amdxc64 crash
/// on an RX 7800 XT, so it stays a short list.
pub fn heap_nonuniform_programs() -> Vec<u64> {
    const RDNA2: &[u64] = &[0x3e28_ebd6_128b_d351];
    let host = || {
        if HOST_IS_AMD.load(std::sync::atomic::Ordering::Relaxed)
            && HOST_RDNA2.load(std::sync::atomic::Ordering::Relaxed)
        {
            RDNA2.to_vec()
        } else {
            Vec::new()
        }
    };
    let value = std::env::var("JAXE_HEAP_NONUNIFORM").unwrap_or_default();
    parse_heap_nonuniform(&value, host(), RDNA2)
}

/// [`heap_nonuniform_programs`] of the value `value`, with `host` the host's default list and
/// `forced` the list `on` gives.
fn parse_heap_nonuniform(value: &str, host: Vec<u64>, forced: &[u64]) -> Vec<u64> {
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "default" => host,
        "off" | "0" | "none" | "false" | "no" => Vec::new(),
        "on" | "1" | "true" | "yes" => forced.to_vec(),
        list => {
            let mut programs = Vec::new();
            let mut understood = false;
            for token in list.split(',').map(str::trim) {
                if token == "default" {
                    programs.extend(host.iter().copied());
                    understood = true;
                    continue;
                }
                let digits = token.strip_prefix("0x").unwrap_or(token);
                if digits.len() == 16 {
                    if let Ok(h) = u64::from_str_radix(digits, 16) {
                        programs.push(h);
                        understood = true;
                    }
                }
            }
            if understood { programs } else { host }
        }
    }
}

#[cfg(test)]
mod heap_nonuniform_tests {
    use super::parse_heap_nonuniform as parse;
    const A: u64 = 0x3e28_ebd6_128b_d351;
    const B: u64 = 0x3e7c_51f5_a390_d0f0;

    #[test]
    fn default_and_off() {
        assert_eq!(parse("", vec![A], &[A]), vec![A]);
        assert_eq!(parse(" Default ", vec![A], &[A]), vec![A]);
        assert_eq!(parse("", vec![], &[A]), Vec::<u64>::new());
        for off in ["off", "0", "NONE", "false", "no"] {
            assert!(parse(off, vec![A], &[A]).is_empty(), "{off}");
        }
        for on in ["on", "1", "TRUE", "yes"] {
            assert_eq!(parse(on, vec![], &[A]), vec![A], "{on}");
        }
    }

    #[test]
    fn lists_and_junk() {
        assert_eq!(parse("3e28ebd6128bd351,3e7c51f5a390d0f0", vec![A], &[A]), vec![A, B]);
        assert_eq!(parse("0x3E7C51F5A390D0F0", vec![A], &[A]), vec![B]);
        assert_eq!(parse("default, 3e7c51f5a390d0f0", vec![A], &[A]), vec![A, B]);
        // nothing understood: the host's default stays
        assert_eq!(parse("compute", vec![A], &[A]), vec![A]);
        assert_eq!(parse("all", vec![A], &[A]), vec![A]);
        assert_eq!(parse("3e28ebd6", vec![A], &[A]), vec![A]);
    }
}

/// Whether the program being emitted ([`super::by_hash::current_hash`]) is one of
/// [`heap_nonuniform_programs`].
pub(super) fn heap_nonuniform_here() -> bool {
    let hash = super::by_hash::current_hash();
    hash != 0 && heap_nonuniform_programs().contains(&hash)
}

/// Whether the program is being lowered with console lanes in pairs ([`with_lane_pairs`]),
/// where a wave operation in a lane branch is not expected.
pub(super) fn in_lane_pairs() -> bool {
    LANE_PAIRS.get()
}

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_console_branches`].
    static CONSOLE_BRANCHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves`].
    static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_idle_lds_reads`].
    static IDLE_LDS_READS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_made`].
    static MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with their first-lane
/// reads of values made of scalars alone given as what the scalars make ([`super::made`]):
/// no wave operation and no exchange between the two host waves for those. Exact; asked for
/// per program (`super::by_hash`), so that every other program's translation stays as it is.
pub(super) fn with_made<R>(f: impl FnOnce() -> R) -> R {
    let was = MADE.replace(true);
    let r = f();
    MADE.set(was);
    r
}

/// Whether [`with_made`] holds on this thread.
pub(super) fn made_on() -> bool {
    MADE.get()
}

/// Runs `f` with the lowering of a program taken as the console runs it
/// ([`super::by_hash::Rule::ConsoleBranches`]): a console wave as two host waves that exchange,
/// with the rules that keep the exchanges (two group barriers each) to the values that do
/// depend on the other half. Those rules are only on here, so every other program is lowered
/// as before.
pub(super) fn with_console_branches<R>(f: impl FnOnce() -> R) -> R {
    let was = CONSOLE_BRANCHES.replace(true);
    let r = f();
    CONSOLE_BRANCHES.set(was);
    r
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(super) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with (`on`) the LDS reads of lanes outside EXEC kept inside the group's memory:
/// such a lane reads dword 0, where it otherwise reads at whatever its address register
/// holds (the result is dropped either way; `Lower::ds`). For the programs
/// [`super::by_hash::idle_lds_reads`] names, so that every other program is lowered as
/// before.
pub(super) fn with_idle_lds_reads<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let was = IDLE_LDS_READS.replace(on);
    let r = f();
    IDLE_LDS_READS.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(super) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// The refusal of a descriptor load that no instruction uses.
pub(super) const ONLY_DATA: &str = "a descriptor read only as data";

thread_local! {
    /// See [`with_measured_descriptors`].
    static MEASURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with eight-dword descriptor loads no instruction uses taken for 2D images
/// whose size the program reads (Trexies/VIwork c62ce6f6, 5b18c7ed: the title's
/// PS_PuddleDetect programs). Only for programs refused otherwise: a refused load is
/// harmless where nothing needs its dwords, and those programs must keep translating as
/// they did.
pub(super) fn with_measured_descriptors<R>(f: impl FnOnce() -> R) -> R {
    let was = MEASURED.replace(true);
    let r = f();
    MEASURED.set(was);
    r
}

thread_local! {
    /// See [`with_lane_pairs`].
    static LANE_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_quad_mask`].
    static QUAD_MASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with pixel programs lowered as their quad mask variant
/// ([`super::translate_quad_masked`]): the program begins by killing the pixel
/// whose bit of the [`super::shader::USER_QUAD_MASK`] dword is clear, reads
/// `SV_Position` for it (declared if the program does not), and is not
/// depth-tested before it runs (a killed pixel must not write depth or
/// stencil). Every other translation is as before.
pub(super) fn with_quad_mask<R>(f: impl FnOnce() -> R) -> R {
    let was = QUAD_MASK.replace(true);
    let r = f();
    QUAD_MASK.set(was);
    r
}

/// Runs `f` with console wave64 compute programs lowered as for a host of 64-lane waves and
/// then rewritten so that every host thread carries console lanes `n` and `n + 32`
/// ([`super::shader::Shader::pair_lanes`]): a host wave of 32 then is a whole console wave.
/// For the program as the console runs it (every branch on a lane mask taken by the wave,
/// [`crate::structure::structure_wide`]); other programs are refused by the rewrite.
pub(super) fn with_lane_pairs<R>(f: impl FnOnce() -> R) -> R {
    let was = LANE_PAIRS.replace(true);
    let r = f();
    LANE_PAIRS.set(was);
    r
}

/// Whether an instruction of this name samples with implicit derivatives, which the console
/// takes from the lanes of a quad (in a compute program: [`Lower::quad_lanes`]).
fn implicit_derivatives(name: &str) -> bool {
    matches!(name, "image_sample" | "image_sample_o" | "image_sample_cl" | "image_sample_b" | "image_sample_b_cl")
}

/// Whether a `ds_swizzle_b32` of this offset reads within each quad: its 2-bit selectors, or
/// and/or/xor masks that keep a lane's quad bits (2..4) and change only the two below.
fn quad_swizzle(offset: u32) -> bool {
    offset & 0x8000 != 0 || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4
}

/// The instructions of `p` (a program of `stage`) that read other lanes as the console's
/// lanes, by kind: a pixel program's reads within its quads (`ds_swizzle` and DPP quad
/// permutations: [`Lower::quad_read`]); a compute program's samples with implicit derivatives
/// ([`Lower::quad_lanes`]); its `ds_bpermute_b32` in a wave of 64 (each half on its own).
pub(super) fn lane_reads(p: &Program, stage: HwStage, wave64: bool) -> [usize; 3] {
    let mut n = [0; 3];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let name = inst.name();
        match (stage, &inst.fields) {
            (HwStage::Ps, Fields::Ds { offset0, offset1, .. }) if name == "ds_swizzle_b32" => {
                n[0] += usize::from(quad_swizzle(u32::from(*offset0) | u32::from(*offset1) << 8));
            }
            (HwStage::Ps, Fields::Valu(v)) => {
                n[0] += usize::from(matches!(v.dpp, Some(Dpp::Row { ctrl: 0..=0xFF, .. })));
            }
            (HwStage::Cs, _) if implicit_derivatives(name) => n[1] += 1,
            (HwStage::Cs, _) if wave64 && name == "ds_bpermute_b32" => n[2] += 1,
            _ => {}
        }
    }
    n
}

/// Whether lowering uses the forms for an adapter limited to 32 lanes.
pub fn host_uses_wave32() -> bool {
    // (lane pairs: lowered for waves of 64, which the pairing then makes of the host's)
    if LANE_PAIRS.get() {
        return false;
    }
    FORCED_WAVE32.get() || HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed) == 32
}

thread_local! {
    /// See [`with_forced_wave32`].
    static FORCED_WAVE32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the host runs waves of 64 lanes as its widest, and so (AMD RDNA) waves of 32
/// too: a program may then also be translated with the forms for 32 lanes
/// ([`with_forced_wave32`]).
pub(super) fn host_runs_wave64() -> bool {
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed) == 64
}

/// Runs `f` (one program's translation) with the forms for a host of 32-lane waves, on a
/// host whose widest waves are 64 lanes: for a program that does not translate for 64
/// lanes. What it makes declares its wave size (`WaveSize(32)`, or 64 where it still needs
/// them), which such a host takes either way.
pub(super) fn with_forced_wave32<R>(f: impl FnOnce() -> R) -> R {
    let was = FORCED_WAVE32.replace(true);
    let r = f();
    FORCED_WAVE32.set(was);
    r
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}


// N_VICE targeted RDNA pixel heap policy, revision 1.
// Two affected programs independently reported in larp #151/#906. Keep
// the existing global policy and explicit overrides; only the per-program
// rules digest changes when this targeted AMD workaround is applied.
fn targeted_pixel_policy(hash:u64,amd_windows:bool,explicit_off:bool,global:bool)->bool {
    amd_windows && !explicit_off && !global
        && matches!(hash,0x35df_f737_5942_8365 | 0xd361_48c3_4da5_3e8c)
}
pub(super) fn targeted_pixel_heap(hash:u64)->bool {
    // Almost every program is unaffected. Avoid extra environment lookups
    // on the hot translation path for all other hashes.
    if !matches!(hash,0x35df_f737_5942_8365 | 0xd361_48c3_4da5_3e8c) {return false;}
    let explicit_off=std::env::var("JAXE_HEAP_FIRST_LANE").ok().is_some_and(|v|v.trim()=="0");
    targeted_pixel_policy(hash,
        cfg!(windows) && HOST_IS_AMD.load(std::sync::atomic::Ordering::Relaxed),
        explicit_off,heap_first_lane())
}
pub(super) fn heap_first_lane_here()->bool {
    heap_first_lane() || targeted_pixel_heap(super::by_hash::current_hash())
}
#[cfg(test)]
mod nte2_targeted_pixel_policy_tests {
    use super::*;
    #[test]
    fn only_known_amd_pixel_programs_get_new_rule() {
        for h in [0x35df_f737_5942_8365,0xd361_48c3_4da5_3e8c] {
            assert!(targeted_pixel_policy(h,true,false,false));
            assert!(!targeted_pixel_policy(h,false,false,false));
            assert!(!targeted_pixel_policy(h,true,true,false));
            assert!(!targeted_pixel_policy(h,true,false,true));
        }
        for h in [0,0x4cc6_4e0e_379e_2541,0x06a8_af4c_9121_76a2,0x3b47_1c12_2be7_9b3e] {
            assert!(!targeted_pixel_policy(h,true,false,false));
        }
    }
}
