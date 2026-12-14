//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`jaxe_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `jaxe-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use jaxe_pipeline::{Cache, CacheKey, Converter};
#[path = "shader_cache_compat.rs"]
pub(crate) mod compat;
use jaxe_shader::emit::{HostShader, StaticSampler, UserData};
use jaxe_shader::resource::RootIndexedView;
use jaxe_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static EXEC_SELECTED: AtomicU64 = AtomicU64::new(0);
static V5_SELECTED: AtomicU64 = AtomicU64::new(0);
static LEGACY_HITS: AtomicU64 = AtomicU64::new(0);
static INCREMENTAL_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn incremental_hits() -> u64 { INCREMENTAL_HITS.load(Ordering::Relaxed) }
pub(crate) fn execution_selected() -> u64 { EXEC_SELECTED.load(Ordering::Relaxed) }
pub(crate) fn execution_v5_selected() -> u64 { V5_SELECTED.load(Ordering::Relaxed) }
pub(crate) fn legacy_hits() -> u64 { LEGACY_HITS.load(Ordering::Relaxed) }

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`jaxe_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `JAXE_` switch a translation reads, `jaxe_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| build_key(false, false, false, false, None))
}
fn legacy_build() -> Option<&'static [u8; 32]> {
    static LEGACY: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    LEGACY.get_or_init(|| compat::enabled().then(|| build_key(true, false, false, false, None))).as_ref()
}
fn previous_build() -> Option<&'static [u8; 32]> {
    static PREVIOUS: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    PREVIOUS.get_or_init(|| compat::enabled().then(|| build_key(false, true, false, false, None))).as_ref()
}
fn preview23_build() -> Option<&'static [u8; 32]> {
    static PREVIEW23: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    PREVIEW23.get_or_init(|| compat::enabled().then(|| build_key(false, false, true, false, None))).as_ref()
}
// Previous keys are computed once, without retaining another full copy of
// the lowerer's source text in every running process.
struct PreviousKeys {
    p75: [u8; 32],
    p74: [u8; 32],
}
fn incremental_build() -> Option<&'static PreviousKeys> {
    static KEY: OnceLock<Option<PreviousKeys>> = OnceLock::new();
    KEY.get_or_init(|| {
        if !compat::incremental_enabled() { return None; }
        let old = compat::preview75_lower()?;
        Some(PreviousKeys {
            p75: build_key(false, false, false, false, Some(&old)),
            p74: build_key(false, false, false, true, None),
        })
    }).as_ref()
}
fn build_key(legacy: bool, previous: bool, preview23: bool, incremental: bool, p75: Option<&str>) -> [u8; 32] {
        let limit = jaxe_shader::emit::loop_limit();
        if limit != jaxe_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "JAXE_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in jaxe_shader::sources().iter().copied()
            .map(|source| if let Some(old) = p75 { compat::preview75_shader_source(source, old) } else if incremental { compat::preview74_shader_source(source) } else if preview23 { compat::preview23_shader_source(source) } else if previous { compat::previous_shader_source(source) } else { compat::shader_source(source, legacy) })
            .chain([if preview23 { compat::preview23_cache_source() } else if previous { compat::previous_cache_source() } else { compat::cache_source(legacy) }]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&jaxe_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&jaxe_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then) and whether AMD BVH atomic fences are active.
        hash.update(&[
            u8::from(jaxe_shader::emit::host_uses_wave32()),
            u8::from(jaxe_shader::emit::bvh_fences_enabled()),
            u8::from(jaxe_shader::emit::heap_first_lane()),
        ]);
        // And the programs whose heap indices are marked non-uniform: their default list
        // depends on the host (RDNA 2), not only on JAXE_HEAP_NONUNIFORM.
        for program in jaxe_shader::emit::heap_nonuniform_programs() {
            hash.update(&program.to_le_bytes());
        }
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in jaxe_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&jaxe_shader::emit::shader_opt().to_le_bytes());
        if !legacy && !previous {
            hash.update(b"N_VICE_EXEC_V4");
            hash.update(&[u8::from(jaxe_shader::emit::execution_v4_active())]);
        }
        if !legacy && !previous && !preview23 {
            hash.update(b"N_VICE_EXEC_V5");
            hash.update(&[u8::from(jaxe_shader::emit::execution_v5_active())]);
        }
        *hash.finalize().as_bytes()
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| jaxe_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`jaxe_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| jaxe_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let v5 = jaxe_shader::emit::execution_v5_for(container);
    let v4 = !v5 && jaxe_shader::emit::execution_v4_for(container);
    let selected = v5 || v4;
    if v4 { EXEC_SELECTED.fetch_add(1, Ordering::Relaxed); }
    if v5 { V5_SELECTED.fetch_add(1, Ordering::Relaxed); }
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            if selected { None } else { legacy_build() },
            if selected { None } else { previous_build() },
            if v5 { None } else { preview23_build() },
            incremental_build(),
            jaxe_shader::emit::host_uses_wave32(),
            jaxe_shader::emit::differs_by_diagnostics(container),
            &jaxe_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<'a, F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
    promoted: AtomicBool,
    cache: &'a Cache,
    incremental: Option<&'static PreviousKeys>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        // Current namespace is checked by Cache before convert is called.
        // The new code changes masked Wave64 compute reductions. Only
        // unchanged programs may use a previous namespace. On a miss,
        // avoid parsing a container until an old entry actually exists.
        if let Some(keys) = self.incremental {
            let mut previous = input.to_vec();
            for (key, needs_scratch_check) in [(&keys.p75, false), (&keys.p74, true)] {
                if needs_scratch_check && input[34..KEYED] != [0u8; 32] { continue; }
                previous[..32].copy_from_slice(key);
                let path = self.cache.path_for(&CacheKey::new(self, &previous));
                let Ok(bytes) = std::fs::read(path) else { continue; };
                let container = &input[KEYED..];
                if compat::unaffected_by_sparse_sum(container)
                    && (!needs_scratch_check || compat::scratch_independent(container))
                    && decode(&bytes).is_some_and(|shader| compat::unpacked_signatures(&shader.dxil))
                {
                    self.promoted.store(true, Ordering::Relaxed);
                    return Ok(bytes);
                }
            }
        }
        self.promoted.store(false, Ordering::Relaxed);
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = jaxe_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`jaxe_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`jaxe_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    legacy: Option<&[u8; 32]>,
    previous: Option<&[u8; 32]>,
    preview23: Option<&[u8; 32]>,
    incremental: Option<&'static PreviousKeys>,
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let mut input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
        promoted: AtomicBool::new(false),
        cache,
        incremental,
    };
    // The Preview 18 translator produced a valid equivalent program.
    // Read old entries only; never generate or remove anything in that namespace.
    // The complete old settings/rules/host identity is still in the key.
    for old in [legacy, previous, preview23].into_iter().flatten().filter(|old| *old != build) {
        input[..32].copy_from_slice(old);
        let path = cache.path_for(&CacheKey::new(&converter, &input));
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            HITS.fetch_add(1, Ordering::Relaxed);
            LEGACY_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        input[..32].copy_from_slice(build);
    }
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = jaxe_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            if converter.promoted.load(Ordering::Relaxed) {
                INCREMENTAL_HITS.fetch_add(1, Ordering::Relaxed);
            }
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}
