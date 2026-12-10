//! Native resource metadata is independent of the host DXIL and its driver.
//! Cache only deterministic parser results, with an independent fingerprint.
use jaxe_shader::{Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, UsedResource};
use jaxe_shader::gfx10::{self, Encoding};
use jaxe_pipeline::{Cache, CacheKey, Converter};
use std::io::Read;
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};
use std::time::Instant;

const MAX_ENTRY: usize = 1024 * 1024;
static CACHE: OnceLock<Cache> = OnceLock::new();
// hits, misses, invalid/error, bypass, read us, write/convert us
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Metadata {
    pub used: Vec<UsedResource>,
    pub stores: bool,
    pub stores_by_address: bool,
    pub stores_images: bool,
    pub threads: Option<[u32; 3]>,
    pub native_bytes: u64,
    pub instructions: u64,
    pub decode_failures: u32,
}

pub(super) fn open(dir: std::path::PathBuf) {
    if std::env::var_os("N_VICE_METADATA_CACHE").is_some_and(|v| v == "1") {
        match Cache::open(dir) {
            Ok(cache) => { let _ = CACHE.set(cache); }
            Err(e) => tracing::warn!(error = %e, "N_VICE_METADATA_CACHE unavailable; using direct analysis"),
        }
    }
}
fn fingerprint() -> &'static [u8; 32] {
    static KEY: OnceLock<[u8;32]> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        let legacy = crate::shader_cache::compat::enabled();
        for src in jaxe_shader::sources().iter().copied()
            .map(|src| crate::shader_cache::compat::shader_source(src, legacy))
            .chain([crate::shader_cache::compat::metadata_source(legacy), include_str!("../../Cargo.toml"), include_str!("../../../../Cargo.lock")]) {
            h.update(&(src.len() as u64).to_le_bytes());
            h.update(src.as_bytes());
        }
        *h.finalize().as_bytes()
    })
}

fn flags(encoding: Encoding, name: Option<&str>) -> [bool; 3] {
    let store = name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"));
    let indirect = name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"));
    let buffer = match encoding {
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Smem | Encoding::Flat | Encoding::Global => store,
        Encoding::Sop1 => indirect,
        _ => false,
    };
    let address = match encoding {
        Encoding::Smem | Encoding::Flat | Encoding::Global => store,
        Encoding::Sop1 => indirect,
        _ => false,
    };
    let image = encoding == Encoding::Mimg && name.is_none_or(|n| n.contains("store") || n.contains("atomic"));
    [buffer, address, image]
}

pub(super) fn analyze(programs: Vec<NativeProgram>) -> Metadata {
    let mut result = Metadata { used: Vec::new(), stores: programs.is_empty(), stores_by_address: programs.is_empty(), stores_images: programs.is_empty(), threads: None, native_bytes: 0, instructions: 0, decode_failures: 0 };
    for p in &programs {
        result.native_bytes += p.code.len() as u64;
        match gfx10::decode(&p.code) {
            Ok(code) => {
                result.instructions += code.len() as u64;
                for i in code {
                    let [b,a,m] = flags(i.encoding, i.name());
                    result.stores |= b;
                    result.stores_by_address |= a;
                    result.stores_images |= m;
                }
            }
            Err(_) => {
                result.decode_failures += 1;
                result.stores = true;
                result.stores_by_address = true;
                result.stores_images = true;
            }
        }
        if result.threads.is_none() {
            if let jaxe_shader::native::StageIo::Cs(cs) = &p.io { result.threads = Some(cs.threads); }
        }
    }
    result.used = programs.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs)).map(|p| p.used).unwrap_or_default();
    result
}

fn direct(container: &[u8]) -> Result<Metadata, String> {
    let programs = super::translation_profile::measure(2, || {
        let c = Container::parse(container).map_err(|e| e.to_string())?;
        match c.part(FourCC::DXIL) {
            Some(part) => jaxe_shader::native_programs(part.data).map_err(|e| e.to_string()),
            None => Ok(Vec::new()),
        }
    })?;
    Ok(super::translation_profile::measure(4, || analyze(programs)))
}

fn encode(m: &Metadata, key: &[u8]) -> Vec<u8> {
    let mut out = b"NVM1".to_vec();
    let flags = u8::from(m.stores) | (u8::from(m.stores_by_address)<<1) | (u8::from(m.stores_images)<<2) | (u8::from(m.threads.is_some())<<3);
    out.push(flags);
    for n in m.threads.unwrap_or([0;3]) { out.extend(n.to_le_bytes()); }
    out.extend(m.native_bytes.to_le_bytes());
    out.extend(m.instructions.to_le_bytes());
    out.extend(m.decode_failures.to_le_bytes());
    out.extend((m.used.len() as u32).to_le_bytes());
    for u in &m.used {
        let (kind, other) = match u.kind { ResourceType::Srv => (0,0), ResourceType::Sampler => (1,0), ResourceType::Cbv => (2,0), ResourceType::Uav => (3,0), ResourceType::Other(v) => (4,v) };
        let (root, raw) = match u.root { RootType::Constants => (0,0), RootType::Descriptor => (1,0), RootType::Table => (2,0), RootType::ImmediateSampler => (3,0), RootType::ResourceHeap => (4,0), RootType::SamplerHeap => (5,0), RootType::Other(v) => (6,v) };
        out.extend([kind,other,root,u.dwords,u.user_data,u.slot]);
        for n in [raw,u.table_offset_dwords,u.lower_bound,u.stride] { out.extend(n.to_le_bytes()); }
    }
    let mut h = blake3::Hasher::new(); h.update(key); h.update(&out);
    out.extend(h.finalize().as_bytes());
    out
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self,n:usize)->Option<&'a [u8]> { let (a,b)=self.0.split_at_checked(n)?; self.0=b; Some(a) }
    fn byte(&mut self)->Option<u8> { Some(self.take(1)?[0]) }
    fn word(&mut self)->Option<u32> { Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?)) }
    fn wide(&mut self)->Option<u64> { Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?)) }
}
fn decode(bytes: &[u8], key: &[u8]) -> Option<Metadata> {
    if bytes.len() > MAX_ENTRY || bytes.len() < 32 { return None; }
    let (body, digest) = bytes.split_at(bytes.len()-32);
    let mut h=blake3::Hasher::new(); h.update(key); h.update(body);
    if h.finalize().as_bytes().as_slice() != digest { return None; }
    let mut r=Reader(body);
    if r.take(4)? != b"NVM1" { return None; }
    let f=r.byte()?; if f & !15 != 0 { return None; }
    let threads=[r.word()?,r.word()?,r.word()?];
    let native_bytes=r.wide()?; let instructions=r.wide()?; let decode_failures=r.word()?;
    let n=r.word()? as usize;
    if n.checked_mul(22)? != r.0.len() { return None; }
    let mut used=Vec::with_capacity(n);
    for _ in 0..n {
        let kind=r.byte()?; let other=r.byte()?; let root=r.byte()?;
        let dwords=r.byte()?; let user_data=r.byte()?; let slot=r.byte()?; let raw=r.word()?;
        let kind=match kind {0=>ResourceType::Srv,1=>ResourceType::Sampler,2=>ResourceType::Cbv,3=>ResourceType::Uav,4=>ResourceType::Other(other),_=>return None};
        let root=match root {0=>RootType::Constants,1=>RootType::Descriptor,2=>RootType::Table,3=>RootType::ImmediateSampler,4=>RootType::ResourceHeap,5=>RootType::SamplerHeap,6=>RootType::Other(raw),_=>return None};
        used.push(UsedResource {kind,root,dwords,user_data,slot,table_offset_dwords:r.word()?,lower_bound:r.word()?,stride:r.word()?});
    }
    Some(Metadata {used,stores:f&1!=0,stores_by_address:f&2!=0,stores_images:f&4!=0,threads:(f&8!=0).then_some(threads),native_bytes,instructions,decode_failures})
}
struct Build<'a> { container: &'a [u8], made: OnceLock<Metadata> }
impl Converter for Build<'_> {
    fn id(&self)->&'static str { "nvice.native-metadata" }
    fn version(&self)->u32 { 1 }
    fn convert(&self,input:&[u8])->anyhow::Result<Vec<u8>> {
        let m=direct(self.container).map_err(anyhow::Error::msg)?;
        let bytes=encode(&m,input);
        let _ = self.made.set(m);
        anyhow::ensure!(bytes.len() <= MAX_ENTRY, "metadata too large");
        Ok(bytes)
    }
}
fn read(path:&std::path::Path,key:&[u8])->Option<Metadata> {
    let start=Instant::now();
    let result=(|| { let mut bytes=Vec::new(); std::fs::File::open(path).ok()?.take(MAX_ENTRY as u64+1).read_to_end(&mut bytes).ok()?; decode(&bytes,key) })();
    COUNTS[4].fetch_add(start.elapsed().as_micros() as u64,Relaxed);
    result
}
pub(super) fn get(container:&[u8])->Result<Metadata,String> {
    let Some(cache)=CACHE.get() else { COUNTS[3].fetch_add(1,Relaxed); return direct(container); };
    let mut key=[0u8;64]; key[..32].copy_from_slice(fingerprint()); key[32..].copy_from_slice(blake3::hash(container).as_bytes());
    let converter=Build {container, made: OnceLock::new()};
    let path=cache.path_for(&CacheKey::new(&converter,&key));
    if path.is_file() {
        if let Some(m)=read(&path,&key) { COUNTS[0].fetch_add(1,Relaxed); return Ok(m); }
        // Never trust damaged metadata or delete another process's entry.
        COUNTS[2].fetch_add(1,Relaxed); return direct(container);
    }
    COUNTS[1].fetch_add(1,Relaxed);
    let start=Instant::now();
    let made=cache.get_or_convert(&converter,&key);
    COUNTS[5].fetch_add(start.elapsed().as_micros() as u64,Relaxed);
    if let Some(m)=converter.made.into_inner() {
        if made.is_err() { COUNTS[2].fetch_add(1,Relaxed); }
        return Ok(m);
    }
    if let Ok(path)=made { if let Some(m)=read(&path,&key) { return Ok(m); } }
    COUNTS[2].fetch_add(1,Relaxed); direct(container)
}
static MESH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(super) fn record_mesh(m: &Metadata, dxil_bytes: usize) {
    if !super::adaptive::diagnostics() { return; }
    MESH[0].fetch_add(1, Relaxed);
    MESH[1].fetch_add(m.native_bytes, Relaxed);
    MESH[2].fetch_add(m.instructions, Relaxed);
    MESH[3].fetch_max(m.instructions, Relaxed);
    MESH[4].fetch_add(dxil_bytes as u64, Relaxed);
    MESH[5].fetch_add(u64::from(m.decode_failures), Relaxed);
}
pub(super) fn report() {
    let [shaders,native_bytes,instructions,max_instructions,dxil_bytes,decode_failures] = MESH.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(shaders,native_bytes,instructions,max_instructions,dxil_bytes,decode_failures,"N_VICE_MESH_COMPLEXITY");
    let [hits,misses,invalid,bypass,read_us,convert_publish_us]=COUNTS.each_ref().map(|a| a.load(Relaxed));
    tracing::info!(enabled=CACHE.get().is_some(),hits,misses,invalid,bypass,read_us,convert_publish_us,"N_VICE_METADATA_CACHE");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn flags_match_original_cases() {
        assert_eq!(flags(Encoding::Mubuf,Some("buffer_store_dword")),[true,false,false]);
        assert_eq!(flags(Encoding::Global,Some("global_atomic_add")),[true,true,false]);
        assert_eq!(flags(Encoding::Mimg,None),[false,false,true]);
        assert_eq!(flags(Encoding::Sop1,Some("s_setpc_b64")),[true,true,false]);
        assert_eq!(flags(Encoding::Flat,Some("scratch_store_dword")),[false,false,false]);
    }
    #[test] fn metadata_roundtrip_and_corruption() {
        let mut m=analyze(Vec::new()); m.threads=Some([8,4,1]);
        m.used.push(UsedResource {kind:ResourceType::Other(255),root:RootType::Other(u32::MAX),table_offset_dwords:3,lower_bound:4,stride:8,dwords:4,user_data:2,slot:1});
        let mut bytes=encode(&m,b"key"); assert_eq!(decode(&bytes,b"key"),Some(m));
        assert!(decode(&bytes,b"wrong").is_none()); bytes[5]^=1;
        assert!(decode(&bytes,b"key").is_none());
    }
}
