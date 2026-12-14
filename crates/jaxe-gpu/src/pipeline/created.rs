//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans complete records
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::PCSTR;

use super::Shader;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    fresh_shaders: Vec<(String, Arc<[u8]>)>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    // A known, complete creation does not need another pending copy.
    // Never make the title wait on a disk operation. If the writer is
    // active, use the original staging path, which rechecks before saving.
    if let Ok(index) = DISK.try_lock()
        && let Some(index) = index.as_ref()
        && index.contains(key, shaders)
    {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.keys.insert(key.to_owned()) {
        noted.fresh.push((key.to_owned(), record.body()));
        for s in shaders {
            if noted.shaders.insert(s.hash.clone()) {
                noted.fresh_shaders.push((s.hash.clone(), s.container.clone()));
            }
        }
    }
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.quads.insert(key.to_owned()) {
        noted.fresh_quads.push(key.to_owned());
    }
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| !n.fresh.is_empty() || !n.fresh_shaders.is_empty() || !n.fresh_quads.is_empty())
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, and the pipelines with a quad mask variant.
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
}

impl Disk {
    fn contains(&self, key: &str, shaders: &[Arc<Shader>]) -> bool {
        self.keys.contains(key) && shaders.iter().all(|s| self.shaders.contains(&s.hash))
    }
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

// Scan one snapshot of the file. An incomplete tail is not a record.
// A mismatched header or I/O error must never be treated as an empty
// cache on the next save.
fn scan(path: &Path, tag: &[u8; 8], mut visit: impl FnMut(&[u8]) -> bool) -> io::Result<u64> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let length = file.metadata()?.len();
    if length == 0 { return Ok(0); }
    let mut file = BufReader::with_capacity(128 * 1024, file);
    let mut header = [0; 8];
    file.read_exact(&mut header)?;
    if &header != tag {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unrecognized pipeline cache header"));
    }
    let mut cursor = 8u64;
    let mut body = Vec::new();
    while length - cursor >= 4 {
        let mut size = [0u8; 4];
        file.read_exact(&mut size)?;
        let len = u32::from_le_bytes(size) as usize;
        if len as u64 > length - cursor - 4 { break; }
        body.clear();
        body.try_reserve(len).map_err(io::Error::other)?;
        body.resize(len, 0);
        file.read_exact(&mut body)?;
        if !visit(&body) { break; }
        cursor += len as u64 + 4;
    }
    Ok(cursor)
}

fn read_index(dir: &Path) -> io::Result<Disk> {
    let mut keys = HashSet::new();
    let whole = scan(&dir.join(FILE), TAG, |body| {
        let Some(record) = listed(body) else { return false; };
        keys.insert(record.key());
        true
    })?;
    let mut shaders = HashSet::new();
    let shaders_whole = scan(&dir.join(SHADERS_FILE), SHADERS_TAG, |body| {
        shaders.insert(blake3::hash(body).to_hex()[..16].to_owned());
        true
    })?;
    Ok(Disk { keys, whole, shaders, shaders_whole, quads: quads() })
}

// Buffer small records and stream large ones without staging a second
// complete batch. The caller keeps the batch until sync_data succeeds.
fn append<T: AsRef<[u8]>>(path: &Path, whole: u64, tag: &[u8; 8], bodies: &[(String, T)]) -> io::Result<u64> {
    let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    if file.metadata()?.len() < whole {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "pipeline cache was shortened"));
    }
    file.set_len(whole)?;
    file.seek(SeekFrom::End(0))?;
    let mut out = BufWriter::with_capacity(128 * 1024, file);
    let mut end = whole;
    if whole == 0 {
        out.write_all(tag)?;
        end += tag.len() as u64;
    }
    for (_, data) in bodies {
        let body = data.as_ref();
        let size = u32::try_from(body.len()).map_err(io::Error::other)?;
        out.write_all(&size.to_le_bytes())?;
        out.write_all(body)?;
        end += 4 + u64::from(size);
    }
    out.flush()?;
    out.get_ref().sync_data()?;
    Ok(end)
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<std::io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let (fresh, fresh_shaders, fresh_quads) = {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
        )
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() {
        return None;
    }
    let put_back = |new_shaders, new, new_quads: Vec<String>| {
        if let Some(noted) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend::<Vec<_>>(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
            noted.fresh_quads.extend(new_quads);
        }
    };
    if disk.is_none() {
        match read_index(&dir) {
            Ok(index) => *disk = Some(index),
            Err(e) => {
                put_back(fresh_shaders, fresh, fresh_quads);
                return Some(Err(e));
            }
        }
    }
    let disk = disk.as_mut().expect("initialized above");
    let new_shaders: Vec<_> = fresh_shaders.into_iter().filter(|(hash, _)| !disk.shaders.contains(hash)).collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    if !new_shaders.is_empty() {
        match append(&dir.join(SHADERS_FILE), disk.shaders_whole, SHADERS_TAG, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.into_iter().map(|(hash, _)| hash));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, &new) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        let written = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(QUADS_FILE)).and_then(|mut file| {
            file.write_all(new_quads.iter().map(|key| format!("{key}\n")).collect::<String>().as_bytes())
        });
        match written {
            Ok(()) => disk.quads.extend(new_quads),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

/// Visit only complete records, hashing each container once from its actual bytes.
#[cfg(test)]
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        whole += 4 + container.len();
        visit(blake3::hash(container), container);
    }
    whole as u64
}

// Intern just the referenced containers, in one sequential pass. The
// actual queue still follows listed_order (including offline compute first).
fn referenced(path: &Path, list: &[Listed], offline: bool) -> io::Result<HashMap<String, Arc<Shader>>> {
    read_references(path, list, offline, None)
}

fn read_references(path: &Path, list: &[Listed], offline: bool, mut disk: Option<&mut Disk>)
    -> io::Result<HashMap<String, Arc<Shader>>>
{
    let mut stages = HashMap::new();
    for record in super::make::listed_order(list, offline, |r| matches!(r.shaders.as_slice(), [("compute", _)])) {
        for &(stage, ref short) in &record.shaders {
            stages.entry(short.as_str()).or_insert(stage);
        }
    }
    let mut result = HashMap::with_capacity(stages.len());
    if !stages.is_empty() || disk.is_some() {
        let whole = scan(path, SHADERS_TAG, |body| {
            let hash = blake3::hash(body);
            let hex = hash.to_hex();
            let short = &hex[..16];
            if let Some(d) = disk.as_deref_mut() { d.shaders.insert(short.to_owned()); }
            if let Some(&stage) = stages.get(short) {
                result.insert(short.to_owned(), super::shader_hashed(stage, body, hash));
            }
            true
        })?;
        if let Some(d) = disk { d.shaders_whole = whole; }
    }
    Ok(result)
}

/// Walk recipes one at a time. Keep only ranked first-use candidates.
/// The quad variant and its base share the recorded graphics description.
fn early_list(path: &Path, scores: &HashMap<String,u64>, mut disk: Option<&mut Disk>) -> io::Result<Vec<Listed>> {
    let mut matches = Vec::with_capacity(scores.len());
    let mut seen = HashSet::new();
    if scores.is_empty() && disk.is_none() { return Ok(Vec::new()); }
    let whole = scan(path, TAG, |body| {
        let Some(record) = listed(body) else { return false; };
        let key = record.key();
        if let Some(d) = disk.as_deref_mut() { d.keys.insert(key.clone()); }
        if record.shaders.is_empty() || matches!(record.shaders.as_slice(), [("compute",_)]) {
            return true;
        }
        let normal = scores.get(&key).copied().unwrap_or(0);
        let quad = if record.state.is_some() {
            scores.get(&super::make::quad_key(&key)).copied().unwrap_or(0)
        } else { 0 };
        let score = normal.max(quad);
        if score > 0 && seen.insert(key) {
            matches.push((score,record));
        }
        true
    })?;
    if let Some(d) = disk { d.whole = whole; }
    matches.sort_by_key(|(cost,_)| std::cmp::Reverse(*cost));
    Ok(matches.into_iter().map(|(_,r)| r).collect())
}

pub(super) fn early_candidates(dir: &Path, scores: &HashMap<String,u64>)
    -> io::Result<(Vec<Listed>, HashMap<String, Arc<Shader>>)>
{
    // The optional warm pass and first save used to scan the same files
    // separately. Only the writer and this worker use this lock for I/O.
    // Publishing a partial index could incorrectly shorten a cache file.
    let mut saved = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fresh = saved.is_none().then(|| Disk {
        keys: HashSet::new(), whole: 0, shaders: HashSet::new(), shaders_whole: 0, quads: quads(),
    });
    let list = early_list(&dir.join(FILE), scores, fresh.as_mut())?;
    let shaders = read_references(&dir.join(SHADERS_FILE), &list, false, fresh.as_mut())?;
    if let Some(index) = fresh { *saved = Some(index); }
    Ok((list,shaders))
}

pub(crate) fn load_referenced(list: &[Listed], offline: bool) -> HashMap<String, Arc<Shader>> {
    let Some(dir) = super::blobs::dir() else { return HashMap::new(); };
    referenced(&dir.join(SHADERS_FILE), list, offline).unwrap_or_else(|error| {
        tracing::warn!(%error, "pipeline shader store unavailable");
        HashMap::new()
    })
}

// Retained only as a reference implementation for consistency and timing tests.
#[cfg(test)]
pub(crate) struct ListedShaders<'a>(HashMap<String, (blake3::Hash, &'a [u8], Option<Arc<Shader>>)>);

#[cfg(test)]
impl<'a> ListedShaders<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        let mut entries = HashMap::new();
        visit_shaders(bytes, |full, container| {
            entries.insert(full.to_hex()[..16].to_owned(), (full, container, None));
        });
        Self(entries)
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        let (full, bytes, held) = self.0.get_mut(short)?;
        Some(held.get_or_insert_with(|| super::shader_hashed(stage, bytes, *full)).clone())
    }
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    let Some(dir) = super::blobs::dir() else { return HashSet::new() };
    let listed = std::fs::read_to_string(dir.join(QUADS_FILE)).unwrap_or_default();
    listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Vec<(&'static str, String)>,
    /// A stream's subobjects, type and data; `None` if it was no stream.
    state: Option<Arc<[u8]>>,
}

impl Listed {
    /// The graphics state the title's call made of these subobjects.
    pub(crate) fn graphics(&self) -> Option<Box<GraphicsState>> {
        let mut graphics = Box::new(GraphicsState::default());
        let mut at = Reader(self.state.as_deref()?);
        while !at.0.is_empty() {
            let kind = at.u32()?;
            let bytes = at.u32()? as usize;
            let data = at.bytes(bytes)?;
            if kind == INPUT_LAYOUT {
                let Some((names, elements)) = input_layout(data) else { continue };
                let layout =
                    D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
                let mut subobject = [0u64; 3];
                subobject[0] = u64::from(kind);
                // SAFETY: the layout fits at +8 of the 24 bytes; the state
                // copies the elements and their names (`names` and
                // `elements` live until after the call).
                unsafe {
                    subobject.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
                    graphics.read(kind, subobject.as_ptr().cast());
                }
                drop(names);
            } else {
                // The type, then the data as the title had it at +4; the
                // room of the largest subobject, so a short record reads
                // zeros.
                let mut subobject = [0u8; 4 + 336];
                subobject[..4].copy_from_slice(&kind.to_le_bytes());
                let len = data.len().min(336);
                subobject[4..4 + len].copy_from_slice(&data[..len]);
                // SAFETY: a whole subobject of any type the state reads.
                unsafe { graphics.read(kind, subobject.as_ptr()) };
            }
        }
        Some(graphics)
    }

    /// The key the title pipeline has across runs (`make::key_of`).
    pub(crate) fn key(&self) -> String {
        super::make::key_of(self.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), self.graphics().as_deref())
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body.
fn listed(body: &[u8]) -> Option<Listed> {
    let mut at = Reader(body);
    let count = at.u8()?;
    let mut shaders = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            // Validate before accepting the record, then keep the exact
            // serialized state in one allocation (including unknown fields).
            let bytes = at.0;
            while !at.0.is_empty() {
                let _kind = at.u32()?;
                let len = at.u32()? as usize;
                at.bytes(len)?;
            }
            Some(Arc::from(bytes))
        }
    };
    Some(Listed { shaders, state })
}

/// The records of a file's bytes, and the length up to the last whole one
/// (0 for a file of another tag, or none).
#[cfg(test)]
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    let mut records = Vec::new();
    if !bytes.starts_with(TAG) {
        return (records, 0);
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        records.push(record.1);
    }
    (records, whole as u64)
}

/// Every creation the file holds; empty with no cache
/// folder or no file.
pub(crate) fn list() -> Vec<Listed> {
    let Some(dir) = super::blobs::dir() else { return Vec::new() };
    load_list(&dir.join(FILE)).unwrap_or_else(|error| {
        tracing::warn!(%error, "pipeline creation list unavailable");
        Vec::new()
    })
}

fn load_list(path: &Path) -> io::Result<Vec<Listed>> {
    let mut records = Vec::new();
    // Equal pipeline descriptions are common across shader permutations.
    // Use full byte equality and discard the lookup table after parsing.
    let mut states = HashSet::<Arc<[u8]>>::new();
    scan(path, TAG, |body| {
        let Some(mut record) = listed(body) else { return false; };
        if let Some(state) = record.state.as_mut() {
            if let Some(existing) = states.get(state.as_ref()) {
                *state = Arc::clone(existing);
            } else if states.len() < 16_384 {
                states.insert(Arc::clone(state));
            }
        }
        records.push(record);
        true
    })?;
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_recipe_can_still_have_a_missing_shader() {
        let shader = super::super::shader("pixel",b"fixture missing from store");
        let mut disk = Disk { keys: HashSet::from(["k".into()]), whole: 0,
            shaders: HashSet::new(), shaders_whole: 0, quads: HashSet::new() };
        assert!(!disk.contains("k", std::slice::from_ref(&shader)));
        disk.shaders.insert(shader.hash.clone());
        assert!(disk.contains("k", std::slice::from_ref(&shader)));
        assert!(!disk.contains("other", std::slice::from_ref(&shader)));
    }

    #[test]
    fn compact_states_reject_partial_headers_and_data() {
        assert!(listed(&[0,1,0,1]).is_none());
        assert!(listed(&[0,1,0,0,0,0,2,0,0,0,9]).is_none());
        let valid = listed(&[0,1,0,0,0,0,2,0,0,0,9,8]).unwrap();
        assert_eq!(valid.state.unwrap().as_ref(), &[0,0,0,0,2,0,0,0,9,8]);
    }

    #[test]
    fn early_candidates_require_a_matching_key() {
        let path = std::env::temp_dir().join(format!("nvice-early-{}.bin",std::process::id()));
        let body = |n| vec![1,0,n,0,0,0,0,0,0,0,1];
        let one = listed(&body(1)).unwrap().key();
        let two = listed(&body(2)).unwrap().key();
        let quad = super::super::make::quad_key(&two);
        let candidates = HashMap::from([(one.clone(),25),(quad,900)]);
        let records: Vec<_> = [1,3,2,1].map(|n| (String::new(),body(n))).into();
        append(&path,0,TAG,&records).unwrap();
        let keys: Vec<_> = early_list(&path,&candidates,None).unwrap().iter().map(Listed::key).collect();
        assert_eq!(keys,[two,one]);
        let all = load_list(&path).unwrap();
        assert!(Arc::ptr_eq(all[0].state.as_ref().unwrap(),all[2].state.as_ref().unwrap()));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "replay the user's history and cache without driver calls or writes"]
    fn replay_early_selection() {
        use super::super::make::{Pending,quad_key};
        let dir = std::path::PathBuf::from(std::env::var_os("JAXE_LIST_BENCH_DIR").unwrap());
        let history = std::fs::read_to_string(dir.join("opt-pso-hot-hybrid-v1.txt")).unwrap();
        let scores = super::super::hot::parse(&history);
        let plan = super::super::hot::WarmPlan::from_scores(&scores,512,true);
        let now = std::time::Instant::now();
        let (list,stored) = early_candidates(&dir, &plan.hot).unwrap();
        let mut found = HashSet::new();
        let mut held = Vec::new();
        for record in &list {
            let shaders: Vec<_> = record.shaders.iter().map(|(stage,hash)| {
                let shader = stored.get(hash).unwrap();
                assert_eq!(*stage,shader.stage);
                Arc::clone(shader)
            }).collect();
            let p = Pending::new(shaders,record.graphics());
            assert_eq!(p.key(),record.key());
            assert!(p.graphics.is_some());
            for k in [p.key().to_owned(),quad_key(p.key())] {
                if plan.hot.contains_key(&k) { found.insert(k); }
            }
            held.push(p);
        }
        let elapsed = now.elapsed().as_millis();
        {
            let reference = read_index(&dir).unwrap();
            let disk = DISK.lock().unwrap();
            let disk = disk.as_ref().unwrap();
            assert_eq!(disk.keys,reference.keys);
            assert_eq!(disk.shaders,reference.shaders);
            assert_eq!((disk.whole,disk.shaders_whole),(reference.whole,reference.shaders_whole));
        }
        let all = load_list(&dir.join(FILE)).unwrap();
        let mut states = HashSet::new();
        let mut original_bytes = 0;
        let mut shared_bytes = 0;
        let mut total = 0;
        let mut speculative = 0;
        let mut hot = HashSet::new();
        let mut unique = HashSet::new();
        let mut unique_hot = HashSet::new();
        let mut expected = HashSet::new();
        let mut keep = Vec::new();
        for record in &all {
            if let Some(state) = &record.state {
                let key = record.key();
                for k in [key.clone(),quad_key(&key)] {
                    if plan.hot.contains_key(&k) {expected.insert(k);}
                }
                let g = record.graphics().unwrap();
                let p = Pending::new(vec![],Some(g));
                unique.insert(Arc::as_ptr(p.graphics.as_ref().unwrap()));
                keep.push(p);
                original_bytes += state.len();
                if states.insert(state.as_ptr()) {shared_bytes += state.len();}
                total += 1;
                for (_,hash) in &record.shaders {hot.insert(hash);}
                if plan.speculate(&key) {
                    speculative += 1;
                    for (_,hash) in &record.shaders {unique_hot.insert(hash);}
                }
            }
        }
        assert_eq!(found,expected);
        println!("MATCHES={} SELECTED={} SCAN_MS={elapsed} EARLY_SHADERS={} STATES={total} UNIQUE={} STREAM_BYTES={original_bytes} SHARED_BYTES={shared_bytes} KNOWN={speculative} GFX_SHADERS={} KNOWN_SHADERS={}",
            found.len(),plan.hot.len(),stored.len(),unique.len(),hot.len(),unique_hot.len());
        if let Some(keys) = std::env::var_os("N_VICE_TEST_REPLAY_KEYS") {
            for k in std::fs::read_to_string(keys).unwrap().lines() {
                println!("REPLAY_KEY={k} found={}",found.contains(k));
            }
        }
    }

    #[test]
    fn streamed_cache_preserves_prefix_and_missing_references() {
        let dir = std::env::temp_dir().join(format!("nvice-scan-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(SHADERS_FILE);
        let big: Arc<[u8]> = Arc::from(vec![7; 256 * 1024]);
        let hash = blake3::hash(&big).to_hex()[..16].to_owned();
        let file = [(hash.clone(), big.clone()), (String::new(), Arc::from([2u8; 4]))];
        let whole = append(&path, 0, SHADERS_TAG, &file).unwrap();
        let mut out = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        out.write_all(&u32::MAX.to_le_bytes()).unwrap();
        drop(out);
        let mut seen = Vec::new();
        assert_eq!(scan(&path, SHADERS_TAG, |b| { seen.push(b.len()); true }).unwrap(), whole);
        assert_eq!(seen, [big.len(), 4]);
        let list = [Listed { shaders: vec![("compute", hash.clone()), ("pixel", "absent".to_owned())], state: None }];
        let stored = referenced(&path, &list, true).unwrap();
        assert_eq!(stored.len(), 1);
        assert!(Arc::ptr_eq(&stored[&hash], &super::super::shader("compute", &big)));
        let end = append(&path, whole, SHADERS_TAG, &file[1..]).unwrap();
        assert_eq!(end, whole + 8);
        assert_eq!(scan(&path, SHADERS_TAG, |_| true).unwrap(), end);
        assert!(scan(&path, TAG, |_| true).is_err());
        let records = dir.join(FILE);
        let body = vec![1, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        append(&records, 0, TAG, &[(String::new(), body), (String::new(), vec![2])]).unwrap();
        let old = parse(&std::fs::read(&records).unwrap());
        let new = load_list(&records).unwrap();
        assert_eq!(old.0.len(), 1);
        assert_eq!(new.len(), old.0.len());
        assert_eq!(new[0].key(), old.0[0].key());
        assert_eq!(scan(&records, TAG, |b| listed(b).is_some()).unwrap(), old.1);
        std::fs::remove_file(&records).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    // Run in fresh processes so peak working sets are comparable.
    #[test]
    #[ignore = "read-only comparison against a populated JAXE_LIST_BENCH_DIR"]
    fn creation_cache_peak() {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let dir = std::path::PathBuf::from(std::env::var_os("JAXE_LIST_BENCH_DIR").unwrap());
        let stream = std::env::var_os("N_VICE_TEST_STREAM").is_some_and(|s| s == "1");
        let start = std::time::Instant::now();
        let recipes = if stream { load_list(&dir.join(FILE)).unwrap() }
                      else { parse(&std::fs::read(dir.join(FILE)).unwrap()).0 };
        let bytes = if stream { Vec::new() } else { std::fs::read(dir.join(SHADERS_FILE)).unwrap() };
        let mut old = ListedShaders::new(&bytes);
        let new = if stream { referenced(&dir.join(SHADERS_FILE), &recipes, false).unwrap() } else { HashMap::new() };
        let mut digest = blake3::Hasher::new();
        let mut refs = 0;
        for r in &recipes {
            digest.update(r.key().as_bytes());
            for (stage, short) in &r.shaders {
                let s = if stream { new.get(short).unwrap().clone() } else { old.resolve(stage, short).unwrap() };
                digest.update(s.stage.as_bytes());
                digest.update(s.hash.as_bytes());
                refs += 1;
            }
        }
        let elapsed = start.elapsed().as_millis();
        // SAFETY: valid process pseudo-handle, initialized output with the declared size.
        let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        assert_ne!(unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) }, 0);
        println!("STREAM={stream} records={} refs={refs} peak={} ms={elapsed} digest={}", recipes.len(),
            counters.PeakWorkingSetSize, digest.finalize());
    }

    #[test]
    fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
        let data = b"synthetic listed shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let whole = file.len();
        file.extend_from_slice(&12u32.to_le_bytes());
        file.push(9);
        let mut count = 0;
        assert_eq!(visit_shaders(&file, |_, _| count += 1), whole as u64);
        assert_eq!(count, 1);
        let live = super::super::shader("pixel", data);
        let mut stored = ListedShaders::new(&file);
        assert!(stored.resolve("pixel", "not in the file").is_none());
        for _ in 0..2 { assert!(Arc::ptr_eq(&live, &stored.resolve("pixel", &live.hash).unwrap())); }
    }

    #[test]
    #[ignore = "offline timing: JAXE_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_listed_shader_resolution() {
        use std::time::Instant;
        let Some(dir) = std::env::var_os("JAXE_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let recipes = parse(&std::fs::read(dir.join(FILE)).unwrap()).0;
        let bytes = std::fs::read(dir.join(SHADERS_FILE)).unwrap();
        let mut expected = None;
        for fast in [false, true, true, false] {
            let began = Instant::now();
            let mut stored = ListedShaders::new(&bytes);
            let mut used = 0;
            let mut fingerprint = blake3::Hasher::new();
            for r in &recipes {
                for (stage, short) in &r.shaders {
                    let s = if fast { stored.resolve(stage, short).unwrap() }
                        else { super::super::shader(stage, stored.0.get(short).unwrap().1) };
                    fingerprint.update(s.stage.as_bytes());
                    fingerprint.update(s.hash.as_bytes());
                    used += 1;
                }
            }
            let digest = fingerprint.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
            println!("listed resolver cached={fast} records={} references={used} containers={} ms={:.2}", recipes.len(), stored.0.len(), began.elapsed().as_secs_f64() * 1000.0);
        }
    }
}
