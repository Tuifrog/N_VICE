//! AMD Radeon Anti-Lag 2 (`JAXE_ANTILAG2=1`): the driver holds the game's frame start back so that input is read
//! as late as the card allows, which shortens the time from a key to the frame showing it. Through the driver's
//! own extension (`amdxc64.dll`, `AmdExtD3DCreateInterface`), as AMD's Anti-Lag 2 SDK does it
//! (`ffx_antilag2_dx12.h`, MIT): created on the host device, then one update a frame, at the title's frame start
//! (right before it reads its input). Nothing happens on a card or driver without it (said once in the log).
//! Not used with frame generation (the launcher leaves it off there): that needs the SDK's frame-type signals.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::core::{GUID, HRESULT, Interface};

/// `IAmdExtAntiLagApi` (`44085fbe-e839-40c5-bf38-0ebc5ab4d0a6`).
const IID_ANTI_LAG: GUID = GUID::from_u128(0x44085fbe_e839_40c5_bf38_0ebc5ab4d0a6);

/// The SDK's `APIData_v1`: 32 bytes.
#[repr(C)]
struct ApiDataV1 {
    size: u32,
    version: u32,
    /// 1: on, 2: off.
    mode: u32,
    control: *const u8,
    control_len: u32,
    max_fps: u32,
}
const _: () = assert!(size_of::<ApiDataV1>() == 32);

/// `IUnknown` and its one method.
#[repr(C)]
struct Vtbl {
    _query: usize,
    _add_ref: usize,
    _release: usize,
    update: unsafe extern "system" fn(this: *mut c_void, data: *mut c_void) -> HRESULT,
}

struct Api(*mut c_void);
// SAFETY: the driver's interface is called from one thread at a time (the frame start), as the SDK does.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

impl Api {
    fn update(&self, data: *mut c_void) -> HRESULT {
        // SAFETY: a live interface from the driver; its first word is its method table.
        unsafe {
            let vtbl = *(self.0 as *const *const Vtbl);
            ((*vtbl).update)(self.0, data)
        }
    }
}

/// Whether Anti-Lag 2 is asked for.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("JAXE_ANTILAG2").is_some_and(|v| v == "1"))
}

/// The interface, made once on the host device; `None` where the driver has none.
fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let device = crate::host::host().map(|h| h.device.clone())?;
        let made = create(&device);
        match &made {
            Ok(_) => tracing::info!("Anti-Lag 2 on (JAXE_ANTILAG2=1)"),
            Err(why) => tracing::warn!("Anti-Lag 2 asked for, but not there: {why}"),
        }
        made.ok()
    })
    .as_ref()
}

fn create(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Result<Api, String> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows::core::s;
    type Create = unsafe extern "system" fn(outer: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT;
    // SAFETY: plain lookups of a module the AMD driver loads with the device.
    let module = unsafe { GetModuleHandleA(s!("amdxc64.dll")) }.map_err(|_| "no amdxc64.dll (not an AMD driver)".to_owned())?;
    // SAFETY: as above.
    let proc = unsafe { GetProcAddress(module, s!("AmdExtD3DCreateInterface")) }
        .ok_or("the driver has no AmdExtD3DCreateInterface")?;
    // SAFETY: the driver's export, with the signature AMD's SDK gives it.
    let create: Create = unsafe { std::mem::transmute(proc) };
    let mut out = std::ptr::null_mut();
    // SAFETY: the host device as the outer object, as the SDK passes it; out is local.
    let hr = unsafe { create(device.as_raw(), &IID_ANTI_LAG, &mut out) };
    if hr.is_err() || out.is_null() {
        return Err(format!("the driver gave no Anti-Lag 2 interface ({hr:?})"));
    }
    let api = Api(out);
    // On, at no frame cap, as the SDK's Update does on a change.
    let mut data = ApiDataV1 { size: 32, version: 1, mode: 1, control: std::ptr::null(), control_len: 0, max_fps: 0 };
    let hr = api.update((&raw mut data).cast());
    if hr.is_err() {
        return Err(format!("the driver refused Anti-Lag 2 ({hr:?})"));
    }
    Ok(api)
}

/// For the overlay: asked for, and whether the driver took it.
pub(crate) fn status() -> (bool, bool, u64) {
    (wanted(), wanted() && api().is_some(), UPDATES.load(std::sync::atomic::Ordering::Relaxed))
}

/// The driver's per-frame updates so far (the overlay shows them growing while Anti-Lag 2 works).
static UPDATES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// At the title's frame start: the SDK's per-frame update (the driver may wait here).
pub fn frame_start() {
    if !wanted() {
        return;
    }
    if let Some(api) = api() {
        if api.update(std::ptr::null_mut()).is_ok() {
            UPDATES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
