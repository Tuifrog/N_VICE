//! N_VICE non-client caption painting. The original window procedure still
//! handles all hit tests, resizing, native caption buttons and system commands.
//! No child window, client-area change, timer or GPU draw is introduced.

use std::{cell::Cell, ffi::c_void, ptr};
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMNCRP_DISABLED, DWMNCRP_USEWINDOWSTYLE,
    DWMWA_ALLOW_NCPAINT, DWMWA_NCRENDERING_POLICY,
};
use windows::Win32::UI::WindowsAndMessaging::InternalGetWindowText;

type Handle = *mut c_void;
type Subclass = unsafe extern "system" fn(Handle, u32, usize, isize, usize, usize) -> isize;
const ID: usize = 0x4E564943;
const CAPTION_STYLE: u32 = 0x00C00000;
const WM_NCDESTROY: u32 = 0x0082;
const WM_NCPAINT: u32 = 0x0085;
const WM_NCACTIVATE: u32 = 0x0086;
const WM_SETTEXT: u32 = 0x000C;
const WM_WINDOWPOSCHANGED: u32 = 0x0047;
const WM_STYLECHANGED: u32 = 0x007D;
const WM_DPICHANGED: u32 = 0x02E0;
const WM_GETTITLEBARINFOEX: u32 = 0x033F;
const STATE_INVISIBLE: u32 = 0x8000;
const STATE_OFFSCREEN: u32 = 0x10000;
const GRAPHITE: u32 = 0x001b1510;
const CYAN: u32 = 0x00f8bd38;
const WHITE: u32 = 0x00efebe7;
const MUTED: u32 = 0x00b6aaa0;
const DT_TEXT: u32 = 0x20 | 0x04 | 0x8000 | 0x0800; // SINGLELINE, VCENTER, END_ELLIPSIS, NOPREFIX
const DT_CALCRECT: u32 = 0x400;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Rect { left: i32, top: i32, right: i32, bottom: i32 }
impl Rect {
    fn width(self) -> i32 { self.right.saturating_sub(self.left) }
    fn height(self) -> i32 { self.bottom.saturating_sub(self.top) }
    fn valid(self) -> bool { self.width() > 0 && self.height() > 0 }
    fn within(self, r: Self) -> bool {
        self.valid() && self.left >= r.left && self.right <= r.right
            && self.top >= r.top && self.bottom <= r.bottom
    }
    fn relative(self, r: Self) -> Self {
        Self { left: self.left-r.left, top: self.top-r.top,
            right: self.right-r.left, bottom: self.bottom-r.top }
    }
}

#[repr(C)]
#[derive(Default)]
struct WindowInfo {
    size: u32, window: Rect, client: Rect, style: u32, exstyle: u32,
    status: u32, border_x: u32, border_y: u32, atom: u16, creator: u16,
}

#[repr(C)]
#[derive(Default)]
struct TitleInfo {
    size: u32, title: Rect, state: [u32; 6],
}
#[repr(C)]
#[derive(Default)]
struct TitleInfoEx {
    size: u32, title: Rect, state: [u32; 6], rect: [Rect; 6],
}

// The raw Win32 signatures below mirror the public SDK ABI. Keep the
// existing windows crate's feature set and avoid a new library dependency.
#[link(name = "comctl32")]
unsafe extern "system" {
    fn SetWindowSubclass(hwnd: Handle, proc: Subclass, id: usize, data: usize) -> i32;
    fn RemoveWindowSubclass(hwnd: Handle, proc: Subclass, id: usize) -> i32;
    fn DefSubclassProc(hwnd: Handle, msg: u32, w: usize, l: isize) -> isize;
}
#[link(name = "user32")]
unsafe extern "system" {
    fn GetWindowInfo(hwnd: Handle, info: *mut WindowInfo) -> i32;
    fn GetTitleBarInfo(hwnd: Handle, info: *mut TitleInfo) -> i32;
    fn GetDpiForWindow(hwnd: Handle) -> u32;
    fn IsIconic(hwnd: Handle) -> i32;
    fn SendMessageW(hwnd: Handle, msg: u32, w: usize, l: isize) -> isize;
    fn GetWindowDC(hwnd: Handle) -> Handle;
    fn ReleaseDC(hwnd: Handle, dc: Handle) -> i32;
    fn FillRect(dc: Handle, rect: *const Rect, brush: Handle) -> i32;
    fn DrawTextW(dc: Handle, text: *mut u16, len: i32, rect: *mut Rect, flags: u32) -> i32;
    fn RedrawWindow(hwnd: Handle, rect: *const Rect, region: Handle, flags: u32) -> i32;
}
#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateSolidBrush(color: u32) -> Handle;
    fn DeleteObject(obj: Handle) -> i32;
    fn SetBkMode(dc: Handle, mode: i32) -> i32;
    fn SetTextColor(dc: Handle, color: u32) -> u32;
    fn SaveDC(dc: Handle) -> i32;
    fn RestoreDC(dc: Handle, saved: i32) -> i32;
    fn SelectObject(dc: Handle, obj: Handle) -> Handle;
    fn CreateFontW(height: i32, width: i32, escapement: i32, orientation: i32, weight: i32,
        italic: u32, underline: u32, strikeout: u32, charset: u32, out_precision: u32,
        clip_precision: u32, quality: u32, pitch: u32, face: *const u16) -> Handle;
}

pub(super) fn enabled() -> bool {
    // Preview 33 disabled DWM non-client rendering and left a broken frame.
    // Retire this path even for direct launches with stale environment settings.
    false
}

fn scaled(n: i32, dpi: u32) -> i32 {
    (n * dpi.clamp(96, 480) as i32 + 48) / 96
}

// Limit the painted area to the title itself, excluding the system menu,
// all visible caption buttons, and the client/swap-chain rectangle.
fn content_rect(window: Rect, client: Rect, title: Rect, buttons: &[Rect], dpi: u32) -> Option<Rect> {
    if !title.within(window) || title.bottom > client.top { return None; }
    let mut r = title;
    if let Some(left) = buttons.iter().filter(|b| b.valid() && b.top < title.bottom
        && b.bottom > title.top && b.left >= title.left && b.left < title.right)
        .map(|b| b.left).min()
    {
        r.right = left;
    } else {
        // Conservative Windows 11 button reserve when the extended title
        // bar geometry isn't available. Never draw over unknown controls.
        r.right = r.right.saturating_sub(scaled(150,dpi));
    }
    (r.width() >= scaled(120,dpi) && r.height() >= scaled(12,dpi))
        .then(|| r.relative(window))
}

fn geometry(hwnd: Handle) -> Option<(Rect,u32)> {
    // SAFETY: valid window on its owning thread; initialized SDK structures.
    unsafe {
        if IsIconic(hwnd) != 0 { return None; }
        let mut w = WindowInfo { size: size_of::<WindowInfo>() as u32, ..Default::default() };
        if GetWindowInfo(hwnd,&mut w) == 0 || w.style & CAPTION_STYLE != CAPTION_STYLE { return None; }
        let mut t = TitleInfo { size: size_of::<TitleInfo>() as u32, ..Default::default() };
        if GetTitleBarInfo(hwnd,&mut t) == 0 || t.state[0] & (STATE_INVISIBLE | STATE_OFFSCREEN) != 0 {
            return None;
        }
        let mut ex = TitleInfoEx { size: size_of::<TitleInfoEx>() as u32, ..Default::default() };
        SendMessageW(hwnd,WM_GETTITLEBARINFOEX,0,(&raw mut ex) as isize);
        let mut buttons = [Rect::default();4];
        for (out,i) in buttons.iter_mut().zip([2usize,3,4,5]) {
            if ex.state[i] & (STATE_INVISIBLE | STATE_OFFSCREEN) == 0 { *out = ex.rect[i]; }
        }
        let dpi = GetDpiForWindow(hwnd).max(96);
        content_rect(w.window,w.client,t.title,&buttons,dpi).map(|r|(r,dpi))
    }
}

thread_local! {
    static PAINTING: Cell<bool> = const { Cell::new(false) };
    static INSTALLED: Cell<Handle> = const { Cell::new(ptr::null_mut()) };
}
struct Painting;
impl Drop for Painting {
    fn drop(&mut self) { PAINTING.with(|p| p.set(false)); }
}

// Safety: a window DC and local rectangle; the brush is deleted after use.
unsafe fn fill(dc: Handle, r: Rect, color: u32) -> bool {
    unsafe {
        let brush = CreateSolidBrush(color);
        if brush.is_null() { return false; }
        let ok = FillRect(dc,&r,brush) != 0;
        DeleteObject(brush);
        ok
    }
}

// Safety: a window DC with the caption font selected; no DT_MODIFYSTRING.
unsafe fn field(dc: Handle, text: &str, color: u32, area: Rect, x: i32) -> i32 {
    if x >= area.right || text.is_empty() { return x; }
    let mut utf16: Vec<u16> = text.encode_utf16().collect();
    let len = utf16.len().min(i32::MAX as usize) as i32;
    let mut measured = Rect { left:0, top:0, right:0, bottom:area.height() };
    unsafe {
        DrawTextW(dc,utf16.as_mut_ptr(),len,&mut measured,0x20 | DT_CALCRECT | 0x0800);
        let mut r = Rect { left:x, ..area };
        SetTextColor(dc,color);
        DrawTextW(dc,utf16.as_mut_ptr(),len,&mut r,DT_TEXT);
    }
    x.saturating_add(measured.width())
}

fn paint(hwnd: Handle) -> bool {
    if PAINTING.with(|p| p.replace(true)) { return false; }
    let _painting = Painting;
    let Some((r,dpi)) = geometry(hwnd) else { return false; };
    // SAFETY: all GDI handles are used only on this window thread; the
    // selected font and DC state are restored before deleting/releasing.
    unsafe {
        let dc = GetWindowDC(hwnd);
        if dc.is_null() { return false; }
        let saved = SaveDC(dc);
        if saved == 0 { ReleaseDC(hwnd,dc); return false; }
        let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
        let font = CreateFontW(-scaled(13,dpi),0,0,0,500,0,0,0,1,0,0,5,0,face.as_ptr());
        if !font.is_null() { SelectObject(dc,font); }
        let ok = fill(dc,r,GRAPHITE);
        if ok {
            let line = Rect { top:r.bottom-scaled(1,dpi), ..r };
            let _ = fill(dc,line,CYAN);
            SetBkMode(dc,1);
            let mut buf = [0u16;512];
            let n = InternalGetWindowText(HWND(hwnd),&mut buf).clamp(0,512) as usize;
            let title = String::from_utf16_lossy(&buf[..n]);
            let area = Rect { left:r.left+scaled(8,dpi), right:r.right-scaled(8,dpi),
                bottom:line.top, ..r };
            let mut x = field(dc,"N_VICE",CYAN,area,area.left);
            for part in title.split(" | ").filter(|s| !s.is_empty() && *s != "N_VICE") {
                x = field(dc,"  |  ",MUTED,area,x);
                let color = if part.ends_with(" FPS") { CYAN } else { WHITE };
                x = field(dc,part,color,area,x);
            }
        }
        RestoreDC(dc,saved);
        if !font.is_null() { DeleteObject(font); }
        ReleaseDC(hwnd,dc);
        ok
    }
}

unsafe extern "system" fn subclass(hwnd: Handle, msg: u32, w: usize, l: isize,
    _id: usize, _data: usize) -> isize {
    // SAFETY: comctl32 installed the callback on this HWND's owner thread.
    unsafe {
        if msg == WM_NCDESTROY {
            RemoveWindowSubclass(hwnd,subclass,ID);
            INSTALLED.with(|s| s.set(ptr::null_mut()));
            return DefSubclassProc(hwnd,msg,w,l);
        }
        let result = DefSubclassProc(hwnd,msg,w,l);
        if matches!(msg, WM_NCPAINT | WM_NCACTIVATE | WM_SETTEXT | WM_WINDOWPOSCHANGED
            | WM_STYLECHANGED | WM_DPICHANGED)
        {
            let _ = paint(hwnd);
        }
        result
    }
}

pub(super) fn install(hwnd: HWND) {
    let raw = hwnd.0;
    if INSTALLED.with(|s| s.get() == raw) { return; }
    // No custom frame if it cannot be measured safely at installation.
    if geometry(raw).is_none() {
        tracing::warn!("N_VICE_CUSTOM_CAPTION geometry unavailable; native fallback");
        return;
    }
    // SAFETY: called exclusively via a message delivered to the owning
    // window thread; DWM attributes are four-byte values.
    unsafe {
        if SetWindowSubclass(raw,subclass,ID,0) == 0 {
            tracing::warn!("N_VICE_CUSTOM_CAPTION subclass unavailable; native fallback");
            return;
        }
        let disabled = DWMNCRP_DISABLED.0; // Permit non-client GDI painting.
        let allow = 1i32;
        let policy = DwmSetWindowAttribute(hwnd,DWMWA_NCRENDERING_POLICY,
            ptr::from_ref(&disabled).cast(),4);
        let _ = DwmSetWindowAttribute(hwnd,DWMWA_ALLOW_NCPAINT,ptr::from_ref(&allow).cast(),4);
        let painted = policy.is_ok() && paint(raw);
        if painted {
            INSTALLED.with(|s| s.set(raw));
        } else {
            // Restore DWM rendering, rather than leaving a partly installed
            // frame if the window/DC or composition policy rejects it.
            RemoveWindowSubclass(raw,subclass,ID);
            let normal = DWMNCRP_USEWINDOWSTYLE.0;
            let _ = DwmSetWindowAttribute(hwnd,DWMWA_NCRENDERING_POLICY,ptr::from_ref(&normal).cast(),4);
            let disallow = 0i32;
            let _ = DwmSetWindowAttribute(hwnd,DWMWA_ALLOW_NCPAINT,ptr::from_ref(&disallow).cast(),4);
            RedrawWindow(raw,ptr::null(),ptr::null_mut(),0x0400 | 0x0100 | 1);
            super::apply_native_caption(hwnd);
        }
        tracing::info!(installed = painted, painted, "N_VICE_CUSTOM_CAPTION");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn caption_respects_client_and_buttons() {
        let w = Rect { left:100, top:100, right:1100, bottom:800 };
        let c = Rect { left:108, top:136, right:1092, bottom:792 };
        let t = Rect { left:132, top:108, right:1092, bottom:136 };
        let button = Rect { left:954, top:108, right:1000, bottom:136 };
        assert_eq!(content_rect(w,c,t,&[button],96),Some(Rect { left:32, top:8, right:854, bottom:36 }));
        assert_eq!(content_rect(w,c,t,&[],96).unwrap().right,842);
        assert!(content_rect(w,c,Rect { bottom:137, ..t },&[button],96).is_none());
        assert!(content_rect(w,c,Rect { right:200, ..t },&[],96).is_none());
    }
    #[test]
    fn caption_scaling_at_high_dpi() {
        assert_eq!(scaled(8,144),12);
        assert_eq!(scaled(150,192),300);
    }
}
