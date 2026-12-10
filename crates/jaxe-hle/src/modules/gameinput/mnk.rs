//! Mouse and keyboard bindings (`bindings.ini`, live F10 Controls editor).
//!
//! Ported from another GPL-3.0 project (//! GPL-3.0-or-later) and extended with live in-game rebinding and persistence
//! for `jaxe`'s F10 menu.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::{
    Foundation::{HWND, POINT, RECT},
    UI::{Input::KeyboardAndMouse::GetAsyncKeyState, WindowsAndMessaging as wm},
};

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

pub(crate) const DEFAULT_NATIVE_SENS: f32 = 0.0015;
pub(crate) const MIN_NATIVE_SENS: f32 = 0.0002;
pub(crate) const MAX_NATIVE_SENS: f32 = 0.015;

/// Metadata for each bindable control shown in `F10 -> Controls`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlMeta {
    pub(crate) key: &'static str,
    pub(crate) label: &'static str,
    pub(crate) about: &'static str,
    pub(crate) default_text: &'static str,
}

/// Ordered list of all controls editable in the `F10 -> Controls` menu.
pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta {
        key: "MoveUp",
        label: "Move forward / Gas",
        about: "Move forward on foot, or accelerate in a vehicle.",
        default_text: "W",
    },
    ControlMeta {
        key: "MoveDown",
        label: "Move backward / Brake",
        about: "Move backward on foot, or brake/reverse in a vehicle.",
        default_text: "S",
    },
    ControlMeta {
        key: "MoveLeft",
        label: "Move left / Steer left",
        about: "Strafe left on foot, or steer left in a vehicle.",
        default_text: "A",
    },
    ControlMeta {
        key: "MoveRight",
        label: "Move right / Steer right",
        about: "Strafe right on foot, or steer right in a vehicle.",
        default_text: "D",
    },
    ControlMeta {
        key: "RT",
        label: "Shoot / Fire (RT)",
        about: "Right trigger: fire weapon on foot (in driver seat, fires vehicle weapon).",
        default_text: "Mouse1",
    },
    ControlMeta {
        key: "LT",
        label: "Aim / Fine aim (LT)",
        about: "Left trigger: aim weapon on foot (in driver seat, aims from vehicle).",
        default_text: "Mouse2",
    },
    ControlMeta {
        key: "A",
        label: "Jump / Confirm (A)",
        about: "Xbox A: jump/climb on foot, confirm in menus.",
        default_text: "Space, Enter",
    },
    ControlMeta {
        key: "B",
        label: "Reload / Back (B)",
        about: "Xbox B: reload weapon, melee/cancel, back in menus.",
        default_text: "R, Backspace",
    },
    ControlMeta {
        key: "X",
        label: "Melee / Action (X)",
        about: "Xbox X: jump/climb/melee on foot, switch vehicle weapon (X), or hold for Auto Drive in cinematic mode.",
        default_text: "X",
    },
    ControlMeta {
        key: "Handbrake",
        label: "Handbrake (Drive)",
        about: "Vehicle handbrake: sends Xbox A while driving (yields back to X in cinematic mode for Auto Drive).",
        default_text: "Space",
    },
    ControlMeta {
        key: "Y",
        label: "Enter / Hijack (Y)",
        about: "Xbox Y: enter, hijack, or exit vehicles.",
        default_text: "F",
    },
    ControlMeta {
        key: "LB",
        label: "Weapon wheel (LB)",
        about: "Left bumper: hold to open the weapon/item wheel.",
        default_text: "Tab",
    },
    ControlMeta {
        key: "RB",
        label: "Cover / Car fire (RB)",
        about: "Right bumper: take cover on foot, fire weapon from vehicle.",
        default_text: "Q",
    },
    ControlMeta {
        key: "LS",
        label: "Sprint / Horn (LS)",
        about: "Left stick click: sprint on foot, horn in vehicles.",
        default_text: "Shift, Ctrl",
    },
    ControlMeta {
        key: "RS",
        label: "Look behind (RS)",
        about: "Right stick click: look behind you.",
        default_text: "Mouse3, C",
    },
    ControlMeta {
        key: "Focus",
        label: "Focus / Special (LS+RS)",
        about: "Presses LS + RS together in one button (Focus / Special ability).",
        default_text: "CapsLock, Mouse4",
    },
    ControlMeta {
        key: "Menu",
        label: "Pause menu (Menu)",
        about: "Xbox Menu button: opens the pause menu and map.",
        default_text: "Esc",
    },
    ControlMeta {
        key: "View",
        label: "Change camera (View)",
        about: "Xbox View button: cycle camera distance / first-person view.",
        default_text: "V",
    },
    ControlMeta {
        key: "DpadUp",
        label: "D-pad Up (Phone)",
        about: "D-pad Up: open phone / menu up.",
        default_text: "Up",
    },
    ControlMeta {
        key: "DpadDown",
        label: "D-pad Down",
        about: "D-pad Down: character/HUD actions / menu down.",
        default_text: "Down",
    },
    ControlMeta {
        key: "DpadLeft",
        label: "D-pad Left",
        about: "D-pad Left: context actions / menu left.",
        default_text: "Left",
    },
    ControlMeta {
        key: "DpadRight",
        label: "Interact / D-pad Right",
        about: "D-pad Right: interact / context actions / menu right.",
        default_text: "E, Right",
    },
    ControlMeta {
        key: "RightStickMouse",
        label: "Mouse -> Right stick",
        about: "Hold to steer the analog Right Stick with your mouse (carjacking, lockpicking, fishing).",
        default_text: "Alt",
    },
    ControlMeta {
        key: "LookUp",
        label: "Right stick Up",
        about: "Push/hold the Right Stick up from keyboard (carjacking, fishing, minigames).",
        default_text: "I",
    },
    ControlMeta {
        key: "LookDown",
        label: "Right stick Down",
        about: "Push/hold the Right Stick down from keyboard (carjacking, fishing, minigames).",
        default_text: "K",
    },
    ControlMeta {
        key: "LookLeft",
        label: "Right stick Left",
        about: "Push/hold the Right Stick left from keyboard (carjacking, fishing, minigames).",
        default_text: "J",
    },
    ControlMeta {
        key: "LookRight",
        label: "Right stick Right",
        about: "Push/hold the Right Stick right from keyboard (carjacking, fishing, minigames).",
        default_text: "L",
    },
];

/// Default PC-style `bindings.ini` contents.
pub(crate) const DEFAULT_BINDINGS: &str = "\
# Mouse & Keyboard settings and key bindings for jaxe.
# You can edit every setting and keybind live in-game via F10 -> Controls,
# or edit this file directly. Multiple keys per action are comma-separated.
# Key names: A-Z, 0-9, Mouse1..Mouse5, WheelUp, WheelDown, Shift, Ctrl, Alt,
# Space, Tab, Enter, Esc, Backspace, Up, Down, Left, Right, F1..F12, or 0xXX.
Enabled = on
MouseSensitivity = 0.0015
InvertY = off
VehicleAutoCenter = auto
MenuMouse = on
Prompts = auto
Sensitivity = 0.135
MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
RT = Mouse1
LT = Mouse2
A = Space, Enter
B = R, Backspace
X = X
Handbrake = Space
Y = F
LB = Tab
RB = Q
LS = Shift, Ctrl
RS = Mouse3, C
Focus = CapsLock, Mouse4
Menu = Esc
View = V
DpadUp = Up
DpadDown = Down
DpadLeft = Left
DpadRight = E, Right
RightStickMouse = Alt
LookUp = I
LookDown = K
LookLeft = J
LookRight = L
";

/// US-QWERTY scan codes of the letters used for layout-independent controls
/// (so WASD/Q/E/F/R/V/etc. stay on the same physical keys on AZERTY/QWERTZ).
pub(super) const LETTER_POSITIONS: &[(u32, u8)] = &[
    (0x10, b'Q'),
    (0x11, b'W'),
    (0x12, b'E'),
    (0x13, b'R'),
    (0x14, b'T'),
    (0x15, b'Y'),
    (0x16, b'U'),
    (0x17, b'I'),
    (0x18, b'O'),
    (0x19, b'P'),
    (0x1E, b'A'),
    (0x1F, b'S'),
    (0x20, b'D'),
    (0x21, b'F'),
    (0x22, b'G'),
    (0x23, b'H'),
    (0x24, b'J'),
    (0x25, b'K'),
    (0x26, b'L'),
    (0x2C, b'Z'),
    (0x2D, b'X'),
    (0x2E, b'C'),
    (0x2F, b'V'),
    (0x30, b'B'),
    (0x31, b'N'),
    (0x32, b'M'),
];

pub(super) fn letter_in_layout(vk: u8, map_scan_to_vk: impl FnOnce(u32) -> u32) -> u8 {
    let Some(&(scan, _)) = LETTER_POSITIONS.iter().find(|&&(_, letter)| letter == vk) else {
        return vk;
    };
    let mapped = map_scan_to_vk(scan);
    if (1..=254).contains(&mapped) {
        mapped as u8
    } else {
        vk
    }
}

/// Whether `vk` names a mouse button (`Mouse1`..`Mouse5` are Windows VK 1, 2, 4, 5, 6).
pub(super) fn is_mouse_button(vk: u8) -> bool {
    matches!(vk, 1..=6)
}

/// Normalizes left/right modifier keys captured during rebinding to generic
/// `Shift`/`Ctrl`/`Alt` so either side works cleanly.
pub(crate) fn normalize_rebind_vk(vk: u8) -> u8 {
    match vk {
        0xA0 | 0xA1 => 0x10, // Shift
        0xA2 | 0xA3 => 0x11, // Ctrl
        0xA4 | 0xA5 => 0x12, // Alt
        _ => vk,
    }
}

/// Formats a virtual key or pseudo-key into its `bindings.ini` name.
pub(crate) fn vk_name(vk: u8) -> String {
    match vk {
        1 => "Mouse1".to_owned(),
        2 => "Mouse2".to_owned(),
        4 => "Mouse3".to_owned(),
        5 => "Mouse4".to_owned(),
        6 => "Mouse5".to_owned(),
        WHEEL_UP => "WheelUp".to_owned(),
        WHEEL_DOWN => "WheelDown".to_owned(),
        8 => "Backspace".to_owned(),
        9 => "Tab".to_owned(),
        13 => "Enter".to_owned(),
        16 | 0xA0 | 0xA1 => "Shift".to_owned(),
        17 | 0xA2 | 0xA3 => "Ctrl".to_owned(),
        18 | 0xA4 | 0xA5 => "Alt".to_owned(),
        20 => "CapsLock".to_owned(),
        27 => "Esc".to_owned(),
        32 => "Space".to_owned(),
        33 => "PageUp".to_owned(),
        34 => "PageDown".to_owned(),
        35 => "End".to_owned(),
        36 => "Home".to_owned(),
        37 => "Left".to_owned(),
        38 => "Up".to_owned(),
        39 => "Right".to_owned(),
        40 => "Down".to_owned(),
        45 => "Insert".to_owned(),
        46 => "Delete".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
        other => format!("0x{other:02X}"),
    }
}

/// Mouse buttons the window's message loop has seen down, one bit per VK.
static LATCHED: AtomicU32 = AtomicU32::new(0);
/// Set while `F10 -> Controls` is listening for the next key/mouse/wheel press.
static CAPTURING_REBIND: AtomicBool = AtomicBool::new(false);
/// Pending mouse button or scroll wheel VK captured for `F10 -> Controls` rebinding.
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);

/// Lock-free hot-path caches synced on boot and inside `mnk::update` so
/// per-frame camera/UI hooks and high-polling mouse messages never touch
/// `store()`'s `Mutex` or the Windows environment lock.
static FAST_INIT: AtomicBool = AtomicBool::new(false);
static FAST_ENABLED: AtomicBool = AtomicBool::new(true);
static FAST_SENS_BITS: AtomicU32 = AtomicU32::new(DEFAULT_NATIVE_SENS.to_bits());
static FAST_INVERT_Y: AtomicBool = AtomicBool::new(false);
static FAST_MENU_MOUSE: AtomicBool = AtomicBool::new(true);

pub(crate) fn set_capturing_rebind(capturing: bool) {
    CAPTURING_REBIND.store(capturing, Ordering::Relaxed);
    if !capturing {
        REBIND_MOUSE_VK.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn capturing_rebind() -> bool {
    CAPTURING_REBIND.load(Ordering::Relaxed)
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Ordering::Relaxed) {
        0 => None,
        vk => Some(vk),
    }
}

fn latched(vk: u8) -> bool {
    LATCHED.load(Ordering::Relaxed) & (1 << vk) != 0
}

pub(crate) fn forget_buttons() {
    LATCHED.store(0, Ordering::Relaxed);
}

pub(crate) fn note_button(message: u32, wparam: usize) -> bool {
    let (vk, held) = match message {
        wm::WM_LBUTTONDOWN => (1u8, true),
        wm::WM_LBUTTONUP => (1u8, false),
        wm::WM_RBUTTONDOWN => (2, true),
        wm::WM_RBUTTONUP => (2, false),
        wm::WM_MBUTTONDOWN => (4, true),
        wm::WM_MBUTTONUP => (4, false),
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP => {
            let which = ((wparam >> 16) & 0xffff) as u16;
            (if which == 2 { 6 } else { 5 }, message == wm::WM_XBUTTONDOWN)
        }
        _ => return false,
    };
    if held {
        LATCHED.fetch_or(1 << vk, Ordering::Relaxed);
        if CAPTURING_REBIND.load(Ordering::Relaxed) {
            REBIND_MOUSE_VK.store(vk, Ordering::Relaxed);
        }
    } else {
        LATCHED.fetch_and(!(1 << vk), Ordering::Relaxed);
    }
    true
}

const BUTTONS: &[(&str, u32)] = &[
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("LB", LEFT_SHOULDER),
    ("RB", RIGHT_SHOULDER),
    ("LS", LEFT_STICK),
    ("RS", RIGHT_STICK),
    ("Menu", MENU),
    ("View", VIEW),
    ("DpadUp", UP),
    ("DpadDown", DOWN),
    ("DpadLeft", LEFT),
    ("DpadRight", RIGHT),
];

/// Triggers, left stick, right stick (`AXES` index order).
const AXES: [&str; 10] = [
    "LT",
    "RT",
    "MoveLeft",
    "MoveRight",
    "MoveDown",
    "MoveUp",
    "LookLeft",
    "LookRight",
    "LookDown",
    "LookUp",
];

pub(super) const WHEEL_UP: u8 = 0x0E;
pub(super) const WHEEL_DOWN: u8 = 0x0F;
const WHEEL_DELTA: i32 = 120;
const WHEEL_PULSE_MS: u64 = 70;
const WHEEL_GAP_MS: u64 = 40;
const WHEEL_QUEUE_MAX: usize = 16;

#[derive(Default)]
struct Wheel {
    rest: i32,
    queue: std::collections::VecDeque<u8>,
    now: Option<(u8, u64)>,
    free_at: u64,
}

impl Wheel {
    fn scroll(&mut self, delta: i32) {
        if delta != 0 && self.rest != 0 && (delta < 0) != (self.rest < 0) {
            self.rest = 0;
        }
        self.rest = self.rest.saturating_add(delta);
        let key = if self.rest > 0 { WHEEL_UP } else { WHEEL_DOWN };
        let n = (self.rest / WHEEL_DELTA).unsigned_abs() as usize;
        self.rest %= WHEEL_DELTA;
        for _ in 0..n {
            if self.queue.len() < WHEEL_QUEUE_MAX {
                self.queue.push_back(key);
            }
        }
    }

    fn poll(&mut self, ms: u64) -> Option<u8> {
        if let Some((key, until)) = self.now {
            if ms < until {
                return Some(key);
            }
            self.now = None;
            self.free_at = until + WHEEL_GAP_MS;
        }
        if ms >= self.free_at
            && let Some(key) = self.queue.pop_front()
        {
            self.now = Some((key, ms + WHEEL_PULSE_MS));
            return Some(key);
        }
        None
    }
}

fn wheel() -> std::sync::MutexGuard<'static, Wheel> {
    static WHEEL: OnceLock<Mutex<Wheel>> = OnceLock::new();
    WHEEL
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn wheel_scroll(hwnd: HWND, delta: i32) {
    if CAPTURING_REBIND.load(Ordering::Relaxed) && delta != 0 {
        REBIND_MOUSE_VK.store(
            if delta > 0 { WHEEL_UP } else { WHEEL_DOWN },
            Ordering::Relaxed,
        );
        return;
    }
    // SAFETY: plain foreground window query.
    if enabled()
        && !crate::settings::menu_open()
        && unsafe { wm::GetForegroundWindow() } == hwnd
    {
        wheel().scroll(delta);
    }
}

pub(super) fn poll_wheel_key() -> Option<u8> {
    static START: OnceLock<Instant> = OnceLock::new();
    let now = Instant::now();
    let ms = now.duration_since(*START.get_or_init(|| now)).as_millis() as u64;
    wheel().poll(ms)
}

pub(super) fn clear_wheel() {
    *wheel() = Wheel::default();
}

pub(super) fn mouse_or_wheel_held(
    vk: u8,
    wheel_key: Option<u8>,
    swallow_lmb: bool,
    swallow_rmb: bool,
    swallow_mmb: bool,
) -> bool {
    match vk {
        WHEEL_UP | WHEEL_DOWN => wheel_key == Some(vk),
        1 => !swallow_lmb && ((unsafe { GetAsyncKeyState(1) }) < 0 || latched(1)),
        2 => !swallow_rmb && ((unsafe { GetAsyncKeyState(2) }) < 0 || latched(2)),
        4 => !swallow_mmb && ((unsafe { GetAsyncKeyState(4) }) < 0 || latched(4)),
        5 | 6 => (unsafe { GetAsyncKeyState(i32::from(vk)) }) < 0 || latched(vk),
        _ => false,
    }
}

/// Vehicle camera auto-center behavior while driving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AutoCenterMode {
    /// Hold camera steady for 1.5s after mouse movement, then auto-center
    /// smoothly (PC behavior).
    #[default]
    Auto,
    /// Always auto-center immediately (stock console behavior).
    On,
    /// Never auto-center (pure manual mouse camera).
    Off,
}

impl AutoCenterMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub(crate) fn display_label(self) -> &'static str {
        match self {
            Self::Auto => "auto (1.5s)",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    pub(crate) fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::On,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }

    pub(crate) fn to_index(self) -> usize {
        match self {
            Self::Auto => 0,
            Self::On => 1,
            Self::Off => 2,
        }
    }

    pub(crate) fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "1" | "on" | "true" | "yes" => Some(Self::On),
            "0" | "off" | "false" | "no" => Some(Self::Off),
            _ => None,
        }
    }
}

/// Which HUD/menu button icons to display (applied at startup).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PromptMode {
    /// Keyboard & mouse keycaps when Mouse & keyboard is on; Xbox icons when off.
    #[default]
    Auto,
    /// Always show keyboard & mouse keycaps.
    Keyboard,
    /// Always keep the title's stock Xbox button icons.
    Xbox,
}

impl PromptMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Keyboard => "keyboard",
            Self::Xbox => "xbox",
        }
    }

    pub(crate) fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Keyboard,
            2 => Self::Xbox,
            _ => Self::Auto,
        }
    }

    pub(crate) fn to_index(self) -> usize {
        match self {
            Self::Auto => 0,
            Self::Keyboard => 1,
            Self::Xbox => 2,
        }
    }

    fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "keyboard" | "keys" | "mnk" | "pc" => Some(Self::Keyboard),
            "xbox" | "gamepad" | "controller" | "off" => Some(Self::Xbox),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Bindings {
    pub(crate) enabled: bool,
    pub(crate) mouse_sensitivity: f32,
    pub(crate) invert_y: bool,
    pub(crate) vehicle_auto_center: AutoCenterMode,
    pub(crate) menu_mouse: bool,
    pub(crate) prompts: PromptMode,
    pub(crate) sensitivity: f32,
    pub(crate) buttons: Vec<(u8, u32)>,
    pub(crate) axes: [Vec<u8>; 10],
    /// Keys bound to vehicle handbrake (sends Xbox A while in the driver seat).
    pub(crate) handbrake: Vec<u8>,
    /// Keys bound to Focus / Special ability (sends Xbox LS + RS simultaneously).
    pub(crate) focus: Vec<u8>,
    /// Modifier key(s) held to steer the analog Right Stick with the mouse.
    pub(crate) right_stick_mouse: Vec<u8>,
}

impl Default for Bindings {
    fn default() -> Self {
        parse(DEFAULT_BINDINGS).expect("built-in default bindings are valid")
    }
}

impl Bindings {
    /// Returns the keys bound to a named control (e.g. `"A"`, `"Handbrake"`, `"MoveUp"`).
    pub(crate) fn keys_for(&self, name: &str) -> Vec<u8> {
        if name.eq_ignore_ascii_case("Handbrake") {
            return self.handbrake.clone();
        }
        if name.eq_ignore_ascii_case("Focus") {
            return self.focus.clone();
        }
        if name.eq_ignore_ascii_case("RightStickMouse") {
            return self.right_stick_mouse.clone();
        }
        if let Some((_, bit)) = BUTTONS.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
            return self
                .buttons
                .iter()
                .filter(|&&(_, b)| b == *bit)
                .map(|&(vk, _)| vk)
                .collect();
        }
        if let Some(i) = AXES.iter().position(|n| n.eq_ignore_ascii_case(name)) {
            return self.axes[i].clone();
        }
        Vec::new()
    }

    /// Replaces the keys bound to a named control.
    pub(crate) fn set_keys_for(&mut self, name: &str, keys: Vec<u8>) -> bool {
        if name.eq_ignore_ascii_case("Handbrake") {
            self.handbrake = keys;
            return true;
        }
        if name.eq_ignore_ascii_case("Focus") {
            self.focus = keys;
            return true;
        }
        if name.eq_ignore_ascii_case("RightStickMouse") {
            self.right_stick_mouse = keys;
            return true;
        }
        if let Some((_, bit)) = BUTTONS.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
            self.buttons.retain(|&(_, b)| b != *bit);
            for vk in keys {
                self.buttons.push((vk, *bit));
            }
            return true;
        }
        if let Some(i) = AXES.iter().position(|n| n.eq_ignore_ascii_case(name)) {
            self.axes[i] = keys;
            return true;
        }
        false
    }

    /// Serializes the full `bindings.ini` text cleanly with helpful comments.
    pub(crate) fn to_ini(&self) -> String {
        let mut out = String::from(
            "# Mouse & Keyboard settings and key bindings for jaxe.\n\
             # Editable live in-game via F10 -> Controls, or by editing this file.\n\
             # Multiple keys per action are comma-separated (e.g. A = Shift, Enter).\n\
             # Names: A-Z, 0-9, Mouse1..Mouse5, WheelUp, WheelDown, Shift, Ctrl, Alt,\n\
             # Space, Tab, Enter, Esc, Backspace, Up, Down, Left, Right, F1..F12, or 0xXX.\n",
        );
        let on_off = |b: bool| if b { "on" } else { "off" };
        out.push_str(&format!("Enabled = {}\n", on_off(self.enabled)));
        out.push_str(&format!("MouseSensitivity = {:.5}\n", self.mouse_sensitivity));
        out.push_str(&format!("InvertY = {}\n", on_off(self.invert_y)));
        out.push_str(&format!(
            "VehicleAutoCenter = {}\n",
            self.vehicle_auto_center.as_str()
        ));
        out.push_str(&format!("MenuMouse = {}\n", on_off(self.menu_mouse)));
        out.push_str(&format!("Prompts = {}\n", self.prompts.as_str()));
        out.push_str(&format!("Sensitivity = {:.3}\n", self.sensitivity));
        for c in CONTROLS {
            let keys = self.keys_for(c.key);
            if keys.is_empty() {
                out.push_str(&format!("{} = none\n", c.key));
            } else {
                let text: Vec<String> = keys.into_iter().map(vk_name).collect();
                out.push_str(&format!("{} = {}\n", c.key, text.join(", ")));
            }
        }
        out
    }
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn key(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0]);
    }
    if let Some(hex) = name.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16)
            .ok()
            .filter(|v| *v > 0 && *v < 255);
    }
    if let Some(fnum) = name.strip_prefix('F')
        && let Ok(n) = fnum.parse::<u8>()
        && (1..=12).contains(&n)
    {
        return Some(0x70 + n - 1);
    }
    Some(match name.as_str() {
        "MOUSE1" => 1,
        "MOUSE2" => 2,
        "MOUSE3" => 4,
        "MOUSE4" => 5,
        "MOUSE5" => 6,
        "WHEELUP" => WHEEL_UP,
        "WHEELDOWN" => WHEEL_DOWN,
        "BACKSPACE" => 8,
        "TAB" => 9,
        "ENTER" => 13,
        "SHIFT" => 16,
        "CTRL" => 17,
        "ALT" => 18,
        "CAPSLOCK" | "CAPS" => 20,
        "ESC" => 27,
        "SPACE" => 32,
        "PAGEUP" => 33,
        "PAGEDOWN" => 34,
        "END" => 35,
        "HOME" => 36,
        "LEFT" => 37,
        "UP" => 38,
        "RIGHT" => 39,
        "DOWN" => 40,
        "INSERT" => 45,
        "DELETE" => 46,
        _ => return None,
    })
}

pub(crate) fn parse(file: &str) -> Result<Bindings, String> {
    let mut b = Bindings {
        enabled: true,
        mouse_sensitivity: DEFAULT_NATIVE_SENS,
        invert_y: false,
        vehicle_auto_center: AutoCenterMode::Auto,
        menu_mouse: true,
        prompts: PromptMode::Auto,
        sensitivity: 0.135,
        buttons: Vec::new(),
        axes: Default::default(),
        handbrake: Vec::new(),
        focus: Vec::new(),
        right_stick_mouse: Vec::new(),
    };
    let mut seen_handbrake = false;
    let mut seen_focus = false;
    let mut seen_right_stick_mouse = false;
    let mut seen_look = [false; 4]; // LookLeft, LookRight, LookDown, LookUp
    for (i, line) in file.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let err = || format!("Invalid binding on line {}: {}", i + 1, line);
        let (out, input) = line.split_once('=').ok_or_else(err)?;
        let out = out.trim();
        let val = input.trim();
        if out.eq_ignore_ascii_case("Enabled") {
            b.enabled = parse_bool(val).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("MouseSensitivity") {
            b.mouse_sensitivity = val
                .parse::<f32>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or_else(err)?
                .clamp(MIN_NATIVE_SENS, MAX_NATIVE_SENS);
            continue;
        }
        if out.eq_ignore_ascii_case("InvertY") {
            b.invert_y = parse_bool(val).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("VehicleAutoCenter") {
            b.vehicle_auto_center = AutoCenterMode::parse(val).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("MenuMouse") {
            b.menu_mouse = parse_bool(val).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("Prompts") {
            b.prompts = PromptMode::parse(val).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("Sensitivity") {
            b.sensitivity = val
                .parse::<f32>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or_else(err)?;
            continue;
        }
        let keys = if val.is_empty() || val.eq_ignore_ascii_case("none") {
            Vec::new()
        } else {
            val.split(',')
                .map(|k| key(k).ok_or_else(err))
                .collect::<Result<Vec<_>, _>>()?
        };
        if out.eq_ignore_ascii_case("Handbrake") {
            seen_handbrake = true;
            b.handbrake.extend(keys);
            continue;
        }
        if out.eq_ignore_ascii_case("Focus") {
            seen_focus = true;
            b.focus.extend(keys);
            continue;
        }
        if out.eq_ignore_ascii_case("RightStickMouse") {
            seen_right_stick_mouse = true;
            b.right_stick_mouse.extend(keys);
            continue;
        }
        if let Some((_, bit)) = BUTTONS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(out))
        {
            b.buttons.extend(keys.into_iter().map(|k| (k, *bit)));
        } else {
            let index = AXES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(out))
                .ok_or_else(err)?;
            if (6..=9).contains(&index) {
                seen_look[index - 6] = true;
            }
            b.axes[index].extend(keys);
        }
    }
    // Existing bindings.ini files created before Handbrake / Focus / RightStickMouse / Look*
    // get sensible defaults automatically unless explicitly set to `none`.
    if !seen_handbrake {
        b.handbrake.push(32); // Space
    }
    if !seen_focus {
        b.focus.push(20); // CapsLock
        b.focus.push(5); // Mouse4
    }
    if !seen_right_stick_mouse {
        b.right_stick_mouse.push(18); // Alt
    }
    const DEFAULT_LOOK: [u8; 4] = [b'J', b'L', b'K', b'I'];
    for (i, &default_vk) in DEFAULT_LOOK.iter().enumerate() {
        if !seen_look[i] {
            b.axes[6 + i].push(default_vk);
        }
    }
    Ok(b)
}

/// Resolves the `bindings.ini` file path for reading and writing:
/// `JAXE_MNK_BINDINGS` > `<exe_dir>\bindings.ini` (if present) > `%LOCALAPPDATA%\jaxe\bindings.ini`.
pub(crate) fn bindings_path() -> PathBuf {
    if let Some(p) = std::env::var_os("JAXE_MNK_BINDINGS").filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("bindings.ini");
        if beside.is_file() {
            return beside;
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(local).join("jaxe").join("bindings.ini");
    }
    PathBuf::from("bindings.ini")
}

struct LiveStore {
    path: PathBuf,
    bindings: Arc<Bindings>,
}

fn sync_fast_cache(b: &Bindings) {
    FAST_ENABLED.store(b.enabled, Ordering::Relaxed);
    FAST_SENS_BITS.store(b.mouse_sensitivity.to_bits(), Ordering::Relaxed);
    FAST_INVERT_Y.store(b.invert_y, Ordering::Relaxed);
    FAST_MENU_MOUSE.store(b.menu_mouse, Ordering::Relaxed);
    FAST_INIT.store(true, Ordering::Release);
}

#[inline]
fn ensure_fast_init() {
    if !FAST_INIT.load(Ordering::Acquire) {
        let _ = store();
    }
}

fn store() -> &'static Mutex<LiveStore> {
    static STORE: OnceLock<Mutex<LiveStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        let path = bindings_path();
        let mut bindings = if path.is_file() {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|s| parse(&s))
            {
                Ok(b) => {
                    println!("mnk            bindings loaded from {}", path.display());
                    b
                }
                Err(e) => {
                    eprintln!(
                        "mnk            failed to parse {}: {e}; using built-in defaults",
                        path.display()
                    );
                    Bindings::default()
                }
            }
        } else {
            let b = Bindings::default();
            if save_file(&path, &b.to_ini()).is_ok() {
                println!(
                    "mnk            wrote default bindings to {} (customize live via F10 -> Controls)",
                    path.display()
                );
            }
            b
        };
        // Explicit environment variables override the file on startup.
        if let Some(v) = std::env::var_os("JAXE_MNK") {
            if v == "0" {
                bindings.enabled = false;
            } else if v == "1" {
                bindings.enabled = true;
            }
        }
        if let Ok(v) = std::env::var("JAXE_MOUSE_SENS")
            && let Ok(s) = v.trim().parse::<f32>()
            && s.is_finite()
            && s > 0.0
        {
            bindings.mouse_sensitivity = s.clamp(MIN_NATIVE_SENS, MAX_NATIVE_SENS);
        }
        if let Some(v) = std::env::var_os("JAXE_MOUSE_INVERT_Y") {
            bindings.invert_y = v == "1";
        }
        if let Ok(v) = std::env::var("JAXE_VEHICLE_AUTO_CENTER")
            && let Some(mode) = AutoCenterMode::parse(&v)
        {
            bindings.vehicle_auto_center = mode;
        }
        if let Some(v) = std::env::var_os("JAXE_MENU_MOUSE") {
            bindings.menu_mouse = v != "0";
        }
        if let Ok(v) = std::env::var("JAXE_PROMPTS")
            && let Some(mode) = PromptMode::parse(&v)
        {
            bindings.prompts = mode;
        }
        sync_fast_cache(&bindings);
        Mutex::new(LiveStore {
            path,
            bindings: Arc::new(bindings),
        })
    })
}

fn save_file(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Returns a cheap snapshot of the active bindings & MnK settings.
pub(crate) fn current() -> Arc<Bindings> {
    store()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bindings
        .clone()
}

/// Mutates the live bindings in place, persists to `bindings.ini`, and returns
/// the file path saved to (or an error message if disk write failed; live
/// changes still take effect).
pub(crate) fn update(f: impl FnOnce(&mut Bindings)) -> Result<PathBuf, String> {
    let mut guard = store().lock().unwrap_or_else(|e| e.into_inner());
    let mut next = (*guard.bindings).clone();
    f(&mut next);
    sync_fast_cache(&next);
    let text = next.to_ini();
    guard.bindings = Arc::new(next);
    let path = guard.path.clone();
    drop(guard);
    save_file(&path, &text)
        .map(|()| path)
        .map_err(|e| format!("{e}"))
}

/// Rebinds a single control to `vk` (replacing its binding), saves immediately,
/// and returns the formatted key name.
pub(crate) fn rebind_control(control_key: &str, raw_vk: u8) -> Result<(String, PathBuf), String> {
    let vk = normalize_rebind_vk(raw_vk);
    let name = vk_name(vk);
    let path = update(|b| {
        b.set_keys_for(control_key, vec![vk]);
    })?;
    Ok((name, path))
}

/// Resets every MnK setting and keybind back to the built-in PC defaults
/// (for the title's default `Standard` controller layout).
pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    update(|b| *b = Bindings::default())
}

/// Resets to the PC layout tuned for the title's `Standard FPS` controller
/// preset (where `LS` sprints and `A` crouches: `LS = Shift`, `A = Ctrl, Enter`).
pub(crate) fn reset_standard_fps() -> Result<PathBuf, String> {
    update(|b| {
        let mut next = Bindings::default();
        next.set_keys_for("LS", vec![16]); // Shift
        next.set_keys_for("A", vec![17, 13]); // Ctrl, Enter
        *b = next;
    })
}

/// Formats the current binding for `control_key` for display in `F10 -> Controls`.
pub(crate) fn format_binding(control_key: &str) -> String {
    let b = current();
    let keys = b.keys_for(control_key);
    if keys.is_empty() {
        "(unbound)".to_owned()
    } else {
        keys.into_iter().map(vk_name).collect::<Vec<_>>().join(", ")
    }
}

/// Whether Mouse & Keyboard mode is currently enabled (lock-free hot read).
#[inline]
pub(crate) fn enabled() -> bool {
    ensure_fast_init();
    FAST_ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn mouse_sensitivity_fast() -> f32 {
    ensure_fast_init();
    f32::from_bits(FAST_SENS_BITS.load(Ordering::Relaxed))
}

#[inline]
pub(crate) fn invert_y_fast() -> bool {
    ensure_fast_init();
    FAST_INVERT_Y.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn menu_mouse_fast() -> bool {
    ensure_fast_init();
    FAST_MENU_MOUSE.load(Ordering::Relaxed)
}

/// Whether Mouse & Keyboard hooks should be installed at boot (cached once;
/// true unless explicitly disabled with `JAXE_MNK=0` or `JAXE_NATIVE_MOUSE=0`).
#[inline]
pub(crate) fn hooks_wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| {
        std::env::var_os("JAXE_MNK").is_none_or(|v| v != "0")
            && std::env::var_os("JAXE_NATIVE_MOUSE").is_none_or(|v| v != "0")
    })
}

/// Whether in-game Xbox button prompts should be redrawn as keyboard & mouse
/// keycaps at startup (`Prompts = auto|keyboard|xbox` / `JAXE_PROMPTS`).
pub fn want_key_prompts() -> bool {
    let b = current();
    match b.prompts {
        PromptMode::Auto => b.enabled,
        PromptMode::Keyboard => true,
        PromptMode::Xbox => false,
    }
}

/// Maps the active `bindings.ini` keys onto `jaxe_game::prompts::PadControl`
/// so redrawn HUD/menu keycaps show the player's actual bindings.
pub fn prompt_keys() -> Vec<(jaxe_game::prompts::PadControl, Vec<u8>)> {
    use jaxe_game::prompts::PadControl as C;
    let b = current();
    let pairs: [(&str, C); 24] = [
        ("Menu", C::Menu),
        ("View", C::View),
        ("A", C::A),
        ("B", C::B),
        ("X", C::X),
        ("Y", C::Y),
        ("DpadUp", C::Up),
        ("DpadDown", C::Down),
        ("DpadLeft", C::Left),
        ("DpadRight", C::Right),
        ("LB", C::LeftShoulder),
        ("RB", C::RightShoulder),
        ("LS", C::LeftStick),
        ("RS", C::RightStick),
        ("LT", C::LeftTrigger),
        ("RT", C::RightTrigger),
        ("MoveUp", C::LeftStickUp),
        ("MoveDown", C::LeftStickDown),
        ("MoveLeft", C::LeftStickLeft),
        ("MoveRight", C::LeftStickRight),
        ("LookUp", C::RightStickUp),
        ("LookDown", C::RightStickDown),
        ("LookLeft", C::RightStickLeft),
        ("LookRight", C::RightStickRight),
    ];
    pairs
        .into_iter()
        .map(|(name, ctrl)| {
            let mut keys = b.keys_for(name);
            // A button's key cap names a key of the keyboard first: the mouse's buttons act otherwise on the map and
            // in menus (the middle button is X there, not the right stick's click). The triggers keep the mouse.
            if !matches!(ctrl, C::LeftTrigger | C::RightTrigger) {
                keys.sort_by_key(|&vk| is_mouse_button(vk));
            }
            (ctrl, keys)
        })
        .collect()
}

/// [`prompt_keys`] as they act in a land or water vehicle's driver seat (`fallback_with_bindings` and
/// `overlay_mouse_mapping` with `VehicleSeat::Driver`, not in cinematic mode): Shift and Ctrl press none of their
/// buttons and are the left stick's up and down; the handbrake keys are A (not X); the move up and down keys are the
/// triggers; the mouse's trigger buttons are the bumpers. Aircraft pilots keep the on-foot keys.
pub fn prompt_keys_driving() -> Vec<(jaxe_game::prompts::PadControl, Vec<u8>)> {
    use jaxe_game::prompts::PadControl as C;
    let b = current();
    let modifier = |vk: &u8| matches!(*vk, 0x10 | 0x11 | 0xA0..=0xA3);
    let keyboard = |vk: &u8| !is_mouse_button(*vk);
    let without = |keys: Vec<u8>, drop: &dyn Fn(&u8) -> bool| keys.into_iter().filter(|vk| !drop(vk)).collect::<Vec<u8>>();
    let handbrake = b.handbrake.clone();
    let mut a = handbrake.clone();
    a.extend(without(b.keys_for("A"), &modifier));
    let x = without(b.keys_for("X"), &|vk| modifier(vk) || handbrake.contains(vk));
    let mut lt = without(b.keys_for("LT"), &|vk| !keyboard(vk));
    lt.splice(0..0, b.keys_for("MoveDown"));
    let mut rt = without(b.keys_for("RT"), &|vk| !keyboard(vk));
    rt.splice(0..0, b.keys_for("MoveUp"));
    let mut lb = without(b.keys_for("LB"), &modifier);
    lb.extend(b.keys_for("LT").into_iter().filter(|vk| !keyboard(vk)));
    let mut rb = without(b.keys_for("RB"), &modifier);
    rb.extend(b.keys_for("RT").into_iter().filter(|vk| !keyboard(vk)));
    prompt_keys()
        .into_iter()
        .map(|(control, keys)| {
            let keys = match control {
                C::A => a.clone(),
                C::X => x.clone(),
                C::LeftTrigger => lt.clone(),
                C::RightTrigger => rt.clone(),
                C::LeftShoulder => lb.clone(),
                C::RightShoulder => rb.clone(),
                C::LeftStickUp => vec![0x10],
                C::LeftStickDown => vec![0x11],
                _ => without(keys, &modifier),
            };
            (control, keys)
        })
        .collect()
}

/// The letter the player's keyboard layout prints at each US A..Z position
/// (so AZERTY prompts show ZQSD instead of WASD).
pub fn printed_letters() -> [u8; 26] {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, MAPVK_VSC_TO_VK, MapVirtualKeyExW,
    };
    // SAFETY: plain query of the calling thread's keyboard layout.
    let layout = unsafe { GetKeyboardLayout(0) };
    std::array::from_fn(|i| {
        letter_in_layout(b'A' + i as u8, |scan| unsafe {
            MapVirtualKeyExW(scan, MAPVK_VSC_TO_VK, layout)
        })
    })
}

#[derive(Default)]
struct Mouse {
    window: usize,
    velocity: [f32; 2],
    stick: [f32; 2],
    last: Option<Instant>,
    last_motion: Option<Instant>,
    centered: bool,
}

fn mouse() -> std::sync::MutexGuard<'static, Mouse> {
    static STATE: OnceLock<Mutex<Mouse>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn recenter(hwnd: HWND, centered: bool) -> Option<[i32; 2]> {
    if crate::modules::lifecycle::mouse_dragging() {
        return None;
    }
    let mut rect = RECT::default();
    let mut cursor = POINT::default();
    // SAFETY: plain Win32 window and cursor queries on the foreground window.
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 0 || rect.bottom <= 0 {
            return None;
        }
        let mut top_left = POINT { x: 0, y: 0 };
        let mut bottom_right = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        if windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut top_left) == 0
            || windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut bottom_right) == 0
            || wm::GetCursorPos(&mut cursor) == 0
            || wm::GetForegroundWindow() != hwnd
        {
            return None;
        }
        if !centered
            && (cursor.x < top_left.x
                || cursor.x >= bottom_right.x
                || cursor.y < top_left.y
                || cursor.y >= bottom_right.y)
        {
            return None;
        }
        let center = POINT {
            x: top_left.x + (bottom_right.x - top_left.x) / 2,
            y: top_left.y + (bottom_right.y - top_left.y) / 2,
        };
        let delta = [cursor.x - center.x, cursor.y - center.y];
        if delta != [0, 0] && wm::SetCursorPos(center.x, center.y) == 0 {
            return None;
        }
        Some(delta)
    }
}

impl Mouse {
    fn update_look(&mut self, delta: [i32; 2], now: Instant, elapsed: Duration, sensitivity: f32) {
        if delta != [0, 0] {
            self.last_motion = Some(now);
        }
        if self
            .last_motion
            .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(40))
        {
            self.velocity = [0.0; 2];
            self.stick = [0.0; 2];
            return;
        }
        let seconds = elapsed.as_secs_f32();
        let weight = 1.0 - (-seconds / 0.020).exp();
        for (v, d) in self
            .velocity
            .iter_mut()
            .zip([delta[0] as f32, -(delta[1] as f32)])
        {
            let target = d * sensitivity * 0.008 / seconds;
            *v += weight * (target - *v);
        }
        let length = self.velocity[0].hypot(self.velocity[1]);
        if length <= 0.001 {
            self.stick = [0.0; 2];
        } else {
            let gain = (0.24 + 0.76 * length.min(1.0)) / length;
            self.stick = self.velocity.map(|v| v * gain);
        }
    }
}

/// Legacy right-stick mouse sampler used only when `JAXE_NATIVE_MOUSE=0`.
pub(super) fn sample() -> Option<PadState> {
    let b = current();
    if !b.enabled {
        return None;
    }
    let mut m = mouse();
    if crate::settings::menu_open() || crate::modules::lifecycle::mouse_dragging() {
        *m = Mouse::default();
        *wheel() = Wheel::default();
        return Some(PadState::default());
    }
    // SAFETY: plain foreground window queries.
    let hwnd = unsafe { wm::GetForegroundWindow() };
    let mut pid = 0;
    // SAFETY: valid pid out pointer.
    unsafe { wm::GetWindowThreadProcessId(hwnd, &mut pid) };
    if hwnd.is_null() || pid != std::process::id() {
        *m = Mouse::default();
        *wheel() = Wheel::default();
        return Some(PadState::default());
    }
    if m.window != hwnd as usize {
        *m = Mouse {
            window: hwnd as usize,
            ..Default::default()
        };
    }
    let now = Instant::now();
    let elapsed = m
        .last
        .map_or(Duration::from_millis(8), |last| now.duration_since(last));
    if elapsed >= Duration::from_millis(8) {
        let displacement = recenter(hwnd, m.centered);
        let delta = if m.centered {
            displacement.unwrap_or_default()
        } else {
            [0, 0]
        };
        m.centered = displacement.is_some();
        m.update_look(delta, now, elapsed, b.sensitivity);
        m.last = Some(now);
    }
    let wheel_key = poll_wheel_key();
    let layout = {
        // SAFETY: plain queries on the foreground window thread.
        let thread = unsafe { wm::GetWindowThreadProcessId(hwnd, std::ptr::null_mut()) };
        unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetKeyboardLayout(thread) }
    };
    let held = |vk: u8| match vk {
        WHEEL_UP | WHEEL_DOWN => wheel_key == Some(vk),
        _ => {
            let vk = letter_in_layout(vk, |scan| unsafe {
                use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
                    MAPVK_VSC_TO_VK, MapVirtualKeyExW,
                };
                MapVirtualKeyExW(scan, MAPVK_VSC_TO_VK, layout)
            });
            // SAFETY: plain virtual-key query.
            let down = (unsafe { GetAsyncKeyState(i32::from(vk)) }) < 0;
            if is_mouse_button(vk) {
                down || latched(vk)
            } else {
                down
            }
        }
    };
    let axes = b
        .axes
        .each_ref()
        .map(|keys| u8::from(keys.iter().copied().any(held)) as f32);
    let mut buttons = b
        .buttons
        .iter()
        .filter(|(vk, _)| held(*vk))
        .fold(0, |v, (_, bit)| v | bit);
    if b.focus.iter().copied().any(held) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }
    Some(PadState {
        buttons,
        left_trigger: axes[0],
        right_trigger: axes[1],
        left_x: axes[3] - axes[2],
        left_y: axes[5] - axes[4],
        right_x: look(axes[7] - axes[6], m.stick[0]),
        right_y: look(axes[9] - axes[8], m.stick[1]),
    })
}

fn look(keys: f32, mouse: f32) -> f32 {
    if keys != 0.0 { keys } else { mouse }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_profile_round_trips_cleanly() {
        let b = parse(DEFAULT_BINDINGS).unwrap();
        assert!(b.enabled);
        assert_eq!(b.axes[1], [1]);
        assert_eq!(b.axes[0], [2]);
        assert!(b.buttons.contains(&(b'F', Y)));
        let serialized = b.to_ini();
        let b2 = parse(&serialized).unwrap();
        assert_eq!(b2.keys_for("Y"), vec![b'F']);
        assert_eq!(b2.keys_for("RT"), vec![1]);
        assert_eq!(b2.keys_for("A"), vec![32, 13]);
        assert_eq!(b2.keys_for("LS"), vec![16, 17]);
        assert_eq!(b2.keys_for("X"), vec![b'X']);
        assert_eq!(b2.keys_for("RS"), vec![4, b'C']);
        assert_eq!(b2.keys_for("Focus"), vec![20, 5]);
        assert_eq!(b2.keys_for("DpadRight"), vec![b'E', 39]);
        assert_eq!(b2.keys_for("Handbrake"), vec![32]);
        assert_eq!(b2.keys_for("RightStickMouse"), vec![18]);
        assert_eq!(b2.keys_for("LookUp"), vec![b'I']);
        assert_eq!(b2.keys_for("LookDown"), vec![b'K']);
        assert_eq!(b2.keys_for("LookLeft"), vec![b'J']);
        assert_eq!(b2.keys_for("LookRight"), vec![b'L']);
        assert!((b2.mouse_sensitivity - DEFAULT_NATIVE_SENS).abs() < 1e-6);
        assert!(parse("RT=NotAKey").is_err());

        // Legacy bindings.ini without the new keys gets defaults automatically,
        // while explicit `= none` stays unbound.
        let legacy = parse("MoveUp = W\nA = Shift\n").unwrap();
        assert_eq!(legacy.keys_for("Handbrake"), vec![32]);
        assert_eq!(legacy.keys_for("Focus"), vec![20, 5]);
        assert_eq!(legacy.keys_for("RightStickMouse"), vec![18]);
        assert_eq!(legacy.keys_for("LookUp"), vec![b'I']);
        let cleared =
            parse("Handbrake = none\nFocus = none\nRightStickMouse = none\nLookUp = none\n")
                .unwrap();
        assert!(cleared.keys_for("Handbrake").is_empty());
        assert!(cleared.keys_for("Focus").is_empty());
        assert!(cleared.keys_for("RightStickMouse").is_empty());
        assert!(cleared.keys_for("LookUp").is_empty());
        assert_eq!(cleared.keys_for("LookDown"), vec![b'K']);
    }

    #[test]
    fn rebind_and_vk_name_round_trip() {
        let mut b = Bindings::default();
        assert!(b.set_keys_for("Y", vec![b'E']));
        assert!(b.set_keys_for("RT", vec![5])); // Mouse4
        assert!(b.set_keys_for("DpadUp", vec![WHEEL_UP]));
        let b2 = parse(&b.to_ini()).unwrap();
        assert_eq!(b2.keys_for("Y"), vec![b'E']);
        assert_eq!(b2.keys_for("RT"), vec![5]);
        assert_eq!(b2.keys_for("DpadUp"), vec![WHEEL_UP]);
        assert_eq!(vk_name(normalize_rebind_vk(0xA0)), "Shift");
        assert_eq!(vk_name(normalize_rebind_vk(0xA2)), "Ctrl");
    }

    #[test]
    fn continuous_motion_and_release() {
        let mut m = Mouse::default();
        let start = Instant::now();
        let dt = Duration::from_millis(8);
        m.update_look([1, 0], start, dt, 0.135);
        assert!(m.stick[0] > 0.24);
        for i in 1..12 {
            m.update_look([20, -20], start + dt * i, dt, 0.135);
        }
        assert!((m.stick[0] - m.stick[1]).abs() < 0.001);
        assert!((m.stick[0].hypot(m.stick[1]) - 1.0).abs() < 0.001);
        m.update_look([0, 0], start + dt * 12, dt, 0.135);
        assert!(m.stick[0] > 0.0);
        m.update_look([0, 0], start + dt * 17, dt, 0.135);
        assert_eq!(m.stick, [0.0; 2]);
    }

    #[test]
    fn wheel_notch_is_one_pulse_then_gap() {
        let mut w = Wheel::default();
        w.scroll(120);
        assert_eq!(w.poll(1000), Some(WHEEL_UP));
        assert_eq!(w.poll(1069), Some(WHEEL_UP));
        assert_eq!(w.poll(1070), None);
        w.scroll(-240);
        assert_eq!(w.poll(1080), None);
        assert_eq!(w.poll(1110), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1179), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1180), None);
        assert_eq!(w.poll(1219), None);
        assert_eq!(w.poll(1220), Some(WHEEL_DOWN));
        assert_eq!(w.poll(1290), None);
        assert_eq!(w.poll(2000), None);
    }
}
