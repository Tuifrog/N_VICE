//! Native 1:1 raw mouse aiming, radial wheel, pause/shop menu cursor, and
//! interactive map drag/zoom state machine.
//!
//! Ported from another GPL-3.0 project (//! GPL-3.0-or-later) and adapted for `jaxe`.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::mousehook::VehicleSeat;

use super::mnk;
use super::{
    A, B, DOWN, KeyState, LEFT_SHOULDER, LEFT_STICK, PADS, PadState, RIGHT_SHOULDER, RIGHT_STICK,
    UP, X, lock, now,
};

const DEFAULT_WHEEL_SENS: f32 = 0.008;
const MIN_WHEEL_SENS: f32 = 0.0005;
const MAX_WHEEL_SENS: f32 = 0.1;
/// If `look_pull` has not fired for this long during captured gameplay, the
/// camera is locked (e.g., carjacking / fishing / lockpicking minigame) and
/// mouse deltas automatically feed the virtual Right Stick.
const AUTO_RIGHT_STICK_IDLE_US: u64 = 80_000;
const DEFAULT_MAP_DRAG_SENS: f32 = 2.5;
const MIN_MAP_DRAG_SENS: f32 = 0.05;
const MAX_MAP_DRAG_SENS: f32 = 50.0;
const MAP_DRAG_THRESHOLD_SQ: i32 = 16; // 4 px drag deadzone
const WHEEL_DEADZONE: f32 = 0.28;
const WHEEL_MIN_DEFLECTION: f32 = 0.90;
const WHEEL_MIN_PHASE_US: u64 = 45_000;
const WHEEL_STALL_CAP_US: u64 = 500_000;
const UI_PHASE_MIN_US: u64 = 12_000;
const UI_PHASE_FALLBACK_US: u64 = 80_000;
const HALF_F32_BITS: u32 = 0x3f00_0000;

static WHEEL_SCROLL_INVERT: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("JAXE_WHEEL_SCROLL_INVERT").is_some_and(|v| v == "1"));
static MAP_DRAG_INVERT: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("JAXE_MAP_DRAG_INVERT").is_some_and(|v| v == "1"));
static WHEEL_HOLD_ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("JAXE_WHEEL_HOLD").is_some_and(|v| v == "1"));
static KEY_STICK_MENU: LazyLock<f32> = LazyLock::new(|| {
    std::env::var("JAXE_KEY_STICK_MENU")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.5)
        .clamp(0.1, 1.0)
});
static WHEEL_SENS_BITS: LazyLock<AtomicU32> = LazyLock::new(|| {
    let sens = std::env::var("JAXE_WHEEL_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_WHEEL_SENS)
        .clamp(MIN_WHEEL_SENS, MAX_WHEEL_SENS);
    AtomicU32::new(sens.to_bits())
});
static MAP_DRAG_SENS_BITS: LazyLock<AtomicU32> = LazyLock::new(|| {
    let sens = std::env::var("JAXE_MAP_DRAG_SENS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_MAP_DRAG_SENS)
        .clamp(MIN_MAP_DRAG_SENS, MAX_MAP_DRAG_SENS);
    AtomicU32::new(sens.to_bits())
});

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct PadOverlay {
    pub(super) pad: PadState,
    pub(super) lt_override: Option<f32>,
    pub(super) rt_override: Option<f32>,
    pub(super) seat: VehicleSeat,
    pub(super) cinematic: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WheelPhase {
    #[default]
    Idle,
    PreRelease {
        rt: bool,
        start_us: u64,
        start_engine_ms: Option<u32>,
    },
    Pulse {
        rt: bool,
        start_us: u64,
        start_engine_ms: Option<u32>,
    },
    Gap {
        rt: bool,
        start_us: u64,
        start_engine_ms: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, Default)]
struct WheelState {
    active: bool,
    cursor_initialized: bool,
    cx: f32,
    cy: f32,
    wheel_rem: i32,
    scroll_steps: i32,
    phase: WheelPhase,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct RadialWheelOut {
    right_x: f32,
    right_y: f32,
    lt_override: Option<f32>,
    rt_override: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct WheelStepCtx {
    now_us: u64,
    engine_time_ms: Option<u32>,
    pad_delivered_ts: u64,
    base_lt: f32,
    base_rt: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct RightStickMouseState {
    active: bool,
    cx: f32,
    cy: f32,
}

static RIGHT_STICK_STATE: Mutex<RightStickMouseState> = Mutex::new(RightStickMouseState {
    active: false,
    cx: 0.0,
    cy: 0.0,
});
static LAST_LOOK_PULL_US: AtomicU64 = AtomicU64::new(0);
static RIGHT_STICK_MOUSE_HELD: AtomicBool = AtomicBool::new(false);
static CACHED_RADIAL_WHEEL_ACTIVE: AtomicBool = AtomicBool::new(false);

static WHEEL_STATE: Mutex<WheelState> = Mutex::new(WheelState {
    active: false,
    cursor_initialized: false,
    cx: 0.0,
    cy: 0.0,
    wheel_rem: 0,
    scroll_steps: 0,
    phase: WheelPhase::Idle,
});

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MapDragStep {
    pub prev_norm: [f32; 2],
    pub cur_norm: [f32; 2],
    pub dx_px: i32,
    pub dy_px: i32,
}

static PAD_DELIVERED_TS: AtomicU64 = AtomicU64::new(0);
static WAS_MENU_OPEN: AtomicBool = AtomicBool::new(false);
static USER_WANT_CAPTURE: AtomicBool = AtomicBool::new(true);
static CAPTURED: AtomicBool = AtomicBool::new(false);
static SWALLOW_LMB: AtomicBool = AtomicBool::new(false);
static SWALLOW_RMB: AtomicBool = AtomicBool::new(false);
static SWALLOW_MMB: AtomicBool = AtomicBool::new(false);
static WHEEL_HOLD_LATCH: AtomicBool = AtomicBool::new(false);
static GAME_HWND: AtomicUsize = AtomicUsize::new(0);
static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static MAP_DRAG_DX: AtomicI32 = AtomicI32::new(0);
static MAP_DRAG_DY: AtomicI32 = AtomicI32::new(0);
static MAP_DRAG_STEP: Mutex<Option<MapDragStep>> = Mutex::new(None);
static MAP_ZOOM_WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
static MAP_MOUSE_CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static UI_CURSOR_NX_BITS: AtomicU32 = AtomicU32::new(HALF_F32_BITS);
static UI_CURSOR_NY_BITS: AtomicU32 = AtomicU32::new(HALF_F32_BITS);
static LAST_CLIENT_XY: Mutex<Option<(i32, i32)>> = Mutex::new(None);
static MENU_HOVER_SEQ: AtomicU64 = AtomicU64::new(0);
static MENU_HOVER_CONSUMED_SEQ: AtomicU64 = AtomicU64::new(0);
static MAP_CURSOR_SEQ: AtomicU64 = AtomicU64::new(0);
static MAP_CURSOR_CONSUMED_SEQ: AtomicU64 = AtomicU64::new(0);
static BLEND_LATCH: Mutex<(usize, u64, i32, i32)> = Mutex::new((0, 0, 0, 0));

pub(super) fn note_pad_delivered(ts: u64) {
    PAD_DELIVERED_TS.fetch_max(ts, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum UiMode {
    #[default]
    None,
    Menu,
    Map,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputMode {
    SettingsMenu,
    Map,
    Menu,
    RadialWheel,
    Gameplay,
    Idle,
}

fn resolve_input_mode(
    menu_open: bool,
    map_active: bool,
    menu_or_paused: bool,
    radial_wheel_active: bool,
    captured: bool,
) -> InputMode {
    if menu_open {
        InputMode::SettingsMenu
    } else if map_active {
        InputMode::Map
    } else if menu_or_paused {
        InputMode::Menu
    } else if radial_wheel_active && captured {
        InputMode::RadialWheel
    } else if captured {
        InputMode::Gameplay
    } else {
        InputMode::Idle
    }
}

fn resolve_ui_mode(
    menu_open: bool,
    menu_mouse: bool,
    map_active: bool,
    menu_or_paused: bool,
) -> UiMode {
    if menu_open || !menu_mouse {
        UiMode::None
    } else if map_active {
        UiMode::Map
    } else if menu_or_paused {
        UiMode::Menu
    } else {
        UiMode::None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum UiWheelPhase {
    #[default]
    Idle,
    Pulse {
        positive: bool,
        start_us: u64,
        start_engine_ms: Option<u32>,
    },
    Gap {
        positive: bool,
        start_us: u64,
        start_engine_ms: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BtnPulse {
    button: u32,
    start_us: u64,
    start_engine_ms: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
struct PhysMouseButtons {
    lmb: bool,
    rmb: bool,
    mmb: bool,
    xb1: bool,
    xb2: bool,
}

#[derive(Clone, Debug, Default)]
struct UiState {
    mode: UiMode,
    swallow_entry_lmb: bool,
    swallow_entry_rmb: bool,
    swallow_entry_mmb: bool,
    lmb_down: bool,
    lmb_origin: (i32, i32),
    lmb_last: (i32, i32),
    lmb_origin_norm: [f32; 2],
    lmb_last_norm: [f32; 2],
    lmb_dragged: bool,
    mmb_down: bool,
    mmb_origin: (i32, i32),
    mmb_last: (i32, i32),
    mmb_origin_norm: [f32; 2],
    mmb_last_norm: [f32; 2],
    mmb_dragged: bool,
    rmb_down: bool,
    xb1_down: bool,
    xb2_down: bool,
    pulses: Vec<BtnPulse>,
    wheel_rem: i32,
    wheel_steps: i32,
    wheel_phase: UiWheelPhase,
}

impl UiState {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn is_map_dragging(&self) -> bool {
        self.mode == UiMode::Map && (self.lmb_dragged || self.mmb_dragged)
    }

    fn is_map_button_held(&self) -> bool {
        self.mode == UiMode::Map && (self.lmb_down || self.mmb_down)
    }

    fn sync_mode(
        &mut self,
        next: UiMode,
        physical_lmb: bool,
        physical_rmb: bool,
        physical_mmb: bool,
    ) -> bool {
        if self.mode == next {
            return false;
        }
        let was_dragging = self.is_map_dragging();
        self.reset();
        self.mode = next;
        if next != UiMode::None {
            self.swallow_entry_lmb = physical_lmb;
            self.swallow_entry_rmb = physical_rmb;
            self.swallow_entry_mmb = physical_mmb;
        }
        was_dragging
    }

    fn push_pulse(&mut self, button: u32, ctx: WheelStepCtx) {
        self.pulses.retain(|p| p.button != button);
        self.pulses.push(BtnPulse {
            button,
            start_us: ctx.now_us,
            start_engine_ms: ctx.engine_time_ms,
        });
    }

    fn on_lmb_down_norm(
        &mut self,
        mode: UiMode,
        x: i32,
        y: i32,
        norm: [f32; 2],
        ctx: WheelStepCtx,
    ) {
        if mode == UiMode::None {
            self.reset();
            return;
        }
        self.mode = mode;
        if self.swallow_entry_lmb {
            return;
        }
        self.lmb_down = true;
        self.lmb_origin = (x, y);
        self.lmb_last = (x, y);
        self.lmb_origin_norm = norm;
        self.lmb_last_norm = norm;
        self.lmb_dragged = false;
        if mode == UiMode::Menu {
            self.push_pulse(A, ctx);
        }
    }

    fn on_mouse_move_with_norm(
        &mut self,
        mode: UiMode,
        x: i32,
        y: i32,
        cur_norm: [f32; 2],
    ) -> (i32, i32, bool, [f32; 2]) {
        if mode != UiMode::Map {
            return (0, 0, false, cur_norm);
        }
        self.mode = mode;
        let was_dragging = self.lmb_dragged || self.mmb_dragged;
        let mut dx = 0;
        let mut dy = 0;
        let mut moved_from_lmb = false;
        let mut step_prev_norm = cur_norm;

        if self.lmb_down {
            if !self.lmb_dragged {
                let ddx = x - self.lmb_origin.0;
                let ddy = y - self.lmb_origin.1;
                if ddx * ddx + ddy * ddy >= MAP_DRAG_THRESHOLD_SQ {
                    self.lmb_dragged = true;
                    self.lmb_last = (x, y);
                    dx += ddx;
                    dy += ddy;
                    moved_from_lmb = true;
                    step_prev_norm = self.lmb_origin_norm;
                    self.lmb_last_norm = cur_norm;
                }
            } else {
                dx += x - self.lmb_last.0;
                dy += y - self.lmb_last.1;
                self.lmb_last = (x, y);
                moved_from_lmb = true;
                step_prev_norm = self.lmb_last_norm;
                self.lmb_last_norm = cur_norm;
            }
        }

        if self.mmb_down {
            if !self.mmb_dragged {
                let ddx = x - self.mmb_origin.0;
                let ddy = y - self.mmb_origin.1;
                if ddx * ddx + ddy * ddy >= MAP_DRAG_THRESHOLD_SQ {
                    self.mmb_dragged = true;
                    self.mmb_last = (x, y);
                    if !moved_from_lmb {
                        dx += ddx;
                        dy += ddy;
                        step_prev_norm = self.mmb_origin_norm;
                    }
                    self.mmb_last_norm = cur_norm;
                }
            } else {
                if !moved_from_lmb {
                    dx += x - self.mmb_last.0;
                    dy += y - self.mmb_last.1;
                    step_prev_norm = self.mmb_last_norm;
                }
                self.mmb_last = (x, y);
                self.mmb_last_norm = cur_norm;
            }
        }

        let now_dragging = self.lmb_dragged || self.mmb_dragged;
        (dx, dy, !was_dragging && now_dragging, step_prev_norm)
    }

    fn on_lmb_up(&mut self, mode: UiMode, ctx: WheelStepCtx) -> bool {
        self.swallow_entry_lmb = false;
        let was_down = std::mem::replace(&mut self.lmb_down, false);
        let was_dragged = std::mem::replace(&mut self.lmb_dragged, false);
        if mode == UiMode::Map && was_down && !was_dragged {
            self.push_pulse(A, ctx);
        }
        was_dragged && !self.mmb_dragged
    }

    fn on_mmb_down_norm(&mut self, mode: UiMode, x: i32, y: i32, norm: [f32; 2]) {
        if mode != UiMode::Map {
            return;
        }
        self.mode = mode;
        if self.swallow_entry_mmb {
            return;
        }
        self.mmb_down = true;
        self.mmb_origin = (x, y);
        self.mmb_last = (x, y);
        self.mmb_origin_norm = norm;
        self.mmb_last_norm = norm;
        self.mmb_dragged = false;
    }

    fn on_mmb_up(&mut self, mode: UiMode, ctx: WheelStepCtx) -> bool {
        self.swallow_entry_mmb = false;
        let was_down = std::mem::replace(&mut self.mmb_down, false);
        let was_dragged = std::mem::replace(&mut self.mmb_dragged, false);
        if mode == UiMode::Map && was_down && !was_dragged {
            self.push_pulse(X, ctx);
        }
        was_dragged && !self.lmb_dragged
    }

    fn on_rmb_down(&mut self, mode: UiMode, ctx: WheelStepCtx) {
        if mode == UiMode::None {
            return;
        }
        self.mode = mode;
        if self.swallow_entry_rmb {
            return;
        }
        self.rmb_down = true;
        self.push_pulse(B, ctx);
    }

    fn on_rmb_up(&mut self) {
        self.swallow_entry_rmb = false;
        self.rmb_down = false;
    }

    fn on_xbutton_down(&mut self, mode: UiMode, button: u16, ctx: WheelStepCtx) {
        if mode == UiMode::None {
            return;
        }
        self.mode = mode;
        match button {
            1 => {
                self.xb1_down = true;
                self.push_pulse(LEFT_SHOULDER, ctx);
            }
            2 => {
                self.xb2_down = true;
                self.push_pulse(RIGHT_SHOULDER, ctx);
            }
            _ => {}
        }
    }

    fn on_xbutton_up(&mut self, button: u16) {
        match button {
            1 => self.xb1_down = false,
            2 => self.xb2_down = false,
            _ => {}
        }
    }

    fn queue_wheel(&mut self, mode: UiMode, delta: i16, invert: bool) {
        if mode == UiMode::None || delta == 0 {
            return;
        }
        self.mode = mode;
        let signed = if invert {
            -i32::from(delta)
        } else {
            i32::from(delta)
        };
        self.wheel_rem += signed;
        let notches = self.wheel_rem / 120;
        if notches != 0 {
            self.wheel_rem %= 120;
            self.wheel_steps = (self.wheel_steps + notches).clamp(-16, 16);
        }
    }

    fn step(
        &mut self,
        mode: UiMode,
        ctx: WheelStepCtx,
        phys: PhysMouseButtons,
    ) -> (PadState, bool) {
        if mode == UiMode::None {
            let was_dragging = self.is_map_dragging();
            self.reset();
            return (PadState::default(), was_dragging);
        }
        let prev_dragging = self.is_map_dragging();
        if !phys.lmb {
            self.swallow_entry_lmb = false;
            self.lmb_down = false;
            self.lmb_dragged = false;
        }
        if !phys.rmb {
            self.swallow_entry_rmb = false;
            self.rmb_down = false;
        }
        if !phys.mmb {
            self.swallow_entry_mmb = false;
            self.mmb_down = false;
            self.mmb_dragged = false;
        }
        if !phys.xb1 {
            self.xb1_down = false;
        }
        if !phys.xb2 {
            self.xb2_down = false;
        }

        self.pulses.retain(|p| !ui_phase_ready(p.start_us, ctx));

        let mut buttons = self.pulses.iter().fold(0u32, |acc, p| acc | p.button);
        if mode == UiMode::Menu && self.lmb_down {
            buttons |= A;
        }
        if self.rmb_down {
            buttons |= B;
        }
        if self.xb1_down {
            buttons |= LEFT_SHOULDER;
        }
        if self.xb2_down {
            buttons |= RIGHT_SHOULDER;
        }

        let wheel_dir = match self.wheel_phase {
            UiWheelPhase::Idle => {
                if self.wheel_steps != 0 {
                    let positive = self.wheel_steps > 0;
                    self.wheel_steps += if positive { -1 } else { 1 };
                    self.wheel_phase = UiWheelPhase::Pulse {
                        positive,
                        start_us: ctx.now_us,
                        start_engine_ms: ctx.engine_time_ms,
                    };
                    Some(positive)
                } else {
                    None
                }
            }
            UiWheelPhase::Pulse {
                positive,
                start_us,
                ..
            } => {
                if ui_phase_ready(start_us, ctx) {
                    self.wheel_phase = UiWheelPhase::Gap {
                        positive,
                        start_us: ctx.now_us,
                        start_engine_ms: ctx.engine_time_ms,
                    };
                    None
                } else {
                    Some(positive)
                }
            }
            UiWheelPhase::Gap { start_us, .. } => {
                if ui_phase_ready(start_us, ctx) {
                    if self.wheel_steps != 0 {
                        let positive = self.wheel_steps > 0;
                        self.wheel_steps += if positive { -1 } else { 1 };
                        self.wheel_phase = UiWheelPhase::Pulse {
                            positive,
                            start_us: ctx.now_us,
                            start_engine_ms: ctx.engine_time_ms,
                        };
                        Some(positive)
                    } else {
                        self.wheel_phase = UiWheelPhase::Idle;
                        None
                    }
                } else {
                    None
                }
            }
        };

        let (mut left_trigger, mut right_trigger) = (0.0, 0.0);
        if let Some(positive) = wheel_dir {
            match mode {
                UiMode::Menu => {
                    buttons |= if positive { UP } else { DOWN };
                }
                UiMode::Map => {
                    if positive {
                        right_trigger = 1.0;
                    } else {
                        left_trigger = 1.0;
                    }
                }
                UiMode::None => {}
            }
        }

        let drag_ended = prev_dragging && !self.is_map_dragging();
        (
            PadState {
                buttons,
                left_trigger,
                right_trigger,
                ..Default::default()
            },
            drag_ended,
        )
    }
}

static UI_STATE: Mutex<UiState> = Mutex::new(UiState {
    mode: UiMode::None,
    swallow_entry_lmb: false,
    swallow_entry_rmb: false,
    swallow_entry_mmb: false,
    lmb_down: false,
    lmb_origin: (0, 0),
    lmb_last: (0, 0),
    lmb_origin_norm: [0.5, 0.5],
    lmb_last_norm: [0.5, 0.5],
    lmb_dragged: false,
    mmb_down: false,
    mmb_origin: (0, 0),
    mmb_last: (0, 0),
    mmb_origin_norm: [0.5, 0.5],
    mmb_last_norm: [0.5, 0.5],
    mmb_dragged: false,
    rmb_down: false,
    xb1_down: false,
    xb2_down: false,
    pulses: Vec::new(),
    wheel_rem: 0,
    wheel_steps: 0,
    wheel_phase: UiWheelPhase::Idle,
});

fn should_capture_mouse(enabled: bool, user_wants: bool, focused: bool, in_menu: bool) -> bool {
    enabled && user_wants && focused && !in_menu
}

fn swallow_on_capture(
    swallow_lmb_arg: bool,
    lmb_down: bool,
    rmb_down: bool,
    mmb_down: bool,
) -> (bool, bool, bool) {
    (swallow_lmb_arg || lmb_down, rmb_down, mmb_down)
}

fn map_drag_stick_fallback(dx: i32, dy: i32, sens: f32, invert: bool) -> (f32, f32) {
    if dx == 0 && dy == 0 {
        return (0.0, 0.0);
    }
    let sign = if invert { -1.0 } else { 1.0 };
    let scale = (sens * 0.025).clamp(0.01, 0.25);
    (
        (-(dx as f32) * sign * scale).clamp(-1.0, 1.0),
        ((dy as f32) * sign * scale).clamp(-1.0, 1.0),
    )
}

fn wheel_hold_step(latch: &mut bool, rmb: bool, wheel_active: bool) -> bool {
    if !rmb {
        *latch = false;
    } else if wheel_active {
        *latch = true;
    }
    *latch
}

#[inline]
pub fn native_mouse_hooks_wanted() -> bool {
    mnk::hooks_wanted()
}

#[inline]
pub fn native_mouse_enabled() -> bool {
    mnk::hooks_wanted() && mnk::enabled()
}

#[inline]
pub fn menu_mouse_enabled() -> bool {
    native_mouse_enabled() && mnk::menu_mouse_fast()
}

#[inline]
pub fn mouse_captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

#[inline]
pub fn mouse_sensitivity() -> f32 {
    mnk::mouse_sensitivity_fast()
}

#[inline]
pub fn wheel_sensitivity() -> f32 {
    f32::from_bits(WHEEL_SENS_BITS.load(Ordering::Relaxed))
}

#[inline]
pub fn map_drag_sensitivity() -> f32 {
    f32::from_bits(MAP_DRAG_SENS_BITS.load(Ordering::Relaxed))
}

#[inline]
pub fn mouse_invert_y() -> bool {
    mnk::invert_y_fast()
}

/// Lock-free check for whether a Pause/Shop menu hover cursor move is pending
/// consumption by `mousehook::ui_screens_before`.
#[inline]
pub fn has_pending_menu_hover() -> bool {
    MENU_HOVER_SEQ.load(Ordering::Relaxed) != MENU_HOVER_CONSUMED_SEQ.load(Ordering::Relaxed)
}

/// Lock-free cached radial-wheel visibility updated by the 8 ms poll thread,
/// avoiding redundant QPC + HUD binary searches on the game's camera thread.
#[inline]
pub fn cached_radial_wheel_active() -> bool {
    CACHED_RADIAL_WHEEL_ACTIVE.load(Ordering::Relaxed)
}

pub fn wheel_scroll_invert() -> bool {
    *WHEEL_SCROLL_INVERT
}

pub fn map_drag_invert() -> bool {
    *MAP_DRAG_INVERT
}

pub fn is_map_dragging() -> bool {
    lock(&UI_STATE).is_map_dragging()
}

pub fn is_ui_map_button_held() -> bool {
    lock(&UI_STATE).is_map_button_held()
}

pub fn ui_cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(UI_CURSOR_NX_BITS.load(Ordering::Relaxed)),
        f32::from_bits(UI_CURSOR_NY_BITS.load(Ordering::Relaxed)),
    ]
}

pub fn map_mouse_cursor_active() -> bool {
    MAP_MOUSE_CURSOR_ACTIVE.load(Ordering::Relaxed)
}

pub fn set_map_mouse_cursor_active(active: bool) {
    MAP_MOUSE_CURSOR_ACTIVE.store(active, Ordering::Relaxed);
}

fn raw_ui_norm(x: i32, y: i32, client_size: Option<(i32, i32)>) -> [f32; 2] {
    if let Some((w, h)) = client_size
        && w > 0
        && h > 0
    {
        [x as f32 / w as f32, y as f32 / h as f32]
    } else {
        ui_cursor_norm()
    }
}

fn update_ui_cursor(
    x: i32,
    y: i32,
    client_size: Option<(i32, i32)>,
    mark_moved: bool,
) -> [f32; 2] {
    let cur = if let Some((w, h)) = client_size
        && w > 0
        && h > 0
    {
        let nx = (x as f32 / w as f32).clamp(0.0, 1.0);
        let ny = (y as f32 / h as f32).clamp(0.0, 1.0);
        UI_CURSOR_NX_BITS.store(nx.to_bits(), Ordering::Relaxed);
        UI_CURSOR_NY_BITS.store(ny.to_bits(), Ordering::Relaxed);
        [nx, ny]
    } else {
        ui_cursor_norm()
    };
    if mark_moved {
        let mut last = lock(&LAST_CLIENT_XY);
        if *last != Some((x, y)) {
            *last = Some((x, y));
            MENU_HOVER_SEQ.fetch_add(1, Ordering::Release);
            MAP_CURSOR_SEQ.fetch_add(1, Ordering::Release);
        }
    }
    cur
}

pub fn refresh_ui_cursor(x: i32, y: i32, client_size: Option<(i32, i32)>) {
    let _ = update_ui_cursor(x, y, client_size, true);
}

pub fn take_menu_hover_cursor_if_moved() -> Option<[f32; 2]> {
    if !menu_mouse_enabled() {
        return None;
    }
    let seq = MENU_HOVER_SEQ.load(Ordering::Acquire);
    let consumed = MENU_HOVER_CONSUMED_SEQ.load(Ordering::Relaxed);
    if seq == consumed {
        return None;
    }
    MENU_HOVER_CONSUMED_SEQ.store(seq, Ordering::Release);
    Some(ui_cursor_norm())
}

pub fn take_map_cursor_if_moved() -> Option<[f32; 2]> {
    if !menu_mouse_enabled() {
        return None;
    }
    let seq = MAP_CURSOR_SEQ.load(Ordering::Acquire);
    let consumed = MAP_CURSOR_CONSUMED_SEQ.load(Ordering::Relaxed);
    if seq == consumed {
        return None;
    }
    MAP_CURSOR_CONSUMED_SEQ.store(seq, Ordering::Release);
    Some(ui_cursor_norm())
}

pub fn take_map_zoom_wheel_delta() -> i32 {
    MAP_ZOOM_WHEEL_DELTA.swap(0, Ordering::AcqRel)
}

pub fn take_map_drag_step() -> Option<MapDragStep> {
    MAP_DRAG_DX.store(0, Ordering::Relaxed);
    MAP_DRAG_DY.store(0, Ordering::Relaxed);
    lock(&MAP_DRAG_STEP).take()
}

pub fn take_map_drag_delta() -> (i32, i32) {
    *lock(&MAP_DRAG_STEP) = None;
    (
        MAP_DRAG_DX.swap(0, Ordering::AcqRel),
        MAP_DRAG_DY.swap(0, Ordering::AcqRel),
    )
}

fn clear_map_inputs() {
    MAP_DRAG_DX.store(0, Ordering::Relaxed);
    MAP_DRAG_DY.store(0, Ordering::Relaxed);
    MAP_ZOOM_WHEEL_DELTA.store(0, Ordering::Relaxed);
    *lock(&MAP_DRAG_STEP) = None;
}

pub fn adjust_mouse_sensitivity(factor: f32) -> f32 {
    let current = mouse_sensitivity();
    let next = (current * factor).clamp(mnk::MIN_NATIVE_SENS, mnk::MAX_NATIVE_SENS);
    let _ = mnk::update(|b| b.mouse_sensitivity = next);
    tracing::info!(
        sensitivity = format_args!("{next:.5}"),
        "native mouse sensitivity updated"
    );
    next
}

/// Evaluates all bound mouse buttons (`Mouse1`..`Mouse5`) and scroll wheel
/// (`WheelUp`/`WheelDown`) from `bindings.ini` during live gameplay capture,
/// honoring click-to-capture swallow and driver-seat aiming/firing rules.
fn overlay_mouse_mapping(
    seat: VehicleSeat,
    cinematic: bool,
    wheel_active: bool,
    swallow_lmb: bool,
    swallow_rmb: bool,
    swallow_mmb: bool,
) -> (u32, f32, f32, bool) {
    let b = mnk::current();
    let wheel_key = if wheel_active {
        None
    } else {
        mnk::poll_wheel_key()
    };
    let held =
        |vk: u8| mnk::mouse_or_wheel_held(vk, wheel_key, swallow_lmb, swallow_rmb, swallow_mmb);

    let handbrake_active = seat == VehicleSeat::Driver && !cinematic;
    let mut buttons = b
        .buttons
        .iter()
        .filter(|&&(vk, bit)| !(handbrake_active && bit == X && b.handbrake.contains(&vk)))
        .filter(|&&(vk, _)| held(vk))
        .fold(0u32, |acc, &(_, bit)| acc | bit);

    if handbrake_active && b.handbrake.iter().copied().any(held) {
        buttons |= A;
    }
    if b.focus.iter().copied().any(held) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }

    let lt_mouse = b.axes[0].iter().copied().any(held);
    let rt_mouse = b.axes[1].iter().copied().any(held);

    if seat == VehicleSeat::Driver {
        if wheel_active {
            // The shoulder that opened the wheel stays held with its mouse button: dropping it closed the wheel,
            // which sent it again, and the wheel popped in and out until the button was let go.
            if lt_mouse {
                buttons |= LEFT_SHOULDER;
            }
            if rt_mouse {
                buttons |= RIGHT_SHOULDER;
            }
            (buttons, 0.0, 0.0, lt_mouse)
        } else {
            if lt_mouse {
                buttons |= LEFT_SHOULDER;
            }
            if rt_mouse {
                buttons |= RIGHT_SHOULDER;
            }
            (buttons, 0.0, 0.0, lt_mouse)
        }
    } else {
        (
            buttons,
            if lt_mouse { 1.0 } else { 0.0 },
            if rt_mouse { 1.0 } else { 0.0 },
            lt_mouse,
        )
    }
}

fn ui_phase_ready(start_us: u64, ctx: WheelStepCtx) -> bool {
    let elapsed_us = ctx.now_us.saturating_sub(start_us);
    if elapsed_us >= UI_PHASE_FALLBACK_US {
        return true;
    }
    elapsed_us >= UI_PHASE_MIN_US && ctx.pad_delivered_ts >= start_us
}

fn phase_ready(
    start_us: u64,
    start_engine_ms: Option<u32>,
    ctx: WheelStepCtx,
    min_with_engine_us: u64,
    fallback_us: u64,
) -> bool {
    let elapsed_us = ctx.now_us.saturating_sub(start_us);
    if elapsed_us >= WHEEL_STALL_CAP_US {
        return true;
    }
    match (start_engine_ms, ctx.engine_time_ms) {
        (Some(start_ms), Some(cur_ms)) => {
            elapsed_us >= min_with_engine_us
                && cur_ms != start_ms
                && ctx.pad_delivered_ts >= start_us
        }
        _ => elapsed_us >= fallback_us,
    }
}

fn trigger_override(rt: bool, value: f32) -> (Option<f32>, Option<f32>) {
    if rt {
        (None, Some(value))
    } else {
        (Some(value), None)
    }
}

fn step_radial_wheel(
    ws: &mut WheelState,
    wheel_active: bool,
    dx: i32,
    dy: i32,
    sens: f32,
    ctx: WheelStepCtx,
) -> RadialWheelOut {
    if !wheel_active {
        *ws = WheelState::default();
        return RadialWheelOut::default();
    }
    let (rx, ry) = if !ws.cursor_initialized {
        ws.active = true;
        ws.cursor_initialized = true;
        ws.cx = 0.0;
        ws.cy = 0.0;
        (0.0, 0.0)
    } else {
        ws.cx += (dx as f32) * sens;
        ws.cy += -(dy as f32) * sens;
        let r = ws.cx.hypot(ws.cy);
        if r > 1.0 {
            ws.cx /= r;
            ws.cy /= r;
        }
        let r = ws.cx.hypot(ws.cy);
        if r < WHEEL_DEADZONE {
            (0.0, 0.0)
        } else {
            let out = r.clamp(WHEEL_MIN_DEFLECTION, 1.0);
            (ws.cx / r * out, ws.cy / r * out)
        }
    };

    let begin_notch = |rt: bool, already_zero: bool| -> (WheelPhase, (Option<f32>, Option<f32>)) {
        let trigger_down = if already_zero {
            false
        } else if rt {
            ctx.base_rt >= 0.5
        } else {
            ctx.base_lt >= 0.5
        };
        if trigger_down {
            (
                WheelPhase::PreRelease {
                    rt,
                    start_us: ctx.now_us,
                    start_engine_ms: ctx.engine_time_ms,
                },
                trigger_override(rt, 0.0),
            )
        } else {
            (
                WheelPhase::Pulse {
                    rt,
                    start_us: ctx.now_us,
                    start_engine_ms: ctx.engine_time_ms,
                },
                trigger_override(rt, 1.0),
            )
        }
    };

    let (lt_override, rt_override) = match ws.phase {
        WheelPhase::Idle => {
            if ws.scroll_steps != 0 {
                let rt = ws.scroll_steps < 0;
                if rt {
                    ws.scroll_steps += 1;
                } else {
                    ws.scroll_steps -= 1;
                }
                let (next_phase, ov) = begin_notch(rt, false);
                ws.phase = next_phase;
                ov
            } else {
                (None, None)
            }
        }
        WheelPhase::PreRelease {
            rt,
            start_us,
            start_engine_ms,
        } => {
            if phase_ready(start_us, start_engine_ms, ctx, 0, WHEEL_MIN_PHASE_US) {
                ws.phase = WheelPhase::Pulse {
                    rt,
                    start_us: ctx.now_us,
                    start_engine_ms: ctx.engine_time_ms,
                };
                trigger_override(rt, 1.0)
            } else {
                trigger_override(rt, 0.0)
            }
        }
        WheelPhase::Pulse {
            rt,
            start_us,
            start_engine_ms,
        } => {
            if phase_ready(
                start_us,
                start_engine_ms,
                ctx,
                WHEEL_MIN_PHASE_US,
                WHEEL_MIN_PHASE_US,
            ) {
                ws.phase = WheelPhase::Gap {
                    rt,
                    start_us: ctx.now_us,
                    start_engine_ms: ctx.engine_time_ms,
                };
                trigger_override(rt, 0.0)
            } else {
                trigger_override(rt, 1.0)
            }
        }
        WheelPhase::Gap {
            rt,
            start_us,
            start_engine_ms,
        } => {
            if phase_ready(
                start_us,
                start_engine_ms,
                ctx,
                WHEEL_MIN_PHASE_US,
                WHEEL_MIN_PHASE_US,
            ) {
                if ws.scroll_steps != 0 {
                    let next_rt = ws.scroll_steps < 0;
                    if next_rt {
                        ws.scroll_steps += 1;
                    } else {
                        ws.scroll_steps -= 1;
                    }
                    let (next_phase, ov) = begin_notch(next_rt, next_rt == rt);
                    ws.phase = next_phase;
                    ov
                } else {
                    ws.phase = WheelPhase::Idle;
                    (None, None)
                }
            } else {
                trigger_override(rt, 0.0)
            }
        }
    };

    RadialWheelOut {
        right_x: rx,
        right_y: ry,
        lt_override,
        rt_override,
    }
}

fn queue_wheel_scroll(ws: &mut WheelState, delta: i16, invert: bool) {
    if !ws.active || delta == 0 {
        return;
    }
    let signed = if invert {
        -i32::from(delta)
    } else {
        i32::from(delta)
    };
    ws.wheel_rem += signed;
    let notches = ws.wheel_rem / 120;
    if notches != 0 {
        ws.wheel_rem %= 120;
        ws.scroll_steps = (ws.scroll_steps + notches).clamp(-6, 6);
    }
}

pub fn on_mouse_wheel(delta: i16) {
    let radial = crate::mousehook::is_radial_wheel_active();
    if !mouse_captured() || !radial {
        return;
    }
    let mut ws = lock(&WHEEL_STATE);
    if !ws.active {
        ws.active = true;
    }
    queue_wheel_scroll(&mut ws, delta, wheel_scroll_invert());
}

/// Returns `true` while the player is holding the `RightStickMouse` modifier
/// (default `Alt`) to steer the analog Right Stick with the mouse.
pub fn right_stick_mouse_active() -> bool {
    RIGHT_STICK_MOUSE_HELD.load(Ordering::Relaxed)
}

fn step_right_stick_mouse(
    rs: &mut RightStickMouseState,
    active: bool,
    manual: bool,
    dx: i32,
    dy: i32,
    sens: f32,
    invert_y: bool,
) -> (f32, f32) {
    if !active {
        *rs = RightStickMouseState::default();
        return (0.0, 0.0);
    }
    if !rs.active {
        rs.active = true;
        rs.cx = 0.0;
        rs.cy = 0.0;
        if manual {
            // Start dead-center on the frame the modifier is pressed.
            return (0.0, 0.0);
        }
    }
    rs.cx += (dx as f32) * sens;
    rs.cy += if invert_y { dy as f32 } else { -(dy as f32) } * sens;
    let r = rs.cx.hypot(rs.cy);
    if r > 1.0 {
        rs.cx /= r;
        rs.cy /= r;
    }
    (rs.cx, rs.cy)
}

/// Drains `(dx, dy)` mouse counts once per frame tick while still sharing the
/// exact same frame delta if a second blending camera reads a different
/// `LookInputBlock` within 1.5 ms.
pub fn take_mouse_delta_for_block(block_addr: usize) -> (i32, i32) {
    take_mouse_delta_at(block_addr, now())
}

fn take_mouse_delta_at(block_addr: usize, now_us: u64) -> (i32, i32) {
    if !mouse_captured() {
        RAW_DX.store(0, Ordering::Relaxed);
        RAW_DY.store(0, Ordering::Relaxed);
        return (0, 0);
    }
    if cached_radial_wheel_active() || right_stick_mouse_active() {
        return (0, 0);
    }
    LAST_LOOK_PULL_US.store(now_us, Ordering::Relaxed);
    {
        let mut ws = lock(&WHEEL_STATE);
        if ws.active {
            *ws = WheelState::default();
            RAW_DX.store(0, Ordering::Relaxed);
            RAW_DY.store(0, Ordering::Relaxed);
            *lock(&BLEND_LATCH) = (0, 0, 0, 0);
            return (0, 0);
        }
    }
    {
        let mut rs = lock(&RIGHT_STICK_STATE);
        if rs.active {
            *rs = RightStickMouseState::default();
            RAW_DX.store(0, Ordering::Relaxed);
            RAW_DY.store(0, Ordering::Relaxed);
            *lock(&BLEND_LATCH) = (0, 0, 0, 0);
            return (0, 0);
        }
    }
    let mut latch = lock(&BLEND_LATCH);
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block_addr != 0
        && last_block != 0
        && block_addr != last_block
        && now_us.saturating_sub(last_us) < 1_500
    {
        return (last_dx, last_dy);
    }
    let dx = RAW_DX.swap(0, Ordering::AcqRel);
    let dy = RAW_DY.swap(0, Ordering::AcqRel);
    *latch = (block_addr, now_us, dx, dy);
    (dx, dy)
}

pub fn register_raw_mouse(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    if !native_mouse_hooks_wanted() || hwnd.is_null() {
        return;
    }
    GAME_HWND.store(hwnd as usize, Ordering::Relaxed);
    let rid = RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: 0x02,
        dwFlags: 0,
        hwndTarget: hwnd,
    };
    // SAFETY: valid single RAWINPUTDEVICE entry pointing to `hwnd`.
    let ok = unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!(
            error = %std::io::Error::last_os_error(),
            "RegisterRawInputDevices(mouse) failed"
        );
    } else {
        tracing::info!("registered raw mouse input on title window");
    }
}

fn notify_window_cursor(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        HTCLIENT, PostMessageW, WM_MOUSEMOVE, WM_SETCURSOR,
    };
    if hwnd.is_null() {
        return;
    }
    // SAFETY: triggers the title window thread to re-run `WM_SETCURSOR` immediately.
    unsafe {
        let _ = PostMessageW(
            hwnd,
            WM_SETCURSOR,
            hwnd as usize,
            (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16),
        );
    }
}

pub fn refresh_cursor_clip(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect};
    if !mouse_captured() || hwnd.is_null() {
        return;
    }
    let mut rect = RECT::default();
    // SAFETY: `hwnd` is a live title window handle.
    if unsafe { GetClientRect(hwnd, &mut rect) } == 0 {
        return;
    }
    let mut tl = POINT {
        x: rect.left,
        y: rect.top,
    };
    let mut br = POINT {
        x: rect.right,
        y: rect.bottom,
    };
    // SAFETY: valid window and POINT outputs.
    unsafe {
        if ClientToScreen(hwnd, &mut tl) == 0 || ClientToScreen(hwnd, &mut br) == 0 {
            return;
        }
    }
    if br.x - tl.x > 4 && br.y - tl.y > 4 {
        tl.x += 1;
        tl.y += 1;
        br.x -= 1;
        br.y -= 1;
    }
    let clip = RECT {
        left: tl.x,
        top: tl.y,
        right: br.x,
        bottom: br.y,
    };
    // SAFETY: valid screen rectangle.
    unsafe { ClipCursor(&clip) };
}

fn current_ui_mode() -> UiMode {
    let menu_open = crate::settings::menu_open();
    resolve_ui_mode(
        menu_open,
        menu_mouse_enabled(),
        crate::mousehook::is_map_active(),
        crate::mousehook::is_menu_or_paused(),
    )
}

fn ui_step_ctx() -> WheelStepCtx {
    WheelStepCtx {
        now_us: now(),
        engine_time_ms: crate::mousehook::engine_time_ms(),
        pad_delivered_ts: PAD_DELIVERED_TS.load(Ordering::Relaxed),
        base_lt: 0.0,
        base_rt: 0.0,
    }
}

pub fn on_ui_mouse_wheel(delta: i16) {
    let mode = current_ui_mode();
    if mode == UiMode::None || delta == 0 {
        return;
    }
    if mode == UiMode::Map && crate::mousehook::map_zoom_hook_active() {
        MAP_MOUSE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
        let signed = if wheel_scroll_invert() {
            -i32::from(delta)
        } else {
            i32::from(delta)
        };
        MAP_ZOOM_WHEEL_DELTA.fetch_add(signed, Ordering::Relaxed);
        return;
    }
    lock(&UI_STATE).queue_wheel(mode, delta, wheel_scroll_invert());
}

pub fn on_ui_mouse_move(
    hwnd: windows_sys::Win32::Foundation::HWND,
    x: i32,
    y: i32,
    client_size: Option<(i32, i32)>,
) {
    if mouse_captured() {
        return;
    }
    let mode = current_ui_mode();
    if mode == UiMode::None {
        return;
    }
    let raw_norm = raw_ui_norm(x, y, client_size);
    let _ = update_ui_cursor(x, y, client_size, true);
    if mode != UiMode::Map {
        return;
    }
    MAP_MOUSE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
    let (dx, dy, drag_started, step_prev_norm) =
        lock(&UI_STATE).on_mouse_move_with_norm(mode, x, y, raw_norm);
    if dx != 0 {
        MAP_DRAG_DX.fetch_add(dx, Ordering::Relaxed);
    }
    if dy != 0 {
        MAP_DRAG_DY.fetch_add(dy, Ordering::Relaxed);
    }
    if dx != 0 || dy != 0 {
        let mut step = lock(&MAP_DRAG_STEP);
        match *step {
            Some(ref mut s) => {
                s.cur_norm = raw_norm;
                s.dx_px = s.dx_px.saturating_add(dx);
                s.dy_px = s.dy_px.saturating_add(dy);
            }
            None => {
                *step = Some(MapDragStep {
                    prev_norm: step_prev_norm,
                    cur_norm: raw_norm,
                    dx_px: dx,
                    dy_px: dy,
                });
            }
        }
    }
    if drag_started {
        notify_window_cursor(hwnd);
    }
}

pub fn on_ui_rbutton_down(
    _hwnd: windows_sys::Win32::Foundation::HWND,
    x: i32,
    y: i32,
    client_size: Option<(i32, i32)>,
) {
    let mode = current_ui_mode();
    if mode == UiMode::None {
        return;
    }
    if mode == UiMode::Map {
        MAP_MOUSE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
    }
    let _ = update_ui_cursor(x, y, client_size, true);
    let ctx = ui_step_ctx();
    lock(&UI_STATE).on_rmb_down(mode, ctx);
}

pub fn on_ui_mbutton_down(
    _hwnd: windows_sys::Win32::Foundation::HWND,
    x: i32,
    y: i32,
    client_size: Option<(i32, i32)>,
) {
    let mode = current_ui_mode();
    if mode != UiMode::Map {
        return;
    }
    MAP_MOUSE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
    let raw_norm = raw_ui_norm(x, y, client_size);
    let _ = update_ui_cursor(x, y, client_size, true);
    lock(&UI_STATE).on_mmb_down_norm(mode, x, y, raw_norm);
}

pub fn on_ui_xbutton_down(button: u16) {
    let mode = current_ui_mode();
    if mode == UiMode::None {
        return;
    }
    let ctx = ui_step_ctx();
    lock(&UI_STATE).on_xbutton_down(mode, button, ctx);
}

pub fn on_ui_xbutton_up(button: u16) {
    lock(&UI_STATE).on_xbutton_up(button);
}

pub fn apply_effective_capture(
    hwnd: windows_sys::Win32::Foundation::HWND,
    capture: bool,
    swallow_lmb: bool,
) {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::ClipCursor;
    let capture = capture && native_mouse_enabled();
    let prev = CAPTURED.swap(capture, Ordering::SeqCst);
    if prev == capture {
        return;
    }
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    clear_map_inputs();
    let target_hwnd = if !hwnd.is_null() {
        GAME_HWND.store(hwnd as usize, Ordering::Relaxed);
        hwnd
    } else {
        GAME_HWND.load(Ordering::Relaxed) as windows_sys::Win32::Foundation::HWND
    };
    if capture {
        // SAFETY: plain virtual key queries so clicking in cannot misfire.
        let (lmb_down, rmb_down, mmb_down) = unsafe {
            (
                GetAsyncKeyState(i32::from(VK_LBUTTON)) < 0,
                GetAsyncKeyState(i32::from(VK_RBUTTON)) < 0,
                GetAsyncKeyState(i32::from(VK_MBUTTON)) < 0,
            )
        };
        let (sw_lmb, sw_rmb, sw_mmb) =
            swallow_on_capture(swallow_lmb, lmb_down, rmb_down, mmb_down);
        SWALLOW_LMB.store(sw_lmb, Ordering::Relaxed);
        SWALLOW_RMB.store(sw_rmb, Ordering::Relaxed);
        SWALLOW_MMB.store(sw_mmb, Ordering::Relaxed);
        lock(&UI_STATE).reset();
        refresh_cursor_clip(target_hwnd);
        notify_window_cursor(target_hwnd);
        // The pointer hidden by the display count as well, not only by the window's cursor (that one is set
        // again only when the pointer moves over the window, so a still pointer stayed visible).
        // SAFETY: plain cursor calls.
        unsafe {
            use windows_sys::Win32::UI::WindowsAndMessaging::ShowCursor;
            while ShowCursor(0) >= 0 {}
        }
        tracing::info!("native mouse capture ACTIVE");
    } else {
        // SAFETY: plain cursor calls.
        unsafe {
            use windows_sys::Win32::UI::WindowsAndMessaging::ShowCursor;
            while ShowCursor(1) < 0 {}
        }
        SWALLOW_LMB.store(false, Ordering::Relaxed);
        SWALLOW_RMB.store(false, Ordering::Relaxed);
        SWALLOW_MMB.store(false, Ordering::Relaxed);
        *lock(&WHEEL_STATE) = WheelState::default();
        lock(&UI_STATE).reset();
        // SAFETY: releases desktop cursor clip immediately.
        unsafe { ClipCursor(std::ptr::null()) };
        notify_window_cursor(target_hwnd);
        tracing::info!("native mouse capture RELEASED");
    }
}

pub fn on_client_lbutton_down(
    hwnd: windows_sys::Win32::Foundation::HWND,
    x: i32,
    y: i32,
    client_size: Option<(i32, i32)>,
) -> bool {
    if !native_mouse_enabled() {
        return false;
    }
    if !hwnd.is_null() {
        GAME_HWND.store(hwnd as usize, Ordering::Relaxed);
    }
    USER_WANT_CAPTURE.store(true, Ordering::SeqCst);
    if crate::mousehook::is_menu_or_paused() {
        apply_effective_capture(hwnd, false, false);
        let raw_norm = raw_ui_norm(x, y, client_size);
        let _ = update_ui_cursor(x, y, client_size, true);
        let mode = current_ui_mode();
        if mode == UiMode::Map {
            MAP_MOUSE_CURSOR_ACTIVE.store(true, Ordering::Relaxed);
        }
        if mode != UiMode::None {
            let ctx = ui_step_ctx();
            lock(&UI_STATE).on_lmb_down_norm(mode, x, y, raw_norm, ctx);
        }
        return false;
    }
    if !mouse_captured() {
        apply_effective_capture(hwnd, true, true);
        return true;
    }
    false
}

pub fn toggle_user_mouse_capture(hwnd: windows_sys::Win32::Foundation::HWND) {
    if !native_mouse_enabled() {
        return;
    }
    let next = !USER_WANT_CAPTURE.load(Ordering::SeqCst);
    USER_WANT_CAPTURE.store(next, Ordering::SeqCst);
    let in_menu = crate::mousehook::is_menu_or_paused();
    apply_effective_capture(hwnd, should_capture_mouse(true, next, true, in_menu), false);
    tracing::info!(user_enabled = next, in_menu, "native mouse F11 toggle");
}

pub fn on_window_unfocused(destroyed_hwnd: windows_sys::Win32::Foundation::HWND) {
    if !destroyed_hwnd.is_null() {
        let _ = GAME_HWND.compare_exchange(
            destroyed_hwnd as usize,
            0,
            Ordering::SeqCst,
            Ordering::Relaxed,
        );
    }
    MAP_MOUSE_CURSOR_ACTIVE.store(false, Ordering::Relaxed);
    clear_map_inputs();
    mnk::clear_wheel();
    lock(&UI_STATE).reset();
    apply_effective_capture(std::ptr::null_mut(), false, false);
}

pub fn on_lbutton_up(hwnd: windows_sys::Win32::Foundation::HWND) {
    SWALLOW_LMB.store(false, Ordering::Relaxed);
    let mode = current_ui_mode();
    let ctx = ui_step_ctx();
    let drag_ended = lock(&UI_STATE).on_lmb_up(mode, ctx);
    if drag_ended && !hwnd.is_null() {
        notify_window_cursor(hwnd);
    }
}

pub fn on_rbutton_up() {
    SWALLOW_RMB.store(false, Ordering::Relaxed);
    lock(&UI_STATE).on_rmb_up();
}

pub fn on_mbutton_up(hwnd: windows_sys::Win32::Foundation::HWND) {
    SWALLOW_MMB.store(false, Ordering::Relaxed);
    let mode = current_ui_mode();
    let ctx = ui_step_ctx();
    let drag_ended = lock(&UI_STATE).on_mmb_up(mode, ctx);
    if drag_ended && !hwnd.is_null() {
        notify_window_cursor(hwnd);
    }
}

pub fn on_raw_input(hwnd: windows_sys::Win32::Foundation::HWND, lparam: isize) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTHEADER, RID_INPUT,
        RIM_TYPEMOUSE,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, GetCursorPos, SetCursorPos};
    if !mouse_captured() {
        return;
    }
    let mut buf = [0u64; 8];
    let mut size = size_of_val(&buf) as u32;
    let handle = lparam as HRAWINPUT;
    // SAFETY: stack buffer large enough for standard `RAWINPUT` (48 bytes on x64).
    let read = unsafe {
        GetRawInputData(
            handle,
            RID_INPUT,
            buf.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if read == u32::MAX || (read as usize) < size_of::<RAWINPUTHEADER>() {
        return;
    }
    // SAFETY: `buf` is 8-byte aligned and contains at least `RAWINPUTHEADER`.
    let raw = unsafe { &*(buf.as_ptr() as *const RAWINPUT) };
    if raw.header.dwType != RIM_TYPEMOUSE {
        return;
    }
    // SAFETY: `dwType == RIM_TYPEMOUSE`.
    let mouse = unsafe { &raw.data.mouse };
    if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 {
        RAW_DX.fetch_add(mouse.lLastX, Ordering::Relaxed);
        RAW_DY.fetch_add(mouse.lLastY, Ordering::Relaxed);
    } else if !hwnd.is_null() {
        let mut rect = RECT::default();
        let mut cur = POINT::default();
        // SAFETY: queries window center and cursor screen position for absolute-pointer fallback.
        unsafe {
            if GetClientRect(hwnd, &mut rect) != 0 && GetCursorPos(&mut cur) != 0 {
                let mut center = POINT {
                    x: (rect.right - rect.left) / 2,
                    y: (rect.bottom - rect.top) / 2,
                };
                if ClientToScreen(hwnd, &mut center) != 0 {
                    RAW_DX.fetch_add(cur.x - center.x, Ordering::Relaxed);
                    RAW_DY.fetch_add(cur.y - center.y, Ordering::Relaxed);
                    SetCursorPos(center.x, center.y);
                }
            }
        }
    }
}

fn focused_window() -> Option<windows_sys::Win32::Foundation::HWND> {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    // SAFETY: plain foreground window queries.
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        (pid == GetCurrentProcessId()).then_some(hwnd)
    }
}

fn pad_key(key: &KeyState) -> u8 {
    match mnk::LETTER_POSITIONS
        .iter()
        .find(|(scan, _)| *scan == key.scan_code)
    {
        Some(&(_, letter)) => letter,
        None if key.virtual_key.is_ascii_uppercase() => 0,
        None => key.virtual_key,
    }
}

fn same_key(bound: u8, held: u8) -> bool {
    bound == held
        || matches!(
            (bound, held),
            (0x10, 0xA0 | 0xA1) | (0x11, 0xA2 | 0xA3) | (0x12, 0xA4 | 0xA5)
        )
}

fn scale_key_sticks(mut pad: PadState, factor: f32, in_menu: bool, scale_right: bool) -> PadState {
    if !in_menu || factor >= 1.0 {
        return pad;
    }
    let f = if factor.is_finite() {
        factor.clamp(0.1, 1.0)
    } else {
        1.0
    };
    pad.left_x *= f;
    pad.left_y *= f;
    if scale_right {
        pad.right_x *= f;
        pad.right_y *= f;
    }
    pad
}

fn fallback_with_bindings(
    b: &mnk::Bindings,
    keys: &[KeyState],
    seat: VehicleSeat,
    cinematic: bool,
    in_menu: bool,
    wheel_key: Option<u8>,
) -> PadState {
    if !b.enabled {
        return PadState::default();
    }
    let driving = seat == VehicleSeat::Driver;
    let handbrake_active = driving && !cinematic;
    let held = |vk: u8| {
        if mnk::is_mouse_button(vk) {
            return false; // Mouse buttons are handled with swallow + seat awareness in `sample_overlay`.
        }
        if matches!(vk, mnk::WHEEL_UP | mnk::WHEEL_DOWN) {
            return wheel_key == Some(vk);
        }
        keys.iter()
            .any(|k| pad_key(k) == vk || same_key(vk, k.virtual_key))
    };
    let axis = |i: usize| -> f32 {
        if b.axes[i].iter().any(|&vk| held(vk)) {
            1.0
        } else {
            0.0
        }
    };
    let is_handbrake_key = |vk: u8| {
        b.handbrake
            .iter()
            .any(|&h| h == vk || same_key(h, vk) || same_key(vk, h))
    };
    let mut buttons = b
        .buttons
        .iter()
        .filter(|&&(vk, _)| !(driving && matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)))
        .filter(|&&(vk, bit)| !(handbrake_active && bit == X && is_handbrake_key(vk)))
        .fold(0, |all, &(vk, bit)| if held(vk) { all | bit } else { all });
    if handbrake_active && b.handbrake.iter().any(|&vk| held(vk)) {
        buttons |= A;
    }
    // Cinematic camera in a vehicle: the handbrake key holds X (Auto Drive), and its A (jump on foot) stays out.
    if driving && cinematic && b.handbrake.iter().any(|&vk| held(vk)) {
        buttons = (buttons & !A) | X;
    }
    if b.focus.iter().any(|&vk| held(vk)) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }
    let (lt, rt, left_x, up, down) = (axis(0), axis(1), axis(3) - axis(2), axis(5), axis(4));
    let (left_trigger, right_trigger, left_y) = if driving {
        let pitch = f32::from(u8::from(held(0x10))) - f32::from(u8::from(held(0x11)));
        (lt.max(down), rt.max(up), pitch)
    } else {
        (lt, rt, up - down)
    };
    let (mut right_x, mut right_y) = (axis(7) - axis(6), axis(9) - axis(8));
    let r_len = right_x.hypot(right_y);
    if r_len > 1.0 {
        right_x /= r_len;
        right_y /= r_len;
    }

    scale_key_sticks(
        PadState {
            buttons,
            left_trigger,
            right_trigger,
            left_x,
            left_y,
            right_x,
            right_y,
        },
        *KEY_STICK_MENU,
        in_menu,
        true,
    )
}

/// Builds the stand-in gamepad state from held keys + `bindings.ini` (and legacy
/// cursor recentering when `JAXE_NATIVE_MOUSE=0`).
pub(super) fn fallback_for_seat(keys: &[KeyState], seat: VehicleSeat, cinematic: bool) -> PadState {
    let in_menu = crate::mousehook::is_menu_or_paused();
    if !native_mouse_enabled()
        && let Some(state) = mnk::sample()
    {
        return scale_key_sticks(state, *KEY_STICK_MENU, in_menu, false);
    }
    let b = mnk::current();
    let wheel_key = if !in_menu && !crate::settings::menu_open() && !mouse_captured() {
        mnk::poll_wheel_key()
    } else {
        None
    };
    fallback_with_bindings(&b, keys, seat, cinematic, in_menu, wheel_key)
}

pub(super) fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

pub(super) fn apply_trigger_overrides(
    mut pad: PadState,
    lt: Option<f32>,
    rt: Option<f32>,
) -> PadState {
    if let Some(v) = lt {
        pad.left_trigger = v;
    }
    if let Some(v) = rt {
        pad.right_trigger = v;
    }
    pad
}

fn effective_base_triggers(
    pads: &[Option<PadState>; PADS],
    keys: &[KeyState],
    seat: VehicleSeat,
    cinematic: bool,
    overlay_lt: f32,
    overlay_rt: f32,
) -> (f32, f32) {
    let base = pads
        .iter()
        .flatten()
        .fold(fallback_for_seat(keys, seat, cinematic), |a, b| merged(a, *b));
    (
        base.left_trigger.max(overlay_lt),
        base.right_trigger.max(overlay_rt),
    )
}

/// Samples the per-poll native mouse overlay (auto-capture transitions,
/// mouse triggers/buttons, radial weapon wheel, and pause/map UI pulses).
pub(super) fn sample_overlay(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> PadOverlay {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON, VK_XBUTTON1, VK_XBUTTON2,
    };

    if !native_mouse_enabled() {
        CACHED_RADIAL_WHEEL_ACTIVE.store(false, Ordering::Relaxed);
        apply_effective_capture(std::ptr::null_mut(), false, false);
        return PadOverlay::default();
    }

    let menu_open = crate::settings::menu_open();
    let prev_menu_open = WAS_MENU_OPEN.swap(menu_open, Ordering::Relaxed);
    if menu_open || prev_menu_open {
        crate::mousehook::sync_vehicle_auto_center_from_env();
    }
    let focused = focused_window();
    if let Some(hwnd) = focused {
        GAME_HWND.store(hwnd as usize, Ordering::Relaxed);
    }
    let map_active = crate::mousehook::is_map_active();
    let menu_cause = crate::mousehook::menu_or_paused_cause_with_map(map_active);
    let in_menu = menu_cause.is_some();
    let want = should_capture_mouse(
        native_mouse_enabled(),
        USER_WANT_CAPTURE.load(Ordering::Relaxed),
        focused.is_some(),
        in_menu,
    );
    if CAPTURED.load(Ordering::Relaxed) != want {
        tracing::info!(
            want,
            window_focused = focused.is_some(),
            in_menu,
            menu_cause = menu_cause.unwrap_or("none"),
            map_active,
            user_wants = USER_WANT_CAPTURE.load(Ordering::Relaxed),
            "native mouse capture changes"
        );
    }
    apply_effective_capture(focused.unwrap_or(std::ptr::null_mut()), want, false);

    let seat = crate::mousehook::vehicle_seat_with_menu(in_menu);
    let cinematic = !in_menu && crate::mousehook::is_cinematic_camera_active();
    let wheel_active = crate::mousehook::is_radial_wheel_active_with_flags(in_menu, map_active);
    CACHED_RADIAL_WHEEL_ACTIVE.store(wheel_active, Ordering::Relaxed);
    let mode = resolve_input_mode(
        menu_open,
        map_active,
        in_menu,
        wheel_active,
        mouse_captured(),
    );

    // SAFETY: plain async key state queries for button release / entry-exit swallow.
    let (phys_lmb, phys_rmb, phys_mmb, phys_xb1, phys_xb2) = unsafe {
        (
            GetAsyncKeyState(i32::from(VK_LBUTTON)) < 0,
            GetAsyncKeyState(i32::from(VK_RBUTTON)) < 0,
            GetAsyncKeyState(i32::from(VK_MBUTTON)) < 0,
            GetAsyncKeyState(i32::from(VK_XBUTTON1)) < 0,
            GetAsyncKeyState(i32::from(VK_XBUTTON2)) < 0,
        )
    };

    let ui_mode = if focused.is_some() {
        resolve_ui_mode(menu_open, menu_mouse_enabled(), map_active, in_menu)
    } else {
        UiMode::None
    };
    let ui_ctx = ui_step_ctx();
    let (ui_pad, drag_ended) = {
        let mut ui = lock(&UI_STATE);
        let transition_drag_ended = ui.sync_mode(ui_mode, phys_lmb, phys_rmb, phys_mmb);
        if ui_mode != UiMode::Map {
            set_map_mouse_cursor_active(false);
        }
        if transition_drag_ended || ui_mode != UiMode::Map {
            clear_map_inputs();
        }
        let (pad, step_drag_ended) = ui.step(
            ui_mode,
            ui_ctx,
            PhysMouseButtons {
                lmb: phys_lmb,
                rmb: phys_rmb,
                mmb: phys_mmb,
                xb1: phys_xb1,
                xb2: phys_xb2,
            },
        );
        (pad, transition_drag_ended || step_drag_ended)
    };
    if drag_ended && let Some(hwnd) = focused {
        notify_window_cursor(hwnd);
    }

    match mode {
        InputMode::SettingsMenu | InputMode::Idle => {
            RIGHT_STICK_MOUSE_HELD.store(false, Ordering::Relaxed);
            *lock(&RIGHT_STICK_STATE) = RightStickMouseState::default();
            clear_map_inputs();
            PadOverlay {
                seat,
                cinematic,
                ..Default::default()
            }
        }
        InputMode::Map => {
            RIGHT_STICK_MOUSE_HELD.store(false, Ordering::Relaxed);
            *lock(&RIGHT_STICK_STATE) = RightStickMouseState::default();
            let mut pad = ui_pad;
            if !crate::mousehook::map_drag_hook_active() {
                let (dx, dy) = take_map_drag_delta();
                let (lx, ly) =
                    map_drag_stick_fallback(dx, dy, map_drag_sensitivity(), map_drag_invert());
                pad.left_x = lx;
                pad.left_y = ly;
            }
            PadOverlay {
                pad,
                seat,
                cinematic,
                ..Default::default()
            }
        }
        InputMode::Menu => {
            RIGHT_STICK_MOUSE_HELD.store(false, Ordering::Relaxed);
            *lock(&RIGHT_STICK_STATE) = RightStickMouseState::default();
            clear_map_inputs();
            PadOverlay {
                pad: ui_pad,
                seat,
                cinematic,
                ..Default::default()
            }
        }
        InputMode::RadialWheel | InputMode::Gameplay => {
            clear_map_inputs();
            if !phys_lmb {
                SWALLOW_LMB.store(false, Ordering::Relaxed);
            }
            if !phys_rmb {
                SWALLOW_RMB.store(false, Ordering::Relaxed);
            }
            if !phys_mmb {
                SWALLOW_MMB.store(false, Ordering::Relaxed);
            }
            let sw_lmb = SWALLOW_LMB.load(Ordering::Relaxed);
            let sw_rmb = SWALLOW_RMB.load(Ordering::Relaxed);
            let sw_mmb = SWALLOW_MMB.load(Ordering::Relaxed);
            let (mut buttons, left_trigger, right_trigger, lt_mouse) =
                overlay_mouse_mapping(seat, cinematic, wheel_active, sw_lmb, sw_rmb, sw_mmb);
            if *WHEEL_HOLD_ON && seat == VehicleSeat::Driver {
                let mut latch = WHEEL_HOLD_LATCH.load(Ordering::Relaxed);
                if wheel_hold_step(&mut latch, lt_mouse, wheel_active) {
                    buttons |= LEFT_SHOULDER;
                }
                WHEEL_HOLD_LATCH.store(latch, Ordering::Relaxed);
            } else {
                WHEEL_HOLD_LATCH.store(false, Ordering::Relaxed);
            }

            let wheel = {
                let mut ws = lock(&WHEEL_STATE);
                if wheel_active || ws.active {
                    let dx = RAW_DX.swap(0, Ordering::AcqRel);
                    let dy = RAW_DY.swap(0, Ordering::AcqRel);
                    *lock(&BLEND_LATCH) = (0, 0, 0, 0);
                    let (base_lt, base_rt) = effective_base_triggers(
                        pads,
                        keys,
                        seat,
                        cinematic,
                        left_trigger,
                        right_trigger,
                    );
                    let ctx = WheelStepCtx {
                        now_us: now(),
                        engine_time_ms: crate::mousehook::engine_time_ms(),
                        pad_delivered_ts: PAD_DELIVERED_TS.load(Ordering::Relaxed),
                        base_lt,
                        base_rt,
                    };
                    step_radial_wheel(&mut ws, wheel_active, dx, dy, wheel_sensitivity(), ctx)
                } else {
                    RadialWheelOut::default()
                }
            };

            let (right_x, right_y) = if wheel_active {
                RIGHT_STICK_MOUSE_HELD.store(false, Ordering::Relaxed);
                *lock(&RIGHT_STICK_STATE) = RightStickMouseState::default();
                (wheel.right_x, wheel.right_y)
            } else {
                let b = mnk::current();
                let manual_rs = b.right_stick_mouse.iter().copied().any(|vk| {
                    if mnk::is_mouse_button(vk) {
                        mnk::mouse_or_wheel_held(vk, None, sw_lmb, sw_rmb, sw_mmb)
                    } else {
                        keys.iter()
                            .any(|k| pad_key(k) == vk || same_key(vk, k.virtual_key))
                    }
                });
                RIGHT_STICK_MOUSE_HELD.store(manual_rs, Ordering::Relaxed);
                let now_us = now();
                if manual_rs {
                    // Refresh so releasing the modifier returns cleanly to camera aiming
                    // instead of tripping `auto_rs` before the next `look_pull` frame.
                    LAST_LOOK_PULL_US.store(now_us, Ordering::Relaxed);
                }
                let last_look = LAST_LOOK_PULL_US.load(Ordering::Relaxed);
                let auto_rs = last_look != 0
                    && now_us.saturating_sub(last_look) >= AUTO_RIGHT_STICK_IDLE_US;
                let active_rs = manual_rs || auto_rs;
                let mut rs = lock(&RIGHT_STICK_STATE);
                if active_rs {
                    let dx = RAW_DX.swap(0, Ordering::AcqRel);
                    let dy = RAW_DY.swap(0, Ordering::AcqRel);
                    *lock(&BLEND_LATCH) = (0, 0, 0, 0);
                    let rs_sens = DEFAULT_WHEEL_SENS
                        * (mouse_sensitivity() / mnk::DEFAULT_NATIVE_SENS).clamp(0.4, 2.5);
                    step_right_stick_mouse(
                        &mut rs,
                        true,
                        manual_rs,
                        dx,
                        dy,
                        rs_sens,
                        mouse_invert_y(),
                    )
                } else {
                    if rs.active {
                        *rs = RightStickMouseState::default();
                        RAW_DX.store(0, Ordering::Relaxed);
                        RAW_DY.store(0, Ordering::Relaxed);
                        *lock(&BLEND_LATCH) = (0, 0, 0, 0);
                    }
                    (0.0, 0.0)
                }
            };

            PadOverlay {
                pad: PadState {
                    buttons,
                    left_trigger,
                    right_trigger,
                    right_x,
                    right_y,
                    ..Default::default()
                },
                lt_override: wheel.lt_override,
                rt_override: wheel.rt_override,
                seat,
                cinematic,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn right_stick_mouse_clamps_to_unit_circle_and_resets() {
        let mut rs = RightStickMouseState::default();
        // Manual entry starts dead-center even with stale delta.
        assert_eq!(
            step_right_stick_mouse(&mut rs, true, true, 50, -50, 0.01, false),
            (0.0, 0.0)
        );
        // Move up to top of circle, then left along arc -> clamped to radius 1.0.
        let (x1, y1) = step_right_stick_mouse(&mut rs, true, true, 0, -150, 0.01, false);
        assert!(x1.abs() < 1e-6 && (y1 - 1.0).abs() < 1e-6);
        let (x2, y2) = step_right_stick_mouse(&mut rs, true, true, -100, 0, 0.01, false);
        assert!(x2 < -0.6 && y2 > 0.6);
        assert!((x2.hypot(y2) - 1.0).abs() < 1e-5);
        // Release resets cleanly to center.
        assert_eq!(
            step_right_stick_mouse(&mut rs, false, false, 10, 10, 0.01, false),
            (0.0, 0.0)
        );
        assert!(!rs.active);
    }

    #[test]
    fn space_routes_to_x_on_foot_handbrake_while_driving_and_x_in_cinematic_mode() {
        let b = mnk::Bindings::default();
        let space = [KeyState {
            scan_code: 0x39,
            code_point: 0x20,
            virtual_key: 0x20,
            dead_key: false,
        }];
        let x_key = [KeyState {
            scan_code: 0x2D,
            code_point: u32::from(b'x'),
            virtual_key: b'X',
            dead_key: false,
        }];
        // On foot: Space sends A (the title's jump), not X.
        let on_foot = fallback_with_bindings(&b, &space, VehicleSeat::None, false, false, None);
        assert_eq!(on_foot.buttons & (A | X), A);
        // Normal driving: Space sends A (Handbrake), not X; dedicated X key still sends X.
        let driving = fallback_with_bindings(&b, &space, VehicleSeat::Driver, false, false, None);
        assert_eq!(driving.buttons & (A | X), A);
        let driving_x = fallback_with_bindings(&b, &x_key, VehicleSeat::Driver, false, false, None);
        assert_eq!(driving_x.buttons & (A | X), X);
        // Cinematic camera in vehicle: Space sends X (Enable Auto Drive), not Handbrake A.
        let cinematic = fallback_with_bindings(&b, &space, VehicleSeat::Driver, true, false, None);
        assert_eq!(cinematic.buttons & (A | X), X);
    }

    #[test]
    #[ignore]
    fn hot_path_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        // Warm up store once.
        let _ = mnk::current();
        CAPTURED.store(true, Ordering::SeqCst);

        // 1. Single-threaded scalar getters (1,000,000 calls = 250k x 4 getters).
        let n1 = 250_000u64;
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..n1 {
            acc += f64::from(u8::from(black_box(native_mouse_enabled())));
            acc += f64::from(u8::from(black_box(menu_mouse_enabled())));
            acc += f64::from(black_box(mouse_sensitivity()));
            acc += f64::from(u8::from(black_box(mouse_invert_y())));
        }
        black_box(acc);
        let d1 = t0.elapsed();

        // 2. 4-thread contended scalar getters (4 threads x 250,000 x 4 calls).
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut local = 0.0f64;
                    for _ in 0..n1 {
                        local += f64::from(u8::from(black_box(native_mouse_enabled())));
                        local += f64::from(u8::from(black_box(menu_mouse_enabled())));
                        local += f64::from(black_box(mouse_sensitivity()));
                        local += f64::from(u8::from(black_box(mouse_invert_y())));
                    }
                    black_box(local);
                });
            }
        });
        let d2 = t0.elapsed();

        // 3. Captured-gameplay WM_MOUSEMOVE path (200,000 events).
        let n3 = 200_000u64;
        let t0 = Instant::now();
        for i in 0..n3 {
            on_ui_mouse_move(
                std::ptr::null_mut(),
                (i & 0x3ff) as i32,
                ((i >> 4) & 0x3ff) as i32,
                Some((3840, 2160)),
            );
        }
        let d3 = t0.elapsed();

        // 4. Captured-gameplay UI screen guard path (200,000 calls).
        let t0 = Instant::now();
        let mut hits = 0u64;
        for _ in 0..n3 {
            let skip = mouse_captured()
                || !has_pending_menu_hover()
                || crate::settings::menu_open()
                || !menu_mouse_enabled()
                || crate::mousehook::is_map_active()
                || is_map_dragging()
                || cached_radial_wheel_active()
                || !crate::mousehook::is_menu_or_paused();
            if !skip {
                hits += 1;
            }
        }
        black_box(hits);
        let d4 = t0.elapsed();

        // 5. Captured-gameplay look_returned hot checks (200,000 calls).
        let t0 = Instant::now();
        let mut s_acc = 0.0f32;
        for _ in 0..n3 {
            if !cached_radial_wheel_active() && !right_stick_mouse_active() {
                s_acc += mouse_sensitivity() * if mouse_invert_y() { -1.0 } else { 1.0 };
            }
        }
        black_box(s_acc);
        let d5 = t0.elapsed();

        CAPTURED.store(false, Ordering::SeqCst);

        println!("=== MNK HOT-PATH BENCHMARK ===");
        println!(
            "1. 1-thread getters (1M calls):         {:8.2} ms ({:6.1} ns/call)",
            d1.as_secs_f64() * 1e3,
            d1.as_nanos() as f64 / (n1 * 4) as f64
        );
        println!(
            "2. 4-thread contended getters (4M):     {:8.2} ms ({:6.1} ns/call wall, {:6.1} ns/call/thread)",
            d2.as_secs_f64() * 1e3,
            d2.as_nanos() as f64 / (n1 * 16) as f64,
            d2.as_nanos() as f64 / (n1 * 4) as f64
        );
        println!(
            "3. Gameplay WM_MOUSEMOVE (200k):        {:8.2} ms ({:6.1} ns/event)",
            d3.as_secs_f64() * 1e3,
            d3.as_nanos() as f64 / n3 as f64
        );
        println!(
            "4. Gameplay UI guard (200k):            {:8.2} ms ({:6.1} ns/frame)",
            d4.as_secs_f64() * 1e3,
            d4.as_nanos() as f64 / n3 as f64
        );
        println!(
            "5. Gameplay look_returned (200k):       {:8.2} ms ({:6.1} ns/call)",
            d5.as_secs_f64() * 1e3,
            d5.as_nanos() as f64 / n3 as f64
        );
    }
}
