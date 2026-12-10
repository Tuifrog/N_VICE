//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//! OPT may retire non-current, completed arenas after an idle grace period;
//! slot indices never move while a queued piece may refer to them.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). Arena slots are stable: one made by a
//! thread that another thread's arena overtook meanwhile is a spare.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

// Generic upload allocator policy. No changes to resource contents or fences.
pub(crate) fn opt_unified_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = !matches!(std::env::var("JAXE_OPT_UNIFIED_MEMORY").as_deref(), Ok("0"));
        tracing::info!(enabled, "JAXE_OPT_UNIFIED_POLICY");
        enabled
    })
}
static REWINDS: AtomicU64 = AtomicU64::new(0);
static AVOIDED_INSTALLS: AtomicU64 = AtomicU64::new(0);
static INSTALLED: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);
const OPT_IDLE_AGE: Duration = Duration::from_secs(30);

pub(crate) fn opt_staging_trim_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = opt_unified_enabled()
            && !matches!(std::env::var("JAXE_OPT_STAGING_TRIM").as_deref(), Ok("0"));
        tracing::info!(enabled, idle_seconds = OPT_IDLE_AGE.as_secs(), "JAXE_OPT_STAGING_POLICY");
        enabled
    })
}

/// Installed and removed arena capacities, not physical resident bytes.
pub(crate) fn opt_trim_stats() -> [u64; 2] {
    let trimmed = TRIMMED.load(Relaxed);
    let installed = INSTALLED.load(Relaxed);
    [trimmed.saturating_mul(ARENA), installed.saturating_sub(trimmed).saturating_mul(ARENA)]
}

fn trim_eligible(current: bool, waiting: u32, sent_in: u64, finished: u64, idle_age: Option<Duration>) -> bool {
    !current && reusable(waiting, sent_in, finished)
        && idle_age.is_some_and(|age| age >= OPT_IDLE_AGE)
}
pub(crate) fn opt_stats() -> [u64; 3] {
    [REWINDS.load(Relaxed), AVOIDED_INSTALLS.load(Relaxed), INSTALLED.load(Relaxed)]
}

fn reusable(waiting: u32, sent_in: u64, finished: u64) -> bool {
    waiting == 0 && sent_in <= finished
}


use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<Instant>,
}

/// A user's arenas.
pub(crate) struct Staging {
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].as_ref().expect("current arena is live").used + piece > ARENA) {
            let finished = crate::host::finished();
            let current = self.current;
            // Rewind even the current arena if its last submission completed.
            // The original scan explicitly excludes it, even when fully idle.
            if opt_unified_enabled() {
                if let Some(i) = current {
                    let a = self.arenas[i].as_mut().expect("current arena is live");
                    if reusable(a.waiting, a.sent_in, finished) {
                        a.used = 0;
                        REWINDS.fetch_add(1, Relaxed);
                        return Ok(self.cut_current(piece));
                    }
                }
            }
            let free = self
                .arenas
                .iter()
                .enumerate()
                .position(|(i, a)| Some(i) != current && a.as_ref().is_some_and(|a| reusable(a.waiting, a.sent_in, finished)));
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].as_mut().expect("selected live arena").used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let arena = Arena { buffer: made.buffer, data: made.data, used: 0, waiting: 0, sent_in: 0, idle_since: None };
        let index = if let Some(i) = self.arenas.iter().position(Option::is_none) {
            self.arenas[i] = Some(arena);
            i
        } else {
            self.arenas.push(Some(arena));
            self.arenas.len() - 1
        };
        INSTALLED.fetch_add(1, Relaxed);
        let piece = len.max(1).next_multiple_of(16);
        if self.current.is_none_or(|i| self.arenas[i].as_ref().expect("current arena is live").used + piece > ARENA) {
            self.current = Some(index);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        // Another thread may have freed room while Want::make was running
        // outside the lock. Prefer that room; keep the unused Made in the
        // caller's Option, so its driver object is dropped OUTSIDE the lock.
        if opt_unified_enabled() && len <= ARENA_PIECE_MOST
            && made.as_ref().is_some_and(|m| !m.own)
        {
            if let Ok(piece) = self.cut(len) {
                AVOIDED_INSTALLS.fetch_add(1, Relaxed);
                return Ok(piece);
            }
        }
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().expect("current arena is live");
        a.idle_since = None;
        let at = a.used;
        a.used += piece;
        a.waiting += 1;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// Observe idle non-current slots under the owner's lock. Remove at
    /// most one completed arena per maintenance call, preserving indices.
    /// Caller releases the returned resource AFTER dropping the owner lock.
    pub(crate) fn opt_trim_idle(&mut self, finished: u64, now: Instant) -> Option<ID3D12Resource> {
        let mut candidate = None;
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            let Some(a) = slot.as_mut() else { continue };
            let current = self.current == Some(i);
            if current || !reusable(a.waiting, a.sent_in, finished) {
                a.idle_since = None;
                continue;
            }
            let since = *a.idle_since.get_or_insert(now);
            if candidate.is_none() && trim_eligible(current, a.waiting, a.sent_in, finished,
                Some(now.saturating_duration_since(since))) {
                candidate = Some(i);
            }
        }
        let a = self.arenas[candidate?].take()?;
        TRIMMED.fetch_add(1, Relaxed);
        Some(a.buffer)
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let a = self.arenas[i].as_mut().expect("queued arena is live");
            a.idle_since = None;
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
        }
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod opt_unified_tests {
    use super::reusable;
    #[test]
    fn only_completed_and_unqueued_arenas_can_rewind() {
        assert!(reusable(0, 7, 7));
        assert!(reusable(0, 7, 8));
        assert!(!reusable(1, 7, 8));
        assert!(!reusable(0, 8, 7));
        assert!(!reusable(1, 8, 7));
    }
}

#[cfg(test)]
mod opt_gpu_only_tests {
    use super::{trim_eligible, OPT_IDLE_AGE};
    use std::time::Duration;

    #[test]
    fn reclaim_only_noncurrent_completed_unqueued_and_aged() {
        for current in [false, true] {
            for waiting in [0, 1, u32::MAX] {
                for sent in [0, 7, 8, u64::MAX] {
                    for age in [None, Some(Duration::ZERO), Some(OPT_IDLE_AGE - Duration::from_secs(1)), Some(OPT_IDLE_AGE)] {
                        let expected = !current && waiting == 0 && sent <= 7 && age == Some(OPT_IDLE_AGE);
                        assert_eq!(trim_eligible(current, waiting, sent, 7, age), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn hole_reuse_does_not_shift_other_slots() {
        let mut slots = vec![Some(10), Some(20), Some(30)];
        assert_eq!(slots[1].take(), Some(20));
        assert_eq!(slots[2], Some(30));
        let free = slots.iter().position(Option::is_none).unwrap();
        slots[free] = Some(40);
        assert_eq!(slots, vec![Some(10), Some(40), Some(30)]);
    }
}
