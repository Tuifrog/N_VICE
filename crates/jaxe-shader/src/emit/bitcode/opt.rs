//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//!
//! - [`INTEGER_V3`]: adjacent same-operation integer masks combine, and
//!   comparisons with swapped operands share a key when exactly equivalent.
//!   Mixed masks, same-direction shifts and provably narrow integer
//!   comparisons also simplify without changing floating-point operations.
//!
//! Which passes run is `emit::shader_opt()` (`JAXE_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Exact integer mask-chain folding and symmetric integer comparison keys.
/// The old mask (127) remains available for differential diagnostics.
pub const INTEGER_V3: u32 = 128;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | INTEGER_V3;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// Cumulative, relaxed counters; a concurrent sample is not a transaction.
/// Timings are summed worker time, not elapsed frame or GPU time.
#[derive(Debug, Clone, Copy, Default)]
pub struct OptimizerStats {
    pub modules: u64,
    pub ir_before: u64,
    pub ir_after: u64,
    pub rounds: u64,
    pub dominator_builds: u64,
    pub dominator_us: u64,
    pub merge_us: u64,
    pub prune_us: u64,
    pub dead_us: u64,
    pub total_us: u64,
    pub integer_rewrites: u64,
    pub execution_rewrites: u64,
    pub execution_modules: u64,
    pub scheduled_modules: u64,
    pub scheduled_instructions: u64,
    pub scheduled_distance: u64,
    pub schedule_us: u64,
}

static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

pub fn optimizer_stats() -> OptimizerStats {
    let [modules, ir_before, ir_after, rounds, dominator_builds, dominator_us,
        merge_us, prune_us, dead_us, total_us, integer_rewrites, execution_rewrites, execution_modules, scheduled_modules, scheduled_instructions, scheduled_distance, schedule_us] =
        STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
    OptimizerStats { modules, ir_before, ir_after, rounds, dominator_builds,
        dominator_us, merge_us, prune_us, dead_us, total_us, integer_rewrites, execution_rewrites, execution_modules, scheduled_modules, scheduled_instructions, scheduled_distance, schedule_us }
}

fn elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

/// Swap the operands of integer comparisons only. Float predicates and
/// unknown predicates retain their original operand order.
fn swapped_integer_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ | pred::NE => p,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => return None,
    })
}

fn combine_integer_masks(op: Bin, a: u64, b: u64) -> Option<u64> {
    Some(match op {
        Bin::And => a & b,
        Bin::Or => a | b,
        Bin::Xor => a ^ b,
        _ => return None,
    })
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    pub doubles: bool,
    pub double_extensions: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    pub shared_atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &mut [Option<V>], mut v: V) -> V {
    // Path halving: shorten only links that already exist. A terminal
    // instruction may acquire a replacement later; it remains reachable.
    while let V::Inst(i) = v {
        let Some(next) = repl[i as usize] else { break };
        if let V::Inst(j) = next && let Some(grand) = repl[j as usize] {
            repl[i as usize] = Some(grand);
            v = grand;
        } else {
            return next;
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let execution = super::super::execution_v4_hash(super::super::by_hash::current_hash());
        let schedule = super::super::execution_v5_hash(super::super::by_hash::current_hash());
        self.optimise_with_modes(passes, execution, schedule);
    }

    #[cfg(test)]
    fn optimise_with_execution(&mut self, passes: u32, execution: bool) {
        self.optimise_with_modes(passes, execution, false);
    }

    fn optimise_with_modes(&mut self, passes: u32, execution: bool, schedule: bool) {
        let mut execution_rewrites = 0u64;
        let start = Instant::now();
        let before = self.instruction_count();
        let (mut rounds, mut builds, mut tree_us, mut merge_us, mut prune_us,
            mut dead_us, mut rewrites) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        if !self.blocks.is_empty() && passes & (FOLD | REUSE | FACTS | LOADS | FIXED | INTEGER_V3) != 0 {
            // Only prune can change the CFG. Keep the tree across merge-only
            // rounds; invalidate it immediately when a branch is removed.
            let mut tree = None;
            for _ in 0..4 {
                let current_tree = tree.get_or_insert_with(|| {
                    let now = Instant::now();
                    let result = self.dominator_tree();
                    tree_us += elapsed_us(now);
                    builds += 1;
                    result
                });
                rounds += 1;
                let now = Instant::now();
                let changed = self.merge(passes, current_tree, &mut rewrites, execution, &mut execution_rewrites);
                merge_us += elapsed_us(now);
                let now = Instant::now();
                let pruned = passes & FOLD != 0 && self.prune();
                prune_us += elapsed_us(now);
                if !changed && !pruned {
                    break;
                }
                if pruned {
                    tree = None;
                }
            }
        }
        if passes & DEAD != 0 {
            let now = Instant::now();
            self.drop_dead();
            dead_us = elapsed_us(now);
        }
        let (scheduled, distance, schedule_us) = if schedule && passes == ALL {
            let now = Instant::now();
            let (n, d) = self.schedule_short_lived();
            (n, d, elapsed_us(now))
        } else { (0, 0, 0) };
        let after = self.instruction_count();
        let total_us = elapsed_us(start);
        let values = [1, before, after, rounds, builds, tree_us, merge_us,
            prune_us, dead_us, total_us, rewrites, execution_rewrites, u64::from(execution),
            u64::from(schedule && passes == ALL), scheduled, distance, schedule_us];
        for (counter, value) in STATS.iter().zip(values) {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }

    /// Sink single-use i32 arithmetic inside a straight-line block, only
    /// if both operands already stay live at least to the consumer. Never
    /// cross memory, calls, waves, or barriers. Non-overlapping windows keep
    /// original use positions valid for subsequent candidates. This reduces
    /// IR value lifetime distance, not necessarily physical register usage.
    fn schedule_short_lived(&mut self) -> (u64, u64) {
        const WINDOW: usize = 16;
        // (number of uses, block of last use, position of last use).
        // PHI/terminator uses get a sentinel and cannot be consumers.
        let mut uses = vec![(0u32, usize::MAX, usize::MAX); self.insts.len()];
        let mut record = |v: V, b: usize, pos: usize| {
            if let V::Inst(i) = v {
                let entry = &mut uses[i as usize];
                entry.0 = entry.0.saturating_add(1);
                entry.1 = b;
                entry.2 = pos;
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.phis {
                for_each_operand(&self.insts[i as usize].op, |v| record(v, usize::MAX, usize::MAX));
            }
            for (pos, &i) in blk.body.iter().enumerate() {
                for_each_operand(&self.insts[i as usize].op, |v| record(v, b, pos));
            }
            if let Some(Term::CondBr(v, ..)) = blk.term { record(v, usize::MAX, usize::MAX); }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = md { record(*v, usize::MAX, usize::MAX); }
        }
        let (mut moved, mut distance) = (0u64, 0u64);
        for b in 0..self.blocks.len() {
            let mut pos = 0;
            while pos < self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos] as usize;
                let (count, consumer_block, to) = uses[i];
                if count != 1 || consumer_block != b || to <= pos + 1 || to - pos > WINDOW {
                    pos += 1;
                    continue;
                }
                let inst = &self.insts[i];
                let Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, a, c) = inst.op else {
                    pos += 1;
                    continue;
                };
                if self.int_bits(inst.ty) != Some(32) {
                    pos += 1;
                    continue;
                }
                let already_live = |v: V| match v {
                    V::Const(_) => true,
                    V::Inst(j) => {
                        let (_, block, last) = uses[j as usize];
                        block == b && last >= to && last != usize::MAX
                    }
                    _ => false,
                };
                if !already_live(a) || !already_live(c) || !self.blocks[b].body[pos+1..to].iter().all(|&j| {
                    matches!(self.insts[j as usize].op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..))
                }) {
                    pos += 1;
                    continue;
                }
                // All skipped definitions are independent of this value:
                // the only use is at `to`, which is not moved.
                self.blocks[b].body[pos..to].rotate_left(1);
                moved += 1;
                distance += (to - pos - 1) as u64;
                pos = to + 1;
            }
        }
        (moved, distance)
    }

    fn instruction_count(&self) -> u64 {
        self.blocks.iter().map(|b| (b.phis.len() + b.body.len()) as u64).sum()
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let (order, preds, idom) = self.analyze();
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        Bin::SDiv if y != 0 && (1..=64).contains(&bits) => {
                            // LLVM signed division of MIN by -1 is undefined
                            // at the operand width, not just at the host width.
                            if x == (1u64 << (bits - 1)) && y == all { return None; }
                            signed(bits, x).checked_div(signed(bits, y))? as u64
                        }
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if matches!(p, pred::EQ | pred::NE) {
                    let widened = if self.int_k(b).is_some_and(|k| k.1 == 0) { a }
                        else if self.int_k(a).is_some_and(|k| k.1 == 0) { b }
                        else { return None; };
                    if let V::Inst(z) = widened
                        && let Op::Cast(Cast::ZExt | Cast::SExt, x) = self.insts[z as usize].op
                        && self.type_of(x) == ty
                        && self.int_bits(ty) == Some(1)
                    {
                        if p == pred::NE { return Some(x); }
                        // x == false, with the original i1 value as operand.
                        let zero = self.bool(false);
                        self.insts[i as usize].op = Op::Cmp(pred::EQ, x, zero);
                        *changed = true;
                    }
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Collapse same-direction integer casts; and an
                        // unsigned extension followed by sign extension
                        // (the intermediate sign bit is known zero).
                        if let Some((inner, z)) = through {
                            let from_bits = self.int_bits(from)?;
                            let src_bits = self.int_bits(self.type_of(z))?;
                            let replacement = match (inner, op) {
                                (Cast::ZExt, Cast::ZExt | Cast::SExt) if src_bits < from_bits && from_bits < to => Some(Cast::ZExt),
                                (Cast::SExt, Cast::SExt) if src_bits < from_bits && from_bits < to => Some(Cast::SExt),
                                (Cast::Trunc, Cast::Trunc) if src_bits > from_bits && from_bits > to => Some(Cast::Trunc),
                                (Cast::ZExt | Cast::SExt, Cast::Trunc) if src_bits < from_bits && to < from_bits && to != src_bits => {
                                    Some(if to < src_bits { Cast::Trunc } else { inner })
                                }
                                _ => None,
                            };
                            if let Some(cast) = replacement {
                                self.insts[i as usize].op = Op::Cast(cast, z);
                                *changed = true;
                                return None;
                            }
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Exact fixed-width integer execution rewrites. Never crosses a load,
    /// changes a wave, or changes a floating-point expression. Shift counts
    /// are checked before folding; no signed division or undefined shifts.
    fn execution_rewrite(&mut self, i: u32) -> bool {
        let ty = self.insts[i as usize].ty;
        let Some(bits @ 1..=64) = self.int_bits(ty) else { return false };
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return false };
        let constant = |m: &Self, v: V| m.int_k(v).filter(|&(w, _)| w == bits).map(|(_, k)| k);
        // Unsigned division and remainder by powers of two, and integer
        // multiplication by powers of two, use a shift or mask instead.
        let (value, factor) = if op == Bin::Mul && constant(self, b).is_none() {
            (b, constant(self, a))
        } else { (a, constant(self, b)) };
        if let Some(k) = factor && k.is_power_of_two() && k > 1 {
            let amount = u64::from(k.trailing_zeros());
            if amount < u64::from(bits) {
                let replacement = match op {
                    Bin::UDiv => Some((Bin::LShr, amount)),
                    Bin::URem => Some((Bin::And, k - 1)),
                    Bin::Mul => Some((Bin::Shl, amount)),
                    _ => None,
                };
                if let Some((new_op, new_k)) = replacement {
                    let c = self.k(ty, bits, new_k);
                    self.insts[i as usize].op = Op::Bin(new_op, value, c);
                    return true;
                }
            }
        }
        // Equal opposite logical shifts discard exactly one end of the word.
        // The original definition remains if another user needs it.
        let Some(k) = constant(self, b).filter(|&k| k > 0 && k < u64::from(bits)) else { return false };
        let V::Inst(inner) = a else { return false };
        if self.insts[inner as usize].ty != ty { return false; }
        let Op::Bin(inner_op, x, count) = self.insts[inner as usize].op else { return false };
        if constant(self, count) != Some(k) { return false; }
        let keep = match (inner_op, op) {
            (Bin::Shl, Bin::LShr) => mask(bits) >> k,
            (Bin::LShr, Bin::Shl) => (mask(bits) << k) & mask(bits),
            _ => return false,
        };
        let c = self.k(ty, bits, keep);
        self.insts[i as usize].op = Op::Bin(Bin::And, x, c);
        true
    }

    /// Combine two consecutive same-op integer masks, without creating a
    /// new instruction. The inner instruction remains if another user needs it.
    /// No loads, wave operations or floating-point instructions are moved.
    fn fold_integer_chain(&mut self, i: u32) -> bool {
        let Op::Bin(op @ (Bin::And | Bin::Or | Bin::Xor), a, b) = self.insts[i as usize].op else {
            return false;
        };
        let ty = self.insts[i as usize].ty;
        let Some(bits @ 1..=64) = self.int_bits(ty) else { return false };
        let split = |m: &Self, a: V, b: V| -> Option<(V, u64)> {
            match (m.int_k(a), m.int_k(b)) {
                (None, Some((w, k))) if w == bits => Some((a, k)),
                (Some((w, k)), None) if w == bits => Some((b, k)),
                _ => None,
            }
        };
        let Some((V::Inst(inner), outer_mask)) = split(self, a, b) else { return false };
        let inner = &self.insts[inner as usize];
        if inner.ty != ty {
            return false;
        }
        let Op::Bin(inner_op, x, y) = inner.op else { return false };
        if inner_op != op {
            return false;
        }
        let Some((value, inner_mask)) = split(self, x, y) else { return false };
        let Some(mask) = combine_integer_masks(op, inner_mask, outer_mask) else { return false };
        let constant = self.k(ty, bits, mask);
        self.insts[i as usize].op = Op::Bin(op, value, constant);
        true
    }

    /// Combine adjacent wrapping integer offsets: (x +/- a) +/- b.
    /// The bitcode carries no overflow flags; arithmetic is modulo 2^width.
    /// Do not alter floats, constant-only expressions or a subtraction c - x.
    fn fold_add_chain(&mut self, i: u32) -> bool {
        let ty = self.insts[i as usize].ty;
        let Some(bits @ 1..=64) = self.int_bits(ty) else { return false };
        let offset = |m: &Self, op: Bin, a: V, b: V| -> Option<(V, u64)> {
            match (op, m.int_k(a), m.int_k(b)) {
                (Bin::Add, None, Some((w, k))) if w == bits => Some((a, k)),
                (Bin::Add, Some((w, k)), None) if w == bits => Some((b, k)),
                (Bin::Sub, None, Some((w, k))) if w == bits => Some((a, k.wrapping_neg())),
                _ => None,
            }
        };
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return false };
        let Some((V::Inst(inner), outer)) = offset(self, op, a, b) else { return false };
        if self.insts[inner as usize].ty != ty { return false; }
        let Op::Bin(op, a, b) = self.insts[inner as usize].op else { return false };
        let Some((base, inner)) = offset(self, op, a, b) else { return false };
        let k = self.k(ty, bits, inner.wrapping_add(outer));
        self.insts[i as usize].op = Op::Bin(Bin::Add, base, k);
        true
    }

    /// Compose two different constant bit operations if their truth table
    /// is expressible by a single AND, OR or XOR. No new SSA value needed.
    fn fold_mixed_masks(&mut self, i: u32) -> bool {
        let ty = self.insts[i as usize].ty;
        let Some(bits @ 1..=64) = self.int_bits(ty) else { return false };
        let split = |m: &Self, a: V, b: V| match (m.int_k(a), m.int_k(b)) {
            (None, Some((w, k))) if w == bits => Some((a, k)),
            (Some((w, k)), None) if w == bits => Some((b, k)),
            _ => None,
        };
        let Op::Bin(outer, a, b) = self.insts[i as usize].op else { return false };
        if !matches!(outer, Bin::And | Bin::Or | Bin::Xor) { return false; }
        let Some((V::Inst(j), b)) = split(self, a, b) else { return false };
        if self.insts[j as usize].ty != ty { return false; }
        let Op::Bin(inner, x, y) = self.insts[j as usize].op else { return false };
        if inner == outer || !matches!(inner, Bin::And | Bin::Or | Bin::Xor) { return false; }
        let Some((x, a)) = split(self, x, y) else { return false };
        let all = mask(bits);
        let zero = combine_integer_masks(outer, combine_integer_masks(inner, 0, a).unwrap(), b).unwrap();
        let one = combine_integer_masks(outer, combine_integer_masks(inner, all, a).unwrap(), b).unwrap();
        let (op, k) = if zero == 0 { (Bin::And, one) }
            else if one == all { (Bin::Or, zero) }
            else if zero ^ one == all { (Bin::Xor, zero) }
            else { return false };
        let c = self.k(ty, bits, k);
        self.insts[i as usize].op = Op::Bin(op, x, c);
        true
    }

    /// Same-direction constant shifts compose without introducing an
    /// out-of-range LLVM shift. Logical shifts that discard every bit
    /// become zero; an arithmetic shift keeps the original sign bit.
    fn fold_shift_chain(&mut self, i: u32) -> bool {
        let ty = self.insts[i as usize].ty;
        let Some(bits @ 1..=64) = self.int_bits(ty) else { return false };
        let Op::Bin(op @ (Bin::Shl | Bin::LShr | Bin::AShr), V::Inst(j), b) = self.insts[i as usize].op else { return false };
        if self.insts[j as usize].ty != ty { return false; }
        let Op::Bin(inner, x, a) = self.insts[j as usize].op else { return false };
        if inner != op { return false; }
        let (Some((wa, a)), Some((wb, b))) = (self.int_k(a), self.int_k(b)) else { return false };
        if wa != bits || wb != bits || a >= u64::from(bits) || b >= u64::from(bits) { return false; }
        let sum = a + b;
        let (op, count) = if sum < u64::from(bits) { (op, sum) }
            else if op == Bin::AShr { (op, u64::from(bits - 1)) }
            else { (Bin::And, 0) };
        let c = self.k(ty, bits, count);
        self.insts[i as usize].op = Op::Bin(op, x, c);
        true
    }

    /// Narrow comparisons of equally extended i32 values (or an exactly
    /// representable constant) to i32. Both extensions preserve unsigned
    /// ordering; sign extension preserves signed ordering; zero extension
    /// maps signed i64 comparisons to unsigned i32 comparisons.
    fn narrow_wide_compare(&mut self, i: u32) -> bool {
        let Op::Cmp(p, a, b) = self.insts[i as usize].op else { return false };
        if !(pred::EQ..=pred::SLE).contains(&p) || self.int_bits(self.type_of(a)) != Some(64)
            || self.type_of(a) != self.type_of(b) { return false; }
        let extension = |m: &Self, v: V| {
            let V::Inst(j) = v else { return None };
            let Op::Cast(c @ (Cast::ZExt | Cast::SExt), x) = m.insts[j as usize].op else { return None };
            (m.int_bits(m.type_of(x)) == Some(32)).then_some((c, x))
        };
        let fits = |c: Cast, k: u64| match c {
            Cast::ZExt => k == u64::from(k as u32),
            Cast::SExt => k == (k as u32 as i32 as i64) as u64,
            _ => false,
        };
        let (cast, a, b) = match (extension(self, a), extension(self, b)) {
            (Some((c, x)), Some((d, y))) if c == d => (c, x, y),
            (Some((c, x)), None) => {
                let Some((64, k)) = self.int_k(b) else { return false };
                if !fits(c, k) { return false; }
                (c, x, self.i32(k as u32))
            }
            (None, Some((c, y))) => {
                let Some((64, k)) = self.int_k(a) else { return false };
                if !fits(c, k) { return false; }
                (c, self.i32(k as u32), y)
            }
            _ => return false,
        };
        let p = if cast == Cast::ZExt { match p {
            pred::SGT => pred::IUGT, pred::SGE => pred::IUGE,
            pred::SLT => pred::IULT, pred::SLE => pred::IULE, _ => p,
        }} else { p };
        self.insts[i as usize].op = Op::Cmp(p, a, b);
        true
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    fn key(&self, i: u32, integer_v3: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if integer_v3 && b < a && let Some(swapped) = swapped_integer_pred(*p) {
                    Key::Cmp(swapped, *b, *a)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, tree: &Tree, rewrites: &mut u64, execution: bool, execution_rewrites: &mut u64) -> bool {
        let effects = self.effects();
        let integer_v3 = passes & INTEGER_V3 != 0;
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Keep only unresolved phi candidates, in the original dominator
        // order. The same substitutions become visible in the same order
        // within each sweep; resolved candidates never need another visit.
        if passes & FOLD != 0 {
            let mut pending: Vec<u32> = tree.order.iter()
                .flat_map(|&b| self.blocks[b].phis.iter().copied()).collect();
            let mut again = true;
            while again && !pending.is_empty() {
                again = false;
                pending.retain(|&p| {
                    if repl[p as usize].is_some() { return false; }
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        return false;
                    };
                    let mut one = None;
                    let mut same = true;
                    for &(v, _) in incoming {
                        let v = resolve(&mut repl, v);
                        if v == V::Inst(p) { continue; }
                        match one {
                            None => one = Some(v),
                            Some(o) if o == v => {}
                            Some(_) => same = false,
                        }
                    }
                    if let (true, Some(v)) = (same, one) {
                        repl[p as usize] = Some(v);
                        again = true;
                        changed = true;
                        false
                    } else { true }
                });
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&mut repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&mut repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.entry(key) {
                        Entry::Occupied(entry) => {
                            repl[p as usize] = Some(*entry.get());
                            changed = true;
                        }
                        Entry::Vacant(entry) => { entry.insert(V::Inst(p)); }
                    }
                }
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            body.retain(|&i| {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&mut repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    return false;
                }
                if execution && self.execution_rewrite(i) {
                    *execution_rewrites += 1;
                    changed = true;
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&mut repl, v));
                }
                if integer_v3 && (self.fold_integer_chain(i) || self.fold_add_chain(i)
                    || self.fold_mixed_masks(i) || self.fold_shift_chain(i)
                    || self.narrow_wide_compare(i)) {
                    *rewrites += 1;
                    changed = true;
                    // The inner definition may itself have used replacements.
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&mut repl, v));
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    return false;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                // Construct the instruction key only once even when a
                // fixed read is eligible for both scopes. Keep the original
                // lookup/insertion order and representatives.
                let local = passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes);
                if (unchanging || local) && let Some(key) = self.key(i, integer_v3) {
                    let mut key = Some(key);
                    if unchanging {
                        let global_key = if local { key.as_ref().expect("key").clone() } else { key.take().expect("key") };
                        match known.entry(global_key) {
                            Entry::Occupied(entry) => {
                                repl[i as usize] = Some(*entry.get());
                                changed = true;
                                return false;
                            }
                            Entry::Vacant(entry) => {
                                added.push(entry.key().clone());
                                entry.insert(V::Inst(i));
                            }
                        }
                    }
                    if local {
                        match read.entry(key.take().expect("local key")) {
                            Entry::Occupied(entry) => {
                                repl[i as usize] = Some(*entry.get());
                                changed = true;
                                return false;
                            }
                            Entry::Vacant(entry) => { entry.insert(V::Inst(i)); }
                        }
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                }
                true
            });
            self.blocks[b].body = body;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let next = known_bit(&facts, resolve(&mut repl, c));
                changed |= next != c;
                self.blocks[b].term = Some(Term::CondBr(next, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&mut repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&mut repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let double = |ty:Ty| self.types[ty.0 as usize]==TypeDef::Double;
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.doubles |= double(inst.ty);
                for_each_operand(&inst.op, |v| {u.int64 |= wide(self.type_of(v));u.doubles |= double(self.type_of(v));});
                if double(inst.ty) && matches!(&inst.op, Op::Bin(Bin::UDiv, ..)) {
                    u.double_extensions=true;
                }
                if matches!(&inst.op,Op::AtomicRmw(_,_,v)|Op::CmpXchg(_,v,_) if wide(self.type_of(*v))) {u.shared_atomic64=true;}
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name=="tertiary.f64" && args.first().and_then(|&v|self.int_k(v)).is_some_and(|(_,k)|k==47) {
                    u.double_extensions=true;
                }
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizer_tree_matches_emitter_analysis() {
        let mut m = Module::default();
        for _ in 0..5 { m.new_block(); }
        let cond = m.bool(true);
        m.terminate(0, Term::CondBr(cond, 1, 2));
        m.terminate(1, Term::Br(3));
        m.terminate(2, Term::Br(3));
        m.terminate(3, Term::Ret);
        m.terminate(4, Term::Ret);
        let (order, preds, _) = m.analyze();
        let tree = m.dominator_tree();
        assert_eq!(tree.order, order);
        assert_eq!(tree.preds, preds);
        assert_eq!(tree.children[0], vec![2, 1, 3]);
        assert!(tree.children[4].is_empty());
    }

    #[test]
    fn scheduling_sinks_only_when_operand_stays_live() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32);
        let input = m.global("input", ty, 3); let output = m.global("output", ty, 3);
        let x = m.load(b, input); let k = m.i32(7);
        let v = m.bin(b, Bin::And, x, k);
        let gap = m.bin(b, Bin::Add, x, k);
        let use_v = m.bin(b, Bin::Xor, v, x);
        m.store(b, output, gap); m.store(b, output, use_v); m.terminate(b, Term::Ret);
        assert_eq!(m.schedule_short_lived(), (1, 1));
        let ids = [x, gap, v, use_v].map(|v| match v { V::Inst(i) => i, _ => panic!() });
        assert_eq!(&m.blocks[b].body[..4], &ids);
    }
    #[test]
    fn scheduling_does_not_extend_operand_lifetime_or_cross_store() {
        for barrier in [false, true] {
            let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32);
            let input = m.global("input", ty, 3); let output = m.global("output", ty, 3);
            let x = m.load(b, input); let y = m.load(b, input); let k = m.i32(7);
            let v = m.bin(b, Bin::And, x, k);
            let gap = m.bin(b, Bin::Add, y, k);
            if barrier { m.store(b, output, gap); }
            let use_v = m.bin(b, Bin::Xor, v, if barrier { x } else { y });
            m.store(b, output, gap); m.store(b, output, use_v); m.terminate(b, Term::Ret);
            let before = m.blocks[b].body.clone();
            assert_eq!(m.schedule_short_lived(), (0, 0));
            assert_eq!(m.blocks[b].body, before);
        }
    }
    #[test]
    fn execution_power_of_two_and_shift_rewrites() {
        for (op, expected_op, expected_k) in [(Bin::UDiv, Bin::LShr, 3), (Bin::URem, Bin::And, 7), (Bin::Mul, Bin::Shl, 3)] {
            let mut m = Module::default();
            let b = m.new_block(); let ty = m.int(32);
            let input = m.global("input", ty, 3); let output = m.global("output", ty, 3);
            let x = m.load(b, input); let k = m.i32(8);
            let v = m.bin(b, op, x, k); m.store(b, output, v); m.terminate(b, Term::Ret);
            m.optimise_with_execution(ALL, true);
            let V::Inst(i) = v else { panic!() };
            let Op::Bin(actual, a, c) = m.insts[i as usize].op else { panic!() };
            assert_eq!((actual, a, m.int_k(c)), (expected_op, x, Some((32, expected_k))));
        }
        for (first, second, expected) in [(Bin::Shl, Bin::LShr, 0x1fff_ffff), (Bin::LShr, Bin::Shl, 0xffff_fff8)] {
            let mut m = Module::default();
            let b = m.new_block(); let ty = m.int(32);
            let input = m.global("input", ty, 3); let output = m.global("output", ty, 3);
            let x = m.load(b, input); let k = m.i32(3);
            let a = m.bin(b, first, x, k); let v = m.bin(b, second, a, k);
            m.store(b, output, v); m.terminate(b, Term::Ret);
            m.optimise_with_execution(ALL, true);
            let V::Inst(i) = v else { panic!() };
            let Op::Bin(actual, a, c) = m.insts[i as usize].op else { panic!() };
            assert_eq!((actual, a, m.int_k(c)), (Bin::And, x, Some((32, expected))));
            assert_eq!(m.instruction_count(), 3);
        }
    }

    #[test]
    fn execution_disabled_keeps_unsigned_division() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32);
        let input = m.global("input", ty, 3); let output = m.global("output", ty, 3);
        let x = m.load(b, input); let k = m.i32(8); let v = m.bin(b, Bin::UDiv, x, k);
        m.store(b, output, v); m.terminate(b, Term::Ret);
        m.optimise_with_execution(ALL, false);
        let V::Inst(i) = v else { panic!() };
        assert!(matches!(m.insts[i as usize].op, Op::Bin(Bin::UDiv, _, _)));
    }

    #[test]
    fn compressed_replacements_follow_later_links() {
        let mut links = vec![Some(V::Inst(1)), Some(V::Inst(2)), None, None];
        assert_eq!(resolve(&mut links, V::Inst(0)), V::Inst(2));
        assert_eq!(links[0], Some(V::Inst(2)));
        assert_eq!(links[2], None);
        links[2] = Some(V::Inst(3));
        assert_eq!(resolve(&mut links, V::Inst(0)), V::Inst(3));
        links[3] = Some(V::Const(42));
        assert_eq!(resolve(&mut links, V::Inst(1)), V::Const(42));
        assert_eq!(resolve(&mut links, V::Inst(0)), V::Const(42));
    }

    #[test]
    fn compressed_replacements_match_reference_on_growing_forests() {
        fn reference(links: &[Option<V>], mut v: V) -> V {
            while let V::Inst(i) = v {
                match links[i as usize] { Some(r) => v = r, None => break }
            }
            v
        }
        let mut seed = 0x12345678u32;
        for _ in 0..32 {
            let mut original = vec![None; 128];
            let mut compressed = original.clone();
            for i in 0..128 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = if i == 127 || seed % 5 == 0 { V::Const(seed) }
                    else { V::Inst(i as u32 + 1 + seed % (127 - i as u32)) };
                original[i] = Some(value);
                compressed[i] = Some(value);
                for j in 0..128 {
                    let v = V::Inst(j);
                    assert_eq!(resolve(&mut compressed, v), reference(&original, v));
                }
            }
        }
    }

    #[test]
    fn masks_exhaustive_four_bits() {
        for x in 0..16u64 {
            for a in 0..16u64 {
                for b in 0..16u64 {
                    assert_eq!((x & a) & b, x & combine_integer_masks(Bin::And, a, b).unwrap());
                    assert_eq!((x | a) | b, x | combine_integer_masks(Bin::Or, a, b).unwrap());
                    assert_eq!((x ^ a) ^ b, x ^ combine_integer_masks(Bin::Xor, a, b).unwrap());
                }
            }
        }
    }

    fn mask_module(op: Bin, keep_inner: bool) -> (Module, V, V) {
        let mut m = Module::default();
        let block = m.new_block();
        let ty = m.int(32);
        let input = m.global("input", ty, 3);
        let output = m.global("output", ty, 3);
        let x = m.load(block, input);
        let a = m.i32(0xff00);
        let b = m.i32(0x0ff0);
        let inner = m.bin(block, op, x, a);
        let outer = m.bin(block, op, b, inner);
        if keep_inner {
            m.store(block, output, inner);
        }
        m.store(block, output, outer);
        m.terminate(block, Term::Ret);
        (m, x, outer)
    }

    #[test]
    fn mask_chains_reduce_ir_and_keep_shared_inner() {
        for (op, expected) in [(Bin::And, 0x0f00), (Bin::Or, 0xfff0), (Bin::Xor, 0xf0f0)] {
            for keep_inner in [false, true] {
                let (mut old, _, _) = mask_module(op, keep_inner);
                let (mut new, x, outer) = mask_module(op, keep_inner);
                old.optimise(ALL & !INTEGER_V3);
                new.optimise(ALL);
                assert_eq!(new.instruction_count(), old.instruction_count() - u64::from(!keep_inner));
                let V::Inst(i) = outer else { panic!() };
                let Op::Bin(actual, v, c) = new.insts[i as usize].op else { panic!() };
                assert_eq!(actual, op);
                assert_eq!(v, x);
                assert_eq!(new.int_k(c), Some((32, expected)));
            }
        }
    }

    #[test]
    fn comparison_keys_only_normalise_equivalent_integer_predicates() {
        let mut m = Module::default();
        let block = m.new_block();
        let ty = m.int(32);
        let x_ptr = m.global("x", ty, 3);
        let y_ptr = m.global("y", ty, 3);
        let x = m.load(block, x_ptr);
        let y = m.load(block, y_ptr);
        for p in pred::EQ..=pred::SLE {
            let a = m.cmp(block, p, x, y);
            let b = m.cmp(block, swapped_integer_pred(p).unwrap(), y, x);
            let (V::Inst(a), V::Inst(b)) = (a, b) else { panic!() };
            assert_ne!(m.key(a, false), m.key(b, false));
            assert_eq!(m.key(a, true), m.key(b, true));
            assert_eq!(swapped_integer_pred(swapped_integer_pred(p).unwrap()), Some(p));
        }
        let ft = m.float();
        let xf = m.cast(block, Cast::Bitcast, x, ft);
        let yf = m.cast(block, Cast::Bitcast, y, ft);
        let a = m.cmp(block, pred::OGT, xf, yf);
        let b = m.cmp(block, pred::OLT, yf, xf);
        let (V::Inst(a), V::Inst(b)) = (a, b) else { panic!() };
        assert_ne!(m.key(a, true), m.key(b, true));
    }

    #[test]
    fn reversed_integer_comparison_reuses_dominating_value() {
        let mut m = Module::default();
        let block = m.new_block();
        let ty = m.int(32);
        let ptr = m.global("x", ty, 3);
        let x = m.load(block, ptr);
        let k = m.i32(5);
        let bt = m.int(1);
        let output = m.global("output", bt, 3);
        let a = m.cmp(block, pred::IULT, x, k);
        m.store(block, output, a);
        let b = m.cmp(block, pred::IUGT, k, x);
        m.store(block, output, b);
        m.terminate(block, Term::Ret);
        m.optimise(ALL);
        let stores: Vec<V> = m.blocks[block].body.iter().filter_map(|&i| {
            match m.insts[i as usize].op {
                Op::Store(_, v) => Some(v),
                _ => None,
            }
        }).collect();
        assert_eq!(stores, vec![a, a]);
        assert_eq!(m.instruction_count(), 4);
    }

    #[test]
    fn nte2_merge_phi_chain_preserves_representative() {
        let mut m = Module::default();
        let entry=m.new_block();
        let left=m.new_block();
        let right=m.new_block();
        let join=m.new_block();
        let ty=m.int(32);
        let ptr=m.global("out",ty,3);
        let cond=m.bool(true);
        m.terminate(entry,Term::CondBr(cond,left,right));
        m.terminate(left,Term::Br(join));
        m.terminate(right,Term::Br(join));
        let v=m.i32(99);
        let a=m.phi(join,ty);
        m.set_phi(a,vec![(v,left),(v,right)]);
        m.store(join,ptr,a);
        m.terminate(join,Term::Ret);
        m.optimise(ALL);
        assert!(m.blocks[join].phis.is_empty());
        let i=m.blocks[join].body[0] as usize;
        assert!(matches!(m.insts[i].op,Op::Store(p,x) if p==ptr && x==v));
    }

    #[test]
    fn pruned_cfg_is_rebuilt_before_next_round() {
        let mut m = Module::default();
        let entry = m.new_block();
        let yes = m.new_block();
        let no = m.new_block();
        let join = m.new_block();
        let cond = m.bool(true);
        m.terminate(entry, Term::CondBr(cond, yes, no));
        m.terminate(yes, Term::Br(join));
        m.terminate(no, Term::Br(join));
        let ty = m.int(32);
        let a = m.i32(123);
        let b = m.i32(456);
        let phi = m.phi(join, ty);
        m.set_phi(phi, vec![(a, yes), (b, no)]);
        let output = m.global("output", ty, 3);
        m.store(join, output, phi);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert!(matches!(m.term(entry), Some(Term::Br(t)) if t == yes));
        assert!(m.blocks[join].phis.is_empty());
        let i = m.blocks[join].body[0] as usize;
        assert!(matches!(m.insts[i].op, Op::Store(p, v) if p == output && v == a));
    }
}

#[cfg(test)]
mod nte2_exact_integer_tests {
    use super::*;
    #[test]
    fn signed_division_folds_only_defined_results() {
        for bits in [1u32, 8, 16, 32, 64] {
            let mut m = Module::default(); let b = m.new_block(); let ty = m.int(bits);
            let lo = -(1i128 << (bits-1)); let hi = (1i128 << (bits-1))-1;
            for x in [lo, hi, 0, -1] {
                for y in [lo, hi, 0, -1] {
                    let a = m.int_const(ty,x as i64); let c = m.int_const(ty,y as i64);
                    let V::Inst(i) = m.bin(b,Bin::SDiv,a,c) else { panic!() };
                    let result = m.simplify(i,&mut false);
                    if y==0 || (x==lo && y == -1) { assert_eq!(result,None); }
                    else { assert_eq!(result.and_then(|v|m.int_k(v)),Some((bits, (x/y) as u64 & mask(bits)))); }
                }
            }
        }
    }
    #[test]
    fn widened_boolean_zero_compare_handles_both_operand_orders() {
        for cast in [Cast::ZExt,Cast::SExt] { for reverse in [false,true] {
            let mut m=Module::default(); let b=m.new_block(); let ty=m.int(32);
            let ptr=m.global("input",ty,3); let x=m.load(b,ptr); let zero=m.i32(0);
            let bit=m.cmp(b,pred::NE,x,zero);
            let wide=m.cast(b,cast,bit,ty);
            let (a,c)=if reverse {(zero,wide)} else {(wide,zero)};
            let V::Inst(ne)=m.cmp(b,pred::NE,a,c) else {panic!()};
            assert_eq!(m.simplify(ne,&mut false),Some(bit));
            let V::Inst(eq)=m.cmp(b,pred::EQ,a,c) else {panic!()};
            let mut changed=false;
            assert_eq!(m.simplify(eq,&mut changed),None); assert!(changed);
            assert!(matches!(m.insts[eq as usize].op,Op::Cmp(pred::EQ,v,k) if v==bit && m.int_k(k)==Some((1,0))));
        }}
    }
}

#[cfg(test)]
mod nte2_cast_chain_tests {
    use super::*;
    #[test]
    fn mixed_width_casts_preserve_defined_integer_bits() {
        for (src, mid, dst, first, second, expected) in [
            (8,16,32,Cast::ZExt,Cast::SExt,Cast::ZExt),
            (8,16,32,Cast::SExt,Cast::SExt,Cast::SExt),
            (64,32,8,Cast::Trunc,Cast::Trunc,Cast::Trunc),
            (16,64,8,Cast::SExt,Cast::Trunc,Cast::Trunc),
            (8,64,32,Cast::SExt,Cast::Trunc,Cast::SExt),
            (8,64,32,Cast::ZExt,Cast::Trunc,Cast::ZExt),
        ] {
            let mut m=Module::default(); let b=m.new_block();
            let (a,t,d)=(m.int(src),m.int(mid),m.int(dst));
            let p=m.global("input",a,3); let x=m.load(b,p);
            let y=m.cast(b,first,x,t);
            let V::Inst(i)=m.cast(b,second,y,d) else {panic!()};
            let mut changed=false;
            assert_eq!(m.simplify(i,&mut changed),None); assert!(changed);
            assert!(matches!(m.insts[i as usize].op,Op::Cast(c,v) if c==expected && v==x));
        }
    }
}

#[cfg(test)]
mod nte2_add_chain_tests {
    use super::*;
    #[test]
    fn wrapping_offset_chains_preserve_every_bit() {
        for bits in [1u32, 8, 16, 32, 64] {
            for first in [Bin::Add, Bin::Sub] { for second in [Bin::Add, Bin::Sub] {
                for a in [0u64, 1, 127, u64::MAX] { for b in [0u64, 1, 128, u64::MAX] {
                    let mut m = Module::default(); let entry = m.new_block(); let ty = m.int(bits);
                    let ptr = m.global("input", ty, 3); let x = m.load(entry, ptr);
                    let ca = m.k(ty, bits, a); let cb = m.k(ty, bits, b);
                    let y = m.bin(entry, first, x, ca);
                    let V::Inst(i) = m.bin(entry, second, y, cb) else { panic!() };
                    assert!(m.fold_add_chain(i));
                    let Op::Bin(Bin::Add, base, k) = m.insts[i as usize].op else { panic!() };
                    assert_eq!(base, x);
                    let (_, k) = m.int_k(k).unwrap();
                    for v in [0u64, 1, 255, 1u64 << 63, u64::MAX] {
                        let apply = |op, x: u64, y: u64| if op == Bin::Add { x.wrapping_add(y) } else { x.wrapping_sub(y) };
                        assert_eq!(v.wrapping_add(k) & mask(bits), apply(second, apply(first, v, a), b) & mask(bits));
                    }
                }}
            }}
        }
    }
    #[test]
    fn floating_and_reversed_subtractions_are_not_rewritten() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.float();
        let p = m.global("float", ty, 3); let x = m.load(b, p); let c = m.f32(1f32.to_bits());
        let a = m.bin(b, Bin::Add, x, c);
        let V::Inst(i) = m.bin(b, Bin::Add, a, c) else { panic!() };
        assert!(!m.fold_add_chain(i));
        let ty = m.int(32); let p = m.global("integer", ty, 3); let x = m.load(b, p); let c = m.i32(9);
        let a = m.bin(b, Bin::Sub, c, x);
        let V::Inst(i) = m.bin(b, Bin::Add, a, c) else { panic!() };
        assert!(!m.fold_add_chain(i));
    }
}

#[cfg(test)]
mod nte2_p73_optimizer_tests {
    use super::*;

    fn id(v: V) -> u32 { let V::Inst(i) = v else { panic!() }; i }
    fn eval(op: Bin, x: u64, k: u64, bits: u32) -> u64 {
        (match op {
            Bin::And => x & k, Bin::Or => x | k, Bin::Xor => x ^ k,
            Bin::Shl => x << k, Bin::LShr => x >> k,
            Bin::AShr => (signed(bits, x) >> k) as u64,
            _ => panic!(),
        }) & mask(bits)
    }

    #[test]
    fn mixed_masks_exhaustive_four_bits() {
        for first in [Bin::And, Bin::Or, Bin::Xor] {
            for second in [Bin::And, Bin::Or, Bin::Xor] {
                if first == second { continue; }
                for a in 0..16 { for b in 0..16 {
                    let mut m = Module::default(); let entry = m.new_block(); let ty = m.int(4);
                    let ptr = m.global("input", ty, 3); let x = m.load(entry, ptr);
                    let ca = m.k(ty, 4, a); let cb = m.k(ty, 4, b);
                    let inner = m.bin(entry, first, ca, x);
                    let i = id(m.bin(entry, second, inner, cb));
                    if m.fold_mixed_masks(i) {
                        let Op::Bin(op, base, k) = m.insts[i as usize].op else { panic!() };
                        assert_eq!(base, x);
                        let (_, k) = m.int_k(k).unwrap();
                        for v in 0..16 { assert_eq!(eval(op, v, k, 4), eval(second, eval(first, v, a, 4), b, 4)); }
                    } else {
                        // No single constant bitwise operation can represent this case.
                        let f0 = eval(second, eval(first, 0, a, 4), b, 4);
                        let f1 = eval(second, eval(first, 15, a, 4), b, 4);
                        assert!(f0 != 0 && f1 != 15 && f0 ^ f1 != 15);
                    }
                }}
            }
        }
    }

    #[test]
    fn shift_chains_all_counts_and_widths() {
        for bits in [1u32, 8, 16, 32, 64] {
            let all = mask(bits);
            for op in [Bin::Shl, Bin::LShr, Bin::AShr] {
                for a in 0..u64::from(bits) { for b in 0..u64::from(bits) {
                    let mut m = Module::default(); let entry = m.new_block(); let ty = m.int(bits);
                    let ptr = m.global("input", ty, 3); let x = m.load(entry, ptr);
                    let ca = m.k(ty, bits, a); let cb = m.k(ty, bits, b);
                    let inner = m.bin(entry, op, x, ca);
                    let i = id(m.bin(entry, op, inner, cb));
                    assert!(m.fold_shift_chain(i));
                    let Op::Bin(new, base, k) = m.insts[i as usize].op else { panic!() };
                    assert_eq!(base, x);
                    let (_, k) = m.int_k(k).unwrap();
                    assert!(k < u64::from(bits));
                    for v in [0, 1, all >> 1, 1u64 << (bits-1), all, 0xaaaa_aaaa_aaaa_aaaa & all] {
                        assert_eq!(eval(new, v, k, bits), eval(op, eval(op, v, a, bits), b, bits));
                    }
                }}
            }
        }
    }

    #[test]
    fn invalid_shifts_and_float_paths_remain_unchanged() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32);
        let ptr = m.global("input", ty, 3); let x = m.load(b, ptr);
        let invalid = m.i32(32); let one = m.i32(1);
        let y = m.bin(b, Bin::Shl, x, invalid);
        let i = id(m.bin(b, Bin::Shl, y, one));
        assert!(!m.fold_shift_chain(i));
        let ft = m.float(); let fp = m.global("float", ft, 3); let x = m.load(b, fp);
        let k = m.f32(1f32.to_bits()); let y = m.bin(b, Bin::Add, x, k);
        let i = id(m.bin(b, Bin::Add, y, k));
        assert!(!m.fold_shift_chain(i)); assert!(!m.fold_mixed_masks(i));
        assert!(!m.narrow_wide_compare(i));
    }

    fn cmp(p: u8, a: u64, b: u64, bits: u32) -> bool {
        match p {
            pred::EQ => a == b, pred::NE => a != b,
            pred::IUGT => a > b, pred::IUGE => a >= b,
            pred::IULT => a < b, pred::IULE => a <= b,
            pred::SGT => signed(bits,a) > signed(bits,b), pred::SGE => signed(bits,a) >= signed(bits,b),
            pred::SLT => signed(bits,a) < signed(bits,b), pred::SLE => signed(bits,a) <= signed(bits,b),
            _ => panic!(),
        }
    }
    fn extend(c: Cast, v: u32) -> u64 {
        if c == Cast::ZExt { u64::from(v) } else { (v as i32 as i64) as u64 }
    }

    #[test]
    fn wide_comparisons_all_predicates_and_operand_forms() {
        let values = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
        for cast in [Cast::ZExt, Cast::SExt] { for p in pred::EQ..=pred::SLE {
            for form in 0..3 { for k in values {
                let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32); let wide = m.int(64);
                let ptr = m.global("input", ty, 3); let x = m.load(b, ptr); let y = m.load(b, ptr);
                let a = m.cast(b, cast, x, wide); let c = m.cast(b, cast, y, wide);
                let constant = m.k(wide, 64, extend(cast,k));
                let (a,c) = match form { 0 => (a,c), 1 => (a,constant), _ => (constant,c) };
                let i = id(m.cmp(b,p,a,c)); assert!(m.narrow_wide_compare(i));
                let Op::Cmp(q,a,c) = m.insts[i as usize].op else { panic!() };
                assert_eq!(m.type_of(a),ty); assert_eq!(m.type_of(c),ty);
                for v in values { for w in values {
                    let (left,right) = match form { 0 => (v,w), 1 => (v,k), _ => (k,w) };
                    assert_eq!(cmp(p,extend(cast,left),extend(cast,right),64),cmp(q,u64::from(left),u64::from(right),32));
                }}
            }}
        }}
    }

    #[test]
    fn wide_compare_rejects_mixed_extensions_and_out_of_range_constants() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32); let wide = m.int(64);
        let ptr = m.global("input",ty,3); let x = m.load(b,ptr);
        let a = m.cast(b,Cast::ZExt,x,wide); let c = m.cast(b,Cast::SExt,x,wide);
        let k = m.k(wide,64,1u64<<32);
        for (left,right) in [(a,c),(a,k),(k,c)] {
            let i = id(m.cmp(b,pred::EQ,left,right)); assert!(!m.narrow_wide_compare(i));
        }
    }

    #[test]
    fn production_pass_removes_widening_and_preserves_shared_definition() {
        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32); let wide = m.int(64); let bit = m.int(1);
        let input = m.global("input",ty,3); let output = m.global("output",bit,3);
        let x = m.load(b,input); let y = m.cast(b,Cast::ZExt,x,wide);
        let k = m.k(wide,64,0x8000_0000); let compare = m.cmp(b,pred::SGE,y,k);
        m.store(b,output,compare); m.terminate(b,Term::Ret);
        m.optimise_with_execution(ALL,false);
        assert_eq!(m.instruction_count(),3);
        assert!(!m.blocks[b].body.contains(&id(y)));
        assert!(matches!(m.insts[id(compare) as usize].op,Op::Cmp(pred::IUGE,v,c) if v==x && m.int_k(c)==Some((32,0x8000_0000))));
        assert!(!m.usage().int64);

        let mut m = Module::default(); let b = m.new_block(); let ty = m.int(32);
        let input = m.global("input",ty,3); let output = m.global("output",ty,3);
        let x = m.load(b,input); let a = m.i32(1); let c = m.i32(3);
        let y = m.bin(b,Bin::Shl,x,a); let z = m.bin(b,Bin::Shl,y,c);
        m.store(b,output,y); m.store(b,output,z); m.terminate(b,Term::Ret);
        m.optimise_with_execution(ALL,false);
        assert!(m.blocks[b].body.contains(&id(y)));
        assert!(matches!(m.insts[id(z) as usize].op,Op::Bin(Bin::Shl,v,k) if v==x && m.int_k(k)==Some((32,4))));
    }
}
