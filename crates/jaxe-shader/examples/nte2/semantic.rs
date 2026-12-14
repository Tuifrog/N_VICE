//! Experimental lossless SSA index with conservative typed scalar expressions.
//! All other definitions remain opaque, and the original Program is retained
//! by the caller. This is not a replacement for the production lowering IR.

use std::collections::BTreeMap;
use jaxe_shader::{gfx10::{Fields, Operand}, ir::{Inst, Program, Reg, Value}};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind { ScalarWord, Condition, LaneWord, SpecialWord }

impl Kind {
    fn of(reg: Reg) -> Self {
        match reg {
            Reg::S(0..=105) => Self::ScalarWord,
            Reg::Scc => Self::Condition,
            Reg::V(_) => Self::LaneWord,
            Reg::S(_) => Self::SpecialWord,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arg { Value(Value), Immediate(u32) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op { And, Or, Xor, Shl, Shr }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Input,
    Phi(Vec<Value>),
    Opaque(Vec<Value>),
    Constant(u32),
    Move(Arg),
    Not(Arg),
    Binary(Op, Arg, Arg),
    NonZero(Value),
}

impl Expr {
    pub fn for_each_input(&self, mut f: impl FnMut(Value)) {
        let mut arg = |a: Arg| { if let Arg::Value(v) = a { f(v); } };
        match self {
            Self::Move(a) | Self::Not(a) => arg(*a),
            Self::Binary(_, a, b) => { arg(*a); arg(*b); }
            Self::NonZero(v) => f(*v),
            Self::Phi(v) | Self::Opaque(v) => v.iter().copied().for_each(f),
            Self::Input | Self::Constant(_) => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Input(usize),
    Phi { block: usize, index: usize },
    Instruction { block: usize, index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub reg: Reg,
    pub kind: Kind,
    pub origin: Origin,
    pub expr: Expr,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Graph {
    pub nodes: BTreeMap<Value, Node>,
    pub instructions: usize,
    pub classified: usize,
}

impl Graph {
    fn insert(&mut self, v: Value, reg: Reg, origin: Origin, expr: Expr) -> Result<(), &'static str> {
        if v.0 == u32::MAX { return Err("undefined SSA definition"); }
        let node = Node { reg, kind: Kind::of(reg), origin, expr };
        if self.nodes.insert(v, node).is_some() { return Err("duplicate SSA definition"); }
        Ok(())
    }

    pub fn from_program(p: &Program) -> Result<Self, &'static str> {
        let mut g = Self::default();
        for (i, &(r, v)) in p.inputs.iter().enumerate() {
            g.insert(v, r, Origin::Input(i), Expr::Input)?;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                g.insert(phi.value, phi.reg, Origin::Phi { block: b, index: i },
                    Expr::Phi(phi.args.clone()))?;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                g.instructions += 1;
                let origin = Origin::Instruction { block: b, index: i };
                if let Some((dst, expr, condition)) = scalar(inst) {
                    g.classified += 1;
                    for &(r, v) in &inst.writes {
                        let expr = if r == Reg::Scc && condition {
                            Expr::NonZero(dst)
                        } else { expr.clone() };
                        g.insert(v, r, origin, expr)?;
                    }
                } else {
                    for &(r, v) in &inst.writes {
                        g.insert(v, r, origin,
                            Expr::Opaque(inst.reads.iter().map(|r| r.1).collect()))?;
                    }
                }
            }
        }
        Ok(g)
    }
}

fn operand(inst: &Inst, op: Operand) -> Option<Arg> {
    match op {
        Operand::Scalar { code: 0..=105, dwords: 1 } => {
            let Operand::Scalar { code, .. } = op else { return None };
            inst.read(Reg::S(code)).filter(|v| v.0 != u32::MAX).map(Arg::Value)
        }
        Operand::Literal(n) => Some(Arg::Immediate(n)),
        Operand::Const(c @ 128..=192) => Some(Arg::Immediate(u32::from(c - 128))),
        Operand::Const(c @ 193..=208) => Some(Arg::Immediate(0u32.wrapping_sub(u32::from(c - 192)))),
        _ => None, // No masks, special sources, parked registers or vector lanes.
    }
}

// Only exact bit operations on ordinary 32-bit scalar registers. Any
// unrecognised field, implicit read or write makes the whole instruction
// opaque. SCC is explicitly defined for bitwise/shift operations.
fn scalar(inst: &Inst) -> Option<(Value, Expr, bool)> {
    let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, imm: None } = &inst.fields
        else { return None };
    if *code > 105 { return None; }
    let dst = inst.write(Reg::S(*code))?;
    let args: Vec<Arg> = src.iter().copied().map(|a| operand(inst, a)).collect::<Option<_>>()?;
    if !inst.reads.iter().all(|(r, v)| matches!(r, Reg::S(0..=105))
        && args.contains(&Arg::Value(*v))) { return None; }
    let (expr, condition) = match (inst.name(), args.as_slice()) {
        ("s_mov_b32", [a]) => (Expr::Move(*a), false),
        ("s_not_b32", [a]) => (Expr::Not(*a), true),
        ("s_and_b32", [a,b]) => (Expr::Binary(Op::And,*a,*b), true),
        ("s_or_b32", [a,b]) => (Expr::Binary(Op::Or,*a,*b), true),
        ("s_xor_b32", [a,b]) => (Expr::Binary(Op::Xor,*a,*b), true),
        ("s_lshl_b32", [a,b]) => (Expr::Binary(Op::Shl,*a,*b), true),
        ("s_lshr_b32", [a,b]) => (Expr::Binary(Op::Shr,*a,*b), true),
        _ => return None,
    };
    if inst.writes.len() != 1 + usize::from(condition)
        || inst.writes.iter().any(|(r,_)| *r != Reg::S(*code) && *r != Reg::Scc)
        || inst.write(Reg::Scc).is_some() != condition { return None; }
    Some((dst, expr, condition))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_scalar_move_is_typed() {
        // s_mov_b32 s0, 7; s_endpgm (real GFX10 encoding).
        let bytes: Vec<u8> = [0xbe80_0387u32, 0xbf81_0000].iter()
            .flat_map(|w| w.to_le_bytes()).collect();
        let p = jaxe_shader::ir::build(&bytes, false, 1).unwrap();
        let graph = Graph::from_program(&p).unwrap();
        assert_eq!(graph.classified, 1);
        assert!(graph.nodes.values().any(|n| n.reg == Reg::S(0)
            && n.kind == Kind::ScalarWord && n.expr == Expr::Move(Arg::Immediate(7))));
    }

    #[test]
    fn decoded_special_register_stays_opaque() {
        // s_mov_b32 m0, 7; s_endpgm.
        let bytes: Vec<u8> = [0xbefc_0387u32, 0xbf81_0000].iter()
            .flat_map(|w| w.to_le_bytes()).collect();
        let p = jaxe_shader::ir::build(&bytes, false, 1).unwrap();
        let graph = Graph::from_program(&p).unwrap();
        assert_eq!(graph.classified, 0);
    }
}
