//! Shadow pre-lowering pass: sparse propagation of exact scalar constants.
//! No CFG edits, memory transformations, phi folding or GPU code generation.

use std::collections::{BTreeMap, VecDeque};
use jaxe_shader::ir::Value;
use super::semantic::{Arg, Expr, Graph, Kind, Op};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats { pub folded: usize, pub scalar: usize, pub condition: usize }

fn resolve(arg: Arg, constant: &impl Fn(Value) -> Option<u32>) -> Option<u32> {
    match arg { Arg::Immediate(n) => Some(n), Arg::Value(v) => constant(v) }
}

fn evaluate(expr: &Expr, constant: impl Fn(Value) -> Option<u32>) -> Option<u32> {
    match *expr {
        Expr::Move(a) => resolve(a, &constant),
        Expr::Not(a) => Some(!resolve(a, &constant)?),
        Expr::Binary(op, a, b) => {
            let (a,b) = (resolve(a, &constant)?, resolve(b, &constant)?);
            Some(match op {
                Op::And => a & b,
                Op::Or => a | b,
                Op::Xor => a ^ b,
                Op::Shl => a << (b & 31),
                Op::Shr => a >> (b & 31),
            })
        }
        Expr::NonZero(v) => Some(u32::from(constant(v)? != 0)),
        _ => None,
    }
}

pub fn optimize(original: &Graph) -> (Graph, Stats) {
    let mut graph = original.clone();
    let mut stats = Stats::default();
    let mut users: BTreeMap<Value, Vec<Value>> = BTreeMap::new();
    let mut work = VecDeque::new();
    for (&v, n) in &graph.nodes {
        if matches!(n.expr, Expr::Move(_) | Expr::Not(_) | Expr::Binary(..) | Expr::NonZero(_)) {
            work.push_back(v);
            n.expr.for_each_input(|a| users.entry(a).or_default().push(v));
        }
    }
    // Each successful rewrite turns a node into a constant permanently,
    // so cycles/opaque values terminate without speculative facts.
    while let Some(v) = work.pop_front() {
        let Some(node) = graph.nodes.get(&v) else { continue };
        if !matches!(node.kind, Kind::ScalarWord | Kind::Condition) { continue; }
        let constant = |value| {
            match &graph.nodes.get(&value)?.expr {
                Expr::Constant(n) => Some(*n),
                _ => None,
            }
        };
        let Some(n) = evaluate(&node.expr, constant) else { continue };
        if node.kind == Kind::Condition && n > 1 { continue; }
        let kind = node.kind;
        graph.nodes.get_mut(&v).expect("known node").expr = Expr::Constant(n);
        stats.folded += 1;
        match kind {
            Kind::ScalarWord => stats.scalar += 1,
            Kind::Condition => stats.condition += 1,
            _ => unreachable!(),
        }
        if let Some(u) = users.get(&v) { work.extend(u.iter().copied()); }
    }
    (graph, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::semantic::{Node, Origin};
    use jaxe_shader::ir::Reg;

    fn node(reg: Reg, kind: Kind, expr: Expr) -> Node {
        Node { reg, kind, origin: Origin::Input(0), expr }
    }

    fn constant(g: &Graph, v: u32) -> &Expr { &g.nodes[&Value(v)].expr }

    #[test]
    fn exact_bit_arithmetic_and_scc() {
        let mut seed = 7u64;
        for _ in 0..4096 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = seed as u32;
            let b = (seed >> 32) as u32;
            for (op, expected) in [(Op::And,a&b), (Op::Or,a|b), (Op::Xor,a^b),
                (Op::Shl,a.wrapping_shl(b)), (Op::Shr,a.wrapping_shr(b))] {
                let mut g = Graph::default();
                g.nodes.insert(Value(3), node(Reg::S(0), Kind::ScalarWord, Expr::Move(Arg::Immediate(a))));
                g.nodes.insert(Value(4), node(Reg::S(1), Kind::ScalarWord, Expr::Move(Arg::Immediate(b))));
                // IDs deliberately put consumers before definitions.
                g.nodes.insert(Value(1), node(Reg::S(2), Kind::ScalarWord, Expr::Binary(op,Arg::Value(Value(3)),Arg::Value(Value(4)))));
                g.nodes.insert(Value(0), node(Reg::Scc, Kind::Condition, Expr::NonZero(Value(1))));
                let (out,s) = optimize(&g);
                assert_eq!(constant(&out,1), &Expr::Constant(expected));
                assert_eq!(constant(&out,0), &Expr::Constant(u32::from(expected != 0)));
                assert_eq!(s.folded,4);
                assert_eq!(optimize(&out).1.folded,0);
                assert_eq!(g.nodes.len(),out.nodes.len());
            }
        }
    }

    #[test]
    fn opaque_phi_cycle_and_unknown_inputs_remain_unmodified() {
        let mut g = Graph::default();
        g.nodes.insert(Value(0), node(Reg::S(0), Kind::ScalarWord, Expr::Input));
        g.nodes.insert(Value(1), node(Reg::S(1), Kind::ScalarWord, Expr::Not(Arg::Value(Value(0)))));
        g.nodes.insert(Value(2), node(Reg::S(2), Kind::ScalarWord, Expr::Phi(vec![Value(1),Value(3)])));
        g.nodes.insert(Value(3), node(Reg::S(3), Kind::ScalarWord, Expr::Move(Arg::Value(Value(2)))));
        g.nodes.insert(Value(4), node(Reg::V(0), Kind::LaneWord, Expr::Opaque(vec![Value(0)])));
        let (out,s) = optimize(&g);
        assert_eq!(out,g);
        assert_eq!(s.folded,0);
    }

    #[test]
    fn not_and_zero_condition() {
        let mut g = Graph::default();
        g.nodes.insert(Value(0), node(Reg::S(0), Kind::ScalarWord, Expr::Not(Arg::Immediate(u32::MAX))));
        g.nodes.insert(Value(1), node(Reg::Scc, Kind::Condition, Expr::NonZero(Value(0))));
        let (out,s) = optimize(&g);
        assert_eq!(constant(&out,0), &Expr::Constant(0));
        assert_eq!(constant(&out,1), &Expr::Constant(0));
        assert_eq!(s.condition,1);
    }
}
