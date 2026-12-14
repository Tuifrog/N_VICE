//! NTE2 scalar backend: deterministic typed slot program and independent
//! LLVM scalar-function emitter. No GPU, DXIL container, memory or CFG
//! lowering. Unsupported definitions (and their consumers) stay outside
//! the executable subset; the production translator is not invoked here.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use jaxe_shader::ir::Value;
use super::semantic::{Arg, Expr, Graph, Kind, Op};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operand { Imm(u32), Slot(usize) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Input, Constant(u32), Move(Operand), Not(Operand),
    Binary(Op, Operand, Operand), NonZero(usize),
}
#[derive(Clone, Copy, Debug)]
struct Step { value: Value, kind: Kind, code: Code }
#[derive(Debug, Default)]
pub struct Backend {
    steps: Vec<Step>,
    slots: BTreeMap<Value, usize>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { MissingInput(Value), InvalidCondition(Value), UnknownOutput(Value) }

fn scalar(k: Kind) -> bool { matches!(k, Kind::ScalarWord | Kind::Condition) }
fn lower(g: &Graph, slots: &BTreeMap<Value, usize>, v: Value) -> Option<Code> {
    let n = g.nodes.get(&v)?;
    if !scalar(n.kind) { return None; }
    let word = |a: Arg| match a {
        Arg::Immediate(x) => Some(Operand::Imm(x)),
        Arg::Value(x) if g.nodes.get(&x)?.kind == Kind::ScalarWord =>
            Some(Operand::Slot(*slots.get(&x)?)),
        _ => None,
    };
    match (&n.expr, n.kind) {
        (Expr::Input, _) => Some(Code::Input),
        (Expr::Constant(x), Kind::ScalarWord) => Some(Code::Constant(*x)),
        (Expr::Constant(x), Kind::Condition) if *x <= 1 => Some(Code::Constant(*x)),
        (Expr::Move(a), Kind::ScalarWord) => Some(Code::Move(word(*a)?)),
        (Expr::Not(a), Kind::ScalarWord) => Some(Code::Not(word(*a)?)),
        (Expr::Binary(op,a,b), Kind::ScalarWord) => Some(Code::Binary(*op,word(*a)?,word(*b)?)),
        (Expr::NonZero(x), Kind::Condition) if g.nodes.get(x)?.kind == Kind::ScalarWord =>
            Some(Code::NonZero(*slots.get(x)?)),
        _ => None,
    }
}

impl Backend {
    /// Compile only the dependency-closed scalar subset. Kahn's algorithm
    /// handles non-topological SSA IDs without recursion or repeated scans.
    /// Missing inputs, phi/opaque dependencies and cycles fail closed.
    pub fn compile(g: &Graph) -> Self {
        let mut out = Self::default();
        let mut users: BTreeMap<Value, Vec<Value>> = BTreeMap::new();
        let mut pending = BTreeMap::new();
        let mut work = VecDeque::new();
        for (&v,n) in &g.nodes {
            if !scalar(n.kind) || matches!(n.expr, Expr::Phi(_) | Expr::Opaque(_)) { continue; }
            let mut deps = BTreeSet::new();
            n.expr.for_each_input(|x| { deps.insert(x); });
            if deps.is_empty() { work.push_back(v); }
            pending.insert(v, deps.len());
            for x in deps { users.entry(x).or_default().push(v); }
        }
        while let Some(v) = work.pop_front() {
            let Some(code) = lower(g, &out.slots, v) else { continue; };
            let slot = out.steps.len();
            out.steps.push(Step { value: v, kind: g.nodes[&v].kind, code });
            out.slots.insert(v, slot);
            if let Some(next) = users.get(&v) {
                for u in next {
                    let left = pending.get_mut(u).expect("registered dependency");
                    *left -= 1;
                    if *left == 0 { work.push_back(*u); }
                }
            }
        }
        out
    }
    pub fn len(&self) -> usize { self.steps.len() }
    pub fn inputs(&self) -> impl Iterator<Item=(Value,Kind)> + '_ {
        self.steps.iter().filter_map(|s| matches!(s.code,Code::Input).then_some((s.value,s.kind)))
    }
    pub fn values(&self) -> impl Iterator<Item=Value> + '_ {
        self.steps.iter().map(|s| s.value)
    }
    /// Execute the compiled slot program, not the graph optimizer.
    pub fn evaluate(&self, mut input: impl FnMut(Value) -> Option<u32>)
        -> Result<BTreeMap<Value,u32>,Error>
    {
        let mut slots: Vec<u32> = Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            let get = |a: Operand| match a { Operand::Imm(n) => n, Operand::Slot(i) => slots[i] };
            let n = match s.code {
                Code::Input => input(s.value).ok_or(Error::MissingInput(s.value))?,
                Code::Constant(n) => n,
                Code::Move(a) => get(a),
                Code::Not(a) => !get(a),
                Code::Binary(op,a,b) => {
                    let (a,b) = (get(a),get(b));
                    match op {
                        Op::And => a & b, Op::Or => a | b, Op::Xor => a ^ b,
                        Op::Shl => a.wrapping_shl(b), Op::Shr => a.wrapping_shr(b),
                    }
                }
                Code::NonZero(i) => u32::from(slots[i] != 0),
            };
            if s.kind == Kind::Condition && n > 1 { return Err(Error::InvalidCondition(s.value)); }
            slots.push(n);
        }
        Ok(self.steps.iter().zip(slots).map(|(s,n)| (s.value,n)).collect())
    }
    /// Emit a standalone LLVM IR scalar function returning one SSA value.
    /// SCC inputs are i1 and normalized to i32. Shift counts are masked
    /// before shifts, avoiding LLVM poison for GFX10's masked counts.
    /// This is intentionally NOT a shader module or validated DXIL blob.
    pub fn llvm_function(&self, output: Value) -> Result<String,Error> {
        use std::fmt::Write;
        let result = *self.slots.get(&output).ok_or(Error::UnknownOutput(output))?;
        let mut params = Vec::new();
        for (i,s) in self.steps.iter().enumerate() {
            if s.code == Code::Input {
                params.push(if s.kind == Kind::Condition { format!("i1 %a{i}") } else { format!("i32 %v{i}") });
            }
        }
        let mut text = format!("define i32 @nte2_scalar({}) {{\nentry:\n",params.join(", "));
        let arg = |a: Operand| match a { Operand::Imm(n) => n.to_string(), Operand::Slot(i) => format!("%v{i}") };
        for (i,s) in self.steps.iter().enumerate() {
            match s.code {
                Code::Input if s.kind == Kind::Condition => { writeln!(text,"  %v{i} = zext i1 %a{i} to i32").unwrap(); }
                Code::Input => {}
                Code::Constant(n) => { writeln!(text,"  %v{i} = add i32 0, {n}").unwrap(); }
                Code::Move(a) => { writeln!(text,"  %v{i} = add i32 0, {}",arg(a)).unwrap(); }
                Code::Not(a) => { writeln!(text,"  %v{i} = xor i32 {}, -1",arg(a)).unwrap(); }
                Code::Binary(op,a,b) => {
                    let name = match op { Op::And => "and", Op::Or => "or", Op::Xor => "xor", Op::Shl => "shl", Op::Shr => "lshr" };
                    let b = if matches!(op,Op::Shl|Op::Shr) {
                        writeln!(text,"  %mask{i} = and i32 {}, 31",arg(b)).unwrap();
                        format!("%mask{i}")
                    } else { arg(b) };
                    writeln!(text,"  %v{i} = {name} i32 {}, {b}",arg(a)).unwrap();
                }
                Code::NonZero(x) => {
                    writeln!(text,"  %cc{i} = icmp ne i32 %v{x}, 0").unwrap();
                    writeln!(text,"  %v{i} = zext i1 %cc{i} to i32").unwrap();
                }
            }
        }
        writeln!(text,"  ret i32 %v{result}\n}}").unwrap();
        Ok(text)
    }
}

/// Compare every original executable SSA value under identical deterministic
/// synthetic inputs, including SCC. Optimized-only values are not treated as
/// verified. This validates the scalar experiment, not emitted GPU code.
pub fn differential(original: &Backend, optimized: &Backend, cases: u32) -> Result<usize,String> {
    let mut compared = 0;
    let mut seed = 0x93ab72de51u64;
    let all: BTreeMap<_,_> = original.inputs().chain(optimized.inputs()).collect();
    for _ in 0..cases {
        let mut inputs = BTreeMap::new();
        for (&v,&k) in &all {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = (seed >> 32) as u32;
            inputs.insert(v, if k == Kind::Condition { n & 1 } else { n });
        }
        let a = original.evaluate(|v| inputs.get(&v).copied()).map_err(|e| format!("{e:?}"))?;
        let b = optimized.evaluate(|v| inputs.get(&v).copied()).map_err(|e| format!("{e:?}"))?;
        for (v,n) in a {
            if b.get(&v) != Some(&n) { return Err(format!("scalar mismatch at {v:?}: {n:#x} vs {:?}",b.get(&v))); }
            compared += 1;
        }
    }
    Ok(compared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{optimizer,semantic::{Node,Origin}};
    use jaxe_shader::ir::Reg;
    fn put(g: &mut Graph, v: u32, reg: Reg, kind: Kind, expr: Expr) {
        g.nodes.insert(Value(v), Node { reg, kind, origin: Origin::Input(0), expr });
    }
    #[test]
    fn scalar_backend_dynamic_and_constant_differential() {
        let mut seed = 73u64;
        for op in [Op::And,Op::Or,Op::Xor,Op::Shl,Op::Shr] {
            let mut g = Graph::default();
            put(&mut g,9,Reg::S(0),Kind::ScalarWord,Expr::Input);
            put(&mut g,8,Reg::S(1),Kind::ScalarWord,Expr::Input);
            put(&mut g,1,Reg::S(2),Kind::ScalarWord,Expr::Binary(op,Arg::Value(Value(9)),Arg::Value(Value(8))));
            put(&mut g,0,Reg::Scc,Kind::Condition,Expr::NonZero(Value(1)));
            put(&mut g,6,Reg::S(3),Kind::ScalarWord,Expr::Not(Arg::Immediate(u32::MAX)));
            put(&mut g,5,Reg::S(4),Kind::ScalarWord,Expr::Binary(Op::Xor,Arg::Value(Value(6)),Arg::Immediate(7)));
            let a = Backend::compile(&g);
            let b = Backend::compile(&optimizer::optimize(&g).0);
            assert_eq!(a.len(),6);
            assert_eq!(differential(&a,&b,4096).unwrap(),24576);
            for _ in 0..4096 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let x = seed as u32; let y = (seed >> 32) as u32;
                let want = match op {
                    Op::And => x & y, Op::Or => x | y, Op::Xor => x ^ y,
                    Op::Shl => x << (y & 31), Op::Shr => x >> (y & 31),
                };
                let got = a.evaluate(|v| match v.0 { 9 => Some(x),8 => Some(y),_ => None }).unwrap();
                assert_eq!(got[&Value(1)],want);
                assert_eq!(got[&Value(0)],u32::from(want != 0));
                assert_eq!(got[&Value(5)],7);
            }
            let llvm = a.llvm_function(Value(0)).unwrap();
            assert!(llvm.contains("icmp ne i32"));
            if matches!(op,Op::Shl|Op::Shr) { assert!(llvm.contains(", 31")); }
            assert!(llvm.contains("ret i32 %v"));
        }
    }
    #[test]
    fn reject_opaque_missing_cycles_and_bad_types() {
        let mut g = Graph::default();
        put(&mut g,0,Reg::V(0),Kind::LaneWord,Expr::Input);
        put(&mut g,1,Reg::S(0),Kind::ScalarWord,Expr::Move(Arg::Value(Value(0))));
        put(&mut g,2,Reg::S(1),Kind::ScalarWord,Expr::Move(Arg::Value(Value(3))));
        put(&mut g,3,Reg::S(2),Kind::ScalarWord,Expr::Move(Arg::Value(Value(2))));
        put(&mut g,4,Reg::S(3),Kind::ScalarWord,Expr::Move(Arg::Value(Value(99))));
        put(&mut g,5,Reg::S(4),Kind::ScalarWord,Expr::Opaque(vec![]));
        put(&mut g,6,Reg::S(5),Kind::ScalarWord,Expr::Move(Arg::Value(Value(5))));
        put(&mut g,7,Reg::Scc,Kind::Condition,Expr::Constant(2));
        put(&mut g,8,Reg::S(6),Kind::ScalarWord,Expr::Constant(1));
        let b = Backend::compile(&g);
        assert_eq!(b.values().collect::<Vec<_>>(),vec![Value(8)]);
        assert_eq!(b.llvm_function(Value(1)),Err(Error::UnknownOutput(Value(1))));
    }
    #[test]
    fn condition_input_and_missing_input_are_checked() {
        let mut g = Graph::default();
        put(&mut g,0,Reg::Scc,Kind::Condition,Expr::Input);
        let b = Backend::compile(&g);
        assert_eq!(b.evaluate(|_| None),Err(Error::MissingInput(Value(0))));
        assert_eq!(b.evaluate(|_| Some(2)),Err(Error::InvalidCondition(Value(0))));
        assert_eq!(b.evaluate(|_| Some(1)).unwrap()[&Value(0)],1);
        assert!(b.llvm_function(Value(0)).unwrap().contains("zext i1"));
    }
}
