//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`]. Guest completion waits
//! are kept as explicit ordering markers for the memory lowering stage.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

use crate::ShaderError;
use crate::gfx10::{self, BranchSource, Fields, Flow, Instruction, Operand, Operation};

/// One register dword. Scalar codes as in [`Operand::Scalar`]: 0-105 SGPRs,
/// 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC. Codes from
/// [`PARKED`] up are scalars the compiler parked in VGPR lanes (`unspill`):
/// no machine instruction names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    S(u8),
    Scc,
    V(u8),
}

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC: u8 = 126;
/// The first scalar code past the machine's (0-127): see [`Reg`].
pub const PARKED: u8 = 128;

/// An SSA value: the content of one register dword (SCC: one bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub wave64: bool,
    /// VGPRs v0 up to this exist; bounds M0-relative access.
    pub vgprs: u16,
    /// In code order, then copies made to give every loop one entry; block 0
    /// is the entry.
    pub blocks: Vec<Block>,
    /// Registers read before any write, with their value on entry: what the
    /// hardware or a called fetch routine set up (user SGPRs, system values,
    /// vertex inputs).
    pub inputs: Vec<(Reg, Value)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte offset of the block's first machine instruction (shared by a
    /// block and its copies).
    pub offset: usize,
    pub preds: Vec<usize>,
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub exit: Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Jump(usize),
    /// `s_cbranch_*`, the block's last instruction.
    Branch {
        taken: usize,
        not_taken: usize,
    },
    /// `s_endpgm` and its variants.
    End,
    /// `s_setpc_b64` to an address held in registers, e.g. the handover to
    /// the next half of a merged hardware stage.
    Indirect,
}

impl Exit {
    pub fn successors(&self) -> Vec<usize> {
        self.edges().into_iter().flatten().collect()
    }

    fn edges(self) -> [Option<usize>; 2] {
        match self {
            Exit::Jump(b) => [Some(b), None],
            Exit::Branch { taken, not_taken } => [Some(taken), Some(not_taken)],
            Exit::End | Exit::Indirect => [None, None],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phi {
    pub reg: Reg,
    pub value: Value,
    /// One per predecessor, in [`Block::preds`] order.
    pub args: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub machine: Instruction,
    pub fields: Fields,
    /// Every register dword read, with the value it holds.
    pub reads: Vec<(Reg, Value)>,
    /// Every register dword written, with the value it receives.
    pub writes: Vec<(Reg, Value)>,
}

impl Inst {
    pub fn name(&self) -> &'static str {
        self.machine.name().unwrap_or("")
    }

    /// The value `reg` holds when this instruction reads it.
    pub fn read(&self, reg: Reg) -> Option<Value> {
        self.reads.iter().find(|r| r.0 == reg).map(|r| r.1)
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes.iter().find(|w| w.0 == reg).map(|w| w.1)
    }
}

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    let mut list = gfx10::decode(code)?;
    let lanes = 1 + u8::from(wave64);
    let isa = |offset, reason| ShaderError::Isa { offset, reason };

    let mut flows = Vec::with_capacity(list.len());
    for inst in &list {
        flows.push(gfx10::control(inst, code.len(), |at| {
            list[..list.partition_point(|i| i.offset < at)].last()
        })?);
    }
    resolve_local_calls(&list,&mut flows,wave64,lanes,vgprs)?;
    let mut leaders = vec![0];
    for (i, &flow) in flows.iter().enumerate() {
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            leaders.push(t);
        }
        if flow != Flow::Next
            && let Some(next) = list.get(i + 1)
        {
            leaders.push(next.offset);
        }
    }
    leaders.sort_unstable();
    leaders.dedup();
    let relative_bounds=resolve_scalar_relative_moves(&mut list,&leaders,wave64,lanes,vgprs);
    let parked = unspill(&mut list, &leaders, wave64, lanes, vgprs,&relative_bounds);
    let block_at = |offset: usize| {
        leaders
            .binary_search(&offset)
            .map_err(|_| isa(offset, "jump into a block"))
    };

    let mut blocks: Vec<Block> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();
    let next_offsets: Vec<Option<usize>> = (0..list.len())
        .map(|i| list.get(i + 1).map(|n| n.offset))
        .collect();
    for (n, ((machine, flow), next)) in list.into_iter().zip(flows).zip(next_offsets).enumerate() {
        let b = leaders.partition_point(|&l| l <= machine.offset) - 1;
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset: machine.offset,
            what: "unknown opcode",
        })?;
        let mut fields = machine.fields(wave64);
        // A move to or from a scalar parked in a VGPR lane (`unspill`): its register
        // codes may be ones the machine word cannot hold.
        if let Ok(k) = parked.binary_search_by_key(&n, |m| m.0)
            && let Fields::Sop { dst: Some(Operand::Scalar { code: to, .. }), src, .. } = &mut fields
            && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
        {
            (*to, *from) = (parked[k].1, parked[k].2);
        }
        let fallthrough = || block_at(next.ok_or(isa(machine.offset, "falls off the code"))?);
        let ends = flow != Flow::Next || next.is_none_or(|n| leaders.binary_search(&n).is_ok());
        if ends {
            blocks[b].exit = match flow {
                Flow::Next => Exit::Jump(fallthrough()?),
                Flow::Jump(t) => Exit::Jump(block_at(t)?),
                Flow::Branch(t) => Exit::Branch {
                    taken: block_at(t)?,
                    not_taken: fallthrough()?,
                },
                Flow::Stop if name == "s_setpc_b64" => Exit::Indirect,
                Flow::Stop => Exit::End,
            };
        }
        if let Some((mut reads, writes)) = effects_with_relative(&machine, &fields, name, lanes, vgprs,&relative_bounds)? {
            // Lanes disabled in EXEC keep the old value.
            for w in writes.iter().filter(|w| matches!(w, Reg::V(_))) {
                if !reads.contains(w) {
                    reads.push(*w);
                }
            }
            let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
            blocks[b].insts.push(Inst {
                machine,
                fields,
                reads: unset(reads),
                writes: unset(writes),
            });
        }
    }
    link(&mut blocks);
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    split_irreducible(&mut blocks)?;

    Ok(rename(blocks, wave64, vgprs))
}

/// Resolve closed local subroutines before SSA construction. Decode follows
/// both the call target and its continuation; the actual CFG has only the
/// call edge and the proven return edges. Reject recursion, shared entries,
/// escaped return addresses, nested calls and unresolved indirect exits.
/// A return PC is represented as a code offset only after proving the link
/// pair is inaccessible to other instructions (including outside the callee).
fn resolve_local_calls(list:&[Instruction],flows:&mut [Flow],wave64:bool,lanes:u8,vgprs:u16)->Result<(),ShaderError> {
    use std::collections::BTreeSet;
    let local_call=|i:&Instruction,f:Flow|matches!(f,Flow::Branch(_))&&
        matches!(i.operation(),Operation::SCallB64|Operation::SSwappcB64);
    if !list.iter().zip(flows.iter()).any(|(i,&f)|local_call(i,f)) {return Ok(());}
    let original=flows.to_vec();
    let at=|offset|list.binary_search_by_key(&offset,|i|i.offset).ok();
    let next=|i:usize|list[i].offset+4*list[i].words.len();
    let edges=|i:usize|->Vec<usize>{match original[i] {
        Flow::Next=>vec![next(i)],Flow::Jump(t)=>vec![t],
        Flow::Branch(t)=>vec![t,next(i)],Flow::Stop=>vec![],
    }};
    for (call,inst) in list.iter().enumerate().filter(|(n,i)|local_call(i,original[*n])) {
        let fail=||ShaderError::Unsupported{offset:inst.offset,what:"local call requires a closed callee and private return pair"};
        let Flow::Branch(target)=original[call] else{return Err(fail());};
        let continuation=next(call);
        if inst.operation()==Operation::SSwappcB64 {
            // The decoder recognized GETPC/ADD/ADDC/SWAPPC. All three
            // interior instructions must have only their sequential predecessor.
            if call<3{return Err(fail());}
            for j in call-2..=call {
                if next(j-1)!=list[j].offset || original[j-1]!=Flow::Next {return Err(fail());}
                for k in 0..list.len() {
                    if k!=j-1 && edges(k).contains(&list[j].offset){return Err(fail());}
                }
            }
        }
        let Fields::Sop{dst:Some(Operand::Scalar{code:link,dwords:2}),..}=inst.fields(wave64) else{return Err(fail());};
        if link>=105||link&1!=0||at(continuation).is_none(){return Err(fail());}
        let mut region=BTreeSet::new();
        let mut returns=BTreeSet::new();
        let mut todo=vec![target];
        while let Some(offset)=todo.pop() {
            if offset==0||offset==continuation||offset==inst.offset{return Err(fail());}
            let i=at(offset).ok_or_else(fail)?;
            if !region.insert(i){continue;}
            let op=list[i].operation();
            if matches!(op,Operation::SCallB64|Operation::SSwappcB64|Operation::SRfeB64) {return Err(fail());}
            if original[i]==Flow::Stop {
                if op!=Operation::SSetpcB64 || list[i].words[0]&0xff!=u32::from(link) {return Err(fail());}
                returns.insert(i);
            } else {
                todo.extend(edges(i));
            }
        }
        if returns.is_empty(){return Err(fail());}
        for (i,other) in list.iter().enumerate() {
            if !region.contains(&i) {
                for edge in edges(i) {
                    if at(edge).is_some_and(|j|region.contains(&j)) && !(i==call&&edge==target) {
                        return Err(fail());
                    }
                }
            }
            if i==call||returns.contains(&i){continue;}
            // Unproven dynamic register addressing must not alias the pair.
            if other.operation().scalar_relative_move().is_some(){return Err(fail());}
            let fields=other.fields(wave64);
            if let Some((r,w))=effects(other,&fields,other.name().ok_or_else(fail)?,lanes,vgprs)? {
                if r.iter().chain(&w).any(|&reg|reg==Reg::S(link)||reg==Reg::S(link+1)){return Err(fail());}
            }
        }
        flows[call]=Flow::Jump(target);
        for i in returns {flows[i]=Flow::Jump(continuation);}
    }
    Ok(())
}

/// M0 is either a known number or a set of bits which may be set.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum M0Fact { Unknown, Exact(u32), Bits(u32) }

impl M0Fact {
    fn bits(self)->u32 {
        match self { Self::Exact(x)|Self::Bits(x)=>x,Self::Unknown=>u32::MAX }
    }

    fn from_bits(bits:u32)->Self {
        if bits==0 {Self::Exact(0)}else if bits==u32::MAX {Self::Unknown}else{Self::Bits(bits)}
    }

    // An unsigned upper bound is not a sparse bit mask: every lower
    // bit can be set. The zero maximum needs no shift by 32.
    fn upper(max:u32)->Self {
        Self::from_bits(u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0))
    }

    fn merge(self,other:Self)->Self {
        if self==other {self}else{Self::from_bits(self.bits()|other.bits())}
    }

    fn unary(self,op:Operation)->Self {
        match (op,self) {
            (Operation::SBrevB32,Self::Exact(x))=>Self::Exact(x.reverse_bits()),
            (Operation::SBrevB32,x)=>Self::from_bits(x.bits().reverse_bits()),
            (Operation::SNotB32,Self::Exact(x))=>Self::Exact(!x),
            (Operation::SBcnt1I32B32,Self::Exact(x))=>Self::Exact(x.count_ones()),
            (Operation::SBcnt0I32B32,Self::Exact(x))=>Self::Exact(x.count_zeros()),
            (Operation::SBcnt1I32B32,x)=>Self::upper(x.bits().count_ones()),
            (Operation::SBcnt0I32B32,_)=>Self::upper(32),
            _=>Self::Unknown,
        }
    }

    fn bit_update(self,index:Self,set:bool)->Self {
        match (self,index) {
            (Self::Exact(x),Self::Exact(i))=>{
                let bit=1u32<<(i&31);
                Self::Exact(if set{x|bit}else{x&!bit})
            }
            (x,Self::Exact(i))=>{
                let bit=1u32<<(i&31);
                Self::from_bits(if set{x.bits()|bit}else{x.bits()&!bit})
            }
            (x,_) if !set=>Self::from_bits(x.bits()),
            (x,i)=>{
                let mut bits=x.bits();
                let possible=i.bits()&31;
                for n in 0..32 {if n&!possible==0 {bits|=1u32<<n;}}
                Self::from_bits(bits)
            }
        }
    }

    fn unsigned_min_max(self,other:Self,max:bool)->Self {
        if let (Self::Exact(a),Self::Exact(b))=(self,other) {
            return Self::Exact(if max{a.max(b)}else{a.min(b)});
        }
        if max {self.merge(other)}
        else {
            // A minimum is one of its two inputs AND <= both maxima.
            let union=self.merge(other).bits();
            let bound=Self::upper(self.bits().min(other.bits())).bits();
            Self::from_bits(union&bound)
        }
    }
}
type RelativeBounds=std::collections::HashMap<usize,u32>;

/// Resolve constant scalar-relative moves before SSA. A dynamic index is
/// admitted only when a local proof (an AND with a constant) guarantees
/// that every possible index remains in the ordinary SGPR bank and the
/// 64-bit alignment rule holds. Facts never cross a basic-block leader.
fn resolve_scalar_relative_moves(
    list:&mut [Instruction],leaders:&[usize],wave64:bool,lanes:u8,vgprs:u16,
)->RelativeBounds {
    let mut bounds=RelativeBounds::new();
    let mut fact=M0Fact::Unknown;
    let mut sgpr_facts=[M0Fact::Unknown;106];
    let constant=|op:&Operand|match *op {
        Operand::Const(code)=>crate::resource::inline(code),
        Operand::Literal(value)=>Some(value),
        _=>None,
    };
    for inst in list {
        if leaders.binary_search(&inst.offset).is_ok(){
            fact=M0Fact::Unknown;
            sgpr_facts.fill(M0Fact::Unknown);
        }
        let previous=sgpr_facts;
        if let Some(relative)=inst.operation().scalar_relative_move() {
            // A relative write may alias any locally tracked SGPR.
            sgpr_facts.fill(M0Fact::Unknown);
            let mut accepted=false;
            if let Fields::Sop{dst:Some(Operand::Scalar{code:dst,..}),src,..}=inst.fields(wave64)
                && let [Operand::Scalar{code:src,..}]=src.as_slice()
            {
                match fact {
                    M0Fact::Exact(m0)=>{
                        if let Some((src,dst))=relative.resolve(*src,dst,m0) {
                            let opcode=if relative.words==2 {4u16}else{3u16};
                            inst.opcode=opcode;
                            inst.words[0]=0xbe80_0000|(u32::from(dst)<<16)|(u32::from(opcode)<<8)|u32::from(src);
                            accepted=true;
                        }
                    }
                    M0Fact::Bits(mask)=>{
                        // A bitwise subset cannot exceed this unsigned
                        // maximum (also true for each split-index field).
                        if relative.resolve(*src,dst,mask).is_some() {
                            bounds.insert(inst.offset,mask);
                            accepted=true;
                        }
                    }
                    M0Fact::Unknown=>{}
                }
            }
            if !accepted {fact=M0Fact::Unknown;}
            continue;
        }
        let op=inst.operation();
        let fields=inst.fields(wave64);
        // Carry only local, ordinary SGPR facts. Never infer values of
        // special registers or a dword overwritten by another encoding.
        let source_fact=|operand:&Operand|match *operand {
            Operand::Scalar{code:M0,..}=>fact,
            Operand::Scalar{code,..} if code<106=>previous[usize::from(code)],
            _=>constant(operand).map_or(M0Fact::Unknown,M0Fact::Exact),
        };
        if let Some(Ok(effect))=inst.name().map(|name|effects(inst,&fields,name,lanes,vgprs)) {
            if let Some((_,writes))=effect {
                for reg in writes {
                    if let Reg::S(code)=reg && code<106 {
                        sgpr_facts[usize::from(code)]=M0Fact::Unknown;
                    }
                }
            }
        }else{sgpr_facts.fill(M0Fact::Unknown);}
        if let Fields::Sop{dst:Some(Operand::Scalar{code,..}),src,imm}=&fields
            && *code<106
        {
            let next=match (op,src.as_slice()) {
                (Operation::SMovB32,[a])=>source_fact(a),
                (Operation::SMovkI32,_)=>imm.map_or(M0Fact::Unknown,|x|M0Fact::Exact(i32::from(x as i16) as u32)),
                (Operation::SAndB32,[a,b])=>match (source_fact(a),source_fact(b)) {
                    (M0Fact::Exact(a),M0Fact::Exact(b))=>M0Fact::Exact(a&b),
                    (a,b)=>M0Fact::from_bits(a.bits()&b.bits()),
                },
                _=>M0Fact::Unknown,
            };
            sgpr_facts[usize::from(*code)]=next;
        }
        if let Fields::Sop{dst:Some(Operand::Scalar{code:M0,..}),src,imm}=fields {
            if op==Operation::SMovB32 {
                fact=match src.as_slice() {
                    [op]=>source_fact(op),
                    _=>M0Fact::Unknown,
                };
                continue;
            }
            if op==Operation::SMovkI32 {
                fact=imm.map_or(M0Fact::Unknown,|value|M0Fact::Exact(i32::from(value as i16) as u32));
                continue;
            }
            if matches!(op,Operation::SCmovB32|Operation::SCmovkI32|Operation::SCselectB32
                |Operation::SBrevB32|Operation::SNotB32|Operation::SBcnt0I32B32|Operation::SBcnt1I32B32
                |Operation::SBitset0B32|Operation::SBitset1B32|Operation::SMinU32|Operation::SMaxU32) {
                let value=&source_fact;
                fact=match (op,src.as_slice()) {
                    (Operation::SCmovkI32,_)=>fact.merge(imm.map_or(M0Fact::Unknown,|x|M0Fact::Exact(i32::from(x as i16) as u32))),
                    (Operation::SCmovB32,[a])=>fact.merge(value(a)),
                    (Operation::SCselectB32,[a,b])=>value(a).merge(value(b)),
                    (Operation::SBitset0B32|Operation::SBitset1B32,[a])=>fact.bit_update(value(a),op==Operation::SBitset1B32),
                    (Operation::SMinU32|Operation::SMaxU32,[a,b])=>value(a).unsigned_min_max(value(b),op==Operation::SMaxU32),
                    (_, [a])=>value(a).unary(op),
                    _=>M0Fact::Unknown,
                };
                continue;
            }
            if op==Operation::SAddU32 {
                let value=&source_fact;
                fact=match src.as_slice() {
                    [a,b]=>match (value(a),value(b)) {
                        (M0Fact::Exact(a),M0Fact::Exact(b))=>M0Fact::Exact(a.wrapping_add(b)),
                        (M0Fact::Bits(a),M0Fact::Exact(b))|(M0Fact::Exact(b),M0Fact::Bits(a))
                        |(M0Fact::Bits(a),M0Fact::Bits(b))=>{
                            match a.checked_add(b) {
                                Some(max)=>M0Fact::Bits(u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0)),
                                None=>M0Fact::Unknown,
                            }
                        }
                        _=>M0Fact::Unknown,
                    },
                    _=>M0Fact::Unknown,
                };
                continue;
            }
            if matches!(op,Operation::SBfeU32|Operation::SBfmB32) {
                fact=match src.as_slice() {
                    [a,b] if op==Operation::SBfeU32=>{
                        if let M0Fact::Exact(control)=source_fact(b) {
                            let offset=control&31;
                            let width=(control>>16)&127;
                            let mask=if width>=32 {u32::MAX}else{(1u32<<width)-1};
                            let extract=|value:u32|(value>>offset)&mask;
                            match source_fact(a) {
                                M0Fact::Exact(x)=>M0Fact::Exact(extract(x)),
                                x=>M0Fact::from_bits(extract(x.bits())),
                            }
                        }else{M0Fact::Unknown}
                    }
                    [a,b]=>match (source_fact(a),source_fact(b)) {
                        (M0Fact::Exact(width),M0Fact::Exact(offset))=>M0Fact::Exact(((1u32<<(width&31))-1)<<(offset&31)),
                        _=>M0Fact::Unknown,
                    },
                    _=>M0Fact::Unknown,
                };
                if matches!(fact,M0Fact::Bits(0)){fact=M0Fact::Exact(0);}
                continue;
            }
            if matches!(op,Operation::SAndB32|Operation::SOrB32|Operation::SXorB32|Operation::SLshlB32|Operation::SLshrB32) {
                let operand_fact=&source_fact;
                fact=match src.as_slice() {
                    [a,b]=>{
                        let (a,b)=(operand_fact(a),operand_fact(b));
                        let bits=|f|match f {M0Fact::Exact(x)|M0Fact::Bits(x)=>x,M0Fact::Unknown=>u32::MAX};
                        match (op,a,b) {
                            (Operation::SAndB32,M0Fact::Exact(a),M0Fact::Exact(b))=>M0Fact::Exact(a&b),
                            (Operation::SOrB32,M0Fact::Exact(a),M0Fact::Exact(b))=>M0Fact::Exact(a|b),
                            (Operation::SXorB32,M0Fact::Exact(a),M0Fact::Exact(b))=>M0Fact::Exact(a^b),
                            (Operation::SAndB32,a,b)=>M0Fact::Bits(bits(a)&bits(b)),
                            (Operation::SOrB32|Operation::SXorB32,a,b)=>M0Fact::Bits(bits(a)|bits(b)),
                            (Operation::SLshlB32|Operation::SLshrB32,a,M0Fact::Exact(b))=>{
                                let shift=|a:u32|if op==Operation::SLshlB32{a.wrapping_shl(b&31)}else{a.wrapping_shr(b&31)};
                                match a {M0Fact::Exact(a)=>M0Fact::Exact(shift(a)),a=>M0Fact::Bits(shift(bits(a)))}
                            }
                            _=>M0Fact::Unknown,
                        }
                    }
                    _=>M0Fact::Unknown,
                };
                if matches!(fact,M0Fact::Bits(0)){fact=M0Fact::Exact(0);}
                continue;
            }
        }
        if !matches!(fact,M0Fact::Unknown) {
            let preserves=inst.name().is_some_and(|name|
                effects(inst,&inst.fields(wave64),name,lanes,vgprs)
                    .is_ok_and(|effect|effect.is_none_or(|(_,writes)|!writes.contains(&Reg::S(M0)))));
            if !preserves {fact=M0Fact::Unknown;}
        }
    }
    bounds
}

/// Exact SSA operand groups for an admitted relative move. In order:
/// source register candidates (ascending offsets, whole register pairs),
/// M0, then old destination words not already read. The write list names
/// every possible destination, once, in ascending offset order.
/// The M0 boundary keeps source and destination groups distinguishable
/// when the ranges overlap. Renaming preserves the register-list order.
fn relative_effects(inst:&Instruction,fields:&Fields,mask:u32)->Option<Effects> {
    let op=inst.operation().scalar_relative_move()?;
    let Fields::Sop{dst:Some(Operand::Scalar{code:dst,..}),src,..}=fields else{return None;};
    let [Operand::Scalar{code:src,..}]=src.as_slice() else{return None;};
    op.resolve(*src,*dst,mask)?;
    let (sm,dm)=op.index_masks(mask);
    let candidates=|base:u8,bits:u32| {
        (0..=bits).filter(move |&offset|offset&!bits==0)
            .flat_map(move |offset|(0..op.words).map(move |word|Reg::S(base+offset as u8+word)))
            .collect::<Vec<_>>()
    };
    let mut reads=candidates(*src,sm);
    let writes=candidates(*dst,dm);
    reads.push(Reg::S(M0));
    if op.destination {
        for &reg in &writes {
            if !reads.contains(&reg){reads.push(reg);}
        }
    }
    Some((reads,writes))
}

fn effects_with_relative(
    inst:&Instruction,fields:&Fields,name:&'static str,lanes:u8,vgprs:u16,bounds:&RelativeBounds,
)->Result<Option<Effects>,ShaderError>{
    if let Some(&mask)=bounds.get(&inst.offset)
        && inst.operation().scalar_relative_move().is_some()
    {
        return relative_effects(inst,fields,mask).map(Some).ok_or(
            ShaderError::Unsupported{offset:inst.offset,what:"an invalid bounded scalar relative move"});
    }
    effects(inst,fields,name,lanes,vgprs)
}

/// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves.
///
/// When it runs out of SGPRs the console compiler saves one in a lane of a
/// spare VGPR (`v_writelane_b32 vN, sX, K`) and takes it back later
/// (`v_readlane_b32 sX, vN, K`). A VGPR whose every use in the program is one
/// of those two forms with a constant lane is such a store: lane K of it is a
/// scalar register by another name. Each (VGPR, lane) gets a register code
/// the program does not use (the trap temporaries first, then SGPRs it never
/// names, then codes from [`PARKED`] up, which no machine word can hold), and
/// the save and the restore become `s_mov_b32` to and from it. Returns those
/// moves (index in `list`, destination code, source code) in order, for
/// `build` to put the codes into the decoded fields. They are then copies for
/// every later stage: a parked descriptor is traced to its load, and nothing
/// is left of a cross-lane operation, which a console wave run as two host
/// waves could not do where not every lane runs (the lane may be in the other
/// wave, or not running).
/// A register pair parked in two neighbouring lanes (a lane mask, a 64-bit
/// address) moves as a pair (`s_mov_b64`) when every save and every restore
/// of the two lanes come together, so a parked lane mask comes back as the
/// mask it is; otherwise its halves come back as two scalars.
fn unspill(
    list: &mut [gfx10::Instruction],
    leaders: &[usize],
    wave64: bool,
    lanes: u8,
    vgprs: u16,
    relative_bounds:&RelativeBounds,
) -> Vec<(usize, u8, u8)> {
    /// `v_writelane_b32 vN, sX, K` / `v_readlane_b32 sX, vN, K`: (save, N, X, K).
    fn parked(inst: &gfx10::Instruction, fields: &Fields) -> Option<(bool, u8, u8, u32)> {
        let Fields::Valu(v) = fields else { return None };
        if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let lane = |op: &Operand| match *op {
            Operand::Const(c @ 128..=191) => Some(u32::from(c) - 128),
            _ => None,
        };
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k]) if *code < 105 => {
                Some((true, reg, *code, lane(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k]) if code < 105 => {
                Some((false, *reg, code, lane(k)?))
            }
            _ => None,
        }
    }
    // VGPRs used by parking alone, the scalar codes the program uses, and
    // per instruction the scalar codes it writes.
    let mut stores = [false; 256];
    let mut other = [false; 256];
    let mut used = [false; 128];
    let mut parks: Vec<Option<(bool, u8, u8, u32)>> = Vec::with_capacity(list.len());
    let mut written: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    let mut read: Vec<Vec<u8>> = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else { return Vec::new() };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(effects) = effects_with_relative(inst, &fields, name, lanes, vgprs,relative_bounds) else {
            return Vec::new();
        };
        let mut codes = Vec::new();
        let mut from = Vec::new();
        if let Some((reads, writes)) = effects {
            for &reg in &writes {
                if let Reg::S(c) = reg {
                    codes.push(c);
                }
            }
            for &reg in &reads {
                if let Reg::S(c) = reg {
                    from.push(c);
                }
            }
            // An M0-relative read (`v_movrels_b32`) names every VGPR from its
            // base up; the compiler indexes a small array with it, never the
            // lanes it parks scalars in, so it does not make those VGPRs
            // ordinary ones. (Relative writes still do.)
            let relative = name == "v_movrels_b32";
            let n_reads = reads.len();
            for (k, reg) in reads.into_iter().chain(writes).enumerate() {
                if relative && k < n_reads && matches!(reg, Reg::V(_)) {
                    continue;
                }
                match reg {
                    Reg::S(c) => used[usize::from(c)] = true,
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => stores[usize::from(r)] = true,
                    Reg::V(r) => other[usize::from(r)] = true,
                    Reg::Scc => {}
                }
            }
        }
        parks.push(park);
        written.push(codes);
        read.push(from);
    }
    for (i, park) in parks.iter_mut().enumerate() {
        if park.is_some_and(|p| other[usize::from(p.1)]) {
            *park = None;
        }
        let _ = i;
    }
    if parks.iter().all(Option::is_none) {
        return Vec::new();
    }
    let leader = |i: usize| leaders.binary_search(&list[i].offset).is_ok();
    // Lane pairs (register, lower lane) that always move together: each
    // save of the lower lane is followed, in the same block and before its
    // register changes, by the save of the next register into the next
    // lane; each restore of the lower lane is followed at once by the
    // restore of the next lane into the next register.
    // The second save may come any number of instructions after the first (the
    // compiler puts loads and constants between the two: five instructions later
    // in the ped mesh programs). Only wave64 programs have pairs: a wave32 mask
    // is one dword, and a pair move of it with its neighbour would hide it.
    let mut slots: Vec<(u8, u32)> = parks.iter().flatten().map(|p| (p.1, p.3)).collect();
    slots.sort_unstable();
    slots.dedup();
    // instruction -> the instruction that completes its pair
    let partner = |i: usize| -> Option<usize> {
        let (save, reg, code, lane) = parks[i]?;
        if save {
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((true, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        } else {
            // The second restore may come a few instructions later (the
            // compiler schedules other work between the two): the pair is
            // restored at the first, so nothing between may read or write
            // the second register, write the first, or save into the lanes.
            let mut j = i + 1;
            while j < list.len() && !leader(j) {
                if parks[j] == Some((false, reg, code + 1, lane + 1)) {
                    return Some(j);
                }
                if parks[j].is_some_and(|p| p.0 && p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || written[j].contains(&code)
                    || written[j].contains(&(code + 1))
                    || read[j].contains(&(code + 1))
                {
                    return None;
                }
                j += 1;
            }
            None
        }
    };
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    for &(reg, lane) in &slots {
        if !wave64 || pairs.iter().any(|&(r, l)| r == reg && l + 1 == lane) || !slots.contains(&(reg, lane + 1)) {
            continue;
        }
        let lower: Vec<usize> = (0..list.len()).filter(|&i| parks[i].is_some_and(|p| (p.1, p.3) == (reg, lane))).collect();
        let upper = parks.iter().flatten().filter(|p| (p.1, p.3) == (reg, lane + 1)).count();
        let partners: Vec<Option<usize>> = lower.iter().map(|&i| partner(i)).collect();
        let mut distinct: Vec<usize> = partners.iter().flatten().copied().collect();
        distinct.sort_unstable();
        distinct.dedup();
        if partners.iter().all(Option::is_some) && distinct.len() == lower.len() && upper == lower.len() {
            pairs.push((reg, lane));
        }
    }
    // Codes for the parked scalars: the trap temporaries (108..=123), then
    // user SGPRs the program never names, from the top, then the codes past
    // the machine's (`PARKED`..=254; 255 stays unused so that the code after a
    // parked one always exists). A material resolve program parks up to 63
    // scalars and leaves about 20 machine codes unused.
    let past = usize::from(PARKED);
    let mut free = [false; 256];
    for c in (0..105).chain(108..=123) {
        free[c] = !used[c];
    }
    free[past..255].fill(true);
    let mut codes: Vec<((u8, u32), u8)> = Vec::new();
    for &(reg, lane) in &pairs {
        let at = (108..123).chain((0..104).rev()).chain(past..254).find(|&c| free[c] && free[c + 1]);
        // Not enough spare codes: leave the program as it is.
        let Some(c) = at else { return Vec::new() };
        (free[c], free[c + 1]) = (false, false);
        codes.push(((reg, lane), c as u8));
        codes.push(((reg, lane + 1), c as u8 + 1));
    }
    for &slot in &slots {
        if codes.iter().any(|c| c.0 == slot) {
            continue;
        }
        let Some(c) = (108..=123).chain((0..105).rev()).chain(past..255).find(|&c| free[c]) else {
            return Vec::new();
        };
        free[c] = false;
        codes.push((slot, c as u8));
    }
    let code_of = |reg: u8, lane: u32| codes.iter().find(|c| c.0 == (reg, lane)).map(|c| c.1);
    let put = |list: &mut [gfx10::Instruction], i: usize, encoding, opcode: u16, word: u32| {
        list[i] = gfx10::Instruction {
            offset: list[i].offset,
            encoding,
            opcode,
            words: vec![word],
        };
    };
    // `s_mov_b32` / `s_mov_b64 dst, src` (SOP1, opcodes 3 and 4); `s_nop`. A code
    // from `PARKED` up does not fit the word: s0 stands in for it there.
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let mov = |wide: bool, dst: u8, src: u8| 0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src);
    const NOP: u32 = 0xBF80_0000;
    let mut edits: Vec<(usize, Option<(bool, u8, u8)>)> = Vec::new();
    for i in 0..list.len() {
        let Some((save, reg, code, lane)) = parks[i] else {
            continue;
        };
        let Some(slot) = code_of(reg, lane) else { return Vec::new() };
        if pairs.contains(&(reg, lane)) {
            let Some(j) = partner(i) else { return Vec::new() };
            // A save moves the pair where its second half is saved; a
            // restore where its first half is restored.
            let (at, gone) = if save { (j, i) } else { (i, j) };
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((at, Some((true, dst, src))));
            edits.push((gone, None));
        } else if lane > 0 && pairs.contains(&(reg, lane - 1)) {
            // the upper half of a pair: moved with the lower
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    let mut moves = Vec::new();
    for (i, edit) in edits {
        match edit {
            Some((wide, dst, src)) => {
                put(list, i, gfx10::Encoding::Sop1, 3 + u16::from(wide), mov(wide, dst, src));
                moves.push((i, dst, src));
            }
            None => put(list, i, gfx10::Encoding::Sopp, 0, NOP),
        }
    }
    moves.sort_unstable();
    moves
}

/// Rename register reads and writes after changing edges in a reducible graph.
fn rename(mut blocks: Vec<Block>, wave64: bool, vgprs: u16) -> Program {
    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        let mut previous = 0;
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                // A single predecessor comes earlier in reverse postorder.
                [p] => lookup_ordered(&outs[p], reg, &mut previous),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
                debug_assert_ne!(*v, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
            debug_assert!(!phi.args.contains(&NONE), "{phi:?}");
        }
    }
    remove_trivial_phis(&mut blocks, values);
    Program {
        wave64,
        vgprs,
        blocks,
        inputs,
    }
}

/// `p` with its blocks changed by `edit` (`crate::emit::sites`), in SSA form anew: `edit` sees
/// the blocks without phis, their instructions' registers as before (the values are
/// renamed afterwards) and may change instructions and exits; the predecessors are
/// recomputed.
pub(crate) fn rebuilt(
    p: &Program,
    edit: impl FnOnce(&mut Vec<Block>) -> Result<(), &'static str>,
) -> Result<Program, ShaderError> {
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
    }
    edit(&mut blocks).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(blocks, p.wave64, p.vgprs))
}

/// The IR instruction of `machine`, as [`build`] makes it (values unset); `None` if the IR
/// drops it.
pub(crate) fn inst_of(machine: Instruction, wave64: bool, vgprs: u16) -> Result<Option<Inst>, ShaderError> {
    let lanes = 1 + u8::from(wave64);
    let name = machine.name().ok_or(ShaderError::Unsupported {
        offset: machine.offset,
        what: "unknown opcode",
    })?;
    let fields = machine.fields(wave64);
    let Some((mut reads, writes)) = effects(&machine, &fields, name, lanes, vgprs)? else {
        return Ok(None);
    };
    for w in writes.iter().filter(|w| matches!(w, Reg::V(_))) {
        if !reads.contains(w) {
            reads.push(*w);
        }
    }
    let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
    Ok(Some(Inst {
        machine,
        fields,
        reads: unset(reads),
        writes: unset(writes),
    }))
}

/// Duplicate a join for each proven (predecessor, join, destination) edge.
/// The instructions still execute on that path and define fresh SSA values.
pub(crate) fn thread_edges(
    p: &Program,
    edges: &[(usize, usize, usize)],
) -> Result<Program, ShaderError> {
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
    }
    for &(pred, join, dest) in edges {
        let mut copy = blocks[join].clone();
        copy.exit = Exit::Jump(dest);
        let target = blocks.len();
        match &mut blocks[pred].exit {
            Exit::Jump(t) => *t = target,
            Exit::Branch { taken, not_taken } => {
                if *taken == join {
                    *taken = target;
                }
                if *not_taken == join {
                    *not_taken = target;
                }
            }
            _ => unreachable!("threading an incoming edge"),
        }
        blocks.push(copy);
    }
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(blocks, p.wave64, p.vgprs))
}

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// walk the body with EXEC clear. The body is then code every lane runs,
/// which a console wave run as two host waves needs for the barriers of its
/// exchanges and LDS accesses.
/// Vector instructions and every effect are masked by EXEC, as on the
/// console. Scalar code is not: the console takes the branch when no lane of
/// the wave is left and then runs none of the body, while here such a wave
/// would walk the body's scalar loads and loops on whatever its registers
/// hold. So the branch instruction stays where it was, as the last of a
/// block that only goes on ([`left`]): the lowering asks there whether the
/// wave has a lane left, and a wave that has none loads and stores nothing
/// behind it and leaves every loop at its next test ([`ways`]). A branch
/// whose region that cannot be done for is not left out ([`unfit`]).
/// `None` if the program has no such branch.
/// These operations change guest state not represented by the SGPR/VGPR
/// SSA graph. Until that state has its own phis, do not flatten its control flow.
fn changes_untracked_wave_state(op:Operation)->bool {
    matches!(op,Operation::SSetregB32|Operation::SSetregImm32B32|Operation::SRoundMode|Operation::SDenormMode|Operation::SCallB64)
}

fn has_local_long_call(p:&Program)->bool {
    p.blocks.iter().any(|b|b.insts.last().is_some_and(|i|i.machine.operation()==Operation::SSwappcB64
        && matches!(b.exit,Exit::Jump(t) if p.blocks[t].offset!=i.machine.offset+4)))
}

pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    if has_local_long_call(p) || p.blocks.iter().flat_map(|b|&b.insts).any(|i|changes_untracked_wave_state(i.machine.operation())) {
        return None;
    }
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b].insts.iter().all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    let which = (0..p.blocks.len())
        .filter(|&b| {
            matches!(p.blocks[b].exit, Exit::Branch { taken, .. } if ends(taken))
                && p.blocks[b].insts.last().is_some_and(|i| i.machine.operation() == Operation::SCbranchExecz)
        })
        .collect();
    strip(p, which)
}

/// `p` with the branches closing the blocks of `which` (all `s_cbranch_execz`) left out:
/// each block goes on to what followed the branch, and keeps the instruction as the mark
/// of where a wave would have left ([`left`]). Branches that turn out [`unfit`] are put
/// back, until none is. `None` if no branch is left out.
fn strip(p: &Program, mut which: Vec<usize>) -> Option<Program> {
    loop {
        if which.is_empty() {
            return None;
        }
        let mut blocks = p.blocks.clone();
        for &b in &which {
            if let Exit::Branch { not_taken, .. } = blocks[b].exit {
                blocks[b].exit = Exit::Jump(not_taken);
                // (without the repair the instruction goes, as it always did)
                if !gone_on() {
                    blocks[b].insts.pop();
                }
            }
        }
        for block in &mut blocks {
            block.phis.clear();
        }
        link(&mut blocks);
        split_irreducible(&mut blocks).ok()?;
        let stripped = rename(blocks, p.wave64, p.vgprs);
        if !gone_on() {
            return Some(stripped);
        }
        let bad = unfit(&stripped);
        if bad.is_empty() {
            return Some(stripped);
        }
        let mark = |b: usize| p.blocks[b].insts.last().map(|i| i.machine.offset);
        let before = which.len();
        which.retain(|&b| mark(b).is_none_or(|m| !bad.contains(&m)));
        if which.len() == before {
            return None;
        }
    }
}

/// Whether the stripped forms of the program being translated keep the branches they leave
/// out as marks and keep a wave with no lane left there from the region behind them: for the
/// programs `emit::by_hash::STRIPPED_GONE` names ([`with_gone`]). The stripped forms of other
/// programs leave such a wave to walk the region like any other (its scalar loads and loops on
/// whatever its registers hold).
pub(crate) fn gone_on() -> bool {
    GONE.get()
}

thread_local! {
    /// See [`gone_on`].
    static GONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with [`gone_on`] for the program being translated on this thread.
pub(crate) fn with_gone<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let before = GONE.replace(on);
    let r = f();
    GONE.set(before);
    r
}

/// The natural loops of a reducible graph: per header, the blocks of its loop (the header,
/// and every block that reaches one of its back edges without passing it).
fn loops(blocks: &[Block]) -> Vec<(usize, Vec<bool>)> {
    let n = blocks.len();
    let order = reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut out: Vec<(usize, Vec<bool>)> = Vec::new();
    for &q in &order {
        for h in blocks[q].exit.successors() {
            if index[h] > index[q] {
                continue;
            }
            let k = match out.iter().position(|l| l.0 == h) {
                Some(k) => k,
                None => {
                    let mut body = vec![false; n];
                    body[h] = true;
                    out.push((h, body));
                    out.len() - 1
                }
            };
            let body = &mut out[k].1;
            let mut stack = vec![q];
            while let Some(x) = stack.pop() {
                if body[x] || index[x] == usize::MAX {
                    continue;
                }
                body[x] = true;
                stack.extend(blocks[x].preds.iter().copied());
            }
        }
    }
    out
}

/// The way out of a loop for a lane that has no part in it: see [`ways`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Way {
    /// The successor to take.
    pub to: usize,
    /// The header of the innermost loop around the block.
    pub header: usize,
    /// The branch tests a lane mask and this is not the way of a lane outside the mask:
    /// the only way out of the loop lies behind code for lanes in the mask (a loop kept
    /// going while "no lane has found its end", whose exit test comes after the body).
    pub against: bool,
}

/// Per block closed by a conditional branch inside a loop: the successor a lane takes that
/// was out of EXEC at a branch a stripped form left out ([`left`]), whatever the branch
/// tests - so that it leaves every loop of the region at the loop's next test, having run
/// none of its body twice. Distances count blocks along edges that go on (a back edge
/// never leads out):
/// - a test of a lane mask (`execz`, `vccz`, ...): the way of a lane outside the mask, if
///   that leads out of the loop; the other one if only that does ([`Way::against`]);
/// - any other test (a scalar's; SCC of a mask operation): the way from which the loop's
///   end is nearer.
///
/// `None` where neither way leads out without a back edge or both are as long (the lane
/// may take either: it does nothing on the way), or the block is in no loop.
pub(crate) fn ways(p: &Program) -> Vec<Option<Way>> {
    let n = p.blocks.len();
    let all = loops(&p.blocks);
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let size = |l: &(usize, Vec<bool>)| l.1.iter().filter(|&&x| x).count();
    // per block: its innermost loop
    let inner: Vec<Option<usize>> =
        (0..n).map(|b| (0..all.len()).filter(|&l| all[l].1[b]).min_by_key(|&l| size(&all[l]))).collect();
    const NEVER: usize = usize::MAX;
    let mut out = vec![None; n];
    for (l, (header, body)) in all.iter().enumerate() {
        // blocks to the nearest block outside the loop, along edges that go on
        let mut far = vec![NEVER; n];
        let step = |far: &[usize], from: usize, to: usize| {
            if !body[to] {
                0
            } else if index[to] <= index[from] {
                NEVER
            } else {
                far[to]
            }
        };
        for &b in order.iter().rev().filter(|&&b| body[b]) {
            let nearest = p.blocks[b].exit.successors().into_iter().map(|t| step(&far, b, t)).min();
            far[b] = nearest.map_or(NEVER, |d| d.saturating_add(1));
        }
        for b in (0..n).filter(|&b| inner[b] == Some(l)) {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                continue;
            };
            let (t, f) = (step(&far, b, taken), step(&far, b, not_taken));
            let way = |to: usize, against: bool| Some(Way { to, header: *header, against });
            // the way of a lane that is in no mask
            let masked = match p.blocks[b].insts.last().map(Inst::name) {
                Some("s_cbranch_execz" | "s_cbranch_vccz") => Some((taken, t, not_taken, f)),
                Some("s_cbranch_execnz" | "s_cbranch_vccnz") => Some((not_taken, f, taken, t)),
                _ => None,
            };
            out[b] = match masked {
                Some((own, d, _, _)) if d != NEVER => way(own, false),
                Some((_, _, other, d)) if d != NEVER => way(other, true),
                Some(_) => None,
                None => match t.cmp(&f) {
                    std::cmp::Ordering::Less => way(taken, false),
                    std::cmp::Ordering::Greater => way(not_taken, false),
                    std::cmp::Ordering::Equal => None,
                },
            };
        }
    }
    out
}

/// The branches a stripped form left out ([`left`], by the offset of the instruction) that
/// must stay branches after all:
/// - one whose region is not all behind it (some block of the region is reached by a way
///   that does not pass the branch: the answer to "has the wave a lane left" taken at the
///   branch would not be known there);
/// - one whose region holds a loop a wave with no lane left could go round ([`ways`] sends
///   it out of the region's loops at conditional branches; a way round a loop that passes
///   none of those would be walked to the iteration limit).
fn unfit(p: &Program) -> Vec<usize> {
    let n = p.blocks.len();
    let sites = left(p);
    if sites.is_empty() {
        return Vec::new();
    }
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = idoms(&p.blocks, &order, &index);
    let ways = ways(p);
    // A stripped EXECZ branch is safe only if its region cannot reactivate
    // lanes that the original branch skipped. Restore those branches before
    // committing the transformed CFG, rather than rejecting the whole shader
    // later in settle_left. A failed proof leaves the branch intact.
    let masks = crate::structure::structure(p).ok();
    let mut bad = Vec::new();
    for site in &sites {
        let revives=masks.as_ref().is_none_or(|st| st.leaks.contains(&site.block)
            ||st.revived.iter().any(|&(b,_)|site.region[b]));
        let behind = (0..n).filter(|&x| site.region[x]).all(|mut x| {
            loop {
                if x == site.block {
                    return true;
                }
                if idom[x] == x || idom[x] == usize::MAX {
                    return false;
                }
                x = idom[x];
            }
        });
        // the ways a wave with no lane left may go, inside the region: no cycle
        let next = |x: usize| -> Vec<usize> {
            let all = match ways[x] {
                Some(w) if site.region[w.header] => vec![w.to],
                _ => p.blocks[x].exit.successors(),
            };
            all.into_iter().filter(|&t| site.region[t]).collect()
        };
        // (0 new, 1 on the stack, 2 done)
        let mut state = vec![0u8; n];
        let mut round = false;
        for start in (0..n).filter(|&x| site.region[x]) {
            if state[start] != 0 {
                continue;
            }
            let mut stack = vec![(start, 0usize)];
            state[start] = 1;
            while let Some(top) = stack.last_mut() {
                let (x, k) = *top;
                top.1 += 1;
                match next(x).get(k) {
                    Some(&t) if state[t] == 1 => round = true,
                    Some(&t) if state[t] == 0 => {
                        state[t] = 1;
                        stack.push((t, 0));
                    }
                    Some(_) => {}
                    None => {
                        state[x] = 2;
                        stack.pop();
                    }
                }
            }
        }
        if (!behind || round || revives)
            && let Some(mark) = p.blocks[site.block].insts.last()
        {
            bad.push(mark.machine.offset);
        }
    }
    bad
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing
/// else leaving the region). Every lane then walks the region with EXEC
/// clear for those that would have skipped it, and LDS accesses and
/// exchanges inside it are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left,
/// and then its scalar code does not run: a branch is kept if the code
/// after it could see that (a scalar register or SCC that the region
/// changes and the join merges with the value from before; EXEC aside,
/// which is empty either way). What the region itself would do on such a
/// wave's registers is kept from happening as for the early-outs: the
/// instruction stays as the mark ([`left`]). `None` if nothing changes.
///
/// `deep` looks closer at what the code after the branch can see. A scalar the region moves
/// away and back (the compiler parks scalars in VGPR lanes around a branch and takes them
/// back before the join, `unspill`) is the value it copies; a join nothing reads shows no
/// one the difference (a restore of EXEC that the next one overwrites reads nothing); and
/// the join may have other ways in (an inner branch that ends together with an outer one).
/// That leaves out most of the skips of the title's large lighting programs, whose bodies
/// are then code every lane runs.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    if has_local_long_call(p) || p.blocks.iter().flat_map(|b|&b.insts).any(|i|changes_untracked_wave_state(i.machine.operation())) {
        return None;
    }
    let n = p.blocks.len();
    let ends = |b: usize| {
        p.blocks[b].exit == Exit::End
            && p.blocks[b].insts.iter().all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
    };
    // Scalars moved from register to register (a scalar the compiler parked in a VGPR lane
    // comes back by such a move, `unspill`) are the value they copy.
    let mut copy: std::collections::HashMap<Value, Value> = Default::default();
    // Values something reads, directly or through joins. A scalar operation none of whose
    // results is read reads nothing either (the compiler restores EXEC from a saved mask
    // and overwrites it at once where two branches end together).
    let mut live: std::collections::HashSet<Value> = Default::default();
    let idle = |inst: &Inst, live: &std::collections::HashSet<Value>| {
        let opcode=inst.machine.operation();
        matches!(inst.fields, crate::gfx10::Fields::Sop { .. })
            && !matches!(opcode, Operation::SCallB64 | Operation::SMovreldB32 | Operation::SMovreldB64 | Operation::SMovrelsB32 | Operation::SMovrelsB64 | Operation::SMovrelsd2B32 | Operation::SRfeB64 | Operation::SSetpcB64 | Operation::SSubvectorLoopBegin | Operation::SSubvectorLoopEnd | Operation::SSwappcB64)
            && inst.writes.iter().all(|w| !live.contains(&w.1))
    };
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.machine.operation(), Operation::SMovB32 | Operation::SMovB64)
                && inst.reads.len() == inst.writes.len()
                && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
            {
                copy.extend(inst.writes.iter().zip(&inst.reads).map(|(w, r)| (w.1, r.1)));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                if !idle(inst, &live) {
                    for r in &inst.reads {
                        changed |= live.insert(r.1);
                    }
                }
            }
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    let root = |mut v: Value| {
        while deep && let Some(&c) = copy.get(&v) {
            v = c;
        }
        v
    };
    // Port of another GPL-3.0 project water mosaic fix (`water_shading:CS_TransmissionVolumetrics_Tiled`):
    // keep `s_cbranch_execz` skips whose skipped region contains a loop that never ends
    // when EXEC is empty (otherwise the watchdog aborts the tile and leaves dark 8x8
    // mosaic slabs on the water surface, Issue #24).
    let stalls = |b: usize, target: usize, first: usize, inside: &[bool]| -> bool {
        use std::collections::{BTreeMap, BTreeSet, HashSet};
        type Facts = (BTreeSet<Value>, BTreeMap<Value, bool>);
        type State = (usize, usize, Facts);
        let exec = |r: &(Reg, Value)| matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let empty_mask = |inst: &Inst, facts: &Facts, low: u8| {
            let mut dwords = inst
                .reads
                .iter()
                .filter(|r| matches!(r.0, Reg::S(c) if c == low || c == low + 1))
                .peekable();
            dwords.peek().is_some() && dwords.all(|r| facts.0.contains(&r.1))
        };
        let Some(branch) = p.blocks[b].insts.last() else {
            return false;
        };
        let mut facts: Facts = Default::default();
        facts.0.extend(branch.reads.iter().filter(|r| exec(r)).map(|r| r.1));
        if facts.0.is_empty() {
            return false;
        }
        let step = |(x, from, mut facts): State| -> (bool, Vec<State>) {
            let block = &p.blocks[x];
            let at = block.preds.iter().position(|&q| q == from);
            let merged: Vec<(Value, bool, Option<bool>)> = block
                .phis
                .iter()
                .map(|phi| match at.and_then(|at| phi.args.get(at)) {
                    Some(a) => (phi.value, facts.0.contains(a), facts.1.get(a).copied()),
                    None => (phi.value, false, None),
                })
                .collect();
            let set = |facts: &mut Facts, v: Value, empty: bool, scc: Option<bool>| {
                if empty {
                    facts.0.insert(v);
                } else {
                    facts.0.remove(&v);
                }
                match scc {
                    Some(s) => {
                        facts.1.insert(v, s);
                    }
                    None => {
                        facts.1.remove(&v);
                    }
                }
            };
            for (v, empty, scc) in merged {
                set(&mut facts, v, empty, scc);
            }
            for inst in &block.insts {
                let opcode=inst.machine.operation();
                let none = empty_mask(inst, &facts, EXEC);
                let mut empty = vec![false; inst.writes.len()];
                let mut scc = None;
                if matches!(opcode, Operation::SMovB32 | Operation::SMovB64)
                    && inst.reads.len() == inst.writes.len()
                    && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
                {
                    for (e, r) in empty.iter_mut().zip(&inst.reads) {
                        *e = facts.0.contains(&r.1);
                    }
                } else if none && opcode.mask_operation().is_some_and(|m|m.saves_exec()) {
                    let narrows=opcode.mask_operation().is_some_and(|m|m.narrows_empty_exec());
                    for (e, w) in empty.iter_mut().zip(&inst.writes) {
                        *e = match w.0 {
                            Reg::S(_) if exec(w) => narrows,
                            Reg::S(_) => true,
                            _ => false,
                        };
                    }
                    scc = narrows.then_some(false);
                } else if none && opcode.is_vector_compare() {
                    empty.fill(true);
                }
                for (e, w) in empty.into_iter().zip(&inst.writes) {
                    set(&mut facts, w.1, e, if w.0 == Reg::Scc { scc } else { None });
                }
            }
            let on = |t: usize, facts: Facts| (t != target && inside[t]).then_some((t, x, facts));
            match block.exit {
                Exit::Jump(t) => (true, on(t, facts).into_iter().collect()),
                Exit::Branch { taken, not_taken } => {
                    let decided=block.insts.last().and_then(|last| {
                        let cond=last.machine.operation().branch_condition()?;
                        let set=match cond.source {
                            BranchSource::Exec=>empty_mask(last,&facts,EXEC).then_some(false),
                            BranchSource::Vcc=>empty_mask(last,&facts,VCC).then_some(false),
                            BranchSource::Scc=>last.read(Reg::Scc).and_then(|v|facts.1.get(&v)).copied(),
                        }?;
                        Some(if cond.taken(set){taken}else{not_taken})
                    });
                    match decided {
                        Some(t) => (true, on(t, facts).into_iter().collect()),
                        None => (
                            false,
                            on(taken, facts.clone()).into_iter().chain(on(not_taken, facts)).collect(),
                        ),
                    }
                }
                Exit::End | Exit::Indirect => (false, Vec::new()),
            }
        };
        let decided_cycle = |start: State| -> bool {
            let mut seen: HashSet<State> = HashSet::new();
            let mut work = vec![start];
            let mut budget = 20_000u32;
            while let Some(start) = work.pop() {
                if !seen.insert(start.clone()) {
                    continue;
                }
                let mut chain = vec![start.clone()];
                let mut at = start;
                loop {
                    budget -= 1;
                    if budget == 0 {
                        return false;
                    }
                    let (decided, next) = step(at);
                    if !decided {
                        work.extend(next);
                        break;
                    }
                    let Some(next) = next.into_iter().next() else {
                        break;
                    };
                    if chain.contains(&next) {
                        return true;
                    }
                    if !seen.insert(next.clone()) {
                        break;
                    }
                    chain.push(next.clone());
                    at = next;
                }
            }
            false
        };
        let any_cycle = |start: State| -> bool {
            let mut visiting = HashSet::new();
            let mut finished = HashSet::new();
            let mut work = vec![(false, start)];
            let mut budget = 20_000u32;
            while let Some((leaving, state)) = work.pop() {
                if leaving {
                    visiting.remove(&state);
                    finished.insert(state);
                    continue;
                }
                if finished.contains(&state) {
                    continue;
                }
                if budget == 0 || !visiting.insert(state.clone()) {
                    return true;
                }
                budget -= 1;
                let (_, next) = step(state.clone());
                work.push((true, state));
                work.extend(next.into_iter().map(|s| (false, s)));
            }
            false
        };
        let reads_lanes = (0..n).filter(|&x| inside[x]).any(|x| {
            p.blocks[x]
                .insts
                .iter()
                .any(|i| matches!(i.machine.operation(), Operation::VReadfirstlaneB32 | Operation::VReadlaneB32))
        });
        let start: State = (first, b, facts);
        decided_cycle(start.clone()) || reads_lanes && any_cycle(start)
    };
    // The region a skip of `b` to `target` leaves out, if it is a pure skip.
    let skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return None; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return None,
                exit => stack.extend(exit.successors()),
            }
        }
        // entered only through the branch
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return None;
            }
        }
        // the join sees no scalar the region changed
        let join = &p.blocks[target];
        for phi in &join.phis {
            let scalar = match phi.reg {
                Reg::S(c) => c != 126 && c != 127,
                Reg::Scc => true,
                Reg::V(_) => false,
            };
            // (a join nothing reads shows no one the difference)
            if !scalar || deep && !live.contains(&phi.value) {
                continue;
            }
            let before: Vec<Value> =
                join.preds.iter().zip(&phi.args).filter(|(q, _)| **q == b).map(|(_, a)| root(*a)).collect();
            let within = join.preds.iter().zip(&phi.args).filter(|(q, _)| inside[**q]).map(|(_, a)| root(*a));
            if within.into_iter().any(|a| !before.contains(&a)) {
                return None;
            }
        }
        // Other ways into the join than the branch and the region (an inner branch that ends
        // together with an outer one) change nothing in that: the lanes that would have
        // skipped arrive from the region instead, with the same scalars.
        if !deep && join.preds.iter().any(|&q| q != b && !inside[q]) {
            return None;
        }
        if stalls(b, target, first, &inside) {
            return None;
        }
        Some(inside)
    };
    let which = (0..n)
        .filter(|&b| {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                return false;
            };
            p.blocks[b].insts.last().is_some_and(|i| i.machine.operation() == Operation::SCbranchExecz)
                && (ends(taken) || skipped(b, taken, not_taken).is_some())
        })
        .collect();
    strip(p, which)
}

/// An `s_cbranch_execz` that [`without_early_outs`] or [`without_skips`] left out: the
/// instruction is still the last of its block, which now only goes on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Left {
    /// The block the branch closed.
    pub block: usize,
    /// The blocks the console runs only when some lane of the wave is left at the branch:
    /// what is reachable from the block without passing the branch's target.
    pub region: Vec<bool>,
    /// The branch went to the end of the program (an early-out); else to where the region
    /// ends up anyway (a skip).
    pub ends: bool,
    /// The block the branch went to.
    pub to: Option<usize>,
}

/// The branches a stripped form of the program left out ([`Left`]), in block order. A block
/// that ends in `s_cbranch_execz` and only goes on is such a branch: [`build`] gives every
/// conditional branch two ways out.
pub(crate) fn left(p: &Program) -> Vec<Left> {
    let n = p.blocks.len();
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let (Exit::Jump(first), Some(last)) = (block.exit, block.insts.last()) else {
            continue;
        };
        if last.machine.operation() != Operation::SCbranchExecz {
            continue;
        }
        let next = last.machine.offset as i64 + 4 * last.machine.words.len() as i64;
        let target = next + 4 * i64::from(last.machine.words[0] as u16 as i16);
        let at_target = |x: usize| p.blocks[x].offset as i64 == target;
        let mut region = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if at_target(x) || region[x] {
                continue;
            }
            region[x] = true;
            stack.extend(p.blocks[x].exit.successors());
        }
        let ends = (0..n).any(|x| at_target(x) && p.blocks[x].exit == Exit::End);
        let to = (0..n).find(|&x| at_target(x));
        out.push(Left { block: b, region, ends, to });
    }
    out
}

/// Placeholder before renaming.
pub(crate) const NONE: Value = Value(u32::MAX);
/// Scalar codes 0-255 (from [`PARKED`] up: parked scalars), SCC, VGPRs 0-255.
const REGS: usize = 256 + 1 + 256;
type RegSet = [u64; REGS.div_ceil(64)];

fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(r) => 257 + usize::from(r),
    }
}

fn reg_at(i: usize) -> Reg {
    match i {
        0..256 => Reg::S(i as u8),
        256 => Reg::Scc,
        _ => Reg::V((i - 257) as u8),
    }
}

fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order.
fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    set.iter().enumerate().flat_map(|(word, &bits)| {
        let mut bits = bits;
        std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let i = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(i)
        })
    }).filter(|&i| i < REGS).map(reg_at)
}

/// `outs` is sorted by register, and holds every register live out.
fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}

/// Merge a monotonically ordered stream of register queries with sorted live-outs.
/// Missing registers keep the same sentinel as binary lookup.
fn lookup_ordered(outs: &[(Reg, Value)], reg: Reg, cursor: &mut usize) -> Value {
    while *cursor < outs.len() && outs[*cursor].0 < reg {
        *cursor += 1;
    }
    outs.get(*cursor).filter(|&&(r, _)| r == reg).map_or(NONE, |&(_, v)| v)
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match blocks[b].exit.edges().get(i).copied().flatten() {
            Some(s) if !seen[s] => {
                seen[s] = true;
                stack.push((s, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// Recomputes every block's predecessors from the exits.
fn link(blocks: &mut [Block]) {
    for block in blocks.iter_mut() {
        block.preds.clear();
    }
    for b in 0..blocks.len() {
        for s in blocks[b].exit.edges().into_iter().flatten() {
            blocks[s].preds.push(b);
        }
    }
}

/// An edge to an earlier block in reverse postorder whose target does not
/// dominate its source, if any: there the control flow is irreducible.
/// `index` is each block's position in `order`.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let &entry = order.first()?;
    let idom = idoms(blocks, order, index);
    for &b in order {
        for s in blocks[b].exit.edges().into_iter().flatten() {
            if index[s] > index[b] {
                continue;
            }
            let mut d = b;
            while d != s && d != entry {
                d = idom[d];
            }
            if d != s {
                return Some((b, s));
            }
        }
    }
    None
}

/// Each block's immediate dominator (the entry's is itself, unreachable
/// blocks' `usize::MAX`); `order` is reverse postorder, `index` each
/// block's position in it.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut idom = vec![usize::MAX; blocks.len()];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = entry;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                new = if new == usize::MAX {
                    q
                } else {
                    intersect(&idom, q, new)
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Node splitting, before SSA. While a loop is entered at several blocks
/// (a compiler-rotated loop whose peeled first test jumps into its body),
/// the entry first in reverse postorder stays the header, and another
/// entry's outside predecessors move to a copy of everything that entry
/// reaches in the loop before the header. The copies run the same
/// instructions, so behaviour is unchanged.
fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = 4 * blocks.len() + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &index) else {
            return Ok(());
        };
        let found = multi_entry_loop(blocks, &vec![true; blocks.len()]);
        let Some((region, mut entries)) = found.filter(|_| blocks.len() < limit) else {
            return Err(ShaderError::Unsupported {
                offset: blocks[from].offset,
                what: "irreducible control flow",
            });
        };
        entries.sort_by_key(|&e| index[e]);
        let (header, entry) = (entries[0], entries[1]);

        // What `entry` reaches in the loop before the header, and its copies.
        let mut copy = vec![usize::MAX; blocks.len()];
        let mut copied = Vec::new();
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            if copy[b] != usize::MAX {
                continue;
            }
            copy[b] = blocks.len() + copied.len();
            copied.push(b);
            for s in blocks[b].exit.successors() {
                if region[s] && s != header {
                    stack.push(s);
                }
            }
        }
        let retarget = |exit: &mut Exit, to: &dyn Fn(usize) -> usize| match exit {
            Exit::Jump(s) => *s = to(*s),
            Exit::Branch { taken, not_taken } => {
                *taken = to(*taken);
                *not_taken = to(*not_taken);
            }
            Exit::End | Exit::Indirect => {}
        };
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, &|s| {
                if copy[s] == usize::MAX { s } else { copy[s] }
            });
            blocks.push(block);
        }
        let outside: Vec<usize> = blocks[entry]
            .preds
            .iter()
            .copied()
            .filter(|&p| !region[p])
            .collect();
        for p in outside {
            retarget(&mut blocks[p].exit, &|s| {
                if s == entry { copy[entry] } else { s }
            });
        }
        link(blocks);
    }
}

/// A loop among the `inside` blocks entered at more than one block, with
/// its entries. Loops nested in a single-entry loop are searched with its
/// header removed, so one is found whenever the control flow is irreducible.
fn multi_entry_loop(blocks: &[Block], inside: &[bool]) -> Option<(Vec<bool>, Vec<usize>)> {
    let reach = |from: usize, forward: bool| {
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            let next = if forward {
                blocks[b].exit.successors()
            } else {
                blocks[b].preds.clone()
            };
            for n in next {
                if inside[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        seen
    };
    let mut done = vec![false; blocks.len()];
    for v in (0..blocks.len()).filter(|&v| inside[v]) {
        if done[v] {
            continue;
        }
        // Blocks on a cycle through `v`; `v` itself only if there is one.
        let (ahead, behind) = (reach(v, true), reach(v, false));
        let region: Vec<bool> = ahead.iter().zip(&behind).map(|(a, b)| a & b).collect();
        if !region[v] {
            continue;
        }
        let members = (0..blocks.len()).filter(|&b| region[b]);
        for b in members.clone() {
            done[b] = true;
        }
        let entries: Vec<usize> = members
            .filter(|&b| blocks[b].preds.iter().any(|&p| !region[p]))
            .collect();
        match entries[..] {
            [] => {}
            [header] => {
                let mut nested = region;
                nested[header] = false;
                if let Some(found) = multi_entry_loop(blocks, &nested) {
                    return Some(found);
                }
            }
            _ => return Some((region, entries)),
        }
    }
    None
}

/// Registers live into and out of each block.
fn liveness(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
    let empty = [0; REGS.div_ceil(64)];
    let mut uses = vec![empty; blocks.len()];
    let mut defs = vec![empty; blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if !contains(&defs[b], reg) {
                    insert(&mut uses[b], reg);
                }
            }
            for &(reg, _) in &inst.writes {
                insert(&mut defs[b], reg);
            }
        }
    }
    // Only a changed live-in set can invalidate predecessors. Keep the
    // reachable set explicit: predecessors of reachable blocks may be dead.
    let mut live_in = vec![empty; blocks.len()];
    let mut live_out = vec![empty; blocks.len()];
    let mut reachable = vec![false; blocks.len()];
    let mut queued = vec![false; blocks.len()];
    let mut work = Vec::with_capacity(order.len());
    for &b in order {
        reachable[b] = true;
        queued[b] = true;
        work.push(b);
    }
    while let Some(b) = work.pop() {
        queued[b] = false;
        let mut out = empty;
        for s in blocks[b].exit.edges().into_iter().flatten() {
            for (o, i) in out.iter_mut().zip(&live_in[s]) { *o |= i; }
        }
        let mut inn = empty;
        for w in 0..inn.len() { inn[w] = uses[b][w] | out[w] & !defs[b][w]; }
        live_out[b] = out;
        if inn != live_in[b] {
            live_in[b] = inn;
            for &pred in &blocks[b].preds {
                if reachable[pred] && !queued[pred] {
                    queued[pred] = true;
                    work.push(pred);
                }
            }
        }
    }
    (live_in, live_out)
}

// Compress only already established aliases; a representative may itself
// be replaced by a later pass, so every lookup still follows the chain.
fn phi_representative(replaced: &mut [Value], mut v: Value) -> Value {
    while replaced[v.0 as usize] != v {
        let parent = replaced[v.0 as usize];
        replaced[v.0 as usize] = replaced[parent.0 as usize];
        v = replaced[v.0 as usize];
    }
    v
}

/// Phis are placed for every live register at every join; those whose
/// arguments are all one value (or the phi itself) are replaced by it.
fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    let mut replaced: Vec<Value> = (0..values).map(Value).collect();

    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter_mut() {
            block.phis.retain(|phi| {
                let mut only = None;
                for &a in &phi.args {
                    let a = phi_representative(&mut replaced, a);
                    if a == phi.value || Some(a) == only {
                        continue;
                    }
                    if only.is_some() {
                        return true;
                    }
                    only = Some(a);
                }
                let Some(v) = only else { return true };
                replaced[phi.value.0 as usize] = v;
                changed = true;
                false
            });
        }
    }
    for block in blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = phi_representative(&mut replaced, *a);
            }
        }
        for inst in &mut block.insts {
            for (_, v) in &mut inst.reads {
                *v = phi_representative(&mut replaced, *v);
            }
        }
    }
}

/// Deferred memory ordering policies; must be reviewed with memory lowering.
const DROPPED: &[&str] = &[

];

/// A completion wait has no register destination. Its position must remain
/// visible to the memory stage, even when the host's SSA dependencies already
/// enforce the register hazard. This does not emulate outstanding counters.
pub(crate) fn completion_wait(op:Operation)->bool {
    matches!(op,Operation::SWaitcnt|Operation::SWaitcntVscnt|Operation::SWaitcntVmcnt|
        Operation::SWaitcntExpcnt|Operation::SWaitcntLgkmcnt|Operation::SWaitcntDepctr|Operation::SWaitIdle)
}

/// Guest scheduler/trace/cache hints have no register or memory result in
/// ordinary translated shaders. Host scheduling and tracing are independent.
/// This is NOT a claim of cycle-accurate or privileged-state equivalence.
pub(crate) fn ordinary_scheduler_hint(op:Operation)->bool {
    matches!(op,Operation::SNop|Operation::SInstPrefetch|Operation::SSetprio|
        Operation::SIncperflevel|Operation::SDecperflevel|Operation::STtracedata|
        Operation::STtracedataImm|Operation::SSleep|Operation::SWakeup|Operation::SIcacheInv)
}

/// Clause encoding: 2..63 instructions, upper bits reserved. The translated
/// runtime does not promise guest issue-group timing or memory-clause behavior.
pub(crate) fn ordinary_clause(imm:u16)->bool {
    (1..=62).contains(&imm)
}

/// Ordinary translated waves have neither a pending KILL nor HALT state.
/// Only clearing the already-clear bit is equivalent to no operation.
pub(crate) fn benign_wave_control(op:Operation,imm:u16)->bool {
    match op {
        Operation::SSethalt=>imm&!4==0,
        Operation::SSetkill=>imm==0,
        _=>false,
    }
}

/// Registers read, registers written.
type Effects = (Vec<Reg>, Vec<Reg>);

/// The registers `inst` of `p` reads as operands: its reads without the old
/// value of a VGPR it only writes.
pub(crate) fn operand_reads(p: &Program, inst: &Inst) -> Vec<Reg> {
    let lanes = 1 + u8::from(p.wave64);
    if let Some(s) = crate::emit::sites::Synthetic::of(&inst.machine) {
        return s.operand_reads(lanes);
    }
    // The original opcode alone cannot reconstruct the proven M0 range.
    // The relative instruction's saved SSA operand groups are authoritative.
    if inst.machine.operation().scalar_relative_move().is_some() {
        return inst.reads.iter().map(|&(reg,_)|reg).collect();
    }
    effects(&inst.machine, &inst.fields, inst.name(), lanes, p.vgprs)
        .ok()
        .flatten()
        .map_or_else(Vec::new, |e| e.0)
}

/// Registers an instruction reads and writes, one per dword, or `None` if
/// the IR drops it.
fn effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
) -> Result<Option<Effects>, ShaderError> {
    if DROPPED.contains(&name) {
        return Ok(None);
    }
    let opcode = inst.operation();
    // These ordinary VALU instructions have no observable register effects
    // under the current runtime policy. Keep the instruction in the IR, but
    // do not invent a dependency on EXEC. Synthetic ray-query instructions
    // have their own explicit effects and must not inherit this policy.
    // V_CLREXCP remains restricted to shaders without observable exception
    // state; this does not implement guest trap or exception semantics.
    if matches!(opcode, Operation::VNop | Operation::VPipeflush | Operation::VClrexcp)
        && crate::emit::sites::Synthetic::of(inst).is_none()
    {
        return Ok(Some((Vec::new(), Vec::new())));
    }
    if completion_wait(opcode) {
        let mut reads=Vec::new();
        if let Fields::Sop{src,..}=fields {
            for operand in src {add_regs(operand,lanes,&mut reads).map_err(|_|ShaderError::Isa{
                offset:inst.offset,reason:"wait counter source out of bounds"})?;}
        }
        return Ok(Some((reads,Vec::new())));
    }
    let unsupported = || ShaderError::Unsupported {
        offset: inst.offset,
        what: name,
    };
    let mask = |code: u8| (0..lanes).map(move |i| Reg::S(code + i));
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let regs = |op: &Operand, out: &mut Vec<Reg>| {
        add_regs(op, lanes, out).map_err(|_| ShaderError::Isa {
            offset: inst.offset,
            reason: "register range out of bounds",
        })
    };
    let vector = !matches!(
        fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    );
    match fields {
        Fields::Sop { dst, src, .. } => {
            if opcode.scalar_relative_move().is_some()
                || matches!(opcode, Operation::SSubvectorLoopBegin | Operation::SSubvectorLoopEnd)
                || opcode==Operation::SRfeB64
            {
                return Err(unsupported());
            }
            for s in src {
                regs(s, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
                // These change (or may keep) the destination's old value.
                if matches!(opcode, Operation::SBitset0B32 | Operation::SBitset0B64 | Operation::SBitset1B32 | Operation::SBitset1B64)
                    || matches!(opcode, Operation::SCmovB32 | Operation::SCmovB64 | Operation::SCmovkI32)
                    || matches!(opcode, Operation::SAddkI32 | Operation::SMulkI32)
                {
                    regs(d, &mut r)?;
                }
            }
            if matches!(opcode, Operation::SAddcU32 | Operation::SSubbU32 | Operation::SCmovkI32)
                || matches!(opcode, Operation::SCselectB32 | Operation::SCselectB64)
                || matches!(opcode, Operation::SCmovB32 | Operation::SCmovB64)
            {
                r.push(Reg::Scc);
            }
            if opcode.mask_operation().is_some_and(|m|m.changes_exec()) {
                r.extend(mask(EXEC));
                w.extend(mask(EXEC));
            }
            if writes_scc(inst.encoding, opcode) {
                w.push(Reg::Scc);
            }
        }
        Fields::Sopp { imm } => match opcode {
            // This runtime never enters a guest trap handler or resumes a
            // halted wave. Clearing an already-clear halt bit is benign;
            // setting either halt bit must remain unsupported.
            op if benign_wave_control(op,*imm) || ordinary_scheduler_hint(op) => {},
            Operation::SClause if ordinary_clause(*imm)=>{},
            op if op.branch_condition().is_some() => {
                match op.branch_condition().expect("typed branch").source {
                    BranchSource::Scc=>r.push(Reg::Scc),
                    BranchSource::Vcc=>r.extend(mask(VCC)),
                    BranchSource::Exec=>r.extend(mask(EXEC)),
                }
            }
            Operation::SCbranchCdbgsys | Operation::SCbranchCdbguser
            | Operation::SCbranchCdbgsysOrUser | Operation::SCbranchCdbgsysAndUser => {},
            Operation::SSendmsg | Operation::SSendmsghalt => r.push(Reg::S(M0)),
            Operation::SEndpgm
            | Operation::SEndpgmSaved
            | Operation::SEndpgmOrderedPsDone
            | Operation::SBranch
            | Operation::SBarrier
            | Operation::SIcacheInv
            | Operation::SWakeup
            | Operation::SRoundMode
            | Operation::SDenormMode => {}
            Operation::SCodeEnd => return Err(ShaderError::Unsupported {
                offset:inst.offset, what:"reachable illegal S_CODE_END instruction",
            }),
            Operation::STrap => return Err(ShaderError::Unsupported {
                offset:inst.offset, what:"guest trap handler context is not implemented",
            }),
            _ => return Err(unsupported()),
        },
        Fields::Smem {
            data,
            base,
            soffset,
            cache,
            ..
        } => match name {
            "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => {
                regs(data.as_ref().ok_or_else(unsupported)?, &mut w)?;
            }
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => {}
            _ if name.contains("_atomic_") => {
                regs(base,&mut r)?;regs(soffset,&mut r)?;
                let data=data.as_ref().ok_or_else(unsupported)?;
                regs(data,&mut r)?;
                if cache.glc {regs(&atomic_result(data,name),&mut w)?;}
            }
            _ if name.contains("_load_") || name.contains("_store_") => {
                regs(base, &mut r)?;
                regs(soffset, &mut r)?;
                let data = data.as_ref().ok_or_else(unsupported)?;
                regs(
                    data,
                    if name.contains("_load_") {
                        &mut w
                    } else {
                        &mut r
                    },
                )?;
            }
            _ => return Err(unsupported()),
        },
        Fields::Valu(v) => {
            let relative=opcode.vector_relative_move();
            let src_indexed=relative.is_some_and(|m|m.source);
            let dst_indexed=relative.is_some_and(|m|m.destination);
            // v[reg + M0] for any M0 that stays inside the program's VGPRs.
            let indexed = |op: &Operand, out: &mut Vec<Reg>| match *op {
                Operand::Vector { reg, .. } if u16::from(reg) < vgprs => {
                    out.extend((u16::from(reg)..vgprs).map(|r| Reg::V(r as u8)));
                    Ok(())
                }
                _ => Err(ShaderError::Isa {
                    offset: inst.offset,
                    reason: "relative VGPR base outside the program's VGPRs",
                }),
            };
            for (i, s) in v.src.iter().enumerate() {
                if i == 0 && src_indexed {
                    indexed(s, &mut r)?;
                } else {
                    regs(s, &mut r)?;
                }
            }
            // GFX10 compares into EXEC write nothing else.
            if opcode.writes_exec_compare() {
                w.extend(mask(EXEC));
            } else if let Some(d) = &v.dst {
                if dst_indexed {
                    indexed(d, &mut w)?;
                } else {
                    regs(d, &mut w)?;
                }
            }
            if let Some(c) = &v.carry {
                regs(c, &mut w)?;
            }
            match opcode {
                Operation::VDot2cF32F16|Operation::VDot4cI32I8|
                Operation::VFmacF32|Operation::VFmacF16|Operation::VPkFmacF16|
                Operation::VMacF32|Operation::VMacLegacyF32=>{
                    if let Some(d)=&v.dst {regs(d,&mut r)?;}
                }
                Operation::VSwapB32 => {
                    regs(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        regs(d, &mut r)?;
                    }
                    // Self-swap is one predicated definition, never two SSA
                    // values for the same register at one instruction.
                    let mut seen=Vec::new();
                    w.retain(|reg| {
                        if seen.contains(reg){false}else{seen.push(*reg);true}
                    });
                }
                Operation::VSwaprelB32 => {
                    indexed(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        indexed(d, &mut r)?;
                    }
                    // Overlapping ranges are one register write, not two
                    // different SSA definitions for the same dword.
                    w.sort_unstable();
                    w.dedup();
                }
                Operation::VDivFmasF32 | Operation::VDivFmasF64 => r.extend(mask(VCC)),
                _ => {}
            }
            // GFX10 out-of-range VGPR reads use VGPR0. This is a real
            // operand dependency, not an undefined value or constant zero.
            if src_indexed {r.push(Reg::V(0));}
            // A half write reads the other half even when EXEC is full.
            // Operand-only analyses (uniform values, resource expressions)
            // must not mistake this for a complete replacement of the VGPR.
            let half_write=matches!(opcode,
                Operation::VCvtF16F32|Operation::VCvtF16U16|Operation::VCvtF16I16|
                Operation::VCvtU16F16|Operation::VCvtI16F16|Operation::VCvtNormI16F16|
                Operation::VCvtNormU16F16|Operation::VFrexpMantF16|Operation::VFrexpExpI16F16|
                Operation::VDivFixupF16|Operation::VLdexpF16|Operation::VAddF16|
                Operation::VSubF16|Operation::VSubrevF16|Operation::VMulF16|Operation::VMaxF16|
                Operation::VMinF16|Operation::VFmaF16|Operation::VFmamkF16|Operation::VFmaakF16|
                Operation::VFmacF16|Operation::VMax3F16|Operation::VMin3F16|Operation::VMed3F16|
                Operation::VRcpF16|Operation::VSqrtF16|Operation::VRsqF16|Operation::VLogF16|
                Operation::VExpF16|Operation::VFractF16|Operation::VTruncF16|Operation::VFloorF16|
                Operation::VCeilF16|Operation::VRndneF16|Operation::VSinF16|Operation::VCosF16|
                Operation::VAddNcU16|Operation::VAddNcI16|Operation::VSubNcU16|Operation::VSubNcI16|
                Operation::VMulLoU16|Operation::VMadU16|Operation::VMadI16|Operation::VLshlrevB16|
                Operation::VLshrrevB16|Operation::VAshrrevI16|Operation::VMaxU16|Operation::VMinU16|
                Operation::VMaxI16|Operation::VMinI16|Operation::VMin3U16|Operation::VMax3U16|
                Operation::VMed3U16|Operation::VMin3I16|Operation::VMax3I16|Operation::VMed3I16|
                Operation::VFmaMixloF16|Operation::VFmaMixhiF16);
            let preserves=match v.sdwa {
                Some(sd)=>sd.dst_sel<6&&sd.dst_unused==2,
                None=>half_write,
            };
            if preserves {
                if let Some(d @ Operand::Vector{..})=&v.dst {regs(d,&mut r)?;}
            }
            // Relative writes preserve every unselected destination even
            // with full EXEC. Keep these dependencies in operand_reads(),
            // not just the predicated-write reads added during SSA build.
            if dst_indexed || relative.is_some_and(|m|m.swap) {
                r.extend(w.iter().copied().filter(|r|matches!(r,Reg::V(_))));
            }
            if matches!(opcode, Operation::VInterpMovF32 | Operation::VInterpP1F32 | Operation::VInterpP1llF16 | Operation::VInterpP1lvF16 | Operation::VInterpP2F16 | Operation::VInterpP2F32) || src_indexed || dst_indexed {
                r.push(Reg::S(M0));
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            regs(src, &mut r)?;
            r.push(Reg::S(M0));
            regs(dst, &mut w)?;
        }
        Fields::Ds {
            dst,
            addr,
            data,
            gds,
            ..
        } => {
            for o in addr.iter().chain(data) {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
                if name.starts_with("ds_read") && name.contains("_d16") {regs(d,&mut r)?;}
            }
            if *gds
                || name.starts_with("ds_gws")
                || name.contains("addtid")
                || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
            {
                r.push(Reg::S(M0));
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            lds,
            cache,
            ..
        } => {
            if *offen || *idxen {
                regs(addr, &mut r)?;
            }
            regs(rsrc, &mut r)?;
            regs(soffset, &mut r)?;
            if *lds {
                r.push(Reg::S(M0));
            }
            if let Some(d) = data {
                if name.contains("_load_") {
                    if !lds {
                        regs(d, &mut w)?;
                        if matches!(name,"buffer_load_ubyte_d16"|"buffer_load_ubyte_d16_hi"|"buffer_load_sbyte_d16"|"buffer_load_sbyte_d16_hi"|"buffer_load_short_d16"|"buffer_load_short_d16_hi"|"buffer_load_format_d16_hi_x") {
                            regs(d,&mut r)?;
                        }
                    }
                } else if name.contains("_store_") {
                    regs(d, &mut r)?;
                } else if name.contains("_atomic_") {
                    regs(d, &mut r)?;
                    if cache.glc {
                        regs(&atomic_result(d, name), &mut w)?;
                    }
                } else {
                    return Err(unsupported());
                }
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            cache,
            ..
        } => {
            for a in addr.iter().chain([rsrc]).chain(sampler) {
                regs(a, &mut r)?;
            }
            if name.contains("_store") {
                regs(data, &mut r)?;
            } else if name.contains("_atomic_") {
                regs(data, &mut r)?;
                if cache.glc {
                    regs(&atomic_result(data, name), &mut w)?;
                }
            } else {
                regs(data, &mut w)?;
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            for o in [addr, data, saddr].into_iter().flatten() {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                if (name.starts_with("global_load_") || name.starts_with("flat_load_") || name.starts_with("scratch_load_")) && name.contains("_d16") {
                    regs(d, &mut r)?;
                }
                regs(d, &mut w)?;
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                regs(s, &mut r)?;
            }
        }
    }
    if vector {
        r.extend(mask(EXEC));
    }
    dedup_register_reads(&mut r);
    Ok(Some((r, w)))
}

/// Deduplicate physical and parked register reads in first-use order.
/// The fixed register universe needs only 9 u64 words (no heap allocation).
fn dedup_register_reads(reads: &mut Vec<Reg>) {
    let mut seen: RegSet = [0; REGS.div_ceil(64)];
    reads.retain(|&reg| {
        if contains(&seen, reg) { return false; }
        insert(&mut seen, reg);
        true
    });
}

#[cfg(test)]
mod nte2_read_dedup_tests {
    use super::*;
    #[test]
    fn preserves_first_use_and_all_register_classes() {
        let all: Vec<Reg> = (0..REGS).map(reg_at).collect();
        let mut input = Vec::new();
        for &r in all.iter().rev() { input.extend([r, r]); }
        input.extend(all.iter().copied());
        dedup_register_reads(&mut input);
        assert_eq!(input, all.iter().rev().copied().collect::<Vec<_>>());
        let mut empty = Vec::new();
        dedup_register_reads(&mut empty);
        assert!(empty.is_empty());
    }
}

/// Scalar ALU opcodes that set SCC (carry, overflow, comparison, or "result
/// is not zero").
fn writes_scc(encoding: gfx10::Encoding, opcode: Operation) -> bool {
    use gfx10::Encoding::*;
    match encoding {
        Sopc => true,
        Sopk => matches!(opcode, Operation::SAddkI32 | Operation::SCmpkEqI32 | Operation::SCmpkEqU32 | Operation::SCmpkGeI32 | Operation::SCmpkGeU32 | Operation::SCmpkGtI32 | Operation::SCmpkGtU32 | Operation::SCmpkLeI32 | Operation::SCmpkLeU32 | Operation::SCmpkLgI32 | Operation::SCmpkLgU32 | Operation::SCmpkLtI32 | Operation::SCmpkLtU32),
        _ => matches!(opcode, Operation::SAbsI32 | Operation::SAbsdiffI32 | Operation::SAddI32 | Operation::SAddU32 | Operation::SAddcU32 | Operation::SAndB32 | Operation::SAndB64 | Operation::SAndSaveexecB32 | Operation::SAndSaveexecB64 | Operation::SAndn1SaveexecB32 | Operation::SAndn1SaveexecB64 | Operation::SAndn1WrexecB32 | Operation::SAndn1WrexecB64 | Operation::SAndn2B32 | Operation::SAndn2B64 | Operation::SAndn2SaveexecB32 | Operation::SAndn2SaveexecB64 | Operation::SAndn2WrexecB32 | Operation::SAndn2WrexecB64 | Operation::SAshrI32 | Operation::SAshrI64 | Operation::SBcnt0I32B32 | Operation::SBcnt0I32B64 | Operation::SBcnt1I32B32 | Operation::SBcnt1I32B64 | Operation::SBfeI32 | Operation::SBfeI64 | Operation::SBfeU32 | Operation::SBfeU64 | Operation::SLshl1AddU32 | Operation::SLshl2AddU32 | Operation::SLshl3AddU32 | Operation::SLshl4AddU32 | Operation::SLshlB32 | Operation::SLshlB64 | Operation::SLshrB32 | Operation::SLshrB64 | Operation::SMaxI32 | Operation::SMaxU32 | Operation::SMinI32 | Operation::SMinU32 | Operation::SNandB32 | Operation::SNandB64 | Operation::SNandSaveexecB32 | Operation::SNandSaveexecB64 | Operation::SNorB32 | Operation::SNorB64 | Operation::SNorSaveexecB32 | Operation::SNorSaveexecB64 | Operation::SNotB32 | Operation::SNotB64 | Operation::SOrB32 | Operation::SOrB64 | Operation::SOrSaveexecB32 | Operation::SOrSaveexecB64 | Operation::SOrn1SaveexecB32 | Operation::SOrn1SaveexecB64 | Operation::SOrn2B32 | Operation::SOrn2B64 | Operation::SOrn2SaveexecB32 | Operation::SOrn2SaveexecB64 | Operation::SQuadmaskB32 | Operation::SQuadmaskB64 | Operation::SSubI32 | Operation::SSubU32 | Operation::SSubbU32 | Operation::SWqmB32 | Operation::SWqmB64 | Operation::SXnorB32 | Operation::SXnorB64 | Operation::SXnorSaveexecB32 | Operation::SXnorSaveexecB64 | Operation::SXorB32 | Operation::SXorB64 | Operation::SXorSaveexecB32 | Operation::SXorSaveexecB64),
    }
}

/// What an atomic with `glc` returns: the old value (for compare-and-swap,
/// half the data operand).
fn atomic_result(data: &Operand, name: &str) -> Operand {
    match *data {
        Operand::Vector { reg, dwords } if name.contains("cmpswap") => Operand::Vector {
            reg,
            dwords: dwords / 2,
        },
        Operand::Scalar {code,dwords} if name.contains("cmpswap")=>Operand::Scalar{code,dwords:dwords/2},
        op => op,
    }
}

/// Appends the register dwords an operand names; reading `vccz`, `execz`,
/// `scc` or `lds_direct` reads the register behind it.
fn add_regs(op: &Operand, lanes: u8, out: &mut Vec<Reg>) -> Result<(), ()> {
    match *op {
        Operand::Scalar { code, .. } if code == gfx10::NULL => {}
        Operand::Scalar { code, dwords } => {
            let end = u16::from(code) + u16::from(dwords);
            // A machine operand ends within the machine's codes, a parked
            // scalar (`unspill`) within those past them.
            let limit = if code < PARKED { 128 } else { 256 };
            if end > limit {
                return Err(());
            }
            out.extend((u16::from(code)..end).map(|c| Reg::S(c as u8)));
        }
        Operand::Vector { reg, dwords } => {
            if u16::from(reg) + u16::from(dwords) > 256 {
                return Err(());
            }
            out.extend((0..dwords).map(|i| Reg::V(reg + i)));
        }
        Operand::Const(251) => out.extend((0..lanes).map(|i| Reg::S(VCC + i))),
        Operand::Const(252) => out.extend((0..lanes).map(|i| Reg::S(EXEC + i))),
        Operand::Const(253) => out.push(Reg::Scc),
        Operand::Const(254) => out.push(Reg::S(M0)),
        Operand::Const(_) | Operand::Literal(_) | Operand::Attr { .. } => {}
    }
    Ok(())
}


#[cfg(test)]
mod nte2_scalar_ssa_regression_tests {
    use super::*;

    fn decoded(word:u32)->Program {
        let code:Vec<u8>=[word,0xbf81_0000u32].into_iter().flat_map(u32::to_le_bytes).collect();
        build(&code,false,16).expect("valid scalar instruction")
    }

    #[test]
    fn explicit_noops_and_non_debug_branches() {
        for (word,op) in [(0xb080_0001,Operation::SVersion),
                          (0x7e00_0000,Operation::VNop),
                          (0x7e00_3600,Operation::VPipeflush)] {
            let p=decoded(word);
            let inst=p.blocks.iter().flat_map(|b|&b.insts)
                .find(|i|i.machine.operation()==op).expect("explicit instruction");
            assert!(inst.writes.is_empty());
        }
        for opcode in 0x17..=0x1a {
            // No guest debugger: taken branch would reach an invalid offset.
            let p=decoded(0xbf80_0000|opcode<<16|0x7fff);
            assert_eq!(p.blocks.len(),1);
        }
        let code:Vec<u8>=[0xbf92_0001u32,0xbf81_0000].into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(matches!(build(&code,false,16),Err(ShaderError::Unsupported{what:"guest trap handler context is not implemented",..})));
    }

    #[test]
    fn ordinary_scheduler_hints_and_exception_clear_have_no_register_effect() {
        for opcode in [0u32,3,14,15,19,20,21,22,32,40] {
            let p=decoded(0xbf80_0000|opcode<<16|1);
            let i=&p.blocks[0].insts[0];
            assert!(ordinary_scheduler_hint(i.machine.operation()));
            assert!(i.reads.is_empty()&&i.writes.is_empty());
        }
        // Code-end padding after a real exit is not reachable; execution of
        // the same opcode is illegal, not a successful termination.
        let words=[0xbf9f_0000u32,0xbf81_0000];
        let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(matches!(build(&code,false,16),Err(ShaderError::Unsupported{what:"reachable illegal S_CODE_END instruction",..})));
        let words=[0xbf81_0000u32,0xbf9f_0000];
        let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(build(&code,false,16).is_ok());
        for wave64 in [false, true] {
            for (word, op) in [(0x7e00_0000u32, Operation::VNop),
                               (0x7e00_3600, Operation::VPipeflush),
                               (0x7e00_8200, Operation::VClrexcp)] {
                let code: Vec<u8> = [word, 0xbf81_0000].into_iter()
                    .flat_map(u32::to_le_bytes).collect();
                let p = build(&code, wave64, 16).expect("ordinary vector hint");
                let i = &p.blocks[0].insts[0];
                assert_eq!(i.machine.operation(), op);
                assert!(i.reads.is_empty() && i.writes.is_empty(), "{op:?}, wave64={wave64}");
                assert!(operand_reads(&p, i).is_empty());
                let rebuilt = inst_of(i.machine.clone(), wave64, 16).unwrap().unwrap();
                assert!(rebuilt.reads.is_empty() && rebuilt.writes.is_empty());
            }
            // Real VALU writes still depend on EXEC and preserve inactive lanes.
            let code: Vec<u8> = [0x7e0a_0307u32, 0xbf81_0000].into_iter()
                .flat_map(u32::to_le_bytes).collect();
            let p = build(&code, wave64, 16).expect("ordinary vector move");
            let i = &p.blocks[0].insts[0];
            assert_eq!(i.machine.operation(), Operation::VMovB32);
            assert!(i.read(Reg::S(EXEC)).is_some());
            assert_eq!(i.read(Reg::S(EXEC+1)).is_some(), wave64);
            assert!(i.read(Reg::V(7)).is_some());
            assert!(i.read(Reg::V(5)).is_some());
            assert!(i.write(Reg::V(5)).is_some());
        }
    }

    #[test]
    fn clause_policy_is_explicit_and_checks_length() {
        for imm in 0..=u16::MAX {
            assert_eq!(ordinary_clause(imm),(1..=62).contains(&imm));
        }
        let words=[0xbfa1_0001u32,0x7e00_0200,0x7e02_0200,0xbf81_0000];
        let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p=build(&code,false,16).unwrap();
        assert_eq!(p.blocks[0].insts[0].machine.operation(),Operation::SClause);
    }

    #[test]
    fn mode_writes_prevent_untracked_branch_flattening() {
        for word in [0xbfa4_0001u32,0xbfa5_0003] {
            let words=[0xbf88_0001u32,word,0xbf81_0000];
            let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&code,false,16).unwrap();
            assert!(without_early_outs(&p).is_none());
            assert!(without_skips(&p,true).is_none());
        }
    }

    #[test]
    fn conditional_moves_read_old_destination_and_scc() {
        for (word,op,width) in [
            (0xbe84_0506,Operation::SCmovB32,1u8),
            (0xbe84_0606,Operation::SCmovB64,2),
            (0xb104_ff80,Operation::SCmovkI32,1),
        ] {
            let p=decoded(word);
            let i=p.blocks.iter().flat_map(|b|b.insts.iter())
                .find(|i|i.machine.operation()==op).expect("conditional move");
            assert!(i.read(Reg::Scc).is_some());
            assert!(i.write(Reg::Scc).is_none());
            for k in 0..width {
                assert!(i.read(Reg::S(4+k)).is_some(),"old destination");
                assert!(i.write(Reg::S(4+k)).is_some(),"new destination");
            }
            if op!=Operation::SCmovkI32 {
                for k in 0..width { assert!(i.read(Reg::S(6+k)).is_some(),"source"); }
            }
        }
    }

    #[test]
    fn m0_conditional_and_bit_facts_contain_every_possible_value() {
        fn contains(f:M0Fact,x:u32)->bool {
            match f { M0Fact::Exact(v)=>x==v,_=>x&!f.bits()==0 }
        }
        for a in 0..=63u32 {for b in 0..=63u32 {
            let f=M0Fact::from_bits(a);let g=M0Fact::from_bits(b);
            for x in 0..=a {if x&!a!=0 {continue;}
                assert!(contains(f.unary(Operation::SBcnt1I32B32),x.count_ones()));
                assert!(contains(f.unary(Operation::SBrevB32),x.reverse_bits()));
                for y in 0..=b {if y&!b!=0 {continue;}
                    assert!(contains(f.merge(g),x));
                    assert!(contains(f.merge(g),y));
                    assert!(contains(f.unsigned_min_max(g,false),x.min(y)));
                    assert!(contains(f.unsigned_min_max(g,true),x.max(y)));
                    let bit=1u32<<(y&31);
                    assert!(contains(f.bit_update(g,true),x|bit));
                    assert!(contains(f.bit_update(g,false),x&!bit));
                }
            }
        }}
        assert_eq!(M0Fact::Exact(7).merge(M0Fact::Exact(7)),M0Fact::Exact(7));
        assert_eq!(M0Fact::Exact(5).bit_update(M0Fact::Exact(32),false),M0Fact::Exact(4));
        assert_eq!(M0Fact::Unknown.unsigned_min_max(M0Fact::Exact(15),false),M0Fact::Bits(15));
        assert_eq!(M0Fact::Exact(0).unary(Operation::SBcnt0I32B32),M0Fact::Exact(32));
    }

    #[test]
    fn constant_relative_scalar_moves_normalize_before_ssa() {
        let cases=[
            (0x2e,10,7,5,17,5,1),
            (0x2f,10,6,4,16,4,2),
            (0x30,10,7,5,7,15,1),
            (0x31,10,6,4,6,14,2),
            (0x49,(20<<16)|10,7,5,17,25,1),
        ];
        for (op,m0,src,dst,actual_src,actual_dst,width) in cases {
            let words=[0xbefc_03ffu32,m0,0xbe80_0000|(dst<<16)|(op<<8)|src,0xbf81_0000];
            let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&code,false,16).expect("constant relative move");
            let i=p.blocks.iter().flat_map(|b|b.insts.iter()).find(|i|i.machine.offset==8).unwrap();
            assert_eq!(i.machine.operation(),if width==2 {Operation::SMovB64}else{Operation::SMovB32});
            for k in 0..width {
                assert!(i.read(Reg::S(actual_src+k)).is_some());
                assert!(i.write(Reg::S(actual_dst+k)).is_some());
            }
            assert_eq!(i.reads.len(),usize::from(width));
            assert_eq!(i.writes.len(),usize::from(width));
            assert!(i.write(Reg::Scc).is_none());
        }
    }

    #[test]
    fn relative_scalar_moves_reject_unproven_or_invalid_indices() {
        let movrel=0xbe85_2e07u32;
        let movrel64=0xbe84_2f06u32;
        let check=|words:&[u32]|{
            let code:Vec<u8>=words.iter().copied().flat_map(u32::to_le_bytes).collect();
            assert!(matches!(build(&code,false,16),Err(ShaderError::Unsupported{..})));
        };
        check(&[movrel,0xbf81_0000]); // no M0 proof
        check(&[0xbefc_038a,0xbefc_0301,movrel,0xbf81_0000]); // dynamic overwrite
        check(&[0xbefc_03ff,u32::MAX,movrel,0xbf81_0000]); // overflow
        check(&[0xbefc_038b,movrel64,0xbf81_0000]); // odd pair index
        check(&[0xbefc_03ff,100,movrel,0xbf81_0000]); // outside SGPR bank
        check(&[0xbefc_038a,0xbf82_0000,movrel,0xbf81_0000]); // new block
    }

    #[test]
    fn relative_m0_proof_survives_a_local_sgpr_copy() {
        let words=[0x8708_ff00u32,5,0xbefc_0308,0xbe85_2e07,0xbf81_0000];
        let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p=build(&bytes,false,16).expect("M0 from bounded ordinary SGPR");
        let i=p.blocks.iter().flat_map(|b|b.insts.iter()).find(|i|i.machine.offset==12).unwrap();
        for r in [7,8,11,12] {assert!(i.read(Reg::S(r)).is_some());}
        assert!(i.read(Reg::S(9)).is_none());
        // A write from an unproven source must kill s8's fact.
        let words=[0x8708_ff00u32,5,0xbe88_0301,0xbefc_0308,0xbe85_2e07,0xbf81_0000];
        let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(matches!(build(&bytes,false,16),Err(ShaderError::Unsupported{..})));
    }

    #[test]
    fn binary64_compares_keep_full_source_pairs_and_mask_destinations() {
        for wave64 in [false,true] {
            for (code,operation,class,exec) in [
                (0x022u32,Operation::VCmpEqF64,false,false),
                (0xa8,Operation::VCmpClassF64,true,false),
                (0x032,Operation::VCmpxEqF64,false,true),
                (0xb8,Operation::VCmpxClassF64,true,true),
            ] {
                let words=[0x7c00_0000|(code<<17)|(8<<9)|(256+4),0xbf81_0000];
                let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&bytes,wave64,16).expect("binary64 compare");
                let i=&p.blocks[0].insts[0];
                assert_eq!(i.machine.operation(),operation);
                let operands=operand_reads(&p,i);
                for r in [4,5,8] {assert!(operands.contains(&Reg::V(r)));}
                assert_eq!(operands.contains(&Reg::V(9)),!class);
                let mask=if exec{EXEC}else{VCC};
                assert!(i.write(Reg::S(mask)).is_some());
                assert_eq!(i.write(Reg::S(mask+1)).is_some(),wave64);
            }
        }
    }

    #[test]
    fn trig_preop_uses_one_wide_and_one_word_source() {
        for wave64 in [false,true] {
            let words=[0xd400_0000u32|(0x174<<16)|4,(256+4)|((256+8)<<9),0xbf81_0000];
            let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&bytes,wave64,16).expect("trig preop aliases wide source");
            let i=&p.blocks[0].insts[0];
            assert_eq!(i.machine.operation(),Operation::VTrigPreopF64);
            let operands=operand_reads(&p,i);
            for r in [4,5,8] {assert!(operands.contains(&Reg::V(r)));}
            assert!(!operands.contains(&Reg::V(9)));
            for r in [4,5] {assert!(i.read(Reg::V(r)).is_some()&&i.write(Reg::V(r)).is_some());}
        }
    }

    #[test]
    fn binary64_unary_ops_preserve_operand_and_destination_widths() {
        for wave64 in [false,true] {
            for (op,operation,wide) in [
                (0x17u32,Operation::VTruncF64,true),
                (0x18,Operation::VCeilF64,true),
                (0x19,Operation::VRndneF64,true),
                (0x1a,Operation::VFloorF64,true),
                (0x3c,Operation::VFrexpExpI32F64,false),
                (0x3d,Operation::VFrexpMantF64,true),
                (0x2f,Operation::VRcpF64,true),
                (0x31,Operation::VRsqF64,true),
                (0x34,Operation::VSqrtF64,true),
                (0x3e,Operation::VFractF64,true),
            ] {
                // Deliberately alias the input pair for a legal even destination.
                let words=[0x7e00_0000|(4<<17)|(op<<9)|(256+4),0xbf81_0000];
                let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&bytes,wave64,16).expect("binary64 unary operation");
                let i=&p.blocks[0].insts[0];
                assert_eq!(i.machine.operation(),operation);
                let reads=operand_reads(&p,i);
                assert!(reads.contains(&Reg::V(4))&&reads.contains(&Reg::V(5)));
                assert!(i.write(Reg::V(4)).is_some());
                assert_eq!(i.write(Reg::V(5)).is_some(),wide);
                assert!(i.read(Reg::V(4)).is_some()&&i.read(Reg::V(5)).is_some());
            }
        }
    }

    #[test]
    fn float_atomic_operands_and_scalar_store_ssa() {
        for wave64 in [false,true] {
            for (head,tail,op) in [
                (0xd8000000u32|(0x31<<18),(5<<24)|(7<<16)|(6<<8)|2,Operation::DsCmpstRtnF32),
                (0xe0000000u32|(0x3e<<18)|(1<<14)|(1<<12),(128<<24)|(6<<8)|2,Operation::BufferAtomicFcmpswap),
                (0xdc000000u32|(0x3e<<18)|(1<<16)|(2<<14),(5<<24)|(u32::from(gfx10::NULL)<<16)|(6<<8)|2,Operation::GlobalAtomicFcmpswap),
            ] {
                let code:Vec<u8>=[head,tail,0xbf810000].into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&code,wave64,16).expect("float atomic operands");
                let i=&p.blocks[0].insts[0];
                assert_eq!(i.machine.operation(),op);
                assert!(i.read(Reg::V(6)).is_some()&&i.read(Reg::V(7)).is_some());
                let dst=if op==Operation::BufferAtomicFcmpswap{6}else{5};
                assert!(i.write(Reg::V(dst)).is_some());
                assert!(!i.write(Reg::V(dst+1)).is_some());
            }
            for (opcode,n) in [(0x10,1u8),(0x11,2),(0x12,4)] {
                let head=0xf4000000u32|(opcode<<18)|(8<<6)|1;
                let tail=u32::from(gfx10::NULL)<<25;
                let code:Vec<u8>=[head,tail,0xbf810000].into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&code,wave64,16).expect("scalar store operands");
                let i=&p.blocks[0].insts[0];
                assert!(i.writes.is_empty());
                for k in 0..n { assert!(i.read(Reg::S(8+k)).is_some()); }
                assert!(i.read(Reg::S(2)).is_some()&&i.read(Reg::S(3)).is_some());
            }
        }
    }

    #[test]
    fn memory_half_loads_preserve_old_register_independent_of_exec() {
        for wave64 in [false,true] {
            // DS: v5 result, v2 address. MUBUF: v5 result, v2 address,
            // s[0:3] resource, inline zero soffset; offen.
            for (head,tail,preserve) in [
                (0xd8000000u32|(0xa2<<18), (5<<24)|2, true),
                (0xd8000000u32|(0xa7<<18), (5<<24)|2, true),
                (0xd8000000u32|(0x36<<18), (5<<24)|2, false),
                (0xe0000000u32|(0x20<<18)|(1<<12), (128<<24)|(5<<8)|2, true),
                (0xe0000000u32|(0x25<<18)|(1<<12), (128<<24)|(5<<8)|2, true),
                (0xe0000000u32|(0x0c<<18)|(1<<12), (128<<24)|(5<<8)|2, false),
            ] {
                let code:Vec<u8>=[head,tail,0xbf810000].into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&code,wave64,16).expect("memory operand regression");
                let i=&p.blocks[0].insts[0];
                assert!(i.write(Reg::V(5)).is_some());
                assert_eq!(operand_reads(&p,i).contains(&Reg::V(5)),preserve);
            }
        }
    }
    #[test]
    fn partial_half_writes_are_explicit_operands_in_both_wave_sizes() {
        for wave64 in [false,true] {
            for (op,preserves) in [(0x0au32,true),(0x59,true),(0x62,false),(0x01,false)] {
                let words=[0x7e00_0000|(5<<17)|(op<<9)|(256+7),0xbf81_0000];
                let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&bytes,wave64,16).expect("half or full VGPR write");
                let i=&p.blocks[0].insts[0];
                assert!(i.write(Reg::V(5)).is_some());
                assert!(i.read(Reg::V(5)).is_some(),"EXEC preservation");
                assert_eq!(operand_reads(&p,i).contains(&Reg::V(5)),preserves);
            }
        }
    }

    #[test]
    fn local_call_edges_preserve_private_link_pair() {
        let call=0xb0000000u32|(0x16<<23)|(8<<16)|2;
        let ret=0xbe800000u32|(0x20<<8)|8;
        let end=0xbf810000u32;
        // 0:call 12; 4: ordinary continuation; 8:end; 12:branch to 20;
        // 16:return; 20:return. Both returns target offset 4.
        let words=[call,0xbe800380, end,0xbf840001,ret,ret];
        let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        for wave64 in [false,true] {
            let p=build(&code,wave64,16).unwrap();
            let block=|offset|p.blocks.iter().position(|b|b.offset==offset).unwrap();
            let c=&p.blocks[block(0)];
            assert_eq!(c.exit,Exit::Jump(block(12)));
            let call=&c.insts[0];
            assert!(call.write(Reg::Scc).is_none());
            for offset in [16,20] {
                let b=&p.blocks[block(offset)];
                assert_eq!(b.exit,Exit::Jump(block(4)));
                for reg in [Reg::S(8),Reg::S(9)] {
                    assert_eq!(b.insts.last().unwrap().read(reg),call.write(reg));
                }
            }
            let mut bad=words;
            bad[1]=0xbe800308; // leak private link as an integer
            let bytes:Vec<u8>=bad.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(build(&bytes,wave64,16).is_err());
            let mut bad=words;bad[5]=ret+2; // wrong return pair
            let bytes:Vec<u8>=bad.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(build(&bytes,wave64,16).is_err());
            let mut bad=words;bad[1]=0xbf820001; // external entry into callee
            let bytes:Vec<u8>=bad.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(build(&bytes,wave64,16).is_err());
        }
    }

    #[test]
    fn local_long_calls_require_the_complete_pc_pair() {
        let get=0xbe800000u32|(4<<16)|(0x1f<<8);
        let low=0x80000000u32|(4<<16)|(255<<8)|4;
        let high=0x80000000u32|(4<<23)|(5<<16)|(128<<8)|5;
        let call=0xbe800000u32|(8<<16)|(0x21<<8)|4;
        let ret=0xbe800000u32|(0x20<<8)|8;
        let end=0xbf810000u32;
        // GETPC yields byte 4; target=24; continuation=20.
        let words=[get,low,20,high,call,end,ret];
        let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
        for wave64 in [false,true] {
            let p=build(&code,wave64,16).unwrap();
            let block=|offset|p.blocks.iter().position(|b|b.offset==offset).unwrap();
            let b=&p.blocks[block(0)];
            assert_eq!(b.exit,Exit::Jump(block(24)));
            assert_eq!(p.blocks[block(24)].exit,Exit::Jump(block(20)));
            let mut bad=words;bad[3]^=1<<8; // nonzero high addend
            let code:Vec<u8>=bad.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&code,wave64,16).unwrap();
            assert!(!p.blocks.iter().any(|b|b.offset==24));
        }
    }

    #[test]
    fn completion_waits_survive_ssa_without_register_writes() {
        for wave64 in [false,true] {
            for word in [0xbf8c0000u32,0xbfa20000,0xbfa30000,
                0xb0000000|(0x17<<23)|(3<<16),0xb0000000|(0x18<<23)|(3<<16),
                0xb0000000|(0x19<<23)|(3<<16),0xb0000000|(0x1a<<23)|(3<<16)] {
                let code:Vec<u8>=[word,0xbf810000].into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&code,wave64,16).unwrap();
                let i=&p.blocks[0].insts[0];
                assert!(completion_wait(i.machine.operation()));
                assert!(i.writes.is_empty());
                if i.machine.encoding==gfx10::Encoding::Sopk {assert!(i.read(Reg::S(3)).is_some());}
            }
        }
    }

    #[test]
    fn clear_halt_is_admitted_but_traps_and_active_halt_are_not() {
        for wave64 in [false,true] {
            for (word,ok) in [(0xbf8d_0000u32,true),(0xbf8d_0004,true),(0xbf8d_0001,false),
                (0xbf8d_0005,false),(0xbf8b_0001,false),(0xbf92_0002,false)] {
                let bytes:Vec<u8>=[word,0xbf81_0000].into_iter().flat_map(u32::to_le_bytes).collect();
                assert_eq!(build(&bytes,wave64,16).is_ok(),ok,"word={word:x}");
            }
        }
    }

    #[test]
    fn sdwa_half_preserve_dependency_is_distinct_from_exec_guard() {
        for wave64 in [false,true] {for sel in [4u32,5] {for policy in 0..3u32 {
            let words=[0x7e00_0000u32|(5<<17)|(0x0a<<9)|0xf9,
                7|(sel<<8)|(policy<<11)|(6<<16),0xbf81_0000];
            let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&bytes,wave64,16).expect("SDWA half conversion");
            let i=&p.blocks[0].insts[0];
            assert_eq!(i.machine.operation(),Operation::VCvtF16F32);
            assert!(i.read(Reg::V(5)).is_some());
            assert_eq!(operand_reads(&p,i).contains(&Reg::V(5)),policy==2);
            assert!(i.read(Reg::S(EXEC)).is_some());
        }}}
    }

    #[test]
    fn dot_accumulators_are_explicit_operands_in_ssa() {
        for (opcode,op) in [(2u32,Operation::VDot2cF32F16),(13,Operation::VDot4cI32I8)] {
            let words=[(opcode<<25)|(5<<17)|(6<<9)|(256+7),0xbf81_0000];
            let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&bytes,false,16).expect("accumulating dot");
            let i=&p.blocks[0].insts[0];
            assert_eq!(i.machine.operation(),op);
            assert!(operand_reads(&p,i).contains(&Reg::V(5)));
            assert!(i.read(Reg::V(5)).is_some());
            assert!(i.write(Reg::V(5)).is_some());
        }
    }

    #[test]
    fn bounded_relative_scalar_moves_keep_exact_ssa_candidates() {
        for (op,mask,src,dst,width,source_offsets,dest_offsets) in [
            (0x2eu32,5u32,7u8,5u8,1u8,vec![0,1,4,5],vec![0]),
            (0x2f,6,6,4,2,vec![0,2,4,6],vec![0]),
            (0x30,5,7,5,1,vec![0],vec![0,1,4,5]),
            (0x31,6,6,4,2,vec![0],vec![0,2,4,6]),
            (0x49,(3<<16)|5,7,5,1,vec![0,1,4,5],vec![0,1,2,3]),
        ] {
            // s_and_b32 m0, s0, literal; then the relative move.
            let words=[0x8000_0000|(0x0e<<23)|(u32::from(M0)<<16)|(255<<8),mask,
                0xbe80_0000|(u32::from(dst)<<16)|(op<<8)|u32::from(src),0xbf81_0000];
            let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&code,false,16).expect("bounded relative move");
            let i=p.blocks.iter().flat_map(|b|b.insts.iter()).find(|i|i.machine.offset==8).unwrap();
            assert!(i.machine.operation().scalar_relative_move().is_some());
            let source:Vec<_>=source_offsets.into_iter().flat_map(|o|
                (0..width).map(move |h|Reg::S(src+o+h))).collect();
            let dest:Vec<_>=dest_offsets.into_iter().flat_map(|o|
                (0..width).map(move |h|Reg::S(dst+o+h))).collect();
            let boundary=i.reads.iter().position(|r|r.0==Reg::S(M0)).unwrap();
            assert_eq!(i.reads[..boundary].iter().map(|r|r.0).collect::<Vec<_>>(),source);
            assert_eq!(i.writes.iter().map(|r|r.0).collect::<Vec<_>>(),dest);
            assert_eq!(operand_reads(&p,i),i.reads.iter().map(|r|r.0).collect::<Vec<_>>());
            assert!(i.write(Reg::Scc).is_none());
            if i.machine.operation().scalar_relative_move().unwrap().destination {
                assert!(dest.iter().all(|&r|i.read(r).is_some()));
            }
        }
    }

    #[test]
    fn bounded_relative_moves_refuse_unproved_ranges_and_alignment() {
        for (mask,mov) in [(127,0xbe85_2e07),(7,0xbe84_2f06),(1<<26,0xbe85_3007)] {
            let words=[0x877c_ff00u32,mask,mov,0xbf81_0000];
            let code:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            assert!(matches!(build(&code,false,16),Err(ShaderError::Unsupported{..})));
        }
    }

    #[test]
    fn vector_swap_alias_has_one_predicated_definition() {
        for wave64 in [false,true] {for src in [5u32,7] {
            let words=[0x7e00_0000u32|(5<<17)|(0x65<<9)|(256+src),0xbf81_0000];
            let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&bytes,wave64,16).expect("VGPR swap");
            let i=&p.blocks[0].insts[0];
            assert_eq!(i.machine.operation(),Operation::VSwapB32);
            assert_eq!(i.writes.len(),if src==5{1}else{2});
            assert!(i.read(Reg::V(5)).is_some()&&i.read(Reg::V(src as u8)).is_some());
            assert!(i.read(Reg::S(EXEC)).is_some());
            assert_eq!(i.read(Reg::S(EXEC+1)).is_some(),wave64);
            assert_eq!(i.writes.iter().filter(|(reg,_)|*reg==Reg::V(5)).count(),1);
        }}
    }

    #[test]
    fn vector_relative_swap_defines_each_overlapping_register_once() {
        for (opcode,swap) in [(0x48u32,false),(0x68,true)] {
            let words=[0x7e00_0000|(5<<17)|(opcode<<9)|(256+7),0xbf81_0000];
            let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p=build(&bytes,false,16).expect("relative VGPR operation");
            let i=&p.blocks[0].insts[0];
            let op=i.machine.operation().vector_relative_move().unwrap();
            assert_eq!(op.swap,swap);
            assert!(op.split);
            assert_eq!(i.writes.iter().map(|r|r.0).collect::<Vec<_>>(),
                (5..16).map(Reg::V).collect::<Vec<_>>());
            assert!(i.read(Reg::S(M0)).is_some());
            assert!((5..16).all(|r|i.read(Reg::V(r)).is_some()));
            let operands=operand_reads(&p,i);
            assert!(operands.contains(&Reg::V(0)));
            assert!((5..16).all(|r|operands.contains(&Reg::V(r))));
        }
    }

    #[test]
    fn branch_ssa_reads_only_the_predicate_register_at_both_wave_widths() {
        for wave64 in [false,true] {
            for (code,source) in [(4u32,BranchSource::Scc),(5,BranchSource::Scc),
                (6,BranchSource::Vcc),(7,BranchSource::Vcc),
                (8,BranchSource::Exec),(9,BranchSource::Exec)] {
                let words=[0xbf80_0001|(code<<16),0xbf81_0000,0xbf81_0000];
                let bytes:Vec<u8>=words.into_iter().flat_map(u32::to_le_bytes).collect();
                let p=build(&bytes,wave64,16).expect("conditional branch");
                let i=&p.blocks[0].insts[0];
                let expected=match source {
                    BranchSource::Scc=>vec![Reg::Scc],
                    BranchSource::Vcc=>(0..=u8::from(wave64)).map(|h|Reg::S(VCC+h)).collect(),
                    BranchSource::Exec=>(0..=u8::from(wave64)).map(|h|Reg::S(EXEC+h)).collect(),
                };
                assert_eq!(i.reads.iter().map(|r|r.0).collect::<Vec<_>>(),expected);
                assert!(i.writes.is_empty());
                assert!(matches!(p.blocks[0].exit,Exit::Branch{..}));
            }
        }
    }

    #[test]
    fn quad_scalar_ops_define_scc_and_correct_word_widths() {
        for (code,op,width) in [
            (9u32,Operation::SWqmB32,1u8),
            (10,Operation::SWqmB64,2),
            (44,Operation::SQuadmaskB32,1),
            (45,Operation::SQuadmaskB64,2),
        ] {
            let p=decoded(0xbe84_0006|(code<<8));
            let i=p.blocks.iter().flat_map(|b|b.insts.iter())
                .find(|i|i.machine.operation()==op).expect("quad scalar operation");
            assert!(i.write(Reg::Scc).is_some());
            assert!(i.read(Reg::Scc).is_none());
            for k in 0..width {
                assert!(i.read(Reg::S(6+k)).is_some());
                assert!(i.write(Reg::S(4+k)).is_some());
            }
            assert!(i.read(Reg::S(6+width)).is_none());
            assert!(i.write(Reg::S(4+width)).is_none());
        }
    }

    #[test]
    fn scalar_pack_and_reverse_do_not_define_scc() {
        for (word,op,width) in [
            (0x8000_0000u32|(0x32<<23)|(4<<16)|(7<<8)|6,Operation::SPackLlB32B16,1u8),
            (0x8000_0000u32|(0x33<<23)|(4<<16)|(7<<8)|6,Operation::SPackLhB32B16,1),
            (0x8000_0000u32|(0x34<<23)|(4<<16)|(7<<8)|6,Operation::SPackHhB32B16,1),
            (0xbe84_0c06,Operation::SBrevB64,2),
        ] {
            let p=decoded(word);
            let i=p.blocks.iter().flat_map(|b|b.insts.iter())
                .find(|i|i.machine.operation()==op).expect("scalar opcode");
            assert!(i.read(Reg::Scc).is_none());
            assert!(i.write(Reg::Scc).is_none());
            for k in 0..width { assert!(i.write(Reg::S(4+k)).is_some()); }
            assert!(i.read(Reg::S(6)).is_some());
            assert!(i.read(Reg::S(7)).is_some());
        }
    }
}

#[cfg(test)]
mod nte2_worklist_tests {
    use super::*;

    fn reference(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
        let empty = [0; REGS.div_ceil(64)];
        let mut uses = vec![empty; blocks.len()];
        let mut defs = vec![empty; blocks.len()];
        for (b, block) in blocks.iter().enumerate() {
            for inst in &block.insts {
                for &(reg, _) in &inst.reads {
                    if !contains(&defs[b], reg) { insert(&mut uses[b], reg); }
                }
                for &(reg, _) in &inst.writes { insert(&mut defs[b], reg); }
            }
        }
        let mut live_in = vec![empty; blocks.len()];
        let mut live_out = vec![empty; blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().rev() {
                let mut out = empty;
                for s in blocks[b].exit.successors() {
                    for (o, i) in out.iter_mut().zip(&live_in[s]) {
                        *o |= i;
                    }
                }
                let mut inn = empty;
                for w in 0..inn.len() {
                    inn[w] = uses[b][w] | out[w] & !defs[b][w];
                }
                if inn != live_in[b] || out != live_out[b] {
                    (live_in[b], live_out[b]) = (inn, out);
                    changed = true;
                }
            }
        }
        (live_in, live_out)
    }

    #[test]
    fn sparse_members_preserve_register_order_and_ignore_padding() {
        let mut seed = 17u64;
        for _ in 0..1024 {
            let mut set = [0; REGS.div_ceil(64)];
            for word in &mut set {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *word = seed;
            }
            let expected: Vec<_> = (0..REGS).filter(|&i| set[i / 64] >> (i % 64) & 1 != 0).map(reg_at).collect();
            assert_eq!(members(&set).collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn worklist_matches_full_sweep_on_loops_and_dead_predecessors() {
        let code: Vec<u8> = [0xbe80_0387u32, 0xbf81_0000].into_iter().flat_map(u32::to_le_bytes).collect();
        let program = build(&code, false, 16).expect("scalar move");
        let template = program.blocks[0].insts[0].clone();
        let mut seed = 123u64;
        let mut random = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 32) as usize };
        for n in 2..34 {
            for _ in 0..32 {
                let mut blocks: Vec<_> = (0..n).map(|b| {
                    let exit = if b == n-1 { Exit::Jump(random() % (n-1)) }
                        else if b == n-2 { Exit::End }
                        else { Exit::Branch { taken: b+1, not_taken: random() % (n-1) } };
                    let mut inst = template.clone();
                    inst.reads = vec![(reg_at(random() % REGS), NONE), (reg_at(random() % REGS), NONE)];
                    inst.writes = vec![(reg_at(random() % REGS), NONE)];
                    Block { offset:b*4, preds:vec![], phis:vec![], insts:vec![inst], exit }
                }).collect();
                link(&mut blocks);
                let order = reverse_postorder(&blocks);
                assert_eq!(liveness(&blocks, &order), reference(&blocks, &order));
            }
        }
    }
}

#[cfg(test)]
mod nte2_phi_compression_tests {
    use super::*;
    #[test]
    fn aliases_follow_later_replacements_and_compress_long_chains() {
        let mut parents: Vec<_> = (0..4097).map(Value).collect();
        for i in 0..4095 { parents[i] = Value(i as u32+1); }
        assert_eq!(phi_representative(&mut parents,Value(0)),Value(4095));
        parents[4095] = Value(4096);
        for i in 0..4097 { assert_eq!(phi_representative(&mut parents,Value(i)),Value(4096)); }
    }
}

#[cfg(test)]
mod nte2_ordered_lookup_tests {
    use super::*;
    #[test]
    fn ordered_queries_match_binary_search_for_all_register_classes() {
        for stride in 1..=17 {
            let outs: Vec<_> = (0..REGS).filter(|i| i % stride == 0)
                .map(|i| (reg_at(i), Value(i as u32))).collect();
            let mut cursor = 0;
            for i in 0..REGS {
                let reg = reg_at(i);
                assert_eq!(lookup_ordered(&outs, reg, &mut cursor), lookup(&outs, reg));
            }
        }
        assert_eq!(lookup_ordered(&[], Reg::S(0), &mut 0), NONE);
    }
}
