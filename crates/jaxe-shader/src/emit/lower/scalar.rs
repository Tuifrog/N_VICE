impl<'a> Lower<'a> {
    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo) {
            return Err(LANE_MASK);
        }
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            // shortcut: of the float MODE register only the round mode of 16-bit results
            // is followed ([`round16`]); s_swappc_b64 is the vertex fetch call, whose
            // results arrive as inputs.
            return Err("a register the emitter does not model");
        }
        if name == "s_getpc_b64" {
            // The address of the next instruction is no number the host has: tables in
            // the code are read by their tracked address. As a number the counter is
            // that instruction's offset in the code, so an address paths join before
            // one load is the byte in the code, whichever table each path took
            // (resource tracking gives such a join as the computed term, with no base).
            let z = self.s.m.i32(0);
            let at = self.s.m.i32(inst.machine.offset as u32 + 4);
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            self.set(lo, Val::I32(at));
            self.set(hi, Val::I32(z));
            return Ok(());
        }
        let c = self.cur;
        let src32 = |l: &mut Self, k: usize| -> Result<V, Why> {
            // SOPK arithmetic reads its destination as the first source.
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.as_ref().ok_or("a missing operand")?;
                return l.operand(inst, d);
            }
            let op = src.get(k).ok_or("a missing operand")?;
            l.operand(inst, op)
        };
        let sext16 = |l: &mut Self| l.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
        // Dword `h` of 64-bit source `k` (inline constants sign-extend).
        let half = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
                    l.i32_of(v)
                }
                Some(op) if h == 0 => l.operand(inst, op),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some(op) = name.strip_prefix("s_bitcmp") {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let (bit, k31) = (src32(self, 1)?, self.s.m.i32(31));
            let idx = self.s.m.bin(c, Bin::And, bit, k31);
            let word = if op.ends_with("_b64") {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, word, idx);
            let one = self.s.m.i32(1);
            let tested = self.s.m.bin(c, Bin::And, shifted, one);
            let want = self.s.m.i32(u32::from(op.starts_with('1')));
            let r = self.s.m.cmp(c, pred::EQ, tested, want);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
            // eq and lg only: both dwords.
            let mut r = None;
            for h in 0..2 {
                let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                let e = self.s.m.cmp(c, pred::EQ, a, b);
                r = Some(match r {
                    Some(x) => self.s.m.bin(c, Bin::And, x, e),
                    None => e,
                });
            }
            let mut r = r.expect("two dwords");
            if op.starts_with("lg") {
                let t = self.s.m.bool(true);
                r = self.s.m.bin(c, Bin::Xor, r, t);
            }
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
            let (a, b) = if name.starts_with("s_cmpk_") {
                let b = if op.ends_with("_i32") {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if op.ends_with("64") {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let (relation,ty)=op.rsplit_once('_').ok_or("a scalar compare")?;
            let signed=ty=="i32";
            let p=IntRelation::decode(relation).ok_or("a scalar compare")?.predicate(signed);
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match name {
                "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let na = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[a]);
                    let nb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[b]);
                    let ones = self.s.m.bin(c, Bin::Add, na, nb);
                    let r = if name == "s_bcnt0_i32_b64" {
                        let width = self.s.m.i32(64);
                        self.s.m.bin(c, Bin::Sub, width, ones)
                    } else {
                        ones
                    };
                    self.set(lo, Val::I32(r));
                    let z = self.s.m.i32(0);
                    let s = self.s.m.cmp(c, pred::NE, r, z);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_ff1_i32_b64" => {
                    // The lowest set bit; -1 for none (as DXIL's first bit low).
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let fa = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a]);
                    let fb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[b]);
                    let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
                    let fb32 = self.s.m.bin(c, Bin::Add, fb, k32);
                    let none = self.s.m.cmp(c, pred::EQ, b, z);
                    let fb = self.s.m.select(c, none, fb, fb32);
                    let low = self.s.m.cmp(c, pred::NE, a, z);
                    let r = self.s.m.select(c, low, fa, fb);
                    self.set(lo, Val::I32(r));
                    Ok(())
                }
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
                    let ones = self.s.m.i32(u32::MAX);
                    let mut r = Vec::new();
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let x = if name == "s_not_b64" {
                            self.s.m.bin(c, Bin::Xor, a, ones)
                        } else {
                            let mut b = half(self, 1, h)?;
                            if name.contains("n2") {
                                b = self.s.m.bin(c, Bin::Xor, b, ones);
                            }
                            let op = match &name[2..5] {
                                "and" | "nan" => Bin::And,
                                "or_" | "orn" | "nor" => Bin::Or,
                                _ => Bin::Xor,
                            };
                            let x = self.s.m.bin(c, op, a, b);
                            if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                                self.s.m.bin(c, Bin::Xor, x, ones)
                            } else {
                                x
                            }
                        };
                        r.push(x);
                    }
                    self.set(lo, Val::I32(r[0]));
                    self.set(hi, Val::I32(r[1]));
                    let s = nonzero(self, r[0], r[1]);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let b = self.s.m.bin(c, Bin::Shl, b, k32);
                    let x = self.s.m.bin(c, Bin::Or, a, b);
                    let k63 = self.s.m.i32(63);
                    let n = self.s.m.bin(c, Bin::And, n, k63);
                    let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                    let op = match name {
                        "s_lshl_b64" => Bin::Shl,
                        "s_lshr_b64" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    let r = self.s.m.bin(c, op, x, n);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_mov_b64" => {
                    // Each half by itself: two numbers that travel as a pair (two scalars
                    // parked in neighbouring VGPR lanes, say) need not both have a value.
                    for (h, v) in [(0, lo), (1, hi)] {
                        let val = match half(self, 0, h) {
                            Ok(a) => Val::I32(a),
                            Err(why) => Val::Missing(why),
                        };
                        self.set(v, val);
                    }
                    Ok(())
                }
                "s_cselect_b64" => {
                    let cond = self.scc_in(inst)?;
                    for (h, v) in [(0, lo), (1, hi)] {
                        let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                        let r = self.s.m.select(c, cond, a, b);
                        self.set(v, Val::I32(r));
                    }
                    Ok(())
                }
                _ => Err(name),
            };
        }
        if let Some(op) = Scalar32Op::decode(name) {
            // All existing mask rejection and operand interpretation above
            // still apply. Immediate values are sign-extended exactly once.
            let a = if op == Scalar32Op::MoveImm { sext16(self) } else { src32(self,0)? };
            let b = if op.unary() { None } else if op.uses_imm() { Some(sext16(self)) }
                else { Some(src32(self,1)?) };
            let (r, condition) = op.emit(&mut Scalar32Dxil { module: &mut self.s.m, block: c },a,b,scc.is_some());
            self.set(lo,Val::I32(r));
            if let (Some(scc),Some(condition)) = (scc,condition) {
                self.vals.insert(scc,Val::Bit(condition));
            }
            return Ok(());
        }
        let (r, carry): (V, Option<V>) = match name {
            "s_cselect_b32" => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = src32(self, 0)?;
                let sel = if name == "s_sext_i32_i8" { 0 } else { 4 };
                (self.select_bits(a, sel, true), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                let r = self
                    .s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a]);
                (r, None)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, name == "s_addc_u32", a, b, Some(cin));
                (r, Some(carry))
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a, b, name.ends_with("i32")), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op = if name == "s_flbit_i32_b32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bcnt0_i32_b32" => {
                let a = src32(self, 0)?;
                let ones = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                let width = self.s.m.i32(32);
                (self.s.m.bin(c, Bin::Sub, width, ones), None)
            }
            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let a = src32(self, 0)?;
                let op = if name == "s_ff1_i32_b32" { 32 } else { 31 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                let w = self.s.m.bin(c, Bin::LShr, b, k16);
                let w = self.s.m.bin(c, Bin::And, w, k127);
                (self.bfe(a, b, w, name == "s_bfe_i32"), None)
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let z = self.s.m.i32(0);
                let neg = self.s.m.cmp(c, pred::SLT, a, z);
                let n = self.s.m.bin(c, Bin::Sub, z, a);
                (self.s.m.select(c, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let (k31, one) = (self.s.m.i32(31), self.s.m.i32(1));
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let bit = self.s.m.bin(c, Bin::Shl, one, a);
                if name == "s_bitset1_b32" {
                    (self.s.m.bin(c, Bin::Or, old, bit), None)
                } else {
                    let ones = self.s.m.i32(u32::MAX);
                    let nb = self.s.m.bin(c, Bin::Xor, bit, ones);
                    (self.s.m.bin(c, Bin::And, old, nb), None)
                }
            }
            "s_bfm_b32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let one = self.s.m.i32(1);
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                (self.s.m.bin(c, Bin::Shl, m, b), None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(
                    name,
                    "s_mov_b32"
                        | "s_movk_i32"
                        | "s_cselect_b32"
                        | "s_brev_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                ) =>
                {
                    return Ok(());
                }
                None if name.starts_with("s_add") || name.starts_with("s_sub") => {
                    Val::Missing("the carry of a scalar operation")
                }
                None => {
                    let z = self.s.m.i32(0);
                    Val::Bit(self.s.m.cmp(c, pred::NE, r, z))
                }
            };
            self.vals.insert(scc, val);
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        add_sub_carry_recipe(&mut Scalar32Dxil {module:&mut self.s.m,block:c},add,a,b,cin)
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        match self.get(v)? {
            Val::Bit(x) => Ok(x),
            _ => Err("SCC without a value"),
        }
    }

}

// NTE2 production scalar ALU: typed opcode selection and a single lowering
// recipe shared by the DXIL emitter and CPU semantic tests. The legacy
// operand/mask/control-flow paths remain authoritative for unsupported ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar32Op {
    Move, MoveImm, Not, Logic(Bin, bool, bool), Shift(Bin),
    Add(bool), AddImm, Sub(bool), Mul, MulImm, MinMax(u8), ShiftAdd(u8),
}

impl Scalar32Op {
    fn decode(name: &str) -> Option<Self> {
        use Scalar32Op::*;
        Some(match name {
            "s_mov_b32" => Move, "s_movk_i32" => MoveImm, "s_not_b32" => Not,
            "s_and_b32" => Logic(Bin::And,false,false),
            "s_or_b32" => Logic(Bin::Or,false,false),
            "s_xor_b32" => Logic(Bin::Xor,false,false),
            "s_andn2_b32" => Logic(Bin::And,true,false),
            "s_orn2_b32" => Logic(Bin::Or,true,false),
            "s_nand_b32" => Logic(Bin::And,false,true),
            "s_nor_b32" => Logic(Bin::Or,false,true),
            "s_xnor_b32" => Logic(Bin::Xor,false,true),
            "s_lshl_b32" => Shift(Bin::Shl), "s_lshr_b32" => Shift(Bin::LShr),
            "s_ashr_i32" => Shift(Bin::AShr),
            "s_add_u32" => Add(false), "s_add_i32" => Add(true),
            "s_addk_i32" => AddImm,
            "s_sub_u32" => Sub(false), "s_sub_i32" => Sub(true),
            "s_mul_i32" => Mul, "s_mulk_i32" => MulImm,
            "s_min_u32" => MinMax(pred::IULT), "s_max_u32" => MinMax(pred::IUGT),
            "s_min_i32" => MinMax(pred::SLT), "s_max_i32" => MinMax(pred::SGT),
            "s_lshl1_add_u32" => ShiftAdd(1), "s_lshl2_add_u32" => ShiftAdd(2),
            "s_lshl3_add_u32" => ShiftAdd(3), "s_lshl4_add_u32" => ShiftAdd(4),
            _ => return None,
        })
    }

    fn uses_imm(self) -> bool { matches!(self, Self::MoveImm | Self::AddImm | Self::MulImm) }
    fn unary(self) -> bool { matches!(self, Self::Move | Self::MoveImm | Self::Not) }

    fn emit<E: Scalar32Emitter>(self, e: &mut E, a: E::Word, b: Option<E::Word>, need_scc: bool)
        -> (E::Word, Option<E::Condition>)
    {
        use Scalar32Op::*;
        let rhs = || b.expect("binary scalar operand");
        let nonzero = |e: &mut E, r| {
            if need_scc { let z = e.word(0); Some(e.cmp(pred::NE,r,z)) } else { None }
        };
        match self {
            Move | MoveImm => (a,None),
            Not => {
                let ones = e.word(u32::MAX);
                let r = e.bin(Bin::Xor,a,ones);
                (r,nonzero(e,r))
            }
            Logic(op,invert_rhs,invert_result) => {
                let mut b = rhs();
                if invert_rhs { let ones = e.word(u32::MAX); b = e.bin(Bin::Xor,b,ones); }
                let mut r = e.bin(op,a,b);
                if invert_result { let ones = e.word(u32::MAX); r = e.bin(Bin::Xor,r,ones); }
                (r,nonzero(e,r))
            }
            Shift(op) => {
                let mask = e.word(31);
                let b = e.bin(Bin::And,rhs(),mask);
                let r = e.bin(op,a,b);
                (r,nonzero(e,r))
            }
            Add(_) | AddImm | Sub(_) => {
                let b = rhs();
                let sub = matches!(self,Sub(_));
                let signed = matches!(self,Add(true)|AddImm|Sub(true));
                let r = e.bin(if sub { Bin::Sub } else { Bin::Add },a,b);
                let scc = if !need_scc { None } else if signed {
                    // RDNA signed overflow: add when both operand signs
                    // agree and the result differs; sub when they differ
                    // and the result differs from the minuend. No LLVM nsw.
                    let ar = e.bin(Bin::Xor,a,r);
                    let other = if sub { e.bin(Bin::Xor,a,b) } else { e.bin(Bin::Xor,b,r) };
                    let overflow = e.bin(Bin::And,ar,other);
                    let zero = e.word(0);
                    Some(e.cmp(pred::SLT,overflow,zero))
                } else if sub {
                    Some(e.cmp(pred::IULT,a,b))
                } else {
                    Some(e.cmp(pred::IULT,r,a))
                };
                (r,scc)
            }
            ShiftAdd(shift) => {
                let k = e.word(u32::from(shift));
                let shifted = e.bin(Bin::Shl,a,k);
                let r = e.bin(Bin::Add,shifted,rhs());
                let cc = if need_scc {
                    let k = e.word(32-u32::from(shift));
                    let hi = e.bin(Bin::LShr,a,k);
                    let z = e.word(0);
                    let lost = e.cmp(pred::NE,hi,z);
                    let carry = e.cmp(pred::IULT,r,shifted);
                    Some(e.or_condition(lost,carry))
                } else { None };
                (r,cc)
            }
            Mul | MulImm => (e.bin(Bin::Mul,a,rhs()),None),
            MinMax(p) => {
                let b = rhs();
                let choose = e.cmp(p,a,b);
                let r = e.select(choose,a,b);
                (r,need_scc.then_some(choose))
            }
        }
    }
}

trait Scalar32Emitter {
    type Word: Copy;
    type Condition: Copy;
    fn word(&mut self, n: u32) -> Self::Word;
    fn bin(&mut self, op: Bin, a: Self::Word, b: Self::Word) -> Self::Word;
    fn cmp(&mut self, p: u8, a: Self::Word, b: Self::Word) -> Self::Condition;
    fn select(&mut self, c: Self::Condition, a: Self::Word, b: Self::Word) -> Self::Word;
    fn or_condition(&mut self, a: Self::Condition, b: Self::Condition) -> Self::Condition;
    fn and_condition(&mut self, a: Self::Condition, b: Self::Condition) -> Self::Condition;
    fn condition_word(&mut self, c: Self::Condition) -> Self::Word;
}

struct Scalar32Dxil<'m> {
    module: &'m mut super::bitcode::Module,
    block: usize,
}
impl Scalar32Emitter for Scalar32Dxil<'_> {
    type Word = V;
    type Condition = V;
    fn word(&mut self,n:u32)->V { self.module.i32(n) }
    fn bin(&mut self,op:Bin,a:V,b:V)->V { self.module.bin(self.block,op,a,b) }
    fn cmp(&mut self,p:u8,a:V,b:V)->V { self.module.cmp(self.block,p,a,b) }
    fn select(&mut self,c:V,a:V,b:V)->V { self.module.select(self.block,c,a,b) }
    fn or_condition(&mut self,a:V,b:V)->V { self.module.bin(self.block,Bin::Or,a,b) }
    fn and_condition(&mut self,a:V,b:V)->V { self.module.bin(self.block,Bin::And,a,b) }
    fn condition_word(&mut self,c:V)->V {
        let ty=self.module.int(32);
        self.module.cast(self.block,Cast::ZExt,c,ty)
    }
}

#[cfg(test)]
mod nte2_scalar_production_tests {
    use super::*;
    struct Cpu;
    impl Scalar32Emitter for Cpu {
        type Word=u32;
        type Condition=bool;
        fn word(&mut self,n:u32)->u32 { n }
        fn bin(&mut self,op:Bin,a:u32,b:u32)->u32 {
            match op {
                Bin::Add=>a.wrapping_add(b), Bin::Sub=>a.wrapping_sub(b),
                Bin::Mul=>a.wrapping_mul(b), Bin::And=>a&b, Bin::Or=>a|b,
                Bin::Xor=>a^b, Bin::Shl=>a<<b, Bin::LShr=>a>>b,
                Bin::AShr=>((a as i32)>>b) as u32, _=>panic!("unexpected bin"),
            }
        }
        fn cmp(&mut self,p:u8,a:u32,b:u32)->bool {
            match p {
                pred::EQ=>a==b, pred::NE=>a!=b, pred::IULT=>a<b, pred::IUGT=>a>b,
                pred::IULE=>a<=b,pred::IUGE=>a>=b,
                pred::SLT=>(a as i32)<(b as i32), pred::SGT=>(a as i32)>(b as i32),
                pred::SLE=>(a as i32)<=(b as i32),pred::SGE=>(a as i32)>=(b as i32),
                _=>panic!("unexpected predicate"),
            }
        }
        fn select(&mut self,c:bool,a:u32,b:u32)->u32 { if c {a}else{b} }
        fn or_condition(&mut self,a:bool,b:bool)->bool { a || b }
        fn and_condition(&mut self,a:bool,b:bool)->bool { a && b }
        fn condition_word(&mut self,c:bool)->u32 { u32::from(c) }
    }

    fn verify(a:u32,b:u32) {
        let (sa,sb)=(a as i32,b as i32);
        let (add,carry)=a.overflowing_add(b);
        let (sub,borrow)=a.overflowing_sub(b);
        let (sadd,overflow_add)=sa.overflowing_add(sb);
        let (ssub,overflow_sub)=sa.overflowing_sub(sb);
        let (addk,overflow_k)=sa.overflowing_add(b as i16 as i32);
        let cases=[
            ("s_mov_b32",a,None),("s_movk_i32",a as i16 as i32 as u32,None),
            ("s_not_b32",!a,Some(!a!=0)),("s_and_b32",a&b,Some(a&b!=0)),
            ("s_or_b32",a|b,Some(a|b!=0)),("s_xor_b32",a^b,Some(a^b!=0)),
            ("s_andn2_b32",a&!b,Some(a&!b!=0)),("s_orn2_b32",a|!b,Some(a|!b!=0)),
            ("s_nand_b32",!(a&b),Some(!(a&b)!=0)),("s_nor_b32",!(a|b),Some(!(a|b)!=0)),
            ("s_xnor_b32",!(a^b),Some(!(a^b)!=0)),
            ("s_lshl_b32",a.wrapping_shl(b),Some(a.wrapping_shl(b)!=0)),
            ("s_lshr_b32",a.wrapping_shr(b),Some(a.wrapping_shr(b)!=0)),
            ("s_ashr_i32",sa.wrapping_shr(b) as u32,Some(sa.wrapping_shr(b)!=0)),
            ("s_add_u32",add,Some(carry)),("s_sub_u32",sub,Some(borrow)),
            ("s_add_i32",sadd as u32,Some(overflow_add)),("s_sub_i32",ssub as u32,Some(overflow_sub)),
            ("s_addk_i32",addk as u32,Some(overflow_k)),
            ("s_mul_i32",a.wrapping_mul(b),None),
            ("s_mulk_i32",a.wrapping_mul(b as i16 as i32 as u32),None),
            ("s_min_u32",a.min(b),Some(a<b)),("s_max_u32",a.max(b),Some(a>b)),
            ("s_min_i32",sa.min(sb) as u32,Some(sa<sb)),("s_max_i32",sa.max(sb) as u32,Some(sa>sb)),
        ];
        for (shift,name) in [(1,"s_lshl1_add_u32"),(2,"s_lshl2_add_u32"),(3,"s_lshl3_add_u32"),(4,"s_lshl4_add_u32")] {
            let wide=(u64::from(a)<<shift)+u64::from(b);
            let op=Scalar32Op::decode(name).unwrap();
            assert_eq!(op.emit(&mut Cpu,a,Some(b),true),(wide as u32,Some(wide>u64::from(u32::MAX))));
            assert_eq!(op.emit(&mut Cpu,a,Some(b),false),(wide as u32,None));
        }
        for (name,want,cc) in cases {
            let op=Scalar32Op::decode(name).unwrap();
            let first=if op==Scalar32Op::MoveImm {a as i16 as i32 as u32}else{a};
            let second=if op.uses_imm() {b as i16 as i32 as u32}else{b};
            let second=(!op.unary()).then_some(second);
            assert_eq!(op.emit(&mut Cpu,first,second,true),(want,cc),"{name} {a:#x} {b:#x}");
            assert_eq!(op.emit(&mut Cpu,first,second,false),(want,None),"{name} no SCC");
        }
    }
    #[test]
    fn edge_cases_and_randomized_scalar_alu() {
        let edges=[0,1,2,31,32,63,64,0x7fff,0x8000,0x7fffffff,0x80000000,0xfffffffe,u32::MAX];
        for a in edges { for b in edges { verify(a,b); } }
        let mut seed=0x73ac2921u64;
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            verify(seed as u32,(seed>>32) as u32);
        }
    }
    #[test]
    fn vector_integer_recipes_and_source_order() {
        let edges=[0,1,31,32,63,64,0x7fffffff,0x80000000,u32::MAX];
        for a in edges { for b in edges {
            let cases=[
                ("v_and_b32",a&b),("v_or_b32",a|b),("v_xor_b32",a^b),
                ("v_xnor_b32",!(a^b)),("v_not_b32",!a),
                ("v_add_nc_u32",a.wrapping_add(b)),("v_sub_nc_u32",a.wrapping_sub(b)),
                ("v_subrev_nc_u32",b.wrapping_sub(a)),("v_mul_lo_u32",a.wrapping_mul(b)),
                ("v_lshlrev_b32",b.wrapping_shl(a)),("v_lshrrev_b32",b.wrapping_shr(a)),
                ("v_ashrrev_i32",(b as i32).wrapping_shr(a) as u32),
                ("v_min_u32",a.min(b)),("v_max_u32",a.max(b)),
                ("v_min_i32",(a as i32).min(b as i32) as u32),
                ("v_max_i32",(a as i32).max(b as i32) as u32),
            ];
            for (name,want) in cases {
                let (op,reverse)=vector32_recipe(name).unwrap();
                let (a,b)=if reverse {(b,a)} else {(a,b)};
                assert_eq!(op.emit(&mut Cpu,a,(!op.unary()).then_some(b),false),(want,None),"{name}");
            }
        }}
        assert!(vector32_recipe("v_add_f32").is_none());
        assert!(vector32_recipe("v_add_co_u32").is_none());
    }

    #[test]
    fn lane_masks_all_bits_and_wave_boundaries() {
        for pattern in [0u64,1,1<<31,1<<32,1<<63,0xaaaa_5555_5555_aaaa,u64::MAX] {
            for lane in 0..64u32 {
                assert_eq!(lane_mask_word(&mut Cpu,lane,pattern as u32,Some((pattern>>32) as u32)),
                    pattern & (1u64<<lane)!=0);
                if lane<32 {
                    assert_eq!(lane_mask_word(&mut Cpu,lane,pattern as u32,None),
                        (pattern as u32)&(1u32<<lane)!=0);
                }
            }
        }
    }

    #[test]
    fn carry_borrow_and_wide_bitfields() {
        let mut seed=0x712fbc53d945a6e1u64;
        let edges=[0,1,31,32,63,64,127,0x7fffffff,0x80000000,u32::MAX];
        for a in edges { for b in edges { check_carry(a,b); } }
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            check_carry(seed as u32,(seed>>32) as u32);
            let a=seed as u32;
            for off in [0,1,15,30,31,32,63,u32::MAX] {
                for width in [0,1,8,16,31,32,33,63,127] {
                    for signed in [false,true] {
                        let shifted=if signed {(a as i32).wrapping_shr(off) as u32} else {a.wrapping_shr(off)};
                        let reference=if width==0 {0}
                            else if width>=32 {shifted}
                            else if signed {(((shifted << (32-width)) as i32) >> (32-width)) as u32}
                            else {shifted & ((1u32<<width)-1)};
                        assert_eq!(bitfield_recipe(&mut Cpu,a,off,width,signed),reference);
                    }
                }
            }
        }
    }

    fn check_carry(a:u32,b:u32) {
        for cin in [None,Some(false),Some(true)] {
            let bit=u64::from(cin.unwrap_or(false));
            let sum=u64::from(a)+u64::from(b)+bit;
            let sub=u64::from(b)+bit;
            assert_eq!(add_sub_carry_recipe(&mut Cpu,true,a,b,cin),
                (sum as u32,sum>u64::from(u32::MAX)));
            assert_eq!(add_sub_carry_recipe(&mut Cpu,false,a,b,cin),
                (u64::from(a).wrapping_sub(sub) as u32,u64::from(a)<sub));
        }
    }

    #[test]
    fn integer_predicates_all_relations() {
        let edges=[0,1,0x7fff,0x8000,0xffff,0x7fffffff,0x80000000,u32::MAX];
        for a in edges { for b in edges {
            for signed in [false,true] {
                let (aa,bb)=if signed {(a as i32 as i64,b as i32 as i64)} else {(i64::from(a),i64::from(b))};
                for (name,want) in [("eq",aa==bb),("ne",aa!=bb),("lg",aa!=bb),("lt",aa<bb),("le",aa<=bb),("gt",aa>bb),("ge",aa>=bb)] {
                    let op=IntRelation::decode(name).unwrap();
                    assert_eq!(Cpu.cmp(op.predicate(signed),a,b),want);
                }
            }
        }}
        assert!(IntRelation::decode("f").is_none());
        assert!(IntRelation::decode("invalid").is_none());
    }

    #[test]
    fn composite_vector_words_match_independent_integer_reference() {
        fn check(a:u32,b:u32,d:u32) {
            let u24=|x:u32|x&0xffffff;
            let i24=|x:u32|((x<<8) as i32)>>8;
            let mut unsigned=[a,b,d];unsigned.sort();
            let mut signed=[a as i32,b as i32,d as i32];signed.sort();
            let wide=(u64::from(a)<<32)|u64::from(b);
            let width=d&31;
            let extract=if width==0 {0}else{(a>>(b&31))&((1u32<<width)-1)};
            let sextract=if width==0 {0}else{((((a as i32)>>(b&31)) << (32-width))>>(32-width)) as u32};
            let cases=[
                ("v_lshl_add_u32",a.wrapping_shl(b).wrapping_add(d)),
                ("v_lshl_or_b32",a.wrapping_shl(b)|d),
                ("v_add_lshl_u32",a.wrapping_add(b).wrapping_shl(d)),
                ("v_and_or_b32",(a&b)|d),("v_or3_b32",a|b|d),
                ("v_xad_u32",(a^b).wrapping_add(d)),("v_add3_u32",a.wrapping_add(b).wrapping_add(d)),
                ("v_xor3_b32",a^b^d),("v_mul_u32_u24",u24(a).wrapping_mul(u24(b))),
                ("v_mul_i32_i24",i24(a).wrapping_mul(i24(b)) as u32),
                ("v_mad_u32_u24",u24(a).wrapping_mul(u24(b)).wrapping_add(d)),
                ("v_mad_i32_i24",(i24(a).wrapping_mul(i24(b)) as u32).wrapping_add(d)),
                ("v_bfe_u32",extract),("v_bfe_i32",sextract),
                ("v_bfi_b32",(a&b)|(!a&d)),
                ("v_alignbit_b32",(wide>>(d&31)) as u32),
                ("v_alignbyte_b32",(wide>>((d&3)*8)) as u32),
                ("v_bfm_b32",(((1u64<<(a&31))-1)<<(b&31)) as u32),
                ("v_min3_u32",unsigned[0]),("v_max3_u32",unsigned[2]),("v_med3_u32",unsigned[1]),
                ("v_min3_i32",signed[0] as u32),("v_max3_i32",signed[2] as u32),("v_med3_i32",signed[1] as u32),
            ];
            for (name,want) in cases {
                let op=VectorWordOp::decode(name).unwrap();
                assert_eq!(op.emit(&mut Cpu,a,b,(op.arity()==3).then_some(d)),want,"{name}");
            }
        }
        let edges=[0,1,3,8,24,31,32,63,0x7fffff,0x800000,0xffffff,0x7fffffff,0x80000000,u32::MAX];
        for a in edges {for b in edges {for d in edges {check(a,b,d);}}}
        let mut seed=0x5a3b8c19da7215e3u64;
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a=seed as u32;let b=(seed>>32) as u32;
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            check(a,b,seed as u32);
        }
        assert!(VectorWordOp::decode("v_cvt_pk_u8_f32").is_none());
        assert!(VectorWordOp::decode("v_mbcnt_hi_u32_b32").is_none());
    }

    #[test]
    fn unsupported_operations_remain_legacy() {
        for name in ["s_addc_u32","s_cselect_b32","s_mov_b64","s_and_saveexec_b64","s_barrier","v_add_u32"] {
            assert!(Scalar32Op::decode(name).is_none());
        }
    }
}


// NTE2 integer semantic recipes shared by scalar/vector instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntRelation { Eq, Ne, Lt, Le, Gt, Ge }
impl IntRelation {
    fn decode(s:&str)->Option<Self> {
        Some(match s {
            "eq"=>Self::Eq, "ne"|"lg"=>Self::Ne, "lt"=>Self::Lt,
            "le"=>Self::Le, "gt"=>Self::Gt, "ge"=>Self::Ge, _=>return None,
        })
    }
    fn predicate(self,signed:bool)->u8 {
        match (self,signed) {
            (Self::Eq,_)=>pred::EQ,(Self::Ne,_)=>pred::NE,
            (Self::Lt,true)=>pred::SLT,(Self::Le,true)=>pred::SLE,
            (Self::Gt,true)=>pred::SGT,(Self::Ge,true)=>pred::SGE,
            (Self::Lt,false)=>pred::IULT,(Self::Le,false)=>pred::IULE,
            (Self::Gt,false)=>pred::IUGT,(Self::Ge,false)=>pred::IUGE,
        }
    }
}

fn add_sub_carry_recipe<E:Scalar32Emitter>(e:&mut E,add:bool,a:E::Word,b:E::Word,cin:Option<E::Condition>)
    ->(E::Word,E::Condition)
{
    let op=if add {Bin::Add}else{Bin::Sub};
    let mut r=e.bin(op,a,b);
    let mut carry=if add {e.cmp(pred::IULT,r,a)}else{e.cmp(pred::IULT,a,b)};
    if let Some(cin)=cin {
        let one=e.condition_word(cin);
        let t=r;
        r=e.bin(op,t,one);
        let edge=e.word(if add {u32::MAX}else{0});
        let at_edge=e.cmp(pred::EQ,t,edge);
        let more=e.and_condition(cin,at_edge);
        carry=e.or_condition(carry,more);
    }
    (r,carry)
}

fn bitfield_recipe<E:Scalar32Emitter>(e:&mut E,a:E::Word,off:E::Word,width:E::Word,signed:bool)->E::Word {
    let (k31,k32,zero,one,ones)=(e.word(31),e.word(32),e.word(0),e.word(1),e.word(u32::MAX));
    let off=e.bin(Bin::And,off,k31);
    let shift=if signed {Bin::AShr}else{Bin::LShr};
    let shifted=e.bin(shift,a,off);
    let full=e.cmp(pred::IUGE,width,k32);
    let w=e.bin(Bin::And,width,k31);
    let mask=e.bin(Bin::Shl,one,w);
    let mask=e.bin(Bin::Sub,mask,one);
    let mask=e.select(full,ones,mask);
    let r=e.bin(Bin::And,shifted,mask);
    if !signed {return r;}
    let left=e.bin(Bin::Sub,k32,w);
    let left=e.bin(Bin::And,left,k31);
    let t=e.bin(Bin::Shl,r,left);
    let t=e.bin(Bin::AShr,t,left);
    let is0=e.cmp(pred::EQ,w,zero);
    let keep=e.or_condition(full,is0);
    e.select(keep,r,t)
}
