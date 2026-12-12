impl<'a> Lower<'a> {
    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        if let Some((op,reverse))=vector32_recipe(name) {
            // Resolve in original operand order, including SDWA/DPP handling.
            // Reverse only the already-resolved words for REV opcodes.
            let a=s(self,0)?;
            let b=if op.unary() {None} else {Some(s(self,1)?)};
            let (a,b)=if reverse {(b.expect("reverse binary"),Some(a))} else {(a,b)};
            let (r,_)=op.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,false);
            return Ok(r);
        }
        if let Some(op)=VectorWordOp::decode(name) {
            let a=s(self,0)?;
            let b=s(self,1)?;
            let d=if op.arity()==3 {Some(s(self,2)?)}else{None};
            return Ok(op.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,d));
        }
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match name {
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                self.mul_hi(a, b, name == "v_mul_hi_i32")
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let sel = match v.src.get(2) {
                    Some(&Operand::Literal(x)) => x,
                    Some(&Operand::Const(k)) => crate::resource::inline(k).ok_or(name)?,
                    _ => {
                        // A computed selector: each byte picked at run time.
                        let (a, b, sv) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                        let mut r = k(self, 0);
                        for i in 0..4u32 {
                            let (sh, ff) = (k(self, 8 * i), k(self, 0xFF));
                            let sel = self.s.m.bin(c, Bin::LShr, sv, sh);
                            let sel = self.s.m.bin(c, Bin::And, sel, ff);
                            // Select a dword and a byte within it.
                            // Later selects handle codes 8 and above.
                            let four = k(self, 4);
                            let zero = k(self, 0);
                            let high = self.s.m.bin(c, Bin::And, sel, four);
                            let high = self.s.m.cmp(c, pred::NE, high, zero);
                            let word = self.s.m.select(c, high, a, b);
                            let three = k(self, 3);
                            let index = self.s.m.bin(c, Bin::And, sel, three);
                            let bits = self.s.m.bin(c, Bin::Shl, index, three);
                            let x = self.s.m.bin(c, Bin::LShr, word, bits);
                            let mut byte = self.s.m.bin(c, Bin::And, x, ff);
                            // 8-11: the sign of bytes 1, 3 of src1, then of src0.
                            for (n, src, bit) in [(8, b, 15), (9, b, 31), (10, a, 15), (11, a, 31)]
                            {
                                let left = k(self, 31 - bit);
                                let t = self.s.m.bin(c, Bin::Shl, src, left);
                                let k31 = k(self, 31);
                                let t = self.s.m.bin(c, Bin::AShr, t, k31);
                                let t = self.s.m.bin(c, Bin::And, t, ff);
                                let kn = k(self, n);
                                let is = self.s.m.cmp(c, pred::EQ, sel, kn);
                                byte = self.s.m.select(c, is, t, byte);
                            }
                            let (k12, z) = (k(self, 12), k(self, 0));
                            let is12 = self.s.m.cmp(c, pred::EQ, sel, k12);
                            byte = self.s.m.select(c, is12, z, byte);
                            let above = self.s.m.cmp(c, pred::IUGT, sel, k12);
                            byte = self.s.m.select(c, above, ff, byte);
                            let at = k(self, 8 * i);
                            let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                            r = self.s.m.bin(c, Bin::Or, r, byte);
                        }
                        return Ok(r);
                    }
                };
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let mut r = k(self, 0);
                for i in 0..4 {
                    let pick = sel >> (8 * i) & 0xFF;
                    let byte = match pick {
                        0..=7 => {
                            let (src, n) = if pick < 4 { (b, pick) } else { (a, pick - 4) };
                            let sh = k(self, 8 * n);
                            let t = self.s.m.bin(c, Bin::LShr, src, sh);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        8..=11 => {
                            let src = if pick < 10 { b } else { a };
                            let bit = if pick % 2 == 0 { 15 } else { 31 };
                            let left = k(self, 31 - bit);
                            let t = self.s.m.bin(c, Bin::Shl, src, left);
                            let k31 = k(self, 31);
                            let t = self.s.m.bin(c, Bin::AShr, t, k31);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        12 => continue,
                        _ => k(self, 0xFF),
                    };
                    let at = k(self, 8 * i);
                    let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                    r = self.s.m.bin(c, Bin::Or, r, byte);
                }
                r
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let f = self.unary(26, f);
                let (zero, max) = (self.s.m.f32(0), self.s.m.f32(255.0f32.to_bits()));
                let f = self.binary(35, f, zero);
                let f = self.binary(36, f, max);
                let x = self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32);
                let (three, k3) = (k(self, 3), k(self, 3));
                let sh = self.s.m.bin(c, Bin::And, b, three);
                let sh = self.s.m.bin(c, Bin::Shl, sh, k3);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let ff = k(self, 0xFF);
                let hole = self.s.m.bin(c, Bin::Shl, ff, sh);
                let ones = k(self, u32::MAX);
                let hole = self.s.m.bin(c, Bin::Xor, hole, ones);
                let d = self.s.m.bin(c, Bin::And, d, hole);
                self.s.m.bin(c, Bin::Or, d, x)
            }
            "v_ffbl_b32" => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                self.s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[a])
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                // Bits of the mask's low (high) half below this lane, plus src1:
                // with an all-ones mask, the lane index.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                // Mesh lanes are the console's by construction; pixel and
                // vertex lanes are the host's, as their masks are.
                if self.mask_data == MaskData::Host {
                    // Host lanes: the mask must be one (a ballot) or all lanes.
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let host = match v.src.first() {
                        Some(&Operand::Const(193)) => true,
                        Some(&Operand::Scalar { code, .. }) => {
                            inst.read(Reg::S(code)).is_some_and(|m| {
                                self.x.st.masks.contains_key(&m) || self.x.st.highs.contains_key(&m)
                            })
                        }
                        _ => false,
                    };
                    if !host {
                        return Err("v_mbcnt of a mask that is no ballot (console lane layout)");
                    }
                    self.s.flags |= flags::WAVE_OPS;
                } else if self.s.mesh.is_none() {
                    self.cross_lane(false)?;
                }
                let lane = self.console_lane();
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    lane
                } else {
                    let (k32, z) = (k(self, 32), k(self, 0));
                    let t = self.s.m.bin(c, Bin::Sub, lane, k32);
                    let low = self.s.m.cmp(c, pred::IULT, lane, k32);
                    self.s.m.select(c, low, z, t)
                };
                // (1 << below) - 1, all ones from 32 on.
                let (one, k32, ones) = (k(self, 1), k(self, 32), k(self, u32::MAX));
                let sh = m31(self, below);
                let m = self.s.m.bin(c, Bin::Shl, one, sh);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                let full = self.s.m.cmp(c, pred::IUGE, below, k32);
                let m = self.s.m.select(c, full, ones, m);
                let x = self.s.m.bin(c, Bin::And, a, m);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[x]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    let x = self.fsrc(inst, 0)?;
                    self.as_int(x)
                };
                let mask = self.src(inst, 1)?;
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                // Always false or true, NaNs included: constants, as for the
                // integer compares. As `fcmp false`/`fcmp true`, which DXC
                // never emits, WARP removes its device at the first dispatch.
                if op == "f" || op == "tru" {
                    self.lane(inst, Some(op == "tru"));
                    return Ok(());
                }
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                let op=FloatRelation::decode(op).ok_or(inst.name())?;
                match op {
                    FloatRelation::OrderedNotEqual=>{
                        // Avoid fcmp ONE: a known AMD driver issue treats
                        // it as unordered. Preserve the two ordered tests.
                        let lt=self.s.m.cmp(c,pred::OLT,a,b);
                        let gt=self.s.m.cmp(c,pred::OGT,a,b);
                        self.s.m.bin(c,Bin::Or,lt,gt)
                    }
                    FloatRelation::Predicate(p)=>self.s.m.cmp(c,p,a,b),
                }
            }
            "u64" | "i64" => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let p=IntRelation::decode(op).ok_or("a 64-bit compare")?.predicate(ty=="i64");
                self.s.m.cmp(c, p, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                if matches!(op,"f"|"t") {
                    self.lane(inst,Some(op=="t"));
                    return Ok(());
                }
                let p=IntRelation::decode(op).ok_or("an integer compare")?
                    .predicate(ty=="i32"||ty=="i16");
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

}


// Typed production VALU mapping. The existing vector write/EXEC path stays
// outside the recipe; SCC is never requested for these instructions.
fn vector32_recipe(name:&str)->Option<(Scalar32Op,bool)> {
    use Scalar32Op::*;
    Some(match name {
        "v_and_b32"=>(Logic(Bin::And,false,false),false),
        "v_or_b32"=>(Logic(Bin::Or,false,false),false),
        "v_xor_b32"=>(Logic(Bin::Xor,false,false),false),
        "v_xnor_b32"=>(Logic(Bin::Xor,false,true),false),
        "v_not_b32"=>(Not,false),
        "v_add_nc_u32"=>(Add(false),false),
        "v_sub_nc_u32"=>(Sub(false),false),
        "v_subrev_nc_u32"=>(Sub(false),true),
        "v_mul_lo_u32"=>(Mul,false),
        "v_lshlrev_b32"=>(Shift(Bin::Shl),true),
        "v_lshrrev_b32"=>(Shift(Bin::LShr),true),
        "v_ashrrev_i32"=>(Shift(Bin::AShr),true),
        "v_min_u32"=>(MinMax(pred::IULT),false),
        "v_max_u32"=>(MinMax(pred::IUGT),false),
        "v_min_i32"=>(MinMax(pred::SLT),false),
        "v_max_i32"=>(MinMax(pred::SGT),false),
        _=>return None,
    })
}


// Pure word ALU, independent of lane state, operand modifiers, and register
// writes. All accepted mnemonics use this production recipe; no second
// implementation is retained in the legacy integer dispatch.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum VectorWordOp {
    ShiftCombine(Bin), AddShift, Combine(Bin,Bin), Mul24(bool),
    Mad24(bool), Extract(bool), Insert, Align(bool), Mask, Order3(bool,u8),
}
impl VectorWordOp {
    fn decode(name:&str)->Option<Self> {
        use VectorWordOp::*;
        Some(match name {
            "v_lshl_add_u32"=>ShiftCombine(Bin::Add),
            "v_lshl_or_b32"=>ShiftCombine(Bin::Or),
            "v_add_lshl_u32"=>AddShift,
            "v_and_or_b32"=>Combine(Bin::And,Bin::Or),
            "v_or3_b32"=>Combine(Bin::Or,Bin::Or),
            "v_xad_u32"=>Combine(Bin::Xor,Bin::Add),
            "v_add3_u32"=>Combine(Bin::Add,Bin::Add),
            "v_xor3_b32"=>Combine(Bin::Xor,Bin::Xor),
            "v_mul_u32_u24"=>Mul24(false),"v_mul_i32_i24"=>Mul24(true),
            "v_mad_u32_u24"=>Mad24(false),"v_mad_i32_i24"=>Mad24(true),
            "v_bfe_u32"=>Extract(false),"v_bfe_i32"=>Extract(true),
            "v_bfi_b32"=>Insert,
            "v_alignbit_b32"=>Align(false),"v_alignbyte_b32"=>Align(true),
            "v_bfm_b32"=>Mask,
            "v_min3_u32"=>Order3(false,0),"v_max3_u32"=>Order3(false,1),"v_med3_u32"=>Order3(false,2),
            "v_min3_i32"=>Order3(true,0),"v_max3_i32"=>Order3(true,1),"v_med3_i32"=>Order3(true,2),
            _=>return None,
        })
    }
    fn arity(self)->usize {if matches!(self,Self::Mul24(_)|Self::Mask) {2}else{3}}
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,d:Option<E::Word>)->E::Word {
        use VectorWordOp::*;
        let third=||d.expect("ternary word operation");
        let mask31=|e:&mut E,x| {let k=e.word(31);e.bin(Bin::And,x,k)};
        let pick=|e:&mut E,p,x,y|{let c=e.cmp(p,x,y);e.select(c,x,y)};
        match self {
            ShiftCombine(op)=>{let b=mask31(e,b);let t=e.bin(Bin::Shl,a,b);e.bin(op,t,third())}
            AddShift=>{let t=e.bin(Bin::Add,a,b);let d=mask31(e,third());e.bin(Bin::Shl,t,d)}
            Combine(first,second)=>{let t=e.bin(first,a,b);e.bin(second,t,third())}
            Mul24(signed)|Mad24(signed)=>{
                let sh=e.word(8);
                let op=if signed {Bin::AShr}else{Bin::LShr};
                let a=e.bin(Bin::Shl,a,sh);
                let a=e.bin(op,a,sh);
                let b=e.bin(Bin::Shl,b,sh);
                let b=e.bin(op,b,sh);
                let m=e.bin(Bin::Mul,a,b);
                if matches!(self,Mad24(_)) {e.bin(Bin::Add,m,third())}else{m}
            }
            Extract(signed)=>{let w=mask31(e,third());bitfield_recipe(e,a,b,w,signed)}
            Insert=>{
                let ones=e.word(u32::MAX);
                let nm=e.bin(Bin::Xor,a,ones);
                let x=e.bin(Bin::And,a,b);
                let y=e.bin(Bin::And,nm,third());
                e.bin(Bin::Or,x,y)
            }
            Align(bytes)=>{
                let sh=if bytes {
                    let three=e.word(3);let t=e.bin(Bin::And,third(),three);
                    let k3=e.word(3);e.bin(Bin::Shl,t,k3)
                }else{mask31(e,third())};
                let k32=e.word(32);
                let lo=e.bin(Bin::LShr,b,sh);
                let left=e.bin(Bin::Sub,k32,sh);
                let left=mask31(e,left);
                let hi=e.bin(Bin::Shl,a,left);
                let zero=e.word(0);
                let none=e.cmp(pred::EQ,sh,zero);
                let hi=e.select(none,zero,hi);
                e.bin(Bin::Or,lo,hi)
            }
            Mask=>{
                let one=e.word(1);
                let a=mask31(e,a);let b=mask31(e,b);
                let m=e.bin(Bin::Shl,one,a);
                let m=e.bin(Bin::Sub,m,one);
                e.bin(Bin::Shl,m,b)
            }
            Order3(signed,kind)=>{
                let (lt,gt)=if signed {(pred::SLT,pred::SGT)}else{(pred::IULT,pred::IUGT)};
                match kind {
                    0=>{let t=pick(e,lt,a,b);pick(e,lt,t,third())}
                    1=>{let t=pick(e,gt,a,b);pick(e,gt,t,third())}
                    _=>{let lo=pick(e,lt,a,b);let hi=pick(e,gt,a,b);
                        let t=pick(e,lt,hi,third());pick(e,gt,lo,t)}
                }
            }
        }
    }
}


#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum FloatRelation { OrderedNotEqual, Predicate(u8) }
impl FloatRelation {
    fn decode(name:&str)->Option<Self> {
        Some(Self::Predicate(match name {
            "lg"=>return Some(Self::OrderedNotEqual),
            "lt"=>pred::OLT,"eq"=>pred::OEQ,"le"=>pred::OLE,
            "gt"=>pred::OGT,"ge"=>pred::OGE,"o"=>pred::ORD,"u"=>pred::UNO,
            "nge"=>pred::ULT,"nlg"=>pred::UEQ,"ngt"=>pred::ULE,
            "nle"=>pred::UGT,"neq"=>pred::UNE,"nlt"=>pred::UGE,
            _=>return None,
        }))
    }
}
#[cfg(test)]
mod nte2_float_relation_tests {
    use super::*;
    #[test]
    fn predicate_selection_preserves_ordered_and_unordered_cases() {
        for (name,p) in [("lt",pred::OLT),("eq",pred::OEQ),("le",pred::OLE),
            ("gt",pred::OGT),("ge",pred::OGE),("o",pred::ORD),("u",pred::UNO),
            ("nge",pred::ULT),("nlg",pred::UEQ),("ngt",pred::ULE),
            ("nle",pred::UGT),("neq",pred::UNE),("nlt",pred::UGE)] {
            assert_eq!(FloatRelation::decode(name),Some(FloatRelation::Predicate(p)));
        }
        assert_eq!(FloatRelation::decode("lg"),Some(FloatRelation::OrderedNotEqual));
        for name in ["class","f","tru","invalid"] {assert!(FloatRelation::decode(name).is_none());}
    }
}
