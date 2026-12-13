impl<'a> Lower<'a> {
    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok(l.join64(lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals and the null register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    /// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
    /// `abs` and `neg` input modifiers on operand `k`.
    fn f64_pair(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        let (lo, mut hi) = match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1))?,
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))?
            }
            Operand::Const(128) => (self.s.m.i32(0), self.s.m.i32(0)),
            Operand::Const(c @ 240..=248) => {
                const INLINE_F64: [f64; 9] = [
                    0.5,
                    -0.5,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    4.0,
                    -4.0,
                    1.0 / std::f64::consts::TAU,
                ];
                let bits = INLINE_F64[(c - 240) as usize].to_bits();
                (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32))
            }
            // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
            Operand::Literal(x) => (self.s.m.i32(0), self.s.m.i32(x)),
            _ => return Err("a 64-bit float operand"),
        };
        let c = self.cur;
        if v.abs >> k & 1 != 0 {
            let mask = self.s.m.i32(0x7FFF_FFFF);
            hi = self.s.m.bin(c, Bin::And, hi, mask);
        }
        if v.neg >> k & 1 != 0 {
            let sign = self.s.m.i32(0x8000_0000);
            hi = self.s.m.bin(c, Bin::Xor, hi, sign);
        }
        Ok((lo, hi))
    }

    /// Converts IEEE-754 binary64 `(lo, hi)` to binary32 bits with round-to-nearest-even,
    /// without requiring host `DOUBLES` (`f64`) support.
    fn f64_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        narrow_f64_words(&mut Scalar32Dxil {module:&mut self.s.m,block:self.cur},lo,hi)
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let lo = self.s.m.cast(c, Cast::ZExt, lo, ty);
        let hi = self.s.m.cast(c, Cast::ZExt, hi, ty);
        let shift = self.s.m.int_const(ty, 32);
        let hi = self.s.m.bin(c, Bin::Shl, hi, shift);
        self.s.m.bin(c, Bin::Or, lo, hi)
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }

    /// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
    /// op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values here.
    fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ => self.f16_operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// An f16 source as an f32 (exact), with its abs/neg modifiers.
    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k)?;
        let f32t = self.s.t.f32;
        let mut f = self
            .s
            .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve) or zero
        // (pad; a sign extension above the high word adds nothing).
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) if keep => o,
            _ => self.s.m.i32(0),
        };
        let r=merge_half_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},old,x,high);
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    /// 16-bit operations, computed in f32 or i32: f16 sums, differences and
    /// products are exact there and round once to f16 (f32 has the 2 x 11 +
    /// 2 bits that make double rounding harmless); `None` if `name` is none.
    fn valu16(&mut self, inst: &Inst, opcode: Operation, guard: Option<V>) -> Option<Result<(), Why>> {
        // Ordinary half operations only: packed dispatch owns its own
        // source modifiers and destination layout.
        if matches!(opcode,Operation::VPkAddF16|Operation::VPkMulF16|Operation::VPkMinF16|Operation::VPkMaxF16|Operation::VPkFmaF16|Operation::VPkFmacF16
            |Operation::VPkAddU16|Operation::VPkAddI16|Operation::VPkSubU16|Operation::VPkSubI16|Operation::VPkMulLoU16
            |Operation::VPkMadU16|Operation::VPkMadI16|Operation::VPkLshlrevB16|Operation::VPkLshrrevB16|Operation::VPkAshrrevI16
            |Operation::VPkMaxU16|Operation::VPkMinU16|Operation::VPkMaxI16|Operation::VPkMinI16) {
            return None;
        }
        if half_float_recipe(opcode).is_none() && HalfIntOp::decode(opcode).is_none()
            && !matches!(opcode,Operation::VCvtF16F32|Operation::VCvtF32F16|Operation::VCvtF16U16|Operation::VCvtF16I16
                |Operation::VCvtU16F16|Operation::VCvtI16F16|Operation::VCvtNormI16F16|Operation::VCvtNormU16F16
                |Operation::VFrexpMantF16|Operation::VFrexpExpI16F16|Operation::VDivFixupF16) {
            return None;
        }
        Some(self.valu16_op(inst,opcode,guard))
    }

    fn valu16_op(&mut self,inst:&Inst,opcode:Operation,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let f32t = self.s.t.f32;
        if opcode==Operation::VDivFixupF16 {
            // Only the exact unscaled special-case form is admitted.
            // Apply input modifiers to bits, not to a host f32 NaN.
            if v.clamp||v.omod!=0 {return Err("output modifiers on half division fixup");}
            let mut words=[None;3];
            for k in 0..3 {
                let mut x=self.half_src(inst,k)?;
                if v.abs>>k&1!=0 {let mask=self.s.m.i32(0x7fff);x=self.s.m.bin(c,Bin::And,x,mask);}
                if v.neg>>k&1!=0 {let sign=self.s.m.i32(0x8000);x=self.s.m.bin(c,Bin::Xor,x,sign);}
                words[k]=Some(x);
            }
            let r=div_fixup_bits(&mut Scalar32Dxil{module:&mut self.s.m,block:c},
                words[0].unwrap(),words[1].unwrap(),words[2].unwrap(),true);
            return self.write_half(inst,r,guard);
        }
        if matches!(opcode,Operation::VFrexpMantF16|Operation::VFrexpExpI16F16) {
            if v.clamp||v.omod!=0 {return Err("output modifiers on half frexp");}
            let mut bits=self.half_src(inst,0)?;
            if v.abs&1!=0 {let m=self.s.m.i32(0x7fff);bits=self.s.m.bin(c,Bin::And,bits,m);}
            if v.neg&1!=0 {let m=self.s.m.i32(0x8000);bits=self.s.m.bin(c,Bin::Xor,bits,m);}
            let (mantissa,exp)=self.frexp_bits(bits,true);
            return self.write_half(inst,if opcode==Operation::VFrexpMantF16{mantissa}else{exp},guard);
        }
        if opcode == Operation::VCvtF32F16 {
            let f = self.half_fsrc(inst, 0)?;
            return self.write_f(inst, f, guard);
        }
        let float_result = |l: &mut Self, mut f: V| -> Result<(), Why> {
            match v.omod {
                0 => {}
                k => {
                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                    let k = l.s.m.f32(factor.to_bits());
                    f = l.s.m.bin(l.cur, Bin::Mul, f, k);
                }
            }
            if v.clamp {
                f = l.unary(7, f);
            }
            // Rounded as MODE says ([`Self::f16_narrow`]).
            let h = l.f16_narrow(f);
            l.write_half(inst, h, guard)
        };
        if opcode == Operation::VCvtF16F32 {
            let f = self.fsrc(inst, 0)?;
            return float_result(self, f);
        }
        if let Some((recipe,n,accumulator))=half_float_recipe(opcode) {
            let a=self.half_fsrc(inst,0)?;
            let b=if n>=2 {Some(self.half_fsrc(inst,1)?)}else{None};
            let third=if accumulator {
                // Preserve the destination half selected by op_sel.
                let Some(Operand::Vector {reg,..})=v.dst else {return Err("an accumulator");};
                let x=self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let x=if v.opsel>>3&1!=0 {
                    let k16=self.s.m.i32(16);
                    self.s.m.bin(c,Bin::LShr,x,k16)
                }else{x};
                let mask=self.s.m.i32(0xffff);
                let x=self.s.m.bin(c,Bin::And,x,mask);
                Some(self.s.op(c,"legacyF16ToF32",Attr::ReadNone,f32t,131,&[x]))
            } else if n==3 {Some(self.half_fsrc(inst,2)?)}else{None};
            let r=self.half_float_arithmetic(inst,recipe,a,b,third);
            return float_result(self,r);
        }
        if matches!(opcode,Operation::VCvtF16U16|Operation::VCvtF16I16) {
            let mut x=self.half_src(inst,0)?;
            let op=if opcode==Operation::VCvtF16I16 {
                let k16=self.s.m.i32(16);
                let t=self.s.m.bin(c,Bin::Shl,x,k16);
                x=self.s.m.bin(c,Bin::AShr,t,k16);
                Cast::SiToFp
            }else{Cast::UiToFp};
            let r=self.s.m.cast(c,op,x,f32t);
            return float_result(self,r);
        }
        if matches!(opcode, Operation::VCvtU16F16 | Operation::VCvtI16F16) {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            // Every half is representable in f32. Reuse the exact
            // saturating 32-bit conversion, then clamp the integer range.
            let a=self.half_fsrc(inst,0)?;
            let bits=self.as_int(a);
            let signed=opcode==Operation::VCvtI16F16;
            let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
            let r=f32_to_int_word(&mut e,bits,!signed);
            let r=clamp_integer(&mut e,r,signed,16);
            return self.write_half(inst, r, guard);
        }
        if matches!(opcode, Operation::VCvtNormI16F16 | Operation::VCvtNormU16F16) {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let r = self.cvt_norm16_source(inst,0,opcode == Operation::VCvtNormI16F16)?;
            return self.write_half(inst, r, guard);
        }
        // 16-bit integers: computed on the selected halves; optional
        // CLAMP is in the integer domain, not a floating-point modifier.
        if v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let (recipe,arity)=HalfIntOp::decode(opcode).ok_or("a 16-bit integer operation")?;
        let (a,b)=(self.half_src(inst,0)?,self.half_src(inst,1)?);
        let third=if arity==3 {Some(self.half_src(inst,2)?)}else{None};
        let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
        let r=if v.clamp {
            HalfSaturation::decode(opcode).ok_or("clamp on a non-saturating half operation")?.emit(&mut e,a,b,third)
        }else{recipe.emit(&mut e,a,b,third)};
        self.write_half(inst, r, guard)
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16_source(&mut self, inst: &Inst, source:usize,signed: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let mut h = self.half_src(inst,source)?;
        if v.abs >> source & 1 != 0 {
            let m = k(self, 0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if v.neg >> source & 1 != 0 {
            let m = k(self, 0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        Ok(norm16_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},h,signed))
    }

    /// Half `high` of source `k` of a packed (VOP3P) operation, in the low
    /// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
    /// half the high result reads. Packed integer instructions see the f32
    /// bits of an inline float constant.
    fn packed_src(&mut self, inst: &Inst, k: usize, high: bool, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
        let x = if float {
            self.f16_operand(inst, &op)?
        } else {
            self.operand(inst, &op)?
        };
        let c = self.cur;
        let x = if sel {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Packed 16-bit operations (`v_pk_*`): each half computed as the
    /// 16-bit operation does, f16 through f32 as in [`Self::valu16`].
    fn packed16(&mut self, inst: &Inst, opcode: Operation, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let float_recipe=half_float_recipe(opcode);
        let int_recipe=HalfIntOp::decode(opcode);
        let float=float_recipe.is_some();
        let n=if let Some((_,n,_))=float_recipe {n}
            else if let Some((_,n))=int_recipe {n}
            else {return Err("a packed 16-bit operation");};
        if v.omod != 0 || !float && (v.neg != 0 || v.neg_hi != 0) {
            return Err("modifiers on a packed integer operation");
        }
        let c = self.cur;
        let f32t = self.s.t.f32;
        let accumulator=if float_recipe.is_some_and(|(_,_,acc)|acc) {
            // VOP2 packed FMAC has an implicit third source (the old
            // destination), with fixed low/high selection.
            if v.sdwa.is_some()||v.dpp.is_some()||v.abs!=0||v.neg!=0||v.neg_hi!=0||v.omod!=0 {
                return Err("modifiers on packed FMAC");
            }
            let Some(Operand::Vector{reg,..})=v.dst else{return Err("a packed accumulator");};
            Some(self.i32_of(inst.read(Reg::V(reg)).ok_or("an unread packed accumulator")?)?)
        }else{None};
        let mut halves=[None;2];
        for (half,high) in [false,true].into_iter().enumerate() {
            let mut xs=[None;3];
            for k in 0..n {
                let h = if accumulator.is_some() {
                    let source=v.src.get(k).ok_or("a packed FMAC source")?;
                    // A register operand is an entire packed word.
                    // Leave ambiguous special inline FP constants refused.
                    if matches!(source,Operand::Const(240..=248)) {return Err("an inline packed FMAC constant");}
                    let x=self.operand(inst,source)?;
                    let x=if high {let sh=self.s.m.i32(16);self.s.m.bin(c,Bin::LShr,x,sh)}else{x};
                    let mask=self.s.m.i32(0xffff);
                    self.s.m.bin(c,Bin::And,x,mask)
                }else{self.packed_src(inst,k,high,float)?};
                if float {
                    let mut f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        f = self.s.m.bin(c, Bin::Sub, z, f);
                    }
                    xs[k]=Some(f);
                } else {
                    xs[k]=Some(h);
                }
            }
            if let Some(x)=accumulator {
                let x=if high {let sh=self.s.m.i32(16);self.s.m.bin(c,Bin::LShr,x,sh)}else{x};
                let mask=self.s.m.i32(0xffff);
                let x=self.s.m.bin(c,Bin::And,x,mask);
                xs[2]=Some(self.s.op(c,"legacyF16ToF32",Attr::ReadNone,f32t,131,&[x]));
            }
            let a=xs[0].expect("packed first operand");
            let b=xs[1].expect("packed second operand");
            let r=if let Some((recipe,_,_))=float_recipe {
                let mut f=self.half_float_arithmetic(inst,recipe,a,Some(b),xs[2]);
                if v.clamp {f=self.unary(7,f);}
                self.f16_narrow(f)
            } else {
                let (recipe,_)=int_recipe.expect("packed integer recipe");
                let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                if v.clamp {
                    HalfSaturation::decode(opcode).ok_or("clamp on a non-saturating packed operation")?.emit(&mut e,a,b,xs[2])
                }else{recipe.emit(&mut e,a,b,xs[2])}
            };
            let mask=self.s.m.i32(0xffff);
            halves[half]=Some(self.s.m.bin(c,Bin::And,r,mask));
        }
        let r=pack_scalar16(&mut Scalar32Dxil {module:&mut self.s.m,block:c},
            false,false,halves[0].expect("low half"),halves[1].expect("high half"));
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

}
