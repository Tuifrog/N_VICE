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
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg.checked_add(1).ok_or("a 64-bit VGPR source outside the register file")?)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code.checked_add(1).ok_or("a 64-bit SGPR source outside the register file")?))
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
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg),
                Reg::V(reg.checked_add(1).ok_or("a 64-bit VGPR source outside the register file")?))?,
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code.checked_add(1).ok_or("a 64-bit SGPR source outside the register file")?))?
            }
            Operand::Const(128) | Operand::Scalar { code: NULL, .. } => (self.s.m.i32(0), self.s.m.i32(0)),
            // The integer inline constant bank is sign-extended to the operand width.
            // These are raw bits, not an integer-to-floating-point conversion.
            Operand::Const(k @ 129..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                (self.s.m.i32(x), self.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
            }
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

    /// Compute binary32 ADD/SUB/SUBREV/MUL with explicitly selected MODE.
    /// The wider integer recipe avoids dependence on host FTZ and rounding.
    /// Nonfinite results retain the existing native special-value policy.
    fn mode_f32_arithmetic(&mut self,inst:&Inst,op:Float32Op,a:V,b:V,round:u8,denorm:u8,guard:Option<V>)->Result<(),Why> {
        let c=self.cur;
        let (mut a,mut b)=(self.as_int(a),self.as_int(b));
        if denorm&1==0 {
            let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
            a=flush_f32_word(&mut e,a);b=flush_f32_word(&mut e,b);
        }
        let af=self.as_float(a);let bf=self.as_float(b);
        let native=match op {
            Float32Op::Add=>self.s.m.bin(c,Bin::Add,af,bf),
            Float32Op::Sub=>self.s.m.bin(c,Bin::Sub,af,bf),
            Float32Op::SubRev=>self.s.m.bin(c,Bin::Sub,bf,af),
            Float32Op::Mul=>self.s.m.bin(c,Bin::Mul,af,bf),
            _=>return Err("not a basic f32 operation"),
        };
        let native=self.as_int(native);
        let expmask=self.s.m.i32(0x7f800000);
        let ae=self.s.m.bin(c,Bin::And,a,expmask);let be=self.s.m.bin(c,Bin::And,b,expmask);
        let ac=self.s.m.cmp(c,pred::EQ,ae,expmask);let bc=self.s.m.cmp(c,pred::EQ,be,expmask);
        let special=self.s.m.bin(c,Bin::Or,ac,bc);
        if op==Float32Op::SubRev {std::mem::swap(&mut a,&mut b);}
        if matches!(op,Float32Op::Sub|Float32Op::SubRev) {
            let sign=self.s.m.i32(0x80000000);b=self.s.m.bin(c,Bin::Xor,b,sign);
        }
        let aw=self.widen_word_for_arithmetic(a);let bw=self.widen_word_for_arithmetic(b);
        self.s.flags|=flags::INT64;
        let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
        let result=if op==Float32Op::Mul{binary64_mul(&mut e,aw,bw,round)}else{binary64_add(&mut e,aw,bw,round)};
        let (lo,hi)=self.split64(result);
        let bits=narrow_f64_mode(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,round,true,true);
        let bits=self.s.m.select(c,special,native,bits);
        self.write_mode_f32_bits(inst,bits,round,denorm&2!=0,guard)
    }
    fn widen_word_for_arithmetic(&mut self,bits:V)->V {
        let c=self.cur;let mask=self.s.m.i32(0x7fffff);
        let frac=self.s.m.bin(c,Bin::And,bits,mask);
        let leading=BitIntrinsic::FirstHighUnsigned.emit(self,frac);
        let (lo,hi)=widen_f32_words(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits,leading,true);
        self.join64(lo,hi)
    }

    /// GFX10 float-mode-aware conversion, using exact integer rounding.
    /// Apply OMOD and CLAMP before flushing the destination, as in f64_output.
    fn convert_f32_from_f64(&mut self,inst:&Inst,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        if v.opsel!=0||v.abs&!1!=0||v.neg&!1!=0 {return Err("binary64 narrowing modifiers");}
        let round=self.float_mode.field(0,2).ok_or("unknown f32 rounding mode")?;
        let keep_input=self.float_mode.field(6,1).ok_or("unknown binary64 input denormal mode")?!=0;
        let keep_output=self.float_mode.field(5,1).ok_or("unknown f32 output denormal mode")?!=0;
        let (lo,hi)=self.f64_pair(inst,0)?;
        let c=self.cur;
        let bits=narrow_f64_mode(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,round,keep_input,true);
        self.write_mode_f32_bits(inst,bits,round,keep_output,guard)
    }
    fn write_mode_f32_bits(&mut self,inst:&Inst,mut bits:V,round:u8,keep_output:bool,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        let c=self.cur;
        if v.omod!=0 {
            let mask=self.s.m.i32(0x7fffff);
            let frac=self.s.m.bin(c,Bin::And,bits,mask);
            let leading=BitIntrinsic::FirstHighUnsigned.emit(self,frac);
            let shift=self.s.m.i32([0,1,2,-1i32][usize::from(v.omod)] as u32);
            bits=ldexp_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits,shift,leading,false,round,3);
        }
        let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
        if v.clamp {bits=saturate_f32_word(&mut e,bits);}
        if !keep_output {bits=flush_f32_word(&mut e,bits);}
        let Some(Operand::Vector{reg,..})=v.dst else{return Err("mode-aware f32 destination");};
        if inst.write(Reg::V(reg)).is_none(){return Err("mode-aware f32 destination missing from SSA");}
        self.write(inst,Reg::V(reg),bits,guard);
        Ok(())
    }

    /// Widening conversions and truncating f64-to-integer conversions use
    /// integer DXIL only, without requiring the DOUBLES feature. Refuse
    /// modifiers not yet modelled rather than silently dropping them.
    fn convert_f64(&mut self,inst:&Inst,opcode:Operation,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else {unreachable!()};
        if v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some()
            ||v.abs&!1!=0||v.neg&!1!=0
            ||(matches!(opcode,Operation::VCvtI32F64|Operation::VCvtU32F64)&&(v.clamp||v.omod!=0)) {
            return Err("unsupported modifiers on f64 conversion");
        }
        let c=self.cur;
        if matches!(opcode,Operation::VCvtI32F64|Operation::VCvtU32F64) {
            let (lo,hi)=self.f64_pair(inst,0)?;
            let denorm=self.float_mode.field(6,2).ok_or("unknown binary64 denormal mode")?;
            let (lo,hi)=if denorm&1==0 {flush_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi)}else{(lo,hi)};
            let r=f64_to_int_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,opcode==Operation::VCvtU32F64);
            return self.write_i(inst,r,guard);
        }
        let (lo,hi)=if opcode==Operation::VCvtF64F32 {
            let keep_sub=self.float_mode.field(4,1).ok_or("unknown f32 input denormal mode")?!=0;
            let op=v.src.first().ok_or("f64 conversion input")?;
            let mut bits=self.operand(inst,op)?;
            if v.abs&1!=0 {let mask=self.s.m.i32(0x7fffffff);bits=self.s.m.bin(c,Bin::And,bits,mask);}
            if v.neg&1!=0 {let sign=self.s.m.i32(0x80000000);bits=self.s.m.bin(c,Bin::Xor,bits,sign);}
            let mask=self.s.m.i32(0x7fffff);
            let fraction=self.s.m.bin(c,Bin::And,bits,mask);
            let leading=BitIntrinsic::FirstHighUnsigned.emit(self,fraction);
            widen_f32_words(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits,leading,keep_sub)
        }else{
            let x=self.src(inst,0)?;
            let zero=self.s.m.i32(0);
            let negative=if opcode==Operation::VCvtF64I32 {self.s.m.cmp(c,pred::SLT,x,zero)}else{self.s.m.cmp(c,pred::NE,zero,zero)};
            let neg=self.s.m.bin(c,Bin::Sub,zero,x);
            let mag=self.s.m.select(c,negative,neg,x);
            let leading=BitIntrinsic::FirstHighUnsigned.emit(self,mag);
            widen_i32_words(&mut Scalar32Dxil{module:&mut self.s.m,block:c},mag,negative,leading)
        };
        let round=self.float_mode.field(2,2).ok_or("unknown binary64 round mode")?;
        let denorm=self.float_mode.field(6,2).ok_or("unknown binary64 denormal mode")?;
        self.f64_output(inst,(lo,hi),round,denorm,guard)
    }

    /// Validate both SSA destinations before writing either, and use the
    /// same EXEC guard for the two dwords even when sources alias them.
    fn write_vgpr_pair(&mut self,inst:&Inst,lo:V,hi:V,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        let Some(Operand::Vector{reg,..})=v.dst else{return Err("a wide VGPR destination");};
        let next=reg.checked_add(1).ok_or("a wide VGPR destination register pair")?;
        if inst.write(Reg::V(reg)).is_none()||inst.write(Reg::V(next)).is_none() {
            return Err("a wide VGPR destination pair missing from SSA");
        }
        self.write(inst,Reg::V(reg),lo,guard);
        self.write(inst,Reg::V(next),hi,guard);
        Ok(())
    }

    /// Binary64 unary operations with statically known denormal policy.
    /// Floating destinations use the same output policy as binary64 arithmetic.
    fn unary_f64(&mut self,inst:&Inst,opcode:Operation,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        if v.opsel!=0||v.abs&!1!=0||v.neg&!1!=0||
            (opcode==Operation::VFrexpExpI32F64 && (v.clamp||v.omod!=0)) {
            return Err("invalid modifiers on binary64 unary operation");
        }
        let denorm=self.float_mode.field(6,2).ok_or("unknown binary64 denormal mode")?;
        let c=self.cur;
        let (lo,hi)=self.f64_pair(inst,0)?;
        let (lo,hi)=if denorm&1==0{flush_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi)}else{(lo,hi)};
        let (lo,hi)=if let Some(mode)=F64Integral::decode(opcode) {
            f64_integral(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,mode)
        }else{
            let mask=self.s.m.i32(0xfffff);
            let frac=self.s.m.bin(c,Bin::And,hi,mask);
            let lzlo=BitIntrinsic::FirstHighUnsigned.emit(self,lo);
            let lzhi=BitIntrinsic::FirstHighUnsigned.emit(self,frac);
            let (lo,hi,exp)=f64_frexp(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,lzlo,lzhi);
            if opcode==Operation::VFrexpExpI32F64 {return self.write_i(inst,exp,guard);}
            (lo,hi)
        };
        let round=self.float_mode.field(2,2).ok_or("unknown binary64 round mode")?;
        self.f64_output(inst,(lo,hi),round,denorm,guard)
    }

    fn scale_f64(&mut self,lo:V,hi:V,n:V,round:u8,denorm:u8)->(V,V) {
        let c=self.cur;
        let mask=self.s.m.i32(0xfffff); let frac=self.s.m.bin(c,Bin::And,hi,mask);
        let lzlo=BitIntrinsic::FirstHighUnsigned.emit(self,lo);
        let lzhi=BitIntrinsic::FirstHighUnsigned.emit(self,frac);
        ldexp_f64_words(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,n,lzlo,lzhi,round,denorm)
    }

    fn make_f64(&mut self, a:(V,V))->V {
        self.s.flags|=flags::DOUBLES;
        let ty=self.s.m.double();
        self.s.op(self.cur,"makeDouble.f64",Attr::ReadNone,ty,101,&[a.0,a.1])
    }
    fn split_f64(&mut self, x:V)->(V,V) {
        let c=self.cur; let i=self.s.t.i32;
        let ty=self.s.m.named_struct("dx.types.splitdouble",vec![i,i]);
        let x=self.s.op(c,"splitDouble.f64",Attr::ReadNone,ty,102,&[x]);
        (self.s.m.extract(c,x,0),self.s.m.extract(c,x,1))
    }
    fn native_f64_div(&mut self,a:V,b:V)->V {
        self.s.flags|=flags::DOUBLES|flags::DOUBLE_EXTENSIONS;
        // LLVM bitcode opcode 3 encodes UDiv for integers and FDiv for floats.
        self.s.m.bin(self.cur,Bin::UDiv,a,b)
    }
    fn native_f64_fma(&mut self,a:V,b:V,d:V)->V {
        self.s.flags|=flags::DOUBLES|flags::DOUBLE_EXTENSIONS;
        let ty=self.s.m.double();
        self.s.op(self.cur,"tertiary.f64",Attr::ReadNone,ty,47,&[a,b,d])
    }
    fn f64_constant(&mut self, hi:u32)->V {
        let lo=self.s.m.i32(0); let hi=self.s.m.i32(hi); self.make_f64((lo,hi))
    }
    fn f64_output(&mut self,inst:&Inst,a:(V,V),round:u8,denorm:u8,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else {unreachable!()};
        let mut a=a;
        if v.omod!=0 {
            let shift=self.s.m.i32([0,1,2,-1i32][usize::from(v.omod)] as u32);
            a=self.scale_f64(a.0,a.1,shift,round,3);
        }
        let mut e=Scalar32Dxil{module:&mut self.s.m,block:self.cur};
        if v.clamp {a=saturate_f64_words(&mut e,a.0,a.1);}
        if denorm&2==0 {a=flush_f64(&mut e,a.0,a.1);}
        self.write_vgpr_pair(inst,a.0,a.1,guard)
    }

    /// Square-root seed on a normalized mantissa (always in [1,4)), then
    /// refine in binary64. Scaling the exponent afterwards avoids over/underflow
    /// of the iteration even for the smallest subnormal and largest finite input.
    /// The ISA specifies approximate reciprocal/sqrt precision, not bit identity.
    fn sqrt_f64_words(&mut self,a:(V,V),round:u8)->(V,V) {
        let c=self.cur; let mask=self.s.m.i32(0xfffff); let f=self.s.m.bin(c,Bin::And,a.1,mask);
        let lzlo=BitIntrinsic::FirstHighUnsigned.emit(self,a.0);
        let lzhi=BitIntrinsic::FirstHighUnsigned.emit(self,f);
        let (ml,mh,ex)=f64_frexp(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a.0,a.1,lzlo,lzhi);
        let one=self.s.m.i32(1); let zero=self.s.m.i32(0); let twenty=self.s.m.i32(20);
        let ex=self.s.m.bin(c,Bin::Sub,ex,one);
        let odd=self.s.m.bin(c,Bin::And,ex,one);
        let shift=self.s.m.bin(c,Bin::AShr,ex,one);
        let odd=self.s.m.bin(c,Bin::Shl,odd,twenty);
        let mant=self.s.m.bin(c,Bin::And,mh,mask); let bias=self.s.m.i32(0x3ff00000);
        let mh=self.s.m.bin(c,Bin::Or,mant,bias); let mh=self.s.m.bin(c,Bin::Add,mh,odd);
        let n=self.make_f64((ml,mh));
        let bits=self.f64_to_f32_bits(ml,mh); let f=self.as_float(bits);
        let seed=self.unary(24,f); let seed=self.as_int(seed);
        let fracmask=self.s.m.i32(0x7fffff); let frac=self.s.m.bin(c,Bin::And,seed,fracmask);
        let leading=BitIntrinsic::FirstHighUnsigned.emit(self,frac);
        let seed=widen_f32_words(&mut Scalar32Dxil{module:&mut self.s.m,block:c},seed,leading,true);
        let mut root=self.make_f64(seed); let half=self.f64_constant(0x3fe00000);
        for _ in 0..2 {
            let q=self.native_f64_div(n,root);
            let sum=self.s.m.bin(c,Bin::Add,root,q);
            root=self.s.m.bin(c,Bin::Mul,half,sum);
        }
        let root=self.split_f64(root); let (lo,hi)=self.scale_f64(root.0,root.1,shift,round,3);
        let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
        let cl=float64_class(&mut e,a.0,a.1); let k1=e.word(1); let k2=e.word(2); let k5=e.word(5); let k6=e.word(6); let k9=e.word(9);
        let nan=e.cmp(pred::IULE,cl,k1); let neg=e.cmp(pred::IUGE,cl,k2); let neg5=e.cmp(pred::IULT,cl,k5); let neg=e.and_condition(neg,neg5);
        let z5=e.cmp(pred::EQ,cl,k5); let z6=e.cmp(pred::EQ,cl,k6); let inf=e.cmp(pred::EQ,cl,k9); let keep=e.or_condition(z5,z6); let keep=e.or_condition(keep,inf);
        let q=e.word(0x80000); let qh=e.bin(Bin::Or,a.1,q); let bad=e.word(0xfff80000);
        let lo=e.select(neg,zero,lo); let hi=e.select(neg,bad,hi);
        let lo=e.select(keep,a.0,lo); let hi=e.select(keep,a.1,hi);
        (e.select(nan,a.0,lo),e.select(nan,qh,hi))
    }

    fn division_f64(&mut self,inst:&Inst,opcode:Operation,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else {unreachable!()};
        if v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {return Err("binary64 division operand layout");}
        let round=self.float_mode.field(2,2).ok_or("unknown binary64 round mode")?;
        let denorm=self.float_mode.field(6,2).ok_or("unknown binary64 denormal mode")?;
        let c=self.cur; let a=self.f64_pair(inst,0)?; let b=self.f64_pair(inst,1)?; let d=self.f64_pair(inst,2)?;
        if opcode==Operation::VDivFixupF64 {
            let out=div_fixup_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,d,round);
            return self.f64_output(inst,out,round,denorm,guard);
        }
        if round!=0 {return Err("directed rounding on native binary64 division sequence");}
        if opcode==Operation::VDivScaleF64 {
            let one=self.f64_constant(0x3ff00000); let den=self.make_f64(b); let num=self.make_f64(d);
            let recip=self.native_f64_div(one,den); let quotient=self.native_f64_div(num,den);
            let recip=self.split_f64(recip); let quotient=self.split_f64(quotient);
            let (shift,flag,zero)={
                let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                let rc=float64_class(&mut e,recip.0,recip.1); let qc=float64_class(&mut e,quotient.0,quotient.1);
                let four=e.word(4); let seven=e.word(7);
                let r4=e.cmp(pred::EQ,rc,four); let r7=e.cmp(pred::EQ,rc,seven); let rs=e.or_condition(r4,r7);
                let q4=e.cmp(pred::EQ,qc,four); let q7=e.cmp(pred::EQ,qc,seven); let qs=e.or_condition(q4,q7);
                div_scale_f64_flags(&mut e,a,b,d,rs,qs)
            };
            let (lo,hi)=self.scale_f64(a.0,a.1,shift,round,3);
            let z=self.s.m.i32(0); let nan=self.s.m.i32(0x7ff80000);
            let lo=self.s.m.select(c,zero,z,lo); let hi=self.s.m.select(c,zero,nan,hi);
            self.f64_output(inst,(lo,hi),round,denorm,guard)?;
            self.record_vector_carry(inst,v.carry,flag);
            return Ok(());
        }
        let m=inst.read(Reg::S(crate::ir::VCC)).and_then(|v|self.x.st.masks.get(&v).copied()).ok_or("v_div_fmas_f64 without VCC")?;
        let vcc=self.boolean(m,c)?;
        // FMAS accepts denormals, irrespective of the normal input flush mode.
        let x=self.make_f64(a); let y=self.make_f64(b); let z=self.make_f64(d);
        let raw=self.native_f64_fma(x,y,z); let raw=self.split_f64(raw);
        let shift=self.s.m.i32(64);
        // Scale the addend and one multiplicand before FMA when finite
        // scaling cannot overflow. This preserves subnormal residuals
        // that would be rounded away by scaling the rounded FMA result.
        let safe=|l:&mut Self,hi:V| {
            let mask=l.s.m.i32(0x7ff00000); let exp=l.s.m.bin(c,Bin::And,hi,mask);
            let limit=l.s.m.i32(0x7be00000); l.s.m.cmp(c,pred::IULE,exp,limit)
        };
        let sa=safe(self,a.1); let sb=safe(self,b.1); let sd=safe(self,d.1);
        let ab=self.s.m.bin(c,Bin::Or,sa,sb); let safe=self.s.m.bin(c,Bin::And,ab,sd);
        let aa=self.scale_f64(a.0,a.1,shift,round,3); let bb=self.scale_f64(b.0,b.1,shift,round,3);
        let dd=self.scale_f64(d.0,d.1,shift,round,3);
        let aa=self.make_f64(aa); let bb=self.make_f64(bb); let dd=self.make_f64(dd);
        let sx=self.s.m.select(c,sa,aa,x); let sy=self.s.m.select(c,sa,y,bb);
        let scaled=self.native_f64_fma(sx,sy,dd); let scaled=self.split_f64(scaled);
        // Large addends/multiplicands cannot produce a tiny cancellation
        // residual at binary64 precision; retain the unscaled result for
        // the overflow-risk path instead of feeding infinities to FMA.
        let fallback=self.scale_f64(raw.0,raw.1,shift,round,3);
        let scaled=(self.s.m.select(c,safe,scaled.0,fallback.0),self.s.m.select(c,safe,scaled.1,fallback.1));
        let lo=self.s.m.select(c,vcc,scaled.0,raw.0); let hi=self.s.m.select(c,vcc,scaled.1,raw.1);
        self.f64_output(inst,(lo,hi),round,denorm,guard)
    }

    /// TRIG_PREOP is a table lookup, not host sin/cos or division. It uses
    /// only integer DXIL and the existing correctly bounded binary64 scaler.
    fn trig_preop_f64(&mut self,inst:&Inst,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        if v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some()||v.abs&!1!=0||v.neg&!1!=0 {
            return Err("binary64 trig preop operand layout");
        }
        // Output modifiers have not been verified on the guest target.
        if v.clamp||v.omod!=0 {return Err("binary64 trig preop output modifiers");}
        let keep=self.float_mode.field(7,1).ok_or("unknown binary64 output denormal mode")?;
        let (_,hi)=self.f64_pair(inst,0)?; let segment=self.src(inst,1)?;
        let c=self.cur;
        let (lo,hi,scale)=trig_preop_window(&mut Scalar32Dxil{module:&mut self.s.m,block:c},hi,segment);
        let lzlo=BitIntrinsic::FirstHighUnsigned.emit(self,lo);
        let lzhi=BitIntrinsic::FirstHighUnsigned.emit(self,hi);
        let (lo,hi)=trig_preop_integer(&mut Scalar32Dxil{module:&mut self.s.m,block:c},lo,hi,lzlo,lzhi);
        let (lo,hi)=self.scale_f64(lo,hi,scale,3,1|(keep<<1));
        self.write_vgpr_pair(inst,lo,hi,guard)
    }

    fn arithmetic_f64(&mut self,inst:&Inst,opcode:Operation,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{unreachable!()};
        if v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {return Err("binary64 operand layout");}
        let denorm=self.float_mode.field(6,2).ok_or("unknown binary64 denormal mode")?;
        let round=self.float_mode.field(2,2).ok_or("unknown binary64 round mode")?;
        let c=self.cur; let a=self.f64_pair(inst,0)?;
        if opcode==Operation::VLdexpF64 {
            let n=self.src(inst,1)?; let out=self.scale_f64(a.0,a.1,n,round,denorm|2);
            return self.f64_output(inst,out,round,denorm,guard);
        }
        let a=if denorm&1==0 {flush_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a.0,a.1)}else{a};
        if matches!(opcode,Operation::VRcpF64|Operation::VRsqF64|Operation::VSqrtF64|Operation::VFractF64) {
            if round!=0 && opcode!=Operation::VFractF64 {return Err("directed rounding on native binary64 unary arithmetic");}
            let out=if opcode==Operation::VFractF64 {
                let floor=f64_integral(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a.0,a.1,F64Integral::Floor);
                let x=self.make_f64(a); let y=self.make_f64(floor);
                let v=self.s.m.bin(c,Bin::Sub,x,y); let native=self.split_f64(v);
                if round==0 {native} else {
                    let sign=self.s.m.i32(0x80000000);let neg=self.s.m.bin(c,Bin::Xor,floor.1,sign);
                    let aw=self.join64(a.0,a.1);let bw=self.join64(floor.0,neg);
                    self.s.flags|=flags::INT64;
                    let r=binary64_add(&mut Scalar32Dxil{module:&mut self.s.m,block:c},aw,bw,round);
                    let r=self.split64(r);
                    let mask=self.s.m.i32(0x7ff00000);let exp=self.s.m.bin(c,Bin::And,a.1,mask);
                    let special=self.s.m.cmp(c,pred::EQ,exp,mask);
                    (self.s.m.select(c,special,native.0,r.0),self.s.m.select(c,special,native.1,r.1))
                }
            }else{
                let a=if opcode==Operation::VRcpF64 {a}else{self.sqrt_f64_words(a,round)};
                if opcode==Operation::VSqrtF64 {a}else{
                    let one=self.f64_constant(0x3ff00000); let x=self.make_f64(a);
                    let out=self.native_f64_div(one,x); self.split_f64(out)
                }
            };
            return self.f64_output(inst,out,round,denorm,guard);
        }
        let b=self.f64_pair(inst,1)?;
        let b=if denorm&1==0 {flush_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},b.0,b.1)}else{b};
        let out=if matches!(opcode,Operation::VMinF64|Operation::VMaxF64) {
            let ieee=self.float_mode.field(9,1).ok_or("unknown IEEE mode for binary64 min/max")?!=0;
            f64_minmax(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,opcode==Operation::VMaxF64,ieee)
        }else if matches!(opcode,Operation::VAddF64|Operation::VMulF64) && round!=0 {
            // Preserve the existing native special-value policy; use the
            // exact integer significand path for finite directed add/multiply.
            let x=self.make_f64(a);let y=self.make_f64(b);
            let native=self.s.m.bin(c,if opcode==Operation::VAddF64{Bin::Add}else{Bin::Mul},x,y);let native=self.split_f64(native);
            let aw=self.join64(a.0,a.1);let bw=self.join64(b.0,b.1);
            self.s.flags|=flags::INT64;
            let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
            let result=if opcode==Operation::VAddF64{binary64_add(&mut e,aw,bw,round)}else{binary64_mul(&mut e,aw,bw,round)};
            let result=self.split64(result);
            let mask=self.s.m.i32(0x7ff00000);
            let ae=self.s.m.bin(c,Bin::And,a.1,mask);let be=self.s.m.bin(c,Bin::And,b.1,mask);
            let ac=self.s.m.cmp(c,pred::EQ,ae,mask);let bc=self.s.m.cmp(c,pred::EQ,be,mask);
            let special=self.s.m.bin(c,Bin::Or,ac,bc);
            (self.s.m.select(c,special,native.0,result.0),self.s.m.select(c,special,native.1,result.1))
        }else {
            if round!=0 {return Err("directed rounding on native binary64 arithmetic");}
            let x=self.make_f64(a); let y=self.make_f64(b);
            let result=match opcode {
                Operation::VAddF64=>self.s.m.bin(c,Bin::Add,x,y),
                Operation::VMulF64=>self.s.m.bin(c,Bin::Mul,x,y),
                Operation::VFmaF64=>{
                    let t=self.f64_pair(inst,2)?;
                    let t=if denorm&1==0{flush_f64(&mut Scalar32Dxil{module:&mut self.s.m,block:c},t.0,t.1)}else{t};
                    let z=self.make_f64(t); self.native_f64_fma(x,y,z)
                },
                _=>return Err("binary64 arithmetic opcode"),
            };
            self.split_f64(result)
        };
        self.f64_output(inst,out,round,denorm,guard)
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
                4 => high = false,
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
        let h=self.half_src(inst,k)?;
        let h=float_sign_word(&mut Scalar32Dxil{module:&mut self.s.m,block:self.cur},h,0x8000,v.abs>>k&1!=0,v.neg>>k&1!=0);
        Ok(self.f16_as_f32(h))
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
        let c=self.cur;
        let r=if let Some(sd)=v.sdwa {
            // SDWA selects the destination word explicitly. In particular,
            // WORD_0 + SEXT fills the high word from bit 15, not with zero.
            if sd.dst_unused>2 {return Err("reserved SDWA destination policy");}
            match sd.dst_sel {
                4|5=>self.place_bits(inst,Reg::V(reg),x,sd.dst_sel,sd.dst_unused),
                6=>{let zero=self.s.m.i32(0);merge_half_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},zero,x,v.opsel>>3&1!=0)},
                _=>return Err("an SDWA destination of a 16-bit operation"),
            }
        }else{
            let old=match inst.read(Reg::V(reg)).map(|o|self.i32_of(o)) {
                Some(Ok(o))=>o,
                _=>self.s.m.i32(0),
            };
            merge_half_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},old,x,v.opsel>>3&1!=0)
        };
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
                |Operation::VFrexpMantF16|Operation::VFrexpExpI16F16|Operation::VDivFixupF16|Operation::VLdexpF16) {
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
        if opcode==Operation::VLdexpF16 {
            if v.clamp||v.omod!=0||v.abs&!1!=0||v.neg&!1!=0 {
                return Err("unsupported modifiers on half LDEXP");
            }
            let mut bits=self.half_src(inst,0)?;
            if v.abs&1!=0 {let mask=self.s.m.i32(0x7fff);bits=self.s.m.bin(c,Bin::And,bits,mask);}
            if v.neg&1!=0 {let sign=self.s.m.i32(0x8000);bits=self.s.m.bin(c,Bin::Xor,bits,sign);}
            // The second source is a signed i16, not a floating operand.
            // Float inline constants are not legal integer exponents.
            if matches!(v.src.get(1),Some(Operand::Const(240..=248))) {
                return Err("float inline constant as half LDEXP exponent");
            }
            let n=self.half_src(inst,1)?;
            let sh=self.s.m.i32(16);
            let n=self.s.m.bin(c,Bin::Shl,n,sh);let n=self.s.m.bin(c,Bin::AShr,n,sh);
            let r=self.ldexp_bits(bits,n,true)?;
            return self.write_half(inst,r,guard);
        }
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
                Some(self.f16_as_f32(x))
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
                    let neg=if high{v.neg_hi}else{v.neg};
                    let h=float_sign_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},h,0x8000,false,neg>>k&1!=0);
                    xs[k]=Some(self.f16_as_f32(h));
                } else {
                    xs[k]=Some(h);
                }
            }
            if let Some(x)=accumulator {
                let x=if high {let sh=self.s.m.i32(16);self.s.m.bin(c,Bin::LShr,x,sh)}else{x};
                let mask=self.s.m.i32(0xffff);
                let x=self.s.m.bin(c,Bin::And,x,mask);
                xs[2]=Some(self.f16_as_f32(x));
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
