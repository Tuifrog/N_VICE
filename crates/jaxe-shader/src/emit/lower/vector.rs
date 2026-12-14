impl<'a> Lower<'a> {
    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if matches!(inst.machine.operation(),Operation::VNop|Operation::VPipeflush|Operation::VClrexcp) {
            // SSA has no guest VALU destination cache; all register definitions
            // are visible to their dependent instructions by construction.
            // Exception status is not observable in ordinary shaders: trap
            // handlers and non-MODE hardware register reads are unsupported.
            // V_CLREXCP is an explicit restricted policy, not trap emulation.
            return Ok(());
        }
        // Reserved SDWA selections must not silently become full dword
        // reads/writes (or PAD) in the operand and destination helpers.
        if v.sdwa.is_some_and(|sd|!sd.valid_selectors(v.src.len())) {
            return Err("reserved SDWA selector or destination policy");
        }
        if self.x.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(comparison) = inst.machine.operation().comparison().filter(|cmp| matches!(cmp.source, CompareSource::Vector | CompareSource::VectorExec)) {
            // A compare a select among values made of scalars reads ([`super::made`]): from
            // what the scalars make of its operands, so that every thread has its answer
            // (the same answer as from the registers in every lane that runs it).
            let free = self.scalars.compares.contains(&(b, i))
                && super::made::operands(self.x.p, inst)
                    .into_iter()
                    .filter(|r| matches!(r, Reg::V(_)))
                    .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x)));
            self.free_on = free;
            let r = if v.dpp.is_some() {
                Err("a compare with DPP")
            } else {
                self.compare(inst, comparison)
            };
            self.free_on = false;
            if free
                && r.is_ok()
                && let Some(Operand::Scalar { code, .. }) = v.dst
                && let Some(lo) = inst.write(Reg::S(code))
            {
                self.free_bits.insert(lo);
            }
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        let mut guard = self.guard(b, i)?;
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        // A value made of scalars alone ([`super::made`]): computed from what the scalars
        // made of its operands, so that every thread has it, not only the lanes of EXEC.
        self.free_on = match inst.writes.as_slice() {
            &[(Reg::V(_), w)] if self.scalars.needed.contains(&w) => super::made::operands(self.x.p, inst)
                .into_iter()
                .filter(|r| matches!(r, Reg::V(_)))
                .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x))),
            _ => false,
        };
        let r = self.valu_op(inst, guard);
        self.free_on = false;
        self.src0 = None;
        r
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all).
    fn dpp(&mut self, inst: &Inst, dpp: Dpp) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        // A pixel program's quad permutation goes through quad operations ([`Self::quad_read`]).
        let pixel_quad: Option<[u32; 4]> = match dpp {
            Dpp::Row { ctrl: ctrl @ 0..=0xFF, .. } if self.s.pixel => {
                Some(std::array::from_fn(|p| u32::from(ctrl) >> (2 * p) & 3))
            }
            _ => None,
        };
        if let (Some(pick), Dpp::Row { row_mask: 0xF, bank_mask: 0xF, .. }) = (pixel_quad, dpp) {
            return Ok((self.quad_read(x, pick), None));
        }
        let c = self.cur;
        let lane = self.lane_index();
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (pattern,masks,zero)=match dpp {
            Dpp::Lanes {sel,..}=>(DppPattern::Packed8(sel),None,false),
            Dpp::Row {ctrl,row_mask,bank_mask,bound_ctrl,..}=>{
                let pattern=DppPattern::row(ctrl).ok_or("a DPP lane pattern")?;
                let masks=(row_mask!=0xf||bank_mask!=0xf).then_some((row_mask,bank_mask));
                (pattern,masks,bound_ctrl)
            }
        };
        let (src,inside)=pattern.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},lane);
        let mut r = if let Some(pick) = pixel_quad {
            self.quad_read(x, pick)
        } else if mesh_quad {
            self.quad_pick(x, src)
        } else {
            self.read_lane(x, src)
        };
        let mut enable = None;
        if let Some(inside) = inside {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, inside, r, z);
            } else {
                enable = Some(inside);
            }
        }
        if let Some((rows, banks)) = masks {
            let on=dpp_write_mask(&mut Scalar32Dxil {module:&mut self.s.m,block:c},lane,rows,banks);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let opcode = inst.machine.operation();
        let name = opcode.mnemonic().unwrap_or("");
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, opcode, guard) {
            return r;
        }
        if matches!(opcode, Operation::VPkAddF16 | Operation::VPkAddI16 | Operation::VPkAddU16 | Operation::VPkAshrrevI16 | Operation::VPkFmaF16 | Operation::VPkFmacF16 | Operation::VPkLshlrevB16 | Operation::VPkLshrrevB16 | Operation::VPkMadI16 | Operation::VPkMadU16 | Operation::VPkMaxF16 | Operation::VPkMaxI16 | Operation::VPkMaxU16 | Operation::VPkMinF16 | Operation::VPkMinI16 | Operation::VPkMinU16 | Operation::VPkMulF16 | Operation::VPkMulLoU16 | Operation::VPkSubI16 | Operation::VPkSubU16) {
            return self.packed16(inst, opcode, guard);
        }
        if let Some((op, inputs, accumulator)) = Float32Op::decode(opcode) {
            let a = f(self, 0)?;
            let b = if inputs >= 2 { Some(f(self, 1)?) } else { None };
            let third = if accumulator {
                let Some(Operand::Vector { reg, .. }) = v.dst else { return Err("an accumulator"); };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                Some(match self.floats.get(&acc) {
                    Some(&x) => x,
                    None => { let x = self.i32_of(acc)?; self.as_float(x) }
                })
            } else if inputs == 3 { Some(f(self, 2)?) } else { None };
            if matches!(op,Float32Op::Add|Float32Op::Sub|Float32Op::SubRev|Float32Op::Mul) {
                let round=self.float_mode.field(0,2).ok_or("unknown f32 arithmetic round mode")?;
                let denorm=self.float_mode.field(4,2).ok_or("unknown f32 arithmetic denormal mode")?;
                if round!=0||denorm!=0 {
                    return self.mode_f32_arithmetic(inst,op,a,b.expect("binary float"),round,denorm,guard);
                }
            }
            let result = op.emit(&mut Float32Dxil { lower: self, inst }, a, b, third);
            return float(self, result);
        }
        if let Some(conversion)=IntFloatConversion::decode(opcode) {
            return conversion.emit(self,inst,guard);
        }
        if PackedDot::decode(opcode).is_some() {
            let result=self.integer(inst,name)?;
            // Integer CLAMP was already applied by the dot recipe.
            let Some(Operand::Vector{reg,..})=v.dst else{return Err("a dot destination");};
            self.write(inst,Reg::V(reg),result,guard);
            return Ok(());
        }
        match opcode {
            Operation::VSatPkU8I16=>{
                if v.clamp||v.omod!=0||v.abs!=0||v.neg!=0||v.opsel!=0 {
                    return Err("modifiers on packed byte saturation");
                }
                let x=s(self,0)?;
                let result=sat_pk_u8_i16(&mut Scalar32Dxil{module:&mut self.s.m,block:c},x);
                int(self,result)
            }
            Operation::VMullitF32=>{
                // Hardware measurements characterize the default f32 mode;
                // other modes require separate equivalence tests.
                if self.float_mode.field(0,2)!=Some(0)||self.float_mode.field(4,2)!=Some(0)
                    ||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {
                    return Err("unvalidated lighting multiply mode");
                }
                let a=f(self,0)?;let b=f(self,1)?;let limit=f(self,2)?;
                let (a,b,limit)=(self.as_int(a),self.as_int(b),self.as_int(limit));
                let (a,b,limit)={let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                    (flush_f32_word(&mut e,a),flush_f32_word(&mut e,b),flush_f32_word(&mut e,limit))};
                let af=self.as_float(a);let bf=self.as_float(b);
                let product=self.s.m.bin(c,Bin::Mul,af,bf);
                let product=self.as_int(product);
                let result=lighting_product_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,limit,product);
                let result=self.as_float(result);
                float(self,result)
            }
            Operation::VQsadPkU16U8|Operation::VMqsadPkU16U8|Operation::VMqsadU32U8=>{
                if v.clamp||v.omod!=0||v.abs!=0||v.neg!=0||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {
                    return Err("modifiers on quad SAD");
                }
                let source=self.src64(inst,0)?;
                let (lo,hi)=self.split64(source);
                let reference=s(self,1)?;
                let packed=opcode!=Operation::VMqsadU32U8;
                let masked=opcode!=Operation::VQsadPkU16U8;
                let Some(Operand::Vector{reg,..})=v.dst else{return Err("quad SAD destination");};
                let count=if packed{2u8}else{4};
                for i in 0..count {
                    let dst=reg.checked_add(i).ok_or("quad SAD result range")?;
                    if inst.write(Reg::V(dst)).is_none(){return Err("quad SAD destination missing from SSA");}
                }
                let mut result=[None;4];
                if packed {
                    let accum=self.src64(inst,2)?;
                    let (a,b)=self.split64(accum);
                    let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                    for i in 0..4 {
                        let acc=packed_component(&mut e,if i<2{a}else{b},i%2,16,false);
                        result[i as usize]=Some(quad_sad_word(&mut e,lo,hi,reference,acc,i,masked));
                    }
                    for i in 0..2usize {
                        let word=pack_scalar16(&mut e,false,false,result[2*i].unwrap(),result[2*i+1].unwrap());
                        result[i]=Some(word);
                    }
                }else{
                    let source=*v.src.get(2).ok_or("quad SAD accumulator")?;
                    for i in 0..4u8 {
                        let r=match source {
                            Operand::Vector{reg,..}=>Reg::V(reg.checked_add(i).ok_or("quad SAD VGPR range")?),
                            Operand::Scalar{code,..} if code!=NULL=>Reg::S(code.checked_add(i).ok_or("quad SAD SGPR range")?),
                            _=>return Err("quad SAD accumulator is not a register range"),
                        };
                        let acc=self.i32_of(inst.read(r).ok_or("an unread quad SAD accumulator")?)?;
                        result[i as usize]=Some(quad_sad_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},
                            lo,hi,reference,acc,u32::from(i),masked));
                    }
                }
                // Read every accumulator before writing the first output;
                // the guest may use the same register range for both.
                for i in 0..count {
                    self.write(inst,Reg::V(reg+i),result[usize::from(i)].unwrap(),guard);
                }
                Ok(())
            }
            Operation::VDot2F32F16|Operation::VDot2cF32F16=>{
                let implicit=opcode==Operation::VDot2cF32F16;
                if v.abs!=0||v.neg!=0||v.neg_hi!=0||v.opsel!=0
                    ||v.opsel_hi!=if implicit{0}else{7}
                    ||v.sdwa.is_some()||v.dpp.is_some()||v.omod!=0 {
                    return Err("modifiers on a packed floating dot product");
                }
                let mut halves=[[None;2];2];
                for k in 0..2 {
                    let op=v.src.get(k).ok_or("a floating dot source")?;
                    let bits=self.f16_operand(inst,op)?;
                    for h in 0..2 {
                        let x=packed_component(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits,h as u32,16,false);
                        halves[k][h]=Some(self.s.op(c,"legacyF16ToF32",Attr::ReadNone,self.s.t.f32,131,&[x]));
                    }
                }
                let acc=if implicit {
                    let Some(Operand::Vector{reg,..})=v.dst else{return Err("a floating dot accumulator");};
                    let old=self.i32_of(inst.read(Reg::V(reg)).ok_or("an unread floating dot accumulator")?)?;
                    self.as_float(old)
                }else{f(self,2)?};
                // Half products fit exactly in f32. This fixes the
                // accumulation order; hardware-specific fused rounding
                // still needs a differential test.
                let inner=self.fmad(halves[0][0].unwrap(),halves[1][0].unwrap(),acc);
                let result=self.fmad(halves[0][1].unwrap(),halves[1][1].unwrap(),inner);
                float(self,result)
            }
            Operation::VMadU64U32 | Operation::VMadI64I32 => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                self.s.flags |= flags::INT64;
                let signed=opcode==Operation::VMadI64I32;
                if signed && (v.clamp||v.omod!=0||v.neg!=0||v.abs!=0) {
                    return Err("modifiers on signed wide multiply-add");
                }
                let extend=if signed{Cast::SExt}else{Cast::ZExt};
                let a = self.s.m.cast(c, extend, a, i64t);
                let b = self.s.m.cast(c, extend, b, i64t);
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                let r = self.s.m.bin(c, Bin::Add, product, x);
                let carry = self.s.m.cmp(c, pred::IULT, r, x);
                // Bit 64 of the exact signed 65-bit sum, not overflow.
                let carry=if signed {
                    let zero=self.s.m.int_const(i64t,0);
                    let p=self.s.m.cmp(c,pred::SLT,product,zero);
                    let q=self.s.m.cmp(c,pred::SLT,x,zero);
                    let sign=self.s.m.bin(c,Bin::Xor,p,q);
                    self.s.m.bin(c,Bin::Xor,carry,sign)
                }else{carry};
                let (lo, hi) = self.split64(r);
                self.write_vgpr_pair(inst,lo,hi,guard)?;
                self.record_vector_carry(inst,v.carry,carry);
                Ok(())
            }
            Operation::VLshlrevB64 | Operation::VLshrrevB64 | Operation::VAshrrevI64 => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let op=WideShift::decode(opcode).expect("wide vector shift");
                let r=op.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},x,n);
                let (lo, hi) = self.split64(r);
                self.write_vgpr_pair(inst,lo,hi,guard)?;
                Ok(())
            }
            Operation::VCubeidF32 | Operation::VCubescF32 | Operation::VCubetcF32 | Operation::VCubemaF32 => {
                let (x,y,z)=(f(self,0)?,f(self,1)?,f(self,2)?);
                let op=CubeOp::decode(opcode).expect("cube recipe");
                let r=op.emit(&mut Float32Dxil {lower:self,inst},x,y,z);
                float(self,r)
            }
            Operation::VMovrelsB32 | Operation::VMovreldB32 | Operation::VMovrelsdB32
            | Operation::VMovrelsd2B32 | Operation::VSwaprelB32 => {
                self.vector_relative(inst,guard)
            }
            Operation::VSwapB32 => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                if v.sdwa.is_some()||v.dpp.is_some()||v.abs!=0||v.neg!=0||v.clamp||v.omod!=0||v.opsel!=0 {
                    return Err("modifiers on v_swap_b32");
                }
                if inst.write(Reg::V(dreg)).is_none()||inst.write(Reg::V(sreg)).is_none() {
                    return Err("v_swap_b32 destination missing from SSA");
                }
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            Operation::VFfbhU32 | Operation::VFfbhI32 => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op=if opcode==Operation::VFfbhU32 {BitIntrinsic::FirstHighUnsigned}else{BitIntrinsic::FirstHighSigned};
                let r=op.emit(self,a);
                int(self, r)
            }
            Operation::VMovB32 => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)
            }
            Operation::VDivScaleF32 => {
                // RDNA2 ISA: src0 = value to scale, src1 = denominator, src2 = numerator.
                let (a, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ai, ni, di) = (self.as_int(a), self.as_int(num), self.as_int(den));
                let (up,dn,flag,any_zero)=div_scale_flags(
                    &mut Scalar32Dxil {module:&mut self.s.m,block:c},ai,di,ni);
                let k_up = self.s.m.f32(0x5F80_0000);
                let k_dn = self.s.m.f32(0x1F80_0000);
                let a_up = self.s.m.bin(c, Bin::Mul, a, k_up);
                let a_dn = self.s.m.bin(c, Bin::Mul, a, k_dn);
                let r = self.s.m.select(c, dn, a_dn, a);
                let r = self.s.m.select(c, up, a_up, r);
                let qnan = self.s.m.f32(0x7FC0_0000);
                let r = self.s.m.select(c, any_zero, qnan, r);
                float(self, r)?;
                self.record_vector_carry(inst,v.carry,flag);
                Ok(())
            }
            Operation::VDivFmasF32 => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = inst
                    .read(Reg::S(crate::ir::VCC))
                    .and_then(|v| self.x.st.masks.get(&v).copied())
                    .ok_or("v_div_fmas_f32 without VCC")?;
                let vcc = self.boolean(m, c)?;
                let tmp = self.fmad(a, bb, cc);
                let ci = self.as_int(cc);
                let exp=float_exponent(&mut Scalar32Dxil {module:&mut self.s.m,block:c},ci);
                let k128=self.s.m.i32(128);
                let exp_ge = self.s.m.cmp(c, pred::IUGE, exp, k128);
                let (k_up, k_dn) = (self.s.m.f32(0x5F80_0000), self.s.m.f32(0x1F80_0000));
                let scale = self.s.m.select(c, exp_ge, k_up, k_dn);
                let scaled = self.s.m.bin(c, Bin::Mul, tmp, scale);
                let r = self.s.m.select(c, vcc, scaled, tmp);
                float(self, r)
            }
            Operation::VDivFixupF32 => {
                let (q, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (qi, di, ni) = (self.as_int(q), self.as_int(den), self.as_int(num));
                let r=div_fixup_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},qi,di,ni);
                let rf = self.as_float(r);
                float(self, rf)
            }
            Operation::VPermlane16B32 | Operation::VPermlanex16B32 => {
                // Each lane reads src0 of a lane of its own 32-lane half,
                // picked by nibble (lane & 15) of {src2, src1}: within its
                // own row of 16 (`v_permlane16`) or the other row of its
                // half (`v_permlanex16`). The pick stays inside a half, so a
                // console wave of 64 run as two host waves of 32 needs no
                // exchange.
                // shortcut: a source lane with EXEC clear is read as the host
                // gives it (the console keeps vdst unless op_sel's fetch
                // inactive bit is set).
                self.cross_lane(false)?;
                let x = s(self, 0)?;
                let (s1, s2) = (s(self, 1)?, s(self, 2)?);
                let i32t = self.s.t.i32;
                let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let from=permute_lane_index(&mut Scalar32Dxil {module:&mut self.s.m,block:c},lane,s1,s2,opcode==Operation::VPermlanex16B32);
                let r = self.read_lane(x, from);
                int(self, r)
            }
            Operation::VLdexpF32 => {
                if v.clamp||v.omod!=0||v.abs&!1!=0||v.neg&!1!=0||v.opsel!=0 {
                    return Err("unsupported modifiers on LDEXP");
                }
                // Read the raw bits so abs/neg preserves NaN payloads and signed zero.
                let op=v.src.first().ok_or("LDEXP input")?;
                let mut bits=if let Some(x)=self.src0 {x}else{self.operand(inst,op)?};
                if let Some((sel,sext))=Self::sdwa_src(inst,0) {bits=self.select_bits(bits,sel,sext);}
                if v.abs&1!=0 {let mask=self.s.m.i32(0x7fffffff);bits=self.s.m.bin(c,Bin::And,bits,mask);}
                if v.neg&1!=0 {let sign=self.s.m.i32(0x80000000);bits=self.s.m.bin(c,Bin::Xor,bits,sign);}
                let n=s(self,1)?;
                let r=self.ldexp_bits(bits,n,false)?;
                int(self,r)
            }
            Operation::VFrexpMantF32 | Operation::VFrexpExpI32F32 => {
                let a=f(self,0)?;
                let bits=self.as_int(a);
                let (mantissa,exp)=self.frexp_bits(bits,false);
                if opcode==Operation::VFrexpMantF32 {
                    let r=self.as_float(mantissa);
                    float(self,r)
                }else{int(self,exp)}
            }
            Operation::VCvtOffF32I4 => {
                let a=s(self,0)?;
                let sh=self.s.m.i32(28);
                let a=self.s.m.bin(c,Bin::Shl,a,sh);
                let a=self.s.m.bin(c,Bin::AShr,a,sh);
                let a=self.s.m.cast(c,Cast::SiToFp,a,self.s.t.f32);
                let factor=self.s.m.f32(0.0625f32.to_bits());
                let r=self.s.m.bin(c,Bin::Mul,a,factor);
                float(self,r)
            }
            Operation::VTrigPreopF64 => self.trig_preop_f64(inst,guard),
            Operation::VAddF64 | Operation::VMulF64 | Operation::VFmaF64 | Operation::VMinF64 | Operation::VMaxF64 | Operation::VLdexpF64
            | Operation::VRcpF64 | Operation::VRsqF64 | Operation::VSqrtF64 | Operation::VFractF64 => self.arithmetic_f64(inst,opcode,guard),
            Operation::VDivFixupF64 | Operation::VDivScaleF64 | Operation::VDivFmasF64 => self.division_f64(inst,opcode,guard),
            Operation::VTruncF64 | Operation::VCeilF64 | Operation::VFloorF64 | Operation::VRndneF64
            | Operation::VFrexpMantF64 | Operation::VFrexpExpI32F64 => self.unary_f64(inst,opcode,guard),
            Operation::VCvtF64F32 | Operation::VCvtF64I32 | Operation::VCvtF64U32
            | Operation::VCvtI32F64 | Operation::VCvtU32F64 => self.convert_f64(inst,opcode,guard),
            Operation::VCvtF32F64 => self.convert_f32_from_f64(inst,guard),
            Operation::VFmaMixF32 | Operation::VFmaMixloF16 | Operation::VFmaMixhiF16 => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs=[None;3];
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let abs=v.neg_hi>>i&1!=0;let neg=v.neg>>i&1!=0;
                    let x=if v.opsel_hi>>i&1!=0 {
                        let x=self.f16_operand(inst,op)?;
                        let h=if v.opsel>>i&1!=0 {let k16=self.s.m.i32(16);self.s.m.bin(c,Bin::LShr,x,k16)}else{x};
                        let mask=self.s.m.i32(0xffff);let h=self.s.m.bin(c,Bin::And,h,mask);
                        let h=float_sign_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},h,0x8000,abs,neg);
                        self.f16_as_f32(h)
                    }else{
                        let x=self.operand(inst,op)?;
                        let x=float_sign_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},x,0x80000000,abs,neg);
                        self.as_float(x)
                    };
                    xs[i]=Some(x);
                }
                let mut r=Float32Op::Fma.emit(&mut Float32Dxil {lower:self,inst},
                    xs[0].expect("mixed first operand"),xs[1],xs[2]);
                if opcode == Operation::VFmaMixF32 {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                // An old value with none of its own (a first interpolation half the second
                // half recomputes) keeps zero, as in `write_half`.
                let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    _ => self.s.m.i32(0),
                };
                let h = self.f16_narrow(r);
                let x=merge_half_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},old,h,opcode==Operation::VFmaMixhiF16);
                self.write(inst, Reg::V(reg), x, guard);
                Ok(())
            }
            Operation::VAddNcI32 | Operation::VSubNcI32 => {
                if v.abs!=0||v.neg!=0||v.omod!=0||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {
                    return Err("modifiers on signed integer arithmetic");
                }
                let (a,b)=(s(self,0)?,s(self,1)?);
                let r=signed_add_sub_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,
                    opcode==Operation::VSubNcI32,v.clamp);
                let Some(Operand::Vector{reg,..})=v.dst else{return Err("signed vector destination");};
                self.write(inst,Reg::V(reg),r,guard);
                Ok(())
            }
            Operation::VMadU32U16 | Operation::VMadI32I16 => {
                if v.abs!=0||v.neg!=0||v.omod!=0||v.clamp||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {
                    return Err("modifiers on mixed integer MAD");
                }
                let (a,b,d)=(s(self,0)?,s(self,1)?,s(self,2)?);
                let k=self.s.m.i32(16);
                let a=self.s.m.bin(c,Bin::Shl,a,k);
                let b=self.s.m.bin(c,Bin::Shl,b,k);
                let shift=if opcode==Operation::VMadI32I16{Bin::AShr}else{Bin::LShr};
                let a=self.s.m.bin(c,shift,a,k);
                let b=self.s.m.bin(c,shift,b,k);
                let p=self.s.m.bin(c,Bin::Mul,a,b);
                let r=self.s.m.bin(c,Bin::Add,p,d);
                int(self,r)
            }
            Operation::VCvtPknormI16F16 | Operation::VCvtPknormU16F16 => {
                if v.clamp||v.omod!=0||v.sdwa.is_some()||v.dpp.is_some()||v.opsel&!3!=0 {
                    return Err("output modifiers on packed normalization");
                }
                let signed=opcode==Operation::VCvtPknormI16F16;
                let a=self.cvt_norm16_source(inst,0,signed)?;
                let b=self.cvt_norm16_source(inst,1,signed)?;
                let r=pack_scalar16(&mut Scalar32Dxil{module:&mut self.s.m,block:c},false,false,a,b);
                int(self,r)
            }
            Operation::VCvtPkU16U32 | Operation::VCvtPkI16I32 => {
                if v.abs!=0||v.neg!=0||v.omod!=0||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some()||v.clamp {
                    return Err("modifiers on packed integer conversion");
                }
                let (a,b)=(s(self,0)?,s(self,1)?);
                let r=pack_sat16(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,opcode==Operation::VCvtPkI16I32);
                int(self,r)
            }
            Operation::VCvtPknormI16F32 | Operation::VCvtPknormU16F32 => {
                if v.clamp||v.omod!=0||v.opsel!=0||v.sdwa.is_some()||v.dpp.is_some() {
                    return Err("output modifiers on packed float normalization");
                }
                let signed=opcode==Operation::VCvtPknormI16F32;
                let (a,b)=(f(self,0)?,f(self,1)?);
                let a=self.as_int(a);
                let b=self.as_int(b);
                let a=self.norm_f32_word(a,signed);
                let b=self.norm_f32_word(b,signed);
                let r=pack_scalar16(&mut Scalar32Dxil{module:&mut self.s.m,block:c},false,false,a,b);
                int(self,r)
            }
            Operation::VCvtPkrtzF16F32 => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                // (toward zero whatever MODE says)
                let lo = self.f16_bits(a, true);
                let lo = self.f16_output_mode(lo);
                let hi = self.f16_bits(bb, true);
                let hi = self.f16_output_mode(hi);
                let r=pack_scalar16(&mut Scalar32Dxil {module:&mut self.s.m,block:c},false,false,lo,hi);
                int(self, r)
            }
            Operation::VCvtF16F32 if v.opsel == 0 => {
                // Rounded as MODE says (nearest even by default) into the low half
                // ([`Self::f16_narrow`]).
                let a = f(self, 0)?;
                let r = self.f16_narrow(a);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 16-bit result outside a VGPR");
                };
                let r = self.low_half(inst, reg, r);
                int(self, r)
            }
            Operation::VPackB32F16 => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit) into the low and high half.
                let mut halves=[None;2];
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves[k]=Some(x);
                }
                let r=pack_scalar16(&mut Scalar32Dxil {module:&mut self.s.m,block:c},
                    false,false,halves[0].expect("low half"),halves[1].expect("high half"));
                int(self, r)
            }
            Operation::VCvtF32F16 if v.opsel == 0 => {
                let a = s(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[a]);
                float(self, r)
            }
            Operation::VCndmaskB32 => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                const UNTRACKED: Why = "a select on an untracked mask";
                // a select among values made of scalars: on the compare's answer, which every
                // thread has, not on the lane's bit of the mask (clear outside EXEC)
                let answer = match mask {
                    Some(m) if self.free_on && self.free_bits.contains(&m) => self.lane_bits.get(&m).copied(),
                    _ => None,
                };
                if answer.is_none() {
                    self.free_on = false;
                }
                let cond = match mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                    _ if answer.is_some() => answer.expect("checked"),
                    Some(m) => self.boolean(m, c)?,
                    // A mask the code holds as a number (a constant bit
                    // pattern: every other lane, every other pair...):
                    // this lane's bit of it. Exact where host lanes are
                    // the console's.
                    None if self.mask_data == MaskData::Console => {
                        // Each host wave taken as a wave of its own has no
                        // console lane numbers to pick the bits by.
                        if self.local {
                            return Err("a constant lane mask in a half-wave");
                        }
                        let m = mask.ok_or(UNTRACKED)?;
                        let lo = self.i32_of(m).map_err(|_| UNTRACKED)?;
                        // wave64: the register after it holds lanes 32-63.
                        let high = match v.src.get(2) {
                            Some(&Operand::Scalar { code, .. }) if self.x.native.wave64 => {
                                Some(inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?)
                            }
                            _ => None,
                        };
                        let hi = match high {
                            Some(h) => Some(self.i32_of(h).map_err(|_| UNTRACKED)?),
                            None => None,
                        };
                        self.cross_lane(false)?;
                        self.lane_bit(c, lo, hi)
                    }
                    None => return Err(UNTRACKED),
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f(self, 0)?, f(self, 1)?);
                    let r = self.s.m.select(c, cond, bb, a);
                    return float(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            Operation::VAddCoU32 | Operation::VSubCoU32 | Operation::VSubrevCoU32 | Operation::VAddCoCiU32
            | Operation::VSubCoCiU32 | Operation::VSubrevCoCiU32 => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                let recipe=VectorCarry::decode(opcode).expect("vector carry recipe");
                if recipe.reverse {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if recipe.incoming {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r,carry)=self.add_sub_carry(c,recipe.add,a,bb,cin);
                int(self, r)?;
                self.record_vector_carry(inst,v.carry,carry);
                Ok(())
            }
            Operation::VReadlaneB32 => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                }
                if let Some(slot) = self.exchange.as_ref().map(|e| e.0) {
                    if self.local && self.local_any {
                        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
                        let k31 = self.s.m.i32(31);
                        let here = self.s.m.bin(self.cur, Bin::And, lane, k31);
                        let r = self.read_lane(a, here);
                        return int(self, r);
                    }
                    if self.local {
                        return Err("a lane read in a half-wave");
                    }
                    if self.exchange.as_ref().is_some_and(|e| e.1) {
                        // a group of 32 or fewer: the lane is in this host wave
                        let r = self.read_lane(a, lane);
                        return int(self, r);
                    }
                    // the lane that holds it may be in the other host wave: it gives it through LDS
                    if !self.all_lanes(self.cur_ir) {
                        need(self.cur_ir);
                        return Err("a lane read where not every lane runs");
                    }
                    if self.batch_slots.is_some() {
                        let r = self.lane_reads(inst, a, lane);
                        return int(self, r);
                    }
                    let cl = self.console_lane();
                    let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
                    let k = self.exchange_pair(slot);
                    let at = self.begin_guarded(Some(is));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, k);
                    self.s.m.store(self.cur, ptr, a);
                    self.end_guarded(at, &[]);
                    let c2 = self.cur;
                    self.group_sync(c2);
                    let ptr = self.s.m.element(c2, lds, k);
                    let r = self.s.m.load(c2, ptr);
                    self.group_sync(c2);
                    return int(self, r);
                }
                let r = self.read_lane(a, lane);
                int(self, r)
            }
            Operation::VWritelaneB32 => {
                // The lane given takes the scalar; the others keep their value.
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                if self.local && !self.local_any {
                    return Err("a lane write in a half-wave");
                }
                let me = self.console_lane();
                let r=indexed_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},me,lane,a,old);
                int(self, r)
            }
            Operation::VReadfirstlaneB32
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            Operation::VReadfirstlaneB32
                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x))) =>
            {
                // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
                // the host wave holds the same, so the first lane's is the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            Operation::VReadfirstlaneB32
                if self.made_of.reads.contains(&self.cur_site)
                    && matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                        if inst.read(Reg::V(reg)).is_some_and(|x| self.made.contains_key(&x))) =>
            {
                // A value made of scalars, which the lanes in EXEC hold: the number it was made
                // as, which every lane of the console wave computed for itself.
                let Some(&Operand::Vector { reg, .. }) = v.src.first() else { unreachable!() };
                let m = inst.read(Reg::V(reg)).and_then(|x| self.made.get(&x).copied()).expect("checked");
                int(self, m)
            }
            Operation::VReadfirstlaneB32
                if self.scalars.reads.contains(&(self.cur_ir, self.cur_inst))
                    && matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                        if inst.read(Reg::V(reg)).is_some_and(|x| self.free.contains_key(&x))) =>
            {
                // A value made of scalars alone, which every lane of EXEC holds: what this
                // thread's scalars make of it, with no wave operation ([`super::made`]).
                let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
                    unreachable!()
                };
                let made = inst.read(Reg::V(reg)).and_then(|x| self.free.get(&x).copied()).expect("checked");
                int(self, made)
            }
            Operation::VReadfirstlaneB32 => {
                let a = s(self, 0)?;
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let alike = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(|x| match &self.alike {
                        Some(al) => al.holds(x, self.cur_ir),
                        None => self.uniform.contains(&x),
                    }),
                    _ => true,
                };
                if alike && self.alike.is_some() {
                    // Every lane of the console wave holds the same there (`alike`), inside
                    // EXEC or not: the first lane's value is this lane's own. No other lane
                    // is asked, so it does not matter which lanes the host runs together.
                    return int(self, a);
                }
                let (mine, any) = self.first_lane(a, guard);
                let halves = self.exchange.as_ref().is_some_and(|e| !e.1) && !self.local;
                let r = if halves && !alike {
                    if !self.all_lanes(self.cur_ir) {
                        // shortcut: this takes the host wave's own first lane, exact when
                        // the value is the same in every lane of the console wave (the
                        // ray-tracing builder's scans read a sum of scalars this way, inside
                        // a loop whose exit is per console wave).
                        return int(self, mine);
                    }
                    let c = self.cur;
                    if guard.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0 {
                        // Every lane is in EXEC: the console's first lane is
                        // lane 0, which the lower half of every console wave
                        // has. No half needs to ask the other whether it has
                        // a lane (an exchange of the constant 1: two group
                        // barriers), and the lower half's value is the answer.
                        let (lo, _) = self.exchange_halves(c, mine);
                        lo
                    } else {
                        let i32t = self.s.t.i32;
                        let has = self.s.m.cast(c, Cast::ZExt, any, i32t);
                        let (lo_has, hi_has) = self.exchange_halves(c, has);
                        let (lo, hi) = self.exchange_halves(c, mine);
                        first_active_half(&mut Scalar32Dxil {module:&mut self.s.m,block:c},lo,hi,lo_has,hi_has)
                    }
                } else {
                    mine
                };
                let r = self.helper_reads_own(a, r);
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// Publish a produced lane predicate without replacing already emitted
    /// VGPR values or pretending that a lane mask is ordinary scalar data.
    fn record_vector_carry(&mut self,inst:&Inst,dst:Option<Operand>,flag:V) {
        if let Some(Operand::Scalar {code,..})=dst
            && let Some(w)=inst.write(Reg::S(code)) {
            self.lane_bits.insert(w,flag);
        }
        for &(_,w) in &inst.writes {
            self.vals.entry(w).or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    /// Relative moves select source values before writing either range.
    /// Iterate the exact SSA write union, including overlapping ranges.
    fn vector_relative(&mut self,inst:&Inst,guard:Option<V>)->Result<(),Why> {
        let Fields::Valu(v)=&inst.fields else{return Err("relative VALU fields");};
        let op=inst.machine.operation().vector_relative_move().ok_or("relative VALU opcode")?;
        if v.abs!=0||v.neg!=0||v.omod!=0||v.clamp||v.sdwa.is_some()||v.dpp.is_some()||v.opsel!=0 {
            return Err("modifiers on a relative vector move");
        }
        let (Some(&Operand::Vector{reg:src,..}),Some(Operand::Vector{reg:dst,..}))=(v.src.first(),v.dst)
            else{return Err("a relative vector register");};
        let m0=self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?)?;
        let c=self.cur;
        let (si,di)=relative_indices(&mut Scalar32Dxil {module:&mut self.s.m,block:c},m0,op.source,op.destination,op.split);
        let read_indexed=|l:&mut Self,base:u8,index:V|->Result<V,Why>{
            let fallback=inst.read(Reg::V(0)).ok_or("an unread out-of-range VGPR source")?;
            let mut value=l.i32_of(fallback)?;
            for &(reg,old) in &inst.reads {
                let Reg::V(reg)=reg else{continue;};
                let Some(offset)=reg.checked_sub(base) else{continue;};
                let x=l.i32_of(old)?;
                let k=l.s.m.i32(u32::from(offset));
                value=indexed_word(&mut Scalar32Dxil {module:&mut l.s.m,block:c},index,k,x,value);
            }
            Ok(value)
        };
        let source=if op.source {read_indexed(self,src,si)?}else{self.src(inst,0)?};
        let other=if op.swap {Some(read_indexed(self,dst,di)?)}else{None};
        if !op.destination {return self.write_i(inst,source,guard);}
        let mut pending=Vec::new();
        for &(reg,_) in &inst.writes {
            let Reg::V(r)=reg else{continue;};
            let old=self.i32_of(inst.read(reg).ok_or("an unread relative destination")?)?;
            let ds=r.checked_sub(dst).map(|k|self.s.m.i32(u32::from(k)));
            let ss=if op.swap {r.checked_sub(src).map(|k|self.s.m.i32(u32::from(k)))}else{None};
            let x=relative_write_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},old,si,di,ss,ds,source,other);
            pending.push((reg,x));
        }
        // No SSA destination is published if a later old destination is
        // missing. All candidate values come from the pre-instruction state.
        for (reg,x) in pending {self.write_placed(inst,reg,x,guard);}
        Ok(())
    }

}
