impl<'a> Lower<'a> {
    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let opcode = inst.machine.operation();
        if opcode.scalar_relative_move().is_some() {
            return self.scalar_relative(inst);
        }
        let name = opcode.mnemonic().unwrap_or("");
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo) {
            return Err(LANE_MASK);
        }
        if matches!(opcode, Operation::SSetregImm32B32 | Operation::SSetregB32 | Operation::SSwappcB64 | Operation::SVersion
        ) || matches!(opcode, Operation::SWaitcnt | Operation::SWaitcntDepctr | Operation::SWaitcntExpcnt | Operation::SWaitcntLgkmcnt | Operation::SWaitcntVmcnt | Operation::SWaitcntVscnt)
        {
            // shortcut: of the float MODE register only the round mode of 16-bit results
            // is followed ([`round16`]); s_swappc_b64 is the vertex fetch call, whose
            // results arrive as inputs.
            return Err("a register the emitter does not model");
        }
        if matches!(opcode,Operation::SQuadmaskB32|Operation::SQuadmaskB64|Operation::SWqmB32|Operation::SWqmB64)
            && self.mask_data==MaskData::Host
            && src.first().is_some_and(|op|match op {
                Operand::Scalar {code,..}=>inst.read(Reg::S(*code)).is_some_and(|value|
                    self.x.st.masks.contains_key(&value)||self.x.st.highs.contains_key(&value)),
                _=>false,
            })
        {
            return Err("a guest quad mask in host lane layout");
        }
        if opcode==Operation::SGetregB32 {
            // The statically tracked round-mode field is known. Do
            // not synthesize the other hardware-register bits.
            let h=imm.ok_or("a hardware register field")?;
            let (id,off,size)=(h&0x3f,h>>6&31,(h>>11&31)+1);
            if id!=1||off<2||off+size>4 {return Err("an unmodelled hardware register field");}
            let mode=self.mode16.ok_or("an unknown guest rounding mode")?;
            let value=(u32::from(mode)>>(off-2))&((1u32<<size)-1);
            let value=self.s.m.i32(value);
            self.set(lo,Val::I32(value));
            return Ok(());
        }
        if opcode == Operation::SGetpcB64 {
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
            if k == 0 && matches!(opcode, Operation::SAddkI32 | Operation::SMulkI32) {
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
                // Special flag operands are one-bit unsigned values.
                // Their low word is resolved by operand(); the high word
                // of a 64-bit consumer is always zero.
                Some(Operand::Const(251..=253))=>Ok(l.s.m.i32(0)),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some((wide, set)) = opcode.bit_test() {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let bit=src32(self,1)?;
            let word = if wide {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let r=word_bit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},word,bit,set);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(Comparison { source: CompareSource::Scalar, ty: CompareType::U64, relation }) = opcode.comparison() {
            // eq and lg only: both dwords.
            let (a0,b0)=(half(self,0,0)?,half(self,1,0)?);
            let (a1,b1)=(half(self,0,1)?,half(self,1,1)?);
            let r=wide_equal(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a0,a1,b0,b1,relation==Relation::Lg);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(Comparison { source: source @ (CompareSource::Scalar | CompareSource::ScalarImmediate), ty, relation }) = opcode.comparison() {
            let (a, b) = if source == CompareSource::ScalarImmediate {
                let b = if ty == CompareType::I32 {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if matches!(ty, CompareType::I64 | CompareType::U64) {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let signed = ty == CompareType::I32;
            let p=integer_predicate(relation,signed).ok_or("a scalar compare")?;
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let (dst_words,src0_words,src1_words)=crate::gfx10::salu_dwords(opcode);
        let wide=dst_words==2||src0_words==2||src1_words==2;
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match opcode {
                Operation::SQuadmaskB64 | Operation::SWqmB64 => {
                    let (a,b)=(half(self,0,0)?,half(self,0,1)?);
                    let (a,b)={
                        let mut e=Scalar32Dxil {module:&mut self.s.m,block:c};
                        if opcode==Operation::SQuadmaskB64 {
                            let a=quad_mask_pair(&mut e,a,b);
                            (a,e.word(0))
                        }else{
                            (whole_quad_word(&mut e,a),whole_quad_word(&mut e,b))
                        }
                    };
                    self.set(lo,Val::I32(a));
                    self.set(hi,Val::I32(b));
                    let flag=nonzero(self,a,b);
                    self.set(scc,Val::Bit(flag));
                    Ok(())
                }
                Operation::SBcnt0I32B64 | Operation::SBcnt1I32B64 => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let na=BitIntrinsic::Count.emit(self,a);
                    let nb=BitIntrinsic::Count.emit(self,b);
                    let ones = self.s.m.bin(c, Bin::Add, na, nb);
                    let r = if opcode == Operation::SBcnt0I32B64 {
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
                Operation::SFf0I32B64 | Operation::SFf1I32B64
                | Operation::SFlbitI32B64 | Operation::SFlbitI32I64 => {
                    let (mut a,mut b)=(half(self,0,0)?,half(self,0,1)?);
                    if opcode==Operation::SFf0I32B64 {
                        let ones=self.s.m.i32(u32::MAX);
                        a=self.s.m.bin(c,Bin::Xor,a,ones);
                        b=self.s.m.bin(c,Bin::Xor,b,ones);
                    }
                    let from_high=matches!(opcode,Operation::SFlbitI32B64|Operation::SFlbitI32I64);
                    let (a,b)=normalize_scan64(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,opcode==Operation::SFlbitI32I64);
                    let (near,far,scan)=if from_high {(b,a,BitIntrinsic::FirstHighUnsigned)}
                        else {(a,b,BitIntrinsic::FirstLow)};
                    let ns=scan.emit(self,near);
                    let fs=scan.emit(self,far);
                    let r=combine_scan64(&mut Scalar32Dxil {module:&mut self.s.m,block:c},near,far,ns,fs);
                    self.set(lo,Val::I32(r));
                    Ok(())
                }
                Operation::SBitreplicateB64B32 => {
                    let a=src32(self,0)?;
                    let k16=self.s.m.i32(16);
                    let b=self.s.m.bin(c,Bin::LShr,a,k16);
                    let a=replicate_half_bits(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a);
                    let b=replicate_half_bits(&mut Scalar32Dxil {module:&mut self.s.m,block:c},b);
                    self.set(lo,Val::I32(a));
                    self.set(hi,Val::I32(b));
                    Ok(())
                }
                Operation::SBitset0B64 | Operation::SBitset1B64 => {
                    let code=dst_code.ok_or("a missing bitset destination")?;
                    let a=self.i32_of(inst.read(Reg::S(code)).ok_or("an unread bitset destination")?)?;
                    let b=self.i32_of(inst.read(Reg::S(code+1)).ok_or("an unread bitset destination")?)?;
                    let index=src32(self,0)?;
                    let (a,b)=update_pair_bit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,index,opcode==Operation::SBitset1B64);
                    self.set(lo,Val::I32(a));
                    self.set(hi,Val::I32(b));
                    Ok(())
                }
                Operation::SBfmB64 => {
                    let (w,o)=(src32(self,0)?,src32(self,1)?);
                    let r=self.scalar_mask64(w,o);
                    let (a,b)=self.split64(r);
                    self.set(lo,Val::I32(a));
                    self.set(hi,Val::I32(b));
                    Ok(())
                }
                Operation::SBfeU64 | Operation::SBfeI64 => {
                    let (a,b)=(half(self,0,0)?,half(self,0,1)?);
                    let control=src32(self,1)?;
                    let x=self.join64(a,b);
                    let r=self.scalar_extract64(x,control,opcode==Operation::SBfeI64);
                    let (a,b)=self.split64(r);
                    self.set(lo,Val::I32(a));
                    self.set(hi,Val::I32(b));
                    let flag=nonzero(self,a,b);
                    self.set(scc,Val::Bit(flag));
                    Ok(())
                }
                Operation::SAndB64 | Operation::SOrB64 | Operation::SXorB64
                | Operation::SAndn2B64 | Operation::SOrn2B64 | Operation::SNandB64
                | Operation::SNorB64 | Operation::SXnorB64 | Operation::SNotB64 => {
                    // The same bit-level recipe is authoritative for 32-bit,
                    // 64-bit (each word), and VALU integer logical operations.
                    let op = Scalar32Op::decode(opcode).expect("wide logical recipe");
                    let mut result = [self.s.m.i32(0); 2];
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let b = if op.unary() { None } else { Some(half(self, 1, h)?) };
                        result[usize::from(h)] = op.emit(
                            &mut Scalar32Dxil { module: &mut self.s.m, block: c }, a, b, false
                        ).0;
                    }
                    self.set(lo, Val::I32(result[0]));
                    self.set(hi, Val::I32(result[1]));
                    let condition = nonzero(self, result[0], result[1]);
                    self.set(scc, Val::Bit(condition));
                    Ok(())
                }
                Operation::SLshlB64 | Operation::SLshrB64 | Operation::SAshrI64 => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    self.s.flags |= flags::INT64;
                    let x=self.join64(a,b);
                    let op=WideShift::decode(opcode).expect("wide scalar shift");
                    let r=op.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},x,n);
                    let (rl,rh)=self.split64(r);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                Operation::SMovB64 => {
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
                Operation::SCmovB64 => {
                    let cond = self.scc_in(inst)?;
                    let code = dst_code.ok_or("a missing conditional move destination")?;
                    for (h, target) in [(0u8, lo), (1, hi)] {
                        let source = half(self, 0, h)?;
                        let old = self.i32_of(inst.read(Reg::S(code + h)).ok_or("an unread conditional destination")?)?;
                        let r = self.s.m.select(c, cond, source, old);
                        self.set(target, Val::I32(r));
                    }
                    Ok(())
                }
                Operation::SBrevB64 => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let low=BitIntrinsic::Reverse.emit(self,b);
                    let high=BitIntrinsic::Reverse.emit(self,a);
                    self.set(lo, Val::I32(low));
                    self.set(hi, Val::I32(high));
                    Ok(())
                }
                Operation::SCselectB64 => {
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
        if let Some(op) = Scalar32Op::decode(opcode) {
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
        let (r, carry): (V, Option<V>) = match opcode {
            Operation::SCmovB32 | Operation::SCmovkI32 => {
                let condition = self.scc_in(inst)?;
                let old = self.operand(inst, dst.as_ref().ok_or("a missing conditional destination")?)?;
                let source = if opcode == Operation::SCmovkI32 { sext16(self) } else { src32(self, 0)? };
                (self.s.m.select(c, condition, source, old), None)
            }
            Operation::SPackLlB32B16 | Operation::SPackLhB32B16 | Operation::SPackHhB32B16 => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r=pack_scalar16(&mut Scalar32Dxil { module: &mut self.s.m, block: c },
                    opcode==Operation::SPackHhB32B16,
                    opcode!=Operation::SPackLlB32B16,a,b);
                (r,None)
            }
            Operation::SCselectB32 => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            Operation::SSextI32I8 | Operation::SSextI32I16 => {
                let a = src32(self, 0)?;
                let sel = if opcode == Operation::SSextI32I8 { 0 } else { 4 };
                (self.select_bits(a, sel, true), None)
            }
            Operation::SBrevB32 => {
                let a = src32(self, 0)?;
                let r=BitIntrinsic::Reverse.emit(self,a);
                (r, None)
            }
            Operation::SAddcU32 | Operation::SSubbU32 => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, opcode == Operation::SAddcU32, a, b, Some(cin));
                (r, Some(carry))
            }
            Operation::SMulHiU32 | Operation::SMulHiI32 => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a,b,opcode==Operation::SMulHiI32),None)
            }
            Operation::SFlbitI32B32 | Operation::SFlbitI32 => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op=if opcode==Operation::SFlbitI32B32 {BitIntrinsic::FirstHighUnsigned}else{BitIntrinsic::FirstHighSigned};
                let r=op.emit(self,a);
                (r, None)
            }
            Operation::SBcnt0I32B32 => {
                let a = src32(self, 0)?;
                let ones=BitIntrinsic::Count.emit(self,a);
                let width = self.s.m.i32(32);
                (self.s.m.bin(c, Bin::Sub, width, ones), None)
            }
            Operation::SFf0I32B32 | Operation::SFf1I32B32 | Operation::SBcnt1I32B32 => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let mut a=src32(self,0)?;
                if opcode==Operation::SFf0I32B32 {
                    let ones=self.s.m.i32(u32::MAX);
                    a=self.s.m.bin(c,Bin::Xor,a,ones);
                }
                let op=if opcode==Operation::SBcnt1I32B32 {BitIntrinsic::Count}else{BitIntrinsic::FirstLow};
                let r=op.emit(self,a);
                (r, None)
            }
            Operation::SBfeU32 | Operation::SBfeI32 => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                let w = self.s.m.bin(c, Bin::LShr, b, k16);
                let w = self.s.m.bin(c, Bin::And, w, k127);
                (self.bfe(a, b, w, opcode == Operation::SBfeI32), None)
            }
            Operation::SQuadmaskB32 | Operation::SWqmB32 => {
                let a=src32(self,0)?;
                let mut e=Scalar32Dxil {module:&mut self.s.m,block:c};
                let r=if opcode==Operation::SQuadmaskB32 {quad_mask_word(&mut e,a)}
                    else {whole_quad_word(&mut e,a)};
                (r,None)
            }
            Operation::SAbsI32 | Operation::SAbsdiffI32 => {
                let mut a = src32(self, 0)?;
                if opcode==Operation::SAbsdiffI32 {
                    let b=src32(self,1)?;
                    a=self.s.m.bin(c,Bin::Sub,a,b);
                }
                (abs_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a),None)
            }
            Operation::SBitset0B32 | Operation::SBitset1B32 => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let r=update_word_bit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},old,a,opcode==Operation::SBitset1B32);
                (r,None)
            }
            Operation::SBfmB32 => {
                let (a,b)=(src32(self,0)?,src32(self,1)?);
                let r=IntegerRecipe::BitMask.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,None);
                (r,None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(opcode, Operation::SMovB32
                        | Operation::SMovkI32
                        | Operation::SCselectB32
                        | Operation::SBrevB32
                        | Operation::SMulI32
                        | Operation::SMulkI32
                ) =>
                {
                    return Ok(());
                }
                None if matches!(opcode, Operation::SAddI32 | Operation::SAddU32 | Operation::SAddcU32 | Operation::SAddkI32) || matches!(opcode, Operation::SSubI32 | Operation::SSubU32 | Operation::SSubbU32 | Operation::SSubvectorLoopBegin | Operation::SSubvectorLoopEnd) => {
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

    /// Lower the exact finite register sets recorded by SSA for a
    /// bounded relative move. Read both source words before publishing
    /// any writes, even if the destination aliases the source.
    fn scalar_relative(&mut self,inst:&Inst)->Result<(),Why> {
        let op=inst.machine.operation().scalar_relative_move().ok_or("a relative scalar opcode")?;
        let Fields::Sop{dst:Some(Operand::Scalar{code:dst,..}),src,..}=&inst.fields else{
            return Err("a relative scalar destination");
        };
        let [Operand::Scalar{code:src,..}]=src.as_slice() else{return Err("a relative scalar source");};
        let width=usize::from(op.words);
        let boundary=inst.reads.iter().position(|r|r.0==Reg::S(crate::ir::M0))
            .ok_or("a relative scalar move without M0")?;
        let sources=&inst.reads[..boundary];
        if sources.is_empty()||sources.len()%width!=0||inst.writes.is_empty()||inst.writes.len()%width!=0 {
            return Err("a malformed scalar relative SSA range");
        }
        // A host-layout ballot cannot be treated as the guest's raw
        // register number. Leave symbolic masks to their established path.
        if inst.writes.iter().any(|&(_,v)|self.is_mask(Some(v))||self.x.st.highs.contains_key(&v))
            || (self.mask_data!=MaskData::Console && inst.reads.iter().any(|&(_,v)|
                self.is_mask(Some(v))||self.x.st.highs.contains_key(&v))) {
            return Err("a symbolic mask in a relative scalar move");
        }
        let m0=self.i32_of(inst.reads[boundary].1)?;
        let c=self.cur;
        let zero=self.s.m.i32(0);
        let (si,di)=relative_indices(&mut Scalar32Dxil {module:&mut self.s.m,block:c},m0,op.source,op.destination,op.split);
        let mut result=[zero;2];
        for (n,pair) in sources.chunks_exact(width).enumerate() {
            let Reg::S(base)=pair[0].0 else{return Err("a non-scalar relative source");};
            let offset=base.checked_sub(*src).ok_or("a relative scalar source below base")?;
            let selected=if n==0 {None}else{
                let k=self.s.m.i32(u32::from(offset));
                Some(self.s.m.cmp(c,pred::EQ,si,k))
            };
            for (h,&(reg,value)) in pair.iter().enumerate() {
                if reg!=Reg::S(base+h as u8){return Err("a broken relative scalar source pair");}
                let x=self.i32_of(value)?;
                result[h]=if let Some(selected)=selected {
                    self.s.m.select(c,selected,x,result[h])
                }else{x};
            }
        }
        // Publish only after the full source pair is selected. A dynamic
        // destination preserves all other candidate words.
        for pair in inst.writes.chunks_exact(width) {
            let Reg::S(base)=pair[0].0 else{return Err("a non-scalar relative destination");};
            let offset=base.checked_sub(*dst).ok_or("a relative scalar destination below base")?;
            let selected=if op.destination {
                let k=self.s.m.i32(u32::from(offset));
                Some(self.s.m.cmp(c,pred::EQ,di,k))
            }else{None};
            for (h,&(reg,value)) in pair.iter().enumerate() {
                if reg!=Reg::S(base+h as u8){return Err("a broken relative scalar destination pair");}
                let x=if let Some(selected)=selected {
                    let old=inst.read(reg).ok_or("an unread relative scalar destination")?;
                    let old=self.i32_of(old)?;
                    self.s.m.select(c,selected,result[h],old)
                }else{result[h]};
                self.set(Some(value),Val::I32(x));
            }
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        carry32(&mut Scalar32Dxil { module: &mut self.s.m, block: c }, add, a, b, cin)
    }

    /// A mask-derived SCC must be reduced across the console wave,
    /// not substituted with the current lane's bit. Only materialize it
    /// at a direct use in the defining block, under the existing
    /// neutral-lane proof and wave-transport restrictions; joins use
    /// their existing path.
    fn scalar_condition_value(&mut self,v:Value)->Result<V,Why> {
        match self.get(v) {
            Ok(Val::Bit(x))=>Ok(x),
            Err(_) if self.mask_data==MaskData::Console
                && self.def_block.get(&v)==Some(&self.cur_ir)
                && self.x.st.scc_data.contains_key(&v) => {
                let x=self.scc_data_value(v)?;
                self.set(Some(v),Val::Bit(x));
                Ok(x)
            }
            Err(why)=>Err(why),
            _=>Err("SCC without a value"),
        }
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        self.scalar_condition_value(v)
    }

}

// NTE2 production scalar ALU: typed opcode selection and a single lowering
// recipe shared by the DXIL emitter and CPU semantic tests. The legacy
// operand/mask/control-flow paths remain authoritative for unsupported ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar32Op {
    Move, MoveImm, Not, Logic(MaskLogic), Shift(Bin),
    Add(bool), AddImm, Sub(bool), Mul, MulImm, MinMax(u8), ShiftAdd(u8),
}

impl Scalar32Op {
    fn decode(opcode: Operation) -> Option<Self> {
        use Scalar32Op::*;
        Some(match opcode {
            Operation::SMovB32 => Move, Operation::SMovkI32 => MoveImm, Operation::SNotB32 | Operation::SNotB64 => Not,
            Operation::SAndB32 | Operation::SAndB64 => Logic(MaskLogic::And),
            Operation::SOrB32 | Operation::SOrB64 => Logic(MaskLogic::Or),
            Operation::SXorB32 | Operation::SXorB64 => Logic(MaskLogic::Xor),
            Operation::SAndn2B32 | Operation::SAndn2B64 => Logic(MaskLogic::Andn2),
            Operation::SOrn2B32 | Operation::SOrn2B64 => Logic(MaskLogic::Orn2),
            Operation::SNandB32 | Operation::SNandB64 => Logic(MaskLogic::Nand),
            Operation::SNorB32 | Operation::SNorB64 => Logic(MaskLogic::Nor),
            Operation::SXnorB32 | Operation::SXnorB64 => Logic(MaskLogic::Xnor),
            Operation::SLshlB32 => Shift(Bin::Shl), Operation::SLshrB32 => Shift(Bin::LShr),
            Operation::SAshrI32 => Shift(Bin::AShr),
            Operation::SAddU32 => Add(false), Operation::SAddI32 => Add(true),
            Operation::SAddkI32 => AddImm,
            Operation::SSubU32 => Sub(false), Operation::SSubI32 => Sub(true),
            Operation::SMulI32 => Mul, Operation::SMulkI32 => MulImm,
            Operation::SMinU32 => MinMax(pred::IULT), Operation::SMaxU32 => MinMax(pred::IUGT),
            Operation::SMinI32 => MinMax(pred::SLT), Operation::SMaxI32 => MinMax(pred::SGT),
            Operation::SLshl1AddU32 => ShiftAdd(1), Operation::SLshl2AddU32 => ShiftAdd(2),
            Operation::SLshl3AddU32 => ShiftAdd(3), Operation::SLshl4AddU32 => ShiftAdd(4),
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
            Logic(op) => {
                let r = op.binary(&mut WordMask(&mut *e),a,rhs()).expect("binary word logic");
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
    fn not_condition(&mut self, c: Self::Condition) -> Self::Condition;
    fn xor_condition(&mut self, a: Self::Condition, b: Self::Condition) -> Self::Condition;
    fn select_condition(&mut self, c: Self::Condition, a: Self::Condition, b: Self::Condition) -> Self::Condition;
}

/// Unsigned carry/borrow is shared by scalar and vector arithmetic. The
/// intermediate carry is never converted to a signed overflow test.
fn carry32<E: Scalar32Emitter>(e: &mut E, add: bool, a: E::Word, b: E::Word,
    cin: Option<E::Condition>) -> (E::Word, E::Condition) {
    let op = if add { Bin::Add } else { Bin::Sub };
    let mut result = e.bin(op, a, b);
    let mut carry = if add { e.cmp(pred::IULT, result, a) } else { e.cmp(pred::IULT, a, b) };
    if let Some(cin) = cin {
        let incoming = e.condition_word(cin);
        let edge = e.word(if add { u32::MAX } else { 0 });
        let at_edge = e.cmp(pred::EQ, result, edge);
        let more = e.and_condition(cin, at_edge);
        carry = e.or_condition(carry, more);
        result = e.bin(op, result, incoming);
    }
    (result, carry)
}

/// Pack the chosen half of S0 into D[15:0], and of S1 into D[31:16].
/// No SCC output: this is a pure word operation.
fn pack_scalar16<E:Scalar32Emitter>(e:&mut E,high_a:bool,high_b:bool,a:E::Word,b:E::Word)->E::Word {
    let shift=e.word(16);
    let mask=e.word(0xffff);
    let a=if high_a { e.bin(Bin::LShr,a,shift) } else { a };
    let a=e.bin(Bin::And,a,mask);
    let b=if high_b {
        let mask=e.word(0xffff0000);
        e.bin(Bin::And,b,mask)
    } else { e.bin(Bin::Shl,b,shift) };
    e.bin(Bin::Or,a,b)
}

struct WordMask<'e,E>(&'e mut E);
impl<E:Scalar32Emitter> MaskBackend for WordMask<'_,E> {
    type Word=E::Word;
    fn and(&mut self,a:E::Word,b:E::Word)->E::Word { self.0.bin(Bin::And,a,b) }
    fn or(&mut self,a:E::Word,b:E::Word)->E::Word { self.0.bin(Bin::Or,a,b) }
    fn xor(&mut self,a:E::Word,b:E::Word)->E::Word { self.0.bin(Bin::Xor,a,b) }
    fn not(&mut self,a:E::Word)->E::Word {
        let ones=self.0.word(u32::MAX); self.0.bin(Bin::Xor,a,ones)
    }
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
    fn not_condition(&mut self,c:V)->V { let t=self.module.bool(true); self.module.bin(self.block,Bin::Xor,c,t) }
    fn xor_condition(&mut self,a:V,b:V)->V { self.module.bin(self.block,Bin::Xor,a,b) }
    fn select_condition(&mut self,c:V,a:V,b:V)->V { self.module.select(self.block,c,a,b) }
    fn condition_word(&mut self,c:V)->V {
        let t = self.module.int(32);
        self.module.cast(self.block,Cast::ZExt,c,t)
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
        fn not_condition(&mut self,c:bool)->bool {!c}
        fn xor_condition(&mut self,a:bool,b:bool)->bool {a^b}
        fn select_condition(&mut self,c:bool,a:bool,b:bool)->bool {if c {a}else{b}}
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
            let op=Scalar32Op::decode(Operation::from_mnemonic(name)).unwrap();
            assert_eq!(op.emit(&mut Cpu,a,Some(b),true),(wide as u32,Some(wide>u64::from(u32::MAX))));
            assert_eq!(op.emit(&mut Cpu,a,Some(b),false),(wide as u32,None));
        }
        for (name,want,cc) in cases {
            let op=Scalar32Op::decode(Operation::from_mnemonic(name)).unwrap();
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
                let (op,reverse)=vector32_recipe(Operation::from_mnemonic(name)).unwrap();
                let (a,b)=if reverse {(b,a)} else {(a,b)};
                assert_eq!(op.emit(&mut Cpu,a,(!op.unary()).then_some(b),false),(want,None),"{name}");
            }
        }}
        assert!(vector32_recipe(Operation::VAddF32).is_none());
        assert!(vector32_recipe(Operation::VAddCoU32).is_none());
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
    fn carry_borrow_reference_all_boundary_pairs() {
        let edge = [0, 1, 2, 31, 32, 0x7fff_ffff, 0x8000_0000, u32::MAX-1, u32::MAX];
        for a in edge { for b in edge { for incoming in [None, Some(false), Some(true)] {
            let cin = u32::from(incoming.unwrap_or(false));
            let sum = u64::from(a) + u64::from(b) + u64::from(cin);
            assert_eq!(carry32(&mut Cpu,true,a,b,incoming), (sum as u32, sum > u64::from(u32::MAX)));
            let sub = i64::from(a) - i64::from(b) - i64::from(cin);
            assert_eq!(carry32(&mut Cpu,false,a,b,incoming), (sub as u32, sub < 0));
        }}}
    }

    #[test]
    fn wide_logic_uses_the_same_word_semantics() {
        let cases = [
            (Operation::SAndB64, Operation::SAndB32),
            (Operation::SOrB64, Operation::SOrB32),
            (Operation::SXorB64, Operation::SXorB32),
            (Operation::SAndn2B64, Operation::SAndn2B32),
            (Operation::SOrn2B64, Operation::SOrn2B32),
            (Operation::SNandB64, Operation::SNandB32),
            (Operation::SNorB64, Operation::SNorB32),
            (Operation::SXnorB64, Operation::SXnorB32),
            (Operation::SNotB64, Operation::SNotB32),
        ];
        for (wide, narrow) in cases {
            assert_eq!(Scalar32Op::decode(wide), Scalar32Op::decode(narrow));
        }
    }

    #[test]
    fn scalar_pack_reference_preserves_operand_and_half_order() {
        let mut seed=0x6a09e667f3bcc909u64;
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a=seed as u32;
            let b=(seed>>32) as u32;
            assert_eq!(pack_scalar16(&mut Cpu,false,false,a,b),
                (a&0xffff)|((b&0xffff)<<16));
            assert_eq!(pack_scalar16(&mut Cpu,false,true,a,b),
                (a&0xffff)|(b&0xffff0000));
            assert_eq!(pack_scalar16(&mut Cpu,true,true,a,b),
                (a>>16)|(b&0xffff0000));
        }
    }

    #[test]
    fn integer_recipes_match_independent_word_references() {
        let cases=[0,1,2,31,32,63,0x007fffff,0x00800000,0x00ffffff,0x7fffffff,0x80000000,u32::MAX];
        let mut seed=0xa0761d6478bd642fu64;
        for a in cases { for b in cases { for d in cases {
            check_integer(a,b,d);
        }}}
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            check_integer(seed as u32,(seed>>32)as u32,seed.rotate_left(19)as u32);
        }
        fn check_integer(a:u32,b:u32,d:u32) {
            let sx24=|x:u32|((x<<8)as i32)>>8;
            let signed=sx24(a).wrapping_mul(sx24(b))as u32;
            let unsigned=(a&0xffffff).wrapping_mul(b&0xffffff);
            let mut u=[a,b,d];u.sort_unstable();
            let mut i=[a as i32,b as i32,d as i32];i.sort_unstable();
            let concat=(u64::from(a)<<32)|u64::from(b);
            for (opcode,want) in [
                (Operation::VLshlAddU32,a.wrapping_shl(b).wrapping_add(d)),
                (Operation::VLshlOrB32,a.wrapping_shl(b)|d),
                (Operation::VAddLshlU32,a.wrapping_add(b).wrapping_shl(d)),
                (Operation::VAndOrB32,(a&b)|d),
                (Operation::VOr3B32,a|b|d),
                (Operation::VXadU32,(a^b).wrapping_add(d)),
                (Operation::VAdd3U32,a.wrapping_add(b).wrapping_add(d)),
                (Operation::VXor3B32,a^b^d),
                (Operation::VMulU32U24,unsigned),
                (Operation::VMulI32I24,signed),
                (Operation::VMadU32U24,unsigned.wrapping_add(d)),
                (Operation::VMadI32I24,signed.wrapping_add(d)),
                (Operation::VBfiB32,(a&b)|(!a&d)),
                (Operation::VAlignbitB32,(concat>>(d&31))as u32),
                (Operation::VAlignbyteB32,(concat>>((d&3)*8))as u32),
                (Operation::VBfmB32,((1u32<<(a&31))-1).wrapping_shl(b)),
                (Operation::SBfmB32,((1u32<<(a&31))-1).wrapping_shl(b)),
                (Operation::VMin3U32,u[0]),(Operation::VMax3U32,u[2]),(Operation::VMed3U32,u[1]),
                (Operation::VMin3I32,i[0]as u32),(Operation::VMax3I32,i[2]as u32),(Operation::VMed3I32,i[1]as u32),
            ] {
                let (op,arity)=IntegerRecipe::decode(opcode).unwrap();
                assert_eq!(op.emit(&mut Cpu,a,b,(arity==3).then_some(d)),want,"{opcode:?} {a:#x} {b:#x} {d:#x}");
            }
        }
    }

    #[test]
    fn extraction_matches_reference_at_every_offset_and_width() {
        let values=[0,1,0x80000000,0x7fffffff,u32::MAX,0x12345678,0x89abcdef];
        for a in values { for offset in 0..64u32 { for width in 0..128u32 {
            for signed in [false,true] {
                let shifted=if signed {((a as i32)>>(offset&31)) as u32}else{a>>(offset&31)};
                let expected=if width==0 {0} else if width>=32 {shifted} else if signed {
                    let shift=32-width;
                    (((shifted<<shift)as i32)>>shift)as u32
                } else {shifted&((1u32<<width)-1)};
                assert_eq!(extract_word(&mut Cpu,a,offset,width,signed),expected);
            }
        }}}
    }

    #[test]
    fn permute_all_selectors_and_random_words() {
        fn reference(a:u32,b:u32,s:u32)->u32 {
            let bytes=(u64::from(a)<<32)|u64::from(b);
            let mut result=0;
            for i in 0..4 {
                let code=(s>>(8*i))&255;
                let byte=match code {
                    0..=7=>((bytes>>(8*code))&255)as u32,
                    8..=11=>if bytes&(1u64<<(15+16*(code-8)))!=0 {255}else{0},
                    12=>0,
                    _=>255,
                };
                result|=byte<<(8*i);
            }
            result
        }
        let mut seed=0x9e3779b97f4a7c15u64;
        for a in [0,1,0x80008000,0x12345678,u32::MAX] {
            for b in [0,0x80000000,0x00008000,0x89abcdef,u32::MAX] {
                for code in 0..=255u32 {
                    let selector=code*0x01010101;
                    let expected=reference(a,b,selector);
                    assert_eq!(permute_word(&mut Cpu,a,b,Ok(selector)),expected);
                    assert_eq!(permute_word(&mut Cpu,a,b,Err(selector)),expected);
                }
            }
        }
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let (a,b,s)=(seed as u32,(seed>>32)as u32,seed.rotate_left(19)as u32);
            let expected=reference(a,b,s);
            assert_eq!(permute_word(&mut Cpu,a,b,Ok(s)),expected);
            assert_eq!(permute_word(&mut Cpu,a,b,Err(s)),expected);
        }
    }

    #[test]
    fn common_integer_predicates_match_native_ordering() {
        for a in [0,1,0x7fffffff,0x80000000,u32::MAX] {
            for b in [0,1,0x7fffffff,0x80000000,u32::MAX] {
                for signed in [false,true] {
                    let order=if signed {(a as i32).cmp(&(b as i32))}else{a.cmp(&b)};
                    for (relation,expected) in [
                        (Relation::Eq,order.is_eq()),(Relation::Ne,!order.is_eq()),
                        (Relation::Lg,!order.is_eq()),(Relation::Lt,order.is_lt()),
                        (Relation::Le,!order.is_gt()),(Relation::Gt,order.is_gt()),
                        (Relation::Ge,!order.is_lt()),
                    ] {
                        assert_eq!(Cpu.cmp(integer_predicate(relation,signed).unwrap(),a,b),expected);
                    }
                }
            }
        }
    }

    #[test]
    fn floating_classes_cover_every_half_pattern_and_f32_boundaries() {
        fn reference(x:u32,half:bool)->u32 {
            let (sign,exp,mant,emax,quiet)=if half {
                (x>>15!=0,(x>>10)&31,x&1023,31,512)
            }else{(x>>31!=0,(x>>23)&255,x&0x7fffff,255,0x400000)};
            if exp==emax && mant!=0 {return u32::from(mant&quiet!=0);}
            match (sign,exp==emax,exp==0,mant==0) {
                (true,true,_,_)=>2,(false,true,_,_)=>9,
                (true,_,true,true)=>5,(false,_,true,true)=>6,
                (true,_,true,false)=>4,(false,_,true,false)=>7,
                (true,_,_,_)=>3,(false,_,_,_)=>8,
            }
        }
        for x in 0..=65535u32 {
            let class=reference(x,true);
            assert_eq!(float_class_word(&mut Cpu,x,true),class);
            assert!(float_class_test(&mut Cpu,x,1<<class,true));
            assert!(!float_class_test(&mut Cpu,x,!(1<<class),true));
        }
        for sign in [0,0x80000000u32] {
            for exp in 0..=255u32 {
                for mant in [0,1,0x3fffff,0x400000,0x7fffff] {
                    let x=sign|(exp<<23)|mant;
                    assert_eq!(float_class_word(&mut Cpu,x,false),reference(x,false));
                }
            }
        }
    }

    #[test]
    fn div_fixup_special_values_preserve_priority_and_payload() {
        let values=[0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,
            0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
            0x7f800123,0xff800456,0x7fc12345,0xffc54321];
        for q in values {for d in values {for n in values {
            let (qa,da,na)=(q&0x7fffffff,d&0x7fffffff,n&0x7fffffff);
            let sign=(d^n)&0x80000000;
            let inf=0x7f800000;
            let expected=if na>inf {n|0x400000}
                else if da>inf {d|0x400000}
                else if (na==inf&&da==inf)||(na==0&&da==0) {0xffc00000}
                else if na==inf||da==0 {sign|inf}
                else if da==inf||na==0 {sign}
                else if qa>inf {sign|inf}
                else {sign|qa};
            assert_eq!(div_fixup_word(&mut Cpu,q,d,n),expected);
        }}}
    }

    #[test]
    fn division_scale_flags_cover_all_exponent_pairs() {
        for ne in 0..=255u32 {for de in 0..=255u32 {
            // Nonzero mantissas also exercise subnormal and NaN inputs.
            let n=(ne<<23)|1;
            let d=0x80000000|(de<<23)|2;
            let dt=de<=23;let dh=de>=232;
            let nt=ne<=23||(de as i32-ne as i32>=96&&!dh);
            let nh=ne>=232;
            let valid=ne!=255&&de!=255;
            assert_eq!(div_scale_flags(&mut Cpu,d,d,n),(dt&&valid,dh&&valid,((dt!=nt)||(dh!=nh))&&valid,false));
            assert_eq!(div_scale_flags(&mut Cpu,n,d,n),(nt&&valid,nh&&valid,nt&&valid,false));
        }}
        for zero in [0,0x80000000] {
            assert_eq!(div_scale_flags(&mut Cpu,zero,zero,0x3f800000),(false,false,false,true));
            assert_eq!(div_scale_flags(&mut Cpu,zero,0x3f800000,zero),(false,false,false,true));
        }
    }

    #[test]
    fn half_integer_recipes_cover_every_word_and_wrapping_shift() {
        let mut seed=0x6a09e667u32;
        for a in 0..=65535u32 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let b=seed&65535;let c=seed>>16;
            let (sa,sb)=(a as i16,b as i16);
            for (opcode,want) in [
                (Operation::VAddNcU16,a.wrapping_add(b)),
                (Operation::VPkAddI16,sa.wrapping_add(sb) as u16 as u32),
                (Operation::VSubNcU16,a.wrapping_sub(b)),
                (Operation::VPkSubI16,sa.wrapping_sub(sb) as u16 as u32),
                (Operation::VMulLoU16,a.wrapping_mul(b)),
                (Operation::VPkMadI16,sa.wrapping_mul(sb).wrapping_add(c as i16) as u16 as u32),
                (Operation::VPkMadU16,a.wrapping_mul(b).wrapping_add(c)),
                (Operation::VLshlrevB16,b.wrapping_shl(a&15)),
                (Operation::VLshrrevB16,b>>(a&15)),
                (Operation::VAshrrevI16,(sb>>(a&15)) as u16 as u32),
                (Operation::VMinI16,sa.min(sb) as u16 as u32),
                (Operation::VMaxI16,sa.max(sb) as u16 as u32),
                (Operation::VMinU16,a.min(b)),
                (Operation::VMaxU16,a.max(b)),
                (Operation::VAddNcI16,sa.wrapping_add(sb) as u16 as u32),
                (Operation::VSubNcI16,sa.wrapping_sub(sb) as u16 as u32),
                (Operation::VMadI16,sa.wrapping_mul(sb).wrapping_add(c as i16) as u16 as u32),
                (Operation::VMadU16,a.wrapping_mul(b).wrapping_add(c)),
                (Operation::VMin3I16,sa.min(sb).min(c as i16) as u16 as u32),
                (Operation::VMax3I16,sa.max(sb).max(c as i16) as u16 as u32),
                (Operation::VMed3I16,sa.min(sb).max(sa.max(sb).min(c as i16)) as u16 as u32),
                (Operation::VMin3U16,a.min(b).min(c)),
                (Operation::VMax3U16,a.max(b).max(c)),
                (Operation::VMed3U16,a.min(b).max(a.max(b).min(c))),
            ] {
                let (op,n)=HalfIntOp::decode(opcode).unwrap();
                let result=op.emit(&mut Cpu,a,b,(n==3).then_some(c));
                assert_eq!(result&65535,want&65535,"{opcode:?}");
            }
        }
    }

    #[test]
    fn bit_recipes_match_native_masks_for_all_counts() {
        for index in (0..=255u32).chain([0x80000000,u32::MAX]) {
            for word in [0,1,0x80000000,0x12345678,u32::MAX] {
                let bit=1u32<<(index&31);
                for set in [false,true] {
                    assert_eq!(word_bit(&mut Cpu,word,index,set),(word&bit!=0)==set);
                    assert_eq!(update_word_bit(&mut Cpu,word,index,set),
                        if set {word|bit}else{word&!bit});
                }
            }
            for high in [false,true] {
                let count=if high {index.saturating_sub(32)}else{index};
                let want=if count>=32 {u32::MAX}else{(1u32<<count)-1};
                assert_eq!(lane_prefix_word(&mut Cpu,index,high),want);
            }
        }
        for (op,expected) in [
            (BitIntrinsic::Reverse,("unary.i32",30)),
            (BitIntrinsic::Count,("unaryBits.i32",31)),
            (BitIntrinsic::FirstLow,("unaryBits.i32",32)),
            (BitIntrinsic::FirstHighUnsigned,("unaryBits.i32",33)),
            (BitIntrinsic::FirstHighSigned,("unaryBits.i32",34)),
        ] {assert_eq!(op.dxil(),expected);}
    }

    #[test]
    fn precision_conversion_preserves_rounding_and_special_values() {
        // Exact binary32 inputs for zero, half subnormal/normal boundaries,
        // midpoint ties, overflow, infinity and NaN payload.
        for (x,rne,rtz) in [
            (0,0,0),(0x80000000,0x8000,0x8000),
            (0x33000000,0,0),(0x33000001,1,0),
            (0x33800000,1,1),(0x387fc000,0x3ff,0x3ff),
            (0x38800000,0x400,0x400),(0x3f800000,0x3c00,0x3c00),
            (0x3f801000,0x3c00,0x3c00),(0x3f803000,0x3c02,0x3c01),
            (0x477fe000,0x7bff,0x7bff),(0x477ff000,0x7c00,0x7bff),
            (0x7f800000,0x7c00,0x7c00),(0xff800000,0xfc00,0xfc00),
            (0x7f800001,0x7e00,0x7e00),
        ] {
            assert_eq!(narrow_f32_word(&mut Cpu,x,false),rne,"{x:#x}");
            assert_eq!(narrow_f32_word(&mut Cpu,x,true),rtz,"{x:#x}");
        }
        // Compare to the host's independent IEEE binary64 -> binary32 cast.
        // NaN payloads are governed by the guest policy, not the host cast.
        let mut seed=0x6a09e667f3bcc909u64;
        for exp in 0..=2047u64 {
            for sign in [0,1u64<<63] {
                for mant in [0,1,(1u64<<51)-1,1u64<<51,(1u64<<52)-1] {
                    let x=sign|(exp<<52)|mant;
                    let got=narrow_f64_words(&mut Cpu,x as u32,(x>>32)as u32);
                    let val=f64::from_bits(x);
                    if val.is_nan() {assert_eq!(got&0x7fc00000,0x7fc00000);}
                    else {assert_eq!(got,(val as f32).to_bits(),"{x:#x}");}
                }
            }
        }
        for _ in 0..65536 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x=f64::from_bits(seed);
            if !x.is_nan() {
                assert_eq!(narrow_f64_words(&mut Cpu,seed as u32,(seed>>32)as u32),(x as f32).to_bits());
            }
        }
    }

    #[test]
    fn lane_permutation_and_indexed_write_reference() {
        for lane in 0..64u32 {
            for nibble in 0..16u32 {
                let selectors=nibble*0x11111111;
                for cross in [false,true] {
                    let expected=((lane&!15)^(if cross {16}else{0}))|nibble;
                    assert_eq!(permute_lane_index(&mut Cpu,lane,selectors,selectors,cross),expected);
                }
            }
            let lo=0x76543210;let hi=0xfedcba98;
            for cross in [false,true] {
                let expected=lane^(if cross {16}else{0});
                assert_eq!(permute_lane_index(&mut Cpu,lane,lo,hi,cross),expected);
            }
            for target in 0..64 {
                assert_eq!(indexed_word(&mut Cpu,lane,target,123,456),if lane==target {123}else{456});
            }
        }
    }

    #[test]
    fn dpp_patterns_and_write_masks_match_guest_lane_formulas() {
        for lane in 0..64u32 {
            for ctrl in 0..=0x1ffu16 {
                let n=u32::from(ctrl&15);
                let pos=lane&15;
                let row=lane&!15;
                let expected=match ctrl {
                    0..=0xff=>Some(((lane&!3)|((u32::from(ctrl)>>(2*(lane&3)))&3),None)),
                    0x101..=0x10f=>Some((lane+n,Some(pos+n<16))),
                    0x111..=0x11f=>Some((lane.wrapping_sub(n),Some(pos>=n))),
                    0x121..=0x12f=>Some((row|(pos.wrapping_sub(n)&15),None)),
                    0x140=>Some((lane^15,None)),
                    0x141=>Some((lane^7,None)),
                    0x150..=0x15f=>Some((row|n,None)),
                    0x160..=0x16f=>Some((lane^n,None)),
                    _=>None,
                };
                assert_eq!(DppPattern::row(ctrl).map(|p|p.emit(&mut Cpu,lane)),expected);
            }
            for rows in 0..16u8 {for banks in 0..16u8 {
                let expected=(rows&(1<<(lane/16)))!=0&&(banks&(1<<((lane%16)/4)))!=0;
                assert_eq!(dpp_write_mask(&mut Cpu,lane,rows,banks),expected);
            }}
            for sel in [0,0xffffff,0x00fac688,0x00543210] {
                let expected=(lane&!7)|((sel>>(3*(lane&7)))&7);
                assert_eq!(DppPattern::Packed8(sel).emit(&mut Cpu,lane),(expected,None));
            }
        }
        for lo_has in [0,1,2] {for hi_has in [0,1,2] {
            assert_eq!(first_active_half(&mut Cpu,17,29,lo_has,hi_has),
                if lo_has!=0||hi_has==0 {17}else{29});
        }}
    }

    #[test]
    fn vector_carry_dispatch_covers_all_six_forms() {
        for (opcode,add,reverse,incoming) in [
            (Operation::VAddCoU32,true,false,false),
            (Operation::VAddCoCiU32,true,false,true),
            (Operation::VSubCoU32,false,false,false),
            (Operation::VSubCoCiU32,false,false,true),
            (Operation::VSubrevCoU32,false,true,false),
            (Operation::VSubrevCoCiU32,false,true,true),
        ] {
            let op=VectorCarry::decode(opcode).unwrap();
            assert_eq!((op.add,op.reverse,op.incoming),(add,reverse,incoming));
            for a in [0,1,0x7fffffff,0x80000000,u32::MAX] {
                for b in [0,1,0x7fffffff,0x80000000,u32::MAX] {
                    for cin in [false,true] {
                        let (a,b)=if op.reverse{(b,a)}else{(a,b)};
                        let extra=u64::from(incoming&&cin);
                        let expected=if add {
                            let sum=u64::from(a)+u64::from(b)+extra;
                            (sum as u32,sum>u64::from(u32::MAX))
                        }else{
                            let rhs=u64::from(b)+extra;
                            (u64::from(a).wrapping_sub(rhs) as u32,u64::from(a)<rhs)
                        };
                        assert_eq!(carry32(&mut Cpu,op.add,a,b,op.incoming.then_some(cin)),expected);
                    }
                }
            }
        }
    }

    #[test]
    fn norm16_matches_exact_reference_for_every_half_encoding() {
        for h in 0..=65535u32 {
            let negative=h&0x8000!=0;
            let exp=(h>>10)&31;
            let mant=h&1023;
            let magnitude=if exp==0 {f64::from(mant)*2f64.powi(-24)}
                else if exp==31 {if mant==0 {f64::INFINITY}else{f64::NAN}}
                else {f64::from(1024+mant)*2f64.powi(exp as i32-25)};
            for signed in [false,true] {
                let scale=if signed {32767.0}else{65535.0};
                let expected=if magnitude.is_nan()||(!signed&&negative) {0}
                    else {
                        let value=(magnitude.min(1.0)*scale).round_ties_even() as i32;
                        (if negative {-value}else{value}) as u32&65535
                    };
                assert_eq!(norm16_word(&mut Cpu,h,signed),expected,"half {h:#x} signed {signed}");
            }
        }
    }

    #[test]
    fn half_merge_and_wide_equality_preserve_unwritten_data() {
        let mut seed=0x123456789abcdef0u64;
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a=seed as u32;let b=(seed>>32)as u32;
            assert_eq!(merge_half_word(&mut Cpu,a,b,false),(a&0xffff0000)|(b&0xffff));
            assert_eq!(merge_half_word(&mut Cpu,a,b,true),(a&0xffff)|(b<<16));
            assert_eq!(abs_word(&mut Cpu,a),(a as i32).wrapping_abs()as u32);
            for (x,y) in [(a,b),(a^1,b),(a,b^1),(a^1,b^1)] {
                let eq=x==a&&y==b;
                assert_eq!(wide_equal(&mut Cpu,a,b,x,y,false),eq);
                assert_eq!(wide_equal(&mut Cpu,a,b,x,y,true),!eq);
            }
        }
        assert_eq!(abs_word(&mut Cpu,0x80000000),0x80000000);
    }

    #[test]
    fn wide_scan_replicate_and_bit_updates_match_native_words() {
        let scan_low=|v:u32|if v==0 {u32::MAX}else{v.trailing_zeros()};
        let scan_high=|v:u32|if v==0 {u32::MAX}else{v.leading_zeros()};
        let mut values=vec![0,1,u64::MAX,0x8000000000000000,0x7fffffffffffffff,0x123456789abcdef0];
        for i in 0..64 {values.push(1u64<<i);values.push(!(1u64<<i));}
        let mut seed=0x123456789abcdef0u64;
        for _ in 0..4096 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            values.push(seed);
        }
        for x in values {
            for invert in [false,true] {
                let x=if invert {!x}else{x};
                let (a,b)=(x as u32,(x>>32)as u32);
                let want=if x==0 {u32::MAX}else{x.trailing_zeros()};
                assert_eq!(combine_scan64(&mut Cpu,a,b,scan_low(a),scan_low(b)),want);
            }
            let (a,b)=(x as u32,(x>>32)as u32);
            for signed in [false,true] {
                let (lo,hi)=normalize_scan64(&mut Cpu,a,b,signed);
                let norm=if signed&&x>>63!=0 {!x}else{x};
                assert_eq!((u64::from(hi)<<32)|u64::from(lo),norm);
                let want=if norm==0 {u32::MAX}else{norm.leading_zeros()};
                assert_eq!(combine_scan64(&mut Cpu,hi,lo,scan_high(hi),scan_high(lo)),want);
            }
            for index in 0..128u32 {for set in [false,true] {
                let (lo,hi)=update_pair_bit(&mut Cpu,a,b,index,set);
                let bit=1u64<<(index&63);
                assert_eq!((u64::from(hi)<<32)|u64::from(lo),if set{x|bit}else{x&!bit});
            }}
        }
        for x in 0..=65535u32 {
            let mut want=0;
            for i in 0..16 {if x&(1<<i)!=0 {want|=3u32<<(i*2);}}
            assert_eq!(replicate_half_bits(&mut Cpu,x),want);
        }
    }

    #[test]
    fn quad_mask_and_whole_quad_cover_all_flags_and_nibble_patterns() {
        fn reference(x:u32)->(u32,u32) {
            let mut compressed=0;let mut expanded=0;
            for i in 0..8 {
                if (x>>(4*i))&15!=0 {
                    compressed|=1<<i;
                    expanded|=15<<(4*i);
                }
            }
            (compressed,expanded)
        }
        // Every arrangement of active/inactive quads, and every possible
        // nonzero nibble pattern, across both halves of a wave64.
        for mask in 0..=65535u32 {
            for nibble in 1..=15u32 {
                let mut lo=0;let mut hi=0;
                for i in 0..8 {
                    if mask&(1<<i)!=0 {lo|=nibble<<(4*i);}
                    if mask&(1<<(i+8))!=0 {hi|=nibble<<(4*i);}
                }
                let (l,w)=reference(lo);
                let (h,z)=reference(hi);
                assert_eq!(quad_mask_word(&mut Cpu,lo),l);
                assert_eq!(whole_quad_word(&mut Cpu,lo),w);
                assert_eq!(whole_quad_word(&mut Cpu,hi),z);
                assert_eq!(quad_mask_pair(&mut Cpu,lo,hi),l|(h<<8));
            }
        }
        let mut seed=0x6a09e667u32;
        for _ in 0..65536 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let (compressed,expanded)=reference(seed);
            assert_eq!(quad_mask_word(&mut Cpu,seed),compressed);
            assert_eq!(whole_quad_word(&mut Cpu,seed),expanded);
        }
    }

    #[test]
    fn frexp_half_and_float_recompose_exactly() {
        let check=|bits:u32,half:bool| {
            let mask=if half{0x3ff}else{0x7fffff};
            let fraction=bits&mask;
            let leading=if fraction==0 {u32::MAX}else{fraction.leading_zeros()};
            let (mantissa,exp)=frexp_word(&mut Cpu,bits,leading,half);
            let sign=if half{0x8000}else{0x80000000};
            let max=if half{0x7c00}else{0x7f800000};
            let mag=bits&!sign;
            if mag==0||mag>=max {
                assert_eq!((mantissa,exp),(bits,0));return;
            }
            let value=|word:u32| {
                if !half {return f64::from(f32::from_bits(word));}
                let e=(word>>10)&31;let f=word&1023;
                let abs=if e==0 {f64::from(f)*2f64.powi(-24)}
                    else{f64::from(f|1024)*2f64.powi(e as i32-25)};
                if word&0x8000!=0{-abs}else{abs}
            };
            let m=value(mantissa);
            assert!((0.5..1.0).contains(&m.abs()));
            assert_eq!(m*2f64.powi(exp as i32),value(bits));
        };
        for bits in 0..=65535 {check(bits,true);}
        for sign in [0,0x80000000] {for exp in 0..256u32 {
            for frac in [0,1,0x3fffff,0x7fffff] {check(sign|(exp<<23)|frac,false);}
        }}
    }

    #[test]
    fn saturating_f32_integer_conversion_matches_native_cast() {
        for sign in [0,0x80000000u32] {
            for exp in 0..256u32 {
                for mant in [0,1,0x3fffff,0x7ffffe,0x7fffff] {
                    let bits=sign|(exp<<23)|mant;
                    let value=f32::from_bits(bits);
                    assert_eq!(f32_to_int_word(&mut Cpu,bits,false),value as i32 as u32);
                    assert_eq!(f32_to_int_word(&mut Cpu,bits,true),value as u32);
                }
            }
        }
        let mut seed=0x6a09e667u32;
        for _ in 0..65536 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let value=f32::from_bits(seed);
            assert_eq!(f32_to_int_word(&mut Cpu,seed,false),value as i32 as u32);
            assert_eq!(f32_to_int_word(&mut Cpu,seed,true),value as u32);
        }
    }

    #[test]
    fn relative_split_indices_and_alias_safe_writes_match_register_file() {
        for src in 0..16u32 {for dst in 0..16u32 {
            for so in 0..16-src {for di in 0..16-dst {
                let m0=(di<<16)|so|0xfc00_fc00;
                let (si,di_word)=relative_indices(&mut Cpu,m0,true,true,true);
                assert_eq!((si,di_word),(so,di));
                let mut regs=std::array::from_fn::<_,16,_>(|i|i as u32*17+3);
                let original=regs;
                regs.swap((src+so)as usize,(dst+di)as usize);
                for (r,&old) in original.iter().enumerate() {
                    let r=r as u32;
                    let got=relative_write_word(&mut Cpu,old,si,di_word,r.checked_sub(src),r.checked_sub(dst),
                        original[(src+so)as usize],Some(original[(dst+di)as usize]));
                    assert_eq!(got,regs[r as usize]);
                }
            }}
        }}
    }

    #[test]
    fn integer_saturation_matches_native_and_widened_reference() {
        let edges=[0u32,1,32767,32768,65535,0x7fffffff,0x80000000,u32::MAX];
        for a in edges {for b in edges {
            assert_eq!(signed_add_sub_word(&mut Cpu,a,b,false,true),(a as i32).saturating_add(b as i32) as u32);
            assert_eq!(signed_add_sub_word(&mut Cpu,a,b,true,true),(a as i32).saturating_sub(b as i32) as u32);
            assert_eq!(signed_add_sub_word(&mut Cpu,a,b,false,false),a.wrapping_add(b));
            assert_eq!(signed_add_sub_word(&mut Cpu,a,b,true,false),a.wrapping_sub(b));
        }}
        let mut seed=0x6a09e667u32;
        for a in 0..=65535u32 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let b=seed&65535;let c=seed>>16;
            for signed in [false,true] {
                let convert=|x:u32|if signed {i64::from(x as i16)}else{i64::from(x)};
                let (x,y,z)=(convert(a),convert(b),convert(c));
                let (lo,hi)=if signed {(-32768,32767)}else{(0,65535)};
                for (op,expect) in [
                    (HalfSaturation::Add(signed),x+y),
                    (HalfSaturation::Sub(signed),x-y),
                    (HalfSaturation::Mad(signed),x*y+z),
                ] {
                    let actual=op.emit(&mut Cpu,a,b,Some(c));
                    assert_eq!(actual&65535,expect.clamp(lo,hi) as u32&65535);
                }
            }
            assert_eq!(HalfSaturation::Mul.emit(&mut Cpu,a,b,None),a.wrapping_mul(b).min(65535));
            assert_eq!(clamp_integer(&mut Cpu,seed,true,16),((seed as i32).clamp(-32768,32767)) as u32);
            assert_eq!(clamp_integer(&mut Cpu,seed,false,16),seed.min(65535));
        }
    }

    #[test]
    fn packed_integer_conversions_preserve_order_and_saturate() {
        let edges=[0u32,1,32767,32768,65535,65536,0x7fffffff,0x80000000,0xffff8000,0xffff7fff,u32::MAX];
        for a in edges {for b in edges {
            let signed=|x:u32|((x as i32).clamp(-32768,32767) as u32)&65535;
            let unsigned=|x:u32|x.min(65535);
            assert_eq!(pack_sat16(&mut Cpu,a,b,true),signed(a)|(signed(b)<<16));
            assert_eq!(pack_sat16(&mut Cpu,a,b,false),unsigned(a)|(unsigned(b)<<16));
        }}
    }

    #[test]
    fn packed_pixel_and_dot_recipes_match_reference() {
        let mut seed=0x6a09e667u32;
        for _ in 0..65536 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let a=seed;
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let b=seed;
            let d=a.rotate_left(11)^b;
            for bits in [8u32,16,32] {
                for (high,masked) in [(false,false),(true,false),(false,true)] {
                    if bits!=8&&(high||masked){continue;}
                    let mask=if bits==32{u32::MAX}else{(1u32<<bits)-1};
                    let mut sum=0u32;
                    for i in 0..32/bits {
                        let x=(a>>(i*bits))&mask;
                        let y=(b>>(i*bits))&mask;
                        if !masked||y!=0 {sum=sum.wrapping_add(x.abs_diff(y));}
                    }
                    let expected=d.wrapping_add(if high{sum<<16}else{sum});
                    assert_eq!(PixelRecipe::Sad{bits,high,masked}.emit(&mut Cpu,a,b,d),expected);
                }
            }
            let mut avg=0u32;
            for i in 0..4 {
                let shift=i*8;
                avg|=((((a>>shift)&255)+((b>>shift)&255)+((d>>shift)&1))/2)<<shift;
            }
            assert_eq!(PixelRecipe::AverageBytes.emit(&mut Cpu,a,b,d),avg);
            for bits in [4u32,8,16] {for signed in [false,true] {
                let field=|x:u32,i:u32| {
                    let n=(x>>(i*bits))&((1u32<<bits)-1);
                    if signed {(((n<<(32-bits))as i32)>>(32-bits)) as i64}else{i64::from(n)}
                };
                let mut sum=i64::from(d);
                for i in 0..32/bits {sum+=field(a,i)*field(b,i);}
                assert_eq!(PackedDot{bits,signed}.emit(&mut Cpu,a,b,d),sum as u32);
            }}
        }
    }

    #[test]
    fn directed_half_rounding_and_partial_mode_writes() {
        for old in 0..4u8 {
            for offset in 0..32u16 {for size in 1..=32-offset {
                for value in [0u32,1,2,3,u32::MAX,0xaaaaaaaa] {
                    let mask=if size==32{u32::MAX}else{((1u32<<size)-1)<<offset};
                    let word=(u32::from(old)<<2)&!mask | (value<<offset)&mask;
                    assert_eq!(merge_round16(Some(old),offset,size,Some(value)),Some((word>>2&3)as u8));
                }
            }}
        }
        let val=|h:u32| {
            let e=(h>>10)&31;let m=h&1023;
            if e==0 {(m as f32)*2f32.powi(-24)}else{((m|1024)as f32)*2f32.powi(e as i32-25)}
        };
        for h in 0..0x7bffu32 {
            let x=val(h);let next=val(h+1);
            let mid=(x+next)*0.5;
            for sign in [0u32,0x80000000] {
                let exact=x.to_bits()|sign;
                let mid=mid.to_bits()|sign;
                let hs=sign>>16;
                assert_eq!(narrow_f32_directed(&mut Cpu,exact,true),h|hs);
                assert_eq!(narrow_f32_directed(&mut Cpu,exact,false),h|hs);
                assert_eq!(narrow_f32_directed(&mut Cpu,mid,true),(if sign==0{h+1}else{h})|hs);
                assert_eq!(narrow_f32_directed(&mut Cpu,mid,false),(if sign==0{h}else{h+1})|hs);
            }
        }
        for (x,up,down) in [(0x00000001,1,0),(0x80000001,0x8000,0x8001),
            (0x7f7fffff,0x7c00,0x7bff),(0xff7fffff,0xfbff,0xfc00),
            (0x7f800000,0x7c00,0x7c00),(0xff800000,0xfc00,0xfc00)] {
            assert_eq!(narrow_f32_directed(&mut Cpu,x,true),up);
            assert_eq!(narrow_f32_directed(&mut Cpu,x,false),down);
        }
    }

    #[test]
    fn half_div_fixup_preserves_special_values_and_payloads() {
        let edge=[0,0x8000,1,0x8001,0x3c00,0xbc00,0x7bff,0xfbff,0x7c00,0xfc00,0x7c01,0xfc02,0x7e55,0xfeaa];
        let oracle=|q:u32,d:u32,n:u32| {
            let (da,na)=(d&0x7fff,n&0x7fff);
            let sign=(d^n)&0x8000;
            if na>0x7c00 {n|0x200}
            else if da>0x7c00 {d|0x200}
            else if (da==0&&na==0)||(da==0x7c00&&na==0x7c00) {0xfe00}
            else if da==0||na==0x7c00 {sign|0x7c00}
            else if da==0x7c00||na==0 {sign}
            else {sign|(q&0x7fff)}
        };
        for q in edge {for d in edge {for n in edge {
            assert_eq!(div_fixup_bits(&mut Cpu,q,d,n,true),oracle(q,d,n));
        }}}
        for x in 0..=65535u32 {
            assert_eq!(div_fixup_bits(&mut Cpu,x,0x3c00,0xbc00,true),oracle(x,0x3c00,0xbc00));
            assert_eq!(div_fixup_bits(&mut Cpu,0x3c00,x,0xbc00,true),oracle(0x3c00,x,0xbc00));
            assert_eq!(div_fixup_bits(&mut Cpu,0x3c00,0xbc00,x,true),oracle(0x3c00,0xbc00,x));
        }
    }

    #[test]
    fn quad_sad_windows_match_independent_byte_reference() {
        let mut seed=0x6a09e667u32;
        for _ in 0..16384 {
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let lo=seed;
            seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let hi=seed;
            let reference=lo.rotate_left(9)^hi;
            let accumulator=hi.rotate_left(13);
            let bytes=((u64::from(hi)<<32)|u64::from(lo)).to_le_bytes();
            for i in 0..4 {for masked in [false,true] {
                let expected=bytes[i..i+4].iter().zip(reference.to_le_bytes()).fold(accumulator,|sum,(&x,y)|{
                    sum.wrapping_add(if masked&&y==0 {0}else{u32::from(x.abs_diff(y))})
                });
                assert_eq!(quad_sad_word(&mut Cpu,lo,hi,reference,accumulator,i as u32,masked),expected);
            }}
        }
    }

    #[test]
    fn byte_align_all_guest_offsets() {
        let (recipe,_)=IntegerRecipe::decode(Operation::VAlignbyteB32).unwrap();
        for a in [0,1,0x01234567,u32::MAX] {for b in [0,1,0x89abcdef,u32::MAX] {
            for n in 0..=255u32 {
                let concat=(u64::from(a)<<32)|u64::from(b);
                assert_eq!(recipe.emit(&mut Cpu,a,b,Some(n)),(concat>>((n&3)*8)) as u32);
            }
        }}
    }

    #[test]
    fn operations_outside_word_local_recipe() {
        for name in ["s_addc_u32","s_cselect_b32","s_mov_b64","s_and_saveexec_b64","s_barrier","v_add_u32"] {
            assert!(Scalar32Op::decode(Operation::from_mnemonic(name)).is_none());
        }
    }
}
