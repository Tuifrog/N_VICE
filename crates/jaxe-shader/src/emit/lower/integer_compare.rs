impl<'a> Lower<'a> {
    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let opcode = inst.machine.operation();
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        if let Some((op,reverse))=vector32_recipe(opcode) {
            // Resolve in original operand order, including SDWA/DPP handling.
            // Reverse only the already-resolved words for REV opcodes.
            let a=s(self,0)?;
            let b=if op.unary() {None} else {Some(s(self,1)?)};
            let (a,b)=if reverse {(b.expect("reverse binary"),Some(a))} else {(a,b)};
            let (r,_)=op.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,false);
            return Ok(r);
        }
        if let Some((recipe,arity))=IntegerRecipe::decode(opcode) {
            let a=s(self,0)?;
            let b=s(self,1)?;
            let d=if arity==3 {Some(s(self,2)?)}else{None};
            return Ok(recipe.emit(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,d));
        }
        if let Some(recipe)=PixelRecipe::decode(opcode) {
            let Fields::Valu(v)=&inst.fields else {unreachable!()};
            if v.clamp||v.omod!=0||v.opsel!=0||v.abs!=0||v.neg!=0||v.sdwa.is_some()||v.dpp.is_some() {
                return Err("modifiers on packed pixel integer operation");
            }
            let (a,b,d)=(s(self,0)?,s(self,1)?,s(self,2)?);
            return Ok(recipe.emit(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,d));
        }
        if let Some(recipe)=PackedDot::decode(opcode) {
            let Fields::Valu(v)=&inst.fields else {unreachable!()};
            let implicit=opcode==Operation::VDot4cI32I8;
            let expected_hi=if implicit {0}else{7};
            if v.omod!=0||v.opsel!=0||v.opsel_hi!=expected_hi||v.abs!=0||v.neg!=0||v.neg_hi!=0
                ||v.sdwa.is_some()||v.dpp.is_some() {
                return Err("modifiers on a packed integer dot product");
            }
            let (a,b)=(s(self,0)?,s(self,1)?);
            let d=if implicit {
                let Some(Operand::Vector{reg,..})=v.dst else{return Err("a dot accumulator");};
                self.i32_of(inst.read(Reg::V(reg)).ok_or("an unread dot accumulator")?)?
            }else{s(self,2)?};
            return Ok(if v.clamp {
                self.packed_dot_saturated(recipe,a,b,d)
            }else{recipe.emit(&mut Scalar32Dxil{module:&mut self.s.m,block:c},a,b,d)});
        }
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match opcode {
            Operation::VBfeU32 | Operation::VBfeI32 => {
                let (a, off, w) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let w = m31(self, w);
                self.bfe(a, off, w, opcode == Operation::VBfeI32)
            }
            Operation::VMulHiU32 | Operation::VMulHiI32
            | Operation::VMulHiU32U24 | Operation::VMulHiI32I24 => {
                let (mut a,mut b)=(s(self,0)?,s(self,1)?);
                let signed=matches!(opcode,Operation::VMulHiI32|Operation::VMulHiI32I24);
                if matches!(opcode,Operation::VMulHiU32U24|Operation::VMulHiI32I24) {
                    let sh=self.s.m.i32(8);
                    a=self.s.m.bin(c,Bin::Shl,a,sh);
                    b=self.s.m.bin(c,Bin::Shl,b,sh);
                    let shift=if signed{Bin::AShr}else{Bin::LShr};
                    a=self.s.m.bin(c,shift,a,sh);
                    b=self.s.m.bin(c,shift,b,sh);
                }
                self.mul_hi(a,b,signed)
            }
            Operation::VBfrevB32 => {
                let a = s(self, 0)?;
                BitIntrinsic::Reverse.emit(self,a)
            }
            Operation::VBcntU32B32 => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n=BitIntrinsic::Count.emit(self,a);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            Operation::VPermB32 => {
                let Fields::Valu(v)=&inst.fields else {unreachable!()};
                let constant=match v.src.get(2) {
                    Some(&Operand::Literal(x))=>Some(x),
                    Some(&Operand::Const(k))=>Some(crate::resource::inline(k).ok_or(name)?),
                    _=>None,
                };
                let (a,b)=(s(self,0)?,s(self,1)?);
                let selector=match constant {
                    Some(value)=>Ok(value),
                    None=>Err(s(self,2)?),
                };
                permute_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},a,b,selector)
            }
            Operation::VCvtPkU8F32 => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let bits=self.as_int(f);
                let x=round_f32_byte(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits);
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
            Operation::VFfblB32 => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                BitIntrinsic::FirstLow.emit(self,a)
            }
            Operation::VMbcntLoU32B32 | Operation::VMbcntHiU32B32 => {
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
                let mask=lane_prefix_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},lane,opcode==Operation::VMbcntHiU32B32);
                let x=self.s.m.bin(c,Bin::And,a,mask);
                let n=BitIntrinsic::Count.emit(self,x);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, comparison: Comparison) -> Result<(), Why> {
        let Comparison { relation: op, ty, .. } = comparison;
        let c = self.cur;
        let r = match ty {
            CompareType::F32 | CompareType::F16 if op == Relation::Class => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == CompareType::F16;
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
                float_class_test(&mut Scalar32Dxil {module:&mut self.s.m,block:c},x,mask,f16)
            }
            CompareType::F32 | CompareType::F16 => {
                // Always false or true, NaNs included: constants, as for the
                // integer compares. As `fcmp false`/`fcmp true`, which DXC
                // never emits, WARP removes its device at the first dispatch.
                if op == Relation::F || op == Relation::Tru {
                    self.lane(inst, Some(op == Relation::Tru));
                    return Ok(());
                }
                let half=ty==CompareType::F16;
                let preserve=self.float_mode.field(if half{6}else{4},1)
                    .ok_or("unknown floating comparison denormal mode")?!=0;
                let (a,b)=if half {
                    let Fields::Valu(v)=&inst.fields else {unreachable!()};
                    let (a,b)=(self.half_src(inst,0)?,self.half_src(inst,1)?);
                    let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                    (float_sign_word(&mut e,a,0x8000,v.abs&1!=0,v.neg&1!=0),
                     float_sign_word(&mut e,b,0x8000,v.abs&2!=0,v.neg&2!=0))
                }else{
                    let (a,b)=(self.fsrc(inst,0)?,self.fsrc(inst,1)?);
                    (self.as_int(a),self.as_int(b))
                };
                float_word_compare(&mut Scalar32Dxil{module:&mut self.s.m,block:c},op,a,b,half,!preserve)
                    .ok_or("a floating comparison")?
            }
            CompareType::F64 => {
                if matches!(op,Relation::F|Relation::Tru) {
                    self.lane(inst,Some(op==Relation::Tru));
                    return Ok(());
                }
                let a=self.f64_pair(inst,0)?;
                if op==Relation::Class {
                    // CLASS tests the input encoding (including denormals),
                    // not an arithmetic result or a flushed host double.
                    let mask=self.src(inst,1)?;
                    let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                    let class=float64_class(&mut e,a.0,a.1);
                    let bit=e.bin(Bin::LShr,mask,class);
                    let one=e.word(1);let zero=e.word(0);
                    let bit=e.bin(Bin::And,bit,one);
                    e.cmp(pred::NE,bit,zero)
                }else{
                    let b=self.f64_pair(inst,1)?;
                    let preserve=self.float_mode.field(6,1)
                        .ok_or("unknown FP64 comparison denormal mode")?!=0;
                    float64_compare(&mut Scalar32Dxil{module:&mut self.s.m,block:c},op,a,b,!preserve)
                        .ok_or("a binary64 comparison")?
                }
            }
            CompareType::U64 | CompareType::I64 => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let signed = ty == CompareType::I64;
                let p=integer_predicate(op,signed).ok_or("a 64-bit compare")?;
                self.s.m.cmp(c, p, a, b)
            }
            CompareType::U32 | CompareType::I32 | CompareType::U16 | CompareType::I16 => {
                let (a, b) = if matches!(ty, CompareType::I16 | CompareType::U16) {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == CompareType::I16 {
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
                let signed = ty == CompareType::I32 || ty == CompareType::I16;
                if matches!(op,Relation::F|Relation::T) {
                    self.lane(inst,Some(op==Relation::T));
                    return Ok(());
                }
                let p=integer_predicate(op,signed).ok_or("an integer compare")?;
                self.s.m.cmp(c, p, a, b)
            }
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
        let code = if inst.machine.operation().writes_exec_compare() {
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
fn vector32_recipe(opcode:Operation)->Option<(Scalar32Op,bool)> {
    use Scalar32Op::*;
    Some(match opcode {
        Operation::VAndB32=>(Logic(MaskLogic::And),false),
        Operation::VOrB32=>(Logic(MaskLogic::Or),false),
        Operation::VXorB32=>(Logic(MaskLogic::Xor),false),
        Operation::VXnorB32=>(Logic(MaskLogic::Xnor),false),
        Operation::VNotB32=>(Not,false),
        Operation::VAddNcU32=>(Add(false),false),
        Operation::VSubNcU32=>(Sub(false),false),
        Operation::VSubrevNcU32=>(Sub(false),true),
        Operation::VMulLoU32|Operation::VMulLoI32=>(Mul,false),
        Operation::VLshlrevB32=>(Shift(Bin::Shl),true),
        Operation::VLshrrevB32=>(Shift(Bin::LShr),true),
        Operation::VAshrrevI32=>(Shift(Bin::AShr),true),
        Operation::VMinU32=>(MinMax(pred::IULT),false),
        Operation::VMaxU32=>(MinMax(pred::IUGT),false),
        Operation::VMinI32=>(MinMax(pred::SLT),false),
        Operation::VMaxI32=>(MinMax(pred::SGT),false),
        _=>return None,
    })
}
