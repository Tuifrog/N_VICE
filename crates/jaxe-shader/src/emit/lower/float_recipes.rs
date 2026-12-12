// Production NTE2 floating-point arithmetic recipes. These preserve the
// exact existing DXIL primitive choices, including non-fused MAD and the
// signed-zero/NaN policy of MIN/MAX. Division fixup, cube and conversions
// have separate lowering because they also manipulate integer flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Float32Op {
    Add, Sub, SubRev, Mul, LegacyMul, Min, Max, Fma, Mad, LegacyMad,
    Min3, Max3, Med3, Reciprocal, Unary(u32), Fract, Trig(bool),
}

impl Float32Op {
    fn decode(op: Operation) -> Option<(Self, usize, bool)> {
        use Float32Op::*;
        Some(match op {
            Operation::VAddF32 => (Add,2,false),
            Operation::VSubF32 => (Sub,2,false),
            Operation::VSubrevF32 => (SubRev,2,false),
            Operation::VMulF32 => (Mul,2,false),
            Operation::VMulLegacyF32 => (LegacyMul,2,false),
            Operation::VMaxF32 => (Max,2,false),
            Operation::VMinF32 => (Min,2,false),
            Operation::VFmaF32 | Operation::VFmaakF32 | Operation::VFmamkF32 => (Fma,3,false),
            Operation::VFmacF32 => (Fma,2,true),
            Operation::VMacF32 => (Mad,2,true),
            Operation::VMacLegacyF32 => (LegacyMad,2,true),
            Operation::VMadF32 | Operation::VMadakF32 | Operation::VMadmkF32 => (Mad,3,false),
            Operation::VMadLegacyF32 => (LegacyMad,3,false),
            Operation::VMax3F32 => (Max3,3,false),
            Operation::VMin3F32 => (Min3,3,false),
            Operation::VMed3F32 => (Med3,3,false),
            Operation::VRcpF32 | Operation::VRcpIflagF32 => (Reciprocal,1,false),
            Operation::VRsqF32 => (Unary(25),1,false),
            Operation::VSqrtF32 => (Unary(24),1,false),
            Operation::VLogF32 => (Unary(23),1,false),
            Operation::VExpF32 => (Unary(21),1,false),
            Operation::VFractF32 => (Fract,1,false),
            Operation::VTruncF32 => (Unary(29),1,false),
            Operation::VFloorF32 => (Unary(27),1,false),
            Operation::VCeilF32 => (Unary(28),1,false),
            Operation::VRndneF32 => (Unary(26),1,false),
            Operation::VSinF32 => (Trig(false),1,false),
            Operation::VCosF32 => (Trig(true),1,false),
            _ => return None,
        })
    }

    fn emit<E: Float32Emitter>(self, e: &mut E, a: E::Float, b: Option<E::Float>, c: Option<E::Float>) -> E::Float {
        use Float32Op::*;
        let b = || b.expect("binary floating operand");
        let c = || c.expect("ternary floating operand");
        match self {
            Add => e.bin(Bin::Add,a,b()),
            Sub => e.bin(Bin::Sub,a,b()),
            SubRev => e.bin(Bin::Sub,b(),a),
            Mul => e.bin(Bin::Mul,a,b()),
            LegacyMul => e.legacy_mul(a,b()),
            Min => e.min_max(false,a,b()),
            Max => e.min_max(true,a,b()),
            Fma => e.fmad(a,b(),c()),
            Mad | LegacyMad => {
                let m = if self == LegacyMad { e.legacy_mul(a,b()) } else { e.bin(Bin::Mul,a,b()) };
                e.bin(Bin::Add,m,c())
            }
            Min3 | Max3 => {
                let max = self == Max3;
                let t = e.min_max(max,a,b());
                e.min_max(max,t,c())
            }
            Med3 => e.med3(a,b(),c()),
            Reciprocal => { let one=e.one(); e.bin(Bin::SDiv,one,a) }
            Unary(op) => e.unary(op,a),
            Fract => e.fract(a),
            Trig(cosine) => e.trig(a,cosine),
        }
    }
}

trait Float32Emitter {
    type Float: Copy;
    fn one(&mut self) -> Self::Float;
    fn bin(&mut self, op: Bin, a: Self::Float, b: Self::Float) -> Self::Float;
    fn legacy_mul(&mut self, a: Self::Float, b: Self::Float) -> Self::Float;
    fn min_max(&mut self, max: bool, a: Self::Float, b: Self::Float) -> Self::Float;
    fn fmad(&mut self, a: Self::Float, b: Self::Float, c: Self::Float) -> Self::Float;
    fn med3(&mut self, a: Self::Float, b: Self::Float, c: Self::Float) -> Self::Float;
    fn unary(&mut self, op: u32, a: Self::Float) -> Self::Float;
    fn fract(&mut self, a: Self::Float) -> Self::Float;
    fn trig(&mut self, a: Self::Float, cosine: bool) -> Self::Float;
}

struct Float32Dxil<'l,'p,'i> {
    lower: &'l mut Lower<'p>,
    inst: &'i Inst,
}
impl Float32Emitter for Float32Dxil<'_,'_,'_> {
    type Float=V;
    fn one(&mut self)->V { self.lower.s.m.f32(1.0f32.to_bits()) }
    fn bin(&mut self,op:Bin,a:V,b:V)->V { self.lower.s.m.bin(self.lower.cur,op,a,b) }
    fn legacy_mul(&mut self,a:V,b:V)->V { self.lower.legacy_mul(self.inst,a,b) }
    fn min_max(&mut self,max:bool,a:V,b:V)->V { self.lower.max_min(max,a,b) }
    fn fmad(&mut self,a:V,b:V,c:V)->V { self.lower.fmad(a,b,c) }
    fn med3(&mut self,a:V,b:V,c:V)->V { self.lower.med3(a,b,c) }
    fn unary(&mut self,op:u32,a:V)->V { self.lower.unary(op,a) }
    fn fract(&mut self,a:V)->V { self.lower.fract(a,1.0,f32::from_bits(0x3f7f_ffff)) }
    fn trig(&mut self,a:V,cosine:bool)->V { self.lower.trig_turns(a,cosine) }
}

#[cfg(test)]
mod nte2_float_recipe_tests {
    use super::*;
    // Symbolic execution tests check the emitted operation tree, not a
    // claim of IEEE or hardware equivalence for DXIL intrinsics.
    #[derive(Clone, Debug, PartialEq)]
    enum Expr {
        Input(u8), One, Binary(Bin,usize,usize), Legacy(usize,usize),
        MinMax(bool,usize,usize), Fma(usize,usize,usize), Med3(usize,usize,usize),
        Unary(u32,usize), Fract(usize), Trig(usize,bool),
    }
    struct Trace(Vec<Expr>);
    impl Trace {
        fn new()->Self { Self(vec![Expr::Input(0),Expr::Input(1),Expr::Input(2)]) }
        fn node(&mut self,e:Expr)->usize { let id=self.0.len(); self.0.push(e); id }
    }
    impl Float32Emitter for Trace {
        type Float=usize;
        fn one(&mut self)->usize { self.node(Expr::One) }
        fn bin(&mut self,op:Bin,a:usize,b:usize)->usize { self.node(Expr::Binary(op,a,b)) }
        fn legacy_mul(&mut self,a:usize,b:usize)->usize { self.node(Expr::Legacy(a,b)) }
        fn min_max(&mut self,max:bool,a:usize,b:usize)->usize { self.node(Expr::MinMax(max,a,b)) }
        fn fmad(&mut self,a:usize,b:usize,c:usize)->usize { self.node(Expr::Fma(a,b,c)) }
        fn med3(&mut self,a:usize,b:usize,c:usize)->usize { self.node(Expr::Med3(a,b,c)) }
        fn unary(&mut self,op:u32,a:usize)->usize { self.node(Expr::Unary(op,a)) }
        fn fract(&mut self,a:usize)->usize { self.node(Expr::Fract(a)) }
        fn trig(&mut self,a:usize,cosine:bool)->usize { self.node(Expr::Trig(a,cosine)) }
    }
    #[test]
    fn preserves_fused_unfused_and_reversed_operations() {
        for (opcode,expected) in [
            (Operation::VSubrevF32,vec![Expr::Binary(Bin::Sub,1,0)]),
            (Operation::VFmaF32,vec![Expr::Fma(0,1,2)]),
            (Operation::VMadF32,vec![Expr::Binary(Bin::Mul,0,1),Expr::Binary(Bin::Add,3,2)]),
            (Operation::VMadLegacyF32,vec![Expr::Legacy(0,1),Expr::Binary(Bin::Add,3,2)]),
            (Operation::VMax3F32,vec![Expr::MinMax(true,0,1),Expr::MinMax(true,3,2)]),
            (Operation::VFractF32,vec![Expr::Fract(0)]),
        ] {
            let (op,_,_)=Float32Op::decode(opcode).unwrap();
            let mut trace=Trace::new();
            let result=op.emit(&mut trace,0,Some(1),Some(2));
            assert_eq!(&trace.0[3..],expected.as_slice());
            assert_eq!(result,trace.0.len()-1);
        }
        assert_eq!(Float32Op::decode(Operation::VFmacF32),Some((Float32Op::Fma,2,true)));
        assert_eq!(Float32Op::decode(Operation::VDivScaleF32),None);
    }
}


/// Bit-exact floating-point special cases. These recipes deliberately use
/// integer operations so the driver cannot discard NaNs or signed zeros
/// under its floating-point optimization policy.
fn div_fixup_word<E: Scalar32Emitter>(e: &mut E, qi: E::Word, di: E::Word, ni: E::Word) -> E::Word {
    let ksign=e.word(0x8000_0000);
    let kabs=e.word(0x7fff_ffff);
    let kinf=e.word(0x7f80_0000);
    let quiet=e.word(0x0040_0000);
    let invalid_nan=e.word(0xffc0_0000);
    let zero=e.word(0);
    let sign=e.bin(Bin::Xor,ni,di);
    let sign=e.bin(Bin::And,sign,ksign);
    let qa=e.bin(Bin::And,qi,kabs);
    let da=e.bin(Bin::And,di,kabs);
    let na=e.bin(Bin::And,ni,kabs);
    let q_nan=e.cmp(pred::IUGT,qa,kinf);
    let d_nan=e.cmp(pred::IUGT,da,kinf);
    let n_nan=e.cmp(pred::IUGT,na,kinf);
    let d_inf=e.cmp(pred::EQ,da,kinf);
    let n_inf=e.cmp(pred::EQ,na,kinf);
    let d_zero=e.cmp(pred::EQ,da,zero);
    let n_zero=e.cmp(pred::EQ,na,zero);
    let both_inf=e.and_condition(n_inf,d_inf);
    let both_zero=e.and_condition(n_zero,d_zero);
    let invalid=e.or_condition(both_inf,both_zero);
    let make_inf=e.or_condition(n_inf,d_zero);
    let make_zero=e.or_condition(d_inf,n_zero);
    let signed_q=e.bin(Bin::Or,sign,qa);
    let signed_inf=e.bin(Bin::Or,sign,kinf);
    let n_qnan=e.bin(Bin::Or,ni,quiet);
    let d_qnan=e.bin(Bin::Or,di,quiet);
    // Keep the hardware priority: numerator NaN, denominator NaN,
    // invalid division, infinity, zero, quotient NaN, signed quotient.
    let r=e.select(q_nan,signed_inf,signed_q);
    let r=e.select(make_zero,sign,r);
    let r=e.select(make_inf,signed_inf,r);
    let r=e.select(invalid,invalid_nan,r);
    let r=e.select(d_nan,d_qnan,r);
    e.select(n_nan,n_qnan,r)
}

fn float_exponent<E: Scalar32Emitter>(e:&mut E, x:E::Word)->E::Word {
    let shift=e.word(23);
    let mask=e.word(255);
    let x=e.bin(Bin::LShr,x,shift);
    e.bin(Bin::And,x,mask)
}

/// DIV_SCALE returns independent up/down predicates, its carry flag and
/// the zero-input override. Keep arithmetic scaling in the float backend.
fn div_scale_flags<E:Scalar32Emitter>(e:&mut E,ai:E::Word,di:E::Word,ni:E::Word)
    -> (E::Condition,E::Condition,E::Condition,E::Condition)
{
    let ne=float_exponent(e,ni);
    let de=float_exponent(e,di);
    let mask=e.word(0x7fff_ffff);
    let na=e.bin(Bin::And,ni,mask);
    let da=e.bin(Bin::And,di,mask);
    let zero=e.word(0);
    let nz=e.cmp(pred::EQ,na,zero);
    let dz=e.cmp(pred::EQ,da,zero);
    let any_zero=e.or_condition(nz,dz);
    let k255=e.word(255);
    let sn=e.cmp(pred::EQ,ne,k255);
    let sd=e.cmp(pred::EQ,de,k255);
    let special=e.or_condition(sn,sd);
    let special=e.or_condition(special,any_zero);
    let is_den=e.cmp(pred::EQ,ai,di);
    let diff=e.bin(Bin::Sub,de,ne);
    let k23=e.word(23);let k232=e.word(232);let k96=e.word(96);
    let dt=e.cmp(pred::IULE,de,k23);
    let dh=e.cmp(pred::IUGE,de,k232);
    let nt=e.cmp(pred::IULE,ne,k23);
    let nh=e.cmp(pred::IUGE,ne,k232);
    let gap=e.cmp(pred::SGE,diff,k96);
    let not_dh=e.not_condition(dh);
    let gap=e.and_condition(gap,not_dh);
    let nt=e.or_condition(nt,gap);
    let up_raw=e.select_condition(is_den,dt,nt);
    let down_raw=e.select_condition(is_den,dh,nh);
    let valid=e.not_condition(special);
    let up=e.and_condition(up_raw,valid);
    let down=e.and_condition(down_raw,valid);
    let xt=e.xor_condition(dt,nt);
    let xh=e.xor_condition(dh,nh);
    let uncancelled=e.or_condition(xt,xh);
    let flag=e.select_condition(is_den,uncancelled,up_raw);
    let flag=e.and_condition(flag,valid);
    (up,down,flag,any_zero)
}

/// AMD's ten IEEE class bits, common to FP16 and FP32. The selected
/// class number is always 0..9 and cannot produce an invalid shift.
fn float_class_word<E:Scalar32Emitter>(e:&mut E,x:E::Word,f16:bool)->E::Word {
    let (exp_sh,sign_sh,exp_mask,mant_mask,quiet_bit)=if f16 {
        (10,15,31,0x03ff,0x0200)
    } else {(23,31,255,0x007f_ffff,0x0040_0000)};
    let exp_sh=e.word(exp_sh);let sign_sh=e.word(sign_sh);
    let exp_mask=e.word(exp_mask);let mant_mask=e.word(mant_mask);
    let quiet_bit=e.word(quiet_bit);
    let exp=e.bin(Bin::LShr,x,exp_sh);
    let exp=e.bin(Bin::And,exp,exp_mask);
    let mant=e.bin(Bin::And,x,mant_mask);
    let neg=e.bin(Bin::LShr,x,sign_sh);
    let zero=e.word(0);
    let e0=e.cmp(pred::EQ,exp,zero);
    let emax=e.cmp(pred::EQ,exp,exp_mask);
    let m0=e.cmp(pred::EQ,mant,zero);
    let q=e.bin(Bin::And,x,quiet_bit);
    let q=e.cmp(pred::NE,q,zero);
    let normal=e.word(8);let inf=e.word(9);
    let zclass=e.word(6);let denorm=e.word(7);
    let t=e.select(m0,zclass,denorm);
    let t=e.select(e0,t,normal);
    let t=e.select(emax,inf,t);
    let eleven=e.word(11);
    let mirrored=e.bin(Bin::Sub,eleven,t);
    let is_neg=e.cmp(pred::NE,neg,zero);
    let t=e.select(is_neg,mirrored,t);
    let one=e.word(1);
    let nan_class=e.select(q,one,zero);
    let nonzero_m=e.not_condition(m0);
    let nan=e.and_condition(nonzero_m,emax);
    e.select(nan,nan_class,t)
}

fn float_class_test<E:Scalar32Emitter>(e:&mut E,x:E::Word,mask:E::Word,f16:bool)->E::Condition {
    let class=float_class_word(e,x,f16);
    let bit=e.bin(Bin::LShr,mask,class);
    let one=e.word(1);let zero=e.word(0);
    let bit=e.bin(Bin::And,bit,one);
    e.cmp(pred::NE,bit,zero)
}
