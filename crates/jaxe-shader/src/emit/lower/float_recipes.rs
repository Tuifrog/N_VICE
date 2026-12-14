// Production NTE2 floating-point arithmetic recipes. These preserve the
// exact existing DXIL primitive choices, including non-fused MAD and the
// signed-zero/NaN policy of MIN/MAX. Complex division and cube-map
// operations use additional shared recipes below.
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
    div_fixup_bits(e,qi,di,ni,false)
}

fn div_fixup_bits<E:Scalar32Emitter>(e:&mut E,qi:E::Word,di:E::Word,ni:E::Word,half:bool)->E::Word {
    let (sign,abs,inf,quiet,invalid)=if half {
        (0x8000,0x7fff,0x7c00,0x0200,0xfe00)
    }else{(0x80000000,0x7fffffff,0x7f800000,0x00400000,0xffc00000)};
    let ksign=e.word(sign);
    let kabs=e.word(abs);
    let kinf=e.word(inf);
    let quiet=e.word(quiet);
    let invalid_nan=e.word(invalid);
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
    let r=if half {signed_q}else{e.select(q_nan,signed_inf,signed_q)};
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


/// Classify binary64 without DXIL double arithmetic. The high word contains
/// sign/exponent and the top 20 fraction bits; the low word matters for
/// both denormals and NaN payloads.
fn float64_class<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word)->E::Word {
    let zero=e.word(0); let one=e.word(1);
    let sign=e.word(0x80000000); let exp_mask=e.word(0x7ff00000);
    let frac_mask=e.word(0x000fffff); let quiet=e.word(0x00080000);
    let exp=e.bin(Bin::And,hi,exp_mask);
    let frac=e.bin(Bin::And,hi,frac_mask);
    let frac=e.bin(Bin::Or,frac,lo);
    let e0=e.cmp(pred::EQ,exp,zero);
    let emax=e.cmp(pred::EQ,exp,exp_mask);
    let f0=e.cmp(pred::EQ,frac,zero);
    let q=e.bin(Bin::And,hi,quiet);
    let q=e.cmp(pred::NE,q,zero);
    let neg=e.bin(Bin::And,hi,sign);
    let neg=e.cmp(pred::NE,neg,zero);
    let normal=e.word(8); let inf=e.word(9);
    let zclass=e.word(6); let denorm=e.word(7);
    let t=e.select(f0,zclass,denorm);
    let t=e.select(e0,t,normal);
    let t=e.select(emax,inf,t);
    let eleven=e.word(11); let mirrored=e.bin(Bin::Sub,eleven,t);
    let t=e.select(neg,mirrored,t);
    let nanclass=e.select(q,one,zero);
    let not_f0=e.not_condition(f0);
    let nan=e.and_condition(emax,not_f0);
    return e.select(nan,nanclass,t);
}

/// Canonicalize both signed zeros, and optionally flush input denormals.
/// The result is an unsigned lexicographic key that orders all non-NaN
/// binary64 values. NaN is carried separately, never compared as a number.
fn float64_key<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,flush:bool)
    ->(E::Word,E::Word,E::Condition) {
    let zero=e.word(0); let sign=e.word(0x80000000);
    let abs=e.word(0x7fffffff); let inf=e.word(0x7ff00000);
    let mag=e.bin(Bin::And,hi,abs);
    let above=e.cmp(pred::IUGT,mag,inf);
    let at_inf=e.cmp(pred::EQ,mag,inf);
    let low_nonzero=e.cmp(pred::NE,lo,zero);
    let payload=e.and_condition(at_inf,low_nonzero);
    let nan=e.or_condition(above,payload);
    let is_zero=e.bin(Bin::Or,mag,lo);
    let is_zero=e.cmp(pred::EQ,is_zero,zero);
    let clear=if flush {
        let min_normal=e.word(0x00100000);
        e.cmp(pred::IULT,mag,min_normal)
    }else{is_zero};
    let lo=e.select(clear,zero,lo); let hi=e.select(clear,zero,hi);
    let negative=e.bin(Bin::And,hi,sign);
    let negative=e.cmp(pred::NE,negative,zero);
    let ones=e.word(u32::MAX);
    let xor_lo=e.select(negative,ones,zero);
    let xor_hi=e.select(negative,ones,sign);
    let lo=e.bin(Bin::Xor,lo,xor_lo);
    let hi=e.bin(Bin::Xor,hi,xor_hi);
    return (lo,hi,nan);
}

/// IEEE ordered/unordered predicates, implemented in 32-bit words so that
/// neither DXIL doubles nor native int64 support is required.
fn float64_compare<E:Scalar32Emitter>(e:&mut E,relation:Relation,
    a:(E::Word,E::Word),b:(E::Word,E::Word),flush:bool)->Option<E::Condition> {
    let (al,ah,an)=float64_key(e,a.0,a.1,flush);
    let (bl,bh,bn)=float64_key(e,b.0,b.1,flush);
    let unordered=e.or_condition(an,bn);
    let heq=e.cmp(pred::EQ,ah,bh); let leq=e.cmp(pred::EQ,al,bl);
    let eq=e.and_condition(heq,leq);
    let hlt=e.cmp(pred::IULT,ah,bh); let llt=e.cmp(pred::IULT,al,bl);
    let lt=e.and_condition(heq,llt); let lt=e.or_condition(hlt,lt);
    float_compare_relation(e,relation,unordered,eq,lt)
}

fn float_compare_relation<E:Scalar32Emitter>(e:&mut E,relation:Relation,unordered:E::Condition,
    eq:E::Condition,lt:E::Condition)->Option<E::Condition> {
    let ordered=e.not_condition(unordered);
    let le=e.or_condition(lt,eq);
    let gt=e.not_condition(le); let ge=e.not_condition(lt);
    let ne=e.not_condition(eq);
    let oe=e.and_condition(ordered,eq);
    let olt=e.and_condition(ordered,lt); let ole=e.and_condition(ordered,le);
    let ogt=e.and_condition(ordered,gt); let oge=e.and_condition(ordered,ge);
    let one=e.and_condition(ordered,ne);
    let r=match relation {
        Relation::F=>e.and_condition(ordered,unordered),
        Relation::Tru=>e.or_condition(ordered,unordered),
        Relation::Lt=>olt, Relation::Eq=>oe, Relation::Le=>ole,
        Relation::Gt=>ogt, Relation::Lg=>one, Relation::Ge=>oge,
        Relation::O=>ordered, Relation::U=>unordered,
        Relation::Nge=>e.not_condition(oge), Relation::Nlg=>e.not_condition(one),
        Relation::Ngt=>e.not_condition(ogt), Relation::Nle=>e.not_condition(ole),
        Relation::Neq=>e.not_condition(oe), Relation::Nlt=>e.not_condition(olt),
        _=>return None,
    };
    return Some(r);
}


/// Order binary16/32 encodings without depending on host fast-math,
/// hardware denormal flushing or host conversion of NaN payloads.
fn float_word_compare<E:Scalar32Emitter>(e:&mut E,relation:Relation,
    a:E::Word,b:E::Word,half:bool,flush:bool)->Option<E::Condition> {
    let (sign,abs,inf,min_normal,ones)=if half{(0x8000,0x7fff,0x7c00,0x400,0xffff)}
        else{(0x80000000,0x7fffffff,0x7f800000,0x800000,u32::MAX)};
    let key=|e:&mut E,x:E::Word| {
        let zero=e.word(0);let sign=e.word(sign);let abs=e.word(abs);let inf=e.word(inf);
        let mag=e.bin(Bin::And,x,abs);let nan=e.cmp(pred::IUGT,mag,inf);
        let clear=if flush {let min=e.word(min_normal);e.cmp(pred::IULT,mag,min)}
            else{e.cmp(pred::EQ,mag,zero)};
        let x=e.select(clear,zero,x);let neg=e.bin(Bin::And,x,sign);let neg=e.cmp(pred::NE,neg,zero);
        let ones=e.word(ones);let flip=e.select(neg,ones,sign);
        (e.bin(Bin::Xor,x,flip),nan)
    };
    let (a,an)=key(e,a);let (b,bn)=key(e,b);
    let unordered=e.or_condition(an,bn);let eq=e.cmp(pred::EQ,a,b);let lt=e.cmp(pred::IULT,a,b);
    float_compare_relation(e,relation,unordered,eq,lt)
}

/// Cube-map coordinate operations have a fixed tie order: Z, then Y, then X.
/// Keep ordered comparisons and negative-zero subtraction identical to the
/// established DXIL lowering; don't substitute fast-math comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CubeOp { Id, Sc, Tc, Ma }
impl CubeOp {
    fn decode(op:Operation)->Option<Self> {
        Some(match op {
            Operation::VCubeidF32=>Self::Id,
            Operation::VCubescF32=>Self::Sc,
            Operation::VCubetcF32=>Self::Tc,
            Operation::VCubemaF32=>Self::Ma,
            _=>return None,
        })
    }
    fn emit<E:CubeEmitter>(self,e:&mut E,x:E::Float,y:E::Float,z:E::Float)->E::Float {
        let ax=e.abs(x);let ay=e.abs(y);let az=e.abs(z);
        let zx=e.compare(pred::OGE,az,ax);
        let zy=e.compare(pred::OGE,az,ay);
        let zmaj=e.and(zx,zy);
        let ymaj=e.compare(pred::OGE,ay,ax);
        let pick=|e:&mut E,zv,yv,xv|{
            let t=e.choose(ymaj,yv,xv);
            e.choose(zmaj,zv,t)
        };
        match self {
            Self::Id=>{
                // Selecting the dominant coordinate first needs only one
                // sign comparison rather than one comparison per axis.
                let major=pick(e,z,y,x);
                let zero=e.constant(0.0);
                let neg=e.compare(pred::OLT,major,zero);
                let four=e.constant(4.0);let two=e.constant(2.0);
                let face=pick(e,four,two,zero);
                let one=e.constant(1.0);
                let negative_face=e.arithmetic(Bin::Add,face,one);
                e.choose(neg,negative_face,face)
            }
            Self::Sc=>{
                let zero=e.constant(0.0);
                let nz=e.compare(pred::OLT,z,zero);
                let nx=e.compare(pred::OLT,x,zero);
                let minus_zero=e.constant(-0.0);
                let mx=e.arithmetic(Bin::Sub,minus_zero,x);
                let mz=e.arithmetic(Bin::Sub,minus_zero,z);
                let zf=e.choose(nz,mx,x);
                let xf=e.choose(nx,z,mz);
                pick(e,zf,x,xf)
            }
            Self::Tc=>{
                let zero=e.constant(0.0);
                let ny=e.compare(pred::OLT,y,zero);
                let minus_zero=e.constant(-0.0);
                let my=e.arithmetic(Bin::Sub,minus_zero,y);
                let mz=e.arithmetic(Bin::Sub,minus_zero,z);
                let yf=e.choose(ny,mz,z);
                pick(e,my,yf,my)
            }
            Self::Ma=>{
                let major=pick(e,z,y,x);
                let two=e.constant(2.0);
                e.arithmetic(Bin::Mul,major,two)
            }
        }
    }
}

trait CubeEmitter {
    type Float:Copy;
    type Condition:Copy;
    fn constant(&mut self,v:f32)->Self::Float;
    fn abs(&mut self,v:Self::Float)->Self::Float;
    fn arithmetic(&mut self,op:Bin,a:Self::Float,b:Self::Float)->Self::Float;
    fn compare(&mut self,p:u8,a:Self::Float,b:Self::Float)->Self::Condition;
    fn and(&mut self,a:Self::Condition,b:Self::Condition)->Self::Condition;
    fn choose(&mut self,c:Self::Condition,a:Self::Float,b:Self::Float)->Self::Float;
}
impl CubeEmitter for Float32Dxil<'_,'_,'_> {
    type Float=V;type Condition=V;
    fn constant(&mut self,v:f32)->V {self.lower.s.m.f32(v.to_bits())}
    fn abs(&mut self,v:V)->V {self.lower.unary(6,v)}
    fn arithmetic(&mut self,op:Bin,a:V,b:V)->V {self.lower.s.m.bin(self.lower.cur,op,a,b)}
    fn compare(&mut self,p:u8,a:V,b:V)->V {self.lower.s.m.cmp(self.lower.cur,p,a,b)}
    fn and(&mut self,a:V,b:V)->V {self.lower.s.m.bin(self.lower.cur,Bin::And,a,b)}
    fn choose(&mut self,c:V,a:V,b:V)->V {self.lower.s.m.select(self.lower.cur,c,a,b)}
}

#[cfg(test)]
mod nte2_cube_recipe_tests {
    use super::*;
    struct CpuCube;
    impl CubeEmitter for CpuCube {
        type Float=f32;type Condition=bool;
        fn constant(&mut self,v:f32)->f32 {v}
        fn abs(&mut self,v:f32)->f32 {v.abs()}
        fn arithmetic(&mut self,op:Bin,a:f32,b:f32)->f32 {
            match op {Bin::Add=>a+b,Bin::Sub=>a-b,Bin::Mul=>a*b,_=>panic!("cube operation")}
        }
        fn compare(&mut self,p:u8,a:f32,b:f32)->bool {
            match p {pred::OGE=>a>=b,pred::OLT=>a<b,_=>panic!("cube predicate")}
        }
        fn and(&mut self,a:bool,b:bool)->bool {a&&b}
        fn choose(&mut self,c:bool,a:f32,b:f32)->f32 {if c {a}else{b}}
    }

    // Independent reference to the previous per-face formulas, including
    // ordered tie comparisons and the original sign test for each axis.
    fn reference(op:CubeOp,x:f32,y:f32,z:f32)->f32 {
        let axis=if z.abs()>=x.abs()&&z.abs()>=y.abs(){2}
            else if y.abs()>=x.abs(){1}else{0};
        match (op,axis) {
            (CubeOp::Id,0)=>if x<0.0{1.0}else{0.0},
            (CubeOp::Id,1)=>if y<0.0{3.0}else{2.0},
            (CubeOp::Id,_)=>if z<0.0{5.0}else{4.0},
            (CubeOp::Sc,0)=>if x<0.0{z}else{-0.0-z},
            (CubeOp::Sc,1)=>x,
            (CubeOp::Sc,_)=>if z<0.0{-0.0-x}else{x},
            (CubeOp::Tc,1)=>if y<0.0{-0.0-z}else{z},
            (CubeOp::Tc,_)=>-0.0-y,
            (CubeOp::Ma,0)=>x*2.0,
            (CubeOp::Ma,1)=>y*2.0,
            (CubeOp::Ma,_)=>z*2.0,
        }
    }

    #[test]
    fn all_cube_faces_ties_zeros_and_special_values() {
        let values=[-f32::INFINITY,-f32::MAX,-2.0,-1.0,-0.0,0.0,
            f32::from_bits(1),1.0,2.0,f32::MAX,f32::INFINITY,
            f32::from_bits(0x7fc12345),f32::from_bits(0xffc54321)];
        for x in values {for y in values {for z in values {
            for op in [CubeOp::Id,CubeOp::Sc,CubeOp::Tc,CubeOp::Ma] {
                let actual=op.emit(&mut CpuCube,x,y,z);
                let expected=reference(op,x,y,z);
                if expected.is_nan(){assert!(actual.is_nan());}
                else {assert_eq!(actual.to_bits(),expected.to_bits(),"{op:?}");}
            }
        }}}
    }
}


/// FP16 uses the same arithmetic recipes as FP32, but its fract limit and
/// narrowing policy remain precision-specific. Packed operations are
/// admitted only when their source count is implemented by the decoder.
fn half_float_recipe(op:Operation)->Option<(Float32Op,usize,bool)> {
    use Float32Op::*;
    Some(match op {
        Operation::VAddF16|Operation::VPkAddF16=>(Add,2,false),
        Operation::VSubF16=>(Sub,2,false),
        Operation::VSubrevF16=>(SubRev,2,false),
        Operation::VMulF16|Operation::VPkMulF16=>(Mul,2,false),
        Operation::VMaxF16|Operation::VPkMaxF16=>(Max,2,false),
        Operation::VMinF16|Operation::VPkMinF16=>(Min,2,false),
        Operation::VFmaF16|Operation::VPkFmaF16|Operation::VFmamkF16|Operation::VFmaakF16=>(Fma,3,false),
        Operation::VFmacF16|Operation::VPkFmacF16=>(Fma,2,true),
        Operation::VMax3F16=>(Max3,3,false),
        Operation::VMin3F16=>(Min3,3,false),
        Operation::VMed3F16=>(Med3,3,false),
        Operation::VRcpF16=>(Reciprocal,1,false),
        Operation::VSqrtF16=>(Unary(24),1,false),
        Operation::VRsqF16=>(Unary(25),1,false),
        Operation::VLogF16=>(Unary(23),1,false),
        Operation::VExpF16=>(Unary(21),1,false),
        Operation::VFractF16=>(Fract,1,false),
        Operation::VTruncF16=>(Unary(29),1,false),
        Operation::VFloorF16=>(Unary(27),1,false),
        Operation::VCeilF16=>(Unary(28),1,false),
        Operation::VRndneF16=>(Unary(26),1,false),
        Operation::VSinF16=>(Trig(false),1,false),
        Operation::VCosF16=>(Trig(true),1,false),
        _=>return None,
    })
}

impl<'a> Lower<'a> {
    fn half_float_arithmetic(&mut self,inst:&Inst,recipe:Float32Op,a:V,b:Option<V>,c:Option<V>)->V {
        if recipe==Float32Op::Fract {
            // Largest representable half below one, with a distinct
            // threshold to preserve NaN handling on the host.
            self.fract(a,1.0-1.0/4096.0,1.0-1.0/2048.0)
        } else {
            recipe.emit(&mut Float32Dxil {lower:self,inst},a,b,c)
        }
    }
}

#[cfg(test)]
mod nte2_half_float_tests {
    use super::*;
    #[test]
    fn half_arithmetic_uses_the_same_recipes_as_single_precision() {
        for (half,single) in [
            (Operation::VAddF16,Operation::VAddF32),
            (Operation::VSubF16,Operation::VSubF32),
            (Operation::VSubrevF16,Operation::VSubrevF32),
            (Operation::VMulF16,Operation::VMulF32),
            (Operation::VMinF16,Operation::VMinF32),
            (Operation::VMaxF16,Operation::VMaxF32),
            (Operation::VFmaF16,Operation::VFmaF32),
            (Operation::VFmacF16,Operation::VFmacF32),
            (Operation::VMax3F16,Operation::VMax3F32),
            (Operation::VMin3F16,Operation::VMin3F32),
            (Operation::VMed3F16,Operation::VMed3F32),
            (Operation::VRcpF16,Operation::VRcpF32),
            (Operation::VSqrtF16,Operation::VSqrtF32),
            (Operation::VRsqF16,Operation::VRsqF32),
            (Operation::VLogF16,Operation::VLogF32),
            (Operation::VExpF16,Operation::VExpF32),
            (Operation::VFractF16,Operation::VFractF32),
            (Operation::VTruncF16,Operation::VTruncF32),
            (Operation::VFloorF16,Operation::VFloorF32),
            (Operation::VCeilF16,Operation::VCeilF32),
            (Operation::VRndneF16,Operation::VRndneF32),
            (Operation::VSinF16,Operation::VSinF32),
            (Operation::VCosF16,Operation::VCosF32),
            (Operation::VPkAddF16,Operation::VAddF32),
            (Operation::VPkMulF16,Operation::VMulF32),
            (Operation::VPkMinF16,Operation::VMinF32),
            (Operation::VPkMaxF16,Operation::VMaxF32),
            (Operation::VPkFmaF16,Operation::VFmaF32),
        ] {
            assert_eq!(half_float_recipe(half),Float32Op::decode(single));
        }
        assert_eq!(half_float_recipe(Operation::VPkFmacF16),Float32Op::decode(Operation::VFmacF32));
        assert_eq!(half_float_recipe(Operation::VFmamkF16),Float32Op::decode(Operation::VFmamkF32));
        assert_eq!(half_float_recipe(Operation::VFmaakF16),Float32Op::decode(Operation::VFmaakF32));
    }
}


/// ABS clears and NEG toggles the encoded sign, without floating arithmetic
/// (which can canonicalize a NaN or flush a subnormal before the operation).
fn float_sign_word<E:Scalar32Emitter>(e:&mut E,mut bits:E::Word,sign:u32,abs:bool,neg:bool)->E::Word {
    if abs {let mask=e.word(!sign);bits=e.bin(Bin::And,bits,mask);}
    if neg {let mask=e.word(sign);bits=e.bin(Bin::Xor,bits,mask);}
    bits
}

// Precision conversion recipes operate on integer encodings; the host's
// native floating-point conversions cannot replace the guest rounding rules.
fn narrow_f32_word<E:Scalar32Emitter>(e:&mut E,x:E::Word,rtz:bool)->E::Word {
        let (k13, k16, k31) = (e.word(13), e.word(16), e.word(31));
        let t = e.bin(Bin::LShr, x, k16);
        let m = e.word(0x8000);
        let sign = e.bin(Bin::And, t, m);
        let m = e.word(0x7FFF_FFFF);
        let a = e.bin(Bin::And, x, m);
        // Normal halves: the exponent rebased, the mantissa rounded.
        let bias = e.word(0x3800_0000);
        let rebased = e.bin(Bin::Sub, a, bias);
        let normal = if rtz {
            e.bin(Bin::LShr, rebased, k13)
        } else {
            let one = e.word(1);
            let lsb = e.bin(Bin::LShr, rebased, k13);
            let lsb = e.bin(Bin::And, lsb, one);
            let half = e.word(0xFFF);
            let up = e.bin(Bin::Add, rebased, half);
            let up = e.bin(Bin::Add, up, lsb);
            e.bin(Bin::LShr, up, k13)
        };
        let (inf, big) = (e.word(0x7C00), e.word(if rtz { 0x7BFF } else { 0x7C00 }));
        let over = e.cmp(pred::IUGE, normal, inf);
        let normal = e.select(over, big, normal);
        let infinity = e.word(0x7F80_0000);
        let is_inf = e.cmp(pred::EQ, a, infinity);
        let normal = e.select(is_inf, inf, normal);
        // Denormal halves: the mantissa shifted into units of 2^-24.
        let k23 = e.word(23);
        let exp = e.bin(Bin::LShr, a, k23);
        let k126 = e.word(126);
        let s = e.bin(Bin::Sub, k126, exp);
        let far = e.cmp(pred::IUGT, s, k31);
        let s = e.select(far, k31, s);
        let one=e.word(1);
        let too_small=e.cmp(pred::IULT,s,one);
        let s=e.select(too_small,one,s);
        let (frac, hidden, zero) = (e.word(0x7F_FFFF), e.word(0x80_0000), e.word(0));
        let mant = e.bin(Bin::And, a, frac);
        let mant = e.bin(Bin::Or, mant, hidden);
        let f32_denormal = e.cmp(pred::EQ, exp, zero);
        let mant = e.select(f32_denormal, zero, mant);
        let q = e.bin(Bin::LShr, mant, s);
        let den = if rtz {
            q
        } else {
            let one = e.word(1);
            let s1 = e.bin(Bin::Sub, s, one);
            let half = e.bin(Bin::LShr, mant, s1);
            let half = e.bin(Bin::And, half, one);
            let below = e.bin(Bin::Shl, one, s1);
            let below = e.bin(Bin::Sub, below, one);
            let rest = e.bin(Bin::And, mant, below);
            let rest = e.cmp(pred::NE, rest, zero);
            let rest = e.condition_word(rest);
            let lsb = e.bin(Bin::And, q, one);
            let tie = e.bin(Bin::Or, rest, lsb);
            let up = e.bin(Bin::And, half, tie);
            e.bin(Bin::Add, q, up)
        };
        let min_normal = e.word(0x3880_0000);
        let small = e.cmp(pred::IULT, a, min_normal);
        let r = e.select(small, den, normal);
        let is_nan = e.cmp(pred::IUGT, a, infinity);
        let payload = e.bin(Bin::LShr, a, k13);
        let (low10, quiet) = (e.word(0x3FF), e.word(0x7E00));
        let payload = e.bin(Bin::And, payload, low10);
        let nan = e.bin(Bin::Or, payload, quiet);
        let r = e.select(is_nan, nan, r);
        e.bin(Bin::Or, r, sign)
    }

fn narrow_f64_words<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word)->E::Word {
    narrow_f64_mode(e,lo,hi,0,true,true)
}

/// Narrow a binary64 bit pattern with the destination rounding mode and
/// independent source/destination denormal policies. No native FP64 required.
fn narrow_f64_mode<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,round:u8,keep_input:bool,keep_output:bool)->E::Word {
        let k0 = e.word(0);
        let k1 = e.word(1);
        let sign_mask = e.word(0x8000_0000);
        let sign = e.bin(Bin::And, hi, sign_mask);
        let negative = e.cmp(pred::NE,sign,k0);

        let k20 = e.word(20);
        let k7ff = e.word(0x7FF);
        let exp64 = e.bin(Bin::LShr, hi, k20);
        let exp64 = e.bin(Bin::And, exp64, k7ff);

        let frac_mask = e.word(0x000F_FFFF);
        let frac_hi = e.bin(Bin::And, hi, frac_mask);
        let frac_any = e.bin(Bin::Or, frac_hi, lo);
        let frac_nz = e.cmp(pred::NE, frac_any, k0);

        let k3 = e.word(3);
        let k29 = e.word(29);
        let m23_hi = e.bin(Bin::Shl, frac_hi, k3);
        let m23_lo = e.bin(Bin::LShr, lo, k29);
        let m23 = e.bin(Bin::Or, m23_hi, m23_lo);

        let rem_mask = e.word(0x1FFF_FFFF);
        let rem = e.bin(Bin::And, lo, rem_mask);
        let half_rem = e.word(0x1000_0000);
        let gt_half = e.cmp(pred::IUGT, rem, half_rem);
        let eq_half = e.cmp(pred::EQ, rem, half_rem);
        let m23_odd_bit = e.bin(Bin::And, m23, k1);
        let m23_odd = e.cmp(pred::NE, m23_odd_bit, k0);
        let tie_up = e.and_condition(eq_half, m23_odd);
        let norm_round = e.or_condition(gt_half, tie_up);
        let norm_inexact=e.cmp(pred::NE,rem,k0);
        let norm_round=round_increment(e,round,negative,norm_round,norm_inexact);
        let norm_inc = e.select(norm_round, k1, k0);

        // Normal range: exp64 in [897, 1150] -> exp32 in [1, 254].
        let k896 = e.word(896);
        let k23 = e.word(23);
        let exp32 = e.bin(Bin::Sub, exp64, k896);
        let exp32_sh = e.bin(Bin::Shl, exp32, k23);
        let norm_body = e.bin(Bin::Add, exp32_sh, m23);
        let norm_body = e.bin(Bin::Add, norm_body, norm_inc);
        let norm_res = e.bin(Bin::Or, sign, norm_body);

        // Subnormal range: exp64 in [874, 896] -> shift in [1, 23].
        let k897 = e.word(897);
        let k32 = e.word(32);
        let k31 = e.word(31);
        let imp = e.word(0x0080_0000);
        let sig24 = e.bin(Bin::Or, imp, m23);
        let raw_shift = e.bin(Bin::Sub, k897, exp64);
        // Clamp shift to [1, 23] so shifts never produce poison outside the subnormal branch.
        let lt1 = e.cmp(pred::IULT, raw_shift, k1);
        let shift = e.select(lt1, k1, raw_shift);
        let gt23 = e.cmp(pred::IUGT, shift, k23);
        let shift = e.select(gt23, k23, shift);
        let sub_m = e.bin(Bin::LShr, sig24, shift);
        let inv_shift = e.bin(Bin::Sub, k32, shift);
        let lost = e.bin(Bin::Shl, sig24, inv_shift);
        let round_bit = e.bin(Bin::LShr, lost, k31);
        let round_on = e.cmp(pred::NE, round_bit, k0);
        let low31 = e.word(0x7FFF_FFFF);
        let lost_lo = e.bin(Bin::And, lost, low31);
        let sticky = e.bin(Bin::Or, lost_lo, rem);
        let sticky_on = e.cmp(pred::NE, sticky, k0);
        let sub_odd_bit = e.bin(Bin::And, sub_m, k1);
        let sub_odd = e.cmp(pred::NE, sub_odd_bit, k0);
        let sub_tie = e.or_condition(sticky_on, sub_odd);
        let sub_round = e.and_condition(round_on, sub_tie);
        let sub_inexact=e.or_condition(round_on,sticky_on);
        let sub_round=round_increment(e,round,negative,sub_round,sub_inexact);
        let sub_inc = e.select(sub_round, k1, k0);
        let sub_body = e.bin(Bin::Add, sub_m, sub_inc);
        let sub_res = e.bin(Bin::Or, sign, sub_body);

        // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
        let k873 = e.word(873);
        let eq873 = e.cmp(pred::EQ, exp64, k873);
        let round_min = e.and_condition(eq873, frac_nz);
        let exp_nonzero=e.cmp(pred::NE,exp64,k0);
        let nonzero=e.or_condition(exp_nonzero,frac_nz);
        let round_min=round_increment(e,round,negative,round_min,nonzero);
        let min_bit = e.select(round_min, k1, k0);
        let under_res = e.bin(Bin::Or, sign, min_bit);

        // Overflow / Inf / NaN: exp64 >= 1151.
        let is_exp_all = e.cmp(pred::EQ, exp64, k7ff);
        let is_nan = e.and_condition(is_exp_all, frac_nz);
        let inf_bits = e.word(0x7F80_0000);
        let qnan_bits = e.word(0x7FC0_0000);
        let nan_body = e.bin(Bin::Or, qnan_bits, m23);
        let max_finite=e.word(0x7f7fffff);
        let overflow=match round {
            0=>inf_bits,
            1=>e.select(negative,max_finite,inf_bits),
            2=>e.select(negative,inf_bits,max_finite),
            _=>max_finite,
        };
        let over_body = e.select(is_exp_all,inf_bits,overflow);
        let over_body = e.select(is_nan, nan_body, over_body);
        let over_res = e.bin(Bin::Or, sign, over_body);

        // Select final result by exponent range.
        let k874 = e.word(874);
        let k1151 = e.word(1151);
        let is_under = e.cmp(pred::IULT, exp64, k874);
        let is_sub = e.cmp(pred::IULT, exp64, k897);
        let is_over = e.cmp(pred::IUGE, exp64, k1151);
        let r = e.select(is_over, over_res, norm_res);
        let r = e.select(is_sub, sub_res, r);
        let r=e.select(is_under, under_res, r);
        let r=if keep_input {r}else{
            let input_sub=e.cmp(pred::EQ,exp64,k0);
            e.select(input_sub,sign,r)
        };
        if keep_output {r}else{flush_f32_word(e,r)}
    }

fn round_increment<E:Scalar32Emitter>(e:&mut E,round:u8,negative:E::Condition,nearest:E::Condition,inexact:E::Condition)->E::Condition {
    match round {
        0=>nearest,
        1=>{let positive=e.not_condition(negative);e.and_condition(positive,inexact)},
        2=>e.and_condition(negative,inexact),
        _=>{let zero=e.word(0);e.cmp(pred::NE,zero,zero)},
    }
}

fn flush_f16_word<E:Scalar32Emitter>(e:&mut E,bits:E::Word)->E::Word {
    let mask=e.word(0x7c00);let zero=e.word(0);let sign=e.word(0x8000);
    let exp=e.bin(Bin::And,bits,mask);let sub=e.cmp(pred::EQ,exp,zero);
    let signed_zero=e.bin(Bin::And,bits,sign);
    e.select(sub,signed_zero,bits)
}

fn flush_f32_word<E:Scalar32Emitter>(e:&mut E,bits:E::Word)->E::Word {
    let zero=e.word(0); let mask=e.word(0x7f800000); let sign=e.word(0x80000000);
    let exp=e.bin(Bin::And,bits,mask); let sub=e.cmp(pred::EQ,exp,zero);
    let sign=e.bin(Bin::And,bits,sign);
    e.select(sub,sign,bits)
}

/// Lighting multiplication, default f32 mode. Special-value precedence
/// follows publicly reported RDNA2 measurements, not generic IEEE multiply.
/// The normal product is supplied by the backend. Host FTZ at the underflow
/// boundary and non-default rounding modes still need target GPU validation.
fn lighting_product_word<E:Scalar32Emitter>(e:&mut E,a:E::Word,b:E::Word,limit:E::Word,product:E::Word)->E::Word {
    let abs=e.word(0x7fff_ffff);let inf=e.word(0x7f80_0000);
    let zero=e.word(0);let maxneg=e.word(0xff7f_ffff);let min_normal=e.word(0x0080_0000);
    let aa=e.bin(Bin::And,a,abs);let bb=e.bin(Bin::And,b,abs);
    let valid_limit_low=e.cmp(pred::IUGE,limit,min_normal);
    let valid_limit_high=e.cmp(pred::IULE,limit,inf);
    let valid_limit=e.and_condition(valid_limit_low,valid_limit_high);
    let invalid_limit=e.not_condition(valid_limit);
    let b_nan=e.cmp(pred::IUGT,bb,inf);
    let b_negative_limit=e.cmp(pred::IUGE,b,maxneg);
    let invalid_b=e.or_condition(b_nan,b_negative_limit);
    let invalid=e.or_condition(invalid_limit,invalid_b);
    let az=e.cmp(pred::EQ,aa,zero);let bz=e.cmp(pred::EQ,bb,zero);
    let either_zero=e.or_condition(az,bz);
    let a_nan=e.cmp(pred::IUGT,aa,inf);
    let quiet=e.word(0x0040_0000);let quiet_a=e.bin(Bin::Or,a,quiet);
    let product=flush_f32_word(e,product);
    let product=e.select(a_nan,quiet_a,product);
    let product=e.select(either_zero,zero,product);
    e.select(invalid,maxneg,product)
}

/// A signed/unsigned integer magnitude, rounded once to binary32.
/// FirstHighUnsigned supplies the number of leading zeros (or 0xffffffff).
fn int_to_f32_mode<E:Scalar32Emitter>(e:&mut E,mag:E::Word,negative:E::Condition,leading:E::Word,round:u8)->E::Word {
    let zero=e.word(0);let one=e.word(1);let k31=e.word(31);let k8=e.word(8);
    let sh=e.bin(Bin::And,leading,k31);
    let norm=e.bin(Bin::Shl,mag,sh);
    let sig=e.bin(Bin::LShr,norm,k8);
    let mask=e.word(255);let rem=e.bin(Bin::And,norm,mask);
    let half=e.word(128);let greater=e.cmp(pred::IUGT,rem,half);let tie=e.cmp(pred::EQ,rem,half);
    let lsb=e.bin(Bin::And,sig,one);let odd=e.cmp(pred::NE,lsb,zero);
    let tie=e.and_condition(tie,odd);let nearest=e.or_condition(greater,tie);
    let inexact=e.cmp(pred::NE,rem,zero);
    let inc=round_increment(e,round,negative,nearest,inexact);let inc=e.condition_word(inc);
    let bias=e.word(158);let exp=e.bin(Bin::Sub,bias,sh);let k23=e.word(23);
    let exp=e.bin(Bin::Shl,exp,k23);let fm=e.word(0x7fffff);let frac=e.bin(Bin::And,sig,fm);
    let body=e.bin(Bin::Or,exp,frac);let body=e.bin(Bin::Add,body,inc);
    let sign=e.word(0x80000000);let sign=e.select(negative,sign,zero);
    let bits=e.bin(Bin::Or,body,sign);let empty=e.cmp(pred::EQ,mag,zero);
    e.select(empty,zero,bits)
}

/// DXIL saturate: NaN and negative values become positive zero.
fn saturate_f32_word<E:Scalar32Emitter>(e:&mut E,bits:E::Word)->E::Word {
    let zero=e.word(0);let one=e.word(0x3f800000);let inf=e.word(0x7f800000);
    let negative=e.cmp(pred::SLT,bits,zero);let nan=e.cmp(pred::IUGT,bits,inf);
    let invalid=e.or_condition(negative,nan);let high=e.cmp(pred::IUGT,bits,one);
    let bounded=e.select(high,one,bits);
    e.select(invalid,zero,bounded)
}


/// Keep the original D3D conversion semantics, including the guest's
/// round-positive-infinity sequence (add 0.5 then floor).
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum IntFloatConversion {
    FloatToInt {unsigned:bool, floor:bool, bias_half:bool},
    IntToFloat {signed:bool,byte:Option<u32>},
}
impl IntFloatConversion {
    fn decode(op:Operation)->Option<Self> {
        use IntFloatConversion::*;
        Some(match op {
            Operation::VCvtI32F32=>FloatToInt{unsigned:false,floor:false,bias_half:false},
            Operation::VCvtU32F32=>FloatToInt{unsigned:true,floor:false,bias_half:false},
            Operation::VCvtFlrI32F32=>FloatToInt{unsigned:false,floor:true,bias_half:false},
            Operation::VCvtRpiI32F32=>FloatToInt{unsigned:false,floor:true,bias_half:true},
            Operation::VCvtF32I32=>IntToFloat{signed:true,byte:None},
            Operation::VCvtF32U32=>IntToFloat{signed:false,byte:None},
            Operation::VCvtF32Ubyte0=>IntToFloat{signed:false,byte:Some(0)},
            Operation::VCvtF32Ubyte1=>IntToFloat{signed:false,byte:Some(1)},
            Operation::VCvtF32Ubyte2=>IntToFloat{signed:false,byte:Some(2)},
            Operation::VCvtF32Ubyte3=>IntToFloat{signed:false,byte:Some(3)},
            _=>return None,
        })
    }
    fn emit(self,l:&mut Lower<'_>,inst:&Inst,guard:Option<V>)->Result<(),Why> {
        let c=l.cur;
        match self {
            Self::FloatToInt{unsigned,floor,bias_half}=>{
                let mut a=l.fsrc(inst,0)?;
                if bias_half {
                    let half=l.s.m.f32(0.5f32.to_bits());
                    a=l.s.m.bin(c,Bin::Add,a,half);
                }
                if floor {a=l.unary(27,a);}
                let bits=l.as_int(a);
                let r=f32_to_int_word(&mut Scalar32Dxil {module:&mut l.s.m,block:c},bits,unsigned);
                l.write_i(inst,r,guard)
            }
            Self::IntToFloat{signed,byte}=>{
                let mut a=l.src(inst,0)?;
                if let Some(n)=byte {
                    let shift=l.s.m.i32(8*n);
                    let mask=l.s.m.i32(255);
                    a=l.s.m.bin(c,Bin::LShr,a,shift);
                    a=l.s.m.bin(c,Bin::And,a,mask);
                }
                // Byte conversions are exact for every rounding mode.
                let round=if byte.is_some(){0}else{l.float_mode.field(0,2).ok_or("unknown integer-to-f32 round mode")?};
                let zero=l.s.m.i32(0);
                let negative=if signed {l.s.m.cmp(c,pred::SLT,a,zero)}else{l.s.m.cmp(c,pred::NE,zero,zero)};
                let neg=l.s.m.bin(c,Bin::Sub,zero,a);
                let mag=l.s.m.select(c,negative,neg,a);
                let leading=BitIntrinsic::FirstHighUnsigned.emit(l,mag);
                let bits=int_to_f32_mode(&mut Scalar32Dxil{module:&mut l.s.m,block:c},mag,negative,leading,round);
                let r=l.as_float(bits);
                // Integer results (even scaled by 1/2) cannot be subnormal or overflow.
                l.write_f(inst,r,guard)
            }
        }
    }
}


/// Exact half-to-normalized-integer arithmetic, with nearest-even rounding
/// before sign application. All intermediate shifts remain in 0..=24.
fn norm16_word<E:Scalar32Emitter>(e:&mut E,h:E::Word,signed:bool)->E::Word {
        let scale = if signed { 0x7FFF } else { 0xFFFF };
        let (k0, k1, k10) = (e.word(0), e.word(1), e.word(10));
        let mag_mask = e.word(0x7FFF);
        let mag = e.bin(Bin::And, h, mag_mask);
        let k15 = e.word(15);
        let neg = e.bin(Bin::LShr, h, k15);
        let neg = e.cmp(pred::NE, neg, k0);
        // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
        let exp = e.bin(Bin::LShr, mag, k10);
        let man_mask = e.word(0x3FF);
        let man = e.bin(Bin::And, mag, man_mask);
        let implicit = e.word(0x400);
        let normal = e.bin(Bin::Or, man, implicit);
        let sub = e.cmp(pred::EQ, exp, k0);
        let m = e.select(sub, man, normal);
        let k25 = e.word(25);
        let s_norm = e.bin(Bin::Sub, k25, exp);
        let k24 = e.word(24);
        let sh = e.select(sub, k24, s_norm);
        // Values outside the small-magnitude branch may have a wrapped
        // exponent difference. Keep every emitted shift defined before
        // selecting the saturated/NaN result.
        let too_large=e.cmp(pred::IUGT,sh,k24);
        let sh=e.select(too_large,k24,sh);
        let ks = e.word(scale);
        let p = e.bin(Bin::Mul, m, ks);
        let q = e.bin(Bin::LShr, p, sh);
        let one_s = e.bin(Bin::Shl, k1, sh);
        let low_mask = e.bin(Bin::Sub, one_s, k1);
        let rem = e.bin(Bin::And, p, low_mask);
        let half = e.bin(Bin::LShr, one_s, k1);
        let above = e.cmp(pred::IUGT, rem, half);
        let tie = e.cmp(pred::EQ, rem, half);
        let odd = e.bin(Bin::And, q, k1);
        let odd = e.cmp(pred::NE, odd, k0);
        let tie_up = e.and_condition(tie,odd);
        let up=e.or_condition(above,tie_up);
        let r = e.select(up, k1, k0);
        let r = e.bin(Bin::Add, q, r);
        // |x| >= 1 (and infinity) saturates; NaN gives 0.
        let one_h = e.word(0x3C00);
        let big = e.cmp(pred::IUGE, mag, one_h);
        let r = e.select(big, ks, r);
        let inf = e.word(0x7C00);
        let nan = e.cmp(pred::IUGT, mag, inf);
        let r = e.select(nan, k0, r);
        let r = if signed {
            let n = e.bin(Bin::Sub, k0, r);
            e.select(neg, n, r)
        } else {
            e.select(neg, k0, r)
        };
        let m16 = e.word(0xFFFF);
        e.bin(Bin::And, r, m16)
}


/// Round to nearest even and saturate to a byte using the IEEE word.
fn round_f32_byte<E:Scalar32Emitter>(e:&mut E,bits:E::Word)->E::Word {
    // For 0.5 <= x < 255, the significand shift is 16..24. Mask
    // the speculative shift for all other inputs so LLVM never sees poison.
    let zero=e.word(0);let one=e.word(1);let sign=e.word(0x80000000);
    let abs=e.word(0x7fffffff);let mag=e.bin(Bin::And,bits,abs);
    let neg=e.bin(Bin::And,bits,sign);let neg=e.cmp(pred::NE,neg,zero);
    let inf=e.word(0x7f800000);let nan=e.cmp(pred::IUGT,mag,inf);
    let invalid=e.or_condition(neg,nan);
    let k23=e.word(23);let exp=e.bin(Bin::LShr,mag,k23);
    let k150=e.word(150);let shift=e.bin(Bin::Sub,k150,exp);
    let k31=e.word(31);let shift=e.bin(Bin::And,shift,k31);
    let frac_mask=e.word(0x7fffff);let implicit=e.word(0x800000);
    let frac=e.bin(Bin::And,mag,frac_mask);let sig=e.bin(Bin::Or,frac,implicit);
    let q=e.bin(Bin::LShr,sig,shift);
    let unit=e.bin(Bin::Shl,one,shift);let mask=e.bin(Bin::Sub,unit,one);
    let remainder=e.bin(Bin::And,sig,mask);let half=e.bin(Bin::LShr,unit,one);
    let above=e.cmp(pred::IUGT,remainder,half);let tie=e.cmp(pred::EQ,remainder,half);
    let odd=e.bin(Bin::And,q,one);let odd=e.cmp(pred::NE,odd,zero);
    let tie=e.and_condition(tie,odd);let inc=e.or_condition(above,tie);
    let inc=e.condition_word(inc);let rounded=e.bin(Bin::Add,q,inc);
    let low=e.word(0x3f000000);let tiny=e.cmp(pred::IULT,mag,low);
    let high=e.word(0x437f0000);let large=e.cmp(pred::IUGE,mag,high);
    let max=e.word(255);let result=e.select(tiny,zero,rounded);
    let result=e.select(large,max,result);e.select(invalid,zero,result)
}

/// RDNA2 saturating float-to-integer conversion. Work on the raw
/// IEEE-754 word: no out-of-range FP-to-int cast or invalid shift is
/// emitted, including on NaNs, infinities and denormals.
fn f32_to_int_word<E:Scalar32Emitter>(e:&mut E,bits:E::Word,unsigned:bool)->E::Word {
    let zero=e.word(0);let mag_mask=e.word(0x7fffffff);
    let mag=e.bin(Bin::And,bits,mag_mask);
    let negative=e.cmp(pred::SLT,bits,zero);
    let inf=e.word(0x7f800000);
    let nan=e.cmp(pred::IUGT,mag,inf);
    let k23=e.word(23);let exp=e.bin(Bin::LShr,mag,k23);
    let mant_mask=e.word(0x007fffff);let hidden=e.word(0x00800000);
    let mant=e.bin(Bin::And,mag,mant_mask);
    let mant=e.bin(Bin::Or,mant,hidden);
    let pivot=e.word(150);let shift_mask=e.word(31);
    let right=e.bin(Bin::Sub,pivot,exp);
    let right=e.bin(Bin::And,right,shift_mask);
    let left=e.bin(Bin::Sub,exp,pivot);
    let left=e.bin(Bin::And,left,shift_mask);
    let small=e.bin(Bin::LShr,mant,right);
    let large=e.bin(Bin::Shl,mant,left);
    let rightward=e.cmp(pred::IULT,exp,pivot);
    let value=e.select(rightward,small,large);
    let one=e.word(0x3f800000);
    let tiny=e.cmp(pred::IULT,mag,one);
    let value=e.select(tiny,zero,value);
    let value=if unsigned {
        let limit=e.word(0x4f800000);let max=e.word(u32::MAX);
        let overflow=e.cmp(pred::IUGE,mag,limit);
        let value=e.select(overflow,max,value);
        e.select(negative,zero,value)
    }else{
        let limit=e.word(0x4f000000);
        let max=e.word(0x7fffffff);let min=e.word(0x80000000);
        let overflow=e.cmp(pred::IUGE,mag,limit);
        let neg=e.bin(Bin::Sub,zero,value);
        let value=e.select(negative,neg,value);
        let saturated=e.select(negative,min,max);
        e.select(overflow,saturated,value)
    };
    e.select(nan,zero,value)
}


/// Separate the IEEE significand and exponent without a logarithm or
/// floating-point division. The leading count is the number of zeros before
/// the first bit in the fraction (DXIL firstbitHi). Mask every shift.
/// Handles binary16 and binary32, including zeros, NaNs and subnormals.
fn frexp_word<E:Scalar32Emitter>(e:&mut E,bits:E::Word,leading:E::Word,half:bool)->(E::Word,E::Word) {
    let (fraction_bits,frac_mask,sign_mask,exp_max,bias)=if half {
        (10,0x3ff,0x8000,31,15)
    }else{(23,0x7fffff,0x80000000,255,127)};
    let zero=e.word(0);
    let fraction_mask=e.word(frac_mask);
    let sign_mask=e.word(sign_mask);
    let shift=e.word(fraction_bits);
    let max=e.word(exp_max);
    let fraction=e.bin(Bin::And,bits,fraction_mask);
    let sign=e.bin(Bin::And,bits,sign_mask);
    let exponent=e.bin(Bin::LShr,bits,shift);
    let exponent=e.bin(Bin::And,exponent,max);
    let sub=e.cmp(pred::EQ,exponent,zero);
    let empty=e.cmp(pred::EQ,fraction,zero);
    let zero_input=e.and_condition(sub,empty);
    let nonfinite=e.cmp(pred::EQ,exponent,max);
    let special=e.or_condition(zero_input,nonfinite);
    let normal_shift=e.word(31-fraction_bits);
    let shift=e.bin(Bin::Sub,leading,normal_shift);
    let mask=e.word(31);
    let shift=e.bin(Bin::And,shift,mask);
    let normalized=e.bin(Bin::Shl,fraction,shift);
    let normalized=e.bin(Bin::And,normalized,fraction_mask);
    let frac=e.select(sub,normalized,fraction);
    let fixed=e.word((bias-1)<<fraction_bits);
    let mantissa=e.bin(Bin::Or,sign,fixed);
    let mantissa=e.bin(Bin::Or,mantissa,frac);
    let mantissa=e.select(special,bits,mantissa);
    let adj=e.word(bias-1);
    let normal_exp=e.bin(Bin::Sub,exponent,adj);
    let sub_bias=e.word(2u32.wrapping_sub(bias));
    let sub_exp=e.bin(Bin::Sub,sub_bias,shift);
    let exponent=e.select(sub,sub_exp,normal_exp);
    (mantissa,e.select(special,zero,exponent))
}

impl<'a> Lower<'a> {
    fn frexp_bits(&mut self,bits:V,half:bool)->(V,V) {
        let c=self.cur;
        let mask=self.s.m.i32(if half{0x3ff}else{0x7fffff});
        let fraction=self.s.m.bin(c,Bin::And,bits,mask);
        let leading=BitIntrinsic::FirstHighUnsigned.emit(self,fraction);
        frexp_word(&mut Scalar32Dxil {module:&mut self.s.m,block:c},bits,leading,half)
    }
}


impl<'a> Lower<'a> {
    /// Exact mathematical snorm/unorm reference for binary32.
    /// The 24-bit mantissa times a 16-bit scale fits in 40 bits.
    /// Perform one nearest-even rounding, without an intermediate f32
    /// multiply rounding. Hardware differential validation remains needed.
    fn norm_f32_word(&mut self,bits:V,signed:bool)->V {
        let c=self.cur;
        let m=&mut self.s.m;
        let zero=m.i32(0);
        let mask=m.i32(0x7fffffff);
        let mag=m.bin(c,Bin::And,bits,mask);
        let negative=m.cmp(c,pred::SLT,bits,zero);
        let k23=m.i32(23);
        let exp=m.bin(c,Bin::LShr,mag,k23);
        let hidden=m.i32(0x00800000);
        let frac_mask=m.i32(0x007fffff);
        let frac=m.bin(c,Bin::And,mag,frac_mask);
        let mant=m.bin(c,Bin::Or,frac,hidden);
        let scale=if signed{32767}else{65535};
        let k150=m.i32(150);
        let shift=m.bin(c,Bin::Sub,k150,exp);
        let k24=m.i32(24);
        let k41=m.i32(41);
        let small=m.cmp(c,pred::IULT,shift,k24);
        let shift=m.select(c,small,k24,shift);
        let large=m.cmp(c,pred::IUGT,shift,k41);
        let shift=m.select(c,large,k41,shift);
        let ty=m.int(64);
        let shift=m.cast(c,Cast::ZExt,shift,ty);
        let mant=m.cast(c,Cast::ZExt,mant,ty);
        let scale64=m.int_const(ty,scale);
        let product=m.bin(c,Bin::Mul,mant,scale64);
        let q=m.bin(c,Bin::LShr,product,shift);
        let one=m.int_const(ty,1);
        let power=m.bin(c,Bin::Shl,one,shift);
        let mask=m.bin(c,Bin::Sub,power,one);
        let rem=m.bin(c,Bin::And,product,mask);
        let half=m.bin(c,Bin::LShr,power,one);
        let above=m.cmp(c,pred::IUGT,rem,half);
        let tie=m.cmp(c,pred::EQ,rem,half);
        let low=m.bin(c,Bin::And,q,one);
        let z64=m.int_const(ty,0);
        let odd=m.cmp(c,pred::NE,low,z64);
        let tie_odd=m.bin(c,Bin::And,tie,odd);
        let up=m.bin(c,Bin::Or,above,tie_odd);
        let up=m.cast(c,Cast::ZExt,up,ty);
        let q=m.bin(c,Bin::Add,q,up);
        let value=m.cast(c,Cast::Trunc,q,self.s.t.i32);
        let min_exp=m.i32(110);
        let tiny=m.cmp(c,pred::IULT,exp,min_exp);
        let value=m.select(c,tiny,zero,value);
        let one_f=m.i32(0x3f800000);
        let saturated=m.cmp(c,pred::IUGE,mag,one_f);
        let scale=m.i32(scale as u32);
        let value=m.select(c,saturated,scale,value);
        let inf=m.i32(0x7f800000);
        let nan=m.cmp(c,pred::IUGT,mag,inf);
        let value=m.select(c,nan,zero,value);
        let neg=if signed{m.bin(c,Bin::Sub,zero,value)}else{zero};
        let value=m.select(c,negative,neg,value);
        self.s.flags|=flags::INT64;
        value
    }
}


/// Directed narrowing of an exact f32 bit pattern. Start at the
/// toward-zero result and increment its magnitude only if the source
/// is finite, the conversion lost bits and the direction is away
/// from zero. Neither overflow nor a subnormal requires an invalid
/// shift. Preserve the existing quiet-NaN payload policy.
fn narrow_f32_directed<E:Scalar32Emitter>(e:&mut E,x:E::Word,positive:bool)->E::Word {
    let truncated=narrow_f32_word(e,x,true);
    let zero=e.word(0);let one=e.word(1);
    let magmask=e.word(0x7fffffff);
    let a=e.bin(Bin::And,x,magmask);
    let negative=e.cmp(pred::SLT,x,zero);
    let direction=if positive {e.not_condition(negative)}else{negative};
    let inf=e.word(0x7f800000);
    let finite=e.cmp(pred::IULT,a,inf);
    let max_half=e.word(0x477fe000);
    let overflow=e.cmp(pred::IUGT,a,max_half);
    let low13=e.word(8191);
    let normal_rem=e.bin(Bin::And,a,low13);
    let normal_rem=e.cmp(pred::NE,normal_rem,zero);
    let normal_inexact=e.or_condition(overflow,normal_rem);
    let k23=e.word(23);
    let exp=e.bin(Bin::LShr,a,k23);
    let k126=e.word(126);
    let shift=e.bin(Bin::Sub,k126,exp);
    let k31=e.word(31);
    let large=e.cmp(pred::IUGT,shift,k31);
    let shift=e.select(large,k31,shift);
    let power=e.bin(Bin::Shl,one,shift);
    let mask=e.bin(Bin::Sub,power,one);
    let fracmask=e.word(0x7fffff);
    let frac=e.bin(Bin::And,a,fracmask);
    let hidden=e.word(0x800000);
    let mant=e.bin(Bin::Or,frac,hidden);
    let rem=e.bin(Bin::And,mant,mask);
    let rem=e.cmp(pred::NE,rem,zero);
    let min_half=e.word(0x33800000);
    let tiny=e.cmp(pred::IULT,a,min_half);
    let nonzero=e.cmp(pred::NE,a,zero);
    let tiny_nonzero=e.and_condition(tiny,nonzero);
    let sub_inexact=e.or_condition(rem,tiny_nonzero);
    let sub_inexact=e.and_condition(sub_inexact,nonzero);
    let min_normal=e.word(0x38800000);
    let sub=e.cmp(pred::IULT,a,min_normal);
    let inexact=e.select_condition(sub,sub_inexact,normal_inexact);
    let inc=e.and_condition(finite,direction);
    let inc=e.and_condition(inc,inexact);
    let inc=e.condition_word(inc);
    e.bin(Bin::Add,truncated,inc)
}


/// Scale a binary16/binary32 encoding by 2^n, using the guest rounding and
/// denormal modes. No host exp2, intermediate floating overflow or invalid
/// shifts. The caller supplies firstbitHi(fraction), as in frexp_word.
/// NaN payloads, signed zero and infinity bypass exponent arithmetic.
fn ldexp_word<E: Scalar32Emitter>(e: &mut E, bits: E::Word, n: E::Word,
    leading: E::Word, half: bool, round: u8, denorm: u8) -> E::Word {
    let (fb, max_exp, sign_mask) = if half { (10u32,31u32,0x8000u32) }
        else { (23u32,255u32,0x80000000u32) };
    let zero=e.word(0); let one=e.word(1);
    let fm=e.word((1u32<<fb)-1); let sm=e.word(sign_mask);
    let eb=e.word(fb); let em=e.word(max_exp); let hidden=e.word(1u32<<fb);
    let frac=e.bin(Bin::And,bits,fm); let sign=e.bin(Bin::And,bits,sm);
    let exp=e.bin(Bin::LShr,bits,eb); let exp=e.bin(Bin::And,exp,em);
    let is_sub=e.cmp(pred::EQ,exp,zero); let frac_zero=e.cmp(pred::EQ,frac,zero);
    let is_zero=e.and_condition(is_sub,frac_zero); let special=e.cmp(pred::EQ,exp,em);
    let negative=e.cmp(pred::NE,sign,zero);
    // Normalize a nonzero denormal; the zero sentinel is harmless since the
    // final select returns the original signed zero. Mask the eager shift.
    let base=e.word(31-fb); let sh=e.bin(Bin::Sub,leading,base);
    let mask=e.word(31); let sh=e.bin(Bin::And,sh,mask);
    let sub_sig=e.bin(Bin::Shl,frac,sh); let norm_sig=e.bin(Bin::Or,frac,hidden);
    let sig=e.select(is_sub,sub_sig,norm_sig);
    let sub_exp=e.bin(Bin::Sub,one,sh); let exp=e.select(is_sub,sub_exp,exp);
    // Clamping n is exact for all finite input magnitudes and rounding modes.
    // It also avoids signed overflow on i32::MIN/MAX.
    let lo=e.word((-512i32) as u32); let hi=e.word(512);
    let below=e.cmp(pred::SLT,n,lo); let above=e.cmp(pred::SGT,n,hi);
    let n=e.select(below,lo,n); let n=e.select(above,hi,n);
    let target=e.bin(Bin::Add,exp,n);
    let overflow=e.cmp(pred::SGE,target,em); let tiny=e.cmp(pred::SLE,target,zero);
    let normal_exp=e.bin(Bin::Shl,target,eb); let normal_frac=e.bin(Bin::And,sig,fm);
    let normal=e.bin(Bin::Or,normal_exp,normal_frac);
    // Subnormal: one rounding of the exact significand, including ties.
    // For any shift beyond fb+1 the result is below half a subnormal unit;
    // fb+2 is sufficient to distinguish zero from an inexact result.
    let distance=e.bin(Bin::Sub,one,target); let max_shift=e.word(fb+2);
    let small=e.cmp(pred::SLT,distance,one); let large=e.cmp(pred::SGT,distance,max_shift);
    let distance=e.select(small,one,distance); let distance=e.select(large,max_shift,distance);
    let truncated=e.bin(Bin::LShr,sig,distance);
    let low_mask=e.bin(Bin::Shl,one,distance); let low_mask=e.bin(Bin::Sub,low_mask,one);
    let rem=e.bin(Bin::And,sig,low_mask);
    let halfway_shift=e.bin(Bin::Sub,distance,one); let halfway=e.bin(Bin::Shl,one,halfway_shift);
    let inexact=e.cmp(pred::NE,rem,zero);
    let increment=match round {
        0=>{
            let gt=e.cmp(pred::IUGT,rem,halfway); let eq=e.cmp(pred::EQ,rem,halfway);
            let lsb=e.bin(Bin::And,truncated,one); let odd=e.cmp(pred::NE,lsb,zero);
            let tie=e.and_condition(eq,odd); e.or_condition(gt,tie)
        }
        1=>{let positive=e.not_condition(negative); e.and_condition(inexact,positive)}
        2=>e.and_condition(inexact,negative),
        _=>e.cmp(pred::NE,zero,zero),
    };
    let inc=e.condition_word(increment); let rounded=e.bin(Bin::Add,truncated,inc);
    let subnormal=if denorm&2!=0 {rounded}else{zero};
    let inf=e.word(max_exp<<fb); let largest=e.word((max_exp<<fb)-1);
    let overflow_value=match round {
        0=>inf, 1=>e.select(negative,largest,inf), 2=>e.select(negative,inf,largest), _=>largest,
    };
    let value=e.select(tiny,subnormal,normal); let value=e.select(overflow,overflow_value,value);
    let value=e.bin(Bin::Or,sign,value);
    let input_zero=if denorm&1!=0 {is_zero}else{is_sub};
    let value=e.select(input_zero,sign,value);
    e.select(special,bits,value)
}

impl<'a> Lower<'a> {
    fn ldexp_bits(&mut self,bits:V,n:V,half:bool)->Result<V,Why> {
        let round=self.float_mode.field(if half{2}else{0},2).ok_or("unknown LDEXP round mode")?;
        let denorm=self.float_mode.field(if half{6}else{4},2).ok_or("unknown LDEXP denormal mode")?;
        let c=self.cur;
        let mask=self.s.m.i32(if half{0x3ff}else{0x7fffff});
        let fraction=self.s.m.bin(c,Bin::And,bits,mask);
        let leading=BitIntrinsic::FirstHighUnsigned.emit(self,fraction);
        Ok(ldexp_word(&mut Scalar32Dxil{module:&mut self.s.m,block:c},bits,n,leading,half,round,denorm))
    }
}

/// Exact widening of a binary32 word to two binary64 words. The leading
/// count refers to the fraction, not the whole input. Only the input
/// denormal policy can affect this exact conversion. Quiet signaling NaNs.
fn widen_f32_words<E:Scalar32Emitter>(e:&mut E,bits:E::Word,leading:E::Word,keep_sub:bool)->(E::Word,E::Word) {
    let zero=e.word(0); let sign_mask=e.word(0x80000000);
    let sign=e.bin(Bin::And,bits,sign_mask);
    let k23=e.word(23); let k255=e.word(255);
    let exp=e.bin(Bin::LShr,bits,k23);
    let exp=e.bin(Bin::And,exp,k255);
    let frac_mask=e.word(0x7fffff);
    let frac=e.bin(Bin::And,bits,frac_mask);
    let sub=e.cmp(pred::EQ,exp,zero);
    let empty=e.cmp(pred::EQ,frac,zero);
    let special=e.cmp(pred::EQ,exp,k255);
    let k8=e.word(8); let k31=e.word(31);
    let shift=e.bin(Bin::Sub,leading,k8);
    let shift=e.bin(Bin::And,shift,k31);
    let norm=e.bin(Bin::Shl,frac,shift);
    let norm=e.bin(Bin::And,norm,frac_mask);
    let mant=e.select(sub,norm,frac);
    let bias=e.word(896); let sub_bias=e.word(905);
    let normal_exp=e.bin(Bin::Add,exp,bias);
    let sub_exp=e.bin(Bin::Sub,sub_bias,leading);
    let exp64=e.select(sub,sub_exp,normal_exp);
    let max=e.word(2047); let exp64=e.select(special,max,exp64);
    let k20=e.word(20); let k3=e.word(3); let k29=e.word(29);
    let hi=e.bin(Bin::Shl,exp64,k20);
    let frac_hi=e.bin(Bin::LShr,mant,k3);
    let hi=e.bin(Bin::Or,hi,frac_hi);
    let nonempty=e.not_condition(empty); let nan=e.and_condition(special,nonempty);
    let quiet=e.word(0x80000); let quiet=e.select(nan,quiet,zero);
    let hi=e.bin(Bin::Or,hi,quiet);
    let lo=e.bin(Bin::Shl,mant,k29);
    let zero_input=if keep_sub {e.and_condition(sub,empty)}else{sub};
    let hi=e.select(zero_input,zero,hi);
    let lo=e.select(zero_input,zero,lo);
    (lo,e.bin(Bin::Or,hi,sign))
}

/// Every signed or unsigned 32-bit integer is exactly representable in f64.
/// `leading` is firstbitHi of the unsigned magnitude (zero => all ones).
fn widen_i32_words<E:Scalar32Emitter>(e:&mut E,mag:E::Word,negative:E::Condition,leading:E::Word)->(E::Word,E::Word) {
    let zero=e.word(0); let mask=e.word(31);
    let shift=e.bin(Bin::And,leading,mask);
    let normalized=e.bin(Bin::Shl,mag,shift);
    let bias=e.word(1054); let exp=e.bin(Bin::Sub,bias,leading);
    let k20=e.word(20); let k11=e.word(11); let k21=e.word(21);
    let hi=e.bin(Bin::Shl,exp,k20);
    let frac=e.bin(Bin::LShr,normalized,k11);
    let mask=e.word(0xfffff); let frac=e.bin(Bin::And,frac,mask);
    let hi=e.bin(Bin::Or,hi,frac);
    let sign=e.word(0x80000000); let sign=e.select(negative,sign,zero);
    let hi=e.bin(Bin::Or,hi,sign);
    let lo=e.bin(Bin::Shl,normalized,k21);
    let empty=e.cmp(pred::EQ,mag,zero);
    (e.select(empty,zero,lo),e.select(empty,zero,hi))
}

/// Saturating truncation from binary64 to a signed/unsigned word, using
/// the same NaN/overflow policy as f32_to_int_word. All shifts are masked.
fn f64_to_int_word<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,unsigned:bool)->E::Word {
    let zero=e.word(0); let negative=e.cmp(pred::SLT,hi,zero);
    let mask=e.word(0x7fffffff); let mag=e.bin(Bin::And,hi,mask);
    let k20=e.word(20); let exp=e.bin(Bin::LShr,mag,k20);
    let mask=e.word(0xfffff); let frac=e.bin(Bin::And,mag,mask);
    let fraction=e.bin(Bin::Or,frac,lo);
    let max_exp=e.word(2047); let special=e.cmp(pred::EQ,exp,max_exp);
    let nonzero=e.cmp(pred::NE,fraction,zero); let nan=e.and_condition(special,nonzero);
    let hidden=e.word(0x100000); let mant=e.bin(Bin::Or,frac,hidden);
    let pivot=e.word(1043); let mask=e.word(31);
    let left=e.bin(Bin::Sub,exp,pivot); let left=e.bin(Bin::And,left,mask);
    let right=e.bin(Bin::Sub,pivot,exp); let right=e.bin(Bin::And,right,mask);
    let upper=e.bin(Bin::Shl,mant,left);
    let inverse=e.bin(Bin::Sub,zero,left); let inverse=e.bin(Bin::And,inverse,mask);
    let lower=e.bin(Bin::LShr,lo,inverse);
    let left_zero=e.cmp(pred::EQ,left,zero); let lower=e.select(left_zero,zero,lower);
    let joined=e.bin(Bin::Or,upper,lower);
    let small=e.bin(Bin::LShr,mant,right);
    let rightward=e.cmp(pred::IULT,exp,pivot); let value=e.select(rightward,small,joined);
    let one=e.word(1023); let tiny=e.cmp(pred::IULT,exp,one);
    let value=e.select(tiny,zero,value);
    let value=if unsigned {
        let limit=e.word(1055); let max=e.word(0xffffffff);
        let overflow=e.cmp(pred::IUGE,exp,limit); let value=e.select(overflow,max,value);
        e.select(negative,zero,value)
    }else{
        let limit=e.word(1054); let max=e.word(0x7fffffff); let min=e.word(0x80000000);
        let overflow=e.cmp(pred::IUGE,exp,limit);
        let neg=e.bin(Bin::Sub,zero,value); let value=e.select(negative,neg,value);
        let saturated=e.select(negative,min,max); e.select(overflow,saturated,value)
    };
    e.select(nan,zero,value)
}


/// Shift a two-dword word left by 0..63. Every emitted dword shift is
/// explicitly masked; even unselected DXIL expressions remain defined.
fn f64_pair_shl<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,n:E::Word)->(E::Word,E::Word) {
    let zero=e.word(0); let k31=e.word(31); let k32=e.word(32);
    let sh=e.bin(Bin::And,n,k31);
    let inv=e.bin(Bin::Sub,zero,sh); let inv=e.bin(Bin::And,inv,k31);
    let low=e.bin(Bin::Shl,lo,sh); let high=e.bin(Bin::Shl,hi,sh);
    let cross=e.bin(Bin::LShr,lo,inv);
    let no_shift=e.cmp(pred::EQ,sh,zero); let cross=e.select(no_shift,zero,cross);
    let high=e.bin(Bin::Or,high,cross);
    let wide=e.cmp(pred::IUGE,n,k32);
    (e.select(wide,zero,low),e.select(wide,low,high))
}

/// FREXP on binary64. The two leading-zero counts are supplied by the
/// backend (DXIL firstBitHi); a zero word's count is not used for its value.
/// Preserve signed zeros and special encodings, as in the half/f32 recipe.
fn f64_frexp<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,lzlo:E::Word,lzhi:E::Word)->(E::Word,E::Word,E::Word) {
    let zero=e.word(0); let signmask=e.word(0x80000000); let fracmask=e.word(0xfffff);
    let k20=e.word(20); let k11=e.word(11); let k21=e.word(21); let max=e.word(2047);
    let sign=e.bin(Bin::And,hi,signmask); let frac=e.bin(Bin::And,hi,fracmask);
    let exp=e.bin(Bin::LShr,hi,k20); let exp=e.bin(Bin::And,exp,max);
    let sub=e.cmp(pred::EQ,exp,zero); let high_empty=e.cmp(pred::EQ,frac,zero);
    let any=e.bin(Bin::Or,frac,lo); let empty=e.cmp(pred::EQ,any,zero);
    let is_zero=e.and_condition(sub,empty); let special=e.cmp(pred::EQ,exp,max);
    let special=e.or_condition(special,is_zero);
    let low_shift=e.bin(Bin::Add,lzlo,k21); let high_shift=e.bin(Bin::Sub,lzhi,k11);
    let shift=e.select(high_empty,low_shift,high_shift);
    let k63=e.word(63); let shift=e.bin(Bin::And,shift,k63);
    let (normlo,normhi)=f64_pair_shl(e,lo,frac,shift);
    let normhi=e.bin(Bin::And,normhi,fracmask);
    let outlo=e.select(sub,normlo,lo); let outhi=e.select(sub,normhi,frac);
    let fixed=e.word(0x3fe00000); let outhi=e.bin(Bin::Or,outhi,fixed);
    let outhi=e.bin(Bin::Or,outhi,sign);
    let bias=e.word(1022); let normal_exp=e.bin(Bin::Sub,exp,bias);
    let sub_bias=e.word((-1021i32) as u32); let sub_exp=e.bin(Bin::Sub,sub_bias,shift);
    let out_exp=e.select(sub,sub_exp,normal_exp);
    (e.select(special,lo,outlo),e.select(special,hi,outhi),e.select(special,zero,out_exp))
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum F64Integral { Trunc, Ceil, Floor, Nearest }
impl F64Integral {
    fn decode(op:Operation)->Option<Self> {
        Some(match op {
            Operation::VTruncF64=>Self::Trunc,
            Operation::VCeilF64=>Self::Ceil,
            Operation::VFloorF64=>Self::Floor,
            Operation::VRndneF64=>Self::Nearest,
            _=>return None,
        })
    }
}

/// Exact integral rounding on binary64 encodings, with no host floating
/// point operation. This unmodified preserve-denorm path also preserves NaN
/// payloads and signed zeros. Values >= 2^52 are already integral.
fn f64_integral<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,mode:F64Integral)->(E::Word,E::Word) {
    let zero=e.word(0); let one=e.word(1); let ones=e.word(u32::MAX);
    let signmask=e.word(0x80000000); let absmask=e.word(0x7fffffff);
    let k20=e.word(20); let sign=e.bin(Bin::And,hi,signmask);
    let mag=e.bin(Bin::And,hi,absmask); let negative=e.cmp(pred::NE,sign,zero);
    let exp=e.bin(Bin::LShr,mag,k20);
    let pivot=e.word(1075); let bias=e.word(1023);
    let tiny=e.cmp(pred::IULT,exp,bias); let integral=e.cmp(pred::IUGE,exp,pivot);
    let n=e.bin(Bin::Sub,pivot,exp); let k63=e.word(63); let n=e.bin(Bin::And,n,k63);
    let (unitlo,unithi)=f64_pair_shl(e,one,zero,n);
    let masklo=e.bin(Bin::Sub,unitlo,one);
    let borrow=e.cmp(pred::EQ,unitlo,zero); let borrow=e.condition_word(borrow);
    let maskhi=e.bin(Bin::Sub,unithi,borrow);
    let remlo=e.bin(Bin::And,lo,masklo); let remhi=e.bin(Bin::And,mag,maskhi);
    let any=e.bin(Bin::Or,remlo,remhi); let fractional=e.cmp(pred::NE,any,zero);
    let keep_lo=e.bin(Bin::Xor,masklo,ones); let keep_hi=e.bin(Bin::Xor,maskhi,ones);
    let base_lo=e.bin(Bin::And,lo,keep_lo); let base_hi=e.bin(Bin::And,mag,keep_hi);
    let half_n=e.bin(Bin::Sub,n,one); let half_n=e.bin(Bin::And,half_n,k63);
    let (halflo,halfhi)=f64_pair_shl(e,one,zero,half_n);
    let hgt=e.cmp(pred::IUGT,remhi,halfhi); let heq=e.cmp(pred::EQ,remhi,halfhi);
    let lgt=e.cmp(pred::IUGT,remlo,halflo); let leq=e.cmp(pred::EQ,remlo,halflo);
    let gt=e.and_condition(heq,lgt); let gt=e.or_condition(hgt,gt);
    let tie=e.and_condition(heq,leq);
    let oddlo=e.bin(Bin::And,lo,unitlo); let oddhi=e.bin(Bin::And,mag,unithi);
    let odd=e.bin(Bin::Or,oddlo,oddhi); let odd=e.cmp(pred::NE,odd,zero);
    let tieup=e.and_condition(tie,odd); let nearest=e.or_condition(gt,tieup);
    let any=e.bin(Bin::Or,mag,lo); let nonzero=e.cmp(pred::NE,any,zero);
    let half=e.word(0x3fe00000); let above=e.cmp(pred::IUGT,mag,half);
    let at=e.cmp(pred::EQ,mag,half); let low_nz=e.cmp(pred::NE,lo,zero);
    let above_low=e.and_condition(at,low_nz); let above=e.or_condition(above,above_low);
    let (up,tiny_up)=match mode {
        F64Integral::Trunc=>(e.cmp(pred::NE,zero,zero),e.cmp(pred::NE,zero,zero)),
        F64Integral::Ceil=>{let positive=e.not_condition(negative); (e.and_condition(fractional,positive),e.and_condition(nonzero,positive))},
        F64Integral::Floor=>(e.and_condition(fractional,negative),e.and_condition(nonzero,negative)),
        F64Integral::Nearest=>(nearest,above),
    };
    let addlo=e.select(up,unitlo,zero); let addhi=e.select(up,unithi,zero);
    let outlo=e.bin(Bin::Add,base_lo,addlo); let carry=e.cmp(pred::IULT,outlo,base_lo);
    let carry=e.condition_word(carry); let outhi=e.bin(Bin::Add,base_hi,addhi);
    let outhi=e.bin(Bin::Add,outhi,carry);
    let one_f64=e.word(0x3ff00000); let tiny_hi=e.select(tiny_up,one_f64,zero);
    let outlo=e.select(tiny,zero,outlo); let outhi=e.select(tiny,tiny_hi,outhi);
    let outhi=e.bin(Bin::Or,outhi,sign);
    (e.select(integral,lo,outlo),e.select(integral,hi,outhi))
}


/// Right shift of a two-word significand, for counts 0..63. All eager
/// shifts are defined even when the selected path uses the other word.
fn f64_pair_shr<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,n:E::Word)->(E::Word,E::Word) {
    let z=e.word(0); let k31=e.word(31); let k32=e.word(32);
    let sh=e.bin(Bin::And,n,k31); let inv=e.bin(Bin::Sub,z,sh); let inv=e.bin(Bin::And,inv,k31);
    let l=e.bin(Bin::LShr,lo,sh); let h=e.bin(Bin::LShr,hi,sh);
    let cross=e.bin(Bin::Shl,hi,inv); let same=e.cmp(pred::EQ,sh,z);
    let cross=e.select(same,z,cross); let l=e.bin(Bin::Or,l,cross);
    let wide=e.cmp(pred::IUGE,n,k32);
    (e.select(wide,h,l),e.select(wide,z,h))
}

fn flush_f64<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word)->(E::Word,E::Word) {
    let z=e.word(0); let sign=e.word(0x80000000); let mask=e.word(0x7ff00000);
    let exp=e.bin(Bin::And,hi,mask); let sub=e.cmp(pred::EQ,exp,z);
    let sign=e.bin(Bin::And,hi,sign);
    (e.select(sub,z,lo),e.select(sub,sign,hi))
}

/// Binary64 scaling, with one rounding of the exact significand. Uses
/// only i32 instructions and bounded shifts, including on underflow.
fn ldexp_f64_words<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,n:E::Word,
    lzlo:E::Word,lzhi:E::Word,round:u8,denorm:u8)->(E::Word,E::Word) {
    let z=e.word(0); let one=e.word(1); let k20=e.word(20); let k11=e.word(11); let k21=e.word(21);
    let fm=e.word(0xfffff); let sm=e.word(0x80000000); let em=e.word(2047); let hidden=e.word(0x100000);
    let frac=e.bin(Bin::And,hi,fm); let sign=e.bin(Bin::And,hi,sm);
    let exp=e.bin(Bin::LShr,hi,k20); let exp=e.bin(Bin::And,exp,em);
    let sub=e.cmp(pred::EQ,exp,z); let special=e.cmp(pred::EQ,exp,em);
    let any=e.bin(Bin::Or,lo,frac); let empty=e.cmp(pred::EQ,any,z);
    let iszero=e.and_condition(sub,empty); let negative=e.cmp(pred::NE,sign,z);
    let high_empty=e.cmp(pred::EQ,frac,z);
    let shlo=e.bin(Bin::Add,lzlo,k21); let shhi=e.bin(Bin::Sub,lzhi,k11);
    let sh=e.select(high_empty,shlo,shhi); let k63=e.word(63); let sh=e.bin(Bin::And,sh,k63);
    let (sl,shigh)=f64_pair_shl(e,lo,frac,sh);
    let normal_hi=e.bin(Bin::Or,frac,hidden);
    let sigl=e.select(sub,sl,lo); let sigh=e.select(sub,shigh,normal_hi);
    let subexp=e.bin(Bin::Sub,one,sh); let exp=e.select(sub,subexp,exp);
    let low=e.word((-4096i32) as u32); let high=e.word(4096);
    let below=e.cmp(pred::SLT,n,low); let above=e.cmp(pred::SGT,n,high);
    let n=e.select(below,low,n); let n=e.select(above,high,n);
    let target=e.bin(Bin::Add,exp,n); let tiny=e.cmp(pred::SLE,target,z);
    let over=e.cmp(pred::SGE,target,em);
    let normal=e.bin(Bin::Shl,target,k20); let f=e.bin(Bin::And,sigh,fm); let normal=e.bin(Bin::Or,normal,f);
    let dist=e.bin(Bin::Sub,one,target); let maxdist=e.word(54);
    let small=e.cmp(pred::SLT,dist,one); let large=e.cmp(pred::SGT,dist,maxdist);
    let dist=e.select(small,one,dist); let dist=e.select(large,maxdist,dist);
    let (tl,th)=f64_pair_shr(e,sigl,sigh,dist);
    let (backl,backh)=f64_pair_shl(e,tl,th,dist);
    let rl=e.bin(Bin::Xor,sigl,backl); let rh=e.bin(Bin::Xor,sigh,backh);
    let rem=e.bin(Bin::Or,rl,rh); let inexact=e.cmp(pred::NE,rem,z);
    let hdist=e.bin(Bin::Sub,dist,one); let (hl,hh)=f64_pair_shl(e,one,z,hdist);
    let hgt=e.cmp(pred::IUGT,rh,hh); let heq=e.cmp(pred::EQ,rh,hh);
    let lgt=e.cmp(pred::IUGT,rl,hl); let leq=e.cmp(pred::EQ,rl,hl);
    let more=e.and_condition(heq,lgt); let more=e.or_condition(hgt,more);
    let tie=e.and_condition(heq,leq); let odd=e.bin(Bin::And,tl,one); let odd=e.cmp(pred::NE,odd,z);
    let tie=e.and_condition(tie,odd);
    let inc=match round {0=>e.or_condition(more,tie),1=>{let pos=e.not_condition(negative);e.and_condition(pos,inexact)},2=>e.and_condition(negative,inexact),_=>e.cmp(pred::NE,z,z)};
    let inc=e.condition_word(inc); let rl=e.bin(Bin::Add,tl,inc); let carry=e.cmp(pred::IULT,rl,tl);
    let carry=e.condition_word(carry); let rh=e.bin(Bin::Add,th,carry);
    // A rounded subnormal can reach the smallest normal. Do not flush it.
    let (rl,rh)=if denorm&2==0 {let normal=e.cmp(pred::IUGE,rh,hidden);(e.select(normal,rl,z),e.select(normal,rh,z))}else{(rl,rh)};
    let inf=e.word(0x7ff00000); let largest=e.word(0x7fefffff); let ones=e.word(u32::MAX);
    let toinf=match round {0=>e.cmp(pred::EQ,z,z),1=>e.not_condition(negative),2=>negative,_=>e.cmp(pred::NE,z,z)};
    let ol=e.select(toinf,z,ones); let oh=e.select(toinf,inf,largest);
    let outl=e.select(tiny,rl,sigl); let outh=e.select(tiny,rh,normal);
    let outl=e.select(over,ol,outl); let outh=e.select(over,oh,outh);
    let outh=e.bin(Bin::Or,outh,sign);
    let inputzero=if denorm&1==0 {sub}else{iszero};
    let outl=e.select(inputzero,z,outl); let outh=e.select(inputzero,sign,outh);
    (e.select(special,lo,outl),e.select(special,hi,outh))
}

/// Binary64 min/max, including the guest IEEE signaling-NaN rule.
fn f64_minmax<E:Scalar32Emitter>(e:&mut E,a:(E::Word,E::Word),b:(E::Word,E::Word),max:bool,ieee:bool)->(E::Word,E::Word) {
    let z=e.word(0); let one=e.word(1); let quiet=e.word(0x80000); let abs=e.word(0x7fffffff);
    let ac=float64_class(e,a.0,a.1); let bc=float64_class(e,b.0,b.1);
    let an=e.cmp(pred::IULE,ac,one); let bn=e.cmp(pred::IULE,bc,one);
    let pick=float64_compare(e,if max {Relation::Gt}else{Relation::Lt},a,b,false).unwrap();
    let am=e.bin(Bin::And,a.1,abs); let bm=e.bin(Bin::And,b.1,abs);
    let aa=e.bin(Bin::Or,a.0,am); let bb=e.bin(Bin::Or,b.0,bm);
    let both=e.bin(Bin::Or,aa,bb); let zeros=e.cmp(pred::EQ,both,z);
    let zero_hi=e.bin(if max{Bin::And}else{Bin::Or},a.1,b.1);
    let lo=e.select(pick,a.0,b.0); let hi=e.select(pick,a.1,b.1);
    let lo=e.select(zeros,z,lo); let hi=e.select(zeros,zero_hi,hi);
    let lo=e.select(bn,a.0,lo); let hi=e.select(bn,a.1,hi);
    let lo=e.select(an,b.0,lo); let hi=e.select(an,b.1,hi);
    if ieee {
        let asn=e.cmp(pred::EQ,ac,z); let bsn=e.cmp(pred::EQ,bc,z);
        let aq=e.bin(Bin::Or,a.1,quiet); let bq=e.bin(Bin::Or,b.1,quiet);
        let lo=e.select(bsn,b.0,lo); let hi=e.select(bsn,bq,hi);
        (e.select(asn,a.0,lo),e.select(asn,aq,hi))
    }else{(lo,hi)}
}


/// Binary64 special cases for division. All comparisons are on IEEE words,
/// so NaN payloads and signed zero are not changed by host float transforms.
fn div_fixup_f64<E:Scalar32Emitter>(e:&mut E,q:(E::Word,E::Word),d:(E::Word,E::Word),n:(E::Word,E::Word),round:u8)->(E::Word,E::Word) {
    let z=e.word(0); let one=e.word(1); let sm=e.word(0x80000000); let am=e.word(0x7fffffff);
    let inf=e.word(0x7ff00000); let quiet=e.word(0x80000); let invalid_hi=e.word(0xfff80000);
    let sign=e.bin(Bin::Xor,d.1,n.1); let sign=e.bin(Bin::And,sign,sm);
    let da=e.bin(Bin::And,d.1,am); let na=e.bin(Bin::And,n.1,am);
    let qa=e.bin(Bin::And,q.1,am); let qh=e.bin(Bin::Or,qa,sign);
    let dh=e.bin(Bin::Or,da,d.0); let nh=e.bin(Bin::Or,na,n.0);
    let dz=e.cmp(pred::EQ,dh,z); let nz=e.cmp(pred::EQ,nh,z);
    let dc=float64_class(e,d.0,d.1); let nc=float64_class(e,n.0,n.1);
    let dn=e.cmp(pred::IULE,dc,one); let nn=e.cmp(pred::IULE,nc,one);
    let deq=e.cmp(pred::EQ,da,inf); let neq=e.cmp(pred::EQ,na,inf);
    let dl0=e.cmp(pred::EQ,d.0,z); let nl0=e.cmp(pred::EQ,n.0,z);
    let di=e.and_condition(deq,dl0); let ni=e.and_condition(neq,nl0);
    let zz=e.and_condition(dz,nz); let ii=e.and_condition(di,ni); let invalid=e.or_condition(zz,ii);
    let tozero=e.or_condition(di,nz); let toinf=e.or_condition(dz,ni);
    let sh=e.word(20); let de=e.bin(Bin::LShr,da,sh); let ne=e.bin(Bin::LShr,na,sh);
    let diff=e.bin(Bin::Sub,ne,de); let limit=e.word((-1075i32) as u32);
    let under=e.cmp(pred::SLT,diff,limit);
    let negative=e.cmp(pred::NE,sign,z);
    let min_sub=match round {1=>e.not_condition(negative),2=>negative,_=>e.cmp(pred::NE,z,z)};
    let underlo=e.condition_word(min_sub);
    let signed_inf=e.bin(Bin::Or,sign,inf);
    let lo=e.select(under,underlo,q.0); let hi=e.select(under,sign,qh);
    let lo=e.select(tozero,z,lo); let hi=e.select(tozero,sign,hi);
    let lo=e.select(toinf,z,lo); let hi=e.select(toinf,signed_inf,hi);
    let lo=e.select(invalid,z,lo); let hi=e.select(invalid,invalid_hi,hi);
    let dquiet=e.bin(Bin::Or,d.1,quiet); let nquiet=e.bin(Bin::Or,n.1,quiet);
    let lo=e.select(dn,d.0,lo); let hi=e.select(dn,dquiet,hi);
    (e.select(nn,n.0,lo),e.select(nn,nquiet,hi))
}

/// DIV_SCALE priority table. `recip_sub` and `quotient_sub` classify the
/// rounded binary64 reciprocal and quotient, including the mantissa at the
/// normal/subnormal boundary. These predicates are supplied by the backend.
fn div_scale_f64_flags<E:Scalar32Emitter>(e:&mut E,a:(E::Word,E::Word),d:(E::Word,E::Word),n:(E::Word,E::Word),recip_sub:E::Condition,quotient_sub:E::Condition)->(E::Word,E::Condition,E::Condition) {
    let z=e.word(0); let one=e.word(1); let am=e.word(0x7fffffff); let sh=e.word(20);
    let dh=e.bin(Bin::And,d.1,am); let nh=e.bin(Bin::And,n.1,am);
    let dm=e.bin(Bin::Or,dh,d.0); let nm=e.bin(Bin::Or,nh,n.0);
    let dz=e.cmp(pred::EQ,dm,z); let nz=e.cmp(pred::EQ,nm,z); let zero=e.or_condition(dz,nz);
    let de=e.bin(Bin::LShr,dh,sh); let ne=e.bin(Bin::LShr,nh,sh);
    let diff=e.bin(Bin::Sub,ne,de); let k768=e.word(768); let near_max=e.cmp(pred::SGE,diff,k768);
    let den_sub=e.cmp(pred::EQ,de,z); let k53=e.word(53); let tiny_num=e.cmp(pred::IULE,ne,k53);
    let eqd=float64_compare(e,Relation::Eq,a,d,false).unwrap();
    let eqn=float64_compare(e,Relation::Eq,a,n,false).unwrap();
    let both=e.and_condition(recip_sub,quotient_sub);
    let up=e.word(128); let down=e.word((-128i32) as u32);
    let only_den=e.select(eqd,up,z); let only_num=e.select(eqn,up,z);
    let shift=e.select(tiny_num,up,z); let shift=e.select(quotient_sub,only_num,shift);
    let shift=e.select(recip_sub,down,shift); let shift=e.select(both,only_den,shift);
    let shift=e.select(den_sub,up,shift); let shift=e.select(near_max,only_den,shift);
    let flag=e.or_condition(both,quotient_sub); let no=e.cmp(pred::NE,z,z);
    let flag=e.select_condition(recip_sub,both,flag);
    let flag=e.select_condition(den_sub,no,flag); let yes=e.cmp(pred::EQ,z,z);
    let flag=e.select_condition(near_max,yes,flag);
    // Non-finite inputs do not require the finite scaling sequence.
    let dc=float64_class(e,d.0,d.1); let nc=float64_class(e,n.0,n.1);
    let ds=e.cmp(pred::IULE,dc,one); let ns=e.cmp(pred::IULE,nc,one);
    let max=e.word(2047); let di=e.cmp(pred::EQ,de,max); let ni=e.cmp(pred::EQ,ne,max);
    let special=e.or_condition(ds,ns); let special=e.or_condition(special,di); let special=e.or_condition(special,ni);
    let skip=e.or_condition(special,zero);
    (e.select(skip,z,shift),e.select_condition(skip,no,flag),zero)
}

/// Saturate a binary64 value without introducing invalid floating-point
/// conversions; DXIL saturate semantics map NaN and negative zero to +0.
fn saturate_f64_words<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word)->(E::Word,E::Word) {
    let z=e.word(0); let one=e.word(1); let onehi=e.word(0x3ff00000);
    let cl=float64_class(e,lo,hi); let nan=e.cmp(pred::IULE,cl,one);
    let neg=e.cmp(pred::SLT,hi,z); let low=e.or_condition(nan,neg);
    let above=float64_compare(e,Relation::Gt,(lo,hi),(z,onehi),false).unwrap();
    let lo=e.select(above,z,lo); let hi=e.select(above,onehi,hi);
    (e.select(low,z,lo),e.select(low,z,hi))
}


/// Fractional bits of 2/pi, most significant word first. The ISA describes
/// a 53-bit sliding window, truncation and an exponent-dependent scale.
/// The 1184-bit table length follows the reported gfx1036 measurement
/// (xcl PR 2315); the low 17 bits of the documented 1201-bit table are
/// treated as zero. GFX10 target hardware still needs independent testing.
const TRIG_2_OVER_PI: [u32; 37] = [
    0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041,
    0xfe5163ab, 0xdebbc561, 0xb7246e3a, 0x424dd2e0, 0x06492eea, 0x09d1921c,
    0xfe1deb1c, 0xb129a73e, 0xe88235f5, 0x2ebb4484, 0xe99c7026, 0xb45f7e41,
    0x3991d639, 0x835339f4, 0x9c845f8b, 0xbdf9283b, 0x1ff897ff, 0xde05980f,
    0xef2f118b, 0x5a0a6d1f, 0x6d367ecf, 0x27cb09b7, 0x4f463f66, 0x9e5fea2d,
    0x7527bac7, 0xebe5f17b, 0x3d0739f7, 0x8a5292ea, 0x6bfb5fb1, 0x1f8d5d08,
    0x56033046,
];

fn trig_table_word<E:Scalar32Emitter>(e:&mut E,index:E::Word)->E::Word {
    let mut value=e.word(0);
    for (i,&word) in TRIG_2_OVER_PI.iter().enumerate() {
        let k=e.word(i as u32); let hit=e.cmp(pred::EQ,index,k);
        let word=e.word(word); value=e.select(hit,word,value);
    }
    value
}

/// Return the selected unsigned 53-bit significand and signed scale.
/// All shifts are defined, including windows past the end of the table.
fn trig_preop_window<E:Scalar32Emitter>(e:&mut E,source_hi:E::Word,segment:E::Word)->(E::Word,E::Word,E::Word) {
    let zero=e.word(0); let one=e.word(1); let two=e.word(2);
    let k31=e.word(31); let k5=e.word(5); let k20=e.word(20);
    let mask=e.word(2047); let exp=e.bin(Bin::LShr,source_hi,k20);
    let exp=e.bin(Bin::And,exp,mask);
    let threshold=e.word(1077); let above=e.cmp(pred::IUGT,exp,threshold);
    let extra=e.bin(Bin::Sub,exp,threshold); let extra=e.select(above,extra,zero);
    let segment=e.bin(Bin::And,segment,k31); let k53=e.word(53);
    let shift=e.bin(Bin::Mul,segment,k53); let shift=e.bin(Bin::Add,shift,extra);
    let index=e.bin(Bin::LShr,shift,k5); let rem=e.bin(Bin::And,shift,k31);
    let index1=e.bin(Bin::Add,index,one); let index2=e.bin(Bin::Add,index,two);
    let a=trig_table_word(e,index); let b=trig_table_word(e,index1); let d=trig_table_word(e,index2);
    let inv=e.bin(Bin::Sub,zero,rem); let inv=e.bin(Bin::And,inv,k31);
    let same=e.cmp(pred::EQ,rem,zero);
    let a0=e.bin(Bin::Shl,a,rem); let a1=e.bin(Bin::LShr,b,inv); let a1=e.select(same,zero,a1);
    let a=e.bin(Bin::Or,a0,a1);
    let b0=e.bin(Bin::Shl,b,rem); let b1=e.bin(Bin::LShr,d,inv); let b1=e.select(same,zero,b1);
    let b=e.bin(Bin::Or,b0,b1);
    let k11=e.word(11); let k21=e.word(21);
    let hi=e.bin(Bin::LShr,a,k11); let low_a=e.bin(Bin::Shl,a,k21);
    let low_b=e.bin(Bin::LShr,b,k11); let lo=e.bin(Bin::Or,low_a,low_b);
    let scale=e.bin(Bin::Add,shift,k53); let scale=e.bin(Bin::Sub,zero,scale);
    let large=e.word(1968); let large=e.cmp(pred::IUGE,exp,large);
    let k128=e.word(128); let extra=e.select(large,k128,zero);
    (lo,hi,e.bin(Bin::Add,scale,extra))
}

/// Convert the unsigned 53-bit significand into binary64 exactly.
/// firstBitHi is a count from the MSB; its zero-input sentinel is unused.
fn trig_preop_integer<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,lzlo:E::Word,lzhi:E::Word)->(E::Word,E::Word) {
    let zero=e.word(0); let k21=e.word(21); let k11=e.word(11);
    let high_empty=e.cmp(pred::EQ,hi,zero); let either=e.bin(Bin::Or,lo,hi);
    let empty=e.cmp(pred::EQ,either,zero);
    let a=e.bin(Bin::Add,lzlo,k21); let b=e.bin(Bin::Sub,lzhi,k11);
    let n=e.select(high_empty,a,b); let k63=e.word(63); let n=e.bin(Bin::And,n,k63);
    let (lo,hi)=f64_pair_shl(e,lo,hi,n);
    let bias=e.word(1075); let exponent=e.bin(Bin::Sub,bias,n);
    let k20=e.word(20); let exponent=e.bin(Bin::Shl,exponent,k20);
    let mask=e.word(0xfffff); let hi=e.bin(Bin::And,hi,mask); let hi=e.bin(Bin::Or,hi,exponent);
    (e.select(empty,zero,lo),e.select(empty,zero,hi))
}
/// Finite binary64 addition in integer significand space. Three extra
/// bits plus sticky preserve the rounding decision after exponent alignment.
/// No dependence on the host floating-point rounding mode or FTZ.
trait F64AddEmitter {
    type W: Copy;
    type C: Copy;
    fn k(&mut self,x:u64)->Self::W;
    fn b(&mut self,op:Bin,a:Self::W,b:Self::W)->Self::W;
    fn c(&mut self,p:u8,a:Self::W,b:Self::W)->Self::C;
    fn s(&mut self,p:Self::C,a:Self::W,b:Self::W)->Self::W;
}
impl F64AddEmitter for Scalar32Dxil<'_> {
    type W=V; type C=V;
    fn k(&mut self,x:u64)->V {let ty=self.module.int(64);self.module.int_const(ty,x as i64)}
    fn b(&mut self,op:Bin,a:V,b:V)->V {self.module.bin(self.block,op,a,b)}
    fn c(&mut self,p:u8,a:V,b:V)->V {self.module.cmp(self.block,p,a,b)}
    fn s(&mut self,p:V,a:V,b:V)->V {self.module.select(self.block,p,a,b)}
}
fn binary64_add<E:F64AddEmitter>(e:&mut E,a:E::W,b:E::W,round:u8)->E::W {
    // These macros deliberately sequence operands before calling the emitter.
    macro_rules! k {($n:expr)=>{e.k($n)}}
    macro_rules! op {($o:ident,$a:expr,$b:expr)=>{{let a=$a;let b=$b;e.b(Bin::$o,a,b)}}}
    macro_rules! cmp {($p:ident,$a:expr,$b:expr)=>{{let a=$a;let b=$b;e.c(pred::$p,a,b)}}}
    macro_rules! pick {($p:expr,$a:expr,$b:expr)=>{{let p=$p;let a=$a;let b=$b;e.s(p,a,b)}}}
    let zero=k!(0);let one=k!(1);let sign=k!(1u64<<63);let abs=k!(0x7fff_ffff_ffff_ffff);
    let frac=k!(0x000f_ffff_ffff_ffff);let implicit=k!(1u64<<52);let expmax=k!(2047);
    let ax=op!(And,a,abs);let bx=op!(And,b,abs);
    let swap=cmp!(IULT,ax,bx);let x=pick!(swap,b,a);let y=pick!(swap,a,b);
    let xm=op!(And,x,abs);let ym=op!(And,y,abs);
    let xe=op!(LShr,xm,k!(52));let ye=op!(LShr,ym,k!(52));
    let xsub=cmp!(EQ,xe,zero);let ysub=cmp!(EQ,ye,zero);
    let mut ex=pick!(xsub,one,xe);let ey=pick!(ysub,one,ye);
    let xs=op!(Or,op!(And,xm,frac),pick!(xsub,zero,implicit));
    let ys=op!(Or,op!(And,ym,frac),pick!(ysub,zero,implicit));
    let xs=op!(Shl,xs,k!(3));let ys=op!(Shl,ys,k!(3));
    let delta=op!(Sub,ex,ey);let far=cmp!(IUGT,delta,k!(63));let sh=pick!(far,k!(63),delta);
    let aligned=op!(LShr,ys,sh);
    let restored=op!(Shl,aligned,sh);
    let sticky=cmp!(NE,restored,ys);
    let aligned=op!(Or,aligned,pick!(sticky,one,zero));
    let sx=op!(And,x,sign);let sy=op!(And,y,sign);
    let same=cmp!(EQ,sx,sy);
    let mut sig=pick!(same,op!(Add,xs,aligned),op!(Sub,xs,aligned));
    let carry=cmp!(IUGE,sig,k!(1u64<<56));
    let right=op!(Or,op!(LShr,sig,one),op!(And,sig,one));
    sig=pick!(carry,right,sig);ex=op!(Add,ex,pick!(carry,one,zero));
    // Normalize without undefined shifts. At most 55 leading positions
    // can be missing; stop at the minimum effective exponent (subnormal).
    for step in [32u64,16,8,4,2,1] {
        let small=cmp!(IULT,sig,k!(1u64<<(56-step)));
        let room=cmp!(IUGT,ex,k!(step));
        let shift=pick!(small,pick!(room,k!(step),zero),zero);
        sig=op!(Shl,sig,shift);ex=op!(Sub,ex,shift);
    }
    let tail=op!(And,sig,k!(7));let mut mant=op!(LShr,sig,k!(3));
    let lost=cmp!(NE,tail,zero);let negative=cmp!(NE,sx,zero);
    let inc=match round {
        0=>{let odd=op!(And,mant,one);let limit=op!(Sub,k!(4),odd);let up=cmp!(IUGT,tail,limit);pick!(up,one,zero)},
        1=>pick!(negative,zero,pick!(lost,one,zero)),
        2=>pick!(negative,pick!(lost,one,zero),zero),
        _=>zero,
    };
    mant=op!(Add,mant,inc);
    let carry=cmp!(IUGE,mant,k!(1u64<<53));
    mant=pick!(carry,op!(LShr,mant,one),mant);
    ex=op!(Add,ex,pick!(carry,one,zero));
    let sub=cmp!(IULT,mant,implicit);
    let encoded_exp=pick!(sub,zero,ex);
    let normal=op!(Or,op!(Shl,encoded_exp,k!(52)),op!(And,mant,frac));
    let overflow=cmp!(IUGE,ex,expmax);
    let infinity=k!(0x7ff0_0000_0000_0000);let max=k!(0x7fef_ffff_ffff_ffff);
    let overflow_word=match round {0=>infinity,1=>pick!(negative,max,infinity),2=>pick!(negative,infinity,max),_=>max};
    let magnitude=pick!(overflow,overflow_word,normal);
    let exact_zero=cmp!(EQ,sig,zero);
    let zero_sign=pick!(same,sx,if round==2{sign}else{zero});
    let result=op!(Or,pick!(exact_zero,zero,magnitude),pick!(exact_zero,zero_sign,sx));
    result
}

/// Finite binary64 product using a full 106-bit significand, split into
/// two 64-bit words. Normalize subnormals, retain guard/round/sticky bits,
/// and round exactly once, including gradual underflow and directed overflow.
fn binary64_mul<E:F64AddEmitter>(e:&mut E,a:E::W,b:E::W,round:u8)->E::W {
    macro_rules! k {($n:expr)=>{e.k($n)}}
    macro_rules! op {($o:ident,$a:expr,$b:expr)=>{{let a=$a;let b=$b;e.b(Bin::$o,a,b)}}}
    macro_rules! cmp {($p:ident,$a:expr,$b:expr)=>{{let a=$a;let b=$b;e.c(pred::$p,a,b)}}}
    macro_rules! pick {($p:expr,$a:expr,$b:expr)=>{{let p=$p;let a=$a;let b=$b;e.s(p,a,b)}}}
    let z=k!(0);let one=k!(1);let mask=k!(0x000f_ffff_ffff_ffff);let implicit=k!(1u64<<52);
    let expmask=k!(2047);let sign=op!(And,op!(Xor,a,b),k!(1u64<<63));
    let negative=cmp!(NE,sign,z);
    let ae=op!(And,op!(LShr,a,k!(52)),expmask);let be=op!(And,op!(LShr,b,k!(52)),expmask);
    let asub=cmp!(EQ,ae,z);let bsub=cmp!(EQ,be,z);
    let mut x=op!(Or,op!(And,a,mask),pick!(asub,z,implicit));
    let mut y=op!(Or,op!(And,b,mask),pick!(bsub,z,implicit));
    let empty=pick!(cmp!(EQ,x,z),one,pick!(cmp!(EQ,y,z),one,z));
    // Bias the effective exponent by 2048 to keep all intermediate
    // exponents unsigned, even products of the smallest subnormals.
    let mut ex=op!(Add,op!(Add,pick!(asub,one,ae),pick!(bsub,one,be)),k!(1025));
    for step in [32u64,16,8,4,2,1] {
        let threshold=k!(1u64<<(53-step));
        let sx=pick!(cmp!(IULT,x,threshold),k!(step),z);
        let sy=pick!(cmp!(IULT,y,threshold),k!(step),z);
        x=op!(Shl,x,sx);y=op!(Shl,y,sy);ex=op!(Sub,op!(Sub,ex,sx),sy);
    }
    let lowmask=k!(0xffff_ffff);let x0=op!(And,x,lowmask);let y0=op!(And,y,lowmask);
    let x1=op!(LShr,x,k!(32));let y1=op!(LShr,y,k!(32));
    let p0=op!(Mul,x0,y0);let cross=op!(Add,op!(Mul,x0,y1),op!(Mul,x1,y0));
    let lo=op!(Add,p0,op!(Shl,cross,k!(32)));let carry=pick!(cmp!(IULT,lo,p0),one,z);
    let hi=op!(Add,op!(Add,op!(Mul,x1,y1),op!(LShr,cross,k!(32))),carry);
    let upper=cmp!(IUGE,hi,k!(1u64<<41));
    let shift=pick!(upper,k!(50),k!(49));
    ex=op!(Add,ex,pick!(upper,one,z));
    let mut sig=op!(Or,op!(Shl,hi,op!(Sub,k!(64),shift)),op!(LShr,lo,shift));
    let restored=op!(Shl,op!(LShr,lo,shift),shift);
    sig=op!(Or,sig,pick!(cmp!(NE,restored,lo),one,z));
    let sub=cmp!(IULT,ex,k!(2049));
    let delta=pick!(sub,op!(Sub,k!(2049),ex),z);
    let n=pick!(cmp!(IUGT,delta,k!(63)),k!(63),delta);
    let shifted=op!(LShr,sig,n);let restored=op!(Shl,shifted,n);
    sig=op!(Or,shifted,pick!(cmp!(NE,restored,sig),one,z));
    ex=pick!(sub,k!(2049),ex);
    let tail=op!(And,sig,k!(7));let mant=op!(LShr,sig,k!(3));
    let lost=cmp!(NE,tail,z);
    let inc=match round {
        0=>pick!(cmp!(IUGT,tail,op!(Sub,k!(4),op!(And,mant,one))),one,z),
        1=>pick!(negative,z,pick!(lost,one,z)),
        2=>pick!(negative,pick!(lost,one,z),z),_=>z,
    };
    let mant=op!(Add,mant,inc);let carry=cmp!(IUGE,mant,k!(1u64<<53));
    let mant=pick!(carry,op!(LShr,mant,one),mant);ex=op!(Add,ex,pick!(carry,one,z));
    let encoded=pick!(cmp!(IULT,mant,implicit),z,op!(Sub,ex,k!(2048)));
    let normal=op!(Or,op!(Shl,encoded,k!(52)),op!(And,mant,mask));
    let inf=k!(0x7ff0_0000_0000_0000);let max=k!(0x7fef_ffff_ffff_ffff);
    let overflow=match round{0=>inf,1=>pick!(negative,max,inf),2=>pick!(negative,inf,max),_=>max};
    let mag=pick!(cmp!(IUGE,ex,k!(4095)),overflow,normal);
    op!(Or,sign,pick!(cmp!(NE,empty,z),z,mag))
}

#[cfg(test)]
mod nte2_directed_add_tests {
    use super::*;
    struct Cpu64;
    impl F64AddEmitter for Cpu64 {
        type W=u64;type C=bool;
        fn k(&mut self,x:u64)->u64{x}
        fn b(&mut self,op:Bin,a:u64,b:u64)->u64{match op {
            Bin::Add=>a.wrapping_add(b),Bin::Sub=>a.wrapping_sub(b),
            Bin::And=>a&b,Bin::Or=>a|b,Bin::LShr=>a>>b,Bin::Shl=>a<<b,
            Bin::Mul=>a.wrapping_mul(b),Bin::Xor=>a^b,
            _=>panic!("unexpected integer operation"),
        }}
        fn c(&mut self,p:u8,a:u64,b:u64)->bool{match p{
            pred::EQ=>a==b,pred::NE=>a!=b,pred::IULT=>a<b,
            pred::IUGT=>a>b,pred::IUGE=>a>=b,_=>panic!("unexpected predicate"),
        }}
        fn s(&mut self,p:bool,a:u64,b:u64)->u64{if p{a}else{b}}
    }
    #[test]
    fn directed_multiply_boundaries_and_native_nearest() {
        let one=1.0f64.to_bits();let half=0.5f64.to_bits();let sign=1u64<<63;
        let max=f64::MAX.to_bits();let inf=f64::INFINITY.to_bits();
        for (a,b,expected) in [(1,half,[0,1,0,0]),(1|sign,half,[sign,sign,sign|1,sign]),
            (3,half,[2,2,1,1]),(max,2.0f64.to_bits(),[inf,inf,max,max]),
            (one,1,[1;4]),(sign,max,[sign;4])] {
            for mode in 0..4 {assert_eq!(binary64_mul(&mut Cpu64,a,b,mode),expected[mode as usize]);}
        }
        let mut seed=0x1a23_87be_4a99_ef32u64;
        let mut next=||{seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
        for _ in 0..50_000 {
            let (a,b)=(next(),next());let (x,y)=(f64::from_bits(a),f64::from_bits(b));
            if x.is_finite()&&y.is_finite(){assert_eq!(binary64_mul(&mut Cpu64,a,b,0),(x*y).to_bits());}
        }
    }
    #[test]
    fn directed_add_boundaries_and_native_nearest() {
        let one=1.0f64.to_bits();let tiny=1u64;let sign=1u64<<63;
        let max=f64::MAX.to_bits();let inf=f64::INFINITY.to_bits();
        for (a,b,expected) in [
            (one,tiny,[one,one+1,one,one]),
            (one,tiny|sign,[one,one,one-1,one-1]),
            (one|sign,tiny|sign,[one|sign,one|sign,(one+1)|sign,one|sign]),
            (one,one|sign,[0,0,sign,0]),
            (max,max,[inf,inf,max,max]),
            (max|sign,max|sign,[inf|sign,max|sign,inf|sign,max|sign]),
            (1,1,[2;4]),
            (0x000f_ffff_ffff_ffff,1,[0x0010_0000_0000_0000;4]),
            (sign,sign,[sign;4]),
        ] { for mode in 0..4 {assert_eq!(binary64_add(&mut Cpu64,a,b,mode),expected[mode as usize]);} }
        let mut seed=0xa6d2_53ce_9427_a19bu64;
        let mut next=||{seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
        for _ in 0..50_000 {
            let (a,b)=(next(),next());let (x,y)=(f64::from_bits(a),f64::from_bits(b));
            if x.is_finite()&&y.is_finite(){assert_eq!(binary64_add(&mut Cpu64,a,b,0),(x+y).to_bits());}
        }
    }
}
