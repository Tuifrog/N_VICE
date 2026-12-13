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
        let k0 = e.word(0);
        let k1 = e.word(1);
        let sign_mask = e.word(0x8000_0000);
        let sign = e.bin(Bin::And, hi, sign_mask);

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
        let sub_inc = e.select(sub_round, k1, k0);
        let sub_body = e.bin(Bin::Add, sub_m, sub_inc);
        let sub_res = e.bin(Bin::Or, sign, sub_body);

        // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
        let k873 = e.word(873);
        let eq873 = e.cmp(pred::EQ, exp64, k873);
        let round_min = e.and_condition(eq873, frac_nz);
        let min_bit = e.select(round_min, k1, k0);
        let under_res = e.bin(Bin::Or, sign, min_bit);

        // Overflow / Inf / NaN: exp64 >= 1151.
        let is_exp_all = e.cmp(pred::EQ, exp64, k7ff);
        let is_nan = e.and_condition(is_exp_all, frac_nz);
        let inf_bits = e.word(0x7F80_0000);
        let qnan_bits = e.word(0x7FC0_0000);
        let nan_body = e.bin(Bin::Or, qnan_bits, m23);
        let over_body = e.select(is_nan, nan_body, inf_bits);
        let over_res = e.bin(Bin::Or, sign, over_body);

        // Select final result by exponent range.
        let k874 = e.word(874);
        let k1151 = e.word(1151);
        let is_under = e.cmp(pred::IULT, exp64, k874);
        let is_sub = e.cmp(pred::IULT, exp64, k897);
        let is_over = e.cmp(pred::IUGE, exp64, k1151);
        let r = e.select(is_over, over_res, norm_res);
        let r = e.select(is_sub, sub_res, r);
        e.select(is_under, under_res, r)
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
                let op=if signed{Cast::SiToFp}else{Cast::UiToFp};
                let r=l.s.m.cast(c,op,a,l.s.t.f32);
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
