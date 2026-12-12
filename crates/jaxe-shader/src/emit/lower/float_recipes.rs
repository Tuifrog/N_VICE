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
