// Word-local integer semantics for production VALU. Operand decoding, SDWA,
// DPP, predication and register writes stay with the caller. No host-specific
// intrinsics or register state are needed by these recipes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntegerRecipe {
    Chain(Bin,Bin), ShiftChain(Bin,bool), Mul24(bool,bool), Insert,
    Align(bool), BitMask, MinMax3(bool,u8),
}
impl IntegerRecipe {
    fn decode(opcode:Operation)->Option<(Self,usize)> {
        use IntegerRecipe::*;
        Some(match opcode {
            Operation::VLshlAddU32 => (ShiftChain(Bin::Add,false),3),
            Operation::VLshlOrB32 => (ShiftChain(Bin::Or,false),3),
            Operation::VAddLshlU32 => (ShiftChain(Bin::Add,true),3),
            Operation::VAndOrB32 => (Chain(Bin::And,Bin::Or),3),
            Operation::VOr3B32 => (Chain(Bin::Or,Bin::Or),3),
            Operation::VXadU32 => (Chain(Bin::Xor,Bin::Add),3),
            Operation::VAdd3U32 => (Chain(Bin::Add,Bin::Add),3),
            Operation::VXor3B32 => (Chain(Bin::Xor,Bin::Xor),3),
            Operation::VMulU32U24 => (Mul24(false,false),2),
            Operation::VMulI32I24 => (Mul24(true,false),2),
            Operation::VMadU32U24 => (Mul24(false,true),3),
            Operation::VMadI32I24 => (Mul24(true,true),3),
            Operation::VBfiB32 => (Insert,3),
            Operation::VAlignbitB32 => (Align(false),3),
            Operation::VAlignbyteB32 => (Align(true),3),
            Operation::VBfmB32 | Operation::SBfmB32 => (BitMask,2),
            Operation::VMin3U32 => (MinMax3(false,0),3),
            Operation::VMax3U32 => (MinMax3(false,1),3),
            Operation::VMed3U32 => (MinMax3(false,2),3),
            Operation::VMin3I32 => (MinMax3(true,0),3),
            Operation::VMax3I32 => (MinMax3(true,1),3),
            Operation::VMed3I32 => (MinMax3(true,2),3),
            _ => return None,
        })
    }
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,d:Option<E::Word>)->E::Word {
        use IntegerRecipe::*;
        let third=||d.expect("third integer operand");
        let m31=|e:&mut E,x|{let mask=e.word(31);e.bin(Bin::And,x,mask)};
        match self {
            Chain(first,second)=>{let t=e.bin(first,a,b);e.bin(second,t,third())}
            ShiftChain(op,shift_last)=>{
                if shift_last {
                    let t=e.bin(op,a,b);let sh=m31(e,third());e.bin(Bin::Shl,t,sh)
                } else {
                    let sh=m31(e,b);let t=e.bin(Bin::Shl,a,sh);e.bin(op,t,third())
                }
            }
            Mul24(signed,accumulate)=>{
                let sh=e.word(8);let op=if signed {Bin::AShr}else{Bin::LShr};
                let a=e.bin(Bin::Shl,a,sh);let a=e.bin(op,a,sh);
                let b=e.bin(Bin::Shl,b,sh);let b=e.bin(op,b,sh);
                let m=e.bin(Bin::Mul,a,b);
                if accumulate {e.bin(Bin::Add,m,third())}else{m}
            }
            Insert=>{
                let ones=e.word(u32::MAX);let inv=e.bin(Bin::Xor,a,ones);
                let x=e.bin(Bin::And,a,b);let y=e.bin(Bin::And,inv,third());
                e.bin(Bin::Or,x,y)
            }
            Align(byte)=>{
                // Mesa's ISA errata reports a two-bit byte index,
                // unlike the ambiguous five-bit description in the ISA
                // manual. Preserve the pre-migration hardware policy.
                let sh=if byte {
                    let three=e.word(3);
                    let n=e.bin(Bin::And,third(),three);
                    e.bin(Bin::Shl,n,three)
                }else{m31(e,third())};
                let k32=e.word(32);let lo=e.bin(Bin::LShr,b,sh);
                let left=e.bin(Bin::Sub,k32,sh);let left=m31(e,left);
                let hi=e.bin(Bin::Shl,a,left);let zero=e.word(0);
                let none=e.cmp(pred::EQ,sh,zero);let hi=e.select(none,zero,hi);
                e.bin(Bin::Or,lo,hi)
            }
            BitMask=>{
                let a=m31(e,a);let b=m31(e,b);let one=e.word(1);
                let m=e.bin(Bin::Shl,one,a);let m=e.bin(Bin::Sub,m,one);
                e.bin(Bin::Shl,m,b)
            }
            MinMax3(signed,kind)=>{
                let (lt,gt)=if signed {(pred::SLT,pred::SGT)}else{(pred::IULT,pred::IUGT)};
                let pick=|e:&mut E,p,x,y|{let t=e.cmp(p,x,y);e.select(t,x,y)};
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


/// Extract a field with masked offset and saturating width. No generated
/// LLVM shift has an out-of-range count, including width 0 or >= 32.
fn extract_word<E:Scalar32Emitter>(e:&mut E,a:E::Word,off:E::Word,width:E::Word,signed:bool)->E::Word {
    let k31=e.word(31); let k32=e.word(32);
    let zero=e.word(0); let one=e.word(1); let ones=e.word(u32::MAX);
    let off=e.bin(Bin::And,off,k31);
    let shifted=e.bin(if signed {Bin::AShr}else{Bin::LShr},a,off);
    let full=e.cmp(pred::IUGE,width,k32);
    let w=e.bin(Bin::And,width,k31);
    let mask=e.bin(Bin::Shl,one,w);
    let mask=e.bin(Bin::Sub,mask,one);
    let mask=e.select(full,ones,mask);
    let result=e.bin(Bin::And,shifted,mask);
    if !signed {return result;}
    let left=e.bin(Bin::Sub,k32,w);
    let left=e.bin(Bin::And,left,k31);
    let t=e.bin(Bin::Shl,result,left);
    let t=e.bin(Bin::AShr,t,left);
    let is0=e.cmp(pred::EQ,w,zero);
    let keep=e.or_condition(full,is0);
    e.select(keep,result,t)
}

/// PERM uses src1 as the low dword. Selectors 0..7 pick bytes;
/// 8..11 replicate sign bits 15/31; 12 is zero; 13..255 are 0xff.
/// Constant and dynamic selectors share the same semantics while retaining
/// the compact static path for literal selectors.
fn permute_word<E:Scalar32Emitter>(e:&mut E,a:E::Word,b:E::Word,selector:Result<u32,E::Word>)->E::Word {
    let zero=e.word(0); let ff=e.word(255); let mut result=zero;
    if let Ok(sel)=selector {
        for i in 0..4u32 {
            let pick=(sel>>(8*i))&255;
            let byte=match pick {
                0..=7=>{
                    let word=if pick<4 {b}else{a};
                    let shift=e.word((pick&3)*8);
                    let x=e.bin(Bin::LShr,word,shift);
                    e.bin(Bin::And,x,ff)
                }
                8..=11=>{
                    let word=if pick<10 {b}else{a};
                    let left=e.word(if pick&1==0 {16}else{0});
                    let x=e.bin(Bin::Shl,word,left);
                    let k31=e.word(31);
                    let x=e.bin(Bin::AShr,x,k31);
                    e.bin(Bin::And,x,ff)
                }
                12=>continue,
                _=>ff,
            };
            let at=e.word(8*i);
            let byte=e.bin(Bin::Shl,byte,at);
            result=e.bin(Bin::Or,result,byte);
        }
        return result;
    }
    let sv=selector.err().expect("dynamic selector");
    let four=e.word(4); let three=e.word(3); let two=e.word(2);
    let one=e.word(1); let k16=e.word(16); let k31=e.word(31);
    let k8=e.word(8); let k12=e.word(12);
    for i in 0..4u32 {
        let at=e.word(8*i);
        let sel=e.bin(Bin::LShr,sv,at);
        let sel=e.bin(Bin::And,sel,ff);
        let high=e.bin(Bin::And,sel,four);
        let high=e.cmp(pred::NE,high,zero);
        let word=e.select(high,a,b);
        let index=e.bin(Bin::And,sel,three);
        let bits=e.bin(Bin::Shl,index,three);
        let x=e.bin(Bin::LShr,word,bits);
        let byte=e.bin(Bin::And,x,ff);
        // Instead of four independent sign tests, bit 1 picks the
        // source dword and bit 0 picks its sign bit (15 versus 31).
        let high=e.bin(Bin::And,sel,two);
        let high=e.cmp(pred::NE,high,zero);
        let sign_word=e.select(high,a,b);
        let low_bit=e.bin(Bin::And,sel,one);
        let inverted=e.bin(Bin::Xor,low_bit,one);
        let left=e.bin(Bin::Mul,inverted,k16);
        let sign=e.bin(Bin::Shl,sign_word,left);
        let sign=e.bin(Bin::AShr,sign,k31);
        let sign=e.bin(Bin::And,sign,ff);
        let is_sign=e.cmp(pred::IUGE,sel,k8);
        let byte=e.select(is_sign,sign,byte);
        let is12=e.cmp(pred::EQ,sel,k12);
        let byte=e.select(is12,zero,byte);
        let above=e.cmp(pred::IUGT,sel,k12);
        let byte=e.select(above,ff,byte);
        let byte=e.bin(Bin::Shl,byte,at);
        result=e.bin(Bin::Or,result,byte);
    }
    result
}

/// Integer comparison predicates are shared across scalar and vector
/// instruction families. The caller handles constant and mask outcomes.
fn integer_predicate(relation:Relation,signed:bool)->Option<u8> {
    Some(match relation {
        Relation::Eq=>pred::EQ,
        Relation::Ne|Relation::Lg=>pred::NE,
        Relation::Lt if signed=>pred::SLT,
        Relation::Le if signed=>pred::SLE,
        Relation::Gt if signed=>pred::SGT,
        Relation::Ge if signed=>pred::SGE,
        Relation::Lt=>pred::IULT,
        Relation::Le=>pred::IULE,
        Relation::Gt=>pred::IUGT,
        Relation::Ge=>pred::IUGE,
        _=>return None,
    })
}


/// Shared typed shift semantics for SALU and VALU 64-bit arithmetic.
/// Keep native i64 lowering; splitting into two shifts could increase the
/// generated instruction count and change the host optimization policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WideShift { Left, LogicalRight, ArithmeticRight }
impl WideShift {
    fn decode(op:Operation)->Option<Self> {
        Some(match op {
            Operation::SLshlB64|Operation::VLshlrevB64=>Self::Left,
            Operation::SLshrB64|Operation::VLshrrevB64=>Self::LogicalRight,
            Operation::SAshrI64|Operation::VAshrrevI64=>Self::ArithmeticRight,
            _=>return None,
        })
    }
    fn emit<E:WideShiftEmitter>(self,e:&mut E,x:E::Wide,n:E::Word)->E::Wide {
        let n=e.mask_count(n);
        let op=match self {Self::Left=>Bin::Shl,Self::LogicalRight=>Bin::LShr,Self::ArithmeticRight=>Bin::AShr};
        e.shift(op,x,n)
    }
}
trait WideShiftEmitter {
    type Word:Copy;
    type Wide:Copy;
    fn mask_count(&mut self,n:Self::Word)->Self::Wide;
    fn shift(&mut self,op:Bin,x:Self::Wide,n:Self::Wide)->Self::Wide;
}
impl WideShiftEmitter for Scalar32Dxil<'_> {
    type Word=V;type Wide=V;
    fn mask_count(&mut self,n:V)->V {
        let k63=self.module.i32(63);
        let n=self.module.bin(self.block,Bin::And,n,k63);
        let ty=self.module.int(64);
        self.module.cast(self.block,Cast::ZExt,n,ty)
    }
    fn shift(&mut self,op:Bin,x:V,n:V)->V {self.module.bin(self.block,op,x,n)}
}

#[cfg(test)]
mod nte2_wide_shift_tests {
    use super::*;
    struct CpuWide;
    impl WideShiftEmitter for CpuWide {
        type Word=u32;type Wide=u64;
        fn mask_count(&mut self,n:u32)->u64 {u64::from(n&63)}
        fn shift(&mut self,op:Bin,x:u64,n:u64)->u64 {
            match op {Bin::Shl=>x<<n,Bin::LShr=>x>>n,Bin::AShr=>((x as i64)>>n)as u64,_=>panic!("wide shift")}
        }
    }
    #[test]
    fn scalar_and_vector_shifts_preserve_all_counts() {
        for (scalar,vector,kind) in [
            (Operation::SLshlB64,Operation::VLshlrevB64,WideShift::Left),
            (Operation::SLshrB64,Operation::VLshrrevB64,WideShift::LogicalRight),
            (Operation::SAshrI64,Operation::VAshrrevI64,WideShift::ArithmeticRight),
        ] {
            assert_eq!(WideShift::decode(scalar),Some(kind));
            assert_eq!(WideShift::decode(vector),Some(kind));
            for x in [0,1,0xffffffff,0x100000000,0x7fffffffffffffff,0x8000000000000000,u64::MAX,0x123456789abcdef0] {
                for n in (0..=255u32).chain([0x80000000,u32::MAX]) {
                    let expected=match kind {
                        WideShift::Left=>x.wrapping_shl(n),
                        WideShift::LogicalRight=>x.wrapping_shr(n),
                        WideShift::ArithmeticRight=>(x as i64).wrapping_shr(n) as u64,
                    };
                    assert_eq!(kind.emit(&mut CpuWide,x,n),expected);
                }
            }
        }
    }
}


/// Low-half arithmetic is shared between ordinary and packed VALU.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum HalfIntOp { Binary(Bin), Mad, Shift(Bin), MinMax(u8), MinMax3(bool,u8) }
impl HalfIntOp {
    fn decode(op:Operation)->Option<(Self,usize)> {
        use HalfIntOp::*;
        Some(match op {
            Operation::VAddNcU16|Operation::VAddNcI16|Operation::VPkAddU16|Operation::VPkAddI16=>(Binary(Bin::Add),2),
            Operation::VSubNcU16|Operation::VSubNcI16|Operation::VPkSubU16|Operation::VPkSubI16=>(Binary(Bin::Sub),2),
            Operation::VMulLoU16|Operation::VPkMulLoU16=>(Binary(Bin::Mul),2),
            Operation::VMadU16|Operation::VMadI16|Operation::VPkMadU16|Operation::VPkMadI16=>(Mad,3),
            Operation::VLshlrevB16|Operation::VPkLshlrevB16=>(Shift(Bin::Shl),2),
            Operation::VLshrrevB16|Operation::VPkLshrrevB16=>(Shift(Bin::LShr),2),
            Operation::VAshrrevI16|Operation::VPkAshrrevI16=>(Shift(Bin::AShr),2),
            Operation::VMaxU16|Operation::VPkMaxU16=>(MinMax(pred::IUGT),2),
            Operation::VMinU16|Operation::VPkMinU16=>(MinMax(pred::IULT),2),
            Operation::VMaxI16|Operation::VPkMaxI16=>(MinMax(pred::SGT),2),
            Operation::VMinI16|Operation::VPkMinI16=>(MinMax(pred::SLT),2),
            Operation::VMin3U16=>(MinMax3(false,0),3),
            Operation::VMax3U16=>(MinMax3(false,1),3),
            Operation::VMed3U16=>(MinMax3(false,2),3),
            Operation::VMin3I16=>(MinMax3(true,0),3),
            Operation::VMax3I16=>(MinMax3(true,1),3),
            Operation::VMed3I16=>(MinMax3(true,2),3),
            _=>return None,
        })
    }
    /// The caller has already selected and zero-extended each source
    /// half. Sign extension is only required for arithmetic shifts and
    /// signed comparisons; it cannot affect low-half ADD/SUB/MAD.
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,c:Option<E::Word>)->E::Word {
        let sext=|e:&mut E,x| {
            let k=e.word(16);let t=e.bin(Bin::Shl,x,k);
            e.bin(Bin::AShr,t,k)
        };
        match self {
            Self::Binary(op)=>e.bin(op,a,b),
            Self::Mad=>{
                let m=e.bin(Bin::Mul,a,b);
                e.bin(Bin::Add,m,c.expect("packed mad operand"))
            }
            Self::Shift(op)=>{
                let mask=e.word(15);
                let n=e.bin(Bin::And,a,mask);
                let b=if op==Bin::AShr {sext(e,b)}else{b};
                e.bin(op,b,n)
            }
            Self::MinMax(p)=>{
                let (a,b)=if matches!(p,pred::SLT|pred::SGT) {(sext(e,a),sext(e,b))}else{(a,b)};
                let c=e.cmp(p,a,b);
                e.select(c,a,b)
            }
            Self::MinMax3(signed,kind)=>{
                let c=c.expect("third half operand");
                let (a,b,c)=if signed {(sext(e,a),sext(e,b),sext(e,c))}else{(a,b,c)};
                IntegerRecipe::MinMax3(signed,kind).emit(e,a,b,Some(c))
            }
        }
    }
}


/// Typed native bit operations. A single production entry point fixes the
/// DXIL intrinsic family and opcode for both scalar and vector users.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum BitIntrinsic { Reverse, Count, FirstLow, FirstHighUnsigned, FirstHighSigned }
impl BitIntrinsic {
    fn dxil(self)->(&'static str,u32) {
        match self {
            Self::Reverse=>("unary.i32",30),
            Self::Count=>("unaryBits.i32",31),
            Self::FirstLow=>("unaryBits.i32",32),
            Self::FirstHighUnsigned=>("unaryBits.i32",33),
            Self::FirstHighSigned=>("unaryBits.i32",34),
        }
    }
    fn emit(self,l:&mut Lower<'_>,value:V)->V {
        let (intrinsic,opcode)=self.dxil();
        l.s.op(l.cur,intrinsic,Attr::ReadNone,l.s.t.i32,opcode,&[value])
    }
}

/// Read a single word bit, with a count masked to the word width. The
/// caller selects the high word of a pair according to guest lane policy.
fn word_bit<E:Scalar32Emitter>(e:&mut E,word:E::Word,index:E::Word,set:bool)->E::Condition {
    let k31=e.word(31);let one=e.word(1);
    let shift=e.bin(Bin::And,index,k31);
    let shifted=e.bin(Bin::LShr,word,shift);
    let bit=e.bin(Bin::And,shifted,one);
    let want=e.word(u32::from(set));
    e.cmp(pred::EQ,bit,want)
}

fn update_word_bit<E:Scalar32Emitter>(e:&mut E,word:E::Word,index:E::Word,set:bool)->E::Word {
    let k31=e.word(31);let one=e.word(1);
    let shift=e.bin(Bin::And,index,k31);
    let bit=e.bin(Bin::Shl,one,shift);
    if set {e.bin(Bin::Or,word,bit)}
    else {
        let ones=e.word(u32::MAX);
        let mask=e.bin(Bin::Xor,bit,ones);
        e.bin(Bin::And,word,mask)
    }
}

/// Saturating prefix of active bits for low/high MBCNT. The lane layout
/// validation remains in the caller; this function only computes the mask.
fn lane_prefix_word<E:Scalar32Emitter>(e:&mut E,lane:E::Word,high:bool)->E::Word {
    let k32=e.word(32);
    let below=if high {
        let zero=e.word(0);
        let t=e.bin(Bin::Sub,lane,k32);
        let low=e.cmp(pred::IULT,lane,k32);
        e.select(low,zero,t)
    }else{lane};
    let one=e.word(1);let ones=e.word(u32::MAX);let k31=e.word(31);
    let shift=e.bin(Bin::And,below,k31);
    let mask=e.bin(Bin::Shl,one,shift);
    let mask=e.bin(Bin::Sub,mask,one);
    let full=e.cmp(pred::IUGE,below,k32);
    e.select(full,ones,mask)
}


/// Compute the source lane selected by one of sixteen packed nibbles.
/// Exchange stays within the same 32-lane half. A row crossing is exactly
/// bit 4 toggled after clearing the low nibble.
fn permute_lane_index<E:Scalar32Emitter>(e:&mut E,lane:E::Word,lo:E::Word,hi:E::Word,cross:bool)->E::Word {
    let k15=e.word(15);let k8=e.word(8);let k7=e.word(7);
    let k2=e.word(2);let keep=e.word(!15u32);
    let low=e.bin(Bin::And,lane,k15);
    let high=e.cmp(pred::IUGE,low,k8);
    let word=e.select(high,hi,lo);
    let n=e.bin(Bin::And,low,k7);
    let sh=e.bin(Bin::Shl,n,k2);
    let pick=e.bin(Bin::LShr,word,sh);
    let pick=e.bin(Bin::And,pick,k15);
    let row=e.bin(Bin::And,lane,keep);
    let row=if cross {let k16=e.word(16);e.bin(Bin::Xor,row,k16)}else{row};
    e.bin(Bin::Or,row,pick)
}

/// Preserve a destination except at the indexed register or lane.
fn indexed_word<E:Scalar32Emitter>(e:&mut E,index:E::Word,target:E::Word,new:E::Word,old:E::Word)->E::Word {
    let selected=e.cmp(pred::EQ,index,target);
    e.select(selected,new,old)
}


#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct VectorCarry {add:bool,reverse:bool,incoming:bool}
impl VectorCarry {
    fn decode(op:Operation)->Option<Self> {
        let (add,reverse,incoming)=match op {
            Operation::VAddCoU32=>(true,false,false),
            Operation::VAddCoCiU32=>(true,false,true),
            Operation::VSubCoU32=>(false,false,false),
            Operation::VSubCoCiU32=>(false,false,true),
            Operation::VSubrevCoU32=>(false,true,false),
            Operation::VSubrevCoCiU32=>(false,true,true),
            _=>return None,
        };
        Some(Self{add,reverse,incoming})
    }
}


/// Place a selected byte/word and apply SDWA PAD, SEXT or PRESERVE.
/// Only legal sub-dword selectors (0..=5) and policies (0..=2) reach here.
fn sdwa_place_word<E:Scalar32Emitter>(e:&mut E,old:E::Word,x:E::Word,sel:u8,unused:u8)->E::Word {
    let (width,at)=if sel<4{(8u32,8*u32::from(sel))}else{(16,16*u32::from(sel-4))};
    let left=e.word(32-width); let t=e.bin(Bin::Shl,x,left);
    let right=e.word(32-width-at);
    if unused==1 {return e.bin(Bin::AShr,t,right);}
    let field=e.bin(Bin::LShr,t,right);
    if unused!=2 {return field;}
    let mask=e.word(!(((1u32<<width)-1)<<at));
    let retained=e.bin(Bin::And,old,mask);
    e.bin(Bin::Or,retained,field)
}

/// Preserve the unwritten half of a destination, masking the new value
/// before it is placed. The caller resolves SDWA and destination guards.
fn merge_half_word<E:Scalar32Emitter>(e:&mut E,old:E::Word,x:E::Word,high:bool)->E::Word {
    let low=e.word(0xffff);
    let x=e.bin(Bin::And,x,low);
    if high {
        let k16=e.word(16);
        let old=e.bin(Bin::And,old,low);
        let x=e.bin(Bin::Shl,x,k16);
        e.bin(Bin::Or,old,x)
    } else {
        let high_mask=e.word(0xffff0000);
        let old=e.bin(Bin::And,old,high_mask);
        e.bin(Bin::Or,old,x)
    }
}

/// Scalar absolute value retains wrapping behavior for INT_MIN.
fn abs_word<E:Scalar32Emitter>(e:&mut E,a:E::Word)->E::Word {
    let zero=e.word(0);
    let neg=e.cmp(pred::SLT,a,zero);
    let n=e.bin(Bin::Sub,zero,a);
    e.select(neg,n,a)
}

fn wide_equal<E:Scalar32Emitter>(e:&mut E,a0:E::Word,a1:E::Word,b0:E::Word,b1:E::Word,negate:bool)->E::Condition {
    let lo=e.cmp(pred::EQ,a0,b0);
    let hi=e.cmp(pred::EQ,a1,b1);
    let equal=e.and_condition(lo,hi);
    if negate {e.not_condition(equal)}else{equal}
}


/// Combine two native 32-bit bit scans. The near word is searched first;
/// a result of -1 is preserved when neither word contains a matching bit.
fn combine_scan64<E:Scalar32Emitter>(e:&mut E,near:E::Word,far:E::Word,near_scan:E::Word,far_scan:E::Word)->E::Word {
    let zero=e.word(0);let k32=e.word(32);
    let far_found=e.cmp(pred::NE,far,zero);
    let extended=e.bin(Bin::Add,far_scan,k32);
    let fallback=e.select(far_found,extended,far_scan);
    let near_found=e.cmp(pred::NE,near,zero);
    e.select(near_found,near_scan,fallback)
}

/// Signed first-high searches for a bit different from the original
/// sign. Complement both words for negative inputs, then scan for one.
fn normalize_scan64<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,signed:bool)->(E::Word,E::Word) {
    if !signed {return (lo,hi);}
    let shift=e.word(31);
    let sign=e.bin(Bin::AShr,hi,shift);
    (e.bin(Bin::Xor,lo,sign),e.bin(Bin::Xor,hi,sign))
}

/// Duplicate every bit of a 16-bit half into two adjacent bits.
fn replicate_half_bits<E:Scalar32Emitter>(e:&mut E,x:E::Word)->E::Word {
    let mask=e.word(0xffff);
    let mut x=e.bin(Bin::And,x,mask);
    for (shift,mask) in [(8,0x00ff00ff),(4,0x0f0f0f0f),(2,0x33333333),(1,0x55555555)] {
        let n=e.word(shift);let m=e.word(mask);
        let high=e.bin(Bin::Shl,x,n);
        let spread=e.bin(Bin::Or,x,high);
        x=e.bin(Bin::And,spread,m);
    }
    let one=e.word(1);
    let twice=e.bin(Bin::Shl,x,one);
    e.bin(Bin::Or,x,twice)
}

/// A single bit modification in a 64-bit register pair. Index bits above
/// bit 5 are ignored, and the unselected word retains its exact value.
fn update_pair_bit<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,index:E::Word,set:bool)->(E::Word,E::Word) {
    let k32=e.word(32);let zero=e.word(0);
    let upper=e.bin(Bin::And,index,k32);
    let upper=e.cmp(pred::NE,upper,zero);
    let l=update_word_bit(e,lo,index,set);
    let h=update_word_bit(e,hi,index,set);
    (e.select(upper,lo,l),e.select(upper,h,hi))
}

impl<'a> Lower<'a> {
    /// Guest BFM width and offset are each six-bit unsigned fields.
    fn scalar_mask64(&mut self,width:V,offset:V)->V {
        let c=self.cur;let ty=self.s.m.int(64);
        self.s.flags|=flags::INT64;
        let mask=self.s.m.i32(63);
        let w=self.s.m.bin(c,Bin::And,width,mask);
        let o=self.s.m.bin(c,Bin::And,offset,mask);
        let w=self.s.m.cast(c,Cast::ZExt,w,ty);
        let o=self.s.m.cast(c,Cast::ZExt,o,ty);
        let one=self.s.m.int_const(ty,1);
        let m=self.s.m.bin(c,Bin::Shl,one,w);
        let m=self.s.m.bin(c,Bin::Sub,m,one);
        self.s.m.bin(c,Bin::Shl,m,o)
    }
    /// Guest BFE has a six-bit offset and seven-bit width. Saturate widths
    /// >=64; all emitted native shifts remain in 0..63, even for width zero.
    fn scalar_extract64(&mut self,x:V,control:V,signed:bool)->V {
        let c=self.cur;let ty=self.s.m.int(64);
        self.s.flags|=flags::INT64;
        let k63=self.s.m.i32(63);let k64=self.s.m.i32(64);
        let k16=self.s.m.i32(16);let k127=self.s.m.i32(127);
        let off=self.s.m.bin(c,Bin::And,control,k63);
        let off=self.s.m.cast(c,Cast::ZExt,off,ty);
        let shifted=self.s.m.bin(c,if signed{Bin::AShr}else{Bin::LShr},x,off);
        let width=self.s.m.bin(c,Bin::LShr,control,k16);
        let width=self.s.m.bin(c,Bin::And,width,k127);
        let full=self.s.m.cmp(c,pred::IUGE,width,k64);
        let w=self.s.m.bin(c,Bin::And,width,k63);
        let w64=self.s.m.cast(c,Cast::ZExt,w,ty);
        let one=self.s.m.int_const(ty,1);
        let ones=self.s.m.int_const(ty,-1);
        let m=self.s.m.bin(c,Bin::Shl,one,w64);
        let m=self.s.m.bin(c,Bin::Sub,m,one);
        let m=self.s.m.select(c,full,ones,m);
        let result=self.s.m.bin(c,Bin::And,shifted,m);
        if !signed {return result;}
        let left=self.s.m.bin(c,Bin::Sub,k64,w);
        let left=self.s.m.bin(c,Bin::And,left,k63);
        let left=self.s.m.cast(c,Cast::ZExt,left,ty);
        let t=self.s.m.bin(c,Bin::Shl,result,left);
        let t=self.s.m.bin(c,Bin::AShr,t,left);
        let zero=self.s.m.i32(0);
        let empty=self.s.m.cmp(c,pred::EQ,w,zero);
        let keep=self.s.m.bin(c,Bin::Or,full,empty);
        self.s.m.select(c,keep,result,t)
    }
}


/// Mark the least significant bit in each nibble that contains any
/// active pixel. The caller may compress these bits or expand the quads.
fn quad_low_bits<E:Scalar32Emitter>(e:&mut E,word:E::Word)->E::Word {
    let one=e.word(1);
    let two=e.word(2);
    let hi=e.bin(Bin::LShr,word,one);
    let word=e.bin(Bin::Or,word,hi);
    let hi=e.bin(Bin::LShr,word,two);
    let word=e.bin(Bin::Or,word,hi);
    let mask=e.word(0x11111111);
    e.bin(Bin::And,word,mask)
}

/// Eight pixel quads become eight packed bits. The staged compaction
/// never mixes a flag from one nibble into another output bit.
fn quad_mask_word<E:Scalar32Emitter>(e:&mut E,word:E::Word)->E::Word {
    let mut word=quad_low_bits(e,word);
    for (shift,mask) in [(3,0x03030303),(6,0x000f000f),(12,0x000000ff)] {
        let shift=e.word(shift);
        let mask=e.word(mask);
        let high=e.bin(Bin::LShr,word,shift);
        let combined=e.bin(Bin::Or,word,high);
        word=e.bin(Bin::And,combined,mask);
    }
    word
}

/// Whole-quad mode for a raw scalar mask, not a host wave ballot.
/// Multiplying each isolated nibble flag by 15 cannot carry between quads.
fn whole_quad_word<E:Scalar32Emitter>(e:&mut E,word:E::Word)->E::Word {
    let bits=quad_low_bits(e,word);
    let all=e.word(15);
    e.bin(Bin::Mul,bits,all)
}

fn quad_mask_pair<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word)->E::Word {
    let lo=quad_mask_word(e,lo);
    let hi=quad_mask_word(e,hi);
    let eight=e.word(8);
    let hi=e.bin(Bin::Shl,hi,eight);
    e.bin(Bin::Or,lo,hi)
}


/// Separate M0 source and destination indices for split relative moves.
fn relative_indices<E:Scalar32Emitter>(e:&mut E,m0:E::Word,source:bool,destination:bool,split:bool)->(E::Word,E::Word) {
    let zero=e.word(0);
    if split {
        let mask=e.word(1023);let shift=e.word(16);
        let si=e.bin(Bin::And,m0,mask);
        let upper=e.bin(Bin::LShr,m0,shift);
        let di=e.bin(Bin::And,upper,mask);
        (if source{si}else{zero},if destination{di}else{zero})
    }else{(if source{m0}else{zero},if destination{m0}else{zero})}
}

/// Read-before-write swap semantics, also valid for aliased destinations.
/// The selected source and destination values were captured beforehand.
fn relative_write_word<E:Scalar32Emitter>(e:&mut E,old:E::Word,si:E::Word,di:E::Word,
    source_offset:Option<E::Word>,dest_offset:Option<E::Word>,source:E::Word,other:Option<E::Word>)->E::Word {
    let mut value=old;
    if let Some(offset)=dest_offset {value=indexed_word(e,di,offset,source,value);}
    if let (Some(offset),Some(other))=(source_offset,other) {value=indexed_word(e,si,offset,other,value);}
    value
}


/// Narrow an integer into the requested domain without using a
/// floating-point clamp. Signed values are compared as signed i32.
fn clamp_integer<E:Scalar32Emitter>(e:&mut E,x:E::Word,signed:bool,width:u32)->E::Word {
    debug_assert!(width>0&&width<32);
    let limit=e.word(if signed{(1u32<<(width-1))-1}else{(1u32<<width)-1});
    let above=e.cmp(if signed{pred::SGT}else{pred::IUGT},x,limit);
    let x=e.select(above,limit,x);
    if signed {
        let min=e.word(0u32.wrapping_sub(1u32<<(width-1)));
        let below=e.cmp(pred::SLT,x,min);
        e.select(below,min,x)
    }else{x}
}

/// The scalar and vector signed arithmetic share the same overflow
/// predicate. VALU CLAMP selects the signed endpoint only on overflow.
fn signed_add_sub_word<E:Scalar32Emitter>(e:&mut E,a:E::Word,b:E::Word,sub:bool,saturate:bool)->E::Word {
    let op=if sub{Scalar32Op::Sub(true)}else{Scalar32Op::Add(true)};
    let (r,overflow)=op.emit(e,a,Some(b),saturate);
    if let Some(overflow)=overflow {
        let zero=e.word(0);
        let negative=e.cmp(pred::SLT,a,zero);
        let min=e.word(i32::MIN as u32);let max=e.word(i32::MAX as u32);
        let bound=e.select(negative,min,max);
        e.select(overflow,bound,r)
    }else{r}
}

#[derive(Clone,Copy)]
enum HalfSaturation { Add(bool), Sub(bool), Mul, Mad(bool) }
impl HalfSaturation {
    fn decode(op:Operation)->Option<Self> {
        Some(match op {
            Operation::VAddNcI16|Operation::VPkAddI16=>Self::Add(true),
            Operation::VAddNcU16|Operation::VPkAddU16=>Self::Add(false),
            Operation::VSubNcI16|Operation::VPkSubI16=>Self::Sub(true),
            Operation::VSubNcU16|Operation::VPkSubU16=>Self::Sub(false),
            Operation::VMulLoU16=>Self::Mul,
            Operation::VMadI16|Operation::VPkMadI16=>Self::Mad(true),
            Operation::VMadU16|Operation::VPkMadU16=>Self::Mad(false),
            _=>return None,
        })
    }
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,c:Option<E::Word>)->E::Word {
        let signed=matches!(self,Self::Add(true)|Self::Sub(true)|Self::Mad(true));
        let extend=|e:&mut E,x| {
            if signed {
                let k=e.word(16);
                let x=e.bin(Bin::Shl,x,k);
                e.bin(Bin::AShr,x,k)
            }else{x}
        };
        let a=extend(e,a);let b=extend(e,b);
        let result=match self {
            Self::Add(_)=>e.bin(Bin::Add,a,b),
            Self::Sub(true)=>e.bin(Bin::Sub,a,b),
            Self::Sub(false)=>{
                let r=e.bin(Bin::Sub,a,b);
                let borrow=e.cmp(pred::IULT,a,b);
                let zero=e.word(0);
                e.select(borrow,zero,r)
            }
            Self::Mul=>e.bin(Bin::Mul,a,b),
            Self::Mad(_)=>{
                // u16*u16+u16 fits u32; signed half MAD fits i32.
                let p=e.bin(Bin::Mul,a,b);
                let c=extend(e,c.expect("half MAD source"));
                e.bin(Bin::Add,p,c)
            }
        };
        clamp_integer(e,result,signed,16)
    }
}


/// Convert two complete i32/u32 words to saturated 16-bit components.
fn pack_sat16<E:Scalar32Emitter>(e:&mut E,a:E::Word,b:E::Word,signed:bool)->E::Word {
    let a=clamp_integer(e,a,signed,16);
    let b=clamp_integer(e,b,signed,16);
    pack_scalar16(e,false,false,a,b)
}


/// Packed integer image and compute instructions.
#[derive(Clone,Copy)]
enum PixelRecipe { Sad{bits:u32,high:bool,masked:bool}, AverageBytes }
impl PixelRecipe {
    fn decode(op:Operation)->Option<Self> {
        Some(match op {
            Operation::VSadU8=>Self::Sad{bits:8,high:false,masked:false},
            Operation::VSadHiU8=>Self::Sad{bits:8,high:true,masked:false},
            Operation::VSadU16=>Self::Sad{bits:16,high:false,masked:false},
            Operation::VSadU32=>Self::Sad{bits:32,high:false,masked:false},
            Operation::VMsadU8=>Self::Sad{bits:8,high:false,masked:true},
            Operation::VLerpU8=>Self::AverageBytes,
            _=>return None,
        })
    }
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,d:E::Word)->E::Word {
        let zero=e.word(0);
        match self {
            Self::Sad{bits,high,masked}=>{
                let mut sum=zero;
                for i in 0..32/bits {
                    let x=packed_component(e,a,i,bits,false);
                    let y=packed_component(e,b,i,bits,false);
                    let gt=e.cmp(pred::IUGT,x,y);
                    let xy=e.bin(Bin::Sub,x,y);
                    let yx=e.bin(Bin::Sub,y,x);
                    let diff=e.select(gt,xy,yx);
                    let diff=if masked {
                        let absent=e.cmp(pred::EQ,y,zero);
                        e.select(absent,zero,diff)
                    }else{diff};
                    sum=e.bin(Bin::Add,sum,diff);
                }
                if high {let shift=e.word(16);sum=e.bin(Bin::Shl,sum,shift);}
                e.bin(Bin::Add,d,sum)
            }
            Self::AverageBytes=>{
                let one=e.word(1);
                let mut result=zero;
                for i in 0..4 {
                    let x=packed_component(e,a,i,8,false);
                    let y=packed_component(e,b,i,8,false);
                    let rounding=packed_component(e,d,i,8,false);
                    let rounding=e.bin(Bin::And,rounding,one);
                    let sum=e.bin(Bin::Add,x,y);
                    let sum=e.bin(Bin::Add,sum,rounding);
                    let average=e.bin(Bin::LShr,sum,one);
                    let shift=e.word(8*i);
                    let part=e.bin(Bin::Shl,average,shift);
                    result=e.bin(Bin::Or,result,part);
                }
                result
            }
        }
    }
}

fn packed_component<E:Scalar32Emitter>(e:&mut E,x:E::Word,index:u32,bits:u32,signed:bool)->E::Word {
    if bits==32 {return x;}
    let shift=e.word(index*bits);
    let x=e.bin(Bin::LShr,x,shift);
    if signed {
        let shift=e.word(32-bits);
        let x=e.bin(Bin::Shl,x,shift);
        e.bin(Bin::AShr,x,shift)
    }else{
        let mask=e.word((1u32<<bits)-1);
        e.bin(Bin::And,x,mask)
    }
}

/// Pack two signed i16 values into unsigned saturated bytes.
fn sat_pk_u8_i16<E:Scalar32Emitter>(e:&mut E,x:E::Word)->E::Word {
    let zero=e.word(0); let limit=e.word(255);
    let mut result=zero;
    for i in 0..2 {
        let x=packed_component(e,x,i,16,true);
        let negative=e.cmp(pred::SLT,x,zero);
        let above=e.cmp(pred::SGT,x,limit);
        let clamped=e.select(above,limit,x);
        let clamped=e.select(negative,zero,clamped);
        let shift=e.word(i*8);
        let part=e.bin(Bin::Shl,clamped,shift);
        result=e.bin(Bin::Or,result,part);
    }
    result
}

/// Non-clamping integer dot products: modular i32 accumulation.
#[derive(Clone,Copy)]
struct PackedDot {bits:u32,signed:bool}
impl PackedDot {
    fn decode(op:Operation)->Option<Self> {
        let (bits,signed)=match op {
            Operation::VDot2I32I16=>(16,true),
            Operation::VDot2U32U16=>(16,false),
            Operation::VDot4I32I8|Operation::VDot4cI32I8=>(8,true),
            Operation::VDot4U32U8=>(8,false),
            Operation::VDot8U32U4=>(4,false),
            _=>return None,
        };
        Some(Self{bits,signed})
    }
    fn emit<E:Scalar32Emitter>(self,e:&mut E,a:E::Word,b:E::Word,acc:E::Word)->E::Word {
        let mut result=acc;
        for i in 0..32/self.bits {
            let x=packed_component(e,a,i,self.bits,self.signed);
            let y=packed_component(e,b,i,self.bits,self.signed);
            let product=e.bin(Bin::Mul,x,y);
            result=e.bin(Bin::Add,result,product);
        }
        result
    }
}


impl<'a> Lower<'a> {
    /// Saturate only after the entire dot product is accumulated.
    /// A signed 2x16 dot can exceed i32 before a negative accumulator
    /// cancels it, so intermediate 32-bit saturation is incorrect.
    fn packed_dot_saturated(&mut self,recipe:PackedDot,a:V,b:V,acc:V)->V {
        let c=self.cur;
        let ty=self.s.m.int(64);
        let extend=if recipe.signed {Cast::SExt}else{Cast::ZExt};
        let mut sum=self.s.m.cast(c,extend,acc,ty);
        for i in 0..32/recipe.bits {
            let (x,y)={
                let mut e=Scalar32Dxil{module:&mut self.s.m,block:c};
                (packed_component(&mut e,a,i,recipe.bits,recipe.signed),
                 packed_component(&mut e,b,i,recipe.bits,recipe.signed))
            };
            let x=self.s.m.cast(c,extend,x,ty);
            let y=self.s.m.cast(c,extend,y,ty);
            let product=self.s.m.bin(c,Bin::Mul,x,y);
            sum=self.s.m.bin(c,Bin::Add,sum,product);
        }
        let max=self.s.m.int_const(ty,if recipe.signed {i64::from(i32::MAX)}else{i64::from(u32::MAX)});
        let above=self.s.m.cmp(c,if recipe.signed{pred::SGT}else{pred::IUGT},sum,max);
        let mut sum=self.s.m.select(c,above,max,sum);
        if recipe.signed {
            let min=self.s.m.int_const(ty,i64::from(i32::MIN));
            let below=self.s.m.cmp(c,pred::SLT,sum,min);
            sum=self.s.m.select(c,below,min,sum);
        }
        self.s.flags|=flags::INT64;
        self.s.m.cast(c,Cast::Trunc,sum,self.s.t.i32)
    }
}


/// Extract 32 bits starting at byte 0..3 of a two-dword operand.
/// All shifts are statically in 1..31 for the cross-dword forms.
fn sad_window<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,index:u32)->E::Word {
    if index==0 {return lo;}
    debug_assert!(index<4);
    let right=e.word(index*8);
    let left=e.word(32-index*8);
    let a=e.bin(Bin::LShr,lo,right);
    let b=e.bin(Bin::Shl,hi,left);
    e.bin(Bin::Or,a,b)
}

fn quad_sad_word<E:Scalar32Emitter>(e:&mut E,lo:E::Word,hi:E::Word,
    reference:E::Word,acc:E::Word,index:u32,masked:bool)->E::Word {
    let x=sad_window(e,lo,hi,index);
    PixelRecipe::Sad{bits:8,high:false,masked}.emit(e,x,reference,acc)
}
