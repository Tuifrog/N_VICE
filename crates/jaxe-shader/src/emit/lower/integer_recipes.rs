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
                let sh=if byte {let k=e.word(3);let n=e.bin(Bin::And,third(),k);e.bin(Bin::Shl,n,k)}else{m31(e,third())};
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
