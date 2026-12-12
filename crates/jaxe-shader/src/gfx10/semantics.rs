//! Typed comparison and execution-mask semantics shared by SSA structure and DXIL lowering.
use super::Operation;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Relation { Class, Eq, F, Ge, Gt, Le, Lg, Lt, Ne, Neq, Nge, Ngt, Nle, Nlg, Nlt, O, T, Tru, U }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompareType { F16, F32, F64, I16, I32, I64, U16, U32, U64 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompareSource { Scalar, ScalarImmediate, Vector, VectorExec }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Comparison {
    pub relation: Relation,
    pub ty: CompareType,
    pub source: CompareSource,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaskLogic { Mov, Not, Wqm, Cmov, Cselect, And, Or, Xor, Andn2, Orn2, Andn1, Orn1, Nand, Nor, Xnor, Other }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecWrite { None, Save, Write }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaskOperation {
    pub logic: MaskLogic,
    pub exec: ExecWrite,
    pub wave64: bool,
}
impl Operation {
    pub(crate) const fn comparison(self) -> Option<Comparison> {
        let (source, relation, ty) = match self {
            Self::SCmpEqI32 => (CompareSource::Scalar, Relation::Eq, CompareType::I32),
            Self::SCmpEqU32 => (CompareSource::Scalar, Relation::Eq, CompareType::U32),
            Self::SCmpEqU64 => (CompareSource::Scalar, Relation::Eq, CompareType::U64),
            Self::SCmpGeI32 => (CompareSource::Scalar, Relation::Ge, CompareType::I32),
            Self::SCmpGeU32 => (CompareSource::Scalar, Relation::Ge, CompareType::U32),
            Self::SCmpGtI32 => (CompareSource::Scalar, Relation::Gt, CompareType::I32),
            Self::SCmpGtU32 => (CompareSource::Scalar, Relation::Gt, CompareType::U32),
            Self::SCmpLeI32 => (CompareSource::Scalar, Relation::Le, CompareType::I32),
            Self::SCmpLeU32 => (CompareSource::Scalar, Relation::Le, CompareType::U32),
            Self::SCmpLgI32 => (CompareSource::Scalar, Relation::Lg, CompareType::I32),
            Self::SCmpLgU32 => (CompareSource::Scalar, Relation::Lg, CompareType::U32),
            Self::SCmpLgU64 => (CompareSource::Scalar, Relation::Lg, CompareType::U64),
            Self::SCmpLtI32 => (CompareSource::Scalar, Relation::Lt, CompareType::I32),
            Self::SCmpLtU32 => (CompareSource::Scalar, Relation::Lt, CompareType::U32),
            Self::SCmpkEqI32 => (CompareSource::ScalarImmediate, Relation::Eq, CompareType::I32),
            Self::SCmpkEqU32 => (CompareSource::ScalarImmediate, Relation::Eq, CompareType::U32),
            Self::SCmpkGeI32 => (CompareSource::ScalarImmediate, Relation::Ge, CompareType::I32),
            Self::SCmpkGeU32 => (CompareSource::ScalarImmediate, Relation::Ge, CompareType::U32),
            Self::SCmpkGtI32 => (CompareSource::ScalarImmediate, Relation::Gt, CompareType::I32),
            Self::SCmpkGtU32 => (CompareSource::ScalarImmediate, Relation::Gt, CompareType::U32),
            Self::SCmpkLeI32 => (CompareSource::ScalarImmediate, Relation::Le, CompareType::I32),
            Self::SCmpkLeU32 => (CompareSource::ScalarImmediate, Relation::Le, CompareType::U32),
            Self::SCmpkLgI32 => (CompareSource::ScalarImmediate, Relation::Lg, CompareType::I32),
            Self::SCmpkLgU32 => (CompareSource::ScalarImmediate, Relation::Lg, CompareType::U32),
            Self::SCmpkLtI32 => (CompareSource::ScalarImmediate, Relation::Lt, CompareType::I32),
            Self::SCmpkLtU32 => (CompareSource::ScalarImmediate, Relation::Lt, CompareType::U32),
            Self::VCmpClassF16 => (CompareSource::Vector, Relation::Class, CompareType::F16),
            Self::VCmpClassF32 => (CompareSource::Vector, Relation::Class, CompareType::F32),
            Self::VCmpClassF64 => (CompareSource::Vector, Relation::Class, CompareType::F64),
            Self::VCmpEqF16 => (CompareSource::Vector, Relation::Eq, CompareType::F16),
            Self::VCmpEqF32 => (CompareSource::Vector, Relation::Eq, CompareType::F32),
            Self::VCmpEqF64 => (CompareSource::Vector, Relation::Eq, CompareType::F64),
            Self::VCmpEqI16 => (CompareSource::Vector, Relation::Eq, CompareType::I16),
            Self::VCmpEqI32 => (CompareSource::Vector, Relation::Eq, CompareType::I32),
            Self::VCmpEqI64 => (CompareSource::Vector, Relation::Eq, CompareType::I64),
            Self::VCmpEqU16 => (CompareSource::Vector, Relation::Eq, CompareType::U16),
            Self::VCmpEqU32 => (CompareSource::Vector, Relation::Eq, CompareType::U32),
            Self::VCmpEqU64 => (CompareSource::Vector, Relation::Eq, CompareType::U64),
            Self::VCmpFF16 => (CompareSource::Vector, Relation::F, CompareType::F16),
            Self::VCmpFF32 => (CompareSource::Vector, Relation::F, CompareType::F32),
            Self::VCmpFF64 => (CompareSource::Vector, Relation::F, CompareType::F64),
            Self::VCmpFI32 => (CompareSource::Vector, Relation::F, CompareType::I32),
            Self::VCmpFI64 => (CompareSource::Vector, Relation::F, CompareType::I64),
            Self::VCmpFU32 => (CompareSource::Vector, Relation::F, CompareType::U32),
            Self::VCmpFU64 => (CompareSource::Vector, Relation::F, CompareType::U64),
            Self::VCmpGeF16 => (CompareSource::Vector, Relation::Ge, CompareType::F16),
            Self::VCmpGeF32 => (CompareSource::Vector, Relation::Ge, CompareType::F32),
            Self::VCmpGeF64 => (CompareSource::Vector, Relation::Ge, CompareType::F64),
            Self::VCmpGeI16 => (CompareSource::Vector, Relation::Ge, CompareType::I16),
            Self::VCmpGeI32 => (CompareSource::Vector, Relation::Ge, CompareType::I32),
            Self::VCmpGeI64 => (CompareSource::Vector, Relation::Ge, CompareType::I64),
            Self::VCmpGeU16 => (CompareSource::Vector, Relation::Ge, CompareType::U16),
            Self::VCmpGeU32 => (CompareSource::Vector, Relation::Ge, CompareType::U32),
            Self::VCmpGeU64 => (CompareSource::Vector, Relation::Ge, CompareType::U64),
            Self::VCmpGtF16 => (CompareSource::Vector, Relation::Gt, CompareType::F16),
            Self::VCmpGtF32 => (CompareSource::Vector, Relation::Gt, CompareType::F32),
            Self::VCmpGtF64 => (CompareSource::Vector, Relation::Gt, CompareType::F64),
            Self::VCmpGtI16 => (CompareSource::Vector, Relation::Gt, CompareType::I16),
            Self::VCmpGtI32 => (CompareSource::Vector, Relation::Gt, CompareType::I32),
            Self::VCmpGtI64 => (CompareSource::Vector, Relation::Gt, CompareType::I64),
            Self::VCmpGtU16 => (CompareSource::Vector, Relation::Gt, CompareType::U16),
            Self::VCmpGtU32 => (CompareSource::Vector, Relation::Gt, CompareType::U32),
            Self::VCmpGtU64 => (CompareSource::Vector, Relation::Gt, CompareType::U64),
            Self::VCmpLeF16 => (CompareSource::Vector, Relation::Le, CompareType::F16),
            Self::VCmpLeF32 => (CompareSource::Vector, Relation::Le, CompareType::F32),
            Self::VCmpLeF64 => (CompareSource::Vector, Relation::Le, CompareType::F64),
            Self::VCmpLeI16 => (CompareSource::Vector, Relation::Le, CompareType::I16),
            Self::VCmpLeI32 => (CompareSource::Vector, Relation::Le, CompareType::I32),
            Self::VCmpLeI64 => (CompareSource::Vector, Relation::Le, CompareType::I64),
            Self::VCmpLeU16 => (CompareSource::Vector, Relation::Le, CompareType::U16),
            Self::VCmpLeU32 => (CompareSource::Vector, Relation::Le, CompareType::U32),
            Self::VCmpLeU64 => (CompareSource::Vector, Relation::Le, CompareType::U64),
            Self::VCmpLgF16 => (CompareSource::Vector, Relation::Lg, CompareType::F16),
            Self::VCmpLgF32 => (CompareSource::Vector, Relation::Lg, CompareType::F32),
            Self::VCmpLgF64 => (CompareSource::Vector, Relation::Lg, CompareType::F64),
            Self::VCmpLtF16 => (CompareSource::Vector, Relation::Lt, CompareType::F16),
            Self::VCmpLtF32 => (CompareSource::Vector, Relation::Lt, CompareType::F32),
            Self::VCmpLtF64 => (CompareSource::Vector, Relation::Lt, CompareType::F64),
            Self::VCmpLtI16 => (CompareSource::Vector, Relation::Lt, CompareType::I16),
            Self::VCmpLtI32 => (CompareSource::Vector, Relation::Lt, CompareType::I32),
            Self::VCmpLtI64 => (CompareSource::Vector, Relation::Lt, CompareType::I64),
            Self::VCmpLtU16 => (CompareSource::Vector, Relation::Lt, CompareType::U16),
            Self::VCmpLtU32 => (CompareSource::Vector, Relation::Lt, CompareType::U32),
            Self::VCmpLtU64 => (CompareSource::Vector, Relation::Lt, CompareType::U64),
            Self::VCmpNeI16 => (CompareSource::Vector, Relation::Ne, CompareType::I16),
            Self::VCmpNeI32 => (CompareSource::Vector, Relation::Ne, CompareType::I32),
            Self::VCmpNeI64 => (CompareSource::Vector, Relation::Ne, CompareType::I64),
            Self::VCmpNeU16 => (CompareSource::Vector, Relation::Ne, CompareType::U16),
            Self::VCmpNeU32 => (CompareSource::Vector, Relation::Ne, CompareType::U32),
            Self::VCmpNeU64 => (CompareSource::Vector, Relation::Ne, CompareType::U64),
            Self::VCmpNeqF16 => (CompareSource::Vector, Relation::Neq, CompareType::F16),
            Self::VCmpNeqF32 => (CompareSource::Vector, Relation::Neq, CompareType::F32),
            Self::VCmpNeqF64 => (CompareSource::Vector, Relation::Neq, CompareType::F64),
            Self::VCmpNgeF16 => (CompareSource::Vector, Relation::Nge, CompareType::F16),
            Self::VCmpNgeF32 => (CompareSource::Vector, Relation::Nge, CompareType::F32),
            Self::VCmpNgeF64 => (CompareSource::Vector, Relation::Nge, CompareType::F64),
            Self::VCmpNgtF16 => (CompareSource::Vector, Relation::Ngt, CompareType::F16),
            Self::VCmpNgtF32 => (CompareSource::Vector, Relation::Ngt, CompareType::F32),
            Self::VCmpNgtF64 => (CompareSource::Vector, Relation::Ngt, CompareType::F64),
            Self::VCmpNleF16 => (CompareSource::Vector, Relation::Nle, CompareType::F16),
            Self::VCmpNleF32 => (CompareSource::Vector, Relation::Nle, CompareType::F32),
            Self::VCmpNleF64 => (CompareSource::Vector, Relation::Nle, CompareType::F64),
            Self::VCmpNlgF16 => (CompareSource::Vector, Relation::Nlg, CompareType::F16),
            Self::VCmpNlgF32 => (CompareSource::Vector, Relation::Nlg, CompareType::F32),
            Self::VCmpNlgF64 => (CompareSource::Vector, Relation::Nlg, CompareType::F64),
            Self::VCmpNltF16 => (CompareSource::Vector, Relation::Nlt, CompareType::F16),
            Self::VCmpNltF32 => (CompareSource::Vector, Relation::Nlt, CompareType::F32),
            Self::VCmpNltF64 => (CompareSource::Vector, Relation::Nlt, CompareType::F64),
            Self::VCmpOF16 => (CompareSource::Vector, Relation::O, CompareType::F16),
            Self::VCmpOF32 => (CompareSource::Vector, Relation::O, CompareType::F32),
            Self::VCmpOF64 => (CompareSource::Vector, Relation::O, CompareType::F64),
            Self::VCmpTI32 => (CompareSource::Vector, Relation::T, CompareType::I32),
            Self::VCmpTI64 => (CompareSource::Vector, Relation::T, CompareType::I64),
            Self::VCmpTU32 => (CompareSource::Vector, Relation::T, CompareType::U32),
            Self::VCmpTU64 => (CompareSource::Vector, Relation::T, CompareType::U64),
            Self::VCmpTruF16 => (CompareSource::Vector, Relation::Tru, CompareType::F16),
            Self::VCmpTruF32 => (CompareSource::Vector, Relation::Tru, CompareType::F32),
            Self::VCmpTruF64 => (CompareSource::Vector, Relation::Tru, CompareType::F64),
            Self::VCmpUF16 => (CompareSource::Vector, Relation::U, CompareType::F16),
            Self::VCmpUF32 => (CompareSource::Vector, Relation::U, CompareType::F32),
            Self::VCmpUF64 => (CompareSource::Vector, Relation::U, CompareType::F64),
            Self::VCmpxClassF16 => (CompareSource::VectorExec, Relation::Class, CompareType::F16),
            Self::VCmpxClassF32 => (CompareSource::VectorExec, Relation::Class, CompareType::F32),
            Self::VCmpxClassF64 => (CompareSource::VectorExec, Relation::Class, CompareType::F64),
            Self::VCmpxEqF16 => (CompareSource::VectorExec, Relation::Eq, CompareType::F16),
            Self::VCmpxEqF32 => (CompareSource::VectorExec, Relation::Eq, CompareType::F32),
            Self::VCmpxEqF64 => (CompareSource::VectorExec, Relation::Eq, CompareType::F64),
            Self::VCmpxEqI16 => (CompareSource::VectorExec, Relation::Eq, CompareType::I16),
            Self::VCmpxEqI32 => (CompareSource::VectorExec, Relation::Eq, CompareType::I32),
            Self::VCmpxEqI64 => (CompareSource::VectorExec, Relation::Eq, CompareType::I64),
            Self::VCmpxEqU16 => (CompareSource::VectorExec, Relation::Eq, CompareType::U16),
            Self::VCmpxEqU32 => (CompareSource::VectorExec, Relation::Eq, CompareType::U32),
            Self::VCmpxEqU64 => (CompareSource::VectorExec, Relation::Eq, CompareType::U64),
            Self::VCmpxFF16 => (CompareSource::VectorExec, Relation::F, CompareType::F16),
            Self::VCmpxFF32 => (CompareSource::VectorExec, Relation::F, CompareType::F32),
            Self::VCmpxFF64 => (CompareSource::VectorExec, Relation::F, CompareType::F64),
            Self::VCmpxFI32 => (CompareSource::VectorExec, Relation::F, CompareType::I32),
            Self::VCmpxFI64 => (CompareSource::VectorExec, Relation::F, CompareType::I64),
            Self::VCmpxFU32 => (CompareSource::VectorExec, Relation::F, CompareType::U32),
            Self::VCmpxFU64 => (CompareSource::VectorExec, Relation::F, CompareType::U64),
            Self::VCmpxGeF16 => (CompareSource::VectorExec, Relation::Ge, CompareType::F16),
            Self::VCmpxGeF32 => (CompareSource::VectorExec, Relation::Ge, CompareType::F32),
            Self::VCmpxGeF64 => (CompareSource::VectorExec, Relation::Ge, CompareType::F64),
            Self::VCmpxGeI16 => (CompareSource::VectorExec, Relation::Ge, CompareType::I16),
            Self::VCmpxGeI32 => (CompareSource::VectorExec, Relation::Ge, CompareType::I32),
            Self::VCmpxGeI64 => (CompareSource::VectorExec, Relation::Ge, CompareType::I64),
            Self::VCmpxGeU16 => (CompareSource::VectorExec, Relation::Ge, CompareType::U16),
            Self::VCmpxGeU32 => (CompareSource::VectorExec, Relation::Ge, CompareType::U32),
            Self::VCmpxGeU64 => (CompareSource::VectorExec, Relation::Ge, CompareType::U64),
            Self::VCmpxGtF16 => (CompareSource::VectorExec, Relation::Gt, CompareType::F16),
            Self::VCmpxGtF32 => (CompareSource::VectorExec, Relation::Gt, CompareType::F32),
            Self::VCmpxGtF64 => (CompareSource::VectorExec, Relation::Gt, CompareType::F64),
            Self::VCmpxGtI16 => (CompareSource::VectorExec, Relation::Gt, CompareType::I16),
            Self::VCmpxGtI32 => (CompareSource::VectorExec, Relation::Gt, CompareType::I32),
            Self::VCmpxGtI64 => (CompareSource::VectorExec, Relation::Gt, CompareType::I64),
            Self::VCmpxGtU16 => (CompareSource::VectorExec, Relation::Gt, CompareType::U16),
            Self::VCmpxGtU32 => (CompareSource::VectorExec, Relation::Gt, CompareType::U32),
            Self::VCmpxGtU64 => (CompareSource::VectorExec, Relation::Gt, CompareType::U64),
            Self::VCmpxLeF16 => (CompareSource::VectorExec, Relation::Le, CompareType::F16),
            Self::VCmpxLeF32 => (CompareSource::VectorExec, Relation::Le, CompareType::F32),
            Self::VCmpxLeF64 => (CompareSource::VectorExec, Relation::Le, CompareType::F64),
            Self::VCmpxLeI16 => (CompareSource::VectorExec, Relation::Le, CompareType::I16),
            Self::VCmpxLeI32 => (CompareSource::VectorExec, Relation::Le, CompareType::I32),
            Self::VCmpxLeI64 => (CompareSource::VectorExec, Relation::Le, CompareType::I64),
            Self::VCmpxLeU16 => (CompareSource::VectorExec, Relation::Le, CompareType::U16),
            Self::VCmpxLeU32 => (CompareSource::VectorExec, Relation::Le, CompareType::U32),
            Self::VCmpxLeU64 => (CompareSource::VectorExec, Relation::Le, CompareType::U64),
            Self::VCmpxLgF16 => (CompareSource::VectorExec, Relation::Lg, CompareType::F16),
            Self::VCmpxLgF32 => (CompareSource::VectorExec, Relation::Lg, CompareType::F32),
            Self::VCmpxLgF64 => (CompareSource::VectorExec, Relation::Lg, CompareType::F64),
            Self::VCmpxLtF16 => (CompareSource::VectorExec, Relation::Lt, CompareType::F16),
            Self::VCmpxLtF32 => (CompareSource::VectorExec, Relation::Lt, CompareType::F32),
            Self::VCmpxLtF64 => (CompareSource::VectorExec, Relation::Lt, CompareType::F64),
            Self::VCmpxLtI16 => (CompareSource::VectorExec, Relation::Lt, CompareType::I16),
            Self::VCmpxLtI32 => (CompareSource::VectorExec, Relation::Lt, CompareType::I32),
            Self::VCmpxLtI64 => (CompareSource::VectorExec, Relation::Lt, CompareType::I64),
            Self::VCmpxLtU16 => (CompareSource::VectorExec, Relation::Lt, CompareType::U16),
            Self::VCmpxLtU32 => (CompareSource::VectorExec, Relation::Lt, CompareType::U32),
            Self::VCmpxLtU64 => (CompareSource::VectorExec, Relation::Lt, CompareType::U64),
            Self::VCmpxNeI16 => (CompareSource::VectorExec, Relation::Ne, CompareType::I16),
            Self::VCmpxNeI32 => (CompareSource::VectorExec, Relation::Ne, CompareType::I32),
            Self::VCmpxNeI64 => (CompareSource::VectorExec, Relation::Ne, CompareType::I64),
            Self::VCmpxNeU16 => (CompareSource::VectorExec, Relation::Ne, CompareType::U16),
            Self::VCmpxNeU32 => (CompareSource::VectorExec, Relation::Ne, CompareType::U32),
            Self::VCmpxNeU64 => (CompareSource::VectorExec, Relation::Ne, CompareType::U64),
            Self::VCmpxNeqF16 => (CompareSource::VectorExec, Relation::Neq, CompareType::F16),
            Self::VCmpxNeqF32 => (CompareSource::VectorExec, Relation::Neq, CompareType::F32),
            Self::VCmpxNeqF64 => (CompareSource::VectorExec, Relation::Neq, CompareType::F64),
            Self::VCmpxNgeF16 => (CompareSource::VectorExec, Relation::Nge, CompareType::F16),
            Self::VCmpxNgeF32 => (CompareSource::VectorExec, Relation::Nge, CompareType::F32),
            Self::VCmpxNgeF64 => (CompareSource::VectorExec, Relation::Nge, CompareType::F64),
            Self::VCmpxNgtF16 => (CompareSource::VectorExec, Relation::Ngt, CompareType::F16),
            Self::VCmpxNgtF32 => (CompareSource::VectorExec, Relation::Ngt, CompareType::F32),
            Self::VCmpxNgtF64 => (CompareSource::VectorExec, Relation::Ngt, CompareType::F64),
            Self::VCmpxNleF16 => (CompareSource::VectorExec, Relation::Nle, CompareType::F16),
            Self::VCmpxNleF32 => (CompareSource::VectorExec, Relation::Nle, CompareType::F32),
            Self::VCmpxNleF64 => (CompareSource::VectorExec, Relation::Nle, CompareType::F64),
            Self::VCmpxNlgF16 => (CompareSource::VectorExec, Relation::Nlg, CompareType::F16),
            Self::VCmpxNlgF32 => (CompareSource::VectorExec, Relation::Nlg, CompareType::F32),
            Self::VCmpxNlgF64 => (CompareSource::VectorExec, Relation::Nlg, CompareType::F64),
            Self::VCmpxNltF16 => (CompareSource::VectorExec, Relation::Nlt, CompareType::F16),
            Self::VCmpxNltF32 => (CompareSource::VectorExec, Relation::Nlt, CompareType::F32),
            Self::VCmpxNltF64 => (CompareSource::VectorExec, Relation::Nlt, CompareType::F64),
            Self::VCmpxOF16 => (CompareSource::VectorExec, Relation::O, CompareType::F16),
            Self::VCmpxOF32 => (CompareSource::VectorExec, Relation::O, CompareType::F32),
            Self::VCmpxOF64 => (CompareSource::VectorExec, Relation::O, CompareType::F64),
            Self::VCmpxTI32 => (CompareSource::VectorExec, Relation::T, CompareType::I32),
            Self::VCmpxTI64 => (CompareSource::VectorExec, Relation::T, CompareType::I64),
            Self::VCmpxTU32 => (CompareSource::VectorExec, Relation::T, CompareType::U32),
            Self::VCmpxTU64 => (CompareSource::VectorExec, Relation::T, CompareType::U64),
            Self::VCmpxTruF16 => (CompareSource::VectorExec, Relation::Tru, CompareType::F16),
            Self::VCmpxTruF32 => (CompareSource::VectorExec, Relation::Tru, CompareType::F32),
            Self::VCmpxTruF64 => (CompareSource::VectorExec, Relation::Tru, CompareType::F64),
            Self::VCmpxUF16 => (CompareSource::VectorExec, Relation::U, CompareType::F16),
            Self::VCmpxUF32 => (CompareSource::VectorExec, Relation::U, CompareType::F32),
            Self::VCmpxUF64 => (CompareSource::VectorExec, Relation::U, CompareType::F64),
            _ => return None,
        };
        Some(Comparison { source, relation, ty })
    }
    pub(crate) const fn bit_test(self) -> Option<(bool, bool)> {
        match self {
            Self::SBitcmp0B32 => Some((false, false)),
            Self::SBitcmp0B64 => Some((true, false)),
            Self::SBitcmp1B32 => Some((false, true)),
            Self::SBitcmp1B64 => Some((true, true)),
            _ => None,
        }
    }
    pub(crate) const fn mask_operation(self) -> Option<MaskOperation> {
        let (logic, exec, wave64) = match self {
            Self::SAndB32 => (MaskLogic::And, ExecWrite::None, false),
            Self::SAndB64 => (MaskLogic::And, ExecWrite::None, true),
            Self::SAndSaveexecB32 => (MaskLogic::And, ExecWrite::Save, false),
            Self::SAndSaveexecB64 => (MaskLogic::And, ExecWrite::Save, true),
            Self::SAndn1SaveexecB32 => (MaskLogic::Andn1, ExecWrite::Save, false),
            Self::SAndn1SaveexecB64 => (MaskLogic::Andn1, ExecWrite::Save, true),
            Self::SAndn1WrexecB32 => (MaskLogic::Andn1, ExecWrite::Write, false),
            Self::SAndn1WrexecB64 => (MaskLogic::Andn1, ExecWrite::Write, true),
            Self::SAndn2B32 => (MaskLogic::Andn2, ExecWrite::None, false),
            Self::SAndn2B64 => (MaskLogic::Andn2, ExecWrite::None, true),
            Self::SAndn2SaveexecB32 => (MaskLogic::Andn2, ExecWrite::Save, false),
            Self::SAndn2SaveexecB64 => (MaskLogic::Andn2, ExecWrite::Save, true),
            Self::SAndn2WrexecB32 => (MaskLogic::Andn2, ExecWrite::Write, false),
            Self::SAndn2WrexecB64 => (MaskLogic::Andn2, ExecWrite::Write, true),
            Self::SBcnt0I32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBcnt0I32B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBcnt1I32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBcnt1I32B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBfmB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBfmB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBitcmp0B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBitcmp0B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBitcmp1B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBitcmp1B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBitreplicateB64B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBitset0B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBitset0B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBitset1B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBitset1B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SBrevB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SBrevB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SCallB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SCmovB32 => (MaskLogic::Cmov, ExecWrite::None, false),
            Self::SCmovB64 => (MaskLogic::Cmov, ExecWrite::None, true),
            Self::SCselectB32 => (MaskLogic::Cselect, ExecWrite::None, false),
            Self::SCselectB64 => (MaskLogic::Cselect, ExecWrite::None, true),
            Self::SFf0I32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SFf0I32B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SFf1I32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SFf1I32B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SFlbitI32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SFlbitI32B64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SGetpcB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SGetregB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SLshlB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SLshlB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SLshrB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SLshrB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SMovB32 => (MaskLogic::Mov, ExecWrite::None, false),
            Self::SMovB64 => (MaskLogic::Mov, ExecWrite::None, true),
            Self::SMovFedB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SMovreldB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SMovreldB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SMovrelsB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SMovrelsB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SMovrelsd2B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SNandB32 => (MaskLogic::Nand, ExecWrite::None, false),
            Self::SNandB64 => (MaskLogic::Nand, ExecWrite::None, true),
            Self::SNandSaveexecB32 => (MaskLogic::Nand, ExecWrite::Save, false),
            Self::SNandSaveexecB64 => (MaskLogic::Nand, ExecWrite::Save, true),
            Self::SNorB32 => (MaskLogic::Nor, ExecWrite::None, false),
            Self::SNorB64 => (MaskLogic::Nor, ExecWrite::None, true),
            Self::SNorSaveexecB32 => (MaskLogic::Nor, ExecWrite::Save, false),
            Self::SNorSaveexecB64 => (MaskLogic::Nor, ExecWrite::Save, true),
            Self::SNotB32 => (MaskLogic::Not, ExecWrite::None, false),
            Self::SNotB64 => (MaskLogic::Not, ExecWrite::None, true),
            Self::SOrB32 => (MaskLogic::Or, ExecWrite::None, false),
            Self::SOrB64 => (MaskLogic::Or, ExecWrite::None, true),
            Self::SOrSaveexecB32 => (MaskLogic::Or, ExecWrite::Save, false),
            Self::SOrSaveexecB64 => (MaskLogic::Or, ExecWrite::Save, true),
            Self::SOrn1SaveexecB32 => (MaskLogic::Orn1, ExecWrite::Save, false),
            Self::SOrn1SaveexecB64 => (MaskLogic::Orn1, ExecWrite::Save, true),
            Self::SOrn2B32 => (MaskLogic::Orn2, ExecWrite::None, false),
            Self::SOrn2B64 => (MaskLogic::Orn2, ExecWrite::None, true),
            Self::SOrn2SaveexecB32 => (MaskLogic::Orn2, ExecWrite::Save, false),
            Self::SOrn2SaveexecB64 => (MaskLogic::Orn2, ExecWrite::Save, true),
            Self::SQuadmaskB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SQuadmaskB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SRfeB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SSetpcB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SSetregB32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SSetregImm32B32 => (MaskLogic::Other, ExecWrite::None, false),
            Self::SSwappcB64 => (MaskLogic::Other, ExecWrite::None, true),
            Self::SWqmB32 => (MaskLogic::Wqm, ExecWrite::None, false),
            Self::SWqmB64 => (MaskLogic::Wqm, ExecWrite::None, true),
            Self::SXnorB32 => (MaskLogic::Xnor, ExecWrite::None, false),
            Self::SXnorB64 => (MaskLogic::Xnor, ExecWrite::None, true),
            Self::SXnorSaveexecB32 => (MaskLogic::Xnor, ExecWrite::Save, false),
            Self::SXnorSaveexecB64 => (MaskLogic::Xnor, ExecWrite::Save, true),
            Self::SXorB32 => (MaskLogic::Xor, ExecWrite::None, false),
            Self::SXorB64 => (MaskLogic::Xor, ExecWrite::None, true),
            Self::SXorSaveexecB32 => (MaskLogic::Xor, ExecWrite::Save, false),
            Self::SXorSaveexecB64 => (MaskLogic::Xor, ExecWrite::Save, true),
            _ => return None,
        };
        Some(MaskOperation { logic, exec, wave64 })
    }
    pub(crate) const fn is_vector_compare(self) -> bool {
        matches!(self.comparison(), Some(Comparison { source: CompareSource::Vector | CompareSource::VectorExec, .. }))
    }
    pub(crate) const fn writes_exec_compare(self) -> bool {
        matches!(self.comparison(), Some(Comparison { source: CompareSource::VectorExec, .. }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparison_sources_and_widths() {
        assert_eq!(Operation::SCmpkLtI32.comparison(), Some(Comparison { relation: Relation::Lt, ty: CompareType::I32, source: CompareSource::ScalarImmediate }));
        assert_eq!(Operation::SCmpEqU64.comparison().unwrap().ty, CompareType::U64);
        assert!(Operation::VCmpxEqF32.writes_exec_compare());
        assert!(Operation::VCmpEqF32.is_vector_compare());
        assert!(!Operation::VCmpEqF32.writes_exec_compare());
        assert_eq!(Operation::VAddF32.comparison(), None);
        assert_eq!(Operation::SBitcmp1B64.bit_test(), Some((true, true)));
    }
    #[test]
    fn save_and_write_exec_remain_distinct() {
        assert_eq!(Operation::SAndn2SaveexecB64.mask_operation(), Some(MaskOperation { logic: MaskLogic::Andn2, exec: ExecWrite::Save, wave64: true }));
        assert_eq!(Operation::SAndn2WrexecB32.mask_operation(), Some(MaskOperation { logic: MaskLogic::Andn2, exec: ExecWrite::Write, wave64: false }));
        assert_eq!(Operation::SMovB32.mask_operation().unwrap().exec, ExecWrite::None);
        assert_eq!(Operation::VAddF32.mask_operation(), None);
    }
}


/// Algebra used by both the SSA boolean graph and integer-word lowering.
/// The backend chooses the representation; the operation's truth table is
/// defined exactly once here.
pub(crate) trait MaskBackend {
    type Word: Copy;
    fn and(&mut self,a:Self::Word,b:Self::Word)->Self::Word;
    fn or(&mut self,a:Self::Word,b:Self::Word)->Self::Word;
    fn xor(&mut self,a:Self::Word,b:Self::Word)->Self::Word;
    fn not(&mut self,a:Self::Word)->Self::Word;
}
impl MaskLogic {
    pub(crate) fn binary<B:MaskBackend>(self,b:&mut B,a:B::Word,c:B::Word)->Option<B::Word> {
        Some(match self {
            Self::And => b.and(a,c),
            Self::Or => b.or(a,c),
            Self::Xor => b.xor(a,c),
            Self::Andn2 => { let n=b.not(c); b.and(a,n) }
            Self::Orn2 => { let n=b.not(c); b.or(a,n) }
            Self::Andn1 => { let n=b.not(a); b.and(n,c) }
            Self::Orn1 => { let n=b.not(a); b.or(n,c) }
            Self::Nand => { let r=b.and(a,c); b.not(r) }
            Self::Nor => { let r=b.or(a,c); b.not(r) }
            Self::Xnor => { let r=b.xor(a,c); b.not(r) }
            _ => return None,
        })
    }
}

#[cfg(test)]
mod logic_tests {
    use super::*;
    struct Cpu;
    impl MaskBackend for Cpu {
        type Word=bool;
        fn and(&mut self,a:bool,b:bool)->bool {a&b}
        fn or(&mut self,a:bool,b:bool)->bool {a|b}
        fn xor(&mut self,a:bool,b:bool)->bool {a^b}
        fn not(&mut self,a:bool)->bool {!a}
    }
    #[test]
    fn all_binary_mask_truth_tables() {
        for a in [false,true] { for b in [false,true] {
            for (op,want) in [
                (MaskLogic::And,a&b),(MaskLogic::Or,a|b),(MaskLogic::Xor,a^b),
                (MaskLogic::Andn2,a&!b),(MaskLogic::Orn2,a|!b),
                (MaskLogic::Andn1,!a&b),(MaskLogic::Orn1,!a|b),
                (MaskLogic::Nand,!(a&b)),(MaskLogic::Nor,!(a|b)),(MaskLogic::Xnor,!(a^b)),
            ] { assert_eq!(op.binary(&mut Cpu,a,b),Some(want)); }
        }}
    }
}


/// Scalar M0-relative moves. Width is in register dwords. In the split
/// form the two unsigned indices occupy different ten-bit M0 fields.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct ScalarRelativeMove {
    pub(crate) words:u8,
    pub(crate) source:bool,
    pub(crate) destination:bool,
    pub(crate) split:bool,
}

impl Operation {
    pub(crate) const fn scalar_relative_move(self)->Option<ScalarRelativeMove> {
        let (words,source,destination,split)=match self {
            Self::SMovrelsB32=>(1,true,false,false),
            Self::SMovrelsB64=>(2,true,false,false),
            Self::SMovreldB32=>(1,false,true,false),
            Self::SMovreldB64=>(2,false,true,false),
            Self::SMovrelsd2B32=>(1,true,true,true),
            _=>return None,
        };
        Some(ScalarRelativeMove{words,source,destination,split})
    }
}
impl ScalarRelativeMove {
    /// Masks of the possible offset bits for each operand. A non-indexed
    /// operand has only offset zero. Use the same split fields at runtime.
    pub(crate) fn index_masks(self,mask:u32)->(u32,u32) {
        let source=if self.source {if self.split {mask&1023}else{mask}}else{0};
        let destination=if self.destination {if self.split {(mask>>16)&1023}else{mask}}else{0};
        (source,destination)
    }

    /// Resolve a proven M0 value. Only ordinary SGPRs (s0..s105) are
    /// admitted here; special register aliases need separate semantics.
    /// The ISA requires an even M0 index for the 64-bit variants.
    pub(crate) fn resolve(self,src:u8,dst:u8,m0:u32)->Option<(u8,u8)> {
        if self.words==2 && m0&1!=0 {return None;}
        let (source_index,destination_index)=self.index_masks(m0);
        let source=u32::from(src).checked_add(source_index)?;
        let destination=u32::from(dst).checked_add(destination_index)?;
        let last=106-u32::from(self.words);
        if source>last||destination>last{return None;}
        Some((source as u8,destination as u8))
    }
}


/// A branch's guest predicate, independent of how the host transports a
/// wave's vote. Zero branches negate the same underlying register test.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) enum BranchSource { Scc, Vcc, Exec }
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct BranchCondition {
    pub(crate) source:BranchSource,
    pub(crate) nonzero:bool,
}
impl Operation {
    pub(crate) const fn branch_condition(self)->Option<BranchCondition> {
        use BranchSource::*;
        let (source,nonzero)=match self {
            Self::SCbranchScc0=>(Scc,false),
            Self::SCbranchScc1=>(Scc,true),
            Self::SCbranchVccz=>(Vcc,false),
            Self::SCbranchVccnz=>(Vcc,true),
            Self::SCbranchExecz=>(Exec,false),
            Self::SCbranchExecnz=>(Exec,true),
            _=>return None,
        };
        Some(BranchCondition{source,nonzero})
    }
}
impl BranchCondition {
    /// A conditional branch on an empty mask or a known SCC.
    pub(crate) fn taken(self,set:bool)->bool {self.nonzero==set}

    /// When a branch consumes a per-lane predicate, true denotes an ANY
    /// vote and false an ALL vote. An ordinary scalar SCC needs no vote.
    pub(crate) fn wave_any(self,scc_every:Option<bool>)->Option<bool> {
        match self.source {
            BranchSource::Scc=>scc_every.map(|every|self.nonzero!=every),
            BranchSource::Vcc|BranchSource::Exec=>Some(self.nonzero),
        }
    }
}

impl MaskOperation {
    pub(crate) fn saves_exec(self)->bool {self.exec==ExecWrite::Save}
    pub(crate) fn changes_exec(self)->bool {self.exec!=ExecWrite::None}
    /// An AND-family save can never activate a lane of an empty EXEC.
    pub(crate) fn narrows_empty_exec(self)->bool {
        self.saves_exec()&&matches!(self.logic,MaskLogic::And|MaskLogic::Andn1)
    }
}

#[cfg(test)]
mod nte2_execution_semantics_tests {
    use super::*;

    #[test]
    fn branch_polarity_and_wave_reduction_agree() {
        for (op,source,nz) in [
            (Operation::SCbranchScc0,BranchSource::Scc,false),
            (Operation::SCbranchScc1,BranchSource::Scc,true),
            (Operation::SCbranchVccz,BranchSource::Vcc,false),
            (Operation::SCbranchVccnz,BranchSource::Vcc,true),
            (Operation::SCbranchExecz,BranchSource::Exec,false),
            (Operation::SCbranchExecnz,BranchSource::Exec,true),
        ] {
            let c=op.branch_condition().unwrap();
            assert_eq!((c.source,c.nonzero),(source,nz));
            for bits in 0..256u32 {
                let some=bits!=0;
                let all=bits==255;
                let vote=|every:bool| {
                    let any=c.wave_any(Some(every)).unwrap();
                    let test=if nz {bits}else{!bits&255};
                    if any {test!=0}else{test==255}
                };
                assert_eq!(vote(false),c.taken(some));
                if source==BranchSource::Scc {
                    assert_eq!(vote(true),c.taken(all));
                    assert_eq!(c.wave_any(None),None);
                }else{
                    assert_eq!(c.wave_any(None),Some(nz));
                }
            }
        }
        assert!(Operation::SBranch.branch_condition().is_none());
    }

    #[test]
    fn exec_save_and_write_use_distinct_old_register_semantics() {
        for op in Operation::ALL {
            if let Some(m)=op.mask_operation() {
                let name=op.mnemonic().unwrap();
                assert_eq!(m.saves_exec(),name.contains("_saveexec_"));
                assert_eq!(m.changes_exec(),name.contains("_saveexec_")||name.contains("_wrexec_"));
                let narrows=(name.starts_with("s_and_")||name.starts_with("s_andn1_"))&&name.contains("_saveexec_");
                assert_eq!(m.narrows_empty_exec(),narrows);
            }
        }
    }
}


/// All vector-relative moves share the same operand and indexing semantics.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct VectorRelativeMove {
    pub(crate) source:bool,
    pub(crate) destination:bool,
    pub(crate) split:bool,
    pub(crate) swap:bool,
}
impl Operation {
    pub(crate) const fn vector_relative_move(self)->Option<VectorRelativeMove> {
        let (source,destination,split,swap)=match self {
            Self::VMovrelsB32=>(true,false,false,false),
            Self::VMovreldB32=>(false,true,false,false),
            Self::VMovrelsdB32=>(true,true,false,false),
            Self::VMovrelsd2B32=>(true,true,true,false),
            Self::VSwaprelB32=>(true,true,true,true),
            _=>return None,
        };
        Some(VectorRelativeMove{source,destination,split,swap})
    }
}
