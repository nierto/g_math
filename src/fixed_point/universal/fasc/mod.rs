//! Fixed-Allocation Stack Computation (FASC)
//!
//! **MISSION**: Universal lazy evaluation without heap allocation
//! **ARCHITECTURE**: Stack-based computation with UGOD integration
//! **BENEFIT**: All domains share single implementation with zero runtime allocation

pub mod lazy_expr;
pub mod lazy_matrix_expr;
pub mod domain_matrix;
pub mod mode;
pub mod stack_evaluator;

// Unified public API
pub use lazy_expr::{LazyExpr, gmath, ConstantId};
pub use lazy_matrix_expr::{LazyMatrixExpr, evaluate_matrix};
pub use domain_matrix::DomainMatrix;
pub use mode::{GmathMode, ComputeMode, OutputMode, get_mode};
#[allow(deprecated)]
pub use mode::{set_mode, reset_mode};
pub use stack_evaluator::{StackEvaluator, StackValue, FascFormat, with_evaluator, evaluate, evaluate_sincos, evaluate_sinhcosh, gmath_parse, evaluate_in, evaluate_sincos_in, evaluate_sinhcosh_in, gmath_parse_in};