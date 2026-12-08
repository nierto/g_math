//! Mode Routing System (`compute_mode:output_mode`)
//!
//! Controls which domain computes and which domain formats the result.
//! Default is `Auto:Auto`: existing parse_literal() routing is untouched.
//!
//! A mode is given explicitly to the `_in` functions (`evaluate_in`,
//! `gmath_parse_in`, `evaluate_sincos_in`, `evaluate_sinhcosh_in`) or to
//! `StackEvaluator::with_mode`; those never read ambient state.
//!
//! The ambient mode (`set_mode`, `reset_mode`; read by `evaluate`,
//! `gmath_parse` and the other functions without `_in`) is deprecated and
//! goes in 0.8.0. It is one value per thread under `std` and ONE VALUE FOR
//! THE WHOLE PROCESS under `no_std`, where a write on one thread changes
//! what every other thread computes next.
//!
//! **Examples**:
//! - `"auto:auto"`: default behavior, no override
//! - `"binary:ternary"`: parse all inputs as Binary, convert result to Ternary
//! - `"decimal:symbolic"`: parse all inputs as Decimal, convert result to Symbolic

/// Which domain computes the expression
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeMode {
    /// Existing parse_literal() routing: DEFAULT
    Auto,
    /// All inputs → Binary domain
    Binary,
    /// All inputs → Decimal domain
    Decimal,
    /// All inputs → Symbolic domain
    Symbolic,
    /// All inputs → Ternary domain
    Ternary,
}

/// Which domain formats the result
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    /// Return as-is (whatever domain computed): DEFAULT
    Auto,
    /// Convert result to Binary before returning
    Binary,
    /// Convert result to Decimal before returning
    Decimal,
    /// Convert result to Symbolic (rational) before returning
    Symbolic,
    /// Convert result to Ternary before returning
    Ternary,
}

/// Combined compute + output mode
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmathMode {
    pub compute: ComputeMode,
    pub output: OutputMode,
}

impl Default for GmathMode {
    fn default() -> Self {
        GmathMode {
            compute: ComputeMode::Auto,
            output: OutputMode::Auto,
        }
    }
}

impl GmathMode {
    /// Parse "binary:ternary", "auto:auto", etc.
    pub fn from_str(s: &str) -> Result<Self, &'static str> {
        let mut parts = s.split(':');
        let compute_str = parts.next().ok_or("expected format 'compute:output'")?;
        let output_str = parts.next().ok_or("expected format 'compute:output'")?;
        if parts.next().is_some() {
            return Err("expected format 'compute:output'");
        }
        Ok(GmathMode {
            compute: match compute_str {
                "auto" => ComputeMode::Auto,
                "binary" => ComputeMode::Binary,
                "decimal" => ComputeMode::Decimal,
                "symbolic" => ComputeMode::Symbolic,
                "ternary" => ComputeMode::Ternary,
                _ => return Err("unknown compute mode"),
            },
            output: match output_str {
                "auto" => OutputMode::Auto,
                "binary" => OutputMode::Binary,
                "decimal" => OutputMode::Decimal,
                "symbolic" => OutputMode::Symbolic,
                "ternary" => OutputMode::Ternary,
                _ => return Err("unknown output mode"),
            },
        })
    }
}

// Thread-local mode state under `std`, process-global atomic under `no_std`.
#[cfg(feature = "std")]
thread_local! {
    static GMATH_MODE: core::cell::Cell<GmathMode> = core::cell::Cell::new(GmathMode::default());
}

#[cfg(not(feature = "std"))]
static GMATH_MODE_BITS: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(not(feature = "std"))]
fn encode_mode(mode: GmathMode) -> u8 {
    let c = match mode.compute {
        ComputeMode::Auto => 0,
        ComputeMode::Binary => 1,
        ComputeMode::Decimal => 2,
        ComputeMode::Symbolic => 3,
        ComputeMode::Ternary => 4,
    };
    let o = match mode.output {
        OutputMode::Auto => 0,
        OutputMode::Binary => 1,
        OutputMode::Decimal => 2,
        OutputMode::Symbolic => 3,
        OutputMode::Ternary => 4,
    };
    c | (o << 4)
}

#[cfg(not(feature = "std"))]
fn decode_mode(bits: u8) -> GmathMode {
    let compute = match bits & 0x0f {
        1 => ComputeMode::Binary,
        2 => ComputeMode::Decimal,
        3 => ComputeMode::Symbolic,
        4 => ComputeMode::Ternary,
        _ => ComputeMode::Auto,
    };
    let output = match (bits >> 4) & 0x0f {
        1 => OutputMode::Binary,
        2 => OutputMode::Decimal,
        3 => OutputMode::Symbolic,
        4 => OutputMode::Ternary,
        _ => OutputMode::Auto,
    };
    GmathMode { compute, output }
}

/// Set the ambient compute:output mode for the current thread (for the
/// whole process under `no_std`).
#[deprecated(since = "0.7.9", note = "ambient state: pass the mode to `evaluate_in` / `gmath_parse_in` (or `StackEvaluator::with_mode`) instead; removed in 0.8.0")]
pub fn set_mode(mode: GmathMode) {
    #[cfg(feature = "std")]
    GMATH_MODE.with(|m| m.set(mode));
    #[cfg(not(feature = "std"))]
    GMATH_MODE_BITS.store(encode_mode(mode), core::sync::atomic::Ordering::Relaxed);
}

/// The ambient compute:output mode of the current thread (of the process
/// under `no_std`): Auto:Auto unless the deprecated `set_mode` changed it.
pub fn get_mode() -> GmathMode {
    #[cfg(feature = "std")]
    {
        GMATH_MODE.with(|m| m.get())
    }
    #[cfg(not(feature = "std"))]
    {
        decode_mode(GMATH_MODE_BITS.load(core::sync::atomic::Ordering::Relaxed))
    }
}

/// Reset the ambient mode to the default Auto:Auto.
#[deprecated(since = "0.7.9", note = "ambient state: pass the mode to `evaluate_in` / `gmath_parse_in` (or `StackEvaluator::with_mode`) instead; removed in 0.8.0")]
#[allow(deprecated)]
pub fn reset_mode() {
    set_mode(GmathMode::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_mode() {
        let mode = GmathMode::default();
        assert_eq!(mode.compute, ComputeMode::Auto);
        assert_eq!(mode.output, OutputMode::Auto);
    }

    #[test]
    fn test_parse_auto_auto() {
        let mode = GmathMode::from_str("auto:auto").unwrap();
        assert_eq!(mode.compute, ComputeMode::Auto);
        assert_eq!(mode.output, OutputMode::Auto);
    }

    #[test]
    fn test_parse_binary_ternary() {
        let mode = GmathMode::from_str("binary:ternary").unwrap();
        assert_eq!(mode.compute, ComputeMode::Binary);
        assert_eq!(mode.output, OutputMode::Ternary);
    }

    #[test]
    fn test_parse_all_modes() {
        for compute in &["auto", "binary", "decimal", "symbolic", "ternary"] {
            for output in &["auto", "binary", "decimal", "symbolic", "ternary"] {
                let s = format!("{}:{}", compute, output);
                assert!(GmathMode::from_str(&s).is_ok(), "failed to parse: {}", s);
            }
        }
    }

    #[test]
    fn test_parse_invalid() {
        assert!(GmathMode::from_str("binary").is_err());
        assert!(GmathMode::from_str("binary:ternary:extra").is_err());
        assert!(GmathMode::from_str("unknown:auto").is_err());
        assert!(GmathMode::from_str("auto:unknown").is_err());
    }

    // std only: the ambient mode is per thread there. Under no_std it is one
    // value for the process, and writing it here would change what tests
    // on other threads compute.
    #[cfg(feature = "std")]
    #[allow(deprecated)]
    #[test]
    fn test_thread_local_set_get_reset() {
        reset_mode();
        assert_eq!(get_mode(), GmathMode::default());

        let mode = GmathMode::from_str("binary:symbolic").unwrap();
        set_mode(mode);
        assert_eq!(get_mode().compute, ComputeMode::Binary);
        assert_eq!(get_mode().output, OutputMode::Symbolic);

        reset_mode();
        assert_eq!(get_mode(), GmathMode::default());
    }
}
