//! Parsing: string literal to StackValue conversion
//!
//! 5-phase parsing: fractions, repeating decimals, hex/binary, decimals, named constants, integers.
//! Mode routing integration for compute_mode override.

use super::format::FascFormat;
use super::{StackValue, StackEvaluator};
#[allow(unused_imports)]
use crate::fixed_point::i256::I256;
#[allow(unused_imports)]
use crate::fixed_point::i512::I512;
use crate::fixed_point::universal::tier_types::CompactShadow;
use crate::fixed_point::domains::symbolic::rational::rational_number::{RationalNumber, OverflowDetected};
use crate::fixed_point::universal::ConstantId;

impl<T: FascFormat> StackEvaluator<T> {
    /// Parse literal string: single-pass byte classifier
    ///
    /// **ARCHITECTURE**: Prefix checks + single byte scan + dispatch. Zero heap allocation.
    /// Replaces former CHD hash (~100ns) + NumberClassifier (~300-500ns) pipeline.
    ///
    /// **ROUTING ORDER** (fastest-exit-first):
    /// 1. Prefix check: 0x/0b/0t → Binary/Ternary (2 byte reads, no scan)
    /// 2. First byte: alphabetic → named constant (1 byte read, no scan)
    /// 3. Single-pass scan: detect '/' and '.' simultaneously
    ///    a. '/' found → Fraction → Symbolic (short-circuits scan)
    ///    b. '.' + "..." suffix → Repeating decimal → Symbolic
    ///    c. '.' found → Decimal (proven exact: 10^N = 2^N × 5^N)
    /// 4. Default → integer → Binary
    pub(crate) fn parse_literal(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let bytes = s.as_bytes();
        let len = bytes.len();
        if len == 0 {
            return Err(OverflowDetected::ParseError);
        }

        // FAST PREFIX CHECK: Hex/binary/ternary prefixes (0x/0b/0t)
        // Checked before byte scan because prefix is 2 bytes at known position.
        if len > 1 && bytes[0] == b'0' {
            match bytes[1] {
                b'x' | b'X' => return self.parse_binary_hex(s),
                b'b' | b'B' => return self.parse_binary_bin(s),
                b't' | b'T' => return self.parse_ternary_value(&s[2..]),
                _ => {}
            }
        }

        // FAST FIRST-BYTE CHECK: Alphabetic → named constant (pi, e, sqrt2, ...)
        // No scan needed — single byte read.
        if bytes[0].is_ascii_alphabetic() || bytes[0] > 127 {
            return self.parse_named_constant(s);
        }

        // SINGLE-PASS BYTE SCAN: Detect '/' and '.' in one traversal.
        // For the dominant case ("1.5", "3.14159"), this replaces two separate
        // full-string scans with one. Short-circuits on '/' (fractions are rare).
        let mut has_slash = false;
        let mut has_dot = false;
        for &b in bytes {
            if b == b'/' { has_slash = true; break; } // slash found — no need to continue
            if b == b'.' { has_dot = true; }           // dot found — keep scanning for '/'
        }

        if has_slash {
            return self.parse_fraction(s);
        }

        // REPEATING DECIMAL CHECK: "0.333..." — must have dot AND end with "..."
        // Only checked when we already know a dot exists (from the scan above).
        if has_dot && len > 3
            && bytes[len - 3] == b'.'
            && bytes[len - 2] == b'.'
            && bytes[len - 1] == b'.'
        {
            return self.parse_repeating_decimal(s);
        }

        // DECIMAL: Contains '.' → Decimal domain (proven exact)
        // MATHEMATICAL PROOF: ALL decimal strings are exact in Decimal domain.
        // Denominator = 10^N = 2^N × 5^N. GCD cannot introduce new primes.
        if has_dot {
            return self.parse_decimal(s);
        }

        // DEFAULT: Integer → Binary
        self.parse_integer(s)
    }

    /// Parse decimal string
    ///
    /// For ≤38 fractional digits: direct i128 path (Decimal domain).
    /// For >38 fractional digits: use two-part parsing (Q256.256 only) or
    /// truncate to 38 digits (i128 scale factor limit).
    ///
    /// All formats accept up to 38 fractional digits via the i128 path.
    /// The decimal→binary conversion naturally rounds to the closest
    /// representable Q-format value. Do NOT truncate to the format's precision
    /// before conversion: truncation introduces different rounding than
    /// the mathematically correct round-to-nearest.
    pub(crate) fn parse_decimal(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let dot_pos = s.find('.').ok_or(OverflowDetected::ParseError)?;
        if s[dot_pos + 1..].contains('.') {
            return Err(OverflowDetected::ParseError);
        }

        let (is_negative, integer_str) = if let Some(rest) = s[..dot_pos].strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s[..dot_pos].strip_prefix('+') {
            (false, rest)
        } else {
            (false, &s[..dot_pos])
        };
        let fractional_str = &s[dot_pos + 1..];

        // Strict ASCII digit validation BEFORE any slicing or `.parse::<i128>()`:
        // - prevents UTF-8 char-boundary panics when truncating `fractional_str`
        // - prevents silent mis-parses like "1.-5" -> 0.95 or "--1.5" -> 0.5
        if integer_str.is_empty() && fractional_str.is_empty() {
            return Err(OverflowDetected::ParseError);
        }
        if !integer_str.bytes().all(|b| b.is_ascii_digit())
            || !fractional_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(OverflowDetected::ParseError);
        }
        let integer_digits = if integer_str.is_empty() { "0" } else { integer_str };
        if fractional_str.is_empty() {
            return self.parse_decimal_as_binary(s);
        }
        let frac_len = fractional_str.len();

        // All formats use the i128 path for ≤38 digits (10^38 fits in i128).
        // Q256.256 extends to 76 digits via two-part parsing.
        let max_frac: usize = T::PARSE_MAX_FRAC;

        if T::NARROW_DECIMAL && frac_len > max_frac {
            let sym_frac_full = fractional_str.trim_end_matches('0');
            let int_digits = integer_digits.trim_start_matches('0').len();
            let budget = 38usize.saturating_sub(int_digits);
            if sym_frac_full.len() > budget {
                return self.parse_decimal_as_binary(s);
            }
            let sym_len = sym_frac_full.len().min(budget);
            if sym_len > max_frac {
                let sym_frac = &sym_frac_full[..sym_len];
                if let (Ok(int_mag), Ok(frac_mag)) =
                    (integer_digits.parse::<i128>(), sym_frac.parse::<i128>())
                {
                    let den = 10_i128.pow(sym_len as u32);
                    if let Some(mag) = int_mag
                        .checked_mul(den)
                        .and_then(|v| v.checked_add(frac_mag))
                    {
                        let num = if is_negative { -mag } else { mag };
                        return Ok(StackValue::Symbolic(RationalNumber::new(num, den as u128)));
                    }
                }
            }
        }

        if !T::NARROW_DECIMAL && frac_len > max_frac {
            return self.parse_decimal_as_binary(s);
        }

        let effective_frac_len = frac_len.min(max_frac);
        let effective_frac_str = &fractional_str[..effective_frac_len];
        if effective_frac_len > 38 {
            return self.parse_decimal_as_binary(s);
        }

        let (Ok(integer_part), Ok(fractional_part)) =
            (integer_digits.parse::<i128>(), effective_frac_str.parse::<i128>())
        else {
            return self.parse_decimal_as_binary(s);
        };
        let integer_part = if is_negative {
            integer_part.checked_neg().ok_or(OverflowDetected::TierOverflow)?
        } else {
            integer_part
        };
        let decimals = effective_frac_len as u8;
        let scale = 10_i128.pow(decimals as u32);
        let Some(scaled) = integer_part
            .checked_mul(scale)
            .and_then(|v| v.checked_add(if is_negative { -fractional_part } else { fractional_part }))
        else {
            return self.parse_decimal_as_binary(s);
        };
        match T::try_to_binary_storage(scaled) {
            Ok(storage) => {
                let shadow = CompactShadow::from_rational(scaled, scale as u128);
                Ok(StackValue::Decimal(decimals, storage, shadow))
            }
            Err(_) => Ok(StackValue::Symbolic(RationalNumber::new(scaled, scale as u128))),
        }
    }

    /// A decimal literal the Decimal domain cannot hold, converted exactly to
    /// binary storage: nearest, ties toward +infinity, any digit count;
    /// `TierOverflow` beyond the storage range.
    fn parse_decimal_as_binary(&self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let unsigned = s
            .strip_prefix('-')
            .or_else(|| s.strip_prefix('+'))
            .unwrap_or(s);
        if !unsigned.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return Err(OverflowDetected::ParseError);
        }
        match T::literal_to_storage(s) {
            Some(Ok(storage)) => Ok(StackValue::Binary(
                self.profile_max_binary_tier(),
                storage,
                CompactShadow::None,
            )),
            Some(Err(e)) => Err(e),
            None => Err(OverflowDetected::ParseError),
        }
    }

    /// Parse repeating decimal notation (0.333..., 0.142857...)
    pub(crate) fn parse_repeating_decimal(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let trimmed = s.strip_suffix("...").ok_or(OverflowDetected::ParseError)?;
        let dot_pos = trimmed.find('.').ok_or(OverflowDetected::ParseError)?;
        if trimmed[dot_pos + 1..].contains('.') {
            return Err(OverflowDetected::ParseError);
        }

        let (is_negative, int_str) = if let Some(rest) = trimmed[..dot_pos].strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = trimmed[..dot_pos].strip_prefix('+') {
            (false, rest)
        } else {
            (false, &trimmed[..dot_pos])
        };
        let repeating_str = &trimmed[dot_pos + 1..];

        if int_str.is_empty()
            || repeating_str.is_empty()
            || !int_str.bytes().all(|b| b.is_ascii_digit())
            || !repeating_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(OverflowDetected::ParseError);
        }
        if repeating_str.len() > 38 {
            return Err(OverflowDetected::Overflow);
        }

        let int_mag = int_str.parse::<i128>()
            .map_err(|_| OverflowDetected::ParseError)?;
        let rep_len = repeating_str.len() as u32;
        let rep_value = repeating_str.parse::<i128>()
            .map_err(|_| OverflowDetected::ParseError)?;

        let denominator = 10_i128.pow(rep_len)
            .checked_sub(1)
            .ok_or(OverflowDetected::Overflow)?;

        let mag_numerator = int_mag
            .checked_mul(denominator)
            .and_then(|v| v.checked_add(rep_value))
            .ok_or(OverflowDetected::Overflow)?;
        let numerator = if is_negative {
            mag_numerator.checked_neg().ok_or(OverflowDetected::Overflow)?
        } else {
            mag_numerator
        };

        let rational = RationalNumber::new(numerator, denominator as u128);
        Ok(StackValue::Symbolic(rational))
    }

    /// Parse hex literal to binary domain: the integer it denotes (`0xFF` is 255).
    pub(crate) fn parse_binary_hex(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let hex_str = s
            .strip_prefix("0x")
            .or_else(|| s.strip_prefix("0X"))
            .ok_or(OverflowDetected::ParseError)?;
        if hex_str.is_empty() || !hex_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(OverflowDetected::ParseError);
        }
        let value = i128::from_str_radix(hex_str, 16)
            .map_err(|_| OverflowDetected::ParseError)?;
        self.integer_value(value)
    }

    /// Parse binary literal: the integer it denotes (`0b101` is 5), as hex.
    pub(crate) fn parse_binary_bin(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let bin_str = s
            .strip_prefix("0b")
            .or_else(|| s.strip_prefix("0B"))
            .ok_or(OverflowDetected::ParseError)?;
        if bin_str.is_empty() || !bin_str.bytes().all(|b| b == b'0' || b == b'1') {
            return Err(OverflowDetected::ParseError);
        }
        let value = i128::from_str_radix(bin_str, 2)
            .map_err(|_| OverflowDetected::ParseError)?;
        self.integer_value(value)
    }

    /// Parse fraction to symbolic domain
    pub(crate) fn parse_fraction(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        let slash_pos = s.find('/').ok_or(OverflowDetected::ParseError)?;
        if s[slash_pos + 1..].contains('/') {
            return Err(OverflowDetected::ParseError);
        }

        let num_raw = &s[..slash_pos];
        let den_raw = &s[slash_pos + 1..];
        let num_digits = num_raw
            .strip_prefix('-')
            .or_else(|| num_raw.strip_prefix('+'))
            .unwrap_or(num_raw);
        if num_digits.is_empty()
            || den_raw.is_empty()
            || !num_digits.bytes().all(|b| b.is_ascii_digit())
            || !den_raw.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(OverflowDetected::ParseError);
        }

        let numerator = num_raw.parse::<i128>()
            .map_err(|_| OverflowDetected::ParseError)?;
        let denominator = den_raw.parse::<u128>()
            .map_err(|_| OverflowDetected::ParseError)?;

        if denominator == 0 {
            return Err(OverflowDetected::DivisionByZero);
        }

        let rational = RationalNumber::new(numerator, denominator);
        Ok(StackValue::Symbolic(rational))
    }

    /// Parse integer to most appropriate domain
    ///
    /// **CRITICAL**: Must convert integer to Q-format by shifting left
    /// - Q64.64: value << 64
    /// - Q128.128: value << 128
    /// - Q256.256: value << 256
    pub(crate) fn parse_integer(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        match s.parse::<i128>() {
            Ok(value) => self.integer_value(value),
            // Beyond i128: the Q256.256 range (2^255) still holds it; before
            // 0.6.4 this was a ParseError. Exact conversion or TierOverflow.
            Err(_) => self.parse_decimal_as_binary(s),
        }
    }

    /// An integer literal's value: binary storage when it fits the format's
    /// integer range, the exact rational otherwise.
    fn integer_value(&self, value: i128) -> Result<StackValue<T>, OverflowDetected> {
        // Create shadow: exact rational = value/1
        let shadow = CompactShadow::from_rational(value, 1);

        // Convert to the format's Q-format (shift left by fractional bits)
        let storage_tier = self.profile_max_binary_tier();

        match T::integer_value(value) {
            Some(q_value) => Ok(StackValue::Binary(storage_tier, q_value, shadow)),
            // Out-of-range integers fall back to the exact Symbolic domain
            // (0.5.0 item 0: the ladder top never fails).
            None => Ok(StackValue::Symbolic(RationalNumber::from_ratio(value, 1))),
        }


    }

    /// Parse named mathematical constant via fast hardcoded match
    ///
    /// **PURPOSE**: Replaces NumberClassifier + parse_mathematical_constant() path
    /// for alphabetic inputs. O(1) match on ~10 known constant names.
    ///
    /// **PRECISION**: Uses SymbolicConstants high-precision methods (per format:
    /// 19/38/77 decimals), NOT crude rational approximations.
    ///
    /// **EXAMPLES**: "pi" → π (full precision), "e" → Euler's number, "sqrt2" → √2
    pub(crate) fn parse_named_constant(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        use crate::fixed_point::domains::symbolic::rational::mathematical_constants::SymbolicConstants;

        // Fast match on ASCII constant names and UTF-8 symbols.
        // Returns the format's full precision from build.rs-generated constants.
        let rational = match s {
            "pi" | "PI" | "Pi" | "π" => {
                SymbolicConstants::pi_high_precision()
            }
            "e" | "E" => {
                SymbolicConstants::e_high_precision()
            }
            "sqrt2" | "SQRT2" | "√2" => {
                SymbolicConstants::sqrt_2_high_precision()
            }
            "sqrt3" | "SQRT3" | "√3" => {
                SymbolicConstants::sqrt_3_high_precision()
            }
            "phi" | "PHI" | "φ" => {
                SymbolicConstants::golden_ratio_high_precision()
            }
            "ln2" | "LN2" => {
                SymbolicConstants::ln_2_high_precision()
            }
            "ln10" | "LN10" => {
                SymbolicConstants::ln_10()
            }
            "gamma" | "γ" => {
                SymbolicConstants::euler_gamma_high_precision()
            }
            _ => {
                return Err(OverflowDetected::ParseError);
            }
        };

        Ok(StackValue::Symbolic(rational))
    }

    /// Parse value into ternary domain via `0t` prefix.
    ///
    /// **FLOAT-FREE**: Pure integer parsing, no f64 contamination
    /// **ALGORITHM**: Converts decimal string to base-3 scaled integer via UniversalTernaryFixed
    /// **STORAGE**: Ternary(tier, raw_value) where raw_value = value × 3^frac_trits
    /// **PREFIX**: `0t1.5` → parse "1.5" → base-3 fixed-point representation
    pub(crate) fn parse_ternary_value(&mut self, s: &str) -> Result<StackValue<T>, OverflowDetected> {
        use crate::fixed_point::domains::balanced_ternary::UniversalTernaryFixed;
        let ternary = UniversalTernaryFixed::from_str(s)?;
        let (tier, storage) = T::ternary_to_storage(&ternary)?;

        // Create shadow: raw_value / 3^frac_trits (when both fit in i128/u128)
        let shadow = {
            let frac_trits: u32 = match tier {
                1 => 10, 2 => 20, 3 => 40, 4 => 80, _ => 160,
            };
            // 3^80 (≈1.48e38) fits in u128, 3^160 does not
            if frac_trits <= 80 {
                let den = 3u128.pow(frac_trits);

                let raw_opt: Option<i128> = T::storage_to_i128_opt(&storage);

                match raw_opt {
                    Some(raw) => CompactShadow::from_rational(raw, den),
                    None => CompactShadow::None,
                }
            } else {
                CompactShadow::None
            }
        };
        Ok(StackValue::Ternary(tier, storage, shadow))
    }

    /// Load mathematical constant with the format's full precision
    pub(crate) fn load_constant(&mut self, constant: ConstantId) -> Result<StackValue<T>, OverflowDetected> {
        use crate::fixed_point::domains::symbolic::rational::mathematical_constants::SymbolicConstants;

        match constant {
            ConstantId::Pi => {
                Ok(StackValue::Symbolic(SymbolicConstants::pi_high_precision()))
            }
            ConstantId::E => {
                Ok(StackValue::Symbolic(SymbolicConstants::e_high_precision()))
            }
            ConstantId::Sqrt2 => {
                Ok(StackValue::Symbolic(SymbolicConstants::sqrt_2_high_precision()))
            }
            ConstantId::Phi => {
                Ok(StackValue::Symbolic(SymbolicConstants::golden_ratio_high_precision()))
            }
            ConstantId::EulerGamma => {
                Ok(StackValue::Symbolic(SymbolicConstants::euler_gamma_high_precision()))
            }
        }
    }

}
