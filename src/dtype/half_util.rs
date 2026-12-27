//! Half-precision float conversion utilities.

/// Convert f32 to half-precision bit representation.
///
/// If `is_f16` is true, converts to IEEE 754 half-precision (F16).
/// If false, converts to brain floating point (BF16).
///
/// Rounds to the nearest value, ties to even, with or without the `f16`
/// feature.
pub fn half_from_f32_util(value: f32, is_f16: bool) -> u16 {
    #[cfg(feature = "f16")]
    {
        if is_f16 {
            half::f16::from_f32(value).to_bits()
        } else {
            half::bf16::from_f32(value).to_bits()
        }
    }
    #[cfg(not(feature = "f16"))]
    {
        if is_f16 {
            f16_bits(value)
        } else {
            bf16_bits(value)
        }
    }
}

/// `bits >> shift`, rounded to nearest with ties to even.
#[cfg(any(test, not(feature = "f16")))]
fn shift_round(bits: u32, shift: u32) -> u32 {
    let kept = bits >> shift;
    let lost = bits & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    kept + u32::from(lost > half || (lost == half && kept & 1 == 1))
}

#[cfg(any(test, not(feature = "f16")))]
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        // Keep the payload, and set the quiet bit so that it stays a NaN.
        return (bits >> 16) as u16 | 0x40;
    }
    // A carry out of the fraction moves into the exponent, up to infinity.
    shift_round(bits, 16) as u16
}

#[cfg(any(test, not(feature = "f16")))]
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let magnitude = bits & 0x7FFF_FFFF;
    let exponent = magnitude >> 23;
    let rounded = if value.is_nan() {
        0x7E00 | ((magnitude & 0x7F_FFFF) >> 13)
    } else if exponent >= 143 {
        // 2^16 and above
        0x7C00
    } else if exponent >= 113 {
        // Normal: move the exponent bias from 127 to 15
        shift_round(magnitude - (112 << 23), 13)
    } else if exponent >= 102 {
        // Subnormal: the leading 1 becomes explicit
        shift_round((magnitude & 0x7F_FFFF) | 0x80_0000, 126 - exponent)
    } else {
        0
    };
    sign | rounded as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_nearest_even() {
        assert_eq!(f16_bits(1.0), 0x3C00);
        assert_eq!(f16_bits(0.1), 0x2E66);
        assert_eq!(f16_bits(65504.0), 0x7BFF);
        assert_eq!(f16_bits(65520.0), 0x7C00);
        assert_eq!(f16_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(f16_bits(2f32.powi(-25)), 0x0000);
        assert_eq!(f16_bits(-0.0), 0x8000);
        assert_eq!(bf16_bits(0.1), 0x3DCD);
        assert_eq!(bf16_bits(f32::MAX), 0x7F80);
    }

    #[cfg(feature = "f16")]
    #[test]
    fn matches_the_half_crate() {
        // A prime step visits every exponent with varied fractions.
        for bits in (0..=u32::MAX).step_by(1021) {
            let value = f32::from_bits(bits);
            assert_eq!(
                f16_bits(value),
                half::f16::from_f32(value).to_bits(),
                "f16 {bits:#x}"
            );
            assert_eq!(
                bf16_bits(value),
                half::bf16::from_f32(value).to_bits(),
                "bf16 {bits:#x}"
            );
        }
    }
}
