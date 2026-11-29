//! Floats too small to hear, taken to zero. A float below 1.2e-38 is a
//! denormal, and on x86 each multiply or add that meets one costs a hundred
//! times what it does with a normal float; a sound that fades out for good
//! (a filter's memory, an exponential decay a title never cuts) ends in
//! them, and a mixer thread that meets thousands of them in a block is late.
//! Everything of ours that multiplies a title's samples by a table (the
//! resampler, the convolution) takes its input through [`flush`], at a floor
//! (-360 dB) where the product of two floats above it is still a normal
//! float.

/// Below this a float is zero for our purposes: 1e-18 times 1e-18 is
/// 1e-36, above the smallest normal float (1.2e-38).
pub const FLOOR: f32 = 1e-18;

/// `v`, or zero when it is too small to hear (NaN and infinities pass).
#[inline]
pub fn flush(v: f32) -> f32 {
    if v.abs() < FLOOR { 0.0 } else { v }
}

/// Flushes every float of `values`.
pub fn flush_all(values: &mut [f32]) {
    for v in values {
        *v = flush(*v);
    }
}

/// How many floats of `values` are denormal.
#[cfg(test)]
pub fn count_denormals(values: &[f32]) -> usize {
    values.iter().filter(|v| v.is_subnormal()).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_cannot_be_heard_is_zero_and_the_rest_is_kept() {
        assert_eq!(flush(1e-40), 0.0);
        assert!(flush(-1e-40).is_sign_positive(), "a zero without a sign");
        assert_eq!(flush(1e-19), 0.0);
        assert_eq!(flush(1e-17), 1e-17);
        assert_eq!(flush(-0.25), -0.25);
        assert!(flush(f32::NAN).is_nan());
        assert_eq!(flush(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn a_product_of_two_floats_that_stay_is_not_a_denormal() {
        let (a, b) = (FLOOR, -FLOOR);
        assert!(!(a * b).is_subnormal() && (a * b) != 0.0);
    }

    #[test]
    fn a_fade_that_is_never_cut_ends_in_zeros() {
        // 0.5 per sample for 200 samples goes through the denormals to zero.
        let mut fade: Vec<f32> = (0..200).map(|n| 0.5f32.powi(n)).collect();
        assert!(count_denormals(&fade) > 0, "the fade passes the denormals");
        flush_all(&mut fade);
        assert_eq!(count_denormals(&fade), 0);
        assert!(fade[59] != 0.0 && fade[60] == 0.0, "cut at 1e-18 (2^-60)");
    }
}
