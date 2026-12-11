//! Scalar trait for [`crate::BlockMatrix`] elements (`data-structures.md` §6.1).

use std::fmt::Debug;

use num_complex::Complex;
use sphaira_comm::Element;

/// Scalar element stored in a [`crate::BlockMatrix`].
///
/// Implemented for `f64` (collinear scope of M2–M5) and `Complex<f64>` (future noncollinear /
/// spin-orbit scope; `data-structures.md` §6.1).
pub trait BlockScalar: Element + Debug + PartialEq {
    /// Binary format scalar kind tag (`0` for `f64`, `1` for `Complex<f64>`).
    const FORMAT_KIND: u32;

    /// Additive identity `0`.
    fn zero() -> Self;

    /// Multiplicative identity `1`.
    fn one() -> Self;

    /// Complex conjugate (`self` for real scalars).
    fn conj(self) -> Self;

    /// Product `self * rhs`.
    fn mul(self, rhs: Self) -> Self;

    /// Difference `self - rhs`.
    fn sub(self, rhs: Self) -> Self;

    /// Magnitude `|self|`.
    fn abs(self) -> f64;

    /// Encodes `self` as little-endian bytes (`8` bytes for `f64`, `16` bytes for `Complex<f64>`).
    fn write_le_bytes(self, out: &mut Vec<u8>);

    /// Decodes a scalar from little-endian bytes starting at `bytes[..Self::BYTE_LEN]`.
    const BYTE_LEN: usize;

    /// Decodes a scalar from a little-endian byte slice of length [`Self::BYTE_LEN`].
    fn from_le_bytes(bytes: &[u8]) -> Self;
}

impl BlockScalar for f64 {
    const FORMAT_KIND: u32 = 0;
    const BYTE_LEN: usize = 8;

    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn one() -> Self {
        1.0
    }

    #[inline]
    fn conj(self) -> Self {
        self
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }

    #[inline]
    fn abs(self) -> f64 {
        f64::abs(self)
    }

    #[inline]
    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8]) -> Self {
        let arr: [u8; 8] = bytes[..8]
            .try_into()
            .expect("f64 requires exactly 8 little-endian bytes");
        f64::from_le_bytes(arr)
    }
}

impl BlockScalar for Complex<f64> {
    const FORMAT_KIND: u32 = 1;
    const BYTE_LEN: usize = 16;

    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }

    #[inline]
    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }

    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }

    #[inline]
    fn abs(self) -> f64 {
        self.norm()
    }

    #[inline]
    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.re.to_le_bytes());
        out.extend_from_slice(&self.im.to_le_bytes());
    }

    #[inline]
    fn from_le_bytes(bytes: &[u8]) -> Self {
        let re: [u8; 8] = bytes[..8]
            .try_into()
            .expect("Complex<f64> real part requires 8 bytes");
        let im: [u8; 8] = bytes[8..16]
            .try_into()
            .expect("Complex<f64> imag part requires 8 bytes");
        Complex::new(f64::from_le_bytes(re), f64::from_le_bytes(im))
    }
}
