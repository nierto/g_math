//! `schur_decompose` on a format with two integer bits (Q2.30).
//!
//! Found by the determinism certificate (`tests/determinism.rs`), 0.7.8: the
//! exceptional shift formed its constants 3/4 and 7/16 as quotients of the
//! compute-tier integers 3, 4, 7 and 16. The compute word of Q2.30 holds
//! integers below 8, so forming 16 panicked ("make_compute_int: integer
//! outside the realtime compute range") inside a function that returns
//! `Result`, on any matrix whose iteration reached an exceptional shift.
//! The constants are now ratios of one (the same values at every format
//! where the old form worked).
//!
//! The matrices are seeded, near I/2 so every entry and every product fits
//! the format. A decomposition that returns `Ok` must reconstruct its input:
//! `Q T Q^T = A` within `BOUND` units, and `Q` must be orthogonal within the
//! same bound. Measured on the corpus: 2 units at worst; 391 of the 400
//! decompose and 9 return an error.

use g_math::fixed_point::imperative::decompose::schur_decompose;
use g_math::fixed_point::{Fixed, FixedMatrix};

type X = Fixed<i32, 30>;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

const BOUND: i64 = 4;

fn max_diff(a: &FixedMatrix<X>, b: &FixedMatrix<X>) -> i64 {
    let mut worst = 0i64;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            worst = worst.max((a.get(i, j).raw() as i64 - b.get(i, j).raw() as i64).abs());
        }
    }
    worst
}

#[test]
fn schur_returns_at_two_integer_bits() {
    let mut r = Rng(0x5c4u64 << 32 | 20261208);
    let half = 1i32 << 29;
    let (mut decomposed, mut refused, mut worst) = (0, 0, 0i64);
    for case in 0..400 {
        let n = 2 + case % 5;
        // |E_ij| < 1/16
        let e: Vec<i32> = (0..n * n).map(|_| (r.next() >> 38) as i32 - (1 << 25)).collect();
        let a = FixedMatrix::from_fn(n, n, |i, j| X::from_raw(if i == j { half + e[i * n + j] } else { e[i * n + j] }));
        match schur_decompose(&a) {
            Ok(s) => {
                decomposed += 1;
                let back = &(&s.q * &s.t) * &s.q.transpose();
                worst = worst.max(max_diff(&back, &a));
                let qqt = &s.q * &s.q.transpose();
                let one = FixedMatrix::from_fn(n, n, |i, j| if i == j { X::from_raw(1 << 30) } else { X::from_raw(0) });
                // 1.0 is representable at Q2.30 (the word reaches just under 2)
                worst = worst.max(max_diff(&qqt, &one));
            }
            Err(_) => refused += 1,
        }
    }
    assert!(decomposed >= 300, "only {decomposed} of 400 decomposed ({refused} refused)");
    assert!(worst <= BOUND, "Q T Q^T or Q Q^T off by {worst} units (bound {BOUND})");
}
