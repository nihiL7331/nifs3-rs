use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn len_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    pub fn dist_sq(self, other: Self) -> f64 {
        (self - other).len_sq()
    }

    pub fn dist(self, other: Self) -> f64 {
        self.dist_sq(other).sqrt()
    }

    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    pub fn lerp(self, other: Self, t: f64) -> Self {
        self + (other - self) * t
    }
}

impl Add for Vec2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl Div<f64> for Vec2 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self {
            x: self.x / rhs,
            y: self.y / rhs,
        }
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
        }
    }
}

impl Mul<Vec2> for f64 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Vec2 {
        Vec2 {
            x: self * rhs.x,
            y: self * rhs.y,
        }
    }
}

impl Neg for Vec2 {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }
}

impl Sub for Vec2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TridiagMat {
    pub dl: Vec<f64>,
    pub d: Vec<f64>,
    pub du: Vec<f64>,
}

impl TridiagMat {
    pub fn new(dl: Vec<f64>, d: Vec<f64>, du: Vec<f64>) -> Self {
        let exp = d.len().saturating_sub(1);
        assert_eq!(dl.len(), exp, "dl must have length n - 1");
        assert_eq!(du.len(), exp, "du must have length n - 1");
        Self { dl, d, du }
    }

    pub fn len(&self) -> usize {
        self.d.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Solves tridiagonal system of equations using Thomas algorithm.
    /// It's a simplified form of Gaussian elimination.
    /// Given an equation:
    ///
    /// |  b0  c0                0    | | x0 |   | d0 |
    /// |  a0  b1  c1                 | | x1 |   | d1 |
    /// |   0  a1  b2    …            | | x2 | = | d2 |
    /// |             …  …     c_n-1  | | …  |   | …  |
    /// |   0            a_n-1  b_n   | | xn |   | dn |
    ///
    /// where a, b, c are fields of the TridiagMat (in order): `dl`, `d` and `du`,
    /// and d is `rhs`, obtains the solution (vector x) in O(N) time.
    /// It IS numerically stable, given that the matrix is strictly diagonally dominant.
    ///
    /// It evaluates new coefficients as follows:
    ///
    ///        { c_i / b_i                  : i = 0,
    /// c'_i = {
    ///        { c_i / (b_i - a_i-1 c'_i-1) : i = 1, 2, …, n - 2
    ///
    ///        { d_i / b_i                                   : i = 0,
    /// d'_i = {
    ///        { (d_i - a_i-1 d'_i-1) / (b_i - a_i-1 c'_i-1) : i = 1, 2, …, n - 1
    ///
    /// Then the solution is obtained by back substitution:
    ///
    ///       { d'_i - c'i x_i+1 : i = 0, 1, …, n - 2
    /// x_i = {
    ///       { d'_i             : i = n - 1
    ///
    /// source: https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm
    ///
    /// Asserts that length of the slice/vector is equal to matrix dimension count.
    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.len();
        assert_eq!(rhs.len(), n, "vector must have length equal to matrix dim");

        if n == 0 {
            return Vec::new();
        } else if n == 1 {
            return vec![rhs[0] / self.d[0] /* d_prime[0] */];
        }

        let mut c_prime = vec![0.0; n - 1];
        c_prime[0] = self.du[0] / self.d[0];
        for i in 1..n - 1 {
            c_prime[i] = self.du[i] / (self.d[i] - self.dl[i - 1] * c_prime[i - 1]);
        }

        let mut d_prime = vec![0.0; n];
        d_prime[0] = rhs[0] / self.d[0];
        for i in 1..n {
            let dld_prime = self.dl[i - 1] * d_prime[i - 1];
            let dlc_prime = self.dl[i - 1] * c_prime[i - 1];
            d_prime[i] = (rhs[i] - dld_prime) / (self.d[i] - dlc_prime);
        }

        let mut x = d_prime;
        for i in (0..n - 1).rev() {
            x[i] -= c_prime[i] * x[i + 1];
        }

        x
    }

    /// Returns result of matrix multiplication between given matrix and `x`, that is:
    ///
    /// |  d0   du0               0   | | x0 |
    /// |  dl0  d1   du1              | | x1 |
    /// |   0   dl1  d2    …          | | x2 |
    /// |             …    …    dun-1 | | …  |
    /// |   0            dln-1   dn   | | xn |
    ///
    /// where dl, d and du are fields of TridiagMat struct, they represent (in order):
    /// subdiagonal, diagonal and superdiagonal of the matrix.
    ///
    /// Asserts that length of `x` is equal to matrix dimension count.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        let n = self.len();
        assert_eq!(x.len(), n, "vector x must have length equal to matrix dim");

        let mut res = vec![0.0; n];
        for i in 0..n {
            res[i] = self.d[i] * x[i];
            if i > 0 {
                res[i] += self.dl[i - 1] * x[i - 1];
            }
            if i + 1 < n {
                res[i] += self.du[i] * x[i + 1];
            }
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-10;

    fn assert_approx(a: f64, b: f64) {
        assert!((a - b).abs() < EPS, "expected {b}, got {a}");
    }

    fn assert_vec_approx(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len(), "size mismatch between two vectors");

        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < EPS,
                "mismatch at index {i}: expected {y}, got {x}"
            );
        }
    }

    #[test]
    fn vec2_basic() {
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(4.0, 6.0);
        assert_approx(a.dist_sq(b), 25.0);
        assert_approx(a.dist(b), 5.0);
        assert_eq!(a + b, Vec2::new(5.0, 8.0));
        assert_eq!(2.0 * a, a * 2.0);
    }

    #[test]
    fn tridiag_empty_and_single() {
        let empty = TridiagMat::new(vec![], vec![], vec![]);
        assert_eq!(empty.solve(&[]), vec![]);

        let single = TridiagMat::new(vec![], vec![4.0], vec![]);
        assert_eq!(single.solve(&[10.0]), &[2.5]);
    }

    #[test]
    fn tridiag_2x2() {
        // | 2 1 | | x0 | = | 5 |
        // | 1 3 | | x1 | = | 5 |
        //
        // => x = [2, 1]
        let m = TridiagMat::new(vec![1.0], vec![2.0, 3.0], vec![1.0]);
        let rhs = vec![5.0, 5.0];
        let x = m.solve(&rhs);
        assert_vec_approx(&x, &[2.0, 1.0]);
        assert_vec_approx(&m.mul_vec(&x), &rhs);
    }

    #[test]
    fn tridiag_5x5() {
        let m = TridiagMat::new(
            vec![1.0, 0.5, 2.0, 1.5],
            vec![4.0, 5.0, 6.0, 7.0, 4.0],
            vec![0.5, 1.0, 1.5, 1.0],
        );
        let rhs = vec![1.0, -2.0, 3.0, 0.5, 4.0];
        let x = m.solve(&rhs);
        assert_vec_approx(&m.mul_vec(&x), &rhs);
    }

    #[test]
    #[should_panic]
    fn tridiag_mismatched_dims() {
        let _ = TridiagMat::new(vec![1.0], vec![2.0, 3.0, 4.0], vec![1.0, 1.0]);
    }
}
