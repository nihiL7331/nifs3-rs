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
