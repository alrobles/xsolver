//! Pure `no_std` + `libm` dense and packed linear algebra helpers.

use alloc::vec::Vec;

#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        s += a * b;
    }
    s
}

#[inline]
pub fn nrm2(x: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        let abs_v = libm::fabs(v);
        if abs_v != 0.0 {
            if scale < abs_v {
                let r = scale / abs_v;
                ssq = 1.0 + ssq * r * r;
                scale = abs_v;
            } else {
                let r = abs_v / scale;
                ssq += r * r;
            }
        }
    }
    scale * libm::sqrt(ssq)
}

#[inline]
pub fn inf_norm(x: &[f64]) -> f64 {
    let mut m = 0.0;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = libm::fabs(v);
        if a > m {
            m = a;
        }
    }
    m
}

#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

#[inline]
pub fn scal(alpha: f64, x: &mut [f64]) {
    for xi in x.iter_mut() {
        *xi *= alpha;
    }
}

/// Packed lower-triangular symmetric matrix-vector product `y = alpha * A * x + beta * y`.
pub fn dspmv_lower(n: usize, alpha: f64, ap: &[f64], x: &[f64], beta: f64, y: &mut [f64]) {
    for yi in y.iter_mut().take(n) {
        *yi *= beta;
    }
    let mut kk = 0usize;
    for j in 0..n {
        let tmp1 = alpha * x[j];
        let mut tmp2 = 0.0;
        y[j] += tmp1 * ap[kk];
        for (k, i) in (kk + 1..).zip((j + 1)..n) {
            y[i] += tmp1 * ap[k];
            tmp2 += ap[k] * x[i];
        }
        y[j] += alpha * tmp2;
        kk += n - j;
    }
}

/// Packed lower-triangular symmetric rank-2 update `A += alpha * (x * y^T + y * x^T)`.
pub fn dspr2_lower(n: usize, alpha: f64, x: &[f64], y: &[f64], ap: &mut [f64]) {
    let mut kk = 0usize;
    for j in 0..n {
        if x[j] != 0.0 || y[j] != 0.0 {
            let tmp1 = alpha * y[j];
            let tmp2 = alpha * x[j];
            for (k, i) in (kk..).zip(j..n) {
                ap[k] += x[i] * tmp1 + y[i] * tmp2;
            }
        }
        kk += n - j;
    }
}

/// Validate packed lower-triangular symmetric matrix is strictly positive definite.
pub fn spchol_valid(n: usize, ap: &mut [f64]) -> bool {
    if n == 0 {
        return false;
    }
    let mut max_diag = 0.0_f64;
    let mut kk_scan = 0usize;
    for j in 0..n {
        let d = ap[kk_scan];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        if d > max_diag {
            max_diag = d;
        }
        kk_scan += n - j;
    }
    let tol = 1e-15 * libm::fmax(max_diag, 1e-300);
    let mut kk = 0usize;
    for j in 0..n {
        let mut sum = ap[kk];
        for k in 0..j {
            let idx = k * (2 * n - k + 1) / 2 + (j - k);
            sum -= ap[idx] * ap[idx];
        }
        if sum.is_nan() || sum <= tol || sum.is_infinite() {
            return false;
        }
        let diag = libm::sqrt(sum);
        ap[kk] = diag;
        let inv_diag = 1.0 / diag;
        for i in (j + 1)..n {
            let ij = kk + (i - j);
            let mut s = ap[ij];
            for k in 0..j {
                let ki = k * (2 * n - k + 1) / 2 + (i - k);
                let kj = k * (2 * n - k + 1) / 2 + (j - k);
                s -= ap[ki] * ap[kj];
            }
            ap[ij] = s * inv_diag;
        }
        kk += n - j;
    }
    true
}

/// Dense symmetric matrix-vector product `y = A * x` (column-major `n x n`).
pub fn symv_dense(n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += a[i + j * n] * x[j];
        }
        y[i] = s;
    }
}

/// In-place Cholesky factorization `A = L L^T` (column-major `n x n`).
pub fn cholesky_in_place(a: &mut [f64], n: usize) -> bool {
    let mut max_diag = 0.0_f64;
    for j in 0..n {
        let d = a[j + j * n];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    let tol = 1e-15 * libm::fmax(max_diag, 1e-300);
    for j in 0..n {
        let mut s = a[j + j * n];
        for k in 0..j {
            s -= a[j + k * n] * a[j + k * n];
        }
        if s.is_nan() || s <= tol || s.is_infinite() {
            return false;
        }
        let ljj = libm::sqrt(s);
        a[j + j * n] = ljj;
        for i in (j + 1)..n {
            let mut t = a[i + j * n];
            for k in 0..j {
                t -= a[i + k * n] * a[j + k * n];
            }
            a[i + j * n] = t / ljj;
        }
    }
    true
}

/// Solve `L L^T x = b` in place given lower-triangular `L` (column-major `n x n`).
pub fn cholesky_solve_in_place(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i + k * n] * b[k];
        }
        b[i] = s / l[i + i * n];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= l[k + i * n] * b[k];
        }
        b[i] = s / l[i + i * n];
    }
}

/// Pack dense column-major symmetric `n x n` matrix into lower-triangular packed `Vec<f64>`.
pub fn pack_lower_from_dense(n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * (n + 1) / 2);
    for j in 0..n {
        for i in j..n {
            out.push(0.5 * (a[i + j * n] + a[j + i * n]));
        }
    }
    out
}

/// Unpack packed lower-triangular symmetric matrix into dense column-major `n x n`.
pub fn unpack_lower_to_dense(n: usize, lt: &[f64], out: &mut [f64]) {
    let mut k = 0usize;
    for j in 0..n {
        for i in j..n {
            let v = lt[k];
            out[i + j * n] = v;
            out[j + i * n] = v;
            k += 1;
        }
    }
}

/// Dual Powell damped-BFGS update on dense inverse Hessian `H` (`n x n` column-major).
/// Applies `s_tilde = theta * s + (1 - theta) * (H * y)` when `s^T y < 0.2 * y^T H y`
/// to preserve strict SPD without discarding curvature information.
pub fn damped_bfgs_inv_update(
    n: usize,
    h_mat: &mut [f64],
    s: &[f64],
    y: &[f64],
    hy_buf: &mut [f64],
    s_tilde_buf: &mut [f64],
) -> bool {
    let sy = dot(s, y);
    let sn2 = dot(s, s);
    let yn2 = dot(y, y);
    if !sy.is_finite() || sn2 <= 1e-30 || yn2 <= 1e-30 {
        return false;
    }
    symv_dense(n, h_mat, y, hy_buf);
    let yhy = dot(y, hy_buf);
    if !yhy.is_finite() || yhy <= 1e-30 {
        return false;
    }
    let theta = if sy >= 1e-8 * libm::sqrt(sn2 * yn2) || sy >= 0.2 * yhy {
        1.0
    } else {
        let denom = yhy - sy;
        if denom <= 1e-30 {
            return false;
        }
        0.8 * yhy / denom
    };
    for i in 0..n {
        s_tilde_buf[i] = theta * s[i] + (1.0 - theta) * hy_buf[i];
    }
    let sty = dot(s_tilde_buf, y);
    if !sty.is_finite() || sty <= 1e-30 {
        return false;
    }
    let inv_sty = 1.0 / sty;
    let coeff_ss = (1.0 + yhy * inv_sty) * inv_sty;
    for j in 0..n {
        let sj = s_tilde_buf[j];
        let hyj = hy_buf[j];
        for i in j..n {
            let delta = coeff_ss * s_tilde_buf[i] * sj - inv_sty * (hy_buf[i] * sj + s_tilde_buf[i] * hyj);
            let val = h_mat[i + j * n] + delta;
            h_mat[i + j * n] = val;
            h_mat[j + i * n] = val;
        }
    }
    true
}

/// Powell damped-BFGS update on direct SPD Hessian `B` (`n x n` column-major).
pub fn damped_bfgs_hess_update(
    n: usize,
    b_mat: &mut [f64],
    s: &[f64],
    y: &[f64],
    bs_buf: &mut [f64],
    r_buf: &mut [f64],
) -> bool {
    symv_dense(n, b_mat, s, bs_buf);
    let sbs = dot(s, bs_buf);
    if !sbs.is_finite() || sbs <= 1e-30 {
        return false;
    }
    let sy = dot(s, y);
    if !sy.is_finite() {
        return false;
    }
    let theta = if sy >= 0.2 * sbs {
        1.0
    } else {
        let denom = sbs - sy;
        if denom <= 1e-30 {
            return false;
        }
        0.8 * sbs / denom
    };
    for i in 0..n {
        r_buf[i] = theta * y[i] + (1.0 - theta) * bs_buf[i];
    }
    let sr = dot(s, r_buf);
    if !sr.is_finite() || sr <= 1e-30 {
        return false;
    }
    let inv_sr = 1.0 / sr;
    let inv_sbs = 1.0 / sbs;
    for j in 0..n {
        let rj = r_buf[j];
        let bsj = bs_buf[j];
        for i in j..n {
            let val = b_mat[i + j * n] + r_buf[i] * rj * inv_sr - bs_buf[i] * bsj * inv_sbs;
            b_mat[i + j * n] = val;
            b_mat[j + i * n] = val;
        }
    }
    true
}
