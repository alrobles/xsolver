//! Symmetric Rank-1 (SR1) Trust-Region solver with Steihaug-Toint truncated CG
//! capable of escaping saddle points along negative curvature directions (`Method::TrustSr1`).
//!
//! - `memory == 0`: dense `n x n` SR1 (subject to `opts.max_dense_dim`).
//! - `memory >= 1`: compact `O(m n + m^3)` Limited-Memory SR1 (`B_k = gamma_k I + Psi_k M_k^{-1} Psi_k^T`).

use crate::linalg::{axpy, dot, inf_norm, nrm2, symv_dense};
use crate::traits::SmoothObjective;
use crate::types::{EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common, validate_dense_dim};
use alloc::vec;
use alloc::vec::Vec;

/// Generic Steihaug-Toint truncated CG over any symmetric operator `b_apply(d, bd)`.
#[allow(clippy::too_many_arguments)]
pub fn steihaug_cg_op<F>(
    n: usize,
    g: &[f64],
    delta: f64,
    mut b_apply: F,
    z: &mut [f64],
    r: &mut [f64],
    d: &mut [f64],
    bd: &mut [f64],
) -> Result<f64, EvalError>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), EvalError>,
{
    z.fill(0.0);
    r.copy_from_slice(g);
    for i in 0..n {
        d[i] = -r[i];
    }
    let r0_norm = nrm2(r);
    if r0_norm <= 1e-30 {
        return Ok(0.0);
    }
    let tol = (0.5_f64.min(libm::sqrt(r0_norm))) * r0_norm;
    let mut rr = dot(r, r);

    let best_boundary_tau = |z_vec: &[f64],
                             d_vec: &[f64],
                             bz_vec: &[f64],
                             bd_vec: &[f64]|
     -> f64 {
        let zz = dot(z_vec, z_vec);
        let zd = dot(z_vec, d_vec);
        let dd = dot(d_vec, d_vec);
        if dd <= 1e-30 {
            return 0.0;
        }
        let disc = (zd * zd - dd * (zz - delta * delta)).max(0.0);
        let sdisc = libm::sqrt(disc);
        let tau_pos = (-zd + sdisc) / dd;
        let tau_neg = (-zd - sdisc) / dd;
        let gd = dot(g, d_vec);
        let zb_d = dot(z_vec, bd_vec) + dot(bz_vec, d_vec);
        let dbd_v = dot(d_vec, bd_vec);
        let m_pos = gd * tau_pos + 0.5 * (tau_pos * zb_d + tau_pos * tau_pos * dbd_v);
        let m_neg = gd * tau_neg + 0.5 * (tau_neg * zb_d + tau_neg * tau_neg * dbd_v);
        if m_neg < m_pos {
            tau_neg
        } else {
            tau_pos
        }
    };

    for _ in 0..(n.max(1) * 2) {
        b_apply(d, bd)?;
        let dbd = dot(d, bd);
        if dbd <= 1e-16 * dot(d, d) {
            let mut bz = vec![0.0; n];
            b_apply(z, &mut bz)?;
            let tau = best_boundary_tau(z, d, &bz, bd);
            axpy(tau, d, z);
            break;
        }
        let alpha = rr / dbd;
        let zz = dot(z, z);
        let zd = dot(z, d);
        let dd = dot(d, d);
        if zz + 2.0 * alpha * zd + alpha * alpha * dd >= delta * delta {
            let disc = (zd * zd - dd * (zz - delta * delta)).max(0.0);
            let tau = if dd > 1e-30 {
                (-zd + libm::sqrt(disc)) / dd
            } else {
                0.0
            };
            axpy(tau, d, z);
            break;
        }
        axpy(alpha, d, z);
        axpy(alpha, bd, r);
        let rr_new = dot(r, r);
        if libm::sqrt(rr_new) <= tol {
            break;
        }
        let beta = rr_new / rr;
        for i in 0..n {
            d[i] = -r[i] + beta * d[i];
        }
        rr = rr_new;
    }

    b_apply(z, bd)?;
    Ok(-(dot(g, z) + 0.5 * dot(z, bd)))
}

/// Solve `A x = b` for small `k x k` symmetric indefinite matrix using partial pivoting.
fn solve_small_linear(k: usize, a_in: &[f64], b_in: &[f64], x_out: &mut [f64]) -> bool {
    if k == 0 {
        return true;
    }
    let mut a = vec![0.0; k * k];
    a.copy_from_slice(&a_in[..k * k]);
    let mut rhs = vec![0.0; k];
    rhs.copy_from_slice(&b_in[..k]);

    let mut max_abs = 0.0_f64;
    for &v in &a {
        let av = libm::fabs(v);
        if !av.is_finite() {
            return false;
        }
        if av > max_abs {
            max_abs = av;
        }
    }
    let piv_tol = 1e-12 * libm::fmax(max_abs, 1e-300);

    for col in 0..k {
        let mut piv_row = col;
        let mut piv_val = libm::fabs(a[col * k + col]);
        for row in (col + 1)..k {
            let av = libm::fabs(a[row * k + col]);
            if av > piv_val {
                piv_val = av;
                piv_row = row;
            }
        }
        if piv_val <= piv_tol {
            return false;
        }
        if piv_row != col {
            for j in col..k {
                a.swap(col * k + j, piv_row * k + j);
            }
            rhs.swap(col, piv_row);
        }
        let diag = a[col * k + col];
        for row in (col + 1)..k {
            let factor = a[row * k + col] / diag;
            a[row * k + col] = 0.0;
            for j in (col + 1)..k {
                a[row * k + j] -= factor * a[col * k + j];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    for row in (0..k).rev() {
        let mut sum = rhs[row];
        for j in (row + 1)..k {
            sum -= a[row * k + j] * x_out[j];
        }
        x_out[row] = sum / a[row * k + row];
    }
    true
}

struct CompactLsr1 {
    n: usize,
    m: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    order: Vec<usize>,
    gamma: f64,
    m_mat: Vec<f64>,
    m_valid: bool,
    tmp_r: Vec<f64>,
    sol_r: Vec<f64>,
}

impl CompactLsr1 {
    fn new(n: usize, m: usize) -> Self {
        let m_cap = m.max(1);
        Self {
            n,
            m: m_cap,
            s_hist: (0..m_cap).map(|_| vec![0.0; n]).collect(),
            y_hist: (0..m_cap).map(|_| vec![0.0; n]).collect(),
            order: Vec::with_capacity(m_cap),
            gamma: 1.0,
            m_mat: vec![0.0; m_cap * m_cap],
            m_valid: false,
            tmp_r: vec![0.0; m_cap],
            sol_r: vec![0.0; m_cap],
        }
    }

    fn rebuild_m_mat(&mut self) {
        let k = self.order.len();
        if k == 0 {
            self.m_valid = false;
            return;
        }
        for i in 0..k {
            let ii = self.order[i];
            for j in 0..=i {
                let jj = self.order[j];
                // L_{ij} = s_i^T y_j for i >= j; M = D + L + L^T - gamma * S^T S
                let sy = dot(&self.s_hist[ii], &self.y_hist[jj]);
                let ss = dot(&self.s_hist[ii], &self.s_hist[jj]);
                let val = sy - self.gamma * ss;
                self.m_mat[i * k + j] = val;
                self.m_mat[j * k + i] = val;
            }
        }
        // Probe conditioning via a dummy solve; fall back to gamma * I if singular
        self.tmp_r[..k].fill(1.0);
        self.m_valid = solve_small_linear(k, &self.m_mat, &self.tmp_r, &mut self.sol_r);
    }

    fn apply(&mut self, v: &[f64], out: &mut [f64]) {
        for i in 0..self.n {
            out[i] = self.gamma * v[i];
        }
        let k = self.order.len();
        if k == 0 || !self.m_valid {
            return;
        }
        for (row, &idx) in self.order.iter().enumerate() {
            let yv = dot(&self.y_hist[idx], v);
            let sv = dot(&self.s_hist[idx], v);
            self.tmp_r[row] = yv - self.gamma * sv;
        }
        if !solve_small_linear(k, &self.m_mat, &self.tmp_r, &mut self.sol_r) {
            return;
        }
        for (row, &idx) in self.order.iter().enumerate() {
            let c = self.sol_r[row];
            let s_vec = &self.s_hist[idx];
            let y_vec = &self.y_hist[idx];
            for i in 0..self.n {
                out[i] += c * (y_vec[i] - self.gamma * s_vec[i]);
            }
        }
    }

    fn push_pair(&mut self, s: &[f64], y: &[f64], bs_cur: &[f64]) {
        let mut v_norm2 = 0.0_f64;
        let mut sv = 0.0_f64;
        for i in 0..self.n {
            let vi = y[i] - bs_cur[i];
            v_norm2 += vi * vi;
            sv += s[i] * vi;
        }
        let s_norm = nrm2(s);
        let v_norm = libm::sqrt(v_norm2);
        if libm::fabs(sv) < 1e-8 * s_norm * v_norm || libm::fabs(sv) <= 1e-30 {
            return;
        }
        let slot = if self.order.len() < self.m {
            let idx = self.order.len();
            self.order.push(idx);
            idx
        } else {
            let oldest = self.order.remove(0);
            self.order.push(oldest);
            oldest
        };
        self.s_hist[slot].copy_from_slice(s);
        self.y_hist[slot].copy_from_slice(y);

        let sy = dot(s, y);
        let yy = dot(y, y);
        if sy > 0.0 && yy > 1e-30 {
            self.gamma = (yy / sy).clamp(1e-8, 1e8);
        }
        self.rebuild_m_mat();
        if !self.m_valid && self.order.len() > 1 {
            // Drop oldest pair once to recover conditioning
            self.order.remove(0);
            self.rebuild_m_mat();
        }
    }
}

pub fn solve_trust_sr1<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    memory: usize,
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts) {
        return make_error_report(x0, st);
    }
    let use_dense = memory == 0;
    if use_dense {
        if let Some(st) = validate_dense_dim(n, opts) {
            return make_error_report(x0, st);
        }
    }

    let mut b_mat = if use_dense {
        let mut bm = vec![0.0; n * n];
        for i in 0..n {
            bm[i + i * n] = 1.0;
        }
        bm
    } else {
        Vec::new()
    };
    let mut lsr1 = if use_dense {
        None
    } else {
        Some(CompactLsr1::new(n, memory))
    };

    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut fx = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => return make_error_report(x0, SolveStatus::CallbackAborted),
        _ => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
    };

    let mut evals = 1usize;
    let mut iters = 0usize;
    let mut nmg = inf_norm(&g);
    let mut delta = opts.step_max;
    let mut last_step = 0.0_f64;

    let mut s = vec![0.0; n];
    let mut r_cg = vec![0.0; n];
    let mut d_cg = vec![0.0; n];
    let mut bd_cg = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut v = vec![0.0; n];

    let status = if nmg <= opts.grad_tol {
        SolveStatus::ConvergedGradient
    } else {
        loop {
            if iters >= opts.max_iter {
                break SolveStatus::MaxIterations;
            }
            if evals >= opts.max_evals {
                break SolveStatus::MaxEvaluations;
            }
            iters += 1;

            let pred = if use_dense {
                let b_ref = &b_mat;
                steihaug_cg_op(
                    n,
                    &g,
                    delta,
                    |d_vec, out| {
                        symv_dense(n, b_ref, d_vec, out);
                        Ok(())
                    },
                    &mut s,
                    &mut r_cg,
                    &mut d_cg,
                    &mut bd_cg,
                )
            } else {
                let op = lsr1.as_mut().expect("lsr1 initialized");
                steihaug_cg_op(
                    n,
                    &g,
                    delta,
                    |d_vec, out| {
                        op.apply(d_vec, out);
                        Ok(())
                    },
                    &mut s,
                    &mut r_cg,
                    &mut d_cg,
                    &mut bd_cg,
                )
            }
            .unwrap_or(0.0);

            let s_norm = nrm2(&s);
            if s_norm <= 1e-15 {
                break SolveStatus::ConvergedStep;
            }

            for i in 0..n {
                x_trial[i] = x[i] + s[i];
            }
            evals += 1;
            let f_trial = match obj.eval_fg(&x_trial, &mut g_trial) {
                Ok(v) if v.is_finite() && g_trial.iter().all(|gv| gv.is_finite()) => v,
                Err(EvalError::Aborted) => break SolveStatus::CallbackAborted,
                _ => {
                    delta *= 0.25;
                    if delta < 1e-14 {
                        break SolveStatus::LineSearchStalled;
                    }
                    continue;
                }
            };

            let ared = fx - f_trial;
            let rho = if pred > 1e-30 { ared / pred } else { 0.0 };

            for i in 0..n {
                y[i] = g_trial[i] - g[i];
            }

            if use_dense {
                symv_dense(n, &b_mat, &s, &mut bd_cg);
                for i in 0..n {
                    v[i] = y[i] - bd_cg[i];
                }
                let sv = dot(&s, &v);
                let v_norm = nrm2(&v);
                if libm::fabs(sv) >= 1e-8 * s_norm * v_norm && libm::fabs(sv) > 1e-30 {
                    let inv_sv = 1.0 / sv;
                    for j in 0..n {
                        let vj = v[j];
                        for i in j..n {
                            let val = b_mat[i + j * n] + v[i] * vj * inv_sv;
                            b_mat[i + j * n] = val;
                            b_mat[j + i * n] = val;
                        }
                    }
                }
            } else {
                let op = lsr1.as_mut().expect("lsr1 initialized");
                op.apply(&s, &mut bd_cg);
                op.push_pair(&s, &y, &bd_cg);
            }

            if rho > 1e-3 {
                x.copy_from_slice(&x_trial);
                g.copy_from_slice(&g_trial);
                fx = f_trial;
                last_step = s_norm;
                if rho > 0.75 && s_norm >= 0.8 * delta {
                    delta = (2.0 * delta).min(opts.step_max);
                }
                nmg = inf_norm(&g);
                let nmx = nrm2(&x);
                if nmg <= opts.grad_tol {
                    break SolveStatus::ConvergedGradient;
                }
                if last_step <= opts.step_tol * (opts.step_tol + nmx) {
                    break SolveStatus::ConvergedStep;
                }
            } else {
                delta = 0.5 * s_norm.min(delta);
                if delta <= 1e-14 * (1.0 + nrm2(&x)) {
                    break SolveStatus::LineSearchStalled;
                }
            }
        }
    };

    let gl2 = nrm2(&g);
    let (f_evals, g_evals) = resolve_eval_counts(obj, evals);
    SolveReport {
        x,
        f: fx,
        grad: g,
        grad_inf_norm: nmg,
        grad_l2_norm: gl2,
        last_step_norm: last_step,
        iterations: iters,
        f_evals,
        g_evals,
        hvp_evals: 0,
        n_active_bounds: 0,
        status,
        cond_est: 1.0,
        inv_hessian_lt: None,
    }
}
