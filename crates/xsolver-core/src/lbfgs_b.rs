//! Bertsekas Two-Metric Projected L-BFGS (`TMPN-LBFGS`, `Method::LbfgsB`)
//! with free-subspace masking and projected-arc Armijo backtracking.

use crate::bounds::{
    box_kkt_inf_norm_and_active, classify_active_set, project_box, projected_armijo_linesearch,
    validate_bounds,
};
use crate::lbfgs::solve_lbfgs;
use crate::linalg::{dot, nrm2};
use crate::traits::SmoothObjective;
use crate::types::{BoxBounds, EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common};
use alloc::vec;
use alloc::vec::Vec;

#[inline]
fn dot_free(a: &[f64], b: &[f64], active: &[bool]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        if !active[i] {
            s += a[i] * b[i];
        }
    }
    s
}

#[inline]
fn nrm2_free(a: &[f64], active: &[bool]) -> f64 {
    libm::sqrt(dot_free(a, a, active))
}

#[allow(clippy::too_many_arguments)]
fn compute_masked_lbfgs_dir(
    n: usize,
    m: usize,
    head: usize,
    count: usize,
    gamma: f64,
    g: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    active: &[bool],
    fixed: &[bool],
    q: &mut [f64],
    alpha_buf: &mut [f64],
    rho_buf: &mut [f64],
    use_pair: &mut [bool],
    dir: &mut [f64],
) -> bool {
    for i in 0..n {
        q[i] = if active[i] { 0.0 } else { g[i] };
    }

    for k in 0..count {
        let idx = (head + m - 1 - k) % m;
        let sy_f = dot_free(&s_hist[idx], &y_hist[idx], active);
        let ss_f = dot_free(&s_hist[idx], &s_hist[idx], active);
        let yy_f = dot_free(&y_hist[idx], &y_hist[idx], active);
        if sy_f > 1e-8 * libm::sqrt(ss_f * yy_f) && yy_f > 1e-30 {
            let rho_f = 1.0 / sy_f;
            rho_buf[k] = rho_f;
            use_pair[k] = true;
            let a = rho_f * dot_free(&s_hist[idx], q, active);
            alpha_buf[k] = a;
            for i in 0..n {
                if !active[i] {
                    q[i] -= a * y_hist[idx][i];
                }
            }
        } else {
            use_pair[k] = false;
            alpha_buf[k] = 0.0;
        }
    }

    for i in 0..n {
        dir[i] = if active[i] { 0.0 } else { gamma * q[i] };
    }

    for k in (0..count).rev() {
        if !use_pair[k] {
            continue;
        }
        let idx = (head + m - 1 - k) % m;
        let b = rho_buf[k] * dot_free(&y_hist[idx], dir, active);
        let diff = alpha_buf[k] - b;
        for i in 0..n {
            if !active[i] {
                dir[i] += diff * s_hist[idx][i];
            }
        }
    }

    for i in 0..n {
        if fixed[i] {
            dir[i] = 0.0;
        } else if active[i] {
            dir[i] = -gamma * g[i];
        } else {
            dir[i] = -dir[i];
        }
    }

    let gd_f = dot_free(g, dir, active);
    let gn_f = nrm2_free(g, active);
    let dn_f = nrm2_free(dir, active);
    !(gn_f > 0.0 && (!gd_f.is_finite() || gd_f >= -1e-12 * gn_f * dn_f))
}

pub fn solve_lbfgs_b<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    memory: usize,
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| validate_bounds(n, bounds)) {
        return make_error_report(x0, st);
    }
    let Some(b) = bounds else {
        return solve_lbfgs(obj, x0, memory, opts);
    };
    if !b.has_any_finite() {
        return solve_lbfgs(obj, x0, memory, opts);
    }

    let m = memory.max(1);
    let mut x = x0.to_vec();
    project_box(&mut x, b);

    let mut g = vec![0.0; n];
    let mut fx = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => return make_error_report(x0, SolveStatus::CallbackAborted),
        _ => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
    };

    let mut evals = 1usize;
    let mut iters = 0usize;
    let (mut kkt_norm, mut n_active) = box_kkt_inf_norm_and_active(&x, &g, b, opts.grad_tol);
    let mut last_step = 0.0_f64;

    let mut s_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut y_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut head = 0usize;
    let mut count = 0usize;
    let mut gamma = 1.0_f64;

    let mut active = vec![false; n];
    let mut prev_active = vec![false; n];
    let mut fixed = vec![false; n];
    let mut q = vec![0.0; n];
    let mut alpha_buf = vec![0.0; m];
    let mut rho_buf = vec![0.0; m];
    let mut use_pair = vec![false; m];
    let mut dir = vec![0.0; n];
    let mut s_cur = vec![0.0; n];
    let mut y_cur = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];

    let status = if kkt_norm <= opts.grad_tol {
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

            prev_active.copy_from_slice(&active);
            classify_active_set(&x, &g, b, kkt_norm, &mut active, &mut fixed);
            let active_changed = iters > 1 && prev_active != active;
            if fixed.iter().all(|&f| f) {
                break SolveStatus::ConvergedGradient;
            }

            let ok = compute_masked_lbfgs_dir(
                n,
                m,
                head,
                count,
                gamma,
                &g,
                &s_hist,
                &y_hist,
                &active,
                &fixed,
                &mut q,
                &mut alpha_buf,
                &mut rho_buf,
                &mut use_pair,
                &mut dir,
            );
            if !ok {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = if fixed[i] { 0.0 } else { -g[i] };
                }
            }

            // Compute projected unit displacement norm so clamped outward active gradients
            // do not shrink alpha_init on free coordinates.
            let mut proj_s2 = 0.0_f64;
            for i in 0..n {
                let si = (x[i] + dir[i]).clamp(b.lower[i], b.upper[i]) - x[i];
                proj_s2 += si * si;
            }
            let d_proj_norm = libm::sqrt(proj_s2);
            let alpha_init = if d_proj_norm > opts.step_max {
                opts.step_max / d_proj_norm
            } else {
                1.0
            };

            let remain = opts.max_evals.saturating_sub(evals).min(30);
            let mut ls = projected_armijo_linesearch(
                obj,
                &x,
                fx,
                &g,
                &dir,
                b,
                alpha_init,
                opts.wolfe_c1,
                remain,
                &mut x_trial,
                &mut g_trial,
            );
            evals += ls.evals;
            if ls.aborted {
                break SolveStatus::CallbackAborted;
            }
            if !ls.accepted && count > 0 && evals < opts.max_evals {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = if fixed[i] { 0.0 } else { -g[i] };
                }
                let gn = nrm2(&dir);
                let a_sd = if gn > opts.step_max {
                    opts.step_max / gn
                } else {
                    1.0 / gn.max(1.0)
                };
                let rem2 = opts.max_evals.saturating_sub(evals).min(20);
                ls = projected_armijo_linesearch(
                    obj,
                    &x,
                    fx,
                    &g,
                    &dir,
                    b,
                    a_sd,
                    opts.wolfe_c1,
                    rem2,
                    &mut x_trial,
                    &mut g_trial,
                );
                evals += ls.evals;
                if ls.aborted {
                    break SolveStatus::CallbackAborted;
                }
            }
            if !ls.accepted {
                break SolveStatus::LineSearchStalled;
            }

            for i in 0..n {
                s_cur[i] = x_trial[i] - x[i];
                y_cur[i] = g_trial[i] - g[i];
                x[i] = x_trial[i];
                g[i] = g_trial[i];
            }
            fx = ls.f_new;
            last_step = ls.step_norm;

            let sy_f = dot_free(&s_cur, &y_cur, &active);
            let ss_f = dot_free(&s_cur, &s_cur, &active);
            let yy_f = dot_free(&y_cur, &y_cur, &active);
            let sy = dot(&s_cur, &y_cur);
            let yy = dot(&y_cur, &y_cur);
            let ss = dot(&s_cur, &s_cur);
            if sy > 1e-8 * libm::sqrt(ss * yy) && yy > 1e-30 {
                s_hist[head].copy_from_slice(&s_cur);
                y_hist[head].copy_from_slice(&y_cur);
                gamma = if sy_f > 1e-8 * libm::sqrt(ss_f * yy_f) && yy_f > 1e-30 {
                    (sy_f / yy_f).clamp(1e-8, 1e8)
                } else {
                    (sy / yy).clamp(1e-8, 1e8)
                };
                head = (head + 1) % m;
                if count < m {
                    count += 1;
                }
            }

            let (kn, act) = box_kkt_inf_norm_and_active(&x, &g, b, opts.grad_tol);
            kkt_norm = kn;
            n_active = act;
            if kkt_norm.is_nan() {
                break SolveStatus::InvalidInput(-7);
            }
            if kkt_norm <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
            }
            let nmx = nrm2(&x);
            if !active_changed && last_step <= opts.step_tol * (opts.step_tol + nmx) {
                break SolveStatus::ConvergedStep;
            }
        }
    };

    let gl2 = nrm2(&g);
    let (f_evals, g_evals) = resolve_eval_counts(obj, evals);
    SolveReport {
        x,
        f: fx,
        grad: g,
        grad_inf_norm: kkt_norm,
        grad_l2_norm: gl2,
        last_step_norm: last_step,
        iterations: iters,
        f_evals,
        g_evals,
        hvp_evals: 0,
        n_active_bounds: n_active,
        status,
        cond_est: 1.0,
        inv_hessian_lt: None,
    }
}
