//! O(m n) ring-buffer Two-Loop L-BFGS with Barzilai-Borwein initial scaling,
//! cautious curvature skip, and Hager-Zhang Approximate-Wolfe line search.

use crate::linalg::{axpy, dot, inf_norm, nrm2, scal};
use crate::linesearch::hager_zhang_linesearch;
use crate::traits::SmoothObjective;
use crate::types::{EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common};
use alloc::vec;
use alloc::vec::Vec;

pub fn solve_lbfgs<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    memory: usize,
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts) {
        return make_error_report(x0, st);
    }
    let m = memory.max(1);

    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut fx = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => return make_error_report(x0, SolveStatus::CallbackAborted),
        _ => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
    };

    let mut s_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut y_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut rho_hist = vec![0.0; m];
    let mut alpha_buf = vec![0.0; m];
    let mut head = 0usize;
    let mut count = 0usize;
    let mut gamma = 1.0_f64;

    let mut evals = 1usize;
    let mut iters = 0usize;
    let mut nmg = inf_norm(&g);
    let mut last_step = 0.0_f64;

    let mut q = vec![0.0; n];
    let mut dir = vec![0.0; n];
    let mut s_cur = vec![0.0; n];
    let mut y_cur = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];
    let mut g_best = vec![0.0; n];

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

            // Two-loop L-BFGS recursion
            q.copy_from_slice(&g);
            for (k, a_slot) in alpha_buf.iter_mut().enumerate().take(count) {
                let idx = (head + m - 1 - k) % m;
                let a = rho_hist[idx] * dot(&s_hist[idx], &q);
                *a_slot = a;
                axpy(-a, &y_hist[idx], &mut q);
            }
            dir.copy_from_slice(&q);
            scal(gamma, &mut dir);
            for k in (0..count).rev() {
                let idx = (head + m - 1 - k) % m;
                let b = rho_hist[idx] * dot(&y_hist[idx], &dir);
                axpy(alpha_buf[k] - b, &s_hist[idx], &mut dir);
            }
            scal(-1.0, &mut dir);

            let gd = dot(&g, &dir);
            let gn = nrm2(&g);
            if !gd.is_finite() || gd >= -1e-12 * gn * nrm2(&dir) {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = -g[i];
                }
            }

            let d_norm = nrm2(&dir);
            let alpha_init = if count == 0 && d_norm > opts.step_max {
                opts.step_max / d_norm
            } else {
                1.0
            };

            let remain = opts.max_evals.saturating_sub(evals).min(24);
            let mut ls = hager_zhang_linesearch(
                obj,
                &x,
                fx,
                &g,
                &dir,
                alpha_init,
                opts.wolfe_c1,
                opts.wolfe_c2,
                opts.approx_wolfe_eps,
                remain,
                &mut x_trial,
                &mut g_trial,
                &mut g_best,
            );
            evals += ls.evals;
            if ls.aborted {
                break SolveStatus::CallbackAborted;
            }
            if (!ls.accepted || ls.alpha <= 0.0) && count > 0 && evals < opts.max_evals {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = -g[i];
                }
                let d_sd = nrm2(&dir);
                let a_sd = if d_sd > opts.step_max {
                    opts.step_max / d_sd
                } else {
                    1.0 / d_sd.max(1.0)
                };
                let rem2 = opts.max_evals.saturating_sub(evals).min(16);
                ls = hager_zhang_linesearch(
                    obj,
                    &x,
                    fx,
                    &g,
                    &dir,
                    a_sd,
                    opts.wolfe_c1,
                    opts.wolfe_c2,
                    opts.approx_wolfe_eps,
                    rem2,
                    &mut x_trial,
                    &mut g_trial,
                    &mut g_best,
                );
                evals += ls.evals;
                if ls.aborted {
                    break SolveStatus::CallbackAborted;
                }
            }
            if !ls.accepted || ls.alpha <= 0.0 {
                break SolveStatus::LineSearchStalled;
            }

            for i in 0..n {
                s_cur[i] = ls.alpha * dir[i];
                y_cur[i] = g_best[i] - g[i];
                x[i] += s_cur[i];
                g[i] = g_best[i];
            }
            fx = ls.f_new;
            last_step = nrm2(&s_cur);

            let sy = dot(&s_cur, &y_cur);
            let yy = dot(&y_cur, &y_cur);
            let ss = dot(&s_cur, &s_cur);
            if sy > 1e-8 * libm::sqrt(ss * yy) && yy > 1e-30 {
                s_hist[head].copy_from_slice(&s_cur);
                y_hist[head].copy_from_slice(&y_cur);
                rho_hist[head] = 1.0 / sy;
                gamma = (sy / yy).clamp(1e-8, 1e8);
                head = (head + 1) % m;
                if count < m {
                    count += 1;
                }
            }

            nmg = inf_norm(&g);
            let nmx = nrm2(&x);
            if nmg <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
            }
            if last_step <= opts.step_tol * (opts.step_tol + nmx) {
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
