//! Dense BFGS with identity/warm-start inverse Hessian, dual Powell damped
//! updates, and Hager-Zhang (2006) Approximate-Wolfe line search (`Method::BfgsHz`).

use crate::linalg::{
    damped_bfgs_inv_update, dot, inf_norm, nrm2, pack_lower_from_dense, scal, spchol_valid,
    symv_dense, unpack_lower_to_dense,
};
use crate::linesearch::hager_zhang_linesearch;
use crate::traits::SmoothObjective;
use crate::types::{EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common, validate_dense_dim};
use alloc::vec;

pub fn solve_bfgs_hz<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| validate_dense_dim(n, opts)) {
        return make_error_report(x0, st);
    }

    let mut h_mat = vec![0.0; n * n];
    if let Some(ref init_lt) = opts.init_inv_hessian_lt {
        let nn = n * (n + 1) / 2;
        if init_lt.len() != nn {
            return make_error_report(x0, SolveStatus::InvalidInput(-7));
        }
        let mut tmp = init_lt.clone();
        if !spchol_valid(n, &mut tmp) {
            return make_error_report(x0, SolveStatus::InvalidInput(-7));
        }
        unpack_lower_to_dense(n, init_lt, &mut h_mat);
    } else {
        for i in 0..n {
            h_mat[i + i * n] = 1.0;
        }
    }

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
    let mut last_step = 0.0_f64;

    let mut dir = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];
    let mut s_tilde = vec![0.0; n];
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

            symv_dense(n, &h_mat, &g, &mut dir);
            scal(-1.0, &mut dir);

            let g_norm = nrm2(&g);
            let d_norm = nrm2(&dir);
            let gd = dot(&g, &dir);
            let mut reset_dir = false;
            if !gd.is_finite() || gd >= -1e-12 * g_norm * d_norm {
                // Reset H to identity if search direction loses descent
                h_mat.fill(0.0);
                for i in 0..n {
                    h_mat[i + i * n] = 1.0;
                    dir[i] = -g[i];
                }
                reset_dir = true;
            }

            let d_cur = nrm2(&dir);
            let alpha_init = if (iters == 1 || reset_dir) && d_cur > opts.step_max {
                opts.step_max / d_cur
            } else {
                1.0
            };

            let remain = opts.max_evals.saturating_sub(evals).min(24);
            let ls = hager_zhang_linesearch(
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
            if !ls.accepted || ls.alpha <= 0.0 {
                // Fallback: try steepest descent if quasi-Newton direction stalled
                for i in 0..n {
                    dir[i] = -g[i];
                }
                let rem2 = opts.max_evals.saturating_sub(evals).min(16);
                let sd_alpha = if g_norm > opts.step_max {
                    opts.step_max / g_norm
                } else {
                    1.0 / g_norm.max(1.0)
                };
                let ls2 = hager_zhang_linesearch(
                    obj,
                    &x,
                    fx,
                    &g,
                    &dir,
                    sd_alpha,
                    opts.wolfe_c1,
                    opts.wolfe_c2,
                    opts.approx_wolfe_eps,
                    rem2,
                    &mut x_trial,
                    &mut g_trial,
                    &mut g_best,
                );
                evals += ls2.evals;
                if ls2.aborted {
                    break SolveStatus::CallbackAborted;
                }
                if !ls2.accepted || ls2.alpha <= 0.0 {
                    break SolveStatus::LineSearchStalled;
                }
                h_mat.fill(0.0);
                for i in 0..n {
                    h_mat[i + i * n] = 1.0;
                }
                for i in 0..n {
                    s[i] = ls2.alpha * dir[i];
                    y[i] = g_best[i] - g[i];
                    x[i] += s[i];
                    g[i] = g_best[i];
                }
                fx = ls2.f_new;
                last_step = nrm2(&s);
            } else {
                for i in 0..n {
                    s[i] = ls.alpha * dir[i];
                    y[i] = g_best[i] - g[i];
                    x[i] += s[i];
                    g[i] = g_best[i];
                }
                fx = ls.f_new;
                last_step = nrm2(&s);
            }

            let _ = damped_bfgs_inv_update(n, &mut h_mat, &s, &y, &mut hy, &mut s_tilde);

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

    let mut d_min = f64::INFINITY;
    let mut d_max = 0.0_f64;
    for i in 0..n {
        let di = h_mat[i + i * n];
        if di < d_min {
            d_min = di;
        }
        if di > d_max {
            d_max = di;
        }
    }
    let cond_est = if d_min > 0.0 { d_max / d_min } else { 1.0 };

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
        cond_est,
        inv_hessian_lt: Some(pack_lower_from_dense(n, &h_mat)),
    }
}
