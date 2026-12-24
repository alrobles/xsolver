//! Clean-room `UCMINF` reference solver (Nielsen, 2000) using packed lower-triangular BFGS.

use crate::linalg::{axpy, dot, dspmv_lower, dspr2_lower, inf_norm, nrm2, scal, spchol_valid};
use crate::linesearch::nielsen_sline;
use crate::traits::SmoothObjective;
use crate::types::{EvalError, SolveReport, SolveStatus, SolverOptions};
use alloc::vec;

pub fn validate_common(n: usize, x0: &[f64], opts: &SolverOptions) -> Option<SolveStatus> {
    if n == 0 || x0.len() != n {
        return Some(SolveStatus::InvalidInput(-2));
    }
    if !x0.iter().all(|v| v.is_finite()) {
        return Some(SolveStatus::InvalidInput(-7));
    }
    if !opts.step_max.is_finite() || opts.step_max <= 0.0 {
        return Some(SolveStatus::InvalidInput(-4));
    }
    if !opts.grad_tol.is_finite()
        || opts.grad_tol <= 0.0
        || !opts.step_tol.is_finite()
        || opts.step_tol <= 0.0
        || !opts.wolfe_c1.is_finite()
        || !opts.wolfe_c2.is_finite()
        || opts.wolfe_c1 <= 0.0
        || opts.wolfe_c1 >= 0.5
        || opts.wolfe_c2 <= opts.wolfe_c1
        || opts.wolfe_c2 >= 1.0
        || !opts.approx_wolfe_eps.is_finite()
        || opts.approx_wolfe_eps < 0.0
        || !opts.cg_tol_exp.is_finite()
        || opts.cg_tol_exp <= 0.0
        || opts.cg_tol_exp > 1.0
    {
        return Some(SolveStatus::InvalidInput(-5));
    }
    if opts.max_iter == 0 || opts.max_evals == 0 {
        return Some(SolveStatus::InvalidInput(-6));
    }
    None
}

pub fn validate_dense_dim(n: usize, opts: &SolverOptions) -> Option<SolveStatus> {
    if n > opts.max_dense_dim
        || n.checked_mul(n).is_none()
        || n.checked_mul(n.saturating_add(1)).is_none()
    {
        return Some(SolveStatus::InvalidInput(-8));
    }
    None
}

#[inline]
pub fn resolve_eval_counts<O: SmoothObjective + ?Sized>(
    obj: &O,
    fg_evals: usize,
) -> (usize, usize) {
    obj.eval_counts().unwrap_or((fg_evals, fg_evals))
}

pub fn make_error_report(x0: &[f64], status: SolveStatus) -> SolveReport {
    SolveReport {
        x: x0.to_vec(),
        f: f64::NAN,
        grad: vec![f64::NAN; x0.len()],
        grad_inf_norm: f64::NAN,
        grad_l2_norm: f64::NAN,
        last_step_norm: 0.0,
        iterations: 0,
        f_evals: 0,
        g_evals: 0,
        hvp_evals: 0,
        n_active_bounds: 0,
        status,
        cond_est: 1.0,
        inv_hessian_lt: None,
    }
}

pub fn solve_ucminf<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| validate_dense_dim(n, opts)) {
        return make_error_report(x0, st);
    }

    let nn = n * (n + 1) / 2;
    let mut d_mat = vec![0.0; nn];
    let mut usedel: bool;
    if let Some(ref init_lt) = opts.init_inv_hessian_lt {
        if init_lt.len() != nn {
            return make_error_report(x0, SolveStatus::InvalidInput(-7));
        }
        let mut tmp = init_lt.clone();
        if !spchol_valid(n, &mut tmp) {
            return make_error_report(x0, SolveStatus::InvalidInput(-7));
        }
        d_mat.copy_from_slice(init_lt);
        usedel = false;
    } else {
        let mut k = 0usize;
        for i in 0..n {
            d_mat[k] = 1.0;
            k += n - i;
        }
        usedel = true;
    }

    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut fx = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Ok(_) => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
        Err(EvalError::Aborted) => return make_error_report(x0, SolveStatus::CallbackAborted),
        Err(_) => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
    };

    let mut evals = 1usize;
    let mut iters = 0usize;
    let mut x_prev = vec![0.0; n];
    let mut g_prev = vec![0.0; n];
    let mut h = vec![0.0; n];
    let mut wx = vec![0.0; n];
    let mut wg = vec![0.0; n];
    let mut g_best = vec![0.0; n];

    let mut nmh = 0.0_f64;
    let mut nmx = nrm2(&x);
    let mut nmg = inf_norm(&g);
    let mut dx = opts.step_max;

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
            x_prev.copy_from_slice(&x);
            g_prev.copy_from_slice(&g);

            dspmv_lower(n, -1.0, &d_mat, &g, 0.0, &mut h);
            nmh = nrm2(&h);
            if nmh <= opts.step_tol * (opts.step_tol + nmx) {
                break SolveStatus::ConvergedStep;
            }

            let mut redu = false;
            if nmh > dx || usedel {
                redu = true;
                scal(dx / nmh, &mut h);
                usedel = false;
            }

            let ls_budget = opts.max_evals.saturating_sub(evals).min(5);
            let ls = nielsen_sline(
                obj,
                &x,
                fx,
                &g,
                &h,
                ls_budget,
                &mut wx,
                &mut wg,
                &mut g_best,
            );
            evals += ls.evals;
            if ls.aborted {
                break SolveStatus::CallbackAborted;
            }
            if !ls.accepted || ls.alpha == 0.0 {
                nmh = 0.0;
                break SolveStatus::LineSearchStalled;
            }

            g.copy_from_slice(&g_best);
            nmg = inf_norm(&g);
            fx = ls.f_new;
            axpy(ls.alpha, &h, &mut x);
            nmx = nrm2(&x);

            axpy(-1.0, &x, &mut x_prev);
            nmh = nrm2(&x_prev);

            if ls.alpha < 1.0 {
                dx *= 0.35;
            } else if redu && ls.slope_unit < 0.7 * ls.slope_init {
                dx *= 3.0;
            }

            scal(-1.0, &mut x_prev);
            axpy(-1.0, &g, &mut g_prev);

            let yh = -dot(&g_prev, &x_prev);
            if yh > 1e-8 * nmh * nrm2(&g_prev) {
                dspmv_lower(n, -1.0, &d_mat, &g_prev, 0.0, &mut h);
                let yv = -dot(&g_prev, &h);
                let a_bfgs = (1.0 + yv / yh) / yh;
                scal(-1.0 / yh, &mut h);
                axpy(0.5 * a_bfgs, &x_prev, &mut h);
                dspr2_lower(n, 1.0, &x_prev, &h, &mut d_mat);
            }

            let thrx = opts.step_tol * (opts.step_tol + nmx);
            if dx < thrx {
                dx = thrx;
            }
            if evals >= opts.max_evals {
                break SolveStatus::MaxEvaluations;
            }
            if nmh <= thrx {
                break SolveStatus::ConvergedStep;
            }
            if nmg <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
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
        last_step_norm: nmh,
        iterations: iters,
        f_evals,
        g_evals,
        hvp_evals: 0,
        n_active_bounds: 0,
        status,
        cond_est: 1.0,
        inv_hessian_lt: Some(d_mat),
    }
}
