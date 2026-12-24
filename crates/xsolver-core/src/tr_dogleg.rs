//! Ellipsoidal Powell Dogleg Trust-Region solver over dense SPD `B_k` (`Method::TrustDogleg`).

use crate::linalg::{
    cholesky_in_place, cholesky_solve_in_place, damped_bfgs_hess_update, dot, inf_norm, nrm2,
    symv_dense,
};
use crate::traits::SmoothObjective;
use crate::types::{EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common, validate_dense_dim};
use alloc::vec;

#[allow(clippy::too_many_arguments)]
fn solve_dogleg_step(
    n: usize,
    b_mat: &[f64],
    g: &[f64],
    delta: f64,
    chol_buf: &mut [f64],
    p_u: &mut [f64],
    p_b: &mut [f64],
    p_out: &mut [f64],
    bg_buf: &mut [f64],
) -> (f64, bool) {
    symv_dense(n, b_mat, g, bg_buf);
    let gg = dot(g, g);
    let gbg = dot(g, bg_buf);
    let g_norm = libm::sqrt(gg);
    if g_norm <= 1e-30 {
        p_out.fill(0.0);
        return (0.0, true);
    }

    // Cauchy point
    let alpha_u = if gbg > 0.0 { gg / gbg } else { delta / g_norm };
    for i in 0..n {
        p_u[i] = -alpha_u * g[i];
    }
    let pu_norm = nrm2(p_u);

    // Full Newton step B^{-1}(-g)
    chol_buf.copy_from_slice(b_mat);
    let newton_ok = cholesky_in_place(chol_buf, n);
    if newton_ok {
        for i in 0..n {
            p_b[i] = -g[i];
        }
        cholesky_solve_in_place(chol_buf, n, p_b);
    }

    if !newton_ok {
        let scale = if pu_norm > delta { delta / g_norm } else { alpha_u };
        for i in 0..n {
            p_out[i] = -scale * g[i];
        }
    } else if pu_norm >= delta {
        let scale = delta / g_norm;
        for i in 0..n {
            p_out[i] = -scale * g[i];
        }
    } else if nrm2(p_b) <= delta {
        p_out.copy_from_slice(p_b);
    } else {
        // Interpolate p_u + tau * (p_b - p_u) onto ||p|| = delta
        let mut a = 0.0_f64;
        let mut b = 0.0_f64;
        let mut c = 0.0_f64;
        for i in 0..n {
            let d = p_b[i] - p_u[i];
            a += d * d;
            b += 2.0 * p_u[i] * d;
            c += p_u[i] * p_u[i];
        }
        c -= delta * delta;
        let disc = (b * b - 4.0 * a * c).max(0.0);
        let tau = if a > 1e-30 {
            ((-b + libm::sqrt(disc)) / (2.0 * a)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for i in 0..n {
            p_out[i] = p_u[i] + tau * (p_b[i] - p_u[i]);
        }
    }

    // Predicted reduction: -(g^T p + 0.5 p^T B p)
    symv_dense(n, b_mat, p_out, bg_buf);
    (-(dot(g, p_out) + 0.5 * dot(p_out, bg_buf)), newton_ok)
}

pub fn solve_trust_dogleg<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| validate_dense_dim(n, opts)) {
        return make_error_report(x0, st);
    }

    let mut b_mat = vec![0.0; n * n];
    for i in 0..n {
        b_mat[i + i * n] = 1.0;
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
    let mut delta = opts.step_max;
    let mut last_step = 0.0_f64;
    let mut scaled_once = false;

    let mut chol_buf = vec![0.0; n * n];
    let mut p_u = vec![0.0; n];
    let mut p_b = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut bg = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut bs_buf = vec![0.0; n];
    let mut r_buf = vec![0.0; n];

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

            let (pred, newton_ok) = solve_dogleg_step(
                n,
                &b_mat,
                &g,
                delta,
                &mut chol_buf,
                &mut p_u,
                &mut p_b,
                &mut p,
                &mut bg,
            );
            if !newton_ok {
                b_mat.fill(0.0);
                for i in 0..n {
                    b_mat[i + i * n] = 1.0;
                }
                scaled_once = false;
            }
            let p_norm = nrm2(&p);
            if p_norm <= 1e-15 {
                break SolveStatus::ConvergedStep;
            }

            for i in 0..n {
                x_trial[i] = x[i] + p[i];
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
            let rho = if pred > 0.0 { ared / pred } else { 0.0 };

            if rho < 0.25 {
                delta *= 0.25;
            } else if rho > 0.75 && p_norm >= 0.99 * delta {
                delta = (2.0 * delta).min(opts.step_max);
            }

            if rho > 1e-4 {
                for i in 0..n {
                    y[i] = g_trial[i] - g[i];
                    x[i] = x_trial[i];
                    g[i] = g_trial[i];
                }
                fx = f_trial;
                last_step = p_norm;

                if !scaled_once {
                    let sy = dot(&p, &y);
                    let yy = dot(&y, &y);
                    if sy > 0.0 && yy > 1e-30 {
                        let b_init = (yy / sy).clamp(1e-8, 1e8);
                        b_mat.fill(0.0);
                        for i in 0..n {
                            b_mat[i + i * n] = b_init;
                        }
                        scaled_once = true;
                    }
                }
                let _ = damped_bfgs_hess_update(n, &mut b_mat, &p, &y, &mut bs_buf, &mut r_buf);

                nmg = inf_norm(&g);
                let nmx = nrm2(&x);
                if nmg <= opts.grad_tol {
                    break SolveStatus::ConvergedGradient;
                }
                if last_step <= opts.step_tol * (opts.step_tol + nmx) {
                    break SolveStatus::ConvergedStep;
                }
            } else if delta <= 1e-14 * (1.0 + nrm2(&x)) {
                break SolveStatus::LineSearchStalled;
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
