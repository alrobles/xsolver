//! Matrix-free Preconditioned Steihaug-Toint Newton-CG (`Method::NewtonCg`)
//! supporting both unconstrained trust-region (`||p||_2 <= delta`) and
//! box-constrained Two-Metric Projected Newton-CG.

use crate::bounds::{
    box_kkt_inf_norm_and_active, classify_active_set, project_box, projected_armijo_linesearch,
    validate_bounds,
};
use crate::linalg::{axpy, dot, inf_norm, nrm2};
use crate::traits::{HvpObjective, Preconditioner};
use crate::types::{BoxBounds, EvalError, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, resolve_eval_counts, validate_common};
use alloc::vec;

#[inline]
fn dot_masked(a: &[f64], b: &[f64], mask_active: Option<&[bool]>) -> f64 {
    match mask_active {
        Some(m) => {
            let mut s = 0.0;
            for i in 0..a.len() {
                if !m[i] {
                    s += a[i] * b[i];
                }
            }
            s
        }
        None => dot(a, b),
    }
}

/// Preconditioned Steihaug-Toint truncated CG in Euclidean `||p||_2 <= delta` ball
/// with `$M^{-1}$`-preconditioned residual stopping `sqrt(r^T z) <= eta * sqrt(r_0^T z_0)`.
/// Returns `(predicted_reduction, hit_boundary)`.
#[allow(clippy::too_many_arguments)]
fn precond_steihaug_cg<O: HvpObjective + ?Sized, P: Preconditioner + ?Sized>(
    obj: &mut O,
    precond: &mut P,
    x: &[f64],
    g: &[f64],
    mask_active: Option<&[bool]>,
    delta: f64,
    tol_exp: f64,
    max_cg: usize,
    p: &mut [f64],
    r: &mut [f64],
    z: &mut [f64],
    d: &mut [f64],
    hd: &mut [f64],
    hp: &mut [f64],
    hvp_count: &mut usize,
) -> Result<(f64, bool), EvalError> {
    let n = x.len();
    p.fill(0.0);
    hp.fill(0.0);

    for i in 0..n {
        r[i] = if mask_active.is_some_and(|m| m[i]) { 0.0 } else { g[i] };
    }
    let r0_norm = nrm2(r);
    if r0_norm <= 1e-30 {
        return Ok((0.0, false));
    }

    let eta = (0.5_f64).min(libm::pow(r0_norm, tol_exp));

    precond.apply(r, z)?;
    if let Some(m) = mask_active {
        for i in 0..n {
            if m[i] {
                z[i] = 0.0;
            }
        }
    }
    let mut rz = dot(r, z);
    if !rz.is_finite() || rz <= 0.0 {
        z.copy_from_slice(r);
        rz = dot(r, z);
    }
    let rz0 = rz;
    for i in 0..n {
        d[i] = -z[i];
    }

    let mut hit_boundary = false;

    for cg_iter in 0..max_cg {
        obj.eval_hvp(x, d, hd)?;
        *hvp_count += 1;
        if let Some(m) = mask_active {
            for i in 0..n {
                if m[i] {
                    hd[i] = 0.0;
                }
            }
        }
        let dhd = dot(d, hd);
        let dd = dot(d, d);
        let pp = dot(p, p);
        let pd = dot(p, d);

        if !dhd.is_finite() || dhd <= 1e-16 * dd {
            if dd > 1e-30 {
                let disc = (pd * pd - dd * (pp - delta * delta)).max(0.0);
                let sdisc = libm::sqrt(disc);
                let tau_pos = (-pd + sdisc) / dd;
                let tau_neg = (-pd - sdisc) / dd;
                let g_d = dot_masked(g, d, mask_active);

                if mask_active.is_some() {
                    let g_p = dot_masked(g, p, mask_active);
                    let pos_desc = g_p + tau_pos * g_d < 0.0;
                    let neg_desc = g_p + tau_neg * g_d < 0.0;
                    let chosen = match (pos_desc, neg_desc) {
                        (true, false) => Some(tau_pos),
                        (false, true) => Some(tau_neg),
                        (true, true) => {
                            let m_pos = g_d * tau_pos
                                + 0.5
                                    * (tau_pos * dot(p, hd)
                                        + tau_pos * dot(hp, d)
                                        + tau_pos * tau_pos * dhd);
                            let m_neg = g_d * tau_neg
                                + 0.5
                                    * (tau_neg * dot(p, hd)
                                        + tau_neg * dot(hp, d)
                                        + tau_neg * tau_neg * dhd);
                            Some(if m_neg < m_pos { tau_neg } else { tau_pos })
                        }
                        (false, false) => {
                            if cg_iter == 0 {
                                Some(tau_pos)
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(tau) = chosen {
                        axpy(tau, d, p);
                        axpy(tau, hd, hp);
                        hit_boundary = true;
                    }
                } else {
                    let m_pos = g_d * tau_pos
                        + 0.5
                            * (tau_pos * dot(p, hd)
                                + tau_pos * dot(hp, d)
                                + tau_pos * tau_pos * dhd);
                    let m_neg = g_d * tau_neg
                        + 0.5
                            * (tau_neg * dot(p, hd)
                                + tau_neg * dot(hp, d)
                                + tau_neg * tau_neg * dhd);
                    let tau = if m_neg < m_pos { tau_neg } else { tau_pos };
                    axpy(tau, d, p);
                    axpy(tau, hd, hp);
                    hit_boundary = true;
                }
            }
            break;
        }

        let alpha = rz / dhd;
        if dd > 1e-30 {
            let next_n2 = pp + 2.0 * alpha * pd + alpha * alpha * dd;
            if !next_n2.is_finite() || next_n2 >= delta * delta {
                let disc = (pd * pd - dd * (pp - delta * delta)).max(0.0);
                let tau = (-pd + libm::sqrt(disc)) / dd;
                axpy(tau, d, p);
                axpy(tau, hd, hp);
                hit_boundary = true;
                break;
            }
        }

        axpy(alpha, d, p);
        axpy(alpha, hd, hp);
        axpy(alpha, hd, r);

        precond.apply(r, z)?;
        if let Some(m) = mask_active {
            for i in 0..n {
                if m[i] {
                    z[i] = 0.0;
                }
            }
        }
        let rz_new = dot(r, z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            break;
        }
        if libm::sqrt(rz_new) <= eta * libm::sqrt(rz0) {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            d[i] = -z[i] + beta * d[i];
        }
        rz = rz_new;
    }

    let g_dot_p = dot_masked(g, p, mask_active);
    let pred = -(g_dot_p + 0.5 * dot(p, hp));
    Ok((pred, hit_boundary))
}

pub fn solve_newton_cg<O: HvpObjective + ?Sized, P: Preconditioner + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    precond: &mut P,
    opts: &SolverOptions,
) -> SolveReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| validate_bounds(n, bounds)) {
        return make_error_report(x0, st);
    }

    let bounded = bounds.is_some_and(|b| b.has_any_finite());
    let mut x = x0.to_vec();
    if let Some(b) = bounds {
        project_box(&mut x, b);
    }

    let mut g = vec![0.0; n];
    let mut fx = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => return make_error_report(x0, SolveStatus::CallbackAborted),
        _ => return make_error_report(x0, SolveStatus::InvalidInput(-7)),
    };

    let mut evals = 1usize;
    let mut hvp_evals = 0usize;
    let mut iters = 0usize;
    let max_cg = if opts.max_cg_iter > 0 {
        opts.max_cg_iter
    } else {
        (2 * n).clamp(4, 200)
    };

    let (mut nmg, mut n_active) = if let Some(b) = bounds.filter(|_| bounded) {
        box_kkt_inf_norm_and_active(&x, &g, b, opts.grad_tol)
    } else {
        (inf_norm(&g), 0)
    };
    let mut delta = opts.step_max;
    let mut last_step = 0.0_f64;

    let mut p = vec![0.0; n];
    let mut r = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut hd = vec![0.0; n];
    let mut hp = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];
    let mut active = vec![false; n];
    let mut prev_active = vec![false; n];
    let mut fixed = vec![false; n];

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

            if let Err(e) = obj.prepare_hvp(&x) {
                break match e {
                    EvalError::Aborted => SolveStatus::CallbackAborted,
                    _ => SolveStatus::LineSearchStalled,
                };
            }
            if let Err(e) = precond.prepare(&x) {
                break match e {
                    EvalError::Aborted => SolveStatus::CallbackAborted,
                    _ => SolveStatus::LineSearchStalled,
                };
            }

            let mut active_changed = false;
            if let Some(b) = bounds.filter(|_| bounded) {
                prev_active.copy_from_slice(&active);
                classify_active_set(&x, &g, b, nmg, &mut active, &mut fixed);
                active_changed = iters > 1 && prev_active != active;
                if fixed.iter().all(|&f| f) {
                    break SolveStatus::ConvergedGradient;
                }
                let (_, hit_b) = match precond_steihaug_cg(
                    obj,
                    precond,
                    &x,
                    &g,
                    Some(&active),
                    delta,
                    opts.cg_tol_exp,
                    max_cg,
                    &mut p,
                    &mut r,
                    &mut z,
                    &mut d,
                    &mut hd,
                    &mut hp,
                    &mut hvp_evals,
                ) {
                    Ok(res) => res,
                    Err(EvalError::Aborted) => break SolveStatus::CallbackAborted,
                    Err(_) => break SolveStatus::LineSearchStalled,
                };

                // Guarantee first-order descent on the free subspace
                if dot_masked(&g, &p, Some(&active)) >= 0.0 {
                    for i in 0..n {
                        p[i] = if active[i] { 0.0 } else { -g[i] };
                    }
                    hp.fill(0.0);
                }

                // Scale non-fixed active coordinates with free-subspace Rayleigh gamma
                let pp_f = dot_masked(&p, &p, Some(&active));
                let php_f = dot_masked(&p, &hp, Some(&active));
                let gamma_a = if php_f > 1e-30 * pp_f {
                    (pp_f / php_f).clamp(1e-8, 1e8)
                } else {
                    1.0
                };
                for i in 0..n {
                    if fixed[i] {
                        p[i] = 0.0;
                    } else if active[i] {
                        p[i] = -gamma_a * g[i];
                    }
                }

                let mut proj_s2 = 0.0_f64;
                for i in 0..n {
                    let si = (x[i] + p[i]).clamp(b.lower[i], b.upper[i]) - x[i];
                    proj_s2 += si * si;
                }
                let d_proj_norm = libm::sqrt(proj_s2);
                let a_init = if d_proj_norm > opts.step_max {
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
                    &p,
                    b,
                    a_init,
                    opts.wolfe_c1,
                    remain,
                    &mut x_trial,
                    &mut g_trial,
                );
                evals += ls.evals;
                if ls.aborted {
                    break SolveStatus::CallbackAborted;
                }
                if !ls.accepted && evals < opts.max_evals {
                    for i in 0..n {
                        p[i] = if fixed[i] { 0.0 } else { -gamma_a * g[i] };
                    }
                    let rem2 = opts.max_evals.saturating_sub(evals).min(20);
                    ls = projected_armijo_linesearch(
                        obj,
                        &x,
                        fx,
                        &g,
                        &p,
                        b,
                        1.0,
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
                x.copy_from_slice(&x_trial);
                g.copy_from_slice(&g_trial);
                fx = ls.f_new;
                last_step = ls.step_norm;
                if ls.evals > 2 {
                    delta = (0.5 * delta).max(1e-12);
                } else if hit_b && ls.evals == 1 {
                    delta = (2.0 * delta).min(opts.step_max);
                }
                let (kn, act) = box_kkt_inf_norm_and_active(&x, &g, b, opts.grad_tol);
                nmg = kn;
                n_active = act;
            } else {
                let (pred, hit_b) = match precond_steihaug_cg(
                    obj,
                    precond,
                    &x,
                    &g,
                    None,
                    delta,
                    opts.cg_tol_exp,
                    max_cg,
                    &mut p,
                    &mut r,
                    &mut z,
                    &mut d,
                    &mut hd,
                    &mut hp,
                    &mut hvp_evals,
                ) {
                    Ok(res) => res,
                    Err(EvalError::Aborted) => break SolveStatus::CallbackAborted,
                    Err(_) => break SolveStatus::LineSearchStalled,
                };
                let p_norm = nrm2(&p);
                let nmx_cur = nrm2(&x);
                if p_norm <= opts.step_tol * (opts.step_tol + nmx_cur) {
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
                } else if rho > 0.75 && (hit_b || p_norm >= 0.9 * delta) {
                    delta = (2.0 * delta).min(opts.step_max);
                }
                if rho > 1e-4 {
                    x.copy_from_slice(&x_trial);
                    g.copy_from_slice(&g_trial);
                    fx = f_trial;
                    last_step = p_norm;
                    nmg = inf_norm(&g);
                } else {
                    if delta <= 1e-14 * (1.0 + nrm2(&x)) {
                        break SolveStatus::LineSearchStalled;
                    }
                    continue;
                }
            }

            if nmg.is_nan() {
                break SolveStatus::InvalidInput(-7);
            }
            if nmg <= opts.grad_tol {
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
        grad_inf_norm: nmg,
        grad_l2_norm: gl2,
        last_step_norm: last_step,
        iterations: iters,
        f_evals,
        g_evals,
        hvp_evals,
        n_active_bounds: n_active,
        status,
        cond_est: 1.0,
        inv_hessian_lt: None,
    }
}
