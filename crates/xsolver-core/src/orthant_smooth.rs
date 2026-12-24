//! OWL-QN, TmpnOrthant (with post-step contraction), PseudoHuber homotopy,
//! and unified MCP/SCAD LLA outer majorization driver (`minimize_composite_gram`).

use crate::bounds::project_box;
use crate::fista_anderson::{make_composite_error, solve_fista_bb};
use crate::lbfgs_b::solve_lbfgs_b;
use crate::linalg::{axpy, dot, nrm2, scal};
use crate::penalty::{
    fill_lla_weights, CompositePenalty, ConvexPenaltyView, NonconvexFamily,
    RidgeAugmentedObjective,
};
use crate::prox_newton::solve_prox_newton;
use crate::traits::{ActiveGramObjective, SmoothObjective};
use crate::types::{
    BoxBounds, CompositeMethod, CompositeReport, EvalError, SolveStatus, SolverOptions,
};
use crate::ucminf::{resolve_eval_counts, validate_common};
use alloc::vec;
use alloc::vec::Vec;

fn is_orthant_only(pen: &ConvexPenaltyView<'_>) -> bool {
    if !pen.group_indices.is_empty() {
        return false;
    }
    if let Some(b) = pen.bounds {
        for (&l, &u) in b.lower.iter().zip(b.upper.iter()) {
            if u.is_finite() && l != u {
                return false;
            }
            if l.is_finite() && l != 0.0 && l != u {
                return false;
            }
        }
    }
    true
}

#[inline]
fn orthant_sign(xj: f64, pg_j: f64, lj: f64, uj: f64) -> f64 {
    if lj == uj {
        0.0
    } else if xj > 0.0 {
        1.0
    } else if xj < 0.0 {
        -1.0
    } else if pg_j < 0.0 {
        1.0
    } else if pg_j > 0.0 && !lj.is_finite() {
        -1.0
    } else {
        0.0
    }
}

pub fn solve_owlqn<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    memory: usize,
    opts: &SolverOptions,
) -> CompositeReport {
    if !is_orthant_only(pen) {
        return make_composite_error(x0, SolveStatus::InvalidInput(-3));
    }
    let n = obj.dim();
    let m = memory.max(1);
    let mut x = x0.to_vec();
    if let Some(b) = pen.bounds {
        project_box(&mut x, b);
    }

    let mut g = vec![0.0; n];
    let mut f_smooth = match obj.eval_fg(&x, &mut g) {
        Ok(v) if v.is_finite() && g.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => return make_composite_error(x0, SolveStatus::CallbackAborted),
        _ => return make_composite_error(x0, SolveStatus::InvalidInput(-7)),
    };
    let mut pen_val = pen.eval_nonsmooth(&x);
    let mut f_total = f_smooth + pen_val;
    let mut kkt = pen.kkt_residual_inf(&x, &g, opts.grad_tol);

    let mut evals = 1usize;
    let mut iters = 0usize;

    let mut s_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut y_hist: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0; n]).collect();
    let mut rho_hist = vec![0.0; m];
    let mut alpha_buf = vec![0.0; m];
    let mut head = 0usize;
    let mut count = 0usize;
    let mut gamma = 1.0_f64;

    let mut pg = vec![0.0; n];
    let mut q = vec![0.0; n];
    let mut dir = vec![0.0; n];
    let mut orth = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];
    let mut s_cur = vec![0.0; n];
    let mut y_cur = vec![0.0; n];

    let status = if kkt <= opts.grad_tol {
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

            pen.pseudo_gradient(&x, &g, &mut pg);
            q.copy_from_slice(&pg);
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
            for i in 0..n {
                dir[i] = -dir[i];
                if dir[i] * pg[i] >= 0.0 {
                    dir[i] = 0.0;
                }
                let (lj, uj) = match pen.bounds {
                    Some(b) => (b.lower[i], b.upper[i]),
                    None => (f64::NEG_INFINITY, f64::INFINITY),
                };
                orth[i] = orthant_sign(x[i], pg[i], lj, uj);
                if orth[i] == 0.0 {
                    dir[i] = 0.0;
                }
            }
            if dot(&pg, &dir) >= -1e-12 * nrm2(&pg) * nrm2(&dir) {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = if orth[i] == 0.0 { 0.0 } else { -pg[i] };
                }
            }

            let d_norm = nrm2(&dir);
            let alpha = if d_norm > opts.step_max {
                opts.step_max / d_norm
            } else {
                1.0
            };
            let mut ls_ok = false;
            let mut f_new_sm = f_smooth;
            let mut f_new_pen = pen_val;

            let mut run_owlqn_ls = |dir_vec: &[f64], a0: f64, evals_c: &mut usize, fsm: &mut f64, fpn: &mut f64| -> Result<bool, EvalError> {
                let mut alpha = a0;
                for _ in 0..30 {
                    if *evals_c >= opts.max_evals {
                        break;
                    }
                    let mut g_dot_s = 0.0_f64;
                    for i in 0..n {
                        let cand = x[i] + alpha * dir_vec[i];
                        let proj = if orth[i] == 0.0 {
                            x[i]
                        } else if cand * orth[i] > 0.0 {
                            cand
                        } else {
                            0.0
                        };
                        x_trial[i] = proj;
                        g_dot_s += pg[i] * (proj - x[i]);
                    }
                    if g_dot_s >= 0.0 {
                        alpha *= 0.5;
                        continue;
                    }
                    *evals_c += 1;
                    match obj.eval_fg(&x_trial, &mut g_trial) {
                        Ok(fv) if fv.is_finite() && g_trial.iter().all(|gv| gv.is_finite()) => {
                            let pv = pen.eval_nonsmooth(&x_trial);
                            if fv + pv <= f_total + opts.wolfe_c1 * g_dot_s {
                                *fsm = fv;
                                *fpn = pv;
                                return Ok(true);
                            }
                            alpha *= 0.5;
                        }
                        Err(EvalError::Aborted) => return Err(EvalError::Aborted),
                        _ => alpha *= 0.25,
                    }
                }
                Ok(false)
            };

            match run_owlqn_ls(&dir, alpha, &mut evals, &mut f_new_sm, &mut f_new_pen) {
                Ok(ok) => ls_ok = ok,
                Err(EvalError::Aborted) => {
                    let (fe, ge) = resolve_eval_counts(obj, evals);
                    return CompositeReport {
                        x,
                        f_total,
                        f_smooth,
                        penalty_value: pen_val,
                        grad_smooth: g,
                        kkt_residual: kkt,
                        nnz: 0,
                        iterations: iters,
                        f_evals: fe,
                        g_evals: ge,
                        hvp_evals: 0,
                        status: SolveStatus::CallbackAborted,
                    };
                }
                Err(_) => {}
            }
            if !ls_ok && count > 0 && evals < opts.max_evals {
                count = 0;
                gamma = 1.0;
                for i in 0..n {
                    dir[i] = if orth[i] == 0.0 { 0.0 } else { -pg[i] };
                }
                let gn = nrm2(&dir);
                let a_sd = if gn > opts.step_max { opts.step_max / gn } else { 1.0 };
                match run_owlqn_ls(&dir, a_sd, &mut evals, &mut f_new_sm, &mut f_new_pen) {
                    Ok(ok) => ls_ok = ok,
                    Err(EvalError::Aborted) => {
                        let (fe, ge) = resolve_eval_counts(obj, evals);
                        return CompositeReport {
                            x,
                            f_total,
                            f_smooth,
                            penalty_value: pen_val,
                            grad_smooth: g,
                            kkt_residual: kkt,
                            nnz: 0,
                            iterations: iters,
                            f_evals: fe,
                            g_evals: ge,
                            hvp_evals: 0,
                            status: SolveStatus::CallbackAborted,
                        };
                    }
                    Err(_) => {}
                }
            }
            if !ls_ok {
                break SolveStatus::LineSearchStalled;
            }

            for i in 0..n {
                s_cur[i] = x_trial[i] - x[i];
                y_cur[i] = g_trial[i] - g[i];
                x[i] = x_trial[i];
                g[i] = g_trial[i];
            }
            f_smooth = f_new_sm;
            pen_val = f_new_pen;
            f_total = f_smooth + pen_val;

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

            kkt = pen.kkt_residual_inf(&x, &g, opts.grad_tol);
            if kkt.is_nan() {
                break SolveStatus::InvalidInput(-7);
            }
            if kkt <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
            }
            if nrm2(&s_cur) <= opts.step_tol * (opts.step_tol + nrm2(&x)) {
                break SolveStatus::ConvergedStep;
            }
        }
    };

    let nnz = x.iter().filter(|&&v| libm::fabs(v) > 1e-12).count();
    let (f_evals, g_evals) = resolve_eval_counts(obj, evals);
    CompositeReport {
        x,
        f_total,
        f_smooth,
        penalty_value: pen_val,
        grad_smooth: g,
        kkt_residual: kkt,
        nnz,
        iterations: iters,
        f_evals,
        g_evals,
        hvp_evals: 0,
        status,
    }
}

/// Smooth orthant decomposition `x_j = x_j^+ - x_j^-` via `solve_lbfgs_b` + exact contraction.
pub fn solve_tmpn_orthant<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    memory: usize,
    opts: &SolverOptions,
) -> CompositeReport {
    if !is_orthant_only(pen) {
        return make_composite_error(x0, SolveStatus::InvalidInput(-3));
    }
    let n = obj.dim();
    let mut x_init = x0.to_vec();
    if let Some(b) = pen.bounds {
        project_box(&mut x_init, b);
    }

    // Map coordinates: signed penalized j -> (x_j^+, x_j^-); nonneg or unpenalized -> single var
    let mut is_split = vec![false; n];
    let mut pos_idx = vec![0usize; n];
    let mut neg_idx = vec![0usize; n];
    let mut m_dim = 0usize;
    for j in 0..n {
        let nonneg = pen.bounds.is_some_and(|b| b.lower[j] == 0.0 && b.upper[j] > 0.0);
        let fixed = pen.bounds.is_some_and(|b| b.lower[j] == b.upper[j]);
        if !nonneg && !fixed && pen.l1_weights[j] > 0.0 {
            is_split[j] = true;
            pos_idx[j] = m_dim;
            neg_idx[j] = m_dim + 1;
            m_dim += 2;
        } else {
            pos_idx[j] = m_dim;
            m_dim += 1;
        }
    }

    let mut u0 = vec![0.0; m_dim];
    let mut lo = vec![f64::NEG_INFINITY; m_dim];
    let mut up = vec![f64::INFINITY; m_dim];
    for j in 0..n {
        if is_split[j] {
            let p = pos_idx[j];
            let q = neg_idx[j];
            u0[p] = x_init[j].max(0.0);
            u0[q] = (-x_init[j]).max(0.0);
            lo[p] = 0.0;
            lo[q] = 0.0;
        } else {
            let p = pos_idx[j];
            u0[p] = x_init[j];
            if let Some(b) = pen.bounds {
                lo[p] = b.lower[j];
                up[p] = b.upper[j];
            }
        }
    }

    let mut x_buf = vec![0.0; n];
    let mut g_buf = vec![0.0; n];
    let mut split_obj = crate::traits::FnFgObjective::new(m_dim, |u, gu| {
        for j in 0..n {
            x_buf[j] = if is_split[j] {
                u[pos_idx[j]] - u[neg_idx[j]]
            } else {
                u[pos_idx[j]]
            };
        }
        let f_sm = obj.eval_fg(&x_buf, &mut g_buf)?;
        let mut f_tot = f_sm;
        for j in 0..n {
            let w1 = pen.l1_weights[j];
            if is_split[j] {
                let p = pos_idx[j];
                let q = neg_idx[j];
                f_tot += w1 * (u[p] + u[q]);
                gu[p] = g_buf[j] + w1;
                gu[q] = -g_buf[j] + w1;
            } else {
                let p = pos_idx[j];
                let fixed = pen.bounds.is_some_and(|b| b.lower[j] == b.upper[j]);
                f_tot += w1 * libm::fabs(u[p]);
                gu[p] = if fixed { 0.0 } else { g_buf[j] + w1 };
            }
        }
        Ok(f_tot)
    });

    let b_u = BoxBounds {
        lower: &lo,
        upper: &up,
    };
    let rep = solve_lbfgs_b(&mut split_obj, &u0, Some(b_u), memory, opts);

    // Exact post-step contraction m_j = min(x_j^+, x_j^-)
    let mut x_out = vec![0.0; n];
    for j in 0..n {
        if is_split[j] {
            let xp = rep.x[pos_idx[j]].max(0.0);
            let xm = rep.x[neg_idx[j]].max(0.0);
            let mj = xp.min(xm);
            x_out[j] = (xp - mj) - (xm - mj);
        } else {
            x_out[j] = rep.x[pos_idx[j]];
            if let Some(b) = pen.bounds {
                x_out[j] = x_out[j].clamp(b.lower[j], b.upper[j]);
            }
        }
    }

    let mut g_final = vec![0.0; n];
    let mut final_status = rep.status;
    let f_smooth = match obj.eval_fg(&x_out, &mut g_final) {
        Ok(v) if v.is_finite() && g_final.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => {
            g_final.fill(f64::NAN);
            final_status = SolveStatus::CallbackAborted;
            f64::NAN
        }
        _ => {
            g_final.fill(f64::NAN);
            if final_status.is_converged() {
                final_status = SolveStatus::InvalidInput(-7);
            }
            f64::NAN
        }
    };
    let pen_val = pen.eval_nonsmooth(&x_out);
    let kkt = pen.kkt_residual_inf(&x_out, &g_final, opts.grad_tol);
    let nnz = x_out.iter().filter(|&&v| libm::fabs(v) > 1e-12).count();
    let (fe, ge) = obj.eval_counts().unwrap_or((rep.f_evals + 1, rep.g_evals + 1));

    CompositeReport {
        x: x_out,
        f_total: f_smooth + pen_val,
        f_smooth,
        penalty_value: pen_val,
        grad_smooth: g_final,
        kkt_residual: kkt,
        nnz,
        iterations: rep.iterations,
        f_evals: fe,
        g_evals: ge,
        hvp_evals: 0,
        status: final_status,
    }
}

pub fn solve_pseudo_huber<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    eps_init: f64,
    homotopy: bool,
    polish: bool,
    opts: &SolverOptions,
) -> CompositeReport {
    let n = obj.dim();
    let mut x = x0.to_vec();
    if let Some(b) = pen.bounds {
        project_box(&mut x, b);
    }

    let eps0 = if eps_init.is_finite() && eps_init > 0.0 {
        eps_init
    } else {
        1e-4
    };
    let stages: &[f64] = if homotopy {
        &[eps0, (eps0 * 1e-2).max(1e-8), (eps0 * 1e-4).max(1e-10)]
    } else {
        &[eps0]
    };

    let mut total_iters = 0usize;
    let mut total_evals = 0usize;
    let mut last_status = SolveStatus::MaxIterations;
    let mut g_buf = vec![0.0; n];

    for (si, &eps) in stages.iter().enumerate() {
        if total_evals >= opts.max_evals {
            last_status = SolveStatus::MaxEvaluations;
            break;
        }
        let eps2 = eps * eps;
        let stage_tol = if si + 1 == stages.len() && !polish {
            opts.grad_tol
        } else {
            (opts.grad_tol * 100.0).max(eps * 1e-2)
        };
        let stage_opts = SolverOptions {
            grad_tol: stage_tol,
            max_evals: opts.max_evals - total_evals,
            ..opts.clone()
        };
        let mut sm_obj = crate::traits::FnFgObjective::new(n, |xv, gv| {
            let mut f = obj.eval_fg(xv, &mut g_buf)?;
            gv.copy_from_slice(&g_buf);
            for j in 0..n {
                let w1 = pen.l1_weights[j];
                if w1 > 0.0 {
                    let s = libm::sqrt(xv[j] * xv[j] + eps2);
                    f += w1 * (s - eps);
                    gv[j] += w1 * xv[j] / s;
                }
            }
            for (gi, &idxs) in pen.group_indices.iter().enumerate() {
                let wg = pen.group_weights[gi];
                if wg > 0.0 {
                    let mut g2 = 0.0;
                    for &idx in idxs {
                        g2 += xv[idx] * xv[idx];
                    }
                    let s = libm::sqrt(g2 + eps2);
                    f += wg * (s - eps);
                    let sc = wg / s;
                    for &idx in idxs {
                        gv[idx] += sc * xv[idx];
                    }
                }
            }
            Ok(f)
        });
        let rep = solve_lbfgs_b(&mut sm_obj, &x, pen.bounds, opts.lbfgs_memory, &stage_opts);
        x.copy_from_slice(&rep.x);
        total_iters += rep.iterations;
        total_evals += rep.f_evals;
        last_status = rep.status;
        if last_status == SolveStatus::CallbackAborted {
            break;
        }
    }

    if polish && last_status != SolveStatus::CallbackAborted && total_evals < opts.max_evals {
        let pol_opts = SolverOptions {
            max_evals: opts.max_evals - total_evals,
            ..opts.clone()
        };
        let mut pol = solve_fista_bb(obj, &x, pen, 5, &pol_opts);
        pol.iterations += total_iters;
        if obj.eval_counts().is_none() {
            pol.f_evals += total_evals;
            pol.g_evals += total_evals;
        }
        return pol;
    }

    let mut g_final = vec![0.0; n];
    let f_smooth = match obj.eval_fg(&x, &mut g_final) {
        Ok(v) if v.is_finite() && g_final.iter().all(|gv| gv.is_finite()) => v,
        Err(EvalError::Aborted) => {
            g_final.fill(f64::NAN);
            last_status = SolveStatus::CallbackAborted;
            f64::NAN
        }
        _ => {
            g_final.fill(f64::NAN);
            if last_status.is_converged() {
                last_status = SolveStatus::InvalidInput(-7);
            }
            f64::NAN
        }
    };
    let pen_val = pen.eval_nonsmooth(&x);
    let kkt = pen.kkt_residual_inf(&x, &g_final, opts.grad_tol);
    let nnz = x.iter().filter(|&&v| libm::fabs(v) > 1e-12).count();
    let (fe, ge) = obj.eval_counts().unwrap_or((total_evals + 1, total_evals + 1));

    CompositeReport {
        x,
        f_total: f_smooth + pen_val,
        f_smooth,
        penalty_value: pen_val,
        grad_smooth: g_final,
        kkt_residual: kkt,
        nnz,
        iterations: total_iters,
        f_evals: fe,
        g_evals: ge,
        hvp_evals: 0,
        status: last_status,
    }
}

/// Dispatch any convex `ConvexPenaltyView` solver over an `ActiveGramObjective`.
pub fn solve_convex_gram<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    method: CompositeMethod,
    opts: &SolverOptions,
) -> CompositeReport {
    match method {
        CompositeMethod::ProxNewton {
            cg_switch_threshold,
        } => solve_prox_newton(obj, x0, pen, cg_switch_threshold, opts),
        CompositeMethod::FistaBb { anderson_memory } => {
            solve_fista_bb(obj, x0, pen, anderson_memory, opts)
        }
        CompositeMethod::OwlQn { memory } => solve_owlqn(obj, x0, pen, memory, opts),
        CompositeMethod::TmpnOrthant { memory } => solve_tmpn_orthant(obj, x0, pen, memory, opts),
        CompositeMethod::PseudoHuber {
            eps_init,
            homotopy,
            polish,
        } => solve_pseudo_huber(obj, x0, pen, eps_init, homotopy, polish, opts),
    }
}

/// Minimize a convex or nonconvex (MCP/SCAD via LLA) composite objective with `ActiveGramObjective`.
pub fn minimize_composite_gram<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    spec: &CompositePenalty<'_>,
    method: CompositeMethod,
    opts: &SolverOptions,
) -> CompositeReport {
    let n = obj.dim();
    if let Some(st) = validate_common(n, x0, opts).or_else(|| spec.validate(n)) {
        return make_composite_error(x0, st);
    }

    let mut aug_obj = RidgeAugmentedObjective {
        inner: obj,
        l2_weights: spec.l2_weights,
    };
    let grp_slices: Vec<&[usize]> = spec.groups.iter().map(|g| g.indices).collect();
    let mut cur_l1 = spec.l1_weights.to_vec();
    let mut cur_grp: Vec<f64> = spec.groups.iter().map(|g| g.weight).collect();

    if spec.nonconvex == NonconvexFamily::Convex {
        let view = ConvexPenaltyView {
            l1_weights: &cur_l1,
            group_indices: &grp_slices,
            group_weights: &cur_grp,
            bounds: spec.bounds,
        };
        let mut rep = solve_convex_gram(&mut aug_obj, x0, &view, method, opts);
        // Report raw un-augmented smooth value/grad + true total penalty
        let pen_true = spec.eval_true_penalty(&rep.x);
        if !spec.l2_weights.is_empty() {
            let mut l2_val = 0.0;
            for j in 0..n {
                let w2 = spec.l2_weights[j];
                l2_val += 0.5 * w2 * rep.x[j] * rep.x[j];
                rep.grad_smooth[j] -= w2 * rep.x[j];
            }
            rep.f_smooth -= l2_val;
        }
        rep.penalty_value = pen_true;
        rep.f_total = rep.f_smooth + pen_true;
        return rep;
    }

    // LLA majorization loop for MCP / SCAD
    let mut x = x0.to_vec();
    if let Some(b) = spec.bounds {
        project_box(&mut x, b);
    }
    let mut total_iters = 0usize;
    let mut total_hvp = 0usize;
    let mut total_f_evals = 0usize;
    let mut total_g_evals = 0usize;

    // Convex warm-start if starting at 0
    let stages = opts.lla_steps.max(1);
    if x.iter().all(|&v| libm::fabs(v) <= 1e-12) {
        let view0 = ConvexPenaltyView {
            l1_weights: &cur_l1,
            group_indices: &grp_slices,
            group_weights: &cur_grp,
            bounds: spec.bounds,
        };
        let r0 = solve_convex_gram(&mut aug_obj, &x, &view0, method, opts);
        x.copy_from_slice(&r0.x);
        total_iters += r0.iterations;
        total_hvp += r0.hvp_evals;
        total_f_evals += r0.f_evals;
        total_g_evals += r0.g_evals;
        if r0.status == SolveStatus::CallbackAborted {
            return r0;
        }
    }

    let mut last_rep = make_composite_error(&x, SolveStatus::MaxIterations);
    for _ in 0..stages {
        let rem_evals = opts.max_evals.saturating_sub(total_f_evals);
        if rem_evals == 0 {
            last_rep.status = SolveStatus::MaxEvaluations;
            break;
        }
        fill_lla_weights(spec, &x, &mut cur_l1, &mut cur_grp);
        let view = ConvexPenaltyView {
            l1_weights: &cur_l1,
            group_indices: &grp_slices,
            group_weights: &cur_grp,
            bounds: spec.bounds,
        };
        let stage_opts = SolverOptions {
            max_evals: rem_evals,
            ..opts.clone()
        };
        let rep = solve_convex_gram(&mut aug_obj, &x, &view, method, &stage_opts);
        total_iters += rep.iterations;
        total_hvp += rep.hvp_evals;
        total_f_evals += rep.f_evals;
        total_g_evals += rep.g_evals;
        let diff = {
            let mut d2 = 0.0;
            for j in 0..n {
                let d = rep.x[j] - x[j];
                d2 += d * d;
            }
            libm::sqrt(d2)
        };
        x.copy_from_slice(&rep.x);
        last_rep = rep;
        if last_rep.status == SolveStatus::CallbackAborted
            || (diff <= 1e-9 * (1.0 + nrm2(&x)) && last_rep.status.is_converged())
        {
            break;
        }
    }

    // Recompute KKT residual at final LLA iterate with current LLA weights
    fill_lla_weights(spec, &last_rep.x, &mut cur_l1, &mut cur_grp);
    let final_view = ConvexPenaltyView {
        l1_weights: &cur_l1,
        group_indices: &grp_slices,
        group_weights: &cur_grp,
        bounds: spec.bounds,
    };
    last_rep.kkt_residual = final_view.kkt_residual_inf(&last_rep.x, &last_rep.grad_smooth, opts.grad_tol);

    let pen_true = spec.eval_true_penalty(&last_rep.x);
    if !spec.l2_weights.is_empty() {
        let mut l2_val = 0.0;
        for j in 0..n {
            let w2 = spec.l2_weights[j];
            l2_val += 0.5 * w2 * last_rep.x[j] * last_rep.x[j];
            last_rep.grad_smooth[j] -= w2 * last_rep.x[j];
        }
        last_rep.f_smooth -= l2_val;
    }
    last_rep.penalty_value = pen_true;
    last_rep.f_total = last_rep.f_smooth + pen_true;
    last_rep.iterations = total_iters;
    last_rep.hvp_evals = total_hvp;
    if aug_obj.eval_counts().is_none() {
        last_rep.f_evals = total_f_evals;
        last_rep.g_evals = total_g_evals;
    }
    last_rep
}
