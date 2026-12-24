//! Active-set Proximal Newton solver (`CompositeMethod::ProxNewton`) with
//! dual regime (`|A| <= threshold` pre-centered Gram CD; `|A| > threshold` matrix-free HVP)
//! and Tseng-Yun (2009) Armijo composite backtracking.

use crate::bounds::project_box;
use crate::fista_anderson::make_composite_error;
use crate::linalg::{dot, nrm2};
use crate::penalty::{soft_threshold, ConvexPenaltyView};
use crate::traits::ActiveGramObjective;
use crate::types::{CompositeReport, EvalError, SolveStatus, SolverOptions};
use crate::ucminf::resolve_eval_counts;
use alloc::vec;
use alloc::vec::Vec;

fn build_working_set(
    x: &[f64],
    g: &[f64],
    pen: &ConvexPenaltyView<'_>,
    tol: f64,
    active_flags: &mut [bool],
    active_idx: &mut Vec<usize>,
) {
    let n = x.len();
    active_flags.fill(false);
    let mut is_grouped = vec![false; n];
    for &idxs in pen.group_indices {
        for &idx in idxs {
            is_grouped[idx] = true;
        }
    }
    for j in 0..n {
        if is_grouped[j] {
            continue;
        }
        if let Some(b) = pen.bounds {
            if b.lower[j] == b.upper[j] {
                continue;
            }
        }
        let xj = x[j];
        let gj = g[j];
        let w1 = pen.l1_weights[j];
        let mut act = libm::fabs(xj) > 1e-12;
        if !act {
            if let Some(b) = pen.bounds {
                let lj = b.lower[j];
                let uj = b.upper[j];
                let free_lo = !lj.is_finite() || xj > lj + 1e-12 * (1.0 + libm::fabs(lj));
                let free_hi = !uj.is_finite() || xj < uj - 1e-12 * (1.0 + libm::fabs(uj));
                if (free_hi && gj + w1 < -tol) || (free_lo && gj - w1 > tol) {
                    act = true;
                }
            } else if libm::fabs(gj) > w1 + tol {
                act = true;
            }
        }
        if act {
            active_flags[j] = true;
        }
    }

    // Activate whole groups if any member is nonzero or group dual norm exceeds weight
    for (gi, &idxs) in pen.group_indices.iter().enumerate() {
        let wg = pen.group_weights[gi];
        let mut grp_act = idxs.iter().any(|&idx| {
            let fixed = pen.bounds.is_some_and(|b| b.lower[idx] == b.upper[idx]);
            !fixed && libm::fabs(x[idx]) > 1e-12
        });
        if !grp_act && wg > 0.0 {
            let mut g2 = 0.0;
            for &idx in idxs {
                if pen.bounds.is_some_and(|b| b.lower[idx] == b.upper[idx]) {
                    continue;
                }
                let g_eff = match pen.bounds {
                    Some(b) if b.lower[idx] == 0.0 && x[idx] <= 1e-12 => (-g[idx]).max(0.0),
                    _ => g[idx],
                };
                let g_shrunk = soft_threshold(g_eff, pen.l1_weights[idx]);
                g2 += g_shrunk * g_shrunk;
            }
            if libm::sqrt(g2) > wg + tol {
                grp_act = true;
            }
        }
        if grp_act {
            for &idx in idxs {
                if let Some(b) = pen.bounds {
                    if b.lower[idx] == b.upper[idx] {
                        continue;
                    }
                }
                active_flags[idx] = true;
            }
        }
    }

    active_idx.clear();
    for (j, &f) in active_flags.iter().enumerate() {
        if f {
            active_idx.push(j);
        }
    }
}

/// Cyclic Coordinate / Block-Coordinate Descent over dense `k x k` active Gram `h_aa`.
#[allow(clippy::too_many_arguments)]
fn solve_gram_cd(
    x: &[f64],
    g: &[f64],
    pen: &ConvexPenaltyView<'_>,
    active: &[usize],
    h_aa: &[f64],
    d_full: &mut [f64],
) {
    let k = active.len();
    d_full.fill(0.0);
    if k == 0 {
        return;
    }

    let mut inv_pos = vec![usize::MAX; x.len()];
    let mut is_grouped = vec![false; x.len()];
    for (pos, &idx) in active.iter().enumerate() {
        inv_pos[idx] = pos;
    }
    for &idxs in pen.group_indices {
        for &idx in idxs {
            is_grouped[idx] = true;
        }
    }

    let mut grad_a = vec![0.0; k];
    for (pos, &idx) in active.iter().enumerate() {
        grad_a[pos] = g[idx];
    }

    let max_sweeps = 60usize;
    for _sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;

        // 1. Ungrouped active coordinates: exact 1D proximal quadratic step
        for (pos, &idx) in active.iter().enumerate() {
            if is_grouped[idx] {
                continue;
            }
            let h_jj = h_aa[pos + pos * k];
            if h_jj <= 1e-18 {
                continue;
            }
            let cur_d = d_full[idx];
            let v = x[idx] + cur_d - grad_a[pos] / h_jj;
            let mut x_new = soft_threshold(v, pen.l1_weights[idx] / h_jj);
            if let Some(b) = pen.bounds {
                x_new = x_new.clamp(b.lower[idx], b.upper[idx]);
            }
            let diff = x_new - (x[idx] + cur_d);
            if libm::fabs(diff) > 1e-16 {
                d_full[idx] += diff;
                for r in 0..k {
                    grad_a[r] += diff * h_aa[r + pos * k];
                }
                if libm::fabs(diff) > max_delta {
                    max_delta = libm::fabs(diff);
                }
            }
        }

        // 2. Active group blocks: Gershgorin / Frobenius block-majorized proximal step
        let mut u_buf = Vec::new();
        for (gi, &idxs) in pen.group_indices.iter().enumerate() {
            if idxs.is_empty() || idxs.iter().all(|&idx| inv_pos[idx] == usize::MAX) {
                continue;
            }
            let mut frob2 = 0.0_f64;
            for &i_idx in idxs {
                let pi = inv_pos[i_idx];
                if pi == usize::MAX {
                    continue;
                }
                for &j_idx in idxs {
                    let pj = inv_pos[j_idx];
                    if pj != usize::MAX {
                        let hij = h_aa[pi + pj * k];
                        frob2 += hij * hij;
                    }
                }
            }
            let l_blk = libm::sqrt(frob2).max(1e-12);
            let inv_l = 1.0 / l_blk;
            u_buf.clear();
            u_buf.resize(idxs.len(), 0.0);
            let mut g2 = 0.0_f64;
            for (m_i, &idx) in idxs.iter().enumerate() {
                let pos = inv_pos[idx];
                if pos == usize::MAX {
                    continue;
                }
                let mut u = soft_threshold(
                    x[idx] + d_full[idx] - inv_l * grad_a[pos],
                    inv_l * pen.l1_weights[idx],
                );
                if let Some(b) = pen.bounds {
                    u = u.clamp(b.lower[idx], b.upper[idx]);
                }
                u_buf[m_i] = u;
                g2 += u * u;
            }
            let gn = libm::sqrt(g2);
            let thr = inv_l * pen.group_weights[gi];
            let shrink = if gn <= thr || gn <= 1e-30 {
                0.0
            } else {
                1.0 - thr / gn
            };
            // Store diffs before mutating grad_a so all elements of the group use consistent grad_a
            for (m_i, &idx) in idxs.iter().enumerate() {
                let pos = inv_pos[idx];
                if pos == usize::MAX {
                    u_buf[m_i] = 0.0;
                    continue;
                }
                let x_new = shrink * u_buf[m_i];
                u_buf[m_i] = x_new - (x[idx] + d_full[idx]);
            }
            for (m_i, &idx) in idxs.iter().enumerate() {
                let pos = inv_pos[idx];
                let diff = u_buf[m_i];
                if pos != usize::MAX && libm::fabs(diff) > 1e-16 {
                    d_full[idx] += diff;
                    for r in 0..k {
                        grad_a[r] += diff * h_aa[r + pos * k];
                    }
                    if libm::fabs(diff) > max_delta {
                        max_delta = libm::fabs(diff);
                    }
                }
            }
        }

        if max_delta <= 1e-11 {
            break;
        }
    }
}

/// Matrix-free proximal FISTA-BB inner quadratic solver for large active sets (`|A| > threshold`).
#[allow(clippy::too_many_arguments)]
fn solve_hvp_subproblem<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x: &[f64],
    g: &[f64],
    pen: &ConvexPenaltyView<'_>,
    active_flags: &[bool],
    max_hvp: usize,
    d_full: &mut [f64],
    hvp_count: &mut usize,
) -> Result<(), EvalError> {
    let n = x.len();
    d_full.fill(0.0);
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];
    let mut d_next = vec![0.0; n];
    let mut hd_next = vec![0.0; n];
    let mut v_buf = vec![0.0; n];
    let mut x_plus = vec![0.0; n];
    let mut t = 1.0_f64;
    let mut step = 1.0_f64;
    let mut h_used = 0usize;

    obj.prepare_hvp(x)?;
    for it in 0..40 {
        if h_used >= max_hvp {
            break;
        }
        if it == 0 {
            hy.fill(0.0);
            let mut g_act = vec![0.0; n];
            for i in 0..n {
                if active_flags[i] {
                    g_act[i] = g[i];
                }
            }
            let mut hg = vec![0.0; n];
            obj.eval_hvp(x, &g_act, &mut hg)?;
            *hvp_count += 1;
            h_used += 1;
            let gg = dot(&g_act, &g_act);
            let ghg = dot(&g_act, &hg);
            if ghg > 1e-12 * gg && gg > 1e-30 {
                step = (0.5 * gg / ghg).clamp(1e-8, 1e8);
            }
        } else {
            obj.eval_hvp(x, &y, &mut hy)?;
            *hvp_count += 1;
            h_used += 1;
            for i in 0..n {
                if !active_flags[i] {
                    hy[i] = 0.0;
                }
            }
        }

        let q_y = 0.5 * dot(&y, &hy) + dot(g, &y);
        let mut accepted_inner = false;
        for _bt in 0..8 {
            for i in 0..n {
                v_buf[i] = if active_flags[i] {
                    x[i] + y[i] - step * (g[i] + hy[i])
                } else {
                    x[i]
                };
            }
            pen.eval_prox(&v_buf, step, &mut x_plus);
            for i in 0..n {
                d_next[i] = if active_flags[i] { x_plus[i] - x[i] } else { 0.0 };
            }
            if h_used >= max_hvp {
                accepted_inner = true;
                break;
            }
            obj.eval_hvp(x, &d_next, &mut hd_next)?;
            *hvp_count += 1;
            h_used += 1;
            for i in 0..n {
                if !active_flags[i] {
                    hd_next[i] = 0.0;
                }
            }
            let q_next = 0.5 * dot(&d_next, &hd_next) + dot(g, &d_next);
            let mut dy_g = 0.0;
            let mut dy2 = 0.0;
            for i in 0..n {
                let df = d_next[i] - y[i];
                dy_g += (g[i] + hy[i]) * df;
                dy2 += df * df;
            }
            if q_next <= q_y + dy_g + 0.5 * dy2 / step + 1e-12 * (1.0 + libm::fabs(q_y)) {
                accepted_inner = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted_inner {
            break;
        }

        let mut diff_norm = 0.0_f64;
        let mut angle = 0.0_f64;
        for i in 0..n {
            let df = d_next[i] - d_full[i];
            diff_norm += df * df;
            angle += (y[i] - d_next[i]) * df;
        }
        if libm::sqrt(diff_norm) <= 1e-10 {
            d_full.copy_from_slice(&d_next);
            break;
        }
        if angle > 0.0 {
            t = 1.0;
            y.copy_from_slice(&d_next);
        } else {
            let t_next = 0.5 * (1.0 + libm::sqrt(1.0 + 4.0 * t * t));
            let beta = (t - 1.0) / t_next;
            for i in 0..n {
                y[i] = d_next[i] + beta * (d_next[i] - d_full[i]);
            }
            t = t_next;
        }
        d_full.copy_from_slice(&d_next);
    }
    Ok(())
}

pub fn solve_prox_newton<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    cg_switch_threshold: usize,
    opts: &SolverOptions,
) -> CompositeReport {
    let n = obj.dim();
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
    let mut hvp_evals = 0usize;
    let mut iters = 0usize;

    let mut active_flags = vec![false; n];
    let mut active_idx: Vec<usize> = Vec::new();
    let mut h_aa: Vec<f64> = Vec::new();
    let mut d = vec![0.0; n];
    let mut x_trial = vec![0.0; n];
    let mut g_trial = vec![0.0; n];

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

            build_working_set(
                &x,
                &g,
                pen,
                1e-10_f64.min(0.1 * opts.grad_tol),
                &mut active_flags,
                &mut active_idx,
            );
            if active_idx.is_empty() {
                break SolveStatus::ConvergedGradient;
            }

            let k_act = active_idx.len();
            if k_act <= cg_switch_threshold.max(1) {
                h_aa.resize(k_act * k_act, 0.0);
                if let Err(e) = obj.eval_active_gram(&x, &active_idx, &mut h_aa) {
                    break match e {
                        EvalError::Aborted => SolveStatus::CallbackAborted,
                        _ => SolveStatus::LineSearchStalled,
                    };
                }
                let mut trace = 0.0_f64;
                for pos in 0..k_act {
                    trace += h_aa[pos + pos * k_act].max(0.0);
                }
                let damp = (1e-9 * trace / (k_act as f64)).max(1e-10);
                for pos in 0..k_act {
                    h_aa[pos + pos * k_act] += damp;
                }
                solve_gram_cd(&x, &g, pen, &active_idx, &h_aa, &mut d);
            } else if let Err(e) = solve_hvp_subproblem(
                obj,
                &x,
                &g,
                pen,
                &active_flags,
                opts.max_evals.saturating_sub(evals).clamp(16, 80),
                &mut d,
                &mut hvp_evals,
            ) {
                break match e {
                    EvalError::Aborted => SolveStatus::CallbackAborted,
                    _ => SolveStatus::LineSearchStalled,
                };
            }

            for i in 0..n {
                x_trial[i] = x[i] + d[i];
            }
            let h_plus = pen.eval_nonsmooth(&x_trial);
            let mut delta = dot(&g, &d) + (h_plus - pen_val);
            if !delta.is_finite() || delta >= -1e-30 {
                // Proximal gradient fallback direction
                let mut v_pg = vec![0.0; n];
                for i in 0..n {
                    v_pg[i] = x[i] - g[i];
                }
                pen.eval_prox(&v_pg, 1.0, &mut x_trial);
                for i in 0..n {
                    d[i] = x_trial[i] - x[i];
                }
                delta = dot(&g, &d) + (pen.eval_nonsmooth(&x_trial) - pen_val);
                if !delta.is_finite() || delta >= -1e-30 {
                    break SolveStatus::ConvergedStep;
                }
            }

            // Tseng-Yun Armijo backtracking
            let mut alpha = 1.0_f64;
            let mut ls_ok = false;
            let mut f_new_sm = f_smooth;
            let mut f_new_pen = pen_val;
            for _ in 0..30 {
                if evals >= opts.max_evals {
                    break;
                }
                for i in 0..n {
                    x_trial[i] = x[i] + alpha * d[i];
                }
                if let Some(b) = pen.bounds {
                    project_box(&mut x_trial, b);
                }
                evals += 1;
                match obj.eval_fg(&x_trial, &mut g_trial) {
                    Ok(fv) if fv.is_finite() && g_trial.iter().all(|gv| gv.is_finite()) => {
                        let pv = pen.eval_nonsmooth(&x_trial);
                        if fv + pv <= f_total + opts.wolfe_c1 * alpha * delta {
                            f_new_sm = fv;
                            f_new_pen = pv;
                            ls_ok = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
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
                            hvp_evals,
                            status: SolveStatus::CallbackAborted,
                        };
                    }
                    _ => {
                        alpha *= 0.25;
                    }
                }
            }

            if !ls_ok {
                break SolveStatus::LineSearchStalled;
            }

            let step_norm = alpha * nrm2(&d);
            x.copy_from_slice(&x_trial);
            g.copy_from_slice(&g_trial);
            f_smooth = f_new_sm;
            pen_val = f_new_pen;
            f_total = f_smooth + pen_val;

            kkt = pen.kkt_residual_inf(&x, &g, opts.grad_tol);
            if kkt.is_nan() {
                break SolveStatus::InvalidInput(-7);
            }
            if kkt <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
            }
            if step_norm <= opts.step_tol * (opts.step_tol + nrm2(&x)) {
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
        hvp_evals,
        status,
    }
}
