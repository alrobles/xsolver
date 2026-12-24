//! Warm-started regularization path (`xs_path`) with Tibshirani Strong-Rule
//! screening, exact global KKT certification, and `#![no_std]` AIC/AICc/BIC/EBIC selection.

use crate::bounds::project_box;
use crate::orthant_smooth::{minimize_composite_gram, solve_convex_gram};
use crate::penalty::{
    soft_threshold, CompositePenalty, ConvexPenaltyView, GroupSpec, NonconvexFamily,
};
use crate::traits::{ActiveGramObjective, FiniteDiffHvp, SmoothObjective};
use crate::types::{BoxBounds, CompositeMethod, EvalError, SolveStatus, SolverOptions};
use crate::ucminf::validate_common;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathCriterion {
    Aic,
    Aicc,
    Bic,
    Ebic { gamma: f64 },
}

#[derive(Clone, Debug)]
pub struct PathOptions {
    pub n_lambda: usize,
    pub lambda_min_ratio: f64,
    pub strong_rule: bool,
    pub criterion: PathCriterion,
    pub n_obs: usize,
    pub loglik_scale: f64,
}

impl Default for PathOptions {
    fn default() -> Self {
        Self {
            n_lambda: 20,
            lambda_min_ratio: 0.01,
            strong_rule: true,
            criterion: PathCriterion::Aicc,
            n_obs: 100,
            loglik_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PathStep {
    pub lambda: f64,
    pub x: Vec<f64>,
    pub f_smooth: f64,
    pub penalty_value: f64,
    pub df: usize,
    pub kkt_residual: f64,
    pub ic_score: f64,
    pub iterations: usize,
    pub f_evals: usize,
    pub status: SolveStatus,
}

#[derive(Clone, Debug)]
pub struct PathReport {
    pub lambda_max: f64,
    pub steps: Vec<PathStep>,
    pub best_index: usize,
    pub status: SolveStatus,
}

#[inline]
fn ln_choose(p: f64, k: f64) -> f64 {
    let kc = k.clamp(0.0, p);
    if kc <= 0.0 || kc >= p {
        return 0.0;
    }
    libm::lgamma(p + 1.0) - libm::lgamma(kc + 1.0) - libm::lgamma(p - kc + 1.0)
}

#[inline]
fn compute_ic(
    f_smooth: f64,
    df: usize,
    p: usize,
    n_obs: usize,
    scale: f64,
    crit: PathCriterion,
) -> f64 {
    let dev = 2.0 * scale * f_smooth;
    let df_f = (df as f64).clamp(0.0, p as f64);
    let n_f = (n_obs.max(1)) as f64;
    match crit {
        PathCriterion::Aic => dev + 2.0 * df_f,
        PathCriterion::Aicc => {
            let aic = dev + 2.0 * df_f;
            if n_f > df_f + 1.0 {
                aic + (2.0 * df_f * (df_f + 1.0)) / (n_f - df_f - 1.0)
            } else {
                f64::INFINITY
            }
        }
        PathCriterion::Bic => dev + df_f * libm::log(n_f),
        PathCriterion::Ebic { gamma } => {
            dev + df_f * libm::log(n_f) + 2.0 * gamma.max(0.0) * ln_choose(p as f64, df_f)
        }
    }
}

#[inline]
fn dual_coord(g_j: f64, bounds: Option<BoxBounds<'_>>, j: usize) -> f64 {
    if let Some(b) = bounds {
        let lj = b.lower[j];
        let uj = b.upper[j];
        if lj == uj {
            return 0.0;
        }
        if lj == 0.0 && !uj.is_finite() {
            return (-g_j).max(0.0);
        }
    }
    libm::fabs(g_j)
}

/// Compute exact closed-form `lambda_max` where `x = 0` (on penalized coords) satisfies KKT.
pub fn xs_lambda_max<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    unit_l1_weights: &[f64],
    unit_groups: &[GroupSpec<'_>],
    bounds: Option<BoxBounds<'_>>,
    opts: &SolverOptions,
) -> Result<(f64, Vec<f64>), EvalError> {
    let n = obj.dim();
    let mut is_grouped = vec![false; n];
    for g in unit_groups {
        for &idx in g.indices {
            if idx < n {
                is_grouped[idx] = true;
            }
        }
    }

    // Check if there are any unpenalized non-fixed coordinates to solve null baseline
    let mut lo_null = vec![0.0; n];
    let mut up_null = vec![0.0; n];
    let mut has_unpen = false;
    for j in 0..n {
        let unpen = unit_l1_weights[j] == 0.0 && !is_grouped[j];
        let (lj, uj) = match bounds {
            Some(b) => (b.lower[j], b.upper[j]),
            None => (f64::NEG_INFINITY, f64::INFINITY),
        };
        if unpen && lj != uj {
            lo_null[j] = lj;
            up_null[j] = uj;
            has_unpen = true;
        } else {
            let zj = 0.0_f64.clamp(lj, uj);
            lo_null[j] = zj;
            up_null[j] = zj;
        }
    }

    let x_null = if has_unpen {
        let b_null = BoxBounds {
            lower: &lo_null,
            upper: &up_null,
        };
        let zeros = vec![0.0; n];
        let view = ConvexPenaltyView {
            l1_weights: &zeros,
            group_indices: &[],
            group_weights: &[],
            bounds: Some(b_null),
        };
        let mut x_s = x0.to_vec();
        project_box(&mut x_s, b_null);
        let rep = solve_convex_gram(
            obj,
            &x_s,
            &view,
            CompositeMethod::FistaBb { anderson_memory: 4 },
            opts,
        );
        if rep.status == SolveStatus::CallbackAborted {
            return Err(EvalError::Aborted);
        }
        rep.x
    } else {
        let mut z = vec![0.0; n];
        if let Some(b) = bounds {
            project_box(&mut z, b);
        }
        z
    };

    let mut g_null = vec![0.0; n];
    let _ = obj.eval_fg(&x_null, &mut g_null)?;

    let mut lam_max = 0.0_f64;
    for (j, &w1) in unit_l1_weights.iter().enumerate() {
        if w1 > 0.0 && !is_grouped[j] {
            let d = dual_coord(g_null[j], bounds, j) / w1;
            if d > lam_max {
                lam_max = d;
            }
        }
    }
    for grp in unit_groups {
        if grp.weight > 0.0 {
            let mut g2 = 0.0;
            for &idx in grp.indices {
                let d = soft_threshold(dual_coord(g_null[idx], bounds, idx), unit_l1_weights[idx]);
                g2 += d * d;
            }
            let d = libm::sqrt(g2) / grp.weight;
            if d > lam_max {
                lam_max = d;
            }
        }
    }
    Ok((lam_max, x_null))
}

/// Fit a warm-started regularization path with Strong-Rule screening & KKT certification.
#[allow(clippy::too_many_arguments)]
pub fn solve_path_gram<O: ActiveGramObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    unit_l1_weights: &[f64],
    unit_l2_weights: &[f64],
    unit_groups: &[GroupSpec<'_>],
    bounds: Option<BoxBounds<'_>>,
    nonconvex: NonconvexFamily,
    lambdas: Option<&[f64]>,
    method: CompositeMethod,
    opts: &SolverOptions,
    path_opts: &PathOptions,
) -> PathReport {
    let n = obj.dim();
    let unit_spec = CompositePenalty {
        l1_weights: unit_l1_weights,
        l2_weights: unit_l2_weights,
        groups: unit_groups,
        bounds,
        nonconvex,
    };
    if let Some(st) = validate_common(n, x0, opts).or_else(|| unit_spec.validate(n)) {
        return PathReport {
            lambda_max: 0.0,
            steps: Vec::new(),
            best_index: 0,
            status: st,
        };
    }

    let (lam_max, x_null) =
        match xs_lambda_max(obj, x0, unit_l1_weights, unit_groups, bounds, opts) {
            Ok(v) => v,
            Err(EvalError::Aborted) => {
                return PathReport {
                    lambda_max: 0.0,
                    steps: Vec::new(),
                    best_index: 0,
                    status: SolveStatus::CallbackAborted,
                }
            }
            Err(_) => {
                return PathReport {
                    lambda_max: 0.0,
                    steps: Vec::new(),
                    best_index: 0,
                    status: SolveStatus::InvalidInput(-7),
                }
            }
        };

    let grid: Vec<f64> = if let Some(ls) = lambdas {
        if ls.is_empty() || ls.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return PathReport {
                lambda_max: lam_max,
                steps: Vec::new(),
                best_index: 0,
                status: SolveStatus::InvalidInput(-5),
            };
        }
        ls.to_vec()
    } else {
        let k = path_opts.n_lambda.max(1);
        let l_hi = lam_max.max(1e-12);
        let ratio = path_opts.lambda_min_ratio.clamp(1e-8, 1.0);
        if k == 1 {
            vec![l_hi]
        } else {
            let log_hi = libm::log(l_hi);
            let log_lo = libm::log(l_hi * ratio);
            (0..k)
                .map(|i| {
                    let frac = (i as f64) / ((k - 1) as f64);
                    libm::exp(log_hi + frac * (log_lo - log_hi))
                })
                .collect()
        }
    };

    let mut is_grouped = vec![false; n];
    for g in unit_groups {
        for &idx in g.indices {
            is_grouped[idx] = true;
        }
    }

    let mut x_cur = x_null;
    let mut g_cur = vec![0.0; n];
    let _ = obj.eval_fg(&x_cur, &mut g_cur);
    let mut prev_lam = lam_max.max(grid[0]);

    let mut steps = Vec::with_capacity(grid.len());
    let mut best_ic = f64::INFINITY;
    let mut best_idx = 0usize;

    let mut scaled_l1 = vec![0.0; n];
    let mut scaled_l2 = vec![0.0; unit_l2_weights.len()];
    let mut scaled_groups: Vec<GroupSpec<'_>> = unit_groups.to_vec();
    let mut lo_screen = vec![0.0; n];
    let mut up_screen = vec![0.0; n];
    let mut in_screen = vec![false; n];

    for (step_idx, &lam) in grid.iter().enumerate() {
        for j in 0..n {
            scaled_l1[j] = lam * unit_l1_weights[j];
        }
        for j in 0..unit_l2_weights.len() {
            scaled_l2[j] = lam * unit_l2_weights[j];
        }
        for (gi, g) in unit_groups.iter().enumerate() {
            scaled_groups[gi].weight = lam * g.weight;
        }

        let use_screen = path_opts.strong_rule
            && step_idx > 0
            && nonconvex == NonconvexFamily::Convex
            && lam < prev_lam;

        if use_screen {
            let thr = 2.0 * lam - prev_lam;
            in_screen.fill(false);
            for j in 0..n {
                if is_grouped[j] {
                    continue;
                }
                let out_of_box_zero = bounds.is_some_and(|b| 0.0 < b.lower[j] || 0.0 > b.upper[j]);
                let w1 = unit_l1_weights[j];
                if w1 == 0.0
                    || out_of_box_zero
                    || libm::fabs(x_cur[j]) > 1e-12
                    || dual_coord(g_cur[j], bounds, j) >= w1 * thr
                {
                    in_screen[j] = true;
                }
            }
            for grp in unit_groups {
                let mut g2 = 0.0;
                let mut active = false;
                for &idx in grp.indices {
                    let out_of_box_zero =
                        bounds.is_some_and(|b| 0.0 < b.lower[idx] || 0.0 > b.upper[idx]);
                    if out_of_box_zero || libm::fabs(x_cur[idx]) > 1e-12 {
                        active = true;
                    }
                    let d = soft_threshold(dual_coord(g_cur[idx], bounds, idx), lam * unit_l1_weights[idx]);
                    g2 += d * d;
                }
                if active || libm::sqrt(g2) >= grp.weight * thr {
                    for &idx in grp.indices {
                        in_screen[idx] = true;
                    }
                }
            }
        } else {
            in_screen.fill(true);
        }

        let mut rep_final = None;
        for _kkt_round in 0..10 {
            for j in 0..n {
                let (lj, uj) = match bounds {
                    Some(b) => (b.lower[j], b.upper[j]),
                    None => (f64::NEG_INFINITY, f64::INFINITY),
                };
                if in_screen[j] {
                    lo_screen[j] = lj;
                    up_screen[j] = uj;
                } else {
                    let zj = 0.0_f64.clamp(lj, uj);
                    lo_screen[j] = zj;
                    up_screen[j] = zj;
                }
            }
            let b_screen = BoxBounds {
                lower: &lo_screen,
                upper: &up_screen,
            };
            let spec_screen = CompositePenalty {
                l1_weights: &scaled_l1,
                l2_weights: &scaled_l2,
                groups: &scaled_groups,
                bounds: Some(b_screen),
                nonconvex,
            };
            let rep = minimize_composite_gram(obj, &x_cur, &spec_screen, method, opts);
            if rep.status == SolveStatus::CallbackAborted {
                return PathReport {
                    lambda_max: lam_max,
                    steps,
                    best_index: best_idx,
                    status: SolveStatus::CallbackAborted,
                };
            }
            x_cur.copy_from_slice(&rep.x);
            g_cur.copy_from_slice(&rep.grad_smooth);

            if !use_screen || in_screen.iter().all(|&f| f) {
                rep_final = Some(rep);
                break;
            }

            // Full-space KKT violation check on screened-out coordinates
            let mut violators = 0usize;
            for j in 0..n {
                if !in_screen[j] && !is_grouped[j] {
                    let d = dual_coord(g_cur[j], bounds, j);
                    if d > scaled_l1[j] + opts.grad_tol {
                        in_screen[j] = true;
                        violators += 1;
                    }
                }
            }
            for (gi, grp) in scaled_groups.iter().enumerate() {
                if grp.indices.iter().any(|&idx| !in_screen[idx]) {
                    let mut g2 = 0.0;
                    for &idx in grp.indices {
                        let d = soft_threshold(dual_coord(g_cur[idx], bounds, idx), scaled_l1[idx]);
                        g2 += d * d;
                    }
                    if libm::sqrt(g2) > scaled_groups[gi].weight + opts.grad_tol {
                        for &idx in grp.indices {
                            in_screen[idx] = true;
                        }
                        violators += 1;
                    }
                }
            }
            if violators == 0 {
                rep_final = Some(rep);
                break;
            }
            rep_final = Some(rep);
        }

        let rep = rep_final.expect("path step solved");
        let ic = compute_ic(
            rep.f_smooth,
            rep.nnz,
            n,
            path_opts.n_obs,
            path_opts.loglik_scale,
            path_opts.criterion,
        );
        if ic < best_ic {
            best_ic = ic;
            best_idx = step_idx;
        }
        prev_lam = lam;
        steps.push(PathStep {
            lambda: lam,
            x: rep.x,
            f_smooth: rep.f_smooth,
            penalty_value: rep.penalty_value,
            df: rep.nnz,
            kkt_residual: rep.kkt_residual,
            ic_score: ic,
            iterations: rep.iterations,
            f_evals: rep.f_evals,
            status: rep.status,
        });
    }

    let overall_status = steps
        .last()
        .map(|s| s.status)
        .unwrap_or(SolveStatus::ConvergedGradient);
    PathReport {
        lambda_max: lam_max,
        steps,
        best_index: best_idx,
        status: overall_status,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_path<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    unit_l1_weights: &[f64],
    unit_l2_weights: &[f64],
    unit_groups: &[GroupSpec<'_>],
    bounds: Option<BoxBounds<'_>>,
    nonconvex: NonconvexFamily,
    lambdas: Option<&[f64]>,
    method: CompositeMethod,
    opts: &SolverOptions,
    path_opts: &PathOptions,
) -> PathReport {
    let mut fd = FiniteDiffHvp::new(obj);
    solve_path_gram(
        &mut fd,
        x0,
        unit_l1_weights,
        unit_l2_weights,
        unit_groups,
        bounds,
        nonconvex,
        lambdas,
        method,
        opts,
        path_opts,
    )
}
