//! Box-constraint validation, projection, KKT residual with narrow-box guard,
//! Bertsekas active-set classification, and projected-arc Armijo backtracking.

use crate::traits::SmoothObjective;
use crate::types::{BoxBounds, EvalError, SolveStatus};

pub fn validate_bounds(n: usize, bounds: Option<BoxBounds<'_>>) -> Option<SolveStatus> {
    let b = bounds?;
    if b.lower.len() != n || b.upper.len() != n {
        return Some(SolveStatus::InvalidInput(-3));
    }
    for (&l, &u) in b.lower.iter().zip(b.upper.iter()) {
        if l.is_nan() || u.is_nan() || l > u || l == f64::INFINITY || u == f64::NEG_INFINITY {
            return Some(SolveStatus::InvalidInput(-3));
        }
    }
    None
}

#[inline]
pub fn project_box(x: &mut [f64], b: BoxBounds<'_>) {
    for ((xj, &lj), &uj) in x.iter_mut().zip(b.lower.iter()).zip(b.upper.iter()) {
        *xj = (*xj).clamp(lj, uj);
    }
}

/// Compute box KKT infinity-norm `||x - P_{[l,u]}(x - g)||_inf` (with narrow-box
/// directional guard for `0 < u_j - l_j < 2 * grad_tol`) and count active bounds.
pub fn box_kkt_inf_norm_and_active(
    x: &[f64],
    g: &[f64],
    b: BoxBounds<'_>,
    grad_tol: f64,
) -> (f64, usize) {
    let mut max_r = 0.0_f64;
    let mut active = 0usize;
    for j in 0..x.len() {
        let gj = g[j];
        if gj.is_nan() {
            return (f64::NAN, active);
        }
        let xj = x[j];
        let lj = b.lower[j];
        let uj = b.upper[j];

        if lj == uj {
            active += 1;
            continue;
        }
        let at_lo = lj.is_finite() && xj <= lj + 1e-12 * (1.0 + libm::fabs(lj));
        let at_hi = uj.is_finite() && xj >= uj - 1e-12 * (1.0 + libm::fabs(uj));
        if (at_lo && gj >= 0.0) || (at_hi && gj <= 0.0) {
            active += 1;
        }

        let rj = if lj.is_finite() && uj.is_finite() && (uj - lj) < 2.0 * grad_tol {
            let eps_j = (1e-12 * (1.0 + libm::fabs(xj))).min(0.25 * (uj - lj));
            if (xj <= lj + eps_j && gj >= 0.0) || (xj >= uj - eps_j && gj <= 0.0) {
                0.0
            } else {
                libm::fabs(gj)
            }
        } else {
            let proj = (xj - gj).clamp(lj, uj);
            libm::fabs(xj - proj)
        };
        if rj > max_r {
            max_r = rj;
        }
    }
    (max_r, active)
}

/// Bertsekas `eps`-active set classification for Two-Metric Projected methods.
pub fn classify_active_set(
    x: &[f64],
    g: &[f64],
    b: BoxBounds<'_>,
    kkt_norm: f64,
    active_mask: &mut [bool],
    fixed_mask: &mut [bool],
) {
    let eps_base = kkt_norm.clamp(1e-12, 1e-6);
    for j in 0..x.len() {
        let lj = b.lower[j];
        let uj = b.upper[j];
        if lj == uj {
            fixed_mask[j] = true;
            active_mask[j] = true;
            continue;
        }
        fixed_mask[j] = false;
        let xj = x[j];
        let gj = g[j];
        let eps_j = if lj.is_finite() && uj.is_finite() {
            (eps_base * (1.0 + libm::fabs(xj))).min(0.25 * (uj - lj))
        } else {
            eps_base * (1.0 + libm::fabs(xj))
        };
        let bind_lo = lj.is_finite() && xj <= lj + eps_j && gj > 0.0;
        let bind_hi = uj.is_finite() && xj >= uj - eps_j && gj < 0.0;
        active_mask[j] = bind_lo || bind_hi;
    }
}

pub struct ProjectedLsOutcome {
    pub f_new: f64,
    pub step_norm: f64,
    pub evals: usize,
    pub accepted: bool,
    pub aborted: bool,
}

/// Projected-arc Armijo backtracking along `x(alpha) = P_{[l,u]}(x + alpha * dir)`.
#[allow(clippy::too_many_arguments)]
pub fn projected_armijo_linesearch<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    dir: &[f64],
    b: BoxBounds<'_>,
    alpha_init: f64,
    c1: f64,
    max_evals: usize,
    x_trial: &mut [f64],
    g_trial: &mut [f64],
) -> ProjectedLsOutcome {
    if max_evals == 0 {
        return ProjectedLsOutcome {
            f_new: f0,
            step_norm: 0.0,
            evals: 0,
            accepted: false,
            aborted: false,
        };
    }

    let n = x.len();
    let mut alpha = if alpha_init.is_finite() && alpha_init > 0.0 {
        alpha_init
    } else {
        1.0
    };
    let mut evals = 0usize;
    let mut non_descent_streak = 0usize;

    while evals < max_evals && alpha >= 1e-16 {
        let mut g_dot_s = 0.0_f64;
        for j in 0..n {
            let x_new = (x[j] + alpha * dir[j]).clamp(b.lower[j], b.upper[j]);
            x_trial[j] = x_new;
            let sj = x_new - x[j];
            g_dot_s += g0[j] * sj;
        }
        let mut any_diff = false;
        for j in 0..n {
            if x_trial[j] != x[j] {
                any_diff = true;
                break;
            }
        }
        if !any_diff {
            break;
        }

        evals += 1;
        match obj.eval_fg(&x_trial[..n], &mut g_trial[..n]) {
            Ok(fv) if fv.is_finite() && g_trial[..n].iter().all(|v| v.is_finite()) => {
                if (g_dot_s < 0.0 && fv <= f0 + c1 * g_dot_s) || (g_dot_s >= 0.0 && fv < f0) {
                    let mut scale = 0.0_f64;
                    let mut ssq = 1.0_f64;
                    for j in 0..n {
                        let av = libm::fabs(x_trial[j] - x[j]);
                        if av != 0.0 {
                            if scale < av {
                                let r = scale / av;
                                ssq = 1.0 + ssq * r * r;
                                scale = av;
                            } else {
                                let r = av / scale;
                                ssq += r * r;
                            }
                        }
                    }
                    let s_norm = scale * libm::sqrt(ssq);
                    return ProjectedLsOutcome {
                        f_new: fv,
                        step_norm: s_norm,
                        evals,
                        accepted: true,
                        aborted: false,
                    };
                }
                if g_dot_s < 0.0 {
                    non_descent_streak = 0;
                    let denom = 2.0 * (fv - f0 - g_dot_s);
                    let next = if denom > 1e-30 {
                        let q = -g_dot_s * alpha / denom;
                        q.clamp(0.1 * alpha, 0.5 * alpha)
                    } else {
                        0.5 * alpha
                    };
                    alpha = next;
                } else {
                    non_descent_streak += 1;
                    if non_descent_streak >= 3 {
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            Err(EvalError::Aborted) => {
                return ProjectedLsOutcome {
                    f_new: f0,
                    step_norm: 0.0,
                    evals,
                    accepted: false,
                    aborted: true,
                };
            }
            _ => {
                alpha *= 0.25;
            }
        }
    }

    ProjectedLsOutcome {
        f_new: f0,
        step_norm: 0.0,
        evals,
        accepted: false,
        aborted: false,
    }
}
