//! Unified `#![no_std]` composite penalty specification, ridge-augmented smooth wrapper,
//! exact proximal maps, KKT subgradient residuals, and MCP/SCAD LLA reweighting.

use crate::bounds::validate_bounds;
use crate::traits::{ActiveGramObjective, HvpObjective, SmoothObjective};
use crate::types::{BoxBounds, EvalError, SolveStatus};
use alloc::vec;

/// Disjoint group block for Group-L2 / Group-MCP / Group-SCAD penalties.
#[derive(Clone, Copy, Debug)]
pub struct GroupSpec<'a> {
    pub indices: &'a [usize],
    pub weight: f64,
}

/// Convex vs nonconvex (LLA-majorized) penalty family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonconvexFamily {
    Convex,
    Mcp { gamma: f64, tau: f64 },
    Scad { a: f64, tau: f64 },
}

/// Unified composite penalty:
/// `h_total(x) = P_nonconvex(x; l1_weights, groups) + 0.5 * sum_j l2_weights[j] * x_j^2 + I_[l, u](x)`.
#[derive(Clone, Copy, Debug)]
pub struct CompositePenalty<'a> {
    pub l1_weights: &'a [f64],
    pub l2_weights: &'a [f64],
    pub groups: &'a [GroupSpec<'a>],
    pub bounds: Option<BoxBounds<'a>>,
    pub nonconvex: NonconvexFamily,
}

impl<'a> CompositePenalty<'a> {
    pub fn validate(&self, n: usize) -> Option<SolveStatus> {
        if self.l1_weights.len() != n || (!self.l2_weights.is_empty() && self.l2_weights.len() != n) {
            return Some(SolveStatus::InvalidInput(-3));
        }
        if self.l1_weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            || self.l2_weights.iter().any(|&w| !w.is_finite() || w < 0.0)
        {
            return Some(SolveStatus::InvalidInput(-3));
        }
        if let Some(st) = validate_bounds(n, self.bounds) {
            return Some(st);
        }
        match self.nonconvex {
            NonconvexFamily::Convex => {}
            NonconvexFamily::Mcp { gamma, tau } => {
                if !gamma.is_finite() || gamma <= 1.0 || !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
                    return Some(SolveStatus::InvalidInput(-5));
                }
            }
            NonconvexFamily::Scad { a, tau } => {
                if !a.is_finite() || a <= 2.0 || !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
                    return Some(SolveStatus::InvalidInput(-5));
                }
            }
        }
        if !self.groups.is_empty() {
            let mut seen = vec![false; n];
            for g in self.groups {
                if !g.weight.is_finite() || g.weight < 0.0 || g.indices.is_empty() {
                    return Some(SolveStatus::InvalidInput(-3));
                }
                for &idx in g.indices {
                    if idx >= n || seen[idx] {
                        return Some(SolveStatus::InvalidInput(-3));
                    }
                    seen[idx] = true;
                    if let Some(b) = self.bounds {
                        let lj = b.lower[idx];
                        let uj = b.upper[idx];
                        let fixed_zero = lj == 0.0 && uj == 0.0;
                        // GroupL2 commutes with free (-inf, +inf), orthant [0, +inf), and fixed-at-zero [0, 0].
                        if !fixed_zero && ((lj.is_finite() && lj != 0.0) || uj.is_finite()) {
                            return Some(SolveStatus::InvalidInput(-3));
                        }
                    }
                }
            }
        }
        None
    }

    pub fn eval_true_penalty(&self, x: &[f64]) -> f64 {
        let mut p = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            let w1 = self.l1_weights[j];
            if w1 > 0.0 {
                p += scalar_penalty(libm::fabs(xj), w1, self.nonconvex);
            }
            if !self.l2_weights.is_empty() {
                p += 0.5 * self.l2_weights[j] * xj * xj;
            }
        }
        for g in self.groups {
            if g.weight > 0.0 {
                let mut g2 = 0.0;
                for &idx in g.indices {
                    g2 += x[idx] * x[idx];
                }
                p += scalar_penalty(libm::sqrt(g2), g.weight, self.nonconvex);
            }
        }
        p
    }
}

#[inline]
pub fn scalar_penalty(z: f64, lam: f64, fam: NonconvexFamily) -> f64 {
    if lam <= 0.0 || z <= 0.0 {
        return 0.0;
    }
    match fam {
        NonconvexFamily::Convex => lam * z,
        NonconvexFamily::Mcp { gamma, tau } => {
            let thr = gamma * lam;
            let p_mcp = if z <= thr {
                lam * z - (z * z) / (2.0 * gamma)
            } else {
                0.5 * gamma * lam * lam
            };
            (1.0 - tau) * p_mcp + tau * lam * z
        }
        NonconvexFamily::Scad { a, tau } => {
            let p_scad = if z <= lam {
                lam * z
            } else if z <= a * lam {
                (-z * z + 2.0 * a * lam * z - lam * lam) / (2.0 * (a - 1.0))
            } else {
                0.5 * (a + 1.0) * lam * lam
            };
            (1.0 - tau) * p_scad + tau * lam * z
        }
    }
}

#[inline]
pub fn lla_weight(z: f64, lam: f64, fam: NonconvexFamily) -> f64 {
    if lam <= 0.0 {
        return 0.0;
    }
    let az = libm::fabs(z);
    match fam {
        NonconvexFamily::Convex => lam,
        NonconvexFamily::Mcp { gamma, tau } => {
            let core = (lam - az / gamma).max(0.0);
            (1.0 - tau) * core + tau * lam
        }
        NonconvexFamily::Scad { a, tau } => {
            let core = if az <= lam {
                lam
            } else if az <= a * lam {
                (a * lam - az) / (a - 1.0)
            } else {
                0.0
            };
            (1.0 - tau) * core + tau * lam
        }
    }
}

pub fn fill_lla_weights(
    spec: &CompositePenalty<'_>,
    x: &[f64],
    out_l1: &mut [f64],
    out_grp: &mut [f64],
) {
    for j in 0..x.len() {
        out_l1[j] = lla_weight(x[j], spec.l1_weights[j], spec.nonconvex);
    }
    for (gi, g) in spec.groups.iter().enumerate() {
        let mut g2 = 0.0;
        for &idx in g.indices {
            g2 += x[idx] * x[idx];
        }
        out_grp[gi] = lla_weight(libm::sqrt(g2), g.weight, spec.nonconvex);
    }
}

/// Smooth objective wrapper folding `0.5 * sum_j l2_weights[j] * x_j^2` into `f`, `g`, `Hv`, `H_AA`.
pub struct RidgeAugmentedObjective<'a, O: ActiveGramObjective + ?Sized> {
    pub inner: &'a mut O,
    pub l2_weights: &'a [f64],
}

impl<'a, O: ActiveGramObjective + ?Sized> SmoothObjective for RidgeAugmentedObjective<'a, O> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        let mut f = self.inner.eval_fg(x, g)?;
        if !self.l2_weights.is_empty() {
            for j in 0..x.len() {
                let w2 = self.l2_weights[j];
                f += 0.5 * w2 * x[j] * x[j];
                g[j] += w2 * x[j];
            }
        }
        Ok(f)
    }

    #[inline]
    fn eval_counts(&self) -> Option<(usize, usize)> {
        self.inner.eval_counts()
    }
}

impl<'a, O: ActiveGramObjective + ?Sized> HvpObjective for RidgeAugmentedObjective<'a, O> {
    #[inline]
    fn prepare_hvp(&mut self, x: &[f64]) -> Result<(), EvalError> {
        self.inner.prepare_hvp(x)
    }

    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        self.inner.eval_hvp(x, v, hv)?;
        if !self.l2_weights.is_empty() {
            for j in 0..v.len() {
                hv[j] += self.l2_weights[j] * v[j];
            }
        }
        Ok(())
    }
}

impl<'a, O: ActiveGramObjective + ?Sized> ActiveGramObjective for RidgeAugmentedObjective<'a, O> {
    fn eval_active_gram(
        &mut self,
        x: &[f64],
        active: &[usize],
        gram_out: &mut [f64],
    ) -> Result<(), EvalError> {
        self.inner.eval_active_gram(x, active, gram_out)?;
        if !self.l2_weights.is_empty() {
            let k = active.len();
            for (pos, &idx) in active.iter().enumerate() {
                gram_out[pos + pos * k] += self.l2_weights[idx];
            }
        }
        Ok(())
    }
}

#[inline]
pub fn soft_threshold(v: f64, kappa: f64) -> f64 {
    if v > kappa {
        v - kappa
    } else if v < -kappa {
        v + kappa
    } else {
        0.0
    }
}

/// Positively homogeneous nonsmooth penalty view (`L1 + GroupL2 + I_[l,u]`).
#[derive(Clone, Copy)]
pub struct ConvexPenaltyView<'a> {
    pub l1_weights: &'a [f64],
    pub group_indices: &'a [&'a [usize]],
    pub group_weights: &'a [f64],
    pub bounds: Option<BoxBounds<'a>>,
}

impl<'a> ConvexPenaltyView<'a> {
    pub fn eval_nonsmooth(&self, x: &[f64]) -> f64 {
        let mut p = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            p += self.l1_weights[j] * libm::fabs(xj);
        }
        for (gi, &idxs) in self.group_indices.iter().enumerate() {
            let wg = self.group_weights[gi];
            if wg > 0.0 {
                let mut g2 = 0.0;
                for &idx in idxs {
                    g2 += x[idx] * x[idx];
                }
                p += wg * libm::sqrt(g2);
            }
        }
        p
    }

    pub fn eval_prox(&self, v: &[f64], step: f64, out: &mut [f64]) {
        for j in 0..v.len() {
            let mut u = soft_threshold(v[j], step * self.l1_weights[j]);
            if let Some(b) = self.bounds {
                u = u.clamp(b.lower[j], b.upper[j]);
            }
            out[j] = u;
        }
        for (gi, &idxs) in self.group_indices.iter().enumerate() {
            let thr = step * self.group_weights[gi];
            if thr <= 0.0 {
                continue;
            }
            let mut g2 = 0.0;
            for &idx in idxs {
                g2 += out[idx] * out[idx];
            }
            let gn = libm::sqrt(g2);
            if gn <= thr {
                for &idx in idxs {
                    out[idx] = 0.0;
                }
            } else {
                let scale = 1.0 - thr / gn;
                for &idx in idxs {
                    out[idx] *= scale;
                }
            }
        }
    }

    /// Exact KKT residual infinity-norm via unit-step proximal gradient mapping
    /// `||x - prox_h(x - g)||_inf` (with narrow-box directional guard).
    pub fn kkt_residual_inf(&self, x: &[f64], g_eff: &[f64], grad_tol: f64) -> f64 {
        let n = x.len();
        let mut prox = vec![0.0; n];
        let mut trial = vec![0.0; n];
        for j in 0..n {
            if g_eff[j].is_nan() {
                return f64::NAN;
            }
            trial[j] = x[j] - g_eff[j];
        }
        self.eval_prox(&trial, 1.0, &mut prox);
        let mut max_r = 0.0_f64;
        for j in 0..n {
            let mut rj = libm::fabs(x[j] - prox[j]);
            if let Some(b) = self.bounds {
                let lj = b.lower[j];
                let uj = b.upper[j];
                if lj == uj {
                    rj = 0.0;
                } else if lj.is_finite() && uj.is_finite() && (uj - lj) < 2.0 * grad_tol && rj > 0.0 {
                    let eps_j = (1e-12 * (1.0 + libm::fabs(x[j]))).min(0.25 * (uj - lj));
                    let w1 = self.l1_weights[j];
                    let (sg_lo, sg_hi) = if x[j] > 0.0 {
                        (g_eff[j] + w1, g_eff[j] + w1)
                    } else if x[j] < 0.0 {
                        (g_eff[j] - w1, g_eff[j] - w1)
                    } else {
                        (g_eff[j] - w1, g_eff[j] + w1)
                    };
                    if (x[j] <= lj + eps_j && sg_hi >= 0.0) || (x[j] >= uj - eps_j && sg_lo <= 0.0) {
                        rj = 0.0;
                    } else {
                        rj = libm::fabs(sg_lo).min(libm::fabs(sg_hi));
                    }
                }
            }
            if rj > max_r {
                max_r = rj;
            }
        }
        max_r
    }

    /// Coordinate minimum-norm pseudo-gradient for separable L1 + orthant/box constraints.
    pub fn pseudo_gradient(&self, x: &[f64], g_eff: &[f64], pg: &mut [f64]) {
        for j in 0..x.len() {
            let xj = x[j];
            let gj = g_eff[j];
            let w1 = self.l1_weights[j];
            let (lj, uj) = match self.bounds {
                Some(b) => (b.lower[j], b.upper[j]),
                None => (f64::NEG_INFINITY, f64::INFINITY),
            };
            if lj == uj {
                pg[j] = 0.0;
                continue;
            }
            let at_lo = lj.is_finite() && xj <= lj + 1e-14 * (1.0 + libm::fabs(lj));
            let at_hi = uj.is_finite() && xj >= uj - 1e-14 * (1.0 + libm::fabs(uj));

            let mut v = if xj > 0.0 {
                gj + w1
            } else if xj < 0.0 {
                gj - w1
            } else if gj + w1 < 0.0 {
                gj + w1
            } else if gj - w1 > 0.0 {
                gj - w1
            } else {
                0.0
            };

            if at_lo && v > 0.0 {
                v = 0.0;
            }
            if at_hi && v < 0.0 {
                v = 0.0;
            }
            pg[j] = v;
        }
    }
}
