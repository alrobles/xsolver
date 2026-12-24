//! Line search algorithms:
//! 1. Clean-room Hager-Zhang (2006) bracketed Wolfe + Approximate Wolfe line search.
//! 2. Clean-room Nielsen soft-Wolfe line search (`Method::Ucminf` oracle mode).

use crate::linalg::{axpy, dot};
use crate::traits::SmoothObjective;
use crate::types::EvalError;

/// Outcome of a line search call.
#[derive(Clone, Copy, Debug)]
pub struct LineSearchOutcome {
    pub alpha: f64,
    pub f_new: f64,
    pub slope_init: f64,
    pub slope_unit: f64,
    pub evals: usize,
    pub accepted: bool,
    pub aborted: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn satisfies_hz_wolfe(
    f0: f64,
    d0: f64,
    fa: f64,
    da: f64,
    alpha: f64,
    c1: f64,
    c2: f64,
    eps_k: f64,
) -> bool {
    let std_wolfe = (fa <= f0 + c1 * alpha * d0) && (da >= c2 * d0);
    let approx_wolfe = (fa <= f0 + eps_k) && (da <= (2.0 * c1 - 1.0) * d0) && (da >= c2 * d0);
    std_wolfe || approx_wolfe
}

/// Hager-Zhang (2006) bracketed line search with Approximate Wolfe termination.
#[allow(clippy::too_many_arguments)]
pub fn hager_zhang_linesearch<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    dir: &[f64],
    alpha_init: f64,
    c1: f64,
    c2: f64,
    approx_eps: f64,
    max_evals: usize,
    x_trial: &mut [f64],
    g_trial: &mut [f64],
    g_best: &mut [f64],
) -> LineSearchOutcome {
    let n = x.len();
    let d0 = dot(g0, dir);
    if !d0.is_finite() || d0 >= 0.0 || max_evals == 0 {
        return LineSearchOutcome {
            alpha: 0.0,
            f_new: f0,
            slope_init: d0,
            slope_unit: d0,
            evals: 0,
            accepted: false,
            aborted: false,
        };
    }

    let eps_k = approx_eps * libm::fmax(1.0, libm::fabs(f0));
    let mut evals = 0usize;
    let mut slope_unit = d0;

    let eval_at = |a: f64, obj: &mut O, xt: &mut [f64], gt: &mut [f64], ev: &mut usize| -> Result<(f64, f64), EvalError> {
        xt[..n].copy_from_slice(&x[..n]);
        axpy(a, dir, &mut xt[..n]);
        *ev += 1;
        let fv = obj.eval_fg(&xt[..n], &mut gt[..n])?;
        if !fv.is_finite() || !gt[..n].iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite);
        }
        let dv = dot(&gt[..n], dir);
        if !dv.is_finite() {
            return Err(EvalError::NonFinite);
        }
        Ok((fv, dv))
    };

    // Phase 1: Bracket [a, b]
    let mut a = 0.0_f64;
    let mut fa = f0;
    let mut da = d0;
    let mut a_dec = 0.0_f64;
    let mut fa_dec = f0;
    let mut c = if alpha_init.is_finite() && alpha_init > 0.0 { alpha_init } else { 1.0 };

    let mut b = c;
    let mut fb = f0;
    let mut db = d0;
    let mut bracketed = false;

    for step in 0..max_evals {
        if evals >= max_evals {
            break;
        }
        match eval_at(c, obj, x_trial, g_trial, &mut evals) {
            Ok((fc, dc)) => {
                if step == 0 {
                    slope_unit = dc;
                }
                if satisfies_hz_wolfe(f0, d0, fc, dc, c, c1, c2, eps_k) {
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                    return LineSearchOutcome {
                        alpha: c,
                        f_new: fc,
                        slope_init: d0,
                        slope_unit,
                        evals,
                        accepted: true,
                        aborted: false,
                    };
                }
                if fc < fa_dec {
                    a_dec = c;
                    fa_dec = fc;
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                }
                if fc > f0 + eps_k || dc >= 0.0 {
                    b = c;
                    fb = fc;
                    db = dc;
                    bracketed = true;
                    break;
                }
                a = c;
                fa = fc;
                da = dc;
                let c_next = c * 2.5;
                if !c_next.is_finite() {
                    b = c;
                    fb = fc;
                    db = dc;
                    bracketed = true;
                    break;
                }
                c = c_next;
            }
            Err(EvalError::Aborted) => {
                return LineSearchOutcome {
                    alpha: 0.0,
                    f_new: f0,
                    slope_init: d0,
                    slope_unit,
                    evals,
                    accepted: false,
                    aborted: true,
                };
            }
            Err(_) => {
                b = c;
                fb = f64::INFINITY;
                db = 0.0;
                bracketed = true;
                break;
            }
        }
    }

    if !bracketed {
        if a_dec > 0.0 && fa_dec < f0 {
            return LineSearchOutcome {
                alpha: a_dec,
                f_new: fa_dec,
                slope_init: d0,
                slope_unit,
                evals,
                accepted: true,
                aborted: false,
            };
        }
        return LineSearchOutcome {
            alpha: 0.0,
            f_new: f0,
            slope_init: d0,
            slope_unit,
            evals,
            accepted: false,
            aborted: false,
        };
    }

    // Phase 2: Secant / bisection contraction over [a, b]
    let mut prev_len = b - a;
    while evals < max_evals && (b - a) > 1e-15 * libm::fmax(1.0, b) {
        let mut next = if fb.is_finite() && (db - da).abs() > 1e-20 {
            let s = (a * db - b * da) / (db - da);
            if s > a + 1e-3 * (b - a) && s < b - 1e-3 * (b - a) {
                s
            } else {
                0.5 * (a + b)
            }
        } else {
            0.5 * (a + b)
        };
        if next <= a || next >= b {
            next = 0.5 * (a + b);
        }
        match eval_at(next, obj, x_trial, g_trial, &mut evals) {
            Ok((fnx, dnx)) => {
                if satisfies_hz_wolfe(f0, d0, fnx, dnx, next, c1, c2, eps_k) {
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                    return LineSearchOutcome {
                        alpha: next,
                        f_new: fnx,
                        slope_init: d0,
                        slope_unit,
                        evals,
                        accepted: true,
                        aborted: false,
                    };
                }
                if fnx < fa_dec {
                    a_dec = next;
                    fa_dec = fnx;
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                }
                if fnx <= f0 + eps_k && dnx < 0.0 {
                    a = next;
                    fa = fnx;
                    da = dnx;
                } else {
                    b = next;
                    fb = fnx;
                    db = dnx;
                }
            }
            Err(EvalError::Aborted) => {
                return LineSearchOutcome {
                    alpha: 0.0,
                    f_new: f0,
                    slope_init: d0,
                    slope_unit,
                    evals,
                    accepted: false,
                    aborted: true,
                };
            }
            Err(_) => {
                b = next;
                fb = f64::INFINITY;
            }
        }
        let cur_len = b - a;
        if cur_len > 0.66 * prev_len && evals < max_evals {
            let mid = 0.5 * (a + b);
            match eval_at(mid, obj, x_trial, g_trial, &mut evals) {
                Ok((fm, dm)) => {
                    if satisfies_hz_wolfe(f0, d0, fm, dm, mid, c1, c2, eps_k) {
                        g_best[..n].copy_from_slice(&g_trial[..n]);
                        return LineSearchOutcome {
                            alpha: mid,
                            f_new: fm,
                            slope_init: d0,
                            slope_unit,
                            evals,
                            accepted: true,
                            aborted: false,
                        };
                    }
                    if fm < fa_dec {
                        a_dec = mid;
                        fa_dec = fm;
                        g_best[..n].copy_from_slice(&g_trial[..n]);
                    }
                    if fm <= f0 + eps_k && dm < 0.0 {
                        a = mid;
                        fa = fm;
                        da = dm;
                    } else {
                        b = mid;
                        fb = fm;
                        db = dm;
                    }
                }
                Err(EvalError::Aborted) => {
                    return LineSearchOutcome {
                        alpha: 0.0,
                        f_new: f0,
                        slope_init: d0,
                        slope_unit,
                        evals,
                        accepted: false,
                        aborted: true,
                    };
                }
                Err(_) => {
                    b = mid;
                    fb = f64::INFINITY;
                }
            }
        }
        prev_len = b - a;
    }

    let _ = fa;
    if a_dec > 0.0 && fa_dec < f0 {
        return LineSearchOutcome {
            alpha: a_dec,
            f_new: fa_dec,
            slope_init: d0,
            slope_unit,
            evals,
            accepted: true,
            aborted: false,
        };
    }
    LineSearchOutcome {
        alpha: 0.0,
        f_new: f0,
        slope_init: d0,
        slope_unit,
        evals,
        accepted: false,
        aborted: false,
    }
}

/// Clean-room Nielsen soft-Wolfe quadratic-interpolation line search (`Method::Ucminf`).
#[allow(clippy::too_many_arguments)]
pub fn nielsen_sline<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    dir: &[f64],
    max_evals: usize,
    x_trial: &mut [f64],
    g_trial: &mut [f64],
    g_best: &mut [f64],
) -> LineSearchOutcome {
    let n = x.len();
    let d0 = dot(g0, dir);
    let mut slope_unit = d0;
    if d0 >= 0.0 || !d0.is_finite() || max_evals == 0 {
        return LineSearchOutcome {
            alpha: 0.0,
            f_new: f0,
            slope_init: d0,
            slope_unit,
            evals: 0,
            accepted: false,
            aborted: false,
        };
    }

    let sl0 = 5e-2 * d0;
    let slthr = 0.995 * d0;
    let mut lo_a = 0.0_f64;
    let mut lo_f = f0;
    let mut lo_dp = d0;
    let mut b_a = 1.0_f64;
    let mut b_f: f64;
    let mut evals = 0usize;
    let mut alpha_out = 0.0_f64;
    let mut fn_out = f0;
    let mut ok = false;

    loop {
        x_trial[..n].copy_from_slice(&x[..n]);
        axpy(b_a, dir, &mut x_trial[..n]);
        evals += 1;
        match obj.eval_fg(&x_trial[..n], &mut g_trial[..n]) {
            Ok(fv) if fv.is_finite() => {
                b_f = fv;
                let b_dp = dot(&g_trial[..n], dir);
                if b_a == 1.0 {
                    slope_unit = b_dp;
                }
                if b_f <= f0 + sl0 * b_a && b_dp <= libm::fabs(slthr) {
                    ok = true;
                    alpha_out = b_a;
                    fn_out = b_f;
                    slope_unit = b_dp;
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                    if b_a < 2.0 && b_dp < slthr && evals < max_evals {
                        lo_a = b_a;
                        lo_f = b_f;
                        lo_dp = b_dp;
                        b_a = 2.0;
                        continue;
                    }
                }
                break;
            }
            Err(EvalError::Aborted) => {
                return LineSearchOutcome {
                    alpha: 0.0,
                    f_new: f0,
                    slope_init: d0,
                    slope_unit,
                    evals,
                    accepted: false,
                    aborted: true,
                };
            }
            _ => {
                b_f = f64::INFINITY;
                break;
            }
        }
    }

    let mut d = b_a - lo_a;
    while !ok && evals < max_evals {
        let c = b_f - lo_f - d * lo_dp;
        let gamma = if c.is_finite() && c > 1e-15 * (n as f64) * b_a {
            let mut ge = lo_a - 0.5 * lo_dp * (d * d / c);
            let d01 = 0.1 * d;
            if ge < lo_a + d01 {
                ge = lo_a + d01;
            }
            if ge > b_a - d01 {
                ge = b_a - d01;
            }
            ge
        } else {
            0.5 * (lo_a + b_a)
        };
        x_trial[..n].copy_from_slice(&x[..n]);
        axpy(gamma, dir, &mut x_trial[..n]);
        evals += 1;
        match obj.eval_fg(&x_trial[..n], &mut g_trial[..n]) {
            Ok(gf) if gf.is_finite() => {
                let gdp = dot(&g_trial[..n], dir);
                if gf < f0 + sl0 * gamma {
                    ok = true;
                    alpha_out = gamma;
                    fn_out = gf;
                    slope_unit = gdp;
                    g_best[..n].copy_from_slice(&g_trial[..n]);
                    lo_a = gamma;
                    lo_f = gf;
                    lo_dp = gdp;
                } else {
                    b_a = gamma;
                    b_f = gf;
                }
                ok = ok && (libm::fabs(gdp) <= libm::fabs(slthr));
            }
            Err(EvalError::Aborted) => {
                return LineSearchOutcome {
                    alpha: 0.0,
                    f_new: f0,
                    slope_init: d0,
                    slope_unit,
                    evals,
                    accepted: false,
                    aborted: true,
                };
            }
            _ => {
                b_a = gamma;
                b_f = f64::INFINITY;
            }
        }
        d = b_a - lo_a;
        ok = ok || (d <= 0.0);
    }

    LineSearchOutcome {
        alpha: alpha_out,
        f_new: fn_out,
        slope_init: d0,
        slope_unit,
        evals,
        accepted: alpha_out > 0.0,
        aborted: false,
    }
}
