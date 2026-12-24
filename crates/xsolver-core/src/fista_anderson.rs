//! FISTA with Barzilai-Borwein spectral step, adaptive gradient-angle restart,
//! MFISTA monotonic objective guard, and safeguarded Type-II Anderson acceleration.

use crate::bounds::project_box;
use crate::linalg::{cholesky_in_place, cholesky_solve_in_place, dot, nrm2};
use crate::penalty::ConvexPenaltyView;
use crate::traits::SmoothObjective;
use crate::types::{CompositeReport, EvalError, SolveStatus, SolverOptions};
use crate::ucminf::resolve_eval_counts;
use alloc::vec;
use alloc::vec::Vec;

struct AndersonBuffer {
    m: usize,
    n: usize,
    x_hist: Vec<Vec<f64>>,
    r_hist: Vec<Vec<f64>>,
    head: usize,
    count: usize,
    gram: Vec<f64>,
    rhs: Vec<f64>,
}

impl AndersonBuffer {
    fn new(n: usize, m: usize) -> Self {
        let cap = m.clamp(1, 10);
        Self {
            m: cap,
            n,
            x_hist: (0..cap).map(|_| vec![0.0; n]).collect(),
            r_hist: (0..cap).map(|_| vec![0.0; n]).collect(),
            head: 0,
            count: 0,
            gram: vec![0.0; cap * cap],
            rhs: vec![0.0; cap],
        }
    }

    fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    fn push(&mut self, x: &[f64], r: &[f64]) {
        self.x_hist[self.head].copy_from_slice(x);
        self.r_hist[self.head].copy_from_slice(r);
        self.head = (self.head + 1) % self.m;
        if self.count < self.m {
            self.count += 1;
        }
    }

    /// Form safeguarded Type-II Anderson candidate `out = g(x_k) - sum_j gamma_j * (dX_j + dR_j)`.
    fn propose(&mut self, x_cur: &[f64], r_cur: &[f64], g_cur: &[f64], out: &mut [f64]) -> bool {
        if self.count < 2 {
            return false;
        }
        let k = self.count - 1;
        // Build dR and dX on the fly from ring buffer (oldest -> newest)
        let idx_at = |pos: usize| -> usize {
            (self.head + self.m - self.count + pos) % self.m
        };
        let mut trace = 0.0_f64;
        for a in 0..k {
            let ia0 = idx_at(a);
            let ia1 = idx_at(a + 1);
            let mut rhs_a = 0.0_f64;
            for i in 0..self.n {
                let dra = self.r_hist[ia1][i] - self.r_hist[ia0][i];
                rhs_a += dra * r_cur[i];
            }
            self.rhs[a] = rhs_a;
            for b in 0..=a {
                let ib0 = idx_at(b);
                let ib1 = idx_at(b + 1);
                let mut g_ab = 0.0_f64;
                for i in 0..self.n {
                    let dra = self.r_hist[ia1][i] - self.r_hist[ia0][i];
                    let drb = self.r_hist[ib1][i] - self.r_hist[ib0][i];
                    g_ab += dra * drb;
                }
                self.gram[a * k + b] = g_ab;
                self.gram[b * k + a] = g_ab;
                if a == b {
                    trace += g_ab;
                }
            }
        }
        let damp = 1e-10 * (trace / (k as f64)).max(1e-30);
        for a in 0..k {
            self.gram[a * k + a] += damp;
        }

        let mut chol = self.gram[..k * k].to_vec();
        if !cholesky_in_place(&mut chol, k) {
            return false;
        }
        let mut gamma = self.rhs[..k].to_vec();
        cholesky_solve_in_place(&chol, k, &mut gamma);
        let gn2 = dot(&gamma, &gamma);
        if !gn2.is_finite() || gn2 > 1e6 {
            return false;
        }

        out.copy_from_slice(g_cur);
        for (a, &ga) in gamma.iter().enumerate().take(k) {
            let ia0 = idx_at(a);
            let ia1 = idx_at(a + 1);
            for i in 0..self.n {
                let dx = self.x_hist[ia1][i] - self.x_hist[ia0][i];
                let dr = self.r_hist[ia1][i] - self.r_hist[ia0][i];
                out[i] -= ga * (dx + dr);
            }
        }
        let _ = x_cur;
        out.iter().all(|v| v.is_finite())
    }
}

pub fn make_composite_error(x0: &[f64], status: SolveStatus) -> CompositeReport {
    CompositeReport {
        x: x0.to_vec(),
        f_total: f64::NAN,
        f_smooth: f64::NAN,
        penalty_value: f64::NAN,
        grad_smooth: vec![f64::NAN; x0.len()],
        kkt_residual: f64::NAN,
        nnz: 0,
        iterations: 0,
        f_evals: 0,
        g_evals: 0,
        hvp_evals: 0,
        status,
    }
}

pub fn solve_fista_bb<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    pen: &ConvexPenaltyView<'_>,
    anderson_memory: usize,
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
    let mut iters = 0usize;

    let mut y = x.clone();
    let mut g_y = g.clone();
    let mut f_y = f_smooth;
    let mut t_nesterov = 1.0_f64;
    let mut lip = 1.0_f64;

    let mut z = vec![0.0; n];
    let mut g_z = vec![0.0; n];
    let mut x_prev = x.clone();
    let mut g_prev = g.clone();
    let mut r_aa = vec![0.0; n];
    let mut x_aa = vec![0.0; n];
    let mut g_aa = vec![0.0; n];
    let mut v_buf = vec![0.0; n];

    let mut aa = if anderson_memory >= 2 {
        Some(AndersonBuffer::new(n, anderson_memory))
    } else {
        None
    };
    let mut aa_rejects = 0usize;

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

            let mut accepted = false;
            let mut fz_smooth = f_y;
            let mut fz_pen = pen_val;
            let mut step = 1.0 / lip.max(1e-12);

            for _ls in 0..30 {
                if evals >= opts.max_evals {
                    break;
                }
                for i in 0..n {
                    v_buf[i] = y[i] - step * g_y[i];
                }
                pen.eval_prox(&v_buf, step, &mut z);

                evals += 1;
                match obj.eval_fg(&z, &mut g_z) {
                    Ok(fv) if fv.is_finite() && g_z.iter().all(|gv| gv.is_finite()) => {
                        let mut dz_g = 0.0_f64;
                        let mut dz2 = 0.0_f64;
                        for i in 0..n {
                            let d = z[i] - y[i];
                            dz_g += g_y[i] * d;
                            dz2 += d * d;
                        }
                        if dz2 <= 1e-30 {
                            fz_smooth = fv;
                            fz_pen = pen.eval_nonsmooth(&z);
                            accepted = true;
                            break;
                        }
                        let quad = f_y + dz_g + 0.5 * dz2 / step;
                        if fv <= quad + 1e-12 * (1.0 + libm::fabs(f_y)) {
                            fz_smooth = fv;
                            fz_pen = pen.eval_nonsmooth(&z);
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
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
                            hvp_evals: 0,
                            status: SolveStatus::CallbackAborted,
                        };
                    }
                    _ => {
                        step *= 0.25;
                    }
                }
            }

            if !accepted {
                // Retry once from x without momentum if momentum y stalled
                if y.as_slice() != x.as_slice() || t_nesterov > 1.0 {
                    y.copy_from_slice(&x);
                    g_y.copy_from_slice(&g);
                    f_y = f_smooth;
                    t_nesterov = 1.0;
                    lip = (lip * 2.0).min(1e12);
                    continue;
                }
                break SolveStatus::LineSearchStalled;
            }

            let fz_total = fz_smooth + fz_pen;

            // Optional safeguarded Type-II Anderson candidate
            let mut used_aa = false;
            if let Some(ref mut buf) = aa {
                for i in 0..n {
                    r_aa[i] = z[i] - y[i];
                }
                buf.push(&y, &r_aa);
                if evals < opts.max_evals && buf.propose(&y, &r_aa, &z, &mut x_aa) {
                    if let Some(b) = pen.bounds {
                        project_box(&mut x_aa, b);
                    }
                    evals += 1;
                    match obj.eval_fg(&x_aa, &mut g_aa) {
                        Ok(faa_sm) if faa_sm.is_finite() && g_aa.iter().all(|gv| gv.is_finite()) => {
                            let faa_pen = pen.eval_nonsmooth(&x_aa);
                            let faa_tot = faa_sm + faa_pen;
                            if faa_tot <= fz_total && faa_tot <= f_total {
                                z.copy_from_slice(&x_aa);
                                g_z.copy_from_slice(&g_aa);
                                fz_smooth = faa_sm;
                                fz_pen = faa_pen;
                                used_aa = true;
                                aa_rejects = 0;
                            } else {
                                aa_rejects += 1;
                                if aa_rejects >= 3 {
                                    buf.clear();
                                    aa_rejects = 0;
                                }
                            }
                        }
                        Err(EvalError::Aborted) => break SolveStatus::CallbackAborted,
                        _ => {}
                    }
                }
            }

            let fz_final = fz_smooth + fz_pen;
            // MFISTA monotone guard + O'Donoghue-Candes gradient-angle restart
            let mut angle = 0.0_f64;
            let mut step_norm2 = 0.0_f64;
            for i in 0..n {
                let d_yz = y[i] - z[i];
                let d_zx = z[i] - x[i];
                angle += d_yz * d_zx;
                step_norm2 += d_zx * d_zx;
            }
            let step_norm = libm::sqrt(step_norm2);

            if fz_final > f_total && (y.as_slice() != x.as_slice() || t_nesterov > 1.0) {
                // Monotonic guard: reject uphill momentum jump, reset t = 1
                t_nesterov = 1.0;
                y.copy_from_slice(&x);
                g_y.copy_from_slice(&g);
                f_y = f_smooth;
                lip = (1.5 / step).clamp(1e-8, 1e12);
                if let Some(ref mut buf) = aa {
                    buf.clear();
                }
                continue;
            }

            // Update 1-step BB Lipschitz estimate from (z - x, g_z - g)
            let mut sy = 0.0_f64;
            let mut ss = 0.0_f64;
            for i in 0..n {
                let si = z[i] - x[i];
                let yi = g_z[i] - g[i];
                sy += si * yi;
                ss += si * si;
            }
            if sy > 1e-12 * ss && ss > 1e-30 {
                lip = (sy / ss).clamp(1e-8, 1e12);
            } else {
                lip = (1.0 / step).clamp(1e-8, 1e12);
            }

            x_prev.copy_from_slice(&x);
            g_prev.copy_from_slice(&g);
            x.copy_from_slice(&z);
            g.copy_from_slice(&g_z);
            f_smooth = fz_smooth;
            pen_val = fz_pen;
            f_total = fz_final;

            kkt = pen.kkt_residual_inf(&x, &g, opts.grad_tol);
            if kkt.is_nan() {
                break SolveStatus::InvalidInput(-7);
            }
            if kkt <= opts.grad_tol {
                break SolveStatus::ConvergedGradient;
            }
            let nmx = nrm2(&x);
            if step_norm <= opts.step_tol * (opts.step_tol + nmx) {
                break SolveStatus::ConvergedStep;
            }

            if used_aa || angle > 0.0 {
                t_nesterov = 1.0;
                y.copy_from_slice(&x);
                g_y.copy_from_slice(&g);
                f_y = f_smooth;
            } else {
                let t_next = 0.5 * (1.0 + libm::sqrt(1.0 + 4.0 * t_nesterov * t_nesterov));
                let beta = (t_nesterov - 1.0) / t_next;
                for i in 0..n {
                    y[i] = x[i] + beta * (x[i] - x_prev[i]);
                }
                if let Some(b) = pen.bounds {
                    project_box(&mut y, b);
                }
                t_nesterov = t_next;
                if evals < opts.max_evals {
                    evals += 1;
                    match obj.eval_fg(&y, &mut g_y) {
                        Ok(fy) if fy.is_finite() && g_y.iter().all(|gv| gv.is_finite()) => {
                            f_y = fy;
                        }
                        Err(EvalError::Aborted) => break SolveStatus::CallbackAborted,
                        _ => {
                            t_nesterov = 1.0;
                            y.copy_from_slice(&x);
                            g_y.copy_from_slice(&g);
                            f_y = f_smooth;
                        }
                    }
                }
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
