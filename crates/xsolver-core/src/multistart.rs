use alloc::vec;
use alloc::vec::Vec;

use crate::bounds::{project_box, validate_bounds};
use crate::linalg::inf_norm;
use crate::sampling::{
    lhs_unit_colmajor, map_unit_to_coord, prepare_unit_samples_colmajor, SamplingMethod,
};
use crate::traits::{HvpObjective, Preconditioner, SmoothObjective};
use crate::types::{BoxBounds, Method, SolveReport, SolveStatus, SolverOptions};
use crate::ucminf::{make_error_report, validate_common};
use crate::{minimize_bounded, minimize_newton_cg};

/// Two-stage Sobol/LHS multi-start configuration.
#[derive(Clone, Debug)]
pub struct MultistartOptions {
    pub n_starts: usize,
    pub top_k: usize,
    pub sampling: SamplingMethod,
    pub seed: u64,
    pub unit_samples: Option<Vec<f64>>,
    pub custom_starts: Option<Vec<Vec<f64>>>,
    pub sample_radius: f64,
    pub sample_lower: Option<Vec<f64>>,
    pub sample_upper: Option<Vec<f64>>,
    pub explore_max_iter: usize,
    pub explore_max_evals: usize,
    pub explore_grad_tol: f64,
    pub pre_dedup_x_tol: f64,
    pub pre_dedup_f_tol: f64,
    pub post_dedup_x_tol: f64,
    pub post_dedup_f_tol: f64,
    pub n_threads: usize,
}

impl Default for MultistartOptions {
    fn default() -> Self {
        Self {
            n_starts: 16,
            top_k: 5,
            sampling: SamplingMethod::Auto,
            seed: 0,
            unit_samples: None,
            custom_starts: None,
            sample_radius: 1.0,
            sample_lower: None,
            sample_upper: None,
            explore_max_iter: 40,
            explore_max_evals: 160,
            explore_grad_tol: 1e-3,
            pre_dedup_x_tol: 1e-2,
            pre_dedup_f_tol: 1e-3,
            post_dedup_x_tol: 1e-4,
            post_dedup_f_tol: 1e-6,
            n_threads: 1,
        }
    }
}

/// Summary of a deduplicated local minimum (basin) discovered during multistart.
#[derive(Clone, Debug)]
pub struct BasinReport {
    pub start_index: usize,
    pub x_start: Vec<f64>,
    pub report: SolveReport,
    pub is_stationary: bool,
    pub multiplicity: usize,
}

/// Full report returned by `minimize_multistart*`.
#[derive(Clone, Debug)]
pub struct MultistartReport {
    pub best: SolveReport,
    pub basins: Vec<BasinReport>,
    pub starts: Vec<Vec<f64>>,
    pub total_f_evals: usize,
    pub total_g_evals: usize,
    pub total_hvp_evals: usize,
    pub n_starts: usize,
    pub n_explored: usize,
    pub n_polished: usize,
    pub n_threads_used: usize,
    pub sampling_used: SamplingMethod,
    pub status: SolveStatus,
}

pub fn make_multistart_error(
    x0: &[f64],
    status: SolveStatus,
    sampling_used: SamplingMethod,
    n_starts: usize,
    n_threads_used: usize,
) -> MultistartReport {
    MultistartReport {
        best: make_error_report(x0, status),
        basins: Vec::new(),
        starts: Vec::new(),
        total_f_evals: 0,
        total_g_evals: 0,
        total_hvp_evals: 0,
        n_starts,
        n_explored: 0,
        n_polished: 0,
        n_threads_used,
        sampling_used,
        status,
    }
}

#[inline]
fn dist_inf(a: &[f64], b: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let d = libm::fabs(ai - bi);
        if d.is_nan() {
            return f64::NAN;
        }
        if d > m {
            m = d;
        }
    }
    m
}

#[inline]
fn rel_x_dist(a: &[f64], b: &[f64]) -> f64 {
    dist_inf(a, b) / (1.0 + inf_norm(a).max(inf_norm(b)))
}

#[inline]
fn rel_f_dist(fa: f64, fb: f64) -> f64 {
    libm::fabs(fa - fb) / (1.0 + libm::fabs(fa).max(libm::fabs(fb)))
}

#[inline]
fn is_stationary_report(rep: &SolveReport, grad_tol: f64) -> bool {
    if !rep.f.is_finite() {
        return false;
    }
    match rep.status {
        SolveStatus::ConvergedGradient => true,
        SolveStatus::ConvergedStep => rep.grad_inf_norm <= (100.0 * grad_tol).max(1e-4),
        _ => false,
    }
}

fn resolve_eff_bounds(
    dim: usize,
    bounds: Option<BoxBounds<'_>>,
    ms_opts: &MultistartOptions,
) -> Result<Vec<(f64, f64)>, SolveStatus> {
    if let Some(ref sl) = ms_opts.sample_lower {
        if sl.len() != dim || sl.iter().any(|v| v.is_nan()) {
            return Err(SolveStatus::InvalidInput(-3));
        }
    }
    if let Some(ref su) = ms_opts.sample_upper {
        if su.len() != dim || su.iter().any(|v| v.is_nan()) {
            return Err(SolveStatus::InvalidInput(-3));
        }
    }
    let mut out = Vec::with_capacity(dim);
    for j in 0..dim {
        let b_lo = bounds.map_or(f64::NEG_INFINITY, |b| b.lower[j]);
        let b_hi = bounds.map_or(f64::INFINITY, |b| b.upper[j]);
        let s_lo = ms_opts
            .sample_lower
            .as_ref()
            .map_or(f64::NEG_INFINITY, |v| v[j]);
        let s_hi = ms_opts
            .sample_upper
            .as_ref()
            .map_or(f64::INFINITY, |v| v[j]);
        let eff_lo = b_lo.max(s_lo);
        let eff_hi = b_hi.min(s_hi);
        if eff_lo > eff_hi || eff_lo == f64::INFINITY || eff_hi == f64::NEG_INFINITY {
            return Err(SolveStatus::InvalidInput(-3));
        }
        out.push((eff_lo, eff_hi));
    }
    Ok(out)
}

pub fn validate_multistart_inputs(
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
) -> Result<(), SolveStatus> {
    let dim = x0.len();
    if let Some(st) = validate_common(dim, x0, solver_opts) {
        return Err(st);
    }
    if !x0.iter().all(|v| v.is_finite()) {
        return Err(SolveStatus::InvalidInput(-7));
    }
    if let Some(st) = validate_bounds(dim, bounds) {
        return Err(st);
    }
    let bounded = bounds.is_some_and(|b| b.has_any_finite());
    if bounded && !matches!(method, Method::Auto | Method::LbfgsB { .. } | Method::NewtonCg) {
        return Err(SolveStatus::InvalidInput(-3));
    }
    if let Some(ref ilt) = solver_opts.init_inv_hessian_lt {
        let req = dim.saturating_mul(dim + 1) / 2;
        if ilt.len() != req || ilt.iter().any(|v| !v.is_finite()) {
            return Err(SolveStatus::InvalidInput(-7));
        }
    }
    if let Some(ref cands) = ms_opts.custom_starts {
        if ms_opts.top_k == 0 {
            return Err(SolveStatus::InvalidInput(-6));
        }
        for c in cands {
            if c.len() != dim {
                return Err(SolveStatus::InvalidInput(-3));
            }
            if !c.iter().all(|v| v.is_finite()) {
                return Err(SolveStatus::InvalidInput(-7));
            }
        }
    } else if ms_opts.n_starts == 0 || ms_opts.top_k == 0 {
        return Err(SolveStatus::InvalidInput(-6));
    }
    if !ms_opts.sample_radius.is_finite() || ms_opts.sample_radius <= 0.0 {
        return Err(SolveStatus::InvalidInput(-5));
    }
    if ms_opts.explore_max_iter > 0
        && (!ms_opts.explore_grad_tol.is_finite() || ms_opts.explore_grad_tol <= 0.0)
    {
        return Err(SolveStatus::InvalidInput(-5));
    }
    let dedup_tols = [
        ms_opts.pre_dedup_x_tol,
        ms_opts.pre_dedup_f_tol,
        ms_opts.post_dedup_x_tol,
        ms_opts.post_dedup_f_tol,
    ];
    if dedup_tols.iter().any(|&t| !t.is_finite() || t < 0.0) {
        return Err(SolveStatus::InvalidInput(-5));
    }
    let _ = resolve_eff_bounds(dim, bounds, ms_opts)?;
    Ok(())
}

/// Generate deterministic starting points: `starts[0] = P_{[l,u]}(x0)` and
/// `starts[1..n_starts]` from Sobol (or stratified LHS).
pub fn generate_starts(
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    ms_opts: &MultistartOptions,
) -> Result<(Vec<Vec<f64>>, SamplingMethod), SolveStatus> {
    let dim = x0.len();
    if dim == 0 {
        return Err(SolveStatus::InvalidInput(-2));
    }
    if !ms_opts.sample_radius.is_finite() || ms_opts.sample_radius <= 0.0 {
        return Err(SolveStatus::InvalidInput(-5));
    }
    let eff = resolve_eff_bounds(dim, bounds, ms_opts)?;
    let mut x0_proj = x0.to_vec();
    if let Some(b) = bounds {
        project_box(&mut x0_proj, b);
    }

    if let Some(ref cands) = ms_opts.custom_starts {
        let mut starts = Vec::with_capacity(1 + cands.len());
        starts.push(x0_proj);
        for c in cands {
            if c.len() != dim {
                return Err(SolveStatus::InvalidInput(-3));
            }
            let mut pt = c.clone();
            if let Some(b) = bounds {
                project_box(&mut pt, b);
            }
            starts.push(pt);
        }
        return Ok((starts, SamplingMethod::Custom));
    }

    if ms_opts.n_starts == 0 {
        return Err(SolveStatus::InvalidInput(-6));
    }

    let mut free_coords = Vec::new();
    for (j, &(lo, hi)) in eff.iter().enumerate() {
        if lo < hi {
            free_coords.push(j);
        }
    }

    let mut starts = Vec::with_capacity(ms_opts.n_starts);
    starts.push(x0_proj.clone());
    let n_sample = ms_opts.n_starts - 1;
    let default_sampling = match ms_opts.sampling {
        SamplingMethod::Lhs => SamplingMethod::Lhs,
        SamplingMethod::Custom => SamplingMethod::Custom,
        SamplingMethod::Auto | SamplingMethod::Sobol => SamplingMethod::Sobol,
    };
    if n_sample == 0 {
        return Ok((starts, default_sampling));
    }

    if free_coords.is_empty() {
        let mut fixed_pt = x0_proj;
        for (j, &(lo, _)) in eff.iter().enumerate() {
            fixed_pt[j] = lo;
        }
        for _ in 0..n_sample {
            starts.push(fixed_pt.clone());
        }
        return Ok((starts, default_sampling));
    }

    let (chosen, use_external) = if ms_opts.unit_samples.is_some() {
        let c = if ms_opts.sampling == SamplingMethod::Custom {
            SamplingMethod::Custom
        } else {
            SamplingMethod::Sobol
        };
        (c, true)
    } else {
        match ms_opts.sampling {
            SamplingMethod::Auto | SamplingMethod::Lhs => (SamplingMethod::Lhs, false),
            SamplingMethod::Sobol | SamplingMethod::Custom => {
                return Err(SolveStatus::InvalidInput(-8));
            }
        }
    };

    let d_free = free_coords.len();
    let Some(unit_len) = n_sample.checked_mul(d_free) else {
        return Err(SolveStatus::InvalidInput(-3));
    };
    let mut unit = vec![0.0; unit_len];
    if use_external {
        let u_raw = ms_opts.unit_samples.as_ref().unwrap();
        if u_raw.len() == n_sample * d_free {
            unit.copy_from_slice(u_raw);
        } else if u_raw.len() == n_sample * dim {
            for (col, &j) in free_coords.iter().enumerate() {
                unit[col * n_sample..(col + 1) * n_sample]
                    .copy_from_slice(&u_raw[j * n_sample..(j + 1) * n_sample]);
            }
        } else {
            return Err(SolveStatus::InvalidInput(-3));
        }
        prepare_unit_samples_colmajor(&mut unit, n_sample, d_free, ms_opts.seed)?;
    } else {
        lhs_unit_colmajor(n_sample, d_free, ms_opts.seed, &mut unit)?;
    }

    for s in 0..n_sample {
        let mut pt = x0_proj.clone();
        for (j, &(lo, hi)) in eff.iter().enumerate() {
            if lo == hi {
                pt[j] = lo;
            }
        }
        for (col, &j) in free_coords.iter().enumerate() {
            let u = unit[col * n_sample + s];
            let (lo, hi) = eff[j];
            pt[j] = map_unit_to_coord(u, x0_proj[j], lo, hi, ms_opts.sample_radius);
        }
        if let Some(b) = bounds {
            project_box(&mut pt, b);
        }
        starts.push(pt);
    }

    Ok((starts, chosen))
}

fn is_fatal_status(st: SolveStatus) -> bool {
    matches!(st, SolveStatus::CallbackAborted)
        || matches!(st, SolveStatus::InvalidInput(c) if c != -7)
}

/// Core two-stage exploration + deduplication + polishing engine.
///
/// `run_batch(jobs, opts, is_direct_x0_stage)` receives `(start_index, x_init)` pairs
/// and returns `(start_index, SolveReport)` pairs.
pub fn minimize_multistart_batch<R>(
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
    n_threads_used: usize,
    mut run_batch: R,
) -> MultistartReport
where
    R: FnMut(&[(usize, &[f64])], &SolverOptions, bool) -> Vec<(usize, SolveReport)>,
{
    let fallback_sampling = if ms_opts.custom_starts.is_some() {
        SamplingMethod::Custom
    } else if ms_opts.unit_samples.is_some() {
        SamplingMethod::Sobol
    } else {
        SamplingMethod::Lhs
    };
    if let Err(st) = validate_multistart_inputs(x0, bounds, method, solver_opts, ms_opts) {
        return make_multistart_error(x0, st, fallback_sampling, ms_opts.n_starts, n_threads_used);
    }

    let (starts, sampling_used) = match generate_starts(x0, bounds, ms_opts) {
        Ok(v) => v,
        Err(st) => {
            return make_multistart_error(
                x0,
                st,
                fallback_sampling,
                ms_opts.n_starts,
                n_threads_used,
            )
        }
    };

    let n_starts = starts.len();
    let mut total_f_evals = 0usize;
    let mut total_g_evals = 0usize;
    let mut total_hvp_evals = 0usize;

    let mut polish_opts = solver_opts.clone();
    polish_opts.init_inv_hessian_lt = None;

    // Direct polish when single start or exploration disabled.
    if n_starts == 1 || ms_opts.explore_max_iter == 0 {
        let jobs: Vec<(usize, &[f64])> = starts
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.as_slice()))
            .collect();
        let mut results = run_batch(&jobs, solver_opts, true);
        results.sort_by_key(|(idx, _)| *idx);
        for (_, r) in &results {
            total_f_evals = total_f_evals.saturating_add(r.f_evals);
            total_g_evals = total_g_evals.saturating_add(r.g_evals);
            total_hvp_evals = total_hvp_evals.saturating_add(r.hvp_evals);
            if is_fatal_status(r.status) {
                let mut err = make_multistart_error(
                    x0,
                    r.status,
                    sampling_used,
                    n_starts,
                    n_threads_used,
                );
                err.starts = starts;
                err.total_f_evals = total_f_evals;
                err.total_g_evals = total_g_evals;
                err.total_hvp_evals = total_hvp_evals;
                return err;
            }
        }
        let results: Vec<(usize, SolveReport, usize)> = results
            .into_iter()
            .map(|(i, r)| (i, r, 1usize))
            .collect();
        return finalize_basins(
            x0,
            starts,
            results,
            solver_opts,
            ms_opts,
            sampling_used,
            0,
            n_starts,
            n_threads_used,
            total_f_evals,
            total_g_evals,
            total_hvp_evals,
        );
    }

    // Stage 1: short exploration across all starts.
    let mut explore_opts = solver_opts.clone();
    explore_opts.max_iter = ms_opts.explore_max_iter.min(solver_opts.max_iter).max(1);
    explore_opts.max_evals = ms_opts.explore_max_evals.max(1).min(solver_opts.max_evals);
    explore_opts.grad_tol = ms_opts.explore_grad_tol.max(solver_opts.grad_tol);

    let jobs1: Vec<(usize, &[f64])> = starts
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.as_slice()))
        .collect();
    let mut stage1 = run_batch(&jobs1, &explore_opts, true);
    stage1.sort_by_key(|(idx, _)| *idx);
    if stage1.len() != n_starts || stage1.iter().enumerate().any(|(i, (idx, _))| i != *idx) {
        return make_multistart_error(
            x0,
            SolveStatus::InvalidInput(-9),
            sampling_used,
            n_starts,
            n_threads_used,
        );
    }

    for (_, r) in &stage1 {
        total_f_evals = total_f_evals.saturating_add(r.f_evals);
        total_g_evals = total_g_evals.saturating_add(r.g_evals);
        total_hvp_evals = total_hvp_evals.saturating_add(r.hvp_evals);
        if is_fatal_status(r.status) {
            let mut err = make_multistart_error(
                x0,
                r.status,
                sampling_used,
                n_starts,
                n_threads_used,
            );
            err.starts = starts;
            err.n_explored = stage1.len();
            err.total_f_evals = total_f_evals;
            err.total_g_evals = total_g_evals;
            err.total_hvp_evals = total_hvp_evals;
            return err;
        }
    }

    let mut viable: Vec<(usize, &SolveReport)> = stage1
        .iter()
        .filter(|(_, r)| r.status != SolveStatus::InvalidInput(-7) && r.f.is_finite())
        .map(|(idx, r)| (*idx, r))
        .collect();

    if viable.is_empty() {
        let mut err = make_multistart_error(
            x0,
            SolveStatus::InvalidInput(-7),
            sampling_used,
            n_starts,
            n_threads_used,
        );
        err.starts = starts;
        err.n_explored = stage1.len();
        err.total_f_evals = total_f_evals;
        err.total_g_evals = total_g_evals;
        err.total_hvp_evals = total_hvp_evals;
        return err;
    }

    viable.sort_by(|(ia, ra), (ib, rb)| ra.f.total_cmp(&rb.f).then_with(|| ia.cmp(ib)));

    let mut promoted: Vec<usize> = Vec::new();
    let mut stage1_mult = vec![1usize; n_starts];
    for &(idx, r) in &viable {
        if let Some(&kept_idx) = promoted.iter().find(|&&k_idx| {
            let rk = &stage1[k_idx].1;
            rel_x_dist(&r.x, &rk.x) <= ms_opts.pre_dedup_x_tol
                && rel_f_dist(r.f, rk.f) <= ms_opts.pre_dedup_f_tol
        }) {
            stage1_mult[kept_idx] += 1;
        } else if promoted.len() < ms_opts.top_k {
            promoted.push(idx);
        }
    }

    // Always include x0 baseline (index 0) if viable so multistart never regresses vs single-start.
    if stage1[0].1.status != SolveStatus::InvalidInput(-7)
        && stage1[0].1.f.is_finite()
        && !promoted.contains(&0)
    {
        // Index 0 was already counted in the Stage-1 cluster it merged into.
        stage1_mult[0] = 0;
        promoted.push(0);
    }
    promoted.sort_unstable();

    // Stage 2: polish promoted starts to full tolerance.
    let bounded = bounds.is_some_and(|b| b.has_any_finite());
    let mut jobs2: Vec<(usize, &[f64])> = Vec::new();
    let mut polished: Vec<(usize, SolveReport, usize)> = Vec::with_capacity(promoted.len());

    for &idx in &promoted {
        let r1 = &stage1[idx].1;
        let already_done = !bounded
            && r1.status == SolveStatus::ConvergedGradient
            && r1.grad_inf_norm <= solver_opts.grad_tol;
        if already_done {
            polished.push((idx, r1.clone(), stage1_mult[idx]));
        } else {
            jobs2.push((idx, r1.x.as_slice()));
        }
    }

    let n_polished_runs = jobs2.len();
    if !jobs2.is_empty() {
        let mut stage2 = run_batch(&jobs2, &polish_opts, false);
        stage2.sort_by_key(|(idx, _)| *idx);
        for (idx, mut r2) in stage2 {
            total_f_evals = total_f_evals.saturating_add(r2.f_evals);
            total_g_evals = total_g_evals.saturating_add(r2.g_evals);
            total_hvp_evals = total_hvp_evals.saturating_add(r2.hvp_evals);
            if is_fatal_status(r2.status) {
                let mut err = make_multistart_error(
                    x0,
                    r2.status,
                    sampling_used,
                    n_starts,
                    n_threads_used,
                );
                err.starts = starts;
                err.n_explored = stage1.len();
                err.n_polished = n_polished_runs;
                err.total_f_evals = total_f_evals;
                err.total_g_evals = total_g_evals;
                err.total_hvp_evals = total_hvp_evals;
                return err;
            }
            let r1 = &stage1[idx].1;
            r2.iterations = r2.iterations.saturating_add(r1.iterations);
            r2.f_evals = r2.f_evals.saturating_add(r1.f_evals);
            r2.g_evals = r2.g_evals.saturating_add(r1.g_evals);
            r2.hvp_evals = r2.hvp_evals.saturating_add(r1.hvp_evals);
            polished.push((idx, r2, stage1_mult[idx]));
        }
    }

    finalize_basins(
        x0,
        starts,
        polished,
        solver_opts,
        ms_opts,
        sampling_used,
        stage1.len(),
        n_polished_runs,
        n_threads_used,
        total_f_evals,
        total_g_evals,
        total_hvp_evals,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_basins(
    x0: &[f64],
    starts: Vec<Vec<f64>>,
    polished: Vec<(usize, SolveReport, usize)>,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
    sampling_used: SamplingMethod,
    n_explored: usize,
    n_polished: usize,
    n_threads_used: usize,
    total_f_evals: usize,
    total_g_evals: usize,
    total_hvp_evals: usize,
) -> MultistartReport {
    let n_starts = starts.len();
    let mut finite_runs: Vec<(usize, SolveReport, bool, usize)> = polished
        .into_iter()
        .filter(|(_, r, _)| r.status != SolveStatus::InvalidInput(-7) && r.f.is_finite())
        .map(|(idx, r, mult)| {
            let stat = is_stationary_report(&r, solver_opts.grad_tol);
            (idx, r, stat, mult)
        })
        .collect();

    if finite_runs.is_empty() {
        let mut err = make_multistart_error(
            x0,
            SolveStatus::InvalidInput(-7),
            sampling_used,
            n_starts,
            n_threads_used,
        );
        err.starts = starts;
        err.n_explored = n_explored;
        err.n_polished = n_polished;
        err.total_f_evals = total_f_evals;
        err.total_g_evals = total_g_evals;
        err.total_hvp_evals = total_hvp_evals;
        return err;
    }

    finite_runs.sort_by(|(ia, ra, sa, _), (ib, rb, sb, _)| {
        sb.cmp(sa)
            .then_with(|| ra.f.total_cmp(&rb.f))
            .then_with(|| ia.cmp(ib))
    });

    let mut basins: Vec<BasinReport> = Vec::new();
    for (idx, rep, is_stat, mult) in finite_runs {
        if let Some(existing) = basins.iter_mut().find(|b| {
            rel_x_dist(&rep.x, &b.report.x) <= ms_opts.post_dedup_x_tol
                && rel_f_dist(rep.f, b.report.f) <= ms_opts.post_dedup_f_tol
        }) {
            existing.multiplicity = existing.multiplicity.saturating_add(mult);
        } else {
            basins.push(BasinReport {
                start_index: idx,
                x_start: starts[idx].clone(),
                report: rep,
                is_stationary: is_stat,
                multiplicity: mult,
            });
        }
    }

    let best = basins[0].report.clone();
    let status = best.status;
    MultistartReport {
        best,
        basins,
        starts,
        total_f_evals,
        total_g_evals,
        total_hvp_evals,
        n_starts,
        n_explored,
        n_polished,
        n_threads_used,
        sampling_used,
        status,
    }
}

/// Sequential two-stage Sobol/LHS multi-start for any `SmoothObjective`.
pub fn minimize_multistart<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
) -> MultistartReport {
    minimize_multistart_batch(x0, bounds, method, solver_opts, ms_opts, 1, |jobs, opts, is_s1| {
        let mut out = Vec::with_capacity(jobs.len());
        let mut no_invh_opts = opts.clone();
        no_invh_opts.init_inv_hessian_lt = None;
        for &(idx, x_init) in jobs {
            let run_opts = if is_s1 && idx == 0 { opts } else { &no_invh_opts };
            let prev = obj.eval_counts();
            let mut rep = minimize_bounded(obj, x_init, bounds, method, run_opts);
            if let (Some((pf, pg)), Some((af, ag))) = (prev, obj.eval_counts()) {
                rep.f_evals = af.saturating_sub(pf);
                rep.g_evals = ag.saturating_sub(pg);
            }
            out.push((idx, rep));
        }
        out
    })
}

/// Sequential two-stage Sobol/LHS multi-start for matrix-free `HvpObjective` + `Preconditioner`.
pub fn minimize_newton_cg_multistart<O: HvpObjective + ?Sized, P: Preconditioner + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    precond: &mut P,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
) -> MultistartReport {
    minimize_multistart_batch(
        x0,
        bounds,
        Method::NewtonCg,
        solver_opts,
        ms_opts,
        1,
        |jobs, opts, _is_s1| {
            let mut out = Vec::with_capacity(jobs.len());
            for &(idx, x_init) in jobs {
                let prev = obj.eval_counts();
                let mut rep = minimize_newton_cg(obj, x_init, bounds, precond, opts);
                if let (Some((pf, pg)), Some((af, ag))) = (prev, obj.eval_counts()) {
                    rep.f_evals = af.saturating_sub(pf);
                    rep.g_evals = ag.saturating_sub(pg);
                }
                out.push((idx, rep));
            }
            out
        },
    )
}
