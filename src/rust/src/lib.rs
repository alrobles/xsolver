mod abi;
mod helpers;

use std::cell::RefCell;

use helpers::{
    bounds_from_sexp, composite_report_to_sexp, make_group_specs, multistart_report_to_sexp,
    parse_composite_method, parse_criterion, parse_groups, parse_nonconvex, parse_sampling,
    path_report_to_sexp, report_to_sexp, RAnalyticObjective, RCallbackPrecond, RCallbackState,
};
use savvy::{savvy, savvy_init, FunctionSexp, IntegerSexp, OwnedRealSexp, RealSexp, Sexp};
use xsolver_core::{
    minimize_bounded, minimize_composite_gram, minimize_multistart, minimize_newton_cg,
    minimize_newton_cg_multistart, sobol_unit_colmajor, solve_path_gram, BoxBounds,
    DiagonalPreconditioner, FiniteDiffHvp, FiniteDiffKind, FiniteDiffObjective, HvpObjective,
    IdentityPreconditioner, Method, MultistartOptions, PathOptions, SolveReport, SolverOptions,
};

#[savvy_init]
fn init_xsolver(_dll_info: *mut savvy::ffi::DllInfo) -> savvy::Result<()> {
    abi::register();
    Ok(())
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xsolver_minimize_r(
    par: RealSexp,
    lower: RealSexp,
    upper: RealSexp,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    hvp_cb: FunctionSexp,
    has_hvp: bool,
    precond_cb: FunctionSexp,
    has_precond_cb: bool,
    diag_precond: RealSexp,
    method: &str,
    fd_kind: &str,
    grad_tol: f64,
    step_tol: f64,
    step_max: f64,
    max_iter: i32,
    max_evals: i32,
    lbfgs_memory: i32,
    max_cg_iter: i32,
    cg_tol_exp: f64,
    rel_step: f64,
    abs_step: f64,
    inv_hessian_lt: RealSexp,
) -> savvy::Result<Sexp> {
    let x0 = par.as_slice();
    let dim = x0.len();

    let m = match method {
        "auto" => Method::Auto,
        "bfgs_hz" => Method::BfgsHz,
        "lbfgs" => Method::Lbfgs {
            memory: lbfgs_memory.max(1) as usize,
        },
        "lbfgs_b" => Method::LbfgsB {
            memory: lbfgs_memory.max(1) as usize,
        },
        "newton_cg" => Method::NewtonCg,
        "tr_dogleg" => Method::TrustDogleg,
        "tr_sr1" => Method::TrustSr1 {
            memory: lbfgs_memory.max(0) as usize,
        },
        "ucminf" => Method::Ucminf,
        _ => return Err(savvy::Error::new(format!("Unknown method '{method}'"))),
    };

    let fdk = match fd_kind {
        "forward" => FiniteDiffKind::Forward,
        "central" => FiniteDiffKind::Central,
        "richardson" => FiniteDiffKind::Richardson4,
        _ => return Err(savvy::Error::new(format!("Unknown fd_kind '{fd_kind}'"))),
    };

    let init_lt = if inv_hessian_lt.is_empty() {
        None
    } else {
        Some(inv_hessian_lt.as_slice().to_vec())
    };
    let bounds = bounds_from_sexp(&lower, &upper);

    let opts = SolverOptions {
        grad_tol,
        step_tol,
        max_iter: max_iter.max(0) as usize,
        max_evals: max_evals.max(0) as usize,
        step_max,
        lbfgs_memory: lbfgs_memory.max(1) as usize,
        max_cg_iter: max_cg_iter.max(0) as usize,
        cg_tol_exp,
        init_inv_hessian_lt: init_lt,
        ..Default::default()
    };

    let state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        hvp_cb: if has_hvp { Some(hvp_cb) } else { None },
        gram_cb: None,
        precond_cb: if has_precond_cb { Some(precond_cb) } else { None },
        dim,
        err: RefCell::new(None),
    };

    let rep = if m == Method::NewtonCg {
        if has_gr && has_hvp {
            let mut obj = RAnalyticObjective(&state);
            run_ncg(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts)?
        } else if has_gr {
            let mut base = RAnalyticObjective(&state);
            let mut obj = FiniteDiffHvp::new(&mut base);
            run_ncg(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts)?
        } else {
            let mut base =
                FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
            let mut obj = FiniteDiffHvp::with_rel_step(&mut base, 1e-4);
            run_ncg(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts)?
        }
    } else if has_gr {
        let mut obj = RAnalyticObjective(&state);
        minimize_bounded(&mut obj, x0, bounds, m, &opts)
    } else {
        let mut obj =
            FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
        minimize_bounded(&mut obj, x0, bounds, m, &opts)
    };

    if let Some(err) = state.err.into_inner() {
        return Err(err);
    }
    report_to_sexp(rep)
}

fn run_ncg<O: HvpObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    state: &RCallbackState,
    has_precond_cb: bool,
    diag_precond: RealSexp,
    opts: &SolverOptions,
) -> savvy::Result<SolveReport> {
    if has_precond_cb {
        let mut p = RCallbackPrecond(state);
        Ok(minimize_newton_cg(obj, x0, bounds, &mut p, opts))
    } else if !diag_precond.is_empty() {
        let mut p = DiagonalPreconditioner::new(diag_precond.as_slice())
            .map_err(|_| savvy::Error::new("`precond` diagonal entries must be finite and > 0"))?;
        Ok(minimize_newton_cg(obj, x0, bounds, &mut p, opts))
    } else {
        let mut p = IdentityPreconditioner;
        Ok(minimize_newton_cg(obj, x0, bounds, &mut p, opts))
    }
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xsolver_composite_r(
    par: RealSexp,
    lower: RealSexp,
    upper: RealSexp,
    l1_weights: RealSexp,
    l2_weights: RealSexp,
    group_ids: IntegerSexp,
    group_weights: RealSexp,
    family: &str,
    nc_gamma: f64,
    nc_tau: f64,
    lla_steps: i32,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    hvp_cb: FunctionSexp,
    has_hvp: bool,
    gram_cb: FunctionSexp,
    has_gram: bool,
    method: &str,
    fd_kind: &str,
    grad_tol: f64,
    step_tol: f64,
    step_max: f64,
    max_iter: i32,
    max_evals: i32,
    lbfgs_memory: i32,
    cg_switch_threshold: i32,
    anderson_memory: i32,
    eps_init: f64,
    homotopy: bool,
    polish: bool,
    rel_step: f64,
    abs_step: f64,
) -> savvy::Result<Sexp> {
    let x0 = par.as_slice();
    let dim = x0.len();
    let (grp_idx, grp_w) = parse_groups(group_ids.as_slice(), group_weights.as_slice(), dim)?;
    let groups = make_group_specs(&grp_idx, &grp_w);
    let cm = parse_composite_method(
        method,
        lbfgs_memory,
        cg_switch_threshold,
        anderson_memory,
        eps_init,
        homotopy,
        polish,
    )?;
    let nonconvex = parse_nonconvex(family, nc_gamma, nc_tau)?;
    let spec = xsolver_core::CompositePenalty {
        l1_weights: l1_weights.as_slice(),
        l2_weights: l2_weights.as_slice(),
        groups: &groups,
        bounds: bounds_from_sexp(&lower, &upper),
        nonconvex,
    };
    let opts = SolverOptions {
        grad_tol,
        step_tol,
        max_iter: max_iter.max(0) as usize,
        max_evals: max_evals.max(0) as usize,
        step_max,
        lbfgs_memory: lbfgs_memory.max(1) as usize,
        lla_steps: lla_steps.max(1) as usize,
        ..Default::default()
    };
    let state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        hvp_cb: if has_hvp { Some(hvp_cb) } else { None },
        gram_cb: if has_gram { Some(gram_cb) } else { None },
        precond_cb: None,
        dim,
        err: RefCell::new(None),
    };

    let rep = if has_gr && (has_hvp || has_gram) {
        let mut obj = RAnalyticObjective(&state);
        minimize_composite_gram(&mut obj, x0, &spec, cm, &opts)
    } else if has_gr {
        let mut base = RAnalyticObjective(&state);
        let mut obj = FiniteDiffHvp::new(&mut base);
        minimize_composite_gram(&mut obj, x0, &spec, cm, &opts)
    } else {
        let fdk = match fd_kind {
            "forward" => FiniteDiffKind::Forward,
            "central" => FiniteDiffKind::Central,
            "richardson" => FiniteDiffKind::Richardson4,
            _ => return Err(savvy::Error::new(format!("Unknown fd_kind '{fd_kind}'"))),
        };
        let mut base = FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
        let mut obj = FiniteDiffHvp::with_rel_step(&mut base, 1e-4);
        minimize_composite_gram(&mut obj, x0, &spec, cm, &opts)
    };

    if let Some(err) = state.err.into_inner() {
        return Err(err);
    }
    composite_report_to_sexp(rep)
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xsolver_path_r(
    par: RealSexp,
    lower: RealSexp,
    upper: RealSexp,
    unit_l1_weights: RealSexp,
    unit_l2_weights: RealSexp,
    group_ids: IntegerSexp,
    group_weights: RealSexp,
    family: &str,
    nc_gamma: f64,
    nc_tau: f64,
    lla_steps: i32,
    lambdas: RealSexp,
    n_lambda: i32,
    lambda_min_ratio: f64,
    strong_rule: bool,
    criterion: &str,
    ebic_gamma: f64,
    n_obs: i32,
    loglik_scale: f64,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    hvp_cb: FunctionSexp,
    has_hvp: bool,
    gram_cb: FunctionSexp,
    has_gram: bool,
    method: &str,
    fd_kind: &str,
    grad_tol: f64,
    step_tol: f64,
    step_max: f64,
    max_iter: i32,
    max_evals: i32,
    lbfgs_memory: i32,
    cg_switch_threshold: i32,
    anderson_memory: i32,
    eps_init: f64,
    homotopy: bool,
    polish: bool,
    rel_step: f64,
    abs_step: f64,
) -> savvy::Result<Sexp> {
    let x0 = par.as_slice();
    let dim = x0.len();
    let (grp_idx, grp_w) = parse_groups(group_ids.as_slice(), group_weights.as_slice(), dim)?;
    let groups = make_group_specs(&grp_idx, &grp_w);
    let cm = parse_composite_method(
        method,
        lbfgs_memory,
        cg_switch_threshold,
        anderson_memory,
        eps_init,
        homotopy,
        polish,
    )?;
    let nonconvex = parse_nonconvex(family, nc_gamma, nc_tau)?;
    let crit = parse_criterion(criterion, ebic_gamma)?;
    let path_opts = PathOptions {
        n_lambda: n_lambda.max(1) as usize,
        lambda_min_ratio,
        strong_rule,
        criterion: crit,
        n_obs: n_obs.max(1) as usize,
        loglik_scale,
    };
    let opts = SolverOptions {
        grad_tol,
        step_tol,
        max_iter: max_iter.max(0) as usize,
        max_evals: max_evals.max(0) as usize,
        step_max,
        lbfgs_memory: lbfgs_memory.max(1) as usize,
        lla_steps: lla_steps.max(1) as usize,
        ..Default::default()
    };
    let lam_opt = if lambdas.is_empty() {
        None
    } else {
        Some(lambdas.as_slice())
    };
    let state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        hvp_cb: if has_hvp { Some(hvp_cb) } else { None },
        gram_cb: if has_gram { Some(gram_cb) } else { None },
        precond_cb: None,
        dim,
        err: RefCell::new(None),
    };

    let rep = if has_gr && (has_hvp || has_gram) {
        let mut obj = RAnalyticObjective(&state);
        solve_path_gram(
            &mut obj,
            x0,
            unit_l1_weights.as_slice(),
            unit_l2_weights.as_slice(),
            &groups,
            bounds_from_sexp(&lower, &upper),
            nonconvex,
            lam_opt,
            cm,
            &opts,
            &path_opts,
        )
    } else if has_gr {
        let mut base = RAnalyticObjective(&state);
        let mut obj = FiniteDiffHvp::new(&mut base);
        solve_path_gram(
            &mut obj,
            x0,
            unit_l1_weights.as_slice(),
            unit_l2_weights.as_slice(),
            &groups,
            bounds_from_sexp(&lower, &upper),
            nonconvex,
            lam_opt,
            cm,
            &opts,
            &path_opts,
        )
    } else {
        let fdk = match fd_kind {
            "forward" => FiniteDiffKind::Forward,
            "central" => FiniteDiffKind::Central,
            "richardson" => FiniteDiffKind::Richardson4,
            _ => return Err(savvy::Error::new(format!("Unknown fd_kind '{fd_kind}'"))),
        };
        let mut base = FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
        let mut obj = FiniteDiffHvp::with_rel_step(&mut base, 1e-4);
        solve_path_gram(
            &mut obj,
            x0,
            unit_l1_weights.as_slice(),
            unit_l2_weights.as_slice(),
            &groups,
            bounds_from_sexp(&lower, &upper),
            nonconvex,
            lam_opt,
            cm,
            &opts,
            &path_opts,
        )
    };

    if let Some(err) = state.err.into_inner() {
        return Err(err);
    }
    path_report_to_sexp(rep, dim)
}

#[savvy]
fn xsolver_sobol_r(n: i32, dim: i32, seed: f64, skip: i32) -> savvy::Result<Sexp> {
    if n < 0 || dim <= 0 || skip < 1 {
        return Err(savvy::Error::new("`n >= 0`, `dim >= 1`, `skip >= 1` required"));
    }
    if !seed.is_finite() || seed < 0.0 || seed > 9_007_199_254_740_991.0 || seed.fract() != 0.0 {
        return Err(savvy::Error::new("`seed` must be a finite integer in [0, 2^53 - 1]"));
    }
    let n_u = n as usize;
    let d_u = dim as usize;
    let len = n_u
        .checked_mul(d_u)
        .ok_or_else(|| savvy::Error::new("`n * dim` overflows usize"))?;
    let mut buf = vec![0.0; len];
    sobol_unit_colmajor(n_u, d_u, seed as u64, skip as usize, &mut buf)
        .map_err(|st| savvy::Error::new(st.message()))?;
    OwnedRealSexp::try_from_slice(&buf)?.into()
}

#[savvy]
fn xsolver_abi_selftest(
    n_starts: i32,
    n_threads: i32,
    seed: f64,
    test_mode: i32,
) -> savvy::Result<Sexp> {
    if !seed.is_finite() || seed < 0.0 || seed > 9_007_199_254_740_991.0 || seed.fract() != 0.0 {
        return Err(savvy::Error::new("`seed` must be a finite integer in [0, 2^53 - 1]"));
    }
    let r = abi::selftest(
        n_starts.max(1) as usize,
        n_threads.max(1) as usize,
        seed as u64,
        test_mode,
    )?;
    OwnedRealSexp::try_from_slice(&r)?.into()
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xsolver_multistart_r(
    par: RealSexp,
    lower: RealSexp,
    upper: RealSexp,
    sample_lower: RealSexp,
    sample_upper: RealSexp,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    hvp_cb: FunctionSexp,
    has_hvp: bool,
    precond_cb: FunctionSexp,
    has_precond_cb: bool,
    diag_precond: RealSexp,
    method: &str,
    fd_kind: &str,
    grad_tol: f64,
    step_tol: f64,
    step_max: f64,
    max_iter: i32,
    max_evals: i32,
    lbfgs_memory: i32,
    max_cg_iter: i32,
    cg_tol_exp: f64,
    rel_step: f64,
    abs_step: f64,
    inv_hessian_lt: RealSexp,
    n_starts: i32,
    top_k: i32,
    sampling: &str,
    seed: f64,
    sobol_skip: i32,
    sample_radius: f64,
    explore_max_iter: i32,
    explore_max_evals: i32,
    explore_grad_tol: f64,
    pre_dedup_x_tol: f64,
    pre_dedup_f_tol: f64,
    post_dedup_x_tol: f64,
    post_dedup_f_tol: f64,
) -> savvy::Result<Sexp> {
    let x0 = par.as_slice();
    let dim = x0.len();
    let m = match method {
        "auto" => Method::Auto,
        "bfgs_hz" => Method::BfgsHz,
        "lbfgs" => Method::Lbfgs { memory: lbfgs_memory.max(1) as usize },
        "lbfgs_b" => Method::LbfgsB { memory: lbfgs_memory.max(1) as usize },
        "newton_cg" => Method::NewtonCg,
        "tr_dogleg" => Method::TrustDogleg,
        "tr_sr1" => Method::TrustSr1 { memory: lbfgs_memory.max(0) as usize },
        "ucminf" => Method::Ucminf,
        _ => return Err(savvy::Error::new(format!("Unknown method '{method}'"))),
    };
    let fdk = match fd_kind {
        "forward" => FiniteDiffKind::Forward,
        "central" => FiniteDiffKind::Central,
        "richardson" => FiniteDiffKind::Richardson4,
        _ => return Err(savvy::Error::new(format!("Unknown fd_kind '{fd_kind}'"))),
    };
    let samp = parse_sampling(sampling)?;
    if !seed.is_finite() || seed < 0.0 || seed > 9_007_199_254_740_991.0 || seed.fract() != 0.0 {
        return Err(savvy::Error::new("`seed` must be a finite integer in [0, 2^53 - 1]"));
    }
    if n_starts < 1 || top_k < 1 || sobol_skip < 1 || explore_max_iter < 0 || explore_max_evals < 0 {
        return Err(savvy::Error::new(
            "`n_starts >= 1`, `top_k >= 1`, `sobol_skip >= 1`, and non-negative explore budgets required",
        ));
    }
    let bounds = bounds_from_sexp(&lower, &upper);
    let opts = SolverOptions {
        grad_tol,
        step_tol,
        max_iter: max_iter.max(0) as usize,
        max_evals: max_evals.max(0) as usize,
        step_max,
        lbfgs_memory: lbfgs_memory.max(1) as usize,
        max_cg_iter: max_cg_iter.max(0) as usize,
        cg_tol_exp,
        init_inv_hessian_lt: if inv_hessian_lt.is_empty() {
            None
        } else {
            Some(inv_hessian_lt.as_slice().to_vec())
        },
        ..Default::default()
    };
    let ms_opts = MultistartOptions {
        n_starts: n_starts as usize,
        top_k: top_k as usize,
        sampling: samp,
        seed: seed as u64,
        sobol_skip: sobol_skip as usize,
        sample_radius,
        sample_lower: if sample_lower.is_empty() {
            None
        } else {
            Some(sample_lower.as_slice().to_vec())
        },
        sample_upper: if sample_upper.is_empty() {
            None
        } else {
            Some(sample_upper.as_slice().to_vec())
        },
        explore_max_iter: explore_max_iter as usize,
        explore_max_evals: explore_max_evals as usize,
        explore_grad_tol,
        pre_dedup_x_tol,
        pre_dedup_f_tol,
        post_dedup_x_tol,
        post_dedup_f_tol,
        n_threads: 1,
    };
    let state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        hvp_cb: if has_hvp { Some(hvp_cb) } else { None },
        gram_cb: None,
        precond_cb: if has_precond_cb { Some(precond_cb) } else { None },
        dim,
        err: RefCell::new(None),
    };

    let rep = if m == Method::NewtonCg {
        if has_gr && has_hvp {
            let mut obj = RAnalyticObjective(&state);
            run_ncg_ms(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts, &ms_opts)?
        } else if has_gr {
            let mut base = RAnalyticObjective(&state);
            let mut obj = FiniteDiffHvp::new(&mut base);
            run_ncg_ms(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts, &ms_opts)?
        } else {
            let mut base = FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
            let mut obj = FiniteDiffHvp::with_rel_step(&mut base, 1e-4);
            run_ncg_ms(&mut obj, x0, bounds, &state, has_precond_cb, diag_precond, &opts, &ms_opts)?
        }
    } else if has_gr {
        let mut obj = RAnalyticObjective(&state);
        minimize_multistart(&mut obj, x0, bounds, m, &opts, &ms_opts)
    } else {
        let mut obj = FiniteDiffObjective::new(dim, |x| state.call_f(x), fdk, rel_step, abs_step);
        minimize_multistart(&mut obj, x0, bounds, m, &opts, &ms_opts)
    };

    if let Some(err) = state.err.into_inner() {
        return Err(err);
    }
    multistart_report_to_sexp(rep, dim)
}

#[allow(clippy::too_many_arguments)]
fn run_ncg_ms<O: HvpObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    state: &RCallbackState,
    has_precond_cb: bool,
    diag_precond: RealSexp,
    opts: &SolverOptions,
    ms_opts: &MultistartOptions,
) -> savvy::Result<xsolver_core::MultistartReport> {
    if has_precond_cb {
        let mut p = RCallbackPrecond(state);
        Ok(minimize_newton_cg_multistart(obj, x0, bounds, &mut p, opts, ms_opts))
    } else if !diag_precond.is_empty() {
        let mut p = DiagonalPreconditioner::new(diag_precond.as_slice())
            .map_err(|_| savvy::Error::new("`precond` diagonal entries must be finite and > 0"))?;
        Ok(minimize_newton_cg_multistart(obj, x0, bounds, &mut p, opts, ms_opts))
    } else {
        let mut p = IdentityPreconditioner;
        Ok(minimize_newton_cg_multistart(obj, x0, bounds, &mut p, opts, ms_opts))
    }
}
