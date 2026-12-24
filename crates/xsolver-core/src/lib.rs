#![no_std]
#![forbid(unsafe_code)]
//! Clean-room MIT numerical optimization core (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).

extern crate alloc;

pub mod bfgs_hz;
pub mod bounds;
pub mod fista_anderson;
pub mod lbfgs;
pub mod lbfgs_b;
pub mod linalg;
pub mod linesearch;
pub mod multistart;
pub mod newton_cg;
pub mod orthant_smooth;
pub mod path;
pub mod penalty;
pub mod prox_newton;
pub mod sampling;
pub mod tr_dogleg;
pub mod tr_sr1;
pub mod traits;
pub mod types;
pub mod ucminf;

pub use multistart::{
    generate_starts, minimize_multistart, minimize_multistart_batch, minimize_newton_cg_multistart,
    validate_multistart_inputs, BasinReport, MultistartOptions, MultistartReport,
};
pub use orthant_smooth::minimize_composite_gram;
pub use path::{solve_path, solve_path_gram, xs_lambda_max, PathCriterion, PathOptions, PathReport, PathStep};
pub use penalty::{CompositePenalty, GroupSpec, NonconvexFamily};
pub use sampling::{
    is_primitive_gf2, lhs_unit_colmajor, map_unit_to_coord, normal_icdf, sobol_unit_colmajor,
    SamplingMethod, SplitMix64, MAX_SOBOL_DIM, SOBOL_JOE_KUO_64,
};
pub use traits::{
    ActiveGramObjective, DiagonalPreconditioner, FiniteDiffHvp, FiniteDiffObjective,
    FnFgObjective, FnGramObjective, FnHvpObjective, FnPreconditioner, HvpObjective,
    IdentityPreconditioner, Preconditioner, ProxPenalty, SmoothObjective,
};
pub use types::{
    BoxBounds, CompositeMethod, CompositeReport, EvalError, FiniteDiffKind, Method, SolveReport,
    SolveStatus, SolverOptions,
};

/// Minimize a smooth unconstrained objective `obj` starting from `x0`.
pub fn minimize<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    method: Method,
    opts: &SolverOptions,
) -> SolveReport {
    match method {
        Method::Auto => {
            if x0.len() <= 128 {
                bfgs_hz::solve_bfgs_hz(obj, x0, opts)
            } else {
                lbfgs::solve_lbfgs(obj, x0, opts.lbfgs_memory, opts)
            }
        }
        Method::BfgsHz => bfgs_hz::solve_bfgs_hz(obj, x0, opts),
        Method::Lbfgs { memory } => lbfgs::solve_lbfgs(obj, x0, memory, opts),
        Method::LbfgsB { memory } => lbfgs_b::solve_lbfgs_b(obj, x0, None, memory, opts),
        Method::NewtonCg => {
            let mut fd_hvp = FiniteDiffHvp::new(obj);
            let mut eye = IdentityPreconditioner;
            newton_cg::solve_newton_cg(&mut fd_hvp, x0, None, &mut eye, opts)
        }
        Method::TrustDogleg => tr_dogleg::solve_trust_dogleg(obj, x0, opts),
        Method::TrustSr1 { memory } => tr_sr1::solve_trust_sr1(obj, x0, memory, opts),
        Method::Ucminf => ucminf::solve_ucminf(obj, x0, opts),
    }
}

/// Minimize a smooth objective with optional box bounds `lower <= x <= upper`.
pub fn minimize_bounded<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    opts: &SolverOptions,
) -> SolveReport {
    let bounded = bounds.is_some_and(|b| b.has_any_finite());
    if !bounded {
        if let Some(st) = bounds::validate_bounds(obj.dim(), bounds) {
            return ucminf::make_error_report(x0, st);
        }
        return minimize(obj, x0, method, opts);
    }
    match method {
        Method::Auto => lbfgs_b::solve_lbfgs_b(obj, x0, bounds, opts.lbfgs_memory, opts),
        Method::LbfgsB { memory } => lbfgs_b::solve_lbfgs_b(obj, x0, bounds, memory, opts),
        Method::NewtonCg => {
            let mut fd_hvp = FiniteDiffHvp::new(obj);
            let mut eye = IdentityPreconditioner;
            newton_cg::solve_newton_cg(&mut fd_hvp, x0, bounds, &mut eye, opts)
        }
        _ => ucminf::make_error_report(x0, SolveStatus::InvalidInput(-3)),
    }
}

/// Minimize using matrix-free second-order `HvpObjective` and `Preconditioner` (`Method::NewtonCg`).
pub fn minimize_newton_cg<O: HvpObjective + ?Sized, P: Preconditioner + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    precond: &mut P,
    opts: &SolverOptions,
) -> SolveReport {
    newton_cg::solve_newton_cg(obj, x0, bounds, precond, opts)
}

/// Minimize a composite/regularized objective using any `SmoothObjective`
/// (using `FiniteDiffHvp` when `CompositeMethod::ProxNewton` is selected).
pub fn minimize_composite<O: SmoothObjective + ?Sized>(
    obj: &mut O,
    x0: &[f64],
    spec: &CompositePenalty<'_>,
    method: CompositeMethod,
    opts: &SolverOptions,
) -> CompositeReport {
    let mut fd_hvp = FiniteDiffHvp::new(obj);
    minimize_composite_gram(&mut fd_hvp, x0, spec, method, opts)
}
