use alloc::vec::Vec;

/// Error returned by objective or gradient callbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalError {
    NonFinite,
    DomainError,
    Aborted,
}

/// Finite-difference stencil when analytic gradients are unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiniteDiffKind {
    Forward,
    Central,
    Richardson4,
}

/// Smooth unconstrained or box-constrained optimization algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Auto,
    BfgsHz,
    Lbfgs { memory: usize },
    LbfgsB { memory: usize },
    NewtonCg,
    TrustDogleg,
    TrustSr1 { memory: usize },
    Ucminf,
}

/// Composite / regularized optimization algorithm (Phase 3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompositeMethod {
    ProxNewton { cg_switch_threshold: usize },
    FistaBb { anderson_memory: usize },
    OwlQn { memory: usize },
    TmpnOrthant { memory: usize },
    PseudoHuber { eps_init: f64, homotopy: bool, polish: bool },
}

/// Summary returned by [`crate::minimize_composite`] and [`crate::minimize_composite_gram`].
#[derive(Clone, Debug)]
pub struct CompositeReport {
    pub x: Vec<f64>,
    pub f_total: f64,
    pub f_smooth: f64,
    pub penalty_value: f64,
    pub grad_smooth: Vec<f64>,
    pub kkt_residual: f64,
    pub nnz: usize,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub status: SolveStatus,
}
/// Optional componentwise box bounds `lower[j] <= x[j] <= upper[j]`.
#[derive(Clone, Copy, Debug)]
pub struct BoxBounds<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
}

impl<'a> BoxBounds<'a> {
    #[inline]
    pub fn has_any_finite(&self) -> bool {
        self.lower
            .iter()
            .zip(self.upper.iter())
            .any(|(&l, &u)| l.is_finite() || u.is_finite())
    }
}

/// Termination status of [`crate::minimize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    ConvergedGradient,
    ConvergedStep,
    MaxEvaluations,
    LineSearchStalled,
    MaxIterations,
    InvalidInput(i32),
    CallbackAborted,
}

impl SolveStatus {
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            Self::ConvergedGradient => 1,
            Self::ConvergedStep => 2,
            Self::MaxEvaluations => 3,
            Self::LineSearchStalled => 4,
            Self::MaxIterations => 5,
            Self::InvalidInput(c) => c,
            Self::CallbackAborted => -9,
        }
    }

    #[inline]
    pub fn is_converged(self) -> bool {
        matches!(self, Self::ConvergedGradient | Self::ConvergedStep)
    }

    #[inline]
    pub fn message(self) -> &'static str {
        match self {
            Self::ConvergedGradient => "Converged by gradient infinity-norm tolerance (grad_tol).",
            Self::ConvergedStep => "Converged by relative step tolerance (step_tol).",
            Self::MaxEvaluations => "Stopped by function evaluation budget (max_evals).",
            Self::LineSearchStalled => "Stopped by line-search or trust-region stall.",
            Self::MaxIterations => "Stopped by iteration limit (max_iter).",
            Self::InvalidInput(-2) => "Invalid input: parameter vector length must be >= 1.",
            Self::InvalidInput(-3) => "Invalid input: invalid parameter bounds or dimensions.",
            Self::InvalidInput(-4) => "Invalid input: step_max must be finite and > 0.",
            Self::InvalidInput(-5) => "Invalid input: invalid tolerances or Wolfe parameters.",
            Self::InvalidInput(-6) => "Invalid input: max_iter and max_evals must be > 0.",
            Self::InvalidInput(-7) => "Invalid input: initial point or inverse Hessian invalid.",
            Self::InvalidInput(-8) => "Invalid input: dimension exceeds max_dense_dim for dense solver.",
            Self::InvalidInput(_) => "Invalid solver input or configuration.",
            Self::CallbackAborted => "Aborted by objective/gradient callback.",
        }
    }
}

/// Configuration options for [`crate::minimize`].
#[derive(Clone, Debug)]
pub struct SolverOptions {
    pub grad_tol: f64,
    pub step_tol: f64,
    pub max_iter: usize,
    pub max_evals: usize,
    pub step_max: f64,
    pub lbfgs_memory: usize,
    pub wolfe_c1: f64,
    pub wolfe_c2: f64,
    pub approx_wolfe_eps: f64,
    pub max_dense_dim: usize,
    pub max_cg_iter: usize,
    pub cg_tol_exp: f64,
    pub lla_steps: usize,
    pub init_inv_hessian_lt: Option<Vec<f64>>,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            grad_tol: 1e-6,
            step_tol: 1e-12,
            max_iter: 500,
            max_evals: 2000,
            step_max: 10.0,
            lbfgs_memory: 10,
            wolfe_c1: 1e-4,
            wolfe_c2: 0.9,
            approx_wolfe_eps: 1e-6,
            max_dense_dim: 2048,
            max_cg_iter: 0,
            cg_tol_exp: 0.5,
            lla_steps: 4,
            init_inv_hessian_lt: None,
        }
    }
}

/// Summary returned by [`crate::minimize`], [`crate::minimize_bounded`], and [`crate::minimize_newton_cg`].
#[derive(Clone, Debug)]
pub struct SolveReport {
    pub x: Vec<f64>,
    pub f: f64,
    pub grad: Vec<f64>,
    pub grad_inf_norm: f64,
    pub grad_l2_norm: f64,
    pub last_step_norm: f64,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub n_active_bounds: usize,
    pub status: SolveStatus,
    pub cond_est: f64,
    pub inv_hessian_lt: Option<Vec<f64>>,
}
