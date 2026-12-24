#' Control Parameters for `xsolver()`
#'
#' @param grad_tol Infinity-norm gradient (or box KKT) tolerance (default `1e-6`).
#' @param step_tol Relative step-size tolerance (default `1e-12`).
#' @param step_max Maximum initial step / trust-region radius (default `10.0`).
#' @param max_iter Maximum outer iterations (default `500L`).
#' @param max_evals Maximum function/gradient evaluations (default `2000L`).
#' @param lbfgs_memory History size for `method = "lbfgs"` / `"lbfgs_b"` / `"tr_sr1"` (default `10L`).
#' @param max_cg_iter Maximum inner CG iterations per `newton_cg` step (`0L` = automatic).
#' @param cg_tol_exp Eisenstat-Walker forcing exponent in `(0, 1]` for `newton_cg` (default `0.5`).
#' @param grad Finite-difference stencil when `gr = NULL`: `"forward"` (default),
#'   `"central"`, or `"richardson"`.
#' @param gradstep Two-element numeric vector `c(rel_step, abs_step)` for
#'   finite differences (default `c(1e-6, 1e-8)`).
#' @param invhessian.lt Optional packed lower-triangular initial inverse Hessian
#'   for `method = "ucminf"` or `"bfgs_hz"`.
#' @return A list of class `"xsolver_control"`.
#' @export
#' @examples
#' ctrl <- xsolver_control(grad_tol = 1e-8, lbfgs_memory = 12L)
#' ctrl$grad_tol
xsolver_control <- function(
    grad_tol = 1e-6,
    step_tol = 1e-12,
    step_max = 10.0,
    max_iter = 500L,
    max_evals = 2000L,
    lbfgs_memory = 10L,
    max_cg_iter = 0L,
    cg_tol_exp = 0.5,
    grad = c("forward", "central", "richardson"),
    gradstep = c(1e-6, 1e-8),
    invhessian.lt = NULL) {
  grad <- match.arg(grad)
  stopifnot(
    length(gradstep) == 2L, all(is.finite(gradstep)), all(gradstep > 0),
    is.numeric(grad_tol), length(grad_tol) == 1L, is.finite(grad_tol), grad_tol > 0,
    is.numeric(step_tol), length(step_tol) == 1L, is.finite(step_tol), step_tol > 0,
    is.numeric(step_max), length(step_max) == 1L, is.finite(step_max), step_max > 0,
    is.numeric(max_iter), length(max_iter) == 1L, is.finite(max_iter),
    max_iter >= 1, max_iter <= .Machine$integer.max,
    is.numeric(max_evals), length(max_evals) == 1L, is.finite(max_evals),
    max_evals >= 1, max_evals <= .Machine$integer.max,
    is.numeric(lbfgs_memory), length(lbfgs_memory) == 1L, is.finite(lbfgs_memory),
    lbfgs_memory >= 0, lbfgs_memory <= .Machine$integer.max,
    is.numeric(max_cg_iter), length(max_cg_iter) == 1L, is.finite(max_cg_iter),
    max_cg_iter >= 0, max_cg_iter <= .Machine$integer.max,
    is.numeric(cg_tol_exp), length(cg_tol_exp) == 1L, is.finite(cg_tol_exp),
    cg_tol_exp > 0, cg_tol_exp <= 1
  )
  structure(
    list(
      grad_tol = as.double(grad_tol),
      step_tol = as.double(step_tol),
      step_max = as.double(step_max),
      max_iter = as.integer(max_iter),
      max_evals = as.integer(max_evals),
      lbfgs_memory = as.integer(lbfgs_memory),
      max_cg_iter = as.integer(max_cg_iter),
      cg_tol_exp = as.double(cg_tol_exp),
      grad = grad,
      gradstep = as.double(gradstep),
      invhessian.lt = invhessian.lt
    ),
    class = "xsolver_control"
  )
}

#' Clean-Room Rust Unconstrained & Box-Constrained Nonlinear Optimizer
#'
#' Minimizes a smooth objective using Hager-Zhang Approximate-Wolfe BFGS
#' (`"bfgs_hz"`), `O(mn)` ring-buffer L-BFGS (`"lbfgs"`), Bertsekas Two-Metric
#' Projected L-BFGS (`"lbfgs_b"`), matrix-free preconditioned Steihaug-Toint
#' Newton-CG (`"newton_cg"`), Powell Dogleg trust-region (`"tr_dogleg"`),
#' Steihaug-CG SR1/L-SR1 trust-region (`"tr_sr1"`), or classic `UCMINF`
#' reference mode (`"ucminf"`). Accepts R closures, compiled `xgrad` kernels
#' (`xgrad::xg_compile()`), and `lkj::cvine_factor()` preconditioners.
#'
#' @param par Numeric vector of initial parameter values.
#' @param fn Objective function `function(x, ...)`, or an `"xg_f"` compiled
#'   kernel from `xgrad::xg_compile()`.
#' @param gr Optional analytic gradient `function(x, ...)`.
#' @param ... Additional arguments passed to `fn`, `gr`, and `hvp` (or `data`
#'   matrix/vector when `fn` is an `"xg_f"` kernel).
#' @param method Optimization method: `"auto"` (default: `"bfgs_hz"` for unconstrained
#'   `n <= 128`, `"lbfgs"` for unconstrained `n > 128`, `"lbfgs_b"` when box bounds
#'   are active), `"bfgs_hz"`, `"lbfgs"`, `"lbfgs_b"`, `"newton_cg"`, `"tr_dogleg"`,
#'   `"tr_sr1"`, or `"ucminf"`.
#' @param lower,upper Optional numeric lower/upper box bounds (recycled if length 1).
#' @param hvp Optional Hessian-vector product `function(x, v, ...)` for `method = "newton_cg"`.
#'   When `fn` is an `"xg_f"` kernel and `hvp = NULL`, `xgrad::xg_hvp()` is wired automatically.
#' @param precond Optional preconditioner for `method = "newton_cg"`: a positive numeric
#'   diagonal vector, a `function(r)` returning `M^{-1} r`, or an `"lkj_cvine_factor"`
#'   object from `lkj::cvine_factor()`.
#' @param control Optional [xsolver_control()] list or named list of overrides.
#' @param hessian Logical; if `TRUE` and `invhessian_lt` is available (`"bfgs_hz"`
#'   or `"ucminf"`), unpacks `invhessian` (and `hessian` via `solve()`).
#' @return An S3 object of class `"xsolver_result"`.
#' @export
#' @examples
#' rosen_f <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
#' rosen_g <- function(x) c(-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2),
#'                          200 * (x[2] - x[1]^2))
#' res <- xsolver(c(-1.2, 1.0), rosen_f, rosen_g, method = "bfgs_hz")
#' res$par
xsolver <- function(
    par,
    fn,
    gr = NULL,
    ...,
    method = c("auto", "bfgs_hz", "lbfgs", "lbfgs_b", "newton_cg", "tr_dogleg", "tr_sr1", "ucminf"),
    lower = -Inf,
    upper = Inf,
    hvp = NULL,
    precond = NULL,
    control = list(),
    hessian = FALSE) {
  method <- match.arg(method)
  con <- if (inherits(control, "xsolver_control")) {
    control
  } else {
    defaults <- unclass(xsolver_control())
    if (length(control)) {
      unknown <- setdiff(names(control), names(defaults))
      if (length(unknown)) {
        stop("Unknown control parameter(s): ", paste(unknown, collapse = ", "), call. = FALSE)
      }
      defaults[names(control)] <- control
    }
    do.call(xsolver_control, defaults)
  }

  nm <- names(par)
  x0 <- as.double(par)
  n <- length(x0)

  if (is.null(lower)) lower <- -Inf
  if (is.null(upper)) upper <- Inf

  recycle_bound <- function(b, label) {
    bv <- as.double(b)
    if (length(bv) == 1L) bv <- rep(bv, n)
    if (length(bv) != n || anyNA(bv)) {
      stop("`", label, "` must be length 1 or length(par) with no NA/NaN.", call. = FALSE)
    }
    bv
  }
  lo <- recycle_bound(lower, "lower")
  up <- recycle_bound(upper, "upper")
  if (any(lo > up) || any(lo == Inf) || any(up == -Inf)) {
    stop("Invalid box bounds: require lower <= upper, lower < Inf, upper > -Inf.", call. = FALSE)
  }
  has_bounds <- any(is.finite(lo)) || any(is.finite(up))

  if (method == "auto") {
    method <- if (!is.null(hvp) || !is.null(precond)) {
      "newton_cg"
    } else if (has_bounds) {
      "lbfgs_b"
    } else if (n <= 128L) {
      "bfgs_hz"
    } else {
      "lbfgs"
    }
  } else if (method != "newton_cg" && (!is.null(hvp) || !is.null(precond))) {
    warning("`hvp` and `precond` are only used when `method = \"newton_cg\"`.", call. = FALSE)
  }
  if (method %in% c("lbfgs", "lbfgs_b") && con$lbfgs_memory < 1L) {
    stop("`lbfgs_memory` must be >= 1 for `lbfgs` and `lbfgs_b`.", call. = FALSE)
  }

  has_hvp <- FALSE
  hvp_wrap <- function(x, v) numeric(n)

  if (inherits(fn, "xg_f")) {
    if (!requireNamespace("xgrad", quietly = TRUE)) {
      stop("Package `xgrad` is required when `fn` is an `xg_f` kernel.", call. = FALSE)
    }
    dots <- list(...)
    x_data <- if (length(dots)) dots[[1L]] else numeric(0)
    if (is.data.frame(x_data)) x_data <- as.matrix(x_data)
    is_single <- is.null(dim(x_data)) && length(x_data) <= fn$n_vars
    if (!is_single && (is.null(dim(x_data)) || length(dim(x_data)) != 2L)) {
      stop("Multi-row `x` data for `xg_f` must be a 2D matrix or data.frame.", call. = FALSE)
    }
    fn_wrap <- function(x) sum(xgrad::xg_eval(fn, x, x_data))
    gr_wrap <- function(x) {
      if (is_single) {
        xgrad::xg_grad(fn, x, x_data)
      } else {
        colSums(xgrad::xg_jacobian(fn, x, x_data))
      }
    }
    has_gr <- TRUE
    if (method == "newton_cg" && is.null(hvp)) {
      if (is_single) {
        has_hvp <- TRUE
        hvp_wrap <- function(x, v) as.numeric(xgrad::xg_hvp(fn, x, x_data, v_theta = v)$hvp_theta)
      } else {
        has_hvp <- TRUE
        nr <- nrow(x_data)
        hvp_wrap <- function(x, v) {
          acc <- numeric(n)
          for (row_i in seq_len(nr)) {
            row_v <- as.numeric(x_data[row_i, , drop = TRUE])
            acc <- acc + as.numeric(xgrad::xg_hvp(fn, x, row_v, v_theta = v)$hvp_theta)
          }
          acc
        }
      }
    }
  } else {
    if (!is.function(fn)) stop("`fn` must be a function or `xg_f` kernel.", call. = FALSE)
    fn_wrap <- function(x) fn(x, ...)
    has_gr <- !is.null(gr)
    gr_wrap <- if (!has_gr) fn_wrap else function(x) gr(x, ...)
  }

  if (!is.null(hvp)) {
    if (!is.function(hvp)) stop("`hvp` must be a function(x, v, ...).", call. = FALSE)
    has_hvp <- TRUE
    hvp_wrap <- function(x, v) hvp(x, v, ...)
  }

  has_precond_cb <- FALSE
  precond_wrap <- function(r) r
  diag_precond <- numeric(0)
  if (!is.null(precond)) {
    if (inherits(precond, "lkj_cvine_factor")) {
      if (!requireNamespace("lkj", quietly = TRUE)) {
        stop("Package `lkj` is required for `lkj_cvine_factor` preconditioners.", call. = FALSE)
      }
      if (!is.null(precond$dim) && precond$dim != n) {
        stop("`lkj_cvine_factor` dimension does not match length(par).", call. = FALSE)
      }
      has_precond_cb <- TRUE
      precond_wrap <- function(r) lkj::cvine_solve(precond, r)
    } else if (is.function(precond)) {
      has_precond_cb <- TRUE
      precond_wrap <- function(r) precond(r)
    } else if (is.numeric(precond)) {
      dp <- as.double(precond)
      if (length(dp) != n || any(!is.finite(dp)) || any(dp <= 0)) {
        stop("Numeric `precond` must be a positive finite vector of length(par).", call. = FALSE)
      }
      diag_precond <- dp
    } else {
      stop("Unsupported `precond` type.", call. = FALSE)
    }
  }

  invh_arg <- if (is.null(con$invhessian.lt)) numeric(0) else as.double(con$invhessian.lt)

  res <- xsolver_minimize_r(
    par = x0,
    lower = if (has_bounds) lo else numeric(0),
    upper = if (has_bounds) up else numeric(0),
    fn_cb = fn_wrap,
    gr_cb = gr_wrap,
    has_gr = has_gr,
    hvp_cb = hvp_wrap,
    has_hvp = has_hvp,
    precond_cb = precond_wrap,
    has_precond_cb = has_precond_cb,
    diag_precond = diag_precond,
    method = method,
    fd_kind = con$grad,
    grad_tol = con$grad_tol,
    step_tol = con$step_tol,
    step_max = con$step_max,
    max_iter = con$max_iter,
    max_evals = con$max_evals,
    lbfgs_memory = con$lbfgs_memory,
    max_cg_iter = con$max_cg_iter,
    cg_tol_exp = con$cg_tol_exp,
    rel_step = con$gradstep[1L],
    abs_step = con$gradstep[2L],
    inv_hessian_lt = invh_arg
  )

  if (!is.null(nm) && length(res$par) == length(nm)) {
    names(res$par) <- nm
    names(res$grad) <- nm
  }
  res$method <- method

  if (isTRUE(hessian) && !is.null(res$invhessian_lt)) {
    cov_m <- matrix(0, n, n)
    cov_m[lower.tri(cov_m, diag = TRUE)] <- res$invhessian_lt
    cov_m[upper.tri(cov_m)] <- t(cov_m)[upper.tri(cov_m)]
    if (!is.null(nm)) rownames(cov_m) <- colnames(cov_m) <- nm
    res$invhessian <- cov_m
    res$hessian <- tryCatch(solve(cov_m), error = function(e) NULL)
  }

  structure(res, class = "xsolver_result")
}

#' @export
print.xsolver_result <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat(sprintf("<xsolver_result method=%s convergence=%d>\n", x$method, x$convergence))
  cat("  Message:", x$message, "\n")
  cat("  Minimum:", format(x$value, digits = digits),
      "| |grad|_inf:", format(x$grad_inf_norm, digits = digits),
      "| evals:", x$f_evals, "\n")
  invisible(x)
}
