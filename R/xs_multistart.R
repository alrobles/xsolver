#' Two-Stage Sobol / LHS Multi-Start Global Nonlinear Optimizer
#'
#' Explores `n_starts` deterministic low-discrepancy starting points (Joe & Kuo
#' Sobol sequences via [sobol::sobol_points()] up to `d = 21,201`, stratified
#' LHS via `sampling = "lhs"`, or user-supplied designs via `starts` such as
#' `sobol::sobol_design()`), deduplicates Stage-1 basins, guarantees inclusion
#' of the `par` baseline, and polishes the top-`top_k` basins to full tolerance.
#'
#' @param par Initial parameter vector (always included as start `#1`).
#' @param fn Objective `function(x, ...)` or compiled `xgrad` `"xg_f"` kernel.
#' @param gr Optional analytic gradient `function(x, ...)`.
#' @param ... Additional arguments forwarded to `fn`, `gr`, and `hvp`.
#' @param method Smooth solver method (see [xsolver()]).
#' @param lower,upper Optional box bounds.
#' @param hvp,precond Optional HVP and preconditioner for `method = "newton_cg"`.
#' @param control Optional [xsolver_control()] list or named overrides.
#' @param n_starts Total starting points including `par` (default `16L`; ignored
#'   when `starts` is supplied).
#' @param top_k Number of deduplicated Stage-1 basins to polish (default `5L`).
#' @param sampling `"auto"` (uses `sobol::sobol_points()`), `"sobol"`, or `"lhs"`.
#' @param seed Non-negative integer seed for digital shift / LHS permutation.
#' @param sobol_skip Starting Sobol index passed to [sobol::sobol_points()]
#'   (`>= 0L`, default `1L`).
#' @param starts Optional numeric `matrix` or `data.frame` of custom candidate
#'   starting points (each row has length `length(par)`), e.g. from
#'   `sobol::sobol_design()`. `par` is always prepended as start `#1`.
#' @param sample_radius Scale factor for unbounded / half-bounded sampling.
#' @param sample_lower,sample_upper Optional sampling bounds intersected with `lower`/`upper`.
#' @param explore_max_iter,explore_max_evals,explore_grad_tol Stage-1 exploration budget.
#' @param pre_dedup_x_tol,pre_dedup_f_tol Stage-1 basin deduplication tolerances.
#' @param post_dedup_x_tol,post_dedup_f_tol Stage-2 basin deduplication tolerances.
#' @return An S3 object of class `c("xsolver_multistart", "xsolver_result")`.
#' @importFrom sobol sobol_points
#' @export
#' @examples
#' him <- function(x) (x[1]^2 + x[2] - 11)^2 + (x[1] + x[2]^2 - 7)^2
#' res <- xs_multistart(c(0, 0), him, n_starts = 16L, top_k = 6L, seed = 11)
#' res$basins
xs_multistart <- function(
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
    n_starts = 16L,
    top_k = 5L,
    sampling = c("auto", "sobol", "lhs"),
    seed = 0,
    sobol_skip = 1L,
    starts = NULL,
    sample_radius = 1.0,
    sample_lower = NULL,
    sample_upper = NULL,
    explore_max_iter = 40L,
    explore_max_evals = 160L,
    explore_grad_tol = 1e-3,
    pre_dedup_x_tol = 1e-2,
    pre_dedup_f_tol = 1e-3,
    post_dedup_x_tol = 1e-4,
    post_dedup_f_tol = 1e-6) {
  method <- match.arg(method)
  sampling <- match.arg(sampling)
  stopifnot(
    is.numeric(n_starts), length(n_starts) == 1L, is.finite(n_starts), n_starts >= 1,
    is.numeric(top_k), length(top_k) == 1L, is.finite(top_k), top_k >= 1,
    is.numeric(seed), length(seed) == 1L, is.finite(seed), seed >= 0,
    seed == trunc(seed), seed <= 9007199254740991,
    is.numeric(sobol_skip), length(sobol_skip) == 1L, is.finite(sobol_skip),
    sobol_skip >= 0, sobol_skip == trunc(sobol_skip), sobol_skip <= 9007199254740991,
    is.numeric(sample_radius), length(sample_radius) == 1L, is.finite(sample_radius), sample_radius > 0,
    is.numeric(explore_max_iter), length(explore_max_iter) == 1L, is.finite(explore_max_iter), explore_max_iter >= 0,
    is.numeric(explore_max_evals), length(explore_max_evals) == 1L, is.finite(explore_max_evals), explore_max_evals >= 0,
    is.numeric(explore_grad_tol), length(explore_grad_tol) == 1L, is.finite(explore_grad_tol), explore_grad_tol > 0,
    is.numeric(pre_dedup_x_tol), length(pre_dedup_x_tol) == 1L, is.finite(pre_dedup_x_tol), pre_dedup_x_tol >= 0,
    is.numeric(pre_dedup_f_tol), length(pre_dedup_f_tol) == 1L, is.finite(pre_dedup_f_tol), pre_dedup_f_tol >= 0,
    is.numeric(post_dedup_x_tol), length(post_dedup_x_tol) == 1L, is.finite(post_dedup_x_tol), post_dedup_x_tol >= 0,
    is.numeric(post_dedup_f_tol), length(post_dedup_f_tol) == 1L, is.finite(post_dedup_f_tol), post_dedup_f_tol >= 0
  )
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
  recycle_bound <- function(b, label, allow_na = FALSE) {
    bv <- as.double(b)
    if (length(bv) == 1L) bv <- rep(bv, n)
    if (length(bv) != n || (!allow_na && anyNA(bv)) || any(is.nan(bv))) {
      stop("`", label, "` must be length 1 or length(par) with no NaN.", call. = FALSE)
    }
    bv
  }
  lo <- recycle_bound(lower, "lower")
  up <- recycle_bound(upper, "upper")
  if (any(lo > up) || any(lo == Inf) || any(up == -Inf)) {
    stop("Invalid box bounds: require lower <= upper, lower < Inf, upper > -Inf.", call. = FALSE)
  }
  has_bounds <- any(is.finite(lo)) || any(is.finite(up))

  slo <- if (is.null(sample_lower)) numeric(0) else recycle_bound(sample_lower, "sample_lower")
  sup <- if (is.null(sample_upper)) numeric(0) else recycle_bound(sample_upper, "sample_upper")
  eff_lo <- pmax(lo, if (length(slo)) slo else -Inf)
  eff_hi <- pmin(up, if (length(sup)) sup else Inf)
  if (any(eff_lo > eff_hi) || any(eff_lo == Inf) || any(eff_hi == -Inf)) {
    stop("Invalid effective sampling bounds.", call. = FALSE)
  }
  d_free <- sum(eff_lo < eff_hi)

  custom_starts_flat <- numeric(0)
  unit_samples_flat <- numeric(0)
  if (!is.null(starts)) {
    starts_mat <- if (is.data.frame(starts)) as.matrix(starts) else starts
    if (!is.matrix(starts_mat) || !is.numeric(starts_mat) || ncol(starts_mat) != n || any(!is.finite(starts_mat))) {
      stop("`starts` must be a finite numeric matrix or data.frame with ncol(starts) == length(par).", call. = FALSE)
    }
    if (!is.null(nm) && !is.null(colnames(starts_mat)) && setequal(colnames(starts_mat), nm)) {
      starts_mat <- starts_mat[, nm, drop = FALSE]
    }
    custom_starts_flat <- if (nrow(starts_mat) > 0L) as.double(t(starts_mat)) else numeric(0)
    sampling_ffi <- "custom"
    n_starts_ffi <- as.integer(1L + nrow(starts_mat))
  } else {
    n_starts_ffi <- as.integer(n_starts)
    n_sample <- n_starts_ffi - 1L
    if (sampling %in% c("auto", "sobol")) {
      sampling_ffi <- "sobol"
      if (n_sample > 0L && d_free > 0L) {
        u_mat <- sobol::sobol_points(n = n_sample, dim = d_free, skip = as.double(sobol_skip))
        unit_samples_flat <- as.double(u_mat)
      }
    } else {
      sampling_ffi <- "lhs"
    }
  }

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
      if (is_single) xgrad::xg_grad(fn, x, x_data) else colSums(xgrad::xg_jacobian(fn, x, x_data))
    }
    has_gr <- TRUE
    if (method == "newton_cg" && is.null(hvp)) {
      has_hvp <- TRUE
      hvp_wrap <- if (is_single) {
        function(x, v) as.numeric(xgrad::xg_hvp(fn, x, x_data, v_theta = v)$hvp_theta)
      } else {
        nr <- nrow(x_data)
        function(x, v) {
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

  raw <- xsolver_multistart_r(
    par = x0,
    lower = if (has_bounds) lo else numeric(0),
    upper = if (has_bounds) up else numeric(0),
    sample_lower = slo,
    sample_upper = sup,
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
    inv_hessian_lt = invh_arg,
    n_starts = n_starts_ffi,
    top_k = as.integer(top_k),
    sampling = sampling_ffi,
    seed = as.double(seed),
    unit_samples = unit_samples_flat,
    custom_starts = custom_starts_flat,
    sample_radius = as.double(sample_radius),
    explore_max_iter = as.integer(explore_max_iter),
    explore_max_evals = as.integer(explore_max_evals),
    explore_grad_tol = as.double(explore_grad_tol),
    pre_dedup_x_tol = as.double(pre_dedup_x_tol),
    pre_dedup_f_tol = as.double(pre_dedup_f_tol),
    post_dedup_x_tol = as.double(post_dedup_x_tol),
    post_dedup_f_tol = as.double(post_dedup_f_tol)
  )

  nb <- length(raw$basin_value)
  ns <- raw$n_starts
  ns_mat <- if (n > 0L) length(raw$start_pars_flat) %/% n else 0L
  basins_df <- data.frame(
    rank = seq_len(nb),
    start_index = raw$basin_start_index,
    value = raw$basin_value,
    grad_inf_norm = raw$basin_grad_inf_norm,
    stationary = as.logical(raw$basin_stationary),
    convergence = raw$basin_convergence,
    multiplicity = raw$basin_multiplicity,
    f_evals = raw$basin_f_evals,
    iterations = raw$basin_iterations,
    stringsAsFactors = FALSE
  )
  basin_pars <- matrix(raw$basin_pars_flat, nrow = n, ncol = nb)
  start_pars <- matrix(raw$start_pars_flat, nrow = n, ncol = ns_mat)
  if (!is.null(nm)) {
    if (length(raw$par) == length(nm)) {
      names(raw$par) <- nm
      names(raw$grad) <- nm
    }
    rownames(basin_pars) <- nm
    rownames(start_pars) <- nm
  }

  out <- list(
    par = raw$par,
    value = raw$value,
    grad = raw$grad,
    grad_inf_norm = raw$grad_inf_norm,
    convergence = raw$convergence,
    message = raw$message,
    method = method,
    f_evals = raw$total_f_evals,
    g_evals = raw$total_g_evals,
    hvp_evals = raw$total_hvp_evals,
    total_f_evals = raw$total_f_evals,
    total_g_evals = raw$total_g_evals,
    total_hvp_evals = raw$total_hvp_evals,
    n_starts = ns,
    n_explored = raw$n_explored,
    n_polished = raw$n_polished,
    n_basins = nb,
    n_threads_used = raw$n_threads_used,
    sampling = raw$sampling,
    basins = basins_df,
    basin_pars = basin_pars,
    start_pars = start_pars
  )
  structure(out, class = c("xsolver_multistart", "xsolver_result"))
}

#' @export
print.xsolver_multistart <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat(sprintf(
    "<xsolver_multistart method=%s sampling=%s basins=%d starts=%d convergence=%d>\n",
    x$method, x$sampling, x$n_basins, x$n_starts, x$convergence
  ))
  cat("  Message:", x$message, "\n")
  cat("  Best:", format(x$value, digits = digits),
      "| |grad|_inf:", format(x$grad_inf_norm, digits = digits),
      "| total_f_evals:", x$total_f_evals, "\n")
  invisible(x)
}
