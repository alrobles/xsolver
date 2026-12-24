.xs_resolve_control <- function(control) {
  if (inherits(control, "xsolver_control")) {
    return(control)
  }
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

.xs_recycle_vec <- function(v, n, name, default_val) {
  if (is.null(v)) {
    return(rep(default_val, n))
  }
  out <- as.double(v)
  if (length(out) == 1L) out <- rep(out, n)
  if (length(out) != n || anyNA(out)) {
    stop("`", name, "` must be length 1 or length(par) with no NA/NaN.", call. = FALSE)
  }
  out
}

.xs_parse_groups <- function(groups, group_weights, n) {
  if (is.null(groups)) {
    return(list(ids = integer(0), weights = numeric(0)))
  }
  if (is.factor(groups) || is.character(groups)) {
    f <- factor(groups)
    ids <- ifelse(is.na(f), 0L, as.integer(f))
  } else {
    if (any(is.na(groups)) || any(groups < 0L)) {
      stop("`groups` must contain non-negative integer IDs without NA.", call. = FALSE)
    }
    ids <- as.integer(groups)
  }
  if (length(ids) != n) {
    stop("`groups` length must match `length(par)`.", call. = FALSE)
  }
  ng <- max(0L, ids)
  if (ng == 0L) {
    return(list(ids = integer(0), weights = numeric(0)))
  }
  gw <- if (is.null(group_weights)) rep(1.0, ng) else as.double(group_weights)
  if (length(gw) == 1L) gw <- rep(gw, ng)
  if (length(gw) != ng || anyNA(gw) || any(!is.finite(gw)) || any(gw < 0)) {
    stop("`group_weights` must have length 1 or max(groups) with finite values >= 0.", call. = FALSE)
  }
  list(ids = ids, weights = gw)
}

.xs_wrap_callbacks <- function(fn, gr, hvp, gram, n, dots) {
  if (inherits(fn, "xg_f")) {
    if (!requireNamespace("xgrad", quietly = TRUE)) {
      stop("Package `xgrad` is required when `fn` is an `xg_f` kernel.", call. = FALSE)
    }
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
    if (is.null(hvp)) {
      has_hvp <- TRUE
      if (is_single) {
        hvp_wrap <- function(x, v) as.numeric(xgrad::xg_hvp(fn, x, x_data, v_theta = v)$hvp_theta)
      } else {
        nr <- nrow(x_data)
        hvp_wrap <- function(x, v) {
          acc <- numeric(n)
          for (ri in seq_len(nr)) {
            row_v <- as.numeric(x_data[ri, , drop = TRUE])
            acc <- acc + as.numeric(xgrad::xg_hvp(fn, x, row_v, v_theta = v)$hvp_theta)
          }
          acc
        }
      }
    } else {
      has_hvp <- TRUE
      hvp_wrap <- function(x, v) do.call(hvp, c(list(x, v), dots))
    }
  } else {
    if (!is.function(fn)) stop("`fn` must be a function or `xg_f` kernel.", call. = FALSE)
    fn_wrap <- function(x) do.call(fn, c(list(x), dots))
    has_gr <- !is.null(gr)
    gr_wrap <- if (!has_gr) fn_wrap else function(x) do.call(gr, c(list(x), dots))
    has_hvp <- !is.null(hvp)
    hvp_wrap <- if (!has_hvp) function(x, v) numeric(n) else function(x, v) do.call(hvp, c(list(x, v), dots))
  }
  has_gram <- !is.null(gram)
  gram_wrap <- if (!has_gram) {
    function(x, active) numeric(length(active)^2L)
  } else {
    function(x, active) as.double(do.call(gram, c(list(x, active), dots)))
  }
  list(
    fn_cb = fn_wrap, gr_cb = gr_wrap, has_gr = has_gr,
    hvp_cb = hvp_wrap, has_hvp = has_hvp,
    gram_cb = gram_wrap, has_gram = has_gram
  )
}

#' Composite / Proximal & Nonconvex Regularized Optimization
#'
#' Minimizes `f(x) + P(x)` over optional box/orthant bounds (`lower`, `upper`)
#' using active-set Proximal Newton (`"prox_newton"`), FISTA-BB + safeguarded
#' Type-II Anderson acceleration (`"fista_bb"`), OWL-QN (`"owlqn"`),
#' Two-Metric Projected Orthant (`"tmpn_orthant"`), or C-infinity Pseudo-Huber
#' homotopy (`"pseudo_huber"`). Supports L1, Elastic-Net, disjoint Group-L2,
#' unpenalized coordinates (`l1_weights = 0`), non-negative orthant/I-spline
#' masks (`lower = 0`), and MCP/SCAD nonconvex penalties via LLA.
#'
#' @param par Initial parameter vector.
#' @param fn Smooth objective `function(x, ...)` or `"xg_f"` kernel.
#' @param gr Optional analytic gradient `function(x, ...)`.
#' @param ... Additional arguments passed to callbacks (or `data` for `"xg_f"`).
#' @param l1_weights Non-negative L1 / group penalty weights (default `0`).
#' @param l2_weights Non-negative Elastic-Net L2 ridge weights (default `0`).
#' @param groups Optional integer/factor/character vector of group IDs (`0`/`NA` = ungrouped).
#' @param group_weights Optional positive group penalty weights.
#' @param lower,upper Optional box/orthant bounds (recycled if scalar).
#' @param penalty Penalty family: `"convex"` (default), `"mcp"`, or `"scad"`.
#' @param gamma Concavity parameter (`> 1` for `"mcp"`, default `3.0`; `> 2` for `"scad"`, default `3.7`).
#' @param tau Nonconvex tail floor in `[0, 1]` (default `0.0`).
#' @param lla_steps Number of LLA stages for `"mcp"`/`"scad"` (default `4L`).
#' @param method Composite solver: `"prox_newton"` (default), `"fista_bb"`,
#'   `"owlqn"`, `"tmpn_orthant"`, or `"pseudo_huber"`.
#' @param hvp Optional Hessian-vector product `function(x, v, ...)`.
#' @param gram Optional active-set Gram matrix `function(x, active, ...)` returning
#'   column-major `length(active)^2` matrix for `"prox_newton"`.
#' @param cg_switch_threshold Active-set size switching `"prox_newton"` to matrix-free HVP (default `512L`).
#' @param anderson_memory Anderson acceleration history for `"fista_bb"` (default `5L`).
#' @param eps_init Initial smoothing epsilon for `"pseudo_huber"` (default `1e-4`).
#' @param homotopy Logical; continuation in `"pseudo_huber"` (default `TRUE`).
#' @param polish Logical; proximal polish after `"pseudo_huber"` (default `TRUE`).
#' @param control Optional [xsolver_control()] list.
#' @return An S3 object of class `"xsolver_composite"`.
#' @export
#' @examples
#' f <- function(x) 0.5 * sum((x - c(2, -1.5, 0.1))^2)
#' g <- function(x) x - c(2, -1.5, 0.1)
#' res <- xs_composite(c(0, 0, 0), f, g, l1_weights = 0.5, method = "prox_newton")
#' res$par
xs_composite <- function(
    par,
    fn,
    gr = NULL,
    ...,
    l1_weights = 0,
    l2_weights = 0,
    groups = NULL,
    group_weights = NULL,
    lower = -Inf,
    upper = Inf,
    penalty = c("convex", "mcp", "scad"),
    gamma = NULL,
    tau = 0.0,
    lla_steps = 4L,
    method = c("prox_newton", "fista_bb", "owlqn", "tmpn_orthant", "pseudo_huber"),
    hvp = NULL,
    gram = NULL,
    cg_switch_threshold = 512L,
    anderson_memory = 5L,
    eps_init = 1e-4,
    homotopy = TRUE,
    polish = TRUE,
    control = list()) {
  method <- match.arg(method)
  penalty <- match.arg(penalty)
  con <- .xs_resolve_control(control)
  nm <- names(par)
  x0 <- as.double(par)
  n <- length(x0)

  lo <- .xs_recycle_vec(lower, n, "lower", -Inf)
  up <- .xs_recycle_vec(upper, n, "upper", Inf)
  if (any(lo > up) || any(lo == Inf) || any(up == -Inf)) {
    stop("Invalid box bounds: require lower <= upper, lower < Inf, upper > -Inf.", call. = FALSE)
  }
  has_bounds <- any(is.finite(lo)) || any(is.finite(up))
  l1_w <- .xs_recycle_vec(l1_weights, n, "l1_weights", 0)
  l2_w <- if (is.null(l2_weights) || (length(l2_weights) == 1L && !is.na(l2_weights) && l2_weights == 0)) {
    numeric(0)
  } else {
    .xs_recycle_vec(l2_weights, n, "l2_weights", 0)
  }
  grp <- .xs_parse_groups(groups, group_weights, n)
  nc_gamma <- if (is.null(gamma)) if (penalty == "scad") 3.7 else 3.0 else as.double(gamma)
  cbs <- .xs_wrap_callbacks(fn, gr, hvp, gram, n, list(...))

  res <- xsolver_composite_r(
    par = x0,
    lower = if (has_bounds) lo else numeric(0),
    upper = if (has_bounds) up else numeric(0),
    l1_weights = l1_w,
    l2_weights = l2_w,
    group_ids = grp$ids,
    group_weights = grp$weights,
    family = penalty,
    nc_gamma = nc_gamma,
    nc_tau = as.double(tau),
    lla_steps = as.integer(lla_steps),
    fn_cb = cbs$fn_cb,
    gr_cb = cbs$gr_cb,
    has_gr = cbs$has_gr,
    hvp_cb = cbs$hvp_cb,
    has_hvp = cbs$has_hvp,
    gram_cb = cbs$gram_cb,
    has_gram = cbs$has_gram,
    method = method,
    fd_kind = con$grad,
    grad_tol = con$grad_tol,
    step_tol = con$step_tol,
    step_max = con$step_max,
    max_iter = con$max_iter,
    max_evals = con$max_evals,
    lbfgs_memory = max(1L, con$lbfgs_memory),
    cg_switch_threshold = as.integer(cg_switch_threshold),
    anderson_memory = as.integer(anderson_memory),
    eps_init = as.double(eps_init),
    homotopy = isTRUE(homotopy),
    polish = isTRUE(polish),
    rel_step = con$gradstep[1L],
    abs_step = con$gradstep[2L]
  )
  if (!is.null(nm) && length(res$par) == length(nm)) {
    names(res$par) <- nm
    names(res$grad_smooth) <- nm
  }
  res$method <- method
  structure(res, class = "xsolver_composite")
}

#' Warm-Started Regularization Path with Strong-Rule Screening & IC Selection
#'
#' @inheritParams xs_composite
#' @param unit_l1_weights Unit L1 multiplier weights (default `1`).
#' @param unit_l2_weights Unit L2 ridge multiplier weights (default `0`).
#' @param lambdas Optional decreasing vector of `lambda` values (`NULL` = auto-grid from `lambda_max`).
#' @param n_lambda Number of grid points when `lambdas = NULL` (default `20L`).
#' @param lambda_min_ratio Ratio `lambda_min / lambda_max` (default `0.01`).
#' @param strong_rule Logical; use sequential Strong Rules with global KKT certification (default `TRUE`).
#' @param criterion Information criterion: `"AICc"` (default), `"AIC"`, `"BIC"`, or `"EBIC"`.
#' @param ebic_gamma EBIC sparsity parameter in `[0, 1]` (default `0.5`).
#' @param n_obs Sample count used for `AICc`/`BIC`/`EBIC` (default `100L`).
#' @param loglik_scale Multiplier converting `f_smooth` to negative log-likelihood (default `1.0`).
#' @return An S3 object of class `"xsolver_path"`.
#' @export
#' @examples
#' f <- function(x) 0.5 * sum((x - c(3, -1.5, 0.05))^2)
#' g <- function(x) x - c(3, -1.5, 0.05)
#' p <- xs_path(c(0, 0, 0), f, g, n_lambda = 8L, method = "fista_bb")
#' p$selected
xs_path <- function(
    par,
    fn,
    gr = NULL,
    ...,
    unit_l1_weights = 1,
    unit_l2_weights = 0,
    groups = NULL,
    group_weights = NULL,
    lower = -Inf,
    upper = Inf,
    penalty = c("convex", "mcp", "scad"),
    gamma = NULL,
    tau = 0.0,
    lla_steps = 4L,
    lambdas = NULL,
    n_lambda = 20L,
    lambda_min_ratio = 0.01,
    strong_rule = TRUE,
    criterion = c("AICc", "AIC", "BIC", "EBIC"),
    ebic_gamma = 0.5,
    n_obs = 100L,
    loglik_scale = 1.0,
    method = c("prox_newton", "fista_bb", "owlqn", "tmpn_orthant", "pseudo_huber"),
    hvp = NULL,
    gram = NULL,
    cg_switch_threshold = 512L,
    anderson_memory = 5L,
    eps_init = 1e-4,
    homotopy = TRUE,
    polish = TRUE,
    control = list()) {
  method <- match.arg(method)
  penalty <- match.arg(penalty)
  criterion <- match.arg(criterion)
  con <- .xs_resolve_control(control)
  x0 <- as.double(par)
  n <- length(x0)

  lo <- .xs_recycle_vec(lower, n, "lower", -Inf)
  up <- .xs_recycle_vec(upper, n, "upper", Inf)
  if (any(lo > up) || any(lo == Inf) || any(up == -Inf)) {
    stop("Invalid box bounds: require lower <= upper, lower < Inf, upper > -Inf.", call. = FALSE)
  }
  has_bounds <- any(is.finite(lo)) || any(is.finite(up))
  u_l1 <- .xs_recycle_vec(unit_l1_weights, n, "unit_l1_weights", 1)
  u_l2 <- if (is.null(unit_l2_weights) || (length(unit_l2_weights) == 1L && !is.na(unit_l2_weights) && unit_l2_weights == 0)) {
    numeric(0)
  } else {
    .xs_recycle_vec(unit_l2_weights, n, "unit_l2_weights", 0)
  }
  grp <- .xs_parse_groups(groups, group_weights, n)
  nc_gamma <- if (is.null(gamma)) if (penalty == "scad") 3.7 else 3.0 else as.double(gamma)
  cbs <- .xs_wrap_callbacks(fn, gr, hvp, gram, n, list(...))
  lam_arg <- if (is.null(lambdas)) numeric(0) else as.double(lambdas)

  res <- xsolver_path_r(
    par = x0,
    lower = if (has_bounds) lo else numeric(0),
    upper = if (has_bounds) up else numeric(0),
    unit_l1_weights = u_l1,
    unit_l2_weights = u_l2,
    group_ids = grp$ids,
    group_weights = grp$weights,
    family = penalty,
    nc_gamma = nc_gamma,
    nc_tau = as.double(tau),
    lla_steps = as.integer(lla_steps),
    lambdas = lam_arg,
    n_lambda = as.integer(n_lambda),
    lambda_min_ratio = as.double(lambda_min_ratio),
    strong_rule = isTRUE(strong_rule),
    criterion = criterion,
    ebic_gamma = as.double(ebic_gamma),
    n_obs = as.integer(n_obs),
    loglik_scale = as.double(loglik_scale),
    fn_cb = cbs$fn_cb,
    gr_cb = cbs$gr_cb,
    has_gr = cbs$has_gr,
    hvp_cb = cbs$hvp_cb,
    has_hvp = cbs$has_hvp,
    gram_cb = cbs$gram_cb,
    has_gram = cbs$has_gram,
    method = method,
    fd_kind = con$grad,
    grad_tol = con$grad_tol,
    step_tol = con$step_tol,
    step_max = con$step_max,
    max_iter = con$max_iter,
    max_evals = con$max_evals,
    lbfgs_memory = max(1L, con$lbfgs_memory),
    cg_switch_threshold = as.integer(cg_switch_threshold),
    anderson_memory = as.integer(anderson_memory),
    eps_init = as.double(eps_init),
    homotopy = isTRUE(homotopy),
    polish = isTRUE(polish),
    rel_step = con$gradstep[1L],
    abs_step = con$gradstep[2L]
  )
  res$coefs <- matrix(res$coefs_flat, nrow = n, ncol = length(res$lambdas))
  if (!is.null(names(par))) rownames(res$coefs) <- names(par)
  res$coefs_flat <- NULL
  res$method <- method
  res$criterion <- criterion
  structure(res, class = "xsolver_path")
}

#' @export
print.xsolver_composite <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat(sprintf("<xsolver_composite method=%s convergence=%d df=%d>\n",
              x$method, x$convergence, x$df))
  cat("  Total:", format(x$value, digits = digits),
      "| KKT:", format(x$kkt_residual, digits = digits),
      "| evals:", x$f_evals, "\n")
  invisible(x)
}

#' @export
print.xsolver_path <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat(sprintf("<xsolver_path method=%s n_lambda=%d criterion=%s selected=%d>\n",
              x$method, length(x$lambdas), x$criterion, x$selected))
  cat("  lambda_max:", format(x$lambda_max, digits = digits), "\n")
  invisible(x)
}
