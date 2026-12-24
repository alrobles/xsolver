test_that("xs_composite matches across all 5 solvers and xs_path strong rule works", {
  f <- function(x) 0.5 * sum((x - c(2.5, -1.2, 0.05, -0.3))^2)
  g <- function(x) x - c(2.5, -1.2, 0.05, -0.3)

  r_ref <- xs_composite(
    rep(0, 4), f, g,
    l1_weights = c(0, 0.3, 0.2, 0.2),
    lower = c(-Inf, -Inf, -Inf, 0),
    method = "prox_newton",
    control = xsolver_control(grad_tol = 1e-9)
  )
  expect_true(r_ref$convergence %in% c(1L, 2L))
  expect_equal(r_ref$par[4], 0)

  for (m in c("fista_bb", "owlqn", "tmpn_orthant", "pseudo_huber")) {
    r <- xs_composite(
      rep(0, 4), f, g,
      l1_weights = c(0, 0.3, 0.2, 0.2),
      lower = c(-Inf, -Inf, -Inf, 0),
      method = m,
      control = xsolver_control(grad_tol = 1e-8)
    )
    expect_equal(r$par, r_ref$par, tolerance = 1e-4, info = m)
  }

  p <- xs_path(rep(0, 4), f, g, unit_l1_weights = 1, n_lambda = 8L, criterion = "EBIC", n_obs = 80L)
  expect_gt(p$lambda_max, 2.0)
  expect_equal(p$df[1], 0L)
  expect_true(is.matrix(p$coefs) && nrow(p$coefs) == 4L)
})

test_that("Phase 3 achieves KL < 1e-10 parity against xmaxent v0.6.0 oracle", {
  skip_if_not_installed("xmaxent")

  set.seed(42)
  n_pts <- 60L
  env <- list(
    bio1 = seq(-1.5, 1.5, length.out = n_pts),
    bio2 = sin(seq(0, 4, length.out = n_pts))
  )
  occ <- 40:59
  sp <- xmaxent::xmaxent_space(env, occ, types = c("linear", "quadratic", "ispline"), n_splines = 4L)
  inf <- xmaxent::xmaxent_space_info(sp)
  J <- inf$num_features
  pd <- sp$profile_data(0:(J - 1L))
  X <- matrix(pd$design, nrow = pd$n_pts, ncol = pd$n_active)
  ev <- pd$events + 1L
  pi_bar <- colMeans(X[ev, , drop = FALSE])
  sd_s <- apply(X[ev, , drop = FALSE], 2L, sd)
  beta_mult <- 0.5
  beta_j <- beta_mult * pmax(sd_s, 0.001) / sqrt(length(ev))
  lo <- ifelse(inf$sign_constraints > 0L, 0, -Inf)

  fit_xm <- xmaxent::xmaxent_fit(
    sp, optimizer = "newton", beta_multiplier = beta_mult,
    gradient_tolerance = 1e-11, max_iter = 500L
  )
  eta_xm <- pd$log_offset + as.numeric(X %*% fit_xm$lambdas)
  q_xm <- exp(eta_xm - max(eta_xm))
  q_xm <- q_xm / sum(q_xm)

  maxent_f <- function(lam) {
    eta <- pd$log_offset + as.numeric(X %*% lam)
    m <- max(eta)
    lse <- m + log(sum(exp(eta - m)))
    lse - mean(pd$log_offset[ev]) - sum(lam * pi_bar)
  }
  maxent_g <- function(lam) {
    eta <- pd$log_offset + as.numeric(X %*% lam)
    q <- exp(eta - max(eta))
    q <- q / sum(q)
    as.numeric(crossprod(X, q)) - pi_bar
  }
  maxent_gram <- function(lam, active) {
    eta <- pd$log_offset + as.numeric(X %*% lam)
    q <- exp(eta - max(eta))
    q <- q / sum(q)
    Xa <- X[, active, drop = FALSE]
    mu <- as.numeric(crossprod(Xa, q))
    Xc <- sweep(Xa, 2L, mu, "-")
    as.numeric(crossprod(Xc, Xc * q))
  }

  for (m in c("prox_newton", "fista_bb", "owlqn", "tmpn_orthant", "pseudo_huber")) {
    r_xs <- xs_composite(
      rep(0, J), maxent_f, maxent_g,
      l1_weights = beta_j, lower = lo,
      gram = maxent_gram, method = m,
      control = xsolver_control(grad_tol = 1e-11, max_iter = 800L, max_evals = 6000L)
    )
    expect_true(r_xs$convergence %in% c(1L, 2L), info = m)
    eta_xs <- pd$log_offset + as.numeric(X %*% r_xs$par)
    q_xs <- exp(eta_xs - max(eta_xs))
    q_xs <- q_xs / sum(q_xs)
    kl <- sum(q_xm * log(pmax(q_xm, 1e-300) / pmax(q_xs, 1e-300)))
    expect_lt(kl, 1e-10)
  }
})

test_that("Phase 3 consensus guards: GroupL2 strong rule, gram-without-hvp, rownames, NA checks", {
  f <- function(x) 0.5 * sum((x - c(3, -2, 0.01, -0.01))^2)
  g <- function(x) x - c(3, -2, 0.01, -0.01)
  gram_fn <- function(x, active) {
    k <- length(active)
    as.numeric(diag(k))
  }

  r_pn <- xs_composite(
    c(a = 0, b = 0, c = 0, d = 0), f, g,
    groups = c(1L, 1L, 2L, 2L), group_weights = c(0.4, 0.4),
    gram = gram_fn, method = "prox_newton", cg_switch_threshold = 2L
  )
  expect_true(r_pn$convergence %in% c(1L, 2L))
  expect_equal(names(r_pn$par), c("a", "b", "c", "d"))

  p_grp <- xs_path(
    c(a = 0, b = 0, c = 0, d = 0), f, g,
    unit_l1_weights = 0, groups = c(1L, 1L, 2L, 2L), group_weights = c(1, 1),
    n_lambda = 6L, strong_rule = TRUE
  )
  expect_equal(rownames(p_grp$coefs), c("a", "b", "c", "d"))
  expect_true(p_grp$convergence %in% c(1L, 2L))

  expect_error(xs_composite(c(0, 0), f, g, l2_weights = NA))
  expect_error(xs_composite(c(0, 0), f, g, groups = c(-1L, 1L)))
})
