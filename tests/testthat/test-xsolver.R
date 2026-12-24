rosen_f <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
rosen_g <- function(x) {
  c(-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2),
    200 * (x[2] - x[1]^2))
}

test_that("all Phase 1 solvers minimize Rosenbrock 2D accurately", {
  for (m in c("auto", "bfgs_hz", "lbfgs", "tr_dogleg", "tr_sr1", "ucminf")) {
    res <- xsolver(c(-1.2, 1.0), rosen_f, rosen_g, method = m,
                   control = xsolver_control(grad_tol = 1e-7, max_iter = 1000L, max_evals = 4000L))
    expect_true(res$convergence %in% c(1L, 2L), info = m)
    expect_lt(res$value, 1e-10)
    expect_equal(res$par, c(1, 1), tolerance = 1e-4)
  }
})

test_that("finite-difference stencils work when gr = NULL", {
  for (st in c("forward", "central", "richardson")) {
    res <- xsolver(c(-1.0, 1.0), rosen_f, method = "bfgs_hz",
                   control = xsolver_control(grad = st, grad_tol = 1e-6))
    expect_lt(res$value, if (st == "forward") 1e-6 else 1e-9)
    expect_equal(res$par, c(1, 1), tolerance = 1e-3)
  }
})

test_that("lbfgs scales cleanly to 200D Extended Rosenbrock", {
  n <- 200L
  x0 <- rep(c(-1.2, 1.0), n / 2L)
  fn <- function(x) {
    i1 <- seq.int(1L, n, by = 2L)
    i2 <- i1 + 1L
    sum((1 - x[i1])^2 + 100 * (x[i2] - x[i1]^2)^2)
  }
  gr <- function(x) {
    i1 <- seq.int(1L, n, by = 2L)
    i2 <- i1 + 1L
    g <- numeric(n)
    a <- 1 - x[i1]
    b <- x[i2] - x[i1]^2
    g[i1] <- -2 * a - 400 * x[i1] * b
    g[i2] <- 200 * b
    g
  }
  res <- xsolver(x0, fn, gr, method = "auto",
                 control = xsolver_control(grad_tol = 1e-6, max_iter = 600L, max_evals = 3000L))
  expect_true(res$convergence %in% c(1L, 2L))
  expect_lt(res$value, 1e-8)
})

test_that("tr_sr1 escapes saddle point to global minimum", {
  f_sad <- function(x) 0.25 * (x[1]^4 + x[2]^4) - 0.5 * x[1]^2 + x[2]^2
  g_sad <- function(x) c(x[1]^3 - x[1], x[2]^3 + 2 * x[2])
  res <- xsolver(c(1e-3, 0.5), f_sad, g_sad, method = "tr_sr1",
                 control = xsolver_control(grad_tol = 1e-8, step_max = 1.0))
  expect_true(res$convergence %in% c(1L, 2L))
  expect_equal(res$value, -0.25, tolerance = 1e-8)
  expect_equal(abs(res$par[1]), 1.0, tolerance = 1e-4)
})

test_that("R errors in fn/gr propagate cleanly", {
  bad_fn <- function(x) stop("boom from R")
  expect_error(xsolver(c(1, 1), bad_fn), "boom from R")
})

test_that("parity against ucminfrust oracle", {
  skip_if_not_installed("ucminfrust")
  r_xs <- xsolver(c(-1.2, 1.0), rosen_f, rosen_g, method = "ucminf", hessian = TRUE)
  r_uc <- ucminfrust::ucminf(c(-1.2, 1.0), rosen_f, rosen_g, hessian = 2)
  expect_equal(r_xs$par, r_uc$par, tolerance = 1e-6)
  expect_equal(r_xs$value, r_uc$value, tolerance = 1e-10)
  expect_true(is.matrix(r_xs$invhessian))
})

test_that("xgrad compiled kernels work seamlessly with xsolver", {
  skip_if_not_installed("xgrad")
  k <- xgrad::xg_compile(~ (1 - b0)^2 + 100 * (b1 - b0^2)^2, params = c("b0", "b1"))
  res <- xsolver(c(-1.2, 1.0), k, method = "bfgs_hz")
  expect_equal(res$par, c(1, 1), tolerance = 1e-4)
})

test_that("R FFI handles 1D hessian = TRUE, integer callbacks, and invalid control", {
  r1 <- xsolver(3, function(x) (x - 1)^2, function(x) 2 * (x - 1),
                method = "bfgs_hz", hessian = TRUE)
  expect_true(is.matrix(r1$invhessian))
  expect_equal(dim(r1$invhessian), c(1L, 1L))
  expect_equal(as.numeric(r1$invhessian), 0.5, tolerance = 1e-4)

  r_int <- xsolver(0, function(x) as.integer(round(x^2)), function(x) as.integer(round(2 * x)),
                   method = "bfgs_hz")
  expect_equal(r_int$par, 0)

  expect_error(xsolver_control(grad_tol = Inf))
  expect_error(xsolver_control(max_iter = 1e12))
  expect_error(xsolver_control(grad_tol = NA_real_))
})

test_that("Phase 2 box-constrained lbfgs_b and newton_cg solve active bounds", {
  res_lb <- xsolver(
    c(3, -5), rosen_f, rosen_g,
    method = "lbfgs_b",
    lower = c(-2, -2), upper = c(0.5, 2),
    control = xsolver_control(grad_tol = 1e-7)
  )
  expect_true(res_lb$convergence %in% c(1L, 2L))
  expect_equal(res_lb$par, c(0.5, 0.25), tolerance = 1e-5)
  expect_equal(res_lb$n_active_bounds, 1L)

  rosen_hvp <- function(x, v) {
    h11 <- 2 - 400 * (x[2] - 3 * x[1]^2)
    h12 <- -400 * x[1]
    h22 <- 200
    c(h11 * v[1] + h12 * v[2], h12 * v[1] + h22 * v[2])
  }
  res_ncg <- xsolver(
    c(-1.2, 1.0), rosen_f, rosen_g,
    method = "newton_cg",
    hvp = rosen_hvp,
    control = xsolver_control(grad_tol = 1e-8)
  )
  expect_true(res_ncg$convergence %in% c(1L, 2L))
  expect_equal(res_ncg$par, c(1, 1), tolerance = 1e-6)
  expect_gt(res_ncg$hvp_evals, 0L)
})

test_that("xgrad::xg_hvp and lkj::cvine_factor integrate with newton_cg", {
  skip_if_not_installed("xgrad")
  k <- xgrad::xg_compile(~ (1 - b0)^2 + 100 * (b1 - b0^2)^2, params = c("b0", "b1"))
  r_xg <- xsolver(c(-1.2, 1.0), k, method = "newton_cg")
  expect_equal(r_xg$par, c(1, 1), tolerance = 1e-5)
  expect_gt(r_xg$hvp_evals, 0L)

  skip_if_not_installed("lkj")
  A <- matrix(c(10, 3, 3, 2), 2, 2)
  fac <- lkj::cvine_factor(cov2cor(A), max_rank = 2L, eta = 2)
  qf <- function(x) 0.5 * sum(x * (A %*% x))
  qg <- function(x) as.numeric(A %*% x)
  qhvp <- function(x, v) as.numeric(A %*% v)
  r_lkj <- xsolver(c(4, -3), qf, qg, method = "newton_cg", hvp = qhvp, precond = fac)
  expect_true(r_lkj$convergence %in% c(1L, 2L))
  expect_equal(r_lkj$par, c(0, 0), tolerance = 1e-6)
})

test_that("Phase 2 consensus FFI guards: custom param names, NULL/Inf bounds, auto hvp, dense tr_sr1", {
  r_theta <- xsolver(
    c(-1.2, 1.0),
    function(theta) (1 - theta[1])^2 + 100 * (theta[2] - theta[1]^2)^2,
    function(par) c(-2 * (1 - par[1]) - 400 * par[1] * (par[2] - par[1]^2),
                    200 * (par[2] - par[1]^2)),
    method = "auto",
    hvp = function(par, vec) {
      c((2 - 400 * (par[2] - 3 * par[1]^2)) * vec[1] - 400 * par[1] * vec[2],
        -400 * par[1] * vec[1] + 200 * vec[2])
    }
  )
  expect_equal(r_theta$method, "newton_cg")
  expect_equal(r_theta$par, c(1, 1), tolerance = 1e-6)

  expect_error(xsolver(c(1, 1), rosen_f, lower = Inf, upper = -Inf))
  r_null <- xsolver(c(-1.2, 1.0), rosen_f, rosen_g, lower = NULL, upper = NULL, method = "lbfgs_b")
  expect_equal(r_null$par, c(1, 1), tolerance = 1e-4)

  r_sr1_dense <- xsolver(
    c(-1.2, 1.0), rosen_f, rosen_g,
    method = "tr_sr1",
    control = xsolver_control(lbfgs_memory = 0L, grad_tol = 1e-7)
  )
  expect_true(r_sr1_dense$convergence %in% c(1L, 2L))
  expect_equal(r_sr1_dense$par, c(1, 1), tolerance = 1e-4)
})
