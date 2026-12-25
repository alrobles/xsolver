test_that("xs_multistart consumes sobol for arbitrary dims, supports digital shift, and accepts custom starts", {
  rast_f <- function(x) 20 + sum(x^2 - 10 * cos(2 * pi * x))
  rast_g <- function(x) 2 * x + 20 * pi * sin(2 * pi * x)
  m1 <- xs_multistart(c(1, 1), rast_f, rast_g, lower = -5, upper = 5, n_starts = 8L, seed = 42)
  m2 <- xs_multistart(c(1, 1), rast_f, rast_g, lower = -5, upper = 5, n_starts = 8L, seed = 42)
  m3 <- xs_multistart(c(1, 1), rast_f, rast_g, lower = -5, upper = 5, n_starts = 8L, seed = 43)
  expect_identical(m1$start_pars, m2$start_pars)
  expect_false(identical(m1$start_pars, m3$start_pars))

  st_f <- function(x) 0.5 * sum(x^4 - 16 * x^2 + 5 * x)
  st_g <- function(x) 0.5 * (4 * x^3 - 32 * x + 5)
  des <- sobol::sobol_design(
    lower = c(d = -5, b = -5, a = -5, c = -5),
    upper = c(d = 5, b = 5, a = 5, c = 5),
    nseq = 32L
  )
  ms_des <- xs_multistart(
    c(a = 2.8, b = 2.8, c = -2.5, d = 2.8),
    st_f,
    st_g,
    lower = -5,
    upper = 5,
    starts = des,
    top_k = 5L
  )
  expect_equal(ms_des$sampling, "custom")
  expect_equal(ms_des$n_starts, 33L)
  expect_lt(ms_des$value, -156.66)
  expect_named(ms_des$par, c("a", "b", "c", "d"))
})

test_that("xs_multistart escapes local minima on 2D Rastrigin and 4D Styblinski-Tang", {
  rast_f <- function(x) 20 + sum(x^2 - 10 * cos(2 * pi * x))
  rast_g <- function(x) 2 * x + 20 * pi * sin(2 * pi * x)

  single <- xsolver(c(3.98, -3.98), rast_f, rast_g, lower = -5.12, upper = 5.12)
  expect_gt(single$value, 30)

  ms <- xs_multistart(
    c(3.98, -3.98),
    rast_f,
    rast_g,
    lower = -5.12,
    upper = 5.12,
    n_starts = 64L,
    top_k = 6L,
    seed = 2026
  )
  expect_s3_class(ms, "xsolver_multistart")
  expect_equal(ms$sampling, "sobol")
  expect_lt(ms$value, 1e-10)
  expect_equal(unname(ms$par), c(0, 0), tolerance = 1e-5)

  st_f <- function(x) 0.5 * sum(x^4 - 16 * x^2 + 5 * x)
  st_g <- function(x) 0.5 * (4 * x^3 - 32 * x + 5)
  ms_st <- xs_multistart(
    c(a = 2.8, b = 2.8, c = -2.5, d = 2.8),
    st_f,
    st_g,
    lower = -5,
    upper = 5,
    n_starts = 32L,
    top_k = 5L,
    seed = 7
  )
  expect_lt(ms_st$value, -156.66)
  expect_named(ms_st$par, c("a", "b", "c", "d"))
  expect_equal(rownames(ms_st$basin_pars), c("a", "b", "c", "d"))
  expect_equal(rownames(ms_st$start_pars), c("a", "b", "c", "d"))
})

test_that("xs_multistart finds all 4 Himmelblau minima and handles half-bounded & d > 64 LHS", {
  him_f <- function(x) (x[1]^2 + x[2] - 11)^2 + (x[1] + x[2]^2 - 7)^2
  him_g <- function(x) {
    a <- x[1]^2 + x[2] - 11
    b <- x[1] + x[2]^2 - 7
    c(4 * x[1] * a + 2 * b, 2 * a + 4 * x[2] * b)
  }
  ms <- xs_multistart(
    c(0, 0),
    him_f,
    him_g,
    n_starts = 48L,
    top_k = 12L,
    sample_radius = 2.5,
    seed = 11,
    control = list(grad_tol = 1e-8)
  )
  expect_lt(ms$value, 1e-14)
  n_zero <- sum(ms$basins$stationary & ms$basins$value < 1e-10)
  expect_equal(n_zero, 4L)

  # Half-bounded [0, Inf)
  hb <- xs_multistart(
    c(5, 5),
    function(x) (x[1] - 0.5)^2 + (x[2] - 1.5)^2,
    lower = c(0, 0),
    n_starts = 8L,
    top_k = 3L,
    seed = 3
  )
  expect_lt(hb$value, 1e-8)

  # d = 70 now uses external sobol::sobol_points() automatically, and LHS works explicitly
  x70 <- rep(1.5, 70)
  r70 <- xs_multistart(
    x70,
    function(x) sum((x - 0.25)^2),
    function(x) 2 * (x - 0.25),
    n_starts = 8L,
    top_k = 2L,
    seed = 55
  )
  expect_equal(r70$sampling, "sobol")
  expect_lt(r70$value, 1e-10)

  r70_lhs <- xs_multistart(
    x70,
    function(x) sum((x - 0.25)^2),
    function(x) 2 * (x - 0.25),
    sampling = "lhs",
    n_starts = 8L,
    top_k = 2L,
    seed = 55
  )
  expect_equal(r70_lhs$sampling, "lhs")
  expect_lt(r70_lhs$value, 1e-10)
})

test_that("xs_multistart integrates with xgrad and lkj", {
  skip_if_not_installed("xgrad")
  skip_if_not_installed("lkj")
  k <- xgrad::xg_compile(
    ~ (b0 - x0)^2 + (b1 - x1)^2 + (b2 - x2)^2,
    params = c("b0", "b1", "b2"),
    vars = c("x0", "x1", "x2")
  )
  cv <- lkj::cvine_factor(diag(3), max_rank = 3L, eta = 2)
  ms <- xs_multistart(
    c(3, -2, 4),
    k,
    NULL,
    c(1, -1, 2),
    method = "newton_cg",
    precond = cv,
    n_starts = 6L,
    top_k = 2L,
    seed = 9
  )
  expect_lt(ms$value, 1e-10)
  expect_equal(unname(ms$par), c(1, -1, 2), tolerance = 1e-5)
})

test_that("xsolver_abi_v1 selftest verifies version, thread determinism, safety, and panic guard", {
  r1 <- xsolver:::xsolver_abi_selftest(32L, 1L, 7, 0L)
  r2 <- xsolver:::xsolver_abi_selftest(32L, 2L, 7, 0L)
  expect_equal(r1[[1L]], 1)
  expect_gte(r1[[2L]], 40)
  expect_equal(r1[[3L]], 0)
  expect_lt(r1[[4L]], -156.66)
  expect_equal(r1[[7L]], 1)
  if (.Platform$OS.type == "windows") {
    expect_equal(r2[[7L]], 1)
  } else {
    expect_equal(r2[[7L]], 2)
  }
  expect_identical(r1[c(4:6, 8:11)], r2[c(4:6, 8:11)])

  r_null <- xsolver:::xsolver_abi_selftest(4L, 1L, 1, 1L)
  expect_equal(r_null[[3L]], -1)

  if (.Platform$OS.type != "windows") {
    r_panic <- xsolver:::xsolver_abi_selftest(4L, 1L, 1, 2L)
    expect_equal(r_panic[[3L]], -99)
    expect_equal(r_panic[[4L]], -99)
  }

  r_unsafe <- xsolver:::xsolver_abi_selftest(16L, 4L, 7, 3L)
  expect_equal(r_unsafe[[7L]], 1) # n_threads_used forced to 1 when !XSOLVER_OBJ_THREAD_SAFE
})

test_that("External C consumer compiles against inst/include/xsolver_abi.h and runs multistart", {
  skip_on_cran()
  skip_on_os("windows")
  inc_dir <- system.file("include", package = "xsolver")
  skip_if(!nzchar(inc_dir) || !file.exists(file.path(inc_dir, "xsolver_abi.h")))

  td <- tempfile("xsolver_abi_c_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  c_file <- file.path(td, "abi_consumer.c")
  so_file <- file.path(td, paste0("abi_consumer", .Platform$dynlib.ext))
  writeLines(c(
    "#include <R.h>",
    "#include <Rinternals.h>",
    "#include <xsolver_abi.h>",
    "",
    "static int st_fg(void *ud, const double *x, double *f_out, double *g_out) {",
    "  (void)ud;",
    "  double s = 0.0;",
    "  for (int i = 0; i < 4; ++i) {",
    "    double xi = x[i];",
    "    s += xi*xi*xi*xi - 16.0*xi*xi + 5.0*xi;",
    "    g_out[i] = 0.5 * (4.0*xi*xi*xi - 32.0*xi + 5.0);",
    "  }",
    "  *f_out = 0.5 * s;",
    "  return XSOLVER_EVAL_OK;",
    "}",
    "",
    "SEXP c_run_xsolver_abi(void) {",
    "  const xsolver_abi_v1 *abi = xsolver_abi_v1_get();",
    "  if (!abi) Rf_error(\"xsolver_abi_v1_get returned NULL\");",
    "  xsolver_options_v1 opts = {0};",
    "  xsolver_multistart_options_v1 ms = {0};",
    "  abi->init_options(&opts);",
    "  abi->init_multistart_options(&ms);",
    "  ms.n_starts = 32;",
    "  ms.top_k = 5;",
    "  ms.seed = 7;",
    "  ms.n_threads = 2;",
    "  xsolver_objective_v1 obj = {",
    "    (uint32_t)sizeof(xsolver_objective_v1), XSOLVER_OBJ_THREAD_SAFE, 4, NULL, st_fg, NULL, NULL",
    "  };",
    "  double x0[4] = {2.8, 2.8, -2.5, 2.8};",
    "  double lo[4] = {-5.0, -5.0, -5.0, -5.0};",
    "  double hi[4] = {5.0, 5.0, 5.0, 5.0};",
    "  double best_x[4] = {0};",
    "  xsolver_multistart_result_v1 res = {0};",
    "  res.struct_size = (uint32_t)sizeof(xsolver_multistart_result_v1);",
    "  res.best.struct_size = (uint32_t)sizeof(xsolver_result_v1);",
    "  int rc = abi->multistart(&obj, x0, lo, hi, &opts, &ms, best_x, NULL, &res, 0, NULL, NULL, NULL, NULL, NULL);",
    "  SEXP out = PROTECT(Rf_allocVector(REALSXP, 4));",
    "  REAL(out)[0] = (double)rc;",
    "  REAL(out)[1] = res.best.f;",
    "  REAL(out)[2] = (double)res.n_basins;",
    "  REAL(out)[3] = (double)res.n_threads_used;",
    "  UNPROTECT(1);",
    "  return out;",
    "}"
  ), c_file)

  old_cpp <- Sys.getenv("PKG_CPPFLAGS", unset = NA_character_)
  Sys.setenv(PKG_CPPFLAGS = paste0("-I", shQuote(inc_dir)))
  on.exit({
    if (is.na(old_cpp)) Sys.unsetenv("PKG_CPPFLAGS") else Sys.setenv(PKG_CPPFLAGS = old_cpp)
  }, add = TRUE)

  status <- system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(so_file), shQuote(c_file)))
  expect_equal(status, 0L)
  dyn.load(so_file)
  on.exit(try(dyn.unload(so_file), silent = TRUE), add = TRUE)

  res <- .Call("c_run_xsolver_abi")
  expect_equal(res[[1L]], 0)
  expect_lt(res[[2L]], -156.66)
  expect_gte(res[[3L]], 1)
})

test_that("Phase 4 consensus fixes: validation, wide bounds, sample bounds, direct polish, and eval counts", {
  expect_error(xs_multistart(c(1, 1), function(x) sum(x^2), starts = matrix(c(1, NA), 1, 2)))
  expect_error(xs_multistart(c(1, 1), function(x) sum(x^2), n_starts = NA_integer_))
  expect_error(xs_multistart(c(1, 1), function(x) sum(x^2), sobol_skip = NA_integer_))
  expect_error(xs_multistart(c(1, 1), function(x) sum(x^2), explore_max_iter = NA_integer_))
  expect_error(xs_multistart(c(1, 1), function(x) sum(x^2), seed = 2.5))

  wide_ms <- xs_multistart(
    c(0, 0),
    function(x) sum((x - 1)^2),
    function(x) 2 * (x - 1),
    lower = -1e308,
    upper = 1e308,
    n_starts = 4L,
    seed = 1
  )
  expect_true(all(is.finite(wide_ms$start_pars)))
  expect_equal(wide_ms$par, c(1, 1), tolerance = 1e-5)

  # Edge cases: n_starts = 1, all coordinates fixed (d_free = 0), and 0-row starts
  ms_one <- xs_multistart(c(2, -3), function(x) sum(x^2), n_starts = 1L, sampling = "sobol")
  expect_equal(ms_one$n_starts, 1L)
  expect_lt(ms_one$value, 1e-10)

  ms_fixed <- xs_multistart(c(1, 2), function(x) sum(x^2), lower = c(1, 2), upper = c(1, 2), n_starts = 3L)
  expect_equal(ms_fixed$par, c(1, 2))

  ms_empty_starts <- xs_multistart(c(2, -3), function(x) sum(x^2), starts = matrix(numeric(0), 0L, 2L))
  expect_equal(ms_empty_starts$sampling, "custom")
  expect_equal(ms_empty_starts$n_starts, 1L)
  expect_lt(ms_empty_starts$value, 1e-10)

  # sample_lower/sample_upper + fixed coordinate + explore_max_iter = 0
  r_fix <- xs_multistart(
    c(1, 3),
    function(x) (x[1] - 1)^2 + (x[2] + 1)^2,
    lower = c(1, -5),
    upper = c(1, 5),
    sample_lower = c(1, -2),
    sample_upper = c(1, 2),
    n_starts = 6L,
    explore_max_iter = 0L,
    seed = 2
  )
  expect_equal(r_fix$par, c(1, -1), tolerance = 1e-5)
  expect_true(all(r_fix$start_pars[1L, ] == 1))
  expect_equal(r_fix$n_explored, 0L)

  # Finite-diff multistart total_f_evals matches actual R calls (no quadratic overcount)
  calls <- 0L
  r_fd <- xs_multistart(
    c(2, -3),
    function(x) {
      calls <<- calls + 1L
      (x[1] - 0.5)^2 + (x[2] + 0.5)^2
    },
    n_starts = 10L,
    top_k = 3L,
    seed = 4
  )
  expect_equal(r_fd$total_f_evals, calls)
  expect_equal(r_fd$f_evals, calls)
  expect_equal(r_fd$basins$multiplicity[[1L]], 10L)
})
