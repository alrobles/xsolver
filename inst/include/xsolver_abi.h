/*
 * xsolver_abi.h -- versioned C ABI of the 'xsolver' R package.
 *
 * Sibling packages use it via `LinkingTo: xsolver` (and `Imports: xsolver` so
 * the shared library is loaded). The vtable is published by xsolver's R_init
 * routine through:
 *
 *     R_RegisterCCallable("xsolver", "xsolver_abi_v1", (DL_FUNC) getter);
 *
 * Compatibility rules:
 *   - `abi_version` is bumped only on breaking layout changes (a new symbol
 *     name "xsolver_abi_v<N>" is registered alongside older ones).
 *   - New members are only ever APPENDED; check `struct_size` before using a
 *     member added after the header version you compiled against.
 *
 * MIT License, Copyright (c) 2026 Angel Luis Robles Fernandez.
 */
#ifndef XSOLVER_ABI_H
#define XSOLVER_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <R_ext/Rdynload.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XSOLVER_ABI_VERSION 1u
#define XSOLVER_STATUS_PANIC (-99)

/* Termination status codes (matches SolveStatus::code()) */
#define XSOLVER_STATUS_CONVERGED_GRAD 1
#define XSOLVER_STATUS_CONVERGED_STEP 2
#define XSOLVER_STATUS_MAX_EVALS 3
#define XSOLVER_STATUS_LINESEARCH_STALLED 4
#define XSOLVER_STATUS_MAX_ITER 5
#define XSOLVER_STATUS_CALLBACK_ABORTED (-9)

/* Smooth method identifiers */
#define XSOLVER_METHOD_AUTO 0
#define XSOLVER_METHOD_BFGS_HZ 1
#define XSOLVER_METHOD_LBFGS 2
#define XSOLVER_METHOD_LBFGS_B 3
#define XSOLVER_METHOD_NEWTON_CG 4
#define XSOLVER_METHOD_TR_DOGLEG 5
#define XSOLVER_METHOD_TR_SR1 6
#define XSOLVER_METHOD_UCMINF 7

/* Multi-start sampling identifiers */
#define XSOLVER_SAMPLING_AUTO 0
#define XSOLVER_SAMPLING_SOBOL 1
#define XSOLVER_SAMPLING_LHS 2

/* Objective capability flags */
#define XSOLVER_OBJ_DEFAULT 0u
#define XSOLVER_OBJ_THREAD_SAFE 1u

/* Callback return codes */
#define XSOLVER_EVAL_OK 0
#define XSOLVER_EVAL_NONFINITE 1
#define XSOLVER_EVAL_DOMAIN 2
#define XSOLVER_EVAL_ABORTED (-9)

typedef struct xsolver_objective_v1 {
  uint32_t struct_size;
  uint32_t flags;
  size_t dim;
  void *userdata;
  int (*eval_fg)(void *userdata, const double *x, double *f_out, double *g_out);
  int (*eval_f)(void *userdata, const double *x, double *f_out); /* nullable */
  int (*eval_hvp)(void *userdata, const double *x, const double *v, double *hv_out); /* nullable */
} xsolver_objective_v1;

typedef struct xsolver_options_v1 {
  uint32_t struct_size;
  int32_t method;
  double grad_tol;
  double step_tol;
  double step_max;
  double wolfe_c1;
  double wolfe_c2;
  double approx_wolfe_eps;
  double cg_tol_exp;
  size_t max_iter;
  size_t max_evals;
  size_t lbfgs_memory;
  size_t max_dense_dim;
  size_t max_cg_iter;
} xsolver_options_v1;

typedef struct xsolver_result_v1 {
  uint32_t struct_size;
  int32_t status;
  double f;
  double grad_inf_norm;
  double grad_l2_norm;
  double last_step_norm;
  double cond_est;
  size_t iterations;
  size_t f_evals;
  size_t g_evals;
  size_t hvp_evals;
  size_t n_active_bounds;
} xsolver_result_v1;

typedef struct xsolver_multistart_options_v1 {
  uint32_t struct_size;
  int32_t sampling;
  uint64_t seed;
  size_t n_starts;
  size_t top_k;
  size_t sobol_skip;
  size_t explore_max_iter;
  size_t explore_max_evals;
  size_t n_threads;
  double sample_radius;
  double explore_grad_tol;
  double pre_dedup_x_tol;
  double pre_dedup_f_tol;
  double post_dedup_x_tol;
  double post_dedup_f_tol;
  const double *sample_lower; /* nullable; length dim */
  const double *sample_upper; /* nullable; length dim */
} xsolver_multistart_options_v1;

typedef struct xsolver_multistart_result_v1 {
  uint32_t struct_size;
  int32_t status;
  xsolver_result_v1 best;
  size_t total_f_evals;
  size_t total_g_evals;
  size_t total_hvp_evals;
  size_t n_explored;
  size_t n_polished;
  size_t n_basins;
  size_t n_threads_used;
} xsolver_multistart_result_v1;

typedef struct xsolver_abi_v1 {
  uint32_t abi_version;
  uint32_t struct_size;

  int (*init_options)(xsolver_options_v1 *opts_out);
  int (*init_multistart_options)(xsolver_multistart_options_v1 *ms_opts_out);

  /*
   * Single-start smooth minimization (`lower`/`upper` may both be NULL for
   * unconstrained; `x_out` must point to `dim` writable doubles; `g_out`
   * may be NULL or point to `dim` writable doubles).
   * Callers passing `res_out != NULL` MUST set
   * `res_out->struct_size = sizeof(xsolver_result_v1)`.
   * Returns 0 on convergence (`res_out->status` holds 1 or 2), -1 on
   * invalid ABI pointers/struct_size, -99 on panic, or `res_out->status`.
   */
  int (*minimize)(
      const xsolver_objective_v1 *obj,
      const double *x0,
      const double *lower,
      const double *upper,
      const xsolver_options_v1 *opts,
      double *x_out,
      double *g_out,
      xsolver_result_v1 *res_out);

  /*
   * Two-stage Sobol/LHS multi-start minimization.
   * Callers passing `res_out != NULL` MUST set
   * `res_out->struct_size = sizeof(xsolver_multistart_result_v1)` and
   * `res_out->best.struct_size = sizeof(xsolver_result_v1)`.
   * Caller-allocated basin buffers are optional: pass `max_basins_out = 0`
   * and NULL pointers if only `best` and `res_out` are needed. When non-NULL,
   * `basin_x_out` stores `min(max_basins_out, n_basins)` columns of length `dim`
   * (`basin_x_out[bi * dim + j]`).
   */
  int (*multistart)(
      const xsolver_objective_v1 *obj,
      const double *x0,
      const double *lower,
      const double *upper,
      const xsolver_options_v1 *opts,
      const xsolver_multistart_options_v1 *ms_opts,
      double *best_x_out,
      double *best_g_out,
      xsolver_multistart_result_v1 *res_out,
      size_t max_basins_out,
      double *basin_x_out,
      double *basin_f_out,
      double *basin_grad_inf_out,
      size_t *basin_multiplicity_out,
      int32_t *basin_status_out);

  /*
   * Pure Sobol unit-hypercube sampler (`dim <= 64`, column-major
   * `out_colmajor[i + n_points * j]`).
   */
  int (*sobol_sample)(
      size_t n_points,
      size_t dim,
      uint64_t seed,
      size_t skip,
      double *out_colmajor);
} xsolver_abi_v1;

typedef const xsolver_abi_v1 *(*xsolver_abi_v1_getter)(void);

static inline const xsolver_abi_v1 *xsolver_abi_v1_get(void) {
  xsolver_abi_v1_getter getter =
      (xsolver_abi_v1_getter) R_GetCCallable("xsolver", "xsolver_abi_v1");
  const xsolver_abi_v1 *abi;
  if (getter == NULL) return NULL;
  abi = getter();
  if (abi == NULL || abi->abi_version != XSOLVER_ABI_VERSION ||
      abi->struct_size < (uint32_t) sizeof(xsolver_abi_v1)) {
    return NULL;
  }
  return abi;
}

#ifdef __cplusplus
}
#endif

#endif /* XSOLVER_ABI_H */
