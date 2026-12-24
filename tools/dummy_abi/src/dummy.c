#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include "xsolver_abi.h"

static int styblinski_fg(void *ud, const double *x, double *f_out, double *g_out) {
  (void)ud;
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    double xi = x[i];
    s += xi * xi * xi * xi - 16.0 * xi * xi + 5.0 * xi;
    g_out[i] = 0.5 * (4.0 * xi * xi * xi - 32.0 * xi + 5.0);
  }
  *f_out = 0.5 * s;
  return XSOLVER_EVAL_OK;
}

SEXP abi_styblinski_demo_impl(SEXP n_starts_s, SEXP n_threads_s, SEXP seed_s) {
  const xsolver_abi_v1 *abi = xsolver_abi_v1_get();
  if (abi == NULL) {
    error("xsolver ABI v1 is not available (is xsolver loaded?)");
  }
  xsolver_options_v1 opts;
  xsolver_multistart_options_v1 ms;
  if (abi->init_options(&opts) != 0 || abi->init_multistart_options(&ms) != 0) {
    error("xsolver ABI option initialization failed");
  }
  ms.n_starts = (size_t)INTEGER(n_starts_s)[0];
  ms.n_threads = (size_t)INTEGER(n_threads_s)[0];
  ms.seed = (uint64_t)REAL(seed_s)[0];

  xsolver_objective_v1 obj = {
    (uint32_t)sizeof(xsolver_objective_v1),
    XSOLVER_OBJ_THREAD_SAFE,
    4,
    NULL,
    styblinski_fg,
    NULL,
    NULL
  };
  double x0[4] = {2.8, 2.8, 2.8, 2.8};
  double lo[4] = {-5.0, -5.0, -5.0, -5.0};
  double hi[4] = {5.0, 5.0, 5.0, 5.0};
  double best_x[4] = {0.0, 0.0, 0.0, 0.0};
  xsolver_multistart_result_v1 res = {0};
  res.struct_size = (uint32_t)sizeof(xsolver_multistart_result_v1);
  res.best.struct_size = (uint32_t)sizeof(xsolver_result_v1);

  int rc = abi->multistart(
    &obj, x0, lo, hi, &opts, &ms, best_x, NULL, &res,
    0, NULL, NULL, NULL, NULL, NULL
  );

  SEXP ans = PROTECT(allocVector(REALSXP, 11));
  REAL(ans)[0] = (double)abi->abi_version;
  REAL(ans)[1] = (double)abi->struct_size;
  REAL(ans)[2] = (double)rc;
  REAL(ans)[3] = res.best.f;
  REAL(ans)[4] = (double)res.n_basins;
  REAL(ans)[5] = (double)res.total_f_evals;
  REAL(ans)[6] = (double)res.n_threads_used;
  REAL(ans)[7] = best_x[0];
  REAL(ans)[8] = best_x[1];
  REAL(ans)[9] = best_x[2];
  REAL(ans)[10] = best_x[3];
  UNPROTECT(1);
  return ans;
}

static const R_CallMethodDef CallEntries[] = {
  {"abi_styblinski_demo_impl", (DL_FUNC)&abi_styblinski_demo_impl, 3},
  {NULL, NULL, 0}
};

void R_init_xsolverabidummy(DllInfo *dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
