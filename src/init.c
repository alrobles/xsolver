
// clang-format sorts includes unless SortIncludes: Never. However, the ordering
// does matter here. So, we need to disable clang-format for safety.

// clang-format off
#include <stdint.h>
#include <Rinternals.h>
#include <R_ext/Parse.h>
// clang-format on

#include "rust/api.h"

static uintptr_t TAGGED_POINTER_MASK = (uintptr_t)1;

SEXP handle_result(SEXP res_) {
    uintptr_t res = (uintptr_t)res_;

    // An error is indicated by tag.
    if ((res & TAGGED_POINTER_MASK) == 1) {
        // Remove tag
        SEXP res_aligned = (SEXP)(res & ~TAGGED_POINTER_MASK);

        // Currently, there are two types of error cases:
        //
        //   1. Error from Rust code
        //   2. Error from R's C API, which is caught by R_UnwindProtect()
        //
        if (TYPEOF(res_aligned) == CHARSXP) {
            // In case 1, the result is an error message that can be passed to
            // Rf_errorcall() directly.
            Rf_errorcall(R_NilValue, "%s", CHAR(res_aligned));
        } else {
            // In case 2, the result is the token to restart the
            // cleanup process on R's side.
            R_ContinueUnwind(res_aligned);
        }
    }

    return (SEXP)res;
}

SEXP savvy_init_xsolver__impl(DllInfo* c_arg___dll_info) {
    SEXP res = savvy_init_xsolver__ffi(c_arg___dll_info);
    return handle_result(res);
}

SEXP savvy_xsolver_abi_selftest__impl(SEXP c_arg__n_starts, SEXP c_arg__n_threads, SEXP c_arg__seed, SEXP c_arg__test_mode) {
    SEXP res = savvy_xsolver_abi_selftest__ffi(c_arg__n_starts, c_arg__n_threads, c_arg__seed, c_arg__test_mode);
    return handle_result(res);
}

SEXP savvy_xsolver_composite_r__impl(SEXP c_arg__par, SEXP c_arg__lower, SEXP c_arg__upper, SEXP c_arg__l1_weights, SEXP c_arg__l2_weights, SEXP c_arg__group_ids, SEXP c_arg__group_weights, SEXP c_arg__family, SEXP c_arg__nc_gamma, SEXP c_arg__nc_tau, SEXP c_arg__lla_steps, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__hvp_cb, SEXP c_arg__has_hvp, SEXP c_arg__gram_cb, SEXP c_arg__has_gram, SEXP c_arg__method, SEXP c_arg__fd_kind, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__step_max, SEXP c_arg__max_iter, SEXP c_arg__max_evals, SEXP c_arg__lbfgs_memory, SEXP c_arg__cg_switch_threshold, SEXP c_arg__anderson_memory, SEXP c_arg__eps_init, SEXP c_arg__homotopy, SEXP c_arg__polish, SEXP c_arg__rel_step, SEXP c_arg__abs_step) {
    SEXP res = savvy_xsolver_composite_r__ffi(c_arg__par, c_arg__lower, c_arg__upper, c_arg__l1_weights, c_arg__l2_weights, c_arg__group_ids, c_arg__group_weights, c_arg__family, c_arg__nc_gamma, c_arg__nc_tau, c_arg__lla_steps, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__hvp_cb, c_arg__has_hvp, c_arg__gram_cb, c_arg__has_gram, c_arg__method, c_arg__fd_kind, c_arg__grad_tol, c_arg__step_tol, c_arg__step_max, c_arg__max_iter, c_arg__max_evals, c_arg__lbfgs_memory, c_arg__cg_switch_threshold, c_arg__anderson_memory, c_arg__eps_init, c_arg__homotopy, c_arg__polish, c_arg__rel_step, c_arg__abs_step);
    return handle_result(res);
}

SEXP savvy_xsolver_minimize_r__impl(SEXP c_arg__par, SEXP c_arg__lower, SEXP c_arg__upper, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__hvp_cb, SEXP c_arg__has_hvp, SEXP c_arg__precond_cb, SEXP c_arg__has_precond_cb, SEXP c_arg__diag_precond, SEXP c_arg__method, SEXP c_arg__fd_kind, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__step_max, SEXP c_arg__max_iter, SEXP c_arg__max_evals, SEXP c_arg__lbfgs_memory, SEXP c_arg__max_cg_iter, SEXP c_arg__cg_tol_exp, SEXP c_arg__rel_step, SEXP c_arg__abs_step, SEXP c_arg__inv_hessian_lt) {
    SEXP res = savvy_xsolver_minimize_r__ffi(c_arg__par, c_arg__lower, c_arg__upper, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__hvp_cb, c_arg__has_hvp, c_arg__precond_cb, c_arg__has_precond_cb, c_arg__diag_precond, c_arg__method, c_arg__fd_kind, c_arg__grad_tol, c_arg__step_tol, c_arg__step_max, c_arg__max_iter, c_arg__max_evals, c_arg__lbfgs_memory, c_arg__max_cg_iter, c_arg__cg_tol_exp, c_arg__rel_step, c_arg__abs_step, c_arg__inv_hessian_lt);
    return handle_result(res);
}

SEXP savvy_xsolver_multistart_r__impl(SEXP c_arg__par, SEXP c_arg__lower, SEXP c_arg__upper, SEXP c_arg__sample_lower, SEXP c_arg__sample_upper, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__hvp_cb, SEXP c_arg__has_hvp, SEXP c_arg__precond_cb, SEXP c_arg__has_precond_cb, SEXP c_arg__diag_precond, SEXP c_arg__method, SEXP c_arg__fd_kind, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__step_max, SEXP c_arg__max_iter, SEXP c_arg__max_evals, SEXP c_arg__lbfgs_memory, SEXP c_arg__max_cg_iter, SEXP c_arg__cg_tol_exp, SEXP c_arg__rel_step, SEXP c_arg__abs_step, SEXP c_arg__inv_hessian_lt, SEXP c_arg__n_starts, SEXP c_arg__top_k, SEXP c_arg__sampling, SEXP c_arg__seed, SEXP c_arg__sobol_skip, SEXP c_arg__sample_radius, SEXP c_arg__explore_max_iter, SEXP c_arg__explore_max_evals, SEXP c_arg__explore_grad_tol, SEXP c_arg__pre_dedup_x_tol, SEXP c_arg__pre_dedup_f_tol, SEXP c_arg__post_dedup_x_tol, SEXP c_arg__post_dedup_f_tol) {
    SEXP res = savvy_xsolver_multistart_r__ffi(c_arg__par, c_arg__lower, c_arg__upper, c_arg__sample_lower, c_arg__sample_upper, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__hvp_cb, c_arg__has_hvp, c_arg__precond_cb, c_arg__has_precond_cb, c_arg__diag_precond, c_arg__method, c_arg__fd_kind, c_arg__grad_tol, c_arg__step_tol, c_arg__step_max, c_arg__max_iter, c_arg__max_evals, c_arg__lbfgs_memory, c_arg__max_cg_iter, c_arg__cg_tol_exp, c_arg__rel_step, c_arg__abs_step, c_arg__inv_hessian_lt, c_arg__n_starts, c_arg__top_k, c_arg__sampling, c_arg__seed, c_arg__sobol_skip, c_arg__sample_radius, c_arg__explore_max_iter, c_arg__explore_max_evals, c_arg__explore_grad_tol, c_arg__pre_dedup_x_tol, c_arg__pre_dedup_f_tol, c_arg__post_dedup_x_tol, c_arg__post_dedup_f_tol);
    return handle_result(res);
}

SEXP savvy_xsolver_path_r__impl(SEXP c_arg__par, SEXP c_arg__lower, SEXP c_arg__upper, SEXP c_arg__unit_l1_weights, SEXP c_arg__unit_l2_weights, SEXP c_arg__group_ids, SEXP c_arg__group_weights, SEXP c_arg__family, SEXP c_arg__nc_gamma, SEXP c_arg__nc_tau, SEXP c_arg__lla_steps, SEXP c_arg__lambdas, SEXP c_arg__n_lambda, SEXP c_arg__lambda_min_ratio, SEXP c_arg__strong_rule, SEXP c_arg__criterion, SEXP c_arg__ebic_gamma, SEXP c_arg__n_obs, SEXP c_arg__loglik_scale, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__hvp_cb, SEXP c_arg__has_hvp, SEXP c_arg__gram_cb, SEXP c_arg__has_gram, SEXP c_arg__method, SEXP c_arg__fd_kind, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__step_max, SEXP c_arg__max_iter, SEXP c_arg__max_evals, SEXP c_arg__lbfgs_memory, SEXP c_arg__cg_switch_threshold, SEXP c_arg__anderson_memory, SEXP c_arg__eps_init, SEXP c_arg__homotopy, SEXP c_arg__polish, SEXP c_arg__rel_step, SEXP c_arg__abs_step) {
    SEXP res = savvy_xsolver_path_r__ffi(c_arg__par, c_arg__lower, c_arg__upper, c_arg__unit_l1_weights, c_arg__unit_l2_weights, c_arg__group_ids, c_arg__group_weights, c_arg__family, c_arg__nc_gamma, c_arg__nc_tau, c_arg__lla_steps, c_arg__lambdas, c_arg__n_lambda, c_arg__lambda_min_ratio, c_arg__strong_rule, c_arg__criterion, c_arg__ebic_gamma, c_arg__n_obs, c_arg__loglik_scale, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__hvp_cb, c_arg__has_hvp, c_arg__gram_cb, c_arg__has_gram, c_arg__method, c_arg__fd_kind, c_arg__grad_tol, c_arg__step_tol, c_arg__step_max, c_arg__max_iter, c_arg__max_evals, c_arg__lbfgs_memory, c_arg__cg_switch_threshold, c_arg__anderson_memory, c_arg__eps_init, c_arg__homotopy, c_arg__polish, c_arg__rel_step, c_arg__abs_step);
    return handle_result(res);
}

SEXP savvy_xsolver_sobol_r__impl(SEXP c_arg__n, SEXP c_arg__dim, SEXP c_arg__seed, SEXP c_arg__skip) {
    SEXP res = savvy_xsolver_sobol_r__ffi(c_arg__n, c_arg__dim, c_arg__seed, c_arg__skip);
    return handle_result(res);
}


static const R_CallMethodDef CallEntries[] = {
    {"savvy_xsolver_abi_selftest__impl", (DL_FUNC) &savvy_xsolver_abi_selftest__impl, 4},
    {"savvy_xsolver_composite_r__impl", (DL_FUNC) &savvy_xsolver_composite_r__impl, 33},
    {"savvy_xsolver_minimize_r__impl", (DL_FUNC) &savvy_xsolver_minimize_r__impl, 24},
    {"savvy_xsolver_multistart_r__impl", (DL_FUNC) &savvy_xsolver_multistart_r__impl, 39},
    {"savvy_xsolver_path_r__impl", (DL_FUNC) &savvy_xsolver_path_r__impl, 41},
    {"savvy_xsolver_sobol_r__impl", (DL_FUNC) &savvy_xsolver_sobol_r__impl, 4},
    {NULL, NULL, 0}
};

void R_init_xsolver(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);

    // Functions for initialization, if any.
    savvy_init_xsolver__impl(dll);
}
