# xsolver 0.1.0

* Initial release of `xsolver-core` (`#![no_std] + alloc`,
  `#![forbid(unsafe_code)]`, clean-room MIT), `savvy` R bindings, and the
  versioned `xsolver_abi.h` (`v1`) C interface:
  * Smooth unconstrained & box-constrained solvers (`xsolver()`):
    `bfgs_hz` (Powell damped BFGS + Hager-Zhang Approximate-Wolfe line search),
    `lbfgs`, `lbfgs_b` (Bertsekas Two-Metric Projected L-BFGS),
    `newton_cg` (matrix-free preconditioned Steihaug-Toint Newton-CG),
    `tr_dogleg`, `tr_sr1`, and `ucminf` reference mode.
  * Composite, non-convex, and path solvers (`xs_composite()`, `xs_path()`):
    `prox_newton`, `fista_bb` (with safeguarded Type-II Anderson acceleration),
    `owlqn`, `tmpn_orthant`, and `pseudo_huber` homotopy with `MCP`/`SCAD` LLA,
    Strong-Rule screening, and `AICc`/`BIC`/`EBIC` selection.
  * Two-stage multi-start global optimization (`xs_multistart()`) consuming
    Sobol sequences (`sobol::sobol_points()`, `sobol::sobol_design()`) and
    deterministic stratified LHS.
  * `Forward`, `Central`, and 4th-order `Richardson4` finite-difference
    stencils when `gr = NULL`, plus optional `xgrad` and `lkj`
    interoperability.
