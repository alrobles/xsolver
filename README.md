# xsolver

Clean-room MIT numerical optimization suite implemented in stable Rust
(`#![no_std] + alloc`, `#![forbid(unsafe_code)]` in `xsolver-core`) with
zero-copy `savvy` R bindings and a versioned C ABI (`inst/include/xsolver_abi.h`).

## Solvers & Capabilities

- **Smooth Unconstrained & Box-Constrained (`xsolver()`)**:
  - `bfgs_hz`: Dense BFGS with Powell damped updates and Hager–Zhang (2006)
    bracketed Approximate-Wolfe line search.
  - `lbfgs`: $O(mn)$ ring-buffer Two-Loop L-BFGS.
  - `lbfgs_b`: Bertsekas Two-Metric Projected L-BFGS (`TMPN-LBFGS`).
  - `newton_cg`: Matrix-free preconditioned Steihaug–Toint Newton-CG.
  - `tr_dogleg`: Ellipsoidal Powell Dogleg trust-region over dense SPD $B_k$.
  - `tr_sr1`: Symmetric Rank-1 (`SR1`/`L-SR1`) Steihaug-CG trust-region.
  - `ucminf`: Clean-room `UCMINF` reference mode.
- **Composite / Regularized & Path (`xs_composite()`, `xs_path()`)**:
  - `prox_newton`, `fista_bb` (with safeguarded Type-II Anderson acceleration),
    `owlqn`, `tmpn_orthant`, and `pseudo_huber` homotopy supporting $L_1$,
    Elastic-Net, Group-Lasso, `ispline` non-negativity, `MCP`/`SCAD` LLA,
    Strong-Rule screening, and `AIC`/`AICc`/`BIC`/`EBIC` selection.
- **Global Multi-Start (`xs_multistart()`)**:
  - Two-stage exploration + basin deduplication + full-tolerance polishing
    consuming Sobol sequences (`sobol::sobol_points()` / `sobol::sobol_design()`)
    and deterministic stratified LHS.
- **Native C ABI (`LinkingTo: xsolver`)**:
  - `R_RegisterCCallable("xsolver", "xsolver_abi_v1", ...)` declared in
    `inst/include/xsolver_abi.h`.

## Quick Example

```r
library(xsolver)

rosen_f <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
rosen_g <- function(x) c(-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2),
                         200 * (x[2] - x[1]^2))
xsolver(c(-1.2, 1.0), rosen_f, rosen_g, method = "bfgs_hz")
```

## License

MIT
