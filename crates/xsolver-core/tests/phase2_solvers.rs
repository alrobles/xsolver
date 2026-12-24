use xsolver_core::{
    minimize_bounded, minimize_newton_cg, BoxBounds, DiagonalPreconditioner, EvalError,
    FnFgObjective, FnHvpObjective, FnPreconditioner, IdentityPreconditioner, Method, SolveStatus,
    SolverOptions,
};

#[test]
fn lbfgsb_and_newton_cg_box_rosenbrock_active_bounds() {
    let mut obj = FnFgObjective::new(2, |x, g| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        g[0] = -2.0 * a - 400.0 * x[0] * b;
        g[1] = 200.0 * b;
        Ok(a * a + 100.0 * b * b)
    });
    let lower = [-2.0, -2.0];
    let upper = [0.5, 2.0];
    let bounds = BoxBounds {
        lower: &lower,
        upper: &upper,
    };
    let opts = SolverOptions {
        grad_tol: 1e-8,
        max_iter: 400,
        max_evals: 2000,
        ..Default::default()
    };

    // Start outside [l, u] to verify automatic initial projection
    let r_lbfgsb = minimize_bounded(
        &mut obj,
        &[3.0, -5.0],
        Some(bounds),
        Method::LbfgsB { memory: 10 },
        &opts,
    );
    assert!(r_lbfgsb.status.is_converged(), "status {:?}", r_lbfgsb.status);
    assert!((r_lbfgsb.x[0] - 0.5).abs() < 1e-6);
    assert!((r_lbfgsb.x[1] - 0.25).abs() < 1e-5);
    assert_eq!(r_lbfgsb.n_active_bounds, 1);

    // Same problem with FiniteDiffHvp via minimize_bounded(..., Method::NewtonCg)
    let r_ncg = minimize_bounded(&mut obj, &[3.0, -5.0], Some(bounds), Method::NewtonCg, &opts);
    assert!(r_ncg.status.is_converged(), "status {:?}", r_ncg.status);
    assert!((r_ncg.x[0] - 0.5).abs() < 1e-6);
    assert!((r_ncg.x[1] - 0.25).abs() < 1e-5);
}

#[test]
fn lbfgsb_scales_to_200d_box_constrained_rosenbrock() {
    let n = 200;
    let mut x0 = Vec::with_capacity(n);
    for _ in 0..(n / 2) {
        x0.push(-1.2);
        x0.push(1.0);
    }
    let lower = vec![-2.0; n];
    let mut upper = vec![2.0; n];
    upper[0] = 0.5;
    upper[2] = 0.5;
    let bounds = BoxBounds {
        lower: &lower,
        upper: &upper,
    };
    let mut obj = FnFgObjective::new(n, |x, g| {
        let mut f = 0.0;
        for i in 0..(n / 2) {
            let x1 = x[2 * i];
            let x2 = x[2 * i + 1];
            let a = 1.0 - x1;
            let b = x2 - x1 * x1;
            f += a * a + 100.0 * b * b;
            g[2 * i] = -2.0 * a - 400.0 * x1 * b;
            g[2 * i + 1] = 200.0 * b;
        }
        Ok(f)
    });
    let opts = SolverOptions {
        grad_tol: 1e-6,
        max_iter: 600,
        max_evals: 3000,
        ..Default::default()
    };
    let rep = minimize_bounded(&mut obj, &x0, Some(bounds), Method::Auto, &opts);
    assert!(rep.status.is_converged(), "status {:?}", rep.status);
    assert!((rep.x[0] - 0.5).abs() < 1e-5);
    assert!((rep.x[2] - 0.5).abs() < 1e-5);
}

#[test]
fn newton_cg_preconditioner_reduces_hvps_and_escapes_saddle() {
    // 1. Ill-conditioned quadratic: diagonal preconditioner cuts HVPs dramatically
    let n = 16;
    let diag: Vec<f64> = (0..n).map(|i| 10.0_f64.powi((i % 7) as i32)).collect();
    let mut quad = FnHvpObjective::new(
        n,
        |x, g| {
            let mut f = 0.0;
            for i in 0..n {
                f += 0.5 * diag[i] * x[i] * x[i];
                g[i] = diag[i] * x[i];
            }
            Ok(f)
        },
        |_x, v, hv| {
            for i in 0..n {
                hv[i] = diag[i] * v[i];
            }
            Ok(())
        },
    );
    let x0 = vec![1.0; n];
    let opts = SolverOptions {
        grad_tol: 1e-8,
        ..Default::default()
    };
    let mut eye = IdentityPreconditioner;
    let r_eye = minimize_newton_cg(&mut quad, &x0, None, &mut eye, &opts);

    let mut jacobi = DiagonalPreconditioner::new(&diag).unwrap();
    let r_jac = minimize_newton_cg(&mut quad, &x0, None, &mut jacobi, &opts);
    assert!(r_eye.status.is_converged() && r_jac.status.is_converged());
    assert!(
        r_jac.hvp_evals <= 2 && r_jac.hvp_evals < r_eye.hvp_evals,
        "jacobi={} eye={}",
        r_jac.hvp_evals,
        r_eye.hvp_evals
    );

    // 2. Nonconvex saddle escape with analytic HvpObjective + FnPreconditioner
    let mut sad = FnHvpObjective::new(
        2,
        |x, g| {
            g[0] = x[0].powi(3) - x[0];
            g[1] = x[1].powi(3) + 2.0 * x[1];
            Ok(0.25 * (x[0].powi(4) + x[1].powi(4)) - 0.5 * x[0] * x[0] + x[1] * x[1])
        },
        |x, v, hv| {
            hv[0] = (3.0 * x[0] * x[0] - 1.0) * v[0];
            hv[1] = (3.0 * x[1] * x[1] + 2.0) * v[1];
            Ok(())
        },
    );
    let mut custom_p = FnPreconditioner::new(|r, z| {
        z.copy_from_slice(r);
        Ok(())
    });
    let r_sad = minimize_newton_cg(
        &mut sad,
        &[1e-3, 0.5],
        None,
        &mut custom_p,
        &SolverOptions {
            grad_tol: 1e-8,
            step_max: 1.0,
            ..Default::default()
        },
    );
    assert!(r_sad.status.is_converged());
    assert!((r_sad.f + 0.25).abs() < 1e-10);
}

#[test]
fn box_edge_cases_fixed_narrow_and_invalid_bounds() {
    // 1. Invalid bounds l > u -> InvalidInput(-3)
    let mut obj = FnFgObjective::new(2, |x, g| {
        g[0] = x[0];
        g[1] = x[1];
        Ok(0.5 * (x[0] * x[0] + x[1] * x[1]))
    });
    let bad = BoxBounds {
        lower: &[1.0, 0.0],
        upper: &[0.0, 1.0],
    };
    assert_eq!(
        minimize_bounded(
            &mut obj,
            &[0.5, 0.5],
            Some(bad),
            Method::LbfgsB { memory: 5 },
            &SolverOptions::default()
        )
        .status,
        SolveStatus::InvalidInput(-3)
    );

    // 2. Fixed coordinate l_0 == u_0 == 2.0
    let fixed_b = BoxBounds {
        lower: &[2.0, -5.0],
        upper: &[2.0, 5.0],
    };
    let r_fix = minimize_bounded(
        &mut obj,
        &[0.0, 3.0],
        Some(fixed_b),
        Method::LbfgsB { memory: 5 },
        &SolverOptions::default(),
    );
    assert!(r_fix.status.is_converged());
    assert!((r_fix.x[0] - 2.0).abs() < 1e-12 && r_fix.x[1].abs() < 1e-6);

    // 3. Narrow-box directional KKT guard: box [0, 1e-8] with grad_tol = 1e-6
    // Min of (x - 5)^2 on [0, 1e-8] is at x = 1e-8, NOT at x = 0 (where g = -10).
    let mut obj1 = FnFgObjective::new(1, |x, g| {
        g[0] = 2.0 * (x[0] - 5.0);
        Ok((x[0] - 5.0).powi(2))
    });
    let narrow = BoxBounds {
        lower: &[0.0],
        upper: &[1e-8],
    };
    let r_narrow = minimize_bounded(
        &mut obj1,
        &[0.0],
        Some(narrow),
        Method::LbfgsB { memory: 4 },
        &SolverOptions {
            grad_tol: 1e-6,
            ..Default::default()
        },
    );
    assert!(r_narrow.status.is_converged());
    assert!((r_narrow.x[0] - 1e-8).abs() < 1e-12, "x={}", r_narrow.x[0]);

    // 4. Aborted error in HvpObjective propagates cleanly
    let mut ab = FnHvpObjective::new(
        2,
        |_x, g| {
            g[0] = 1.0;
            g[1] = 1.0;
            Ok(0.0)
        },
        |_x, _v, _hv| Err(EvalError::Aborted),
    );
    let mut eye = IdentityPreconditioner;
    assert_eq!(
        minimize_newton_cg(&mut ab, &[0.0, 0.0], None, &mut eye, &SolverOptions::default()).status,
        SolveStatus::CallbackAborted
    );
}

#[test]
fn regression_phase2_consensus_fixes() {
    use xsolver_core::{minimize_bounded, FiniteDiffHvp, Preconditioner};

    // 1. FiniteDiffHvp tracks HVP perturbation eval_fg calls and survives rejected TR steps
    let mut obj = FnFgObjective::new(2, |x, g| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        g[0] = -2.0 * a - 400.0 * x[0] * b;
        g[1] = 200.0 * b;
        Ok(a * a + 100.0 * b * b)
    });
    let mut fd_hvp = FiniteDiffHvp::new(&mut obj);
    let mut eye = IdentityPreconditioner;
    let r_fd = minimize_newton_cg(
        &mut fd_hvp,
        &[-1.2, 1.0],
        None,
        &mut eye,
        &SolverOptions {
            grad_tol: 1e-7,
            step_max: 0.5, // forces early trust-region rejections
            ..Default::default()
        },
    );
    assert!(r_fd.status.is_converged(), "status {:?}", r_fd.status);
    assert!(r_fd.f_evals > r_fd.iterations + r_fd.hvp_evals);

    // 2. DiagonalPreconditioner rejects mismatched slice lengths
    let mut dp = DiagonalPreconditioner::new(&[1.0, 2.0]).unwrap();
    let mut z = [0.0; 2];
    assert!(dp.apply(&[1.0], &mut z).is_err());

    // 3. Bounded NewtonCg: large outward active gradient does NOT crush free step
    let mut out_obj = FnHvpObjective::new(
        2,
        |x, g| {
            g[0] = 1e6;
            g[1] = x[1] - 3.0;
            Ok(1e6 * x[0] + 0.5 * (x[1] - 3.0).powi(2))
        },
        |_x, v, hv| {
            hv[0] = 0.0;
            hv[1] = v[1];
            Ok(())
        },
    );
    let b = BoxBounds {
        lower: &[0.0, -10.0],
        upper: &[10.0, 10.0],
    };
    let r_b = minimize_newton_cg(
        &mut out_obj,
        &[0.0, 0.0],
        Some(b),
        &mut eye,
        &SolverOptions {
            step_max: 10.0,
            grad_tol: 1e-8,
            ..Default::default()
        },
    );
    assert!(r_b.status.is_converged());
    assert!((r_b.x[0] - 0.0).abs() < 1e-12 && (r_b.x[1] - 3.0).abs() < 1e-6);
    assert_eq!(r_b.n_active_bounds, 1);

    // 4. Unconstrained NewtonCg with anisotropic DiagonalPreconditioner grows small delta via M-norm
    let mut aniso = FnHvpObjective::new(
        2,
        |x, g| {
            g[0] = 100.0 * x[0];
            g[1] = 0.01 * x[1];
            Ok(50.0 * x[0] * x[0] + 0.005 * x[1] * x[1])
        },
        |_x, v, hv| {
            hv[0] = 100.0 * v[0];
            hv[1] = 0.01 * v[1];
            Ok(())
        },
    );
    let mut d_aniso = DiagonalPreconditioner::new(&[100.0, 0.01]).unwrap();
    let r_an = minimize_newton_cg(
        &mut aniso,
        &[2.0, 2.0],
        None,
        &mut d_aniso,
        &SolverOptions {
            step_max: 5.0,
            grad_tol: 1e-8,
            ..Default::default()
        },
    );
    assert!(r_an.status.is_converged());
    assert!(r_an.hvp_evals <= 4);

    // 5. cg_tol_exp validated in Rust
    let bad_cg = SolverOptions {
        cg_tol_exp: 0.0,
        ..Default::default()
    };
    assert_eq!(
        minimize_bounded(&mut obj, &[1.0, 1.0], None, Method::NewtonCg, &bad_cg).status,
        SolveStatus::InvalidInput(-5)
    );
}
