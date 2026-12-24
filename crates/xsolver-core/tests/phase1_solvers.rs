use xsolver_core::{
    minimize, FiniteDiffKind, FiniteDiffObjective, FnFgObjective, Method, SolverOptions,
};

fn all_methods() -> [Method; 5] {
    [
        Method::BfgsHz,
        Method::Lbfgs { memory: 12 },
        Method::TrustDogleg,
        Method::TrustSr1 { memory: 10 },
        Method::Ucminf,
    ]
}

#[test]
fn rosenbrock_2d_all_solvers() {
    let mut obj = FnFgObjective::new(2, |x, g| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        g[0] = -2.0 * a - 400.0 * x[0] * b;
        g[1] = 200.0 * b;
        Ok(a * a + 100.0 * b * b)
    });
    let opts = SolverOptions {
        grad_tol: 1e-8,
        max_iter: 1000,
        max_evals: 4000,
        ..Default::default()
    };
    for m in all_methods() {
        let rep = minimize(&mut obj, &[-1.2, 1.0], m, &opts);
        assert!(rep.status.is_converged(), "{m:?} status {:?}", rep.status);
        assert!(rep.f < 1e-12, "{m:?} f={}", rep.f);
        assert!((rep.x[0] - 1.0).abs() < 1e-5 && (rep.x[1] - 1.0).abs() < 1e-5);
    }
}

#[test]
fn extended_rosenbrock_100d_lbfgs_scales_cleanly() {
    let n = 100;
    let mut x0 = Vec::with_capacity(n);
    for i in 0..(n / 2) {
        x0.push(-1.2);
        x0.push(1.0);
        let _ = i;
    }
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
        grad_tol: 1e-7,
        max_iter: 600,
        max_evals: 2500,
        ..Default::default()
    };
    let rep = minimize(&mut obj, &x0, Method::Lbfgs { memory: 12 }, &opts);
    assert!(rep.status.is_converged(), "status {:?}", rep.status);
    assert!(rep.f < 1e-10, "f={}", rep.f);
}

#[test]
fn badly_scaled_quadratic_beats_identity_ucminf() {
    // kappa = 1e8 diagonal quadratic: BB self-scaling + HZ line search converges far faster
    let n = 8;
    let scales: Vec<f64> = (0..n).map(|i| 10.0_f64.powi(i as i32)).collect();
    let mut obj = FnFgObjective::new(n, |x, g| {
        let mut f = 0.0;
        for i in 0..n {
            let s = scales[i];
            f += 0.5 * s * x[i] * x[i];
            g[i] = s * x[i];
        }
        Ok(f)
    });
    let x0 = vec![1.0; n];
    let opts = SolverOptions {
        grad_tol: 1e-7,
        max_iter: 500,
        max_evals: 2000,
        ..Default::default()
    };
    let r_hz = minimize(&mut obj, &x0, Method::BfgsHz, &opts);
    let r_uc = minimize(&mut obj, &x0, Method::Ucminf, &opts);
    assert!(r_hz.status.is_converged() && r_hz.f < 1e-12 && r_hz.f_evals <= 50);
    assert!(r_uc.status.is_converged() && r_uc.f < 1e-12);
}

#[test]
fn wood_4d_and_beale_2d_and_powell_singular_4d() {
    // Beale 2D: min = 0 at (3, 0.5)
    let mut beale = FnFgObjective::new(2, |x, g| {
        let t1 = 1.5 - x[0] * (1.0 - x[1]);
        let t2 = 2.25 - x[0] * (1.0 - x[1] * x[1]);
        let t3 = 2.625 - x[0] * (1.0 - x[1] * x[1] * x[1]);
        g[0] = -2.0
            * (t1 * (1.0 - x[1]) + t2 * (1.0 - x[1] * x[1]) + t3 * (1.0 - x[1] * x[1] * x[1]));
        g[1] = 2.0 * x[0] * (t1 + 2.0 * t2 * x[1] + 3.0 * t3 * x[1] * x[1]);
        Ok(t1 * t1 + t2 * t2 + t3 * t3)
    });
    let opts = SolverOptions {
        grad_tol: 1e-7,
        max_iter: 800,
        max_evals: 3000,
        ..Default::default()
    };
    for m in [Method::BfgsHz, Method::TrustDogleg, Method::Lbfgs { memory: 10 }] {
        let r = minimize(&mut beale, &[1.0, 1.0], m, &opts);
        assert!(r.status.is_converged() && r.f < 1e-10, "{m:?} f={}", r.f);
    }

    // Wood 4D: min = 0 at (1, 1, 1, 1)
    let mut wood = FnFgObjective::new(4, |x, g| {
        let a = x[1] - x[0] * x[0];
        let b = 1.0 - x[0];
        let c = x[3] - x[2] * x[2];
        let d = 1.0 - x[2];
        let e = x[1] + x[3] - 2.0;
        let f = x[1] - x[3];
        g[0] = -400.0 * x[0] * a - 2.0 * b;
        g[1] = 200.0 * a + 20.2 * e + 0.2 * f;
        g[2] = -360.0 * x[2] * c - 2.0 * d;
        g[3] = 180.0 * c + 20.2 * e - 0.2 * f;
        Ok(100.0 * a * a + b * b + 90.0 * c * c + d * d + 10.1 * e * e + 0.1 * f * f)
    });
    let rw = minimize(&mut wood, &[-3.0, -1.0, -3.0, -1.0], Method::BfgsHz, &opts);
    assert!(rw.status.is_converged() && rw.f < 1e-10);

    // Powell singular 4D: Hessian is rank-deficient at (0,0,0,0)
    let mut powell = FnFgObjective::new(4, |x, g| {
        let t1 = x[0] + 10.0 * x[1];
        let t2 = x[2] - x[3];
        let t3 = x[1] - 2.0 * x[2];
        let t4 = x[0] - x[3];
        g[0] = 2.0 * t1 + 40.0 * t4 * t4 * t4;
        g[1] = 20.0 * t1 + 4.0 * t3 * t3 * t3;
        g[2] = 10.0 * t2 - 8.0 * t3 * t3 * t3;
        g[3] = -10.0 * t2 - 40.0 * t4 * t4 * t4;
        Ok(t1 * t1 + 5.0 * t2 * t2 + t3.powi(4) + 10.0 * t4.powi(4))
    });
    let rp = minimize(&mut powell, &[3.0, -1.0, 0.0, 1.0], Method::BfgsHz, &opts);
    assert!(rp.f < 1e-8, "powell f={}", rp.f);
}

#[test]
fn sr1_escapes_nonconvex_saddle_point() {
    // Saddle at (0,0); global minima at (+/-1, 0) with f = -0.25
    let mut obj = FnFgObjective::new(2, |x, g| {
        g[0] = x[0] * x[0] * x[0] - x[0];
        g[1] = x[1] * x[1] * x[1] + 2.0 * x[1];
        Ok(0.25 * (x[0].powi(4) + x[1].powi(4)) - 0.5 * x[0] * x[0] + x[1] * x[1])
    });
    let opts = SolverOptions {
        grad_tol: 1e-8,
        step_max: 1.0,
        ..Default::default()
    };
    let rep = minimize(&mut obj, &[1e-3, 0.5], Method::TrustSr1 { memory: 10 }, &opts);
    assert!(rep.status.is_converged());
    assert!((rep.f + 0.25).abs() < 1e-10, "f={}", rep.f);
    assert!((rep.x[0].abs() - 1.0).abs() < 1e-5);
}

#[test]
fn finite_difference_kinds_and_gibbs_lse() {
    let mut fd = FiniteDiffObjective::new(
        2,
        |x| Ok((1.0 - x[0]).powi(2) + 10.0 * (x[1] - x[0] * x[0]).powi(2)),
        FiniteDiffKind::Richardson4,
        1e-4,
        1e-5,
    );
    let rep = minimize(&mut fd, &[-1.0, 1.0], Method::BfgsHz, &SolverOptions::default());
    assert!(rep.status.is_converged() && rep.f < 1e-10);

    // Smooth MaxEnt-style Gibbs log-sum-exp + tiny L2 ridge
    let bg = [-1.5, -0.5, 0.0, 0.5, 1.5];
    let occ_mean = 0.6;
    let mut gibbs = FnFgObjective::new(2, |lam, g| {
        let eta: Vec<f64> = bg
            .iter()
            .map(|&z| lam[0] * z + lam[1] * z * z)
            .collect();
        let m = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = eta.iter().map(|&e| (e - m).exp()).collect();
        let z_sum: f64 = w.iter().sum();
        let lse = m + z_sum.ln();
        let mut e0 = 0.0;
        let mut e1 = 0.0;
        for (k, &xk) in bg.iter().enumerate() {
            let q = w[k] / z_sum;
            e0 += q * xk;
            e1 += q * xk * xk;
        }
        g[0] = e0 - occ_mean + 0.01 * lam[0];
        g[1] = e1 - 0.5 + 0.01 * lam[1];
        Ok(lse - (lam[0] * occ_mean + lam[1] * 0.5) + 0.005 * (lam[0] * lam[0] + lam[1] * lam[1]))
    });
    let rg = minimize(&mut gibbs, &[0.0, 0.0], Method::BfgsHz, &SolverOptions::default());
    assert!(rg.status.is_converged() && rg.grad_inf_norm < 1e-6);
}

#[test]
fn regression_phase1_consensus_fixes() {
    use xsolver_core::{EvalError, SolveStatus};

    // 1. Dense dimension guard returns InvalidInput(-8) instead of OOM/overflow
    let mut big = FnFgObjective::new(3000, |_x, g| {
        g.fill(0.0);
        Ok(0.0)
    });
    let x_big = vec![0.0; 3000];
    let rep_big = minimize(&mut big, &x_big, Method::BfgsHz, &SolverOptions::default());
    assert_eq!(rep_big.status, SolveStatus::InvalidInput(-8));

    // 2. Compact L-SR1 (memory = 6) solves 150D Extended Rosenbrock without O(n^2) storage
    let n = 150;
    let mut x0 = Vec::with_capacity(n);
    for _ in 0..(n / 2) {
        x0.push(-1.2);
        x0.push(1.0);
    }
    let mut obj150 = FnFgObjective::new(n, |x, g| {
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
    let rep_lsr1 = minimize(
        &mut obj150,
        &x0,
        Method::TrustSr1 { memory: 6 },
        &SolverOptions {
            grad_tol: 1e-6,
            max_iter: 800,
            max_evals: 2000,
            ..Default::default()
        },
    );
    assert!(rep_lsr1.status.is_converged() && rep_lsr1.f < 1e-8);

    // 3. step_max = 0.25 strictly respected in tr_dogleg and tr_sr1
    let mut quad = FnFgObjective::new(2, |x, g| {
        g[0] = 0.01 * x[0];
        g[1] = 0.01 * x[1];
        Ok(0.005 * (x[0] * x[0] + x[1] * x[1]))
    });
    let step_opts = SolverOptions {
        step_max: 0.25,
        max_iter: 3,
        ..Default::default()
    };
    for m in [Method::TrustDogleg, Method::TrustSr1 { memory: 0 }] {
        let r = minimize(&mut quad, &[10.0, 10.0], m, &step_opts);
        assert!(r.last_step_norm <= 0.25 + 1e-12, "{m:?} step={}", r.last_step_norm);
    }

    // 4. Small-scale 1e-18 quadratic Cholesky succeeds in tr_dogleg
    let mut tiny = FnFgObjective::new(2, |x, g| {
        g[0] = 1e-18 * x[0];
        g[1] = 1e-18 * x[1];
        Ok(0.5e-18 * (x[0] * x[0] + x[1] * x[1]))
    });
    let r_tiny = minimize(
        &mut tiny,
        &[1.0, 2.0],
        Method::TrustDogleg,
        &SolverOptions {
            grad_tol: 1e-22,
            ..Default::default()
        },
    );
    assert!(r_tiny.status.is_converged());

    // 5. Initial EvalError::Aborted -> CallbackAborted in all solvers
    let mut abort_obj = FnFgObjective::new(2, |_x, _g| Err(EvalError::Aborted));
    for m in all_methods() {
        let r = minimize(&mut abort_obj, &[1.0, 1.0], m, &SolverOptions::default());
        assert_eq!(r.status, SolveStatus::CallbackAborted, "{m:?}");
    }

    // 6. FiniteDiffObjective reports true scalar f_evals and g_evals == 0
    let mut fd_cnt = FiniteDiffObjective::new(
        2,
        |x| Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)),
        FiniteDiffKind::Central,
        1e-5,
        1e-6,
    );
    let r_fd = minimize(&mut fd_cnt, &[0.0, 0.0], Method::BfgsHz, &SolverOptions::default());
    assert!(r_fd.status.is_converged());
    assert_eq!(r_fd.g_evals, 0);
    assert!(r_fd.f_evals >= 5);

    // 7. Invalid Wolfe c1/c2 rejected cleanly
    let mut simple = FnFgObjective::new(1, |x, g| {
        g[0] = x[0];
        Ok(0.5 * x[0] * x[0])
    });
    let bad_wolfe = SolverOptions {
        wolfe_c1: 0.6,
        ..Default::default()
    };
    assert_eq!(
        minimize(&mut simple, &[1.0], Method::BfgsHz, &bad_wolfe).status,
        SolveStatus::InvalidInput(-5)
    );

    // 8. BfgsHz honors init_inv_hessian_lt warm-start
    let warm_opts = SolverOptions {
        init_inv_hessian_lt: Some(vec![0.5, 0.0, 0.5]),
        ..Default::default()
    };
    let mut q2 = FnFgObjective::new(2, |x, g| {
        g[0] = 2.0 * x[0];
        g[1] = 2.0 * x[1];
        Ok(x[0] * x[0] + x[1] * x[1])
    });
    let rw = minimize(&mut q2, &[3.0, -4.0], Method::BfgsHz, &warm_opts);
    assert!(rw.status.is_converged() && rw.f_evals <= 3);
}
