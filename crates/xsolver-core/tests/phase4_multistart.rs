use xsolver_core::{
    is_primitive_gf2, lhs_unit_colmajor, map_unit_to_coord, minimize_bounded, minimize_multistart,
    normal_icdf, sobol_unit_colmajor, BoxBounds, EvalError, FiniteDiffKind, FiniteDiffObjective,
    FnFgObjective, Method, MultistartOptions, SamplingMethod, SolveStatus, SolverOptions,
    SplitMix64, MAX_SOBOL_DIM, SOBOL_JOE_KUO_64,
};

#[test]
fn sobol_polynomials_primitive_and_2d_stratified() {
    let mut seen = Vec::with_capacity(SOBOL_JOE_KUO_64.len());
    for &(s, a, m_init) in &SOBOL_JOE_KUO_64 {
        assert!(is_primitive_gf2(s, a), "non-primitive ({s}, {a})");
        assert!(!seen.contains(&(s, a)), "duplicate polynomial ({s}, {a})");
        seen.push((s, a));
        for (k, &mk) in m_init.iter().take(s as usize).enumerate() {
            assert!(mk >= 1 && mk % 2 == 1 && (mk as u32) < (1u32 << (k + 1)));
        }
    }

    // 63 Sobol points (skip = 1) in 2D must hit 63 distinct cells of the 8x8 grid.
    let n = 63usize;
    let mut out = vec![0.0; n * 2];
    sobol_unit_colmajor(n, 2, 0, 1, &mut out).unwrap();
    let mut grid = [0usize; 64];
    for i in 0..n {
        let u0 = out[i];
        let u1 = out[n + i];
        assert!(u0 > 0.0 && u0 < 1.0 && u1 > 0.0 && u1 < 1.0);
        let c0 = (u0 * 8.0).floor() as usize;
        let c1 = (u1 * 8.0).floor() as usize;
        grid[c0 * 8 + c1] += 1;
    }
    assert_eq!(grid.iter().filter(|&&cnt| cnt == 1).count(), 63);

    // Digital shift keeps points strictly in (0, 1).
    sobol_unit_colmajor(64, MAX_SOBOL_DIM, 42, 1, &mut vec![0.0; 64 * MAX_SOBOL_DIM]).unwrap();
    let mut shifted = vec![0.0; 128 * 4];
    sobol_unit_colmajor(128, 4, 12345, 1, &mut shifted).unwrap();
    assert!(shifted.iter().all(|&u| u > 0.0 && u < 1.0));
}

#[test]
fn lhs_and_normal_icdf_and_coordinate_mapping() {
    let n = 50usize;
    let d = 80usize;
    let mut out = vec![0.0; n * d];
    lhs_unit_colmajor(n, d, 777, &mut out).unwrap();
    for j in 0..d {
        let mut bins = vec![0usize; n];
        for i in 0..n {
            let u = out[j * n + i];
            assert!(u > 0.0 && u < 1.0);
            bins[(u * (n as f64)).floor() as usize] += 1;
        }
        assert!(bins.iter().all(|&c| c == 1));
    }

    assert!((normal_icdf(0.5)).abs() < 1e-12);
    assert!((normal_icdf(0.975) - 1.959_963_984_540_054).abs() < 1e-8);
    for &u in &[1e-6, 0.01, 0.15, 0.37, 0.49] {
        assert!((normal_icdf(u) + normal_icdf(1.0 - u)).abs() < 1e-8);
    }

    let x_half = map_unit_to_coord(0.99, 0.0, 0.0, f64::INFINITY, 100.0);
    assert!(x_half.is_finite() && x_half > 0.0);
    let x_upper = map_unit_to_coord(0.01, 0.0, f64::NEG_INFINITY, 0.0, 100.0);
    assert!(x_upper.is_finite() && x_upper < 0.0);
}

#[test]
fn rastrigin_2d_and_styblinski_tang_6d_escape_local_minima() {
    let two_pi = 2.0 * core::f64::consts::PI;
    let mut rast = FnFgObjective::new(2, |x, g| {
        let mut f = 20.0;
        for i in 0..2 {
            f += x[i] * x[i] - 10.0 * (two_pi * x[i]).cos();
            g[i] = 2.0 * x[i] + 10.0 * two_pi * (two_pi * x[i]).sin();
        }
        Ok(f)
    });
    let lo2 = [-5.12; 2];
    let hi2 = [5.12; 2];
    let b2 = BoxBounds {
        lower: &lo2,
        upper: &hi2,
    };
    let x0 = [3.98, -3.98];
    let single = minimize_bounded(
        &mut rast,
        &x0,
        Some(b2),
        Method::Auto,
        &SolverOptions::default(),
    );
    assert!(single.f > 30.0, "got single.f={}", single.f);

    let ms_rast = minimize_multistart(
        &mut rast,
        &x0,
        Some(b2),
        Method::Auto,
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 64,
            top_k: 6,
            seed: 2026,
            ..Default::default()
        },
    );
    assert!(ms_rast.status.is_converged());
    assert!(ms_rast.best.f < 1e-10, "got f={}", ms_rast.best.f);
    assert!(ms_rast.best.x.iter().all(|&v| v.abs() < 1e-5));
    assert_eq!(ms_rast.sampling_used, SamplingMethod::Sobol);
    assert!(ms_rast.basins.iter().any(|b| b.multiplicity >= 1));

    // 6D Styblinski-Tang
    let mut st = FnFgObjective::new(6, |x, g| {
        let mut sum = 0.0;
        for i in 0..6 {
            let xi = x[i];
            sum += xi * xi * xi * xi - 16.0 * xi * xi + 5.0 * xi;
            g[i] = 0.5 * (4.0 * xi * xi * xi - 32.0 * xi + 5.0);
        }
        Ok(0.5 * sum)
    });
    let lo6 = [-5.0; 6];
    let hi6 = [5.0; 6];
    let b6 = BoxBounds {
        lower: &lo6,
        upper: &hi6,
    };
    let ms_st = minimize_multistart(
        &mut st,
        &[2.8; 6],
        Some(b6),
        Method::LbfgsB { memory: 10 },
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 64,
            top_k: 6,
            seed: 7,
            ..Default::default()
        },
    );
    assert!(ms_st.status.is_converged());
    assert!(ms_st.best.f < -234.99, "got f={}", ms_st.best.f);
    assert!(ms_st
        .best
        .x
        .iter()
        .all(|&v| (v + 2.903_534_027_77).abs() < 1e-4));
}

#[test]
fn himmelblau_discovers_all_four_distinct_minima() {
    let mut him = FnFgObjective::new(2, |x, g| {
        let a = x[0] * x[0] + x[1] - 11.0;
        let b = x[0] + x[1] * x[1] - 7.0;
        g[0] = 4.0 * x[0] * a + 2.0 * b;
        g[1] = 2.0 * a + 4.0 * x[1] * b;
        Ok(a * a + b * b)
    });
    let ms = minimize_multistart(
        &mut him,
        &[0.0, 0.0],
        None,
        Method::BfgsHz,
        &SolverOptions {
            grad_tol: 1e-8,
            ..Default::default()
        },
        &MultistartOptions {
            n_starts: 48,
            top_k: 12,
            sample_radius: 2.5,
            seed: 11,
            ..Default::default()
        },
    );
    assert!(ms.status.is_converged());
    assert!(ms.best.f < 1e-14);
    let stat_zero_basins = ms
        .basins
        .iter()
        .filter(|b| b.is_stationary && b.report.f < 1e-10)
        .count();
    assert_eq!(stat_zero_basins, 4, "basins: {:?}", ms.basins.len());
}

#[test]
fn domain_barrier_and_abort_and_x0_baseline_monotonicity() {
    let mut guarded = FnFgObjective::new(2, |x, g| {
        if x[0] > 1.5 {
            return Err(EvalError::DomainError);
        }
        g[0] = 2.0 * (x[0] - 0.5);
        g[1] = 2.0 * (x[1] + 0.5);
        Ok((x[0] - 0.5).powi(2) + (x[1] + 0.5).powi(2))
    });
    let ms_ok = minimize_multistart(
        &mut guarded,
        &[0.0, 0.0],
        None,
        Method::BfgsHz,
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 16,
            top_k: 3,
            sample_radius: 2.0,
            seed: 3,
            ..Default::default()
        },
    );
    assert!(ms_ok.status.is_converged() && ms_ok.best.f < 1e-10);

    // Abort must stop immediately.
    let mut calls = 0usize;
    let mut aborter = FnFgObjective::new(2, |x, g| {
        calls += 1;
        if calls >= 5 {
            return Err(EvalError::Aborted);
        }
        g[0] = 2.0 * x[0];
        g[1] = 2.0 * x[1];
        Ok(x[0] * x[0] + x[1] * x[1])
    });
    let ms_aborted = minimize_multistart(
        &mut aborter,
        &[1.0, 1.0],
        None,
        Method::BfgsHz,
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 8,
            top_k: 2,
            ..Default::default()
        },
    );
    assert_eq!(ms_aborted.status, SolveStatus::CallbackAborted);

    // x0 baseline guarantee even with top_k = 1
    let mut two_wells = FnFgObjective::new(1, |x, g| {
        let d1 = x[0];
        let d2 = x[0] - 10.0;
        let e1 = (-d1 * d1).exp();
        let e2 = 2.0 * (-d2 * d2).exp();
        g[0] = 2.0 * d1 * e1 + 2.0 * d2 * e2;
        Ok(-(e1 + e2))
    });
    let ms_x0 = minimize_multistart(
        &mut two_wells,
        &[9.9],
        None,
        Method::BfgsHz,
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 12,
            top_k: 1,
            seed: 1,
            ..Default::default()
        },
    );
    assert!(ms_x0.best.f <= -1.999);
}

#[test]
fn regression_phase4_consensus_fixes() {
    // 1. SplitMix64::next_open01 strictly in (0, 1)
    let mut rng = SplitMix64::new(0);
    for _ in 0..50_000 {
        let u = rng.next_open01();
        assert!(u > 0.0 && u < 1.0 && u.is_finite());
    }

    // 2. Half-bounded near-boundary continuity & no Inf at extreme bounds
    let x_near = map_unit_to_coord(0.95, 1e-12, 0.0, f64::INFINITY, 1.0);
    assert!(x_near.is_finite() && x_near > 0.05);
    let x_ext = map_unit_to_coord(0.999, -1e308, -1e308, f64::INFINITY, 1.0);
    assert!(x_ext.is_finite());

    // 3. FiniteDiffObjective total_f_evals must equal actual objective calls (no O(S^2) overcount)
    let actual_calls = core::cell::Cell::new(0usize);
    let mut fd_obj = FiniteDiffObjective::new(
        2,
        |x| {
            actual_calls.set(actual_calls.get() + 1);
            Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2))
        },
        FiniteDiffKind::Forward,
        1e-6,
        1e-8,
    );
    let ms_fd = minimize_multistart(
        &mut fd_obj,
        &[3.0, -4.0],
        None,
        Method::BfgsHz,
        &SolverOptions::default(),
        &MultistartOptions {
            n_starts: 16,
            top_k: 4,
            seed: 5,
            ..Default::default()
        },
    );
    assert!(ms_fd.status.is_converged());
    assert_eq!(ms_fd.total_f_evals, actual_calls.get());
    // 4. Stage-1 multiplicity propagation: all 16 starts converge to the unique convex basin
    assert_eq!(ms_fd.basins.len(), 1);
    assert_eq!(ms_fd.basins[0].multiplicity, 16);
}
