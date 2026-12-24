#![cfg(feature = "std")]

use xsolver::{
    minimize_multistart_parallel, resolve_worker_threads, BoxBounds, FnFgObjective, Method,
    MultistartOptions, SamplingMethod, SolverOptions,
};

#[allow(clippy::type_complexity)]
fn make_styblinski_5d() -> FnFgObjective<impl FnMut(&[f64], &mut [f64]) -> Result<f64, xsolver::EvalError>> {
    FnFgObjective::new(5, move |x, g| {
        let mut s = 0.0;
        for i in 0..5 {
            let xi = x[i];
            s += xi * xi * xi * xi - 16.0 * xi * xi + 5.0 * xi;
            g[i] = 0.5 * (4.0 * xi * xi * xi - 32.0 * xi + 5.0);
        }
        Ok(0.5 * s)
    })
}

#[test]
fn parallel_multistart_is_bitwise_identical_across_threads() {
    let lo = [-5.0; 5];
    let hi = [5.0; 5];
    let bounds = Some(BoxBounds {
        lower: &lo,
        upper: &hi,
    });
    let x0 = [2.8, 2.8, -2.5, 2.8, 2.8];
    let sopts = SolverOptions::default();

    let r1 = minimize_multistart_parallel(
        make_styblinski_5d,
        &x0,
        bounds,
        Method::Auto,
        &sopts,
        &MultistartOptions {
            n_starts: 48,
            top_k: 5,
            seed: 99,
            n_threads: 1,
            ..Default::default()
        },
    );
    let r2 = minimize_multistart_parallel(
        make_styblinski_5d,
        &x0,
        bounds,
        Method::Auto,
        &sopts,
        &MultistartOptions {
            n_starts: 48,
            top_k: 5,
            seed: 99,
            n_threads: 2,
            ..Default::default()
        },
    );
    let r4 = minimize_multistart_parallel(
        make_styblinski_5d,
        &x0,
        bounds,
        Method::Auto,
        &sopts,
        &MultistartOptions {
            n_starts: 48,
            top_k: 5,
            seed: 99,
            n_threads: 4,
            ..Default::default()
        },
    );

    assert!(r1.status.is_converged() && r1.best.f < -195.8, "got f={}", r1.best.f);
    for r in [&r2, &r4] {
        assert_eq!(r1.best.f.to_bits(), r.best.f.to_bits());
        assert_eq!(r1.total_f_evals, r.total_f_evals);
        assert_eq!(r1.basins.len(), r.basins.len());
        for (a, b) in r1.best.x.iter().zip(r.best.x.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (ba, bb) in r1.basins.iter().zip(r.basins.iter()) {
            assert_eq!(ba.start_index, bb.start_index);
            assert_eq!(ba.multiplicity, bb.multiplicity);
            assert_eq!(ba.report.f.to_bits(), bb.report.f.to_bits());
        }
    }
}

#[test]
fn lhs_70d_parallel_determinism_and_core_limit_clamping() {
    let x0 = vec![1.5; 70];
    let sopts = SolverOptions {
        max_iter: 120,
        max_evals: 400,
        ..Default::default()
    };
    let make_70d = || {
        FnFgObjective::new(70, |x, g| {
            let mut s = 0.0;
            for i in 0..70 {
                let d = x[i] - 0.25;
                s += d * d;
                g[i] = 2.0 * d;
            }
            Ok(s)
        })
    };
    let r1 = minimize_multistart_parallel(
        make_70d,
        &x0,
        None,
        Method::Lbfgs { memory: 10 },
        &sopts,
        &MultistartOptions {
            n_starts: 12,
            top_k: 3,
            seed: 55,
            n_threads: 1,
            ..Default::default()
        },
    );
    let r2 = minimize_multistart_parallel(
        make_70d,
        &x0,
        None,
        Method::Lbfgs { memory: 10 },
        &sopts,
        &MultistartOptions {
            n_starts: 12,
            top_k: 3,
            seed: 55,
            n_threads: 2,
            ..Default::default()
        },
    );
    assert_eq!(r1.sampling_used, SamplingMethod::Lhs);
    assert_eq!(r1.best.f.to_bits(), r2.best.f.to_bits());
    assert_eq!(r1.total_f_evals, r2.total_f_evals);

    assert_eq!(resolve_worker_threads(4, false), 1);
    std::env::set_var("_R_CHECK_LIMIT_CORES_", "TRUE");
    assert!(resolve_worker_threads(8, true) <= 2);
    std::env::remove_var("_R_CHECK_LIMIT_CORES_");
}
