#![no_std]
extern crate alloc;

use xsolver_core::{
    minimize, minimize_bounded, minimize_composite, minimize_multistart, BoxBounds, CompositeMethod,
    CompositePenalty, FnFgObjective, Method, MultistartOptions, NonconvexFamily, SolverOptions,
};

#[test]
fn nostd_bfgs_hz_and_lsr1_smoke() {
    let mut obj = FnFgObjective::new(2, |x, g| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        g[0] = -2.0 * a - 400.0 * x[0] * b;
        g[1] = 200.0 * b;
        Ok(a * a + 100.0 * b * b)
    });
    let opts = SolverOptions::default();
    let r1 = minimize(&mut obj, &[-1.2, 1.0], Method::BfgsHz, &opts);
    let r2 = minimize(&mut obj, &[-1.2, 1.0], Method::TrustSr1 { memory: 5 }, &opts);
    let bounds = BoxBounds {
        lower: &[-2.0, -2.0],
        upper: &[0.5, 2.0],
    };
    let r3 = minimize_bounded(
        &mut obj,
        &[-1.2, 1.0],
        Some(bounds),
        Method::LbfgsB { memory: 6 },
        &opts,
    );
    let spec = CompositePenalty {
        l1_weights: &[0.1, 0.1],
        l2_weights: &[],
        groups: &[],
        bounds: None,
        nonconvex: NonconvexFamily::Convex,
    };
    let r4 = minimize_composite(
        &mut obj,
        &[-1.2, 1.0],
        &spec,
        CompositeMethod::FistaBb { anderson_memory: 4 },
        &opts,
    );
    assert!(r1.status.is_converged() && r1.f < 1e-8);
    assert!(r2.status.is_converged() && r2.f < 1e-8);
    assert!(r3.status.is_converged() && (r3.x[0] - 0.5).abs() < 1e-5);
    assert!(r4.status.is_converged());

    let ms = minimize_multistart(
        &mut obj,
        &[-1.2, 1.0],
        None,
        Method::BfgsHz,
        &opts,
        &MultistartOptions {
            n_starts: 8,
            top_k: 3,
            ..Default::default()
        },
    );
    assert!(ms.status.is_converged() && ms.best.f < 1e-8 && !ms.basins.is_empty());
}
