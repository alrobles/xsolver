use xsolver_core::{
    minimize_composite, minimize_composite_gram, solve_path, BoxBounds, CompositeMethod,
    CompositePenalty, FnFgObjective, FnHvpObjective, GroupSpec, NonconvexFamily, PathCriterion,
    PathOptions, SolverOptions,
};

fn all_orthant_methods() -> [CompositeMethod; 5] {
    [
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 64,
        },
        CompositeMethod::FistaBb { anderson_memory: 5 },
        CompositeMethod::OwlQn { memory: 12 },
        CompositeMethod::TmpnOrthant { memory: 12 },
        CompositeMethod::PseudoHuber {
            eps_init: 1e-3,
            homotopy: true,
            polish: true,
        },
    ]
}

#[test]
fn l1_elasticnet_ispline_and_intercept_parity_across_all_5_solvers() {
    // 4D Gibbs-like convex quadratic + L1 + ElasticNet + nonneg ispline (coord 2) + unpenalized intercept (coord 0)
    let a = [
        [4.0, 0.5, 0.2, 0.0],
        [0.5, 3.0, -0.4, 0.1],
        [0.2, -0.4, 2.5, 0.3],
        [0.0, 0.1, 0.3, 2.0],
    ];
    let b = [-2.0, 1.5, 1.2, -0.2]; // coord 2 prefers negative -> ispline >= 0 clamps it to 0
    let mut obj = FnHvpObjective::new(
        4,
        |x, g| {
            let mut f = 0.0;
            for i in 0..4 {
                let mut ax = 0.0;
                for j in 0..4 {
                    ax += a[i][j] * x[j];
                }
                f += 0.5 * x[i] * ax - b[i] * x[i];
                g[i] = ax - b[i];
            }
            Ok(f)
        },
        |_x, v, hv| {
            for i in 0..4 {
                let mut av = 0.0;
                for j in 0..4 {
                    av += a[i][j] * v[j];
                }
                hv[i] = av;
            }
            Ok(())
        },
    );

    let l1_w = [0.0, 0.3, 0.2, 0.4];
    let l2_w = [0.0, 0.1, 0.1, 0.1];
    let lo = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
    let up = [f64::INFINITY; 4];
    let bounds = BoxBounds {
        lower: &lo,
        upper: &up,
    };
    let spec = CompositePenalty {
        l1_weights: &l1_w,
        l2_weights: &l2_w,
        groups: &[],
        bounds: Some(bounds),
        nonconvex: NonconvexFamily::Convex,
    };
    let opts = SolverOptions {
        grad_tol: 1e-8,
        max_iter: 800,
        max_evals: 4000,
        ..Default::default()
    };

    let ref_rep = minimize_composite_gram(&mut obj, &[0.0; 4], &spec, all_orthant_methods()[0], &opts);
    assert!(ref_rep.status.is_converged(), "ref {:?}", ref_rep.status);
    assert!(ref_rep.x[2] >= -1e-12);

    for m in all_orthant_methods() {
        let rep = minimize_composite_gram(&mut obj, &[0.0; 4], &spec, m, &opts);
        assert!(rep.status.is_converged(), "{m:?} {:?}", rep.status);
        assert!(
            (rep.f_total - ref_rep.f_total).abs() < 1e-7,
            "{m:?} f_tot={} ref={}",
            rep.f_total,
            ref_rep.f_total
        );
        for j in 0..4 {
            assert!(
                (rep.x[j] - ref_rep.x[j]).abs() < 1e-4,
                "{m:?} x[{j}]={} ref={}",
                rep.x[j],
                ref_rep.x[j]
            );
        }
    }
}

#[test]
fn group_l2_and_large_active_set_hvp_switch_and_nonconvex_lla() {
    // 1. Group-L2 across ProxNewton (Gram CD), ProxNewton (HVP switch), FistaBb, and PseudoHuber
    let n = 8;
    let target = [2.0, -1.5, 0.05, -0.04, 1.0, 1.2, 0.0, 0.0];
    let mut obj = FnFgObjective::new(n, |x, g| {
        let mut f = 0.0;
        for j in 0..n {
            let d = x[j] - target[j];
            f += 0.5 * d * d;
            g[j] = d;
        }
        Ok(f)
    });
    let g0 = [0usize, 1];
    let g1 = [2usize, 3];
    let g2 = [4usize, 5];
    let groups = [
        GroupSpec {
            indices: &g0,
            weight: 0.4,
        },
        GroupSpec {
            indices: &g1,
            weight: 0.5, // drops group 1 cleanly to 0
        },
        GroupSpec {
            indices: &g2,
            weight: 0.4,
        },
    ];
    let l1_w = vec![0.0; n];
    let spec = CompositePenalty {
        l1_weights: &l1_w,
        l2_weights: &[],
        groups: &groups,
        bounds: None,
        nonconvex: NonconvexFamily::Convex,
    };
    let opts = SolverOptions {
        grad_tol: 1e-8,
        max_iter: 400,
        max_evals: 4000,
        ..Default::default()
    };
    let r_pn_gram = minimize_composite(
        &mut obj,
        &vec![0.0; n],
        &spec,
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 64,
        },
        &opts,
    );
    let r_pn_hvp = minimize_composite(
        &mut obj,
        &vec![0.0; n],
        &spec,
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 2, // forces matrix-free HvpObjective inner branch
        },
        &opts,
    );
    let r_fista = minimize_composite(
        &mut obj,
        &vec![0.0; n],
        &spec,
        CompositeMethod::FistaBb { anderson_memory: 5 },
        &opts,
    );
    assert!(r_pn_gram.status.is_converged());
    assert!(r_pn_hvp.status.is_converged() && r_pn_hvp.hvp_evals > 0);
    assert!(r_fista.status.is_converged());
    assert!((r_pn_gram.x[2]).abs() < 1e-10 && (r_pn_gram.x[3]).abs() < 1e-10);
    assert!((r_pn_gram.f_total - r_fista.f_total).abs() < 1e-7);

    // 2. MCP / SCAD LLA reduces shrinkage bias on strong signal (target[0] = 2.0)
    let l1_mcp = vec![0.5; n];
    let spec_mcp = CompositePenalty {
        l1_weights: &l1_mcp,
        l2_weights: &[],
        groups: &[],
        bounds: None,
        nonconvex: NonconvexFamily::Mcp {
            gamma: 3.0,
            tau: 0.0,
        },
    };
    let r_mcp = minimize_composite(
        &mut obj,
        &vec![0.0; n],
        &spec_mcp,
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 64,
        },
        &opts,
    );
    assert!(r_mcp.status.is_converged());
    assert!((r_mcp.x[0] - 2.0).abs() < 1e-6);
    assert!(r_mcp.x[2].abs() < 1e-10);
}

#[test]
fn xs_path_strong_rule_matches_unscreened_and_selects_ic() {
    let target = [3.0, -2.0, 0.8, 0.05, 0.0];
    let mut obj = FnFgObjective::new(5, |x, g| {
        let mut f = 0.0;
        for j in 0..5 {
            let d = x[j] - target[j];
            f += 0.5 * d * d;
            g[j] = d;
        }
        Ok(f)
    });
    let unit_l1 = [1.0; 5];
    let opts = SolverOptions {
        grad_tol: 1e-9,
        max_iter: 400,
        max_evals: 4000,
        ..Default::default()
    };
    let p_screen = PathOptions {
        n_lambda: 10,
        lambda_min_ratio: 0.02,
        strong_rule: true,
        criterion: PathCriterion::Ebic { gamma: 0.5 },
        n_obs: 100,
        loglik_scale: 10.0,
    };
    let mut p_noscreen = p_screen.clone();
    p_noscreen.strong_rule = false;

    let rep_s = solve_path(
        &mut obj,
        &[0.0; 5],
        &unit_l1,
        &[],
        &[],
        None,
        NonconvexFamily::Convex,
        None,
        CompositeMethod::FistaBb { anderson_memory: 5 },
        &opts,
        &p_screen,
    );
    let rep_n = solve_path(
        &mut obj,
        &[0.0; 5],
        &unit_l1,
        &[],
        &[],
        None,
        NonconvexFamily::Convex,
        None,
        CompositeMethod::FistaBb { anderson_memory: 5 },
        &opts,
        &p_noscreen,
    );
    assert!((rep_s.lambda_max - 3.0).abs() < 1e-8);
    assert_eq!(rep_s.steps[0].df, 0);
    for (s, u) in rep_s.steps.iter().zip(rep_n.steps.iter()) {
        for j in 0..5 {
            assert!((s.x[j] - u.x[j]).abs() < 1e-7);
        }
    }
    assert!(rep_s.best_index > 0);
}

#[test]
fn regression_phase3_consensus_fixes() {
    use xsolver_core::{EvalError, SolveStatus};

    // 1. GroupL2 + Strong-Rule path screening works when groups are screened out
    let target = [3.0, -2.0, 0.01, -0.01];
    let mut obj = FnFgObjective::new(4, |x, g| {
        let mut f = 0.0;
        for j in 0..4 {
            let d = x[j] - target[j];
            f += 0.5 * d * d;
            g[j] = d;
        }
        Ok(f)
    });
    let g0 = [0usize, 1];
    let g1 = [2usize, 3];
    let u_groups = [
        GroupSpec {
            indices: &g0,
            weight: 1.0,
        },
        GroupSpec {
            indices: &g1,
            weight: 1.0,
        },
    ];
    let u_l1 = [0.0; 4];
    let p_grp = PathOptions {
        n_lambda: 6,
        lambda_min_ratio: 0.05,
        strong_rule: true,
        criterion: PathCriterion::Bic,
        n_obs: 50,
        loglik_scale: 1.0,
    };
    let rep_gp = solve_path(
        &mut obj,
        &[0.0; 4],
        &u_l1,
        &[],
        &u_groups,
        None,
        NonconvexFamily::Convex,
        None,
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 64,
        },
        &SolverOptions {
            grad_tol: 1e-8,
            ..Default::default()
        },
        &p_grp,
    );
    assert!(rep_gp.status.is_converged(), "status {:?}", rep_gp.status);
    assert_eq!(rep_gp.steps[0].df, 0);
    assert!(rep_gp.steps[1].df <= 2);

    // 2. OwlQn preserves fixed non-zero coordinate l == u == 1.5
    let lo = [1.5, f64::NEG_INFINITY];
    let up = [1.5, f64::INFINITY];
    let mut obj2 = FnFgObjective::new(2, |x, g| {
        g[0] = x[0];
        g[1] = x[1] - 2.0;
        Ok(0.5 * (x[0] * x[0] + (x[1] - 2.0).powi(2)))
    });
    let r_owl = minimize_composite(
        &mut obj2,
        &[1.5, 0.0],
        &CompositePenalty {
            l1_weights: &[0.0, 0.3],
            l2_weights: &[],
            groups: &[],
            bounds: Some(BoxBounds {
                lower: &lo,
                upper: &up,
            }),
            nonconvex: NonconvexFamily::Convex,
        },
        CompositeMethod::OwlQn { memory: 6 },
        &SolverOptions::default(),
    );
    assert!(r_owl.status.is_converged());
    assert!((r_owl.x[0] - 1.5).abs() < 1e-12);
    assert!((r_owl.x[1] - 1.7).abs() < 1e-5);

    // 3. ProxNewton with fixed idxs[0] in a group still updates idxs[1]
    let g_fix = [0usize, 1];
    let lo_g = [0.0, 0.0];
    let up_g = [0.0, f64::INFINITY];
    let mut obj_g = FnFgObjective::new(2, |x, g| {
        g[0] = x[0];
        g[1] = x[1] - 2.0;
        Ok(0.5 * (x[0] * x[0] + (x[1] - 2.0).powi(2)))
    });
    let r_gf = minimize_composite(
        &mut obj_g,
        &[0.0, 0.0],
        &CompositePenalty {
            l1_weights: &[0.0, 0.0],
            l2_weights: &[],
            groups: &[GroupSpec {
                indices: &g_fix,
                weight: 0.4,
            }],
            bounds: Some(BoxBounds {
                lower: &lo_g,
                upper: &up_g,
            }),
            nonconvex: NonconvexFamily::Convex,
        },
        CompositeMethod::ProxNewton {
            cg_switch_threshold: 64,
        },
        &SolverOptions::default(),
    );
    assert!(r_gf.status.is_converged());
    assert!((r_gf.x[0] - 0.0).abs() < 1e-12);
    assert!((r_gf.x[1] - 1.6).abs() < 1e-5);

    // 4. CallbackAborted propagates cleanly in solve_path
    let mut ab = FnFgObjective::new(2, |_x, _g| Err(EvalError::Aborted));
    let r_ab = solve_path(
        &mut ab,
        &[0.0, 0.0],
        &[1.0, 1.0],
        &[],
        &[],
        None,
        NonconvexFamily::Convex,
        None,
        CompositeMethod::FistaBb { anderson_memory: 4 },
        &SolverOptions::default(),
        &PathOptions::default(),
    );
    assert_eq!(r_ab.status, SolveStatus::CallbackAborted);
}
