#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
//! Public facade crate re-exporting `xsolver-core` and safe `std::thread::scope` multistart.

pub use xsolver_core::*;

#[cfg(feature = "std")]
pub fn resolve_worker_threads(requested: usize, thread_safe: bool) -> usize {
    if !thread_safe || requested <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut n = requested.min(avail).max(1);
    if let Ok(limit) = std::env::var("_R_CHECK_LIMIT_CORES_") {
        let trimmed = limit.trim();
        if !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false") {
            n = n.min(2);
        }
    }
    n
}

#[cfg(feature = "std")]
pub fn minimize_multistart_parallel<O, F>(
    make_obj: F,
    x0: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    solver_opts: &SolverOptions,
    ms_opts: &MultistartOptions,
) -> MultistartReport
where
    F: Fn() -> O + Sync,
    O: SmoothObjective,
{
    let n_threads = resolve_worker_threads(ms_opts.n_threads, true);
    minimize_multistart_batch(
        x0,
        bounds,
        method,
        solver_opts,
        ms_opts,
        n_threads,
        |jobs, opts, is_s1| {
            if n_threads <= 1 || jobs.len() <= 1 {
                let mut obj = make_obj();
                let mut no_invh = opts.clone();
                no_invh.init_inv_hessian_lt = None;
                return jobs
                    .iter()
                    .map(|&(idx, x_init)| {
                        let run_opts = if is_s1 && idx == 0 { opts } else { &no_invh };
                        (idx, minimize_bounded(&mut obj, x_init, bounds, method, run_opts))
                    })
                    .collect();
            }

            let workers = n_threads.min(jobs.len());
            let mut no_invh = opts.clone();
            no_invh.init_inv_hessian_lt = None;
            let make_ref = &make_obj;
            let no_invh_ref = &no_invh;

            let mut all_out: Vec<(usize, SolveReport)> = Vec::with_capacity(jobs.len());
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for w in 0..workers {
                    handles.push(scope.spawn(move || {
                        let mut obj = make_ref();
                        let mut local = Vec::new();
                        let mut k = w;
                        while k < jobs.len() {
                            let (idx, x_init) = jobs[k];
                            let run_opts = if is_s1 && idx == 0 { opts } else { no_invh_ref };
                            local.push((
                                idx,
                                minimize_bounded(&mut obj, x_init, bounds, method, run_opts),
                            ));
                            k += workers;
                        }
                        local
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(mut chunk) => all_out.append(&mut chunk),
                        Err(payload) => std::panic::resume_unwind(payload),
                    }
                }
            });
            all_out.sort_by_key(|(idx, _)| *idx);
            all_out
        },
    )
}
