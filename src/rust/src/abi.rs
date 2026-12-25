//! Versioned C ABI published to sibling R packages (`LinkingTo: xsolver`).
//!
//! Layout must stay in lock-step with `inst/include/xsolver_abi.h`.

use core::ffi::{c_char, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};

use xsolver_core::{
    minimize_bounded, minimize_multistart_batch, minimize_newton_cg, BoxBounds, EvalError,
    FiniteDiffHvp, HvpObjective, IdentityPreconditioner, Method, MultistartOptions,
    MultistartReport, SamplingMethod, SmoothObjective, SolveReport, SolverOptions,
};

pub const XSOLVER_ABI_VERSION: u32 = 1;
pub const XSOLVER_STATUS_PANIC: c_int = -99;
pub const XSOLVER_OBJ_THREAD_SAFE: u32 = 1;

type EvalFgFn = unsafe extern "C-unwind" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> c_int;
type EvalFFn = unsafe extern "C-unwind" fn(*mut c_void, *const f64, *mut f64) -> c_int;
type EvalHvpFn =
    unsafe extern "C-unwind" fn(*mut c_void, *const f64, *const f64, *mut f64) -> c_int;

#[repr(C)]
pub struct XsolverObjectiveV1 {
    pub struct_size: u32,
    pub flags: u32,
    pub dim: usize,
    pub userdata: *mut c_void,
    pub eval_fg: Option<EvalFgFn>,
    pub eval_f: Option<EvalFFn>,
    pub eval_hvp: Option<EvalHvpFn>,
}

#[repr(C)]
pub struct XsolverOptionsV1 {
    pub struct_size: u32,
    pub method: i32,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub step_max: f64,
    pub wolfe_c1: f64,
    pub wolfe_c2: f64,
    pub approx_wolfe_eps: f64,
    pub cg_tol_exp: f64,
    pub max_iter: usize,
    pub max_evals: usize,
    pub lbfgs_memory: usize,
    pub max_dense_dim: usize,
    pub max_cg_iter: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XsolverResultV1 {
    pub struct_size: u32,
    pub status: i32,
    pub f: f64,
    pub grad_inf_norm: f64,
    pub grad_l2_norm: f64,
    pub last_step_norm: f64,
    pub cond_est: f64,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub n_active_bounds: usize,
}

#[repr(C)]
pub struct XsolverMultistartOptionsV1 {
    pub struct_size: u32,
    pub sampling: i32,
    pub seed: u64,
    pub n_starts: usize,
    pub top_k: usize,
    pub n_custom_starts: usize,
    pub explore_max_iter: usize,
    pub explore_max_evals: usize,
    pub n_threads: usize,
    pub sample_radius: f64,
    pub explore_grad_tol: f64,
    pub pre_dedup_x_tol: f64,
    pub pre_dedup_f_tol: f64,
    pub post_dedup_x_tol: f64,
    pub post_dedup_f_tol: f64,
    pub sample_lower: *const f64,
    pub sample_upper: *const f64,
    pub unit_samples: *const f64,
    pub custom_starts: *const f64,
}

#[repr(C)]
pub struct XsolverMultistartResultV1 {
    pub struct_size: u32,
    pub status: i32,
    pub best: XsolverResultV1,
    pub total_f_evals: usize,
    pub total_g_evals: usize,
    pub total_hvp_evals: usize,
    pub n_explored: usize,
    pub n_polished: usize,
    pub n_basins: usize,
    pub n_threads_used: usize,
}

#[repr(C)]
pub struct XsolverAbiV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub init_options: extern "C" fn(*mut XsolverOptionsV1) -> c_int,
    pub init_multistart_options: extern "C" fn(*mut XsolverMultistartOptionsV1) -> c_int,
    pub minimize: extern "C" fn(
        *const XsolverObjectiveV1,
        *const f64,
        *const f64,
        *const f64,
        *const XsolverOptionsV1,
        *mut f64,
        *mut f64,
        *mut XsolverResultV1,
    ) -> c_int,
    pub multistart: extern "C" fn(
        *const XsolverObjectiveV1,
        *const f64,
        *const f64,
        *const f64,
        *const XsolverOptionsV1,
        *const XsolverMultistartOptionsV1,
        *mut f64,
        *mut f64,
        *mut XsolverMultistartResultV1,
        usize,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut usize,
        *mut i32,
    ) -> c_int,
}

struct CObjectiveAdapter<'a> {
    obj: &'a XsolverObjectiveV1,
    eval_fg_fn: EvalFgFn,
    g_scratch: Vec<f64>,
}

#[inline]
fn map_c_eval_code(rc: c_int) -> Result<(), EvalError> {
    match rc {
        0 => Ok(()),
        1 => Err(EvalError::NonFinite),
        r if r > 0 => Err(EvalError::DomainError),
        _ => Err(EvalError::Aborted),
    }
}

impl<'a> SmoothObjective for CObjectiveAdapter<'a> {
    fn dim(&self) -> usize {
        self.obj.dim
    }

    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        let mut f_out = 0.0_f64;
        // SAFETY: caller guarantees `x` and `g` have length `dim` and `userdata` is valid.
        let rc = unsafe { (self.eval_fg_fn)(self.obj.userdata, x.as_ptr(), &mut f_out, g.as_mut_ptr()) };
        map_c_eval_code(rc)?;
        if !f_out.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(EvalError::NonFinite);
        }
        Ok(f_out)
    }

    fn eval_f(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        if let Some(f_fn) = self.obj.eval_f {
            let mut f_out = 0.0_f64;
            let rc = unsafe { f_fn(self.obj.userdata, x.as_ptr(), &mut f_out) };
            map_c_eval_code(rc)?;
            if !f_out.is_finite() {
                return Err(EvalError::NonFinite);
            }
            Ok(f_out)
        } else {
            if self.g_scratch.len() != self.obj.dim {
                self.g_scratch.resize(self.obj.dim, 0.0);
            }
            let mut f_out = 0.0_f64;
            let rc = unsafe {
                (self.eval_fg_fn)(
                    self.obj.userdata,
                    x.as_ptr(),
                    &mut f_out,
                    self.g_scratch.as_mut_ptr(),
                )
            };
            map_c_eval_code(rc)?;
            if !f_out.is_finite() || self.g_scratch.iter().any(|v| !v.is_finite()) {
                return Err(EvalError::NonFinite);
            }
            Ok(f_out)
        }
    }
}

impl<'a> HvpObjective for CObjectiveAdapter<'a> {
    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        if let Some(h_fn) = self.obj.eval_hvp {
            let rc = unsafe { h_fn(self.obj.userdata, x.as_ptr(), v.as_ptr(), hv.as_mut_ptr()) };
            map_c_eval_code(rc)?;
            if hv.iter().any(|val| !val.is_finite()) {
                return Err(EvalError::NonFinite);
            }
            Ok(())
        } else {
            let mut fd = FiniteDiffHvp::new(self);
            fd.eval_hvp(x, v, hv)
        }
    }
}

/// Wrapper asserted `Send + Sync` ONLY when `XSOLVER_OBJ_THREAD_SAFE` is set.
#[derive(Clone, Copy)]
struct SyncObjectivePtr(*const XsolverObjectiveV1);
unsafe impl Send for SyncObjectivePtr {}
unsafe impl Sync for SyncObjectivePtr {}

pub fn resolve_worker_threads(requested: usize, thread_safe: bool) -> usize {
    if !thread_safe || requested <= 1 {
        return 1;
    }
    // Rtools MinGW (`gcc -shared`) linking a Rust staticlib into an R DLL
    // does not initialize Rust's Win32 TLS callbacks for spawned threads.
    if cfg!(all(target_os = "windows", target_env = "gnu")) {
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

fn parse_method(code: i32, lbfgs_memory: usize) -> Option<Method> {
    match code {
        0 => Some(Method::Auto),
        1 => Some(Method::BfgsHz),
        2 => Some(Method::Lbfgs { memory: lbfgs_memory.max(1) }),
        3 => Some(Method::LbfgsB { memory: lbfgs_memory.max(1) }),
        4 => Some(Method::NewtonCg),
        5 => Some(Method::TrustDogleg),
        6 => Some(Method::TrustSr1 { memory: lbfgs_memory }),
        7 => Some(Method::Ucminf),
        _ => None,
    }
}

fn parse_sampling(code: i32) -> Option<SamplingMethod> {
    match code {
        0 => Some(SamplingMethod::Auto),
        1 => Some(SamplingMethod::Sobol),
        2 => Some(SamplingMethod::Lhs),
        3 => Some(SamplingMethod::Custom),
        _ => None,
    }
}

fn convert_options(c: &XsolverOptionsV1) -> Option<(Method, SolverOptions)> {
    if (c.struct_size as usize) < core::mem::size_of::<XsolverOptionsV1>() {
        return None;
    }
    let method = parse_method(c.method, c.lbfgs_memory)?;
    let opts = SolverOptions {
        grad_tol: c.grad_tol,
        step_tol: c.step_tol,
        step_max: c.step_max,
        wolfe_c1: c.wolfe_c1,
        wolfe_c2: c.wolfe_c2,
        approx_wolfe_eps: c.approx_wolfe_eps,
        cg_tol_exp: c.cg_tol_exp,
        max_iter: c.max_iter,
        max_evals: c.max_evals,
        lbfgs_memory: c.lbfgs_memory,
        max_dense_dim: c.max_dense_dim,
        max_cg_iter: c.max_cg_iter,
        ..Default::default()
    };
    Some((method, opts))
}

fn write_result_v1(rep: &SolveReport, out: &mut XsolverResultV1) {
    out.status = rep.status.code();
    out.f = rep.f;
    out.grad_inf_norm = rep.grad_inf_norm;
    out.grad_l2_norm = rep.grad_l2_norm;
    out.last_step_norm = rep.last_step_norm;
    out.cond_est = rep.cond_est;
    out.iterations = rep.iterations;
    out.f_evals = rep.f_evals;
    out.g_evals = rep.g_evals;
    out.hvp_evals = rep.hvp_evals;
    out.n_active_bounds = rep.n_active_bounds;
}

extern "C" fn abi_init_options(opts_out: *mut XsolverOptionsV1) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if opts_out.is_null() {
            return -1;
        }
        let d = SolverOptions::default();
        // SAFETY: caller guarantees `opts_out` points to writable `XsolverOptionsV1`;
        // use `ptr::write` so uninitialized stack structs never trigger UB.
        unsafe {
            core::ptr::write(
                opts_out,
                XsolverOptionsV1 {
                    struct_size: core::mem::size_of::<XsolverOptionsV1>() as u32,
                    method: 0,
                    grad_tol: d.grad_tol,
                    step_tol: d.step_tol,
                    step_max: d.step_max,
                    wolfe_c1: d.wolfe_c1,
                    wolfe_c2: d.wolfe_c2,
                    approx_wolfe_eps: d.approx_wolfe_eps,
                    cg_tol_exp: d.cg_tol_exp,
                    max_iter: d.max_iter,
                    max_evals: d.max_evals,
                    lbfgs_memory: d.lbfgs_memory,
                    max_dense_dim: d.max_dense_dim,
                    max_cg_iter: d.max_cg_iter,
                },
            );
        }
        0
    }));
    res.unwrap_or(XSOLVER_STATUS_PANIC)
}

extern "C" fn abi_init_multistart_options(
    ms_out: *mut XsolverMultistartOptionsV1,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ms_out.is_null() {
            return -1;
        }
        let d = MultistartOptions::default();
        // SAFETY: write directly without reading potentially uninitialized fields.
        unsafe {
            core::ptr::write(
                ms_out,
                XsolverMultistartOptionsV1 {
                    struct_size: core::mem::size_of::<XsolverMultistartOptionsV1>() as u32,
                    sampling: 0,
                    seed: d.seed,
                    n_starts: d.n_starts,
                    top_k: d.top_k,
                    n_custom_starts: 0,
                    explore_max_iter: d.explore_max_iter,
                    explore_max_evals: d.explore_max_evals,
                    n_threads: d.n_threads,
                    sample_radius: d.sample_radius,
                    explore_grad_tol: d.explore_grad_tol,
                    pre_dedup_x_tol: d.pre_dedup_x_tol,
                    pre_dedup_f_tol: d.pre_dedup_f_tol,
                    post_dedup_x_tol: d.post_dedup_x_tol,
                    post_dedup_f_tol: d.post_dedup_f_tol,
                    sample_lower: core::ptr::null(),
                    sample_upper: core::ptr::null(),
                    unit_samples: core::ptr::null(),
                    custom_starts: core::ptr::null(),
                },
            );
        }
        0
    }));
    res.unwrap_or(XSOLVER_STATUS_PANIC)
}

unsafe fn parse_bounds<'a>(
    dim: usize,
    lower: *const f64,
    upper: *const f64,
    lo_buf: &'a mut Vec<f64>,
    hi_buf: &'a mut Vec<f64>,
) -> Option<BoxBounds<'a>> {
    if lower.is_null() && upper.is_null() {
        return None;
    }
    if lower.is_null() {
        lo_buf.resize(dim, f64::NEG_INFINITY);
    } else {
        lo_buf.extend_from_slice(core::slice::from_raw_parts(lower, dim));
    }
    if upper.is_null() {
        hi_buf.resize(dim, f64::INFINITY);
    } else {
        hi_buf.extend_from_slice(core::slice::from_raw_parts(upper, dim));
    }
    Some(BoxBounds {
        lower: lo_buf.as_slice(),
        upper: hi_buf.as_slice(),
    })
}

fn solve_one_c(
    obj: &XsolverObjectiveV1,
    eval_fg_fn: EvalFgFn,
    x_init: &[f64],
    bounds: Option<BoxBounds<'_>>,
    method: Method,
    opts: &SolverOptions,
) -> SolveReport {
    let mut adapter = CObjectiveAdapter {
        obj,
        eval_fg_fn,
        g_scratch: Vec::new(),
    };
    if method == Method::NewtonCg {
        let mut eye = IdentityPreconditioner;
        if obj.eval_hvp.is_some() {
            minimize_newton_cg(&mut adapter, x_init, bounds, &mut eye, opts)
        } else {
            let mut fd = FiniteDiffHvp::new(&mut adapter);
            minimize_newton_cg(&mut fd, x_init, bounds, &mut eye, opts)
        }
    } else {
        minimize_bounded(&mut adapter, x_init, bounds, method, opts)
    }
}

extern "C" fn abi_minimize(
    obj_ptr: *const XsolverObjectiveV1,
    x0_ptr: *const f64,
    lower: *const f64,
    upper: *const f64,
    opts_ptr: *const XsolverOptionsV1,
    x_out: *mut f64,
    g_out: *mut f64,
    res_out: *mut XsolverResultV1,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if obj_ptr.is_null() || x0_ptr.is_null() || opts_ptr.is_null() || x_out.is_null() {
            return -1;
        }
        let obj = unsafe { &*obj_ptr };
        if (obj.struct_size as usize) < core::mem::size_of::<XsolverObjectiveV1>()
            || obj.dim == 0
        {
            return -1;
        }
        let Some(eval_fg_fn) = obj.eval_fg else {
            return -1;
        };
        let Some((method, opts)) = convert_options(unsafe { &*opts_ptr }) else {
            return -1;
        };
        if !res_out.is_null()
            && ((unsafe { &*res_out }).struct_size as usize)
                < core::mem::size_of::<XsolverResultV1>()
        {
            return -1;
        }

        let dim = obj.dim;
        let x0 = unsafe { core::slice::from_raw_parts(x0_ptr, dim) };
        let mut lo_buf = Vec::new();
        let mut hi_buf = Vec::new();
        let bounds = unsafe { parse_bounds(dim, lower, upper, &mut lo_buf, &mut hi_buf) };
        let rep = solve_one_c(obj, eval_fg_fn, x0, bounds, method, &opts);

        if rep.x.len() == dim {
            unsafe { core::slice::from_raw_parts_mut(x_out, dim) }.copy_from_slice(&rep.x);
        }
        if !g_out.is_null() && rep.grad.len() == dim {
            unsafe { core::slice::from_raw_parts_mut(g_out, dim) }.copy_from_slice(&rep.grad);
        }
        if !res_out.is_null() {
            write_result_v1(&rep, unsafe { &mut *res_out });
        }
        if rep.status.is_converged() {
            0
        } else {
            rep.status.code()
        }
    }));
    match res {
        Ok(rc) => rc,
        Err(_) => {
            if !res_out.is_null()
                && ((unsafe { &*res_out }).struct_size as usize)
                    >= core::mem::size_of::<XsolverResultV1>()
            {
                unsafe { (*res_out).status = XSOLVER_STATUS_PANIC };
            }
            XSOLVER_STATUS_PANIC
        }
    }
}

#[allow(clippy::too_many_arguments)]
extern "C" fn abi_multistart(
    obj_ptr: *const XsolverObjectiveV1,
    x0_ptr: *const f64,
    lower: *const f64,
    upper: *const f64,
    opts_ptr: *const XsolverOptionsV1,
    ms_opts_ptr: *const XsolverMultistartOptionsV1,
    best_x_out: *mut f64,
    best_g_out: *mut f64,
    res_out: *mut XsolverMultistartResultV1,
    max_basins_out: usize,
    basin_x_out: *mut f64,
    basin_f_out: *mut f64,
    basin_grad_inf_out: *mut f64,
    basin_multiplicity_out: *mut usize,
    basin_status_out: *mut i32,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if obj_ptr.is_null()
            || x0_ptr.is_null()
            || opts_ptr.is_null()
            || ms_opts_ptr.is_null()
            || best_x_out.is_null()
        {
            return -1;
        }
        let obj = unsafe { &*obj_ptr };
        let ms_c = unsafe { &*ms_opts_ptr };
        if (obj.struct_size as usize) < core::mem::size_of::<XsolverObjectiveV1>()
            || (ms_c.struct_size as usize) < core::mem::size_of::<XsolverMultistartOptionsV1>()
            || obj.dim == 0
        {
            return -1;
        }
        let Some(eval_fg_fn) = obj.eval_fg else {
            return -1;
        };
        let Some((method, opts)) = convert_options(unsafe { &*opts_ptr }) else {
            return -1;
        };
        let Some(sampling) = parse_sampling(ms_c.sampling) else {
            return -1;
        };
        if !res_out.is_null() {
            let ro = unsafe { &*res_out };
            if (ro.struct_size as usize) < core::mem::size_of::<XsolverMultistartResultV1>()
                || (ro.best.struct_size != 0
                    && (ro.best.struct_size as usize) < core::mem::size_of::<XsolverResultV1>())
            {
                return -1;
            }
        }

        let dim = obj.dim;
        let x0 = unsafe { core::slice::from_raw_parts(x0_ptr, dim) };
        let mut lo_buf = Vec::new();
        let mut hi_buf = Vec::new();
        let bounds = unsafe { parse_bounds(dim, lower, upper, &mut lo_buf, &mut hi_buf) };

        let unit_samples = if !ms_c.unit_samples.is_null() && ms_c.n_starts > 1 {
            let Some(len) = (ms_c.n_starts - 1).checked_mul(dim) else {
                return -3;
            };
            Some(unsafe { core::slice::from_raw_parts(ms_c.unit_samples, len) }.to_vec())
        } else {
            None
        };
        let custom_starts = if !ms_c.custom_starts.is_null() && ms_c.n_custom_starts > 0 {
            let Some(len) = ms_c.n_custom_starts.checked_mul(dim) else {
                return -3;
            };
            let raw = unsafe { core::slice::from_raw_parts(ms_c.custom_starts, len) };
            Some(raw.chunks_exact(dim).map(|c| c.to_vec()).collect())
        } else {
            None
        };

        let ms_opts = MultistartOptions {
            n_starts: ms_c.n_starts,
            top_k: ms_c.top_k,
            sampling,
            seed: ms_c.seed,
            unit_samples,
            custom_starts,
            sample_radius: ms_c.sample_radius,
            sample_lower: if ms_c.sample_lower.is_null() {
                None
            } else {
                Some(unsafe { core::slice::from_raw_parts(ms_c.sample_lower, dim) }.to_vec())
            },
            sample_upper: if ms_c.sample_upper.is_null() {
                None
            } else {
                Some(unsafe { core::slice::from_raw_parts(ms_c.sample_upper, dim) }.to_vec())
            },
            explore_max_iter: ms_c.explore_max_iter,
            explore_max_evals: ms_c.explore_max_evals,
            explore_grad_tol: ms_c.explore_grad_tol,
            pre_dedup_x_tol: ms_c.pre_dedup_x_tol,
            pre_dedup_f_tol: ms_c.pre_dedup_f_tol,
            post_dedup_x_tol: ms_c.post_dedup_x_tol,
            post_dedup_f_tol: ms_c.post_dedup_f_tol,
            n_threads: ms_c.n_threads,
        };

        let thread_safe = (obj.flags & XSOLVER_OBJ_THREAD_SAFE) != 0;
        let n_threads_used = resolve_worker_threads(ms_opts.n_threads, thread_safe);
        let sync_ptr = SyncObjectivePtr(obj_ptr);

        let rep: MultistartReport = minimize_multistart_batch(
            x0,
            bounds,
            method,
            &opts,
            &ms_opts,
            n_threads_used,
            |jobs, run_opts, _is_s1| {
                if n_threads_used <= 1 || jobs.len() <= 1 {
                    return jobs
                        .iter()
                        .map(|&(idx, x_init)| {
                            (idx, solve_one_c(obj, eval_fg_fn, x_init, bounds, method, run_opts))
                        })
                        .collect();
                }
                let workers = n_threads_used.min(jobs.len());
                let mut all_out: Vec<(usize, SolveReport)> = Vec::with_capacity(jobs.len());
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for w in 0..workers {
                        handles.push(scope.spawn(move || {
                            let sp = sync_ptr;
                            let obj_ref = unsafe { &*sp.0 };
                            let mut local = Vec::new();
                            let mut k = w;
                            while k < jobs.len() {
                                let (idx, x_init) = jobs[k];
                                local.push((
                                    idx,
                                    solve_one_c(
                                        obj_ref, eval_fg_fn, x_init, bounds, method, run_opts,
                                    ),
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
        );

        if rep.best.x.len() == dim {
            unsafe { core::slice::from_raw_parts_mut(best_x_out, dim) }.copy_from_slice(&rep.best.x);
        }
        if !best_g_out.is_null() && rep.best.grad.len() == dim {
            unsafe { core::slice::from_raw_parts_mut(best_g_out, dim) }
                .copy_from_slice(&rep.best.grad);
        }
        if !res_out.is_null() {
            let ro = unsafe { &mut *res_out };
            ro.status = rep.status.code();
            ro.best.struct_size = core::mem::size_of::<XsolverResultV1>() as u32;
            write_result_v1(&rep.best, &mut ro.best);
            ro.total_f_evals = rep.total_f_evals;
            ro.total_g_evals = rep.total_g_evals;
            ro.total_hvp_evals = rep.total_hvp_evals;
            ro.n_explored = rep.n_explored;
            ro.n_polished = rep.n_polished;
            ro.n_basins = rep.basins.len();
            ro.n_threads_used = rep.n_threads_used;
        }

        let k_write = max_basins_out.min(rep.basins.len());
        if k_write.checked_mul(dim).is_none() {
            return -3;
        }
        for (bi, b) in rep.basins.iter().take(k_write).enumerate() {
            if !basin_x_out.is_null() && b.report.x.len() == dim {
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(basin_x_out.add(bi * dim), dim)
                };
                dst.copy_from_slice(&b.report.x);
            }
            if !basin_f_out.is_null() {
                unsafe { *basin_f_out.add(bi) = b.report.f };
            }
            if !basin_grad_inf_out.is_null() {
                unsafe { *basin_grad_inf_out.add(bi) = b.report.grad_inf_norm };
            }
            if !basin_multiplicity_out.is_null() {
                unsafe { *basin_multiplicity_out.add(bi) = b.multiplicity };
            }
            if !basin_status_out.is_null() {
                unsafe { *basin_status_out.add(bi) = b.report.status.code() };
            }
        }

        if rep.status.is_converged() {
            0
        } else {
            rep.status.code()
        }
    }));
    match res {
        Ok(rc) => rc,
        Err(_) => {
            if !res_out.is_null()
                && ((unsafe { &*res_out }).struct_size as usize)
                    >= core::mem::size_of::<XsolverMultistartResultV1>()
            {
                unsafe { (*res_out).status = XSOLVER_STATUS_PANIC };
            }
            XSOLVER_STATUS_PANIC
        }
    }
}

static ABI_V1: XsolverAbiV1 = XsolverAbiV1 {
    abi_version: XSOLVER_ABI_VERSION,
    struct_size: core::mem::size_of::<XsolverAbiV1>() as u32,
    init_options: abi_init_options,
    init_multistart_options: abi_init_multistart_options,
    minimize: abi_minimize,
    multistart: abi_multistart,
};

extern "C" fn xsolver_abi_v1_get() -> *const XsolverAbiV1 {
    &ABI_V1
}

#[path = "abi_selftest.rs"]
mod selftest_impl;
pub use selftest_impl::selftest;

type DlFunc = Option<unsafe extern "C" fn() -> *mut c_void>;
pub(crate) type AbiGetter = extern "C" fn() -> *const XsolverAbiV1;

extern "C" {
    fn R_RegisterCCallable(package: *const c_char, name: *const c_char, fptr: DlFunc);
    pub(crate) fn R_GetCCallable(package: *const c_char, name: *const c_char) -> DlFunc;
}

/// Register `"xsolver_abi_v1"` in R's C-callable table (called from `#[savvy_init]`).
pub fn register() {
    let getter: AbiGetter = xsolver_abi_v1_get;
    let fptr: DlFunc = unsafe { core::mem::transmute::<AbiGetter, DlFunc>(getter) };
    unsafe { R_RegisterCCallable(c"xsolver".as_ptr(), c"xsolver_abi_v1".as_ptr(), fptr) };
}
