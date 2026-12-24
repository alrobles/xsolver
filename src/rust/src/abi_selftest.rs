//! Self-test exercising `R_GetCCallable("xsolver", "xsolver_abi_v1")`.

use core::ffi::{c_int, c_void};

use super::{
    AbiGetter, R_GetCCallable, XsolverMultistartOptionsV1, XsolverMultistartResultV1,
    XsolverObjectiveV1, XsolverOptionsV1, XsolverResultV1, XSOLVER_OBJ_THREAD_SAFE,
};

unsafe extern "C-unwind" fn styblinski_fg(
    _ud: *mut c_void,
    x: *const f64,
    f_out: *mut f64,
    g_out: *mut f64,
) -> c_int {
    let xs = core::slice::from_raw_parts(x, 4);
    let gs = core::slice::from_raw_parts_mut(g_out, 4);
    let mut sum = 0.0;
    for i in 0..4 {
        let xi = xs[i];
        sum += xi * xi * xi * xi - 16.0 * xi * xi + 5.0 * xi;
        gs[i] = 0.5 * (4.0 * xi * xi * xi - 32.0 * xi + 5.0);
    }
    *f_out = 0.5 * sum;
    0
}

unsafe extern "C-unwind" fn panicking_fg(
    _ud: *mut c_void,
    _x: *const f64,
    _f_out: *mut f64,
    _g_out: *mut f64,
) -> c_int {
    panic!("intentional ABI panic test");
}

pub fn selftest(
    n_starts: usize,
    n_threads: usize,
    seed: u64,
    test_mode: i32,
) -> savvy::Result<Vec<f64>> {
    let f = unsafe { R_GetCCallable(c"xsolver".as_ptr(), c"xsolver_abi_v1".as_ptr()) };
    let f = f.ok_or_else(|| savvy::Error::new("xsolver_abi_v1 is not registered"))?;
    let getter: AbiGetter =
        unsafe { core::mem::transmute::<unsafe extern "C" fn() -> *mut c_void, AbiGetter>(f) };
    let abi_ptr = getter();
    if abi_ptr.is_null() {
        return Err(savvy::Error::new("xsolver_abi_v1 getter returned NULL"));
    }
    let abi = unsafe { &*abi_ptr };

    if test_mode == 1 {
        let rc_null = (abi.minimize)(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        return Ok(vec![
            abi.abi_version as f64,
            abi.struct_size as f64,
            rc_null as f64,
        ]);
    }

    let mut opts = core::mem::MaybeUninit::<XsolverOptionsV1>::uninit();
    (abi.init_options)(opts.as_mut_ptr());
    let opts = unsafe { opts.assume_init() };

    let mut ms_opts = core::mem::MaybeUninit::<XsolverMultistartOptionsV1>::uninit();
    (abi.init_multistart_options)(ms_opts.as_mut_ptr());
    let mut ms_opts = unsafe { ms_opts.assume_init() };
    ms_opts.n_starts = n_starts.max(1);
    ms_opts.n_threads = n_threads.max(1);
    ms_opts.seed = seed;

    if test_mode == 2 {
        let obj = XsolverObjectiveV1 {
            struct_size: core::mem::size_of::<XsolverObjectiveV1>() as u32,
            flags: 0,
            dim: 4,
            userdata: core::ptr::null_mut(),
            eval_fg: Some(panicking_fg),
            eval_f: None,
            eval_hvp: None,
        };
        let x0 = [1.0; 4];
        let mut x_out = [0.0; 4];
        let mut res_v1 = XsolverResultV1 {
            struct_size: core::mem::size_of::<XsolverResultV1>() as u32,
            status: 0,
            f: 0.0,
            grad_inf_norm: 0.0,
            grad_l2_norm: 0.0,
            last_step_norm: 0.0,
            cond_est: 0.0,
            iterations: 0,
            f_evals: 0,
            g_evals: 0,
            hvp_evals: 0,
            n_active_bounds: 0,
        };
        let rc = (abi.minimize)(
            &obj,
            x0.as_ptr(),
            core::ptr::null(),
            core::ptr::null(),
            &opts,
            x_out.as_mut_ptr(),
            core::ptr::null_mut(),
            &mut res_v1,
        );
        return Ok(vec![
            abi.abi_version as f64,
            abi.struct_size as f64,
            rc as f64,
            res_v1.status as f64,
        ]);
    }

    let obj = XsolverObjectiveV1 {
        struct_size: core::mem::size_of::<XsolverObjectiveV1>() as u32,
        flags: if test_mode == 3 {
            0
        } else {
            XSOLVER_OBJ_THREAD_SAFE
        },
        dim: 4,
        userdata: core::ptr::null_mut(),
        eval_fg: Some(styblinski_fg),
        eval_f: None,
        eval_hvp: None,
    };
    let x0 = [2.8; 4];
    let lo = [-5.0; 4];
    let hi = [5.0; 4];
    let mut best_x = [0.0; 4];
    let mut ms_res = XsolverMultistartResultV1 {
        struct_size: core::mem::size_of::<XsolverMultistartResultV1>() as u32,
        status: 0,
        best: XsolverResultV1 {
            struct_size: core::mem::size_of::<XsolverResultV1>() as u32,
            status: 0,
            f: 0.0,
            grad_inf_norm: 0.0,
            grad_l2_norm: 0.0,
            last_step_norm: 0.0,
            cond_est: 0.0,
            iterations: 0,
            f_evals: 0,
            g_evals: 0,
            hvp_evals: 0,
            n_active_bounds: 0,
        },
        total_f_evals: 0,
        total_g_evals: 0,
        total_hvp_evals: 0,
        n_explored: 0,
        n_polished: 0,
        n_basins: 0,
        n_threads_used: 0,
    };
    let rc = (abi.multistart)(
        &obj,
        x0.as_ptr(),
        lo.as_ptr(),
        hi.as_ptr(),
        &opts,
        &ms_opts,
        best_x.as_mut_ptr(),
        core::ptr::null_mut(),
        &mut ms_res,
        0,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    Ok(vec![
        abi.abi_version as f64,
        abi.struct_size as f64,
        rc as f64,
        ms_res.best.f,
        ms_res.n_basins as f64,
        ms_res.total_f_evals as f64,
        ms_res.n_threads_used as f64,
        best_x[0],
        best_x[1],
        best_x[2],
        best_x[3],
    ])
}
