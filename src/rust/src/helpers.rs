use std::cell::RefCell;

use savvy::{
    FunctionArgs, FunctionSexp, IntegerSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp,
    OwnedStringSexp, RealSexp, Sexp,
};
use xsolver_core::{
    ActiveGramObjective, BoxBounds, CompositeMethod, CompositeReport, EvalError, GroupSpec,
    HvpObjective, MultistartReport, NonconvexFamily, PathCriterion, PathReport, Preconditioner,
    SamplingMethod, SmoothObjective, SolveReport,
};

pub struct RCallbackState {
    pub fn_cb: FunctionSexp,
    pub gr_cb: Option<FunctionSexp>,
    pub hvp_cb: Option<FunctionSexp>,
    pub gram_cb: Option<FunctionSexp>,
    pub precond_cb: Option<FunctionSexp>,
    pub dim: usize,
    pub err: RefCell<Option<savvy::Error>>,
}

impl RCallbackState {
    pub fn capture_err(&self, e: savvy::Error) -> EvalError {
        let mut slot = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
        EvalError::Aborted
    }

    pub fn read_numeric_slice(
        &self,
        raw: savvy::ffi::SEXP,
        name: &str,
        out: &mut [f64],
    ) -> Result<(), EvalError> {
        if let Ok(rs) = RealSexp::try_from(Sexp(raw)) {
            let sl = rs.as_slice();
            if sl.len() != out.len() {
                return Err(self.capture_err(savvy::Error::new(format!(
                    "`{name}` must return length {} (got {})",
                    out.len(),
                    sl.len()
                ))));
            }
            if !sl.iter().all(|v| v.is_finite()) {
                return Err(EvalError::NonFinite);
            }
            out.copy_from_slice(sl);
            Ok(())
        } else if let Ok(is) = IntegerSexp::try_from(Sexp(raw)) {
            let sl = is.as_slice();
            if sl.len() != out.len() {
                return Err(self.capture_err(savvy::Error::new(format!(
                    "`{name}` must return length {} (got {})",
                    out.len(),
                    sl.len()
                ))));
            }
            for (dst, &iv) in out.iter_mut().zip(sl.iter()) {
                if iv == i32::MIN {
                    return Err(EvalError::NonFinite);
                }
                *dst = f64::from(iv);
            }
            Ok(())
        } else {
            Err(self.capture_err(savvy::Error::new(format!(
                "`{name}` must return a numeric vector"
            ))))
        }
    }

    pub fn call_f(&self, x: &[f64]) -> Result<f64, EvalError> {
        if self.err.borrow().is_some() {
            return Err(EvalError::Aborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        let res = self.fn_cb.call(args).map_err(|e| self.capture_err(e))?;
        let mut out = [0.0_f64; 1];
        self.read_numeric_slice(res.inner(), "fn", &mut out)?;
        Ok(out[0])
    }

    pub fn call_gr(&self, x: &[f64], g: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref gr_cb) = self.gr_cb else {
            return Err(EvalError::Aborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::Aborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        let res = gr_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "gr", g)
    }

    pub fn call_hvp(&self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref hvp_cb) = self.hvp_cb else {
            return Err(EvalError::Aborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::Aborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        let v_sexp = OwnedRealSexp::try_from_slice(v).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        args.add("v", v_sexp).map_err(|e| self.capture_err(e))?;
        let res = hvp_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "hvp", hv)
    }

    pub fn call_gram(&self, x: &[f64], active: &[usize], out: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref gram_cb) = self.gram_cb else {
            return Err(EvalError::Aborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::Aborted);
        }
        let act_i32: Vec<i32> = active.iter().map(|&idx| (idx + 1) as i32).collect();
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        let a_sexp = OwnedIntegerSexp::try_from_slice(&act_i32).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        args.add("active", a_sexp).map_err(|e| self.capture_err(e))?;
        let res = gram_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "gram", out)
    }

    pub fn call_precond(&self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref p_cb) = self.precond_cb else {
            return Err(EvalError::Aborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::Aborted);
        }
        let mut args = FunctionArgs::new();
        let r_sexp = OwnedRealSexp::try_from_slice(r).map_err(|e| self.capture_err(e))?;
        args.add("r", r_sexp).map_err(|e| self.capture_err(e))?;
        let res = p_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "precond", z)
    }
}

pub struct RAnalyticObjective<'a>(pub &'a RCallbackState);

impl<'a> SmoothObjective for RAnalyticObjective<'a> {
    fn dim(&self) -> usize {
        self.0.dim
    }
    fn eval_f(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        self.0.call_f(x)
    }
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        let f = self.0.call_f(x)?;
        self.0.call_gr(x, g)?;
        Ok(f)
    }
}

impl<'a> HvpObjective for RAnalyticObjective<'a> {
    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        if self.0.hvp_cb.is_some() {
            self.0.call_hvp(x, v, hv)
        } else {
            // Forward-difference HVP fallback using analytic `gr` when user provided `gram` without `hvp`
            let n = self.dim();
            let vn = xsolver_core::linalg::nrm2(v);
            if vn <= 1e-30 {
                hv.fill(0.0);
                return Ok(());
            }
            let xn = xsolver_core::linalg::nrm2(x);
            let h = 1e-7 * (1.0 + xn) / vn;
            let mut g0 = vec![0.0; n];
            let mut g1 = vec![0.0; n];
            let mut xp = vec![0.0; n];
            self.0.call_gr(x, &mut g0)?;
            for i in 0..n {
                xp[i] = x[i] + h * v[i];
            }
            self.0.call_gr(&xp, &mut g1)?;
            let inv_h = 1.0 / h;
            for i in 0..n {
                hv[i] = (g1[i] - g0[i]) * inv_h;
            }
            Ok(())
        }
    }
}

impl<'a> ActiveGramObjective for RAnalyticObjective<'a> {
    fn eval_active_gram(
        &mut self,
        x: &[f64],
        active: &[usize],
        gram_out: &mut [f64],
    ) -> Result<(), EvalError> {
        if self.0.gram_cb.is_some() {
            self.0.call_gram(x, active, gram_out)
        } else {
            let n = self.dim();
            let k = active.len();
            if gram_out.len() != k * k {
                return Err(EvalError::DomainError);
            }
            if k == 0 {
                return Ok(());
            }
            let mut e = vec![0.0; n];
            let mut hv = vec![0.0; n];
            for (col, &idx) in active.iter().enumerate() {
                e[idx] = 1.0;
                self.eval_hvp(x, &e, &mut hv)?;
                e[idx] = 0.0;
                for (row, &r_idx) in active.iter().enumerate() {
                    gram_out[row + col * k] = hv[r_idx];
                }
            }
            for j in 0..k {
                for i in (j + 1)..k {
                    let sym = 0.5 * (gram_out[i + j * k] + gram_out[j + i * k]);
                    gram_out[i + j * k] = sym;
                    gram_out[j + i * k] = sym;
                }
            }
            Ok(())
        }
    }
}

pub struct RCallbackPrecond<'a>(pub &'a RCallbackState);

impl<'a> Preconditioner for RCallbackPrecond<'a> {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError> {
        self.0.call_precond(r, z)
    }
}

pub fn parse_groups(
    group_ids: &[i32],
    group_weights: &[f64],
    dim: usize,
) -> savvy::Result<(Vec<Vec<usize>>, Vec<f64>)> {
    if group_ids.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if group_ids.len() != dim {
        return Err(savvy::Error::new("`groups` length must match `length(par)`"));
    }
    let mut max_id = 0i32;
    for &id in group_ids {
        if id > max_id {
            max_id = id;
        }
    }
    if max_id <= 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_groups = max_id as usize;
    if group_weights.len() != n_groups {
        return Err(savvy::Error::new("`group_weights` length must match max(groups)"));
    }
    let mut buckets = vec![Vec::new(); n_groups];
    for (j, &id) in group_ids.iter().enumerate() {
        if id > 0 {
            buckets[(id - 1) as usize].push(j);
        }
    }
    let mut out_idx = Vec::new();
    let mut out_w = Vec::new();
    for (b, &w) in buckets.into_iter().zip(group_weights.iter()) {
        if !b.is_empty() {
            out_idx.push(b);
            out_w.push(w);
        }
    }
    Ok((out_idx, out_w))
}

pub fn make_group_specs<'a>(idx_vecs: &'a [Vec<usize>], weights: &[f64]) -> Vec<GroupSpec<'a>> {
    idx_vecs
        .iter()
        .zip(weights.iter())
        .map(|(v, &w)| GroupSpec {
            indices: v.as_slice(),
            weight: w,
        })
        .collect()
}

pub fn parse_composite_method(
    method: &str,
    lbfgs_memory: i32,
    cg_switch_threshold: i32,
    anderson_memory: i32,
    eps_init: f64,
    homotopy: bool,
    polish: bool,
) -> savvy::Result<CompositeMethod> {
    match method {
        "prox_newton" => Ok(CompositeMethod::ProxNewton {
            cg_switch_threshold: cg_switch_threshold.max(1) as usize,
        }),
        "fista_bb" => Ok(CompositeMethod::FistaBb {
            anderson_memory: anderson_memory.max(0) as usize,
        }),
        "owlqn" => Ok(CompositeMethod::OwlQn {
            memory: lbfgs_memory.max(1) as usize,
        }),
        "tmpn_orthant" => Ok(CompositeMethod::TmpnOrthant {
            memory: lbfgs_memory.max(1) as usize,
        }),
        "pseudo_huber" => Ok(CompositeMethod::PseudoHuber {
            eps_init,
            homotopy,
            polish,
        }),
        _ => Err(savvy::Error::new(format!("Unknown composite method '{method}'"))),
    }
}

pub fn parse_nonconvex(family: &str, gamma: f64, tau: f64) -> savvy::Result<NonconvexFamily> {
    match family {
        "convex" => Ok(NonconvexFamily::Convex),
        "mcp" => Ok(NonconvexFamily::Mcp { gamma, tau }),
        "scad" => Ok(NonconvexFamily::Scad { a: gamma, tau }),
        _ => Err(savvy::Error::new(format!("Unknown penalty family '{family}'"))),
    }
}

pub fn parse_criterion(crit: &str, ebic_gamma: f64) -> savvy::Result<PathCriterion> {
    match crit {
        "AIC" | "aic" => Ok(PathCriterion::Aic),
        "AICc" | "aicc" => Ok(PathCriterion::Aicc),
        "BIC" | "bic" => Ok(PathCriterion::Bic),
        "EBIC" | "ebic" => Ok(PathCriterion::Ebic { gamma: ebic_gamma }),
        _ => Err(savvy::Error::new(format!("Unknown criterion '{crit}'"))),
    }
}

pub fn report_to_sexp(rep: SolveReport) -> savvy::Result<Sexp> {
    let has_invh = rep.inv_hessian_lt.is_some();
    let mut out = OwnedListSexp::new(if has_invh { 14 } else { 13 }, true)?;
    out.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.x)?)?;
    out.set_name_and_value(1, "value", OwnedRealSexp::try_from_scalar(rep.f)?)?;
    out.set_name_and_value(2, "grad", OwnedRealSexp::try_from_slice(&rep.grad)?)?;
    out.set_name_and_value(3, "grad_inf_norm", OwnedRealSexp::try_from_scalar(rep.grad_inf_norm)?)?;
    out.set_name_and_value(4, "grad_l2_norm", OwnedRealSexp::try_from_scalar(rep.grad_l2_norm)?)?;
    out.set_name_and_value(5, "last_step_norm", OwnedRealSexp::try_from_scalar(rep.last_step_norm)?)?;
    out.set_name_and_value(6, "iterations", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.iterations).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(7, "f_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.f_evals).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(8, "g_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.g_evals).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(9, "hvp_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.hvp_evals).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(10, "n_active_bounds", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.n_active_bounds).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(11, "convergence", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    out.set_name_and_value(12, "message", OwnedStringSexp::try_from_scalar(rep.status.message())?)?;
    if let Some(ref ilt) = rep.inv_hessian_lt {
        out.set_name_and_value(13, "invhessian_lt", OwnedRealSexp::try_from_slice(ilt)?)?;
    }
    Ok(out.into())
}

pub fn composite_report_to_sexp(rep: CompositeReport) -> savvy::Result<Sexp> {
    let mut out = OwnedListSexp::new(12, true)?;
    out.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.x)?)?;
    out.set_name_and_value(1, "value", OwnedRealSexp::try_from_scalar(rep.f_total)?)?;
    out.set_name_and_value(2, "f_smooth", OwnedRealSexp::try_from_scalar(rep.f_smooth)?)?;
    out.set_name_and_value(3, "penalty", OwnedRealSexp::try_from_scalar(rep.penalty_value)?)?;
    out.set_name_and_value(4, "grad_smooth", OwnedRealSexp::try_from_slice(&rep.grad_smooth)?)?;
    out.set_name_and_value(5, "kkt_residual", OwnedRealSexp::try_from_scalar(rep.kkt_residual)?)?;
    out.set_name_and_value(6, "df", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.nnz).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(7, "iterations", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.iterations).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(8, "f_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.f_evals).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(9, "hvp_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.hvp_evals).unwrap_or(i32::MAX))?)?;
    out.set_name_and_value(10, "convergence", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    out.set_name_and_value(11, "message", OwnedStringSexp::try_from_scalar(rep.status.message())?)?;
    Ok(out.into())
}

pub fn path_report_to_sexp(rep: PathReport, p: usize) -> savvy::Result<Sexp> {
    let k = rep.steps.len();
    let mut lambdas = Vec::with_capacity(k);
    let mut coefs = vec![0.0; p * k];
    let mut f_smooth = Vec::with_capacity(k);
    let mut penalty = Vec::with_capacity(k);
    let mut df = Vec::with_capacity(k);
    let mut kkt = Vec::with_capacity(k);
    let mut ic = Vec::with_capacity(k);
    let mut iters = Vec::with_capacity(k);
    let mut evals = Vec::with_capacity(k);
    for (col, st) in rep.steps.iter().enumerate() {
        lambdas.push(st.lambda);
        for row in 0..p {
            coefs[row + col * p] = st.x[row];
        }
        f_smooth.push(st.f_smooth);
        penalty.push(st.penalty_value);
        df.push(i32::try_from(st.df).unwrap_or(i32::MAX));
        kkt.push(st.kkt_residual);
        ic.push(st.ic_score);
        iters.push(i32::try_from(st.iterations).unwrap_or(i32::MAX));
        evals.push(i32::try_from(st.f_evals).unwrap_or(i32::MAX));
    }
    let mut out = OwnedListSexp::new(13, true)?;
    out.set_name_and_value(0, "lambda_max", OwnedRealSexp::try_from_scalar(rep.lambda_max)?)?;
    out.set_name_and_value(1, "lambdas", OwnedRealSexp::try_from_slice(&lambdas)?)?;
    out.set_name_and_value(2, "coefs_flat", OwnedRealSexp::try_from_slice(&coefs)?)?;
    out.set_name_and_value(3, "f_smooth", OwnedRealSexp::try_from_slice(&f_smooth)?)?;
    out.set_name_and_value(4, "penalty", OwnedRealSexp::try_from_slice(&penalty)?)?;
    out.set_name_and_value(5, "df", OwnedIntegerSexp::try_from_slice(&df)?)?;
    out.set_name_and_value(6, "kkt_residual", OwnedRealSexp::try_from_slice(&kkt)?)?;
    out.set_name_and_value(7, "ic", OwnedRealSexp::try_from_slice(&ic)?)?;
    out.set_name_and_value(8, "iterations", OwnedIntegerSexp::try_from_slice(&iters)?)?;
    out.set_name_and_value(9, "f_evals", OwnedIntegerSexp::try_from_slice(&evals)?)?;
    let sel = if rep.steps.is_empty() {
        i32::MIN
    } else {
        (rep.best_index + 1) as i32
    };
    out.set_name_and_value(10, "selected", OwnedIntegerSexp::try_from_scalar(sel)?)?;
    out.set_name_and_value(11, "convergence", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    out.set_name_and_value(12, "message", OwnedStringSexp::try_from_scalar(rep.status.message())?)?;
    Ok(out.into())
}

pub fn parse_sampling(sampling: &str) -> savvy::Result<SamplingMethod> {
    match sampling {
        "auto" => Ok(SamplingMethod::Auto),
        "sobol" => Ok(SamplingMethod::Sobol),
        "lhs" => Ok(SamplingMethod::Lhs),
        "custom" => Ok(SamplingMethod::Custom),
        _ => Err(savvy::Error::new(format!("Unknown sampling method '{sampling}'"))),
    }
}

pub fn multistart_report_to_sexp(rep: MultistartReport, dim: usize) -> savvy::Result<Sexp> {
    let nb = rep.basins.len();
    let ns = rep.starts.len();
    let mut b_start = Vec::with_capacity(nb);
    let mut b_val = Vec::with_capacity(nb);
    let mut b_ginf = Vec::with_capacity(nb);
    let mut b_stat = Vec::with_capacity(nb);
    let mut b_conv = Vec::with_capacity(nb);
    let mut b_mult = Vec::with_capacity(nb);
    let mut b_fev = Vec::with_capacity(nb);
    let mut b_iter = Vec::with_capacity(nb);
    let mut basin_pars = vec![0.0; dim * nb];
    for (col, b) in rep.basins.iter().enumerate() {
        b_start.push((b.start_index + 1) as i32);
        b_val.push(b.report.f);
        b_ginf.push(b.report.grad_inf_norm);
        b_stat.push(if b.is_stationary { 1i32 } else { 0i32 });
        b_conv.push(b.report.status.code());
        b_mult.push(i32::try_from(b.multiplicity).unwrap_or(i32::MAX));
        b_fev.push(i32::try_from(b.report.f_evals).unwrap_or(i32::MAX));
        b_iter.push(i32::try_from(b.report.iterations).unwrap_or(i32::MAX));
        if b.report.x.len() == dim {
            basin_pars[col * dim..(col + 1) * dim].copy_from_slice(&b.report.x);
        }
    }
    let mut start_pars = vec![0.0; dim * ns];
    for (col, st) in rep.starts.iter().enumerate() {
        if st.len() == dim {
            start_pars[col * dim..(col + 1) * dim].copy_from_slice(st);
        }
    }
    let samp_str = match rep.sampling_used {
        SamplingMethod::Auto => "auto",
        SamplingMethod::Sobol => "sobol",
        SamplingMethod::Lhs => "lhs",
        SamplingMethod::Custom => "custom",
    };

    let mut full = OwnedListSexp::new(24, true)?;
    full.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.best.x)?)?;
    full.set_name_and_value(1, "value", OwnedRealSexp::try_from_scalar(rep.best.f)?)?;
    full.set_name_and_value(2, "grad", OwnedRealSexp::try_from_slice(&rep.best.grad)?)?;
    full.set_name_and_value(3, "grad_inf_norm", OwnedRealSexp::try_from_scalar(rep.best.grad_inf_norm)?)?;
    full.set_name_and_value(4, "convergence", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    full.set_name_and_value(5, "message", OwnedStringSexp::try_from_scalar(rep.status.message())?)?;
    full.set_name_and_value(6, "total_f_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.total_f_evals).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(7, "total_g_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.total_g_evals).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(8, "total_hvp_evals", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.total_hvp_evals).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(9, "n_starts", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.n_starts).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(10, "n_explored", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.n_explored).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(11, "n_polished", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.n_polished).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(12, "n_threads_used", OwnedIntegerSexp::try_from_scalar(i32::try_from(rep.n_threads_used).unwrap_or(i32::MAX))?)?;
    full.set_name_and_value(13, "sampling", OwnedStringSexp::try_from_scalar(samp_str)?)?;
    full.set_name_and_value(14, "basin_start_index", OwnedIntegerSexp::try_from_slice(&b_start)?)?;
    full.set_name_and_value(15, "basin_value", OwnedRealSexp::try_from_slice(&b_val)?)?;
    full.set_name_and_value(16, "basin_grad_inf_norm", OwnedRealSexp::try_from_slice(&b_ginf)?)?;
    full.set_name_and_value(17, "basin_stationary", OwnedIntegerSexp::try_from_slice(&b_stat)?)?;
    full.set_name_and_value(18, "basin_convergence", OwnedIntegerSexp::try_from_slice(&b_conv)?)?;
    full.set_name_and_value(19, "basin_multiplicity", OwnedIntegerSexp::try_from_slice(&b_mult)?)?;
    full.set_name_and_value(20, "basin_f_evals", OwnedIntegerSexp::try_from_slice(&b_fev)?)?;
    full.set_name_and_value(21, "basin_iterations", OwnedIntegerSexp::try_from_slice(&b_iter)?)?;
    full.set_name_and_value(22, "basin_pars_flat", OwnedRealSexp::try_from_slice(&basin_pars)?)?;
    full.set_name_and_value(23, "start_pars_flat", OwnedRealSexp::try_from_slice(&start_pars)?)?;
    Ok(full.into())
}

pub fn bounds_from_sexp<'a>(lower: &'a RealSexp, upper: &'a RealSexp) -> Option<BoxBounds<'a>> {
    if lower.is_empty() && upper.is_empty() {
        None
    } else {
        Some(BoxBounds {
            lower: lower.as_slice(),
            upper: upper.as_slice(),
        })
    }
}
