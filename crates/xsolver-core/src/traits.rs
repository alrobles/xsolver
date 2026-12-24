use crate::linalg::nrm2;
use crate::types::{EvalError, FiniteDiffKind};
use alloc::vec;
use alloc::vec::Vec;

/// Smooth objective providing value and gradient at `x`.
pub trait SmoothObjective {
    fn dim(&self) -> usize;
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError>;

    fn eval_f(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        let mut g = vec![0.0; self.dim()];
        self.eval_fg(x, &mut g)
    }

    /// Optional `(f_evals, g_evals)` counters when scalar evaluations differ from `eval_fg` calls.
    fn eval_counts(&self) -> Option<(usize, usize)> {
        None
    }
}

/// Second-order objective providing Hessian-vector products (Phase 2).
pub trait HvpObjective: SmoothObjective {
    /// Optional hook called once per outer step at fixed `x` to amortize forward state.
    fn prepare_hvp(&mut self, _x: &[f64]) -> Result<(), EvalError> {
        Ok(())
    }
    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError>;
}

/// Active-set dense Gram Hessian provider (Phase 3, e.g. `maxentrust` pre-centered Gram).
pub trait ActiveGramObjective: HvpObjective {
    /// Fill `active.len() x active.len()` symmetric Gram matrix `gram_out` (column-major).
    /// Default implementation extracts columns via `eval_hvp` on unit basis vectors.
    fn eval_active_gram(
        &mut self,
        x: &[f64],
        active: &[usize],
        gram_out: &mut [f64],
    ) -> Result<(), EvalError> {
        let n = self.dim();
        let k = active.len();
        if gram_out.len() != k * k {
            return Err(EvalError::DomainError);
        }
        if k == 0 {
            return Ok(());
        }
        self.prepare_hvp(x)?;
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

/// Proximal operator for composite penalties (Phase 3).
pub trait ProxPenalty {
    fn eval_penalty(&self, x: &[f64]) -> f64;
    fn eval_prox(&self, x: &[f64], step: f64, out: &mut [f64]);
    fn subgrad_norm(&self, x: &[f64], grad: &[f64]) -> f64;
}

/// Symmetric positive-definite preconditioner (Phase 2, e.g. `lkj::CVineFactor`).
pub trait Preconditioner {
    /// Optional hook called once per outer step at fixed `x`.
    fn prepare(&mut self, _x: &[f64]) -> Result<(), EvalError> {
        Ok(())
    }
    fn apply(&mut self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError>;
}

/// Adapter wrapping a closure `FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>`.
pub struct FnFgObjective<F> {
    dim: usize,
    f: F,
}

impl<F> FnFgObjective<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
{
    pub fn new(dim: usize, f: F) -> Self {
        Self { dim, f }
    }
}

impl<F> SmoothObjective for FnFgObjective<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        (self.f)(x, g)
    }
}

/// Finite-difference gradient adapter for value-only objectives.
pub struct FiniteDiffObjective<F> {
    dim: usize,
    f: F,
    kind: FiniteDiffKind,
    rel_step: f64,
    abs_step: f64,
    x_buf: Vec<f64>,
    f_calls: usize,
}

impl<F> FiniteDiffObjective<F>
where
    F: FnMut(&[f64]) -> Result<f64, EvalError>,
{
    pub fn new(dim: usize, f: F, kind: FiniteDiffKind, rel_step: f64, abs_step: f64) -> Self {
        Self {
            dim,
            f,
            kind,
            rel_step,
            abs_step,
            x_buf: vec![0.0; dim],
            f_calls: 0,
        }
    }

    #[inline]
    fn step_for(&self, xj: f64) -> f64 {
        libm::fabs(xj) * self.rel_step + self.abs_step
    }
}

impl<F> SmoothObjective for FiniteDiffObjective<F>
where
    F: FnMut(&[f64]) -> Result<f64, EvalError>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval_counts(&self) -> Option<(usize, usize)> {
        Some((self.f_calls, 0))
    }

    #[inline]
    fn eval_f(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        self.f_calls += 1;
        let val = (self.f)(x)?;
        if val.is_finite() {
            Ok(val)
        } else {
            Err(EvalError::NonFinite)
        }
    }

    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        #[inline]
        fn eval_checked<F: FnMut(&[f64]) -> Result<f64, EvalError>>(
            f: &mut F,
            x: &[f64],
            f_calls: &mut usize,
        ) -> Result<f64, EvalError> {
            *f_calls += 1;
            let v = f(x)?;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(EvalError::NonFinite)
            }
        }
        let f0 = eval_checked(&mut self.f, x, &mut self.f_calls)?;
        self.x_buf.copy_from_slice(x);
        for j in 0..self.dim {
            let h = self.step_for(x[j]);
            match self.kind {
                FiniteDiffKind::Forward => {
                    self.x_buf[j] = x[j] + h;
                    let fp = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    g[j] = (fp - f0) / h;
                }
                FiniteDiffKind::Central => {
                    self.x_buf[j] = x[j] + h;
                    let fp = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    self.x_buf[j] = x[j] - h;
                    let fm = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    g[j] = (fp - fm) / (2.0 * h);
                }
                FiniteDiffKind::Richardson4 => {
                    self.x_buf[j] = x[j] + h;
                    let fp1 = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    self.x_buf[j] = x[j] - h;
                    let fm1 = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    let h2 = 0.5 * h;
                    self.x_buf[j] = x[j] + h2;
                    let fp2 = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    self.x_buf[j] = x[j] - h2;
                    let fm2 = eval_checked(&mut self.f, &self.x_buf, &mut self.f_calls)?;
                    let d1 = (fp1 - fm1) / (2.0 * h);
                    let d2 = (fp2 - fm2) / h;
                    g[j] = (4.0 * d2 - d1) / 3.0;
                }
            }
            self.x_buf[j] = x[j];
        }
        Ok(f0)
    }
}

/// No-op identity preconditioner (`z = r`).
#[derive(Clone, Copy, Debug, Default)]
pub struct IdentityPreconditioner;

impl Preconditioner for IdentityPreconditioner {
    #[inline]
    fn apply(&mut self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError> {
        z.copy_from_slice(r);
        Ok(())
    }
}

/// Diagonal (Jacobi) preconditioner `z_j = r_j / d_j` with `d_j > 0`.
#[derive(Clone, Debug)]
pub struct DiagonalPreconditioner {
    inv_diag: Vec<f64>,
}

impl DiagonalPreconditioner {
    pub fn new(diag: &[f64]) -> Result<Self, EvalError> {
        let mut inv_diag = Vec::with_capacity(diag.len());
        for &d in diag {
            if !d.is_finite() || d <= 0.0 {
                return Err(EvalError::DomainError);
            }
            inv_diag.push(1.0 / d);
        }
        Ok(Self { inv_diag })
    }
}

impl Preconditioner for DiagonalPreconditioner {
    #[inline]
    fn apply(&mut self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError> {
        if r.len() != self.inv_diag.len() || z.len() != self.inv_diag.len() {
            return Err(EvalError::DomainError);
        }
        for ((zi, &ri), &id) in z.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
            *zi = ri * id;
        }
        Ok(())
    }
}

/// Closure-backed preconditioner for custom `M^{-1} r` operators (e.g. `lkj::CVineFactor`).
pub struct FnPreconditioner<F> {
    f: F,
}

impl<F> FnPreconditioner<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), EvalError>,
{
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<F> Preconditioner for FnPreconditioner<F>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn apply(&mut self, r: &[f64], z: &mut [f64]) -> Result<(), EvalError> {
        (self.f)(r, z)
    }
}

/// Second-order objective backed by analytic `(fg, hvp)` closures.
pub struct FnHvpObjective<FG, HVP> {
    dim: usize,
    fg: FG,
    hvp: HVP,
}

impl<FG, HVP> FnHvpObjective<FG, HVP>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
{
    pub fn new(dim: usize, fg: FG, hvp: HVP) -> Self {
        Self { dim, fg, hvp }
    }
}

impl<FG, HVP> SmoothObjective for FnHvpObjective<FG, HVP>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        (self.fg)(x, g)
    }
}

impl<FG, HVP> HvpObjective for FnHvpObjective<FG, HVP>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        (self.hvp)(x, v, hv)
    }
}

impl<FG, HVP> ActiveGramObjective for FnHvpObjective<FG, HVP>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
{
}

/// Active-set Gram objective backed by `(fg, hvp, gram)` closures.
pub struct FnGramObjective<FG, HVP, GRAM> {
    dim: usize,
    fg: FG,
    hvp: HVP,
    gram: GRAM,
}

impl<FG, HVP, GRAM> FnGramObjective<FG, HVP, GRAM>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
    GRAM: FnMut(&[f64], &[usize], &mut [f64]) -> Result<(), EvalError>,
{
    pub fn new(dim: usize, fg: FG, hvp: HVP, gram: GRAM) -> Self {
        Self { dim, fg, hvp, gram }
    }
}

impl<FG, HVP, GRAM> SmoothObjective for FnGramObjective<FG, HVP, GRAM>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
    GRAM: FnMut(&[f64], &[usize], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        (self.fg)(x, g)
    }
}

impl<FG, HVP, GRAM> HvpObjective for FnGramObjective<FG, HVP, GRAM>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
    GRAM: FnMut(&[f64], &[usize], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        (self.hvp)(x, v, hv)
    }
}

impl<FG, HVP, GRAM> ActiveGramObjective for FnGramObjective<FG, HVP, GRAM>
where
    FG: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    HVP: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
    GRAM: FnMut(&[f64], &[usize], &mut [f64]) -> Result<(), EvalError>,
{
    #[inline]
    fn eval_active_gram(
        &mut self,
        x: &[f64],
        active: &[usize],
        gram_out: &mut [f64],
    ) -> Result<(), EvalError> {
        (self.gram)(x, active, gram_out)
    }
}

/// Forward-difference Hessian-vector product adapter wrapping any `SmoothObjective`.
pub struct FiniteDiffHvp<'a, O: SmoothObjective + ?Sized> {
    inner: &'a mut O,
    x_base: Vec<f64>,
    g_base: Vec<f64>,
    g_pert: Vec<f64>,
    x_pert: Vec<f64>,
    rel_step: f64,
    base_ready: bool,
    fg_calls: usize,
    extra_fg_calls: usize,
}

impl<'a, O: SmoothObjective + ?Sized> FiniteDiffHvp<'a, O> {
    pub fn new(inner: &'a mut O) -> Self {
        Self::with_rel_step(inner, 1e-7)
    }

    pub fn with_rel_step(inner: &'a mut O, rel_step: f64) -> Self {
        let n = inner.dim();
        Self {
            inner,
            x_base: vec![0.0; n],
            g_base: vec![0.0; n],
            g_pert: vec![0.0; n],
            x_pert: vec![0.0; n],
            rel_step,
            base_ready: false,
            fg_calls: 0,
            extra_fg_calls: 0,
        }
    }
}

impl<'a, O: SmoothObjective + ?Sized> SmoothObjective for FiniteDiffHvp<'a, O> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn eval_fg(&mut self, x: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
        self.fg_calls += 1;
        let f = self.inner.eval_fg(x, g)?;
        self.x_base.copy_from_slice(x);
        self.g_base.copy_from_slice(g);
        self.base_ready = true;
        Ok(f)
    }

    #[inline]
    fn eval_counts(&self) -> Option<(usize, usize)> {
        match self.inner.eval_counts() {
            Some((f, g)) => Some((f, g)),
            None => Some((
                self.fg_calls + self.extra_fg_calls,
                self.fg_calls + self.extra_fg_calls,
            )),
        }
    }
}

impl<'a, O: SmoothObjective + ?Sized> HvpObjective for FiniteDiffHvp<'a, O> {
    fn prepare_hvp(&mut self, x: &[f64]) -> Result<(), EvalError> {
        if !self.base_ready || self.x_base.as_slice() != x {
            let _ = self.inner.eval_fg(x, &mut self.g_base)?;
            self.x_base.copy_from_slice(x);
            self.extra_fg_calls += 1;
            self.base_ready = true;
        }
        Ok(())
    }

    fn eval_hvp(&mut self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        let n = self.inner.dim();
        let vn = nrm2(v);
        if vn <= 1e-30 {
            hv.fill(0.0);
            return Ok(());
        }
        if !self.base_ready || self.x_base.as_slice() != x {
            self.prepare_hvp(x)?;
        }
        let xn = nrm2(x);
        let h = self.rel_step * (1.0 + xn) / vn;
        for i in 0..n {
            self.x_pert[i] = x[i] + h * v[i];
        }
        self.extra_fg_calls += 1;
        let _ = self.inner.eval_fg(&self.x_pert, &mut self.g_pert)?;
        let inv_h = 1.0 / h;
        for i in 0..n {
            hv[i] = (self.g_pert[i] - self.g_base[i]) * inv_h;
        }
        Ok(())
    }
}

impl<'a, O: SmoothObjective + ?Sized> ActiveGramObjective for FiniteDiffHvp<'a, O> {}
