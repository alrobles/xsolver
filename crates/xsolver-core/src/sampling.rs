use alloc::vec::Vec;

use crate::types::SolveStatus;

/// Low-discrepancy sampling strategy for multi-start initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMethod {
    Auto,
    Sobol,
    Lhs,
    Custom,
}

/// Deterministic 64-bit SplitMix64 PRNG (`#![no_std]`, zero `unsafe`).
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample strictly inside `(0, 1)`: `[2^-53, 1 - 2^-53]`.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        const INV_2_52: f64 = 1.0 / 4_503_599_627_370_496.0;
        (((self.next_u64() >> 12) as f64) + 0.5) * INV_2_52
    }

    /// Unbiased uniform integer in `0..bound` (`bound >= 1`).
    #[inline]
    pub fn next_bounded(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = u64::MAX - (u64::MAX % b);
        loop {
            let r = self.next_u64();
            if r < threshold {
                return (r % b) as usize;
            }
        }
    }
}

/// Validate and optionally digitally-shift external unit-hypercube samples
/// (`out[i + n_points * j]` in `[0, 1]`) so all coordinates lie strictly in `(0, 1)`.
pub fn prepare_unit_samples_colmajor(
    unit_colmajor: &mut [f64],
    n_points: usize,
    dim: usize,
    seed: u64,
) -> Result<(), SolveStatus> {
    if dim == 0 {
        return Err(SolveStatus::InvalidInput(-2));
    }
    let Some(req) = n_points.checked_mul(dim) else {
        return Err(SolveStatus::InvalidInput(-3));
    };
    if unit_colmajor.len() < req {
        return Err(SolveStatus::InvalidInput(-3));
    }
    for &u in &unit_colmajor[..req] {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(SolveStatus::InvalidInput(-3));
        }
    }
    if n_points == 0 {
        return Ok(());
    }

    const TWO_32: f64 = 4_294_967_296.0;
    const INV_2_32: f64 = 1.0 / TWO_32;
    if seed != 0 {
        let mut rng = SplitMix64::new(seed);
        for j in 0..dim {
            let shift_j = (rng.next_u64() >> 32) as u32;
            let col = &mut unit_colmajor[j * n_points..(j + 1) * n_points];
            for slot in col {
                let x = (libm::round(*slot * TWO_32) as u64).min(u32::MAX as u64) as u32;
                *slot = (((x ^ shift_j) as f64) + 0.5) * INV_2_32;
            }
        }
    } else {
        for slot in &mut unit_colmajor[..req] {
            *slot = (*slot).clamp(INV_2_32, 1.0 - INV_2_32);
        }
    }
    Ok(())
}

/// Generate `n_points` stratified Latin Hypercube points in `(0, 1)^dim` (column-major).
pub fn lhs_unit_colmajor(
    n_points: usize,
    dim: usize,
    seed: u64,
    out_colmajor: &mut [f64],
) -> Result<(), SolveStatus> {
    if dim == 0 {
        return Err(SolveStatus::InvalidInput(-2));
    }
    let Some(req) = n_points.checked_mul(dim) else {
        return Err(SolveStatus::InvalidInput(-3));
    };
    if out_colmajor.len() < req {
        return Err(SolveStatus::InvalidInput(-3));
    }
    if n_points == 0 {
        return Ok(());
    }

    let mut rng = SplitMix64::new(if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    });
    let mut perm: Vec<usize> = (0..n_points).collect();
    let inv_n = 1.0 / (n_points as f64);

    for j in 0..dim {
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = i;
        }
        for i in (1..n_points).rev() {
            let k = rng.next_bounded(i + 1);
            perm.swap(i, k);
        }
        let col_offset = j * n_points;
        for s in 0..n_points {
            out_colmajor[col_offset + s] = ((perm[s] as f64) + rng.next_open01()) * inv_n;
        }
    }
    Ok(())
}

/// Inverse standard normal CDF via Acklam's rational approximation (`|#err| < 1.15e-9`).
pub fn normal_icdf(p_in: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let p = p_in.clamp(1e-300, 1.0 - 1e-16);
    if p < P_LOW {
        let q = libm::sqrt(-2.0 * libm::log(p));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = libm::sqrt(-2.0 * libm::log(1.0 - p));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Map a unit sample `u in (0, 1)` to a coordinate inside `[eff_lo, eff_hi]`.
pub fn map_unit_to_coord(
    u: f64,
    x0_proj: f64,
    eff_lo: f64,
    eff_hi: f64,
    sample_radius: f64,
) -> f64 {
    if eff_lo == eff_hi {
        return eff_lo;
    }
    if eff_lo.is_finite() && eff_hi.is_finite() {
        return ((1.0 - u) * eff_lo + u * eff_hi).clamp(eff_lo, eff_hi);
    }
    let z = normal_icdf(u).clamp(-4.0, 4.0);
    if !eff_lo.is_finite() && !eff_hi.is_finite() {
        let val = x0_proj + sample_radius * (1.0 + libm::fabs(x0_proj).min(1e12)) * z;
        return if val.is_finite() { val } else { x0_proj };
    }
    if eff_lo.is_finite() {
        let dist = (x0_proj - eff_lo).max(0.0);
        let floor_scale = 1e-2 * sample_radius * (1.0 + libm::fabs(eff_lo).min(1e12));
        let (scale, sigma_log) = if dist > 0.0 {
            if sample_radius <= 3.0 {
                (dist.max(floor_scale), sample_radius)
            } else {
                ((dist * (sample_radius / 3.0)).max(floor_scale), 3.0)
            }
        } else {
            (sample_radius * (1.0 + libm::fabs(eff_lo).min(1e12)), 1.0)
        };
        let val = (eff_lo + scale * libm::exp(sigma_log * z)).max(eff_lo);
        return if val.is_finite() { val } else { x0_proj };
    }
    let dist = (eff_hi - x0_proj).max(0.0);
    let floor_scale = 1e-2 * sample_radius * (1.0 + libm::fabs(eff_hi).min(1e12));
    let (scale, sigma_log) = if dist > 0.0 {
        if sample_radius <= 3.0 {
            (dist.max(floor_scale), sample_radius)
        } else {
            ((dist * (sample_radius / 3.0)).max(floor_scale), 3.0)
        }
    } else {
        (sample_radius * (1.0 + libm::fabs(eff_hi).min(1e12)), 1.0)
    };
    let val = (eff_hi - scale * libm::exp(-sigma_log * z)).min(eff_hi);
    if val.is_finite() { val } else { x0_proj }
}
