use alloc::vec::Vec;

use crate::types::SolveStatus;

/// Maximum dimension supported by the embedded Joe & Kuo (2008) Sobol table.
pub const MAX_SOBOL_DIM: usize = 64;

/// Low-discrepancy sampling strategy for multi-start initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingMethod {
    Auto,
    Sobol,
    Lhs,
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

/// Authentic Joe & Kuo (2008) `new-joe-kuo-6.21201` primitive polynomials and
/// initial direction numbers `(degree s, coeff a, m_init[0..s])` for dims `2..=64`.
pub const SOBOL_JOE_KUO_64: [(u8, u16, [u16; 9]); 63] = [
    (1, 0, [1, 1, 1, 1, 1, 1, 1, 1, 1]),
    (2, 1, [1, 3, 1, 1, 1, 1, 1, 1, 1]),
    (3, 1, [1, 3, 1, 1, 1, 1, 1, 1, 1]),
    (3, 2, [1, 1, 1, 1, 1, 1, 1, 1, 1]),
    (4, 1, [1, 1, 3, 3, 1, 1, 1, 1, 1]),
    (4, 4, [1, 3, 5, 13, 1, 1, 1, 1, 1]),
    (5, 2, [1, 1, 5, 5, 17, 1, 1, 1, 1]),
    (5, 4, [1, 1, 5, 5, 5, 1, 1, 1, 1]),
    (5, 7, [1, 1, 7, 11, 19, 1, 1, 1, 1]),
    (5, 11, [1, 1, 5, 1, 1, 1, 1, 1, 1]),
    (5, 13, [1, 1, 1, 3, 11, 1, 1, 1, 1]),
    (5, 14, [1, 3, 5, 5, 31, 1, 1, 1, 1]),
    (6, 1, [1, 3, 3, 9, 7, 49, 1, 1, 1]),
    (6, 13, [1, 1, 1, 15, 21, 21, 1, 1, 1]),
    (6, 16, [1, 3, 1, 13, 27, 49, 1, 1, 1]),
    (6, 19, [1, 1, 1, 15, 7, 5, 1, 1, 1]),
    (6, 22, [1, 3, 1, 15, 13, 25, 1, 1, 1]),
    (6, 25, [1, 1, 5, 5, 19, 61, 1, 1, 1]),
    (7, 1, [1, 3, 7, 11, 23, 15, 103, 1, 1]),
    (7, 4, [1, 3, 7, 13, 13, 15, 69, 1, 1]),
    (7, 7, [1, 1, 3, 13, 7, 35, 63, 1, 1]),
    (7, 8, [1, 3, 5, 9, 1, 25, 53, 1, 1]),
    (7, 14, [1, 3, 1, 13, 9, 35, 107, 1, 1]),
    (7, 19, [1, 3, 1, 5, 27, 61, 31, 1, 1]),
    (7, 21, [1, 1, 5, 11, 19, 41, 61, 1, 1]),
    (7, 28, [1, 3, 5, 3, 3, 13, 69, 1, 1]),
    (7, 31, [1, 1, 7, 13, 1, 19, 1, 1, 1]),
    (7, 32, [1, 3, 7, 5, 13, 19, 59, 1, 1]),
    (7, 37, [1, 1, 3, 9, 25, 29, 41, 1, 1]),
    (7, 41, [1, 3, 5, 13, 23, 1, 55, 1, 1]),
    (7, 42, [1, 3, 7, 3, 13, 59, 17, 1, 1]),
    (7, 50, [1, 3, 1, 3, 5, 53, 69, 1, 1]),
    (7, 55, [1, 1, 5, 5, 23, 33, 13, 1, 1]),
    (7, 56, [1, 1, 7, 7, 1, 61, 123, 1, 1]),
    (7, 59, [1, 1, 7, 9, 13, 61, 49, 1, 1]),
    (7, 62, [1, 3, 3, 5, 3, 55, 33, 1, 1]),
    (8, 14, [1, 3, 1, 15, 31, 13, 49, 245, 1]),
    (8, 21, [1, 3, 5, 15, 31, 59, 63, 97, 1]),
    (8, 22, [1, 3, 1, 11, 11, 11, 77, 249, 1]),
    (8, 38, [1, 3, 1, 11, 27, 43, 71, 9, 1]),
    (8, 47, [1, 1, 7, 15, 21, 11, 81, 45, 1]),
    (8, 49, [1, 3, 7, 3, 25, 31, 65, 79, 1]),
    (8, 50, [1, 3, 1, 1, 19, 11, 3, 205, 1]),
    (8, 52, [1, 1, 5, 9, 19, 21, 29, 157, 1]),
    (8, 56, [1, 3, 7, 11, 1, 33, 89, 185, 1]),
    (8, 67, [1, 3, 3, 3, 15, 9, 79, 71, 1]),
    (8, 70, [1, 3, 7, 11, 15, 39, 119, 27, 1]),
    (8, 84, [1, 1, 3, 1, 11, 31, 97, 225, 1]),
    (8, 97, [1, 1, 1, 3, 23, 43, 57, 177, 1]),
    (8, 103, [1, 3, 7, 7, 17, 17, 37, 71, 1]),
    (8, 115, [1, 3, 1, 5, 27, 63, 123, 213, 1]),
    (8, 122, [1, 1, 3, 5, 11, 43, 53, 133, 1]),
    (9, 8, [1, 3, 5, 5, 29, 17, 47, 173, 479]),
    (9, 13, [1, 3, 3, 11, 3, 1, 109, 9, 69]),
    (9, 16, [1, 1, 1, 5, 17, 39, 23, 5, 343]),
    (9, 22, [1, 3, 1, 5, 25, 15, 31, 103, 499]),
    (9, 25, [1, 1, 1, 11, 11, 17, 63, 105, 183]),
    (9, 44, [1, 1, 5, 11, 9, 29, 97, 231, 363]),
    (9, 47, [1, 1, 5, 15, 19, 45, 41, 7, 383]),
    (9, 52, [1, 3, 7, 7, 31, 19, 83, 137, 221]),
    (9, 55, [1, 1, 1, 3, 23, 15, 111, 223, 83]),
    (9, 59, [1, 1, 5, 13, 31, 15, 55, 25, 161]),
    (9, 62, [1, 1, 3, 13, 25, 47, 39, 87, 257]),
];

/// Check whether `P(x) = x^s + a_1 x^{s-1} + ... + a_{s-1} x + 1` is primitive over GF(2).
pub fn is_primitive_gf2(s: u8, a: u16) -> bool {
    if s == 0 || s > 15 {
        return false;
    }
    let s_u32 = s as u32;
    let poly: u32 = (1u32 << s_u32) | ((a as u32) << 1) | 1u32;
    let order: u32 = (1u32 << s_u32) - 1u32;
    let mul = |mut x: u32, mut y: u32| -> u32 {
        let mut r = 0u32;
        while y != 0 {
            if (y & 1) != 0 {
                r ^= x;
            }
            x <<= 1;
            if (x & (1u32 << s_u32)) != 0 {
                x ^= poly;
            }
            y >>= 1;
        }
        r
    };
    let pow_x = |mut e: u32| -> u32 {
        let mut res = 1u32;
        let mut base = 2u32 % poly;
        while e != 0 {
            if (e & 1) != 0 {
                res = mul(res, base);
            }
            base = mul(base, base);
            e >>= 1;
        }
        res
    };
    if pow_x(order) != 1 {
        return false;
    }
    let mut q = 2u32;
    while q < order {
        if order.is_multiple_of(q) && pow_x(order / q) == 1 {
            return false;
        }
        q += 1;
    }
    true
}

fn fill_direction_numbers(dim_idx: usize, v: &mut [u32; 33]) {
    if dim_idx == 0 {
        for (k, slot) in v.iter_mut().enumerate().skip(1) {
            *slot = 1u32 << (32 - k);
        }
        return;
    }
    let (s_u8, a, m_init) = SOBOL_JOE_KUO_64[dim_idx - 1];
    let s = s_u8 as usize;
    for k in 1..=s {
        v[k] = (m_init[k - 1] as u32) << (32 - k);
    }
    for k in (s + 1)..=32 {
        let mut vk = v[k - s] ^ (v[k - s] >> s);
        for l in 1..s {
            if ((a >> (s - 1 - l)) & 1) != 0 {
                vk ^= v[k - l];
            }
        }
        v[k] = vk;
    }
}

/// Generate `n_points` Sobol points in `(0, 1)^dim` in column-major order (`out[i + n_points * j]`).
pub fn sobol_unit_colmajor(
    n_points: usize,
    dim: usize,
    seed: u64,
    skip: usize,
    out_colmajor: &mut [f64],
) -> Result<(), SolveStatus> {
    if dim == 0 {
        return Err(SolveStatus::InvalidInput(-2));
    }
    if dim > MAX_SOBOL_DIM {
        return Err(SolveStatus::InvalidInput(-8));
    }
    let Some(req) = n_points.checked_mul(dim) else {
        return Err(SolveStatus::InvalidInput(-3));
    };
    if out_colmajor.len() < req {
        return Err(SolveStatus::InvalidInput(-3));
    }
    let n0 = (skip.max(1)) as u64;
    if n0.saturating_add(n_points as u64) > (1u64 << 32) {
        return Err(SolveStatus::InvalidInput(-6));
    }
    if n_points == 0 {
        return Ok(());
    }

    const INV_2_32: f64 = 1.0 / 4_294_967_296.0;
    let g0 = n0 ^ (n0 >> 1);
    let mut rng = (seed != 0).then(|| SplitMix64::new(seed));
    let mut v = [0u32; 33];

    for j in 0..dim {
        fill_direction_numbers(j, &mut v);
        let shift_j = match rng.as_mut() {
            Some(r) => (r.next_u64() >> 32) as u32,
            None => 0u32,
        };
        let mut x = 0u32;
        for bit in 0..32 {
            if ((g0 >> bit) & 1) != 0 {
                x ^= v[bit + 1];
            }
        }
        let col_offset = j * n_points;
        out_colmajor[col_offset] = (((x ^ shift_j) as f64) + 0.5) * INV_2_32;

        for i in 1..n_points {
            let idx = n0 + (i as u64) - 1;
            let c = ((!idx).trailing_zeros() as usize) + 1;
            if c <= 32 {
                x ^= v[c];
            }
            out_colmajor[col_offset + i] = (((x ^ shift_j) as f64) + 0.5) * INV_2_32;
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
