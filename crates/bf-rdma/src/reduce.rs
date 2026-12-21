//! Deterministic FP32-accumulated reduction kernels shared across all backends
//! (`RdmaGroup`, `TcpGroup`, `InProcessGroup`).
//!
//! Every reduction accumulates in strict ascending rank order (`0, 1, ..., world_size - 1`)
//! so that all ranks produce **bit-for-bit identical** output across all transports.

use half::bf16;

use crate::{CollectiveGroup, RdmaError, Result};

/// In-place deterministic 2-rank BF16 sum with exact FP32 accumulation.
///
/// When `local_is_first` is `true` (Rank 0), computes `bf16(local + remote)`.
/// When `local_is_first` is `false` (Rank 1), computes `bf16(remote + local)`.
/// Both ranks evaluate `rank0 + rank1` in identical operand order, guaranteeing
/// bit-identical results even for edge cases such as signed zeros and NaNs.
#[inline]
pub fn reduce_sum_bf16_in_place_pair(local: &mut [u16], remote: &[u16], local_is_first: bool) {
    debug_assert_eq!(local.len(), remote.len());
    if local_is_first {
        for (dst, &b) in local.iter_mut().zip(remote.iter()) {
            let sum = bf16::from_bits(*dst).to_f32() + bf16::from_bits(b).to_f32();
            *dst = bf16::from_f32(sum).to_bits();
        }
    } else {
        for (dst, &a) in local.iter_mut().zip(remote.iter()) {
            let sum = bf16::from_bits(a).to_f32() + bf16::from_bits(*dst).to_f32();
            *dst = bf16::from_f32(sum).to_bits();
        }
    }
}

/// Deterministic rank-ordered N-rank BF16 sum with exact FP32 accumulation.
pub fn reduce_sum_bf16_ordered(ranks: &[&[u16]], out: &mut [u16]) {
    if ranks.is_empty() || out.is_empty() {
        return;
    }
    if ranks.len() == 1 {
        out.copy_from_slice(ranks[0]);
        return;
    }
    if ranks.len() == 2 {
        let a = ranks[0];
        let b = ranks[1];
        debug_assert_eq!(a.len(), out.len());
        debug_assert_eq!(b.len(), out.len());
        for ((&va, &vb), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            let sum = bf16::from_bits(va).to_f32() + bf16::from_bits(vb).to_f32();
            *dst = bf16::from_f32(sum).to_bits();
        }
        return;
    }

    let n = out.len();
    for r in ranks {
        debug_assert_eq!(r.len(), n);
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let mut acc = bf16::from_bits(ranks[0][i]).to_f32();
        for r in &ranks[1..] {
            acc += bf16::from_bits(r[i]).to_f32();
        }
        *dst = bf16::from_f32(acc).to_bits();
    }
}

/// Exact IEEE-754 scalar reference for in-place FP32 summation.
///
/// When `dst_first` is `true`, computes `dst[i] = dst[i] + src[i]`.
/// When `dst_first` is `false`, computes `dst[i] = src[i] + dst[i]`.
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn sum_inplace_f32_scalar(dst: &mut [f32], src: &[f32], dst_first: bool) {
    assert_eq!(dst.len(), src.len());
    if dst_first {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s + *d;
        }
    }
}

/// ARM64 NEON 4x-unrolled (16 floats / 64 bytes per iteration) exact IEEE-754 in-place FP32 sum.
///
/// `vaddq_f32` performs exact IEEE-754 round-to-nearest-even elementwise addition, producing
/// bit-identical results to scalar FP32 addition (preserving operand order for NaN payloads).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_inplace_f32_neon(dst: &mut [f32], src: &[f32], dst_first: bool) {
    use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};

    let len = dst.len();
    let mut i = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();

    // SAFETY: Caller asserted `dst.len() == src.len() == len`; all pointer offsets stay strictly
    // within `[0, len)`, and `vld1q_f32` / `vst1q_f32` accept arbitrary 4-byte-aligned f32 pointers.
    unsafe {
        if dst_first {
            while i + 16 <= len {
                let d0 = vld1q_f32(dst_ptr.add(i));
                let s0 = vld1q_f32(src_ptr.add(i));
                let d1 = vld1q_f32(dst_ptr.add(i + 4));
                let s1 = vld1q_f32(src_ptr.add(i + 4));
                let d2 = vld1q_f32(dst_ptr.add(i + 8));
                let s2 = vld1q_f32(src_ptr.add(i + 8));
                let d3 = vld1q_f32(dst_ptr.add(i + 12));
                let s3 = vld1q_f32(src_ptr.add(i + 12));

                vst1q_f32(dst_ptr.add(i), vaddq_f32(d0, s0));
                vst1q_f32(dst_ptr.add(i + 4), vaddq_f32(d1, s1));
                vst1q_f32(dst_ptr.add(i + 8), vaddq_f32(d2, s2));
                vst1q_f32(dst_ptr.add(i + 12), vaddq_f32(d3, s3));
                i += 16;
            }
            while i + 4 <= len {
                let d0 = vld1q_f32(dst_ptr.add(i));
                let s0 = vld1q_f32(src_ptr.add(i));
                vst1q_f32(dst_ptr.add(i), vaddq_f32(d0, s0));
                i += 4;
            }
            while i < len {
                *dst_ptr.add(i) += *src_ptr.add(i);
                i += 1;
            }
        } else {
            while i + 16 <= len {
                let s0 = vld1q_f32(src_ptr.add(i));
                let d0 = vld1q_f32(dst_ptr.add(i));
                let s1 = vld1q_f32(src_ptr.add(i + 4));
                let d1 = vld1q_f32(dst_ptr.add(i + 4));
                let s2 = vld1q_f32(src_ptr.add(i + 8));
                let d2 = vld1q_f32(dst_ptr.add(i + 8));
                let s3 = vld1q_f32(src_ptr.add(i + 12));
                let d3 = vld1q_f32(dst_ptr.add(i + 12));

                vst1q_f32(dst_ptr.add(i), vaddq_f32(s0, d0));
                vst1q_f32(dst_ptr.add(i + 4), vaddq_f32(s1, d1));
                vst1q_f32(dst_ptr.add(i + 8), vaddq_f32(s2, d2));
                vst1q_f32(dst_ptr.add(i + 12), vaddq_f32(s3, d3));
                i += 16;
            }
            while i + 4 <= len {
                let s0 = vld1q_f32(src_ptr.add(i));
                let d0 = vld1q_f32(dst_ptr.add(i));
                vst1q_f32(dst_ptr.add(i), vaddq_f32(s0, d0));
                i += 4;
            }
            while i < len {
                *dst_ptr.add(i) = *src_ptr.add(i) + *dst_ptr.add(i);
                i += 1;
            }
        }
    }
}

/// ARM64 NEON 4x-unrolled 3-operand FP32 sum: `out[i] = a[i] + b[i]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_f32_into_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};

    let len = out.len();
    let mut i = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let out_ptr = out.as_mut_ptr();

    // SAFETY: Caller asserted `a.len() == b.len() == out.len() == len`.
    unsafe {
        while i + 16 <= len {
            let a0 = vld1q_f32(a_ptr.add(i));
            let b0 = vld1q_f32(b_ptr.add(i));
            let a1 = vld1q_f32(a_ptr.add(i + 4));
            let b1 = vld1q_f32(b_ptr.add(i + 4));
            let a2 = vld1q_f32(a_ptr.add(i + 8));
            let b2 = vld1q_f32(b_ptr.add(i + 8));
            let a3 = vld1q_f32(a_ptr.add(i + 12));
            let b3 = vld1q_f32(b_ptr.add(i + 12));

            vst1q_f32(out_ptr.add(i), vaddq_f32(a0, b0));
            vst1q_f32(out_ptr.add(i + 4), vaddq_f32(a1, b1));
            vst1q_f32(out_ptr.add(i + 8), vaddq_f32(a2, b2));
            vst1q_f32(out_ptr.add(i + 12), vaddq_f32(a3, b3));
            i += 16;
        }
        while i + 4 <= len {
            let a0 = vld1q_f32(a_ptr.add(i));
            let b0 = vld1q_f32(b_ptr.add(i));
            vst1q_f32(out_ptr.add(i), vaddq_f32(a0, b0));
            i += 4;
        }
        while i < len {
            *out_ptr.add(i) = *a_ptr.add(i) + *b_ptr.add(i);
            i += 1;
        }
    }
}

/// In-place elementwise FP32 summation: `dst[i] += src[i]`.
///
/// Uses 4x-unrolled ARM64 NEON SIMD (`vld1q_f32` / `vaddq_f32` / `vst1q_f32`) on `aarch64`
/// and exact IEEE-754 scalar addition on other architectures, producing bit-identical results.
#[inline]
pub fn sum_inplace_f32(dst: &mut [f32], src: &[f32]) {
    reduce_sum_f32_in_place_pair(dst, src, true);
}

/// In-place deterministic 2-rank FP32 sum.
///
/// When `local_is_first` is `true` (Rank 0), computes `local[i] = local[i] + remote[i]`.
/// When `local_is_first` is `false` (Rank 1), computes `local[i] = remote[i] + local[i]`.
/// Both ranks evaluate `rank0 + rank1` in identical operand order.
#[inline]
pub fn reduce_sum_f32_in_place_pair(local: &mut [f32], remote: &[f32], local_is_first: bool) {
    assert_eq!(local.len(), remote.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and slice lengths were asserted equal above.
        unsafe {
            sum_inplace_f32_neon(local, remote, local_is_first);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        sum_inplace_f32_scalar(local, remote, local_is_first);
    }
}

/// Deterministic rank-ordered N-rank FP32 sum.
pub fn reduce_sum_f32_ordered(ranks: &[&[f32]], out: &mut [f32]) {
    if ranks.is_empty() || out.is_empty() {
        return;
    }
    if ranks.len() == 1 {
        out.copy_from_slice(ranks[0]);
        return;
    }
    if ranks.len() == 2 {
        let a = ranks[0];
        let b = ranks[1];
        assert_eq!(a.len(), out.len());
        assert_eq!(b.len(), out.len());
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64 and all slice lengths match.
            unsafe {
                sum_f32_into_neon(a, b, out);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for ((&va, &vb), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
                *dst = va + vb;
            }
        }
        return;
    }

    let n = out.len();
    for r in ranks {
        assert_eq!(r.len(), n);
    }
    out.copy_from_slice(ranks[0]);
    for r in &ranks[1..] {
        sum_inplace_f32(out, r);
    }
}

/// In-place deterministic 2-rank FP32 elementwise maximum.
#[inline]
pub fn reduce_max_f32_in_place_pair(local: &mut [f32], remote: &[f32], local_is_first: bool) {
    debug_assert_eq!(local.len(), remote.len());
    if local_is_first {
        for (dst, &b) in local.iter_mut().zip(remote.iter()) {
            *dst = (*dst).max(b);
        }
    } else {
        for (dst, &a) in local.iter_mut().zip(remote.iter()) {
            *dst = a.max(*dst);
        }
    }
}

/// Deterministic rank-ordered N-rank FP32 elementwise maximum.
pub fn reduce_max_f32_ordered(ranks: &[&[f32]], out: &mut [f32]) {
    if ranks.is_empty() || out.is_empty() {
        return;
    }
    if ranks.len() == 1 {
        out.copy_from_slice(ranks[0]);
        return;
    }
    if ranks.len() == 2 {
        let a = ranks[0];
        let b = ranks[1];
        debug_assert_eq!(a.len(), out.len());
        debug_assert_eq!(b.len(), out.len());
        for ((&va, &vb), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *dst = va.max(vb);
        }
        return;
    }

    let n = out.len();
    for r in ranks {
        debug_assert_eq!(r.len(), n);
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let mut acc = ranks[0][i];
        for r in &ranks[1..] {
            acc = acc.max(r[i]);
        }
        *dst = acc;
    }
}

/// Deterministic rank-ordered N-rank FP32 elementwise minimum.
pub fn reduce_min_f32_ordered(ranks: &[&[f32]], out: &mut [f32]) {
    if ranks.is_empty() || out.is_empty() {
        return;
    }
    if ranks.len() == 1 {
        out.copy_from_slice(ranks[0]);
        return;
    }
    if ranks.len() == 2 {
        let a = ranks[0];
        let b = ranks[1];
        debug_assert_eq!(a.len(), out.len());
        debug_assert_eq!(b.len(), out.len());
        for ((&va, &vb), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *dst = va.min(vb);
        }
        return;
    }

    let n = out.len();
    for r in ranks {
        debug_assert_eq!(r.len(), n);
    }
    for (i, dst) in out.iter_mut().enumerate() {
        let mut acc = ranks[0][i];
        for r in &ranks[1..] {
            acc = acc.min(r[i]);
        }
        *dst = acc;
    }
}

/// Numerically stable distributed softmax reduction helper.
///
/// Given each rank's per-row `(local_max, local_sum_exp)` where
/// `local_sum_exp[i] = sum_j exp(x_{i,j} - local_max[i])`, computes the global
/// `(global_max, global_sum_exp)` across all ranks in `group`:
///
/// 1. `global_max = all_reduce_max(local_max)`
/// 2. `scaled[i] = local_sum_exp[i] * exp(local_max[i] - global_max[i])`
/// 3. `global_sum_exp = all_reduce_sum(scaled)`
pub fn all_reduce_max_sum_exp(
    group: &dyn CollectiveGroup,
    local_max: &[f32],
    local_sum_exp: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if local_max.len() != local_sum_exp.len() {
        return Err(RdmaError::ShapeMismatch(format!(
            "all_reduce_max_sum_exp length mismatch: local_max={} vs local_sum_exp={}",
            local_max.len(),
            local_sum_exp.len()
        )));
    }

    let mut global_max = local_max.to_vec();
    group.all_reduce_max_f32(&mut global_max)?;

    let mut global_sum_exp: Vec<f32> = local_max
        .iter()
        .zip(local_sum_exp.iter())
        .zip(global_max.iter())
        .map(|((&lm, &ls), &gm)| {
            if ls == 0.0 || lm == f32::NEG_INFINITY || gm == f32::NEG_INFINITY {
                0.0
            } else {
                ls * (lm - gm).exp()
            }
        })
        .collect();
    group.all_reduce_sum_f32(&mut global_sum_exp)?;

    Ok((global_max, global_sum_exp))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pattern_f32(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let v = match i % 29 {
                0 => 0.0f32,
                1 => -0.0f32,
                2 => f32::from_bits(1),                  // smallest positive subnormal
                3 => f32::from_bits(0x8000_0001),        // smallest negative subnormal
                4 => 1.0e-38f32,
                5 => -1.0e-38f32,
                6 => 3.4e38f32,
                7 => -3.4e38f32,
                8 => f32::INFINITY,
                9 => f32::NEG_INFINITY,
                10 => {
                    if (seed & 1) == 0 {
                        f32::from_bits(0x7fc0_002a) // quiet NaN on one side, finite on the other
                    } else {
                        1.25f32
                    }
                }
                _ => ((x >> 40) as i32 - (1 << 23)) as f32 / (1 << 19) as f32,
            };
            out.push(v);
        }
        out
    }

    #[test]
    fn sum_inplace_f32_bit_exact_parity_across_lengths() {
        const LENGTHS: &[usize] = &[0, 1, 3, 4, 15, 16, 17, 63, 64, 1025, 20480];

        for &len in LENGTHS {
            let a = make_pattern_f32(len, 101 + len as u64);
            let b = make_pattern_f32(len, 202 + len as u64);

            // 1. sum_inplace_f32 (dst += src) vs scalar reference
            let mut got_sum = a.clone();
            sum_inplace_f32(&mut got_sum, &b);
            let mut want_sum = a.clone();
            sum_inplace_f32_scalar(&mut want_sum, &b, true);
            assert_eq!(
                got_sum.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                want_sum.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                "sum_inplace_f32 mismatch at len={len}"
            );

            // 2. reduce_sum_f32_in_place_pair with local_is_first = true (Rank 0) and false (Rank 1)
            let mut rank0 = a.clone();
            reduce_sum_f32_in_place_pair(&mut rank0, &b, true);
            let mut rank1 = b.clone();
            reduce_sum_f32_in_place_pair(&mut rank1, &a, false);

            let rank0_bits: Vec<u32> = rank0.iter().map(|v| v.to_bits()).collect();
            let rank1_bits: Vec<u32> = rank1.iter().map(|v| v.to_bits()).collect();
            let ref_bits: Vec<u32> = want_sum.iter().map(|v| v.to_bits()).collect();
            assert_eq!(rank0_bits, ref_bits, "rank0 mismatch at len={len}");
            assert_eq!(
                rank1_bits, ref_bits,
                "rank1 must be bit-identical to rank0 at len={len}"
            );

            // 3. reduce_sum_f32_ordered for 2 ranks and 3 ranks
            let mut out2 = vec![0.0f32; len];
            reduce_sum_f32_ordered(&[&a, &b], &mut out2);
            assert_eq!(
                out2.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                ref_bits,
                "reduce_sum_f32_ordered(2) mismatch at len={len}"
            );

            let c = make_pattern_f32(len, 303 + len as u64);
            let mut out3 = vec![0.0f32; len];
            reduce_sum_f32_ordered(&[&a, &b, &c], &mut out3);
            let mut want3 = want_sum;
            sum_inplace_f32_scalar(&mut want3, &c, true);
            assert_eq!(
                out3.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                want3.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                "reduce_sum_f32_ordered(3) mismatch at len={len}"
            );
        }
    }
}
