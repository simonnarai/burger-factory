// DeepSeek-V4.1-Flash vision tower (ViT + 2D RoPE + 3x3 pixel-shuffle Aligner)
// standalone MSL kernels.
//
// Compile directly with `device.compile_library(src, true)`; only
// <metal_stdlib> and <metal_simdgroup_matrix> are included.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;
using bfloat16_t = bfloat;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
static inline float vision_erf(float x) {
    const float ax = abs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
           - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * metal::precise::exp(-ax * ax);
    return x < 0.0f ? -e : e;
}

// ---------------------------------------------------------------------------
// vision_bf16_linear_bias
//   Y[N, M] = BF16(X[N, K] @ W[M, K]^T + (has_bias ? bias[M] : 0))
//
// Grid: (ceil(M/32), ceil(N/32), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Tiled simdgroup_matrix<bfloat, 8, 8> MMA with FP32 accumulation and safe
// zero-padded tails for arbitrary N, M, K.
// ---------------------------------------------------------------------------

constant constexpr uint VISION_GEMM_BM = 32u;
constant constexpr uint VISION_GEMM_BN = 32u;
constant constexpr uint VISION_GEMM_BK = 64u;
constant constexpr uint VISION_GEMM_PAD = 8u;
constant constexpr uint VISION_GEMM_SA_STRIDE = VISION_GEMM_BK + VISION_GEMM_PAD;
constant constexpr uint VISION_GEMM_SB_STRIDE = VISION_GEMM_BK + VISION_GEMM_PAD;
constant constexpr uint VISION_GEMM_SC_STRIDE = VISION_GEMM_BN + 4u;
constant constexpr uint VISION_GEMM_THREADS = 128u;
constant constexpr uint VISION_GEMM_CHUNKS_PER_ROW = VISION_GEMM_BK / 8u;

kernel void vision_bf16_linear_bias(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* bias [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)lane;
    if (N == 0u || M == 0u || K == 0u) return;

    const uint n0 = gid.y * VISION_GEMM_BM; // token / row tile
    const uint m0 = gid.x * VISION_GEMM_BN; // output column tile
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

    // 32 * 72 * 2 = 4608 bytes each; 32 * 36 * 4 = 4608 bytes.
    threadgroup uint4 sA_raw[288];
    threadgroup uint4 sB_raw[288];
    threadgroup uint4 sC_raw[288];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_raw);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_raw);
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sC_raw);

    simdgroup_matrix<float, 8, 8> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const bool k_vec_aligned = ((K & 7u) == 0u);

    for (uint k0 = 0u; k0 < K; k0 += VISION_GEMM_BK) {
        const bool full_k = (k0 + VISION_GEMM_BK <= K);

        // Stage X tile: sA[r][c] = X[n0 + r][k0 + c].
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * VISION_GEMM_THREADS;
            const uint r = chunk / VISION_GEMM_CHUNKS_PER_ROW;
            const uint c8 = (chunk % VISION_GEMM_CHUNKS_PER_ROW) * 8u;
            const uint gr = n0 + r;
            if (gr < N) {
                if (full_k && k_vec_aligned) {
                    const device uint4* srcp =
                        reinterpret_cast<const device uint4*>(
                            x + ulong(gr) * ulong(K) + ulong(k0) + ulong(c8));
                    *reinterpret_cast<threadgroup uint4*>(
                        sA + r * VISION_GEMM_SA_STRIDE + c8) = *srcp;
                } else {
                    #pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sA[r * VISION_GEMM_SA_STRIDE + c8 + t] =
                            (gk < K) ? x[ulong(gr) * ulong(K) + ulong(gk)]
                                     : bfloat(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sA[r * VISION_GEMM_SA_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }

        // Stage W tile: sB[r][c] = W[m0 + r][k0 + c].
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * VISION_GEMM_THREADS;
            const uint r = chunk / VISION_GEMM_CHUNKS_PER_ROW;
            const uint c8 = (chunk % VISION_GEMM_CHUNKS_PER_ROW) * 8u;
            const uint gr = m0 + r;
            if (gr < M) {
                if (full_k && k_vec_aligned) {
                    const device uint4* srcp =
                        reinterpret_cast<const device uint4*>(
                            w + ulong(gr) * ulong(K) + ulong(k0) + ulong(c8));
                    *reinterpret_cast<threadgroup uint4*>(
                        sB + r * VISION_GEMM_SB_STRIDE + c8) = *srcp;
                } else {
                    #pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sB[r * VISION_GEMM_SB_STRIDE + c8 + t] =
                            (gk < K) ? w[ulong(gr) * ulong(K) + ulong(gk)]
                                     : bfloat(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sB[r * VISION_GEMM_SB_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < VISION_GEMM_BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1;
            simdgroup_load(
                a0, sA + (sg_row + 0u) * VISION_GEMM_SA_STRIDE + kk,
                VISION_GEMM_SA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(
                a1, sA + (sg_row + 8u) * VISION_GEMM_SA_STRIDE + kk,
                VISION_GEMM_SA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(
                b0, sB + (sg_col + 0u) * VISION_GEMM_SB_STRIDE + kk,
                VISION_GEMM_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_load(
                b1, sB + (sg_col + 8u) * VISION_GEMM_SB_STRIDE + kk,
                VISION_GEMM_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(
                acc[i][j],
                sC + (sg_row + uint(i) * 8u) * VISION_GEMM_SC_STRIDE +
                    (sg_col + uint(j) * 8u),
                VISION_GEMM_SC_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx = tid + it * VISION_GEMM_THREADS;
        const uint r = idx / VISION_GEMM_BN;
        const uint c = idx % VISION_GEMM_BN;
        const uint gr = n0 + r;
        const uint gc = m0 + c;
        if (gr < N && gc < M) {
            float v = sC[r * VISION_GEMM_SC_STRIDE + c];
            if (has_bias != 0u) {
                v += float(bias[gc]);
            }
            y[ulong(gr) * ulong(M) + ulong(gc)] = bfloat16_t(v);
        }
    }
}

// ---------------------------------------------------------------------------
// vision_rmsnorm_bf16
//   Y[N, D] = BF16(W[D] * X[N, D] * rsqrt(mean(X^2) + eps))
// Grid: (N, 1, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_rmsnorm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= rows || D == 0u) return;
    const ulong base = ulong(row) * ulong(D);
    float sumsq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float v = float(x[base + ulong(d)]);
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    threadgroup float partials[8];
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms_shared = 0.0f;
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        inv_rms_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;
    for (uint d = tid; d < D; d += 256u) {
        const float v = float(x[base + ulong(d)]) * inv_rms * float(w[d]);
        y[base + ulong(d)] = bfloat16_t(v);
    }
}

// ---------------------------------------------------------------------------
// vision_qkv_rope2d_bf16
//   Splits qkv[N, 3*D] into Q/K/V[N, H*HD] and applies half-split 2D RoPE on
//   Q and K using precomputed cos/sin[N, HD/2] (FP32).
// Grid: (N, H, 1), threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_qkv_rope2d_bf16(
    const device bfloat16_t* qkv [[buffer(0)]],
    const device float* cos_tab [[buffer(1)]],
    const device float* sin_tab [[buffer(2)]],
    device bfloat16_t* q_out [[buffer(3)]],
    device bfloat16_t* k_out [[buffer(4)]],
    device bfloat16_t* v_out [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& HD [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n = gid.x;
    const uint h = gid.y;
    if (n >= N || h >= H || HD == 0u) return;
    const uint D = H * HD;
    const uint hd_half = HD >> 1;
    const ulong qkv_base = ulong(n) * ulong(3u * D);
    const ulong qbase = qkv_base + ulong(h) * ulong(HD);
    const ulong kbase = qkv_base + ulong(D) + ulong(h) * ulong(HD);
    const ulong vbase = qkv_base + ulong(2u * D) + ulong(h) * ulong(HD);
    const ulong obase = (ulong(n) * ulong(H) + ulong(h)) * ulong(HD);
    const ulong cbase = ulong(n) * ulong(hd_half);

    for (uint i = tid; i < hd_half; i += 32u) {
        const float c = cos_tab[cbase + ulong(i)];
        const float s = sin_tab[cbase + ulong(i)];
        const float q1 = float(qkv[qbase + ulong(i)]);
        const float q2 = float(qkv[qbase + ulong(hd_half + i)]);
        q_out[obase + ulong(i)] = bfloat16_t(q1 * c - q2 * s);
        q_out[obase + ulong(hd_half + i)] = bfloat16_t(q2 * c + q1 * s);
        const float k1 = float(qkv[kbase + ulong(i)]);
        const float k2 = float(qkv[kbase + ulong(hd_half + i)]);
        k_out[obase + ulong(i)] = bfloat16_t(k1 * c - k2 * s);
        k_out[obase + ulong(hd_half + i)] = bfloat16_t(k2 * c + k1 * s);
    }
    for (uint i = tid; i < HD; i += 32u) {
        v_out[obase + ulong(i)] = qkv[vbase + ulong(i)];
    }
}

// ---------------------------------------------------------------------------
// vision_full_sdpa_bf16
//   Full non-causal multi-head attention over Q/K/V[N, H, HD] -> [N, H*HD].
//   FP32 online softmax; 8 simdgroups per threadgroup, one query each,
//   sharing a 32-key K/V tile in threadgroup memory. Requires HD <= 64.
// Grid: (ceil(N/8), H, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

constant constexpr uint VISION_SDPA_BQ = 8u;
constant constexpr uint VISION_SDPA_BK = 32u;
constant constexpr uint VISION_SDPA_HD_MAX = 64u;

kernel void vision_full_sdpa_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* k [[buffer(1)]],
    const device bfloat16_t* v [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& HD [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (HD == 0u || HD > VISION_SDPA_HD_MAX || N == 0u) return;
    const uint head = gid.y;
    const uint q_idx = gid.x * VISION_SDPA_BQ + sg;

    // 32 keys * 64 dims bf16 = 4096 bytes each = 256 uint4.
    threadgroup uint4 sh_k_raw[256];
    threadgroup uint4 sh_v_raw[256];
    threadgroup bfloat* sh_k = reinterpret_cast<threadgroup bfloat*>(sh_k_raw);
    threadgroup bfloat* sh_v = reinterpret_cast<threadgroup bfloat*>(sh_v_raw);

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (q_idx < N) {
        const ulong qbase = (ulong(q_idx) * ulong(H) + ulong(head)) * ulong(HD);
        q0 = float(q[qbase + ulong(lane)]);
        if (lane + 32u < HD) {
            q1 = float(q[qbase + ulong(lane + 32u)]);
        }
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint key0 = 0u; key0 < N; key0 += VISION_SDPA_BK) {
        // Cooperative K/V tile load: 32 keys * 8 chunks of 8 bf16 = 256.
        const uint key_local = tid >> 3;
        const uint d8 = (tid & 7u) * 8u;
        const uint key_idx = key0 + key_local;
        if (key_idx < N && d8 < HD) {
            const ulong gbase =
                (ulong(key_idx) * ulong(H) + ulong(head)) * ulong(HD);
            const device uint4* kp =
                reinterpret_cast<const device uint4*>(k + gbase + ulong(d8));
            const device uint4* vp =
                reinterpret_cast<const device uint4*>(v + gbase + ulong(d8));
            *reinterpret_cast<threadgroup uint4*>(
                sh_k + key_local * VISION_SDPA_HD_MAX + d8) = *kp;
            *reinterpret_cast<threadgroup uint4*>(
                sh_v + key_local * VISION_SDPA_HD_MAX + d8) = *vp;
        } else {
            *reinterpret_cast<threadgroup uint4*>(
                sh_k + key_local * VISION_SDPA_HD_MAX + d8) =
                uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<threadgroup uint4*>(
                sh_v + key_local * VISION_SDPA_HD_MAX + d8) =
                uint4(0u, 0u, 0u, 0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_idx < N) {
            const uint jmax = min(VISION_SDPA_BK, N - key0);
            for (uint j = 0u; j < jmax; ++j) {
                const ulong kbase =
                    ulong(j) * ulong(VISION_SDPA_HD_MAX) + ulong(lane);
                float dot = q0 * float(sh_k[kbase]);
                float v0 = float(sh_v[kbase]);
                float v1 = 0.0f;
                if (lane + 32u < HD) {
                    dot = fma(q1, float(sh_k[kbase + 32u]), dot);
                    v1 = float(sh_v[kbase + 32u]);
                }
                const float s = simd_sum(dot) * scale;
                const float new_max = max(maxv, s);
                const float corr = metal::precise::exp(maxv - new_max);
                const float prob = metal::precise::exp(s - new_max);
                denom = denom * corr + prob;
                acc0 = fma(prob, v0, acc0 * corr);
                acc1 = fma(prob, v1, acc1 * corr);
                maxv = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < N) {
        const float inv = 1.0f / denom;
        const ulong obase = (ulong(q_idx) * ulong(H) + ulong(head)) * ulong(HD);
        out[obase + ulong(lane)] = bfloat16_t(acc0 * inv);
        if (lane + 32u < HD) {
            out[obase + ulong(lane + 32u)] = bfloat16_t(acc1 * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// vision_swiglu_split_bf16
//   w1_out[N, 2*I] -> y[N, I] = BF16(silu(gate) * up).
// Grid: (ceil(N*I/256), 1, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_swiglu_split_bf16(
    const device bfloat16_t* w1_out [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& I [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    (void)tg_size;
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    const ulong total = ulong(N) * ulong(I);
    if (idx >= total || I == 0u) return;
    const uint n = uint(idx / ulong(I));
    const uint i = uint(idx - ulong(n) * ulong(I));
    const ulong base = ulong(n) * ulong(2u * I);
    const float gate = float(w1_out[base + ulong(i)]);
    const float up = float(w1_out[base + ulong(I) + ulong(i)]);
    float sig;
    if (gate >= 0.0f) {
        sig = 1.0f / (1.0f + metal::precise::exp(-gate));
    } else {
        const float e = metal::precise::exp(gate);
        sig = e / (1.0f + e);
    }
    y[idx] = bfloat16_t(gate * sig * up);
}

// ---------------------------------------------------------------------------
// vision_add_residual_bf16
//   x[i] = BF16(float(x[i]) + float(sub[i])) (in place).
// Grid: (ceil(count/256), 1, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_add_residual_bf16(
    device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* sub [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    x[idx] = bfloat16_t(float(x[idx]) + float(sub[idx]));
}

// ---------------------------------------------------------------------------
// vision_aligner_pixel_shuffle_bf16
//   x[n_h*n_w, D] -> zero-pad (n_h,n_w) to multiples of ratio, reshape
//   (out_h, ratio, out_w, ratio, D), transpose (0,2,4,1,3) ->
//   y[out_h*out_w, D*ratio*ratio].
// Grid: (ceil(out_tokens*D/256), 1, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_aligner_pixel_shuffle_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& n_h [[buffer(2)]],
    constant uint& n_w [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& ratio [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (n_h == 0u || n_w == 0u || D == 0u || ratio == 0u) return;
    const uint out_h = (n_h + ratio - 1u) / ratio;
    const uint out_w = (n_w + ratio - 1u) / ratio;
    const ulong total = ulong(out_h) * ulong(out_w) * ulong(D);
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= total) return;
    const uint out_tok = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(out_tok) * ulong(D));
    const uint oh = out_tok / out_w;
    const uint ow = out_tok - oh * out_w;
    const uint rr = ratio * ratio;
    const ulong ybase = ulong(out_tok) * ulong(D) * ulong(rr);
    for (uint rh = 0u; rh < ratio; ++rh) {
        const uint ih = oh * ratio + rh;
        for (uint rw = 0u; rw < ratio; ++rw) {
            const uint iw = ow * ratio + rw;
            bfloat16_t val = bfloat16_t(0.0f);
            if (ih < n_h && iw < n_w) {
                val = x[(ulong(ih) * ulong(n_w) + ulong(iw)) * ulong(D) +
                        ulong(d)];
            }
            y[ybase + ulong(d) * ulong(rr) + ulong(rh) * ulong(ratio) +
              ulong(rw)] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// vision_gelu_bf16
//   y = BF16(0.5 * x * (1 + erf(x * 0.70710678)))
// Grid: (ceil(count/256), 1, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_gelu_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    const float v = float(x[idx]);
    const float g = 0.5f * v * (1.0f + vision_erf(v * 0.7071067811865476f));
    y[idx] = bfloat16_t(g);
}

// ---------------------------------------------------------------------------
// vision_splice_embeddings_bf16
//   Writes the vision embedding for a span into all hc_mult streams of
//   h[span_start + k, 0..hc_mult, 0..D].
//   types[types_offset .. types_offset + span_len] encodes:
//     0=image_start, 1=feature, 2=image_newline, 3=image_end.
//   `feature_offset` skips aligned features before this slice.
// Grid: (span_len, hc_mult, 1), threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void vision_splice_embeddings_bf16(
    device bfloat16_t* h [[buffer(0)]],
    const device bfloat16_t* aligned_features [[buffer(1)]],
    const device bfloat16_t* image_start [[buffer(2)]],
    const device bfloat16_t* image_newline [[buffer(3)]],
    const device bfloat16_t* image_end [[buffer(4)]],
    const device uchar* types [[buffer(5)]],
    constant uint& span_len [[buffer(6)]],
    constant uint& span_start [[buffer(7)]],
    constant uint& hc_mult [[buffer(8)]],
    constant uint& D [[buffer(9)]],
    constant uint& types_offset [[buffer(10)]],
    constant uint& feature_offset [[buffer(11)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint k = gid.x;
    const uint s = gid.y;
    if (k >= span_len || s >= hc_mult || D == 0u) return;
    threadgroup uint shared_feat;
    if (tid == 0u) {
        uint cnt = 0u;
        for (uint j = 0u; j < k; ++j) {
            if (types[types_offset + j] == 1u) cnt += 1u;
        }
        shared_feat = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uchar kind = types[types_offset + k];
    const device bfloat16_t* src;
    if (kind == 1u) {
        const uint feat_idx = feature_offset + shared_feat;
        src = aligned_features + ulong(feat_idx) * ulong(D);
    } else if (kind == 0u) {
        src = image_start;
    } else if (kind == 2u) {
        src = image_newline;
    } else {
        src = image_end;
    }
    const ulong hbase =
        (ulong(span_start + k) * ulong(hc_mult) + ulong(s)) * ulong(D);
    for (uint d = tid; d < D; d += 256u) {
        h[hbase + ulong(d)] = src[d];
    }
}
