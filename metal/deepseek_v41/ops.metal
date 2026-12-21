// DeepSeek-V4.1-Flash (oQ4e) core ops: norms, hyper-connections, RoPE, grouped
// wo_a, sqrtsoftplus router, MoE combine, and local sliding-window MQA attention.
//
// Standalone MSL: only <metal_stdlib> is included so `device.compile_library(src, true)`
// compiles this file directly.

#include <metal_stdlib>

using namespace metal;
using bfloat16_t = bfloat;

#if __METAL_VERSION__ >= 320
#define BF_COHERENT_DEV coherent(device)
#else
#define BF_COHERENT_DEV
#endif

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

inline float v41_round_e4m3(float v) {
    const float a = abs(v);
    const int step_exp = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}

inline float v41_act_quant_value(float x, float s) {
    return float(bfloat16_t(v41_round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}

// Exact DeepSeek act_quant over one 32-lane simdgroup = one 32-element group.
inline float v41_act_quant_group32(float v) {
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exp = int((scale_bits >> 23) & 0xFFu) - 127
        + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exp + 127) << 23);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exp = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float qa = min(rint(a / step) * step, 448.0f);
    const float q = scaled < 0.0f ? -qa : qa;
    return float(bfloat16_t(q * scale));
}

inline void v41_load_bf16x8(const device bfloat16_t* p, thread float* out) {
    const uint4 v = *reinterpret_cast<const device uint4*>(p);
    const uint w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = as_type<float>((w[i] & 0xFFFFu) << 16);
        out[2 * i + 1] = as_type<float>(w[i] & 0xFFFF0000u);
    }
}

inline float4 v41_load_bf16x4(const device bfloat16_t* p) {
    const uint2 v = *reinterpret_cast<const device uint2*>(p);
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u));
}

inline uint v41_bf16_pack2(float a, float b) {
    const uint ha = (as_type<uint>(float(bfloat16_t(a))) >> 16) & 0xFFFFu;
    const uint hb = (as_type<uint>(float(bfloat16_t(b))) >> 16) & 0xFFFFu;
    return ha | (hb << 16);
}

inline void v41_store_bf16x8(device bfloat16_t* p, thread const float* v) {
    const uint4 out = uint4(
        v41_bf16_pack2(v[0], v[1]),
        v41_bf16_pack2(v[2], v[3]),
        v41_bf16_pack2(v[4], v[5]),
        v41_bf16_pack2(v[6], v[7]));
    *reinterpret_cast<device uint4*>(p) = out;
}

inline float v41_act_quant_with_scale(float v, float scale) {
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exp = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float qa = min(rint(a / step) * step, 448.0f);
    const float q = scaled < 0.0f ? -qa : qa;
    return float(bfloat16_t(q * scale));
}

// Online-softmax state update shared by the D == 512 fast path and the
// general fallback. `nlim` is the number of live dims in `acc`/`k`.
inline void v41_attn_online_update(
    float dot,
    float scale,
    thread float* maxv,
    thread float* denom,
    thread float* acc,
    thread const float* k,
    uint nlim)
{
    const float s = simd_sum(dot) * scale;
    const float new_max = max(*maxv, s);
    const float corr = metal::fast::exp(*maxv - new_max);
    const float prob = metal::fast::exp(s - new_max);
    *denom = *denom * corr + prob;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        if (i < nlim) {
            acc[i] = fma(prob, k[i], acc[i] * corr);
        }
    }
    *maxv = new_max;
}

// Process one raw KV row for the tree local-attention kernel using the exact
// same loads, dot-product order, and online-softmax update as
// `local_attn_sink_bf16`.
inline void v41_local_attn_key_row_update(
    const device bfloat16_t* kvr,
    bool fast,
    uint lane,
    uint d0,
    uint d_per_lane,
    thread const float* qv,
    float scale,
    thread float* maxv,
    thread float* denom,
    thread float* acc)
{
    if (fast) {
        float kvv[16];
        v41_load_bf16x8(kvr + d0, kvv);
        v41_load_bf16x8(kvr + d0 + 8u, kvv + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dot = fma(qv[i], kvv[i], dot);
        }
        v41_attn_online_update(
            dot, scale, maxv, denom, acc, kvv, 16u);
    } else {
        float kvv[16];
        float dot = 0.0f;
        for (uint i = 0; i < d_per_lane; ++i) {
            const float k = float(kvr[lane + 32u * i]);
            kvv[i] = k;
            dot = fma(qv[i], k, dot);
        }
        v41_attn_online_update(
            dot, scale, maxv, denom, acc, kvv, d_per_lane);
    }
}

// sqrt(logaddexp(raw, 0)) with accurate log1p for tiny exp(-|raw|).
inline float v41_sqrtsoftplus(float raw) {
    const float y = metal::fast::exp(-abs(raw));
    const float l = y < 1e-4f
        ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f)))
        : metal::fast::log(1.0f + y);
    return metal::fast::sqrt(max(raw, 0.0f) + l);
}

// ---------------------------------------------------------------------------
// rmsnorm_bf16: Y[T, D] = BF16(f32(X) * rsqrt(mean(f32(X)^2) + eps) * f32(W))
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1). Supports D <= 8192.

kernel void rmsnorm_bf16(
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
    (void)rows;
    const uint row = gid.x;
    const ulong row_base = ulong(row) * ulong(D);
    float vals[8];
    float sumsq = 0.0f;
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        const float v = (d < D) ? float(x[row_base + ulong(d)]) : 0.0f;
        vals[t] = v;
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    threadgroup float partials[32];
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(partials[lane]);
    const float rstd = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        if (d < D) {
            const float out = vals[t] * rstd * float(w[d]);
            y[row_base + ulong(d)] = bfloat16_t(out);
        }
    }
}

// ---------------------------------------------------------------------------
// rmsnorm_act_quant_bf16: fused rmsnorm_bf16 + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1). Supports D <= 8192 and
// D % 32 == 0. `y` receives the plain BF16 RMSNorm result and `yq` receives
// the FP8-grid quantized result, matching rmsnorm_bf16 followed by
// act_quant_fp8_gs32 bit-for-bit.

kernel void rmsnorm_act_quant_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    device bfloat16_t* yq [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)rows;
    const uint row = gid.x;
    const ulong row_base = ulong(row) * ulong(D);
    float vals[8];
    float sumsq = 0.0f;
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        const float v = (d < D) ? float(x[row_base + ulong(d)]) : 0.0f;
        vals[t] = v;
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    threadgroup float partials[32];
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(partials[lane]);
    const float rstd = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        float yb = 0.0f;
        if (d < D) {
            yb = float(bfloat16_t(vals[t] * rstd * float(w[d])));
            y[row_base + ulong(d)] = bfloat16_t(yb);
        }
        const float qv = v41_act_quant_group32(yb);
        if (d < D) {
            yq[row_base + ulong(d)] = bfloat16_t(qv);
        }
    }
}

// ---------------------------------------------------------------------------
// hc_mix_sinkhorn: hyper-connection mix weights + 20-iteration Sinkhorn
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1).
// h: BF16 [T, 4, D]; hc_fn: F32 [24, 4*D]; hc_scale: F32 [3]; hc_base: F32 [24]
// pre: F32 [T, 4]; post: F32 [T, 4]; comb: F32 [T, 16]
// Sinkhorn order: col normalize first, then 19 x (row normalize, col normalize).

kernel void hc_mix_sinkhorn(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_fn [[buffer(1)]],
    const device float* hc_scale [[buffer(2)]],
    const device float* hc_base [[buffer(3)]],
    device float* pre [[buffer(4)]],
    device float* post [[buffer(5)]],
    device float* comb [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant float& hc_eps [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)T;
    const uint row = gid.x;
    const uint K = 4u * D;
    const ulong row_base = ulong(row) * ulong(K);

    float dots[24];
    #pragma unroll
    for (int r = 0; r < 24; ++r) dots[r] = 0.0f;
    float sumsq = 0.0f;

    if ((K & 3u) == 0u) {
        for (uint k = tid * 4u; k < K; k += 4096u) {
            const float4 hv = v41_load_bf16x4(h + row_base + ulong(k));
            sumsq = fma(hv.x, hv.x, sumsq);
            sumsq = fma(hv.y, hv.y, sumsq);
            sumsq = fma(hv.z, hv.z, sumsq);
            sumsq = fma(hv.w, hv.w, sumsq);
            #pragma unroll
            for (int r = 0; r < 24; ++r) {
                const float4 w = *reinterpret_cast<const device float4*>(
                    hc_fn + ulong(r) * ulong(K) + ulong(k));
                dots[r] = fma(hv.x, w.x, dots[r]);
                dots[r] = fma(hv.y, w.y, dots[r]);
                dots[r] = fma(hv.z, w.z, dots[r]);
                dots[r] = fma(hv.w, w.w, dots[r]);
            }
        }
    } else {
        for (uint k = tid; k < K; k += 1024u) {
            const float v = float(h[row_base + ulong(k)]);
            sumsq = fma(v, v, sumsq);
            #pragma unroll
            for (int r = 0; r < 24; ++r) {
                dots[r] = fma(v, hc_fn[ulong(r) * ulong(K) + ulong(k)], dots[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 24; ++r) dots[r] = simd_sum(dots[r]);
    sumsq = simd_sum(sumsq);

    threadgroup float partials[32][25];
    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 24; ++r) partials[sg][r] = dots[r];
        partials[sg][24] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 25u) {
        float total = 0.0f;
        for (uint s = 0u; s < 32u; ++s) total += partials[s][tid];
        partials[0][tid] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float norm_eps = 1e-20f;
        const float rstd = 1.0f / metal::precise::sqrt(
            partials[0][24] / float(K) + norm_eps);
        float mixes[24];
        #pragma unroll
        for (int r = 0; r < 24; ++r) mixes[r] = partials[0][r] * rstd;

        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float z_pre = mixes[i] * s0 + hc_base[i];
            pre[ulong(row) * 4ul + ulong(i)] =
                1.0f / (1.0f + metal::precise::exp(-z_pre)) + hc_eps;
            const float z_post = mixes[4 + i] * s1 + hc_base[4 + i];
            post[ulong(row) * 4ul + ulong(i)] =
                2.0f * (1.0f / (1.0f + metal::precise::exp(-z_post)));
        }

        float c[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float raw[4];
            float m = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                raw[j] = mixes[8 + i * 4 + j] * s2 + hc_base[8 + i * 4 + j];
                m = max(m, raw[j]);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = metal::precise::exp(raw[j] - m);
                raw[j] = e;
                sum += e;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                c[i * 4 + j] = raw[j] / sum + hc_eps;
            }
        }

        // First iteration: divide by col-sum + hc_eps.
        {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float col = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) col += c[i * 4 + j];
                const float den = col + hc_eps;
                #pragma unroll
                for (int i = 0; i < 4; ++i) c[i * 4 + j] /= den;
            }
        }
        // Remaining 19 iterations: row normalize then col normalize.
        for (int it = 0; it < 19; ++it) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float row_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) row_sum += c[i * 4 + j];
                const float den = row_sum + hc_eps;
                #pragma unroll
                for (int j = 0; j < 4; ++j) c[i * 4 + j] /= den;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float col = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) col += c[i * 4 + j];
                const float den = col + hc_eps;
                #pragma unroll
                for (int i = 0; i < 4; ++i) c[i * 4 + j] /= den;
            }
        }

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            comb[ulong(row) * 16ul + ulong(i)] = c[i];
        }
    }
}

// ---------------------------------------------------------------------------
// hc_mix_dot_f32: parallel hyper-connection projection dots + sumsq
// ---------------------------------------------------------------------------
// Grid: (25, T, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// h: BF16 [T, 4, D]; hc_fn: F32 [24, 4*D]; out_partials: F32 [T, 25]
// r in [0, 24) computes dot(h[row], hc_fn[r]); r == 24 computes sumsq(h[row]).

kernel void hc_mix_dot_f32(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_fn [[buffer(1)]],
    device float* out_partials [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    (void)T;
    const uint r = gid.x;
    const uint row = gid.y;
    if (r >= 25u) return;
    const uint K = 4u * D;
    const ulong row_base = ulong(row) * ulong(K);
    const uint stride4 = tg_size.x * 4u;

    float acc = 0.0f;
    if (r < 24u) {
        const device float* fnr = hc_fn + ulong(r) * ulong(K);
        if ((K & 3u) == 0u) {
            for (uint k = tid * 4u; k < K; k += stride4) {
                const float4 hv = v41_load_bf16x4(h + row_base + ulong(k));
                const float4 w = *reinterpret_cast<const device float4*>(
                    fnr + ulong(k));
                acc = fma(hv.x, w.x, acc);
                acc = fma(hv.y, w.y, acc);
                acc = fma(hv.z, w.z, acc);
                acc = fma(hv.w, w.w, acc);
            }
        } else {
            for (uint k = tid; k < K; k += tg_size.x) {
                const float hv = float(h[row_base + ulong(k)]);
                acc = fma(hv, fnr[k], acc);
            }
        }
    } else {
        if ((K & 3u) == 0u) {
            for (uint k = tid * 4u; k < K; k += stride4) {
                const float4 hv = v41_load_bf16x4(h + row_base + ulong(k));
                acc = fma(hv.x, hv.x, acc);
                acc = fma(hv.y, hv.y, acc);
                acc = fma(hv.z, hv.z, acc);
                acc = fma(hv.w, hv.w, acc);
            }
        } else {
            for (uint k = tid; k < K; k += tg_size.x) {
                const float hv = float(h[row_base + ulong(k)]);
                acc = fma(hv, hv, acc);
            }
        }
    }

    const float sg_sum = simd_sum(acc);
    threadgroup float smem[32];
    if (lane == 0u) smem[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        const uint nsg = tg_size.x >> 5;
        #pragma unroll
        for (uint s = 0u; s < 32u; ++s) {
            if (s < nsg) total += smem[s];
        }
        out_partials[ulong(row) * 25ul + ulong(r)] = total;
    }
}

// ---------------------------------------------------------------------------
// hc_mix_sinkhorn_finish: pre/post/comb + 20-iteration Sinkhorn from partials
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (32, 1, 1). Lane 0 finishes each row using the
// exact same arithmetic as `hc_mix_sinkhorn`.
// partials: F32 [T, 25]; hc_scale: F32 [3]; hc_base: F32 [24]
// pre: F32 [T, 4]; post: F32 [T, 4]; comb: F32 [T, 16]

inline float v41_hc_partial(
    const device float* partials,
    ulong base,
    uint idx,
    uint nsplit)
{
    float s = 0.0f;
    for (uint q = 0u; q < nsplit; ++q) {
        s += partials[base + ulong(q) * 25ul + ulong(idx)];
    }
    return s;
}

kernel void hc_mix_sinkhorn_finish(
    device float* partials [[buffer(0)]],
    const device float* hc_scale [[buffer(1)]],
    const device float* hc_base [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* post [[buffer(4)]],
    device float* comb [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant float& hc_eps [[buffer(8)]],
    constant uint& nsplit [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    (void)T;
    const uint row = gid.x;
    const ulong prow_base = ulong(row) * 25ul * ulong(nsplit);
    const float K = float(4u * D);
    const float norm_eps = 1e-20f;
    const float rstd = 1.0f / metal::precise::sqrt(
        v41_hc_partial(partials, prow_base, 24u, nsplit) / K + norm_eps);
    const float s0 = hc_scale[0];
    const float s1 = hc_scale[1];
    const float s2 = hc_scale[2];

    if (tid < 8u) {
        const float mix =
            v41_hc_partial(partials, prow_base, tid, nsplit) * rstd;
        if (tid < 4u) {
            const float z_pre = mix * s0 + hc_base[tid];
            pre[ulong(row) * 4ul + ulong(tid)] =
                1.0f / (1.0f + metal::fast::exp(-z_pre)) + hc_eps;
        } else {
            const uint j = tid - 4u;
            const float z_post = mix * s1 + hc_base[4u + j];
            post[ulong(row) * 4ul + ulong(j)] =
                2.0f * (1.0f / (1.0f + metal::fast::exp(-z_post)));
        }
    }

    if (tid < 16u) {
        const float raw =
            v41_hc_partial(partials, prow_base, 8u + tid, nsplit) * rstd * s2
            + hc_base[8ul + ulong(tid)];
        float m = raw;
        m = max(m, simd_shuffle_xor(m, 1));
        m = max(m, simd_shuffle_xor(m, 2));
        const float e = metal::fast::exp(raw - m);
        float sum = e;
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        float c = e / sum + hc_eps;

        // First iteration: divide by col-sum + hc_eps.
        {
            float col = c;
            col += simd_shuffle_xor(col, 4);
            col += simd_shuffle_xor(col, 8);
            c /= (col + hc_eps);
        }
        // Remaining 19 iterations: row normalize then col normalize.
        for (int it = 0; it < 19; ++it) {
            float row_sum = c;
            row_sum += simd_shuffle_xor(row_sum, 1);
            row_sum += simd_shuffle_xor(row_sum, 2);
            c /= (row_sum + hc_eps);
            float col = c;
            col += simd_shuffle_xor(col, 4);
            col += simd_shuffle_xor(col, 8);
            c /= (col + hc_eps);
        }
        comb[ulong(row) * 16ul + ulong(tid)] = c;
    }
}

// T-sliced split-K HC mix dot: grid (100, T, 1) for multi-token batches, or
// (104, 1, 1) for the T == 1 path = 25 dots x 4 K splits (gid 0..99) plus 4
// pre-norm sumsq splits (gid 100..103), threadgroup (512, 1, 1). Writes F32
// partials[row * 100 + split * 25 + r] per token row, plus (row 0 only)
// pre-norm sumsq partials at [100..103].
kernel void hc_mix_dot_t1_split(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_fn [[buffer(1)]],
    device float* out_partials [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    const device float* norm_pre [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint row = gid.y;
    if (gid.x >= 100u) {
        if (row != 0u) return;
        const uint pn_split = gid.x - 100u;
        const uint chunk_d = (((D + 3u) >> 2) + 3u) & ~3u;
        const uint d0 = min(pn_split * chunk_d, D);
        const uint d1 = min(d0 + chunk_d, D);
        const float p0 = norm_pre[0];
        const float p1 = norm_pre[1];
        const float p2 = norm_pre[2];
        const float p3 = norm_pre[3];
        float acc = 0.0f;
        for (uint d = d0 + tid; d < d1; d += tg_size.x) {
            const float mixed = p0 * float(h[d])
                + p1 * float(h[ulong(D) + d])
                + p2 * float(h[2ul * ulong(D) + d])
                + p3 * float(h[3ul * ulong(D) + d]);
            const float mb = float(bfloat16_t(mixed));
            acc = fma(mb, mb, acc);
        }
        const float sg_sum = simd_sum(acc);
        threadgroup float smem[16];
        if (lane == 0u) smem[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            const uint nsg = tg_size.x >> 5;
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s < nsg) total += smem[s];
            }
            out_partials[100ul + ulong(pn_split)] = total;
        }
        return;
    }
    const uint r = gid.x % 25u;
    const uint split = gid.x / 25u;
    const uint K = 4u * D;
    const ulong row_base = ulong(row) * ulong(K);
    const uint chunk = (((K + 3u) >> 2) + 3u) & ~3u;
    const uint k0 = min(split * chunk, K);
    const uint k1 = min(k0 + chunk, K);
    const uint stride4 = tg_size.x * 4u;
    float acc = 0.0f;
    if (r < 24u) {
        const device float* fnr = hc_fn + ulong(r) * ulong(K);
        if ((K & 3u) == 0u) {
            for (uint k = k0 + tid * 4u; k < k1; k += stride4) {
                const float4 hv = v41_load_bf16x4(h + row_base + ulong(k));
                const float4 w = *reinterpret_cast<const device float4*>(
                    fnr + ulong(k));
                acc = fma(hv.x, w.x, acc);
                acc = fma(hv.y, w.y, acc);
                acc = fma(hv.z, w.z, acc);
                acc = fma(hv.w, w.w, acc);
            }
        } else {
            for (uint k = k0 + tid; k < k1; k += tg_size.x) {
                acc = fma(float(h[row_base + ulong(k)]), fnr[k], acc);
            }
        }
    } else {
        if ((K & 3u) == 0u) {
            for (uint k = k0 + tid * 4u; k < k1; k += stride4) {
                const float4 hv = v41_load_bf16x4(h + row_base + ulong(k));
                acc = fma(hv.x, hv.x, acc);
                acc = fma(hv.y, hv.y, acc);
                acc = fma(hv.z, hv.z, acc);
                acc = fma(hv.w, hv.w, acc);
            }
        } else {
            for (uint k = k0 + tid; k < k1; k += tg_size.x) {
                const float hv = float(h[row_base + ulong(k)]);
                acc = fma(hv, hv, acc);
            }
        }
    }
    const float sg_sum = simd_sum(acc);
    threadgroup float smem[16];
    if (lane == 0u) smem[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        const uint nsg = tg_size.x >> 5;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg) total += smem[s];
        }
        out_partials[
            ulong(row) * 100ul + ulong(split) * 25ul + ulong(r)] = total;
    }
}

// Weight-sharing multi-token split-K HC mix dot: grid (100, 1, 1), threadgroup
// (512, 1, 1). Handles T = 2..=16 token rows in one pass while holding each
// loaded hc_fn weight chunk (F32 [24, 4*D]) in registers, so the weight matrix
// is read once per call instead of once per token row. Writes the same F32
// partial layout as hc_mix_dot_t1_split:
// out_partials[row * 100 + split * 25 + r] per token row.
kernel void hc_mix_dot_batch_split(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_fn [[buffer(1)]],
    device float* out_partials [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    if (gid.x >= 100u || T < 2u || T > 16u) return;
    const uint r = gid.x % 25u;
    const uint split = gid.x / 25u;
    const uint K = 4u * D;
    const uint chunk = (((K + 3u) >> 2) + 3u) & ~3u;
    const uint k0 = min(split * chunk, K);
    const uint k1 = min(k0 + chunk, K);
    const uint stride4 = tg_size.x * 4u;
    float acc[16];
    #pragma unroll
    for (uint row = 0u; row < 16u; ++row) {
        acc[row] = 0.0f;
    }
    if (r < 24u) {
        const device float* fnr = hc_fn + ulong(r) * ulong(K);
        if ((K & 3u) == 0u) {
            for (uint k = k0 + tid * 4u; k < k1; k += stride4) {
                const float4 w = *reinterpret_cast<const device float4*>(
                    fnr + ulong(k));
                #pragma unroll
                for (uint row = 0u; row < 16u; ++row) {
                    if (row < T) {
                        const float4 hv = v41_load_bf16x4(
                            h + ulong(row) * ulong(K) + ulong(k));
                        acc[row] = fma(hv.x, w.x, acc[row]);
                        acc[row] = fma(hv.y, w.y, acc[row]);
                        acc[row] = fma(hv.z, w.z, acc[row]);
                        acc[row] = fma(hv.w, w.w, acc[row]);
                    }
                }
            }
        } else {
            for (uint k = k0 + tid; k < k1; k += tg_size.x) {
                const float w = fnr[k];
                #pragma unroll
                for (uint row = 0u; row < 16u; ++row) {
                    if (row < T) {
                        const float hv = float(
                            h[ulong(row) * ulong(K) + ulong(k)]);
                        acc[row] = fma(hv, w, acc[row]);
                    }
                }
            }
        }
    } else {
        if ((K & 3u) == 0u) {
            for (uint k = k0 + tid * 4u; k < k1; k += stride4) {
                #pragma unroll
                for (uint row = 0u; row < 16u; ++row) {
                    if (row < T) {
                        const float4 hv = v41_load_bf16x4(
                            h + ulong(row) * ulong(K) + ulong(k));
                        acc[row] = fma(hv.x, hv.x, acc[row]);
                        acc[row] = fma(hv.y, hv.y, acc[row]);
                        acc[row] = fma(hv.z, hv.z, acc[row]);
                        acc[row] = fma(hv.w, hv.w, acc[row]);
                    }
                }
            }
        } else {
            for (uint k = k0 + tid; k < k1; k += tg_size.x) {
                #pragma unroll
                for (uint row = 0u; row < 16u; ++row) {
                    if (row < T) {
                        const float hv = float(
                            h[ulong(row) * ulong(K) + ulong(k)]);
                        acc[row] = fma(hv, hv, acc[row]);
                    }
                }
            }
        }
    }
    threadgroup float smem[16 * 16];
    #pragma unroll
    for (uint row = 0u; row < 16u; ++row) {
        if (row < T) {
            const float sg_sum = simd_sum(acc[row]);
            if (lane == 0u) smem[row * 16u + sg] = sg_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float total = 0.0f;
        const uint nsg = tg_size.x >> 5;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg) total += smem[tid * 16u + s];
        }
        out_partials[ulong(tid) * 100ul + ulong(split) * 25ul + ulong(r)] =
            total;
    }
}

// T == 1 pre-mix + RMSNorm apply stage: grid (ceil(D/32), 1, 1), threadgroup
// (32, 1, 1). Reads rstd from partials[104] (written by the split HC finish
// kernel) and reproduces hc_pre_norm_bf16 bit-for-bit for every 32-element
// act_quant group.
kernel void hc_pre_norm_t1_apply(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* norm_pre [[buffer(1)]],
    const device bfloat16_t* norm_w [[buffer(2)]],
    const device float* partials [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    device bfloat16_t* yq [[buffer(5)]],
    const device float* hc_scale [[buffer(6)]],
    const device float* hc_base [[buffer(7)]],
    device float* pre [[buffer(8)]],
    device float* post [[buffer(9)]],
    device float* comb [[buffer(10)]],
    constant uint& D [[buffer(11)]],
    constant uint& quantize [[buffer(12)]],
    constant float& hc_eps [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (gid.x == 0u) {
        float sumsq = 0.0f;
        for (uint q = 0u; q < 4u; ++q) {
            sumsq += partials[q * 25u + 24u];
        }
        const float rstd_hc = 1.0f / metal::precise::sqrt(
            sumsq / float(4u * D) + 1e-20f);
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];
        if (lane < 8u) {
            float mix_p = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                mix_p += partials[q * 25u + lane];
            }
            const float mix = mix_p * rstd_hc;
            if (lane < 4u) {
                const float z_pre = mix * s0 + hc_base[lane];
                pre[lane] =
                    1.0f / (1.0f + metal::fast::exp(-z_pre)) + hc_eps;
            } else {
                const uint j = lane - 4u;
                const float z_post = mix * s1 + hc_base[4u + j];
                post[j] = 2.0f
                    * (1.0f / (1.0f + metal::fast::exp(-z_post)));
            }
        }
        if (lane < 16u) {
            float raw_p = 0.0f;
            for (uint q = 0u; q < 4u; ++q) {
                raw_p += partials[q * 25u + 8u + lane];
            }
            const float raw =
                raw_p * rstd_hc * s2 + hc_base[8u + lane];
            float m = raw;
            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 2));
            const float e = metal::fast::exp(raw - m);
            float sum = e;
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            float c = e / sum + hc_eps;
            {
                float col = c;
                col += simd_shuffle_xor(col, 4);
                col += simd_shuffle_xor(col, 8);
                c /= (col + hc_eps);
            }
            for (int it = 0; it < 19; ++it) {
                float row_sum = c;
                row_sum += simd_shuffle_xor(row_sum, 1);
                row_sum += simd_shuffle_xor(row_sum, 2);
                c /= (row_sum + hc_eps);
                float col = c;
                col += simd_shuffle_xor(col, 4);
                col += simd_shuffle_xor(col, 8);
                c /= (col + hc_eps);
            }
            comb[lane] = c;
        }
    }
    const uint d = gid.x * 32u + lane;
    const float pn = partials[100] + partials[101]
        + partials[102] + partials[103];
    const float rstd = 1.0f / metal::precise::sqrt(
        pn / float(D) + 1e-20f);
    const float mixed = norm_pre[0] * float(h[d])
        + norm_pre[1] * float(h[ulong(D) + d])
        + norm_pre[2] * float(h[2ul * ulong(D) + d])
        + norm_pre[3] * float(h[3ul * ulong(D) + d]);
    const float mb = float(bfloat16_t(mixed));
    const float yb = float(bfloat16_t(mb * rstd * float(norm_w[d])));
    y[d] = bfloat16_t(yb);
    if (quantize != 0u) {
        const float qv = v41_act_quant_group32(yb);
        yq[d] = bfloat16_t(qv);
    }
}

// ---------------------------------------------------------------------------
// hc_mix_pre_norm_batch_bf16: fused multi-token Sinkhorn finish + pre-mix +
// RMSNorm + optional act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (1, T, 1), threadgroup: (1024, 1, 1). Reads F32 HC dot partials
// written by hc_mix_dot_t1_split in the layout [T, 4, 25]. Supports
// D <= 8192 and D % 32 == 0. If quantize != 0, yq receives the FP8-grid
// BF16 result as well.

kernel void hc_mix_pre_norm_batch_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_partials [[buffer(1)]],
    const device float* hc_scale [[buffer(2)]],
    const device float* hc_base [[buffer(3)]],
    const device float* norm_pre [[buffer(4)]],
    const device bfloat16_t* norm_w [[buffer(5)]],
    device float* pre [[buffer(6)]],
    device float* post [[buffer(7)]],
    device float* comb [[buffer(8)]],
    device bfloat16_t* y [[buffer(9)]],
    device bfloat16_t* yq [[buffer(10)]],
    constant uint& T [[buffer(11)]],
    constant uint& D [[buffer(12)]],
    constant float& hc_eps [[buffer(13)]],
    constant uint& quantize [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.y;
    if (row >= T) return;

    // ---- Sinkhorn finish (warp 0) -----------------------------------------
    if (sg == 0u) {
        const ulong prow = ulong(row) * 100ul;
        float sumsq_hc = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            sumsq_hc += hc_partials[prow + ulong(q) * 25ul + 24ul];
        }
        const float rstd_hc = 1.0f / metal::precise::sqrt(
            sumsq_hc / float(4u * D) + 1e-20f);
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];
        if (lane < 8u) {
            float mix_p = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                mix_p += hc_partials[
                    prow + ulong(q) * 25ul + ulong(lane)];
            }
            const float mix = mix_p * rstd_hc;
            if (lane < 4u) {
                const float z_pre = mix * s0 + hc_base[lane];
                pre[ulong(row) * 4ul + ulong(lane)] =
                    1.0f / (1.0f + metal::fast::exp(-z_pre)) + hc_eps;
            } else {
                const uint j = lane - 4u;
                const float z_post = mix * s1 + hc_base[4u + j];
                post[ulong(row) * 4ul + ulong(j)] = 2.0f
                    * (1.0f / (1.0f + metal::fast::exp(-z_post)));
            }
        }
        if (lane < 16u) {
            float raw_p = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                raw_p += hc_partials[
                    prow + ulong(q) * 25ul + 8ul + ulong(lane)];
            }
            const float raw =
                raw_p * rstd_hc * s2 + hc_base[8ul + ulong(lane)];
            float m = raw;
            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 2));
            const float e = metal::fast::exp(raw - m);
            float sum = e;
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            float c = e / sum + hc_eps;
            {
                float col = c;
                col += simd_shuffle_xor(col, 4);
                col += simd_shuffle_xor(col, 8);
                c /= (col + hc_eps);
            }
            for (int it = 0; it < 19; ++it) {
                float row_sum = c;
                row_sum += simd_shuffle_xor(row_sum, 1);
                row_sum += simd_shuffle_xor(row_sum, 2);
                c /= (row_sum + hc_eps);
                float col = c;
                col += simd_shuffle_xor(col, 4);
                col += simd_shuffle_xor(col, 8);
                c /= (col + hc_eps);
            }
            comb[ulong(row) * 16ul + ulong(lane)] = c;
        }
    }

    // ---- Pre-mix + RMSNorm + optional act_quant ---------------------------
    const float p0 = norm_pre[ulong(row) * 4ul + 0ul];
    const float p1 = norm_pre[ulong(row) * 4ul + 1ul];
    const float p2 = norm_pre[ulong(row) * 4ul + 2ul];
    const float p3 = norm_pre[ulong(row) * 4ul + 3ul];

    threadgroup float pn_partials[32];
    if (T >= 2u && (D & 7u) == 0u) {
        // Vectorized path: each active thread owns 8 contiguous dims
        // (16-byte uint4 loads from each HC stream and norm_w).
        const uint chunks = D >> 3;
        const bool active = tid < chunks;
        float vals[8];
        float nw[8];
        float sumsq = 0.0f;
        if (active) {
            const uint d0 = tid * 8u;
            const ulong base0 = ulong(row) * 4ul * ulong(D) + ulong(d0);
            float v0[8], v1[8], v2[8], v3[8];
            v41_load_bf16x8(h + base0, v0);
            v41_load_bf16x8(h + base0 + ulong(D), v1);
            v41_load_bf16x8(h + base0 + 2ul * ulong(D), v2);
            v41_load_bf16x8(h + base0 + 3ul * ulong(D), v3);
            v41_load_bf16x8(norm_w + d0, nw);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float mixed = p0 * v0[i] + p1 * v1[i]
                    + p2 * v2[i] + p3 * v3[i];
                mixed = float(bfloat16_t(mixed));
                vals[i] = mixed;
                sumsq = fma(mixed, mixed, sumsq);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                vals[i] = 0.0f;
                nw[i] = 0.0f;
            }
        }
        sumsq = simd_sum(sumsq);
        if (lane == 0u) pn_partials[sg] = sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = simd_sum(pn_partials[lane]);
        const float rstd =
            1.0f / metal::precise::sqrt(total / float(D) + 1e-20f);

        float yb[8];
        if (active) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                yb[i] = float(bfloat16_t(vals[i] * rstd * nw[i]));
            }
            v41_store_bf16x8(
                y + ulong(row) * ulong(D) + ulong(tid * 8u), yb);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) yb[i] = 0.0f;
        }
        if (quantize != 0u) {
            // One act_quant group is 32 consecutive dims = 4 adjacent lanes x
            // 8 dims each. Reduce the group max across those 4 lanes, then
            // quantize all 8 owned dims with the shared group scale.
            float amax_local = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                amax_local = max(amax_local, abs(yb[i]));
            }
            amax_local = max(amax_local, simd_shuffle_xor(amax_local, 1u));
            amax_local = max(amax_local, simd_shuffle_xor(amax_local, 2u));
            const float amax = max(amax_local, 1e-4f);
            const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
            const int scale_exp = int((scale_bits >> 23) & 0xFFu) - 127
                + int((scale_bits & 0x7FFFFFu) != 0u);
            const float scale =
                as_type<float>(uint(scale_exp + 127) << 23);
            float qv[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                qv[i] = v41_act_quant_with_scale(yb[i], scale);
            }
            if (active) {
                v41_store_bf16x8(
                    yq + ulong(row) * ulong(D) + ulong(tid * 8u), qv);
            }
        }
        return;
    }

    float vals[8];
    float sumsq = 0.0f;
    #pragma unroll
    for (uint seg = 0; seg < 8u; ++seg) {
        if (1024u * seg >= D) continue;
        const uint d = tid + 1024u * seg;
        float mixed = 0.0f;
        if (d < D) {
            const ulong base0 = ulong(row) * 4ul * ulong(D) + ulong(d);
            mixed = p0 * float(h[base0])
                + p1 * float(h[base0 + ulong(D)])
                + p2 * float(h[base0 + 2ul * ulong(D)])
                + p3 * float(h[base0 + 3ul * ulong(D)]);
            mixed = float(bfloat16_t(mixed));
        }
        vals[seg] = mixed;
        sumsq = fma(mixed, mixed, sumsq);
    }
    sumsq = simd_sum(sumsq);

    if (lane == 0u) pn_partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(pn_partials[lane]);
    const float rstd =
        1.0f / metal::precise::sqrt(total / float(D) + 1e-20f);

    #pragma unroll
    for (uint seg = 0; seg < 8u; ++seg) {
        if (1024u * seg >= D) continue;
        const uint d = tid + 1024u * seg;
        float yb = 0.0f;
        if (d < D) {
            yb = float(bfloat16_t(vals[seg] * rstd * float(norm_w[d])));
            y[ulong(row) * ulong(D) + ulong(d)] = bfloat16_t(yb);
        }
        if (quantize != 0u) {
            const float qv = v41_act_quant_group32(yb);
            if (d < D) {
                yq[ulong(row) * ulong(D) + ulong(d)] = bfloat16_t(qv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// hc_pre_norm_bf16: pre-mixed RMSNorm, optionally emitting act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1). Supports D <= 8192 and D % 32 == 0.
// If quantize != 0, yq receives the FP8-grid BF16 result as well.

kernel void hc_pre_norm_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* pre [[buffer(1)]],
    const device bfloat16_t* norm_w [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    device bfloat16_t* yq [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& quantize [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)T;
    const uint row = gid.x;
    const float p0 = pre[ulong(row) * 4ul + 0ul];
    const float p1 = pre[ulong(row) * 4ul + 1ul];
    const float p2 = pre[ulong(row) * 4ul + 2ul];
    const float p3 = pre[ulong(row) * 4ul + 3ul];

    threadgroup float partials[32];
    if (T >= 2u && (D & 7u) == 0u) {
        // Vectorized T=2..16 path: each active thread owns 8 contiguous dims
        // (16-byte uint4 loads from each HC stream and norm_w).
        const uint chunks = D >> 3;
        const bool active = tid < chunks;
        float vals[8];
        float nw[8];
        float sumsq = 0.0f;
        if (active) {
            const uint d0 = tid * 8u;
            const ulong base0 = ulong(row) * 4ul * ulong(D) + ulong(d0);
            float v0[8], v1[8], v2[8], v3[8];
            v41_load_bf16x8(h + base0, v0);
            v41_load_bf16x8(h + base0 + ulong(D), v1);
            v41_load_bf16x8(h + base0 + 2ul * ulong(D), v2);
            v41_load_bf16x8(h + base0 + 3ul * ulong(D), v3);
            v41_load_bf16x8(norm_w + d0, nw);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float mixed = p0 * v0[i] + p1 * v1[i]
                    + p2 * v2[i] + p3 * v3[i];
                mixed = float(bfloat16_t(mixed));
                vals[i] = mixed;
                sumsq = fma(mixed, mixed, sumsq);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                vals[i] = 0.0f;
                nw[i] = 0.0f;
            }
        }
        sumsq = simd_sum(sumsq);
        if (lane == 0u) partials[sg] = sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = simd_sum(partials[lane]);
        const float rstd =
            1.0f / metal::precise::sqrt(total / float(D) + 1e-20f);

        float yb[8];
        if (active) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                yb[i] = float(bfloat16_t(vals[i] * rstd * nw[i]));
            }
            v41_store_bf16x8(
                y + ulong(row) * ulong(D) + ulong(tid * 8u), yb);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) yb[i] = 0.0f;
        }
        if (quantize != 0u) {
            // One act_quant group is 32 consecutive dims = 4 adjacent lanes x
            // 8 dims each. Reduce the group max across those 4 lanes, then
            // quantize all 8 owned dims with the shared group scale.
            float amax_local = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                amax_local = max(amax_local, abs(yb[i]));
            }
            amax_local = max(amax_local, simd_shuffle_xor(amax_local, 1u));
            amax_local = max(amax_local, simd_shuffle_xor(amax_local, 2u));
            const float amax = max(amax_local, 1e-4f);
            const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
            const int scale_exp = int((scale_bits >> 23) & 0xFFu) - 127
                + int((scale_bits & 0x7FFFFFu) != 0u);
            const float scale =
                as_type<float>(uint(scale_exp + 127) << 23);
            float qv[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                qv[i] = v41_act_quant_with_scale(yb[i], scale);
            }
            if (active) {
                v41_store_bf16x8(
                    yq + ulong(row) * ulong(D) + ulong(tid * 8u), qv);
            }
        }
        return;
    }

    float vals[8];
    float sumsq = 0.0f;
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        float mixed = 0.0f;
        if (d < D) {
            const ulong base0 = ulong(row) * 4ul * ulong(D) + ulong(d);
            mixed = p0 * float(h[base0])
                + p1 * float(h[base0 + ulong(D)])
                + p2 * float(h[base0 + 2ul * ulong(D)])
                + p3 * float(h[base0 + 3ul * ulong(D)]);
            // The separate hc_pre output is rounded to BF16 before RMSNorm.
            mixed = float(bfloat16_t(mixed));
        }
        vals[t] = mixed;
        sumsq = fma(mixed, mixed, sumsq);
    }
    sumsq = simd_sum(sumsq);

    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(partials[lane]);
    const float rstd =
        1.0f / metal::precise::sqrt(total / float(D) + 1e-20f);

    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= D) continue;
        const uint d = tid + 1024u * t;
        float yb = 0.0f;
        if (d < D) {
            yb = float(bfloat16_t(vals[t] * rstd * float(norm_w[d])));
            y[ulong(row) * ulong(D) + ulong(d)] = bfloat16_t(yb);
        }
        if (quantize != 0u) {
            const float qv = v41_act_quant_group32(yb);
            if (d < D) {
                yq[ulong(row) * ulong(D) + ulong(d)] = bfloat16_t(qv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// hc_pre_rmsnorm_act_quant_fp8: fused HC pre-mix + RMSNorm + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (256, 1, 1) = 8 simdgroups per token row.
// Universal for both 1x M5U and 2x M5U distributed (T >= 1, arbitrary hc_mult
// with an unrolled fast path for hc_mult == 4, and arbitrary D with a
// single-pass BF16-register-cached path for D <= 8192).
//
// Each 32-lane simdgroup owns whole contiguous 32-element groups
// (g = sg, sg + 8, ...), so every device load/store is 64-byte coalesced and
// `v41_act_quant_group32` computes `simd_max(abs(yb))` strictly within the
// simdgroup with zero threadgroup-memory shuffle.
//
// Writes:
//   out_bf16[t, d]     = BF16(BF16(sum_s hc_pre_w[t, s] * f32(h[t, s, d]))
//                             * inv_rms * f32(norm_w[d]))
//   out_fp8_bf16[t, d] = act_quant_fp8_gs32(out_bf16)[t, d]  (bit-exact)

kernel void hc_pre_rmsnorm_act_quant_fp8(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* hc_pre_w [[buffer(1)]],
    const device bfloat16_t* norm_w [[buffer(2)]],
    device bfloat16_t* out_bf16 [[buffer(3)]],
    device bfloat16_t* out_fp8_bf16 [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& hc_mult [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[8];
    const uint row = gid.x;
    if (row >= T || D == 0u || hc_mult == 0u) return;

    const uint G = (D + 31u) >> 5;
    const ulong h_row_base = ulong(row) * ulong(hc_mult) * ulong(D);
    const ulong pre_base = ulong(row) * ulong(hc_mult);
    const ulong out_base = ulong(row) * ulong(D);

    const bool fast_hc4 = (hc_mult == 4u);
    const float p0 = fast_hc4 ? hc_pre_w[pre_base + 0ul] : 0.0f;
    const float p1 = fast_hc4 ? hc_pre_w[pre_base + 1ul] : 0.0f;
    const float p2 = fast_hc4 ? hc_pre_w[pre_base + 2ul] : 0.0f;
    const float p3 = fast_hc4 ? hc_pre_w[pre_base + 3ul] : 0.0f;

    if (G <= 256u) {
        // Single-pass register-cached path (D <= 8192): at most 32 groups per
        // simdgroup, cached as bfloat16_t (matching hc_pre's BF16 rounding
        // before RMSNorm while halving register usage).
        bfloat16_t vals[32];
        float sumsq = 0.0f;
        uint idx = 0u;
        for (uint g = sg; g < G; g += 8u, ++idx) {
            const uint d = g * 32u + lane;
            float mixed = 0.0f;
            if (d < D) {
                const ulong base0 = h_row_base + ulong(d);
                if (fast_hc4) {
                    mixed = p0 * float(h[base0])
                        + p1 * float(h[base0 + ulong(D)])
                        + p2 * float(h[base0 + 2ul * ulong(D)])
                        + p3 * float(h[base0 + 3ul * ulong(D)]);
                } else {
                    for (uint s = 0u; s < hc_mult; ++s) {
                        mixed += hc_pre_w[pre_base + ulong(s)]
                            * float(h[base0 + ulong(s) * ulong(D)]);
                    }
                }
            }
            const bfloat16_t mb = bfloat16_t(mixed);
            vals[idx] = mb;
            const float mf = float(mb);
            sumsq = fma(mf, mf, sumsq);
        }

        sumsq = simd_sum(sumsq);
        if (lane == 0u) partials[sg] = sumsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        const float inv_rms =
            1.0f / metal::precise::sqrt(total / float(D) + eps);

        idx = 0u;
        for (uint g = sg; g < G; g += 8u, ++idx) {
            const uint d = g * 32u + lane;
            float yb = 0.0f;
            if (d < D) {
                yb = float(bfloat16_t(
                    float(vals[idx]) * inv_rms * float(norm_w[d])));
                out_bf16[out_base + ulong(d)] = bfloat16_t(yb);
            }
            const float qv = v41_act_quant_group32(yb);
            if (d < D) {
                out_fp8_bf16[out_base + ulong(d)] = bfloat16_t(qv);
            }
        }
        return;
    }

    // Two-pass fallback for D > 8192.
    float sumsq = 0.0f;
    for (uint g = sg; g < G; g += 8u) {
        const uint d = g * 32u + lane;
        float mixed = 0.0f;
        if (d < D) {
            const ulong base0 = h_row_base + ulong(d);
            if (fast_hc4) {
                mixed = p0 * float(h[base0])
                    + p1 * float(h[base0 + ulong(D)])
                    + p2 * float(h[base0 + 2ul * ulong(D)])
                    + p3 * float(h[base0 + 3ul * ulong(D)]);
            } else {
                for (uint s = 0u; s < hc_mult; ++s) {
                    mixed += hc_pre_w[pre_base + ulong(s)]
                        * float(h[base0 + ulong(s) * ulong(D)]);
                }
            }
        }
        const float mf = float(bfloat16_t(mixed));
        sumsq = fma(mf, mf, sumsq);
    }

    sumsq = simd_sum(sumsq);
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 8u ? partials[lane] : 0.0f);
    const float inv_rms =
        1.0f / metal::precise::sqrt(total / float(D) + eps);

    for (uint g = sg; g < G; g += 8u) {
        const uint d = g * 32u + lane;
        float yb = 0.0f;
        if (d < D) {
            const ulong base0 = h_row_base + ulong(d);
            float mixed = 0.0f;
            if (fast_hc4) {
                mixed = p0 * float(h[base0])
                    + p1 * float(h[base0 + ulong(D)])
                    + p2 * float(h[base0 + 2ul * ulong(D)])
                    + p3 * float(h[base0 + 3ul * ulong(D)]);
            } else {
                for (uint s = 0u; s < hc_mult; ++s) {
                    mixed += hc_pre_w[pre_base + ulong(s)]
                        * float(h[base0 + ulong(s) * ulong(D)]);
                }
            }
            const float mf = float(bfloat16_t(mixed));
            yb = float(bfloat16_t(mf * inv_rms * float(norm_w[d])));
            out_bf16[out_base + ulong(d)] = bfloat16_t(yb);
        }
        const float qv = v41_act_quant_group32(yb);
        if (d < D) {
            out_fp8_bf16[out_base + ulong(d)] = bfloat16_t(qv);
        }
    }
}

// ---------------------------------------------------------------------------
// hc_post_bf16: out[t, j, d] = BF16(post[t,j]*sub[t,d] + sum_i comb[t,i,j]*h[t,i,d])
// ---------------------------------------------------------------------------
// Grid: (ceil(T*D/256), 1, 1), threadgroup: (256, 1, 1).

kernel void hc_post_bf16(
    const device bfloat16_t* sub [[buffer(0)]],
    const device bfloat16_t* h [[buffer(1)]],
    const device float* post [[buffer(2)]],
    const device float* comb [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint idx = gid.x * tg_size.x + tid;
    const ulong total = ulong(T) * ulong(D);
    if (T >= 2u && (D & 7u) == 0u) {
        // Vectorized T=2..16 path: one thread owns 8 contiguous dims of one
        // token, using 16-byte uint4 loads/stores for every HC stream.
        const uint dvec = D >> 3;
        const ulong total_vec = ulong(T) * ulong(dvec);
        const ulong v = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
        if (v >= total_vec) return;
        const uint t = uint(v / ulong(dvec));
        const uint d0 = uint(v - ulong(t) * ulong(dvec)) * 8u;
        const ulong sub_off = ulong(t) * ulong(D) + ulong(d0);
        float sv[8], h0v[8], h1v[8], h2v[8], h3v[8];
        v41_load_bf16x8(sub + sub_off, sv);
        const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d0);
        v41_load_bf16x8(h + hbase, h0v);
        v41_load_bf16x8(h + hbase + ulong(D), h1v);
        v41_load_bf16x8(h + hbase + 2ul * ulong(D), h2v);
        v41_load_bf16x8(h + hbase + 3ul * ulong(D), h3v);
        const float post0 = post[ulong(t) * 4ul + 0ul];
        const float post1 = post[ulong(t) * 4ul + 1ul];
        const float post2 = post[ulong(t) * 4ul + 2ul];
        const float post3 = post[ulong(t) * 4ul + 3ul];
        const ulong cbase = ulong(t) * 16ul;
        const ulong obase = ulong(t) * 4ul * ulong(D) + ulong(d0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c0 = comb[cbase + 0ul * 4ul + ulong(j)];
            const float c1 = comb[cbase + 1ul * 4ul + ulong(j)];
            const float c2 = comb[cbase + 2ul * 4ul + ulong(j)];
            const float c3 = comb[cbase + 3ul * 4ul + ulong(j)];
            const float pv = (j == 0 ? post0 : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
            float ov[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ov[i] = pv * sv[i] + c0 * h0v[i] + c1 * h1v[i]
                    + c2 * h2v[i] + c3 * h3v[i];
            }
            v41_store_bf16x8(out + obase + ulong(j) * ulong(D), ov);
        }
        return;
    }
    if (ulong(idx) >= total) return;
    const uint t = idx / D;
    const uint d = idx - t * D;

    const float sv = float(sub[ulong(idx)]);
    const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
    const float h0 = float(h[hbase]);
    const float h1 = float(h[hbase + ulong(D)]);
    const float h2 = float(h[hbase + 2ul * ulong(D)]);
    const float h3 = float(h[hbase + 3ul * ulong(D)]);
    const float post0 = post[ulong(t) * 4ul + 0ul];
    const float post1 = post[ulong(t) * 4ul + 1ul];
    const float post2 = post[ulong(t) * 4ul + 2ul];
    const float post3 = post[ulong(t) * 4ul + 3ul];
    const ulong cbase = ulong(t) * 16ul;

    const ulong obase = ulong(t) * 4ul * ulong(D) + ulong(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sum = comb[cbase + 0ul * 4ul + ulong(j)] * h0
            + comb[cbase + 1ul * 4ul + ulong(j)] * h1
            + comb[cbase + 2ul * 4ul + ulong(j)] * h2
            + comb[cbase + 3ul * 4ul + ulong(j)] * h3;
        const float pv = (j == 0 ? post0 : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
        out[obase + ulong(j) * ulong(D)] = bfloat16_t(pv * sv + sum);
    }
}

// ---------------------------------------------------------------------------
// hc_post_f32_bf16: HC post-update consuming an FP32 AllReduced sub-layer
// output (`sub_f32[T, D]`), rounding once to BF16 before combining with `h`
// to match 1-rank `mxfp8_wob_hc_post_nax_bf16` and `moe_combine_hc_post_bf16`.
// ---------------------------------------------------------------------------
// Grid: (ceil(T*D/tg), 1, 1), threadgroup: (tg, 1, 1).

kernel void hc_post_f32_bf16(
    BF_COHERENT_DEV const device float* sub [[buffer(0)]],
    const device bfloat16_t* h [[buffer(1)]],
    const device float* post [[buffer(2)]],
    const device float* comb [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const ulong idx = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
    const ulong total = ulong(T) * ulong(D);
    if (idx >= total) return;
    const uint t = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(t) * ulong(D));

    const float sv = float(bfloat16_t(sub[idx]));
    const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
    const float h0 = float(h[hbase]);
    const float h1 = float(h[hbase + ulong(D)]);
    const float h2 = float(h[hbase + 2ul * ulong(D)]);
    const float h3 = float(h[hbase + 3ul * ulong(D)]);
    const float post0 = post[ulong(t) * 4ul + 0ul];
    const float post1 = post[ulong(t) * 4ul + 1ul];
    const float post2 = post[ulong(t) * 4ul + 2ul];
    const float post3 = post[ulong(t) * 4ul + 3ul];
    const ulong cbase = ulong(t) * 16ul;

    const ulong obase = ulong(t) * 4ul * ulong(D) + ulong(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma clang fp contract(off)
        float s = 0.0f;
        s += comb[cbase + 0ul * 4ul + ulong(j)] * h0;
        s += comb[cbase + 1ul * 4ul + ulong(j)] * h1;
        s += comb[cbase + 2ul * 4ul + ulong(j)] * h2;
        s += comb[cbase + 3ul * 4ul + ulong(j)] * h3;
        const float pv = (j == 0 ? post0 : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
        const float px = pv * sv;
        out[obase + ulong(j) * ulong(D)] = bfloat16_t(px + s);
    }
}

// ---------------------------------------------------------------------------
// dist_fast_sync_fence: Single-CB GPU<->CPU fast-sync barrier for distributed
// FP32 AllReduce. Flushes prior coherent(device) stores, publishes `target`
// in `gpu_seq`, and spins until the CPU completes the AllReduce and publishes
// `cpu_seq >= target` (or sets `timeout_flag`).
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), threadgroup: (1, 1, 1).

kernel void dist_fast_sync_fence(
    BF_COHERENT_DEV device volatile uint* gpu_seq [[buffer(0)]],
    BF_COHERENT_DEV device volatile uint* cpu_seq [[buffer(1)]],
    BF_COHERENT_DEV device volatile uint* timeout_flag [[buffer(2)]],
    constant uint& target [[buffer(3)]],
    constant uint& max_iters [[buffer(4)]])
{
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    *gpu_seq = target;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (*timeout_flag != 0u) return;
    bool ok = false;
    for (uint iter = 0u; iter < max_iters; ++iter) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (*cpu_seq >= target) {
            ok = true;
            break;
        }
    }
    if (!ok) {
        *timeout_flag = target;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// ---------------------------------------------------------------------------
// rope_bf16: interleaved-pair RoPE on the last RD dims of x[T, H, D]
// ---------------------------------------------------------------------------
// cos/sin are F32 [T, RD/2]; forward uses +sin, inverse uses -sin.
// Grid: (ceil(T*H*(D/2)/256), 1, 1), threadgroup: (256, 1, 1).

kernel void rope_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device float* cos_t [[buffer(1)]],
    const device float* sin_t [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& RD [[buffer(7)]],
    constant uint& inverse [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint half_d = D >> 1;
    const ulong total = ulong(T) * ulong(H) * ulong(half_d);
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= total) return;

    const uint p = uint(idx % ulong(half_d));
    const uint row = uint(idx / ulong(half_d));
    const uint t = row / H;
    const uint d = p * 2u;
    const ulong base = ulong(row) * ulong(D) + ulong(d);

    if (d >= D - RD) {
        const uint rp = p - ((D - RD) >> 1);
        const ulong pidx = ulong(t) * ulong(RD >> 1) + ulong(rp);
        const float cs = cos_t[pidx];
        float sn = sin_t[pidx];
        if (inverse != 0u) sn = -sn;
        const float a = float(x[base]);
        const float b = float(x[base + 1ul]);
        y[base] = bfloat16_t(a * cs - b * sn);
        y[base + 1ul] = bfloat16_t(a * sn + b * cs);
    } else {
        y[base] = x[base];
        y[base + 1ul] = x[base + 1ul];
    }
}

// ---------------------------------------------------------------------------
// rope_act_quant_bf16: fused rope_bf16 + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (H * (D / 32), T, 1), threadgroup: (32, 1, 1): one simdgroup owns
// one exact 32-element act_quant group of one head. Requires D % 32 == 0.
// Matches rope_bf16 (interleaved pairs on the last RD dims) followed by
// act_quant_fp8_gs32 bit-for-bit, for both forward and inverse RoPE.

kernel void rope_act_quant_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device float* cos_t [[buffer(1)]],
    const device float* sin_t [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& RD [[buffer(7)]],
    constant uint& inverse [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)T;
    const uint groups = D >> 5;
    const uint hg = gid.x;
    const uint h = hg / groups;
    const uint g = hg - h * groups;
    const uint t = gid.y;
    const uint d = g * 32u + lane;
    const ulong base = (ulong(t) * ulong(H) + ulong(h)) * ulong(D);

    float v;
    if (D >= RD && d >= D - RD) {
        const uint pair_start = d & ~1u;
        const uint p = pair_start >> 1;
        const uint rp = p - ((D - RD) >> 1);
        const ulong pidx = ulong(t) * ulong(RD >> 1) + ulong(rp);
        const float cs = cos_t[pidx];
        float sn = sin_t[pidx];
        if (inverse != 0u) sn = -sn;
        // Each lane loads its own element once and exchanges the adjacent
        // partner over the simdgroup, halving tail x loads and cos/sin loads.
        const float self = float(x[base + ulong(d)]);
        const float partner = simd_shuffle_xor(self, 1u);
        const float a = ((d & 1u) == 0u) ? self : partner;
        const float b = ((d & 1u) == 0u) ? partner : self;
        const float vr = ((d & 1u) == 0u)
            ? (a * cs - b * sn)
            : (a * sn + b * cs);
        v = float(bfloat16_t(vr));
    } else {
        v = float(x[base + ulong(d)]);
    }
    const float qv = v41_act_quant_group32(v);
    y[base + ulong(d)] = bfloat16_t(qv);
}

// ---------------------------------------------------------------------------
// attn_mid_norm_rope_aq_bf16: fused T == 1 q_norm + kv_norm + kv RoPE + aq
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), threadgroup: (1024, 1, 1). Supports QD <= 8192, HD <= 8192,
// QD % 32 == 0, HD % 32 == 0, RD <= HD, RD % 2 == 0.
// Bit-identical to:
//   rmsnorm_act_quant_bf16(q_in, q_norm_w -> qr, qr_q, 1, QD, eps)
//   rmsnorm_bf16(kv_in, kv_norm_w -> kv_norm, 1, HD, eps)
//   rope_act_quant_bf16(kv_norm, cos_t, sin_t -> kv_rope, 1, 1, HD, RD, false)

kernel void attn_mid_norm_rope_aq_bf16(
    const device bfloat16_t* q_in [[buffer(0)]],
    const device bfloat16_t* q_norm_w [[buffer(1)]],
    device bfloat16_t* qr [[buffer(2)]],
    device bfloat16_t* qr_q [[buffer(3)]],
    const device bfloat16_t* kv_in [[buffer(4)]],
    const device bfloat16_t* kv_norm_w [[buffer(5)]],
    device bfloat16_t* kv_norm [[buffer(6)]],
    device bfloat16_t* kv_rope [[buffer(7)]],
    const device float* cos_t [[buffer(8)]],
    const device float* sin_t [[buffer(9)]],
    constant uint& QD [[buffer(10)]],
    constant uint& HD [[buffer(11)]],
    constant uint& RD [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    float q_vals[8];
    float kv_vals[8];
    float q_sumsq = 0.0f;
    float kv_sumsq = 0.0f;
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= QD && 1024u * t >= HD) continue;
        const uint d = tid + 1024u * t;
        const float qv = (d < QD) ? float(q_in[d]) : 0.0f;
        q_vals[t] = qv;
        q_sumsq = fma(qv, qv, q_sumsq);
        const float kv = (d < HD) ? float(kv_in[d]) : 0.0f;
        kv_vals[t] = kv;
        kv_sumsq = fma(kv, kv, kv_sumsq);
    }
    q_sumsq = simd_sum(q_sumsq);
    kv_sumsq = simd_sum(kv_sumsq);
    threadgroup float partials_q[32];
    threadgroup float partials_kv[32];
    if (lane == 0u) {
        partials_q[sg] = q_sumsq;
        partials_kv[sg] = kv_sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_q = simd_sum(partials_q[lane]);
    const float total_kv = simd_sum(partials_kv[lane]);
    const float q_rstd =
        1.0f / metal::precise::sqrt(total_q / float(QD) + eps);
    const float kv_rstd =
        1.0f / metal::precise::sqrt(total_kv / float(HD) + eps);

    // Query norm + act_quant, keeping the exact 1024-thread mapping and
    // 32-lane group association of rmsnorm_act_quant_bf16.
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= QD) continue;
        const uint d = tid + 1024u * t;
        float yb = 0.0f;
        if (d < QD) {
            yb = float(bfloat16_t(
                q_vals[t] * q_rstd * float(q_norm_w[d])));
            qr[d] = bfloat16_t(yb);
        }
        const float qv = v41_act_quant_group32(yb);
        if (d < QD) {
            qr_q[d] = bfloat16_t(qv);
        }
    }

    // KV norm + RoPE on the tail + act_quant, one simdgroup per 32-element
    // group. The RoPE partner comes from the adjacent lane's already-rounded
    // BF16 norm value, matching the unfused BF16 round-trip exactly.
    const uint kv_groups = HD >> 5;
    for (uint g = sg; g < kv_groups; g += 32u) {
        const uint d = g * 32u + lane;
        const float normed = float(bfloat16_t(
            float(kv_in[d]) * kv_rstd * float(kv_norm_w[d])));
        kv_norm[d] = bfloat16_t(normed);
        float v;
        if (HD >= RD && d >= HD - RD) {
            const uint pair_start = d & ~1u;
            const uint p = pair_start >> 1;
            const uint rp = p - ((HD - RD) >> 1);
            const float cs = cos_t[rp];
            const float sn = sin_t[rp];
            const float partner = simd_shuffle(normed, lane ^ 1u);
            const float a = ((d & 1u) == 0u) ? normed : partner;
            const float b = ((d & 1u) == 0u) ? partner : normed;
            const float vr = ((d & 1u) == 0u)
                ? (a * cs - b * sn)
                : (a * sn + b * cs);
            v = float(bfloat16_t(vr));
        } else {
            v = normed;
        }
        const float qv = v41_act_quant_group32(v);
        kv_rope[d] = bfloat16_t(qv);
    }
}

// ---------------------------------------------------------------------------
// attn_mid_norm_rope_aq_batch_bf16: multi-row q_norm + kv_norm + kv RoPE + aq
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1). Identical per-row math and
// buffer bindings 0..13 to attn_mid_norm_rope_aq_bf16, with `row = gid.x`
// indexing q_in [T, QD], qr/qr_q [T, QD], kv_in/kv_norm/kv_rope [T, HD],
// and cos_t/sin_t [T, RD/2]. Buffer 14 carries T. Supports QD <= 8192,
// HD <= 8192, QD % 32 == 0, HD % 32 == 0, RD <= HD, RD % 2 == 0.
// Bit-identical per row to:
//   rmsnorm_act_quant_bf16(q_in, q_norm_w -> qr, qr_q, T, QD, eps)
//   rmsnorm_bf16(kv_in, kv_norm_w -> kv_norm, T, HD, eps)
//   rope_act_quant_bf16(kv_norm, cos_t, sin_t -> kv_rope, T, 1, HD, RD, false)

kernel void attn_mid_norm_rope_aq_batch_bf16(
    const device bfloat16_t* q_in [[buffer(0)]],
    const device bfloat16_t* q_norm_w [[buffer(1)]],
    device bfloat16_t* qr [[buffer(2)]],
    device bfloat16_t* qr_q [[buffer(3)]],
    const device bfloat16_t* kv_in [[buffer(4)]],
    const device bfloat16_t* kv_norm_w [[buffer(5)]],
    device bfloat16_t* kv_norm [[buffer(6)]],
    device bfloat16_t* kv_rope [[buffer(7)]],
    const device float* cos_t [[buffer(8)]],
    const device float* sin_t [[buffer(9)]],
    constant uint& QD [[buffer(10)]],
    constant uint& HD [[buffer(11)]],
    constant uint& RD [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    constant uint& T [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= T) return;
    const ulong q_base = ulong(row) * ulong(QD);
    const ulong kv_base = ulong(row) * ulong(HD);
    const ulong rope_base = ulong(row) * ulong(RD >> 1);
    const device bfloat16_t* q_in_row = q_in + q_base;
    device bfloat16_t* qr_row = qr + q_base;
    device bfloat16_t* qr_q_row = qr_q + q_base;
    const device bfloat16_t* kv_in_row = kv_in + kv_base;
    device bfloat16_t* kv_norm_row = kv_norm + kv_base;
    device bfloat16_t* kv_rope_row = kv_rope + kv_base;
    const device float* cos_row = cos_t + rope_base;
    const device float* sin_row = sin_t + rope_base;

    float q_vals[8];
    float kv_vals[8];
    float q_sumsq = 0.0f;
    float kv_sumsq = 0.0f;
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= QD && 1024u * t >= HD) continue;
        const uint d = tid + 1024u * t;
        const float qv = (d < QD) ? float(q_in_row[d]) : 0.0f;
        q_vals[t] = qv;
        q_sumsq = fma(qv, qv, q_sumsq);
        const float kv = (d < HD) ? float(kv_in_row[d]) : 0.0f;
        kv_vals[t] = kv;
        kv_sumsq = fma(kv, kv, kv_sumsq);
    }
    q_sumsq = simd_sum(q_sumsq);
    kv_sumsq = simd_sum(kv_sumsq);
    threadgroup float partials_q[32];
    threadgroup float partials_kv[32];
    if (lane == 0u) {
        partials_q[sg] = q_sumsq;
        partials_kv[sg] = kv_sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_q = simd_sum(partials_q[lane]);
    const float total_kv = simd_sum(partials_kv[lane]);
    const float q_rstd =
        1.0f / metal::precise::sqrt(total_q / float(QD) + eps);
    const float kv_rstd =
        1.0f / metal::precise::sqrt(total_kv / float(HD) + eps);

    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        if (1024u * t >= QD) continue;
        const uint d = tid + 1024u * t;
        float yb = 0.0f;
        if (d < QD) {
            yb = float(bfloat16_t(
                q_vals[t] * q_rstd * float(q_norm_w[d])));
            qr_row[d] = bfloat16_t(yb);
        }
        const float qv = v41_act_quant_group32(yb);
        if (d < QD) {
            qr_q_row[d] = bfloat16_t(qv);
        }
    }

    const uint kv_groups = HD >> 5;
    for (uint g = sg; g < kv_groups; g += 32u) {
        const uint d = g * 32u + lane;
        const float normed = float(bfloat16_t(
            float(kv_in_row[d]) * kv_rstd * float(kv_norm_w[d])));
        kv_norm_row[d] = bfloat16_t(normed);
        float v;
        if (HD >= RD && d >= HD - RD) {
            const uint pair_start = d & ~1u;
            const uint p = pair_start >> 1;
            const uint rp = p - ((HD - RD) >> 1);
            const float cs = cos_row[rp];
            const float sn = sin_row[rp];
            const float partner = simd_shuffle(normed, lane ^ 1u);
            const float a = ((d & 1u) == 0u) ? normed : partner;
            const float b = ((d & 1u) == 0u) ? partner : normed;
            const float vr = ((d & 1u) == 0u)
                ? (a * cs - b * sn)
                : (a * sn + b * cs);
            v = float(bfloat16_t(vr));
        } else {
            v = normed;
        }
        const float qv = v41_act_quant_group32(v);
        kv_rope_row[d] = bfloat16_t(qv);
    }
}

// ---------------------------------------------------------------------------
// wo_a_grouped_bf16: einsum("tgd,grd->tgr", X[T,G,K], W[G,R,K]) -> BF16 [T,G,R]
// ---------------------------------------------------------------------------
// Grid: (ceil(G*R/8), ceil(T/8), 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each simdgroup computes one (g, r) output row for up to 8 tokens.

template <uint BM>
inline void v41_wo_a_grouped_batch(
    const device bfloat16_t* x,
    const device bfloat16_t* wr,
    device bfloat16_t* y,
    uint T,
    uint GR,
    uint G,
    uint K,
    uint o,
    uint g,
    uint t0,
    uint lane)
{
    const ulong g_off = ulong(g) * ulong(K);

    if (BM == 1u) {
        const uint t = t0;
        const device bfloat16_t* xr =
            x + ulong(t) * ulong(G) * ulong(K) + g_off;
        float acc = 0.0f;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float wv[8];
            float xv[8];
            v41_load_bf16x8(wr + k, wv);
            v41_load_bf16x8(xr + k, xv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fma(wv[j], xv[j], dot);
            }
            acc += dot;
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) {
            y[ulong(t) * ulong(GR) + ulong(o)] = bfloat16_t(sum);
        }
        return;
    }

    float acc[BM];
    #pragma unroll
    for (uint b = 0u; b < BM; ++b) {
        acc[b] = 0.0f;
    }

    for (uint k = lane * 8u; k < K; k += 256u) {
        float wv[8];
        v41_load_bf16x8(wr + k, wv);
        #pragma unroll
        for (uint b = 0u; b < BM; ++b) {
            const uint t = t0 + b;
            if (t < T) {
                const device bfloat16_t* xr =
                    x + ulong(t) * ulong(G) * ulong(K) + g_off;
                float xv[8];
                v41_load_bf16x8(xr + k, xv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fma(wv[j], xv[j], dot);
                }
                acc[b] += dot;
            }
        }
    }

    #pragma unroll
    for (uint b = 0u; b < BM; ++b) {
        const float sum = simd_sum(acc[b]);
        const uint t = t0 + b;
        if (lane == 0u && t < T) {
            y[ulong(t) * ulong(GR) + ulong(o)] = bfloat16_t(sum);
        }
    }
}

kernel void wo_a_grouped_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& G [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint o = gid.x * 8u + sg;
    const uint GR = G * R;
    if (o >= GR) return;
    const uint g = o / R;
    const uint r = o - g * R;
    const uint t0 = gid.y * 8u;

    const device bfloat16_t* wr = w + (ulong(g) * ulong(R) + ulong(r)) * ulong(K);
    const uint rem = min(T - t0, 8u);
    if (rem <= 1u) {
        v41_wo_a_grouped_batch<1u>(
            x, wr, y, T, GR, G, K, o, g, t0, lane);
    } else if (rem <= 2u) {
        v41_wo_a_grouped_batch<2u>(
            x, wr, y, T, GR, G, K, o, g, t0, lane);
    } else if (rem <= 4u) {
        v41_wo_a_grouped_batch<4u>(
            x, wr, y, T, GR, G, K, o, g, t0, lane);
    } else {
        v41_wo_a_grouped_batch<8u>(
            x, wr, y, T, GR, G, K, o, g, t0, lane);
    }
}

// ---------------------------------------------------------------------------
// gate_sqrtsoftplus_topk: router projection + sqrt(logaddexp) + top-K
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1) = 32 simdgroups.
// x: BF16 [T, D]; w: BF16 [E, D]; bias: F32 [E]
// out_idx: uint32 [T, TOPK]; out_w: F32 [T, TOPK]
// Supports E <= 512 and TOPK <= 16.

kernel void gate_sqrtsoftplus_topk(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device uint* out_idx [[buffer(3)]],
    device float* out_w [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& TOPK [[buffer(8)]],
    constant float& route_scale [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)T;
    const uint row = gid.x;
    const device bfloat16_t* xr = x + ulong(row) * ulong(D);
    threadgroup float tg_scores[512];
    threadgroup float sh_x[6144];
    const bool use_shared_x = D <= 6144u;
    if (use_shared_x) {
        for (uint k = tid; k < D; k += 1024u) {
            sh_x[k] = float(xr[k]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = sg; e < E; e += 32u) {
        const device bfloat16_t* wr = w + ulong(e) * ulong(D);
        float dot = 0.0f;
        if (use_shared_x) {
            for (uint k = lane * 8u; k < D; k += 256u) {
                float wv[8];
                v41_load_bf16x8(wr + k, wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fma(sh_x[k + uint(j)], wv[j], dot);
                }
            }
        } else {
            for (uint k = lane * 8u; k < D; k += 256u) {
                float xv[8], wv[8];
                v41_load_bf16x8(xr + k, xv);
                v41_load_bf16x8(wr + k, wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fma(xv[j], wv[j], dot);
                }
            }
        }
        const float sum = simd_sum(dot);
        if (lane == 0u) tg_scores[e] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sc[16];
        float v[16];
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            const uint e = lane + 32u * i;
            if (e < E) {
                const float score = v41_sqrtsoftplus(tg_scores[e]);
                sc[i] = score;
                v[i] = score + bias[e];
            } else {
                sc[i] = 0.0f;
                v[i] = -INFINITY;
            }
        }

        int chosen[16] = {0};
        float chosen_sc[16] = {0.0f};
        #pragma unroll
        for (uint k = 0; k < 16u; ++k) {
            if (k < TOPK) {
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                float bsc = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 16u; ++i) {
                    const int e = int(lane) + 32 * int(i);
                    if (e < int(E)
                        && (v[i] > best || (v[i] == best && e < bi))) {
                        best = v[i];
                        bi = e;
                        bsc = sc[i];
                    }
                }
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    const float osc = simd_shuffle_xor(bsc, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                        bsc = osc;
                    }
                }
                chosen[k] = bi;
                chosen_sc[k] = bsc;
                #pragma unroll
                for (uint i = 0; i < 16u; ++i) {
                    if (int(lane) + 32 * int(i) == bi) v[i] = -INFINITY;
                }
            }
        }

        if (lane == 0u) {
            float wsum = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                if (k < TOPK) wsum += chosen_sc[k];
            }
            const float denom = wsum + 1e-20f;
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                if (k < TOPK) {
                    out_idx[ulong(row) * ulong(TOPK) + ulong(k)] =
                        uint(chosen[k]);
                    out_w[ulong(row) * ulong(TOPK) + ulong(k)] =
                        (chosen_sc[k] / denom) * route_scale;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gate_scores_bf16: router projection raw scores, multi-threadgroup
// ---------------------------------------------------------------------------
// Grid: (ceil(E / 8), T, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each simdgroup owns expert e = gid.x * 8 + sg and writes out_scores[row, e].
// x: BF16 [T, D]; w: BF16 [E, D]; out_scores: F32 [T, E]

kernel void gate_scores_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    (void)T;
    const uint row = gid.y;
    const uint e = gid.x * (tg_size.x >> 5) + sg;
    if (e >= E) return;
    const device bfloat16_t* xr = x + ulong(row) * ulong(D);
    const device bfloat16_t* wr = w + ulong(e) * ulong(D);
    float dot = 0.0f;
    if ((D & 7u) == 0u) {
        #pragma unroll 4
        for (uint k = lane * 8u; k < D; k += 256u) {
            float xv[8], wv[8];
            v41_load_bf16x8(xr + k, xv);
            v41_load_bf16x8(wr + k, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fma(xv[j], wv[j], dot);
            }
        }
    } else {
        for (uint k = lane; k < D; k += 32u) {
            dot = fma(float(xr[k]), float(wr[k]), dot);
        }
    }
    const float sum = simd_sum(dot);
    if (lane == 0u) {
        out_scores[ulong(row) * ulong(E) + ulong(e)] = sum;
    }
}

// ---------------------------------------------------------------------------
// gate_topk_from_scores: sqrtsoftplus + bias + deterministic top-K + norm
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (32, 1, 1) = 1 simdgroup.
// scores: F32 [T, E]; bias: F32 [E]; out_idx: uint [T, TOPK]; out_w: F32 [T, TOPK]
// Supports E <= 512 and TOPK <= 16; identical selection/normalization to
// `gate_sqrtsoftplus_topk`.

kernel void gate_topk_from_scores(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    device float* out_w [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    constant uint& TOPK [[buffer(6)]],
    constant float& route_scale [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)T;
    const uint row = gid.x;
    const uint PER = (E + 31u) >> 5;
    threadgroup float tg_sc[512];
    threadgroup float tg_v[512];
    threadgroup int tg_chosen[16];
    threadgroup float tg_chosen_sc[16];
    for (uint i = 0; i < PER; ++i) {
        const uint e = lane + 32u * i;
        if (e < E) {
            const float score =
                v41_sqrtsoftplus(scores[ulong(row) * ulong(E) + ulong(e)]);
            tg_sc[e] = score;
            tg_v[e] = score + bias[e];
        } else {
            tg_sc[e] = 0.0f;
            tg_v[e] = -INFINITY;
        }
    }

    for (uint k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bsc = 0.0f;
        for (uint i = 0; i < PER; ++i) {
            const uint e = lane + 32u * i;
            if (e < E) {
                const float v = tg_v[e];
                if (v > best || (v == best && int(e) < bi)) {
                    best = v;
                    bi = int(e);
                    bsc = tg_sc[e];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float osc = simd_shuffle_xor(bsc, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bsc = osc;
            }
        }
        if (lane == 0u) {
            tg_chosen[k] = bi;
            tg_chosen_sc[k] = bsc;
        }
        if (bi >= 0 && bi < int(E) && (uint(bi) & 31u) == lane) {
            tg_v[bi] = -INFINITY;
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < TOPK; ++k) wsum += tg_chosen_sc[k];
        const float denom = wsum + 1e-20f;
        for (uint k = 0; k < TOPK; ++k) {
            out_idx[ulong(row) * ulong(TOPK) + ulong(k)] =
                uint(tg_chosen[k]);
            out_w[ulong(row) * ulong(TOPK) + ulong(k)] =
                (tg_chosen_sc[k] / denom) * route_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// gate_scores_ssp_bf16: router projection with sqrtsoftplus applied in the
// parallel per-expert simdgroups (instead of serially in the top-K kernel).
// ---------------------------------------------------------------------------

kernel void gate_scores_ssp_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    (void)T;
    const uint row = gid.y;
    const uint e = gid.x * (tg_size.x >> 5) + sg;
    if (e >= E) return;
    const device bfloat16_t* xr = x + ulong(row) * ulong(D);
    const device bfloat16_t* wr = w + ulong(e) * ulong(D);
    float dot = 0.0f;
    if ((D & 7u) == 0u) {
        #pragma unroll 4
        for (uint k = lane * 8u; k < D; k += 256u) {
            float xv[8], wv[8];
            v41_load_bf16x8(xr + k, xv);
            v41_load_bf16x8(wr + k, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fma(xv[j], wv[j], dot);
            }
        }
    } else {
        for (uint k = lane; k < D; k += 32u) {
            dot = fma(float(xr[k]), float(wr[k]), dot);
        }
    }
    const float sum = simd_sum(dot);
    if (lane == 0u) {
        out_scores[ulong(row) * ulong(E) + ulong(e)] = v41_sqrtsoftplus(sum);
    }
}

// Top-K selection from scores that already have sqrtsoftplus applied.
kernel void gate_topk_from_scores_ssp(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    device float* out_w [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    constant uint& TOPK [[buffer(6)]],
    constant float& route_scale [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)T;
    const uint row = gid.x;
    const uint PER = (E + 31u) >> 5;
    threadgroup float tg_sc[512];
    threadgroup float tg_v[512];
    threadgroup int tg_chosen[16];
    threadgroup float tg_chosen_sc[16];
    for (uint i = 0; i < PER; ++i) {
        const uint e = lane + 32u * i;
        if (e < E) {
            const float score =
                scores[ulong(row) * ulong(E) + ulong(e)];
            tg_sc[e] = score;
            tg_v[e] = score + bias[e];
        } else {
            tg_sc[e] = 0.0f;
            tg_v[e] = -INFINITY;
        }
    }
    for (uint k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bsc = 0.0f;
        for (uint i = 0; i < PER; ++i) {
            const uint e = lane + 32u * i;
            if (e < E) {
                const float v = tg_v[e];
                if (v > best || (v == best && int(e) < bi)) {
                    best = v;
                    bi = int(e);
                    bsc = tg_sc[e];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float osc = simd_shuffle_xor(bsc, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bsc = osc;
            }
        }
        if (lane == 0u) {
            tg_chosen[k] = bi;
            tg_chosen_sc[k] = bsc;
        }
        if (bi >= 0 && bi < int(E) && (uint(bi) & 31u) == lane) {
            tg_v[bi] = -INFINITY;
        }
    }
    if (lane == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < TOPK; ++k) wsum += tg_chosen_sc[k];
        const float denom = wsum + 1e-20f;
        for (uint k = 0; k < TOPK; ++k) {
            out_idx[ulong(row) * ulong(TOPK) + ulong(k)] =
                uint(tg_chosen[k]);
            out_w[ulong(row) * ulong(TOPK) + ulong(k)] =
                (tg_chosen_sc[k] / denom) * route_scale;
        }
    }
}

// Top-K selection with per-token optional vision bias (`image_mask[t] != 0`
// selects `bias_vl[e]`, otherwise `bias[e]`). Identical to
// `gate_topk_from_scores_ssp` when `image_mask[t] == 0` for every token.
kernel void gate_topk_from_scores_ssp_masked(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* bias_vl [[buffer(2)]],
    const device uchar* image_mask [[buffer(3)]],
    device uint* out_idx [[buffer(4)]],
    device float* out_w [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& TOPK [[buffer(8)]],
    constant float& route_scale [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)T;
    const uint row = gid.x;
    const uint PER = (E + 31u) >> 5;
    threadgroup float tg_sc[512];
    threadgroup float tg_v[512];
    threadgroup int tg_chosen[16];
    threadgroup float tg_chosen_sc[16];
    const device float* row_bias =
        (image_mask[row] != 0u) ? bias_vl : bias;
    for (uint i = 0; i < PER; ++i) {
        const uint e = lane + 32u * i;
        if (e < E) {
            const float score =
                scores[ulong(row) * ulong(E) + ulong(e)];
            tg_sc[e] = score;
            tg_v[e] = score + row_bias[e];
        } else {
            tg_sc[e] = 0.0f;
            tg_v[e] = -INFINITY;
        }
    }
    for (uint k = 0; k < TOPK; ++k) {
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bsc = 0.0f;
        for (uint i = 0; i < PER; ++i) {
            const uint e = lane + 32u * i;
            if (e < E) {
                const float v = tg_v[e];
                if (v > best || (v == best && int(e) < bi)) {
                    best = v;
                    bi = int(e);
                    bsc = tg_sc[e];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float osc = simd_shuffle_xor(bsc, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bsc = osc;
            }
        }
        if (lane == 0u) {
            tg_chosen[k] = bi;
            tg_chosen_sc[k] = bsc;
        }
        if (bi >= 0 && bi < int(E) && (uint(bi) & 31u) == lane) {
            tg_v[bi] = -INFINITY;
        }
    }
    if (lane == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < TOPK; ++k) wsum += tg_chosen_sc[k];
        const float denom = wsum + 1e-20f;
        for (uint k = 0; k < TOPK; ++k) {
            out_idx[ulong(row) * ulong(TOPK) + ulong(k)] =
                uint(tg_chosen[k]);
            out_w[ulong(row) * ulong(TOPK) + ulong(k)] =
                (tg_chosen_sc[k] / denom) * route_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// moe_combine_bf16: sum top_k routed FP32 experts + shared BF16 -> BF16
// ---------------------------------------------------------------------------
// Grid: (ceil(T*D/256), 1, 1), threadgroup: (256, 1, 1).

kernel void moe_combine_bf16(
    const device float* routed [[buffer(0)]],
    const device bfloat16_t* shared [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint idx = gid.x * tg_size.x + tid;
    const ulong total = ulong(T) * ulong(D);
    if (T >= 2u && (D & 7u) == 0u) {
        const uint dvec = D >> 3;
        const ulong total_vec = ulong(T) * ulong(dvec);
        const ulong v = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
        if (v >= total_vec) return;
        const uint t = uint(v / ulong(dvec));
        const uint d0 = uint(v - ulong(t) * ulong(dvec)) * 8u;
        float sum[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            const device float* rp =
                routed + (ulong(t) * ulong(K) + ulong(j)) * ulong(D) + ulong(d0);
            const float4 a = *reinterpret_cast<const device float4*>(rp);
            const float4 b = *reinterpret_cast<const device float4*>(rp + 4);
            sum[0] += a.x; sum[1] += a.y; sum[2] += a.z; sum[3] += a.w;
            sum[4] += b.x; sum[5] += b.y; sum[6] += b.z; sum[7] += b.w;
        }
        const ulong off = ulong(t) * ulong(D) + ulong(d0);
        float shv[8];
        v41_load_bf16x8(shared + off, shv);
        float ov[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = sum[i] + shv[i];
        }
        v41_store_bf16x8(y + off, ov);
        return;
    }
    if (ulong(idx) >= total) return;
    const uint t = idx / D;
    const uint d = idx - t * D;

    float sum = 0.0f;
    for (uint j = 0; j < K; ++j) {
        sum += routed[(ulong(t) * ulong(K) + ulong(j)) * ulong(D) + ulong(d)];
    }
    y[ulong(idx)] = bfloat16_t(sum + float(shared[ulong(idx)]));
}

// ---------------------------------------------------------------------------
// moe_combine_hc_post_bf16: fused MoE combine + hyper-connection post update
// ---------------------------------------------------------------------------
// Grid: (ceil(T*D/tg), 1, 1), threadgroup: (tg, 1, 1).
// routed: F32 [T, K, D]; shared: BF16 [T, D]; h_in: BF16 [T, 4, D];
// post: F32 [T, 4]; comb: F32 [T, 16]; h_out: BF16 [T, 4, D] (may alias h_in).
// Rounds the combined FFN output to BF16 before the HC post update, matching
// the unfused `moe_combine_bf16 -> hc_post_bf16` sequence bit-for-bit.
// Every launched thread maps to one (t, d) element so all threadgroups in the
// 1-D dispatch do useful work (the previous 8-wide vector path for T >= 2
// needed only 1/8 of the launched threads and left ~7/8 of the TGs idle).

kernel void moe_combine_hc_post_bf16(
    const device float* routed [[buffer(0)]],
    const device bfloat16_t* shared [[buffer(1)]],
    const device bfloat16_t* h_in [[buffer(2)]],
    const device float* post [[buffer(3)]],
    const device float* comb [[buffer(4)]],
    device bfloat16_t* h_out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint idx = gid.x * tg_size.x + tid;
    const ulong total = ulong(T) * ulong(D);
    if (ulong(idx) >= total) return;
    const uint t = idx / D;
    const uint d = idx - t * D;

    if (T >= 2u && (D & 7u) == 0u) {
        // Scalarized form of the former 8-wide vector path. Every launched
        // thread now owns one element (rather than 7/8 of threadgroups
        // returning immediately) while preserving the vector path's exact
        // per-element evaluation order bit-for-bit.
        float sum = 0.0f;
        for (uint j = 0; j < K; ++j) {
            sum += routed[(ulong(t) * ulong(K) + ulong(j)) * ulong(D)
                + ulong(d)];
        }
        const float sv =
            float(bfloat16_t(sum + float(shared[ulong(idx)])));
        const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
        const float h0 = float(h_in[hbase]);
        const float h1 = float(h_in[hbase + ulong(D)]);
        const float h2 = float(h_in[hbase + 2ul * ulong(D)]);
        const float h3 = float(h_in[hbase + 3ul * ulong(D)]);
        const float post0 = post[ulong(t) * 4ul + 0ul];
        const float post1 = post[ulong(t) * 4ul + 1ul];
        const float post2 = post[ulong(t) * 4ul + 2ul];
        const float post3 = post[ulong(t) * 4ul + 3ul];
        const ulong cbase = ulong(t) * 16ul;
        const ulong obase = ulong(t) * 4ul * ulong(D) + ulong(d);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c0 = comb[cbase + 0ul * 4ul + ulong(j)];
            const float c1 = comb[cbase + 1ul * 4ul + ulong(j)];
            const float c2 = comb[cbase + 2ul * 4ul + ulong(j)];
            const float c3 = comb[cbase + 3ul * 4ul + ulong(j)];
            const float pv = (j == 0 ? post0 : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
            const float ov = pv * sv + c0 * h0 + c1 * h1
                + c2 * h2 + c3 * h3;
            h_out[obase + ulong(j) * ulong(D)] = bfloat16_t(ov);
        }
        return;
    }

    float sum = 0.0f;
    for (uint j = 0; j < K; ++j) {
        sum += routed[(ulong(t) * ulong(K) + ulong(j)) * ulong(D) + ulong(d)];
    }
    const float sv = float(bfloat16_t(sum + float(shared[ulong(idx)])));

    const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
    const float h0 = float(h_in[hbase]);
    const float h1 = float(h_in[hbase + ulong(D)]);
    const float h2 = float(h_in[hbase + 2ul * ulong(D)]);
    const float h3 = float(h_in[hbase + 3ul * ulong(D)]);
    const float post0 = post[ulong(t) * 4ul + 0ul];
    const float post1 = post[ulong(t) * 4ul + 1ul];
    const float post2 = post[ulong(t) * 4ul + 2ul];
    const float post3 = post[ulong(t) * 4ul + 3ul];
    const ulong cbase = ulong(t) * 16ul;

    const ulong obase = ulong(t) * 4ul * ulong(D) + ulong(d);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float hsum = comb[cbase + 0ul * 4ul + ulong(j)] * h0
            + comb[cbase + 1ul * 4ul + ulong(j)] * h1
            + comb[cbase + 2ul * 4ul + ulong(j)] * h2
            + comb[cbase + 3ul * 4ul + ulong(j)] * h3;
        const float pv =
            (j == 0 ? post0 : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
        h_out[obase + ulong(j) * ulong(D)] = bfloat16_t(pv * sv + hsum);
    }
}

// ---------------------------------------------------------------------------
// map_experts_to_slots: GPU-side expert-id -> slot mapping + miss tracking
// ---------------------------------------------------------------------------
// Grid: (ceil(R / 32), 1, 1), threadgroup: (32, 1, 1).
// Records every routed expert id into gate_log[layer_idx, i], maps it through
// expert_to_slot, and atomically records the minimum missing layer index.

kernel void map_experts_to_slots(
    const device uint* gate_idx [[buffer(0)]],
    const device uint* expert_to_slot [[buffer(1)]],
    device uint* out_slots [[buffer(2)]],
    device uint* gate_log [[buffer(3)]],
    device atomic_uint* miss_layer [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& E [[buffer(6)]],
    constant uint& layer_idx [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint i = gid.x * 32u + tid;
    if (i >= R) return;
    const uint e = gate_idx[i];
    gate_log[ulong(layer_idx) * ulong(R) + ulong(i)] = e;
    const uint slot = (e < E) ? expert_to_slot[e] : 0xFFFFFFFFu;
    if (slot == 0xFFFFFFFFu) {
        (void)atomic_fetch_min_explicit(
            miss_layer, layer_idx, memory_order_relaxed);
        out_slots[i] = 0u;
    } else {
        out_slots[i] = slot;
    }
}

// ---------------------------------------------------------------------------
// map_experts_to_slots_and_zero_tail: fused slot mapping + tail zeroing
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), threadgroup: (256, 1, 1). Same expert-id -> slot mapping,
// gate_log recording and atomic min miss_layer update as map_experts_to_slots.
// If this layer or an earlier layer missed (miss_layer != 0xFFFFFFFFu), zeroes
// the indirect dispatch argument triples for slots
// [slot_start, slot_start + slot_count) in the same kernel launch, replacing
// the separate spec_zero_indirect_tail launch + barrier on every offloaded
// speculative layer (all-hit steps perform no extra writes).

kernel void map_experts_to_slots_and_zero_tail(
    const device uint* gate_idx [[buffer(0)]],
    const device uint* expert_to_slot [[buffer(1)]],
    device uint* out_slots [[buffer(2)]],
    device uint* gate_log [[buffer(3)]],
    device atomic_uint* miss_layer [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& E [[buffer(6)]],
    constant uint& layer_idx [[buffer(7)]],
    device uint* indirect_args [[buffer(8)]],
    constant uint& slot_start [[buffer(9)]],
    constant uint& slot_count [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint nthreads = 256u;
    threadgroup atomic_uint tg_miss;
    if (tid == 0u) {
        atomic_store_explicit(&tg_miss, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < R; i += nthreads) {
        const uint e = gate_idx[i];
        gate_log[ulong(layer_idx) * ulong(R) + ulong(i)] = e;
        const uint slot = (e < E) ? expert_to_slot[e] : 0xFFFFFFFFu;
        if (slot == 0xFFFFFFFFu) {
            (void)atomic_fetch_min_explicit(
                miss_layer, layer_idx, memory_order_relaxed);
            out_slots[i] = 0u;
            atomic_store_explicit(&tg_miss, 1u, memory_order_relaxed);
        } else {
            out_slots[i] = slot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool missed =
        (atomic_load_explicit(&tg_miss, memory_order_relaxed) != 0u)
        || (atomic_load_explicit(miss_layer, memory_order_relaxed)
            != 0xFFFFFFFFu);
    if (!missed || slot_count == 0u) return;
    const ulong base = ulong(slot_start) * 3ul;
    const uint words = slot_count * 3u;
    for (uint j = tid; j < words; j += nthreads) {
        indirect_args[base + ulong(j)] = 0u;
    }
}

// ---------------------------------------------------------------------------
// group_routes_by_expert: deterministic route grouping by expert id
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), threadgroup: (64, 1, 1). Builds contiguous groups of routes
// sharing the same expert (at most 8 per group) entirely on the GPU with zero
// host synchronization. R <= 512 uses a parallel threadgroup-memory path
// across min(32, tg) lanes preserving exact first-occurrence group order and
// per-group route order; larger R falls back to the deterministic serial path.

kernel void group_routes_by_expert(
    const device uint* token_idx [[buffer(0)]],
    const device uint* expert_idx [[buffer(1)]],
    device uint* grp_expert [[buffer(2)]],
    device uint* grp_count [[buffer(3)]],
    device uint* grp_tokens [[buffer(4)]],
    device uint* grp_routes [[buffer(5)]],
    constant uint& R [[buffer(6)]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint nthreads = max(tg_size.x, 1u);
    threadgroup uint sh_expert[512];
    threadgroup uint sh_occ[512];
    threadgroup uint sh_start[512];
    threadgroup uint sh_group[512];
    threadgroup uint sh_gcount[512];
    threadgroup uint sh_num_groups;

    if (R > 512u) {
        if (tid != 0u) return;
        for (uint i = 0u; i < R; ++i) {
            grp_count[i] = 0u;
        }
        uint num_g = 0u;
        for (uint r = 0u; r < R; ++r) {
            const uint e = expert_idx[r];
            const uint tok = token_idx[r];
            uint found = 0xFFFFFFFFu;
            for (uint g = 0u; g < num_g; ++g) {
                if (grp_expert[g] == e && grp_count[g] < 8u) {
                    found = g;
                    break;
                }
            }
            if (found != 0xFFFFFFFFu) {
                const uint g = found;
                const uint q = grp_count[g];
                grp_tokens[g * 8u + q] = tok;
                grp_routes[g * 8u + q] = r;
                grp_count[g] = q + 1u;
            } else {
                const uint g = num_g++;
                grp_expert[g] = e;
                grp_count[g] = 1u;
                grp_tokens[g * 8u] = tok;
                grp_routes[g * 8u] = r;
            }
        }
        return;
    }

    for (uint i = tid; i < R; i += nthreads) {
        grp_count[i] = 0u;
    }
    for (uint r = tid; r < R; r += nthreads) {
        const uint e = expert_idx[r];
        uint occ = 0u;
        for (uint p = 0u; p < r; ++p) {
            if (expert_idx[p] == e) ++occ;
        }
        sh_expert[r] = e;
        sh_occ[r] = occ;
        sh_start[r] = ((occ & 7u) == 0u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < R; r += nthreads) {
        const uint e = sh_expert[r];
        const uint occ = sh_occ[r];
        const uint chunk_base = occ & ~7u;
        uint r0 = r;
        if (chunk_base != occ) {
            for (uint p = 0u; p < r; ++p) {
                if (sh_expert[p] == e && sh_occ[p] == chunk_base) {
                    r0 = p;
                    break;
                }
            }
        }
        uint gidx = 0u;
        for (uint p = 0u; p < r0; ++p) {
            gidx += sh_start[p];
        }
        sh_group[r] = gidx;
    }
    if (tid == 0u) {
        uint ng = 0u;
        for (uint p = 0u; p < R; ++p) {
            ng += sh_start[p];
        }
        sh_num_groups = ng;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < R; r += nthreads) {
        const uint g = sh_group[r];
        const uint q = sh_occ[r] & 7u;
        const ulong slot = ulong(g) * 8ul + ulong(q);
        grp_tokens[slot] = token_idx[r];
        grp_routes[slot] = r;
        if (q == 0u) {
            const uint e = sh_expert[r];
            const uint chunk = sh_occ[r] >> 3;
            uint cnt = 0u;
            for (uint p = 0u; p < R; ++p) {
                if (sh_expert[p] == e && (sh_occ[p] >> 3) == chunk) {
                    ++cnt;
                }
            }
            grp_expert[g] = e;
            grp_count[g] = cnt;
            sh_gcount[g] = cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_groups = sh_num_groups;
    for (uint g = tid; g < num_groups; g += nthreads) {
        const uint c = sh_gcount[g];
        for (uint q = c; q < 8u; ++q) {
            const ulong slot = ulong(g) * 8ul + ulong(q);
            grp_tokens[slot] = 0u;
            grp_routes[slot] = 0u;
        }
    }
}

// Assemble the T == 1 sliding-window KV buffer from the old cache rows and
// the newly appended KV row(s) in a single dispatch.
kernel void assemble_local_kv_bf16(
    const device bfloat16_t* old_kv [[buffer(0)]],
    const device bfloat16_t* new_kv [[buffer(1)]],
    device bfloat16_t* dst [[buffer(2)]],
    constant uint& old_elems [[buffer(3)]],
    constant uint& new_elems [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint idx = gid.x * tg_size.x + tid;
    if (idx >= old_elems + new_elems) return;
    dst[idx] = (idx < old_elems)
        ? old_kv[idx]
        : new_kv[idx - old_elems];
}

// ---------------------------------------------------------------------------
// local_attn_sink_bf16: causal sliding-window MQA attention with attn_sink
// ---------------------------------------------------------------------------
// Grid: (H, T, 1), threadgroup: (256, 1, 1) = 8 simdgroups per head (also
// compatible with smaller threadgroups via `simdgroups_per_threadgroup`).
// q: BF16 [T, H, D]; kv: BF16 [kv_len, D] (single shared head, K == V);
// sink: F32 [H]; out: BF16 [T, H, D].
// Query row t is at absolute position q_start_pos + t and attends to key rows
// j in [max(0, pos - window_size + 1), min(pos, kv_len - 1)].
// The 8 simdgroups each own a strided slice of the KV rows and produce a
// partial online-softmax state; the partials plus the sink entry are merged
// once in threadgroup memory. The sink contributes exp(sink - max) to the
// denominator but nothing to the value.
//
// D == 512 fast path: each lane owns 16 contiguous dims, so every KV row is
// read with two 16-byte coalesced `uint4` (bf16x8) loads per lane instead of
// 16 strided scalar loads. The merge uses a 4 KB `sh_acc[8][128]` buffer in
// four 4-dim rounds (4x lower threadgroup memory than the 16 KB fallback),
// and supports any simdgroup count <= 8.

kernel void local_attn_sink_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv [[buffer(1)]],
    const device float* sink [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& kv_len [[buffer(7)]],
    constant uint& window_size [[buffer(8)]],
    constant int& q_start_pos [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)T;
    const uint h = gid.x;
    const uint t = gid.y;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5; // D % 32 == 0, D <= 512 => <= 16
    const uint nsg = min(n_sg, 16u);
    const int pos = q_start_pos + int(t);
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(kv_len) - 1);

    const ulong qbase = (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
    float qv[16];
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = 0.0f;
        acc[i] = 0.0f;
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    if (fast) {
        const uint d0 = lane * 16u;
        v41_load_bf16x8(q + qbase + ulong(d0), qv);
        v41_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr = kv + ulong(j) * 512ul;
            float kvv[16];
            v41_load_bf16x8(kvr + d0, kvv);
            v41_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            v41_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, 16u);
        }
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr = kv + ulong(j) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float k = float(kvr[lane + 32u * i]);
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            v41_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
    }

    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_acc[16][128];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_acc[16];
    float corr_s[16];
    float inv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) corr_s[s] = 0.0f;

    if (sg == 0u) {
        const float sink_v = sink[h];
        float total_max = sink_v;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                total_max = max(total_max, sh_max[s]);
            }
        }
        float total_denom = metal::fast::exp(sink_v - total_max);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                total_denom += sh_denom[s] * corr_s[s];
            }
        }
        inv = 1.0f / total_denom;
    }

    const uint rounds = fast ? 4u : ((d_per_lane + 3u) >> 2);
    const uint nlim = fast ? 16u : d_per_lane;
    for (uint r = 0u; r < rounds; ++r) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = r * 4u + j;
            sh_acc[sg][lane * 4u + j] = (idx < nlim) ? acc[idx] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s < nsg) {
                    const float corr = corr_s[s];
                    if (corr != 0.0f) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint idx = r * 4u + j;
                            total_acc[idx] +=
                                sh_acc[s][lane * 4u + j] * corr;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        const ulong obase = qbase;
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[obase + ulong(d0 + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                out[obase + ulong(lane + 32u * i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// local_attn_sink_tree_bf16: lossless speculative-tree local attention
// ---------------------------------------------------------------------------
// Grid: (H, T, 1), threadgroup: (256, 1, 1) = 8 simdgroups per head.
// Same inputs and online-softmax / sink merge math as `local_attn_sink_bf16`,
// plus tree metadata for up to T <= 16 tree query rows:
//   tree_mask[q]: bit j is 1 iff tree node j is an ancestor of (or equal to)
//                 tree query row q.
//   tree_pos[q]:  logical sequence position of tree query row q.
//   kv_prefix_len: number of prefix KV rows at the start of `kv`
//                  (`kv_len == kv_prefix_len + T`).
//   kv_prefix_start_pos: logical position of prefix row `kv[0]`.
//
// Query tree node q attends to:
//   * prefix key k < kv_prefix_len iff
//       kv_prefix_start_pos + k in [tree_pos[q] - window_size + 1, tree_pos[q]]
//   * tree key j (buffer row kv_prefix_len + j) iff bit j is set in
//     tree_mask[q] and tree_pos[j] >= tree_pos[q] - window_size + 1.
//
// Visible keys are assigned to simdgroups in chronological sequence order
// (prefix rows ascending, then ancestor tree rows ascending) so every node's
// result is bit-identical to `local_attn_sink_bf16` run on its linear
// root-to-node branch.

kernel void local_attn_sink_tree_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv [[buffer(1)]],
    const device float* sink [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& kv_len [[buffer(7)]],
    constant uint& window_size [[buffer(8)]],
    constant int& q_start_pos [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    const device uint* tree_mask [[buffer(11)]],
    const device int* tree_pos [[buffer(12)]],
    constant uint& kv_prefix_len [[buffer(13)]],
    constant int& kv_prefix_start_pos [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)q_start_pos;
    const uint h = gid.x;
    const uint t = gid.y;
    if (t >= T) return;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5; // D % 32 == 0, D <= 512 => <= 16
    const uint nsg = min(n_sg, 16u);

    const int qpos = tree_pos[t];
    const int min_pos = qpos - int(window_size) + 1;
    // Visible prefix rows form a contiguous range [p_start, p_end].
    const int prefix_last = min(int(kv_prefix_len), int(kv_len)) - 1;
    const int p_start = max(0, min_pos - kv_prefix_start_pos);
    const int p_end = min(prefix_last, qpos - kv_prefix_start_pos);
    const int p_count = (p_end >= p_start) ? (p_end - p_start + 1) : 0;

    // Visible tree rows: ancestor-or-self bits that also satisfy the window.
    const uint n_tree = (kv_len > kv_prefix_len)
        ? min(min(kv_len - kv_prefix_len, T), 32u)
        : 0u;
    const uint tmask = tree_mask[t];
    uint vis_tree = 0u;
    for (uint j = 0u; j < n_tree; ++j) {
        if (((tmask >> j) & 1u) != 0u && tree_pos[j] >= min_pos) {
            vis_tree |= (1u << j);
        }
    }

    const ulong qbase = (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
    float qv[16];
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = 0.0f;
        acc[i] = 0.0f;
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    const uint d0 = lane * 16u;
    if (fast) {
        v41_load_bf16x8(q + qbase + ulong(d0), qv);
        v41_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
    }

    // Prefix rows: sequence ranks 0..p_count-1, so simdgroup `sg` owns keys
    // p_start + sg + m * nsg — exactly `local_attn_sink_bf16`'s stride.
    for (int k = p_start + int(sg); k <= p_end; k += int(nsg)) {
        v41_local_attn_key_row_update(
            kv + ulong(k) * ulong(D),
            fast, lane, d0, d_per_lane, qv, scale,
            &maxv, &denom, acc);
    }
    // Tree rows: continue the same visible-sequence rank after the prefix.
    uint orank = uint(p_count);
    for (uint j = 0u; j < n_tree; ++j) {
        if (((vis_tree >> j) & 1u) == 0u) continue;
        if ((orank % nsg) == sg) {
            v41_local_attn_key_row_update(
                kv + (ulong(kv_prefix_len) + ulong(j)) * ulong(D),
                fast, lane, d0, d_per_lane, qv, scale,
                &maxv, &denom, acc);
        }
        ++orank;
    }

    // Partial-state merge and sink handling are identical to
    // `local_attn_sink_bf16`.
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_acc[16][128];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_acc[16];
    float corr_s[16];
    float inv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) corr_s[s] = 0.0f;

    if (sg == 0u) {
        const float sink_v = sink[h];
        float total_max = sink_v;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                total_max = max(total_max, sh_max[s]);
            }
        }
        float total_denom = metal::fast::exp(sink_v - total_max);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                total_denom += sh_denom[s] * corr_s[s];
            }
        }
        inv = 1.0f / total_denom;
    }

    const uint rounds = fast ? 4u : ((d_per_lane + 3u) >> 2);
    const uint nlim = fast ? 16u : d_per_lane;
    for (uint r = 0u; r < rounds; ++r) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = r * 4u + j;
            sh_acc[sg][lane * 4u + j] = (idx < nlim) ? acc[idx] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s < nsg) {
                    const float corr = corr_s[s];
                    if (corr != 0.0f) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint idx = r * 4u + j;
                            total_acc[idx] +=
                                sh_acc[s][lane * 4u + j] * corr;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        const ulong obase = qbase;
        if (fast) {
            const uint d0o = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[obase + ulong(d0o + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                out[obase + ulong(lane + 32u * i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// local_attn_sink_rope_aq_bf16: fused T == 1 D == 512 local attention +
// inverse RoPE on the tail + act_quant_fp8_gs32. Grid: (H, 1, 1),
// threadgroup: (256, 1, 1) = 8 simdgroups. Bit-identical to
// local_attn_sink_bf16 -> rope_act_quant_bf16(inverse=true) for T == 1.
// ---------------------------------------------------------------------------

kernel void local_attn_sink_rope_aq_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv [[buffer(1)]],
    const device float* sink [[buffer(2)]],
    const device float* cos_t [[buffer(3)]],
    const device float* sin_t [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    device bfloat16_t* out_q [[buffer(6)]],
    device bfloat16_t* cache_out [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& kv_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant int& q_start_pos [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& RD [[buffer(13)]],
    constant uint& src_row [[buffer(14)]],
    constant uint& keep [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint h = gid.x;
    const uint nsg = min(n_sg, 8u);
    const int pos = q_start_pos;
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(kv_len) - 1);
    const ulong qbase = ulong(h) * 512ul;
    const uint d0 = lane * 16u;

    float qv[16];
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = 0.0f;
        acc[i] = 0.0f;
    }
    v41_load_bf16x8(q + qbase + ulong(d0), qv);
    v41_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);

    float maxv = -INFINITY;
    float denom = 0.0f;
    for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
        const device bfloat16_t* kvr = kv + ulong(j) * 512ul;
        float kvv[16];
        v41_load_bf16x8(kvr + d0, kvv);
        v41_load_bf16x8(kvr + d0 + 8u, kvv + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dot = fma(qv[i], kvv[i], dot);
        }
        v41_attn_online_update(dot, scale, &maxv, &denom, acc, kvv, 16u);
    }

    threadgroup float sh_max[8];
    threadgroup float sh_denom[8];
    threadgroup float sh_acc[8][128];
    threadgroup bfloat16_t sh_out[512];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_acc[16];
    float corr_s[8];
    float inv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) corr_s[s] = 0.0f;
    if (sg == 0u) {
        const float sink_v = sink[h];
        float total_max = sink_v;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                total_max = max(total_max, sh_max[s]);
            }
        }
        float total_denom = metal::fast::exp(sink_v - total_max);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s < nsg && sh_denom[s] > 0.0f) {
                corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                total_denom += sh_denom[s] * corr_s[s];
            }
        }
        inv = 1.0f / total_denom;
    }
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = r * 4u + j;
            sh_acc[sg][lane * 4u + j] = acc[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                if (s < nsg) {
                    const float corr = corr_s[s];
                    if (corr != 0.0f) {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint idx = r * 4u + j;
                            total_acc[idx] +=
                                sh_acc[s][lane * 4u + j] * corr;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const bfloat16_t b = bfloat16_t(total_acc[i] * inv);
            out[qbase + ulong(d0 + i)] = b;
            sh_out[d0 + i] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = sg; g < 16u; g += 8u) {
        const uint d = g * 32u + lane;
        float v = float(sh_out[d]);
        if (d >= 512u - RD) {
            const uint pair_start = d & ~1u;
            const uint p = pair_start >> 1;
            const uint rp = p - ((512u - RD) >> 1);
            const float cs = cos_t[rp];
            const float sn = -sin_t[rp];
            const float a = float(sh_out[pair_start]);
            const float b = float(sh_out[pair_start + 1u]);
            const float vr = ((d & 1u) == 0u)
                ? (a * cs - b * sn)
                : (a * sn + b * cs);
            v = float(bfloat16_t(vr));
        }
        const float qvv = v41_act_quant_group32(v);
        out_q[qbase + ulong(d)] = bfloat16_t(qvv);
    }

    // Update the sliding-window cache cooperatively across all head TGs.
    const uint tid = sg * 32u + lane;
    for (uint row = h; row < keep; row += H) {
        const device bfloat16_t* src =
            kv + ulong(src_row + row) * 512ul;
        device bfloat16_t* dst = cache_out + ulong(row) * 512ul;
        for (uint i = tid; i < 512u; i += 256u) {
            dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// spec_zero_indirect_tail: hardware-skip speculative dispatches after a miss
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), threadgroup: (256, 1, 1).
// When `spec_miss_layer` has been set by `map_experts_to_slots`, zero all
// indirect dispatch arguments in slots `[start_slot, total_slots)` so the GPU
// hardware skips every subsequent layer/head dispatch in this command buffer.
kernel void spec_zero_indirect_tail(
    device const uint* spec_miss_layer [[buffer(0)]],
    device uint* indirect_args         [[buffer(1)]],
    device const uint* total_slots     [[buffer(2)]],
    constant uint& start_slot          [[buffer(3)]],
    uint tid                           [[thread_position_in_grid]],
    uint nthreads                      [[threads_per_grid]])
{
    if (spec_miss_layer[0] == 0xFFFFFFFFu) {
        return;
    }
    uint total = total_slots[0];
    for (uint s = start_slot + tid; s < total; s += nthreads) {
        uint base = s * 3u;
        indirect_args[base + 0u] = 0u;
        indirect_args[base + 1u] = 0u;
        indirect_args[base + 2u] = 0u;
    }
}
