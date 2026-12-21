// NVIDIA Nemotron-3.5-Transcribe-30B-A4B-NVFP4 standalone MSL kernels.
//
// Compile directly with `device.compile_library(src, true)`; only
// <metal_stdlib> and <metal_simdgroup_matrix> are included so this compiles
// cleanly on Apple Silicon GPUs under both Metal 3.x and Metal 4.0.
//
// Quantization contracts (NVIDIA ModelOpt):
//   NVFP4 (group_size=16):
//     weight:         uint8 [N, K/2]   (low nibble = even k, high nibble = odd k)
//     weight_scale:   uint8 [N, K/16]  (FP8 E4M3FN)
//     weight_scale_2: float scalar (or [E] for stacked MoE experts)
//     W[n, k] = fp4_e2m1(nibble) * e4m3(scale[n, k/16]) * weight_scale_2
//   FP8 E4M3:
//     weight:         uint8 [N, K]     (FP8 E4M3FN)
//     weight_scale:   float scalar or [N] per-row (or [E] / [E, N] for MoE)
//     W[n, k] = e4m3(weight[n, k]) * weight_scale

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;
using bfloat16_t = bfloat;

// ---------------------------------------------------------------------------
// Exact scalar decoders & activations
// ---------------------------------------------------------------------------

// Exact IEEE FP8 E4M3FN decode:
//   sign = b >> 7, exp = (b >> 3) & 15, man = b & 7
//   exp == 0:           man / 8 * 2^-6  (= man * 2^-9)
//   exp == 15, man == 7: NaN
//   otherwise:          (1 + man / 8) * 2^(exp - 7)
inline float nm_fp8_e4m3_to_f32(uchar b) {
    const uint a = uint(b) & 127u;
    const uint exp = a >> 3;
    const uint man = a & 7u;
    const uint sign = uint(b & 128u) << 24;
    const uint normal = sign | ((exp + 120u) << 23) | (man << 20u);
    const uint bits = (a == 0x7Fu) ? (sign | 0x7FC00000u) : normal;
    const float sub = float(man) * 0.001953125f;
    const uint sub_bits = as_type<uint>(sub) | sign;
    return as_type<float>((exp == 0u) ? sub_bits : bits);
}

// Exact FP4 E2M1 16-entry LUT.
constant float NM_FP4_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float nm_fp4_e2m1_to_f32(uint nib) {
    return NM_FP4_LUT[nib & 0xFu];
}

inline float nm_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + metal::precise::exp(-x));
    }
    const float e = metal::precise::exp(x);
    return e / (1.0f + e);
}

inline float nm_silu(float x) {
    return x * nm_sigmoid(x);
}

// Overflow-free exact softplus(x) = max(x, 0) + log(1 + exp(-|x|)).
inline float nm_softplus(float x) {
    return max(x, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-abs(x)));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
inline float nm_erf(float x) {
    const float ax = abs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
           - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * metal::precise::exp(-ax * ax);
    return x < 0.0f ? -e : e;
}

inline float nm_gelu(float x) {
    return 0.5f * x * (1.0f + nm_erf(x * 0.7071067811865476f));
}

inline float nm_relu2(float x) {
    const float r = max(0.0f, x);
    return r * r;
}

// Dot product of 16 packed NVFP4 weights (8 bytes) and 16 BF16 activations,
// scaled by the group FP8 E4M3 block scale.
inline float nm_nvfp4_dot_group16(
    const device uchar* w_bytes,
    uchar scale_byte,
    const device bfloat16_t* x_ptr)
{
    const float sc = nm_fp8_e4m3_to_f32(scale_byte);
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint b = uint(w_bytes[j]);
        const float w0 = nm_fp4_e2m1_to_f32(b & 0xFu);
        const float w1 = nm_fp4_e2m1_to_f32(b >> 4u);
        acc = fma(w0, float(x_ptr[2u * j]), acc);
        acc = fma(w1, float(x_ptr[2u * j + 1u]), acc);
    }
    return acc * sc;
}

// ---------------------------------------------------------------------------
// 1. NVFP4 linear (GEMV for M == 1, TM=8 tiled GEMM for M > 1)
// ---------------------------------------------------------------------------

// Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1) = 4 simdgroups (1 per output row).
kernel void nvfp4_gemv_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& scale2 [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    if (n >= N || K == 0u || (K & 15u) != 0u) return;
    const uint num_groups = K >> 4;
    const ulong w_row = ulong(n) * ulong(K >> 1);
    const ulong s_row = ulong(n) * ulong(num_groups);
    float acc = 0.0f;
    for (uint g = lane; g < num_groups; g += 32u) {
        acc += nm_nvfp4_dot_group16(
            w + w_row + ulong(g) * 8ul,
            s[s_row + ulong(g)],
            x + ulong(g) * 16ul);
    }
    acc = simd_sum(acc) * scale2;
    if (lane == 0u) {
        y[n] = bfloat16_t(acc);
    }
}

// Grid: (ceil(N / 4), ceil(M / 8), 1), TG: (128, 1, 1) = 4 simdgroups.
// Each lane decodes 16 NVFP4 weights once and reuses them across up to 8 rows.
kernel void nvfp4_linear_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant float& scale2 [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint m0 = gid.y * 8u;
    if (n >= N || m0 >= M || K == 0u || (K & 15u) != 0u) return;
    const uint m_cnt = min(8u, M - m0);
    const uint num_groups = K >> 4;
    const ulong w_row = ulong(n) * ulong(K >> 1);
    const ulong s_row = ulong(n) * ulong(num_groups);

    float acc[8];
    #pragma unroll
    for (uint tm = 0u; tm < 8u; ++tm) acc[tm] = 0.0f;

    for (uint g = lane; g < num_groups; g += 32u) {
        const float sc = nm_fp8_e4m3_to_f32(s[s_row + ulong(g)]);
        const device uchar* wp = w + w_row + ulong(g) * 8ul;
        float wd[16];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint b = uint(wp[j]);
            wd[2u * j] = nm_fp4_e2m1_to_f32(b & 0xFu) * sc;
            wd[2u * j + 1u] = nm_fp4_e2m1_to_f32(b >> 4u) * sc;
        }
        const uint k_base = g * 16u;
        for (uint tm = 0u; tm < m_cnt; ++tm) {
            const device bfloat16_t* xp = x + ulong(m0 + tm) * ulong(K) + ulong(k_base);
            float partial = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                partial = fma(wd[j], float(xp[j]), partial);
            }
            acc[tm] += partial;
        }
    }

    for (uint tm = 0u; tm < m_cnt; ++tm) {
        const float sum = simd_sum(acc[tm]) * scale2;
        if (lane == 0u) {
            y[ulong(m0 + tm) * ulong(N) + ulong(n)] = bfloat16_t(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. NVFP4 SwitchMoE: fused up_proj + ReLU^2, and down_proj + weighted combine
// ---------------------------------------------------------------------------

// W_up: [E, N_inter, K/2], S_up: [E, N_inter, K/16], S2_up: [E] f32,
// X: [M, K], expert_ids: [M, top_k] u32 -> H: [M, top_k, N_inter] bf16.
// Grid: (ceil(N_inter / 4), M * top_k, 1), TG: (128, 1, 1).
kernel void nvfp4_moe_up_relu2_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w_up [[buffer(1)]],
    const device uchar* s_up [[buffer(2)]],
    const device float* s2_up [[buffer(3)]],
    const device uint* expert_ids [[buffer(4)]],
    device bfloat16_t* h [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& N_inter [[buffer(8)]],
    constant uint& K [[buffer(9)]],
    constant uint& top_k [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint pair = gid.y;
    if (n >= N_inter || pair >= M * top_k || K == 0u || (K & 15u) != 0u) return;
    const uint e = expert_ids[pair];
    if (e >= E) {
        if (lane == 0u) h[ulong(pair) * ulong(N_inter) + ulong(n)] = bfloat16_t(0.0f);
        return;
    }
    const uint m = pair / top_k;
    const uint num_groups = K >> 4;
    const uint k_half = K >> 1;
    const ulong w_row = (ulong(e) * ulong(N_inter) + ulong(n)) * ulong(k_half);
    const ulong s_row = (ulong(e) * ulong(N_inter) + ulong(n)) * ulong(num_groups);
    const device bfloat16_t* x_row = x + ulong(m) * ulong(K);

    float acc = 0.0f;
    for (uint g = lane; g < num_groups; g += 32u) {
        acc += nm_nvfp4_dot_group16(
            w_up + w_row + ulong(g) * 8ul,
            s_up[s_row + ulong(g)],
            x_row + ulong(g) * 16ul);
    }
    const float v = simd_sum(acc) * s2_up[e];
    if (lane == 0u) {
        h[ulong(pair) * ulong(N_inter) + ulong(n)] = bfloat16_t(nm_relu2(v));
    }
}

// W_dn: [E, K_out, N_inter/2], S_dn: [E, K_out, N_inter/16], S2_dn: [E] f32,
// H: [M, top_k, N_inter], expert_ids: [M, top_k] u32,
// expert_weights: [M, top_k] f32 -> Y: [M, K_out] bf16 (FP32 weighted sum).
// Grid: (ceil(K_out / 4), M, 1), TG: (128, 1, 1).
kernel void nvfp4_moe_down_combine_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device uchar* w_dn [[buffer(1)]],
    const device uchar* s_dn [[buffer(2)]],
    const device float* s2_dn [[buffer(3)]],
    const device uint* expert_ids [[buffer(4)]],
    const device float* expert_weights [[buffer(5)]],
    device bfloat16_t* y [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& E [[buffer(8)]],
    constant uint& K_out [[buffer(9)]],
    constant uint& N_inter [[buffer(10)]],
    constant uint& top_k [[buffer(11)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint o = gid.x * 4u + sg;
    const uint m = gid.y;
    if (o >= K_out || m >= M || N_inter == 0u || (N_inter & 15u) != 0u) return;
    const uint num_groups = N_inter >> 4;
    const uint inter_half = N_inter >> 1;

    float total = 0.0f;
    for (uint slot = 0u; slot < top_k; ++slot) {
        const uint pair = m * top_k + slot;
        const uint e = expert_ids[pair];
        if (e >= E) continue;
        const float ew = expert_weights[pair] * s2_dn[e];
        const ulong w_row = (ulong(e) * ulong(K_out) + ulong(o)) * ulong(inter_half);
        const ulong s_row = (ulong(e) * ulong(K_out) + ulong(o)) * ulong(num_groups);
        const device bfloat16_t* h_row = h + ulong(pair) * ulong(N_inter);

        float local_acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            local_acc += nm_nvfp4_dot_group16(
                w_dn + w_row + ulong(g) * 8ul,
                s_dn[s_row + ulong(g)],
                h_row + ulong(g) * 16ul);
        }
        total = fma(local_acc, ew, total);
    }
    const float out_val = simd_sum(total);
    if (lane == 0u) {
        y[ulong(m) * ulong(K_out) + ulong(o)] = bfloat16_t(out_val);
    }
}

// ---------------------------------------------------------------------------
// 3. ModelOpt FP8 E4M3 linear & SwitchMoE
//    scale_mode: 0 = buffer scale[0], 1 = per-row buffer scale[n],
//                2 = constant scalar_scale (buffer scale unused).
// ---------------------------------------------------------------------------

// Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1).
kernel void fp8_gemv_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    const device bfloat16_t* bias [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    constant float& scalar_scale [[buffer(8)]],
    constant uint& scale_mode [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    if (n >= N || K == 0u) return;
    const ulong w_row = ulong(n) * ulong(K);
    float acc = 0.0f;
    const uint k_vec = K & ~3u;
    for (uint k = lane * 4u; k < k_vec; k += 128u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc = fma(nm_fp8_e4m3_to_f32(w[w_row + ulong(k + j)]),
                      float(x[k + j]), acc);
        }
    }
    for (uint k = k_vec + lane; k < K; k += 32u) {
        acc = fma(nm_fp8_e4m3_to_f32(w[w_row + ulong(k)]), float(x[k]), acc);
    }
    const float sc = (scale_mode == 2u) ? scalar_scale
                   : (scale_mode == 1u) ? scale[n]
                   : scale[0];
    float out_val = simd_sum(acc) * sc;
    if (has_bias != 0u) out_val += float(bias[n]);
    if (lane == 0u) {
        y[n] = bfloat16_t(out_val);
    }
}

// Grid: (ceil(N / 4), ceil(M / 8), 1), TG: (128, 1, 1).
kernel void fp8_linear_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    const device bfloat16_t* bias [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    constant float& scalar_scale [[buffer(9)]],
    constant uint& scale_mode [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint m0 = gid.y * 8u;
    if (n >= N || m0 >= M || K == 0u) return;
    const uint m_cnt = min(8u, M - m0);
    const ulong w_row = ulong(n) * ulong(K);

    float acc[8];
    #pragma unroll
    for (uint tm = 0u; tm < 8u; ++tm) acc[tm] = 0.0f;

    const uint k_vec = K & ~3u;
    for (uint k = lane * 4u; k < k_vec; k += 128u) {
        float w0 = nm_fp8_e4m3_to_f32(w[w_row + ulong(k)]);
        float w1 = nm_fp8_e4m3_to_f32(w[w_row + ulong(k + 1u)]);
        float w2 = nm_fp8_e4m3_to_f32(w[w_row + ulong(k + 2u)]);
        float w3 = nm_fp8_e4m3_to_f32(w[w_row + ulong(k + 3u)]);
        for (uint tm = 0u; tm < m_cnt; ++tm) {
            const device bfloat16_t* xp = x + ulong(m0 + tm) * ulong(K) + ulong(k);
            acc[tm] = fma(w0, float(xp[0]), acc[tm]);
            acc[tm] = fma(w1, float(xp[1]), acc[tm]);
            acc[tm] = fma(w2, float(xp[2]), acc[tm]);
            acc[tm] = fma(w3, float(xp[3]), acc[tm]);
        }
    }
    for (uint k = k_vec + lane; k < K; k += 32u) {
        const float wv = nm_fp8_e4m3_to_f32(w[w_row + ulong(k)]);
        for (uint tm = 0u; tm < m_cnt; ++tm) {
            acc[tm] = fma(wv, float(x[ulong(m0 + tm) * ulong(K) + ulong(k)]), acc[tm]);
        }
    }

    const float sc = (scale_mode == 2u) ? scalar_scale
                   : (scale_mode == 1u) ? scale[n]
                   : scale[0];
    const float b = (has_bias != 0u) ? float(bias[n]) : 0.0f;
    for (uint tm = 0u; tm < m_cnt; ++tm) {
        const float out_val = simd_sum(acc[tm]) * sc + b;
        if (lane == 0u) {
            y[ulong(m0 + tm) * ulong(N) + ulong(n)] = bfloat16_t(out_val);
        }
    }
}

// FP8 SwitchMoE up_proj + ReLU^2 (scale_mode: 0 = [E], 1 = [E, N_inter]).
// Grid: (ceil(N_inter / 4), M * top_k, 1), TG: (128, 1, 1).
kernel void fp8_moe_up_relu2_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uchar* w_up [[buffer(1)]],
    const device float* s_up [[buffer(2)]],
    const device bfloat16_t* bias_up [[buffer(3)]],
    const device uint* expert_ids [[buffer(4)]],
    device bfloat16_t* h [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& N_inter [[buffer(8)]],
    constant uint& K [[buffer(9)]],
    constant uint& top_k [[buffer(10)]],
    constant uint& scale_mode [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint pair = gid.y;
    if (n >= N_inter || pair >= M * top_k || K == 0u) return;
    const uint e = expert_ids[pair];
    if (e >= E) {
        if (lane == 0u) h[ulong(pair) * ulong(N_inter) + ulong(n)] = bfloat16_t(0.0f);
        return;
    }
    const uint m = pair / top_k;
    const ulong w_row = (ulong(e) * ulong(N_inter) + ulong(n)) * ulong(K);
    const device bfloat16_t* x_row = x + ulong(m) * ulong(K);
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) {
        acc = fma(nm_fp8_e4m3_to_f32(w_up[w_row + ulong(k)]),
                  float(x_row[k]), acc);
    }
    const float sc = (scale_mode == 1u)
        ? s_up[ulong(e) * ulong(N_inter) + ulong(n)]
        : s_up[e];
    float v = simd_sum(acc) * sc;
    if (has_bias != 0u) {
        v += float(bias_up[ulong(e) * ulong(N_inter) + ulong(n)]);
    }
    if (lane == 0u) {
        h[ulong(pair) * ulong(N_inter) + ulong(n)] = bfloat16_t(nm_relu2(v));
    }
}

// FP8 SwitchMoE down_proj + weighted combine (scale_mode: 0 = [E], 1 = [E, K_out]).
// Grid: (ceil(K_out / 4), M, 1), TG: (128, 1, 1).
kernel void fp8_moe_down_combine_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device uchar* w_dn [[buffer(1)]],
    const device float* s_dn [[buffer(2)]],
    const device bfloat16_t* bias_dn [[buffer(3)]],
    const device uint* expert_ids [[buffer(4)]],
    const device float* expert_weights [[buffer(5)]],
    device bfloat16_t* y [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& E [[buffer(8)]],
    constant uint& K_out [[buffer(9)]],
    constant uint& N_inter [[buffer(10)]],
    constant uint& top_k [[buffer(11)]],
    constant uint& scale_mode [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint o = gid.x * 4u + sg;
    const uint m = gid.y;
    if (o >= K_out || m >= M || N_inter == 0u) return;

    float total = 0.0f;
    for (uint slot = 0u; slot < top_k; ++slot) {
        const uint pair = m * top_k + slot;
        const uint e = expert_ids[pair];
        if (e >= E) continue;
        const float ew = expert_weights[pair];
        const float sc = (scale_mode == 1u)
            ? s_dn[ulong(e) * ulong(K_out) + ulong(o)]
            : s_dn[e];
        const ulong w_row = (ulong(e) * ulong(K_out) + ulong(o)) * ulong(N_inter);
        const device bfloat16_t* h_row = h + ulong(pair) * ulong(N_inter);

        float local_acc = 0.0f;
        for (uint k = lane; k < N_inter; k += 32u) {
            local_acc = fma(nm_fp8_e4m3_to_f32(w_dn[w_row + ulong(k)]),
                            float(h_row[k]), local_acc);
        }
        float val = local_acc * sc;
        if (has_bias != 0u && lane == 0u) {
            val += float(bias_dn[ulong(e) * ulong(K_out) + ulong(o)]);
        }
        total = fma(val, ew, total);
    }
    const float out_val = simd_sum(total);
    if (lane == 0u) {
        y[ulong(m) * ulong(K_out) + ulong(o)] = bfloat16_t(out_val);
    }
}

// ---------------------------------------------------------------------------
// 4. Dense BF16 & F32 linear with optional bias
// ---------------------------------------------------------------------------

// Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1). Fast decode GEMV (e.g. lm_head).
kernel void bf16_gemv_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* bias [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    if (n >= N || K == 0u) return;
    const ulong w_row = ulong(n) * ulong(K);
    float acc = 0.0f;
    if ((K & 7u) == 0u) {
        const uint k8 = K >> 3;
        const device uint4* wp = reinterpret_cast<const device uint4*>(w + w_row);
        const device uint4* xp = reinterpret_cast<const device uint4*>(x);
        for (uint g = lane; g < k8; g += 32u) {
            const uint4 wv = wp[g];
            const uint4 xv = xp[g];
            const uint ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint xx[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float w0 = as_type<float>((ww[i] & 0xFFFFu) << 16);
                const float w1 = as_type<float>(ww[i] & 0xFFFF0000u);
                const float x0 = as_type<float>((xx[i] & 0xFFFFu) << 16);
                const float x1 = as_type<float>(xx[i] & 0xFFFF0000u);
                acc = fma(w0, x0, acc);
                acc = fma(w1, x1, acc);
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            acc = fma(float(w[w_row + ulong(k)]), float(x[k]), acc);
        }
    }
    float out_val = simd_sum(acc);
    if (has_bias != 0u) out_val += float(bias[n]);
    if (lane == 0u) {
        y[n] = bfloat16_t(out_val);
    }
}

// Grid: (ceil(N / 4), ceil(M / 8), 1), TG: (128, 1, 1). Good for M = 2..8.
kernel void bf16_linear_small_m_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* bias [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint m0 = gid.y * 8u;
    if (n >= N || m0 >= M || K == 0u) return;
    const uint m_cnt = min(8u, M - m0);
    const ulong w_row = ulong(n) * ulong(K);
    float acc[8];
    #pragma unroll
    for (uint tm = 0u; tm < 8u; ++tm) acc[tm] = 0.0f;

    for (uint k = lane; k < K; k += 32u) {
        const float wv = float(w[w_row + ulong(k)]);
        for (uint tm = 0u; tm < m_cnt; ++tm) {
            acc[tm] = fma(wv, float(x[ulong(m0 + tm) * ulong(K) + ulong(k)]), acc[tm]);
        }
    }
    const float b = (has_bias != 0u) ? float(bias[n]) : 0.0f;
    for (uint tm = 0u; tm < m_cnt; ++tm) {
        const float out_val = simd_sum(acc[tm]) + b;
        if (lane == 0u) {
            y[ulong(m0 + tm) * ulong(N) + ulong(n)] = bfloat16_t(out_val);
        }
    }
}

// 32x32x64 simdgroup_matrix<bfloat, 8, 8> GEMM for M > 8 (matches vision.metal).
// Grid: (ceil(N / 32), ceil(M / 32), 1), TG: (128, 1, 1).
constant constexpr uint NM_GEMM_BM = 32u;
constant constexpr uint NM_GEMM_BN = 32u;
constant constexpr uint NM_GEMM_BK = 64u;
constant constexpr uint NM_GEMM_SA_STRIDE = 72u;
constant constexpr uint NM_GEMM_SB_STRIDE = 72u;
constant constexpr uint NM_GEMM_SC_STRIDE = 36u;

kernel void bf16_linear_gemm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* bias [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (M == 0u || N == 0u || K == 0u) return;
    const uint m0 = gid.y * NM_GEMM_BM;
    const uint n0 = gid.x * NM_GEMM_BN;
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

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
    for (uint k0 = 0u; k0 < K; k0 += NM_GEMM_BK) {
        const bool full_k = (k0 + NM_GEMM_BK <= K);
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * 128u;
            const uint r = chunk >> 3;
            const uint c8 = (chunk & 7u) * 8u;
            const uint gr = m0 + r;
            if (gr < M) {
                if (full_k && k_vec_aligned) {
                    *reinterpret_cast<threadgroup uint4*>(
                        sA + r * NM_GEMM_SA_STRIDE + c8) =
                        *reinterpret_cast<const device uint4*>(
                            x + ulong(gr) * ulong(K) + ulong(k0 + c8));
                } else {
                    #pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sA[r * NM_GEMM_SA_STRIDE + c8 + t] =
                            (gk < K) ? x[ulong(gr) * ulong(K) + ulong(gk)] : bfloat(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sA[r * NM_GEMM_SA_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }
        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * 128u;
            const uint r = chunk >> 3;
            const uint c8 = (chunk & 7u) * 8u;
            const uint gr = n0 + r;
            if (gr < N) {
                if (full_k && k_vec_aligned) {
                    *reinterpret_cast<threadgroup uint4*>(
                        sB + r * NM_GEMM_SB_STRIDE + c8) =
                        *reinterpret_cast<const device uint4*>(
                            w + ulong(gr) * ulong(K) + ulong(k0 + c8));
                } else {
                    #pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sB[r * NM_GEMM_SB_STRIDE + c8 + t] =
                            (gk < K) ? w[ulong(gr) * ulong(K) + ulong(gk)] : bfloat(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sB[r * NM_GEMM_SB_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < NM_GEMM_BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_row + 0u) * NM_GEMM_SA_STRIDE + kk,
                           NM_GEMM_SA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a1, sA + (sg_row + 8u) * NM_GEMM_SA_STRIDE + kk,
                           NM_GEMM_SA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(b0, sB + (sg_col + 0u) * NM_GEMM_SB_STRIDE + kk,
                           NM_GEMM_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_col + 8u) * NM_GEMM_SB_STRIDE + kk,
                           NM_GEMM_SB_STRIDE, ulong2(0, 0), true);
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
                sC + (sg_row + uint(i) * 8u) * NM_GEMM_SC_STRIDE + (sg_col + uint(j) * 8u),
                NM_GEMM_SC_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint it = 0u; it < 8u; ++it) {
        const uint idx = tid + it * 128u;
        const uint r = idx / NM_GEMM_BN;
        const uint c = idx % NM_GEMM_BN;
        const uint gr = m0 + r;
        const uint gc = n0 + c;
        if (gr < M && gc < N) {
            float v = sC[r * NM_GEMM_SC_STRIDE + c];
            if (has_bias != 0u) v += float(bias[gc]);
            y[ulong(gr) * ulong(N) + ulong(gc)] = bfloat16_t(v);
        }
    }
}

// Grid: (ceil(N / 4), ceil(M / 8), 1), TG: (128, 1, 1).
kernel void f32_linear_f32(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 4u + sg;
    const uint m0 = gid.y * 8u;
    if (n >= N || m0 >= M || K == 0u) return;
    const uint m_cnt = min(8u, M - m0);
    const ulong w_row = ulong(n) * ulong(K);

    float acc[8];
    #pragma unroll
    for (uint tm = 0u; tm < 8u; ++tm) acc[tm] = 0.0f;

    if ((K & 3u) == 0u) {
        const uint k4 = K >> 2;
        const device float4* wp = reinterpret_cast<const device float4*>(w + w_row);
        for (uint g = lane; g < k4; g += 32u) {
            const float4 wv = wp[g];
            for (uint tm = 0u; tm < m_cnt; ++tm) {
                const device float4* xp = reinterpret_cast<const device float4*>(
                    x + ulong(m0 + tm) * ulong(K)) + g;
                const float4 xv = *xp;
                acc[tm] += dot(wv, xv);
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float wv = w[w_row + ulong(k)];
            for (uint tm = 0u; tm < m_cnt; ++tm) {
                acc[tm] = fma(wv, x[ulong(m0 + tm) * ulong(K) + ulong(k)], acc[tm]);
            }
        }
    }

    const float b = (has_bias != 0u) ? bias[n] : 0.0f;
    for (uint tm = 0u; tm < m_cnt; ++tm) {
        const float out_val = simd_sum(acc[tm]) + b;
        if (lane == 0u) {
            y[ulong(m0 + tm) * ulong(N) + ulong(n)] = out_val;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Mamba-2 SSM kernels (causal depthwise conv1d+SiLU, FP32 scan, GatedRMSNorm)
// ---------------------------------------------------------------------------

// Causal depthwise Conv1d + SiLU with optional history save for MTP rollback.
//   input:          bf16 [T, in_stride], slice at col [in_offset .. in_offset + conv_dim]
//   conv_state_in:  bf16 [K_conv - 1, conv_dim]
//   weight:         bf16 [conv_dim, K_conv]
//   bias:           bf16 [conv_dim] (optional)
//   conv_out:       bf16 [T, conv_dim]
//   conv_state_out: bf16 [K_conv - 1, conv_dim] (safe to alias conv_state_in)
//   conv_history:   bf16 [K_conv - 1 + T, conv_dim] (written if save_history != 0)
// Requires 1 <= K_conv <= 8. Grid: (ceil(conv_dim / 256), 1, 1), TG: (256, 1, 1).
kernel void mamba_conv1d_silu_bf16(
    const device bfloat16_t* input [[buffer(0)]],
    const device bfloat16_t* conv_state_in [[buffer(1)]],
    const device bfloat16_t* weight [[buffer(2)]],
    const device bfloat16_t* bias [[buffer(3)]],
    device bfloat16_t* conv_out [[buffer(4)]],
    device bfloat16_t* conv_state_out [[buffer(5)]],
    device bfloat16_t* conv_history [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    constant uint& conv_dim [[buffer(8)]],
    constant uint& K_conv [[buffer(9)]],
    constant uint& in_stride [[buffer(10)]],
    constant uint& in_offset [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    constant uint& save_history [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint c = gid.x * 256u + tid;
    if (c >= conv_dim || K_conv == 0u || K_conv > 8u) return;
    const uint state_len = K_conv - 1u;

    float w[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        w[k] = (k < K_conv) ? float(weight[ulong(c) * ulong(K_conv) + ulong(k)]) : 0.0f;
    }
    const float b = (has_bias != 0u) ? float(bias[c]) : 0.0f;

    bfloat16_t win[8];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < state_len) {
            const bfloat16_t v = conv_state_in[ulong(s) * ulong(conv_dim) + ulong(c)];
            win[s] = v;
            if (save_history != 0u) {
                conv_history[ulong(s) * ulong(conv_dim) + ulong(c)] = v;
            }
        } else {
            win[s] = bfloat16_t(0.0f);
        }
    }

    for (uint t = 0u; t < T; ++t) {
        const bfloat16_t cur =
            input[ulong(t) * ulong(in_stride) + ulong(in_offset) + ulong(c)];
        win[state_len] = cur;
        if (save_history != 0u) {
            conv_history[ulong(state_len + t) * ulong(conv_dim) + ulong(c)] = cur;
        }
        float acc = b;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (k < K_conv) acc = fma(float(win[k]), w[k], acc);
        }
        conv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = bfloat16_t(nm_silu(acc));
        for (uint s = 0u; s < state_len; ++s) {
            win[s] = win[s + 1u];
        }
    }

    for (uint s = 0u; s < state_len; ++s) {
        conv_state_out[ulong(s) * ulong(conv_dim) + ulong(c)] = win[s];
    }
}

// Copies conv_history[keep .. keep + state_len] -> conv_state_out[0 .. state_len].
// Grid: (ceil(state_len * conv_dim / 256), 1, 1), TG: (256, 1, 1).
kernel void mamba_conv_rollback_bf16(
    const device bfloat16_t* conv_history [[buffer(0)]],
    device bfloat16_t* conv_state_out [[buffer(1)]],
    constant uint& keep [[buffer(2)]],
    constant uint& state_len [[buffer(3)]],
    constant uint& conv_dim [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    const ulong total = ulong(state_len) * ulong(conv_dim);
    if (idx >= total) return;
    conv_state_out[idx] = conv_history[ulong(keep) * ulong(conv_dim) + idx];
}

// Exact FP32 Mamba-2 recurrent scan matching mlx_audio/lm/models/ssm.py.
// Supports both packed conv_out/in_proj_out (via strides/offsets) and split tensors.
// Safe to alias state_out == state_in. Requires Ds % 32 == 0 and Ds <= 256.
// Grid: (1, ceil(Dh / 8), H), TG: (32, 8, 1).
struct MambaScanParams {
    uint T;
    uint H;
    uint Dh;
    uint Ng;
    uint Ds;
    uint x_stride;
    uint x_offset;
    uint b_stride;
    uint b_offset;
    uint c_stride;
    uint c_offset;
    uint dt_stride;
    uint dt_offset;
    uint has_state_in;
    float time_step_min;
    float time_step_max;
};

kernel void mamba_ssm_scan_f32(
    const device bfloat16_t* x_buf [[buffer(0)]],
    const device bfloat16_t* b_buf [[buffer(1)]],
    const device bfloat16_t* c_buf [[buffer(2)]],
    const device bfloat16_t* dt_buf [[buffer(3)]],
    const device float* A_log [[buffer(4)]],
    const device float* D [[buffer(5)]],
    const device float* dt_bias [[buffer(6)]],
    const device float* state_in [[buffer(7)]],
    device bfloat16_t* y_out [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    constant MambaScanParams& p [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]])
{
    const uint lane = tid_in_tg.x;
    const uint d_idx = tg_pos.y * 8u + tid_in_tg.y;
    const uint head = tg_pos.z;
    if (head >= p.H || d_idx >= p.Dh || p.Ng == 0u || p.Ds == 0u ||
        (p.Ds & 31u) != 0u || p.Ds > 256u) {
        return;
    }
    const uint heads_per_group = p.H / p.Ng;
    const uint group = head / heads_per_group;
    const uint n_per_t = p.Ds >> 5;
    const ulong st_base = (ulong(head) * ulong(p.Dh) + ulong(d_idx)) * ulong(p.Ds);

    float local_state[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        if (i < n_per_t) {
            const uint s = lane + i * 32u;
            local_state[i] = (p.has_state_in != 0u) ? state_in[st_base + ulong(s)] : 0.0f;
        } else {
            local_state[i] = 0.0f;
        }
    }

    const float neg_A = -metal::precise::exp(A_log[head]);
    const float dt_b = dt_bias[head];
    const float d_skip = D[head];
    const uint inter_dim = p.H * p.Dh;

    for (uint t = 0u; t < p.T; ++t) {
        const float dt_raw =
            float(dt_buf[ulong(t) * ulong(p.dt_stride) + ulong(p.dt_offset) + ulong(head)]) + dt_b;
        const float dt_val = fmin(fmax(nm_softplus(dt_raw), p.time_step_min), p.time_step_max);
        const float dA = metal::precise::exp(neg_A * dt_val);

        const float x_val = float(x_buf[
            ulong(t) * ulong(p.x_stride) + ulong(p.x_offset) +
            ulong(head) * ulong(p.Dh) + ulong(d_idx)]);
        const float input_scale = x_val * dt_val;
        const device bfloat16_t* bp = b_buf + ulong(t) * ulong(p.b_stride) +
            ulong(p.b_offset) + ulong(group) * ulong(p.Ds);
        const device bfloat16_t* cp = c_buf + ulong(t) * ulong(p.c_stride) +
            ulong(p.c_offset) + ulong(group) * ulong(p.Ds);

        float acc = 0.0f;
        for (uint i = 0u; i < n_per_t; ++i) {
            const uint s = lane + i * 32u;
            const float next = fma(dA, local_state[i], input_scale * float(bp[s]));
            local_state[i] = next;
            acc = fma(next, float(cp[s]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            y_out[ulong(t) * ulong(inter_dim) + ulong(head) * ulong(p.Dh) + ulong(d_idx)] =
                bfloat16_t(fma(x_val, d_skip, acc));
        }
    }

    for (uint i = 0u; i < n_per_t; ++i) {
        const uint s = lane + i * 32u;
        state_out[st_base + ulong(s)] = local_state[i];
    }
}

// Exact NeMo GatedRMSNorm:
//   z = x_f32 * silu(gate_f32)
//   grouped RMSNorm per group_size with eps, then multiply by weight_bf16.
// Grid: (width / group_size, T, 1), TG: (256, 1, 1).
kernel void mamba_gated_rms_norm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* gate [[buffer(1)]],
    const device bfloat16_t* weight [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    constant uint& gate_stride [[buffer(7)]],
    constant uint& gate_offset [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint g = gid.x;
    const uint t = gid.y;
    if (t >= T || group_size == 0u || (width % group_size) != 0u) return;
    const uint col_base = g * group_size;
    if (col_base >= width) return;

    const ulong x_base = ulong(t) * ulong(width) + ulong(col_base);
    const ulong g_base = ulong(t) * ulong(gate_stride) + ulong(gate_offset) + ulong(col_base);

    float sumsq = 0.0f;
    for (uint i = tid; i < group_size; i += 256u) {
        const float v = float(x[x_base + ulong(i)]) * nm_silu(float(gate[g_base + ulong(i)]));
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    threadgroup float partials[8];
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv_rms_shared;
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        inv_rms_shared = 1.0f / metal::precise::sqrt(total / float(group_size) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;
    for (uint i = tid; i < group_size; i += 256u) {
        const float v = float(x[x_base + ulong(i)]) * nm_silu(float(gate[g_base + ulong(i)]));
        y[x_base + ulong(i)] = bfloat16_t(v * inv_rms * float(weight[col_base + i]));
    }
}

// ---------------------------------------------------------------------------
// 6. Norms, elementwise ops, embedding lookup, concat, argmax
// ---------------------------------------------------------------------------

// Grid: (M, 1, 1), TG: (256, 1, 1).
kernel void nemotron_rmsnorm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= M || D == 0u) return;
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
    threadgroup float inv_rms_shared;
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        inv_rms_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = inv_rms_shared;
    for (uint d = tid; d < D; d += 256u) {
        y[base + ulong(d)] = bfloat16_t(float(x[base + ulong(d)]) * inv_rms * float(w[d]));
    }
}

// Grid: (M, 1, 1), TG: (256, 1, 1). Two-pass FP32 mean/variance.
kernel void nemotron_layernorm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* b [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= M || D == 0u) return;
    const ulong base = ulong(row) * ulong(D);
    threadgroup float partials[8];
    threadgroup float mean_shared;
    threadgroup float inv_std_shared;

    float sum = 0.0f;
    for (uint d = tid; d < D; d += 256u) sum += float(x[base + ulong(d)]);
    sum = simd_sum(sum);
    if (lane == 0u) partials[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        mean_shared = total / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = mean_shared;

    float var = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float diff = float(x[base + ulong(d)]) - mean;
        var = fma(diff, diff, var);
    }
    var = simd_sum(var);
    if (lane == 0u) partials[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        inv_std_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = inv_std_shared;

    for (uint d = tid; d < D; d += 256u) {
        float out = (float(x[base + ulong(d)]) - mean) * inv_std * float(w[d]);
        if (has_bias != 0u) out += float(b[d]);
        y[base + ulong(d)] = bfloat16_t(out);
    }
}

// Grid: (M, 1, 1), TG: (256, 1, 1). Two-pass FP32 mean/variance.
kernel void nemotron_layernorm_f32(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= M || D == 0u) return;
    const ulong base = ulong(row) * ulong(D);
    threadgroup float partials[8];
    threadgroup float mean_shared;
    threadgroup float inv_std_shared;

    float sum = 0.0f;
    for (uint d = tid; d < D; d += 256u) sum += x[base + ulong(d)];
    sum = simd_sum(sum);
    if (lane == 0u) partials[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        mean_shared = total / float(D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = mean_shared;

    float var = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float diff = x[base + ulong(d)] - mean;
        var = fma(diff, diff, var);
    }
    var = simd_sum(var);
    if (lane == 0u) partials[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) total += partials[i];
        inv_std_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = inv_std_shared;

    for (uint d = tid; d < D; d += 256u) {
        float out = (x[base + ulong(d)] - mean) * inv_std * w[d];
        if (has_bias != 0u) out += b[d];
        y[base + ulong(d)] = out;
    }
}

kernel void nemotron_gelu_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = bfloat16_t(nm_gelu(float(x[idx])));
}

kernel void nemotron_gelu_f32(
    const device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = nm_gelu(x[idx]);
}

kernel void nemotron_relu2_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = bfloat16_t(nm_relu2(float(x[idx])));
}

kernel void nemotron_add_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = bfloat16_t(float(a[idx]) + float(b[idx]));
}

kernel void nemotron_add_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = a[idx] + b[idx];
}

kernel void nemotron_scaled_add_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = fma(scale, b[idx], a[idx]);
}

kernel void nemotron_scaled_add_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    y[idx] = bfloat16_t(fma(scale, float(b[idx]), float(a[idx])));
}

// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void nemotron_embedding_lookup_bf16(
    const device bfloat16_t* table [[buffer(0)]],
    const device uint* ids [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T || D == 0u) return;
    const uint id = ids[t];
    const ulong dst = ulong(t) * ulong(D);
    if (id >= vocab_size) {
        for (uint d = tid; d < D; d += 256u) out[dst + ulong(d)] = bfloat16_t(0.0f);
        return;
    }
    const ulong src = ulong(id) * ulong(D);
    for (uint d = tid; d < D; d += 256u) out[dst + ulong(d)] = table[src + ulong(d)];
}

// Grid: (ceil(M * (da + db) / 256), 1, 1), TG: (256, 1, 1).
kernel void nemotron_concat_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& da [[buffer(4)]],
    constant uint& db [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint width = da + db;
    const ulong total = ulong(M) * ulong(width);
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= total || width == 0u) return;
    const uint m = uint(idx / ulong(width));
    const uint c = uint(idx - ulong(m) * ulong(width));
    if (c < da) {
        out[idx] = a[ulong(m) * ulong(da) + ulong(c)];
    } else {
        out[idx] = b[ulong(m) * ulong(db) + ulong(c - da)];
    }
}

// Greedy argmax over bf16 [M, V] -> u32 [M] (lowest index wins exact ties).
// Grid: (M, 1, 1), TG: (256, 1, 1).
kernel void nemotron_argmax_bf16(
    const device bfloat16_t* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    constant uint& M [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = gid.x;
    if (row >= M || V == 0u) return;
    const ulong base = ulong(row) * ulong(V);
    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    for (uint i = tid; i < V; i += 256u) {
        const float v = float(logits[base + ulong(i)]);
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(best_val, off);
        const uint oi = simd_shuffle_down(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    threadgroup float sh_val[8];
    threadgroup uint sh_idx[8];
    if (lane == 0u) {
        sh_val[sg] = best_val;
        sh_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g_val = sh_val[0];
        uint g_idx = sh_idx[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (sh_val[s] > g_val || (sh_val[s] == g_val && sh_idx[s] < g_idx)) {
                g_val = sh_val[s];
                g_idx = sh_idx[s];
            }
        }
        out_ids[row] = (g_idx == 0xFFFFFFFFu) ? 0u : g_idx;
    }
}

// ---------------------------------------------------------------------------
// 7. Bidirectional encoder self-attention with optional QK-LayerNorm & partial
//    NeoX half-split RoPE (traditional=False).
//    Input qkv: [T, 3, H, HD], Output out: [T, H * HD].
//    Supports arbitrary T, arbitrary HD <= 128, and valid_len <= T masking.
//    Grid: (ceil(T / 8), H, 1), TG: (256, 1, 1) = 8 simdgroups.
// ---------------------------------------------------------------------------

constant constexpr uint NM_ENC_BQ = 8u;
constant constexpr uint NM_ENC_BK = 16u;
constant constexpr uint NM_ENC_HD_MAX = 128u;

struct EncoderAttnParams {
    uint T;
    uint H;
    uint HD;
    uint valid_len;
    uint has_qk_norm;
    uint rotary_dim;
    float rope_base;
    float norm_eps;
    float scale;
};

kernel void nemotron_encoder_attn_bf16(
    const device bfloat16_t* qkv [[buffer(0)]],
    const device bfloat16_t* q_norm_w [[buffer(1)]],
    const device bfloat16_t* q_norm_b [[buffer(2)]],
    const device bfloat16_t* k_norm_w [[buffer(3)]],
    const device bfloat16_t* k_norm_b [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant EncoderAttnParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (p.T == 0u || p.H == 0u || p.HD == 0u || p.HD > NM_ENC_HD_MAX) return;
    const uint valid_len = (p.valid_len == 0u || p.valid_len > p.T) ? p.T : p.valid_len;
    const uint head = gid.y;
    if (head >= p.H) return;
    const uint q_idx = gid.x * NM_ENC_BQ + sg;
    const uint D = p.H * p.HD;
    const uint rot_dim = min(p.rotary_dim & ~1u, p.HD);
    const uint half_rot = (p.rope_base > 0.0f) ? (rot_dim >> 1) : 0u;
    const float log_base = (half_rot > 0u) ? metal::precise::log(p.rope_base) : 0.0f;

    // 4 KB + 8 KB + 8 KB = 20 KB total threadgroup memory.
    threadgroup float sh_q[NM_ENC_BQ * NM_ENC_HD_MAX];
    threadgroup float sh_k[NM_ENC_BK * NM_ENC_HD_MAX];
    threadgroup float sh_v[NM_ENC_BK * NM_ENC_HD_MAX];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_idx < p.T) {
        const ulong qbase = ulong(q_idx) * ulong(3u * D) + ulong(head) * ulong(p.HD);
        float sum_q = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.HD) {
                q_reg[i] = float(qkv[qbase + ulong(d)]);
                sum_q += q_reg[i];
            }
        }
        if (p.has_qk_norm != 0u) {
            const float mean_q = simd_sum(sum_q) / float(p.HD);
            float var_q = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) {
                    const float diff = q_reg[i] - mean_q;
                    var_q = fma(diff, diff, var_q);
                }
            }
            const float inv_std =
                1.0f / metal::precise::sqrt(simd_sum(var_q) / float(p.HD) + p.norm_eps);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) {
                    q_reg[i] = (q_reg[i] - mean_q) * inv_std * float(q_norm_w[d]) +
                               float(q_norm_b[d]);
                }
            }
        }
        if (half_rot > 0u) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) sh_q[sg * NM_ENC_HD_MAX + d] = q_reg[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = lane; r < half_rot; r += 32u) {
                const float inv_freq =
                    metal::precise::exp(-log_base * float(2u * r) / float(rot_dim));
                const float theta = float(q_idx) * inv_freq;
                const float c = metal::precise::cos(theta);
                const float s = metal::precise::sin(theta);
                const float x0 = sh_q[sg * NM_ENC_HD_MAX + r];
                const float x1 = sh_q[sg * NM_ENC_HD_MAX + r + half_rot];
                sh_q[sg * NM_ENC_HD_MAX + r] = x0 * c - x1 * s;
                sh_q[sg * NM_ENC_HD_MAX + r + half_rot] = x1 * c + x0 * s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) q_reg[i] = sh_q[sg * NM_ENC_HD_MAX + d];
            }
        }
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint key0 = 0u; key0 < valid_len; key0 += NM_ENC_BK) {
        for (uint j = sg; j < NM_ENC_BK; j += 8u) {
            const uint key_idx = key0 + j;
            if (key_idx < valid_len) {
                const ulong kbase =
                    ulong(key_idx) * ulong(3u * D) + ulong(D) + ulong(head) * ulong(p.HD);
                const ulong vbase = kbase + ulong(D);
                float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sum_k = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        kv[i] = float(qkv[kbase + ulong(d)]);
                        vv[i] = float(qkv[vbase + ulong(d)]);
                        sum_k += kv[i];
                    }
                }
                if (p.has_qk_norm != 0u) {
                    const float mean_k = simd_sum(sum_k) / float(p.HD);
                    float var_k = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < p.HD) {
                            const float diff = kv[i] - mean_k;
                            var_k = fma(diff, diff, var_k);
                        }
                    }
                    const float inv_std = 1.0f / metal::precise::sqrt(
                        simd_sum(var_k) / float(p.HD) + p.norm_eps);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < p.HD) {
                            kv[i] = (kv[i] - mean_k) * inv_std * float(k_norm_w[d]) +
                                    float(k_norm_b[d]);
                        }
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        sh_k[j * NM_ENC_HD_MAX + d] = kv[i];
                        sh_v[j * NM_ENC_HD_MAX + d] = vv[i];
                    }
                }
                if (half_rot > 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = lane; r < half_rot; r += 32u) {
                        const float inv_freq =
                            metal::precise::exp(-log_base * float(2u * r) / float(rot_dim));
                        const float theta = float(key_idx) * inv_freq;
                        const float c = metal::precise::cos(theta);
                        const float s = metal::precise::sin(theta);
                        const float x0 = sh_k[j * NM_ENC_HD_MAX + r];
                        const float x1 = sh_k[j * NM_ENC_HD_MAX + r + half_rot];
                        sh_k[j * NM_ENC_HD_MAX + r] = x0 * c - x1 * s;
                        sh_k[j * NM_ENC_HD_MAX + r + half_rot] = x1 * c + x0 * s;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_idx < p.T) {
            const uint jmax = min(NM_ENC_BK, valid_len - key0);
            for (uint j = 0u; j < jmax; ++j) {
                float dot = 0.0f;
                const uint row_off = j * NM_ENC_HD_MAX;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) dot = fma(q_reg[i], sh_k[row_off + d], dot);
                }
                const float score = simd_sum(dot) * p.scale;
                const float new_max = max(maxv, score);
                const float corr = (denom == 0.0f) ? 0.0f : metal::precise::exp(maxv - new_max);
                const float prob = metal::precise::exp(score - new_max);
                denom = denom * corr + prob;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        acc[i] = fma(prob, sh_v[row_off + d], acc[i] * corr);
                    }
                }
                maxv = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < p.T) {
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const ulong obase = (ulong(q_idx) * ulong(p.H) + ulong(head)) * ulong(p.HD);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.HD) out[obase + ulong(d)] = bfloat16_t(acc[i] * inv);
        }
    }
}

kernel void nemotron_encoder_attn_f32(
    const device float* qkv [[buffer(0)]],
    const device float* q_norm_w [[buffer(1)]],
    const device float* q_norm_b [[buffer(2)]],
    const device float* k_norm_w [[buffer(3)]],
    const device float* k_norm_b [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant EncoderAttnParams& p [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (p.T == 0u || p.H == 0u || p.HD == 0u || p.HD > NM_ENC_HD_MAX) return;
    const uint valid_len = (p.valid_len == 0u || p.valid_len > p.T) ? p.T : p.valid_len;
    const uint head = gid.y;
    if (head >= p.H) return;
    const uint q_idx = gid.x * NM_ENC_BQ + sg;
    const uint D = p.H * p.HD;
    const uint rot_dim = min(p.rotary_dim & ~1u, p.HD);
    const uint half_rot = (p.rope_base > 0.0f) ? (rot_dim >> 1) : 0u;
    const float log_base = (half_rot > 0u) ? metal::precise::log(p.rope_base) : 0.0f;

    threadgroup float sh_q[NM_ENC_BQ * NM_ENC_HD_MAX];
    threadgroup float sh_k[NM_ENC_BK * NM_ENC_HD_MAX];
    threadgroup float sh_v[NM_ENC_BK * NM_ENC_HD_MAX];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_idx < p.T) {
        const ulong qbase = ulong(q_idx) * ulong(3u * D) + ulong(head) * ulong(p.HD);
        float sum_q = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.HD) {
                q_reg[i] = qkv[qbase + ulong(d)];
                sum_q += q_reg[i];
            }
        }
        if (p.has_qk_norm != 0u) {
            const float mean_q = simd_sum(sum_q) / float(p.HD);
            float var_q = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) {
                    const float diff = q_reg[i] - mean_q;
                    var_q = fma(diff, diff, var_q);
                }
            }
            const float inv_std =
                1.0f / metal::precise::sqrt(simd_sum(var_q) / float(p.HD) + p.norm_eps);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) {
                    q_reg[i] = (q_reg[i] - mean_q) * inv_std * q_norm_w[d] + q_norm_b[d];
                }
            }
        }
        if (half_rot > 0u) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) sh_q[sg * NM_ENC_HD_MAX + d] = q_reg[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = lane; r < half_rot; r += 32u) {
                const float inv_freq =
                    metal::precise::exp(-log_base * float(2u * r) / float(rot_dim));
                const float theta = float(q_idx) * inv_freq;
                const float c = metal::precise::cos(theta);
                const float s = metal::precise::sin(theta);
                const float x0 = sh_q[sg * NM_ENC_HD_MAX + r];
                const float x1 = sh_q[sg * NM_ENC_HD_MAX + r + half_rot];
                sh_q[sg * NM_ENC_HD_MAX + r] = x0 * c - x1 * s;
                sh_q[sg * NM_ENC_HD_MAX + r + half_rot] = x1 * c + x0 * s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint d = lane + i * 32u;
                if (d < p.HD) q_reg[i] = sh_q[sg * NM_ENC_HD_MAX + d];
            }
        }
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint key0 = 0u; key0 < valid_len; key0 += NM_ENC_BK) {
        for (uint j = sg; j < NM_ENC_BK; j += 8u) {
            const uint key_idx = key0 + j;
            if (key_idx < valid_len) {
                const ulong kbase =
                    ulong(key_idx) * ulong(3u * D) + ulong(D) + ulong(head) * ulong(p.HD);
                const ulong vbase = kbase + ulong(D);
                float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float sum_k = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        kv[i] = qkv[kbase + ulong(d)];
                        vv[i] = qkv[vbase + ulong(d)];
                        sum_k += kv[i];
                    }
                }
                if (p.has_qk_norm != 0u) {
                    const float mean_k = simd_sum(sum_k) / float(p.HD);
                    float var_k = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < p.HD) {
                            const float diff = kv[i] - mean_k;
                            var_k = fma(diff, diff, var_k);
                        }
                    }
                    const float inv_std = 1.0f / metal::precise::sqrt(
                        simd_sum(var_k) / float(p.HD) + p.norm_eps);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint d = lane + i * 32u;
                        if (d < p.HD) {
                            kv[i] = (kv[i] - mean_k) * inv_std * k_norm_w[d] + k_norm_b[d];
                        }
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        sh_k[j * NM_ENC_HD_MAX + d] = kv[i];
                        sh_v[j * NM_ENC_HD_MAX + d] = vv[i];
                    }
                }
                if (half_rot > 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = lane; r < half_rot; r += 32u) {
                        const float inv_freq =
                            metal::precise::exp(-log_base * float(2u * r) / float(rot_dim));
                        const float theta = float(key_idx) * inv_freq;
                        const float c = metal::precise::cos(theta);
                        const float s = metal::precise::sin(theta);
                        const float x0 = sh_k[j * NM_ENC_HD_MAX + r];
                        const float x1 = sh_k[j * NM_ENC_HD_MAX + r + half_rot];
                        sh_k[j * NM_ENC_HD_MAX + r] = x0 * c - x1 * s;
                        sh_k[j * NM_ENC_HD_MAX + r + half_rot] = x1 * c + x0 * s;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_idx < p.T) {
            const uint jmax = min(NM_ENC_BK, valid_len - key0);
            for (uint j = 0u; j < jmax; ++j) {
                float dot = 0.0f;
                const uint row_off = j * NM_ENC_HD_MAX;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) dot = fma(q_reg[i], sh_k[row_off + d], dot);
                }
                const float score = simd_sum(dot) * p.scale;
                const float new_max = max(maxv, score);
                const float corr = (denom == 0.0f) ? 0.0f : metal::precise::exp(maxv - new_max);
                const float prob = metal::precise::exp(score - new_max);
                denom = denom * corr + prob;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.HD) {
                        acc[i] = fma(prob, sh_v[row_off + d], acc[i] * corr);
                    }
                }
                maxv = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_idx < p.T) {
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const ulong obase = (ulong(q_idx) * ulong(p.H) + ulong(head)) * ulong(p.HD);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.HD) out[obase + ulong(d)] = acc[i] * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Causal GQA (32Q / 2KV, head_dim <= 128, no RoPE) with KV cache append
// ---------------------------------------------------------------------------

// Copies k_new/v_new [T, n_kv_heads, HD] into k_cache/v_cache at [offset..offset+T].
// Grid: (ceil(T * n_kv_heads * HD / 256), 1, 1), TG: (256, 1, 1).
kernel void nemotron_kv_cache_append_bf16(
    const device bfloat16_t* k_new [[buffer(0)]],
    const device bfloat16_t* v_new [[buffer(1)]],
    device bfloat16_t* k_cache [[buffer(2)]],
    device bfloat16_t* v_cache [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& HD [[buffer(6)]],
    constant uint& offset [[buffer(7)]],
    constant uint& max_seq [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong kv_dim = ulong(n_kv_heads) * ulong(HD);
    const ulong total = ulong(T) * kv_dim;
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= total || offset + T > max_seq) return;
    const ulong dst = ulong(offset) * kv_dim + idx;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// Decode/verify GQA causal SDPA (T <= 8): 8 simdgroups collaborate on k_pos in [0..=offset+t].
// Grid: (T, n_q_heads, 1), TG: (256, 1, 1).
kernel void nemotron_gqa_causal_decode_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* k_cache [[buffer(1)]],
    const device bfloat16_t* v_cache [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& n_q_heads [[buffer(5)]],
    constant uint& n_kv_heads [[buffer(6)]],
    constant uint& HD [[buffer(7)]],
    constant uint& offset [[buffer(8)]],
    constant uint& max_seq [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint t = gid.x;
    const uint qh = gid.y;
    if (t >= T || qh >= n_q_heads || n_kv_heads == 0u || HD == 0u || HD > 128u ||
        offset + T > max_seq) {
        return;
    }
    const uint kvh = qh / (n_q_heads / n_kv_heads);
    const uint k_len = offset + t + 1u;
    const ulong q_base = (ulong(t) * ulong(n_q_heads) + ulong(qh)) * ulong(HD);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = lane + i * 32u;
        if (d < HD) q_reg[i] = float(q[q_base + ulong(d)]);
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint kp = sg; kp < k_len; kp += 8u) {
        const ulong kv_base = (ulong(kp) * ulong(n_kv_heads) + ulong(kvh)) * ulong(HD);
        float dot = 0.0f;
        float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < HD) {
                dot = fma(q_reg[i], float(k_cache[kv_base + ulong(d)]), dot);
                vv[i] = float(v_cache[kv_base + ulong(d)]);
            }
        }
        const float score = simd_sum(dot) * scale;
        const float new_max = max(maxv, score);
        const float corr = (denom == 0.0f) ? 0.0f : metal::precise::exp(maxv - new_max);
        const float prob = metal::precise::exp(score - new_max);
        denom = denom * corr + prob;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            acc[i] = fma(prob, vv[i], acc[i] * corr);
        }
        maxv = new_max;
    }

    threadgroup float sh_max[8];
    threadgroup float sh_den[8];
    threadgroup float sh_acc[8 * 128];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_den[sg] = denom;
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = lane + i * 32u;
        if (d < HD) sh_acc[sg * 128u + d] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (sh_den[s] > 0.0f) g_max = max(g_max, sh_max[s]);
        }
        float g_den = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const float w = (sh_den[s] > 0.0f) ? metal::precise::exp(sh_max[s] - g_max) : 0.0f;
            w_sg[s] = w;
            g_den = fma(sh_den[s], w, g_den);
        }
        const float inv = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < HD) {
                float sum = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    sum = fma(sh_acc[s * 128u + d], w_sg[s], sum);
                }
                out[q_base + ulong(d)] = bfloat16_t(sum * inv);
            }
        }
    }
}

// Prefill GQA causal SDPA (T > 8): 8 queries per threadgroup share a 32-key BF16 tile.
// Grid: (ceil(T / 8), n_q_heads, 1), TG: (256, 1, 1).
constant constexpr uint NM_GQA_BQ = 8u;
constant constexpr uint NM_GQA_BK = 32u;

kernel void nemotron_gqa_causal_prefill_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* k_cache [[buffer(1)]],
    const device bfloat16_t* v_cache [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& n_q_heads [[buffer(5)]],
    constant uint& n_kv_heads [[buffer(6)]],
    constant uint& HD [[buffer(7)]],
    constant uint& offset [[buffer(8)]],
    constant uint& max_seq [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint qh = gid.y;
    const uint t0 = gid.x * NM_GQA_BQ;
    const uint t = t0 + sg;
    if (qh >= n_q_heads || n_kv_heads == 0u || HD == 0u || HD > 128u ||
        offset + T > max_seq) {
        return;
    }
    const uint kvh = qh / (n_q_heads / n_kv_heads);
    const uint max_k_len = min(offset + t0 + NM_GQA_BQ, offset + T);
    const uint my_k_len = (t < T) ? (offset + t + 1u) : 0u;

    // 32 * 128 * 2 * 2 = 16 KB.
    threadgroup bfloat16_t sh_k[NM_GQA_BK * 128u];
    threadgroup bfloat16_t sh_v[NM_GQA_BK * 128u];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (t < T) {
        const ulong q_base = (ulong(t) * ulong(n_q_heads) + ulong(qh)) * ulong(HD);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < HD) q_reg[i] = float(q[q_base + ulong(d)]);
        }
    }

    float maxv = -INFINITY;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint key0 = 0u; key0 < max_k_len; key0 += NM_GQA_BK) {
        const uint j_load = tid >> 3;
        const uint c_load = tid & 7u;
        const uint kp = key0 + j_load;
        if (kp < max_k_len) {
            const ulong kv_base = (ulong(kp) * ulong(n_kv_heads) + ulong(kvh)) * ulong(HD);
            for (uint d = c_load; d < HD; d += 8u) {
                sh_k[j_load * 128u + d] = k_cache[kv_base + ulong(d)];
                sh_v[j_load * 128u + d] = v_cache[kv_base + ulong(d)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t < T && key0 < my_k_len) {
            const uint jmax = min(NM_GQA_BK, my_k_len - key0);
            for (uint j = 0u; j < jmax; ++j) {
                float dot = 0.0f;
                const uint row_off = j * 128u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < HD) dot = fma(q_reg[i], float(sh_k[row_off + d]), dot);
                }
                const float score = simd_sum(dot) * scale;
                const float new_max = max(maxv, score);
                const float corr = (denom == 0.0f) ? 0.0f : metal::precise::exp(maxv - new_max);
                const float prob = metal::precise::exp(score - new_max);
                denom = denom * corr + prob;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < HD) acc[i] = fma(prob, float(sh_v[row_off + d]), acc[i] * corr);
                }
                maxv = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t < T) {
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const ulong o_base = (ulong(t) * ulong(n_q_heads) + ulong(qh)) * ulong(HD);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < HD) out[o_base + ulong(d)] = bfloat16_t(acc[i] * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. MoE Gate (FP32 sigmoid + correction bias top-k, normalized orig * scale)
//    Requires E <= 512 and top_k <= 32.
//    Grid: (M, 1, 1), TG: (256, 1, 1) = 8 simdgroups.
// ---------------------------------------------------------------------------

kernel void nemotron_moe_gate_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device float* w_gate [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device uint* expert_ids [[buffer(3)]],
    device float* expert_weights [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& E [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant float& routed_scaling_factor [[buffer(9)]],
    constant uint& norm_topk_prob [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m = gid.x;
    if (m >= M || E == 0u || E > 512u || top_k == 0u || top_k > 32u || top_k > E) return;

    threadgroup float sh_orig[512];
    threadgroup float sh_biased[512];
    const device bfloat16_t* x_row = x + ulong(m) * ulong(K);

    for (uint e = sg; e < E; e += 8u) {
        const ulong w_row = ulong(e) * ulong(K);
        float acc = 0.0f;
        for (uint k = lane; k < K; k += 32u) {
            acc = fma(float(x_row[k]), w_gate[w_row + ulong(k)], acc);
        }
        const float dot = simd_sum(acc);
        if (lane == 0u) {
            const float orig = nm_sigmoid(dot);
            sh_orig[e] = orig;
            sh_biased[e] = orig + bias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint chosen[32];
        float sel_scores[32];
        float sum_scores = 0.0f;
        for (uint j = 0u; j < top_k; ++j) {
            float best_val = -INFINITY;
            uint best_e = 0u;
            bool have_one = false;
            for (uint e = 0u; e < E; ++e) {
                bool used = false;
                for (uint prev = 0u; prev < j; ++prev) {
                    if (chosen[prev] == e) {
                        used = true;
                        break;
                    }
                }
                if (used) continue;
                const float v = sh_biased[e];
                if (!have_one || v > best_val) {
                    best_val = v;
                    best_e = e;
                    have_one = true;
                }
            }
            chosen[j] = best_e;
            const float orig = sh_orig[best_e];
            sel_scores[j] = orig;
            sum_scores += orig;
        }
        const float inv_denom = (top_k > 1u && norm_topk_prob != 0u)
            ? (1.0f / (sum_scores + 1e-20f))
            : 1.0f;
        const ulong out_base = ulong(m) * ulong(top_k);
        for (uint j = 0u; j < top_k; ++j) {
            expert_ids[out_base + ulong(j)] = chosen[j];
            expert_weights[out_base + ulong(j)] = sel_scores[j] * inv_denom * routed_scaling_factor;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Conv1d(k=3, pad=1) BF16 (Sortformer subpixel_upsample) and
//     ConvTranspose1d(k=factor, stride=factor) F32 (CTC upsample).
// ---------------------------------------------------------------------------

// x: [T, in_c], w: PyTorch [out_c, in_c, 3], bias: optional [out_c], y: [T, out_c].
// Grid: (ceil(out_c / 4), ceil(T / 4), 1), TG: (128, 1, 1).
kernel void nemotron_conv1d_k3_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    const device bfloat16_t* bias [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& in_c [[buffer(5)]],
    constant uint& out_c [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint oc = gid.x * 4u + sg;
    const uint t0 = gid.y * 4u;
    if (oc >= out_c || t0 >= T || in_c == 0u) return;
    const uint t_cnt = min(4u, T - t0);
    const ulong w_oc = ulong(oc) * ulong(in_c) * 3ul;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ic = lane; ic < in_c; ic += 32u) {
        const ulong w_base = w_oc + ulong(ic) * 3ul;
        const float w0 = float(w[w_base + 0ul]);
        const float w1 = float(w[w_base + 1ul]);
        const float w2 = float(w[w_base + 2ul]);
        float xv[6];
        #pragma unroll
        for (uint s = 0u; s < 6u; ++s) {
            const int ti = int(t0) + int(s) - 1;
            xv[s] = (ti >= 0 && ti < int(T))
                ? float(x[ulong(ti) * ulong(in_c) + ulong(ic)])
                : 0.0f;
        }
        #pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            if (dt < t_cnt) {
                acc[dt] = fma(xv[dt + 0u], w0, acc[dt]);
                acc[dt] = fma(xv[dt + 1u], w1, acc[dt]);
                acc[dt] = fma(xv[dt + 2u], w2, acc[dt]);
            }
        }
    }
    const float b = (has_bias != 0u) ? float(bias[oc]) : 0.0f;
    for (uint dt = 0u; dt < t_cnt; ++dt) {
        const float out_val = simd_sum(acc[dt]) + b;
        if (lane == 0u) {
            y[ulong(t0 + dt) * ulong(out_c) + ulong(oc)] = bfloat16_t(out_val);
        }
    }
}

// x: [T, in_c], w: PyTorch [in_c, out_c, factor], bias: optional [out_c],
// y: [T * factor, out_c].
// Grid: (ceil(out_c / 4), T * factor, 1), TG: (128, 1, 1).
kernel void nemotron_conv_transpose1d_f32(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& in_c [[buffer(5)]],
    constant uint& out_c [[buffer(6)]],
    constant uint& factor [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint oc = gid.x * 4u + sg;
    const uint t_out = gid.y;
    if (oc >= out_c || factor == 0u || t_out >= T * factor || in_c == 0u) return;
    const uint t = t_out / factor;
    const uint r = t_out - t * factor;
    const ulong x_row = ulong(t) * ulong(in_c);
    float acc = 0.0f;
    for (uint ic = lane; ic < in_c; ic += 32u) {
        const ulong w_idx = (ulong(ic) * ulong(out_c) + ulong(oc)) * ulong(factor) + ulong(r);
        acc = fma(x[x_row + ulong(ic)], w[w_idx], acc);
    }
    float out_val = simd_sum(acc);
    if (has_bias != 0u) out_val += bias[oc];
    if (lane == 0u) {
        y[ulong(t_out) * ulong(out_c) + ulong(oc)] = out_val;
    }
}
