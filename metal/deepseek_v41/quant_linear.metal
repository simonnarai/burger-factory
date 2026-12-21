// DeepSeek-V4.1-Flash (oQ4e) quantized linear / MoE / vocabulary-head kernels.
//
// Standalone MSL: only <metal_stdlib> and <metal_simdgroup_matrix> are included so
// `device.compile_library(src, true)` can compile this file directly.
//
// Weight formats (see docs/DEEPSEEK_V41_MATH.md):
//   MXFP8: [N, K/4] uint32 little-endian FP8 E4M3FN bytes, [N, K/32] uint8 E8M0 scales
//   MXFP4: [E, N, K/8] uint32 little-endian FP4 E2M1 nibbles, [E, N, K/32] uint8 E8M0
//   MXFP4 ps3: lossless 3-bit packed E8M0 scales, 1 + 3*(K/32)/8 bytes per row
//
// Activations are BF16 (usually already rounded to the FP8 grid by act_quant_fp8_gs32).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;
using bfloat16_t = bfloat;

#if __METAL_VERSION__ >= 320
#define BF_COHERENT_DEV coherent(device)
#else
#define BF_COHERENT_DEV
#endif

// ---------------------------------------------------------------------------
// Exact scalar decoders
// ---------------------------------------------------------------------------

// Exact IEEE FP8 E4M3FN decode:
//   exp == 0: subnormal ldexp(mant, -9)
//   normal:   ldexp(8 + mant, exp - 10)   (max finite 448.0 at exp=15, mant=6)
//   0x7F / 0xFF are NaN.
inline float v41_fp8_to_f32(uchar b) {
    const uint a = uint(b) & 127u;
    const uint exp = a >> 3;
    const uint mant = a & 7u;
    float v;
    if (exp == 0u) {
        v = ldexp(float(mant), -9);
    } else if (exp == 15u && mant == 7u) {
        v = as_type<float>(0x7FC00000u);
    } else {
        v = ldexp(8.0f + float(mant), int(exp) - 10);
    }
    return (b & 128u) ? -v : v;
}

// Branchless bit-exact counterpart of v41_fp8_to_f32 used on the decode hot
// paths: normal and max finite values are pure exponent/mantissa bit moves,
// subnormals are an exact power-of-two multiply, and 0x7F/0xFF stay NaN.
inline float v41_fp8_to_f32_fast(uchar b) {
    const uint a = uint(b) & 127u;
    const uint exp = a >> 3;
    const uint mant = a & 7u;
    const uint sign = uint(b & 128u) << 24;
    const uint normal = sign | ((exp + 120u) << 23) | (mant << 20u);
    const uint bits = (a == 0x7Fu) ? (sign | 0x7FC00000u) : normal;
    const float sub = float(mant) * 0.001953125f;
    const uint sub_bits = as_type<uint>(sub) | sign;
    return as_type<float>((exp == 0u) ? sub_bits : bits);
}

constant float V41_FP4_LUT[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

// Exact FP4 E2M1 decode (nibble bits 0..2 index the LUT, bit 3 is the sign).
inline float v41_fp4_to_f32(uint nib) {
    const float v = V41_FP4_LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Exact E8M0 scale decode: 2^(s - 127) for normal s (0 maps to 0.0 in this form).
inline float v41_e8m0_to_f32(uchar s) {
    return as_type<float>(uint(s) << 23);
}

// Lossless 3-bit packed E8M0 scales: row[0] is the row base, then each block of
// 8 scale columns is packed little-endian into 3 bytes as 8 x 3-bit offsets.
inline uchar v41_unpack_ps3_scale(const device uchar* row, uint g) {
    const uint blk = g >> 3;
    const uint off = (g & 7u) * 3u;
    const device uchar* p = row + 1u + blk * 3u;
    const uint bits = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    return uchar(uint(row[0]) + ((bits >> off) & 7u));
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1-Flash FP8 activation quantization (group size 32)
// ---------------------------------------------------------------------------

// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float v41_round_e4m3(float v) {
    const float a = abs(v);
    const int step_exp = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}

// One act_quant(inplace) element: amax floored at 1e-4, ue8m0 scale from the
// IEEE product bits, E4M3 rounding, dequantized and rounded to BF16.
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

// Same sqrt(logaddexp(raw, 0)) as ops.metal's v41_sqrtsoftplus.
inline float v41_gate_sqrtsoftplus(float raw) {
    const float y = metal::fast::exp(-abs(raw));
    const float l = y < 1e-4f
        ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f)))
        : metal::fast::log(1.0f + y);
    return metal::fast::sqrt(max(raw, 0.0f) + l);
}

// ---------------------------------------------------------------------------
// Small vector decode helpers
// ---------------------------------------------------------------------------

inline void v41_fp8_decode4(uint p, thread float* out) {
    out[0] = v41_fp8_to_f32(uchar(p & 0xFFu));
    out[1] = v41_fp8_to_f32(uchar((p >> 8) & 0xFFu));
    out[2] = v41_fp8_to_f32(uchar((p >> 16) & 0xFFu));
    out[3] = v41_fp8_to_f32(uchar((p >> 24) & 0xFFu));
}

// Decode 4 FP8 E4M3FN bytes packed in `p` and dot them with `xv` without
// materializing the weight vector. Keeping the accumulation order fixed here
// also makes the T == 1 decode path bit-identical to the multi-token path.
inline float v41_fp8_dot4(uint p, thread const float* xv) {
    float d = v41_fp8_to_f32_fast(uchar(p & 0xFFu)) * xv[0];
    d = fma(v41_fp8_to_f32_fast(uchar((p >> 8) & 0xFFu)), xv[1], d);
    d = fma(v41_fp8_to_f32_fast(uchar((p >> 16) & 0xFFu)), xv[2], d);
    d = fma(v41_fp8_to_f32_fast(uchar((p >> 24) & 0xFFu)), xv[3], d);
    return d;
}

inline void v41_fp4_decode8(uint p, thread float* out) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = v41_fp4_to_f32((p >> (4u * uint(j))) & 15u);
    }
}

// Decode one uint32 (8 FP4 nibbles) and dot it with an already-loaded bf16x8
// activation vector. Keeps register pressure low by never materializing the
// decoded weight vector.
inline float v41_fp4_dot8(uint p, thread const float* xv) {
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc = fma(v41_fp4_to_f32((p >> (4u * uint(j))) & 15u), xv[j], acc);
    }
    return acc;
}

// Apple Silicon half2 bit-pattern decoders (two values per instruction).
// Both decode exactly and fold a power-of-two factor into the group scale:
//   v41_fp8_decode4_h2: 4 FP8 E4M3FN bytes -> exact values * 2^-8  (scale * 256)
//   v41_fp4_decode8_h2: 8 FP4 E2M1 nibbles -> exact values * 2^-14 (scale * 16384)
inline void v41_fp8_decode4_h2(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(
        ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(
        ((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x;
    v[1] = f13.x;
    v[2] = f02.y;
    v[3] = f13.y;
}

inline void v41_fp4_decode8_h2(uint p, thread float* v) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(
            ((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x;
        v[j + 4] = f.y;
    }
}

// T == 1 dot helpers using the half2 decoders. The caller folds the decoder's
// power-of-two factor into the group scale (256 for FP8, 16384 for FP4).
inline float v41_fp8_dot4_h2(uint p, thread const float* xv) {
    float wv[4];
    v41_fp8_decode4_h2(p, wv);
    float d = wv[0] * xv[0];
    d = fma(wv[1], xv[1], d);
    d = fma(wv[2], xv[2], d);
    d = fma(wv[3], xv[3], d);
    return d;
}

inline float v41_fp4_dot8_h2(uint p, thread const float* xv) {
    float wv[8];
    v41_fp4_decode8_h2(p, wv);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc = fma(wv[j], xv[j], acc);
    }
    return acc;
}

// simdgroup_matrix<float, 8, 8> register layout on Apple Silicon: each lane
// owns row fm (0..7) and the adjacent column pair (fn, fn+1) with fn even.
inline uint v41_mma_fm(uint lane) {
    return ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
}

inline uint v41_mma_fn(uint lane) {
    return (((lane >> 2) & 2u) << 1) + ((lane & 1u) << 1);
}

// Register-direct 8x8 MMA over one 32-element MXFP8 scale group:
//   wb0/wb1: 8 FP8 bytes at columns (fn, fn+1) across 4 K steps
//   xa/xb:   4 activations for token fn / fn+1 at K step fm
inline simdgroup_matrix<float, 8, 8> v41_fp8_mma8_part(
    uint wb0,
    uint wb1,
    thread const float* xa,
    thread const float* xb)
{
    float wx[4];
    float wy[4];
    v41_fp8_decode4_h2(wb0, wx);
    v41_fp8_decode4_h2(wb1, wy);
    simdgroup_matrix<float, 8, 8> part =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a;
    simdgroup_matrix<float, 8, 8> b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a.thread_elements()[0] = wx[j];
        a.thread_elements()[1] = wy[j];
        b.thread_elements()[0] = xa[j];
        b.thread_elements()[1] = xb[j];
        simdgroup_multiply_accumulate(part, a, b, part);
    }
    return part;
}

// Register-direct 8x8 MMA over one 32-element MXFP4 scale group:
//   wp: 8 FP4 nibbles at columns (fn, fn+1) across 4 K steps
//   xa/xb: 4 activations for token fn / fn+1 at K step fm
inline simdgroup_matrix<float, 8, 8> v41_fp4_mma8_part(
    uint wp,
    thread const float* xa,
    thread const float* xb)
{
    float wv[8];
    v41_fp4_decode8_h2(wp, wv);
    simdgroup_matrix<float, 8, 8> part =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a;
    simdgroup_matrix<float, 8, 8> b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a.thread_elements()[0] = wv[j];
        a.thread_elements()[1] = wv[j + 4];
        b.thread_elements()[0] = xa[j];
        b.thread_elements()[1] = xb[j];
        simdgroup_multiply_accumulate(part, a, b, part);
    }
    return part;
}

// Exact BF16 -> FP32 unpacking of 4 / 8 contiguous BF16 values.
inline void v41_load_bf16x4(const device bfloat16_t* p, thread float* out) {
    const uint2 v = *reinterpret_cast<const device uint2*>(p);
    out[0] = as_type<float>((v.x & 0xFFFFu) << 16);
    out[1] = as_type<float>(v.x & 0xFFFF0000u);
    out[2] = as_type<float>((v.y & 0xFFFFu) << 16);
    out[3] = as_type<float>(v.y & 0xFFFF0000u);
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

inline uint v41_uint4_get(uint4 v, uint i) {
    return (i == 0u) ? v.x : ((i == 1u) ? v.y : ((i == 2u) ? v.z : v.w));
}

// Decode 4 FP8 E4M3FN bytes once and pre-multiply by the E8M0 group scale.
// The scale is an exact power of two, so the product only shifts the exponent
// and is bit-exact in IEEE-754.
inline void v41_fp8_decode4_scaled(
    uint p, float sc, thread float* out)
{
    out[0] = v41_fp8_to_f32_fast(uchar(p & 0xFFu)) * sc;
    out[1] = v41_fp8_to_f32_fast(uchar((p >> 8) & 0xFFu)) * sc;
    out[2] = v41_fp8_to_f32_fast(uchar((p >> 16) & 0xFFu)) * sc;
    out[3] = v41_fp8_to_f32_fast(uchar((p >> 24) & 0xFFu)) * sc;
}

// Decode one uint32 (8 FP4 nibbles) once and pre-multiply by the exact
// power-of-two E8M0 group scale.
inline void v41_fp4_decode8_scaled(
    uint p, float sc, thread float* out)
{
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = v41_fp4_to_f32((p >> (4u * uint(j))) & 15u) * sc;
    }
}

// ---------------------------------------------------------------------------
// T == 1 4-row-per-simdgroup x-reuse helpers
// ---------------------------------------------------------------------------
// Each simdgroup computes 4 consecutive output rows. Every lane loads 16
// contiguous activation elements once per step (k += 512) and reuses them
// across all 4 rows. K must be a multiple of 32; callers also ensure the
// 4-row tile stays inside N.

// MXFP8: 16 contiguous K elements per lane per step (k += 512).
inline void v41_fp8_rows4(
    const device bfloat16_t* x,
    const device uint* wrow0,
    const device uchar* srow0,
    uint K,
    uint lane,
    thread float* sums)
{
    const uint wstride = K >> 2;
    const uint sstride = K >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < K; k += 512u) {
        float xv[16];
        v41_load_bf16x8(x + k, xv);
        v41_load_bf16x8(x + k + 8u, xv + 8);
        const uint widx = k >> 2;
        const uint gi = k >> 5;
        const uint4 ww0 = *reinterpret_cast<const device uint4*>(
            wrow0 + ulong(widx));
        const uint4 ww1 = *reinterpret_cast<const device uint4*>(
            wrow0 + ulong(wstride) + ulong(widx));
        const uint4 ww2 = *reinterpret_cast<const device uint4*>(
            wrow0 + 2ul * ulong(wstride) + ulong(widx));
        const uint4 ww3 = *reinterpret_cast<const device uint4*>(
            wrow0 + 3ul * ulong(wstride) + ulong(widx));
        const float sc0 = v41_e8m0_to_f32(srow0[ulong(gi)]) * 256.0f;
        const float sc1 = v41_e8m0_to_f32(
            srow0[ulong(sstride) + ulong(gi)]) * 256.0f;
        const float sc2 = v41_e8m0_to_f32(
            srow0[2ul * ulong(sstride) + ulong(gi)]) * 256.0f;
        const float sc3 = v41_e8m0_to_f32(
            srow0[3ul * ulong(sstride) + ulong(gi)]) * 256.0f;
        float d0 = v41_fp8_dot4_h2(ww0.x, xv);
        d0 += v41_fp8_dot4_h2(ww0.y, xv + 4);
        d0 += v41_fp8_dot4_h2(ww0.z, xv + 8);
        d0 += v41_fp8_dot4_h2(ww0.w, xv + 12);
        float d1 = v41_fp8_dot4_h2(ww1.x, xv);
        d1 += v41_fp8_dot4_h2(ww1.y, xv + 4);
        d1 += v41_fp8_dot4_h2(ww1.z, xv + 8);
        d1 += v41_fp8_dot4_h2(ww1.w, xv + 12);
        float d2 = v41_fp8_dot4_h2(ww2.x, xv);
        d2 += v41_fp8_dot4_h2(ww2.y, xv + 4);
        d2 += v41_fp8_dot4_h2(ww2.z, xv + 8);
        d2 += v41_fp8_dot4_h2(ww2.w, xv + 12);
        float d3 = v41_fp8_dot4_h2(ww3.x, xv);
        d3 += v41_fp8_dot4_h2(ww3.y, xv + 4);
        d3 += v41_fp8_dot4_h2(ww3.z, xv + 8);
        d3 += v41_fp8_dot4_h2(ww3.w, xv + 12);
        acc[0] = fma(d0, sc0, acc[0]);
        acc[1] = fma(d1, sc1, acc[1]);
        acc[2] = fma(d2, sc2, acc[2]);
        acc[3] = fma(d3, sc3, acc[3]);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        sums[r] = simd_sum(acc[r]);
    }
}

template <bool PS3>
inline float v41_mxfp4_scale(const device uchar* row, uint gi)
{
    return v41_e8m0_to_f32(
        PS3 ? v41_unpack_ps3_scale(row, gi) : row[gi]) * 16384.0f;
}

// MXFP4 single matrix (down projection): 16 contiguous K elements per lane
// per step (k += 512).
template <bool PS3>
inline void v41_fp4_rows4(
    const device bfloat16_t* x,
    const device uint* wrow0,
    const device uchar* srow0,
    uint K,
    uint G,
    uint pcols,
    uint wstride,
    uint lane,
    thread float* sums)
{
    const uint sstride = PS3 ? pcols : G;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < K; k += 512u) {
        float xv[16];
        v41_load_bf16x8(x + k, xv);
        v41_load_bf16x8(x + k + 8u, xv + 8);
        const uint widx = k >> 3;
        const uint gi = k >> 5;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint2 wp = *reinterpret_cast<const device uint2*>(
                wrow0 + ulong(r) * ulong(wstride) + ulong(widx));
            const float sc = v41_mxfp4_scale<PS3>(
                srow0 + ulong(r) * ulong(sstride), gi);
            float d = v41_fp4_dot8_h2(wp.x, xv);
            d += v41_fp4_dot8_h2(wp.y, xv + 8);
            acc[r] = fma(d, sc, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        sums[r] = simd_sum(acc[r]);
    }
}

// MXFP4 gate/up (w1 + w3): 4 gate rows + 4 up rows share one x load (8x
// reuse). 16 contiguous K elements per lane per step (k += 512).
template <bool PS3>
inline void v41_fp4_gate_up_rows4(
    const device bfloat16_t* x,
    const device uint* w1row0,
    const device uint* w3row0,
    const device uchar* s1row0,
    const device uchar* s3row0,
    uint K,
    uint G,
    uint pcols,
    uint wstride,
    uint lane,
    thread float* gsums,
    thread float* usums)
{
    const uint sstride = PS3 ? pcols : G;
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < K; k += 512u) {
        float xv[16];
        v41_load_bf16x8(x + k, xv);
        v41_load_bf16x8(x + k + 8u, xv + 8);
        const uint widx = k >> 3;
        const uint gi = k >> 5;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint2 w1p = *reinterpret_cast<const device uint2*>(
                w1row0 + ulong(r) * ulong(wstride) + ulong(widx));
            const uint2 w3p = *reinterpret_cast<const device uint2*>(
                w3row0 + ulong(r) * ulong(wstride) + ulong(widx));
            const float sc1 = v41_mxfp4_scale<PS3>(
                s1row0 + ulong(r) * ulong(sstride), gi);
            const float sc3 = v41_mxfp4_scale<PS3>(
                s3row0 + ulong(r) * ulong(sstride), gi);
            float d1 = v41_fp4_dot8_h2(w1p.x, xv);
            d1 += v41_fp4_dot8_h2(w1p.y, xv + 8);
            float d3 = v41_fp4_dot8_h2(w3p.x, xv);
            d3 += v41_fp4_dot8_h2(w3p.y, xv + 8);
            gacc[r] = fma(d1, sc1, gacc[r]);
            uacc[r] = fma(d3, sc3, uacc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        gsums[r] = simd_sum(gacc[r]);
        usums[r] = simd_sum(uacc[r]);
    }
}

// MXFP8 shared expert w1 + w3 rows4 helper (8x x reuse).
inline void v41_fp8_gate_up_rows4(
    const device bfloat16_t* x,
    const device uint* w1row0,
    const device uint* w3row0,
    const device uchar* s1row0,
    const device uchar* s3row0,
    uint K,
    uint lane,
    thread float* gsums,
    thread float* usums)
{
    const uint wstride = K >> 2;
    const uint sstride = K >> 5;
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < K; k += 512u) {
        float xv[16];
        v41_load_bf16x8(x + k, xv);
        v41_load_bf16x8(x + k + 8u, xv + 8);
        const uint widx = k >> 2;
        const uint gi = k >> 5;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 w1w = *reinterpret_cast<const device uint4*>(
                w1row0 + ulong(r) * ulong(wstride) + ulong(widx));
            const uint4 w3w = *reinterpret_cast<const device uint4*>(
                w3row0 + ulong(r) * ulong(wstride) + ulong(widx));
            const float sc1 = v41_e8m0_to_f32(
                s1row0[ulong(r) * ulong(sstride) + ulong(gi)]) * 256.0f;
            const float sc3 = v41_e8m0_to_f32(
                s3row0[ulong(r) * ulong(sstride) + ulong(gi)]) * 256.0f;
            float d1 = v41_fp8_dot4_h2(w1w.x, xv);
            d1 += v41_fp8_dot4_h2(w1w.y, xv + 4);
            d1 += v41_fp8_dot4_h2(w1w.z, xv + 8);
            d1 += v41_fp8_dot4_h2(w1w.w, xv + 12);
            float d3 = v41_fp8_dot4_h2(w3w.x, xv);
            d3 += v41_fp8_dot4_h2(w3w.y, xv + 4);
            d3 += v41_fp8_dot4_h2(w3w.z, xv + 8);
            d3 += v41_fp8_dot4_h2(w3w.w, xv + 12);
            gacc[r] = fma(d1, sc1, gacc[r]);
            uacc[r] = fma(d3, sc3, uacc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        gsums[r] = simd_sum(gacc[r]);
        usums[r] = simd_sum(uacc[r]);
    }
}

// Decode-once, low-register batch path for mxfp8_linear_bf16 (T = 2..15).
// Each lane decodes its 16-byte weight chunk ONCE per K step and reuses the
// decoded weights across BM query rows, accumulating directly into one
// compile-time-sized register array.
template <uint BM, typename OutT = bfloat16_t, typename OutPtr = device OutT*>
inline void v41_mxfp8_linear_batch(
    const device bfloat16_t* x,
    const device uint* wrow,
    const device uchar* srow,
    OutPtr y,
    uint T,
    uint N,
    uint K,
    uint n,
    uint t0,
    uint lane,
    bool k_vec)
{
    float acc[BM];
    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        acc[q] = 0.0f;
    }

    if (k_vec) {
        for (uint k = lane * 16u; k < K; k += 512u) {
            const uint4 ww = *reinterpret_cast<const device uint4*>(
                wrow + (k >> 2));
            const float sc = v41_e8m0_to_f32(srow[k >> 5]);
            float wv[8];
            v41_fp8_decode4_scaled(ww.x, sc, wv);
            v41_fp8_decode4_scaled(ww.y, sc, wv + 4);
            #pragma unroll
            for (uint q = 0u; q < BM; ++q) {
                const uint t = t0 + q;
                if (t < T) {
                    float xv[8];
                    v41_load_bf16x8(
                        x + ulong(t) * ulong(K) + ulong(k), xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[q] = fma(wv[j], xv[j], acc[q]);
                    }
                }
            }
            v41_fp8_decode4_scaled(ww.z, sc, wv);
            v41_fp8_decode4_scaled(ww.w, sc, wv + 4);
            #pragma unroll
            for (uint q = 0u; q < BM; ++q) {
                const uint t = t0 + q;
                if (t < T) {
                    float xv[8];
                    v41_load_bf16x8(
                        x + ulong(t) * ulong(K) + ulong(k) + 8u, xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[q] = fma(wv[j], xv[j], acc[q]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint q = 0u; q < BM; ++q) {
            const uint t = t0 + q;
            if (t < T) {
                const device bfloat16_t* xr =
                    x + ulong(t) * ulong(K);
                float a = 0.0f;
                for (uint k = lane; k < K; k += 32u) {
                    const uint word = wrow[k >> 2];
                    const uchar b =
                        uchar((word >> ((k & 3u) * 8u)) & 0xFFu);
                    const float sc = v41_e8m0_to_f32(srow[k >> 5]);
                    a = fma(v41_fp8_to_f32(b) * sc, float(xr[k]), a);
                }
                acc[q] = a;
            }
        }
    }

    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        const float sum = simd_sum(acc[q]);
        const uint t = t0 + q;
        if (lane == 0u && t < T) {
            y[ulong(t) * ulong(N) + ulong(n)] = OutT(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// act_quant_fp8_gs32: round BF16 [rows, K] to the FP8 grid (in-place allowed)
// ---------------------------------------------------------------------------
// Grid: (rows * K / 32, 1, 1), threadgroup: (32, 1, 1): one simdgroup per group.

kernel void act_quant_fp8_gs32(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)rows;
    const uint groups_per_row = K >> 5;
    const uint g = gid.x;
    const uint row = g / groups_per_row;
    const uint col = (g - row * groups_per_row) * 32u;
    const ulong idx = ulong(row) * ulong(K) + ulong(col) + ulong(lane);
    const float v = float(x[idx]);
    y[idx] = bfloat16_t(v41_act_quant_group32(v));
}

// ---------------------------------------------------------------------------
// mxfp8_linear_bf16: Y[T, N] = X[T, K] @ dequant(W[N, K/4], S[N, K/32])^T
// ---------------------------------------------------------------------------
// Decode-optimized path (T = 1..15): Grid (N, ceil(T/8), 1), threadgroup
// (32, 1, 1). Each simdgroup owns one output row, reads 16 FP8 bytes (uint4)
// per lane per K step and shares the weight slice across up to 8 queries held
// in registers. Each lane's 16-element slice stays inside one 32-element
// MXFP8 scale group, so one E8M0 scale lookup covers the whole load.

template <typename OutT, typename OutPtr>
inline void mxfp8_linear_impl(
    const device bfloat16_t* x,
    const device uint* w,
    const device uchar* s,
    OutPtr y,
    uint T,
    uint N,
    uint K,
    threadgroup float* red,
    uint3 gid,
    uint lane,
    uint sg,
    uint3 tg_size)
{
    const uint t0 = gid.y * 8u;
    const uint G = K >> 5;
    const bool mma_path = (tg_size.x == 256u) && (T >= 2u) &&
        ((K & 31u) == 0u) && (gid.x * 8u + 8u <= N);

    // T == 1 rows4 fast path: 4 output rows per simdgroup, 8 contiguous K
    // elements per lane (k += 256), x loaded once and reused across 4 rows.
    // The dispatcher only selects this geometry when N % 4 == 0 and K % 32 == 0.
    if ((T == 1u) && (tg_size.x == 128u)) {
        const uint rows_per_tg = (tg_size.x >> 5) * 4u;
        const uint row0 = gid.x * rows_per_tg + sg * 4u;
        if (row0 >= N) return;
        const device uint* wrow0 = w + ulong(row0) * ulong(K >> 2);
        const device uchar* srow0 = s + ulong(row0) * ulong(G);
        float sums[4];
        v41_fp8_rows4(x, wrow0, srow0, K, lane, sums);
        if (lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint row = row0 + uint(r);
                if (row < N) {
                    y[ulong(row)] = OutT(sums[r]);
                }
            }
        }
        return;
    }

    if (mma_path) {
        // 8 simdgroups share the same 8 output rows and split K groups.
        const uint r0 = gid.x * 8u;
        const uint fm = v41_mma_fm(lane);
        const uint fn = v41_mma_fn(lane);
        const uint row = r0 + fm;
        const device uint* wrow = w + ulong(row) * ulong(K >> 2);
        const device uchar* srow = s + ulong(row) * ulong(G);

        simdgroup_matrix<float, 8, 8> acc =
            make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint g_per = (G + 7u) >> 3;
        const uint g_start = min(sg * g_per, G);
        const uint g_end = min(g_start + g_per, G);
        for (uint g = g_start; g < g_end; ++g) {
            const uint base = g * 32u;
            const uint2 wb = *reinterpret_cast<const device uint2*>(
                wrow + g * 8u + fn);
            float xa[4];
            float xb[4];
            const uint ta = t0 + fn;
            const uint tb = ta + 1u;
            if (ta < T) {
                v41_load_bf16x4(
                    x + ulong(ta) * ulong(K) + ulong(base) + 4u * fm, xa);
            } else {
                xa[0] = 0.0f; xa[1] = 0.0f; xa[2] = 0.0f; xa[3] = 0.0f;
            }
            if (tb < T) {
                v41_load_bf16x4(
                    x + ulong(tb) * ulong(K) + ulong(base) + 4u * fm, xb);
            } else {
                xb[0] = 0.0f; xb[1] = 0.0f; xb[2] = 0.0f; xb[3] = 0.0f;
            }
            const simdgroup_matrix<float, 8, 8> part =
                v41_fp8_mma8_part(wb.x, wb.y, xa, xb);
            const float sc = v41_e8m0_to_f32(srow[g]) * 256.0f;
            acc.thread_elements()[0] += part.thread_elements()[0] * sc;
            acc.thread_elements()[1] += part.thread_elements()[1] * sc;
        }

        red[sg * 64u + lane * 2u] = acc.thread_elements()[0];
        red[sg * 64u + lane * 2u + 1u] = acc.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                s0 += red[q * 64u + lane * 2u];
                s1 += red[q * 64u + lane * 2u + 1u];
            }
            const uint ta = t0 + fn;
            const uint tb = ta + 1u;
            if (ta < T) {
                y[ulong(ta) * ulong(N) + ulong(r0 + fm)] = OutT(s0);
            }
            if (tb < T) {
                y[ulong(tb) * ulong(N) + ulong(r0 + fm)] = OutT(s1);
            }
        }
        return;
    }

    // Compatible with both the legacy (N, ceil(T/8), 1) x 32-thread dispatch
    // and the 8-simdgroup (ceil(N/8), ceil(T/8), 1) x 256-thread geometry.
    const uint n = tg_size.x > 32u ? gid.x * 8u + sg : gid.x;
    if (n >= N) return;

    const device uint* wrow = w + ulong(n) * ulong(K >> 2);
    const device uchar* srow = s + ulong(n) * ulong(G);
    const bool k_vec = ((K & 15u) == 0u);

    // Single-token decode fast path: one scalar accumulator per lane instead
    // of acc[8], with 16-byte coalesced FP8 loads and inline dot products.
    // The K loop is 2x unrolled into acc0/acc1 for memory-level parallelism;
    // both T == 1 and T > 1 use the same pair-accumulate order so the verify
    // and no-spec paths stay bit-identical.
    if (T == 1u) {
        const device bfloat16_t* xr = x;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (k_vec) {
            uint k = lane * 16u;
            for (; k + 512u < K; k += 1024u) {
                const uint4 ww0 = *reinterpret_cast<const device uint4*>(
                    wrow + (k >> 2));
                const uint4 ww1 = *reinterpret_cast<const device uint4*>(
                    wrow + ((k + 512u) >> 2));
                const float sc0 = v41_e8m0_to_f32(srow[k >> 5]) * 256.0f;
                const float sc1 =
                    v41_e8m0_to_f32(srow[(k + 512u) >> 5]) * 256.0f;
                float xv[8];
                v41_load_bf16x8(xr + k, xv);
                float d0 = v41_fp8_dot4_h2(ww0.x, xv);
                d0 += v41_fp8_dot4_h2(ww0.y, xv + 4);
                v41_load_bf16x8(xr + k + 8u, xv);
                d0 += v41_fp8_dot4_h2(ww0.z, xv);
                d0 += v41_fp8_dot4_h2(ww0.w, xv + 4);
                v41_load_bf16x8(xr + k + 512u, xv);
                float d1 = v41_fp8_dot4_h2(ww1.x, xv);
                d1 += v41_fp8_dot4_h2(ww1.y, xv + 4);
                v41_load_bf16x8(xr + k + 520u, xv);
                d1 += v41_fp8_dot4_h2(ww1.z, xv);
                d1 += v41_fp8_dot4_h2(ww1.w, xv + 4);
                acc0 = fma(d0, sc0, acc0);
                acc1 = fma(d1, sc1, acc1);
            }
            for (; k < K; k += 512u) {
                const uint4 ww = *reinterpret_cast<const device uint4*>(
                    wrow + (k >> 2));
                const float sc = v41_e8m0_to_f32(srow[k >> 5]) * 256.0f;
                float xv[8];
                v41_load_bf16x8(xr + k, xv);
                float dot = v41_fp8_dot4_h2(ww.x, xv);
                dot += v41_fp8_dot4_h2(ww.y, xv + 4);
                v41_load_bf16x8(xr + k + 8u, xv);
                dot += v41_fp8_dot4_h2(ww.z, xv);
                dot += v41_fp8_dot4_h2(ww.w, xv + 4);
                acc0 = fma(dot, sc, acc0);
            }
        } else {
            for (uint k = lane; k < K; k += 32u) {
                const uint word = wrow[k >> 2];
                const uchar b = uchar((word >> ((k & 3u) * 8u)) & 0xFFu);
                const float sc = v41_e8m0_to_f32(srow[k >> 5]);
                acc0 = fma(v41_fp8_to_f32(b) * sc, float(xr[k]), acc0);
            }
        }
        const float sum = simd_sum(acc0 + acc1);
        if (lane == 0u) {
            y[ulong(n)] = OutT(sum);
        }
        return;
    }

    const uint rem = min(T - t0, 8u);
    if (rem <= 2u) {
        v41_mxfp8_linear_batch<2u, OutT, OutPtr>(
            x, wrow, srow, y, T, N, K, n, t0, lane, k_vec);
    } else if (rem <= 4u) {
        v41_mxfp8_linear_batch<4u, OutT, OutPtr>(
            x, wrow, srow, y, T, N, K, n, t0, lane, k_vec);
    } else {
        v41_mxfp8_linear_batch<8u, OutT, OutPtr>(
            x, wrow, srow, y, T, N, K, n, t0, lane, k_vec);
    }
}

kernel void mxfp8_linear_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    threadgroup float red[8 * 64];
    mxfp8_linear_impl<bfloat16_t>(x, w, s, y, T, N, K, red, gid, lane, sg, tg_size);
}

kernel void mxfp8_linear_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    BF_COHERENT_DEV device float* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    threadgroup float red[8 * 64];
    mxfp8_linear_impl<float>(x, w, s, y, T, N, K, red, gid, lane, sg, tg_size);
}

// ---------------------------------------------------------------------------
// mxfp8_dual_linear_bf16: fused T == 1 wq_a + wkv projections
// ---------------------------------------------------------------------------
// Grid: (ceil((NA + NB) / rows_per_tg), 1, 1), threadgroup (128, 1, 1) =
// 4 simdgroups x 4 rows = 16 rows/TG. Requires NA % 4 == 0, NB % 4 == 0,
// K % 32 == 0. Rows < NA read wq_a / write ya; rows >= NA read wkv / write yb.

kernel void mxfp8_dual_linear_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wa [[buffer(1)]],
    const device uchar* sa [[buffer(2)]],
    device bfloat16_t* ya [[buffer(3)]],
    const device uint* wb [[buffer(4)]],
    const device uchar* sb [[buffer(5)]],
    device bfloat16_t* yb [[buffer(6)]],
    constant uint& NA [[buffer(7)]],
    constant uint& NB [[buffer(8)]],
    constant uint& K [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint rows_per_tg = (tg_size.x >> 5) * 4u;
    const uint row0 = gid.x * rows_per_tg + sg * 4u;
    const uint total = NA + NB;
    if (row0 >= total) return;
    const uint G = K >> 5;
    float sums[4];
    if (row0 < NA) {
        v41_fp8_rows4(
            x,
            wa + ulong(row0) * ulong(K >> 2),
            sa + ulong(row0) * ulong(G),
            K, lane, sums);
        if (lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint row = row0 + uint(r);
                if (row < NA) ya[ulong(row)] = bfloat16_t(sums[r]);
            }
        }
    } else {
        const uint rb = row0 - NA;
        v41_fp8_rows4(
            x,
            wb + ulong(rb) * ulong(K >> 2),
            sb + ulong(rb) * ulong(G),
            K, lane, sums);
        if (lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint row = rb + uint(r);
                if (row < NB) yb[ulong(row)] = bfloat16_t(sums[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_wqb_rope_bf16: fused T == 1 wq_b projection + RoPE
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 16), 1, 1), threadgroup (128, 1, 1) = 4 simdgroups x 4
// rows. Requires N % 4 == 0, K % 32 == 0, HD % 4 == 0, RD <= HD,
// (HD - RD) % 4 == 0. Each 4-row tile is either entirely inside or entirely
// outside the RoPE tail, and (row0, row0+1), (row0+2, row0+3) are RoPE pairs.

kernel void mxfp8_wqb_rope_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    const device float* cos_t [[buffer(3)]],
    const device float* sin_t [[buffer(4)]],
    device bfloat16_t* y [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& HD [[buffer(8)]],
    constant uint& RD [[buffer(9)]],
    const device bfloat16_t* old_kv [[buffer(10)]],
    const device bfloat16_t* new_kv [[buffer(11)]],
    device bfloat16_t* dst [[buffer(12)]],
    constant uint& old_elems [[buffer(13)]],
    constant uint& new_elems [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint rows_per_tg = (tg_size.x >> 5) * 4u;
    const uint rows_tgs = (N + rows_per_tg - 1u) / rows_per_tg;
    if (gid.x >= rows_tgs) {
        const uint tid = sg * 32u + lane;
        const uint idx = (gid.x - rows_tgs) * tg_size.x + tid;
        const uint total = old_elems + new_elems;
        if (idx < total) {
            dst[idx] = (idx < old_elems)
                ? old_kv[idx]
                : new_kv[idx - old_elems];
        }
        return;
    }
    const uint row0 = gid.x * rows_per_tg + sg * 4u;
    if (row0 >= N) return;
    const uint G = K >> 5;
    float sums[4];
    v41_fp8_rows4(
        x,
        w + ulong(row0) * ulong(K >> 2),
        s + ulong(row0) * ulong(G),
        K, lane, sums);
    if (lane < 2u) {
        const uint r0 = row0 + 2u * lane;
        const uint r1 = r0 + 1u;
        if (r1 < N) {
            const float a = float(bfloat16_t(sums[2u * lane]));
            const float b = float(bfloat16_t(sums[2u * lane + 1u]));
            const uint dim = r0 % HD;
            if (HD >= RD && dim >= HD - RD) {
                const uint pair = dim >> 1;
                const uint rp = pair - ((HD - RD) >> 1);
                const float cs = cos_t[rp];
                const float sn = sin_t[rp];
                y[r0] = bfloat16_t(a * cs - b * sn);
                y[r1] = bfloat16_t(a * sn + b * cs);
            } else {
                y[r0] = bfloat16_t(a);
                y[r1] = bfloat16_t(b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_wob_hc_post_t1: fused T == 1 wo_b MXFP8 projection + hc_post_bf16
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 16), 1, 1), threadgroup (128, 1, 1) = 4 simdgroups x 4
// rows. Requires N % 4 == 0, K % 32 == 0, N == D. Writes the BF16 attention
// sub-output to `attn_sub` and the hyper-connection post update in-place to
// `h_out` (may alias `h_in`), matching `wo_b -> hc_post_bf16` bit-for-bit.

kernel void mxfp8_wob_hc_post_t1(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* attn_sub [[buffer(3)]],
    const device bfloat16_t* h_in [[buffer(4)]],
    const device float* post [[buffer(5)]],
    const device float* comb [[buffer(6)]],
    device bfloat16_t* h_out [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& K [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const uint rows_per_tg = (tg_size.x >> 5) * 4u;
    const uint row0 = gid.x * rows_per_tg + sg * 4u;
    if (row0 >= N) return;
    float sums[4];
    v41_fp8_rows4(
        x,
        w + ulong(row0) * ulong(K >> 2),
        s + ulong(row0) * ulong(K >> 5),
        K, lane, sums);
    if (lane < 4u) {
        const float s = (lane == 0u) ? sums[0]
            : ((lane == 1u) ? sums[1] : ((lane == 2u) ? sums[2] : sums[3]));
        const uint d = row0 + lane;
        if (d < N) {
            const float sv = float(bfloat16_t(s));
            attn_sub[d] = bfloat16_t(sv);
            const float h0 = float(h_in[d]);
            const float h1 = float(h_in[ulong(D) + d]);
            const float h2 = float(h_in[2ul * ulong(D) + d]);
            const float h3 = float(h_in[3ul * ulong(D) + d]);
            const float post0 = post[0];
            const float post1 = post[1];
            const float post2 = post[2];
            const float post3 = post[3];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float hsum =
                    comb[0ul * 4ul + uint(j)] * h0
                    + comb[1ul * 4ul + uint(j)] * h1
                    + comb[2ul * 4ul + uint(j)] * h2
                    + comb[3ul * 4ul + uint(j)] * h3;
                const float pv = (j == 0 ? post0
                    : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
                h_out[ulong(j) * ulong(D) + d] =
                    bfloat16_t(pv * sv + hsum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_woa_act_quant_bf16: fused T == 1 wo_a_grouped + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (ceil(G*R / 32), 1, 1), threadgroup (256, 1, 1) = 8 simdgroups x 4
// rows = 32 rows/TG (= one act_quant group). Requires G*R % 32 == 0,
// R % 32 == 0, K % 8 == 0. Each simdgroup reads 4 BF16 weight rows with one
// shared activation load, writes BF16-rounded sums into threadgroup memory,
// then simdgroup 0 runs the exact 32-lane act_quant and writes `yq` directly.

kernel void mxfp8_woa_act_quant_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    device bfloat16_t* yq [[buffer(3)]],
    constant uint& G [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row_base = gid.x * 32u;
    const uint row0 = row_base + sg * 4u;
    const uint g = row0 / R;
    const uint r0 = row0 - g * R;
    const device bfloat16_t* xr = x + ulong(g) * ulong(K);
    const device bfloat16_t* wbase =
        w + (ulong(g) * ulong(R) + ulong(r0)) * ulong(K);
    threadgroup float yb[32];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 2
    for (uint k = lane * 8u; k < K; k += 256u) {
        float xv[8];
        v41_load_bf16x8(xr + k, xv);
        float w0[8], w1[8], w2[8], w3[8];
        v41_load_bf16x8(wbase + k, w0);
        v41_load_bf16x8(wbase + ulong(K) + k, w1);
        v41_load_bf16x8(wbase + 2ul * ulong(K) + k, w2);
        v41_load_bf16x8(wbase + 3ul * ulong(K) + k, w3);
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 = fma(w0[j], xv[j], d0);
            d1 = fma(w1[j], xv[j], d1);
            d2 = fma(w2[j], xv[j], d2);
            d3 = fma(w3[j], xv[j], d3);
        }
        acc[0] += d0;
        acc[1] += d1;
        acc[2] += d2;
        acc[3] += d3;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            const float b = float(bfloat16_t(sum));
            yb[sg * 4u + uint(r)] = b;
            y[row0 + uint(r)] = bfloat16_t(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float qv = v41_act_quant_group32(yb[lane]);
        yq[row_base + lane] = bfloat16_t(qv);
    }
}

// ---------------------------------------------------------------------------
// mxfp8_linear_bf16_mma: tiled simdgroup_matrix MXFP8 MMA GEMM
// ---------------------------------------------------------------------------
// Y[T, N] = X[T, K] @ dequant(W[N, K/4], S[N, K/32])^T for prefill / wide
// batches (T >= 16, K % 32 == 0).
//
// Grid: (ceil(N/32), ceil(T/32), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Tile geometry: TILE_M = 32, TILE_N = 32, TILE_K = 32, which matches the
// MXFP8 group_size = 32 exactly (one E8M0 scale per output row per K tile).
// The 4 simdgroups are arranged 2x2; each owns a 16x16 output sub-tile stored
// as 2x2 simdgroup_matrix<float, 8, 8> accumulators.

constant constexpr uint V41_MMA_BM = 32u;
constant constexpr uint V41_MMA_BN = 32u;
constant constexpr uint V41_MMA_BK = 32u;
constant constexpr uint V41_MMA_STRIDE = 32u;
constant constexpr uint V41_MMA_THREADS = 128u;

kernel void mxfp8_linear_bf16_mma(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)lane;
    const uint m0 = gid.y * V41_MMA_BM;
    const uint n0 = gid.x * V41_MMA_BN;
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

    // uint4-backed threadgroup storage guarantees 16-byte alignment for both
    // the vectorized staging copies and simdgroup_load / simdgroup_store.
    //   sh_a: 32 * 32 * 2 = 2048 bytes = 128 uint4
    //   sh_b: 32 * 32 * 2 = 2048 bytes = 128 uint4
    //   sh_c: 32 * 32 * 4 = 4096 bytes = 256 uint4
    threadgroup uint4 sh_a_raw[128];
    threadgroup uint4 sh_b_raw[128];
    threadgroup uint4 sh_c_raw[256];
    threadgroup bfloat* sh_a = reinterpret_cast<threadgroup bfloat*>(sh_a_raw);
    threadgroup bfloat* sh_b = reinterpret_cast<threadgroup bfloat*>(sh_b_raw);
    threadgroup float* sh_c = reinterpret_cast<threadgroup float*>(sh_c_raw);

    simdgroup_matrix<float, 8, 8> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint G = K >> 5;

    for (uint k0 = 0u; k0 < K; k0 += V41_MMA_BK) {
        // ---- Stage A tile: sh_a[m_local][k_local] = X[m0+m][k0+k] ----
        // 32x32 bf16 = 128 uint4 chunks, exactly one chunk per thread.
        {
            const uint r = tid >> 2;
            const uint c8 = (tid & 3u) * 8u;
            const uint gr = m0 + r;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                sh_a + r * V41_MMA_STRIDE + c8);
            if (gr < T) {
                const device uint4* srcp = reinterpret_cast<const device uint4*>(
                    x + ulong(gr) * ulong(K) + ulong(k0) + ulong(c8));
                *dst = *srcp;
            } else {
                *dst = uint4(0u, 0u, 0u, 0u);
            }
        }

        // ---- Stage B tile: dequant W into sh_b[k_local][n_local] ----
        // Transposing during the copy lets simdgroup_load read contiguous
        // rows for the A * B MMA (no transpose=true needed).
        {
            const uint r = tid >> 2;
            const uint kc8 = (tid & 3u) * 8u;
            const uint gr = n0 + r;
            if (gr < N) {
                const device uint* wrow = w + ulong(gr) * ulong(K >> 2);
                const uint2 ww = *reinterpret_cast<const device uint2*>(
                    wrow + (k0 >> 2) + (kc8 >> 2));
                const float sc = v41_e8m0_to_f32(
                    s[ulong(gr) * ulong(G) + ulong(k0 >> 5)]);
                float wv[8];
                v41_fp8_decode4(ww.x, wv);
                v41_fp8_decode4(ww.y, wv + 4);
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    // FP8 E4M3FN has 3 mantissa bits; bfloat has 7 mantissa
                    // bits and the same 8-bit exponent range as E8M0, so this
                    // product is exact in bfloat for every normal FP8 x E8M0.
                    sh_b[(kc8 + j) * V41_MMA_STRIDE + r] = bfloat(wv[j] * sc);
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    sh_b[(kc8 + j) * V41_MMA_STRIDE + r] = bfloat(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- K-tile MMA: 4 unrolled k_sub steps of 8 ----
        #pragma unroll
        for (uint kk = 0u; kk < V41_MMA_BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1;
            simdgroup_load(
                a0, sh_a + (sg_row + 0u) * V41_MMA_STRIDE + kk,
                V41_MMA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(
                a1, sh_a + (sg_row + 8u) * V41_MMA_STRIDE + kk,
                V41_MMA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(
                b0, sh_b + kk * V41_MMA_STRIDE + (sg_col + 0u),
                V41_MMA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(
                b1, sh_b + kk * V41_MMA_STRIDE + (sg_col + 8u),
                V41_MMA_STRIDE, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- Store accumulators into sh_c and write valid outputs ----
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(
                acc[i][j],
                sh_c + (sg_row + uint(i) * 8u) * V41_MMA_STRIDE +
                    (sg_col + uint(j) * 8u),
                V41_MMA_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint it = 0u; it < 8u; ++it) { // 32*32 / 128 = 8 outputs/thread
        const uint idx = tid + it * V41_MMA_THREADS;
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gr = m0 + r;
        const uint gc = n0 + c;
        if (gr < T && gc < N) {
            y[ulong(gr) * ulong(N) + ulong(gc)] =
                bfloat16_t(sh_c[r * V41_MMA_STRIDE + c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Routed MXFP4 expert gate/up projections + SwiGLU + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (ceil(N/32), R, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each threadgroup computes 32 output rows for one (token_idx[r], expert_idx[r])
// route.  Each simdgroup computes 4 of those rows, then simdgroup 0 applies
// SwiGLU and the 32-lane act_quant group across the 32 rows.

template <bool PS3>
inline void v41_gate_up_impl(
    const device bfloat16_t* x,
    const device uint* w1,
    const device uchar* s1,
    const device uint* w3,
    const device uchar* s3,
    uint token,
    uint expert,
    uint n0,
    uint N,
    uint K,
    uint lane,
    uint sg,
    bool use_rows4,
    float limit,
    threadgroup float* tg_gate,
    threadgroup float* tg_up)
{
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3; // uint32 words per MXFP4 row

    if (use_rows4) {
        const uint row0 = n0 + sg * 4u;
        if (row0 < N) {
            const ulong base_row = ulong(expert) * ulong(N) + ulong(row0);
            const device uint* w1r = w1 + base_row * ulong(wpr);
            const device uint* w3r = w3 + base_row * ulong(wpr);
            const device uchar* s1r =
                s1 + base_row * ulong(PS3 ? pcols : G);
            const device uchar* s3r =
                s3 + base_row * ulong(PS3 ? pcols : G);
            const device bfloat16_t* xr = x + ulong(token) * ulong(K);
            float gs[4];
            float us[4];
            v41_fp4_gate_up_rows4<PS3>(
                xr, w1r, w3r, s1r, s3r, K, G, pcols, wpr, lane, gs, us);
            if (lane == 0u) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint row_local = sg * 4u + uint(r);
                    if (row0 + uint(r) < N) {
                        tg_gate[row_local] = gs[r];
                        tg_up[row_local] = us[r];
                    }
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        const uint row_local = sg * 4u + h;
        const uint row = n0 + row_local;
        if (row >= N) continue;

        const ulong base_row = ulong(expert) * ulong(N) + ulong(row);
        const device uint* w1r = w1 + base_row * ulong(wpr);
        const device uint* w3r = w3 + base_row * ulong(wpr);
        const device uchar* s1r = s1 + base_row * ulong(PS3 ? pcols : G);
        const device uchar* s3r = s3 + base_row * ulong(PS3 ? pcols : G);
        const device bfloat16_t* xr = x + ulong(token) * ulong(K);

        float gdot = 0.0f;
        float udot = 0.0f;
        if ((K & 31u) == 0u) {
            // One uint4 = 16 bytes = 32 FP4 nibbles = exactly one MXFP4
            // scale group, so the E8M0 (or packed ps3) scale is unpacked once
            // per 32 elements and loads are fully coalesced 16-byte reads.
            for (uint k = lane * 32u; k < K; k += 1024u) {
                const uint4 w1_4 = *reinterpret_cast<const device uint4*>(
                    w1r + (k >> 3));
                const uint4 w3_4 = *reinterpret_cast<const device uint4*>(
                    w3r + (k >> 3));
                const uint g = k >> 5;
                const float sc1 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s1r, g) : s1r[g]) * 16384.0f;
                const float sc3 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s3r, g) : s3r[g]) * 16384.0f;
                float xv[8];
                v41_load_bf16x8(xr + k, xv);
                float d1 = v41_fp4_dot8_h2(w1_4.x, xv);
                float d3 = v41_fp4_dot8_h2(w3_4.x, xv);
                v41_load_bf16x8(xr + k + 8u, xv);
                d1 += v41_fp4_dot8_h2(w1_4.y, xv);
                d3 += v41_fp4_dot8_h2(w3_4.y, xv);
                v41_load_bf16x8(xr + k + 16u, xv);
                d1 += v41_fp4_dot8_h2(w1_4.z, xv);
                d3 += v41_fp4_dot8_h2(w3_4.z, xv);
                v41_load_bf16x8(xr + k + 24u, xv);
                d1 += v41_fp4_dot8_h2(w1_4.w, xv);
                d3 += v41_fp4_dot8_h2(w3_4.w, xv);
                gdot = fma(d1, sc1, gdot);
                udot = fma(d3, sc3, udot);
            }
        } else {
            for (uint k = lane * 8u; k < K; k += 256u) {
                const uint w1_word = w1r[k >> 3];
                const uint w3_word = w3r[k >> 3];
                const uint g = k >> 5;
                const float sc1 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s1r, g) : s1r[g]) * 16384.0f;
                const float sc3 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s3r, g) : s3r[g]) * 16384.0f;
                float xv[8];
                v41_load_bf16x8(xr + k, xv);
                gdot = fma(v41_fp4_dot8_h2(w1_word, xv), sc1, gdot);
                udot = fma(v41_fp4_dot8_h2(w3_word, xv), sc3, udot);
            }
        }
        const float gsum = simd_sum(gdot);
        const float usum = simd_sum(udot);
        if (lane == 0u) {
            tg_gate[row_local] = gsum;
            tg_up[row_local] = usum;
        }
    }
}

inline void v41_gate_up_finish(
    float route_weight,
    device bfloat16_t* y,
    uint r,
    uint n0,
    uint N,
    uint lane,
    float limit,
    threadgroup float* tg_gate,
    threadgroup float* tg_up)
{
    const uint n = n0 + lane;
    float hval = 0.0f;
    if (n < N) {
        float gate = float(bfloat16_t(tg_gate[lane]));
        float up = float(bfloat16_t(tg_up[lane]));
        if (limit > 0.0f) {
            gate = min(gate, limit);
            up = clamp(up, -limit, limit);
        }
        const float neg_sig = 1.0f / (1.0f + metal::precise::exp(abs(gate)));
        const float sig = gate < 0.0f ? neg_sig : 1.0f - neg_sig;
        hval = float(bfloat16_t((gate * sig) * up));
    }
    const float qv = v41_act_quant_group32(hval * route_weight);
    if (n < N) {
        y[ulong(r) * ulong(N) + ulong(n)] = bfloat16_t(qv);
    }
}

kernel void mxfp4_expert_gate_up_swiglu(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    const device uint* token_idx [[buffer(5)]],
    const device uint* expert_idx [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& K [[buffer(10)]],
    constant uint& E [[buffer(11)]],
    constant float& swiglu_limit [[buffer(12)]],
    const device float* gate_w [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    const uint r = gid.y;
    const uint token = token_idx[r];
    const uint expert = expert_idx[r];
    if (token >= T || expert >= E) return;

    const uint n0 = gid.x * 32u;
    threadgroup float tg_gate[32];
    threadgroup float tg_up[32];
    const bool use_rows4 =
        (T == 1u) && ((N & 3u) == 0u) && ((K & 31u) == 0u);

    v41_gate_up_impl<false>(x, w1, s1, w3, s3, token, expert, n0,
                            N, K, lane, sg, use_rows4, swiglu_limit,
                            tg_gate, tg_up);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        v41_gate_up_finish(
            gate_w[r], y, r, n0, N, lane, swiglu_limit, tg_gate, tg_up);
    }
}

kernel void mxfp4_expert_gate_up_swiglu_ps3(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    const device uint* token_idx [[buffer(5)]],
    const device uint* expert_idx [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& K [[buffer(10)]],
    constant uint& E [[buffer(11)]],
    constant float& swiglu_limit [[buffer(12)]],
    const device float* gate_w [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    const uint r = gid.y;
    const uint token = token_idx[r];
    const uint expert = expert_idx[r];
    if (token >= T || expert >= E) return;

    const uint n0 = gid.x * 32u;
    threadgroup float tg_gate[32];
    threadgroup float tg_up[32];
    const bool use_rows4 =
        (T == 1u) && ((N & 3u) == 0u) && ((K & 31u) == 0u);

    v41_gate_up_impl<true>(x, w1, s1, w3, s3, token, expert, n0,
                           N, K, lane, sg, use_rows4, swiglu_limit,
                           tg_gate, tg_up);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        v41_gate_up_finish(
            gate_w[r], y, r, n0, N, lane, swiglu_limit, tg_gate, tg_up);
    }
}

// ---------------------------------------------------------------------------
// Expert-grouped MXFP4 expert gate/up + SwiGLU + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (ceil(N/32), R, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each threadgroup owns group g (a unique expert id) and reads that expert's
// weight rows ONCE, dotting them against all m <= 8 tokens routed to it in
// registers. Group metadata comes from group_routes_by_expert.

// Compile-time BM dispatch body for expert-grouped gate/up. All local
// accumulator/token arrays are indexed only by compile-time constants so the
// Metal compiler keeps them in registers (no device stack spilling).
template <bool PS3, uint BM>
inline void v41_gate_up_grouped_batch(
    const device bfloat16_t* x,
    const device uint* w1,
    const device uchar* s1,
    const device uint* w3,
    const device uchar* s3,
    const device uint* grp_tokens,
    uint n0,
    uint N,
    uint K,
    uint g,
    uint m,
    uint expert,
    uint lane,
    uint sg,
    bool use_rows4,
    threadgroup float* tg_gate,
    threadgroup float* tg_up)
{
    // Single-token group: reuse the scalar T == 1 kernel body verbatim.
    if (BM == 1u) {
        v41_gate_up_impl<PS3>(
            x, w1, s1, w3, s3, grp_tokens[g * 8u], expert, n0,
            N, K, lane, sg, use_rows4, 0.0f, tg_gate, tg_up);
        return;
    }

    uint toks[BM];
    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        const uint qq = (q < m) ? q : 0u;
        toks[q] = grp_tokens[g * 8u + qq];
    }

    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const bool k_aligned = ((K & 31u) == 0u);

    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        const uint row_local = sg * 4u + h;
        const uint row = n0 + row_local;
        if (row >= N) continue;

        const ulong base_row = ulong(expert) * ulong(N) + ulong(row);
        const device uint* w1r = w1 + base_row * ulong(wpr);
        const device uint* w3r = w3 + base_row * ulong(wpr);
        const device uchar* s1r = s1 + base_row * ulong(PS3 ? pcols : G);
        const device uchar* s3r = s3 + base_row * ulong(PS3 ? pcols : G);

        float gdot[BM];
        float udot[BM];
        #pragma unroll
        for (uint q = 0u; q < BM; ++q) {
            gdot[q] = 0.0f;
            udot[q] = 0.0f;
        }
        if (k_aligned) {
            for (uint k = lane * 32u; k < K; k += 1024u) {
                const uint4 w1_4 = *reinterpret_cast<const device uint4*>(
                    w1r + (k >> 3));
                const uint4 w3_4 = *reinterpret_cast<const device uint4*>(
                    w3r + (k >> 3));
                const uint gi = k >> 5;
                const float sc1 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s1r, gi) : s1r[gi]);
                const float sc3 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s3r, gi) : s3r[gi]);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float gw[8];
                    float uw[8];
                    v41_fp4_decode8_scaled(
                        v41_uint4_get(w1_4, c), sc1, gw);
                    v41_fp4_decode8_scaled(
                        v41_uint4_get(w3_4, c), sc3, uw);
                    #pragma unroll
                    for (uint q = 0u; q < BM; ++q) {
                        float xv[8];
                        v41_load_bf16x8(
                            x + ulong(toks[q]) * ulong(K) + ulong(k) +
                                ulong(c) * 8u,
                            xv);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            gdot[q] = fma(gw[j], xv[j], gdot[q]);
                            udot[q] = fma(uw[j], xv[j], udot[q]);
                        }
                    }
                }
            }
        } else {
            for (uint k = lane * 8u; k < K; k += 256u) {
                const uint w1_word = w1r[k >> 3];
                const uint w3_word = w3r[k >> 3];
                const uint gi = k >> 5;
                const float sc1 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s1r, gi) : s1r[gi]);
                const float sc3 = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(s3r, gi) : s3r[gi]);
                float gw[8];
                float uw[8];
                v41_fp4_decode8_scaled(w1_word, sc1, gw);
                v41_fp4_decode8_scaled(w3_word, sc3, uw);
                #pragma unroll
                for (uint q = 0u; q < BM; ++q) {
                    float xv[8];
                    v41_load_bf16x8(
                        x + ulong(toks[q]) * ulong(K) + ulong(k), xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        gdot[q] = fma(gw[j], xv[j], gdot[q]);
                        udot[q] = fma(uw[j], xv[j], udot[q]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint q = 0u; q < BM; ++q) {
            const float gsum = simd_sum(gdot[q]);
            const float usum = simd_sum(udot[q]);
            if (lane == 0u && q < m) {
                tg_gate[q * 32u + row_local] = gsum;
                tg_up[q * 32u + row_local] = usum;
            }
        }
    }
}

// Register-direct 8x8 MMA path for expert-grouped gate/up (m >= 2).
// 8 simdgroups = 4 row-tiles of 8 rows x 2 K-splits; each lane loads only
// its two token rows (fn, fn+1) and shares them across all 8 output rows.
template <bool PS3>
inline void v41_gate_up_grouped_mma(
    const device bfloat16_t* x,
    const device uint* w1,
    const device uchar* s1,
    const device uint* w3,
    const device uchar* s3,
    const device uint* grp_tokens,
    uint n0,
    uint N,
    uint K,
    uint g,
    uint m,
    uint expert,
    uint lane,
    uint sg,
    threadgroup float* tg_gate,
    threadgroup float* tg_up,
    threadgroup float* red_gate,
    threadgroup float* red_up)
{
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const uint row_tile = sg >> 1;
    const uint ks = sg & 1u;
    const uint fm = v41_mma_fm(lane);
    const uint fn = v41_mma_fn(lane);
    const uint row = n0 + row_tile * 8u + fm;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(row);
    const device uint* w1r = w1 + base_row * ulong(wpr);
    const device uint* w3r = w3 + base_row * ulong(wpr);
    const device uchar* s1r = s1 + base_row * ulong(PS3 ? pcols : G);
    const device uchar* s3r = s3 + base_row * ulong(PS3 ? pcols : G);

    const uint qa = (fn < m) ? fn : (m - 1u);
    const uint qb = (fn + 1u < m) ? (fn + 1u) : (m - 1u);
    const device bfloat16_t* xa_row =
        x + ulong(grp_tokens[g * 8u + qa]) * ulong(K);
    const device bfloat16_t* xb_row =
        x + ulong(grp_tokens[g * 8u + qb]) * ulong(K);

    simdgroup_matrix<float, 8, 8> gacc =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> uacc =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint g_per = (G + 1u) >> 1;
    const uint g_start = min(ks * g_per, G);
    const uint g_end = min(g_start + g_per, G);
    for (uint gi = g_start; gi < g_end; ++gi) {
        const uint base = gi * 32u;
        const uint widx = (base >> 3) + (fn >> 1);
        const uint w1p = w1r[widx];
        const uint w3p = w3r[widx];
        float xa[4];
        float xb[4];
        v41_load_bf16x4(xa_row + ulong(base) + 4u * fm, xa);
        v41_load_bf16x4(xb_row + ulong(base) + 4u * fm, xb);
        const simdgroup_matrix<float, 8, 8> gpart =
            v41_fp4_mma8_part(w1p, xa, xb);
        const simdgroup_matrix<float, 8, 8> upart =
            v41_fp4_mma8_part(w3p, xa, xb);
        const float sc1 = v41_e8m0_to_f32(
            PS3 ? v41_unpack_ps3_scale(s1r, gi) : s1r[gi]) * 16384.0f;
        const float sc3 = v41_e8m0_to_f32(
            PS3 ? v41_unpack_ps3_scale(s3r, gi) : s3r[gi]) * 16384.0f;
        gacc.thread_elements()[0] += gpart.thread_elements()[0] * sc1;
        gacc.thread_elements()[1] += gpart.thread_elements()[1] * sc1;
        uacc.thread_elements()[0] += upart.thread_elements()[0] * sc3;
        uacc.thread_elements()[1] += upart.thread_elements()[1] * sc3;
    }

    const uint row_local = row_tile * 8u + fm;
    const uint i0 = fn * 32u + row_local;
    const uint i1 = (fn + 1u) * 32u + row_local;
    if (ks == 0u) {
        tg_gate[i0] = gacc.thread_elements()[0];
        tg_gate[i1] = gacc.thread_elements()[1];
        tg_up[i0] = uacc.thread_elements()[0];
        tg_up[i1] = uacc.thread_elements()[1];
    } else {
        red_gate[i0] = gacc.thread_elements()[0];
        red_gate[i1] = gacc.thread_elements()[1];
        red_up[i0] = uacc.thread_elements()[0];
        red_up[i1] = uacc.thread_elements()[1];
    }
}

template <bool PS3>
inline void v41_gate_up_grouped_impl(
    const device bfloat16_t* x,
    const device uint* w1,
    const device uchar* s1,
    const device uint* w3,
    const device uchar* s3,
    const device uint* grp_expert,
    const device uint* grp_count,
    const device uint* grp_tokens,
    const device uint* grp_routes,
    const device float* gate_w,
    device bfloat16_t* y,
    uint n0,
    uint N,
    uint K,
    uint E,
    uint T,
    uint g,
    uint lane,
    uint sg,
    float limit,
    threadgroup float* tg_gate,
    threadgroup float* tg_up,
    threadgroup float* red_gate,
    threadgroup float* red_up)
{
    const uint m = grp_count[g];
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;

    const bool mma_path =
        (m >= 2u) && ((K & 31u) == 0u) && (n0 + 32u <= N);
    const bool use_rows4 =
        (T == 1u) && ((N & 3u) == 0u) && ((K & 31u) == 0u);
    if (mma_path) {
        v41_gate_up_grouped_mma<PS3>(
            x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
            lane, sg, tg_gate, tg_up, red_gate, red_up);
    } else {
        if (m == 1u) {
            v41_gate_up_grouped_batch<PS3, 1u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, use_rows4, tg_gate, tg_up);
        } else if (m == 2u) {
            v41_gate_up_grouped_batch<PS3, 2u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, false, tg_gate, tg_up);
        } else if (m == 3u) {
            v41_gate_up_grouped_batch<PS3, 3u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, false, tg_gate, tg_up);
        } else if (m <= 4u) {
            v41_gate_up_grouped_batch<PS3, 4u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, false, tg_gate, tg_up);
        } else if (m <= 6u) {
            v41_gate_up_grouped_batch<PS3, 6u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, false, tg_gate, tg_up);
        } else {
            v41_gate_up_grouped_batch<PS3, 8u>(
                x, w1, s1, w3, s3, grp_tokens, n0, N, K, g, m, expert,
                lane, sg, false, tg_gate, tg_up);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mma_path) {
        const uint tid = sg * 32u + lane;
        tg_gate[tid] += red_gate[tid];
        tg_up[tid] += red_up[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < m) {
        const uint q = sg;
        const uint n = n0 + lane;
        const uint r = grp_routes[g * 8u + q];
        const float rw = gate_w[r];
        float hval = 0.0f;
        if (n < N) {
            const uint idx = q * 32u + lane;
            float gate = float(bfloat16_t(tg_gate[idx]));
            float up = float(bfloat16_t(tg_up[idx]));
            if (limit > 0.0f) {
                gate = min(gate, limit);
                up = clamp(up, -limit, limit);
            }
            const float neg_sig =
                1.0f / (1.0f + metal::precise::exp(abs(gate)));
            const float sig = gate < 0.0f ? neg_sig : 1.0f - neg_sig;
            hval = float(bfloat16_t((gate * sig) * up));
        }
        const float qv = v41_act_quant_group32(hval * rw);
        if (n < N) {
            y[ulong(r) * ulong(N) + ulong(n)] = bfloat16_t(qv);
        }
    }
}

kernel void mxfp4_expert_gate_up_swiglu_grouped(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    const device uint* grp_expert [[buffer(5)]],
    const device uint* grp_count [[buffer(6)]],
    const device uint* grp_tokens [[buffer(7)]],
    const device uint* grp_routes [[buffer(8)]],
    device bfloat16_t* y [[buffer(9)]],
    constant uint& T [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant uint& K [[buffer(12)]],
    constant uint& E [[buffer(13)]],
    constant float& swiglu_limit [[buffer(14)]],
    const device float* gate_w [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    const uint g = gid.y;
    threadgroup float tg_gate[8 * 32];
    threadgroup float tg_up[8 * 32];
    threadgroup float red_gate[8 * 32];
    threadgroup float red_up[8 * 32];
    v41_gate_up_grouped_impl<false>(
        x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
        gate_w, y, gid.x * 32u, N, K, E, T, g, lane, sg, swiglu_limit,
        tg_gate, tg_up, red_gate, red_up);
}

kernel void mxfp4_expert_gate_up_swiglu_grouped_ps3(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    const device uint* grp_expert [[buffer(5)]],
    const device uint* grp_count [[buffer(6)]],
    const device uint* grp_tokens [[buffer(7)]],
    const device uint* grp_routes [[buffer(8)]],
    device bfloat16_t* y [[buffer(9)]],
    constant uint& T [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant uint& K [[buffer(12)]],
    constant uint& E [[buffer(13)]],
    constant float& swiglu_limit [[buffer(14)]],
    const device float* gate_w [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    const uint g = gid.y;
    threadgroup float tg_gate[8 * 32];
    threadgroup float tg_up[8 * 32];
    threadgroup float red_gate[8 * 32];
    threadgroup float red_up[8 * 32];
    v41_gate_up_grouped_impl<true>(
        x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
        gate_w, y, gid.x * 32u, N, K, E, T, g, lane, sg, swiglu_limit,
        tg_gate, tg_up, red_gate, red_up);
}

// ---------------------------------------------------------------------------
// Routed MXFP4 expert down projection, weighted, FP32 output [R, N]
// ---------------------------------------------------------------------------
// Grid: (ceil(N/8), R, 1), threadgroup: (256, 1, 1) = 8 simdgroups, one row each.
// Input H is [R, K] BF16 (the gate_up_swiglu output for pair r); pair r reads
// expert_idx[r] and routing weight[route_idx[r]].

template <bool PS3>
inline void v41_down_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* expert_idx,
    device float* y,
    uint N,
    uint K,
    uint E,
    uint3 gid,
    uint lane,
    uint sg)
{
    const uint r = gid.y;
    const uint n = gid.x * 8u + sg;
    if (n >= N) return;
    const uint expert = expert_idx[r];
    if (expert >= E) return;

    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(n);
    const device uint* wrow = w2 + base_row * ulong(wpr);
    const device uchar* srow = s2 + base_row * ulong(PS3 ? pcols : G);
    const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);

    float dot = 0.0f;
    if ((K & 31u) == 0u) {
        for (uint k = lane * 32u; k < K; k += 1024u) {
            const uint4 w2_4 = *reinterpret_cast<const device uint4*>(
                wrow + (k >> 3));
            const uint g = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, g) : srow[g]) * 16384.0f;
            float xv[8];
            v41_load_bf16x8(hr + k, xv);
            float d = v41_fp4_dot8_h2(w2_4.x, xv);
            v41_load_bf16x8(hr + k + 8u, xv);
            d += v41_fp4_dot8_h2(w2_4.y, xv);
            v41_load_bf16x8(hr + k + 16u, xv);
            d += v41_fp4_dot8_h2(w2_4.z, xv);
            v41_load_bf16x8(hr + k + 24u, xv);
            d += v41_fp4_dot8_h2(w2_4.w, xv);
            dot = fma(d, sc, dot);
        }
    } else {
        for (uint k = lane * 8u; k < K; k += 256u) {
            const uint word = wrow[k >> 3];
            const uint g = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, g) : srow[g]) * 16384.0f;
            float xv[8];
            v41_load_bf16x8(hr + k, xv);
            dot = fma(v41_fp4_dot8_h2(word, xv), sc, dot);
        }
    }
    const float sum = simd_sum(dot);
    if (lane == 0u) {
        y[ulong(r) * ulong(N) + ulong(n)] = sum;
    }
}

// Decode fast path for small route batches (T = 1..8 at topk <= 8, R <= 64).
// Each of the 8 simdgroups owns its own output row (`n = n0 + sg`): one
// 16-byte `uint4` load covers exactly one 32-element MXFP4 scale group, the
// scale is unpacked once per group, and there is no threadgroup shared memory
// or barrier (just a simd_sum + lane-0 store).

template <bool PS3>
inline void v41_down_small_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* expert_idx,
    device float* y,
    uint N,
    uint K,
    uint E,
    uint3 gid,
    uint lane,
    uint sg)
{
    const uint r = gid.y;
    const uint n = gid.x * 8u + sg;
    if (n >= N) return;
    const uint expert = expert_idx[r];
    if (expert >= E) return;

    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(n);
    const device uint* wrow = w2 + base_row * ulong(wpr);
    const device uchar* srow = s2 + base_row * ulong(PS3 ? pcols : G);
    const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);

    float acc = 0.0f;
    if ((K & 31u) == 0u) {
        for (uint k = lane * 32u; k < K; k += 1024u) {
            const uint4 w2_4 = *reinterpret_cast<const device uint4*>(
                wrow + (k >> 3));
            const uint g = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, g) : srow[g]) * 16384.0f;
            float xv[8];
            v41_load_bf16x8(hr + k, xv);
            float dot = v41_fp4_dot8_h2(w2_4.x, xv);
            v41_load_bf16x8(hr + k + 8u, xv);
            dot += v41_fp4_dot8_h2(w2_4.y, xv);
            v41_load_bf16x8(hr + k + 16u, xv);
            dot += v41_fp4_dot8_h2(w2_4.z, xv);
            v41_load_bf16x8(hr + k + 24u, xv);
            dot += v41_fp4_dot8_h2(w2_4.w, xv);
            acc = fma(dot, sc, acc);
        }
    } else {
        for (uint k = lane * 8u; k < K; k += 256u) {
            const uint word = wrow[k >> 3];
            const uint g = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, g) : srow[g]) * 16384.0f;
            float xv[8];
            v41_load_bf16x8(hr + k, xv);
            acc = fma(v41_fp4_dot8_h2(word, xv), sc, acc);
        }
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(r) * ulong(N) + ulong(n)] = total;
    }
}

kernel void mxfp4_expert_down_weighted(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& R [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    if (R <= 64u) {
        v41_down_small_impl<false>(
            h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
    } else {
        v41_down_impl<false>(
            h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
    }
}

kernel void mxfp4_expert_down_weighted_ps3(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& R [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    if (R <= 64u) {
        v41_down_small_impl<true>(
            h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
    } else {
        v41_down_impl<true>(
            h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
    }
}

// T == 1 / small-route rows4 fast path: grid (ceil(N/32), R, 1),
// threadgroup (256, 1, 1) = 8 simdgroups x 4 output rows = 32 rows/TG.
template <bool PS3>
inline void v41_down_rows4_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* expert_idx,
    device float* y,
    uint N,
    uint K,
    uint E,
    uint3 gid,
    uint lane,
    uint sg)
{
    const uint r = gid.y;
    const uint row0 = gid.x * 32u + sg * 4u;
    if (row0 >= N) return;
    const uint expert = expert_idx[r];
    if (expert >= E) return;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wstride = K >> 3;
    const uint sstride = PS3 ? pcols : G;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(row0);
    const device uint* wrow0 = w2 + base_row * ulong(wstride);
    const device uchar* srow0 = s2 + base_row * ulong(sstride);
    const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);
    float sums[4];
    v41_fp4_rows4<PS3>(
        hr, wrow0, srow0, K, G, pcols, wstride, lane, sums);
    if (lane == 0u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint row = row0 + uint(i);
            if (row < N) {
                y[ulong(r) * ulong(N) + ulong(row)] = sums[i];
            }
        }
    }
}

kernel void mxfp4_expert_down_weighted_rows4(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& R [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)R;
    v41_down_rows4_impl<false>(
        h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
}

kernel void mxfp4_expert_down_weighted_rows4_ps3(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& E [[buffer(7)]],
    constant uint& R [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)R;
    v41_down_rows4_impl<true>(
        h_in, w2, s2, expert_idx, y, N, K, E, gid, lane, sg);
}

// ---------------------------------------------------------------------------
// Expert-grouped MXFP4 expert down projection, weighted, FP32 output [R, N]
// ---------------------------------------------------------------------------
// Grid: (ceil(N/8), R, 1), threadgroup: (256, 1, 1) = 8 simdgroups, one
// output row per simdgroup. Each weight row is read once and dotted against
// all m <= 8 routes in the group. Zero shared memory, zero barrier.

template <bool PS3, uint BM>
inline void v41_down_grouped_batch(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* grp_routes,
    device float* y,
    uint n,
    uint N,
    uint K,
    uint g,
    uint m,
    uint expert,
    uint lane,
    uint sg)
{
    (void)sg;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(n);
    const device uint* wrow = w2 + base_row * ulong(wpr);
    const device uchar* srow = s2 + base_row * ulong(PS3 ? pcols : G);
    const bool k_aligned = ((K & 31u) == 0u);

    if (BM == 1u) {
        const uint r = grp_routes[g * 8u];
        const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);
        float dot0 = 0.0f;
        if (k_aligned) {
            for (uint k = lane * 32u; k < K; k += 1024u) {
                const uint4 w2_4 = *reinterpret_cast<const device uint4*>(
                    wrow + (k >> 3));
                const uint gi = k >> 5;
                const float sc = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(srow, gi) : srow[gi]) *
                    16384.0f;
                float d = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float xv[8];
                    v41_load_bf16x8(hr + k + ulong(c) * 8u, xv);
                    d += v41_fp4_dot8_h2(
                        v41_uint4_get(w2_4, c), xv);
                }
                dot0 = fma(d, sc, dot0);
            }
        } else {
            for (uint k = lane * 8u; k < K; k += 256u) {
                const uint word = wrow[k >> 3];
                const uint gi = k >> 5;
                const float sc = v41_e8m0_to_f32(
                    PS3 ? v41_unpack_ps3_scale(srow, gi) : srow[gi]) *
                    16384.0f;
                float xv[8];
                v41_load_bf16x8(hr + k, xv);
                dot0 = fma(v41_fp4_dot8_h2(word, xv), sc, dot0);
            }
        }
        const float sum = simd_sum(dot0);
        if (lane == 0u) {
            y[ulong(r) * ulong(N) + ulong(n)] = sum;
        }
        return;
    }

    uint rts[BM];
    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        const uint qq = (q < m) ? q : 0u;
        rts[q] = grp_routes[g * 8u + qq];
    }

    float dot[BM];
    #pragma unroll
    for (uint q = 0u; q < BM; ++q) dot[q] = 0.0f;

    if (k_aligned) {
        for (uint k = lane * 32u; k < K; k += 1024u) {
            const uint4 w2_4 = *reinterpret_cast<const device uint4*>(
                wrow + (k >> 3));
            const uint gi = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, gi) : srow[gi]);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float wv[8];
                v41_fp4_decode8_scaled(
                    v41_uint4_get(w2_4, c), sc, wv);
                #pragma unroll
                for (uint q = 0u; q < BM; ++q) {
                    float xv[8];
                    v41_load_bf16x8(
                        h_in + ulong(rts[q]) * ulong(K) + ulong(k) +
                            ulong(c) * 8u,
                        xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dot[q] = fma(wv[j], xv[j], dot[q]);
                    }
                }
            }
        }
    } else {
        for (uint k = lane * 8u; k < K; k += 256u) {
            const uint word = wrow[k >> 3];
            const uint gi = k >> 5;
            const float sc = v41_e8m0_to_f32(
                PS3 ? v41_unpack_ps3_scale(srow, gi) : srow[gi]);
            float wv[8];
            v41_fp4_decode8_scaled(word, sc, wv);
            #pragma unroll
            for (uint q = 0u; q < BM; ++q) {
                float xv[8];
                v41_load_bf16x8(
                    h_in + ulong(rts[q]) * ulong(K) + ulong(k), xv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot[q] = fma(wv[j], xv[j], dot[q]);
                }
            }
        }
    }

    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        const float sum = simd_sum(dot[q]);
        if (lane == 0u && q < m) {
            const uint r = rts[q];
            y[ulong(r) * ulong(N) + ulong(n)] = sum;
        }
    }
}

// Register-direct 8x8 MMA path for expert-grouped down projection (m >= 2).
// All 8 simdgroups share the same 8 output rows and split K groups 8 ways.
template <bool PS3>
inline void v41_down_grouped_mma(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* grp_routes,
    device float* y,
    uint n0,
    uint N,
    uint K,
    uint g,
    uint m,
    uint expert,
    uint lane,
    uint sg,
    threadgroup float* red)
{
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const uint fm = v41_mma_fm(lane);
    const uint fn = v41_mma_fn(lane);
    const uint row = n0 + fm;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(row);
    const device uint* wrow = w2 + base_row * ulong(wpr);
    const device uchar* srow = s2 + base_row * ulong(PS3 ? pcols : G);

    const uint qa = (fn < m) ? fn : (m - 1u);
    const uint qb = (fn + 1u < m) ? (fn + 1u) : (m - 1u);
    const device bfloat16_t* ha =
        h_in + ulong(grp_routes[g * 8u + qa]) * ulong(K);
    const device bfloat16_t* hb =
        h_in + ulong(grp_routes[g * 8u + qb]) * ulong(K);

    simdgroup_matrix<float, 8, 8> acc =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint g_per = (G + 7u) >> 3;
    const uint g_start = min(sg * g_per, G);
    const uint g_end = min(g_start + g_per, G);
    for (uint gi = g_start; gi < g_end; ++gi) {
        const uint base = gi * 32u;
        const uint wp = wrow[(base >> 3) + (fn >> 1)];
        float xa[4];
        float xb[4];
        v41_load_bf16x4(ha + ulong(base) + 4u * fm, xa);
        v41_load_bf16x4(hb + ulong(base) + 4u * fm, xb);
        const simdgroup_matrix<float, 8, 8> part =
            v41_fp4_mma8_part(wp, xa, xb);
        const float sc = v41_e8m0_to_f32(
            PS3 ? v41_unpack_ps3_scale(srow, gi) : srow[gi]) * 16384.0f;
        acc.thread_elements()[0] += part.thread_elements()[0] * sc;
        acc.thread_elements()[1] += part.thread_elements()[1] * sc;
    }

    red[sg * 64u + lane * 2u] = acc.thread_elements()[0];
    red[sg * 64u + lane * 2u + 1u] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            s0 += red[q * 64u + lane * 2u];
            s1 += red[q * 64u + lane * 2u + 1u];
        }
        const uint row_out = n0 + fm;
        if (fn < m) {
            const uint rt = grp_routes[g * 8u + fn];
            y[ulong(rt) * ulong(N) + ulong(row_out)] = s0;
        }
        if (fn + 1u < m) {
            const uint rt = grp_routes[g * 8u + fn + 1u];
            y[ulong(rt) * ulong(N) + ulong(row_out)] = s1;
        }
    }
}

template <bool PS3>
inline void v41_down_grouped_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* grp_expert,
    const device uint* grp_count,
    const device uint* grp_routes,
    device float* y,
    uint n0,
    uint N,
    uint K,
    uint E,
    uint g,
    uint lane,
    uint sg,
    threadgroup float* red)
{
    const uint m = grp_count[g];
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;

    const bool mma_path =
        (m >= 2u) && ((K & 31u) == 0u) && (n0 + 8u <= N);
    if (mma_path) {
        v41_down_grouped_mma<PS3>(
            h_in, w2, s2, grp_routes, y, n0, N, K, g, m, expert,
            lane, sg, red);
        return;
    }

    const uint n = n0 + sg;
    if (n >= N) return;

    if (m == 1u) {
        v41_down_grouped_batch<PS3, 1u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    } else if (m == 2u) {
        v41_down_grouped_batch<PS3, 2u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    } else if (m == 3u) {
        v41_down_grouped_batch<PS3, 3u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    } else if (m <= 4u) {
        v41_down_grouped_batch<PS3, 4u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    } else if (m <= 6u) {
        v41_down_grouped_batch<PS3, 6u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    } else {
        v41_down_grouped_batch<PS3, 8u>(
            h_in, w2, s2, grp_routes, y, n, N, K, g, m, expert,
            lane, sg);
    }
}

kernel void mxfp4_expert_down_weighted_grouped(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* grp_expert [[buffer(3)]],
    const device uint* grp_count [[buffer(4)]],
    const device uint* grp_routes [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& E [[buffer(9)]],
    constant uint& R [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    (void)R;
    const uint g = gid.y;
    threadgroup float red[8 * 64];
    v41_down_grouped_impl<false>(
        h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
        gid.x * 8u, N, K, E, g, lane, sg, red);
}

kernel void mxfp4_expert_down_weighted_grouped_ps3(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* grp_expert [[buffer(3)]],
    const device uint* grp_count [[buffer(4)]],
    const device uint* grp_routes [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& E [[buffer(9)]],
    constant uint& R [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    (void)R;
    const uint g = gid.y;
    threadgroup float red[8 * 64];
    v41_down_grouped_impl<true>(
        h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
        gid.x * 8u, N, K, E, g, lane, sg, red);
}

// Small-route (R <= 8, e.g. T == 1 grouped m == 1) rows4 path:
// grid (ceil(N/32), R, 1), threadgroup (256, 1, 1) = 8 simdgroups x 4 rows.
// Each group computes every route's 4-row tile with the same v41_fp4_rows4
// helper as the ungrouped kernel, so results are bit-identical to it.
template <bool PS3>
inline void v41_down_grouped_rows4_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* grp_expert,
    const device uint* grp_count,
    const device uint* grp_routes,
    device float* y,
    uint N,
    uint K,
    uint E,
    uint g,
    uint lane,
    uint sg,
    uint3 gid)
{
    const uint m = grp_count[g];
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;
    const uint row0 = gid.x * 32u + sg * 4u;
    if (row0 >= N) return;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wstride = K >> 3;
    const uint sstride = PS3 ? pcols : G;
    const ulong base_row = ulong(expert) * ulong(N) + ulong(row0);
    const device uint* wrow0 = w2 + base_row * ulong(wstride);
    const device uchar* srow0 = s2 + base_row * ulong(sstride);
    for (uint q = 0u; q < m; ++q) {
        const uint r = grp_routes[g * 8u + q];
        const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);
        float sums[4];
        v41_fp4_rows4<PS3>(
            hr, wrow0, srow0, K, G, pcols, wstride, lane, sums);
        if (lane == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint row = row0 + uint(i);
                if (row < N) {
                    y[ulong(r) * ulong(N) + ulong(row)] = sums[i];
                }
            }
        }
    }
}

kernel void mxfp4_expert_down_weighted_grouped_rows4(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* grp_expert [[buffer(3)]],
    const device uint* grp_count [[buffer(4)]],
    const device uint* grp_routes [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& E [[buffer(9)]],
    constant uint& R [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)R;
    const uint g = gid.y;
    v41_down_grouped_rows4_impl<false>(
        h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
        N, K, E, g, lane, sg, gid);
}

kernel void mxfp4_expert_down_weighted_grouped_rows4_ps3(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* grp_expert [[buffer(3)]],
    const device uint* grp_count [[buffer(4)]],
    const device uint* grp_routes [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& E [[buffer(9)]],
    constant uint& R [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)R;
    const uint g = gid.y;
    v41_down_grouped_rows4_impl<true>(
        h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
        N, K, E, g, lane, sg, gid);
}

// ---------------------------------------------------------------------------
// T == 1 fused routed MXFP4 expert down + moe_combine + hc_post
// ---------------------------------------------------------------------------
// Grid: (ceil(N/32), 1, 1), threadgroup (256, 1, 1) = 8 simdgroups x 4 rows.
// Each simdgroup loops over all R routes, computes 4 output rows per route
// with v41_fp4_rows4, then combines with shared_out and applies the exact
// moe_combine_bf16 -> hc_post_bf16 rounding sequence in place on `h_out`.

template <bool PS3>
inline void v41_down_combine_hc_post_t1_impl(
    const device bfloat16_t* h_in,
    const device uint* w2,
    const device uchar* s2,
    const device uint* expert_idx,
    const device bfloat16_t* shared_out,
    const device bfloat16_t* h_in_hc,
    const device float* post,
    const device float* comb,
    device bfloat16_t* h_out,
    device float* routed_out,
    uint N,
    uint K,
    uint E,
    uint R,
    uint D,
    uint3 gid,
    uint lane,
    uint sg)
{
    const uint row0 = gid.x * 32u + sg * 4u;
    if (row0 >= N) return;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wstride = K >> 3;
    const uint sstride = PS3 ? pcols : G;
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint r = 0u; r < R; ++r) {
        const uint expert = expert_idx[r];
        if (expert >= E) continue;
        const ulong base_row = ulong(expert) * ulong(N) + ulong(row0);
        const device uint* wrow0 = w2 + base_row * ulong(wstride);
        const device uchar* srow0 = s2 + base_row * ulong(sstride);
        const device bfloat16_t* hr = h_in + ulong(r) * ulong(K);
        float sums[4];
        v41_fp4_rows4<PS3>(
            hr, wrow0, srow0, K, G, pcols, wstride, lane, sums);
        if (lane == 0u) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint row = row0 + uint(i);
                if (row < N) {
                    const float v = sums[i];
                    total[i] += v;
                    routed_out[ulong(r) * ulong(N) + ulong(row)] = v;
                }
            }
        }
    }
    if (lane == 0u) {
        const float post0 = post[0];
        const float post1 = post[1];
        const float post2 = post[2];
        const float post3 = post[3];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint d = row0 + uint(i);
            if (d < N) {
                const float sv = float(bfloat16_t(
                    total[i] + float(shared_out[d])));
                const float h0 = float(h_in_hc[d]);
                const float h1 = float(h_in_hc[ulong(D) + d]);
                const float h2 = float(h_in_hc[2ul * ulong(D) + d]);
                const float h3 = float(h_in_hc[3ul * ulong(D) + d]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float hsum =
                        comb[0ul * 4ul + uint(j)] * h0
                        + comb[1ul * 4ul + uint(j)] * h1
                        + comb[2ul * 4ul + uint(j)] * h2
                        + comb[3ul * 4ul + uint(j)] * h3;
                    const float pv = (j == 0 ? post0
                        : (j == 1 ? post1 : (j == 2 ? post2 : post3)));
                    h_out[ulong(j) * ulong(D) + d] =
                        bfloat16_t(pv * sv + hsum);
                }
            }
        }
    }
}

kernel void mxfp4_expert_down_combine_hc_post_t1(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    const device bfloat16_t* shared_out [[buffer(4)]],
    const device bfloat16_t* h_in_hc [[buffer(5)]],
    const device float* post [[buffer(6)]],
    const device float* comb [[buffer(7)]],
    device bfloat16_t* h_out [[buffer(8)]],
    device float* routed_out [[buffer(9)]],
    constant uint& N [[buffer(10)]],
    constant uint& K [[buffer(11)]],
    constant uint& E [[buffer(12)]],
    constant uint& R [[buffer(13)]],
    constant uint& D [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    v41_down_combine_hc_post_t1_impl<false>(
        h_in, w2, s2, expert_idx, shared_out,
        h_in_hc, post, comb, h_out, routed_out, N, K, E, R, D, gid, lane, sg);
}

kernel void mxfp4_expert_down_combine_hc_post_t1_ps3(
    const device bfloat16_t* h_in [[buffer(0)]],
    const device uint* w2 [[buffer(1)]],
    const device uchar* s2 [[buffer(2)]],
    const device uint* expert_idx [[buffer(3)]],
    const device bfloat16_t* shared_out [[buffer(4)]],
    const device bfloat16_t* h_in_hc [[buffer(5)]],
    const device float* post [[buffer(6)]],
    const device float* comb [[buffer(7)]],
    device bfloat16_t* h_out [[buffer(8)]],
    device float* routed_out [[buffer(9)]],
    constant uint& N [[buffer(10)]],
    constant uint& K [[buffer(11)]],
    constant uint& E [[buffer(12)]],
    constant uint& R [[buffer(13)]],
    constant uint& D [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    v41_down_combine_hc_post_t1_impl<true>(
        h_in, w2, s2, expert_idx, shared_out,
        h_in_hc, post, comb, h_out, routed_out, N, K, E, R, D, gid, lane, sg);
}

// ---------------------------------------------------------------------------
// mxfp8_shared_gate_up_swiglu: shared_experts w1 + w3 MXFP8 + SwiGLU + act_quant
// ---------------------------------------------------------------------------
// Grid: (ceil(N/32), ceil(T/8), 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each weight row is read once and shared across up to 8 tokens in registers.

// Decode-once, low-register batch path for mxfp8_shared_gate_up_swiglu.
// Weights are decoded ONCE per K step (pre-multiplied by the exact power-of-two
// E8M0 scale) and reused across BM tokens; a single gacc/uacc array keeps the
// register footprint to 4/8/16 accumulator floats.
template <uint BM>
inline void v41_shared_gate_up_batch(
    const device bfloat16_t* x,
    const device uint* w1r,
    const device uchar* s1r,
    const device uint* w3r,
    const device uchar* s3r,
    uint T,
    uint K,
    uint t0,
    uint row_local,
    uint lane,
    bool k_vec,
    threadgroup float* tg_gate,
    threadgroup float* tg_up)
{
    float gacc[BM];
    float uacc[BM];
    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        gacc[q] = 0.0f;
        uacc[q] = 0.0f;
    }

    if (k_vec) {
        for (uint k = lane * 16u; k < K; k += 512u) {
            const uint4 ww1 = *reinterpret_cast<const device uint4*>(
                w1r + (k >> 2));
            const uint4 ww3 = *reinterpret_cast<const device uint4*>(
                w3r + (k >> 2));
            const float sc1 = v41_e8m0_to_f32(s1r[k >> 5]);
            const float sc3 = v41_e8m0_to_f32(s3r[k >> 5]);
            float gw[8];
            float uw[8];
            v41_fp8_decode4_scaled(ww1.x, sc1, gw);
            v41_fp8_decode4_scaled(ww1.y, sc1, gw + 4);
            v41_fp8_decode4_scaled(ww3.x, sc3, uw);
            v41_fp8_decode4_scaled(ww3.y, sc3, uw + 4);
            #pragma unroll
            for (uint q = 0u; q < BM; ++q) {
                const uint t = t0 + q;
                if (t < T) {
                    float xv[8];
                    v41_load_bf16x8(
                        x + ulong(t) * ulong(K) + ulong(k), xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        gacc[q] = fma(gw[j], xv[j], gacc[q]);
                        uacc[q] = fma(uw[j], xv[j], uacc[q]);
                    }
                }
            }
            v41_fp8_decode4_scaled(ww1.z, sc1, gw);
            v41_fp8_decode4_scaled(ww1.w, sc1, gw + 4);
            v41_fp8_decode4_scaled(ww3.z, sc3, uw);
            v41_fp8_decode4_scaled(ww3.w, sc3, uw + 4);
            #pragma unroll
            for (uint q = 0u; q < BM; ++q) {
                const uint t = t0 + q;
                if (t < T) {
                    float xv[8];
                    v41_load_bf16x8(
                        x + ulong(t) * ulong(K) + ulong(k) + 8u, xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        gacc[q] = fma(gw[j], xv[j], gacc[q]);
                        uacc[q] = fma(uw[j], xv[j], uacc[q]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint q = 0u; q < BM; ++q) {
            const uint t = t0 + q;
            if (t < T) {
                const device bfloat16_t* xr =
                    x + ulong(t) * ulong(K);
                float ga = 0.0f;
                float ua = 0.0f;
                for (uint k = lane; k < K; k += 32u) {
                    const uint word1 = w1r[k >> 2];
                    const uint word3 = w3r[k >> 2];
                    const uchar b1 =
                        uchar((word1 >> ((k & 3u) * 8u)) & 0xFFu);
                    const uchar b3 =
                        uchar((word3 >> ((k & 3u) * 8u)) & 0xFFu);
                    const float sc1 = v41_e8m0_to_f32(s1r[k >> 5]);
                    const float sc3 = v41_e8m0_to_f32(s3r[k >> 5]);
                    const float xval = float(xr[k]);
                    ga = fma(v41_fp8_to_f32(b1) * sc1, xval, ga);
                    ua = fma(v41_fp8_to_f32(b3) * sc3, xval, ua);
                }
                gacc[q] = ga;
                uacc[q] = ua;
            }
        }
    }

    #pragma unroll
    for (uint q = 0u; q < BM; ++q) {
        const float gs = simd_sum(gacc[q]);
        const float us = simd_sum(uacc[q]);
        const uint t = t0 + q;
        if (lane == 0u && t < T) {
            const uint idx = q * 32u + row_local;
            tg_gate[idx] = gs;
            tg_up[idx] = us;
        }
    }
}

kernel void mxfp8_shared_gate_up_swiglu(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    device bfloat16_t* y [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant float& swiglu_limit [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)tid;
    const uint n0 = gid.x * 32u;
    const uint t0 = gid.y * 8u;
    const uint G = K >> 5;
    const bool k_vec = ((K & 15u) == 0u);
    const uint rem = min(T - t0, 8u);
    const bool mma_path =
        (T >= 2u) && ((K & 31u) == 0u) && (n0 + 32u <= N);

    threadgroup float tg_gate[8 * 32];
    threadgroup float tg_up[8 * 32];
    threadgroup float red_gate[8 * 32];
    threadgroup float red_up[8 * 32];

    if (T == 1u) {
        const device bfloat16_t* xr = x;
        if (((N & 3u) == 0u) && ((K & 31u) == 0u)) {
            const uint row0 = n0 + sg * 4u;
            if (row0 < N) {
                const device uint* w1r = w1 + ulong(row0) * ulong(K >> 2);
                const device uint* w3r = w3 + ulong(row0) * ulong(K >> 2);
                const device uchar* s1r = s1 + ulong(row0) * ulong(G);
                const device uchar* s3r = s3 + ulong(row0) * ulong(G);
                float gs[4];
                float us[4];
                v41_fp8_gate_up_rows4(
                    xr, w1r, w3r, s1r, s3r, K, lane, gs, us);
                if (lane == 0u) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        tg_gate[sg * 4u + uint(r)] = gs[r];
                        tg_up[sg * 4u + uint(r)] = us[r];
                    }
                }
            }
        } else {
        #pragma unroll
        for (uint h = 0; h < 4u; ++h) {
            const uint row_local = sg * 4u + h;
            const uint n = n0 + row_local;
            if (n >= N) continue;

            const device uint* w1r = w1 + ulong(n) * ulong(K >> 2);
            const device uint* w3r = w3 + ulong(n) * ulong(K >> 2);
            const device uchar* s1r = s1 + ulong(n) * ulong(G);
            const device uchar* s3r = s3 + ulong(n) * ulong(G);

            float gacc0 = 0.0f;
            float uacc0 = 0.0f;
            float gacc1 = 0.0f;
            float uacc1 = 0.0f;
            if (k_vec) {
                uint k = lane * 16u;
                for (; k + 512u < K; k += 1024u) {
                    const uint4 ww1a = *reinterpret_cast<const device uint4*>(
                        w1r + (k >> 2));
                    const uint4 ww3a = *reinterpret_cast<const device uint4*>(
                        w3r + (k >> 2));
                    const uint4 ww1b = *reinterpret_cast<const device uint4*>(
                        w1r + ((k + 512u) >> 2));
                    const uint4 ww3b = *reinterpret_cast<const device uint4*>(
                        w3r + ((k + 512u) >> 2));
                    const float sc1a =
                        v41_e8m0_to_f32(s1r[k >> 5]) * 256.0f;
                    const float sc3a =
                        v41_e8m0_to_f32(s3r[k >> 5]) * 256.0f;
                    const float sc1b =
                        v41_e8m0_to_f32(s1r[(k + 512u) >> 5]) * 256.0f;
                    const float sc3b =
                        v41_e8m0_to_f32(s3r[(k + 512u) >> 5]) * 256.0f;
                    float xv[8];
                    v41_load_bf16x8(xr + k, xv);
                    float d1 = v41_fp8_dot4_h2(ww1a.x, xv);
                    float d3 = v41_fp8_dot4_h2(ww3a.x, xv);
                    d1 += v41_fp8_dot4_h2(ww1a.y, xv + 4);
                    d3 += v41_fp8_dot4_h2(ww3a.y, xv + 4);
                    v41_load_bf16x8(xr + k + 8u, xv);
                    d1 += v41_fp8_dot4_h2(ww1a.z, xv);
                    d3 += v41_fp8_dot4_h2(ww3a.z, xv);
                    d1 += v41_fp8_dot4_h2(ww1a.w, xv + 4);
                    d3 += v41_fp8_dot4_h2(ww3a.w, xv + 4);
                    gacc0 = fma(d1, sc1a, gacc0);
                    uacc0 = fma(d3, sc3a, uacc0);
                    v41_load_bf16x8(xr + k + 512u, xv);
                    float e1 = v41_fp8_dot4_h2(ww1b.x, xv);
                    float e3 = v41_fp8_dot4_h2(ww3b.x, xv);
                    e1 += v41_fp8_dot4_h2(ww1b.y, xv + 4);
                    e3 += v41_fp8_dot4_h2(ww3b.y, xv + 4);
                    v41_load_bf16x8(xr + k + 520u, xv);
                    e1 += v41_fp8_dot4_h2(ww1b.z, xv);
                    e3 += v41_fp8_dot4_h2(ww3b.z, xv);
                    e1 += v41_fp8_dot4_h2(ww1b.w, xv + 4);
                    e3 += v41_fp8_dot4_h2(ww3b.w, xv + 4);
                    gacc1 = fma(e1, sc1b, gacc1);
                    uacc1 = fma(e3, sc3b, uacc1);
                }
                for (; k < K; k += 512u) {
                    const uint4 ww1 = *reinterpret_cast<const device uint4*>(
                        w1r + (k >> 2));
                    const uint4 ww3 = *reinterpret_cast<const device uint4*>(
                        w3r + (k >> 2));
                    const float sc1 =
                        v41_e8m0_to_f32(s1r[k >> 5]) * 256.0f;
                    const float sc3 =
                        v41_e8m0_to_f32(s3r[k >> 5]) * 256.0f;
                    float xv[8];
                    v41_load_bf16x8(xr + k, xv);
                    float d1 = v41_fp8_dot4_h2(ww1.x, xv);
                    float d3 = v41_fp8_dot4_h2(ww3.x, xv);
                    d1 += v41_fp8_dot4_h2(ww1.y, xv + 4);
                    d3 += v41_fp8_dot4_h2(ww3.y, xv + 4);
                    v41_load_bf16x8(xr + k + 8u, xv);
                    d1 += v41_fp8_dot4_h2(ww1.z, xv);
                    d3 += v41_fp8_dot4_h2(ww3.z, xv);
                    d1 += v41_fp8_dot4_h2(ww1.w, xv + 4);
                    d3 += v41_fp8_dot4_h2(ww3.w, xv + 4);
                    gacc0 = fma(d1, sc1, gacc0);
                    uacc0 = fma(d3, sc3, uacc0);
                }
            } else {
                for (uint k = lane; k < K; k += 32u) {
                    const uint word1 = w1r[k >> 2];
                    const uint word3 = w3r[k >> 2];
                    const uchar b1 = uchar((word1 >> ((k & 3u) * 8u)) & 0xFFu);
                    const uchar b3 = uchar((word3 >> ((k & 3u) * 8u)) & 0xFFu);
                    const float sc1 = v41_e8m0_to_f32(s1r[k >> 5]);
                    const float sc3 = v41_e8m0_to_f32(s3r[k >> 5]);
                    const float xval = float(xr[k]);
                    gacc0 = fma(v41_fp8_to_f32(b1) * sc1, xval, gacc0);
                    uacc0 = fma(v41_fp8_to_f32(b3) * sc3, xval, uacc0);
                }
            }
            const float gs = simd_sum(gacc0 + gacc1);
            const float us = simd_sum(uacc0 + uacc1);
            if (lane == 0u) {
                tg_gate[row_local] = gs;
                tg_up[row_local] = us;
            }
        }
        }
    } else if (mma_path) {
        // 8 simdgroups = 4 row-tiles of 8 rows x 2 K-splits.
        const uint row_tile = sg >> 1;
        const uint ks = sg & 1u;
        const uint fm = v41_mma_fm(lane);
        const uint fn = v41_mma_fn(lane);
        const uint row = n0 + row_tile * 8u + fm;
        const device uint* w1r = w1 + ulong(row) * ulong(K >> 2);
        const device uint* w3r = w3 + ulong(row) * ulong(K >> 2);
        const device uchar* s1r = s1 + ulong(row) * ulong(G);
        const device uchar* s3r = s3 + ulong(row) * ulong(G);

        simdgroup_matrix<float, 8, 8> gacc =
            make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> uacc =
            make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint g_per = (G + 1u) >> 1;
        const uint g_start = min(ks * g_per, G);
        const uint g_end = min(g_start + g_per, G);
        for (uint g = g_start; g < g_end; ++g) {
            const uint base = g * 32u;
            const uint2 wb1 = *reinterpret_cast<const device uint2*>(
                w1r + g * 8u + fn);
            const uint2 wb3 = *reinterpret_cast<const device uint2*>(
                w3r + g * 8u + fn);
            float xa[4];
            float xb[4];
            const uint ta = t0 + fn;
            const uint tb = ta + 1u;
            if (ta < T) {
                v41_load_bf16x4(
                    x + ulong(ta) * ulong(K) + ulong(base) + 4u * fm, xa);
            } else {
                xa[0] = 0.0f; xa[1] = 0.0f; xa[2] = 0.0f; xa[3] = 0.0f;
            }
            if (tb < T) {
                v41_load_bf16x4(
                    x + ulong(tb) * ulong(K) + ulong(base) + 4u * fm, xb);
            } else {
                xb[0] = 0.0f; xb[1] = 0.0f; xb[2] = 0.0f; xb[3] = 0.0f;
            }
            const simdgroup_matrix<float, 8, 8> gpart =
                v41_fp8_mma8_part(wb1.x, wb1.y, xa, xb);
            const simdgroup_matrix<float, 8, 8> upart =
                v41_fp8_mma8_part(wb3.x, wb3.y, xa, xb);
            const float sc1 = v41_e8m0_to_f32(s1r[g]) * 256.0f;
            const float sc3 = v41_e8m0_to_f32(s3r[g]) * 256.0f;
            gacc.thread_elements()[0] += gpart.thread_elements()[0] * sc1;
            gacc.thread_elements()[1] += gpart.thread_elements()[1] * sc1;
            uacc.thread_elements()[0] += upart.thread_elements()[0] * sc3;
            uacc.thread_elements()[1] += upart.thread_elements()[1] * sc3;
        }
        const uint row_local = row_tile * 8u + fm;
        const uint i0 = fn * 32u + row_local;
        const uint i1 = (fn + 1u) * 32u + row_local;
        if (ks == 0u) {
            tg_gate[i0] = gacc.thread_elements()[0];
            tg_gate[i1] = gacc.thread_elements()[1];
            tg_up[i0] = uacc.thread_elements()[0];
            tg_up[i1] = uacc.thread_elements()[1];
        } else {
            red_gate[i0] = gacc.thread_elements()[0];
            red_gate[i1] = gacc.thread_elements()[1];
            red_up[i0] = uacc.thread_elements()[0];
            red_up[i1] = uacc.thread_elements()[1];
        }
    } else {
        #pragma unroll
        for (uint h = 0; h < 4u; ++h) {
            const uint row_local = sg * 4u + h;
            const uint n = n0 + row_local;
            if (n >= N) continue;

            const device uint* w1r = w1 + ulong(n) * ulong(K >> 2);
            const device uint* w3r = w3 + ulong(n) * ulong(K >> 2);
            const device uchar* s1r = s1 + ulong(n) * ulong(G);
            const device uchar* s3r = s3 + ulong(n) * ulong(G);

            if (rem <= 2u) {
                v41_shared_gate_up_batch<2u>(
                    x, w1r, s1r, w3r, s3r, T, K, t0, row_local,
                    lane, k_vec, tg_gate, tg_up);
            } else if (rem <= 4u) {
                v41_shared_gate_up_batch<4u>(
                    x, w1r, s1r, w3r, s3r, T, K, t0, row_local,
                    lane, k_vec, tg_gate, tg_up);
            } else {
                v41_shared_gate_up_batch<8u>(
                    x, w1r, s1r, w3r, s3r, T, K, t0, row_local,
                    lane, k_vec, tg_gate, tg_up);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mma_path) {
        const uint i = sg * 32u + lane;
        tg_gate[i] += red_gate[i];
        tg_up[i] += red_up[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One simdgroup per token (up to 8 tokens) finalizes 32 output columns.
    const uint b = sg;
    const uint t = t0 + b;
    if (sg < rem) {
        const uint n = n0 + lane;
        float hval = 0.0f;
        if (n < N) {
            const uint idx = b * 32u + lane;
            float gate = float(bfloat16_t(tg_gate[idx]));
            float up = float(bfloat16_t(tg_up[idx]));
            if (swiglu_limit > 0.0f) {
                gate = min(gate, swiglu_limit);
                up = clamp(up, -swiglu_limit, swiglu_limit);
            }
            const float neg_sig = 1.0f / (1.0f + metal::precise::exp(abs(gate)));
            const float sig = gate < 0.0f ? neg_sig : 1.0f - neg_sig;
            hval = float(bfloat16_t((gate * sig) * up));
        }
        const float qv = v41_act_quant_group32(hval);
        if (n < N) {
            y[ulong(t) * ulong(N) + ulong(n)] = bfloat16_t(qv);
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_shared_gate_up_swiglu_ssp_t1: fused T == 1 router scores (with
// sqrtsoftplus) + shared_experts w1/w3 SwiGLU + act_quant.
// ---------------------------------------------------------------------------
// Grid: (ceil(N/32) + ceil(E/8), 1, 1), threadgroup (256, 1, 1) = 8
// simdgroups. The first ceil(N/32) TGs run the shared gate/up rows4 path;
// the remaining ceil(E/8) TGs each compute 8 router expert scores.

kernel void mxfp8_shared_gate_up_swiglu_ssp_t1(
    const device bfloat16_t* xq [[buffer(0)]],
    const device uint* w1 [[buffer(1)]],
    const device uchar* s1 [[buffer(2)]],
    const device uint* w3 [[buffer(3)]],
    const device uchar* s3 [[buffer(4)]],
    const device bfloat16_t* x_gate [[buffer(5)]],
    const device bfloat16_t* gate_w [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    device float* gate_scores [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& K [[buffer(10)]],
    constant uint& E [[buffer(11)]],
    constant float& swiglu_limit [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint shared_tgs = (N + 31u) >> 5;
    if (gid.x >= shared_tgs) {
        const uint e = (gid.x - shared_tgs) * 8u + sg;
        if (e >= E) return;
        const device bfloat16_t* wr = gate_w + ulong(e) * ulong(K);
        float dot = 0.0f;
        #pragma unroll 4
        for (uint k = lane * 8u; k < K; k += 256u) {
            float xv[8], wv[8];
            v41_load_bf16x8(x_gate + k, xv);
            v41_load_bf16x8(wr + k, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fma(xv[j], wv[j], dot);
            }
        }
        const float sum = simd_sum(dot);
        if (lane == 0u) {
            gate_scores[e] = v41_gate_sqrtsoftplus(sum);
        }
        return;
    }

    const uint n0 = gid.x * 32u;
    const uint row0 = n0 + sg * 4u;
    threadgroup float tg_gate[32];
    threadgroup float tg_up[32];
    if (row0 < N) {
        const device uint* w1r = w1 + ulong(row0) * ulong(K >> 2);
        const device uint* w3r = w3 + ulong(row0) * ulong(K >> 2);
        const device uchar* s1r = s1 + ulong(row0) * ulong(K >> 5);
        const device uchar* s3r = s3 + ulong(row0) * ulong(K >> 5);
        float gs[4];
        float us[4];
        v41_fp8_gate_up_rows4(xq, w1r, w3r, s1r, s3r, K, lane, gs, us);
        if (lane == 0u) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                tg_gate[sg * 4u + uint(r)] = gs[r];
                tg_up[sg * 4u + uint(r)] = us[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        v41_gate_up_finish(
            1.0f, y, 0u, n0, N, lane, swiglu_limit, tg_gate, tg_up);
    }
}

// ---------------------------------------------------------------------------
// mxfp8_shared_w2_gate_topk_t1: fused T == 1 shared_experts w2 MXFP8
// projection + deterministic top-K router selection.
// ---------------------------------------------------------------------------
// Grid: (ceil(N/16) + 1, 1, 1), threadgroup (128, 1, 1) = 4 simdgroups x 4
// rows = 16 rows/TG; the extra TG runs top-K selection on simdgroup 0.

kernel void mxfp8_shared_w2_gate_topk_t1(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    const device float* scores [[buffer(4)]],
    const device float* bias [[buffer(5)]],
    device uint* out_idx [[buffer(6)]],
    device float* out_w [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& K [[buffer(9)]],
    constant uint& E [[buffer(10)]],
    constant uint& TOPK [[buffer(11)]],
    constant float& route_scale [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_sc[512];
    threadgroup float tg_v[512];
    threadgroup int tg_chosen[16];
    threadgroup float tg_chosen_sc[16];
    const uint rows_per_tg = (tg_size.x >> 5) * 4u;
    const uint shared_tgs = (N + rows_per_tg - 1u) / rows_per_tg;
    if (gid.x >= shared_tgs) {
        if (sg != 0u) return;
        const uint PER = (E + 31u) >> 5;
        for (uint i = 0; i < PER; ++i) {
            const uint e = lane + 32u * i;
            if (e < E) {
                const float score = scores[e];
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
                out_idx[k] = uint(tg_chosen[k]);
                out_w[k] = (tg_chosen_sc[k] / denom) * route_scale;
            }
        }
        return;
    }
    const uint row0 = gid.x * rows_per_tg + sg * 4u;
    if (row0 >= N) return;
    float sums[4];
    v41_fp8_rows4(
        x,
        w + ulong(row0) * ulong(K >> 2),
        s + ulong(row0) * ulong(K >> 5),
        K, lane, sums);
    if (lane == 0u) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint row = row0 + uint(r);
            if (row < N) y[ulong(row)] = bfloat16_t(sums[r]);
        }
    }
}

// ---------------------------------------------------------------------------
// head_bf16_fp32: Y[T, N] = X[T, K] @ W[N, K]^T (BF16 x BF16 -> FP32)
// ---------------------------------------------------------------------------
// Grid: (ceil(N/8), ceil(T/8), 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// Each simdgroup computes one vocabulary row for up to 8 query rows, reading
// the BF16 weight row once per pass using 16-byte uint4 (bf16x8) loads.
// The T == 1 decode case has a branch-free single-token fast path with a
// 2x-unrolled K loop for memory-level parallelism; K not divisible by 8
// falls back to scalar loads.

kernel void head_bf16_fp32(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = gid.x * 8u + sg;
    const uint t0 = gid.y * 8u;
    if (n >= N) return;

    const device bfloat16_t* wr = w + ulong(n) * ulong(K);
    const bool k_vec = ((K & 7u) == 0u);

    // Single-token decode fast path (also the tail block when T % 8 == 1).
    if (t0 + 1u >= T) {
        const uint t = t0;
        const device bfloat16_t* xr = x + ulong(t) * ulong(K);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (k_vec) {
            uint k = lane * 8u;
            for (; k + 256u < K; k += 512u) {
                float w0[8], x0[8], w1[8], x1[8];
                v41_load_bf16x8(wr + k, w0);
                v41_load_bf16x8(xr + k, x0);
                v41_load_bf16x8(wr + k + 256u, w1);
                v41_load_bf16x8(xr + k + 256u, x1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc0 = fma(w0[j], x0[j], acc0);
                    acc1 = fma(w1[j], x1[j], acc1);
                }
            }
            for (; k < K; k += 256u) {
                float w0[8], x0[8];
                v41_load_bf16x8(wr + k, w0);
                v41_load_bf16x8(xr + k, x0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc0 = fma(w0[j], x0[j], acc0);
                }
            }
        } else {
            for (uint k = lane; k < K; k += 32u) {
                acc0 = fma(float(wr[k]), float(xr[k]), acc0);
            }
        }
        const float sum = simd_sum(acc0 + acc1);
        if (lane == 0u) {
            y[ulong(t) * ulong(N) + ulong(n)] = sum;
        }
        return;
    }

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (k_vec) {
        uint k = lane * 8u;
        for (; k + 256u < K; k += 512u) {
            float w0[8], w1[8];
            v41_load_bf16x8(wr + k, w0);
            v41_load_bf16x8(wr + k + 256u, w1);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint t = t0 + uint(b);
                if (t < T) {
                    const device bfloat16_t* xr =
                        x + ulong(t) * ulong(K);
                    float x0[8], x1[8];
                    v41_load_bf16x8(xr + k, x0);
                    v41_load_bf16x8(xr + k + 256u, x1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc0[b] = fma(w0[j], x0[j], acc0[b]);
                        acc1[b] = fma(w1[j], x1[j], acc1[b]);
                    }
                }
            }
        }
        for (; k < K; k += 256u) {
            float w0[8];
            v41_load_bf16x8(wr + k, w0);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint t = t0 + uint(b);
                if (t < T) {
                    const device bfloat16_t* xr =
                        x + ulong(t) * ulong(K);
                    float x0[8];
                    v41_load_bf16x8(xr + k, x0);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc0[b] = fma(w0[j], x0[j], acc0[b]);
                    }
                }
            }
        }
    } else {
        for (uint k = lane; k < K; k += 32u) {
            const float wv = float(wr[k]);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint t = t0 + uint(b);
                if (t < T) {
                    acc0[b] = fma(
                        wv, float(x[ulong(t) * ulong(K) + ulong(k)]), acc0[b]);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float sum = simd_sum(acc0[b] + acc1[b]);
        const uint t = t0 + uint(b);
        if (lane == 0u && t < T) {
            y[ulong(t) * ulong(N) + ulong(n)] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// markov_head_add_argmax_f32 (2-stage): dot(markov_embed, markov_head[v]) +
// base_logits[v] -> greedy argmax. Stage 1: 128 rows/threadgroup (32
// simdgroups x 4 rows), 4 rows/simdgroup with bf16x8 loads. Writes one
// (val, idx) pair per threadgroup. Stage 2: one threadgroup reduces the
// partials and writes out_tokens[out_slot]. NaNs map to -INFINITY and ties
// resolve to the lowest token index.
// ---------------------------------------------------------------------------

kernel void markov_head_add_argmax_stage1(
    const device bfloat16_t* markov_embed [[buffer(0)]],
    const device bfloat16_t* markov_head [[buffer(1)]],
    const device float* base_logits [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_idx [[buffer(4)]],
    constant uint& V [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_val[32];
    threadgroup uint tg_idx[32];

    const uint r0 = gid.x * 128u + sg * 4u;
    const device bfloat16_t* wrow[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = min(r0 + r, V - 1u);
        wrow[r] = markov_head + ulong(row) * ulong(K);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 8u; k + 8u <= K; k += 256u) {
        float xv[8];
        v41_load_bf16x8(markov_embed + k, xv);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float wv[8];
            v41_load_bf16x8(wrow[r] + k, wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r] = fma(xv[j], wv[j], acc[r]);
            }
        }
    }
    const uint tail_base = K & ~7u;
    if (tail_base < K) {
        for (uint k = tail_base + lane; k < K; k += 32u) {
            const float xv = float(markov_embed[k]);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                acc[r] = fma(xv, float(wrow[r][k]), acc[r]);
            }
        }
    }

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float dot = simd_sum(acc[r]);
        if (lane == 0u) {
            const uint row = r0 + r;
            if (row < V) {
                const float raw = dot + base_logits[row];
                const bool is_nan =
                    (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
                const float v = is_nan ? -INFINITY : raw;
                if (v > best_val || (v == best_val && row < best_idx)) {
                    best_val = v;
                    best_idx = row;
                }
            }
        }
    }
    if (lane == 0u) {
        tg_val[sg] = best_val;
        tg_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float gv = tg_val[0];
        uint gi = tg_idx[0];
        for (uint k = 1u; k < 32u; ++k) {
            if (tg_val[k] > gv || (tg_val[k] == gv && tg_idx[k] < gi)) {
                gv = tg_val[k];
                gi = tg_idx[k];
            }
        }
        partial_vals[gid.x] = gv;
        partial_idx[gid.x] = gi;
    }
}

kernel void markov_head_add_argmax_stage2(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idx [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    constant uint& n_partials [[buffer(3)]],
    constant uint& out_slot [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_val[32];
    threadgroup uint tg_idx[32];

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    for (uint i = sg * 32u + lane; i < n_partials; i += 1024u) {
        const float raw = partial_vals[i];
        const bool is_nan =
            (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
        const float v = is_nan ? -INFINITY : raw;
        const uint idx = partial_idx[i];
        if (v > best_val || (v == best_val && idx < best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_val, off);
        const uint oi = simd_shuffle_down(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0u) {
        tg_val[sg] = best_val;
        tg_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float gv = tg_val[0];
        uint gi = tg_idx[0];
        for (uint k = 1u; k < 32u; ++k) {
            if (tg_val[k] > gv || (tg_val[k] == gv && tg_idx[k] < gi)) {
                gv = tg_val[k];
                gi = tg_idx[k];
            }
        }
        out_tokens[out_slot] = gi;
    }
}

// ---------------------------------------------------------------------------
// argmax_rows_f32: greedy argmax of F32 logits [T, V] -> U32 [T].
// Grid: (T, 1, 1), threadgroup (1024, 1, 1). NaNs map to -INFINITY and ties
// resolve to the lowest token index.
// ---------------------------------------------------------------------------

kernel void argmax_rows_f32(
    const device float* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    threadgroup float tg_val[32];
    threadgroup uint tg_idx[32];
    const device float* row = logits + ulong(t) * ulong(V);

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    for (uint i = tid; i < V; i += 1024u) {
        const float raw = row[i];
        const bool is_nan =
            (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
        const float v = is_nan ? -INFINITY : raw;
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(best_val, off);
        const uint oi = simd_shuffle_down(best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0u) {
        tg_val[sg] = best_val;
        tg_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_val[0];
        uint gi = tg_idx[0];
        for (uint k = 1u; k < 32u; ++k) {
            if (tg_val[k] > gv || (tg_val[k] == gv && tg_idx[k] < gi)) {
                gv = tg_val[k];
                gi = tg_idx[k];
            }
        }
        out_tokens[t] = gi;
    }
}

// ---------------------------------------------------------------------------
// v41_pack_routes_grouped: GPU-resident route grouping + indirect dispatch
// args for one expert bank (resident OR staged) during layer-major prefill.
//
// Grid: (1, 1, 1), threadgroup: (256, 1, 1).
//
// Inputs:
//   gate_idx       [R]   global expert id per route rt in 0..R
//   expert_to_slot [E]   physical slot in this bank, or 0xFFFFFFFFu if absent
//
// Outputs:
//   out_grp_expert       [num_groups]                  physical slot per group
//   out_grp_count        [num_groups]                  count in 1..=max_per_group
//   out_grp_tokens       [num_groups * max_per_group]  token index rt / topk
//   out_grp_routes       [num_groups * max_per_group]  route index rt
//   out_indirect_gate_up [3]  { active ? grid_x_gate_up : 0, active ? num_groups : 0, active ? 1 : 0 }
//   out_indirect_down    [3]  { active ? grid_x_down    : 0, active ? num_groups : 0, active ? 1 : 0 }
// ---------------------------------------------------------------------------

kernel void v41_pack_routes_grouped(
    const device uint* gate_idx [[buffer(0)]],
    const device uint* expert_to_slot [[buffer(1)]],
    device uint* out_grp_expert [[buffer(2)]],
    device uint* out_grp_count [[buffer(3)]],
    device uint* out_grp_tokens [[buffer(4)]],
    device uint* out_grp_routes [[buffer(5)]],
    device uint* out_indirect_gate_up [[buffer(6)]],
    device uint* out_indirect_down [[buffer(7)]],
    constant uint& R [[buffer(8)]],
    constant uint& topk [[buffer(9)]],
    constant uint& E [[buffer(10)]],
    constant uint& max_per_group [[buffer(11)]],
    constant uint& grid_x_gate_up [[buffer(12)]],
    constant uint& grid_x_down [[buffer(13)]],
    constant uint& max_groups [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    constexpr uint MAX_EXPERTS = 512u;
    threadgroup atomic_uint counts[MAX_EXPERTS];
    threadgroup uint exp_count[MAX_EXPERTS];
    threadgroup uint base_group[MAX_EXPERTS];
    threadgroup atomic_uint write_cursor[MAX_EXPERTS];
    threadgroup uint total_groups;

    const uint e_lim = min(E, MAX_EXPERTS);
    const uint mpg = max(max_per_group, 1u);

    // Pass 0: zero per-expert histogram and scatter cursors.
    for (uint e = tid; e < e_lim; e += tgs) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&write_cursor[e], 0u, memory_order_relaxed);
        exp_count[e] = 0u;
        base_group[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: parallel histogram over routes belonging to this bank.
    for (uint rt = tid; rt < R; rt += tgs) {
        const uint e = gate_idx[rt];
        if (e < e_lim && expert_to_slot[e] != 0xFFFFFFFFu) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: deterministic prefix sum over experts 0..e_lim.
    if (tid == 0u) {
        uint g_acc = 0u;
        for (uint e = 0u; e < e_lim; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            exp_count[e] = c;
            base_group[e] = g_acc;
            if (c > 0u) {
                g_acc += (c + mpg - 1u) / mpg;
            }
        }
        total_groups = min(g_acc, max_groups);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fill group headers (physical slot, count, and zero-padded tail slots).
    const uint num_groups = total_groups;
    for (uint e = tid; e < e_lim; e += tgs) {
        const uint c = exp_count[e];
        if (c > 0u) {
            const uint slot = expert_to_slot[e];
            const uint bg = base_group[e];
            const uint ng = (c + mpg - 1u) / mpg;
            for (uint k = 0u; k < ng; ++k) {
                const uint g = bg + k;
                if (g < num_groups) {
                    const uint rem = c - k * mpg;
                    const uint cnt = min(mpg, rem);
                    out_grp_expert[g] = slot;
                    out_grp_count[g] = cnt;
                    if (cnt < mpg) {
                        const ulong row_base = ulong(g) * ulong(mpg);
                        for (uint q = cnt; q < mpg; ++q) {
                            out_grp_tokens[row_base + ulong(q)] = 0u;
                            out_grp_routes[row_base + ulong(q)] = 0u;
                        }
                    }
                }
            }
        }
    }

    // Pass 3: parallel scatter of (token_idx, route_idx) into each expert's groups.
    const uint safe_topk = max(topk, 1u);
    for (uint rt = tid; rt < R; rt += tgs) {
        const uint e = gate_idx[rt];
        if (e < e_lim && expert_to_slot[e] != 0xFFFFFFFFu) {
            const uint pos = atomic_fetch_add_explicit(
                &write_cursor[e], 1u, memory_order_relaxed);
            const uint g = base_group[e] + pos / mpg;
            const uint slot_in_g = pos % mpg;
            if (g < num_groups) {
                const ulong idx = ulong(g) * ulong(mpg) + ulong(slot_in_g);
                out_grp_tokens[idx] = rt / safe_topk;
                out_grp_routes[idx] = rt;
            }
        }
    }

    // Pass 4: write MTLDispatchThreadgroupsIndirectArguments for gate_up and down.
    if (tid == 0u) {
        const bool active = num_groups > 0u;
        out_indirect_gate_up[0] = active ? grid_x_gate_up : 0u;
        out_indirect_gate_up[1] = active ? num_groups : 0u;
        out_indirect_gate_up[2] = active ? 1u : 0u;
        out_indirect_down[0] = active ? grid_x_down : 0u;
        out_indirect_down[1] = active ? num_groups : 0u;
        out_indirect_down[2] = active ? 1u : 0u;
    }
}

// ---------------------------------------------------------------------------
// moe_combine_local_routes_bf16: EP-sharded MoE local-route combine -> BF16
// ---------------------------------------------------------------------------
// Grid: (ceil(T*D/tg), 1, 1), threadgroup: (tg, 1, 1).
// Sums ONLY routes `rt = t * K + j` whose global expert `gate_idx[rt]` is
// owned by this rank (`expert_to_slot[exp] != 0xFFFFFFFFu`), plus optional
// shared expert output `shared[t, d]` when `include_shared != 0`.
// Peer-owned routes are skipped (never reading stale values in `routed`).
// Tokens with 0 locally-owned routes and `include_shared == 0` write clean 0.0.
kernel void moe_combine_local_routes_bf16(
    const device float* routed [[buffer(0)]],
    const device bfloat16_t* shared [[buffer(1)]],
    const device uint* gate_idx [[buffer(2)]],
    const device uint* expert_to_slot [[buffer(3)]],
    device bfloat16_t* y [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& E [[buffer(8)]],
    constant uint& include_shared [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const ulong idx = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
    const ulong total = ulong(T) * ulong(D);
    if (idx >= total) return;
    const uint t = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(t) * ulong(D));

    float sum = include_shared != 0u ? float(shared[idx]) : 0.0f;
    for (uint j = 0u; j < K; ++j) {
        const uint rt = t * K + j;
        const uint exp = gate_idx[rt];
        if (exp < E && expert_to_slot[exp] != 0xFFFFFFFFu) {
            sum += routed[ulong(rt) * ulong(D) + ulong(d)];
        }
    }
    y[idx] = bfloat16_t(sum);
}

// FP32 variant of moe_combine_local_routes_bf16 for lossless FP32 AllReduce
// across EP ranks (avoids BF16 catastrophic cancellation when ranks hold
// opposing-sign expert outputs).
kernel void moe_combine_local_routes_f32(
    const device float* routed [[buffer(0)]],
    const device bfloat16_t* shared [[buffer(1)]],
    const device uint* gate_idx [[buffer(2)]],
    const device uint* expert_to_slot [[buffer(3)]],
    BF_COHERENT_DEV device float* y [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& E [[buffer(8)]],
    constant uint& include_shared [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    const ulong idx = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
    const ulong total = ulong(T) * ulong(D);
    if (idx >= total) return;
    const uint t = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(t) * ulong(D));

    float sum = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        const uint rt = t * K + j;
        const uint exp = gate_idx[rt];
        if (exp < E && expert_to_slot[exp] != 0xFFFFFFFFu) {
            sum += routed[ulong(rt) * ulong(D) + ulong(d)];
        }
    }
    if (include_shared == 1u) {
        sum += float(shared[idx]);
    } else if (include_shared == 2u) {
        sum += y[idx];
    }
    y[idx] = sum;
}

// ---------------------------------------------------------------------------
// mxfp8_linear_splitk_partial_f32 + deterministic split-K epilogues
// ---------------------------------------------------------------------------
// Split-K MXFP8 linear verify kernels for small batches (M = T in 2..=8) and
// large K (e.g. K = 5120 or K = 2304) with moderate N (e.g. wq_a N=1024,
// wkv N=576). Multiplying threadgroups by `split_k` saturates all 80 M5 Ultra
// GPU cores during speculative verification while keeping two-pass reduction
// 100% deterministic for both BF16 and distributed FP32 outputs.
//
// Partial pass:
//   Grid: (ceil(N / 8), ceil(T / 8), split_k), threadgroup: (S_tg * 32, 1, 1)
//   with S_tg in 1..=8 (e.g. 4 = 128 threads or 8 = 256 threads).
//   Writes FP32 partials[sk, t, n] in [split_k, T, N] row-major layout.

kernel void mxfp8_linear_splitk_partial_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device float* partials [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& split_k [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    threadgroup float red[8 * 64];
    const uint sk = gid.z;
    if (sk >= split_k || T == 0u || N == 0u || K == 0u) return;

    const uint r0 = gid.x * 8u;
    const uint t0 = gid.y * 8u;
    if (r0 >= N || t0 >= T) return;

    const uint G = K >> 5;
    const uint g_per_split = (G + split_k - 1u) / split_k;
    const uint g_split_start = min(sk * g_per_split, G);
    const uint g_split_end = min(g_split_start + g_per_split, G);
    const ulong split_base = ulong(sk) * ulong(T) * ulong(N);
    const uint nsg = tg_size.x >> 5;

    if ((r0 + 8u <= N) && ((K & 31u) == 0u) && (nsg >= 1u) && (nsg <= 8u)) {
        const uint fm = v41_mma_fm(lane);
        const uint fn = v41_mma_fn(lane);
        const uint row = r0 + fm;
        const device uint* wrow = w + ulong(row) * ulong(K >> 2);
        const device uchar* srow = s + ulong(row) * ulong(G);

        simdgroup_matrix<float, 8, 8> acc =
            make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint g_count = g_split_end - g_split_start;
        const uint g_per_sg = (g_count + nsg - 1u) / nsg;
        const uint g_start = g_split_start + min(sg * g_per_sg, g_count);
        const uint g_end = g_split_start + min((sg + 1u) * g_per_sg, g_count);

        for (uint g = g_start; g < g_end; ++g) {
            const uint base = g * 32u;
            const uint2 wb = *reinterpret_cast<const device uint2*>(
                wrow + g * 8u + fn);
            float xa[4];
            float xb[4];
            const uint ta = t0 + fn;
            const uint tb = ta + 1u;
            if (ta < T) {
                v41_load_bf16x4(
                    x + ulong(ta) * ulong(K) + ulong(base) + 4u * fm, xa);
            } else {
                xa[0] = 0.0f; xa[1] = 0.0f; xa[2] = 0.0f; xa[3] = 0.0f;
            }
            if (tb < T) {
                v41_load_bf16x4(
                    x + ulong(tb) * ulong(K) + ulong(base) + 4u * fm, xb);
            } else {
                xb[0] = 0.0f; xb[1] = 0.0f; xb[2] = 0.0f; xb[3] = 0.0f;
            }
            const simdgroup_matrix<float, 8, 8> part =
                v41_fp8_mma8_part(wb.x, wb.y, xa, xb);
            const float sc = v41_e8m0_to_f32(srow[g]) * 256.0f;
            acc.thread_elements()[0] += part.thread_elements()[0] * sc;
            acc.thread_elements()[1] += part.thread_elements()[1] * sc;
        }

        if (nsg == 1u) {
            const uint ta = t0 + fn;
            const uint tb = ta + 1u;
            if (ta < T) {
                partials[split_base + ulong(ta) * ulong(N) + ulong(r0 + fm)] =
                    acc.thread_elements()[0];
            }
            if (tb < T) {
                partials[split_base + ulong(tb) * ulong(N) + ulong(r0 + fm)] =
                    acc.thread_elements()[1];
            }
        } else {
            red[sg * 64u + lane * 2u] = acc.thread_elements()[0];
            red[sg * 64u + lane * 2u + 1u] = acc.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float s0 = 0.0f;
                float s1 = 0.0f;
                for (uint q = 0u; q < nsg; ++q) {
                    s0 += red[q * 64u + lane * 2u];
                    s1 += red[q * 64u + lane * 2u + 1u];
                }
                const uint ta = t0 + fn;
                const uint tb = ta + 1u;
                if (ta < T) {
                    partials[split_base + ulong(ta) * ulong(N) + ulong(r0 + fm)] =
                        s0;
                }
                if (tb < T) {
                    partials[split_base + ulong(tb) * ulong(N) + ulong(r0 + fm)] =
                        s1;
                }
            }
        }
        return;
    }

    // Tail rows when N % 8 != 0: exact MXFP8 dot per row over [g_split_start, g_split_end).
    for (uint r = sg; r < 8u; r += nsg) {
        const uint n = r0 + r;
        if (n >= N) continue;
        const device uint* wrow = w + ulong(n) * ulong(K >> 2);
        const device uchar* srow = s + ulong(n) * ulong(G);
        for (uint q = 0u; q < 8u; ++q) {
            const uint t = t0 + q;
            if (t >= T) break;
            const device bfloat16_t* xr = x + ulong(t) * ulong(K);
            float a = 0.0f;
            for (uint g = g_split_start; g < g_split_end; ++g) {
                const uint k = g * 32u + lane;
                const uint word = wrow[k >> 2];
                const uchar b = uchar((word >> ((k & 3u) * 8u)) & 0xFFu);
                const float sc = v41_e8m0_to_f32(srow[g]);
                a = fma(v41_fp8_to_f32_fast(b) * sc, float(xr[k]), a);
            }
            const float sum = simd_sum(a);
            if (lane == 0u) {
                partials[split_base + ulong(t) * ulong(N) + ulong(n)] = sum;
            }
        }
    }
}

template <typename OutT, typename OutPtr>
inline void splitk_reduce_impl(
    const device float* partials,
    OutPtr y,
    uint total_elems,
    uint split_k,
    uint3 gid,
    uint tid,
    uint3 tg_size)
{
    if ((total_elems & 3u) == 0u) {
        const ulong total4 = ulong(total_elems >> 2);
        const ulong idx4 = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
        if (idx4 >= total4) return;
        const ulong elem0 = idx4 * 4ul;
        float4 acc = float4(0.0f);
        for (uint sk = 0u; sk < split_k; ++sk) {
            acc += *reinterpret_cast<const device float4*>(
                partials + ulong(sk) * ulong(total_elems) + elem0);
        }
        y[elem0 + 0ul] = OutT(acc.x);
        y[elem0 + 1ul] = OutT(acc.y);
        y[elem0 + 2ul] = OutT(acc.z);
        y[elem0 + 3ul] = OutT(acc.w);
        return;
    }
    const ulong idx = ulong(gid.x) * ulong(tg_size.x) + ulong(tid);
    if (idx >= ulong(total_elems)) return;
    float acc = 0.0f;
    for (uint sk = 0u; sk < split_k; ++sk) {
        acc += partials[ulong(sk) * ulong(total_elems) + idx];
    }
    y[idx] = OutT(acc);
}

// Deterministic Split-K FP32 -> BF16 epilogue.
// Grid: (ceil((total_elems / 4) / 256), 1, 1) when total_elems % 4 == 0,
// else (ceil(total_elems / 256), 1, 1); threadgroup: (256, 1, 1).
kernel void splitk_reduce_f32_to_bf16(
    const device float* partials [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& total_elems [[buffer(2)]],
    constant uint& split_k [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    splitk_reduce_impl<bfloat16_t>(
        partials, y, total_elems, split_k, gid, tid, tg_size);
}

// Deterministic Split-K FP32 -> coherent FP32 epilogue (for distributed AllReduce).
// Same dispatch geometry as `splitk_reduce_f32_to_bf16`.
kernel void splitk_reduce_f32(
    const device float* partials [[buffer(0)]],
    BF_COHERENT_DEV device float* y [[buffer(1)]],
    constant uint& total_elems [[buffer(2)]],
    constant uint& split_k [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    splitk_reduce_impl<float>(
        partials, y, total_elems, split_k, gid, tid, tg_size);
}
