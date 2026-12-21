// DeepSeek-V4.1-Flash (oQ4e) MLA-DSA, Engram, and small dense helper kernels.
//
// Standalone MSL: only <metal_stdlib> is included so
// `device.compile_library(src, true)` compiles this file directly.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;
using bfloat16_t = bfloat;

// ---------------------------------------------------------------------------
// Exact scalar decoders / helpers
// ---------------------------------------------------------------------------

inline float mla_fp8_to_f32(uchar b) {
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

inline float mla_e8m0_to_f32(uchar s) {
    return as_type<float>(uint(s) << 23);
}

static inline float mla_sigmoid(float x) {
    const float neg = 1.0f / (1.0f + metal::precise::exp(abs(x)));
    return x < 0.0f ? neg : (1.0f - neg);
}

// IEEE-754 order-preserving float -> uint32 mapping (numeric ascending order).
static inline uint mla_float_to_ordered_u32(float f) {
    uint bits = as_type<uint>(f);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u; // normalize -0.0 to +0.0
    const uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

static inline float4 mla_load_bf16x4(const device bfloat16_t* ptr) {
    const device ushort* p = reinterpret_cast<const device ushort*>(ptr);
    const ushort4 raw = *reinterpret_cast<const device ushort4*>(p);
    return float4(
        as_type<float>(uint(raw.x) << 16),
        as_type<float>(uint(raw.y) << 16),
        as_type<float>(uint(raw.z) << 16),
        as_type<float>(uint(raw.w) << 16));
}

static inline void mla_load_bf16x8(
    const device bfloat16_t* ptr,
    thread float* out)
{
    const uint4 v = *reinterpret_cast<const device uint4*>(ptr);
    const uint w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = as_type<float>((w[i] & 0xFFFFu) << 16);
        out[2 * i + 1] = as_type<float>(w[i] & 0xFFFF0000u);
    }
}

static inline uint mla_bf16_bits(float v) {
    const float r = float(bfloat16_t(v));
    return (as_type<uint>(r) >> 16) & 0xFFFFu;
}

static inline uint mla_bf16_pack2(float a, float b) {
    return mla_bf16_bits(a) | (mla_bf16_bits(b) << 16);
}

static inline uint4 mla_pack_bf16x8(thread const float* v) {
    return uint4(
        mla_bf16_pack2(v[0], v[1]),
        mla_bf16_pack2(v[2], v[3]),
        mla_bf16_pack2(v[4], v[5]),
        mla_bf16_pack2(v[6], v[7]));
}

static inline float mla_reduce16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

static inline void mla_attn_online_update16(
    float dot,
    float scale,
    thread float* maxv,
    thread float* denom,
    thread float* acc,
    thread const float* k)
{
    const float s = simd_sum(dot) * scale;
    const float new_max = max(*maxv, s);
    const float corr = metal::fast::exp(*maxv - new_max);
    const float prob = metal::fast::exp(s - new_max);
    *denom = *denom * corr + prob;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = fma(prob, k[i], acc[i] * corr);
    }
    *maxv = new_max;
}

// Online-softmax state update for one KV row; `nlim` live dims in acc/k.
static inline void mla_attn_online_update(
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
    const float corr = metal::precise::exp(*maxv - new_max);
    const float prob = metal::precise::exp(s - new_max);
    *denom = *denom * corr + prob;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        if (i < nlim) {
            acc[i] = fma(prob, k[i], acc[i] * corr);
        }
    }
    *maxv = new_max;
}

inline float mla_round_e4m3(float x) {
    const float a = min(abs(x), 448.0f);
    const int step_exp = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return x < 0.0f ? -q : q;
}

inline float mla_round_fp4_e2m1(float x) {
    const float a = abs(x);
    float qa = 0.0f;
    if (a > 0.25f) qa = 0.5f;
    if (a >= 0.75f) qa = 1.0f;
    if (a > 1.25f) qa = 1.5f;
    if (a >= 1.75f) qa = 2.0f;
    if (a > 2.5f) qa = 3.0f;
    if (a >= 3.5f) qa = 4.0f;
    if (a > 5.0f) qa = 6.0f;
    return x < 0.0f ? -qa : qa;
}

// Encode a positive (or negative) E4M3FN-representable float (as produced by
// mla_round_e4m3) into its exact FP8 E4M3FN byte.
inline uchar mla_round_e4m3_byte(float x) {
    const float q = mla_round_e4m3(x);
    if (q == 0.0f) return 0u;
    const uint sign = q < 0.0f ? 128u : 0u;
    const float a = abs(q);
    if (a < 0.015625f) { // 2^-6: E4M3FN subnormal range
        const uint m = uint(rint(a * 512.0f));
        return uchar(sign | (m & 7u));
    }
    const uint bits = as_type<uint>(a);
    const uint exp = ((bits >> 23) & 0xFFu) - 120u;
    const uint mant = (bits >> 20) & 7u;
    return uchar(sign | (exp << 3) | mant);
}

// Decode one 32-bit word holding 8 FP4 E2M1 nibbles (little-endian, low nibble
// first) into exact values multiplied by `mul` (pass 16384.0f * scale). Uses
// the Apple Silicon half2 bit-trick so each instruction decodes two nibbles.
static inline void mla_fp4_decode8_h2_scaled(
    uint p,
    float mul,
    thread float* v)
{
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4u * uint(j));
        const float2 f = float2(as_type<half2>(
            ((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x * mul;
        v[j + 4] = f.y * mul;
    }
}

static inline float mla_fp4_nibble_to_f32(uint nib) {
    const uint mag = nib & 7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return (nib & 8u) ? -v : v;
}

// Decode 8 packed FP4 E2M1 nibbles (4 bytes, little-endian, low nibble first)
// and multiply each exact value by the E8M0 power-of-two group scale.
static inline void mla_load_fp4x8_scaled(
    const device uchar* ptr,
    float scale,
    thread float* out)
{
    const uint p = uint(ptr[0]) | (uint(ptr[1]) << 8)
        | (uint(ptr[2]) << 16) | (uint(ptr[3]) << 24);
    float v[8];
    // Decode with the fixed 2^14 multiplier first so extreme E8M0 scales
    // cannot overflow `mul` before the nibble value is applied.
    mla_fp4_decode8_h2_scaled(p, 16384.0f, v);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = v[i] * scale;
    }
}

// Decode 4 packed FP4 E2M1 nibbles (2 bytes, little-endian, low nibble first)
// and multiply each exact value by the E8M0 power-of-two group scale.
static inline float4 mla_load_fp4x4_scaled(
    const device uchar* ptr,
    float scale)
{
    const uint b0 = uint(ptr[0]);
    const uint b1 = uint(ptr[1]);
    return float4(
        mla_fp4_nibble_to_f32(b0 & 15u) * scale,
        mla_fp4_nibble_to_f32(b0 >> 4) * scale,
        mla_fp4_nibble_to_f32(b1 & 15u) * scale,
        mla_fp4_nibble_to_f32(b1 >> 4) * scale);
}

// ---------------------------------------------------------------------------
// compress_kv_ratio2_bf16: 2-way gate softmax pooling + RMSNorm
// ---------------------------------------------------------------------------
// kv / gate: BF16 [T, D]; norm_w: BF16 [D]; out: BF16 [T/2, D].
// Grid: (T/2, 1, 1), threadgroup: (512, 1, 1) (16 simdgroups). D <= 4096.

kernel void compress_kv_ratio2_bf16(
    const device bfloat16_t* kv [[buffer(0)]],
    const device bfloat16_t* gate [[buffer(1)]],
    const device bfloat16_t* norm_w [[buffer(2)]],
    device bfloat16_t* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint row = gid.x;
    if (row * 2u + 1u >= T) return;
    const ulong r0 = ulong(row * 2u) * ulong(D);
    const ulong r1 = r0 + ulong(D);
    const ulong obase = ulong(row) * ulong(D);

    float sumsq = 0.0f;
    float vals[8];
    const bool vec = ((D & 7u) == 0u);
    const uint nvec = D >> 3;
    if (vec) {
        for (uint v = tid; v < nvec; v += 128u) {
            const ulong off = ulong(v) * 8ul;
            float g0[8], g1[8], k0[8], k1[8];
            mla_load_bf16x8(gate + r0 + off, g0);
            mla_load_bf16x8(gate + r1 + off, g1);
            mla_load_bf16x8(kv + r0 + off, k0);
            mla_load_bf16x8(kv + r1 + off, k1);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const float w0 = mla_sigmoid(g0[j] - g1[j]);
                const float val = w0 * k0[j] + (1.0f - w0) * k1[j];
                sumsq = fma(val, val, sumsq);
            }
        }
    } else {
        #pragma unroll
        for (uint t = 0; t < 8u; ++t) {
            const uint d = tid + 128u * t;
            float v = 0.0f;
            if (d < D) {
                const float g0 = float(gate[r0 + ulong(d)]);
                const float g1 = float(gate[r1 + ulong(d)]);
                const float w0 = mla_sigmoid(g0 - g1);
                v = w0 * float(kv[r0 + ulong(d)]) + (1.0f - w0) * float(kv[r1 + ulong(d)]);
            }
            sumsq = fma(v, v, sumsq);
        }
    }
    sumsq = simd_sum(sumsq);

    threadgroup float partials[32];
    threadgroup float rstd_shared = 0.0f;
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) total += partials[i];
        rstd_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rstd_shared;

    if (vec) {
        for (uint v = tid; v < nvec; v += 128u) {
            const ulong off = ulong(v) * 8ul;
            float g0[8], g1[8], k0[8], k1[8], nw[8];
            mla_load_bf16x8(gate + r0 + off, g0);
            mla_load_bf16x8(gate + r1 + off, g1);
            mla_load_bf16x8(kv + r0 + off, k0);
            mla_load_bf16x8(kv + r1 + off, k1);
            mla_load_bf16x8(norm_w + off, nw);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const float w0 = mla_sigmoid(g0[j] - g1[j]);
                vals[j] = (w0 * k0[j] + (1.0f - w0) * k1[j]) * rstd * nw[j];
            }
            *reinterpret_cast<device uint4*>(out + obase + off) =
                mla_pack_bf16x8(vals);
        }
    } else {
        for (uint d = tid; d < D; d += 128u) {
            const float g0 = float(gate[r0 + ulong(d)]);
            const float g1 = float(gate[r1 + ulong(d)]);
            const float w0 = mla_sigmoid(g0 - g1);
            const float val =
                w0 * float(kv[r0 + ulong(d)]) + (1.0f - w0) * float(kv[r1 + ulong(d)]);
            out[obase + ulong(d)] = bfloat16_t(val * rstd * float(norm_w[d]));
        }
    }
}

// ---------------------------------------------------------------------------
// compress_kv_ratio1_bf16: plain RMSNorm on kv[T, D]
// ---------------------------------------------------------------------------
// Grid: (T, 1, 1), threadgroup: (512, 1, 1).

kernel void compress_kv_ratio1_bf16(
    const device bfloat16_t* kv [[buffer(0)]],
    const device bfloat16_t* norm_w [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint row = gid.x;
    if (row >= T) return;
    const ulong base = ulong(row) * ulong(D);

    float sumsq = 0.0f;
    float vals[8];
    const bool vec = ((D & 7u) == 0u);
    const uint nvec = D >> 3;
    if (vec) {
        for (uint v = tid; v < nvec; v += 128u) {
            const ulong off = ulong(v) * 8ul;
            mla_load_bf16x8(kv + base + off, vals);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sumsq = fma(vals[j], vals[j], sumsq);
            }
        }
    } else {
        for (uint d = tid; d < D; d += 128u) {
            const float v = float(kv[base + ulong(d)]);
            sumsq = fma(v, v, sumsq);
        }
    }
    sumsq = simd_sum(sumsq);

    threadgroup float partials[32];
    threadgroup float rstd_shared = 0.0f;
    if (lane == 0u) partials[sg] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) total += partials[i];
        rstd_shared = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rstd_shared;

    if (vec) {
        for (uint v = tid; v < nvec; v += 128u) {
            const ulong off = ulong(v) * 8ul;
            float kvv[8], nw[8];
            mla_load_bf16x8(kv + base + off, kvv);
            mla_load_bf16x8(norm_w + off, nw);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                vals[j] = kvv[j] * rstd * nw[j];
            }
            *reinterpret_cast<device uint4*>(out + base + off) =
                mla_pack_bf16x8(vals);
        }
    } else {
        for (uint d = tid; d < D; d += 128u) {
            out[base + ulong(d)] = bfloat16_t(
                float(kv[base + ulong(d)]) * rstd * float(norm_w[d]));
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_bf16
// ---------------------------------------------------------------------------
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_idx: BF16 [M, D];
// scores: F32 [T, M].
// score[t,m] = sum_h weights[t,h] * max(0, dot(q[t,h], k[m])).
// Causal: valid iff m < (q_start_pos + t + 1) / ratio (ratio >= 1),
// else -INFINITY.
// Grid: (ceil(M/4), T, 1), threadgroup: (256, 1, 1) = 8 simdgroups.
// One threadgroup computes 4 key rows; the 8 simdgroups split the indexer
// heads and merge their weighted partials once in threadgroup memory, which
// keeps even the smallest comp_len grids (64 threadgroups at M=256, T=1)
// latency-hidden and saturates the GPU for larger grids.

kernel void sparse_indexer_scores_bf16(
    const device bfloat16_t* q_idx [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device bfloat16_t* k_idx [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& ratio [[buffer(8)]],
    constant int& q_start_pos [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint t = gid.y;
    if (t >= T) return;
    const uint m_base = gid.x * 4u;
    if (m_base >= M) return;

    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(M);
    const uint nsg = max(n_sg, 1u);

    if (int(m_base) >= visible) {
        if (sg == 0u && lane < 4u) {
            const uint m = m_base + lane;
            if (m < M) scores[score_row + ulong(m)] = -INFINITY;
        }
        return;
    }

    threadgroup float sh_partial[32];

    if (D == 128u) {
        // 128-dim fast path: each half-simdgroup covers a full key row with
        // 16-byte coalesced bf16x8 loads (two key rows in flight per load).
        const uint half_idx = lane >> 4;
        const uint hlane = lane & 15u;
        const uint d0 = hlane * 8u;
        const uint rA = m_base + half_idx;
        const uint rB = m_base + 2u + half_idx;
        const bool vA = rA < M && int(rA) < visible;
        const bool vB = rB < M && int(rB) < visible;
        float kA[8];
        float kB[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            kA[j] = 0.0f;
            kB[j] = 0.0f;
        }
        if (vA) mla_load_bf16x8(k_idx + ulong(rA) * 128ul + ulong(d0), kA);
        if (vB) mla_load_bf16x8(k_idx + ulong(rB) * 128ul + ulong(d0), kB);

        float accA = 0.0f;
        float accB = 0.0f;
        for (uint h = sg; h < H; h += nsg) {
            float qv[8];
            mla_load_bf16x8(
                q_idx + (ulong(t) * ulong(H) + ulong(h)) * 128ul + ulong(d0),
                qv);
            float dA = 0.0f;
            float dB = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dA = fma(qv[j], kA[j], dA);
                dB = fma(qv[j], kB[j], dB);
            }
            const float sA = mla_reduce16(dA);
            const float sB = mla_reduce16(dB);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            accA = fma(w, max(sA, 0.0f), accA);
            accB = fma(w, max(sB, 0.0f), accB);
        }
        if (hlane == 0u) {
            sh_partial[sg * 4u + half_idx] = accA;
            sh_partial[sg * 4u + 2u + half_idx] = accB;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    } else if (((D & 3u) == 0u) && (D <= 128u)) {
        const uint d = lane * 4u;
        const bool lane_valid = d < D;
        float4 k0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane_valid) {
            if (m_base < M && int(m_base) < visible) {
                k0 = mla_load_bf16x4(k_idx + ulong(m_base) * ulong(D) + ulong(d));
            }
            if (m_base + 1u < M && int(m_base + 1u) < visible) {
                k1 = mla_load_bf16x4(k_idx + ulong(m_base + 1u) * ulong(D) + ulong(d));
            }
            if (m_base + 2u < M && int(m_base + 2u) < visible) {
                k2 = mla_load_bf16x4(k_idx + ulong(m_base + 2u) * ulong(D) + ulong(d));
            }
            if (m_base + 3u < M && int(m_base + 3u) < visible) {
                k3 = mla_load_bf16x4(k_idx + ulong(m_base + 3u) * ulong(D) + ulong(d));
            }
        }

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        for (uint h = sg; h < H; h += nsg) {
            float4 q4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane_valid) {
                const device bfloat16_t* qr =
                    q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                q4 = mla_load_bf16x4(qr + ulong(d));
            }
            const float d0 = q4.x * k0.x + q4.y * k0.y + q4.z * k0.z + q4.w * k0.w;
            const float d1 = q4.x * k1.x + q4.y * k1.y + q4.z * k1.z + q4.w * k1.w;
            const float d2 = q4.x * k2.x + q4.y * k2.y + q4.z * k2.z + q4.w * k2.w;
            const float d3 = q4.x * k3.x + q4.y * k3.y + q4.z * k3.z + q4.w * k3.w;
            const float s0 = simd_sum(d0);
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            const float s3 = simd_sum(d3);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            acc0 = fma(w, max(s0, 0.0f), acc0);
            acc1 = fma(w, max(s1, 0.0f), acc1);
            acc2 = fma(w, max(s2, 0.0f), acc2);
            acc3 = fma(w, max(s3, 0.0f), acc3);
        }
        if (lane == 0u) {
            sh_partial[sg * 4u + 0u] = acc0;
            sh_partial[sg * 4u + 1u] = acc1;
            sh_partial[sg * 4u + 2u] = acc2;
            sh_partial[sg * 4u + 3u] = acc3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    } else {
        float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint m = m_base + rr;
            if (m >= M) continue;
            if (int(m) < visible) {
                const device bfloat16_t* kr = k_idx + ulong(m) * ulong(D);
                float acc = 0.0f;
                for (uint h = sg; h < H; h += nsg) {
                    const device bfloat16_t* qr =
                        q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                    float dot = 0.0f;
                    for (uint d = lane; d < D; d += 32u) {
                        dot = fma(float(qr[d]), float(kr[d]), dot);
                    }
                    const float s = simd_sum(dot);
                    const float w = weights[ulong(t) * ulong(H) + ulong(h)];
                    acc = fma(w, max(s, 0.0f), acc);
                }
                accs[rr] = acc;
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                sh_partial[sg * 4u + rr] = accs[rr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_fp4
// ---------------------------------------------------------------------------
// Packed-FP4 gs32 E8M0 twin of `sparse_indexer_scores_bf16`.
// k_packed: packed rows [M, D/2 + D/32]: bytes 0..D/2 hold FP4 E2M1 nibbles
// (2 per byte, low nibble = even column), bytes D/2.. hold one E8M0 biased
// exponent per 32-element group. Every unpacked value is exact in BF16/FP32,
// so the scores are bit-identical to scoring the BF16-quantized keys.
// Grid: (ceil(M/4), T, 1), threadgroup: (256, 1, 1) = 8 simdgroups.

kernel void sparse_indexer_scores_fp4(
    const device bfloat16_t* q_idx [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device uchar* k_packed [[buffer(2)]],
    device float* scores [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& ratio [[buffer(8)]],
    constant int& q_start_pos [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint t = gid.y;
    if (t >= T) return;
    const uint m_base = gid.x * 4u;
    if (m_base >= M) return;

    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(M);
    const uint nsg = max(n_sg, 1u);

    if (int(m_base) >= visible) {
        if (sg == 0u && lane < 4u) {
            const uint m = m_base + lane;
            if (m < M) scores[score_row + ulong(m)] = -INFINITY;
        }
        return;
    }

    threadgroup float sh_partial[32];

    if (D == 128u) {
        // 128-dim fast path: each half-simdgroup covers a full key row with
        // 4-byte (8-nibble) loads plus one E8M0 scale byte per lane.
        const ulong row_bytes = 68ul;
        const uint half_idx = lane >> 4;
        const uint hlane = lane & 15u;
        const uint d0 = hlane * 8u;
        const uint rA = m_base + half_idx;
        const uint rB = m_base + 2u + half_idx;
        const bool vA = rA < M && int(rA) < visible;
        const bool vB = rB < M && int(rB) < visible;
        float kA[8];
        float kB[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            kA[j] = 0.0f;
            kB[j] = 0.0f;
        }
        if (vA) {
            const device uchar* kr = k_packed + ulong(rA) * row_bytes;
            const float scale =
                mla_e8m0_to_f32(kr[64ul + ulong(hlane >> 2)]);
            mla_load_fp4x8_scaled(kr + ulong(hlane) * 4ul, scale, kA);
        }
        if (vB) {
            const device uchar* kr = k_packed + ulong(rB) * row_bytes;
            const float scale =
                mla_e8m0_to_f32(kr[64ul + ulong(hlane >> 2)]);
            mla_load_fp4x8_scaled(kr + ulong(hlane) * 4ul, scale, kB);
        }

        float accA = 0.0f;
        float accB = 0.0f;
        for (uint h = sg; h < H; h += nsg) {
            float qv[8];
            mla_load_bf16x8(
                q_idx + (ulong(t) * ulong(H) + ulong(h)) * 128ul + ulong(d0),
                qv);
            float dA = 0.0f;
            float dB = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dA = fma(qv[j], kA[j], dA);
                dB = fma(qv[j], kB[j], dB);
            }
            const float sA = mla_reduce16(dA);
            const float sB = mla_reduce16(dB);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            accA = fma(w, max(sA, 0.0f), accA);
            accB = fma(w, max(sB, 0.0f), accB);
        }
        if (hlane == 0u) {
            sh_partial[sg * 4u + half_idx] = accA;
            sh_partial[sg * 4u + 2u + half_idx] = accB;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    } else if (((D & 3u) == 0u) && (D <= 128u)) {
        const uint row_bytes = (D >> 1) + (D >> 5);
        const uint d = lane * 4u;
        const bool lane_valid = d < D;
        float4 k0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 k3 = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane_valid) {
            const uint group_scale_off = (D >> 1) + (d >> 5);
            if (m_base < M && int(m_base) < visible) {
                const device uchar* kr =
                    k_packed + ulong(m_base) * ulong(row_bytes);
                k0 = mla_load_fp4x4_scaled(
                    kr + ulong(d >> 1),
                    mla_e8m0_to_f32(kr[group_scale_off]));
            }
            if (m_base + 1u < M && int(m_base + 1u) < visible) {
                const device uchar* kr =
                    k_packed + ulong(m_base + 1u) * ulong(row_bytes);
                k1 = mla_load_fp4x4_scaled(
                    kr + ulong(d >> 1),
                    mla_e8m0_to_f32(kr[group_scale_off]));
            }
            if (m_base + 2u < M && int(m_base + 2u) < visible) {
                const device uchar* kr =
                    k_packed + ulong(m_base + 2u) * ulong(row_bytes);
                k2 = mla_load_fp4x4_scaled(
                    kr + ulong(d >> 1),
                    mla_e8m0_to_f32(kr[group_scale_off]));
            }
            if (m_base + 3u < M && int(m_base + 3u) < visible) {
                const device uchar* kr =
                    k_packed + ulong(m_base + 3u) * ulong(row_bytes);
                k3 = mla_load_fp4x4_scaled(
                    kr + ulong(d >> 1),
                    mla_e8m0_to_f32(kr[group_scale_off]));
            }
        }

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        for (uint h = sg; h < H; h += nsg) {
            float4 q4 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (lane_valid) {
                const device bfloat16_t* qr =
                    q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                q4 = mla_load_bf16x4(qr + ulong(d));
            }
            const float d0 = q4.x * k0.x + q4.y * k0.y + q4.z * k0.z + q4.w * k0.w;
            const float d1 = q4.x * k1.x + q4.y * k1.y + q4.z * k1.z + q4.w * k1.w;
            const float d2 = q4.x * k2.x + q4.y * k2.y + q4.z * k2.z + q4.w * k2.w;
            const float d3 = q4.x * k3.x + q4.y * k3.y + q4.z * k3.z + q4.w * k3.w;
            const float s0 = simd_sum(d0);
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            const float s3 = simd_sum(d3);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            acc0 = fma(w, max(s0, 0.0f), acc0);
            acc1 = fma(w, max(s1, 0.0f), acc1);
            acc2 = fma(w, max(s2, 0.0f), acc2);
            acc3 = fma(w, max(s3, 0.0f), acc3);
        }
        if (lane == 0u) {
            sh_partial[sg * 4u + 0u] = acc0;
            sh_partial[sg * 4u + 1u] = acc1;
            sh_partial[sg * 4u + 2u] = acc2;
            sh_partial[sg * 4u + 3u] = acc3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    } else {
        const uint row_bytes = (D >> 1) + (D >> 5);
        float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint m = m_base + rr;
            if (m >= M) continue;
            if (int(m) < visible) {
                const device uchar* kr =
                    k_packed + ulong(m) * ulong(row_bytes);
                float acc = 0.0f;
                for (uint h = sg; h < H; h += nsg) {
                    const device bfloat16_t* qr =
                        q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                    float dot = 0.0f;
                    for (uint d = lane; d < D; d += 32u) {
                        const uchar byte = kr[d >> 1];
                        const uint nib = (d & 1u) != 0u
                            ? uint(byte >> 4) : uint(byte & 15u);
                        const float kv = mla_fp4_nibble_to_f32(nib)
                            * mla_e8m0_to_f32(
                                kr[(D >> 1) + (d >> 5)]);
                        dot = fma(float(qr[d]), kv, dot);
                    }
                    const float s = simd_sum(dot);
                    const float w = weights[ulong(t) * ulong(H) + ulong(h)];
                    acc = fma(w, max(s, 0.0f), acc);
                }
                accs[rr] = acc;
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                sh_partial[sg * 4u + rr] = accs[rr];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            float total = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                total += sh_partial[s * 4u + lane];
            }
            const uint m = m_base + lane;
            if (m < M) {
                scores[score_row + ulong(m)] =
                    int(m) < visible ? total : -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_tree_mask_f32
// ---------------------------------------------------------------------------
// In-place tree mask on F32 indexer scores `[T, M]`.
// Columns [tree_key_start, tree_key_start + tree_key_count) hold tree keys
// j = 0..tree_key_count-1 (tree_key_count <= 32). For each query tree row
// q in [0, T), every non-ancestor tree key is masked to -INFINITY according
// to tree_mask[q] (bit j set iff tree key j is an ancestor of or equal to
// query q). Prefix score columns and visible tree keys are left untouched.
// This post-mask works with scores from either the standard or NAX indexer.
// Grid: (T, 1, 1), threadgroup: (32, 1, 1).

kernel void sparse_indexer_scores_tree_mask_f32(
    device float* scores [[buffer(0)]],
    const device uint* tree_mask [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& tree_key_start [[buffer(4)]],
    constant uint& tree_key_count [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint q = gid.x;
    if (q >= T || tree_key_count == 0u || tree_key_start >= M) return;
    const uint count =
        min(min(tree_key_count, 32u), M - tree_key_start);
    const uint maskq = tree_mask[q];
    device float* srow = scores + ulong(q) * ulong(M);
    for (uint j = lane; j < count; j += 32u) {
        if (((maskq >> j) & 1u) == 0u) {
            srow[tree_key_start + j] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_topk_select
// ---------------------------------------------------------------------------
// scores: F32 [T, M] (mutated: picked entries set to -INFINITY);
// out_idx: int32 [T, topk] selected indices ascending, remaining slots -1.
// Grid: (T, 1, 1), threadgroup: (256, 1, 1).

static inline bool mla_topk_selected(
    uint key,
    uint prefix,
    uint mask,
    bool bin_complete,
    uint tie_limit,
    uint m,
    uint neg_inf_key)
{
    if (key == neg_inf_key) return false;
    if (bin_complete) return (key & mask) >= prefix;
    return key > prefix || (key == prefix && m <= tie_limit);
}

kernel void sparse_indexer_topk_select(
    device float* scores [[buffer(0)]],
    device int* out_idx [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& topk [[buffer(4)]],
    constant uint& ratio [[buffer(5)]],
    constant int& q_start_pos [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    const uint row = t;
    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    uint visible = pos >= 0 ? uint((pos + 1) / r) : 0u;
    if (visible > M) visible = M;

    const uint cap = topk < 512u ? topk : 512u;
    const uint n_select = visible < cap ? visible : cap;
    device float* srow = scores + ulong(row) * ulong(M);
    device int* orow = out_idx + ulong(row) * ulong(topk);

    // Short prompts: every visible key is selected, already in chronological order.
    if (visible <= topk) {
        for (uint j = tid; j < topk; j += 256u) {
            orow[j] = j < visible ? int(j) : -1;
        }
        for (uint m = tid; m < visible; m += 256u) {
            srow[m] = -INFINITY;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint sh_counts[256];
    threadgroup uint sh_warp[8];
    threadgroup uint sh_bin;
    threadgroup uint sh_acc;
    threadgroup uint sh_count;
    threadgroup uint sh_tie_limit;
    threadgroup uint sh_total;

    const uint neg_inf_key = mla_float_to_ordered_u32(-INFINITY);

    // Radix-select the exact n_select-th largest ordered key. Each pass is one
    // coalesced scan over 0..visible; typical data finishes in 2 passes and
    // stops early whenever the cutoff bin is selected completely.
    uint prefix = 0u;
    uint mask = 0u;
    uint rank = n_select;
    bool bin_complete = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = tid; m < visible; m += 256u) {
            const uint key = mla_float_to_ordered_u32(srow[m]);
            if ((key & mask) == prefix) {
                const uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel descending-bin scan: thread tid owns bin (255 - tid),
        // warp-scan the counts, then the unique thread whose prefix crosses
        // `rank` publishes the chosen bin.
        const uint slane = tid & 31u;
        const uint swid = tid >> 5;
        const uint hcount =
            atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
        uint hscan = hcount;
        #pragma unroll
        for (uint d = 1u; d < 32u; d <<= 1) {
            const uint up = simd_shuffle_up(hscan, d);
            if (slane >= d) hscan += up;
        }
        if (slane == 31u) sh_warp[swid] = hscan;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint w = sh_warp[i];
                sh_warp[i] = acc;
                acc += w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hprefix = sh_warp[swid] + hscan;
        const uint hbefore = hprefix - hcount;
        if (hcount > 0u && hprefix >= rank && hbefore < rank) {
            sh_bin = 255u - tid;
            sh_acc = hbefore;
            sh_count = hcount;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = sh_bin;
        const uint acc = sh_acc;
        const uint c = sh_count;
        prefix |= (b << shift);
        mask |= (0xFFu << shift);
        rank -= acc;
        if (c == rank) {
            bin_complete = true;
            break;
        }
    }

    // Exact threshold key found (when !bin_complete): take all strictly greater
    // keys plus the `rank` lowest-index ties at the threshold.
    const uint chunk = (visible + 255u) / 256u;
    const uint cstart = min(tid * chunk, visible);
    const uint cend = min(cstart + chunk, visible);
    uint tie_limit = 0xFFFFFFFFu;
    if (!bin_complete) {
        uint local_ties = 0u;
        for (uint m = cstart; m < cend; ++m) {
            if (mla_float_to_ordered_u32(srow[m]) == prefix) ++local_ties;
        }
        sh_counts[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint limit = 0u;
            if (prefix != neg_inf_key) {
                uint acc = 0u;
                uint target = 0u;
                uint offset_in_chunk = 0u;
                bool found = false;
                for (uint th = 0u; th < 256u; ++th) {
                    const uint c = sh_counts[th];
                    if (acc + c >= rank) {
                        target = th;
                        offset_in_chunk = rank - acc;
                        found = true;
                        break;
                    }
                    acc += c;
                }
                if (found) {
                    const uint tstart = min(target * chunk, visible);
                    const uint tend = min(tstart + chunk, visible);
                    uint seen = 0u;
                    for (uint m = tstart; m < tend; ++m) {
                        if (mla_float_to_ordered_u32(srow[m]) == prefix) {
                            ++seen;
                            if (seen == offset_in_chunk) {
                                limit = m;
                                break;
                            }
                        }
                    }
                }
            }
            sh_tie_limit = limit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_limit = sh_tie_limit;
    }

    // Count selected entries in each contiguous chunk, prefix-sum the counts,
    // then write selected indices directly in chronological (ascending) order.
    uint local_count = 0u;
    for (uint m = cstart; m < cend; ++m) {
        const uint key = mla_float_to_ordered_u32(srow[m]);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, m, neg_inf_key)) {
            ++local_count;
        }
    }
    const uint lane = tid & 31u;
    const uint wid = tid >> 5;
    uint scan = local_count;
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) {
        const uint up = simd_shuffle_up(scan, d);
        if (lane >= d) scan += up;
    }
    if (lane == 31u) sh_warp[wid] = scan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint w = sh_warp[i];
            sh_warp[i] = acc;
            acc += w;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nv = sh_total;
    uint slot = sh_warp[wid] + scan - local_count;
    for (uint m = cstart; m < cend; ++m) {
        const float v = srow[m];
        const uint key = mla_float_to_ordered_u32(v);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, m, neg_inf_key)) {
            if (slot < topk) orow[slot] = int(m);
            ++slot;
            srow[m] = -INFINITY;
        }
    }
    for (uint j = nv + tid; j < topk; j += 256u) {
        orow[j] = -1;
    }
}

// ---------------------------------------------------------------------------
// sparse_mla_attn_sink_bf16
// ---------------------------------------------------------------------------
// q: BF16 [T, H, D]; kv_local: BF16 [local_len, D]; kv_comp: BF16 [comp_len, D];
// ci: int32 [T, topk]; sink: F32 [H]; out: BF16 [T, H, D].
// Query row t is at relative position q_start_pos + t and attends to local rows
// j in [max(0, pos - window_size + 1), min(pos, local_len - 1)] plus compressed
// rows ci[t, s] >= 0. The 8 simdgroups each own a strided slice of the local
// and compressed rows and produce a partial online-softmax state; the partials
// plus the sink entry are merged once in threadgroup memory.
// Grid: (ceil(H/2), T, 1), threadgroup: (256, 1, 1) = 8 simdgroups per pair of
// heads. All heads in a token attend to the exact same KV rows, so pairing two
// heads per threadgroup halves KV bandwidth and amortizes the row load/dot
// setup. The 8 simdgroups split local + compressed rows and merge their
// partial online-softmax states in threadgroup memory (one head at a time to
// keep the shared accumulator at 16 KB).
//
// D == 512 fast path: each lane owns 16 contiguous dims, so KV rows are read
// with two 16-byte coalesced `uint4` (bf16x8) loads per lane and reused for
// both heads' dot products.

kernel void sparse_mla_attn_sink_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv_local [[buffer(1)]],
    const device bfloat16_t* kv_comp [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    const device float* sink [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& local_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant uint& comp_len [[buffer(11)]],
    constant uint& topk [[buffer(12)]],
    constant int& q_start_pos [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)T;
    const uint h = gid.x;
    const uint t = gid.y;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5;
    const uint nsg = min(n_sg, 32u);
    const int pos = q_start_pos + int(t);
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(local_len) - 1);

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
    const device int* crow = ci + ulong(t) * ulong(topk);
    if (fast) {
        const uint d0 = lane * 16u;
        mla_load_bf16x8(q + qbase + ulong(d0), qv);
        mla_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(j) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device bfloat16_t* kvr =
                kv_comp + ulong(uint(idx)) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(j) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float k = float(kvr[lane + 32u * i]);
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device bfloat16_t* kvr =
                kv_comp + ulong(uint(idx)) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float k = float(kvr[lane + 32u * i]);
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
    }

    // Batched partial merge: publish per-simdgroup softmax state, compute the
    // global max/denominator, then merge accumulators in batches of 8
    // simdgroups through a 16 KB `sh_acc[8][512]` buffer. This supports up to
    // 32 simdgroups (1024 threads) within the 32 KB threadgroup-memory limit.
    threadgroup float sh_max[32];
    threadgroup float sh_denom[32];
    threadgroup float sh_acc[8][512];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    if (nsg <= 8u) {
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sh_acc[sg][d0 + i] = acc[i];
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                sh_acc[sg][lane + 32u * i] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_v = sink[h];
    float total_max = sink_v;
    float total_denom = 1.0f;
    float total_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;

    if (nsg <= 8u) {
        // Single-batch path (256-thread dispatch): the original single-barrier
        // merge with all softmax math confined to simdgroup 0.
        if (sg == 0u) {
            for (uint s = 0u; s < nsg; ++s) {
                if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
            }
            total_denom = metal::fast::exp(sink_v - total_max);
            float corr_s[8];
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                corr_s[s] = 0.0f;
                if (s < nsg && sh_denom[s] > 0.0f) {
                    corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                    total_denom += sh_denom[s] * corr_s[s];
                }
            }
            if (fast) {
                const uint d0 = lane * 16u;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s < nsg && corr_s[s] != 0.0f) {
                        #pragma unroll
                        for (uint i = 0u; i < 16u; ++i) {
                            total_acc[i] += sh_acc[s][d0 + i] * corr_s[s];
                        }
                    }
                }
            } else {
                for (uint i = 0u; i < d_per_lane; ++i) {
                    const uint dim = lane + 32u * i;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < nsg && corr_s[s] != 0.0f) {
                            total_acc[i] += sh_acc[s][dim] * corr_s[s];
                        }
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
        }
        total_denom = metal::fast::exp(sink_v - total_max);
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) {
                total_denom += sh_denom[s]
                    * metal::fast::exp(sh_max[s] - total_max);
            }
        }
        for (uint batch = 0u; batch < nsg; batch += 8u) {
            if (batch > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint local_s = sg - batch;
            if (sg >= batch && local_s < 8u) {
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        sh_acc[local_s][d0 + i] = acc[i];
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        sh_acc[local_s][lane + 32u * i] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint n_batch = min(8u, nsg - batch);
                float corr_b[8];
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    corr_b[s] = 0.0f;
                    if (s < n_batch && sh_denom[batch + s] > 0.0f) {
                        corr_b[s] =
                            metal::fast::exp(sh_max[batch + s] - total_max);
                    }
                }
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < n_batch && corr_b[s] != 0.0f) {
                            #pragma unroll
                            for (uint i = 0u; i < 16u; ++i) {
                                total_acc[i] +=
                                    sh_acc[s][d0 + i] * corr_b[s];
                            }
                        }
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        const uint dim = lane + 32u * i;
                        #pragma unroll
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < n_batch && corr_b[s] != 0.0f) {
                                total_acc[i] += sh_acc[s][dim] * corr_b[s];
                            }
                        }
                    }
                }
            }
        }
    }
    if (sg == 0u) {
        const float inv = 1.0f / total_denom;
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[qbase + ulong(d0 + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                out[qbase + ulong(dim)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_mla_attn_tree_bf16: lossless speculative-tree sparse MLA attention
// ---------------------------------------------------------------------------
// Identical online-softmax / sink merge math and buffer layout to
// `sparse_mla_attn_sink_bf16`, with tree-aware raw-key visibility:
//   kv_local holds `raw_prefix_len` raw prefix rows followed by `tree_len`
//   raw tree KV rows. Query tree row q attends to:
//     * raw prefix row k < raw_prefix_len iff
//         kv_prefix_start_pos + k in [tree_pos[q] - window_size + 1,
//                                      tree_pos[q]],
//     * tree row j (buffer row raw_prefix_len + j) iff bit j is set in
//       tree_mask[q] (ancestor-or-self), j < tree_len and j < 32, and
//       tree_pos[j] >= tree_pos[q] - window_size + 1,
//     * compressed prefix rows ci[q, s] (strictly before the tree).
// Columns/rows are consumed in chronological sequence order so each node's
// result is bit-identical to `sparse_mla_attn_sink_bf16` run on its linear
// root-to-node branch.
// `local_len` and `q_start_pos` are retained for signature parity with
// `sparse_mla_attn_sink_bf16`; tree visibility uses `tree_pos` +
// `kv_prefix_start_pos` + `window_size` instead of the linear causal window.
// Grid: (H, T, 1), threadgroup: (256 or 512, 1, 1).

kernel void sparse_mla_attn_tree_bf16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv_local [[buffer(1)]],
    const device bfloat16_t* kv_comp [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    const device float* sink [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& local_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant uint& comp_len [[buffer(11)]],
    constant uint& topk [[buffer(12)]],
    constant int& q_start_pos [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    const device uint* tree_mask [[buffer(15)]],
    constant uint& raw_prefix_len [[buffer(16)]],
    constant uint& tree_len [[buffer(17)]],
    const device int* tree_pos [[buffer(18)]],
    constant int& kv_prefix_start_pos [[buffer(19)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)local_len;
    (void)q_start_pos;
    const uint h = gid.x;
    const uint t = gid.y;
    if (t >= T) return;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5;
    const uint nsg = min(n_sg, 32u);
    const uint n_tree = min(tree_len, 32u);
    const uint tmask = tree_mask[t];
    const int qpos = tree_pos[t];
    const int min_pos = qpos - int(window_size) + 1;
    // Visible prefix rows form a contiguous range [p_start, p_end].
    const int p_start = max(0, min_pos - kv_prefix_start_pos);
    const int p_end = min(int(raw_prefix_len) - 1, qpos - kv_prefix_start_pos);
    const uint p_count = (p_end >= p_start) ? uint(p_end - p_start + 1) : 0u;
    // Visible tree rows: ancestor-or-self bits that also satisfy the window.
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
    const device int* crow = ci + ulong(t) * ulong(topk);
    if (fast) {
        const uint d0 = lane * 16u;
        mla_load_bf16x8(q + qbase + ulong(d0), qv);
        mla_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
        // Raw prefix rows: chronological ranks 0..p_count-1.
        for (int k = p_start + int(sg); k <= p_end; k += int(nsg)) {
            const device bfloat16_t* kvr = kv_local + ulong(k) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
        // Tree rows: continue visible-sequence ranks after the prefix.
        uint orank = p_count;
        for (uint j = 0u; j < n_tree; ++j) {
            if (((vis_tree >> j) & 1u) == 0u) continue;
            if ((orank % nsg) == sg) {
                const device bfloat16_t* kvr =
                    kv_local + (ulong(raw_prefix_len) + ulong(j)) * 512ul;
                float kvv[16];
                mla_load_bf16x8(kvr + d0, kvv);
                mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot = fma(qv[i], kvv[i], dot);
                }
                mla_attn_online_update16(
                    dot, scale, &maxv, &denom, acc, kvv);
            }
            ++orank;
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device bfloat16_t* kvr =
                kv_comp + ulong(uint(idx)) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
        for (int k = p_start + int(sg); k <= p_end; k += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(k) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float kk = float(kvr[lane + 32u * i]);
                kvv[i] = kk;
                dot = fma(qv[i], kk, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
        uint orank = p_count;
        for (uint j = 0u; j < n_tree; ++j) {
            if (((vis_tree >> j) & 1u) == 0u) continue;
            if ((orank % nsg) == sg) {
                const device bfloat16_t* kvr =
                    kv_local + (ulong(raw_prefix_len) + ulong(j)) * ulong(D);
                float kvv[16];
                float dot = 0.0f;
                for (uint i = 0; i < d_per_lane; ++i) {
                    const float kk = float(kvr[lane + 32u * i]);
                    kvv[i] = kk;
                    dot = fma(qv[i], kk, dot);
                }
                mla_attn_online_update(
                    dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
            }
            ++orank;
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device bfloat16_t* kvr =
                kv_comp + ulong(uint(idx)) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float kk = float(kvr[lane + 32u * i]);
                kvv[i] = kk;
                dot = fma(qv[i], kk, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
    }

    // Batched partial merge (identical to sparse_mla_attn_sink_bf16).
    threadgroup float sh_max[32];
    threadgroup float sh_denom[32];
    threadgroup float sh_acc[8][512];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    if (nsg <= 8u) {
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sh_acc[sg][d0 + i] = acc[i];
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                sh_acc[sg][lane + 32u * i] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_v = sink[h];
    float total_max = sink_v;
    float total_denom = 1.0f;
    float total_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;

    if (nsg <= 8u) {
        if (sg == 0u) {
            for (uint s = 0u; s < nsg; ++s) {
                if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
            }
            total_denom = metal::fast::exp(sink_v - total_max);
            float corr_s[8];
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                corr_s[s] = 0.0f;
                if (s < nsg && sh_denom[s] > 0.0f) {
                    corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                    total_denom += sh_denom[s] * corr_s[s];
                }
            }
            if (fast) {
                const uint d0 = lane * 16u;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s < nsg && corr_s[s] != 0.0f) {
                        #pragma unroll
                        for (uint i = 0u; i < 16u; ++i) {
                            total_acc[i] += sh_acc[s][d0 + i] * corr_s[s];
                        }
                    }
                }
            } else {
                for (uint i = 0u; i < d_per_lane; ++i) {
                    const uint dim = lane + 32u * i;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < nsg && corr_s[s] != 0.0f) {
                            total_acc[i] += sh_acc[s][dim] * corr_s[s];
                        }
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
        }
        total_denom = metal::fast::exp(sink_v - total_max);
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) {
                total_denom += sh_denom[s]
                    * metal::fast::exp(sh_max[s] - total_max);
            }
        }
        for (uint batch = 0u; batch < nsg; batch += 8u) {
            if (batch > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint local_s = sg - batch;
            if (sg >= batch && local_s < 8u) {
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        sh_acc[local_s][d0 + i] = acc[i];
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        sh_acc[local_s][lane + 32u * i] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint n_batch = min(8u, nsg - batch);
                float corr_b[8];
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    corr_b[s] = 0.0f;
                    if (s < n_batch && sh_denom[batch + s] > 0.0f) {
                        corr_b[s] =
                            metal::fast::exp(sh_max[batch + s] - total_max);
                    }
                }
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < n_batch && corr_b[s] != 0.0f) {
                            #pragma unroll
                            for (uint i = 0u; i < 16u; ++i) {
                                total_acc[i] +=
                                    sh_acc[s][d0 + i] * corr_b[s];
                            }
                        }
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        const uint dim = lane + 32u * i;
                        #pragma unroll
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < n_batch && corr_b[s] != 0.0f) {
                                total_acc[i] += sh_acc[s][dim] * corr_b[s];
                            }
                        }
                    }
                }
            }
        }
    }
    if (sg == 0u) {
        const float inv = 1.0f / total_denom;
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[qbase + ulong(d0 + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                out[qbase + ulong(dim)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_mla_attn_sink_packed_fp4
// ---------------------------------------------------------------------------
// Same as sparse_mla_attn_sink_bf16, but compressed KV rows are stored in the
// packed DeepSeek-V4.1 FP4 format: D/2 bytes of packed FP4 E2M1 nibbles
// (low nibble = even column) followed by D/16 bytes of FP8 E4M3FN group
// scales (group size 16). For D == 512 a row is 288 bytes instead of 1024.

kernel void sparse_mla_attn_sink_packed_fp4(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv_local [[buffer(1)]],
    const device uchar* kv_comp [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    const device float* sink [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& local_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant uint& comp_len [[buffer(11)]],
    constant uint& topk [[buffer(12)]],
    constant int& q_start_pos [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)T;
    const uint h = gid.x;
    const uint t = gid.y;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5;
    const uint comp_row_bytes = (D >> 1) + (D >> 4);
    const uint nsg = min(n_sg, 32u);
    const int pos = q_start_pos + int(t);
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(local_len) - 1);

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
    const device int* crow = ci + ulong(t) * ulong(topk);
    if (fast) {
        const uint d0 = lane * 16u;
        mla_load_bf16x8(q + qbase + ulong(d0), qv);
        mla_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(j) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device uchar* row =
                kv_comp + ulong(uint(idx)) * ulong(comp_row_bytes);
            const uint2 packed = *reinterpret_cast<const device uint2*>(
                row + ulong(lane) * 8ul);
            const float comp_scale =
                mla_fp8_to_f32(row[256ul + ulong(lane)]);
            const float mul = 16384.0f * comp_scale;
            float kvv[16];
            mla_fp4_decode8_h2_scaled(packed.x, mul, kvv);
            mla_fp4_decode8_h2_scaled(packed.y, mul, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
        for (int j = j_start + int(sg); j <= j_end; j += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(j) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float k = float(kvr[lane + 32u * i]);
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device uchar* row =
                kv_comp + ulong(uint(idx)) * ulong(comp_row_bytes);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                const uchar byte = row[ulong(dim >> 1)];
                const uint nib = (dim & 1u)
                    ? uint(byte >> 4)
                    : uint(byte & 0xFu);
                const float comp_scale = mla_fp8_to_f32(
                    row[ulong(D >> 1) + ulong(dim >> 4)]);
                const float k = mla_fp4_nibble_to_f32(nib) * comp_scale;
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
    }

    // Batched partial merge (identical to sparse_mla_attn_sink_bf16).
    threadgroup float sh_max[32];
    threadgroup float sh_denom[32];
    threadgroup float sh_acc[8][512];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    if (nsg <= 8u) {
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sh_acc[sg][d0 + i] = acc[i];
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                sh_acc[sg][lane + 32u * i] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_v = sink[h];
    float total_max = sink_v;
    float total_denom = 1.0f;
    float total_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;

    if (nsg <= 8u) {
        if (sg == 0u) {
            for (uint s = 0u; s < nsg; ++s) {
                if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
            }
            total_denom = metal::fast::exp(sink_v - total_max);
            float corr_s[8];
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                corr_s[s] = 0.0f;
                if (s < nsg && sh_denom[s] > 0.0f) {
                    corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                    total_denom += sh_denom[s] * corr_s[s];
                }
            }
            if (fast) {
                const uint d0 = lane * 16u;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s < nsg && corr_s[s] != 0.0f) {
                        #pragma unroll
                        for (uint i = 0u; i < 16u; ++i) {
                            total_acc[i] += sh_acc[s][d0 + i] * corr_s[s];
                        }
                    }
                }
            } else {
                for (uint i = 0u; i < d_per_lane; ++i) {
                    const uint dim = lane + 32u * i;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < nsg && corr_s[s] != 0.0f) {
                            total_acc[i] += sh_acc[s][dim] * corr_s[s];
                        }
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
        }
        total_denom = metal::fast::exp(sink_v - total_max);
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) {
                total_denom += sh_denom[s]
                    * metal::fast::exp(sh_max[s] - total_max);
            }
        }
        for (uint batch = 0u; batch < nsg; batch += 8u) {
            if (batch > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint local_s = sg - batch;
            if (sg >= batch && local_s < 8u) {
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        sh_acc[local_s][d0 + i] = acc[i];
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        sh_acc[local_s][lane + 32u * i] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint n_batch = min(8u, nsg - batch);
                float corr_b[8];
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    corr_b[s] = 0.0f;
                    if (s < n_batch && sh_denom[batch + s] > 0.0f) {
                        corr_b[s] =
                            metal::fast::exp(sh_max[batch + s] - total_max);
                    }
                }
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < n_batch && corr_b[s] != 0.0f) {
                            #pragma unroll
                            for (uint i = 0u; i < 16u; ++i) {
                                total_acc[i] +=
                                    sh_acc[s][d0 + i] * corr_b[s];
                            }
                        }
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        const uint dim = lane + 32u * i;
                        #pragma unroll
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < n_batch && corr_b[s] != 0.0f) {
                                total_acc[i] += sh_acc[s][dim] * corr_b[s];
                            }
                        }
                    }
                }
            }
        }
    }
    if (sg == 0u) {
        const float inv = 1.0f / total_denom;
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[qbase + ulong(d0 + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                out[qbase + ulong(dim)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_mla_attn_tree_fp4: native packed-FP4 speculative-tree sparse MLA
// ---------------------------------------------------------------------------
// Identical online-softmax / sink merge math and packed-FP4
// compressed-KV decoding to `sparse_mla_attn_sink_packed_fp4`, combined with
// tree-aware raw-key visibility identical to `sparse_mla_attn_tree_bf16`:
//   q: BF16 [T, H, D]; kv_local: BF16 [raw_prefix_len + tree_len, D]
//   (raw prefix rows followed by raw tree KV rows); kv_comp: packed uchar
//   [(D / 2) + (D / 16) bytes per row]; ci: int32 [T, topk]; sink: F32 [H];
//   out: BF16 [T, H, D].
// Query tree row q attends to:
//   * raw prefix row k < raw_prefix_len iff
//       kv_prefix_start_pos + k in [tree_pos[q] - window_size + 1,
//                                    tree_pos[q]],
//   * tree row j (buffer row raw_prefix_len + j) iff bit j is set in
//     tree_mask[q] (ancestor-or-self), j < tree_len and j < 32, and
//     tree_pos[j] >= tree_pos[q] - window_size + 1,
//   * packed compressed rows ci[q, s] (strictly before the tree, plus the
//     staged per-node tree compressed rows at the end of the packed prefix).
// Columns/rows are consumed in chronological sequence order so each node's
// result is bit-identical to `sparse_mla_attn_sink_packed_fp4` run on its
// linear root-to-node branch.
// `local_len` and `q_start_pos` are retained for signature parity with
// `sparse_mla_attn_sink_packed_fp4`; tree visibility uses `tree_pos` +
// `kv_prefix_start_pos` + `window_size` instead of the linear causal window.
// Grid: (H, T, 1), threadgroup: (256 or 512, 1, 1).

kernel void sparse_mla_attn_tree_fp4(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv_local [[buffer(1)]],
    const device uchar* kv_comp [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    const device float* sink [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& local_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant uint& comp_len [[buffer(11)]],
    constant uint& topk [[buffer(12)]],
    constant int& q_start_pos [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    const device uint* tree_mask [[buffer(15)]],
    constant uint& raw_prefix_len [[buffer(16)]],
    constant uint& tree_len [[buffer(17)]],
    const device int* tree_pos [[buffer(18)]],
    constant int& kv_prefix_start_pos [[buffer(19)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    (void)local_len;
    (void)q_start_pos;
    const uint h = gid.x;
    const uint t = gid.y;
    if (t >= T) return;
    const bool fast = (D == 512u);
    const uint d_per_lane = D >> 5;
    const uint comp_row_bytes = (D >> 1) + (D >> 4);
    const uint nsg = min(n_sg, 32u);
    const uint n_tree = min(tree_len, 32u);
    const uint tmask = tree_mask[t];
    const int qpos = tree_pos[t];
    const int min_pos = qpos - int(window_size) + 1;
    // Visible prefix rows form a contiguous range [p_start, p_end].
    const int p_start = max(0, min_pos - kv_prefix_start_pos);
    const int p_end = min(int(raw_prefix_len) - 1, qpos - kv_prefix_start_pos);
    const uint p_count = (p_end >= p_start) ? uint(p_end - p_start + 1) : 0u;
    // Visible tree rows: ancestor-or-self bits that also satisfy the window.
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
    const device int* crow = ci + ulong(t) * ulong(topk);
    if (fast) {
        const uint d0 = lane * 16u;
        mla_load_bf16x8(q + qbase + ulong(d0), qv);
        mla_load_bf16x8(q + qbase + ulong(d0) + 8ul, qv + 8);
        // Raw prefix rows: chronological ranks 0..p_count-1.
        for (int k = p_start + int(sg); k <= p_end; k += int(nsg)) {
            const device bfloat16_t* kvr = kv_local + ulong(k) * 512ul;
            float kvv[16];
            mla_load_bf16x8(kvr + d0, kvv);
            mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
        // Tree rows: continue visible-sequence ranks after the prefix.
        uint orank = p_count;
        for (uint j = 0u; j < n_tree; ++j) {
            if (((vis_tree >> j) & 1u) == 0u) continue;
            if ((orank % nsg) == sg) {
                const device bfloat16_t* kvr =
                    kv_local + (ulong(raw_prefix_len) + ulong(j)) * 512ul;
                float kvv[16];
                mla_load_bf16x8(kvr + d0, kvv);
                mla_load_bf16x8(kvr + d0 + 8u, kvv + 8);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot = fma(qv[i], kvv[i], dot);
                }
                mla_attn_online_update16(
                    dot, scale, &maxv, &denom, acc, kvv);
            }
            ++orank;
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device uchar* row =
                kv_comp + ulong(uint(idx)) * ulong(comp_row_bytes);
            const uint2 packed = *reinterpret_cast<const device uint2*>(
                row + ulong(lane) * 8ul);
            const float comp_scale =
                mla_fp8_to_f32(row[256ul + ulong(lane)]);
            const float mul = 16384.0f * comp_scale;
            float kvv[16];
            mla_fp4_decode8_h2_scaled(packed.x, mul, kvv);
            mla_fp4_decode8_h2_scaled(packed.y, mul, kvv + 8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dot = fma(qv[i], kvv[i], dot);
            }
            mla_attn_online_update16(dot, scale, &maxv, &denom, acc, kvv);
        }
    } else {
        for (uint i = 0; i < d_per_lane; ++i) {
            qv[i] = float(q[qbase + ulong(lane + 32u * i)]);
        }
        for (int k = p_start + int(sg); k <= p_end; k += int(nsg)) {
            const device bfloat16_t* kvr =
                kv_local + ulong(k) * ulong(D);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const float kk = float(kvr[lane + 32u * i]);
                kvv[i] = kk;
                dot = fma(qv[i], kk, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
        uint orank = p_count;
        for (uint j = 0u; j < n_tree; ++j) {
            if (((vis_tree >> j) & 1u) == 0u) continue;
            if ((orank % nsg) == sg) {
                const device bfloat16_t* kvr =
                    kv_local + (ulong(raw_prefix_len) + ulong(j)) * ulong(D);
                float kvv[16];
                float dot = 0.0f;
                for (uint i = 0; i < d_per_lane; ++i) {
                    const float kk = float(kvr[lane + 32u * i]);
                    kvv[i] = kk;
                    dot = fma(qv[i], kk, dot);
                }
                mla_attn_online_update(
                    dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
            }
            ++orank;
        }
        for (uint s = sg; s < topk; s += nsg) {
            const int idx = crow[s];
            if (idx < 0 || uint(idx) >= comp_len) continue;
            const device uchar* row =
                kv_comp + ulong(uint(idx)) * ulong(comp_row_bytes);
            float kvv[16];
            float dot = 0.0f;
            for (uint i = 0; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                const uchar byte = row[ulong(dim >> 1)];
                const uint nib = (dim & 1u)
                    ? uint(byte >> 4)
                    : uint(byte & 0xFu);
                const float comp_scale = mla_fp8_to_f32(
                    row[ulong(D >> 1) + ulong(dim >> 4)]);
                const float k = mla_fp4_nibble_to_f32(nib) * comp_scale;
                kvv[i] = k;
                dot = fma(qv[i], k, dot);
            }
            mla_attn_online_update(
                dot, scale, &maxv, &denom, acc, kvv, d_per_lane);
        }
    }

    // Batched partial merge (identical to sparse_mla_attn_sink_packed_fp4).
    threadgroup float sh_max[32];
    threadgroup float sh_denom[32];
    threadgroup float sh_acc[8][512];
    if (lane == 0u) {
        sh_max[sg] = maxv;
        sh_denom[sg] = denom;
    }
    if (nsg <= 8u) {
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sh_acc[sg][d0 + i] = acc[i];
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                sh_acc[sg][lane + 32u * i] = acc[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_v = sink[h];
    float total_max = sink_v;
    float total_denom = 1.0f;
    float total_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) total_acc[i] = 0.0f;

    if (nsg <= 8u) {
        if (sg == 0u) {
            for (uint s = 0u; s < nsg; ++s) {
                if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
            }
            total_denom = metal::fast::exp(sink_v - total_max);
            float corr_s[8];
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                corr_s[s] = 0.0f;
                if (s < nsg && sh_denom[s] > 0.0f) {
                    corr_s[s] = metal::fast::exp(sh_max[s] - total_max);
                    total_denom += sh_denom[s] * corr_s[s];
                }
            }
            if (fast) {
                const uint d0 = lane * 16u;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    if (s < nsg && corr_s[s] != 0.0f) {
                        #pragma unroll
                        for (uint i = 0u; i < 16u; ++i) {
                            total_acc[i] += sh_acc[s][d0 + i] * corr_s[s];
                        }
                    }
                }
            } else {
                for (uint i = 0u; i < d_per_lane; ++i) {
                    const uint dim = lane + 32u * i;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < nsg && corr_s[s] != 0.0f) {
                            total_acc[i] += sh_acc[s][dim] * corr_s[s];
                        }
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) total_max = max(total_max, sh_max[s]);
        }
        total_denom = metal::fast::exp(sink_v - total_max);
        for (uint s = 0u; s < nsg; ++s) {
            if (sh_denom[s] > 0.0f) {
                total_denom += sh_denom[s]
                    * metal::fast::exp(sh_max[s] - total_max);
            }
        }
        for (uint batch = 0u; batch < nsg; batch += 8u) {
            if (batch > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint local_s = sg - batch;
            if (sg >= batch && local_s < 8u) {
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        sh_acc[local_s][d0 + i] = acc[i];
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        sh_acc[local_s][lane + 32u * i] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint n_batch = min(8u, nsg - batch);
                float corr_b[8];
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    corr_b[s] = 0.0f;
                    if (s < n_batch && sh_denom[batch + s] > 0.0f) {
                        corr_b[s] =
                            metal::fast::exp(sh_max[batch + s] - total_max);
                    }
                }
                if (fast) {
                    const uint d0 = lane * 16u;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < n_batch && corr_b[s] != 0.0f) {
                            #pragma unroll
                            for (uint i = 0u; i < 16u; ++i) {
                                total_acc[i] +=
                                    sh_acc[s][d0 + i] * corr_b[s];
                            }
                        }
                    }
                } else {
                    for (uint i = 0u; i < d_per_lane; ++i) {
                        const uint dim = lane + 32u * i;
                        #pragma unroll
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < n_batch && corr_b[s] != 0.0f) {
                                total_acc[i] += sh_acc[s][dim] * corr_b[s];
                            }
                        }
                    }
                }
            }
        }
    }
    if (sg == 0u) {
        const float inv = 1.0f / total_denom;
        if (fast) {
            const uint d0 = lane * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                out[qbase + ulong(d0 + i)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        } else {
            for (uint i = 0u; i < d_per_lane; ++i) {
                const uint dim = lane + 32u * i;
                out[qbase + ulong(dim)] =
                    bfloat16_t(total_acc[i] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Layer-20 candidate-block pruning kernels
// ---------------------------------------------------------------------------

// scores: F32 [T, M] causal-masked; out_blocks: int32 [T, block_cols]
// (valid block ids ascending, -1 padding). Grid: (T, 1, 1), TG 256.

static inline float mla_candidate_block_max(
    const device float* srow,
    uint M,
    uint block,
    uint block_size,
    uint latest_block,
    uint force_tail_start)
{
    if (block == latest_block || block >= force_tail_start) return INFINITY;
    const uint start = block * block_size;
    const uint end = min(start + block_size, M);
    float mx = -INFINITY;
    for (uint m = start; m < end; ++m) {
        mx = max(mx, srow[m]);
    }
    return mx;
}

kernel void sparse_indexer_candidate_blocks(
    const device float* scores [[buffer(0)]],
    device int* out_blocks [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& block_cols [[buffer(4)]],
    constant uint& block_size [[buffer(5)]],
    constant uint& ratio [[buffer(6)]],
    constant int& q_start_pos [[buffer(7)]],
    constant uint& force_tail_start [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    const uint row = t;
    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    uint visible = pos >= 0 ? uint((pos + 1) / r) : 0u;
    if (visible > M) visible = M;
    const uint n_blocks = (M + block_size - 1u) / block_size;
    const uint latest_block =
        (visible > 0u && block_size > 0u) ? ((visible - 1u) / block_size) : 0xFFFFFFFFu;
    const uint out_row = row * block_cols;
    device int* obrow = out_blocks + ulong(out_row);
    if (n_blocks == 0u || block_cols == 0u || block_size == 0u) {
        for (uint j = tid; j < block_cols; j += 256u) obrow[j] = -1;
        return;
    }
    const device float* srow = scores + ulong(row) * ulong(M);
    const uint rank = block_cols < n_blocks ? block_cols : n_blocks;
    const uint neg_inf_key = mla_float_to_ordered_u32(-INFINITY);

    threadgroup atomic_uint hist[256];
    threadgroup uint sh_counts[256];
    threadgroup uint sh_warp[8];
    threadgroup uint sh_bin;
    threadgroup uint sh_acc;
    threadgroup uint sh_count;
    threadgroup uint sh_tie_limit;
    threadgroup uint sh_total;

    uint prefix = 0u;
    uint mask = 0u;
    uint rem_rank = rank;
    bool bin_complete = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n_blocks; b += 256u) {
            const float v =
                mla_candidate_block_max(
                    srow, M, b, block_size, latest_block, force_tail_start);
            const uint key = mla_float_to_ordered_u32(v);
            if ((key & mask) == prefix) {
                const uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            uint chosen = 0u;
            uint count = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(
                    &hist[uint(bin)], memory_order_relaxed);
                if (acc + c >= rem_rank) {
                    chosen = uint(bin);
                    count = c;
                    break;
                }
                acc += c;
            }
            sh_bin = chosen;
            sh_acc = acc;
            sh_count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = sh_bin;
        const uint acc = sh_acc;
        const uint c = sh_count;
        prefix |= (b << shift);
        mask |= (0xFFu << shift);
        rem_rank -= acc;
        if (c == rem_rank) {
            bin_complete = true;
            break;
        }
    }

    const uint chunk = (n_blocks + 255u) / 256u;
    const uint cstart = min(tid * chunk, n_blocks);
    const uint cend = min(cstart + chunk, n_blocks);
    uint tie_limit = 0xFFFFFFFFu;
    if (!bin_complete) {
        uint local_ties = 0u;
        for (uint b = cstart; b < cend; ++b) {
            const uint key = mla_float_to_ordered_u32(
                mla_candidate_block_max(
                    srow, M, b, block_size, latest_block, force_tail_start));
            if (key == prefix) ++local_ties;
        }
        sh_counts[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint limit = 0u;
            if (prefix != neg_inf_key) {
                uint acc = 0u;
                uint target = 0u;
                uint offset_in_chunk = 0u;
                bool found = false;
                for (uint th = 0u; th < 256u; ++th) {
                    const uint c = sh_counts[th];
                    if (acc + c >= rem_rank) {
                        target = th;
                        offset_in_chunk = rem_rank - acc;
                        found = true;
                        break;
                    }
                    acc += c;
                }
                if (found) {
                    const uint bstart = min(target * chunk, n_blocks);
                    const uint bend = min(bstart + chunk, n_blocks);
                    uint seen = 0u;
                    for (uint b = bstart; b < bend; ++b) {
                        const uint key = mla_float_to_ordered_u32(
                            mla_candidate_block_max(
                                srow, M, b, block_size, latest_block,
                                force_tail_start));
                        if (key == prefix) {
                            ++seen;
                            if (seen == offset_in_chunk) {
                                limit = b;
                                break;
                            }
                        }
                    }
                }
            }
            sh_tie_limit = limit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_limit = sh_tie_limit;
    }

    uint local_count = 0u;
    for (uint b = cstart; b < cend; ++b) {
        const uint key = mla_float_to_ordered_u32(
            mla_candidate_block_max(
                srow, M, b, block_size, latest_block, force_tail_start));
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, b, neg_inf_key)) {
            ++local_count;
        }
    }
    const uint lane = tid & 31u;
    const uint wid = tid >> 5;
    uint scan = local_count;
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) {
        const uint up = simd_shuffle_up(scan, d);
        if (lane >= d) scan += up;
    }
    if (lane == 31u) sh_warp[wid] = scan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint w = sh_warp[i];
            sh_warp[i] = acc;
            acc += w;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nv = sh_total;
    uint slot = sh_warp[wid] + scan - local_count;
    for (uint b = cstart; b < cend; ++b) {
        const uint key = mla_float_to_ordered_u32(
            mla_candidate_block_max(
                srow, M, b, block_size, latest_block, force_tail_start));
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, b, neg_inf_key)) {
            if (slot < block_cols) obrow[slot] = int(b);
            ++slot;
        }
    }
    for (uint j = nv + tid; j < block_cols; j += 256u) {
        obrow[j] = -1;
    }
}

// Multi-TG Pass 1 for candidate-block pruning: reads scores[T, M] once across
// ceil(n_blocks / 4) * T threadgroups (1 simdgroup per block, coalesced
// simd_max). Writes block_max[T, n_blocks] (FP32).
kernel void sparse_indexer_block_max_f32(
    const device float* scores [[buffer(0)]],
    device float* out_block_max [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& block_size [[buffer(4)]],
    constant uint& ratio [[buffer(5)]],
    constant int& q_start_pos [[buffer(6)]],
    constant uint& force_tail_start [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint t = gid.y;
    if (t >= T || M == 0u || block_size == 0u) return;
    const uint n_blocks = (M + block_size - 1u) / block_size;
    const uint b = gid.x * 4u + sg;
    if (b >= n_blocks) return;
    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    uint visible = pos >= 0 ? uint((pos + 1) / r) : 0u;
    if (visible > M) visible = M;
    const uint latest_block =
        (visible > 0u) ? ((visible - 1u) / block_size) : 0xFFFFFFFFu;
    const ulong dst = ulong(t) * ulong(n_blocks) + ulong(b);
    if (b == latest_block || b >= force_tail_start) {
        if (lane == 0u) out_block_max[dst] = INFINITY;
        return;
    }
    const device float* srow = scores + ulong(t) * ulong(M);
    const uint start = b * block_size;
    const uint end = min(start + block_size, M);
    float mx = -INFINITY;
    for (uint m = start + lane; m < end; m += 32u) {
        mx = max(mx, srow[m]);
    }
    mx = simd_max(mx);
    if (lane == 0u) {
        out_block_max[dst] = mx;
    }
}

// Pass 2 for candidate-block pruning: runs the exact same 4-pass radix top-k,
// tie-break, and warp-scan compaction directly on precomputed
// block_max[T, n_blocks] (block_size x smaller than scores).
// Grid: (T, 1, 1), TG 256.
kernel void sparse_indexer_candidate_blocks_from_max(
    const device float* block_max [[buffer(0)]],
    device int* out_blocks [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& n_blocks [[buffer(3)]],
    constant uint& block_cols [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    const ulong out_row = ulong(t) * ulong(block_cols);
    device int* obrow = out_blocks + out_row;
    if (n_blocks == 0u || block_cols == 0u) {
        for (uint j = tid; j < block_cols; j += 256u) obrow[j] = -1;
        return;
    }
    const device float* brow_max = block_max + ulong(t) * ulong(n_blocks);
    const uint rank = block_cols < n_blocks ? block_cols : n_blocks;
    const uint neg_inf_key = mla_float_to_ordered_u32(-INFINITY);

    threadgroup atomic_uint hist[256];
    threadgroup uint sh_counts[256];
    threadgroup uint sh_warp[8];
    threadgroup uint sh_bin;
    threadgroup uint sh_acc;
    threadgroup uint sh_count;
    threadgroup uint sh_tie_limit;
    threadgroup uint sh_total;

    uint prefix = 0u;
    uint mask = 0u;
    uint rem_rank = rank;
    bool bin_complete = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < n_blocks; b += 256u) {
            const uint key = mla_float_to_ordered_u32(brow_max[b]);
            if ((key & mask) == prefix) {
                const uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            uint chosen = 0u;
            uint count = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(
                    &hist[uint(bin)], memory_order_relaxed);
                if (acc + c >= rem_rank) {
                    chosen = uint(bin);
                    count = c;
                    break;
                }
                acc += c;
            }
            sh_bin = chosen;
            sh_acc = acc;
            sh_count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = sh_bin;
        const uint acc = sh_acc;
        const uint c = sh_count;
        prefix |= (b << shift);
        mask |= (0xFFu << shift);
        rem_rank -= acc;
        if (c == rem_rank) {
            bin_complete = true;
            break;
        }
    }

    const uint chunk = (n_blocks + 255u) / 256u;
    const uint cstart = min(tid * chunk, n_blocks);
    const uint cend = min(cstart + chunk, n_blocks);
    uint tie_limit = 0xFFFFFFFFu;
    if (!bin_complete) {
        uint local_ties = 0u;
        for (uint b = cstart; b < cend; ++b) {
            const uint key = mla_float_to_ordered_u32(brow_max[b]);
            if (key == prefix) ++local_ties;
        }
        sh_counts[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint limit = 0u;
            if (prefix != neg_inf_key) {
                uint acc = 0u;
                uint target = 0u;
                uint offset_in_chunk = 0u;
                bool found = false;
                for (uint th = 0u; th < 256u; ++th) {
                    const uint c = sh_counts[th];
                    if (acc + c >= rem_rank) {
                        target = th;
                        offset_in_chunk = rem_rank - acc;
                        found = true;
                        break;
                    }
                    acc += c;
                }
                if (found) {
                    const uint bstart = min(target * chunk, n_blocks);
                    const uint bend = min(bstart + chunk, n_blocks);
                    uint seen = 0u;
                    for (uint b = bstart; b < bend; ++b) {
                        const uint key = mla_float_to_ordered_u32(brow_max[b]);
                        if (key == prefix) {
                            ++seen;
                            if (seen == offset_in_chunk) {
                                limit = b;
                                break;
                            }
                        }
                    }
                }
            }
            sh_tie_limit = limit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_limit = sh_tie_limit;
    }

    uint local_count = 0u;
    for (uint b = cstart; b < cend; ++b) {
        const uint key = mla_float_to_ordered_u32(brow_max[b]);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, b, neg_inf_key)) {
            ++local_count;
        }
    }
    const uint lane = tid & 31u;
    const uint wid = tid >> 5;
    uint scan = local_count;
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) {
        const uint up = simd_shuffle_up(scan, d);
        if (lane >= d) scan += up;
    }
    if (lane == 31u) sh_warp[wid] = scan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint w = sh_warp[i];
            sh_warp[i] = acc;
            acc += w;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nv = sh_total;
    uint slot = sh_warp[wid] + scan - local_count;
    for (uint b = cstart; b < cend; ++b) {
        const uint key = mla_float_to_ordered_u32(brow_max[b]);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, b, neg_inf_key)) {
            if (slot < block_cols) obrow[slot] = int(b);
            ++slot;
        }
    }
    for (uint j = nv + tid; j < block_cols; j += 256u) {
        obrow[j] = -1;
    }
}

// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_idx: BF16 [M, D];
// blocks: int32 [T, block_cols]; scores: F32 [T, block_cols*block_size].
kernel void sparse_indexer_scores_candidates_bf16(
    const device bfloat16_t* q_idx [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device bfloat16_t* k_idx [[buffer(2)]],
    const device int* blocks [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& H [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& M [[buffer(8)]],
    constant uint& ratio [[buffer(9)]],
    constant int& q_start_pos [[buffer(10)]],
    constant uint& block_size [[buffer(11)]],
    constant uint& block_cols [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint t = gid.y;
    if (t >= T) return;
    const uint W = block_cols * block_size;
    const uint m_base = gid.x * 4u;
    if (m_base >= W) return;
    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(W);
    const device int* brow = blocks + ulong(t) * ulong(block_cols);

    if (D == 128u) {
        const uint half_idx = lane >> 4;
        const uint hlane = lane & 15u;
        const uint d0 = hlane * 8u;
        const uint pA = m_base + half_idx;
        const uint pB = m_base + 2u + half_idx;
        int rA = -1;
        int rB = -1;
        if (pA < W) {
            const uint bi = pA / block_size;
            const int blk = brow[bi];
            if (blk >= 0) rA = blk * int(block_size) + int(pA % block_size);
        }
        if (pB < W) {
            const uint bi = pB / block_size;
            const int blk = brow[bi];
            if (blk >= 0) rB = blk * int(block_size) + int(pB % block_size);
        }
        const bool vA = rA >= 0 && uint(rA) < M && rA < visible;
        const bool vB = rB >= 0 && uint(rB) < M && rB < visible;
        float kA[8];
        float kB[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            kA[j] = 0.0f;
            kB[j] = 0.0f;
        }
        if (vA) mla_load_bf16x8(k_idx + ulong(rA) * 128ul + ulong(d0), kA);
        if (vB) mla_load_bf16x8(k_idx + ulong(rB) * 128ul + ulong(d0), kB);
        float accA = 0.0f;
        float accB = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            float qv[8];
            mla_load_bf16x8(
                q_idx + (ulong(t) * ulong(H) + ulong(h)) * 128ul + ulong(d0),
                qv);
            float dA = 0.0f;
            float dB = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dA = fma(qv[j], kA[j], dA);
                dB = fma(qv[j], kB[j], dB);
            }
            const float sA = mla_reduce16(dA);
            const float sB = mla_reduce16(dB);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            accA = fma(w, max(sA, 0.0f), accA);
            accB = fma(w, max(sB, 0.0f), accB);
        }
        if (lane == 0u || lane == 16u) {
            if (pA < W) scores[score_row + ulong(pA)] = vA ? accA : -INFINITY;
            if (pB < W) scores[score_row + ulong(pB)] = vB ? accB : -INFINITY;
        }
        return;
    }

    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint p = m_base + rr;
        if (p >= W) continue;
        const uint bi = p / block_size;
        const int blk = brow[bi];
        int row = -1;
        if (blk >= 0) row = blk * int(block_size) + int(p % block_size);
        float acc = 0.0f;
        if (row >= 0 && uint(row) < M && row < visible) {
            const device bfloat16_t* kr = k_idx + ulong(row) * ulong(D);
            for (uint h = 0u; h < H; ++h) {
                const device bfloat16_t* qr =
                    q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                float dot = 0.0f;
                for (uint d = lane; d < D; d += 32u) {
                    dot = fma(float(qr[d]), float(kr[d]), dot);
                }
                const float s = simd_sum(dot);
                const float w = weights[ulong(t) * ulong(H) + ulong(h)];
                acc = fma(w, max(s, 0.0f), acc);
            }
        } else {
            acc = -INFINITY;
        }
        if (lane == 0u) scores[score_row + ulong(p)] = acc;
    }
}

// Packed-FP4 gs32 E8M0 twin of `sparse_indexer_scores_candidates_bf16`.
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_packed: packed rows
// [M, D/2 + D/32]; blocks: int32 [T, block_cols];
// scores: F32 [T, block_cols*block_size].
kernel void sparse_indexer_scores_candidates_fp4(
    const device bfloat16_t* q_idx [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device uchar* k_packed [[buffer(2)]],
    const device int* blocks [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& H [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant uint& M [[buffer(8)]],
    constant uint& ratio [[buffer(9)]],
    constant int& q_start_pos [[buffer(10)]],
    constant uint& block_size [[buffer(11)]],
    constant uint& block_cols [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint t = gid.y;
    if (t >= T) return;
    const uint W = block_cols * block_size;
    const uint m_base = gid.x * 4u;
    if (m_base >= W) return;
    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(W);
    const device int* brow = blocks + ulong(t) * ulong(block_cols);

    if (D == 128u) {
        const ulong row_bytes = 68ul;
        const uint half_idx = lane >> 4;
        const uint hlane = lane & 15u;
        const uint d0 = hlane * 8u;
        const uint pA = m_base + half_idx;
        const uint pB = m_base + 2u + half_idx;
        int rA = -1;
        int rB = -1;
        if (pA < W) {
            const uint bi = pA / block_size;
            const int blk = brow[bi];
            if (blk >= 0) rA = blk * int(block_size) + int(pA % block_size);
        }
        if (pB < W) {
            const uint bi = pB / block_size;
            const int blk = brow[bi];
            if (blk >= 0) rB = blk * int(block_size) + int(pB % block_size);
        }
        const bool vA = rA >= 0 && uint(rA) < M && rA < visible;
        const bool vB = rB >= 0 && uint(rB) < M && rB < visible;
        float kA[8];
        float kB[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            kA[j] = 0.0f;
            kB[j] = 0.0f;
        }
        if (vA) {
            const device uchar* kr =
                k_packed + ulong(uint(rA)) * row_bytes;
            const float scale =
                mla_e8m0_to_f32(kr[64ul + ulong(hlane >> 2)]);
            mla_load_fp4x8_scaled(kr + ulong(hlane) * 4ul, scale, kA);
        }
        if (vB) {
            const device uchar* kr =
                k_packed + ulong(uint(rB)) * row_bytes;
            const float scale =
                mla_e8m0_to_f32(kr[64ul + ulong(hlane >> 2)]);
            mla_load_fp4x8_scaled(kr + ulong(hlane) * 4ul, scale, kB);
        }
        float accA = 0.0f;
        float accB = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            float qv[8];
            mla_load_bf16x8(
                q_idx + (ulong(t) * ulong(H) + ulong(h)) * 128ul + ulong(d0),
                qv);
            float dA = 0.0f;
            float dB = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dA = fma(qv[j], kA[j], dA);
                dB = fma(qv[j], kB[j], dB);
            }
            const float sA = mla_reduce16(dA);
            const float sB = mla_reduce16(dB);
            const float w = weights[ulong(t) * ulong(H) + ulong(h)];
            accA = fma(w, max(sA, 0.0f), accA);
            accB = fma(w, max(sB, 0.0f), accB);
        }
        if (lane == 0u || lane == 16u) {
            if (pA < W) scores[score_row + ulong(pA)] = vA ? accA : -INFINITY;
            if (pB < W) scores[score_row + ulong(pB)] = vB ? accB : -INFINITY;
        }
        return;
    }

    const uint row_bytes = (D >> 1) + (D >> 5);
    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint p = m_base + rr;
        if (p >= W) continue;
        const uint bi = p / block_size;
        const int blk = brow[bi];
        int row = -1;
        if (blk >= 0) row = blk * int(block_size) + int(p % block_size);
        float acc = 0.0f;
        if (row >= 0 && uint(row) < M && row < visible) {
            const device uchar* kr =
                k_packed + ulong(uint(row)) * ulong(row_bytes);
            for (uint h = 0u; h < H; ++h) {
                const device bfloat16_t* qr =
                    q_idx + (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
                float dot = 0.0f;
                for (uint d = lane; d < D; d += 32u) {
                    const uchar byte = kr[d >> 1];
                    const uint nib = (d & 1u) != 0u
                        ? uint(byte >> 4) : uint(byte & 15u);
                    const float kv = mla_fp4_nibble_to_f32(nib)
                        * mla_e8m0_to_f32(kr[(D >> 1) + (d >> 5)]);
                    dot = fma(float(qr[d]), kv, dot);
                }
                const float s = simd_sum(dot);
                const float w = weights[ulong(t) * ulong(H) + ulong(h)];
                acc = fma(w, max(s, 0.0f), acc);
            }
        } else {
            acc = -INFINITY;
        }
        if (lane == 0u) scores[score_row + ulong(p)] = acc;
    }
}

// scores: F32 [T, W] compact candidate scores; blocks: int32 [T, block_cols];
// out_idx: int32 [T, topk] selected key ids ascending, -1 padding.
kernel void sparse_indexer_candidate_select(
    device float* scores [[buffer(0)]],
    const device int* blocks [[buffer(1)]],
    device int* out_idx [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& block_cols [[buffer(5)]],
    constant uint& topk [[buffer(6)]],
    constant uint& block_size [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    device float* srow = scores + ulong(t) * ulong(W);
    device int* orow = out_idx + ulong(t) * ulong(topk);
    const device int* brow = blocks + ulong(t) * ulong(block_cols);
    const uint cap = topk < 512u ? topk : 512u;
    if (W == 0u || topk == 0u) {
        for (uint j = tid; j < topk; j += 256u) orow[j] = -1;
        return;
    }
    const uint n_select = W < cap ? W : cap;
    const uint neg_inf_key = mla_float_to_ordered_u32(-INFINITY);

    threadgroup atomic_uint hist[256];
    threadgroup uint sh_counts[256];
    threadgroup uint sh_warp[8];
    threadgroup uint sh_bin;
    threadgroup uint sh_acc;
    threadgroup uint sh_count;
    threadgroup uint sh_tie_limit;
    threadgroup uint sh_total;

    uint prefix = 0u;
    uint mask = 0u;
    uint rank = n_select;
    bool bin_complete = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = tid; m < W; m += 256u) {
            const uint key = mla_float_to_ordered_u32(srow[m]);
            if ((key & mask) == prefix) {
                const uint bin = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            uint chosen = 0u;
            uint count = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(
                    &hist[uint(bin)], memory_order_relaxed);
                if (acc + c >= rank) {
                    chosen = uint(bin);
                    count = c;
                    break;
                }
                acc += c;
            }
            sh_bin = chosen;
            sh_acc = acc;
            sh_count = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = sh_bin;
        const uint acc = sh_acc;
        const uint c = sh_count;
        prefix |= (b << shift);
        mask |= (0xFFu << shift);
        rank -= acc;
        if (c == rank) {
            bin_complete = true;
            break;
        }
    }

    const uint chunk = (W + 255u) / 256u;
    const uint cstart = min(tid * chunk, W);
    const uint cend = min(cstart + chunk, W);
    uint tie_limit = 0xFFFFFFFFu;
    if (!bin_complete) {
        uint local_ties = 0u;
        for (uint m = cstart; m < cend; ++m) {
            if (mla_float_to_ordered_u32(srow[m]) == prefix) ++local_ties;
        }
        sh_counts[tid] = local_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint limit = 0u;
            if (prefix != neg_inf_key) {
                uint acc = 0u;
                uint target = 0u;
                uint offset_in_chunk = 0u;
                bool found = false;
                for (uint th = 0u; th < 256u; ++th) {
                    const uint c = sh_counts[th];
                    if (acc + c >= rank) {
                        target = th;
                        offset_in_chunk = rank - acc;
                        found = true;
                        break;
                    }
                    acc += c;
                }
                if (found) {
                    const uint mstart = min(target * chunk, W);
                    const uint mend = min(mstart + chunk, W);
                    uint seen = 0u;
                    for (uint m = mstart; m < mend; ++m) {
                        if (mla_float_to_ordered_u32(srow[m]) == prefix) {
                            ++seen;
                            if (seen == offset_in_chunk) {
                                limit = m;
                                break;
                            }
                        }
                    }
                }
            }
            sh_tie_limit = limit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_limit = sh_tie_limit;
    }

    uint local_count = 0u;
    for (uint m = cstart; m < cend; ++m) {
        const uint key = mla_float_to_ordered_u32(srow[m]);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, m, neg_inf_key)) {
            ++local_count;
        }
    }
    const uint lane = tid & 31u;
    const uint wid = tid >> 5;
    uint scan = local_count;
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1) {
        const uint up = simd_shuffle_up(scan, d);
        if (lane >= d) scan += up;
    }
    if (lane == 31u) sh_warp[wid] = scan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint w = sh_warp[i];
            sh_warp[i] = acc;
            acc += w;
        }
        sh_total = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nv = sh_total;
    uint slot = sh_warp[wid] + scan - local_count;
    for (uint m = cstart; m < cend; ++m) {
        const float v = srow[m];
        const uint key = mla_float_to_ordered_u32(v);
        if (mla_topk_selected(
                key, prefix, mask, bin_complete, tie_limit, m, neg_inf_key)) {
            const uint bi = m / block_size;
            const int blk = brow[bi];
            const int id = blk >= 0
                ? blk * int(block_size) + int(m % block_size)
                : -1;
            if (slot < topk) orow[slot] = id;
            ++slot;
            srow[m] = -INFINITY;
        }
    }
    for (uint j = nv + tid; j < topk; j += 256u) {
        orow[j] = -1;
    }
}

// ---------------------------------------------------------------------------
// engram_dequant_rows_bf16
// ---------------------------------------------------------------------------
// rows: [num_rows, 264] = 256 B F8_E4M3 + 8 B F8_E8M0 scales (gs=32);
// out: BF16 [num_rows, 256]. Grid: (num_rows, 1, 1), threadgroup: (256,1,1).

kernel void engram_dequant_rows_bf16(
    const device uchar* rows [[buffer(0)]],
    device bfloat16_t* out [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    // 256 threads handle 8 rows: one warp per row, each lane decodes 8
    // contiguous FP8 codes (one scale group) with a uint2 load and writes
    // 8 BF16 values as one coalesced uint4 store.
    const uint row = gid.x * 8u + (tid >> 5);
    if (row >= num_rows) return;
    const uint lane = tid & 31u;
    const uint col = lane * 8u;
    const ulong rbase = ulong(row) * 264ul;
    const uint2 codes = *reinterpret_cast<const device uint2*>(rows + rbase + ulong(col));
    const uchar sb = rows[rbase + 256ul + ulong(col >> 5)];
    const float scale = mla_e8m0_to_f32(sb);
    const uint c[2] = {codes.x, codes.y};
    float vals[8];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint w = c[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vals[i * 4 + j] =
                mla_fp8_to_f32(uchar((w >> (8u * uint(j))) & 0xFFu)) * scale;
        }
    }
    *reinterpret_cast<device uint4*>(
        out + ulong(row) * 256ul + ulong(col)) = mla_pack_bf16x8(vals);
}

// ---------------------------------------------------------------------------
// engram_gate_add_bf16
// ---------------------------------------------------------------------------
// h: BF16 [T, 4, D] in/out; kv: BF16 [T, 5*D] (first 4*D key, last D value);
// q_weight / k_weight: BF16 [4, D]; eps.
// Grid: (T, 4, 1), threadgroup: (1024, 1, 1).

kernel void engram_gate_add_bf16(
    device bfloat16_t* h [[buffer(0)]],
    const device bfloat16_t* kv [[buffer(1)]],
    const device bfloat16_t* q_weight [[buffer(2)]],
    const device bfloat16_t* k_weight [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint t = gid.x;
    const uint s = gid.y;
    if (t >= T || s >= 4u) return;

    const ulong hbase = (ulong(t) * 4ul + ulong(s)) * ulong(D);
    const ulong kbase = ulong(t) * 5ul * ulong(D) + ulong(s) * ulong(D);
    const ulong vbase = ulong(t) * 5ul * ulong(D) + 4ul * ulong(D);
    const ulong wbase = ulong(s) * ulong(D);

    float sumsq_h = 0.0f;
    float sumsq_k = 0.0f;
    float dot = 0.0f;
    const bool vec = ((D & 7u) == 0u);
    const uint nvec = D >> 3;
    if (vec) {
        for (uint v = tid; v < nvec; v += 1024u) {
            const ulong off = ulong(v) * 8ul;
            float hv[8], kvv[8], qw[8], kw[8];
            mla_load_bf16x8(h + hbase + off, hv);
            mla_load_bf16x8(kv + kbase + off, kvv);
            mla_load_bf16x8(q_weight + wbase + off, qw);
            mla_load_bf16x8(k_weight + wbase + off, kw);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sumsq_h = fma(hv[j], hv[j], sumsq_h);
                sumsq_k = fma(kvv[j], kvv[j], sumsq_k);
                dot = fma(hv[j] * (qw[j] * kw[j]), kvv[j], dot);
            }
        }
    } else {
        for (uint d = tid; d < D; d += 1024u) {
            const float hv = float(h[hbase + ulong(d)]);
            const float kvv = float(kv[kbase + ulong(d)]);
            const float weight = float(q_weight[wbase + ulong(d)])
                * float(k_weight[wbase + ulong(d)]);
            sumsq_h = fma(hv, hv, sumsq_h);
            sumsq_k = fma(kvv, kvv, sumsq_k);
            dot = fma(hv * weight, kvv, dot);
        }
    }
    sumsq_h = simd_sum(sumsq_h);
    sumsq_k = simd_sum(sumsq_k);
    dot = simd_sum(dot);

    threadgroup float partials[3][32];
    threadgroup float gate_shared;
    if (lane == 0u) {
        partials[0][sg] = sumsq_h;
        partials[1][sg] = sumsq_k;
        partials[2][sg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tk = 0.0f, td = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            th += partials[0][i];
            tk += partials[1][i];
            td += partials[2][i];
        }
        const float inv = (1.0f / metal::precise::sqrt(th / float(D) + eps))
            * (1.0f / metal::precise::sqrt(tk / float(D) + eps));
        const float dot_val = td * inv * (1.0f / metal::precise::sqrt(float(D)));
        float gate;
        if (dot_val == 0.0f) {
            gate = mla_sigmoid(0.001f);
        } else {
            const float mag = metal::precise::sqrt(max(abs(dot_val), 1e-6f));
            const float signed_mag = dot_val < 0.0f ? -mag : mag;
            gate = mla_sigmoid(signed_mag);
        }
        gate_shared = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = gate_shared;

    if (vec) {
        for (uint v = tid; v < nvec; v += 1024u) {
            const ulong off = ulong(v) * 8ul;
            float hv[8], vv[8], out[8];
            mla_load_bf16x8(h + hbase + off, hv);
            mla_load_bf16x8(kv + vbase + off, vv);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = fma(gate, vv[j], hv[j]);
            }
            *reinterpret_cast<device uint4*>(h + hbase + off) =
                mla_pack_bf16x8(out);
        }
    } else {
        for (uint d = tid; d < D; d += 1024u) {
            const float hv = float(h[hbase + ulong(d)]);
            const float vv = float(kv[vbase + ulong(d)]);
            h[hbase + ulong(d)] = bfloat16_t(hv + gate * vv);
        }
    }
}

// Image-masked variant of `engram_gate_add_bf16`: when `image_mask[t] != 0`,
// the gate is forced to 0.0f so the residual stream `h` is left unchanged on
// image tokens (matching oMLX `engram.py:201-202`). Text tokens (`image_mask[t]
// == 0`) are bit-identical to `engram_gate_add_bf16`.
kernel void engram_gate_add_masked_bf16(
    device bfloat16_t* h [[buffer(0)]],
    const device bfloat16_t* kv [[buffer(1)]],
    const device bfloat16_t* q_weight [[buffer(2)]],
    const device bfloat16_t* k_weight [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    const device uchar* image_mask [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint t = gid.x;
    const uint s = gid.y;
    if (t >= T || s >= 4u) return;

    const ulong hbase = (ulong(t) * 4ul + ulong(s)) * ulong(D);
    const ulong kbase = ulong(t) * 5ul * ulong(D) + ulong(s) * ulong(D);
    const ulong vbase = ulong(t) * 5ul * ulong(D) + 4ul * ulong(D);
    const ulong wbase = ulong(s) * ulong(D);

    float sumsq_h = 0.0f;
    float sumsq_k = 0.0f;
    float dot = 0.0f;
    const bool vec = ((D & 7u) == 0u);
    const uint nvec = D >> 3;
    if (vec) {
        for (uint v = tid; v < nvec; v += 1024u) {
            const ulong off = ulong(v) * 8ul;
            float hv[8], kvv[8], qw[8], kw[8];
            mla_load_bf16x8(h + hbase + off, hv);
            mla_load_bf16x8(kv + kbase + off, kvv);
            mla_load_bf16x8(q_weight + wbase + off, qw);
            mla_load_bf16x8(k_weight + wbase + off, kw);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sumsq_h = fma(hv[j], hv[j], sumsq_h);
                sumsq_k = fma(kvv[j], kvv[j], sumsq_k);
                dot = fma(hv[j] * (qw[j] * kw[j]), kvv[j], dot);
            }
        }
    } else {
        for (uint d = tid; d < D; d += 1024u) {
            const float hv = float(h[hbase + ulong(d)]);
            const float kvv = float(kv[kbase + ulong(d)]);
            const float weight = float(q_weight[wbase + ulong(d)])
                * float(k_weight[wbase + ulong(d)]);
            sumsq_h = fma(hv, hv, sumsq_h);
            sumsq_k = fma(kvv, kvv, sumsq_k);
            dot = fma(hv * weight, kvv, dot);
        }
    }
    sumsq_h = simd_sum(sumsq_h);
    sumsq_k = simd_sum(sumsq_k);
    dot = simd_sum(dot);

    threadgroup float partials[3][32];
    threadgroup float gate_shared;
    if (lane == 0u) {
        partials[0][sg] = sumsq_h;
        partials[1][sg] = sumsq_k;
        partials[2][sg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tk = 0.0f, td = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            th += partials[0][i];
            tk += partials[1][i];
            td += partials[2][i];
        }
        const float inv = (1.0f / metal::precise::sqrt(th / float(D) + eps))
            * (1.0f / metal::precise::sqrt(tk / float(D) + eps));
        const float dot_val = td * inv * (1.0f / metal::precise::sqrt(float(D)));
        float gate;
        if (dot_val == 0.0f) {
            gate = mla_sigmoid(0.001f);
        } else {
            const float mag = metal::precise::sqrt(max(abs(dot_val), 1e-6f));
            const float signed_mag = dot_val < 0.0f ? -mag : mag;
            gate = mla_sigmoid(signed_mag);
        }
        gate_shared = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = (image_mask[t] != 0u) ? 0.0f : gate_shared;

    if (vec) {
        for (uint v = tid; v < nvec; v += 1024u) {
            const ulong off = ulong(v) * 8ul;
            float hv[8], vv[8], out[8];
            mla_load_bf16x8(h + hbase + off, hv);
            mla_load_bf16x8(kv + vbase + off, vv);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out[j] = fma(gate, vv[j], hv[j]);
            }
            *reinterpret_cast<device uint4*>(h + hbase + off) =
                mla_pack_bf16x8(out);
        }
    } else {
        for (uint d = tid; d < D; d += 1024u) {
            const float hv = float(h[hbase + ulong(d)]);
            const float vv = float(kv[vbase + ulong(d)]);
            h[hbase + ulong(d)] = bfloat16_t(hv + gate * vv);
        }
    }
}

// ---------------------------------------------------------------------------
// bf16_linear_bf16: Y[T, N] = X[T, K] @ W[N, K]^T
// ---------------------------------------------------------------------------
// Grid: (N, ceil(T/8), 1), threadgroup: (32, 1, 1).

kernel void bf16_linear_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = gid.x;
    const uint t0 = gid.y * 8u;
    if (n >= N) return;
    const device bfloat16_t* wr = w + ulong(n) * ulong(K);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = lane; k < K; k += 32u) {
        const float wv = float(wr[k]);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint t = t0 + uint(b);
            if (t < T) {
                acc[b] = fma(wv, float(x[ulong(t) * ulong(K) + ulong(k)]), acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float sum = simd_sum(acc[b]);
        const uint t = t0 + uint(b);
        if (lane == 0u && t < T) {
            y[ulong(t) * ulong(N) + ulong(n)] = bfloat16_t(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// bf16_linear_bf16_rows4: T == 1, 4 output rows per simdgroup, bf16x8 x-reuse
// ---------------------------------------------------------------------------
// Grid: (ceil(N/4), 1, 1), threadgroup: (32, 1, 1). Requires N % 4 == 0 and
// K % 16 == 0.

inline void mla_bf16_dot8(uint4 wv, thread const float* xv, thread float* acc) {
    const uint w[4] = {wv.x, wv.y, wv.z, wv.w};
    float d = *acc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        d = fma(as_type<float>((w[i] & 0xFFFFu) << 16), xv[2 * i], d);
        d = fma(as_type<float>(w[i] & 0xFFFF0000u), xv[2 * i + 1], d);
    }
    *acc = d;
}

kernel void bf16_linear_bf16_rows4(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)T;
    const uint row0 = gid.x * 4u;
    if (row0 >= N) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane * 16u; k < K; k += 512u) {
        float xv[16];
        mla_load_bf16x8(x + k, xv);
        mla_load_bf16x8(x + k + 8u, xv + 8);
        const device uint4* w0 =
            reinterpret_cast<const device uint4*>(w + ulong(row0) * ulong(K) + ulong(k));
        const device uint4* w1 =
            reinterpret_cast<const device uint4*>(w + ulong(row0 + 1u) * ulong(K) + ulong(k));
        const device uint4* w2 =
            reinterpret_cast<const device uint4*>(w + ulong(row0 + 2u) * ulong(K) + ulong(k));
        const device uint4* w3 =
            reinterpret_cast<const device uint4*>(w + ulong(row0 + 3u) * ulong(K) + ulong(k));
        const uint4 a0 = w0[0];
        const uint4 a1 = w0[1];
        const uint4 b0 = w1[0];
        const uint4 b1 = w1[1];
        const uint4 c0 = w2[0];
        const uint4 c1 = w2[1];
        const uint4 d0 = w3[0];
        const uint4 d1 = w3[1];
        float da = 0.0f;
        float db = 0.0f;
        float dc = 0.0f;
        float dd = 0.0f;
        mla_bf16_dot8(a0, xv, &da);
        mla_bf16_dot8(a1, xv + 8, &da);
        mla_bf16_dot8(b0, xv, &db);
        mla_bf16_dot8(b1, xv + 8, &db);
        mla_bf16_dot8(c0, xv, &dc);
        mla_bf16_dot8(c1, xv + 8, &dc);
        mla_bf16_dot8(d0, xv, &dd);
        mla_bf16_dot8(d1, xv + 8, &dd);
        acc[0] += da;
        acc[1] += db;
        acc[2] += dc;
        acc[3] += dd;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && row0 + uint(r) < N) {
            y[ulong(row0 + uint(r))] = bfloat16_t(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// bf16_linear_bf16_mma: T in 2..16 decode-once vectorized BF16 GEMV
// ---------------------------------------------------------------------------
// Grid: (N, 1, 1), threadgroup: (32, 1, 1). Each simdgroup computes one
// output row across all T tokens, loading its BF16 weight row once with
// coalesced bf16x8 (uint4) loads and reusing it across all T rows.
// Requires K % 16 == 0.

kernel void bf16_linear_bf16_mma(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = gid.x;
    if (n >= N) return;
    const device bfloat16_t* wr = w + ulong(n) * ulong(K);
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
    for (uint k = lane * 16u; k < K; k += 512u) {
        float wv[16];
        mla_load_bf16x8(wr + k, wv);
        mla_load_bf16x8(wr + k + 8u, wv + 8);
        for (uint t = 0u; t < T; ++t) {
            float xv[16];
            const device bfloat16_t* xr = x + ulong(t) * ulong(K);
            mla_load_bf16x8(xr + k, xv);
            mla_load_bf16x8(xr + k + 8u, xv + 8);
            float d = acc[t];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                d = fma(wv[j], xv[j], d);
            }
            acc[t] = d;
        }
    }
    for (uint t = 0u; t < T; ++t) {
        const float sum = simd_sum(acc[t]);
        if (lane == 0u) {
            y[ulong(t) * ulong(N) + ulong(n)] = bfloat16_t(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// embed_lookup_bf16: embed[token_ids] broadcast across S streams
// ---------------------------------------------------------------------------
// token_ids: uint32 [T]; embed: BF16 [V, D]; out: BF16 [T, S, D].
// Grid: (ceil(D/256), T, S), threadgroup: (256, 1, 1).

kernel void embed_lookup_bf16(
    const device uint* token_ids [[buffer(0)]],
    const device bfloat16_t* embed [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& S [[buffer(5)]],
    constant uint& V [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint d = gid.x * 256u + tid;
    const uint t = gid.y;
    const uint s = gid.z;
    if (d >= D || t >= T || s >= S) return;
    const uint tok = token_ids[t];
    const ulong obase = (ulong(t) * ulong(S) + ulong(s)) * ulong(D);
    if (tok >= V) {
        out[obase + ulong(d)] = bfloat16_t(0.0f);
        return;
    }
    out[obase + ulong(d)] = embed[ulong(tok) * ulong(D) + ulong(d)];
}

// ---------------------------------------------------------------------------
// embed_lookup_from_slot_bf16: GPU-side token-slot embedding lookup
// ---------------------------------------------------------------------------
// token_buf: uint32 [...]; reads token_buf[token_slot] on the GPU so a
// multi-step Markov loop never has to round-trip through the CPU.
// embed: BF16 [V, D]; out: BF16 [S, D]. Grid: (ceil(D/256), 1, S),
// threadgroup: (256, 1, 1).

kernel void embed_lookup_from_slot_bf16(
    const device uint* token_buf [[buffer(0)]],
    const device bfloat16_t* embed [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& token_slot [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& S [[buffer(5)]],
    constant uint& V [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint d = gid.x * 256u + tid;
    const uint s = gid.z;
    if (d >= D || s >= S) return;
    const uint tok = token_buf[token_slot];
    const ulong obase = ulong(s) * ulong(D);
    if (tok >= V) {
        out[obase + ulong(d)] = bfloat16_t(0.0f);
        return;
    }
    out[obase + ulong(d)] = embed[ulong(tok) * ulong(D) + ulong(d)];
}

// ---------------------------------------------------------------------------
// Small helper kernels (copy / HC mean / HC pre mix / confidence / scale)
// ---------------------------------------------------------------------------

kernel void copy_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(count)) return;
    dst[idx] = src[idx];
}

// out[t, out_col_offset + d] = BF16(mean over 4 streams of h[t, i, d]).
kernel void mean_hc_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    device bfloat16_t* out [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant uint& out_cols [[buffer(4)]],
    constant uint& out_col_offset [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    const ulong total = ulong(T) * ulong(D);
    if (idx >= total) return;
    const uint t = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(t) * ulong(D));
    const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
    float sum = float(h[hbase])
        + float(h[hbase + ulong(D)])
        + float(h[hbase + 2ul * ulong(D)])
        + float(h[hbase + 3ul * ulong(D)]);
    out[ulong(t) * ulong(out_cols) + ulong(out_col_offset) + ulong(d)] =
        bfloat16_t(sum * 0.25f);
}

// out[t, d] = BF16(sum_i pre[t,i] * f32(h[t,i,d])).
kernel void hc_pre_mix_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* pre [[buffer(1)]],
    device bfloat16_t* out [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    const ulong total = ulong(T) * ulong(D);
    if (idx >= total) return;
    const uint t = uint(idx / ulong(D));
    const uint d = uint(idx - ulong(t) * ulong(D));
    const ulong hbase = ulong(t) * 4ul * ulong(D) + ulong(d);
    const float sum = pre[ulong(t) * 4ul + 0ul] * float(h[hbase])
        + pre[ulong(t) * 4ul + 1ul] * float(h[hbase + ulong(D)])
        + pre[ulong(t) * 4ul + 2ul] * float(h[hbase + 2ul * ulong(D)])
        + pre[ulong(t) * 4ul + 3ul] * float(h[hbase + 3ul * ulong(D)]);
    out[idx] = bfloat16_t(sum);
}

// confidence_head: out[t] = sigmoid(dot([hidden[t], markov[t]], weight)).
// hidden: BF16 [T, D]; markov: BF16 [T, R]; weight: BF16 [1, D+R]; out: F32 [T].
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1).

kernel void confidence_head_sigmoid_bf16(
    const device bfloat16_t* hidden [[buffer(0)]],
    const device bfloat16_t* markov [[buffer(1)]],
    const device bfloat16_t* weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& R [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint t = gid.x;
    if (t >= T) return;
    const uint K = D + R;
    float dot = 0.0f;
    for (uint k = tid; k < K; k += 1024u) {
        float v;
        if (k < D) {
            v = float(hidden[ulong(t) * ulong(D) + ulong(k)]);
        } else {
            v = float(markov[ulong(t) * ulong(R) + ulong(k - D)]);
        }
        dot = fma(v, float(weight[k]), dot);
    }
    dot = simd_sum(dot);
    threadgroup float partials[32];
    if (lane == 0u) partials[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 32u; ++i) total += partials[i];
        out[t] = mla_sigmoid(total);
    }
}

// ---------------------------------------------------------------------------
// dspark_add_argmax_f32: fused base_logits + Markov bias greedy argmax
// ---------------------------------------------------------------------------
// base_logits: F32 [V] (at buffer byte offset); markov_bias: F32 [V].
// Writes out_tokens[out_slot] = argmax_i(base_logits[i] + markov_bias[i]).
// NaNs map to -INFINITY and ties resolve to the lowest token index.
// Grid: (1, 1, 1), threadgroup: (1024, 1, 1) (32 simdgroups).

kernel void dspark_add_argmax_f32(
    const device float* base_logits [[buffer(0)]],
    const device float* markov_bias [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    constant uint& out_slot [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_val[32];
    threadgroup uint tg_idx[32];

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    for (uint i = tid; i < vocab_size; i += 1024u) {
        const float raw = base_logits[i] + markov_bias[i];
        const bool is_nan = (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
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
        out_tokens[out_slot] = gi;
    }
}

// y[i] = F32(BF16(f32(x[i]) * scale)) (weights_proj scaling rounding).
kernel void scale_bf16_to_f32(
    const device bfloat16_t* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const ulong idx = ulong(gid.x) * 256ul + ulong(tid);
    if (idx >= ulong(n)) return;
    y[idx] = float(bfloat16_t(float(x[idx]) * scale));
}

// ---------------------------------------------------------------------------
// act_quant_fp4_gs16_e4m3: DeepSeek V4.1 FP4 compressed-KV quantizer
// ---------------------------------------------------------------------------
// Input/output: BF16 [rows, K] (in-place allowed, K % 16 == 0).
// Grid: (ceil(rows * (K / 16) / 2), 1, 1), threadgroup: (32, 1, 1).
// One 32-lane simdgroup processes 2 isolated groups of 16 elements using
// simd_shuffle_xor(8, 4, 2, 1) so lanes 0..15 and 16..31 never mix.

kernel void act_quant_fp4_gs16_e4m3(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const ulong groups_per_row = ulong(K >> 4);
    const ulong total_groups = ulong(rows) * groups_per_row;
    const ulong g = ulong(gid.x) * 2ul + ulong(lane >> 4);
    const bool valid = g < total_groups;

    ulong idx = 0ul;
    float v = 0.0f;
    if (valid) {
        idx = g * 16ul + ulong(lane & 15u);
        v = float(x[idx]);
    }

    float amax = abs(v);
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));

    if (!valid) return;

    constexpr float limit = 6.0f;
    constexpr float minimum = 6.0f / 512.0f;
    amax = max(amax, minimum);
    const float scale = mla_round_e4m3(amax / limit);
    const float scaled = clamp(v / scale, -limit, limit);
    const float q = mla_round_fp4_e2m1(scaled);
    y[idx] = bfloat16_t(q * scale);
}

// ---------------------------------------------------------------------------
// act_quant_fp4_gs32_e8m0: DeepSeek V4.1 sparse-indexer Q/K FP4 quantizer
// ---------------------------------------------------------------------------
// Input/output: BF16 [rows, K] (in-place allowed, K % 32 == 0).
// Grid: (rows * (K / 32), 1, 1), threadgroup: (32, 1, 1).
// One 32-lane simdgroup is exactly one 32-element group. Matches the trained
// reference `_fake_quant_fp4(x, block_size=32, e4m3_scale=False)`:
//   amax = max(max(|x|), 6 * FLT_MIN)
//   scale = 2 ** ceil(log2(amax / 6))
//   y = round_fp4_e2m1(clip(x / scale, -6, 6)) * scale   (BF16)

kernel void act_quant_fp4_gs32_e8m0(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const ulong groups_per_row = ulong(K >> 5);
    const ulong total_groups = ulong(rows) * groups_per_row;
    const ulong g = ulong(gid.x);
    if (g >= total_groups) return;

    const ulong idx = g * 32ul + ulong(lane);
    const float v = float(x[idx]);
    float amax = simd_max(abs(v));
    constexpr float limit = 6.0f;
    const float floor_amax = 6.0f * as_type<float>(0x00800000u);
    amax = max(amax, floor_amax);

    // Exact power-of-two E8M0 scale: 2 ** ceil(log2(amax / 6)).
    const float ratio = amax / limit;
    const uint rb = as_type<uint>(ratio);
    const int scale_exp = int((rb >> 23) & 0xFFu) - 127
        + int((rb & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exp + 127) << 23);

    const float scaled = clamp(v / scale, -limit, limit);
    const float q = mla_round_fp4_e2m1(scaled);
    y[idx] = bfloat16_t(q * scale);
}

// ---------------------------------------------------------------------------
// pack_fp4_gs32_e8m0: packed DeepSeek V4.1 sparse-indexer FP4 quantizer
// ---------------------------------------------------------------------------
// Input: BF16 [rows, K] (K % 32 == 0).
// Output: packed u8 [rows, packed_index_k_row_bytes(K)] where
//   packed_index_k_row_bytes(K) = K / 2 + K / 32.
// Bytes 0..K/2 hold little-endian FP4 E2M1 nibbles (2 per byte, low nibble =
// even column, high nibble = odd column); bytes K/2..K/2+K/32 hold one E8M0
// biased exponent per 32-element group. Quantization and E8M0 scale rounding
// are bit-identical to `act_quant_fp4_gs32_e8m0`.
// Grid: (rows * (K / 32), 1, 1), threadgroup: (32, 1, 1).

kernel void pack_fp4_gs32_e8m0(
    const device bfloat16_t* x [[buffer(0)]],
    device uchar* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const ulong groups_per_row = ulong(K >> 5);
    const ulong total_groups = ulong(rows) * groups_per_row;
    const ulong g = ulong(gid.x);
    if (g >= total_groups) return;

    const ulong idx = g * 32ul + ulong(lane);
    const float v = float(x[idx]);
    float amax = simd_max(abs(v));
    constexpr float limit = 6.0f;
    const float floor_amax = 6.0f * as_type<float>(0x00800000u);
    amax = max(amax, floor_amax);

    const float ratio = amax / limit;
    const uint rb = as_type<uint>(ratio);
    const int scale_exp = int((rb >> 23) & 0xFFu) - 127
        + int((rb & 0x7FFFFFu) != 0u);
    const uint e_bits = uint(scale_exp + 127);
    const float scale = as_type<float>(e_bits << 23);

    const float scaled = clamp(v / scale, -limit, limit);
    const float q = mla_round_fp4_e2m1(scaled);
    const float aq = abs(q);
    uint mag = 0u;
    if (aq > 0.25f) mag = 1u;
    if (aq >= 0.75f) mag = 2u;
    if (aq > 1.25f) mag = 3u;
    if (aq >= 1.75f) mag = 4u;
    if (aq > 2.5f) mag = 5u;
    if (aq >= 3.5f) mag = 6u;
    if (aq > 5.0f) mag = 7u;
    const uint code =
        mag | ((as_type<uint>(q) & 0x80000000u) ? 8u : 0u);
    const uint other = simd_shuffle_xor(code, 1u);

    if ((lane & 1u) != 0u) return;
    const ulong row = g / groups_per_row;
    const ulong col_group = g - row * groups_per_row;
    const ulong row_bytes = ulong(K >> 1) + ulong(K >> 5);
    const ulong base = row * row_bytes;
    const ulong byte_in_group = ulong(lane >> 1);
    y[base + col_group * 16ul + byte_in_group] = uchar(code | (other << 4));
    if (lane == 0u) {
        y[base + ulong(K >> 1) + col_group] = uchar(e_bits);
    }
}

// ---------------------------------------------------------------------------
// pack_fp4_gs16_e4m3: packed DeepSeek V4.1 FP4 compressed-KV quantizer
// ---------------------------------------------------------------------------
// Input: BF16 [rows, K] (K % 16 == 0).
// Output: packed u8 [rows, packed_row_bytes(K)] where
//   packed_row_bytes(K) = K / 2 + K / 16.
// Bytes 0..K/2 hold little-endian FP4 E2M1 nibbles (2 per byte, low nibble =
// even column, high nibble = odd column); bytes K/2..K/2+K/16 hold FP8 E4M3FN
// group scales. Quantization and scale rounding are bit-identical to
// act_quant_fp4_gs16_e4m3.
// Grid: (ceil(rows * (K / 16) / 2), 1, 1), threadgroup: (32, 1, 1).

kernel void pack_fp4_gs16_e4m3(
    const device bfloat16_t* x [[buffer(0)]],
    device uchar* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const ulong groups_per_row = ulong(K >> 4);
    const ulong total_groups = ulong(rows) * groups_per_row;
    const ulong g = ulong(gid.x) * 2ul + ulong(lane >> 4);
    const bool valid = g < total_groups;

    ulong idx = 0ul;
    float v = 0.0f;
    if (valid) {
        idx = g * 16ul + ulong(lane & 15u);
        v = float(x[idx]);
    }

    float amax = abs(v);
    amax = max(amax, simd_shuffle_xor(amax, 8u));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));

    constexpr float limit = 6.0f;
    constexpr float minimum = 6.0f / 512.0f;
    amax = max(amax, minimum);
    const float scale = mla_round_e4m3(amax / limit);
    const float scaled = clamp(v / scale, -limit, limit);
    const float q = mla_round_fp4_e2m1(scaled);
    const float aq = abs(q);
    uint mag = 0u;
    if (aq > 0.25f) mag = 1u;
    if (aq >= 0.75f) mag = 2u;
    if (aq > 1.25f) mag = 3u;
    if (aq >= 1.75f) mag = 4u;
    if (aq > 2.5f) mag = 5u;
    if (aq >= 3.5f) mag = 6u;
    if (aq > 5.0f) mag = 7u;
    const uint code =
        mag | ((as_type<uint>(q) & 0x80000000u) ? 8u : 0u);
    const uint other = simd_shuffle_xor(code, 1u);
    const uchar scale_byte = mla_round_e4m3_byte(amax / limit);

    if (!valid) return;
    if ((lane & 1u) == 0u) {
        const ulong row = g / groups_per_row;
        const ulong col_group = g - row * groups_per_row;
        const ulong row_bytes = ulong(K >> 1) + ulong(K >> 4);
        const ulong base = row * row_bytes;
        const ulong byte_in_group = ulong((lane & 15u) >> 1);
        y[base + col_group * 8ul + byte_in_group] =
            uchar(code | (other << 4));
        if ((lane & 15u) == 0u) {
            y[base + ulong(K >> 1) + col_group] = scale_byte;
        }
    }
}
