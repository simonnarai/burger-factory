// DeepSeek-V4.1-Flash M5 NAX (MetalPerformancePrimitives matmul2d 16x32x16)
// kernels for T = 2..16 small-batch decode / spec-verify / DSpark proposals
// and T > 16 prefill kernels (64x32 / 64x64 4-simdgroup tiles plus 32-route
// grouped MXFP4 MoE).
//
// Standalone Metal 4 shader: compiled with `device.compile_library_metal4`
// (MTLLanguageVersion4_0) so it can include MetalPerformancePrimitives.
//
// All kernels tile the output as 32 rows x up to 16 input rows per threadgroup
// (one 16x32x16 tensor op per 16 k elements), with S simdgroups splitting the
// K dimension by 32-element scale groups and reducing in threadgroup memory.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using bfloat16_t = bfloat;

#if __METAL_VERSION__ >= 320
#define BF_COHERENT_DEV coherent(device)
#else
#define BF_COHERENT_DEV
#endif

namespace bf_nax {

using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bfloat16_t, 8>;

// Fragment coordinate for the 16x32x16 matmul2d cooperative tensor layout:
// each lane owns rows (fm, fm+8) and columns (fn..fn+3) of a 16x16 fragment.
inline short2 get_coord(uint lane) {
    const short simd_lane_id = short(lane);
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
}

// C[0..1] += A * B^T for a 16x16 * (32x16)^T -> 16x32 tile (transpose_a=false,
// transpose_b=true). B0/B1 are the two 16-column fragments of the 32-row
// weight tile.
inline void mma(thread frag_f32& cn0, thread frag_f32& cn1,
                const thread frag_bf16& a,
                const thread frag_bf16& b0,
                const thread frag_bf16& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<
        bfloat16_t, bfloat16_t, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<
        bfloat16_t, bfloat16_t, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = a[i];
    }
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        ct_b[i] = b0[i];
        ct_b[8 + i] = b1[i];
    }
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        ct_c[i] = cn0[i];
        ct_c[8 + i] = cn1[i];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        cn0[i] = ct_c[i];
        cn1[i] = ct_c[8 + i];
    }
}

// Exact FP8 E4M3FN decode (4 codes) into bfloat16_t * 2^-8.
// Caller folds the 2^8 factor into the E8M0 group scale.
inline void nax_fp8_decode4(uint p, thread bfloat16_t* out) {
    const float2 f02 = float2(as_type<half2>(
        ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(
        ((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    out[0] = bfloat16_t(f02.x);
    out[1] = bfloat16_t(f13.x);
    out[2] = bfloat16_t(f02.y);
    out[3] = bfloat16_t(f13.y);
}

// Exact FP8 E4M3FN decode (4 codes) with the group scale folded in (sc already
// includes the 2^-8 factor, i.e. sc = e8m0 * 256.0f). The product is a
// power-of-two multiple of the exact E4M3 value, so it is exact in bfloat16_t
// for every normal FP8 x E8M0.
inline void nax_fp8_decode4_scaled(uint p, float sc,
                                   thread bfloat16_t* out) {
    const float2 f02 = float2(as_type<half2>(
        ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(
        ((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    out[0] = bfloat16_t(f02.x * sc);
    out[1] = bfloat16_t(f13.x * sc);
    out[2] = bfloat16_t(f02.y * sc);
    out[3] = bfloat16_t(f13.y * sc);
}

// Exact FP4 E2M1 decode (8 nibbles) into bfloat16_t * 2^-14.
// out[0..3] are nibbles 0..3, out[4..7] are nibbles 4..7.
// Caller folds the 2^14 factor into the E8M0 group scale.
inline void nax_fp4_decode8(uint p, thread bfloat16_t* out) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(
            ((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        out[j] = bfloat16_t(f.x);
        out[j + 4] = bfloat16_t(f.y);
    }
}

// Exact FP4 E2M1 decode with the group scale folded in (sc already includes
// the 2^14 factor, i.e. sc = e8m0 * 16384.0f). The product is a power-of-two
// multiple of the exact E2M1 value, so it is exact in bfloat16_t.
inline void nax_fp4_decode8_scaled(uint p, float sc,
                                   thread bfloat16_t* out) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(
            ((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        out[j] = bfloat16_t(f.x * sc);
        out[j + 4] = bfloat16_t(f.y * sc);
    }
}

inline float e8m0_to_f32(uchar s) {
    return as_type<float>(uint(s) << 23);
}

// Exact FP8 E4M3FN decode (matches mla_dsa.metal's mla_fp8_to_f32).
inline float nax_e4m3_to_f32(uchar b) {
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

// Lossless 3-bit packed E8M0 scales: row[0] is the row base, then each block
// of 8 scale columns is packed little-endian into 3 bytes as 8 x 3-bit offsets.
inline uchar unpack_ps3_scale(const device uchar* row, uint g) {
    const uint blk = g >> 3;
    const uint off = (g & 7u) * 3u;
    const device uchar* p = row + 1u + blk * 3u;
    const uint bits = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    return uchar(uint(row[0]) + ((bits >> off) & 7u));
}

// Cached PS3 scale unpack: holds the row base byte and the packed 24-bit
// block for the current 8-scale group in registers so consecutive K groups in
// the same block only decode the 3-bit offset (no repeated 4-byte loads).
inline uchar load_ps3_scale_cached(
    const device uchar* row,
    uint g,
    thread uint& cache_blk,
    thread uint& cache_base,
    thread uint& cache_bits)
{
    const uint blk = g >> 3;
    if (blk != cache_blk) {
        cache_blk = blk;
        const device uchar* p = row + 1u + blk * 3u;
        cache_base = uint(row[0]);
        cache_bits = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    }
    return uchar((cache_base + ((cache_bits >> ((g & 7u) * 3u)) & 7u))
        & 0xFFu);
}

// Exact hc_post arithmetic with contraction disabled so the product is rounded
// to FP32 before the add, matching oMLX's reference BF16 rounding.
inline bfloat16_t hc_post_value_nax(
    float post, float c0, float c1, float c2, float c3,
    float sub, float h0, float h1, float h2, float h3)
{
    #pragma clang fp contract(off)
    float s = 0.0f;
    s += c0 * h0;
    s += c1 * h1;
    s += c2 * h2;
    s += c3 * h3;
    const float px = post * sub;
    return bfloat16_t(px + s);
}

inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_exp =
        max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}

// Exact DeepSeek act_quant over one 32-lane simdgroup = one 32-element group.
inline float act_quant_group32(float v) {
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exp = int((scale_bits >> 23) & 0xFFu) - 127
        + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exp + 127) << 23);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    const int step_exp =
        max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exp + 127) << 23);
    const float qa = min(rint(a / step) * step, 448.0f);
    const float q = scaled < 0.0f ? -qa : qa;
    return float(bfloat16_t(q * scale));
}

inline float swiglu_bf16(float gate_raw, float up_raw, float limit) {
    float gate = float(bfloat16_t(gate_raw));
    float up = float(bfloat16_t(up_raw));
    if (limit > 0.0f) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    const float neg_sig = 1.0f / (1.0f + metal::precise::exp(abs(gate)));
    const float sig = gate < 0.0f ? neg_sig : 1.0f - neg_sig;
    return float(bfloat16_t((gate * sig) * up));
}

// Exact copy of ops.metal's v41_sqrtsoftplus: sqrt(logaddexp(raw, 0)).
inline float nax_sqrtsoftplus(float raw) {
    const float y = metal::fast::exp(-abs(raw));
    const float l = y < 1e-4f
        ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f)))
        : metal::fast::log(1.0f + y);
    return metal::fast::sqrt(max(raw, 0.0f) + l);
}

// Tree-reduce S (power-of-two) K-split accumulators into simdgroup 0 using a
// dynamic threadgroup buffer of at least (S / 2) * 512 floats.
inline void reduce_single(uint sg, uint S, uint lane,
                          thread frag_f32 (&acc)[2],
                          threadgroup float* red) {
    if (S > 1u) {
        uint active = S;
        while (active > 1u) {
            const uint half_active = active >> 1;
            if (sg >= half_active && sg < active) {
                const uint slot = sg - half_active;
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        red[((slot * 2u + uint(f)) * 8u + uint(e)) * 32u
                            + lane] = acc[f][e];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < half_active) {
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[f][e] +=
                            red[((sg * 2u + uint(f)) * 8u + uint(e)) * 32u
                                + lane];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            active = half_active;
        }
    }
}

} // namespace bf_nax

// ---------------------------------------------------------------------------
// mxfp8_linear_nax_bf16: Y[T, N] = X[T, K] @ dequant(W[N, K/4], S[N, K/32])^T
// ---------------------------------------------------------------------------
// Grid: (N/32, 1, 1), threadgroup: (S*32, 1, 1). Requires T <= 16, N % 32 == 0,
// K % 32 == 0.

template <typename OutT, typename OutPtr>
inline void mxfp8_linear_nax_impl(
    const device bfloat16_t* x,
    const device uint* w,
    const device uchar* s,
    OutPtr y,
    uint T,
    uint N,
    uint K,
    uint S,
    threadgroup float* tg,
    uint3 gid,
    uint lane,
    uint sg)
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);

    for (uint g = sg; g < G; g += S) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) b[f][4 * i + c] = tmp[c];
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const ulong row = ulong(n0 + 16u * uint(f) + fn + uint(c));
                sc4[c] = e8m0_to_f32(s[row * ulong(G) + g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong base =
                    ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        y[base + 16u * uint(f) + uint(c)] =
                            OutT(acc[f][4 * i + c]);
                    }
                }
            }
        }
    }
}

kernel void mxfp8_linear_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    mxfp8_linear_nax_impl<bfloat16_t>(x, w, s, y, T, N, K, S, tg, gid, lane, sg);
}

kernel void mxfp8_linear_nax_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    BF_COHERENT_DEV device float* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    mxfp8_linear_nax_impl<float>(x, w, s, y, T, N, K, S, tg, gid, lane, sg);
}

// ---------------------------------------------------------------------------
// mxfp8_linear_nax_splitk_partial_f32: Split-K NAX 16x32x16 MXFP8 linear
// ---------------------------------------------------------------------------
// Grid: (N / 32, 1, split_k), threadgroup: (S * 32, 1, 1).
// Requires 1 <= T <= 16, N % 32 == 0, K % 32 == 0, split_k >= 1, S power of 2.
// Multiplies threadgroups by `split_k` across K groups so moderate-N verify
// GEMMs (e.g. wq_a N=1024, wkv N=576 at T=6) saturate all 80 M5 Ultra cores.
// Writes deterministic FP32 partials[sk, t, n] in [split_k, T, N] layout.

kernel void mxfp8_linear_nax_splitk_partial_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device float* partials [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    constant uint& split_k [[buffer(8)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    const uint sk = gid.z;
    if (n0 >= N || sk >= split_k || T == 0u || K == 0u) return;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;
    const uint g_per_split = (G + split_k - 1u) / split_k;
    const uint g_start = min(sk * g_per_split, G);
    const uint g_end = min(g_start + g_per_split, G);

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);

    for (uint g = g_start + sg; g < g_end; g += S) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) b[f][4 * i + c] = tmp[c];
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const ulong row = ulong(n0 + 16u * uint(f) + fn + uint(c));
                sc4[c] = e8m0_to_f32(s[row * ulong(G) + g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        const ulong split_base = ulong(sk) * ulong(T) * ulong(N);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong base =
                    split_base + ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        partials[base + 16u * uint(f) + uint(c)] =
                            acc[f][4 * i + c];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_linear_nax_prefill_bf16: arbitrary T > 16 prefill MXFP8 linear
// ---------------------------------------------------------------------------
// Grid: (N/32, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 16x32 output sub-tile; the 4 simdgroups cooperate to
// dequantize the shared 32x32 weight tile into double-buffered threadgroup
// memory (one barrier per 32-K group), then each runs two 16x32x16 NAX MMAs
// against its own 16 rows of X.

template <typename OutT, typename OutPtr>
inline void mxfp8_linear_nax_prefill_impl(
    const device bfloat16_t* x,
    const device uint* w,
    const device uchar* s,
    OutPtr y,
    uint T,
    uint N,
    uint K,
    threadgroup uint4* sh_w_raw,
    uint3 gid,
    uint lane,
    uint sg)
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    // 32 weight rows x 32 K columns per buffer (row stride 48 bf16 = 96 B for
    // conflict-free 8-byte fragment loads), double-buffered for 1 barrier/step.
    // uint4-backed storage guarantees 16-byte alignment for vector loads.
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row = sg * 8u + (lane >> 2);
    const uint dec_pair = lane & 3u;
    const ulong w_row = ulong(n0 + dec_row);
    const device uint* w_base = w + w_row * ulong(wpr) + 2u * dec_pair;
    const device uchar* s_row = s + w_row * ulong(G);

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(K) + 8u * q4;
    }

    frag_f32 cn[2];
    cn[0] = frag_f32(0.0f);
    cn[1] = frag_f32(0.0f);

    uint buf = 0u;
    for (uint g = 0u; g < G; ++g) {
        const float sc = e8m0_to_f32(s_row[g]) * 256.0f;
        const uint2 wv = *reinterpret_cast<const device uint2*>(
            w_base + ulong(g) * 8ul);
        bfloat16_t tmp[8];
        nax_fp8_decode4_scaled(wv.x, sc, tmp);
        nax_fp8_decode4_scaled(wv.y, sc, tmp + 4);
        threadgroup bfloat16_t* dst =
            &sh_w[buf * 1536u + dec_row * 48u + 8u * dec_pair];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[c] = tmp[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 1536u + row * 48u + 8u * q4
                                + 4u * uint(j)]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[0], cn[1], a, b[0], b[1]);
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = m_base + fm + 8u * uint(i);
        if (r < T) {
            const ulong base =
                ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                y[base + uint(c)] = OutT(cn[0][4 * i + c]);
                y[base + 16u + uint(c)] = OutT(cn[1][4 * i + c]);
            }
        }
    }
}

kernel void mxfp8_linear_nax_prefill_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sh_w_raw[2 * 192];
    mxfp8_linear_nax_prefill_impl<bfloat16_t>(x, w, s, y, T, N, K, sh_w_raw, gid, lane, sg);
}

kernel void mxfp8_linear_nax_prefill_f32(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    BF_COHERENT_DEV device float* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sh_w_raw[2 * 192];
    mxfp8_linear_nax_prefill_impl<float>(x, w, s, y, T, N, K, sh_w_raw, gid, lane, sg);
}

// ---------------------------------------------------------------------------
// mxfp8_linear_nax_prefill_64x64_bf16: 64x64 prefill MXFP8 linear tile
// ---------------------------------------------------------------------------
// Grid: (N/64, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 16x64 output sub-tile (four 16x16 accumulators). All
// four simdgroups cooperate to dequantize the shared 64x32 weight tile into
// double-buffered threadgroup memory (one barrier per 32-K group), and each
// 16-K MMA reuses its X fragment across both 32-column weight halves.
// Requires N % 64 == 0, K % 32 == 0.

kernel void mxfp8_linear_nax_prefill_64x64_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* y [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 64u;
    if (n0 + 64u > N) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    // 64 weight rows x 32 K columns per buffer (row stride 48 bf16 = 96 B),
    // double-buffered for 1 barrier/step (12 KiB total). uint4-backed storage
    // guarantees 16-byte alignment for vector loads.
    threadgroup uint4 sh_w_raw[2 * 384];
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row0 = sg * 8u + (lane >> 2);
    const uint dec_row1 = dec_row0 + 32u;
    const uint dec_pair = lane & 3u;
    const ulong w_row0 = ulong(n0 + dec_row0);
    const ulong w_row1 = ulong(n0 + dec_row1);
    const device uint* w_base0 = w + w_row0 * ulong(wpr) + 2u * dec_pair;
    const device uint* w_base1 = w + w_row1 * ulong(wpr) + 2u * dec_pair;
    const device uchar* s_row0 = s + w_row0 * ulong(G);
    const device uchar* s_row1 = s + w_row1 * ulong(G);

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(K) + 8u * q4;
    }

    frag_f32 cn[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        cn[f] = frag_f32(0.0f);
    }

    uint buf = 0u;
    for (uint g = 0u; g < G; ++g) {
        const float sc0 = e8m0_to_f32(s_row0[g]) * 256.0f;
        const float sc1 = e8m0_to_f32(s_row1[g]) * 256.0f;
        const uint2 wv0 = *reinterpret_cast<const device uint2*>(
            w_base0 + ulong(g) * 8ul);
        const uint2 wv1 = *reinterpret_cast<const device uint2*>(
            w_base1 + ulong(g) * 8ul);
        bfloat16_t tmp0[8];
        bfloat16_t tmp1[8];
        nax_fp8_decode4_scaled(wv0.x, sc0, tmp0);
        nax_fp8_decode4_scaled(wv0.y, sc0, tmp0 + 4);
        nax_fp8_decode4_scaled(wv1.x, sc1, tmp1);
        nax_fp8_decode4_scaled(wv1.y, sc1, tmp1 + 4);
        threadgroup bfloat16_t* dst0 =
            &sh_w[buf * 3072u + dec_row0 * 48u + 8u * dec_pair];
        threadgroup bfloat16_t* dst1 =
            &sh_w[buf * 3072u + dec_row1 * 48u + 8u * dec_pair];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst0[c] = tmp0[c];
            dst1[c] = tmp1[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }

            frag_bf16 b_lo[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + 8u * q4
                                + 4u * uint(j)]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_lo[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[0], cn[1], a, b_lo[0], b_lo[1]);

            frag_bf16 b_hi[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 32u + 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + 8u * q4
                                + 4u * uint(j)]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_hi[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[2], cn[3], a, b_hi[0], b_hi[1]);
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = m_base + fm + 8u * uint(i);
        if (r < T) {
            const ulong base =
                ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                vec<bfloat16_t, 4> yv;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    yv[c] = bfloat16_t(cn[f][4 * i + c]);
                }
                *reinterpret_cast<device vec<bfloat16_t, 4>*>(
                    y + base + ulong(16u * uint(f))) = yv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_shared_gate_up_swiglu_nax
// ---------------------------------------------------------------------------
// Grid: (N/32, 1, 1), threadgroup: (S*32, 1, 1). Owns 32 output rows (one
// act_quant group of 32) and all T <= 16 tokens.

__attribute__((always_inline)) inline void mxfp8_gate_up_pass(
    const device bfloat16_t* xrow[2],
    const device uint* wrow[2][2],
    const device uchar* scol[2],
    uint G,
    uint S,
    uint lane,
    uint sg,
    uint fm,
    uint fn,
    uint T,
    threadgroup float* red,
    threadgroup float* out_tg)
{
    using namespace bf_nax;
    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    for (uint g = sg; g < G; g += S) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = tmp[c];
                    }
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const device uchar* sp = scol[f] + ulong(c) * ulong(G);
                sc4[c] = e8m0_to_f32(sp[g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }
    reduce_single(sg, S, lane, acc, red);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint q = fm + 8u * uint(i);
            if (q < T) {
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        out_tg[q * 32u + 16u * uint(f) + fn + uint(c)] =
                            acc[f][4 * i + c];
                    }
                }
            }
        }
    }
}

kernel void mxfp8_shared_gate_up_swiglu_nax(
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
    constant uint& S [[buffer(10)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    const device uint* w1row[2][2];
    const device uint* w3row[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            w1row[f][i] = w1 + row * ulong(wpr) + 2u * q4;
            w3row[f][i] = w3 + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }
    const device uchar* s1col[2];
    const device uchar* s3col[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const ulong row = ulong(n0 + 16u * uint(f) + fn);
        s1col[f] = s1 + row * ulong(G);
        s3col[f] = s3 + row * ulong(G);
    }
    const uint half_s = S >> 1;
    const uint red_half = (half_s > 1u) ? ((half_s / 2u) * 512u) : 0u;
    const uint up_offset = max(red_half, 512u);
    threadgroup float* tg_gate = tg;
    threadgroup float* tg_up = tg + up_offset;

    const bool is_up = sg >= half_s;
    const uint lsg = is_up ? (sg - half_s) : sg;
    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            wrow[f][i] = is_up ? w3row[f][i] : w1row[f][i];
        }
    }
    const device uchar* scol[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        scol[f] = is_up ? s3col[f] : s1col[f];
    }
    threadgroup float* red = tg + (is_up ? up_offset : 0u);
    threadgroup float* out_tg = is_up ? tg_up : tg_gate;
    mxfp8_gate_up_pass(
        xrow, wrow, scol, G, half_s, lane, lsg, fm, fn, T,
        red, out_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = sg; q < T; q += S) {
        const float gate = tg_gate[q * 32u + lane];
        const float up = tg_up[q * 32u + lane];
        const float hval = swiglu_bf16(gate, up, swiglu_limit);
        const float qv = act_quant_group32(hval);
        y[ulong(q) * ulong(N) + ulong(n0) + ulong(lane)] = bfloat16_t(qv);
    }
}

// ---------------------------------------------------------------------------
// mxfp8_shared_gate_up_swiglu_nax_prefill: arbitrary T > 16 prefill shared
// expert w1/w3 + SwiGLU + act_quant_fp8_gs32
// ---------------------------------------------------------------------------
// Grid: (N/32, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns 16 tokens x 32 output channels and accumulates both gate
// and up over the full K loop, sharing X loads and the staged weight tiles.

kernel void mxfp8_shared_gate_up_swiglu_nax_prefill(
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
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    threadgroup uint4 sh_w1_raw[2 * 192];
    threadgroup uint4 sh_w3_raw[2 * 192];
    threadgroup bfloat16_t* sh_w1 =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w1_raw);
    threadgroup bfloat16_t* sh_w3 =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w3_raw);
    threadgroup bfloat16_t sh_g[4 * 16 * 32];
    threadgroup bfloat16_t sh_u[4 * 16 * 32];

    const uint dec_row = sg * 8u + (lane >> 2);
    const uint dec_pair = lane & 3u;
    const ulong w_row = ulong(n0 + dec_row);
    const device uint* w1_base = w1 + w_row * ulong(wpr) + 2u * dec_pair;
    const device uint* w3_base = w3 + w_row * ulong(wpr) + 2u * dec_pair;
    const device uchar* s1_row = s1 + w_row * ulong(G);
    const device uchar* s3_row = s3 + w_row * ulong(G);

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(K) + 8u * q4;
    }

    frag_f32 gacc[2];
    frag_f32 uacc[2];
    gacc[0] = frag_f32(0.0f);
    gacc[1] = frag_f32(0.0f);
    uacc[0] = frag_f32(0.0f);
    uacc[1] = frag_f32(0.0f);

    uint buf = 0u;
    for (uint g = 0u; g < G; ++g) {
        const float sc1 = e8m0_to_f32(s1_row[g]) * 256.0f;
        const float sc3 = e8m0_to_f32(s3_row[g]) * 256.0f;
        const uint2 wv1 = *reinterpret_cast<const device uint2*>(
            w1_base + ulong(g) * 8ul);
        const uint2 wv3 = *reinterpret_cast<const device uint2*>(
            w3_base + ulong(g) * 8ul);
        bfloat16_t tmp1[8];
        bfloat16_t tmp3[8];
        nax_fp8_decode4_scaled(wv1.x, sc1, tmp1);
        nax_fp8_decode4_scaled(wv1.y, sc1, tmp1 + 4);
        nax_fp8_decode4_scaled(wv3.x, sc3, tmp3);
        nax_fp8_decode4_scaled(wv3.y, sc3, tmp3 + 4);
        threadgroup bfloat16_t* dst1 =
            &sh_w1[buf * 1536u + dec_row * 48u + 8u * dec_pair];
        threadgroup bfloat16_t* dst3 =
            &sh_w3[buf * 1536u + dec_row * 48u + 8u * dec_pair];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst1[c] = tmp1[c];
            dst3[c] = tmp3[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }
            frag_bf16 b1[2];
            frag_bf16 b3[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const uint off = row * 48u + 8u * q4 + 4u * uint(j);
                    const vec<bfloat16_t, 4> w1v =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w1[buf * 1536u + off]);
                    const vec<bfloat16_t, 4> w3v =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w3[buf * 1536u + off]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b1[f][4 * i + c] = w1v[c];
                        b3[f][4 * i + c] = w3v[c];
                    }
                }
            }
            mma(gacc[0], gacc[1], a, b1[0], b1[1]);
            mma(uacc[0], uacc[1], a, b3[0], b3[1]);
        }
        buf ^= 1u;
    }

    const uint gu_base = sg * 512u;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint q = fm + 8u * uint(i);
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint idx =
                    gu_base + q * 32u + 16u * uint(f) + fn + uint(c);
                sh_g[idx] = bfloat16_t(gacc[f][4 * i + c]);
                sh_u[idx] = bfloat16_t(uacc[f][4 * i + c]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < 16u; ++q) {
        const uint t = m_base + q;
        if (t < T) {
            const uint idx = gu_base + q * 32u + lane;
            const float gate = float(sh_g[idx]);
            const float up = float(sh_u[idx]);
            const float hval = swiglu_bf16(gate, up, swiglu_limit);
            const float qv = act_quant_group32(hval);
            y[ulong(t) * ulong(N) + ulong(n0) + ulong(lane)] =
                bfloat16_t(qv);
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp4_expert_gate_up_swiglu_grouped_nax[_ps3]
// ---------------------------------------------------------------------------
// Grid: (N/32, R, 1), threadgroup: (S*32, 1, 1). Each threadgroup owns group g
// (one unique expert) and 32 output rows. Up to 16 routes are processed per
// chunk in one weight pass; m > 16 loops over chunks.

inline void mxfp4_grouped_nax_mma_step(
    uint gk,
    thread const uchar (&sb4)[4],
    const device uint* w00,
    const device uint* w01,
    const device uint* w10,
    const device uint* w11,
    const device bfloat16_t* x0,
    const device bfloat16_t* x1,
    thread bf_nax::frag_f32 (&acc)[2])
{
    using namespace bf_nax;
    const device uint* wptr[2][2] = {{w00, w01}, {w10, w11}};
    const device bfloat16_t* xptr[2] = {x0, x1};
    frag_bf16 b0[2];
    frag_bf16 b1[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uchar sb = sb4[2 * f + i];
            const float sc = e8m0_to_f32(sb) * 16384.0f;
            bfloat16_t tmp[8];
            nax_fp4_decode8_scaled(
                wptr[f][i][ulong(gk) * 4ul], sc, tmp);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                b0[f][4 * i + c] = tmp[c];
                b1[f][4 * i + c] = tmp[4 + c];
            }
        }
    }
    frag_bf16 a0;
    frag_bf16 a1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const device bfloat16_t* xp = xptr[i] + ulong(32u * gk);
        const vec<bfloat16_t, 4> xv0 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp);
        const vec<bfloat16_t, 4> xv1 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp + 4);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            a0[4 * i + c] = xv0[c];
            a1[4 * i + c] = xv1[c];
        }
    }
    mma(acc[0], acc[1], a0, b0[0], b0[1]);
    mma(acc[0], acc[1], a1, b1[0], b1[1]);
}

template <bool PS3>
inline void gate_up_grouped_nax_impl(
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
    uint T,
    uint N,
    uint K,
    uint E,
    float swiglu_limit,
    uint S,
    uint n0,
    uint g,
    uint lane,
    uint sg,
    threadgroup float* tg)
{
    using namespace bf_nax;
    const uint m = grp_count[g];
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;
    if (n0 >= N) return;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong sstride = PS3 ? ulong(pcols) : ulong(G);
    const ulong expert_base = ulong(expert) * ulong(N);

    const uint half_s = S >> 1;
    const uint red_half = (half_s > 1u) ? ((half_s / 2u) * 512u) : 0u;
    const uint up_offset = max(red_half, 512u);
    threadgroup float* tg_gate = tg;
    threadgroup float* tg_up = tg + up_offset;
    const bool is_up = sg >= half_s;
    const uint lsg = is_up ? (sg - half_s) : sg;
    const device uint* w_sel = is_up ? w3 : w1;
    const device uchar* s_sel = is_up ? s3 : s1;
    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row =
                expert_base + ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w_sel + row * ulong(wpr) + q4;
        }
    }
    const device uchar* scol[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const ulong row = expert_base + ulong(n0 + 16u * uint(f) + fm);
        scol[f] = s_sel + row * sstride;
    }
    // For PS3 each lane loads the packed block for row fm+8*q4 once and the
    // four lanes sharing fm (q4 = 0..3) broadcast the four row scales with
    // simd_shuffle; the block decode is also cached across K groups.
    const device uchar* ps3_srow =
        s_sel + (expert_base + ulong(n0 + fm + 8u * q4)) * sstride;
    uint ps3_blk = 0xFFFFFFFFu;
    uint ps3_base = 0u;
    uint ps3_bits = 0u;
    threadgroup float* red = tg + (is_up ? up_offset : 0u);
    threadgroup float* out_tg = is_up ? tg_up : tg_gate;

    for (uint q0 = 0u; q0 < m; q0 += 16u) {
        const uint mc = min(m - q0, 16u);
        const device bfloat16_t* xrow[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint qi = min(fm + 8u * uint(i), mc - 1u);
            const uint tok = grp_tokens[g * 8u + q0 + qi];
            xrow[i] = x + ulong(tok) * ulong(K) + 8u * q4;
        }

        frag_f32 acc[2];
        acc[0] = frag_f32(0.0f);
        acc[1] = frag_f32(0.0f);
        if (PS3) {
            (void)ps3_blk;
            (void)ps3_base;
            (void)ps3_bits;
            const uint n_blks = (G + 7u) >> 3;
            const uint row_base = uint(ps3_srow[0]);
            for (uint blk = lsg; blk < n_blks; blk += half_s) {
                const uint byte_off = 1u + blk * 3u;
                const device uchar* p = ps3_srow + byte_off;
                const uint bits = uint(p[0])
                    | ((byte_off + 1u < pcols) ? (uint(p[1]) << 8) : 0u)
                    | ((byte_off + 2u < pcols) ? (uint(p[2]) << 16) : 0u);
                const uint gk_base = blk << 3;
                const uint gk_end = min(G, gk_base + 8u);
                for (uint gk = gk_base; gk < gk_end; ++gk) {
                    const uint mv =
                        (row_base + ((bits >> ((gk - gk_base) * 3u)) & 7u))
                        & 0xFFu;
                    uchar sb4[4];
                    #pragma unroll
                    for (uint idx = 0u; idx < 4u; ++idx) {
                        const uint src = (lane & ~9u)
                            | ((idx & 2u) << 2) | (idx & 1u);
                        sb4[idx] = uchar(simd_shuffle(mv, src));
                    }
                    mxfp4_grouped_nax_mma_step(
                        gk, sb4,
                        wrow[0][0], wrow[0][1], wrow[1][0], wrow[1][1],
                        xrow[0], xrow[1], acc);
                }
            }
        } else {
            const uint n_blks = (G + 7u) >> 3;
            for (uint blk = lsg; blk < n_blks; blk += half_s) {
                const uint gk_base = blk << 3;
                const uint gk_end = min(G, gk_base + 8u);
                for (uint gk = gk_base; gk < gk_end; ++gk) {
                    uchar sb4[4];
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const device uchar* sp =
                                scol[f] + ulong(i) * 8ul * sstride;
                            sb4[2 * f + i] = sp[gk];
                        }
                    }
                    mxfp4_grouped_nax_mma_step(
                        gk, sb4,
                        wrow[0][0], wrow[0][1], wrow[1][0], wrow[1][1],
                        xrow[0], xrow[1], acc);
                }
            }
        }
        reduce_single(lsg, half_s, lane, acc, red);
        if (lsg == 0u) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint q = fm + 8u * uint(i);
                if (q < mc) {
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            out_tg[q * 32u + 16u * uint(f) + fn + uint(c)] =
                                acc[f][4 * i + c];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = sg; q < mc; q += S) {
            const float gate = tg_gate[q * 32u + lane];
            const float up = tg_up[q * 32u + lane];
            const uint rt = grp_routes[g * 8u + q0 + q];
            const float hval =
                swiglu_bf16(gate, up, swiglu_limit) * gate_w[rt];
            const float qv = act_quant_group32(hval);
            y[ulong(rt) * ulong(N) + ulong(n0) + ulong(lane)] =
                bfloat16_t(qv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mxfp4_expert_gate_up_swiglu_grouped_nax(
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
    constant uint& S [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& GY [[buffer(17)]],
    const device float* gate_w [[buffer(18)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        gate_up_grouped_nax_impl<false>(
            x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
            gate_w, y, T, N, K, E, swiglu_limit, S, gid.x * 32u, g, lane, sg,
            tg);
    }
}

kernel void mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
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
    constant uint& S [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& GY [[buffer(17)]],
    const device float* gate_w [[buffer(18)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        gate_up_grouped_nax_impl<true>(
            x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
            gate_w, y, T, N, K, E, swiglu_limit, S, gid.x * 32u, g, lane, sg,
            tg);
    }
}

// ---------------------------------------------------------------------------
// mxfp4_expert_down_weighted_grouped_nax[_ps3]
// ---------------------------------------------------------------------------
// Grid: (N/32, R, 1), threadgroup: (S*32, 1, 1). Each threadgroup owns group g
// (one unique expert) and 32 output rows; writes weighted FP32 [R, N].

template <bool PS3>
inline void down_grouped_nax_impl(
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
    uint S,
    uint n0,
    uint g,
    uint lane,
    uint sg,
    threadgroup float* tg)
{
    using namespace bf_nax;
    const uint m = grp_count[g];
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;
    if (n0 >= N) return;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong sstride = PS3 ? ulong(pcols) : ulong(G);
    const ulong expert_base = ulong(expert) * ulong(N);

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row =
                expert_base + ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w2 + row * ulong(wpr) + q4;
        }
    }
    const device uchar* srow[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const ulong row = expert_base + ulong(n0 + 16u * uint(f) + fm);
        srow[f] = s2 + row * sstride;
    }
    const device uchar* ps3_srow =
        s2 + (expert_base + ulong(n0 + fm + 8u * q4)) * sstride;
    uint ps3_blk = 0xFFFFFFFFu;
    uint ps3_base = 0u;
    uint ps3_bits = 0u;

    for (uint q0 = 0u; q0 < m; q0 += 16u) {
        const uint mc = min(m - q0, 16u);
        const device bfloat16_t* xrow[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint qi = min(fm + 8u * uint(i), mc - 1u);
            const uint rt = grp_routes[g * 8u + q0 + qi];
            xrow[i] = h_in + ulong(rt) * ulong(K) + 8u * q4;
        }

        frag_f32 acc[2];
        acc[0] = frag_f32(0.0f);
        acc[1] = frag_f32(0.0f);

        if (PS3) {
            (void)ps3_blk;
            (void)ps3_base;
            (void)ps3_bits;
            const uint n_blks = (G + 7u) >> 3;
            const uint row_base = uint(ps3_srow[0]);
            for (uint blk = sg; blk < n_blks; blk += S) {
                const uint byte_off = 1u + blk * 3u;
                const device uchar* p = ps3_srow + byte_off;
                const uint bits = uint(p[0])
                    | ((byte_off + 1u < pcols) ? (uint(p[1]) << 8) : 0u)
                    | ((byte_off + 2u < pcols) ? (uint(p[2]) << 16) : 0u);
                const uint gk_base = blk << 3;
                const uint gk_end = min(G, gk_base + 8u);
                for (uint gk = gk_base; gk < gk_end; ++gk) {
                    const uint mv =
                        (row_base + ((bits >> ((gk - gk_base) * 3u)) & 7u))
                        & 0xFFu;
                    uchar sb4[4];
                    #pragma unroll
                    for (uint idx = 0u; idx < 4u; ++idx) {
                        const uint src = (lane & ~9u)
                            | ((idx & 2u) << 2) | (idx & 1u);
                        sb4[idx] = uchar(simd_shuffle(mv, src));
                    }
                    mxfp4_grouped_nax_mma_step(
                        gk, sb4,
                        wrow[0][0], wrow[0][1], wrow[1][0], wrow[1][1],
                        xrow[0], xrow[1], acc);
                }
            }
        } else {
            const uint n_blks = (G + 7u) >> 3;
            for (uint blk = sg; blk < n_blks; blk += S) {
                const uint gk_base = blk << 3;
                const uint gk_end = min(G, gk_base + 8u);
                for (uint gk = gk_base; gk < gk_end; ++gk) {
                    uchar sb4[4];
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const device uchar* sp =
                                srow[f] + ulong(i) * 8ul * sstride;
                            sb4[2 * f + i] = sp[gk];
                        }
                    }
                    mxfp4_grouped_nax_mma_step(
                        gk, sb4,
                        wrow[0][0], wrow[0][1], wrow[1][0], wrow[1][1],
                        xrow[0], xrow[1], acc);
                }
            }
        }

        reduce_single(sg, S, lane, acc, tg);
        if (sg == 0u) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint q = fm + 8u * uint(i);
                if (q < mc) {
                    const uint rt = grp_routes[g * 8u + q0 + q];
                    const ulong base =
                        ulong(rt) * ulong(N) + ulong(n0) + ulong(fn);
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const vec<float, 4> ov(
                            acc[f][4 * i + 0],
                            acc[f][4 * i + 1],
                            acc[f][4 * i + 2],
                            acc[f][4 * i + 3]);
                        *reinterpret_cast<device vec<float, 4>*>(
                            y + base + 16u * uint(f)) = ov;
                    }
                }
            }
        }
    }
}

kernel void mxfp4_expert_down_weighted_grouped_nax(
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
    constant uint& S [[buffer(11)]],
    constant uint& GY [[buffer(12)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        down_grouped_nax_impl<false>(
            h_in, w2, s2, grp_expert, grp_count, grp_routes,
            y, N, K, E, S, gid.x * 32u, g, lane, sg, tg);
    }
}

kernel void mxfp4_expert_down_weighted_grouped_nax_ps3(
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
    constant uint& S [[buffer(11)]],
    constant uint& GY [[buffer(12)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        down_grouped_nax_impl<true>(
            h_in, w2, s2, grp_expert, grp_count, grp_routes,
            y, N, K, E, S, gid.x * 32u, g, lane, sg, tg);
    }
}

// ---------------------------------------------------------------------------
// mxfp4_expert_gate_up_swiglu_grouped32_nax[_ps3]
// ---------------------------------------------------------------------------
// Grid: (N/32, min(num_groups, 64), 1), threadgroup: (S*32, 1, 1).
// Each group owns up to 32 routes for one expert (stride-32 metadata). The
// decoded MXFP4 weight tile is reused across both 16-route halves (q0=0 and
// q0=16) inside each K step.

template <bool PS3>
inline void gate_up_grouped32_nax_impl(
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
    uint T,
    uint N,
    uint K,
    uint E,
    float swiglu_limit,
    uint S,
    uint n0,
    uint g,
    uint lane,
    uint sg,
    threadgroup float* tg)
{
    using namespace bf_nax;
    (void)T;
    const uint m = min(grp_count[g], 32u);
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;
    if (n0 >= N) return;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong sstride = PS3 ? ulong(pcols) : ulong(G);
    const ulong expert_base = ulong(expert) * ulong(N);

    const uint half_s = S >> 1;
    const uint red_half = (half_s > 1u) ? ((half_s / 2u) * 512u) : 0u;
    const uint up_offset = max(red_half, 1024u);
    threadgroup float* tg_gate = tg;
    threadgroup float* tg_up = tg + up_offset;
    const bool is_up = sg >= half_s;
    const uint lsg = is_up ? (sg - half_s) : sg;
    const device uint* w_sel = is_up ? w3 : w1;
    const device uchar* s_sel = is_up ? s3 : s1;
    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = expert_base
                + ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w_sel + row * ulong(wpr) + q4;
        }
    }
    const device uchar* scol[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const ulong row = expert_base + ulong(n0 + 16u * uint(f) + fm);
        scol[f] = s_sel + row * sstride;
    }
    const device uchar* ps3_srow =
        s_sel + (expert_base + ulong(n0 + fm + 8u * q4)) * sstride;
    uint ps3_blk = 0xFFFFFFFFu;
    uint ps3_base = 0u;
    uint ps3_bits = 0u;
    threadgroup float* red = tg + (is_up ? up_offset : 0u);
    threadgroup float* out_tg = is_up ? tg_up : tg_gate;

    const uint mc_lo = min(m, 16u);
    const bool has_hi = m > 16u;
    const uint mc_hi = has_hi ? (m - 16u) : 0u;
    const device bfloat16_t* xlo[2];
    const device bfloat16_t* xhi[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint qi = min(fm + 8u * uint(i), mc_lo - 1u);
        const uint tok = grp_tokens[g * 32u + qi];
        xlo[i] = x + ulong(tok) * ulong(K) + 8u * q4;
        if (has_hi) {
            const uint qi2 = min(fm + 8u * uint(i), mc_hi - 1u);
            const uint tok2 = grp_tokens[g * 32u + 16u + qi2];
            xhi[i] = x + ulong(tok2) * ulong(K) + 8u * q4;
        } else {
            xhi[i] = xlo[i];
        }
    }

    frag_f32 acc_lo[2];
    frag_f32 acc_hi[2];
    acc_lo[0] = frag_f32(0.0f);
    acc_lo[1] = frag_f32(0.0f);
    acc_hi[0] = frag_f32(0.0f);
    acc_hi[1] = frag_f32(0.0f);

    for (uint gk = lsg; gk < G; gk += half_s) {
        uchar sb4[4];
        if (PS3) {
            const uchar my_sb = load_ps3_scale_cached(
                ps3_srow, gk, ps3_blk, ps3_base, ps3_bits);
            const uint mv = uint(my_sb);
            #pragma unroll
            for (uint idx = 0u; idx < 4u; ++idx) {
                const uint src = (lane & ~9u)
                    | ((idx & 2u) << 2) | (idx & 1u);
                sb4[idx] = uchar(simd_shuffle(mv, src));
            }
        } else {
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const device uchar* sp =
                        scol[f] + ulong(i) * 8ul * sstride;
                    sb4[2 * f + i] = sp[gk];
                }
            }
        }
        frag_bf16 b0[2];
        frag_bf16 b1[2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uchar sb = sb4[2 * f + i];
                const float sc = e8m0_to_f32(sb) * 16384.0f;
                bfloat16_t tmp[8];
                nax_fp4_decode8_scaled(
                    wrow[f][i][ulong(gk) * 4ul], sc, tmp);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    b0[f][4 * i + c] = tmp[c];
                    b1[f][4 * i + c] = tmp[4 + c];
                }
            }
        }
        frag_bf16 alo0;
        frag_bf16 alo1;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const device bfloat16_t* xp = xlo[i] + ulong(32u * gk);
            const vec<bfloat16_t, 4> xv0 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp);
            const vec<bfloat16_t, 4> xv1 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp + 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                alo0[4 * i + c] = xv0[c];
                alo1[4 * i + c] = xv1[c];
            }
        }
        mma(acc_lo[0], acc_lo[1], alo0, b0[0], b0[1]);
        mma(acc_lo[0], acc_lo[1], alo1, b1[0], b1[1]);
        if (has_hi) {
            frag_bf16 ahi0;
            frag_bf16 ahi1;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const device bfloat16_t* xp = xhi[i] + ulong(32u * gk);
                const vec<bfloat16_t, 4> xv0 =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp);
                const vec<bfloat16_t, 4> xv1 =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp + 4);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    ahi0[4 * i + c] = xv0[c];
                    ahi1[4 * i + c] = xv1[c];
                }
            }
            mma(acc_hi[0], acc_hi[1], ahi0, b0[0], b0[1]);
            mma(acc_hi[0], acc_hi[1], ahi1, b1[0], b1[1]);
        }
    }

    reduce_single(lsg, half_s, lane, acc_lo, red);
    if (has_hi) {
        reduce_single(lsg, half_s, lane, acc_hi, red);
    }
    if (lsg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint q = fm + 8u * uint(i);
            if (q < mc_lo) {
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        out_tg[q * 32u + 16u * uint(f) + fn + uint(c)] =
                            acc_lo[f][4 * i + c];
                    }
                }
            }
        }
        if (has_hi) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint q = fm + 8u * uint(i);
                if (q < mc_hi) {
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            out_tg[(16u + q) * 32u + 16u * uint(f) + fn
                                + uint(c)] = acc_hi[f][4 * i + c];
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = sg; q < m; q += S) {
        const float gate = tg_gate[q * 32u + lane];
        const float up = tg_up[q * 32u + lane];
        const uint rt = grp_routes[g * 32u + q];
        const float hval =
            swiglu_bf16(gate, up, swiglu_limit) * gate_w[rt];
        const float qv = act_quant_group32(hval);
        y[ulong(rt) * ulong(N) + ulong(n0) + ulong(lane)] = bfloat16_t(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void mxfp4_expert_gate_up_swiglu_grouped32_nax(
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
    constant uint& S [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& GY [[buffer(17)]],
    const device float* gate_w [[buffer(18)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        gate_up_grouped32_nax_impl<false>(
            x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
            gate_w, y, T, N, K, E, swiglu_limit, S, gid.x * 32u, g, lane, sg,
            tg);
    }
}

kernel void mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3(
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
    constant uint& S [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& GY [[buffer(17)]],
    const device float* gate_w [[buffer(18)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        gate_up_grouped32_nax_impl<true>(
            x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens, grp_routes,
            gate_w, y, T, N, K, E, swiglu_limit, S, gid.x * 32u, g, lane, sg,
            tg);
    }
}

// ---------------------------------------------------------------------------
// mxfp4_expert_down_weighted_grouped32_nax[_ps3]
// ---------------------------------------------------------------------------
// Grid: (N/32, min(num_groups, 64), 1), threadgroup: (S*32, 1, 1).
// Each group owns up to 32 routes for one expert (stride-32 metadata); writes
// weighted FP32 [R, N].

template <bool PS3>
inline void down_grouped32_nax_impl(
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
    uint S,
    uint n0,
    uint g,
    uint lane,
    uint sg,
    threadgroup float* tg)
{
    using namespace bf_nax;
    const uint m = min(grp_count[g], 32u);
    if (m == 0u) return;
    const uint expert = grp_expert[g];
    if (expert >= E) return;
    if (n0 >= N) return;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint pcols = 1u + (3u * G) / 8u;
    const uint wpr = K >> 3;
    const ulong sstride = PS3 ? ulong(pcols) : ulong(G);
    const ulong expert_base = ulong(expert) * ulong(N);

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = expert_base
                + ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w2 + row * ulong(wpr) + q4;
        }
    }
    const device uchar* srow[2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        const ulong row = expert_base + ulong(n0 + 16u * uint(f) + fm);
        srow[f] = s2 + row * sstride;
    }
    const device uchar* ps3_srow =
        s2 + (expert_base + ulong(n0 + fm + 8u * q4)) * sstride;
    uint ps3_blk = 0xFFFFFFFFu;
    uint ps3_base = 0u;
    uint ps3_bits = 0u;

    const uint mc_lo = min(m, 16u);
    const bool has_hi = m > 16u;
    const uint mc_hi = has_hi ? (m - 16u) : 0u;
    const device bfloat16_t* xlo[2];
    const device bfloat16_t* xhi[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint qi = min(fm + 8u * uint(i), mc_lo - 1u);
        const uint rt = grp_routes[g * 32u + qi];
        xlo[i] = h_in + ulong(rt) * ulong(K) + 8u * q4;
        if (has_hi) {
            const uint qi2 = min(fm + 8u * uint(i), mc_hi - 1u);
            const uint rt2 = grp_routes[g * 32u + 16u + qi2];
            xhi[i] = h_in + ulong(rt2) * ulong(K) + 8u * q4;
        } else {
            xhi[i] = xlo[i];
        }
    }

    frag_f32 acc_lo[2];
    frag_f32 acc_hi[2];
    acc_lo[0] = frag_f32(0.0f);
    acc_lo[1] = frag_f32(0.0f);
    acc_hi[0] = frag_f32(0.0f);
    acc_hi[1] = frag_f32(0.0f);

    for (uint gk = sg; gk < G; gk += S) {
        uchar sb4[4];
        if (PS3) {
            const uchar my_sb = load_ps3_scale_cached(
                ps3_srow, gk, ps3_blk, ps3_base, ps3_bits);
            const uint mv = uint(my_sb);
            #pragma unroll
            for (uint idx = 0u; idx < 4u; ++idx) {
                const uint src = (lane & ~9u)
                    | ((idx & 2u) << 2) | (idx & 1u);
                sb4[idx] = uchar(simd_shuffle(mv, src));
            }
        } else {
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const device uchar* sp =
                        srow[f] + ulong(i) * 8ul * sstride;
                    sb4[2 * f + i] = sp[gk];
                }
            }
        }
        frag_bf16 b0[2];
        frag_bf16 b1[2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uchar sb = sb4[2 * f + i];
                const float sc = e8m0_to_f32(sb) * 16384.0f;
                bfloat16_t tmp[8];
                nax_fp4_decode8_scaled(
                    wrow[f][i][ulong(gk) * 4ul], sc, tmp);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    b0[f][4 * i + c] = tmp[c];
                    b1[f][4 * i + c] = tmp[4 + c];
                }
            }
        }
        frag_bf16 alo0;
        frag_bf16 alo1;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const device bfloat16_t* xp = xlo[i] + ulong(32u * gk);
            const vec<bfloat16_t, 4> xv0 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp);
            const vec<bfloat16_t, 4> xv1 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp + 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                alo0[4 * i + c] = xv0[c];
                alo1[4 * i + c] = xv1[c];
            }
        }
        mma(acc_lo[0], acc_lo[1], alo0, b0[0], b0[1]);
        mma(acc_lo[0], acc_lo[1], alo1, b1[0], b1[1]);
        if (has_hi) {
            frag_bf16 ahi0;
            frag_bf16 ahi1;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const device bfloat16_t* xp = xhi[i] + ulong(32u * gk);
                const vec<bfloat16_t, 4> xv0 =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp);
                const vec<bfloat16_t, 4> xv1 =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xp + 4);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    ahi0[4 * i + c] = xv0[c];
                    ahi1[4 * i + c] = xv1[c];
                }
            }
            mma(acc_hi[0], acc_hi[1], ahi0, b0[0], b0[1]);
            mma(acc_hi[0], acc_hi[1], ahi1, b1[0], b1[1]);
        }
    }

    reduce_single(sg, S, lane, acc_lo, tg);
    if (has_hi) {
        reduce_single(sg, S, lane, acc_hi, tg);
    }
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint q = fm + 8u * uint(i);
            if (q < mc_lo) {
                const uint rt = grp_routes[g * 32u + q];
                const ulong base =
                    ulong(rt) * ulong(N) + ulong(n0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        y[base + 16u * uint(f) + uint(c)] =
                            acc_lo[f][4 * i + c];
                    }
                }
            }
        }
        if (has_hi) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint q = fm + 8u * uint(i);
                if (q < mc_hi) {
                    const uint rt = grp_routes[g * 32u + 16u + q];
                    const ulong base =
                        ulong(rt) * ulong(N) + ulong(n0) + ulong(fn);
                    #pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            y[base + 16u * uint(f) + uint(c)] =
                                acc_hi[f][4 * i + c];
                        }
                    }
                }
            }
        }
    }
}

kernel void mxfp4_expert_down_weighted_grouped32_nax(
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
    constant uint& S [[buffer(11)]],
    constant uint& GY [[buffer(12)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        down_grouped32_nax_impl<false>(
            h_in, w2, s2, grp_expert, grp_count, grp_routes,
            y, N, K, E, S, gid.x * 32u, g, lane, sg, tg);
    }
}

kernel void mxfp4_expert_down_weighted_grouped32_nax_ps3(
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
    constant uint& S [[buffer(11)]],
    constant uint& GY [[buffer(12)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    for (uint g = gid.y; g < R; g += GY) {
        down_grouped32_nax_impl<true>(
            h_in, w2, s2, grp_expert, grp_count, grp_routes,
            y, N, K, E, S, gid.x * 32u, g, lane, sg, tg);
    }
}

// ---------------------------------------------------------------------------
// head_bf16_fp32_nax: Y[T, N] = X[T, K] @ W[N, K]^T (BF16 -> FP32)
// ---------------------------------------------------------------------------
// Grid: (N/32, 1, 1), threadgroup: (S*32, 1, 1). Requires T <= 16, N % 32 == 0,
// K % 32 == 0.

kernel void head_bf16_fp32_nax(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;

    const device bfloat16_t* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(K) + 8u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);

    for (uint g = sg; g < G; g += S) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> wv =
                        *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                            wrow[f][i] + ulong(32u * g + 4u * uint(j)));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv[c];
                    }
                }
            }
            mma(acc[0], acc[1], a, b[0], b[1]);
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong base =
                    ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        y[base + 16u * uint(f) + uint(c)] =
                            acc[f][4 * i + c];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// wo_a_grouped_nax_bf16 / wo_a_grouped_act_quant_nax_bf16
// ---------------------------------------------------------------------------
// Y[T, G*R] = X[T, G, K] @ W[G, R, K]^T. Grid: (G*R/32, 1, 1), threadgroup
// (S*32, 1, 1). Each threadgroup owns 32 output rows inside one group g and
// all T <= 16 tokens. The fused variant also rounds each 32-output group to
// BF16 and applies act_quant_group32 in-register, writing both y and yq.

template <bool ACT_QUANT, bool WRITE_Y = true>
inline void wo_a_grouped_nax_impl(
    const device bfloat16_t* x,
    const device bfloat16_t* w,
    device bfloat16_t* y,
    device bfloat16_t* yq,
    uint T,
    uint G,
    uint R,
    uint K,
    uint S,
    uint n0_all,
    uint lane,
    uint sg,
    threadgroup float* tg)
{
    using namespace bf_nax;
    const uint GR = G * R;
    if (n0_all >= GR) return;
    const uint g = n0_all / R;
    const uint r0 = n0_all - g * R;
    const uint KG = K >> 5;
    if (KG == 0u) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;

    const device bfloat16_t* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(g * R + r0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(K) + 8u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(G * K) + ulong(g) * ulong(K)
            + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    const uint chunk = (KG + S - 1u) / S;
    const uint g_start = sg * chunk;
    const uint g_end = min(KG, g_start + chunk);
    for (uint gk = g_start; gk < g_end; ++gk) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * gk + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> wv =
                        *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                            wrow[f][i] + ulong(32u * gk + 4u * uint(j)));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv[c];
                    }
                }
            }
            mma(acc[0], acc[1], a, b[0], b[1]);
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint q = fm + 8u * uint(i);
            if (q < T) {
                const ulong base = ulong(q) * ulong(GR) + ulong(n0_all) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint col = 16u * uint(f) + uint(c);
                        const float sv = float(bfloat16_t(acc[f][4 * i + c]));
                        if (WRITE_Y) {
                            y[base + col] = bfloat16_t(sv);
                        }
                        if (ACT_QUANT) {
                            tg[q * 32u + 16u * uint(f) + fn + uint(c)] = sv;
                        }
                    }
                }
            }
        }
    }
    if (ACT_QUANT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = sg; q < T; q += S) {
            const float qv = act_quant_group32(tg[q * 32u + lane]);
            yq[ulong(q) * ulong(GR) + ulong(n0_all) + ulong(lane)] =
                bfloat16_t(qv);
        }
    }
}

kernel void wo_a_grouped_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& G [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    wo_a_grouped_nax_impl<false, true>(
        x, w, y, y, T, G, R, K, S, gid.x * 32u, lane, sg, tg);
}

kernel void wo_a_grouped_act_quant_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    device bfloat16_t* yq [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& G [[buffer(5)]],
    constant uint& R [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& S [[buffer(8)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    wo_a_grouped_nax_impl<true, true>(
        x, w, y, yq, T, G, R, K, S, gid.x * 32u, lane, sg, tg);
}

// Quantized-only variant: skips the redundant plain-BF16 y store during
// decode/verify where only wo_a_out_q is consumed by wo_b.
kernel void wo_a_grouped_act_quant_only_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* yq [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& G [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& S [[buffer(7)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    wo_a_grouped_nax_impl<true, false>(
        x, w, yq, yq, T, G, R, K, S, gid.x * 32u, lane, sg, tg);
}

// ---------------------------------------------------------------------------
// wo_a_grouped[_act_quant]_nax_prefill: arbitrary T > 16 prefill grouped wo_a
// ---------------------------------------------------------------------------
// Grid: (R/32, G, ceil(T/16)), threadgroup: (32, 1, 1) = 1 simdgroup.
// Each threadgroup owns one 16-token slice for group g and 32 output rows.

template <bool ACT_QUANT, bool WRITE_Y = true>
inline void wo_a_grouped_nax_prefill_impl(
    const device bfloat16_t* x,
    const device bfloat16_t* w,
    device bfloat16_t* y,
    device bfloat16_t* yq,
    uint T,
    uint G,
    uint R,
    uint K,
    uint r0,
    uint g,
    uint t0,
    uint lane,
    threadgroup float* tg)
{
    using namespace bf_nax;
    if (r0 >= R || g >= G || t0 >= T) return;
    const uint KG = K >> 5;
    if (KG == 0u) return;
    const uint GR = G * R;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;

    const device bfloat16_t* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(g) * ulong(R) + ulong(r0)
                + ulong(16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(K) + 8u * q4;
        }
    }
    const ulong xstride = ulong(G) * ulong(K);
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(t0 + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * xstride + ulong(g) * ulong(K)
            + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    for (uint gk = 0u; gk < KG; ++gk) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * gk + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> wv =
                        *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                            wrow[f][i] + ulong(32u * gk + 4u * uint(j)));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv[c];
                    }
                }
            }
            mma(acc[0], acc[1], a, b[0], b[1]);
        }
    }

    const ulong out_base = ulong(g) * ulong(R) + ulong(r0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint q = fm + 8u * uint(i);
        const uint t = t0 + q;
        if (t < T) {
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint col = 16u * uint(f) + fn + uint(c);
                    const float sv = float(bfloat16_t(acc[f][4 * i + c]));
                    y[ulong(t) * ulong(GR) + out_base + ulong(col)] =
                        bfloat16_t(sv);
                    if (ACT_QUANT) {
                        tg[q * 32u + col] = sv;
                    }
                }
            }
        }
    }
    if (ACT_QUANT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0u; q < 16u; ++q) {
            const uint t = t0 + q;
            if (t < T) {
                const float qv = act_quant_group32(tg[q * 32u + lane]);
                yq[ulong(t) * ulong(GR) + out_base + ulong(lane)] =
                    bfloat16_t(qv);
            }
        }
    }
}

kernel void wo_a_grouped_nax_prefill(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& G [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg[16 * 32];
    wo_a_grouped_nax_prefill_impl<false>(
        x, w, y, y, T, G, R, K, gid.x * 32u, gid.y, gid.z * 16u, lane, tg);
}

kernel void wo_a_grouped_act_quant_nax_prefill(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    device bfloat16_t* yq [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& G [[buffer(5)]],
    constant uint& R [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg[16 * 32];
    wo_a_grouped_nax_prefill_impl<true>(
        x, w, y, yq, T, G, R, K, gid.x * 32u, gid.y, gid.z * 16u,
        lane, tg);
}

// ---------------------------------------------------------------------------
// wo_a_grouped[_act_quant]_nax_prefill_64: 64-token grouped wo_a prefill tile
// ---------------------------------------------------------------------------
// Grid: (R/32, G, ceil(T/64)), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 16-token slice of the 64-token tile for one group g
// and 32 output rows. All four simdgroups share the same staged 32x32 BF16
// wo_a weight tile (double-buffered threadgroup memory, one barrier per
// 32-K group), cutting weight traffic by up to 4x over the 16-token
// wo_a_grouped_nax_prefill kernel. Same buffer bindings as
// wo_a_grouped_nax_prefill: x [T, G, K], w [G, R, K], y [T, G*R], T, G, R, K.
// The act_quant variant additionally writes the exact act_quant_fp8_gs32
// result into yq; each 32-column output tile is one exact FP8 gs32 group.
// Requires R % 32 == 0 and K % 32 == 0.

template <bool ACT_QUANT, bool WRITE_Y = true>
inline void wo_a_grouped_nax_prefill_64_impl(
    const device bfloat16_t* x,
    const device bfloat16_t* w,
    device bfloat16_t* y,
    device bfloat16_t* yq,
    uint T,
    uint G,
    uint R,
    uint K,
    uint r0,
    uint g,
    uint t_tile,
    uint lane,
    uint sg,
    threadgroup uint4* sh_w_raw,
    threadgroup float* tg)
{
    using namespace bf_nax;
    if (r0 >= R || g >= G || t_tile >= T) return;
    const uint KG = K >> 5;
    if (KG == 0u) return;
    const uint GR = G * R;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;

    // 32 weight rows x 32 K columns per buffer (row stride 48 bf16 = 96 B),
    // double-buffered for 1 barrier/step (6 KiB total). uint4-backed storage
    // guarantees 16-byte alignment for the cooperative staging loads and
    // 8-byte aligned fragment loads.
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row = sg * 8u + (lane >> 2);
    const uint dec_pair = lane & 3u;
    const device bfloat16_t* wrow_dev =
        w + (ulong(g) * ulong(R) + ulong(r0) + ulong(dec_row)) * ulong(K)
        + 8u * dec_pair;

    const ulong xstride = ulong(G) * ulong(K);
    const device bfloat16_t* xrow[2];
    const uint t0 = t_tile + sg * 16u;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(t0 + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * xstride + ulong(g) * ulong(K)
            + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    uint buf = 0u;
    for (uint gk = 0u; gk < KG; ++gk) {
        const uint4 wv = *reinterpret_cast<const device uint4*>(
            wrow_dev + ulong(32u * gk));
        threadgroup uint4* dst =
            &sh_w_raw[buf * 192u + dec_row * 6u + dec_pair];
        *dst = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * gk + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 1536u + row * 48u + 8u * q4
                                + 4u * uint(j)]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(acc[0], acc[1], a, b[0], b[1]);
        }
        buf ^= 1u;
    }

    const ulong out_base = ulong(g) * ulong(R) + ulong(r0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint q_loc = fm + 8u * uint(i);
        const uint q = sg * 16u + q_loc;
        const uint t = t_tile + q;
        if (t < T) {
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint col = 16u * uint(f) + fn + uint(c);
                    const float sv = float(bfloat16_t(acc[f][4 * i + c]));
                    y[ulong(t) * ulong(GR) + out_base + ulong(col)] =
                        bfloat16_t(sv);
                    if (ACT_QUANT) {
                        tg[q * 32u + col] = sv;
                    }
                }
            }
        }
    }
    if (ACT_QUANT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int ql = 0; ql < 16; ++ql) {
            const uint q = sg * 16u + uint(ql);
            const uint t = t_tile + q;
            if (t < T) {
                const float qv = act_quant_group32(tg[q * 32u + lane]);
                yq[ulong(t) * ulong(GR) + out_base + ulong(lane)] =
                    bfloat16_t(qv);
            }
        }
    }
}

kernel void wo_a_grouped_nax_prefill_64(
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
    threadgroup uint4 sh_w_raw[2 * 192];
    threadgroup float tg_unused[1];
    wo_a_grouped_nax_prefill_64_impl<false>(
        x, w, y, y, T, G, R, K, gid.x * 32u, gid.y, gid.z * 64u, lane, sg,
        sh_w_raw, tg_unused);
}

kernel void wo_a_grouped_act_quant_nax_prefill_64(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    device bfloat16_t* yq [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& G [[buffer(5)]],
    constant uint& R [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sh_w_raw[2 * 192];
    threadgroup float tg[64 * 32];
    wo_a_grouped_nax_prefill_64_impl<true>(
        x, w, y, yq, T, G, R, K, gid.x * 32u, gid.y, gid.z * 64u, lane, sg,
        sh_w_raw, tg);
}

// ---------------------------------------------------------------------------
// mxfp8_dual_linear_nax_bf16: fused wq_a + wkv sharing x
// ---------------------------------------------------------------------------
// Grid: ((NA + NB)/32, 1, 1), threadgroup (S*32, 1, 1). Requires T <= 16,
// NA % 32 == 0, NB % 32 == 0, K % 32 == 0.

kernel void mxfp8_dual_linear_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* wa [[buffer(1)]],
    const device uchar* sa [[buffer(2)]],
    device bfloat16_t* ya [[buffer(3)]],
    const device uint* wb [[buffer(4)]],
    const device uchar* sb [[buffer(5)]],
    device bfloat16_t* yb [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    constant uint& NA [[buffer(8)]],
    constant uint& NB [[buffer(9)]],
    constant uint& K [[buffer(10)]],
    constant uint& S [[buffer(11)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint tiles_a = NA >> 5;
    const bool in_b = gid.x >= tiles_a;
    const uint n0 = in_b ? (gid.x - tiles_a) * 32u : gid.x * 32u;
    const uint N = in_b ? NB : NA;
    if (n0 >= N) return;
    const device uint* w = in_b ? wb : wa;
    const device uchar* s = in_b ? sb : sa;
    device bfloat16_t* y = in_b ? yb : ya;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    const uint chunk = (G + S - 1u) / S;
    const uint g_start = sg * chunk;
    const uint g_end = min(G, g_start + chunk);
    for (uint g = g_start; g < g_end; ++g) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) b[f][4 * i + c] = tmp[c];
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const ulong row = ulong(n0 + 16u * uint(f) + fn + uint(c));
                sc4[c] = e8m0_to_f32(s[row * ulong(G) + g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong base = ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        y[base + 16u * uint(f) + uint(c)] =
                            bfloat16_t(acc[f][4 * i + c]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_wqb_rope_nax_bf16: fused wq_b + BF16 round + FP32 RoPE on tail
// ---------------------------------------------------------------------------
// Grid: (N/32, 1, 1), threadgroup (S*32, 1, 1). cos/sin are F32 [T, RD/2].

kernel void mxfp8_wqb_rope_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    const device float* cos_t [[buffer(3)]],
    const device float* sin_t [[buffer(4)]],
    device bfloat16_t* y [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& HD [[buffer(9)]],
    constant uint& RD [[buffer(10)]],
    constant uint& S [[buffer(11)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    const uint chunk = (G + S - 1u) / S;
    const uint g_start = sg * chunk;
    const uint g_end = min(G, g_start + chunk);
    for (uint g = g_start; g < g_end; ++g) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) b[f][4 * i + c] = tmp[c];
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const ulong row = ulong(n0 + 16u * uint(f) + fn + uint(c));
                sc4[c] = e8m0_to_f32(s[row * ulong(G) + g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong yrow = ulong(r) * ulong(N);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const uint col_base = n0 + 16u * uint(f) + fn;
                    #pragma unroll
                    for (int pr = 0; pr < 2; ++pr) {
                        float a = float(bfloat16_t(acc[f][4 * i + 2 * pr]));
                        float cv =
                            float(bfloat16_t(acc[f][4 * i + 2 * pr + 1]));
                        const uint d = (col_base + 2u * uint(pr)) % HD;
                        if (d >= HD - RD) {
                            const uint p = (d - (HD - RD)) >> 1;
                            const ulong pidx = ulong(r) * ulong(RD >> 1) + p;
                            const float cs = cos_t[pidx];
                            const float sn = sin_t[pidx];
                            const float ra = a * cs - cv * sn;
                            const float rc = a * sn + cv * cs;
                            a = ra;
                            cv = rc;
                        }
                        y[yrow + col_base + 2u * uint(pr)] = bfloat16_t(a);
                        y[yrow + col_base + 2u * uint(pr) + 1u] =
                            bfloat16_t(cv);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mxfp8_wob_hc_post_nax_bf16: fused wo_b + hc_post
// ---------------------------------------------------------------------------
// Grid: (N/32, 1, 1), threadgroup (S*32, 1, 1). Requires T <= 16, N == D,
// N % 32 == 0, K % 32 == 0. Writes attn_sub and the hc_post update h_out.

kernel void mxfp8_wob_hc_post_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device uchar* s [[buffer(2)]],
    device bfloat16_t* attn_sub [[buffer(3)]],
    const device bfloat16_t* h_in [[buffer(4)]],
    const device float* post [[buffer(5)]],
    const device float* comb [[buffer(6)]],
    device bfloat16_t* h_out [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& K [[buffer(10)]],
    constant uint& D [[buffer(11)]],
    constant uint& S [[buffer(12)]],
    threadgroup float* tg [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint q4 = fn >> 2;
    const uint G = K >> 5;
    const uint wpr = K >> 2;

    const device uint* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(wpr) + 2u * q4;
        }
    }
    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint row = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(row) * ulong(K) + 8u * q4;
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    const uint chunk = (G + S - 1u) / S;
    const uint g_start = sg * chunk;
    const uint g_end = min(G, g_start + chunk);
    for (uint g = g_start; g < g_end; ++g) {
        uint2 wv[2][2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *reinterpret_cast<const device uint2*>(
                    wrow[f][i] + ulong(g) * 8ul);
            }
        }
        frag_f32 part[2];
        part[0] = frag_f32(0.0f);
        part[1] = frag_f32(0.0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + ulong(32u * g + 4u * uint(j)));
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[4 * i + c] = xv[c];
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4(
                        (j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) b[f][4 * i + c] = tmp[c];
                }
            }
            mma(part[0], part[1], a, b[0], b[1]);
        }
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const ulong row = ulong(n0 + 16u * uint(f) + fn + uint(c));
                sc4[c] = e8m0_to_f32(s[row * ulong(G) + g]) * 256.0f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
                }
            }
        }
    }

    reduce_single(sg, S, lane, acc, tg);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint q = fm + 8u * uint(i);
            if (q < T) {
                const ulong sub_row = ulong(q) * ulong(N);
                const ulong h_row = ulong(q) * 4ul * ulong(D);
                const ulong pbase = ulong(q) * 4ul;
                const ulong cbase = ulong(q) * 16ul;
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const uint col_base = n0 + 16u * uint(f) + fn;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint d = col_base + uint(c);
                        const float sv = float(bfloat16_t(acc[f][4 * i + c]));
                        attn_sub[sub_row + ulong(d)] = bfloat16_t(sv);
                        const float h0 = float(h_in[h_row + ulong(d)]);
                        const float h1 = float(h_in[h_row + ulong(D) + ulong(d)]);
                        const float h2 =
                            float(h_in[h_row + 2ul * ulong(D) + ulong(d)]);
                        const float h3 =
                            float(h_in[h_row + 3ul * ulong(D) + ulong(d)]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const bfloat16_t outv = hc_post_value_nax(
                                post[pbase + ulong(j)],
                                comb[cbase + 0ul * 4ul + ulong(j)],
                                comb[cbase + 1ul * 4ul + ulong(j)],
                                comb[cbase + 2ul * 4ul + ulong(j)],
                                comb[cbase + 3ul * 4ul + ulong(j)],
                                sv, h0, h1, h2, h3);
                            h_out[h_row + ulong(j) * ulong(D) + ulong(d)] = outv;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// bf16_linear_nax_prefill: Y[T, N] = X[T, K] @ W[N, K]^T for T > 16
// ---------------------------------------------------------------------------
// Grid: (N/32, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 16-token x 32-output tile and runs one 16x32x16 NAX
// MMA per 16 K elements. All four simdgroups cooperatively stage each shared
// 32x16 BF16 weight tile into double-buffered threadgroup memory (one barrier
// per 16-K step), eliminating the 4x redundant weight reads. Requires
// N % 32 == 0 and K % 16 == 0.

kernel void bf16_linear_nax_prefill(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 32u;
    if (n0 >= N) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    // 32 weight rows x 16 K columns per buffer (row stride 24 bf16 = 48 B for
    // conflict-free 8-byte fragment loads), double-buffered (3 KiB total).
    threadgroup uint4 sh_w_raw[2 * 96];
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row = sg * 8u + (lane >> 2);
    const uint dec_col4 = lane & 3u;
    const device bfloat16_t* w_base =
        w + ulong(n0 + dec_row) * ulong(K) + 4u * dec_col4;

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(K) + ulong(fn);
    }

    frag_f32 acc[2];
    acc[0] = frag_f32(0.0f);
    acc[1] = frag_f32(0.0f);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        const vec<bfloat16_t, 4> wv =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                w_base + ulong(k0));
        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
            &sh_w[buf * 768u + dec_row * 24u + 4u * dec_col4]) = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        frag_bf16 a;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const vec<bfloat16_t, 4> xv =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                    xrow[i] + ulong(k0));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                a[4 * i + c] = xv[c];
            }
        }
        frag_bf16 b[2];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint row = 16u * uint(f) + fm + 8u * uint(i);
                const vec<bfloat16_t, 4> wv4 =
                    *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                        &sh_w[buf * 768u + row * 24u + fn]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    b[f][4 * i + c] = wv4[c];
                }
            }
        }
        mma(acc[0], acc[1], a, b[0], b[1]);
        buf ^= 1u;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = m_base + fm + 8u * uint(i);
        if (r < T) {
            const ulong base =
                ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                vec<bfloat16_t, 4> yv;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    yv[c] = bfloat16_t(acc[f][4 * i + c]);
                }
                *reinterpret_cast<device vec<bfloat16_t, 4>*>(
                    y + base + 16ul * ulong(f)) = yv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// bf16_linear_nax_prefill_64x64: 64x64 prefill BF16 linear tile
// ---------------------------------------------------------------------------
// Grid: (N/64, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 16x64 output sub-tile (four 16x16 accumulators). All
// four simdgroups cooperatively stage each shared 64x32 BF16 weight tile into
// double-buffered threadgroup memory (one barrier per 32-K group) and each
// 16-K MMA reuses its X fragment across both 32-column weight halves.
// Requires N % 64 == 0 and K % 32 == 0.

kernel void bf16_linear_nax_prefill_64x64(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* y [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint n0 = gid.x * 64u;
    if (n0 + 64u > N) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint G = K >> 5;

    // 64 weight rows x 32 K columns per buffer (row stride 48 bf16 = 96 B),
    // double-buffered for 1 barrier/step (12 KiB total). uint4-backed storage
    // guarantees 16-byte alignment for the coalesced 16-byte loads/stores.
    threadgroup uint4 sh_w_raw[2 * 384];
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row0 = sg * 8u + (lane >> 2);
    const uint dec_row1 = dec_row0 + 32u;
    const uint dec_pair = lane & 3u;
    const device bfloat16_t* wrow0 =
        w + ulong(n0 + dec_row0) * ulong(K) + 8u * dec_pair;
    const device bfloat16_t* wrow1 =
        w + ulong(n0 + dec_row1) * ulong(K) + 8u * dec_pair;

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(K) + ulong(fn);
    }

    frag_f32 cn[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        cn[f] = frag_f32(0.0f);
    }

    uint buf = 0u;
    for (uint g = 0u; g < G; ++g) {
        const ulong koff = ulong(g) * 32ul;
        const uint4 wv0 = *reinterpret_cast<const device uint4*>(
            wrow0 + koff);
        const uint4 wv1 = *reinterpret_cast<const device uint4*>(
            wrow1 + koff);
        threadgroup uint4* dst =
            &sh_w_raw[buf * 384u + dec_row0 * 6u + dec_pair];
        dst[0] = wv0;
        dst[192] = wv1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint kcol = 16u * uint(j);
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + koff + ulong(kcol));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }

            frag_bf16 b_lo[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + fn + kcol]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_lo[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[0], cn[1], a, b_lo[0], b_lo[1]);

            frag_bf16 b_hi[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 32u + 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + fn + kcol]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_hi[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[2], cn[3], a, b_hi[0], b_hi[1]);
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = m_base + fm + 8u * uint(i);
        if (r < T) {
            const ulong base =
                ulong(r) * ulong(N) + ulong(n0) + ulong(fn);
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                vec<bfloat16_t, 4> yv;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    yv[c] = bfloat16_t(cn[f][4 * i + c]);
                }
                *reinterpret_cast<device vec<bfloat16_t, 4>*>(
                    y + base + ulong(16u * uint(f))) = yv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gate_scores_ssp_nax_bf16: 64x64 prefill router projection + sqrtsoftplus
// ---------------------------------------------------------------------------
// Grid: (E/64, ceil(T/64), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Same cooperative double-buffered 64x32 BF16 weight staging as
// bf16_linear_nax_prefill_64x64, emitting F32 scores with sqrtsoftplus fused
// into the epilogue. Requires E % 64 == 0 and D % 32 == 0.

kernel void gate_scores_ssp_nax_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    const uint e0 = gid.x * 64u;
    if (e0 + 64u > E) return;
    const uint m_tile = gid.y * 64u;
    if (m_tile >= T) return;
    const uint m_base = m_tile + sg * 16u;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint G = D >> 5;

    // 64 weight rows x 32 K columns per buffer (row stride 48 bf16 = 96 B),
    // double-buffered for 1 barrier/step (12 KiB total). uint4-backed storage
    // guarantees 16-byte alignment for the coalesced 16-byte loads/stores.
    threadgroup uint4 sh_w_raw[2 * 384];
    threadgroup bfloat16_t* sh_w =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_w_raw);

    const uint dec_row0 = sg * 8u + (lane >> 2);
    const uint dec_row1 = dec_row0 + 32u;
    const uint dec_pair = lane & 3u;
    const device bfloat16_t* wrow0 =
        w + ulong(e0 + dec_row0) * ulong(D) + 8u * dec_pair;
    const device bfloat16_t* wrow1 =
        w + ulong(e0 + dec_row1) * ulong(D) + 8u * dec_pair;

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(m_base + fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(D) + ulong(fn);
    }

    frag_f32 cn[4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        cn[f] = frag_f32(0.0f);
    }

    uint buf = 0u;
    for (uint g = 0u; g < G; ++g) {
        const ulong koff = ulong(g) * 32ul;
        const uint4 wv0 = *reinterpret_cast<const device uint4*>(
            wrow0 + koff);
        const uint4 wv1 = *reinterpret_cast<const device uint4*>(
            wrow1 + koff);
        threadgroup uint4* dst =
            &sh_w_raw[buf * 384u + dec_row0 * 6u + dec_pair];
        dst[0] = wv0;
        dst[192] = wv1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint kcol = 16u * uint(j);
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + koff + ulong(kcol));
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }

            frag_bf16 b_lo[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + fn + kcol]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_lo[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[0], cn[1], a, b_lo[0], b_lo[1]);

            frag_bf16 b_hi[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint row = 32u + 16u * uint(f) + fm + 8u * uint(i);
                    const vec<bfloat16_t, 4> wv4 =
                        *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                            &sh_w[buf * 3072u + row * 48u + fn + kcol]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b_hi[f][4 * i + c] = wv4[c];
                    }
                }
            }
            mma(cn[2], cn[3], a, b_hi[0], b_hi[1]);
        }
        buf ^= 1u;
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = m_base + fm + 8u * uint(i);
        if (r < T) {
            const ulong base =
                ulong(r) * ulong(E) + ulong(e0) + ulong(fn);
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                float4 sv;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sv[c] = nax_sqrtsoftplus(cn[f][4 * i + c]);
                }
                *reinterpret_cast<device float4*>(
                    out_scores + base + ulong(16u * uint(f))) = sv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gate_scores_ssp_nax_e32_bf16: small-T K-split router projection + ssp
// ---------------------------------------------------------------------------
// Grid: (E/32, 1, 1), threadgroup: (S*32, 1, 1) = S simdgroups (S is a power
// of two, 1 <= S <= 8). Each CTA owns 32 expert rows and all T <= 16 tokens;
// the S simdgroups split the K/32 dimension and tree-reduce 16x32 FP32
// accumulators through an 8 KiB static threadgroup buffer. For E=384, T<=16,
// S=8 this launches 12 CTAs x 8 simdgroups = 96 useful simdgroups (vs 6 CTAs
// with only the first simdgroup useful in gate_scores_ssp_nax_bf16).
// Requires E % 32 == 0, D % 32 == 0, T <= 16, and S in {1, 2, 4, 8}.

kernel void gate_scores_ssp_nax_e32_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& E [[buffer(5)]],
    constant uint& S [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    threadgroup float tg_red[2048];
    const uint e0 = gid.x * 32u;
    if (e0 + 32u > E || T == 0u) return;
    const uint G = D >> 5;
    if (G == 0u) return;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    const device bfloat16_t* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint r = min(fm + 8u * uint(i), T - 1u);
        xrow[i] = x + ulong(r) * ulong(D) + fn;
    }
    const device bfloat16_t* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(e0 + 16u * uint(f) + fm + 8u * uint(i));
            wrow[f][i] = w + row * ulong(D) + fn;
        }
    }

    frag_f32 cn[2];
    cn[0] = frag_f32(0.0f);
    cn[1] = frag_f32(0.0f);
    const uint chunk = (G + S - 1u) / S;
    const uint g_start = sg * chunk;
    const uint g_end = min(G, g_start + chunk);
    for (uint g = g_start; g < g_end; ++g) {
        const ulong kbase = ulong(32u * g);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const ulong koff = kbase + ulong(16u * uint(j));
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv =
                    *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                        xrow[i] + koff);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = xv[c];
                }
            }
            frag_bf16 b[2];
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> wv =
                        *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                            wrow[f][i] + koff);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        b[f][4 * i + c] = wv[c];
                    }
                }
            }
            mma(cn[0], cn[1], a, b[0], b[1]);
        }
    }

    reduce_single(sg, S, lane, cn, tg_red);
    if (sg == 0u) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint r = fm + 8u * uint(i);
            if (r < T) {
                const ulong base =
                    ulong(r) * ulong(E) + ulong(e0) + ulong(fn);
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    float4 sv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sv[c] = nax_sqrtsoftplus(cn[f][4 * i + c]);
                    }
                    *reinterpret_cast<device float4*>(
                        out_scores + base + ulong(16u * uint(f))) = sv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_mla_attn_sink_packed_fp4_nax_h16 / local_attn_sink_bf16_nax_h16
// ---------------------------------------------------------------------------
// 16-head-per-threadgroup Metal 4 NAX MLA attention for D == 512.
// Grid: (H/16, T, 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each simdgroup owns a 128-dim slice of Q/O (d_off = sg * 128), so all 16
// heads in a threadgroup share the same KV row loads and FP4 dequantization
// (16x less KV bandwidth/dequant work than one head per threadgroup).
// KV blocks of 32 keys:
//   Q x K^T: 8 NAX 16x32x16 MMAs per simdgroup (128 dims) into partial scores
//            reduced across simdgroups in sh_s[4][16][32].
//   Softmax: 4 heads per simdgroup (lane = key slot), online max/denom/alpha,
//            P written as BF16 into sh_p[16][32].
//   P x V:   4 N-tiles of 32 dims per simdgroup; each tile stages 32 keys x
//            32 dims into sh_v[sg][32][40] (40-bf16 padded row stride to avoid
//            bank conflicts) and runs 2 NAX MMAs (one per 16-key half)
//            accumulating into O fragments. Packed FP4 KV rows are loaded once
//            per block during Q x K^T and cached in registers so P x V
//            dequantizes straight from registers with no second DRAM read.
// Static threadgroup memory: sh_s 8 KiB + sh_p 1 KiB + sh_v 10 KiB +
// sh_max/denom/alpha 192 B = 19.2 KiB (< 32 KiB limit).

inline void attn_nax_stage_local_tile(
    const device bfloat16_t* kv,
    uint j0,
    uint nb,
    uint base_dim,
    threadgroup uint4* sh_row4,
    uint lane)
{
    const uint key = lane;
    threadgroup uint4* dst = sh_row4 + key * 5u;
    if (key < nb) {
        const device bfloat16_t* src =
            kv + ulong(j0 + key) * 512ul + ulong(base_dim);
        const device uint4* s4 =
            reinterpret_cast<const device uint4*>(src);
        dst[0] = s4[0];
        dst[1] = s4[1];
        dst[2] = s4[2];
        dst[3] = s4[3];
    } else {
        dst[0] = uint4(0u, 0u, 0u, 0u);
        dst[1] = uint4(0u, 0u, 0u, 0u);
        dst[2] = uint4(0u, 0u, 0u, 0u);
        dst[3] = uint4(0u, 0u, 0u, 0u);
    }
}

inline void attn_nax_stage_local_row(
    const device bfloat16_t* kv,
    uint row,
    uint base_dim,
    threadgroup uint4* sh_row4,
    uint lane)
{
    threadgroup uint4* dst = sh_row4 + lane * 5u;
    const device bfloat16_t* src =
        kv + ulong(row) * 512ul + ulong(base_dim);
    const device uint4* s4 =
        reinterpret_cast<const device uint4*>(src);
    dst[0] = s4[0];
    dst[1] = s4[1];
    dst[2] = s4[2];
    dst[3] = s4[3];
}

inline void attn_nax_zero_local_row(
    threadgroup uint4* sh_row4,
    uint lane)
{
    threadgroup uint4* dst = sh_row4 + lane * 5u;
    dst[0] = uint4(0u, 0u, 0u, 0u);
    dst[1] = uint4(0u, 0u, 0u, 0u);
    dst[2] = uint4(0u, 0u, 0u, 0u);
    dst[3] = uint4(0u, 0u, 0u, 0u);
}

inline void attn_nax_decode_packed_tile(
    uint4 packed,
    uint sc_packed,
    threadgroup uint4* sh_row4,
    uint lane)
{
    using namespace bf_nax;
    threadgroup uint4* dst = sh_row4 + lane * 5u;
    const float mul0 =
        16384.0f * nax_e4m3_to_f32(uchar(sc_packed & 0xFFu));
    const float mul1 =
        16384.0f * nax_e4m3_to_f32(uchar((sc_packed >> 8) & 0xFFu));
    bfloat16_t tmp[32];
    nax_fp4_decode8_scaled(packed.x, mul0, tmp);
    nax_fp4_decode8_scaled(packed.y, mul0, tmp + 8);
    nax_fp4_decode8_scaled(packed.z, mul1, tmp + 16);
    nax_fp4_decode8_scaled(packed.w, mul1, tmp + 24);
    threadgroup bfloat16_t* dst_b =
        reinterpret_cast<threadgroup bfloat16_t*>(dst);
    #pragma unroll
    for (int c = 0; c < 32; ++c) {
        dst_b[c] = tmp[c];
    }
}

template <bool SPARSE, bool IS_TREE>
inline void attn_nax_block(
    const device bfloat16_t* kv_local,
    const device uchar* kv_comp,
    uint j0,
    uint nb,
    int key_idx,
    uint key_row,
    bool key_valid,
    uint sg,
    uint lane,
    uint fm,
    uint fn,
    uint d_off,
    thread bf_nax::frag_bf16 (&qf)[8],
    thread bf_nax::frag_f32 (&o_acc)[8],
    threadgroup float* sh_s,
    threadgroup bfloat16_t* sh_p,
    threadgroup uint4* sh_v4,
    threadgroup bfloat16_t* sh_v,
    threadgroup float* sh_max,
    threadgroup float* sh_denom,
    threadgroup float* sh_alpha,
    float scale)
{
    using namespace bf_nax;
    if (SPARSE) {
        const float valid_count =
            simd_sum(key_valid ? 1.0f : 0.0f);
        if (valid_count == 0.0f) {
            return;
        }
    }

    // ---- Q x K^T over this simdgroup's 128-dim slice ---------------------
    frag_f32 s0 = frag_f32(0.0f);
    frag_f32 s1 = frag_f32(0.0f);
    uint4 cached_fp4[4];
    uint cached_sc[4];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        cached_fp4[ci] = uint4(0u, 0u, 0u, 0u);
        cached_sc[ci] = 0u;
    }
    #pragma unroll
    for (uint nt = 0u; nt < 4u; ++nt) {
        const uint base_dim = d_off + nt * 32u;
        if (SPARSE) {
            uint4 pk = uint4(0u, 0u, 0u, 0u);
            uint sc = 0u;
            if (key_idx >= 0) {
                const device uchar* row =
                    kv_comp + ulong(uint(key_idx)) * 288ul;
                pk = *reinterpret_cast<const device uint4*>(
                    row + ulong(base_dim >> 1));
                const uint g = base_dim >> 4;
                const uchar2 sc2 =
                    *reinterpret_cast<const device uchar2*>(
                        row + 256ul + ulong(g));
                sc = uint(sc2.x) | (uint(sc2.y) << 8);
            }
            cached_fp4[nt] = pk;
            cached_sc[nt] = sc;
            attn_nax_decode_packed_tile(pk, sc, sh_v4, lane);
        } else if (IS_TREE) {
            if (key_valid) {
                attn_nax_stage_local_row(
                    kv_local, key_row, base_dim, sh_v4, lane);
            } else {
                attn_nax_zero_local_row(sh_v4, lane);
            }
        } else {
            attn_nax_stage_local_tile(
                kv_local, j0, nb, base_dim, sh_v4, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kfl = 0; kfl < 2; ++kfl) {
            const uint kf = nt * 2u + uint(kfl);
            const uint dbase = uint(kfl) * 16u + fn;
            frag_bf16 b0;
            frag_bf16 b1;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint krow0 = fm + 8u * uint(i);
                const uint krow1 = 16u + fm + 8u * uint(i);
                const vec<bfloat16_t, 4> v0 =
                    *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                        sh_v + krow0 * 40u + dbase);
                const vec<bfloat16_t, 4> v1 =
                    *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                        sh_v + krow1 * 40u + dbase);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    b0[4 * i + c] = v0[c];
                    b1[4 * i + c] = v1[c];
                }
            }
            mma(s0, s1, qf[kf], b0, b1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Publish partial scores [sg][head][key].
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint h = fm + 8u * uint(i);
        const uint sbase = (sg * 16u + h) * 32u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sh_s[sbase + fn + uint(c)] = s0[4 * i + c];
            sh_s[sbase + 16u + fn + uint(c)] = s1[4 * i + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Online softmax: 4 heads per simdgroup, lane = key slot ----------
    const uint hbase = sg * 4u;
    const bool valid =
        (SPARSE || IS_TREE) ? key_valid : (lane < nb);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint h = hbase + r;
        const float partial =
            sh_s[(0u * 16u + h) * 32u + lane] +
            sh_s[(1u * 16u + h) * 32u + lane] +
            sh_s[(2u * 16u + h) * 32u + lane] +
            sh_s[(3u * 16u + h) * 32u + lane];
        const float s = valid ? partial * scale : -INFINITY;
        const float block_max = simd_max(s);
        const float old_max = sh_max[h];
        const float old_denom = sh_denom[h];
        const float new_max = max(old_max, block_max);
        const float alpha = (old_denom > 0.0f)
            ? metal::fast::exp(old_max - new_max) : 0.0f;
        const float p = (valid && new_max > -INFINITY)
            ? metal::fast::exp(s - new_max) : 0.0f;
        const float block_sum = simd_sum(p);
        sh_p[h * 32u + lane] = bfloat16_t(p);
        if (lane == 0u) {
            sh_max[h] = new_max;
            sh_denom[h] = old_denom * alpha + block_sum;
            sh_alpha[h] = alpha;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Rescale O by alpha ---------------------------------------------
    const float alpha0 = sh_alpha[fm];
    const float alpha1 = sh_alpha[fm + 8u];
    #pragma unroll
    for (uint nt = 0u; nt < 4u; ++nt) {
        #pragma unroll
        for (uint hf = 0u; hf < 2u; ++hf) {
            frag_f32 acc = o_acc[nt * 2u + hf];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float asc = (i == 0) ? alpha0 : alpha1;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[4 * i + c] *= asc;
                }
            }
            o_acc[nt * 2u + hf] = acc;
        }
    }

    // ---- P x V over this simdgroup's 128-dim slice -----------------------
    #pragma unroll
    for (uint nt = 0u; nt < 4u; ++nt) {
        const uint base_dim = d_off + nt * 32u;
        if (SPARSE) {
            attn_nax_decode_packed_tile(
                cached_fp4[nt], cached_sc[nt], sh_v4, lane);
        } else if (IS_TREE) {
            if (key_valid) {
                attn_nax_stage_local_row(
                    kv_local, key_row, base_dim, sh_v4, lane);
            } else {
                attn_nax_zero_local_row(sh_v4, lane);
            }
        } else {
            attn_nax_stage_local_tile(
                kv_local, j0, nb, base_dim, sh_v4, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            frag_bf16 a;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> av =
                    *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(
                        sh_p + (fm + 8u * uint(i)) * 32u
                            + uint(kh) * 16u + fn);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[4 * i + c] = av[c];
                }
            }
            frag_bf16 b0;
            frag_bf16 b1;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint key = uint(kh) * 16u + fn + uint(c);
                    b0[4 * i + c] =
                        sh_v[key * 40u + fm + 8u * uint(i)];
                    b1[4 * i + c] =
                        sh_v[key * 40u + 16u + fm + 8u * uint(i)];
                }
            }
            mma(o_acc[nt * 2u + 0u], o_acc[nt * 2u + 1u], a, b0, b1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool SPARSE, bool IS_TREE>
inline void attn_nax_h16_impl(
    const device bfloat16_t* q,
    const device bfloat16_t* kv_local,
    const device uchar* kv_comp,
    const device int* ci,
    const device float* sink,
    device bfloat16_t* out,
    uint T,
    uint H,
    uint D,
    uint local_len,
    uint window_size,
    uint comp_len,
    uint topk,
    int q_start_pos,
    float scale,
    const device uint* tree_mask,
    const device int* tree_pos,
    uint kv_prefix_len,
    uint tree_len,
    int kv_prefix_start_pos,
    uint3 gid,
    uint lane,
    uint sg,
    threadgroup float* sh_s,
    threadgroup uint4* sh_p_raw,
    threadgroup uint4* sh_v_raw,
    threadgroup float* sh_max,
    threadgroup float* sh_denom,
    threadgroup float* sh_alpha)
{
    using namespace bf_nax;
    (void)T;
    (void)tree_mask;
    (void)tree_pos;
    (void)kv_prefix_len;
    (void)tree_len;
    (void)kv_prefix_start_pos;
    if (D != 512u) return;
    const uint head0 = gid.x * 16u;
    const uint t = gid.y;
    const int pos = q_start_pos + int(t);
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(local_len) - 1);

    // Tree visibility is shared by all 16 heads in this threadgroup (same
    // query node t): visible keys are the contiguous prefix range
    // [p_start, p_start + p_count) followed by visible ancestor tree rows in
    // ascending tree-node order, matching `local_attn_sink_tree_bf16` and
    // `sparse_mla_attn_tree_fp4` exactly.
    uint p_start = 0u;
    uint p_count = 0u;
    uint n_tree = 0u;
    uint vis_tree = 0u;
    uint vis_count = 0u;
    if (IS_TREE) {
        const int qpos = tree_pos[t];
        const int min_pos = qpos - int(window_size) + 1;
        const int prefix_last = SPARSE
            ? (int(kv_prefix_len) - 1)
            : (min(int(kv_prefix_len), int(local_len)) - 1);
        const int p_start_i = max(0, min_pos - kv_prefix_start_pos);
        const int p_end_i =
            min(prefix_last, qpos - kv_prefix_start_pos);
        if (p_end_i >= p_start_i) {
            p_start = uint(p_start_i);
            p_count = uint(p_end_i - p_start_i + 1);
        }
        if (SPARSE) {
            n_tree = min(tree_len, 32u);
        } else if (local_len > kv_prefix_len) {
            n_tree = min(min(local_len - kv_prefix_len, T), 32u);
        }
        const uint tmask = tree_mask[t];
        uint n_vis_tree = 0u;
        for (uint j = 0u; j < n_tree; ++j) {
            if (((tmask >> j) & 1u) != 0u
                && tree_pos[j] >= min_pos) {
                vis_tree |= (1u << j);
                ++n_vis_tree;
            }
        }
        vis_count = p_count + n_vis_tree;
    }

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint d_off = sg * 128u;

    threadgroup bfloat16_t* sh_p =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_p_raw);
    threadgroup bfloat16_t* sh_v_all =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_v_raw);
    threadgroup bfloat16_t* sh_v = sh_v_all + sg * (32u * 40u);
    threadgroup uint4* sh_v4 = sh_v_raw + sg * (32u * 5u);

    const uint tid = sg * 32u + lane;
    if (tid < 16u) {
        sh_max[tid] = -INFINITY;
        sh_denom[tid] = 0.0f;
        sh_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    frag_bf16 qf[8];
    const ulong q_base = (ulong(t) * ulong(H) + ulong(head0)) * 512ul;
    #pragma unroll
    for (int kf = 0; kf < 8; ++kf) {
        const uint dim = d_off + uint(kf) * 16u + fn;
        const vec<bfloat16_t, 4> qv0 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                q + q_base + ulong(fm) * 512ul + ulong(dim));
        const vec<bfloat16_t, 4> qv1 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                q + q_base + ulong(fm + 8u) * 512ul + ulong(dim));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            qf[kf][c] = qv0[c];
            qf[kf][4 + c] = qv1[c];
        }
    }

    frag_f32 o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o_acc[i] = frag_f32(0.0f);
    }

    if (IS_TREE) {
        for (uint r0 = 0u; r0 < vis_count; r0 += 32u) {
            const uint rank = r0 + lane;
            const bool key_valid = rank < vis_count;
            uint key_row = 0u;
            if (key_valid) {
                if (rank < p_count) {
                    key_row = p_start + rank;
                } else {
                    uint need = rank - p_count;
                    uint j = 0u;
                    for (; j < n_tree; ++j) {
                        if (((vis_tree >> j) & 1u) != 0u) {
                            if (need == 0u) {
                                break;
                            }
                            --need;
                        }
                    }
                    key_row = kv_prefix_len + j;
                }
            }
            const uint nb = min(32u, vis_count - r0);
            attn_nax_block<false, true>(
                kv_local, kv_comp, 0u, nb, -1, key_row, key_valid,
                sg, lane, fm, fn, d_off,
                qf, o_acc, sh_s, sh_p, sh_v4, sh_v,
                sh_max, sh_denom, sh_alpha, scale);
        }
    } else if (j_start <= j_end) {
        for (int jb = j_start; jb <= j_end; jb += 32) {
            const uint j0 = uint(jb);
            const uint nb = min(32u, uint(j_end - jb + 1));
            attn_nax_block<false, false>(
                kv_local, kv_comp, j0, nb, -1, 0u, lane < nb,
                sg, lane, fm, fn, d_off,
                qf, o_acc, sh_s, sh_p, sh_v4, sh_v,
                sh_max, sh_denom, sh_alpha, scale);
        }
    }
    if (SPARSE && comp_len > 0u && topk > 0u) {
        const device int* crow = ci + ulong(t) * ulong(topk);
        for (uint s0 = 0u; s0 < topk; s0 += 32u) {
            const uint s = s0 + lane;
            const int idx = (s < topk) ? crow[s] : -1;
            const bool valid = (idx >= 0) && (uint(idx) < comp_len);
            attn_nax_block<true, false>(
                kv_local, kv_comp, 0u, 0u, valid ? idx : -1, 0u, valid,
                sg, lane, fm, fn, d_off,
                qf, o_acc, sh_s, sh_p, sh_v4, sh_v,
                sh_max, sh_denom, sh_alpha, scale);
        }
    }

    // Fold sink[h] into the online softmax denominator and write BF16 out.
    const ulong out_base = (ulong(t) * ulong(H) + ulong(head0)) * 512ul;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint h = fm + 8u * uint(i);
        const float sink_v = sink[head0 + h];
        const float maxv = sh_max[h];
        const float denom = sh_denom[h];
        const float total_max =
            (denom > 0.0f) ? max(sink_v, maxv) : sink_v;
        const float corr = (denom > 0.0f)
            ? metal::fast::exp(maxv - total_max) : 0.0f;
        const float total_denom =
            metal::fast::exp(sink_v - total_max) + denom * corr;
        const float inv = 1.0f / total_denom;
        #pragma unroll
        for (uint nt = 0u; nt < 4u; ++nt) {
            const ulong dim0 = ulong(d_off + nt * 32u + fn);
            vec<bfloat16_t, 4> o0;
            vec<bfloat16_t, 4> o1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                o0[c] = bfloat16_t(
                    o_acc[nt * 2u + 0u][4 * i + c] * corr * inv);
                o1[c] = bfloat16_t(
                    o_acc[nt * 2u + 1u][4 * i + c] * corr * inv);
            }
            const ulong row = out_base + ulong(h) * 512ul;
            *reinterpret_cast<device vec<bfloat16_t, 4>*>(
                out + row + dim0) = o0;
            *reinterpret_cast<device vec<bfloat16_t, 4>*>(
                out + row + dim0 + 16ul) = o1;
        }
    }
}

kernel void sparse_mla_attn_sink_packed_fp4_nax_h16(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_s[4 * 16 * 32];
    threadgroup uint4 sh_p_raw[16 * 32 / 8];
    threadgroup uint4 sh_v_raw[4 * 32 * 5];
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_alpha[16];
    attn_nax_h16_impl<true, false>(
        q, kv_local, kv_comp, ci, sink, out,
        T, H, D, local_len, window_size, comp_len, topk,
        q_start_pos, scale,
        reinterpret_cast<const device uint*>(sink),
        reinterpret_cast<const device int*>(sink),
        0u, 0u, 0,
        gid, lane, sg,
        sh_s, sh_p_raw, sh_v_raw, sh_max, sh_denom, sh_alpha);
}

kernel void local_attn_sink_bf16_nax_h16(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_s[4 * 16 * 32];
    threadgroup uint4 sh_p_raw[16 * 32 / 8];
    threadgroup uint4 sh_v_raw[4 * 32 * 5];
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_alpha[16];
    attn_nax_h16_impl<false, false>(
        q,
        kv,
        reinterpret_cast<const device uchar*>(kv),
        reinterpret_cast<const device int*>(sink),
        sink,
        out,
        T, H, D, kv_len, window_size, 0u, 0u,
        q_start_pos, scale,
        reinterpret_cast<const device uint*>(sink),
        reinterpret_cast<const device int*>(sink),
        0u, 0u, 0,
        gid, lane, sg,
        sh_s, sh_p_raw, sh_v_raw, sh_max, sh_denom, sh_alpha);
}

kernel void sparse_mla_attn_tree_fp4_nax_h16(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_s[4 * 16 * 32];
    threadgroup uint4 sh_p_raw[16 * 32 / 8];
    threadgroup uint4 sh_v_raw[4 * 32 * 5];
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_alpha[16];
    attn_nax_h16_impl<true, true>(
        q, kv_local, kv_comp, ci, sink, out,
        T, H, D, local_len, window_size, comp_len, topk,
        q_start_pos, scale,
        tree_mask, tree_pos, raw_prefix_len, tree_len,
        kv_prefix_start_pos,
        gid, lane, sg,
        sh_s, sh_p_raw, sh_v_raw, sh_max, sh_denom, sh_alpha);
}

kernel void local_attn_sink_tree_bf16_nax_h16(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_s[4 * 16 * 32];
    threadgroup uint4 sh_p_raw[16 * 32 / 8];
    threadgroup uint4 sh_v_raw[4 * 32 * 5];
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_alpha[16];
    attn_nax_h16_impl<false, true>(
        q,
        kv,
        reinterpret_cast<const device uchar*>(kv),
        reinterpret_cast<const device int*>(sink),
        sink,
        out,
        T, H, D, kv_len, window_size, 0u, 0u,
        q_start_pos, scale,
        tree_mask, tree_pos, kv_prefix_len, 0u,
        kv_prefix_start_pos,
        gid, lane, sg,
        sh_s, sh_p_raw, sh_v_raw, sh_max, sh_denom, sh_alpha);
}

// ---------------------------------------------------------------------------
// Split-K FlashDecoding for sparse_mla_attn_sink_packed_fp4_nax_h16
// ---------------------------------------------------------------------------
// Pass 1 partitions (local_blocks + sparse_blocks) evenly across split_k
// threadgroups along gid.z so small decode/verify batches saturate all 80 M5
// Ultra cores. Writes unnormalized FP32 O partials [split_k, T, H, 512] and
// per-split (max, denom) in lse_partials [split_k, T, H].
// Grid: (H/16, T, split_k), threadgroup: (128, 1, 1).

kernel void sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16(
    const device bfloat16_t* q [[buffer(0)]],
    const device bfloat16_t* kv_local [[buffer(1)]],
    const device uchar* kv_comp [[buffer(2)]],
    const device int* ci [[buffer(3)]],
    device float* o_partials [[buffer(4)]],
    device float2* lse_partials [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& local_len [[buffer(9)]],
    constant uint& window_size [[buffer(10)]],
    constant uint& comp_len [[buffer(11)]],
    constant uint& topk [[buffer(12)]],
    constant int& q_start_pos [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    constant uint& split_k [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    if (D != 512u || split_k == 0u) return;
    const uint head0 = gid.x * 16u;
    const uint t = gid.y;
    const uint split_id = gid.z;
    if (t >= T || split_id >= split_k || head0 >= H) return;

    const int pos = q_start_pos + int(t);
    const int j_start = max(0, pos - int(window_size) + 1);
    const int j_end = min(pos, int(local_len) - 1);
    const uint local_blocks = (j_start <= j_end)
        ? ((uint(j_end - j_start) >> 5) + 1u)
        : 0u;
    const uint sparse_blocks = (comp_len > 0u && topk > 0u)
        ? ((topk + 31u) >> 5)
        : 0u;
    const uint total_blocks = local_blocks + sparse_blocks;
    const uint blocks_per_split = (total_blocks + split_k - 1u) / split_k;
    const uint b_begin = split_id * blocks_per_split;
    const uint b_end = min(total_blocks, b_begin + blocks_per_split);

    const uint tid = sg * 32u + lane;
    const ulong lse_base =
        (ulong(split_id) * ulong(T) + ulong(t)) * ulong(H) + ulong(head0);
    if (b_begin >= b_end) {
        if (tid < 16u) {
            lse_partials[lse_base + ulong(tid)] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup float sh_s[4 * 16 * 32];
    threadgroup uint4 sh_p_raw[16 * 32 / 8];
    threadgroup uint4 sh_v_raw[4 * 32 * 5];
    threadgroup float sh_max[16];
    threadgroup float sh_denom[16];
    threadgroup float sh_alpha[16];

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);
    const uint d_off = sg * 128u;

    threadgroup bfloat16_t* sh_p =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_p_raw);
    threadgroup bfloat16_t* sh_v_all =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_v_raw);
    threadgroup bfloat16_t* sh_v = sh_v_all + sg * (32u * 40u);
    threadgroup uint4* sh_v4 = sh_v_raw + sg * (32u * 5u);

    if (tid < 16u) {
        sh_max[tid] = -INFINITY;
        sh_denom[tid] = 0.0f;
        sh_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    frag_bf16 qf[8];
    const ulong q_base = (ulong(t) * ulong(H) + ulong(head0)) * 512ul;
    #pragma unroll
    for (int kf = 0; kf < 8; ++kf) {
        const uint dim = d_off + uint(kf) * 16u + fn;
        const vec<bfloat16_t, 4> qv0 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                q + q_base + ulong(fm) * 512ul + ulong(dim));
        const vec<bfloat16_t, 4> qv1 =
            *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
                q + q_base + ulong(fm + 8u) * 512ul + ulong(dim));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            qf[kf][c] = qv0[c];
            qf[kf][4 + c] = qv1[c];
        }
    }

    frag_f32 o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        o_acc[i] = frag_f32(0.0f);
    }

    const device int* crow = ci + ulong(t) * ulong(topk);
    for (uint b = b_begin; b < b_end; ++b) {
        if (b < local_blocks) {
            const int jb = j_start + int(b << 5);
            const uint j0 = uint(jb);
            const uint nb = min(32u, uint(j_end - jb + 1));
            attn_nax_block<false, false>(
                kv_local, kv_comp, j0, nb, -1, 0u, lane < nb,
                sg, lane, fm, fn, d_off,
                qf, o_acc, sh_s, sh_p, sh_v4, sh_v,
                sh_max, sh_denom, sh_alpha, scale);
        } else {
            const uint s0 = (b - local_blocks) << 5;
            const uint s = s0 + lane;
            const int idx = (s < topk) ? crow[s] : -1;
            const bool valid = (idx >= 0) && (uint(idx) < comp_len);
            attn_nax_block<true, false>(
                kv_local, kv_comp, 0u, 0u, valid ? idx : -1, 0u, valid,
                sg, lane, fm, fn, d_off,
                qf, o_acc, sh_s, sh_p, sh_v4, sh_v,
                sh_max, sh_denom, sh_alpha, scale);
        }
    }

    if (tid < 16u) {
        lse_partials[lse_base + ulong(tid)] =
            float2(sh_max[tid], sh_denom[tid]);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint h = fm + 8u * uint(i);
        if (sh_denom[h] <= 0.0f) continue;
        const ulong row = (lse_base + ulong(h)) * 512ul;
        #pragma unroll
        for (uint nt = 0u; nt < 4u; ++nt) {
            const ulong dim0 = ulong(d_off + nt * 32u + fn);
            vec<float, 4> ov0;
            vec<float, 4> ov1;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                ov0[c] = o_acc[nt * 2u + 0u][4 * i + c];
                ov1[c] = o_acc[nt * 2u + 1u][4 * i + c];
            }
            *reinterpret_cast<device vec<float, 4>*>(
                o_partials + row + dim0) = ov0;
            *reinterpret_cast<device vec<float, 4>*>(
                o_partials + row + dim0 + 16ul) = ov1;
        }
    }
}

// Pass 2: exact FP32 online-softmax merge over split_k partials + attn_sink,
// fused with inverse RoPE and FP8 gs32 act_quant directly in registers.
// Grid: (ceil(H * (D / 32) / 4), T, 1), threadgroup: (128, 1, 1).
kernel void sparse_mla_flash_reduce_rope_aq_bf16(
    const device float* o_partials [[buffer(0)]],
    const device float2* lse_partials [[buffer(1)]],
    const device float* sink [[buffer(2)]],
    const device float* cos_t [[buffer(3)]],
    const device float* sin_t [[buffer(4)]],
    device bfloat16_t* out [[buffer(5)]],
    device bfloat16_t* out_q [[buffer(6)]],
    constant uint& T [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& D [[buffer(9)]],
    constant uint& RD [[buffer(10)]],
    constant uint& split_k [[buffer(11)]],
    constant uint& write_plain_out [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint groups = D >> 5;
    const uint hg = gid.x * 4u + sg;
    const uint t = gid.y;
    if (hg >= H * groups || t >= T || D != 512u) return;
    const uint h = hg / groups;
    const uint g = hg - h * groups;
    const uint d = g * 32u + lane;
    const ulong th = ulong(t) * ulong(H) + ulong(h);
    const ulong stride = ulong(T) * ulong(H);
    const float sink_v = sink[h];

    float total_max = sink_v;
    for (uint sp = 0u; sp < split_k; ++sp) {
        const float2 lse = lse_partials[ulong(sp) * stride + th];
        if (lse.y > 0.0f) {
            total_max = max(total_max, lse.x);
        }
    }
    float total_denom = metal::fast::exp(sink_v - total_max);
    float o_sum = 0.0f;
    for (uint sp = 0u; sp < split_k; ++sp) {
        const float2 lse = lse_partials[ulong(sp) * stride + th];
        if (lse.y > 0.0f) {
            const float c = metal::fast::exp(lse.x - total_max);
            total_denom += lse.y * c;
            o_sum +=
                o_partials[(ulong(sp) * stride + th) * 512ul + ulong(d)] * c;
        }
    }
    const float inv = 1.0f / total_denom;
    const bfloat16_t o_bf16 = bfloat16_t(o_sum * inv);
    const ulong out_idx = th * ulong(D) + ulong(d);
    if (write_plain_out != 0u) {
        out[out_idx] = o_bf16;
    }

    float v = float(o_bf16);
    const float partner = simd_shuffle_xor(v, 1u);
    if (D >= RD && RD > 0u && d >= D - RD) {
        const uint pair_start = d & ~1u;
        const uint p = pair_start >> 1;
        const uint rp = p - ((D - RD) >> 1);
        const ulong pidx = ulong(t) * ulong(RD >> 1) + ulong(rp);
        const float cs = cos_t[pidx];
        const float sn = -sin_t[pidx];
        const float a = ((d & 1u) == 0u) ? v : partner;
        const float b = ((d & 1u) == 0u) ? partner : v;
        const float vr = ((d & 1u) == 0u)
            ? (a * cs - b * sn)
            : (a * sn + b * cs);
        v = float(bfloat16_t(vr));
    }
    const float qv = bf_nax::act_quant_group32(v);
    out_q[out_idx] = bfloat16_t(qv);
}
