// DeepSeek-V4.1-Flash MLA-DSA sparse indexer scores on Metal 4 NAX
// (MetalPerformancePrimitives matmul2d 16x32x16).
//
// Standalone Metal 4 shader: compiled with `device.compile_library_metal4`
// (MTLLanguageVersion4_0) so it can include MetalPerformancePrimitives.
// Semantics are identical to `sparse_indexer_scores_bf16` and
// `sparse_indexer_scores_candidates_bf16` in `mla_dsa.metal`:
//
//   score[t, m] = sum_h weights[t, h] * max(0, dot(q[t, h, :], k[m, :]))
//   visible     = (q_start_pos + t >= 0) ? (q_start_pos + t + 1) / ratio : 0
//   scores[t, m] = (m < visible) ? score[t, m] : -INFINITY
//
// D == 128 and H % 16 == 0 are required. Four simdgroups (128 threads) split
// the H heads into 16-head groups; each group runs eight 16x32x16 NAX MMAs
// against a cooperatively staged 32-key BF16 tile in threadgroup memory and
// reduces the weighted ReLU dots in registers with simd_shuffle_xor.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using bfloat16_t = bfloat;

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

// Sum the lane value across the 8 fm lanes that share the same fn column
// group. For get_coord(lane), fn depends on lane bits 0 and 3 while fm spans
// bits 1, 2 and 4, so XOR masks 2, 4 and 16 form a full butterfly over fm
// while leaving fn fixed.
inline float reduce_fm(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 16u);
    return v;
}

// Exact E2M1 FP4 nibble -> F32 value (bit 3 = sign, bits 2..0 = magnitude).
inline float fp4_nibble_to_f32(uint nib) {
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

// Every E2M1 value times an E8M0 power-of-two scale is exactly representable
// in BF16, so the lower 16 bits of the exact F32 result are always zero.
inline uint fp4_value_to_bf16_bits(uint nib, float scale) {
    return as_type<uint>(fp4_nibble_to_f32(nib) * scale) >> 16;
}

inline uint fp4_byte_to_bf16_pair(uint byte, float scale) {
    const uint lo = fp4_value_to_bf16_bits(byte & 15u, scale);
    const uint hi = fp4_value_to_bf16_bits((byte >> 4) & 15u, scale);
    return lo | (hi << 16);
}

// Unpack 8 dims (one 16-byte BF16 chunk = 4 packed FP4 bytes + 1 E8M0 scale)
// of packed index-key row `row` (68 B/row at D == 128) into 8 BF16 values.
inline uint4 unpack_fp4_8d(
    const device uchar* k_packed,
    uint row,
    uint chunk)
{
    const ulong row_bytes = 68ul;
    const device uchar* krow = k_packed + ulong(row) * row_bytes;
    const device uchar* nb = krow + ulong(chunk) * 4ul;
    const float scale =
        as_type<float>(uint(krow[64u + (chunk >> 2)]) << 23);
    return uint4(
        fp4_byte_to_bf16_pair(uint(nb[0]), scale),
        fp4_byte_to_bf16_pair(uint(nb[1]), scale),
        fp4_byte_to_bf16_pair(uint(nb[2]), scale),
        fp4_byte_to_bf16_pair(uint(nb[3]), scale));
}

// Run the 16-head NAX dot + weighted ReLU accumulation for one query token
// against the 32-key BF16 tile `sh_k` (stride 136 bf16 = 272 B, 16-byte
// aligned rows). `acc0` covers keys 0..15 and `acc1` covers keys 16..31 before
// the cross-lane fm reduction.
inline void indexer_accumulate_32_keys(
    const device bfloat16_t* q_idx,
    const device float* weights,
    threadgroup bfloat16_t* sh_k,
    uint t,
    uint H,
    uint sg,
    uint fm,
    uint fn,
    thread float (&acc0)[4],
    thread float (&acc1)[4])
{
    using namespace bf_nax;
    const device bfloat16_t* qrow0 =
        q_idx + (ulong(t) * ulong(H) + ulong(fm)) * 128ul + ulong(fn);
    const device bfloat16_t* qrow1 =
        q_idx + (ulong(t) * ulong(H) + ulong(fm + 8u)) * 128ul + ulong(fn);
    threadgroup bfloat16_t* krow0 = sh_k + fm * 136u + fn;
    threadgroup bfloat16_t* krow1 = sh_k + (fm + 8u) * 136u + fn;
    threadgroup bfloat16_t* krow2 = sh_k + (16u + fm) * 136u + fn;
    threadgroup bfloat16_t* krow3 = sh_k + (16u + fm + 8u) * 136u + fn;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }

    for (uint hb = sg * 16u; hb < H; hb += 64u) {
        frag_f32 cn0 = frag_f32(0.0f);
        frag_f32 cn1 = frag_f32(0.0f);
        const device bfloat16_t* qh0 = qrow0 + ulong(hb) * 128ul;
        const device bfloat16_t* qh1 = qrow1 + ulong(hb) * 128ul;
        for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
            frag_bf16 a;
            frag_bf16 b0;
            frag_bf16 b1;
            const vec<bfloat16_t, 4> qv0 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qh0 + d0);
            const vec<bfloat16_t, 4> qv1 =
                *reinterpret_cast<const device vec<bfloat16_t, 4>*>(qh1 + d0);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                a[c] = qv0[c];
                a[4 + c] = qv1[c];
            }
            const vec<bfloat16_t, 4> k00 =
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(krow0 + d0);
            const vec<bfloat16_t, 4> k01 =
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(krow1 + d0);
            const vec<bfloat16_t, 4> k10 =
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(krow2 + d0);
            const vec<bfloat16_t, 4> k11 =
                *reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(krow3 + d0);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                b0[c] = k00[c];
                b0[4 + c] = k01[c];
                b1[c] = k10[c];
                b1[4 + c] = k11[c];
            }
            mma(cn0, cn1, a, b0, b1);
        }
        const ulong w_base = ulong(t) * ulong(H) + ulong(hb + fm);
        const float w0 = weights[w_base];
        const float w1 = weights[w_base + 8ul];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc0[c] = fma(w0, max(cn0[c], 0.0f), acc0[c]);
            acc0[c] = fma(w1, max(cn0[4 + c], 0.0f), acc0[c]);
            acc1[c] = fma(w0, max(cn1[c], 0.0f), acc1[c]);
            acc1[c] = fma(w1, max(cn1[4 + c], 0.0f), acc1[c]);
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc0[c] = reduce_fm(acc0[c]);
        acc1[c] = reduce_fm(acc1[c]);
    }
}

} // namespace bf_nax

// ---------------------------------------------------------------------------
// sparse_indexer_scores_nax_bf16
// ---------------------------------------------------------------------------
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_idx: BF16 [M, D];
// scores: F32 [T, M]. Requires D == 128, H % 16 == 0.
// Grid: (ceil(M/64), ceil(T/4), 1), threadgroup: (128, 1, 1) = 4 simdgroups.
// Each threadgroup processes up to 4 query tokens x 64 keys in two 32-key
// passes. The 32-key BF16 tile (8.5 KiB) is staged once and reused across all
// query tokens in the threadgroup; each simdgroup handles 16 heads per
// 64-head group and reduces weighted ReLU dots in registers.
// Static threadgroup memory: sh_k 8,704 B + sh_sg 2,048 B = 10,752 B.

kernel void sparse_indexer_scores_nax_bf16(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    if (D != 128u || H == 0u || (H & 15u) != 0u) return;

    const uint m_base = gid.x * 64u;
    if (m_base >= M) return;
    const uint t_base = gid.y * 4u;
    if (t_base >= T) return;
    const uint t_count = min(4u, T - t_base);
    const uint tid = sg * 32u + lane;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    const int r = ratio == 0u ? 1 : int(ratio);
    const int last_pos = q_start_pos + int(t_base + t_count - 1u);
    const int max_vis = last_pos >= 0 ? (last_pos + 1) / r : 0;

    threadgroup uint4 sh_k_raw[32 * 17];
    threadgroup bfloat16_t* sh_k =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_k_raw);
    threadgroup float sh_sg[4 * 4 * 32];

    if (int(m_base) >= max_vis) {
        for (uint idx = tid; idx < t_count * 64u; idx += 128u) {
            const uint dt = idx >> 6;
            const uint m = m_base + (idx & 63u);
            if (m < M) {
                scores[ulong(t_base + dt) * ulong(M) + ulong(m)] = -INFINITY;
            }
        }
        return;
    }

    for (uint k_pass = 0u; k_pass < 2u; ++k_pass) {
        const uint m_pass = m_base + k_pass * 32u;
        if (m_pass >= M) break;
        if (int(m_pass) >= max_vis) {
            for (uint idx = tid; idx < t_count * 32u; idx += 128u) {
                const uint dt = idx >> 5;
                const uint m = m_pass + (idx & 31u);
                if (m < M) {
                    scores[ulong(t_base + dt) * ulong(M) + ulong(m)] =
                        -INFINITY;
                }
            }
            continue;
        }

        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint row = idx >> 4;
            const uint chunk = idx & 15u;
            const uint m = m_pass + row;
            uint4 v = uint4(0u, 0u, 0u, 0u);
            if (m < M) {
                const device uint4* src =
                    reinterpret_cast<const device uint4*>(
                        k_idx + ulong(m) * 128ul + ulong(chunk * 8u));
                v = *src;
            }
            sh_k_raw[row * 17u + chunk] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < t_count; ++dt) {
            const uint t = t_base + dt;
            const int pos = q_start_pos + int(t);
            const int visible = pos >= 0 ? (pos + 1) / r : 0;
            if (int(m_pass) >= visible) {
                if (tid < 32u) {
                    const uint m = m_pass + tid;
                    if (m < M) {
                        scores[ulong(t) * ulong(M) + ulong(m)] = -INFINITY;
                    }
                }
                continue;
            }

            float acc0[4];
            float acc1[4];
            indexer_accumulate_32_keys(
                q_idx, weights, sh_k, t, H, sg, fm, fn, acc0, acc1);

            if (fm == 0u) {
                const uint slot = (dt * 4u + sg) * 32u;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sh_sg[slot + fn + uint(c)] = acc0[c];
                    sh_sg[slot + 16u + fn + uint(c)] = acc1[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float total = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    total += sh_sg[(dt * 4u + s) * 32u + lane];
                }
                const uint m = m_pass + lane;
                if (m < M) {
                    scores[ulong(t) * ulong(M) + ulong(m)] =
                        int(m) < visible ? total : -INFINITY;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_candidates_nax_bf16
// ---------------------------------------------------------------------------
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_idx: BF16 [M, D];
// blocks: int32 [T, block_cols]; scores: F32 [T, block_cols*block_size].
// Requires D == 128, H % 16 == 0.
// Grid: (ceil(W/32), T, 1), threadgroup: (128, 1, 1) = 4 simdgroups,
// where W = block_cols * block_size.
// Each threadgroup gathers 32 candidate key rows for one query token (mapping
// candidate slot p through blocks[t, p / block_size] to key row
// block * block_size + p % block_size), zero-filling invalid, out-of-range or
// causally masked candidates, then runs eight NAX 16x32x16 MMAs across the
// four simdgroups (16 heads each) and reduces in registers.
// Static threadgroup memory: sh_k 8,704 B + sh_sg 512 B = 9,216 B.

kernel void sparse_indexer_scores_candidates_nax_bf16(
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
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    if (D != 128u || H == 0u || (H & 15u) != 0u || block_size == 0u) return;
    const uint t = gid.y;
    if (t >= T) return;
    const uint W = block_cols * block_size;
    const uint c_base = gid.x * 32u;
    if (c_base >= W) return;

    const uint tid = sg * 32u + lane;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(W);
    const device int* brow = blocks + ulong(t) * ulong(block_cols);

    threadgroup uint4 sh_k_raw[32 * 17];
    threadgroup bfloat16_t* sh_k =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_k_raw);
    threadgroup float sh_sg[4 * 32];

    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint row = idx >> 4;
        const uint chunk = idx & 15u;
        const uint p = c_base + row;
        uint4 v = uint4(0u, 0u, 0u, 0u);
        if (p < W) {
            const uint bi = p / block_size;
            const int blk = brow[bi];
            if (blk >= 0) {
                const int key_row =
                    blk * int(block_size) + int(p % block_size);
                if (key_row >= 0 && uint(key_row) < M && key_row < visible) {
                    const device uint4* src =
                        reinterpret_cast<const device uint4*>(
                            k_idx + ulong(uint(key_row)) * 128ul
                                + ulong(chunk * 8u));
                    v = *src;
                }
            }
        }
        sh_k_raw[row * 17u + chunk] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[4];
    float acc1[4];
    indexer_accumulate_32_keys(
        q_idx, weights, sh_k, t, H, sg, fm, fn, acc0, acc1);

    if (fm == 0u) {
        const uint slot = sg * 32u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sh_sg[slot + fn + uint(c)] = acc0[c];
            sh_sg[slot + 16u + fn + uint(c)] = acc1[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            total += sh_sg[s * 32u + lane];
        }
        const uint p = c_base + lane;
        if (p < W) {
            bool valid = false;
            const uint bi = p / block_size;
            const int blk = brow[bi];
            if (blk >= 0) {
                const int key_row =
                    blk * int(block_size) + int(p % block_size);
                valid = key_row >= 0 && uint(key_row) < M
                    && key_row < visible;
            }
            scores[score_row + ulong(p)] = valid ? total : -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_nax_fp4
// ---------------------------------------------------------------------------
// Packed-FP4 gs32 E8M0 twin of `sparse_indexer_scores_nax_bf16`.
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_packed: packed rows
// [M, D/2 + D/32] (68 B/row at D == 128); scores: F32 [T, M].
// Each 32-key tile row is unpacked into exact BF16 values in threadgroup
// memory before the NAX matmul2d tensor ops, matching the BF16 kernel
// bit-for-bit.
kernel void sparse_indexer_scores_nax_fp4(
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
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    if (D != 128u || H == 0u || (H & 15u) != 0u) return;

    const uint m_base = gid.x * 64u;
    if (m_base >= M) return;
    const uint t_base = gid.y * 4u;
    if (t_base >= T) return;
    const uint t_count = min(4u, T - t_base);
    const uint tid = sg * 32u + lane;

    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    const int r = ratio == 0u ? 1 : int(ratio);
    const int last_pos = q_start_pos + int(t_base + t_count - 1u);
    const int max_vis = last_pos >= 0 ? (last_pos + 1) / r : 0;

    threadgroup uint4 sh_k_raw[32 * 17];
    threadgroup bfloat16_t* sh_k =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_k_raw);
    threadgroup float sh_sg[4 * 4 * 32];

    if (int(m_base) >= max_vis) {
        for (uint idx = tid; idx < t_count * 64u; idx += 128u) {
            const uint dt = idx >> 6;
            const uint m = m_base + (idx & 63u);
            if (m < M) {
                scores[ulong(t_base + dt) * ulong(M) + ulong(m)] = -INFINITY;
            }
        }
        return;
    }

    for (uint k_pass = 0u; k_pass < 2u; ++k_pass) {
        const uint m_pass = m_base + k_pass * 32u;
        if (m_pass >= M) break;
        if (int(m_pass) >= max_vis) {
            for (uint idx = tid; idx < t_count * 32u; idx += 128u) {
                const uint dt = idx >> 5;
                const uint m = m_pass + (idx & 31u);
                if (m < M) {
                    scores[ulong(t_base + dt) * ulong(M) + ulong(m)] =
                        -INFINITY;
                }
            }
            continue;
        }

        for (uint idx = tid; idx < 512u; idx += 128u) {
            const uint row = idx >> 4;
            const uint chunk = idx & 15u;
            const uint m = m_pass + row;
            uint4 v = uint4(0u, 0u, 0u, 0u);
            if (m < M) {
                v = unpack_fp4_8d(k_packed, m, chunk);
            }
            sh_k_raw[row * 17u + chunk] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < t_count; ++dt) {
            const uint t = t_base + dt;
            const int pos = q_start_pos + int(t);
            const int visible = pos >= 0 ? (pos + 1) / r : 0;
            if (int(m_pass) >= visible) {
                if (tid < 32u) {
                    const uint m = m_pass + tid;
                    if (m < M) {
                        scores[ulong(t) * ulong(M) + ulong(m)] = -INFINITY;
                    }
                }
                continue;
            }

            float acc0[4];
            float acc1[4];
            indexer_accumulate_32_keys(
                q_idx, weights, sh_k, t, H, sg, fm, fn, acc0, acc1);

            if (fm == 0u) {
                const uint slot = (dt * 4u + sg) * 32u;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sh_sg[slot + fn + uint(c)] = acc0[c];
                    sh_sg[slot + 16u + fn + uint(c)] = acc1[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float total = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    total += sh_sg[(dt * 4u + s) * 32u + lane];
                }
                const uint m = m_pass + lane;
                if (m < M) {
                    scores[ulong(t) * ulong(M) + ulong(m)] =
                        int(m) < visible ? total : -INFINITY;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sparse_indexer_scores_candidates_nax_fp4
// ---------------------------------------------------------------------------
// Packed-FP4 gs32 E8M0 twin of
// `sparse_indexer_scores_candidates_nax_bf16`.
// q_idx: BF16 [T, H, D]; weights: F32 [T, H]; k_packed: packed rows
// [M, D/2 + D/32]; blocks: int32 [T, block_cols];
// scores: F32 [T, block_cols*block_size].
kernel void sparse_indexer_scores_candidates_nax_fp4(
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
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    using namespace bf_nax;
    if (D != 128u || H == 0u || (H & 15u) != 0u || block_size == 0u) return;
    const uint t = gid.y;
    if (t >= T) return;
    const uint W = block_cols * block_size;
    const uint c_base = gid.x * 32u;
    if (c_base >= W) return;

    const uint tid = sg * 32u + lane;
    const short2 coord = get_coord(lane);
    const uint fm = uint(coord.y);
    const uint fn = uint(coord.x);

    const int r = ratio == 0u ? 1 : int(ratio);
    const int pos = q_start_pos + int(t);
    const int visible = pos >= 0 ? (pos + 1) / r : 0;
    const ulong score_row = ulong(t) * ulong(W);
    const device int* brow = blocks + ulong(t) * ulong(block_cols);

    threadgroup uint4 sh_k_raw[32 * 17];
    threadgroup bfloat16_t* sh_k =
        reinterpret_cast<threadgroup bfloat16_t*>(sh_k_raw);
    threadgroup float sh_sg[4 * 32];

    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint row = idx >> 4;
        const uint chunk = idx & 15u;
        const uint p = c_base + row;
        uint4 v = uint4(0u, 0u, 0u, 0u);
        if (p < W) {
            const uint bi = p / block_size;
            const int blk = brow[bi];
            if (blk >= 0) {
                const int key_row =
                    blk * int(block_size) + int(p % block_size);
                if (key_row >= 0 && uint(key_row) < M && key_row < visible) {
                    v = unpack_fp4_8d(k_packed, uint(key_row), chunk);
                }
            }
        }
        sh_k_raw[row * 17u + chunk] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[4];
    float acc1[4];
    indexer_accumulate_32_keys(
        q_idx, weights, sh_k, t, H, sg, fm, fn, acc0, acc1);

    if (fm == 0u) {
        const uint slot = sg * 32u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sh_sg[slot + fn + uint(c)] = acc0[c];
            sh_sg[slot + 16u + fn + uint(c)] = acc1[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            total += sh_sg[s * 32u + lane];
        }
        const uint p = c_base + lane;
        if (p < W) {
            bool valid = false;
            const uint bi = p / block_size;
            const int blk = brow[bi];
            if (blk >= 0) {
                const int key_row =
                    blk * int(block_size) + int(p % block_size);
                valid = key_row >= 0 && uint(key_row) < M
                    && key_row < visible;
            }
            scores[score_row + ulong(p)] = valid ? total : -INFINITY;
        }
    }
}
