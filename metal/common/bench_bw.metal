// Phase 0 microbenchmarks for Burger Factory (Apple Silicon / M5 Ultra).
//
// Two kernels live here:
//   1. stream_read_f4  -- pure streaming DRAM read bandwidth probe.
//   2. bf16_mma_gemm   -- BF16 x BF16 -> FP32 tiled GEMM using
//                         simdgroup_matrix<bfloat, 8, 8> MMA instructions.
//
// Both kernels are intentionally standalone (no other project headers) so the
// CLI can compile this file directly with `device.compile_library(...)`.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Streaming read bandwidth
// ---------------------------------------------------------------------------
//
// Reads `n_vec` float4 elements (16 * n_vec bytes) with coalesced 4x-unrolled
// grid-stride loads. The result is reduced per-threadgroup with simd_sum and
// written to `partial_out[tgid]` so the loads cannot be dead-code eliminated.
//
// Index math uses `ulong` (64-bit) so 1 GiB (67,108,864 float4) and larger
// buffers never overflow 32-bit byte offsets.

constant constexpr uint STREAM_TG_SIZE = 256u;
constant constexpr uint STREAM_UNROLL = 4u;
constant constexpr uint STREAM_SIMD_WIDTH = 32u;

kernel void stream_read_f4(
    const device float4* src [[buffer(0)]],
    device float* partial_out [[buffer(1)]],
    constant ulong& n_vec [[buffer(2)]],
    constant uint& n_groups [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const ulong n = n_vec;
    const ulong tg = ulong(tg_size);
    // Each threadgroup owns a contiguous 4 * tg_size float4 block (16 KiB for
    // 256 threads) per grid-stride iteration. Keeping the four unrolled loads
    // inside one block avoids power-of-two multi-MiB strides that can cause
    // DRAM channel/bank camping on M5 Ultra, while every load instruction is
    // still fully coalesced across the warp.
    const ulong block_stride = ulong(n_groups) * tg * ulong(STREAM_UNROLL);
    ulong base = ulong(tgid) * tg * ulong(STREAM_UNROLL);

    float acc = 0.0f;

    for (; base + tg * ulong(STREAM_UNROLL) <= n; base += block_stride) {
        const ulong i0 = base + ulong(tid);
        const float4 v0 = src[i0];
        const float4 v1 = src[i0 + tg];
        const float4 v2 = src[i0 + 2ul * tg];
        const float4 v3 = src[i0 + 3ul * tg];
        acc += (v0.x + v0.y + v0.z + v0.w);
        acc += (v1.x + v1.y + v1.z + v1.w);
        acc += (v2.x + v2.y + v2.z + v2.w);
        acc += (v3.x + v3.y + v3.z + v3.w);
    }
    for (ulong i = base + ulong(tid); i < n; i += tg) {
        const float4 v = src[i];
        acc += (v.x + v.y + v.z + v.w);
    }

    // Reduce within each SIMD group, then across SIMD groups in the
    // threadgroup. One float per threadgroup is written to partial_out.
    const float simd_total = simd_sum(acc);
    threadgroup float partials[32];
    const uint lane = tid % STREAM_SIMD_WIDTH;
    const uint sg = tid / STREAM_SIMD_WIDTH;
    const uint n_sg = (tg_size + STREAM_SIMD_WIDTH - 1u) / STREAM_SIMD_WIDTH;
    if (lane == 0u) {
        partials[sg] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) {
            total += partials[i];
        }
        partial_out[tgid] = total;
    }
}

// ---------------------------------------------------------------------------
// 2. BF16 x BF16 -> FP32 simdgroup MMA GEMM
// ---------------------------------------------------------------------------
//
// Computes C[M, N] = A[M, K] @ B[N, K]^T with:
//   A row-major [M, K] bfloat16
//   B row-major [N, K] bfloat16
//   C row-major [M, N] float32
//
// Tiling:
//   threadgroup tile = 32 x 32 outputs, K tile = 64
//   128 threads = 4 SIMD groups arranged 2x2
//   each SIMD group computes 16 x 16 outputs (2x2 grid of 8x8 MMA tiles)
//
// Staging:
//   sA[32][72] bfloat  (rows = M tile, cols = K tile, +8 pad)
//   sB[32][72] bfloat  (rows = N tile, cols = K tile, +8 pad)
//   sC[32][36] float   (rows = M tile, cols = N tile, +4 pad)
//
// B is staged in its native [N, K] row-major layout and loaded with
// simdgroup_load(..., transpose=true), which yields a [K, N] fragment for the
// MMA. This avoids any explicit transpose during the global -> threadgroup copy.
// Out-of-range M/N/K elements are zero-padded in threadgroup memory, so the
// kernel is correct for arbitrary positive M, N, K (including M = 16 and
// non-multiples of the 32x32 tile).

constant constexpr uint MMA_BM = 32u;
constant constexpr uint MMA_BN = 32u;
constant constexpr uint MMA_BK = 64u;
constant constexpr uint MMA_PAD = 8u;
constant constexpr uint MMA_SA_STRIDE = MMA_BK + MMA_PAD; // 72 bfloat16
constant constexpr uint MMA_SB_STRIDE = MMA_BK + MMA_PAD; // 72 bfloat16
constant constexpr uint MMA_SC_STRIDE = MMA_BN + 4u;      // 36 float
constant constexpr uint MMA_THREADS = 128u;
constant constexpr uint MMA_CHUNKS_PER_ROW = MMA_BK / 8u; // 8 chunks of 8 bf16

kernel void bf16_mma_gemm(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    (void)lane;
    const uint m0 = gid.y * MMA_BM;
    const uint n0 = gid.x * MMA_BN;
    const uint sg_row = (sg >> 1) * 16u;
    const uint sg_col = (sg & 1u) * 16u;

    // uint4-backed threadgroup storage guarantees 16-byte alignment for both
    // the vectorized staging copies and simdgroup_load/store.
    //   sA: 32 * 72 * 2 = 4608 bytes = 288 uint4
    //   sB: 32 * 72 * 2 = 4608 bytes = 288 uint4
    //   sC: 32 * 36 * 4 = 4608 bytes = 288 uint4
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

    for (uint k0 = 0u; k0 < K; k0 += MMA_BK) {
        const bool full_k = (k0 + MMA_BK <= K);

        // ---- Stage A tile: sA[r][c] = A[m0 + r][k0 + c] ----
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * MMA_THREADS;
            const uint r = chunk / MMA_CHUNKS_PER_ROW;
            const uint c8 = (chunk % MMA_CHUNKS_PER_ROW) * 8u;
            const uint gr = m0 + r;
            if (gr < M) {
                if (full_k && k_vec_aligned) {
                    const device uint4* srcp = reinterpret_cast<const device uint4*>(
                        A + ulong(gr) * ulong(K) + ulong(k0) + ulong(c8));
                    *reinterpret_cast<threadgroup uint4*>(
                        sA + r * MMA_SA_STRIDE + c8) = *srcp;
                } else {
#pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sA[r * MMA_SA_STRIDE + c8 + t] =
                            (gk < K) ? A[ulong(gr) * ulong(K) + ulong(gk)]
                                     : bfloat(0.0f);
                    }
                }
            } else {
#pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sA[r * MMA_SA_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }

        // ---- Stage B tile: sB[r][c] = B[n0 + r][k0 + c] ----
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint chunk = tid + it * MMA_THREADS;
            const uint r = chunk / MMA_CHUNKS_PER_ROW;
            const uint c8 = (chunk % MMA_CHUNKS_PER_ROW) * 8u;
            const uint gr = n0 + r;
            if (gr < N) {
                if (full_k && k_vec_aligned) {
                    const device uint4* srcp = reinterpret_cast<const device uint4*>(
                        B + ulong(gr) * ulong(K) + ulong(k0) + ulong(c8));
                    *reinterpret_cast<threadgroup uint4*>(
                        sB + r * MMA_SB_STRIDE + c8) = *srcp;
                } else {
#pragma unroll
                    for (uint t = 0u; t < 8u; ++t) {
                        const uint gk = k0 + c8 + t;
                        sB[r * MMA_SB_STRIDE + c8 + t] =
                            (gk < K) ? B[ulong(gr) * ulong(K) + ulong(gk)]
                                     : bfloat(0.0f);
                    }
                }
            } else {
#pragma unroll
                for (uint t = 0u; t < 8u; ++t) {
                    sB[r * MMA_SB_STRIDE + c8 + t] = bfloat(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- K-tile MMA: C_tile += A_tile[32 x 64] @ B_tile[32 x 64]^T ----
#pragma unroll
        for (uint kk = 0u; kk < MMA_BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_row + 0u) * MMA_SA_STRIDE + kk,
                           MMA_SA_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a1, sA + (sg_row + 8u) * MMA_SA_STRIDE + kk,
                           MMA_SA_STRIDE, ulong2(0, 0), false);
            // sB is row-major [N, K]; transpose=true yields the [K, N] fragment.
            simdgroup_load(b0, sB + (sg_col + 0u) * MMA_SB_STRIDE + kk,
                           MMA_SB_STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_col + 8u) * MMA_SB_STRIDE + kk,
                           MMA_SB_STRIDE, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- Store accumulators into sC (row-major 32 x 36) ----
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(
                acc[i][j],
                sC + (sg_row + uint(i) * 8u) * MMA_SC_STRIDE +
                    (sg_col + uint(j) * 8u),
                MMA_SC_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Write valid C elements to device memory ----
#pragma unroll
    for (uint it = 0u; it < 8u; ++it) { // 32*32 / 128 = 8 outputs/thread
        const uint idx = tid + it * MMA_THREADS;
        const uint r = idx / MMA_BN;
        const uint c = idx % MMA_BN;
        const uint gr = m0 + r;
        const uint gc = n0 + c;
        if (gr < M && gc < N) {
            C[ulong(gr) * ulong(N) + ulong(gc)] = sC[r * MMA_SC_STRIDE + c];
        }
    }
}
