// DeepSeek-V4.1-Flash exact GPU-side stochastic sampling / top-K nucleus
// extraction kernels.
//
// Standalone standard MSL (only <metal_stdlib>) so it compiles on every Apple
// Silicon GPU via `device.compile_library(src, true)`.
//
// Kernels:
//   markov_head_add_f32            - fused Markov head + base logits (FP32)
//   markov_head_add_stage1_max_f32 - fused Markov head + sampling stage 1 max
//   sample_topk_nucleus_f32        - single-TG exact top-512 nucleus sampling
//   extract_target_topk_nucleus_f32 - single-TG exact top-1024 extraction +
//                                    CPU-fallback exactness flag
//   v41_sampling_stage1_max_f32    - multi-TG scaled max + scratch clear
//   v41_sampling_stage2_sum_hist_f32 - multi-TG exp sum + Delta histogram +
//                                    direct bin<160 candidate collection
//   v41_sampling_resolve_f32       - fast-path check / bcut/before/overflow
//                                    resolution + indirect dispatch args
//   v41_sampling_slow_fallback_f32 - single-TG (1024 threads) fused radix
//                                    refine + staging
//   v41_sampling_refine_scan_f32   - 11+11+10-bit radix cutoff-bin scan
//   v41_sampling_refine_analyze_f32 - radix digit state update + hist clear
//   v41_sampling_stage3_count_f32  - multi-TG per-chunk candidate counting
//   v41_sampling_stage3_write_f32  - deterministic token-ID-ordered staging
//   sample_topk_nucleus_finalize_f32 - single-TG sort + nucleus sampling
//   extract_target_topk_nucleus_finalize_f32 - single-TG sort + extraction

#include <metal_stdlib>

using namespace metal;
using bfloat16_t = bfloat;

constant constexpr uint V41_SAMPLE_Q_K = 512u;
constant constexpr uint V41_SAMPLE_P_N = 1024u;
constant constexpr uint V41_SAMPLE_STAGE = 1024u;
// Bins 0..510 hold delta in [0, 31.9375); bin 511 is the overflow / -INF
// bin and is intentionally never accumulated into the histogram (it is
// inferred as vocab_size - sum(bins 0..510)).
constant constexpr uint V41_SAMPLE_HIST_BINS = 511u;
// Direct candidate collection and the fast-path exp sum only cover bins
// 0..159 (delta < 10.0, exp(-10.0) = 4.539993e-5). Tokens outside this range
// cannot survive a top_p/min_p cutoff unless the row falls back to the slow
// path, which still has the full 511-bin histogram above.
constant constexpr uint V41_SAMPLE_FAST_BINS = 160u;
constant constexpr uint V41_SAMPLE_REDUCE_TGS = 64u;
constant constexpr uint V41_SAMPLE_STAGE1_STRIDE = 1024u;
constant constexpr uint V41_SAMPLE_TG_THREADS = 256u;
constant constexpr uint V41_SAMPLE_SLOW_THREADS = 1024u;
constant constexpr uint V41_SAMPLE_SLOW_SIMDGROUPS =
    V41_SAMPLE_SLOW_THREADS / 32u;
constant constexpr uint V41_SAMPLE_REFINE_BINS = 2048u;
constant constexpr uint V41_SAMPLE_SCAN_STRIDE =
    V41_SAMPLE_REDUCE_TGS * V41_SAMPLE_TG_THREADS;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

inline bool v41_sampling_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool v41_sampling_is_pos_inf(float x) {
    return as_type<uint>(x) == 0x7F800000u;
}

// Temperature scaling: non-finite logits (NaN / +/-Inf) map to -INFINITY so
// they never contribute probability mass. Any finite product that overflows
// is also treated as -INFINITY to keep downstream max/sum math NaN-free.
inline float v41_sampling_scale(float raw, float inv_temp) {
    if (!v41_sampling_is_finite(raw)) {
        return -INFINITY;
    }
    const float s = raw * inv_temp;
    return v41_sampling_is_finite(s) ? s : -INFINITY;
}

// Histogram bin over delta = global_max - scaled. 512 bins of width 0.0625
// cover delta in [0, 31.9375); bin 511 is the overflow bin (>= 31.9375 and
// -INFINITY).
inline uint v41_sampling_bin(float global_max, float scaled) {
    if (!(scaled > -INFINITY)) {
        return 511u;
    }
    const float delta = global_max - scaled;
    if (!(delta >= 0.0f)) {
        return 511u;
    }
    if (delta >= 31.9375f) {
        return 511u;
    }
    int ib = int(floor(delta * 16.0f));
    if (ib < 0) ib = 0;
    if (ib > 511) ib = 511;
    return uint(ib);
}

// Monotonic sortable uint key: larger scaled value => larger key. +0/-0 are
// normalized so equal-value ties follow v41_sampling_better; -INFINITY maps to
// the smallest key. Scaled values are finite or -INFINITY (never NaN).
inline uint v41_sampling_sort_key(float scaled) {
    const float x = (scaled == 0.0f) ? 0.0f : scaled;
    const uint b = as_type<uint>(x);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// Descending order by scaled value, ties broken by LOWER token id.
inline bool v41_sampling_better(float av, uint ai, float bv, uint bi) {
    return (av > bv) || (av == bv && ai < bi);
}

// Exact BF16 -> FP32 unpacking of 8 contiguous BF16 values.
inline void v41_sampling_load_bf16x8(
    const device bfloat16_t* p, thread float* out)
{
    const uint4 v = *reinterpret_cast<const device uint4*>(p);
    const uint w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = as_type<float>((w[i] & 0xFFFFu) << 16);
        out[2 * i + 1] = as_type<float>(w[i] & 0xFFFF0000u);
    }
}

// Stage 2 per-token bookkeeping: full 511-bin histogram for the slow fallback,
// exp sums, and direct candidate collection for every token whose scaled logit
// lies within 10.0 of `global_max` (bin < 160). The first V41_SAMPLE_STAGE
// such tokens claim a staging slot with one relaxed global atomic; the counter
// is capped at V41_SAMPLE_STAGE + 1 so flat/high-temperature rows (all tokens
// in bin < 160) never generate unbounded atomic traffic. Arrival order is
// irrelevant because finalize's bitonic sort imposes a total order on (scaled
// value, token id).
inline void v41_sampling_stage2_consume(
    const uint v,
    const float s,
    const float global_max,
    const bool topk_denom,
    const uint row,
    thread float& local_sum,
    thread float& local_sum_fast,
    threadgroup atomic_uint* tg_hist,
    device atomic_uint* row_fast_count,
    device float* row_cand_val,
    device uint* row_cand_id)
{
    const uint bin = v41_sampling_bin(global_max, s);
    const bool in_range = (bin < V41_SAMPLE_HIST_BINS);
    const bool in_fast = (bin < V41_SAMPLE_FAST_BINS);
    if (in_range) {
        atomic_fetch_add_explicit(
            &tg_hist[bin], 1u, memory_order_relaxed);
    }
    if (!topk_denom && s > -INFINITY) {
        const float e = metal::precise::exp(s - global_max);
        local_sum += e;
        if (in_fast) local_sum_fast += e;
    }
    if (in_fast) {
        device atomic_uint* cnt = row_fast_count + row;
        const uint cur =
            atomic_load_explicit(cnt, memory_order_relaxed);
        if (cur <= V41_SAMPLE_STAGE) {
            const uint slot = atomic_fetch_add_explicit(
                cnt, 1u, memory_order_relaxed);
            if (slot < V41_SAMPLE_STAGE) {
                const ulong cand_idx =
                    ulong(row) * ulong(V41_SAMPLE_STAGE) + ulong(slot);
                row_cand_val[cand_idx] = s;
                row_cand_id[cand_idx] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// markov_head_add_f32:
//   out_logits[v] = base_logits[v] + dot(markov_embed[0..rank],
//                                        markov_head[v, 0..rank])
// Grid: (ceil(vocab_size / 128), 1, 1), threadgroup (1024, 1, 1) = 32
// simdgroups x 4 rows. NaNs map to -INFINITY.
// ---------------------------------------------------------------------------

kernel void markov_head_add_f32(
    const device bfloat16_t* markov_embed [[buffer(0)]],
    const device bfloat16_t* markov_head [[buffer(1)]],
    const device float* base_logits [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant uint& rank [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = gid.x * 128u + sg * 4u;
    const device bfloat16_t* wrow[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = min(r0 + r, vocab_size - 1u);
        wrow[r] = markov_head + ulong(row) * ulong(rank);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((rank & 7u) == 0u) {
        // Every row stride `rank * 2` bytes is a multiple of 16 bytes, so
        // `wrow[r] + k` is guaranteed 16-byte aligned for `uint4` vector loads.
        for (uint k = lane * 8u; k + 8u <= rank; k += 256u) {
            float xv[8];
            v41_sampling_load_bf16x8(markov_embed + k, xv);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float wv[8];
                v41_sampling_load_bf16x8(wrow[r] + k, wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[r] = fma(xv[j], wv[j], acc[r]);
                }
            }
        }
    } else {
        for (uint k = lane; k < rank; k += 32u) {
            const float xv = float(markov_embed[k]);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                acc[r] = fma(xv, float(wrow[r][k]), acc[r]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float dot = simd_sum(acc[r]);
        if (lane == 0u) {
            const uint row = r0 + r;
            if (row < vocab_size) {
                const float raw = dot + base_logits[row];
                const bool is_nan =
                    (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
                out_logits[row] = is_nan ? -INFINITY : raw;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// markov_head_add_stage1_max_f32:
//   Fused markov_head_add_f32 + v41_sampling_stage1_max_f32 for a single
//   vocabulary row. Computes out_logits[v] with the exact same
//   simdgroup-collaborative BF16 dot product as markov_head_add_f32, clears
//   the per-row histogram / counters for tg == 0, and simultaneously reduces
//   the temperature-scaled max and +INF overflow flag across 64 TGs.
// Grid: (V41_SAMPLE_REDUCE_TGS, 1, 1), threadgroup (256, 1, 1) = 8
// simdgroups x 4 rows, striding by 64 * 8 * 4 = 2048 rows per iteration.
// ---------------------------------------------------------------------------

kernel void markov_head_add_stage1_max_f32(
    const device bfloat16_t* markov_embed [[buffer(0)]],
    const device bfloat16_t* markov_head [[buffer(1)]],
    const device float* base_logits [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant uint& rank [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    device float* tg_max [[buffer(7)]],
    device float* tg_pos_inf [[buffer(8)]],
    device atomic_uint* row_hist [[buffer(9)]],
    device atomic_uint* row_counters [[buffer(10)]],
    device atomic_uint* row_fast_count [[buffer(11)]],
    constant uint& num_tgs [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_max[32];
    threadgroup float sh_pi[32];

    const uint tg = gid.x;
    if (tg == 0u) {
        if (tid < V41_SAMPLE_HIST_BINS) {
            atomic_store_explicit(
                &row_hist[tid], 0u, memory_order_relaxed);
        }
        if (tid < 2u) {
            atomic_store_explicit(
                &row_counters[tid], 0u, memory_order_relaxed);
        }
        if (tid == 0u) {
            atomic_store_explicit(
                &row_fast_count[0], 0u, memory_order_relaxed);
        }
    }

    float local_max = -INFINITY;
    uint local_pos_inf = 0u;

    const uint gsg = tg * 32u + sg;
    const uint stride = num_tgs * 128u;
    for (uint base = gsg * 4u; base < vocab_size; base += stride) {
        const device bfloat16_t* wrow[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = min(base + r, vocab_size - 1u);
            wrow[r] = markov_head + ulong(row) * ulong(rank);
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if ((rank & 7u) == 0u) {
            for (uint k = lane * 8u; k + 8u <= rank; k += 256u) {
                float xv[8];
                v41_sampling_load_bf16x8(markov_embed + k, xv);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    float wv[8];
                    v41_sampling_load_bf16x8(wrow[r] + k, wv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[r] = fma(xv[j], wv[j], acc[r]);
                    }
                }
            }
        } else {
            for (uint k = lane; k < rank; k += 32u) {
                const float xv = float(markov_embed[k]);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] = fma(xv, float(wrow[r][k]), acc[r]);
                }
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float dot = simd_sum(acc[r]);
            if (lane == 0u) {
                const uint row = base + r;
                if (row < vocab_size) {
                    const float raw = dot + base_logits[row];
                    const bool is_nan =
                        (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
                    const float val = is_nan ? -INFINITY : raw;
                    out_logits[row] = val;
                    if (v41_sampling_is_pos_inf(val) ||
                        (v41_sampling_is_finite(val) &&
                         v41_sampling_is_pos_inf(val * inv_temp))) {
                        local_pos_inf = 1u;
                    }
                    const float s = v41_sampling_scale(val, inv_temp);
                    if (s > local_max) local_max = s;
                }
            }
        }
    }

    if (lane == 0u) {
        sh_max[sg] = local_max;
        sh_pi[sg] = (local_pos_inf != 0u) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float m = simd_max(sh_max[tid]);
        float p = simd_max(sh_pi[tid]);
        if (tid == 0u) {
            tg_max[tg] = m;
            tg_pos_inf[tg] = p;
        }
    }
}

// ---------------------------------------------------------------------------
// sample_topk_nucleus_f32: exact single-row top-512 nucleus sampling for
// single-command-buffer GPU DSpark stochastic drafting.
//
// Fallback single-TG kernel. Grid: (1, 1, 1), threadgroup (1024, 1, 1).
// Three sweeps over vocab_size:
//   1. exact global_max of temperature-scaled logits
//   2. exact global_sum_exp + 511-bin Delta histogram (bin 511 skipped)
//   3. exact collection of the top-512 candidates into threadgroup staging
//      (all tokens with bin < b_cut, strictly < 512, are NEVER dropped) and
//      bitonic sort of the 1024-entry staging array
// Then top_k -> softmax (over top-k when top_k <= 512) -> top_p -> min_p ->
// renormalize -> deterministic CDF sample using uniforms[uniform_idx].
// ---------------------------------------------------------------------------

kernel void sample_topk_nucleus_f32(
    const device float* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    device uint* out_q_ids [[buffer(2)]],
    device float* out_q_probs [[buffer(3)]],
    device uint* out_q_len [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant uint& out_token_slot [[buffer(6)]],
    constant uint& out_q_row [[buffer(7)]],
    constant float& inv_temp [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    constant float& top_p [[buffer(10)]],
    constant float& min_p [[buffer(11)]],
    const device float* uniforms [[buffer(12)]],
    constant uint& uniform_idx [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[V41_SAMPLE_HIST_BINS];
    threadgroup float cand_val[1024];
    threadgroup uint cand_id[1024];
    threadgroup float tg_probs[512];
    threadgroup float tg_red[32];
    threadgroup atomic_uint tg_counters[2]; // 0 = bin < b_cut, 1 = bin == b_cut
    threadgroup uint sh_bcut;
    threadgroup uint sh_before;
    threadgroup uint sh_kept;

    const uint K = V41_SAMPLE_Q_K;
    const uint STAGE = V41_SAMPLE_STAGE;
    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= K);

    // Sweep 1: global max of scaled logits.
    float local_max = -INFINITY;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float s = v41_sampling_scale(logits[v], inv_temp);
        if (s > local_max) local_max = s;
    }
    local_max = simd_max(local_max);
    if (lane == 0u) tg_red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = simd_max(tg_red[lane]);

    if (!v41_sampling_is_finite(global_max)) {
        // All logits non-finite: deterministic fallback to token 0, prob 1.
        if (tid == 0u) {
            out_tokens[out_token_slot] = 0u;
            out_q_len[out_q_row] = 1u;
            const ulong base = ulong(out_q_row) * ulong(K);
            out_q_ids[base] = 0u;
            out_q_probs[base] = 1.0f;
        }
        if (tid > 0u && tid < K) {
            const ulong base = ulong(out_q_row) * ulong(K);
            out_q_ids[base + tid] = 0u;
            out_q_probs[base + tid] = 0.0f;
        }
        return;
    }

    // Initialize histogram, atomic counters, and candidate staging sentinels.
    if (tid < V41_SAMPLE_HIST_BINS) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_counters[1], 0u, memory_order_relaxed);
    }
    cand_val[tid] = -INFINITY;
    cand_id[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sweep 2: global sum(exp) and 511-bin Delta histogram. When top_k
    // supplies the softmax denominator (top_k <= K), skip the dead exp sum.
    float local_sum = 0.0f;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float s = v41_sampling_scale(logits[v], inv_temp);
        if (!topk_denom && s > -INFINITY) {
            local_sum += metal::precise::exp(s - global_max);
        }
        const uint bin = v41_sampling_bin(global_max, s);
        // Never touch an atomic for the overflow bin: ~99% of a peaked
        // vocabulary maps to bin 511. Its count is inferred at bcut time.
        if (bin < V41_SAMPLE_HIST_BINS) {
            atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
        }
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) tg_red[sg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_sum_exp = simd_sum(tg_red[lane]);

    if (tid == 0u) {
        uint acc = 0u;
        uint bcut = 511u;
        uint before = 0u;
        for (uint b = 0u; b < V41_SAMPLE_HIST_BINS; ++b) {
            const uint c =
                atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
            if (acc + c >= K) {
                bcut = b;
                before = acc;
                break;
            }
            acc += c;
        }
        if (bcut == 511u) {
            before = acc;
        }
        sh_bcut = bcut;
        sh_before = before;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sweep 3: collect all bin < b_cut (strictly < K tokens) and bin == b_cut
    // up to staging capacity.
    const uint bcut = sh_bcut;
    const uint before = sh_before;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float s = v41_sampling_scale(logits[v], inv_temp);
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < bcut) {
            const uint slot = atomic_fetch_add_explicit(
                &tg_counters[0], 1u, memory_order_relaxed);
            if (slot < STAGE) {
                cand_val[slot] = s;
                cand_id[slot] = v;
            }
        } else if (bin == bcut) {
            const uint cap = (before < STAGE) ? (STAGE - before) : 0u;
            const uint cur = atomic_load_explicit(
                &tg_counters[1], memory_order_relaxed);
            if (cur < cap) {
                const uint idx = atomic_fetch_add_explicit(
                    &tg_counters[1], 1u, memory_order_relaxed);
                const uint slot = before + idx;
                if (slot < STAGE) {
                    cand_val[slot] = s;
                    cand_id[slot] = v;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of 1024 (val, id) pairs descending by val, ties by lower id.
    for (uint k = 2u; k <= STAGE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < STAGE / 2u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = cand_val[i0];
                const float v1 = cand_val[i1];
                const uint id0 = cand_id[i0];
                const uint id1 = cand_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    cand_val[i0] = v1;
                    cand_val[i1] = v0;
                    cand_id[i0] = id1;
                    cand_id[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint keep_n = min(K, vocab_size);

    // Unnormalized exp for the top K sorted entries.
    if (tid < K) {
        float e = 0.0f;
        if (tid < keep_n && cand_val[tid] > -INFINITY) {
            e = metal::precise::exp(cand_val[tid] - global_max);
        }
        tg_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        // Top-k is applied BEFORE softmax: the denominator is the top-k sum
        // when top_k <= K (matching bf-engine sampling.rs).
        float denom = global_sum_exp;
        if (topk_denom) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += tg_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < K; ++j) {
            tg_probs[j] = (j < keep_n && denom_ok)
                ? (tg_probs[j] / denom)
                : 0.0f;
        }

        // Top-k mask.
        if (top_k > 0u) {
            for (uint j = 0u; j < K; ++j) {
                if (j >= top_k) tg_probs[j] = 0.0f;
            }
        }

        // Top-p (nucleus) mask: keep j == 0 || cum_before[j] < top_p.
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < K; ++j) {
                float p = tg_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                tg_probs[j] = p;
                cum += p;
            }
        }

        // Min-p mask relative to the maximum remaining probability.
        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = tg_probs[0] * min_p;
            for (uint j = 0u; j < K; ++j) {
                if (tg_probs[j] < cutoff) tg_probs[j] = 0.0f;
            }
        }

        // Surviving positive probs are a prefix of the sorted entries.
        uint kept = 0u;
        float sum = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            const float p = tg_probs[j];
            if (p > 0.0f) {
                sum += p;
                kept = j + 1u;
            } else {
                tg_probs[j] = 0.0f;
            }
        }

        uint sampled_token = 0u;
        if (!(sum > 0.0f) || !v41_sampling_is_finite(sum)) {
            for (uint j = 0u; j < K; ++j) tg_probs[j] = 0.0f;
            tg_probs[0] = 1.0f;
            kept = 1u;
            sampled_token = cand_id[0];
        } else {
            const float inv_sum = 1.0f / sum;
            for (uint j = 0u; j < K; ++j) {
                tg_probs[j] = (j < kept) ? (tg_probs[j] * inv_sum) : 0.0f;
            }
            const float u = uniforms[uniform_idx];
            float cdf = 0.0f;
            uint picked = kept - 1u;
            for (uint j = 0u; j < kept; ++j) {
                cdf += tg_probs[j];
                if (u < cdf) {
                    picked = j;
                    break;
                }
            }
            sampled_token = cand_id[picked];
        }

        out_tokens[out_token_slot] = sampled_token;
        out_q_len[out_q_row] = kept;
        sh_kept = kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        const uint kept = sh_kept;
        const ulong base = ulong(out_q_row) * ulong(K);
        if (tid < kept) {
            out_q_ids[base + tid] = cand_id[tid];
            out_q_probs[base + tid] = tg_probs[tid];
        } else {
            out_q_ids[base + tid] = 0u;
            out_q_probs[base + tid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// extract_target_topk_nucleus_f32: exact per-row top-1024 nucleus extraction
// for GPU target verification and single-row decode.
//
// Fallback single-TG-per-row kernel. Grid: (T, 1, 1), threadgroup (1024, 1, 1).
// Same 3-sweep 511-bin histogram +
// 1024-entry bitonic sort per row, taking the top N = min(1024, vocab_size).
// out_exact[row] is 1 only when the filtered distribution is guaranteed exact
// inside the top-1024 (fully staged cutoff bin or support strictly above a
// truncated cutoff bin, plus a support-confinement guarantee), otherwise 0 to
// request CPU full-vocab fallback.
// ---------------------------------------------------------------------------

kernel void extract_target_topk_nucleus_f32(
    const device float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_probs [[buffer(2)]],
    device uint* out_len [[buffer(3)]],
    device uint* out_exact [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& vocab_size [[buffer(6)]],
    constant float& inv_temp [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant float& top_p [[buffer(9)]],
    constant float& min_p [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[V41_SAMPLE_HIST_BINS];
    threadgroup float cand_val[1024];
    threadgroup uint cand_id[1024];
    threadgroup float tg_probs[1024];
    threadgroup float tg_red[32];
    threadgroup float tg_pos_inf[32];
    threadgroup atomic_uint tg_counters[2]; // 0 = bin < b_cut, 1 = bin == b_cut
    threadgroup uint sh_bcut;
    threadgroup uint sh_before;
    threadgroup uint sh_count_cut;
    threadgroup uint sh_kept;
    threadgroup uint sh_boundary_ambiguous;
    threadgroup uint sh_supported;

    const uint N = V41_SAMPLE_P_N;
    const uint STAGE = V41_SAMPLE_STAGE;
    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= N);

    const uint row = gid.x;
    if (row >= T) return;
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);
    const ulong out_base = ulong(row) * ulong(N);

    // Sweep 1: global max of scaled logits.
    float local_max = -INFINITY;
    bool local_pos_inf = false;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float raw = row_logits[v];
        if (v41_sampling_is_pos_inf(raw) ||
            (v41_sampling_is_finite(raw) &&
             v41_sampling_is_pos_inf(raw * inv_temp))) {
            local_pos_inf = true;
        }
        const float s = v41_sampling_scale(raw, inv_temp);
        if (s > local_max) local_max = s;
    }
    local_max = simd_max(local_max);
    if (lane == 0u) {
        tg_red[sg] = local_max;
        tg_pos_inf[sg] = local_pos_inf ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = simd_max(tg_red[lane]);
    const bool has_pos_inf_or_overflow = simd_max(tg_pos_inf[lane]) > 0.5f;

    if (!v41_sampling_is_finite(global_max)) {
        // All logits non-finite: deterministic fallback to token 0, prob 1.
        if (tid == 0u) {
            out_len[row] = 1u;
            out_exact[row] = has_pos_inf_or_overflow ? 0u : 1u;
        }
        if (tid < N) {
            out_ids[out_base + tid] = 0u;
            out_probs[out_base + tid] = (tid == 0u) ? 1.0f : 0.0f;
        }
        return;
    }

    // Initialize histogram, atomic counters, and candidate staging sentinels.
    if (tid < V41_SAMPLE_HIST_BINS) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_counters[1], 0u, memory_order_relaxed);
    }
    cand_val[tid] = -INFINITY;
    cand_id[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sweep 2: global sum(exp) and 511-bin Delta histogram. When top_k
    // supplies the softmax denominator (top_k <= N), skip the dead exp sum.
    float local_sum = 0.0f;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float s = v41_sampling_scale(row_logits[v], inv_temp);
        if (!topk_denom && s > -INFINITY) {
            local_sum += metal::precise::exp(s - global_max);
        }
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < V41_SAMPLE_HIST_BINS) {
            atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
        }
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) tg_red[sg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_sum_exp = simd_sum(tg_red[lane]);

    if (tid == 0u) {
        uint acc = 0u;
        uint bcut = 511u;
        uint before = 0u;
        uint count_cut = 0u;
        for (uint b = 0u; b < V41_SAMPLE_HIST_BINS; ++b) {
            const uint c =
                atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
            if (acc + c >= N) {
                bcut = b;
                before = acc;
                count_cut = c;
                break;
            }
            acc += c;
        }
        if (bcut == 511u) {
            before = acc;
            count_cut = vocab_size - acc;
        }
        sh_bcut = bcut;
        sh_before = before;
        sh_count_cut = count_cut;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sweep 3: collect all bin < b_cut (strictly < N tokens) and bin == b_cut
    // up to staging capacity.
    const uint bcut = sh_bcut;
    const uint before = sh_before;
    for (uint v = tid; v < vocab_size; v += 1024u) {
        const float s = v41_sampling_scale(row_logits[v], inv_temp);
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < bcut) {
            const uint slot = atomic_fetch_add_explicit(
                &tg_counters[0], 1u, memory_order_relaxed);
            if (slot < STAGE) {
                cand_val[slot] = s;
                cand_id[slot] = v;
            }
        } else if (bin == bcut) {
            const uint cap = (before < STAGE) ? (STAGE - before) : 0u;
            const uint cur = atomic_load_explicit(
                &tg_counters[1], memory_order_relaxed);
            if (cur < cap) {
                const uint idx = atomic_fetch_add_explicit(
                    &tg_counters[1], 1u, memory_order_relaxed);
                const uint slot = before + idx;
                if (slot < STAGE) {
                    cand_val[slot] = s;
                    cand_id[slot] = v;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of 1024 (val, id) pairs descending by val, ties by lower id.
    for (uint k = 2u; k <= STAGE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < STAGE / 2u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = cand_val[i0];
                const float v1 = cand_val[i1];
                const uint id0 = cand_id[i0];
                const uint id1 = cand_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    cand_val[i0] = v1;
                    cand_val[i1] = v0;
                    cand_id[i0] = id1;
                    cand_id[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint keep_n = min(N, vocab_size);

    // Unnormalized exp for the top N sorted entries.
    if (tid < N) {
        float e = 0.0f;
        if (tid < keep_n && cand_val[tid] > -INFINITY) {
            e = metal::precise::exp(cand_val[tid] - global_max);
        }
        tg_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        // Top-k is applied BEFORE softmax: the denominator is the top-k sum
        // when top_k <= N (matching bf-engine sampling.rs).
        float denom = global_sum_exp;
        if (topk_denom) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += tg_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < N; ++j) {
            tg_probs[j] = (j < keep_n && denom_ok)
                ? (tg_probs[j] / denom)
                : 0.0f;
        }
        const float raw_p0 = tg_probs[0];
        const float raw_p_last = tg_probs[N - 1u];

        // Top-k mask.
        if (top_k > 0u) {
            for (uint j = 0u; j < N; ++j) {
                if (j >= top_k) tg_probs[j] = 0.0f;
            }
        }

        // Top-p (nucleus) mask: keep j == 0 || cum_before[j] < top_p.
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < N; ++j) {
                float p = tg_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                tg_probs[j] = p;
                cum += p;
            }
        }

        // Min-p mask relative to the maximum remaining probability.
        bool min_p_boundary = false;
        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = tg_probs[0] * min_p;
            const float tol = 1e-5f * tg_probs[0];
            for (uint j = 0u; j < N; ++j) {
                const float p = tg_probs[j];
                if (fabs(p - cutoff) <= tol) {
                    min_p_boundary = true;
                }
                if (p < cutoff) tg_probs[j] = 0.0f;
            }
        }

        // Surviving positive probs are a prefix of the sorted entries.
        uint kept = 0u;
        for (uint j = 0u; j < N; ++j) {
            if (tg_probs[j] > 0.0f) {
                kept = j + 1u;
            } else {
                tg_probs[j] = 0.0f;
            }
        }

        // Boundary guards: f32 accumulation and f32 probability rounding can
        // disagree with host f64 accumulation / f32 tie-breaking exactly on
        // top_p/min_p cutoffs. Flag those ambiguous rows so host fallback
        // resolves them exactly.
        bool boundary_ambiguous = min_p_boundary;
        float cum_after_last_kept = 0.0f;
        if (top_p < 1.0f && kept > 0u) {
            float cum = 0.0f;
            float cum_before_kept = 0.0f;
            for (uint j = 0u; j < kept; ++j) {
                if (j + 1u == kept) {
                    cum_before_kept = cum;
                }
                cum += tg_probs[j];
            }
            cum_after_last_kept = cum;
            if (fabs(cum_before_kept - top_p) <= 1e-5f ||
                fabs(cum_after_last_kept - top_p) <= 1e-5f) {
                boundary_ambiguous = true;
            }
            // Compare against the pre-mask raw probability of the first
            // excluded sorted entry.
            if (kept < keep_n && denom_ok && cand_val[kept] > -INFINITY) {
                const float next_p =
                    metal::precise::exp(cand_val[kept] - global_max) / denom;
                const float p_scale = fmax(1.0f, raw_p0);
                // Equal scaled logits have equal f32 probabilities and both
                // GPU and host break ties by lower token id, so only
                // distinct near-equal probabilities can reorder the cutoff.
                if (cand_val[kept - 1u] != cand_val[kept] &&
                    fabs(tg_probs[kept - 1u] - next_p) <= 1e-7f * p_scale) {
                    boundary_ambiguous = true;
                }
            }
        }

        // Support-confinement guarantees. With 1024-entry staging and a
        // 1024-token histogram cutoff target, the cutoff bin can exceed staging
        // capacity; when that happens, only a subset of bin == b_cut is
        // sorted. The filtered distribution is still exact when support
        // ends before the cutoff bin and the denominator/masks are exact.
        const uint total_candidates = sh_before + sh_count_cut;
        const bool overflow = total_candidates > STAGE;
        const bool cond1 = vocab_size <= N;
        const bool cond2 = (top_k > 0u && top_k <= N);
        const bool cond3 = (top_p < 1.0f) && (kept < N);
        const bool cond3_full = (top_p < 1.0f) && (kept == N) &&
            (cum_after_last_kept >= top_p + 1e-5f);
        const bool cond4 = (min_p > 0.0f) && v41_sampling_is_finite(min_p) &&
            (raw_p_last < min_p * raw_p0);
        bool supported;
        if (!overflow) {
            supported = cond1 || cond2 || cond3 || cond3_full || cond4;
        } else {
            // All bin < b_cut tokens were staged, and each has strictly
            // higher probability than every omitted (bin >= b_cut) token.
            // Allow exact only when the surviving support lies wholly in
            // those complete bins, the denominator uses exact entries, and
            // an active mask confines support there.
            const bool support_above_cut =
                (sh_before > 0u) && (kept > 0u) && (kept <= sh_before);
            const bool denom_confined =
                (top_k == 0u) || (top_k >= vocab_size) ||
                (top_k <= sh_before);
            const bool cut_cond2 =
                (top_k > 0u) && (top_k <= N) && (top_k <= sh_before);
            const bool cut_cond3 = (top_p < 1.0f) &&
                (cum_after_last_kept >= top_p + 1e-5f);
            const float cut_delta_min =
                (sh_bcut == 511u) ? 31.9375f : (float(sh_bcut) * 0.0625f);
            const float cut_prob_bound =
                metal::precise::exp(-cut_delta_min);
            const bool cut_cond4 =
                (min_p > 0.0f) && v41_sampling_is_finite(min_p) &&
                (cut_prob_bound + 1e-5f < min_p);
            supported = support_above_cut && denom_confined &&
                (cut_cond2 || cut_cond3 || cut_cond4);
        }
        sh_kept = kept;
        sh_boundary_ambiguous = boundary_ambiguous ? 1u : 0u;
        sh_supported = supported ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Balanced tree reduction for the final renormalization sum.
    float local_sum2 = 0.0f;
    if (tid < N) {
        local_sum2 = tg_probs[tid];
    }
    local_sum2 = simd_sum(local_sum2);
    if (lane == 0u) tg_red[sg] = local_sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(tg_red[lane]);

    if ((total > 0.0f) && v41_sampling_is_finite(total)) {
        const float inv_total = 1.0f / total;
        if (tid < N) {
            const uint kept = sh_kept;
            tg_probs[tid] = (tid < kept)
                ? (tg_probs[tid] * inv_total)
                : 0.0f;
        }
    } else {
        if (tid == 0u) {
            for (uint j = 0u; j < N; ++j) {
                tg_probs[j] = (j == 0u) ? 1.0f : 0.0f;
            }
            sh_kept = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint kept = sh_kept;
        const bool topk_unsupported =
            (top_k > 0u && top_k < vocab_size && top_k > N);
        const uint exact = (!topk_unsupported && !has_pos_inf_or_overflow &&
            (sh_boundary_ambiguous == 0u) &&
            (sh_supported != 0u)) ? 1u : 0u;
        out_len[row] = kept;
        out_exact[row] = exact;
    }

    if (tid < N) {
        const uint kept = sh_kept;
        if (tid < kept) {
            out_ids[out_base + tid] = cand_id[tid];
            out_probs[out_base + tid] = tg_probs[tid];
        } else {
            out_ids[out_base + tid] = 0u;
            out_probs[out_base + tid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-threadgroup reduction pipeline (64 TGs x 256 threads, one row per
// grid.y slot):
//
// Stage 1 clears the per-row histogram/counters for tg == 0, computes the
// temperature-scaled global max (plus the +INF overflow audit flag) across
// 64 TGs, and writes one partial max per TG.
// Stage 2 computes global_max in one simdgroup, sums exp(s - max) (skipped
// when top_k supplies the denominator) and builds a threadgroup-local
// 511-bin delta histogram, flushing only non-zero bins into global row_hist,
// while directly staging all bin < 160 tokens (delta < 10.0) into
// row_cand_val/id (up to V41_SAMPLE_STAGE). Bin 511 is never counted: it holds
// the overflow / -INF tail. Resolve decides whether the staged bin < 160
// candidates already contain every possibly surviving token: either all
// top-min(target, vocab) entries are staged, or top_k == 0 and the bin < 160
// mass alone exceeds top_p (strictly confining the nucleus support to
// bin < 160, whose tokens sit strictly above the delta >= 10.0 tail at
// prob <= exp(-10.0) = 4.539993e-5), or min_p >= 5e-5 > exp(-10.0) excludes
// every token outside bin < 160. For such rows the fused slow fallback is
// skipped entirely via zeroed indirect dispatch args.
// Otherwise Resolve computes bcut/before/count_cut from row_hist; when the
// cutoff bin exceeds staging capacity, the fused single-TG fallback runs a
// 3-pass radix select to find the exact value-key threshold inside that bin
// (ties resolved by lowest token ID) and stages the exact
// top-min(target, vocab) entries in ascending token-ID order.
// Stage 4 (single TG per row) sorts the staged candidates and runs the exact
// CPU-parity top-k / softmax / top_p / min_p / renorm / CDF semantics.
// ---------------------------------------------------------------------------

kernel void v41_sampling_stage1_max_f32(
    const device float* logits [[buffer(0)]],
    device float* tg_max [[buffer(1)]],
    device float* tg_pos_inf [[buffer(2)]],
    device atomic_uint* row_hist [[buffer(3)]],
    device atomic_uint* row_counters [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& vocab_size [[buffer(6)]],
    constant float& inv_temp [[buffer(7)]],
    device atomic_uint* row_fast_count [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_max[8];
    threadgroup float sh_pi[8];

    const uint row = gid.y;
    if (row >= T) return;
    const uint tg = gid.x;
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);

    // Zero the per-row histogram and staging counters once per row (tg == 0).
    if (tg == 0u) {
        for (uint i = tid; i < V41_SAMPLE_HIST_BINS;
             i += V41_SAMPLE_TG_THREADS) {
            atomic_store_explicit(
                &row_hist[row * V41_SAMPLE_HIST_BINS + i],
                0u,
                memory_order_relaxed);
        }
        if (tid < 2u) {
            atomic_store_explicit(
                &row_counters[row * 2u + tid],
                0u,
                memory_order_relaxed);
        }
        if (tid == 0u) {
            atomic_store_explicit(
                &row_fast_count[row],
                0u,
                memory_order_relaxed);
        }
    }

    float local_max = -INFINITY;
    uint local_pos_inf = 0u;
    const uint misalign = uint((ulong(row) * ulong(vocab_size)) & 3ul);
    const uint prefix = min((4u - misalign) & 3u, vocab_size);
    const uint body_n = (vocab_size - prefix) >> 2;
    const uint tail_start = prefix + (body_n << 2);
    const uint tail_n = vocab_size - tail_start;
    const uint gtid = tg * V41_SAMPLE_TG_THREADS + tid;

    if (gtid < prefix) {
        const float raw = row_logits[gtid];
        if (v41_sampling_is_pos_inf(raw) ||
            (v41_sampling_is_finite(raw) &&
             v41_sampling_is_pos_inf(raw * inv_temp))) {
            local_pos_inf = 1u;
        }
        const float s = v41_sampling_scale(raw, inv_temp);
        if (s > local_max) local_max = s;
    }
    for (uint i = gtid; i < body_n; i += V41_SAMPLE_SCAN_STRIDE) {
        const uint vbase = prefix + (i << 2);
        const float4 q =
            *reinterpret_cast<const device float4*>(row_logits + vbase);
        const float raw4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const float raw = raw4[c];
            if (v41_sampling_is_pos_inf(raw) ||
                (v41_sampling_is_finite(raw) &&
                 v41_sampling_is_pos_inf(raw * inv_temp))) {
                local_pos_inf = 1u;
            }
            const float s = v41_sampling_scale(raw, inv_temp);
            if (s > local_max) local_max = s;
        }
    }
    if (gtid < tail_n) {
        const uint v = tail_start + gtid;
        const float raw = row_logits[v];
        if (v41_sampling_is_pos_inf(raw) ||
            (v41_sampling_is_finite(raw) &&
             v41_sampling_is_pos_inf(raw * inv_temp))) {
            local_pos_inf = 1u;
        }
        const float s = v41_sampling_scale(raw, inv_temp);
        if (s > local_max) local_max = s;
    }

    local_max = simd_max(local_max);
    const float local_pi = simd_max((local_pos_inf != 0u) ? 1.0f : 0.0f);
    if (lane == 0u) {
        sh_max[sg] = local_max;
        sh_pi[sg] = local_pi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float m = (tid < 8u) ? sh_max[tid] : -INFINITY;
        m = simd_max(m);
        float p = (tid < 8u) ? sh_pi[tid] : 0.0f;
        p = simd_max(p);
        if (tid == 0u) {
            tg_max[row * V41_SAMPLE_STAGE1_STRIDE + tg] = m;
            tg_pos_inf[row * V41_SAMPLE_STAGE1_STRIDE + tg] = p;
        }
    }
}

kernel void v41_sampling_stage2_sum_hist_f32(
    const device float* logits [[buffer(0)]],
    const device float* tg_max [[buffer(1)]],
    const device float* tg_pos_inf [[buffer(2)]],
    device float* tg_sum_exp [[buffer(3)]],
    device atomic_uint* row_hist [[buffer(4)]],
    device uint* row_meta [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant float& inv_temp [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    constant uint& target_count [[buffer(10)]],
    // Per-TG exp partial over the fast bin < 160 window (legacy buffer name).
    device float* tg_sum_exp_lt511 [[buffer(11)]],
    device atomic_uint* row_fast_count [[buffer(12)]],
    device float* row_cand_val [[buffer(13)]],
    device uint* row_cand_id [[buffer(14)]],
    constant uint& num_stage1_tgs [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[V41_SAMPLE_HIST_BINS];
    threadgroup float sh_red[8];
    threadgroup float sh_red_lt[8];
    threadgroup float sh_global_max;
    threadgroup float sh_has_pos_inf;

    const uint row = gid.y;
    if (row >= T) return;
    const uint tg = gid.x;
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);

    // Exact global max from the stage-1 per-TG partial maxima (up to 1024).
    const uint base = row * V41_SAMPLE_STAGE1_STRIDE;
    float m_loc = -INFINITY;
    float p_loc = 0.0f;
    for (uint i = tid; i < num_stage1_tgs; i += V41_SAMPLE_TG_THREADS) {
        m_loc = max(m_loc, tg_max[base + i]);
        p_loc = max(p_loc, tg_pos_inf[base + i]);
    }
    m_loc = simd_max(m_loc);
    p_loc = simd_max(p_loc);
    if (lane == 0u) {
        sh_red[sg] = m_loc;
        sh_red_lt[sg] = p_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float m = (tid < 8u) ? sh_red[tid] : -INFINITY;
        m = simd_max(m);
        float p = (tid < 8u) ? sh_red_lt[tid] : 0.0f;
        p = simd_max(p);
        if (tid == 0u) {
            sh_global_max = m;
            sh_has_pos_inf = p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = sh_global_max;
    const bool has_pos_inf = sh_has_pos_inf > 0.5f;
    if (tg == 0u && tid == 0u) {
        row_meta[row * 16u + 0u] = as_type<uint>(global_max);
        row_meta[row * 16u + 1u] = has_pos_inf ? 1u : 0u;
    }
    if (!v41_sampling_is_finite(global_max)) {
        if (tid == 0u) {
            tg_sum_exp[row * V41_SAMPLE_REDUCE_TGS + tg] = 0.0f;
            tg_sum_exp_lt511[row * V41_SAMPLE_REDUCE_TGS + tg] = 0.0f;
        }
        return;
    }

    for (uint i = tid; i < V41_SAMPLE_HIST_BINS;
         i += V41_SAMPLE_TG_THREADS) {
        atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= target_count);
    float local_sum = 0.0f;
    float local_sum_fast = 0.0f;
    const uint misalign = uint((ulong(row) * ulong(vocab_size)) & 3ul);
    const uint prefix = min((4u - misalign) & 3u, vocab_size);
    const uint body_n = (vocab_size - prefix) >> 2;
    const uint tail_start = prefix + (body_n << 2);
    const uint tail_n = vocab_size - tail_start;
    const uint gtid = tg * V41_SAMPLE_TG_THREADS + tid;

    if (gtid < prefix) {
        const float raw = row_logits[gtid];
        const float s = v41_sampling_scale(raw, inv_temp);
        v41_sampling_stage2_consume(
            gtid, s, global_max, topk_denom, row,
            local_sum, local_sum_fast, tg_hist,
            row_fast_count, row_cand_val, row_cand_id);
    }
    for (uint i = gtid; i < body_n; i += V41_SAMPLE_SCAN_STRIDE) {
        const uint vbase = prefix + (i << 2);
        const float4 q =
            *reinterpret_cast<const device float4*>(row_logits + vbase);
        const float raw4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const float s = v41_sampling_scale(raw4[c], inv_temp);
            v41_sampling_stage2_consume(
                vbase + c, s, global_max, topk_denom, row,
                local_sum, local_sum_fast, tg_hist,
                row_fast_count, row_cand_val, row_cand_id);
        }
    }
    if (gtid < tail_n) {
        const uint v = tail_start + gtid;
        const float raw = row_logits[v];
        const float s = v41_sampling_scale(raw, inv_temp);
        v41_sampling_stage2_consume(
            v, s, global_max, topk_denom, row,
            local_sum, local_sum_fast, tg_hist,
            row_fast_count, row_cand_val, row_cand_id);
    }

    local_sum = simd_sum(local_sum);
    if (lane == 0u) sh_red[sg] = local_sum;
    local_sum_fast = simd_sum(local_sum_fast);
    if (lane == 0u) sh_red_lt[sg] = local_sum_fast;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float sm = (tid < 8u) ? sh_red[tid] : 0.0f;
        float sm_lt = (tid < 8u) ? sh_red_lt[tid] : 0.0f;
        sm = simd_sum(sm);
        sm_lt = simd_sum(sm_lt);
        if (tid == 0u) {
            tg_sum_exp[row * V41_SAMPLE_REDUCE_TGS + tg] = sm;
            tg_sum_exp_lt511[row * V41_SAMPLE_REDUCE_TGS + tg] = sm_lt;
        }
    }
    for (uint b = tid; b < V41_SAMPLE_HIST_BINS;
         b += V41_SAMPLE_TG_THREADS) {
        const uint c =
            atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(
                &row_hist[row * V41_SAMPLE_HIST_BINS + b],
                c,
                memory_order_relaxed);
        }
    }
}

// Resolve every row in one threadgroup (grid (1, 1, 1), T <= 32 rows handled
// by threads 0..T-1). Decides whether Stage 2 direct collection already holds
// every potentially surviving candidate; otherwise resolves
// bcut/before/count_cut from the completed histogram and enables the fused
// slow-path fallback (radix select + deterministic staging) when the cutoff
// bin overflows staging capacity. Writes one indirect dispatch argument
// triple: (1, T, 1) when any row needs the slow fallback, else (0, 0, 0) so
// fully-fast rows launch zero threadgroups.
kernel void v41_sampling_resolve_f32(
    device uint* row_meta [[buffer(0)]],
    device atomic_uint* row_hist [[buffer(1)]],
    device atomic_uint* row_fast_count [[buffer(2)]],
    const device float* tg_sum_exp [[buffer(3)]],
    // Per-TG exp partial over the fast bin < 160 window (legacy buffer name).
    const device float* tg_sum_exp_lt511 [[buffer(4)]],
    device uint* indirect_args [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& target_count [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    constant float& top_p [[buffer(10)]],
    constant float& min_p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh_stage3[32];

    uint local_stage3 = 0u;
    if (tid < T) {
        const uint row = tid;
        const uint meta_base = row * 16u;
        const float global_max =
            as_type<float>(row_meta[meta_base + 0u]);
        if (!v41_sampling_is_finite(global_max)) {
            row_meta[meta_base + 6u] = 0u;
            row_meta[meta_base + 10u] = 0u;
        } else {
            const uint n_fast = atomic_load_explicit(
                &row_fast_count[row], memory_order_relaxed);
            bool fast_ok = false;
            if (n_fast <= V41_SAMPLE_STAGE) {
                const uint keep_n = min(target_count, vocab_size);
                // With top_k > 0, entries at index >= top_k are masked to 0;
                // when top_k > keep_n the top_k mask never triggers inside
                // the keep_n support, so keep_n tokens are still required.
                const uint need_n = (top_k > 0u)
                    ? min(keep_n, top_k)
                    : keep_n;
                if (n_fast >= need_n) {
                    fast_ok = true;
                } else if (n_fast > 0u && top_k == 0u &&
                           top_p < 0.9999f) {
                    // Sum the 64 per-TG exp partials in the same order as
                    // finalize so the global denominator matches bit-for-bit.
                    float gsum = 0.0f;
                    float fsum = 0.0f;
                    const uint base = row * V41_SAMPLE_REDUCE_TGS;
                    for (uint i = 0u; i < V41_SAMPLE_REDUCE_TGS; ++i) {
                        gsum += tg_sum_exp[base + i];
                        fsum += tg_sum_exp_lt511[base + i];
                    }
                    if (fsum >= (top_p + 1e-3f) * gsum) {
                        fast_ok = true;
                    }
                }
                if (!fast_ok && n_fast > 0u && min_p >= 5e-5f &&
                    v41_sampling_is_finite(min_p)) {
                    // Every token outside bin < 160 has delta >= 10.0, so its
                    // unnormalized weight is <= exp(-10.0) = 4.539993e-5
                    // < 5e-5 <= min_p relative to the max token (weight 1.0).
                    // When top-k does not form its own denominator/mask inside
                    // the staged support, min_p alone confines support to the
                    // staged fast candidates.
                    const bool topk_denom =
                        (top_k > 0u) && (top_k < vocab_size) &&
                        (top_k <= target_count);
                    if (!topk_denom) {
                        fast_ok = true;
                    }
                }
            }
            if (fast_ok) {
                // All bin < 160 tokens were staged by Stage 2 direct
                // collection; tokens outside have delta >= 10.0 so they
                // cannot survive the resolved top-k/top-p/min_p cutoff.
                row_meta[meta_base + 2u] = V41_SAMPLE_FAST_BINS;
                row_meta[meta_base + 3u] = n_fast;
                row_meta[meta_base + 4u] = 0u;
                row_meta[meta_base + 5u] = n_fast;
                row_meta[meta_base + 6u] = 0u;
                row_meta[meta_base + 7u] = 0u;
                row_meta[meta_base + 8u] = 0u;
                row_meta[meta_base + 9u] = 0u;
                row_meta[meta_base + 10u] = 1u;
            } else {
                uint acc = 0u;
                uint bcut = 511u;
                uint before = 0u;
                uint count_cut = 0u;
                for (uint b = 0u; b < V41_SAMPLE_HIST_BINS; ++b) {
                    const uint c = atomic_load_explicit(
                        &row_hist[row * V41_SAMPLE_HIST_BINS + b],
                        memory_order_relaxed);
                    if (acc + c >= target_count) {
                        bcut = b;
                        before = acc;
                        count_cut = c;
                        break;
                    }
                    acc += c;
                }
                if (bcut == 511u) {
                    before = acc;
                    count_cut = vocab_size - acc;
                }
                const uint cap = (before < V41_SAMPLE_STAGE)
                    ? (V41_SAMPLE_STAGE - before)
                    : 0u;
                const uint lim = min(target_count, vocab_size);
                const uint need_total =
                    (lim > before) ? (lim - before) : 0u;
                const bool active =
                    (count_cut > cap) && (need_total > 0u);
                row_meta[meta_base + 2u] = bcut;
                row_meta[meta_base + 3u] = before;
                row_meta[meta_base + 4u] = count_cut;
                row_meta[meta_base + 5u] = active
                    ? (before + need_total)
                    : (before + count_cut);
                row_meta[meta_base + 6u] = active ? 1u : 0u;
                row_meta[meta_base + 7u] = need_total;
                row_meta[meta_base + 8u] = 0u;
                row_meta[meta_base + 9u] = need_total;
                row_meta[meta_base + 10u] = 0u;
                local_stage3 = 1u;
            }
        }
    }
    if (tid < 32u) {
        sh_stage3[tid] = local_stage3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint any_stage3 = 0u;
        for (uint r = 0u; r < T; ++r) {
            any_stage3 |= sh_stage3[r];
        }
        indirect_args[0] = any_stage3 ? 1u : 0u;
        indirect_args[1] = any_stage3 ? T : 0u;
        indirect_args[2] = any_stage3 ? 1u : 0u;
    }
}

// Slow-path token classification:
//   0 = bin < bcut
//   1 = bin == bcut && (active == 0 || key > threshold_key)
//   2 = active && bin == bcut && key == threshold_key (ID tie group)
//   3 = not staged
inline uint v41_sampling_slow_category(
    const float s,
    const float global_max,
    const uint bcut,
    const uint active,
    const uint threshold_key)
{
    const uint bin = v41_sampling_bin(global_max, s);
    if (bin < bcut) return 0u;
    if (bin == bcut) {
        if (active == 0u) return 1u;
        const uint key = v41_sampling_sort_key(s);
        if (key > threshold_key) return 1u;
        if (key == threshold_key) return 2u;
    }
    return 3u;
}

inline void v41_sampling_slow_hist_accum(
    const float raw,
    const float inv_temp,
    const float global_max,
    const uint bcut,
    const uint key_prefix,
    const uint high_shift,
    const uint has_prefix,
    const uint digit_shift,
    const uint hist_mask,
    threadgroup atomic_uint* tg_rhist)
{
    const float s = v41_sampling_scale(raw, inv_temp);
    if (v41_sampling_bin(global_max, s) == bcut) {
        const uint key = v41_sampling_sort_key(s);
        if (has_prefix == 0u || (key >> high_shift) == key_prefix) {
            const uint digit = (key >> digit_shift) & hist_mask;
            atomic_fetch_add_explicit(
                &tg_rhist[digit], 1u, memory_order_relaxed);
        }
    }
}

inline void v41_sampling_slow_count_token(
    const float raw,
    const float inv_temp,
    const float global_max,
    const uint bcut,
    const uint active,
    const uint threshold_key,
    thread uint& c0,
    thread uint& c1,
    thread uint& c2)
{
    const float s = v41_sampling_scale(raw, inv_temp);
    const uint cat = v41_sampling_slow_category(
        s, global_max, bcut, active, threshold_key);
    if (cat == 0u) {
        c0 += 1u;
    } else if (cat == 1u) {
        c1 += 1u;
    } else if (cat == 2u) {
        c2 += 1u;
    }
}

inline void v41_sampling_slow_stage_token(
    const uint v,
    const float raw,
    const float inv_temp,
    const float global_max,
    const uint bcut,
    const uint before,
    const uint active,
    const uint valid,
    const uint threshold_key,
    const uint count_gt,
    const uint p0,
    const uint p1,
    const uint p2,
    const ulong cand_base,
    thread uint& l0,
    thread uint& l1,
    thread uint& l2,
    device float* row_cand_val,
    device uint* row_cand_id)
{
    const float s = v41_sampling_scale(raw, inv_temp);
    const uint cat = v41_sampling_slow_category(
        s, global_max, bcut, active, threshold_key);
    if (cat == 0u) {
        const uint slot = p0 + l0;
        if (slot < valid) {
            row_cand_val[cand_base + slot] = s;
            row_cand_id[cand_base + slot] = v;
        }
        l0 += 1u;
    } else if (cat == 1u) {
        const uint slot = before + p1 + l1;
        if (slot < valid) {
            row_cand_val[cand_base + slot] = s;
            row_cand_id[cand_base + slot] = v;
        }
        l1 += 1u;
    } else if (cat == 2u) {
        const uint slot = before + count_gt + p2 + l2;
        if (slot < valid) {
            row_cand_val[cand_base + slot] = s;
            row_cand_id[cand_base + slot] = v;
        }
        l2 += 1u;
    }
}

// Fused single-threadgroup slow-path fallback for one row (1024 threads = 32
// simdgroups). Replaces the legacy 3-pass global radix refine + Stage 3
// count/write kernels with threadgroup-memory histogram passes, vectorized
// float4 scans, a 2-level simd prefix sum, and deterministic token-ID-ordered
// staging. Dispatched indirectly with grid (1, T, 1), threadgroup (1024, 1, 1);
// rows that took the fast path (row_meta[10] != 0) or have non-finite
// global_max return early.
kernel void v41_sampling_slow_fallback_f32(
    const device float* logits [[buffer(0)]],
    const device uint* row_meta [[buffer(1)]],
    device float* row_cand_val [[buffer(2)]],
    device uint* row_cand_id [[buffer(3)]],
    constant uint& T [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_rhist[V41_SAMPLE_REFINE_BINS];
    threadgroup uint sh_c0[V41_SAMPLE_SLOW_THREADS];
    threadgroup uint sh_c1[V41_SAMPLE_SLOW_THREADS];
    threadgroup uint sh_c2[V41_SAMPLE_SLOW_THREADS];
    threadgroup uint sh_sg0[V41_SAMPLE_SLOW_SIMDGROUPS];
    threadgroup uint sh_sg1[V41_SAMPLE_SLOW_SIMDGROUPS];
    threadgroup uint sh_sg2[V41_SAMPLE_SLOW_SIMDGROUPS];
    threadgroup uint sh_prefix;
    threadgroup uint sh_remaining;

    const uint row = gid.y;
    if (row >= T) return;
    const uint meta_base = row * 16u;
    if (row_meta[meta_base + 10u] != 0u) return;
    const float global_max = as_type<float>(row_meta[meta_base + 0u]);
    if (!v41_sampling_is_finite(global_max)) return;

    const uint bcut = row_meta[meta_base + 2u];
    const uint before = row_meta[meta_base + 3u];
    const uint valid = row_meta[meta_base + 5u];
    const uint active = row_meta[meta_base + 6u];
    const uint need_total = row_meta[meta_base + 9u];
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);
    const uint misalign = uint((ulong(row) * ulong(vocab_size)) & 3ul);
    const uint head_n = min((4u - misalign) & 3u, vocab_size);
    const uint body_n = (vocab_size - head_n) >> 2;
    const uint tail_start = head_n + (body_n << 2);
    const uint tail_n = vocab_size - tail_start;

    if (tid == 0u) {
        sh_prefix = 0u;
        sh_remaining = need_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint threshold_key = 0u;
    uint ties_needed = 0u;
    if (active != 0u) {
        // MSB-first 3-pass radix select over the sortable scaled-logit key:
        // (digit_shift, hist_bins, high_shift, has_prefix, append_bits).
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint digit_shift =
                (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint hist_bins = (pass < 2u) ? 2048u : 1024u;
            const uint high_shift = (pass < 2u) ? 21u : 10u;
            const uint has_prefix = (pass == 0u) ? 0u : 1u;
            const uint append_bits = (pass < 2u) ? 11u : 10u;
            const uint hist_mask = hist_bins - 1u;
            for (uint i = tid; i < hist_bins;
                 i += V41_SAMPLE_SLOW_THREADS) {
                atomic_store_explicit(
                    &tg_rhist[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint key_prefix = sh_prefix;
            if (tid < head_n) {
                v41_sampling_slow_hist_accum(
                    row_logits[tid], inv_temp, global_max, bcut,
                    key_prefix, high_shift, has_prefix, digit_shift,
                    hist_mask, tg_rhist);
            }
            for (uint i = tid; i < body_n;
                 i += V41_SAMPLE_SLOW_THREADS) {
                const uint vbase = head_n + (i << 2);
                const float4 q = *reinterpret_cast<const device float4*>(
                    row_logits + vbase);
                const float raw4[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    v41_sampling_slow_hist_accum(
                        raw4[c], inv_temp, global_max, bcut,
                        key_prefix, high_shift, has_prefix, digit_shift,
                        hist_mask, tg_rhist);
                }
            }
            if (tid < tail_n) {
                const uint v = tail_start + tid;
                v41_sampling_slow_hist_accum(
                    row_logits[v], inv_temp, global_max, bcut,
                    key_prefix, high_shift, has_prefix, digit_shift,
                    hist_mask, tg_rhist);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint remaining = sh_remaining;
                uint higher = 0u;
                uint cutoff = 0u;
                for (int d = int(hist_bins) - 1; d >= 0; --d) {
                    const uint c = atomic_load_explicit(
                        &tg_rhist[uint(d)], memory_order_relaxed);
                    if (higher + c >= remaining) {
                        cutoff = uint(d);
                        break;
                    }
                    higher += c;
                }
                sh_remaining = remaining - higher;
                sh_prefix = (key_prefix << append_bits) | cutoff;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threshold_key = sh_prefix;
        ties_needed = sh_remaining;
    }

    const uint count_gt =
        (active != 0u) ? (need_total - ties_needed) : 0u;
    const ulong cand_base = ulong(row) * ulong(V41_SAMPLE_STAGE);

    const uint sub = (vocab_size + V41_SAMPLE_SLOW_THREADS - 1u)
        / V41_SAMPLE_SLOW_THREADS;
    const uint cstart = min(tid * sub, vocab_size);
    const uint cend = min(cstart + sub, vocab_size);

    // Pass 1: count accepted candidates in each contiguous token-ID chunk.
    uint c0 = 0u;
    uint c1 = 0u;
    uint c2 = 0u;
    uint v = cstart;
    while (v < cend && ((misalign + v) & 3u) != 0u) {
        v41_sampling_slow_count_token(
            row_logits[v], inv_temp, global_max, bcut, active,
            threshold_key, c0, c1, c2);
        ++v;
    }
    for (; v + 4u <= cend; v += 4u) {
        const float4 q =
            *reinterpret_cast<const device float4*>(row_logits + v);
        const float raw4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            v41_sampling_slow_count_token(
                raw4[c], inv_temp, global_max, bcut, active,
                threshold_key, c0, c1, c2);
        }
    }
    for (; v < cend; ++v) {
        v41_sampling_slow_count_token(
            row_logits[v], inv_temp, global_max, bcut, active,
            threshold_key, c0, c1, c2);
    }

    // 2-level exclusive prefix sum over 1024 thread chunks: simd prefix per
    // 32-lane simdgroup, then a single warp scan of the 32 simdgroup totals.
    const uint exc0 = simd_prefix_exclusive_sum(c0);
    const uint exc1 = simd_prefix_exclusive_sum(c1);
    const uint exc2 = simd_prefix_exclusive_sum(c2);
    if (lane == 31u) {
        sh_sg0[sg] = exc0 + c0;
        sh_sg1[sg] = exc1 + c1;
        sh_sg2[sg] = exc2 + c2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const uint g0 = sh_sg0[tid];
        const uint g1 = sh_sg1[tid];
        const uint g2 = sh_sg2[tid];
        sh_sg0[tid] = simd_prefix_exclusive_sum(g0);
        sh_sg1[tid] = simd_prefix_exclusive_sum(g1);
        sh_sg2[tid] = simd_prefix_exclusive_sum(g2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh_c0[tid] = sh_sg0[sg] + exc0;
    sh_c1[tid] = sh_sg1[sg] + exc1;
    sh_c2[tid] = sh_sg2[sg] + exc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint p0 = sh_c0[tid];
    const uint p1 = sh_c1[tid];
    const uint p2 = sh_c2[tid];

    // Pass 2: deterministic ascending token-ID staging.
    uint l0 = 0u;
    uint l1 = 0u;
    uint l2 = 0u;
    v = cstart;
    while (v < cend && ((misalign + v) & 3u) != 0u) {
        v41_sampling_slow_stage_token(
            v, row_logits[v], inv_temp, global_max, bcut, before, active,
            valid, threshold_key, count_gt, p0, p1, p2, cand_base,
            l0, l1, l2, row_cand_val, row_cand_id);
        ++v;
    }
    for (; v + 4u <= cend; v += 4u) {
        const float4 q =
            *reinterpret_cast<const device float4*>(row_logits + v);
        const float raw4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            v41_sampling_slow_stage_token(
                v + c, raw4[c], inv_temp, global_max, bcut, before,
                active, valid, threshold_key, count_gt, p0, p1, p2,
                cand_base, l0, l1, l2, row_cand_val, row_cand_id);
        }
    }
    for (; v < cend; ++v) {
        v41_sampling_slow_stage_token(
            v, row_logits[v], inv_temp, global_max, bcut, before, active,
            valid, threshold_key, count_gt, p0, p1, p2, cand_base,
            l0, l1, l2, row_cand_val, row_cand_id);
    }
}

// One radix refinement scan: histogram the selected digit of the sortable
// scaled-logit key for all cutoff-bin tokens matching the higher-bit prefix.
kernel void v41_sampling_refine_scan_f32(
    const device float* logits [[buffer(0)]],
    const device uint* row_meta [[buffer(1)]],
    device atomic_uint* refine_hist [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant float& inv_temp [[buffer(5)]],
    constant uint& digit_shift [[buffer(6)]],
    constant uint& hist_bins [[buffer(7)]],
    constant uint& high_shift [[buffer(8)]],
    constant uint& has_prefix [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[V41_SAMPLE_REFINE_BINS];

    const uint row = gid.y;
    if (row >= T) return;
    const uint meta_base = row * 16u;
    if (row_meta[meta_base + 6u] == 0u) return;
    const uint tg = gid.x;
    const float global_max = as_type<float>(row_meta[meta_base + 0u]);
    const uint bcut = row_meta[meta_base + 2u];
    const uint prefix = row_meta[meta_base + 8u];
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);

    for (uint i = tid; i < hist_bins; i += V41_SAMPLE_TG_THREADS) {
        atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hist_mask = hist_bins - 1u;
    const uint misalign = uint((ulong(row) * ulong(vocab_size)) & 3ul);
    const uint prefix_len = min((4u - misalign) & 3u, vocab_size);
    const uint body_n = (vocab_size - prefix_len) >> 2;
    const uint tail_start = prefix_len + (body_n << 2);
    const uint tail_n = vocab_size - tail_start;
    const uint gtid = tg * V41_SAMPLE_TG_THREADS + tid;

    if (gtid < prefix_len) {
        const float s =
            v41_sampling_scale(row_logits[gtid], inv_temp);
        if (v41_sampling_bin(global_max, s) == bcut) {
            const uint key = v41_sampling_sort_key(s);
            if (has_prefix == 0u || (key >> high_shift) == prefix) {
                const uint digit = (key >> digit_shift) & hist_mask;
                atomic_fetch_add_explicit(
                    &tg_hist[digit], 1u, memory_order_relaxed);
            }
        }
    }
    for (uint i = gtid; i < body_n; i += V41_SAMPLE_SCAN_STRIDE) {
        const uint vbase = prefix_len + (i << 2);
        const float4 q =
            *reinterpret_cast<const device float4*>(row_logits + vbase);
        const float raw4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const float s = v41_sampling_scale(raw4[c], inv_temp);
            if (v41_sampling_bin(global_max, s) == bcut) {
                const uint key = v41_sampling_sort_key(s);
                if (has_prefix == 0u || (key >> high_shift) == prefix) {
                    const uint digit = (key >> digit_shift) & hist_mask;
                    atomic_fetch_add_explicit(
                        &tg_hist[digit], 1u, memory_order_relaxed);
                }
            }
        }
    }
    if (gtid < tail_n) {
        const uint v = tail_start + gtid;
        const float s =
            v41_sampling_scale(row_logits[v], inv_temp);
        if (v41_sampling_bin(global_max, s) == bcut) {
            const uint key = v41_sampling_sort_key(s);
            if (has_prefix == 0u || (key >> high_shift) == prefix) {
                const uint digit = (key >> digit_shift) & hist_mask;
                atomic_fetch_add_explicit(
                    &tg_hist[digit], 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < hist_bins; i += V41_SAMPLE_TG_THREADS) {
        const uint c = atomic_load_explicit(
            &tg_hist[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(
                &refine_hist[row * V41_SAMPLE_REFINE_BINS + i],
                c,
                memory_order_relaxed);
        }
    }
}

// Resolve one radix digit from refine_hist, update remaining/prefix state, and
// clear refine_hist for the next pass.
kernel void v41_sampling_refine_analyze_f32(
    device uint* row_meta [[buffer(0)]],
    device atomic_uint* refine_hist [[buffer(1)]],
    constant uint& T [[buffer(2)]],
    constant uint& hist_bins [[buffer(3)]],
    constant uint& append_bits [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = gid.y;
    if (row >= T) return;
    const uint meta_base = row * 16u;
    if (row_meta[meta_base + 6u] == 0u) return;

    if (tid == 0u) {
        const uint remaining = row_meta[meta_base + 7u];
        const uint prefix = row_meta[meta_base + 8u];
        uint higher = 0u;
        uint cutoff = 0u;
        for (int d = int(hist_bins) - 1; d >= 0; --d) {
            const uint c = atomic_load_explicit(
                &refine_hist[row * V41_SAMPLE_REFINE_BINS + uint(d)],
                memory_order_relaxed);
            if (higher + c >= remaining) {
                cutoff = uint(d);
                break;
            }
            higher += c;
        }
        row_meta[meta_base + 7u] = remaining - higher;
        row_meta[meta_base + 8u] =
            (prefix << append_bits) | cutoff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < V41_SAMPLE_REFINE_BINS;
         i += V41_SAMPLE_TG_THREADS) {
        atomic_store_explicit(
            &refine_hist[row * V41_SAMPLE_REFINE_BINS + i],
            0u,
            memory_order_relaxed);
    }
}

// Count per contiguous token-ID chunk for the three staging categories:
//   0 = bin < bcut
//   1 = bin == bcut && (non-overflow || key > threshold_key)
//   2 = overflow && bin == bcut && key == threshold_key (ID tie group)
kernel void v41_sampling_stage3_count_f32(
    const device float* logits [[buffer(0)]],
    const device uint* row_meta [[buffer(1)]],
    device uint* row_tg_counts [[buffer(2)]],
    constant uint& T [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant float& inv_temp [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_cnt[3];

    const uint row = gid.y;
    if (row >= T) return;
    const uint tg = gid.x;
    const uint meta_base = row * 16u;
    const float global_max = as_type<float>(row_meta[meta_base + 0u]);
    if (!v41_sampling_is_finite(global_max)) return;
    if (row_meta[meta_base + 10u] != 0u) return;
    const uint bcut = row_meta[meta_base + 2u];
    const uint active = row_meta[meta_base + 6u];
    const uint threshold_key = row_meta[meta_base + 8u];
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);

    if (tid == 0u) {
        atomic_store_explicit(&tg_cnt[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cnt[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cnt[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk_size = (vocab_size + 63u) / 64u;
    const uint chunk_start = min(tg * chunk_size, vocab_size);
    const uint chunk_end = min(chunk_start + chunk_size, vocab_size);
    uint c0 = 0u;
    uint c1 = 0u;
    uint c2 = 0u;
    for (uint v = chunk_start + tid; v < chunk_end;
         v += V41_SAMPLE_TG_THREADS) {
        const float s = v41_sampling_scale(row_logits[v], inv_temp);
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < bcut) {
            c0 += 1u;
        } else if (bin == bcut) {
            if (active == 0u) {
                c1 += 1u;
            } else {
                const uint key = v41_sampling_sort_key(s);
                if (key > threshold_key) c1 += 1u;
                else if (key == threshold_key) c2 += 1u;
            }
        }
    }
    if (c0 > 0u) {
        atomic_fetch_add_explicit(&tg_cnt[0], c0, memory_order_relaxed);
    }
    if (c1 > 0u) {
        atomic_fetch_add_explicit(&tg_cnt[1], c1, memory_order_relaxed);
    }
    if (c2 > 0u) {
        atomic_fetch_add_explicit(&tg_cnt[2], c2, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint base = row * (V41_SAMPLE_REDUCE_TGS * 3u) + tg * 3u;
        row_tg_counts[base + 0u] =
            atomic_load_explicit(&tg_cnt[0], memory_order_relaxed);
        row_tg_counts[base + 1u] =
            atomic_load_explicit(&tg_cnt[1], memory_order_relaxed);
        row_tg_counts[base + 2u] =
            atomic_load_explicit(&tg_cnt[2], memory_order_relaxed);
    }
}

// Deterministically stage candidates in ascending token-ID order using the
// per-chunk counts from stage3_count. No per-token atomics are used.
kernel void v41_sampling_stage3_write_f32(
    const device float* logits [[buffer(0)]],
    const device uint* row_meta [[buffer(1)]],
    const device uint* row_tg_counts [[buffer(2)]],
    device float* row_cand_val [[buffer(3)]],
    device uint* row_cand_id [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& vocab_size [[buffer(6)]],
    constant float& inv_temp [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh_thread_c0[V41_SAMPLE_TG_THREADS];
    threadgroup uint sh_thread_c1[V41_SAMPLE_TG_THREADS];
    threadgroup uint sh_thread_c2[V41_SAMPLE_TG_THREADS];

    const uint row = gid.y;
    if (row >= T) return;
    const uint tg = gid.x;
    const uint meta_base = row * 16u;
    const float global_max = as_type<float>(row_meta[meta_base + 0u]);
    if (!v41_sampling_is_finite(global_max)) return;
    if (row_meta[meta_base + 10u] != 0u) return;
    const uint bcut = row_meta[meta_base + 2u];
    const uint before = row_meta[meta_base + 3u];
    const uint valid = row_meta[meta_base + 5u];
    const uint active = row_meta[meta_base + 6u];
    const uint remaining = row_meta[meta_base + 7u];
    const uint threshold_key = row_meta[meta_base + 8u];
    const uint need_total = row_meta[meta_base + 9u];
    const uint count_gt =
        (active != 0u) ? (need_total - remaining) : 0u;
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab_size);

    const uint chunk_size = (vocab_size + 63u) / 64u;
    const uint chunk_start = min(tg * chunk_size, vocab_size);
    const uint chunk_end = min(chunk_start + chunk_size, vocab_size);
    const uint chunk_len = chunk_end - chunk_start;
    const uint sub = (chunk_len + V41_SAMPLE_TG_THREADS - 1u)
        / V41_SAMPLE_TG_THREADS;
    const uint t_start = min(chunk_start + tid * sub, chunk_end);
    const uint t_end = min(t_start + sub, chunk_end);

    uint c0 = 0u;
    uint c1 = 0u;
    uint c2 = 0u;
    for (uint v = t_start; v < t_end; ++v) {
        const float s = v41_sampling_scale(row_logits[v], inv_temp);
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < bcut) {
            c0 += 1u;
        } else if (bin == bcut) {
            if (active == 0u) {
                c1 += 1u;
            } else {
                const uint key = v41_sampling_sort_key(s);
                if (key > threshold_key) c1 += 1u;
                else if (key == threshold_key) c2 += 1u;
            }
        }
    }
    sh_thread_c0[tid] = c0;
    sh_thread_c1[tid] = c1;
    sh_thread_c2[tid] = c2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint count_base = row * (V41_SAMPLE_REDUCE_TGS * 3u);
        uint base0 = 0u;
        uint base1 = 0u;
        uint base2 = 0u;
        for (uint i = 0u; i < tg; ++i) {
            base0 += row_tg_counts[count_base + i * 3u + 0u];
            base1 += row_tg_counts[count_base + i * 3u + 1u];
            base2 += row_tg_counts[count_base + i * 3u + 2u];
        }
        uint acc0 = base0;
        uint acc1 = base1;
        uint acc2 = base2;
        for (uint i = 0u; i < V41_SAMPLE_TG_THREADS; ++i) {
            const uint a0 = sh_thread_c0[i];
            const uint a1 = sh_thread_c1[i];
            const uint a2 = sh_thread_c2[i];
            sh_thread_c0[i] = acc0;
            acc0 += a0;
            sh_thread_c1[i] = acc1;
            acc1 += a1;
            sh_thread_c2[i] = acc2;
            acc2 += a2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint p0 = sh_thread_c0[tid];
    const uint p1 = sh_thread_c1[tid];
    const uint p2 = sh_thread_c2[tid];
    const ulong cand_base = ulong(row) * ulong(V41_SAMPLE_STAGE);
    uint l0 = 0u;
    uint l1 = 0u;
    uint l2 = 0u;
    for (uint v = t_start; v < t_end; ++v) {
        const float s = v41_sampling_scale(row_logits[v], inv_temp);
        const uint bin = v41_sampling_bin(global_max, s);
        if (bin < bcut) {
            const uint slot = p0 + l0;
            if (slot < valid) {
                row_cand_val[cand_base + slot] = s;
                row_cand_id[cand_base + slot] = v;
            }
            l0 += 1u;
        } else if (bin == bcut) {
            if (active == 0u) {
                const uint slot = before + p1 + l1;
                if (slot < valid) {
                    row_cand_val[cand_base + slot] = s;
                    row_cand_id[cand_base + slot] = v;
                }
                l1 += 1u;
            } else {
                const uint key = v41_sampling_sort_key(s);
                if (key > threshold_key) {
                    const uint slot = before + p1 + l1;
                    if (slot < valid) {
                        row_cand_val[cand_base + slot] = s;
                        row_cand_id[cand_base + slot] = v;
                    }
                    l1 += 1u;
                } else if (key == threshold_key) {
                    const uint slot = before + count_gt + p2 + l2;
                    if (slot < valid) {
                        row_cand_val[cand_base + slot] = s;
                        row_cand_id[cand_base + slot] = v;
                    }
                    l2 += 1u;
                }
            }
        }
    }
}

kernel void sample_topk_nucleus_finalize_f32(
    const device float* row_cand_val [[buffer(0)]],
    const device uint* row_cand_id [[buffer(1)]],
    const device uint* row_meta [[buffer(2)]],
    const device float* tg_sum_exp [[buffer(3)]],
    device uint* out_tokens [[buffer(4)]],
    device uint* out_q_ids [[buffer(5)]],
    device float* out_q_probs [[buffer(6)]],
    device uint* out_q_len [[buffer(7)]],
    constant uint& vocab_size [[buffer(8)]],
    constant uint& out_token_slot [[buffer(9)]],
    constant uint& out_q_row [[buffer(10)]],
    constant uint& top_k [[buffer(11)]],
    constant float& top_p [[buffer(12)]],
    constant float& min_p [[buffer(13)]],
    const device float* uniforms [[buffer(14)]],
    constant uint& uniform_idx [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float cand_val[V41_SAMPLE_STAGE];
    threadgroup uint cand_id[V41_SAMPLE_STAGE];
    threadgroup float tg_probs[V41_SAMPLE_Q_K];
    threadgroup uint sh_kept;

    const uint K = V41_SAMPLE_Q_K;
    const uint STAGE = V41_SAMPLE_STAGE;
    const float global_max = as_type<float>(row_meta[0]);
    if (!v41_sampling_is_finite(global_max)) {
        // All logits non-finite: deterministic fallback to token 0, prob 1.
        if (tid == 0u) {
            out_tokens[out_token_slot] = 0u;
            out_q_len[out_q_row] = 1u;
            const ulong base = ulong(out_q_row) * ulong(K);
            out_q_ids[base] = 0u;
            out_q_probs[base] = 1.0f;
        }
        if (tid > 0u && tid < K) {
            const ulong base = ulong(out_q_row) * ulong(K);
            out_q_ids[base + tid] = 0u;
            out_q_probs[base + tid] = 0.0f;
        }
        return;
    }
    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= K);
    const uint valid = row_meta[5];
    if (tid < STAGE) {
        if (tid < valid) {
            cand_val[tid] = row_cand_val[tid];
            cand_id[tid] = row_cand_id[tid];
        } else {
            cand_val[tid] = -INFINITY;
            cand_id[tid] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of 1024 (val, id) pairs descending by val, ties by lower id.
    for (uint k = 2u; k <= STAGE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < STAGE / 2u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = cand_val[i0];
                const float v1 = cand_val[i1];
                const uint id0 = cand_id[i0];
                const uint id1 = cand_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    cand_val[i0] = v1;
                    cand_val[i1] = v0;
                    cand_id[i0] = id1;
                    cand_id[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint keep_n = min(K, vocab_size);
    if (tid < K) {
        float e = 0.0f;
        if (tid < keep_n && cand_val[tid] > -INFINITY) {
            e = metal::precise::exp(cand_val[tid] - global_max);
        }
        tg_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float global_sum_exp = 0.0f;
        for (uint i = 0u; i < V41_SAMPLE_REDUCE_TGS; ++i) {
            global_sum_exp += tg_sum_exp[i];
        }
        // Top-k is applied BEFORE softmax: the denominator is the top-k sum
        // when top_k <= K (matching bf-engine sampling.rs).
        float denom = global_sum_exp;
        if (topk_denom) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += tg_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < K; ++j) {
            tg_probs[j] = (j < keep_n && denom_ok)
                ? (tg_probs[j] / denom)
                : 0.0f;
        }

        // Top-k mask.
        if (top_k > 0u) {
            for (uint j = 0u; j < K; ++j) {
                if (j >= top_k) tg_probs[j] = 0.0f;
            }
        }

        // Top-p (nucleus) mask: keep j == 0 || cum_before[j] < top_p.
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < K; ++j) {
                float p = tg_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                tg_probs[j] = p;
                cum += p;
            }
        }

        // Min-p mask relative to the maximum remaining probability.
        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = tg_probs[0] * min_p;
            for (uint j = 0u; j < K; ++j) {
                if (tg_probs[j] < cutoff) tg_probs[j] = 0.0f;
            }
        }

        // Surviving positive probs are a prefix of the sorted entries.
        uint kept = 0u;
        float sum = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            const float p = tg_probs[j];
            if (p > 0.0f) {
                sum += p;
                kept = j + 1u;
            } else {
                tg_probs[j] = 0.0f;
            }
        }

        uint sampled_token = 0u;
        if (!(sum > 0.0f) || !v41_sampling_is_finite(sum)) {
            for (uint j = 0u; j < K; ++j) tg_probs[j] = 0.0f;
            tg_probs[0] = 1.0f;
            kept = 1u;
            sampled_token = cand_id[0];
        } else {
            const float inv_sum = 1.0f / sum;
            for (uint j = 0u; j < K; ++j) {
                tg_probs[j] = (j < kept) ? (tg_probs[j] * inv_sum) : 0.0f;
            }
            const float u = uniforms[uniform_idx];
            float cdf = 0.0f;
            uint picked = kept - 1u;
            for (uint j = 0u; j < kept; ++j) {
                cdf += tg_probs[j];
                if (u < cdf) {
                    picked = j;
                    break;
                }
            }
            sampled_token = cand_id[picked];
        }

        out_tokens[out_token_slot] = sampled_token;
        out_q_len[out_q_row] = kept;
        sh_kept = kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        const uint kept = sh_kept;
        const ulong base = ulong(out_q_row) * ulong(K);
        if (tid < kept) {
            out_q_ids[base + tid] = cand_id[tid];
            out_q_probs[base + tid] = tg_probs[tid];
        } else {
            out_q_ids[base + tid] = 0u;
            out_q_probs[base + tid] = 0.0f;
        }
    }
}

kernel void extract_target_topk_nucleus_finalize_f32(
    const device float* row_cand_val [[buffer(0)]],
    const device uint* row_cand_id [[buffer(1)]],
    const device uint* row_meta [[buffer(2)]],
    const device float* tg_sum_exp [[buffer(3)]],
    device uint* out_ids [[buffer(4)]],
    device float* out_probs [[buffer(5)]],
    device uint* out_len [[buffer(6)]],
    device uint* out_exact [[buffer(7)]],
    constant uint& T [[buffer(8)]],
    constant uint& vocab_size [[buffer(9)]],
    constant uint& top_k [[buffer(10)]],
    constant float& top_p [[buffer(11)]],
    constant float& min_p [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float cand_val[V41_SAMPLE_STAGE];
    threadgroup uint cand_id[V41_SAMPLE_STAGE];
    threadgroup float tg_probs[V41_SAMPLE_P_N];
    threadgroup float tg_red[32];
    threadgroup uint sh_kept;
    threadgroup uint sh_boundary_ambiguous;
    threadgroup uint sh_supported;

    const uint N = V41_SAMPLE_P_N;
    const uint STAGE = V41_SAMPLE_STAGE;
    const uint row = gid.y;
    if (row >= T) return;
    const uint meta_base = row * 16u;
    const float global_max = as_type<float>(row_meta[meta_base + 0u]);
    const bool has_pos_inf_or_overflow = row_meta[meta_base + 1u] != 0u;
    if (!v41_sampling_is_finite(global_max)) {
        // All logits non-finite: deterministic fallback to token 0, prob 1.
        const ulong out_base = ulong(row) * ulong(N);
        if (tid == 0u) {
            out_len[row] = 1u;
            out_exact[row] = has_pos_inf_or_overflow ? 0u : 1u;
        }
        if (tid < N) {
            out_ids[out_base + tid] = 0u;
            out_probs[out_base + tid] = (tid == 0u) ? 1.0f : 0.0f;
        }
        return;
    }

    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= N);
    const uint bcut = row_meta[meta_base + 2u];
    const uint before = row_meta[meta_base + 3u];
    const uint count_cut = row_meta[meta_base + 4u];
    const uint valid = row_meta[meta_base + 5u];
    const ulong cand_base = ulong(row) * ulong(STAGE);
    if (tid < STAGE) {
        if (tid < valid) {
            cand_val[tid] = row_cand_val[cand_base + tid];
            cand_id[tid] = row_cand_id[cand_base + tid];
        } else {
            cand_val[tid] = -INFINITY;
            cand_id[tid] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of 1024 (val, id) pairs descending by val, ties by lower id.
    for (uint k = 2u; k <= STAGE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < STAGE / 2u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = cand_val[i0];
                const float v1 = cand_val[i1];
                const uint id0 = cand_id[i0];
                const uint id1 = cand_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    cand_val[i0] = v1;
                    cand_val[i1] = v0;
                    cand_id[i0] = id1;
                    cand_id[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint keep_n = min(N, vocab_size);
    if (tid < N) {
        float e = 0.0f;
        if (tid < keep_n && cand_val[tid] > -INFINITY) {
            e = metal::precise::exp(cand_val[tid] - global_max);
        }
        tg_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float global_sum_exp = 0.0f;
        for (uint i = 0u; i < V41_SAMPLE_REDUCE_TGS; ++i) {
            global_sum_exp += tg_sum_exp[row * V41_SAMPLE_REDUCE_TGS + i];
        }
        // Top-k is applied BEFORE softmax: the denominator is the top-k sum
        // when top_k <= N (matching bf-engine sampling.rs).
        float denom = global_sum_exp;
        if (topk_denom) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += tg_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < N; ++j) {
            tg_probs[j] = (j < keep_n && denom_ok)
                ? (tg_probs[j] / denom)
                : 0.0f;
        }
        const float raw_p0 = tg_probs[0];
        const float raw_p_last = tg_probs[N - 1u];

        // Top-k mask.
        if (top_k > 0u) {
            for (uint j = 0u; j < N; ++j) {
                if (j >= top_k) tg_probs[j] = 0.0f;
            }
        }

        // Top-p (nucleus) mask: keep j == 0 || cum_before[j] < top_p.
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < N; ++j) {
                float p = tg_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                tg_probs[j] = p;
                cum += p;
            }
        }

        // Min-p mask relative to the maximum remaining probability.
        bool min_p_boundary = false;
        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = tg_probs[0] * min_p;
            const float tol = 1e-5f * tg_probs[0];
            for (uint j = 0u; j < N; ++j) {
                const float p = tg_probs[j];
                if (fabs(p - cutoff) <= tol) {
                    min_p_boundary = true;
                }
                if (p < cutoff) tg_probs[j] = 0.0f;
            }
        }

        // Surviving positive probs are a prefix of the sorted entries.
        uint kept = 0u;
        for (uint j = 0u; j < N; ++j) {
            if (tg_probs[j] > 0.0f) {
                kept = j + 1u;
            } else {
                tg_probs[j] = 0.0f;
            }
        }

        // Boundary guards: f32 accumulation and f32 probability rounding can
        // disagree with host f64 accumulation / f32 tie-breaking exactly on
        // top_p/min_p cutoffs. Flag those ambiguous rows so host fallback
        // resolves them exactly.
        bool boundary_ambiguous = min_p_boundary;
        float cum_after_last_kept = 0.0f;
        if (top_p < 1.0f && kept > 0u) {
            float cum = 0.0f;
            float cum_before_kept = 0.0f;
            for (uint j = 0u; j < kept; ++j) {
                if (j + 1u == kept) {
                    cum_before_kept = cum;
                }
                cum += tg_probs[j];
            }
            cum_after_last_kept = cum;
            if (fabs(cum_before_kept - top_p) <= 1e-5f ||
                fabs(cum_after_last_kept - top_p) <= 1e-5f) {
                boundary_ambiguous = true;
            }
            // Compare against the pre-mask raw probability of the first
            // excluded sorted entry.
            if (kept < keep_n && denom_ok && cand_val[kept] > -INFINITY) {
                const float next_p =
                    metal::precise::exp(cand_val[kept] - global_max) / denom;
                const float p_scale = fmax(1.0f, raw_p0);
                // Equal scaled logits have equal f32 probabilities and both
                // GPU and host break ties by lower token id, so only
                // distinct near-equal probabilities can reorder the cutoff.
                if (cand_val[kept - 1u] != cand_val[kept] &&
                    fabs(tg_probs[kept - 1u] - next_p) <= 1e-7f * p_scale) {
                    boundary_ambiguous = true;
                }
            }
        }

        // Support-confinement guarantees. With 1024-entry staging and a
        // 1024-token histogram cutoff target, the cutoff bin can exceed staging
        // capacity; when that happens, only a subset of bin == b_cut is
        // sorted. The filtered distribution is still exact when support
        // ends before the cutoff bin and the denominator/masks are exact.
        const uint total_candidates = before + count_cut;
        const bool overflow = total_candidates > STAGE;
        const bool cond1 = vocab_size <= N;
        const bool cond2 = (top_k > 0u && top_k <= N);
        const bool cond3 = (top_p < 1.0f) && (kept < N);
        const bool cond3_full = (top_p < 1.0f) && (kept == N) &&
            (cum_after_last_kept >= top_p + 1e-5f);
        const bool cond4 = (min_p > 0.0f) && v41_sampling_is_finite(min_p) &&
            (raw_p_last < min_p * raw_p0);
        // Fast direct-collect rows (row_meta[10] != 0) staged every token in
        // bin < 160 (delta < 10.0). With min_p >= 5e-5 > exp(-10.0), every
        // omitted token (delta >= 10.0) is strictly below the min_p cutoff,
        // so the surviving support is wholly contained in the staged
        // candidates even when kept == N.
        const bool fast_collect = row_meta[meta_base + 10u] != 0u;
        const bool cond_fast_minp = fast_collect && (min_p >= 5e-5f) &&
            v41_sampling_is_finite(min_p);
        bool supported;
        if (!overflow) {
            supported = cond1 || cond2 || cond3 || cond3_full || cond4 ||
                cond_fast_minp;
        } else {
            // All bin < b_cut tokens were staged, and each has strictly
            // higher probability than every omitted (bin >= b_cut) token.
            // Allow exact only when the surviving support lies wholly in
            // those complete bins, the denominator uses exact entries, and
            // an active mask confines support there.
            const bool support_above_cut =
                (before > 0u) && (kept > 0u) && (kept <= before);
            const bool denom_confined =
                (top_k == 0u) || (top_k >= vocab_size) ||
                (top_k <= before);
            const bool cut_cond2 =
                (top_k > 0u) && (top_k <= N) && (top_k <= before);
            const bool cut_cond3 = (top_p < 1.0f) &&
                (cum_after_last_kept >= top_p + 1e-5f);
            const float cut_delta_min =
                (bcut == 511u) ? 31.9375f : (float(bcut) * 0.0625f);
            const float cut_prob_bound =
                metal::precise::exp(-cut_delta_min);
            const bool cut_cond4 =
                (min_p > 0.0f) && v41_sampling_is_finite(min_p) &&
                (cut_prob_bound + 1e-5f < min_p);
            supported = support_above_cut && denom_confined &&
                (cut_cond2 || cut_cond3 || cut_cond4);
        }
        sh_kept = kept;
        sh_boundary_ambiguous = boundary_ambiguous ? 1u : 0u;
        sh_supported = supported ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Balanced tree reduction for the final renormalization sum.
    float local_sum2 = 0.0f;
    if (tid < N) {
        local_sum2 = tg_probs[tid];
    }
    local_sum2 = simd_sum(local_sum2);
    if (lane == 0u) tg_red[sg] = local_sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(tg_red[lane]);

    if ((total > 0.0f) && v41_sampling_is_finite(total)) {
        const float inv_total = 1.0f / total;
        if (tid < N) {
            const uint kept = sh_kept;
            tg_probs[tid] = (tid < kept)
                ? (tg_probs[tid] * inv_total)
                : 0.0f;
        }
    } else {
        if (tid == 0u) {
            for (uint j = 0u; j < N; ++j) {
                tg_probs[j] = (j == 0u) ? 1.0f : 0.0f;
            }
            sh_kept = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong out_base = ulong(row) * ulong(N);
    if (tid == 0u) {
        const uint kept = sh_kept;
        const bool topk_unsupported =
            (top_k > 0u && top_k < vocab_size && top_k > N);
        const uint exact = (!topk_unsupported && !has_pos_inf_or_overflow &&
            (sh_boundary_ambiguous == 0u) &&
            (sh_supported != 0u)) ? 1u : 0u;
        out_len[row] = kept;
        out_exact[row] = exact;
    }

    if (tid < N) {
        const uint kept = sh_kept;
        if (tid < kept) {
            out_ids[out_base + tid] = cand_id[tid];
            out_probs[out_base + tid] = tg_probs[tid];
        } else {
            out_ids[out_base + tid] = 0u;
            out_probs[out_base + tid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// v41_softmax_row_norm_f32: exact per-row softmax max and compensated exp sum.
//
// Grid: (1, rows, 1), threadgroup: (1024, 1, 1) (32 simdgroups).
// out_max[row] is the raw (unscaled) row max; out_sum_exp[row] is
// sum_v exp((logit[row, v] - out_max[row]) * inv_temps[row]) accumulated with
// Neumaier compensated summation per thread and across the whole threadgroup.
// Non-finite max / non-finite scaled max / empty vocab / non-finite exp sum
// write NAN to out_sum_exp to request the lossless CPU fallback.
// ---------------------------------------------------------------------------

struct V41CompSum {
    float hi;
    float lo;
};

inline V41CompSum v41_comp_add(V41CompSum s, float x) {
    const float t = s.hi + x;
    if (fabs(s.hi) >= fabs(x)) {
        s.lo += (s.hi - t) + x;
    } else {
        s.lo += (x - t) + s.hi;
    }
    s.hi = t;
    return s;
}

inline bool v41_softmax_is_nan(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline float v41_softmax_max_candidate(float x) {
    return v41_softmax_is_nan(x) ? -INFINITY : x;
}

inline float v41_softmax_exp_term(
    float logit,
    float max_val,
    float inv_temp)
{
    if (!v41_sampling_is_finite(logit)) {
        return 0.0f;
    }
    return metal::precise::exp((logit - max_val) * inv_temp);
}

kernel void v41_softmax_row_norm_f32(
    const device float* logits [[buffer(0)]],
    const device float* inv_temps [[buffer(1)]],
    device float* out_max [[buffer(2)]],
    device float* out_sum_exp [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& vocab [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_red[32];
    threadgroup float sh_hi[1024];
    threadgroup float sh_lo[1024];

    const uint row = gid.y;
    if (row >= rows) return;
    const device float* row_logits =
        logits + ulong(row) * ulong(vocab);
    const float inv_temp = inv_temps[row];
    if (vocab == 0u ||
        !v41_sampling_is_finite(inv_temp) ||
        !(inv_temp > 0.0f)) {
        if (tid == 0u) {
            out_max[row] = as_type<float>(0x7FC00000u);
            out_sum_exp[row] = as_type<float>(0x7FC00000u);
        }
        return;
    }

    // Pass 1: raw row max (NaN treated as -INFINITY, +/-Inf kept).
    float local_max = -INFINITY;
    const uint n4 = vocab >> 2u;
    for (uint i = tid; i < n4; i += 1024u) {
        const uint v = i << 2u;
        const float4 x = float4(
            row_logits[v],
            row_logits[v + 1u],
            row_logits[v + 2u],
            row_logits[v + 3u]);
        local_max = max(local_max, v41_softmax_max_candidate(x.x));
        local_max = max(local_max, v41_softmax_max_candidate(x.y));
        local_max = max(local_max, v41_softmax_max_candidate(x.z));
        local_max = max(local_max, v41_softmax_max_candidate(x.w));
    }
    for (uint v = (n4 << 2u) + tid; v < vocab; v += 1024u) {
        local_max = max(local_max, v41_softmax_max_candidate(row_logits[v]));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) {
        tg_red[sg] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = simd_max(tg_red[lane]);
    if (!v41_sampling_is_finite(global_max) ||
        !v41_sampling_is_finite(global_max * inv_temp)) {
        if (tid == 0u) {
            out_max[row] = global_max;
            out_sum_exp[row] = as_type<float>(0x7FC00000u);
        }
        return;
    }

    // Pass 2: compensated sum_v exp((logit - max) * inv_temp).
    V41CompSum acc = {0.0f, 0.0f};
    for (uint i = tid; i < n4; i += 1024u) {
        const uint v = i << 2u;
        const float4 x = float4(
            row_logits[v],
            row_logits[v + 1u],
            row_logits[v + 2u],
            row_logits[v + 3u]);
        acc = v41_comp_add(
            acc,
            v41_softmax_exp_term(x.x, global_max, inv_temp));
        acc = v41_comp_add(
            acc,
            v41_softmax_exp_term(x.y, global_max, inv_temp));
        acc = v41_comp_add(
            acc,
            v41_softmax_exp_term(x.z, global_max, inv_temp));
        acc = v41_comp_add(
            acc,
            v41_softmax_exp_term(x.w, global_max, inv_temp));
    }
    for (uint v = (n4 << 2u) + tid; v < vocab; v += 1024u) {
        acc = v41_comp_add(
            acc,
            v41_softmax_exp_term(row_logits[v], global_max, inv_temp));
    }
    sh_hi[tid] = acc.hi;
    sh_lo[tid] = acc.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 512u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            V41CompSum merged = { sh_hi[tid], sh_lo[tid] };
            merged = v41_comp_add(merged, sh_hi[tid + stride]);
            merged = v41_comp_add(merged, sh_lo[tid + stride]);
            sh_hi[tid] = merged.hi;
            sh_lo[tid] = merged.lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float total = sh_hi[0] + sh_lo[0];
        out_max[row] = global_max;
        out_sum_exp[row] =
            (total > 0.0f && v41_sampling_is_finite(total))
                ? total
                : as_type<float>(0x7FC00000u);
    }
}

// ---------------------------------------------------------------------------
// v41_softmax_sample_residual_f32: sample ONE token from a single logits row.
//
// Grid: (1, 1, 1), threadgroup: (1024, 1, 1) (32 simdgroups).
// q_len == 0: bonus draw from p(v) = exp((logit[v]-max_val)*inv_temp) *
//             inv_sum_exp.
// q_len > 0 : replacement residual draw from
//             w(v) = max(0, eta * p(v) - q(v)), where (q_ids, q_probs) is a
//             sparse support (unsorted is fine; unique ids required, up to
//             V41_RESIDUAL_Q_MAX = 512 entries).
// Pass 1 computes chunk sums of eta * p(v) with no inner-loop q checks, then
// subtracts sum_{q id in chunk} min(eta * p(id), q(id)) in a tiny second pass.
// A compensated 1024-chunk prefix sum yields the exact total mass and the
// unique winning chunk; only the winning thread scans its ~127 tokens in
// token order to pick the sampled token.
// If total mass is <= 0 / non-finite, q_len > V41_RESIDUAL_Q_MAX, or inputs
// are invalid, out_token[0] is 0xFFFFFFFF to request the CPU FP64 fallback.
// ---------------------------------------------------------------------------

constant constexpr uint V41_RESIDUAL_Q_MAX = 512u;
constant constexpr uint V41_RESIDUAL_TG_THREADS = 1024u;

inline float v41_residual_prob(
    float logit,
    float max_val,
    float inv_temp,
    float inv_sum_exp)
{
    if (!v41_sampling_is_finite(logit)) {
        return 0.0f;
    }
    const float d = (logit - max_val) * inv_temp;
    return metal::precise::exp(d) * inv_sum_exp;
}

kernel void v41_softmax_sample_residual_f32(
    const device float* logits_row [[buffer(0)]],
    const device uint* q_ids [[buffer(1)]],
    const device float* q_probs [[buffer(2)]],
    device uint* out_token [[buffer(3)]],
    device float* out_total_mass [[buffer(4)]],
    constant uint& vocab [[buffer(5)]],
    constant uint& q_len [[buffer(6)]],
    constant float& max_val [[buffer(7)]],
    constant float& inv_temp [[buffer(8)]],
    constant float& inv_sum_exp [[buffer(9)]],
    constant float& eta [[buffer(10)]],
    constant float& u_draw [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_q_ids[V41_RESIDUAL_Q_MAX];
    threadgroup float tg_q_probs[V41_RESIDUAL_Q_MAX];
    threadgroup float tg_q_delta[V41_RESIDUAL_Q_MAX];
    threadgroup float sh_chunk_hi[V41_RESIDUAL_TG_THREADS];
    threadgroup float sh_chunk_lo[V41_RESIDUAL_TG_THREADS];
    threadgroup float sh_prefix[V41_RESIDUAL_TG_THREADS + 1u];
    threadgroup uint sh_win;
    threadgroup float sh_target;
    threadgroup uint sh_min_q;
    threadgroup uint sh_max_q;

    if (tid == 0u) {
        out_token[0] = 0xFFFFFFFFu;
    }
    const bool eta_ok =
        (q_len == 0u) ||
        (v41_sampling_is_finite(eta) && eta >= 0.0f);
    if (vocab == 0u ||
        q_len > V41_RESIDUAL_Q_MAX ||
        !v41_sampling_is_finite(max_val) ||
        !v41_sampling_is_finite(inv_temp) ||
        !(inv_temp > 0.0f) ||
        !v41_sampling_is_finite(inv_sum_exp) ||
        !(inv_sum_exp > 0.0f) ||
        !eta_ok) {
        if (tid == 0u) {
            out_total_mass[0] = 0.0f;
        }
        return;
    }

    if (q_len > 0u) {
        if (tid < q_len) {
            tg_q_ids[tid] = q_ids[tid];
            const float raw = q_probs[tid];
            tg_q_probs[tid] =
                (v41_sampling_is_finite(raw) && raw > 0.0f) ? raw : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint mn = 0xFFFFFFFFu;
            uint mx = 0u;
            for (uint m = 0u; m < q_len; ++m) {
                const uint id = tg_q_ids[m];
                if (id < mn) mn = id;
                if (id > mx) mx = id;
            }
            sh_min_q = mn;
            sh_max_q = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Balanced contiguous partition of 0..vocab into 1024 chunks.
    const uint base = vocab / V41_RESIDUAL_TG_THREADS;
    const uint rem = vocab % V41_RESIDUAL_TG_THREADS;
    const uint c0 = tid * base + min(tid, rem);
    const uint clen = base + ((tid < rem) ? 1u : 0u);
    const uint c1 = c0 + clen;

    // Pass 1a: chunk sum of p(v) (bonus) or eta * p(v) (residual).
    V41CompSum raw_sum = {0.0f, 0.0f};
    for (uint v = c0; v < c1; ++v) {
        const float p = v41_residual_prob(
            logits_row[v], max_val, inv_temp, inv_sum_exp);
        const float term = (q_len == 0u) ? p : (eta * p);
        raw_sum = v41_comp_add(raw_sum, term);
    }
    sh_chunk_hi[tid] = raw_sum.hi;
    sh_chunk_lo[tid] = raw_sum.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q_len > 0u) {
        // Compute each q entry's min(eta*p(id), q(id)) once.
        if (tid < q_len) {
            const uint id = tg_q_ids[tid];
            float delta = 0.0f;
            if (id < vocab) {
                const float p = v41_residual_prob(
                    logits_row[id], max_val, inv_temp, inv_sum_exp);
                delta = fmin(eta * p, tg_q_probs[tid]);
            }
            tg_q_delta[tid] = delta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Subtract q deltas owned by this thread's chunk.
        V41CompSum corr = {0.0f, 0.0f};
        for (uint m = 0u; m < q_len; ++m) {
            const uint id = tg_q_ids[m];
            if (id >= c0 && id < c1) {
                corr = v41_comp_add(corr, tg_q_delta[m]);
            }
        }
        V41CompSum chunk = { sh_chunk_hi[tid], sh_chunk_lo[tid] };
        chunk = v41_comp_add(chunk, -corr.hi);
        chunk = v41_comp_add(chunk, -corr.lo);
        float cv = chunk.hi + chunk.lo;
        if (!(cv > 0.0f) || !v41_sampling_is_finite(cv)) cv = 0.0f;
        sh_chunk_hi[tid] = cv;
        sh_chunk_lo[tid] = 0.0f;
    } else {
        float cv = raw_sum.hi + raw_sum.lo;
        if (!(cv > 0.0f) || !v41_sampling_is_finite(cv)) cv = 0.0f;
        sh_chunk_hi[tid] = cv;
        sh_chunk_lo[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compensated prefix sum over the 1024 chunks + winning chunk selection.
    if (tid == 0u) {
        V41CompSum pref = {0.0f, 0.0f};
        sh_prefix[0] = 0.0f;
        for (uint i = 0u; i < V41_RESIDUAL_TG_THREADS; ++i) {
            pref = v41_comp_add(pref, sh_chunk_hi[i]);
            sh_prefix[i + 1u] = pref.hi + pref.lo;
        }
        const float total = pref.hi + pref.lo;
        out_total_mass[0] = total;
        if (!(total > 0.0f) || !v41_sampling_is_finite(total)) {
            sh_win = 0xFFFFFFFFu;
            sh_target = 0.0f;
        } else {
            float u = u_draw;
            if (!v41_sampling_is_finite(u) || u < 0.0f) u = 0.0f;
            if (u >= 1.0f) u = 0.99999994f;
            const float target = u * total;
            uint win = 0xFFFFFFFFu;
            for (uint i = 0u; i < V41_RESIDUAL_TG_THREADS; ++i) {
                if (sh_chunk_hi[i] > 0.0f && target < sh_prefix[i + 1u]) {
                    win = i;
                    break;
                }
            }
            if (win == 0xFFFFFFFFu) {
                for (uint i = V41_RESIDUAL_TG_THREADS; i > 0u; --i) {
                    if (sh_chunk_hi[i - 1u] > 0.0f) {
                        win = i - 1u;
                        break;
                    }
                }
            }
            sh_win = win;
            float local = target - sh_prefix[win];
            if (!(local >= 0.0f)) local = 0.0f;
            sh_target = local;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: only the winning thread scans its ~127 tokens in token order.
    if (tid == sh_win) {
        const float target_local = sh_target;
        V41CompSum run = {0.0f, 0.0f};
        uint last_pos = 0xFFFFFFFFu;
        bool found = false;
        for (uint v = c0; v < c1; ++v) {
            const float p = v41_residual_prob(
                logits_row[v], max_val, inv_temp, inv_sum_exp);
            float w = p;
            if (q_len > 0u) {
                float qv = 0.0f;
                if (v >= sh_min_q && v <= sh_max_q) {
                    for (uint m = 0u; m < q_len; ++m) {
                        if (tg_q_ids[m] == v) {
                            qv = tg_q_probs[m];
                            break;
                        }
                    }
                }
                w = eta * p - qv;
            }
            if (!(w > 0.0f)) w = 0.0f;
            if (w > 0.0f) {
                last_pos = v;
                run = v41_comp_add(run, w);
                if (target_local < run.hi + run.lo) {
                    out_token[0] = v;
                    found = true;
                    break;
                }
            }
        }
        if (!found && last_pos != 0xFFFFFFFFu) {
            out_token[0] = last_pos;
        }
    }
}

// ---------------------------------------------------------------------------
// DSpark fused pre-head HC mix + RMSNorm and 2-pass online-softmax top-64
// Markov sampling (with exact top-512 indirect fallback for wide nuclei).
// ---------------------------------------------------------------------------

constant constexpr uint V41_DSPARK_TOP_CAP = 64u;
constant constexpr uint V41_DSPARK_TILE_MAX_ROWS = 1024u;
constant constexpr uint V41_DSPARK_TILE_THREADS = 256u;
constant constexpr uint V41_DSPARK_TILE_SGS = V41_DSPARK_TILE_THREADS / 32u;
constant constexpr uint V41_DSPARK_MAX_TGS = 256u;
constant constexpr uint V41_DSPARK_MERGE_THREADS = 1024u;
constant constexpr uint V41_DSPARK_MERGE_SGS = V41_DSPARK_MERGE_THREADS / 32u;
constant constexpr uint V41_DSPARK_RADIX_BINS = 256u;
constant constexpr uint V41_DSPARK_FALLBACK_TGS = 64u;
constant constexpr uint V41_DSPARK_MAX_CANDS =
    V41_DSPARK_MAX_TGS * V41_DSPARK_TOP_CAP;

inline void dspark_store_bf16x8(
    device bfloat16_t* p,
    thread const float* vals)
{
    uint w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort lo = as_type<ushort>(bfloat16_t(vals[2 * i]));
        const ushort hi = as_type<ushort>(bfloat16_t(vals[2 * i + 1]));
        w[i] = uint(lo) | (uint(hi) << 16u);
    }
    *reinterpret_cast<device uint4*>(p) = uint4(w[0], w[1], w[2], w[3]);
}

inline float dspark_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + metal::precise::exp(-x));
    }
    const float e = metal::precise::exp(x);
    return e / (1.0f + e);
}

// Compute dot(markov_embed[tok], markov_head[row]) for up to 4 rows in one
// simdgroup, matching markov_head_add_stage1_max_f32 accumulation order.
inline void dspark_markov_dot4(
    const device bfloat16_t* markov_embed,
    const device bfloat16_t* markov_head,
    const ulong embed_base,
    const bool tok_valid,
    thread const float* xv256,
    const bool fast_rank256,
    const uint row0,
    const uint row_end,
    const uint rank,
    const uint lane,
    thread float* dots)
{
    const uint max_row = row_end - 1u;
    const device bfloat16_t* wrow[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = min(row0 + r, max_row);
        wrow[r] = markov_head + ulong(row) * ulong(rank);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tok_valid) {
        if (fast_rank256) {
            const uint k = lane * 8u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float wv[8];
                v41_sampling_load_bf16x8(wrow[r] + k, wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[r] = fma(xv256[j], wv[j], acc[r]);
                }
            }
        } else if ((rank & 7u) == 0u) {
            for (uint k = lane * 8u; k + 8u <= rank; k += 256u) {
                float xv[8];
                v41_sampling_load_bf16x8(markov_embed + embed_base + k, xv);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    float wv[8];
                    v41_sampling_load_bf16x8(wrow[r] + k, wv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[r] = fma(xv[j], wv[j], acc[r]);
                    }
                }
            }
        } else {
            for (uint k = lane; k < rank; k += 32u) {
                const float xv = float(markov_embed[embed_base + k]);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] = fma(xv, float(wrow[r][k]), acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        dots[r] = simd_sum(acc[r]);
    }
}

// Single-pass fused HC pre-mix + RMSNorm that writes BOTH the pre-norm BF16
// hidden state (required by confidence_head and public propose_hidden) and the
// normalized BF16 hidden state (required by the LM head).
// Grid: (T, 1, 1), threadgroup: (1024, 1, 1). Requires hc_mult == 4,
// D % 8 == 0, and D <= 8192.
kernel void dspark_hc_pre_mix_and_norm_bf16(
    const device bfloat16_t* h [[buffer(0)]],
    const device float* pre [[buffer(1)]],
    const device bfloat16_t* norm_w [[buffer(2)]],
    device bfloat16_t* pre_out [[buffer(3)]],
    device bfloat16_t* norm_out [[buffer(4)]],
    constant uint& T [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partials[32];
    const uint row = gid.x;
    if (row >= T || D == 0u || D > 8192u || (D & 7u) != 0u) return;

    const float p0 = pre[ulong(row) * 4ul + 0ul];
    const float p1 = pre[ulong(row) * 4ul + 1ul];
    const float p2 = pre[ulong(row) * 4ul + 2ul];
    const float p3 = pre[ulong(row) * 4ul + 3ul];

    const uint chunks = D >> 3;
    const bool active = tid < chunks;
    float vals[8];
    float nw[8];
    float sumsq = 0.0f;
    if (active) {
        const uint d0 = tid * 8u;
        const ulong base0 = ulong(row) * 4ul * ulong(D) + ulong(d0);
        float v0[8], v1[8], v2[8], v3[8];
        v41_sampling_load_bf16x8(h + base0, v0);
        v41_sampling_load_bf16x8(h + base0 + ulong(D), v1);
        v41_sampling_load_bf16x8(h + base0 + 2ul * ulong(D), v2);
        v41_sampling_load_bf16x8(h + base0 + 3ul * ulong(D), v3);
        v41_sampling_load_bf16x8(norm_w + d0, nw);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float mixed = p0 * v0[i] + p1 * v1[i] + p2 * v2[i] + p3 * v3[i];
            mixed = float(bfloat16_t(mixed));
            vals[i] = mixed;
            sumsq = fma(mixed, mixed, sumsq);
        }
        dspark_store_bf16x8(
            pre_out + ulong(row) * ulong(D) + ulong(d0), vals);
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
    const float rstd = 1.0f / metal::precise::sqrt(total / float(D) + eps);
    if (active) {
        float nb[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            nb[i] = vals[i] * rstd * nw[i];
        }
        dspark_store_bf16x8(
            norm_out + ulong(row) * ulong(D) + ulong(tid * 8u), nb);
    }
}

// Pass 1 of fused DSpark Markov sampling:
//   - Looks up token_buf[token_slot] directly (no embed_lookup launch/barrier)
//   - Computes confidence_head sigmoid on tg == 0 (no separate launch/barrier)
//   - Streams markov_head[row_start..row_end] + base_logits in registers
//     without writing the 517 KB FP32 out_logits buffer
//   - Computes exact tile (max, sum_exp) in FP32
//   - Extracts the exact per-tile top-k_tile (k_tile <= 64) via 4-pass 8-bit
//     radix select + deterministic ascending-ID staging in threadgroup memory
// Grid: (num_tgs, 1, 1), threadgroup: (256, 1, 1), tile_size <= 1024.
kernel void dspark_markov_tile_topk64_f32(
    const device uint* token_buf [[buffer(0)]],
    const device bfloat16_t* markov_embed [[buffer(1)]],
    const device bfloat16_t* markov_head [[buffer(2)]],
    const device float* base_logits [[buffer(3)]],
    const device bfloat16_t* hidden [[buffer(4)]],
    const device bfloat16_t* confidence_proj [[buffer(5)]],
    device float* out_confs [[buffer(6)]],
    device float* tile_max [[buffer(7)]],
    device float* tile_sum [[buffer(8)]],
    device float* tile_cand_val [[buffer(9)]],
    device uint* tile_cand_id [[buffer(10)]],
    constant uint& vocab_size [[buffer(11)]],
    constant uint& rank [[buffer(12)]],
    constant uint& hidden_size [[buffer(13)]],
    constant uint& token_slot [[buffer(14)]],
    constant float& inv_temp [[buffer(15)]],
    constant uint& num_tgs [[buffer(16)]],
    constant uint& tile_size [[buffer(17)]],
    constant uint& k_tile [[buffer(18)]],
    constant uint& topk_denom [[buffer(19)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_vals[V41_DSPARK_TILE_MAX_ROWS];
    threadgroup uint sh_ids[V41_DSPARK_TILE_MAX_ROWS];
    threadgroup atomic_uint sh_hist[V41_DSPARK_RADIX_BINS];
    threadgroup float sh_red[V41_DSPARK_TILE_SGS];
    threadgroup uint sh_sg_gt[V41_DSPARK_TILE_SGS];
    threadgroup uint sh_sg_eq[V41_DSPARK_TILE_SGS];
    threadgroup uint sh_prefix;
    threadgroup uint sh_remaining;
    threadgroup uint sh_count_gt;
    threadgroup float sh_tile_max;

    const uint tg = gid.x;
    if (tg >= num_tgs || k_tile == 0u || k_tile > V41_DSPARK_TOP_CAP ||
        tile_size == 0u || tile_size > V41_DSPARK_TILE_MAX_ROWS) {
        return;
    }

    const uint tok = token_buf[token_slot];
    const bool tok_valid = tok < vocab_size;
    const ulong embed_base = ulong(tok) * ulong(rank);

    // Fuse confidence_head sigmoid into TG 0 so there is no extra launch or
    // barrier before the Markov scan (sh_red is synchronized before reuse).
    if (tg == 0u) {
        const uint k_total = hidden_size + rank;
        float cdot = 0.0f;
        for (uint k = tid; k < k_total; k += V41_DSPARK_TILE_THREADS) {
            float v = 0.0f;
            if (k < hidden_size) {
                v = float(hidden[k]);
            } else if (tok_valid) {
                v = float(markov_embed[embed_base + ulong(k - hidden_size)]);
            }
            cdot = fma(v, float(confidence_proj[k]), cdot);
        }
        cdot = simd_sum(cdot);
        if (lane == 0u) sh_red[sg] = cdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const float total =
                simd_sum((tid < V41_DSPARK_TILE_SGS) ? sh_red[tid] : 0.0f);
            if (tid == 0u) {
                out_confs[0] = dspark_sigmoid(total);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint row_start = tg * tile_size;
    const uint row_end = min(row_start + tile_size, vocab_size);
    const uint tile_n = (row_end > row_start) ? (row_end - row_start) : 0u;
    const ulong out_base = ulong(tg) * ulong(k_tile);

    if (tile_n == 0u) {
        if (tid == 0u) {
            tile_max[tg] = -INFINITY;
            tile_sum[tg] = 0.0f;
        }
        for (uint i = tid; i < k_tile; i += V41_DSPARK_TILE_THREADS) {
            tile_cand_val[out_base + i] = -INFINITY;
            tile_cand_id[out_base + i] = 0xFFFFFFFFu;
        }
        return;
    }

    const bool fast_rank256 = (rank == 256u);
    float xv256[8];
    if (fast_rank256 && tok_valid) {
        v41_sampling_load_bf16x8(
            markov_embed + embed_base + ulong(lane * 8u), xv256);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) xv256[j] = 0.0f;
    }

    float local_max = -INFINITY;
    for (uint base_local = sg * 4u; base_local < tile_n;
         base_local += V41_DSPARK_TILE_SGS * 4u) {
        float dots[4];
        dspark_markov_dot4(
            markov_embed,
            markov_head,
            embed_base,
            tok_valid,
            xv256,
            fast_rank256,
            row_start + base_local,
            row_end,
            rank,
            lane,
            dots);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint local_idx = base_local + r;
                if (local_idx < tile_n) {
                    const uint row = row_start + local_idx;
                    const float raw = dots[r] + base_logits[row];
                    const bool is_nan =
                        (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
                    const float val = is_nan ? -INFINITY : raw;
                    const float s = v41_sampling_scale(val, inv_temp);
                    sh_vals[local_idx] = s;
                    sh_ids[local_idx] = row;
                    if (s > local_max) local_max = s;
                }
            }
        }
    }

    if (lane == 0u) sh_red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float m = simd_max(
            (tid < V41_DSPARK_TILE_SGS) ? sh_red[tid] : -INFINITY);
        if (tid == 0u) sh_tile_max = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tg_max = sh_tile_max;

    if (!v41_sampling_is_finite(tg_max)) {
        if (tid == 0u) {
            tile_max[tg] = -INFINITY;
            tile_sum[tg] = 0.0f;
        }
        for (uint i = tid; i < k_tile; i += V41_DSPARK_TILE_THREADS) {
            tile_cand_val[out_base + i] = -INFINITY;
            tile_cand_id[out_base + i] = 0xFFFFFFFFu;
        }
        return;
    }

    if (topk_denom != 0u) {
        if (tid == 0u) {
            tile_max[tg] = tg_max;
            tile_sum[tg] = 0.0f;
        }
    } else {
        float tsum = 0.0f;
        for (uint i = tid; i < tile_n; i += V41_DSPARK_TILE_THREADS) {
            const float s = sh_vals[i];
            if (s > -INFINITY) {
                tsum += metal::precise::exp(s - tg_max);
            }
        }
        tsum = simd_sum(tsum);
        if (lane == 0u) sh_red[sg] = tsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const float total =
                simd_sum((tid < V41_DSPARK_TILE_SGS) ? sh_red[tid] : 0.0f);
            if (tid == 0u) {
                tile_max[tg] = tg_max;
                tile_sum[tg] = total;
            }
        }
    }

    if (tile_n <= k_tile) {
        for (uint i = tid; i < k_tile; i += V41_DSPARK_TILE_THREADS) {
            if (i < tile_n) {
                tile_cand_val[out_base + i] = sh_vals[i];
                tile_cand_id[out_base + i] = sh_ids[i];
            } else {
                tile_cand_val[out_base + i] = -INFINITY;
                tile_cand_id[out_base + i] = 0xFFFFFFFFu;
            }
        }
        return;
    }

    if (tid == 0u) {
        sh_prefix = 0u;
        sh_remaining = k_tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-pass 8-bit MSB radix select over sh_vals[0..tile_n) finds the exact
    // k_tile-th largest sortable key in threadgroup memory.
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint hs = min(shift + 8u, 31u);
        atomic_store_explicit(&sh_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = sh_prefix;
        const uint remaining = sh_remaining;
        for (uint i = tid; i < tile_n; i += V41_DSPARK_TILE_THREADS) {
            const uint key = v41_sampling_sort_key(sh_vals[i]);
            if (pass == 0u || (key >> hs) == prefix) {
                const uint digit = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(
                    &sh_hist[digit], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint higher = 0u;
            uint cutoff = 0u;
            for (int d = 255; d >= 0; --d) {
                const uint c = atomic_load_explicit(
                    &sh_hist[uint(d)], memory_order_relaxed);
                if (higher + c >= remaining) {
                    cutoff = uint(d);
                    break;
                }
                higher += c;
            }
            const uint new_rem = remaining - higher;
            sh_remaining = new_rem;
            sh_prefix = (prefix << 8u) | cutoff;
            if (pass == 3u) {
                sh_count_gt = k_tile - new_rem;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold_key = sh_prefix;
    const uint count_gt = sh_count_gt;
    const uint tie_need = sh_remaining;

    // Contiguous-range exclusive prefix sum keeps sh_ids strictly ascending
    // so ties at threshold_key deterministically pick the lowest token IDs.
    const uint sub =
        (tile_n + V41_DSPARK_TILE_THREADS - 1u) / V41_DSPARK_TILE_THREADS;
    const uint t0 = min(tid * sub, tile_n);
    const uint t1 = min(t0 + sub, tile_n);
    uint c_gt = 0u;
    uint c_eq = 0u;
    for (uint i = t0; i < t1; ++i) {
        const uint key = v41_sampling_sort_key(sh_vals[i]);
        if (key > threshold_key) {
            c_gt += 1u;
        } else if (key == threshold_key) {
            c_eq += 1u;
        }
    }
    const uint ex_gt_lane = simd_prefix_exclusive_sum(c_gt);
    const uint ex_eq_lane = simd_prefix_exclusive_sum(c_eq);
    const uint sg_tot_gt = simd_sum(c_gt);
    const uint sg_tot_eq = simd_sum(c_eq);
    if (lane == 0u) {
        sh_sg_gt[sg] = sg_tot_gt;
        sh_sg_eq[sg] = sg_tot_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off_gt = 0u;
    uint sg_off_eq = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_off_gt += sh_sg_gt[s];
        sg_off_eq += sh_sg_eq[s];
    }
    uint p_gt = sg_off_gt + ex_gt_lane;
    uint p_eq = sg_off_eq + ex_eq_lane;
    for (uint i = t0; i < t1; ++i) {
        const float sv = sh_vals[i];
        const uint key = v41_sampling_sort_key(sv);
        if (key > threshold_key) {
            if (p_gt < count_gt) {
                tile_cand_val[out_base + p_gt] = sv;
                tile_cand_id[out_base + p_gt] = sh_ids[i];
            }
            p_gt += 1u;
        } else if (key == threshold_key) {
            if (p_eq < tie_need) {
                const uint slot = count_gt + p_eq;
                if (slot < k_tile) {
                    tile_cand_val[out_base + slot] = sv;
                    tile_cand_id[out_base + slot] = sh_ids[i];
                }
            }
            p_eq += 1u;
        }
    }
}

// Pass 2 of fused DSpark Markov sampling:
//   - Reduces exact global_max and global_sum_exp across tile partials
//   - Runs register-cached 4-pass 8-bit radix select over num_tgs * k_tile
//     (<= 16,384) candidates to extract the exact global top-k_tile (<= 64)
//   - Sorts the <= 64 winners in a single simdgroup and checks exactness
//   - Fast path: writes sampled token + sparse q_ids/q_probs/q_len and zeroes
//     indirect fallback args
//   - Rare fallback path (wide >64 nucleus or top_k > 64): writes meta, clears
//     fb_hist/fb_fast_count, and populates indirect args for exact top-512
// Grid: (1, 1, 1), threadgroup: (1024, 1, 1).
kernel void dspark_markov_merge_sample_topk64_f32(
    const device float* tile_max [[buffer(0)]],
    const device float* tile_sum [[buffer(1)]],
    const device float* tile_cand_val [[buffer(2)]],
    const device uint* tile_cand_id [[buffer(3)]],
    device uint* out_tokens [[buffer(4)]],
    device uint* out_q_ids [[buffer(5)]],
    device float* out_q_probs [[buffer(6)]],
    device uint* out_q_len [[buffer(7)]],
    device uint* fb_meta [[buffer(8)]],
    device uint* indirect_stage1 [[buffer(9)]],
    device uint* indirect_finalize [[buffer(10)]],
    device atomic_uint* fb_hist [[buffer(11)]],
    device atomic_uint* fb_fast_count [[buffer(12)]],
    const device float* uniforms [[buffer(13)]],
    constant uint& vocab_size [[buffer(14)]],
    constant uint& num_tgs [[buffer(15)]],
    constant uint& k_tile [[buffer(16)]],
    constant uint& out_token_slot [[buffer(17)]],
    constant uint& out_q_row [[buffer(18)]],
    constant uint& top_k [[buffer(19)]],
    constant float& top_p [[buffer(20)]],
    constant float& min_p [[buffer(21)]],
    constant uint& uniform_idx [[buffer(22)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint sh_hist[V41_DSPARK_RADIX_BINS];
    threadgroup float sh_win_val[V41_DSPARK_TOP_CAP];
    threadgroup uint sh_win_id[V41_DSPARK_TOP_CAP];
    threadgroup float sh_probs[V41_DSPARK_TOP_CAP];
    threadgroup float sh_red[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_sg_gt[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_sg_eq[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_prefix;
    threadgroup uint sh_remaining;
    threadgroup uint sh_count_gt;
    threadgroup float sh_global_max;
    threadgroup float sh_global_sum_exp;
    threadgroup uint sh_kept;
    threadgroup uint sh_fast_ok;

    if (vocab_size == 0u || num_tgs == 0u || num_tgs > V41_DSPARK_MAX_TGS ||
        k_tile == 0u || k_tile > V41_DSPARK_TOP_CAP) {
        return;
    }

    const uint K_OUT = V41_SAMPLE_Q_K;
    const ulong q_base = ulong(out_q_row) * ulong(K_OUT);
    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= K_OUT);

    // Exact global_max over tile partials.
    float m_loc = (tid < num_tgs) ? tile_max[tid] : -INFINITY;
    m_loc = simd_max(m_loc);
    if (lane == 0u) sh_red[sg] = m_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float gm = simd_max(sh_red[tid]);
        if (tid == 0u) sh_global_max = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = sh_global_max;

    if (!v41_sampling_is_finite(global_max)) {
        if (tid == 0u) {
            out_tokens[out_token_slot] = 0u;
            out_q_len[out_q_row] = 1u;
            out_q_ids[q_base] = 0u;
            out_q_probs[q_base] = 1.0f;
            indirect_stage1[0] = 0u;
            indirect_stage1[1] = 0u;
            indirect_stage1[2] = 0u;
            indirect_finalize[0] = 0u;
            indirect_finalize[1] = 0u;
            indirect_finalize[2] = 0u;
        }
        if (tid > 0u && tid < K_OUT) {
            out_q_ids[q_base + tid] = 0u;
            out_q_probs[q_base + tid] = 0.0f;
        }
        return;
    }

    // Exact online-softmax merge for global_sum_exp when !topk_denom.
    float gsum = 0.0f;
    if (!topk_denom) {
        float s_loc = 0.0f;
        if (tid < num_tgs) {
            const float tm = tile_max[tid];
            const float ts = tile_sum[tid];
            if (ts > 0.0f && v41_sampling_is_finite(tm)) {
                s_loc = ts * metal::precise::exp(tm - global_max);
            }
        }
        s_loc = simd_sum(s_loc);
        if (lane == 0u) sh_red[sg] = s_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const float total = simd_sum(sh_red[tid]);
            if (tid == 0u) sh_global_sum_exp = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gsum = sh_global_sum_exp;
    }

    const uint n_cand = num_tgs * k_tile;
    const uint keep_k = min(k_tile, vocab_size);

    if (n_cand <= keep_k) {
        if (tid < V41_DSPARK_TOP_CAP) {
            if (tid < n_cand) {
                sh_win_val[tid] = tile_cand_val[tid];
                sh_win_id[tid] = tile_cand_id[tid];
            } else {
                sh_win_val[tid] = -INFINITY;
                sh_win_id[tid] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        const uint sub =
            (n_cand + V41_DSPARK_MERGE_THREADS - 1u) / V41_DSPARK_MERGE_THREADS;
        const uint t0 = min(tid * sub, n_cand);
        const uint t1 = min(t0 + sub, n_cand);
        const uint cnt = t1 - t0;

        float rv[16];
        uint rk[16];
        for (uint j = 0u; j < cnt; ++j) {
            const float v = tile_cand_val[t0 + j];
            rv[j] = v;
            rk[j] = v41_sampling_sort_key(v);
        }

        if (tid == 0u) {
            sh_prefix = 0u;
            sh_remaining = keep_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint hs = min(shift + 8u, 31u);
            if (tid < V41_DSPARK_RADIX_BINS) {
                atomic_store_explicit(&sh_hist[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint prefix = sh_prefix;
            const uint remaining = sh_remaining;
            for (uint j = 0u; j < cnt; ++j) {
                const uint key = rk[j];
                if (pass == 0u || (key >> hs) == prefix) {
                    const uint digit = (key >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(
                        &sh_hist[digit], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint higher = 0u;
                uint cutoff = 0u;
                for (int d = 255; d >= 0; --d) {
                    const uint c = atomic_load_explicit(
                        &sh_hist[uint(d)], memory_order_relaxed);
                    if (higher + c >= remaining) {
                        cutoff = uint(d);
                        break;
                    }
                    higher += c;
                }
                const uint new_rem = remaining - higher;
                sh_remaining = new_rem;
                sh_prefix = (prefix << 8u) | cutoff;
                if (pass == 3u) {
                    sh_count_gt = keep_k - new_rem;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint threshold_key = sh_prefix;
        const uint count_gt = sh_count_gt;
        const uint tie_need = sh_remaining;

        uint c_gt = 0u;
        uint c_eq = 0u;
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = rk[j];
            if (key > threshold_key) {
                c_gt += 1u;
            } else if (key == threshold_key) {
                c_eq += 1u;
            }
        }
        const uint ex_gt_lane = simd_prefix_exclusive_sum(c_gt);
        const uint ex_eq_lane = simd_prefix_exclusive_sum(c_eq);
        const uint sg_tot_gt = simd_sum(c_gt);
        const uint sg_tot_eq = simd_sum(c_eq);
        if (lane == 0u) {
            sh_sg_gt[sg] = sg_tot_gt;
            sh_sg_eq[sg] = sg_tot_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off_gt = 0u;
        uint sg_off_eq = 0u;
        for (uint s = 0u; s < sg; ++s) {
            sg_off_gt += sh_sg_gt[s];
            sg_off_eq += sh_sg_eq[s];
        }
        uint p_gt = sg_off_gt + ex_gt_lane;
        uint p_eq = sg_off_eq + ex_eq_lane;
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = rk[j];
            if (key > threshold_key) {
                if (p_gt < count_gt) {
                    sh_win_val[p_gt] = rv[j];
                    sh_win_id[p_gt] = tile_cand_id[t0 + j];
                }
                p_gt += 1u;
            } else if (key == threshold_key) {
                if (p_eq < tie_need) {
                    const uint slot = count_gt + p_eq;
                    if (slot < keep_k) {
                        sh_win_val[slot] = rv[j];
                        sh_win_id[slot] = tile_cand_id[t0 + j];
                    }
                }
                p_eq += 1u;
            }
        }
        if (tid >= keep_k && tid < V41_DSPARK_TOP_CAP) {
            sh_win_val[tid] = -INFINITY;
            sh_win_id[tid] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Single-simdgroup bitonic sort of 64 entries descending by value, ties
    // broken by lower token id.
    if (tid < 32u) {
        for (uint k = 2u; k <= V41_DSPARK_TOP_CAP; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = sh_win_val[i0];
                const float v1 = sh_win_val[i1];
                const uint id0 = sh_win_id[i0];
                const uint id1 = sh_win_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    sh_win_val[i0] = v1;
                    sh_win_val[i1] = v0;
                    sh_win_id[i0] = id1;
                    sh_win_id[i1] = id0;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < V41_DSPARK_TOP_CAP) {
        float e = 0.0f;
        if (tid < keep_k && sh_win_val[tid] > -INFINITY) {
            e = metal::precise::exp(sh_win_val[tid] - global_max);
        }
        sh_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const bool denom_exact = (top_k == 0u) || (top_k >= vocab_size) ||
            (top_k <= V41_DSPARK_TOP_CAP);
        float denom = gsum;
        if (topk_denom && top_k <= V41_DSPARK_TOP_CAP) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += sh_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            denom_exact && (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
            sh_probs[j] = (j < keep_k && denom_ok)
                ? (sh_probs[j] / denom)
                : 0.0f;
        }
        const float raw_p0 = sh_probs[0];
        const float raw_p_last = sh_probs[V41_DSPARK_TOP_CAP - 1u];

        if (top_k > 0u) {
            for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                if (j >= top_k) sh_probs[j] = 0.0f;
            }
        }

        float cum_after_topp = 0.0f;
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                float p = sh_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                sh_probs[j] = p;
                cum += p;
            }
            cum_after_topp = cum;
        }

        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = sh_probs[0] * min_p;
            for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                if (sh_probs[j] < cutoff) sh_probs[j] = 0.0f;
            }
        }

        const bool cond_vocab = (vocab_size <= V41_DSPARK_TOP_CAP);
        const bool cond_topk = (top_k > 0u) && (top_k <= V41_DSPARK_TOP_CAP);
        const bool cond_topp = denom_exact && (top_p < 1.0f) &&
            ((top_p <= 0.0f && raw_p0 > 0.0f) ||
             (cum_after_topp >= top_p + 1e-5f));
        const bool cond_minp = denom_exact && (min_p > 0.0f) &&
            v41_sampling_is_finite(min_p) &&
            (raw_p_last < min_p * raw_p0 * (1.0f - 1e-5f));
        const bool fast_ok = cond_vocab || cond_topk ||
            (!denom_ok && denom_exact) || cond_topp || cond_minp;

        if (fast_ok) {
            uint kept = 0u;
            float sum = 0.0f;
            for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                const float p = sh_probs[j];
                if (p > 0.0f) {
                    sum += p;
                    kept = j + 1u;
                } else {
                    sh_probs[j] = 0.0f;
                }
            }
            uint sampled_token = 0u;
            if (!(sum > 0.0f) || !v41_sampling_is_finite(sum)) {
                for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                    sh_probs[j] = 0.0f;
                }
                sh_probs[0] = 1.0f;
                kept = 1u;
                sampled_token = sh_win_id[0];
            } else {
                const float inv_sum = 1.0f / sum;
                for (uint j = 0u; j < V41_DSPARK_TOP_CAP; ++j) {
                    sh_probs[j] = (j < kept) ? (sh_probs[j] * inv_sum) : 0.0f;
                }
                const float u = uniforms[uniform_idx];
                float cdf = 0.0f;
                uint picked = kept - 1u;
                for (uint j = 0u; j < kept; ++j) {
                    cdf += sh_probs[j];
                    if (u < cdf) {
                        picked = j;
                        break;
                    }
                }
                sampled_token = sh_win_id[picked];
            }
            out_tokens[out_token_slot] = sampled_token;
            out_q_len[out_q_row] = kept;
            indirect_stage1[0] = 0u;
            indirect_stage1[1] = 0u;
            indirect_stage1[2] = 0u;
            indirect_finalize[0] = 0u;
            indirect_finalize[1] = 0u;
            indirect_finalize[2] = 0u;
            sh_kept = kept;
            sh_fast_ok = 1u;
        } else {
            fb_meta[0] = as_type<uint>(global_max);
            fb_meta[1] = as_type<uint>(gsum);
            indirect_stage1[0] = V41_DSPARK_FALLBACK_TGS;
            indirect_stage1[1] = 1u;
            indirect_stage1[2] = 1u;
            indirect_finalize[0] = 1u;
            indirect_finalize[1] = 1u;
            indirect_finalize[2] = 1u;
            sh_kept = 0u;
            sh_fast_ok = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh_fast_ok != 0u) {
        if (tid < K_OUT) {
            const uint kept = sh_kept;
            if (tid < kept) {
                out_q_ids[q_base + tid] = sh_win_id[tid];
                out_q_probs[q_base + tid] = sh_probs[tid];
            } else {
                out_q_ids[q_base + tid] = 0u;
                out_q_probs[q_base + tid] = 0.0f;
            }
        }
    } else {
        if (tid < V41_SAMPLE_HIST_BINS) {
            atomic_store_explicit(&fb_hist[tid], 0u, memory_order_relaxed);
        }
        if (tid == 0u) {
            atomic_store_explicit(&fb_fast_count[0], 0u, memory_order_relaxed);
        }
    }
}

// Rare indirect fallback stage 1 (dispatched with (0,0,0) on the fast path,
// (64,1,1) when >64 nucleus tokens or top_k > 64): writes out_logits,
// accumulates the 511-bin delta histogram, and stages bin < 160 candidates.
kernel void dspark_markov_fallback_stage1_f32(
    const device uint* token_buf [[buffer(0)]],
    const device bfloat16_t* markov_embed [[buffer(1)]],
    const device bfloat16_t* markov_head [[buffer(2)]],
    const device float* base_logits [[buffer(3)]],
    device float* out_logits [[buffer(4)]],
    const device uint* fb_meta [[buffer(5)]],
    device atomic_uint* fb_hist [[buffer(6)]],
    device atomic_uint* fb_fast_count [[buffer(7)]],
    device float* fb_cand_val [[buffer(8)]],
    device uint* fb_cand_id [[buffer(9)]],
    constant uint& vocab_size [[buffer(10)]],
    constant uint& rank [[buffer(11)]],
    constant uint& token_slot [[buffer(12)]],
    constant float& inv_temp [[buffer(13)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[V41_SAMPLE_HIST_BINS];

    const float global_max = as_type<float>(fb_meta[0]);
    if (!v41_sampling_is_finite(global_max) || vocab_size == 0u) return;

    for (uint i = tid; i < V41_SAMPLE_HIST_BINS;
         i += V41_DSPARK_TILE_THREADS) {
        atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok = token_buf[token_slot];
    const bool tok_valid = tok < vocab_size;
    const ulong embed_base = ulong(tok) * ulong(rank);
    const bool fast_rank256 = (rank == 256u);
    float xv256[8];
    if (fast_rank256 && tok_valid) {
        v41_sampling_load_bf16x8(
            markov_embed + embed_base + ulong(lane * 8u), xv256);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) xv256[j] = 0.0f;
    }

    float dummy_sum = 0.0f;
    float dummy_fast = 0.0f;
    const uint gsg = gid.x * V41_DSPARK_TILE_SGS + sg;
    const uint stride = V41_DSPARK_FALLBACK_TGS * V41_DSPARK_TILE_SGS * 4u;
    for (uint base = gsg * 4u; base < vocab_size; base += stride) {
        float dots[4];
        dspark_markov_dot4(
            markov_embed,
            markov_head,
            embed_base,
            tok_valid,
            xv256,
            fast_rank256,
            base,
            vocab_size,
            rank,
            lane,
            dots);
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const uint row = base + r;
                if (row < vocab_size) {
                    const float raw = dots[r] + base_logits[row];
                    const bool is_nan =
                        (as_type<uint>(raw) & 0x7FFFFFFFu) > 0x7F800000u;
                    const float val = is_nan ? -INFINITY : raw;
                    out_logits[row] = val;
                    const float s = v41_sampling_scale(val, inv_temp);
                    v41_sampling_stage2_consume(
                        row,
                        s,
                        global_max,
                        true,
                        0u,
                        dummy_sum,
                        dummy_fast,
                        tg_hist,
                        fb_fast_count,
                        fb_cand_val,
                        fb_cand_id);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < V41_SAMPLE_HIST_BINS;
         b += V41_DSPARK_TILE_THREADS) {
        const uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&fb_hist[b], c, memory_order_relaxed);
        }
    }
}

// Rare indirect fallback finalize (dispatched with (0,0,0) on the fast path,
// (1,1,1) otherwise): stages the exact top-512 candidates (either directly from
// bin < 160 staging or via exact in-TG 4-pass 8-bit radix select over
// out_logits), bitonic-sorts 1024 entries, and applies exact top_k / top_p /
// min_p / renorm / CDF sampling matching sample_topk_nucleus_finalize_f32.
kernel void dspark_markov_fallback_finalize_f32(
    const device float* logits [[buffer(0)]],
    const device uint* fb_meta [[buffer(1)]],
    device atomic_uint* fb_hist [[buffer(2)]],
    device atomic_uint* fb_fast_count [[buffer(3)]],
    const device float* fb_cand_val [[buffer(4)]],
    const device uint* fb_cand_id [[buffer(5)]],
    device uint* out_tokens [[buffer(6)]],
    device uint* out_q_ids [[buffer(7)]],
    device float* out_q_probs [[buffer(8)]],
    device uint* out_q_len [[buffer(9)]],
    const device float* uniforms [[buffer(10)]],
    constant uint& vocab_size [[buffer(11)]],
    constant float& inv_temp [[buffer(12)]],
    constant uint& out_token_slot [[buffer(13)]],
    constant uint& out_q_row [[buffer(14)]],
    constant uint& top_k [[buffer(15)]],
    constant float& top_p [[buffer(16)]],
    constant float& min_p [[buffer(17)]],
    constant uint& uniform_idx [[buffer(18)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float cand_val[V41_SAMPLE_STAGE];
    threadgroup uint cand_id[V41_SAMPLE_STAGE];
    threadgroup float tg_probs[V41_SAMPLE_Q_K];
    threadgroup atomic_uint tg_rhist[V41_DSPARK_RADIX_BINS];
    threadgroup uint sh_sg0[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_sg1[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_sg2[V41_DSPARK_MERGE_SGS];
    threadgroup uint sh_bcut;
    threadgroup uint sh_before;
    threadgroup uint sh_valid;
    threadgroup uint sh_active;
    threadgroup uint sh_need_total;
    threadgroup uint sh_prefix;
    threadgroup uint sh_remaining;
    threadgroup uint sh_use_fast;
    threadgroup uint sh_kept;

    const uint K = V41_SAMPLE_Q_K;
    const uint STAGE = V41_SAMPLE_STAGE;
    const float global_max = as_type<float>(fb_meta[0]);
    const float global_sum_exp = as_type<float>(fb_meta[1]);
    if (!v41_sampling_is_finite(global_max) || vocab_size == 0u) {
        return;
    }

    const bool topk_denom =
        (top_k > 0u) && (top_k < vocab_size) && (top_k <= K);

    if (tid == 0u) {
        const uint n_fast = atomic_load_explicit(
            &fb_fast_count[0], memory_order_relaxed);
        const uint keep_n = min(K, vocab_size);
        const uint need_n = (top_k > 0u) ? min(keep_n, top_k) : keep_n;
        bool use_fast = false;
        if (n_fast <= STAGE) {
            if (n_fast >= need_n) {
                use_fast = true;
            } else if (n_fast > 0u && !topk_denom && min_p >= 5e-5f &&
                       v41_sampling_is_finite(min_p)) {
                use_fast = true;
            }
        }
        sh_use_fast = use_fast ? 1u : 0u;
        if (use_fast) {
            sh_valid = n_fast;
            sh_bcut = V41_SAMPLE_FAST_BINS;
            sh_before = n_fast;
            sh_active = 0u;
            sh_need_total = 0u;
        } else {
            uint acc = 0u;
            uint bcut = 511u;
            uint before = 0u;
            uint count_cut = 0u;
            for (uint b = 0u; b < V41_SAMPLE_HIST_BINS; ++b) {
                const uint c = atomic_load_explicit(
                    &fb_hist[b], memory_order_relaxed);
                if (acc + c >= K) {
                    bcut = b;
                    before = acc;
                    count_cut = c;
                    break;
                }
                acc += c;
            }
            if (bcut == 511u) {
                before = acc;
                count_cut = vocab_size - acc;
            }
            const uint cap = (before < STAGE) ? (STAGE - before) : 0u;
            const uint lim = min(K, vocab_size);
            const uint need_total = (lim > before) ? (lim - before) : 0u;
            const bool active = (count_cut > cap) && (need_total > 0u);
            sh_bcut = bcut;
            sh_before = before;
            sh_active = active ? 1u : 0u;
            sh_need_total = need_total;
            sh_valid = active ? (before + need_total) : (before + count_cut);
            sh_prefix = 0u;
            sh_remaining = need_total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint valid = sh_valid;
    if (sh_use_fast != 0u) {
        if (tid < STAGE) {
            if (tid < valid) {
                cand_val[tid] = fb_cand_val[tid];
                cand_id[tid] = fb_cand_id[tid];
            } else {
                cand_val[tid] = -INFINITY;
                cand_id[tid] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid < STAGE) {
            cand_val[tid] = -INFINITY;
            cand_id[tid] = 0xFFFFFFFFu;
        }
        const uint bcut = sh_bcut;
        const uint before = sh_before;
        const uint active = sh_active;
        const uint need_total = sh_need_total;

        if (active != 0u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint shift = 24u - pass * 8u;
                const uint hs = min(shift + 8u, 31u);
                if (tid < V41_DSPARK_RADIX_BINS) {
                    atomic_store_explicit(
                        &tg_rhist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = sh_prefix;
                const uint remaining = sh_remaining;
                for (uint v = tid; v < vocab_size;
                     v += V41_DSPARK_MERGE_THREADS) {
                    const float s = v41_sampling_scale(logits[v], inv_temp);
                    if (v41_sampling_bin(global_max, s) == bcut) {
                        const uint key = v41_sampling_sort_key(s);
                        if (pass == 0u || (key >> hs) == prefix) {
                            const uint digit = (key >> shift) & 0xFFu;
                            atomic_fetch_add_explicit(
                                &tg_rhist[digit], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint higher = 0u;
                    uint cutoff = 0u;
                    for (int d = 255; d >= 0; --d) {
                        const uint c = atomic_load_explicit(
                            &tg_rhist[uint(d)], memory_order_relaxed);
                        if (higher + c >= remaining) {
                            cutoff = uint(d);
                            break;
                        }
                        higher += c;
                    }
                    sh_remaining = remaining - higher;
                    sh_prefix = (prefix << 8u) | cutoff;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const uint threshold_key = sh_prefix;
        const uint count_gt =
            (active != 0u) ? (need_total - sh_remaining) : 0u;
        const uint sub =
            (vocab_size + V41_DSPARK_MERGE_THREADS - 1u) /
            V41_DSPARK_MERGE_THREADS;
        const uint t0 = min(tid * sub, vocab_size);
        const uint t1 = min(t0 + sub, vocab_size);
        uint c0 = 0u;
        uint c1 = 0u;
        uint c2 = 0u;
        for (uint v = t0; v < t1; ++v) {
            const float s = v41_sampling_scale(logits[v], inv_temp);
            const uint cat = v41_sampling_slow_category(
                s, global_max, bcut, active, threshold_key);
            if (cat == 0u) c0 += 1u;
            else if (cat == 1u) c1 += 1u;
            else if (cat == 2u) c2 += 1u;
        }
        const uint ex0 = simd_prefix_exclusive_sum(c0);
        const uint ex1 = simd_prefix_exclusive_sum(c1);
        const uint ex2 = simd_prefix_exclusive_sum(c2);
        const uint s0 = simd_sum(c0);
        const uint s1 = simd_sum(c1);
        const uint s2 = simd_sum(c2);
        if (lane == 0u) {
            sh_sg0[sg] = s0;
            sh_sg1[sg] = s1;
            sh_sg2[sg] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off0 = 0u;
        uint off1 = 0u;
        uint off2 = 0u;
        for (uint i = 0u; i < sg; ++i) {
            off0 += sh_sg0[i];
            off1 += sh_sg1[i];
            off2 += sh_sg2[i];
        }
        uint p0 = off0 + ex0;
        uint p1 = off1 + ex1;
        uint p2 = off2 + ex2;
        for (uint v = t0; v < t1; ++v) {
            const float s = v41_sampling_scale(logits[v], inv_temp);
            const uint cat = v41_sampling_slow_category(
                s, global_max, bcut, active, threshold_key);
            if (cat == 0u) {
                if (p0 < valid) {
                    cand_val[p0] = s;
                    cand_id[p0] = v;
                }
                p0 += 1u;
            } else if (cat == 1u) {
                const uint slot = before + p1;
                if (slot < valid) {
                    cand_val[slot] = s;
                    cand_id[slot] = v;
                }
                p1 += 1u;
            } else if (cat == 2u) {
                const uint slot = before + count_gt + p2;
                if (slot < valid) {
                    cand_val[slot] = s;
                    cand_id[slot] = v;
                }
                p2 += 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bitonic sort of 1024 (val, id) pairs descending by val, ties by lower id.
    for (uint k = 2u; k <= STAGE; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < STAGE / 2u) {
                const uint p = tid;
                const uint low = p & (j - 1u);
                const uint high = p & ~(j - 1u);
                const uint i0 = (high << 1u) | low;
                const uint i1 = i0 + j;
                const float v0 = cand_val[i0];
                const float v1 = cand_val[i1];
                const uint id0 = cand_id[i0];
                const uint id1 = cand_id[i1];
                const bool dir_desc = ((i0 & k) == 0u);
                const bool do_swap = dir_desc
                    ? v41_sampling_better(v1, id1, v0, id0)
                    : v41_sampling_better(v0, id0, v1, id1);
                if (do_swap) {
                    cand_val[i0] = v1;
                    cand_val[i1] = v0;
                    cand_id[i0] = id1;
                    cand_id[i1] = id0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint keep_n = min(K, vocab_size);
    if (tid < K) {
        float e = 0.0f;
        if (tid < keep_n && cand_val[tid] > -INFINITY) {
            e = metal::precise::exp(cand_val[tid] - global_max);
        }
        tg_probs[tid] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float denom = global_sum_exp;
        if (topk_denom) {
            float s = 0.0f;
            for (uint j = 0u; j < top_k; ++j) {
                s += tg_probs[j];
            }
            denom = s;
        }
        const bool denom_ok =
            (denom > 0.0f) && v41_sampling_is_finite(denom);
        for (uint j = 0u; j < K; ++j) {
            tg_probs[j] = (j < keep_n && denom_ok)
                ? (tg_probs[j] / denom)
                : 0.0f;
        }
        if (top_k > 0u) {
            for (uint j = 0u; j < K; ++j) {
                if (j >= top_k) tg_probs[j] = 0.0f;
            }
        }
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint j = 0u; j < K; ++j) {
                float p = tg_probs[j];
                if (j > 0u && cum >= top_p) {
                    p = 0.0f;
                }
                tg_probs[j] = p;
                cum += p;
            }
        }
        if (min_p > 0.0f && v41_sampling_is_finite(min_p)) {
            const float cutoff = tg_probs[0] * min_p;
            for (uint j = 0u; j < K; ++j) {
                if (tg_probs[j] < cutoff) tg_probs[j] = 0.0f;
            }
        }
        uint kept = 0u;
        float sum = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            const float p = tg_probs[j];
            if (p > 0.0f) {
                sum += p;
                kept = j + 1u;
            } else {
                tg_probs[j] = 0.0f;
            }
        }
        uint sampled_token = 0u;
        if (!(sum > 0.0f) || !v41_sampling_is_finite(sum)) {
            for (uint j = 0u; j < K; ++j) tg_probs[j] = 0.0f;
            tg_probs[0] = 1.0f;
            kept = 1u;
            sampled_token = cand_id[0];
        } else {
            const float inv_sum = 1.0f / sum;
            for (uint j = 0u; j < K; ++j) {
                tg_probs[j] = (j < kept) ? (tg_probs[j] * inv_sum) : 0.0f;
            }
            const float u = uniforms[uniform_idx];
            float cdf = 0.0f;
            uint picked = kept - 1u;
            for (uint j = 0u; j < kept; ++j) {
                cdf += tg_probs[j];
                if (u < cdf) {
                    picked = j;
                    break;
                }
            }
            sampled_token = cand_id[picked];
        }
        out_tokens[out_token_slot] = sampled_token;
        out_q_len[out_q_row] = kept;
        sh_kept = kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        const uint kept = sh_kept;
        const ulong base = ulong(out_q_row) * ulong(K);
        if (tid < kept) {
            out_q_ids[base + tid] = cand_id[tid];
            out_q_probs[base + tid] = tg_probs[tid];
        } else {
            out_q_ids[base + tid] = 0u;
            out_q_probs[base + tid] = 0.0f;
        }
    }
}
