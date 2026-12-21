//! MLA-DSA / Engram / dense-helper Metal kernels for DeepSeek-V4.1-Flash.
//!
//! [`MlaDsaKernels`] compiles the embedded `mla_dsa.metal` source once and exposes
//! typed [`ComputeEncoder`] dispatch helpers for every kernel in that file.

use bf_metal::{Buffer, ComputeEncoder, ComputePipeline, Device, Result as MetalResult};
use bytemuck::bytes_of;

/// Embedded source for `metal/deepseek_v41/mla_dsa.metal`.
pub const MLA_DSA_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/mla_dsa.metal");

/// Embedded source for `metal/deepseek_v41/mla_dsa_nax.metal` (Metal 4 / NAX).
pub const MLA_DSA_NAX_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/mla_dsa_nax.metal");

/// Cached compute pipelines for MLA-DSA, Engram, and dense helper kernels.
pub struct MlaDsaKernels {
    pub compress_kv_ratio2_bf16: ComputePipeline,
    pub compress_kv_ratio1_bf16: ComputePipeline,
    pub sparse_indexer_scores_bf16: ComputePipeline,
    pub sparse_indexer_scores_fp4: ComputePipeline,
    pub sparse_indexer_scores_tree_mask_f32: ComputePipeline,
    pub sparse_indexer_scores_candidates_bf16: ComputePipeline,
    pub sparse_indexer_scores_candidates_fp4: ComputePipeline,
    /// Metal 4 NAX `sparse_indexer_scores_nax_bf16` (`None` when NAX is
    /// unavailable or disabled).
    pub sparse_indexer_scores_nax_bf16: Option<ComputePipeline>,
    /// Metal 4 NAX `sparse_indexer_scores_candidates_nax_bf16`.
    pub sparse_indexer_scores_candidates_nax_bf16: Option<ComputePipeline>,
    /// Metal 4 NAX `sparse_indexer_scores_nax_fp4` reading packed FP4 keys.
    pub sparse_indexer_scores_nax_fp4: Option<ComputePipeline>,
    /// Metal 4 NAX `sparse_indexer_scores_candidates_nax_fp4`.
    pub sparse_indexer_scores_candidates_nax_fp4: Option<ComputePipeline>,
    pub sparse_indexer_topk_select: ComputePipeline,
    pub sparse_indexer_candidate_blocks: ComputePipeline,
    pub sparse_indexer_block_max_f32: ComputePipeline,
    pub sparse_indexer_candidate_blocks_from_max: ComputePipeline,
    pub sparse_indexer_candidate_select: ComputePipeline,
    pub sparse_mla_attn_sink_bf16: ComputePipeline,
    pub sparse_mla_attn_tree_bf16: ComputePipeline,
    pub sparse_mla_attn_sink_packed_fp4: ComputePipeline,
    pub sparse_mla_attn_tree_fp4: ComputePipeline,
    pub engram_dequant_rows_bf16: ComputePipeline,
    pub engram_gate_add_bf16: ComputePipeline,
    pub engram_gate_add_masked_bf16: ComputePipeline,
    pub bf16_linear_bf16: ComputePipeline,
    pub bf16_linear_bf16_rows4: ComputePipeline,
    pub bf16_linear_bf16_mma: ComputePipeline,
    pub embed_lookup_bf16: ComputePipeline,
    pub embed_lookup_from_slot_bf16: ComputePipeline,
    pub copy_bf16: ComputePipeline,
    pub mean_hc_bf16: ComputePipeline,
    pub hc_pre_mix_bf16: ComputePipeline,
    pub confidence_head_sigmoid_bf16: ComputePipeline,
    pub dspark_add_argmax_f32: ComputePipeline,
    pub scale_bf16_to_f32: ComputePipeline,
    pub act_quant_fp4_gs16_e4m3: ComputePipeline,
    pub act_quant_fp4_gs32_e8m0: ComputePipeline,
    pub pack_fp4_gs16_e4m3: ComputePipeline,
    pub pack_fp4_gs32_e8m0: ComputePipeline,
}

impl MlaDsaKernels {
    /// Compile `mla_dsa.metal` and cache every compute pipeline.
    pub fn new(device: &Device) -> MetalResult<Self> {
        let lib = device.compile_library(MLA_DSA_METAL_SRC, true)?;
        let nax_disabled = std::env::var("BF_NO_NAX").as_deref() == Ok("1")
            || std::env::var("BF_DISABLE_NAX").as_deref() == Ok("1");
        let nax_indexer = if !nax_disabled && device.supports_nax() {
            let compiled = device
                .compile_library_metal4(MLA_DSA_NAX_METAL_SRC, true)
                .and_then(|nax_lib| {
                    Ok((
                        nax_lib.get_pipeline("sparse_indexer_scores_nax_bf16")?,
                        nax_lib.get_pipeline(
                            "sparse_indexer_scores_candidates_nax_bf16",
                        )?,
                        nax_lib.get_pipeline("sparse_indexer_scores_nax_fp4")?,
                        nax_lib.get_pipeline(
                            "sparse_indexer_scores_candidates_nax_fp4",
                        )?,
                    ))
                });
            match compiled {
                Ok(pipelines) => Some(pipelines),
                Err(err) => {
                    warn_mla_nax_fallback(&err);
                    None
                }
            }
        } else {
            None
        };
        let (sparse_indexer_scores_nax_bf16,
            sparse_indexer_scores_candidates_nax_bf16,
            sparse_indexer_scores_nax_fp4,
            sparse_indexer_scores_candidates_nax_fp4) = match nax_indexer {
            Some((scores, candidates, scores_fp4, candidates_fp4)) => (
                Some(scores),
                Some(candidates),
                Some(scores_fp4),
                Some(candidates_fp4),
            ),
            None => (None, None, None, None),
        };
        Ok(Self {
            compress_kv_ratio2_bf16: lib.get_pipeline("compress_kv_ratio2_bf16")?,
            compress_kv_ratio1_bf16: lib.get_pipeline("compress_kv_ratio1_bf16")?,
            sparse_indexer_scores_bf16: lib.get_pipeline("sparse_indexer_scores_bf16")?,
            sparse_indexer_scores_fp4: lib.get_pipeline("sparse_indexer_scores_fp4")?,
            sparse_indexer_scores_tree_mask_f32: lib
                .get_pipeline("sparse_indexer_scores_tree_mask_f32")?,
            sparse_indexer_scores_candidates_bf16: lib
                .get_pipeline("sparse_indexer_scores_candidates_bf16")?,
            sparse_indexer_scores_candidates_fp4: lib
                .get_pipeline("sparse_indexer_scores_candidates_fp4")?,
            sparse_indexer_scores_nax_bf16,
            sparse_indexer_scores_candidates_nax_bf16,
            sparse_indexer_scores_nax_fp4,
            sparse_indexer_scores_candidates_nax_fp4,
            sparse_indexer_topk_select: lib.get_pipeline("sparse_indexer_topk_select")?,
            sparse_indexer_candidate_blocks: lib
                .get_pipeline("sparse_indexer_candidate_blocks")?,
            sparse_indexer_block_max_f32: lib
                .get_pipeline("sparse_indexer_block_max_f32")?,
            sparse_indexer_candidate_blocks_from_max: lib
                .get_pipeline("sparse_indexer_candidate_blocks_from_max")?,
            sparse_indexer_candidate_select: lib
                .get_pipeline("sparse_indexer_candidate_select")?,
            sparse_mla_attn_sink_bf16: lib.get_pipeline("sparse_mla_attn_sink_bf16")?,
            sparse_mla_attn_tree_bf16: lib
                .get_pipeline("sparse_mla_attn_tree_bf16")?,
            sparse_mla_attn_sink_packed_fp4: lib
                .get_pipeline("sparse_mla_attn_sink_packed_fp4")?,
            sparse_mla_attn_tree_fp4: lib
                .get_pipeline("sparse_mla_attn_tree_fp4")?,
            engram_dequant_rows_bf16: lib.get_pipeline("engram_dequant_rows_bf16")?,
            engram_gate_add_bf16: lib.get_pipeline("engram_gate_add_bf16")?,
            engram_gate_add_masked_bf16: lib
                .get_pipeline("engram_gate_add_masked_bf16")?,
            bf16_linear_bf16: lib.get_pipeline("bf16_linear_bf16")?,
            bf16_linear_bf16_rows4: lib.get_pipeline("bf16_linear_bf16_rows4")?,
            bf16_linear_bf16_mma: lib.get_pipeline("bf16_linear_bf16_mma")?,
            embed_lookup_bf16: lib.get_pipeline("embed_lookup_bf16")?,
            embed_lookup_from_slot_bf16: lib
                .get_pipeline("embed_lookup_from_slot_bf16")?,
            copy_bf16: lib.get_pipeline("copy_bf16")?,
            mean_hc_bf16: lib.get_pipeline("mean_hc_bf16")?,
            hc_pre_mix_bf16: lib.get_pipeline("hc_pre_mix_bf16")?,
            confidence_head_sigmoid_bf16: lib
                .get_pipeline("confidence_head_sigmoid_bf16")?,
            dspark_add_argmax_f32: lib.get_pipeline("dspark_add_argmax_f32")?,
            scale_bf16_to_f32: lib.get_pipeline("scale_bf16_to_f32")?,
            act_quant_fp4_gs16_e4m3: lib.get_pipeline("act_quant_fp4_gs16_e4m3")?,
            act_quant_fp4_gs32_e8m0: lib.get_pipeline("act_quant_fp4_gs32_e8m0")?,
            pack_fp4_gs16_e4m3: lib.get_pipeline("pack_fp4_gs16_e4m3")?,
            pack_fp4_gs32_e8m0: lib.get_pipeline("pack_fp4_gs32_e8m0")?,
        })
    }

    /// Alias for [`MlaDsaKernels::new`].
    pub fn from_device(device: &Device) -> MetalResult<Self> {
        Self::new(device)
    }

    /// Whether the Metal 4 NAX sparse indexer pipelines are available.
    pub fn has_nax_indexer(&self) -> bool {
        self.sparse_indexer_scores_nax_bf16.is_some()
            && self.sparse_indexer_scores_candidates_nax_bf16.is_some()
            && self.sparse_indexer_scores_nax_fp4.is_some()
            && self.sparse_indexer_scores_candidates_nax_fp4.is_some()
    }

    // -----------------------------------------------------------------------
    // Compression
    // -----------------------------------------------------------------------

    /// Pool pairs of BF16 `[T, D]` `kv`/`gate` rows with 2-way gate softmax and
    /// RMSNorm into BF16 `[T/2, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio2_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        gate: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        self.compress_kv_ratio2_bf16_at(enc, kv, gate, norm_w, out, 0, t, d, eps);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio2_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        gate: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        self.compress_kv_ratio2_bf16_at_src(
            enc,
            kv,
            0,
            gate,
            0,
            norm_w,
            out,
            out_offset_bytes,
            t,
            d,
            eps,
        );
    }

    /// Pool pairs of BF16 `[T, D]` rows starting at explicit byte offsets in
    /// `kv`/`gate` into BF16 `[T/2, D]` at `out_offset_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio2_bf16_at_src(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        kv_offset_bytes: usize,
        gate: &Buffer,
        gate_offset_bytes: usize,
        norm_w: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        let rows = t / 2;
        if rows == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.compress_kv_ratio2_bf16);
        enc.set_buffer(0, kv, kv_offset_bytes);
        enc.set_buffer(1, gate, gate_offset_bytes);
        enc.set_buffer(2, norm_w, 0);
        enc.set_buffer(3, out, out_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        enc.dispatch_threadgroups((rows as usize, 1, 1), (128, 1, 1));
    }

    /// RMSNorm BF16 `kv[T, D]` into BF16 `[T, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio1_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        self.compress_kv_ratio1_bf16_at(enc, kv, norm_w, out, 0, t, d, eps);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio1_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        self.compress_kv_ratio1_bf16_at_src(
            enc,
            kv,
            0,
            norm_w,
            out,
            out_offset_bytes,
            t,
            d,
            eps,
        );
    }

    /// RMSNorm BF16 `kv[T, D]` starting at `kv_offset_bytes` into BF16
    /// `[T, D]` at `out_offset_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_kv_ratio1_bf16_at_src(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kv: &Buffer,
        kv_offset_bytes: usize,
        norm_w: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.compress_kv_ratio1_bf16);
        enc.set_buffer(0, kv, kv_offset_bytes);
        enc.set_buffer(1, norm_w, 0);
        enc.set_buffer(2, out, out_offset_bytes);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        set_f32(enc, 5, eps);
        enc.dispatch_threadgroups((t as usize, 1, 1), (128, 1, 1));
    }

    // -----------------------------------------------------------------------
    // Indexer
    // -----------------------------------------------------------------------

    /// Sparse indexer scores `[T, M]` FP32 from `q_idx[T, H, D]` BF16,
    /// `weights[T, H]` FP32 and `k_idx[M, D]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        weights: &Buffer,
        k_idx: &Buffer,
        scores: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        self.sparse_indexer_scores_bf16_at(
            enc,
            q_idx,
            0,
            weights,
            0,
            k_idx,
            scores,
            0,
            t,
            h,
            d,
            m,
            ratio,
            q_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_scores_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        q_offset_bytes: usize,
        weights: &Buffer,
        weights_offset_bytes: usize,
        k_idx: &Buffer,
        scores: &Buffer,
        scores_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        if t == 0 || h == 0 || d == 0 || m == 0 {
            return;
        }
        if d == 128 && h % 16 == 0 && (t >= 4 || m >= 64) {
            if let Some(pipe) = &self.sparse_indexer_scores_nax_bf16 {
                enc.set_pipeline(pipe);
                enc.set_buffer(0, q_idx, q_offset_bytes);
                enc.set_buffer(1, weights, weights_offset_bytes);
                enc.set_buffer(2, k_idx, 0);
                enc.set_buffer(3, scores, scores_offset_bytes);
                set_u32(enc, 4, t);
                set_u32(enc, 5, h);
                set_u32(enc, 6, d);
                set_u32(enc, 7, m);
                set_u32(enc, 8, ratio);
                set_i32(enc, 9, q_start_pos);
                enc.dispatch_threadgroups(
                    (
                        (m as usize).div_ceil(64),
                        (t as usize).div_ceil(4),
                        1,
                    ),
                    (128, 1, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.sparse_indexer_scores_bf16);
        enc.set_buffer(0, q_idx, q_offset_bytes);
        enc.set_buffer(1, weights, weights_offset_bytes);
        enc.set_buffer(2, k_idx, 0);
        enc.set_buffer(3, scores, scores_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, m);
        set_u32(enc, 8, ratio);
        set_i32(enc, 9, q_start_pos);
        let tg_x = if (m as usize).div_ceil(4) * (t as usize) > 1024 {
            32
        } else {
            256
        };
        enc.dispatch_threadgroups(
            ((m as usize).div_ceil(4), t as usize, 1),
            (tg_x, 1, 1),
        );
    }

    /// Sparse indexer scores `[T, M]` FP32 from `q_idx[T, H, D]` BF16,
    /// `weights[T, H]` FP32 and packed FP4 gs32 E8M0 `k_packed` rows
    /// (`D / 2 + D / 32` bytes per key row).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_fp4(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        weights: &Buffer,
        k_packed: &Buffer,
        scores: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        self.sparse_indexer_scores_fp4_at(
            enc,
            q_idx,
            0,
            weights,
            0,
            k_packed,
            scores,
            0,
            t,
            h,
            d,
            m,
            ratio,
            q_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_scores_fp4`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_fp4_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        q_offset_bytes: usize,
        weights: &Buffer,
        weights_offset_bytes: usize,
        k_packed: &Buffer,
        scores: &Buffer,
        scores_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        if t == 0 || h == 0 || d == 0 || m == 0 {
            return;
        }
        if d == 128 && h % 16 == 0 && (t >= 4 || m >= 64) {
            if let Some(pipe) = &self.sparse_indexer_scores_nax_fp4 {
                enc.set_pipeline(pipe);
                enc.set_buffer(0, q_idx, q_offset_bytes);
                enc.set_buffer(1, weights, weights_offset_bytes);
                enc.set_buffer(2, k_packed, 0);
                enc.set_buffer(3, scores, scores_offset_bytes);
                set_u32(enc, 4, t);
                set_u32(enc, 5, h);
                set_u32(enc, 6, d);
                set_u32(enc, 7, m);
                set_u32(enc, 8, ratio);
                set_i32(enc, 9, q_start_pos);
                enc.dispatch_threadgroups(
                    (
                        (m as usize).div_ceil(64),
                        (t as usize).div_ceil(4),
                        1,
                    ),
                    (128, 1, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.sparse_indexer_scores_fp4);
        enc.set_buffer(0, q_idx, q_offset_bytes);
        enc.set_buffer(1, weights, weights_offset_bytes);
        enc.set_buffer(2, k_packed, 0);
        enc.set_buffer(3, scores, scores_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, m);
        set_u32(enc, 8, ratio);
        set_i32(enc, 9, q_start_pos);
        let tg_x = if (m as usize).div_ceil(4) * (t as usize) > 1024 {
            32
        } else {
            256
        };
        enc.dispatch_threadgroups(
            ((m as usize).div_ceil(4), t as usize, 1),
            (tg_x, 1, 1),
        );
    }

    /// In-place tree mask on F32 indexer scores `[T, M]`.
    ///
    /// Columns `[tree_key_start, tree_key_start + tree_key_count)` hold tree
    /// keys `j = 0..tree_key_count-1` (`tree_key_count <= 32`). For each query
    /// tree row `q < T`, non-ancestor tree keys are set to `-INFINITY` using
    /// `tree_mask[q]` (bit `j` set iff tree key `j` is an ancestor of or equal
    /// to query `q`). Prefix columns and visible tree keys are untouched.
    /// Works with scores produced by either the standard or NAX indexer.
    pub fn sparse_indexer_scores_tree_mask_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        tree_mask: &Buffer,
        t: u32,
        m: u32,
        tree_key_start: u32,
        tree_key_count: u32,
    ) {
        self.sparse_indexer_scores_tree_mask_f32_at(
            enc,
            scores,
            0,
            tree_mask,
            t,
            m,
            tree_key_start,
            tree_key_count,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_scores_tree_mask_f32`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_tree_mask_f32_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        scores_offset_bytes: usize,
        tree_mask: &Buffer,
        t: u32,
        m: u32,
        tree_key_start: u32,
        tree_key_count: u32,
    ) {
        self.sparse_indexer_scores_tree_mask_f32_masked_at(
            enc,
            scores,
            scores_offset_bytes,
            tree_mask,
            0,
            t,
            m,
            tree_key_start,
            tree_key_count,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_scores_tree_mask_f32`]
    /// with a byte offset into the per-query `tree_mask` rows (for tiled
    /// tree-verify candidate scoring).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_tree_mask_f32_masked_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        scores_offset_bytes: usize,
        tree_mask: &Buffer,
        tree_mask_offset_bytes: usize,
        t: u32,
        m: u32,
        tree_key_start: u32,
        tree_key_count: u32,
    ) {
        if t == 0 || m == 0 || tree_key_count == 0 || tree_key_start >= m {
            return;
        }
        enc.set_pipeline(&self.sparse_indexer_scores_tree_mask_f32);
        enc.set_buffer(0, scores, scores_offset_bytes);
        enc.set_buffer(1, tree_mask, tree_mask_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, m);
        set_u32(enc, 4, tree_key_start);
        set_u32(enc, 5, tree_key_count);
        enc.dispatch_threadgroups((t as usize, 1, 1), (32, 1, 1));
    }

    /// Select top-`topk` compressed key indices per query row. `scores` is
    /// mutated (picked entries are set to `-INFINITY`).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_topk_select(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        out_idx: &Buffer,
        t: u32,
        m: u32,
        topk: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        self.sparse_indexer_topk_select_at(
            enc,
            scores,
            0,
            out_idx,
            0,
            t,
            m,
            topk,
            ratio,
            q_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_topk_select`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_topk_select_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        scores_offset_bytes: usize,
        out_idx: &Buffer,
        out_idx_offset_bytes: usize,
        t: u32,
        m: u32,
        topk: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        if t == 0 || topk == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_indexer_topk_select);
        enc.set_buffer(0, scores, scores_offset_bytes);
        enc.set_buffer(1, out_idx, out_idx_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, m);
        set_u32(enc, 4, topk);
        set_u32(enc, 5, ratio);
        set_i32(enc, 6, q_start_pos);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    /// Layer-20 candidate-block maxima top-k selection from causal scores.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_candidate_blocks(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        out_blocks: &Buffer,
        t: u32,
        m: u32,
        block_cols: u32,
        block_size: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        self.sparse_indexer_candidate_blocks_at(
            enc,
            scores,
            out_blocks,
            0,
            t,
            m,
            block_cols,
            block_size,
            ratio,
            q_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_candidate_blocks`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_candidate_blocks_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        out_blocks: &Buffer,
        out_blocks_offset_bytes: usize,
        t: u32,
        m: u32,
        block_cols: u32,
        block_size: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        self.sparse_indexer_candidate_blocks_force_tail_at(
            enc,
            scores,
            out_blocks,
            out_blocks_offset_bytes,
            t,
            m,
            block_cols,
            block_size,
            ratio,
            q_start_pos,
            u32::MAX,
        );
    }

    /// Byte-offset variant of [`Self::sparse_indexer_candidate_blocks`] that
    /// forces every block with id `>= force_tail_start` to `+INFINITY`
    /// block-max key (used by tree verification to always retain the trailing
    /// blocks covering the staged tree compressed columns). Pass `u32::MAX` to
    /// disable the extra forcing and keep exact linear-decode behavior.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_candidate_blocks_force_tail_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        out_blocks: &Buffer,
        out_blocks_offset_bytes: usize,
        t: u32,
        m: u32,
        block_cols: u32,
        block_size: u32,
        ratio: u32,
        q_start_pos: i32,
        force_tail_start: u32,
    ) {
        if t == 0 || m == 0 || block_cols == 0 || block_size == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_indexer_candidate_blocks);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, out_blocks, out_blocks_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, m);
        set_u32(enc, 4, block_cols);
        set_u32(enc, 5, block_size);
        set_u32(enc, 6, ratio);
        set_i32(enc, 7, q_start_pos);
        set_u32(enc, 8, force_tail_start);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    /// Two-pass multi-TG candidate-block selection: Pass 1 reads `scores` once
    /// across `ceil(n_blocks / 4) * T` threadgroups (1 simdgroup per block)
    /// into `block_max[T, n_blocks]`; Pass 2 runs 4-pass radix top-k and
    /// compaction on `block_max`. Output is bit-identical to
    /// [`Self::sparse_indexer_candidate_blocks_force_tail_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_candidate_blocks_2pass_force_tail_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        block_max: &Buffer,
        out_blocks: &Buffer,
        out_blocks_offset_bytes: usize,
        t: u32,
        m: u32,
        block_cols: u32,
        block_size: u32,
        ratio: u32,
        q_start_pos: i32,
        force_tail_start: u32,
    ) {
        if t == 0 || m == 0 || block_cols == 0 || block_size == 0 {
            return;
        }
        let n_blocks = m.div_ceil(block_size);
        enc.set_pipeline(&self.sparse_indexer_block_max_f32);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, block_max, 0);
        set_u32(enc, 2, t);
        set_u32(enc, 3, m);
        set_u32(enc, 4, block_size);
        set_u32(enc, 5, ratio);
        set_i32(enc, 6, q_start_pos);
        set_u32(enc, 7, force_tail_start);
        enc.dispatch_threadgroups(
            ((n_blocks as usize).div_ceil(4), t as usize, 1),
            (128, 1, 1),
        );
        enc.memory_barrier_buffers();
        enc.set_pipeline(&self.sparse_indexer_candidate_blocks_from_max);
        enc.set_buffer(0, block_max, 0);
        enc.set_buffer(1, out_blocks, out_blocks_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, n_blocks);
        set_u32(enc, 4, block_cols);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    /// Score an explicit candidate-block pool for the sparse indexer.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_candidates_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        q_offset_bytes: usize,
        weights: &Buffer,
        weights_offset_bytes: usize,
        k_idx: &Buffer,
        blocks: &Buffer,
        scores: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
        block_size: u32,
        block_cols: u32,
    ) {
        if t == 0 || h == 0 || d == 0 || m == 0 || block_cols == 0 || block_size == 0 {
            return;
        }
        let width = (block_cols as usize).saturating_mul(block_size as usize);
        if width == 0 {
            return;
        }
        if d == 128 && h % 16 == 0 && width >= 32 {
            if let Some(pipe) = &self.sparse_indexer_scores_candidates_nax_bf16
            {
                enc.set_pipeline(pipe);
                enc.set_buffer(0, q_idx, q_offset_bytes);
                enc.set_buffer(1, weights, weights_offset_bytes);
                enc.set_buffer(2, k_idx, 0);
                enc.set_buffer(3, blocks, 0);
                enc.set_buffer(4, scores, 0);
                set_u32(enc, 5, t);
                set_u32(enc, 6, h);
                set_u32(enc, 7, d);
                set_u32(enc, 8, m);
                set_u32(enc, 9, ratio);
                set_i32(enc, 10, q_start_pos);
                set_u32(enc, 11, block_size);
                set_u32(enc, 12, block_cols);
                enc.dispatch_threadgroups(
                    (width.div_ceil(32), t as usize, 1),
                    (128, 1, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.sparse_indexer_scores_candidates_bf16);
        enc.set_buffer(0, q_idx, q_offset_bytes);
        enc.set_buffer(1, weights, weights_offset_bytes);
        enc.set_buffer(2, k_idx, 0);
        enc.set_buffer(3, blocks, 0);
        enc.set_buffer(4, scores, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, h);
        set_u32(enc, 7, d);
        set_u32(enc, 8, m);
        set_u32(enc, 9, ratio);
        set_i32(enc, 10, q_start_pos);
        set_u32(enc, 11, block_size);
        set_u32(enc, 12, block_cols);
        enc.dispatch_threadgroups(
            (width.div_ceil(4), t as usize, 1),
            (32, 1, 1),
        );
    }

    /// Score an explicit candidate-block pool for the sparse indexer reading
    /// packed FP4 gs32 E8M0 keys (`D / 2 + D / 32` bytes per key row).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_scores_candidates_fp4(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_idx: &Buffer,
        q_offset_bytes: usize,
        weights: &Buffer,
        weights_offset_bytes: usize,
        k_packed: &Buffer,
        blocks: &Buffer,
        scores: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
        block_size: u32,
        block_cols: u32,
    ) {
        if t == 0 || h == 0 || d == 0 || m == 0 || block_cols == 0 || block_size == 0 {
            return;
        }
        let width = (block_cols as usize).saturating_mul(block_size as usize);
        if width == 0 {
            return;
        }
        if d == 128 && h % 16 == 0 && width >= 32 {
            if let Some(pipe) = &self.sparse_indexer_scores_candidates_nax_fp4
            {
                enc.set_pipeline(pipe);
                enc.set_buffer(0, q_idx, q_offset_bytes);
                enc.set_buffer(1, weights, weights_offset_bytes);
                enc.set_buffer(2, k_packed, 0);
                enc.set_buffer(3, blocks, 0);
                enc.set_buffer(4, scores, 0);
                set_u32(enc, 5, t);
                set_u32(enc, 6, h);
                set_u32(enc, 7, d);
                set_u32(enc, 8, m);
                set_u32(enc, 9, ratio);
                set_i32(enc, 10, q_start_pos);
                set_u32(enc, 11, block_size);
                set_u32(enc, 12, block_cols);
                enc.dispatch_threadgroups(
                    (width.div_ceil(32), t as usize, 1),
                    (128, 1, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.sparse_indexer_scores_candidates_fp4);
        enc.set_buffer(0, q_idx, q_offset_bytes);
        enc.set_buffer(1, weights, weights_offset_bytes);
        enc.set_buffer(2, k_packed, 0);
        enc.set_buffer(3, blocks, 0);
        enc.set_buffer(4, scores, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, h);
        set_u32(enc, 7, d);
        set_u32(enc, 8, m);
        set_u32(enc, 9, ratio);
        set_i32(enc, 10, q_start_pos);
        set_u32(enc, 11, block_size);
        set_u32(enc, 12, block_cols);
        enc.dispatch_threadgroups(
            (width.div_ceil(4), t as usize, 1),
            (32, 1, 1),
        );
    }

    /// Select top-`topk` actual key ids from compact candidate scores.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_indexer_candidate_select(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        blocks: &Buffer,
        out_idx: &Buffer,
        t: u32,
        w: u32,
        block_cols: u32,
        topk: u32,
        block_size: u32,
    ) {
        if t == 0 || topk == 0 || block_size == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_indexer_candidate_select);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, blocks, 0);
        enc.set_buffer(2, out_idx, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, w);
        set_u32(enc, 5, block_cols);
        set_u32(enc, 6, topk);
        set_u32(enc, 7, block_size);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    // -----------------------------------------------------------------------
    // Attention
    // -----------------------------------------------------------------------

    /// Unified sparse MLA attention with local sliding window + selected
    /// compressed KV rows and `attn_sink[H]` in the online softmax denominator.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv_local: &Buffer,
        kv_comp: &Buffer,
        ci: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
    ) {
        self.sparse_mla_attn_sink_bf16_at(
            enc,
            q,
            0,
            kv_local,
            0,
            kv_comp,
            ci,
            0,
            sink,
            out,
            0,
            t,
            h,
            d,
            local_len,
            window_size,
            comp_len,
            topk,
            q_start_pos,
            scale,
        );
    }

    /// Byte-offset variant of [`Self::sparse_mla_attn_sink_bf16`] for batched
    /// per-request dispatch over a shared scratch arena.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv_local: &Buffer,
        kv_local_offset_bytes: usize,
        kv_comp: &Buffer,
        ci: &Buffer,
        ci_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_mla_attn_sink_bf16);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv_local, kv_local_offset_bytes);
        enc.set_buffer(2, kv_comp, 0);
        enc.set_buffer(3, ci, ci_offset_bytes);
        enc.set_buffer(4, sink, 0);
        enc.set_buffer(5, out, out_offset_bytes);
        set_u32(enc, 6, t);
        set_u32(enc, 7, h);
        set_u32(enc, 8, d);
        set_u32(enc, 9, local_len);
        set_u32(enc, 10, window_size);
        set_u32(enc, 11, comp_len);
        set_u32(enc, 12, topk);
        set_i32(enc, 13, q_start_pos);
        set_f32(enc, 14, scale);
        let threads = if t == 1 { 512 } else { 256 };
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (threads, 1, 1));
    }

    /// Lossless speculative-tree variant of [`Self::sparse_mla_attn_sink_bf16`].
    ///
    /// `kv_local` holds `raw_prefix_len` raw prefix KV rows followed by
    /// `tree_len` raw tree KV rows (`tree_len <= 32`). Query tree row `q`
    /// attends to raw prefix rows whose logical position
    /// `kv_prefix_start_pos + k` lies in
    /// `[tree_pos[q] - window_size + 1, tree_pos[q]]`, only its ancestor tree
    /// rows (bit `j` of `tree_mask[q]` set iff tree node `j` is an ancestor of
    /// or equal to `q`, and `tree_pos[j] >= tree_pos[q] - window_size + 1`),
    /// and the compressed prefix rows selected by `ci[q, :]` (strictly before
    /// the tree). `local_len` and `q_start_pos` are retained for signature
    /// parity with [`Self::sparse_mla_attn_sink_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv_local: &Buffer,
        kv_comp: &Buffer,
        ci: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
        raw_prefix_len: u32,
        tree_len: u32,
        kv_prefix_start_pos: i32,
    ) {
        self.sparse_mla_attn_tree_bf16_at(
            enc,
            q,
            0,
            kv_local,
            0,
            kv_comp,
            ci,
            0,
            sink,
            out,
            0,
            tree_mask,
            tree_pos,
            t,
            h,
            d,
            local_len,
            window_size,
            comp_len,
            topk,
            q_start_pos,
            scale,
            raw_prefix_len,
            tree_len,
            kv_prefix_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_mla_attn_tree_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv_local: &Buffer,
        kv_local_offset_bytes: usize,
        kv_comp: &Buffer,
        ci: &Buffer,
        ci_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
        raw_prefix_len: u32,
        tree_len: u32,
        kv_prefix_start_pos: i32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_mla_attn_tree_bf16);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv_local, kv_local_offset_bytes);
        enc.set_buffer(2, kv_comp, 0);
        enc.set_buffer(3, ci, ci_offset_bytes);
        enc.set_buffer(4, sink, 0);
        enc.set_buffer(5, out, out_offset_bytes);
        set_u32(enc, 6, t);
        set_u32(enc, 7, h);
        set_u32(enc, 8, d);
        set_u32(enc, 9, local_len);
        set_u32(enc, 10, window_size);
        set_u32(enc, 11, comp_len);
        set_u32(enc, 12, topk);
        set_i32(enc, 13, q_start_pos);
        set_f32(enc, 14, scale);
        enc.set_buffer(15, tree_mask, 0);
        set_u32(enc, 16, raw_prefix_len);
        set_u32(enc, 17, tree_len);
        enc.set_buffer(18, tree_pos, 0);
        set_i32(enc, 19, kv_prefix_start_pos);
        let threads = if t == 1 { 512 } else { 256 };
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (threads, 1, 1));
    }

    /// Native packed-FP4 speculative-tree variant of
    /// [`Self::sparse_mla_attn_sink_packed_fp4`] (and packed-FP4 counterpart
    /// of [`Self::sparse_mla_attn_tree_bf16`]).
    ///
    /// `kv_local` holds `raw_prefix_len` raw prefix KV rows followed by
    /// `tree_len` raw tree KV rows (`tree_len <= 32`), while `kv_comp` stores
    /// packed FP4 compressed rows (`packed_row_bytes(d)` bytes per row).
    /// Query tree row `q` attends to raw prefix rows whose logical position
    /// `kv_prefix_start_pos + k` lies in
    /// `[tree_pos[q] - window_size + 1, tree_pos[q]]`, only its
    /// ancestor-or-self tree rows (bit `j` of `tree_mask[q]` set iff tree node
    /// `j` is an ancestor of or equal to `q`, and
    /// `tree_pos[j] >= tree_pos[q] - window_size + 1`), and the packed
    /// compressed prefix rows selected by `ci[q, :]` (strictly before the
    /// tree). `local_len` and `q_start_pos` are retained for signature parity
    /// with [`Self::sparse_mla_attn_sink_packed_fp4`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_fp4(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv_local: &Buffer,
        kv_comp: &Buffer,
        ci: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
        raw_prefix_len: u32,
        tree_len: u32,
        kv_prefix_start_pos: i32,
    ) {
        self.sparse_mla_attn_tree_fp4_at(
            enc,
            q,
            0,
            kv_local,
            0,
            kv_comp,
            ci,
            0,
            sink,
            out,
            0,
            tree_mask,
            tree_pos,
            t,
            h,
            d,
            local_len,
            window_size,
            comp_len,
            topk,
            q_start_pos,
            scale,
            raw_prefix_len,
            tree_len,
            kv_prefix_start_pos,
        );
    }

    /// Byte-offset variant of [`Self::sparse_mla_attn_tree_fp4`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_fp4_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv_local: &Buffer,
        kv_local_offset_bytes: usize,
        kv_comp: &Buffer,
        ci: &Buffer,
        ci_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
        raw_prefix_len: u32,
        tree_len: u32,
        kv_prefix_start_pos: i32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_mla_attn_tree_fp4);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv_local, kv_local_offset_bytes);
        enc.set_buffer(2, kv_comp, 0);
        enc.set_buffer(3, ci, ci_offset_bytes);
        enc.set_buffer(4, sink, 0);
        enc.set_buffer(5, out, out_offset_bytes);
        set_u32(enc, 6, t);
        set_u32(enc, 7, h);
        set_u32(enc, 8, d);
        set_u32(enc, 9, local_len);
        set_u32(enc, 10, window_size);
        set_u32(enc, 11, comp_len);
        set_u32(enc, 12, topk);
        set_i32(enc, 13, q_start_pos);
        set_f32(enc, 14, scale);
        enc.set_buffer(15, tree_mask, 0);
        set_u32(enc, 16, raw_prefix_len);
        set_u32(enc, 17, tree_len);
        enc.set_buffer(18, tree_pos, 0);
        set_i32(enc, 19, kv_prefix_start_pos);
        let threads = if t == 1 { 512 } else { 256 };
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (threads, 1, 1));
    }

    /// Sparse MLA attention with BF16 local KV and packed FP4 `comp_kv`
    /// (`packed_row_bytes(d)` bytes per compressed row).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv_local: &Buffer,
        kv_comp: &Buffer,
        ci: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
    ) {
        self.sparse_mla_attn_sink_packed_fp4_at(
            enc,
            q,
            0,
            kv_local,
            0,
            kv_comp,
            ci,
            0,
            sink,
            out,
            0,
            t,
            h,
            d,
            local_len,
            window_size,
            comp_len,
            topk,
            q_start_pos,
            scale,
        );
    }

    /// Byte-offset variant of [`Self::sparse_mla_attn_sink_packed_fp4`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv_local: &Buffer,
        kv_local_offset_bytes: usize,
        kv_comp: &Buffer,
        ci: &Buffer,
        ci_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.sparse_mla_attn_sink_packed_fp4);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv_local, kv_local_offset_bytes);
        enc.set_buffer(2, kv_comp, 0);
        enc.set_buffer(3, ci, ci_offset_bytes);
        enc.set_buffer(4, sink, 0);
        enc.set_buffer(5, out, out_offset_bytes);
        set_u32(enc, 6, t);
        set_u32(enc, 7, h);
        set_u32(enc, 8, d);
        set_u32(enc, 9, local_len);
        set_u32(enc, 10, window_size);
        set_u32(enc, 11, comp_len);
        set_u32(enc, 12, topk);
        set_i32(enc, 13, q_start_pos);
        set_f32(enc, 14, scale);
        let threads = if t == 1 { 512 } else { 256 };
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (threads, 1, 1));
    }

    // -----------------------------------------------------------------------
    // Engram
    // -----------------------------------------------------------------------

    /// Dequantize contiguous 264-byte Engram rows into BF16 `[rows, 256]`.
    pub fn engram_dequant_rows_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        rows: &Buffer,
        out: &Buffer,
        num_rows: u32,
    ) {
        if num_rows == 0 {
            return;
        }
        enc.set_pipeline(&self.engram_dequant_rows_bf16);
        enc.set_buffer(0, rows, 0);
        enc.set_buffer(1, out, 0);
        set_u32(enc, 2, num_rows);
        enc.dispatch_threadgroups(
            ((num_rows as usize).div_ceil(8), 1, 1),
            (256, 1, 1),
        );
    }

    /// Exact Engram gate residual update, in place on `h[T, 4, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate_add_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        kv: &Buffer,
        q_weight: &Buffer,
        k_weight: &Buffer,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.engram_gate_add_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, kv, 0);
        enc.set_buffer(2, q_weight, 0);
        enc.set_buffer(3, k_weight, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        enc.dispatch_threadgroups((t as usize, 4, 1), (1024, 1, 1));
    }

    /// Image-masked variant of [`Self::engram_gate_add_bf16`]: image tokens
    /// (`image_mask[t] != 0`) get `gate = 0.0f`, leaving `h` unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate_add_masked_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        kv: &Buffer,
        q_weight: &Buffer,
        k_weight: &Buffer,
        image_mask: &Buffer,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.engram_gate_add_masked_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, kv, 0);
        enc.set_buffer(2, q_weight, 0);
        enc.set_buffer(3, k_weight, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        enc.set_buffer(7, image_mask, 0);
        enc.dispatch_threadgroups((t as usize, 4, 1), (1024, 1, 1));
    }

    // -----------------------------------------------------------------------
    // Dense helpers
    // -----------------------------------------------------------------------

    /// General BF16 linear `Y[T, N] = X[T, K] @ W[N, K]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if t == 1 && n % 4 == 0 && k % 16 == 0 {
            enc.set_pipeline(&self.bf16_linear_bf16_rows4);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, y, 0);
            set_u32(enc, 3, t);
            set_u32(enc, 4, n);
            set_u32(enc, 5, k);
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(4), 1, 1),
                (32, 1, 1),
            );
            return;
        }
        if (2..=16).contains(&t) && k % 16 == 0 {
            enc.set_pipeline(&self.bf16_linear_bf16_mma);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, y, 0);
            set_u32(enc, 3, t);
            set_u32(enc, 4, n);
            set_u32(enc, 5, k);
            enc.dispatch_threadgroups(
                (n as usize, 1, 1),
                (32, 1, 1),
            );
            return;
        }
        enc.set_pipeline(&self.bf16_linear_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, n);
        set_u32(enc, 5, k);
        enc.dispatch_threadgroups(
            (n as usize, (t as usize).div_ceil(8), 1),
            (32, 1, 1),
        );
    }

    /// Token embedding lookup broadcast across `streams` HC copies.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        token_ids: &Buffer,
        embed: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
        streams: u32,
        vocab: u32,
    ) {
        if t == 0 || d == 0 || streams == 0 {
            return;
        }
        enc.set_pipeline(&self.embed_lookup_bf16);
        enc.set_buffer(0, token_ids, 0);
        enc.set_buffer(1, embed, 0);
        enc.set_buffer(2, out, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        set_u32(enc, 5, streams);
        set_u32(enc, 6, vocab);
        enc.dispatch_threadgroups(
            ((d as usize).div_ceil(256), t as usize, streams as usize),
            (256, 1, 1),
        );
    }

    /// Token embedding lookup reading the token id from a GPU `uint` buffer
    /// slot and broadcasting across `streams` HC copies.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_from_slot_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        token_buf: &Buffer,
        token_slot: u32,
        embed: &Buffer,
        out: &Buffer,
        d: u32,
        streams: u32,
        vocab: u32,
    ) {
        if d == 0 || streams == 0 {
            return;
        }
        enc.set_pipeline(&self.embed_lookup_from_slot_bf16);
        enc.set_buffer(0, token_buf, 0);
        enc.set_buffer(1, embed, 0);
        enc.set_buffer(2, out, 0);
        set_u32(enc, 3, token_slot);
        set_u32(enc, 4, d);
        set_u32(enc, 5, streams);
        set_u32(enc, 6, vocab);
        enc.dispatch_threadgroups(
            ((d as usize).div_ceil(256), 1, streams as usize),
            (256, 1, 1),
        );
    }

    /// Copy `count` BF16 elements between buffer offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        src: &Buffer,
        src_offset_bytes: usize,
        dst: &Buffer,
        dst_offset_bytes: usize,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.copy_bf16);
        enc.set_buffer(0, src, src_offset_bytes);
        enc.set_buffer(1, dst, dst_offset_bytes);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(
            ((count as usize).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    /// Mean of the 4 HC streams into `out[t, col_offset + d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mean_hc_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        out_cols: u32,
        out_col_offset: u32,
    ) {
        self.mean_hc_bf16_at(
            enc,
            h,
            0,
            out,
            out_offset_bytes,
            t,
            d,
            out_cols,
            out_col_offset,
        );
    }

    /// Byte-offset variant of [`Self::mean_hc_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn mean_hc_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        h_offset_bytes: usize,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        out_cols: u32,
        out_col_offset: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.mean_hc_bf16);
        enc.set_buffer(0, h, h_offset_bytes);
        enc.set_buffer(1, out, out_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, d);
        set_u32(enc, 4, out_cols);
        set_u32(enc, 5, out_col_offset);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// HC pre-mix `out[t,d] = BF16(sum_i pre[t,i] * f32(h[t,i,d]))`.
    pub fn hc_pre_mix_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        pre: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.hc_pre_mix_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, pre, 0);
        enc.set_buffer(2, out, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Confidence head sigmoid scores `[T]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn confidence_head_sigmoid_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        hidden: &Buffer,
        markov: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
        r: u32,
    ) {
        self.confidence_head_sigmoid_bf16_at(
            enc, hidden, markov, weight, out, 0, t, d, r,
        );
    }

    /// Byte-offset variant of [`Self::confidence_head_sigmoid_bf16`].
    #[allow(clippy::too_many_arguments)]
    pub fn confidence_head_sigmoid_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        hidden: &Buffer,
        markov: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        r: u32,
    ) {
        self.confidence_head_sigmoid_bf16_at_offsets(
            enc,
            hidden,
            0,
            markov,
            weight,
            out,
            out_offset_bytes,
            t,
            d,
            r,
        );
    }

    /// Byte-offset variant of [`Self::confidence_head_sigmoid_bf16`] that
    /// binds both `hidden` and `out` at explicit byte offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn confidence_head_sigmoid_bf16_at_offsets(
        &self,
        enc: &mut ComputeEncoder<'_>,
        hidden: &Buffer,
        hidden_offset_bytes: usize,
        markov: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        d: u32,
        r: u32,
    ) {
        if t == 0 {
            return;
        }
        enc.set_pipeline(&self.confidence_head_sigmoid_bf16);
        enc.set_buffer(0, hidden, hidden_offset_bytes);
        enc.set_buffer(1, markov, 0);
        enc.set_buffer(2, weight, 0);
        enc.set_buffer(3, out, out_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, d);
        set_u32(enc, 6, r);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Fused `argmax_i(base_logits[i] + markov_bias[i])` writing
    /// `out_tokens[out_slot]`. NaNs map to `-INFINITY`; ties resolve to the
    /// lowest token index.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_add_argmax_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        base_logits: &Buffer,
        base_offset_bytes: usize,
        markov_bias: &Buffer,
        out_tokens: &Buffer,
        out_slot: u32,
        vocab_size: u32,
    ) {
        if vocab_size == 0 {
            return;
        }
        enc.set_pipeline(&self.dspark_add_argmax_f32);
        enc.set_buffer(0, base_logits, base_offset_bytes);
        enc.set_buffer(1, markov_bias, 0);
        enc.set_buffer(2, out_tokens, 0);
        set_u32(enc, 3, vocab_size);
        set_u32(enc, 4, out_slot);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// Scale BF16 `[n]` into FP32 `[n]` with intermediate BF16 rounding.
    pub fn scale_bf16_to_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        n: u32,
        scale: f32,
    ) {
        if n == 0 {
            return;
        }
        enc.set_pipeline(&self.scale_bf16_to_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, n);
        set_f32(enc, 3, scale);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    /// In-place or out-of-place `act_quant_fp4_gs16_e4m3`: rounds BF16
    /// `[rows, K]` to the FP4 E2M1 grid with group size 16 and E4M3 scales
    /// (`K % 16 == 0`).
    pub fn act_quant_fp4_gs16_e4m3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        rows: u32,
        k: u32,
    ) {
        let total_groups = (rows as usize).saturating_mul((k / 16) as usize);
        if total_groups == 0 {
            return;
        }
        enc.set_pipeline(&self.act_quant_fp4_gs16_e4m3);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, rows);
        set_u32(enc, 3, k);
        enc.dispatch_threadgroups((total_groups.div_ceil(2), 1, 1), (32, 1, 1));
    }

    /// In-place or out-of-place `act_quant_fp4_gs32_e8m0`: rounds BF16
    /// `[rows, K]` to the FP4 E2M1 grid with group size 32 and E8M0
    /// power-of-two scales (`K % 32 == 0`).
    pub fn act_quant_fp4_gs32_e8m0(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        rows: u32,
        k: u32,
    ) {
        let total_groups = (rows as usize).saturating_mul((k / 32) as usize);
        if total_groups == 0 {
            return;
        }
        enc.set_pipeline(&self.act_quant_fp4_gs32_e8m0);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, rows);
        set_u32(enc, 3, k);
        enc.dispatch_threadgroups((total_groups, 1, 1), (32, 1, 1));
    }

    /// Quantize BF16 `[rows, K]` to packed DeepSeek-V4.1 FP4 gs32 E8M0
    /// sparse-indexer format (`K / 2 + K / 32` bytes per row, `K % 32 == 0`).
    pub fn pack_fp4_gs32_e8m0(
        &self,
        enc: &mut ComputeEncoder<'_>,
        src: &Buffer,
        dst: &Buffer,
        rows: u32,
        k: u32,
    ) {
        self.pack_fp4_gs32_e8m0_at(enc, src, dst, 0, rows, k);
    }

    /// Byte-offset variant of [`Self::pack_fp4_gs32_e8m0`], writing at
    /// `dst_offset_bytes` in `dst` (for appending directly to `index_k`).
    pub fn pack_fp4_gs32_e8m0_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        src: &Buffer,
        dst: &Buffer,
        dst_offset_bytes: usize,
        rows: u32,
        k: u32,
    ) {
        let total_groups = (rows as usize).saturating_mul((k / 32) as usize);
        if total_groups == 0 {
            return;
        }
        enc.set_pipeline(&self.pack_fp4_gs32_e8m0);
        enc.set_buffer(0, src, 0);
        enc.set_buffer(1, dst, dst_offset_bytes);
        set_u32(enc, 2, rows);
        set_u32(enc, 3, k);
        enc.dispatch_threadgroups((total_groups, 1, 1), (32, 1, 1));
    }

    /// Quantize BF16 `[rows, K]` to packed DeepSeek-V4.1 FP4 compressed-KV
    /// format (`K / 2 + K / 16` bytes per row, `K % 16 == 0`).
    pub fn pack_fp4_gs16_e4m3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        src: &Buffer,
        dst: &Buffer,
        rows: u32,
        k: u32,
    ) {
        self.pack_fp4_gs16_e4m3_at(enc, src, dst, 0, rows, k);
    }

    /// Byte-offset variant of [`Self::pack_fp4_gs16_e4m3`], writing at
    /// `dst_offset_bytes` in `dst` (for appending directly to `comp_kv`).
    pub fn pack_fp4_gs16_e4m3_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        src: &Buffer,
        dst: &Buffer,
        dst_offset_bytes: usize,
        rows: u32,
        k: u32,
    ) {
        let total_groups = (rows as usize).saturating_mul((k / 16) as usize);
        if total_groups == 0 {
            return;
        }
        enc.set_pipeline(&self.pack_fp4_gs16_e4m3);
        enc.set_buffer(0, src, 0);
        enc.set_buffer(1, dst, dst_offset_bytes);
        set_u32(enc, 2, rows);
        set_u32(enc, 3, k);
        enc.dispatch_threadgroups((total_groups.div_ceil(2), 1, 1), (32, 1, 1));
    }
}

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, bytes_of(&value));
}

fn set_i32(enc: &mut ComputeEncoder<'_>, index: u32, value: i32) {
    enc.set_bytes(index, bytes_of(&value));
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, bytes_of(&value));
}

#[cfg(target_os = "macos")]
fn warn_mla_nax_fallback(err: &bf_metal::MetalError) {
    use std::sync::Once;
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "[bf-models] MLA-DSA NAX Metal 4 pipelines unavailable, using fallback: {err}"
        );
    });
}

#[cfg(not(target_os = "macos"))]
fn warn_mla_nax_fallback(_err: &bf_metal::MetalError) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_embeds_all_expected_kernels() {
        assert!(!MLA_DSA_METAL_SRC.is_empty());
        let includes: Vec<&str> = MLA_DSA_METAL_SRC
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("#include"))
            .collect();
        assert_eq!(
            includes,
            vec!["#include <metal_stdlib>", "#include <metal_simdgroup_matrix>"]
        );
        for kernel in [
            "compress_kv_ratio2_bf16",
            "compress_kv_ratio1_bf16",
            "sparse_indexer_scores_bf16",
            "sparse_indexer_scores_fp4",
            "sparse_indexer_scores_tree_mask_f32",
            "sparse_indexer_topk_select",
            "sparse_mla_attn_sink_bf16",
            "sparse_mla_attn_tree_bf16",
            "sparse_mla_attn_sink_packed_fp4",
            "sparse_mla_attn_tree_fp4",
            "engram_dequant_rows_bf16",
            "engram_gate_add_bf16",
            "bf16_linear_bf16",
            "bf16_linear_bf16_rows4",
            "bf16_linear_bf16_mma",
            "sparse_indexer_scores_candidates_bf16",
            "sparse_indexer_scores_candidates_fp4",
            "sparse_indexer_candidate_blocks",
            "sparse_indexer_block_max_f32",
            "sparse_indexer_candidate_blocks_from_max",
            "sparse_indexer_candidate_select",
            "embed_lookup_bf16",
            "embed_lookup_from_slot_bf16",
            "dspark_add_argmax_f32",
            "act_quant_fp4_gs16_e4m3",
            "act_quant_fp4_gs32_e8m0",
            "pack_fp4_gs16_e4m3",
            "pack_fp4_gs32_e8m0",
        ] {
            assert!(
                MLA_DSA_METAL_SRC.contains(&format!("kernel void {kernel}(")),
                "missing kernel {kernel}"
            );
        }
    }

    #[test]
    fn nax_shader_embeds_expected_kernels() {
        assert!(!MLA_DSA_NAX_METAL_SRC.is_empty());
        assert!(MLA_DSA_NAX_METAL_SRC.contains(
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"
        ));
        for kernel in [
            "sparse_indexer_scores_nax_bf16",
            "sparse_indexer_scores_candidates_nax_bf16",
            "sparse_indexer_scores_nax_fp4",
            "sparse_indexer_scores_candidates_nax_fp4",
        ] {
            assert!(
                MLA_DSA_NAX_METAL_SRC
                    .contains(&format!("kernel void {kernel}(")),
                "missing kernel {kernel}"
            );
        }
    }
}
