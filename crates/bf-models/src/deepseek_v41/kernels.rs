//! DeepSeek-V4.1-Flash (`oQ4e`) Metal kernel compilation, caching, and dispatch.
//!
//! The two standalone MSL sources (`quant_linear.metal` and `ops.metal`) are embedded
//! with [`include_str!`] and compiled once into cached [`ComputePipeline`]s. Every
//! dispatch method encodes directly into a borrowed [`ComputeEncoder`] so an entire
//! layer can be recorded into a single command buffer without host synchronization.

use std::f64::consts::PI;
use std::sync::OnceLock;

use bf_metal::{Buffer, ComputeEncoder, ComputePipeline, Device, Result as MetalResult};
use bytemuck::bytes_of;

/// Embedded source for `metal/deepseek_v41/quant_linear.metal`.
pub const QUANT_LINEAR_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/quant_linear.metal");

/// Embedded source for `metal/deepseek_v41/ops.metal`.
pub const OPS_METAL_SRC: &str = include_str!("../../../../metal/deepseek_v41/ops.metal");

/// Embedded source for `metal/deepseek_v41/nax_linear.metal` (Metal 4 / NAX).
pub const NAX_LINEAR_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/nax_linear.metal");

/// Embedded source for `metal/deepseek_v41/sampling.metal`.
pub const SAMPLING_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/sampling.metal");

/// Sparse top-K support size emitted by the GPU DSpark draft sampler.
pub const DSPARK_SPARSE_Q_K: usize = 512;

/// Sparse top-K support size emitted by the GPU target distribution extractor.
pub const TARGET_SPARSE_P_N: usize = 1024;

/// Maximum sparse subtraction support accepted by
/// `v41_softmax_sample_residual_f32`.
pub const RESIDUAL_SAMPLE_Q_MAX: usize = 512;

/// Number of reduction threadgroups used by the multi-stage GPU sampler.
pub const NUM_REDUCE_TGS: u32 = 64;

/// Maximum per-row stage-1 partial maxima slots (matches `V41_SAMPLE_STAGE1_STRIDE`).
const SAMPLING_STAGE1_STRIDE: usize = 1024;

/// Maximum number of target rows handled by the multi-stage GPU extraction
/// pipeline before falling back to the single-TG-per-row kernel.
pub const MAX_EXTRACT_ROWS: u32 = 32;

const SAMPLING_STAGE: usize = TARGET_SPARSE_P_N;
const SAMPLING_HIST_BINS: usize = 511;
const SAMPLING_ROW_META_STRIDE: usize = 16;

/// Persistent scratch buffers shared by the multi-stage GPU sampling and
/// target extraction pipelines.
struct SamplingScratch {
    tg_max: Buffer,
    tg_pos_inf: Buffer,
    tg_sum_exp: Buffer,
    tg_sum_exp_lt511: Buffer,
    row_hist: Buffer,
    row_counters: Buffer,
    row_fast_count: Buffer,
    row_meta: Buffer,
    row_cand_val: Buffer,
    row_cand_id: Buffer,
    indirect_args: Buffer,
}

impl SamplingScratch {
    fn new(device: &Device) -> MetalResult<Self> {
        let rows = MAX_EXTRACT_ROWS as usize;
        let tgs = NUM_REDUCE_TGS as usize;
        Ok(Self {
            tg_max: device.new_buffer(rows * SAMPLING_STAGE1_STRIDE * 4)?,
            tg_pos_inf: device.new_buffer(rows * SAMPLING_STAGE1_STRIDE * 4)?,
            tg_sum_exp: device.new_buffer(rows * tgs * 4)?,
            tg_sum_exp_lt511: device.new_buffer(rows * tgs * 4)?,
            row_hist: device.new_buffer(rows * SAMPLING_HIST_BINS * 4)?,
            row_counters: device.new_buffer(rows * 2 * 4)?,
            row_fast_count: device.new_buffer(rows * 4)?,
            row_meta: device.new_buffer(rows * SAMPLING_ROW_META_STRIDE * 4)?,
            row_cand_val: device.new_buffer(rows * SAMPLING_STAGE * 4)?,
            row_cand_id: device.new_buffer(rows * SAMPLING_STAGE * 4)?,
            // One MTLDispatchThreadgroupsIndirectArguments triple for the
            // fused slow-path fallback kernel.
            indirect_args: device.new_buffer(12)?,
        })
    }
}

/// Whether the Metal 4 NAX 16-head MLA attention kernels are disabled via
/// `BF_DISABLE_NAX_MLA=1`. Resolved once per process.
pub(crate) fn nax_mla_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("BF_DISABLE_NAX_MLA").ok().as_deref() == Some("1")
    })
}

/// Maximum `split_k * T` product allocated in FlashDecoding MLA partial
/// scratch buffers (`4 * 16 = 64`, `8 * 2 = 16 <= 64`).
pub const FLASH_MLA_MAX_ST: usize = 64;

/// Maximum query row count supported by Split-K FlashDecoding MLA.
pub const FLASH_MLA_MAX_T: u32 = 16;

fn flash_decode_mla_disabled_for(env_val: Option<&str>) -> bool {
    env_val.map(str::trim) == Some("0")
}

/// Whether Split-K FlashDecoding MLA + fused `rope_act_quant` is disabled via
/// `BF_FLASH_DECODE_MLA=0` (default ON). Resolved once per process.
pub(crate) fn flash_decode_mla_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        flash_decode_mla_disabled_for(
            std::env::var("BF_FLASH_DECODE_MLA").ok().as_deref(),
        )
    })
}

/// Cached NAX (MetalPerformancePrimitives 16x32x16) compute pipelines.
pub struct NaxPipelines {
    pub mxfp8_linear_nax_bf16: ComputePipeline,
    pub mxfp8_linear_nax_f32: ComputePipeline,
    pub mxfp8_linear_nax_splitk_partial_f32: ComputePipeline,
    pub mxfp8_linear_nax_prefill_bf16: ComputePipeline,
    pub mxfp8_linear_nax_prefill_f32: ComputePipeline,
    pub mxfp8_linear_nax_prefill_64x64_bf16: ComputePipeline,
    pub mxfp8_shared_gate_up_swiglu_nax: ComputePipeline,
    pub mxfp8_shared_gate_up_swiglu_nax_prefill: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped_nax: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped_nax_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped_nax: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped_nax_ps3: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped32_nax: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped32_nax: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped32_nax_ps3: ComputePipeline,
    pub head_bf16_fp32_nax: ComputePipeline,
    pub wo_a_grouped_nax_bf16: ComputePipeline,
    pub wo_a_grouped_nax_prefill: ComputePipeline,
    pub wo_a_grouped_nax_prefill_64: ComputePipeline,
    pub wo_a_grouped_act_quant_nax_bf16: ComputePipeline,
    pub wo_a_grouped_act_quant_only_nax_bf16: ComputePipeline,
    pub wo_a_grouped_act_quant_nax_prefill: ComputePipeline,
    pub wo_a_grouped_act_quant_nax_prefill_64: ComputePipeline,
    pub mxfp8_dual_linear_nax_bf16: ComputePipeline,
    pub mxfp8_wqb_rope_nax_bf16: ComputePipeline,
    pub mxfp8_wob_hc_post_nax_bf16: ComputePipeline,
    pub bf16_linear_nax_prefill: ComputePipeline,
    pub bf16_linear_nax_prefill_64x64: ComputePipeline,
    pub gate_scores_ssp_nax_bf16: ComputePipeline,
    pub gate_scores_ssp_nax_e32_bf16: ComputePipeline,
    pub sparse_mla_attn_sink_packed_fp4_nax_h16: ComputePipeline,
    pub sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16: ComputePipeline,
    pub sparse_mla_flash_reduce_rope_aq_bf16: ComputePipeline,
    pub local_attn_sink_bf16_nax_h16: ComputePipeline,
    pub sparse_mla_attn_tree_fp4_nax_h16: ComputePipeline,
    pub local_attn_sink_tree_bf16_nax_h16: ComputePipeline,
}

/// Alias for [`NaxPipelines`].
pub type NaxLinearPipelines = NaxPipelines;

const NAX_MAX_S: u32 = 8;
const NAX_SPLIT_BUDGET: u64 = 1280;

/// Pick the K-split simdgroup count for a NAX 32-row tile dispatch.
fn nax_split(total_rows: u32, k: u32) -> u32 {
    let groups = k / 32;
    if groups == 0 {
        return 1;
    }
    let tiles = ((total_rows / 32) as u64).max(1);
    let mut s = 2u32;
    while s < NAX_MAX_S && tiles * (s as u64) * 2 <= NAX_SPLIT_BUDGET {
        s *= 2;
    }
    if total_rows >= 65536 {
        s = s.max(4);
    }
    while s > 1 && s > groups {
        s /= 2;
    }
    s
}

/// Pick the K-split simdgroup count for the grouped MXFP4 expert kernels.
/// These shapes are large enough to saturate the GPU at the maximum split,
/// and a larger split measurably improves latency hiding on M5 Ultra.
fn nax_grouped_split(k: u32) -> u32 {
    let groups = k / 32;
    if groups == 0 {
        return 1;
    }
    let mut s = NAX_MAX_S;
    while s > 1 && s > groups {
        s /= 2;
    }
    s
}

fn nax_red_floats(s: u32) -> u32 {
    if s > 1 { (s / 2) * 512 } else { 0 }
}

fn set_nax_tg_mem(enc: &mut ComputeEncoder<'_>, floats: u32) {
    enc.set_threadgroup_memory_length(0, (floats.max(1) as usize) * 4);
}

/// Cached compute pipelines for all DeepSeek-V4.1-Flash core kernels.
pub struct DeepSeekKernels {
    // quant_linear.metal
    pub act_quant_fp8_gs32: ComputePipeline,
    pub mxfp8_linear_bf16: ComputePipeline,
    pub mxfp8_linear_f32: ComputePipeline,
    pub mxfp8_linear_bf16_mma: ComputePipeline,
    pub mxfp8_linear_splitk_partial_f32: ComputePipeline,
    pub splitk_reduce_f32_to_bf16: ComputePipeline,
    pub splitk_reduce_f32: ComputePipeline,
    pub mxfp8_dual_linear_bf16: ComputePipeline,
    pub mxfp8_wqb_rope_bf16: ComputePipeline,
    pub mxfp8_wob_hc_post_t1: ComputePipeline,
    pub mxfp8_woa_act_quant_bf16: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted: ComputePipeline,
    pub mxfp4_expert_down_weighted_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted_rows4: ComputePipeline,
    pub mxfp4_expert_down_weighted_rows4_ps3: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped: ComputePipeline,
    pub mxfp4_expert_gate_up_swiglu_grouped_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped_ps3: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped_rows4: ComputePipeline,
    pub mxfp4_expert_down_weighted_grouped_rows4_ps3: ComputePipeline,
    pub mxfp4_expert_down_combine_hc_post_t1: ComputePipeline,
    pub mxfp4_expert_down_combine_hc_post_t1_ps3: ComputePipeline,
    pub mxfp8_shared_gate_up_swiglu: ComputePipeline,
    pub mxfp8_shared_gate_up_swiglu_ssp_t1: ComputePipeline,
    pub mxfp8_shared_w2_gate_topk_t1: ComputePipeline,
    pub head_bf16_fp32: ComputePipeline,
    pub markov_head_add_argmax_stage1: ComputePipeline,
    pub markov_head_add_argmax_stage2: ComputePipeline,
    pub argmax_rows_f32: ComputePipeline,
    pub v41_pack_routes_grouped: ComputePipeline,
    pub moe_combine_local_routes_bf16: ComputePipeline,
    pub moe_combine_local_routes_f32: ComputePipeline,
    // sampling.metal
    pub markov_head_add_f32: ComputePipeline,
    pub markov_head_add_stage1_max_f32: ComputePipeline,
    pub sample_topk_nucleus_f32: ComputePipeline,
    pub extract_target_topk_nucleus_f32: ComputePipeline,
    pub sampling_stage1_max_f32: ComputePipeline,
    pub sampling_stage2_sum_hist_f32: ComputePipeline,
    pub sampling_resolve_f32: ComputePipeline,
    pub sampling_slow_fallback_f32: ComputePipeline,
    pub sample_topk_nucleus_finalize_f32: ComputePipeline,
    pub extract_target_topk_nucleus_finalize_f32: ComputePipeline,
    pub v41_softmax_row_norm_f32: ComputePipeline,
    pub v41_softmax_sample_residual_f32: ComputePipeline,
    sampling_scratch: SamplingScratch,
    // ops.metal
    pub rmsnorm_bf16: ComputePipeline,
    pub rmsnorm_act_quant_bf16: ComputePipeline,
    pub attn_mid_norm_rope_aq_bf16: ComputePipeline,
    pub attn_mid_norm_rope_aq_batch_bf16: ComputePipeline,
    pub hc_mix_sinkhorn: ComputePipeline,
    pub hc_mix_dot_f32: ComputePipeline,
    pub hc_mix_dot_t1_split: ComputePipeline,
    pub hc_mix_dot_batch_split: ComputePipeline,
    pub hc_pre_norm_t1_apply: ComputePipeline,
    pub hc_mix_pre_norm_batch_bf16: ComputePipeline,
    pub hc_mix_sinkhorn_finish: ComputePipeline,
    pub hc_pre_norm_bf16: ComputePipeline,
    pub hc_pre_rmsnorm_act_quant_fp8: ComputePipeline,
    pub hc_post_bf16: ComputePipeline,
    pub hc_post_f32_bf16: ComputePipeline,
    pub dist_fast_sync_fence: ComputePipeline,
    pub rope_bf16: ComputePipeline,
    pub rope_act_quant_bf16: ComputePipeline,
    pub wo_a_grouped_bf16: ComputePipeline,
    pub gate_sqrtsoftplus_topk: ComputePipeline,
    pub gate_scores_bf16: ComputePipeline,
    pub gate_scores_ssp_bf16: ComputePipeline,
    pub gate_topk_from_scores: ComputePipeline,
    pub gate_topk_from_scores_ssp: ComputePipeline,
    pub gate_topk_from_scores_ssp_masked: ComputePipeline,
    pub moe_combine_bf16: ComputePipeline,
    pub moe_combine_hc_post_bf16: ComputePipeline,
    pub map_experts_to_slots: ComputePipeline,
    pub map_experts_to_slots_and_zero_tail: ComputePipeline,
    pub spec_zero_indirect_tail: ComputePipeline,
    pub group_routes_by_expert: ComputePipeline,
    pub local_attn_sink_bf16: ComputePipeline,
    pub local_attn_sink_tree_bf16: ComputePipeline,
    pub local_attn_sink_rope_aq_bf16: ComputePipeline,
    pub assemble_local_kv_bf16: ComputePipeline,
    // nax_linear.metal (Metal 4 / M5 NAX)
    pub nax: Option<NaxPipelines>,
}

impl DeepSeekKernels {
    /// Compile both embedded MSL libraries and cache every compute pipeline.
    pub fn new(device: &Device) -> MetalResult<Self> {
        let quant_lib = device.compile_library(QUANT_LINEAR_METAL_SRC, true)?;
        let ops_lib = device.compile_library(OPS_METAL_SRC, true)?;
        let sampling_lib = device.compile_library(SAMPLING_METAL_SRC, true)?;
        let nax = if device.supports_nax()
            && std::env::var("BF_DISABLE_NAX").as_deref() != Ok("1")
        {
            let compiled = device
                .compile_library_metal4(NAX_LINEAR_METAL_SRC, true)
                .and_then(|lib| {
                    Ok(NaxPipelines {
                        mxfp8_linear_nax_bf16: lib
                            .get_pipeline("mxfp8_linear_nax_bf16")?,
                        mxfp8_linear_nax_f32: lib
                            .get_pipeline("mxfp8_linear_nax_f32")?,
                        mxfp8_linear_nax_splitk_partial_f32: lib
                            .get_pipeline("mxfp8_linear_nax_splitk_partial_f32")?,
                        mxfp8_linear_nax_prefill_bf16: lib
                            .get_pipeline("mxfp8_linear_nax_prefill_bf16")?,
                        mxfp8_linear_nax_prefill_f32: lib
                            .get_pipeline("mxfp8_linear_nax_prefill_f32")?,
                        mxfp8_linear_nax_prefill_64x64_bf16: lib
                            .get_pipeline("mxfp8_linear_nax_prefill_64x64_bf16")?,
                        mxfp8_shared_gate_up_swiglu_nax: lib
                            .get_pipeline("mxfp8_shared_gate_up_swiglu_nax")?,
                        mxfp8_shared_gate_up_swiglu_nax_prefill: lib
                            .get_pipeline(
                                "mxfp8_shared_gate_up_swiglu_nax_prefill",
                            )?,
                        mxfp4_expert_gate_up_swiglu_grouped_nax: lib
                            .get_pipeline("mxfp4_expert_gate_up_swiglu_grouped_nax")?,
                        mxfp4_expert_gate_up_swiglu_grouped_nax_ps3: lib
                            .get_pipeline(
                                "mxfp4_expert_gate_up_swiglu_grouped_nax_ps3",
                            )?,
                        mxfp4_expert_down_weighted_grouped_nax: lib
                            .get_pipeline(
                                "mxfp4_expert_down_weighted_grouped_nax",
                            )?,
                        mxfp4_expert_down_weighted_grouped_nax_ps3: lib
                            .get_pipeline(
                                "mxfp4_expert_down_weighted_grouped_nax_ps3",
                            )?,
                        mxfp4_expert_gate_up_swiglu_grouped32_nax: lib
                            .get_pipeline(
                                "mxfp4_expert_gate_up_swiglu_grouped32_nax",
                            )?,
                        mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3: lib
                            .get_pipeline(
                                "mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3",
                            )?,
                        mxfp4_expert_down_weighted_grouped32_nax: lib
                            .get_pipeline(
                                "mxfp4_expert_down_weighted_grouped32_nax",
                            )?,
                        mxfp4_expert_down_weighted_grouped32_nax_ps3: lib
                            .get_pipeline(
                                "mxfp4_expert_down_weighted_grouped32_nax_ps3",
                            )?,
                        head_bf16_fp32_nax: lib
                            .get_pipeline("head_bf16_fp32_nax")?,
                        wo_a_grouped_nax_bf16: lib
                            .get_pipeline("wo_a_grouped_nax_bf16")?,
                        wo_a_grouped_nax_prefill: lib
                            .get_pipeline("wo_a_grouped_nax_prefill")?,
                        wo_a_grouped_nax_prefill_64: lib
                            .get_pipeline("wo_a_grouped_nax_prefill_64")?,
                        wo_a_grouped_act_quant_nax_bf16: lib
                            .get_pipeline("wo_a_grouped_act_quant_nax_bf16")?,
                        wo_a_grouped_act_quant_only_nax_bf16: lib
                            .get_pipeline(
                                "wo_a_grouped_act_quant_only_nax_bf16",
                            )?,
                        wo_a_grouped_act_quant_nax_prefill: lib
                            .get_pipeline(
                                "wo_a_grouped_act_quant_nax_prefill",
                            )?,
                        wo_a_grouped_act_quant_nax_prefill_64: lib
                            .get_pipeline(
                                "wo_a_grouped_act_quant_nax_prefill_64",
                            )?,
                        mxfp8_dual_linear_nax_bf16: lib
                            .get_pipeline("mxfp8_dual_linear_nax_bf16")?,
                        mxfp8_wqb_rope_nax_bf16: lib
                            .get_pipeline("mxfp8_wqb_rope_nax_bf16")?,
                        mxfp8_wob_hc_post_nax_bf16: lib
                            .get_pipeline("mxfp8_wob_hc_post_nax_bf16")?,
                        bf16_linear_nax_prefill: lib
                            .get_pipeline("bf16_linear_nax_prefill")?,
                        bf16_linear_nax_prefill_64x64: lib
                            .get_pipeline("bf16_linear_nax_prefill_64x64")?,
                        gate_scores_ssp_nax_bf16: lib
                            .get_pipeline("gate_scores_ssp_nax_bf16")?,
                        gate_scores_ssp_nax_e32_bf16: lib
                            .get_pipeline("gate_scores_ssp_nax_e32_bf16")?,
                        sparse_mla_attn_sink_packed_fp4_nax_h16: lib
                            .get_pipeline(
                                "sparse_mla_attn_sink_packed_fp4_nax_h16",
                            )?,
                        sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16:
                            lib.get_pipeline(
                                "sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16",
                            )?,
                        sparse_mla_flash_reduce_rope_aq_bf16: lib
                            .get_pipeline(
                                "sparse_mla_flash_reduce_rope_aq_bf16",
                            )?,
                        local_attn_sink_bf16_nax_h16: lib
                            .get_pipeline("local_attn_sink_bf16_nax_h16")?,
                        sparse_mla_attn_tree_fp4_nax_h16: lib
                            .get_pipeline(
                                "sparse_mla_attn_tree_fp4_nax_h16",
                            )?,
                        local_attn_sink_tree_bf16_nax_h16: lib
                            .get_pipeline(
                                "local_attn_sink_tree_bf16_nax_h16",
                            )?,
                    })
                });
            match compiled {
                Ok(pipelines) => Some(pipelines),
                Err(err) => {
                    eprintln!(
                        "[bf-models] NAX Metal 4 pipelines unavailable, using fallback: {err}"
                    );
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            act_quant_fp8_gs32: quant_lib.get_pipeline("act_quant_fp8_gs32")?,
            mxfp8_linear_bf16: quant_lib.get_pipeline("mxfp8_linear_bf16")?,
            mxfp8_linear_f32: quant_lib.get_pipeline("mxfp8_linear_f32")?,
            mxfp8_linear_bf16_mma: quant_lib
                .get_pipeline("mxfp8_linear_bf16_mma")?,
            mxfp8_linear_splitk_partial_f32: quant_lib
                .get_pipeline("mxfp8_linear_splitk_partial_f32")?,
            splitk_reduce_f32_to_bf16: quant_lib
                .get_pipeline("splitk_reduce_f32_to_bf16")?,
            splitk_reduce_f32: quant_lib
                .get_pipeline("splitk_reduce_f32")?,
            mxfp8_dual_linear_bf16: quant_lib
                .get_pipeline("mxfp8_dual_linear_bf16")?,
            mxfp8_wqb_rope_bf16: quant_lib
                .get_pipeline("mxfp8_wqb_rope_bf16")?,
            mxfp8_wob_hc_post_t1: quant_lib
                .get_pipeline("mxfp8_wob_hc_post_t1")?,
            mxfp8_woa_act_quant_bf16: quant_lib
                .get_pipeline("mxfp8_woa_act_quant_bf16")?,
            mxfp4_expert_gate_up_swiglu: quant_lib
                .get_pipeline("mxfp4_expert_gate_up_swiglu")?,
            mxfp4_expert_gate_up_swiglu_ps3: quant_lib
                .get_pipeline("mxfp4_expert_gate_up_swiglu_ps3")?,
            mxfp4_expert_down_weighted: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted")?,
            mxfp4_expert_down_weighted_ps3: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_ps3")?,
            mxfp4_expert_down_weighted_rows4: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_rows4")?,
            mxfp4_expert_down_weighted_rows4_ps3: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_rows4_ps3")?,
            mxfp4_expert_gate_up_swiglu_grouped: quant_lib
                .get_pipeline("mxfp4_expert_gate_up_swiglu_grouped")?,
            mxfp4_expert_gate_up_swiglu_grouped_ps3: quant_lib
                .get_pipeline("mxfp4_expert_gate_up_swiglu_grouped_ps3")?,
            mxfp4_expert_down_weighted_grouped: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_grouped")?,
            mxfp4_expert_down_weighted_grouped_ps3: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_grouped_ps3")?,
            mxfp4_expert_down_weighted_grouped_rows4: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_grouped_rows4")?,
            mxfp4_expert_down_weighted_grouped_rows4_ps3: quant_lib
                .get_pipeline("mxfp4_expert_down_weighted_grouped_rows4_ps3")?,
            mxfp4_expert_down_combine_hc_post_t1: quant_lib
                .get_pipeline("mxfp4_expert_down_combine_hc_post_t1")?,
            mxfp4_expert_down_combine_hc_post_t1_ps3: quant_lib
                .get_pipeline("mxfp4_expert_down_combine_hc_post_t1_ps3")?,
            mxfp8_shared_gate_up_swiglu: quant_lib
                .get_pipeline("mxfp8_shared_gate_up_swiglu")?,
            mxfp8_shared_gate_up_swiglu_ssp_t1: quant_lib
                .get_pipeline("mxfp8_shared_gate_up_swiglu_ssp_t1")?,
            mxfp8_shared_w2_gate_topk_t1: quant_lib
                .get_pipeline("mxfp8_shared_w2_gate_topk_t1")?,
            head_bf16_fp32: quant_lib.get_pipeline("head_bf16_fp32")?,
            markov_head_add_argmax_stage1: quant_lib
                .get_pipeline("markov_head_add_argmax_stage1")?,
            markov_head_add_argmax_stage2: quant_lib
                .get_pipeline("markov_head_add_argmax_stage2")?,
            argmax_rows_f32: quant_lib.get_pipeline("argmax_rows_f32")?,
            v41_pack_routes_grouped: quant_lib
                .get_pipeline("v41_pack_routes_grouped")?,
            moe_combine_local_routes_bf16: quant_lib
                .get_pipeline("moe_combine_local_routes_bf16")?,
            moe_combine_local_routes_f32: quant_lib
                .get_pipeline("moe_combine_local_routes_f32")?,
            markov_head_add_f32: sampling_lib
                .get_pipeline("markov_head_add_f32")?,
            markov_head_add_stage1_max_f32: sampling_lib
                .get_pipeline("markov_head_add_stage1_max_f32")?,
            sample_topk_nucleus_f32: sampling_lib
                .get_pipeline("sample_topk_nucleus_f32")?,
            extract_target_topk_nucleus_f32: sampling_lib
                .get_pipeline("extract_target_topk_nucleus_f32")?,
            sampling_stage1_max_f32: sampling_lib
                .get_pipeline("v41_sampling_stage1_max_f32")?,
            sampling_stage2_sum_hist_f32: sampling_lib
                .get_pipeline("v41_sampling_stage2_sum_hist_f32")?,
            sampling_resolve_f32: sampling_lib
                .get_pipeline("v41_sampling_resolve_f32")?,
            sampling_slow_fallback_f32: sampling_lib
                .get_pipeline("v41_sampling_slow_fallback_f32")?,
            sample_topk_nucleus_finalize_f32: sampling_lib
                .get_pipeline("sample_topk_nucleus_finalize_f32")?,
            extract_target_topk_nucleus_finalize_f32: sampling_lib
                .get_pipeline("extract_target_topk_nucleus_finalize_f32")?,
            v41_softmax_row_norm_f32: sampling_lib
                .get_pipeline("v41_softmax_row_norm_f32")?,
            v41_softmax_sample_residual_f32: sampling_lib
                .get_pipeline("v41_softmax_sample_residual_f32")?,
            sampling_scratch: SamplingScratch::new(device)?,
            rmsnorm_bf16: ops_lib.get_pipeline("rmsnorm_bf16")?,
            rmsnorm_act_quant_bf16: ops_lib
                .get_pipeline("rmsnorm_act_quant_bf16")?,
            attn_mid_norm_rope_aq_bf16: ops_lib
                .get_pipeline("attn_mid_norm_rope_aq_bf16")?,
            attn_mid_norm_rope_aq_batch_bf16: ops_lib
                .get_pipeline("attn_mid_norm_rope_aq_batch_bf16")?,
            hc_mix_sinkhorn: ops_lib.get_pipeline("hc_mix_sinkhorn")?,
            hc_mix_dot_f32: ops_lib.get_pipeline("hc_mix_dot_f32")?,
            hc_mix_dot_t1_split: ops_lib
                .get_pipeline("hc_mix_dot_t1_split")?,
            hc_mix_dot_batch_split: ops_lib
                .get_pipeline("hc_mix_dot_batch_split")?,
            hc_pre_norm_t1_apply: ops_lib
                .get_pipeline("hc_pre_norm_t1_apply")?,
            hc_mix_pre_norm_batch_bf16: ops_lib
                .get_pipeline("hc_mix_pre_norm_batch_bf16")?,
            hc_mix_sinkhorn_finish: ops_lib
                .get_pipeline("hc_mix_sinkhorn_finish")?,
            hc_pre_norm_bf16: ops_lib.get_pipeline("hc_pre_norm_bf16")?,
            hc_pre_rmsnorm_act_quant_fp8: ops_lib
                .get_pipeline("hc_pre_rmsnorm_act_quant_fp8")?,
            hc_post_bf16: ops_lib.get_pipeline("hc_post_bf16")?,
            hc_post_f32_bf16: ops_lib.get_pipeline("hc_post_f32_bf16")?,
            dist_fast_sync_fence: ops_lib.get_pipeline("dist_fast_sync_fence")?,
            rope_bf16: ops_lib.get_pipeline("rope_bf16")?,
            rope_act_quant_bf16: ops_lib
                .get_pipeline("rope_act_quant_bf16")?,
            wo_a_grouped_bf16: ops_lib.get_pipeline("wo_a_grouped_bf16")?,
            gate_sqrtsoftplus_topk: ops_lib.get_pipeline("gate_sqrtsoftplus_topk")?,
            gate_scores_bf16: ops_lib.get_pipeline("gate_scores_bf16")?,
            gate_scores_ssp_bf16: ops_lib
                .get_pipeline("gate_scores_ssp_bf16")?,
            gate_topk_from_scores: ops_lib
                .get_pipeline("gate_topk_from_scores")?,
            gate_topk_from_scores_ssp: ops_lib
                .get_pipeline("gate_topk_from_scores_ssp")?,
            gate_topk_from_scores_ssp_masked: ops_lib
                .get_pipeline("gate_topk_from_scores_ssp_masked")?,
            moe_combine_bf16: ops_lib.get_pipeline("moe_combine_bf16")?,
            moe_combine_hc_post_bf16: ops_lib
                .get_pipeline("moe_combine_hc_post_bf16")?,
            map_experts_to_slots: ops_lib
                .get_pipeline("map_experts_to_slots")?,
            map_experts_to_slots_and_zero_tail: ops_lib
                .get_pipeline("map_experts_to_slots_and_zero_tail")?,
            spec_zero_indirect_tail: ops_lib
                .get_pipeline("spec_zero_indirect_tail")?,
            group_routes_by_expert: ops_lib
                .get_pipeline("group_routes_by_expert")?,
            local_attn_sink_bf16: ops_lib.get_pipeline("local_attn_sink_bf16")?,
            local_attn_sink_tree_bf16: ops_lib
                .get_pipeline("local_attn_sink_tree_bf16")?,
            local_attn_sink_rope_aq_bf16: ops_lib
                .get_pipeline("local_attn_sink_rope_aq_bf16")?,
            assemble_local_kv_bf16: ops_lib
                .get_pipeline("assemble_local_kv_bf16")?,
            nax,
        })
    }

    /// Alias for [`DeepSeekKernels::new`].
    pub fn from_device(device: &Device) -> MetalResult<Self> {
        Self::new(device)
    }

    /// Whether the Metal 4 NAX pipelines were compiled and are active.
    pub fn nax_available(&self) -> bool {
        self.nax.is_some()
    }

    /// Alias for [`Self::nax_available`].
    pub fn has_nax(&self) -> bool {
        self.nax.is_some()
    }

    /// Explicit NAX dispatch for MXFP8 linear (`T = 1..=16`).
    /// Returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_split(n, k);
        enc.set_pipeline(&nax.mxfp8_linear_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// NAX FP32-output MXFP8 linear (`T <= 16`, `N % 32 == 0`, `K % 32 == 0`)
    /// for lossless TP=2 `wo_b` FP32 AllReduce.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_split(n, k);
        enc.set_pipeline(&nax.mxfp8_linear_nax_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// NAX Split-K partial pass (`T in 1..=16`, `N % 32 == 0`, `K % 32 == 0`,
    /// `split_k >= 1`), writing deterministic FP32 partials `[split_k, T, N]`.
    /// Returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_splitk_partial_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        partials: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        split_k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0
            || t > 16
            || n == 0
            || k == 0
            || split_k == 0
            || n % 32 != 0
            || k % 32 != 0
        {
            return false;
        }
        let g_per_split = (k / 32).div_ceil(split_k);
        let split_s = nax_split(
            n.saturating_mul(split_k),
            g_per_split.saturating_mul(32),
        );
        enc.set_pipeline(&nax.mxfp8_linear_nax_splitk_partial_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, partials, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split_s);
        set_u32(enc, 8, split_k);
        set_nax_tg_mem(enc, nax_red_floats(split_s));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, split_k as usize),
            ((split_s * 32) as usize, 1, 1),
        );
        true
    }

    /// NAX FP32-output MXFP8 linear prefill (`T > 16`, `N % 32 == 0`, `K % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_prefill_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.mxfp8_linear_nax_prefill_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((n / 32) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for MXFP8 linear prefill (`T > 16`). Automatically
    /// selects the 64x64 kernel when `T >= 32 && N % 64 == 0`, otherwise uses
    /// the 32-column kernel. Returns `false` when NAX is unavailable or the
    /// shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_prefill_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        if t >= 32
            && n % 64 == 0
            && self.mxfp8_linear_nax_prefill_64x64_bf16(
                enc, x, w, s, y, t, n, k,
            )
        {
            return true;
        }
        enc.set_pipeline(&nax.mxfp8_linear_nax_prefill_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((n / 32) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for the 64x64 tiled MXFP8 linear prefill kernel
    /// (`T > 16`, `N % 64 == 0`, `K % 32 == 0`). Returns `false` when NAX is
    /// unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_nax_prefill_64x64_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 64 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.mxfp8_linear_nax_prefill_64x64_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((n / 64) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused shared gate/up + SwiGLU + act_quant.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_shared_gate_up_swiglu_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        swiglu_limit: f32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_split(n, k).max(2);
        enc.set_pipeline(&nax.mxfp8_shared_gate_up_swiglu_nax);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, y, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_f32(enc, 9, swiglu_limit);
        set_u32(enc, 10, split);
        let half = split / 2;
        let red_half = if half > 1 { (half / 2) * 512 } else { 0 };
        set_nax_tg_mem(enc, 2 * red_half.max(512));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }


    /// Explicit NAX dispatch for fused shared gate/up + SwiGLU + act_quant
    /// prefill (`T > 16`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_shared_gate_up_swiglu_nax_prefill(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        swiglu_limit: f32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.mxfp8_shared_gate_up_swiglu_nax_prefill);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, y, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_f32(enc, 9, swiglu_limit);
        enc.dispatch_threadgroups(
            ((n / 32) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert gate/up + SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped_nax(
            false, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert gate/up + SwiGLU (ps3).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped_nax(
            true, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gate_up_grouped_nax(
        &self,
        packed_scales: bool,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || n == 0 || k == 0 || e == 0 || r == 0
            || n % 32 != 0 || k % 32 != 0
        {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_gate_up_swiglu_grouped_nax_ps3
        } else {
            &nax.mxfp4_expert_gate_up_swiglu_grouped_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, grp_expert, 0);
        enc.set_buffer(6, grp_count, 0);
        enc.set_buffer(7, grp_tokens, 0);
        enc.set_buffer(8, grp_routes, 0);
        enc.set_buffer(9, y, 0);
        enc.set_buffer(18, gate_w, 0);
        set_u32(enc, 10, t);
        set_u32(enc, 11, n);
        set_u32(enc, 12, k);
        set_u32(enc, 13, e);
        set_f32(enc, 14, swiglu_limit);
        set_u32(enc, 15, split);
        let half = split / 2;
        let red_half = if half > 1 { (half / 2) * 512 } else { 0 };
        let grid_y = (r as usize).min(64);
        set_u32(enc, 16, r);
        set_u32(enc, 17, grid_y as u32);
        set_nax_tg_mem(enc, 2 * red_half.max(512));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, grid_y, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert down projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped_nax(
            false, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert down projection (ps3).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped_nax_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped_nax(
            true, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_down_grouped_nax(
        &self,
        packed_scales: bool,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if n == 0 || k == 0 || e == 0 || r == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_down_weighted_grouped_nax_ps3
        } else {
            &nax.mxfp4_expert_down_weighted_grouped_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, h_in, 0);
        enc.set_buffer(1, w2, 0);
        enc.set_buffer(2, s2, 0);
        enc.set_buffer(3, grp_expert, 0);
        enc.set_buffer(4, grp_count, 0);
        enc.set_buffer(5, grp_routes, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_u32(enc, 9, e);
        set_u32(enc, 10, r);
        set_u32(enc, 11, split);
        let grid_y = (r as usize).min(64);
        set_u32(enc, 12, grid_y as u32);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, grid_y, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert gate/up + SwiGLU using
    /// stride-32 route groups (`grp_count` in `1..=32`). Returns `false` when
    /// NAX is unavailable or the shape is unsupported; callers must pack
    /// 8-wide groups for the legacy fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped32_nax(
            false, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    /// Lossless 3-bit packed-scale variant of
    /// [`Self::mxfp4_expert_gate_up_swiglu_grouped32`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped32_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped32_nax(
            true, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    /// Explicit NAX dispatch alias for stride-32 grouped MXFP4 gate/up.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped32_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped32_nax(
            false, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    /// Explicit NAX dispatch alias for stride-32 grouped MXFP4 gate/up (ps3).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        self.encode_gate_up_grouped32_nax(
            true, enc, x, w1, s1, w3, s3, grp_expert, grp_count,
            grp_tokens, grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gate_up_grouped32_nax(
        &self,
        packed_scales: bool,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || n == 0 || k == 0 || e == 0 || r == 0
            || n % 32 != 0 || k % 32 != 0
        {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3
        } else {
            &nax.mxfp4_expert_gate_up_swiglu_grouped32_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, grp_expert, 0);
        enc.set_buffer(6, grp_count, 0);
        enc.set_buffer(7, grp_tokens, 0);
        enc.set_buffer(8, grp_routes, 0);
        enc.set_buffer(9, y, 0);
        enc.set_buffer(18, gate_w, 0);
        set_u32(enc, 10, t);
        set_u32(enc, 11, n);
        set_u32(enc, 12, k);
        set_u32(enc, 13, e);
        set_f32(enc, 14, swiglu_limit);
        set_u32(enc, 15, split);
        let half = split / 2;
        let red_half = if half > 1 { (half / 2) * 512 } else { 0 };
        let side = red_half.max(1024);
        let grid_y = (r as usize).min(64);
        set_u32(enc, 16, r);
        set_u32(enc, 17, grid_y as u32);
        set_nax_tg_mem(enc, 2 * side);
        enc.dispatch_threadgroups(
            ((n / 32) as usize, grid_y, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for grouped MXFP4 expert down projection using
    /// stride-32 route groups (`grp_count` in `1..=32`). Returns `false` when
    /// NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped32_nax(
            false, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    /// Lossless 3-bit packed-scale variant of
    /// [`Self::mxfp4_expert_down_weighted_grouped32`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped32_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped32_nax(
            true, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    /// Explicit NAX dispatch alias for stride-32 grouped MXFP4 down projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped32_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped32_nax(
            false, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    /// Explicit NAX dispatch alias for stride-32 grouped MXFP4 down projection
    /// (ps3).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped32_nax_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        self.encode_down_grouped32_nax(
            true, enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
            n, k, e, r,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_down_grouped32_nax(
        &self,
        packed_scales: bool,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if n == 0 || k == 0 || e == 0 || r == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_down_weighted_grouped32_nax_ps3
        } else {
            &nax.mxfp4_expert_down_weighted_grouped32_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, h_in, 0);
        enc.set_buffer(1, w2, 0);
        enc.set_buffer(2, s2, 0);
        enc.set_buffer(3, grp_expert, 0);
        enc.set_buffer(4, grp_count, 0);
        enc.set_buffer(5, grp_routes, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_u32(enc, 9, e);
        set_u32(enc, 10, r);
        set_u32(enc, 11, split);
        let grid_y = (r as usize).min(64);
        set_u32(enc, 12, grid_y as u32);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, grid_y, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for the BF16 vocabulary head (FP32 output).
    pub fn head_bf16_fp32_nax(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let split = nax_split(n, k);
        enc.set_pipeline(&nax.head_bf16_fp32_nax);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, n);
        set_u32(enc, 5, k);
        set_u32(enc, 6, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }


    /// Explicit NAX dispatch for grouped BF16 `wo_a` (`T >= 1`, including the
    /// prefill kernel for `T > 16`). Returns `false` when NAX is unavailable
    /// or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let gr = g.saturating_mul(r);
        if t > 16 {
            return self.wo_a_grouped_nax_prefill(enc, x, w, y, t, g, r, k);
        }
        let split = nax_split(gr, k);
        enc.set_pipeline(&nax.wo_a_grouped_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((gr / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for grouped BF16 `wo_a` prefill (`T > 16`).
    /// Dispatches the 64-token tiled kernel for `T >= 64`.
    /// Returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_nax_prefill(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        if t >= 64
            && self.wo_a_grouped_nax_prefill_64(enc, x, w, y, t, g, r, k)
        {
            return true;
        }
        enc.set_pipeline(&nax.wo_a_grouped_nax_prefill);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((r / 32) as usize, g as usize, (t as usize).div_ceil(16)),
            (32, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for the 64-token tiled grouped BF16 `wo_a`
    /// prefill kernel (`R % 32 == 0`, `K % 32 == 0`). Returns `false` when NAX
    /// is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_nax_prefill_64(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.wo_a_grouped_nax_prefill_64);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((r / 32) as usize, g as usize, (t as usize).div_ceil(64)),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused grouped BF16 `wo_a` + BF16 round +
    /// `act_quant_fp8_gs32` (`T >= 1`, including the prefill kernel for
    /// `T > 16`). Writes both plain BF16 `y` and quantized BF16 `yq`.
    /// Returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_act_quant_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        let gr = g.saturating_mul(r);
        if t > 16 {
            return self.wo_a_grouped_act_quant_nax_prefill(
                enc, x, w, y, yq, t, g, r, k,
            );
        }
        let split = nax_split(gr, k);
        enc.set_pipeline(&nax.wo_a_grouped_act_quant_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, yq, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, g);
        set_u32(enc, 6, r);
        set_u32(enc, 7, k);
        set_u32(enc, 8, split);
        set_nax_tg_mem(enc, nax_red_floats(split).max(512));
        enc.dispatch_threadgroups(
            ((gr / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused grouped BF16 `wo_a` + BF16 round +
    /// `act_quant_fp8_gs32` (`1 <= T <= 16`) skipping the redundant plain BF16
    /// `y` write. Only writes `yq` (used during decode/verify where `wo_b`
    /// reads `wo_a_out_q` exclusively).
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_act_quant_only_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        yq: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0
            || t > 16
            || g == 0
            || r == 0
            || k == 0
            || r % 32 != 0
            || k % 32 != 0
        {
            return false;
        }
        let gr = g.saturating_mul(r);
        let split = nax_split(gr, k);
        enc.set_pipeline(&nax.wo_a_grouped_act_quant_only_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, yq, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split);
        set_nax_tg_mem(enc, nax_red_floats(split).max(512));
        enc.dispatch_threadgroups(
            ((gr / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused grouped BF16 `wo_a` + BF16 round +
    /// `act_quant_fp8_gs32` prefill (`T > 16`). Returns `false` when NAX is
    /// unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_act_quant_nax_prefill(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        if t >= 64
            && self.wo_a_grouped_act_quant_nax_prefill_64(
                enc, x, w, y, yq, t, g, r, k,
            )
        {
            return true;
        }
        enc.set_pipeline(&nax.wo_a_grouped_act_quant_nax_prefill);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, yq, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, g);
        set_u32(enc, 6, r);
        set_u32(enc, 7, k);
        enc.dispatch_threadgroups(
            ((r / 32) as usize, g as usize, (t as usize).div_ceil(16)),
            (32, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused grouped BF16 `wo_a` + BF16 round +
    /// `act_quant_fp8_gs32` 64-token prefill (`R % 32 == 0`, `K % 32 == 0`).
    /// Returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_act_quant_nax_prefill_64(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || g == 0 || r == 0 || k == 0 || r % 32 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.wo_a_grouped_act_quant_nax_prefill_64);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, yq, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, g);
        set_u32(enc, 6, r);
        set_u32(enc, 7, k);
        enc.dispatch_threadgroups(
            ((r / 32) as usize, g as usize, (t as usize).div_ceil(64)),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused `wq_a + wkv` sharing `x`
    /// (`T = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_dual_linear_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        wa: &Buffer,
        sa: &Buffer,
        ya: &Buffer,
        wb: &Buffer,
        sb: &Buffer,
        yb: &Buffer,
        t: u32,
        na: u32,
        nb: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || na == 0 || nb == 0 || k == 0
            || na % 32 != 0 || nb % 32 != 0 || k % 32 != 0
        {
            return false;
        }
        let total = na.saturating_add(nb);
        let split = nax_split(total, k);
        enc.set_pipeline(&nax.mxfp8_dual_linear_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, wa, 0);
        enc.set_buffer(2, sa, 0);
        enc.set_buffer(3, ya, 0);
        enc.set_buffer(4, wb, 0);
        enc.set_buffer(5, sb, 0);
        enc.set_buffer(6, yb, 0);
        set_u32(enc, 7, t);
        set_u32(enc, 8, na);
        set_u32(enc, 9, nb);
        set_u32(enc, 10, k);
        set_u32(enc, 11, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((total / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for fused `wq_b` + BF16 round + FP32 RoPE on the
    /// tail `[HD-RD..HD]` (`T = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_wqb_rope_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        hd: u32,
        rd: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || n % 32 != 0 || k % 32 != 0
            || hd == 0 || hd % 4 != 0 || rd == 0 || rd > hd
            || (hd - rd) % 4 != 0 || rd % 2 != 0
        {
            return false;
        }
        let split = nax_split(n, k);
        enc.set_pipeline(&nax.mxfp8_wqb_rope_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, cos, 0);
        enc.set_buffer(4, sin, 0);
        enc.set_buffer(5, y, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_u32(enc, 9, hd);
        set_u32(enc, 10, rd);
        set_u32(enc, 11, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }


    /// Explicit NAX dispatch for fused `wo_b` + `hc_post` (`T = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_wob_hc_post_nax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        attn_sub: &Buffer,
        h_in: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        h_out: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        d: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 16 || n == 0 || k == 0 || d == 0 || n != d
            || n % 32 != 0 || k % 32 != 0
        {
            return false;
        }
        let split = nax_split(n, k);
        enc.set_pipeline(&nax.mxfp8_wob_hc_post_nax_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, attn_sub, 0);
        enc.set_buffer(4, h_in, 0);
        enc.set_buffer(5, post, 0);
        enc.set_buffer(6, comb, 0);
        enc.set_buffer(7, h_out, 0);
        set_u32(enc, 8, t);
        set_u32(enc, 9, n);
        set_u32(enc, 10, k);
        set_u32(enc, 11, d);
        set_u32(enc, 12, split);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups(
            ((n / 32) as usize, 1, 1),
            ((split * 32) as usize, 1, 1),
        );
        true
    }


    /// Explicit NAX dispatch for BF16 linear prefill (`T > 16`,
    /// `N % 32 == 0`, `K % 16 == 0`). Automatically selects the 64x64 kernel
    /// when `T >= 32 && N % 64 == 0 && K % 32 == 0`, otherwise uses the
    /// 32-column kernel. Returns `false` when NAX is unavailable or the shape
    /// is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_linear_nax_prefill(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 32 != 0 || k % 16 != 0 {
            return false;
        }
        if t >= 32
            && n % 64 == 0
            && k % 32 == 0
            && self.bf16_linear_nax_prefill_64x64(
                enc, x, w, y, t, n, k,
            )
        {
            return true;
        }
        enc.set_pipeline(&nax.bf16_linear_nax_prefill);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, n);
        set_u32(enc, 5, k);
        enc.dispatch_threadgroups(
            ((n / 32) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX dispatch for the 64x64 cooperative-tiled BF16 linear
    /// prefill kernel (`T > 16`, `N % 64 == 0`, `K % 32 == 0`). Returns `false`
    /// when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_linear_nax_prefill_64x64(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t <= 16 || n == 0 || k == 0 || n % 64 != 0 || k % 32 != 0 {
            return false;
        }
        enc.set_pipeline(&nax.bf16_linear_nax_prefill_64x64);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, n);
        set_u32(enc, 5, k);
        enc.dispatch_threadgroups(
            ((n / 64) as usize, (t as usize).div_ceil(64), 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX 16-head dispatch for sparse MLA attention with packed FP4
    /// compressed KV (`D == 512`, `H % 16 == 0`). Returns `false` when NAX is
    /// unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4_nax_h16(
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
    ) -> bool {
        self.sparse_mla_attn_sink_packed_fp4_nax_h16_at(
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
        )
    }

    /// Byte-offset variant of
    /// [`Self::sparse_mla_attn_sink_packed_fp4_nax_h16`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4_nax_h16_at(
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
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || h == 0 || h % 16 != 0 || d != 512 {
            return false;
        }
        if nax_mla_disabled() {
            return false;
        }
        enc.set_pipeline(&nax.sparse_mla_attn_sink_packed_fp4_nax_h16);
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
        enc.dispatch_threadgroups(
            ((h / 16) as usize, t as usize, 1),
            (128, 1, 1),
        );
        true
    }

    /// Required byte capacity of the FP32 `o_partials` scratch buffer for
    /// Split-K FlashDecoding MLA (`[FLASH_MLA_MAX_ST, H, HD]`).
    pub fn sparse_mla_flash_o_partial_bytes(h: u32, hd: u32) -> usize {
        if hd != 512 || h == 0 || h % 16 != 0 {
            return 1;
        }
        FLASH_MLA_MAX_ST
            .saturating_mul(h as usize)
            .saturating_mul(hd as usize)
            .saturating_mul(4)
            .max(1)
    }

    /// Required byte capacity of the `float2` `lse_partials` scratch buffer for
    /// Split-K FlashDecoding MLA (`[FLASH_MLA_MAX_ST, H]`).
    pub fn sparse_mla_flash_lse_partial_bytes(h: u32) -> usize {
        if h == 0 || h % 16 != 0 {
            return 1;
        }
        FLASH_MLA_MAX_ST
            .saturating_mul(h as usize)
            .saturating_mul(8)
            .max(1)
    }

    /// Recommended Split-K factor for Split-K FlashDecoding MLA on 80-core
    /// Apple Silicon GPUs. Returns `> 1` for `T in 1..=16`, `H % 16 == 0`,
    /// `comp_len > 0`, `topk >= 128`, when `(H/16) * T < 80`.
    pub fn sparse_mla_flash_splitk_recommended(
        t: u32,
        h: u32,
        comp_len: u32,
        topk: u32,
        local_blocks: u32,
    ) -> u32 {
        if t == 0
            || t > FLASH_MLA_MAX_T
            || h == 0
            || h % 16 != 0
            || comp_len == 0
            || topk < 128
        {
            return 1;
        }
        let sparse_blocks = topk.div_ceil(32);
        let total_blocks = local_blocks.saturating_add(sparse_blocks);
        if total_blocks < 4 {
            return 1;
        }
        let tgs_base = (h / 16).saturating_mul(t);
        if tgs_base >= 80 {
            return 1;
        }
        let max_k = if t <= 2 { 8 } else { 4 };
        let needed = 80u32.div_ceil(tgs_base);
        let k = needed.max(if tgs_base < 40 { 4 } else { 2 });
        k.min(max_k)
            .min(total_blocks / 2)
            .min((FLASH_MLA_MAX_ST as u32) / t)
            .max(1)
    }

    /// Pass 1 of Split-K FlashDecoding MLA: writes unnormalized FP32
    /// `o_partials[split_k, T, H, 512]` and `(max, denom)` in
    /// `lse_partials[split_k, T, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv_local: &Buffer,
        kv_local_offset_bytes: usize,
        kv_comp: &Buffer,
        ci: &Buffer,
        ci_offset_bytes: usize,
        o_partials: &Buffer,
        lse_partials: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
        split_k: u32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0
            || t > FLASH_MLA_MAX_T
            || h == 0
            || h % 16 != 0
            || d != 512
            || split_k == 0
            || (split_k as usize).saturating_mul(t as usize) > FLASH_MLA_MAX_ST
            || nax_mla_disabled()
        {
            return false;
        }
        enc.set_pipeline(
            &nax.sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16,
        );
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv_local, kv_local_offset_bytes);
        enc.set_buffer(2, kv_comp, 0);
        enc.set_buffer(3, ci, ci_offset_bytes);
        enc.set_buffer(4, o_partials, 0);
        enc.set_buffer(5, lse_partials, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, h);
        set_u32(enc, 8, d);
        set_u32(enc, 9, local_len);
        set_u32(enc, 10, window_size);
        set_u32(enc, 11, comp_len);
        set_u32(enc, 12, topk);
        set_i32(enc, 13, q_start_pos);
        set_f32(enc, 14, scale);
        set_u32(enc, 15, split_k);
        enc.dispatch_threadgroups(
            ((h / 16) as usize, t as usize, split_k as usize),
            (128, 1, 1),
        );
        true
    }

    /// Pass 2 of Split-K FlashDecoding MLA: merges `split_k` FP32 partials
    /// with `attn_sink` and fuses inverse RoPE + FP8 gs32 `act_quant`.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_flash_reduce_rope_aq_bf16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        o_partials: &Buffer,
        lse_partials: &Buffer,
        sink: &Buffer,
        cos_t: &Buffer,
        cos_offset_bytes: usize,
        sin_t: &Buffer,
        sin_offset_bytes: usize,
        out: &Buffer,
        out_offset_bytes: usize,
        out_q: &Buffer,
        out_q_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        rd: u32,
        split_k: u32,
        write_plain_out: bool,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0
            || h == 0
            || d != 512
            || rd > d
            || rd % 2 != 0
            || split_k == 0
        {
            return false;
        }
        let h_groups = (h as usize) * ((d / 32) as usize);
        enc.set_pipeline(&nax.sparse_mla_flash_reduce_rope_aq_bf16);
        enc.set_buffer(0, o_partials, 0);
        enc.set_buffer(1, lse_partials, 0);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, cos_t, cos_offset_bytes);
        enc.set_buffer(4, sin_t, sin_offset_bytes);
        enc.set_buffer(5, out, out_offset_bytes);
        enc.set_buffer(6, out_q, out_q_offset_bytes);
        set_u32(enc, 7, t);
        set_u32(enc, 8, h);
        set_u32(enc, 9, d);
        set_u32(enc, 10, rd);
        set_u32(enc, 11, split_k);
        set_u32(enc, 12, u32::from(write_plain_out));
        enc.dispatch_threadgroups(
            (h_groups.div_ceil(4), t as usize, 1),
            (128, 1, 1),
        );
        true
    }

    /// Combined 2-pass Split-K FlashDecoding MLA + fused inverse RoPE +
    /// FP8 gs32 `act_quant` (`BF_FLASH_DECODE_MLA != "0"`). Returns `false`
    /// when disabled, NAX is unavailable, or single-pass is preferred.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_sink_packed_fp4_flash_rope_aq_nax_h16_at(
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
        cos_t: &Buffer,
        cos_offset_bytes: usize,
        sin_t: &Buffer,
        sin_offset_bytes: usize,
        o_partials: &Buffer,
        lse_partials: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        out_q: &Buffer,
        out_q_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        rd: u32,
        local_len: u32,
        window_size: u32,
        comp_len: u32,
        topk: u32,
        q_start_pos: i32,
        scale: f32,
    ) -> bool {
        if self.nax.is_none()
            || nax_mla_disabled()
            || flash_decode_mla_disabled()
            || d != 512
            || rd > d
            || rd % 2 != 0
        {
            return false;
        }
        let local_blocks = local_len.min(window_size).div_ceil(32);
        let split_k = Self::sparse_mla_flash_splitk_recommended(
            t,
            h,
            comp_len,
            topk,
            local_blocks,
        );
        if split_k <= 1 {
            return false;
        }
        if !self.sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16_at(
            enc,
            q,
            q_offset_bytes,
            kv_local,
            kv_local_offset_bytes,
            kv_comp,
            ci,
            ci_offset_bytes,
            o_partials,
            lse_partials,
            t,
            h,
            d,
            local_len,
            window_size,
            comp_len,
            topk,
            q_start_pos,
            scale,
            split_k,
        ) {
            return false;
        }
        enc.memory_barrier_buffers();
        self.sparse_mla_flash_reduce_rope_aq_bf16_at(
            enc,
            o_partials,
            lse_partials,
            sink,
            cos_t,
            cos_offset_bytes,
            sin_t,
            sin_offset_bytes,
            out,
            out_offset_bytes,
            out_q,
            out_q_offset_bytes,
            t,
            h,
            d,
            rd,
            split_k,
            false,
        )
    }

    /// Explicit NAX 16-head dispatch for local sliding-window MQA attention
    /// with `attn_sink` (`D == 512`, `H % 16 == 0`). Returns `false` when NAX
    /// is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_bf16_nax_h16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
    ) -> bool {
        self.local_attn_sink_bf16_nax_h16_at(
            enc,
            q,
            0,
            kv,
            0,
            sink,
            out,
            0,
            t,
            h,
            d,
            kv_len,
            window_size,
            q_start_pos,
            scale,
        )
    }

    /// Byte-offset variant of [`Self::local_attn_sink_bf16_nax_h16`].
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_bf16_nax_h16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv: &Buffer,
        kv_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || h == 0 || h % 16 != 0 || d != 512 {
            return false;
        }
        if nax_mla_disabled() {
            return false;
        }
        enc.set_pipeline(&nax.local_attn_sink_bf16_nax_h16);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv, kv_offset_bytes);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, out, out_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, kv_len);
        set_u32(enc, 8, window_size);
        set_i32(enc, 9, q_start_pos);
        set_f32(enc, 10, scale);
        enc.dispatch_threadgroups(
            ((h / 16) as usize, t as usize, 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX 16-head dispatch for sparse MLA attention with packed FP4
    /// compressed KV on a speculative tree (`D == 512`, `H % 16 == 0`,
    /// `t <= 32`). Mirrors `MlaDsaKernels::sparse_mla_attn_tree_fp4`'s
    /// argument order and returns `false` when NAX is unavailable or the shape
    /// is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_fp4_nax_h16(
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
    ) -> bool {
        self.sparse_mla_attn_tree_fp4_nax_h16_at(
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
        )
    }

    /// Byte-offset variant of
    /// [`Self::sparse_mla_attn_tree_fp4_nax_h16`].
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_attn_tree_fp4_nax_h16_at(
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
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 32 || h == 0 || h % 16 != 0 || d != 512 {
            return false;
        }
        if nax_mla_disabled() {
            return false;
        }
        enc.set_pipeline(&nax.sparse_mla_attn_tree_fp4_nax_h16);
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
        enc.dispatch_threadgroups(
            ((h / 16) as usize, t as usize, 1),
            (128, 1, 1),
        );
        true
    }

    /// Explicit NAX 16-head dispatch for local sliding-window MQA attention
    /// with `attn_sink` on a speculative tree (`D == 512`, `H % 16 == 0`,
    /// `t <= 32`). Mirrors [`Self::local_attn_sink_tree_bf16`]'s argument order
    /// and returns `false` when NAX is unavailable or the shape is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_tree_bf16_nax_h16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
        kv_prefix_len: u32,
        kv_prefix_start_pos: i32,
    ) -> bool {
        self.local_attn_sink_tree_bf16_nax_h16_at(
            enc,
            q,
            0,
            kv,
            0,
            sink,
            out,
            0,
            tree_mask,
            tree_pos,
            t,
            h,
            d,
            kv_len,
            window_size,
            q_start_pos,
            scale,
            kv_prefix_len,
            kv_prefix_start_pos,
        )
    }

    /// Byte-offset variant of
    /// [`Self::local_attn_sink_tree_bf16_nax_h16`].
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_tree_bf16_nax_h16_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        q_offset_bytes: usize,
        kv: &Buffer,
        kv_offset_bytes: usize,
        sink: &Buffer,
        out: &Buffer,
        out_offset_bytes: usize,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
        kv_prefix_len: u32,
        kv_prefix_start_pos: i32,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0 || t > 32 || h == 0 || h % 16 != 0 || d != 512 {
            return false;
        }
        if nax_mla_disabled() {
            return false;
        }
        enc.set_pipeline(&nax.local_attn_sink_tree_bf16_nax_h16);
        enc.set_buffer(0, q, q_offset_bytes);
        enc.set_buffer(1, kv, kv_offset_bytes);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, out, out_offset_bytes);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, kv_len);
        set_u32(enc, 8, window_size);
        set_i32(enc, 9, q_start_pos);
        set_f32(enc, 10, scale);
        enc.set_buffer(11, tree_mask, 0);
        enc.set_buffer(12, tree_pos, 0);
        set_u32(enc, 13, kv_prefix_len);
        set_i32(enc, 14, kv_prefix_start_pos);
        enc.dispatch_threadgroups(
            ((h / 16) as usize, t as usize, 1),
            (128, 1, 1),
        );
        true
    }

    // -----------------------------------------------------------------------
    // quant_linear.metal dispatch
    // -----------------------------------------------------------------------

    /// In-place or out-of-place `act_quant_fp8_gs32`: rounds BF16 `[rows, K]` to
    /// the FP8 E4M3FN grid (group size 32). `K % 32 == 0`.
    pub fn act_quant_fp8_gs32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        rows: u32,
        k: u32,
    ) {
        let groups = rows.saturating_mul(k / 32);
        if groups == 0 {
            return;
        }
        enc.set_pipeline(&self.act_quant_fp8_gs32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, rows);
        set_u32(enc, 3, k);
        enc.dispatch_threadgroups((groups as usize, 1, 1), (32, 1, 1));
    }

    /// Two-stage fused Markov head + base logits + greedy argmax.
    ///
    /// Stage 1 computes `dot(markov_embed[K], markov_head[v, K]) +
    /// base_logits[base_offset_bytes/4 + v]` for every vocabulary row and
    /// writes one `(val, idx)` pair per threadgroup into `partial_vals` /
    /// `partial_idx` (requires `ceil(vocab_size / 128)` entries each). Stage 2
    /// reduces those partials into `out_tokens[out_slot]`. NaNs map to
    /// `-INFINITY`; ties resolve to the lowest token index.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_head_add_argmax_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        markov_embed: &Buffer,
        markov_head: &Buffer,
        base_logits: &Buffer,
        base_offset_bytes: usize,
        partial_vals: &Buffer,
        partial_idx: &Buffer,
        out_tokens: &Buffer,
        out_slot: u32,
        vocab_size: u32,
        k: u32,
    ) {
        if vocab_size == 0 {
            return;
        }
        let n_partials = vocab_size.div_ceil(128);
        enc.set_pipeline(&self.markov_head_add_argmax_stage1);
        enc.set_buffer(0, markov_embed, 0);
        enc.set_buffer(1, markov_head, 0);
        enc.set_buffer(2, base_logits, base_offset_bytes);
        enc.set_buffer(3, partial_vals, 0);
        enc.set_buffer(4, partial_idx, 0);
        set_u32(enc, 5, vocab_size);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            (n_partials as usize, 1, 1),
            (1024, 1, 1),
        );
        enc.memory_barrier_buffers();
        enc.set_pipeline(&self.markov_head_add_argmax_stage2);
        enc.set_buffer(0, partial_vals, 0);
        enc.set_buffer(1, partial_idx, 0);
        enc.set_buffer(2, out_tokens, 0);
        set_u32(enc, 3, n_partials);
        set_u32(enc, 4, out_slot);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// GPU greedy argmax over `[T, vocab]` FP32 logits, writing `[T]` U32
    /// token IDs. NaNs map to `-INFINITY`; ties resolve to the lowest token
    /// index.
    pub fn argmax_rows_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        out_tokens: &Buffer,
        t: u32,
        vocab_size: u32,
    ) {
        self.argmax_rows_f32_at(enc, logits, 0, out_tokens, 0, t, vocab_size);
    }

    /// Byte-offset variant of [`Self::argmax_rows_f32`].
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_f32_at(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        logits_offset_bytes: usize,
        out_tokens: &Buffer,
        out_offset_bytes: usize,
        t: u32,
        vocab_size: u32,
    ) {
        if t == 0 || vocab_size == 0 {
            return;
        }
        enc.set_pipeline(&self.argmax_rows_f32);
        enc.set_buffer(0, logits, logits_offset_bytes);
        enc.set_buffer(1, out_tokens, out_offset_bytes);
        set_u32(enc, 2, t);
        set_u32(enc, 3, vocab_size);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Fused Markov head + base logits:
    /// `out_logits[v] = base_logits[v] + dot(markov_embed, markov_head[v])`.
    ///
    /// `base_logits_offset_bytes` allows selecting a row of a larger logits
    /// buffer. NaNs map to `-INFINITY`.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_head_add_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        markov_embed: &Buffer,
        markov_head: &Buffer,
        base_logits: &Buffer,
        base_logits_offset: usize,
        out_logits: &Buffer,
        vocab_size: u32,
        rank: u32,
    ) {
        if vocab_size == 0 {
            return;
        }
        enc.set_pipeline(&self.markov_head_add_f32);
        enc.set_buffer(0, markov_embed, 0);
        enc.set_buffer(1, markov_head, 0);
        enc.set_buffer(2, base_logits, base_logits_offset);
        enc.set_buffer(3, out_logits, 0);
        set_u32(enc, 4, vocab_size);
        set_u32(enc, 5, rank);
        let n_threadgroups = (vocab_size as usize).div_ceil(128);
        enc.dispatch_threadgroups((n_threadgroups, 1, 1), (1024, 1, 1));
    }

    /// Fused Markov head + base logits + top-512 nucleus sampling.
    ///
    /// Fuses `markov_head_add_f32` with sampling stage 1 (scaled max, +INF
    /// overflow flag, and scratch clear), then runs the multi-TG sampling
    /// pipeline and finalize kernel. `temperature <= 0` falls back to the
    /// separate `markov_head_add_f32` + `sample_topk_nucleus_f32` path.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_head_add_and_sample_topk_nucleus_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        markov_embed: &Buffer,
        markov_head: &Buffer,
        base_logits: &Buffer,
        base_logits_offset: usize,
        out_logits: &Buffer,
        vocab_size: u32,
        rank: u32,
        out_tokens: &Buffer,
        out_q_ids: &Buffer,
        out_q_probs: &Buffer,
        out_q_len: &Buffer,
        out_token_slot: u32,
        out_q_row: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        uniforms: &Buffer,
        uniform_idx: u32,
    ) {
        if vocab_size == 0 {
            return;
        }
        if !(temperature > 0.0) {
            self.markov_head_add_f32(
                enc,
                markov_embed,
                markov_head,
                base_logits,
                base_logits_offset,
                out_logits,
                vocab_size,
                rank,
            );
            enc.memory_barrier_buffers();
            self.sample_topk_nucleus_f32(
                enc,
                out_logits,
                out_tokens,
                out_q_ids,
                out_q_probs,
                out_q_len,
                vocab_size,
                out_token_slot,
                out_q_row,
                temperature,
                top_k,
                top_p,
                min_p,
                uniforms,
                uniform_idx,
            );
            return;
        }
        let inv_temp = 1.0 / temperature;
        let scratch = &self.sampling_scratch;
        let num_tgs = (vocab_size as usize)
            .div_ceil(128)
            .clamp(1, SAMPLING_STAGE1_STRIDE) as u32;
        enc.set_pipeline(&self.markov_head_add_stage1_max_f32);
        enc.set_buffer(0, markov_embed, 0);
        enc.set_buffer(1, markov_head, 0);
        enc.set_buffer(2, base_logits, base_logits_offset);
        enc.set_buffer(3, out_logits, 0);
        set_u32(enc, 4, vocab_size);
        set_u32(enc, 5, rank);
        set_f32(enc, 6, inv_temp);
        enc.set_buffer(7, &scratch.tg_max, 0);
        enc.set_buffer(8, &scratch.tg_pos_inf, 0);
        enc.set_buffer(9, &scratch.row_hist, 0);
        enc.set_buffer(10, &scratch.row_counters, 0);
        enc.set_buffer(11, &scratch.row_fast_count, 0);
        set_u32(enc, 12, num_tgs);
        enc.dispatch_threadgroups((num_tgs as usize, 1, 1), (1024, 1, 1));
        enc.memory_barrier_buffers();
        self.encode_sampling_pipeline_from_stage2(
            enc,
            out_logits,
            1,
            vocab_size,
            inv_temp,
            top_k,
            top_p,
            min_p,
            DSPARK_SPARSE_Q_K as u32,
            num_tgs,
        );
        enc.set_pipeline(&self.sample_topk_nucleus_finalize_f32);
        enc.set_buffer(0, &scratch.row_cand_val, 0);
        enc.set_buffer(1, &scratch.row_cand_id, 0);
        enc.set_buffer(2, &scratch.row_meta, 0);
        enc.set_buffer(3, &scratch.tg_sum_exp, 0);
        enc.set_buffer(4, out_tokens, 0);
        enc.set_buffer(5, out_q_ids, 0);
        enc.set_buffer(6, out_q_probs, 0);
        enc.set_buffer(7, out_q_len, 0);
        set_u32(enc, 8, vocab_size);
        set_u32(enc, 9, out_token_slot);
        set_u32(enc, 10, out_q_row);
        set_u32(enc, 11, top_k);
        set_f32(enc, 12, top_p);
        set_f32(enc, 13, min_p);
        enc.set_buffer(14, uniforms, 0);
        set_u32(enc, 15, uniform_idx);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// Encode the multi-TG sampling pipeline (max, exp-sum + histogram,
    /// fast-path resolution, and fused slow-path fallback) into `enc`,
    /// bracketing each stage with a buffer memory barrier.
    /// `target_count` is `DSPARK_SPARSE_Q_K` for draft sampling and
    /// `TARGET_SPARSE_P_N` for target extraction.
    ///
    /// Stage 2 directly collects all tokens with delta < 10.0 (bin < 160)
    /// into `row_cand_val` / `row_cand_id`, while still accumulating the full
    /// 511-bin histogram for the rare slow path. Resolve marks a row fast when
    /// those candidates already cover every possibly surviving entry (all
    /// top-`min(target_count, vocab_size)` entries, or top_k <= staged count,
    /// or the bin < 160 mass alone exceeds top_p, or min_p >= 5e-5 excludes
    /// every token with delta >= 10.0). A single indirect dispatch of
    /// `v41_sampling_slow_fallback_f32` (1024 threads per row) handles every
    /// slow row (radix select + deterministic staging in threadgroup memory);
    /// fully-fast batches dispatch zero threadgroups.
    #[allow(clippy::too_many_arguments)]
    fn encode_sampling_pipeline(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        t: u32,
        vocab_size: u32,
        inv_temp: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        target_count: u32,
    ) {
        let scratch = &self.sampling_scratch;
        debug_assert!(t <= MAX_EXTRACT_ROWS);
        let grid = (NUM_REDUCE_TGS as usize, t as usize, 1);

        enc.set_pipeline(&self.sampling_stage1_max_f32);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, &scratch.tg_max, 0);
        enc.set_buffer(2, &scratch.tg_pos_inf, 0);
        enc.set_buffer(3, &scratch.row_hist, 0);
        enc.set_buffer(4, &scratch.row_counters, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, vocab_size);
        set_f32(enc, 7, inv_temp);
        enc.set_buffer(8, &scratch.row_fast_count, 0);
        enc.dispatch_threadgroups(grid, (256, 1, 1));
        enc.memory_barrier_buffers();
        self.encode_sampling_pipeline_from_stage2(
            enc,
            logits,
            t,
            vocab_size,
            inv_temp,
            top_k,
            top_p,
            min_p,
            target_count,
            NUM_REDUCE_TGS,
        );
    }

    /// Stage 2 + resolve + fused slow-path fallback of the multi-TG sampling
    /// pipeline. Assumes stage 1 already wrote `tg_max` / `tg_pos_inf` and
    /// cleared `row_hist` / `row_counters` / `row_fast_count`.
    #[allow(clippy::too_many_arguments)]
    fn encode_sampling_pipeline_from_stage2(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        t: u32,
        vocab_size: u32,
        inv_temp: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        target_count: u32,
        num_stage1_tgs: u32,
    ) {
        let scratch = &self.sampling_scratch;
        debug_assert!(t <= MAX_EXTRACT_ROWS);
        let grid = (NUM_REDUCE_TGS as usize, t as usize, 1);

        enc.set_pipeline(&self.sampling_stage2_sum_hist_f32);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, &scratch.tg_max, 0);
        enc.set_buffer(2, &scratch.tg_pos_inf, 0);
        enc.set_buffer(3, &scratch.tg_sum_exp, 0);
        enc.set_buffer(4, &scratch.row_hist, 0);
        enc.set_buffer(5, &scratch.row_meta, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, vocab_size);
        set_f32(enc, 8, inv_temp);
        set_u32(enc, 9, top_k);
        set_u32(enc, 10, target_count);
        enc.set_buffer(11, &scratch.tg_sum_exp_lt511, 0);
        enc.set_buffer(12, &scratch.row_fast_count, 0);
        enc.set_buffer(13, &scratch.row_cand_val, 0);
        enc.set_buffer(14, &scratch.row_cand_id, 0);
        set_u32(enc, 15, num_stage1_tgs);
        enc.dispatch_threadgroups(grid, (256, 1, 1));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&self.sampling_resolve_f32);
        enc.set_buffer(0, &scratch.row_meta, 0);
        enc.set_buffer(1, &scratch.row_hist, 0);
        enc.set_buffer(2, &scratch.row_fast_count, 0);
        enc.set_buffer(3, &scratch.tg_sum_exp, 0);
        enc.set_buffer(4, &scratch.tg_sum_exp_lt511, 0);
        enc.set_buffer(5, &scratch.indirect_args, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, vocab_size);
        set_u32(enc, 8, target_count);
        set_u32(enc, 9, top_k);
        set_f32(enc, 10, top_p);
        set_f32(enc, 11, min_p);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        enc.memory_barrier_buffers();

        enc.set_pipeline(&self.sampling_slow_fallback_f32);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, &scratch.row_meta, 0);
        enc.set_buffer(2, &scratch.row_cand_val, 0);
        enc.set_buffer(3, &scratch.row_cand_id, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, vocab_size);
        set_f32(enc, 6, inv_temp);
        enc.dispatch_threadgroups_indirect(
            &scratch.indirect_args,
            0,
            (1024, 1, 1),
        );
        enc.memory_barrier_buffers();
    }

    /// Exact single-row GPU top-512 nucleus draft sampling.
    ///
    /// Writes the sampled token into `out_tokens[out_token_slot]`, the sparse
    /// support length into `out_q_len[out_q_row]`, and the sorted `(id, prob)`
    /// support into row `out_q_row` of `out_q_ids` / `out_q_probs`
    /// (`DSPARK_SPARSE_Q_K = 512` entries per row).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_topk_nucleus_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        out_tokens: &Buffer,
        out_q_ids: &Buffer,
        out_q_probs: &Buffer,
        out_q_len: &Buffer,
        vocab_size: u32,
        out_token_slot: u32,
        out_q_row: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        uniforms: &Buffer,
        uniform_idx: u32,
    ) {
        if vocab_size == 0 {
            return;
        }
        let inv_temp = 1.0 / temperature;
        let scratch = &self.sampling_scratch;
        self.encode_sampling_pipeline(
            enc,
            logits,
            1,
            vocab_size,
            inv_temp,
            top_k,
            top_p,
            min_p,
            DSPARK_SPARSE_Q_K as u32,
        );
        enc.set_pipeline(&self.sample_topk_nucleus_finalize_f32);
        enc.set_buffer(0, &scratch.row_cand_val, 0);
        enc.set_buffer(1, &scratch.row_cand_id, 0);
        enc.set_buffer(2, &scratch.row_meta, 0);
        enc.set_buffer(3, &scratch.tg_sum_exp, 0);
        enc.set_buffer(4, out_tokens, 0);
        enc.set_buffer(5, out_q_ids, 0);
        enc.set_buffer(6, out_q_probs, 0);
        enc.set_buffer(7, out_q_len, 0);
        set_u32(enc, 8, vocab_size);
        set_u32(enc, 9, out_token_slot);
        set_u32(enc, 10, out_q_row);
        set_u32(enc, 11, top_k);
        set_f32(enc, 12, top_p);
        set_f32(enc, 13, min_p);
        enc.set_buffer(14, uniforms, 0);
        set_u32(enc, 15, uniform_idx);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// Exact per-row GPU top-1024 nucleus distribution extraction.
    ///
    /// Writes sorted `(id, prob)` support for each row into `out_ids` /
    /// `out_probs` (`TARGET_SPARSE_P_N = 1024` entries), the surviving count
    /// into `out_len[row]`, and an exactness flag into `out_exact[row]`
    /// (`1` = exact inside top-1024, `0` = CPU full-vocab fallback required).
    #[allow(clippy::too_many_arguments)]
    pub fn extract_target_topk_nucleus_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        out_ids: &Buffer,
        out_probs: &Buffer,
        out_len: &Buffer,
        out_exact: &Buffer,
        t: u32,
        vocab_size: u32,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
    ) {
        if t == 0 || vocab_size == 0 {
            return;
        }
        let inv_temp = 1.0 / temperature;
        if t <= MAX_EXTRACT_ROWS {
            let scratch = &self.sampling_scratch;
            self.encode_sampling_pipeline(
                enc,
                logits,
                t,
                vocab_size,
                inv_temp,
                top_k,
                top_p,
                min_p,
                TARGET_SPARSE_P_N as u32,
            );
            enc.set_pipeline(&self.extract_target_topk_nucleus_finalize_f32);
            enc.set_buffer(0, &scratch.row_cand_val, 0);
            enc.set_buffer(1, &scratch.row_cand_id, 0);
            enc.set_buffer(2, &scratch.row_meta, 0);
            enc.set_buffer(3, &scratch.tg_sum_exp, 0);
            enc.set_buffer(4, out_ids, 0);
            enc.set_buffer(5, out_probs, 0);
            enc.set_buffer(6, out_len, 0);
            enc.set_buffer(7, out_exact, 0);
            set_u32(enc, 8, t);
            set_u32(enc, 9, vocab_size);
            set_u32(enc, 10, top_k);
            set_f32(enc, 11, top_p);
            set_f32(enc, 12, min_p);
            enc.dispatch_threadgroups((1, t as usize, 1), (1024, 1, 1));
            return;
        }
        enc.set_pipeline(&self.extract_target_topk_nucleus_f32);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, out_ids, 0);
        enc.set_buffer(2, out_probs, 0);
        enc.set_buffer(3, out_len, 0);
        enc.set_buffer(4, out_exact, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, vocab_size);
        set_f32(enc, 7, inv_temp);
        set_u32(enc, 8, top_k);
        set_f32(enc, 9, top_p);
        set_f32(enc, 10, min_p);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Exact per-row softmax normalization statistics for `[rows, vocab]`.
    ///
    /// `inv_temps` holds one `1.0 / temperature` per row. Writes the raw row
    /// max into `out_max[row]` and the compensated sum
    /// `sum_v exp((logit - max) * inv_temp)` into `out_sum_exp[row]`.
    /// Non-finite inputs write `NAN` to `out_sum_exp[row]` so the caller can
    /// fall back losslessly to CPU FP64 softmax.
    pub fn v41_softmax_row_norm_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        inv_temps: &Buffer,
        out_max: &Buffer,
        out_sum_exp: &Buffer,
        rows: u32,
        vocab: u32,
    ) {
        if rows == 0 || vocab == 0 {
            return;
        }
        enc.set_pipeline(&self.v41_softmax_row_norm_f32);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, inv_temps, 0);
        enc.set_buffer(2, out_max, 0);
        enc.set_buffer(3, out_sum_exp, 0);
        set_u32(enc, 4, rows);
        set_u32(enc, 5, vocab);
        enc.dispatch_threadgroups((1, rows as usize, 1), (1024, 1, 1));
    }

    /// Sample one token from a single logits row on the GPU.
    ///
    /// `q_len == 0` draws a bonus token from
    /// `p(v) = exp((logit[v] - max_val) * inv_temp) * inv_sum_exp`.
    /// `q_len > 0` draws a replacement residual token from
    /// `w(v) = max(0, eta * p(v) - q(v))` where `q_ids` / `q_probs` hold up to
    /// [`RESIDUAL_SAMPLE_Q_MAX`] sparse entries (unique ids, unsorted allowed).
    ///
    /// Writes the sampled token id into `out_token[0]` and the unnormalized
    /// residual total mass into `out_total_mass[0]`. Invalid inputs or zero /
    /// non-finite total mass write `0xFFFFFFFF` into `out_token[0]` to request
    /// the CPU FP64 fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn v41_softmax_sample_residual_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        logits_offset_bytes: usize,
        q_ids: &Buffer,
        q_probs: &Buffer,
        out_token: &Buffer,
        out_total_mass: &Buffer,
        vocab: u32,
        q_len: u32,
        max_val: f32,
        inv_temp: f32,
        inv_sum_exp: f32,
        eta: f32,
        u_draw: f32,
    ) {
        enc.set_pipeline(&self.v41_softmax_sample_residual_f32);
        enc.set_buffer(0, logits, logits_offset_bytes);
        enc.set_buffer(1, q_ids, 0);
        enc.set_buffer(2, q_probs, 0);
        enc.set_buffer(3, out_token, 0);
        enc.set_buffer(4, out_total_mass, 0);
        set_u32(enc, 5, vocab);
        set_u32(enc, 6, q_len);
        set_f32(enc, 7, max_val);
        set_f32(enc, 8, inv_temp);
        set_f32(enc, 9, inv_sum_exp);
        set_f32(enc, 10, eta);
        set_f32(enc, 11, u_draw);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// `Y[T, N] = X[T, K] @ dequant(W_mxfp8[N, K/4], S[N, K/32])^T`.
    ///
    /// `X` BF16 `[T, K]`, `W` uint32 `[N, K/4]`, `S` uchar `[N, K/32]`,
    /// `Y` BF16 `[T, N]`. `K % 32 == 0`.
    ///
    /// Wide batches (`T >= 16`, `K % 32 == 0`) automatically dispatch the tiled
    /// `simdgroup_matrix` MMA kernel; smaller batches use the decode-optimized
    /// vectorized scalar kernel.
    pub fn mxfp8_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if (2..=16).contains(&t)
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_linear_nax_bf16(enc, x, w, s, y, t, n, k)
        {
            return;
        }
        if t > 16
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_linear_nax_prefill_bf16(enc, x, w, s, y, t, n, k)
        {
            return;
        }
        if t >= 16 && k >= 32 && k % 32 == 0 {
            self.mxfp8_linear_bf16_mma(enc, x, w, s, y, t, n, k);
            return;
        }
        enc.set_pipeline(&self.mxfp8_linear_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        if t == 1 && n % 4 == 0 && k % 32 == 0 {
            // 4 simdgroups x 4 output rows = 16 rows/threadgroup, 8 K
            // elements per lane per step with 4x x-reuse.
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(16), 1, 1),
                (128, 1, 1),
            );
            return;
        }
        // 8 simdgroups per threadgroup: each simdgroup still owns one output
        // row, but threadgroup count drops 8x for much higher occupancy.
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(8), (t as usize).div_ceil(8), 1),
            (256, 1, 1),
        );
    }

    /// FP32-output MXFP8 linear (`Y[T, N]` in FP32) for lossless distributed
    /// `TP=2` `wo_b` FP32 AllReduce (avoids BF16 cancellation across ranks).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if (2..=16).contains(&t)
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_linear_nax_f32(enc, x, w, s, y, t, n, k)
        {
            return;
        }
        if t > 16
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_linear_nax_prefill_f32(enc, x, w, s, y, t, n, k)
        {
            return;
        }
        enc.set_pipeline(&self.mxfp8_linear_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        if t == 1 && n % 4 == 0 && k % 32 == 0 {
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(16), 1, 1),
                (128, 1, 1),
            );
            return;
        }
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(8), (t as usize).div_ceil(8), 1),
            (256, 1, 1),
        );
    }

    /// Tiled `simdgroup_matrix` MXFP8 MMA GEMM for prefill / wide batches.
    ///
    /// Same operands as [`Self::mxfp8_linear_bf16`]; requires `K % 32 == 0`
    /// (and is typically used with `T >= 16`). Tile geometry is 32x32x32 with
    /// a 128-thread (4 simdgroup) threadgroup.
    pub fn mxfp8_linear_bf16_mma(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        enc.set_pipeline(&self.mxfp8_linear_bf16_mma);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(32), (t as usize).div_ceil(32), 1),
            (128, 1, 1),
        );
    }

    /// Recommended Split-K factor for small-batch (`T = 2..=8`) verify GEMMs
    /// on 80-core Apple Silicon GPUs. Returns `4` only when `N` is small enough
    /// to under-saturate the GPU (`n <= 1536`, i.e., `N / 32 <= 48` TGs),
    /// `T in 2..=8`, `K >= 2048`, and `K % 32 == 0`; otherwise `1`.
    pub fn mxfp8_linear_splitk_recommended(t: u32, n: u32, k: u32) -> u32 {
        if (2..=8).contains(&t)
            && n > 0
            && n <= 1536
            && k >= 2048
            && k % 32 == 0
        {
            4
        } else {
            1
        }
    }

    /// Required byte capacity of the FP32 `partials` scratch buffer for
    /// [`Self::mxfp8_linear_splitk_verify`] / [`Self::mxfp8_linear_splitk_verify_f32`].
    pub fn mxfp8_linear_splitk_partial_bytes(
        t: u32,
        n: u32,
        split_k: u32,
    ) -> usize {
        (split_k as usize)
            .saturating_mul(t as usize)
            .saturating_mul(n as usize)
            .saturating_mul(4)
    }

    /// Non-NAX Split-K MXFP8 linear partial pass (`K % 32 == 0`, `split_k >= 1`),
    /// writing deterministic FP32 partials `[split_k, T, N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_splitk_partial_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        partials: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        split_k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 || split_k == 0 || k % 32 != 0 {
            return;
        }
        let g_per_split = (k / 32).div_ceil(split_k);
        let nsg = if g_per_split >= 4 {
            4usize
        } else if g_per_split >= 2 {
            2usize
        } else {
            1usize
        };
        enc.set_pipeline(&self.mxfp8_linear_splitk_partial_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, partials, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        set_u32(enc, 7, split_k);
        enc.dispatch_threadgroups(
            (
                (n as usize).div_ceil(8),
                (t as usize).div_ceil(8),
                split_k as usize,
            ),
            (nsg * 32, 1, 1),
        );
    }

    /// Deterministic Split-K reduction epilogue: sums FP32 `partials[split_k, total_elems]`
    /// into BF16 `y[total_elems]`.
    pub fn splitk_reduce_f32_to_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        partials: &Buffer,
        y: &Buffer,
        total_elems: u32,
        split_k: u32,
    ) {
        if total_elems == 0 || split_k == 0 {
            return;
        }
        enc.set_pipeline(&self.splitk_reduce_f32_to_bf16);
        enc.set_buffer(0, partials, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, total_elems);
        set_u32(enc, 3, split_k);
        let work_items = if total_elems % 4 == 0 {
            (total_elems / 4) as usize
        } else {
            total_elems as usize
        };
        enc.dispatch_threadgroups((work_items.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Deterministic Split-K reduction epilogue: sums FP32 `partials[split_k, total_elems]`
    /// into coherent FP32 `y[total_elems]` (lossless distributed TP=2 AllReduce).
    pub fn splitk_reduce_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        partials: &Buffer,
        y: &Buffer,
        total_elems: u32,
        split_k: u32,
    ) {
        if total_elems == 0 || split_k == 0 {
            return;
        }
        enc.set_pipeline(&self.splitk_reduce_f32);
        enc.set_buffer(0, partials, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, total_elems);
        set_u32(enc, 3, split_k);
        let work_items = if total_elems % 4 == 0 {
            (total_elems / 4) as usize
        } else {
            total_elems as usize
        };
        enc.dispatch_threadgroups((work_items.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Lossless Split-K MXFP8 linear verify GEMM (`Y[T, N]` in BF16).
    ///
    /// Uses Metal 4 NAX Split-K when available (`T <= 16`, `N % 32 == 0`,
    /// `K % 32 == 0`) and falls back to `mxfp8_linear_splitk_partial_f32`
    /// otherwise, followed by a deterministic `splitk_reduce_f32_to_bf16` pass.
    /// `partials` must hold at least `split_k * T * N * 4` bytes. Falls back to
    /// [`Self::mxfp8_linear_bf16`] when `split_k <= 1` or `K % 32 != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_splitk_verify(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        partials: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        split_k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if split_k <= 1 || k % 32 != 0 {
            self.mxfp8_linear_bf16(enc, x, w, s, y, t, n, k);
            return;
        }
        if !self.mxfp8_linear_nax_splitk_partial_f32(
            enc, x, w, s, partials, t, n, k, split_k,
        ) {
            self.mxfp8_linear_splitk_partial_f32(
                enc, x, w, s, partials, t, n, k, split_k,
            );
        }
        enc.memory_barrier_buffers();
        self.splitk_reduce_f32_to_bf16(
            enc,
            partials,
            y,
            t.saturating_mul(n),
            split_k,
        );
    }

    /// Lossless Split-K MXFP8 linear verify GEMM (`Y[T, N]` in coherent FP32)
    /// for distributed `TP=2` FP32 AllReduce.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_linear_splitk_verify_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        partials: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        split_k: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if split_k <= 1 || k % 32 != 0 {
            self.mxfp8_linear_f32(enc, x, w, s, y, t, n, k);
            return;
        }
        if !self.mxfp8_linear_nax_splitk_partial_f32(
            enc, x, w, s, partials, t, n, k, split_k,
        ) {
            self.mxfp8_linear_splitk_partial_f32(
                enc, x, w, s, partials, t, n, k, split_k,
            );
        }
        enc.memory_barrier_buffers();
        self.splitk_reduce_f32(
            enc,
            partials,
            y,
            t.saturating_mul(n),
            split_k,
        );
    }

    /// Fused `T == 1` dual MXFP8 linear: `ya = wa @ x`, `yb = wb @ x`.
    ///
    /// Falls back to two [`Self::mxfp8_linear_bf16`] dispatches when the
    /// rows4 geometry requirements (`na % 4 == 0`, `nb % 4 == 0`,
    /// `k % 32 == 0`) are not met.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_dual_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        wa: &Buffer,
        sa: &Buffer,
        ya: &Buffer,
        wb: &Buffer,
        sb: &Buffer,
        yb: &Buffer,
        na: u32,
        nb: u32,
        k: u32,
    ) {
        if k == 0 || na == 0 || nb == 0 {
            return;
        }
        if na % 4 != 0 || nb % 4 != 0 || k % 32 != 0 {
            self.mxfp8_linear_bf16(enc, x, wa, sa, ya, 1, na, k);
            self.mxfp8_linear_bf16(enc, x, wb, sb, yb, 1, nb, k);
            return;
        }
        let total = (na as usize) + (nb as usize);
        enc.set_pipeline(&self.mxfp8_dual_linear_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, wa, 0);
        enc.set_buffer(2, sa, 0);
        enc.set_buffer(3, ya, 0);
        enc.set_buffer(4, wb, 0);
        enc.set_buffer(5, sb, 0);
        enc.set_buffer(6, yb, 0);
        set_u32(enc, 7, na);
        set_u32(enc, 8, nb);
        set_u32(enc, 9, k);
        enc.dispatch_threadgroups(
            (total.div_ceil(16), 1, 1),
            (128, 1, 1),
        );
    }

    /// Fused `T == 1` `wq_b` MXFP8 projection + RoPE. Writes the BF16 RoPE
    /// output directly to `q_rope`; `q_proj` is only used by the fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_wqb_rope_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        q_proj: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        q_rope: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        hd: u32,
        rd: u32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        let fused = t == 1
            && n % 4 == 0
            && k % 32 == 0
            && hd >= rd
            && hd % 4 == 0
            && (hd - rd) % 4 == 0
            && rd % 2 == 0
            && rd > 0;
        if !fused {
            if (2..=16).contains(&t)
                && n % 32 == 0
                && k % 32 == 0
                && hd >= rd
                && hd % 4 == 0
                && (hd - rd) % 4 == 0
                && rd % 2 == 0
                && rd > 0
                && self.mxfp8_wqb_rope_nax_bf16(
                    enc, x, w, s, cos, sin, q_rope, t, n, k, hd, rd,
                )
            {
                return;
            }
            self.mxfp8_linear_bf16(enc, x, w, s, q_proj, t, n, k);
            enc.memory_barrier_buffers();
            self.rope_bf16(enc, q_proj, cos, sin, q_rope, t, 1, hd, rd, false);
            return;
        }
        enc.set_pipeline(&self.mxfp8_wqb_rope_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, cos, 0);
        enc.set_buffer(4, sin, 0);
        enc.set_buffer(5, q_rope, 0);
        set_u32(enc, 6, n);
        set_u32(enc, 7, k);
        set_u32(enc, 8, hd);
        set_u32(enc, 9, rd);
        enc.set_buffer(10, x, 0);
        enc.set_buffer(11, x, 0);
        enc.set_buffer(12, x, 0);
        set_u32(enc, 13, 0);
        set_u32(enc, 14, 0);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(16), 1, 1),
            (128, 1, 1),
        );
    }

    /// Fused `T == 1` `wq_b` MXFP8 projection + RoPE + local-KV assembly.
    ///
    /// Same as [`Self::mxfp8_wqb_rope_bf16`] with the sliding-window copy
    /// (`old_rows` old KV rows followed by `new_rows` new rows) folded into
    /// extra threadgroups of the same dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_wqb_rope_assemble_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        q_rope: &Buffer,
        old_kv: &Buffer,
        new_kv: &Buffer,
        dst: &Buffer,
        old_rows: u32,
        new_rows: u32,
        n: u32,
        k: u32,
        hd: u32,
        rd: u32,
    ) {
        if n == 0 || k == 0 || hd == 0 {
            return;
        }
        let old_elems = old_rows.saturating_mul(hd);
        let new_elems = new_rows.saturating_mul(hd);
        let total = (old_elems as usize) + (new_elems as usize);
        let rows_tgs = (n as usize).div_ceil(16);
        let copy_tgs = total.div_ceil(128);
        enc.set_pipeline(&self.mxfp8_wqb_rope_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, cos, 0);
        enc.set_buffer(4, sin, 0);
        enc.set_buffer(5, q_rope, 0);
        set_u32(enc, 6, n);
        set_u32(enc, 7, k);
        set_u32(enc, 8, hd);
        set_u32(enc, 9, rd);
        enc.set_buffer(10, old_kv, 0);
        enc.set_buffer(11, new_kv, 0);
        enc.set_buffer(12, dst, 0);
        set_u32(enc, 13, old_elems);
        set_u32(enc, 14, new_elems);
        enc.dispatch_threadgroups(
            (rows_tgs + copy_tgs, 1, 1),
            (128, 1, 1),
        );
    }

    /// Fused `T == 1` grouped `wo_a` (BF16) + `act_quant_fp8_gs32`.
    ///
    /// Writes the plain BF16 result to `y` and the quantized result to `yq`.
    /// Fused `T == 1` `wo_b` MXFP8 projection + `hc_post_bf16`.
    ///
    /// Writes the BF16 attention sub-output to `attn_sub` and the
    /// hyper-connection post update to `h_out` (may alias `h_in`). Falls back
    /// to separate `mxfp8_linear_bf16` + barrier + `hc_post_bf16` when the
    /// rows4 geometry (`n == d`, `n % 4 == 0`, `k % 32 == 0`) does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_wob_hc_post_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        attn_sub: &Buffer,
        h_in: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        h_out: &Buffer,
        n: u32,
        k: u32,
        d: u32,
    ) {
        if n == 0 || k == 0 || d == 0 {
            return;
        }
        if n != d || n % 4 != 0 || k % 32 != 0 {
            self.mxfp8_linear_bf16(enc, x, w, s, attn_sub, 1, n, k);
            enc.memory_barrier_buffers();
            self.hc_post_bf16(enc, attn_sub, h_in, post, comb, h_out, 1, d);
            return;
        }
        enc.set_pipeline(&self.mxfp8_wob_hc_post_t1);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, attn_sub, 0);
        enc.set_buffer(4, h_in, 0);
        enc.set_buffer(5, post, 0);
        enc.set_buffer(6, comb, 0);
        enc.set_buffer(7, h_out, 0);
        set_u32(enc, 8, n);
        set_u32(enc, 9, k);
        set_u32(enc, 10, d);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(16), 1, 1),
            (128, 1, 1),
        );
    }

    ///
    /// Writes the plain BF16 result to `y` and the quantized result to `yq`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_woa_act_quant_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        g: u32,
        r: u32,
        k: u32,
    ) {
        if g == 0 || r == 0 || k == 0 {
            return;
        }
        let gr = (g as usize) * (r as usize);
        if gr % 32 != 0 || r % 32 != 0 || k % 8 != 0 {
            self.wo_a_grouped_bf16(enc, x, w, y, 1, g, r, k);
            enc.memory_barrier_buffers();
            self.act_quant_fp8_gs32(enc, y, yq, 1, g * r);
            return;
        }
        enc.set_pipeline(&self.mxfp8_woa_act_quant_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, yq, 0);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups((gr.div_ceil(32), 1, 1), (256, 1, 1));
    }

    /// Fused `T == 1` `q_norm` + `act_quant` + `kv_norm` + `kv` RoPE +
    /// `act_quant` in one 1024-thread threadgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_mid_norm_rope_aq_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_in: &Buffer,
        q_norm_w: &Buffer,
        qr: &Buffer,
        qr_q: &Buffer,
        kv_in: &Buffer,
        kv_norm_w: &Buffer,
        kv_norm: &Buffer,
        kv_rope: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        qd: u32,
        hd: u32,
        rd: u32,
        eps: f32,
    ) {
        if qd == 0 || hd == 0 || qd % 32 != 0 || hd % 32 != 0 || rd > hd {
            return;
        }
        enc.set_pipeline(&self.attn_mid_norm_rope_aq_bf16);
        enc.set_buffer(0, q_in, 0);
        enc.set_buffer(1, q_norm_w, 0);
        enc.set_buffer(2, qr, 0);
        enc.set_buffer(3, qr_q, 0);
        enc.set_buffer(4, kv_in, 0);
        enc.set_buffer(5, kv_norm_w, 0);
        enc.set_buffer(6, kv_norm, 0);
        enc.set_buffer(7, kv_rope, 0);
        enc.set_buffer(8, cos, 0);
        enc.set_buffer(9, sin, 0);
        set_u32(enc, 10, qd);
        set_u32(enc, 11, hd);
        set_u32(enc, 12, rd);
        set_f32(enc, 13, eps);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));
    }

    /// Fused multi-row (`2 <= T <= 16`) `q_norm` + `act_quant` + `kv_norm` +
    /// `kv` RoPE + `act_quant` per row, one 1024-thread threadgroup per token.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_mid_norm_rope_aq_batch_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q_in: &Buffer,
        q_norm_w: &Buffer,
        qr: &Buffer,
        qr_q: &Buffer,
        kv_in: &Buffer,
        kv_norm_w: &Buffer,
        kv_norm: &Buffer,
        kv_rope: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        qd: u32,
        hd: u32,
        rd: u32,
        eps: f32,
        t: u32,
    ) {
        if t == 0
            || qd == 0
            || hd == 0
            || qd > 8192
            || hd > 8192
            || qd % 32 != 0
            || hd % 32 != 0
            || rd > hd
            || rd % 2 != 0
        {
            return;
        }
        enc.set_pipeline(&self.attn_mid_norm_rope_aq_batch_bf16);
        enc.set_buffer(0, q_in, 0);
        enc.set_buffer(1, q_norm_w, 0);
        enc.set_buffer(2, qr, 0);
        enc.set_buffer(3, qr_q, 0);
        enc.set_buffer(4, kv_in, 0);
        enc.set_buffer(5, kv_norm_w, 0);
        enc.set_buffer(6, kv_norm, 0);
        enc.set_buffer(7, kv_rope, 0);
        enc.set_buffer(8, cos, 0);
        enc.set_buffer(9, sin, 0);
        set_u32(enc, 10, qd);
        set_u32(enc, 11, hd);
        set_u32(enc, 12, rd);
        set_f32(enc, 13, eps);
        set_u32(enc, 14, t);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Routed MXFP4 `w1`/`w3` projections + SwiGLU (limit 10) + act_quant_fp8_gs32
    /// for `r` `(token_idx, expert_idx)` pairs. Writes BF16 `[r, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        token_idx: &Buffer,
        expert_idx: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) {
        encode_gate_up(
            &self.mxfp4_expert_gate_up_swiglu,
            enc,
            x,
            w1,
            s1,
            w3,
            s3,
            token_idx,
            expert_idx,
            gate_w,
            y,
            t,
            n,
            k,
            e,
            r,
            swiglu_limit,
        );
    }

    /// Lossless 3-bit packed-scale variant of [`Self::mxfp4_expert_gate_up_swiglu`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        token_idx: &Buffer,
        expert_idx: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) {
        encode_gate_up(
            &self.mxfp4_expert_gate_up_swiglu_ps3,
            enc,
            x,
            w1,
            s1,
            w3,
            s3,
            token_idx,
            expert_idx,
            gate_w,
            y,
            t,
            n,
            k,
            e,
            r,
            swiglu_limit,
        );
    }

    /// Routed MXFP4 `w2` projection for `r` routes, writing FP32 `[r, n]`.
    ///
    /// The routing weight is already folded into the pre-FP8 `h_in`
    /// (`mxfp4_expert_gate_up_swiglu*` multiplies by `gate_w[r]` before
    /// `act_quant_fp8_gs32`), so no post-`w2` scaling is applied here.
    ///
    /// `h_in` is BF16 `[r, k]` (the gate/up SwiGLU intermediate), `w2` uint32
    /// `[e, n, k/8]`, `s2` uchar `[e, n, k/32]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        expert_idx: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) {
        encode_down(
            &self.mxfp4_expert_down_weighted,
            &self.mxfp4_expert_down_weighted_rows4,
            enc,
            h_in,
            w2,
            s2,
            expert_idx,
            y,
            n,
            k,
            e,
            r,
        );
    }

    /// Lossless 3-bit packed-scale variant of [`Self::mxfp4_expert_down_weighted`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        expert_idx: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) {
        encode_down(
            &self.mxfp4_expert_down_weighted_ps3,
            &self.mxfp4_expert_down_weighted_rows4_ps3,
            enc,
            h_in,
            w2,
            s2,
            expert_idx,
            y,
            n,
            k,
            e,
            r,
        );
    }

    /// Expert-grouped variant of [`Self::mxfp4_expert_gate_up_swiglu`].
    ///
    /// Reads each unique expert's `w1`/`w3` rows once and dots them against
    /// all `m <= 8` tokens in the group. Group metadata comes from
    /// [`Self::group_routes_by_expert`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) {
        if t >= 2
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp4_expert_gate_up_swiglu_grouped_nax(
                enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
                grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
            )
        {
            return;
        }
        encode_gate_up_grouped(
            &self.mxfp4_expert_gate_up_swiglu_grouped,
            enc,
            x,
            w1,
            s1,
            w3,
            s3,
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            gate_w,
            y,
            t,
            n,
            k,
            e,
            r,
            swiglu_limit,
        );
    }

    /// Lossless 3-bit packed-scale variant of
    /// [`Self::mxfp4_expert_gate_up_swiglu_grouped`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        swiglu_limit: f32,
    ) {
        if t >= 2
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
                enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
                grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
            )
        {
            return;
        }
        encode_gate_up_grouped(
            &self.mxfp4_expert_gate_up_swiglu_grouped_ps3,
            enc,
            x,
            w1,
            s1,
            w3,
            s3,
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            gate_w,
            y,
            t,
            n,
            k,
            e,
            r,
            swiglu_limit,
        );
    }

    /// Expert-grouped variant of [`Self::mxfp4_expert_down_weighted`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) {
        if n % 32 == 0
            && k % 32 == 0
            && self.mxfp4_expert_down_weighted_grouped_nax(
                enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
                n, k, e, r,
            )
        {
            return;
        }
        encode_down_grouped(
            &self.mxfp4_expert_down_weighted_grouped,
            &self.mxfp4_expert_down_weighted_grouped_rows4,
            enc,
            h_in,
            w2,
            s2,
            grp_expert,
            grp_count,
            grp_routes,
            y,
            n,
            k,
            e,
            r,
        );
    }

    /// Lossless 3-bit packed-scale variant of
    /// [`Self::mxfp4_expert_down_weighted_grouped`].
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped_ps3(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
    ) {
        if n % 32 == 0
            && k % 32 == 0
            && self.mxfp4_expert_down_weighted_grouped_nax_ps3(
                enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y,
                n, k, e, r,
            )
        {
            return;
        }
        encode_down_grouped(
            &self.mxfp4_expert_down_weighted_grouped_ps3,
            &self.mxfp4_expert_down_weighted_grouped_rows4_ps3,
            enc,
            h_in,
            w2,
            s2,
            grp_expert,
            grp_count,
            grp_routes,
            y,
            n,
            k,
            e,
            r,
        );
    }

    /// GPU-side route grouping + indirect dispatch arguments for one expert
    /// bank (resident or staged) during layer-major CED prefill.
    ///
    /// Reads global expert ids `gate_idx[0..r]` and `expert_to_slot[0..e]`
    /// (`0xFFFFFFFF` = absent from this bank), packs active routes into
    /// `<= max_per_group`-route expert groups, and populates the two
    /// 12-byte `MTLDispatchThreadgroupsIndirectArguments` triples
    /// `out_indirect_gate_up` and `out_indirect_down`.
    #[allow(clippy::too_many_arguments)]
    pub fn v41_pack_routes_grouped(
        &self,
        enc: &mut ComputeEncoder<'_>,
        gate_idx: &Buffer,
        expert_to_slot: &Buffer,
        out_grp_expert: &Buffer,
        out_grp_count: &Buffer,
        out_grp_tokens: &Buffer,
        out_grp_routes: &Buffer,
        out_indirect_gate_up: &Buffer,
        out_indirect_down: &Buffer,
        r: u32,
        topk: u32,
        e: u32,
        max_per_group: u32,
        grid_x_gate_up: u32,
        grid_x_down: u32,
        max_groups: u32,
    ) {
        enc.set_pipeline(&self.v41_pack_routes_grouped);
        enc.set_buffer(0, gate_idx, 0);
        enc.set_buffer(1, expert_to_slot, 0);
        enc.set_buffer(2, out_grp_expert, 0);
        enc.set_buffer(3, out_grp_count, 0);
        enc.set_buffer(4, out_grp_tokens, 0);
        enc.set_buffer(5, out_grp_routes, 0);
        enc.set_buffer(6, out_indirect_gate_up, 0);
        enc.set_buffer(7, out_indirect_down, 0);
        set_u32(enc, 8, r);
        set_u32(enc, 9, topk);
        set_u32(enc, 10, e);
        set_u32(enc, 11, max_per_group);
        set_u32(enc, 12, grid_x_gate_up);
        set_u32(enc, 13, grid_x_down);
        set_u32(enc, 14, max_groups);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// EP-sharded MoE combine: sums only locally-owned routed FP32 outputs
    /// (`expert_to_slot[gate_idx[rt]] != 0xFFFFFFFFu`) plus optional BF16
    /// `shared` output (when `include_shared == true`) into BF16 `y[t, d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_local_routes_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        routed: &Buffer,
        shared: &Buffer,
        gate_idx: &Buffer,
        expert_to_slot: &Buffer,
        y: &Buffer,
        t: u32,
        top_k: u32,
        d: u32,
        e: u32,
        include_shared: bool,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.moe_combine_local_routes_bf16);
        enc.set_buffer(0, routed, 0);
        enc.set_buffer(1, shared, 0);
        enc.set_buffer(2, gate_idx, 0);
        enc.set_buffer(3, expert_to_slot, 0);
        enc.set_buffer(4, y, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, top_k);
        set_u32(enc, 7, d);
        set_u32(enc, 8, e);
        set_u32(enc, 9, u32::from(include_shared));
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// FP32 EP-sharded MoE combine into FP32 `y[t, d]` for lossless FP32
    /// Combine locally-owned routed expert FP32 outputs into coherent FP32 `y`
    /// for AllReduce across EP ranks.
    ///
    /// `shared_mode`:
    /// - `0`: omit shared expert output (`!owns_shared_expert`).
    /// - `1`: add BF16 `shared[idx]` (full-width single-rank shared expert).
    /// - `2`: add pre-populated FP32 `y[idx]` (TP width-sliced shared expert partial
    ///   written directly to `y` in FP32 to avoid premature BF16 truncation before AllReduce).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_local_routes_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        routed: &Buffer,
        shared: &Buffer,
        gate_idx: &Buffer,
        expert_to_slot: &Buffer,
        y: &Buffer,
        t: u32,
        top_k: u32,
        d: u32,
        e: u32,
        shared_mode: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.moe_combine_local_routes_f32);
        enc.set_buffer(0, routed, 0);
        enc.set_buffer(1, shared, 0);
        enc.set_buffer(2, gate_idx, 0);
        enc.set_buffer(3, expert_to_slot, 0);
        enc.set_buffer(4, y, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, top_k);
        set_u32(enc, 7, d);
        set_u32(enc, 8, e);
        set_u32(enc, 9, shared_mode);
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// Return `(max_per_group, grid_x_gate_up, grid_x_down)` matching the
    /// exact pipelines selected by the indirect grouped MoE encoders.
    pub fn grouped_indirect_grid_dims(
        &self,
        use_grouped32: bool,
        t: u32,
        inter: u32,
        d: u32,
    ) -> (u32, u32, u32) {
        if use_grouped32 {
            (32, inter / 32, d / 32)
        } else {
            let nax_gate_up =
                self.has_nax() && t >= 2 && inter % 32 == 0 && d % 32 == 0;
            let nax_down = self.has_nax() && d % 32 == 0 && inter % 32 == 0;
            let grid_x_gate_up = if nax_gate_up {
                inter / 32
            } else {
                inter.div_ceil(32)
            };
            let grid_x_down = if nax_down { d / 32 } else { d.div_ceil(8) };
            (8, grid_x_gate_up, grid_x_down)
        }
    }

    /// Indirect-dispatch NAX stride-32 grouped MXFP4 gate/up + SwiGLU.
    ///
    /// `indirect_args` must contain `{ n / 32, num_groups, 1 }` (or `{0, 0, 0}`
    /// when `num_groups == 0`) with `num_groups <= max_groups`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped32_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        max_groups: u32,
        swiglu_limit: f32,
        packed_scales: bool,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if t == 0
            || n == 0
            || k == 0
            || e == 0
            || max_groups == 0
            || n % 32 != 0
            || k % 32 != 0
        {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3
        } else {
            &nax.mxfp4_expert_gate_up_swiglu_grouped32_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, grp_expert, 0);
        enc.set_buffer(6, grp_count, 0);
        enc.set_buffer(7, grp_tokens, 0);
        enc.set_buffer(8, grp_routes, 0);
        enc.set_buffer(9, y, 0);
        enc.set_buffer(18, gate_w, 0);
        set_u32(enc, 10, t);
        set_u32(enc, 11, n);
        set_u32(enc, 12, k);
        set_u32(enc, 13, e);
        set_f32(enc, 14, swiglu_limit);
        set_u32(enc, 15, split);
        // Dispatch launches exact `num_groups` threadgroups in Y (`gid.y < num_groups <= max_groups`),
        // so passing `R = max_groups` and `GY = max_groups` executes `g = gid.y` exactly once.
        set_u32(enc, 16, max_groups);
        set_u32(enc, 17, max_groups);
        let half = split / 2;
        let red_half = if half > 1 { (half / 2) * 512 } else { 0 };
        let side = red_half.max(1024);
        set_nax_tg_mem(enc, 2 * side);
        enc.dispatch_threadgroups_indirect(
            indirect_args,
            indirect_offset,
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Indirect-dispatch NAX stride-32 grouped MXFP4 down projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped32_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        n: u32,
        k: u32,
        e: u32,
        max_groups: u32,
        packed_scales: bool,
    ) -> bool {
        let Some(nax) = self.nax.as_ref() else {
            return false;
        };
        if n == 0
            || k == 0
            || e == 0
            || max_groups == 0
            || n % 32 != 0
            || k % 32 != 0
        {
            return false;
        }
        let split = nax_grouped_split(k).max(2);
        let pipeline = if packed_scales {
            &nax.mxfp4_expert_down_weighted_grouped32_nax_ps3
        } else {
            &nax.mxfp4_expert_down_weighted_grouped32_nax
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, h_in, 0);
        enc.set_buffer(1, w2, 0);
        enc.set_buffer(2, s2, 0);
        enc.set_buffer(3, grp_expert, 0);
        enc.set_buffer(4, grp_count, 0);
        enc.set_buffer(5, grp_routes, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_u32(enc, 9, e);
        set_u32(enc, 10, max_groups);
        set_u32(enc, 11, split);
        set_u32(enc, 12, max_groups);
        set_nax_tg_mem(enc, nax_red_floats(split));
        enc.dispatch_threadgroups_indirect(
            indirect_args,
            indirect_offset,
            ((split * 32) as usize, 1, 1),
        );
        true
    }

    /// Indirect-dispatch stride-8 grouped MXFP4 gate/up + SwiGLU (NAX when
    /// eligible, non-NAX fallback otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        max_groups: u32,
        swiglu_limit: f32,
        packed_scales: bool,
    ) {
        if t == 0 || n == 0 || k == 0 || e == 0 || max_groups == 0 {
            return;
        }
        if t >= 2
            && n % 32 == 0
            && k % 32 == 0
            && let Some(nax) = self.nax.as_ref()
        {
            let split = nax_grouped_split(k).max(2);
            let pipeline = if packed_scales {
                &nax.mxfp4_expert_gate_up_swiglu_grouped_nax_ps3
            } else {
                &nax.mxfp4_expert_gate_up_swiglu_grouped_nax
            };
            enc.set_pipeline(pipeline);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w1, 0);
            enc.set_buffer(2, s1, 0);
            enc.set_buffer(3, w3, 0);
            enc.set_buffer(4, s3, 0);
            enc.set_buffer(5, grp_expert, 0);
            enc.set_buffer(6, grp_count, 0);
            enc.set_buffer(7, grp_tokens, 0);
            enc.set_buffer(8, grp_routes, 0);
            enc.set_buffer(9, y, 0);
            enc.set_buffer(18, gate_w, 0);
            set_u32(enc, 10, t);
            set_u32(enc, 11, n);
            set_u32(enc, 12, k);
            set_u32(enc, 13, e);
            set_f32(enc, 14, swiglu_limit);
            set_u32(enc, 15, split);
            set_u32(enc, 16, max_groups);
            set_u32(enc, 17, max_groups);
            let half = split / 2;
            let red_half = if half > 1 { (half / 2) * 512 } else { 0 };
            set_nax_tg_mem(enc, 2 * red_half.max(512));
            enc.dispatch_threadgroups_indirect(
                indirect_args,
                indirect_offset,
                ((split * 32) as usize, 1, 1),
            );
            return;
        }
        self.mxfp4_expert_gate_up_swiglu_grouped_non_nax_indirect(
            enc,
            x,
            w1,
            s1,
            w3,
            s3,
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            gate_w,
            y,
            indirect_args,
            indirect_offset,
            t,
            n,
            k,
            e,
            swiglu_limit,
            packed_scales,
        );
    }

    /// Explicit non-NAX indirect-dispatch stride-8 grouped MXFP4 gate/up + SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_gate_up_swiglu_grouped_non_nax_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        t: u32,
        n: u32,
        k: u32,
        e: u32,
        swiglu_limit: f32,
        packed_scales: bool,
    ) {
        if t == 0 || n == 0 || k == 0 || e == 0 {
            return;
        }
        let pipeline = if packed_scales {
            &self.mxfp4_expert_gate_up_swiglu_grouped_ps3
        } else {
            &self.mxfp4_expert_gate_up_swiglu_grouped
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, grp_expert, 0);
        enc.set_buffer(6, grp_count, 0);
        enc.set_buffer(7, grp_tokens, 0);
        enc.set_buffer(8, grp_routes, 0);
        enc.set_buffer(9, y, 0);
        enc.set_buffer(15, gate_w, 0);
        set_u32(enc, 10, t);
        set_u32(enc, 11, n);
        set_u32(enc, 12, k);
        set_u32(enc, 13, e);
        set_f32(enc, 14, swiglu_limit);
        enc.dispatch_threadgroups_indirect(
            indirect_args,
            indirect_offset,
            (256, 1, 1),
        );
    }

    /// Indirect-dispatch stride-8 grouped MXFP4 down projection (NAX when
    /// eligible, non-NAX fallback otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        n: u32,
        k: u32,
        e: u32,
        max_groups: u32,
        packed_scales: bool,
    ) {
        if n == 0 || k == 0 || e == 0 || max_groups == 0 {
            return;
        }
        if n % 32 == 0
            && k % 32 == 0
            && let Some(nax) = self.nax.as_ref()
        {
            let split = nax_grouped_split(k).max(2);
            let pipeline = if packed_scales {
                &nax.mxfp4_expert_down_weighted_grouped_nax_ps3
            } else {
                &nax.mxfp4_expert_down_weighted_grouped_nax
            };
            enc.set_pipeline(pipeline);
            enc.set_buffer(0, h_in, 0);
            enc.set_buffer(1, w2, 0);
            enc.set_buffer(2, s2, 0);
            enc.set_buffer(3, grp_expert, 0);
            enc.set_buffer(4, grp_count, 0);
            enc.set_buffer(5, grp_routes, 0);
            enc.set_buffer(6, y, 0);
            set_u32(enc, 7, n);
            set_u32(enc, 8, k);
            set_u32(enc, 9, e);
            set_u32(enc, 10, max_groups);
            set_u32(enc, 11, split);
            set_u32(enc, 12, max_groups);
            set_nax_tg_mem(enc, nax_red_floats(split));
            enc.dispatch_threadgroups_indirect(
                indirect_args,
                indirect_offset,
                ((split * 32) as usize, 1, 1),
            );
            return;
        }
        self.mxfp4_expert_down_weighted_grouped_non_nax_indirect(
            enc,
            h_in,
            w2,
            s2,
            grp_expert,
            grp_count,
            grp_routes,
            y,
            indirect_args,
            indirect_offset,
            n,
            k,
            e,
            max_groups,
            packed_scales,
        );
    }

    /// Explicit non-NAX indirect-dispatch stride-8 grouped MXFP4 down
    /// projection (always uses the general 8-row kernel matching
    /// `grid_x_down = ceil(n / 8)`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_weighted_grouped_non_nax_indirect(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_routes: &Buffer,
        y: &Buffer,
        indirect_args: &Buffer,
        indirect_offset: usize,
        n: u32,
        k: u32,
        e: u32,
        max_groups: u32,
        packed_scales: bool,
    ) {
        if n == 0 || k == 0 || e == 0 || max_groups == 0 {
            return;
        }
        let pipeline = if packed_scales {
            &self.mxfp4_expert_down_weighted_grouped_ps3
        } else {
            &self.mxfp4_expert_down_weighted_grouped
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, h_in, 0);
        enc.set_buffer(1, w2, 0);
        enc.set_buffer(2, s2, 0);
        enc.set_buffer(3, grp_expert, 0);
        enc.set_buffer(4, grp_count, 0);
        enc.set_buffer(5, grp_routes, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_u32(enc, 9, e);
        set_u32(enc, 10, max_groups);
        enc.dispatch_threadgroups_indirect(
            indirect_args,
            indirect_offset,
            (256, 1, 1),
        );
    }

    /// Fused `T == 1` routed MXFP4 down + `moe_combine_hc_post_bf16`.
    ///
    /// Each threadgroup loops over all `r <= 8` routes, writes the weighted
    /// per-route FP32 values to `routed_out`, then applies the exact
    /// combine + HC post update to `h_out` (may alias `h_in_hc`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_expert_down_combine_hc_post_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h_in: &Buffer,
        w2: &Buffer,
        s2: &Buffer,
        expert_idx: &Buffer,
        shared_out: &Buffer,
        h_in_hc: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        h_out: &Buffer,
        routed_out: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        r: u32,
        d: u32,
        packed_scales: bool,
    ) {
        if n == 0 || k == 0 || e == 0 || r == 0 || d == 0 {
            return;
        }
        if n != d || n % 4 != 0 || k % 32 != 0 || r > 8 {
            if packed_scales {
                self.mxfp4_expert_down_weighted_ps3(
                    enc, h_in, w2, s2, expert_idx, routed_out, n, k, e, r,
                );
            } else {
                self.mxfp4_expert_down_weighted(
                    enc, h_in, w2, s2, expert_idx, routed_out, n, k, e, r,
                );
            }
            enc.memory_barrier_buffers();
            self.moe_combine_hc_post_bf16(
                enc, routed_out, shared_out, h_in_hc, post, comb, h_out,
                1, r, d,
            );
            return;
        }
        let pipeline = if packed_scales {
            &self.mxfp4_expert_down_combine_hc_post_t1_ps3
        } else {
            &self.mxfp4_expert_down_combine_hc_post_t1
        };
        enc.set_pipeline(pipeline);
        enc.set_buffer(0, h_in, 0);
        enc.set_buffer(1, w2, 0);
        enc.set_buffer(2, s2, 0);
        enc.set_buffer(3, expert_idx, 0);
        enc.set_buffer(4, shared_out, 0);
        enc.set_buffer(5, h_in_hc, 0);
        enc.set_buffer(6, post, 0);
        enc.set_buffer(7, comb, 0);
        enc.set_buffer(8, h_out, 0);
        enc.set_buffer(9, routed_out, 0);
        set_u32(enc, 10, n);
        set_u32(enc, 11, k);
        set_u32(enc, 12, e);
        set_u32(enc, 13, r);
        set_u32(enc, 14, d);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(32), 1, 1),
            (256, 1, 1),
        );
    }

    /// Fused `shared_experts.w1` + `w3` MXFP8 + SwiGLU (limit 10) + act_quant_fp8_gs32.
    /// Writes BF16 `[t, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_shared_gate_up_swiglu(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        y: &Buffer,
        t: u32,
        n: u32,
        k: u32,
        swiglu_limit: f32,
    ) {
        if t == 0 || n == 0 || k == 0 {
            return;
        }
        if (2..=16).contains(&t)
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_shared_gate_up_swiglu_nax(
                enc, x, w1, s1, w3, s3, y, t, n, k, swiglu_limit,
            )
        {
            return;
        }
        if t > 16
            && n % 32 == 0
            && k % 32 == 0
            && self.mxfp8_shared_gate_up_swiglu_nax_prefill(
                enc, x, w1, s1, w3, s3, y, t, n, k, swiglu_limit,
            )
        {
            return;
        }
        enc.set_pipeline(&self.mxfp8_shared_gate_up_swiglu);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, y, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, n);
        set_u32(enc, 8, k);
        set_f32(enc, 9, swiglu_limit);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(32), (t as usize).div_ceil(8), 1),
            (256, 1, 1),
        );
    }

    /// Fused `T == 1` router scores (with sqrtsoftplus) + shared_experts
    /// w1/w3 SwiGLU + act_quant. Falls back to two dispatches when the rows4
    /// geometry does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_shared_gate_up_swiglu_ssp_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        xq: &Buffer,
        w1: &Buffer,
        s1: &Buffer,
        w3: &Buffer,
        s3: &Buffer,
        x_gate: &Buffer,
        gate_w: &Buffer,
        y: &Buffer,
        gate_scores: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        swiglu_limit: f32,
    ) {
        if n == 0 || k == 0 || e == 0 {
            return;
        }
        if n % 4 != 0 || k % 32 != 0 {
            self.gate_scores_ssp_bf16(enc, x_gate, gate_w, gate_scores, 1, k, e);
            self.mxfp8_shared_gate_up_swiglu(
                enc, xq, w1, s1, w3, s3, y, 1, n, k, swiglu_limit,
            );
            return;
        }
        let shared_tgs = (n as usize).div_ceil(32);
        let gate_tgs = (e as usize).div_ceil(8);
        enc.set_pipeline(&self.mxfp8_shared_gate_up_swiglu_ssp_t1);
        enc.set_buffer(0, xq, 0);
        enc.set_buffer(1, w1, 0);
        enc.set_buffer(2, s1, 0);
        enc.set_buffer(3, w3, 0);
        enc.set_buffer(4, s3, 0);
        enc.set_buffer(5, x_gate, 0);
        enc.set_buffer(6, gate_w, 0);
        enc.set_buffer(7, y, 0);
        enc.set_buffer(8, gate_scores, 0);
        set_u32(enc, 9, n);
        set_u32(enc, 10, k);
        set_u32(enc, 11, e);
        set_f32(enc, 12, swiglu_limit);
        enc.dispatch_threadgroups(
            (shared_tgs + gate_tgs, 1, 1),
            (256, 1, 1),
        );
    }

    /// Fused `T == 1` shared_experts `w2` MXFP8 projection + deterministic
    /// top-K router selection. Falls back to two dispatches when the rows4
    /// geometry does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_shared_w2_gate_topk_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        y: &Buffer,
        scores: &Buffer,
        bias: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        n: u32,
        k: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if n == 0 || k == 0 || e == 0 || topk == 0 {
            return;
        }
        if n % 4 != 0 || k % 32 != 0 || e > 512 || topk > 16 {
            self.gate_topk_from_scores_ssp(
                enc, scores, bias, out_idx, out_w, 1, e, topk, route_scale,
            );
            self.mxfp8_linear_bf16(enc, x, w, s, y, 1, n, k);
            return;
        }
        let shared_tgs = (n as usize).div_ceil(16);
        enc.set_pipeline(&self.mxfp8_shared_w2_gate_topk_t1);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        enc.set_buffer(4, scores, 0);
        enc.set_buffer(5, bias, 0);
        enc.set_buffer(6, out_idx, 0);
        enc.set_buffer(7, out_w, 0);
        set_u32(enc, 8, n);
        set_u32(enc, 9, k);
        set_u32(enc, 10, e);
        set_u32(enc, 11, topk);
        set_f32(enc, 12, route_scale);
        enc.dispatch_threadgroups((shared_tgs + 1, 1, 1), (128, 1, 1));
    }

    /// BF16×BF16 → FP32 vocabulary head `Y[T, N] = X[T, K] @ W[N, K]^T`.
    /// Each weight load is shared across up to 8 query rows; larger `T` tiles in blocks of 8.
    pub fn head_bf16_fp32(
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
        if (2..=16).contains(&t)
            && n % 32 == 0
            && k % 32 == 0
            && self.head_bf16_fp32_nax(enc, x, w, y, t, n, k)
        {
            return;
        }
        enc.set_pipeline(&self.head_bf16_fp32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, n);
        set_u32(enc, 5, k);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(8), (t as usize).div_ceil(8), 1),
            (256, 1, 1),
        );
    }

    // -----------------------------------------------------------------------
    // ops.metal dispatch
    // -----------------------------------------------------------------------

    /// RMSNorm `Y[T, D] = BF16(f32(X) * rsqrt(mean(f32(X)^2) + eps) * f32(W))`.
    pub fn rmsnorm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        rows: u32,
        d: u32,
        eps: f32,
    ) {
        if rows == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.rmsnorm_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, rows);
        set_u32(enc, 4, d);
        set_f32(enc, 5, eps);
        enc.dispatch_threadgroups((rows as usize, 1, 1), (1024, 1, 1));
    }

    /// Fused `rmsnorm_bf16` + `act_quant_fp8_gs32` (`d % 32 == 0`, `d <= 8192`).
    /// `y` receives the BF16 RMSNorm result and `yq` the FP8-grid quantized result.
    pub fn rmsnorm_act_quant_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        rows: u32,
        d: u32,
        eps: f32,
    ) {
        if rows == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.rmsnorm_act_quant_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, yq, 0);
        set_u32(enc, 4, rows);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        enc.dispatch_threadgroups((rows as usize, 1, 1), (1024, 1, 1));
    }

    /// Hyper-connection mix weights + 20-iteration Sinkhorn.
    ///
    /// `h` BF16 `[t, 4, d]`, `hc_fn` F32 `[24, 4*d]`, `hc_scale` F32 `[3]`,
    /// `hc_base` F32 `[24]`; outputs `pre` F32 `[t, 4]`, `post` F32 `[t, 4]`,
    /// `comb` F32 `[t, 16]` (flattened `[t, 4, 4]`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_sinkhorn(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        t: u32,
        d: u32,
        hc_eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_mix_sinkhorn);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_fn, 0);
        enc.set_buffer(2, hc_scale, 0);
        enc.set_buffer(3, hc_base, 0);
        enc.set_buffer(4, pre, 0);
        enc.set_buffer(5, post, 0);
        enc.set_buffer(6, comb, 0);
        set_u32(enc, 7, t);
        set_u32(enc, 8, d);
        set_f32(enc, 9, hc_eps);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Parallel hyper-connection projection dots + sumsq.
    ///
    /// `h` BF16 `[t, 4, d]`, `hc_fn` F32 `[24, 4*d]`; writes `out_partials`
    /// F32 `[t, 25]` (`[0, 24)` dots, `[24]` sumsq).
    pub fn hc_mix_dot_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        out_partials: &Buffer,
        t: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_mix_dot_f32);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_fn, 0);
        enc.set_buffer(2, out_partials, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        let threads = if t == 1 { 1024 } else { 256 };
        enc.dispatch_threadgroups((25, t as usize, 1), (threads, 1, 1));
    }

    /// Finish hyper-connection mix weights + Sinkhorn from `partials`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_sinkhorn_finish(
        &self,
        enc: &mut ComputeEncoder<'_>,
        partials: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        t: u32,
        d: u32,
        hc_eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_mix_sinkhorn_finish);
        enc.set_buffer(0, partials, 0);
        enc.set_buffer(1, hc_scale, 0);
        enc.set_buffer(2, hc_base, 0);
        enc.set_buffer(3, pre, 0);
        enc.set_buffer(4, post, 0);
        enc.set_buffer(5, comb, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, d);
        set_f32(enc, 8, hc_eps);
        set_u32(enc, 9, 1);
        enc.dispatch_threadgroups((t as usize, 1, 1), (32, 1, 1));
    }

    /// Convenience fast path: [`Self::hc_mix_dot_f32`] + barrier +
    /// [`Self::hc_mix_sinkhorn_finish`].
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_sinkhorn_fast(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        partials: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        t: u32,
        d: u32,
        hc_eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        self.hc_mix_dot_f32(enc, h, hc_fn, partials, t, d);
        enc.memory_barrier_buffers();
        self.hc_mix_sinkhorn_finish(
            enc, partials, hc_scale, hc_base, pre, post, comb, t, d, hc_eps,
        );
    }

    /// T == 1 split-K HC mix + cooperative Sinkhorn finish. `partials` must
    /// hold at least `4 * 25` F32 values; the dot stage runs 100 TGs (25 dots
    /// x 4 K splits) to saturate the GPU, then the finish kernel reduces the
    /// 4 partials per dot with `nsplit = 4`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_sinkhorn_fast_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        partials: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        d: u32,
        hc_eps: f32,
    ) {
        if d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_mix_dot_t1_split);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_fn, 0);
        enc.set_buffer(2, partials, 0);
        set_u32(enc, 3, d);
        enc.set_buffer(4, h, 0);
        enc.dispatch_threadgroups((100, 1, 1), (512, 1, 1));
        enc.memory_barrier_buffers();
        enc.set_pipeline(&self.hc_mix_sinkhorn_finish);
        enc.set_buffer(0, partials, 0);
        enc.set_buffer(1, hc_scale, 0);
        enc.set_buffer(2, hc_base, 0);
        enc.set_buffer(3, pre, 0);
        enc.set_buffer(4, post, 0);
        enc.set_buffer(5, comb, 0);
        set_u32(enc, 6, 1);
        set_u32(enc, 7, d);
        set_f32(enc, 8, hc_eps);
        set_u32(enc, 9, 4);
        enc.dispatch_threadgroups((1, 1, 1), (32, 1, 1));
    }

    /// Fused T == 1 HC mix + pre-norm. Computes the 24 HC dots + sumsq with
    /// 4-way K splits, runs the cooperative Sinkhorn finish, and applies the
    /// pre-mix + RMSNorm + act_quant in one extra 80-TG pass. `partials` must
    /// hold at least `105` F32 values.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_pre_norm_t1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        norm_pre: &Buffer,
        norm_w: &Buffer,
        partials: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        d: u32,
        hc_eps: f32,
        quantize: bool,
    ) {
        if d == 0 {
            return;
        }
        if d % 32 != 0 {
            self.hc_mix_sinkhorn_fast_t1(
                enc, h, hc_fn, hc_scale, hc_base, partials, pre, post, comb,
                d, hc_eps,
            );
            enc.memory_barrier_buffers();
            self.hc_pre_norm_bf16(
                enc, h, norm_pre, norm_w, y, Some(yq), 1, d, quantize,
            );
            return;
        }
        enc.set_pipeline(&self.hc_mix_dot_t1_split);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_fn, 0);
        enc.set_buffer(2, partials, 0);
        set_u32(enc, 3, d);
        enc.set_buffer(4, norm_pre, 0);
        enc.dispatch_threadgroups((104, 1, 1), (512, 1, 1));
        enc.memory_barrier_buffers();
        enc.set_pipeline(&self.hc_pre_norm_t1_apply);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, norm_pre, 0);
        enc.set_buffer(2, norm_w, 0);
        enc.set_buffer(3, partials, 0);
        enc.set_buffer(4, y, 0);
        enc.set_buffer(5, yq, 0);
        enc.set_buffer(6, hc_scale, 0);
        enc.set_buffer(7, hc_base, 0);
        enc.set_buffer(8, pre, 0);
        enc.set_buffer(9, post, 0);
        enc.set_buffer(10, comb, 0);
        set_u32(enc, 11, d);
        set_u32(enc, 12, u32::from(quantize));
        set_f32(enc, 13, hc_eps);
        enc.dispatch_threadgroups(((d as usize).div_ceil(32), 1, 1), (32, 1, 1));
    }

    /// Fused multi-token HC mix + pre-norm for `T = 2..=32`.
    ///
    /// Runs the per-row 4-way split-K HC dot kernel (`partials` must hold at
    /// least `t * 100` F32 values) and then a single Sinkhorn finish + HC
    /// pre-mix + RMSNorm + optional act_quant kernel. Falls back to the
    /// unfused path when `D` is not a multiple of 32 or exceeds the 8192-dim
    /// kernel limit.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_pre_norm_batch_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        hc_scale: &Buffer,
        hc_base: &Buffer,
        norm_pre: &Buffer,
        norm_w: &Buffer,
        partials: &Buffer,
        pre: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        y: &Buffer,
        yq: &Buffer,
        t: u32,
        d: u32,
        hc_eps: f32,
        quantize: bool,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        if d % 32 != 0 || d > 8192 {
            self.hc_mix_sinkhorn_fast(
                enc, h, hc_fn, hc_scale, hc_base, partials, pre, post, comb,
                t, d, hc_eps,
            );
            enc.memory_barrier_buffers();
            self.hc_pre_norm_bf16(
                enc, h, norm_pre, norm_w, y, Some(yq), t, d, quantize,
            );
            return;
        }
        self.hc_mix_dot_split(enc, h, hc_fn, partials, norm_pre, t, d);
        enc.memory_barrier_buffers();
        enc.set_pipeline(&self.hc_mix_pre_norm_batch_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, partials, 0);
        enc.set_buffer(2, hc_scale, 0);
        enc.set_buffer(3, hc_base, 0);
        enc.set_buffer(4, norm_pre, 0);
        enc.set_buffer(5, norm_w, 0);
        enc.set_buffer(6, pre, 0);
        enc.set_buffer(7, post, 0);
        enc.set_buffer(8, comb, 0);
        enc.set_buffer(9, y, 0);
        enc.set_buffer(10, yq, 0);
        set_u32(enc, 11, t);
        set_u32(enc, 12, d);
        set_f32(enc, 13, hc_eps);
        set_u32(enc, 14, u32::from(quantize));
        enc.dispatch_threadgroups((1, t as usize, 1), (1024, 1, 1));
    }

    /// Split-K HC mix dot dispatch for multi-token batches. Dispatches the
    /// weight-sharing `hc_mix_dot_batch_split` kernel (reads `hc_fn` once for
    /// all token rows) when `2 <= t <= 16`, and the per-row
    /// `hc_mix_dot_t1_split` kernel otherwise. Partials use the `[t, 4, 25]`
    /// layout (`partials[row * 100 + split * 25 + r]`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_dot_split(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_fn: &Buffer,
        partials: &Buffer,
        norm_pre: &Buffer,
        t: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        if (2..=16).contains(&t) {
            enc.set_pipeline(&self.hc_mix_dot_batch_split);
            enc.set_buffer(0, h, 0);
            enc.set_buffer(1, hc_fn, 0);
            enc.set_buffer(2, partials, 0);
            set_u32(enc, 3, d);
            set_u32(enc, 4, t);
            enc.dispatch_threadgroups((100, 1, 1), (512, 1, 1));
            return;
        }
        enc.set_pipeline(&self.hc_mix_dot_t1_split);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_fn, 0);
        enc.set_buffer(2, partials, 0);
        set_u32(enc, 3, d);
        enc.set_buffer(4, norm_pre, 0);
        enc.dispatch_threadgroups((100, t as usize, 1), (512, 1, 1));
    }

    /// Fused pre-mix + RMSNorm: `Y[t,d] = BF16(RMSNorm(sum_i pre[t,i]*f32(h[t,i,d])))`.
    ///
    /// If `quantize` is true, `yq` receives the `act_quant_fp8_gs32` result too. When
    /// `yq` is `None` and `quantize` is true the quantized result is written into `y`;
    /// when `quantize` is false `yq` is not touched.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre_norm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        pre: &Buffer,
        norm_w: &Buffer,
        y: &Buffer,
        yq: Option<&Buffer>,
        t: u32,
        d: u32,
        quantize: bool,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let yq_buf = yq.unwrap_or(y);
        enc.set_pipeline(&self.hc_pre_norm_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, pre, 0);
        enc.set_buffer(2, norm_w, 0);
        enc.set_buffer(3, y, 0);
        enc.set_buffer(4, yq_buf, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, d);
        set_u32(enc, 7, u32::from(quantize));
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Fused HC pre-mix + RMSNorm + `act_quant_fp8_gs32` decode/verify kernel
    /// (`1` threadgroup of `256` threads = `8` simdgroups per token row `t`).
    ///
    /// Reads `h` BF16 `[t, hc_mult, d]`, `hc_pre_w` F32 `[t, hc_mult]`, and
    /// `norm_w` BF16 `[d]`. Writes `out_bf16` BF16 `[t, d]` (plain RMSNorm
    /// output for router/attention) and `out_fp8_bf16` BF16 `[t, d]` (FP8-grid
    /// quantized output matching `act_quant_fp8_gs32(out_bf16)` bit-for-bit).
    /// Universal for both `1x M5U` and `2x M5U` distributed paths.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre_rmsnorm_act_quant_fp8(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        hc_pre_w: &Buffer,
        norm_w: &Buffer,
        out_bf16: &Buffer,
        out_fp8_bf16: &Buffer,
        t: u32,
        hc_mult: u32,
        d: u32,
        eps: f32,
    ) {
        if t == 0 || hc_mult == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_pre_rmsnorm_act_quant_fp8);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, hc_pre_w, 0);
        enc.set_buffer(2, norm_w, 0);
        enc.set_buffer(3, out_bf16, 0);
        enc.set_buffer(4, out_fp8_bf16, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, hc_mult);
        set_u32(enc, 7, d);
        set_f32(enc, 8, eps);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    /// Hyper-connection post mixing:
    /// `out[t,j,d] = BF16(post[t,j]*f32(sub[t,d]) + sum_i comb[t,i,j]*f32(h[t,i,d]))`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_post_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        sub: &Buffer,
        h: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.hc_post_bf16);
        enc.set_buffer(0, sub, 0);
        enc.set_buffer(1, h, 0);
        enc.set_buffer(2, post, 0);
        enc.set_buffer(3, comb, 0);
        enc.set_buffer(4, out, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, d);
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// HC post-update consuming an FP32 AllReduced sub-layer output `sub[t, d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_post_f32_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        sub: &Buffer,
        h: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        out: &Buffer,
        t: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.hc_post_f32_bf16);
        enc.set_buffer(0, sub, 0);
        enc.set_buffer(1, h, 0);
        enc.set_buffer(2, post, 0);
        enc.set_buffer(3, comb, 0);
        enc.set_buffer(4, out, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, d);
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// Single-CB GPU<->CPU fast-sync barrier for distributed FP32 AllReduce.
    ///
    /// Dispatches a `(1, 1, 1)` threadgroup of `(1, 1, 1)` thread that flushes
    /// device memory, publishes `target` in `gpu_seq`, and spins until the host
    /// publishes `cpu_seq >= target` (or sets `timeout_flag`).
    pub fn dist_fast_sync_fence(
        &self,
        enc: &mut ComputeEncoder<'_>,
        gpu_seq: &Buffer,
        cpu_seq: &Buffer,
        timeout_flag: &Buffer,
        target: u32,
        max_iters: u32,
    ) {
        enc.set_pipeline(&self.dist_fast_sync_fence);
        enc.set_buffer(0, gpu_seq, 0);
        enc.set_buffer(1, cpu_seq, 0);
        enc.set_buffer(2, timeout_flag, 0);
        set_u32(enc, 3, target);
        set_u32(enc, 4, max_iters);
        enc.dispatch_threadgroups((1, 1, 1), (1, 1, 1));
    }

    /// Interleaved-pair RoPE on the last `rd` dims of BF16 `[t, h, d]`, using F32
    /// `cos`/`sin` tables `[t, rd/2]`. `inverse` uses `-sin`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        y: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        rd: u32,
        inverse: bool,
    ) {
        if t == 0 || h == 0 || d == 0 || rd == 0 {
            return;
        }
        let pairs = (t as usize) * (h as usize) * (d as usize / 2);
        enc.set_pipeline(&self.rope_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, cos, 0);
        enc.set_buffer(2, sin, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, rd);
        set_u32(enc, 8, u32::from(inverse));
        enc.dispatch_threadgroups((pairs.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Fused `rope_bf16` + `act_quant_fp8_gs32` (`d % 32 == 0`).
    /// One simdgroup owns one exact 32-element act_quant group per head.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_act_quant_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        y: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        rd: u32,
        inverse: bool,
    ) {
        if t == 0 || h == 0 || d == 0 || rd == 0 || d % 32 != 0 {
            return;
        }
        let groups = (d / 32) as usize;
        enc.set_pipeline(&self.rope_act_quant_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, cos, 0);
        enc.set_buffer(2, sin, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, rd);
        set_u32(enc, 8, u32::from(inverse));
        enc.dispatch_threadgroups(
            ((h as usize) * groups, t as usize, 1),
            (32, 1, 1),
        );
    }

    /// Grouped `wo_a` BF16 matmul: `Y[t, g, r] = sum_d X[t,g,d] * W[g,r,d]`.
    /// `X` `[t, g, k]`, `W` `[g, r, k]`, `Y` BF16 `[t, g*r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn wo_a_grouped_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        t: u32,
        g: u32,
        r: u32,
        k: u32,
    ) {
        if t == 0 || g == 0 || r == 0 || k == 0 {
            return;
        }
        if t >= 2
            && r % 32 == 0
            && k % 32 == 0
            && self.wo_a_grouped_nax_bf16(enc, x, w, y, t, g, r, k)
        {
            return;
        }
        let gr = (g as usize) * (r as usize);
        enc.set_pipeline(&self.wo_a_grouped_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, g);
        set_u32(enc, 5, r);
        set_u32(enc, 6, k);
        enc.dispatch_threadgroups(
            (gr.div_ceil(8), (t as usize).div_ceil(8), 1),
            (256, 1, 1),
        );
    }

    /// Router projection + `sqrt(logaddexp(raw, 0))` + top-K selection and normalization.
    /// Writes `out_idx` uint32 `[t, topk]` and `out_w` F32 `[t, topk]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_sqrtsoftplus_topk(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        t: u32,
        d: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if t == 0 || d == 0 || e == 0 || topk == 0 {
            return;
        }
        enc.set_pipeline(&self.gate_sqrtsoftplus_topk);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, bias, 0);
        enc.set_buffer(3, out_idx, 0);
        enc.set_buffer(4, out_w, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, d);
        set_u32(enc, 7, e);
        set_u32(enc, 8, topk);
        set_f32(enc, 9, route_scale);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    /// Multi-threadgroup router projection: raw F32 scores `[t, e]`.
    pub fn gate_scores_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        out_scores: &Buffer,
        t: u32,
        d: u32,
        e: u32,
    ) {
        if t == 0 || d == 0 || e == 0 {
            return;
        }
        enc.set_pipeline(&self.gate_scores_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, out_scores, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        set_u32(enc, 5, e);
        if t == 1 {
            enc.dispatch_threadgroups(
                ((e as usize).div_ceil(2), 1, 1),
                (64, 1, 1),
            );
        } else {
            enc.dispatch_threadgroups(
                ((e as usize).div_ceil(8), t as usize, 1),
                (256, 1, 1),
            );
        }
    }

    /// Deterministic top-K selection and normalization from raw F32 scores.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_topk_from_scores(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        bias: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        t: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if t == 0 || e == 0 || topk == 0 {
            return;
        }
        enc.set_pipeline(&self.gate_topk_from_scores);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, bias, 0);
        enc.set_buffer(2, out_idx, 0);
        enc.set_buffer(3, out_w, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, e);
        set_u32(enc, 6, topk);
        set_f32(enc, 7, route_scale);
        enc.dispatch_threadgroups((t as usize, 1, 1), (32, 1, 1));
    }

    /// Multi-threadgroup router projection with `sqrtsoftplus` applied to
    /// each score, writing F32 `[t, e]`.
    pub fn gate_scores_ssp_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        out_scores: &Buffer,
        t: u32,
        d: u32,
        e: u32,
    ) {
        if t == 0 || d == 0 || e == 0 {
            return;
        }
        if let Some(nax) = self.nax.as_ref() {
            if t >= 4 && t <= 16 && e % 32 == 0 && d % 32 == 0 {
                let s = 8u32;
                enc.set_pipeline(&nax.gate_scores_ssp_nax_e32_bf16);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_scores, 0);
                set_u32(enc, 3, t);
                set_u32(enc, 4, d);
                set_u32(enc, 5, e);
                set_u32(enc, 6, s);
                enc.dispatch_threadgroups(
                    ((e / 32) as usize, 1, 1),
                    ((s * 32) as usize, 1, 1),
                );
                return;
            }
            if t >= 4 && e % 64 == 0 && d % 32 == 0 {
                enc.set_pipeline(&nax.gate_scores_ssp_nax_bf16);
                enc.set_buffer(0, x, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, out_scores, 0);
                set_u32(enc, 3, t);
                set_u32(enc, 4, d);
                set_u32(enc, 5, e);
                enc.dispatch_threadgroups(
                    ((e / 64) as usize, (t as usize).div_ceil(64), 1),
                    (128, 1, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.gate_scores_ssp_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, out_scores, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, d);
        set_u32(enc, 5, e);
        if t == 1 {
            enc.dispatch_threadgroups(
                ((e as usize).div_ceil(2), 1, 1),
                (64, 1, 1),
            );
        } else {
            enc.dispatch_threadgroups(
                ((e as usize).div_ceil(8), t as usize, 1),
                (256, 1, 1),
            );
        }
    }

    /// Deterministic top-K selection and normalization from F32 scores that
    /// already have `sqrtsoftplus` applied.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_topk_from_scores_ssp(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        bias: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        t: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if t == 0 || e == 0 || topk == 0 {
            return;
        }
        enc.set_pipeline(&self.gate_topk_from_scores_ssp);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, bias, 0);
        enc.set_buffer(2, out_idx, 0);
        enc.set_buffer(3, out_w, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, e);
        set_u32(enc, 6, topk);
        set_f32(enc, 7, route_scale);
        enc.dispatch_threadgroups((t as usize, 1, 1), (32, 1, 1));
    }

    /// Deterministic top-K selection with per-token vision bias selection:
    /// token `t` uses `bias_vl` when `image_mask[t] != 0`, else `bias`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_topk_from_scores_ssp_masked(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scores: &Buffer,
        bias: &Buffer,
        bias_vl: &Buffer,
        image_mask: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        t: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if t == 0 || e == 0 || topk == 0 {
            return;
        }
        enc.set_pipeline(&self.gate_topk_from_scores_ssp_masked);
        enc.set_buffer(0, scores, 0);
        enc.set_buffer(1, bias, 0);
        enc.set_buffer(2, bias_vl, 0);
        enc.set_buffer(3, image_mask, 0);
        enc.set_buffer(4, out_idx, 0);
        enc.set_buffer(5, out_w, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, e);
        set_u32(enc, 8, topk);
        set_f32(enc, 9, route_scale);
        enc.dispatch_threadgroups((t as usize, 1, 1), (32, 1, 1));
    }

    /// Convenience fast path: [`Self::gate_scores_bf16`] + barrier +
    /// [`Self::gate_topk_from_scores`].
    #[allow(clippy::too_many_arguments)]
    pub fn gate_sqrtsoftplus_topk_fast(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: &Buffer,
        out_idx: &Buffer,
        out_w: &Buffer,
        scores: &Buffer,
        t: u32,
        d: u32,
        e: u32,
        topk: u32,
        route_scale: f32,
    ) {
        if t == 0 || d == 0 || e == 0 || topk == 0 {
            return;
        }
        self.gate_scores_ssp_bf16(enc, x, w, scores, t, d, e);
        enc.memory_barrier_buffers();
        self.gate_topk_from_scores_ssp(
            enc, scores, bias, out_idx, out_w, t, e, topk, route_scale,
        );
    }

    /// Sum `top_k` routed FP32 expert outputs `[t, top_k, d]` plus shared BF16 `[t, d]`
    /// into BF16 `[t, d]`.
    pub fn moe_combine_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        routed: &Buffer,
        shared: &Buffer,
        y: &Buffer,
        t: u32,
        top_k: u32,
        d: u32,
    ) {
        if t == 0 || top_k == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.moe_combine_bf16);
        enc.set_buffer(0, routed, 0);
        enc.set_buffer(1, shared, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, top_k);
        set_u32(enc, 5, d);
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// Fused MoE combine + hyper-connection post update. `h_out` may alias
    /// `h_in`; all four `h_in` streams are read before any `h_out` store.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_hc_post_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        routed: &Buffer,
        shared: &Buffer,
        h_in: &Buffer,
        post: &Buffer,
        comb: &Buffer,
        h_out: &Buffer,
        t: u32,
        top_k: u32,
        d: u32,
    ) {
        if t == 0 || top_k == 0 || d == 0 {
            return;
        }
        let total = (t as usize) * (d as usize);
        enc.set_pipeline(&self.moe_combine_hc_post_bf16);
        enc.set_buffer(0, routed, 0);
        enc.set_buffer(1, shared, 0);
        enc.set_buffer(2, h_in, 0);
        enc.set_buffer(3, post, 0);
        enc.set_buffer(4, comb, 0);
        enc.set_buffer(5, h_out, 0);
        set_u32(enc, 6, t);
        set_u32(enc, 7, top_k);
        set_u32(enc, 8, d);
        let threads = if t == 1 { 64 } else { 256 };
        enc.dispatch_threadgroups((total.div_ceil(threads), 1, 1), (threads, 1, 1));
    }

    /// GPU-side expert-id -> slot mapping with `gate_log` and atomic minimum
    /// missing `layer_idx` tracking.
    #[allow(clippy::too_many_arguments)]
    pub fn map_experts_to_slots(
        &self,
        enc: &mut ComputeEncoder<'_>,
        gate_idx: &Buffer,
        expert_to_slot: &Buffer,
        out_slots: &Buffer,
        gate_log: &Buffer,
        miss_layer: &Buffer,
        r: u32,
        e: u32,
        layer_idx: u32,
    ) {
        if r == 0 {
            return;
        }
        enc.set_pipeline(&self.map_experts_to_slots);
        enc.set_buffer(0, gate_idx, 0);
        enc.set_buffer(1, expert_to_slot, 0);
        enc.set_buffer(2, out_slots, 0);
        enc.set_buffer(3, gate_log, 0);
        enc.set_buffer(4, miss_layer, 0);
        set_u32(enc, 5, r);
        set_u32(enc, 6, e);
        set_u32(enc, 7, layer_idx);
        enc.dispatch_threadgroups(
            ((r as usize).div_ceil(32), 1, 1),
            (32, 1, 1),
        );
    }

    /// Fused GPU-side expert-id -> slot mapping (with `gate_log` + atomic
    /// minimum missing `layer_idx` tracking) and speculative indirect tail
    /// zeroing in one 256-thread launch. When `miss_layer != 0xFFFFFFFF` after
    /// mapping, zeroes the indirect argument triples for slots
    /// `[slot_start, slot_start + slot_count)` so later dispatches are skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn map_experts_to_slots_and_zero_tail(
        &self,
        enc: &mut ComputeEncoder<'_>,
        gate_idx: &Buffer,
        expert_to_slot: &Buffer,
        out_slots: &Buffer,
        gate_log: &Buffer,
        miss_layer: &Buffer,
        r: u32,
        e: u32,
        layer_idx: u32,
        indirect_args: &Buffer,
        slot_start: u32,
        slot_count: u32,
    ) {
        enc.set_pipeline(&self.map_experts_to_slots_and_zero_tail);
        enc.set_buffer(0, gate_idx, 0);
        enc.set_buffer(1, expert_to_slot, 0);
        enc.set_buffer(2, out_slots, 0);
        enc.set_buffer(3, gate_log, 0);
        enc.set_buffer(4, miss_layer, 0);
        set_u32(enc, 5, r);
        set_u32(enc, 6, e);
        set_u32(enc, 7, layer_idx);
        enc.set_buffer(8, indirect_args, 0);
        set_u32(enc, 9, slot_start);
        set_u32(enc, 10, slot_count);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
    }

    /// Zero indirect dispatch arguments in `[start_slot, total_slots)` when a
    /// speculative miss has already been recorded in `spec_miss_layer`.
    ///
    /// Recording is paused around this dispatch so the zeroing kernel itself
    /// always runs directly and is never skipped by the tail it zeroes.
    pub fn spec_zero_indirect_tail(
        &self,
        enc: &mut ComputeEncoder<'_>,
        spec_miss_layer: &Buffer,
        indirect_args: &Buffer,
        total_slots: &Buffer,
        start_slot: u32,
    ) {
        enc.pause_indirect_recording();
        enc.set_pipeline(&self.spec_zero_indirect_tail);
        enc.set_buffer(0, spec_miss_layer, 0);
        enc.set_buffer(1, indirect_args, 0);
        enc.set_buffer(2, total_slots, 0);
        set_u32(enc, 3, start_slot);
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        enc.memory_barrier_buffers();
        enc.resume_indirect_recording();
    }

    /// Deterministic GPU-side route grouping by expert id (`r <= 64`).
    #[allow(clippy::too_many_arguments)]
    pub fn group_routes_by_expert(
        &self,
        enc: &mut ComputeEncoder<'_>,
        token_idx: &Buffer,
        expert_idx: &Buffer,
        grp_expert: &Buffer,
        grp_count: &Buffer,
        grp_tokens: &Buffer,
        grp_routes: &Buffer,
        r: u32,
    ) {
        if r == 0 {
            return;
        }
        enc.set_pipeline(&self.group_routes_by_expert);
        enc.set_buffer(0, token_idx, 0);
        enc.set_buffer(1, expert_idx, 0);
        enc.set_buffer(2, grp_expert, 0);
        enc.set_buffer(3, grp_count, 0);
        enc.set_buffer(4, grp_tokens, 0);
        enc.set_buffer(5, grp_routes, 0);
        set_u32(enc, 6, r);
        enc.dispatch_threadgroups((1, 1, 1), (64, 1, 1));
    }

    /// Causal sliding-window MQA attention with `attn_sink[H]` for
    /// `Q[T, H, D]` BF16, `KV[kv_len, D]` BF16 (single shared head, K == V),
    /// outputting BF16 `Out[T, H, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.local_attn_sink_bf16);
        enc.set_buffer(0, q, 0);
        enc.set_buffer(1, kv, 0);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, out, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, kv_len);
        set_u32(enc, 8, window_size);
        set_i32(enc, 9, q_start_pos);
        set_f32(enc, 10, scale);
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (256, 1, 1));
    }

    /// Lossless speculative-tree variant of [`Self::local_attn_sink_bf16`].
    ///
    /// `kv` holds `kv_prefix_len` raw prefix rows (`kv[0]` at logical position
    /// `kv_prefix_start_pos`) followed by `t` tree KV rows (`kv_len ==
    /// kv_prefix_len + t`, `t <= 16`). Query tree row `q` at logical position
    /// `tree_pos[q]` attends to prefix rows inside its sliding window plus only
    /// its ancestor tree rows, as encoded by `tree_mask[q]` (bit `j` set iff
    /// tree node `j` is an ancestor of or equal to node `q`).
    ///
    /// `q_start_pos` is retained for signature parity with
    /// [`Self::local_attn_sink_bf16`]; tree rows take their positions from
    /// `tree_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_tree_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv: &Buffer,
        sink: &Buffer,
        out: &Buffer,
        tree_mask: &Buffer,
        tree_pos: &Buffer,
        t: u32,
        h: u32,
        d: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
        kv_prefix_len: u32,
        kv_prefix_start_pos: i32,
    ) {
        if t == 0 || h == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.local_attn_sink_tree_bf16);
        enc.set_buffer(0, q, 0);
        enc.set_buffer(1, kv, 0);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, out, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, h);
        set_u32(enc, 6, d);
        set_u32(enc, 7, kv_len);
        set_u32(enc, 8, window_size);
        set_i32(enc, 9, q_start_pos);
        set_f32(enc, 10, scale);
        enc.set_buffer(11, tree_mask, 0);
        enc.set_buffer(12, tree_pos, 0);
        set_u32(enc, 13, kv_prefix_len);
        set_i32(enc, 14, kv_prefix_start_pos);
        enc.dispatch_threadgroups((h as usize, t as usize, 1), (256, 1, 1));
    }

    /// Fused `T == 1`, `D == 512` local sliding-window attention + inverse
    /// RoPE on the tail + `act_quant_fp8_gs32`. Writes both the BF16
    /// attention output (`out`) and the quantized result (`out_q`).
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn_sink_rope_aq_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        kv: &Buffer,
        sink: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        out: &Buffer,
        out_q: &Buffer,
        cache_out: &Buffer,
        h: u32,
        kv_len: u32,
        window_size: u32,
        q_start_pos: i32,
        scale: f32,
        rd: u32,
        src_row: u32,
        keep: u32,
    ) {
        if h == 0 || rd > 512 || rd % 2 != 0 {
            return;
        }
        enc.set_pipeline(&self.local_attn_sink_rope_aq_bf16);
        enc.set_buffer(0, q, 0);
        enc.set_buffer(1, kv, 0);
        enc.set_buffer(2, sink, 0);
        enc.set_buffer(3, cos, 0);
        enc.set_buffer(4, sin, 0);
        enc.set_buffer(5, out, 0);
        enc.set_buffer(6, out_q, 0);
        enc.set_buffer(7, cache_out, 0);
        set_u32(enc, 8, h);
        set_u32(enc, 9, kv_len);
        set_u32(enc, 10, window_size);
        set_i32(enc, 11, q_start_pos);
        set_f32(enc, 12, scale);
        set_u32(enc, 13, rd);
        set_u32(enc, 14, src_row);
        set_u32(enc, 15, keep);
        enc.dispatch_threadgroups((h as usize, 1, 1), (256, 1, 1));
    }

    /// Assemble `[old_rows + new_rows, hd]` BF16 from the old local KV cache
    /// and the newly produced KV row(s) in one dispatch.
    pub fn assemble_local_kv_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        old_kv: &Buffer,
        new_kv: &Buffer,
        dst: &Buffer,
        old_rows: u32,
        new_rows: u32,
        hd: u32,
    ) {
        self.assemble_local_kv_offset_bf16(
            enc, old_kv, new_kv, 0, dst, old_rows, new_rows, hd,
        );
    }

    /// Byte-offset variant of [`Self::assemble_local_kv_bf16`]: the newly
    /// produced KV rows start at `new_kv_offset_bytes` inside `new_kv`.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_local_kv_offset_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        old_kv: &Buffer,
        new_kv: &Buffer,
        new_kv_offset_bytes: usize,
        dst: &Buffer,
        old_rows: u32,
        new_rows: u32,
        hd: u32,
    ) {
        if hd == 0 || new_rows == 0 {
            return;
        }
        let old_elems = old_rows.saturating_mul(hd);
        let new_elems = new_rows.saturating_mul(hd);
        let total = (old_elems as usize) + (new_elems as usize);
        if total == 0 {
            return;
        }
        enc.set_pipeline(&self.assemble_local_kv_bf16);
        enc.set_buffer(0, old_kv, 0);
        enc.set_buffer(1, new_kv, new_kv_offset_bytes);
        enc.set_buffer(2, dst, 0);
        set_u32(enc, 3, old_elems);
        set_u32(enc, 4, new_elems);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, bytes_of(&value));
}

fn set_i32(enc: &mut ComputeEncoder<'_>, index: u32, value: i32) {
    enc.set_bytes(index, bytes_of(&value));
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, bytes_of(&value));
}

#[allow(clippy::too_many_arguments)]
fn encode_gate_up(
    pipeline: &ComputePipeline,
    enc: &mut ComputeEncoder<'_>,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    token_idx: &Buffer,
    expert_idx: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    swiglu_limit: f32,
) {
    if t == 0 || n == 0 || k == 0 || e == 0 || r == 0 {
        return;
    }
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, w1, 0);
    enc.set_buffer(2, s1, 0);
    enc.set_buffer(3, w3, 0);
    enc.set_buffer(4, s3, 0);
    enc.set_buffer(5, token_idx, 0);
    enc.set_buffer(6, expert_idx, 0);
    enc.set_buffer(7, y, 0);
    set_u32(enc, 8, t);
    set_u32(enc, 9, n);
    set_u32(enc, 10, k);
    set_u32(enc, 11, e);
    set_f32(enc, 12, swiglu_limit);
    enc.set_buffer(13, gate_w, 0);
    enc.dispatch_threadgroups(
        ((n as usize).div_ceil(32), r as usize, 1),
        (256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_down(
    pipeline: &ComputePipeline,
    rows4_pipeline: &ComputePipeline,
    enc: &mut ComputeEncoder<'_>,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    expert_idx: &Buffer,
    y: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
) {
    if n == 0 || k == 0 || e == 0 || r == 0 {
        return;
    }
    let rows4 = r <= 8 && n % 4 == 0 && k % 32 == 0;
    enc.set_pipeline(if rows4 { rows4_pipeline } else { pipeline });
    enc.set_buffer(0, h_in, 0);
    enc.set_buffer(1, w2, 0);
    enc.set_buffer(2, s2, 0);
    enc.set_buffer(3, expert_idx, 0);
    enc.set_buffer(4, y, 0);
    set_u32(enc, 5, n);
    set_u32(enc, 6, k);
    set_u32(enc, 7, e);
    set_u32(enc, 8, r);
    let tg_rows = if rows4 { 32 } else { 8 };
    enc.dispatch_threadgroups(
        ((n as usize).div_ceil(tg_rows), r as usize, 1),
        (256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_gate_up_grouped(
    pipeline: &ComputePipeline,
    enc: &mut ComputeEncoder<'_>,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_tokens: &Buffer,
    grp_routes: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    swiglu_limit: f32,
) {
    if t == 0 || n == 0 || k == 0 || e == 0 || r == 0 {
        return;
    }
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, w1, 0);
    enc.set_buffer(2, s1, 0);
    enc.set_buffer(3, w3, 0);
    enc.set_buffer(4, s3, 0);
    enc.set_buffer(5, grp_expert, 0);
    enc.set_buffer(6, grp_count, 0);
    enc.set_buffer(7, grp_tokens, 0);
    enc.set_buffer(8, grp_routes, 0);
    enc.set_buffer(9, y, 0);
    enc.set_buffer(15, gate_w, 0);
    set_u32(enc, 10, t);
    set_u32(enc, 11, n);
    set_u32(enc, 12, k);
    set_u32(enc, 13, e);
    set_f32(enc, 14, swiglu_limit);
    enc.dispatch_threadgroups(
        ((n as usize).div_ceil(32), r as usize, 1),
        (256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_down_grouped(
    pipeline: &ComputePipeline,
    rows4_pipeline: &ComputePipeline,
    enc: &mut ComputeEncoder<'_>,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_routes: &Buffer,
    y: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
) {
    if n == 0 || k == 0 || e == 0 || r == 0 {
        return;
    }
    let rows4 = r <= 8 && n % 4 == 0 && k % 32 == 0;
    enc.set_pipeline(if rows4 { rows4_pipeline } else { pipeline });
    enc.set_buffer(0, h_in, 0);
    enc.set_buffer(1, w2, 0);
    enc.set_buffer(2, s2, 0);
    enc.set_buffer(3, grp_expert, 0);
    enc.set_buffer(4, grp_count, 0);
    enc.set_buffer(5, grp_routes, 0);
    enc.set_buffer(6, y, 0);
    set_u32(enc, 7, n);
    set_u32(enc, 8, k);
    set_u32(enc, 9, e);
    set_u32(enc, 10, r);
    let tg_rows = if rows4 { 32 } else { 8 };
    enc.dispatch_threadgroups(
        ((n as usize).div_ceil(tg_rows), r as usize, 1),
        (256, 1, 1),
    );
}

// ---------------------------------------------------------------------------
// Host-side YaRN RoPE tables (exact language.py `_rope_freqs` + `_rope_table`)
// ---------------------------------------------------------------------------

/// Precompute the fp32 RoPE inverse frequencies matching `language.py::_rope_freqs`.
///
/// `rd` is the rotary dimension (number of elements; `rd/2` pairs). When
/// `orig_seq_len > 0` the YaRN ramp blend is applied with `factor`, `beta_fast`
/// and `beta_slow`.
pub fn compute_yarn_rope_freqs(
    rd: usize,
    base: f64,
    orig_seq_len: usize,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    assert!(rd % 2 == 0, "rope dim must be even");
    let half = rd / 2;
    let mut freqs = Vec::with_capacity(half);
    let d_f32 = rd as f32;
    for j in 0..half {
        let exp = ((2 * j) as f32) / d_f32;
        let power = base.powf(exp as f64) as f32;
        freqs.push(1.0_f32 / power);
    }
    if orig_seq_len > 0 {
        let d = rd as f64;
        let orig = orig_seq_len as f64;
        let log_base = base.ln();
        let corrected = |rotations: f64| -> f64 {
            d * (orig / (rotations * 2.0 * PI)).ln() / (2.0 * log_base)
        };
        let low = corrected(beta_fast).floor().max(0.0) as i32;
        let high = corrected(beta_slow).ceil().min((rd - 1) as f64) as i32;
        let span = ((high - low) as f32).max(1e-3_f32);
        let factor_f32 = factor as f32;
        for (j, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((j as f32 - low as f32) / span).clamp(0.0, 1.0);
            let smooth = 1.0_f32 - ramp;
            let scaled = *freq / factor_f32;
            let part0 = scaled * (1.0_f32 - smooth);
            let part1 = *freq * smooth;
            *freq = part0 + part1;
        }
    }
    freqs
}

/// Compute fp32 `(cos, sin)` tables `[positions.len(), rd/2]` matching
/// `language.py::_rope_table`: fp32 angles `fl32(pos * freq)` evaluated in
/// float64 and rounded once to fp32.
pub fn compute_yarn_rope_table(
    positions: &[i64],
    rd: usize,
    base: f64,
    orig_seq_len: usize,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> (Vec<f32>, Vec<f32>) {
    let freqs = compute_yarn_rope_freqs(rd, base, orig_seq_len, factor, beta_fast, beta_slow);
    let half = rd / 2;
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for &pos in positions {
        let pf = pos as f32;
        for &freq in &freqs {
            let angle_f32 = pf * freq;
            let angle = angle_f32 as f64;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

// ---------------------------------------------------------------------------
// Pure-Rust reference decoders (also used to cross-check the MSL helpers)
// ---------------------------------------------------------------------------

/// Reference IEEE FP8 E4M3FN byte → f32 decode.
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0_f32 } else { 1.0_f32 };
    let a = b & 0x7F;
    let exp = a >> 3;
    let mant = a & 7;
    let v = if exp == 0 {
        (mant as f32) * 2.0_f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        ((8 + mant) as f32) * 2.0_f32.powi(exp as i32 - 10)
    };
    sign * v
}

/// Reference FP4 E2M1 nibble → f32 decode.
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = LUT[(nibble & 7) as usize];
    if nibble & 8 != 0 { -v } else { v }
}

/// Reference E8M0 exponent byte → f32 decode (`as_type<float>(s << 23)`).
pub fn e8m0_to_f32(s: u8) -> f32 {
    f32::from_bits((s as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3fn_reference_decode_table() {
        let expected: &[(u8, f32)] = &[
            (0x00, 0.0),
            (0x01, 2.0_f32.powi(-9)),
            (0x07, 7.0 * 2.0_f32.powi(-9)),
            (0x08, 2.0_f32.powi(-6)),
            (0x38, 1.0),
            (0x39, 1.125),
            (0x3F, 1.875),
            (0x40, 2.0),
            (0x7E, 448.0),
            (0x80, -0.0),
            (0xB8, -1.0),
            (0xFE, -448.0),
        ];
        for &(code, want) in expected {
            let got = fp8_e4m3fn_to_f32(code);
            assert_eq!(got.to_bits(), want.to_bits(), "code {code:#04x}");
        }
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3fn_to_f32(0xFF).is_nan());

        // All non-NaN codes are finite and sign-symmetric; positive codes are monotonic.
        let mut prev = -1.0_f32;
        for b in 0u16..=0x7E {
            let v = fp8_e4m3fn_to_f32(b as u8);
            assert!(v.is_finite(), "code {b:#04x} must be finite");
            assert!(v > prev, "positive E4M3FN codes must increase at {b:#04x}");
            prev = v;
            let neg = fp8_e4m3fn_to_f32((b as u8) | 0x80);
            assert_eq!(neg.to_bits(), (-v).to_bits(), "sign symmetry {b:#04x}");
        }
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
    }

    #[test]
    fn fp4_e2m1_reference_decode_table() {
        let lut = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for (i, &v) in lut.iter().enumerate() {
            let got = fp4_e2m1_to_f32(i as u8);
            assert_eq!(got.to_bits(), v.to_bits(), "fp4 code {i}");
            let neg = fp4_e2m1_to_f32((i as u8) | 8);
            assert_eq!(neg.to_bits(), (-v).to_bits(), "fp4 negative code {i}");
        }
        assert_eq!(fp4_e2m1_to_f32(8).to_bits(), 0x8000_0000);
        assert_eq!(fp4_e2m1_to_f32(0x0F), -6.0);
    }

    #[test]
    fn e8m0_reference_decode() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert_eq!(e8m0_to_f32(0), 0.0);
        assert_eq!(e8m0_to_f32(254), 2.0_f32.powi(127));
    }

    #[test]
    fn yarn_rope_table_matches_python_reference() {
        let positions = [0_i64, 1, 5, 100_000];

        let (cos, sin) = compute_yarn_rope_table(&positions, 64, 10_000.0, 0, 16.0, 32.0, 1.0);
        assert_eq!(cos.len(), positions.len() * 32);
        assert_eq!(sin.len(), positions.len() * 32);

        let freqs = compute_yarn_rope_freqs(64, 10_000.0, 0, 16.0, 32.0, 1.0);
        let expected_freqs_first8 = [
            1.0_f32,
            0.7498942017555237,
            0.5623413324356079,
            0.4216965138912201,
            0.3162277638912201,
            0.23713736236095428,
            0.17782793939113617,
            0.1333521455526352,
        ];
        for (got, want) in freqs.iter().zip(expected_freqs_first8.iter()) {
            assert!((got - want).abs() <= 1e-7, "freq {got} vs {want}");
        }
        let expected_cos_row1_first4 = [
            0.5403022766113281_f32,
            0.7317609786987305,
            0.8460091352462769,
            0.9123958349227905,
        ];
        for (got, want) in cos[32..36].iter().zip(expected_cos_row1_first4.iter()) {
            assert!((got - want).abs() <= 1e-7, "cos {got} vs {want}");
        }
        let expected_cos_row2_first4 = [
            0.28366219997406006_f32,
            -0.8208616375923157,
            -0.9460792541503906,
            -0.5121501088142395,
        ];
        for (got, want) in cos[64..68].iter().zip(expected_cos_row2_first4.iter()) {
            assert!((got - want).abs() <= 1e-7, "cos {got} vs {want}");
        }
        let expected_sin_row3_last4 = [
            0.2053794413805008_f32,
            -0.9885013103485107,
            -0.8756407499313354,
            0.6953048706054688,
        ];
        for (got, want) in sin[124..128].iter().zip(expected_sin_row3_last4.iter()) {
            assert!((got - want).abs() <= 1e-7, "sin {got} vs {want}");
        }

        // Compressed-KV YaRN variant (base 160000, original seq len 65536, factor 16).
        let (cos_y, sin_y) =
            compute_yarn_rope_table(&positions, 64, 160_000.0, 65_536, 16.0, 32.0, 1.0);
        let freqs_y = compute_yarn_rope_freqs(64, 160_000.0, 65_536, 16.0, 32.0, 1.0);
        let expected_freqs_yarn_first4 = [
            1.0_f32,
            0.687656044960022,
            0.472870796918869,
            0.32517245411872864,
        ];
        for (got, want) in freqs_y.iter().zip(expected_freqs_yarn_first4.iter()) {
            assert!((got - want).abs() <= 1e-7, "yarn freq {got} vs {want}");
        }
        let expected_cos_yarn_row1_first4 = [
            0.5403022766113281_f32,
            0.7727358937263489,
            0.8902644515037537,
            0.9475956559181213,
        ];
        for (got, want) in cos_y[32..36].iter().zip(expected_cos_yarn_row1_first4.iter()) {
            assert!((got - want).abs() <= 1e-7, "yarn cos {got} vs {want}");
        }
        let expected_sin_yarn_row3_last4 = [
            0.17380563914775848_f32,
            0.11983984708786011,
            0.08251320570707321,
            0.05677475035190582,
        ];
        for (got, want) in sin_y[124..128].iter().zip(expected_sin_yarn_row3_last4.iter()) {
            assert!((got - want).abs() <= 1e-7, "yarn sin {got} vs {want}");
        }
    }

    #[test]
    fn yarn_rope_table_empty_positions() {
        let (cos, sin) = compute_yarn_rope_table(&[], 64, 10_000.0, 0, 16.0, 32.0, 1.0);
        assert!(cos.is_empty());
        assert!(sin.is_empty());
    }

    #[test]
    fn shader_sources_embed_cleanly() {
        assert!(!QUANT_LINEAR_METAL_SRC.is_empty());
        assert!(!OPS_METAL_SRC.is_empty());
        assert!(!NAX_LINEAR_METAL_SRC.is_empty());
        assert!(!SAMPLING_METAL_SRC.is_empty());
        assert_eq!(DSPARK_SPARSE_Q_K, 512);
        assert_eq!(TARGET_SPARSE_P_N, 1024);

        let quant_includes: Vec<&str> = QUANT_LINEAR_METAL_SRC
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("#include"))
            .collect();
        assert_eq!(
            quant_includes,
            vec!["#include <metal_stdlib>", "#include <metal_simdgroup_matrix>"]
        );

        let ops_includes: Vec<&str> = OPS_METAL_SRC
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("#include"))
            .collect();
        assert_eq!(ops_includes, vec!["#include <metal_stdlib>"]);

        let sampling_includes: Vec<&str> = SAMPLING_METAL_SRC
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("#include"))
            .collect();
        assert_eq!(sampling_includes, vec!["#include <metal_stdlib>"]);

        for kernel in [
            "act_quant_fp8_gs32",
            "mxfp8_linear_bf16",
            "mxfp8_linear_bf16_mma",
            "mxfp8_dual_linear_bf16",
            "mxfp8_wqb_rope_bf16",
            "mxfp8_wob_hc_post_t1",
            "mxfp8_woa_act_quant_bf16",
            "mxfp4_expert_gate_up_swiglu",
            "mxfp4_expert_gate_up_swiglu_ps3",
            "mxfp4_expert_down_weighted",
            "mxfp4_expert_down_weighted_ps3",
            "mxfp4_expert_down_weighted_rows4",
            "mxfp4_expert_down_weighted_rows4_ps3",
            "mxfp4_expert_gate_up_swiglu_grouped",
            "mxfp4_expert_gate_up_swiglu_grouped_ps3",
            "mxfp4_expert_down_weighted_grouped",
            "mxfp4_expert_down_weighted_grouped_ps3",
            "mxfp4_expert_down_weighted_grouped_rows4",
            "mxfp4_expert_down_weighted_grouped_rows4_ps3",
            "mxfp4_expert_down_combine_hc_post_t1",
            "mxfp4_expert_down_combine_hc_post_t1_ps3",
            "mxfp8_shared_gate_up_swiglu",
            "mxfp8_shared_gate_up_swiglu_ssp_t1",
            "mxfp8_shared_w2_gate_topk_t1",
            "head_bf16_fp32",
            "markov_head_add_argmax_stage1",
            "markov_head_add_argmax_stage2",
            "argmax_rows_f32",
            "v41_pack_routes_grouped",
            "moe_combine_local_routes_bf16",
            "moe_combine_local_routes_f32",
            "mxfp8_linear_f32",
            "mxfp8_linear_splitk_partial_f32",
            "splitk_reduce_f32_to_bf16",
            "splitk_reduce_f32",
        ] {
            assert!(
                QUANT_LINEAR_METAL_SRC.contains(&format!("kernel void {kernel}(")),
                "missing kernel {kernel}"
            );
        }

        for kernel in [
            "rmsnorm_bf16",
            "rmsnorm_act_quant_bf16",
            "attn_mid_norm_rope_aq_bf16",
            "attn_mid_norm_rope_aq_batch_bf16",
            "hc_mix_sinkhorn",
            "hc_mix_dot_f32",
            "hc_mix_dot_t1_split",
            "hc_mix_dot_batch_split",
            "hc_pre_norm_t1_apply",
            "hc_mix_pre_norm_batch_bf16",
            "hc_mix_sinkhorn_finish",
            "hc_pre_norm_bf16",
            "hc_pre_rmsnorm_act_quant_fp8",
            "hc_post_bf16",
            "hc_post_f32_bf16",
            "dist_fast_sync_fence",
            "rope_bf16",
            "rope_act_quant_bf16",
            "wo_a_grouped_bf16",
            "gate_sqrtsoftplus_topk",
            "gate_scores_bf16",
            "gate_scores_ssp_bf16",
            "gate_topk_from_scores",
            "gate_topk_from_scores_ssp",
            "moe_combine_bf16",
            "moe_combine_hc_post_bf16",
            "map_experts_to_slots",
            "map_experts_to_slots_and_zero_tail",
            "group_routes_by_expert",
            "local_attn_sink_bf16",
            "local_attn_sink_tree_bf16",
            "local_attn_sink_rope_aq_bf16",
            "assemble_local_kv_bf16",
        ] {
            assert!(
                OPS_METAL_SRC.contains(&format!("kernel void {kernel}(")),
                "missing kernel {kernel}"
            );
        }

        for kernel in [
            "markov_head_add_f32",
            "markov_head_add_stage1_max_f32",
            "sample_topk_nucleus_f32",
            "extract_target_topk_nucleus_f32",
            "v41_sampling_stage1_max_f32",
            "v41_sampling_stage2_sum_hist_f32",
            "v41_sampling_resolve_f32",
            "v41_sampling_slow_fallback_f32",
            "v41_sampling_refine_scan_f32",
            "v41_sampling_refine_analyze_f32",
            "v41_sampling_stage3_count_f32",
            "v41_sampling_stage3_write_f32",
            "sample_topk_nucleus_finalize_f32",
            "extract_target_topk_nucleus_finalize_f32",
            "v41_softmax_row_norm_f32",
            "v41_softmax_sample_residual_f32",
        ] {
            assert!(
                SAMPLING_METAL_SRC.contains(&format!("kernel void {kernel}(")),
                "missing sampling kernel {kernel}"
            );
        }

        // Required exact helpers / math markers are present in the MSL sources.
        for marker in [
            "v41_fp8_to_f32",
            "v41_fp4_to_f32",
            "v41_e8m0_to_f32",
            "v41_unpack_ps3_scale",
            "v41_act_quant_group32",
            "ldexp(float(mant), -9)",
            "ldexp(8.0f + float(mant), int(exp) - 10)",
            "coherent(device)",
        ] {
            assert!(
                QUANT_LINEAR_METAL_SRC.contains(marker),
                "missing marker {marker}"
            );
        }
        assert!(
            OPS_METAL_SRC.contains("coherent(device)"),
            "missing coherent(device) in ops.metal"
        );
        assert!(
            NAX_LINEAR_METAL_SRC.contains("coherent(device)"),
            "missing coherent(device) in nax_linear.metal"
        );
    }

    #[test]
    fn nax_shader_embeds_prefill_and_grouped32_kernels() {
        for kernel in [
            "mxfp8_linear_nax_splitk_partial_f32",
            "mxfp8_linear_nax_prefill_bf16",
            "mxfp8_linear_nax_prefill_64x64_bf16",
            "mxfp8_shared_gate_up_swiglu_nax_prefill",
            "wo_a_grouped_nax_prefill",
            "wo_a_grouped_nax_prefill_64",
            "wo_a_grouped_act_quant_nax_prefill",
            "wo_a_grouped_act_quant_nax_prefill_64",
            "mxfp4_expert_gate_up_swiglu_grouped32_nax",
            "mxfp4_expert_gate_up_swiglu_grouped32_nax_ps3",
            "mxfp4_expert_down_weighted_grouped32_nax",
            "mxfp4_expert_down_weighted_grouped32_nax_ps3",
            "bf16_linear_nax_prefill",
            "bf16_linear_nax_prefill_64x64",
            "gate_scores_ssp_nax_bf16",
            "gate_scores_ssp_nax_e32_bf16",
            "sparse_mla_attn_sink_packed_fp4_nax_h16",
            "sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16",
            "sparse_mla_flash_reduce_rope_aq_bf16",
            "wo_a_grouped_act_quant_only_nax_bf16",
            "local_attn_sink_bf16_nax_h16",
            "sparse_mla_attn_tree_fp4_nax_h16",
            "local_attn_sink_tree_bf16_nax_h16",
        ] {
            assert!(
                NAX_LINEAR_METAL_SRC
                    .contains(&format!("kernel void {kernel}(")),
                "missing NAX kernel {kernel}"
            );
        }
        assert!(
            NAX_LINEAR_METAL_SRC.contains("nax_sqrtsoftplus"),
            "missing NAX sqrtsoftplus helper"
        );
    }

    #[test]
    fn splitk_verify_helpers_match_expected_shapes() {
        // Verify batch M in 2..=8 with N <= 1536, K >= 2048, K % 32 == 0 -> split_k = 4.
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 1024, 5120), 4);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(2, 576, 5120), 4);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 1536, 5120), 4);
        // Wide N (> 1536, e.g. shared_experts.w2 / wo_b N=5120) already saturates GPU -> split_k = 1.
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(8, 5120, 2304), 1);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 5120, 2048), 1);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 1568, 5120), 1);
        // Single-token decode, wide prefill, or short K -> split_k = 1.
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(1, 1024, 5120), 1);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(16, 1024, 5120), 1);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 1024, 1024), 1);
        assert_eq!(DeepSeekKernels::mxfp8_linear_splitk_recommended(6, 1024, 2050), 1);
        assert_eq!(
            DeepSeekKernels::mxfp8_linear_splitk_partial_bytes(6, 5120, 4),
            4 * 6 * 5120 * 4
        );
    }

    #[test]
    fn flash_decode_mla_splitk_helpers_match_expected_shapes() {
        assert!(!flash_decode_mla_disabled_for(None));
        assert!(!flash_decode_mla_disabled_for(Some("1")));
        assert!(flash_decode_mla_disabled_for(Some("0")));
        assert!(flash_decode_mla_disabled_for(Some(" 0 ")));
        // H=64 (H/16=4), local=4, topk=512 (sparse=16, total=20).
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(5, 64, 512, 512, 4), 4);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(6, 64, 512, 512, 4), 4);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(1, 64, 512, 512, 4), 8);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(2, 64, 512, 512, 4), 8);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(16, 64, 512, 512, 4), 2);
        // Already saturated (H=128 -> 8*10=80), empty comp, or small topk -> 1.
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(10, 128, 512, 512, 4), 1);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(6, 64, 0, 512, 4), 1);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(6, 64, 512, 64, 4), 1);
        assert_eq!(DeepSeekKernels::sparse_mla_flash_splitk_recommended(17, 64, 512, 512, 4), 1);
        assert_eq!(
            DeepSeekKernels::sparse_mla_flash_o_partial_bytes(64, 512),
            64 * 64 * 512 * 4
        );
        assert_eq!(
            DeepSeekKernels::sparse_mla_flash_lse_partial_bytes(64),
            64 * 64 * 8
        );
    }
}
