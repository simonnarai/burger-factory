//! NVIDIA Nemotron-3.5-Transcribe-30B-A4B-NVFP4 Metal kernel compilation,
//! caching, and dispatch.
//!
//! The standalone MSL source (`metal/nemotron/nemotron.metal`) is embedded with
//! [`include_str!`] and compiled once via [`Device::compile_library`]. Every
//! dispatch method records directly into a borrowed [`ComputeEncoder`] so full
//! encoder, Mamba-2, attention, MoE, and MTP passes execute in a single command
//! buffer without host synchronization.

use bf_metal::{Buffer, ComputeEncoder, ComputePipeline, Device, Result as MetalResult};
use bytemuck::{Pod, Zeroable, bytes_of};

/// Embedded source for `metal/nemotron/nemotron.metal`.
pub const NEMOTRON_METAL_SRC: &str =
    include_str!("../../../../metal/nemotron/nemotron.metal");

/// Exact FP4 E2M1 16-entry lookup table matching ModelOpt NVFP4.
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Maximum supported Mamba-2 causal depthwise convolution kernel width.
pub const MAX_MAMBA_CONV_KERNEL: u32 = 8;

/// Maximum supported Mamba-2 SSM state dimension (`Ds`, multiple of 32).
pub const MAX_MAMBA_STATE_DIM: u32 = 256;

/// Maximum supported attention head dimension for encoder & GQA kernels.
pub const MAX_HEAD_DIM: u32 = 128;

/// Maximum supported routed expert count for [`NemotronKernels::moe_gate_f32`].
pub const MAX_MOE_EXPERTS: u32 = 512;

/// Maximum supported `top_k` for [`NemotronKernels::moe_gate_f32`].
pub const MAX_MOE_TOP_K: u32 = 32;

/// Exact ModelOpt FP4 E2M1 nibble decode.
#[inline]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    FP4_E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Exact IEEE FP8 E4M3FN byte decode matching `transform_modelopt_weights`.
#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = (byte >> 7) != 0;
    let exp = (byte >> 3) & 0x0F;
    let man = byte & 0x07;
    let mag = if exp == 0 {
        (man as f32) * (1.0 / 512.0) // (man / 8) * 2^-6
    } else if exp == 15 && man == 7 {
        f32::NAN
    } else {
        (1.0 + (man as f32) * 0.125) * 2.0_f32.powi((exp as i32) - 7)
    };
    if sign { -mag } else { mag }
}

/// Constant buffer matching MSL `struct MambaScanParams` (64 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MambaScanParams {
    pub t: u32,
    pub h: u32,
    pub dh: u32,
    pub ng: u32,
    pub ds: u32,
    pub x_stride: u32,
    pub x_offset: u32,
    pub b_stride: u32,
    pub b_offset: u32,
    pub c_stride: u32,
    pub c_offset: u32,
    pub dt_stride: u32,
    pub dt_offset: u32,
    pub has_state_in: u32,
    pub time_step_min: f32,
    pub time_step_max: f32,
}

/// Constant buffer matching MSL `struct EncoderAttnParams` (36 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct EncoderAttnParams {
    t: u32,
    h: u32,
    hd: u32,
    valid_len: u32,
    has_qk_norm: u32,
    rotary_dim: u32,
    rope_base: f32,
    norm_eps: f32,
    scale: f32,
}

/// Optional QK-LayerNorm buffers for bidirectional encoder attention.
pub struct QkNormBuffers<'a> {
    pub q_weight: &'a Buffer,
    pub q_bias: &'a Buffer,
    pub k_weight: &'a Buffer,
    pub k_bias: &'a Buffer,
    pub eps: f32,
}

/// Cached compute pipelines for all Nemotron-3.5-Transcribe Metal kernels.
pub struct NemotronKernels {
    // NVFP4 linear & MoE
    pub nvfp4_gemv_bf16: ComputePipeline,
    pub nvfp4_linear_bf16: ComputePipeline,
    pub nvfp4_moe_up_relu2_bf16: ComputePipeline,
    pub nvfp4_moe_down_combine_bf16: ComputePipeline,
    // FP8 E4M3 linear & MoE
    pub fp8_gemv_bf16: ComputePipeline,
    pub fp8_linear_bf16: ComputePipeline,
    pub fp8_moe_up_relu2_bf16: ComputePipeline,
    pub fp8_moe_down_combine_bf16: ComputePipeline,
    // Dense BF16 & F32 linear
    pub bf16_gemv_bf16: ComputePipeline,
    pub bf16_linear_small_m_bf16: ComputePipeline,
    pub bf16_linear_gemm_bf16: ComputePipeline,
    pub f32_linear_f32: ComputePipeline,
    // Mamba-2 SSM
    pub mamba_conv1d_silu_bf16: ComputePipeline,
    pub mamba_conv_rollback_bf16: ComputePipeline,
    pub mamba_ssm_scan_f32: ComputePipeline,
    pub mamba_gated_rms_norm_bf16: ComputePipeline,
    // Norms, elementwise, embeddings, concat, argmax
    pub nemotron_rmsnorm_bf16: ComputePipeline,
    pub nemotron_layernorm_bf16: ComputePipeline,
    pub nemotron_layernorm_f32: ComputePipeline,
    pub nemotron_gelu_bf16: ComputePipeline,
    pub nemotron_gelu_f32: ComputePipeline,
    pub nemotron_relu2_bf16: ComputePipeline,
    pub nemotron_add_bf16: ComputePipeline,
    pub nemotron_add_f32: ComputePipeline,
    pub nemotron_scaled_add_f32: ComputePipeline,
    pub nemotron_scaled_add_bf16: ComputePipeline,
    pub nemotron_embedding_lookup_bf16: ComputePipeline,
    pub nemotron_concat_bf16: ComputePipeline,
    pub nemotron_argmax_bf16: ComputePipeline,
    // Attention, MoE gate, convolutions
    pub nemotron_encoder_attn_bf16: ComputePipeline,
    pub nemotron_encoder_attn_f32: ComputePipeline,
    pub nemotron_kv_cache_append_bf16: ComputePipeline,
    pub nemotron_gqa_causal_decode_bf16: ComputePipeline,
    pub nemotron_gqa_causal_prefill_bf16: ComputePipeline,
    pub nemotron_moe_gate_f32: ComputePipeline,
    pub nemotron_conv1d_k3_bf16: ComputePipeline,
    pub nemotron_conv_transpose1d_f32: ComputePipeline,
}

impl NemotronKernels {
    /// Compile the embedded Nemotron MSL library and cache every compute pipeline.
    pub fn new(device: &Device) -> MetalResult<Self> {
        let lib = device.compile_library(NEMOTRON_METAL_SRC, true)?;
        Ok(Self {
            nvfp4_gemv_bf16: lib.get_pipeline("nvfp4_gemv_bf16")?,
            nvfp4_linear_bf16: lib.get_pipeline("nvfp4_linear_bf16")?,
            nvfp4_moe_up_relu2_bf16: lib.get_pipeline("nvfp4_moe_up_relu2_bf16")?,
            nvfp4_moe_down_combine_bf16: lib.get_pipeline("nvfp4_moe_down_combine_bf16")?,
            fp8_gemv_bf16: lib.get_pipeline("fp8_gemv_bf16")?,
            fp8_linear_bf16: lib.get_pipeline("fp8_linear_bf16")?,
            fp8_moe_up_relu2_bf16: lib.get_pipeline("fp8_moe_up_relu2_bf16")?,
            fp8_moe_down_combine_bf16: lib.get_pipeline("fp8_moe_down_combine_bf16")?,
            bf16_gemv_bf16: lib.get_pipeline("bf16_gemv_bf16")?,
            bf16_linear_small_m_bf16: lib.get_pipeline("bf16_linear_small_m_bf16")?,
            bf16_linear_gemm_bf16: lib.get_pipeline("bf16_linear_gemm_bf16")?,
            f32_linear_f32: lib.get_pipeline("f32_linear_f32")?,
            mamba_conv1d_silu_bf16: lib.get_pipeline("mamba_conv1d_silu_bf16")?,
            mamba_conv_rollback_bf16: lib.get_pipeline("mamba_conv_rollback_bf16")?,
            mamba_ssm_scan_f32: lib.get_pipeline("mamba_ssm_scan_f32")?,
            mamba_gated_rms_norm_bf16: lib.get_pipeline("mamba_gated_rms_norm_bf16")?,
            nemotron_rmsnorm_bf16: lib.get_pipeline("nemotron_rmsnorm_bf16")?,
            nemotron_layernorm_bf16: lib.get_pipeline("nemotron_layernorm_bf16")?,
            nemotron_layernorm_f32: lib.get_pipeline("nemotron_layernorm_f32")?,
            nemotron_gelu_bf16: lib.get_pipeline("nemotron_gelu_bf16")?,
            nemotron_gelu_f32: lib.get_pipeline("nemotron_gelu_f32")?,
            nemotron_relu2_bf16: lib.get_pipeline("nemotron_relu2_bf16")?,
            nemotron_add_bf16: lib.get_pipeline("nemotron_add_bf16")?,
            nemotron_add_f32: lib.get_pipeline("nemotron_add_f32")?,
            nemotron_scaled_add_f32: lib.get_pipeline("nemotron_scaled_add_f32")?,
            nemotron_scaled_add_bf16: lib.get_pipeline("nemotron_scaled_add_bf16")?,
            nemotron_embedding_lookup_bf16: lib.get_pipeline("nemotron_embedding_lookup_bf16")?,
            nemotron_concat_bf16: lib.get_pipeline("nemotron_concat_bf16")?,
            nemotron_argmax_bf16: lib.get_pipeline("nemotron_argmax_bf16")?,
            nemotron_encoder_attn_bf16: lib.get_pipeline("nemotron_encoder_attn_bf16")?,
            nemotron_encoder_attn_f32: lib.get_pipeline("nemotron_encoder_attn_f32")?,
            nemotron_kv_cache_append_bf16: lib.get_pipeline("nemotron_kv_cache_append_bf16")?,
            nemotron_gqa_causal_decode_bf16: lib.get_pipeline("nemotron_gqa_causal_decode_bf16")?,
            nemotron_gqa_causal_prefill_bf16: lib.get_pipeline("nemotron_gqa_causal_prefill_bf16")?,
            nemotron_moe_gate_f32: lib.get_pipeline("nemotron_moe_gate_f32")?,
            nemotron_conv1d_k3_bf16: lib.get_pipeline("nemotron_conv1d_k3_bf16")?,
            nemotron_conv_transpose1d_f32: lib.get_pipeline("nemotron_conv_transpose1d_f32")?,
        })
    }

    /// Alias for [`NemotronKernels::new`].
    pub fn from_device(device: &Device) -> MetalResult<Self> {
        Self::new(device)
    }

    // -----------------------------------------------------------------------
    // 1. NVFP4 linear & SwitchMoE
    // -----------------------------------------------------------------------

    /// NVFP4 linear projection: `Y[M, N] = BF16(X[M, K] @ W[N, K]^T)`.
    ///
    /// - `x`: BF16 `[M, K]`
    /// - `w`: packed U8 `[N, K / 2]` (low nibble = even column, high nibble = odd)
    /// - `s`: FP8 E4M3 U8 `[N, K / 16]`
    /// - `scale2`: global F32 multiplier
    /// - `y`: BF16 `[M, N]`
    ///
    /// Uses fast SIMD GEMV when `m == 1`, and a `TM=8` tiled GEMM when `m > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        s: &Buffer,
        scale2: f32,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        assert!(k.is_multiple_of(16), "NVFP4 K ({k}) must be a multiple of 16");
        if m == 1 {
            enc.set_pipeline(&self.nvfp4_gemv_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, s, 0);
            enc.set_buffer(3, y, 0);
            set_u32(enc, 4, n);
            set_u32(enc, 5, k);
            set_f32(enc, 6, scale2);
            enc.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.nvfp4_linear_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, s, 0);
            enc.set_buffer(3, y, 0);
            set_u32(enc, 4, m);
            set_u32(enc, 5, n);
            set_u32(enc, 6, k);
            set_f32(enc, 7, scale2);
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(4), (m as usize).div_ceil(8), 1),
                (128, 1, 1),
            );
        }
    }

    /// Stacked NVFP4 MoE up projection with fused ReLU²:
    /// `H[M, top_k, N_inter] = BF16(relu2(X[M, K] @ W_up[e]^T))`.
    ///
    /// - `w_up`: U8 `[E, N_inter, K / 2]`
    /// - `s_up`: FP8 E4M3 U8 `[E, N_inter, K / 16]`
    /// - `s2_up`: F32 `[E]`
    /// - `expert_ids`: U32 `[M, top_k]`
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_up_relu2_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w_up: &Buffer,
        s_up: &Buffer,
        s2_up: &Buffer,
        expert_ids: &Buffer,
        h: &Buffer,
        m: u32,
        e: u32,
        n_inter: u32,
        k: u32,
        top_k: u32,
    ) {
        if m == 0 || e == 0 || n_inter == 0 || k == 0 || top_k == 0 {
            return;
        }
        assert!(k.is_multiple_of(16), "NVFP4 MoE K ({k}) must be a multiple of 16");
        enc.set_pipeline(&self.nvfp4_moe_up_relu2_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w_up, 0);
        enc.set_buffer(2, s_up, 0);
        enc.set_buffer(3, s2_up, 0);
        enc.set_buffer(4, expert_ids, 0);
        enc.set_buffer(5, h, 0);
        set_u32(enc, 6, m);
        set_u32(enc, 7, e);
        set_u32(enc, 8, n_inter);
        set_u32(enc, 9, k);
        set_u32(enc, 10, top_k);
        enc.dispatch_threadgroups(
            ((n_inter as usize).div_ceil(4), (m * top_k) as usize, 1),
            (128, 1, 1),
        );
    }

    /// Stacked NVFP4 MoE down projection with FP32 weighted sum across `top_k`:
    /// `Y[M, K_out] = BF16(sum_slot expert_weights[m, slot] * (H[m, slot] @ W_dn[e]^T))`.
    ///
    /// - `w_dn`: U8 `[E, K_out, N_inter / 2]`
    /// - `s_dn`: FP8 E4M3 U8 `[E, K_out, N_inter / 16]`
    /// - `s2_dn`: F32 `[E]`
    /// - `h`: BF16 `[M, top_k, N_inter]`
    /// - `expert_ids`: U32 `[M, top_k]`
    /// - `expert_weights`: F32 `[M, top_k]`
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_down_combine_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        w_dn: &Buffer,
        s_dn: &Buffer,
        s2_dn: &Buffer,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        y: &Buffer,
        m: u32,
        e: u32,
        k_out: u32,
        n_inter: u32,
        top_k: u32,
    ) {
        if m == 0 || e == 0 || k_out == 0 || n_inter == 0 || top_k == 0 {
            return;
        }
        assert!(
            n_inter.is_multiple_of(16),
            "NVFP4 MoE N_inter ({n_inter}) must be a multiple of 16"
        );
        enc.set_pipeline(&self.nvfp4_moe_down_combine_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, w_dn, 0);
        enc.set_buffer(2, s_dn, 0);
        enc.set_buffer(3, s2_dn, 0);
        enc.set_buffer(4, expert_ids, 0);
        enc.set_buffer(5, expert_weights, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, m);
        set_u32(enc, 8, e);
        set_u32(enc, 9, k_out);
        set_u32(enc, 10, n_inter);
        set_u32(enc, 11, top_k);
        enc.dispatch_threadgroups(
            ((k_out as usize).div_ceil(4), m as usize, 1),
            (128, 1, 1),
        );
    }

    // -----------------------------------------------------------------------
    // 2. ModelOpt FP8 E4M3 linear & SwitchMoE
    // -----------------------------------------------------------------------

    /// ModelOpt FP8 E4M3 linear with GPU `scale` buffer (`[1]` or per-row `[N]`)
    /// and optional BF16 bias `[N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        scale: &Buffer,
        per_row_scale: bool,
        bias: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let mode = u32::from(per_row_scale);
        self.encode_fp8_linear(enc, x, w, scale, 0.0, mode, bias, y, m, n, k);
    }

    /// ModelOpt FP8 E4M3 linear with an immediate host `f32` scalar scale and
    /// optional BF16 bias `[N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_linear_scalar_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        scalar_scale: f32,
        bias: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        self.encode_fp8_linear(enc, x, w, x, scalar_scale, 2, bias, y, m, n, k);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fp8_linear(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        scale_buf: &Buffer,
        scalar_scale: f32,
        scale_mode: u32,
        bias: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(y);
        if m == 1 {
            enc.set_pipeline(&self.fp8_gemv_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scale_buf, 0);
            enc.set_buffer(3, bias_buf, 0);
            enc.set_buffer(4, y, 0);
            set_u32(enc, 5, n);
            set_u32(enc, 6, k);
            set_u32(enc, 7, has_bias);
            set_f32(enc, 8, scalar_scale);
            set_u32(enc, 9, scale_mode);
            enc.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1));
        } else {
            enc.set_pipeline(&self.fp8_linear_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scale_buf, 0);
            enc.set_buffer(3, bias_buf, 0);
            enc.set_buffer(4, y, 0);
            set_u32(enc, 5, m);
            set_u32(enc, 6, n);
            set_u32(enc, 7, k);
            set_u32(enc, 8, has_bias);
            set_f32(enc, 9, scalar_scale);
            set_u32(enc, 10, scale_mode);
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(4), (m as usize).div_ceil(8), 1),
                (128, 1, 1),
            );
        }
    }

    /// Stacked FP8 E4M3 MoE up projection with fused ReLU² (for MTP layer 1 MoE).
    ///
    /// - `w_up`: U8 `[E, N_inter, K]`
    /// - `s_up`: F32 `[E]` (`per_row_scale = false`) or `[E, N_inter]` (`true`)
    /// - `bias_up`: optional BF16 `[E, N_inter]`
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_moe_up_relu2_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w_up: &Buffer,
        s_up: &Buffer,
        per_row_scale: bool,
        bias_up: Option<&Buffer>,
        expert_ids: &Buffer,
        h: &Buffer,
        m: u32,
        e: u32,
        n_inter: u32,
        k: u32,
        top_k: u32,
    ) {
        if m == 0 || e == 0 || n_inter == 0 || k == 0 || top_k == 0 {
            return;
        }
        let has_bias = u32::from(bias_up.is_some());
        let bias_buf = bias_up.unwrap_or(h);
        enc.set_pipeline(&self.fp8_moe_up_relu2_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w_up, 0);
        enc.set_buffer(2, s_up, 0);
        enc.set_buffer(3, bias_buf, 0);
        enc.set_buffer(4, expert_ids, 0);
        enc.set_buffer(5, h, 0);
        set_u32(enc, 6, m);
        set_u32(enc, 7, e);
        set_u32(enc, 8, n_inter);
        set_u32(enc, 9, k);
        set_u32(enc, 10, top_k);
        set_u32(enc, 11, u32::from(per_row_scale));
        set_u32(enc, 12, has_bias);
        enc.dispatch_threadgroups(
            ((n_inter as usize).div_ceil(4), (m * top_k) as usize, 1),
            (128, 1, 1),
        );
    }

    /// Stacked FP8 E4M3 MoE down projection with FP32 weighted combine.
    ///
    /// - `w_dn`: U8 `[E, K_out, N_inter]`
    /// - `s_dn`: F32 `[E]` (`per_row_scale = false`) or `[E, K_out]` (`true`)
    /// - `bias_dn`: optional BF16 `[E, K_out]`
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_moe_down_combine_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        w_dn: &Buffer,
        s_dn: &Buffer,
        per_row_scale: bool,
        bias_dn: Option<&Buffer>,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        y: &Buffer,
        m: u32,
        e: u32,
        k_out: u32,
        n_inter: u32,
        top_k: u32,
    ) {
        if m == 0 || e == 0 || k_out == 0 || n_inter == 0 || top_k == 0 {
            return;
        }
        let has_bias = u32::from(bias_dn.is_some());
        let bias_buf = bias_dn.unwrap_or(y);
        enc.set_pipeline(&self.fp8_moe_down_combine_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, w_dn, 0);
        enc.set_buffer(2, s_dn, 0);
        enc.set_buffer(3, bias_buf, 0);
        enc.set_buffer(4, expert_ids, 0);
        enc.set_buffer(5, expert_weights, 0);
        enc.set_buffer(6, y, 0);
        set_u32(enc, 7, m);
        set_u32(enc, 8, e);
        set_u32(enc, 9, k_out);
        set_u32(enc, 10, n_inter);
        set_u32(enc, 11, top_k);
        set_u32(enc, 12, u32::from(per_row_scale));
        set_u32(enc, 13, has_bias);
        enc.dispatch_threadgroups(
            ((k_out as usize).div_ceil(4), m as usize, 1),
            (128, 1, 1),
        );
    }

    // -----------------------------------------------------------------------
    // 3. Dense BF16 & F32 linear
    // -----------------------------------------------------------------------

    /// Dense BF16 linear with optional BF16 bias: `Y[M, N] = BF16(X[M, K] @ W[N, K]^T + bias[N])`.
    ///
    /// Dispatches vectorized GEMV for `m == 1`, `TM=8` register GEMV for `2..=8`,
    /// and 32x32x64 `simdgroup_matrix<bfloat, 8, 8>` MMA for `m > 8`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_linear_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(y);
        if m == 1 {
            enc.set_pipeline(&self.bf16_gemv_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, bias_buf, 0);
            enc.set_buffer(3, y, 0);
            set_u32(enc, 4, n);
            set_u32(enc, 5, k);
            set_u32(enc, 6, has_bias);
            enc.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1));
        } else if m <= 8 {
            enc.set_pipeline(&self.bf16_linear_small_m_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, bias_buf, 0);
            enc.set_buffer(3, y, 0);
            set_u32(enc, 4, m);
            set_u32(enc, 5, n);
            set_u32(enc, 6, k);
            set_u32(enc, 7, has_bias);
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(4), (m as usize).div_ceil(8), 1),
                (128, 1, 1),
            );
        } else {
            enc.set_pipeline(&self.bf16_linear_gemm_bf16);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, bias_buf, 0);
            enc.set_buffer(3, y, 0);
            set_u32(enc, 4, m);
            set_u32(enc, 5, n);
            set_u32(enc, 6, k);
            set_u32(enc, 7, has_bias);
            enc.dispatch_threadgroups(
                ((n as usize).div_ceil(32), (m as usize).div_ceil(32), 1),
                (128, 1, 1),
            );
        }
    }

    /// Dense FP32 linear with optional FP32 bias: `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_linear_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(y);
        enc.set_pipeline(&self.f32_linear_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, bias_buf, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, m);
        set_u32(enc, 5, n);
        set_u32(enc, 6, k);
        set_u32(enc, 7, has_bias);
        enc.dispatch_threadgroups(
            ((n as usize).div_ceil(4), (m as usize).div_ceil(8), 1),
            (128, 1, 1),
        );
    }

    // -----------------------------------------------------------------------
    // 4. Mamba-2 SSM kernels
    // -----------------------------------------------------------------------

    /// Causal depthwise Conv1d + SiLU with optional history save for MTP rollback.
    ///
    /// - `input`: BF16 `[T, in_stride]`; reads columns `in_offset .. in_offset + conv_dim`
    ///   (e.g. `in_proj_out [T, 10304]` with `in_stride=10304, in_offset=4096`, or
    ///   split `conv_in [T, 6144]` with `in_stride=6144, in_offset=0`).
    /// - `conv_state_in` / `conv_state_out`: BF16 `[k_conv - 1, conv_dim]` (safe to alias).
    /// - `weight`: BF16 `[conv_dim, k_conv]`.
    /// - `bias`: optional BF16 `[conv_dim]`.
    /// - `conv_out`: BF16 `[T, conv_dim]`.
    /// - `conv_history`: optional BF16 `[k_conv - 1 + T, conv_dim]` for MTP rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_conv1d_silu_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        input: &Buffer,
        conv_state_in: &Buffer,
        weight: &Buffer,
        bias: Option<&Buffer>,
        conv_out: &Buffer,
        conv_state_out: &Buffer,
        conv_history: Option<&Buffer>,
        t: u32,
        conv_dim: u32,
        k_conv: u32,
        in_stride: u32,
        in_offset: u32,
    ) {
        if conv_dim == 0 {
            return;
        }
        assert!(
            (1..=MAX_MAMBA_CONV_KERNEL).contains(&k_conv),
            "k_conv ({k_conv}) must be in 1..={MAX_MAMBA_CONV_KERNEL}"
        );
        assert!(
            in_offset + conv_dim <= in_stride,
            "in_offset ({in_offset}) + conv_dim ({conv_dim}) exceeds in_stride ({in_stride})"
        );
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(conv_out);
        let save_history = u32::from(conv_history.is_some());
        let hist_buf = conv_history.unwrap_or(conv_state_out);
        enc.set_pipeline(&self.mamba_conv1d_silu_bf16);
        enc.set_buffer(0, input, 0);
        enc.set_buffer(1, conv_state_in, 0);
        enc.set_buffer(2, weight, 0);
        enc.set_buffer(3, bias_buf, 0);
        enc.set_buffer(4, conv_out, 0);
        enc.set_buffer(5, conv_state_out, 0);
        enc.set_buffer(6, hist_buf, 0);
        set_u32(enc, 7, t);
        set_u32(enc, 8, conv_dim);
        set_u32(enc, 9, k_conv);
        set_u32(enc, 10, in_stride);
        set_u32(enc, 11, in_offset);
        set_u32(enc, 12, has_bias);
        set_u32(enc, 13, save_history);
        enc.dispatch_threadgroups(((conv_dim as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Rolls back Mamba conv state on GPU: copies `conv_history[keep .. keep + state_len]`
    /// into `conv_state_out[0 .. state_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_conv_rollback_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        conv_history: &Buffer,
        conv_state_out: &Buffer,
        keep: u32,
        state_len: u32,
        conv_dim: u32,
    ) {
        let total = (state_len as usize) * (conv_dim as usize);
        if total == 0 {
            return;
        }
        enc.set_pipeline(&self.mamba_conv_rollback_bf16);
        enc.set_buffer(0, conv_history, 0);
        enc.set_buffer(1, conv_state_out, 0);
        set_u32(enc, 2, keep);
        set_u32(enc, 3, state_len);
        set_u32(enc, 4, conv_dim);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Exact FP32 Mamba-2 recurrent scan matching `mlx_audio/lm/models/ssm.py`.
    /// Safe to alias `state_out == state_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_ssm_scan_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x_buf: &Buffer,
        b_buf: &Buffer,
        c_buf: &Buffer,
        dt_buf: &Buffer,
        a_log: &Buffer,
        d_skip: &Buffer,
        dt_bias: &Buffer,
        state_in: Option<&Buffer>,
        y_out: &Buffer,
        state_out: &Buffer,
        params: MambaScanParams,
    ) {
        if params.h == 0 || params.dh == 0 {
            return;
        }
        assert!(params.ng > 0 && params.h.is_multiple_of(params.ng));
        assert!(
            params.ds > 0 && params.ds.is_multiple_of(32) && params.ds <= MAX_MAMBA_STATE_DIM,
            "Mamba Ds ({}) must be a multiple of 32 and <= {MAX_MAMBA_STATE_DIM}",
            params.ds
        );
        let mut p = params;
        p.has_state_in = u32::from(state_in.is_some());
        let st_in = state_in.unwrap_or(state_out);
        enc.set_pipeline(&self.mamba_ssm_scan_f32);
        enc.set_buffer(0, x_buf, 0);
        enc.set_buffer(1, b_buf, 0);
        enc.set_buffer(2, c_buf, 0);
        enc.set_buffer(3, dt_buf, 0);
        enc.set_buffer(4, a_log, 0);
        enc.set_buffer(5, d_skip, 0);
        enc.set_buffer(6, dt_bias, 0);
        enc.set_buffer(7, st_in, 0);
        enc.set_buffer(8, y_out, 0);
        enc.set_buffer(9, state_out, 0);
        enc.set_bytes(10, bytes_of(&p));
        enc.dispatch_threadgroups(
            (1, (p.dh as usize).div_ceil(8), p.h as usize),
            (32, 8, 1),
        );
    }

    /// Convenience wrapper for [`Self::mamba_ssm_scan_f32`] reading directly from
    /// packed `conv_out [T, H*Dh + 2*Ng*Ds]` and `in_proj_out [T, H*Dh + conv_dim + H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_ssm_scan_packed_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        conv_out: &Buffer,
        in_proj_out: &Buffer,
        a_log: &Buffer,
        d_skip: &Buffer,
        dt_bias: &Buffer,
        state_in: Option<&Buffer>,
        y_out: &Buffer,
        state_out: &Buffer,
        t: u32,
        h: u32,
        dh: u32,
        ng: u32,
        ds: u32,
        time_step_min: f32,
        time_step_max: f32,
    ) {
        let inter_dim = h * dh;
        let bc_dim = ng * ds;
        let conv_dim = inter_dim + 2 * bc_dim;
        let in_proj_dim = inter_dim + conv_dim + h;
        let params = MambaScanParams {
            t,
            h,
            dh,
            ng,
            ds,
            x_stride: conv_dim,
            x_offset: 0,
            b_stride: conv_dim,
            b_offset: inter_dim,
            c_stride: conv_dim,
            c_offset: inter_dim + bc_dim,
            dt_stride: in_proj_dim,
            dt_offset: inter_dim + conv_dim,
            has_state_in: u32::from(state_in.is_some()),
            time_step_min,
            time_step_max,
        };
        self.mamba_ssm_scan_f32(
            enc, conv_out, conv_out, conv_out, in_proj_out,
            a_log, d_skip, dt_bias, state_in, y_out, state_out, params,
        );
    }

    /// Convenience wrapper for [`Self::mamba_ssm_scan_f32`] with separate contiguous
    /// `x [T, H*Dh]`, `B [T, Ng*Ds]`, `C [T, Ng*Ds]`, and `dt [T, H]` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_ssm_scan_split_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        b: &Buffer,
        c: &Buffer,
        dt: &Buffer,
        a_log: &Buffer,
        d_skip: &Buffer,
        dt_bias: &Buffer,
        state_in: Option<&Buffer>,
        y_out: &Buffer,
        state_out: &Buffer,
        t: u32,
        h: u32,
        dh: u32,
        ng: u32,
        ds: u32,
        time_step_min: f32,
        time_step_max: f32,
    ) {
        let params = MambaScanParams {
            t,
            h,
            dh,
            ng,
            ds,
            x_stride: h * dh,
            x_offset: 0,
            b_stride: ng * ds,
            b_offset: 0,
            c_stride: ng * ds,
            c_offset: 0,
            dt_stride: h,
            dt_offset: 0,
            has_state_in: u32::from(state_in.is_some()),
            time_step_min,
            time_step_max,
        };
        self.mamba_ssm_scan_f32(
            enc, x, b, c, dt, a_log, d_skip, dt_bias, state_in, y_out, state_out, params,
        );
    }

    /// Exact NeMo `GatedRMSNorm`: `RMSNorm_grouped(x_f32 * silu(gate_f32)) * weight_bf16`.
    /// Safe to read `gate` directly from `in_proj_out [T, 10304]` with
    /// `gate_stride = 10304, gate_offset = 0`, and safe to alias `y == x`.
    #[allow(clippy::too_many_arguments)]
    pub fn mamba_gated_rms_norm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        gate: &Buffer,
        weight: &Buffer,
        y: &Buffer,
        t: u32,
        width: u32,
        group_size: u32,
        gate_stride: u32,
        gate_offset: u32,
        eps: f32,
    ) {
        if t == 0 || width == 0 {
            return;
        }
        assert!(
            group_size > 0 && width.is_multiple_of(group_size),
            "width ({width}) must be a multiple of group_size ({group_size})"
        );
        let num_groups = width / group_size;
        enc.set_pipeline(&self.mamba_gated_rms_norm_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, gate, 0);
        enc.set_buffer(2, weight, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, width);
        set_u32(enc, 6, group_size);
        set_u32(enc, 7, gate_stride);
        set_u32(enc, 8, gate_offset);
        set_f32(enc, 9, eps);
        enc.dispatch_threadgroups((num_groups as usize, t as usize, 1), (256, 1, 1));
    }

    // -----------------------------------------------------------------------
    // 5. Norms, elementwise ops, embedding, concat, argmax
    // -----------------------------------------------------------------------

    /// RMSNorm over `x: BF16 [M, D]` with weight `[D]`. Safe to alias `y == x`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        m: u32,
        d: u32,
        eps: f32,
    ) {
        if m == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_rmsnorm_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, m);
        set_u32(enc, 4, d);
        set_f32(enc, 5, eps);
        enc.dispatch_threadgroups((m as usize, 1, 1), (256, 1, 1));
    }

    /// LayerNorm over `x: BF16 [M, D]` with weight `[D]` and optional bias `[D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        b: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        d: u32,
        eps: f32,
    ) {
        if m == 0 || d == 0 {
            return;
        }
        let has_bias = u32::from(b.is_some());
        let b_buf = b.unwrap_or(w);
        enc.set_pipeline(&self.nemotron_layernorm_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, b_buf, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, m);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        set_u32(enc, 7, has_bias);
        enc.dispatch_threadgroups((m as usize, 1, 1), (256, 1, 1));
    }

    /// LayerNorm over `x: F32 [M, D]` with weight `[D]` and optional bias `[D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        b: Option<&Buffer>,
        y: &Buffer,
        m: u32,
        d: u32,
        eps: f32,
    ) {
        if m == 0 || d == 0 {
            return;
        }
        let has_bias = u32::from(b.is_some());
        let b_buf = b.unwrap_or(w);
        enc.set_pipeline(&self.nemotron_layernorm_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, b_buf, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, m);
        set_u32(enc, 5, d);
        set_f32(enc, 6, eps);
        set_u32(enc, 7, has_bias);
        enc.dispatch_threadgroups((m as usize, 1, 1), (256, 1, 1));
    }

    /// Exact erf GELU over BF16 buffer (`count` elements). Safe in-place.
    pub fn gelu_bf16(&self, enc: &mut ComputeEncoder<'_>, x: &Buffer, y: &Buffer, count: u32) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_gelu_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Exact erf GELU over FP32 buffer (`count` elements). Safe in-place.
    pub fn gelu_f32(&self, enc: &mut ComputeEncoder<'_>, x: &Buffer, y: &Buffer, count: u32) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_gelu_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// ReLU² (`max(0, x)^2`) over BF16 buffer (`count` elements). Safe in-place.
    pub fn relu2_bf16(&self, enc: &mut ComputeEncoder<'_>, x: &Buffer, y: &Buffer, count: u32) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_relu2_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Elementwise BF16 add: `y = a + b`. Safe in-place (`y == a`).
    pub fn add_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        a: &Buffer,
        b: &Buffer,
        y: &Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_add_bf16);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Elementwise FP32 add: `y = a + b`. Safe in-place (`y == a`).
    pub fn add_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        a: &Buffer,
        b: &Buffer,
        y: &Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_add_f32);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, y, 0);
        set_u32(enc, 3, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Elementwise FP32 scaled add: `y = a + scale * b`. Safe in-place (`y == a`).
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_add_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        a: &Buffer,
        b: &Buffer,
        y: &Buffer,
        scale: f32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_scaled_add_f32);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, y, 0);
        set_f32(enc, 3, scale);
        set_u32(enc, 4, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Elementwise BF16 scaled add: `y = BF16(a + scale * b)`. Safe in-place (`y == a`).
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_add_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        a: &Buffer,
        b: &Buffer,
        y: &Buffer,
        scale: f32,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_scaled_add_bf16);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, y, 0);
        set_f32(enc, 3, scale);
        set_u32(enc, 4, count);
        enc.dispatch_threadgroups(((count as usize).div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Embedding table gather: `out[t, :] = table[ids[t], :]` (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_lookup_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        table: &Buffer,
        ids: &Buffer,
        out: &Buffer,
        t: u32,
        vocab_size: u32,
        d: u32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_embedding_lookup_bf16);
        enc.set_buffer(0, table, 0);
        enc.set_buffer(1, ids, 0);
        enc.set_buffer(2, out, 0);
        set_u32(enc, 3, t);
        set_u32(enc, 4, vocab_size);
        set_u32(enc, 5, d);
        enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
    }

    /// Row-wise BF16 concatenation: `out[m] = [a[m, :da], b[m, :db]]`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
        m: u32,
        da: u32,
        db: u32,
    ) {
        let total = (m as usize) * ((da + db) as usize);
        if total == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_concat_bf16);
        enc.set_buffer(0, a, 0);
        enc.set_buffer(1, b, 0);
        enc.set_buffer(2, out, 0);
        set_u32(enc, 3, m);
        set_u32(enc, 4, da);
        set_u32(enc, 5, db);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Greedy argmax over BF16 logits `[M, V]` -> U32 `[M]` (lowest index wins ties).
    pub fn argmax_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        logits: &Buffer,
        out_ids: &Buffer,
        m: u32,
        v: u32,
    ) {
        if m == 0 || v == 0 {
            return;
        }
        enc.set_pipeline(&self.nemotron_argmax_bf16);
        enc.set_buffer(0, logits, 0);
        enc.set_buffer(1, out_ids, 0);
        set_u32(enc, 2, m);
        set_u32(enc, 3, v);
        enc.dispatch_threadgroups((m as usize, 1, 1), (256, 1, 1));
    }

    // -----------------------------------------------------------------------
    // 6. Bidirectional encoder attention, causal GQA, MoE gate, convolutions
    // -----------------------------------------------------------------------

    /// Bidirectional multi-head self-attention (BF16) with optional QK-LayerNorm
    /// and partial NeoX half-split RoPE (`traditional=False`).
    ///
    /// - `qkv`: BF16 `[T, 3, H, HD]`
    /// - `out`: BF16 `[T, H * HD]`
    /// - `valid_len`: attends only to keys `< valid_len` (`0` means all `T` frames)
    /// - `rotary_dim`: number of rotated dims per head (`0` disables RoPE)
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_attn_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        qkv: &Buffer,
        qk_norm: Option<QkNormBuffers<'_>>,
        out: &Buffer,
        t: u32,
        h: u32,
        hd: u32,
        valid_len: u32,
        rotary_dim: u32,
        rope_base: f32,
    ) {
        if t == 0 || h == 0 || hd == 0 {
            return;
        }
        assert!(hd <= MAX_HEAD_DIM, "encoder head_dim ({hd}) must be <= {MAX_HEAD_DIM}");
        let (qw, qb, kw, kb, has_qk_norm, norm_eps) = match qk_norm {
            Some(n) => (n.q_weight, n.q_bias, n.k_weight, n.k_bias, 1u32, n.eps),
            None => (qkv, qkv, qkv, qkv, 0u32, 0.0),
        };
        let params = EncoderAttnParams {
            t,
            h,
            hd,
            valid_len,
            has_qk_norm,
            rotary_dim,
            rope_base,
            norm_eps,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        enc.set_pipeline(&self.nemotron_encoder_attn_bf16);
        enc.set_buffer(0, qkv, 0);
        enc.set_buffer(1, qw, 0);
        enc.set_buffer(2, qb, 0);
        enc.set_buffer(3, kw, 0);
        enc.set_buffer(4, kb, 0);
        enc.set_buffer(5, out, 0);
        enc.set_bytes(6, bytes_of(&params));
        enc.dispatch_threadgroups(((t as usize).div_ceil(8), h as usize, 1), (256, 1, 1));
    }

    /// Bidirectional multi-head self-attention (FP32) with optional QK-LayerNorm
    /// and partial NeoX half-split RoPE (`traditional=False`).
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_attn_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        qkv: &Buffer,
        qk_norm: Option<QkNormBuffers<'_>>,
        out: &Buffer,
        t: u32,
        h: u32,
        hd: u32,
        valid_len: u32,
        rotary_dim: u32,
        rope_base: f32,
    ) {
        if t == 0 || h == 0 || hd == 0 {
            return;
        }
        assert!(hd <= MAX_HEAD_DIM, "encoder head_dim ({hd}) must be <= {MAX_HEAD_DIM}");
        let (qw, qb, kw, kb, has_qk_norm, norm_eps) = match qk_norm {
            Some(n) => (n.q_weight, n.q_bias, n.k_weight, n.k_bias, 1u32, n.eps),
            None => (qkv, qkv, qkv, qkv, 0u32, 0.0),
        };
        let params = EncoderAttnParams {
            t,
            h,
            hd,
            valid_len,
            has_qk_norm,
            rotary_dim,
            rope_base,
            norm_eps,
            scale: 1.0 / (hd as f32).sqrt(),
        };
        enc.set_pipeline(&self.nemotron_encoder_attn_f32);
        enc.set_buffer(0, qkv, 0);
        enc.set_buffer(1, qw, 0);
        enc.set_buffer(2, qb, 0);
        enc.set_buffer(3, kw, 0);
        enc.set_buffer(4, kb, 0);
        enc.set_buffer(5, out, 0);
        enc.set_bytes(6, bytes_of(&params));
        enc.dispatch_threadgroups(((t as usize).div_ceil(8), h as usize, 1), (256, 1, 1));
    }

    /// Appends `k_new/v_new [T, n_kv_heads, HD]` into `k_cache/v_cache [max_seq, n_kv_heads, HD]`
    /// at positions `offset .. offset + T`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_append_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        k_new: &Buffer,
        v_new: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        t: u32,
        n_kv_heads: u32,
        hd: u32,
        offset: u32,
        max_seq: u32,
    ) {
        let total = (t as usize) * (n_kv_heads as usize) * (hd as usize);
        if total == 0 {
            return;
        }
        assert!(
            offset + t <= max_seq,
            "KV write range {offset}..{} exceeds max_seq {max_seq}",
            offset + t
        );
        enc.set_pipeline(&self.nemotron_kv_cache_append_bf16);
        enc.set_buffer(0, k_new, 0);
        enc.set_buffer(1, v_new, 0);
        enc.set_buffer(2, k_cache, 0);
        enc.set_buffer(3, v_cache, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, n_kv_heads);
        set_u32(enc, 6, hd);
        set_u32(enc, 7, offset);
        set_u32(enc, 8, max_seq);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Causal GQA (e.g. 32 Q heads / 2 KV heads, `head_dim <= 128`, no RoPE).
    ///
    /// First appends `k_new/v_new` into `k_cache/v_cache` at `offset..offset+T`,
    /// issues a buffer memory barrier, then computes causal SDPA using the
    /// multi-simdgroup decode kernel (`T <= 8`) or tiled prefill kernel (`T > 8`).
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_causal_attn_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        k_new: &Buffer,
        v_new: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &Buffer,
        t: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        offset: u32,
        max_seq: u32,
    ) {
        if t == 0 || n_q_heads == 0 || hd == 0 {
            return;
        }
        assert!(n_kv_heads > 0 && n_q_heads.is_multiple_of(n_kv_heads));
        assert!(hd <= MAX_HEAD_DIM, "GQA head_dim ({hd}) must be <= {MAX_HEAD_DIM}");
        assert!(
            offset + t <= max_seq,
            "GQA range {offset}..{} exceeds max_seq {max_seq}",
            offset + t
        );
        self.kv_cache_append_bf16(enc, k_new, v_new, k_cache, v_cache, t, n_kv_heads, hd, offset, max_seq);
        enc.memory_barrier_buffers();

        let scale = 1.0 / (hd as f32).sqrt();
        if t <= 8 {
            enc.set_pipeline(&self.nemotron_gqa_causal_decode_bf16);
            enc.set_buffer(0, q, 0);
            enc.set_buffer(1, k_cache, 0);
            enc.set_buffer(2, v_cache, 0);
            enc.set_buffer(3, out, 0);
            set_u32(enc, 4, t);
            set_u32(enc, 5, n_q_heads);
            set_u32(enc, 6, n_kv_heads);
            set_u32(enc, 7, hd);
            set_u32(enc, 8, offset);
            set_u32(enc, 9, max_seq);
            set_f32(enc, 10, scale);
            enc.dispatch_threadgroups((t as usize, n_q_heads as usize, 1), (256, 1, 1));
        } else {
            enc.set_pipeline(&self.nemotron_gqa_causal_prefill_bf16);
            enc.set_buffer(0, q, 0);
            enc.set_buffer(1, k_cache, 0);
            enc.set_buffer(2, v_cache, 0);
            enc.set_buffer(3, out, 0);
            set_u32(enc, 4, t);
            set_u32(enc, 5, n_q_heads);
            set_u32(enc, 6, n_kv_heads);
            set_u32(enc, 7, hd);
            set_u32(enc, 8, offset);
            set_u32(enc, 9, max_seq);
            set_f32(enc, 10, scale);
            enc.dispatch_threadgroups(
                ((t as usize).div_ceil(8), n_q_heads as usize, 1),
                (256, 1, 1),
            );
        }
    }

    /// Nemotron-H MoE router: FP32 sigmoid scores, `+ bias` selection of `top_k`,
    /// normalized original sigmoid weights `* routed_scaling_factor`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w_gate: &Buffer,
        bias: &Buffer,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        m: u32,
        e: u32,
        k: u32,
        top_k: u32,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
    ) {
        if m == 0 || e == 0 || k == 0 || top_k == 0 {
            return;
        }
        assert!(e <= MAX_MOE_EXPERTS, "E ({e}) must be <= {MAX_MOE_EXPERTS}");
        assert!(top_k <= MAX_MOE_TOP_K && top_k <= e);
        enc.set_pipeline(&self.nemotron_moe_gate_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w_gate, 0);
        enc.set_buffer(2, bias, 0);
        enc.set_buffer(3, expert_ids, 0);
        enc.set_buffer(4, expert_weights, 0);
        set_u32(enc, 5, m);
        set_u32(enc, 6, e);
        set_u32(enc, 7, k);
        set_u32(enc, 8, top_k);
        set_f32(enc, 9, routed_scaling_factor);
        set_u32(enc, 10, u32::from(norm_topk_prob));
        enc.dispatch_threadgroups((m as usize, 1, 1), (256, 1, 1));
    }

    /// `Conv1d(in_c, out_c, k=3, pad=1)` in BF16 (e.g. Sortformer `subpixel_upsample`).
    ///
    /// - `x`: BF16 `[T, in_c]`
    /// - `w`: PyTorch layout BF16 `[out_c, in_c, 3]`
    /// - `bias`: optional BF16 `[out_c]`
    /// - `y`: BF16 `[T, out_c]`
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_k3_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: Option<&Buffer>,
        y: &Buffer,
        t: u32,
        in_c: u32,
        out_c: u32,
    ) {
        if t == 0 || in_c == 0 || out_c == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(y);
        enc.set_pipeline(&self.nemotron_conv1d_k3_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, bias_buf, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, in_c);
        set_u32(enc, 6, out_c);
        set_u32(enc, 7, has_bias);
        enc.dispatch_threadgroups(
            ((out_c as usize).div_ceil(4), (t as usize).div_ceil(4), 1),
            (128, 1, 1),
        );
    }

    /// `ConvTranspose1d(in_c, out_c, k=factor, stride=factor)` in FP32 (CTC upsampling).
    ///
    /// - `x`: FP32 `[T, in_c]`
    /// - `w`: PyTorch layout FP32 `[in_c, out_c, factor]`
    /// - `bias`: optional FP32 `[out_c]`
    /// - `y`: FP32 `[T * factor, out_c]`
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d_f32(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: Option<&Buffer>,
        y: &Buffer,
        t: u32,
        in_c: u32,
        out_c: u32,
        factor: u32,
    ) {
        if t == 0 || in_c == 0 || out_c == 0 || factor == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        let bias_buf = bias.unwrap_or(y);
        enc.set_pipeline(&self.nemotron_conv_transpose1d_f32);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, bias_buf, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, t);
        set_u32(enc, 5, in_c);
        set_u32(enc, 6, out_c);
        set_u32(enc, 7, factor);
        set_u32(enc, 8, has_bias);
        enc.dispatch_threadgroups(
            ((out_c as usize).div_ceil(4), (t * factor) as usize, 1),
            (128, 1, 1),
        );
    }
}

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, bytes_of(&value));
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, bytes_of(&value));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_source_defines_all_entry_points() {
        let kernels = [
            "nvfp4_gemv_bf16",
            "nvfp4_linear_bf16",
            "nvfp4_moe_up_relu2_bf16",
            "nvfp4_moe_down_combine_bf16",
            "fp8_gemv_bf16",
            "fp8_linear_bf16",
            "fp8_moe_up_relu2_bf16",
            "fp8_moe_down_combine_bf16",
            "bf16_gemv_bf16",
            "bf16_linear_small_m_bf16",
            "bf16_linear_gemm_bf16",
            "f32_linear_f32",
            "mamba_conv1d_silu_bf16",
            "mamba_conv_rollback_bf16",
            "mamba_ssm_scan_f32",
            "mamba_gated_rms_norm_bf16",
            "nemotron_rmsnorm_bf16",
            "nemotron_layernorm_bf16",
            "nemotron_layernorm_f32",
            "nemotron_gelu_bf16",
            "nemotron_gelu_f32",
            "nemotron_relu2_bf16",
            "nemotron_add_bf16",
            "nemotron_add_f32",
            "nemotron_scaled_add_f32",
            "nemotron_scaled_add_bf16",
            "nemotron_embedding_lookup_bf16",
            "nemotron_concat_bf16",
            "nemotron_argmax_bf16",
            "nemotron_encoder_attn_bf16",
            "nemotron_encoder_attn_f32",
            "nemotron_kv_cache_append_bf16",
            "nemotron_gqa_causal_decode_bf16",
            "nemotron_gqa_causal_prefill_bf16",
            "nemotron_moe_gate_f32",
            "nemotron_conv1d_k3_bf16",
            "nemotron_conv_transpose1d_f32",
        ];
        for name in kernels {
            let needle = format!("kernel void {name}(");
            assert!(
                NEMOTRON_METAL_SRC.contains(&needle),
                "missing kernel definition: {name}"
            );
        }
    }

    #[test]
    fn param_struct_sizes_match_msl() {
        assert_eq!(std::mem::size_of::<MambaScanParams>(), 64);
        assert_eq!(std::mem::size_of::<EncoderAttnParams>(), 36);
    }

    #[test]
    fn fp4_and_fp8_decode_exact() {
        let expected_fp4 = [
            0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (i, &exp) in expected_fp4.iter().enumerate() {
            let got = fp4_e2m1_to_f32(i as u8);
            assert_eq!(got.to_bits(), exp.to_bits(), "fp4 nibble {i}");
        }
        assert_eq!(fp8_e4m3_to_f32(0x00).to_bits(), 0.0_f32.to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
    }
}
