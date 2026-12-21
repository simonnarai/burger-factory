//! DeepSeek-V4.1-Flash vision tower (`ViT + 2D RoPE + 3x3 pixel-shuffle Aligner`)
//! implemented with native Metal kernels and host-side weight loading.

use anyhow::{Context, Result, anyhow, bail};
use bf_cache::{FeatureDtype, VisionFeature, VisionFeatureCache};
use bf_metal::{Buffer, CommandQueue, ComputeEncoder, ComputePipeline, Device, ResidencySet};
use bf_weights::SafetensorsStore;
use half::bf16;

use super::config::DeepSeekV41VisionConfig;

/// Standalone MSL source for the vision tower kernels.
pub const VISION_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/vision.metal");

const VISION_NORM_EPS: f32 = 1e-6;

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, &value.to_le_bytes());
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, &value.to_le_bytes());
}

fn alloc_bf16(device: &Device, elements: usize) -> Result<Buffer> {
    let bytes = elements
        .checked_mul(2)
        .ok_or_else(|| anyhow!("vision buffer size overflow"))?;
    Ok(device.new_buffer(bytes.max(2))?)
}

/// Exact `get_vision_cos_sin(n_h, n_w, dim, theta)` matching oMLX
/// `vision.py`. `dim` is `head_dim / 2` (32 for DeepSeek-V4.1 vision).
///
/// Returns row-major `(cos, sin)` each `[n_h * n_w, dim]` in FP32.
pub fn get_vision_cos_sin(
    n_h: usize,
    n_w: usize,
    dim: usize,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| (1.0f64 / theta.powf(i as f64 / dim as f64)) as f32)
        .collect();
    let n = n_h * n_w;
    let mut cos = Vec::with_capacity(n * dim);
    let mut sin = Vec::with_capacity(n * dim);
    for h in 0..n_h {
        for w in 0..n_w {
            for &f in &inv_freq {
                let freq = h as f32 * f;
                cos.push(freq.cos());
                sin.push(freq.sin());
            }
            for &f in &inv_freq {
                let freq = w as f32 * f;
                cos.push(freq.cos());
                sin.push(freq.sin());
            }
        }
    }
    (cos, sin)
}

/// Cached compute pipelines for all standalone vision kernels.
pub struct VisionKernels {
    pub bf16_linear_bias: ComputePipeline,
    pub rmsnorm_bf16: ComputePipeline,
    pub qkv_rope2d_bf16: ComputePipeline,
    pub full_sdpa_bf16: ComputePipeline,
    pub swiglu_split_bf16: ComputePipeline,
    pub add_residual_bf16: ComputePipeline,
    pub aligner_pixel_shuffle_bf16: ComputePipeline,
    pub gelu_bf16: ComputePipeline,
    pub splice_embeddings_bf16: ComputePipeline,
}

impl VisionKernels {
    /// Compile `vision.metal` and cache every pipeline.
    pub fn new(device: &Device) -> Result<Self> {
        let lib = device.compile_library(VISION_METAL_SRC, true)?;
        Ok(Self {
            bf16_linear_bias: lib.get_pipeline("vision_bf16_linear_bias")?,
            rmsnorm_bf16: lib.get_pipeline("vision_rmsnorm_bf16")?,
            qkv_rope2d_bf16: lib.get_pipeline("vision_qkv_rope2d_bf16")?,
            full_sdpa_bf16: lib.get_pipeline("vision_full_sdpa_bf16")?,
            swiglu_split_bf16: lib.get_pipeline("vision_swiglu_split_bf16")?,
            add_residual_bf16: lib.get_pipeline("vision_add_residual_bf16")?,
            aligner_pixel_shuffle_bf16: lib
                .get_pipeline("vision_aligner_pixel_shuffle_bf16")?,
            gelu_bf16: lib.get_pipeline("vision_gelu_bf16")?,
            splice_embeddings_bf16: lib
                .get_pipeline("vision_splice_embeddings_bf16")?,
        })
    }

    /// `Y[N, M] = BF16(X[N, K] @ W[M, K]^T + bias)`; `bias` is ignored when
    /// `has_bias == false`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        w: &Buffer,
        bias: &Buffer,
        y: &Buffer,
        n: u32,
        m: u32,
        k: u32,
        has_bias: bool,
    ) {
        if n == 0 || m == 0 || k == 0 {
            return;
        }
        enc.set_pipeline(&self.bf16_linear_bias);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, bias, 0);
        enc.set_buffer(3, y, 0);
        set_u32(enc, 4, n);
        set_u32(enc, 5, m);
        set_u32(enc, 6, k);
        set_u32(enc, 7, u32::from(has_bias));
        enc.dispatch_threadgroups(
            (
                (m as usize).div_ceil(32),
                (n as usize).div_ceil(32),
                1,
            ),
            (128, 1, 1),
        );
    }

    /// BF16 RMSNorm with FP32 statistics.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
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
        enc.dispatch_threadgroups((rows as usize, 1, 1), (256, 1, 1));
    }

    /// Split `qkv[N, 3*D]` into Q/K/V `[N, H, HD]` and apply 2D RoPE to Q/K.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_rope2d(
        &self,
        enc: &mut ComputeEncoder<'_>,
        qkv: &Buffer,
        cos: &Buffer,
        sin: &Buffer,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        n: u32,
        h: u32,
        hd: u32,
    ) {
        if n == 0 || h == 0 || hd == 0 {
            return;
        }
        enc.set_pipeline(&self.qkv_rope2d_bf16);
        enc.set_buffer(0, qkv, 0);
        enc.set_buffer(1, cos, 0);
        enc.set_buffer(2, sin, 0);
        enc.set_buffer(3, q, 0);
        enc.set_buffer(4, k, 0);
        enc.set_buffer(5, v, 0);
        set_u32(enc, 6, n);
        set_u32(enc, 7, h);
        set_u32(enc, 8, hd);
        enc.dispatch_threadgroups((n as usize, h as usize, 1), (32, 1, 1));
    }

    /// Full non-causal multi-head attention over `[N, H, HD]` -> `[N, H*HD]`.
    #[allow(clippy::too_many_arguments)]
    pub fn full_sdpa(
        &self,
        enc: &mut ComputeEncoder<'_>,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        n: u32,
        h: u32,
        hd: u32,
        scale: f32,
    ) {
        if n == 0 || h == 0 || hd == 0 {
            return;
        }
        enc.set_pipeline(&self.full_sdpa_bf16);
        enc.set_buffer(0, q, 0);
        enc.set_buffer(1, k, 0);
        enc.set_buffer(2, v, 0);
        enc.set_buffer(3, out, 0);
        set_u32(enc, 4, n);
        set_u32(enc, 5, h);
        set_u32(enc, 6, hd);
        set_f32(enc, 7, scale);
        enc.dispatch_threadgroups(
            (((n as usize) + 7) / 8, h as usize, 1),
            (256, 1, 1),
        );
    }

    /// `w1_out[N, 2*I]` -> `y[N, I] = BF16(silu(gate) * up)`.
    pub fn swiglu_split(
        &self,
        enc: &mut ComputeEncoder<'_>,
        w1_out: &Buffer,
        y: &Buffer,
        n: u32,
        i: u32,
    ) {
        if n == 0 || i == 0 {
            return;
        }
        enc.set_pipeline(&self.swiglu_split_bf16);
        enc.set_buffer(0, w1_out, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, n);
        set_u32(enc, 3, i);
        let total = (n as usize) * (i as usize);
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// In-place BF16 residual add `x += sub` in FP32.
    pub fn add_residual(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        sub: &Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.add_residual_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, sub, 0);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(
            ((count as usize).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    /// 3x3 (or `ratio`x`ratio`) pixel-shuffle aligner packing.
    #[allow(clippy::too_many_arguments)]
    pub fn aligner_pixel_shuffle(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        n_h: u32,
        n_w: u32,
        d: u32,
        ratio: u32,
    ) {
        if n_h == 0 || n_w == 0 || d == 0 || ratio == 0 {
            return;
        }
        enc.set_pipeline(&self.aligner_pixel_shuffle_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, n_h);
        set_u32(enc, 3, n_w);
        set_u32(enc, 4, d);
        set_u32(enc, 5, ratio);
        let out_h = (n_h as usize).div_ceil(ratio as usize);
        let out_w = (n_w as usize).div_ceil(ratio as usize);
        let total = out_h * out_w * d as usize;
        enc.dispatch_threadgroups((total.div_ceil(256), 1, 1), (256, 1, 1));
    }

    /// Exact erf GELU.
    pub fn gelu(
        &self,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        enc.set_pipeline(&self.gelu_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, y, 0);
        set_u32(enc, 2, count);
        enc.dispatch_threadgroups(
            ((count as usize).div_ceil(256), 1, 1),
            (256, 1, 1),
        );
    }

    /// Splice vision embeddings into all `hc_mult` streams of `h`.
    #[allow(clippy::too_many_arguments)]
    pub fn splice_embeddings(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        aligned_features: &Buffer,
        image_start: &Buffer,
        image_newline: &Buffer,
        image_end: &Buffer,
        types: &Buffer,
        span_len: u32,
        span_start: u32,
        hc_mult: u32,
        d: u32,
        types_offset: u32,
        feature_offset: u32,
    ) {
        if span_len == 0 || hc_mult == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.splice_embeddings_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, aligned_features, 0);
        enc.set_buffer(2, image_start, 0);
        enc.set_buffer(3, image_newline, 0);
        enc.set_buffer(4, image_end, 0);
        enc.set_buffer(5, types, 0);
        set_u32(enc, 6, span_len);
        set_u32(enc, 7, span_start);
        set_u32(enc, 8, hc_mult);
        set_u32(enc, 9, d);
        set_u32(enc, 10, types_offset);
        set_u32(enc, 11, feature_offset);
        enc.dispatch_threadgroups(
            (span_len as usize, hc_mult as usize, 1),
            (256, 1, 1),
        );
    }
}

/// One image input for multimodal prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionImageInput {
    /// Flattened BF16 patch bits `[grid_h * grid_w * patch_dim]`.
    pub patches_bf16: Vec<u16>,
    /// Vision patch grid height.
    pub grid_h: usize,
    /// Vision patch grid width.
    pub grid_w: usize,
    /// Token position in the prompt where the image span starts.
    pub span_start: usize,
    /// Per-token span kinds: 0=start, 1=feature, 2=newline, 3=end.
    pub types: Vec<u8>,
    /// Deterministic content hash used as the vision feature cache key.
    pub content_hash: u64,
}

struct VisionBlockWeights {
    norm1: Buffer,
    wqkv_w: Buffer,
    wqkv_b: Buffer,
    wo_w: Buffer,
    wo_b: Buffer,
    norm2: Buffer,
    ffn_w1: Buffer,
    ffn_w2: Buffer,
}

/// Complete loaded DeepSeek-V4.1 vision tower and aligner.
pub struct VisionEncoder {
    pub config: DeepSeekV41VisionConfig,
    pub kernels: VisionKernels,
    pub device: Device,
    pub patch_w: Buffer,
    pub patch_b: Buffer,
    blocks: Vec<VisionBlockWeights>,
    final_norm: Buffer,
    aligner_w1: Buffer,
    aligner_w1_b: Buffer,
    aligner_w2: Buffer,
    aligner_w2_b: Buffer,
    pub image_start: Buffer,
    pub image_newline: Buffer,
    pub image_end: Buffer,
    /// Output dimension of the aligner (language hidden size, 5120).
    pub out_dim: usize,
}

impl VisionEncoder {
    /// Load the vision tower if `cfg` is present and the checkpoint contains
    /// `vision.patch_embed.proj.weight`. Loads 263 vision/aligner weights plus
    /// `image_start`, `image_newline`, `image_end`.
    pub fn try_load<'a>(
        device: &Device,
        store: &SafetensorsStore,
        cfg: impl Into<Option<&'a DeepSeekV41VisionConfig>>,
    ) -> Result<Option<Self>> {
        let Some(cfg) = cfg.into() else {
            return Ok(None);
        };
        if !store.contains("vision.patch_embed.proj.weight") {
            return Ok(None);
        }
        let cfg = cfg.clone();
        let kernels = VisionKernels::new(device)?;
        let load_req = |name: &str| -> Result<Buffer> {
            if !store.contains(name) {
                bail!("missing vision tensor `{name}`");
            }
            Ok(store
                .load_to_metal(device, name)
                .with_context(|| format!("loading `{name}`"))?)
        };

        let patch_w = load_req("vision.patch_embed.proj.weight")?;
        let patch_b = load_req("vision.patch_embed.proj.bias")?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("vision.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1: load_req(&format!("{p}.norm1.weight"))?,
                wqkv_w: load_req(&format!("{p}.attn.wqkv.weight"))?,
                wqkv_b: load_req(&format!("{p}.attn.wqkv.bias"))?,
                wo_w: load_req(&format!("{p}.attn.wo.weight"))?,
                wo_b: load_req(&format!("{p}.attn.wo.bias"))?,
                norm2: load_req(&format!("{p}.norm2.weight"))?,
                ffn_w1: load_req(&format!("{p}.ffn.w1.weight"))?,
                ffn_w2: load_req(&format!("{p}.ffn.w2.weight"))?,
            });
        }
        let final_norm = load_req("vision.norm.weight")?;
        let aligner_w1 = load_req("aligner.w1.weight")?;
        let aligner_w1_b = load_req("aligner.w1.bias")?;
        let aligner_w2 = load_req("aligner.w2.weight")?;
        let aligner_w2_b = load_req("aligner.w2.bias")?;
        let image_start = load_req("image_start")?;
        let image_newline = load_req("image_newline")?;
        let image_end = load_req("image_end")?;
        let out_dim = store
            .tensor_info("aligner.w2.weight")
            .ok()
            .and_then(|info| info.shape.first().copied())
            .unwrap_or(5120);

        Ok(Some(Self {
            config: cfg,
            kernels,
            device: device.clone(),
            patch_w,
            patch_b,
            blocks,
            final_norm,
            aligner_w1,
            aligner_w1_b,
            aligner_w2,
            aligner_w2_b,
            image_start,
            image_newline,
            image_end,
            out_dim,
        }))
    }

    /// Register every persistent vision weight buffer into a residency set.
    pub fn register_residency(&self, set: &ResidencySet) {
        set.add_buffer(&self.patch_w);
        set.add_buffer(&self.patch_b);
        for block in &self.blocks {
            set.add_buffer(&block.norm1);
            set.add_buffer(&block.wqkv_w);
            set.add_buffer(&block.wqkv_b);
            set.add_buffer(&block.wo_w);
            set.add_buffer(&block.wo_b);
            set.add_buffer(&block.norm2);
            set.add_buffer(&block.ffn_w1);
            set.add_buffer(&block.ffn_w2);
        }
        set.add_buffer(&self.final_norm);
        set.add_buffer(&self.aligner_w1);
        set.add_buffer(&self.aligner_w1_b);
        set.add_buffer(&self.aligner_w2);
        set.add_buffer(&self.aligner_w2_b);
        set.add_buffer(&self.image_start);
        set.add_buffer(&self.image_newline);
        set.add_buffer(&self.image_end);
    }

    /// Encode one image patch grid into `[out_h * out_w, out_dim]` BF16.
    pub fn encode_image(
        &self,
        queue: &CommandQueue,
        patches_bf16: &[u16],
        n_h: usize,
        n_w: usize,
    ) -> Result<Buffer> {
        let cfg = &self.config;
        if n_h == 0 || n_w == 0 {
            bail!("vision grid must be non-empty");
        }
        let n = n_h
            .checked_mul(n_w)
            .ok_or_else(|| anyhow!("vision grid overflow"))?;
        let patch_dim = cfg.patch_dim();
        let expected = n
            .checked_mul(patch_dim)
            .ok_or_else(|| anyhow!("vision patch count overflow"))?;
        if patches_bf16.len() != expected {
            bail!(
                "vision patches length {} != expected {expected} ({n} patches x {patch_dim})",
                patches_bf16.len()
            );
        }
        let d = cfg.hidden_size;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        if h == 0 || hd == 0 || d % h != 0 {
            bail!("invalid vision attention geometry: hidden={d} heads={h}");
        }
        if hd > 64 {
            bail!("vision_full_sdpa_bf16 supports head_dim <= 64 (got {hd})");
        }
        let inter = cfg.intermediate_size;
        let ratio = cfg.downsample_ratio.max(1);
        let (out_h, out_w) = cfg.aligned_grid(n_h, n_w);
        let out_tokens = out_h * out_w;
        let out_dim = self.out_dim;
        let aligned_dim = d * ratio * ratio;
        let patch_bytes: Vec<u8> = patches_bf16
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (cos, sin) = get_vision_cos_sin(n_h, n_w, hd / 2, cfg.rope_theta);
        let cos_bytes: Vec<u8> =
            cos.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<u8> =
            sin.iter().flat_map(|v| v.to_le_bytes()).collect();

        let device = &self.device;
        let patches_buf = device.new_buffer_with_bytes(&patch_bytes)?;
        let cos_buf = device.new_buffer_with_bytes(&cos_bytes)?;
        let sin_buf = device.new_buffer_with_bytes(&sin_bytes)?;
        let x = alloc_bf16(device, n * d)?;
        let x_norm = alloc_bf16(device, n * d)?;
        let qkv = alloc_bf16(device, n * 3 * d)?;
        let q = alloc_bf16(device, n * d)?;
        let k = alloc_bf16(device, n * d)?;
        let v = alloc_bf16(device, n * d)?;
        let attn_out = alloc_bf16(device, n * d)?;
        let attn_proj = alloc_bf16(device, n * d)?;
        let w1_out = alloc_bf16(device, n * 2 * inter)?;
        let ffn_mid = alloc_bf16(device, n * inter)?;
        let ffn_out = alloc_bf16(device, n * d)?;
        let aligned = alloc_bf16(device, out_tokens * aligned_dim)?;
        let h1 = alloc_bf16(device, out_tokens * out_dim)?;
        let h1_act = alloc_bf16(device, out_tokens * out_dim)?;
        let out = alloc_bf16(device, out_tokens * out_dim)?;

        let kernels = &self.kernels;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            kernels.linear_bias(
                &mut enc,
                &patches_buf,
                &self.patch_w,
                &self.patch_b,
                &x,
                n as u32,
                d as u32,
                patch_dim as u32,
                true,
            );
            enc.memory_barrier_buffers();
            for block in &self.blocks {
                kernels.rmsnorm(
                    &mut enc,
                    &x,
                    &block.norm1,
                    &x_norm,
                    n as u32,
                    d as u32,
                    VISION_NORM_EPS,
                );
                enc.memory_barrier_buffers();
                kernels.linear_bias(
                    &mut enc,
                    &x_norm,
                    &block.wqkv_w,
                    &block.wqkv_b,
                    &qkv,
                    n as u32,
                    (3 * d) as u32,
                    d as u32,
                    true,
                );
                enc.memory_barrier_buffers();
                kernels.qkv_rope2d(
                    &mut enc,
                    &qkv,
                    &cos_buf,
                    &sin_buf,
                    &q,
                    &k,
                    &v,
                    n as u32,
                    h as u32,
                    hd as u32,
                );
                enc.memory_barrier_buffers();
                kernels.full_sdpa(
                    &mut enc,
                    &q,
                    &k,
                    &v,
                    &attn_out,
                    n as u32,
                    h as u32,
                    hd as u32,
                    scale,
                );
                enc.memory_barrier_buffers();
                kernels.linear_bias(
                    &mut enc,
                    &attn_out,
                    &block.wo_w,
                    &block.wo_b,
                    &attn_proj,
                    n as u32,
                    d as u32,
                    d as u32,
                    true,
                );
                enc.memory_barrier_buffers();
                kernels.add_residual(&mut enc, &x, &attn_proj, (n * d) as u32);
                enc.memory_barrier_buffers();
                kernels.rmsnorm(
                    &mut enc,
                    &x,
                    &block.norm2,
                    &x_norm,
                    n as u32,
                    d as u32,
                    VISION_NORM_EPS,
                );
                enc.memory_barrier_buffers();
                kernels.linear_bias(
                    &mut enc,
                    &x_norm,
                    &block.ffn_w1,
                    &x,
                    &w1_out,
                    n as u32,
                    (2 * inter) as u32,
                    d as u32,
                    false,
                );
                enc.memory_barrier_buffers();
                kernels.swiglu_split(
                    &mut enc,
                    &w1_out,
                    &ffn_mid,
                    n as u32,
                    inter as u32,
                );
                enc.memory_barrier_buffers();
                kernels.linear_bias(
                    &mut enc,
                    &ffn_mid,
                    &block.ffn_w2,
                    &x,
                    &ffn_out,
                    n as u32,
                    d as u32,
                    inter as u32,
                    false,
                );
                enc.memory_barrier_buffers();
                kernels.add_residual(&mut enc, &x, &ffn_out, (n * d) as u32);
                enc.memory_barrier_buffers();
            }
            kernels.rmsnorm(
                &mut enc,
                &x,
                &self.final_norm,
                &x_norm,
                n as u32,
                d as u32,
                VISION_NORM_EPS,
            );
            enc.memory_barrier_buffers();
            kernels.aligner_pixel_shuffle(
                &mut enc,
                &x_norm,
                &aligned,
                n_h as u32,
                n_w as u32,
                d as u32,
                ratio as u32,
            );
            enc.memory_barrier_buffers();
            kernels.linear_bias(
                &mut enc,
                &aligned,
                &self.aligner_w1,
                &self.aligner_w1_b,
                &h1,
                out_tokens as u32,
                out_dim as u32,
                aligned_dim as u32,
                true,
            );
            enc.memory_barrier_buffers();
            kernels.gelu(
                &mut enc,
                &h1,
                &h1_act,
                (out_tokens * out_dim) as u32,
            );
            enc.memory_barrier_buffers();
            kernels.linear_bias(
                &mut enc,
                &h1_act,
                &self.aligner_w2,
                &self.aligner_w2_b,
                &out,
                out_tokens as u32,
                out_dim as u32,
                out_dim as u32,
                true,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(out)
    }

    /// Encode one image using `cache` keyed by `content_hash`. On a RAM/SSD
    /// hit, uploads the cached BF16 feature bytes instead of re-running ViT.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_image_cached(
        &self,
        queue: &CommandQueue,
        patches_bf16: &[u16],
        n_h: usize,
        n_w: usize,
        content_hash: u64,
        cache: &mut VisionFeatureCache,
    ) -> Result<Buffer> {
        let (out_h, out_w) = self.config.aligned_grid(n_h, n_w);
        let num_tokens = out_h * out_w;
        if let Some(feature) = cache.get(content_hash) {
            if feature.dtype == FeatureDtype::Bf16
                && feature.grid_h == n_h
                && feature.grid_w == n_w
                && feature.num_tokens == num_tokens
                && feature.dim == self.out_dim
            {
                return Ok(self.device.new_buffer_with_bytes(&feature.data)?);
            }
        }
        let out = self.encode_image(queue, patches_bf16, n_h, n_w)?;
        let bytes = out.as_bytes().to_vec();
        let feature = VisionFeature::bf16(
            n_h,
            n_w,
            num_tokens,
            self.out_dim,
            bytes,
        )?;
        cache.insert(content_hash, feature)?;
        Ok(out)
    }

    /// Encode the splice of one image-span slice into `h[T, hc_mult, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_splice_slice(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        aligned_features: &Buffer,
        types_buf: &Buffer,
        types_offset: u32,
        feature_offset: u32,
        span_len: u32,
        span_start: u32,
        hc_mult: u32,
        d: u32,
    ) {
        self.kernels.splice_embeddings(
            enc,
            h,
            aligned_features,
            &self.image_start,
            &self.image_newline,
            &self.image_end,
            types_buf,
            span_len,
            span_start,
            hc_mult,
            d,
            types_offset,
            feature_offset,
        );
    }
}

/// Decode raw BF16 bit patterns to FP32 (used by tests).
pub fn bf16_bits_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| bf16::from_bits(b).to_f32())
        .collect()
}
