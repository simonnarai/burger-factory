# DeepSeek-V4.1-Flash (`oQ4e`) Exact Reference Specification

Reference checkpoint layout:
`DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp` (1,836 tensors across 83 safetensors shards, `model.safetensors.index.json`).

## 1. Architecture Parameters (`config.json` -> `text_config`)
- `vocab_size`: `129280`
- `hidden_size` (`dim`): `5120`
- `moe_intermediate_size`: `2304`
- `num_hidden_layers`: `40` (indices `0..39`)
- `num_attention_heads`: `64`, `num_key_value_heads`: `1`, `head_dim`: `512`, `qk_rope_head_dim`: `64`
- `q_lora_rank`: `1280`, `o_lora_rank`: `1024`, `o_groups`: `8`
- `rms_norm_eps`: `1e-20`, `swiglu_limit`: `10.0`
- `rope_theta`: `10000`, YaRN (`factor=16`, `beta_fast=32`, `beta_slow=1`, `original_max_position_embeddings=65536`), `compress_rope_theta`: `160000`
- MoE: `n_routed_experts=384`, `n_shared_experts=1`, `num_experts_per_tok=6`, `scoring_func="sqrtsoftplus"`, `topk_method="noaux_tc"`, `norm_topk_prob=true`, `routed_scaling_factor=1.5`
- Sparse/Compressed MLA-DSA: `sliding_window=128`, `compress_ratios=[0,0, 2*18, 1*20, 0,0,0]`, `kv_source_layer_ids=[2,8,14,20]`, `index_source_layer_ids=[2,8,14,20,24,28,32,36]`, `index_n_heads=32`, `index_head_dim=128`, `index_topk=512`, `candidate_source_layer_id=20`, `candidate_topk_blocks=2048`, `candidate_block_size=8`
- Hyper-Connections: `hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-6`
- Engram (SSD-backed MXFP8): `engram_layer_ids=[1, 14]`, `engram_num_embeddings=[384006168, 384016682]`, `engram_max_ngram_size=4`, `engram_n_heads=8`, `engram_head_dim=256`, `engram_pad_token_id=2`, `engram_compressed_vocab_size=99092`
- DSpark (bundled MTP): `num_nextn_predict_layers=3` (`mtp.0/1/2`), `dspark_block_size=5`, `dspark_noise_token_id=128799`, `dspark_target_layer_ids=[37,38,39]`, `dspark_markov_rank=256`, `dspark_n_routed_experts=128`, `dspark_num_experts_per_tok=3`

## 2. Exact Tensor Names, Shapes, and Dtypes (`oQ4e`)
- `language_model.embed.weight`: `[129280, 5120]` BF16
- `language_model.norm.weight`: `[5120]` BF16
- `language_model.head.weight`: `[129280, 5120]` BF16
- Per layer `L` in `0..39` (`language_model.layers.{L}.*`):
  - HC: `hc_attn_fn` `[24, 20480]` F32, `hc_attn_base` `[24]` F32, `hc_attn_scale` `[3]` F32 (and `hc_ffn_*`)
  - Norms: `attn_norm.weight` `[5120]` BF16, `ffn_norm.weight` `[5120]` BF16
  - Attention:
    - `attn.attn_sink`: `[64]` F32
    - `attn.wq_a.{weight,scales}`: MXFP8 `[1280, 1280]` U32, `[1280, 160]` U8 (`1280 x 5120`)
    - `attn.q_norm.weight`: `[1280]` BF16
    - `attn.wq_b.{weight,scales}`: MXFP8 `[32768, 320]` U32, `[32768, 40]` U8 (`32768 x 1280`)
    - `attn.wkv.{weight,scales}`: MXFP8 `[512, 1280]` U32, `[512, 160]` U8 (`512 x 5120`)
    - `attn.kv_norm.weight`: `[512]` BF16
    - `attn.wo_a.weight`: `[8192, 4096]` BF16 (reshaped `[o_groups=8, o_lora_rank=1024, 4096]`)
    - `attn.wo_b.{weight,scales}`: MXFP8 `[5120, 2048]` U32, `[5120, 256]` U8 (`5120 x 8192`)
    - If `L in kv_source_layer_ids`: `attn.compressor.norm.weight` `[512]` BF16, `attn.compressor.wkv.weight` `[512, 5120]` BF16, plus `attn.compressor.wgate.weight` `[512, 5120]` BF16 (when `ratio == 2`).
    - If `L in index_source_layer_ids`: `attn.indexer.wq_b.{weight,scales}` MXFP8 `[4096, 320]` U32 / `[4096, 40]` U8, `attn.indexer.weights_proj.weight` `[32, 5120]` BF16; if also in `kv_source_layer_ids`: `attn.indexer.wk.weight` `[128, 512]` BF16, `attn.indexer.k_norm.weight` `[128]` BF16.
  - MoE (`ffn.*`):
    - `ffn.gate.weight` `[384, 5120]` BF16, `ffn.gate.bias` `[384]` F32, `ffn.gate.bias_vl` `[384]` F32
    - `ffn.shared_experts.w1/w3.{weight,scales}`: MXFP8 `[2304, 1280]` U32 / `[2304, 160]` U8; `w2`: `[5120, 576]` U32 / `[5120, 72]` U8
    - `ffn.experts.w1/w3.{weight,scales}`: MXFP4 `[384, 2304, 640]` U32 / `[384, 2304, 160]` U8; `w2`: `[384, 5120, 288]` U32 / `[384, 5120, 72]` U8
  - Engram (`L in [1, 14]`): `engram.embed.weight` `[N, 256]` F8_E4M3, `engram.embed.scales` `[N, 8]` F8_E8M0, `engram.wkv.{weight,scales}` MXFP8 `[25600, 1536]` U32 / `[25600, 192]` U8, `engram.q_weight` & `engram.k_weight` `[4, 5120]` BF16.
- DSpark (`language_model.mtp.{0,1,2}.*`):
  - Same `attn`/`ffn`/`hc_*` layout with `128` routed experts (`top-3`), no compressor/indexer (`ratio=0`).
  - `mtp.0`: `main_proj.{weight,scales}` MXFP8 `[5120, 3840]` U32 / `[5120, 480]` U8 (`5120 x 15360`), `main_norm.weight` `[5120]` BF16.
  - `mtp.2`: `norm.weight` `[5120]` BF16, `markov_head.{embed,head}.weight` `[129280, 256]` BF16, `confidence_head.proj.weight` `[1, 5376]` BF16.

## 3. Exact Arithmetic Rules
- **MXFP8 weight packing (`group_size=32`)**:
  - `weight` is `[N, K/4]` `uint32` (little-endian: byte `b` in `0..3` is `(w >> (8*b)) & 0xFF`, IEEE FP8 E4M3FN: `sign = b>>7`, `exp = (b>>3)&0xF`, `mant = b&0x7`; normal `exp>0`: `2^(exp-7)*(1 + mant/8)`, subnormal `exp==0`: `2^-6 * (mant/8)`, max finite `448.0`, `0x7F/0xFF` NaN).
  - `scales` is `[N, K/32]` `uint8` E8M0 exponent: `scale = as_type<float>(uint(s) << 23)` (power of 2: `2^(int(s) - 127)`).
- **MXFP4 weight packing (`group_size=32`)**:
  - `weight` is `[..., N, K/8]` `uint32` (little-endian: nibble `i` in `0..7` is `(w >> (4*i)) & 0xF`, FP4 E2M1 table: `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]` with sign bit `(nib >> 3)`).
  - `scales` is `[..., N, K/32]` `uint8` E8M0 exponent (`as_type<float>(uint(s) << 23)`).
  - **Lossless 3-bit packed scales (`packed_scales`)**: for `G` scale cols (`G % 8 == 0`), each row packs into `1 + 3*G/8` bytes: `byte[0] = row_base = min(row)`, then every 8 consecutive offsets `d_k = s[8*b+k] - row_base` (in `0..7`) pack little-endian into 24 bits at `bytes[1 + 3*b .. 1 + 3*b + 2]`. Reject with error if `max - min > 7`.
- **DeepSeek FP8 Activation Quantization (`act_quant_fp8_gs32`)**:
  - Per 32-element group: `amax = max(max_32(|v|), 1e-4f)`.
  - `scale_bits = as_type<uint>(amax * (1.0f / 448.0f))`; `scale_exp = ((scale_bits >> 23) & 0xFF) - 127 + ((scale_bits & 0x7FFFFF) != 0)`.
  - `scale = as_type<float>(uint(scale_exp + 127) << 23)`; `scaled = clamp(v / scale, -448.0f, 448.0f)`.
  - `step_exp = max(int((as_type<uint>(abs(scaled)) >> 23) & 0xFF) - 127 - 3, -9)`; `step = as_type<float>(uint(step_exp + 127) << 23)`.
  - `q = sign(scaled) * min(rint(abs(scaled) / step) * step, 448.0f)`; dequantized value `= q * scale`.
- **RMSNorm (`eps = 1e-20`)**: `out = BF16(f32(x) * rsqrt(mean(f32(x)^2) + eps) * f32(weight))`.
- **Hyper-Connections (`hc_mult = 4`, `hc_eps = 1e-6`, `iters = 20`)**:
  - `flat = f32(h)` reshaped `[..., 20480]`.
  - `mixes = (flat @ hc_fn^T) * rsqrt(mean(flat^2) + 1e-20)`.
  - `pre = sigmoid(mixes[0..4] * scale[0] + base[0..4]) + hc_eps`.
  - `post = 2 * sigmoid(mixes[4..8] * scale[1] + base[4..8])`.
  - `comb = softmax((mixes[8..24] * scale[2] + base[8..24]).reshape(4, 4), axis=-1) + hc_eps`, then Sinkhorn (`iters=20`): first divide by col-sum `+ hc_eps`, then `19` times (divide by row-sum `+ hc_eps`, then col-sum `+ hc_eps`).
  - `hc_pre_norm(h, pre, norm_w, eps)`: `mixed[d] = sum_{i=0..3} pre[i] * f32(h[i, d])`, then RMSNorm.
  - `hc_post(sub, h, post, comb)`: `y[j, d] = BF16(post[j] * f32(sub[d]) + sum_{i=0..3} comb[i, j] * f32(h[i, d]))`.
- **YaRN RoPE (applied to last `rd = 64` dims of `head_dim = 512`)**:
  - Interleaved pairs `(a, b) = (x[2p], x[2p+1])` for `p in 0..31`: forward `(a*cos - b*sin, a*sin + b*cos)`; inverse uses `-sin`.
  - Attention applies **inverse RoPE** + `act_quant_fp8_gs32` to attention output `out` before `wo_a`!
- **Grouped `wo_a` (`o_groups = 8`, `o_lora_rank = 1024`, group width `4096`)**:
  - `out` reshaped `[tokens, 8, 4096]`, `wo_a.weight` reshaped `[8, 1024, 4096]`.
  - `y[t, g, r] = sum_{d=0..4095} out[t, g, d] * wo_a[g, r, d]` → flatten to `[tokens, 8192]` → `wo_b` (MXFP8 `[5120, 8192]`).
- **MoE Gate (`sqrtsoftplus`, `top_k = 6`, `route_scale = 1.5`)**:
  - `raw = f32(x) @ f32(gate.weight)^T` (`[tokens, 384]`), `scores = sqrt(logaddexp(raw, 0.0))`.
  - Select top-6 indices by `scores + gate.bias` (or `bias_vl` for image tokens).
  - `w = scores[idx]`; `w = w / (sum(w) + 1e-20) * 1.5`.
- **SwiGLU with `swiglu_limit = 10.0`**:
  - `g = min(gate, 10.0f)`, `u = clamp(up, -10.0f, 10.0f)`, `y = (g * sigmoid(g)) * u`, then `act_quant_fp8_gs32` before `w2`!
- **Vocab head (`head.weight` `[129280, 5120]` BF16)**:
  - Input `x` after final `norm` (`[T, 5120]` BF16) → `logits = f32(x) @ f32(head.weight)^T` (`[T, 129280]` F32).
