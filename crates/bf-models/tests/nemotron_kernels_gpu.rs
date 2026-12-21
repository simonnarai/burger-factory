//! CPU contract tests (all platforms) and Metal GPU parity tests (macOS)
//! for NVIDIA Nemotron-3.5-Transcribe-30B-A4B-NVFP4 kernels.

use bf_models::nemotron::kernels::{fp4_e2m1_to_f32, fp8_e4m3_to_f32};
use half::bf16;

// ---------------------------------------------------------------------------
// Deterministic PRNG & rounding helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn finite_e4m3(&mut self, allow_negative: bool) -> u8 {
        loop {
            // Keep exponent in a numerically well-scaled range (0x18..=0x48)
            // so quantized products match BF16 precision tolerances cleanly.
            let exp = (3 + (self.next_u64() % 6)) as u8;
            let man = (self.next_u64() % 8) as u8;
            let sign = if allow_negative && (self.next_u64() & 1) != 0 {
                0x80u8
            } else {
                0u8
            };
            let byte = sign | (exp << 3) | man;
            if (byte & 0x7F) != 0x7F {
                return byte;
            }
        }
    }
}

fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn erf_as(x: f32) -> f32 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t
        - 0.284_496_74)
        * t
        + 0.254_829_6)
        * t;
    let e = 1.0 - poly * (-ax * ax).exp();
    if x < 0.0 { -e } else { e }
}

fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn softplus_f32(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_as(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn relu2_f32(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

// ---------------------------------------------------------------------------
// Exact CPU FP32 references
// ---------------------------------------------------------------------------

fn cpu_nvfp4_linear(
    x: &[f32],
    w_packed: &[u8],
    scales: &[u8],
    scale2: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    assert_eq!(k % 16, 0);
    let k_half = k / 2;
    let groups = k / 16;
    let mut y = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k_half {
                let b = w_packed[col * k_half + j];
                let k0 = 2 * j;
                let k1 = k0 + 1;
                let sc = fp8_e4m3_to_f32(scales[col * groups + k0 / 16]);
                acc += fp4_e2m1_to_f32(b & 0x0F) * sc * x[row * k + k0];
                acc += fp4_e2m1_to_f32(b >> 4) * sc * x[row * k + k1];
            }
            y[row * n + col] = acc * scale2;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn cpu_nvfp4_moe_relu2(
    x: &[f32],
    w_up: &[u8],
    s_up: &[u8],
    s2_up: &[f32],
    w_dn: &[u8],
    s_dn: &[u8],
    s2_dn: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
    m: usize,
    n_inter: usize,
    k: usize,
    top_k: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut h = vec![0.0f32; m * top_k * n_inter];
    let mut y = vec![0.0f32; m * k];
    let k_half = k / 2;
    let k_groups = k / 16;
    let i_half = n_inter / 2;
    let i_groups = n_inter / 16;

    for tok in 0..m {
        for slot in 0..top_k {
            let pair = tok * top_k + slot;
            let e = expert_ids[pair] as usize;
            let w_off = e * n_inter * k_half;
            let s_off = e * n_inter * k_groups;
            let up = cpu_nvfp4_linear(
                &x[tok * k..(tok + 1) * k],
                &w_up[w_off..w_off + n_inter * k_half],
                &s_up[s_off..s_off + n_inter * k_groups],
                s2_up[e],
                1,
                n_inter,
                k,
            );
            for c in 0..n_inter {
                h[pair * n_inter + c] = round_bf16(relu2_f32(up[c]));
            }
        }
        for o in 0..k {
            let mut sum = 0.0f32;
            for slot in 0..top_k {
                let pair = tok * top_k + slot;
                let e = expert_ids[pair] as usize;
                let mut dot = 0.0f32;
                let w_row = (e * k + o) * i_half;
                let s_row = (e * k + o) * i_groups;
                for j in 0..i_half {
                    let b = w_dn[w_row + j];
                    let c0 = 2 * j;
                    let c1 = c0 + 1;
                    let sc = fp8_e4m3_to_f32(s_dn[s_row + c0 / 16]);
                    dot += fp4_e2m1_to_f32(b & 0x0F) * sc * h[pair * n_inter + c0];
                    dot += fp4_e2m1_to_f32(b >> 4) * sc * h[pair * n_inter + c1];
                }
                sum += dot * s2_dn[e] * expert_weights[pair];
            }
            y[tok * k + o] = sum;
        }
    }
    (h, y)
}

#[allow(clippy::too_many_arguments)]
fn cpu_fp8_linear(
    x: &[f32],
    w: &[u8],
    scales: &[f32],
    per_row: bool,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += fp8_e4m3_to_f32(w[col * k + j]) * x[row * k + j];
            }
            let sc = if per_row { scales[col] } else { scales[0] };
            let mut val = acc * sc;
            if let Some(b) = bias {
                val += b[col];
            }
            y[row * n + col] = val;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn cpu_fp8_moe_relu2(
    x: &[f32],
    w_up: &[u8],
    s_up: &[f32],
    w_dn: &[u8],
    s_dn: &[f32],
    per_row: bool,
    bias_up: Option<&[f32]>,
    bias_dn: Option<&[f32]>,
    expert_ids: &[u32],
    expert_weights: &[f32],
    m: usize,
    n_inter: usize,
    k: usize,
    top_k: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut h = vec![0.0f32; m * top_k * n_inter];
    let mut y = vec![0.0f32; m * k];
    for tok in 0..m {
        for slot in 0..top_k {
            let pair = tok * top_k + slot;
            let e = expert_ids[pair] as usize;
            let w_off = e * n_inter * k;
            let s_slice = if per_row {
                &s_up[e * n_inter..(e + 1) * n_inter]
            } else {
                &s_up[e..e + 1]
            };
            let b_slice = bias_up.map(|b| &b[e * n_inter..(e + 1) * n_inter]);
            let up = cpu_fp8_linear(
                &x[tok * k..(tok + 1) * k],
                &w_up[w_off..w_off + n_inter * k],
                s_slice,
                per_row,
                b_slice,
                1,
                n_inter,
                k,
            );
            for c in 0..n_inter {
                h[pair * n_inter + c] = round_bf16(relu2_f32(up[c]));
            }
        }
        for o in 0..k {
            let mut sum = 0.0f32;
            for slot in 0..top_k {
                let pair = tok * top_k + slot;
                let e = expert_ids[pair] as usize;
                let w_row = (e * k + o) * n_inter;
                let mut dot = 0.0f32;
                for c in 0..n_inter {
                    dot += fp8_e4m3_to_f32(w_dn[w_row + c]) * h[pair * n_inter + c];
                }
                let sc = if per_row { s_dn[e * k + o] } else { s_dn[e] };
                let mut val = dot * sc;
                if let Some(b) = bias_dn {
                    val += b[e * k + o];
                }
                sum += val * expert_weights[pair];
            }
            y[tok * k + o] = sum;
        }
    }
    (h, y)
}

fn cpu_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += x[row * k + j] * w[col * k + j];
            }
            if let Some(b) = bias {
                acc += b[col];
            }
            y[row * n + col] = acc;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn cpu_mamba_conv1d_silu(
    input: &[f32],
    state_in: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    t: usize,
    conv_dim: usize,
    k_conv: usize,
    in_stride: usize,
    in_offset: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let state_len = k_conv - 1;
    let mut history = vec![0.0f32; (state_len + t) * conv_dim];
    for s in 0..state_len {
        history[s * conv_dim..(s + 1) * conv_dim]
            .copy_from_slice(&state_in[s * conv_dim..(s + 1) * conv_dim]);
    }
    for ti in 0..t {
        for c in 0..conv_dim {
            history[(state_len + ti) * conv_dim + c] = input[ti * in_stride + in_offset + c];
        }
    }
    let mut out = vec![0.0f32; t * conv_dim];
    for ti in 0..t {
        for c in 0..conv_dim {
            let mut acc = bias.map_or(0.0, |b| b[c]);
            for kk in 0..k_conv {
                acc += history[(ti + kk) * conv_dim + c] * weight[c * k_conv + kk];
            }
            out[ti * conv_dim + c] = silu_f32(acc);
        }
    }
    let state_out = history[t * conv_dim..(t + state_len) * conv_dim].to_vec();
    (out, state_out, history)
}

#[allow(clippy::too_many_arguments)]
fn cpu_mamba_ssm_scan(
    x: &[f32],
    b: &[f32],
    c: &[f32],
    dt: &[f32],
    a_log: &[f32],
    d_skip: &[f32],
    dt_bias: &[f32],
    state_in: Option<&[f32]>,
    t: usize,
    h: usize,
    dh: usize,
    ng: usize,
    ds: usize,
    t_min: f32,
    t_max: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut state = match state_in {
        Some(s) => s.to_vec(),
        None => vec![0.0f32; h * dh * ds],
    };
    let mut y = vec![0.0f32; t * h * dh];
    let hpg = h / ng;
    for ti in 0..t {
        for head in 0..h {
            let grp = head / hpg;
            let dt_val = softplus_f32(dt[ti * h + head] + dt_bias[head]).clamp(t_min, t_max);
            let da = (-a_log[head].exp() * dt_val).exp();
            for d in 0..dh {
                let xv = x[(ti * h + head) * dh + d];
                let mut acc = 0.0f32;
                for s in 0..ds {
                    let st_idx = (head * dh + d) * ds + s;
                    let bv = b[(ti * ng + grp) * ds + s];
                    let cv = c[(ti * ng + grp) * ds + s];
                    let next = da * state[st_idx] + xv * dt_val * bv;
                    state[st_idx] = next;
                    acc += next * cv;
                }
                y[(ti * h + head) * dh + d] = acc + xv * d_skip[head];
            }
        }
    }
    (y, state)
}

#[allow(clippy::too_many_arguments)]
fn cpu_mamba_gated_rms_norm(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    t: usize,
    width: usize,
    group_size: usize,
    gate_stride: usize,
    gate_offset: usize,
    eps: f32,
) -> Vec<f32> {
    let mut y = vec![0.0f32; t * width];
    let groups = width / group_size;
    for ti in 0..t {
        for g in 0..groups {
            let col0 = g * group_size;
            let mut sumsq = 0.0f32;
            let mut z = vec![0.0f32; group_size];
            for i in 0..group_size {
                let v = x[ti * width + col0 + i] * silu_f32(gate[ti * gate_stride + gate_offset + col0 + i]);
                z[i] = v;
                sumsq += v * v;
            }
            let inv = 1.0 / (sumsq / group_size as f32 + eps).sqrt();
            for i in 0..group_size {
                y[ti * width + col0 + i] = z[i] * inv * weight[col0 + i];
            }
        }
    }
    y
}

fn cpu_layernorm_vec(x: &[f32], w: &[f32], b: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) * inv * w[i] + b.map_or(0.0, |bb| bb[i]))
        .collect()
}

fn cpu_rmsnorm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sumsq = x.iter().map(|&v| v * v).sum::<f32>();
    let inv = 1.0 / (sumsq / x.len() as f32 + eps).sqrt();
    x.iter().enumerate().map(|(i, &v)| v * inv * w[i]).collect()
}

fn apply_partial_rope_neox(v: &mut [f32], pos: usize, rotary_dim: usize, rope_base: f32) {
    let rot_dim = (rotary_dim & !1).min(v.len());
    let half = rot_dim / 2;
    if half == 0 || rope_base <= 0.0 {
        return;
    }
    for r in 0..half {
        let inv_freq = 1.0 / rope_base.powf((2 * r) as f32 / rot_dim as f32);
        let theta = pos as f32 * inv_freq;
        let (s, c) = theta.sin_cos();
        let x0 = v[r];
        let x1 = v[r + half];
        v[r] = x0 * c - x1 * s;
        v[r + half] = x1 * c + x0 * s;
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_encoder_attn(
    qkv: &[f32],
    qk_norm: Option<(&[f32], &[f32], &[f32], &[f32], f32)>,
    t: usize,
    h: usize,
    hd: usize,
    valid_len: usize,
    rotary_dim: usize,
    rope_base: f32,
) -> Vec<f32> {
    let vlen = if valid_len == 0 || valid_len > t { t } else { valid_len };
    let d = h * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; t * d];
    for head in 0..h {
        let mut qs = Vec::with_capacity(t);
        let mut ks = Vec::with_capacity(vlen);
        let mut vs = Vec::with_capacity(vlen);
        for ti in 0..t {
            let base = ti * 3 * d + head * hd;
            let mut qv = qkv[base..base + hd].to_vec();
            if let Some((qw, qb, _, _, eps)) = qk_norm {
                qv = cpu_layernorm_vec(&qv, qw, Some(qb), eps);
            }
            apply_partial_rope_neox(&mut qv, ti, rotary_dim, rope_base);
            qs.push(qv);
        }
        for ki in 0..vlen {
            let kbase = ki * 3 * d + d + head * hd;
            let vbase = kbase + d;
            let mut kv = qkv[kbase..kbase + hd].to_vec();
            if let Some((_, _, kw, kb, eps)) = qk_norm {
                kv = cpu_layernorm_vec(&kv, kw, Some(kb), eps);
            }
            apply_partial_rope_neox(&mut kv, ki, rotary_dim, rope_base);
            ks.push(kv);
            vs.push(qkv[vbase..vbase + hd].to_vec());
        }
        for qi in 0..t {
            let scores: Vec<f32> = (0..vlen)
                .map(|ki| {
                    qs[qi]
                        .iter()
                        .zip(&ks[ki])
                        .map(|(&a, &b)| a * b)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for di in 0..hd {
                let mut acc = 0.0f32;
                for ki in 0..vlen {
                    acc += exps[ki] * vs[ki][di];
                }
                out[(qi * h + head) * hd + di] = acc / denom;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_gqa_causal_attn(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    t: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    hd: usize,
    offset: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    let hpg = n_q_heads / n_kv_heads;
    let mut out = vec![0.0f32; t * n_q_heads * hd];
    for ti in 0..t {
        let k_len = offset + ti + 1;
        for qh in 0..n_q_heads {
            let kvh = qh / hpg;
            let qbase = (ti * n_q_heads + qh) * hd;
            let scores: Vec<f32> = (0..k_len)
                .map(|kp| {
                    let kbase = (kp * n_kv_heads + kvh) * hd;
                    let mut dot = 0.0f32;
                    for di in 0..hd {
                        dot += q[qbase + di] * k_cache[kbase + di];
                    }
                    dot * scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for di in 0..hd {
                let mut acc = 0.0f32;
                for kp in 0..k_len {
                    let vbase = (kp * n_kv_heads + kvh) * hd;
                    acc += exps[kp] * v_cache[vbase + di];
                }
                out[qbase + di] = acc / denom;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_gate(
    x: &[f32],
    w_gate: &[f32],
    bias: &[f32],
    m: usize,
    e: usize,
    k: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
) -> (Vec<u32>, Vec<f32>) {
    let mut ids = vec![0u32; m * top_k];
    let mut wts = vec![0.0f32; m * top_k];
    for row in 0..m {
        let mut orig = vec![0.0f32; e];
        let mut biased = vec![0.0f32; e];
        for ex in 0..e {
            let mut dot = 0.0f32;
            for j in 0..k {
                dot += x[row * k + j] * w_gate[ex * k + j];
            }
            orig[ex] = sigmoid_f32(dot);
            biased[ex] = orig[ex] + bias[ex];
        }
        let mut chosen = Vec::with_capacity(top_k);
        for _ in 0..top_k {
            let mut best_e = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            let mut have = false;
            for ex in 0..e {
                if chosen.contains(&ex) {
                    continue;
                }
                if !have || biased[ex] > best_v {
                    best_v = biased[ex];
                    best_e = ex;
                    have = true;
                }
            }
            chosen.push(best_e);
        }
        let sum_orig: f32 = chosen.iter().map(|&ex| orig[ex]).sum();
        let inv = if top_k > 1 && norm_topk_prob {
            1.0 / (sum_orig + 1e-20)
        } else {
            1.0
        };
        for (slot, &ex) in chosen.iter().enumerate() {
            ids[row * top_k + slot] = ex as u32;
            wts[row * top_k + slot] = orig[ex] * inv * routed_scaling_factor;
        }
    }
    (ids, wts)
}

fn cpu_conv1d_k3(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t: usize,
    in_c: usize,
    out_c: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; t * out_c];
    for ti in 0..t {
        for oc in 0..out_c {
            let mut acc = bias.map_or(0.0, |b| b[oc]);
            for kk in 0..3isize {
                let src_t = ti as isize + kk - 1;
                if src_t >= 0 && (src_t as usize) < t {
                    for ic in 0..in_c {
                        acc += x[src_t as usize * in_c + ic]
                            * w[(oc * in_c + ic) * 3 + kk as usize];
                    }
                }
            }
            y[ti * out_c + oc] = acc;
        }
    }
    y
}

fn cpu_conv_transpose1d(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t: usize,
    in_c: usize,
    out_c: usize,
    factor: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; t * factor * out_c];
    for ti in 0..t {
        for r in 0..factor {
            let tout = ti * factor + r;
            for oc in 0..out_c {
                let mut acc = bias.map_or(0.0, |b| b[oc]);
                for ic in 0..in_c {
                    acc += x[ti * in_c + ic] * w[(ic * out_c + oc) * factor + r];
                }
                y[tout * out_c + oc] = acc;
            }
        }
    }
    y
}

fn cpu_argmax(logits: &[f32], m: usize, v: usize) -> Vec<u32> {
    (0..m)
        .map(|row| {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for i in 0..v {
                let val = logits[row * v + i];
                if val > best_v {
                    best_v = val;
                    best_i = i;
                }
            }
            best_i as u32
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ---------------------------------------------------------------------------
// Cross-platform pure-Rust contract verification tests (run on Linux & macOS)
// ---------------------------------------------------------------------------

#[test]
fn cpu_nvfp4_nibble_and_scale2_contract() {
    // One row, K=16 (8 packed bytes, 1 scale byte).
    let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let w_packed: Vec<u8> = (0..8u8).map(|j| j | ((j + 8) << 4)).collect();
    let scale_byte = 0x3C; // exp=7, man=4 => 1.5
    let scale2 = 0.125f32;
    let y = cpu_nvfp4_linear(&x, &w_packed, &[scale_byte], scale2, 1, 1, 16);
    let mut manual = 0.0f32;
    for j in 0..8usize {
        manual += fp4_e2m1_to_f32(j as u8) * x[2 * j];
        manual += fp4_e2m1_to_f32((j + 8) as u8) * x[2 * j + 1];
    }
    manual *= 1.5 * scale2;
    assert!((y[0] - manual).abs() < 1e-6);
}

#[test]
fn cpu_mamba_scan_multistep_matches_single_step_and_rollback() {
    let mut rng = Rng::new(42);
    let (t, h, dh, ng, ds) = (16, 4, 8, 2, 32);
    let x: Vec<f32> = (0..t * h * dh).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let b: Vec<f32> = (0..t * ng * ds).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let c: Vec<f32> = (0..t * ng * ds).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let dt: Vec<f32> = (0..t * h).map(|_| rng.f32_range(-1.0, 1.0)).collect();
    let a_log: Vec<f32> = (0..h).map(|i| ((i + 1) as f32).ln()).collect();
    let d_skip: Vec<f32> = (0..h).map(|_| rng.f32_range(0.5, 1.5)).collect();
    let dt_bias: Vec<f32> = (0..h).map(|_| rng.f32_range(-0.5, 0.5)).collect();

    let (y_full, st_full) = cpu_mamba_ssm_scan(
        &x, &b, &c, &dt, &a_log, &d_skip, &dt_bias, None, t, h, dh, ng, ds, 0.001, 100.0,
    );
    let mut st_inc = vec![0.0f32; h * dh * ds];
    let mut y_inc = Vec::new();
    for ti in 0..t {
        let (yt, st_next) = cpu_mamba_ssm_scan(
            &x[ti * h * dh..(ti + 1) * h * dh],
            &b[ti * ng * ds..(ti + 1) * ng * ds],
            &c[ti * ng * ds..(ti + 1) * ng * ds],
            &dt[ti * h..(ti + 1) * h],
            &a_log,
            &d_skip,
            &dt_bias,
            Some(&st_inc),
            1,
            h,
            dh,
            ng,
            ds,
            0.001,
            100.0,
        );
        y_inc.extend_from_slice(&yt);
        st_inc = st_next;
    }
    assert!(max_abs_diff(&y_full, &y_inc) < 1e-6);
    assert!(max_abs_diff(&st_full, &st_inc) < 1e-6);

    // Conv1d history rollback check.
    let (conv_dim, k_conv, keep) = (12, 4, 5);
    let inp: Vec<f32> = (0..t * conv_dim).map(|_| rng.f32_range(-1.0, 1.0)).collect();
    let st0: Vec<f32> = (0..3 * conv_dim).map(|_| rng.f32_range(-1.0, 1.0)).collect();
    let w: Vec<f32> = (0..conv_dim * k_conv).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let bias: Vec<f32> = (0..conv_dim).map(|_| rng.f32_range(-0.2, 0.2)).collect();
    let (_, _, hist) = cpu_mamba_conv1d_silu(&inp, &st0, &w, Some(&bias), t, conv_dim, k_conv, conv_dim, 0);
    let (_, st_keep, _) = cpu_mamba_conv1d_silu(&inp[..keep * conv_dim], &st0, &w, Some(&bias), keep, conv_dim, k_conv, conv_dim, 0);
    let rolled = &hist[keep * conv_dim..(keep + 3) * conv_dim];
    assert!(max_abs_diff(&st_keep, rolled) < 1e-7);
}

#[test]
fn cpu_moe_gate_partial_rope_and_gqa_invariants() {
    let mut rng = Rng::new(7);
    let (m, e, k, top_k) = (2, 128, 32, 6);
    let x: Vec<f32> = (0..m * k).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let wg: Vec<f32> = (0..e * k).map(|_| rng.f32_range(-0.3, 0.3)).collect();
    let bias: Vec<f32> = (0..e).map(|_| rng.f32_range(-0.2, 0.2)).collect();
    let (ids, wts) = cpu_moe_gate(&x, &wg, &bias, m, e, k, top_k, 2.5, true);
    for row in 0..m {
        let sum: f32 = wts[row * top_k..(row + 1) * top_k].iter().sum();
        assert!((sum - 2.5).abs() < 1e-5, "got sum={sum}");
        let mut uniq = ids[row * top_k..(row + 1) * top_k].to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), top_k);
    }

    // Partial RoPE preserves unrotated tail and relative dot products.
    let mut a: Vec<f32> = (0..64).map(|_| rng.f32_range(-1.0, 1.0)).collect();
    let mut b: Vec<f32> = (0..64).map(|_| rng.f32_range(-1.0, 1.0)).collect();
    let a_tail = a[32..].to_vec();
    let b_tail = b[32..].to_vec();
    let orig_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    apply_partial_rope_neox(&mut a, 13, 32, 10000.0);
    apply_partial_rope_neox(&mut b, 13, 32, 10000.0);
    let rot_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    assert!((orig_dot - rot_dot).abs() < 1e-4);
    assert_eq!(&a[32..], &a_tail[..]);
    assert_eq!(&b[32..], &b_tail[..]);

    // Causal GQA prefill vs single-step incremental equivalence.
    let (t, nq, nkv, hd) = (12, 8, 2, 16);
    let q: Vec<f32> = (0..t * nq * hd).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let kc: Vec<f32> = (0..t * nkv * hd).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let vc: Vec<f32> = (0..t * nkv * hd).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let full = cpu_gqa_causal_attn(&q, &kc, &vc, t, nq, nkv, hd, 0);
    for ti in 0..t {
        let step = cpu_gqa_causal_attn(
            &q[ti * nq * hd..(ti + 1) * nq * hd],
            &kc,
            &vc,
            1,
            nq,
            nkv,
            hd,
            ti,
        );
        assert!(max_abs_diff(&full[ti * nq * hd..(ti + 1) * nq * hd], &step) < 1e-6);
    }

    // GELU reference sanity check against known values.
    assert!((gelu_f32(0.0) - 0.0).abs() < 1e-6);
    assert!((gelu_f32(1.0) - 0.841_344_7).abs() < 1e-5);
    assert!((gelu_f32(-1.0) - (-0.158_655_25)).abs() < 1e-5);

    // Conv1d/ConvTranspose1d shape & argmax tie-breaking sanity check.
    let conv_out = cpu_conv1d_k3(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], Some(&[0.5]), 3, 1, 1);
    assert_eq!(conv_out, vec![3.5, 6.5, 5.5]);
    let ct_out = cpu_conv_transpose1d(&[2.0, 3.0], &[1.0, 5.0], Some(&[0.5]), 2, 1, 1, 2);
    assert_eq!(ct_out, vec![2.5, 10.5, 3.5, 15.5]);
    assert_eq!(cpu_argmax(&[1.0, 3.0, 3.0, 2.0], 1, 4), vec![1]);
}

#[test]
fn cpu_quantized_moe_norm_and_encoder_attn_contracts() {
    let mut rng = Rng::new(99);
    let (m, e, n_inter, k, top_k) = (2, 4, 16, 16, 2);
    let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();

    // NVFP4 MoE ReLU^2 non-negativity and zero-weight check.
    let w_up: Vec<u8> = (0..e * n_inter * (k / 2)).map(|_| rng.u8()).collect();
    let s_up: Vec<u8> = (0..e * n_inter * (k / 16)).map(|_| rng.finite_e4m3(false)).collect();
    let s2_up = vec![0.1f32; e];
    let w_dn: Vec<u8> = (0..e * k * (n_inter / 2)).map(|_| rng.u8()).collect();
    let s_dn: Vec<u8> = (0..e * k * (n_inter / 16)).map(|_| rng.finite_e4m3(false)).collect();
    let s2_dn = vec![0.1f32; e];
    let ids = vec![0u32, 1, 2, 3];
    let zero_wts = vec![0.0f32; m * top_k];
    let (h, y_zero) = cpu_nvfp4_moe_relu2(
        &x, &w_up, &s_up, &s2_up, &w_dn, &s_dn, &s2_dn, &ids, &zero_wts, m, n_inter, k, top_k,
    );
    assert!(h.iter().all(|&v| v >= 0.0));
    assert!(y_zero.iter().all(|&v| v == 0.0));

    // FP8 linear + MoE bias check.
    let w_fp8: Vec<u8> = (0..k * k).map(|_| rng.finite_e4m3(true)).collect();
    let bias = vec![0.25f32; k];
    let y_fp8 = cpu_fp8_linear(&x, &w_fp8, &[0.05], false, Some(&bias), m, k, k);
    let y_fp8_nb = cpu_fp8_linear(&x, &w_fp8, &[0.05], false, None, m, k, k);
    assert!(max_abs_diff(&y_fp8, &y_fp8_nb.iter().map(|v| v + 0.25).collect::<Vec<_>>()) < 1e-6);

    let wf_up: Vec<u8> = (0..e * n_inter * k).map(|_| rng.finite_e4m3(true)).collect();
    let wf_dn: Vec<u8> = (0..e * k * n_inter).map(|_| rng.finite_e4m3(true)).collect();
    let sf = vec![0.05f32; e];
    let (hf, yf) = cpu_fp8_moe_relu2(
        &x, &wf_up, &sf, &wf_dn, &sf, false, None, None, &ids, &vec![0.5f32; m * top_k], m, n_inter, k, top_k,
    );
    assert!(hf.iter().all(|&v| v >= 0.0));
    assert!(yf.iter().all(|v| v.is_finite()));

    // Dense linear, RMSNorm, LayerNorm, GatedRMSNorm, and EncoderAttn valid_len masking.
    let w_dense: Vec<f32> = (0..k * k).map(|_| rng.f32_range(-0.3, 0.3)).collect();
    let y_dense = cpu_linear(&x, &w_dense, Some(&bias), m, k, k);
    assert_eq!(y_dense.len(), m * k);
    let ones = vec![1.0f32; k];
    let zeros = vec![0.0f32; k];
    let rn = cpu_rmsnorm_vec(&x[..k], &ones, 1e-5);
    let rms_sq: f32 = rn.iter().map(|v| v * v).sum::<f32>() / k as f32;
    assert!((rms_sq - 1.0).abs() < 1e-3);
    let ln = cpu_layernorm_vec(&x[..k], &ones, Some(&zeros), 1e-5);
    let ln_mean: f32 = ln.iter().sum::<f32>() / k as f32;
    assert!(ln_mean.abs() < 1e-5);
    let gn = cpu_mamba_gated_rms_norm(&x, &x, &ones, m, k, k / 2, k, 0, 1e-5);
    assert!(gn.iter().all(|v| v.is_finite()));
    assert!((relu2_f32(-2.0) - 0.0).abs() < 1e-7);
    assert!((relu2_f32(3.0) - 9.0).abs() < 1e-7);

    let (t, h_enc, hd) = (6, 2, 8);
    let d = h_enc * hd;
    let qkv: Vec<f32> = (0..t * 3 * d).map(|_| rng.f32_range(-0.5, 0.5)).collect();
    let qw = vec![1.0f32; hd];
    let qb = vec![0.0f32; hd];
    let ea_valid = cpu_encoder_attn(&qkv, Some((&qw, &qb, &qw, &qb, 1e-5)), t, h_enc, hd, 4, 4, 10000.0);
    let mut qkv_perturbed = qkv.clone();
    for v in &mut qkv_perturbed[4 * 3 * d..] {
        *v += 10.0;
    }
    let ea_perturbed = cpu_encoder_attn(&qkv_perturbed, Some((&qw, &qb, &qw, &qb, 1e-5)), t, h_enc, hd, 4, 4, 10000.0);
    assert!(max_abs_diff(&ea_valid[..4 * d], &ea_perturbed[..4 * d]) < 1e-6);
}

// ---------------------------------------------------------------------------
// macOS Metal GPU parity tests
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use bf_metal::{Buffer, CommandQueue, ComputeEncoder, Device};
    use bf_models::nemotron::kernels::{NemotronKernels, QkNormBuffers};

    struct Ctx {
        device: Device,
        queue: CommandQueue,
        kernels: NemotronKernels,
    }

    impl Ctx {
        fn new() -> Self {
            let device = Device::system_default().expect("Metal device");
            let queue = device.new_command_queue().expect("command queue");
            let kernels = NemotronKernels::new(&device).expect("compile nemotron.metal");
            Self { device, queue, kernels }
        }

        fn run<F: FnOnce(&mut ComputeEncoder<'_>)>(&self, f: F) {
            let cb = self.queue.new_command_buffer().expect("cmd buf");
            {
                let mut enc = cb.new_compute_encoder().expect("encoder");
                f(&mut enc);
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed().expect("gpu exec");
        }

        fn buf_bf16(&self, vals: &[f32]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            self.device.new_buffer_with_bytes(&bytes).expect("buf bf16")
        }

        fn buf_f32(&self, vals: &[f32]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.device.new_buffer_with_bytes(&bytes).expect("buf f32")
        }

        fn buf_u8(&self, vals: &[u8]) -> Buffer {
            self.device.new_buffer_with_bytes(vals).expect("buf u8")
        }

        fn buf_u32(&self, vals: &[u32]) -> Buffer {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.device.new_buffer_with_bytes(&bytes).expect("buf u32")
        }

        fn out_buf(&self, bytes: usize) -> Buffer {
            self.device.new_buffer(bytes.max(4)).expect("out buf")
        }
    }

    fn read_bf16(buf: &Buffer, count: usize) -> Vec<f32> {
        buf.as_bytes()[..count * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()
    }

    fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        buf.as_bytes()[..count * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn read_u32(buf: &Buffer, count: usize) -> Vec<u32> {
        buf.as_bytes()[..count * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn gpu_nvfp4_linear_m1_and_m7_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(101);
        for &m in &[1usize, 7usize] {
            let (n, k) = (37, 128);
            let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-1.0, 1.0))).collect();
            let w: Vec<u8> = (0..n * (k / 2)).map(|_| rng.u8()).collect();
            let s: Vec<u8> = (0..n * (k / 16)).map(|_| rng.finite_e4m3(false)).collect();
            let scale2 = 0.05f32;
            let expected = cpu_nvfp4_linear(&x, &w, &s, scale2, m, n, k);

            let bx = ctx.buf_bf16(&x);
            let bw = ctx.buf_u8(&w);
            let bs = ctx.buf_u8(&s);
            let by = ctx.out_buf(m * n * 2);
            ctx.run(|enc| {
                ctx.kernels.nvfp4_linear_bf16(
                    enc, &bx, &bw, &bs, scale2, &by, m as u32, n as u32, k as u32,
                );
            });
            let got = read_bf16(&by, m * n);
            let diff = max_abs_diff(&expected, &got);
            assert!(diff < 2e-2, "nvfp4 linear m={m} max_abs={diff}");
        }
    }

    #[test]
    fn gpu_nvfp4_moe_relu2_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(202);
        let (m, e, n_inter, k, top_k) = (3, 8, 32, 64, 6);
        let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
        let w_up: Vec<u8> = (0..e * n_inter * (k / 2)).map(|_| rng.u8()).collect();
        let s_up: Vec<u8> = (0..e * n_inter * (k / 16)).map(|_| rng.finite_e4m3(false)).collect();
        let s2_up: Vec<f32> = (0..e).map(|_| rng.f32_range(0.02, 0.08)).collect();
        let w_dn: Vec<u8> = (0..e * k * (n_inter / 2)).map(|_| rng.u8()).collect();
        let s_dn: Vec<u8> = (0..e * k * (n_inter / 16)).map(|_| rng.finite_e4m3(false)).collect();
        let s2_dn: Vec<f32> = (0..e).map(|_| rng.f32_range(0.02, 0.08)).collect();
        let expert_ids: Vec<u32> = (0..m * top_k)
            .map(|i| ((i * 3 + 1) % e) as u32)
            .collect();
        let expert_weights: Vec<f32> = (0..m * top_k)
            .map(|i| 0.25 + (i % top_k) as f32 * 0.05)
            .collect();
        let (exp_h, exp_y) = cpu_nvfp4_moe_relu2(
            &x, &w_up, &s_up, &s2_up, &w_dn, &s_dn, &s2_dn,
            &expert_ids, &expert_weights, m, n_inter, k, top_k,
        );

        let bx = ctx.buf_bf16(&x);
        let bw_up = ctx.buf_u8(&w_up);
        let bs_up = ctx.buf_u8(&s_up);
        let bs2_up = ctx.buf_f32(&s2_up);
        let bw_dn = ctx.buf_u8(&w_dn);
        let bs_dn = ctx.buf_u8(&s_dn);
        let bs2_dn = ctx.buf_f32(&s2_dn);
        let bids = ctx.buf_u32(&expert_ids);
        let bwts = ctx.buf_f32(&expert_weights);
        let bh = ctx.out_buf(m * top_k * n_inter * 2);
        let by = ctx.out_buf(m * k * 2);
        ctx.run(|enc| {
            ctx.kernels.nvfp4_moe_up_relu2_bf16(
                enc, &bx, &bw_up, &bs_up, &bs2_up, &bids, &bh,
                m as u32, e as u32, n_inter as u32, k as u32, top_k as u32,
            );
            enc.memory_barrier_buffers();
            ctx.kernels.nvfp4_moe_down_combine_bf16(
                enc, &bh, &bw_dn, &bs_dn, &bs2_dn, &bids, &bwts, &by,
                m as u32, e as u32, k as u32, n_inter as u32, top_k as u32,
            );
        });
        let got_h = read_bf16(&bh, m * top_k * n_inter);
        let got_y = read_bf16(&by, m * k);
        assert!(max_abs_diff(&exp_h, &got_h) < 2e-2, "moe up diff");
        assert!(max_abs_diff(&exp_y, &got_y) < 2e-2, "moe down diff");
    }

    #[test]
    fn gpu_fp8_linear_and_moe_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(303);
        for &(m, per_row, with_bias) in &[(1usize, false, true), (9, true, true), (5, false, false)] {
            let (n, k) = (29, 67);
            let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
            let w: Vec<u8> = (0..n * k).map(|_| rng.finite_e4m3(true)).collect();
            let scales: Vec<f32> = if per_row {
                (0..n).map(|_| rng.f32_range(0.01, 0.05)).collect()
            } else {
                vec![0.03f32]
            };
            let bias: Vec<f32> = (0..n).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
            let expected = cpu_fp8_linear(
                &x, &w, &scales, per_row, with_bias.then_some(bias.as_slice()), m, n, k,
            );
            let bx = ctx.buf_bf16(&x);
            let bw = ctx.buf_u8(&w);
            let bs = ctx.buf_f32(&scales);
            let bb = ctx.buf_bf16(&bias);
            let by = ctx.out_buf(m * n * 2);
            ctx.run(|enc| {
                ctx.kernels.fp8_linear_bf16(
                    enc, &bx, &bw, &bs, per_row, with_bias.then_some(&bb), &by,
                    m as u32, n as u32, k as u32,
                );
            });
            let got = read_bf16(&by, m * n);
            let diff = max_abs_diff(&expected, &got);
            assert!(diff < 2e-2, "fp8 linear m={m} per_row={per_row} diff={diff}");
        }

        // FP8 MoE
        let (m, e, n_inter, k, top_k) = (2, 6, 20, 32, 4);
        let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.3, 0.3))).collect();
        let w_up: Vec<u8> = (0..e * n_inter * k).map(|_| rng.finite_e4m3(true)).collect();
        let s_up: Vec<f32> = (0..e * n_inter).map(|_| rng.f32_range(0.01, 0.04)).collect();
        let b_up: Vec<f32> = (0..e * n_inter).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let w_dn: Vec<u8> = (0..e * k * n_inter).map(|_| rng.finite_e4m3(true)).collect();
        let s_dn: Vec<f32> = (0..e * k).map(|_| rng.f32_range(0.01, 0.04)).collect();
        let b_dn: Vec<f32> = (0..e * k).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let ids: Vec<u32> = (0..m * top_k).map(|i| (i % e) as u32).collect();
        let wts: Vec<f32> = (0..m * top_k).map(|_| 0.25f32).collect();
        let (exp_h, exp_y) = cpu_fp8_moe_relu2(
            &x, &w_up, &s_up, &w_dn, &s_dn, true, Some(&b_up), Some(&b_dn),
            &ids, &wts, m, n_inter, k, top_k,
        );
        let (bx, bw_up, bs_up, bb_up) = (ctx.buf_bf16(&x), ctx.buf_u8(&w_up), ctx.buf_f32(&s_up), ctx.buf_bf16(&b_up));
        let (bw_dn, bs_dn, bb_dn) = (ctx.buf_u8(&w_dn), ctx.buf_f32(&s_dn), ctx.buf_bf16(&b_dn));
        let (bids, bwts) = (ctx.buf_u32(&ids), ctx.buf_f32(&wts));
        let bh = ctx.out_buf(m * top_k * n_inter * 2);
        let by = ctx.out_buf(m * k * 2);
        ctx.run(|enc| {
            ctx.kernels.fp8_moe_up_relu2_bf16(
                enc, &bx, &bw_up, &bs_up, true, Some(&bb_up), &bids, &bh,
                m as u32, e as u32, n_inter as u32, k as u32, top_k as u32,
            );
            enc.memory_barrier_buffers();
            ctx.kernels.fp8_moe_down_combine_bf16(
                enc, &bh, &bw_dn, &bs_dn, true, Some(&bb_dn), &bids, &bwts, &by,
                m as u32, e as u32, k as u32, n_inter as u32, top_k as u32,
            );
        });
        assert!(max_abs_diff(&exp_h, &read_bf16(&bh, m * top_k * n_inter)) < 2e-2);
        assert!(max_abs_diff(&exp_y, &read_bf16(&by, m * k)) < 2e-2);
    }

    #[test]
    fn gpu_bf16_and_f32_linear_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(404);
        for &m in &[1usize, 5, 35] {
            let (n, k) = (39, 72);
            let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
            let w: Vec<f32> = (0..n * k).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
            let b: Vec<f32> = (0..n).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
            let expected = cpu_linear(&x, &w, Some(&b), m, n, k);
            let (bx, bw, bb, by) = (ctx.buf_bf16(&x), ctx.buf_bf16(&w), ctx.buf_bf16(&b), ctx.out_buf(m * n * 2));
            ctx.run(|enc| {
                ctx.kernels.bf16_linear_bf16(enc, &bx, &bw, Some(&bb), &by, m as u32, n as u32, k as u32);
            });
            let diff = max_abs_diff(&expected, &read_bf16(&by, m * n));
            assert!(diff < 2e-2, "bf16 linear m={m} diff={diff}");
        }
        let (m, n, k) = (11, 25, 44);
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32_range(-0.5, 0.5)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.f32_range(-0.5, 0.5)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.f32_range(-0.5, 0.5)).collect();
        let expected = cpu_linear(&x, &w, Some(&b), m, n, k);
        let (bx, bw, bb, by) = (ctx.buf_f32(&x), ctx.buf_f32(&w), ctx.buf_f32(&b), ctx.out_buf(m * n * 4));
        ctx.run(|enc| {
            ctx.kernels.f32_linear_f32(enc, &bx, &bw, Some(&bb), &by, m as u32, n as u32, k as u32);
        });
        assert!(max_abs_diff(&expected, &read_f32(&by, m * n)) < 1e-4);
    }

    #[test]
    fn gpu_mamba_conv_scan_and_gated_rms_norm_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(505);
        let (t, h, dh, ng, ds, k_conv) = (16, 8, 8, 2, 128, 4);
        let inter_dim = h * dh;
        let bc_dim = ng * ds;
        let conv_dim = inter_dim + 2 * bc_dim;
        let in_proj_dim = inter_dim + conv_dim + h;

        let in_proj: Vec<f32> = (0..t * in_proj_dim).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let state0: Vec<f32> = (0..3 * conv_dim).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let conv_w: Vec<f32> = (0..conv_dim * k_conv).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
        let conv_b: Vec<f32> = (0..conv_dim).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let (exp_conv, exp_cst, exp_hist) = cpu_mamba_conv1d_silu(
            &in_proj, &state0, &conv_w, Some(&conv_b), t, conv_dim, k_conv, in_proj_dim, inter_dim,
        );

        let b_in = ctx.buf_bf16(&in_proj);
        let b_st0 = ctx.buf_bf16(&state0);
        let b_cw = ctx.buf_bf16(&conv_w);
        let b_cb = ctx.buf_bf16(&conv_b);
        let b_cout = ctx.out_buf(t * conv_dim * 2);
        let b_cst_out = ctx.out_buf(3 * conv_dim * 2);
        let b_hist = ctx.out_buf((3 + t) * conv_dim * 2);
        ctx.run(|enc| {
            ctx.kernels.mamba_conv1d_silu_bf16(
                enc, &b_in, &b_st0, &b_cw, Some(&b_cb), &b_cout, &b_cst_out, Some(&b_hist),
                t as u32, conv_dim as u32, k_conv as u32, in_proj_dim as u32, inter_dim as u32,
            );
        });
        assert!(max_abs_diff(&exp_conv, &read_bf16(&b_cout, t * conv_dim)) < 2e-2);
        assert!(max_abs_diff(&exp_cst, &read_bf16(&b_cst_out, 3 * conv_dim)) < 1e-4);
        assert!(max_abs_diff(&exp_hist, &read_bf16(&b_hist, (3 + t) * conv_dim)) < 1e-4);

        // SSM scan: multi-step T=16 vs 16x single-step T=1 state equivalence (< 1e-4)
        let x: Vec<f32> = (0..t * inter_dim).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let bb: Vec<f32> = (0..t * bc_dim).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let cc: Vec<f32> = (0..t * bc_dim).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let dt: Vec<f32> = (0..t * h).map(|_| round_bf16(rng.f32_range(-1.0, 1.0))).collect();
        let a_log: Vec<f32> = (0..h).map(|i| ((i + 1) as f32).ln()).collect();
        let d_skip: Vec<f32> = (0..h).map(|_| rng.f32_range(0.5, 1.5)).collect();
        let dt_bias: Vec<f32> = (0..h).map(|_| rng.f32_range(-0.5, 0.5)).collect();
        let (exp_y, exp_st) = cpu_mamba_ssm_scan(
            &x, &bb, &cc, &dt, &a_log, &d_skip, &dt_bias, None, t, h, dh, ng, ds, 0.001, 100.0,
        );
        let (bx, bbb, bcc, bdt) = (ctx.buf_bf16(&x), ctx.buf_bf16(&bb), ctx.buf_bf16(&cc), ctx.buf_bf16(&dt));
        let (ba, bd, bdb) = (ctx.buf_f32(&a_log), ctx.buf_f32(&d_skip), ctx.buf_f32(&dt_bias));
        let by_full = ctx.out_buf(t * inter_dim * 2);
        let bst_full = ctx.out_buf(h * dh * ds * 4);
        ctx.run(|enc| {
            ctx.kernels.mamba_ssm_scan_split_f32(
                enc, &bx, &bbb, &bcc, &bdt, &ba, &bd, &bdb, None, &by_full, &bst_full,
                t as u32, h as u32, dh as u32, ng as u32, ds as u32, 0.001, 100.0,
            );
        });
        let got_y_full = read_bf16(&by_full, t * inter_dim);
        let got_st_full = read_f32(&bst_full, h * dh * ds);
        assert!(max_abs_diff(&exp_y, &got_y_full) < 2e-2);
        assert!(max_abs_diff(&exp_st, &got_st_full) < 1e-4);

        let bst_inc = ctx.buf_f32(&vec![0.0f32; h * dh * ds]);
        let mut inc_y = Vec::new();
        for ti in 0..t {
            let x1 = ctx.buf_bf16(&x[ti * inter_dim..(ti + 1) * inter_dim]);
            let b1 = ctx.buf_bf16(&bb[ti * bc_dim..(ti + 1) * bc_dim]);
            let c1 = ctx.buf_bf16(&cc[ti * bc_dim..(ti + 1) * bc_dim]);
            let dt1 = ctx.buf_bf16(&dt[ti * h..(ti + 1) * h]);
            let y1 = ctx.out_buf(inter_dim * 2);
            ctx.run(|enc| {
                ctx.kernels.mamba_ssm_scan_split_f32(
                    enc, &x1, &b1, &c1, &dt1, &ba, &bd, &bdb, Some(&bst_inc), &y1, &bst_inc,
                    1, h as u32, dh as u32, ng as u32, ds as u32, 0.001, 100.0,
                );
            });
            inc_y.extend_from_slice(&read_bf16(&y1, inter_dim));
        }
        let got_st_inc = read_f32(&bst_inc, h * dh * ds);
        assert!(max_abs_diff(&got_st_full, &got_st_inc) < 1e-4);
        assert!(max_abs_diff(&got_y_full, &inc_y) < 1e-2);

        // GatedRMSNorm
        let (width, group_size) = (64, 32);
        let gx: Vec<f32> = (0..t * width).map(|_| round_bf16(rng.f32_range(-1.0, 1.0))).collect();
        let gw: Vec<f32> = (0..width).map(|_| round_bf16(rng.f32_range(0.5, 1.5))).collect();
        let exp_gn = cpu_mamba_gated_rms_norm(&gx, &in_proj, &gw, t, width, group_size, in_proj_dim, 0, 1e-5);
        let (bgx, bgw, bgy) = (ctx.buf_bf16(&gx), ctx.buf_bf16(&gw), ctx.out_buf(t * width * 2));
        ctx.run(|enc| {
            ctx.kernels.mamba_gated_rms_norm_bf16(
                enc, &bgx, &b_in, &bgw, &bgy, t as u32, width as u32, group_size as u32,
                in_proj_dim as u32, 0, 1e-5,
            );
        });
        assert!(max_abs_diff(&exp_gn, &read_bf16(&bgy, t * width)) < 2e-2);
    }

    #[test]
    fn gpu_encoder_attn_qk_norm_partial_rope_and_gqa_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(606);
        let (t, h, hd, valid_len, rotary_dim, rope_base) = (19, 4, 80, 15, 40, 10000.0);
        let d = h * hd;
        let qkv: Vec<f32> = (0..t * 3 * d).map(|_| round_bf16(rng.f32_range(-0.8, 0.8))).collect();
        let qw: Vec<f32> = (0..hd).map(|_| round_bf16(rng.f32_range(0.5, 1.5))).collect();
        let qb: Vec<f32> = (0..hd).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let kw: Vec<f32> = (0..hd).map(|_| round_bf16(rng.f32_range(0.5, 1.5))).collect();
        let kb: Vec<f32> = (0..hd).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let expected = cpu_encoder_attn(
            &qkv, Some((&qw, &qb, &kw, &kb, 1e-5)), t, h, hd, valid_len, rotary_dim, rope_base,
        );
        let (bqkv, bqw, bqb, bkw, bkb) = (
            ctx.buf_bf16(&qkv), ctx.buf_bf16(&qw), ctx.buf_bf16(&qb), ctx.buf_bf16(&kw), ctx.buf_bf16(&kb),
        );
        let bout = ctx.out_buf(t * d * 2);
        ctx.run(|enc| {
            ctx.kernels.encoder_attn_bf16(
                enc,
                &bqkv,
                Some(QkNormBuffers { q_weight: &bqw, q_bias: &bqb, k_weight: &bkw, k_bias: &bkb, eps: 1e-5 }),
                &bout,
                t as u32, h as u32, hd as u32, valid_len as u32, rotary_dim as u32, rope_base,
            );
        });
        assert!(max_abs_diff(&expected, &read_bf16(&bout, t * d)) < 2e-2);

        // FP32 encoder attention
        let (fqkv, fqw, fqb, fkw, fkb) = (
            ctx.buf_f32(&qkv), ctx.buf_f32(&qw), ctx.buf_f32(&qb), ctx.buf_f32(&kw), ctx.buf_f32(&kb),
        );
        let fout = ctx.out_buf(t * d * 4);
        ctx.run(|enc| {
            ctx.kernels.encoder_attn_f32(
                enc,
                &fqkv,
                Some(QkNormBuffers { q_weight: &fqw, q_bias: &fqb, k_weight: &fkw, k_bias: &fkb, eps: 1e-5 }),
                &fout,
                t as u32, h as u32, hd as u32, valid_len as u32, rotary_dim as u32, rope_base,
            );
        });
        assert!(max_abs_diff(&expected, &read_f32(&fout, t * d)) < 1e-4);

        // Causal GQA 32Q / 2KV, HD=128, no RoPE: prefill T=17 + decode T=1 + verify T=4
        let (t_pre, t_dec, t_ver, nq, nkv, ghd) = (17, 1, 4, 32, 2, 128);
        let max_seq = t_pre + t_dec + t_ver;
        let q_all: Vec<f32> = (0..max_seq * nq * ghd).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
        let k_all: Vec<f32> = (0..max_seq * nkv * ghd).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
        let v_all: Vec<f32> = (0..max_seq * nkv * ghd).map(|_| round_bf16(rng.f32_range(-0.4, 0.4))).collect();
        let exp_all = cpu_gqa_causal_attn(&q_all, &k_all, &v_all, max_seq, nq, nkv, ghd, 0);

        let k_cache = ctx.out_buf(max_seq * nkv * ghd * 2);
        let v_cache = ctx.out_buf(max_seq * nkv * ghd * 2);
        let q_pre = ctx.buf_bf16(&q_all[..t_pre * nq * ghd]);
        let k_pre = ctx.buf_bf16(&k_all[..t_pre * nkv * ghd]);
        let v_pre = ctx.buf_bf16(&v_all[..t_pre * nkv * ghd]);
        let o_pre = ctx.out_buf(t_pre * nq * ghd * 2);
        ctx.run(|enc| {
            ctx.kernels.gqa_causal_attn_bf16(
                enc, &q_pre, &k_pre, &v_pre, &k_cache, &v_cache, &o_pre,
                t_pre as u32, nq as u32, nkv as u32, ghd as u32, 0, max_seq as u32,
            );
        });
        assert!(max_abs_diff(&exp_all[..t_pre * nq * ghd], &read_bf16(&o_pre, t_pre * nq * ghd)) < 2e-2);

        let d0 = t_pre;
        let q_dec = ctx.buf_bf16(&q_all[d0 * nq * ghd..(d0 + t_dec) * nq * ghd]);
        let k_dec = ctx.buf_bf16(&k_all[d0 * nkv * ghd..(d0 + t_dec) * nkv * ghd]);
        let v_dec = ctx.buf_bf16(&v_all[d0 * nkv * ghd..(d0 + t_dec) * nkv * ghd]);
        let o_dec = ctx.out_buf(t_dec * nq * ghd * 2);
        ctx.run(|enc| {
            ctx.kernels.gqa_causal_attn_bf16(
                enc, &q_dec, &k_dec, &v_dec, &k_cache, &v_cache, &o_dec,
                t_dec as u32, nq as u32, nkv as u32, ghd as u32, d0 as u32, max_seq as u32,
            );
        });
        assert!(max_abs_diff(&exp_all[d0 * nq * ghd..(d0 + t_dec) * nq * ghd], &read_bf16(&o_dec, t_dec * nq * ghd)) < 2e-2);

        let v0 = d0 + t_dec;
        let q_ver = ctx.buf_bf16(&q_all[v0 * nq * ghd..(v0 + t_ver) * nq * ghd]);
        let k_ver = ctx.buf_bf16(&k_all[v0 * nkv * ghd..(v0 + t_ver) * nkv * ghd]);
        let v_ver = ctx.buf_bf16(&v_all[v0 * nkv * ghd..(v0 + t_ver) * nkv * ghd]);
        let o_ver = ctx.out_buf(t_ver * nq * ghd * 2);
        ctx.run(|enc| {
            ctx.kernels.gqa_causal_attn_bf16(
                enc, &q_ver, &k_ver, &v_ver, &k_cache, &v_cache, &o_ver,
                t_ver as u32, nq as u32, nkv as u32, ghd as u32, v0 as u32, max_seq as u32,
            );
        });
        assert!(max_abs_diff(&exp_all[v0 * nq * ghd..], &read_bf16(&o_ver, t_ver * nq * ghd)) < 2e-2);
    }

    #[test]
    fn gpu_moe_gate_convs_norms_and_argmax_parity() {
        let ctx = Ctx::new();
        let mut rng = Rng::new(707);
        let (m, e, k, top_k) = (3, 128, 64, 6);
        let x: Vec<f32> = (0..m * k).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let wg: Vec<f32> = (0..e * k).map(|_| rng.f32_range(-0.3, 0.3)).collect();
        let bias: Vec<f32> = (0..e).map(|_| rng.f32_range(-0.2, 0.2)).collect();
        let (exp_ids, exp_wts) = cpu_moe_gate(&x, &wg, &bias, m, e, k, top_k, 2.5, true);
        let (bx, bwg, bb) = (ctx.buf_bf16(&x), ctx.buf_f32(&wg), ctx.buf_f32(&bias));
        let bids = ctx.out_buf(m * top_k * 4);
        let bwts = ctx.out_buf(m * top_k * 4);
        ctx.run(|enc| {
            ctx.kernels.moe_gate_f32(
                enc, &bx, &bwg, &bb, &bids, &bwts,
                m as u32, e as u32, k as u32, top_k as u32, 2.5, true,
            );
        });
        assert_eq!(read_u32(&bids, m * top_k), exp_ids);
        assert!(max_abs_diff(&exp_wts, &read_f32(&bwts, m * top_k)) < 1e-4);

        // Conv1d k=3 pad=1 & ConvTranspose1d
        let (t, ic, oc, factor) = (9, 12, 16, 4);
        let cx: Vec<f32> = (0..t * ic).map(|_| round_bf16(rng.f32_range(-0.5, 0.5))).collect();
        let cw: Vec<f32> = (0..oc * ic * 3).map(|_| round_bf16(rng.f32_range(-0.3, 0.3))).collect();
        let cb: Vec<f32> = (0..oc).map(|_| round_bf16(rng.f32_range(-0.2, 0.2))).collect();
        let exp_c1 = cpu_conv1d_k3(&cx, &cw, Some(&cb), t, ic, oc);
        let (bcx, bcw, bcb, bcy) = (ctx.buf_bf16(&cx), ctx.buf_bf16(&cw), ctx.buf_bf16(&cb), ctx.out_buf(t * oc * 2));
        ctx.run(|enc| {
            ctx.kernels.conv1d_k3_bf16(enc, &bcx, &bcw, Some(&bcb), &bcy, t as u32, ic as u32, oc as u32);
        });
        assert!(max_abs_diff(&exp_c1, &read_bf16(&bcy, t * oc)) < 2e-2);

        let ctw: Vec<f32> = (0..ic * oc * factor).map(|_| rng.f32_range(-0.3, 0.3)).collect();
        let exp_ct = cpu_conv_transpose1d(&cx, &ctw, Some(&cb), t, ic, oc, factor);
        let (fcx, fctw, fcb, fcy) = (ctx.buf_f32(&cx), ctx.buf_f32(&ctw), ctx.buf_f32(&cb), ctx.out_buf(t * factor * oc * 4));
        ctx.run(|enc| {
            ctx.kernels.conv_transpose1d_f32(
                enc, &fcx, &fctw, Some(&fcb), &fcy, t as u32, ic as u32, oc as u32, factor as u32,
            );
        });
        assert!(max_abs_diff(&exp_ct, &read_f32(&fcy, t * factor * oc)) < 1e-4);

        // RMSNorm, LayerNorm, GELU, ReLU2, argmax
        let d = 64;
        let nw: Vec<f32> = (0..d).map(|_| round_bf16(rng.f32_range(0.5, 1.5))).collect();
        let nb: Vec<f32> = (0..d).map(|_| round_bf16(rng.f32_range(-0.3, 0.3))).collect();
        let exp_rms: Vec<f32> = (0..m).flat_map(|r| cpu_rmsnorm_vec(&x[r * k..(r + 1) * k], &nw, 1e-5)).collect();
        let exp_ln: Vec<f32> = (0..m).flat_map(|r| cpu_layernorm_vec(&x[r * k..(r + 1) * k], &nw, Some(&nb), 1e-5)).collect();
        let exp_gelu: Vec<f32> = x.iter().map(|&v| gelu_f32(v)).collect();
        let exp_r2: Vec<f32> = x.iter().map(|&v| relu2_f32(v)).collect();
        let (bnw, bnb) = (ctx.buf_bf16(&nw), ctx.buf_bf16(&nb));
        let (by_rms, by_ln, by_gelu, by_r2) = (
            ctx.out_buf(m * k * 2), ctx.out_buf(m * k * 2), ctx.out_buf(m * k * 2), ctx.out_buf(m * k * 2),
        );
        ctx.run(|enc| {
            ctx.kernels.rmsnorm_bf16(enc, &bx, &bnw, &by_rms, m as u32, k as u32, 1e-5);
            ctx.kernels.layernorm_bf16(enc, &bx, &bnw, Some(&bnb), &by_ln, m as u32, k as u32, 1e-5);
            ctx.kernels.gelu_bf16(enc, &bx, &by_gelu, (m * k) as u32);
            ctx.kernels.relu2_bf16(enc, &bx, &by_r2, (m * k) as u32);
        });
        assert!(max_abs_diff(&exp_rms, &read_bf16(&by_rms, m * k)) < 2e-2);
        assert!(max_abs_diff(&exp_ln, &read_bf16(&by_ln, m * k)) < 2e-2);
        assert!(max_abs_diff(&exp_gelu, &read_bf16(&by_gelu, m * k)) < 2e-2);
        assert!(max_abs_diff(&exp_r2, &read_bf16(&by_r2, m * k)) < 2e-2);

        let v = 1029;
        let logits: Vec<f32> = (0..m * v).map(|_| round_bf16(rng.f32_range(-10.0, 10.0))).collect();
        let exp_am = cpu_argmax(&logits, m, v);
        let bl = ctx.buf_bf16(&logits);
        let bam = ctx.out_buf(m * 4);
        ctx.run(|enc| {
            ctx.kernels.argmax_bf16(enc, &bl, &bam, m as u32, v as u32);
        });
        assert_eq!(read_u32(&bam, m), exp_am);
    }
}
