//! Metal kernel compilation / GPU numerical accuracy tests and pure-Rust
//! layout tests for DeepSeek-V4.1-Flash.

use bf_models::deepseek_v41::{
    DeepSeekLayerWeights, LayerKvCache, LayerKvLayout, SharedLayerState, dspark_prefix,
    layer_tensor_name,
};
use bf_weights::DeepSeekV41TextConfig;

fn test_cfg() -> DeepSeekV41TextConfig {
    let mut c = DeepSeekV41TextConfig::default();
    c.compress_ratios = vec![0, 0]
        .into_iter()
        .chain(std::iter::repeat_n(2, 18))
        .chain(std::iter::repeat_n(1, 20))
        .collect();
    c.kv_source_layer_ids = vec![2, 8, 14, 20];
    c.index_source_layer_ids = vec![2, 8, 14, 20, 24, 28, 32, 36];
    c.engram_layer_ids = vec![1, 14];
    c
}

#[test]
fn pure_rust_layer_cache_and_tensor_names() {
    let cfg = test_cfg();
    let l0 = LayerKvCache::layout_for(&cfg, 0, 4096);
    assert_eq!(l0.ratio, 0);
    assert_eq!(l0.attn_ratio, 0);
    assert!(!l0.is_kv_source && !l0.is_index_source);
    assert_eq!(l0.max_comp, 0);

    let l2 = LayerKvLayout::for_layer(&cfg, 2, 4096);
    assert_eq!(l2.ratio, 2);
    assert!(l2.has_compressor && l2.has_indexer);
    assert_eq!(l2.max_comp, 4096 / 2 + 1);

    let l24 = LayerKvLayout::for_layer(&cfg, 24, 4096);
    assert_eq!(l24.ratio, 0);
    assert_eq!(l24.attn_ratio, 1);
    assert!(!l24.is_kv_source && l24.is_index_source);

    let mut shared = SharedLayerState::new();
    shared.comp_len = 7;
    shared.index_len = 9;
    shared.reset();
    assert_eq!(shared.comp_len, 0);
    assert_eq!(shared.index_len, 0);
    assert!(shared.kv.is_none() && shared.index_k.is_none() && shared.idx.is_none());

    assert_eq!(
        layer_tensor_name(14, "attn.compressor.wkv.weight"),
        "language_model.layers.14.attn.compressor.wkv.weight"
    );
    assert_eq!(dspark_prefix(2), "language_model.mtp.2");
    assert_eq!(
        DeepSeekLayerWeights::tensor_name(0, "ffn.experts.w1.scales"),
        "language_model.layers.0.ffn.experts.w1.scales"
    );
}

#[cfg(target_os = "macos")]
mod gpu {
    use bf_metal::{CommandQueue, Device};
    use bf_models::deepseek_v41::{
        DeepSeekKernels, MlaDsaKernels, compute_yarn_rope_table,
    };
    use bf_weights::pack_e8m0_rows;
    use half::bf16;

    fn device() -> Device {
        Device::system_default().expect("Metal device")
    }

    fn run_gpu<F>(queue: &CommandQueue, f: F)
    where
        F: FnOnce(&mut bf_metal::ComputeEncoder<'_>),
    {
        let cb = queue.new_command_buffer().unwrap();
        {
            let mut enc = cb.new_compute_encoder().unwrap();
            f(&mut enc);
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed().unwrap();
    }

    fn encode_bf16(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()
    }

    fn encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn decode_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn encode_u32(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn decode_u32(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn encode_i32(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn decode_i32(bytes: &[u8]) -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
        let diff = max_abs_diff(a, b);
        assert!(diff <= tol, "{what}: max_abs_diff={diff} > {tol}");
    }

    fn assert_close_rel(a: &[f32], b: &[f32], rel: f32, what: &str) {
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0.0f32;
        let mut max_val = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
            max_val = max_val.max(x.abs()).max(y.abs());
        }
        let tol = rel * max_val.max(1.0);
        assert!(
            max_diff <= tol,
            "{what}: max_abs_diff={max_diff} > rel_tol={tol} (max_val={max_val})"
        );
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let x = x as f64;
            let y = y as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    fn encode_scalar_mxfp8(
        k: &DeepSeekKernels,
        enc: &mut bf_metal::ComputeEncoder<'_>,
        x: &bf_metal::Buffer,
        w: &bf_metal::Buffer,
        s: &bf_metal::Buffer,
        y: &bf_metal::Buffer,
        t: u32,
        n: u32,
        kk: u32,
    ) {
        enc.set_pipeline(&k.mxfp8_linear_bf16);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, 0);
        enc.set_buffer(2, s, 0);
        enc.set_buffer(3, y, 0);
        enc.set_bytes(4, &t.to_le_bytes());
        enc.set_bytes(5, &n.to_le_bytes());
        enc.set_bytes(6, &kk.to_le_bytes());
        enc.dispatch_threadgroups(
            (n as usize, (t as usize).div_ceil(8), 1),
            (32, 1, 1),
        );
    }

    fn lcg_f32(n: usize, seed: u32, amp: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((x >> 8) as f32) / 16_777_216.0;
            out.push((u * 2.0 - 1.0) * amp);
        }
        out
    }

    fn fp8_to_f32(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let a = b & 0x7F;
        let exp = a >> 3;
        let mant = a & 7;
        let v = if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else if exp == 15 && mant == 7 {
            f32::NAN
        } else {
            ((8 + mant) as f32) * 2.0f32.powi(exp as i32 - 10)
        };
        sign * v
    }

    fn fp4_to_f32(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[(nib & 7) as usize];
        if nib & 8 != 0 { -v } else { v }
    }

    fn e8m0_to_f32(s: u8) -> f32 {
        f32::from_bits((s as u32) << 23)
    }

    fn round_e4m3(v: f32) -> f32 {
        let a = v.abs().min(448.0);
        let bits = a.to_bits();
        let e = ((bits >> 23) & 0xFF) as i32 - 127 - 3;
        let step_exp = e.max(-9);
        let step = f32::from_bits(((step_exp + 127) as u32) << 23);
        let q = ((a / step).round_ties_even() * step).min(448.0);
        if v < 0.0 { -q } else { q }
    }

    fn round_fp4_e2m1(v: f32) -> f32 {
        let a = v.abs();
        let mut qa = 0.0f32;
        if a > 0.25 {
            qa = 0.5;
        }
        if a >= 0.75 {
            qa = 1.0;
        }
        if a > 1.25 {
            qa = 1.5;
        }
        if a >= 1.75 {
            qa = 2.0;
        }
        if a > 2.5 {
            qa = 3.0;
        }
        if a >= 3.5 {
            qa = 4.0;
        }
        if a > 5.0 {
            qa = 6.0;
        }
        if v < 0.0 { -qa } else { qa }
    }

    fn act_quant_fp4_gs16_e4m3_ref(vals: &[f32]) -> Vec<f32> {
        assert_eq!(vals.len() % 16, 0);
        let mut out = Vec::with_capacity(vals.len());
        let minimum = 6.0f32 / 512.0;
        for g in vals.chunks_exact(16) {
            let amax = g
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(minimum);
            let scale = round_e4m3(amax / 6.0);
            for &v in g {
                let scaled = (v / scale).clamp(-6.0, 6.0);
                let q = round_fp4_e2m1(scaled) * scale;
                out.push(bf16::from_f32(q).to_f32());
            }
        }
        out
    }

    fn act_quant_fp4_gs32_e8m0_ref(vals: &[f32]) -> Vec<f32> {
        assert_eq!(vals.len() % 32, 0);
        let mut out = Vec::with_capacity(vals.len());
        let floor = 6.0f32 * 2.0f32.powi(-126);
        for g in vals.chunks_exact(32) {
            let amax = g
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(floor);
            let ratio = amax / 6.0;
            let bits = ratio.to_bits();
            let exp = ((bits >> 23) & 0xFF) as i32 - 127
                + i32::from((bits & 0x7FFFFF) != 0);
            let scale = f32::from_bits(((exp + 127) as u32) << 23);
            for &v in g {
                let scaled = (v / scale).clamp(-6.0, 6.0);
                let q = round_fp4_e2m1(scaled) * scale;
                out.push(bf16::from_f32(q).to_f32());
            }
        }
        out
    }

    fn unpack_fp4_gs32_e8m0_rows(
        packed: &[u8],
        rows: usize,
        k: usize,
    ) -> Vec<f32> {
        assert_eq!(k % 32, 0);
        let row_bytes = k / 2 + k / 32;
        assert!(packed.len() >= rows * row_bytes);
        let mut out = Vec::with_capacity(rows * k);
        for r in 0..rows {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            for d in 0..k {
                let byte = row[d / 2];
                let nib = if d % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let scale = e8m0_to_f32(row[k / 2 + d / 32]);
                out.push(fp4_to_f32(nib) * scale);
            }
        }
        out
    }

    fn assert_fp4_unpack_matches_act_quant(
        d: &Device,
        queue: &CommandQueue,
        mla: &MlaDsaKernels,
        x: &[f32],
        rows: usize,
        k: usize,
        dst_row_offset: usize,
        what: &str,
    ) {
        let row_bytes = k / 2 + k / 32;
        let xb = d.new_buffer_with_bytes(&encode_bf16(x)).unwrap();
        let yb = d.new_buffer(rows * k * 2).unwrap();
        run_gpu(queue, |enc| {
            mla.act_quant_fp4_gs32_e8m0(
                enc,
                &xb,
                &yb,
                rows as u32,
                k as u32,
            );
        });

        let prefix = vec![0xA5u8; dst_row_offset * row_bytes];
        let packed_len = (dst_row_offset + rows) * row_bytes + 7;
        let mut packed_init = prefix.clone();
        packed_init.resize(packed_len, 0x5Au8);
        let pb = d.new_buffer_with_bytes(&packed_init).unwrap();
        run_gpu(queue, |enc| {
            mla.pack_fp4_gs32_e8m0_at(
                enc,
                &xb,
                &pb,
                dst_row_offset * row_bytes,
                rows as u32,
                k as u32,
            );
        });
        let packed = pb.as_bytes();
        assert_eq!(
            &packed[..prefix.len()],
            prefix.as_slice(),
            "{what}: destination prefix modified"
        );
        let end = (dst_row_offset + rows) * row_bytes;
        assert!(
            packed[end..].iter().all(|&b| b == 0x5A),
            "{what}: destination trailing bytes modified"
        );
        let unpacked =
            unpack_fp4_gs32_e8m0_rows(&packed[prefix.len()..end], rows, k);
        assert_eq!(
            encode_bf16(&unpacked).as_slice(),
            yb.as_bytes(),
            "{what}: unpacked packed FP4 bits differ from act_quant"
        );
    }

    fn act_quant_group_ref(vals: &[f32]) -> Vec<f32> {
        assert_eq!(vals.len() % 32, 0);
        let mut out = Vec::with_capacity(vals.len());
        for g in vals.chunks_exact(32) {
            let amax = g
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(1e-4);
            let scale_bits = (amax * (1.0 / 448.0)).to_bits();
            let scale_exp = ((scale_bits >> 23) & 0xFF) as i32 - 127
                + i32::from((scale_bits & 0x7FFFFF) != 0);
            let scale = f32::from_bits(((scale_exp + 127) as u32) << 23);
            for &v in g {
                let scaled = (v / scale).clamp(-448.0, 448.0);
                let q = round_e4m3(scaled) * scale;
                out.push(bf16::from_f32(q).to_f32());
            }
        }
        out
    }

    #[test]
    fn all_metal_sources_compile() {
        let d = device();
        let _kernels = DeepSeekKernels::new(&d).expect("quant_linear + ops compile");
        let _mla = MlaDsaKernels::new(&d).expect("mla_dsa.metal compiles");
    }

    #[test]
    fn rmsnorm_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let rows = 3usize;
        let dim = 64usize;
        let x = lcg_f32(rows * dim, 1, 1.0);
        let w = lcg_f32(dim, 2, 1.0);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let yb = d.new_buffer(rows * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.rmsnorm_bf16(enc, &xb, &wb, &yb, rows as u32, dim as u32, 1e-20);
        });
        let got = decode_bf16(yb.as_bytes());
        let xq = decode_bf16(&encode_bf16(&x));
        let wq = decode_bf16(&encode_bf16(&w));
        let mut want = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let row = &xq[r * dim..(r + 1) * dim];
            let mean = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let rstd = 1.0 / (mean + 1e-20).sqrt();
            for c in 0..dim {
                want[r * dim + c] = bf16::from_f32(row[c] * rstd * wq[c]).to_f32();
            }
        }
        assert_close(&got, &want, 1e-2, "rmsnorm_bf16");
    }

    #[test]
    fn act_quant_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let rows = 2usize;
        let dim = 64usize;
        let x = lcg_f32(rows * dim, 3, 2.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let yb = d.new_buffer(rows * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.act_quant_fp8_gs32(enc, &xb, &yb, rows as u32, dim as u32);
        });
        let got = decode_bf16(yb.as_bytes());
        let want = act_quant_group_ref(&decode_bf16(&encode_bf16(&x)));
        assert_close(&got, &want, 1e-3, "act_quant_fp8_gs32");
    }

    #[test]
    fn mxfp8_linear_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let n = 8usize;
        let kk = 64usize;
        let x = lcg_f32(t * kk, 4, 0.1);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let mut w_words = Vec::new();
        let mut scales = Vec::new();
        let mut w_f32 = vec![0.0f32; n * kk];
        for row in 0..n {
            for g in 0..kk / 32 {
                let s = 127u8;
                scales.push(s);
                let mut bytes = [0u8; 32];
                for j in 0..32 {
                    let b = 0x38u8 + (((row + g * 3 + j) % 8) as u8);
                    bytes[j] = b;
                    w_f32[row * kk + g * 32 + j] =
                        fp8_to_f32(b) * e8m0_to_f32(s);
                }
                for chunk in bytes.chunks_exact(4) {
                    w_words.push(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                }
            }
        }
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&scales).unwrap();
        let yb = d.new_buffer(t * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_linear_bf16(enc, &xb, &wb, &sb, &yb, t as u32, n as u32, kk as u32);
        });
        let got = decode_bf16(yb.as_bytes());
        let xq = decode_bf16(&encode_bf16(&x));
        let mut want = vec![0.0f32; t * n];
        for ti in 0..t {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * w_f32[ni * kk + j];
                }
                want[ti * n + ni] = bf16::from_f32(acc).to_f32();
            }
        }
        assert_close(&got, &want, 5e-2, "mxfp8_linear_bf16");
    }

    #[test]
    fn mxfp8_linear_batch_specializations_match_cpu_and_t1() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 16usize;
        let kk = 128usize;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;

        // Exact dyadic data: every accumulation order is bit-identical.
        let (w_words, scales, w_f32) = build_mxfp8_dyadic(n, kk, 0);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&scales).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 3);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let want_dy = mxfp8_linear_ref(&x_dy, &w_f32, t_max, n, kk);

        let mut single = vec![0.0f32; t_max * n];
        for ti in 0..t_max {
            let row = &x_dy[ti * kk..(ti + 1) * kk];
            let xrb = d.new_buffer_with_bytes(&encode_bf16(row)).unwrap();
            let yb = d.new_buffer(n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &xrb, &wb, &sb, &yb, 1, n as u32, kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            single[ti * n..(ti + 1) * n].copy_from_slice(&got);
        }
        for &t in &t_values {
            let yb = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &xb, &wb, &sb, &yb, t as u32, n as u32, kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("mxfp8_linear dyadic T={t}");
            assert_eq!(
                got.as_slice(),
                &want_dy[..t * n],
                "{what} vs CPU"
            );
            assert_eq!(
                got.as_slice(),
                &single[..t * n],
                "{what} vs T=1"
            );
        }

        // Random data with realistic rounding: compare against CPU reference.
        let (rw_words, rscales, rw_f32) = build_mxfp8_random(n, kk, 17);
        let rwb = d.new_buffer_with_bytes(&encode_u32(&rw_words)).unwrap();
        let rsb = d.new_buffer_with_bytes(&rscales).unwrap();
        let x_rand = lcg_f32(t_max * kk, 21, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let want_rand = mxfp8_linear_ref(&x_rand, &rw_f32, t_max, n, kk);
        for &t in &t_values {
            let yb = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &rxb, &rwb, &rsb, &yb, t as u32, n as u32, kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("mxfp8_linear random T={t}");
            assert_close(&got, &want_rand[..t * n], 5e-2, &what);
        }
    }

    #[test]
    fn mxfp8_shared_gate_up_batch_specializations_match_cpu_and_t1() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 64usize;
        let kk = 128usize;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;
        let limit = 10.0f32;

        // Exact dyadic data.
        let (w1_words, s1, w1_f32) = build_mxfp8_dyadic(n, kk, 1);
        let (w3_words, s3, w3_f32) = build_mxfp8_dyadic(n, kk, 4);
        let w1b = d.new_buffer_with_bytes(&encode_u32(&w1_words)).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1).unwrap();
        let w3b = d.new_buffer_with_bytes(&encode_u32(&w3_words)).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 7);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let want_dy =
            shared_gate_up_ref(&x_dy, &w1_f32, &w3_f32, t_max, n, kk, limit);

        let mut single = vec![0.0f32; t_max * n];
        for ti in 0..t_max {
            let row = &x_dy[ti * kk..(ti + 1) * kk];
            let xrb = d.new_buffer_with_bytes(&encode_bf16(row)).unwrap();
            let yb = d.new_buffer(n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_shared_gate_up_swiglu(
                    enc, &xrb, &w1b, &s1b, &w3b, &s3b, &yb,
                    1, n as u32, kk as u32, limit,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            single[ti * n..(ti + 1) * n].copy_from_slice(&got);
        }
        for &t in &t_values {
            let yb = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_shared_gate_up_swiglu(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &yb,
                    t as u32, n as u32, kk as u32, limit,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("shared_gate_up dyadic T={t}");
            assert_eq!(
                got.as_slice(),
                &single[..t * n],
                "{what} vs T=1"
            );
            assert_close(&got, &want_dy[..t * n], 1e-4, &what);
        }

        // Random data.
        let (rw1_words, rs1, rw1_f32) = build_mxfp8_random(n, kk, 31);
        let (rw3_words, rs3, rw3_f32) = build_mxfp8_random(n, kk, 47);
        let rw1b = d.new_buffer_with_bytes(&encode_u32(&rw1_words)).unwrap();
        let rs1b = d.new_buffer_with_bytes(&rs1).unwrap();
        let rw3b = d.new_buffer_with_bytes(&encode_u32(&rw3_words)).unwrap();
        let rs3b = d.new_buffer_with_bytes(&rs3).unwrap();
        let x_rand = lcg_f32(t_max * kk, 37, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let want_rand = shared_gate_up_ref(
            &x_rand, &rw1_f32, &rw3_f32, t_max, n, kk, limit,
        );
        for &t in &t_values {
            let yb = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_shared_gate_up_swiglu(
                    enc, &rxb, &rw1b, &rs1b, &rw3b, &rs3b, &yb,
                    t as u32, n as u32, kk as u32, limit,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("shared_gate_up random T={t}");
            assert_close(&got, &want_rand[..t * n], 1e-1, &what);
        }
    }

    #[test]
    fn mxfp8_mma_tail_blocks_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;
        let limit = 10.0f32;

        // N not a multiple of 8 / 32 exercises the batch fallback for tail
        // blocks; K = 32 / 96 covers G = 1 and an odd G < 8.
        for &(n, kk, seed) in &[
            (13usize, 32usize, 101u32),
            (50usize, 96usize, 211u32),
        ] {
            let x = lcg_f32(t_max * kk, seed + 1, 0.05);
            let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();

            let (w_words, scales, w_f32) = build_mxfp8_random(n, kk, seed);
            let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
            let sb = d.new_buffer_with_bytes(&scales).unwrap();
            let want_lin = mxfp8_linear_ref(&x, &w_f32, t_max, n, kk);
            for &t in &t_values {
                let yb = d.new_buffer(t * n * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.mxfp8_linear_bf16(
                        enc, &xb, &wb, &sb, &yb,
                        t as u32, n as u32, kk as u32,
                    );
                });
                let got = decode_bf16(yb.as_bytes());
                let what = format!("mxfp8_linear tail N={n} K={kk} T={t}");
                assert_close(&got, &want_lin[..t * n], 5e-2, &what);
            }

            let (w1_words, s1, w1_f32) =
                build_mxfp8_random(n, kk, seed + 2);
            let (w3_words, s3, w3_f32) =
                build_mxfp8_random(n, kk, seed + 3);
            let w1b = d.new_buffer_with_bytes(&encode_u32(&w1_words)).unwrap();
            let s1b = d.new_buffer_with_bytes(&s1).unwrap();
            let w3b = d.new_buffer_with_bytes(&encode_u32(&w3_words)).unwrap();
            let s3b = d.new_buffer_with_bytes(&s3).unwrap();
            let want_gu =
                shared_gate_up_ref(&x, &w1_f32, &w3_f32, t_max, n, kk, limit);
            for &t in &t_values {
                let yb = d.new_buffer(t * n * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.mxfp8_shared_gate_up_swiglu(
                        enc, &xb, &w1b, &s1b, &w3b, &s3b, &yb,
                        t as u32, n as u32, kk as u32, limit,
                    );
                });
                let got = decode_bf16(yb.as_bytes());
                let what = format!("shared_gate_up tail N={n} K={kk} T={t}");
                assert_close(&got, &want_gu[..t * n], 1e-1, &what);
            }
        }
    }

    #[test]
    fn mxfp8_linear_mma_matches_scalar_and_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();

        for (ci, &t) in [16usize, 33, 64].iter().enumerate() {
            for (ni, &n) in [50usize, 128].iter().enumerate() {
                for (ki, &kk) in [64usize, 256].iter().enumerate() {
                    let seed = 100u32 + (ci * 7 + ni * 3 + ki) as u32;
                    let x = lcg_f32(t * kk, seed, 0.02);
                    let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();

                    let mut w_words = Vec::new();
                    let mut scales = Vec::new();
                    let mut w_f32 = vec![0.0f32; n * kk];
                    let mut rng = seed.wrapping_mul(3).wrapping_add(17);
                    let mut next = || {
                        rng = rng
                            .wrapping_mul(1_664_525)
                            .wrapping_add(1_013_904_223);
                        rng
                    };
                    for row in 0..n {
                        for g in 0..kk / 32 {
                            let s = 126u8 + ((row + g) % 2) as u8;
                            scales.push(s);
                            let mut bytes = [0u8; 32];
                            for j in 0..32 {
                                let b = 0x38u8 + ((next() >> 16) as u8 % 8);
                                bytes[j] = b;
                                w_f32[row * kk + g * 32 + j] =
                                    fp8_to_f32(b) * e8m0_to_f32(s);
                            }
                            for chunk in bytes.chunks_exact(4) {
                                w_words.push(u32::from_le_bytes([
                                    chunk[0], chunk[1], chunk[2], chunk[3],
                                ]));
                            }
                        }
                    }
                    let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
                    let sb = d.new_buffer_with_bytes(&scales).unwrap();
                    let y_mma = d.new_buffer(t * n * 2).unwrap();
                    let y_scalar = d.new_buffer(t * n * 2).unwrap();

                    run_gpu(&q, |enc| {
                        k.mxfp8_linear_bf16_mma(
                            enc, &xb, &wb, &sb, &y_mma,
                            t as u32, n as u32, kk as u32,
                        );
                    });
                    run_gpu(&q, |enc| {
                        encode_scalar_mxfp8(
                            &k, enc, &xb, &wb, &sb, &y_scalar,
                            t as u32, n as u32, kk as u32,
                        );
                    });
                    let got_mma = decode_bf16(y_mma.as_bytes());
                    let got_scalar = decode_bf16(y_scalar.as_bytes());

                    let xq = decode_bf16(&encode_bf16(&x));
                    let mut want = vec![0.0f32; t * n];
                    for ti in 0..t {
                        for ni in 0..n {
                            let mut acc = 0.0f32;
                            for j in 0..kk {
                                acc += xq[ti * kk + j] * w_f32[ni * kk + j];
                            }
                            want[ti * n + ni] = bf16::from_f32(acc).to_f32();
                        }
                    }

                    let what = format!("mxfp8_linear_bf16_mma T={t} N={n} K={kk}");
                    assert_close(&got_mma, &want, 1e-2, &what);
                    assert_close(&got_mma, &got_scalar, 1e-2, &what);
                    let cos_cpu = cosine_similarity(&got_mma, &want);
                    let cos_scalar = cosine_similarity(&got_mma, &got_scalar);
                    assert!(
                        cos_cpu >= 0.99999,
                        "{what}: cos vs CPU = {cos_cpu}"
                    );
                    assert!(
                        cos_scalar >= 0.99999,
                        "{what}: cos vs scalar = {cos_scalar}"
                    );
                }
            }
        }
    }

    fn pack_fp4_row(codes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(codes.len() / 8);
        for chunk in codes.chunks_exact(8) {
            let mut word = 0u32;
            for (i, &c) in chunk.iter().enumerate() {
                word |= ((c & 0xF) as u32) << (4 * i);
            }
            out.push(word);
        }
        out
    }

    fn build_fp4_tensor(
        e: usize,
        n: usize,
        kk: usize,
        seed: u32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut w1_codes = vec![0u8; e * n * kk];
        let mut w3_codes = vec![0u8; e * n * kk];
        let mut s1_raw = vec![0u8; e * n * (kk / 32)];
        let mut s3_raw = vec![0u8; e * n * (kk / 32)];
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x
        };
        for ei in 0..e {
            for ni in 0..n {
                for j in 0..kk {
                    let idx = (ei * n + ni) * kk + j;
                    w1_codes[idx] = (next() >> 16) as u8 & 0xF;
                    w3_codes[idx] = (next() >> 16) as u8 & 0xF;
                }
                let base = 127u8 + ((ni % 3) as u8);
                for g in 0..kk / 32 {
                    let sidx = (ei * n + ni) * (kk / 32) + g;
                    s1_raw[sidx] = base + (g as u8 % 3);
                    s3_raw[sidx] = base + ((g as u8 + 1) % 3);
                }
            }
        }
        let mut w1_words = Vec::new();
        let mut w3_words = Vec::new();
        for ei in 0..e {
            for ni in 0..n {
                let start = (ei * n + ni) * kk;
                w1_words.extend(pack_fp4_row(&w1_codes[start..start + kk]));
                w3_words.extend(pack_fp4_row(&w3_codes[start..start + kk]));
            }
        }
        let w1_bytes = encode_u32(&w1_words);
        let w3_bytes = encode_u32(&w3_words);
        (w1_bytes, w3_bytes, s1_raw, s3_raw)
    }

    // Exact dyadic values keep all products/sums representable in FP32, so
    // different accumulation orders still produce bit-identical results.
    fn dyadic_vec(n: usize, seed: usize) -> Vec<f32> {
        const VALS: [f32; 6] = [0.5, -0.5, 1.0, -1.0, 0.25, -0.25];
        (0..n)
            .map(|i| VALS[(i.wrapping_mul(7).wrapping_add(seed)) % 6])
            .collect()
    }

    fn build_mxfp8_dyadic(
        n: usize,
        kk: usize,
        seed: usize,
    ) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
        // FP8 E4M3FN codes with mantissa 0: +/-0.5, +/-1.0, +/-2.0.
        const CODES: [u8; 6] = [0x30, 0xB0, 0x38, 0xB8, 0x40, 0xC0];
        const SCALES: [u8; 2] = [126, 127];
        let mut w_words = Vec::with_capacity(n * kk / 4);
        let mut scales = Vec::with_capacity(n * kk / 32);
        let mut w_f32 = vec![0.0f32; n * kk];
        for row in 0..n {
            for g in 0..kk / 32 {
                let s = SCALES[(row + g) % 2];
                scales.push(s);
                let mut bytes = [0u8; 32];
                for j in 0..32 {
                    let b = CODES[(row * 3 + g * 5 + j * 7 + seed) % 6];
                    bytes[j] = b;
                    w_f32[row * kk + g * 32 + j] =
                        fp8_to_f32(b) * e8m0_to_f32(s);
                }
                for chunk in bytes.chunks_exact(4) {
                    w_words.push(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                }
            }
        }
        (w_words, scales, w_f32)
    }

    fn build_mxfp8_random(
        n: usize,
        kk: usize,
        seed: u32,
    ) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
        let mut w_words = Vec::with_capacity(n * kk / 4);
        let mut scales = Vec::with_capacity(n * kk / 32);
        let mut w_f32 = vec![0.0f32; n * kk];
        let mut rng = seed;
        let mut next = || {
            rng = rng
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            rng
        };
        for row in 0..n {
            for g in 0..kk / 32 {
                let s = 126u8 + ((row + g) % 2) as u8;
                scales.push(s);
                let mut bytes = [0u8; 32];
                for j in 0..32 {
                    let sign = (((next() >> 24) & 1) as u8) << 7;
                    let exp = 5u8 + ((next() >> 16) as u8 % 5);
                    let mant = (next() >> 8) as u8 % 8;
                    let b = sign | (exp << 3) | mant;
                    bytes[j] = b;
                    w_f32[row * kk + g * 32 + j] =
                        fp8_to_f32(b) * e8m0_to_f32(s);
                }
                for chunk in bytes.chunks_exact(4) {
                    w_words.push(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                }
            }
        }
        (w_words, scales, w_f32)
    }

    fn mxfp8_linear_ref(
        x: &[f32],
        w_f32: &[f32],
        t: usize,
        n: usize,
        kk: usize,
    ) -> Vec<f32> {
        let xq = decode_bf16(&encode_bf16(x));
        let mut out = vec![0.0f32; t * n];
        for ti in 0..t {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * w_f32[ni * kk + j];
                }
                out[ti * n + ni] = bf16::from_f32(acc).to_f32();
            }
        }
        out
    }

    fn shared_gate_up_ref(
        x: &[f32],
        w1: &[f32],
        w3: &[f32],
        t: usize,
        n: usize,
        kk: usize,
        limit: f32,
    ) -> Vec<f32> {
        let xq = decode_bf16(&encode_bf16(x));
        let mut out = vec![0.0f32; t * n];
        for ti in 0..t {
            let mut hvals = vec![0.0f32; n];
            for ni in 0..n {
                let mut gdot = 0.0f32;
                let mut udot = 0.0f32;
                for j in 0..kk {
                    let xv = xq[ti * kk + j];
                    gdot += xv * w1[ni * kk + j];
                    udot += xv * w3[ni * kk + j];
                }
                let mut gate = bf16::from_f32(gdot).to_f32();
                let mut up = bf16::from_f32(udot).to_f32();
                if limit > 0.0 {
                    gate = gate.min(limit);
                    up = up.clamp(-limit, limit);
                }
                let neg_sig = 1.0f32 / (1.0f32 + gate.abs().exp());
                let sig = if gate < 0.0 { neg_sig } else { 1.0 - neg_sig };
                hvals[ni] =
                    bf16::from_f32((gate * sig) * up).to_f32();
            }
            for g0 in (0..n).step_by(32) {
                let end = (g0 + 32).min(n);
                let mut padded = [0.0f32; 32];
                padded[..end - g0].copy_from_slice(&hvals[g0..end]);
                let qv = act_quant_group_ref(&padded);
                out[ti * n + g0..ti * n + end]
                    .copy_from_slice(&qv[..end - g0]);
            }
        }
        out
    }

    fn wo_a_grouped_ref(
        x: &[f32],
        w: &[f32],
        t: usize,
        g: usize,
        r: usize,
        kk: usize,
    ) -> Vec<f32> {
        let xq = decode_bf16(&encode_bf16(x));
        let wq = decode_bf16(&encode_bf16(w));
        let mut out = vec![0.0f32; t * g * r];
        for ti in 0..t {
            for gi in 0..g {
                for ri in 0..r {
                    let mut acc = 0.0f32;
                    for j in 0..kk {
                        acc += xq[(ti * g + gi) * kk + j]
                            * wq[(gi * r + ri) * kk + j];
                    }
                    out[(ti * g + gi) * r + ri] =
                        bf16::from_f32(acc).to_f32();
                }
            }
        }
        out
    }

    fn group_routes_for_t(t: usize) -> (Vec<u32>, Vec<u32>, usize) {
        let mut tok = Vec::new();
        let mut exp = Vec::new();
        let mut push = |ti: usize, ei: usize| {
            tok.push(ti as u32);
            exp.push(ei as u32);
        };
        match t {
            1 => {
                // counts [1, 1]
                push(0, 0);
                push(0, 1);
            }
            2 => {
                // counts [2, 1, 1]
                for &(ti, ei) in &[(0, 0), (0, 1), (1, 0), (1, 2)] {
                    push(ti, ei);
                }
            }
            3 => {
                // counts [3, 2, 1]
                for &(ti, ei) in &[
                    (0, 0),
                    (0, 1),
                    (1, 0),
                    (1, 1),
                    (2, 0),
                    (2, 2),
                ] {
                    push(ti, ei);
                }
            }
            5 => {
                // counts [5, 4, 1]
                for ti in 0..5 {
                    push(ti, 0);
                }
                for ti in 0..4 {
                    push(ti, 1);
                }
                push(4, 2);
            }
            6 => {
                // counts [6, 4, 2]
                for ti in 0..6 {
                    push(ti, 0);
                }
                for ti in 0..4 {
                    push(ti, 1);
                }
                for ti in 4..6 {
                    push(ti, 2);
                }
            }
            8 => {
                // counts [8, 4, 2, 2]
                for ti in 0..8 {
                    push(ti, 0);
                }
                for ti in 0..4 {
                    push(ti, 1);
                }
                for ti in 4..6 {
                    push(ti, 2);
                }
                for ti in 6..8 {
                    push(ti, 3);
                }
            }
            _ => unreachable!(),
        }
        let e = exp.iter().copied().max().unwrap_or(0) as usize + 1;
        (tok, exp, e)
    }

    fn gate_up_route_ref(
        xq: &[f32],
        token: usize,
        expert: usize,
        n: usize,
        kk: usize,
        w1_bytes: &[u8],
        w3_bytes: &[u8],
        s1_raw: &[u8],
        s3_raw: &[u8],
        limit: f32,
        weight_val: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        let mut hvals = vec![0.0f32; n];
        for ni in 0..n {
            let mut gdot = 0.0f32;
            let mut udot = 0.0f32;
            for g in 0..kk / 32 {
                let sidx = (expert * n + ni) * (kk / 32) + g;
                let sc1 = e8m0_to_f32(s1_raw[sidx]);
                let sc3 = e8m0_to_f32(s3_raw[sidx]);
                let mut a1 = 0.0f32;
                let mut a3 = 0.0f32;
                for j in 0..32 {
                    let col = g * 32 + j;
                    let c1 = w1_raw_code(w1_bytes, expert, n, kk, ni, col);
                    let c3 = w1_raw_code(w3_bytes, expert, n, kk, ni, col);
                    let xv = xq[token * kk + col];
                    a1 += fp4_to_f32(c1) * xv;
                    a3 += fp4_to_f32(c3) * xv;
                }
                gdot += a1 * sc1;
                udot += a3 * sc3;
            }
            let mut gate = bf16::from_f32(gdot).to_f32();
            let mut up = bf16::from_f32(udot).to_f32();
            if limit > 0.0 {
                gate = gate.min(limit);
                up = up.clamp(-limit, limit);
            }
            let neg_sig = 1.0f32 / (1.0f32 + gate.abs().exp());
            let sig = if gate < 0.0 { neg_sig } else { 1.0 - neg_sig };
            hvals[ni] =
                bf16::from_f32((gate * sig) * up).to_f32() * weight_val;
        }
        for g0 in (0..n).step_by(32) {
            let end = (g0 + 32).min(n);
            let mut padded = [0.0f32; 32];
            padded[..end - g0].copy_from_slice(&hvals[g0..end]);
            let qv = act_quant_group_ref(&padded);
            out[g0..end].copy_from_slice(&qv[..end - g0]);
        }
        out
    }

    fn down_route_ref(
        h_row: &[f32],
        expert: usize,
        n_out: usize,
        kk_in: usize,
        w2_bytes: &[u8],
        s2_raw: &[u8],
    ) -> Vec<f32> {
        let hq = decode_bf16(&encode_bf16(h_row));
        let mut out = vec![0.0f32; n_out];
        for ni in 0..n_out {
            let mut acc = 0.0f32;
            for g in 0..kk_in / 32 {
                let sidx = (expert * n_out + ni) * (kk_in / 32) + g;
                let sc = e8m0_to_f32(s2_raw[sidx]);
                let mut a = 0.0f32;
                for j in 0..32 {
                    let col = g * 32 + j;
                    let c =
                        w1_raw_code(w2_bytes, expert, n_out, kk_in, ni, col);
                    a += fp4_to_f32(c) * hq[col];
                }
                acc += a * sc;
            }
            out[ni] = acc;
        }
        out
    }

    #[test]
    fn mxfp4_expert_gate_up_matches_cpu_raw_and_ps3() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let n = 64usize;
        let kk = 256usize;
        let e = 2usize;
        let r = 3usize;
        let x = lcg_f32(t * kk, 11, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (w1_bytes, w3_bytes, s1_raw, s3_raw) = build_fp4_tensor(e, n, kk, 99);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e * n;
        let s1_packed = pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed = pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let token_idx = [0u32, 1, 0];
        let expert_idx = [0u32, 1, 1];
        let tib = d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
        let eib = d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
        let weight = lcg_f32(r, 705, 1.0);
        let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
        let y_raw = d.new_buffer(r * n * 2).unwrap();
        let y_ps3 = d.new_buffer(r * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib, &wb, &y_raw,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu_ps3(
                enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib, &wb, &y_ps3,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        let got_raw = decode_bf16(y_raw.as_bytes());
        let got_ps3 = decode_bf16(y_ps3.as_bytes());
        assert_close(&got_raw, &got_ps3, 1e-4, "ps3 vs raw");

        // Decode CPU reference.
        let xq = decode_bf16(&encode_bf16(&x));
        let mut want = vec![0.0f32; r * n];
        for ri in 0..r {
            let ti = token_idx[ri] as usize;
            let ei = expert_idx[ri] as usize;
            for g0 in 0..(n / 32) {
                let n0 = g0 * 32;
                let mut hvals = [0.0f32; 32];
                for lane in 0..32 {
                    let ni = n0 + lane;
                    let mut gdot = 0.0f32;
                    let mut udot = 0.0f32;
                    for g in 0..kk / 32 {
                        let sidx = (ei * n + ni) * (kk / 32) + g;
                        let sc1 = e8m0_to_f32(s1_raw[sidx]);
                        let sc3 = e8m0_to_f32(s3_raw[sidx]);
                        let mut a1 = 0.0f32;
                        let mut a3 = 0.0f32;
                        for j in 0..32 {
                            let kk_idx = g * 32 + j;
                            let code1 = w1_raw_code(&w1_bytes, ei, n, kk, ni, kk_idx);
                            let code3 = w1_raw_code(&w3_bytes, ei, n, kk, ni, kk_idx);
                            let xv = xq[ti * kk + kk_idx];
                            a1 += fp4_to_f32(code1) * xv;
                            a3 += fp4_to_f32(code3) * xv;
                        }
                        gdot += a1 * sc1;
                        udot += a3 * sc3;
                    }
                    let mut gate = bf16::from_f32(gdot).to_f32();
                    let mut up = bf16::from_f32(udot).to_f32();
                    gate = gate.min(10.0);
                    up = up.clamp(-10.0, 10.0);
                    let h = bf16::from_f32(
                        (gate / (1.0 + (-gate).exp())) * up,
                    )
                    .to_f32();
                    hvals[lane] = h * weight[ri];
                }
                let qvals = act_quant_group_ref(&hvals);
                for lane in 0..32 {
                    want[ri * n + n0 + lane] = qvals[lane];
                }
            }
        }
        assert_close(&got_raw, &want, 0.5, "mxfp4_expert_gate_up_swiglu");
    }

    #[test]
    fn mxfp4_expert_pre_fp8_weighting_matches_reference_and_differs_from_post_w2() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 1usize;
        let n = 32usize;
        let kk = 256usize;
        let d_out = 32usize;
        let limit = 10.0f32;
        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e, n, kk, 3001);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let x = lcg_f32(kk, 3002, 0.1);
        let xq = decode_bf16(&encode_bf16(&x));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let token_idx = [0u32];
        let expert_idx = [0u32];
        let tib = d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
        let eib = d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
        let gate_w_val = 0.7f32; // non-power-of-two routing weight
        let wb = d
            .new_buffer_with_bytes(&encode_f32(&[gate_w_val]))
            .unwrap();

        // DeepSeek reference order: FP8_gs32(gate_w * SwiGLU(x)).
        let y_pre = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib, &wb, &y_pre,
                1, n as u32, kk as u32, e as u32, 1, limit,
            );
        });
        let got_gu = decode_bf16(y_pre.as_bytes());
        let want_gu = gate_up_route_ref(
            &xq, 0, 0, n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw,
            limit, gate_w_val,
        );
        assert_close_rel(
            &got_gu, &want_gu, 2e-2, "pre-FP8 weighted gate_up",
        );

        // Down projection no longer applies gate_w after W2.
        let (w2_bytes, _w3_unused, s2_raw, _s3_unused) =
            build_fp4_tensor(e, d_out, n, 3003);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let yd = d.new_buffer(d_out * 4).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted(
                enc, &y_pre, &w2b, &s2b, &eib, &yd,
                d_out as u32, n as u32, e as u32, 1,
            );
        });
        let got_down = decode_f32(yd.as_bytes());
        let want_pre_from_gpu_h =
            down_route_ref(&got_gu, 0, d_out, n, &w2_bytes, &s2_raw);
        assert_close_rel(
            &got_down, &want_pre_from_gpu_h, 1e-4,
            "W2(FP8(gate_w * SwiGLU(x)))",
        );

        // Old order reference: W2(FP8(SwiGLU(x))) * gate_w.
        let h_unweighted = gate_up_route_ref(
            &xq, 0, 0, n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw,
            limit, 1.0,
        );
        let want_post: Vec<f32> = down_route_ref(
            &h_unweighted, 0, d_out, n, &w2_bytes, &s2_raw,
        )
        .into_iter()
        .map(|v| v * gate_w_val)
        .collect();
        let want_pre =
            down_route_ref(&want_gu, 0, d_out, n, &w2_bytes, &s2_raw);
        let diff = max_abs_diff(&want_pre, &want_post);
        assert!(
            diff > 1e-2,
            "pre-FP8 vs post-W2 weighting must differ for gate_w={gate_w_val}: diff={diff}"
        );
        assert!(
            max_abs_diff(&got_down, &want_post) > 1e-2,
            "GPU down output must match pre-FP8 order, not post-W2"
        );
    }

    #[test]
    fn mxfp4_grouped_experts_match_ungrouped() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 5usize;
        let topk = 6usize;
        let r = t * topk; // 30
        let e = 8usize;
        let n = 256usize;
        let kk = 256usize;
        let d_out = 32usize;

        let token_idx: Vec<u32> = (0..r).map(|i| (i / topk) as u32).collect();
        let expert_idx: Vec<u32> = vec![
            0, 1, 2, 3, 4, 5,
            1, 0, 3, 2, 5, 4,
            0, 1, 2, 3, 6, 7,
            2, 3, 0, 1, 4, 5,
            0, 1, 2, 3, 4, 5,
        ];
        assert_eq!(token_idx.len(), r);
        assert_eq!(expert_idx.len(), r);

        let x = lcg_f32(t * kk, 701, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e, n, kk, 702);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e * n;
        let s1_packed = pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed = pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let tib = d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
        let eib = d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
        let grp_expert = d.new_buffer(64 * 4).unwrap();
        let grp_count = d.new_buffer(64 * 4).unwrap();
        let grp_tokens = d.new_buffer(64 * 8 * 4).unwrap();
        let grp_routes = d.new_buffer(64 * 8 * 4).unwrap();

        run_gpu(&q, |enc| {
            k.group_routes_by_expert(
                enc, &tib, &eib, &grp_expert, &grp_count, &grp_tokens,
                &grp_routes, r as u32,
            );
        });
        let counts = decode_u32(&grp_count.as_bytes()[..r * 4]);
        assert_eq!(counts.iter().sum::<u32>(), r as u32);
        assert_eq!(counts.iter().filter(|&&c| c > 0).count(), e);
        assert!(counts.iter().all(|&c| c <= 8));

        let weight = lcg_f32(r, 704, 1.0);
        let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
        let y_raw_u = d.new_buffer(r * n * 2).unwrap();
        let y_raw_g = d.new_buffer(r * n * 2).unwrap();
        let y_ps3_u = d.new_buffer(r * n * 2).unwrap();
        let y_ps3_g = d.new_buffer(r * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib, &wb, &y_raw_u,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu_grouped(
                enc, &xb, &w1b, &s1b, &w3b, &s3b,
                &grp_expert, &grp_count, &grp_tokens, &grp_routes, &wb,
                &y_raw_g,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu_ps3(
                enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib, &wb, &y_ps3_u,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                &grp_expert, &grp_count, &grp_tokens, &grp_routes, &wb,
                &y_ps3_g,
                t as u32, n as u32, kk as u32, e as u32, r as u32, 10.0,
            );
        });
        let gu_raw_u = decode_bf16(y_raw_u.as_bytes());
        let gu_raw_g = decode_bf16(y_raw_g.as_bytes());
        let gu_ps3_u = decode_bf16(y_ps3_u.as_bytes());
        let gu_ps3_g = decode_bf16(y_ps3_g.as_bytes());
        assert_close(&gu_raw_g, &gu_raw_u, 1e-5, "grouped gate_up raw");
        assert_close(&gu_ps3_g, &gu_ps3_u, 1e-5, "grouped gate_up ps3");
        assert_close(&gu_raw_g, &gu_ps3_g, 1e-4, "grouped gate_up raw vs ps3");

        // Down projection: [R, n] BF16 -> [R, d_out] FP32 weighted.
        let (w2_bytes, _w3_unused, s2_raw, _s3_unused) =
            build_fp4_tensor(e, d_out, n, 703);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed =
            pack_e8m0_rows(&s2_raw, e * d_out, n / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();

        let y_down_u = d.new_buffer(r * d_out * 4).unwrap();
        let y_down_g = d.new_buffer(r * d_out * 4).unwrap();
        let y_down_ps3_u = d.new_buffer(r * d_out * 4).unwrap();
        let y_down_ps3_g = d.new_buffer(r * d_out * 4).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted(
                enc, &y_raw_u, &w2b, &s2b, &eib, &y_down_u,
                d_out as u32, n as u32, e as u32, r as u32,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted_grouped(
                enc, &y_raw_u, &w2b, &s2b,
                &grp_expert, &grp_count, &grp_routes, &y_down_g,
                d_out as u32, n as u32, e as u32, r as u32,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted_ps3(
                enc, &y_raw_u, &w2b, &s2pb, &eib, &y_down_ps3_u,
                d_out as u32, n as u32, e as u32, r as u32,
            );
        });
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted_grouped_ps3(
                enc, &y_raw_u, &w2b, &s2pb,
                &grp_expert, &grp_count, &grp_routes, &y_down_ps3_g,
                d_out as u32, n as u32, e as u32, r as u32,
            );
        });
        let down_u = decode_f32(y_down_u.as_bytes());
        let down_g = decode_f32(y_down_g.as_bytes());
        let down_ps3_u = decode_f32(y_down_ps3_u.as_bytes());
        let down_ps3_g = decode_f32(y_down_ps3_g.as_bytes());
        assert_close_rel(&down_g, &down_u, 1e-6, "grouped down raw");
        assert_close_rel(&down_ps3_g, &down_ps3_u, 1e-6, "grouped down ps3");
        assert_close(&down_g, &down_ps3_g, 1e-4, "grouped down raw vs ps3");
    }

    #[test]
    fn mxfp4_grouped_batch_specializations_match_ungrouped_and_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 256usize;
        let kk = 256usize;
        let d_out = 32usize;
        let e_total = 4usize;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;
        let limit = 10.0f32;

        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e_total, n, kk, 702);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e_total * n;
        let s1_packed =
            pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed =
            pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let (w2_bytes, _w3_unused, s2_raw, _s3_unused) =
            build_fp4_tensor(e_total, d_out, n, 703);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed =
            pack_e8m0_rows(&s2_raw, e_total * d_out, n / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();

        let x_dy = dyadic_vec(t_max * kk, 11);
        let xq = decode_bf16(&encode_bf16(&x_dy));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let h_dy = dyadic_vec(16 * n, 13);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h_dy)).unwrap();

        for &t in &t_values {
            let (token_idx, expert_idx, _e) = group_routes_for_t(t);
            let r = token_idx.len();
            let tib =
                d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
            let eib =
                d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
            let grp_expert = d.new_buffer(64 * 4).unwrap();
            let grp_count = d.new_buffer(64 * 4).unwrap();
            let grp_tokens = d.new_buffer(64 * 8 * 4).unwrap();
            let grp_routes = d.new_buffer(64 * 8 * 4).unwrap();
            run_gpu(&q, |enc| {
                k.group_routes_by_expert(
                    enc, &tib, &eib, &grp_expert, &grp_count, &grp_tokens,
                    &grp_routes, r as u32,
                );
            });

            // ---- Gate/up + SwiGLU + act_quant ----
            let weight = lcg_f32(r, 704 + t as u32, 1.0);
            let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
            let gu_u_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_g_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_u_ps3 = d.new_buffer(r * n * 2).unwrap();
            let gu_g_ps3 = d.new_buffer(r * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib,
                    &wb, &gu_u_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib,
                    &wb, &gu_u_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            let gu_u_raw = decode_bf16(gu_u_raw.as_bytes());
            let gu_g_raw = decode_bf16(gu_g_raw.as_bytes());
            let gu_u_ps3 = decode_bf16(gu_u_ps3.as_bytes());
            let gu_g_ps3 = decode_bf16(gu_g_ps3.as_bytes());
            let what = format!("grouped gate_up T={t}");
            assert_eq!(
                gu_g_raw.as_slice(),
                gu_u_raw.as_slice(),
                "{what} raw vs ungrouped"
            );
            assert_eq!(
                gu_g_ps3.as_slice(),
                gu_u_ps3.as_slice(),
                "{what} ps3 vs ungrouped"
            );
            assert_close(&gu_g_raw, &gu_g_ps3, 1e-4, &what);

            let mut want_gu = vec![0.0f32; r * n];
            for ri in 0..r {
                let row = gate_up_route_ref(
                    &xq, token_idx[ri] as usize, expert_idx[ri] as usize,
                    n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                    weight[ri],
                );
                want_gu[ri * n..(ri + 1) * n].copy_from_slice(&row);
            }
            assert_close(
                &gu_g_raw, &want_gu, 1e-4,
                &format!("{what} vs CPU"),
            );

            // ---- Down projection ----
            let dn_u_raw = d.new_buffer(r * d_out * 4).unwrap();
            let dn_g_raw = d.new_buffer(r * d_out * 4).unwrap();
            let dn_u_ps3 = d.new_buffer(r * d_out * 4).unwrap();
            let dn_g_ps3 = d.new_buffer(r * d_out * 4).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted(
                    enc, &hb, &w2b, &s2b, &eib, &dn_u_raw,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_grouped(
                    enc, &hb, &w2b, &s2b,
                    &grp_expert, &grp_count, &grp_routes, &dn_g_raw,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_ps3(
                    enc, &hb, &w2b, &s2pb, &eib, &dn_u_ps3,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_grouped_ps3(
                    enc, &hb, &w2b, &s2pb,
                    &grp_expert, &grp_count, &grp_routes, &dn_g_ps3,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            let dn_u_raw = decode_f32(dn_u_raw.as_bytes());
            let dn_g_raw = decode_f32(dn_g_raw.as_bytes());
            let dn_u_ps3 = decode_f32(dn_u_ps3.as_bytes());
            let dn_g_ps3 = decode_f32(dn_g_ps3.as_bytes());
            let what = format!("grouped down T={t}");
            assert_eq!(
                dn_g_raw.as_slice(),
                dn_u_raw.as_slice(),
                "{what} raw vs ungrouped"
            );
            assert_eq!(
                dn_g_ps3.as_slice(),
                dn_u_ps3.as_slice(),
                "{what} ps3 vs ungrouped"
            );
            assert_close(&dn_g_raw, &dn_g_ps3, 1e-4, &what);

            let mut want_dn = vec![0.0f32; r * d_out];
            for ri in 0..r {
                let h_row = &h_dy[ri * n..(ri + 1) * n];
                let row = down_route_ref(
                    h_row, expert_idx[ri] as usize, d_out, n,
                    &w2_bytes, &s2_raw,
                );
                want_dn[ri * d_out..(ri + 1) * d_out]
                    .copy_from_slice(&row);
            }
            assert_close(
                &dn_g_raw, &want_dn, 1e-4,
                &format!("{what} vs CPU"),
            );
        }
    }

    #[test]
    fn mxfp4_grouped_mma_random_matches_cpu_raw_and_ps3() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 256usize;
        let kk = 256usize;
        let d_out = 20usize;
        let e_total = 4usize;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;
        let limit = 10.0f32;

        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e_total, n, kk, 911);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e_total * n;
        let s1_packed =
            pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed =
            pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let (w2_bytes, _w3_unused, s2_raw, _s3_unused) =
            build_fp4_tensor(e_total, d_out, n, 912);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed =
            pack_e8m0_rows(&s2_raw, e_total * d_out, n / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();

        let x = lcg_f32(t_max * kk, 913, 0.1);
        let xq = decode_bf16(&encode_bf16(&x));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let h = lcg_f32(16 * n, 914, 0.25);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();

        for &t in &t_values {
            let (token_idx, expert_idx, _e) = group_routes_for_t(t);
            let r = token_idx.len();
            let tib =
                d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
            let eib =
                d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
            let grp_expert = d.new_buffer(64 * 4).unwrap();
            let grp_count = d.new_buffer(64 * 4).unwrap();
            let grp_tokens = d.new_buffer(64 * 8 * 4).unwrap();
            let grp_routes = d.new_buffer(64 * 8 * 4).unwrap();
            run_gpu(&q, |enc| {
                k.group_routes_by_expert(
                    enc, &tib, &eib, &grp_expert, &grp_count, &grp_tokens,
                    &grp_routes, r as u32,
                );
            });

            // ---- Gate/up + SwiGLU + act_quant ----
            let weight = lcg_f32(r, 915 + t as u32, 1.0);
            let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
            let gu_u_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_g_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_u_ps3 = d.new_buffer(r * n * 2).unwrap();
            let gu_g_ps3 = d.new_buffer(r * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib,
                    &wb, &gu_u_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib,
                    &wb, &gu_u_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            let gu_u_raw = decode_bf16(gu_u_raw.as_bytes());
            let gu_g_raw = decode_bf16(gu_g_raw.as_bytes());
            let gu_u_ps3 = decode_bf16(gu_u_ps3.as_bytes());
            let gu_g_ps3 = decode_bf16(gu_g_ps3.as_bytes());
            let what = format!("grouped random gate_up T={t}");
            assert_close_rel(&gu_g_raw, &gu_u_raw, 1e-4, &what);
            assert_close_rel(&gu_g_ps3, &gu_u_ps3, 1e-4, &what);
            assert_close(&gu_g_raw, &gu_g_ps3, 1e-4, &what);

            let mut want_gu = vec![0.0f32; r * n];
            for ri in 0..r {
                let row = gate_up_route_ref(
                    &xq, token_idx[ri] as usize, expert_idx[ri] as usize,
                    n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                    weight[ri],
                );
                want_gu[ri * n..(ri + 1) * n].copy_from_slice(&row);
            }
            assert_close_rel(
                &gu_g_raw, &want_gu, 1e-3,
                &format!("{what} vs CPU"),
            );

            // ---- Down projection ----
            let dn_u_raw = d.new_buffer(r * d_out * 4).unwrap();
            let dn_g_raw = d.new_buffer(r * d_out * 4).unwrap();
            let dn_u_ps3 = d.new_buffer(r * d_out * 4).unwrap();
            let dn_g_ps3 = d.new_buffer(r * d_out * 4).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted(
                    enc, &hb, &w2b, &s2b, &eib, &dn_u_raw,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_grouped(
                    enc, &hb, &w2b, &s2b,
                    &grp_expert, &grp_count, &grp_routes, &dn_g_raw,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_ps3(
                    enc, &hb, &w2b, &s2pb, &eib, &dn_u_ps3,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_down_weighted_grouped_ps3(
                    enc, &hb, &w2b, &s2pb,
                    &grp_expert, &grp_count, &grp_routes, &dn_g_ps3,
                    d_out as u32, n as u32, e_total as u32, r as u32,
                );
            });
            let dn_u_raw = decode_f32(dn_u_raw.as_bytes());
            let dn_g_raw = decode_f32(dn_g_raw.as_bytes());
            let dn_u_ps3 = decode_f32(dn_u_ps3.as_bytes());
            let dn_g_ps3 = decode_f32(dn_g_ps3.as_bytes());
            let what = format!("grouped random down T={t}");
            assert_close_rel(&dn_g_raw, &dn_u_raw, 1e-5, &what);
            assert_close_rel(&dn_g_ps3, &dn_u_ps3, 1e-5, &what);
            assert_close(&dn_g_raw, &dn_g_ps3, 1e-4, &what);

            let mut want_dn = vec![0.0f32; r * d_out];
            for ri in 0..r {
                let h_row = &h[ri * n..(ri + 1) * n];
                let row = down_route_ref(
                    h_row, expert_idx[ri] as usize, d_out, n,
                    &w2_bytes, &s2_raw,
                );
                want_dn[ri * d_out..(ri + 1) * d_out]
                    .copy_from_slice(&row);
            }
            assert_close_rel(
                &dn_g_raw, &want_dn, 1e-4,
                &format!("{what} vs CPU"),
            );
        }
    }

    #[test]
    fn mxfp4_grouped_gate_up_tail_matches_ungrouped_and_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 80usize; // not a multiple of 32 -> last row-tile falls back
        let kk = 256usize;
        let e_total = 4usize;
        let limit = 10.0f32;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;

        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e_total, n, kk, 921);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e_total * n;
        let s1_packed =
            pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed =
            pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let x = lcg_f32(t_max * kk, 922, 0.1);
        let xq = decode_bf16(&encode_bf16(&x));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();

        for &t in &t_values {
            let (token_idx, expert_idx, _e) = group_routes_for_t(t);
            let r = token_idx.len();
            let tib =
                d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
            let eib =
                d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
            let grp_expert = d.new_buffer(64 * 4).unwrap();
            let grp_count = d.new_buffer(64 * 4).unwrap();
            let grp_tokens = d.new_buffer(64 * 8 * 4).unwrap();
            let grp_routes = d.new_buffer(64 * 8 * 4).unwrap();
            run_gpu(&q, |enc| {
                k.group_routes_by_expert(
                    enc, &tib, &eib, &grp_expert, &grp_count, &grp_tokens,
                    &grp_routes, r as u32,
                );
            });

            let weight = lcg_f32(r, 923 + t as u32, 1.0);
            let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
            let gu_u_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_g_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_u_ps3 = d.new_buffer(r * n * 2).unwrap();
            let gu_g_ps3 = d.new_buffer(r * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib,
                    &wb, &gu_u_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_raw, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib,
                    &wb, &gu_u_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            run_gpu(&q, |enc| {
                k.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                    &grp_expert, &grp_count, &grp_tokens, &grp_routes,
                    &wb, &gu_g_ps3, t as u32, n as u32, kk as u32,
                    e_total as u32, r as u32, limit,
                );
            });
            let gu_u_raw = decode_bf16(gu_u_raw.as_bytes());
            let gu_g_raw = decode_bf16(gu_g_raw.as_bytes());
            let gu_u_ps3 = decode_bf16(gu_u_ps3.as_bytes());
            let gu_g_ps3 = decode_bf16(gu_g_ps3.as_bytes());
            let what = format!("grouped tail gate_up T={t}");
            assert_close_rel(&gu_g_raw, &gu_u_raw, 1e-4, &what);
            assert_close_rel(&gu_g_ps3, &gu_u_ps3, 1e-4, &what);
            assert_close(&gu_g_raw, &gu_g_ps3, 1e-4, &what);

            let mut want_gu = vec![0.0f32; r * n];
            for ri in 0..r {
                let row = gate_up_route_ref(
                    &xq, token_idx[ri] as usize, expert_idx[ri] as usize,
                    n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                    weight[ri],
                );
                want_gu[ri * n..(ri + 1) * n].copy_from_slice(&row);
            }
            assert_close_rel(
                &gu_g_raw, &want_gu, 1e-3,
                &format!("{what} vs CPU"),
            );
        }
    }

    #[test]
    fn wo_a_grouped_bf16_batch_specializations_match_cpu_and_t1() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let g = 3usize;
        let r = 5usize;
        let kk = 128usize;
        let gr = g * r;
        let t_values = [1usize, 2, 3, 5, 6, 8];
        let t_max = 8usize;

        let x_dy = dyadic_vec(t_max * g * kk, 17);
        let w_dy = dyadic_vec(g * r * kk, 23);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w_dy)).unwrap();
        let want_dy = wo_a_grouped_ref(&x_dy, &w_dy, t_max, g, r, kk);

        let mut single = vec![0.0f32; t_max * gr];
        for ti in 0..t_max {
            let row = &x_dy[ti * g * kk..(ti + 1) * g * kk];
            let xrb = d.new_buffer_with_bytes(&encode_bf16(row)).unwrap();
            let yb = d.new_buffer(gr * 2).unwrap();
            run_gpu(&q, |enc| {
                k.wo_a_grouped_bf16(
                    enc, &xrb, &wb, &yb, 1, g as u32, r as u32, kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            single[ti * gr..(ti + 1) * gr].copy_from_slice(&got);
        }
        for &t in &t_values {
            let yb = d.new_buffer(t * gr * 2).unwrap();
            run_gpu(&q, |enc| {
                k.wo_a_grouped_bf16(
                    enc, &xb, &wb, &yb, t as u32, g as u32, r as u32,
                    kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("wo_a_grouped dyadic T={t}");
            assert_eq!(got.as_slice(), &want_dy[..t * gr], "{what} vs CPU");
            assert_eq!(got.as_slice(), &single[..t * gr], "{what} vs T=1");
        }

        // Random data.
        let x_rand = lcg_f32(t_max * g * kk, 41, 0.05);
        let w_rand = lcg_f32(g * r * kk, 43, 0.5);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let rwb = d.new_buffer_with_bytes(&encode_bf16(&w_rand)).unwrap();
        let want_rand = wo_a_grouped_ref(&x_rand, &w_rand, t_max, g, r, kk);
        for &t in &t_values {
            let yb = d.new_buffer(t * gr * 2).unwrap();
            run_gpu(&q, |enc| {
                k.wo_a_grouped_bf16(
                    enc, &rxb, &rwb, &yb, t as u32, g as u32, r as u32,
                    kk as u32,
                );
            });
            let got = decode_bf16(yb.as_bytes());
            let what = format!("wo_a_grouped random T={t}");
            assert_close(&got, &want_rand[..t * gr], 5e-2, &what);
        }
    }

    fn w1_raw_code(
        words: &[u8],
        expert: usize,
        n: usize,
        kk: usize,
        row: usize,
        col: usize,
    ) -> u8 {
        let row_global = expert * n + row;
        let word_index = row_global * (kk / 8) + col / 8;
        let base = word_index * 4;
        let word = u32::from_le_bytes([
            words[base],
            words[base + 1],
            words[base + 2],
            words[base + 3],
        ]);
        ((word >> (4 * (col % 8))) & 0xF) as u8
    }

    #[test]
    fn hc_kernels_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let dim = 64usize;
        let hc = 4usize;
        let eps = 1e-6f32;
        let h = lcg_f32(t * hc * dim, 21, 0.5);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let fn_w = lcg_f32(24 * hc * dim, 22, 0.2);
        let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
        let scale = vec![0.5f32, 0.25, 0.75];
        let base = lcg_f32(24, 23, 0.3);
        let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();
        let pre_b = d.new_buffer(t * hc * 4).unwrap();
        let post_b = d.new_buffer(t * hc * 4).unwrap();
        let comb_b = d.new_buffer(t * hc * hc * 4).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn(
                enc, &hb, &fnb, &sb, &bb, &pre_b, &post_b, &comb_b,
                t as u32, dim as u32, eps,
            );
        });
        let pre_got = decode_f32(pre_b.as_bytes());
        let post_got = decode_f32(post_b.as_bytes());
        let comb_got = decode_f32(comb_b.as_bytes());

        let hq = decode_bf16(&encode_bf16(&h));
        let mut pre_want = vec![0.0f32; t * hc];
        let mut post_want = vec![0.0f32; t * hc];
        let mut comb_want = vec![0.0f32; t * hc * hc];
        for ti in 0..t {
            let flat = &hq[ti * hc * dim..(ti + 1) * hc * dim];
            let mean = flat.iter().map(|v| v * v).sum::<f32>() / (hc * dim) as f32;
            let rstd = 1.0 / (mean + 1e-20).sqrt();
            let mut mixes = [0.0f32; 24];
            for r in 0..24 {
                let mut dot = 0.0f32;
                for j in 0..hc * dim {
                    dot += flat[j] * fn_w[r * hc * dim + j];
                }
                mixes[r] = dot * rstd;
            }
            for i in 0..hc {
                let zp = mixes[i] * scale[0] + base[i];
                pre_want[ti * hc + i] = 1.0 / (1.0 + (-zp).exp()) + eps;
                let zq = mixes[hc + i] * scale[1] + base[hc + i];
                post_want[ti * hc + i] = 2.0 / (1.0 + (-zq).exp());
            }
            let mut c = [0.0f32; 16];
            for i in 0..hc {
                let mut raw = [0.0f32; 4];
                let mut m = f32::NEG_INFINITY;
                for j in 0..hc {
                    raw[j] = mixes[2 * hc + i * hc + j] * scale[2]
                        + base[2 * hc + i * hc + j];
                    m = m.max(raw[j]);
                }
                let mut sum = 0.0f32;
                for j in 0..hc {
                    raw[j] = (raw[j] - m).exp();
                    sum += raw[j];
                }
                for j in 0..hc {
                    c[i * hc + j] = raw[j] / sum + eps;
                }
            }
            for j in 0..hc {
                let col: f32 = (0..hc).map(|i| c[i * hc + j]).sum();
                for i in 0..hc {
                    c[i * hc + j] /= col + eps;
                }
            }
            for _ in 0..19 {
                for i in 0..hc {
                    let row: f32 = (0..hc).map(|j| c[i * hc + j]).sum();
                    for j in 0..hc {
                        c[i * hc + j] /= row + eps;
                    }
                }
                for j in 0..hc {
                    let col: f32 = (0..hc).map(|i| c[i * hc + j]).sum();
                    for i in 0..hc {
                        c[i * hc + j] /= col + eps;
                    }
                }
            }
            comb_want[ti * hc * hc..(ti + 1) * hc * hc].copy_from_slice(&c);
        }
        assert_close(&pre_got, &pre_want, 1e-4, "hc pre");
        assert_close(&post_got, &post_want, 1e-4, "hc post");
        assert_close(&comb_got, &comb_want, 1e-4, "hc comb");

        // hc_pre_norm + hc_post.
        let pre_in = encode_f32(&pre_want);
        let pre_b2 = d.new_buffer_with_bytes(&pre_in).unwrap();
        let norm_w = lcg_f32(dim, 24, 1.0);
        let nwb = d.new_buffer_with_bytes(&encode_bf16(&norm_w)).unwrap();
        let y_b = d.new_buffer(t * dim * 2).unwrap();
        let yq_b = d.new_buffer(t * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.hc_pre_norm_bf16(
                enc, &hb, &pre_b2, &nwb, &y_b, Some(&yq_b),
                t as u32, dim as u32, false,
            );
        });
        let y_got = decode_bf16(y_b.as_bytes());
        let nwq = decode_bf16(&encode_bf16(&norm_w));
        let mut y_want = vec![0.0f32; t * dim];
        for ti in 0..t {
            let mut mixed = vec![0.0f32; dim];
            for d0 in 0..dim {
                let mut v = 0.0f32;
                for s in 0..hc {
                    v += pre_want[ti * hc + s]
                        * hq[(ti * hc + s) * dim + d0];
                }
                mixed[d0] = bf16::from_f32(v).to_f32();
            }
            let mean = mixed.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let rstd = 1.0 / (mean + 1e-20).sqrt();
            for d0 in 0..dim {
                y_want[ti * dim + d0] =
                    bf16::from_f32(mixed[d0] * rstd * nwq[d0]).to_f32();
            }
        }
        assert_close(&y_got, &y_want, 2e-2, "hc_pre_norm_bf16");

        let sub = lcg_f32(t * dim, 25, 0.5);
        let sub_b = d.new_buffer_with_bytes(&encode_bf16(&sub)).unwrap();
        let out_b = d.new_buffer(t * hc * dim * 2).unwrap();
        let post_b2 = d.new_buffer_with_bytes(&encode_f32(&post_want)).unwrap();
        let comb_b2 = d.new_buffer_with_bytes(&encode_f32(&comb_want)).unwrap();
        run_gpu(&q, |enc| {
            k.hc_post_bf16(
                enc, &sub_b, &hb, &post_b2, &comb_b2, &out_b,
                t as u32, dim as u32,
            );
        });
        let out_got = decode_bf16(out_b.as_bytes());
        let subq = decode_bf16(&encode_bf16(&sub));
        let mut out_want = vec![0.0f32; t * hc * dim];
        for ti in 0..t {
            for d0 in 0..dim {
                for j in 0..hc {
                    let mut sum = 0.0f32;
                    for i in 0..hc {
                        sum += comb_want[ti * hc * hc + i * hc + j]
                            * hq[(ti * hc + i) * dim + d0];
                    }
                    out_want[(ti * hc + j) * dim + d0] = bf16::from_f32(
                        post_want[ti * hc + j] * subq[ti * dim + d0] + sum,
                    )
                    .to_f32();
                }
            }
        }
        assert_close(&out_got, &out_want, 2e-2, "hc_post_bf16");
    }

    #[test]
    fn rope_forward_inverse_roundtrip() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 3usize;
        let heads = 2usize;
        let dim = 128usize;
        let rd = 64usize;
        let x = lcg_f32(t * heads * dim, 31, 1.0);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let positions = [0i64, 1, 7];
        let (cos, sin) =
            compute_yarn_rope_table(&positions, rd, 10_000.0, 0, 16.0, 32.0, 1.0);
        let cb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();
        let yb = d.new_buffer(t * heads * dim * 2).unwrap();
        let zb = d.new_buffer(t * heads * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.rope_bf16(
                enc, &xb, &cb, &sb, &yb, t as u32, heads as u32, dim as u32,
                rd as u32, false,
            );
        });
        run_gpu(&q, |enc| {
            k.rope_bf16(
                enc, &yb, &cb, &sb, &zb, t as u32, heads as u32, dim as u32,
                rd as u32, true,
            );
        });
        let y_got = decode_bf16(yb.as_bytes());
        let z_got = decode_bf16(zb.as_bytes());
        let xq = decode_bf16(&encode_bf16(&x));
        let mut y_want = xq.clone();
        for ti in 0..t {
            for h in 0..heads {
                let base = (ti * heads + h) * dim;
                for p in 0..rd / 2 {
                    let idx = base + (dim - rd) + 2 * p;
                    let a = xq[idx];
                    let b = xq[idx + 1];
                    let cs = cos[ti * (rd / 2) + p];
                    let sn = sin[ti * (rd / 2) + p];
                    y_want[idx] = bf16::from_f32(a * cs - b * sn).to_f32();
                    y_want[idx + 1] = bf16::from_f32(a * sn + b * cs).to_f32();
                }
            }
        }
        assert_close(&y_got, &y_want, 1e-2, "rope forward");
        assert_close(&z_got, &xq, 2e-2, "rope inverse roundtrip");
    }

    #[test]
    fn rmsnorm_act_quant_matches_separate_kernels() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let cases: &[(usize, usize)] = &[(2, 512), (3, 128), (2, 256)];
        for &(rows, dim) in cases {
            let x = lcg_f32(rows * dim, 801 + dim as u32, 1.0);
            let w = lcg_f32(dim, 802 + dim as u32, 1.0);
            let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
            let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
            let y_ref = d.new_buffer(rows * dim * 2).unwrap();
            let yq_ref = d.new_buffer(rows * dim * 2).unwrap();
            let y_fused = d.new_buffer(rows * dim * 2).unwrap();
            let yq_fused = d.new_buffer(rows * dim * 2).unwrap();
            run_gpu(&q, |enc| {
                k.rmsnorm_bf16(
                    enc, &xb, &wb, &y_ref, rows as u32, dim as u32, 1e-20,
                );
                enc.memory_barrier_buffers();
                k.act_quant_fp8_gs32(
                    enc, &y_ref, &yq_ref, rows as u32, dim as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.rmsnorm_act_quant_bf16(
                    enc, &xb, &wb, &y_fused, &yq_fused,
                    rows as u32, dim as u32, 1e-20,
                );
            });
            let y_ref_v = decode_bf16(y_ref.as_bytes());
            let y_fused_v = decode_bf16(y_fused.as_bytes());
            let yq_ref_v = decode_bf16(yq_ref.as_bytes());
            let yq_fused_v = decode_bf16(yq_fused.as_bytes());
            assert_close(&y_fused_v, &y_ref_v, 1e-5, "rmsnorm fused y");
            assert_close(
                &yq_fused_v, &yq_ref_v, 1e-5,
                "rmsnorm_act_quant fused yq",
            );
        }
    }

    #[test]
    fn rope_act_quant_matches_separate_kernels() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let cases: &[(usize, usize, usize, usize)] = &[
            (2, 2, 128, 64),
            (2, 2, 512, 64),
            (2, 2, 512, 128),
        ];
        for &(t, heads, dim, rd) in cases {
            for &inverse in &[false, true] {
                let x = lcg_f32(t * heads * dim, 901 + dim as u32, 1.0);
                let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
                let positions: Vec<i64> =
                    (0..t as i64).map(|i| i * 7 + 1).collect();
                let (cos, sin) = compute_yarn_rope_table(
                    &positions, rd, 10_000.0, 0, 16.0, 32.0, 1.0,
                );
                let cb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
                let sb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();
                let y_rope = d.new_buffer(t * heads * dim * 2).unwrap();
                let yq_ref = d.new_buffer(t * heads * dim * 2).unwrap();
                let yq_fused = d.new_buffer(t * heads * dim * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.rope_bf16(
                        enc, &xb, &cb, &sb, &y_rope, t as u32, heads as u32,
                        dim as u32, rd as u32, inverse,
                    );
                    enc.memory_barrier_buffers();
                    k.act_quant_fp8_gs32(
                        enc, &y_rope, &yq_ref, t as u32,
                        (heads * dim) as u32,
                    );
                });
                run_gpu(&q, |enc| {
                    k.rope_act_quant_bf16(
                        enc, &xb, &cb, &sb, &yq_fused, t as u32,
                        heads as u32, dim as u32, rd as u32, inverse,
                    );
                });
                let ref_v = decode_bf16(yq_ref.as_bytes());
                let fused_v = decode_bf16(yq_fused.as_bytes());
                let what =
                    format!("rope_act_quant dim={dim} rd={rd} inv={inverse}");
                assert_close(&fused_v, &ref_v, 1e-5, &what);
            }
        }
    }

    #[test]
    fn local_attn_sink_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let heads = 4usize;
        let dim = 64usize;
        let kv_len = 4usize;
        let window = 3usize;
        let qv = lcg_f32(t * heads * dim, 41, 0.5);
        let kv = lcg_f32(kv_len * dim, 42, 0.5);
        let sink = lcg_f32(heads, 43, 0.5);
        let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
        let kvb = d.new_buffer_with_bytes(&encode_bf16(&kv)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
        let ob = d.new_buffer(t * heads * dim * 2).unwrap();
        let scale = 1.0f32 / (dim as f32).sqrt();
        run_gpu(&q, |enc| {
            k.local_attn_sink_bf16(
                enc, &qb, &kvb, &sb, &ob, t as u32, heads as u32,
                dim as u32, kv_len as u32, window as u32, 0, scale,
            );
        });
        let got = decode_bf16(ob.as_bytes());
        let qq = decode_bf16(&encode_bf16(&qv));
        let kvq = decode_bf16(&encode_bf16(&kv));
        let mut want = vec![0.0f32; t * heads * dim];
        for ti in 0..t {
            let pos = ti as i32;
            let j_start = 0.max(pos - window as i32 + 1);
            let j_end = pos.min(kv_len as i32 - 1);
            for h in 0..heads {
                let mut scores = Vec::new();
                let mut vecs = Vec::new();
                for j in j_start..=j_end {
                    let mut dot = 0.0f32;
                    for d0 in 0..dim {
                        dot += qq[(ti * heads + h) * dim + d0]
                            * kvq[j as usize * dim + d0];
                    }
                    scores.push(dot * scale);
                    vecs.push(j as usize);
                }
                let m = scores
                    .iter()
                    .copied()
                    .fold(sink[h], f32::max);
                let mut denom = (sink[h] - m).exp();
                let mut acc = vec![0.0f32; dim];
                for (si, &j) in vecs.iter().enumerate() {
                    let w = (scores[si] - m).exp();
                    denom += w;
                    for d0 in 0..dim {
                        acc[d0] += w * kvq[j * dim + d0];
                    }
                }
                for d0 in 0..dim {
                    want[(ti * heads + h) * dim + d0] =
                        bf16::from_f32(acc[d0] / denom).to_f32();
                }
            }
        }
        assert_close(&got, &want, 2e-2, "local_attn_sink_bf16");
    }

    #[test]
    fn head_bf16_fp32_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let n = 16usize;
        let kk = 64usize;
        let x = lcg_f32(t * kk, 51, 1.0);
        let w = lcg_f32(n * kk, 52, 1.0);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let yb = d.new_buffer(t * n * 4).unwrap();
        run_gpu(&q, |enc| {
            k.head_bf16_fp32(enc, &xb, &wb, &yb, t as u32, n as u32, kk as u32);
        });
        let got = decode_f32(yb.as_bytes());
        let xq = decode_bf16(&encode_bf16(&x));
        let wq = decode_bf16(&encode_bf16(&w));
        let mut want = vec![0.0f32; t * n];
        for ti in 0..t {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * wq[ni * kk + j];
                }
                want[ti * n + ni] = acc;
            }
        }
        assert_close(&got, &want, 1e-3, "head_bf16_fp32");
    }

    #[test]
    fn head_bf16_fp32_vectorized_and_tail_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        for (ki, &kk) in [256usize, 64].iter().enumerate() {
            for (ti, &t) in [1usize, 2, 5].iter().enumerate() {
                let n = 13usize;
                let seed = 200u32 + (ki * 5 + ti) as u32;
                let x = lcg_f32(t * kk, seed, 1.0);
                let w = lcg_f32(n * kk, seed + 1, 1.0);
                let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
                let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
                let yb = d.new_buffer(t * n * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.head_bf16_fp32(
                        enc, &xb, &wb, &yb,
                        t as u32, n as u32, kk as u32,
                    );
                });
                let got = decode_f32(yb.as_bytes());
                let xq = decode_bf16(&encode_bf16(&x));
                let wq = decode_bf16(&encode_bf16(&w));
                let mut want = vec![0.0f32; t * n];
                for row in 0..t {
                    for col in 0..n {
                        let mut acc = 0.0f32;
                        for j in 0..kk {
                            acc += xq[row * kk + j] * wq[col * kk + j];
                        }
                        want[row * n + col] = acc;
                    }
                }
                let what = format!("head_bf16_fp32 T={t} K={kk}");
                assert_close(&got, &want, 1e-3, &what);
            }
        }
    }

    #[test]
    fn engram_gate_add_and_dequant_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let t = 2usize;
        let dim = 64usize;
        let hc = 4usize;
        let h = lcg_f32(t * hc * dim, 61, 0.5);
        let kv = lcg_f32(t * (hc + 1) * dim, 62, 0.5);
        let qw = lcg_f32(hc * dim, 63, 0.5);
        let kw = lcg_f32(hc * dim, 64, 0.5);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let kvb = d.new_buffer_with_bytes(&encode_bf16(&kv)).unwrap();
        let qwb = d.new_buffer_with_bytes(&encode_bf16(&qw)).unwrap();
        let kwb = d.new_buffer_with_bytes(&encode_bf16(&kw)).unwrap();
        run_gpu(&q, |enc| {
            mla.engram_gate_add_bf16(
                enc, &hb, &kvb, &qwb, &kwb, t as u32, dim as u32, 1e-20,
            );
        });
        let got = decode_bf16(hb.as_bytes());
        let hq = decode_bf16(&encode_bf16(&h));
        let kvq = decode_bf16(&encode_bf16(&kv));
        let qwq = decode_bf16(&encode_bf16(&qw));
        let kwq = decode_bf16(&encode_bf16(&kw));
        let mut want = hq.clone();
        for ti in 0..t {
            for s in 0..hc {
                let hoff = (ti * hc + s) * dim;
                let koff = ti * (hc + 1) * dim + s * dim;
                let voff = ti * (hc + 1) * dim + hc * dim;
                let woff = s * dim;
                let mean_h = (0..dim)
                    .map(|j| hq[hoff + j] * hq[hoff + j])
                    .sum::<f32>()
                    / dim as f32;
                let mean_k = (0..dim)
                    .map(|j| kvq[koff + j] * kvq[koff + j])
                    .sum::<f32>()
                    / dim as f32;
                let inv = (1.0 / (mean_h + 1e-20).sqrt())
                    * (1.0 / (mean_k + 1e-20).sqrt());
                let mut dot = 0.0f32;
                for j in 0..dim {
                    dot += hq[hoff + j]
                        * (qwq[woff + j] * kwq[woff + j])
                        * kvq[koff + j];
                }
                let dot = dot * inv / (dim as f32).sqrt();
                let gate = if dot == 0.0 {
                    1.0 / (1.0 + (-0.001f32).exp())
                } else {
                    let mag = dot.abs().max(1e-6).sqrt();
                    let signed = if dot < 0.0 { -mag } else { mag };
                    1.0 / (1.0 + (-signed).exp())
                };
                for j in 0..dim {
                    want[hoff + j] = bf16::from_f32(
                        hq[hoff + j] + gate * kvq[voff + j],
                    )
                    .to_f32();
                }
            }
        }
        assert_close(&got, &want, 2e-2, "engram_gate_add_bf16");

        // Dequantize two packed 264-byte rows.
        let mut rows_bytes = vec![0u8; 2 * 264];
        let mut want_deq = vec![0.0f32; 2 * 256];
        for r in 0..2usize {
            for c in 0..256usize {
                let code = ((r * 13 + c * 7 + 3) % 0x60 + 0x08) as u8;
                rows_bytes[r * 264 + c] = code;
                let sc = (126 + ((c / 32 + r) % 3)) as u8;
                if c % 32 == 0 {
                    rows_bytes[r * 264 + 256 + c / 32] = sc;
                }
                want_deq[r * 256 + c] = bf16::from_f32(
                    fp8_to_f32(code) * e8m0_to_f32(126 + ((c / 32 + r) % 3) as u8),
                )
                .to_f32();
            }
        }
        let rb = d.new_buffer_with_bytes(&rows_bytes).unwrap();
        let outb = d.new_buffer(2 * 256 * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.engram_dequant_rows_bf16(enc, &rb, &outb, 2);
        });
        let got_deq = decode_bf16(outb.as_bytes());
        assert_close(&got_deq, &want_deq, 1e-3, "engram_dequant_rows_bf16");
    }

    #[test]
    fn compress_kv_and_sparse_mla_attn_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        // compress_kv_ratio2_bf16
        let t = 4usize;
        let dim = 64usize;
        let kv = lcg_f32(t * dim, 71, 0.5);
        let gate = lcg_f32(t * dim, 72, 1.0);
        let norm_w = lcg_f32(dim, 73, 1.0);
        let kvb = d.new_buffer_with_bytes(&encode_bf16(&kv)).unwrap();
        let gb = d.new_buffer_with_bytes(&encode_bf16(&gate)).unwrap();
        let nwb = d.new_buffer_with_bytes(&encode_bf16(&norm_w)).unwrap();
        let outb = d.new_buffer((t / 2) * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.compress_kv_ratio2_bf16(
                enc, &kvb, &gb, &nwb, &outb, t as u32, dim as u32, 1e-20,
            );
        });
        let got_c = decode_bf16(outb.as_bytes());
        let kvq = decode_bf16(&encode_bf16(&kv));
        let gq = decode_bf16(&encode_bf16(&gate));
        let nwq = decode_bf16(&encode_bf16(&norm_w));
        let mut want_c = vec![0.0f32; (t / 2) * dim];
        for row in 0..t / 2 {
            let mut pooled = vec![0.0f32; dim];
            for c in 0..dim {
                let g0 = gq[(2 * row) * dim + c];
                let g1 = gq[(2 * row + 1) * dim + c];
                let w0 = 1.0 / (1.0 + (g1 - g0).exp());
                let w1 = 1.0 - w0;
                pooled[c] = w0 * kvq[(2 * row) * dim + c]
                    + w1 * kvq[(2 * row + 1) * dim + c];
            }
            let mean = pooled.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let rstd = 1.0 / (mean + 1e-20).sqrt();
            for c in 0..dim {
                want_c[row * dim + c] =
                    bf16::from_f32(pooled[c] * rstd * nwq[c]).to_f32();
            }
        }
        assert_close(&got_c, &want_c, 2e-2, "compress_kv_ratio2_bf16");

        // sparse_mla_attn_sink_bf16
        let tt = 2usize;
        let heads = 4usize;
        let hdim = 64usize;
        let local_len = 3usize;
        let comp_len = 2usize;
        let topk = 2usize;
        let window = 2usize;
        let q_start = 1i32;
        let qv = lcg_f32(tt * heads * hdim, 74, 0.5);
        let local = lcg_f32(local_len * hdim, 75, 0.5);
        let comp = lcg_f32(comp_len * hdim, 76, 0.5);
        let ci = [0i32, -1, 1, 0];
        let sink = lcg_f32(heads, 77, 0.5);
        let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
        let lb = d.new_buffer_with_bytes(&encode_bf16(&local)).unwrap();
        let cb = d.new_buffer_with_bytes(&encode_bf16(&comp)).unwrap();
        let cib = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
        let ob = d.new_buffer(tt * heads * hdim * 2).unwrap();
        let scale = 1.0f32 / (hdim as f32).sqrt();
        run_gpu(&q, |enc| {
            mla.sparse_mla_attn_sink_bf16(
                enc, &qb, &lb, &cb, &cib, &sb, &ob, tt as u32, heads as u32,
                hdim as u32, local_len as u32, window as u32, comp_len as u32,
                topk as u32, q_start, scale,
            );
        });
        let got_a = decode_bf16(ob.as_bytes());
        let qq = decode_bf16(&encode_bf16(&qv));
        let lq = decode_bf16(&encode_bf16(&local));
        let cq = decode_bf16(&encode_bf16(&comp));
        let mut want_a = vec![0.0f32; tt * heads * hdim];
        for ti in 0..tt {
            let pos = q_start + ti as i32;
            let j_start = 0.max(pos - window as i32 + 1);
            let j_end = pos.min(local_len as i32 - 1);
            for h in 0..heads {
                let mut scores = Vec::new();
                let mut vals = Vec::new();
                for j in j_start..=j_end {
                    let mut dot = 0.0f32;
                    for d0 in 0..hdim {
                        dot += qq[(ti * heads + h) * hdim + d0]
                            * lq[j as usize * hdim + d0];
                    }
                    scores.push(dot * scale);
                    vals.push(lq[j as usize * hdim..(j as usize + 1) * hdim].to_vec());
                }
                for slot in 0..topk {
                    let idx = ci[ti * topk + slot];
                    if idx >= 0 && (idx as usize) < comp_len {
                        let idx = idx as usize;
                        let mut dot = 0.0f32;
                        for d0 in 0..hdim {
                            dot += qq[(ti * heads + h) * hdim + d0]
                                * cq[idx * hdim + d0];
                        }
                        scores.push(dot * scale);
                        vals.push(cq[idx * hdim..(idx + 1) * hdim].to_vec());
                    }
                }
                let m = scores.iter().copied().fold(sink[h], f32::max);
                let mut denom = (sink[h] - m).exp();
                let mut acc = vec![0.0f32; hdim];
                for (si, v) in vals.iter().enumerate() {
                    let w = (scores[si] - m).exp();
                    denom += w;
                    for d0 in 0..hdim {
                        acc[d0] += w * v[d0];
                    }
                }
                for d0 in 0..hdim {
                    want_a[(ti * heads + h) * hdim + d0] =
                        bf16::from_f32(acc[d0] / denom).to_f32();
                }
            }
        }
        assert_close(&got_a, &want_a, 2e-2, "sparse_mla_attn_sink_bf16");
    }

    #[test]
    fn dense_helpers_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        // bf16_linear_bf16
        let t = 2usize;
        let n = 8usize;
        let kk = 64usize;
        let x = lcg_f32(t * kk, 81, 0.1);
        let w = lcg_f32(n * kk, 82, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let yb = d.new_buffer(t * n * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.bf16_linear_bf16(enc, &xb, &wb, &yb, t as u32, n as u32, kk as u32);
        });
        let got = decode_bf16(yb.as_bytes());
        let xq = decode_bf16(&encode_bf16(&x));
        let wq = decode_bf16(&encode_bf16(&w));
        let mut want = vec![0.0f32; t * n];
        for ti in 0..t {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * wq[ni * kk + j];
                }
                want[ti * n + ni] = bf16::from_f32(acc).to_f32();
            }
        }
        assert_close(&got, &want, 5e-2, "bf16_linear_bf16");

        // embed_lookup_bf16 broadcast across 4 streams.
        let vocab = 4usize;
        let dim = 32usize;
        let embed = lcg_f32(vocab * dim, 83, 1.0);
        let tokens = [2u32, 0];
        let tokb = d.new_buffer_with_bytes(&encode_u32(&tokens)).unwrap();
        let embb = d.new_buffer_with_bytes(&encode_bf16(&embed)).unwrap();
        let outb = d.new_buffer(2 * 4 * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.embed_lookup_bf16(
                enc, &tokb, &embb, &outb, 2, dim as u32, 4, vocab as u32,
            );
        });
        let got_e = decode_bf16(outb.as_bytes());
        let embq = decode_bf16(&encode_bf16(&embed));
        let mut want_e = vec![0.0f32; 2 * 4 * dim];
        for ti in 0..2 {
            for s in 0..4 {
                for d0 in 0..dim {
                    want_e[(ti * 4 + s) * dim + d0] =
                        embq[tokens[ti] as usize * dim + d0];
                }
            }
        }
        assert_close(&got_e, &want_e, 1e-6, "embed_lookup_bf16");
    }

    #[test]
    fn act_quant_fp4_gs16_e4m3_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        // 3 groups (odd group count to exercise half-simdgroup tail guard):
        // group 0: exact FP4 tie boundaries with amax = 6.0 => scale = 1.0
        // group 1: all zeros => exercises minimum = 6.0 / 512.0 floor
        // group 2: random values
        let mut x = vec![
            6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
            -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0,
        ];
        x.extend_from_slice(&[0.0f32; 16]);
        x.extend(lcg_f32(16, 91, 3.0));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let yb = d.new_buffer(x.len() * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.act_quant_fp4_gs16_e4m3(enc, &xb, &yb, 3, 16);
        });
        let got = decode_bf16(yb.as_bytes());
        let want = act_quant_fp4_gs16_e4m3_ref(&decode_bf16(&encode_bf16(&x)));
        assert_close(&got, &want, 1e-3, "act_quant_fp4_gs16_e4m3 out-of-place");
        let want_ties = [
            6.0f32, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0,
            0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0, -6.0,
        ];
        assert_close(&got[..16], &want_ties, 0.0, "act_quant_fp4_gs16_e4m3 ties");

        // In-place multi-group rows [2, 64].
        let x2 = lcg_f32(2 * 64, 92, 4.0);
        let xb2 = d.new_buffer_with_bytes(&encode_bf16(&x2)).unwrap();
        run_gpu(&q, |enc| {
            mla.act_quant_fp4_gs16_e4m3(enc, &xb2, &xb2, 2, 64);
        });
        let got2 = decode_bf16(xb2.as_bytes());
        let want2 = act_quant_fp4_gs16_e4m3_ref(&decode_bf16(&encode_bf16(&x2)));
        assert_close(&got2, &want2, 1e-3, "act_quant_fp4_gs16_e4m3 in-place");
    }

    #[test]
    fn act_quant_fp4_gs32_e8m0_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        // Group 0: exact FP4 tie thresholds with amax = 6.0 -> scale = 1.0.
        let mut ties = vec![0.0f32; 32];
        let pos = [6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
        let neg = [-6.0f32, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0];
        for i in 0..8 {
            ties[i] = pos[i];
            ties[16 + i] = neg[i];
        }

        // Group 1: near-zero floor. amax = 3 * 2^-126 < 6 * FLT_MIN, so the
        // floor forces scale = 2^-126 and the tiny values quantize exactly.
        let tiny = f32::from_bits(1u32 << 23); // 2^-126
        let mut near_zero = vec![0.0f32; 32];
        near_zero[0] = tiny;
        near_zero[1] = -tiny;
        near_zero[2] = 3.0 * tiny;
        near_zero[3] = -3.0 * tiny;
        near_zero[4] = 2.0 * tiny;

        // Group 2: mixed signs with non-power-of-two amax = 2.5 -> scale = 0.5,
        // including values landing on the FP4 tie thresholds after scaling.
        let mut mixed = vec![0.0f32; 32];
        let mixed_vals = [
            2.5f32, -2.5, 0.125, -0.375, 0.625, -0.875, 1.25, -1.75, 2.25,
            -0.0625, 1.9, -1.1,
        ];
        for (i, &v) in mixed_vals.iter().enumerate() {
            mixed[i] = v;
            mixed[16 + i] = -v;
        }

        // 4 rows x K=128: ties, floor, mixed non-power-of-two, and random.
        let rows = 4usize;
        let k = 128usize;
        let mut x = Vec::with_capacity(rows * k);
        x.extend_from_slice(&ties);
        x.extend_from_slice(&near_zero);
        x.extend_from_slice(&mixed);
        x.extend_from_slice(&[0.0f32; 32]);
        x.extend(lcg_f32(rows * k - 4 * 32, 2801, 4.0));
        assert_eq!(x.len(), rows * k);

        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let yb = d.new_buffer(rows * k * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.act_quant_fp4_gs32_e8m0(enc, &xb, &yb, rows as u32, k as u32);
        });
        let xq = decode_bf16(&encode_bf16(&x));
        let want = act_quant_fp4_gs32_e8m0_ref(&xq);
        let got = decode_bf16(yb.as_bytes());
        assert_eq!(got, want, "act_quant_fp4_gs32_e8m0 out-of-place");
        assert_eq!(
            yb.as_bytes(),
            encode_bf16(&want).as_slice(),
            "act_quant_fp4_gs32_e8m0 exact BF16 bits"
        );
        let want_ties = [
            6.0f32, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0,
            -6.0, -0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0,
        ];
        assert_eq!(&got[..8], &want_ties[..8], "positive FP4 ties");
        assert_eq!(&got[16..24], &want_ties[8..], "negative FP4 ties");

        // In-place multi-row quantization must match out-of-place exactly.
        let xb2 = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        run_gpu(&q, |enc| {
            mla.act_quant_fp4_gs32_e8m0(
                enc, &xb2, &xb2, rows as u32, k as u32,
            );
        });
        assert_eq!(
            xb2.as_bytes(),
            yb.as_bytes(),
            "act_quant_fp4_gs32_e8m0 in-place"
        );
    }

    #[test]
    fn pack_fp4_gs32_e8m0_and_indexer_scores_fp4_match_bf16_reference() {
        let d = device();
        let queue = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        // Group 0: exact FP4 tie thresholds with amax = 6.0 -> scale = 1.0.
        let pos = [6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
        let neg = [-6.0f32, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0];
        let mut ties = vec![0.0f32; 32];
        for i in 0..8 {
            ties[i] = pos[i];
            ties[16 + i] = neg[i];
        }

        // Group 1: near-zero floor (scale = 2^-126).
        let tiny = f32::from_bits(1u32 << 23);
        let mut near_zero = vec![0.0f32; 32];
        near_zero[0] = tiny;
        near_zero[1] = -tiny;
        near_zero[2] = 3.0 * tiny;
        near_zero[3] = -3.0 * tiny;
        near_zero[4] = 2.0 * tiny;
        near_zero[5] = -2.0 * tiny;

        // Group 2: mixed signs with non-power-of-two amax = 2.5.
        let mixed_vals = [
            2.5f32, -2.5, 0.125, -0.375, 0.625, -0.875, 1.25, -1.75, 2.25,
            -0.0625, 1.9, -1.1,
        ];
        let mut mixed = vec![0.0f32; 32];
        for (i, &v) in mixed_vals.iter().enumerate() {
            mixed[i] = v;
            mixed[16 + i] = -v;
        }

        for (ci, &(rows, k, dst_row_offset)) in
            [(5usize, 128usize, 5usize), (5, 32, 2), (5, 64, 1), (3, 128, 0)]
                .iter()
                .enumerate()
        {
            let mut x = Vec::with_capacity(rows * k);
            for r in 0..rows {
                match r {
                    0 => {
                        for _ in 0..k / 32 {
                            x.extend_from_slice(&ties);
                        }
                    }
                    1 => {
                        for _ in 0..k / 32 {
                            x.extend_from_slice(&near_zero);
                        }
                    }
                    2 => {
                        for _ in 0..k / 32 {
                            x.extend_from_slice(&mixed);
                        }
                    }
                    3 => x.extend(std::iter::repeat_n(0.0f32, k)),
                    _ => x.extend(lcg_f32(
                        k,
                        2801 + (ci * 17 + r) as u32,
                        4.0,
                    )),
                }
            }
            assert_eq!(x.len(), rows * k);
            assert_fp4_unpack_matches_act_quant(
                &d,
                &queue,
                &mla,
                &x,
                rows,
                k,
                dst_row_offset,
                &format!(
                    "pack_fp4_gs32_e8m0 rows={rows} k={k} off={dst_row_offset}"
                ),
            );
        }

        // D = 128 fast path, non-NAX dispatch (T < 4, M < 64).
        let (t, h, dim, m) = (3usize, 64usize, 128usize, 17usize);
        let (ratio, q_start_pos) = (2u32, 10i32);
        let q_raw = randn_f32(t * h * dim, 510, 1.0);
        let w = randn_f32(t * h, 511, 1.0);
        let k_raw = randn_f32(m * dim, 512, 1.0);
        let qb = d
            .new_buffer_with_bytes(&encode_bf16(&q_raw))
            .unwrap();
        let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
        let kb = d
            .new_buffer_with_bytes(&encode_bf16(&k_raw))
            .unwrap();
        let kq = d.new_buffer(m * dim * 2).unwrap();
        let kp = d.new_buffer(m * (dim / 2 + dim / 32)).unwrap();
        run_gpu(&queue, |enc| {
            mla.act_quant_fp4_gs32_e8m0(
                enc,
                &kb,
                &kq,
                m as u32,
                dim as u32,
            );
        });
        run_gpu(&queue, |enc| {
            mla.pack_fp4_gs32_e8m0(enc, &kb, &kp, m as u32, dim as u32);
        });
        let out_bf = d.new_buffer(t * m * 4).unwrap();
        let out_fp4 = d.new_buffer(t * m * 4).unwrap();
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_bf16(
                enc,
                &qb,
                &wb,
                &kq,
                &out_bf,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
            );
        });
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_fp4(
                enc,
                &qb,
                &wb,
                &kp,
                &out_fp4,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
            );
        });
        assert_fp4_matches_bf16_tight(
            &decode_f32(out_fp4.as_bytes()),
            &decode_f32(out_bf.as_bytes()),
            1e-4,
            "sparse_indexer_scores_fp4 vs bf16 D=128",
        );

        // Candidate scoring, non-NAX dispatch (W = 24 < 32).
        let (block_size, block_cols) = (8usize, 3usize);
        let width = block_size * block_cols;
        let blocks = candidate_blocks_for_test(
            t,
            m,
            ratio,
            q_start_pos,
            block_size,
            block_cols,
            513,
        );
        let blkb = d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
        let cout_bf = d.new_buffer(t * width * 4).unwrap();
        let cout_fp4 = d.new_buffer(t * width * 4).unwrap();
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_candidates_bf16(
                enc,
                &qb,
                0,
                &wb,
                0,
                &kq,
                &blkb,
                &cout_bf,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
                block_size as u32,
                block_cols as u32,
            );
        });
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_candidates_fp4(
                enc,
                &qb,
                0,
                &wb,
                0,
                &kp,
                &blkb,
                &cout_fp4,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
                block_size as u32,
                block_cols as u32,
            );
        });
        assert_fp4_matches_bf16_tight(
            &decode_f32(cout_fp4.as_bytes()),
            &decode_f32(cout_bf.as_bytes()),
            1e-4,
            "sparse_indexer_scores_candidates_fp4 vs bf16 D=128",
        );

        // D = 64 generic fallback path (unaligned 34 B/row packed rows).
        let (t, h, dim, m) = (2usize, 8usize, 64usize, 13usize);
        let (ratio, q_start_pos) = (1u32, 7i32);
        let q_raw = randn_f32(t * h * dim, 520, 1.0);
        let w = randn_f32(t * h, 521, 1.0);
        let k_raw = randn_f32(m * dim, 522, 1.0);
        let qb = d
            .new_buffer_with_bytes(&encode_bf16(&q_raw))
            .unwrap();
        let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
        let kb = d
            .new_buffer_with_bytes(&encode_bf16(&k_raw))
            .unwrap();
        let kq = d.new_buffer(m * dim * 2).unwrap();
        let kp = d.new_buffer(m * (dim / 2 + dim / 32)).unwrap();
        run_gpu(&queue, |enc| {
            mla.act_quant_fp4_gs32_e8m0(
                enc,
                &kb,
                &kq,
                m as u32,
                dim as u32,
            );
        });
        run_gpu(&queue, |enc| {
            mla.pack_fp4_gs32_e8m0(enc, &kb, &kp, m as u32, dim as u32);
        });
        let out_bf = d.new_buffer(t * m * 4).unwrap();
        let out_fp4 = d.new_buffer(t * m * 4).unwrap();
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_bf16(
                enc,
                &qb,
                &wb,
                &kq,
                &out_bf,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
            );
        });
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_fp4(
                enc,
                &qb,
                &wb,
                &kp,
                &out_fp4,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
            );
        });
        assert_fp4_matches_bf16_tight(
            &decode_f32(out_fp4.as_bytes()),
            &decode_f32(out_bf.as_bytes()),
            1e-4,
            "sparse_indexer_scores_fp4 vs bf16 D=64",
        );
        let (block_size, block_cols) = (4usize, 3usize);
        let width = block_size * block_cols;
        let blocks = candidate_blocks_for_test(
            t,
            m,
            ratio,
            q_start_pos,
            block_size,
            block_cols,
            523,
        );
        let blkb = d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
        let cout_bf = d.new_buffer(t * width * 4).unwrap();
        let cout_fp4 = d.new_buffer(t * width * 4).unwrap();
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_candidates_bf16(
                enc,
                &qb,
                0,
                &wb,
                0,
                &kq,
                &blkb,
                &cout_bf,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
                block_size as u32,
                block_cols as u32,
            );
        });
        run_gpu(&queue, |enc| {
            mla.sparse_indexer_scores_candidates_fp4(
                enc,
                &qb,
                0,
                &wb,
                0,
                &kp,
                &blkb,
                &cout_fp4,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start_pos,
                block_size as u32,
                block_cols as u32,
            );
        });
        assert_fp4_matches_bf16_tight(
            &decode_f32(cout_fp4.as_bytes()),
            &decode_f32(cout_bf.as_bytes()),
            1e-4,
            "sparse_indexer_scores_candidates_fp4 vs bf16 D=64",
        );
    }

    fn sparse_indexer_topk_cpu_reference(
        scores: &[f32],
        t: usize,
        m: usize,
        topk: usize,
        ratio: u32,
        q_start_pos: i32,
    ) -> Vec<i32> {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let mut out = Vec::with_capacity(t * topk);
        for row in 0..t {
            let pos = q_start_pos + row as i32;
            let mut visible = if pos >= 0 { ((pos + 1) / r) as usize } else { 0 };
            if visible > m {
                visible = m;
            }
            let mut idx: Vec<usize> = (0..visible).collect();
            idx.sort_by(|&a, &b| {
                scores[row * m + b]
                    .partial_cmp(&scores[row * m + a])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            let n_select = visible.min(topk.min(512));
            let mut sel = idx[..n_select].to_vec();
            sel.retain(|&i| scores[row * m + i] > f32::NEG_INFINITY);
            sel.sort_unstable();
            for j in 0..topk {
                out.push(if j < sel.len() { sel[j] as i32 } else { -1 });
            }
        }
        out
    }

    #[test]
    fn sparse_indexer_topk_select_fast_and_radix_paths_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let topk = 64usize;

        // Fast path: visible <= topk for every row (visible = 1, 2, 3, 4).
        {
            let m = 2048usize;
            let t = 4usize;
            let mut scores = Vec::with_capacity(t * m);
            for row in 0..t {
                for col in 0..m {
                    let v = (((row * 97 + col * 13) % 41) as f32) - 20.0;
                    scores.push(v);
                }
            }
            let scores_b = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
            let out_b = d.new_buffer(t * topk * 4).unwrap();
            run_gpu(&q, |enc| {
                mla.sparse_indexer_topk_select(
                    enc,
                    &scores_b,
                    &out_b,
                    t as u32,
                    m as u32,
                    topk as u32,
                    1,
                    0,
                );
            });
            let got = decode_i32(out_b.as_bytes());
            let want = sparse_indexer_topk_cpu_reference(&scores, t, m, topk, 1, 0);
            assert_eq!(got, want, "sparse_indexer_topk_select fast path");
            let got_scores = decode_f32(scores_b.as_bytes());
            for row in 0..t {
                let visible = row + 1;
                for col in 0..m {
                    if col < visible {
                        assert_eq!(
                            got_scores[row * m + col],
                            f32::NEG_INFINITY,
                            "fast path score not mutated row {row} col {col}"
                        );
                    } else {
                        assert_eq!(
                            got_scores[row * m + col],
                            scores[row * m + col],
                            "fast path untouched score row {row} col {col}"
                        );
                    }
                }
            }
        }

        // Parallel radix-threshold path: visible = 2048 > topk = 64 with
        // duplicate scores, negative values, and an all-equal tie row.
        {
            let m = 2048usize;
            let t = 3usize;
            let mut scores = Vec::with_capacity(t * m);
            for col in 0..m {
                scores.push((((col * 7) % 23) as f32) - 11.0);
            }
            for _ in 0..m {
                scores.push(-3.25f32);
            }
            let mut x = 12345u32;
            for _ in 0..m {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let qv = ((x >> 16) % 257) as f32 * 0.25 - 32.0;
                scores.push(qv);
            }
            let scores_b = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
            let out_b = d.new_buffer(t * topk * 4).unwrap();
            let q_start_pos = 2047i32;
            run_gpu(&q, |enc| {
                mla.sparse_indexer_topk_select(
                    enc,
                    &scores_b,
                    &out_b,
                    t as u32,
                    m as u32,
                    topk as u32,
                    1,
                    q_start_pos,
                );
            });
            let got = decode_i32(out_b.as_bytes());
            let want =
                sparse_indexer_topk_cpu_reference(&scores, t, m, topk, 1, q_start_pos);
            let got_scores = decode_f32(scores_b.as_bytes());
            for row in 0..t {
                let got_row = &got[row * topk..(row + 1) * topk];
                let want_row = &want[row * topk..(row + 1) * topk];
                assert_eq!(
                    got_row, want_row,
                    "sparse_indexer_topk_select radix path row {row}"
                );
                for &idx in got_row {
                    assert!(idx >= 0);
                    assert_eq!(
                        got_scores[row * m + idx as usize],
                        f32::NEG_INFINITY,
                        "picked score not mutated row {row} idx {idx}"
                    );
                }
            }
        }
    }

    fn randn_f32(n: usize, seed: u32, amp: f32) -> Vec<f32> {
        let mut state = seed;
        let mut next_u01 = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (((state >> 8) as f32) + 0.5) / 16_777_216.0
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let rad = (-2.0f32 * u1.ln()).sqrt() * amp;
            let ang = 2.0 * std::f32::consts::PI * u2;
            out.push(rad * ang.cos());
            if out.len() < n {
                out.push(rad * ang.sin());
            }
        }
        out
    }

    fn indexer_score_ref(
        q: &[f32],
        weights: &[f32],
        k: &[f32],
        ti: usize,
        h: usize,
        d: usize,
        key_row: usize,
    ) -> f32 {
        let koff = key_row * d;
        let mut acc = 0.0f32;
        for hi in 0..h {
            let qoff = (ti * h + hi) * d;
            let mut dot = 0.0f32;
            for di in 0..d {
                dot += q[qoff + di] * k[koff + di];
            }
            acc = weights[ti * h + hi].mul_add(dot.max(0.0), acc);
        }
        acc
    }

    fn sparse_indexer_scores_ref(
        q: &[f32],
        weights: &[f32],
        k: &[f32],
        t: usize,
        h: usize,
        d: usize,
        m: usize,
        ratio: u32,
        q_start_pos: i32,
    ) -> Vec<f32> {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let mut out = vec![0.0f32; t * m];
        for ti in 0..t {
            let pos = q_start_pos + ti as i32;
            let visible = if pos >= 0 { (pos + 1) / r } else { 0 };
            for mi in 0..m {
                out[ti * m + mi] = if mi as i32 >= visible {
                    f32::NEG_INFINITY
                } else {
                    indexer_score_ref(q, weights, k, ti, h, d, mi)
                };
            }
        }
        out
    }

    fn sparse_indexer_candidates_ref(
        q: &[f32],
        weights: &[f32],
        k: &[f32],
        blocks: &[i32],
        t: usize,
        h: usize,
        d: usize,
        m: usize,
        ratio: u32,
        q_start_pos: i32,
        block_size: usize,
        block_cols: usize,
    ) -> Vec<f32> {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let width = block_cols * block_size;
        let mut out = vec![0.0f32; t * width];
        for ti in 0..t {
            let pos = q_start_pos + ti as i32;
            let visible: i64 = if pos >= 0 {
                ((pos + 1) / r) as i64
            } else {
                0
            };
            let brow = &blocks[ti * block_cols..(ti + 1) * block_cols];
            for p in 0..width {
                let blk = brow[p / block_size];
                let key_row = if blk >= 0 {
                    blk as i64 * block_size as i64 + (p % block_size) as i64
                } else {
                    -1
                };
                let idx = ti * width + p;
                if key_row >= 0 && (key_row as usize) < m && key_row < visible
                {
                    out[idx] =
                        indexer_score_ref(q, weights, k, ti, h, d, key_row as usize);
                } else {
                    out[idx] = f32::NEG_INFINITY;
                }
            }
        }
        out
    }

    fn assert_indexer_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut masked = 0usize;
        let mut finite = 0usize;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w == f32::NEG_INFINITY {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{what}: masked entry {i} got {g} want {w}"
                );
                masked += 1;
                continue;
            }
            assert!(
                g.is_finite(),
                "{what}: unmasked entry {i} non-finite got {g} want {w}"
            );
            let diff = (g - w).abs();
            let scale = g.abs().max(w.abs()).max(1.0);
            max_abs = max_abs.max(diff);
            max_rel = max_rel.max(diff / scale);
            assert!(
                diff <= 2e-2 || diff <= 1e-3 * scale,
                "{what}: entry {i} got {g} want {w} abs_diff={diff}"
            );
            finite += 1;
        }
        assert_eq!(finite + masked, got.len());
        println!(
            "{what}: finite={finite} masked={masked} max_abs={max_abs:.6} max_rel={max_rel:.6}"
        );
    }

    fn assert_fp4_matches_bf16_tight(
        got: &[f32],
        want: &[f32],
        tol: f32,
        what: &str,
    ) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w == f32::NEG_INFINITY {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{what}: masked entry {i} got {g} want {w}"
                );
                continue;
            }
            assert!(
                g.is_finite(),
                "{what}: entry {i} non-finite got {g} want {w}"
            );
            let diff = (g - w).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= tol,
                "{what}: entry {i} got {g} want {w} abs_diff={diff} > {tol}"
            );
        }
        println!("{what}: max_abs_diff={max_diff:.9}");
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nax_indexer_scores_direct(
        mla: &MlaDsaKernels,
        enc: &mut bf_metal::ComputeEncoder<'_>,
        q_idx: &bf_metal::Buffer,
        weights: &bf_metal::Buffer,
        k_idx: &bf_metal::Buffer,
        scores: &bf_metal::Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        let pipe = mla
            .sparse_indexer_scores_nax_bf16
            .as_ref()
            .expect("NAX indexer scores pipeline");
        enc.set_pipeline(pipe);
        enc.set_buffer(0, q_idx, 0);
        enc.set_buffer(1, weights, 0);
        enc.set_buffer(2, k_idx, 0);
        enc.set_buffer(3, scores, 0);
        enc.set_bytes(4, &t.to_le_bytes());
        enc.set_bytes(5, &h.to_le_bytes());
        enc.set_bytes(6, &d.to_le_bytes());
        enc.set_bytes(7, &m.to_le_bytes());
        enc.set_bytes(8, &ratio.to_le_bytes());
        enc.set_bytes(9, &q_start_pos.to_le_bytes());
        enc.dispatch_threadgroups(
            ((m as usize).div_ceil(64), (t as usize).div_ceil(4), 1),
            (128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nax_indexer_candidates_direct(
        mla: &MlaDsaKernels,
        enc: &mut bf_metal::ComputeEncoder<'_>,
        q_idx: &bf_metal::Buffer,
        weights: &bf_metal::Buffer,
        k_idx: &bf_metal::Buffer,
        blocks: &bf_metal::Buffer,
        scores: &bf_metal::Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
        block_size: u32,
        block_cols: u32,
    ) {
        let pipe = mla
            .sparse_indexer_scores_candidates_nax_bf16
            .as_ref()
            .expect("NAX indexer candidates pipeline");
        enc.set_pipeline(pipe);
        enc.set_buffer(0, q_idx, 0);
        enc.set_buffer(1, weights, 0);
        enc.set_buffer(2, k_idx, 0);
        enc.set_buffer(3, blocks, 0);
        enc.set_buffer(4, scores, 0);
        enc.set_bytes(5, &t.to_le_bytes());
        enc.set_bytes(6, &h.to_le_bytes());
        enc.set_bytes(7, &d.to_le_bytes());
        enc.set_bytes(8, &m.to_le_bytes());
        enc.set_bytes(9, &ratio.to_le_bytes());
        enc.set_bytes(10, &q_start_pos.to_le_bytes());
        enc.set_bytes(11, &block_size.to_le_bytes());
        enc.set_bytes(12, &block_cols.to_le_bytes());
        let width = (block_cols as usize) * (block_size as usize);
        enc.dispatch_threadgroups(
            (width.div_ceil(32), t as usize, 1),
            (128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nax_indexer_scores_fp4_direct(
        mla: &MlaDsaKernels,
        enc: &mut bf_metal::ComputeEncoder<'_>,
        q_idx: &bf_metal::Buffer,
        weights: &bf_metal::Buffer,
        k_packed: &bf_metal::Buffer,
        scores: &bf_metal::Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
    ) {
        let pipe = mla
            .sparse_indexer_scores_nax_fp4
            .as_ref()
            .expect("NAX FP4 indexer scores pipeline");
        enc.set_pipeline(pipe);
        enc.set_buffer(0, q_idx, 0);
        enc.set_buffer(1, weights, 0);
        enc.set_buffer(2, k_packed, 0);
        enc.set_buffer(3, scores, 0);
        enc.set_bytes(4, &t.to_le_bytes());
        enc.set_bytes(5, &h.to_le_bytes());
        enc.set_bytes(6, &d.to_le_bytes());
        enc.set_bytes(7, &m.to_le_bytes());
        enc.set_bytes(8, &ratio.to_le_bytes());
        enc.set_bytes(9, &q_start_pos.to_le_bytes());
        enc.dispatch_threadgroups(
            ((m as usize).div_ceil(64), (t as usize).div_ceil(4), 1),
            (128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nax_indexer_candidates_fp4_direct(
        mla: &MlaDsaKernels,
        enc: &mut bf_metal::ComputeEncoder<'_>,
        q_idx: &bf_metal::Buffer,
        weights: &bf_metal::Buffer,
        k_packed: &bf_metal::Buffer,
        blocks: &bf_metal::Buffer,
        scores: &bf_metal::Buffer,
        t: u32,
        h: u32,
        d: u32,
        m: u32,
        ratio: u32,
        q_start_pos: i32,
        block_size: u32,
        block_cols: u32,
    ) {
        let pipe = mla
            .sparse_indexer_scores_candidates_nax_fp4
            .as_ref()
            .expect("NAX FP4 indexer candidates pipeline");
        enc.set_pipeline(pipe);
        enc.set_buffer(0, q_idx, 0);
        enc.set_buffer(1, weights, 0);
        enc.set_buffer(2, k_packed, 0);
        enc.set_buffer(3, blocks, 0);
        enc.set_buffer(4, scores, 0);
        enc.set_bytes(5, &t.to_le_bytes());
        enc.set_bytes(6, &h.to_le_bytes());
        enc.set_bytes(7, &d.to_le_bytes());
        enc.set_bytes(8, &m.to_le_bytes());
        enc.set_bytes(9, &ratio.to_le_bytes());
        enc.set_bytes(10, &q_start_pos.to_le_bytes());
        enc.set_bytes(11, &block_size.to_le_bytes());
        enc.set_bytes(12, &block_cols.to_le_bytes());
        let width = (block_cols as usize) * (block_size as usize);
        enc.dispatch_threadgroups(
            (width.div_ceil(32), t as usize, 1),
            (128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_indexer_scores_case(
        d: &Device,
        queue: &CommandQueue,
        mla: &MlaDsaKernels,
        t: usize,
        h: usize,
        m: usize,
        ratio: u32,
        q_start_pos: i32,
        seed: u32,
        direct_nax: bool,
        via_public: bool,
    ) {
        let dim = 128usize;
        let q_raw = randn_f32(t * h * dim, seed, 1.0);
        let w = randn_f32(t * h, seed.wrapping_add(1), 1.0);
        let k_raw = randn_f32(m * dim, seed.wrapping_add(2), 1.0);
        let q_bytes = encode_bf16(&q_raw);
        let k_bytes = encode_bf16(&k_raw);
        let want = sparse_indexer_scores_ref(
            &decode_bf16(&q_bytes),
            &w,
            &decode_bf16(&k_bytes),
            t,
            h,
            dim,
            m,
            ratio,
            q_start_pos,
        );
        let what = format!(
            "indexer scores T={t} H={h} M={m} ratio={ratio} pos={q_start_pos}"
        );
        let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
        let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
        if direct_nax {
            let outb = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * m]))
                .unwrap();
            run_gpu(queue, |enc| {
                run_nax_indexer_scores_direct(
                    mla,
                    enc,
                    &qb,
                    &wb,
                    &kb,
                    &outb,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                );
            });
            let got = decode_f32(outb.as_bytes());
            assert_indexer_close(&got, &want, &format!("{what} [direct NAX]"));
        }
        if via_public {
            let outb = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * m]))
                .unwrap();
            run_gpu(queue, |enc| {
                mla.sparse_indexer_scores_bf16(
                    enc,
                    &qb,
                    &wb,
                    &kb,
                    &outb,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                );
            });
            let got = decode_f32(outb.as_bytes());
            assert_indexer_close(&got, &want, &format!("{what} [dispatch]"));
        }
    }

    #[test]
    fn nax_sparse_indexer_scores_matches_cpu_and_dispatch() {
        let d = device();
        let queue = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        assert!(
            mla.has_nax_indexer(),
            "expected Metal 4 NAX indexer pipelines on this device"
        );

        for (i, &(t, h, m, ratio, q_start_pos)) in [
            (1usize, 64usize, 517usize, 2u32, 300i32),
            (3, 64, 17, 1, 10),
            (3, 64, 17, 1, -2),
            (5, 64, 63, 1, 55),
            (5, 64, 63, 1, 100),
            (5, 64, 63, 0, 57),
            (19, 64, 130, 2, 100),
            (5, 16, 63, 1, 50),
            (5, 128, 63, 2, 60),
        ]
        .iter()
        .enumerate()
        {
            check_indexer_scores_case(
                &d,
                &queue,
                &mla,
                t,
                h,
                m,
                ratio,
                q_start_pos,
                101 + i as u32 * 17,
                true,
                true,
            );
        }

        // Byte-offset path into padded Q/weights/scores buffers (tiled prefill).
        {
            let (t, h, dim, m) = (5usize, 64usize, 128usize, 130usize);
            let (ratio, q_start_pos) = (2u32, 100i32);
            let q_raw = randn_f32(t * h * dim, 701, 1.0);
            let w = randn_f32(t * h, 702, 1.0);
            let k_raw = randn_f32(m * dim, 703, 1.0);
            let q_bytes = encode_bf16(&q_raw);
            let k_bytes = encode_bf16(&k_raw);
            let want = sparse_indexer_scores_ref(
                &decode_bf16(&q_bytes),
                &w,
                &decode_bf16(&k_bytes),
                t,
                h,
                dim,
                m,
                ratio,
                q_start_pos,
            );
            let mut q_pad = vec![0xAAu8; 256];
            q_pad.extend_from_slice(&q_bytes);
            let mut w_pad = vec![0xBBu8; 256];
            w_pad.extend_from_slice(&encode_f32(&w));
            let out_bytes = encode_f32(&vec![12345.0f32; t * m]);
            let mut s_pad = vec![0xCCu8; 256];
            s_pad.extend_from_slice(&out_bytes);
            let qb = d.new_buffer_with_bytes(&q_pad).unwrap();
            let wb = d.new_buffer_with_bytes(&w_pad).unwrap();
            let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
            let sb = d.new_buffer_with_bytes(&s_pad).unwrap();
            run_gpu(&queue, |enc| {
                mla.sparse_indexer_scores_bf16_at(
                    enc,
                    &qb,
                    256,
                    &wb,
                    256,
                    &kb,
                    &sb,
                    256,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                );
            });
            let bytes = sb.as_bytes();
            assert!(bytes[..256].iter().all(|&b| b == 0xCC));
            let got = decode_f32(&bytes[256..256 + t * m * 4]);
            assert_indexer_close(&got, &want, "indexer scores offset [dispatch]");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn candidate_blocks_for_test(
        t: usize,
        m: usize,
        ratio: u32,
        q_start_pos: i32,
        block_size: usize,
        block_cols: usize,
        seed: u32,
    ) -> Vec<i32> {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let n_blocks = m.div_ceil(block_size);
        let mut out = vec![0i32; t * block_cols];
        let mut state = seed;
        for ti in 0..t {
            let pos = q_start_pos + ti as i32;
            let visible = if pos >= 0 {
                ((pos + 1) / r).max(0) as usize
            } else {
                0
            };
            let vis_blocks = visible.div_ceil(block_size);
            for bi in 0..block_cols {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let blk: i32 = if bi == 0 {
                    -1
                } else if bi == 1 {
                    (n_blocks + 1 + ((state >> 16) as usize % 2)) as i32
                } else if bi == 2 {
                    if vis_blocks < n_blocks {
                        vis_blocks as i32
                    } else {
                        -1
                    }
                } else if bi == 3 {
                    0
                } else {
                    match (state >> 16) as usize % 6 {
                        0 => -1,
                        1 => (n_blocks + 1) as i32,
                        2 if vis_blocks < n_blocks => {
                            let span = n_blocks - vis_blocks;
                            (vis_blocks + (((state as usize) >> 8) % span)) as i32
                        }
                        _ => {
                            (((state as usize) >> 8) % n_blocks.max(1)) as i32
                        }
                    }
                };
                out[ti * block_cols + bi] = blk;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn check_indexer_candidates_case(
        d: &Device,
        queue: &CommandQueue,
        mla: &MlaDsaKernels,
        t: usize,
        m: usize,
        ratio: u32,
        q_start_pos: i32,
        block_size: usize,
        block_cols: usize,
        seed: u32,
        direct_nax: bool,
        via_public: bool,
    ) {
        let h = 64usize;
        let dim = 128usize;
        let width = block_cols * block_size;
        let q_raw = randn_f32(t * h * dim, seed, 1.0);
        let w = randn_f32(t * h, seed.wrapping_add(1), 1.0);
        let k_raw = randn_f32(m * dim, seed.wrapping_add(2), 1.0);
        let blocks = candidate_blocks_for_test(
            t,
            m,
            ratio,
            q_start_pos,
            block_size,
            block_cols,
            seed.wrapping_add(3),
        );
        let q_bytes = encode_bf16(&q_raw);
        let k_bytes = encode_bf16(&k_raw);
        let want = sparse_indexer_candidates_ref(
            &decode_bf16(&q_bytes),
            &w,
            &decode_bf16(&k_bytes),
            &blocks,
            t,
            h,
            dim,
            m,
            ratio,
            q_start_pos,
            block_size,
            block_cols,
        );
        let what = format!(
            "indexer candidates T={t} M={m} W={width} ratio={ratio} pos={q_start_pos}"
        );
        let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
        let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
        let blkb = d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
        if direct_nax {
            let outb = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * width]))
                .unwrap();
            run_gpu(queue, |enc| {
                run_nax_indexer_candidates_direct(
                    mla,
                    enc,
                    &qb,
                    &wb,
                    &kb,
                    &blkb,
                    &outb,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                    block_size as u32,
                    block_cols as u32,
                );
            });
            let got = decode_f32(outb.as_bytes());
            assert_indexer_close(&got, &want, &format!("{what} [direct NAX]"));
        }
        if via_public {
            let outb = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * width]))
                .unwrap();
            run_gpu(queue, |enc| {
                mla.sparse_indexer_scores_candidates_bf16(
                    enc,
                    &qb,
                    0,
                    &wb,
                    0,
                    &kb,
                    &blkb,
                    &outb,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                    block_size as u32,
                    block_cols as u32,
                );
            });
            let got = decode_f32(outb.as_bytes());
            assert_indexer_close(&got, &want, &format!("{what} [dispatch]"));
        }
    }

    #[test]
    fn nax_sparse_indexer_scores_candidates_matches_cpu_and_dispatch() {
        let d = device();
        let queue = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        assert!(
            mla.has_nax_indexer(),
            "expected Metal 4 NAX indexer pipelines on this device"
        );

        for (i, &(t, m, ratio, q_start_pos, block_size, block_cols)) in [
            (1usize, 130usize, 2u32, 20i32, 8usize, 5usize),
            (3, 63, 1, 30, 8, 7),
            (3, 63, 1, -2, 8, 4),
            (5, 17, 1, 5, 4, 4),
            (19, 517, 2, 400, 8, 9),
            (2, 1024, 2, 700, 8, 32),
            (5, 63, 0, 57, 8, 11),
        ]
        .iter()
        .enumerate()
        {
            check_indexer_candidates_case(
                &d,
                &queue,
                &mla,
                t,
                m,
                ratio,
                q_start_pos,
                block_size,
                block_cols,
                301 + i as u32 * 19,
                true,
                true,
            );
        }

        // Byte-offset Q/weights path (ragged batched prefill).
        {
            let (t, m, h, dim) = (5usize, 130usize, 64usize, 128usize);
            let (block_size, block_cols) = (8usize, 8usize);
            let (ratio, q_start_pos) = (2u32, 50i32);
            let width = block_size * block_cols;
            let q_raw = randn_f32(t * h * dim, 901, 1.0);
            let w = randn_f32(t * h, 902, 1.0);
            let k_raw = randn_f32(m * dim, 903, 1.0);
            let blocks = candidate_blocks_for_test(
                t,
                m,
                ratio,
                q_start_pos,
                block_size,
                block_cols,
                904,
            );
            let q_bytes = encode_bf16(&q_raw);
            let k_bytes = encode_bf16(&k_raw);
            let want = sparse_indexer_candidates_ref(
                &decode_bf16(&q_bytes),
                &w,
                &decode_bf16(&k_bytes),
                &blocks,
                t,
                h,
                dim,
                m,
                ratio,
                q_start_pos,
                block_size,
                block_cols,
            );
            let mut q_pad = vec![0xAAu8; 256];
            q_pad.extend_from_slice(&q_bytes);
            let mut w_pad = vec![0xBBu8; 256];
            w_pad.extend_from_slice(&encode_f32(&w));
            let qb = d.new_buffer_with_bytes(&q_pad).unwrap();
            let wb = d.new_buffer_with_bytes(&w_pad).unwrap();
            let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
            let blkb = d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
            let outb = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * width]))
                .unwrap();
            run_gpu(&queue, |enc| {
                mla.sparse_indexer_scores_candidates_bf16(
                    enc,
                    &qb,
                    256,
                    &wb,
                    256,
                    &kb,
                    &blkb,
                    &outb,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                    block_size as u32,
                    block_cols as u32,
                );
            });
            let got = decode_f32(outb.as_bytes());
            assert_indexer_close(
                &got,
                &want,
                "indexer candidates offset q/weights [dispatch]",
            );
        }
    }

    #[test]
    fn nax_sparse_indexer_scores_fp4_and_candidates_match_bf16_reference() {
        let d = device();
        let queue = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        assert!(
            mla.has_nax_indexer(),
            "expected Metal 4 NAX FP4 indexer pipelines on this device"
        );

        // Non-multiple-of-tile M values exercise full tiles, partial tiles,
        // tail masking and out-of-range rows.
        for (i, &(t, h, m, ratio, q_start_pos)) in [
            (1usize, 64usize, 1usize, 1u32, 0i32),
            (3, 64, 17, 1, 10),
            (5, 64, 64, 2, 120),
            (7, 64, 130, 1, 129),
            (4, 64, 600, 2, 1195),
        ]
        .iter()
        .enumerate()
        {
            let dim = 128usize;
            let seed = 1301 + i as u32 * 29;
            let q_raw = randn_f32(t * h * dim, seed, 1.0);
            let w = randn_f32(t * h, seed + 1, 1.0);
            let k_raw = randn_f32(m * dim, seed + 2, 1.0);
            let q_bytes = encode_bf16(&q_raw);
            let k_bytes = encode_bf16(&k_raw);
            let kq_vals =
                act_quant_fp4_gs32_e8m0_ref(&decode_bf16(&k_bytes));
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
            let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
            let kq_buf = d.new_buffer(m * dim * 2).unwrap();
            let kp_buf = d
                .new_buffer(m * (dim / 2 + dim / 32))
                .unwrap();
            run_gpu(&queue, |enc| {
                mla.act_quant_fp4_gs32_e8m0(
                    enc,
                    &kb,
                    &kq_buf,
                    m as u32,
                    dim as u32,
                );
            });
            run_gpu(&queue, |enc| {
                mla.pack_fp4_gs32_e8m0(
                    enc,
                    &kb,
                    &kp_buf,
                    m as u32,
                    dim as u32,
                );
            });
            let out_bf = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * m]))
                .unwrap();
            let out_fp4 = d
                .new_buffer_with_bytes(&encode_f32(&vec![12345.0f32; t * m]))
                .unwrap();
            run_gpu(&queue, |enc| {
                run_nax_indexer_scores_direct(
                    &mla,
                    enc,
                    &qb,
                    &wb,
                    &kq_buf,
                    &out_bf,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                );
            });
            run_gpu(&queue, |enc| {
                run_nax_indexer_scores_fp4_direct(
                    &mla,
                    enc,
                    &qb,
                    &wb,
                    &kp_buf,
                    &out_fp4,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                );
            });
            let got = decode_f32(out_fp4.as_bytes());
            let want_bf = decode_f32(out_bf.as_bytes());
            let what = format!(
                "NAX FP4 scores T={t} H={h} M={m} ratio={ratio} pos={q_start_pos}"
            );
            assert_fp4_matches_bf16_tight(&got, &want_bf, 1e-4, &what);
            let want_cpu = sparse_indexer_scores_ref(
                &decode_bf16(&q_bytes),
                &w,
                &kq_vals,
                t,
                h,
                dim,
                m,
                ratio,
                q_start_pos,
            );
            assert_indexer_close(&got, &want_cpu, &what);
        }

        for (i, &(t, m, ratio, q_start_pos, block_size, block_cols)) in [
            (1usize, 1usize, 1u32, 0i32, 8usize, 4usize),
            (3, 17, 1, 5, 4, 4),
            (5, 64, 2, 80, 8, 4),
            (3, 130, 2, 20, 8, 5),
            (5, 600, 1, 500, 8, 9),
        ]
        .iter()
        .enumerate()
        {
            let h = 64usize;
            let dim = 128usize;
            let width = block_size * block_cols;
            let seed = 1501 + i as u32 * 31;
            let q_raw = randn_f32(t * h * dim, seed, 1.0);
            let w = randn_f32(t * h, seed + 1, 1.0);
            let k_raw = randn_f32(m * dim, seed + 2, 1.0);
            let blocks = candidate_blocks_for_test(
                t,
                m,
                ratio,
                q_start_pos,
                block_size,
                block_cols,
                seed + 3,
            );
            let q_bytes = encode_bf16(&q_raw);
            let k_bytes = encode_bf16(&k_raw);
            let kq_vals =
                act_quant_fp4_gs32_e8m0_ref(&decode_bf16(&k_bytes));
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let wb = d.new_buffer_with_bytes(&encode_f32(&w)).unwrap();
            let kb = d.new_buffer_with_bytes(&k_bytes).unwrap();
            let blkb =
                d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
            let kq_buf = d.new_buffer(m * dim * 2).unwrap();
            let kp_buf = d
                .new_buffer(m * (dim / 2 + dim / 32))
                .unwrap();
            run_gpu(&queue, |enc| {
                mla.act_quant_fp4_gs32_e8m0(
                    enc,
                    &kb,
                    &kq_buf,
                    m as u32,
                    dim as u32,
                );
            });
            run_gpu(&queue, |enc| {
                mla.pack_fp4_gs32_e8m0(
                    enc,
                    &kb,
                    &kp_buf,
                    m as u32,
                    dim as u32,
                );
            });
            let out_bf = d
                .new_buffer_with_bytes(&encode_f32(&vec![
                    12345.0f32;
                    t * width
                ]))
                .unwrap();
            let out_fp4 = d
                .new_buffer_with_bytes(&encode_f32(&vec![
                    12345.0f32;
                    t * width
                ]))
                .unwrap();
            run_gpu(&queue, |enc| {
                run_nax_indexer_candidates_direct(
                    &mla,
                    enc,
                    &qb,
                    &wb,
                    &kq_buf,
                    &blkb,
                    &out_bf,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                    block_size as u32,
                    block_cols as u32,
                );
            });
            run_gpu(&queue, |enc| {
                run_nax_indexer_candidates_fp4_direct(
                    &mla,
                    enc,
                    &qb,
                    &wb,
                    &kp_buf,
                    &blkb,
                    &out_fp4,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start_pos,
                    block_size as u32,
                    block_cols as u32,
                );
            });
            let got = decode_f32(out_fp4.as_bytes());
            let want_bf = decode_f32(out_bf.as_bytes());
            let what = format!(
                "NAX FP4 candidates T={t} M={m} W={width} ratio={ratio} pos={q_start_pos}"
            );
            assert_fp4_matches_bf16_tight(&got, &want_bf, 1e-4, &what);
            let want_cpu = sparse_indexer_candidates_ref(
                &decode_bf16(&q_bytes),
                &w,
                &kq_vals,
                &blocks,
                t,
                h,
                dim,
                m,
                ratio,
                q_start_pos,
                block_size,
                block_cols,
            );
            assert_indexer_close(&got, &want_cpu, &what);
        }
    }

    #[test]
    fn gate_fast_matches_single_kernel() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let dim = 128usize;
        let e = 384usize;
        let topk = 6usize;
        let route_scale = 2.5f32;
        let x = lcg_f32(t * dim, 301, 0.5);
        let w = lcg_f32(e * dim, 302, 0.2);
        let bias = lcg_f32(e, 303, 0.1);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&bias)).unwrap();
        let idx_old = d.new_buffer(t * topk * 4).unwrap();
        let w_old = d.new_buffer(t * topk * 4).unwrap();
        let idx_fast = d.new_buffer(t * topk * 4).unwrap();
        let w_fast = d.new_buffer(t * topk * 4).unwrap();
        let scores = d.new_buffer(t * e * 4).unwrap();
        run_gpu(&q, |enc| {
            k.gate_sqrtsoftplus_topk(
                enc,
                &xb,
                &wb,
                &bb,
                &idx_old,
                &w_old,
                t as u32,
                dim as u32,
                e as u32,
                topk as u32,
                route_scale,
            );
        });
        run_gpu(&q, |enc| {
            k.gate_sqrtsoftplus_topk_fast(
                enc,
                &xb,
                &wb,
                &bb,
                &idx_fast,
                &w_fast,
                &scores,
                t as u32,
                dim as u32,
                e as u32,
                topk as u32,
                route_scale,
            );
        });
        let got_idx_old = decode_u32(idx_old.as_bytes());
        let got_idx_fast = decode_u32(idx_fast.as_bytes());
        assert_eq!(got_idx_fast, got_idx_old, "gate fast indices");
        let got_w_old = decode_f32(w_old.as_bytes());
        let got_w_fast = decode_f32(w_fast.as_bytes());
        assert_close(&got_w_fast, &got_w_old, 1e-5, "gate fast weights");
    }

    #[test]
    fn hc_mix_fast_matches_single_kernel() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let dim = 64usize;
        let hc = 4usize;
        let eps = 1e-6f32;
        let h = lcg_f32(t * hc * dim, 311, 0.5);
        let fn_w = lcg_f32(24 * hc * dim, 312, 0.2);
        let scale = vec![0.5f32, 0.25, 0.75];
        let base = lcg_f32(24, 313, 0.3);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();
        let pre_old = d.new_buffer(t * hc * 4).unwrap();
        let post_old = d.new_buffer(t * hc * 4).unwrap();
        let comb_old = d.new_buffer(t * hc * hc * 4).unwrap();
        let pre_fast = d.new_buffer(t * hc * 4).unwrap();
        let post_fast = d.new_buffer(t * hc * 4).unwrap();
        let comb_fast = d.new_buffer(t * hc * hc * 4).unwrap();
        let partials = d.new_buffer(t * 25 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn(
                enc,
                &hb,
                &fnb,
                &sb,
                &bb,
                &pre_old,
                &post_old,
                &comb_old,
                t as u32,
                dim as u32,
                eps,
            );
        });
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn_fast(
                enc,
                &hb,
                &fnb,
                &sb,
                &bb,
                &partials,
                &pre_fast,
                &post_fast,
                &comb_fast,
                t as u32,
                dim as u32,
                eps,
            );
        });
        assert_close(
            &decode_f32(pre_fast.as_bytes()),
            &decode_f32(pre_old.as_bytes()),
            1e-5,
            "hc fast pre",
        );
        assert_close(
            &decode_f32(post_fast.as_bytes()),
            &decode_f32(post_old.as_bytes()),
            1e-5,
            "hc fast post",
        );
        assert_close(
            &decode_f32(comb_fast.as_bytes()),
            &decode_f32(comb_old.as_bytes()),
            1e-5,
            "hc fast comb",
        );
    }

    #[test]
    fn moe_combine_hc_post_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 2usize;
        let topk = 3usize;
        let dim = 64usize;
        let routed = lcg_f32(t * topk * dim, 321, 0.5);
        let shared = lcg_f32(t * dim, 322, 0.5);
        let h = lcg_f32(t * 4 * dim, 323, 0.5);
        let post = lcg_f32(t * 4, 324, 0.5);
        let comb = lcg_f32(t * 16, 325, 0.5);
        let routed_b =
            d.new_buffer_with_bytes(&encode_f32(&routed)).unwrap();
        let shared_b =
            d.new_buffer_with_bytes(&encode_bf16(&shared)).unwrap();
        let h_b = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let post_b = d.new_buffer_with_bytes(&encode_f32(&post)).unwrap();
        let comb_b = d.new_buffer_with_bytes(&encode_f32(&comb)).unwrap();
        let ffn_out = d.new_buffer(t * dim * 2).unwrap();
        let h_unfused = d.new_buffer(t * 4 * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.moe_combine_bf16(
                enc,
                &routed_b,
                &shared_b,
                &ffn_out,
                t as u32,
                topk as u32,
                dim as u32,
            );
            enc.memory_barrier_buffers();
            k.hc_post_bf16(
                enc,
                &ffn_out,
                &h_b,
                &post_b,
                &comb_b,
                &h_unfused,
                t as u32,
                dim as u32,
            );
        });
        let h_fused =
            d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        run_gpu(&q, |enc| {
            k.moe_combine_hc_post_bf16(
                enc,
                &routed_b,
                &shared_b,
                &h_fused,
                &post_b,
                &comb_b,
                &h_fused,
                t as u32,
                topk as u32,
                dim as u32,
            );
        });
        assert_close(
            &decode_bf16(h_fused.as_bytes()),
            &decode_bf16(h_unfused.as_bytes()),
            1e-4,
            "moe_combine_hc_post_bf16",
        );
    }

    #[test]
    fn map_experts_to_slots_maps_hits_and_min_miss() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 16usize;
        let r = 5usize;
        let layer_idx = 7u32;
        let gate_idx = [2u32, 5, 1, 5, 2];
        let mut e2s = vec![u32::MAX; e];
        e2s[2] = 3;
        e2s[5] = 1;
        e2s[1] = 7;
        let gib = d.new_buffer_with_bytes(&encode_u32(&gate_idx)).unwrap();
        let e2sb = d.new_buffer_with_bytes(&encode_u32(&e2s)).unwrap();
        let outsb = d.new_buffer(r * 4).unwrap();
        let logb = d.new_buffer(40 * 4).unwrap();
        let missb = d
            .new_buffer_with_bytes(&encode_u32(&[u32::MAX]))
            .unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots(
                enc,
                &gib,
                &e2sb,
                &outsb,
                &logb,
                &missb,
                r as u32,
                e as u32,
                layer_idx,
            );
        });
        assert_eq!(decode_u32(missb.as_bytes()), vec![u32::MAX]);
        assert_eq!(
            decode_u32(outsb.as_bytes()),
            vec![3u32, 1, 7, 1, 3],
            "all-hit slot mapping"
        );
        let log = decode_u32(logb.as_bytes());
        assert_eq!(
            &log[(layer_idx as usize * r)..((layer_idx as usize + 1) * r)],
            &gate_idx[..]
        );

        // Miss on layer 3 then layer 1; minimum missing layer wins and missing
        // experts map to safe slot 0.
        let r2 = 4usize;
        let gate_miss3 = [1u32, 9, 3, 9];
        let gib3 =
            d.new_buffer_with_bytes(&encode_u32(&gate_miss3)).unwrap();
        let outs3 = d.new_buffer(r2 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots(
                enc,
                &gib3,
                &e2sb,
                &outs3,
                &logb,
                &missb,
                r2 as u32,
                e as u32,
                3,
            );
        });
        assert_eq!(decode_u32(missb.as_bytes()), vec![3]);
        assert_eq!(decode_u32(outs3.as_bytes()), vec![7u32, 0, 0, 0]);

        let gate_miss1 = [2u32, 9, 5, 9];
        let gib1 =
            d.new_buffer_with_bytes(&encode_u32(&gate_miss1)).unwrap();
        let outs1 = d.new_buffer(r2 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots(
                enc,
                &gib1,
                &e2sb,
                &outs1,
                &logb,
                &missb,
                r2 as u32,
                e as u32,
                1,
            );
        });
        assert_eq!(decode_u32(missb.as_bytes()), vec![1]);
        assert_eq!(decode_u32(outs1.as_bytes()), vec![3u32, 0, 1, 0]);
        let log = decode_u32(logb.as_bytes());
        assert_eq!(&log[12..16], &gate_miss3[..]);
        assert_eq!(&log[4..8], &gate_miss1[..]);
    }

    #[test]
    fn spec_zero_indirect_tail_skips_subsequent_dispatches() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let kernels = DeepSeekKernels::new(&d).unwrap();
        let src = r#"
#include <metal_stdlib>
using namespace metal;
kernel void bf_test_write_u32(device uint* out [[buffer(0)]],
                              constant uint& value [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
    out[gid] = value;
}
"#;
        let lib = d.compile_library(src, true).unwrap();
        let pipeline = lib.get_pipeline("bf_test_write_u32").unwrap();

        let run = |miss_layer: u32| -> [u32; 3] {
            let indirect_args = d.new_buffer(4 * 12).unwrap();
            let total_slots =
                d.new_buffer_with_bytes(&encode_u32(&[3])).unwrap();
            let miss_buf = d
                .new_buffer_with_bytes(&encode_u32(&[miss_layer]))
                .unwrap();
            let outs: Vec<_> = (0..3)
                .map(|_| d.new_buffer_with_bytes(&[0u8; 4]).unwrap())
                .collect();
            let cb = q.new_command_buffer().unwrap();
            {
                let mut enc = cb.new_compute_encoder().unwrap();
                enc.begin_indirect_recording(indirect_args.clone(), 8);
                for (i, out) in outs.iter().enumerate() {
                    enc.set_pipeline(&pipeline);
                    enc.set_buffer(0, out, 0);
                    let value = (i as u32) + 1;
                    enc.set_bytes(1, &value.to_le_bytes());
                    enc.dispatch_threadgroups((1, 1, 1), (1, 1, 1));
                    if i == 0 {
                        kernels.spec_zero_indirect_tail(
                            &mut enc,
                            &miss_buf,
                            &indirect_args,
                            &total_slots,
                            1,
                        );
                    }
                }
                let recorded = enc.flush_indirect_recording();
                assert_eq!(recorded, 3);
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed().unwrap();
            [
                decode_u32(outs[0].as_bytes())[0],
                decode_u32(outs[1].as_bytes())[0],
                decode_u32(outs[2].as_bytes())[0],
            ]
        };

        assert_eq!(run(u32::MAX), [1, 2, 3]);
        assert_eq!(run(0), [1, 0, 0]);
    }

    #[test]
    fn map_experts_to_slots_and_zero_tail_handles_hit_and_miss() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 16usize;
        let r = 5usize;
        let layer_idx = 7u32;
        let gate_idx = [2u32, 5, 1, 5, 2];
        let mut e2s = vec![u32::MAX; e];
        e2s[2] = 3;
        e2s[5] = 1;
        e2s[1] = 7;
        let gib = d.new_buffer_with_bytes(&encode_u32(&gate_idx)).unwrap();
        let e2sb = d.new_buffer_with_bytes(&encode_u32(&e2s)).unwrap();
        let logb = d.new_buffer(40 * 4).unwrap();
        let slot_start = 2u32;
        let slot_count = 4u32;
        let arg_words = 8usize * 3;
        let init_args: Vec<u32> =
            (0..arg_words as u32).map(|i| i + 100).collect();
        let start = slot_start as usize * 3;
        let end = (slot_start + slot_count) as usize * 3;
        let check_args = |got: &[u32], label: &str| {
            for i in 0..arg_words {
                let want = if i >= start && i < end {
                    0
                } else {
                    init_args[i]
                };
                assert_eq!(got[i], want, "{label} indirect arg word {i}");
            }
        };

        // All-hit layer: mapping updates, indirect args remain untouched.
        let outs_hit = d.new_buffer(r * 4).unwrap();
        let miss_hit =
            d.new_buffer_with_bytes(&encode_u32(&[u32::MAX])).unwrap();
        let args_hit =
            d.new_buffer_with_bytes(&encode_u32(&init_args)).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots_and_zero_tail(
                enc,
                &gib,
                &e2sb,
                &outs_hit,
                &logb,
                &miss_hit,
                r as u32,
                e as u32,
                layer_idx,
                &args_hit,
                slot_start,
                slot_count,
            );
        });
        assert_eq!(decode_u32(miss_hit.as_bytes()), vec![u32::MAX]);
        assert_eq!(decode_u32(outs_hit.as_bytes()), vec![3u32, 1, 7, 1, 3]);
        assert_eq!(
            decode_u32(args_hit.as_bytes()),
            init_args,
            "all-hit must leave indirect args untouched"
        );

        // Miss in this layer: miss_layer records layer_idx, tail slots zeroed.
        let gate_miss = [2u32, 9, 5, 9, 1];
        let gibm =
            d.new_buffer_with_bytes(&encode_u32(&gate_miss)).unwrap();
        let outs_miss = d.new_buffer(r * 4).unwrap();
        let miss_miss =
            d.new_buffer_with_bytes(&encode_u32(&[u32::MAX])).unwrap();
        let args_miss =
            d.new_buffer_with_bytes(&encode_u32(&init_args)).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots_and_zero_tail(
                enc,
                &gibm,
                &e2sb,
                &outs_miss,
                &logb,
                &miss_miss,
                r as u32,
                e as u32,
                layer_idx,
                &args_miss,
                slot_start,
                slot_count,
            );
        });
        assert_eq!(decode_u32(miss_miss.as_bytes()), vec![layer_idx]);
        assert_eq!(
            decode_u32(outs_miss.as_bytes()),
            vec![3u32, 0, 1, 0, 7]
        );
        check_args(&decode_u32(args_miss.as_bytes()), "this-layer miss");

        // Earlier layer missed: even all-hit routes zero the tail.
        let outs_early = d.new_buffer(r * 4).unwrap();
        let miss_early =
            d.new_buffer_with_bytes(&encode_u32(&[3u32])).unwrap();
        let args_early =
            d.new_buffer_with_bytes(&encode_u32(&init_args)).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots_and_zero_tail(
                enc,
                &gib,
                &e2sb,
                &outs_early,
                &logb,
                &miss_early,
                r as u32,
                e as u32,
                layer_idx,
                &args_early,
                slot_start,
                slot_count,
            );
        });
        assert_eq!(decode_u32(miss_early.as_bytes()), vec![3]);
        assert_eq!(
            decode_u32(outs_early.as_bytes()),
            vec![3u32, 1, 7, 1, 3]
        );
        check_args(
            &decode_u32(args_early.as_bytes()),
            "earlier-layer miss",
        );
    }

    #[test]
    fn mxfp8_rows4_dual_linear_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let na = 32usize;
        let nb = 16usize;
        let kk = 128usize;
        let x = lcg_f32(kk, 1001, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (wa_words, sa, _) = build_mxfp8_random(na, kk, 1002);
        let (wb_words, sb, _) = build_mxfp8_random(nb, kk, 1003);
        let wab = d.new_buffer_with_bytes(&encode_u32(&wa_words)).unwrap();
        let sab = d.new_buffer_with_bytes(&sa).unwrap();
        let wbb = d.new_buffer_with_bytes(&encode_u32(&wb_words)).unwrap();
        let sbb = d.new_buffer_with_bytes(&sb).unwrap();

        let ya_f = d.new_buffer(na * 2).unwrap();
        let yb_f = d.new_buffer(nb * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_dual_linear_bf16(
                enc, &xb, &wab, &sab, &ya_f, &wbb, &sbb, &yb_f,
                na as u32, nb as u32, kk as u32,
            );
        });

        let ya_u = d.new_buffer(na * 2).unwrap();
        let yb_u = d.new_buffer(nb * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_linear_bf16(
                enc, &xb, &wab, &sab, &ya_u, 1, na as u32, kk as u32,
            );
            k.mxfp8_linear_bf16(
                enc, &xb, &wbb, &sbb, &yb_u, 1, nb as u32, kk as u32,
            );
        });
        assert_eq!(
            decode_bf16(ya_f.as_bytes()),
            decode_bf16(ya_u.as_bytes()),
            "dual linear ya"
        );
        assert_eq!(
            decode_bf16(yb_f.as_bytes()),
            decode_bf16(yb_u.as_bytes()),
            "dual linear yb"
        );
    }

    #[test]
    fn mxfp8_rows4_wqb_rope_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let hd = 64usize;
        let rd = 32usize;
        let h_heads = 2usize;
        let n = h_heads * hd;
        let kk = 64usize;
        let x = lcg_f32(kk, 1101, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (w_words, s, _) = build_mxfp8_random(n, kk, 1102);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let cos = lcg_f32(rd / 2, 1103, 1.0);
        let sin = lcg_f32(rd / 2, 1104, 1.0);
        let cosb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sinb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();

        let qp_f = d.new_buffer(n * 2).unwrap();
        let qr_f = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_wqb_rope_bf16(
                enc, &xb, &wb, &sb, &qp_f, &cosb, &sinb, &qr_f,
                1, n as u32, kk as u32, hd as u32, rd as u32,
            );
        });

        let qp_u = d.new_buffer(n * 2).unwrap();
        let qr_u = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_linear_bf16(
                enc, &xb, &wb, &sb, &qp_u, 1, n as u32, kk as u32,
            );
            enc.memory_barrier_buffers();
            k.rope_bf16(
                enc, &qp_u, &cosb, &sinb, &qr_u,
                1, h_heads as u32, hd as u32, rd as u32, false,
            );
        });
        assert_eq!(
            decode_bf16(qr_f.as_bytes()),
            decode_bf16(qr_u.as_bytes()),
            "wqb + rope"
        );
    }

    #[test]
    fn mxfp8_rows4_wqb_rope_assemble_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let hd = 64usize;
        let rd = 32usize;
        let h_heads = 2usize;
        let n = h_heads * hd;
        let kk = 64usize;
        let x = lcg_f32(kk, 1151, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (w_words, s, _) = build_mxfp8_random(n, kk, 1152);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let cos = lcg_f32(rd / 2, 1153, 1.0);
        let sin = lcg_f32(rd / 2, 1154, 1.0);
        let cosb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sinb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();
        let old_rows = 2usize;
        let new_rows = 1usize;
        let old = lcg_f32(old_rows * hd, 1155, 0.5);
        let new = lcg_f32(new_rows * hd, 1156, 0.5);
        let oldb = d.new_buffer_with_bytes(&encode_bf16(&old)).unwrap();
        let newb = d.new_buffer_with_bytes(&encode_bf16(&new)).unwrap();
        let dst_f = d.new_buffer((old_rows + new_rows) * hd * 2).unwrap();
        let qr_f = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_wqb_rope_assemble_t1(
                enc, &xb, &wb, &sb, &cosb, &sinb, &qr_f,
                &oldb, &newb, &dst_f, old_rows as u32, new_rows as u32,
                n as u32, kk as u32, hd as u32, rd as u32,
            );
        });
        let qp_u = d.new_buffer(n * 2).unwrap();
        let qr_u = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_linear_bf16(
                enc, &xb, &wb, &sb, &qp_u, 1, n as u32, kk as u32,
            );
            enc.memory_barrier_buffers();
            k.rope_bf16(
                enc, &qp_u, &cosb, &sinb, &qr_u,
                1, h_heads as u32, hd as u32, rd as u32, false,
            );
        });
        assert_eq!(
            decode_bf16(qr_f.as_bytes()),
            decode_bf16(qr_u.as_bytes()),
            "wqb + rope + assemble q_rope"
        );
        let mut want = decode_bf16(&encode_bf16(&old));
        want.extend_from_slice(&decode_bf16(&encode_bf16(&new)));
        assert_eq!(decode_bf16(dst_f.as_bytes()), want, "wqb assemble dst");
    }

    #[test]
    fn mxfp8_woa_act_quant_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let g = 2usize;
        let r = 32usize;
        let kk = 64usize;
        let x = lcg_f32(g * kk, 1201, 0.5);
        let w = lcg_f32(g * r * kk, 1202, 0.2);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();

        let y_f = d.new_buffer(g * r * 2).unwrap();
        let yq_f = d.new_buffer(g * r * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_woa_act_quant_bf16(
                enc, &xb, &wb, &y_f, &yq_f,
                g as u32, r as u32, kk as u32,
            );
        });

        let y_u = d.new_buffer(g * r * 2).unwrap();
        let yq_u = d.new_buffer(g * r * 2).unwrap();
        run_gpu(&q, |enc| {
            k.wo_a_grouped_bf16(
                enc, &xb, &wb, &y_u, 1, g as u32, r as u32, kk as u32,
            );
            enc.memory_barrier_buffers();
            k.act_quant_fp8_gs32(
                enc, &y_u, &yq_u, 1, (g * r) as u32,
            );
        });
        assert_eq!(
            decode_bf16(y_f.as_bytes()),
            decode_bf16(y_u.as_bytes()),
            "wo_a fused y"
        );
        assert_eq!(
            decode_bf16(yq_f.as_bytes()),
            decode_bf16(yq_u.as_bytes()),
            "wo_a fused yq"
        );
    }

    #[test]
    fn mxfp8_wob_hc_post_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 64usize;
        let kk = 64usize;
        let x = lcg_f32(kk, 1251, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let (w_words, s, _) = build_mxfp8_random(n, kk, 1252);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let h = lcg_f32(4 * n, 1253, 0.5);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let post = lcg_f32(4, 1254, 0.2);
        let comb = lcg_f32(16, 1255, 0.2);
        let postb = d.new_buffer_with_bytes(&encode_f32(&post)).unwrap();
        let combb = d.new_buffer_with_bytes(&encode_f32(&comb)).unwrap();

        let attn_f = d.new_buffer(n * 2).unwrap();
        let h_f = d.new_buffer(4 * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_wob_hc_post_t1(
                enc, &xb, &wb, &sb, &attn_f, &hb, &postb, &combb, &h_f,
                n as u32, kk as u32, n as u32,
            );
        });

        let attn_u = d.new_buffer(n * 2).unwrap();
        let h_u = d.new_buffer(4 * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_linear_bf16(
                enc, &xb, &wb, &sb, &attn_u, 1, n as u32, kk as u32,
            );
            enc.memory_barrier_buffers();
            k.hc_post_bf16(
                enc, &attn_u, &hb, &postb, &combb, &h_u, 1, n as u32,
            );
        });
        assert_eq!(
            decode_bf16(attn_f.as_bytes()),
            decode_bf16(attn_u.as_bytes()),
            "wob+hc attn_sub"
        );
        assert_eq!(
            decode_bf16(h_f.as_bytes()),
            decode_bf16(h_u.as_bytes()),
            "wob+hc h_out"
        );
    }

    #[test]
    fn attn_mid_norm_rope_aq_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let qd = 64usize;
        let hd = 64usize;
        let rd = 32usize;
        let eps = 1e-20f32;
        let q_in = lcg_f32(qd, 1301, 0.5);
        let kv_in = lcg_f32(hd, 1302, 0.5);
        let q_norm_w = lcg_f32(qd, 1303, 0.3);
        let kv_norm_w = lcg_f32(hd, 1304, 0.3);
        let cos = lcg_f32(rd / 2, 1305, 1.0);
        let sin = lcg_f32(rd / 2, 1306, 1.0);
        let q_in_b = d.new_buffer_with_bytes(&encode_bf16(&q_in)).unwrap();
        let kv_in_b = d.new_buffer_with_bytes(&encode_bf16(&kv_in)).unwrap();
        let qn_b = d.new_buffer_with_bytes(&encode_bf16(&q_norm_w)).unwrap();
        let kvn_b = d.new_buffer_with_bytes(&encode_bf16(&kv_norm_w)).unwrap();
        let cos_b = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sin_b = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();

        let qr_f = d.new_buffer(qd * 2).unwrap();
        let qrq_f = d.new_buffer(qd * 2).unwrap();
        let kvn_f = d.new_buffer(hd * 2).unwrap();
        let kvr_f = d.new_buffer(hd * 2).unwrap();
        run_gpu(&q, |enc| {
            k.attn_mid_norm_rope_aq_bf16(
                enc, &q_in_b, &qn_b, &qr_f, &qrq_f,
                &kv_in_b, &kvn_b, &kvn_f, &kvr_f,
                &cos_b, &sin_b, qd as u32, hd as u32, rd as u32, eps,
            );
        });

        let qr_u = d.new_buffer(qd * 2).unwrap();
        let qrq_u = d.new_buffer(qd * 2).unwrap();
        let kvn_u = d.new_buffer(hd * 2).unwrap();
        let kvr_u = d.new_buffer(hd * 2).unwrap();
        run_gpu(&q, |enc| {
            k.rmsnorm_act_quant_bf16(
                enc, &q_in_b, &qn_b, &qr_u, &qrq_u,
                1, qd as u32, eps,
            );
            k.rmsnorm_bf16(
                enc, &kv_in_b, &kvn_b, &kvn_u, 1, hd as u32, eps,
            );
            enc.memory_barrier_buffers();
            k.rope_act_quant_bf16(
                enc, &kvn_u, &cos_b, &sin_b, &kvr_u,
                1, 1, hd as u32, rd as u32, false,
            );
        });
        assert_eq!(decode_bf16(qr_f.as_bytes()), decode_bf16(qr_u.as_bytes()), "qr");
        assert_eq!(decode_bf16(qrq_f.as_bytes()), decode_bf16(qrq_u.as_bytes()), "qr_q");
        assert_eq!(decode_bf16(kvn_f.as_bytes()), decode_bf16(kvn_u.as_bytes()), "kv_norm");
        assert_eq!(decode_bf16(kvr_f.as_bytes()), decode_bf16(kvr_u.as_bytes()), "kv_rope");
    }

    #[test]
    fn attn_mid_norm_rope_aq_batch_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 6usize;
        let qd = 512usize;
        let hd = 512usize;
        let rd = 64usize;
        let eps = 1e-20f32;
        let q_in = lcg_f32(t * qd, 1401, 0.5);
        let kv_in = lcg_f32(t * hd, 1402, 0.5);
        let q_norm_w = lcg_f32(qd, 1403, 0.3);
        let kv_norm_w = lcg_f32(hd, 1404, 0.3);
        let cos = lcg_f32(t * (rd / 2), 1405, 1.0);
        let sin = lcg_f32(t * (rd / 2), 1406, 1.0);
        let q_in_b = d.new_buffer_with_bytes(&encode_bf16(&q_in)).unwrap();
        let kv_in_b = d.new_buffer_with_bytes(&encode_bf16(&kv_in)).unwrap();
        let qn_b = d.new_buffer_with_bytes(&encode_bf16(&q_norm_w)).unwrap();
        let kvn_b = d.new_buffer_with_bytes(&encode_bf16(&kv_norm_w)).unwrap();
        let cos_b = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sin_b = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();

        let qr_f = d.new_buffer(t * qd * 2).unwrap();
        let qrq_f = d.new_buffer(t * qd * 2).unwrap();
        let kvn_f = d.new_buffer(t * hd * 2).unwrap();
        let kvr_f = d.new_buffer(t * hd * 2).unwrap();
        run_gpu(&q, |enc| {
            k.attn_mid_norm_rope_aq_batch_bf16(
                enc,
                &q_in_b,
                &qn_b,
                &qr_f,
                &qrq_f,
                &kv_in_b,
                &kvn_b,
                &kvn_f,
                &kvr_f,
                &cos_b,
                &sin_b,
                qd as u32,
                hd as u32,
                rd as u32,
                eps,
                t as u32,
            );
        });

        let qr_u = d.new_buffer(t * qd * 2).unwrap();
        let qrq_u = d.new_buffer(t * qd * 2).unwrap();
        let kvn_u = d.new_buffer(t * hd * 2).unwrap();
        let kvr_u = d.new_buffer(t * hd * 2).unwrap();
        run_gpu(&q, |enc| {
            k.rmsnorm_act_quant_bf16(
                enc,
                &q_in_b,
                &qn_b,
                &qr_u,
                &qrq_u,
                t as u32,
                qd as u32,
                eps,
            );
            k.rmsnorm_bf16(
                enc,
                &kv_in_b,
                &kvn_b,
                &kvn_u,
                t as u32,
                hd as u32,
                eps,
            );
            enc.memory_barrier_buffers();
            k.rope_act_quant_bf16(
                enc,
                &kvn_u,
                &cos_b,
                &sin_b,
                &kvr_u,
                t as u32,
                1,
                hd as u32,
                rd as u32,
                false,
            );
        });
        assert_eq!(
            decode_bf16(qr_f.as_bytes()),
            decode_bf16(qr_u.as_bytes()),
            "batch qr"
        );
        assert_eq!(
            decode_bf16(qrq_f.as_bytes()),
            decode_bf16(qrq_u.as_bytes()),
            "batch qr_q"
        );
        assert_eq!(
            decode_bf16(kvn_f.as_bytes()),
            decode_bf16(kvn_u.as_bytes()),
            "batch kv_norm"
        );
        assert_eq!(
            decode_bf16(kvr_f.as_bytes()),
            decode_bf16(kvr_u.as_bytes()),
            "batch kv_rope"
        );
    }

    #[test]
    fn mxfp4_rows4_k512_matches_cpu_raw_and_ps3() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 2usize;
        let n = 64usize;
        let kk = 512usize;
        let limit = 10.0f32;
        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e, n, kk, 1401);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let s1_packed = pack_e8m0_rows(&s1_raw, e * n, kk / 32).unwrap();
        let s3_packed = pack_e8m0_rows(&s3_raw, e * n, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let x = lcg_f32(kk, 1402, 0.1);
        let xq = decode_bf16(&encode_bf16(&x));
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let token_idx = [0u32];
        let expert_idx = [1u32];
        let tib = d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
        let eib = d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
        let weight = lcg_f32(1, 1405, 1.0);
        let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();
        let y_raw = d.new_buffer(n * 2).unwrap();
        let y_ps3 = d.new_buffer(n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_gate_up_swiglu(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib, &wb, &y_raw,
                1, n as u32, kk as u32, e as u32, 1, limit,
            );
            k.mxfp4_expert_gate_up_swiglu_ps3(
                enc, &xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib, &wb, &y_ps3,
                1, n as u32, kk as u32, e as u32, 1, limit,
            );
        });
        let got_raw = decode_bf16(y_raw.as_bytes());
        let got_ps3 = decode_bf16(y_ps3.as_bytes());
        let want = gate_up_route_ref(
            &xq, 0, 1, n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
            weight[0],
        );
        assert_close_rel(&got_raw, &want, 1e-3, "rows4 gate_up K=512 raw");
        assert_close_rel(&got_ps3, &want, 1e-3, "rows4 gate_up K=512 ps3");
        assert_close(&got_raw, &got_ps3, 1e-4, "rows4 gate_up K=512 raw vs ps3");

        let n_out = 32usize;
        let (w2_bytes, _, s2_raw, _) =
            build_fp4_tensor(e, n_out, kk, 1403);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed = pack_e8m0_rows(&s2_raw, e * n_out, kk / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();
        let h = lcg_f32(kk, 1404, 0.25);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let yd_raw = d.new_buffer(n_out * 4).unwrap();
        let yd_ps3 = d.new_buffer(n_out * 4).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted(
                enc, &hb, &w2b, &s2b, &eib, &yd_raw,
                n_out as u32, kk as u32, e as u32, 1,
            );
            k.mxfp4_expert_down_weighted_ps3(
                enc, &hb, &w2b, &s2pb, &eib, &yd_ps3,
                n_out as u32, kk as u32, e as u32, 1,
            );
        });
        let got_dn_raw = decode_f32(yd_raw.as_bytes());
        let got_dn_ps3 = decode_f32(yd_ps3.as_bytes());
        let want_dn = down_route_ref(
            &h, 1, n_out, kk, &w2_bytes, &s2_raw,
        );
        assert_close_rel(&got_dn_raw, &want_dn, 1e-4, "rows4 down K=512 raw");
        assert_close_rel(&got_dn_ps3, &want_dn, 1e-4, "rows4 down K=512 ps3");
        assert_close(&got_dn_raw, &got_dn_ps3, 1e-4, "rows4 down K=512 raw vs ps3");
    }

    #[test]
    fn hc_mix_pre_norm_t1_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let dim = 64usize;
        let eps = 1e-6f32;
        let h = lcg_f32(4 * dim, 1501, 0.5);
        let fn_w = lcg_f32(24 * 4 * dim, 1502, 0.2);
        let scale = vec![0.5f32, 0.25, 0.75];
        let base = lcg_f32(24, 1503, 0.3);
        let pre_in = lcg_f32(4, 1504, 0.2);
        let norm_w = lcg_f32(dim, 1505, 0.5);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();
        let pib = d.new_buffer_with_bytes(&encode_f32(&pre_in)).unwrap();
        let nwb = d.new_buffer_with_bytes(&encode_bf16(&norm_w)).unwrap();

        let part_f = d.new_buffer(105 * 4).unwrap();
        let pre_f = d.new_buffer(4 * 4).unwrap();
        let post_f = d.new_buffer(4 * 4).unwrap();
        let comb_f = d.new_buffer(16 * 4).unwrap();
        let y_f = d.new_buffer(dim * 2).unwrap();
        let yq_f = d.new_buffer(dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_pre_norm_t1(
                enc, &hb, &fnb, &sb, &bb, &pib, &nwb, &part_f,
                &pre_f, &post_f, &comb_f, &y_f, &yq_f,
                dim as u32, eps, true,
            );
        });

        let part_u = d.new_buffer(25 * 4).unwrap();
        let pre_u = d.new_buffer(4 * 4).unwrap();
        let post_u = d.new_buffer(4 * 4).unwrap();
        let comb_u = d.new_buffer(16 * 4).unwrap();
        let y_u = d.new_buffer(dim * 2).unwrap();
        let yq_u = d.new_buffer(dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn_fast(
                enc, &hb, &fnb, &sb, &bb, &part_u,
                &pre_u, &post_u, &comb_u, 1, dim as u32, eps,
            );
            enc.memory_barrier_buffers();
            k.hc_pre_norm_bf16(
                enc, &hb, &pib, &nwb, &y_u, Some(&yq_u),
                1, dim as u32, true,
            );
        });
        assert_close(&decode_f32(pre_f.as_bytes()), &decode_f32(pre_u.as_bytes()), 1e-4, "hc fused pre");
        assert_close(&decode_f32(post_f.as_bytes()), &decode_f32(post_u.as_bytes()), 1e-4, "hc fused post");
        assert_close(&decode_f32(comb_f.as_bytes()), &decode_f32(comb_u.as_bytes()), 1e-4, "hc fused comb");
        assert_close(&decode_bf16(y_f.as_bytes()), &decode_bf16(y_u.as_bytes()), 2e-2, "hc fused y");
        assert_close(&decode_bf16(yq_f.as_bytes()), &decode_bf16(yq_u.as_bytes()), 2e-2, "hc fused yq");
    }

    #[test]
    fn mxfp4_down_combine_hc_post_t1_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 2usize;
        let n_out = 32usize;
        let kk = 512usize;
        let r = 2usize;
        let (w2_bytes, _, s2_raw, _) =
            build_fp4_tensor(e, n_out, kk, 1601);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let _s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed = pack_e8m0_rows(&s2_raw, e * n_out, kk / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();
        let h_in = lcg_f32(r * kk, 1602, 0.25);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h_in)).unwrap();
        let expert_idx = [1u32, 0u32];
        let eib = d
            .new_buffer_with_bytes(&encode_u32(&expert_idx))
            .unwrap();
        let shared = lcg_f32(n_out, 1604, 0.5);
        let sharedb = d.new_buffer_with_bytes(&encode_bf16(&shared)).unwrap();
        let h_hc = lcg_f32(4 * n_out, 1605, 0.5);
        let h_hcb = d.new_buffer_with_bytes(&encode_bf16(&h_hc)).unwrap();
        let post = lcg_f32(4, 1606, 0.2);
        let comb = lcg_f32(16, 1607, 0.2);
        let postb = d.new_buffer_with_bytes(&encode_f32(&post)).unwrap();
        let combb = d.new_buffer_with_bytes(&encode_f32(&comb)).unwrap();

        let routed_f = d.new_buffer(r * n_out * 4).unwrap();
        let h_f = d.new_buffer(4 * n_out * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_combine_hc_post_t1(
                enc, &hb, &w2b, &s2pb, &eib,
                &sharedb, &h_hcb, &postb, &combb, &h_f, &routed_f,
                n_out as u32, kk as u32, e as u32, r as u32,
                n_out as u32, true,
            );
        });

        let routed_u = d.new_buffer(r * n_out * 4).unwrap();
        let h_u = d.new_buffer(4 * n_out * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp4_expert_down_weighted_ps3(
                enc, &hb, &w2b, &s2pb, &eib, &routed_u,
                n_out as u32, kk as u32, e as u32, r as u32,
            );
            enc.memory_barrier_buffers();
            k.moe_combine_hc_post_bf16(
                enc, &routed_u, &sharedb, &h_hcb, &postb, &combb, &h_u,
                1, r as u32, n_out as u32,
            );
        });
        assert_eq!(
            decode_f32(routed_f.as_bytes()),
            decode_f32(routed_u.as_bytes()),
            "fused down routed"
        );
        assert_eq!(
            decode_bf16(h_f.as_bytes()),
            decode_bf16(h_u.as_bytes()),
            "fused down+combine+hc h_out"
        );
    }

    #[test]
    fn local_attn_rope_aq_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let h = 2usize;
        let dim = 512usize;
        let kv_len = 20usize;
        let window = 20usize;
        let rd = 64usize;
        let q_start_pos = 19i32;
        let qv = lcg_f32(h * dim, 1701, 0.5);
        let kv = lcg_f32(kv_len * dim, 1702, 0.5);
        let sink = lcg_f32(h, 1703, 0.5);
        let cos = lcg_f32(rd / 2, 1704, 1.0);
        let sin = lcg_f32(rd / 2, 1705, 1.0);
        let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
        let kvb = d.new_buffer_with_bytes(&encode_bf16(&kv)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
        let cosb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sinb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();
        let scale = 1.0f32 / (dim as f32).sqrt();

        let out_f = d.new_buffer(h * dim * 2).unwrap();
        let outq_f = d.new_buffer(h * dim * 2).unwrap();
        let src_row = 12u32;
        let keep = 8u32;
        let cache_f = d.new_buffer(keep as usize * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.local_attn_sink_rope_aq_bf16(
                enc, &qb, &kvb, &sb, &cosb, &sinb, &out_f, &outq_f,
                &cache_f,
                h as u32, kv_len as u32, window as u32, q_start_pos,
                scale, rd as u32, src_row, keep,
            );
        });

        let out_u = d.new_buffer(h * dim * 2).unwrap();
        let outq_u = d.new_buffer(h * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            k.local_attn_sink_bf16(
                enc, &qb, &kvb, &sb, &out_u,
                1, h as u32, dim as u32, kv_len as u32, window as u32,
                q_start_pos, scale,
            );
            enc.memory_barrier_buffers();
            k.rope_act_quant_bf16(
                enc, &out_u, &cosb, &sinb, &outq_u,
                1, h as u32, dim as u32, rd as u32, true,
            );
        });
        assert_close(
            &decode_bf16(out_f.as_bytes()),
            &decode_bf16(out_u.as_bytes()),
            2e-2,
            "local_attn fused out",
        );
        assert_close(
            &decode_bf16(outq_f.as_bytes()),
            &decode_bf16(outq_u.as_bytes()),
            2e-2,
            "local_attn fused out_q",
        );
        let kvq = decode_bf16(&encode_bf16(&kv));
        let want_cache =
            kvq[(src_row as usize * dim)..((src_row + keep) as usize * dim)]
                .to_vec();
        assert_eq!(
            decode_bf16(cache_f.as_bytes()),
            want_cache,
            "local_attn fused cache update",
        );
    }

    #[test]
    fn assemble_local_kv_matches_copy() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let old_rows = 3usize;
        let new_rows = 2usize;
        let hd = 16usize;
        let old = lcg_f32(old_rows * hd, 1801, 0.5);
        let new = lcg_f32(new_rows * hd, 1802, 0.5);
        let oldb = d.new_buffer_with_bytes(&encode_bf16(&old)).unwrap();
        let newb = d.new_buffer_with_bytes(&encode_bf16(&new)).unwrap();
        let dst = d.new_buffer((old_rows + new_rows) * hd * 2).unwrap();
        run_gpu(&q, |enc| {
            k.assemble_local_kv_bf16(
                enc, &oldb, &newb, &dst,
                old_rows as u32, new_rows as u32, hd as u32,
            );
        });
        let mut want = decode_bf16(&encode_bf16(&old));
        want.extend_from_slice(&decode_bf16(&encode_bf16(&new)));
        assert_eq!(decode_bf16(dst.as_bytes()), want, "assemble_local_kv");
    }

    #[test]
    fn hc_mix_split_t1_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let dim = 64usize;
        let eps = 1e-6f32;
        let h = lcg_f32(4 * dim, 1901, 0.5);
        let fn_w = lcg_f32(24 * 4 * dim, 1902, 0.2);
        let scale = vec![0.5f32, 0.25, 0.75];
        let base = lcg_f32(24, 1903, 0.3);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();

        let part_f = d.new_buffer(105 * 4).unwrap();
        let pre_f = d.new_buffer(4 * 4).unwrap();
        let post_f = d.new_buffer(4 * 4).unwrap();
        let comb_f = d.new_buffer(16 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn_fast_t1(
                enc, &hb, &fnb, &sb, &bb, &part_f,
                &pre_f, &post_f, &comb_f, dim as u32, eps,
            );
        });
        let part_u = d.new_buffer(25 * 4).unwrap();
        let pre_u = d.new_buffer(4 * 4).unwrap();
        let post_u = d.new_buffer(4 * 4).unwrap();
        let comb_u = d.new_buffer(16 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn_fast(
                enc, &hb, &fnb, &sb, &bb, &part_u,
                &pre_u, &post_u, &comb_u, 1, dim as u32, eps,
            );
        });
        assert_close(&decode_f32(pre_f.as_bytes()), &decode_f32(pre_u.as_bytes()), 1e-4, "hc split pre");
        assert_close(&decode_f32(post_f.as_bytes()), &decode_f32(post_u.as_bytes()), 1e-4, "hc split post");
        assert_close(&decode_f32(comb_f.as_bytes()), &decode_f32(comb_u.as_bytes()), 1e-4, "hc split comb");
    }

    #[test]
    fn shared_gate_up_ssp_t1_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 64usize;
        let kk = 128usize;
        let e = 32usize;
        let limit = 10.0f32;
        let (w1_words, s1, _) = build_mxfp8_random(n, kk, 2001);
        let (w3_words, s3, _) = build_mxfp8_random(n, kk, 2002);
        let w1b = d.new_buffer_with_bytes(&encode_u32(&w1_words)).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1).unwrap();
        let w3b = d.new_buffer_with_bytes(&encode_u32(&w3_words)).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3).unwrap();
        let x = lcg_f32(kk, 2003, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let gw = lcg_f32(e * kk, 2004, 0.2);
        let gwb = d.new_buffer_with_bytes(&encode_bf16(&gw)).unwrap();

        let y_f = d.new_buffer(n * 2).unwrap();
        let sc_f = d.new_buffer(e * 4).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_shared_gate_up_swiglu_ssp_t1(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &xb, &gwb,
                &y_f, &sc_f, n as u32, kk as u32, e as u32, limit,
            );
        });
        let y_u = d.new_buffer(n * 2).unwrap();
        let sc_u = d.new_buffer(e * 4).unwrap();
        run_gpu(&q, |enc| {
            k.gate_scores_ssp_bf16(
                enc, &xb, &gwb, &sc_u, 1, kk as u32, e as u32,
            );
            k.mxfp8_shared_gate_up_swiglu(
                enc, &xb, &w1b, &s1b, &w3b, &s3b, &y_u,
                1, n as u32, kk as u32, limit,
            );
        });
        assert_eq!(
            decode_bf16(y_f.as_bytes()),
            decode_bf16(y_u.as_bytes()),
            "shared gate_up ssp fused y"
        );
        assert_close(
            &decode_f32(sc_f.as_bytes()),
            &decode_f32(sc_u.as_bytes()),
            1e-6,
            "shared gate_up ssp fused scores",
        );
    }

    #[test]
    fn shared_w2_gate_topk_t1_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let n = 64usize;
        let kk = 64usize;
        let e = 32usize;
        let topk = 4usize;
        let route_scale = 1.5f32;
        let (w_words, s, _) = build_mxfp8_random(n, kk, 2101);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let x = lcg_f32(kk, 2102, 0.05);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let scores = lcg_f32(e, 2103, 0.5);
        let bias = lcg_f32(e, 2104, 0.1);
        let scb = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&bias)).unwrap();

        let y_f = d.new_buffer(n * 2).unwrap();
        let idx_f = d.new_buffer(topk * 4).unwrap();
        let w_f = d.new_buffer(topk * 4).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_shared_w2_gate_topk_t1(
                enc, &xb, &wb, &sb, &y_f, &scb, &bb, &idx_f, &w_f,
                n as u32, kk as u32, e as u32, topk as u32, route_scale,
            );
        });
        let y_u = d.new_buffer(n * 2).unwrap();
        let idx_u = d.new_buffer(topk * 4).unwrap();
        let w_u = d.new_buffer(topk * 4).unwrap();
        run_gpu(&q, |enc| {
            k.gate_topk_from_scores_ssp(
                enc, &scb, &bb, &idx_u, &w_u, 1, e as u32, topk as u32,
                route_scale,
            );
            k.mxfp8_linear_bf16(
                enc, &xb, &wb, &sb, &y_u, 1, n as u32, kk as u32,
            );
        });
        assert_eq!(
            decode_bf16(y_f.as_bytes()),
            decode_bf16(y_u.as_bytes()),
            "shared_w2+gate_topk fused y"
        );
        assert_eq!(
            decode_u32(idx_f.as_bytes()),
            decode_u32(idx_u.as_bytes()),
            "shared_w2+gate_topk fused idx"
        );
        assert_close(
            &decode_f32(w_f.as_bytes()),
            &decode_f32(w_u.as_bytes()),
            1e-6,
            "shared_w2+gate_topk fused weights",
        );
    }

    // Mixed m = 1 plus m = 2..16 group layout. Groups are placed at base
    // indices g*8 with gaps so the existing stride-8 grp_tokens/grp_routes
    // convention can hold the last group's overflow (m > 8) without overlap.
    fn mixed_group_layout(
        t: usize,
    ) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, usize)
    {
        const COUNTS: [usize; 7] = [1, 2, 3, 5, 8, 12, 16];
        let mut grp_expert = vec![0u32; 64];
        let mut grp_count = vec![0u32; 64];
        let mut grp_tokens = vec![0u32; 128];
        let mut grp_routes = vec![0u32; 128];
        let mut token_idx = Vec::new();
        let mut expert_idx = Vec::new();
        let mut next_end = 0usize;
        let mut route = 0usize;
        for (gi, &m) in COUNTS.iter().enumerate() {
            let g = (next_end + 7) / 8;
            let base = g * 8;
            grp_expert[g] = gi as u32;
            grp_count[g] = m as u32;
            for q in 0..m {
                let tok = ((route * 5 + gi * 3) % t) as u32;
                grp_tokens[base + q] = tok;
                grp_routes[base + q] = route as u32;
                token_idx.push(tok);
                expert_idx.push(gi as u32);
                route += 1;
            }
            next_end = base + m;
        }
        (
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            token_idx,
            expert_idx,
            route,
        )
    }

    #[test]
    fn nax_metal4_compile_and_support() {
        use bf_models::deepseek_v41::kernels::NAX_LINEAR_METAL_SRC;

        let d = device();
        assert!(d.supports_nax(), "expected M5/M6 NAX device support");
        let _lib = d
            .compile_library_metal4(NAX_LINEAR_METAL_SRC, true)
            .expect("nax_linear.metal compiles with Metal 4");
        let k = DeepSeekKernels::new(&d).expect("kernels");
        assert!(k.nax_available(), "NAX pipelines must be active");
    }

    #[test]
    fn nax_mxfp8_linear_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let t_values = [2usize, 3, 5, 6, 8, 12, 16];
        let t_max = 16usize;

        // Dyadic data: exact in FP32, so accumulation order is irrelevant.
        let (w_words, scales, w_f32) = build_mxfp8_dyadic(n, kk, 0);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
        let sb = d.new_buffer_with_bytes(&scales).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 3);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let want_dy = mxfp8_linear_ref(&x_dy, &w_f32, t_max, n, kk);
        for &t in &t_values {
            let y_nax = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_linear_nax_bf16(
                    enc, &xb, &wb, &sb, &y_nax,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert!(used, "mxfp8_linear_nax not used for T={t}");
            let got = decode_bf16(y_nax.as_bytes());
            assert_eq!(
                got.as_slice(),
                &want_dy[..t * n],
                "nax mxfp8 linear dyadic T={t} vs CPU"
            );
            let y_auto = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &xb, &wb, &sb, &y_auto,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert_eq!(
                y_auto.as_bytes(),
                y_nax.as_bytes(),
                "mxfp8_linear auto dispatch vs NAX T={t}"
            );
        }

        // Random data.
        let (rw_words, rscales, rw_f32) = build_mxfp8_random(n, kk, 17);
        let rwb = d.new_buffer_with_bytes(&encode_u32(&rw_words)).unwrap();
        let rsb = d.new_buffer_with_bytes(&rscales).unwrap();
        let x_rand = lcg_f32(t_max * kk, 21, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let want_rand = mxfp8_linear_ref(&x_rand, &rw_f32, t_max, n, kk);
        for &t in &t_values {
            let y = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_linear_nax_bf16(
                    enc, &rxb, &rwb, &rsb, &y,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert!(used);
            let got = decode_bf16(y.as_bytes());
            let what = format!("nax mxfp8 linear random T={t}");
            assert_close(&got, &want_rand[..t * n], 5e-2, &what);
            assert!(
                cosine_similarity(&got, &want_rand[..t * n]) >= 0.99999,
                "{what}: low cosine"
            );
        }
    }

    #[test]
    fn nax_mxfp8_shared_gate_up_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let t_values = [2usize, 3, 5, 6, 8, 12, 16];
        let t_max = 16usize;
        let limit = 10.0f32;

        let (w1_words, s1, w1_f32) = build_mxfp8_dyadic(n, kk, 1);
        let (w3_words, s3, w3_f32) = build_mxfp8_dyadic(n, kk, 4);
        let w1b = d.new_buffer_with_bytes(&encode_u32(&w1_words)).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1).unwrap();
        let w3b = d.new_buffer_with_bytes(&encode_u32(&w3_words)).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 7);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let want_dy =
            shared_gate_up_ref(&x_dy, &w1_f32, &w3_f32, t_max, n, kk, limit);

        // T=1 (old rows4 path) per-row reference; dyadic data is exact so
        // NAX must be bit-identical to it.
        let mut single = vec![0.0f32; t_max * n];
        for ti in 0..t_max {
            let row = &x_dy[ti * kk..(ti + 1) * kk];
            let xrb = d.new_buffer_with_bytes(&encode_bf16(row)).unwrap();
            let yb = d.new_buffer(n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_shared_gate_up_swiglu(
                    enc, &xrb, &w1b, &s1b, &w3b, &s3b, &yb,
                    1, n as u32, kk as u32, limit,
                );
            });
            single[ti * n..(ti + 1) * n]
                .copy_from_slice(&decode_bf16(yb.as_bytes()));
        }
        for &t in &t_values {
            let y_nax = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_shared_gate_up_swiglu_nax(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &y_nax,
                    t as u32, n as u32, kk as u32, limit,
                );
            });
            assert!(used);
            let got = decode_bf16(y_nax.as_bytes());
            let what = format!("nax shared_gate_up dyadic T={t}");
            assert_eq!(got.as_slice(), &single[..t * n], "{what} vs T=1");
            assert_close(&got, &want_dy[..t * n], 1e-4, &what);
            let y_auto = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_shared_gate_up_swiglu(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b, &y_auto,
                    t as u32, n as u32, kk as u32, limit,
                );
            });
            assert_eq!(
                y_auto.as_bytes(),
                y_nax.as_bytes(),
                "shared_gate_up auto vs NAX T={t}"
            );
        }

        let (rw1_words, rs1, rw1_f32) = build_mxfp8_random(n, kk, 31);
        let (rw3_words, rs3, rw3_f32) = build_mxfp8_random(n, kk, 47);
        let rw1b = d.new_buffer_with_bytes(&encode_u32(&rw1_words)).unwrap();
        let rs1b = d.new_buffer_with_bytes(&rs1).unwrap();
        let rw3b = d.new_buffer_with_bytes(&encode_u32(&rw3_words)).unwrap();
        let rs3b = d.new_buffer_with_bytes(&rs3).unwrap();
        let x_rand = lcg_f32(t_max * kk, 37, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let want_rand = shared_gate_up_ref(
            &x_rand, &rw1_f32, &rw3_f32, t_max, n, kk, limit,
        );
        for &t in &t_values {
            let y = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_shared_gate_up_swiglu_nax(
                    enc, &rxb, &rw1b, &rs1b, &rw3b, &rs3b, &y,
                    t as u32, n as u32, kk as u32, limit,
                );
            });
            assert!(used);
            let got = decode_bf16(y.as_bytes());
            let what = format!("nax shared_gate_up random T={t}");
            assert_close(&got, &want_rand[..t * n], 1e-1, &what);
        }
    }

    #[test]
    fn nax_mxfp4_grouped_gate_up_matches_cpu_raw_and_ps3() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let e = 7usize;
        let limit = 10.0f32;
        let t_values = [2usize, 3, 5, 6, 8, 12, 16];
        let t_max = 16usize;

        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e, n, kk, 1701);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let packed_rows = e * n;
        let s1_packed =
            pack_e8m0_rows(&s1_raw, packed_rows, kk / 32).unwrap();
        let s3_packed =
            pack_e8m0_rows(&s3_raw, packed_rows, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let x_dy_all = dyadic_vec(t_max * kk, 1702);
        let x_rand_all = lcg_f32(t_max * kk, 1703, 0.1);
        let xb_dy =
            d.new_buffer_with_bytes(&encode_bf16(&x_dy_all)).unwrap();
        let xb_rand =
            d.new_buffer_with_bytes(&encode_bf16(&x_rand_all)).unwrap();
        let xq_dy = decode_bf16(&encode_bf16(&x_dy_all));
        let xq_rand = decode_bf16(&encode_bf16(&x_rand_all));

        for &t in &t_values {
            let (
                grp_expert,
                grp_count,
                grp_tokens,
                grp_routes,
                token_idx,
                expert_idx,
                r,
            ) = mixed_group_layout(t);
            assert_eq!(token_idx.len(), r);
            let geb =
                d.new_buffer_with_bytes(&encode_u32(&grp_expert)).unwrap();
            let gcb =
                d.new_buffer_with_bytes(&encode_u32(&grp_count)).unwrap();
            let gtb =
                d.new_buffer_with_bytes(&encode_u32(&grp_tokens)).unwrap();
            let grb =
                d.new_buffer_with_bytes(&encode_u32(&grp_routes)).unwrap();
            let tib =
                d.new_buffer_with_bytes(&encode_u32(&token_idx)).unwrap();
            let eib =
                d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();
            let weight = lcg_f32(r, 1704 + t as u32, 1.0);
            let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();

            for (kind, xb, xq) in [
                ("dyadic", &xb_dy, &xq_dy),
                ("random", &xb_rand, &xq_rand),
            ] {
                let what = format!(
                    "nax grouped gate_up {kind} T={t}"
                );
                let gu_u_raw = d.new_buffer(r * n * 2).unwrap();
                let gu_u_ps3 = d.new_buffer(r * n * 2).unwrap();
                let gu_g_raw = d.new_buffer(r * n * 2).unwrap();
                let gu_g_ps3 = d.new_buffer(r * n * 2).unwrap();
                let gu_auto_raw = d.new_buffer(r * n * 2).unwrap();
                let gu_auto_ps3 = d.new_buffer(r * n * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_gate_up_swiglu(
                        enc, xb, &w1b, &s1b, &w3b, &s3b, &tib, &eib,
                        &wb, &gu_u_raw, t as u32, n as u32, kk as u32,
                        e as u32, r as u32, limit,
                    );
                });
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_gate_up_swiglu_ps3(
                        enc, xb, &w1b, &s1pb, &w3b, &s3pb, &tib, &eib,
                        &wb, &gu_u_ps3, t as u32, n as u32, kk as u32,
                        e as u32, r as u32, limit,
                    );
                });
                let mut used_raw = false;
                let mut used_ps3 = false;
                run_gpu(&q, |enc| {
                    used_raw = k.mxfp4_expert_gate_up_swiglu_grouped_nax(
                        enc, xb, &w1b, &s1b, &w3b, &s3b,
                        &geb, &gcb, &gtb, &grb, &wb, &gu_g_raw,
                        t as u32, n as u32, kk as u32, e as u32,
                        r as u32, limit,
                    );
                });
                run_gpu(&q, |enc| {
                    used_ps3 = k
                        .mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
                            enc, xb, &w1b, &s1pb, &w3b, &s3pb,
                            &geb, &gcb, &gtb, &grb, &wb, &gu_g_ps3,
                            t as u32, n as u32, kk as u32, e as u32,
                            r as u32, limit,
                        );
                });
                assert!(used_raw && used_ps3, "{what}: explicit NAX unused");
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_gate_up_swiglu_grouped(
                        enc, xb, &w1b, &s1b, &w3b, &s3b,
                        &geb, &gcb, &gtb, &grb, &wb, &gu_auto_raw,
                        t as u32, n as u32, kk as u32, e as u32,
                        r as u32, limit,
                    );
                });
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                        enc, xb, &w1b, &s1pb, &w3b, &s3pb,
                        &geb, &gcb, &gtb, &grb, &wb, &gu_auto_ps3,
                        t as u32, n as u32, kk as u32, e as u32,
                        r as u32, limit,
                    );
                });
                assert_eq!(
                    gu_auto_raw.as_bytes(),
                    gu_g_raw.as_bytes(),
                    "{what}: auto raw vs explicit"
                );
                assert_eq!(
                    gu_auto_ps3.as_bytes(),
                    gu_g_ps3.as_bytes(),
                    "{what}: auto ps3 vs explicit"
                );
                let got_raw = decode_bf16(gu_g_raw.as_bytes());
                let got_ps3 = decode_bf16(gu_g_ps3.as_bytes());
                let got_u_raw = decode_bf16(gu_u_raw.as_bytes());
                let got_u_ps3 = decode_bf16(gu_u_ps3.as_bytes());
                assert_eq!(
                    got_raw.as_slice(),
                    got_u_raw.as_slice(),
                    "{what}: raw vs ungrouped"
                );
                assert_eq!(
                    got_ps3.as_slice(),
                    got_u_ps3.as_slice(),
                    "{what}: ps3 vs ungrouped"
                );
                assert_eq!(
                    got_raw.as_slice(),
                    got_ps3.as_slice(),
                    "{what}: raw vs ps3"
                );
                let mut want = vec![0.0f32; r * n];
                for ri in 0..r {
                    let tok = token_idx[ri] as usize;
                    let exp = expert_idx[ri] as usize;
                    let row = gate_up_route_ref(
                        &xq[..t * kk], tok, exp, n, kk,
                        &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                        weight[ri],
                    );
                    want[ri * n..(ri + 1) * n].copy_from_slice(&row);
                }
                let tol = if kind == "dyadic" { 1e-4 } else { 1e-3 };
                assert_close_rel(&got_raw, &want, tol, &format!("{what} vs CPU"));
            }
        }
    }

    #[test]
    fn nax_mxfp4_grouped_down_matches_cpu_raw_and_ps3() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let e = 7usize;
        let t_values = [2usize, 3, 5, 6, 8, 12, 16];
        let t_max = 16usize;

        let (w2_bytes, _w3, s2_raw, _s3) =
            build_fp4_tensor(e, n, kk, 1801);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed =
            pack_e8m0_rows(&s2_raw, e * n, kk / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();

        let h_dy_all = dyadic_vec(t_max * 16 * kk, 1802);
        let h_rand_all = lcg_f32(t_max * 16 * kk, 1803, 0.25);

        for &t in &t_values {
            let (
                grp_expert,
                grp_count,
                _grp_tokens,
                grp_routes,
                _token_idx,
                expert_idx,
                r,
            ) = mixed_group_layout(t);
            let geb =
                d.new_buffer_with_bytes(&encode_u32(&grp_expert)).unwrap();
            let gcb =
                d.new_buffer_with_bytes(&encode_u32(&grp_count)).unwrap();
            let grb =
                d.new_buffer_with_bytes(&encode_u32(&grp_routes)).unwrap();
            let eib =
                d.new_buffer_with_bytes(&encode_u32(&expert_idx)).unwrap();

            for (kind, h_all) in [
                ("dyadic", &h_dy_all),
                ("random", &h_rand_all),
            ] {
                let what = format!("nax grouped down {kind} T={t}");
                let h = &h_all[..r * kk];
                let hb = d.new_buffer_with_bytes(&encode_bf16(h)).unwrap();
                let dn_u_raw = d.new_buffer(r * n * 4).unwrap();
                let dn_u_ps3 = d.new_buffer(r * n * 4).unwrap();
                let dn_g_raw = d.new_buffer(r * n * 4).unwrap();
                let dn_g_ps3 = d.new_buffer(r * n * 4).unwrap();
                let dn_auto_raw = d.new_buffer(r * n * 4).unwrap();
                let dn_auto_ps3 = d.new_buffer(r * n * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_down_weighted(
                        enc, &hb, &w2b, &s2b, &eib, &dn_u_raw,
                        n as u32, kk as u32, e as u32, r as u32,
                    );
                });
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_down_weighted_ps3(
                        enc, &hb, &w2b, &s2pb, &eib, &dn_u_ps3,
                        n as u32, kk as u32, e as u32, r as u32,
                    );
                });
                let mut used_raw = false;
                let mut used_ps3 = false;
                run_gpu(&q, |enc| {
                    used_raw = k.mxfp4_expert_down_weighted_grouped_nax(
                        enc, &hb, &w2b, &s2b,
                        &geb, &gcb, &grb, &dn_g_raw,
                        n as u32, kk as u32, e as u32, r as u32,
                    );
                });
                run_gpu(&q, |enc| {
                    used_ps3 = k
                        .mxfp4_expert_down_weighted_grouped_nax_ps3(
                            enc, &hb, &w2b, &s2pb,
                            &geb, &gcb, &grb, &dn_g_ps3,
                            n as u32, kk as u32, e as u32, r as u32,
                        );
                });
                assert!(used_raw && used_ps3, "{what}: explicit NAX unused");
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_down_weighted_grouped(
                        enc, &hb, &w2b, &s2b,
                        &geb, &gcb, &grb, &dn_auto_raw,
                        n as u32, kk as u32, e as u32, r as u32,
                    );
                });
                run_gpu(&q, |enc| {
                    k.mxfp4_expert_down_weighted_grouped_ps3(
                        enc, &hb, &w2b, &s2pb,
                        &geb, &gcb, &grb, &dn_auto_ps3,
                        n as u32, kk as u32, e as u32, r as u32,
                    );
                });
                assert_eq!(
                    dn_auto_raw.as_bytes(),
                    dn_g_raw.as_bytes(),
                    "{what}: auto raw vs explicit"
                );
                assert_eq!(
                    dn_auto_ps3.as_bytes(),
                    dn_g_ps3.as_bytes(),
                    "{what}: auto ps3 vs explicit"
                );
                let got_raw = decode_f32(dn_g_raw.as_bytes());
                let got_ps3 = decode_f32(dn_g_ps3.as_bytes());
                let got_u_raw = decode_f32(dn_u_raw.as_bytes());
                let got_u_ps3 = decode_f32(dn_u_ps3.as_bytes());
                let rel = if kind == "dyadic" { 1e-6 } else { 1e-5 };
                assert_close_rel(
                    &got_raw, &got_u_raw, rel,
                    &format!("{what}: raw vs ungrouped"),
                );
                assert_close_rel(
                    &got_ps3, &got_u_ps3, rel,
                    &format!("{what}: ps3 vs ungrouped"),
                );
                assert_close(
                    &got_raw, &got_ps3, 1e-4,
                    &format!("{what}: raw vs ps3"),
                );
                let mut want = vec![0.0f32; r * n];
                for ri in 0..r {
                    let h_row = &h[ri * kk..(ri + 1) * kk];
                    let row = down_route_ref(
                        h_row, expert_idx[ri] as usize, n, kk,
                        &w2_bytes, &s2_raw,
                    );
                    want[ri * n..(ri + 1) * n].copy_from_slice(&row);
                }
                assert_close_rel(
                    &got_raw, &want, 1e-4,
                    &format!("{what} vs CPU"),
                );
            }
        }
    }

    #[test]
    fn nax_head_bf16_fp32_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let t_values = [2usize, 3, 5, 6, 8, 12, 16];
        let t_max = 16usize;

        let x_dy = dyadic_vec(t_max * kk, 1901);
        let w_dy = dyadic_vec(n * kk, 1902);
        let xb_dy = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let wb_dy = d.new_buffer_with_bytes(&encode_bf16(&w_dy)).unwrap();
        let xq_dy = decode_bf16(&encode_bf16(&x_dy));
        let wq_dy = decode_bf16(&encode_bf16(&w_dy));
        let mut want_dy = vec![0.0f32; t_max * n];
        for ti in 0..t_max {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq_dy[ti * kk + j] * wq_dy[ni * kk + j];
                }
                want_dy[ti * n + ni] = acc;
            }
        }
        for &t in &t_values {
            let y_nax = d.new_buffer(t * n * 4).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.head_bf16_fp32_nax(
                    enc, &xb_dy, &wb_dy, &y_nax,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert!(used);
            let got = decode_f32(y_nax.as_bytes());
            assert_eq!(
                got.as_slice(),
                &want_dy[..t * n],
                "nax head dyadic T={t} vs CPU"
            );
            let y_auto = d.new_buffer(t * n * 4).unwrap();
            run_gpu(&q, |enc| {
                k.head_bf16_fp32(
                    enc, &xb_dy, &wb_dy, &y_auto,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert_eq!(
                y_auto.as_bytes(),
                y_nax.as_bytes(),
                "head auto vs NAX T={t}"
            );
        }

        let x_rand = lcg_f32(t_max * kk, 1903, 1.0);
        let w_rand = lcg_f32(n * kk, 1904, 1.0);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w_rand)).unwrap();
        let xq = decode_bf16(&encode_bf16(&x_rand));
        let wq = decode_bf16(&encode_bf16(&w_rand));
        let mut want = vec![0.0f32; t_max * n];
        for ti in 0..t_max {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * wq[ni * kk + j];
                }
                want[ti * n + ni] = acc;
            }
        }
        for &t in &t_values {
            let y = d.new_buffer(t * n * 4).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.head_bf16_fp32_nax(
                    enc, &xb, &wb, &y,
                    t as u32, n as u32, kk as u32,
                );
            });
            assert!(used);
            let got = decode_f32(y.as_bytes());
            let what = format!("nax head random T={t}");
            assert_close_rel(&got, &want[..t * n], 1e-4, &what);
            assert!(
                cosine_similarity(&got, &want[..t * n]) >= 0.99999,
                "{what}: low cosine"
            );
        }
    }

    #[test]
    fn nax_wo_a_grouped_and_fused_act_quant_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let g = 2usize;
        let r = 64usize;
        let kk = 256usize;
        let gr = g * r;
        let t_values = [2usize, 6, 12, 16];
        let t_max = 16usize;

        let x_dy = dyadic_vec(t_max * g * kk, 2101);
        let w_dy = dyadic_vec(g * r * kk, 2102);
        let xb_dy = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let wb_dy = d.new_buffer_with_bytes(&encode_bf16(&w_dy)).unwrap();
        let want_dy = wo_a_grouped_ref(&x_dy, &w_dy, t_max, g, r, kk);

        for &t in &t_values {
            let y_nax = d.new_buffer(t * gr * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.wo_a_grouped_nax_bf16(
                    enc, &xb_dy, &wb_dy, &y_nax,
                    t as u32, g as u32, r as u32, kk as u32,
                );
            });
            assert!(used, "wo_a_grouped_nax unused T={t}");
            let got = decode_bf16(y_nax.as_bytes());
            let what = format!("wo_a_grouped_nax dyadic T={t}");
            assert_eq!(got.as_slice(), &want_dy[..t * gr], "{what} vs CPU");

            let y_auto = d.new_buffer(t * gr * 2).unwrap();
            run_gpu(&q, |enc| {
                k.wo_a_grouped_bf16(
                    enc, &xb_dy, &wb_dy, &y_auto,
                    t as u32, g as u32, r as u32, kk as u32,
                );
            });
            assert_eq!(
                y_auto.as_bytes(),
                y_nax.as_bytes(),
                "wo_a_grouped auto vs explicit NAX T={t}"
            );

            let y_f = d.new_buffer(t * gr * 2).unwrap();
            let yq_f = d.new_buffer(t * gr * 2).unwrap();
            let mut used_aq = false;
            run_gpu(&q, |enc| {
                used_aq = k.wo_a_grouped_act_quant_nax_bf16(
                    enc, &xb_dy, &wb_dy, &y_f, &yq_f,
                    t as u32, g as u32, r as u32, kk as u32,
                );
            });
            assert!(used_aq, "wo_a_grouped_act_quant_nax unused T={t}");
            let got_f = decode_bf16(y_f.as_bytes());
            assert_eq!(got_f, got, "fused wo_a y T={t}");
            let mut want_yq = vec![0.0f32; t * gr];
            for ti in 0..t {
                for g0 in (0..gr).step_by(32) {
                    let row = &got_f[ti * gr + g0..ti * gr + g0 + 32];
                    want_yq[ti * gr + g0..ti * gr + g0 + 32]
                        .copy_from_slice(&act_quant_group_ref(row));
                }
            }
            let got_yq = decode_bf16(yq_f.as_bytes());
            assert_eq!(
                got_yq, want_yq,
                "fused wo_a yq dyadic T={t} vs CPU"
            );
        }

        // Random data, including a contiguous-chunk boundary case.
        let x_rand = lcg_f32(t_max * g * kk, 2111, 0.05);
        let w_rand = lcg_f32(g * r * kk, 2112, 0.5);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let rwb = d.new_buffer_with_bytes(&encode_bf16(&w_rand)).unwrap();
        let want_rand = wo_a_grouped_ref(&x_rand, &w_rand, t_max, g, r, kk);
        for &t in &t_values {
            let y = d.new_buffer(t * gr * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.wo_a_grouped_nax_bf16(
                    enc, &rxb, &rwb, &y,
                    t as u32, g as u32, r as u32, kk as u32,
                );
            });
            assert!(used);
            let got = decode_bf16(y.as_bytes());
            let what = format!("wo_a_grouped_nax random T={t}");
            assert_close(&got, &want_rand[..t * gr], 5e-2, &what);
            assert!(
                cosine_similarity(&got, &want_rand[..t * gr]) >= 0.99999,
                "{what}: low cosine"
            );

            let y_f = d.new_buffer(t * gr * 2).unwrap();
            let yq_f = d.new_buffer(t * gr * 2).unwrap();
            let mut used_aq = false;
            run_gpu(&q, |enc| {
                used_aq = k.wo_a_grouped_act_quant_nax_bf16(
                    enc, &rxb, &rwb, &y_f, &yq_f,
                    t as u32, g as u32, r as u32, kk as u32,
                );
            });
            assert!(used_aq);
            assert_eq!(
                decode_bf16(y_f.as_bytes()),
                got,
                "fused wo_a y random T={t}"
            );
            let got_f = decode_bf16(y_f.as_bytes());
            let mut want_yq = vec![0.0f32; t * gr];
            for ti in 0..t {
                for g0 in (0..gr).step_by(32) {
                    let row = &got_f[ti * gr + g0..ti * gr + g0 + 32];
                    want_yq[ti * gr + g0..ti * gr + g0 + 32]
                        .copy_from_slice(&act_quant_group_ref(row));
                }
            }
            assert_eq!(
                decode_bf16(yq_f.as_bytes()),
                want_yq,
                "fused wo_a yq random T={t}"
            );
        }
    }

    #[test]
    fn nax_wo_a_grouped_prefill_64_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t = 128usize;
        let g = 2usize;
        let r = 64usize;
        let kk = 256usize;
        let x = lcg_f32(t * g * kk, 2201, 0.05);
        let w = lcg_f32(g * r * kk, 2202, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let want = wo_a_grouped_ref(&x, &w, t, g, r, kk);

        let y_64 = d.new_buffer(t * g * r * 2).unwrap();
        let mut used = false;
        run_gpu(&q, |enc| {
            used = k.wo_a_grouped_nax_prefill_64(
                enc,
                &xb,
                &wb,
                &y_64,
                t as u32,
                g as u32,
                r as u32,
                kk as u32,
            );
        });
        assert!(used, "wo_a_grouped_nax_prefill_64 unused T={t}");
        let got = decode_bf16(y_64.as_bytes());
        let what = format!("wo_a_grouped_nax_prefill_64 T={t}");
        assert_close(&got, &want, 5e-2, &what);
        assert!(
            cosine_similarity(&got, &want) >= 0.99999,
            "{what}: low cosine"
        );

        let y_auto = d.new_buffer(t * g * r * 2).unwrap();
        run_gpu(&q, |enc| {
            k.wo_a_grouped_bf16(
                enc,
                &xb,
                &wb,
                &y_auto,
                t as u32,
                g as u32,
                r as u32,
                kk as u32,
            );
        });
        assert_eq!(
            y_auto.as_bytes(),
            y_64.as_bytes(),
            "wo_a_grouped auto vs prefill_64 T={t}"
        );
    }

    #[test]
    fn nax_wo_a_grouped_act_quant_prefill_64_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t = 128usize;
        let g = 2usize;
        let r = 64usize;
        let kk = 256usize;
        let gr = g * r;
        let x = lcg_f32(t * g * kk, 2221, 0.05);
        let w = lcg_f32(g * r * kk, 2222, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
        let want = wo_a_grouped_ref(&x, &w, t, g, r, kk);

        let y_64 = d.new_buffer(t * gr * 2).unwrap();
        let yq_64 = d.new_buffer(t * gr * 2).unwrap();
        let mut used = false;
        run_gpu(&q, |enc| {
            used = k.wo_a_grouped_act_quant_nax_prefill_64(
                enc,
                &xb,
                &wb,
                &y_64,
                &yq_64,
                t as u32,
                g as u32,
                r as u32,
                kk as u32,
            );
        });
        assert!(
            used,
            "wo_a_grouped_act_quant_nax_prefill_64 unused T={t}"
        );
        let got = decode_bf16(y_64.as_bytes());
        let what = format!("wo_a_grouped_act_quant_nax_prefill_64 T={t}");
        assert_close(&got, &want, 5e-2, &what);
        assert!(
            cosine_similarity(&got, &want) >= 0.99999,
            "{what}: low cosine"
        );
        let mut want_yq = vec![0.0f32; t * gr];
        for ti in 0..t {
            for g0 in (0..gr).step_by(32) {
                let row = &got[ti * gr + g0..ti * gr + g0 + 32];
                want_yq[ti * gr + g0..ti * gr + g0 + 32]
                    .copy_from_slice(&act_quant_group_ref(row));
            }
        }
        let got_yq = decode_bf16(yq_64.as_bytes());
        assert_eq!(got_yq, want_yq, "{what} yq vs CPU");

        // Bit-exact parity against the 16-token fused prefill kernel on T=128.
        let y_ref = d.new_buffer(t * gr * 2).unwrap();
        let yq_ref = d.new_buffer(t * gr * 2).unwrap();
        {
            let nax = k.nax.as_ref().unwrap();
            run_gpu(&q, |enc| {
                enc.set_pipeline(&nax.wo_a_grouped_act_quant_nax_prefill);
                enc.set_buffer(0, &xb, 0);
                enc.set_buffer(1, &wb, 0);
                enc.set_buffer(2, &y_ref, 0);
                enc.set_buffer(3, &yq_ref, 0);
                enc.set_bytes(4, &(t as u32).to_le_bytes());
                enc.set_bytes(5, &(g as u32).to_le_bytes());
                enc.set_bytes(6, &(r as u32).to_le_bytes());
                enc.set_bytes(7, &(kk as u32).to_le_bytes());
                enc.dispatch_threadgroups(
                    (r / 32, g, (t + 15) / 16),
                    (32, 1, 1),
                );
            });
        }
        assert_eq!(
            y_64.as_bytes(),
            y_ref.as_bytes(),
            "{what} y vs 16-token prefill"
        );
        assert_eq!(
            yq_64.as_bytes(),
            yq_ref.as_bytes(),
            "{what} yq vs 16-token prefill"
        );

        // Auto dispatch (wo_a_grouped_act_quant_nax_bf16) must use the
        // 64-token kernel for T >= 64 and match it exactly.
        let y_auto = d.new_buffer(t * gr * 2).unwrap();
        let yq_auto = d.new_buffer(t * gr * 2).unwrap();
        let mut used_auto = false;
        run_gpu(&q, |enc| {
            used_auto = k.wo_a_grouped_act_quant_nax_bf16(
                enc,
                &xb,
                &wb,
                &y_auto,
                &yq_auto,
                t as u32,
                g as u32,
                r as u32,
                kk as u32,
            );
        });
        assert!(used_auto, "wo_a_grouped_act_quant_nax auto unused T={t}");
        assert_eq!(
            y_auto.as_bytes(),
            y_64.as_bytes(),
            "wo_a_grouped_act_quant auto vs prefill_64 y T={t}"
        );
        assert_eq!(
            yq_auto.as_bytes(),
            yq_64.as_bytes(),
            "wo_a_grouped_act_quant auto vs prefill_64 yq T={t}"
        );
    }

    #[test]
    fn nax_mxfp8_dual_linear_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let na = 64usize;
        let nb = 32usize;
        let kk = 256usize;
        let t_values = [2usize, 6, 12];
        let t_max = 12usize;

        let (wa_w, sa, wa_f) = build_mxfp8_dyadic(na, kk, 2201);
        let (wb_w, sb, wb_f) = build_mxfp8_dyadic(nb, kk, 2202);
        let wab = d.new_buffer_with_bytes(&encode_u32(&wa_w)).unwrap();
        let sab = d.new_buffer_with_bytes(&sa).unwrap();
        let wbb = d.new_buffer_with_bytes(&encode_u32(&wb_w)).unwrap();
        let sbb = d.new_buffer_with_bytes(&sb).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 2203);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let want_ya = mxfp8_linear_ref(&x_dy, &wa_f, t_max, na, kk);
        let want_yb = mxfp8_linear_ref(&x_dy, &wb_f, t_max, nb, kk);
        for &t in &t_values {
            let ya = d.new_buffer(t * na * 2).unwrap();
            let yb = d.new_buffer(t * nb * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_dual_linear_nax_bf16(
                    enc, &xb, &wab, &sab, &ya, &wbb, &sbb, &yb,
                    t as u32, na as u32, nb as u32, kk as u32,
                );
            });
            assert!(used, "dual linear NAX unused T={t}");
            let got_a = decode_bf16(ya.as_bytes());
            let got_b = decode_bf16(yb.as_bytes());
            assert_eq!(
                got_a.as_slice(),
                &want_ya[..t * na],
                "nax dual linear ya dyadic T={t}"
            );
            assert_eq!(
                got_b.as_slice(),
                &want_yb[..t * nb],
                "nax dual linear yb dyadic T={t}"
            );
        }

        let (wa_r, sa_r, wa_rf) = build_mxfp8_random(na, kk, 2211);
        let (wb_r, sb_r, wb_rf) = build_mxfp8_random(nb, kk, 2212);
        let warb = d.new_buffer_with_bytes(&encode_u32(&wa_r)).unwrap();
        let sarb = d.new_buffer_with_bytes(&sa_r).unwrap();
        let wbrb = d.new_buffer_with_bytes(&encode_u32(&wb_r)).unwrap();
        let sbrb = d.new_buffer_with_bytes(&sb_r).unwrap();
        let x_rand = lcg_f32(t_max * kk, 2213, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let want_ra = mxfp8_linear_ref(&x_rand, &wa_rf, t_max, na, kk);
        let want_rb = mxfp8_linear_ref(&x_rand, &wb_rf, t_max, nb, kk);
        for &t in &t_values {
            let ya = d.new_buffer(t * na * 2).unwrap();
            let yb = d.new_buffer(t * nb * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_dual_linear_nax_bf16(
                    enc, &rxb, &warb, &sarb, &ya, &wbrb, &sbrb, &yb,
                    t as u32, na as u32, nb as u32, kk as u32,
                );
            });
            assert!(used);
            let got_a = decode_bf16(ya.as_bytes());
            let got_b = decode_bf16(yb.as_bytes());
            let what_a = format!("nax dual linear ya random T={t}");
            let what_b = format!("nax dual linear yb random T={t}");
            assert_close(&got_a, &want_ra[..t * na], 5e-2, &what_a);
            assert_close(&got_b, &want_rb[..t * nb], 5e-2, &what_b);
        }
    }

    #[test]
    fn nax_mxfp8_wqb_rope_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let hd = 64usize;
        let rd = 32usize;
        let heads = 2usize;
        let n = heads * hd;
        let kk = 256usize;
        let t_values = [2usize, 6, 12];
        let t_max = 12usize;
        let cos = lcg_f32(t_max * (rd / 2), 2301, 1.0);
        let sin = lcg_f32(t_max * (rd / 2), 2302, 1.0);
        let cosb = d.new_buffer_with_bytes(&encode_f32(&cos)).unwrap();
        let sinb = d.new_buffer_with_bytes(&encode_f32(&sin)).unwrap();

        let (w_w, s, w_f) = build_mxfp8_dyadic(n, kk, 2303);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 2304);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let q_dy = mxfp8_linear_ref(&x_dy, &w_f, t_max, n, kk);
        for &t in &t_values {
            let mut want = vec![0.0f32; t * n];
            for ti in 0..t {
                for h in 0..heads {
                    let base = ti * n + h * hd;
                    for dd in (0..hd).step_by(2) {
                        let mut a = q_dy[base + dd];
                        let mut b = q_dy[base + dd + 1];
                        if dd >= hd - rd {
                            let p = (dd - (hd - rd)) / 2;
                            let cs = cos[ti * (rd / 2) + p];
                            let sn = sin[ti * (rd / 2) + p];
                            let ra = a * cs - b * sn;
                            let rb = a * sn + b * cs;
                            a = ra;
                            b = rb;
                        }
                        want[base + dd] = bf16::from_f32(a).to_f32();
                        want[base + dd + 1] = bf16::from_f32(b).to_f32();
                    }
                }
            }
            let y = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_wqb_rope_nax_bf16(
                    enc, &xb, &wb, &sb, &cosb, &sinb, &y,
                    t as u32, n as u32, kk as u32, hd as u32, rd as u32,
                );
            });
            assert!(used, "wqb rope NAX unused T={t}");
            let got = decode_bf16(y.as_bytes());
            let what = format!("nax wqb rope dyadic T={t}");
            assert_close(&got, &want, 2e-2, &what);

            let qp_u = d.new_buffer(t * n * 2).unwrap();
            let qr_u = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &xb, &wb, &sb, &qp_u, t as u32, n as u32, kk as u32,
                );
                enc.memory_barrier_buffers();
                k.rope_bf16(
                    enc, &qp_u, &cosb, &sinb, &qr_u,
                    t as u32, heads as u32, hd as u32, rd as u32, false,
                );
            });
            assert_eq!(
                y.as_bytes(),
                qr_u.as_bytes(),
                "nax wqb rope vs unfused T={t}"
            );

            let qp_auto = d.new_buffer(t * n * 2).unwrap();
            let qr_auto = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_wqb_rope_bf16(
                    enc, &xb, &wb, &sb, &qp_auto, &cosb, &sinb, &qr_auto,
                    t as u32, n as u32, kk as u32, hd as u32, rd as u32,
                );
            });
            assert_eq!(
                qr_auto.as_bytes(),
                y.as_bytes(),
                "wqb rope auto vs explicit NAX T={t}"
            );
        }

        let (w_r, s_r, w_rf) = build_mxfp8_random(n, kk, 2311);
        let wrb = d.new_buffer_with_bytes(&encode_u32(&w_r)).unwrap();
        let srb = d.new_buffer_with_bytes(&s_r).unwrap();
        let x_rand = lcg_f32(t_max * kk, 2312, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let q_rand = mxfp8_linear_ref(&x_rand, &w_rf, t_max, n, kk);
        for &t in &t_values {
            let mut want = vec![0.0f32; t * n];
            for ti in 0..t {
                for h in 0..heads {
                    let base = ti * n + h * hd;
                    for dd in (0..hd).step_by(2) {
                        let mut a = q_rand[base + dd];
                        let mut b = q_rand[base + dd + 1];
                        if dd >= hd - rd {
                            let p = (dd - (hd - rd)) / 2;
                            let cs = cos[ti * (rd / 2) + p];
                            let sn = sin[ti * (rd / 2) + p];
                            let ra = a * cs - b * sn;
                            let rb = a * sn + b * cs;
                            a = ra;
                            b = rb;
                        }
                        want[base + dd] = bf16::from_f32(a).to_f32();
                        want[base + dd + 1] = bf16::from_f32(b).to_f32();
                    }
                }
            }
            let y = d.new_buffer(t * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_wqb_rope_nax_bf16(
                    enc, &rxb, &wrb, &srb, &cosb, &sinb, &y,
                    t as u32, n as u32, kk as u32, hd as u32, rd as u32,
                );
            });
            assert!(used);
            let got = decode_bf16(y.as_bytes());
            let what = format!("nax wqb rope random T={t}");
            assert_close(&got, &want, 5e-2, &what);
        }
    }

    #[test]
    fn nax_mxfp8_wob_hc_post_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let kk = 256usize;
        let t_values = [2usize, 6, 12];
        let t_max = 12usize;

        let (w_w, s, w_f) = build_mxfp8_dyadic(n, kk, 2401);
        let wb = d.new_buffer_with_bytes(&encode_u32(&w_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&s).unwrap();
        let x_dy = dyadic_vec(t_max * kk, 2402);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x_dy)).unwrap();
        let h_dy = dyadic_vec(t_max * 4 * n, 2403);
        let post_dy = dyadic_vec(t_max * 4, 2404);
        let comb_dy = dyadic_vec(t_max * 16, 2405);
        let hb_dy = d.new_buffer_with_bytes(&encode_bf16(&h_dy)).unwrap();
        let postb_dy =
            d.new_buffer_with_bytes(&encode_f32(&post_dy)).unwrap();
        let combb_dy =
            d.new_buffer_with_bytes(&encode_f32(&comb_dy)).unwrap();
        let attn_dy = mxfp8_linear_ref(&x_dy, &w_f, t_max, n, kk);
        for &t in &t_values {
            let h_slice = &h_dy[..t * 4 * n];
            let post_slice = &post_dy[..t * 4];
            let comb_slice = &comb_dy[..t * 16];
            let hq = decode_bf16(&encode_bf16(h_slice));
            let mut want_h = vec![0.0f32; t * 4 * n];
            for ti in 0..t {
                for j in 0..4 {
                    for dd in 0..n {
                        let mut sum = 0.0f32;
                        for i in 0..4 {
                            sum += comb_slice[ti * 16 + i * 4 + j]
                                * hq[ti * 4 * n + i * n + dd];
                        }
                        let px = post_slice[ti * 4 + j]
                            * attn_dy[ti * n + dd];
                        want_h[ti * 4 * n + j * n + dd] =
                            bf16::from_f32(px + sum).to_f32();
                    }
                }
            }
            let attn_f = d.new_buffer(t * n * 2).unwrap();
            let h_f = d.new_buffer(t * 4 * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_wob_hc_post_nax_bf16(
                    enc, &xb, &wb, &sb, &attn_f, &hb_dy, &postb_dy,
                    &combb_dy, &h_f, t as u32, n as u32, kk as u32,
                    n as u32,
                );
            });
            assert!(used, "wob hc_post NAX unused T={t}");
            let got_attn = decode_bf16(attn_f.as_bytes());
            let got_h = decode_bf16(h_f.as_bytes());
            assert_eq!(
                got_attn.as_slice(),
                &attn_dy[..t * n],
                "nax wob hc attn dyadic T={t}"
            );
            assert_eq!(
                got_h.as_slice(),
                &want_h[..t * 4 * n],
                "nax wob hc h_out dyadic T={t} vs CPU"
            );
        }

        let (w_r, s_r, w_rf) = build_mxfp8_random(n, kk, 2411);
        let wrb = d.new_buffer_with_bytes(&encode_u32(&w_r)).unwrap();
        let srb = d.new_buffer_with_bytes(&s_r).unwrap();
        let x_rand = lcg_f32(t_max * kk, 2412, 0.05);
        let rxb = d.new_buffer_with_bytes(&encode_bf16(&x_rand)).unwrap();
        let h_rand = lcg_f32(t_max * 4 * n, 2413, 0.5);
        let post_rand = lcg_f32(t_max * 4, 2414, 0.2);
        let comb_rand = lcg_f32(t_max * 16, 2415, 0.2);
        let hrb = d.new_buffer_with_bytes(&encode_bf16(&h_rand)).unwrap();
        let postrb =
            d.new_buffer_with_bytes(&encode_f32(&post_rand)).unwrap();
        let combrb =
            d.new_buffer_with_bytes(&encode_f32(&comb_rand)).unwrap();
        let attn_rand = mxfp8_linear_ref(&x_rand, &w_rf, t_max, n, kk);
        for &t in &t_values {
            let hq = decode_bf16(&encode_bf16(&h_rand[..t * 4 * n]));
            let mut want_h = vec![0.0f32; t * 4 * n];
            for ti in 0..t {
                for j in 0..4 {
                    for dd in 0..n {
                        let mut sum = 0.0f32;
                        for i in 0..4 {
                            sum += comb_rand[ti * 16 + i * 4 + j]
                                * hq[ti * 4 * n + i * n + dd];
                        }
                        let px = post_rand[ti * 4 + j]
                            * attn_rand[ti * n + dd];
                        want_h[ti * 4 * n + j * n + dd] =
                            bf16::from_f32(px + sum).to_f32();
                    }
                }
            }
            let attn_f = d.new_buffer(t * n * 2).unwrap();
            let h_f = d.new_buffer(t * 4 * n * 2).unwrap();
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.mxfp8_wob_hc_post_nax_bf16(
                    enc, &rxb, &wrb, &srb, &attn_f, &hrb, &postrb,
                    &combrb, &h_f, t as u32, n as u32, kk as u32, n as u32,
                );
            });
            assert!(used);
            let got_attn = decode_bf16(attn_f.as_bytes());
            let got_h = decode_bf16(h_f.as_bytes());
            let what_a = format!("nax wob hc attn random T={t}");
            let what_h = format!("nax wob hc h_out random T={t}");
            assert_close(&got_attn, &attn_rand[..t * n], 5e-2, &what_a);
            assert_close(&got_h, &want_h, 5e-2, &what_h);

            let attn_u = d.new_buffer(t * n * 2).unwrap();
            let h_u = d.new_buffer(t * 4 * n * 2).unwrap();
            run_gpu(&q, |enc| {
                k.mxfp8_linear_bf16(
                    enc, &rxb, &wrb, &srb, &attn_u,
                    t as u32, n as u32, kk as u32,
                );
                enc.memory_barrier_buffers();
                k.hc_post_bf16(
                    enc, &attn_u, &hrb, &postrb, &combrb, &h_u,
                    t as u32, n as u32,
                );
            });
            assert_eq!(
                h_f.as_bytes(),
                h_u.as_bytes(),
                "nax wob hc vs unfused T={t}"
            );
        }

        // In-place h_in == h_out must match the separate-buffer result.
        let t = 6usize;
        let h_inplace = d
            .new_buffer_with_bytes(&encode_bf16(&h_rand[..t * 4 * n]))
            .unwrap();
        let attn_f = d.new_buffer(t * n * 2).unwrap();
        let mut used = false;
        run_gpu(&q, |enc| {
            used = k.mxfp8_wob_hc_post_nax_bf16(
                enc, &rxb, &wrb, &srb, &attn_f, &h_inplace, &postrb,
                &combrb, &h_inplace, t as u32, n as u32, kk as u32,
                n as u32,
            );
        });
        assert!(used);
        let h_sep = d.new_buffer(t * 4 * n * 2).unwrap();
        let attn_sep = d.new_buffer(t * n * 2).unwrap();
        run_gpu(&q, |enc| {
            k.mxfp8_wob_hc_post_nax_bf16(
                enc, &rxb, &wrb, &srb, &attn_sep, &hrb, &postrb,
                &combrb, &h_sep, t as u32, n as u32, kk as u32, n as u32,
            );
        });
        assert_eq!(
            h_inplace.as_bytes(),
            h_sep.as_bytes(),
            "nax wob hc in-place alias"
        );
    }

    #[test]
    fn markov_head_add_argmax_and_argmax_rows_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;
        let rank = 256usize;

        // Dyadic embed/head values make every dot product exact in FP32, so
        // crafted ties and negative maxima are bit-reproducible.
        let embed = dyadic_vec(rank, 2501);
        let mut head = vec![0.0f32; vocab * rank];
        const DV: [f32; 6] = [0.5, -0.5, 1.0, -1.0, 0.25, -0.25];
        for v in 0..vocab {
            for j in 0..rank {
                let i = v * rank + j;
                head[i] = DV[v.wrapping_add(j).wrapping_mul(3) % 6];
            }
        }
        let embed_q = decode_bf16(&encode_bf16(&embed));
        let head_q = decode_bf16(&encode_bf16(&head));
        let mut dots = vec![0.0f32; vocab];
        for v in 0..vocab {
            let mut acc = 0.0f32;
            for j in 0..rank {
                acc += embed_q[j] * head_q[v * rank + j];
            }
            dots[v] = acc;
        }
        let embedb = d.new_buffer_with_bytes(&encode_bf16(&embed)).unwrap();
        let headb = d.new_buffer_with_bytes(&encode_bf16(&head)).unwrap();
        let n_partials = vocab.div_ceil(128);
        let pvals = d.new_buffer(n_partials * 4).unwrap();
        let pidx = d.new_buffer(n_partials * 4).unwrap();

        // Case 1: tie at 77777 / 90000, negative elsewhere, NaN at 12345.
        let mut base: Vec<f32> = dots.iter().map(|&dv| -5.0 - dv).collect();
        base[77777] = 10.0 - dots[77777];
        base[90000] = 10.0 - dots[90000];
        base[12345] = f32::NAN;
        let mut base_bytes = vec![0u8; 16];
        base_bytes.extend_from_slice(&encode_f32(&base));
        let baseb = d.new_buffer_with_bytes(&base_bytes).unwrap();
        let mut out_init = vec![0xDEADBEEFu32; 8];
        out_init[3] = 0;
        let outb = d
            .new_buffer_with_bytes(&encode_u32(&out_init))
            .unwrap();
        run_gpu(&q, |enc| {
            k.markov_head_add_argmax_f32(
                enc, &embedb, &headb, &baseb, 16, &pvals, &pidx, &outb,
                3, vocab as u32, rank as u32,
            );
        });
        let toks = decode_u32(outb.as_bytes());
        assert_eq!(toks[3], 77777, "markov tie + NaN + offset");
        assert_eq!(toks[0], 0xDEADBEEF, "markov out slot untouched");

        // Case 2: NaN at the highest index must not win; negative max at
        // the last token wins.
        let mut base2: Vec<f32> = dots.iter().map(|&dv| -50.0 - dv).collect();
        base2[vocab - 1] = -1.0 - dots[vocab - 1];
        base2[vocab - 2] = f32::NAN;
        let base2b = d.new_buffer_with_bytes(&encode_f32(&base2)).unwrap();
        let out2 = d.new_buffer(4 * 4).unwrap();
        run_gpu(&q, |enc| {
            k.markov_head_add_argmax_f32(
                enc, &embedb, &headb, &base2b, 0, &pvals, &pidx, &out2,
                1, vocab as u32, rank as u32,
            );
        });
        assert_eq!(
            decode_u32(out2.as_bytes())[1],
            (vocab - 1) as u32,
            "markov negative max / trailing NaN"
        );

        // Case 3: all-NaN base logits -> lowest index.
        let base3 = vec![f32::NAN; vocab];
        let base3b = d.new_buffer_with_bytes(&encode_f32(&base3)).unwrap();
        run_gpu(&q, |enc| {
            k.markov_head_add_argmax_f32(
                enc, &embedb, &headb, &base3b, 0, &pvals, &pidx, &out2,
                2, vocab as u32, rank as u32,
            );
        });
        assert_eq!(
            decode_u32(out2.as_bytes())[2],
            0,
            "markov all-NaN lowest index"
        );

        // argmax_rows_f32: ties, negatives, NaNs, full 129,280 vocab.
        let t = 4usize;
        let mut logits = vec![-2.0f32; t * vocab];
        // row 0: negative max at 129279, NaN at 129278
        logits[0 * vocab + vocab - 1] = -0.5;
        logits[0 * vocab + vocab - 2] = f32::NAN;
        // row 1: tie between 10 and 20 -> 10
        logits[1 * vocab + 10] = 3.0;
        logits[1 * vocab + 20] = 3.0;
        // row 2: all NaNs -> 0
        for v in 0..vocab {
            logits[2 * vocab + v] = f32::NAN;
        }
        // row 3: positive max at 65535 with a larger-index tie? lowest index
        logits[3 * vocab + 65535] = 7.0;
        logits[3 * vocab + 100_000] = 7.0;
        let logb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let out_rows = d.new_buffer(t * 4).unwrap();
        run_gpu(&q, |enc| {
            k.argmax_rows_f32(
                enc, &logb, &out_rows, t as u32, vocab as u32,
            );
        });
        let rows = decode_u32(out_rows.as_bytes());
        assert_eq!(
            rows,
            vec![(vocab - 1) as u32, 10, 0, 65535],
            "argmax_rows_f32 tie/negative/NaN/large-vocab"
        );

        // Offset variant of argmax_rows_f32.
        let mut padded = vec![0u8; 8];
        padded.extend_from_slice(&encode_f32(&logits[..vocab]));
        let paddedb = d.new_buffer_with_bytes(&padded).unwrap();
        let out_off = d.new_buffer(8).unwrap();
        run_gpu(&q, |enc| {
            k.argmax_rows_f32_at(
                enc, &paddedb, 8, &out_off, 4, 1, vocab as u32,
            );
        });
        let out_off_u32 = decode_u32(out_off.as_bytes());
        assert_eq!(out_off_u32[1], (vocab - 1) as u32);
    }

    #[test]
    fn nax_mxfp4_grouped_s8_ps3_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 32usize;
        let kk = 768usize; // G = 24 groups, chunks start mid ps3 block
        let e = 7usize;
        let limit = 10.0f32;
        let t = 2usize;
        let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
            build_fp4_tensor(e, n, kk, 2601);
        let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
        let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
        let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
        let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
        let s1_packed = pack_e8m0_rows(&s1_raw, e * n, kk / 32).unwrap();
        let s3_packed = pack_e8m0_rows(&s3_raw, e * n, kk / 32).unwrap();
        let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
        let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();

        let x = lcg_f32(t * kk, 2602, 0.1);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let xq = decode_bf16(&encode_bf16(&x));
        let (
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            token_idx,
            expert_idx,
            r,
        ) = mixed_group_layout(t);
        let geb = d.new_buffer_with_bytes(&encode_u32(&grp_expert)).unwrap();
        let gcb = d.new_buffer_with_bytes(&encode_u32(&grp_count)).unwrap();
        let gtb = d.new_buffer_with_bytes(&encode_u32(&grp_tokens)).unwrap();
        let grb = d.new_buffer_with_bytes(&encode_u32(&grp_routes)).unwrap();
        let weight = lcg_f32(r, 2605, 1.0);
        let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();

        let gu_raw = d.new_buffer(r * n * 2).unwrap();
        let gu_ps3 = d.new_buffer(r * n * 2).unwrap();
        let mut used_raw = false;
        let mut used_ps3 = false;
        run_gpu(&q, |enc| {
            used_raw = k.mxfp4_expert_gate_up_swiglu_grouped_nax(
                enc, &xb, &w1b, &s1b, &w3b, &s3b,
                &geb, &gcb, &gtb, &grb, &wb, &gu_raw,
                t as u32, n as u32, kk as u32, e as u32, r as u32, limit,
            );
        });
        run_gpu(&q, |enc| {
            used_ps3 = k.mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
                enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                &geb, &gcb, &gtb, &grb, &wb, &gu_ps3,
                t as u32, n as u32, kk as u32, e as u32, r as u32, limit,
            );
        });
        assert!(used_raw && used_ps3);
        let got_raw = decode_bf16(gu_raw.as_bytes());
        assert_eq!(
            gu_raw.as_bytes(),
            gu_ps3.as_bytes(),
            "unaligned chunk raw vs ps3"
        );
        let mut want = vec![0.0f32; r * n];
        for ri in 0..r {
            let row = gate_up_route_ref(
                &xq, token_idx[ri] as usize, expert_idx[ri] as usize,
                n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                weight[ri],
            );
            want[ri * n..(ri + 1) * n].copy_from_slice(&row);
        }
        assert_close_rel(&got_raw, &want, 1e-3, "unaligned chunk gate_up vs CPU");

        let (w2_bytes, _w3b, s2_raw, _s3r) =
            build_fp4_tensor(e, n, kk, 2603);
        let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
        let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
        let s2_packed = pack_e8m0_rows(&s2_raw, e * n, kk / 32).unwrap();
        let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();
        let h = lcg_f32(r * kk, 2604, 0.25);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let dn_raw = d.new_buffer(r * n * 4).unwrap();
        let dn_ps3 = d.new_buffer(r * n * 4).unwrap();
        run_gpu(&q, |enc| {
            used_raw = k.mxfp4_expert_down_weighted_grouped_nax(
                enc, &hb, &w2b, &s2b,
                &geb, &gcb, &grb, &dn_raw,
                n as u32, kk as u32, e as u32, r as u32,
            );
        });
        run_gpu(&q, |enc| {
            used_ps3 = k.mxfp4_expert_down_weighted_grouped_nax_ps3(
                enc, &hb, &w2b, &s2pb,
                &geb, &gcb, &grb, &dn_ps3,
                n as u32, kk as u32, e as u32, r as u32,
            );
        });
        assert!(used_raw && used_ps3);
        let got_dn_raw = decode_f32(dn_raw.as_bytes());
        let got_dn_ps3 = decode_f32(dn_ps3.as_bytes());
        assert_close(&got_dn_raw, &got_dn_ps3, 1e-4, "unaligned down raw vs ps3");
        let mut want_dn = vec![0.0f32; r * n];
        for ri in 0..r {
            let row = down_route_ref(
                &h[ri * kk..(ri + 1) * kk], expert_idx[ri] as usize,
                n, kk, &w2_bytes, &s2_raw,
            );
            want_dn[ri * n..(ri + 1) * n].copy_from_slice(&row);
        }
        assert_close_rel(
            &got_dn_raw, &want_dn, 1e-4,
            "unaligned chunk down vs CPU",
        );
    }

    #[test]
    #[ignore]
    fn live_wo_a_grouped_profile() {
        use bf_models::deepseek_v41::{
            DeepSeekLayerWeights, ExpertLoad, LayerScratch,
        };
        use bf_weights::{DeepSeekV41Config, SafetensorsStore};
        use std::path::PathBuf;

        let dir = std::env::var("BF_LIVE_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set BF_LIVE_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory");
        let device = device();
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let k = DeepSeekKernels::new(&device).expect("kernels");
        let layer0 = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            0,
            ExpertLoad::AllResident {
                packed_scales: true,
            },
        )
        .expect("layer 0");
        let rset = device.new_residency_set(64).expect("rset");
        layer0.register_residency(&rset);
        rset.commit();
        rset.request_residency();
        queue.add_residency_set(&rset);
        let og = tc.o_groups as u32;
        let o_rank = tc.o_lora_rank as u32;
        let k_group = tc.num_attention_heads as u32 * tc.head_dim as u32 / og;
        let mut scratch =
            LayerScratch::new(&device, tc, 16, 256).expect("scratch");
        for &t in &[1u32, 2, 6, 12] {
            scratch.fill_pre_identity(t as usize);
            let mut gpu_sum = 0.0f64;
            let warmup = 100usize;
            let iters = 30usize;
            for it in 0..warmup + iters {
                let cb = queue.new_command_buffer().unwrap();
                {
                    let mut enc = cb.new_compute_encoder().unwrap();
                    k.wo_a_grouped_bf16(
                        &mut enc,
                        &scratch.attn_out_q,
                        &layer0.attn.wo_a_w,
                        &scratch.wo_a_out,
                        t,
                        og,
                        o_rank,
                        k_group,
                    );
                    enc.end();
                }
                cb.commit();
                cb.wait_until_completed().unwrap();
                if it >= warmup {
                    gpu_sum += cb.gpu_duration_secs();
                }
            }
            println!(
                "wo_a_grouped T={t:2}: gpu={:7.1} us | x40={:5.2} ms",
                gpu_sum * 1e6 / iters as f64,
                gpu_sum * 1e6 / iters as f64 * 40.0 / 1000.0,
            );
        }
    }

    #[test]
    #[ignore]
    fn live_layer0_profile_t12_and_head() {
        use bf_models::deepseek_v41::{
            DeepSeekLayerWeights, ExpertLoad, LayerForwardArgs, LayerKvCache,
            LayerScratch, MlaDsaKernels, SharedLayerState,
        };
        use bf_weights::{DeepSeekV41Config, SafetensorsStore};
        use std::path::PathBuf;
        use std::time::Instant;

        let dir = std::env::var("BF_LIVE_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set BF_LIVE_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory");
        let device = device();
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let kernels = DeepSeekKernels::new(&device).expect("kernels");
        let mla = MlaDsaKernels::new(&device).expect("mla");
        let head = store
            .load_to_metal(&device, "language_model.head.weight")
            .expect("head");
        let mut layer0 = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            0,
            ExpertLoad::AllResident {
                packed_scales: true,
            },
        )
        .expect("layer 0");
        let rset = device.new_residency_set(64).expect("rset");
        rset.add_buffer(&head);
        layer0.register_residency(&rset);
        rset.commit();
        rset.request_residency();
        queue.add_residency_set(&rset);

        let d = tc.hidden_size as u32;
        let inter = tc.moe_intermediate_size as u32;
        let num_experts = tc.n_routed_experts as u32;
        let topk = tc.num_experts_per_tok as u32;
        let vocab = tc.vocab_size as u32;
        let mut scratch = LayerScratch::new(&device, tc, 16, 256).expect("scratch");
        let mut shared = SharedLayerState::new();
        let mut cache = LayerKvCache::new(&device, tc, 0, 256).expect("cache");
        let logits_out = device.new_buffer(16 * vocab as usize * 4).expect("logits");
        scratch.fill_tokens(&[1000]);
        scratch.fill_pre_identity(1);
        scratch.fill_routes(1, topk as usize);
        for step in 0..3 {
            cache.offset = step;
            cache.local_len = step.min(128);
            let cb = queue.new_command_buffer().unwrap();
            let committed = layer0
                .forward(
                    LayerForwardArgs {
                        cfg: tc,
                        kernels: &kernels,
                        mla_kernels: &mla,
                        scratch: &mut scratch,
                        shared: &mut shared,
                        cache: &mut cache,
                        device: &device,
                        start_pos: step,
                        t: 1,
                        engram_row_ids: None,
                        capture_out: None,
                        offload: None,
                    },
                    &cb,
                    &queue,
                )
                .unwrap();
            if !committed {
                cb.commit();
                cb.wait_until_completed().unwrap();
            }
        }

        fn measure<F: FnMut(&mut bf_metal::ComputeEncoder<'_>)>(
            queue: &bf_metal::CommandQueue,
            iters: usize,
            name: &str,
            mut f: F,
        ) -> f64 {
            let mut gpu_sum = 0.0f64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let cb = queue.new_command_buffer().unwrap();
                {
                    let mut enc = cb.new_compute_encoder().unwrap();
                    f(&mut enc);
                    enc.end();
                }
                cb.commit();
                cb.wait_until_completed().unwrap();
                gpu_sum += cb.gpu_duration_secs();
            }
            let wall_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gpu_us = gpu_sum * 1e6 / iters as f64;
            println!(
                "{name:26}: gpu={gpu_us:7.1} us | wall={wall_us:7.1} us | x40={:6.2} ms",
                gpu_us * 40.0 / 1000.0
            );
            gpu_us
        }

        println!("nax_enabled={}", kernels.nax_available());
        let w = &layer0;
        let s = &scratch;
        let _ = measure(&queue, 10, "head_bf16_fp32 T=1", |enc| {
            kernels.head_bf16_fp32(enc, &s.x, &head, &logits_out, 1, vocab, d);
        });
        let _ = measure(&queue, 10, "head_bf16_fp32 T=5", |enc| {
            kernels.head_bf16_fp32(enc, &s.x, &head, &logits_out, 5, vocab, d);
        });
        for &bt in &[1u32, 2u32, 6u32, 12u32] {
            scratch.fill_pre_identity(bt as usize);
            scratch.fill_routes(bt as usize, topk as usize);
            {
                let gdst = bytemuck::cast_slice_mut::<u8, u32>(
                    scratch.gate_idx.as_bytes_mut(),
                );
                for tok in 0..bt as usize {
                    for k_i in 0..topk as usize {
                        gdst[tok * topk as usize + k_i] =
                            ((k_i + (tok % 2) * 3) as u32) % num_experts;
                    }
                }
            }
            let s = &scratch;
            if let bf_models::deepseek_v41::LayerExpertStorage::AllResident {
                w1_w, w1_s, w3_w, w3_s, w2_w, w2_s, ..
            } = &w.experts
            {
                let r_bt = bt * topk;
                if bt > 1 {
                    let _ = measure(&queue, 10, &format!("T={bt} group_routes"), |enc| {
                        kernels.group_routes_by_expert(
                            enc,
                            &s.route_token_idx,
                            &s.gate_idx,
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_tokens,
                            &s.grp_routes,
                            r_bt,
                        );
                    });
                    let _ = measure(&queue, 10, &format!("T={bt} grouped_gu_kernel"), |enc| {
                        kernels.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                            enc, &s.xq, w1_w, w1_s, w3_w, w3_s,
                            &s.grp_expert, &s.grp_count, &s.grp_tokens,
                            &s.grp_routes, &s.gate_w, &s.routed_gate_up, bt,
                            inter, d, num_experts, r_bt, tc.swiglu_limit,
                        );
                    });
                    let _ = measure(&queue, 10, &format!("T={bt} grouped_gu_ps3"), |enc| {
                        kernels.group_routes_by_expert(
                            enc,
                            &s.route_token_idx,
                            &s.gate_idx,
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_tokens,
                            &s.grp_routes,
                            r_bt,
                        );
                        enc.memory_barrier_buffers();
                        kernels.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                            enc, &s.xq, w1_w, w1_s, w3_w, w3_s,
                            &s.grp_expert, &s.grp_count, &s.grp_tokens,
                            &s.grp_routes, &s.gate_w, &s.routed_gate_up, bt,
                            inter, d, num_experts, r_bt, tc.swiglu_limit,
                        );
                    });
                    let _ = measure(&queue, 10, &format!("T={bt} grouped_dn_ps3"), |enc| {
                        kernels.mxfp4_expert_down_weighted_grouped_ps3(
                            enc, &s.routed_gate_up, w2_w, w2_s,
                            &s.grp_expert, &s.grp_count, &s.grp_routes,
                            &s.routed_down, d, inter, num_experts, r_bt,
                        );
                    });
                }
            }
            let _ = measure(&queue, 10, &format!("T={bt} FULL LAYER 0"), |enc| {
                cache.offset = 128;
                cache.local_len = 128;
                let mut args = LayerForwardArgs {
                    cfg: tc,
                    kernels: &kernels,
                    mla_kernels: &mla,
                    scratch: &mut scratch,
                    shared: &mut shared,
                    cache: &mut cache,
                    device: &device,
                    start_pos: 128,
                    t: bt as usize,
                    engram_row_ids: None,
                    capture_out: None,
                    offload: None,
                };
                w.encode_resident(enc, &mut args).unwrap();
            });
        }
    }

    fn nax_sqrtsoftplus_ref(raw: f32) -> f32 {
        let y = (-raw.abs()).exp();
        let l = if y < 1e-4 {
            y * (1.0 - y * (0.5 - y * (1.0 / 3.0)))
        } else {
            (1.0 + y).ln()
        };
        (raw.max(0.0) + l).sqrt()
    }

    fn nax_gate_scores_ssp_ref(
        x: &[f32],
        w: &[f32],
        t: usize,
        d: usize,
        e: usize,
    ) -> Vec<f32> {
        let xq = decode_bf16(&encode_bf16(x));
        let wq = decode_bf16(&encode_bf16(w));
        let mut out = vec![0.0f32; t * e];
        for ti in 0..t {
            let xr = &xq[ti * d..(ti + 1) * d];
            for ei in 0..e {
                let wr = &wq[ei * d..(ei + 1) * d];
                let mut acc = 0.0f32;
                for j in 0..d {
                    acc += xr[j] * wr[j];
                }
                out[ti * e + ei] = nax_sqrtsoftplus_ref(acc);
            }
        }
        out
    }

    fn nax_bf16_linear_ref(
        x: &[f32],
        w: &[f32],
        t: usize,
        n: usize,
        kk: usize,
    ) -> Vec<f32> {
        let xq = decode_bf16(&encode_bf16(x));
        let wq = decode_bf16(&encode_bf16(w));
        let mut out = vec![0.0f32; t * n];
        for ti in 0..t {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for j in 0..kk {
                    acc += xq[ti * kk + j] * wq[ni * kk + j];
                }
                out[ti * n + ni] = bf16::from_f32(acc).to_f32();
            }
        }
        out
    }

    #[test]
    fn nax_gate_scores_ssp_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t_values = [4usize, 17, 65, 130];
        let d_values = [256usize, 4096];
        let e_values = [64usize, 384];
        let t_max = *t_values.iter().max().unwrap();
        for (di, &dim) in d_values.iter().enumerate() {
            for (ei, &exp) in e_values.iter().enumerate() {
                let seed = 3101u32 + (di * 13 + ei) as u32;
                let x = lcg_f32(t_max * dim, seed, 0.1);
                let w = lcg_f32(exp * dim, seed + 100, 0.1);
                let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
                let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
                let want = nax_gate_scores_ssp_ref(&x, &w, t_max, dim, exp);
                for &t in &t_values {
                    let out_direct = d.new_buffer(t * exp * 4).unwrap();
                    run_gpu(&q, |enc| {
                        let nax = k.nax.as_ref().expect("nax pipelines");
                        enc.set_pipeline(&nax.gate_scores_ssp_nax_bf16);
                        enc.set_buffer(0, &xb, 0);
                        enc.set_buffer(1, &wb, 0);
                        enc.set_buffer(2, &out_direct, 0);
                        enc.set_bytes(3, &(t as u32).to_le_bytes());
                        enc.set_bytes(4, &(dim as u32).to_le_bytes());
                        enc.set_bytes(5, &(exp as u32).to_le_bytes());
                        enc.dispatch_threadgroups(
                            (exp.div_ceil(64), t.div_ceil(64), 1),
                            (128, 1, 1),
                        );
                    });
                    let out_disp = d.new_buffer(t * exp * 4).unwrap();
                    run_gpu(&q, |enc| {
                        k.gate_scores_ssp_bf16(
                            enc,
                            &xb,
                            &wb,
                            &out_disp,
                            t as u32,
                            dim as u32,
                            exp as u32,
                        );
                    });
                    let got_direct = decode_f32(out_direct.as_bytes());
                    let got_disp = decode_f32(out_disp.as_bytes());
                    let what = format!(
                        "gate_scores_ssp_nax D={dim} E={exp} T={t}"
                    );
                    if t >= 4 && t <= 16 && exp % 32 == 0 && dim % 32 == 0 {
                        assert_close(
                            &got_direct,
                            &got_disp,
                            2e-3,
                            &format!("{what}: direct vs e32 dispatch"),
                        );
                    } else {
                        assert_eq!(
                            got_direct, got_disp,
                            "{what}: direct vs dispatch"
                        );
                    }
                    assert_close(&got_direct, &want[..t * exp], 2e-3, &what);
                }
            }
        }
    }

    #[test]
    fn nax_gate_scores_ssp_e32_matches_cpu_and_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t = 6usize;
        let exp = 384usize;
        let s = 8usize;
        for (di, &dim) in [256usize, 512].iter().enumerate() {
            let seed = 3201u32 + di as u32;
            let x = lcg_f32(t * dim, seed, 0.1);
            let w = lcg_f32(exp * dim, seed + 100, 0.1);
            let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
            let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();
            let want = nax_gate_scores_ssp_ref(&x, &w, t, dim, exp);

            let out_direct = d.new_buffer(t * exp * 4).unwrap();
            run_gpu(&q, |enc| {
                let nax = k.nax.as_ref().expect("nax pipelines");
                enc.set_pipeline(&nax.gate_scores_ssp_nax_e32_bf16);
                enc.set_buffer(0, &xb, 0);
                enc.set_buffer(1, &wb, 0);
                enc.set_buffer(2, &out_direct, 0);
                enc.set_bytes(3, &(t as u32).to_le_bytes());
                enc.set_bytes(4, &(dim as u32).to_le_bytes());
                enc.set_bytes(5, &(exp as u32).to_le_bytes());
                enc.set_bytes(6, &(s as u32).to_le_bytes());
                enc.dispatch_threadgroups(
                    (exp / 32, 1, 1),
                    (s * 32, 1, 1),
                );
            });
            let out_disp = d.new_buffer(t * exp * 4).unwrap();
            run_gpu(&q, |enc| {
                k.gate_scores_ssp_bf16(
                    enc,
                    &xb,
                    &wb,
                    &out_disp,
                    t as u32,
                    dim as u32,
                    exp as u32,
                );
            });
            let got_direct = decode_f32(out_direct.as_bytes());
            let got_disp = decode_f32(out_disp.as_bytes());
            let what = format!("gate_scores_ssp_nax_e32 D={dim} E={exp} T={t}");
            assert_eq!(
                got_direct, got_disp,
                "{what}: direct vs dispatch"
            );
            assert_close(&got_direct, &want, 2e-3, &what);
        }
    }

    #[test]
    fn nax_prefill_64x64_mxfp8_and_bf16_match_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t_values = [32usize, 65, 130];
        let n_values = [64usize, 192];
        let k_values = [64usize, 256];
        for (ti, &t) in t_values.iter().enumerate() {
            for (ni, &n) in n_values.iter().enumerate() {
                for (ki, &kk) in k_values.iter().enumerate() {
                    let seed = 4001u32 + (ti * 31 + ni * 17 + ki) as u32;
                    let x = lcg_f32(t * kk, seed, 0.05);
                    let xb =
                        d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();

                    // BF16 64x64 prefill linear.
                    let w_bf = lcg_f32(n * kk, seed + 100, 0.5);
                    let wb_bf = d
                        .new_buffer_with_bytes(&encode_bf16(&w_bf))
                        .unwrap();
                    let y_bf = d.new_buffer(t * n * 2).unwrap();
                    let mut used_bf = false;
                    run_gpu(&q, |enc| {
                        used_bf = k.bf16_linear_nax_prefill_64x64(
                            enc,
                            &xb,
                            &wb_bf,
                            &y_bf,
                            t as u32,
                            n as u32,
                            kk as u32,
                        );
                    });
                    assert!(used_bf, "bf16 prefill 64x64 unused");
                    let y_bf_auto = d.new_buffer(t * n * 2).unwrap();
                    run_gpu(&q, |enc| {
                        k.bf16_linear_nax_prefill(
                            enc,
                            &xb,
                            &wb_bf,
                            &y_bf_auto,
                            t as u32,
                            n as u32,
                            kk as u32,
                        );
                    });
                    assert_eq!(
                        y_bf.as_bytes(),
                        y_bf_auto.as_bytes(),
                        "bf16 prefill 64x64 auto vs direct T={t} N={n} K={kk}"
                    );
                    let got_bf = decode_bf16(y_bf.as_bytes());
                    let want_bf = nax_bf16_linear_ref(&x, &w_bf, t, n, kk);
                    let what_bf =
                        format!("bf16 prefill 64x64 T={t} N={n} K={kk}");
                    assert_close(&got_bf, &want_bf, 5e-2, &what_bf);
                    assert!(
                        cosine_similarity(&got_bf, &want_bf) >= 0.99999,
                        "{what_bf}: low cosine"
                    );

                    // MXFP8 64x64 prefill linear.
                    let (w_words, scales, w_f32) =
                        build_mxfp8_random(n, kk, seed + 200);
                    let wb_mx = d
                        .new_buffer_with_bytes(&encode_u32(&w_words))
                        .unwrap();
                    let sb_mx =
                        d.new_buffer_with_bytes(&scales).unwrap();
                    let y_mx = d.new_buffer(t * n * 2).unwrap();
                    let mut used_mx = false;
                    run_gpu(&q, |enc| {
                        used_mx = k.mxfp8_linear_nax_prefill_64x64_bf16(
                            enc,
                            &xb,
                            &wb_mx,
                            &sb_mx,
                            &y_mx,
                            t as u32,
                            n as u32,
                            kk as u32,
                        );
                    });
                    assert!(used_mx, "mxfp8 prefill 64x64 unused");
                    let y_mx_auto = d.new_buffer(t * n * 2).unwrap();
                    run_gpu(&q, |enc| {
                        k.mxfp8_linear_nax_prefill_bf16(
                            enc,
                            &xb,
                            &wb_mx,
                            &sb_mx,
                            &y_mx_auto,
                            t as u32,
                            n as u32,
                            kk as u32,
                        );
                    });
                    assert_eq!(
                        y_mx.as_bytes(),
                        y_mx_auto.as_bytes(),
                        "mxfp8 prefill 64x64 auto vs direct T={t} N={n} K={kk}"
                    );
                    let got_mx = decode_bf16(y_mx.as_bytes());
                    let want_mx =
                        mxfp8_linear_ref(&x, &w_f32, t, n, kk);
                    let what_mx =
                        format!("mxfp8 prefill 64x64 T={t} N={n} K={kk}");
                    assert_close(&got_mx, &want_mx, 5e-2, &what_mx);
                    assert!(
                        cosine_similarity(&got_mx, &want_mx) >= 0.99999,
                        "{what_mx}: low cosine"
                    );
                }
            }
        }
    }

    #[test]
    fn hc_mix_pre_norm_batch_matches_unfused() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let dim = 64usize;
        let eps = 1e-6f32;
        for &t in &[2usize, 5, 10, 16] {
            for &do_act_quant in &[false, true] {
                let seed = 2100 + t as u32 * 10 + u32::from(do_act_quant);
                let h = lcg_f32(t * 4 * dim, seed, 0.5);
                let fn_w = lcg_f32(24 * 4 * dim, seed + 1, 0.2);
                let scale = vec![0.5f32, 0.25, 0.75];
                let base = lcg_f32(24, seed + 2, 0.3);
                let pre_in = lcg_f32(t * 4, seed + 3, 0.2);
                let norm_w = lcg_f32(dim, seed + 4, 0.5);
                let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
                let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
                let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
                let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();
                let pib = d.new_buffer_with_bytes(&encode_f32(&pre_in)).unwrap();
                let nwb = d
                    .new_buffer_with_bytes(&encode_bf16(&norm_w))
                    .unwrap();
                let yq_init = encode_bf16(&vec![0.75f32; t * dim]);

                let part_f = d.new_buffer(t * 105 * 4).unwrap();
                let pre_f = d.new_buffer(t * 4 * 4).unwrap();
                let post_f = d.new_buffer(t * 4 * 4).unwrap();
                let comb_f = d.new_buffer(t * 16 * 4).unwrap();
                let y_f = d.new_buffer(t * dim * 2).unwrap();
                let yq_f = d.new_buffer_with_bytes(&yq_init).unwrap();
                run_gpu(&q, |enc| {
                    k.hc_mix_pre_norm_batch_bf16(
                        enc, &hb, &fnb, &sb, &bb, &pib, &nwb, &part_f,
                        &pre_f, &post_f, &comb_f, &y_f, &yq_f,
                        t as u32, dim as u32, eps, do_act_quant,
                    );
                });

                let part_u = d.new_buffer(t * 25 * 4).unwrap();
                let pre_u = d.new_buffer(t * 4 * 4).unwrap();
                let post_u = d.new_buffer(t * 4 * 4).unwrap();
                let comb_u = d.new_buffer(t * 16 * 4).unwrap();
                let y_u = d.new_buffer(t * dim * 2).unwrap();
                let yq_u = d.new_buffer_with_bytes(&yq_init).unwrap();
                run_gpu(&q, |enc| {
                    k.hc_mix_sinkhorn_fast(
                        enc, &hb, &fnb, &sb, &bb, &part_u,
                        &pre_u, &post_u, &comb_u,
                        t as u32, dim as u32, eps,
                    );
                    enc.memory_barrier_buffers();
                    k.hc_pre_norm_bf16(
                        enc, &hb, &pib, &nwb, &y_u, Some(&yq_u),
                        t as u32, dim as u32, do_act_quant,
                    );
                });

                let what = format!("hc batch T={t} quant={do_act_quant}");
                assert_close(
                    &decode_bf16(y_f.as_bytes()),
                    &decode_bf16(y_u.as_bytes()),
                    1e-3,
                    &format!("{what} y"),
                );
                assert_close(
                    &decode_bf16(yq_f.as_bytes()),
                    &decode_bf16(yq_u.as_bytes()),
                    1e-3,
                    &format!("{what} yq"),
                );
                assert_close(
                    &decode_f32(pre_f.as_bytes()),
                    &decode_f32(pre_u.as_bytes()),
                    1e-3,
                    &format!("{what} pre"),
                );
                assert_close(
                    &decode_f32(post_f.as_bytes()),
                    &decode_f32(post_u.as_bytes()),
                    1e-3,
                    &format!("{what} post"),
                );
                assert_close(
                    &decode_f32(comb_f.as_bytes()),
                    &decode_f32(comb_u.as_bytes()),
                    1e-3,
                    &format!("{what} comb"),
                );
            }
        }
    }

    #[test]
    fn hc_mix_dot_batch_split_matches_t1_and_unfused_t6() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 6usize;
        let dim = 64usize;
        let eps = 1e-6f32;
        let seed = 2310u32;
        let h = lcg_f32(t * 4 * dim, seed, 0.5);
        let fn_w = lcg_f32(24 * 4 * dim, seed + 1, 0.2);
        let scale = vec![0.5f32, 0.25, 0.75];
        let base = lcg_f32(24, seed + 2, 0.3);
        let pre_in = lcg_f32(t * 4, seed + 3, 0.2);
        let norm_w = lcg_f32(dim, seed + 4, 0.5);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
        let fnb = d.new_buffer_with_bytes(&encode_f32(&fn_w)).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&scale)).unwrap();
        let bb = d.new_buffer_with_bytes(&encode_f32(&base)).unwrap();
        let pib = d.new_buffer_with_bytes(&encode_f32(&pre_in)).unwrap();
        let nwb = d.new_buffer_with_bytes(&encode_bf16(&norm_w)).unwrap();

        // Direct partial parity: weight-sharing batch kernel vs per-row
        // hc_mix_dot_t1_split launched with grid (100, t, 1).
        let part_batch = d.new_buffer(t * 100 * 4).unwrap();
        run_gpu(&q, |enc| {
            enc.set_pipeline(&k.hc_mix_dot_batch_split);
            enc.set_buffer(0, &hb, 0);
            enc.set_buffer(1, &fnb, 0);
            enc.set_buffer(2, &part_batch, 0);
            enc.set_bytes(3, &(dim as u32).to_le_bytes());
            enc.set_bytes(4, &(t as u32).to_le_bytes());
            enc.dispatch_threadgroups((100, 1, 1), (512, 1, 1));
        });
        let part_t1 = d.new_buffer(t * 100 * 4).unwrap();
        run_gpu(&q, |enc| {
            enc.set_pipeline(&k.hc_mix_dot_t1_split);
            enc.set_buffer(0, &hb, 0);
            enc.set_buffer(1, &fnb, 0);
            enc.set_buffer(2, &part_t1, 0);
            enc.set_bytes(3, &(dim as u32).to_le_bytes());
            enc.set_buffer(4, &pib, 0);
            enc.dispatch_threadgroups((100, t, 1), (512, 1, 1));
        });
        assert_eq!(
            part_batch.as_bytes(),
            part_t1.as_bytes(),
            "T=6 batch partials vs t1_split partials"
        );

        // End-to-end fused batch path (dispatches hc_mix_dot_batch_split)
        // vs unfused reference.
        let yq_init = encode_bf16(&vec![0.75f32; t * dim]);
        let part_f = d.new_buffer(t * 105 * 4).unwrap();
        let pre_f = d.new_buffer(t * 4 * 4).unwrap();
        let post_f = d.new_buffer(t * 4 * 4).unwrap();
        let comb_f = d.new_buffer(t * 16 * 4).unwrap();
        let y_f = d.new_buffer(t * dim * 2).unwrap();
        let yq_f = d.new_buffer_with_bytes(&yq_init).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_pre_norm_batch_bf16(
                enc, &hb, &fnb, &sb, &bb, &pib, &nwb, &part_f,
                &pre_f, &post_f, &comb_f, &y_f, &yq_f,
                t as u32, dim as u32, eps, true,
            );
        });
        let part_u = d.new_buffer(t * 25 * 4).unwrap();
        let pre_u = d.new_buffer(t * 4 * 4).unwrap();
        let post_u = d.new_buffer(t * 4 * 4).unwrap();
        let comb_u = d.new_buffer(t * 16 * 4).unwrap();
        let y_u = d.new_buffer(t * dim * 2).unwrap();
        let yq_u = d.new_buffer_with_bytes(&yq_init).unwrap();
        run_gpu(&q, |enc| {
            k.hc_mix_sinkhorn_fast(
                enc, &hb, &fnb, &sb, &bb, &part_u,
                &pre_u, &post_u, &comb_u,
                t as u32, dim as u32, eps,
            );
            enc.memory_barrier_buffers();
            k.hc_pre_norm_bf16(
                enc, &hb, &pib, &nwb, &y_u, Some(&yq_u),
                t as u32, dim as u32, true,
            );
        });
        assert_close(
            &decode_f32(pre_f.as_bytes()),
            &decode_f32(pre_u.as_bytes()),
            1e-3,
            "hc batch T=6 pre",
        );
        assert_close(
            &decode_f32(post_f.as_bytes()),
            &decode_f32(post_u.as_bytes()),
            1e-3,
            "hc batch T=6 post",
        );
        assert_close(
            &decode_f32(comb_f.as_bytes()),
            &decode_f32(comb_u.as_bytes()),
            1e-3,
            "hc batch T=6 comb",
        );
        assert_close(
            &decode_bf16(y_f.as_bytes()),
            &decode_bf16(y_u.as_bytes()),
            1e-3,
            "hc batch T=6 y",
        );
        assert_close(
            &decode_bf16(yq_f.as_bytes()),
            &decode_bf16(yq_u.as_bytes()),
            1e-3,
            "hc batch T=6 yq",
        );
    }

    fn scattered_ids(count: usize, vocab: usize) -> Vec<usize> {
        let mut ids = Vec::with_capacity(count);
        for i in 0..count {
            let id = (i * 1009 + 37) % vocab;
            assert!(!ids.contains(&id), "scattered id collision");
            ids.push(id);
        }
        ids
    }

    // Full-vocabulary CPU reference matching bf-engine
    // sampling.rs::logits_to_probs order: temperature scale -> top_k (before
    // softmax) -> f64 softmax -> top_p -> min_p -> renormalize.
    fn cpu_filtered_distribution(
        logits: &[f32],
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
    ) -> Vec<(u32, f32)> {
        let n = logits.len();
        let inv_temp = 1.0f32 / temperature;
        let mut scaled: Vec<f32> = logits
            .iter()
            .map(|&raw| {
                if raw.is_finite() {
                    let s = raw * inv_temp;
                    if s.is_finite() { s } else { f32::NEG_INFINITY }
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();

        if top_k > 0 && (top_k as usize) < n {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                scaled[b].total_cmp(&scaled[a]).then_with(|| a.cmp(&b))
            });
            for &idx in &order[top_k as usize..] {
                scaled[idx] = f32::NEG_INFINITY;
            }
        }

        let max_val = scaled
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; n];
        let mut sum = 0.0f64;
        for (i, &v) in scaled.iter().enumerate() {
            if v == f32::NEG_INFINITY {
                continue;
            }
            let e = ((v - max_val) as f64).exp();
            probs[i] = e as f32;
            sum += e;
        }
        if sum <= 0.0 || !sum.is_finite() {
            probs.fill(0.0);
            probs[0] = 1.0;
        } else {
            for p in &mut probs {
                *p = (*p as f64 / sum) as f32;
            }
        }

        if top_p < 1.0 {
            let threshold = top_p.max(0.0) as f64;
            let mut order: Vec<usize> =
                (0..n).filter(|&i| probs[i] > 0.0).collect();
            order.sort_by(|&a, &b| {
                probs[b]
                    .partial_cmp(&probs[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let mut keep = vec![false; n];
            let mut cumulative = 0.0f64;
            let mut kept = 0usize;
            for &idx in &order {
                if kept == 0 || cumulative < threshold {
                    keep[idx] = true;
                    kept += 1;
                    cumulative += probs[idx] as f64;
                } else {
                    break;
                }
            }
            for (i, p) in probs.iter_mut().enumerate() {
                if !keep[i] {
                    *p = 0.0;
                }
            }
        }

        if min_p > 0.0 && min_p.is_finite() {
            let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
            let cutoff = max_prob * min_p;
            for p in &mut probs {
                if *p < cutoff {
                    *p = 0.0;
                }
            }
        }

        let total: f64 = probs.iter().map(|&p| p as f64).sum();
        if total > 0.0 && total.is_finite() {
            for p in &mut probs {
                *p = (*p as f64 / total) as f32;
            }
        } else {
            probs.fill(0.0);
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in scaled.iter().enumerate() {
                if i == 0 || v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            probs[best_idx] = 1.0;
        }

        let mut support: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .filter(|(_, p)| **p > 0.0)
            .map(|(i, &p)| (i as u32, p))
            .collect();
        support.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        support
    }

    #[allow(clippy::too_many_arguments)]
    fn check_sample_topk_nucleus(
        d: &Device,
        q: &CommandQueue,
        k: &DeepSeekKernels,
        logits: &[f32],
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        what: &str,
    ) {
        let limit = bf_models::deepseek_v41::kernels::DSPARK_SPARSE_Q_K;
        let support =
            cpu_filtered_distribution(logits, temperature, top_k, top_p, min_p);
        assert!(!support.is_empty(), "{what}: empty support");
        assert!(
            support.len() <= limit,
            "{what}: CPU support {} > {limit}",
            support.len()
        );

        // Pick a uniform squarely inside a CDF interval so the sampled token
        // is robust to f32-vs-f64 probability rounding.
        let target = support.len() / 2;
        let cdf_before: f64 =
            support[..target].iter().map(|x| x.1 as f64).sum();
        let mid = cdf_before + support[target].1 as f64 * 0.5;
        let u = (mid as f32).clamp(0.0, 1.0 - 1e-6);
        let uniforms = d
            .new_buffer_with_bytes(&encode_f32(&[0.125, u, 0.75]))
            .unwrap();
        let logitsb = d.new_buffer_with_bytes(&encode_f32(logits)).unwrap();
        let slot = 1usize;
        let qrow = 2usize;
        let nrows = 3usize;
        let tokens_init = vec![0xDEADBEEFu32; 4];
        let tokensb = d
            .new_buffer_with_bytes(&encode_u32(&tokens_init))
            .unwrap();
        let len_init = vec![0xDEADBEEFu32; nrows];
        let lenb = d.new_buffer_with_bytes(&encode_u32(&len_init)).unwrap();
        let q_ids_init = vec![0xDEADBEEFu32; nrows * limit];
        let q_idsb = d
            .new_buffer_with_bytes(&encode_u32(&q_ids_init))
            .unwrap();
        let q_probs_init = vec![f32::NAN; nrows * limit];
        let q_probsb = d
            .new_buffer_with_bytes(&encode_f32(&q_probs_init))
            .unwrap();
        run_gpu(q, |enc| {
            k.sample_topk_nucleus_f32(
                enc,
                &logitsb,
                &tokensb,
                &q_idsb,
                &q_probsb,
                &lenb,
                logits.len() as u32,
                slot as u32,
                qrow as u32,
                temperature,
                top_k,
                top_p,
                min_p,
                &uniforms,
                1,
            );
        });

        let toks = decode_u32(tokensb.as_bytes());
        assert_eq!(toks[slot], support[target].0, "{what}: sampled token");
        assert_eq!(toks[0], 0xDEADBEEF, "{what}: token slot untouched");
        let lens = decode_u32(lenb.as_bytes());
        assert_eq!(lens[qrow] as usize, support.len(), "{what}: q_len");
        assert_eq!(lens[0], 0xDEADBEEF, "{what}: len row untouched");
        let q_ids = decode_u32(q_idsb.as_bytes());
        let q_probs = decode_f32(q_probsb.as_bytes());
        let base = qrow * limit;
        let ref_ids: Vec<u32> = support.iter().map(|x| x.0).collect();
        let ref_probs: Vec<f32> = support.iter().map(|x| x.1).collect();
        assert_eq!(
            &q_ids[base..base + ref_ids.len()],
            ref_ids.as_slice(),
            "{what}: q_ids"
        );
        let diff = max_abs_diff(
            &q_probs[base..base + ref_probs.len()],
            &ref_probs,
        );
        assert!(diff < 1e-5, "{what}: probs max_abs_diff={diff}");
        assert!(
            q_ids[base + ref_ids.len()..base + limit]
                .iter()
                .all(|&id| id == 0),
            "{what}: tail ids not zero"
        );
        assert!(
            q_probs[base + ref_probs.len()..base + limit]
                .iter()
                .all(|&p| p == 0.0),
            "{what}: tail probs not zero"
        );
        assert!(
            q_ids[..base].iter().all(|&id| id == 0xDEADBEEF)
                && q_ids[base + limit..]
                    .iter()
                    .all(|&id| id == 0xDEADBEEF),
            "{what}: untouched q_id rows"
        );
        assert!(
            q_probs[..base].iter().all(|p| p.is_nan())
                && q_probs[base + limit..].iter().all(|p| p.is_nan()),
            "{what}: untouched q_prob rows"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_target_row_matches(
        row: usize,
        out_ids: &[u32],
        out_probs: &[f32],
        out_len: &[u32],
        out_exact: &[u32],
        row_logits: &[f32],
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        what: &str,
    ) {
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let support = cpu_filtered_distribution(
            row_logits, temperature, top_k, top_p, min_p,
        );
        assert!(!support.is_empty(), "{what}: empty support");
        assert!(
            support.len() <= limit,
            "{what}: CPU support {} > {limit}",
            support.len()
        );
        assert_eq!(out_exact[row], 1, "{what}: expected exact=1");
        assert_eq!(out_len[row] as usize, support.len(), "{what}: len");
        let base = row * limit;
        let got_ids = &out_ids[base..base + limit];
        let got_probs = &out_probs[base..base + limit];
        let ref_ids: Vec<u32> = support.iter().map(|x| x.0).collect();
        let ref_probs: Vec<f32> = support.iter().map(|x| x.1).collect();
        assert_eq!(
            &got_ids[..ref_ids.len()],
            ref_ids.as_slice(),
            "{what}: ids"
        );
        let diff = max_abs_diff(&got_probs[..ref_probs.len()], &ref_probs);
        assert!(diff < 1e-5, "{what}: max_abs_diff={diff} >= 1e-5");
        assert!(
            got_ids[ref_ids.len()..].iter().all(|&id| id == 0),
            "{what}: tail ids not zero"
        );
        assert!(
            got_probs[ref_ids.len()..].iter().all(|&p| p == 0.0),
            "{what}: tail probs not zero"
        );
        let sum: f32 = got_probs[..ref_ids.len()].iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "{what}: renormalized sum={sum}"
        );
    }

    /// Same per-row comparison as [`assert_target_row_matches`] without
    /// requiring `out_exact == 1` (used for rows that deliberately exercise
    /// the CPU-fallback flag while still checking the produced support).
    #[allow(clippy::too_many_arguments)]
    fn assert_target_row_support_matches(
        row: usize,
        out_ids: &[u32],
        out_probs: &[f32],
        out_len: &[u32],
        row_logits: &[f32],
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        what: &str,
    ) {
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let support = cpu_filtered_distribution(
            row_logits, temperature, top_k, top_p, min_p,
        );
        assert!(!support.is_empty(), "{what}: empty support");
        assert!(
            support.len() <= limit,
            "{what}: CPU support {} > {limit}",
            support.len()
        );
        assert_eq!(out_len[row] as usize, support.len(), "{what}: len");
        let base = row * limit;
        let got_ids = &out_ids[base..base + limit];
        let got_probs = &out_probs[base..base + limit];
        let ref_ids: Vec<u32> = support.iter().map(|x| x.0).collect();
        let ref_probs: Vec<f32> = support.iter().map(|x| x.1).collect();
        assert_eq!(
            &got_ids[..ref_ids.len()],
            ref_ids.as_slice(),
            "{what}: ids"
        );
        let diff = max_abs_diff(&got_probs[..ref_probs.len()], &ref_probs);
        assert!(diff < 1e-5, "{what}: max_abs_diff={diff} >= 1e-5");
        assert!(
            got_ids[ref_ids.len()..].iter().all(|&id| id == 0),
            "{what}: tail ids not zero"
        );
        assert!(
            got_probs[ref_ids.len()..].iter().all(|&p| p == 0.0),
            "{what}: tail probs not zero"
        );
    }

    #[test]
    fn sampling_markov_head_add_f32_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;
        let rank = 64usize;
        let embed = lcg_f32(rank, 9001, 0.25);
        let head = lcg_f32(vocab * rank, 9002, 0.1);
        let mut base = lcg_f32(vocab, 9003, 1.5);
        base[12345] = f32::NAN;
        base[vocab - 7] = f32::NAN;

        let embed_q = decode_bf16(&encode_bf16(&embed));
        let head_q = decode_bf16(&encode_bf16(&head));
        let mut want = vec![0.0f32; vocab];
        for v in 0..vocab {
            let row = &head_q[v * rank..(v + 1) * rank];
            let mut dot = 0.0f32;
            for j in 0..rank {
                dot += embed_q[j] * row[j];
            }
            let raw = base[v] + dot;
            want[v] = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        }

        let embedb = d.new_buffer_with_bytes(&encode_bf16(&embed)).unwrap();
        let headb = d.new_buffer_with_bytes(&encode_bf16(&head)).unwrap();
        let mut base_bytes = vec![0u8; 16];
        base_bytes.extend_from_slice(&encode_f32(&base));
        let baseb = d.new_buffer_with_bytes(&base_bytes).unwrap();
        let outb = d.new_buffer(vocab * 4).unwrap();
        run_gpu(&q, |enc| {
            k.markov_head_add_f32(
                enc,
                &embedb,
                &headb,
                &baseb,
                16,
                &outb,
                vocab as u32,
                rank as u32,
            );
        });
        let got = decode_f32(outb.as_bytes());
        assert_eq!(got.len(), want.len());
        let mut max_finite_diff = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if w == f32::NEG_INFINITY {
                assert_eq!(g, f32::NEG_INFINITY, "NaN mapping at {i}");
            } else if w.is_finite() {
                assert!(g.is_finite(), "non-finite output at {i}");
                max_finite_diff = max_finite_diff.max((g - w).abs());
            }
        }
        assert!(
            max_finite_diff < 1e-3,
            "markov_head_add_f32 max_abs_diff={max_finite_diff}"
        );

        // Non-multiple-of-8 rank exercises the scalar tail path.
        let small_vocab = 257usize;
        let tail_rank = 13usize;
        let t_embed = lcg_f32(tail_rank, 9010, 0.3);
        let t_head = lcg_f32(small_vocab * tail_rank, 9011, 0.2);
        let t_base = lcg_f32(small_vocab, 9012, 0.5);
        let t_embed_q = decode_bf16(&encode_bf16(&t_embed));
        let t_head_q = decode_bf16(&encode_bf16(&t_head));
        let mut t_want = vec![0.0f32; small_vocab];
        for v in 0..small_vocab {
            let mut dot = 0.0f32;
            for j in 0..tail_rank {
                dot += t_embed_q[j] * t_head_q[v * tail_rank + j];
            }
            t_want[v] = t_base[v] + dot;
        }
        let t_embedb = d
            .new_buffer_with_bytes(&encode_bf16(&t_embed))
            .unwrap();
        let t_headb = d
            .new_buffer_with_bytes(&encode_bf16(&t_head))
            .unwrap();
        let t_baseb = d.new_buffer_with_bytes(&encode_f32(&t_base)).unwrap();
        let t_outb = d.new_buffer(small_vocab * 4).unwrap();
        run_gpu(&q, |enc| {
            k.markov_head_add_f32(
                enc,
                &t_embedb,
                &t_headb,
                &t_baseb,
                0,
                &t_outb,
                small_vocab as u32,
                tail_rank as u32,
            );
        });
        assert_close(
            &decode_f32(t_outb.as_bytes()),
            &t_want,
            1e-4,
            "markov_head_add_f32 tail rank",
        );
    }

    #[test]
    fn sampling_sample_topk_nucleus_f32_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;

        // All top-128 tokens clustered at IDs 0..127 (all tied), proving zero
        // clustering bias and correct lower-id tie breaking.
        let mut clustered = vec![-20.0f32; vocab];
        for v in 0..128usize {
            clustered[v] = 5.0;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &clustered,
            1.0,
            0,
            0.95,
            0.0,
            "clustered top-128 IDs 0..127",
        );

        // Full top-512 support (DSPARK_SPARSE_Q_K = 512): all 512 tokens
        // clustered at IDs 0..511 with top_k = 512 must be preserved exactly.
        let mut clustered512 = vec![-20.0f32; vocab];
        for v in 0..512usize {
            clustered512[v] = 5.0;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &clustered512,
            1.0,
            512,
            1.0,
            0.0,
            "clustered top-512 IDs 0..511",
        );

        // Scattered top tokens across the full 129,280 vocabulary.
        let mut scattered = vec![-25.0f32; vocab];
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            scattered[id] = 8.0 - 0.09 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &scattered,
            1.0,
            0,
            0.95,
            0.0,
            "scattered temp=1.0 top_p=0.95",
        );
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &scattered,
            0.7,
            40,
            0.95,
            0.05,
            "scattered temp=0.7 top_k=40 min_p=0.05",
        );
    }

    #[test]
    fn sampling_extract_target_topk_nucleus_f32_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;
        let t = 7usize;
        let mut logits = vec![0.0f32; t * vocab];

        // Row 0: peaked, scattered top tokens, spacing 0.05.
        logits[0..vocab].fill(-60.0);
        for (i, &id) in scattered_ids(700, vocab).iter().enumerate() {
            logits[id] = 6.0 - 0.05 * i as f32;
        }

        // Row 1: peaked, scattered top tokens, spacing 0.055.
        logits[vocab..2 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(700, vocab).iter().enumerate() {
            logits[vocab + id] = 5.0 - 0.055 * i as f32;
        }

        // Row 2: top_k = 40 exactness / renormalization row.
        logits[2 * vocab..3 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(600, vocab).iter().enumerate() {
            logits[2 * vocab + id] = 8.0 - 0.05 * i as f32;
        }

        // Row 3: flat uniform row -> cutoff overflow -> CPU fallback.
        logits[3 * vocab..4 * vocab].fill(0.0);

        // Row 4: all top-512 tokens clustered in IDs 0..511.
        logits[4 * vocab..5 * vocab].fill(-20.0);
        for v in 0..512usize {
            logits[4 * vocab + v] = 4.0;
        }

        // Row 5: min_p exactness condition (top_p disabled, min_p=0.05).
        logits[5 * vocab..6 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(600, vocab).iter().enumerate() {
            logits[5 * vocab + id] = 7.0 - 0.06 * i as f32;
        }

        // Row 6: all top-1024 tokens clustered in IDs 0..1023.
        logits[6 * vocab..7 * vocab].fill(-20.0);
        for v in 0..1024usize {
            logits[6 * vocab + v] = 4.0;
        }

        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let run_extract =
            |temperature: f32, top_k: u32, top_p: f32, min_p: f32| {
                let out_ids = d.new_buffer(t * limit * 4).unwrap();
                let out_probs = d.new_buffer(t * limit * 4).unwrap();
                let out_len = d.new_buffer(t * 4).unwrap();
                let out_exact = d.new_buffer(t * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.extract_target_topk_nucleus_f32(
                        enc,
                        &logitsb,
                        &out_ids,
                        &out_probs,
                        &out_len,
                        &out_exact,
                        t as u32,
                        vocab as u32,
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                    );
                });
                (
                    decode_u32(out_ids.as_bytes()),
                    decode_f32(out_probs.as_bytes()),
                    decode_u32(out_len.as_bytes()),
                    decode_u32(out_exact.as_bytes()),
                )
            };

        // Launch 1: temp=1.0, top_p=0.95, top_k=0, min_p=0.
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 0.95, 0.0);
        assert_target_row_matches(
            0,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[0..vocab],
            1.0,
            0,
            0.95,
            0.0,
            "row0 peaked temp=1 top_p=0.95",
        );
        assert_target_row_matches(
            1,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[vocab..2 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "row1 peaked temp=1 top_p=0.95",
        );
        assert_target_row_matches(
            4,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[4 * vocab..5 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "row4 clustered top_p=0.95",
        );

        // Launch 2: top_k=40, top_p=0.95.
        let (ids, probs, lens, exact) = run_extract(1.0, 40, 0.95, 0.0);
        assert_target_row_matches(
            2,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[2 * vocab..3 * vocab],
            1.0,
            40,
            0.95,
            0.0,
            "row2 top_k=40 top_p=0.95",
        );

        // Launch 3: flat uniform row with temp=2.0/top_p=0.95/top_k=0 must
        // signal CPU fallback (exact = 0).
        let (_ids, _probs, _lens, exact) = run_extract(2.0, 0, 0.95, 0.0);
        assert_eq!(
            exact[3], 0,
            "flat uniform row must signal CPU fallback"
        );

        // Launch 4: clustered row with top_k=512 keeps every top-512 token.
        let (ids, probs, lens, exact) = run_extract(1.0, 512, 1.0, 0.0);
        assert_target_row_matches(
            4,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[4 * vocab..5 * vocab],
            1.0,
            512,
            1.0,
            0.0,
            "row4 clustered top_k=512",
        );
        assert_eq!(lens[4], 512, "row4 should keep all 512 clustered tokens");
        for j in 0..512usize {
            assert_eq!(
                ids[4 * limit + j], j as u32,
                "row4 clustered id mismatch at {j}"
            );
        }

        // Launch 5: min_p=0.05 with top_p disabled (condition 4).
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 1.0, 0.05);
        assert_target_row_matches(
            5,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[5 * vocab..6 * vocab],
            1.0,
            0,
            1.0,
            0.05,
            "row5 min_p=0.05 top_p=1.0",
        );

        // Launch 6: clustered row with top_k=1024 keeps every top-1024 token
        // (TARGET_SPARSE_P_N = 1024).
        let (ids, probs, lens, exact) = run_extract(1.0, 1024, 1.0, 0.0);
        assert_target_row_matches(
            6,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[6 * vocab..7 * vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "row6 clustered top_k=1024",
        );
        assert_eq!(
            lens[6], 1024,
            "row6 should keep all 1024 clustered tokens"
        );
        for j in 0..1024usize {
            assert_eq!(
                ids[6 * limit + j], j as u32,
                "row6 clustered id mismatch at {j}"
            );
        }
    }

    #[test]
    fn sampling_multistage_sample_full_vocab_and_edge_cases() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;

        // Realistic peaked distribution: >99% of vocab falls in bin 511.
        let mut peaked = vec![-60.0f32; vocab];
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            peaked[id] = 6.0 - 0.05 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &peaked,
            1.0,
            0,
            0.95,
            0.0,
            "full-vocab peaked 99% bin511",
        );

        // Non-finite logits must behave as -INFINITY exactly like CPU.
        let mut mixed = peaked.clone();
        mixed[11] = f32::NAN;
        mixed[vocab - 3] = f32::NEG_INFINITY;
        mixed[vocab - 9] = f32::INFINITY;
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &mixed,
            1.0,
            0,
            0.95,
            0.0,
            "full-vocab peaked NaN/-INF/+INF",
        );

        // Flat uniform: all 129,280 tokens land in bin 0 (<511), and equal
        // scaled logits must break ties by lowest token id.
        let flat = vec![0.0f32; vocab];
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &flat,
            1.0,
            512,
            1.0,
            0.0,
            "full-vocab flat top_k=512",
        );
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &flat,
            1.0,
            0,
            0.003,
            0.0,
            "full-vocab flat top_p=0.003",
        );

        // High-temperature distinct logits: every token is in bin <511 and
        // the cutoff bin overflows 1024-entry staging.
        let hot = lcg_f32(vocab, 0xF00D, 2.0);
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &hot,
            2.0,
            512,
            1.0,
            0.0,
            "full-vocab high-temp top_k=512",
        );
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &hot,
            1.0,
            80,
            0.95,
            0.02,
            "full-vocab high-temp top_k/top_p/min_p",
        );

        // Odd non-multiple-of-4 vocab sizes (sample rows are single-row, but
        // the scalar prefix/tail store paths are still exercised).
        for &small_vocab in &[13usize, 515, 4099] {
            let varied = lcg_f32(
                small_vocab,
                0xABC0 + small_vocab as u32,
                1.5,
            );
            check_sample_topk_nucleus(
                &d,
                &q,
                &k,
                &varied,
                1.0,
                64,
                0.9,
                0.01,
                &format!("odd vocab {small_vocab} varied"),
            );
            let small_flat = vec![0.0f32; small_vocab];
            check_sample_topk_nucleus(
                &d,
                &q,
                &k,
                &small_flat,
                1.0,
                512,
                1.0,
                0.0,
                &format!("odd vocab {small_vocab} flat top_k=512"),
            );
        }

        // All non-finite logits: deterministic token 0 / prob 1 fallback.
        let limit = bf_models::deepseek_v41::kernels::DSPARK_SPARSE_Q_K;
        let check_fallback = |logits: &[f32], what: &str| {
            let logitsb =
                d.new_buffer_with_bytes(&encode_f32(logits)).unwrap();
            let tokensb = d
                .new_buffer_with_bytes(&encode_u32(&[0xDEADBEEFu32; 2]))
                .unwrap();
            let qidsb = d
                .new_buffer_with_bytes(&encode_u32(&vec![
                    0xDEADBEEFu32;
                    limit
                ]))
                .unwrap();
            let qprobsb = d
                .new_buffer_with_bytes(&encode_f32(&vec![f32::NAN; limit]))
                .unwrap();
            let lenb = d
                .new_buffer_with_bytes(&encode_u32(&[0xDEADBEEFu32; 2]))
                .unwrap();
            let uniforms =
                d.new_buffer_with_bytes(&encode_f32(&[0.5])).unwrap();
            run_gpu(&q, |enc| {
                k.sample_topk_nucleus_f32(
                    enc,
                    &logitsb,
                    &tokensb,
                    &qidsb,
                    &qprobsb,
                    &lenb,
                    logits.len() as u32,
                    0,
                    0,
                    1.0,
                    0,
                    1.0,
                    0.0,
                    &uniforms,
                    0,
                );
            });
            let toks = decode_u32(tokensb.as_bytes());
            assert_eq!(toks[0], 0, "{what}: fallback token");
            let lens = decode_u32(lenb.as_bytes());
            assert_eq!(lens[0], 1, "{what}: fallback len");
            let ids = decode_u32(qidsb.as_bytes());
            let probs = decode_f32(qprobsb.as_bytes());
            assert_eq!(ids[0], 0, "{what}: fallback id0");
            assert_eq!(probs[0], 1.0, "{what}: fallback prob0");
            assert!(
                ids[1..limit].iter().all(|&id| id == 0),
                "{what}: fallback tail ids"
            );
            assert!(
                probs[1..limit].iter().all(|&p| p == 0.0),
                "{what}: fallback tail probs"
            );
        };
        check_fallback(&vec![f32::NAN; vocab], "all NaN");
        check_fallback(&vec![f32::NEG_INFINITY; vocab], "all -INF");
        check_fallback(&vec![f32::INFINITY; vocab], "all +INF");
    }

    #[test]
    fn sampling_multistage_extract_full_vocab_and_edge_cases() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;
        let t = 5usize;
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let mut logits = vec![0.0f32; t * vocab];

        // Row 0: realistic peaked, >99% of vocab in bin 511.
        logits[0..vocab].fill(-60.0);
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            logits[id] = 6.0 - 0.05 * i as f32;
        }

        // Row 1: high-temp flat-ish background at -10 (>1024 tokens in
        // bin <511) with 600 skewed top tokens.
        logits[vocab..2 * vocab].fill(-10.0);
        for (i, &id) in scattered_ids(600, vocab).iter().enumerate() {
            logits[vocab + id] = 6.0 - 0.02 * i as f32;
        }

        // Row 2: high-temperature distinct logits, all in bins <511 with
        // value-distinct overflow inside the cutoff bin (scattered top 1100
        // tokens at spacing 0.002, background -20 -> delta 30 < 31.9375).
        logits[2 * vocab..3 * vocab].fill(-20.0);
        for (i, &id) in scattered_ids(1100, vocab).iter().enumerate() {
            logits[2 * vocab + id] = 10.0 - 0.002 * i as f32;
        }

        // Row 3: flat uniform row (must keep signalling CPU fallback).
        logits[3 * vocab..4 * vocab].fill(0.0);

        // Row 4: all non-finite row (deterministic token 0 fallback).
        logits[4 * vocab..5 * vocab].fill(f32::NAN);
        for idx in (0..vocab).step_by(97) {
            logits[4 * vocab + idx] = f32::NEG_INFINITY;
        }

        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let run_extract =
            |temperature: f32, top_k: u32, top_p: f32, min_p: f32| {
                let out_ids = d.new_buffer(t * limit * 4).unwrap();
                let out_probs = d.new_buffer(t * limit * 4).unwrap();
                let out_len = d.new_buffer(t * 4).unwrap();
                let out_exact = d.new_buffer(t * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.extract_target_topk_nucleus_f32(
                        enc,
                        &logitsb,
                        &out_ids,
                        &out_probs,
                        &out_len,
                        &out_exact,
                        t as u32,
                        vocab as u32,
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                    );
                });
                (
                    decode_u32(out_ids.as_bytes()),
                    decode_f32(out_probs.as_bytes()),
                    decode_u32(out_len.as_bytes()),
                    decode_u32(out_exact.as_bytes()),
                )
            };

        // Launch 1: temp=1.0, top_p=0.95, top_k=0, min_p=0.
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 0.95, 0.0);
        assert_target_row_matches(
            0,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[0..vocab],
            1.0,
            0,
            0.95,
            0.0,
            "full-vocab row0 peaked bin511",
        );
        assert_target_row_matches(
            1,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[vocab..2 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "full-vocab row1 high-temp bin<511",
        );
        assert_target_row_matches(
            4,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[4 * vocab..5 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "full-vocab row4 all-nonfinite",
        );
        assert_eq!(
            exact[3], 0,
            "full-vocab flat uniform row must signal CPU fallback"
        );

        // Launch 2: top_k=1024 on the high-temp distinct row. The legacy
        // exactness formula flags fallback (support exceeds complete cutoff
        // bins), but the staged top-1024 must still match CPU exactly.
        let (ids, probs, lens, exact) = run_extract(1.0, 1024, 1.0, 0.0);
        assert_eq!(
            exact[2], 0,
            "full-vocab high-temp top_k=1024 exact flag semantics"
        );
        assert_target_row_support_matches(
            2,
            &ids,
            &probs,
            &lens,
            &logits[2 * vocab..3 * vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "full-vocab row2 high-temp top_k=1024 support",
        );
    }

    #[test]
    fn sampling_multistage_extract_nan_inf_flags() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;
        let t = 5usize;
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let mut logits = vec![0.0f32; t * vocab];

        // Row 0: all NaN -> exact fallback token 0 (exact = 1).
        logits[0..vocab].fill(f32::NAN);
        // Row 1: all -INF -> exact fallback token 0 (exact = 1).
        logits[vocab..2 * vocab].fill(f32::NEG_INFINITY);
        // Row 2: all +INF -> fallback token 0 but exact = 0.
        logits[2 * vocab..3 * vocab].fill(f32::INFINITY);
        // Row 3: peaked top tokens + NaN/-INF/+INF background. The +INF must
        // force exact = 0 while support matches CPU.
        logits[3 * vocab..4 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(100, vocab).iter().enumerate() {
            logits[3 * vocab + id] = 5.0 - 0.05 * i as f32;
        }
        logits[3 * vocab + 17] = f32::NAN;
        logits[3 * vocab + 23] = f32::NEG_INFINITY;
        logits[3 * vocab + 29] = f32::INFINITY;
        // Row 4: finite logits whose temperature-scaled product overflows to
        // +INFINITY (Audit-Fix-A overflow guard) -> exact = 0.
        logits[4 * vocab..5 * vocab].fill(1.0e30);

        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let run_extract =
            |temperature: f32, top_k: u32, top_p: f32, min_p: f32| {
                let out_ids = d.new_buffer(t * limit * 4).unwrap();
                let out_probs = d.new_buffer(t * limit * 4).unwrap();
                let out_len = d.new_buffer(t * 4).unwrap();
                let out_exact = d.new_buffer(t * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.extract_target_topk_nucleus_f32(
                        enc,
                        &logitsb,
                        &out_ids,
                        &out_probs,
                        &out_len,
                        &out_exact,
                        t as u32,
                        vocab as u32,
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                    );
                });
                (
                    decode_u32(out_ids.as_bytes()),
                    decode_f32(out_probs.as_bytes()),
                    decode_u32(out_len.as_bytes()),
                    decode_u32(out_exact.as_bytes()),
                )
            };

        // Launch 1: temp=1.0 on rows 0..3.
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 0.95, 0.0);
        for row in [0usize, 1] {
            assert_eq!(exact[row], 1, "row{row}: exact flag");
            assert_eq!(lens[row], 1, "row{row}: fallback len");
            let base = row * limit;
            assert_eq!(ids[base], 0, "row{row}: fallback id");
            assert_eq!(probs[base], 1.0, "row{row}: fallback prob");
            assert!(
                ids[base + 1..base + limit].iter().all(|&x| x == 0),
                "row{row}: fallback id tail"
            );
            assert!(
                probs[base + 1..base + limit].iter().all(|&x| x == 0.0),
                "row{row}: fallback prob tail"
            );
        }
        assert_eq!(exact[2], 0, "all +INF row must set exact=0");
        assert_eq!(lens[2], 1, "all +INF row fallback len");
        assert_eq!(ids[2 * limit], 0, "all +INF fallback id");
        assert_eq!(probs[2 * limit], 1.0, "all +INF fallback prob");
        assert_eq!(exact[3], 0, "mixed +INF row must set exact=0");
        assert_target_row_support_matches(
            3,
            &ids,
            &probs,
            &lens,
            &logits[3 * vocab..4 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "mixed NaN/-INF/+INF row support",
        );

        // Launch 2: tiny temperature makes 1e30 * inv_temp overflow to +INF.
        let (ids, probs, lens, exact) =
            run_extract(1.0e-30, 0, 0.95, 0.0);
        assert_eq!(exact[4], 0, "temperature overflow row must set exact=0");
        assert_eq!(lens[4], 1, "temperature overflow fallback len");
        assert_eq!(ids[4 * limit], 0, "temperature overflow fallback id");
        assert_eq!(
            probs[4 * limit], 1.0,
            "temperature overflow fallback prob"
        );
    }

    #[test]
    fn sampling_multistage_extract_odd_vocab_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        for &vocab in &[13usize, 515, 4099] {
            let t = 2usize;
            let mut logits = vec![0.0f32; t * vocab];
            let varied = lcg_f32(
                vocab,
                0xABC0 + vocab as u32,
                1.5,
            );
            logits[..vocab].copy_from_slice(&varied);
            // Row 1 is flat and begins at an odd float offset for 515/4099.
            logits[vocab..].fill(0.0);
            let logitsb =
                d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
            let out_ids = d.new_buffer(t * limit * 4).unwrap();
            let out_probs = d.new_buffer(t * limit * 4).unwrap();
            let out_len = d.new_buffer(t * 4).unwrap();
            let out_exact = d.new_buffer(t * 4).unwrap();
            run_gpu(&q, |enc| {
                k.extract_target_topk_nucleus_f32(
                    enc,
                    &logitsb,
                    &out_ids,
                    &out_probs,
                    &out_len,
                    &out_exact,
                    t as u32,
                    vocab as u32,
                    1.0,
                    64,
                    0.9,
                    0.01,
                );
            });
            let ids = decode_u32(out_ids.as_bytes());
            let probs = decode_f32(out_probs.as_bytes());
            let lens = decode_u32(out_len.as_bytes());
            let exact = decode_u32(out_exact.as_bytes());
            assert_target_row_matches(
                0,
                &ids,
                &probs,
                &lens,
                &exact,
                &logits[..vocab],
                1.0,
                64,
                0.9,
                0.01,
                &format!("odd vocab {vocab} varied row"),
            );
            if vocab <= 515 {
                assert_eq!(exact[1], 1, "odd vocab {vocab}: flat exact flag");
                assert_target_row_matches(
                    1,
                    &ids,
                    &probs,
                    &lens,
                    &exact,
                    &logits[vocab..],
                    1.0,
                    64,
                    0.9,
                    0.01,
                    &format!("odd vocab {vocab} flat row"),
                );
            } else {
                assert_eq!(
                    exact[1], 0,
                    "odd vocab {vocab}: flat overflow exact flag"
                );
                assert_target_row_support_matches(
                    1,
                    &ids,
                    &probs,
                    &lens,
                    &logits[vocab..],
                    1.0,
                    64,
                    0.9,
                    0.01,
                    &format!("odd vocab {vocab} flat support"),
                );
            }
        }

        // t > MAX_EXTRACT_ROWS (32) falls back to the single-TG-per-row path.
        let vocab = 515usize;
        let t = 33usize;
        let varied = lcg_f32(vocab, 0xABC0 + vocab as u32, 1.5);
        let mut logits = vec![0.0f32; t * vocab];
        for row in 0..t {
            logits[row * vocab..(row + 1) * vocab].copy_from_slice(&varied);
        }
        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let out_ids = d.new_buffer(t * limit * 4).unwrap();
        let out_probs = d.new_buffer(t * limit * 4).unwrap();
        let out_len = d.new_buffer(t * 4).unwrap();
        let out_exact = d.new_buffer(t * 4).unwrap();
        run_gpu(&q, |enc| {
            k.extract_target_topk_nucleus_f32(
                enc,
                &logitsb,
                &out_ids,
                &out_probs,
                &out_len,
                &out_exact,
                t as u32,
                vocab as u32,
                1.0,
                64,
                0.9,
                0.01,
            );
        });
        let ids = decode_u32(out_ids.as_bytes());
        let probs = decode_f32(out_probs.as_bytes());
        let lens = decode_u32(out_len.as_bytes());
        let exact = decode_u32(out_exact.as_bytes());
        for row in [0usize, t - 1] {
            assert_target_row_matches(
                row,
                &ids,
                &probs,
                &lens,
                &exact,
                &logits[row * vocab..(row + 1) * vocab],
                1.0,
                64,
                0.9,
                0.01,
                &format!("t>MAX_EXTRACT_ROWS fallback row {row}"),
            );
        }
    }

    #[test]
    fn sampling_multistage_fast_direct_collect_and_indirect_dispatch() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;

        // ---- Draft sampling (sample_topk_nucleus_f32) --------------------
        // Fast direct-collect A2: peaked row with n_lt511 = 60 < target_count
        // whose bin<511 mass confines the top_p=0.95 nucleus.
        let mut peaked_small = vec![-60.0f32; vocab];
        for (i, &id) in scattered_ids(60, vocab).iter().enumerate() {
            peaked_small[id] = 6.0 - 0.04 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &peaked_small,
            1.0,
            0,
            0.95,
            0.0,
            "fast direct-collect A2 peaked n_lt511=60",
        );

        // Fast direct-collect A1: n_lt511 = 700 >= target_count (512).
        let mut peaked_mid = vec![-60.0f32; vocab];
        for (i, &id) in scattered_ids(700, vocab).iter().enumerate() {
            peaked_mid[id] = 5.0 - 0.006 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &peaked_mid,
            1.0,
            0,
            0.95,
            0.0,
            "fast direct-collect A1 n_lt511=700",
        );

        // Slow-path indirect dispatch: top_p = 1.0 disables A2 with
        // n_lt511 = 300 < target_count. All other tokens are -INF so CPU
        // support is exactly the 300 finite tokens.
        let mut peaked_neginf = vec![f32::NEG_INFINITY; vocab];
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            peaked_neginf[id] = 6.0 - 0.02 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &peaked_neginf,
            1.0,
            0,
            1.0,
            0.0,
            "slow indirect top_p=1.0 n_lt511=300",
        );

        // Slow-path radix refine: every token lands in bin < 511
        // (n_lt511 = vocab > STAGE), overflowing 1024-entry staging.
        let hot = lcg_f32(vocab, 0x5EED, 2.0);
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &hot,
            2.0,
            512,
            1.0,
            0.0,
            "slow indirect high-temp top_k=512",
        );

        // ---- Target extraction (extract_target_topk_nucleus_f32) ---------
        let t = 5usize;
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let mut logits = vec![0.0f32; t * vocab];

        // Row 0: fast A2, 60 bin<511 tokens.
        logits[0..vocab].fill(-60.0);
        for (i, &id) in scattered_ids(60, vocab).iter().enumerate() {
            logits[id] = 6.0 - 0.04 * i as f32;
        }

        // Row 1: fast A2, 200 bin<511 tokens.
        logits[vocab..2 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(200, vocab).iter().enumerate() {
            logits[vocab + id] = 6.0 - 0.02 * i as f32;
        }

        // Row 2: fast A1, n_lt511 = 1024 == TARGET_SPARSE_P_N.
        logits[2 * vocab..3 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(1024, vocab).iter().enumerate() {
            logits[2 * vocab + id] = 6.0 - 0.01 * i as f32;
        }

        // Row 3: slow path, high-temp n_lt511 = vocab > STAGE. The 1024-token
        // histogram cutoff falls in the 128,980-token background bin 480,
        // overflowing staging capacity and triggering 3-pass radix refine.
        logits[3 * vocab..4 * vocab].fill(-20.0);
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            logits[3 * vocab + id] = 10.0 - 0.1 * i as f32;
        }

        // Row 4: peaked n_lt511 = 300 with -INF tail. Fast A2 at top_p=0.95,
        // slow indirect dispatch at top_p=1.0.
        logits[4 * vocab..5 * vocab].fill(f32::NEG_INFINITY);
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            logits[4 * vocab + id] = 6.0 - 0.02 * i as f32;
        }

        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let run_extract =
            |temperature: f32, top_k: u32, top_p: f32, min_p: f32| {
                let out_ids = d.new_buffer(t * limit * 4).unwrap();
                let out_probs = d.new_buffer(t * limit * 4).unwrap();
                let out_len = d.new_buffer(t * 4).unwrap();
                let out_exact = d.new_buffer(t * 4).unwrap();
                run_gpu(&q, |enc| {
                    k.extract_target_topk_nucleus_f32(
                        enc,
                        &logitsb,
                        &out_ids,
                        &out_probs,
                        &out_len,
                        &out_exact,
                        t as u32,
                        vocab as u32,
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                    );
                });
                (
                    decode_u32(out_ids.as_bytes()),
                    decode_f32(out_probs.as_bytes()),
                    decode_u32(out_len.as_bytes()),
                    decode_u32(out_exact.as_bytes()),
                )
            };

        // Launch 1: mixed fast/slow rows in one batch. Rows 0, 1, 2, 4 take
        // the fast direct-collect path (exact = 1); row 3 forces the indirect
        // slow-path refine/stage3 kernels while fast rows stay untouched.
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 0.95, 0.0);
        assert_target_row_matches(
            0,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[0..vocab],
            1.0,
            0,
            0.95,
            0.0,
            "extract fast A2 n_lt511=60",
        );
        assert_target_row_matches(
            1,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[vocab..2 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "extract fast A2 n_lt511=200",
        );
        assert_target_row_matches(
            2,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[2 * vocab..3 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "extract fast A1 n_lt511=1024",
        );
        assert_target_row_matches(
            3,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[3 * vocab..4 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "extract slow radix refine n_lt511=vocab",
        );
        assert_target_row_matches(
            4,
            &ids,
            &probs,
            &lens,
            &exact,
            &logits[4 * vocab..5 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "extract fast A2 n_lt511=300 -INF tail",
        );

        // Launch 2: top_p = 1.0 disables A2, forcing row 4 (n_lt511 = 300 <
        // target_count = 1024) onto the slow indirect path. The produced
        // support still matches CPU exactly while the legacy exactness flag
        // requests the host full-vocab fallback.
        let (ids, probs, lens, exact) = run_extract(1.0, 0, 1.0, 0.0);
        assert_eq!(
            exact[4], 0,
            "row4 slow top_p=1.0 exactness flag semantics"
        );
        assert_target_row_support_matches(
            4,
            &ids,
            &probs,
            &lens,
            &logits[4 * vocab..5 * vocab],
            1.0,
            0,
            1.0,
            0.0,
            "extract slow indirect top_p=1.0 n_lt511=300",
        );
    }

    #[test]
    fn sampling_slow_fallback_f32_matches_cpu_and_skips_fast_rows() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 129_280usize;

        // ---- Fast-path single-row (indirect args (0,0,0) skipped) --------
        // Peaked A2 row: n_lt511 = 60 < 512 with bin<511 mass confining the
        // top_p=0.95 nucleus, so resolve emits zeroed indirect args.
        let mut fast_row = vec![-60.0f32; vocab];
        for (i, &id) in scattered_ids(60, vocab).iter().enumerate() {
            fast_row[id] = 6.0 - 0.04 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &fast_row,
            1.0,
            0,
            0.95,
            0.0,
            "slow_fallback fast-path skipped row",
        );

        // ---- Slow-path overflow rows (>1024 tokens in bin < 511) ---------
        // Flat uniform: all 129,280 tokens tied in bin 0.
        let flat = vec![0.0f32; vocab];
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &flat,
            1.0,
            512,
            1.0,
            0.0,
            "slow_fallback flat overflow row",
        );
        // High-temperature distinct logits: every token lands in bin < 511
        // with distinct sortable keys and cutoff-bin overflow.
        let hot = lcg_f32(vocab, 0x5EED, 2.0);
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &hot,
            2.0,
            512,
            1.0,
            0.0,
            "slow_fallback high-temp overflow row",
        );
        // 5000 tied top tokens: cutoff-bin tie group exceeds staging.
        let mut tied = vec![-60.0f32; vocab];
        for &id in &scattered_ids(5000, vocab) {
            tied[id] = 5.0;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &tied,
            1.0,
            512,
            1.0,
            0.0,
            "slow_fallback 5000 tied overflow row",
        );
        // Slow path with active == 0 (cutoff bin fits staging): 300 finite
        // tokens in bin<511 plus 215 -INF tokens over a 515-token vocab.
        let small_vocab = 515usize;
        let mut small_slow = vec![f32::NEG_INFINITY; small_vocab];
        for (i, &id) in scattered_ids(300, small_vocab).iter().enumerate() {
            small_slow[id] = 6.0 - 0.02 * i as f32;
        }
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &small_slow,
            1.0,
            0,
            1.0,
            0.0,
            "slow_fallback active=0 row",
        );

        // ---- Fast-only batch: indirect args (0,0,0) skipped cleanly ------
        let limit = bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;
        let t_fast = 2usize;
        let mut fast_batch = vec![0.0f32; t_fast * vocab];
        // Row 0: fast A1 (n_lt511 == 1024 == TARGET_SPARSE_P_N).
        fast_batch[0..vocab].fill(-60.0);
        for (i, &id) in scattered_ids(1024, vocab).iter().enumerate() {
            fast_batch[id] = 6.0 - 0.01 * i as f32;
        }
        // Row 1: fast A2 (60 bin<511 tokens confining top_p=0.95).
        fast_batch[vocab..2 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(60, vocab).iter().enumerate() {
            fast_batch[vocab + id] = 6.0 - 0.04 * i as f32;
        }
        let fast_batchb =
            d.new_buffer_with_bytes(&encode_f32(&fast_batch)).unwrap();
        let f_ids = d.new_buffer(t_fast * limit * 4).unwrap();
        let f_probs = d.new_buffer(t_fast * limit * 4).unwrap();
        let f_len = d.new_buffer(t_fast * 4).unwrap();
        let f_exact = d.new_buffer(t_fast * 4).unwrap();
        run_gpu(&q, |enc| {
            k.extract_target_topk_nucleus_f32(
                enc,
                &fast_batchb,
                &f_ids,
                &f_probs,
                &f_len,
                &f_exact,
                t_fast as u32,
                vocab as u32,
                1.0,
                0,
                0.95,
                0.0,
            );
        });
        let f_ids = decode_u32(f_ids.as_bytes());
        let f_probs = decode_f32(f_probs.as_bytes());
        let f_len = decode_u32(f_len.as_bytes());
        let f_exact = decode_u32(f_exact.as_bytes());
        assert_target_row_matches(
            0,
            &f_ids,
            &f_probs,
            &f_len,
            &f_exact,
            &fast_batch[0..vocab],
            1.0,
            0,
            0.95,
            0.0,
            "fast-only batch row0 A1",
        );
        assert_target_row_matches(
            1,
            &f_ids,
            &f_probs,
            &f_len,
            &f_exact,
            &fast_batch[vocab..2 * vocab],
            1.0,
            0,
            0.95,
            0.0,
            "fast-only batch row1 A2",
        );

        // ---- Mixed batch T=4: fast + overflow + NaN/+Inf + ties ----------
        let t = 4usize;
        let mut logits = vec![0.0f32; t * vocab];
        // Row 0: fast A1, 1024 bin<511 tokens.
        logits[0..vocab].fill(-60.0);
        for (i, &id) in scattered_ids(1024, vocab).iter().enumerate() {
            logits[id] = 6.0 - 0.01 * i as f32;
        }
        // Row 1: overflow, high-temp distinct logits all in bin < 511.
        logits[vocab..2 * vocab].fill(-20.0);
        for (i, &id) in scattered_ids(1100, vocab).iter().enumerate() {
            logits[vocab + id] = 10.0 - 0.002 * i as f32;
        }
        // Row 2: NaN / -INF / +INF mixed into a peaked row.
        logits[2 * vocab..3 * vocab].fill(-60.0);
        for (i, &id) in scattered_ids(100, vocab).iter().enumerate() {
            logits[2 * vocab + id] = 5.0 - 0.05 * i as f32;
        }
        logits[2 * vocab + 17] = f32::NAN;
        logits[2 * vocab + 23] = f32::NEG_INFINITY;
        logits[2 * vocab + 29] = f32::INFINITY;
        // Row 3: 5000 tied tokens at the top.
        logits[3 * vocab..4 * vocab].fill(-60.0);
        for &id in &scattered_ids(5000, vocab) {
            logits[3 * vocab + id] = 5.0;
        }
        let logitsb = d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
        let m_ids = d.new_buffer(t * limit * 4).unwrap();
        let m_probs = d.new_buffer(t * limit * 4).unwrap();
        let m_len = d.new_buffer(t * 4).unwrap();
        let m_exact = d.new_buffer(t * 4).unwrap();
        run_gpu(&q, |enc| {
            k.extract_target_topk_nucleus_f32(
                enc,
                &logitsb,
                &m_ids,
                &m_probs,
                &m_len,
                &m_exact,
                t as u32,
                vocab as u32,
                1.0,
                1024,
                1.0,
                0.0,
            );
        });
        let m_ids = decode_u32(m_ids.as_bytes());
        let m_probs = decode_f32(m_probs.as_bytes());
        let m_len = decode_u32(m_len.as_bytes());
        let m_exact = decode_u32(m_exact.as_bytes());
        assert_target_row_matches(
            0,
            &m_ids,
            &m_probs,
            &m_len,
            &m_exact,
            &logits[0..vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "mixed batch row0 fast",
        );
        assert_target_row_support_matches(
            1,
            &m_ids,
            &m_probs,
            &m_len,
            &logits[vocab..2 * vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "mixed batch row1 overflow",
        );
        assert_target_row_support_matches(
            2,
            &m_ids,
            &m_probs,
            &m_len,
            &logits[2 * vocab..3 * vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "mixed batch row2 NaN/+Inf",
        );
        assert_target_row_support_matches(
            3,
            &m_ids,
            &m_probs,
            &m_len,
            &logits[3 * vocab..4 * vocab],
            1.0,
            1024,
            1.0,
            0.0,
            "mixed batch row3 ties",
        );
    }

    #[test]
    fn sampling_realistic_131k_fast_path_and_wide_slow_fallback() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let vocab = 131_072usize;
        let limit = bf_models::deepseek_v41::kernels::DSPARK_SPARSE_Q_K;
        let extract_limit =
            bf_models::deepseek_v41::kernels::TARGET_SPARSE_P_N;

        // Realistic 131K-vocab LLM row: 50 near-max tokens (scaled delta
        // 0..3.92, all inside the new fast bin < 160 / delta < 10 window)
        // and 131,022 background tokens at scaled delta 11.0..28.0 (all
        // inside the old bin < 511 window, which previously overflowed
        // V41_SAMPLE_STAGE and forced the slow fallback on every row).
        let build_realistic = |temperature: f32| -> Vec<f32> {
            let mut logits = vec![0.0f32; vocab];
            for v in 0..vocab {
                let frac = ((v % 1021) as f32) / 1020.0f32;
                let delta = 11.0f32 + 17.0f32 * frac;
                logits[v] = -(delta * temperature);
            }
            for (i, &id) in scattered_ids(50, vocab).iter().enumerate() {
                logits[id] = if i == 0 {
                    0.0f32
                } else {
                    -(0.08f32 * i as f32 * temperature)
                };
            }
            logits
        };

        // Zero Markov head/embed keeps the fused Markov path bit-identical
        // to sampling the base logits directly while exercising the fused
        // stage-1 max + stage-2 pipeline.
        let rank = 8usize;
        let embedb = d
            .new_buffer_with_bytes(&encode_bf16(&vec![0.0f32; rank]))
            .unwrap();
        let headb = d
            .new_buffer_with_bytes(&encode_bf16(&vec![
                0.0f32;
                vocab * rank
            ]))
            .unwrap();

        let configs: [(f32, u32, f32, f32, &str); 6] = [
            (0.7, 0, 0.95, 0.0, "temp=0.7 top_p=0.95 min_p=0"),
            (0.7, 0, 0.95, 0.01, "temp=0.7 top_p=0.95 min_p=0.01"),
            (1.0, 0, 0.95, 0.0, "temp=1.0 top_p=0.95 min_p=0"),
            (1.0, 0, 0.95, 0.01, "temp=1.0 top_p=0.95 min_p=0.01"),
            (0.7, 0, 1.0, 0.001, "temp=0.7 top_p=1.0 min_p=0.001"),
            (1.0, 0, 1.0, 0.001, "temp=1.0 top_p=1.0 min_p=0.001"),
        ];

        for (temperature, top_k, top_p, min_p, label) in configs {
            let what = format!("realistic 131k {label}");
            let logits = build_realistic(temperature);

            // 1. Direct draft sampler vs full-vocab CPU reference.
            check_sample_topk_nucleus(
                &d,
                &q,
                &k,
                &logits,
                temperature,
                top_k,
                top_p,
                min_p,
                &format!("{what} sample_topk_nucleus"),
            );

            // 2. Fused Markov head + sampling vs separate Markov head +
            // sampling, byte-for-byte, using a uniform squarely inside the
            // CPU support CDF interval.
            let support = cpu_filtered_distribution(
                &logits,
                temperature,
                top_k,
                top_p,
                min_p,
            );
            let target = support.len() / 2;
            let cdf_before: f64 =
                support[..target].iter().map(|x| x.1 as f64).sum();
            let mid =
                cdf_before + support[target].1 as f64 * 0.5;
            let u = (mid as f32).clamp(0.0, 1.0 - 1e-6);
            let uniforms = d
                .new_buffer_with_bytes(&encode_f32(&[0.125, u, 0.75]))
                .unwrap();
            let logitsb =
                d.new_buffer_with_bytes(&encode_f32(&logits)).unwrap();
            let out_ref = d.new_buffer(vocab * 4).unwrap();
            let out_got = d.new_buffer(vocab * 4).unwrap();
            let tokens_init = [0xDEADBEEFu32; 1];
            let tokens_ref = d
                .new_buffer_with_bytes(&encode_u32(&tokens_init))
                .unwrap();
            let tokens_got = d
                .new_buffer_with_bytes(&encode_u32(&tokens_init))
                .unwrap();
            let q_ids_init = vec![0xDEADBEEFu32; limit];
            let q_ids_ref = d
                .new_buffer_with_bytes(&encode_u32(&q_ids_init))
                .unwrap();
            let q_ids_got = d
                .new_buffer_with_bytes(&encode_u32(&q_ids_init))
                .unwrap();
            let q_probs_init = vec![f32::NAN; limit];
            let q_probs_ref = d
                .new_buffer_with_bytes(&encode_f32(&q_probs_init))
                .unwrap();
            let q_probs_got = d
                .new_buffer_with_bytes(&encode_f32(&q_probs_init))
                .unwrap();
            let len_init = [0xDEADBEEFu32; 1];
            let len_ref = d
                .new_buffer_with_bytes(&encode_u32(&len_init))
                .unwrap();
            let len_got = d
                .new_buffer_with_bytes(&encode_u32(&len_init))
                .unwrap();
            let uniform_idx = 1u32;
            run_gpu(&q, |enc| {
                k.markov_head_add_f32(
                    enc,
                    &embedb,
                    &headb,
                    &logitsb,
                    0,
                    &out_ref,
                    vocab as u32,
                    rank as u32,
                );
                enc.memory_barrier_buffers();
                k.sample_topk_nucleus_f32(
                    enc,
                    &out_ref,
                    &tokens_ref,
                    &q_ids_ref,
                    &q_probs_ref,
                    &len_ref,
                    vocab as u32,
                    0,
                    0,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    &uniforms,
                    uniform_idx,
                );
            });
            run_gpu(&q, |enc| {
                k.markov_head_add_and_sample_topk_nucleus_f32(
                    enc,
                    &embedb,
                    &headb,
                    &logitsb,
                    0,
                    &out_got,
                    vocab as u32,
                    rank as u32,
                    &tokens_got,
                    &q_ids_got,
                    &q_probs_got,
                    &len_got,
                    0,
                    0,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    &uniforms,
                    uniform_idx,
                );
            });
            assert_eq!(
                out_ref.as_bytes(),
                out_got.as_bytes(),
                "{what}: fused markov out_logits not bit-exact"
            );
            assert_eq!(
                tokens_ref.as_bytes(),
                tokens_got.as_bytes(),
                "{what}: fused markov sampled token not bit-exact"
            );
            assert_eq!(
                len_ref.as_bytes(),
                len_got.as_bytes(),
                "{what}: fused markov q_len not bit-exact"
            );
            assert_eq!(
                q_ids_ref.as_bytes(),
                q_ids_got.as_bytes(),
                "{what}: fused markov q_ids not bit-exact"
            );
            assert_eq!(
                q_probs_ref.as_bytes(),
                q_probs_got.as_bytes(),
                "{what}: fused markov q_probs not bit-exact"
            );

            // 3. Target extraction vs full-vocab CPU reference, including
            // exact=1 (fast direct-collect path must stay fully exact).
            let out_ids = d.new_buffer(extract_limit * 4).unwrap();
            let out_probs = d.new_buffer(extract_limit * 4).unwrap();
            let out_len = d.new_buffer(4).unwrap();
            let out_exact = d.new_buffer(4).unwrap();
            run_gpu(&q, |enc| {
                k.extract_target_topk_nucleus_f32(
                    enc,
                    &logitsb,
                    &out_ids,
                    &out_probs,
                    &out_len,
                    &out_exact,
                    1,
                    vocab as u32,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                );
            });
            let ids = decode_u32(out_ids.as_bytes());
            let probs = decode_f32(out_probs.as_bytes());
            let lens = decode_u32(out_len.as_bytes());
            let exact = decode_u32(out_exact.as_bytes());
            assert_target_row_matches(
                0,
                &ids,
                &probs,
                &lens,
                &exact,
                &logits,
                temperature,
                top_k,
                top_p,
                min_p,
                &format!("{what} extract"),
            );
        }

        // Edge case: exactly V41_SAMPLE_STAGE = 1024 fast-bin tokens (all
        // surviving min_p = 0.001 with top_p = 1.0), exercising the
        // n_fast == 1024 staging cap and the kept == N min_p exactness path.
        let mut edge = vec![0.0f32; vocab];
        for v in 0..vocab {
            let frac = ((v % 1021) as f32) / 1020.0f32;
            let delta = 11.0f32 + 17.0f32 * frac;
            edge[v] = -delta;
        }
        for (i, &id) in scattered_ids(1024, vocab).iter().enumerate() {
            edge[id] = if i == 0 {
                0.0f32
            } else {
                -5.0f32 * (i as f32) / 1023.0f32
            };
        }
        let edgeb = d.new_buffer_with_bytes(&encode_f32(&edge)).unwrap();
        let e_ids = d.new_buffer(extract_limit * 4).unwrap();
        let e_probs = d.new_buffer(extract_limit * 4).unwrap();
        let e_len = d.new_buffer(4).unwrap();
        let e_exact = d.new_buffer(4).unwrap();
        run_gpu(&q, |enc| {
            k.extract_target_topk_nucleus_f32(
                enc,
                &edgeb,
                &e_ids,
                &e_probs,
                &e_len,
                &e_exact,
                1,
                vocab as u32,
                1.0,
                0,
                1.0,
                0.001,
            );
        });
        let ids = decode_u32(e_ids.as_bytes());
        let probs = decode_f32(e_probs.as_bytes());
        let lens = decode_u32(e_len.as_bytes());
        let exact = decode_u32(e_exact.as_bytes());
        assert_eq!(lens[0], 1024, "edge n_fast==1024 kept len");
        assert_target_row_matches(
            0,
            &ids,
            &probs,
            &lens,
            &exact,
            &edge,
            1.0,
            0,
            1.0,
            0.001,
            "edge n_fast==1024 min_p=0.001 top_p=1.0",
        );

        // Edge case: n_fast = 131,072 > V41_SAMPLE_STAGE (flat distribution)
        // must trigger the widened 1024-thread slow fallback and match the
        // full-vocab CPU reference.
        let flat = vec![0.0f32; vocab];
        check_sample_topk_nucleus(
            &d,
            &q,
            &k,
            &flat,
            1.0,
            512,
            1.0,
            0.0,
            "wide slow fallback flat 131072 sample top_k=512",
        );
        let flatb = d.new_buffer_with_bytes(&encode_f32(&flat)).unwrap();
        let f_ids = d.new_buffer(extract_limit * 4).unwrap();
        let f_probs = d.new_buffer(extract_limit * 4).unwrap();
        let f_len = d.new_buffer(4).unwrap();
        let f_exact = d.new_buffer(4).unwrap();
        run_gpu(&q, |enc| {
            k.extract_target_topk_nucleus_f32(
                enc,
                &flatb,
                &f_ids,
                &f_probs,
                &f_len,
                &f_exact,
                1,
                vocab as u32,
                1.0,
                1024,
                1.0,
                0.0,
            );
        });
        let ids = decode_u32(f_ids.as_bytes());
        let probs = decode_f32(f_probs.as_bytes());
        let lens = decode_u32(f_len.as_bytes());
        let exact = decode_u32(f_exact.as_bytes());
        assert_eq!(
            exact[0], 0,
            "flat overflow row must signal CPU fallback"
        );
        assert_target_row_support_matches(
            0,
            &ids,
            &probs,
            &lens,
            &flat,
            1.0,
            1024,
            1.0,
            0.0,
            "wide slow fallback flat 131072 extract top_k=1024",
        );
    }

    #[test]
    fn markov_head_add_and_sample_topk_nucleus_f32_matches_separate_path() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let limit = bf_models::deepseek_v41::kernels::DSPARK_SPARSE_Q_K;
        let slot = 1usize;
        let qrow = 2usize;
        let nrows = 3usize;
        let uniforms = d
            .new_buffer_with_bytes(&encode_f32(&[0.125, 0.5, 0.375]))
            .unwrap();

        #[allow(clippy::too_many_arguments)]
        let check_case = |what: &str,
                          vocab_cur: usize,
                          rank_cur: usize,
                          embed: &[f32],
                          head: &[f32],
                          base: &[f32],
                          base_offset: usize,
                          temperature: f32,
                          top_k: u32,
                          top_p: f32,
                          min_p: f32| {
            let embedb =
                d.new_buffer_with_bytes(&encode_bf16(embed)).unwrap();
            let headb = d.new_buffer_with_bytes(&encode_bf16(head)).unwrap();
            let mut base_bytes = vec![0u8; base_offset];
            base_bytes.extend_from_slice(&encode_f32(base));
            let baseb = d.new_buffer_with_bytes(&base_bytes).unwrap();
            let out_ref = d.new_buffer(vocab_cur * 4).unwrap();
            let out_got = d.new_buffer(vocab_cur * 4).unwrap();
            let tokens_init = vec![0xDEADBEEFu32; 4];
            let tokens_ref = d
                .new_buffer_with_bytes(&encode_u32(&tokens_init))
                .unwrap();
            let tokens_got = d
                .new_buffer_with_bytes(&encode_u32(&tokens_init))
                .unwrap();
            let len_init = vec![0xDEADBEEFu32; nrows];
            let len_ref = d
                .new_buffer_with_bytes(&encode_u32(&len_init))
                .unwrap();
            let len_got = d
                .new_buffer_with_bytes(&encode_u32(&len_init))
                .unwrap();
            let ids_init = vec![0xDEADBEEFu32; nrows * limit];
            let ids_ref = d
                .new_buffer_with_bytes(&encode_u32(&ids_init))
                .unwrap();
            let ids_got = d
                .new_buffer_with_bytes(&encode_u32(&ids_init))
                .unwrap();
            let probs_init = vec![f32::NAN; nrows * limit];
            let probs_ref = d
                .new_buffer_with_bytes(&encode_f32(&probs_init))
                .unwrap();
            let probs_got = d
                .new_buffer_with_bytes(&encode_f32(&probs_init))
                .unwrap();

            run_gpu(&q, |enc| {
                k.markov_head_add_f32(
                    enc,
                    &embedb,
                    &headb,
                    &baseb,
                    base_offset,
                    &out_ref,
                    vocab_cur as u32,
                    rank_cur as u32,
                );
                enc.memory_barrier_buffers();
                k.sample_topk_nucleus_f32(
                    enc,
                    &out_ref,
                    &tokens_ref,
                    &ids_ref,
                    &probs_ref,
                    &len_ref,
                    vocab_cur as u32,
                    slot as u32,
                    qrow as u32,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    &uniforms,
                    qrow as u32,
                );
            });
            run_gpu(&q, |enc| {
                k.markov_head_add_and_sample_topk_nucleus_f32(
                    enc,
                    &embedb,
                    &headb,
                    &baseb,
                    base_offset,
                    &out_got,
                    vocab_cur as u32,
                    rank_cur as u32,
                    &tokens_got,
                    &ids_got,
                    &probs_got,
                    &len_got,
                    slot as u32,
                    qrow as u32,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    &uniforms,
                    qrow as u32,
                );
            });
            assert_eq!(
                out_ref.as_bytes(),
                out_got.as_bytes(),
                "{what}: out_logits not bit-exact",
            );
            assert_eq!(
                tokens_ref.as_bytes(),
                tokens_got.as_bytes(),
                "{what}: sampled token not bit-exact",
            );
            assert_eq!(
                len_ref.as_bytes(),
                len_got.as_bytes(),
                "{what}: q_len not bit-exact",
            );
            assert_eq!(
                ids_ref.as_bytes(),
                ids_got.as_bytes(),
                "{what}: q_ids not bit-exact",
            );
            assert_eq!(
                probs_ref.as_bytes(),
                probs_got.as_bytes(),
                "{what}: q_probs not bit-exact",
            );
        };

        let vocab = 8192usize;
        let rank = 256usize;
        let embed = lcg_f32(rank, 9101, 0.02);
        let zero_embed = vec![0.0f32; rank];
        let head = lcg_f32(vocab * rank, 9102, 0.02);

        // Fast-path peaked distribution with a nonzero base-logits offset.
        let mut peaked = vec![-60.0f32; vocab];
        for (i, &id) in scattered_ids(300, vocab).iter().enumerate() {
            peaked[id] = 6.0 - 0.05 * i as f32;
        }
        check_case(
            "fused fast peaked",
            vocab,
            rank,
            &embed,
            &head,
            &peaked,
            16,
            1.0,
            0,
            0.95,
            0.0,
        );

        // Overflow/flat distribution: all tokens in bin < 511.
        let flat = vec![0.0f32; vocab];
        check_case(
            "fused overflow flat",
            vocab,
            rank,
            &embed,
            &head,
            &flat,
            0,
            1.0,
            512,
            1.0,
            0.0,
        );

        // High-temperature distinct logits (non-unit inv_temp).
        let hot = lcg_f32(vocab, 0x5EED, 2.0);
        check_case(
            "fused high-temp distinct",
            vocab,
            rank,
            &embed,
            &head,
            &hot,
            0,
            2.0,
            512,
            1.0,
            0.0,
        );

        // Ties + NaN / +INF / -INF (zero Markov embed keeps base exact).
        let mut mixed = vec![-20.0f32; vocab];
        for &id in &scattered_ids(5000, vocab) {
            mixed[id] = 5.0;
        }
        mixed[17] = f32::NAN;
        mixed[23] = f32::NEG_INFINITY;
        mixed[29] = f32::INFINITY;
        check_case(
            "fused ties + NaN/+Inf/-Inf",
            vocab,
            rank,
            &zero_embed,
            &head,
            &mixed,
            0,
            1.0,
            512,
            1.0,
            0.0,
        );

        // temperature <= 0 falls back to the separate path cleanly.
        check_case(
            "fused temperature<=0 fallback",
            vocab,
            rank,
            &embed,
            &head,
            &peaked,
            0,
            0.0,
            512,
            1.0,
            0.0,
        );

        // Non-multiple-of-8 rank exercises the scalar tail dot-product path.
        let small_vocab = 515usize;
        let tail_rank = 13usize;
        let s_embed = lcg_f32(tail_rank, 9110, 0.3);
        let s_head = lcg_f32(small_vocab * tail_rank, 9111, 0.2);
        let mut s_base = vec![0.0f32; small_vocab];
        for &id in &scattered_ids(300, small_vocab) {
            s_base[id] = 4.0;
        }
        s_base[7] = f32::NAN;
        check_case(
            "fused tail rank 13 / vocab 515",
            small_vocab,
            tail_rank,
            &s_embed,
            &s_head,
            &s_base,
            0,
            1.0,
            512,
            1.0,
            0.0,
        );
    }

    #[test]
    fn confidence_head_sigmoid_bf16_at_offsets_matches_copy_path() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let hidden_size = 5120usize;
        let rank = 256usize;
        let t = 2usize;
        let hidden_rows = 4usize;
        let hidden_offset_bytes = hidden_size * 2; // start at row 1
        let hidden = lcg_f32(hidden_rows * hidden_size, 9201, 0.5);
        let markov = lcg_f32(t * rank, 9202, 0.5);
        let weight = lcg_f32(hidden_size + rank, 9203, 0.25);
        let hiddenb =
            d.new_buffer_with_bytes(&encode_bf16(&hidden)).unwrap();
        let markovb =
            d.new_buffer_with_bytes(&encode_bf16(&markov)).unwrap();
        let weightb =
            d.new_buffer_with_bytes(&encode_bf16(&weight)).unwrap();
        let copied = d.new_buffer(t * hidden_size * 2).unwrap();
        let out_ref = d.new_buffer(t * 4).unwrap();
        let out_got = d.new_buffer(t * 4).unwrap();
        run_gpu(&q, |enc| {
            mla.copy_bf16(
                enc,
                &hiddenb,
                hidden_offset_bytes,
                &copied,
                0,
                (t * hidden_size) as u32,
            );
            enc.memory_barrier_buffers();
            mla.confidence_head_sigmoid_bf16_at(
                enc,
                &copied,
                &markovb,
                &weightb,
                &out_ref,
                0,
                t as u32,
                hidden_size as u32,
                rank as u32,
            );
        });
        run_gpu(&q, |enc| {
            mla.confidence_head_sigmoid_bf16_at_offsets(
                enc,
                &hiddenb,
                hidden_offset_bytes,
                &markovb,
                &weightb,
                &out_got,
                0,
                t as u32,
                hidden_size as u32,
                rank as u32,
            );
        });
        assert_eq!(
            out_ref.as_bytes(),
            out_got.as_bytes(),
            "confidence_head_sigmoid_bf16_at_offsets bit-exact mismatch",
        );
        let vals = decode_f32(out_got.as_bytes());
        assert!(
            vals.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
            "confidence outputs outside sigmoid range: {vals:?}",
        );
    }

    // 7-node branching tree used by the speculative-tree attention parity
    // tests:
    //   0: anchor
    //   1: d1_a -> 2: d2_a -> 3: d3_a
    //   4: d1_b -> 5: d2_b
    //   6: d1_c
    // Returns `(tree_mask, tree_pos, root_to_leaf_branches)`.
    fn branching_tree_7(prefix_len: i32) -> (Vec<u32>, Vec<i32>, Vec<Vec<usize>>) {
        let parents = [-1i32, 0, 1, 2, 0, 4, 0];
        let n = parents.len();
        let mut depths = vec![0i32; n];
        for i in 1..n {
            depths[i] = depths[parents[i] as usize] + 1;
        }
        let mut masks = vec![0u32; n];
        for q in 0..n {
            let mut cur = q as i32;
            while cur >= 0 {
                masks[q] |= 1u32 << (cur as u32);
                cur = parents[cur as usize];
            }
        }
        let positions: Vec<i32> = depths.iter().map(|&d| prefix_len + d).collect();
        let branches = vec![
            vec![0usize, 1, 2, 3],
            vec![0usize, 4, 5],
            vec![0usize, 6],
        ];
        (masks, positions, branches)
    }

    // 11-node branching tree with depths 0..=4 used by the NAX H16
    // speculative-tree attention parity tests:
    //   0: anchor (d0)
    //   1: d1_a -> 2: d2_a -> 3: d3_a -> 4: d4_a
    //   5: d1_b -> 6: d2_b -> 7: d3_b
    //   8: d1_c -> 9: d2_c
    //  10: d1_d
    // Returns `(tree_mask, tree_pos, root_to_leaf_branches)`.
    fn branching_tree_11(
        prefix_len: i32,
    ) -> (Vec<u32>, Vec<i32>, Vec<Vec<usize>>) {
        let parents = [-1i32, 0, 1, 2, 3, 0, 5, 6, 0, 8, 0];
        let n = parents.len();
        let mut depths = vec![0i32; n];
        for i in 1..n {
            depths[i] = depths[parents[i] as usize] + 1;
        }
        let mut masks = vec![0u32; n];
        for q in 0..n {
            let mut cur = q as i32;
            while cur >= 0 {
                masks[q] |= 1u32 << (cur as u32);
                cur = parents[cur as usize];
            }
        }
        let positions: Vec<i32> =
            depths.iter().map(|&d| prefix_len + d).collect();
        let branches = vec![
            vec![0usize, 1, 2, 3, 4],
            vec![0usize, 5, 6, 7],
            vec![0usize, 8, 9],
            vec![0usize, 10],
        ];
        (masks, positions, branches)
    }

    #[test]
    fn local_attn_sink_tree_bf16_nax_h16_matches_tree_and_branches() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t = 11usize;
        let heads = 32usize;
        let dim = 512usize;
        let q_row_bytes = heads * dim * 2;
        let kv_row_bytes = dim * 2;
        // Required config (prefix_len=120, window=128), a prefix wider than
        // the window (sliding-window eviction), a nonzero prefix start
        // position, and an empty prefix (prefix_len=0).
        let configs = [
            (120usize, 128usize, 0i32),
            (128usize, 128usize, 0i32),
            (120usize, 128usize, 37i32),
            (0usize, 128usize, 0i32),
        ];
        for (ci, &(prefix_len, window, prefix_start_pos)) in
            configs.iter().enumerate()
        {
            let (tree_mask, base_pos, branches) =
                branching_tree_11(prefix_len as i32);
            assert_eq!(tree_mask.len(), t);
            assert_eq!(base_pos.len(), t);
            let tree_pos: Vec<i32> = base_pos
                .iter()
                .map(|&p| p + prefix_start_pos)
                .collect();
            let mask_b =
                d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
            let pos_b =
                d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();
            let seed = 1201u32 + ci as u32 * 37;
            let qv = lcg_f32(t * heads * dim, seed, 0.5);
            let mut kv = lcg_f32(prefix_len * dim, seed + 1, 0.5);
            kv.extend_from_slice(&lcg_f32(t * dim, seed + 2, 0.5));
            let sink = lcg_f32(heads, seed + 3, 0.5);
            let q_bytes = encode_bf16(&qv);
            let kv_bytes = encode_bf16(&kv);
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let kvb = d.new_buffer_with_bytes(&kv_bytes).unwrap();
            let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let out_ref = d.new_buffer(t * heads * dim * 2).unwrap();
            let out_nax = d.new_buffer(t * heads * dim * 2).unwrap();
            let scale = 1.0f32 / (dim as f32).sqrt();
            run_gpu(&q, |enc| {
                k.local_attn_sink_tree_bf16(
                    enc,
                    &qb,
                    &kvb,
                    &sb,
                    &out_ref,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + t) as u32,
                    window as u32,
                    prefix_len as i32,
                    scale,
                    prefix_len as u32,
                    prefix_start_pos,
                );
            });
            let mut used = false;
            run_gpu(&q, |enc| {
                used = k.local_attn_sink_tree_bf16_nax_h16(
                    enc,
                    &qb,
                    &kvb,
                    &sb,
                    &out_nax,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + t) as u32,
                    window as u32,
                    prefix_len as i32,
                    scale,
                    prefix_len as u32,
                    prefix_start_pos,
                );
            });
            assert!(used, "local tree NAX H16 not used");
            let ref_bytes = out_ref.as_bytes().to_vec();
            let nax_bytes = out_nax.as_bytes().to_vec();
            for node in 0..t {
                let want =
                    decode_bf16(&ref_bytes[node * q_row_bytes..(node + 1) * q_row_bytes]);
                let got =
                    decode_bf16(&nax_bytes[node * q_row_bytes..(node + 1) * q_row_bytes]);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "local tree NAX non-finite prefix={prefix_len} node={node}"
                );
                let what = format!(
                    "local tree NAX vs legacy prefix={prefix_len} start={prefix_start_pos} node={node}"
                );
                assert_close_rel(&got, &want, 1e-2, &what);
            }
            // Independent linear root-to-node branches.
            for (bi, path) in branches.iter().enumerate() {
                let branch_len = path.len();
                let mut q_branch =
                    Vec::with_capacity(branch_len * q_row_bytes);
                for &node in path {
                    q_branch.extend_from_slice(
                        &q_bytes
                            [node * q_row_bytes..(node + 1) * q_row_bytes],
                    );
                }
                let mut kv_branch = Vec::with_capacity(
                    (prefix_len + branch_len) * kv_row_bytes,
                );
                kv_branch.extend_from_slice(
                    &kv_bytes[..prefix_len * kv_row_bytes],
                );
                for &node in path {
                    let start = (prefix_len + node) * kv_row_bytes;
                    kv_branch.extend_from_slice(
                        &kv_bytes[start..start + kv_row_bytes],
                    );
                }
                let qbb = d.new_buffer_with_bytes(&q_branch).unwrap();
                let kvbb = d.new_buffer_with_bytes(&kv_branch).unwrap();
                let ob = d.new_buffer(branch_len * heads * dim * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.local_attn_sink_bf16(
                        enc,
                        &qbb,
                        &kvbb,
                        &sb,
                        &ob,
                        branch_len as u32,
                        heads as u32,
                        dim as u32,
                        (prefix_len + branch_len) as u32,
                        window as u32,
                        prefix_len as i32,
                        scale,
                    );
                });
                let branch_bytes = ob.as_bytes().to_vec();
                for (row, &node) in path.iter().enumerate() {
                    let got = decode_bf16(
                        &nax_bytes
                            [node * q_row_bytes..(node + 1) * q_row_bytes],
                    );
                    let want = decode_bf16(
                        &branch_bytes
                            [row * q_row_bytes..(row + 1) * q_row_bytes],
                    );
                    let what = format!(
                        "local tree NAX vs branch prefix={prefix_len} branch={bi} node={node}"
                    );
                    assert_close_rel(&got, &want, 1e-2, &what);
                }
            }
        }
    }

    #[test]
    fn local_attn_sink_tree_matches_independent_branches() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let t = 7usize;
        let heads = 4usize;
        let prefix_len = 125usize;
        let window = 128usize;
        let (tree_mask, tree_pos, branches) =
            branching_tree_7(prefix_len as i32);
        assert_eq!(tree_mask, vec![1, 3, 7, 15, 17, 49, 65]);
        assert_eq!(tree_pos, vec![125, 126, 127, 128, 126, 127, 126]);
        let mask_b =
            d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
        let pos_b = d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();

        // Exercise both the D == 512 fast path and the general fallback.
        for (di, &dim) in [64usize, 512].iter().enumerate() {
            let seed = 901u32 + di as u32 * 37;
            let qv = lcg_f32(t * heads * dim, seed, 0.5);
            let mut kv = lcg_f32(prefix_len * dim, seed + 1, 0.5);
            kv.extend_from_slice(&lcg_f32(t * dim, seed + 2, 0.5));
            let sink = lcg_f32(heads, seed + 3, 0.5);
            let q_bytes = encode_bf16(&qv);
            let kv_bytes = encode_bf16(&kv);
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let kvb = d.new_buffer_with_bytes(&kv_bytes).unwrap();
            let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let out_b = d.new_buffer(t * heads * dim * 2).unwrap();
            let scale = 1.0f32 / (dim as f32).sqrt();
            run_gpu(&q, |enc| {
                k.local_attn_sink_tree_bf16(
                    enc,
                    &qb,
                    &kvb,
                    &sb,
                    &out_b,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + t) as u32,
                    window as u32,
                    prefix_len as i32,
                    scale,
                    prefix_len as u32,
                    0,
                );
            });
            let tree_bytes = out_b.as_bytes().to_vec();
            let q_row_bytes = heads * dim * 2;
            let kv_row_bytes = dim * 2;

            for (bi, path) in branches.iter().enumerate() {
                let branch_len = path.len();
                let mut q_branch = Vec::with_capacity(branch_len * q_row_bytes);
                for &node in path {
                    q_branch.extend_from_slice(
                        &q_bytes[node * q_row_bytes..(node + 1) * q_row_bytes],
                    );
                }
                let mut kv_branch = Vec::with_capacity(
                    (prefix_len + branch_len) * kv_row_bytes,
                );
                kv_branch.extend_from_slice(
                    &kv_bytes[..prefix_len * kv_row_bytes],
                );
                for &node in path {
                    let start = (prefix_len + node) * kv_row_bytes;
                    kv_branch
                        .extend_from_slice(&kv_bytes[start..start + kv_row_bytes]);
                }
                let qbb = d.new_buffer_with_bytes(&q_branch).unwrap();
                let kvbb = d.new_buffer_with_bytes(&kv_branch).unwrap();
                let ob = d.new_buffer(branch_len * heads * dim * 2).unwrap();
                run_gpu(&q, |enc| {
                    k.local_attn_sink_bf16(
                        enc,
                        &qbb,
                        &kvbb,
                        &sb,
                        &ob,
                        branch_len as u32,
                        heads as u32,
                        dim as u32,
                        (prefix_len + branch_len) as u32,
                        window as u32,
                        prefix_len as i32,
                        scale,
                    );
                });
                let branch_bytes = ob.as_bytes().to_vec();
                for (row, &node) in path.iter().enumerate() {
                    let tree_row =
                        &tree_bytes[node * q_row_bytes..(node + 1) * q_row_bytes];
                    let branch_row = &branch_bytes
                        [row * q_row_bytes..(row + 1) * q_row_bytes];
                    let what = format!(
                        "local_attn_sink_tree dim={dim} branch={bi} node={node}"
                    );
                    assert_eq!(tree_row, branch_row, "{what}: not bit-identical");
                    let got = decode_bf16(tree_row);
                    let want = decode_bf16(branch_row);
                    assert_close(&got, &want, 0.0, &what);
                }
            }
        }
    }

    #[test]
    fn sparse_mla_attn_tree_matches_independent_branches() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let t = 7usize;
        let heads = 4usize;
        let prefix_len = 125usize;
        let comp_len = prefix_len / 2; // M_prefix = prefix_len / 2
        let raw_prefix_len = prefix_len; // full raw local-window prefix
        let topk = 5usize;
        let window = 128usize;
        let (tree_mask, tree_pos, branches) =
            branching_tree_7(prefix_len as i32);
        assert_eq!(tree_mask, vec![1, 3, 7, 15, 17, 49, 65]);
        assert_eq!(tree_pos, vec![125, 126, 127, 128, 126, 127, 126]);
        let mask_b =
            d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
        let pos_b =
            d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();
        let mut ci = vec![0i32; t * topk];
        for node in 0..t {
            for s in 0..topk {
                ci[node * topk + s] =
                    if s == 0 && node % 3 == 2 {
                        -1
                    } else {
                        ((node * 3 + s) % comp_len) as i32
                    };
            }
        }

        for (di, &dim) in [64usize, 512].iter().enumerate() {
            let seed = 951u32 + di as u32 * 41;
            let qv = lcg_f32(t * heads * dim, seed, 0.5);
            let raw_prefix_kv =
                lcg_f32(raw_prefix_len * dim, seed + 1, 0.5);
            let tree_kv = lcg_f32(t * dim, seed + 2, 0.5);
            let comp_kv = lcg_f32(comp_len * dim, seed + 3, 0.5);
            let sink = lcg_f32(heads, seed + 4, 0.5);
            let q_bytes = encode_bf16(&qv);
            let raw_prefix_bytes = encode_bf16(&raw_prefix_kv);
            let tree_kv_bytes = encode_bf16(&tree_kv);
            let mut kv_local_tree = Vec::new();
            kv_local_tree.extend_from_slice(&raw_prefix_bytes);
            kv_local_tree.extend_from_slice(&tree_kv_bytes);
            let ci_bytes = encode_i32(&ci);
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let kvlb = d.new_buffer_with_bytes(&kv_local_tree).unwrap();
            let kvcb =
                d.new_buffer_with_bytes(&encode_bf16(&comp_kv)).unwrap();
            let cib = d.new_buffer_with_bytes(&ci_bytes).unwrap();
            let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let out_b = d.new_buffer(t * heads * dim * 2).unwrap();
            let scale = 1.0f32 / (dim as f32).sqrt();
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_tree_bf16(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcb,
                    &cib,
                    &sb,
                    &out_b,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (raw_prefix_len + t) as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    raw_prefix_len as i32,
                    scale,
                    raw_prefix_len as u32,
                    t as u32,
                    0,
                );
            });
            let tree_bytes = out_b.as_bytes().to_vec();
            let q_row_bytes = heads * dim * 2;
            let kv_row_bytes = dim * 2;

            for (bi, path) in branches.iter().enumerate() {
                let branch_len = path.len();
                let mut q_branch = Vec::with_capacity(branch_len * q_row_bytes);
                let mut kv_branch = Vec::new();
                kv_branch.extend_from_slice(&raw_prefix_bytes);
                let mut ci_branch = Vec::with_capacity(branch_len * topk * 4);
                for &node in path {
                    q_branch.extend_from_slice(
                        &q_bytes[node * q_row_bytes..(node + 1) * q_row_bytes],
                    );
                    let kv_start = node * kv_row_bytes;
                    kv_branch.extend_from_slice(
                        &tree_kv_bytes[kv_start..kv_start + kv_row_bytes],
                    );
                    let ci_row = encode_i32(
                        &ci[node * topk..(node + 1) * topk],
                    );
                    ci_branch.extend_from_slice(&ci_row);
                }
                let qbb = d.new_buffer_with_bytes(&q_branch).unwrap();
                let kvbb = d.new_buffer_with_bytes(&kv_branch).unwrap();
                let cibb = d.new_buffer_with_bytes(&ci_branch).unwrap();
                let ob = d.new_buffer(branch_len * heads * dim * 2).unwrap();
                run_gpu(&q, |enc| {
                    mla.sparse_mla_attn_sink_bf16(
                        enc,
                        &qbb,
                        &kvbb,
                        &kvcb,
                        &cibb,
                        &sb,
                        &ob,
                        branch_len as u32,
                        heads as u32,
                        dim as u32,
                        (raw_prefix_len + branch_len) as u32,
                        window as u32,
                        comp_len as u32,
                        topk as u32,
                        raw_prefix_len as i32,
                        scale,
                    );
                });
                let branch_bytes = ob.as_bytes().to_vec();
                for (row, &node) in path.iter().enumerate() {
                    let tree_row =
                        &tree_bytes[node * q_row_bytes..(node + 1) * q_row_bytes];
                    let branch_row = &branch_bytes
                        [row * q_row_bytes..(row + 1) * q_row_bytes];
                    let what = format!(
                        "sparse_mla_attn_tree dim={dim} branch={bi} node={node}"
                    );
                    assert_eq!(tree_row, branch_row, "{what}: not bit-identical");
                    let got = decode_bf16(tree_row);
                    let want = decode_bf16(branch_row);
                    assert_close(&got, &want, 1e-3, &what);
                }
            }
        }

        // Single-node tree (T == 1) takes the 512-thread / 16-simdgroup
        // batched-merge path; verify it still matches the linear kernel.
        {
            let dim = 64usize;
            let raw_prefix_len = 2usize;
            let comp_len = 4usize;
            let topk = 3usize;
            let seed = 977u32;
            let qv = lcg_f32(heads * dim, seed, 0.5);
            let mut kv_local =
                lcg_f32(raw_prefix_len * dim, seed + 1, 0.5);
            kv_local.extend_from_slice(&lcg_f32(dim, seed + 2, 0.5));
            let comp_kv = lcg_f32(comp_len * dim, seed + 3, 0.5);
            let ci = [0i32, 2, -1];
            let sink = lcg_f32(heads, seed + 4, 0.5);
            let mask = [1u32];
            let tree_pos = [raw_prefix_len as i32];
            let scale = 1.0f32 / (dim as f32).sqrt();
            let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
            let kvlb =
                d.new_buffer_with_bytes(&encode_bf16(&kv_local)).unwrap();
            let kvcb =
                d.new_buffer_with_bytes(&encode_bf16(&comp_kv)).unwrap();
            let cib = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
            let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let mb = d.new_buffer_with_bytes(&encode_u32(&mask)).unwrap();
            let posb =
                d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();
            let ob_tree = d.new_buffer(heads * dim * 2).unwrap();
            let ob_ref = d.new_buffer(heads * dim * 2).unwrap();
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_tree_bf16(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcb,
                    &cib,
                    &sb,
                    &ob_tree,
                    &mb,
                    &posb,
                    1,
                    heads as u32,
                    dim as u32,
                    (raw_prefix_len + 1) as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    raw_prefix_len as i32,
                    scale,
                    raw_prefix_len as u32,
                    1,
                    0,
                );
                enc.memory_barrier_buffers();
                mla.sparse_mla_attn_sink_bf16(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcb,
                    &cib,
                    &sb,
                    &ob_ref,
                    1,
                    heads as u32,
                    dim as u32,
                    (raw_prefix_len + 1) as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    raw_prefix_len as i32,
                    scale,
                );
            });
            assert_eq!(
                ob_tree.as_bytes(),
                ob_ref.as_bytes(),
                "sparse_mla_attn_tree T=1 batched merge"
            );
        }
    }

    #[test]
    fn sparse_mla_attn_tree_fp4_matches_independent_branches() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let t = 7usize;
        let heads = 4usize;
        let prefix_len = 125usize;
        let comp_len = 8usize; // M_prefix = compressed prefix rows
        let raw_prefix_len = prefix_len; // full raw local-window prefix
        let topk = 5usize;
        let window = 128usize;
        let (tree_mask, tree_pos, branches) =
            branching_tree_7(prefix_len as i32);
        assert_eq!(tree_mask, vec![1, 3, 7, 15, 17, 49, 65]);
        assert_eq!(tree_pos, vec![125, 126, 127, 128, 126, 127, 126]);
        let mask_b =
            d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
        let pos_b =
            d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();
        let mut ci = vec![0i32; t * topk];
        for node in 0..t {
            for s in 0..topk {
                ci[node * topk + s] =
                    if s == 0 && node % 3 == 2 {
                        -1
                    } else {
                        ((node * 3 + s) % comp_len) as i32
                    };
            }
        }

        for (di, &dim) in [64usize, 512].iter().enumerate() {
            let seed = 971u32 + di as u32 * 43;
            let qv = lcg_f32(t * heads * dim, seed, 0.5);
            let raw_prefix_kv =
                lcg_f32(raw_prefix_len * dim, seed + 1, 0.5);
            let tree_kv = lcg_f32(t * dim, seed + 2, 0.5);
            let comp_raw = lcg_f32(comp_len * dim, seed + 3, 0.5);
            let sink = lcg_f32(heads, seed + 4, 0.5);
            let q_bytes = encode_bf16(&qv);
            let raw_prefix_bytes = encode_bf16(&raw_prefix_kv);
            let tree_kv_bytes = encode_bf16(&tree_kv);
            let mut kv_local_tree = Vec::new();
            kv_local_tree.extend_from_slice(&raw_prefix_bytes);
            kv_local_tree.extend_from_slice(&tree_kv_bytes);
            let ci_bytes = encode_i32(&ci);
            let row_bytes = dim / 2 + dim / 16;
            let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
            let kvlb = d.new_buffer_with_bytes(&kv_local_tree).unwrap();
            let comp_raw_b =
                d.new_buffer_with_bytes(&encode_bf16(&comp_raw)).unwrap();
            let kvcb = d.new_buffer(comp_len * row_bytes).unwrap();
            let cib = d.new_buffer_with_bytes(&ci_bytes).unwrap();
            let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let out_b = d.new_buffer(t * heads * dim * 2).unwrap();
            let scale = 1.0f32 / (dim as f32).sqrt();
            run_gpu(&q, |enc| {
                mla.pack_fp4_gs16_e4m3(
                    enc,
                    &comp_raw_b,
                    &kvcb,
                    comp_len as u32,
                    dim as u32,
                );
            });
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_tree_fp4(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcb,
                    &cib,
                    &sb,
                    &out_b,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (raw_prefix_len + t) as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    raw_prefix_len as i32,
                    scale,
                    raw_prefix_len as u32,
                    t as u32,
                    0,
                );
            });
            let tree_bytes = out_b.as_bytes().to_vec();
            let q_row_bytes = heads * dim * 2;
            let kv_row_bytes = dim * 2;

            for (bi, path) in branches.iter().enumerate() {
                let branch_len = path.len();
                let mut q_branch =
                    Vec::with_capacity(branch_len * q_row_bytes);
                let mut kv_branch = Vec::new();
                kv_branch.extend_from_slice(&raw_prefix_bytes);
                let mut ci_branch = Vec::with_capacity(branch_len * topk * 4);
                for &node in path {
                    q_branch.extend_from_slice(
                        &q_bytes
                            [node * q_row_bytes..(node + 1) * q_row_bytes],
                    );
                    let kv_start = node * kv_row_bytes;
                    kv_branch.extend_from_slice(
                        &tree_kv_bytes[kv_start..kv_start + kv_row_bytes],
                    );
                    let ci_row = encode_i32(
                        &ci[node * topk..(node + 1) * topk],
                    );
                    ci_branch.extend_from_slice(&ci_row);
                }
                let qbb = d.new_buffer_with_bytes(&q_branch).unwrap();
                let kvbb = d.new_buffer_with_bytes(&kv_branch).unwrap();
                let cibb = d.new_buffer_with_bytes(&ci_branch).unwrap();
                let ob = d.new_buffer(branch_len * heads * dim * 2).unwrap();
                run_gpu(&q, |enc| {
                    mla.sparse_mla_attn_sink_packed_fp4(
                        enc,
                        &qbb,
                        &kvbb,
                        &kvcb,
                        &cibb,
                        &sb,
                        &ob,
                        branch_len as u32,
                        heads as u32,
                        dim as u32,
                        (raw_prefix_len + branch_len) as u32,
                        window as u32,
                        comp_len as u32,
                        topk as u32,
                        raw_prefix_len as i32,
                        scale,
                    );
                });
                let branch_bytes = ob.as_bytes().to_vec();
                for (row, &node) in path.iter().enumerate() {
                    let tree_row =
                        &tree_bytes[node * q_row_bytes..(node + 1) * q_row_bytes];
                    let branch_row = &branch_bytes
                        [row * q_row_bytes..(row + 1) * q_row_bytes];
                    let what = format!(
                        "sparse_mla_attn_tree_fp4 dim={dim} branch={bi} node={node}"
                    );
                    assert_eq!(tree_row, branch_row, "{what}: not bit-identical");
                }
            }
        }
    }

    #[test]
    fn sparse_mla_attn_tree_fp4_nax_h16_matches_tree() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let t = 11usize;
        let heads = 32usize;
        let dim = 512usize;
        let prefix_len = 128usize;
        let window = 128usize;
        let comp_len = 2304usize;
        let topk = 2048usize;
        let (tree_mask, tree_pos, branches) =
            branching_tree_11(prefix_len as i32);
        let mask_b =
            d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
        let pos_b =
            d.new_buffer_with_bytes(&encode_i32(&tree_pos)).unwrap();
        // Include -1 sentinels, an out-of-range sentinel, a fully invalid
        // 32-entry block, and a boundary index at comp_len - 1.
        let mut ci = vec![0i32; t * topk];
        for node in 0..t {
            for s in 0..topk {
                let idx = if s == 0 {
                    -1
                } else if s == 1 {
                    (comp_len - 1) as i32
                } else if s == 2 {
                    comp_len as i32
                } else if (node == 3 && (64..96).contains(&s))
                    || s % 37 == 5
                {
                    -1
                } else {
                    ((node * 131 + s * 17) % comp_len) as i32
                };
                ci[node * topk + s] = idx;
            }
        }
        let seed = 1301u32;
        let qv = lcg_f32(t * heads * dim, seed, 0.5);
        let raw_prefix_kv = lcg_f32(prefix_len * dim, seed + 1, 0.5);
        let tree_kv = lcg_f32(t * dim, seed + 2, 0.5);
        let comp_raw = lcg_f32(comp_len * dim, seed + 3, 0.5);
        let sink = lcg_f32(heads, seed + 4, 0.5);
        let q_bytes = encode_bf16(&qv);
        let raw_prefix_bytes = encode_bf16(&raw_prefix_kv);
        let tree_kv_bytes = encode_bf16(&tree_kv);
        let mut kv_local_tree = Vec::new();
        kv_local_tree.extend_from_slice(&raw_prefix_bytes);
        kv_local_tree.extend_from_slice(&tree_kv_bytes);
        let ci_bytes = encode_i32(&ci);
        let row_bytes = dim / 2 + dim / 16;
        let qb = d.new_buffer_with_bytes(&q_bytes).unwrap();
        let kvlb = d.new_buffer_with_bytes(&kv_local_tree).unwrap();
        let comp_raw_b =
            d.new_buffer_with_bytes(&encode_bf16(&comp_raw)).unwrap();
        let kvcb = d.new_buffer(comp_len * row_bytes).unwrap();
        let cib = d.new_buffer_with_bytes(&ci_bytes).unwrap();
        let sb = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
        let out_ref = d.new_buffer(t * heads * dim * 2).unwrap();
        let out_nax = d.new_buffer(t * heads * dim * 2).unwrap();
        let scale = 1.0f32 / (dim as f32).sqrt();
        run_gpu(&q, |enc| {
            mla.pack_fp4_gs16_e4m3(
                enc,
                &comp_raw_b,
                &kvcb,
                comp_len as u32,
                dim as u32,
            );
        });
        run_gpu(&q, |enc| {
            mla.sparse_mla_attn_tree_fp4(
                enc,
                &qb,
                &kvlb,
                &kvcb,
                &cib,
                &sb,
                &out_ref,
                &mask_b,
                &pos_b,
                t as u32,
                heads as u32,
                dim as u32,
                (prefix_len + t) as u32,
                window as u32,
                comp_len as u32,
                topk as u32,
                prefix_len as i32,
                scale,
                prefix_len as u32,
                t as u32,
                0,
            );
        });
        let mut used = false;
        run_gpu(&q, |enc| {
            used = k.sparse_mla_attn_tree_fp4_nax_h16(
                enc,
                &qb,
                &kvlb,
                &kvcb,
                &cib,
                &sb,
                &out_nax,
                &mask_b,
                &pos_b,
                t as u32,
                heads as u32,
                dim as u32,
                (prefix_len + t) as u32,
                window as u32,
                comp_len as u32,
                topk as u32,
                prefix_len as i32,
                scale,
                prefix_len as u32,
                t as u32,
                0,
            );
        });
        assert!(used, "sparse tree FP4 NAX H16 not used");
        let ref_bytes = out_ref.as_bytes().to_vec();
        let nax_bytes = out_nax.as_bytes().to_vec();
        let q_row_bytes = heads * dim * 2;
        let kv_row_bytes = dim * 2;
        for node in 0..t {
            let want =
                decode_bf16(&ref_bytes[node * q_row_bytes..(node + 1) * q_row_bytes]);
            let got =
                decode_bf16(&nax_bytes[node * q_row_bytes..(node + 1) * q_row_bytes]);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "sparse tree FP4 NAX non-finite node={node}"
            );
            let what = format!(
                "sparse tree FP4 NAX vs legacy node={node}"
            );
            assert_close_rel(&got, &want, 1e-2, &what);
        }
        // Independent linear root-to-node branches.
        for (bi, path) in branches.iter().enumerate() {
            let branch_len = path.len();
            let mut q_branch =
                Vec::with_capacity(branch_len * q_row_bytes);
            let mut kv_branch = Vec::new();
            kv_branch.extend_from_slice(&raw_prefix_bytes);
            let mut ci_branch =
                Vec::with_capacity(branch_len * topk * 4);
            for &node in path {
                q_branch.extend_from_slice(
                    &q_bytes
                        [node * q_row_bytes..(node + 1) * q_row_bytes],
                );
                let kv_start = node * kv_row_bytes;
                kv_branch.extend_from_slice(
                    &tree_kv_bytes[kv_start..kv_start + kv_row_bytes],
                );
                ci_branch.extend_from_slice(&encode_i32(
                    &ci[node * topk..(node + 1) * topk],
                ));
            }
            let qbb = d.new_buffer_with_bytes(&q_branch).unwrap();
            let kvbb = d.new_buffer_with_bytes(&kv_branch).unwrap();
            let cibb = d.new_buffer_with_bytes(&ci_branch).unwrap();
            let ob = d.new_buffer(branch_len * heads * dim * 2).unwrap();
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_sink_packed_fp4(
                    enc,
                    &qbb,
                    &kvbb,
                    &kvcb,
                    &cibb,
                    &sb,
                    &ob,
                    branch_len as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + branch_len) as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    prefix_len as i32,
                    scale,
                );
            });
            let branch_bytes = ob.as_bytes().to_vec();
            for (row, &node) in path.iter().enumerate() {
                let got = decode_bf16(
                    &nax_bytes
                        [node * q_row_bytes..(node + 1) * q_row_bytes],
                );
                let want = decode_bf16(
                    &branch_bytes
                        [row * q_row_bytes..(row + 1) * q_row_bytes],
                );
                let what = format!(
                    "sparse tree FP4 NAX vs branch branch={bi} node={node}"
                );
                assert_close_rel(&got, &want, 1e-2, &what);
            }
        }
        // comp_len == 0 with an all-sentinel ci: local-only attention must
        // match the legacy tree kernel.
        {
            let zero_topk = 8usize;
            let ci_zero = vec![-1i32; t * zero_topk];
            let cizb =
                d.new_buffer_with_bytes(&encode_i32(&ci_zero)).unwrap();
            let kvcz = d.new_buffer(row_bytes).unwrap();
            let out_zero_ref = d.new_buffer(t * heads * dim * 2).unwrap();
            let out_zero_nax = d.new_buffer(t * heads * dim * 2).unwrap();
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_tree_fp4(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcz,
                    &cizb,
                    &sb,
                    &out_zero_ref,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + t) as u32,
                    window as u32,
                    0,
                    zero_topk as u32,
                    prefix_len as i32,
                    scale,
                    prefix_len as u32,
                    t as u32,
                    0,
                );
            });
            let mut zero_used = false;
            run_gpu(&q, |enc| {
                zero_used = k.sparse_mla_attn_tree_fp4_nax_h16(
                    enc,
                    &qb,
                    &kvlb,
                    &kvcz,
                    &cizb,
                    &sb,
                    &out_zero_nax,
                    &mask_b,
                    &pos_b,
                    t as u32,
                    heads as u32,
                    dim as u32,
                    (prefix_len + t) as u32,
                    window as u32,
                    0,
                    zero_topk as u32,
                    prefix_len as i32,
                    scale,
                    prefix_len as u32,
                    t as u32,
                    0,
                );
            });
            assert!(zero_used, "sparse tree FP4 NAX H16 comp_len=0 not used");
            let zref = out_zero_ref.as_bytes().to_vec();
            let znax = out_zero_nax.as_bytes().to_vec();
            for node in 0..t {
                let want =
                    decode_bf16(&zref[node * q_row_bytes..(node + 1) * q_row_bytes]);
                let got =
                    decode_bf16(&znax[node * q_row_bytes..(node + 1) * q_row_bytes]);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "sparse tree FP4 NAX comp_len=0 non-finite node={node}"
                );
                let what = format!(
                    "sparse tree FP4 NAX comp_len=0 node={node}"
                );
                assert_close_rel(&got, &want, 1e-2, &what);
            }
        }
    }

    #[test]
    fn sparse_indexer_scores_tree_mask_f32_masks_non_ancestors() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let t = 7usize;
        let (tree_mask, _tree_pos, _branches) = branching_tree_7(125);
        let m = 20usize;
        let tree_key_start = 8usize;
        let tree_key_count = 7usize;
        let scores = lcg_f32(t * m, 991, 10.0);
        let pb = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
        let mb =
            d.new_buffer_with_bytes(&encode_u32(&tree_mask)).unwrap();
        run_gpu(&q, |enc| {
            mla.sparse_indexer_scores_tree_mask_f32(
                enc,
                &pb,
                &mb,
                t as u32,
                m as u32,
                tree_key_start as u32,
                tree_key_count as u32,
            );
        });
        let got = decode_f32(pb.as_bytes());
        for row in 0..t {
            for col in 0..m {
                let mut want = scores[row * m + col];
                if (tree_key_start..tree_key_start + tree_key_count)
                    .contains(&col)
                {
                    let j = col - tree_key_start;
                    if ((tree_mask[row] >> j) & 1) == 0 {
                        want = f32::NEG_INFINITY;
                    }
                }
                assert_eq!(
                    got[row * m + col].to_bits(),
                    want.to_bits(),
                    "tree mask row={row} col={col}"
                );
            }
        }
    }

    #[test]
    fn fused_hc_pre_rmsnorm_act_quant_fp8_matches_unfused_exact() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        let dim = 5120usize;
        let hc_mult = 4usize;
        let eps = 1e-20f32;

        for (ti, &t) in [1usize, 4, 6, 8].iter().enumerate() {
            let seed = 4100u32 + (ti as u32) * 19;
            let h_vals = lcg_f32(t * hc_mult * dim, seed, 1.0);
            let pre_vals: Vec<f32> = lcg_f32(t * hc_mult, seed + 1, 0.25)
                .into_iter()
                .map(|v| v + 0.5)
                .collect();
            let norm_w_vals = lcg_f32(dim, seed + 2, 0.05);

            let hb = d.new_buffer_with_bytes(&encode_bf16(&h_vals)).unwrap();
            let preb = d.new_buffer_with_bytes(&encode_f32(&pre_vals)).unwrap();
            let wb = d.new_buffer_with_bytes(&encode_bf16(&norm_w_vals)).unwrap();

            let mixb = d.new_buffer(t * dim * 2).unwrap();
            let unfused_y = d.new_buffer(t * dim * 2).unwrap();
            let unfused_yq = d.new_buffer(t * dim * 2).unwrap();
            let fused_y = d.new_buffer(t * dim * 2).unwrap();
            let fused_yq = d.new_buffer(t * dim * 2).unwrap();
            let requant_yq = d.new_buffer(t * dim * 2).unwrap();

            run_gpu(&q, |enc| {
                mla.hc_pre_mix_bf16(enc, &hb, &preb, &mixb, t as u32, dim as u32);
                enc.memory_barrier_buffers();
                k.rmsnorm_bf16(
                    enc,
                    &mixb,
                    &wb,
                    &unfused_y,
                    t as u32,
                    dim as u32,
                    eps,
                );
                enc.memory_barrier_buffers();
                k.act_quant_fp8_gs32(
                    enc,
                    &unfused_y,
                    &unfused_yq,
                    t as u32,
                    dim as u32,
                );
            });

            run_gpu(&q, |enc| {
                k.hc_pre_rmsnorm_act_quant_fp8(
                    enc,
                    &hb,
                    &preb,
                    &wb,
                    &fused_y,
                    &fused_yq,
                    t as u32,
                    hc_mult as u32,
                    dim as u32,
                    eps,
                );
                enc.memory_barrier_buffers();
                k.act_quant_fp8_gs32(
                    enc,
                    &fused_y,
                    &requant_yq,
                    t as u32,
                    dim as u32,
                );
            });

            let fused_y_f32 = decode_bf16(fused_y.as_bytes());
            let unfused_y_f32 = decode_bf16(unfused_y.as_bytes());
            assert_close(
                &fused_y_f32,
                &unfused_y_f32,
                1e-3,
                &format!("hc_pre_rmsnorm_act_quant_fp8 out_bf16 T={t}"),
            );
            // Fused act_quant output must match act_quant_fp8_gs32(out_bf16) bit-for-bit.
            assert_eq!(
                fused_yq.as_bytes(),
                requant_yq.as_bytes(),
                "hc_pre_rmsnorm_act_quant_fp8 out_fp8_bf16 vs act_quant_fp8_gs32(out_bf16) T={t}"
            );
            // Also matches the full unfused hc_pre -> rmsnorm -> act_quant_fp8_gs32 chain.
            let fused_yq_f32 = decode_bf16(fused_yq.as_bytes());
            let unfused_yq_f32 = decode_bf16(unfused_yq.as_bytes());
            assert_close(
                &fused_yq_f32,
                &unfused_yq_f32,
                2e-3,
                &format!("hc_pre_rmsnorm_act_quant_fp8 out_fp8_bf16 vs unfused T={t}"),
            );
        }

        // Exact dyadic input: sumsq is power-of-two exact, so both out_bf16 and
        // out_fp8_bf16 match the unfused 3-kernel pipeline bit-for-bit.
        let t = 6usize;
        let h_dy = vec![0.5f32; t * hc_mult * dim];
        let pre_dy = vec![0.25f32; t * hc_mult];
        let w_dy = dyadic_vec(dim, 11);
        let hb = d.new_buffer_with_bytes(&encode_bf16(&h_dy)).unwrap();
        let preb = d.new_buffer_with_bytes(&encode_f32(&pre_dy)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w_dy)).unwrap();
        let mixb = d.new_buffer(t * dim * 2).unwrap();
        let unfused_y = d.new_buffer(t * dim * 2).unwrap();
        let unfused_yq = d.new_buffer(t * dim * 2).unwrap();
        let fused_y = d.new_buffer(t * dim * 2).unwrap();
        let fused_yq = d.new_buffer(t * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            mla.hc_pre_mix_bf16(enc, &hb, &preb, &mixb, t as u32, dim as u32);
            enc.memory_barrier_buffers();
            k.rmsnorm_bf16(enc, &mixb, &wb, &unfused_y, t as u32, dim as u32, eps);
            enc.memory_barrier_buffers();
            k.act_quant_fp8_gs32(
                enc,
                &unfused_y,
                &unfused_yq,
                t as u32,
                dim as u32,
            );
            k.hc_pre_rmsnorm_act_quant_fp8(
                enc,
                &hb,
                &preb,
                &wb,
                &fused_y,
                &fused_yq,
                t as u32,
                hc_mult as u32,
                dim as u32,
                eps,
            );
        });
        assert_eq!(
            fused_y.as_bytes(),
            unfused_y.as_bytes(),
            "hc_pre_rmsnorm_act_quant_fp8 dyadic out_bf16 bit-exact"
        );
        assert_eq!(
            fused_yq.as_bytes(),
            unfused_yq.as_bytes(),
            "hc_pre_rmsnorm_act_quant_fp8 dyadic out_fp8_bf16 bit-exact"
        );
    }

    #[test]
    fn mxfp8_linear_splitk_verify_matches_reference() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();

        let split_k = 4u32;
        let shapes = [(5120usize, 1024usize), (2304usize, 5120usize)];

        for (si, &(kk, n)) in shapes.iter().enumerate() {
            let seed = 5200u32 + (si as u32) * 37;
            let (w_words, scales, _w_f32) = build_mxfp8_random(n, kk, seed);
            let wb = d.new_buffer_with_bytes(&encode_u32(&w_words)).unwrap();
            let sb = d.new_buffer_with_bytes(&scales).unwrap();

            for &m in &[2usize, 6, 8] {
                let x = lcg_f32(m * kk, seed + m as u32, 0.001);
                let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();

                let partial_bytes = DeepSeekKernels::mxfp8_linear_splitk_partial_bytes(
                    m as u32,
                    n as u32,
                    split_k,
                );
                let partials = d.new_buffer(partial_bytes).unwrap();
                let ref_bf16 = d.new_buffer(m * n * 2).unwrap();
                let ref_f32 = d.new_buffer(m * n * 4).unwrap();
                let got_bf16 = d.new_buffer(m * n * 2).unwrap();
                let got_f32 = d.new_buffer(m * n * 4).unwrap();
                let got_non_nax_bf16 = d.new_buffer(m * n * 2).unwrap();
                let got_non_nax_f32 = d.new_buffer(m * n * 4).unwrap();

                run_gpu(&q, |enc| {
                    k.mxfp8_linear_bf16(
                        enc,
                        &xb,
                        &wb,
                        &sb,
                        &ref_bf16,
                        m as u32,
                        n as u32,
                        kk as u32,
                    );
                    k.mxfp8_linear_f32(
                        enc,
                        &xb,
                        &wb,
                        &sb,
                        &ref_f32,
                        m as u32,
                        n as u32,
                        kk as u32,
                    );
                });

                run_gpu(&q, |enc| {
                    k.mxfp8_linear_splitk_verify(
                        enc,
                        &xb,
                        &wb,
                        &sb,
                        &partials,
                        &got_bf16,
                        m as u32,
                        n as u32,
                        kk as u32,
                        split_k,
                    );
                    enc.memory_barrier_buffers();
                    k.mxfp8_linear_splitk_verify_f32(
                        enc,
                        &xb,
                        &wb,
                        &sb,
                        &partials,
                        &got_f32,
                        m as u32,
                        n as u32,
                        kk as u32,
                        split_k,
                    );
                });

                // Also test the quant_linear.metal non-NAX Split-K partial kernel
                // explicitly so both NAX and non-NAX backends are verified on M5.
                run_gpu(&q, |enc| {
                    k.mxfp8_linear_splitk_partial_f32(
                        enc,
                        &xb,
                        &wb,
                        &sb,
                        &partials,
                        m as u32,
                        n as u32,
                        kk as u32,
                        split_k,
                    );
                    enc.memory_barrier_buffers();
                    k.splitk_reduce_f32_to_bf16(
                        enc,
                        &partials,
                        &got_non_nax_bf16,
                        (m * n) as u32,
                        split_k,
                    );
                    k.splitk_reduce_f32(
                        enc,
                        &partials,
                        &got_non_nax_f32,
                        (m * n) as u32,
                        split_k,
                    );
                });

                let ref_bf16_v = decode_bf16(ref_bf16.as_bytes());
                let ref_f32_v = decode_f32(ref_f32.as_bytes());
                let got_bf16_v = decode_bf16(got_bf16.as_bytes());
                let got_f32_v = decode_f32(got_f32.as_bytes());
                let got_non_nax_bf16_v = decode_bf16(got_non_nax_bf16.as_bytes());
                let got_non_nax_f32_v = decode_f32(got_non_nax_f32.as_bytes());

                assert_close(
                    &got_bf16_v,
                    &ref_bf16_v,
                    1e-3,
                    &format!("splitk_verify bf16 M={m} K={kk} N={n}"),
                );
                assert_close(
                    &got_f32_v,
                    &ref_f32_v,
                    1e-3,
                    &format!("splitk_verify f32 M={m} K={kk} N={n}"),
                );
                assert_close(
                    &got_non_nax_bf16_v,
                    &ref_bf16_v,
                    1e-3,
                    &format!("splitk_verify non-nax bf16 M={m} K={kk} N={n}"),
                );
                assert_close(
                    &got_non_nax_f32_v,
                    &ref_f32_v,
                    1e-3,
                    &format!("splitk_verify non-nax f32 M={m} K={kk} N={n}"),
                );
            }
        }
    }

    #[test]
    fn flash_decode_mla_splitk_and_fused_rope_aq_match_single_pass() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");

        let h = 64usize;
        let dim = 512usize;
        let rd = 64usize;
        let window = 128usize;
        let comp_len = 600usize;
        let topk = 512usize;
        let row_bytes = dim / 2 + dim / 16;
        let scale = 1.0f32 / (dim as f32).sqrt();

        let comp_raw = lcg_f32(comp_len * dim, 4101, 0.5);
        let comp_raw_b = d.new_buffer_with_bytes(&encode_bf16(&comp_raw)).unwrap();
        let kvcb = d.new_buffer(comp_len * row_bytes).unwrap();
        run_gpu(&q, |enc| {
            mla.pack_fp4_gs16_e4m3(
                enc,
                &comp_raw_b,
                &kvcb,
                comp_len as u32,
                dim as u32,
            );
        });
        let sink = lcg_f32(h, 4102, 0.5);
        let sink_b = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
        let o_partials = d
            .new_buffer(DeepSeekKernels::sparse_mla_flash_o_partial_bytes(
                h as u32,
                dim as u32,
            ))
            .unwrap();
        let lse_partials = d
            .new_buffer(DeepSeekKernels::sparse_mla_flash_lse_partial_bytes(
                h as u32,
            ))
            .unwrap();

        for &t in &[1usize, 2, 5, 6, 16] {
            let old_local = 128usize;
            let local_len = old_local + t;
            let qv = lcg_f32(t * h * dim, 4200 + t as u32, 0.5);
            let kvl = lcg_f32(local_len * dim, 4300 + t as u32, 0.5);
            let cos_v = lcg_f32(t * (rd / 2), 4400 + t as u32, 1.0);
            let sin_v = lcg_f32(t * (rd / 2), 4500 + t as u32, 1.0);
            // Include invalid sentinels and an all-invalid 32-key block so
            // empty/partial splits are thoroughly exercised.
            let mut ci = vec![0i32; t * topk];
            for row in 0..t {
                for s in 0..topk {
                    ci[row * topk + s] = if s == 0 || (row == 0 && (64..96).contains(&s)) {
                        -1
                    } else if s == 1 {
                        comp_len as i32
                    } else {
                        ((row * 97 + s * 13) % comp_len) as i32
                    };
                }
            }

            let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
            let kvlb = d.new_buffer_with_bytes(&encode_bf16(&kvl)).unwrap();
            let cib = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
            let cosb = d.new_buffer_with_bytes(&encode_f32(&cos_v)).unwrap();
            let sinb = d.new_buffer_with_bytes(&encode_f32(&sin_v)).unwrap();

            let ref_out = d.new_buffer(t * h * dim * 2).unwrap();
            let ref_out_q = d.new_buffer(t * h * dim * 2).unwrap();
            let flash_out = d.new_buffer(t * h * dim * 2).unwrap();
            let flash_out_q = d.new_buffer(t * h * dim * 2).unwrap();
            let sentinel = vec![0x5Au8; t * h * dim * 2];
            let comb_out = d.new_buffer_with_bytes(&sentinel).unwrap();
            let comb_out_q = d.new_buffer(t * h * dim * 2).unwrap();

            let local_blocks = local_len.min(window).div_ceil(32) as u32;
            let split_k = DeepSeekKernels::sparse_mla_flash_splitk_recommended(
                t as u32,
                h as u32,
                comp_len as u32,
                topk as u32,
                local_blocks,
            );
            assert!(split_k > 1, "expected split_k > 1 for T={t} H={h}");

            run_gpu(&q, |enc| {
                let ok = k.sparse_mla_attn_sink_packed_fp4_nax_h16_at(
                    enc,
                    &qb,
                    0,
                    &kvlb,
                    0,
                    &kvcb,
                    &cib,
                    0,
                    &sink_b,
                    &ref_out,
                    0,
                    t as u32,
                    h as u32,
                    dim as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    old_local as i32,
                    scale,
                );
                assert!(ok);
                enc.memory_barrier_buffers();
                k.rope_act_quant_bf16(
                    enc,
                    &ref_out,
                    &cosb,
                    &sinb,
                    &ref_out_q,
                    t as u32,
                    h as u32,
                    dim as u32,
                    rd as u32,
                    true,
                );
            });

            run_gpu(&q, |enc| {
                let ok1 = k.sparse_mla_attn_sink_packed_fp4_flash_splitk_nax_h16_at(
                    enc,
                    &qb,
                    0,
                    &kvlb,
                    0,
                    &kvcb,
                    &cib,
                    0,
                    &o_partials,
                    &lse_partials,
                    t as u32,
                    h as u32,
                    dim as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    old_local as i32,
                    scale,
                    split_k,
                );
                assert!(ok1);
                enc.memory_barrier_buffers();
                let ok2 = k.sparse_mla_flash_reduce_rope_aq_bf16_at(
                    enc,
                    &o_partials,
                    &lse_partials,
                    &sink_b,
                    &cosb,
                    0,
                    &sinb,
                    0,
                    &flash_out,
                    0,
                    &flash_out_q,
                    0,
                    t as u32,
                    h as u32,
                    dim as u32,
                    rd as u32,
                    split_k,
                    true,
                );
                assert!(ok2);
            });

            run_gpu(&q, |enc| {
                let ok = k.sparse_mla_attn_sink_packed_fp4_flash_rope_aq_nax_h16_at(
                    enc,
                    &qb,
                    0,
                    &kvlb,
                    0,
                    &kvcb,
                    &cib,
                    0,
                    &sink_b,
                    &cosb,
                    0,
                    &sinb,
                    0,
                    &o_partials,
                    &lse_partials,
                    &comb_out,
                    0,
                    &comb_out_q,
                    0,
                    t as u32,
                    h as u32,
                    dim as u32,
                    rd as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    old_local as i32,
                    scale,
                );
                assert!(ok);
            });

            let ref_o = decode_bf16(ref_out.as_bytes());
            let got_o = decode_bf16(flash_out.as_bytes());
            let ref_oq = decode_bf16(ref_out_q.as_bytes());
            let got_oq = decode_bf16(flash_out_q.as_bytes());
            assert_close(&got_o, &ref_o, 1e-3, &format!("flash MLA out T={t}"));
            // FP8 E4M3 group-32 quantization has 1-ULP step 1/256 (~0.0039) at boundary crossings.
            assert_close(&got_oq, &ref_oq, 5e-3, &format!("flash MLA out_q T={t}"));
            // Verify plain BF16 out buffer is untouched when write_plain_out=false.
            assert_eq!(comb_out.as_bytes(), sentinel.as_slice(), "sentinel untouched T={t}");
            assert_eq!(
                comb_out_q.as_bytes(),
                flash_out_q.as_bytes(),
                "combined flash MLA out_q matches explicit 2-pass T={t}"
            );
        }

        // Non-zero byte-offset test (batched decode layout).
        let row_off = 2usize;
        let n_b = 3usize;
        let total_t = row_off + n_b;
        let old_local = 64usize;
        let local_len = old_local + n_b;
        let qv = lcg_f32(total_t * h * dim, 4601, 0.5);
        let kvl = lcg_f32(local_len * dim, 4602, 0.5);
        let cos_v = lcg_f32(total_t * (rd / 2), 4603, 1.0);
        let sin_v = lcg_f32(total_t * (rd / 2), 4604, 1.0);
        let ci: Vec<i32> = (0..n_b * topk)
            .map(|i| ((i * 19 + 7) % comp_len) as i32)
            .collect();
        let qb = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
        let kvlb = d.new_buffer_with_bytes(&encode_bf16(&kvl)).unwrap();
        let cib = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
        let cosb = d.new_buffer_with_bytes(&encode_f32(&cos_v)).unwrap();
        let sinb = d.new_buffer_with_bytes(&encode_f32(&sin_v)).unwrap();
        let q_off = row_off * h * dim * 2;
        let rope_off = row_off * (rd / 2) * 4;
        let ref_out = d.new_buffer(total_t * h * dim * 2).unwrap();
        let ref_out_q = d.new_buffer(total_t * h * dim * 2).unwrap();
        let got_out = d.new_buffer(total_t * h * dim * 2).unwrap();
        let got_out_q = d.new_buffer(total_t * h * dim * 2).unwrap();
        run_gpu(&q, |enc| {
            assert!(k.sparse_mla_attn_sink_packed_fp4_nax_h16_at(
                enc,
                &qb,
                q_off,
                &kvlb,
                0,
                &kvcb,
                &cib,
                0,
                &sink_b,
                &ref_out,
                q_off,
                n_b as u32,
                h as u32,
                dim as u32,
                local_len as u32,
                window as u32,
                comp_len as u32,
                topk as u32,
                old_local as i32,
                scale,
            ));
            enc.memory_barrier_buffers();
            k.rope_act_quant_bf16(
                enc,
                &ref_out,
                &cosb,
                &sinb,
                &ref_out_q,
                total_t as u32,
                h as u32,
                dim as u32,
                rd as u32,
                true,
            );
        });
        run_gpu(&q, |enc| {
            assert!(k.sparse_mla_attn_sink_packed_fp4_flash_rope_aq_nax_h16_at(
                enc,
                &qb,
                q_off,
                &kvlb,
                0,
                &kvcb,
                &cib,
                0,
                &sink_b,
                &cosb,
                rope_off,
                &sinb,
                rope_off,
                &o_partials,
                &lse_partials,
                &got_out,
                q_off,
                &got_out_q,
                q_off,
                n_b as u32,
                h as u32,
                dim as u32,
                rd as u32,
                local_len as u32,
                window as u32,
                comp_len as u32,
                topk as u32,
                old_local as i32,
                scale,
            ));
        });
        let ref_slice = &decode_bf16(ref_out_q.as_bytes())[row_off * h * dim..];
        let got_slice = &decode_bf16(got_out_q.as_bytes())[row_off * h * dim..];
        assert_close(got_slice, ref_slice, 5e-3, "flash MLA byte-offset out_q");
    }

    #[test]
    fn sparse_indexer_candidate_blocks_2pass_matches_single_pass() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();

        for (t, m, block_size, block_cols, force_tail) in [
            (5usize, 4096usize, 64usize, 16usize, u32::MAX),
            (5usize, 4096usize, 64usize, 16usize, 60u32),
            (6usize, 8300usize, 64usize, 32usize, u32::MAX),
            (4usize, 8300usize, 64usize, 32usize, 125u32),
        ] {
            let n_blocks = m.div_ceil(block_size);
            let mut scores = lcg_f32(t * m, 5100 + m as u32, 10.0);
            // Inject exact ties across adjacent blocks to verify identical tie-break order.
            for row in 0..t {
                for b in (10..n_blocks).step_by(7) {
                    let idx = row * m + b * block_size;
                    if idx < (row + 1) * m {
                        scores[idx] = 7.5;
                    }
                }
            }
            let sb = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
            let bmax = d.new_buffer(t * n_blocks * 4).unwrap();
            let out_1p = d.new_buffer(t * block_cols * 4).unwrap();
            let out_2p = d.new_buffer(t * block_cols * 4).unwrap();
            let q_start = (m * 2).saturating_sub(t + 4) as i32;

            run_gpu(&q, |enc| {
                mla.sparse_indexer_candidate_blocks_force_tail_at(
                    enc,
                    &sb,
                    &out_1p,
                    0,
                    t as u32,
                    m as u32,
                    block_cols as u32,
                    block_size as u32,
                    2,
                    q_start,
                    force_tail,
                );
            });
            run_gpu(&q, |enc| {
                mla.sparse_indexer_candidate_blocks_2pass_force_tail_at(
                    enc,
                    &sb,
                    &bmax,
                    &out_2p,
                    0,
                    t as u32,
                    m as u32,
                    block_cols as u32,
                    block_size as u32,
                    2,
                    q_start,
                    force_tail,
                );
            });
            assert_eq!(
                decode_i32(out_2p.as_bytes()),
                decode_i32(out_1p.as_bytes()),
                "2-pass candidate blocks mismatch t={t} m={m} force_tail={force_tail}"
            );
        }
    }

    #[test]
    fn wo_a_grouped_act_quant_only_nax_matches_fused_yq() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let g = 4usize;
        let r = 64usize;
        let kk = 128usize;
        let gr = g * r;
        let x = lcg_f32(16 * g * kk, 5201, 0.1);
        let w = lcg_f32(g * r * kk, 5202, 0.5);
        let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
        let wb = d.new_buffer_with_bytes(&encode_bf16(&w)).unwrap();

        for &t in &[2usize, 5, 6, 8, 16] {
            let y_ref = d.new_buffer(t * gr * 2).unwrap();
            let yq_ref = d.new_buffer(t * gr * 2).unwrap();
            let yq_only = d.new_buffer(t * gr * 2).unwrap();
            run_gpu(&q, |enc| {
                assert!(k.wo_a_grouped_act_quant_nax_bf16(
                    enc,
                    &xb,
                    &wb,
                    &y_ref,
                    &yq_ref,
                    t as u32,
                    g as u32,
                    r as u32,
                    kk as u32,
                ));
            });
            run_gpu(&q, |enc| {
                assert!(k.wo_a_grouped_act_quant_only_nax_bf16(
                    enc,
                    &xb,
                    &wb,
                    &yq_only,
                    t as u32,
                    g as u32,
                    r as u32,
                    kk as u32,
                ));
            });
            assert_eq!(
                yq_only.as_bytes(),
                yq_ref.as_bytes(),
                "wo_a_grouped_act_quant_only mismatch T={t}"
            );
        }
    }

    #[test]
    fn nax_mxfp4_grouped_ps3_block_contiguous_matches_raw_and_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        assert!(k.nax_available(), "NAX unavailable");
        let n = 64usize;
        let e = 8usize;
        let t = 6usize;
        let limit = 10.0f32;
        let (
            grp_expert,
            grp_count,
            grp_tokens,
            grp_routes,
            token_idx,
            expert_idx,
            r,
        ) = mixed_group_layout(t);
        let geb = d.new_buffer_with_bytes(&encode_u32(&grp_expert)).unwrap();
        let gcb = d.new_buffer_with_bytes(&encode_u32(&grp_count)).unwrap();
        let gtb = d.new_buffer_with_bytes(&encode_u32(&grp_tokens)).unwrap();
        let grb = d.new_buffer_with_bytes(&encode_u32(&grp_routes)).unwrap();
        let weight = lcg_f32(r, 5305, 1.0);
        let wb = d.new_buffer_with_bytes(&encode_f32(&weight)).unwrap();

        for &kk in &[2048usize, 2304usize] {
            let (w1_bytes, w3_bytes, s1_raw, s3_raw) =
                build_fp4_tensor(e, n, kk, 5310 + kk as u32);
            let w1b = d.new_buffer_with_bytes(&w1_bytes).unwrap();
            let w3b = d.new_buffer_with_bytes(&w3_bytes).unwrap();
            let s1b = d.new_buffer_with_bytes(&s1_raw).unwrap();
            let s3b = d.new_buffer_with_bytes(&s3_raw).unwrap();
            let s1_packed = pack_e8m0_rows(&s1_raw, e * n, kk / 32).unwrap();
            let s3_packed = pack_e8m0_rows(&s3_raw, e * n, kk / 32).unwrap();
            let s1pb = d.new_buffer_with_bytes(&s1_packed).unwrap();
            let s3pb = d.new_buffer_with_bytes(&s3_packed).unwrap();
            let x = lcg_f32(t * kk, 5320 + kk as u32, 0.1);
            let xb = d.new_buffer_with_bytes(&encode_bf16(&x)).unwrap();
            let xq = decode_bf16(&encode_bf16(&x));
            let gu_raw = d.new_buffer(r * n * 2).unwrap();
            let gu_ps3 = d.new_buffer(r * n * 2).unwrap();
            run_gpu(&q, |enc| {
                assert!(k.mxfp4_expert_gate_up_swiglu_grouped_nax(
                    enc, &xb, &w1b, &s1b, &w3b, &s3b,
                    &geb, &gcb, &gtb, &grb, &wb, &gu_raw,
                    t as u32, n as u32, kk as u32, e as u32, r as u32, limit,
                ));
                assert!(k.mxfp4_expert_gate_up_swiglu_grouped_nax_ps3(
                    enc, &xb, &w1b, &s1pb, &w3b, &s3pb,
                    &geb, &gcb, &gtb, &grb, &wb, &gu_ps3,
                    t as u32, n as u32, kk as u32, e as u32, r as u32, limit,
                ));
            });
            assert_eq!(
                gu_ps3.as_bytes(),
                gu_raw.as_bytes(),
                "block-contiguous gate_up ps3 vs raw K={kk}"
            );
            let mut want_gu = vec![0.0f32; r * n];
            for ri in 0..r {
                let row = gate_up_route_ref(
                    &xq, token_idx[ri] as usize, expert_idx[ri] as usize,
                    n, kk, &w1_bytes, &w3_bytes, &s1_raw, &s3_raw, limit,
                    weight[ri],
                );
                want_gu[ri * n..(ri + 1) * n].copy_from_slice(&row);
            }
            assert_close_rel(
                &decode_bf16(gu_ps3.as_bytes()),
                &want_gu,
                1e-3,
                &format!("block-contiguous gate_up ps3 vs CPU K={kk}"),
            );

            let (w2_bytes, _, s2_raw, _) =
                build_fp4_tensor(e, n, kk, 5330 + kk as u32);
            let w2b = d.new_buffer_with_bytes(&w2_bytes).unwrap();
            let s2b = d.new_buffer_with_bytes(&s2_raw).unwrap();
            let s2_packed = pack_e8m0_rows(&s2_raw, e * n, kk / 32).unwrap();
            let s2pb = d.new_buffer_with_bytes(&s2_packed).unwrap();
            let h = lcg_f32(r * kk, 5340 + kk as u32, 0.25);
            let hb = d.new_buffer_with_bytes(&encode_bf16(&h)).unwrap();
            let dn_raw = d.new_buffer(r * n * 4).unwrap();
            let dn_ps3 = d.new_buffer(r * n * 4).unwrap();
            run_gpu(&q, |enc| {
                assert!(k.mxfp4_expert_down_weighted_grouped_nax(
                    enc, &hb, &w2b, &s2b,
                    &geb, &gcb, &grb, &dn_raw,
                    n as u32, kk as u32, e as u32, r as u32,
                ));
                assert!(k.mxfp4_expert_down_weighted_grouped_nax_ps3(
                    enc, &hb, &w2b, &s2pb,
                    &geb, &gcb, &grb, &dn_ps3,
                    n as u32, kk as u32, e as u32, r as u32,
                ));
            });
            let got_dn_raw = decode_f32(dn_raw.as_bytes());
            let got_dn_ps3 = decode_f32(dn_ps3.as_bytes());
            assert_eq!(
                dn_ps3.as_bytes(),
                dn_raw.as_bytes(),
                "block-contiguous down ps3 vs raw K={kk}"
            );
            let mut want_dn = vec![0.0f32; r * n];
            for ri in 0..r {
                let row = down_route_ref(
                    &h[ri * kk..(ri + 1) * kk], expert_idx[ri] as usize,
                    n, kk, &w2_bytes, &s2_raw,
                );
                want_dn[ri * n..(ri + 1) * n].copy_from_slice(&row);
            }
            assert_close_rel(
                &got_dn_raw,
                &want_dn,
                1e-4,
                &format!("block-contiguous down raw vs CPU K={kk}"),
            );
            assert_close_rel(
                &got_dn_ps3,
                &want_dn,
                1e-4,
                &format!("block-contiguous down ps3 vs CPU K={kk}"),
            );
        }
    }

    #[test]
    fn map_experts_to_slots_and_zero_tail_bounded_tail_only() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let k = DeepSeekKernels::new(&d).unwrap();
        let e = 16usize;
        let r = 6usize;
        let layer_idx = 36u32;
        let mut e2s = vec![u32::MAX; e];
        e2s[1] = 0;
        e2s[2] = 1;
        let gate_miss = [1u32, 9, 2, 1, 2, 1];
        let gib = d.new_buffer_with_bytes(&encode_u32(&gate_miss)).unwrap();
        let e2sb = d.new_buffer_with_bytes(&encode_u32(&e2s)).unwrap();
        let logb = d.new_buffer(40 * r * 4).unwrap();
        let outs = d.new_buffer(r * 4).unwrap();
        let miss = d.new_buffer_with_bytes(&encode_u32(&[u32::MAX])).unwrap();
        let total_slots = 512usize;
        let slot_start = 100u32;
        let slot_count = 284u32; // bounded tail for layer 36 of 40
        let init_args: Vec<u32> = (0..(total_slots * 3) as u32)
            .map(|i| i + 1000)
            .collect();
        let args = d.new_buffer_with_bytes(&encode_u32(&init_args)).unwrap();
        run_gpu(&q, |enc| {
            k.map_experts_to_slots_and_zero_tail(
                enc,
                &gib,
                &e2sb,
                &outs,
                &logb,
                &miss,
                r as u32,
                e as u32,
                layer_idx,
                &args,
                slot_start,
                slot_count,
            );
        });
        assert_eq!(decode_u32(miss.as_bytes()), vec![layer_idx]);
        let got = decode_u32(args.as_bytes());
        let start = slot_start as usize * 3;
        let end = (slot_start + slot_count) as usize * 3;
        for (i, &v) in got.iter().enumerate() {
            let want = if i >= start && i < end { 0 } else { init_args[i] };
            assert_eq!(v, want, "bounded tail word {i}");
        }
    }
}
