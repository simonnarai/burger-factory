//! DeepSeek-V4.1 vision tower kernel parity tests (GPU vs pure-CPU reference)
//! and a live oMLX cross-check test.

use bf_models::deepseek_v41::{DeepSeekV41VisionConfig, get_vision_cos_sin};

#[test]
fn vision_config_and_cos_sin_cpu_sanity() {
    let cfg = DeepSeekV41VisionConfig::default();
    assert_eq!(cfg.head_dim(), 64);
    assert_eq!(cfg.patch_dim(), 588);
    assert_eq!(cfg.aligned_grid(12, 12), (4, 4));
    assert_eq!(cfg.aligned_grid(10, 11), (4, 4));
    let (cos, sin) = get_vision_cos_sin(2, 3, 32, 10_000.0);
    assert_eq!(cos.len(), 2 * 3 * 32);
    assert_eq!(sin.len(), 2 * 3 * 32);
    // Patch (0,0) has all-zero positions -> cos=1, sin=0.
    for d in 0..32 {
        assert!((cos[d] - 1.0).abs() < 1e-6);
        assert!(sin[d].abs() < 1e-6);
    }
    // sin^2 + cos^2 == 1 everywhere.
    for (c, s) in cos.iter().zip(sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }
}

#[cfg(target_os = "macos")]
mod gpu {
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Instant;

    use bf_metal::{Buffer, CommandQueue, Device};
    use bf_models::deepseek_v41::{
        DeepSeekKernels, MlaDsaKernels, VisionEncoder, VisionKernels,
        get_vision_cos_sin,
    };
    use bf_weights::SafetensorsStore;
    use half::bf16;

    fn device() -> Device {
        Device::system_default().expect("Metal device")
    }

    fn queue(device: &Device) -> CommandQueue {
        device.new_command_queue().expect("Metal command queue")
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

    fn lcg_f32(n: usize, seed: u32, amp: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = ((x >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0;
            out.push(v * amp);
        }
        out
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

    fn buffer_from_f32(device: &Device, vals: &[f32]) -> Buffer {
        device.new_buffer_with_bytes(&encode_f32(vals)).unwrap()
    }

    fn buffer_from_bf16(device: &Device, vals: &[f32]) -> Buffer {
        device.new_buffer_with_bytes(&encode_bf16(vals)).unwrap()
    }

    fn read_bf16(buf: &Buffer, n: usize) -> Vec<f32> {
        decode_bf16(&buf.as_bytes()[..n * 2])
    }

    fn metrics(actual: &[f32], expected: &[f32]) -> (f32, f32) {
        assert_eq!(actual.len(), expected.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut ne = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            let af = a as f64;
            let ef = e as f64;
            dot += af * ef;
            na += af * af;
            ne += ef * ef;
            max_abs = max_abs.max((a - e).abs());
        }
        let cos = if na == 0.0 || ne == 0.0 {
            1.0
        } else {
            (dot / (na.sqrt() * ne.sqrt())) as f32
        };
        (cos, max_abs)
    }

    fn assert_close(actual: &[f32], expected: &[f32], cos_min: f32, max_abs: f32, what: &str) {
        let (cos, diff) = metrics(actual, expected);
        println!("{what}: cos={cos:.8} max_abs={diff:.6e}");
        assert!(cos >= cos_min, "{what}: cos {cos} < {cos_min}");
        assert!(diff <= max_abs, "{what}: max_abs {diff} > {max_abs}");
    }

    #[test]
    fn parity_vision_bf16_linear_bias() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        // Include odd/tail dimensions plus a larger aligned case.
        for (n, m, k, has_bias) in [
            (5usize, 7usize, 13usize, true),
            (37, 70, 130, false),
            (3, 33, 588, true),
        ] {
            let x = lcg_f32(n * k, 11, 0.8);
            let w = lcg_f32(m * k, 23, 0.3);
            let bias = lcg_f32(m, 37, 0.5);
            let xb = buffer_from_bf16(&device, &x);
            let wb = buffer_from_bf16(&device, &w);
            let bb = buffer_from_bf16(&device, &bias);
            let yb = device.new_buffer(n * m * 2).unwrap();
            run_gpu(&queue, |enc| {
                kernels.linear_bias(
                    enc,
                    &xb,
                    &wb,
                    &bb,
                    &yb,
                    n as u32,
                    m as u32,
                    k as u32,
                    has_bias,
                );
            });
            let actual = read_bf16(&yb, n * m);
            let xq: Vec<f32> = x
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect();
            let wq: Vec<f32> = w
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect();
            let bq: Vec<f32> = bias
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect();
            let mut expected = vec![0.0f32; n * m];
            for r in 0..n {
                for c in 0..m {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += xq[r * k + kk] * wq[c * k + kk];
                    }
                    if has_bias {
                        acc += bq[c];
                    }
                    expected[r * m + c] = bf16::from_f32(acc).to_f32();
                }
            }
            assert_close(
                &actual,
                &expected,
                0.9999,
                0.02,
                &format!("linear_bias n={n} m={m} k={k} bias={has_bias}"),
            );
        }
    }

    #[test]
    fn parity_vision_rmsnorm_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let (rows, d) = (5usize, 1024usize);
        let x = lcg_f32(rows * d, 41, 1.5);
        let w = lcg_f32(d, 43, 1.0);
        let xb = buffer_from_bf16(&device, &x);
        let wb = buffer_from_bf16(&device, &w);
        let yb = device.new_buffer(rows * d * 2).unwrap();
        run_gpu(&queue, |enc| {
            kernels.rmsnorm(enc, &xb, &wb, &yb, rows as u32, d as u32, 1e-6);
        });
        let actual = read_bf16(&yb, rows * d);
        let xq: Vec<f32> = x.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let wq: Vec<f32> = w.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let mut expected = vec![0.0f32; rows * d];
        for r in 0..rows {
            let mut sumsq = 0.0f32;
            for c in 0..d {
                let v = xq[r * d + c];
                sumsq += v * v;
            }
            let inv = 1.0f32 / (sumsq / d as f32 + 1e-6).sqrt();
            for c in 0..d {
                expected[r * d + c] =
                    bf16::from_f32(xq[r * d + c] * inv * wq[c]).to_f32();
            }
        }
        assert_close(&actual, &expected, 0.99999, 0.05, "rmsnorm");
    }

    #[test]
    fn parity_vision_qkv_rope2d_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let (n_h, n_w, h, hd) = (3usize, 4usize, 4usize, 64usize);
        let n = n_h * n_w;
        let d = h * hd;
        let qkv = lcg_f32(n * 3 * d, 51, 1.0);
        let (cos, sin) = get_vision_cos_sin(n_h, n_w, hd / 2, 10_000.0);
        let qkvb = buffer_from_bf16(&device, &qkv);
        let cosb = buffer_from_f32(&device, &cos);
        let sinb = buffer_from_f32(&device, &sin);
        let qb = device.new_buffer(n * d * 2).unwrap();
        let kb = device.new_buffer(n * d * 2).unwrap();
        let vb = device.new_buffer(n * d * 2).unwrap();
        run_gpu(&queue, |enc| {
            kernels.qkv_rope2d(
                enc,
                &qkvb,
                &cosb,
                &sinb,
                &qb,
                &kb,
                &vb,
                n as u32,
                h as u32,
                hd as u32,
            );
        });
        let aq = read_bf16(&qb, n * d);
        let ak = read_bf16(&kb, n * d);
        let av = read_bf16(&vb, n * d);
        let qq: Vec<f32> = qkv.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let half = hd / 2;
        let mut eq = vec![0.0f32; n * d];
        let mut ek = vec![0.0f32; n * d];
        let mut ev = vec![0.0f32; n * d];
        for nidx in 0..n {
            for hh in 0..h {
                let obase = (nidx * h + hh) * hd;
                for kind in 0..3usize {
                    let base = nidx * 3 * d + kind * d + hh * hd;
                    let dst = if kind == 0 {
                        &mut eq
                    } else if kind == 1 {
                        &mut ek
                    } else {
                        &mut ev
                    };
                    if kind < 2 {
                        for i in 0..half {
                            let c = cos[nidx * half + i];
                            let s = sin[nidx * half + i];
                            let x1 = qq[base + i];
                            let x2 = qq[base + half + i];
                            dst[obase + i] = bf16::from_f32(x1 * c - x2 * s).to_f32();
                            dst[obase + half + i] =
                                bf16::from_f32(x2 * c + x1 * s).to_f32();
                        }
                    } else {
                        for i in 0..hd {
                            dst[obase + i] = qq[base + i];
                        }
                    }
                }
            }
        }
        assert_close(&aq, &eq, 0.99999, 0.05, "qkv_rope q");
        assert_close(&ak, &ek, 0.99999, 0.05, "qkv_rope k");
        assert_close(&av, &ev, 1.0, 0.0, "qkv_rope v");
    }

    #[test]
    fn parity_vision_full_sdpa_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let (n, h, hd) = (11usize, 2usize, 64usize);
        let q = lcg_f32(n * h * hd, 61, 1.0);
        let k = lcg_f32(n * h * hd, 67, 1.0);
        let v = lcg_f32(n * h * hd, 71, 1.0);
        let qb = buffer_from_bf16(&device, &q);
        let kb = buffer_from_bf16(&device, &k);
        let vb = buffer_from_bf16(&device, &v);
        let ob = device.new_buffer(n * h * hd * 2).unwrap();
        let scale = 1.0f32 / (hd as f32).sqrt();
        run_gpu(&queue, |enc| {
            kernels.full_sdpa(
                enc,
                &qb,
                &kb,
                &vb,
                &ob,
                n as u32,
                h as u32,
                hd as u32,
                scale,
            );
        });
        let actual = read_bf16(&ob, n * h * hd);
        let qq: Vec<f32> = q.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        let kk: Vec<f32> = k.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        let vv: Vec<f32> = v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        let mut expected = vec![0.0f32; n * h * hd];
        for head in 0..h {
            for qi in 0..n {
                let mut scores = vec![0.0f32; n];
                let mut maxs = f32::NEG_INFINITY;
                for kj in 0..n {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qq[(qi * h + head) * hd + d]
                            * kk[(kj * h + head) * hd + d];
                    }
                    scores[kj] = dot * scale;
                    maxs = maxs.max(scores[kj]);
                }
                let mut denom = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - maxs).exp();
                    denom += *s;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for kj in 0..n {
                        acc += (scores[kj] / denom)
                            * vv[(kj * h + head) * hd + d];
                    }
                    expected[(qi * h + head) * hd + d] =
                        bf16::from_f32(acc).to_f32();
                }
            }
        }
        assert_close(&actual, &expected, 0.9999, 0.05, "full_sdpa");
    }

    #[test]
    fn parity_vision_swiglu_split_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let (n, i) = (4usize, 37usize);
        let w1 = lcg_f32(n * 2 * i, 73, 2.0);
        let w1b = buffer_from_bf16(&device, &w1);
        let yb = device.new_buffer(n * i * 2).unwrap();
        run_gpu(&queue, |enc| {
            kernels.swiglu_split(enc, &w1b, &yb, n as u32, i as u32);
        });
        let actual = read_bf16(&yb, n * i);
        let wq: Vec<f32> = w1.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let mut expected = vec![0.0f32; n * i];
        for r in 0..n {
            for c in 0..i {
                let g = wq[r * 2 * i + c];
                let u = wq[r * 2 * i + i + c];
                let silu = g / (1.0 + (-g).exp());
                expected[r * i + c] = bf16::from_f32(silu * u).to_f32();
            }
        }
        assert_close(&actual, &expected, 0.99999, 0.05, "swiglu_split");
    }

    #[test]
    fn parity_vision_aligner_pixel_shuffle_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        // 5x7 is not a multiple of 3: padding rows/cols must be zeros.
        for (n_h, n_w, d) in [(5usize, 7usize, 8usize), (12, 12, 16), (2, 2, 4)] {
            let x = lcg_f32(n_h * n_w * d, 79, 1.0);
            let xb = buffer_from_bf16(&device, &x);
            let out_h = n_h.div_ceil(3);
            let out_w = n_w.div_ceil(3);
            let yb = device
                .new_buffer(out_h * out_w * d * 9 * 2)
                .unwrap();
            run_gpu(&queue, |enc| {
                kernels.aligner_pixel_shuffle(
                    enc,
                    &xb,
                    &yb,
                    n_h as u32,
                    n_w as u32,
                    d as u32,
                    3,
                );
            });
            let actual_bits = &yb.as_bytes()[..out_h * out_w * d * 9 * 2];
            let xq_bits = encode_bf16(&x);
            let mut expected_bits = vec![0u8; out_h * out_w * d * 9 * 2];
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let tok = oh * out_w + ow;
                    for dd in 0..d {
                        for rh in 0..3 {
                            for rw in 0..3 {
                                let ih = oh * 3 + rh;
                                let iw = ow * 3 + rw;
                                let out_idx = ((tok * d + dd) * 9 + rh * 3 + rw) * 2;
                                if ih < n_h && iw < n_w {
                                    let in_idx = ((ih * n_w + iw) * d + dd) * 2;
                                    expected_bits[out_idx..out_idx + 2]
                                        .copy_from_slice(&xq_bits[in_idx..in_idx + 2]);
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                actual_bits, expected_bits,
                "pixel shuffle n_h={n_h} n_w={n_w} d={d}"
            );
        }
    }

    fn erf_f64(x: f64) -> f64 {
        let ax = x.abs();
        if ax > 6.0 {
            return x.signum();
        }
        // Taylor series for erf (converges well for |x| <= 6).
        let mut term = ax;
        let mut sum = ax;
        for n in 1..200 {
            term *= -ax * ax / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-16 {
                break;
            }
        }
        let v = 2.0 / std::f64::consts::PI.sqrt() * sum;
        if x < 0.0 { -v } else { v }
    }

    #[test]
    fn parity_vision_gelu_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let mut vals: Vec<f32> = lcg_f32(257, 83, 5.0);
        vals.extend([-10.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 10.0]);
        let xb = buffer_from_bf16(&device, &vals);
        let yb = device.new_buffer(vals.len() * 2).unwrap();
        run_gpu(&queue, |enc| {
            kernels.gelu(enc, &xb, &yb, vals.len() as u32);
        });
        let actual = read_bf16(&yb, vals.len());
        let mut expected = Vec::with_capacity(vals.len());
        for &v in &vals {
            let x = bf16::from_f32(v).to_f32() as f64;
            let g = 0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2));
            expected.push(bf16::from_f32(g as f32).to_f32());
        }
        let (cos, diff) = metrics(&actual, &expected);
        println!("gelu: cos={cos:.8} max_abs={diff:.6e}");
        assert!(cos >= 0.999999);
        assert!(diff <= 0.02, "gelu max_abs {diff}");
    }

    #[test]
    fn parity_vision_splice_embeddings_bf16() {
        let device = device();
        let queue = queue(&device);
        let kernels = VisionKernels::new(&device).unwrap();
        let (t, hc, d) = (12usize, 4usize, 16usize);
        let h = lcg_f32(t * hc * d, 89, 1.0);
        let feats = lcg_f32(3 * d, 97, 1.0);
        let start = lcg_f32(d, 101, 1.0);
        let newline = lcg_f32(d, 103, 1.0);
        let end = lcg_f32(d, 107, 1.0);
        let types: Vec<u8> = vec![0, 1, 1, 2, 1, 3];
        let span_start = 3usize;
        let hb = buffer_from_bf16(&device, &h);
        let fb = buffer_from_bf16(&device, &feats);
        let sb = buffer_from_bf16(&device, &start);
        let nb = buffer_from_bf16(&device, &newline);
        let eb = buffer_from_bf16(&device, &end);
        let tb = device.new_buffer_with_bytes(&types).unwrap();
        run_gpu(&queue, |enc| {
            kernels.splice_embeddings(
                enc,
                &hb,
                &fb,
                &sb,
                &nb,
                &eb,
                &tb,
                types.len() as u32,
                span_start as u32,
                hc as u32,
                d as u32,
                0,
                0,
            );
        });
        let actual_bits = &hb.as_bytes()[..t * hc * d * 2];
        let h_bits = encode_bf16(&h);
        let mut expected_bits = h_bits.clone();
        let fq: Vec<f32> = feats
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect();
        let sq: Vec<f32> = start.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let nq: Vec<f32> = newline
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect();
        let eq: Vec<f32> = end.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let mut feat_idx = 0usize;
        for (k, &kind) in types.iter().enumerate() {
            let src: &[f32] = match kind {
                0 => &sq,
                1 => {
                    let s = &fq[feat_idx * d..(feat_idx + 1) * d];
                    feat_idx += 1;
                    s
                }
                2 => &nq,
                _ => &eq,
            };
            let src_bits = encode_bf16(src);
            for s in 0..hc {
                let base = ((span_start + k) * hc + s) * d * 2;
                expected_bits[base..base + d * 2].copy_from_slice(&src_bits);
            }
        }
        assert_eq!(actual_bits, expected_bits, "splice embeddings");
    }

    #[test]
    fn parity_gate_bias_vl_masking() {
        let device = device();
        let queue = queue(&device);
        let kernels = DeepSeekKernels::new(&device).unwrap();
        let (t, e, topk) = (4usize, 64usize, 4usize);
        let route_scale = 1.5f32;
        let scores = lcg_f32(t * e, 109, 2.0);
        let bias = lcg_f32(e, 113, 0.2);
        let bias_vl = lcg_f32(e, 127, 0.2);
        let mask: Vec<u8> = vec![0, 1, 0, 1];
        let sb = buffer_from_f32(&device, &scores);
        let bb = buffer_from_f32(&device, &bias);
        let vb = buffer_from_f32(&device, &bias_vl);
        let mb = device.new_buffer_with_bytes(&mask).unwrap();
        let idxb = device.new_buffer(t * topk * 4).unwrap();
        let wb = device.new_buffer(t * topk * 4).unwrap();
        let idx_plain = device.new_buffer(t * topk * 4).unwrap();
        let w_plain = device.new_buffer(t * topk * 4).unwrap();
        run_gpu(&queue, |enc| {
            kernels.gate_topk_from_scores_ssp_masked(
                enc,
                &sb,
                &bb,
                &vb,
                &mb,
                &idxb,
                &wb,
                t as u32,
                e as u32,
                topk as u32,
                route_scale,
            );
            kernels.gate_topk_from_scores_ssp(
                enc,
                &sb,
                &bb,
                &idx_plain,
                &w_plain,
                t as u32,
                e as u32,
                topk as u32,
                route_scale,
            );
        });
        let actual_idx: Vec<u32> = idxb
            .as_bytes()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let actual_w = decode_f32(&wb.as_bytes()[..t * topk * 4]);
        let plain_idx: Vec<u32> = idx_plain
            .as_bytes()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let plain_w = decode_f32(&w_plain.as_bytes()[..t * topk * 4]);

        // CPU reference.
        let mut ref_idx = Vec::with_capacity(t * topk);
        let mut ref_w = Vec::with_capacity(t * topk);
        for row in 0..t {
            let b = if mask[row] != 0 { &bias_vl } else { &bias };
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &c| {
                let va = scores[row * e + a] + b[a];
                let vc = scores[row * e + c] + b[c];
                vc.partial_cmp(&va)
                    .unwrap()
                    .then_with(|| a.cmp(&c))
            });
            let chosen: Vec<usize> = order.into_iter().take(topk).collect();
            let wsum: f32 = chosen.iter().map(|&i| scores[row * e + i]).sum();
            for &i in &chosen {
                ref_idx.push(i as u32);
                ref_w.push(scores[row * e + i] / (wsum + 1e-20) * route_scale);
            }
        }
        assert_eq!(actual_idx, ref_idx, "masked gate indices");
        for (a, r) in actual_w.iter().zip(ref_w.iter()) {
            assert!((a - r).abs() < 1e-5, "masked gate weight {a} vs {r}");
        }
        // Zero-mask rows must match the plain kernel exactly.
        for row in 0..t {
            if mask[row] == 0 {
                assert_eq!(
                    &actual_idx[row * topk..(row + 1) * topk],
                    &plain_idx[row * topk..(row + 1) * topk]
                );
                for k in 0..topk {
                    let a = actual_w[row * topk + k];
                    let p = plain_w[row * topk + k];
                    assert!((a - p).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn parity_engram_gate_add_masked_bf16() {
        let device = device();
        let queue = queue(&device);
        let mla = MlaDsaKernels::new(&device).unwrap();
        let (t, d) = (5usize, 64usize);
        let eps = 1e-6f32;
        let h0 = lcg_f32(t * 4 * d, 131, 1.0);
        let kv = lcg_f32(t * 5 * d, 137, 1.0);
        let qw = lcg_f32(4 * d, 139, 1.0);
        let kw = lcg_f32(4 * d, 149, 1.0);
        let mask: Vec<u8> = vec![0, 1, 0, 1, 0];
        let kbb = buffer_from_bf16(&device, &kv);
        let qwb = buffer_from_bf16(&device, &qw);
        let kwb = buffer_from_bf16(&device, &kw);
        let mb = device.new_buffer_with_bytes(&mask).unwrap();
        let h_plain = buffer_from_bf16(&device, &h0);
        let h_masked = buffer_from_bf16(&device, &h0);
        run_gpu(&queue, |enc| {
            mla.engram_gate_add_bf16(
                enc,
                &h_plain,
                &kbb,
                &qwb,
                &kwb,
                t as u32,
                d as u32,
                eps,
            );
            mla.engram_gate_add_masked_bf16(
                enc,
                &h_masked,
                &kbb,
                &qwb,
                &kwb,
                &mb,
                t as u32,
                d as u32,
                eps,
            );
        });
        let plain = read_bf16(&h_plain, t * 4 * d);
        let masked = read_bf16(&h_masked, t * 4 * d);
        let hq: Vec<f32> = h0.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        for token in 0..t {
            for s in 0..4 {
                for dd in 0..d {
                    let idx = (token * 4 + s) * d + dd;
                    if mask[token] != 0 {
                        assert_eq!(
                            bf16::from_f32(masked[idx]).to_bits(),
                            bf16::from_f32(hq[idx]).to_bits(),
                            "image token h must be unchanged"
                        );
                    } else {
                        assert!(
                            (masked[idx] - plain[idx]).abs() < 1e-6,
                            "text token must match plain engram gate"
                        );
                    }
                }
            }
        }
    }

    fn model_dir() -> PathBuf {
        std::env::var("BF_LIVE_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set BF_LIVE_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory")
    }

    const PYTHON_SCRIPT: &str = r#"
import json, os, struct, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, "/Applications/oMLX.app/Contents/Resources")
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.vision import ViT, Aligner

model_dir, patches_path, out_path, n_h, n_w = sys.argv[1:6]
n_h, n_w = int(n_h), int(n_w)
cfg = ModelConfig.from_dict(json.load(open(os.path.join(model_dir, "config.json"))))
vit = ViT(cfg)
aligner = Aligner(cfg)
index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
handles = {}
def get_tensor(name):
    shard = index[name]
    if shard not in handles:
        f = open(os.path.join(model_dir, shard), "rb")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        handles[shard] = (f, hdr, 8 + hlen)
    f, hdr, base = handles[shard]
    meta = hdr[name]
    start, end = meta["data_offsets"]
    f.seek(base + start)
    raw = f.read(end - start)
    if meta["dtype"] == "BF16":
        arr = mx.array(np.frombuffer(raw, dtype=np.uint16)).view(mx.bfloat16)
    elif meta["dtype"] == "F32":
        arr = mx.array(np.frombuffer(raw, dtype=np.float32))
    else:
        raise ValueError(meta["dtype"])
    return arr.reshape(meta["shape"])

vit.patch_embed.proj.weight = get_tensor("vision.patch_embed.proj.weight")
vit.patch_embed.proj.bias = get_tensor("vision.patch_embed.proj.bias")
for i, blk in enumerate(vit.blocks):
    p = f"vision.blocks.{i}"
    blk.norm1.weight = get_tensor(f"{p}.norm1.weight")
    blk.attn.wqkv.weight = get_tensor(f"{p}.attn.wqkv.weight")
    blk.attn.wqkv.bias = get_tensor(f"{p}.attn.wqkv.bias")
    blk.attn.wo.weight = get_tensor(f"{p}.attn.wo.weight")
    blk.attn.wo.bias = get_tensor(f"{p}.attn.wo.bias")
    blk.norm2.weight = get_tensor(f"{p}.norm2.weight")
    blk.ffn.w1.weight = get_tensor(f"{p}.ffn.w1.weight")
    blk.ffn.w2.weight = get_tensor(f"{p}.ffn.w2.weight")
vit.norm.weight = get_tensor("vision.norm.weight")
aligner.w1.weight = get_tensor("aligner.w1.weight")
aligner.w1.bias = get_tensor("aligner.w1.bias")
aligner.w2.weight = get_tensor("aligner.w2.weight")
aligner.w2.bias = get_tensor("aligner.w2.bias")

patch_dim = cfg.vision_patch_size ** 2 * 3
patches = np.fromfile(patches_path, dtype=np.float32).reshape(n_h * n_w, patch_dim)
x = mx.array(patches).astype(mx.bfloat16)
y = aligner(vit(x, n_h, n_w), n_h, n_w)
y = y.astype(mx.bfloat16).astype(mx.float32)
mx.eval(y)
np.asarray(y).astype(np.float32).tofile(out_path)
"#;

    #[test]
    #[ignore]
    fn live_vision_parity_against_omlx() {
        let dir = model_dir();
        let device = device();
        let queue = queue(&device);
        let store = SafetensorsStore::open_dir(&dir).expect("open checkpoint");
        let (vision_cfg, _) =
            bf_models::deepseek_v41::parse_top_level_vision_fields(&dir)
                .expect("parse vision config");
        let vision_cfg = vision_cfg.expect("config.json vision_config");
        let encoder =
            VisionEncoder::try_load(&device, &store, Some(&vision_cfg))
                .expect("load vision encoder")
                .expect("vision weights present");
        let n_h = 12usize;
        let n_w = 12usize;
        let patch_dim = vision_cfg.patch_dim();
        let n_patches = n_h * n_w;
        let raw = lcg_f32(n_patches * patch_dim, 0xC0FFEE, 1.0);
        let bits: Vec<u16> = raw
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        let exact: Vec<f32> = bits
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32())
            .collect();
        let patches_path =
            std::env::temp_dir().join(format!("bf_vision_patches_{}.f32", std::process::id()));
        let out_path =
            std::env::temp_dir().join(format!("bf_vision_omlx_{}.f32", std::process::id()));
        fs::write(&patches_path, encode_f32(&exact)).unwrap();

        let t0 = Instant::now();
        let out = encoder
            .encode_image(&queue, &bits, n_h, n_w)
            .expect("encode_image");
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (out_h, out_w) = vision_cfg.aligned_grid(n_h, n_w);
        let out_tokens = out_h * out_w;
        let out_dim = encoder.out_dim;
        let actual = read_bf16(&out, out_tokens * out_dim);

        let status = Command::new("/Applications/oMLX.app/Contents/MacOS/omlx-cluster-python")
            .arg("-c")
            .arg(PYTHON_SCRIPT)
            .arg(&dir)
            .arg(&patches_path)
            .arg(&out_path)
            .arg(n_h.to_string())
            .arg(n_w.to_string())
            .status()
            .expect("run omlx-cluster-python");
        assert!(status.success(), "oMLX reference script failed: {status}");
        let expected = decode_f32(&fs::read(&out_path).expect("read oMLX output"));
        assert_eq!(expected.len(), out_tokens * out_dim);
        let _ = fs::remove_file(&patches_path);
        let _ = fs::remove_file(&out_path);

        let (cos, max_abs) = metrics(&actual, &expected);
        let mut rms = 0.0f64;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            rms += ((a - e) as f64) * ((a - e) as f64);
        }
        let rms = (rms / actual.len() as f64).sqrt();
        println!(
            "live_vision_parity_against_omlx: n_h={n_h} n_w={n_w} tokens={out_tokens} dim={out_dim} \
             encode_latency={latency_ms:.2} ms cos={cos:.8} max_abs={max_abs:.6e} rms={rms:.6e}"
        );
        assert!(cos >= 0.9995, "vision parity cos {cos} < 0.9995");
    }
}
