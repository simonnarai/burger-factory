//! Layer-2 MLA-DSA / indexer / compressor / Engram profiling and parity tests.
//!
//! The live profiler loads ONLY `language_model.layers.2.*` so it is safe to
//! run alongside oMLX without unloading or evicting the resident model.

#[cfg(target_os = "macos")]
mod gpu {
    use std::path::PathBuf;
    use std::time::Instant;

    use bf_metal::{Buffer, CommandQueue, ComputeEncoder, Device};
    use bf_models::deepseek_v41::{
        DeepSeekKernels, DeepSeekLayerWeights, ExpertLoad, LayerForwardArgs, LayerKvCache,
        LayerScratch, MlaDsaKernels, SharedLayerState, fp4_e2m1_to_f32,
        fp8_e4m3fn_to_f32,
    };
    use bf_models::deepseek_v41::layer::{
        packed_index_k_row_bytes, packed_row_bytes,
    };
    use bf_weights::{DeepSeekV41Config, SafetensorsStore};
    use half::bf16;

    fn device() -> Device {
        Device::system_default().expect("Metal device")
    }

    fn model_dir() -> PathBuf {
        std::env::var("BF_LIVE_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set BF_LIVE_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory")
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

    fn fill_random_bf16(buf: &mut Buffer, count: usize, seed: u32, amp: f32) {
        let vals = lcg_f32(count, seed, amp);
        let bytes = encode_bf16(&vals);
        let dst = buf.as_bytes_mut();
        let n = bytes.len().min(dst.len());
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    fn fill_random_f32(buf: &mut Buffer, count: usize, seed: u32, amp: f32) {
        let vals = lcg_f32(count, seed, amp);
        let mut bytes = Vec::with_capacity(count * 4);
        for v in &vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let dst = buf.as_bytes_mut();
        let n = bytes.len().min(dst.len());
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    fn measure<F, S>(
        queue: &CommandQueue,
        iters: usize,
        name: &str,
        mut setup: S,
        mut f: F,
    ) -> f64
    where
        F: FnMut(&mut ComputeEncoder<'_>),
        S: FnMut(),
    {
        // Warm up once.
        setup();
        let cb = queue.new_command_buffer().unwrap();
        {
            let mut enc = cb.new_compute_encoder().unwrap();
            f(&mut enc);
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed().unwrap();

        let mut gpu_sum = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..iters {
            setup();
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
            "{name:38}: gpu={gpu_us:8.1} us | wall={wall_us:8.1} us | x40={:6.2} ms",
            gpu_us * 40.0 / 1000.0
        );
        gpu_us
    }

    #[test]
    #[ignore]
    fn live_layer2_decode_profile() {
        let dir = model_dir();
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let kernels = DeepSeekKernels::new(&device).expect("kernels");
        let mla = MlaDsaKernels::new(&device).expect("mla");
        let layer2 = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            2,
            ExpertLoad::AllResident {
                packed_scales: true,
            },
        )
        .expect("layer 2");

        let rset = device.new_residency_set(64).expect("rset");
        layer2.register_residency(&rset);
        rset.commit();
        rset.request_residency();
        queue.add_residency_set(&rset);

        let d = tc.hidden_size as u32;
        let hc = tc.hc_mult as u32;
        let h_heads = tc.num_attention_heads as u32;
        let hd = tc.head_dim as u32;
        let q_rank = tc.q_lora_rank as u32;
        let og = tc.o_groups as u32;
        let o_rank = tc.o_lora_rank as u32;
        let idxh = tc.index_n_heads as u32;
        let idxd = tc.index_head_dim as u32;
        let inter = tc.moe_intermediate_size as u32;
        let num_experts = tc.n_routed_experts as u32;
        let topk = tc.num_experts_per_tok as u32;
        let window = tc.sliding_window.max(1) as u32;
        let idx_topk = tc.index_topk as u32;
        let eps = tc.rms_norm_eps;
        let ratio = layer2.attn_ratio.max(1) as usize;
        let max_comp = 2048usize + 16;
        let max_rows = 16usize;

        let mut scratch = LayerScratch::new(&device, tc, max_rows, max_comp)
            .expect("scratch");
        let mut shared = SharedLayerState::with_idx_buffer(
            &device,
            max_rows,
            tc.index_topk.max(1),
        )
        .expect("shared");
        let mut cache =
            LayerKvCache::new(&device, tc, 2, max_comp * ratio + 64).expect("cache");
        let logits_out = device.new_buffer(max_rows * tc.vocab_size * 4).expect("logits");

        // Seed realistic non-zero compressed/index KV and local window data.
        let mut comp_kv_src = device
            .new_buffer(2048 * tc.head_dim * 2)
            .expect("comp_kv_src");
        fill_random_bf16(&mut comp_kv_src, 2048 * tc.head_dim, 101, 0.5);
        let mut comp_kv_bf16 = device
            .new_buffer(2048 * tc.head_dim * 2)
            .expect("comp_kv_bf16");
        fill_random_bf16(&mut comp_kv_bf16, 2048 * tc.head_dim, 101, 0.5);
        run_gpu(&queue, |enc| {
            mla.act_quant_fp4_gs16_e4m3(
                enc,
                &comp_kv_src,
                &comp_kv_bf16,
                2048,
                hd,
            );
        });
        run_gpu(&queue, |enc| {
            mla.pack_fp4_gs16_e4m3(
                enc,
                &comp_kv_src,
                cache.comp_kv.as_deref().unwrap(),
                2048,
                hd,
            );
        });
        fill_cache_packed_index_k(
            std::sync::Arc::get_mut(cache.index_k.as_mut().unwrap()).unwrap(),
            2048,
            tc.index_head_dim,
            102,
        );
        fill_random_bf16(
            std::sync::Arc::get_mut(&mut cache.local_kv).unwrap(),
            128 * tc.head_dim,
            103,
            0.5,
        );
        fill_random_bf16(&mut scratch.q_rope, max_rows * tc.num_attention_heads * tc.head_dim, 104, 0.5);
        fill_random_bf16(&mut scratch.local_work, 256 * tc.head_dim, 105, 0.5);
        fill_random_bf16(&mut scratch.comp_kv_all, max_rows * tc.head_dim, 106, 0.5);
        fill_random_bf16(&mut scratch.comp_gate_all, max_rows * tc.head_dim, 107, 0.5);
        fill_random_bf16(&mut scratch.idx_q_rope, max_rows * tc.index_n_heads * tc.index_head_dim, 108, 0.5);
        fill_random_f32(&mut scratch.idx_weights, max_rows * tc.index_n_heads, 109, 0.5);
        fill_random_bf16(&mut scratch.comp_latent, max_rows * tc.head_dim, 110, 0.5);
        fill_random_bf16(&mut scratch.x, max_rows * tc.hidden_size, 111, 0.5);
        fill_random_bf16(&mut scratch.h, max_rows * tc.hc_mult * tc.hidden_size, 112, 0.5);

        // Pre-fill the selected-index buffer with valid sorted indices.
        let ci_vals: Vec<i32> = (0..max_rows)
            .flat_map(|row| {
                (0..idx_topk as usize).map(move |j| ((j * 7 + row * 13) % 2048) as i32)
            })
            .collect();
        let mut ci_bytes = Vec::with_capacity(ci_vals.len() * 4);
        for v in &ci_vals {
            ci_bytes.extend_from_slice(&v.to_le_bytes());
        }
        {
            let dst = shared.ensure_idx_buffer(&device, max_rows, tc.index_topk.max(1)).unwrap();
            let dst = unsafe { &mut *(std::sync::Arc::as_ptr(&dst) as *mut Buffer) };
            dst.as_bytes_mut()[..ci_bytes.len()].copy_from_slice(&ci_bytes);
        }

        // Synthetic Engram buffers for per-kernel timings.
        let engram_rows = (max_rows * 24) as u32;
        let mut engram_deq_in = device.new_buffer(engram_rows as usize * 264).unwrap();
        fill_random_bf16(&mut engram_deq_in, engram_rows as usize * 132, 113, 0.5);
        let engram_deq_out = device.new_buffer(engram_rows as usize * 256 * 2).unwrap();
        let engram_kv = device.new_buffer(max_rows * 5 * tc.hidden_size * 2).unwrap();
        let engram_q = device.new_buffer(4 * tc.hidden_size * 2).unwrap();
        let engram_k = device.new_buffer(4 * tc.hidden_size * 2).unwrap();

        let scratch_ptr = &mut scratch as *mut LayerScratch;
        let shared_ptr = &mut shared as *mut SharedLayerState;
        let cache_ptr = &mut cache as *mut LayerKvCache;
        let idx_out = shared
            .ensure_idx_buffer(&device, max_rows, tc.index_topk.max(1))
            .unwrap();
        let s = move || unsafe { &*scratch_ptr };
        let w = &layer2;
        let comp = w.compressor.as_ref().expect("compressor");
        let idx = w.indexer.as_ref().expect("indexer");
        let wk = idx.wk.as_ref().expect("wk");
        let _ = (hc, h_heads, og, o_rank, inter, num_experts, topk, eps, idx_topk, logits_out);

        for &comp_len in &[256usize, 2048usize] {
            for &t in &[1usize, 6usize] {
                println!("\n=== Layer 2 comp_len={comp_len} T={t} ===");
                let n_new = if ratio == 1 {
                    t
                } else {
                    (t + 1) / 2
                };
                let base_comp = comp_len.saturating_sub(n_new);
                let start_pos = base_comp * ratio;
                let idx_out_reset = idx_out.clone();
                let reset_meta = move || {
                    unsafe {
                        let shared = &mut *shared_ptr;
                        let cache = &mut *cache_ptr;
                        cache.offset = start_pos;
                        cache.local_len = start_pos.min(window as usize);
                        cache.comp_len = base_comp;
                        cache.pending_len = if ratio > 1 { start_pos % ratio } else { 0 };
                        cache.verify_raw_len = 0;
                        shared.kv = cache.comp_kv.clone();
                        shared.index_k = cache.index_k.clone();
                        shared.comp_len = comp_len;
                        shared.index_len = comp_len;
                        shared.idx_topk = tc.index_topk.max(1);
                        shared.idx = Some(idx_out_reset.clone());
                    }
                };

                let iters = 10usize;
                let _ = measure(&queue, iters, &format!("T={t} bf16_linear wkv"), || {}, |enc| {
                    mla.bf16_linear_bf16(enc, &s().x, &comp.wkv, &s().comp_kv_raw, t as u32, hd, d);
                });
                if let Some(wgate) = &comp.wgate {
                    let _ = measure(&queue, iters, &format!("T={t} bf16_linear wgate"), || {}, |enc| {
                        mla.bf16_linear_bf16(enc, &s().x, wgate, &s().comp_gate_raw, t as u32, hd, d);
                    });
                }
                let _ = measure(&queue, iters, &format!("T={t} bf16_linear weights_proj"), || {}, |enc| {
                    mla.bf16_linear_bf16(enc, &s().x, &idx.weights_proj, &s().idx_weights_bf16, t as u32, idxh, d);
                });
                let _ = measure(&queue, iters, &format!("T={t} bf16_linear wk"), || {}, |enc| {
                    mla.bf16_linear_bf16(enc, &s().comp_latent, wk, &s().idx_k_raw, n_new as u32, idxd, hd);
                });

                // Indexer scores: reset scores each iteration to avoid stale data.
                let scores_elems = t * comp_len;
                let scores_seed = lcg_f32(scores_elems, 200 + t as u32, 1.0);
                let _ = measure(
                    &queue,
                    iters,
                    &format!("T={t} sparse_indexer_scores M={comp_len}"),
                    || {
                        let bytes: Vec<u8> = scores_seed
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                        let dst = unsafe { (&mut *scratch_ptr).idx_scores.as_bytes_mut() };
                        let n = bytes.len().min(dst.len());
                        dst[..n].copy_from_slice(&bytes[..n]);
                    },
                    |enc| {
                        mla.sparse_indexer_scores_fp4(
                            enc,
                            &s().idx_q_rope,
                            &s().idx_weights,
                            unsafe { (*cache_ptr).index_k.as_ref().unwrap() },
                            &s().idx_scores,
                            t as u32,
                            idxh,
                            idxd,
                            comp_len as u32,
                            ratio as u32,
                            start_pos as i32,
                        );
                    },
                );

                let _ = measure(
                    &queue,
                    iters,
                    &format!("T={t} sparse_indexer_topk_select M={comp_len}"),
                    || {
                        let bytes: Vec<u8> = scores_seed
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                        let dst = unsafe { (&mut *scratch_ptr).idx_scores.as_bytes_mut() };
                        let n = bytes.len().min(dst.len());
                        dst[..n].copy_from_slice(&bytes[..n]);
                    },
                    |enc| {
                        mla.sparse_indexer_topk_select(
                            enc,
                            &s().idx_scores,
                            idx_out.as_ref(),
                            t as u32,
                            comp_len as u32,
                            idx_topk,
                            ratio as u32,
                            start_pos as i32,
                        );
                    },
                );

                let _ = measure(
                    &queue,
                    iters,
                    &format!("T={t} sparse_mla_attn packed_fp4 (local=128+topk=512)"),
                    || {},
                    |enc| {
                        mla.sparse_mla_attn_sink_packed_fp4_at(
                            enc,
                            &s().q_rope,
                            0,
                            &s().local_work,
                            0,
                            unsafe { (*cache_ptr).comp_kv.as_ref().unwrap() },
                            idx_out.as_ref(),
                            0,
                            &w.attn.attn_sink,
                            &s().attn_out,
                            0,
                            t as u32,
                            h_heads,
                            hd,
                            (window + t as u32 - 1).min(start_pos as u32 + t as u32),
                            window,
                            comp_len as u32,
                            idx_topk,
                            start_pos as i32,
                            1.0 / (hd as f32).sqrt(),
                        );
                    },
                );
                if comp_len == 2048 {
                    let _ = measure(
                        &queue,
                        iters,
                        &format!("T={t} sparse_mla_attn bf16 (local=128+topk=512)"),
                        || {},
                        |enc| {
                            mla.sparse_mla_attn_sink_bf16_at(
                                enc,
                                &s().q_rope,
                                0,
                                &s().local_work,
                                0,
                                &comp_kv_bf16,
                                idx_out.as_ref(),
                                0,
                                &w.attn.attn_sink,
                                &s().attn_out,
                                0,
                                t as u32,
                                h_heads,
                                hd,
                                (window + t as u32 - 1).min(start_pos as u32 + t as u32),
                                window,
                                comp_len as u32,
                                idx_topk,
                                start_pos as i32,
                                1.0 / (hd as f32).sqrt(),
                            );
                        },
                    );
                }

                let even_t = if t % 2 == 0 { t } else { t + 1 };
                let _ = measure(&queue, iters, &format!("T={t} compress_kv_ratio2"), || {}, |enc| {
                    mla.compress_kv_ratio2_bf16(
                        enc,
                        &s().comp_kv_all,
                        &s().comp_gate_all,
                        &comp.norm,
                        &s().comp_latent,
                        even_t as u32,
                        hd,
                        eps,
                    );
                });
                let _ = measure(&queue, iters, &format!("T={t} compress_kv_ratio1"), || {}, |enc| {
                    mla.compress_kv_ratio1_bf16(
                        enc,
                        &s().comp_kv_all,
                        &comp.norm,
                        &s().comp_latent,
                        t as u32,
                        hd,
                        eps,
                    );
                });

                let engram_rows_t = (t * 24) as u32;
                let _ = measure(&queue, iters, &format!("T={t} engram_dequant_rows"), || {}, |enc| {
                    mla.engram_dequant_rows_bf16(
                        enc,
                        &engram_deq_in,
                        &engram_deq_out,
                        engram_rows_t,
                    );
                });
                let _ = measure(&queue, iters, &format!("T={t} engram_fuse(gate_add)"), || {}, |enc| {
                    mla.engram_gate_add_bf16(
                        enc,
                        &s().h,
                        &engram_kv,
                        &engram_q,
                        &engram_k,
                        t as u32,
                        d,
                        eps,
                    );
                });

                let full_us = measure(
                    &queue,
                    iters,
                    &format!("T={t} FULL LAYER 2"),
                    reset_meta,
                    |enc| {
                        let mut args = LayerForwardArgs {
                            cfg: tc,
                            kernels: &kernels,
                            mla_kernels: &mla,
                            scratch: unsafe { &mut *scratch_ptr },
                            shared: unsafe { &mut *shared_ptr },
                            cache: unsafe { &mut *cache_ptr },
                            device: &device,
                            start_pos,
                            t,
                            engram_row_ids: None,
                            capture_out: None,
                            offload: None,
                        };
                        w.encode_resident(enc, &mut args).unwrap();
                    },
                );
                println!("T={t} FULL LAYER 2 total: {full_us:.1} us ({:.3} ms)", full_us / 1000.0);
            }
        }
        let _ = q_rank;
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

    fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length mismatch");
        let mut worst = 0.0f32;
        let mut worst_i = 0usize;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let d = (x - y).abs();
            if d > worst || (x.is_nan() != y.is_nan()) {
                worst = d;
                worst_i = i;
            }
        }
        assert!(
            worst <= tol,
            "{what}: max_abs={worst:.6e} at {worst_i} (got {}, want {})",
            a[worst_i],
            b[worst_i]
        );
    }

    fn run_gpu<F>(queue: &CommandQueue, f: F)
    where
        F: FnOnce(&mut ComputeEncoder<'_>),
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

    #[test]
    fn bf16_linear_bf16_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let cases: &[(usize, usize, usize)] = &[
            (1, 8, 64),
            (1, 16, 128),
            (3, 8, 64),
            (6, 32, 64),
            (16, 8, 64),
            (1, 5, 24),
            (17, 8, 64),
        ];
        for &(t, n, k) in cases {
            let x = lcg_f32(t * k, 311 + t as u32, 0.1);
            let w = lcg_f32(n * k, 312 + n as u32, 0.5);
            let xb = encode_bf16(&x);
            let wb = encode_bf16(&w);
            let xq = decode_bf16(&xb);
            let wq = decode_bf16(&wb);
            let xbuf = d.new_buffer_with_bytes(&xb).unwrap();
            let wbuf = d.new_buffer_with_bytes(&wb).unwrap();
            let ybuf = d.new_buffer(t * n * 2).unwrap();
            run_gpu(&q, |enc| {
                mla.bf16_linear_bf16(
                    enc,
                    &xbuf,
                    &wbuf,
                    &ybuf,
                    t as u32,
                    n as u32,
                    k as u32,
                );
            });
            let got = decode_bf16(ybuf.as_bytes());
            let mut want = vec![0.0f32; t * n];
            for ti in 0..t {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += xq[ti * k + j] * wq[ni * k + j];
                    }
                    want[ti * n + ni] = acc;
                }
            }
            assert_close(
                &got,
                &want,
                6e-2,
                &format!("bf16_linear_bf16 T={t} N={n} K={k}"),
            );
        }
    }

    fn sparse_indexer_scores_cpu(
        q: &[f32],
        w: &[f32],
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
        for row in 0..t {
            let pos = q_start_pos + row as i32;
            let visible = if pos >= 0 { ((pos + 1) / r) as usize } else { 0 };
            for mi in 0..m {
                if mi >= visible {
                    out[row * m + mi] = f32::NEG_INFINITY;
                    continue;
                }
                let mut acc = 0.0f32;
                for hi in 0..h {
                    let mut dot = 0.0f32;
                    for di in 0..d {
                        dot += q[(row * h + hi) * d + di] * k[mi * d + di];
                    }
                    acc += w[row * h + hi] * dot.max(0.0);
                }
                out[row * m + mi] = acc;
            }
        }
        out
    }

    #[test]
    fn sparse_indexer_scores_bf16_matches_cpu() {
        let d = device();
        let q_dev = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        for &(h, dim, t, m, ratio, q_start) in &[
            (4usize, 128usize, 3usize, 300usize, 2u32, 10i32),
            (4usize, 64usize, 2usize, 37usize, 1u32, 0i32),
        ] {
            let qv = lcg_f32(t * h * dim, 401, 0.1);
            let wv = lcg_f32(t * h, 402, 0.5);
            let kv = lcg_f32(m * dim, 403, 0.1);
            let qb = encode_bf16(&qv);
            let kb = encode_bf16(&kv);
            let qq = decode_bf16(&qb);
            let kq = decode_bf16(&kb);
            let qbuf = d.new_buffer_with_bytes(&qb).unwrap();
            let wbuf = d.new_buffer_with_bytes(&encode_f32(&wv)).unwrap();
            let kbuf = d.new_buffer_with_bytes(&kb).unwrap();
            let sbuf = d.new_buffer(t * m * 4).unwrap();
            run_gpu(&q_dev, |enc| {
                mla.sparse_indexer_scores_bf16(
                    enc,
                    &qbuf,
                    &wbuf,
                    &kbuf,
                    &sbuf,
                    t as u32,
                    h as u32,
                    dim as u32,
                    m as u32,
                    ratio,
                    q_start,
                );
            });
            let got = decode_f32(sbuf.as_bytes());
            let want = sparse_indexer_scores_cpu(
                &qq, &wv, &kq, t, h, dim, m, ratio, q_start,
            );
            for (i, (&g, &e)) in got.iter().zip(want.iter()).enumerate() {
                if e.is_infinite() && e.is_sign_negative() {
                    assert_eq!(g, f32::NEG_INFINITY, "scores mask at {i}");
                } else {
                    assert!(
                        (g - e).abs() <= 2e-2,
                        "scores mismatch at {i}: got {g}, want {e}"
                    );
                }
            }
        }
    }

    fn sparse_indexer_topk_cpu(
        scores: &[f32],
        t: usize,
        m: usize,
        topk: usize,
        ratio: u32,
        q_start_pos: i32,
    ) -> (Vec<i32>, Vec<f32>) {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let mut mutated = scores.to_vec();
        let mut out = Vec::with_capacity(t * topk);
        for row in 0..t {
            let pos = q_start_pos + row as i32;
            let mut visible = if pos >= 0 { ((pos + 1) / r) as usize } else { 0 };
            if visible > m {
                visible = m;
            }
            let cap = topk.min(512);
            let n_select = visible.min(cap);
            let mut idx: Vec<usize> = (0..visible).collect();
            idx.sort_by(|&a, &b| {
                scores[row * m + b]
                    .partial_cmp(&scores[row * m + a])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            let mut sel = idx[..n_select].to_vec();
            sel.retain(|&i| scores[row * m + i] > f32::NEG_INFINITY);
            sel.sort_unstable();
            for &i in &sel {
                mutated[row * m + i] = f32::NEG_INFINITY;
            }
            for j in 0..topk {
                out.push(if j < sel.len() { sel[j] as i32 } else { -1 });
            }
        }
        (out, mutated)
    }

    #[test]
    fn sparse_indexer_topk_select_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let topk = 32usize;
        // Fast path (visible <= topk), finite scores.
        {
            let m = 64usize;
            let t = 3usize;
            let scores: Vec<f32> = (0..t * m)
                .map(|i| (((i * 13) % 37) as f32) - 18.0)
                .collect();
            let sbuf = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
            let obuf = d.new_buffer(t * topk * 4).unwrap();
            run_gpu(&q, |enc| {
                mla.sparse_indexer_topk_select(
                    enc, &sbuf, &obuf, t as u32, m as u32, topk as u32, 2, 0,
                );
            });
            let got = decode_i32(obuf.as_bytes());
            let (want, want_scores) =
                sparse_indexer_topk_cpu(&scores, t, m, topk, 2, 0);
            assert_eq!(got, want, "topk fast path");
            assert_eq!(decode_f32(sbuf.as_bytes()), want_scores);
        }
        // Radix path with duplicates, ties, and some -inf scores.
        {
            let m = 320usize;
            let t = 3usize;
            let mut scores = Vec::with_capacity(t * m);
            for row in 0..t {
                for col in 0..m {
                    let v = if (row * 7 + col) % 41 == 0 {
                        f32::NEG_INFINITY
                    } else {
                        (((row * 97 + col * 13) % 53) as f32) - 26.0
                    };
                    scores.push(v);
                }
            }
            let sbuf = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
            let obuf = d.new_buffer(t * topk * 4).unwrap();
            let q_start = 500i32;
            run_gpu(&q, |enc| {
                mla.sparse_indexer_topk_select(
                    enc,
                    &sbuf,
                    &obuf,
                    t as u32,
                    m as u32,
                    topk as u32,
                    2,
                    q_start,
                );
            });
            let got = decode_i32(obuf.as_bytes());
            let (want, want_scores) =
                sparse_indexer_topk_cpu(&scores, t, m, topk, 2, q_start);
            assert_eq!(got, want, "topk radix path");
            assert_eq!(decode_f32(sbuf.as_bytes()), want_scores);
        }
    }

    #[test]
    fn sparse_mla_attn_sink_bf16_matches_cpu() {
        let d = device();
        let q_dev = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        for &(heads, hdim) in &[(2usize, 512usize), (3usize, 64usize)] {
            let tt = 2usize;
            let local_len = 6usize;
            let comp_len = 10usize;
            let topk = 4usize;
            let window = 4usize;
            let q_start = 3i32;
            let qv = lcg_f32(tt * heads * hdim, 501, 0.3);
            let local = lcg_f32(local_len * hdim, 502, 0.3);
            let comp = lcg_f32(comp_len * hdim, 503, 0.3);
            let ci = [0i32, -1, 3, 7, 2, 9, -1, 4];
            let sink = lcg_f32(heads, 504, 0.5);
            let qb = encode_bf16(&qv);
            let lb = encode_bf16(&local);
            let cb = encode_bf16(&comp);
            let qq = decode_bf16(&qb);
            let lq = decode_bf16(&lb);
            let cq = decode_bf16(&cb);
            let qbuf = d.new_buffer_with_bytes(&qb).unwrap();
            let lbuf = d.new_buffer_with_bytes(&lb).unwrap();
            let cbuf = d.new_buffer_with_bytes(&cb).unwrap();
            let cibuf = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
            let sbuf = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let obuf = d.new_buffer(tt * heads * hdim * 2).unwrap();
            let scale = 1.0f32 / (hdim as f32).sqrt();
            run_gpu(&q_dev, |enc| {
                mla.sparse_mla_attn_sink_bf16(
                    enc,
                    &qbuf,
                    &lbuf,
                    &cbuf,
                    &cibuf,
                    &sbuf,
                    &obuf,
                    tt as u32,
                    heads as u32,
                    hdim as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    q_start,
                    scale,
                );
            });
            let got = decode_bf16(obuf.as_bytes());
            let mut want = vec![0.0f32; tt * heads * hdim];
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
                        want[(ti * heads + h) * hdim + d0] =
                            bf16::from_f32(acc[d0] / denom).to_f32();
                    }
                }
            }
            assert_close(
                &got,
                &want,
                3e-2,
                &format!("sparse_mla_attn_sink_bf16 D={hdim}"),
            );
        }
    }

    fn unpack_packed_fp4_to_bf16_bytes(
        packed: &[u8],
        rows: usize,
        dim: usize,
    ) -> Vec<u8> {
        let row_bytes = packed_row_bytes(dim);
        assert_eq!(packed.len(), rows * row_bytes);
        let mut out = Vec::with_capacity(rows * dim * 2);
        for r in 0..rows {
            let row = &packed[r * row_bytes..(r + 1) * row_bytes];
            for col in 0..dim {
                let byte = row[col / 2];
                let nib = if col % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let q = fp4_e2m1_to_f32(nib);
                let scale = fp8_e4m3fn_to_f32(row[dim / 2 + col / 16]);
                out.extend_from_slice(&bf16::from_f32(q * scale).to_bits().to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn pack_fp4_gs16_e4m3_matches_act_quant_bit_exact() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        for &(rows, dim) in &[(3usize, 512usize), (5, 64), (2, 16)] {
            let mut x = lcg_f32(rows * dim, 901 + dim as u32, 3.0);
            if dim >= 16 {
                let pat = [
                    6.0f32, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75,
                    -1.25, -1.75, -2.5, -3.5, -5.0, -6.0,
                ];
                x[..16].copy_from_slice(&pat);
            }
            let xb = encode_bf16(&x);
            let xbuf = d.new_buffer_with_bytes(&xb).unwrap();
            let act = d.new_buffer(rows * dim * 2).unwrap();
            let row_bytes = packed_row_bytes(dim);
            let packed = d.new_buffer(rows * row_bytes).unwrap();
            run_gpu(&q, |enc| {
                mla.act_quant_fp4_gs16_e4m3(
                    enc,
                    &xbuf,
                    &act,
                    rows as u32,
                    dim as u32,
                );
                mla.pack_fp4_gs16_e4m3(
                    enc,
                    &xbuf,
                    &packed,
                    rows as u32,
                    dim as u32,
                );
            });
            let want = act.as_bytes()[..rows * dim * 2].to_vec();
            let packed_bytes = &packed.as_bytes()[..rows * row_bytes];
            let got = unpack_packed_fp4_to_bf16_bytes(packed_bytes, rows, dim);
            assert_eq!(
                got, want,
                "packed FP4 unpack must be bit-identical to act_quant (rows={rows}, dim={dim})"
            );
        }
    }

    #[test]
    fn sparse_mla_attn_sink_packed_fp4_matches_bf16_at() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let heads = 2usize;
        let local_len = 128usize;
        let window = 128usize;
        let q_start = 120i32;
        let topk = 64usize;
        for &(hdim, comp_len, tt) in &[
            (512usize, 256usize, 1usize),
            (512usize, 256usize, 6usize),
            (512usize, 2048usize, 1usize),
            (512usize, 2048usize, 6usize),
            (64usize, 128usize, 2usize),
        ] {
            let seed = 1000 + hdim as u32 * 3 + comp_len as u32 + tt as u32;
            let qv = lcg_f32(tt * heads * hdim, seed, 0.3);
            let local = lcg_f32(local_len * hdim, seed + 1, 0.3);
            let comp_raw = lcg_f32(comp_len * hdim, seed + 2, 0.3);
            let sink = lcg_f32(heads, seed + 3, 0.5);
            let qbuf = d.new_buffer_with_bytes(&encode_bf16(&qv)).unwrap();
            let lbuf = d.new_buffer_with_bytes(&encode_bf16(&local)).unwrap();
            let comp_raw_buf = d
                .new_buffer_with_bytes(&encode_bf16(&comp_raw))
                .unwrap();
            let comp_bf16_buf = d.new_buffer(comp_len * hdim * 2).unwrap();
            let row_bytes = packed_row_bytes(hdim);
            let packed_buf = d.new_buffer(comp_len * row_bytes).unwrap();
            run_gpu(&q, |enc| {
                mla.act_quant_fp4_gs16_e4m3(
                    enc,
                    &comp_raw_buf,
                    &comp_bf16_buf,
                    comp_len as u32,
                    hdim as u32,
                );
                mla.pack_fp4_gs16_e4m3(
                    enc,
                    &comp_raw_buf,
                    &packed_buf,
                    comp_len as u32,
                    hdim as u32,
                );
            });
            let mut ci = Vec::with_capacity(tt * topk);
            for row in 0..tt {
                for s in 0..topk {
                    if s >= topk - 4 {
                        ci.push(-1);
                    } else {
                        ci.push(
                            ((row * 97 + s * 13 + comp_len / 3) % comp_len) as i32,
                        );
                    }
                }
            }
            let cibuf = d.new_buffer_with_bytes(&encode_i32(&ci)).unwrap();
            let sbuf = d.new_buffer_with_bytes(&encode_f32(&sink)).unwrap();
            let out_bf16 = d.new_buffer(tt * heads * hdim * 2).unwrap();
            let out_packed = d.new_buffer(tt * heads * hdim * 2).unwrap();
            let scale = 1.0f32 / (hdim as f32).sqrt();
            run_gpu(&q, |enc| {
                mla.sparse_mla_attn_sink_bf16_at(
                    enc,
                    &qbuf,
                    0,
                    &lbuf,
                    0,
                    &comp_bf16_buf,
                    &cibuf,
                    0,
                    &sbuf,
                    &out_bf16,
                    0,
                    tt as u32,
                    heads as u32,
                    hdim as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    q_start,
                    scale,
                );
                mla.sparse_mla_attn_sink_packed_fp4_at(
                    enc,
                    &qbuf,
                    0,
                    &lbuf,
                    0,
                    &packed_buf,
                    &cibuf,
                    0,
                    &sbuf,
                    &out_packed,
                    0,
                    tt as u32,
                    heads as u32,
                    hdim as u32,
                    local_len as u32,
                    window as u32,
                    comp_len as u32,
                    topk as u32,
                    q_start,
                    scale,
                );
            });
            let got_bf16 = decode_bf16(out_bf16.as_bytes());
            let got_packed = decode_bf16(out_packed.as_bytes());
            assert_close(
                &got_packed,
                &got_bf16,
                1e-4,
                &format!(
                    "packed_fp4 vs bf16 D={hdim} comp_len={comp_len} T={tt}"
                ),
            );
        }
    }

    fn candidate_blocks_cpu(
        scores: &[f32],
        t: usize,
        m: usize,
        block_cols: usize,
        block_size: usize,
        ratio: u32,
        q_start_pos: i32,
    ) -> Vec<i32> {
        let r = if ratio == 0 { 1 } else { ratio as i32 };
        let n_blocks = m.div_ceil(block_size);
        let mut out = vec![-1i32; t * block_cols];
        for row in 0..t {
            let pos = q_start_pos + row as i32;
            let mut visible = if pos >= 0 { ((pos + 1) / r) as usize } else { 0 };
            if visible > m {
                visible = m;
            }
            let latest = if visible > 0 {
                Some((visible - 1) / block_size)
            } else {
                None
            };
            let mut blocks: Vec<(f32, usize)> = (0..n_blocks)
                .map(|b| {
                    let mut v = f32::NEG_INFINITY;
                    if Some(b) == latest {
                        v = f32::INFINITY;
                    } else {
                        let start = b * block_size;
                        let end = (start + block_size).min(m);
                        for mi in start..end {
                            v = v.max(scores[row * m + mi]);
                        }
                    }
                    (v, b)
                })
                .collect();
            blocks.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap()
                    .then(a.1.cmp(&b.1))
            });
            let count = block_cols.min(n_blocks);
            let mut sel: Vec<usize> = blocks[..count]
                .iter()
                .filter(|&&(v, _)| v > f32::NEG_INFINITY)
                .map(|&(_, b)| b)
                .collect();
            sel.sort_unstable();
            for (j, b) in sel.into_iter().enumerate() {
                if j < block_cols {
                    out[row * block_cols + j] = b as i32;
                }
            }
        }
        out
    }

    #[test]
    fn layer20_candidate_block_pruning_matches_cpu() {
        let d = device();
        let q = d.new_command_queue().unwrap();
        let mla = MlaDsaKernels::new(&d).unwrap();
        let block_size = 8usize;
        let block_cols = 16usize;
        let t = 2usize;
        let m = 2050usize;
        let ratio = 2u32;
        let q_start = 4000i32;
        let mut scores = Vec::with_capacity(t * m);
        let r = ratio as i32;
        for row in 0..t {
            let pos = q_start + row as i32;
            let visible = ((pos + 1) / r) as usize;
            for col in 0..m {
                let v = if col >= visible || (row * 11 + col) % 29 == 0 {
                    f32::NEG_INFINITY
                } else {
                    (((row * 131 + col * 17) % 97) as f32) - 48.0
                };
                scores.push(v);
            }
        }
        let sbuf = d.new_buffer_with_bytes(&encode_f32(&scores)).unwrap();
        let bbuf = d.new_buffer(t * block_cols * 4).unwrap();
        run_gpu(&q, |enc| {
            mla.sparse_indexer_candidate_blocks(
                enc,
                &sbuf,
                &bbuf,
                t as u32,
                m as u32,
                block_cols as u32,
                block_size as u32,
                ratio,
                q_start,
            );
        });
        let blocks = decode_i32(bbuf.as_bytes());
        let want_blocks = candidate_blocks_cpu(
            &scores,
            t,
            m,
            block_cols,
            block_size,
            ratio,
            q_start,
        );
        assert_eq!(blocks, want_blocks, "candidate blocks");

        // Candidate scoring + selection parity.
        let h = 4usize;
        let dim = 128usize;
        let topk = 8usize;
        let qv = lcg_f32(t * h * dim, 601, 0.1);
        let wv = lcg_f32(t * h, 602, 0.5);
        let kv = lcg_f32(m * dim, 603, 0.1);
        let qb = encode_bf16(&qv);
        let kb = encode_bf16(&kv);
        let qq = decode_bf16(&qb);
        let kq = decode_bf16(&kb);
        let qbuf = d.new_buffer_with_bytes(&qb).unwrap();
        let wbuf = d.new_buffer_with_bytes(&encode_f32(&wv)).unwrap();
        let kbuf = d.new_buffer_with_bytes(&kb).unwrap();
        let bbuf = d.new_buffer_with_bytes(&encode_i32(&blocks)).unwrap();
        let width = block_cols * block_size;
        let cscorebuf = d.new_buffer(t * width * 4).unwrap();
        let obuf = d.new_buffer(t * topk * 4).unwrap();
        run_gpu(&q, |enc| {
            mla.sparse_indexer_scores_candidates_bf16(
                enc,
                &qbuf,
                0,
                &wbuf,
                0,
                &kbuf,
                &bbuf,
                &cscorebuf,
                t as u32,
                h as u32,
                dim as u32,
                m as u32,
                ratio,
                q_start,
                block_size as u32,
                block_cols as u32,
            );
        });
        let got_scores = decode_f32(cscorebuf.as_bytes());
        run_gpu(&q, |enc| {
            mla.sparse_indexer_candidate_select(
                enc,
                &cscorebuf,
                &bbuf,
                &obuf,
                t as u32,
                width as u32,
                block_cols as u32,
                topk as u32,
                block_size as u32,
            );
        });
        let got_idx = decode_i32(obuf.as_bytes());
        let mut want_scores = vec![0.0f32; t * width];
        let mut want_idx = vec![-1i32; t * topk];
        let mut mutated = vec![0.0f32; t * width];
        for row in 0..t {
            let pos = q_start + row as i32;
            let visible = ((pos + 1) / r) as usize;
            for p in 0..width {
                let bi = p / block_size;
                let blk = blocks[row * block_cols + bi];
                let mut row_key = -1i32;
                if blk >= 0 {
                    row_key = blk * block_size as i32 + (p % block_size) as i32;
                }
                let v = if row_key >= 0
                    && (row_key as usize) < m
                    && (row_key as i32) < visible as i32
                {
                    let mut acc = 0.0f32;
                    for hi in 0..h {
                        let mut dot = 0.0f32;
                        for di in 0..dim {
                            dot += qq[(row * h + hi) * dim + di]
                                * kq[row_key as usize * dim + di];
                        }
                        acc += wv[row * h + hi] * dot.max(0.0);
                    }
                    acc
                } else {
                    f32::NEG_INFINITY
                };
                want_scores[row * width + p] = v;
                mutated[row * width + p] = v;
            }
            let mut order: Vec<usize> = (0..width).collect();
            order.sort_by(|&a, &b| {
                mutated[row * width + b]
                    .partial_cmp(&mutated[row * width + a])
                    .unwrap()
                    .then(a.cmp(&b))
            });
            let n_sel = width.min(topk);
            let mut ids: Vec<i32> = order[..n_sel]
                .iter()
                .filter(|&&p| mutated[row * width + p] > f32::NEG_INFINITY)
                .map(|&p| {
                    let bi = p / block_size;
                    let blk = blocks[row * block_cols + bi];
                    blk * block_size as i32 + (p % block_size) as i32
                })
                .collect();
            ids.sort_unstable();
            for (j, &id) in ids.iter().enumerate() {
                if j < topk {
                    want_idx[row * topk + j] = id;
                }
            }
        }
        for (i, (&g, &e)) in got_scores.iter().zip(want_scores.iter()).enumerate() {
            if e.is_infinite() && e.is_sign_negative() {
                assert_eq!(g, f32::NEG_INFINITY, "candidate score mask at {i}");
            } else {
                assert!(
                    (g - e).abs() <= 2e-2,
                    "candidate score mismatch at {i}: got {g}, want {e}"
                );
            }
        }
        assert_eq!(got_idx, want_idx, "candidate select");
    }

    fn write_bf16_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[f32],
    ) {
        tensors.push((
            name.to_string(),
            "BF16".to_string(),
            shape.to_vec(),
            encode_bf16(vals),
        ));
    }

    fn write_f32_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[f32],
    ) {
        tensors.push((
            name.to_string(),
            "F32".to_string(),
            shape.to_vec(),
            encode_f32(vals),
        ));
    }

    fn write_u8_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[u8],
    ) {
        tensors.push((
            name.to_string(),
            "U8".to_string(),
            shape.to_vec(),
            vals.to_vec(),
        ));
    }

    fn write_u32_bytes_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        bytes: &[u8],
    ) {
        tensors.push((
            name.to_string(),
            "U32".to_string(),
            shape.to_vec(),
            bytes.to_vec(),
        ));
    }

    fn write_mxfp8_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        rows: usize,
        k: usize,
        seed: u32,
    ) {
        let table: [u8; 8] = [0x38, 0xB8, 0x30, 0xB0, 0x00, 0x3A, 0xBA, 0x34];
        let mut weight = Vec::with_capacity(rows * k);
        for i in 0..rows * k {
            weight.push(table[((i as u32 * 7 + seed) % 8) as usize]);
        }
        write_u32_bytes_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[rows, k / 4],
            &weight,
        );
        write_u8_tensor(
            tensors,
            &format!("{prefix}.scales"),
            &[rows, k / 32],
            &vec![127u8; rows * (k / 32)],
        );
    }

    fn write_mxfp4_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        experts: usize,
        rows: usize,
        k: usize,
        seed: u32,
    ) {
        let bytes_per_row = k / 2;
        let mut weight = Vec::with_capacity(experts * rows * bytes_per_row);
        for i in 0..experts * rows * bytes_per_row {
            weight.push(((i as u32 * 5 + seed) % 251) as u8 & 0x77);
        }
        write_u32_bytes_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[experts, rows, k / 8],
            &weight,
        );
        write_u8_tensor(
            tensors,
            &format!("{prefix}.scales"),
            &[experts, rows, k / 32],
            &vec![127u8; experts * rows * (k / 32)],
        );
    }

    fn build_tiny_model_dir(
        dir: &std::path::Path,
        num_layers: usize,
        max_pos: usize,
        candidate_source_layer: usize,
    ) -> DeepSeekV41Config {
        use bf_weights::config::DeepSeekV41Config;
        let mut cfg = DeepSeekV41Config::default();
        cfg.bos_token_id = Some(0);
        cfg.eos_token_id = Some(0);
        cfg.pad_token_id = Some(0);
        let tc = &mut cfg.text_config;
        tc.vocab_size = 64;
        tc.hidden_size = 128;
        tc.moe_intermediate_size = 64;
        tc.num_hidden_layers = num_layers;
        tc.num_attention_heads = 4;
        tc.num_key_value_heads = 1;
        tc.head_dim = 64;
        tc.qk_rope_head_dim = 16;
        tc.q_lora_rank = 64;
        tc.o_lora_rank = 64;
        tc.o_groups = 2;
        tc.rms_norm_eps = 1e-6;
        tc.n_routed_experts = 4;
        tc.n_shared_experts = 1;
        tc.num_experts_per_tok = 2;
        tc.sliding_window = 8;
        tc.compress_ratios = (0..num_layers)
            .map(|i| if i == 1 { 2 } else if i >= 2 { 1 } else { 0 })
            .collect();
        tc.kv_source_layer_ids = vec![1];
        tc.index_source_layer_ids = (1..num_layers).collect();
        tc.index_n_heads = 4;
        tc.index_head_dim = 32;
        tc.index_topk = 4;
        tc.candidate_source_layer_id = candidate_source_layer;
        tc.candidate_topk_blocks = 2048;
        tc.candidate_block_size = 8;
        tc.hc_mult = 4;
        tc.engram_layer_ids = Vec::new();
        tc.num_nextn_predict_layers = 0;
        tc.dspark_target_layer_ids = vec![1];
        tc.dspark_n_routed_experts = 4;
        tc.dspark_num_experts_per_tok = 2;
        let tc = cfg.text_config.clone();

        std::fs::create_dir_all(dir).unwrap();
        let mut json = serde_json::to_value(&cfg).unwrap();
        json["max_position_embeddings"] = serde_json::json!(max_pos);
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&json).unwrap(),
        )
        .unwrap();

        let d = tc.hidden_size;
        let hc = tc.hc_mult;
        let hd = tc.head_dim;
        let q_rank = tc.q_lora_rank;
        let og = tc.o_groups;
        let o_rank = tc.o_lora_rank;
        let inter = tc.moe_intermediate_size;
        let idxh = tc.index_n_heads;
        let idxd = tc.index_head_dim;
        let e = tc.n_routed_experts;
        let vocab = tc.vocab_size;

        let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        write_bf16_tensor(
            &mut tensors,
            "language_model.embed.weight",
            &[vocab, d],
            &lcg_f32(vocab * d, 701, 0.05),
        );
        write_bf16_tensor(
            &mut tensors,
            "language_model.norm.weight",
            &[d],
            &vec![1.0f32; d],
        );
        write_bf16_tensor(
            &mut tensors,
            "language_model.head.weight",
            &[vocab, d],
            &lcg_f32(vocab * d, 702, 0.05),
        );

        for layer in 0..tc.num_hidden_layers {
            let p = format!("language_model.layers.{layer}");
            let seed = 800 + layer as u32 * 100;
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_fn"),
                &[24, hc * d],
                &lcg_f32(24 * hc * d, seed + 1, 0.01),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_base"),
                &[24],
                &vec![0.0f32; 24],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_scale"),
                &[3],
                &vec![1.0f32; 3],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_fn"),
                &[24, hc * d],
                &lcg_f32(24 * hc * d, seed + 2, 0.01),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_base"),
                &[24],
                &vec![0.0f32; 24],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_scale"),
                &[3],
                &vec![1.0f32; 3],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn_norm.weight"),
                &[d],
                &vec![1.0f32; d],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.ffn_norm.weight"),
                &[d],
                &vec![1.0f32; d],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.attn.attn_sink"),
                &[tc.num_attention_heads],
                &vec![0.0f32; tc.num_attention_heads],
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wq_a"),
                q_rank,
                d,
                seed + 3,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.q_norm.weight"),
                &[q_rank],
                &vec![1.0f32; q_rank],
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wq_b"),
                tc.num_attention_heads * hd,
                q_rank,
                seed + 4,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wkv"),
                hd,
                d,
                seed + 5,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.kv_norm.weight"),
                &[hd],
                &vec![1.0f32; hd],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.wo_a.weight"),
                &[og * o_rank, tc.num_attention_heads * hd / og],
                &lcg_f32(
                    og * o_rank * (tc.num_attention_heads * hd / og),
                    seed + 6,
                    0.05,
                ),
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wo_b"),
                d,
                og * o_rank,
                seed + 7,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w1"),
                inter,
                d,
                seed + 8,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w3"),
                inter,
                d,
                seed + 9,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w2"),
                d,
                inter,
                seed + 10,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.ffn.gate.weight"),
                &[e, d],
                &lcg_f32(e * d, seed + 11, 0.05),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.ffn.gate.bias"),
                &[e],
                &vec![0.0f32; e],
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w1"),
                e,
                inter,
                d,
                seed + 12,
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w3"),
                e,
                inter,
                d,
                seed + 13,
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w2"),
                e,
                d,
                inter,
                seed + 14,
            );
            if tc.kv_source_layer_ids.contains(&layer) {
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.compressor.norm.weight"),
                    &[hd],
                    &vec![1.0f32; hd],
                );
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.compressor.wkv.weight"),
                    &[hd, d],
                    &lcg_f32(hd * d, seed + 15, 0.05),
                );
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.compressor.wgate.weight"),
                    &[hd, d],
                    &lcg_f32(hd * d, seed + 16, 0.05),
                );
            }
            if tc.index_source_layer_ids.contains(&layer) {
                write_mxfp8_tensor(
                    &mut tensors,
                    &format!("{p}.attn.indexer.wq_b"),
                    idxh * idxd,
                    q_rank,
                    seed + 17,
                );
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.indexer.weights_proj.weight"),
                    &[idxh, d],
                    &lcg_f32(idxh * d, seed + 18, 0.05),
                );
                if tc.kv_source_layer_ids.contains(&layer) {
                    write_bf16_tensor(
                        &mut tensors,
                        &format!("{p}.attn.indexer.wk.weight"),
                        &[idxd, hd],
                        &lcg_f32(idxd * hd, seed + 19, 0.05),
                    );
                    write_bf16_tensor(
                        &mut tensors,
                        &format!("{p}.attn.indexer.k_norm.weight"),
                        &[idxd],
                        &vec![1.0f32; idxd],
                    );
                }
            }
        }

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes =
            serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = Vec::new();
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        cfg
    }

    fn fill_cache_bf16(buf: &mut Buffer, count: usize, seed: u32) {
        let vals = lcg_f32(count, seed, 0.2);
        let bytes = encode_bf16(&vals);
        let dst = buf.as_bytes_mut();
        let n = bytes.len().min(dst.len());
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    fn fill_cache_packed_index_k(
        buf: &mut Buffer,
        rows: usize,
        idxd: usize,
        seed: u32,
    ) {
        let row_bytes = packed_index_k_row_bytes(idxd);
        let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let mut bytes = vec![0u8; rows * row_bytes];
        for row in 0..rows {
            for i in 0..row_bytes {
                state = state
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let b = (state >> 16) as u8;
                bytes[row * row_bytes + i] = if i >= idxd / 2 {
                    124u8 + (b % 5)
                } else {
                    b
                };
            }
        }
        let dst = buf.as_bytes_mut();
        let n = bytes.len().min(dst.len());
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    fn build_ragged_caches(
        device: &Device,
        tc: &bf_weights::config::DeepSeekV41TextConfig,
        start: usize,
        seed: u32,
    ) -> Vec<LayerKvCache> {
        let mut caches = LayerKvCache::new_all(device, tc, 32).unwrap();
        for (i, cache) in caches.iter_mut().enumerate() {
            cache.offset = start;
            cache.local_len = start.min(tc.sliding_window);
            let local_rows = cache.local_len;
            let lseed = seed + i as u32 * 17;
            if let Some(buf) = std::sync::Arc::get_mut(&mut cache.local_kv) {
                fill_cache_bf16(buf, local_rows * tc.head_dim, lseed);
            }
            if cache.layout.is_kv_source && cache.layout.ratio > 0 {
                cache.comp_len = start / cache.layout.ratio;
                cache.pending_len = start % cache.layout.ratio;
                if let Some(comp) = cache.comp_kv.as_mut()
                    && let Some(buf) = std::sync::Arc::get_mut(comp)
                {
                    fill_cache_bf16(
                        buf,
                        cache.comp_len * tc.head_dim,
                        lseed + 1,
                    );
                }
                if let Some(ik) = cache.index_k.as_mut()
                    && let Some(buf) = std::sync::Arc::get_mut(ik)
                {
                    fill_cache_packed_index_k(
                        buf,
                        cache.comp_len,
                        tc.index_head_dim,
                        lseed + 2,
                    );
                }
            }
        }
        caches
    }

    #[test]
    fn forward_ragged_batch_matches_individual_requests() {
        use bf_models::deepseek_v41::DeepSeekV41Model;

        let dir = std::env::temp_dir().join(format!(
            "bf_layer2_tiny_ragged_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = build_tiny_model_dir(&dir, 2, 32, 20);
        let tc = cfg.text_config.clone();
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let mut model = DeepSeekV41Model::load(
            &device,
            &dir,
            None::<&bf_offload::ResidencyPlan>,
        )
        .expect("load tiny model");

        let tokens0 = vec![1u32, 2, 3];
        let tokens1 = vec![4u32, 5, 6, 7, 8];
        let starts = [0usize, 4usize];
        let hidden_cols = tc.hidden_size;

        // Sequential reference (per-request forward_tokens with DSpark capture).
        let mut c0 = build_ragged_caches(&device, &tc, starts[0], 900);
        let mut c1 = build_ragged_caches(&device, &tc, starts[1], 901);
        let out0 = model
            .forward_tokens(&queue, &tokens0, &mut c0, starts[0], true)
            .expect("forward req0");
        let out1 = model
            .forward_tokens(&queue, &tokens1, &mut c1, starts[1], true)
            .expect("forward req1");
        let seq_logits0 = out0.logits_f32();
        let seq_logits1 = out1.logits_f32();
        let seq_hidden0 = out0.dspark_hidden_f32().expect("hidden req0");
        let seq_hidden1 = out1.dspark_hidden_f32().expect("hidden req1");

        // Ragged batched forward.
        let mut r0 = build_ragged_caches(&device, &tc, starts[0], 900);
        let mut r1 = build_ragged_caches(&device, &tc, starts[1], 901);
        let mut h0 = vec![-1i64; tc.engram_max_ngram_size.saturating_sub(1)];
        let mut h1 = vec![-1i64; tc.engram_max_ngram_size.saturating_sub(1)];
        let mut cap0 = vec![device
            .new_buffer(tokens0.len() * hidden_cols * 2)
            .unwrap()];
        let mut cap1 = vec![device
            .new_buffer(tokens1.len() * hidden_cols * 2)
            .unwrap()];
        let ragged_out = {
            let mut kv_slices: Vec<&mut [LayerKvCache]> =
                vec![r0.as_mut_slice(), r1.as_mut_slice()];
            let mut hist_refs: Vec<&mut Vec<i64>> =
                vec![&mut h0, &mut h1];
            let mut capture_slices: Vec<&mut [Buffer]> =
                vec![cap0.as_mut_slice(), cap1.as_mut_slice()];
            model
                .forward_ragged_batch(
                    &queue,
                    &[&tokens0, &tokens1],
                    &mut kv_slices,
                    &mut hist_refs,
                    &starts,
                    Some(capture_slices.as_mut_slice()),
                )
                .expect("ragged forward")
        };
        let ragged_logits = ragged_out.logits_f32();
        let vocab = ragged_out.vocab_size;
        assert_eq!(ragged_out.rows, tokens0.len() + tokens1.len());
        let n0 = tokens0.len();
        let n1 = tokens1.len();
        assert_close(
            &ragged_logits[..n0 * vocab],
            &seq_logits0,
            5e-2,
            "ragged req0 logits",
        );
        assert_close(
            &ragged_logits[n0 * vocab..(n0 + n1) * vocab],
            &seq_logits1,
            5e-2,
            "ragged req1 logits",
        );
        let cap0_vals = decode_bf16(cap0[0].as_bytes());
        let cap1_vals = decode_bf16(cap1[0].as_bytes());
        assert_close(
            &cap0_vals[..n0 * hidden_cols],
            &seq_hidden0,
            5e-2,
            "ragged req0 dspark hidden",
        );
        assert_close(
            &cap1_vals[..n1 * hidden_cols],
            &seq_hidden1,
            5e-2,
            "ragged req1 dspark hidden",
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn layer_candidate_pruning_wiring_matches_full_indexer() {
        use bf_models::deepseek_v41::DeepSeekV41Model;

        let dir = std::env::temp_dir().join(format!(
            "bf_layer2_tiny_cand_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = build_tiny_model_dir(&dir, 3, 8192, 1);
        let tc = cfg.text_config.clone();
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let mut model = DeepSeekV41Model::load(
            &device,
            &dir,
            None::<&bf_offload::ResidencyPlan>,
        )
        .expect("load tiny candidate model");
        let start = 4100usize;
        let build_caches = |seed: u32| {
            let mut caches = LayerKvCache::new_all(&device, &tc, 8192).unwrap();
            for (i, cache) in caches.iter_mut().enumerate() {
                cache.offset = start;
                cache.local_len = start.min(tc.sliding_window);
                let lseed = seed + i as u32 * 17;
                if let Some(buf) = std::sync::Arc::get_mut(&mut cache.local_kv) {
                    fill_cache_bf16(
                        buf,
                        cache.local_len * tc.head_dim,
                        lseed,
                    );
                }
                if cache.layout.is_kv_source && cache.layout.ratio > 0 {
                    cache.comp_len = start / cache.layout.ratio;
                    cache.pending_len = start % cache.layout.ratio;
                    if let Some(comp) = cache.comp_kv.as_mut()
                        && let Some(buf) = std::sync::Arc::get_mut(comp)
                    {
                        fill_cache_bf16(
                            buf,
                            cache.comp_len * tc.head_dim,
                            lseed + 1,
                        );
                    }
                    if let Some(ik) = cache.index_k.as_mut()
                        && let Some(buf) = std::sync::Arc::get_mut(ik)
                    {
                        fill_cache_packed_index_k(
                            buf,
                            cache.comp_len,
                            tc.index_head_dim,
                            lseed + 2,
                        );
                    }
                }
            }
            caches
        };

        model.config.text_config.candidate_topk_blocks = 2048;
        let mut enabled_caches = build_caches(1100);
        let enabled = model
            .forward_tokens(&queue, &[1u32], &mut enabled_caches, start, false)
            .expect("candidate enabled forward");
        assert!(model.shared.candidates.is_some());
        assert_eq!(model.shared.candidate_cols, 257);
        let enabled_logits = enabled.logits_f32();

        model.config.text_config.candidate_topk_blocks = 0;
        let mut disabled_caches = build_caches(1100);
        let disabled = model
            .forward_tokens(&queue, &[1u32], &mut disabled_caches, start, false)
            .expect("candidate disabled forward");
        assert!(model.shared.candidates.is_none());
        assert_eq!(model.shared.candidate_cols, 0);
        let disabled_logits = disabled.logits_f32();

        assert_close(
            &enabled_logits,
            &disabled_logits,
            2e-2,
            "candidate pruning logits",
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tree_verify_and_commit_packed_index_k_matches_sequential() {
        use bf_models::deepseek_v41::DeepSeekV41Model;
        use bf_models::deepseek_v41::model::TreeVerifyInput;

        let dir = std::env::temp_dir().join(format!(
            "bf_layer2_tiny_tree_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = build_tiny_model_dir(&dir, 3, 128, 1);
        let tc = cfg.text_config.clone();
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let mut model = DeepSeekV41Model::load(
            &device,
            &dir,
            None::<&bf_offload::ResidencyPlan>,
        )
        .expect("load tiny tree model");

        let prefix = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let tree_tokens = [20u32, 21, 22, 23];
        let parents = [-1i32, 0, 1, 0];
        let depths = [0u16, 1, 2, 1];
        let masks = [0b0001u32, 0b0011, 0b0111, 0b1001];
        let winning_path = [0usize, 1, 2];
        let branch = [20u32, 21, 22];

        let mut seq_caches =
            LayerKvCache::new_all(&device, &tc, 128).unwrap();
        let mut tree_caches =
            LayerKvCache::new_all(&device, &tc, 128).unwrap();

        let seq_all: Vec<u32> = prefix
            .iter()
            .chain(branch.iter())
            .copied()
            .collect();
        let seq_out = model
            .forward_tokens(&queue, &seq_all, &mut seq_caches, 0, false)
            .expect("sequential forward");
        let seq_logits = seq_out.logits_f32();
        let vocab = seq_out.vocab_size;

        model
            .forward_tokens(&queue, &prefix, &mut tree_caches, 0, false)
            .expect("tree prefix forward");
        let tree = TreeVerifyInput {
            tokens: &tree_tokens,
            parents: &parents,
            depths: &depths,
            tree_mask: &masks,
        };
        let history =
            vec![-1i64; tc.engram_max_ngram_size.saturating_sub(1)];
        let tree_out = model
            .forward_tree_verify(
                &queue,
                &tree,
                &mut tree_caches,
                &history,
                prefix.len(),
                false,
                true,
                None,
            )
            .expect("tree verify");
        let tree_logits = tree_out.logits_f32();
        let node2_start = 2 * vocab;
        let seq_node2_start = (prefix.len() + 2) * vocab;
        assert_close(
            &tree_logits[node2_start..node2_start + vocab],
            &seq_logits[seq_node2_start..seq_node2_start + vocab],
            5e-2,
            "tree node2 logits vs sequential",
        );

        model
            .commit_tree_winning_path(
                &queue,
                &mut tree_caches,
                &winning_path,
            )
            .expect("commit winning path");

        for (i, (s, t)) in
            seq_caches.iter().zip(tree_caches.iter()).enumerate()
        {
            assert_eq!(s.offset, t.offset, "offset layer {i}");
            assert_eq!(s.comp_len, t.comp_len, "comp_len layer {i}");
            assert_eq!(s.pending_len, t.pending_len, "pending layer {i}");
            if let (Some(sb), Some(tb)) = (&s.index_k, &t.index_k) {
                let row_bytes = if s.layout.index_k_fp4 {
                    packed_index_k_row_bytes(tc.index_head_dim)
                } else {
                    tc.index_head_dim * 2
                };
                let used = s.comp_len * row_bytes;
                assert_eq!(
                    &sb.as_bytes()[..used],
                    &tb.as_bytes()[..used],
                    "packed index_k bytes layer {i}"
                );
            }
            if let (Some(sb), Some(tb)) = (&s.comp_kv, &t.comp_kv) {
                let row_bytes = if s.layout.comp_kv_fp4 {
                    packed_row_bytes(tc.head_dim)
                } else {
                    tc.head_dim * 2
                };
                let used = s.comp_len * row_bytes;
                assert_eq!(
                    &sb.as_bytes()[..used],
                    &tb.as_bytes()[..used],
                    "comp_kv bytes layer {i}"
                );
            }
        }

        // A post-commit decode must match the sequential cache state.
        let next = [17u32];
        let seq_dec = model
            .forward_tokens(
                &queue,
                &next,
                &mut seq_caches,
                seq_all.len(),
                false,
            )
            .expect("sequential decode");
        let tree_dec = model
            .forward_tokens(
                &queue,
                &next,
                &mut tree_caches,
                prefix.len() + winning_path.len(),
                false,
            )
            .expect("post-commit decode");
        assert_close(
            &tree_dec.logits_f32(),
            &seq_dec.logits_f32(),
            5e-2,
            "post-commit decode logits",
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
