//! Apple Silicon Metal GPU parity tests for Wave 42A's untruncated softmax
//! row-normalization and single-row exact residual sampling kernels.

#[cfg(target_os = "macos")]
mod gpu {
    use bf_metal::{Buffer, CommandQueue, Device};
    use bf_models::deepseek_v41::DeepSeekKernels;

    fn device() -> Device {
        Device::system_default().expect("Apple Silicon Metal device required")
    }

    fn upload_f32(device: &Device, vals: &[f32]) -> Buffer {
        let mut buf = device
            .new_buffer((vals.len().max(1)) * 4)
            .expect("allocate f32 buffer");
        if !vals.is_empty() {
            let bytes = bytemuck::cast_slice::<f32, u8>(vals);
            buf.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        buf
    }

    fn upload_u32(device: &Device, vals: &[u32]) -> Buffer {
        let mut buf = device
            .new_buffer((vals.len().max(1)) * 4)
            .expect("allocate u32 buffer");
        if !vals.is_empty() {
            let bytes = bytemuck::cast_slice::<u32, u8>(vals);
            buf.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        buf
    }

    fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        let slice = bytemuck::cast_slice::<u8, f32>(&buf.as_bytes()[..count * 4]);
        slice.to_vec()
    }

    fn read_u32(buf: &Buffer, count: usize) -> Vec<u32> {
        let slice = bytemuck::cast_slice::<u8, u32>(&buf.as_bytes()[..count * 4]);
        slice.to_vec()
    }

    fn fill_lcg(out: &mut [f32], mut seed: u64, amp: f32) {
        for v in out.iter_mut() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 32) as u32) as f32 / (u32::MAX as f32);
            *v = (unit * 2.0 - 1.0) * amp;
        }
    }

    fn cpu_row_norm_fp64(row: &[f32], temp: f64) -> (f64, f64) {
        let mut max_val = f64::NEG_INFINITY;
        for &x in row {
            if !x.is_nan() && (x as f64) > max_val {
                max_val = x as f64;
            }
        }
        if !max_val.is_finite() {
            return (max_val, f64::NAN);
        }
        let inv_temp = 1.0 / temp;
        let mut sum = 0.0f64;
        for &x in row {
            if x.is_finite() {
                sum += ((x as f64 - max_val) * inv_temp).exp();
            }
        }
        (max_val, sum)
    }

    /// Returns `(sampled_token, total_mass, cdf_lo_of_got_tok, cdf_hi_of_got_tok)`.
    fn cpu_sample_residual_fp64(
        row: &[f32],
        q_ids: &[u32],
        q_probs: &[f32],
        max_val: f64,
        temp: f64,
        sum_exp: f64,
        eta: f64,
        u_draw: f64,
        check_tok: u32,
    ) -> (u32, f64, f64, f64) {
        let inv_temp = 1.0 / temp;
        let inv_sum = 1.0 / sum_exp;
        let mut q_map = std::collections::HashMap::<usize, f64>::with_capacity(q_ids.len());
        for (&id, &qp) in q_ids.iter().zip(q_probs.iter()) {
            if qp.is_finite() && qp > 0.0 {
                q_map.insert(id as usize, qp as f64);
            }
        }
        let mut weights = Vec::with_capacity(row.len());
        let mut total = 0.0f64;
        for (v, &x) in row.iter().enumerate() {
            let p = if x.is_finite() {
                ((x as f64 - max_val) * inv_temp).exp() * inv_sum
            } else {
                0.0
            };
            let w = if q_ids.is_empty() {
                p
            } else {
                let qv = q_map.get(&v).copied().unwrap_or(0.0);
                (eta * p - qv).max(0.0)
            };
            weights.push(w);
            total += w;
        }
        if !(total > 0.0) || !total.is_finite() {
            return (u32::MAX, 0.0, 0.0, 0.0);
        }
        let target = u_draw.clamp(0.0, 0.99999994) * total;
        let mut cum = 0.0f64;
        let mut sampled = u32::MAX;
        let mut last_pos = u32::MAX;
        let mut got_lo = 0.0f64;
        let mut got_hi = 0.0f64;
        for (v, &w) in weights.iter().enumerate() {
            let lo = cum;
            cum += w;
            if v as u32 == check_tok {
                got_lo = lo;
                got_hi = cum;
            }
            if w > 0.0 {
                last_pos = v as u32;
                if sampled == u32::MAX && target < cum {
                    sampled = v as u32;
                }
            }
        }
        if sampled == u32::MAX {
            sampled = last_pos;
        }
        (sampled, total, got_lo, got_hi)
    }

    fn run_norm(
        kernels: &DeepSeekKernels,
        queue: &CommandQueue,
        logits: &Buffer,
        inv_temps: &Buffer,
        out_max: &Buffer,
        out_sum_exp: &Buffer,
        rows: u32,
        vocab: u32,
    ) {
        let cb = queue.new_command_buffer().expect("cb");
        {
            let mut enc = cb.new_compute_encoder().expect("enc");
            kernels.v41_softmax_row_norm_f32(
                &mut enc,
                logits,
                inv_temps,
                out_max,
                out_sum_exp,
                rows,
                vocab,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed().expect("wait");
    }

    #[test]
    fn softmax_row_norm_matches_cpu_fp64_across_vocab_rows_and_temps() {
        let d = device();
        let kernels = DeepSeekKernels::new(&d).expect("kernels");
        let queue = d.new_command_queue().expect("queue");

        for vocab in [129_280usize, 129_283usize] {
            let rows = 12usize;
            let mut logits = vec![0.0f32; rows * vocab];
            let mut temps = vec![1.0f64; rows];
            for r in 0..rows {
                let row = &mut logits[r * vocab..(r + 1) * vocab];
                temps[r] = if r % 2 == 0 { 1.0 } else { 0.6 };
                match r {
                    0 => fill_lcg(row, 101 + vocab as u64, 4.0),
                    1 => {
                        row.fill(-5.0);
                        row[12_345] = 20.0;
                        row[777] = 19.5;
                    }
                    2 => row.fill(0.0),
                    3 => {
                        row.fill(-1000.0);
                        row[0] = 1000.0;
                        row[vocab - 1] = 999.0;
                    }
                    4 => row.fill(-500.0),
                    5 => {
                        fill_lcg(row, 555, 6.0);
                        for i in (0..vocab).step_by(97) {
                            row[i] = f32::NAN;
                        }
                        for i in (1..vocab).step_by(131) {
                            row[i] = f32::NEG_INFINITY;
                        }
                    }
                    6 => fill_lcg(row, 606, 2.5),
                    7 => {
                        row.fill(-20.0);
                        row[vocab - 1] = 15.0;
                        row[vocab - 2] = 14.8;
                        row[vocab - 3] = 14.2;
                    }
                    8 => row.fill(f32::NEG_INFINITY),
                    9 => {
                        fill_lcg(row, 909, 3.0);
                        row[42] = f32::INFINITY;
                    }
                    10 => fill_lcg(row, 1010, 12.0),
                    _ => fill_lcg(row, 1111, 0.25),
                }
            }

            let inv_temps: Vec<f32> = temps.iter().map(|&t| (1.0 / t) as f32).collect();
            let logits_buf = upload_f32(&d, &logits);
            let inv_temps_buf = upload_f32(&d, &inv_temps);
            let out_max_buf = d.new_buffer(rows * 4).expect("out_max");
            let out_sum_buf = d.new_buffer(rows * 4).expect("out_sum");

            run_norm(
                &kernels,
                &queue,
                &logits_buf,
                &inv_temps_buf,
                &out_max_buf,
                &out_sum_buf,
                rows as u32,
                vocab as u32,
            );

            let got_max = read_f32(&out_max_buf, rows);
            let got_sum = read_f32(&out_sum_buf, rows);

            for r in 0..rows {
                let row = &logits[r * vocab..(r + 1) * vocab];
                let (want_max, want_sum) = cpu_row_norm_fp64(row, temps[r]);
                if !want_sum.is_finite() {
                    assert!(
                        got_sum[r].is_nan(),
                        "vocab={vocab} row={r}: expected NaN sum_exp sentinel, got {}",
                        got_sum[r]
                    );
                } else {
                    assert!(
                        (got_max[r] as f64 - want_max).abs() <= 1e-6,
                        "vocab={vocab} row={r}: max mismatch got={} want={}",
                        got_max[r],
                        want_max
                    );
                    let rel = ((got_sum[r] as f64) - want_sum).abs() / want_sum.max(1e-30);
                    assert!(
                        rel <= 2e-5,
                        "vocab={vocab} row={r}: sum_exp rel err {rel:.3e} (got={} want={})",
                        got_sum[r],
                        want_sum
                    );
                }
            }
        }
    }

    #[test]
    fn softmax_sample_residual_matches_cpu_fp64_for_bonus_and_replacement() {
        let d = device();
        let kernels = DeepSeekKernels::new(&d).expect("kernels");
        let queue = d.new_command_queue().expect("queue");

        let vocab = 129_280usize;
        let temp = 1.0f64;
        let inv_temp = (1.0 / temp) as f32;

        // Build a 3-row logits buffer so we also test non-zero logits_offset_bytes.
        let mut all_logits = vec![0.0f32; 3 * vocab];
        fill_lcg(&mut all_logits[0..vocab], 2026, 3.0);
        // Row 1: peaked distribution around a few dozen tokens
        all_logits[vocab..2 * vocab].fill(-6.0);
        for k in 0..64usize {
            let idx = (k * 1999 + 17) % vocab;
            all_logits[vocab + idx] = 8.0 - (k as f32) * 0.12;
        }
        // Row 2: moderate spread
        fill_lcg(&mut all_logits[2 * vocab..3 * vocab], 4040, 1.5);

        let logits_buf = upload_f32(&d, &all_logits);

        struct Case {
            name: &'static str,
            row_idx: usize,
            q_ids: Vec<u32>,
            q_probs: Vec<f32>,
            eta: f32,
        }

        // Unsorted 64-entry draft support for case 3
        let mut q64_ids = Vec::with_capacity(64);
        let mut q64_probs = Vec::with_capacity(64);
        for k in (0..64usize).rev() {
            q64_ids.push(((k * 1999 + 17) % vocab) as u32);
            q64_probs.push(1.0f32 / 64.0f32);
        }

        let cases = vec![
            Case {
                name: "bonus_q0_row0",
                row_idx: 0,
                q_ids: vec![],
                q_probs: vec![],
                eta: 1.0,
            },
            Case {
                name: "onehot_q1_row1",
                row_idx: 1,
                q_ids: vec![17],
                q_probs: vec![1.0],
                eta: 0.85,
            },
            Case {
                name: "unsorted_q64_peaked_row1",
                row_idx: 1,
                q_ids: q64_ids.clone(),
                q_probs: q64_probs.clone(),
                eta: 1.15,
            },
            Case {
                name: "unsorted_q64_flat_row2",
                row_idx: 2,
                q_ids: q64_ids,
                q_probs: q64_probs,
                eta: 0.9,
            },
        ];

        let out_token_buf = d.new_buffer(4).expect("out_token");
        let out_mass_buf = d.new_buffer(4).expect("out_mass");

        for case in &cases {
            let row = &all_logits[case.row_idx * vocab..(case.row_idx + 1) * vocab];
            let (max_f64, sum_f64) = cpu_row_norm_fp64(row, temp);
            let max_f32 = max_f64 as f32;
            let inv_sum_f32 = (1.0 / sum_f64) as f32;

            let q_ids_buf = upload_u32(&d, &case.q_ids);
            let q_probs_buf = upload_f32(&d, &case.q_probs);
            let row_offset_bytes = case.row_idx * vocab * 4;

            // Sample across 48 spread-out u values (avoiding exact float-epsilon boundary ties)
            let mut exact_matches = 0usize;
            let n_draws = 48usize;
            for s in 0..n_draws {
                let u_f32 = ((s as f32) + 0.37) / (n_draws as f32);
                let cb = queue.new_command_buffer().expect("cb");
                {
                    let mut enc = cb.new_compute_encoder().expect("enc");
                    kernels.v41_softmax_sample_residual_f32(
                        &mut enc,
                        &logits_buf,
                        row_offset_bytes,
                        &q_ids_buf,
                        &q_probs_buf,
                        &out_token_buf,
                        &out_mass_buf,
                        vocab as u32,
                        case.q_ids.len() as u32,
                        max_f32,
                        inv_temp,
                        inv_sum_f32,
                        case.eta,
                        u_f32,
                    );
                    enc.end();
                }
                cb.commit();
                cb.wait_until_completed().expect("wait");

                let got_tok = read_u32(&out_token_buf, 1)[0];
                let got_mass = read_f32(&out_mass_buf, 1)[0] as f64;
                let (want_tok, want_mass, got_lo, got_hi) = cpu_sample_residual_fp64(
                    row,
                    &case.q_ids,
                    &case.q_probs,
                    max_f32 as f64,
                    temp,
                    sum_f64,
                    case.eta as f64,
                    u_f32 as f64,
                    got_tok,
                );

                assert_ne!(got_tok, u32::MAX, "{}: unexpected sentinel", case.name);
                let mass_rel = (got_mass - want_mass).abs() / want_mass.max(1e-30);
                assert!(
                    mass_rel <= 5e-5,
                    "{}: total_mass rel err {mass_rel:.3e} (got={got_mass} want={want_mass})",
                    case.name
                );
                // Distance from target = u * want_mass to got_tok's exact FP64 CDF interval.
                let target = (u_f32 as f64) * want_mass;
                let cdf_err = if target < got_lo {
                    got_lo - target
                } else if target > got_hi {
                    target - got_hi
                } else {
                    0.0
                } / want_mass.max(1e-30);
                assert!(
                    cdf_err <= 2e-5,
                    "{}: draw {s} (u={u_f32}) got_tok={got_tok} want_tok={want_tok} cdf_err={cdf_err:.3e}",
                    case.name
                );
                if got_tok == want_tok {
                    exact_matches += 1;
                }
            }
            // Even on a flat 129,280-token distribution (each token ~7.7e-6 wide),
            // virtually all draws match exact token ID and 100% are within 2e-5 CDF.
            assert!(
                exact_matches >= n_draws - 6,
                "{}: only {exact_matches}/{n_draws} exact CDF token matches vs CPU FP64",
                case.name
            );
        }
    }
}
