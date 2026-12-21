//! Apple Silicon Metal GPU parity tests for Wave 43A GPU-resident prefill
//! expert dispatch (`v41_pack_routes_grouped` + indirect grouped MXFP4 MoE).

#[cfg(target_os = "macos")]
mod gpu {
    use std::collections::{HashMap, HashSet};

    use bf_metal::{Buffer, CommandQueue, Device};
    use bf_models::deepseek_v41::DeepSeekKernels;
    use bf_models::deepseek_v41::layer::{
        pack_routes_into_groups, pack_routes_into_groups32,
    };
    use bf_weights::pack_e8m0_rows;
    use half::bf16;

    const ABSENT_SLOT: u32 = u32::MAX;

    fn device() -> Device {
        Device::system_default().expect("Apple Silicon Metal device required")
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

    fn upload_bytes(device: &Device, bytes: &[u8]) -> Buffer {
        let mut buf = device
            .new_buffer(bytes.len().max(1))
            .expect("allocate byte buffer");
        if !bytes.is_empty() {
            buf.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        buf
    }

    fn upload_bf16(device: &Device, vals: &[f32]) -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        upload_bytes(device, &bytes)
    }

    fn read_u32(buf: &Buffer, count: usize) -> Vec<u32> {
        bytemuck::cast_slice::<u8, u32>(&buf.as_bytes()[..count * 4]).to_vec()
    }

    fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        bytemuck::cast_slice::<u8, f32>(&buf.as_bytes()[..count * 4]).to_vec()
    }

    fn run_gpu<F>(queue: &CommandQueue, f: F)
    where
        F: FnOnce(&mut bf_metal::ComputeEncoder<'_>),
    {
        let cb = queue.new_command_buffer().expect("new command buffer");
        {
            let mut enc = cb.new_compute_encoder().expect("new compute encoder");
            f(&mut enc);
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed().expect("gpu execution failed");
    }

    fn next_u32(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    fn fill_random_routes(t: usize, topk: usize, e: usize, seed: &mut u64) -> Vec<u32> {
        let mut out = Vec::with_capacity(t * topk);
        for _ in 0..t {
            let mut chosen: Vec<u32> = Vec::with_capacity(topk);
            while chosen.len() < topk {
                let cand = (next_u32(seed) as usize % e) as u32;
                if !chosen.contains(&cand) {
                    chosen.push(cand);
                }
            }
            out.extend(chosen);
        }
        out
    }

    fn fill_random_f32(n: usize, amp: f32, seed: &mut u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let u = next_u32(seed) as f32 / (u32::MAX as f32);
            out.push((u * 2.0 - 1.0) * amp);
        }
        out
    }

    fn random_mxfp4_weights(
        e: usize,
        n: usize,
        k: usize,
        seed: &mut u64,
    ) -> (Vec<u32>, Vec<u8>) {
        let w_words = e * n * (k / 8);
        let mut w = Vec::with_capacity(w_words);
        for _ in 0..w_words {
            w.push(next_u32(seed));
        }
        let s_len = e * n * (k / 32);
        let mut s = Vec::with_capacity(s_len);
        for _ in 0..s_len {
            // Valid E8M0 scale exponents around 2^-4..2^1 to keep outputs well-scaled.
            s.push(123u8 + (next_u32(seed) % 6) as u8);
        }
        (w, s)
    }

    fn verify_gpu_pack_against_cpu(
        device: &Device,
        queue: &CommandQueue,
        kernels: &DeepSeekKernels,
        gate_idx: &[u32],
        slot_map: &[u32],
        topk: usize,
        max_per_group: usize,
        grid_x_gate_up: u32,
        grid_x_down: u32,
    ) {
        let r = gate_idx.len();
        let e = slot_map.len();
        let max_groups = ((r / max_per_group) + e).min(r).max(1);

        // Build CPU reference routes for this bank.
        let mut cpu_routes: Vec<(u32, u32, u32)> = Vec::new();
        for (rt, &exp) in gate_idx.iter().enumerate() {
            let slot = slot_map[exp as usize];
            if slot != ABSENT_SLOT {
                cpu_routes.push(((rt / topk) as u32, rt as u32, slot));
            }
        }
        let (cpu_ng, cpu_ge, cpu_gc, _cpu_gt, _cpu_gr) = if max_per_group == 32 {
            pack_routes_into_groups32(&cpu_routes)
        } else {
            pack_routes_into_groups(&cpu_routes)
        };

        let gate_idx_buf = upload_u32(device, gate_idx);
        let slot_map_buf = upload_u32(device, slot_map);
        let grp_expert_buf = device.new_buffer(max_groups * 4).unwrap();
        let grp_count_buf = device.new_buffer(max_groups * 4).unwrap();
        let grp_tokens_buf = device.new_buffer(max_groups * max_per_group * 4).unwrap();
        let grp_routes_buf = device.new_buffer(max_groups * max_per_group * 4).unwrap();
        let indirect_gu = device.new_buffer(16).unwrap();
        let indirect_dn = device.new_buffer(16).unwrap();

        run_gpu(queue, |enc| {
            kernels.v41_pack_routes_grouped(
                enc,
                &gate_idx_buf,
                &slot_map_buf,
                &grp_expert_buf,
                &grp_count_buf,
                &grp_tokens_buf,
                &grp_routes_buf,
                &indirect_gu,
                &indirect_dn,
                r as u32,
                topk as u32,
                e as u32,
                max_per_group as u32,
                grid_x_gate_up,
                grid_x_down,
                max_groups as u32,
            );
        });

        let gu_args = read_u32(&indirect_gu, 3);
        let dn_args = read_u32(&indirect_dn, 3);
        if cpu_ng == 0 {
            assert_eq!(gu_args, vec![0, 0, 0]);
            assert_eq!(dn_args, vec![0, 0, 0]);
            return;
        }
        assert_eq!(gu_args, vec![grid_x_gate_up, cpu_ng as u32, 1]);
        assert_eq!(dn_args, vec![grid_x_down, cpu_ng as u32, 1]);

        let gpu_ge = read_u32(&grp_expert_buf, cpu_ng);
        let gpu_gc = read_u32(&grp_count_buf, cpu_ng);
        let gpu_gt = read_u32(&grp_tokens_buf, cpu_ng * max_per_group);
        let gpu_gr = read_u32(&grp_routes_buf, cpu_ng * max_per_group);

        // Group counts per physical slot must match CPU packing exactly.
        let mut cpu_by_slot: HashMap<u32, Vec<u32>> = HashMap::new();
        for (&slot, &cnt) in cpu_ge.iter().zip(cpu_gc.iter()) {
            cpu_by_slot.entry(slot).or_default().push(cnt);
        }
        let mut gpu_by_slot: HashMap<u32, Vec<u32>> = HashMap::new();
        for (&slot, &cnt) in gpu_ge.iter().zip(gpu_gc.iter()) {
            assert!((1..=max_per_group as u32).contains(&cnt));
            gpu_by_slot.entry(slot).or_default().push(cnt);
        }
        assert_eq!(gpu_by_slot, cpu_by_slot);

        // Every active route must appear exactly once with matching (tok, slot).
        let mut seen_routes: HashSet<u32> = HashSet::with_capacity(cpu_routes.len());
        let expected_by_route: HashMap<u32, (u32, u32)> = cpu_routes
            .iter()
            .map(|&(tok, rt, slot)| (rt, (tok, slot)))
            .collect();
        for g in 0..cpu_ng {
            let slot = gpu_ge[g];
            let cnt = gpu_gc[g] as usize;
            for q in 0..cnt {
                let idx = g * max_per_group + q;
                let tok = gpu_gt[idx];
                let rt = gpu_gr[idx];
                assert!(seen_routes.insert(rt), "duplicate route {rt}");
                assert_eq!(tok, rt / topk as u32);
                assert_eq!(expected_by_route.get(&rt), Some(&(tok, slot)));
            }
            for q in cnt..max_per_group {
                let idx = g * max_per_group + q;
                assert_eq!(gpu_gt[idx], 0);
                assert_eq!(gpu_gr[idx], 0);
            }
        }
        assert_eq!(seen_routes.len(), cpu_routes.len());
    }

    #[test]
    fn gpu_pack_routes_grouped_matches_cpu_across_shapes_and_masks() {
        let device = device();
        let queue = device.new_command_queue().unwrap();
        let kernels = DeepSeekKernels::new(&device).unwrap();

        let e = 384usize;
        let topk = 6usize;
        let mut seed = 0x5EED_43A0_1234_5678u64;

        // Mask 1: partial split (256 resident, 128 staged).
        let mut res_partial = vec![ABSENT_SLOT; e];
        let mut stg_partial = vec![ABSENT_SLOT; e];
        let mut r_slot = 0u32;
        let mut s_slot = 0u32;
        for id in 0..e {
            if id % 3 != 0 {
                res_partial[id] = r_slot;
                r_slot += 1;
            } else {
                stg_partial[id] = s_slot;
                s_slot += 1;
            }
        }
        // Mask 2: all resident (0 staged).
        let res_all: Vec<u32> = (0..e as u32).collect();
        let stg_none = vec![ABSENT_SLOT; e];
        // Mask 3: all staged (0 resident).
        let res_none = vec![ABSENT_SLOT; e];
        let stg_all: Vec<u32> = (0..e as u32).collect();

        for &t in &[1usize, 64, 512, 4096] {
            let gate_idx = fill_random_routes(t, topk, e, &mut seed);
            for &(max_per_group, gx_gu, gx_dn) in &[(32usize, 64u32, 128u32), (8usize, 64u32, 512u32)]
            {
                for (res_mask, stg_mask) in [
                    (&res_partial, &stg_partial),
                    (&res_all, &stg_none),
                    (&res_none, &stg_all),
                ] {
                    verify_gpu_pack_against_cpu(
                        &device,
                        &queue,
                        &kernels,
                        &gate_idx,
                        res_mask,
                        topk,
                        max_per_group,
                        gx_gu,
                        gx_dn,
                    );
                    verify_gpu_pack_against_cpu(
                        &device,
                        &queue,
                        &kernels,
                        &gate_idx,
                        stg_mask,
                        topk,
                        max_per_group,
                        gx_gu,
                        gx_dn,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_indirect_matches_direct(
        device: &Device,
        queue: &CommandQueue,
        kernels: &DeepSeekKernels,
        t: usize,
        inter: usize,
        d: usize,
        e_total: usize,
        topk: usize,
        use_grouped32: bool,
        force_non_nax: bool,
        packed_scales: bool,
        res_mask: &[u32],
        stg_mask: &[u32],
        seed: &mut u64,
    ) {
        let r = t * topk;
        let swiglu_limit = 7.0f32;
        let max_per_group = if use_grouped32 { 32usize } else { 8usize };
        let max_groups = ((r / max_per_group) + e_total).min(r).max(1);

        let res_slots_count = res_mask
            .iter()
            .filter(|&&s| s != ABSENT_SLOT)
            .map(|&s| s as usize + 1)
            .max()
            .unwrap_or(1);
        let stg_slots_count = stg_mask
            .iter()
            .filter(|&&s| s != ABSENT_SLOT)
            .map(|&s| s as usize + 1)
            .max()
            .unwrap_or(1);

        let x_vals = fill_random_f32(t * d, 0.5, seed);
        let gate_w_vals = fill_random_f32(r, 0.4, seed);
        let gate_idx = fill_random_routes(t, topk, e_total, seed);

        let (rw1_w, rw1_s_raw) = random_mxfp4_weights(res_slots_count, inter, d, seed);
        let (rw3_w, rw3_s_raw) = random_mxfp4_weights(res_slots_count, inter, d, seed);
        let (rw2_w, rw2_s_raw) = random_mxfp4_weights(res_slots_count, d, inter, seed);
        let (sw1_w, sw1_s_raw) = random_mxfp4_weights(stg_slots_count, inter, d, seed);
        let (sw3_w, sw3_s_raw) = random_mxfp4_weights(stg_slots_count, inter, d, seed);
        let (sw2_w, sw2_s_raw) = random_mxfp4_weights(stg_slots_count, d, inter, seed);

        let maybe_pack = |raw: &[u8], rows: usize, k: usize| -> Vec<u8> {
            if packed_scales {
                pack_e8m0_rows(raw, rows, k / 32).expect("pack e8m0 rows")
            } else {
                raw.to_vec()
            }
        };
        let rw1_s = maybe_pack(&rw1_s_raw, res_slots_count * inter, d);
        let rw3_s = maybe_pack(&rw3_s_raw, res_slots_count * inter, d);
        let rw2_s = maybe_pack(&rw2_s_raw, res_slots_count * d, inter);
        let sw1_s = maybe_pack(&sw1_s_raw, stg_slots_count * inter, d);
        let sw3_s = maybe_pack(&sw3_s_raw, stg_slots_count * inter, d);
        let sw2_s = maybe_pack(&sw2_s_raw, stg_slots_count * d, inter);

        let x_buf = upload_bf16(device, &x_vals);
        let gate_w_buf = upload_f32(device, &gate_w_vals);
        let gate_idx_buf = upload_u32(device, &gate_idx);
        let res_map_buf = upload_u32(device, res_mask);
        let stg_map_buf = upload_u32(device, stg_mask);

        let rw1_w_buf = upload_u32(device, &rw1_w);
        let rw1_s_buf = upload_bytes(device, &rw1_s);
        let rw3_w_buf = upload_u32(device, &rw3_w);
        let rw3_s_buf = upload_bytes(device, &rw3_s);
        let rw2_w_buf = upload_u32(device, &rw2_w);
        let rw2_s_buf = upload_bytes(device, &rw2_s);

        let sw1_w_buf = upload_u32(device, &sw1_w);
        let sw1_s_buf = upload_bytes(device, &sw1_s);
        let sw3_w_buf = upload_u32(device, &sw3_w);
        let sw3_s_buf = upload_bytes(device, &sw3_s);
        let sw2_w_buf = upload_u32(device, &sw2_w);
        let sw2_s_buf = upload_bytes(device, &sw2_s);

        // --- Reference: CPU-packed direct dispatch ---
        let ref_gate_up = device.new_buffer(r * inter * 2).unwrap();
        let ref_down = device.new_buffer(r * d * 4).unwrap();
        let run_cpu_bank = |mask: &[u32],
                                e_cap: u32,
                                w1_w: &Buffer,
                                w1_s: &Buffer,
                                w3_w: &Buffer,
                                w3_s: &Buffer,
                                w2_w: &Buffer,
                                w2_s: &Buffer| {
            let mut routes: Vec<(u32, u32, u32)> = Vec::new();
            for (rt, &exp) in gate_idx.iter().enumerate() {
                let slot = mask[exp as usize];
                if slot != ABSENT_SLOT {
                    routes.push(((rt / topk) as u32, rt as u32, slot));
                }
            }
            if routes.is_empty() {
                return;
            }
            let (ng, ge, gc, gt, gr) = if use_grouped32 {
                pack_routes_into_groups32(&routes)
            } else {
                pack_routes_into_groups(&routes)
            };
            let ge_buf = upload_u32(device, &ge);
            let gc_buf = upload_u32(device, &gc);
            let gt_buf = upload_u32(device, &gt);
            let gr_buf = upload_u32(device, &gr);
            run_gpu(queue, |enc| {
                if use_grouped32 {
                    let ok = if packed_scales {
                        kernels.mxfp4_expert_gate_up_swiglu_grouped32_ps3(
                            enc, &x_buf, w1_w, w1_s, w3_w, w3_s, &ge_buf, &gc_buf, &gt_buf,
                            &gr_buf, &gate_w_buf, &ref_gate_up, t as u32, inter as u32, d as u32,
                            e_cap, ng as u32, swiglu_limit,
                        )
                    } else {
                        kernels.mxfp4_expert_gate_up_swiglu_grouped32(
                            enc, &x_buf, w1_w, w1_s, w3_w, w3_s, &ge_buf, &gc_buf, &gt_buf,
                            &gr_buf, &gate_w_buf, &ref_gate_up, t as u32, inter as u32, d as u32,
                            e_cap, ng as u32, swiglu_limit,
                        )
                    };
                    assert!(ok, "grouped32 NAX gate_up must be active");
                    enc.memory_barrier_buffers();
                    let ok2 = if packed_scales {
                        kernels.mxfp4_expert_down_weighted_grouped32_ps3(
                            enc, &ref_gate_up, w2_w, w2_s, &ge_buf, &gc_buf, &gr_buf, &ref_down,
                            d as u32, inter as u32, e_cap, ng as u32,
                        )
                    } else {
                        kernels.mxfp4_expert_down_weighted_grouped32(
                            enc, &ref_gate_up, w2_w, w2_s, &ge_buf, &gc_buf, &gr_buf, &ref_down,
                            d as u32, inter as u32, e_cap, ng as u32,
                        )
                    };
                    assert!(ok2, "grouped32 NAX down must be active");
                } else {
                    if packed_scales {
                        kernels.mxfp4_expert_gate_up_swiglu_grouped_ps3(
                            enc, &x_buf, w1_w, w1_s, w3_w, w3_s, &ge_buf, &gc_buf, &gt_buf,
                            &gr_buf, &gate_w_buf, &ref_gate_up, t as u32, inter as u32, d as u32,
                            e_cap, ng as u32, swiglu_limit,
                        );
                    } else {
                        kernels.mxfp4_expert_gate_up_swiglu_grouped(
                            enc, &x_buf, w1_w, w1_s, w3_w, w3_s, &ge_buf, &gc_buf, &gt_buf,
                            &gr_buf, &gate_w_buf, &ref_gate_up, t as u32, inter as u32, d as u32,
                            e_cap, ng as u32, swiglu_limit,
                        );
                    }
                    enc.memory_barrier_buffers();
                    if packed_scales {
                        kernels.mxfp4_expert_down_weighted_grouped_ps3(
                            enc, &ref_gate_up, w2_w, w2_s, &ge_buf, &gc_buf, &gr_buf, &ref_down,
                            d as u32, inter as u32, e_cap, ng as u32,
                        );
                    } else {
                        kernels.mxfp4_expert_down_weighted_grouped(
                            enc, &ref_gate_up, w2_w, w2_s, &ge_buf, &gc_buf, &gr_buf, &ref_down,
                            d as u32, inter as u32, e_cap, ng as u32,
                        );
                    }
                }
            });
        };
        run_cpu_bank(
            res_mask,
            res_slots_count as u32,
            &rw1_w_buf,
            &rw1_s_buf,
            &rw3_w_buf,
            &rw3_s_buf,
            &rw2_w_buf,
            &rw2_s_buf,
        );
        run_cpu_bank(
            stg_mask,
            stg_slots_count as u32,
            &sw1_w_buf,
            &sw1_s_buf,
            &sw3_w_buf,
            &sw3_s_buf,
            &sw2_w_buf,
            &sw2_s_buf,
        );

        // --- Candidate: single CB with GPU route packing + indirect grouped MoE ---
        let gpu_gate_up = device.new_buffer(r * inter * 2).unwrap();
        let gpu_down = device.new_buffer(r * d * 4).unwrap();
        let grp_expert_buf = device.new_buffer(max_groups * 4).unwrap();
        let grp_count_buf = device.new_buffer(max_groups * 4).unwrap();
        let grp_tokens_buf = device.new_buffer(max_groups * max_per_group * 4).unwrap();
        let grp_routes_buf = device.new_buffer(max_groups * max_per_group * 4).unwrap();
        let indirect_gu = device.new_buffer(16).unwrap();
        let indirect_dn = device.new_buffer(16).unwrap();

        let (mpg_u32, gx_gu, gx_dn) = if force_non_nax {
            (8u32, (inter as u32).div_ceil(32), (d as u32).div_ceil(8))
        } else {
            kernels.grouped_indirect_grid_dims(use_grouped32, t as u32, inter as u32, d as u32)
        };
        assert_eq!(mpg_u32 as usize, max_per_group);

        run_gpu(queue, |enc| {
            for (slot_map_buf, e_cap, w1_w, w1_s, w3_w, w3_s, w2_w, w2_s) in [
                (
                    &res_map_buf,
                    res_slots_count as u32,
                    &rw1_w_buf,
                    &rw1_s_buf,
                    &rw3_w_buf,
                    &rw3_s_buf,
                    &rw2_w_buf,
                    &rw2_s_buf,
                ),
                (
                    &stg_map_buf,
                    stg_slots_count as u32,
                    &sw1_w_buf,
                    &sw1_s_buf,
                    &sw3_w_buf,
                    &sw3_s_buf,
                    &sw2_w_buf,
                    &sw2_s_buf,
                ),
            ] {
                kernels.v41_pack_routes_grouped(
                    enc,
                    &gate_idx_buf,
                    slot_map_buf,
                    &grp_expert_buf,
                    &grp_count_buf,
                    &grp_tokens_buf,
                    &grp_routes_buf,
                    &indirect_gu,
                    &indirect_dn,
                    r as u32,
                    topk as u32,
                    e_total as u32,
                    mpg_u32,
                    gx_gu,
                    gx_dn,
                    max_groups as u32,
                );
                enc.memory_barrier_buffers();
                if use_grouped32 {
                    let ok = kernels.mxfp4_expert_gate_up_swiglu_grouped32_indirect(
                        enc,
                        &x_buf,
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_tokens_buf,
                        &grp_routes_buf,
                        &gate_w_buf,
                        &gpu_gate_up,
                        &indirect_gu,
                        0,
                        t as u32,
                        inter as u32,
                        d as u32,
                        e_cap,
                        max_groups as u32,
                        swiglu_limit,
                        packed_scales,
                    );
                    assert!(ok);
                    enc.memory_barrier_buffers();
                    let ok2 = kernels.mxfp4_expert_down_weighted_grouped32_indirect(
                        enc,
                        &gpu_gate_up,
                        w2_w,
                        w2_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_routes_buf,
                        &gpu_down,
                        &indirect_dn,
                        0,
                        d as u32,
                        inter as u32,
                        e_cap,
                        max_groups as u32,
                        packed_scales,
                    );
                    assert!(ok2);
                } else if force_non_nax {
                    kernels.mxfp4_expert_gate_up_swiglu_grouped_non_nax_indirect(
                        enc,
                        &x_buf,
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_tokens_buf,
                        &grp_routes_buf,
                        &gate_w_buf,
                        &gpu_gate_up,
                        &indirect_gu,
                        0,
                        t as u32,
                        inter as u32,
                        d as u32,
                        e_cap,
                        swiglu_limit,
                        packed_scales,
                    );
                    enc.memory_barrier_buffers();
                    kernels.mxfp4_expert_down_weighted_grouped_non_nax_indirect(
                        enc,
                        &gpu_gate_up,
                        w2_w,
                        w2_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_routes_buf,
                        &gpu_down,
                        &indirect_dn,
                        0,
                        d as u32,
                        inter as u32,
                        e_cap,
                        max_groups as u32,
                        packed_scales,
                    );
                } else {
                    kernels.mxfp4_expert_gate_up_swiglu_grouped_indirect(
                        enc,
                        &x_buf,
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_tokens_buf,
                        &grp_routes_buf,
                        &gate_w_buf,
                        &gpu_gate_up,
                        &indirect_gu,
                        0,
                        t as u32,
                        inter as u32,
                        d as u32,
                        e_cap,
                        max_groups as u32,
                        swiglu_limit,
                        packed_scales,
                    );
                    enc.memory_barrier_buffers();
                    kernels.mxfp4_expert_down_weighted_grouped_indirect(
                        enc,
                        &gpu_gate_up,
                        w2_w,
                        w2_s,
                        &grp_expert_buf,
                        &grp_count_buf,
                        &grp_routes_buf,
                        &gpu_down,
                        &indirect_dn,
                        0,
                        d as u32,
                        inter as u32,
                        e_cap,
                        max_groups as u32,
                        packed_scales,
                    );
                }
                enc.memory_barrier_buffers();
            }
        });

        let ref_out = read_f32(&ref_down, r * d);
        let gpu_out = read_f32(&gpu_down, r * d);
        let mut max_abs_diff = 0.0f32;
        for (i, (&a, &b)) in ref_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!(
                a.is_finite() && b.is_finite(),
                "non-finite output at {i}: ref={a}, gpu={b}"
            );
            let diff = (a - b).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
        assert!(
            max_abs_diff <= 1e-3,
            "GPU indirect vs CPU direct mismatch: max_abs_diff={max_abs_diff} \
             (use_grouped32={use_grouped32}, force_non_nax={force_non_nax}, packed={packed_scales})"
        );
    }

    #[test]
    fn gpu_indirect_grouped_moe_matches_cpu_packed_direct_nax_and_non_nax() {
        let device = device();
        let queue = device.new_command_queue().unwrap();
        let kernels = DeepSeekKernels::new(&device).unwrap();

        let e_total = 32usize;
        let topk = 6usize;
        let inter = 256usize;
        let d = 256usize;
        let mut seed = 0xBEEF_43A0_CAFE_BABEu64;

        let mut res_partial = vec![ABSENT_SLOT; e_total];
        let mut stg_partial = vec![ABSENT_SLOT; e_total];
        let mut rs = 0u32;
        let mut ss = 0u32;
        for id in 0..e_total {
            if id % 2 == 0 {
                res_partial[id] = rs;
                rs += 1;
            } else {
                stg_partial[id] = ss;
                ss += 1;
            }
        }
        let res_all: Vec<u32> = (0..e_total as u32).collect();
        let stg_none = vec![ABSENT_SLOT; e_total];
        let res_none = vec![ABSENT_SLOT; e_total];
        let stg_all: Vec<u32> = (0..e_total as u32).collect();

        // 1. NAX grouped32 indirect vs direct (unpacked + ps3, partial + all-res + all-stg).
        if kernels.has_nax() {
            for &packed in &[false, true] {
                for (rm, sm) in [
                    (&res_partial, &stg_partial),
                    (&res_all, &stg_none),
                    (&res_none, &stg_all),
                ] {
                    assert_indirect_matches_direct(
                        &device,
                        &queue,
                        &kernels,
                        64,
                        inter,
                        d,
                        e_total,
                        topk,
                        true,
                        false,
                        packed,
                        rm,
                        sm,
                        &mut seed,
                    );
                }
            }
        }

        // 2. Default grouped8 indirect vs direct (NAX grouped8 when available, non-NAX otherwise).
        for &packed in &[false, true] {
            for (rm, sm) in [
                (&res_partial, &stg_partial),
                (&res_all, &stg_none),
                (&res_none, &stg_all),
            ] {
                assert_indirect_matches_direct(
                    &device,
                    &queue,
                    &kernels,
                    17,
                    inter,
                    d,
                    e_total,
                    topk,
                    false,
                    false,
                    packed,
                    rm,
                    sm,
                    &mut seed,
                );
            }
        }

        // 3. Explicit non-NAX grouped8 indirect vs direct (also tests t == 1 and non-NAX shapes).
        for &packed in &[false, true] {
            assert_indirect_matches_direct(
                &device,
                &queue,
                &kernels,
                17,
                inter,
                d,
                e_total,
                topk,
                false,
                true,
                packed,
                &res_partial,
                &stg_partial,
                &mut seed,
            );
            assert_indirect_matches_direct(
                &device,
                &queue,
                &kernels,
                1,
                inter,
                d,
                e_total,
                topk,
                false,
                true,
                packed,
                &res_partial,
                &stg_partial,
                &mut seed,
            );
        }
    }
}
