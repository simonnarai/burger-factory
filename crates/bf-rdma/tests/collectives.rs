use std::net::TcpListener;
use std::sync::Arc;

use bf_rdma::rdma::{
    RDMA_FRAME_MAX_BYTES, RDMA_MAX_PIPELINE_DEPTH, RDMA_PIPELINE_DEPTH, STRIPE_THRESHOLD_BYTES,
    WrDirection, decode_wr_id, encode_wr_id, normalize_frame_max_bytes, normalize_pipeline_depth,
    pipeline_frame_at, pipeline_frame_count, plan_frames, plan_pipeline_frames, plan_rail_stripes,
    plan_rail_stripes_into,
};
use bf_rdma::reduce::{
    all_reduce_max_sum_exp, reduce_sum_f32_in_place_pair, sum_inplace_f32,
};
use bf_rdma::{
    CLUSTER_CAP_PROTOCOL_VERSION, ClusterCapabilities, ClusterConfig, CollectiveGroup,
    InProcessGroup, RdmaCommunicatorLease, RdmaError, TRANSPORT_TAG_INPROC, TRANSPORT_TAG_RDMA,
    TRANSPORT_TAG_TCP, TcpGroup, TransportKind, init_group, list_rdma_devices,
    negotiate_cluster_capabilities, rdma_available,
};
use half::bf16;

fn pick_ephemeral_localhost_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral localhost port");
    let addr = listener.local_addr().expect("local_addr").to_string();
    drop(listener);
    addr
}

fn make_bf16_tensor(len: usize, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        // Simple deterministic xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let f = ((x >> 40) as i32 - (1 << 23)) as f32 / (1 << 20) as f32;
        out.push(bf16::from_f32(f).to_bits());
    }
    out
}

fn make_f32_tensor(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let f = ((x >> 40) as i32 - (1 << 23)) as f32 / (1 << 19) as f32;
        out.push(f);
    }
    out
}

#[test]
fn inproc_all_reduce_bf16_and_f32_are_bit_identical_across_ranks() {
    let (g0, g1) = InProcessGroup::pair();
    assert_eq!(g0.rank(), 0);
    assert_eq!(g1.rank(), 1);
    assert_eq!(g0.world_size(), 2);
    assert_eq!(g0.backend_name(), "inproc");
    assert_eq!(g0.num_rails(), 1);

    // 1. Decode-sized tensor: T=6 * 5120 = 30,720 BF16 elements (60 KiB)
    let decode_n = 6 * 5120;
    let a_decode = make_bf16_tensor(decode_n, 101);
    let b_decode = make_bf16_tensor(decode_n, 202);
    let expected_decode: Vec<u16> = a_decode
        .iter()
        .zip(b_decode.iter())
        .map(|(&x, &y)| {
            bf16::from_f32(bf16::from_bits(x).to_f32() + bf16::from_bits(y).to_f32()).to_bits()
        })
        .collect();

    // 2. Edge values: zeros, signed zeros, negatives, extreme finite values, infinities
    let edge_a: Vec<u16> = [
        0.0f32,
        -0.0,
        -123.5,
        123.5,
        3.38e38,
        -3.38e38,
        1e-37,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]
    .iter()
    .map(|&v| bf16::from_f32(v).to_bits())
    .collect();
    let edge_b: Vec<u16> = [
        -0.0f32,
        0.0,
        123.5,
        -250.25,
        1.0e37,
        -1.0e37,
        -1e-37,
        42.0,
        -42.0,
    ]
    .iter()
    .map(|&v| bf16::from_f32(v).to_bits())
    .collect();

    // 3. Prefill-sized tensor: 4096 * 5120 = 20,971,520 BF16 elements (~40 MiB)
    let prefill_n = 4096 * 5120;
    let a_prefill = make_bf16_tensor(prefill_n, 303);
    let b_prefill = make_bf16_tensor(prefill_n, 404);

    // 4. FP32 tensor
    let f32_a = make_f32_tensor(16_384, 505);
    let f32_b = make_f32_tensor(16_384, 606);
    let expected_f32: Vec<f32> = f32_a
        .iter()
        .zip(f32_b.iter())
        .map(|(&x, &y)| x + y)
        .collect();

    let (res0, res1) = std::thread::scope(|s| {
        let mut d0 = a_decode.clone();
        let mut e0 = edge_a.clone();
        let mut p0 = a_prefill.clone();
        let mut f0 = f32_a.clone();

        let mut d1 = b_decode.clone();
        let mut e1 = edge_b.clone();
        let mut p1 = b_prefill.clone();
        let mut f1 = f32_b.clone();

        let h0 = s.spawn(move || {
            g0.all_reduce_sum_bf16(&mut d0).unwrap();
            g0.all_reduce_sum_bf16(&mut e0).unwrap();
            g0.all_reduce_sum_bf16(&mut p0).unwrap();
            g0.all_reduce_sum_f32(&mut f0).unwrap();
            (d0, e0, p0, f0)
        });
        let h1 = s.spawn(move || {
            g1.all_reduce_sum_bf16(&mut d1).unwrap();
            g1.all_reduce_sum_bf16(&mut e1).unwrap();
            g1.all_reduce_sum_bf16(&mut p1).unwrap();
            g1.all_reduce_sum_f32(&mut f1).unwrap();
            (d1, e1, p1, f1)
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });

    assert_eq!(res0.0, res1.0, "decode BF16 must be bit-identical across ranks");
    assert_eq!(res0.0, expected_decode);
    assert_eq!(res0.1, res1.1, "edge BF16 must be bit-identical across ranks");
    assert_eq!(res0.2, res1.2, "40 MiB prefill BF16 must be bit-identical across ranks");
    // Spot-check prefill values against exact FP32 accumulation
    for idx in [0, 1, 5119, 5120, prefill_n / 2, prefill_n - 1] {
        let want = bf16::from_f32(
            bf16::from_bits(a_prefill[idx]).to_f32() + bf16::from_bits(b_prefill[idx]).to_f32(),
        )
        .to_bits();
        assert_eq!(res0.2[idx], want);
    }
    // Compare FP32 raw bits for bit-identity
    let f0_bits: Vec<u32> = res0.3.iter().map(|v| v.to_bits()).collect();
    let f1_bits: Vec<u32> = res1.3.iter().map(|v| v.to_bits()).collect();
    let want_bits: Vec<u32> = expected_f32.iter().map(|v| v.to_bits()).collect();
    assert_eq!(f0_bits, f1_bits);
    assert_eq!(f0_bits, want_bits);
}

#[test]
fn inproc_all_gather_broadcast_and_max_reduce() {
    let groups = InProcessGroup::world(3);
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = groups
            .into_iter()
            .map(|g| {
                s.spawn(move || {
                    let r = g.rank();
                    g.barrier().unwrap();

                    // Broadcast bytes from root 1
                    let mut bcast = if r == 1 {
                        b"hello-world-bcast".to_vec()
                    } else {
                        vec![0u8; 17]
                    };
                    g.broadcast_bytes(&mut bcast, 1).unwrap();
                    assert_eq!(&bcast, b"hello-world-bcast");

                    // Broadcast u32 slice from root 2
                    let mut u32s = if r == 2 {
                        vec![10, 20, 30, 40]
                    } else {
                        vec![0u32; 4]
                    };
                    g.broadcast_u32_slice(&mut u32s, 2).unwrap();
                    assert_eq!(u32s, vec![10, 20, 30, 40]);

                    // Variable-length broadcast_vec / broadcast_struct_bytes from root 0
                    let cmd = if r == 0 {
                        b"{\"step\":42,\"tokens\":[1,2,3]}".to_vec()
                    } else {
                        Vec::new()
                    };
                    let got_cmd = g.broadcast_struct_bytes(cmd, 0).unwrap();
                    assert_eq!(&got_cmd, b"{\"step\":42,\"tokens\":[1,2,3]}");

                    // All-gather bytes
                    let send = vec![(r as u8) + 10; 8];
                    let mut gathered = vec![0u8; 8 * 3];
                    g.all_gather_bytes(&send, &mut gathered).unwrap();
                    assert_eq!(&gathered[0..8], &[10u8; 8]);
                    assert_eq!(&gathered[8..16], &[11u8; 8]);
                    assert_eq!(&gathered[16..24], &[12u8; 8]);

                    // All-reduce max f32
                    let mut max_v = vec![r as f32 - 1.5, 10.0 - (r as f32) * 3.0, -100.0 + r as f32];
                    g.all_reduce_max_f32(&mut max_v).unwrap();
                    assert_eq!(max_v, vec![0.5, 10.0, -98.0]);

                    // Distributed softmax helper: split logits [1.0, 2.5, -0.5, 4.0, 0.25, 3.0] across 3 ranks
                    let local_logits: &[f32] = match r {
                        0 => &[1.0, 2.5],
                        1 => &[-0.5, 4.0],
                        2 => &[0.25, 3.0],
                        _ => unreachable!(),
                    };
                    let lm = local_logits
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let ls: f32 = local_logits.iter().map(|&x| (x - lm).exp()).sum();
                    let (gm, gs) = all_reduce_max_sum_exp(&g, &[lm], &[ls]).unwrap();
                    (gm[0], gs[0])
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let all_logits = [1.0f32, 2.5, -0.5, 4.0, 0.25, 3.0];
    let ref_max = all_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let ref_sum: f32 = all_logits.iter().map(|&x| (x - ref_max).exp()).sum();

    for &(gm, gs) in &results {
        assert_eq!(gm.to_bits(), ref_max.to_bits());
        assert!((gs - ref_sum).abs() < 1e-5, "got {gs}, expected {ref_sum}");
    }
    assert_eq!(results[0].1.to_bits(), results[1].1.to_bits());
    assert_eq!(results[1].1.to_bits(), results[2].1.to_bits());
}

#[test]
fn tcp_two_rank_localhost_collectives_match_inproc_bit_for_bit() {
    let addr = pick_ephemeral_localhost_addr();

    let bf16_0 = make_bf16_tensor(6 * 5120, 777);
    let bf16_1 = make_bf16_tensor(6 * 5120, 888);
    let f32_0 = make_f32_tensor(8192, 999);
    let f32_1 = make_f32_tensor(8192, 1111);
    let max_0 = make_f32_tensor(4096, 1212);
    let max_1 = make_f32_tensor(4096, 1313);
    let gather_0: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    let gather_1: Vec<u8> = (0..1024).map(|i| ((i * 7 + 3) % 251) as u8).collect();

    // 4 MiB full-duplex payload (far exceeds OS TCP socket buffer size -> proves zero deadlock!)
    let big_len = 4 * 1024 * 1024;
    let big_0: Vec<u8> = (0..big_len).map(|i| ((i * 31 + 1) & 0xff) as u8).collect();
    let big_1: Vec<u8> = (0..big_len).map(|i| ((i * 17 + 9) & 0xff) as u8).collect();

    // Reference results via InProcessGroup
    let (ip0, ip1) = InProcessGroup::pair();
    let (ip_bf16, ip_f32, ip_max, ip_gather) = std::thread::scope(|s| {
        let mut a_bf = bf16_0.clone();
        let mut a_f32 = f32_0.clone();
        let mut a_max = max_0.clone();
        let mut a_gat = vec![0u8; gather_0.len() * 2];

        let mut b_bf = bf16_1.clone();
        let mut b_f32 = f32_1.clone();
        let mut b_max = max_1.clone();
        let mut b_gat = vec![0u8; gather_1.len() * 2];

        let g0_ref = &gather_0;
        let g1_ref = &gather_1;

        let h0 = s.spawn(move || {
            ip0.all_reduce_sum_bf16(&mut a_bf).unwrap();
            ip0.all_reduce_sum_f32(&mut a_f32).unwrap();
            ip0.all_reduce_max_f32(&mut a_max).unwrap();
            ip0.all_gather_bytes(g0_ref, &mut a_gat).unwrap();
            (a_bf, a_f32, a_max, a_gat)
        });
        let h1 = s.spawn(move || {
            ip1.all_reduce_sum_bf16(&mut b_bf).unwrap();
            ip1.all_reduce_sum_f32(&mut b_f32).unwrap();
            ip1.all_reduce_max_f32(&mut b_max).unwrap();
            ip1.all_gather_bytes(g1_ref, &mut b_gat).unwrap();
        });
        h1.join().unwrap();
        h0.join().unwrap()
    });

    // Live 2-rank TCP test over loopback
    let (tcp_res0, tcp_res1) = std::thread::scope(|s| {
        let cfg0 = ClusterConfig {
            rank: 0,
            world_size: 2,
            coordinator_addr: addr.clone(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Tcp,
            connect_timeout_secs: 10,
        };
        let cfg1 = ClusterConfig {
            rank: 1,
            ..cfg0.clone()
        };

        let mut t_bf0 = bf16_0.clone();
        let mut t_f32_0 = f32_0.clone();
        let mut t_max0 = max_0.clone();
        let g0_ref = &gather_0;
        let big0_ref = &big_0;
        let big1_ref_check = &big_1;

        let mut t_bf1 = bf16_1.clone();
        let mut t_f32_1 = f32_1.clone();
        let mut t_max1 = max_1.clone();
        let g1_ref = &gather_1;
        let big1_ref = &big_1;
        let big0_ref_check = &big_0;

        let h0 = s.spawn(move || {
            let g = TcpGroup::init(&cfg0).expect("tcp rank 0 init");
            assert_eq!(g.backend_name(), "tcp");
            assert_eq!(g.num_rails(), 1);
            g.barrier().unwrap();

            let mut bcast = b"tcp-broadcast-payload".to_vec();
            g.broadcast_bytes(&mut bcast, 0).unwrap();

            let bvec = g.broadcast_vec(b"StepCommand{decode=6}".to_vec(), 0).unwrap();
            assert_eq!(&bvec, b"StepCommand{decode=6}");

            let empty_vec = g.broadcast_vec(Vec::new(), 1).unwrap();
            assert!(empty_vec.is_empty());

            let mut u32s = vec![0xDEAD_BEEFu32, 0xCAFE_BABE, 12345];
            g.broadcast_u32_slice(&mut u32s, 0).unwrap();

            let mut gat = vec![0u8; g0_ref.len() * 2];
            g.all_gather_bytes(g0_ref, &mut gat).unwrap();

            g.all_reduce_sum_bf16(&mut t_bf0).unwrap();
            g.all_reduce_sum_f32(&mut t_f32_0).unwrap();
            g.all_reduce_max_f32(&mut t_max0).unwrap();

            let mut big_recv = vec![0u8; big0_ref.len()];
            g.exchange_peer_bytes(1, big0_ref, &mut big_recv).unwrap();
            assert_eq!(&big_recv, big1_ref_check);

            g.barrier().unwrap();
            (t_bf0, t_f32_0, t_max0, gat)
        });

        let h1 = s.spawn(move || {
            let g = TcpGroup::init(&cfg1).expect("tcp rank 1 init");
            assert_eq!(g.backend_name(), "tcp");
            assert_eq!(g.num_rails(), 1);
            g.barrier().unwrap();

            let mut bcast = vec![0u8; 21];
            g.broadcast_bytes(&mut bcast, 0).unwrap();
            assert_eq!(&bcast, b"tcp-broadcast-payload");

            let bvec = g.broadcast_vec(Vec::new(), 0).unwrap();
            assert_eq!(&bvec, b"StepCommand{decode=6}");

            let empty_vec = g.broadcast_vec(Vec::new(), 1).unwrap();
            assert!(empty_vec.is_empty());

            let mut u32s = vec![0u32; 3];
            g.broadcast_u32_slice(&mut u32s, 0).unwrap();
            assert_eq!(u32s, vec![0xDEAD_BEEFu32, 0xCAFE_BABE, 12345]);

            let mut gat = vec![0u8; g1_ref.len() * 2];
            g.all_gather_bytes(g1_ref, &mut gat).unwrap();

            g.all_reduce_sum_bf16(&mut t_bf1).unwrap();
            g.all_reduce_sum_f32(&mut t_f32_1).unwrap();
            g.all_reduce_max_f32(&mut t_max1).unwrap();

            let mut big_recv = vec![0u8; big1_ref.len()];
            g.exchange_peer_bytes(0, big1_ref, &mut big_recv).unwrap();
            assert_eq!(&big_recv, big0_ref_check);

            g.barrier().unwrap();
            (t_bf1, t_f32_1, t_max1, gat)
        });

        (h0.join().unwrap(), h1.join().unwrap())
    });

    assert_eq!(tcp_res0.0, tcp_res1.0);
    assert_eq!(tcp_res0.0, ip_bf16, "TCP BF16 AllReduce must match InProcess bit-for-bit");

    let tcp_f32_0_bits: Vec<u32> = tcp_res0.1.iter().map(|v| v.to_bits()).collect();
    let tcp_f32_1_bits: Vec<u32> = tcp_res1.1.iter().map(|v| v.to_bits()).collect();
    let ip_f32_bits: Vec<u32> = ip_f32.iter().map(|v| v.to_bits()).collect();
    assert_eq!(tcp_f32_0_bits, tcp_f32_1_bits);
    assert_eq!(tcp_f32_0_bits, ip_f32_bits);

    let tcp_max_0_bits: Vec<u32> = tcp_res0.2.iter().map(|v| v.to_bits()).collect();
    let tcp_max_1_bits: Vec<u32> = tcp_res1.2.iter().map(|v| v.to_bits()).collect();
    let ip_max_bits: Vec<u32> = ip_max.iter().map(|v| v.to_bits()).collect();
    assert_eq!(tcp_max_0_bits, tcp_max_1_bits);
    assert_eq!(tcp_max_0_bits, ip_max_bits);

    assert_eq!(tcp_res0.3, tcp_res1.3);
    assert_eq!(tcp_res0.3, ip_gather);
}

#[test]
fn tcp_three_rank_localhost_ring_collectives_are_bit_identical() {
    let addr = pick_ephemeral_localhost_addr();
    let inputs_bf16 = [
        make_bf16_tensor(4096, 1),
        make_bf16_tensor(4096, 2),
        make_bf16_tensor(4096, 3),
    ];

    // Reference 3-rank InProcessGroup
    let ip = InProcessGroup::world(3);
    let ip_ref: Vec<u16> = std::thread::scope(|s| {
        let handles: Vec<_> = ip
            .into_iter()
            .enumerate()
            .map(|(r, g)| {
                let mut v = inputs_bf16[r].clone();
                s.spawn(move || {
                    g.all_reduce_sum_bf16(&mut v).unwrap();
                    v
                })
            })
            .collect();
        handles.into_iter().next().unwrap().join().unwrap()
    });

    // Live 3-rank TcpGroup (full mesh + ring all_gather)
    let tcp_outs: Vec<Vec<u16>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..3)
            .map(|r| {
                let cfg = ClusterConfig {
                    rank: r,
                    world_size: 3,
                    coordinator_addr: addr.clone(),
                    rdma_devices: Vec::new(),
                    transport: TransportKind::Tcp,
                    connect_timeout_secs: 10,
                };
                let mut v = inputs_bf16[r].clone();
                s.spawn(move || {
                    let g = TcpGroup::init(&cfg).expect("tcp 3-rank init");
                    g.barrier().unwrap();
                    g.all_reduce_sum_bf16(&mut v).unwrap();
                    g.barrier().unwrap();
                    v
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(tcp_outs[0], ip_ref);
    assert_eq!(tcp_outs[1], ip_ref);
    assert_eq!(tcp_outs[2], ip_ref);
}

#[test]
fn tcp_auto_fallback_when_rdma_unavailable() {
    if rdma_available() {
        // Only assert explicit fallback path when RDMA is unavailable on this host.
        return;
    }

    // Explicit TransportKind::Rdma must return Err(RdmaError::Unavailable)
    let rdma_cfg = ClusterConfig {
        rank: 0,
        world_size: 2,
        coordinator_addr: pick_ephemeral_localhost_addr(),
        rdma_devices: Vec::new(),
        transport: TransportKind::Rdma,
        connect_timeout_secs: 5,
    };
    let err = init_group(&rdma_cfg).err().expect("expected Unavailable error");
    assert!(matches!(err, RdmaError::Unavailable), "unexpected error: {err:?}");

    // TransportKind::Auto must transparently fall back to TcpGroup
    let addr = pick_ephemeral_localhost_addr();
    let (g0, g1): (Arc<dyn CollectiveGroup>, Arc<dyn CollectiveGroup>) = std::thread::scope(|s| {
        let cfg0 = ClusterConfig {
            rank: 0,
            world_size: 2,
            coordinator_addr: addr.clone(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Auto,
            connect_timeout_secs: 10,
        };
        let cfg1 = ClusterConfig {
            rank: 1,
            ..cfg0.clone()
        };
        let h0 = s.spawn(move || init_group(&cfg0).expect("auto fallback rank 0"));
        let h1 = s.spawn(move || init_group(&cfg1).expect("auto fallback rank 1"));
        (h0.join().unwrap(), h1.join().unwrap())
    });

    assert_eq!(g0.backend_name(), "tcp");
    assert_eq!(g1.backend_name(), "tcp");
    assert_eq!(g0.num_rails(), 1);
    assert_eq!(g1.num_rails(), 1);

    std::thread::scope(|s| {
        let mut x0 = vec![1.25f32, -2.5, 3.0];
        let mut x1 = vec![0.75f32, 4.5, -1.0];
        let h0 = s.spawn(|| {
            g0.all_reduce_sum_f32(&mut x0).unwrap();
            x0
        });
        let h1 = s.spawn(|| {
            g1.all_reduce_sum_f32(&mut x1).unwrap();
            x1
        });
        assert_eq!(h0.join().unwrap(), vec![2.0, 2.0, 2.0]);
        assert_eq!(h1.join().unwrap(), vec![2.0, 2.0, 2.0]);
    });
}

#[test]
fn rdma_rail_striping_plan_covers_all_bytes_for_1_2_4_rails() {
    let test_sizes = [
        0usize,
        1,
        7,
        64,
        1024,
        STRIPE_THRESHOLD_BYTES - 1,
        STRIPE_THRESHOLD_BYTES,
        STRIPE_THRESHOLD_BYTES + 1,
        6 * 5120 * 2,     // 60 KiB decode AllReduce
        6 * 5120 * 2 + 3, // Odd decode size
        131_071,          // Prime-ish size
        RDMA_FRAME_MAX_BYTES,
        RDMA_FRAME_MAX_BYTES + 17,
        40 * 1024 * 1024, // 40 MiB prefill AllReduce
    ];

    for &num_rails in &[1usize, 2, 3, 4] {
        for &total_len in &test_sizes {
            let frames = plan_frames(total_len, RDMA_FRAME_MAX_BYTES);
            if total_len == 0 {
                assert!(frames.is_empty());
                assert!(plan_rail_stripes(0, num_rails).is_empty());
                continue;
            }

            let mut covered_total = 0usize;
            for (frame_off, frame_len) in frames {
                assert_eq!(frame_off, covered_total);
                assert!(frame_len > 0 && frame_len <= RDMA_FRAME_MAX_BYTES);

                let stripes = plan_rail_stripes(frame_len, num_rails);
                if frame_len < STRIPE_THRESHOLD_BYTES || num_rails == 1 {
                    assert_eq!(stripes.len(), 1);
                    assert_eq!(stripes[0].rail_idx, 0);
                    assert_eq!(stripes[0].offset, 0);
                    assert_eq!(stripes[0].len, frame_len);
                } else {
                    assert_eq!(stripes.len(), num_rails);
                    let mut cursor = 0usize;
                    for (idx, stripe) in stripes.iter().enumerate() {
                        assert_eq!(stripe.rail_idx, idx);
                        assert_eq!(stripe.offset, cursor);
                        assert!(stripe.len > 0);
                        // Interior boundaries must be 64-byte cache-line aligned
                        if idx + 1 < stripes.len() {
                            assert_eq!(stripe.len % 64, 0);
                        }
                        cursor += stripe.len;
                    }
                    assert_eq!(cursor, frame_len);
                }

                covered_total += frame_len;
            }
            assert_eq!(covered_total, total_len);
        }
    }
}

#[test]
fn rdma_availability_probe_is_safe_when_disabled() {
    let available = rdma_available();
    let devices = list_rdma_devices();
    if !available {
        // When unavailable, no device should report link_active == true.
        assert!(devices.iter().all(|d| !d.link_active));
    }
    #[cfg(not(target_os = "macos"))]
    {
        assert!(!available);
        assert!(devices.is_empty());
    }
}

#[test]
fn inproc_gather_to_rank0_bytes_and_f32_2_and_4_ranks() {
    for &world_size in &[2usize, 4usize] {
        let groups = InProcessGroup::world(world_size);
        let byte_chunk = 1024 + world_size * 17;
        let f32_chunk = 513;

        let byte_inputs: Vec<Vec<u8>> = (0..world_size)
            .map(|r| {
                (0..byte_chunk)
                    .map(|i| ((i * (r + 3) + r * 31 + 7) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let f32_inputs: Vec<Vec<f32>> = (0..world_size)
            .map(|r| make_f32_tensor(f32_chunk, (r as u64 + 1) * 1009))
            .collect();

        let (rank0_bytes, rank0_f32) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(world_size);
            for g in groups {
                let r = g.rank();
                let b_in = byte_inputs[r].clone();
                let f_in = f32_inputs[r].clone();
                handles.push(s.spawn(move || {
                    if r == 0 {
                        // Rank 0 passing None must fail cleanly before collective traffic.
                        let err = g
                            .gather_to_rank0_bytes(&b_in, None)
                            .expect_err("rank 0 without recv must fail");
                        assert!(matches!(err, RdmaError::ShapeMismatch(_)));

                        let mut recv_b = vec![0xAAu8; byte_chunk * world_size];
                        g.gather_to_rank0_bytes(&b_in, Some(&mut recv_b)).unwrap();

                        let mut recv_f = vec![-999.0f32; f32_chunk * world_size];
                        g.gather_to_rank0_f32(&f_in, Some(&mut recv_f)).unwrap();
                        Some((recv_b, recv_f))
                    } else {
                        // Worker passing None or a sentinel slice must never mutate its buffer.
                        if r == 1 {
                            let mut sentinel_b = vec![0x5Au8; byte_chunk * world_size];
                            g.gather_to_rank0_bytes(&b_in, Some(&mut sentinel_b))
                                .unwrap();
                            assert!(
                                sentinel_b.iter().all(|&b| b == 0x5A),
                                "worker recv buffer must never be mutated"
                            );
                        } else {
                            g.gather_to_rank0_bytes(&b_in, None).unwrap();
                        }

                        let mut sentinel_f = vec![123.456f32; f32_chunk];
                        let orig_bits: Vec<u32> = sentinel_f.iter().map(|v| v.to_bits()).collect();
                        g.gather_to_rank0_f32(&f_in, Some(&mut sentinel_f)).unwrap();
                        let after_bits: Vec<u32> =
                            sentinel_f.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(orig_bits, after_bits, "worker f32 buffer must not mutate");
                        None
                    }
                }));
            }

            let mut out = None;
            for h in handles {
                if let Some(v) = h.join().unwrap() {
                    out = Some(v);
                }
            }
            out.expect("rank 0 result")
        });

        for r in 0..world_size {
            assert_eq!(
                &rank0_bytes[r * byte_chunk..(r + 1) * byte_chunk],
                byte_inputs[r].as_slice(),
                "world_size={world_size} rank {r} byte slice mismatch"
            );
            let got_bits: Vec<u32> = rank0_f32[r * f32_chunk..(r + 1) * f32_chunk]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want_bits: Vec<u32> = f32_inputs[r].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, want_bits,
                "world_size={world_size} rank {r} f32 slice mismatch"
            );
        }
    }
}

#[test]
fn tcp_gather_to_rank0_bytes_and_f32_2_and_4_ranks() {
    for &world_size in &[2usize, 4usize] {
        let addr = pick_ephemeral_localhost_addr();
        // Use a sizable payload (> 64 KiB) to exercise multi-packet TCP streaming too.
        let byte_chunk = 80 * 1024 + 13;
        let f32_chunk = 16_384; // 64 KiB per rank (similar to LM-head vocab shard)

        let byte_inputs: Vec<Vec<u8>> = (0..world_size)
            .map(|r| {
                (0..byte_chunk)
                    .map(|i| ((i * (r + 5) + r * 19 + 11) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let f32_inputs: Vec<Vec<f32>> = (0..world_size)
            .map(|r| make_f32_tensor(f32_chunk, (r as u64 + 1) * 4099))
            .collect();

        let (rank0_bytes, rank0_f32) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(world_size);
            for r in 0..world_size {
                let cfg = ClusterConfig {
                    rank: r,
                    world_size,
                    coordinator_addr: addr.clone(),
                    rdma_devices: Vec::new(),
                    transport: TransportKind::Tcp,
                    connect_timeout_secs: 10,
                };
                let b_in = byte_inputs[r].clone();
                let f_in = f32_inputs[r].clone();
                handles.push(s.spawn(move || {
                    let g = TcpGroup::init(&cfg).expect("tcp gather init");
                    if r == 0 {
                        let mut recv_b = vec![0xEEu8; byte_chunk * world_size];
                        g.gather_to_rank0_bytes(&b_in, Some(&mut recv_b)).unwrap();

                        let mut recv_f = vec![0.0f32; f32_chunk * world_size];
                        g.gather_to_rank0_f32(&f_in, Some(&mut recv_f)).unwrap();
                        g.barrier().unwrap();
                        Some((recv_b, recv_f))
                    } else {
                        let mut sentinel = vec![0x3Cu8; 64];
                        g.gather_to_rank0_bytes(&b_in, Some(&mut sentinel)).unwrap();
                        assert!(sentinel.iter().all(|&b| b == 0x3C));

                        g.gather_to_rank0_f32(&f_in, None).unwrap();
                        g.barrier().unwrap();
                        None
                    }
                }));
            }

            let mut out = None;
            for h in handles {
                if let Some(v) = h.join().unwrap() {
                    out = Some(v);
                }
            }
            out.expect("rank 0 tcp result")
        });

        for r in 0..world_size {
            assert_eq!(
                &rank0_bytes[r * byte_chunk..(r + 1) * byte_chunk],
                byte_inputs[r].as_slice(),
                "tcp world_size={world_size} rank {r} byte slice mismatch"
            );
            let got_bits: Vec<u32> = rank0_f32[r * f32_chunk..(r + 1) * f32_chunk]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want_bits: Vec<u32> = f32_inputs[r].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, want_bits,
                "tcp world_size={world_size} rank {r} f32 slice mismatch"
            );
        }
    }
}

#[test]
fn rdma_communicator_lease_enforces_mutual_exclusion_and_releases_on_drop() {
    let dir = std::env::temp_dir().join(format!(
        "bf-rdma-int-lease-{}",
        std::process::id()
    ));
    let lock_path = dir.join("rdma-communicator.lock");

    let lease_a =
        RdmaCommunicatorLease::acquire_at(&lock_path, "rank0").expect("initial lease acquire");
    assert_eq!(lease_a.metadata().pid, std::process::id());
    assert_eq!(lease_a.metadata().role, "rank0");

    let busy = RdmaCommunicatorLease::acquire_at(&lock_path, "rank1")
        .err()
        .expect("concurrent lease acquire must return CommunicatorBusy");
    match busy {
        RdmaError::CommunicatorBusy { owner, path } => {
            assert_eq!(path, lock_path);
            assert!(
                owner.contains(&format!("pid={}", std::process::id())),
                "missing pid in owner diagnostics: {owner}"
            );
            assert!(
                owner.contains("role=rank0"),
                "missing role in owner diagnostics: {owner}"
            );
        }
        other => panic!("expected RdmaError::CommunicatorBusy, got {other:?}"),
    }

    drop(lease_a);

    let lease_b = RdmaCommunicatorLease::acquire_at(&lock_path, "rank1")
        .expect("re-acquire after drop must succeed");
    assert_eq!(lease_b.metadata().role, "rank1");
    drop(lease_b);

    let _ = std::fs::remove_dir_all(&dir);
}

fn base_caps(world_size: u32, transport_kind: u8) -> ClusterCapabilities {
    ClusterCapabilities {
        protocol_version: CLUSTER_CAP_PROTOCOL_VERSION,
        world_size,
        transport_kind,
        fast_sync: true,
        ced_prefill: true,
        bos_sink_guard: true,
        num_layers: 40,
        hidden_size: 5120,
        vocab_size: 129_280,
    }
}

#[test]
fn negotiate_cluster_capabilities_exact_match_and_downgrade_vote() {
    // 1. Exact match on 2-rank TcpGroup
    let addr = pick_ephemeral_localhost_addr();
    let cap_tcp = base_caps(2, TRANSPORT_TAG_TCP);
    let (a0, a1) = std::thread::scope(|s| {
        let cfg0 = ClusterConfig {
            rank: 0,
            world_size: 2,
            coordinator_addr: addr.clone(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Tcp,
            connect_timeout_secs: 10,
        };
        let cfg1 = ClusterConfig {
            rank: 1,
            ..cfg0.clone()
        };
        let h0 = s.spawn(move || {
            let g = TcpGroup::init(&cfg0).unwrap();
            negotiate_cluster_capabilities(&g, &cap_tcp).unwrap()
        });
        let h1 = s.spawn(move || {
            let g = TcpGroup::init(&cfg1).unwrap();
            negotiate_cluster_capabilities(&g, &cap_tcp).unwrap()
        });
        (h0.join().unwrap(), h1.join().unwrap())
    });
    assert_eq!(a0, a1);
    assert_eq!(a0.agreed, cap_tcp);
    assert!(!a0.any_downgraded());

    // 2. Downgrade intersection vote: rank 0 fast_sync=true, rank 1 fast_sync=false => agreed false + downgraded
    let (g0, g1) = InProcessGroup::pair();
    let cap0 = base_caps(2, TRANSPORT_TAG_INPROC);
    let cap1 = ClusterCapabilities {
        fast_sync: false,
        ..cap0
    };
    let (d0, d1) = std::thread::scope(|s| {
        let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap());
        let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap());
        (h0.join().unwrap(), h1.join().unwrap())
    });
    assert_eq!(d0, d1);
    assert!(!d0.agreed.fast_sync);
    assert!(d0.agreed.ced_prefill);
    assert!(d0.agreed.bos_sink_guard);
    assert!(d0.fast_sync_downgraded);
    assert!(!d0.ced_prefill_downgraded);
    assert!(!d0.bos_sink_guard_downgraded);
    assert!(d0.any_downgraded());
}

#[test]
fn negotiate_cluster_capabilities_hard_rejects_mismatches() {
    // 1. Mismatched transport_kind (rank 0 RDMA vs rank 1 TCP)
    {
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = base_caps(2, TRANSPORT_TAG_RDMA);
        let cap1 = base_caps(2, TRANSPORT_TAG_TCP);
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap_err());
            let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        for err in [e0, e1] {
            match err {
                RdmaError::Protocol(msg) => assert!(
                    msg.contains("transport_kind"),
                    "expected transport_kind error, got: {msg}"
                ),
                other => panic!("expected RdmaError::Protocol, got {other:?}"),
            }
        }
    }

    // 2. Mismatched num_layers
    {
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = base_caps(2, TRANSPORT_TAG_INPROC);
        let cap1 = ClusterCapabilities {
            num_layers: 61,
            ..cap0
        };
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap_err());
            let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        for err in [e0, e1] {
            match err {
                RdmaError::Protocol(msg) => assert!(
                    msg.contains("num_layers"),
                    "expected num_layers error, got: {msg}"
                ),
                other => panic!("expected RdmaError::Protocol, got {other:?}"),
            }
        }
    }

    // 3. Mismatched hidden_size and vocab_size
    {
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = base_caps(2, TRANSPORT_TAG_INPROC);
        let cap1 = ClusterCapabilities {
            hidden_size: 4096,
            ..cap0
        };
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap_err());
            let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(e0, RdmaError::Protocol(ref m) if m.contains("hidden_size")));
        assert!(matches!(e1, RdmaError::Protocol(ref m) if m.contains("hidden_size")));
    }

    {
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = base_caps(2, TRANSPORT_TAG_INPROC);
        let cap1 = ClusterCapabilities {
            vocab_size: 131_072,
            ..cap0
        };
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap_err());
            let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(e0, RdmaError::Protocol(ref m) if m.contains("vocab_size")));
        assert!(matches!(e1, RdmaError::Protocol(ref m) if m.contains("vocab_size")));
    }

    // 4. Mismatched protocol_version
    {
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = base_caps(2, TRANSPORT_TAG_INPROC);
        let cap1 = ClusterCapabilities {
            protocol_version: CLUSTER_CAP_PROTOCOL_VERSION + 1,
            ..cap0
        };
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || negotiate_cluster_capabilities(&g0, &cap0).unwrap_err());
            let h1 = s.spawn(move || negotiate_cluster_capabilities(&g1, &cap1).unwrap_err());
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(e0, RdmaError::Protocol(ref m) if m.contains("protocol_version")));
        assert!(matches!(e1, RdmaError::Protocol(ref m) if m.contains("protocol_version")));
    }
}

#[test]
fn reduce_sum_f32_bit_exact_parity_all_lengths() {
    const LENGTHS: &[usize] = &[0, 1, 3, 4, 15, 16, 17, 63, 64, 1025, 20480];

    for &len in LENGTHS {
        let mut a = make_f32_tensor(len, 1000 + len as u64);
        let mut b = make_f32_tensor(len, 2000 + len as u64);
        // Inject IEEE-754 corner cases at the front and tail when len permits.
        if len >= 1 {
            a[0] = -0.0;
            b[0] = 0.0;
        }
        if len >= 3 {
            a[len - 1] = f32::INFINITY;
            b[len - 1] = -42.5;
        }

        let expected: Vec<u32> = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x + y).to_bits())
            .collect();

        let mut in_place = a.clone();
        sum_inplace_f32(&mut in_place, &b);
        let in_place_bits: Vec<u32> = in_place.iter().map(|v| v.to_bits()).collect();
        assert_eq!(in_place_bits, expected, "sum_inplace_f32 mismatch at len={len}");

        let mut rank0 = a.clone();
        reduce_sum_f32_in_place_pair(&mut rank0, &b, true);
        let mut rank1 = b.clone();
        reduce_sum_f32_in_place_pair(&mut rank1, &a, false);

        let r0_bits: Vec<u32> = rank0.iter().map(|v| v.to_bits()).collect();
        let r1_bits: Vec<u32> = rank1.iter().map(|v| v.to_bits()).collect();
        assert_eq!(r0_bits, expected, "rank0 pair reduce mismatch at len={len}");
        assert_eq!(r1_bits, expected, "rank1 pair reduce must match rank0 bit-for-bit at len={len}");
    }
}

#[test]
fn large_multi_chunk_f32_all_reduce_and_gather_over_inproc_and_tcp() {
    // 4,260,013 f32 elements = 17,040,052 bytes (> 16 MiB, spans > 4x 4 MiB RDMA pipeline slots,
    // with non-aligned tail to exercise scalar/tail and multi-chunk boundaries).
    let n = 4 * 1024 * 1024 + 65_709;
    assert!(n * std::mem::size_of::<f32>() > 16 * 1024 * 1024);

    let x0 = make_f32_tensor(n, 70_001);
    let x1 = make_f32_tensor(n, 70_002);

    // 1. InProcessGroup (> 16 MiB all_reduce_sum_f32 + gather_to_rank0_f32)
    let (ip0, ip1) = InProcessGroup::pair();
    let (ip_sum0, ip_sum1, ip_gathered) = std::thread::scope(|s| {
        let mut s0 = x0.clone();
        let mut s1 = x1.clone();
        let x0_ref = &x0;
        let x1_ref = &x1;

        let h0 = s.spawn(move || {
            ip0.all_reduce_sum_f32(&mut s0).unwrap();
            let mut gathered = vec![0.0f32; n * 2];
            ip0.gather_to_rank0_f32(x0_ref, Some(&mut gathered)).unwrap();
            (s0, gathered)
        });
        let h1 = s.spawn(move || {
            ip1.all_reduce_sum_f32(&mut s1).unwrap();
            ip1.gather_to_rank0_f32(x1_ref, None).unwrap();
            s1
        });
        let (sum0, gathered) = h0.join().unwrap();
        let sum1 = h1.join().unwrap();
        (sum0, sum1, gathered)
    });

    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&ip_sum0),
        bytemuck::cast_slice::<f32, u32>(&ip_sum1),
        "InProcess >16 MiB all_reduce_sum_f32 must be bit-identical across ranks"
    );
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&ip_gathered[..n]),
        bytemuck::cast_slice::<f32, u32>(&x0)
    );
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&ip_gathered[n..]),
        bytemuck::cast_slice::<f32, u32>(&x1)
    );

    // 2. TcpGroup loopback (> 16 MiB all_reduce_sum_f32 + gather_to_rank0_f32)
    let addr = pick_ephemeral_localhost_addr();
    let (tcp_sum0, tcp_sum1, tcp_gathered) = std::thread::scope(|s| {
        let cfg0 = ClusterConfig {
            rank: 0,
            world_size: 2,
            coordinator_addr: addr.clone(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Tcp,
            connect_timeout_secs: 15,
        };
        let cfg1 = ClusterConfig {
            rank: 1,
            ..cfg0.clone()
        };
        let mut s0 = x0.clone();
        let mut s1 = x1.clone();
        let x0_ref = &x0;
        let x1_ref = &x1;

        let h0 = s.spawn(move || {
            let g = TcpGroup::init(&cfg0).expect("tcp rank 0 init");
            g.all_reduce_sum_f32(&mut s0).unwrap();
            let mut gathered = vec![0.0f32; n * 2];
            g.gather_to_rank0_f32(x0_ref, Some(&mut gathered)).unwrap();
            g.barrier().unwrap();
            (s0, gathered)
        });
        let h1 = s.spawn(move || {
            let g = TcpGroup::init(&cfg1).expect("tcp rank 1 init");
            g.all_reduce_sum_f32(&mut s1).unwrap();
            g.gather_to_rank0_f32(x1_ref, None).unwrap();
            g.barrier().unwrap();
            s1
        });
        let (sum0, gathered) = h0.join().unwrap();
        let sum1 = h1.join().unwrap();
        (sum0, sum1, gathered)
    });

    let want_sum_bits: &[u32] = bytemuck::cast_slice(&ip_sum0);
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&tcp_sum0),
        want_sum_bits,
        "TCP rank 0 >16 MiB all_reduce_sum_f32 must match InProcess bit-for-bit"
    );
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&tcp_sum1),
        want_sum_bits,
        "TCP rank 1 >16 MiB all_reduce_sum_f32 must match InProcess bit-for-bit"
    );
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&tcp_gathered),
        bytemuck::cast_slice::<f32, u32>(&ip_gathered),
        "TCP >16 MiB gather_to_rank0_f32 must match InProcess bit-for-bit"
    );

    // Spot-check scalar arithmetic across start, 4 MiB / 16 MiB boundaries, and end.
    for idx in [0, 1, 15, 16, 17, 1_048_575, 1_048_576, 4_194_303, 4_194_304, n - 1] {
        assert_eq!(tcp_sum0[idx].to_bits(), (x0[idx] + x1[idx]).to_bits());
    }
}

#[test]
fn rdma_pipeline_window_chunking_and_wr_id_math() {
    // 1. wr_id encode/decode round-trip across boundary sequence numbers, directions, and slots.
    for &seq in &[1u64, 2, 42, 0xffff, 0x007f_ffff_ffff_ffff] {
        for &dir in &[WrDirection::Recv, WrDirection::Send] {
            for slot in 0..RDMA_MAX_PIPELINE_DEPTH {
                let wid = encode_wr_id(seq, dir, slot);
                assert_eq!(decode_wr_id(wid), (seq, dir, slot));
            }
        }
    }

    // 2. Config normalization bounds and page alignment.
    assert_eq!(normalize_frame_max_bytes(0), RDMA_FRAME_MAX_BYTES);
    assert_eq!(normalize_frame_max_bytes(1), 4096);
    assert_eq!(normalize_frame_max_bytes(4097), 8192);
    assert_eq!(normalize_frame_max_bytes(RDMA_FRAME_MAX_BYTES), RDMA_FRAME_MAX_BYTES);
    assert_eq!(normalize_frame_max_bytes(64 * 1024 * 1024), 16 * 1024 * 1024);

    assert_eq!(normalize_pipeline_depth(0), RDMA_PIPELINE_DEPTH);
    assert_eq!(normalize_pipeline_depth(1), 1);
    assert_eq!(normalize_pipeline_depth(4), 4);
    assert_eq!(normalize_pipeline_depth(99), RDMA_MAX_PIPELINE_DEPTH);

    // 3. Pipeline window chunking math across tiny, decode, multi-slot, and 80 MiB prefill sizes.
    let sizes = [
        0usize,
        1,
        26, // StepCommand small inline RPC
        46,
        256,
        STRIPE_THRESHOLD_BYTES - 1,
        STRIPE_THRESHOLD_BYTES,
        6 * 5120 * 2,                  // 60 KiB decode AllReduce
        RDMA_FRAME_MAX_BYTES,          // 4 MiB exact 1 slot
        RDMA_FRAME_MAX_BYTES + 17,     // 4 MiB + tail (< STRIPE_THRESHOLD_BYTES)
        4 * RDMA_FRAME_MAX_BYTES,      // 16 MiB exact full 4-slot window
        4 * RDMA_FRAME_MAX_BYTES + 1,  // 16 MiB + 1 byte (wraps to slot 0)
        80 * 1024 * 1024,              // 80 MiB prefill AllReduce (20 frames, 5x 4-slot wraps)
    ];

    let configs = [
        (RDMA_FRAME_MAX_BYTES, RDMA_FRAME_MAX_BYTES, RDMA_PIPELINE_DEPTH),
        (1024 * 1024, RDMA_FRAME_MAX_BYTES, RDMA_PIPELINE_DEPTH), // negotiated smaller frame inside 4 MiB slot
        (RDMA_FRAME_MAX_BYTES, RDMA_FRAME_MAX_BYTES, 1),
        (RDMA_FRAME_MAX_BYTES, RDMA_FRAME_MAX_BYTES, RDMA_MAX_PIPELINE_DEPTH),
    ];

    for &(frame_max, slot_stride, depth) in &configs {
        let mr_total_bytes = slot_stride * depth;
        for &total_len in &sizes {
            let count = pipeline_frame_count(total_len, frame_max);
            let planned = plan_pipeline_frames(total_len, frame_max, slot_stride, depth);
            assert_eq!(planned.len(), count);
            assert!(
                pipeline_frame_at(total_len, frame_max, slot_stride, depth, count).is_none()
            );

            if total_len == 0 {
                assert!(planned.is_empty());
                continue;
            }

            let mut covered = 0usize;
            for (idx, frame) in planned.iter().enumerate() {
                assert_eq!(frame.frame_idx, idx);
                assert_eq!(frame.slot_idx, idx % depth);
                assert_eq!(frame.payload_offset, covered);
                assert!(frame.len > 0 && frame.len <= frame_max);
                assert_eq!(frame.mr_slot_offset, frame.slot_idx * slot_stride);
                assert!(frame.mr_slot_offset + frame.len <= mr_total_bytes);

                // Verify O(1) lookup matches planned schedule.
                assert_eq!(
                    pipeline_frame_at(total_len, frame_max, slot_stride, depth, idx),
                    Some(*frame)
                );

                // Verify zero-alloc rail striping fits strictly inside the slot's MR slice.
                for &num_rails in &[1usize, 2, 4] {
                    let mut stripes = [bf_rdma::RailSlice::default(); 8];
                    let n_stripes = plan_rail_stripes_into(frame.len, num_rails, &mut stripes);
                    assert_eq!(&stripes[..n_stripes], plan_rail_stripes(frame.len, num_rails).as_slice());
                    let mut stripe_cursor = 0usize;
                    for s in &stripes[..n_stripes] {
                        assert_eq!(s.offset, stripe_cursor);
                        assert!(frame.mr_slot_offset + s.offset + s.len <= (frame.slot_idx + 1) * slot_stride);
                        stripe_cursor += s.len;
                    }
                    assert_eq!(stripe_cursor, frame.len);
                }

                covered += frame.len;
            }
            assert_eq!(covered, total_len);

            // Verify every sliding window of size `depth` uses disjoint MR slots with zero overlap.
            for win_start in 0..planned.len() {
                let win_end = (win_start + depth).min(planned.len());
                let mut seen_slots = 0u64;
                for frame in &planned[win_start..win_end] {
                    let bit = 1u64 << frame.slot_idx;
                    assert_eq!(
                        seen_slots & bit,
                        0,
                        "slot collision inside sliding window {win_start}..{win_end}"
                    );
                    seen_slots |= bit;
                }
            }
        }
    }

    // Invalid parameters must cleanly return None / empty.
    assert!(pipeline_frame_at(1024, 4096, 2048, 4, 0).is_none());
    assert!(plan_pipeline_frames(1024, 4096, 2048, 4).is_empty());
    assert!(plan_pipeline_frames(1024, 0, 4096, 4).is_empty());
    assert!(plan_pipeline_frames(1024, 4096, 4096, 0).is_empty());
}
