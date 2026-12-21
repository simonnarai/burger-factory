//! `bf` — Burger Factory CLI.
//!
//! Phase 0 subcommands:
//!   bf info
//!   bf bench-bw [--mib 512] [--iters 20] [--warmup 5]
//!   bf parity --ref <json> --actual <json>
//!   bf parity --ref-bin <f32.bin> --actual-bin <f32.bin> [--tol-max 1e-3] [--tol-rms 1e-4]
//!   bf mma-dump --a <bf16.bin> --b <bf16.bin> --out <f32.bin> -m M -n N -k K
//!   bf generate --model <dir> --prompt <text>
//!   bf serve --model <dir> [--port 8001]
//!   bf layer-parity --model <dir> --ref-dir <dir> --layer 0

mod coresident;
mod generate;
mod layer_parity;
mod rdma_bench;
mod residency;
mod serve;
mod shutdown;
mod telemetry;
mod transcribe;
mod worker;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bf_metal::{Buffer, CommandQueue, ComputePipeline, Device};
use clap::{Args, Parser, Subcommand};
use half::bf16;
use serde_json::{Value, json};

pub(crate) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BENCH_METAL: &str = include_str!("../../../metal/common/bench_bw.metal");

const MMA_TILE_M: usize = 32;
const MMA_TILE_N: usize = 32;
const MMA_THREADS: usize = 128;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    name = "bf",
    version,
    about = "Burger Factory CLI — Metal bandwidth, MMA parity, and model tooling"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Print Metal device information.
    Info,
    /// Run the Phase 0 streaming-read bandwidth and BF16 simdgroup MMA benchmarks.
    BenchBw(BenchBwArgs),
    /// Compare two flat FP32 tensors (JSON or raw little-endian f32 binaries).
    Parity(ParityArgs),
    /// Run bf16_mma_gemm on raw BF16 binary files and write the FP32 output.
    MmaDump(MmaDumpArgs),
    /// Generate text with DeepSeek-V4.1-Flash and stream tokens to stdout.
    Generate(generate::GenerateArgs),
    /// Serve the OpenAI/Anthropic/oMLX-compatible HTTP API.
    Serve(serve::ServeArgs),
    /// Transcribe audio locally with Nemotron-3.5-Transcribe on Metal.
    Transcribe(transcribe::TranscribeArgs),
    /// Run a distributed worker node (rank >= 1) for multi-node TP+EP inference.
    Worker(worker::WorkerArgs),
    /// Probe local RDMA devices and benchmark distributed collectives across ranks.
    RdmaBench(rdma_bench::RdmaBenchArgs),
    /// Compare a DeepSeek-V4.1 layer forward against MLX/oMLX reference dumps.
    LayerParity(layer_parity::LayerParityArgs),
}

#[derive(Args, Debug)]
struct BenchBwArgs {
    /// Buffer size in MiB for the streaming-read benchmark.
    #[arg(long, default_value_t = 512)]
    mib: usize,
    /// Number of timed iterations.
    #[arg(long, default_value_t = 20)]
    iters: usize,
    /// Number of warmup iterations.
    #[arg(long, default_value_t = 5)]
    warmup: usize,
}

#[derive(Args, Debug)]
struct ParityArgs {
    /// Reference tensor JSON (flat numeric array or object with "values"/"data").
    #[arg(long = "ref", value_name = "PATH.json")]
    ref_json: Option<PathBuf>,
    /// Actual tensor JSON.
    #[arg(long = "actual", value_name = "PATH.json")]
    actual_json: Option<PathBuf>,
    /// Reference tensor raw little-endian FP32 binary.
    #[arg(long = "ref-bin", value_name = "PATH.bin")]
    ref_bin: Option<PathBuf>,
    /// Actual tensor raw little-endian FP32 binary.
    #[arg(long = "actual-bin", value_name = "PATH.bin")]
    actual_bin: Option<PathBuf>,
    /// Maximum allowed absolute difference.
    #[arg(long = "tol-max", default_value_t = 1e-3)]
    tol_max: f64,
    /// Maximum allowed RMS error.
    #[arg(long = "tol-rms", default_value_t = 1e-4)]
    tol_rms: f64,
}

#[derive(Args, Debug)]
struct MmaDumpArgs {
    /// A matrix raw BF16 binary, row-major [M, K].
    #[arg(long)]
    a: PathBuf,
    /// B matrix raw BF16 binary, row-major [N, K].
    #[arg(long)]
    b: PathBuf,
    /// Output C matrix raw little-endian FP32 binary, row-major [M, N].
    #[arg(long)]
    out: PathBuf,
    /// M dimension.
    #[arg(short = 'm', long)]
    m: usize,
    /// N dimension.
    #[arg(short = 'n', long)]
    n: usize,
    /// K dimension.
    #[arg(short = 'k', long)]
    k: usize,
}

#[cfg(unix)]
fn raise_nofile_limit() {
    // SAFETY: `getrlimit`/`setrlimit` operate on the initialized stack struct
    // `lim` and the process-wide `RLIMIT_NOFILE` resource.
    unsafe {
        let mut lim: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) == 0 {
            let target = lim.rlim_max.min(8192);
            if lim.rlim_cur < target {
                lim.rlim_cur = target;
                let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &lim);
            }
        }
    }
}

fn main() -> Result<()> {
    #[cfg(unix)]
    raise_nofile_limit();
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Info => cmd_info(),
        Command::BenchBw(args) => cmd_bench_bw(args),
        Command::Parity(args) => cmd_parity(args),
        Command::MmaDump(args) => cmd_mma_dump(args),
        Command::Generate(args) => generate::run(args),
        Command::Serve(args) => serve::run_blocking(args),
        Command::Transcribe(args) => transcribe::run(args),
        Command::Worker(args) => worker::run(args),
        Command::RdmaBench(args) => rdma_bench::run(args),
        Command::LayerParity(args) => layer_parity::run(args),
    };
    shutdown::disarm_alarm();
    result
}

// ---------------------------------------------------------------------------
// bf-metal error helper
// ---------------------------------------------------------------------------

fn bm<T>(r: bf_metal::Result<T>) -> Result<T> {
    r.map_err(|e| anyhow!("bf-metal error: {e}"))
}

// ---------------------------------------------------------------------------
// bf info
// ---------------------------------------------------------------------------

fn cmd_info() -> Result<()> {
    let device = bm(Device::system_default())?;
    let info = device.info();
    println!("GPU: {}", info.name);
    println!("Unified memory: {}", info.has_unified_memory);
    println!(
        "recommendedMaxWorkingSetSize: {:.2} GiB ({} bytes)",
        info.recommended_max_working_set_bytes as f64 / GIB,
        info.recommended_max_working_set_bytes
    );
    println!(
        "maxBufferLength: {:.2} GiB ({} bytes)",
        info.max_buffer_length as f64 / GIB,
        info.max_buffer_length
    );
    println!("Registry ID: 0x{:016x}", info.registry_id);
    Ok(())
}

// ---------------------------------------------------------------------------
// Benchmark helpers
// ---------------------------------------------------------------------------

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn best(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn safe_div(num: f64, den: f64) -> f64 {
    if den > 0.0 && den.is_finite() {
        num / den
    } else {
        f64::NAN
    }
}

fn fmt_bw(bytes: usize, secs: f64) -> String {
    let b = bytes as f64;
    let gb_s = safe_div(b, secs) / 1e9;
    let gib_s = safe_div(b, secs) / GIB;
    format!("{:.1} GB/s (SI) / {:.1} GiB/s", gb_s, gib_s)
}

fn fmt_duration(secs: f64) -> String {
    format!("{:.4} ms", secs * 1e3)
}

/// Run a single-dispatch command buffer and return (gpu_secs, wall_secs).
fn run_timed_command<F>(queue: &CommandQueue, encode: F) -> Result<(f64, f64)>
where
    F: FnOnce(&mut bf_metal::ComputeEncoder<'_>) -> Result<()>,
{
    let cb = bm(queue.new_command_buffer())?;
    {
        let mut enc = bm(cb.new_compute_encoder())?;
        encode(&mut enc)?;
        enc.end();
    }
    let t0 = Instant::now();
    cb.commit();
    bm(cb.wait_until_completed())?;
    let wall = t0.elapsed().as_secs_f64();
    let gpu = cb.gpu_duration_secs();
    Ok((gpu, wall))
}

// ---------------------------------------------------------------------------
// bf bench-bw
// ---------------------------------------------------------------------------

fn cmd_bench_bw(args: BenchBwArgs) -> Result<()> {
    if args.mib == 0 {
        bail!("--mib must be greater than 0");
    }
    if args.iters == 0 {
        bail!("--iters must be greater than 0");
    }
    if args.mib > 1024 {
        eprintln!(
            "warning: --mib {} exceeds 1 GiB; ensure enough unified-memory headroom",
            args.mib
        );
    }

    let device = bm(Device::system_default())?;
    let info = device.info();
    println!(
        "GPU: {} | unified={} | recommendedMaxWorkingSet={:.2} GiB | maxBufferLength={:.2} GiB",
        info.name,
        info.has_unified_memory,
        info.recommended_max_working_set_bytes as f64 / GIB,
        info.max_buffer_length as f64 / GIB
    );

    let queue = bm(device.new_command_queue())?;
    let library = bm(device.compile_library(BENCH_METAL, false))
        .context("failed to compile embedded metal/common/bench_bw.metal")?;
    let stream_pipeline = bm(library.get_pipeline("stream_read_f4"))
        .context("failed to get pipeline `stream_read_f4`")?;
    let mma_pipeline = bm(library.get_pipeline("bf16_mma_gemm"))
        .context("failed to get pipeline `bf16_mma_gemm`")?;

    println!(
        "stream_read_f4: maxThreadsPerThreadgroup={} threadExecutionWidth={}",
        stream_pipeline.max_total_threads_per_threadgroup(),
        stream_pipeline.thread_execution_width()
    );
    println!(
        "bf16_mma_gemm:  maxThreadsPerThreadgroup={} threadExecutionWidth={}",
        mma_pipeline.max_total_threads_per_threadgroup(),
        mma_pipeline.thread_execution_width()
    );

    if stream_pipeline.max_total_threads_per_threadgroup() < 256 {
        bail!(
            "stream_read_f4 requires 256 threads/threadgroup, device supports {}",
            stream_pipeline.max_total_threads_per_threadgroup()
        );
    }
    if mma_pipeline.max_total_threads_per_threadgroup() < MMA_THREADS {
        bail!(
            "bf16_mma_gemm requires {} threads/threadgroup, device supports {}",
            MMA_THREADS,
            mma_pipeline.max_total_threads_per_threadgroup()
        );
    }

    // ---- Streaming read benchmark ----
    let bytes = args.mib * 1024 * 1024;
    let n_vec = bytes / 16;
    if n_vec == 0 {
        bail!("--mib {} is too small (need at least 1 MiB)", args.mib);
    }

    let mut src = bm(device.new_buffer(bytes))?;
    {
        let raw = src.as_bytes_mut();
        let words: &mut [u32] = bytemuck::cast_slice_mut(raw);
        // Deterministic pseudo-random content so the read is not optimized
        // away and does not hit zero-page/compression effects.
        let mut x = 0x9e37_79b9u32;
        for w in words.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *w = x;
        }
    }

    let n_groups = ((n_vec + 255) / 256).clamp(1, 4096);
    let partial = bm(device.new_buffer(n_groups * std::mem::size_of::<f32>()))?;
    let n_vec_bytes = (n_vec as u64).to_le_bytes();
    let n_groups_bytes = (n_groups as u32).to_le_bytes();

    let mut stream_gpu = Vec::with_capacity(args.iters);
    let mut stream_wall = Vec::with_capacity(args.iters);
    for iter in 0..(args.warmup + args.iters) {
        let (gpu, wall) = run_timed_command(&queue, |enc| {
            enc.set_pipeline(&stream_pipeline);
            enc.set_buffer(0, &src, 0);
            enc.set_buffer(1, &partial, 0);
            enc.set_bytes(2, &n_vec_bytes);
            enc.set_bytes(3, &n_groups_bytes);
            enc.dispatch_threadgroups((n_groups, 1, 1), (256, 1, 1));
            Ok(())
        })?;
        if iter >= args.warmup {
            stream_gpu.push(gpu);
            stream_wall.push(wall);
        }
    }

    let stream_med_gpu = median(&mut stream_gpu);
    let stream_best_gpu = best(&stream_gpu);
    let stream_med_wall = median(&mut stream_wall);
    let stream_best_wall = best(&stream_wall);

    println!();
    println!(
        "stream_read_f4: {} MiB, {} threads/TG, {} groups, iters={} (warmup={})",
        args.mib, 256, n_groups, args.iters, args.warmup
    );
    println!(
        "  GPU median: {} | best: {}",
        fmt_duration(stream_med_gpu),
        fmt_duration(stream_best_gpu)
    );
    println!(
        "  Wall median: {} | best: {}",
        fmt_duration(stream_med_wall),
        fmt_duration(stream_best_wall)
    );
    println!(
        "  Bandwidth (median GPU): {}",
        fmt_bw(bytes, stream_med_gpu)
    );
    println!("  Bandwidth (best GPU):   {}", fmt_bw(bytes, stream_best_gpu));

    // ---- BF16 MMA correctness check (full CPU FP32 reference) ----
    const CHECK_M: usize = 32;
    const CHECK_N: usize = 128;
    const CHECK_K: usize = 128;
    let a_check = gen_bf16_bytes(CHECK_M * CHECK_K, 0x1234_5678);
    let b_check = gen_bf16_bytes(CHECK_N * CHECK_K, 0x9abc_def0);
    let c_check = run_mma_once(
        &device,
        &queue,
        &mma_pipeline,
        &a_check,
        &b_check,
        CHECK_M,
        CHECK_N,
        CHECK_K,
    )?;
    let a_check_f32 = decode_bf16_to_f32(&a_check)?;
    let b_check_f32 = decode_bf16_to_f32(&b_check)?;
    let c_check_ref = cpu_gemm_f32(&a_check_f32, &b_check_f32, CHECK_M, CHECK_N, CHECK_K);
    let check_metrics = parity_metrics(&c_check_ref, &c_check)?;

    println!();
    println!(
        "bf16_mma_gemm correctness (M={}, N={}, K={}): max_abs_diff={:.6e}, rms_err={:.6e}, cosine_sim={:.9}",
        CHECK_M,
        CHECK_N,
        CHECK_K,
        check_metrics.max_abs_diff,
        check_metrics.rms_err,
        check_metrics.cosine_sim
    );
    if !check_metrics.max_abs_diff.is_finite() || check_metrics.max_abs_diff > 1e-3 {
        bail!(
            "bf16_mma_gemm correctness failed: max_abs_diff={:.6e} > 1e-3",
            check_metrics.max_abs_diff
        );
    }

    // ---- BF16 MMA throughput shape: M=32, N=4096, K=4096 (~32 MiB weights) ----
    const PERF_M: usize = 32;
    const PERF_N: usize = 4096;
    const PERF_K: usize = 4096;
    let a_perf = gen_bf16_bytes(PERF_M * PERF_K, 0x1111_2222);
    let b_perf = gen_bf16_bytes(PERF_N * PERF_K, 0x3333_4444);

    let a_buf = bm(device.new_buffer_with_bytes(&a_perf))?;
    let b_buf = bm(device.new_buffer_with_bytes(&b_perf))?;
    let c_buf = bm(device.new_buffer(PERF_M * PERF_N * std::mem::size_of::<f32>()))?;

    let m_bytes = (PERF_M as u32).to_le_bytes();
    let n_bytes = (PERF_N as u32).to_le_bytes();
    let k_bytes = (PERF_K as u32).to_le_bytes();
    let grid = (
        PERF_N.div_ceil(MMA_TILE_N),
        PERF_M.div_ceil(MMA_TILE_M),
        1usize,
    );

    let mut mma_gpu = Vec::with_capacity(args.iters);
    let mut mma_wall = Vec::with_capacity(args.iters);
    for iter in 0..(args.warmup + args.iters) {
        let (gpu, wall) = run_timed_command(&queue, |enc| {
            enc.set_pipeline(&mma_pipeline);
            enc.set_buffer(0, &a_buf, 0);
            enc.set_buffer(1, &b_buf, 0);
            enc.set_buffer(2, &c_buf, 0);
            enc.set_bytes(3, &m_bytes);
            enc.set_bytes(4, &n_bytes);
            enc.set_bytes(5, &k_bytes);
            enc.dispatch_threadgroups(grid, (MMA_THREADS, 1, 1));
            Ok(())
        })?;
        if iter >= args.warmup {
            mma_gpu.push(gpu);
            mma_wall.push(wall);
        }
    }

    // Sampled CPU reference check on the large shape (all M rows, first 64 cols).
    const SAMPLE_COLS: usize = 64;
    let c_perf = decode_f32_le(c_buf.as_bytes())?;
    let a_perf_f32 = decode_bf16_to_f32(&a_perf)?;
    let b_sample_bytes = &b_perf[..SAMPLE_COLS * PERF_K * 2];
    let b_sample_f32 = decode_bf16_to_f32(b_sample_bytes)?;
    let c_sample_ref = cpu_gemm_f32(&a_perf_f32, &b_sample_f32, PERF_M, SAMPLE_COLS, PERF_K);
    let mut c_sample_actual = Vec::with_capacity(PERF_M * SAMPLE_COLS);
    for i in 0..PERF_M {
        for j in 0..SAMPLE_COLS {
            c_sample_actual.push(c_perf[i * PERF_N + j]);
        }
    }
    let perf_metrics = parity_metrics(&c_sample_ref, &c_sample_actual)?;

    let mma_med_gpu = median(&mut mma_gpu);
    let mma_best_gpu = best(&mma_gpu);
    let mma_med_wall = median(&mut mma_wall);
    let mma_best_wall = best(&mma_wall);

    let mma_bytes = (PERF_M * PERF_K + PERF_N * PERF_K) * 2
        + PERF_M * PERF_N * std::mem::size_of::<f32>();
    let flops = 2.0 * PERF_M as f64 * PERF_N as f64 * PERF_K as f64;

    println!();
    println!(
        "bf16_mma_gemm throughput (M={}, N={}, K={}, tile={}x{}, weights={:.1} MiB):",
        PERF_M,
        PERF_N,
        PERF_K,
        MMA_TILE_M,
        MMA_TILE_N,
        (PERF_N * PERF_K * 2) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  Sampled check ({}x{}): max_abs_diff={:.6e}, rms_err={:.6e}, cosine_sim={:.9}",
        PERF_M,
        SAMPLE_COLS,
        perf_metrics.max_abs_diff,
        perf_metrics.rms_err,
        perf_metrics.cosine_sim
    );
    println!(
        "  GPU median: {} | best: {}",
        fmt_duration(mma_med_gpu),
        fmt_duration(mma_best_gpu)
    );
    println!(
        "  Wall median: {} | best: {}",
        fmt_duration(mma_med_wall),
        fmt_duration(mma_best_wall)
    );
    println!(
        "  Effective bandwidth (median GPU): {}",
        fmt_bw(mma_bytes, mma_med_gpu)
    );
    println!(
        "  Effective bandwidth (best GPU):   {}",
        fmt_bw(mma_bytes, mma_best_gpu)
    );
    println!(
        "  Throughput (median GPU): {:.2} TFLOP/s | best: {:.2} TFLOP/s",
        safe_div(flops, mma_med_gpu) / 1e12,
        safe_div(flops, mma_best_gpu) / 1e12
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// BF16 / FP32 helpers
// ---------------------------------------------------------------------------

fn gen_bf16_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; len * 2];
    let mut x = seed;
    for i in 0..len {
        // Deterministic LCG -> [-0.5, 0.5), well-conditioned BF16 values.
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((x >> 8) as f32) / 16_777_216.0;
        let v = (u * 2.0 - 1.0) * 0.5;
        let bits = bf16::from_f32(v).to_bits();
        out[2 * i] = (bits & 0xff) as u8;
        out[2 * i + 1] = (bits >> 8) as u8;
    }
    out
}

fn decode_bf16_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        bail!("BF16 byte length {} is not a multiple of 2", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        bail!("FP32 byte length {} is not a multiple of 4", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Naive CPU FP32 GEMM: C[M, N] = A[M, K] @ B[N, K]^T.
fn cpu_gemm_f32(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a_row[kk] * b_row[kk];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn validate_mma_shape(m: usize, n: usize, k: usize, a_len: usize, b_len: usize) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        bail!("M, N, K must all be greater than 0 (got {m}, {n}, {k})");
    }
    if a_len != m * k * 2 {
        bail!(
            "A byte length {} does not match M*K*2 = {} (M={}, K={})",
            a_len,
            m * k * 2,
            m,
            k
        );
    }
    if b_len != n * k * 2 {
        bail!(
            "B byte length {} does not match N*K*2 = {} (N={}, K={})",
            b_len,
            n * k * 2,
            n,
            k
        );
    }
    Ok(())
}

fn mma_grid(m: usize, n: usize) -> (usize, usize, usize) {
    (
        n.div_ceil(MMA_TILE_N),
        m.div_ceil(MMA_TILE_M),
        1usize,
    )
}

fn encode_mma(
    enc: &mut bf_metal::ComputeEncoder<'_>,
    pipeline: &ComputePipeline,
    a_buf: &Buffer,
    b_buf: &Buffer,
    c_buf: &Buffer,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let m_bytes = (m as u32).to_le_bytes();
    let n_bytes = (n as u32).to_le_bytes();
    let k_bytes = (k as u32).to_le_bytes();
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, a_buf, 0);
    enc.set_buffer(1, b_buf, 0);
    enc.set_buffer(2, c_buf, 0);
    enc.set_bytes(3, &m_bytes);
    enc.set_bytes(4, &n_bytes);
    enc.set_bytes(5, &k_bytes);
    enc.dispatch_threadgroups(mma_grid(m, n), (MMA_THREADS, 1, 1));
    Ok(())
}

fn run_mma_once(
    device: &Device,
    queue: &CommandQueue,
    pipeline: &ComputePipeline,
    a_bytes: &[u8],
    b_bytes: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    validate_mma_shape(m, n, k, a_bytes.len(), b_bytes.len())?;
    let a_buf = bm(device.new_buffer_with_bytes(a_bytes))?;
    let b_buf = bm(device.new_buffer_with_bytes(b_bytes))?;
    let c_buf = bm(device.new_buffer(m * n * std::mem::size_of::<f32>()))?;

    let cb = bm(queue.new_command_buffer())?;
    {
        let mut enc = bm(cb.new_compute_encoder())?;
        encode_mma(&mut enc, pipeline, &a_buf, &b_buf, &c_buf, m, n, k)?;
        enc.end();
    }
    cb.commit();
    bm(cb.wait_until_completed())?;
    decode_f32_le(c_buf.as_bytes())
}

// ---------------------------------------------------------------------------
// bf mma-dump
// ---------------------------------------------------------------------------

fn cmd_mma_dump(args: MmaDumpArgs) -> Result<()> {
    let a_bytes = std::fs::read(&args.a)
        .with_context(|| format!("failed to read A file {}", args.a.display()))?;
    let b_bytes = std::fs::read(&args.b)
        .with_context(|| format!("failed to read B file {}", args.b.display()))?;
    validate_mma_shape(args.m, args.n, args.k, a_bytes.len(), b_bytes.len())?;

    let device = bm(Device::system_default())?;
    let queue = bm(device.new_command_queue())?;
    let library = bm(device.compile_library(BENCH_METAL, false))
        .context("failed to compile embedded metal/common/bench_bw.metal")?;
    let pipeline = bm(library.get_pipeline("bf16_mma_gemm"))
        .context("failed to get pipeline `bf16_mma_gemm`")?;
    if pipeline.max_total_threads_per_threadgroup() < MMA_THREADS {
        bail!(
            "bf16_mma_gemm requires {} threads/threadgroup, device supports {}",
            MMA_THREADS,
            pipeline.max_total_threads_per_threadgroup()
        );
    }

    let t0 = Instant::now();
    let c_vals = run_mma_once(
        &device,
        &queue,
        &pipeline,
        &a_bytes,
        &b_bytes,
        args.m,
        args.n,
        args.k,
    )?;
    let elapsed = t0.elapsed().as_secs_f64();
    let out_bytes = encode_f32_le(&c_vals);
    std::fs::write(&args.out, &out_bytes)
        .with_context(|| format!("failed to write output {}", args.out.display()))?;
    println!(
        "bf16_mma_gemm M={} N={} K={} -> {} ({} bytes, {:.3} ms)",
        args.m,
        args.n,
        args.k,
        args.out.display(),
        out_bytes.len(),
        elapsed * 1e3
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// bf parity
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ParityMetrics {
    max_abs_diff: f64,
    rms_err: f64,
    cosine_sim: f64,
    worst_index: usize,
    ref_value: f64,
    actual_value: f64,
    abs_diff: f64,
}

impl ParityMetrics {
    fn passes(&self, tol_max: f64, tol_rms: f64) -> bool {
        self.max_abs_diff.is_finite()
            && self.rms_err.is_finite()
            && self.cosine_sim.is_finite()
            && self.max_abs_diff <= tol_max
            && self.rms_err <= tol_rms
    }
}

fn parity_metrics(reference: &[f32], actual: &[f32]) -> Result<ParityMetrics> {
    if reference.len() != actual.len() {
        bail!(
            "tensor length mismatch: reference has {} values, actual has {} values",
            reference.len(),
            actual.len()
        );
    }
    if reference.is_empty() {
        return Ok(ParityMetrics {
            max_abs_diff: 0.0,
            rms_err: 0.0,
            cosine_sim: 1.0,
            worst_index: 0,
            ref_value: 0.0,
            actual_value: 0.0,
            abs_diff: 0.0,
        });
    }

    let n = reference.len();
    let mut max_abs_diff = -1.0f64;
    let mut worst_index = 0usize;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_ref = 0.0f64;
    let mut norm_act = 0.0f64;

    for i in 0..n {
        let r = reference[i] as f64;
        let a = actual[i] as f64;
        let diff = (r - a).abs();
        let cmp = if diff.is_nan() { f64::INFINITY } else { diff };
        if i == 0 || cmp > max_abs_diff {
            max_abs_diff = cmp;
            worst_index = i;
        }
        let d = r - a;
        sum_sq += d * d;
        dot += r * a;
        norm_ref += r * r;
        norm_act += a * a;
    }

    if max_abs_diff < 0.0 {
        max_abs_diff = 0.0;
    }
    let rms_err = (sum_sq / n as f64).sqrt();
    let denom = norm_ref.sqrt() * norm_act.sqrt();
    let cosine_sim = if norm_ref == 0.0 && norm_act == 0.0 {
        1.0
    } else if denom == 0.0 {
        0.0
    } else {
        dot / denom
    };

    let ref_value = reference[worst_index] as f64;
    let actual_value = actual[worst_index] as f64;
    let abs_diff = (ref_value - actual_value).abs();

    Ok(ParityMetrics {
        max_abs_diff,
        rms_err,
        cosine_sim,
        worst_index,
        ref_value,
        actual_value,
        abs_diff,
    })
}

fn flatten_json_numbers(value: &Value, out: &mut Vec<f32>) -> Result<()> {
    match value {
        Value::Array(items) => {
            for item in items {
                flatten_json_numbers(item, out)?;
            }
            Ok(())
        }
        Value::Number(num) => {
            let x = num
                .as_f64()
                .ok_or_else(|| anyhow!("JSON number cannot be represented as f64"))?;
            out.push(x as f32);
            Ok(())
        }
        _ => bail!("expected a JSON number or nested numeric array"),
    }
}

fn read_json_tensor(path: &Path) -> Result<Vec<f32>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read JSON tensor {}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse JSON tensor {}", path.display()))?;
    let root = match &value {
        Value::Array(_) => &value,
        Value::Object(map) => map
            .get("values")
            .or_else(|| map.get("data"))
            .or_else(|| map.get("tensor"))
            .ok_or_else(|| {
                anyhow!(
                    "JSON object in {} must contain a `values`, `data`, or `tensor` array",
                    path.display()
                )
            })?,
        _ => bail!(
            "JSON tensor {} must be a numeric array or an object containing one",
            path.display()
        ),
    };
    let mut out = Vec::new();
    flatten_json_numbers(root, &mut out)
        .with_context(|| format!("invalid tensor JSON in {}", path.display()))?;
    Ok(out)
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read FP32 binary {}", path.display()))?;
    decode_f32_le(&bytes)
        .with_context(|| format!("invalid FP32 binary {}", path.display()))
}

fn json_f64(x: f64) -> Value {
    if x.is_finite() {
        serde_json::Number::from_f64(x)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    } else {
        Value::String(x.to_string())
    }
}

fn cmd_parity(args: ParityArgs) -> Result<()> {
    let json_mode = args.ref_json.is_some() || args.actual_json.is_some();
    let bin_mode = args.ref_bin.is_some() || args.actual_bin.is_some();
    if json_mode == bin_mode {
        bail!(
            "specify exactly one input mode: --ref/--actual (JSON) or --ref-bin/--actual-bin (raw FP32)"
        );
    }

    let (ref_vals, act_vals) = if bin_mode {
        let ref_path = args
            .ref_bin
            .as_ref()
            .ok_or_else(|| anyhow!("--ref-bin is required when --actual-bin is used"))?;
        let act_path = args
            .actual_bin
            .as_ref()
            .ok_or_else(|| anyhow!("--actual-bin is required when --ref-bin is used"))?;
        (read_f32_bin(ref_path)?, read_f32_bin(act_path)?)
    } else {
        let ref_path = args
            .ref_json
            .as_ref()
            .ok_or_else(|| anyhow!("--ref is required when --actual is used"))?;
        let act_path = args
            .actual_json
            .as_ref()
            .ok_or_else(|| anyhow!("--actual is required when --ref is used"))?;
        (read_json_tensor(ref_path)?, read_json_tensor(act_path)?)
    };

    if ref_vals.len() != act_vals.len() {
        bail!(
            "tensor length mismatch: reference has {} values, actual has {} values",
            ref_vals.len(),
            act_vals.len()
        );
    }

    let metrics = parity_metrics(&ref_vals, &act_vals)?;
    let passed = metrics.passes(args.tol_max, args.tol_rms);

    let report = json!({
        "passed": passed,
        "mode": if bin_mode { "bin" } else { "json" },
        "ref_count": ref_vals.len(),
        "actual_count": act_vals.len(),
        "max_abs_diff": json_f64(metrics.max_abs_diff),
        "rms_err": json_f64(metrics.rms_err),
        "cosine_sim": json_f64(metrics.cosine_sim),
        "worst_index": metrics.worst_index,
        "ref_value": json_f64(metrics.ref_value),
        "actual_value": json_f64(metrics.actual_value),
        "abs_diff": json_f64(metrics.abs_diff),
        "tol_max": json_f64(args.tol_max),
        "tol_rms": json_f64(args.tol_rms),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);

    if !passed {
        bail!(
            "parity check failed: max_abs_diff={:.6e} (tol_max={:.6e}), rms_err={:.6e} (tol_rms={:.6e})",
            metrics.max_abs_diff,
            args.tol_max,
            metrics.rms_err,
            args.tol_rms
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-Rust unit tests (run on Linux and macOS)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_identical_vectors() {
        let a = [1.0f32, -2.0, 3.5, 0.0, 42.0];
        let m = parity_metrics(&a, &a).unwrap();
        assert_eq!(m.max_abs_diff, 0.0);
        assert_eq!(m.rms_err, 0.0);
        assert!((m.cosine_sim - 1.0).abs() < 1e-12);
        assert_eq!(m.worst_index, 0);
        assert!(m.passes(1e-3, 1e-4));
    }

    #[test]
    fn parity_known_error_metrics() {
        let reference = [1.0f32, 2.0, 3.0];
        let actual = [1.0f32, 2.0, 4.0];
        let m = parity_metrics(&reference, &actual).unwrap();
        assert!((m.max_abs_diff - 1.0).abs() < 1e-12);
        assert_eq!(m.worst_index, 2);
        assert_eq!(m.ref_value, 3.0);
        assert_eq!(m.actual_value, 4.0);
        assert!((m.abs_diff - 1.0).abs() < 1e-12);
        let expected_rms = (1.0f64 / 3.0).sqrt();
        assert!((m.rms_err - expected_rms).abs() < 1e-12);
        let expected_cos = 17.0 / (14.0f64.sqrt() * 21.0f64.sqrt());
        assert!((m.cosine_sim - expected_cos).abs() < 1e-12);
        assert!(!m.passes(1e-3, 1e-4));
        assert!(m.passes(1.0, expected_rms));
        assert!(m.passes(1.0 + 1e-12, expected_rms + 1e-12));
    }

    #[test]
    fn parity_tolerance_boundaries() {
        let reference = [0.0f32, 0.0, 0.0, 0.0];
        let actual = [1.0f32, 0.0, 0.0, 0.0];
        let m = parity_metrics(&reference, &actual).unwrap();
        // max_abs_diff = 1.0, rms_err = 0.5
        assert!((m.max_abs_diff - 1.0).abs() < 1e-12);
        assert!((m.rms_err - 0.5).abs() < 1e-12);
        assert!(m.passes(1.0, 0.5));
        assert!(!m.passes(0.999999, 0.5));
        assert!(!m.passes(1.0, 0.499999));
    }

    #[test]
    fn parity_zero_norm_cosine() {
        let zeros = [0.0f32, 0.0, 0.0];
        let m = parity_metrics(&zeros, &zeros).unwrap();
        assert_eq!(m.cosine_sim, 1.0);

        let nonzero = [1.0f32, 2.0, 3.0];
        let m = parity_metrics(&zeros, &nonzero).unwrap();
        assert_eq!(m.cosine_sim, 0.0);
        assert!((m.max_abs_diff - 3.0).abs() < 1e-12);
    }

    #[test]
    fn parity_empty_vectors() {
        let m = parity_metrics(&[], &[]).unwrap();
        assert_eq!(m.max_abs_diff, 0.0);
        assert_eq!(m.rms_err, 0.0);
        assert_eq!(m.cosine_sim, 1.0);
        assert!(m.passes(0.0, 0.0));
    }

    #[test]
    fn parity_length_mismatch_is_error() {
        let err = parity_metrics(&[1.0f32, 2.0], &[1.0f32]).unwrap_err();
        assert!(err.to_string().contains("length mismatch"));
    }

    #[test]
    fn parity_nan_fails_tolerance() {
        let m = parity_metrics(&[1.0f32, f32::NAN], &[1.0f32, 2.0]).unwrap();
        assert!(!m.max_abs_diff.is_finite());
        assert!(!m.passes(1e9, 1e9));
    }

    #[test]
    fn f32_le_roundtrip() {
        let values = [0.0f32, -1.5, 3.25, f32::MIN_POSITIVE];
        let bytes = encode_f32_le(&values);
        assert_eq!(bytes.len(), values.len() * 4);
        let decoded = decode_f32_le(&bytes).unwrap();
        assert_eq!(decoded, values);
    }

    #[test]
    fn bf16_decode_and_gemm() {
        // A = [[1, 2], [3, 4]] (bf16), B = [[1, 0], [0, 1]] (bf16)
        // C = A @ B^T = A.
        let a_vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let b_vals: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let mut a_bytes = Vec::new();
        let mut b_bytes = Vec::new();
        for v in a_vals {
            a_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        for v in b_vals {
            b_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        let a_f32 = decode_bf16_to_f32(&a_bytes).unwrap();
        let b_f32 = decode_bf16_to_f32(&b_bytes).unwrap();
        let c = cpu_gemm_f32(&a_f32, &b_f32, 2, 2, 2);
        assert_eq!(c, vec![1.0, 2.0, 3.0, 4.0]);
        let m = parity_metrics(&c, &c).unwrap();
        assert_eq!(m.max_abs_diff, 0.0);
    }

    #[test]
    fn generated_bf16_shape() {
        let bytes = gen_bf16_bytes(16, 12345);
        assert_eq!(bytes.len(), 32);
        let vals = decode_bf16_to_f32(&bytes).unwrap();
        assert_eq!(vals.len(), 16);
        assert!(vals.iter().all(|v| v.is_finite() && v.abs() <= 0.5));
    }

    #[test]
    fn validate_shape_errors() {
        assert!(validate_mma_shape(0, 1, 1, 0, 2).is_err());
        assert!(validate_mma_shape(2, 2, 2, 8, 8).is_ok());
        assert!(validate_mma_shape(2, 2, 2, 7, 8).is_err());
        assert!(validate_mma_shape(2, 2, 2, 8, 9).is_err());
    }

    #[test]
    fn json_flatten_nested() {
        let v: Value = serde_json::from_str("[[1, 2], [3.5, -4]]").unwrap();
        let mut out = Vec::new();
        flatten_json_numbers(&v, &mut out).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.5, -4.0]);
    }

    #[test]
    fn cli_parses_generate_args_and_residency() {
        let cli = Cli::try_parse_from([
            "bf",
            "generate",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--prompt",
            "hello",
            "--system",
            "be terse",
            "--max-tokens",
            "32",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--seed",
            "42",
            "--thinking",
            "--effort",
            "low",
            "--no-spec",
            "--residency",
            "0.85",
            "--packed-scales",
            "--max-seq-len",
            "4096",
            "--dump-tokens",
            "/tmp/bf_tokens.json",
        ])
        .unwrap();
        match cli.command {
            Command::Generate(args) => {
                assert_eq!(args.model, PathBuf::from("/models/DeepSeek-V4.1-Flash"));
                assert_eq!(args.prompt, "hello");
                assert!(!args.raw);
                assert_eq!(args.system.as_deref(), Some("be terse"));
                assert_eq!(args.max_tokens, 32);
                assert!((args.temperature - 0.7).abs() < 1e-6);
                assert!((args.top_p - 0.9).abs() < 1e-6);
                assert_eq!(args.seed, Some(42));
                assert!(args.thinking);
                assert!(!args.no_thinking);
                assert_eq!(args.effort, generate::EffortArg::Low);
                assert!(!args.spec);
                assert!(args.no_spec);
                assert_eq!(args.residency, Some(0.85));
                assert!(args.packed_scales);
                assert_eq!(args.max_seq_len, 4096);
                assert_eq!(args.dump_tokens, Some(PathBuf::from("/tmp/bf_tokens.json")));
            }
            other => panic!("expected Generate command, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_generate_defaults() {
        let cli = Cli::try_parse_from([
            "bf",
            "generate",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--prompt",
            "hi",
        ])
        .unwrap();
        match cli.command {
            Command::Generate(args) => {
                assert_eq!(args.max_tokens, 128);
                assert_eq!(args.temperature, 0.0);
                assert!((args.top_p - 0.95).abs() < 1e-6);
                assert!(!args.thinking);
                assert!(!args.no_thinking);
                assert!(!args.spec);
                assert!(!args.no_spec);
                assert_eq!(args.residency, None);
                assert!(args.packed_scales);
                assert_eq!(args.max_seq_len, 8192);
                assert_eq!(args.dump_tokens, None);
            }
            other => panic!("expected Generate command, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_serve_mock_and_residency() {
        let cli = Cli::try_parse_from([
            "bf",
            "serve",
            "--mock",
            "--host",
            "0.0.0.0",
            "--port",
            "8011",
            "--no-auth",
        ])
        .unwrap();
        match cli.command {
            Command::Serve(args) => {
                assert!(args.mock);
                assert_eq!(args.host, "0.0.0.0");
                assert_eq!(args.port, 8011);
                assert!(args.no_auth);
                assert_eq!(args.model, None);
                assert_eq!(args.residency, None);
                assert_eq!(args.max_seq_len, 32768);
            }
            other => panic!("expected Serve command, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "bf",
            "serve",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--model-id",
            "DeepSeek-V4.1-Flash",
            "--api-key",
            "sk-test",
            "--residency",
            "0.85",
            "--max-seq-len",
            "65536",
            "--spec",
        ])
        .unwrap();
        match cli.command {
            Command::Serve(args) => {
                assert!(!args.mock);
                assert_eq!(
                    args.model,
                    Some(PathBuf::from("/models/DeepSeek-V4.1-Flash"))
                );
                assert_eq!(args.model_id.as_deref(), Some("DeepSeek-V4.1-Flash"));
                assert_eq!(args.api_key.as_deref(), Some("sk-test"));
                assert_eq!(args.residency, Some(0.85));
                assert_eq!(args.max_seq_len, 65536);
                assert!(args.spec);
                assert!(!args.no_spec);
                assert_eq!(args.port, 8001);
                assert_eq!(args.host, "127.0.0.1");
            }
            other => panic!("expected Serve command, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_layer_parity_args() {
        let cli = Cli::try_parse_from([
            "bf",
            "layer-parity",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--ref-dir",
            "/tmp/bf_layer0_ref",
            "--layer",
            "2",
            "--min-cosine",
            "0.9995",
        ])
        .unwrap();
        match cli.command {
            Command::LayerParity(args) => {
                assert_eq!(args.layer, 2);
                assert_eq!(args.ref_dir, PathBuf::from("/tmp/bf_layer0_ref"));
                assert!((args.min_cosine - 0.9995).abs() < 1e-12);
            }
            other => panic!("expected LayerParity command, got {other:?}"),
        }
    }
}
