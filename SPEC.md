# Burger Factory — Architecture & Engineering Specification

## 1. Mission & Non-Negotiables

**Burger Factory** is a standalone native **Rust + Metal/NAX** inference server for Apple Silicon (primary target: **Mac Studio M5 Ultra, 256 GB unified memory**, 1,200 GB/s peak / ~950 GB/s sustained DRAM, ~10.8 GiB/s NVMe).

It is a **drop-in replacement for oMLX** with:
1. **Zero Python / zero MLX in the hot path** — Rust host runtime + direct `MTLCommandBuffer` / `MTLIOCommandQueue` execution + pre-compiled `.metallib` kernels (compiled ahead of time via `xcrun metal` / `xcrun metallib` targeting M5 / NAX).
2. **Full parity with oMLX + `omlx_mods`** — OpenAI & Anthropic streaming/tool-calling APIs, oMLX admin & `/v1/models/status` endpoints (drop-in compatible with `omlx-loaded-proxy`, Hermes, `dsh`, and Claude Code), multi-model registry & dynamic peer-model slot lending, vision/VLM inputs, and paged SSD prefix caching.
3. **All architectural upgrades beyond modded oMLX**:
   - **Static UMA arena allocator** (zero MLX buffer pool bloat; reclaims ~15–25 GiB for higher `oQ4e` expert residency `0.78 -> 0.84+`).
   - **Pre-repacked NAX weight cache (`.bfpack`)** mapped directly into `MTLBuffer`s via `mmap` / `MTLIOCommandQueue` (<2s cold model swap).
   - **In-RAM radix prefix cache + async SSD cold tier** (sub-50 ms cached 32K–200K follow-up TTFT, storing KV + GDN/conv + sparse-indexer + vision-span states).
   - **GPU-driven speculative execution loop** — fused `B >= 1` DFlash 2 & DSpark drafting, GPU-resident dynamic tree expansion/verification, Sun et al. (ICML 2024) exact block verification, and zero-copy rollback/compaction.
   - **Hardware NVMe→GPU expert streaming (`MTLIOCommandQueue`)** overlapped across layers for SSD-offloaded checkpoints (`oQ4e`).

---

## 2. Target Models & Performance Acceptance Gates (M5 Ultra 256 GB)

Every milestone must pass **numerical parity** against MLX/oMLX (exact greedy or `< 2e-3` RMS for NAX rounding-parity paths, zero distribution bias for stochastic sampling) **and** hit the target throughput/latency gates:

### A. `Qwen4-35B-A3B-oQ8e-mtp` + `RadixArk/Qwen4-35B-A3B-Dflash2` (Vertical Slice 1)

| Scenario | Modded oMLX 0.8.5 | Splash 1.8.1 (ref) | **Burger Factory Target** |
|---|---:|---:|---:|
| `short_code_nothink` (greedy) | 352–375 t/s | 322 t/s | **>= 430 t/s** (`<= 10.0 ms/cyc`) |
| `short_math_think` (greedy) | 441 t/s | 487 t/s | **>= 520 t/s** |
| `cold_32k` prefill / decode | 3.30s / 229 t/s | 4.16s / 285 t/s | **<= 2.9s / >= 310 t/s** |
| `cached_32k_followup` TTFT | 368 ms | 37 ms | **<= 35 ms** |
| `4x_concurrent_code` agg (stream) | 409 (120) t/s | 668 (193) t/s | **>= 750 (190) t/s** (`<= 18 ms/cyc`) |

### B. `DeepSeek-V4.1-Flash` — `oQ2.5h` (All-Resident) & `oQ4e` (SSD-Offloaded) (Vertical Slice 2)

| Scenario | Modded oMLX | **Burger Factory Target** |
|---|---:|---:|
| `oQ2.5h` solo code (`temp=0`) | 126 t/s | **>= 155 t/s** |
| `oQ2.5h` solo thinking (`temp=0` / `1.0`) | 88 / 77 t/s | **>= 110 / >= 95 t/s** |
| `oQ2.5h` `4x` concurrent code agg | 122 t/s | **>= 190 t/s** |
| `oQ2.5h` cold prefill (`16K–80K`) | 3,700 t/s | **>= 5,000 t/s** |
| `oQ4e` residency in 256 GB RAM | `0.78` (`300/384`) | **`>= 0.84` (`322+/384`)** |
| `oQ4e` warm code / math decode | 47–56 t/s | **>= 70 t/s** |
| `oQ4e` `200K` cold prefill | 2,010 t/s (`99.5s`) | **>= 2,900 t/s (`<= 68s`)** |
| `oQ4e` `2x` concurrent thinking | 56 t/s | **>= 100 t/s** |
| Cached `100K` follow-up TTFT | ~350+ ms | **<= 45 ms** |

---

## 3. Workspace / Crate Architecture

```text
burger_factory/
├── Cargo.toml                      # Rust workspace
├── README.md
├── SPEC.md
├── scripts/
│   ├── stage-and-build-mac.sh      # rsync to ~/burger_factory on mac-studio & cargo build --release
│   ├── compile-metallib.sh         # xcrun metal + metallib targeting Apple M5 (air/NAX)
│   └── parity-bench.sh             # side-by-side numerical & tok/s A/B vs oMLX / Splash
├── metal/                          # Pure MSL shaders compiled to .metallib at build time
│   ├── common/                     # NAX MMA tiles, RMSNorm, RoPE/MRoPE, SiLU/SwiGLU, top-k, sampling
│   ├── quant/                      # Q8 affine, MXFP8, MXFP4 (+3-bit E8M0 packed scales), oQh Hadamard
│   ├── moe/                        # Fused sorted/chunked NAX batched MoE (Q8, MXFP4, MXFP8, oQh)
│   ├── qwen4/                      # Fused GDN (B>=1, mixed gs, in-place rollback), QSA indexer+SDPA, HC
│   └── deepseek_v41/               # MLA-DSA sparse attn/tree attn, fused DSpark (B>=1), SparseDraftQ, Engram
└── crates/
    ├── bf-metal/                   # Safe objc2-metal wrapper: device, queues, MTLIOCommandQueue, pipelines, static UMA arenas
    ├── bf-weights/                 # Safetensors reader, .bfpack NAX repacker, zero-copy mmap, packed 3-bit E8M0 scales
    ├── bf-cache/                   # In-RAM radix prefix tree (KV + GDN/conv + indexer + vision spans) + async SSD cold tier
    ├── bf-offload/                 # MoE expert slot table, MTLIOCommandQueue async layer-ahead streaming, dynamic peer lending, Engram CLOCK/LFU cache
    ├── bf-spec/                    # Speculative runtime: DFlash 2, DSpark (confidence_head + Calibrator), GPU tree verify, Sun et al. block verify, context copy
    ├── bf-models/                  # Model trait + implementations:
    │   ├── qwen4.rs                #   Qwen4-35B-A3B (GDN + QSA + HC + DFlash 2 + Qwen-VL vision)
    │   └── deepseek_v41.rs         #   DeepSeek-V4.1-Flash (MLA-DSA + Engram + MoE + DSpark + Vision + Loop adapter)
    ├── bf-engine/                  # Continuous batching scheduler, admission control, ragged verify planner, double-buffered command pipelines
    ├── bf-tokenizer/               # HuggingFace tokenizers, Jinja chat templates, tool-call & thinking-tag parsers, image tiling/preprocessing
    ├── bf-server/                  # Axum HTTP/SSE server: OpenAI (/v1/chat/completions), Anthropic (/v1/messages), oMLX-compatible /v1/models/status, /health, /admin/api/*
    └── bf-cli/                     # CLI entrypoint: `bf serve`, `bf bench`, `bf pack`, `bf parity`
```

---

## 4. Core Technical Design

### 4.1 Static UMA Memory Planning (`bf-metal`)
- **Zero dynamic per-step `MTLBuffer` allocation.** On model load, compute an exact memory budget against macOS `recommendedMaxWorkingSetSize`:
  1. **Pinned resident weights** (`.bfpack` mmap'd directly as `MTLResourceStorageModeShared` / `newBufferWithBytesNoCopy`).
  2. **Pre-allocated activation scratchpads** (2 ping-pong arenas sized for max prefill chunk + max verify rows `NB <= 64`, aliased across layers via `MTLHeap`).
  3. **Prefix cache slab pool** (fixed-size paged KV blocks + recurrent GDN/conv snapshot slots + QSA/MLA-DSA indexer blocks).
  4. **Offload expert slot pool** (for `oQ4e`: fills all remaining RAM budget minus OS safety margin; dynamically lendable to peer models via `bf-offload`).
- **Command-buffer pipelining:** Encode an entire forward pass (all 40 layers + `lm_head` + draft/sample) into a minimal set of command buffers using `MTLSharedEvent` for async overlap (e.g., NVMe `MTLIOCommandQueue` completion signals before MoE miss dispatch).

### 4.2 Pre-Repacked Weight Format (`.bfpack`)
- On first load (or via `bf pack`), convert HuggingFace/MLX `.safetensors` into an APFS-friendly, 16 KB-aligned `.bfpack` sidecar/layout (leaving original `~/models/` untouched):
  - Fused projections concatenated offline (`[qkv | z | b | a]` where compatible, `gate_up`, fused HC weights).
  - Weights tiled into optimal M5 NAX memory order.
  - MXFP4 routed expert scales pre-packed into lossless 3-bit per-row E8M0 (`[uint8 row_base, 3-bit offsets]`, saving **9.75 GiB** on DeepSeek V4.1 `oQ4e`).
  - Offloaded experts stored in 16 KB-aligned contiguous runs for maximum `MTLIOCommandQueue` throughput.

### 4.3 Prefix Cache (`bf-cache`)
- **Two-tier radix tree keyed by token hash + image span IDs** (fixing `CacheList` slice bugs and $O(N^2)$ image re-tiling by design):
  - **Tier 1 (RAM):** Paged KV blocks + lightweight GDN/conv state checkpoints at block boundaries (e.g., every 256/512 tokens) → **15–35 ms cached follow-up TTFT** (pointer-bind into active request page table, zero tensor copy).
  - **Tier 2 (SSD):** Async background spill of cold radix leaves via `O_DIRECT` / `preadv` + `MTLIOCommandQueue` restore.
  - **Vision feature cache:** Content-hashed per-image feature blocks (`VisionFeatureCache`) with transparent-PNG white compositing.

### 4.4 Reusable Knowledge from `omlx_mods`
We already proved and tuned most of the critical MSL kernels and algorithms in `src/omlx_mods/mods/`:
- **Qwen4:** `fused_gdn.py` (multi-batch mixed-`gs` GDN verify MSL), `fast_verify_linear.py` (NAX Q8 routing), `sorted_verify.py` (sorted MoE), `dflash2.py` (`draftReadsNextMix` tap + QSA verify).
- **DeepSeek V4.1:** `dspark_fused.py` (fused 3-layer DSpark MSL — extend to `B >= 1`), `depth.py` (`confidence_head`, 12-bin `Calibrator`, fused top-64 `SparseDraftQ` MSL), `block_verify.py` (Sun et al. ICML 2024 exact block verify), `tree_dspark.py` (10–16 node dynamic tree + SpecInfer residual verify + `mtp_tree_commit`), `expert_rows.py` (chunked MMA8 MoE), `mxfp8_mma.py`, `head_mma.py`, `fast_index.py`, `oqh_prefill.py`, `packed_scales.py`, `offload_fast.py`, `ds41_native_io.mm`, `engram_cache.py`, `batch_verify.py`, `vision_cache.py`.
- **Multi-model residency:** `dynamic_offload/pool.py` (peer-model tail-layer MoE slot lending).

### 4.5 Drop-In oMLX API Compatibility (`bf-server`)
Serve on `:8000` (configurable) with bearer auth matching `~/.omlx/api_key.txt`:
- **Inference:** `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/messages` (Anthropic), `GET /v1/models`, `GET /v1/models/status` (`loaded: true` contract for `omlx-loaded-proxy`), `GET /health`.
- **Admin:** `POST /admin/api/reload`, `POST /admin/api/models/{id}/load|unload`, `PUT/PATCH /admin/api/models/{id}/settings`, `GET/PUT /admin/api/global-settings`, plus live telemetry (`/metrics` — tok/s, ms/cyc, acceptance rate, residency, KV/SSD hit rate).

---

## 5. Phased Roadmap

Each phase ends with an automated **numerical parity check** + **M5 Ultra benchmark gate** on `mac-studio` before moving on.

### Phase 0 — Skeleton, Metal Toolchain & Parity Harness
- Initialize Cargo workspace in `burger_factory/`.
- `bf-metal`: `objc2-metal` device/queue/event/heap/arena wrapper + `scripts/compile-metallib.sh` + `scripts/stage-and-build-mac.sh`.
- Verify M5 NAX `simdgroup_matrix` / NAX intrinsics compilation & bandwidth microbenchmark (`>= 950 GB/s` streaming read, matching `head_mma`).
- Parity test runner comparing Rust+Metal tensor outputs against MLX reference dumps (`bf parity`).

### Phase 1 — Qwen4-35B-A3B Vertical Slice (Solo + Prefill + DFlash 2)
- `bf-weights`: Safetensors loader + Q8 affine `.bfpack` repacker.
- Core MSL/NAX kernels: Q8 affine GEMV/GEMM (decode + prefill), Q8 `lm_head`, RMSNorm, MRoPE, Hyper-Connections (`Qwen4ExpGatedResidual`), fused GDN (`B >= 1`, mixed `gs=64/128`, in-place rollback), fused QSA indexer + sparse GQA attention, fused sorted Q8 batched MoE.
- `bf-spec`: DFlash 2 block-diffusion drafter (`draftReadsNextMix` tap) + Sun et al. block verification + context-copy proposer.
- **Gate:** Bit/rounding parity on greedy & sampled decode; solo `short_code >= 430 t/s`, `short_math >= 520 t/s`, `cold_32k <= 2.9s / >= 310 t/s`.

### Phase 2 — Continuous Batching, Radix Prefix Cache & Drop-In Server
- `bf-cache`: In-RAM radix prefix cache (KV + GDN/conv snapshots) + async SSD tier.
- `bf-engine`: Continuous batching scheduler (`B = 1..8+`), batched DFlash 2 + custom fused Q8 NAX batched MoE (`B = 4` target `<= 18 ms/cyc`).
- `bf-tokenizer` + `bf-server`: OpenAI + Anthropic streaming/tool-calling API, `/v1/models/status`, `/admin/api/*`, auth parity with oMLX.
- **Gate:** `4x_concurrent_code >= 750 t/s` (`>= 190/stream`), `cached_32k_followup TTFT <= 35 ms`, passes Hermes / `omlx-loaded-proxy` / `dsh` E2E tests.

### Phase 3 — DeepSeek V4.1 Flash (`oQ2.5h` All-Resident)
- Quant & attention kernels: `oQh` Hadamard + MXFP4/MXFP8 NAX GEMV/GEMM/MoE, MLA-DSA compression + sparse `index_select` + NAX attention/tree-attention, Engram lookup + CLOCK/LFU hot-row cache.
- Full DSpark runtime in `bf-spec`:
  - Fused 3-layer DSpark Metal kernels extended to **`B >= 1`** (closing the `B > 1` fallback gap in `omlx_mods`).
  - `confidence_head` + online `Calibrator` + online per-model latency slope estimator.
  - **Fully GPU-resident** 10–16 node dynamic tree expansion & SpecInfer verification + `mtp_tree_commit`.
  - Ragged multi-request verify (`NB <= 32`) + wide 15-token context copies.
- **Gate:** `oQ2.5h` solo code `>= 155 t/s`, thinking `>= 110 t/s`, `4x` code `>= 190 t/s`, prefill `>= 5,000 t/s`.

### Phase 4 — DeepSeek V4.1 Flash `oQ4e` SSD Offload & `MTLIOCommandQueue`
- Lossless 3-bit per-row E8M0 packed scales in `.bfpack` (`-9.75 GiB`).
- `bf-offload`: Static-arena expert slot manager targeting **`>= 0.84` residency** in 256 GB RAM, `MTLIOCommandQueue` async NVMe→GPU streaming overlapped with previous layer compute + shared/resident experts, persistent warm residency profiles, zero-thrash 2-bank transient prefill staging, and dynamic peer-model MoE slot lending (`dynamic_offload` parity).
- **Gate:** `oQ4e` residency `>= 0.84`, warm decode `>= 70 t/s`, `200K` cold prefill `<= 68s` (`>= 2,900 t/s`), `2x` concurrent `>= 100 t/s`, zero swap/jetsam under 200K load.

### Phase 5 — VLM Vision, Multi-Model Polish & Cutover
- Vision encoders (Qwen4-VL & DeepSeek-V4.1 vision tower), `image_spans` $O(1)$ prefix boundaries, per-image `VisionFeatureCache`, transparent-PNG white compositing.
- Optional recurrent-depth `loop_adapter` support & additional model architectures (e.g., ERNIE 5.5, BailingMoE V3 VL) as needed.
- Production cutover script (swap launchd/port `:8000` with instant rollback to oMLX).

---

## 6. Locked Design Decisions & Operational Rules

1. **Metal FFI layer (`bf-metal`):** Use a thin, self-contained C-ABI ObjC++ bridge (`crates/bf-metal/native/bf_metal_bridge.mm`, ~400 LoC) wrapped in a safe Rust crate. This gives immediate, zero-lag access to all Apple M5 / macOS Metal 3/4 APIs (`MTLIOCommandQueue`, `MTLSharedEvent`, `MTLHeap`, `newBufferWithBytesNoCopy`, M5 NAX `.metallib` loading) without waiting on third-party Rust crate bindings.
2. **Pristine `~/models/` directory:** Never write to, symlink inside, or modify `~/models/` (tracked by another project). All pre-repacked `.bfpack` caches, persistent residency profiles, and SSD prefix-cache tiers live strictly under `~/.cache/burger_factory/` (`packs/`, `kv_cache/`, `profiles/`).
3. **Side-by-side serving & Coding-Agent Preservation Protocol:**
   - Burger Factory binds to port **`:8001`** during Phases 1–4 while production oMLX remains on **`:8000`**.
   - **Critical rule:** `DeepSeek-V4.1-Flash` resident on oMLX `:8000` *is* our local coding agent (`dsh --profile headless`).
     - **Coding, pure-Rust unit tests, Mac Studio builds (`cargo build` + `xcrun metal`), and small GPU kernel/parity tests (`< 4 GB` VRAM):** run **without unloading DeepSeek** (checking `>= 16 GB` headroom just like `omlx_mods/tests/mac/run.sh`).
     - **Full-model Burger Factory E2E / benchmark & tight debug loops:** Evict DeepSeek on `:8000` for the test window, run full-model parity/benchmarks on `:8001`, iterate directly on small fixes/rebuilds inside that same window (avoiding repeated reload churn), and reload DeepSeek back into oMLX `:8000` (verifying `/v1/models/status` reports `loaded: true`) once the test window is done or before the next large DeepSeek coding batch. Use `scripts/with-gpu-window.sh` for unattended batch runs so restore is guaranteed via `trap`.
   - Cutover to `:8000` happens only in Phase 5 after all acceptance gates pass.
