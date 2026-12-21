# Burger Factory

Native **Rust + Metal 4 / NAX** inference engine for Apple Silicon, built for **DeepSeek-V4.1** (LLM + Vision) and co-resident **Nemotron-3.5-Transcribe** (ASR + speaker diarization + word timestamps), exposing an OpenAI-, Anthropic-, and oMLX-compatible HTTP server.

> **Release status (`v0.1.0` alpha):** Hardware-verified on **Apple M5 Ultra (256 GiB UMA, macOS 26/27+)**. See [Scope & Current Limitations](#scope--current-limitations) before deploying on other hardware or models.

---

## Highlights

- **100% lossless decoding (`TVD = 0`):** Exact speculative verification (DSpark MTP + context-copy + tree verification) with zero distribution approximation.
- **Native Metal 4 / NAX kernels:** Custom MSL 4.0 shaders (`metal/`) for MXFP4/oQ4e MoE with packed 3-bit E8M0 scales, MLA-DSA sparse attention, layer-major CED prefill superchunks, Hyper-Connections, Engram SSD tables, and ModelOpt NVFP4/FP8 + Mamba-2 for Nemotron.
- **Dynamic UMA residency & SSD expert offloading:** Automatically plans per-layer resident expert budgets against `MTLDevice.recommendedMaxWorkingSetSize`, streams cold experts via `MTLIOCommandQueue`, and supports learned `.residency.json` hotness profiles and live online rebalancing.
- **Zero-churn multi-guest co-residency:** Dynamically lends concentrated expert slots from the primary DeepSeek model to load co-resident guest models (such as Nemotron-3.5-Transcribe) on demand, then restores capacity lazily with zero memory-pressure spikes when unloaded.
- **Full API + real-time telemetry:** Drop-in OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/audio/transcriptions`), Anthropic (`/v1/messages`), and oMLX-compatible model lifecycle & live telemetry endpoints (`/health`, `/api/status`, `/admin/api/activity`, `/v1/models/status`).

---

## Hardware & Software Requirements

- **Apple Silicon M5 series** with Metal 4 / NAX support (`MTLGPUFamilyMetal4`) — tested on **Mac Studio M5 Ultra (256 GiB UMA)**.
- **macOS 26.0+** (tested on macOS 27.2.1) with Xcode Command Line Tools (`xcrun metal`).
- **Rust toolchain** (Edition 2024 / Rust 1.85+).
- Optional: `ffmpeg` (or macOS `afconvert`, built-in) for transcoding non-WAV audio inputs (`m4a`, `mp3`, `opus`, etc.) on `/v1/audio/transcriptions`.

### Supported Models

| Role | Model Architecture | Checkpoint Format |
| --- | --- | --- |
| Primary LLM / VLM | `deepseek_v41_text` (DeepSeek-V4.1-Flash + Vision + DSpark MTP + Engram) | MXFP4 / `oQ4e` safetensors |
| Co-resident STT guest | `nemo_speechlm` / `nemotron_transcribe` (Nemotron-3.5-Transcribe-30B-A4B) | ModelOpt NVFP4 / FP8 safetensors + embedded SentencePiece + Sortformer AOSC |

---

## Building from Source

```bash
cargo build --release --bin bf
```

Run the workspace test suite (pure-Rust unit + server integration tests run on both macOS and Linux):

```bash
cargo test --workspace
```

---

## Quickstart

### 1. Start the HTTP Server

```bash
./target/release/bf serve \
  --model /path/to/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp \
  --host 127.0.0.1 \
  --port 8000 \
  --max-seq-len 524288 \
  --spec
```

Key flags:
- `--host` / `--port`: Bind address (defaults to `127.0.0.1:8001`). When binding to a non-loopback address (e.g. `--host 0.0.0.0`), configure authentication via `--api-key`, `BF_API_KEY`, `OMLX_API_KEY`, or `~/.omlx/api_key.txt`.
- `--spec`: Enable lossless DSpark + context-copy + tree speculative decoding.
- `--residency <0.0..=1.0>`: Override automatic expert residency fraction (omit for auto UMA sizing).
- `--models-dir <dir>`: Directory scanned for co-resident guest models (defaults to the parent directory of `--model`).
- `--guest-lend-gb <GiB>`: Override automatic dynamic expert-lending budget when loading a co-resident guest model.
- `--mock`: Start the server with an in-memory mock backend for API/client testing without loading weights.

### 2. Local CLI Inference & Transcription

```bash
# Single-turn generation
./target/release/bf generate \
  --model /path/to/DeepSeek-V4.1-Flash \
  --prompt "Explain Metal 4 NAX tensor operations." \
  --spec

# Standalone speech-to-text with speaker diarization + word timestamps
./target/release/bf transcribe \
  --model /path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 \
  --audio meeting.wav \
  --diarize \
  --word-timestamps
```

---

## HTTP API & Live Telemetry

All routes except `GET /health` enforce `Authorization: Bearer <key>` or `x-api-key: <key>` when an API key is configured.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (SSE streaming, vision images, DSML tool calls, thinking/reasoning) |
| `POST /v1/completions` | OpenAI Text Completions (streaming & non-streaming) |
| `POST /v1/messages` | Anthropic Messages API (streaming, tool use, thinking blocks, vision) |
| `POST /v1/messages/count_tokens` | Exact prompt token counting |
| `POST /v1/audio/transcriptions` | OpenAI/oMLX multipart STT (`json`, `verbose_json`, `diarized_json`, `text`, `word_timestamps`, `prompt` hotword biasing; auto-loads co-resident Nemotron) |
| `GET /v1/models` | OpenAI model list (primary + discovered co-resident models) |
| `GET /v1/models/status` | Per-model residency, memory (`memory_gb`, `lent_gb`), context length, `engine_type`, `is_loading`, `active_requests` |
| `POST /v1/models/{id}/load` & `/unload` | Dynamic model lifecycle (also aliased at `/admin/api/models/{id}/load\|unload`) |
| `GET /health` | Unauthenticated health check (`engine: "burger_factory"`, `loaded_models`, `active_requests`, `models_loading`, `ceiling_bytes`, `model_memory_bytes`, `engine_pool`) |
| `GET /api/status` | oMLX-compatible + BF telemetry (`model_memory_used`, `model_memory_max`, `avg_generation_tps`, `avg_prefill_tps`, `last_*_tps`, `total_*`, `prefix_cache_hit_rate`, `spec_tok_per_cycle`, `spec_accept_rate`, `residency`, `lent_bytes`) |
| `GET /admin/api/activity` | Sub-millisecond live per-request activity feed (`active_models.models[].{generating, prefilling, waiting}` with per-step `generated_tokens` and live chunk/layer prefill `speed`) |
| `POST /v1/tokenize` & `/v1/detokenize` | Tokenizer endpoints (also aliased at `/tokenize`, `/detokenize`) |

---

## Measured Performance (Apple M5 Ultra, 256 GiB UMA)

Observed on a single Mac Studio M5 Ultra serving `DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp` (`315/384` resident experts = `82.0%`, `231.17 GiB` wired, `512K` context):

- **Long-context decode (0–250K solo):** ~`67.6 tok/s` (`53.4 ms/step`), holding ~`73.5 tok/s` at `350K–404K` context with `99.6%` radix prefix cache hit rate on multi-turn agentic sessions.
- **Co-resident Nemotron-3.5-Transcribe-30B-A4B-NVFP4:** `104 tok/s` with MTP speculative decoding (`RTFx ~13.5×` on audio), ~`6–7 s` on-demand co-resident load (`26 GiB` lent from DeepSeek), and ~`1–4 s` clean unload + lazy restore.
- **Telemetry endpoints (`/api/status`, `/admin/api/activity`):** `0.4–1.6 ms` response latency even during 190K-token GPU prefills.

---

## Scope & Current Limitations

- **M5 / macOS 26+ Metal 4 requirement:** Shaders target `MTLLanguageVersion4_0` and Apple M5 NAX primitives. Pre-M5 Macs (M1–M4) and smaller RAM configurations (64/128 GB) have not been hardware-tested.
- **Focused model support:** Only DeepSeek-V4.1 checkpoints (primary) and Nemotron-3.5-Transcribe (co-resident STT guest) are currently implemented.
- **One primary LLM per process:** Co-resident guest models load and unload dynamically, while swapping the primary LLM requires restarting `bf serve`.
- **2× M5 Ultra Thunderbolt 5 RDMA cluster (Experimental):** The distributed `TP=2` + `EP=2` engine (`bf-rdma`, `bf worker`, `bf rdma-bench`, [docs/RDMA_CLUSTER_SETUP.md](docs/RDMA_CLUSTER_SETUP.md)) is implemented and loopback-tested, but has **not yet been validated on two physical Mac Studios**.

---

## Workspace Layout

| Crate | Role |
| --- | --- |
| `bf-metal` | Objective-C++ / Rust Metal 4 + `MTLIOCommandQueue` + `MTLResidencySet` bridge |
| `bf-rdma` | Experimental dual-rail macOS `librdma.dylib` + TCP fallback collective transport |
| `bf-weights` | Zero-copy mmap safetensors loader, `config.json` parser, packed 3-bit E8M0 scale repacking |
| `bf-cache` | Radix prefix tree & paged KV/SSD cache management |
| `bf-offload` | Per-layer expert slot table, TinyLFU residency manager, async SSD staging, `.residency.json` profiles |
| `bf-spec` | Lossless block & tree speculative verification, DSpark depth scheduling, context-copy proposer |
| `bf-models` | DeepSeek-V4.1 (LLM, Vision, DSpark, Engram, CED) and Nemotron-3.5-Transcribe (ASR, Sortformer AOSC, CTC) |
| `bf-engine` | Continuous batching scheduler, prefix KV store, speculative execution loop, live telemetry hooks |
| `bf-tokenizer` | Native tokenizer, DeepSeek DSML chat/tool templates, thinking tags, Engram compressed vocab |
| `bf-server` | Axum HTTP/SSE server (OpenAI, Anthropic, oMLX admin, multipart audio, live telemetry) |
| `bf-cli` | `bf` binary (`serve`, `generate`, `transcribe`, `worker`, `rdma-bench`, `info`, `bench-bw`, `parity`) |

See [SPEC.md](SPEC.md) for deeper architectural notes and [docs/DEEPSEEK_V41_MATH.md](docs/DEEPSEEK_V41_MATH.md) for the DeepSeek-V4.1 tensor and math reference.

---

## License

[MIT](LICENSE)
