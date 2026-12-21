# Burger Factory 2× Mac Studio M5 Ultra TB5 RDMA Cluster — Bring-Up Guide

> **Experimental:** The 2-node TP+EP RDMA cluster path is implemented and verified via in-process / loopback integration tests, but has **not yet been validated on two physical Mac Studios over Thunderbolt 5 RDMA**. Expect rough edges during initial physical bring-up.

Step-by-step operator guide for running **DeepSeek-V4.1-Flash** (`DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp`) across **2× Mac Studio M5 Ultra (256 GB UMA each, macOS 26/27+, 2× Thunderbolt 5 cables)** using Burger Factory's lossless FP32 `TP=2` Attention + `EP=2` MoE + `TP=2` LM Head distributed engine over native macOS `librdma.dylib` dual-rail RDMA.

---

## 1. Hardware Hookup

1. Use **2× certified Thunderbolt 5 cables** (short passive 0.5–1.0 m cables give lowest latency and cleanest signal integrity).
2. Connect the two cables **directly peer-to-peer** between Mac Studio 0 (`mac-studio-0`) and Mac Studio 1 (`mac-studio-1`).
3. **Important — Use Separate TB5 Controllers:** Plug the two cables into **independent rear Thunderbolt 5 controllers/ports** (for example, rear ports **1 & 2** on both Mac Studios, rather than sharing a single controller or hub). Each independent TB5 port provides a dedicated 120 Gb/s rail so `bf-rdma`'s multi-rail striping (`STRIPE_THRESHOLD_BYTES = 4096`) drives both cables simultaneously in full-duplex without controller contention.
4. Keep both Macs on your normal LAN (Ethernet/Wi-Fi) for SSH management and client API traffic to Mac Studio 0.

---

## 2. One-Time macOS RDMA Enablement (Both Mac Studios)

macOS 26/27 ships native Thunderbolt RDMA (`/usr/lib/librdma.dylib`), which must be enabled once in macOS Recovery on **each** Mac Studio:

1. Shut down the Mac Studio.
2. Press and **hold the power button** until *"Loading startup options"* appears.
3. Select **Options → Continue**, then open **Utilities → Terminal** from the menu bar.
4. Enable RDMA:
   ```bash
   rdma_ctl enable
   ```
5. Reboot normally into macOS and verify on both machines:
   ```bash
   rdma_ctl status
   # Expected output: enabled
   ```

> **Note:** Until `rdma_ctl enable` is run on both Macs, Burger Factory's `--transport auto` gracefully falls back to full-duplex `TCP_NODELAY` over the direct Thunderbolt port IP, so you can validate cluster bring-up even before enabling RDMA.

---

## 3. Direct Thunderbolt Port IPs & Device Discovery (Do NOT Use Thunderbolt Bridge!)

> **CRITICAL — Avoid the macOS Thunderbolt Bridge Pitfall:**
> Do **NOT** configure static IPs on macOS **Thunderbolt Bridge** (`bridge0`)! Assigning IPs to `Thunderbolt Bridge` (or leaving your peer-to-peer TB5 ports enslaved in `bridge0`) breaks macOS native RDMA device/link detection and silently forces Burger Factory to fall back to TCP (**~4.3× slower** than native dual-rail TB5 RDMA).

Instead, remove the direct TB5 ports from **Thunderbolt Bridge** and configure each direct Thunderbolt port interface (`enX`, paired 1-to-1 with `rdma_enX`) on its own dedicated `/24` or `/30` point-to-point subnet:

1. On **both** Mac Studios, open **System Settings → Network**:
   - Select **Thunderbolt Bridge** and delete/disable it (or click **Manage Virtual Interfaces...** and remove the rear Thunderbolt ports from the bridge).
   - Add (or verify) the individual **Thunderbolt 1** (`en2`) and **Thunderbolt 2** (`en3`) hardware interfaces as standalone network services.
2. Assign one dedicated `/24` (or `/30`) subnet per direct TB5 cable:
   - **Cable 1 (`en2` / `rdma_en2`) — primary rendezvous + Rail 0:**
     - Mac Studio 0 (`mac-studio-0`): `192.168.100.1 / 255.255.255.0` (or `/30`: `255.255.255.252`)
     - Mac Studio 1 (`mac-studio-1`): `192.168.100.2 / 255.255.255.0`
   - **Cable 2 (`en3` / `rdma_en3`) — Rail 1:**
     - Mac Studio 0 (`mac-studio-0`): `192.168.101.1 / 255.255.255.0`
     - Mac Studio 1 (`mac-studio-1`): `192.168.101.2 / 255.255.255.0`

You can configure these in **System Settings → Network → Thunderbolt 1 / Thunderbolt 2 → Details → TCP/IP → Manually**, or via `networksetup` (first check service names with `networksetup -listallnetworkservices`):

```bash
# On Mac Studio 0 (mac-studio-0):
sudo networksetup -setmanual "Thunderbolt 1" 192.168.100.1 255.255.255.0
sudo networksetup -setmanual "Thunderbolt 2" 192.168.101.1 255.255.255.0

# On Mac Studio 1 (mac-studio-1):
sudo networksetup -setmanual "Thunderbolt 1" 192.168.100.2 255.255.255.0
sudo networksetup -setmanual "Thunderbolt 2" 192.168.101.2 255.255.255.0

# Verify both direct cables from Mac Studio 0:
ping -c 3 192.168.100.2
ping -c 3 192.168.101.2
```

### macOS 15+ Local Network Privacy (`SYN_SENT` Stall Caveat)

On **macOS 15+ (Sequoia / macOS 26/27)**, macOS enforces Local Network Privacy per app/binary. Unsigned or CLI-launched binaries (such as `bf` started via SSH or a newly granted Terminal) may silently stall in TCP `SYN_SENT` when connecting to direct Thunderbolt IPs (`192.168.100.x` / `192.168.101.x`) even though `ping` succeeds!

- **Diagnosis:** While `bf worker` is trying to connect to `--coordinator-addr 192.168.100.1:29500`, run `netstat -anv -p tcp | grep 29500` on Mac Studio 1 — a stuck `SYN_SENT` socket indicates Local Network Privacy blocked the outbound TCP connection.
- **Fix:** Open **System Settings → Privacy & Security → Local Network** on both Macs and allow Local Network access for your terminal app / SSH launcher (or run a one-time interactive `bf rdma-bench` in Terminal.app so macOS prompts and records permission; codesigning the `bf` binary with an ad-hoc or local dev identity can also stabilize permission persistence across rebuilds).

### Single-RDMA-Communicator-Per-Mac Kernel Lease

macOS Thunderbolt RDMA (`librdma.dylib`) suffers **lost CQ completions** if two processes open RDMA communicators on the same Mac concurrently. To prevent silent hangs or corrupt completions, `RdmaGroup` acquires an exclusive non-blocking POSIX `flock` kernel lease on:

```text
~/.bf/rdma-communicator.lock
```

for the full lifetime of the communicator (writing `pid`, `role`, and `acquired_at_unix` JSON diagnostics into the lockfile). If a second `bf` process attempts to open RDMA on the same Mac while another communicator is active, it fails fast with `CommunicatorBusy` reporting the owning PID instead of deadlocking.

- Override lockfile path: `BF_RDMA_LEASE_PATH=/path/to/custom.lock`
- Bypass lease (only for controlled multi-rank same-host tests): `BF_RDMA_DISABLE_LEASE=1`

### Device Discovery

Next, discover the exact local `rdma_en*` interface names on both Macs (commonly `rdma_en2,rdma_en3`, though exact port indices depend on which rear TB5 ports are populated):

```bash
# From Linux or Mac Studio 0 (probes both Macs):
scripts/bf-cluster.sh probe

# Or manually on each Mac Studio:
~/burger_factory/target/release/bf rdma-bench --probe-only
```

Verify both Macs report `rdma_available: true` and **2 active `rdma_en*` devices** (`Link: ACTIVE`, `MTU: 4096`). If the device names differ from `rdma_en2,rdma_en3`, record them in `scripts/bf-cluster.env`:

```bash
cat <<'EOF' > scripts/bf-cluster.env
NODE0_HOST="mac-studio-0"
NODE1_HOST="mac-studio-1"
COORDINATOR_ADDR="192.168.100.1:29500"
RDMA_DEVICES="rdma_en2,rdma_en3"
TRANSPORT="auto"
MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp"
SERVE_PORT="8000"
MAX_SEQ_LEN="524288"
ENGRAM_CACHE_MB="32768"
EXTRA_SERVE_ARGS="--spec"
EOF
```

> **Tip:** Leaving `RDMA_DEVICES=""` tells Burger Factory to auto-discover and sort all active `rdma_en*` devices on each host.

---

## 4. Preflight Microbenchmark

Before loading a 300+ GiB model, run `bf rdma-bench` to verify:
- **Bit-exact integrity** across `all_reduce_sum_f32`, `all_reduce_sum_bf16`, `all_gather_bytes`, and `broadcast_vec` (including opposing-sign cancellation patterns across both single-rail and multi-rail striped payloads).
- **Barrier latency**, **small-message decode AllReduce latency** (`20 KiB` for `T=1`, `120 KiB` for `T=6`), and **sustained dual-rail bandwidth** (`4 MiB` and `40 MiB` prefill chunks).

### One-command launcher
```bash
scripts/bf-cluster.sh bench
# Optional: machine-readable JSON output for logging/CI:
scripts/bf-cluster.sh bench --json
```

### Manual invocation (two terminals)
```bash
# Terminal 1 — Mac Studio 1 (Rank 1):
~/burger_factory/target/release/bf rdma-bench \
  --rank 1 --world-size 2 \
  --coordinator-addr 192.168.100.1:29500 \
  --rdma-devices rdma_en2,rdma_en3 \
  --transport auto

# Terminal 2 — Mac Studio 0 (Rank 0):
~/burger_factory/target/release/bf rdma-bench \
  --rank 0 --world-size 2 \
  --coordinator-addr 192.168.100.1:29500 \
  --rdma-devices rdma_en2,rdma_en3 \
  --transport auto
```

### Expected 2× TB5 RDMA Performance Targets

| Metric | Payload | Expected (2× TB5 RDMA) | Notes |
| --- | --- | --- | --- |
| Integrity check | f32 / bf16 / gather / bcast | **PASS** (bit-exact) | Must pass before timing starts |
| `barrier` p50 | 1 B | ~5–15 µs | Single-rail RC QP exchange |
| `all_reduce_sum_f32` p50 (`T=1`) | 20 KiB (`20480 B`) | **~10–25 µs** | Dual-rail striped (`>= 4 KiB`) |
| `all_reduce_sum_f32` p50 (`T=6`) | 120 KiB (`122880 B`) | **~20–38 µs** | Speculative verify (`T=6`) |
| `all_reduce_sum_f32` BusBW | 4 MiB – 40 MiB | **~14–18+ GB/s** | Aggregate across 2× TB5 rails |
| Projected 80-AllReduce overhead (`T=1`) | 80 × 20 KiB | **< 2.0 ms / step** | 40 layers × (Attn + MoE) |
| Projected 80-AllReduce overhead (`T=6`) | 80 × 120 KiB | **< 3.0 ms / step** | Amortized across accepted tokens |

---

## 5. Model & Binary Sync

1. **Build or sync the `bf` binary** to both Mac Studios:
   ```bash
   # From a dev machine (build natively on Mac Studio 0, then copy binary or build on Mac Studio 1):
   BF_MAC_HOST=mac-studio-0 scripts/stage-and-build-mac.sh build
   BF_MAC_HOST=mac-studio-1 scripts/stage-and-build-mac.sh build

   # Or rsync the pre-built release binary directly between identical M5 Ultra Macs:
   ssh mac-studio-0 "rsync -av ~/burger_factory/target/release/bf $USER@192.168.100.2:~/burger_factory/target/release/bf"
   ```
2. **Sync the model checkpoint** over the direct Thunderbolt port IP (`192.168.100.2`) for multi-GB/s transfer:
   ```bash
   ssh mac-studio-0 "rsync -av --progress \
     ~/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp/ \
     $USER@192.168.100.2:~/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp/"
   ```
3. **Residency Profile (`.residency.json`):** You only need the `.residency.json` hotness profile on **Mac Studio 0** (`bf serve`). During startup, `sync_shard_config` resolves the frequency-balanced snake-draft `EP=2` expert placement on Rank 0 and broadcasts the exact `expert_owners` table to Rank 1 over the collective group, guaranteeing 100% shard agreement.

---

## 6. Launch & Operations

### One-Command Cluster Management

```bash
# Start Rank 1 (bf worker) + Rank 0 (bf serve) and wait for /health:
scripts/bf-cluster.sh start

# Check live PIDs, /health, /v1/models, rdma_ctl status, and wired RAM on both Macs:
scripts/bf-cluster.sh status

# Gracefully stop Rank 0 (broadcasts Shutdown to Rank 1) and verify wired RAM release:
scripts/bf-cluster.sh stop
```

### Manual Launch (Two Terminals)

```bash
# Terminal 1 — Mac Studio 1 (Rank 1 worker):
~/burger_factory/target/release/bf worker \
  --model ~/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp \
  --rank 1 --world-size 2 \
  --coordinator-addr 192.168.100.1:29500 \
  --rdma-devices rdma_en2,rdma_en3 \
  --transport auto \
  --max-seq-len 524288 \
  --engram-cache-mb 32768

# Terminal 2 — Mac Studio 0 (Rank 0 coordinator + HTTP API):
BF_ENGRAM_CACHE_ROWS=65075262 ~/burger_factory/target/release/bf serve \
  --model ~/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp \
  --host 0.0.0.0 --port 8000 \
  --rank 0 --world-size 2 \
  --coordinator-addr 192.168.100.1:29500 \
  --rdma-devices rdma_en2,rdma_en3 \
  --transport auto \
  --max-seq-len 524288 \
  --spec
```

### Memory Layout per Mac Studio (256 GiB UMA Each)

| Component | Per-Mac Footprint | Notes |
| --- | --- | --- |
| Sharded DeepSeek-V4.1-Flash weights (`TP=2` Attn + `EP=2` MoE + `TP=2` LM Head) | **~159 GiB** | **100% resident** (`0` SSD expert misses!) |
| Remaining free UMA before caches | **~97 GiB** | Abundant headroom on 256 GiB M5 Ultra |
| Engram row cache (`ENGRAM_CACHE_MB=32768`) | **32 GiB** | ~65M cached rows / table per Mac |
| KV cache + prefix cache + Metal scratch + macOS | **~65 GiB headroom** | Comfortably supports `--max-seq-len 524288` (512K) |

### Troubleshooting Quick Reference

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `backend=tcp` when `--transport auto` was requested | `rdma_ctl` disabled on one/both Macs, **Thunderbolt Bridge (`bridge0`) configured instead of direct TB5 ports**, or no active `rdma_en*` links | Run `scripts/bf-cluster.sh probe`. Remove TB5 ports from **Thunderbolt Bridge** and assign static IPs directly on `enX`/`rdma_enX` (Thunderbolt Bridge breaks RDMA detection and forces ~4.3× slower TCP fallback). If `rdma_ctl status` is `disabled`, boot into macOS Recovery and run `rdma_ctl enable` on both Macs. |
| `RDMA communicator already in use` (`CommunicatorBusy`) | Another `bf` process on the same Mac already holds `~/.bf/rdma-communicator.lock` | Check the PID reported in the error message and stop the stale process (`scripts/bf-cluster.sh stop`). Never run two RDMA communicators concurrently on the same Mac (macOS TB RDMA drops completions); only use `BF_RDMA_DISABLE_LEASE=1` for controlled same-host tests. |
| `rails=1` instead of `rails=2` | Only one TB5 cable detected, wrong `--rdma-devices` list, or cables sharing a hub | Check `bf rdma-bench --probe-only` on both Macs; confirm both cables are plugged directly into separate rear TB5 ports and both show `Link: ACTIVE`. |
| `RDMA rail count mismatch` during startup | Node 0 and Node 1 see different numbers of active `rdma_en*` ports | Check cable seating on both Macs with `bf rdma-bench --probe-only` and pass matching `--rdma-devices` lists (same rail count on both nodes). |
| Rendezvous timeout (`connect_timeout_secs`) or TCP stuck in `SYN_SENT` | **macOS 15+ Local Network Privacy blocking unsigned/CLI binary**, macOS Application Firewall blocking port `29500`, wrong `COORDINATOR_ADDR`, or direct TB interface down | Verify `ping 192.168.100.1` from Mac 1. If `ping` works but `netstat -anv -p tcp \| grep 29500` shows `SYN_SENT`, allow Local Network access in **System Settings → Privacy & Security → Local Network** on both Macs. Also check **System Settings → Network → Firewall** and confirm matching `--coordinator-addr`. |
| High wired RAM remaining after crash/stop | Orphaned `bf` process still holding Metal buffers | Run `scripts/bf-cluster.sh stop` and check `vm_stat` + `pgrep -fl 'bf '` on both Macs to verify wired memory dropped back to macOS baseline (~15–25 GiB). |
| Slow `bf rdma-bench` (`< 4 GB/s`) | Fell back to TCP over Wi-Fi/LAN or Thunderbolt Bridge instead of TB5 RDMA | Verify `backend=rdma` and `rails=2` in the benchmark header, remove TB ports from Thunderbolt Bridge, or pass `--transport rdma` to fail fast instead of falling back to TCP. |
