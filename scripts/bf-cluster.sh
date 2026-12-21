#!/usr/bin/env bash
# Burger Factory 2-node Mac Studio M5 Ultra TB5 RDMA cluster launcher.
#
# Can be run from either a Linux workstation or directly on Mac Studio 0.
#
# Subcommands:
#   start   Start Rank 1 (`bf worker`) on NODE1_HOST and Rank 0 (`bf serve`) on NODE0_HOST
#   stop    Gracefully stop Rank 0 (broadcasts Shutdown to Rank 1), verify clean exit & wired RAM
#   status  Show PIDs, /health, /v1/models, rdma_ctl status, and vm_stat wired RAM on both nodes
#   bench   Run `bf rdma-bench` simultaneously across both Mac Studios (extra args forwarded)
#   probe   Run `bf rdma-bench --probe-only` and `rdma_ctl status` on both Mac Studios
#
# Configuration: override via environment variables or place them in `scripts/bf-cluster.env`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${BF_CLUSTER_ENV:-${SCRIPT_DIR}/bf-cluster.env}"

# Snapshot any caller-provided env overrides so they take precedence over bf-cluster.env.
_OVERRIDE_NODE0_HOST="${NODE0_HOST-}"
_OVERRIDE_NODE1_HOST="${NODE1_HOST-}"
_OVERRIDE_COORDINATOR_ADDR="${COORDINATOR_ADDR-}"
_OVERRIDE_RDMA_DEVICES="${RDMA_DEVICES-}"
_OVERRIDE_TRANSPORT="${TRANSPORT-}"
_OVERRIDE_MODEL_DIR="${MODEL_DIR-}"
_OVERRIDE_SERVE_HOST="${SERVE_HOST-}"
_OVERRIDE_SERVE_PORT="${SERVE_PORT-}"
_OVERRIDE_MAX_SEQ_LEN="${MAX_SEQ_LEN-}"
_OVERRIDE_ENGRAM_CACHE_MB="${ENGRAM_CACHE_MB-}"
_OVERRIDE_EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS-}"
_OVERRIDE_BF_BIN="${BF_BIN-}"
_OVERRIDE_LOG_DIR="${LOG_DIR-}"
_OVERRIDE_HEALTH_TIMEOUT_SECS="${HEALTH_TIMEOUT_SECS-}"

if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

# Re-apply explicit caller overrides when set.
[[ -n "$_OVERRIDE_NODE0_HOST" ]] && NODE0_HOST="$_OVERRIDE_NODE0_HOST"
[[ -n "$_OVERRIDE_NODE1_HOST" ]] && NODE1_HOST="$_OVERRIDE_NODE1_HOST"
[[ -n "$_OVERRIDE_COORDINATOR_ADDR" ]] && COORDINATOR_ADDR="$_OVERRIDE_COORDINATOR_ADDR"
[[ -n "$_OVERRIDE_RDMA_DEVICES" ]] && RDMA_DEVICES="$_OVERRIDE_RDMA_DEVICES"
[[ -n "$_OVERRIDE_TRANSPORT" ]] && TRANSPORT="$_OVERRIDE_TRANSPORT"
[[ -n "$_OVERRIDE_MODEL_DIR" ]] && MODEL_DIR="$_OVERRIDE_MODEL_DIR"
[[ -n "$_OVERRIDE_SERVE_HOST" ]] && SERVE_HOST="$_OVERRIDE_SERVE_HOST"
[[ -n "$_OVERRIDE_SERVE_PORT" ]] && SERVE_PORT="$_OVERRIDE_SERVE_PORT"
[[ -n "$_OVERRIDE_MAX_SEQ_LEN" ]] && MAX_SEQ_LEN="$_OVERRIDE_MAX_SEQ_LEN"
[[ -n "$_OVERRIDE_ENGRAM_CACHE_MB" ]] && ENGRAM_CACHE_MB="$_OVERRIDE_ENGRAM_CACHE_MB"
[[ -n "$_OVERRIDE_EXTRA_SERVE_ARGS" ]] && EXTRA_SERVE_ARGS="$_OVERRIDE_EXTRA_SERVE_ARGS"
[[ -n "$_OVERRIDE_BF_BIN" ]] && BF_BIN="$_OVERRIDE_BF_BIN"
[[ -n "$_OVERRIDE_LOG_DIR" ]] && LOG_DIR="$_OVERRIDE_LOG_DIR"
[[ -n "$_OVERRIDE_HEALTH_TIMEOUT_SECS" ]] && HEALTH_TIMEOUT_SECS="$_OVERRIDE_HEALTH_TIMEOUT_SECS"

# ---------------------------------------------------------------------------
# Cluster defaults (2x Mac Studio M5 Ultra, 256 GB UMA each, dual TB5 RDMA)
# ---------------------------------------------------------------------------
NODE0_HOST="${NODE0_HOST:-mac-studio-0}"
NODE1_HOST="${NODE1_HOST:-mac-studio-1}"
# Direct Thunderbolt port static IP on Mac Studio 0 for fast TCP rendezvous
# (do NOT configure IPs on macOS Thunderbolt Bridge / bridge0 — it breaks RDMA detection;
# see docs/RDMA_CLUSTER_SETUP.md):
COORDINATOR_ADDR="${COORDINATOR_ADDR:-192.168.100.1:29500}"
# Dual Thunderbolt 5 cables (set to "" to auto-discover all active RDMA devices):
RDMA_DEVICES="${RDMA_DEVICES-rdma_en2,rdma_en3}"
TRANSPORT="${TRANSPORT:-auto}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp}"
SERVE_HOST="${SERVE_HOST:-0.0.0.0}"
SERVE_PORT="${SERVE_PORT:-8000}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-524288}"
# 32 GiB Engram cache per Mac (taking advantage of ~97 GiB free UMA per Mac):
ENGRAM_CACHE_MB="${ENGRAM_CACHE_MB:-32768}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:---spec}"
# Path to compiled `bf` binary on each Mac Studio (`~/` expands on the target host):
BF_BIN="${BF_BIN:-~/burger_factory/target/release/bf}"
LOG_DIR="${LOG_DIR:-/tmp/bf-cluster}"
HEALTH_TIMEOUT_SECS="${HEALTH_TIMEOUT_SECS:-300}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15)

usage() {
  cat <<EOF
Usage: $(basename "$0") <start|stop|status|bench|probe> [extra bench args...]

Subcommands:
  start   Launch Rank 1 (bf worker) on NODE1_HOST and Rank 0 (bf serve) on NODE0_HOST,
          wait for /health, and print live cluster summary + log paths.
  stop    Gracefully stop Rank 0 (broadcasts Shutdown to Rank 1), ensure Rank 1 exits,
          and report vm_stat wired memory on both Mac Studios.
  status  Report PIDs, /health, /v1/models, rdma_ctl status, and vm_stat wired RAM.
  bench   Run \`bf rdma-bench\` simultaneously across both Mac Studios (extra args forwarded).
  probe   Run \`bf rdma-bench --probe-only\` and \`rdma_ctl status\` on both Mac Studios.

Environment / scripts/bf-cluster.env variables (current values):
  NODE0_HOST=${NODE0_HOST}
  NODE1_HOST=${NODE1_HOST}
  COORDINATOR_ADDR=${COORDINATOR_ADDR}
  RDMA_DEVICES=${RDMA_DEVICES}
  TRANSPORT=${TRANSPORT}
  MODEL_DIR=${MODEL_DIR}
  SERVE_HOST=${SERVE_HOST}
  SERVE_PORT=${SERVE_PORT}
  MAX_SEQ_LEN=${MAX_SEQ_LEN}
  ENGRAM_CACHE_MB=${ENGRAM_CACHE_MB}
  EXTRA_SERVE_ARGS=${EXTRA_SERVE_ARGS}
  BF_BIN=${BF_BIN}
  LOG_DIR=${LOG_DIR}
EOF
}

is_local_host() {
  local target="$1"
  local short_host
  short_host="$(hostname -s 2>/dev/null || hostname)"
  [[ "$target" == "localhost" || "$target" == "127.0.0.1" || "$target" == "$short_host" ]]
}

# Run a bash script string on `target` (locally if `target` is this host, else via SSH).
run_on() {
  local target="$1"
  local script="$2"
  if is_local_host "$target"; then
    bash -lc "$script"
  else
    ssh "${SSH_OPTS[@]}" "$target" "bash -lc $(printf '%q' "$script")"
  fi
}

# Build a shell snippet that resolves BF_BIN (expanding leading `~/`) on the target host.
resolve_bf_bin_snippet() {
  local raw_q
  raw_q="$(printf '%q' "$BF_BIN")"
  cat <<EOF
ulimit -n 8192 2>/dev/null || true
BF_BIN_RAW=${raw_q}
case "\$BF_BIN_RAW" in
  "~/"*) BF_BIN_PATH="\$HOME/\${BF_BIN_RAW#~/}" ;;
  "~")   BF_BIN_PATH="\$HOME" ;;
  *)     BF_BIN_PATH="\$BF_BIN_RAW" ;;
esac
EOF
}

vm_stat_snippet() {
  cat <<'EOF'
if command -v vm_stat >/dev/null 2>&1; then
  vm_stat | awk '
    /page size of/ {
      for (i = 1; i <= NF; i++) {
        if ($i == "of") { ps = $(i + 1) + 0 }
      }
    }
    /Pages wired down:/ { gsub(/[^0-9]/, "", $NF); wired = $NF + 0 }
    /Pages active:/     { gsub(/[^0-9]/, "", $NF); active = $NF + 0 }
    /Pages free:/       { gsub(/[^0-9]/, "", $NF); free = $NF + 0 }
    END {
      if (ps > 0) {
        printf "wired=%.2f GiB | active=%.2f GiB | free=%.2f GiB (page=%d B)\n",
          (wired * ps) / 1073741824, (active * ps) / 1073741824, (free * ps) / 1073741824, ps
      } else {
        print "vm_stat parse error"
      }
    }'
else
  echo "vm_stat unavailable (non-macOS host)"
fi
EOF
}

# Convert ENGRAM_CACHE_MB into BF_ENGRAM_CACHE_ROWS for Rank 0 `bf serve`
# (matching `bf worker --engram-cache-mb`: 264 bytes/row across 2 Engram tables).
engram_cache_rows() {
  local mb="$1"
  if [[ "$mb" =~ ^[0-9]+$ ]] && (( mb > 0 )); then
    echo $(( mb * 1024 * 1024 / (264 * 2) ))
  else
    echo ""
  fi
}

quote_args() {
  local out=""
  local a
  for a in "$@"; do
    out+=" $(printf '%q' "$a")"
  done
  printf '%s' "${out# }"
}

check_binary_on_node() {
  local host="$1"
  local label="$2"
  run_on "$host" "$(resolve_bf_bin_snippet)
if [[ ! -x \"\$BF_BIN_PATH\" ]]; then
  echo \"ERROR: ${label} (${host}) missing executable \$BF_BIN_PATH\" >&2
  echo \"Hint: run BF_MAC_HOST=${host} scripts/stage-and-build-mac.sh build\" >&2
  exit 1
fi"
}

check_not_running() {
  local host="$1"
  local pid_file="$2"
  local label="$3"
  local pid_q
  pid_q="$(printf '%q' "$pid_file")"
  run_on "$host" "
if [[ -f ${pid_q} ]]; then
  pid=\$(cat ${pid_q} 2>/dev/null || true)
  if [[ -n \"\$pid\" ]] && kill -0 \"\$pid\" 2>/dev/null; then
    echo \"ERROR: ${label} already running on ${host} (PID \$pid). Run '$(basename "$0") stop' first.\" >&2
    exit 1
  fi
fi"
}

cmd_probe() {
  local host label
  for pair in "Rank 0:${NODE0_HOST}" "Rank 1:${NODE1_HOST}"; do
    label="${pair%%:*}"
    host="${pair#*:}"
    echo "============================================================"
    echo "[${label}] ${host}"
    echo "============================================================"
    run_on "$host" "$(resolve_bf_bin_snippet)
if command -v rdma_ctl >/dev/null 2>&1; then
  echo \"rdma_ctl status: \$(rdma_ctl status 2>&1 || true)\"
else
  echo \"rdma_ctl status: unavailable\"
fi
if command -v ifconfig >/dev/null 2>&1; then
  bridge_info=\$(ifconfig bridge0 2>/dev/null || true)
  if [[ -n \"\$bridge_info\" ]] && grep -q 'inet ' <<<\"\$bridge_info\"; then
    echo \"WARNING: bridge0 (Thunderbolt Bridge) has an IPv4 address configured!\" >&2
    echo \"WARNING: Thunderbolt Bridge breaks macOS RDMA detection (~4.3x slower TCP fallback).\" >&2
    echo \"WARNING: Remove TB5 ports from Thunderbolt Bridge and assign IPs on direct enX/rdma_enX interfaces (see docs/RDMA_CLUSTER_SETUP.md).\" >&2
  fi
fi
lease_file=\"\${BF_RDMA_LEASE_PATH:-\$HOME/.bf/rdma-communicator.lock}\"
if [[ -f \"\$lease_file\" ]]; then
  echo \"RDMA lease file (\$lease_file): \$(tr '\n' ' ' < \"\$lease_file\" 2>/dev/null || true)\"
fi
if [[ -x \"\$BF_BIN_PATH\" ]]; then
  \"\$BF_BIN_PATH\" rdma-bench --probe-only
else
  echo \"WARNING: \$BF_BIN_PATH not found on ${host}; skipping bf rdma-bench --probe-only\" >&2
fi"
    echo
  done
}

cmd_bench() {
  check_binary_on_node "$NODE0_HOST" "Node 0"
  check_binary_on_node "$NODE1_HOST" "Node 1"

  local common_flags=(
    --world-size 2
    --coordinator-addr "$COORDINATOR_ADDR"
    --transport "$TRANSPORT"
  )
  if [[ -n "$RDMA_DEVICES" ]]; then
    common_flags+=(--rdma-devices "$RDMA_DEVICES")
  fi

  local r0_args=(rdma-bench --rank 0 "${common_flags[@]}" "$@")
  local r1_args=(rdma-bench --rank 1 "${common_flags[@]}" "$@")
  local r0_q r1_q
  r0_q="$(quote_args "${r0_args[@]}")"
  r1_q="$(quote_args "${r1_args[@]}")"

  local r1_pid=""
  cleanup_bench() {
    if [[ -n "$r1_pid" ]] && kill -0 "$r1_pid" 2>/dev/null; then
      kill "$r1_pid" 2>/dev/null || true
    fi
  }
  trap cleanup_bench EXIT INT TERM

  echo "[cluster] Starting bf rdma-bench: Rank 0 on ${NODE0_HOST}, Rank 1 on ${NODE1_HOST} (coordinator=${COORDINATOR_ADDR}, transport=${TRANSPORT})" >&2

  run_on "$NODE1_HOST" "$(resolve_bf_bin_snippet)
exec \"\$BF_BIN_PATH\" ${r1_q}" &
  r1_pid=$!

  local r0_rc=0
  run_on "$NODE0_HOST" "$(resolve_bf_bin_snippet)
exec \"\$BF_BIN_PATH\" ${r0_q}" || r0_rc=$?

  local r1_rc=0
  wait "$r1_pid" || r1_rc=$?
  r1_pid=""
  trap - EXIT INT TERM

  if (( r0_rc != 0 || r1_rc != 0 )); then
    echo "ERROR: bf rdma-bench failed (rank0_rc=${r0_rc}, rank1_rc=${r1_rc})" >&2
    exit 1
  fi
}

cmd_start() {
  check_binary_on_node "$NODE0_HOST" "Node 0"
  check_binary_on_node "$NODE1_HOST" "Node 1"

  local r0_pid_file="${LOG_DIR}/bf-serve-rank0.pid"
  local r0_log_file="${LOG_DIR}/bf-serve-rank0.log"
  local r1_pid_file="${LOG_DIR}/bf-worker-rank1.pid"
  local r1_log_file="${LOG_DIR}/bf-worker-rank1.log"

  check_not_running "$NODE0_HOST" "$r0_pid_file" "Rank 0 (bf serve)"
  check_not_running "$NODE1_HOST" "$r1_pid_file" "Rank 1 (bf worker)"

  local worker_args=(
    worker
    --model "$MODEL_DIR"
    --rank 1
    --world-size 2
    --coordinator-addr "$COORDINATOR_ADDR"
    --transport "$TRANSPORT"
    --max-seq-len "$MAX_SEQ_LEN"
  )
  if [[ -n "$RDMA_DEVICES" ]]; then
    worker_args+=(--rdma-devices "$RDMA_DEVICES")
  fi
  if [[ -n "$ENGRAM_CACHE_MB" ]] && (( ENGRAM_CACHE_MB > 0 )); then
    worker_args+=(--engram-cache-mb "$ENGRAM_CACHE_MB")
  fi

  local serve_args=(
    serve
    --model "$MODEL_DIR"
    --host "$SERVE_HOST"
    --port "$SERVE_PORT"
    --rank 0
    --world-size 2
    --coordinator-addr "$COORDINATOR_ADDR"
    --transport "$TRANSPORT"
    --max-seq-len "$MAX_SEQ_LEN"
  )
  if [[ -n "$RDMA_DEVICES" ]]; then
    serve_args+=(--rdma-devices "$RDMA_DEVICES")
  fi
  if [[ -n "$EXTRA_SERVE_ARGS" ]]; then
    local extra_arr=()
    # shellcheck disable=SC2206
    read -r -a extra_arr <<< "$EXTRA_SERVE_ARGS"
    serve_args+=("${extra_arr[@]}")
  fi

  local worker_q serve_q log_dir_q r0_pid_q r0_log_q r1_pid_q r1_log_q engram_rows
  worker_q="$(quote_args "${worker_args[@]}")"
  serve_q="$(quote_args "${serve_args[@]}")"
  log_dir_q="$(printf '%q' "$LOG_DIR")"
  r0_pid_q="$(printf '%q' "$r0_pid_file")"
  r0_log_q="$(printf '%q' "$r0_log_file")"
  r1_pid_q="$(printf '%q' "$r1_pid_file")"
  r1_log_q="$(printf '%q' "$r1_log_file")"
  engram_rows="$(engram_cache_rows "$ENGRAM_CACHE_MB")"

  echo "[cluster] Starting Rank 1 (bf worker) on ${NODE1_HOST} ..."
  local r1_pid
  r1_pid="$(run_on "$NODE1_HOST" "$(resolve_bf_bin_snippet)
mkdir -p ${log_dir_q}
nohup \"\$BF_BIN_PATH\" ${worker_q} > ${r1_log_q} 2>&1 < /dev/null &
pid=\$!
echo \"\$pid\" > ${r1_pid_q}
echo \"\$pid\"")"
  echo "[cluster] Rank 1 launched (PID ${r1_pid}, log: ${NODE1_HOST}:${r1_log_file})"

  echo "[cluster] Starting Rank 0 (bf serve) on ${NODE0_HOST} ..."
  local engram_env=""
  if [[ -n "$engram_rows" ]]; then
    engram_env="export BF_ENGRAM_CACHE_ROWS=${engram_rows}"
  fi
  local r0_pid
  r0_pid="$(run_on "$NODE0_HOST" "$(resolve_bf_bin_snippet)
mkdir -p ${log_dir_q}
${engram_env}
nohup \"\$BF_BIN_PATH\" ${serve_q} > ${r0_log_q} 2>&1 < /dev/null &
pid=\$!
echo \"\$pid\" > ${r0_pid_q}
echo \"\$pid\"")"
  echo "[cluster] Rank 0 launched (PID ${r0_pid}, log: ${NODE0_HOST}:${r0_log_file})"

  echo "[cluster] Polling http://${NODE0_HOST}:${SERVE_PORT}/health (timeout=${HEALTH_TIMEOUT_SECS}s) ..."
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT_SECS ))
  local health_json=""
  while (( $(date +%s) < deadline )); do
    if health_json="$(run_on "$NODE0_HOST" "curl -fsS --max-time 2 http://127.0.0.1:${SERVE_PORT}/health" 2>/dev/null)"; then
      break
    fi
    # Fail fast if either process died during startup.
    if ! run_on "$NODE0_HOST" "kill -0 ${r0_pid} 2>/dev/null"; then
      echo "ERROR: Rank 0 (bf serve, PID ${r0_pid}) exited during startup! Last 40 log lines:" >&2
      run_on "$NODE0_HOST" "tail -n 40 ${r0_log_q} 2>/dev/null || true" >&2
      exit 1
    fi
    if ! run_on "$NODE1_HOST" "kill -0 ${r1_pid} 2>/dev/null"; then
      echo "ERROR: Rank 1 (bf worker, PID ${r1_pid}) exited during startup! Last 40 log lines:" >&2
      run_on "$NODE1_HOST" "tail -n 40 ${r1_log_q} 2>/dev/null || true" >&2
      exit 1
    fi
    sleep 2
  done

  if [[ -z "$health_json" ]]; then
    echo "ERROR: Timed out after ${HEALTH_TIMEOUT_SECS}s waiting for /health on ${NODE0_HOST}:${SERVE_PORT}" >&2
    echo "Check logs: ${NODE0_HOST}:${r0_log_file} and ${NODE1_HOST}:${r1_log_file}" >&2
    exit 1
  fi

  echo
  echo "=== Burger Factory 2-Node Cluster READY ==="
  echo "  API endpoint:    http://${NODE0_HOST}:${SERVE_PORT}"
  echo "  Health:          ${health_json}"
  echo "  Rank 0 (serve):  ${NODE0_HOST} (PID ${r0_pid}) | log: ${r0_log_file}"
  echo "  Rank 1 (worker): ${NODE1_HOST} (PID ${r1_pid}) | log: ${r1_log_file}"
  echo "  Coordinator:     ${COORDINATOR_ADDR} (transport=${TRANSPORT}, rdma_devices=${RDMA_DEVICES:-auto})"
  echo "  Model:           ${MODEL_DIR}"
  echo "  Context / Cache: max_seq_len=${MAX_SEQ_LEN}, engram_cache_mb=${ENGRAM_CACHE_MB} MiB/node"
}

cmd_stop() {
  local r0_pid_file="${LOG_DIR}/bf-serve-rank0.pid"
  local r1_pid_file="${LOG_DIR}/bf-worker-rank1.pid"
  local r0_pid_q r1_pid_q
  r0_pid_q="$(printf '%q' "$r0_pid_file")"
  r1_pid_q="$(printf '%q' "$r1_pid_file")"

  echo "[cluster] Stopping Rank 0 (bf serve) on ${NODE0_HOST} (broadcasts Shutdown to Rank 1) ..."
  run_on "$NODE0_HOST" "
if [[ -f ${r0_pid_q} ]]; then
  pid=\$(cat ${r0_pid_q} 2>/dev/null || true)
  if [[ -n \"\$pid\" ]] && kill -0 \"\$pid\" 2>/dev/null; then
    kill -TERM \"\$pid\" 2>/dev/null || true
    for _ in \$(seq 1 20); do
      kill -0 \"\$pid\" 2>/dev/null || break
      sleep 1
    done
    if kill -0 \"\$pid\" 2>/dev/null; then
      echo \"[node0] PID \$pid still alive after 20s; sending SIGKILL\" >&2
      kill -KILL \"\$pid\" 2>/dev/null || true
    fi
    echo \"[node0] Rank 0 (PID \$pid) stopped.\"
  else
    echo \"[node0] Rank 0 not running (stale pid file).\"
  fi
  rm -f ${r0_pid_q}
else
  echo \"[node0] No PID file at ${r0_pid_file}.\"
fi"

  echo "[cluster] Ensuring Rank 1 (bf worker) exited cleanly on ${NODE1_HOST} ..."
  run_on "$NODE1_HOST" "
if [[ -f ${r1_pid_q} ]]; then
  pid=\$(cat ${r1_pid_q} 2>/dev/null || true)
  if [[ -n \"\$pid\" ]] && kill -0 \"\$pid\" 2>/dev/null; then
    for _ in \$(seq 1 10); do
      kill -0 \"\$pid\" 2>/dev/null || break
      sleep 1
    done
    if kill -0 \"\$pid\" 2>/dev/null; then
      echo \"[node1] Rank 1 (PID \$pid) still alive; sending SIGTERM ...\"
      kill -TERM \"\$pid\" 2>/dev/null || true
      for _ in \$(seq 1 10); do
        kill -0 \"\$pid\" 2>/dev/null || break
        sleep 1
      done
    fi
    if kill -0 \"\$pid\" 2>/dev/null; then
      echo \"[node1] Rank 1 (PID \$pid) stuck; sending SIGKILL\" >&2
      kill -KILL \"\$pid\" 2>/dev/null || true
    fi
    echo \"[node1] Rank 1 (PID \$pid) stopped.\"
  else
    echo \"[node1] Rank 1 already exited cleanly.\"
  fi
  rm -f ${r1_pid_q}
else
  echo \"[node1] No PID file at ${r1_pid_file}.\"
fi"

  echo "[cluster] Post-stop wired memory check (vm_stat):"
  echo -n "  ${NODE0_HOST}: "
  run_on "$NODE0_HOST" "$(vm_stat_snippet)"
  echo -n "  ${NODE1_HOST}: "
  run_on "$NODE1_HOST" "$(vm_stat_snippet)"
}

cmd_status() {
  local r0_pid_file="${LOG_DIR}/bf-serve-rank0.pid"
  local r1_pid_file="${LOG_DIR}/bf-worker-rank1.pid"
  local r0_pid_q r1_pid_q
  r0_pid_q="$(printf '%q' "$r0_pid_file")"
  r1_pid_q="$(printf '%q' "$r1_pid_file")"

  echo "=== Burger Factory Cluster Status ==="
  echo "--- Rank 0 (${NODE0_HOST}) ---"
  run_on "$NODE0_HOST" "
if [[ -f ${r0_pid_q} ]]; then
  pid=\$(cat ${r0_pid_q} 2>/dev/null || true)
  if [[ -n \"\$pid\" ]] && kill -0 \"\$pid\" 2>/dev/null; then
    echo \"PID:       \$pid (RUNNING)\"
    ps -p \"\$pid\" -o pid,etime,%cpu,rss,command | tail -n +2
  else
    echo \"PID:       \$pid (NOT RUNNING / stale pidfile)\"
  fi
else
  echo \"PID:       (no cluster pidfile; checking bf serve processes)\"
  pgrep -fl 'bf serve' || echo '  none'
fi
if command -v rdma_ctl >/dev/null 2>&1; then
  echo \"rdma_ctl:  \$(rdma_ctl status 2>&1 || true)\"
else
  echo \"rdma_ctl:  unavailable\"
fi
echo -n \"vm_stat:   \"
$(vm_stat_snippet)
if health=\$(curl -fsS --max-time 3 http://127.0.0.1:${SERVE_PORT}/health 2>/dev/null); then
  echo \"/health:   \$health\"
else
  echo \"/health:   unreachable on 127.0.0.1:${SERVE_PORT}\"
fi
if models=\$(curl -fsS --max-time 3 http://127.0.0.1:${SERVE_PORT}/v1/models 2>/dev/null); then
  echo \"/v1/models: \$models\"
else
  echo \"/v1/models: unreachable (or auth required)\"
fi"

  echo
  echo "--- Rank 1 (${NODE1_HOST}) ---"
  run_on "$NODE1_HOST" "
if [[ -f ${r1_pid_q} ]]; then
  pid=\$(cat ${r1_pid_q} 2>/dev/null || true)
  if [[ -n \"\$pid\" ]] && kill -0 \"\$pid\" 2>/dev/null; then
    echo \"PID:       \$pid (RUNNING)\"
    ps -p \"\$pid\" -o pid,etime,%cpu,rss,command | tail -n +2
  else
    echo \"PID:       \$pid (NOT RUNNING / stale pidfile)\"
  fi
else
  echo \"PID:       (no cluster pidfile; checking bf worker processes)\"
  pgrep -fl 'bf worker' || echo '  none'
fi
if command -v rdma_ctl >/dev/null 2>&1; then
  echo \"rdma_ctl:  \$(rdma_ctl status 2>&1 || true)\"
else
  echo \"rdma_ctl:  unavailable\"
fi
echo -n \"vm_stat:   \"
$(vm_stat_snippet)"
}

SUBCMD="${1:-help}"
shift || true

case "$SUBCMD" in
  start)  cmd_start "$@" ;;
  stop)   cmd_stop "$@" ;;
  status) cmd_status "$@" ;;
  bench)  cmd_bench "$@" ;;
  probe)  cmd_probe "$@" ;;
  help|-h|--help) usage ;;
  *)
    echo "Unknown subcommand: ${SUBCMD}" >&2
    usage >&2
    exit 2
    ;;
esac
