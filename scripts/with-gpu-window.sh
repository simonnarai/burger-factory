#!/usr/bin/env bash
# Trap-guarded GPU test window for Mac Studio full-model Burger Factory benchmarks.
#
# Records the currently loaded oMLX model on :8000, unloads it for the duration
# of the command, runs the command on mac-studio, and UNCONDITIONALLY reloads
# the previous oMLX model (e.g., DeepSeek coding agent) on exit.
set -euo pipefail

REMOTE_HOST="${BF_MAC_HOST:-mac-studio}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <remote shell command to run during GPU window>" >&2
  exit 2
fi

REMOTE_CMD_B64="$(printf '%s' "$*" | base64 -w 0)"

RESTORE_ARG="${BF_RESTORE_MODEL:-}"
ssh "$REMOTE_HOST" "BF_CMD_B64='${REMOTE_CMD_B64}' BF_RESTORE_MODEL='${RESTORE_ARG}' bash -s" <<'EOF'
set -euo pipefail
ulimit -n 8192 2>/dev/null || true
CMD="$(printf '%s' "$BF_CMD_B64" | base64 -d)"
API_KEY="$(cat ~/.omlx/api_key.txt)"
BASE="http://127.0.0.1:8000"
PY="/Applications/oMLX.app/Contents/MacOS/omlx-cluster-python"

get_loaded() {
  curl -sf -H "Authorization: Bearer $API_KEY" "$BASE/v1/models/status" \
    | "$PY" -c 'import sys, json; rows = json.load(sys.stdin); rows = rows.get("models", rows) if isinstance(rows, dict) else rows; print(next((r["id"] for r in rows if r.get("loaded")), ""))' 2>/dev/null || true
}

LOADED_MODEL="$(get_loaded)"
RESTORE_MODEL="${LOADED_MODEL:-${BF_RESTORE_MODEL:-}}"
echo "[gpu-window] Previously loaded oMLX model: ${LOADED_MODEL:-<none>} (restore target: ${RESTORE_MODEL:-<none>})"

wired_gib() {
  vm_stat | awk '/Pages wired down/ { gsub(/\./, "", $4); printf "%.1f", ($4 * 16384) / (1024*1024*1024) }'
}

restore() {
  if [[ -n "$RESTORE_MODEL" ]]; then
    echo "[gpu-window] Restoring oMLX model: $RESTORE_MODEL"
    curl -sf -X POST -H "Authorization: Bearer $API_KEY" \
      "$BASE/v1/models/${RESTORE_MODEL}/load" >/dev/null || true
    for _ in $(seq 1 120); do
      NOW="$(get_loaded)"
      if [[ "$NOW" == "$RESTORE_MODEL" ]]; then
        echo "[gpu-window] Restored $RESTORE_MODEL successfully."
        return 0
      fi
      sleep 2
    done
    echo "[gpu-window] WARNING: timed out waiting for $RESTORE_MODEL to report loaded:true" >&2
  fi
}
trap restore EXIT

if [[ -n "$LOADED_MODEL" ]]; then
  echo "[gpu-window] Unloading $LOADED_MODEL from oMLX..."
  curl -sf -X POST -H "Authorization: Bearer $API_KEY" \
    "$BASE/v1/models/${LOADED_MODEL}/unload" >/dev/null
fi

# Always wait until oMLX actually releases Metal wired memory (< 30 GiB) before
# launching Burger Factory, so two 200+ GiB models can never overlap in UMA.
for i in $(seq 1 60); do
  W="$(wired_gib)"
  W_INT="${W%.*}"
  if [[ "${W_INT:-999}" -lt 30 ]]; then
    echo "[gpu-window] UMA clear: wired=${W} GiB"
    break
  fi
  if [[ "$i" -eq 60 ]]; then
    echo "[gpu-window] ERROR: wired memory still ${W} GiB after 60s — aborting to prevent OOM!" >&2
    exit 1
  fi
  sleep 1
done

bash -c "$CMD"
EOF
