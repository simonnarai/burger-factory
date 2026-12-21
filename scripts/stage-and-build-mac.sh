#!/usr/bin/env bash
# Stage burger_factory/ to mac-studio:~/burger_factory and build (or test) natively.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BF_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_HOST="${BF_MAC_HOST:-mac-studio}"
REMOTE_DIR="${BF_REMOTE_DIR:-~/burger_factory}"

rsync -az --delete \
  --exclude 'target/' \
  --exclude '.git/' \
  --exclude '*.log' \
  "$BF_ROOT/" "${REMOTE_HOST}:${REMOTE_DIR}/"

MODE="${1:-build}"
shift || true

REMOTE_ENV='ulimit -n 8192 2>/dev/null || true; export PATH="$HOME/.cargo/bin:$PATH"; if ! xcrun --sdk macosx --show-sdk-path >/dev/null 2>&1; then export DEVELOPER_DIR=/Library/Developer/CommandLineTools; fi'

case "$MODE" in
  stage)
    echo "Staged burger_factory/ to ${REMOTE_HOST}:${REMOTE_DIR}"
    ;;
  build)
    ssh "$REMOTE_HOST" "${REMOTE_ENV}; cd ${REMOTE_DIR} && cargo build --release $*"
    ;;
  test)
    ssh "$REMOTE_HOST" "${REMOTE_ENV}; cd ${REMOTE_DIR} && cargo test --release $*"
    ;;
  run)
    ssh "$REMOTE_HOST" "${REMOTE_ENV}; cd ${REMOTE_DIR} && cargo run --release -- $*"
    ;;
  *)
    echo "Usage: $0 [stage|build|test|run] [extra args...]" >&2
    exit 2
    ;;
esac
