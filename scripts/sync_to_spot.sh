#!/usr/bin/env bash
# Sync code between local repository and remote spot VM via env vars.
# Required env vars:
#   SPOT_HOST     e.g. ubuntu@<spot-vm-host>
#   SPOT_SSH_KEY  path to SSH private key file (falls back to SPOT_KEY if set)
# Optional env vars:
#   LOCAL_DIR     local repo directory (default: repo root containing this script)
#   REMOTE_DIR    remote repo directory (default: ~/fast-lean-kernel/)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_DIR="${LOCAL_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)/}"
REMOTE_DIR="${REMOTE_DIR:-~/fast-lean-kernel/}"
SPOT_HOST="${SPOT_HOST:-}"
SPOT_SSH_KEY="${SPOT_SSH_KEY:-${SPOT_KEY:-}}"
DIR="${1:-push}"

if [ "$DIR" != "push" ] && [ "$DIR" != "pull" ]; then
  echo "Usage: SPOT_HOST=<user@host> SPOT_SSH_KEY=<key-path> $0 [push|pull]" >&2
  exit 2
fi

if [ -z "$SPOT_HOST" ]; then
  echo "error: SPOT_HOST environment variable is required (e.g. ubuntu@<host>)" >&2
  exit 2
fi

if [ -z "$SPOT_SSH_KEY" ]; then
  echo "error: SPOT_SSH_KEY environment variable is required" >&2
  exit 2
fi

if [ ! -f "$SPOT_SSH_KEY" ]; then
  echo "error: SPOT_SSH_KEY file not found: $SPOT_SSH_KEY" >&2
  exit 2
fi

case "$SPOT_SSH_KEY" in
  *[[:space:]\'\"\`\$]*)
    echo "error: SPOT_SSH_KEY contains unsupported whitespace or shell metacharacters" >&2
    exit 2
    ;;
esac

SSH_CMD="ssh -i $SPOT_SSH_KEY -o StrictHostKeyChecking=accept-new"

if [ "$DIR" = "push" ]; then
  echo "[sync] Pushing local -> spot ($SPOT_HOST)..."
  rsync -az --exclude 'target/' --exclude '.git/' \
    -e "$SSH_CMD" \
    "$LOCAL_DIR" "$SPOT_HOST:$REMOTE_DIR"
else
  echo "[sync] Pulling spot ($SPOT_HOST) -> local mirror..."
  rsync -az --exclude 'target/' --exclude '.git/' \
    -e "$SSH_CMD" \
    "$SPOT_HOST:$REMOTE_DIR" "$LOCAL_DIR"
fi
echo "[sync] Done."
