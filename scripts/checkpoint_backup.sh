#!/usr/bin/env bash
# One-shot pause/handoff checkpoint script:
# 1. Pull latest code from spot VM via SPOT_HOST / SPOT_SSH_KEY (unless --local-only)
# 2. Record git status / branch snapshot into docs/CHECKPOINT_LOG.md
# 3. Commit ONLY docs/CHECKPOINT_LOG.md locally (never git add -A or git push --all)
set -euo pipefail

LOCAL_ONLY=0
if [ "${1:-}" = "--local-only" ]; then
  LOCAL_ONLY=1
  shift
fi

REASON="${1:-manual checkpoint}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SPOT_HOST="${SPOT_HOST:-}"
SPOT_SSH_KEY="${SPOT_SSH_KEY:-${SPOT_KEY:-}}"
TS="$(date '+%Y-%m-%d %H:%M:%S %Z')"

if [ "$LOCAL_ONLY" -eq 0 ]; then
  if [ -z "$SPOT_HOST" ] || [ -z "$SPOT_SSH_KEY" ]; then
    echo "error: SPOT_HOST and SPOT_SSH_KEY environment variables are required (or pass --local-only)" >&2
    exit 2
  fi
  if [ ! -f "$SPOT_SSH_KEY" ]; then
    echo "error: SPOT_SSH_KEY file not found: $SPOT_SSH_KEY" >&2
    exit 2
  fi
fi

cd "$REPO"

if [ "$LOCAL_ONLY" -eq 0 ]; then
  echo "[checkpoint] 1/3 Pulling latest work from spot VM if reachable..."
  if ssh -i "$SPOT_SSH_KEY" -o ConnectTimeout=5 -o BatchMode=yes "$SPOT_HOST" "test -d ~/fast-lean-kernel" 2>/dev/null; then
    SPOT_HOST="$SPOT_HOST" SPOT_SSH_KEY="$SPOT_SSH_KEY" LOCAL_DIR="$REPO/" \
      bash "$REPO/scripts/sync_to_spot.sh" pull
  else
    echo "[checkpoint] Spot VM unreachable or not initialized; backing up local mirror."
  fi
else
  echo "[checkpoint] 1/3 Skipping spot VM pull (--local-only)."
fi

echo "[checkpoint] 2/3 Recording checkpoint metadata..."
cat >> "$REPO/docs/CHECKPOINT_LOG.md" << EOF

## Checkpoint @ $TS
- **Reason**: $REASON
- **Branch**: $(git rev-parse --abbrev-ref HEAD)
- **HEAD**: $(git rev-parse --short HEAD 2>/dev/null || echo 'initial')
- **Modified files**:
\`\`\`
$(git status --short)
\`\`\`
EOF

git add -- docs/CHECKPOINT_LOG.md
if ! git diff --cached --quiet -- docs/CHECKPOINT_LOG.md; then
  git commit --only docs/CHECKPOINT_LOG.md -m "[Chore]: 自动留档备份 - $REASON ($TS)"
fi

echo "[checkpoint] 3/3 Local checkpoint committed safely at $REPO."
if [ "${CHECKPOINT_PUSH:-0}" = "1" ]; then
  if git remote get-url origin >/dev/null 2>&1; then
    BRANCH="$(git rev-parse --abbrev-ref HEAD)"
    git push origin "$BRANCH" && echo "[checkpoint] Pushed current branch ($BRANCH) to origin."
  else
    echo "[checkpoint] No git remote 'origin' configured; skipping push."
  fi
else
  echo "[checkpoint] Push skipped by default (set CHECKPOINT_PUSH=1 to push current branch only)."
fi
