#!/usr/bin/env bash
# Launch the held-out evaluation on a fresh Colab GPU VM with the Colab CLI.
#
#   bash colab/run_on_colab.sh [run_evaluation.py args...]
#
# Examples:
#   bash colab/run_on_colab.sh
#   bash colab/run_on_colab.sh --smoke-test
#   bash colab/run_on_colab.sh --teams team_alpha team_beta
#
# Environment:
#   GPU=T4                       Colab accelerator
#   TIMEOUT=43200                colab run execution timeout in seconds
#   REPO=$(git remote get-url origin)
#   REF=$(git rev-parse HEAD)
#   SESSION=...                  ephemeral session name
#   REMOTE_WORKDIR=/content/fine-shit
#   DOWNLOAD=1                   keep the VM, download results.tar.gz, then stop it
#   KEEP=0                       keep the VM after the run instead of stopping it
#   ALLOW_DIRTY=0                refuse to run when the worktree differs from REF
#   ALLOW_UNPUSHED=0             refuse to run when REF is not on a remote branch
#   DRY_RUN=0                    print the colab command without allocating a VM
#   COLAB_AUTH=                  optional --auth value (oauth2 or adc)
#   HF_TOKEN=                    forwarded to the VM; read access to the private holdout repo
#   DATA_TAG=                    forwarded to the VM; overrides the config's data_artifact tag
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REPO="${REPO:-$(git remote get-url origin)}"
REF="${REF:-$(git rev-parse HEAD)}"
GPU="${GPU:-T4}"
TIMEOUT="${TIMEOUT:-43200}"
SESSION="${SESSION:-hackathon-eval-$(date +%Y%m%d-%H%M%S)}"
REMOTE_WORKDIR="${REMOTE_WORKDIR:-/content/fine-shit}"
DOWNLOAD="${DOWNLOAD:-1}"
KEEP="${KEEP:-0}"

RUN_FLAGS=()
if [ "$DOWNLOAD" = "1" ] || [ "$KEEP" = "1" ]; then
  RUN_FLAGS+=(--keep)
fi
AUTH_FLAGS=()
if [ -n "${COLAB_AUTH:-}" ]; then
  AUTH_FLAGS=(--auth="$COLAB_AUTH")
fi

# Forward judge secrets to the remote kernel. HF_TOKEN must have read access to the private
# holdout repository; DATA_TAG overrides the artifact tag from the config.
ENV_FLAGS=()
for key in HF_TOKEN DATA_TAG; do
  if [ -n "${!key:-}" ]; then
    ENV_FLAGS+=(--env "$key=${!key}")
  fi
done
DISPLAY_ENV_FLAGS=()
for key in HF_TOKEN DATA_TAG; do
  if [ -n "${!key:-}" ]; then
    case "$key" in
      HF_TOKEN) DISPLAY_ENV_FLAGS+=("--env HF_TOKEN=<redacted>") ;;
      *) DISPLAY_ENV_FLAGS+=("--env $key=${!key}") ;;
    esac
  fi
done

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "colab run --gpu $GPU --timeout $TIMEOUT ${RUN_FLAGS[*]} -s $SESSION" \
    "${DISPLAY_ENV_FLAGS[*]}" \
    "colab/run_evaluation.py $* --repo $REPO --ref $REF --workdir $REMOTE_WORKDIR"
  exit 0
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "colab CLI not found; install with: uv tool install google-colab-cli" >&2
  exit 1
fi

if [ "${ALLOW_DIRTY:-0}" != "1" ] && [ -n "$(git status --porcelain)" ]; then
  cat >&2 <<'MSG'
The worktree has uncommitted changes. `colab run` clones the repository at REF, so the
remote VM would not see them. Commit and push first, or set ALLOW_DIRTY=1 to run REF as-is.
MSG
  exit 1
fi

if [ "${ALLOW_UNPUSHED:-0}" != "1" ] && ! git branch -r --contains "$REF" 2>/dev/null | grep -q .; then
  echo "error: $REF is not contained in any remote branch; push it first or set ALLOW_UNPUSHED=1." >&2
  exit 1
fi

mkdir -p results-colab
LOG="results-colab/${SESSION}.log"

# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup() {
  if [ "$DOWNLOAD" = "1" ] && [ "$KEEP" != "1" ]; then
    colab stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

set +e
colab "${AUTH_FLAGS[@]}" run \
  --gpu "$GPU" \
  --timeout "$TIMEOUT" \
  "${RUN_FLAGS[@]}" \
  "${ENV_FLAGS[@]}" \
  -s "$SESSION" \
  colab/run_evaluation.py \
  "$@" \
  --repo "$REPO" \
  --ref "$REF" \
  --workdir "$REMOTE_WORKDIR" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
set -e

if [ "$DOWNLOAD" = "1" ]; then
  DEST="results-colab/${SESSION}"
  mkdir -p "$DEST"
  if colab download -s "$SESSION" "$REMOTE_WORKDIR/results.tar.gz" "$DEST/results.tar.gz"; then
    tar -xzf "$DEST/results.tar.gz" -C "$DEST"
    echo "results downloaded to $DEST"
  else
    echo "warning: could not download results.tar.gz; see $LOG" >&2
  fi
fi

if [ "$KEEP" = "1" ]; then
  echo "session kept: $SESSION"
  echo "stop it with: colab stop -s $SESSION"
fi

exit "$STATUS"
