#!/usr/bin/env bash
# The thin in-VM wrapper called by colab/run_evaluation.py; it also works on a local GPU.
#
#   bash colab/run_eval.sh validate <submission.yaml>
#   bash colab/run_eval.sh validate-all
#   bash colab/run_eval.sh baseline  [--smoke-test] [--force]
#   bash colab/run_eval.sh run <team_id> [--smoke-test] [--force]
#   bash colab/run_eval.sh run-all   [--smoke-test] [--force] [--continue-on-error]
#   bash colab/run_eval.sh leaderboard
#
# Always uses configs/challenge.colab-t4.yaml; override with CONFIG=... and OUTPUT_DIR=...
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-configs/challenge.colab-t4.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-results}"
PY="${PYTHON:-$REPO_ROOT/.venv/bin/python}"

usage() {
  cat <<'MSG'
usage: bash colab/run_eval.sh <command> [args...]

  validate <submission.yaml>
  validate-all (every submissions/*/submission.yaml, skipping _* directories)
  baseline  [--smoke-test] [--force]
  run <team_id> [--smoke-test] [--force]
  run-all   [--smoke-test] [--force] [--continue-on-error]
  leaderboard

Always uses configs/challenge.colab-t4.yaml (override with CONFIG=...).
MSG
}

if [ ! -x "$PY" ]; then
  echo "$PY is missing: run 'bash colab/setup_colab.sh' first" >&2
  exit 1
fi

command="${1:-}"
if [ -z "$command" ]; then
  usage >&2
  exit 2
fi
shift

case "$command" in
  validate)
    exec "$PY" -m hackathon_eval.cli validate \
      --config "$CONFIG" --output-dir "$OUTPUT_DIR" "$@"
    ;;
  validate-all)
    status=0
    for manifest in submissions/*/submission.yaml; do
      [ -e "$manifest" ] || continue
      case "$(basename "$(dirname "$manifest")")" in
        _*) continue ;;
      esac
      "$PY" -m hackathon_eval.cli validate "$manifest" \
        --config "$CONFIG" --output-dir "$OUTPUT_DIR" || status=1
    done
    exit "$status"
    ;;
  baseline|run|run-all|leaderboard)
    exec "$PY" -m hackathon_eval.cli "$command" \
      --config "$CONFIG" --output-dir "$OUTPUT_DIR" "$@"
    ;;
  *)
    echo "unknown command: $command" >&2
    usage >&2
    exit 2
    ;;
esac
