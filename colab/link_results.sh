#!/usr/bin/env bash
# Optional: keep results/ on Google Drive, so a disconnect does not lose a full run.
#
# Mount Drive in the session first (colab drivemount), then call this with the target folder.
# Run it BEFORE the baseline: run-all and the leaderboard both read results/ from the repo root.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRIVE_DIR="${1:-}"
if [ -z "$DRIVE_DIR" ]; then
  echo "usage: bash colab/link_results.sh /content/drive/MyDrive/hackathon-results" >&2
  exit 2
fi
if [ ! -d "$DRIVE_DIR" ]; then
  echo "$DRIVE_DIR does not exist; mount Drive in the cell above first" >&2
  exit 1
fi
if [ -L results ]; then
  echo "results already links to $(readlink -f results)"
  exit 0
fi
if [ -e results ] && [ ! -d results ]; then
  echo "results exists and is not a directory; refusing to touch it" >&2
  exit 1
fi
if [ -d results ] && [ -n "$(ls -A results 2>/dev/null || true)" ]; then
  echo "moving existing artifacts from results/ into $DRIVE_DIR"
  mkdir -p "$DRIVE_DIR"
  cp -a results/. "$DRIVE_DIR"/
  rm -rf results
fi
mkdir -p "$DRIVE_DIR"
ln -sfn "$DRIVE_DIR" results
echo "results -> $(readlink -f results)"
