#!/usr/bin/env bash
# Evaluator setup (runs in the Colab VM via colab/run_evaluation.py, or on any Linux GPU machine):
# uv, a managed Python 3.11 environment, and the pinned evaluator stack from the pyproject extras
# with LiveBench installed after and the datasets/transformers pins restored. The frozen split is
# not handled here: colab/run_evaluation.py fetches it from the Hub (data_artifact in the config).
#
# Colab's kernel interpreter cannot be replaced, so nothing is imported into the kernel: everything
# installs into .venv and the evaluator shells out to .venv/bin/...
#
# Idempotent: a marker keyed to pyproject.toml, this script and the setup variant short-circuits a
# second run, so re-running the cell does not reinstall vLLM. Because the marker hashes this
# script, bumping the inspect_evals pin below automatically reinstalls on reused VMs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
VENV="${VENV:-.venv}"
PY="$VENV/bin/python"

log() { printf '\n== %s\n' "$*"; }

if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "uv is still not on PATH" >&2; exit 1; }

if [ ! -x "$PY" ]; then
  log "creating a Python 3.11 environment in $VENV"
  if [ -e "$VENV" ]; then rm -rf "$VENV"; fi
  uv venv --python 3.11 "$VENV"
elif ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
  log "existing $VENV is not Python 3.11; recreating it"
  rm -rf "$VENV"
  uv venv --python 3.11 "$VENV"
fi

MARKER="$VENV/.colab-setup"
STAMP="$(
  {
    cat pyproject.toml
    echo "---"
    cat colab/setup_colab.sh
    echo "---"
    echo "${SETUP_VARIANT:-colab-t4}"
  } | sha256sum | cut -d' ' -f1
)"

if [ -f "$MARKER" ] && [ "$(cat "$MARKER")" = "$STAMP" ]; then
  log "dependencies already installed for this pyproject.toml and setup script (marker $STAMP); skipping installs"
else
  # Sequential by necessity: the LiveBench package declares datasets>=4.8.5 while every published
  # result was produced with datasets==3.6.0. One resolver pass cannot express "install LiveBench,
  # then let our pin win"; sequential uv pip install can. The versions themselves live in the
  # pyproject extras (dev/gpu/data) and the pins below.
  log "installing the harness with dev, gpu and data extras"
  uv pip install --python "$PY" -e ".[dev,gpu,data]"
  log "pinning inspect-ai for the LiveBench package"
  uv pip install --python "$PY" "inspect-ai==0.3.295"
  log "installing inspect_evals/livebench from a pinned commit"
  # Pinned: the LiveBench task carries its own dataset revisions; a moving ref could re-point the
  # grader at a different question pool than the frozen split was built from.
  uv pip install --python "$PY" \
    "git+https://github.com/UKGovernmentBEIS/inspect_evals.git@463b5bd38e1b2c537a9ba771770912e248cc5882#subdirectory=packages/livebench"
  log "re-pinning datasets and transformers after the LiveBench package"
  uv pip install --python "$PY" "datasets==3.6.0" "transformers==4.51.3"
  echo "$STAMP" > "$MARKER"
fi

log "asserting CUDA is visible to the environment"
"$PY" - <<'PY'
import sys

import torch

if not torch.cuda.is_available():
    print(
        "torch cannot see a CUDA device. In Colab use: "
        "Runtime -> Change runtime type -> T4 GPU",
        file=sys.stderr,
    )
    raise SystemExit(1)
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | {name} (compute {major}.{minor})")
if (major, minor) < (8, 0):
    print("Turing-class GPU: bfloat16 is unavailable, the Colab profile serves float16.")
PY

log "resolved versions"
"$PY" - <<'PY'
from importlib import metadata

for name in (
    "hackathon-eval",
    "vllm",
    "torch",
    "transformers",
    "inspect-ai",
    "inspect-evals-livebench",
    "datasets",
    "openai",
    "pynvml",
    "safetensors",
):
    try:
        print(f"  {name:<16} {metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"  {name:<16} (not installed)")
PY

log "environment ready: $REPO_ROOT/$VENV"
