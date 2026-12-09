#!/usr/bin/env bash
# In-VM runtime gate: prove a GPU is attached and that the harness interpreter can use it.
# Called by colab/run_evaluation.py.
#
# After setup_colab.sh this checks .venv/bin/python, the interpreter that actually runs vLLM; before
# setup it falls back to Colab's python3. The harness itself never assumes a specific card; the T4
# profile in configs/challenge.colab-t4.yaml does (float16, because Turing has no bfloat16).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
REQUIRE_TORCH=1
if [ ! -x "$PY" ]; then
  PY=python3
  REQUIRE_TORCH=0
  echo "note: .venv is not built yet; checking torch in $PY (run setup_colab.sh first)"
fi
echo "interpreter: $PY"

echo "== nvidia-smi =="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  cat >&2 <<'MSG'
No NVIDIA GPU found.
In Colab use: Runtime -> Change runtime type -> T4 GPU, then re-run this cell.
MSG
  exit 1
fi
nvidia-smi || { echo "nvidia-smi failed" >&2; exit 1; }

REQUIRE_TORCH="$REQUIRE_TORCH" "$PY" - <<'PY'
import os
import sys

try:
    import torch
except Exception as exc:  # noqa: BLE001 - a bare kernel may have no torch
    print(f"torch is not importable in {sys.executable} ({exc})")
    if os.environ.get("REQUIRE_TORCH") == "1":
        raise SystemExit(1)
    print("nvidia-smi above is the check.")
    raise SystemExit(0)

if not torch.cuda.is_available():
    print(
        "No CUDA device. In Colab use: Runtime -> Change runtime type -> T4 GPU",
        file=sys.stderr,
    )
    raise SystemExit(1)

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {name} | compute capability {major}.{minor} | {total_gib:.1f} GiB")

if (major, minor) < (7, 5):
    print(
        f"{name} (compute {major}.{minor}) is below the T4 baseline (7.5). "
        "In Colab use: Runtime -> Change runtime type -> T4 GPU",
        file=sys.stderr,
    )
    raise SystemExit(1)
if (major, minor) < (8, 0):
    print("Turing-class GPU: no bfloat16 support, so this profile serves float16.")
PY
status=$?
if [ "$status" -ne 0 ]; then
  echo "Runtime check FAILED." >&2
  exit "$status"
fi
echo "Runtime check passed."
