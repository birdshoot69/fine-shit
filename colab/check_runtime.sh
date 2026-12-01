#!/usr/bin/env bash
# Cell 1 gate: prove a GPU is attached and that it can do what this harness needs.
#
# The harness itself never assumes a specific card; the profile in configs/challenge.colab-t4.yaml
# does (float16, because Turing has no bfloat16). This script fails loudly, with the exact Colab
# instruction, before anything is installed.
set -uo pipefail

echo "== nvidia-smi =="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  cat >&2 <<'MSG'
No NVIDIA GPU found.
In Colab use: Runtime -> Change runtime type -> T4 GPU, then re-run this cell.
MSG
  exit 1
fi
nvidia-smi || { echo "nvidia-smi failed" >&2; exit 1; }

python3 - <<'PY'
import sys

try:
    import torch
except Exception as exc:  # noqa: BLE001 - the kernel may have no torch, that is fine
    print(f"torch is not importable in the kernel ({exc}); nvidia-smi above is the check.")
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
