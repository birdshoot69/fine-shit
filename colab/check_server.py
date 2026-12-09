"""In-VM check: prove vLLM loads the configured model at the profile's dtype, then tear it down.

Nothing here knows about scoring. It is the wiring check: model download, vLLM startup on the
T4 profile (float16), the /health and /v1/models probe, peak VRAM, and a clean teardown.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path

from hackathon_eval.config import load_challenge
from hackathon_eval.vllm_manager import ServerStartupError, TeardownError, VLLMServer, gpu_info

DEFAULT_TIMEOUT_SEC = 900


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start and stop vLLM once, at the profile dtype.")
    parser.add_argument("--config", default="configs/challenge.colab-t4.yaml")
    parser.add_argument("--model", default=None, help="Defaults to challenge.base_model.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SEC,
        help="Startup timeout; the first run also downloads the weights.",
    )
    args = parser.parse_args(argv)

    config = load_challenge(args.config)
    vllm = config.vllm.model_copy(update={"startup_timeout_sec": args.timeout})
    model = args.model or config.challenge.base_model
    info = gpu_info()

    print(f"python      {sys.version.split()[0]}")
    print(f"vllm        {_version('vllm')}")
    print(f"torch       {_version('torch')}")
    print(f"transformers {_version('transformers')}")
    print(f"gpu         {info.name if info else 'not visible'} | compute "
          f"{info.compute_capability if info else '?'} | "
          f"{info.memory_mb if info else '?'} MiB | driver "
          f"{info.driver_version if info else '?'}")
    print(
        f"profile     {args.config} | dtype {vllm.dtype} | max_model_len {vllm.max_model_len} | "
        f"gpu_memory_utilization {vllm.gpu_memory_utilization} | served as 'smoke'"
    )
    print(f"model       {model} (startup timeout {vllm.startup_timeout_sec}s)")

    log_path = Path("results/smoke/vllm.log")
    server = VLLMServer(vllm=vllm, team_id="smoke", log_path=log_path, model_ref=model)
    try:
        with server:
            print(f"ready       {server.base_url} serves 'smoke'")
    except ServerStartupError as exc:
        print(f"FAILED to start: {exc}", file=sys.stderr)
        return 1
    except TeardownError as exc:
        print(f"FAILED to tear down: {exc}", file=sys.stderr)
        return 1
    print(f"torn down   peak VRAM {server.peak_vram_mb} MiB | log {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
