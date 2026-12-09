"""In-VM report: one copy-pasteable ENVIRONMENT REPORT, so a failure can be diagnosed without Colab.

It reads what is on disk and asks the machine what it is; it never guesses. Missing artifacts are
reported as "missing" rather than filled in.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from hackathon_eval.config import load_challenge
from hackathon_eval.vllm_manager import boot_id, gpu_info


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _metrics(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    metrics = payload.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _timings(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    timings = payload.get("wall_clock_sec")
    return timings if isinstance(timings, dict) else {}


def _scope_label(metrics: dict[str, Any]) -> str:
    scopes = metrics.get("livebench_scopes")
    livebench = "-"
    if isinstance(scopes, dict) and scopes:
        livebench = ",".join(sorted({str(value) for value in scopes.values()}))
    retention = metrics.get("retention_scope") or "-"
    return f"livebench={livebench} retention={retention}"


def _split_line(path: Path) -> str:
    payload = _read_json(path)
    if payload is None:
        return "missing (run: bash colab/setup_colab.sh or make data)"
    counts = payload.get("counts") or {}
    by_source = counts.get("by_source") or {}
    holdout = by_source.get("holdout") or {}
    return (
        f"v{payload.get('version', '?')} | seed {payload.get('seed', '?')} "
        f"| train {counts.get('train', '?')} | holdout {counts.get('holdout', '?')} "
        f"| holdout IF {holdout.get('livebench_instruction_following', '?')} "
        f"DA {holdout.get('livebench_data_analysis', '?')} "
        f"MMLU {holdout.get('mmlu', '?')}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a copy-pasteable environment report.")
    parser.add_argument("--config", default="configs/challenge.colab-t4.yaml")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    repo = Path.cwd()
    config_name = args.config
    dtype = "unknown"
    max_model_len = "unknown"
    gpu_mem_util = "unknown"
    max_connections = "unknown"
    try:
        config = load_challenge(args.config)
        dtype = config.vllm.dtype
        max_model_len = config.vllm.max_model_len
        gpu_mem_util = config.vllm.gpu_memory_utilization
        max_connections = config.benchmarks.livebench.max_connections
    except Exception as exc:  # noqa: BLE001 - the report must not fail on a broken config
        config_name = f"{args.config} (unreadable: {exc})"

    info = gpu_info()
    baseline = _read_json(output_dir / "baseline.json")
    baseline_metrics = _metrics(baseline)
    baseline_timings = _timings(baseline)

    print("=== HACKATHON-EVAL ENVIRONMENT REPORT ===")
    print(f"generated_utc      {datetime.now(UTC).isoformat(timespec='seconds')}")
    print(f"repo               {repo}")
    print(f"harness            hackathon-eval {_version('hackathon-eval')}")
    print(f"python             {sys.version.split()[0]} ({platform.platform()})")
    print(f"torch              {_version('torch')}")
    print(f"vllm               {_version('vllm')}")
    print(f"transformers       {_version('transformers')}")
    print(f"inspect-ai         {_version('inspect-ai')}")
    print(f"livebench          {_version('livebench')}")
    print(f"datasets           {_version('datasets')}")
    if info is None:
        print("gpu                not visible")
    else:
        print(
            f"gpu                {info.name} | {info.memory_mb} MiB | driver "
            f"{info.driver_version} | compute {info.compute_capability}"
        )
    print(f"boot_id            {boot_id()}")
    print(f"data split         {_split_line(Path('data/split_manifest.json'))}")
    print(
        f"config             {config_name} | dtype {dtype} | max_model_len {max_model_len} | "
        f"gpu_memory_utilization {gpu_mem_util} | max_connections {max_connections}"
    )
    if baseline is None:
        print("baseline           missing (run: bash colab/run_eval.sh baseline --smoke-test)")
    else:
        print(
            "baseline           smoke={smoke} | livebench={livebench:.4f} "
            "| retention={retention:.3f} | median_tps={tps:.1f} "
            "| peak_vram_mb={vram} | dtype={dtype}".format(
                smoke=bool(baseline.get("smoke_test")),
                livebench=float(baseline_metrics.get("livebench_avg") or 0.0),
                retention=float(baseline_metrics.get("retention_accuracy") or 0.0),
                tps=float(baseline_metrics.get("median_tps") or 0.0),
                vram=baseline_metrics.get("peak_vram_mb"),
                dtype=baseline.get("dtype"),
            )
        )
        print(f"baseline scopes    {_scope_label(baseline_metrics)}")
        if baseline_timings:
            print(
                "baseline timings   "
                + " | ".join(f"{key} {value:.1f}s" for key, value in baseline_timings.items())
            )

    run_files = sorted((output_dir / "runs").glob("*/result.json"))
    if not run_files:
        print("teams              none (run: bash colab/run_eval.sh run <team_id> --smoke-test)")
    for result_path in run_files:
        payload = _read_json(result_path) or {}
        metrics = _metrics(payload)
        timings = _timings(payload)
        status = payload.get("status", "unknown")
        if status == "SUCCESS":
            scoring = payload.get("scoring") or {}
            team = str(payload.get("team_id", result_path.parent.name))
            holdout = metrics.get("holdout_accuracy")
            holdout_text = "" if holdout is None else f" | holdout={float(holdout):.4f}"
            print(
                "team {team:<16} SUCCESS composite={composite} livebench={livebench} "
                "retention={retention} format={fmt} peak_vram_mb={vram} total={total}"
                "{holdout}".format(
                    team=team,
                    composite=scoring.get("composite_score"),
                    livebench=metrics.get("livebench_avg"),
                    retention=metrics.get("retention_accuracy"),
                    fmt=metrics.get("format_compliance_rate"),
                    vram=metrics.get("peak_vram_mb"),
                    total=f"{timings.get('total', 0):.1f}s" if timings else "n/a",
                    holdout=holdout_text,
                )
            )
            print(f"team {team:<16} scopes    {_scope_label(metrics)}")
        else:
            error = payload.get("error") or {}
            print(
                f"team {str(payload.get('team_id', result_path.parent.name)):<16} {status} "
                f"{error.get('summary') or 'no error summary'}"
            )

    leaderboard = output_dir / "LEADERBOARD.md"
    print(f"leaderboard        {leaderboard.resolve() if leaderboard.is_file() else 'missing'}")
    print("=== END ENVIRONMENT REPORT ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
