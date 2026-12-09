"""Leaderboard artifacts: ``LEADERBOARD.md``, ``leaderboard.csv`` and ``summary.json`` (§5).

The leaderboard recomputes every composite from the stored metrics, the canonical baseline and the
current scoring config, so freezing the config and regenerating is the single source of truth for
a published ranking. A stored ``scoring.composite_score`` is the per-run audit trail, not the
ranking authority.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .config import ChallengeConfig
from .scoring import (
    FLAG_FORGETTING,
    STATUS_RUNTIME_ERROR,
    STATUS_SUCCESS,
    Baseline,
    build_scoring_block,
    forgetting_flag,
    rank_entries,
    read_json,
    write_json,
)

LEADERBOARD_MD = "LEADERBOARD.md"
LEADERBOARD_CSV = "leaderboard.csv"
SUMMARY_JSON = "summary.json"

CSV_COLUMNS = (
    "rank",
    "team_id",
    "display_name",
    "technique",
    "status",
    "composite_score",
    "livebench_avg",
    "livebench_delta",
    "format_compliance_rate",
    "retention_accuracy",
    "median_tps",
    "peak_vram_mb",
    "dtype",
    "fingerprint",
    "flags",
    "error_summary",
)


class LeaderboardError(RuntimeError):
    """The leaderboard cannot be produced from the artifacts on disk."""


def _error_summary(payload: dict[str, Any], status: str) -> str:
    error = payload.get("error") or {}
    return str(error.get("summary") or error.get("reason") or status)


def row_from_result(
    payload: dict[str, Any], baseline: Baseline, config: ChallengeConfig
) -> dict[str, Any]:
    """One leaderboard row, with the composite recomputed from metrics and the current config."""
    team_id = str(payload.get("team_id") or "unknown")
    metrics = payload.get("metrics") or {}
    status = str(payload.get("status") or STATUS_RUNTIME_ERROR)
    row: dict[str, Any] = {
        "team_id": team_id,
        "display_name": payload.get("display_name") or team_id,
        "technique": payload.get("technique") or "unknown",
        "status": status,
        "dtype": payload.get("dtype"),
        "fingerprint": payload.get("fingerprint"),
        "metrics": metrics,
        "composite_score": None,
        "livebench_avg": None,
        "livebench_delta": None,
        "format_compliance_rate": None,
        "retention_accuracy": None,
        "median_tps": None,
        "peak_vram_mb": None,
        "flags": [],
        "error_summary": None,
        "rank": None,
    }
    if status != STATUS_SUCCESS:
        row["error_summary"] = _error_summary(payload, status)
        return row
    if not metrics:
        row["status"] = STATUS_RUNTIME_ERROR
        row["error_summary"] = "result.json records SUCCESS but carries no metrics"
        return row

    holdout_accuracy = (
        metrics.get("holdout_accuracy") if config.benchmarks.private_holdout.enabled else None
    )
    holdout_weight = config.scoring.private_holdout_weight if holdout_accuracy is not None else 0.0
    block = build_scoring_block(
        livebench_avg=float(metrics["livebench_avg"]),
        format_compliance_rate=float(metrics["format_compliance_rate"]),
        retention_accuracy=float(metrics["retention_accuracy"]),
        median_tps=float(metrics["median_tps"]),
        baseline=baseline,
        weights=config.scoring.weights.model_dump(),
        holdout_accuracy=holdout_accuracy,
        holdout_weight=holdout_weight,
        efficiency_cap_ratio=config.scoring.efficiency_cap_ratio,
    )
    retention = float(metrics["retention_accuracy"])
    row.update(
        {
            "composite_score": block["composite_score"],
            "livebench_avg": float(metrics["livebench_avg"]),
            "livebench_delta": block["livebench_delta"],
            "format_compliance_rate": float(metrics["format_compliance_rate"]),
            "retention_accuracy": retention,
            "median_tps": float(metrics["median_tps"]),
            "peak_vram_mb": metrics.get("peak_vram_mb"),
            "flags": (
                [FLAG_FORGETTING]
                if forgetting_flag(
                    retention,
                    baseline.retention_accuracy,
                    config.scoring.retention_catastrophic_floor,
                )
                else []
            ),
        }
    )
    return row


def collect(
    output_dir: Path | str, config: ChallengeConfig
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read every ``runs/*/result.json`` plus ``baseline.json``; rank the successes."""
    root = Path(output_dir)
    baseline_path = root / "baseline.json"
    if not baseline_path.is_file():
        raise LeaderboardError(
            f"{baseline_path} is missing: compute the canonical baseline on the judging GPU first "
            "(hackathon-eval baseline)"
        )
    baseline_payload = read_json(baseline_path)
    baseline = Baseline.from_payload(baseline_payload)

    ranked: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for result_path in sorted((root / "runs").glob("*/result.json")):
        row = row_from_result(read_json(result_path), baseline, config)
        if row["status"] == STATUS_SUCCESS:
            ranked.append(row)
        else:
            failed.append(row)

    ranked = rank_entries(ranked)
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index
    failed.sort(key=lambda row: row["team_id"])
    return baseline_payload, ranked, failed


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fixed(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _weights_expression(config: ChallengeConfig) -> str:
    weights = config.scoring.weights
    if config.benchmarks.private_holdout.enabled:
        benchmark = (
            f"{weights.livebench - config.scoring.private_holdout_weight:.2f}·LiveBench + "
            f"{config.scoring.private_holdout_weight:.2f}·Holdout"
        )
    else:
        benchmark = f"{weights.livebench:.2f}·LiveBench"
    return (
        f"100 × ({benchmark} + {weights.format_compliance:.2f}·Format + "
        f"{weights.general_retention:.2f}·Retention + "
        f"{weights.inference_efficiency:.2f}·Efficiency)"
    )


def _baseline_line(baseline_payload: dict[str, Any], config: ChallengeConfig) -> str:
    baseline = Baseline.from_payload(baseline_payload)
    hardware = baseline_payload.get("hardware") or {}
    gpu = hardware.get("gpu_name") or "unknown GPU"
    dtype = baseline_payload.get("dtype") or config.vllm.dtype
    smoke = " (smoke test)" if baseline_payload.get("smoke_test") else ""
    return (
        f"**Baseline** — untouched `{config.challenge.base_model}` on {gpu}, {dtype}{smoke}: "
        f"LiveBench {baseline.livebench_avg:.4f} · MMLU retention "
        f"{baseline.retention_accuracy * 100:.1f}% · median {baseline.median_tps:.1f} tok/s."
    )


def render_markdown(
    ranked: Sequence[dict[str, Any]],
    failed: Sequence[dict[str, Any]],
    baseline_payload: dict[str, Any],
    config: ChallengeConfig,
) -> str:
    lines: list[str] = []
    lines.append(f"# {config.challenge.name} — Leaderboard")
    lines.append("")
    lines.append(f"Composite score (0–100) = {_weights_expression(config)}.")
    lines.append(
        "Efficiency = min(median_tps / base_median_tps, "
        f"{config.scoring.efficiency_cap_ratio:g}) / {config.scoring.efficiency_cap_ratio:g}: "
        "matching the base model earns 0.80, beating it by the cap earns 1.00."
    )
    lines.append("")
    lines.append(_baseline_line(baseline_payload, config))
    lines.append("")
    lines.append("## Ranked")
    lines.append("")
    if ranked:
        lines.append(
            "| Rank | Team | Composite | LiveBench | Delta vs base | Format | Retention | "
            "Median TPS | Peak VRAM (MB) | Technique | Flags |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for row in ranked:
            lines.append(
                "| {rank} | {team} | {composite} | {livebench} | {delta} | {fmt} | {ret} | "
                "{tps} | {vram} | {technique} | {flags} |".format(
                    rank=row["rank"],
                    team=_cell(f"{row['display_name']} (`{row['team_id']}`)"),
                    composite=_fixed(row["composite_score"], 2),
                    livebench=_fixed(row["livebench_avg"], 4),
                    delta=_delta(row["livebench_delta"]),
                    fmt=_rate(row["format_compliance_rate"]),
                    ret=_rate(row["retention_accuracy"]),
                    tps=_fixed(row["median_tps"], 1),
                    vram="n/a" if row["peak_vram_mb"] is None else str(row["peak_vram_mb"]),
                    technique=_cell(row["technique"]),
                    flags=_cell(", ".join(row["flags"])),
                )
            )
    else:
        lines.append("_No team completed a scored run._")
    lines.append("")
    lines.append(f"_{len(ranked)} team(s) ranked · {len(failed)} failed or disqualified._")
    lines.append("")
    lines.append("## Failed / Disqualified")
    lines.append("")
    if failed:
        lines.append("| Team | Status | Reason |")
        lines.append("|---|---|---|")
        for row in failed:
            lines.append(
                "| {team} | {status} | {reason} |".format(
                    team=_cell(f"{row['display_name']} (`{row['team_id']}`)"),
                    status=_cell(row["status"]),
                    reason=_cell(row["error_summary"]),
                )
            )
    else:
        lines.append("_None._")
    lines.append("")
    lines.append("## Scoring configuration")
    lines.append("")
    weights = config.scoring.weights
    lines.append(
        f"- Weights: LiveBench {weights.livebench:g} · Format compliance "
        f"{weights.format_compliance:g} · General retention {weights.general_retention:g} · "
        f"Inference efficiency {weights.inference_efficiency:g}"
    )
    holdout = "disabled"
    if config.benchmarks.private_holdout.enabled:
        holdout = f"enabled, weight {config.scoring.private_holdout_weight:g}"
    lines.append(f"- Private holdout: {holdout}")
    lines.append(
        "- Accepted base models: "
        + ", ".join(f"`{ref}`" for ref in config.challenge.allowed_base_model_refs)
        + f" (baseline anchor `{config.challenge.base_model}`)"
    )
    lines.append(
        f"- Efficiency cap ratio {config.scoring.efficiency_cap_ratio:g} · catastrophic-forgetting "
        f"floor {config.scoring.retention_catastrophic_floor:g}"
    )
    lines.append(f"- Config fingerprint `{config.fingerprint()}`")
    lines.append("")
    return "\n".join(lines)


def _csv_value(row: dict[str, Any], column: str) -> Any:
    value = row.get(column)
    if column == "flags":
        return "; ".join(value or [])
    if value is None:
        return ""
    return value


def render_csv(ranked: Sequence[dict[str, Any]], failed: Sequence[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for row in list(ranked) + list(failed):
        writer.writerow([_csv_value(row, column) for column in CSV_COLUMNS])
    return buffer.getvalue()


def render_summary(
    ranked: Sequence[dict[str, Any]],
    failed: Sequence[dict[str, Any]],
    baseline_payload: dict[str, Any],
    config: ChallengeConfig,
) -> dict[str, Any]:
    baseline = Baseline.from_payload(baseline_payload)
    hardware = baseline_payload.get("hardware") or {}
    return {
        "generated_by": f"hackathon-eval {__version__}",
        "challenge": {
            "name": config.challenge.name,
            "base_model": config.challenge.base_model,
            "allowed_base_models": list(config.challenge.allowed_base_model_refs),
            "max_parameters": config.challenge.max_parameters,
            "data_artifact": (
                {
                    "train_repo": config.data_artifact.train_repo,
                    "holdout_repo": config.data_artifact.holdout_repo,
                    "tag": config.data_artifact.tag,
                }
                if config.data_artifact is not None
                else None
            ),
        },
        "config_fingerprint": config.fingerprint(),
        "scoring": {
            "weights": config.scoring.weights.model_dump(),
            "private_holdout_weight": config.scoring.private_holdout_weight,
            "private_holdout_enabled": config.benchmarks.private_holdout.enabled,
            "efficiency_cap_ratio": config.scoring.efficiency_cap_ratio,
            "retention_catastrophic_floor": config.scoring.retention_catastrophic_floor,
        },
        "baseline": {
            "livebench_avg": baseline.livebench_avg,
            "retention_accuracy": baseline.retention_accuracy,
            "median_tps": baseline.median_tps,
            "gpu_name": hardware.get("gpu_name"),
            "dtype": baseline_payload.get("dtype"),
            "smoke_test": bool(baseline_payload.get("smoke_test")),
        },
        "counts": {"ranked": len(ranked), "failed": len(failed)},
        "ranked": list(ranked),
        "failed": list(failed),
    }


def generate(output_dir: Path | str, config: ChallengeConfig) -> dict[str, Path]:
    """Write all three artifacts; returns their paths."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    baseline_payload, ranked, failed = collect(root, config)
    markdown_path = root / LEADERBOARD_MD
    markdown_path.write_text(
        render_markdown(ranked, failed, baseline_payload, config), encoding="utf-8"
    )
    csv_path = root / LEADERBOARD_CSV
    csv_path.write_text(render_csv(ranked, failed), encoding="utf-8")
    summary_path = write_json(
        root / SUMMARY_JSON, render_summary(ranked, failed, baseline_payload, config)
    )
    return {"markdown": markdown_path, "csv": csv_path, "summary": summary_path}
