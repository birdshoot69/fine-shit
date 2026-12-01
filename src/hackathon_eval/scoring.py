"""Result records, the strict format parser, composite scoring and tie-breakers.

SPEC.md §4.4 defines the format-compliance parser, §5 the composite formula and the tie-break
order, and §4.1 the ``FAILED_VALIDATION`` record the validator writes. They live together here
because every scored artifact in this package is built from the same record shape.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULT_SCHEMA_VERSION = "1"

STATUS_SUCCESS = "SUCCESS"
STATUS_FAILED_VALIDATION = "FAILED_VALIDATION"
STATUS_SERVER_STARTUP_ERROR = "SERVER_STARTUP_ERROR"
STATUS_EVAL_TIMEOUT = "EVAL_TIMEOUT"
STATUS_RUNTIME_ERROR = "RUNTIME_ERROR"

FLAG_FORGETTING = "FORGETTING_WARNING"

ANSWER_PATTERN = re.compile(r"Answer:\s*([A-D])\b")
THINK_BLOCK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass(frozen=True)
class CheckOutcome:
    """One pre-flight check's outcome, as recorded in ``result.json`` (SPEC.md §4.1)."""

    name: str
    passed: bool | None
    reason: str | None = None
    detail: str | None = None

    @classmethod
    def ok(cls, name: str, detail: str | None = None) -> CheckOutcome:
        return cls(name, True, None, detail)

    @classmethod
    def failed(cls, name: str, reason: str, detail: str | None = None) -> CheckOutcome:
        return cls(name, False, reason, detail)

    @classmethod
    def skipped(cls, name: str, detail: str) -> CheckOutcome:
        return cls(name, None, None, detail)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.name,
            "passed": self.passed,
            "reason": self.reason,
            "detail": self.detail,
        }


def write_json(path: Path | str, payload: Any) -> Path:
    """Write deterministic JSON: insertion-order keys and a trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarize_failures(failures: Sequence[CheckOutcome]) -> str:
    if not failures:
        return "validation failed"
    parts = []
    for failure in failures:
        parts.append(
            f"{failure.reason}: {failure.detail}" if failure.detail else str(failure.reason)
        )
    return "; ".join(parts)


def error_result_payload(
    *,
    team_id: str,
    status: str,
    reason: str | None = None,
    detail: str | None = None,
    display_name: str | None = None,
    technique: str | None = None,
    submission_type: str | None = None,
    manifest_path: str | None = None,
    fingerprint: str | None = None,
    dtype: str | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A non-SUCCESS record, so a failed team is auditable and the batch keeps going (§5)."""
    summary = f"{reason}: {detail}" if reason and detail else (reason or status)
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "team_id": team_id,
        "display_name": display_name or team_id,
        "technique": technique or "unknown",
        "submission_type": submission_type,
        "manifest_path": manifest_path,
        "status": status,
        "dtype": dtype,
        "fingerprint": fingerprint,
        "hardware": hardware,
        "error": {"reason": reason, "detail": detail, "summary": summary, "checks": []},
        "metrics": None,
        "scoring": None,
        "flags": [],
    }


def failed_result_payload(
    *,
    team_id: str,
    display_name: str | None,
    technique: str | None,
    submission_type: str | None,
    manifest_path: str | None,
    checks: Sequence[CheckOutcome],
    fingerprint: str | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """The ``FAILED_VALIDATION`` record written instead of raising (SPEC.md §4.1)."""
    failures = [check for check in checks if check.passed is False]
    primary = failures[0] if failures else None
    payload = error_result_payload(
        team_id=team_id,
        status=STATUS_FAILED_VALIDATION,
        reason=primary.reason if primary else None,
        detail=primary.detail if primary else None,
        display_name=display_name,
        technique=technique,
        submission_type=submission_type,
        manifest_path=manifest_path,
        fingerprint=fingerprint,
        dtype=dtype,
    )
    payload["error"]["summary"] = summarize_failures(failures)
    payload["error"]["checks"] = [check.to_dict() for check in checks]
    return payload


def build_success_payload(
    *,
    team_id: str,
    display_name: str,
    technique: str,
    submission_type: str | None,
    manifest_path: str | None,
    model_ref: str | None,
    fingerprint: str | None,
    dtype: str,
    hardware: dict[str, Any] | None,
    metrics: dict[str, Any],
    scoring: dict[str, Any],
    flags: Sequence[str],
    wall_clock_sec: dict[str, float] | None = None,
) -> dict[str, Any]:
    """A scored run: the metrics, the full scoring audit trail, and what produced them."""
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "team_id": team_id,
        "display_name": display_name,
        "technique": technique,
        "submission_type": submission_type,
        "manifest_path": manifest_path,
        "model_ref": model_ref,
        "status": STATUS_SUCCESS,
        "dtype": dtype,
        "fingerprint": fingerprint,
        "hardware": hardware,
        "error": None,
        "metrics": metrics,
        "scoring": scoring,
        "flags": list(flags),
        "wall_clock_sec": wall_clock_sec or {},
    }


# ---------------------------------------------------------------------------------------------
# Strict format-compliance parser (SPEC.md §4.4)
# ---------------------------------------------------------------------------------------------


def strip_reasoning_blocks(text: str) -> str:
    """Remove every complete ``<think>...</think>`` block, leaving the visible answer."""
    return THINK_BLOCK_PATTERN.sub("", text)


def reasoning_tags_balanced(text: str) -> tuple[bool, str]:
    """Balanced ``<think>`` / ``</think>`` tags, with no orphaned closing tag (SPEC.md §4.4)."""
    openings = text.count("<think>")
    closings = text.count("</think>")
    if openings != closings:
        return False, f"unbalanced_reasoning_tags: {openings} opening, {closings} closing"
    if openings == 0 and closings == 0:
        return True, ""
    if THINK_BLOCK_PATTERN.sub("", text).count("</think>"):
        return False, "orphaned_closing_tag"
    return True, ""


def extract_answer(text: str) -> str | None:
    """The final ``Answer: X`` letter in the visible answer, or ``None``."""
    visible = strip_reasoning_blocks(text)
    matches = ANSWER_PATTERN.findall(visible)
    if not matches:
        return None
    return matches[-1].upper()


@dataclass(frozen=True)
class FormatVerdict:
    compliant: bool
    reason: str
    answer: str | None


def parse_format_compliance(text: str, finish_reason: str | None) -> FormatVerdict:
    """A response is compliant iff it stopped cleanly, balanced its tags, and ends in an answer.

    The three conditions are SPEC.md §4.4 verbatim: ``finish_reason == "stop"``, balanced reasoning
    tags with no orphaned closing tag, and a final ``Answer: X`` in the text that remains once
    complete reasoning blocks are removed.
    """
    if finish_reason != "stop":
        return FormatVerdict(False, f"finish_reason:{finish_reason or 'missing'}", None)
    balanced, detail = reasoning_tags_balanced(text)
    if not balanced:
        return FormatVerdict(False, detail, None)
    answer = extract_answer(text)
    if answer is None:
        return FormatVerdict(False, "no_answer_marker", None)
    return FormatVerdict(True, "ok", answer)


# ---------------------------------------------------------------------------------------------
# Composite score (SPEC.md §5)
# ---------------------------------------------------------------------------------------------


def efficiency_score(median_tps: float, base_median_tps: float, cap_ratio: float) -> float:
    """``min(tps / base_tps, cap) / cap``; matching base speed earns 0.8 at the spec's 1.25 cap."""
    if base_median_tps <= 0:
        return 0.0
    if median_tps <= 0:
        return 0.0
    return min(median_tps / base_median_tps, cap_ratio) / cap_ratio


def percentile(values: Iterable[float], quantile: float) -> float:
    """Nearest-rank percentile (deterministic, no interpolation)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if quantile <= 0:
        return ordered[0]
    rank = math.ceil(quantile / 100.0 * len(ordered))
    return ordered[min(max(rank - 1, 0), len(ordered) - 1)]


@dataclass(frozen=True)
class Baseline:
    livebench_avg: float
    retention_accuracy: float
    median_tps: float

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Baseline:
        metrics = payload.get("metrics") or payload
        return cls(
            livebench_avg=float(metrics["livebench_avg"]),
            retention_accuracy=float(metrics["retention_accuracy"]),
            median_tps=float(metrics["median_tps"]),
        )


def benchmark_component(
    *,
    livebench_avg: float,
    holdout_accuracy: float | None,
    weights: dict[str, float],
    holdout_weight: float,
) -> float:
    """``0.60 * B``, or ``0.40 * B + 0.20 * H`` when the private holdout is enabled (§3.1, §5)."""
    if holdout_accuracy is None:
        return weights["livebench"] * livebench_avg
    livebench_weight = weights["livebench"] - holdout_weight
    return livebench_weight * livebench_avg + holdout_weight * holdout_accuracy


def composite_score(
    *,
    livebench_avg: float,
    format_compliance_rate: float,
    retention_accuracy: float,
    median_tps: float,
    baseline: Baseline,
    weights: dict[str, float],
    holdout_accuracy: float | None = None,
    holdout_weight: float = 0.0,
    efficiency_cap_ratio: float = 1.25,
) -> float:
    """The 0–100 composite score of SPEC.md §5, before rounding."""
    bench = benchmark_component(
        livebench_avg=livebench_avg,
        holdout_accuracy=holdout_accuracy,
        weights=weights,
        holdout_weight=holdout_weight,
    )
    efficiency = efficiency_score(median_tps, baseline.median_tps, efficiency_cap_ratio)
    raw = (
        bench
        + weights["format_compliance"] * format_compliance_rate
        + weights["general_retention"] * retention_accuracy
        + weights["inference_efficiency"] * efficiency
    )
    return 100.0 * raw


def rounded_score(score: float) -> float:
    return round(score, 2)


def forgetting_flag(
    retention_accuracy: float, base_retention_accuracy: float, floor: float
) -> bool:
    """``FORGETTING_WARNING`` when retention falls below ``floor`` of the base model (§5)."""
    return retention_accuracy < floor * base_retention_accuracy


def livebench_delta(livebench_avg: float, base_livebench_avg: float) -> float:
    return livebench_avg - base_livebench_avg


# ---------------------------------------------------------------------------------------------
# Ranking (SPEC.md §5)
# ---------------------------------------------------------------------------------------------


def sort_key(entry: dict[str, Any]) -> tuple[float, float, float, float]:
    """Tie-break order: rounded composite, LiveBench, retention, median TPS (higher wins)."""
    metrics = entry.get("metrics") or {}
    return (
        -float(entry.get("composite_score") or 0.0),
        -float(metrics.get("livebench_avg") or 0.0),
        -float(metrics.get("retention_accuracy") or 0.0),
        -float(metrics.get("median_tps") or 0.0),
    )


def rank_entries(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(entries, key=sort_key)


def build_scoring_block(
    *,
    livebench_avg: float,
    format_compliance_rate: float,
    retention_accuracy: float,
    median_tps: float,
    baseline: Baseline,
    weights: dict[str, float],
    holdout_accuracy: float | None,
    holdout_weight: float,
    efficiency_cap_ratio: float,
) -> dict[str, Any]:
    """The audit trail stored beside the composite: inputs, weights, efficiency term."""
    score = composite_score(
        livebench_avg=livebench_avg,
        format_compliance_rate=format_compliance_rate,
        retention_accuracy=retention_accuracy,
        median_tps=median_tps,
        baseline=baseline,
        weights=weights,
        holdout_accuracy=holdout_accuracy,
        holdout_weight=holdout_weight,
        efficiency_cap_ratio=efficiency_cap_ratio,
    )
    efficiency = efficiency_score(median_tps, baseline.median_tps, efficiency_cap_ratio)
    return {
        "composite_score": rounded_score(score),
        "composite_score_raw": score,
        "livebench_delta": livebench_delta(livebench_avg, baseline.livebench_avg),
        "efficiency": efficiency,
        "efficiency_cap_ratio": efficiency_cap_ratio,
        "holdout_enabled": holdout_accuracy is not None,
        "holdout_weight": holdout_weight if holdout_accuracy is not None else 0.0,
        "benchmark_component": benchmark_component(
            livebench_avg=livebench_avg,
            holdout_accuracy=holdout_accuracy,
            weights=weights,
            holdout_weight=holdout_weight,
        ),
        "weights": dict(weights),
        "baseline": {
            "livebench_avg": baseline.livebench_avg,
            "retention_accuracy": baseline.retention_accuracy,
            "median_tps": baseline.median_tps,
        },
    }
