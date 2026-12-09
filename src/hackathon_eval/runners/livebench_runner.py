"""Suite A: LiveBench through the ``inspect`` CLI (SPEC.md §4.3).

``inspect_ai`` is imported lazily, and only to read a log back with
``inspect_ai.log.read_eval_log``. When it is absent the log is read as JSON, which is what the
checked-in fixture and the test environment use — so the parser and the command builder are
verifiable on a machine with no inspect, no GPU and no network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ChallengeConfig

SMOKE_LIVEBENCH_ITEMS = 5
DEFAULT_CATEGORY_TIMEOUT_SEC = 3600.0
VLLM_API_KEY = "inspectai"


class LiveBenchError(RuntimeError):
    """LiveBench cannot produce a score, so the submission cannot be scored end to end."""


@dataclass(frozen=True)
class CategoryScore:
    category: str
    score: float | None
    samples: int
    log_path: str | None = None
    error: str | None = None
    scope: str = "full"


def build_inspect_command(
    *,
    team_id: str,
    category: str,
    config: ChallengeConfig,
    log_dir: Path | str,
    smoke_test: bool = False,
    display: str | None = None,
) -> list[str]:
    """The exact ``inspect eval inspect_evals/livebench`` invocation of SPEC.md §4.3."""
    livebench = config.benchmarks.livebench
    decoding = config.decoding
    inspect_executable = Path(sys.executable).with_name("inspect")
    command = [
        str(inspect_executable) if inspect_executable.is_file() else "inspect",
        "eval",
        "inspect_evals/livebench",
        "--model",
        f"vllm/{team_id}",
        "--max-tokens",
        str(decoding.max_tokens),
        "--temperature",
        f"{decoding.temperature:g}",
        "--top-p",
        f"{decoding.top_p:g}",
        "--max-connections",
        str(livebench.max_connections),
        "-M",
        "lazy_init=false",
        "--log-dir",
        str(log_dir),
        "-T",
        f"livebench_release_date={livebench.release_date}",
        "-T",
        f"category={category}",
    ]
    if smoke_test:
        command += ["--limit", str(SMOKE_LIVEBENCH_ITEMS)]
    if display is not None:
        command += ["--display", display]
    return command


def _metrics_mapping(metrics: Any) -> dict[str, Any]:
    if isinstance(metrics, dict):
        return dict(metrics)
    if isinstance(metrics, list):
        return {
            str(entry.get("name")): entry
            for entry in metrics
            if isinstance(entry, dict) and entry.get("name")
        }
    return {}


def _metric_value(metric: Any) -> float | None:
    if isinstance(metric, bool):
        return None
    if isinstance(metric, (int, float)):
        return float(metric)
    if isinstance(metric, dict):
        value = metric.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None
    value = getattr(metric, "value", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _first_score(metrics: Mapping[str, Any]) -> float | None:
    for name in ("accuracy", "mean", "score"):
        if name in metrics:
            value = _metric_value(metrics[name])
            if value is not None:
                return value
    for metric in metrics.values():
        value = _metric_value(metric)
        if value is not None:
            return value
    return None


def extract_score(payload: Mapping[str, Any]) -> float | None:
    """The primary metric of an inspect eval log, whatever shape that log was written in."""
    results = payload.get("results") or {}
    if not isinstance(results, dict):
        return None
    for score in results.get("scores") or []:
        if not isinstance(score, dict):
            continue
        value = _first_score(_metrics_mapping(score.get("metrics")))
        if value is not None:
            return value
    return _first_score(_metrics_mapping(results.get("metrics")))


def extract_samples(payload: Mapping[str, Any]) -> int:
    results = payload.get("results") or {}
    if not isinstance(results, dict):
        return 0
    for key in ("completed_samples", "total_samples"):
        value = results.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def extract_sample_scores(payload: Mapping[str, Any]) -> dict[str, float]:
    """Per-sample scores from an inspect log, keyed by the sample id (LiveBench question_id)."""
    samples = payload.get("samples")
    if not isinstance(samples, list):
        return {}
    scores: dict[str, float] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        identifier = sample.get("id") or sample.get("sample_id")
        raw = sample.get("scores", sample.get("score"))
        value: float | None = None
        if isinstance(raw, dict):
            for candidate in raw.values():
                if isinstance(candidate, dict):
                    candidate = candidate.get("value")
                if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                    value = float(candidate)
                    break
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
        if identifier is not None and value is not None:
            scores[str(identifier)] = value
    return scores


def load_holdout_ids(path: str | None) -> dict[str, list[str]] | None:
    """Category -> question_ids. Missing file means the full benchmark is scored."""
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LiveBenchError(f"{target}: invalid JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise LiveBenchError(f"{target}: expected a category -> ids mapping")
    return {str(category): [str(item) for item in ids] for category, ids in payload.items()}


def parse_eval_log(path: Path | str) -> dict[str, Any]:
    """Read one ``.eval`` / ``.json`` log; prefers ``inspect_ai.log.read_eval_log`` when present."""
    log_path = Path(path)
    payload: dict[str, Any] | None = None
    try:
        from inspect_ai.log import read_eval_log
    except Exception:  # noqa: BLE001 - inspect is an optional dependency
        read_eval_log = None
    if read_eval_log is not None:
        try:
            log = read_eval_log(str(log_path))
        except Exception:  # noqa: BLE001 - fixture logs are plain JSON
            payload = None
        else:
            if hasattr(log, "model_dump"):
                payload = log.model_dump()
            else:
                payload = json.loads(log.model_dump_json())
    if payload is None:
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    return {
        "score": extract_score(payload),
        "samples": extract_samples(payload),
        "sample_scores": extract_sample_scores(payload),
        "status": payload.get("status"),
    }


def newest_log(log_dir: Path | str) -> Path | None:
    directory = Path(log_dir)
    candidates = sorted(
        [*directory.glob("*.eval"), *directory.glob("*.json")],
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def run_category(
    *,
    team_id: str,
    category: str,
    config: ChallengeConfig,
    output_dir: Path | str,
    smoke_test: bool = False,
    holdout_ids: set[str] | None = None,
    exec_: Callable[..., Any] = subprocess.run,
    timeout_sec: float = DEFAULT_CATEGORY_TIMEOUT_SEC,
    stream: bool = False,
    display: str | None = None,
) -> CategoryScore:
    log_dir = Path(output_dir) / "inspect_logs" / category
    log_dir.mkdir(parents=True, exist_ok=True)
    command = build_inspect_command(
        team_id=team_id,
        category=category,
        config=config,
        log_dir=log_dir,
        smoke_test=smoke_test,
        display=display,
    )
    environment = dict(os.environ)
    environment["VLLM_BASE_URL"] = f"http://{config.vllm.host}:{config.vllm.port}/v1"
    environment["VLLM_API_KEY"] = VLLM_API_KEY
    try:
        completed = exec_(
            command,
            capture_output=not stream,
            text=True,
            env=environment,
            timeout=timeout_sec,
            **({"stderr": subprocess.STDOUT} if stream else {}),
        )
    except subprocess.TimeoutExpired:
        return CategoryScore(category, None, 0, None, f"timeout after {timeout_sec:g}s")
    if completed.returncode != 0:
        tail = ((completed.stderr or completed.stdout or "").strip())[-500:]
        return CategoryScore(
            category,
            None,
            0,
            None,
            f"inspect exited {completed.returncode}: {tail or 'see the live log'}",
        )
    log_path = newest_log(log_dir)
    if log_path is None:
        return CategoryScore(category, None, 0, None, f"no eval log written under {log_dir}")
    try:
        parsed = parse_eval_log(log_path)
    except Exception as exc:  # noqa: BLE001 - a corrupt log is a failed category, not a crash
        return CategoryScore(category, None, 0, str(log_path), f"unreadable log: {exc}")
    if holdout_ids:
        if not parsed["sample_scores"]:
            return CategoryScore(
                category,
                None,
                0,
                str(log_path),
                "log carries no per-sample scores for the holdout filter",
                "holdout",
            )
        scoped = {
            sample_id: score
            for sample_id, score in parsed["sample_scores"].items()
            if sample_id in holdout_ids
        }
        missing = sorted(set(holdout_ids) - set(scoped))
        if missing:
            return CategoryScore(
                category,
                None,
                len(scoped),
                str(log_path),
                f"holdout incomplete: {len(missing)} of {len(holdout_ids)} ids are absent "
                f"from the eval log (first: {missing[0]})",
                "holdout",
            )
        score = sum(scoped.values()) / len(scoped)
        return CategoryScore(
            category, float(score), len(scoped), str(log_path), scope="holdout"
        )
    if parsed["score"] is None:
        return CategoryScore(
            category, None, parsed["samples"], str(log_path), "log carries no numeric score"
        )
    return CategoryScore(category, float(parsed["score"]), parsed["samples"], str(log_path))


def run_livebench(
    *,
    team_id: str,
    config: ChallengeConfig,
    output_dir: Path | str,
    smoke_test: bool = False,
    exec_: Callable[..., Any] = subprocess.run,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run every configured category and average them unweighted (SPEC.md §4.3)."""
    if not config.benchmarks.livebench.enabled:
        raise LiveBenchError("benchmarks.livebench.enabled is false; the harness scores LiveBench")
    holdout = None if smoke_test else load_holdout_ids(config.benchmarks.livebench.holdout_ids_path)
    if holdout is not None:
        missing = [c for c in config.benchmarks.livebench.categories if not holdout.get(c)]
        if missing:
            raise LiveBenchError(
                f"holdout ids are missing categories: {', '.join(missing)}"
            )
    categories = list(config.benchmarks.livebench.categories)
    results = []
    for index, category in enumerate(categories, 1):
        if progress is not None:
            progress(f"{category} ({index}/{len(categories)})")
        results.append(
            run_category(
                team_id=team_id,
                category=category,
                config=config,
                output_dir=output_dir,
                smoke_test=smoke_test,
                holdout_ids=set(holdout[category]) if holdout is not None else None,
                exec_=exec_,
                stream=progress is not None,
                display="plain" if progress is not None else None,
            )
        )
        if progress is not None:
            progress(
                f"{category} finished · {results[-1].samples} samples · "
                f"score {results[-1].score}"
            )
    scores = [result.score for result in results]
    complete = len(scores) == len(results) and all(score is not None for score in scores)
    return {
        "livebench_avg": sum(s for s in scores if s is not None) / len(results)
        if complete
        else None,
        "livebench_categories": {result.category: result.score for result in results},
        "livebench_samples": {result.category: result.samples for result in results},
        "livebench_scopes": {result.category: result.scope for result in results},
        "livebench_logs": {result.category: result.log_path for result in results},
        "livebench_errors": {
            result.category: result.error for result in results if result.score is None
        },
    }
