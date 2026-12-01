"""A GPU-free end-to-end run of the real pipeline against the mock model server.

``make demo`` and the Phase 4 test both call :func:`run_demo`, so the repository has exactly one
mocked pipeline: the same validator, the same sanity and holdout runners, the same scoring, and the
same leaderboard generator that the judging run uses. Only the model server and the LiveBench step
are stood in for — LiveBench is a fixture score here because ``inspect_evals`` is an optional
dependency that is not installed on a development machine.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from .config import ChallengeConfig, default_challenge_config_path, load_challenge
from .leaderboard import generate
from .mockserver import MockModelServer
from .runners.holdout_runner import run_holdout
from .runners.sanity_runner import MmluSample, run_sanity
from .scoring import (
    FLAG_FORGETTING,
    Baseline,
    build_scoring_block,
    build_success_payload,
    forgetting_flag,
    write_json,
)
from .validator import validate_and_record
from .vllm_manager import hardware_payload

DEMO_BASE_LIVEBENCH = 0.3500
DEMO_TEAM_LIVEBENCH = {"team_alpha": 0.4200, "team_beta": 0.3100}
DEMO_CATEGORIES = ("instruction_following", "data_analysis")
DEMO_MMLU_ITEMS = 10

HOLDOUT_ITEMS = [
    {
        "id": "ph_001",
        "prompt": "Return a JSON object with keys 'city' and 'count' for Paris, three of them.",
        "verifier": "json_keys",
        "expected": ["city", "count"],
    },
    {
        "id": "ph_002",
        "prompt": "List exactly 4 fruits as bullet points without using the letter 'e'.",
        "verifier": "regex_and_forbidden",
        "expected": {"min_bullets": 4, "max_bullets": 4, "forbidden_chars": ["e", "E"]},
    },
    {
        "id": "ph_003",
        "prompt": "What is the capital of France? Answer with the city name only.",
        "verifier": "exact_match",
        "expected": "Paris",
    },
]


class DemoError(RuntimeError):
    """The mocked pipeline could not complete, which means the harness itself is broken."""


def mmlu_fixture(count: int = DEMO_MMLU_ITEMS) -> list[MmluSample]:
    """A fixed MMLU-shaped sample: seven A answers, then one each of B, C and D."""
    answers = [0] * 7 + [1, 2, 3]
    samples = []
    for index in range(count):
        samples.append(
            MmluSample(
                question=f"Fixture question {index + 1}?",
                choices=(
                    f"option-a-{index}",
                    f"option-b-{index}",
                    f"option-c-{index}",
                    f"option-d-{index}",
                ),
                answer_index=answers[index % len(answers)],
            )
        )
    return samples


def demo_config(holdout_path: Path) -> ChallengeConfig:
    """``configs/challenge.yaml`` with the private holdout pointed at the demo fixture."""
    config = load_challenge(default_challenge_config_path())
    private = config.benchmarks.private_holdout.model_copy(
        update={"enabled": True, "path": str(holdout_path)}
    )
    benchmarks = config.benchmarks.model_copy(update={"private_holdout": private})
    return config.model_copy(update={"benchmarks": benchmarks})


def write_holdout(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in HOLDOUT_ITEMS),
        encoding="utf-8",
    )
    return path


def _manifest_text(team_id: str, display_name: str, technique: str) -> str:
    return (
        f'team_id: "{team_id}"\n'
        f'display_name: "{display_name}"\n'
        'members: ["alice", "bob"]\n'
        f'technique: "{technique}"\n'
        'submission_type: "local_weights"\n'
        'model_source: "weights"\n'
        "revision: null\n"
        "system_prompt: null\n"
        'notes: "Mock fixture: a 64-parameter safetensors file, not a real checkpoint."\n'
    )


def _write_model_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    save_file({"embed": np.zeros((8, 8), dtype=np.float32)}, str(path / "model.safetensors"))


def materialise_submissions(root: Path) -> dict[str, Path]:
    """Three manifests: two valid local checkpoints and one whose weights are missing."""
    manifests: dict[str, Path] = {}
    for team_id, display_name, technique in (
        ("team_alpha", "Team Alpha", "grpo-lora"),
        ("team_beta", "Team Beta", "sft-distill"),
    ):
        directory = root / team_id
        _write_model_dir(directory / "weights")
        manifest = directory / "submission.yaml"
        manifest.write_text(_manifest_text(team_id, display_name, technique), encoding="utf-8")
        manifests[team_id] = manifest
    broken = root / "team_broken" / "submission.yaml"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_text(_manifest_text("team_broken", "Team Broken", "dpo"), encoding="utf-8")
    manifests["team_broken"] = broken
    return manifests


def _team_metrics(
    livebench_avg: float, sanity: dict[str, Any], holdout: dict[str, Any]
) -> dict[str, Any]:
    return {
        "livebench_avg": livebench_avg,
        "livebench_categories": {category: livebench_avg for category in DEMO_CATEGORIES},
        "livebench_source": "fixture",
        "holdout_accuracy": holdout["holdout_accuracy"],
        "holdout_samples": holdout["holdout_samples"],
        "holdout_verifiers": holdout["holdout_verifiers"],
        "retention_accuracy": sanity["retention_accuracy"],
        "format_compliance_rate": sanity["format_compliance_rate"],
        "median_tps": sanity["median_tps"],
        "p95_latency_sec": sanity["p95_latency_sec"],
        "mean_completion_tokens": sanity["mean_completion_tokens"],
        "sanity_samples": sanity["sanity_samples"],
        "peak_vram_mb": None,
    }


def run_demo(workdir: Path | str) -> dict[str, Any]:
    root = Path(workdir)
    results = root / "results"
    holdout_path = write_holdout(root / "eval_sets" / "private_holdout.jsonl")
    config = demo_config(holdout_path)
    manifests = materialise_submissions(root / "submissions")
    samples = mmlu_fixture()
    hardware = hardware_payload()
    weights = config.scoring.weights.model_dump()
    teams: dict[str, Any] = {}

    with MockModelServer(models=["base", "team_alpha", "team_beta"]) as server:
        base_sanity = run_sanity(
            team_id="base",
            base_url=server.base_url,
            config=config,
            output_dir=results / "runs" / "base",
            samples=samples,
            smoke_test=True,
        )
        baseline_payload = {
            "schema_version": "1",
            "kind": "baseline",
            "base_model": config.challenge.base_model,
            "dtype": config.vllm.dtype,
            "hardware": hardware,
            "smoke_test": True,
            "livebench_source": "fixture",
            "metrics": {
                "livebench_avg": DEMO_BASE_LIVEBENCH,
                "livebench_categories": {c: DEMO_BASE_LIVEBENCH for c in DEMO_CATEGORIES},
                "retention_accuracy": base_sanity["retention_accuracy"],
                "format_compliance_rate": base_sanity["format_compliance_rate"],
                "median_tps": base_sanity["median_tps"],
                "p95_latency_sec": base_sanity["p95_latency_sec"],
                "mean_completion_tokens": base_sanity["mean_completion_tokens"],
                "sanity_samples": base_sanity["sanity_samples"],
                "peak_vram_mb": None,
            },
        }
        write_json(results / "baseline.json", baseline_payload)
        baseline = Baseline.from_payload(baseline_payload)

        for team_id, livebench_avg in DEMO_TEAM_LIVEBENCH.items():
            validation = validate_and_record(manifests[team_id], config, results)
            if not validation.passed:
                raise DemoError(f"{team_id} must pass validation: {validation.summary()}")
            assert validation.manifest is not None
            sanity = run_sanity(
                team_id=team_id,
                base_url=server.base_url,
                config=config,
                output_dir=results / "runs" / team_id,
                samples=samples,
                smoke_test=True,
            )
            holdout = run_holdout(
                team_id=team_id,
                base_url=server.base_url,
                config=config,
                output_dir=results / "runs" / team_id,
                smoke_test=True,
            )
            scoring_block = build_scoring_block(
                livebench_avg=livebench_avg,
                format_compliance_rate=sanity["format_compliance_rate"],
                retention_accuracy=sanity["retention_accuracy"],
                median_tps=sanity["median_tps"],
                baseline=baseline,
                weights=weights,
                holdout_accuracy=holdout["holdout_accuracy"],
                holdout_weight=config.scoring.private_holdout_weight,
                efficiency_cap_ratio=config.scoring.efficiency_cap_ratio,
            )
            flags = []
            if forgetting_flag(
                sanity["retention_accuracy"],
                baseline.retention_accuracy,
                config.scoring.retention_catastrophic_floor,
            ):
                flags.append(FLAG_FORGETTING)
            payload = build_success_payload(
                team_id=team_id,
                display_name=validation.manifest.display_name,
                technique=validation.manifest.technique,
                submission_type=validation.manifest.submission_type.value,
                manifest_path=str(validation.manifest_path),
                model_ref=validation.model_ref,
                fingerprint=validation.fingerprint,
                dtype=config.vllm.dtype,
                hardware=hardware,
                metrics=_team_metrics(livebench_avg, sanity, holdout),
                scoring=scoring_block,
                flags=flags,
            )
            write_json(results / "runs" / team_id / "result.json", payload)
            teams[team_id] = {
                "status": "SUCCESS",
                "composite_score": scoring_block["composite_score"],
                "retention_accuracy": sanity["retention_accuracy"],
                "format_compliance_rate": sanity["format_compliance_rate"],
                "holdout_accuracy": holdout["holdout_accuracy"],
                "flags": flags,
            }

        broken = validate_and_record(manifests["team_broken"], config, results)
        if broken.passed:
            raise DemoError("team_broken has no weights on disk and must fail validation")
        teams["team_broken"] = {
            "status": "FAILED_VALIDATION",
            "composite_score": None,
            "reason": broken.primary_reason,
        }

    artifacts = generate(results, config)
    return {
        "workdir": str(root),
        "results_dir": str(results),
        "leaderboard": str(artifacts["markdown"]),
        "csv": str(artifacts["csv"]),
        "summary": str(artifacts["summary"]),
        "baseline": baseline_payload["metrics"],
        "teams": teams,
        "note": "LiveBench scores are fixtures: inspect_evals is not installed on this machine.",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the mocked end-to-end pipeline (no GPU).")
    parser.add_argument("--workdir", default="results/demo")
    args = parser.parse_args(argv)
    report = run_demo(Path(args.workdir))
    baseline = report["baseline"]
    print("Mocked end-to-end harness run (no GPU, no model download)")
    print(
        f"  baseline    LiveBench {baseline['livebench_avg']:.4f} (fixture) · "
        f"retention {baseline['retention_accuracy'] * 100:.1f}% · "
        f"median {baseline['median_tps']:.1f} tok/s"
    )
    for team_id, info in report["teams"].items():
        if info["status"] == "SUCCESS":
            print(
                f"  {team_id:<12} composite {info['composite_score']:.2f}  SUCCESS"
                f"  format {info['format_compliance_rate'] * 100:.0f}%"
                f"  retention {info['retention_accuracy'] * 100:.0f}%"
                f"  {' '.join(info['flags'])}".rstrip()
            )
        else:
            print(f"  {team_id:<12} {info['status']}  {info['reason']}")
    print(f"  note        {report['note']}")
    print(f"LEADERBOARD.md -> {report['leaderboard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
