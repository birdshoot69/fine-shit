"""The five CLI commands of SPEC.md §6.1.

``validate`` never needs a GPU. ``baseline``, ``run`` and ``run-all`` orchestrate one vLLM
subprocess at a time and write a result record per team, whatever happens; ``leaderboard`` only
reads what is on disk.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import typer

from . import __version__
from .config import ChallengeConfig, ConfigError, load_challenge
from .leaderboard import LeaderboardError, generate
from .runners.holdout_runner import HoldoutError, run_holdout
from .runners.livebench_runner import LiveBenchError, load_holdout_ids, run_livebench
from .runners.sanity_runner import run_sanity
from .scoring import (
    FLAG_FORGETTING,
    STATUS_EVAL_TIMEOUT,
    STATUS_RUNTIME_ERROR,
    STATUS_SERVER_STARTUP_ERROR,
    STATUS_SUCCESS,
    Baseline,
    build_scoring_block,
    build_success_payload,
    error_result_payload,
    forgetting_flag,
    read_json,
    write_json,
)
from .validator import ValidationResult, validate_and_record
from .vllm_manager import (
    ServerStartupError,
    VLLMServer,
    hardware_matches_baseline,
    hardware_payload,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    help=(
        "Deterministic evaluation and leaderboard harness for the Sub-1B LLM fine-tuning "
        f"hackathon — hackathon-eval {__version__}."
    ),
)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def _holdout_scope_mismatch(
    config: ChallengeConfig, baseline_payload: dict[str, Any], *, smoke_test: bool
) -> str | None:
    """Refuse to mix a holdout-scored baseline with a full-source run, or the reverse."""
    metrics = baseline_payload.get("metrics") or {}
    baseline_scopes = metrics.get("livebench_scopes")
    if baseline_scopes:
        baseline_holdout = any(scope == "holdout" for scope in baseline_scopes.values())
        current_holdout = (
            False
            if smoke_test
            else load_holdout_ids(config.benchmarks.livebench.holdout_ids_path) is not None
        )
        if baseline_holdout != current_holdout:
            return (
                "the baseline LiveBench scope differs from this run; regenerate the baseline "
                "with the same data/holdout files present"
            )
    baseline_retention = metrics.get("retention_scope")
    if baseline_retention in ("holdout", "sample"):
        mmlu_path = config.benchmarks.sanity_mmlu.holdout_ids_path
        current_retention = bool(mmlu_path and Path(mmlu_path).is_file())
        if (baseline_retention == "holdout") != current_retention:
            return (
                "the baseline MMLU scope differs from this run; regenerate the baseline "
                "with the same data/holdout files present"
            )
    return None


def _challenge(path: Path | None) -> ChallengeConfig:
    try:
        return load_challenge(path)
    except ConfigError as exc:
        typer.echo(f"config error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _stage(message: str) -> None:
    typer.echo(f"[stage] {message}", err=True)


def _progress(message: str) -> None:
    typer.echo(f"[progress] {message}", err=True)


def _record_error(
    *,
    team_id: str,
    output_dir: Path,
    status: str,
    detail: str,
    config: ChallengeConfig,
    validation: ValidationResult | None = None,
    hardware: dict[str, Any] | None = None,
) -> int:
    manifest = validation.manifest if validation is not None else None
    payload = error_result_payload(
        team_id=team_id,
        status=status,
        reason=status,
        detail=detail,
        display_name=manifest.display_name if manifest else None,
        technique=manifest.technique if manifest else None,
        submission_type=manifest.submission_type.value if manifest else None,
        manifest_path=str(validation.manifest_path) if validation is not None else None,
        fingerprint=validation.fingerprint if validation is not None else None,
        dtype=config.vllm.dtype,
        hardware=hardware,
    )
    write_json(output_dir / "runs" / team_id / "result.json", payload)
    typer.echo(f"{team_id}: {status} - {detail}", err=True)
    return 1


def _livebench_failure(livebench: dict[str, Any]) -> tuple[str, str]:
    errors = livebench.get("livebench_errors") or {}
    detail = "; ".join(f"{category}: {message}" for category, message in errors.items())
    detail = detail or "LiveBench produced no score"
    if any("timeout" in str(message) for message in errors.values()):
        return STATUS_EVAL_TIMEOUT, detail
    return STATUS_RUNTIME_ERROR, detail


def _run_suites(
    *,
    served_name: str,
    config: ChallengeConfig,
    run_dir: Path,
    base_url: str,
    smoke_test: bool,
    system_prompt: str | None,
    timings: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    started = time.monotonic()
    _stage("LiveBench")
    livebench = run_livebench(
        team_id=served_name,
        config=config,
        output_dir=run_dir,
        smoke_test=smoke_test,
        progress=lambda message: _progress(f"LiveBench {message}"),
    )
    timings["livebench"] = time.monotonic() - started
    started = time.monotonic()
    _stage("MMLU retention and warm-up")
    sanity = run_sanity(
        team_id=served_name,
        base_url=base_url,
        config=config,
        output_dir=run_dir,
        smoke_test=smoke_test,
        system_prompt=system_prompt,
        progress=lambda message: _progress(f"MMLU {message}"),
    )
    timings["sanity"] = time.monotonic() - started
    started = time.monotonic()
    _stage("private holdout")
    holdout = run_holdout(
        team_id=served_name,
        base_url=base_url,
        config=config,
        output_dir=run_dir,
        smoke_test=smoke_test,
        system_prompt=system_prompt,
        progress=lambda message: _progress(f"holdout {message}"),
    )
    timings["holdout"] = time.monotonic() - started
    return livebench, sanity, holdout


@app.command()
def validate(
    path: Path = typer.Argument(..., help="Path to a submission.yaml."),
    config: Path | None = typer.Option(
        None, "--config", help="Challenge config (default: configs/challenge.yaml)."
    ),
    output_dir: Path = typer.Option(
        Path("results"), "--output-dir", help="Where a FAILED_VALIDATION record is written."
    ),
) -> None:
    """Run the anti-cheat and schema checks without a GPU."""
    challenge = _challenge(config)
    result = validate_and_record(path, challenge, output_dir)
    typer.echo(result.summary())
    if not result.passed:
        typer.echo(f"wrote {output_dir / 'runs' / result.team_id / 'result.json'}", err=True)
        raise typer.Exit(code=1)


@app.command()
def baseline(
    smoke_test: bool = typer.Option(
        False, "--smoke-test", help="5 LiveBench items per category, 10 MMLU items."
    ),
    force: bool = typer.Option(False, "--force", help="Recompute even if a baseline exists."),
    config: Path | None = typer.Option(None, "--config", help="Challenge config."),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Artifact directory."),
) -> None:
    """Evaluate the untouched base model and write results/baseline.json."""
    challenge = _challenge(config)
    baseline_path = output_dir / "baseline.json"
    if baseline_path.is_file() and not force:
        typer.echo(f"{baseline_path} already exists; pass --force to recompute it")
        return

    run_dir = output_dir / "runs" / "baseline"
    hardware = hardware_payload()
    timings: dict[str, float] = {}
    started = time.monotonic()
    server = VLLMServer(
        vllm=challenge.vllm,
        team_id="baseline",
        log_path=run_dir / "vllm.log",
        model_ref=challenge.challenge.base_model,
    )
    _stage("starting vLLM for the baseline (warm-up)")
    try:
        with server:
            timings["startup"] = time.monotonic() - started
            _stage("vLLM ready; measuring the baseline")
            livebench, sanity, _ = _run_suites(
                served_name="baseline",
                config=challenge,
                run_dir=run_dir,
                base_url=server.base_url,
                smoke_test=smoke_test,
                system_prompt=None,
                timings=timings,
            )
    except ServerStartupError as exc:
        typer.echo(f"baseline: server did not start: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (LiveBenchError, HoldoutError) as exc:
        typer.echo(f"baseline: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    timings["total"] = time.monotonic() - started

    if livebench["livebench_avg"] is None:
        typer.echo(f"baseline: {_livebench_failure(livebench)[1]}", err=True)
        raise typer.Exit(code=1)

    payload = {
        "schema_version": "1",
        "kind": "baseline",
        "base_model": challenge.challenge.base_model,
        "dtype": challenge.vllm.dtype,
        "hardware": hardware,
        "smoke_test": smoke_test,
        "config_fingerprint": challenge.fingerprint(),
        "livebench_source": "inspect",
        "metrics": {
            "livebench_avg": livebench["livebench_avg"],
            "livebench_categories": livebench["livebench_categories"],
            "livebench_samples": livebench["livebench_samples"],
            "livebench_scopes": livebench.get("livebench_scopes"),
            "livebench_source": "inspect",
            "retention_accuracy": sanity["retention_accuracy"],
            "retention_scope": sanity.get("retention_scope"),
            "format_compliance_rate": sanity["format_compliance_rate"],
            "median_tps": sanity["median_tps"],
            "p95_latency_sec": sanity["p95_latency_sec"],
            "mean_completion_tokens": sanity["mean_completion_tokens"],
            "sanity_samples": sanity["sanity_samples"],
            "peak_vram_mb": server.peak_vram_mb,
        },
        "wall_clock_sec": timings,
    }
    write_json(baseline_path, payload)
    typer.echo(
        f"baseline: LiveBench {payload['metrics']['livebench_avg']:.4f} · retention "
        f"{payload['metrics']['retention_accuracy'] * 100:.1f}% · "
        f"{payload['metrics']['median_tps']:.1f} tok/s · peak VRAM "
        f"{server.peak_vram_mb} MiB"
    )
    typer.echo(f"wrote {baseline_path}")


def _run_one(
    *,
    team_id: str,
    config: ChallengeConfig,
    submissions_dir: Path,
    output_dir: Path,
    smoke_test: bool,
) -> int:
    manifest_path = submissions_dir / team_id / "submission.yaml"
    validation = validate_and_record(manifest_path, config, output_dir)
    if not validation.passed:
        typer.echo(validation.summary())
        return 1
    manifest = validation.manifest
    assert manifest is not None

    baseline_path = output_dir / "baseline.json"
    if not baseline_path.is_file():
        typer.echo(
            f"{baseline_path} is missing: run `hackathon-eval baseline` on this GPU first", err=True
        )
        return 1
    baseline_payload = read_json(baseline_path)
    baseline = Baseline.from_payload(baseline_payload)
    mismatch = _holdout_scope_mismatch(config, baseline_payload, smoke_test=smoke_test)
    if mismatch is not None:
        typer.echo(f"refusing to score {team_id}: {mismatch}", err=True)
        return 1
    hardware = hardware_payload()
    compatible, reason = hardware_matches_baseline(baseline_payload.get("hardware"), hardware)
    if not compatible:
        typer.echo(f"refusing to score {team_id}: {reason}", err=True)
        return 1

    run_dir = output_dir / "runs" / team_id
    timings: dict[str, float] = {}
    started = time.monotonic()
    server = VLLMServer(
        vllm=config.vllm,
        team_id=team_id,
        log_path=run_dir / "vllm.log",
        model_ref=validation.model_ref,
        adapter_ref=validation.adapter_ref,
    )
    _stage(f"starting vLLM for {team_id} (warm-up)")
    try:
        with server:
            timings["startup"] = time.monotonic() - started
            _stage(f"vLLM ready; measuring {team_id}")
            livebench, sanity, holdout = _run_suites(
                served_name=team_id,
                config=config,
                run_dir=run_dir,
                base_url=server.base_url,
                smoke_test=smoke_test,
                system_prompt=manifest.system_prompt,
                timings=timings,
            )
    except ServerStartupError as exc:
        return _record_error(
            team_id=team_id,
            output_dir=output_dir,
            status=STATUS_SERVER_STARTUP_ERROR,
            detail=str(exc),
            config=config,
            validation=validation,
            hardware=hardware,
        )
    except (LiveBenchError, HoldoutError) as exc:
        return _record_error(
            team_id=team_id,
            output_dir=output_dir,
            status=STATUS_RUNTIME_ERROR,
            detail=str(exc),
            config=config,
            validation=validation,
            hardware=hardware,
        )
    except Exception as exc:  # noqa: BLE001 - every failure becomes an auditable record
        return _record_error(
            team_id=team_id,
            output_dir=output_dir,
            status=STATUS_RUNTIME_ERROR,
            detail=f"{type(exc).__name__}: {exc}",
            config=config,
            validation=validation,
            hardware=hardware,
        )
    timings["total"] = time.monotonic() - started

    if livebench["livebench_avg"] is None:
        status, detail = _livebench_failure(livebench)
        return _record_error(
            team_id=team_id,
            output_dir=output_dir,
            status=status,
            detail=detail,
            config=config,
            validation=validation,
            hardware=hardware,
        )

    metrics = {
        "livebench_avg": livebench["livebench_avg"],
        "livebench_categories": livebench["livebench_categories"],
        "livebench_samples": livebench["livebench_samples"],
        "livebench_scopes": livebench.get("livebench_scopes"),
        "livebench_source": "inspect",
        "holdout_accuracy": holdout.get("holdout_accuracy"),
        "holdout_samples": holdout.get("holdout_samples"),
        "holdout_verifiers": holdout.get("holdout_verifiers"),
        "retention_accuracy": sanity["retention_accuracy"],
        "retention_scope": sanity.get("retention_scope"),
        "format_compliance_rate": sanity["format_compliance_rate"],
        "median_tps": sanity["median_tps"],
        "p95_latency_sec": sanity["p95_latency_sec"],
        "mean_completion_tokens": sanity["mean_completion_tokens"],
        "sanity_samples": sanity["sanity_samples"],
        "peak_vram_mb": server.peak_vram_mb,
    }
    scoring_block = build_scoring_block(
        livebench_avg=metrics["livebench_avg"],
        format_compliance_rate=metrics["format_compliance_rate"],
        retention_accuracy=metrics["retention_accuracy"],
        median_tps=metrics["median_tps"],
        baseline=baseline,
        weights=config.scoring.weights.model_dump(),
        holdout_accuracy=metrics["holdout_accuracy"],
        holdout_weight=config.scoring.private_holdout_weight,
        efficiency_cap_ratio=config.scoring.efficiency_cap_ratio,
    )
    flags = []
    if forgetting_flag(
        metrics["retention_accuracy"],
        baseline.retention_accuracy,
        config.scoring.retention_catastrophic_floor,
    ):
        flags.append(FLAG_FORGETTING)
    payload = build_success_payload(
        team_id=team_id,
        display_name=manifest.display_name,
        technique=manifest.technique,
        submission_type=manifest.submission_type.value,
        manifest_path=str(validation.manifest_path),
        model_ref=validation.model_ref,
        fingerprint=validation.fingerprint,
        dtype=config.vllm.dtype,
        hardware=hardware,
        metrics=metrics,
        scoring=scoring_block,
        flags=flags,
        wall_clock_sec=timings,
    )
    write_json(run_dir / "result.json", payload)
    typer.echo(
        f"{team_id}: SUCCESS composite {scoring_block['composite_score']:.2f} · "
        f"LiveBench {metrics['livebench_avg']:.4f} · retention "
        f"{metrics['retention_accuracy'] * 100:.1f}% · {metrics['median_tps']:.1f} tok/s"
        + (f" · {' '.join(flags)}" if flags else "")
    )
    return 0


@app.command()
def run(
    team_id: str = typer.Argument(..., help="Submission directory name under submissions/."),
    smoke_test: bool = typer.Option(
        False, "--smoke-test", help="5 LiveBench items per category, 10 MMLU items."
    ),
    force: bool = typer.Option(False, "--force", help="Re-run even if a cached SUCCESS exists."),
    config: Path | None = typer.Option(None, "--config", help="Challenge config."),
    submissions_dir: Path = typer.Option(
        Path("submissions"),
        "--submissions-dir",
        help="Directory holding <team_id>/submission.yaml.",
    ),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Artifact directory."),
) -> None:
    """Validate and evaluate one submission."""
    challenge = _challenge(config)
    cached = output_dir / "runs" / team_id / "result.json"
    if cached.is_file() and not force:
        if read_json(cached).get("status") == STATUS_SUCCESS:
            typer.echo(f"{team_id}: cached SUCCESS, skipping (pass --force to re-run)")
            return
    code = _run_one(
        team_id=team_id,
        config=challenge,
        submissions_dir=submissions_dir,
        output_dir=output_dir,
        smoke_test=smoke_test,
    )
    if code:
        raise typer.Exit(code=code)


@app.command("run-all")
def run_all(
    smoke_test: bool = typer.Option(
        False, "--smoke-test", help="5 LiveBench items per category, 10 MMLU items."
    ),
    force: bool = typer.Option(False, "--force", help="Re-run cached SUCCESS submissions."),
    continue_on_error: bool = typer.Option(
        False, "--continue-on-error", help="Keep evaluating after a team fails."
    ),
    config: Path | None = typer.Option(None, "--config", help="Challenge config."),
    submissions_dir: Path = typer.Option(
        Path("submissions"),
        "--submissions-dir",
        help="Directory holding <team_id>/submission.yaml.",
    ),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Artifact directory."),
) -> None:
    """Evaluate every submission sequentially, skipping cached SUCCESS runs."""
    challenge = _challenge(config)
    manifests = sorted(
        path
        for path in submissions_dir.glob("*/submission.yaml")
        if not path.parent.name.startswith("_")
    )
    if not manifests:
        typer.echo(f"no submissions under {submissions_dir}", err=True)
        raise typer.Exit(code=1)

    baseline_path = output_dir / "baseline.json"
    if not baseline_path.is_file():
        typer.echo(
            f"{baseline_path} is missing: run `hackathon-eval baseline` on this GPU first", err=True
        )
        raise typer.Exit(code=1)
    baseline_payload = read_json(baseline_path)
    compatible, reason = hardware_matches_baseline(
        baseline_payload.get("hardware"), hardware_payload()
    )
    if not compatible:
        typer.echo(f"refusing to run: {reason}", err=True)
        raise typer.Exit(code=2)

    failures = 0
    for manifest in manifests:
        team_id = manifest.parent.name
        cached = output_dir / "runs" / team_id / "result.json"
        if cached.is_file() and not force and read_json(cached).get("status") == STATUS_SUCCESS:
            typer.echo(f"{team_id}: cached SUCCESS, skipping")
            continue
        code = _run_one(
            team_id=team_id,
            config=challenge,
            submissions_dir=submissions_dir,
            output_dir=output_dir,
            smoke_test=smoke_test,
        )
        if code:
            failures += 1
            if not continue_on_error:
                typer.echo(
                    f"{team_id}: stopping (pass --continue-on-error to keep going)", err=True
                )
                raise typer.Exit(code=code)
    typer.echo(f"evaluated {len(manifests)} submission(s); {failures} did not finish SUCCESS")
    if failures:
        raise typer.Exit(code=1)


@app.command()
def leaderboard(
    output_dir: Path = typer.Option(Path("results"), "--output-dir", help="Artifact directory."),
    config: Path | None = typer.Option(None, "--config", help="Challenge config."),
) -> None:
    """Aggregate baseline.json and runs/*/result.json into the leaderboard artifacts."""
    challenge = _challenge(config)
    try:
        artifacts = generate(output_dir, challenge)
    except LeaderboardError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for label in ("markdown", "csv", "summary"):
        typer.echo(f"wrote {artifacts[label]}")


if __name__ == "__main__":
    app()
