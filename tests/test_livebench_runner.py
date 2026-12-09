"""Phase 4 support: the inspect command it builds and the eval-log parser it reads."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hackathon_eval.config import ChallengeConfig
from hackathon_eval.runners.livebench_runner import (
    build_inspect_command,
    parse_eval_log,
    run_category,
    run_livebench,
)
from support import challenge_dict

FIXTURE = Path(__file__).parent / "fixtures" / "livebench_sample_log.json"


def config(**overrides) -> ChallengeConfig:
    return ChallengeConfig.model_validate(challenge_dict(**overrides))


def _error_log(score: float) -> str:
    return json.dumps(
        {
            "status": "success",
            "results": {
                "completed_samples": 5,
                "scores": [
                    {
                        "name": "livebench",
                        "metrics": {"accuracy": {"name": "accuracy", "value": score}},
                    }
                ],
            },
        }
    )


def test_inspect_command_matches_the_spec():
    command = build_inspect_command(
        team_id="team_alpha",
        category="instruction_following",
        config=config(),
        log_dir="results/runs/team_alpha/inspect_logs/instruction_following",
    )
    assert Path(command[0]).name == "inspect"
    assert command[1:] == [
        "eval",
        "inspect_evals/livebench",
        "--model",
        "vllm/team_alpha",
        "--max-tokens",
        "1024",
        "--temperature",
        "0.6",
        "--top-p",
        "0.95",
        "--max-connections",
        "16",
        "-M",
        "lazy_init=false",
        "--log-dir",
        "results/runs/team_alpha/inspect_logs/instruction_following",
        "-T",
        "livebench_release_date=2024-11-25",
        "-T",
        "category=instruction_following",
    ]


def test_smoke_test_appends_limit_5():
    command = build_inspect_command(
        team_id="team_alpha",
        category="data_analysis",
        config=config(),
        log_dir="logs",
        smoke_test=True,
    )
    assert command[-2:] == ["--limit", "5"]


def test_command_dials_come_from_the_config():
    command = build_inspect_command(
        team_id="team_alpha",
        category="data_analysis",
        config=config(
            benchmarks__livebench__max_connections=2,
            decoding__max_tokens=512,
            decoding__temperature=0.2,
        ),
        log_dir="logs",
    )
    assert command[command.index("--max-connections") + 1] == "2"
    assert command[command.index("--max-tokens") + 1] == "512"
    assert command[command.index("--temperature") + 1] == "0.2"


def test_parse_eval_log_on_the_checked_in_fixture():
    parsed = parse_eval_log(FIXTURE)
    assert parsed["score"] == pytest.approx(0.42)
    assert parsed["samples"] == 200
    assert parsed["status"] == "success"


def test_run_livebench_averages_the_configured_categories(tmp_path):
    def fake_run(command, **kwargs):
        assert kwargs["env"]["VLLM_API_KEY"] == "inspectai"
        assert kwargs["env"]["VLLM_BASE_URL"] == "http://127.0.0.1:8000/v1"
        log_dir = Path(command[command.index("--log-dir") + 1])
        task_args = [command[i + 1] for i, token in enumerate(command) if token == "-T"]
        category = dict(argument.split("=", 1) for argument in task_args)["category"]
        scores = {"instruction_following": 0.42, "data_analysis": 0.40}
        (log_dir / f"{category}.eval").write_text(_error_log(scores[category]))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    result = run_livebench(
        team_id="team_alpha",
        config=config(),
        output_dir=tmp_path,
        smoke_test=True,
        exec_=fake_run,
    )
    assert result["livebench_avg"] == pytest.approx(0.41)
    assert result["livebench_categories"] == {
        "instruction_following": 0.42,
        "data_analysis": 0.40,
    }
    assert result["livebench_samples"] == {"instruction_following": 5, "data_analysis": 5}
    assert result["livebench_errors"] == {}


def test_a_failing_inspect_run_is_reported_not_raised(tmp_path):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="inspect exploded")

    result = run_livebench(
        team_id="team_alpha", config=config(), output_dir=tmp_path, exec_=fake_run
    )
    assert result["livebench_avg"] is None
    assert set(result["livebench_errors"]) == {"instruction_following", "data_analysis"}
    assert "inspect exploded" in result["livebench_errors"]["instruction_following"]


def test_a_timeout_becomes_a_category_error(tmp_path):
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))

    score = run_category(
        team_id="team_alpha",
        category="data_analysis",
        config=config(),
        output_dir=tmp_path,
        exec_=fake_run,
    )
    assert score.score is None
    assert "timeout" in score.error


def test_a_run_without_a_log_is_a_category_error(tmp_path):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    score = run_category(
        team_id="team_alpha",
        category="data_analysis",
        config=config(),
        output_dir=tmp_path,
        exec_=fake_run,
    )
    assert score.score is None
    assert "no eval log written" in score.error


def test_a_log_without_a_numeric_score_is_a_category_error(tmp_path):
    def fake_run(command, **kwargs):
        log_dir = Path(command[command.index("--log-dir") + 1])
        (log_dir / "empty.eval").write_text(json.dumps({"status": "success", "results": {}}))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    score = run_category(
        team_id="team_alpha",
        category="data_analysis",
        config=config(),
        output_dir=tmp_path,
        exec_=fake_run,
    )
    assert score.score is None
    assert "no numeric score" in score.error


def _sample_log(scores: dict[str, float]) -> str:
    return json.dumps(
        {
            "status": "success",
            "results": {
                "completed_samples": len(scores),
                "scores": [
                    {"metrics": {"accuracy": {"value": sum(scores.values()) / len(scores)}}}
                ],
            },
            "samples": [
                {"id": sample_id, "scores": {"livebench_scorer": {"value": score}}}
                for sample_id, score in scores.items()
            ],
        }
    )


def test_holdout_ids_score_only_the_selected_samples(tmp_path):
    def fake_run(command, **kwargs):
        log_dir = Path(command[command.index("--log-dir") + 1])
        (log_dir / "run.eval").write_text(_sample_log({"a": 0.0, "b": 1.0, "c": 1.0}))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    score = run_category(
        team_id="team_alpha",
        category="instruction_following",
        config=config(),
        output_dir=tmp_path,
        holdout_ids={"b", "c"},
        exec_=fake_run,
    )
    assert score.score == pytest.approx(1.0)
    assert score.samples == 2
    assert score.scope == "holdout"


def test_a_missing_holdout_sample_is_a_category_error(tmp_path):
    def fake_run(command, **kwargs):
        log_dir = Path(command[command.index("--log-dir") + 1])
        (log_dir / "run.eval").write_text(_sample_log({"a": 1.0}))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    score = run_category(
        team_id="team_alpha",
        category="instruction_following",
        config=config(),
        output_dir=tmp_path,
        holdout_ids={"a", "b"},
        exec_=fake_run,
    )
    assert score.score is None
    assert "holdout incomplete" in score.error
    assert score.scope == "holdout"


def test_inspect_command_can_force_a_plain_display():
    command = build_inspect_command(
        team_id="team_alpha",
        category="instruction_following",
        config=config(),
        log_dir="logs",
        display="plain",
    )
    assert command[-2:] == ["--display", "plain"]


def test_progress_reports_category_and_sample_counts(tmp_path):
    messages = []

    def fake_run(command, **kwargs):
        assert kwargs.get("stderr") == subprocess.STDOUT
        log_dir = Path(command[command.index("--log-dir") + 1])
        task_args = [command[i + 1] for i, token in enumerate(command) if token == "-T"]
        category = dict(argument.split("=", 1) for argument in task_args)["category"]
        scores = {"instruction_following": 0.42, "data_analysis": 0.40}
        (log_dir / f"{category}.eval").write_text(_error_log(scores[category]))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    run_livebench(
        team_id="team_alpha",
        config=config(),
        output_dir=tmp_path,
        exec_=fake_run,
        progress=messages.append,
    )

    assert messages[0] == "instruction_following (1/2)"
    assert any("instruction_following finished" in message for message in messages)
    assert messages[-1] == "data_analysis finished · 5 samples · score 0.4"
