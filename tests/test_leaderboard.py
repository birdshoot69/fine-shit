"""Phase 2 gate: the three leaderboard artifacts and how they treat failures."""

from __future__ import annotations

import csv
import io

import pytest

from hackathon_eval.config import ChallengeConfig
from hackathon_eval.leaderboard import (
    CSV_COLUMNS,
    LEADERBOARD_CSV,
    LEADERBOARD_MD,
    SUMMARY_JSON,
    LeaderboardError,
    generate,
)
from hackathon_eval.scoring import read_json, write_json
from support import challenge_dict


def _baseline(output_dir, **overrides):
    payload = {
        "schema_version": "1",
        "base_model": "Qwen/Qwen3-0.6B",
        "hardware": {"gpu_name": "Tesla T4", "gpu_memory_mb": 15360},
        "dtype": "float16",
        "smoke_test": True,
        "metrics": {
            "livebench_avg": 0.40,
            "retention_accuracy": 0.70,
            "median_tps": 100.0,
            "peak_vram_mb": 4096,
        },
    }
    payload.update(overrides)
    write_json(output_dir / "baseline.json", payload)


def _result(output_dir, team_id, **overrides):
    payload = {
        "schema_version": "1",
        "team_id": team_id,
        "display_name": team_id.replace("_", " ").title(),
        "technique": "sft",
        "status": "SUCCESS",
        "dtype": "float16",
        "fingerprint": "sha256:" + "0" * 64,
        "metrics": {
            "livebench_avg": 0.50,
            "format_compliance_rate": 0.90,
            "retention_accuracy": 0.70,
            "median_tps": 100.0,
            "peak_vram_mb": 2048,
        },
        "error": None,
        "flags": [],
    }
    payload.update(overrides)
    write_json(output_dir / "runs" / team_id / "result.json", payload)


@pytest.fixture
def populated(tmp_path):
    _baseline(tmp_path)
    _result(tmp_path, "team_alpha")
    _result(
        tmp_path,
        "team_beta",
        metrics={
            "livebench_avg": 0.45,
            "format_compliance_rate": 0.80,
            "retention_accuracy": 0.60,
            "median_tps": 80.0,
            "peak_vram_mb": 2048,
        },
        scoring={"composite_score": 99.0},
    )
    _result(
        tmp_path,
        "team_low",
        metrics={
            "livebench_avg": 0.20,
            "format_compliance_rate": 0.90,
            "retention_accuracy": 0.20,
            "median_tps": 100.0,
            "peak_vram_mb": None,
        },
    )
    _result(
        tmp_path,
        "team_broken",
        status="FAILED_VALIDATION",
        metrics=None,
        error={
            "reason": "MODEL_PATH_NOT_FOUND",
            "summary": "MODEL_PATH_NOT_FOUND: weights missing",
        },
    )
    return tmp_path


def test_generate_writes_all_three_artifacts(populated, challenge):
    paths = generate(populated, challenge)
    assert paths["markdown"].name == LEADERBOARD_MD
    assert paths["csv"].name == LEADERBOARD_CSV
    assert paths["summary"].name == SUMMARY_JSON
    for path in paths.values():
        assert path.is_file()


def test_markdown_ranks_by_composite_and_lists_failures_below(populated, challenge):
    generate(populated, challenge)
    markdown = (populated / LEADERBOARD_MD).read_text()
    assert "| 1 | Team Alpha (`team_alpha`) | 62.00 |" in markdown
    assert "| 2 | Team Beta (`team_beta`) | 54.40 |" in markdown
    assert "| 3 | Team Low (`team_low`) | 36.50 |" in markdown
    assert "FORGETTING_WARNING" in markdown
    assert "## Failed / Disqualified" in markdown
    assert markdown.index("## Ranked") < markdown.index("## Failed / Disqualified")
    assert "FAILED_VALIDATION" in markdown
    assert "MODEL_PATH_NOT_FOUND" in markdown
    assert "Tesla T4" in markdown
    assert "float16" in markdown
    assert "62.00" in markdown and "99.00" not in markdown


def test_csv_has_every_team_and_the_documented_columns(populated, challenge):
    generate(populated, challenge)
    rows = list(csv.reader(io.StringIO((populated / LEADERBOARD_CSV).read_text())))
    assert rows[0] == list(CSV_COLUMNS)
    assert len(rows) == 5
    assert rows[1][CSV_COLUMNS.index("team_id")] == "team_alpha"
    assert rows[1][CSV_COLUMNS.index("rank")] == "1"
    assert rows[4][CSV_COLUMNS.index("status")] == "FAILED_VALIDATION"
    assert rows[4][CSV_COLUMNS.index("rank")] == ""


def test_summary_json_carries_counts_baseline_and_config(populated, challenge):
    generate(populated, challenge)
    summary = read_json(populated / SUMMARY_JSON)
    assert summary["counts"] == {"ranked": 3, "failed": 1}
    assert summary["baseline"]["gpu_name"] == "Tesla T4"
    assert summary["baseline"]["smoke_test"] is True
    assert summary["ranked"][0]["team_id"] == "team_alpha"
    assert summary["failed"][0]["team_id"] == "team_broken"
    assert summary["config_fingerprint"] == challenge.fingerprint()
    assert summary["scoring"]["weights"]["livebench"] == 0.60


def test_missing_baseline_is_a_clear_error(tmp_path, challenge):
    _result(tmp_path, "team_alpha")
    with pytest.raises(LeaderboardError) as excinfo:
        generate(tmp_path, challenge)
    assert "baseline" in str(excinfo.value)


def test_success_without_metrics_is_listed_as_failed(tmp_path, challenge):
    _baseline(tmp_path)
    _result(tmp_path, "team_empty", metrics=None)
    generate(tmp_path, challenge)
    markdown = (tmp_path / LEADERBOARD_MD).read_text()
    assert "carries no metrics" in markdown


def test_holdout_weight_split_is_applied_when_enabled(tmp_path):
    config = ChallengeConfig.model_validate(
        challenge_dict(benchmarks__private_holdout__enabled=True)
    )
    _baseline(tmp_path)
    _result(
        tmp_path,
        "team_alpha",
        metrics={
            "livebench_avg": 0.50,
            "holdout_accuracy": 0.80,
            "format_compliance_rate": 0.90,
            "retention_accuracy": 0.70,
            "median_tps": 100.0,
            "peak_vram_mb": 2048,
        },
    )
    generate(tmp_path, config)
    markdown = (tmp_path / LEADERBOARD_MD).read_text()
    assert "0.40·LiveBench + 0.20·Holdout" in markdown
    assert "| 1 | Team Alpha (`team_alpha`) | 68.00 |" in markdown
