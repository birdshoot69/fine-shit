"""Phase 4 gate: the whole mocked pipeline — runners, scoring, leaderboard — end to end."""

from __future__ import annotations

import json

from hackathon_eval.demo import run_demo
from hackathon_eval.leaderboard import LEADERBOARD_CSV, LEADERBOARD_MD, SUMMARY_JSON
from hackathon_eval.scoring import read_json


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_end_to_end_mock(tmp_path):
    report = run_demo(tmp_path)
    results = tmp_path / "results"

    traces = _jsonl(results / "runs" / "team_alpha" / "sanity_traces.jsonl")
    assert len(traces) == 10
    assert all(trace["tokens_per_sec"] > 0 for trace in traces)
    assert all(trace["finish_reason"] in {"stop", "length"} for trace in traces)

    alpha = read_json(results / "runs" / "team_alpha" / "result.json")
    assert alpha["status"] == "SUCCESS"
    assert alpha["dtype"] == "bfloat16"
    assert alpha["fingerprint"].startswith("sha256:")
    assert alpha["metrics"]["retention_accuracy"] == 0.7
    assert alpha["metrics"]["format_compliance_rate"] == 1.0
    assert alpha["metrics"]["median_tps"] > 0
    assert alpha["metrics"]["holdout_accuracy"] == 1.0
    assert alpha["metrics"]["holdout_samples"] == 3
    assert alpha["scoring"]["holdout_enabled"] is True
    assert alpha["scoring"]["composite_score"] > 0
    assert alpha["wall_clock_sec"] == {}

    holdout = _jsonl(results / "runs" / "team_alpha" / "holdout_traces.jsonl")
    assert {trace["verifier"] for trace in holdout} == {
        "exact_match",
        "json_keys",
        "regex_and_forbidden",
    }
    assert all(trace["passed"] for trace in holdout)

    beta_traces = _jsonl(results / "runs" / "team_beta" / "sanity_traces.jsonl")
    assert any(trace["compliant"] for trace in beta_traces)
    assert any(not trace["compliant"] for trace in beta_traces)
    beta = read_json(results / "runs" / "team_beta" / "result.json")
    assert beta["metrics"]["format_compliance_rate"] < 1.0
    assert beta["metrics"]["retention_accuracy"] < alpha["metrics"]["retention_accuracy"]
    assert beta["scoring"]["composite_score"] < alpha["scoring"]["composite_score"]

    broken = read_json(results / "runs" / "team_broken" / "result.json")
    assert broken["status"] == "FAILED_VALIDATION"
    assert broken["error"]["reason"] == "MODEL_PATH_NOT_FOUND"
    assert broken["dtype"] == "bfloat16"

    markdown = (results / LEADERBOARD_MD).read_text()
    assert "| 1 | Team Alpha (`team_alpha`) |" in markdown
    assert "`team_beta`" in markdown
    assert "FORGETTING_WARNING" in markdown
    assert "## Failed / Disqualified" in markdown
    assert "`team_broken`" in markdown
    assert markdown.index("## Ranked") < markdown.index("## Failed / Disqualified")

    csv_rows = (results / LEADERBOARD_CSV).read_text().strip().splitlines()
    assert len(csv_rows) == 4

    summary = read_json(results / SUMMARY_JSON)
    assert summary["counts"] == {"ranked": 2, "failed": 1}
    assert summary["scoring"]["private_holdout_enabled"] is True
    assert summary["baseline"]["smoke_test"] is True

    assert report["leaderboard"].endswith(LEADERBOARD_MD)
    assert report["teams"]["team_alpha"]["status"] == "SUCCESS"
    assert report["teams"]["team_broken"]["status"] == "FAILED_VALIDATION"


def test_demo_is_repeatable(tmp_path):
    first = run_demo(tmp_path / "first")
    second = run_demo(tmp_path / "second")
    first_result = read_json(tmp_path / "first" / "results" / "runs" / "team_alpha" / "result.json")
    second_result = read_json(
        tmp_path / "second" / "results" / "runs" / "team_alpha" / "result.json"
    )
    assert first_result["fingerprint"] == second_result["fingerprint"]
    for metric in ("retention_accuracy", "format_compliance_rate", "holdout_accuracy"):
        assert first_result["metrics"][metric] == second_result["metrics"][metric]
    measured = ("median_tps", "p95_latency_sec")
    assert all(first_result["metrics"][metric] > 0 for metric in measured)
    composite = first["teams"]["team_alpha"]["composite_score"]
    assert abs(composite - second["teams"]["team_alpha"]["composite_score"]) < 5.0
