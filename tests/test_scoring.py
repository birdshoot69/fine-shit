"""Phase 2 gate: composite math, the 1.25x speed cap, the forgetting flag, tie-break order."""

from __future__ import annotations

import pytest

from hackathon_eval.config import ChallengeConfig
from hackathon_eval.scoring import (
    Baseline,
    benchmark_component,
    build_scoring_block,
    composite_score,
    efficiency_score,
    forgetting_flag,
    livebench_delta,
    percentile,
    rank_entries,
    rounded_score,
)
from support import challenge_dict

WEIGHTS = {
    "livebench": 0.60,
    "format_compliance": 0.15,
    "general_retention": 0.15,
    "inference_efficiency": 0.10,
}
BASELINE = Baseline(livebench_avg=0.40, retention_accuracy=0.70, median_tps=100.0)


def score(**overrides: object) -> float:
    arguments: dict[str, object] = {
        "livebench_avg": 0.5,
        "format_compliance_rate": 0.9,
        "retention_accuracy": 0.7,
        "median_tps": 100.0,
        "baseline": BASELINE,
        "weights": WEIGHTS,
        "holdout_accuracy": None,
        "holdout_weight": 0.0,
        "efficiency_cap_ratio": 1.25,
    }
    arguments.update(overrides)
    return composite_score(**arguments)  # type: ignore[arg-type]


def test_composite_matches_hand_computation():
    # 0.60*0.5 + 0.15*0.9 + 0.15*0.7 + 0.10*0.8 = 0.30 + 0.135 + 0.105 + 0.08 = 0.62
    assert score() == pytest.approx(62.0)


def test_matching_base_speed_earns_eighty_percent_of_the_efficiency_term():
    assert efficiency_score(100.0, 100.0, 1.25) == pytest.approx(0.8)
    assert score(median_tps=100.0) == pytest.approx(62.0)


def test_speed_cap_at_1_25x():
    assert efficiency_score(125.0, 100.0, 1.25) == pytest.approx(1.0)
    assert efficiency_score(250.0, 100.0, 1.25) == pytest.approx(1.0)
    assert score(median_tps=125.0) == pytest.approx(64.0)
    assert score(median_tps=250.0) == pytest.approx(64.0)


def test_slower_than_base_scales_down_linearly():
    assert efficiency_score(50.0, 100.0, 1.25) == pytest.approx(0.4)
    assert score(median_tps=50.0) == pytest.approx(58.0)


def test_efficiency_degenerate_inputs_are_zero():
    assert efficiency_score(0.0, 100.0, 1.25) == 0.0
    assert efficiency_score(100.0, 0.0, 1.25) == 0.0
    assert efficiency_score(-5.0, 100.0, 1.25) == 0.0


def test_private_holdout_splits_the_benchmark_weight():
    # 0.40*0.5 + 0.20*0.8 = 0.36, plus 0.135 + 0.105 + 0.08 = 0.68
    assert score(holdout_accuracy=0.8, holdout_weight=0.2) == pytest.approx(68.0)
    assert benchmark_component(
        livebench_avg=0.5,
        holdout_accuracy=0.8,
        weights=WEIGHTS,
        holdout_weight=0.2,
    ) == pytest.approx(0.36)


def test_holdout_disabled_keeps_the_full_livebench_weight():
    assert benchmark_component(
        livebench_avg=0.5,
        holdout_accuracy=None,
        weights=WEIGHTS,
        holdout_weight=0.2,
    ) == pytest.approx(0.30)


def test_weights_come_from_config_not_from_constants():
    custom = {
        "livebench": 0.50,
        "format_compliance": 0.20,
        "general_retention": 0.20,
        "inference_efficiency": 0.10,
    }
    # 0.50*0.5 + 0.20*0.9 + 0.20*0.7 + 0.10*0.8 = 0.25 + 0.18 + 0.14 + 0.08 = 0.65
    assert score(weights=custom) == pytest.approx(65.0)


def test_forgetting_threshold_is_strictly_below_half_the_base():
    assert forgetting_flag(0.34, 0.70, 0.50) is True
    assert forgetting_flag(0.35, 0.70, 0.50) is False
    assert forgetting_flag(0.0, 0.70, 0.50) is True
    assert forgetting_flag(0.70, 0.70, 0.50) is False


def test_livebench_delta_is_signed():
    assert livebench_delta(0.55, 0.40) == pytest.approx(0.15)
    assert livebench_delta(0.30, 0.40) == pytest.approx(-0.10)


def test_rounded_score_is_two_decimal_places():
    assert rounded_score(62.0) == 62.0
    assert rounded_score(62.004) == 62.0
    assert rounded_score(62.006) == 62.01


def _entry(team_id, composite, livebench, retention, tps):
    return {
        "team_id": team_id,
        "composite_score": composite,
        "metrics": {
            "livebench_avg": livebench,
            "retention_accuracy": retention,
            "median_tps": tps,
        },
    }


def test_exact_tie_break_order():
    entries = [
        _entry("tps", 80.0, 0.50, 0.70, 90.0),
        _entry("retention", 80.0, 0.50, 0.80, 10.0),
        _entry("livebench", 80.0, 0.60, 0.10, 10.0),
        _entry("top", 81.0, 0.10, 0.10, 10.0),
        _entry("last", 80.0, 0.40, 0.90, 99.0),
    ]
    assert [row["team_id"] for row in rank_entries(entries)] == [
        "top",
        "livebench",
        "retention",
        "tps",
        "last",
    ]


def test_ranking_compares_the_rounded_composite_first():
    entries = [
        _entry("a", rounded_score(80.001), 0.10, 0.10, 10.0),
        _entry("b", rounded_score(80.004), 0.20, 0.10, 10.0),
        _entry("c", rounded_score(80.001), 0.90, 0.10, 10.0),
    ]
    assert [row["team_id"] for row in rank_entries(entries)] == ["c", "b", "a"]


def test_percentile_is_nearest_rank():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 3.0
    assert percentile(values, 95) == 5.0
    assert percentile([], 95) == 0.0


def test_scoring_block_records_the_whole_audit_trail():
    block = build_scoring_block(
        livebench_avg=0.5,
        format_compliance_rate=0.9,
        retention_accuracy=0.7,
        median_tps=100.0,
        baseline=BASELINE,
        weights=WEIGHTS,
        holdout_accuracy=None,
        holdout_weight=0.0,
        efficiency_cap_ratio=1.25,
    )
    assert block["composite_score"] == pytest.approx(62.0)
    assert block["composite_score_raw"] == pytest.approx(62.0)
    assert block["livebench_delta"] == pytest.approx(0.1)
    assert block["efficiency"] == pytest.approx(0.8)
    assert block["holdout_enabled"] is False
    assert block["benchmark_component"] == pytest.approx(0.30)
    assert block["weights"] == WEIGHTS
    assert block["baseline"] == {
        "livebench_avg": 0.40,
        "retention_accuracy": 0.70,
        "median_tps": 100.0,
    }


def test_config_weights_reach_the_scoring_block():
    config = ChallengeConfig.model_validate(challenge_dict())
    block = build_scoring_block(
        livebench_avg=0.5,
        format_compliance_rate=0.9,
        retention_accuracy=0.7,
        median_tps=100.0,
        baseline=BASELINE,
        weights=config.scoring.weights.model_dump(),
        holdout_accuracy=None,
        holdout_weight=0.0,
        efficiency_cap_ratio=config.scoring.efficiency_cap_ratio,
    )
    assert block["composite_score"] == pytest.approx(62.0)
    assert block["efficiency_cap_ratio"] == config.scoring.efficiency_cap_ratio
