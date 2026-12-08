"""The training boilerplate's pure functions and the notebook wiring."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from training.train import (
    TrainConfig,
    build_messages,
    coerce_reference,
    split_rows,
    write_manifests,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / "training" / "train.ipynb"


def test_mmlu_builds_a_chat_example():
    messages = build_messages(
        {
            "category": "mmlu",
            "task_type": "multiple_choice",
            "prompt": "Question?",
            "response": "Answer: B",
            "answer": "B",
        }
    )
    assert messages[0]["role"] == "user"
    assert messages[1] == {"role": "assistant", "content": "Answer: B"}


def test_data_analysis_uses_the_reference_as_the_target():
    messages = build_messages(
        {
            "category": "data_analysis",
            "task_type": "structured_generation",
            "prompt": "Return JSON.",
            "reference": {"city": "Paris", "count": 2},
        }
    )
    assert json.loads(messages[1]["content"]) == {"city": "Paris", "count": 2}


def test_parquet_style_json_reference_is_accepted():
    assert coerce_reference('{"count": 2}') == '{"count": 2}'
    assert coerce_reference("plain text") == "plain text"
    assert coerce_reference(None) is None


def test_instruction_following_has_no_supervised_target():
    assert (
        build_messages(
            {
                "category": "instruction_following",
                "task_type": "constrained_generation",
                "prompt": "Write a story.",
            }
        )
        is None
    )


def test_split_rows_is_deterministic_and_disjoint():
    rows = [{"id": f"id-{index}"} for index in range(10)]
    train, validation = split_rows(rows, val_fraction=0.10, seed=42)
    assert (len(train), len(validation)) == (9, 1)
    assert {row["id"] for row in train}.isdisjoint({row["id"] for row in validation})

    again_train, again_validation = split_rows(rows, val_fraction=0.10, seed=42)
    assert [row["id"] for row in train] == [row["id"] for row in again_train]
    assert [row["id"] for row in validation] == [row["id"] for row in again_validation]


def test_write_manifests_writes_the_seven_allowed_fields(tmp_path):
    config = TrainConfig(export_dir=tmp_path, export="both", display_name="Team Test")
    paths = write_manifests(config)
    assert [path.name for path in paths] == ["submission_lora.yaml", "submission_full.yaml"]

    lora = yaml.safe_load((tmp_path / "submission_lora.yaml").read_text())
    full = yaml.safe_load((tmp_path / "submission_full.yaml").read_text())
    assert set(lora) == {
        "display_name",
        "technique",
        "submission_type",
        "model_source",
        "revision",
        "system_prompt",
        "notes",
    }
    assert lora["submission_type"] == "lora_adapter"
    assert lora["model_source"] == "lora"
    assert full["submission_type"] == "local_weights"
    assert full["model_source"] == "full"


def test_training_notebook_is_valid_and_covers_the_flow():
    payload = json.loads(NOTEBOOK.read_text())
    assert payload["nbformat"] == 4
    assert len(payload["cells"]) >= 15
    joined = "\n".join("".join(cell["source"]) for cell in payload["cells"])
    for fragment in (
        "load_records",
        "split_rows",
        "load_model",
        "train_model",
        "evaluate_model",
        "export_lora",
        "export_full",
        "write_manifests",
        "hackathon-eval run team_you --smoke-test",
    ):
        assert fragment in joined, fragment
