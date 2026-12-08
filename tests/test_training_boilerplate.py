"""The training boilerplate's data mapping and notebook wiring."""

from __future__ import annotations

import json
from pathlib import Path

from training.train import build_messages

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
    assert messages == [
        {"role": "user", "content": "Question?"},
        {"role": "assistant", "content": "Answer: B"},
    ]


def test_data_analysis_decodes_the_json_reference():
    messages = build_messages(
        {
            "category": "data_analysis",
            "task_type": "structured_generation",
            "prompt": "Return JSON.",
            "reference": '"{\\"city\\": \\"Paris\\", \\"count\\": 2}"',
        }
    )
    assert json.loads(messages[1]["content"]) == {"city": "Paris", "count": 2}


def test_instruction_following_has_no_target():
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


def test_training_notebook_is_valid_and_covers_the_flow():
    payload = json.loads(NOTEBOOK.read_text())
    assert payload["nbformat"] == 4
    joined = "\n".join("".join(cell["source"]) for cell in payload["cells"])
    for fragment in ("load_rows", "train", "export"):
        assert fragment in joined, fragment
