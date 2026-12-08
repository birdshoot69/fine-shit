"""The holdout verifiers are pure functions of the visible answer."""

from __future__ import annotations

import pytest

from hackathon_eval.runners.holdout_runner import HoldoutItem, verify


def _item(verifier: str, expected, prompt: str = "q") -> HoldoutItem:
    return HoldoutItem(id="x", prompt=prompt, verifier=verifier, expected=expected)


@pytest.mark.parametrize(
    "answer,expected,passed,reason",
    [
        ("Answer: B", "B", True, "ok"),
        ("Answer: C", "B", False, "wrong_answer"),
        ("Answer: B", "b", True, "ok"),
    ],
)
def test_multiple_choice_verifier(answer, expected, passed, reason):
    ok, why = verify(_item("multiple_choice", expected), answer)
    assert ok is passed
    assert why == reason


def test_multiple_choice_rejects_an_unclosed_reasoning_block():
    ok, why = verify(_item("multiple_choice", "B"), "<think>B")
    assert ok is False
    assert why != "ok"
