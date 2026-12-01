"""Phase 2 gate: the strict format-compliance parser of SPEC.md §4.4."""

from __future__ import annotations

import pytest

from hackathon_eval.scoring import (
    extract_answer,
    parse_format_compliance,
    reasoning_tags_balanced,
    strip_reasoning_blocks,
)

OPEN = "<think" + ">"
CLOSE = "</think" + ">"


def reasoned(reasoning: str, visible: str) -> str:
    return f"{OPEN}{reasoning}{CLOSE}\n{visible}"


def test_clean_reasoning_block_then_answer():
    verdict = parse_format_compliance(reasoned("The capital is Canberra.", "Answer: B"), "stop")
    assert verdict.compliant
    assert verdict.reason == "ok"
    assert verdict.answer == "B"


def test_answer_without_reasoning_block_is_compliant():
    verdict = parse_format_compliance("Answer: A", "stop")
    assert verdict.compliant
    assert verdict.answer == "A"


def test_unclosed_think_tag_is_not_compliant():
    verdict = parse_format_compliance(f"{OPEN}still thinking\nAnswer: B", "stop")
    assert not verdict.compliant
    assert verdict.reason.startswith("unbalanced_reasoning_tags")
    assert verdict.answer is None


def test_orphaned_closing_tag_is_not_compliant():
    verdict = parse_format_compliance(f"{CLOSE}Answer: B{OPEN}", "stop")
    assert not verdict.compliant
    assert verdict.reason == "orphaned_closing_tag"


@pytest.mark.parametrize("finish_reason", ["length", None, "", "content_filter"])
def test_truncated_or_odd_finish_reason_is_not_compliant(finish_reason):
    verdict = parse_format_compliance("Answer: B", finish_reason)
    assert not verdict.compliant
    assert verdict.reason.startswith("finish_reason:")
    assert verdict.answer is None


def test_truncated_response_with_a_valid_answer_still_fails():
    verdict = parse_format_compliance(f"{OPEN}...\nAnswer: C", "length")
    assert not verdict.compliant
    assert verdict.answer is None


def test_final_answer_wins_when_several_appear():
    assert extract_answer("Answer: A\nLet me reconsider.\nAnswer: D") == "D"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Answer:B", "B"),
        ("Answer:  C", "C"),
        ("Answer: B.", "B"),
        ("Answer: D\n", "D"),
        ("\nAnswer: A", "A"),
    ],
)
def test_answer_marker_tolerates_whitespace_and_punctuation(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", ["Answer: E", "Answer: b", "The answer is B", "", "Answer:"])
def test_no_valid_answer_marker(text):
    assert extract_answer(text) is None
    verdict = parse_format_compliance(text, "stop")
    assert not verdict.compliant
    assert verdict.reason == "no_answer_marker"


def test_answer_inside_reasoning_block_is_ignored():
    verdict = parse_format_compliance(reasoned("I first thought Answer: A", "Answer: B"), "stop")
    assert verdict.compliant
    assert verdict.answer == "B"


def test_visible_answer_after_removing_blocks():
    assert strip_reasoning_blocks(f"{OPEN}a{CLOSE}visible{OPEN}b{CLOSE}") == "visible"
    assert strip_reasoning_blocks("no blocks here") == "no blocks here"
    assert strip_reasoning_blocks(f"{OPEN}unclosed") == f"{OPEN}unclosed"


def test_reasoning_tags_balanced_helper():
    assert reasoning_tags_balanced("plain") == (True, "")
    assert reasoning_tags_balanced(f"{OPEN}a{CLOSE}") == (True, "")
    assert reasoning_tags_balanced(f"{OPEN}a")[0] is False
    assert reasoning_tags_balanced(f"{CLOSE}x{OPEN}") == (False, "orphaned_closing_tag")
