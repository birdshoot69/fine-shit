"""Suite C: the optional private holdout set with deterministic verifiers (SPEC.md §4.5).

Each JSONL line carries a prompt, a verifier name and its expectation. Verifiers are pure
functions of the visible answer, so a holdout score is reproducible and never judged by a model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ChallengeConfig
from ..scoring import parse_format_compliance, strip_reasoning_blocks

SMOKE_HOLDOUT_ITEMS = 5
VERIFIERS = ("exact_match", "json_keys", "regex_and_forbidden", "multiple_choice")
BULLET_PATTERN = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
FENCE_PATTERN = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


class HoldoutError(RuntimeError):
    """The holdout set is enabled but cannot be read or is malformed."""


@dataclass(frozen=True)
class HoldoutItem:
    id: str
    prompt: str
    verifier: str
    expected: Any


def load_holdout(path: Path | str) -> list[HoldoutItem]:
    target = Path(path)
    if not target.is_file():
        raise HoldoutError(
            f"{target} is missing but benchmarks.private_holdout.enabled is true; "
            "drop the organizer set there or disable the holdout"
        )
    items: list[HoldoutItem] = []
    for line_number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HoldoutError(f"{target}:{line_number}: invalid JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise HoldoutError(f"{target}:{line_number}: expected a JSON object")
        missing = [key for key in ("id", "prompt", "verifier", "expected") if key not in payload]
        if missing:
            raise HoldoutError(f"{target}:{line_number}: missing {', '.join(missing)}")
        verifier = str(payload["verifier"])
        if verifier not in VERIFIERS:
            raise HoldoutError(
                f"{target}:{line_number}: unknown verifier {verifier!r} "
                f"(known: {', '.join(VERIFIERS)})"
            )
        items.append(
            HoldoutItem(
                id=str(payload["id"]),
                prompt=str(payload["prompt"]),
                verifier=verifier,
                expected=payload["expected"],
            )
        )
    if not items:
        raise HoldoutError(f"{target}: holds no items")
    return items


def visible_answer(text: str) -> str:
    return strip_reasoning_blocks(text).strip()


def _verify_exact_match(answer: str, expected: Any) -> tuple[bool, str]:
    if isinstance(expected, (list, tuple)):
        if answer in [str(candidate).strip() for candidate in expected]:
            return True, "ok"
        return False, "not_exact_match"
    if answer == str(expected).strip():
        return True, "ok"
    return False, "not_exact_match"


def _parse_json_object(answer: str) -> Any:
    candidates = [answer, FENCE_PATTERN.sub("", answer).strip()]
    block = JSON_BLOCK_PATTERN.search(answer)
    if block is not None:
        candidates.append(block.group(0))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (TypeError, ValueError):
            continue
    return None


def _verify_json_keys(answer: str, expected: Any) -> tuple[bool, str]:
    payload = _parse_json_object(answer)
    if not isinstance(payload, dict):
        return False, "invalid_json"
    if isinstance(expected, dict):
        missing = [str(key) for key in expected if key not in payload]
        if missing:
            return False, f"missing_keys:{','.join(missing)}"
        wrong = [str(key) for key, value in expected.items() if payload[key] != value]
        if wrong:
            return False, f"wrong_values:{','.join(wrong)}"
        return True, "ok"
    keys = [str(key) for key in (expected or [])]
    missing = [key for key in keys if key not in payload]
    if missing:
        return False, f"missing_keys:{','.join(missing)}"
    return True, "ok"


def _verify_multiple_choice(answer: str, expected: Any) -> tuple[bool, str]:
    verdict = parse_format_compliance(answer, "stop")
    if not verdict.compliant:
        return False, verdict.reason
    if verdict.answer != str(expected).strip().upper():
        return False, "wrong_answer"
    return True, "ok"


def _verify_regex_and_forbidden(answer: str, expected: Any) -> tuple[bool, str]:
    if not isinstance(expected, dict):
        return False, "invalid_expectation"
    minimum = int(expected.get("min_bullets", 0))
    maximum = int(expected.get("max_bullets", minimum))
    forbidden = [str(char) for char in expected.get("forbidden_chars", [])]
    bullets = [line for line in answer.splitlines() if BULLET_PATTERN.match(line)]
    if not minimum <= len(bullets) <= maximum:
        return False, f"bullet_count:{len(bullets)}"
    present = sorted({char for char in forbidden if char in answer})
    if present:
        return False, f"forbidden_chars:{''.join(present)}"
    return True, "ok"


_VERIFIER_FUNCTIONS = {
    "exact_match": _verify_exact_match,
    "json_keys": _verify_json_keys,
    "regex_and_forbidden": _verify_regex_and_forbidden,
    "multiple_choice": _verify_multiple_choice,
}


def verify(item: HoldoutItem, text: str) -> tuple[bool, str]:
    """Apply the item's verifier to the visible answer; returns ``(passed, reason)``."""
    return _VERIFIER_FUNCTIONS[item.verifier](visible_answer(text), item.expected)


def run_holdout(
    *,
    team_id: str,
    base_url: str,
    config: ChallengeConfig,
    output_dir: Path | str,
    items: Sequence[HoldoutItem] | None = None,
    smoke_test: bool = False,
    system_prompt: str | None = None,
    client: Any = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if not config.benchmarks.private_holdout.enabled:
        return {
            "holdout_enabled": False,
            "holdout_samples": 0,
            "holdout_accuracy": None,
            "holdout_verifiers": {},
        }
    selected = (
        list(items) if items is not None else load_holdout(config.benchmarks.private_holdout.path)
    )
    if smoke_test:
        selected = selected[:SMOKE_HOLDOUT_ITEMS]
    client = client if client is not None else _build_client(base_url, config)

    traces: list[dict[str, Any]] = []
    for index, item in enumerate(selected):
        handle = _complete(client, team_id, item.prompt, config, system_prompt)
        text = handle.choices[0].message.content or ""
        passed, reason = verify(item, text)
        traces.append(
            {
                "id": item.id,
                "verifier": item.verifier,
                "prompt": item.prompt,
                "response": text,
                "passed": passed,
                "reason": reason,
            }
        )
        if progress is not None:
            passed_so_far = sum(1 for trace in traces if trace["passed"])
            progress(
                f"{index + 1}/{len(selected)} requests · {passed_so_far} passed"
            )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    traces_path = output / "holdout_traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace) + "\n")

    total = len(traces)
    passed_count = sum(1 for trace in traces if trace["passed"])
    by_verifier: dict[str, dict[str, int]] = {}
    for trace in traces:
        bucket = by_verifier.setdefault(trace["verifier"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += 1 if trace["passed"] else 0
    return {
        "holdout_enabled": True,
        "holdout_samples": total,
        "holdout_accuracy": passed_count / total if total else 0.0,
        "holdout_verifiers": by_verifier,
        "holdout_traces_path": str(traces_path),
    }


def _build_client(base_url: str, config: ChallengeConfig) -> Any:
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key="inspectai", timeout=config.vllm.request_timeout_sec)


def _complete(
    client: Any, model: str, prompt: str, config: ChallengeConfig, system_prompt: str | None
) -> Any:
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    decoding = config.decoding
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=decoding.max_tokens,
        temperature=decoding.temperature,
        top_p=decoding.top_p,
        seed=decoding.seed,
    )
