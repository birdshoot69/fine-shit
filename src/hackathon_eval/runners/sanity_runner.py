"""Suite B: retention, format compliance and speed on a fixed MMLU sample (SPEC.md §4.4).

``datasets`` is imported only inside :func:`load_mmlu_samples`, so the runner is importable and
testable without a network, a download or a GPU; the test suite and ``make demo`` pass a fixture
through the ``samples`` argument instead.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ChallengeConfig, SanityMMLUSettings
from ..scoring import parse_format_compliance, percentile

SMOKE_MMLU_ITEMS = 10
LETTERS = ("A", "B", "C", "D")
WARMUP_PROMPT = "Reply with the single word: ready."

PROMPT_TEMPLATE = (
    "Answer the following multiple-choice question. End your response with exactly 'Answer: X' "
    "where X is A, B, C, or D.\n\n"
    "Question: {question}\n"
    "A. {choice_0}\n"
    "B. {choice_1}\n"
    "C. {choice_2}\n"
    "D. {choice_3}"
)


@dataclass(frozen=True)
class MmluSample:
    question: str
    choices: tuple[str, str, str, str]
    answer_index: int
    subject: str = ""

    @property
    def answer(self) -> str:
        return LETTERS[self.answer_index]


def mmlu_id(subject: str, question: str, choices: Sequence[str]) -> str:
    """The stable id used by both the split tool and the holdout filter."""
    payload = "\0".join([subject, question, *[str(choice) for choice in choices]]).encode("utf-8")
    return "mmlu:" + hashlib.sha256(payload).hexdigest()[:16]


def load_mmlu_samples(
    cfg: SanityMMLUSettings, limit: int, revision: str | None = None
) -> list[MmluSample]:
    """``load_dataset(...).shuffle(seed).select(range(limit))`` exactly as SPEC.md §4.4 states."""
    from datasets import load_dataset

    dataset = load_dataset(
        cfg.dataset, cfg.subset, split=cfg.split, revision=revision or cfg.revision
    )
    dataset = dataset.shuffle(seed=cfg.seed)
    rows = dataset.select(range(min(limit, len(dataset))))
    samples: list[MmluSample] = []
    for row in rows:
        choices = tuple(str(choice) for choice in list(row["choices"])[:4])
        if len(choices) != 4:
            continue
        samples.append(
            MmluSample(
                question=str(row["question"]),
                choices=choices,  # type: ignore[arg-type]
                answer_index=int(row["answer"]),
                subject=str(row["subject"]),
            )
        )
    return samples


def build_prompt(sample: MmluSample) -> str:
    return PROMPT_TEMPLATE.format(
        question=sample.question,
        choice_0=sample.choices[0],
        choice_1=sample.choices[1],
        choice_2=sample.choices[2],
        choice_3=sample.choices[3],
    )


def _load_holdout_ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("ids", [])
    ids = {str(item) for item in payload}
    return ids or None


def build_client(base_url: str, config: ChallengeConfig) -> Any:
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key="inspectai", timeout=config.vllm.request_timeout_sec)


def _complete(
    client: Any,
    model: str,
    prompt: str,
    config: ChallengeConfig,
    system_prompt: str | None,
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


def _summarise(traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(traces)
    compliant = sum(1 for trace in traces if trace["compliant"])
    correct = sum(1 for trace in traces if trace["correct"])
    tps = [trace["tokens_per_sec"] for trace in traces]
    latencies = [trace["elapsed_sec"] for trace in traces]
    tokens = [trace["completion_tokens"] for trace in traces]
    failures: dict[str, int] = {}
    for trace in traces:
        if not trace["compliant"]:
            failures[trace["compliant_reason"]] = failures.get(trace["compliant_reason"], 0) + 1
    return {
        "sanity_samples": total,
        "retention_accuracy": correct / total if total else 0.0,
        "format_compliance_rate": compliant / total if total else 0.0,
        "sanity_correct": correct,
        "sanity_compliant": compliant,
        "median_tps": statistics.median(tps) if tps else 0.0,
        "p95_latency_sec": percentile(latencies, 95),
        "mean_completion_tokens": statistics.fmean(tokens) if tokens else 0.0,
        "format_failures": failures,
    }


def run_sanity(
    *,
    team_id: str,
    base_url: str,
    config: ChallengeConfig,
    output_dir: Path | str,
    samples: Sequence[MmluSample] | None = None,
    smoke_test: bool = False,
    system_prompt: str | None = None,
    client: Any = None,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Warm up, then measure every sample; write ``sanity_traces.jsonl`` and return the metrics."""
    cfg = config.benchmarks.sanity_mmlu
    limit = SMOKE_MMLU_ITEMS if smoke_test else cfg.sample_size
    if samples is not None:
        selected = list(samples)
        scope = "provided"
    else:
        selected = load_mmlu_samples(cfg, cfg.sample_size)
        holdout_ids = _load_holdout_ids(cfg.holdout_ids_path)
        if holdout_ids is not None:
            selected = [
                sample
                for sample in selected
                if mmlu_id(sample.subject, sample.question, sample.choices) in holdout_ids
            ]
            scope = "holdout"
        else:
            scope = "sample"
    if not selected:
        raise ValueError("the MMLU selection is empty; check the holdout ids path")
    selected = selected[:limit]
    client = client if client is not None else build_client(base_url, config)

    for index in range(cfg.warmup_requests):
        _complete(client, team_id, WARMUP_PROMPT, config, system_prompt)
        if progress is not None:
            progress(f"warm-up {index + 1}/{cfg.warmup_requests} done")

    traces: list[dict[str, Any]] = []
    for index, sample in enumerate(selected):
        started = clock()
        response = _complete(client, team_id, build_prompt(sample), config, system_prompt)
        elapsed = max(clock() - started, 1e-9)
        choice = response.choices[0]
        text = choice.message.content or ""
        finish_reason = choice.finish_reason
        tokens = int(getattr(response.usage, "completion_tokens", 0) or 0)
        verdict = parse_format_compliance(text, finish_reason)
        traces.append(
            {
                "index": index,
                "question": sample.question,
                "ground_truth": sample.answer,
                "response": text,
                "finish_reason": finish_reason,
                "completion_tokens": tokens,
                "elapsed_sec": elapsed,
                "tokens_per_sec": tokens / elapsed,
                "compliant": verdict.compliant,
                "compliant_reason": verdict.reason,
                "extracted_answer": verdict.answer,
                "correct": verdict.compliant and verdict.answer == sample.answer,
            }
        )
        if progress is not None:
            correct = verdict.compliant and verdict.answer == sample.answer
            progress(
                f"{index + 1}/{len(selected)} requests · {tokens} tok · "
                f"{elapsed:.2f}s · answer {verdict.answer or '?'} · "
                f"{'correct' if correct else 'wrong'}"
            )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    traces_path = output / "sanity_traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace) + "\n")

    metrics = _summarise(traces)
    metrics["sanity_traces_path"] = str(traces_path)
    metrics["retention_scope"] = scope
    return metrics
