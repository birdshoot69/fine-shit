"""Barebones Qwen3-0.6B boilerplate: load rows, implement train(), export the model.

The train split comes from the published Hugging Face artifact
(`ButterHost/hackathon-sub1b-train`, tagged `split-v1`), the same frozen split the judge scores
against. Pass `path=` to read a local Parquet instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ARTIFACT = "ButterHost/hackathon-sub1b-train"
TRAIN_TAG = "split-v1"
EXPORT = ROOT / "training" / "export"


def load_rows(
    repo: str = TRAIN_ARTIFACT, *, revision: str = TRAIN_TAG, path: Path | None = None
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    if path is not None:
        return list(load_dataset("parquet", data_files=str(path), split="train"))
    return list(load_dataset(repo, revision=revision, split="train"))


def build_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    prompt = str(record.get("prompt") or "").strip()
    target = record.get("response") or record.get("reference") or record.get("answer")
    if not prompt or not target:
        return None
    if record.get("task_type") == "multiple_choice" and record.get("answer"):
        target = f"Answer: {record['answer']}"
    elif isinstance(target, str):
        try:
            target = json.loads(target)
        except json.JSONDecodeError:
            pass
    if not isinstance(target, str):
        target = json.dumps(target, ensure_ascii=False)
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": target},
    ]


def train(rows: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Fine-tune on `rows` and return the trained (model, tokenizer)."""
    raise NotImplementedError


def export(model: Any, tokenizer: Any, out: Path = EXPORT) -> dict[str, Path]:
    from peft import PeftModel

    saved: dict[str, Path] = {}
    if isinstance(model, PeftModel):
        lora = out / "lora"
        model.save_pretrained(lora)
        tokenizer.save_pretrained(lora)
        saved["lora"] = lora
        model = model.merge_and_unload()

    full = out / "full"
    model.save_pretrained(full)
    tokenizer.save_pretrained(full)
    saved["full"] = full
    return saved


if __name__ == "__main__":
    model, tokenizer = train(load_rows())
    for name, path in export(model, tokenizer).items():
        print(f"{name}: {path}")
