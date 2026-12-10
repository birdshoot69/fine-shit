"""Standalone Qwen3-0.6B SFT boilerplate.

Rows come chat-ready from the published split (the frozen artifact the judge scores against):
the `messages` column is the JSON-encoded user/assistant pair, empty for instruction-following
rows (those publish constraints only). Implement `train()`; `export()` saves the adapter and
the merged weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import load_dataset

TRAIN_ARTIFACT = "ButterHost/hackathon-sub1b-train"
TRAIN_TAG = "split-v2"
EXPORT = Path(__file__).resolve().parent / "export"


def load_rows(repo: str = TRAIN_ARTIFACT, *, revision: str = TRAIN_TAG):
    return load_dataset(repo, revision=revision, split="train")


def train(rows) -> tuple[Any, Any]:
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
    export(*train(load_rows()))
