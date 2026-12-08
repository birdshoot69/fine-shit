"""Training boilerplate for the Sub-1B LLM Fine-Tuning Hackathon.

The flow is deliberately small:

1. load the public train split (``data/train.parquet`` or an HF dataset),
2. make a personal 90/10 train/validation split,
3. load ``Qwen/Qwen3-0.6B`` and fine-tune it (LoRA by default, full weights optional),
4. evaluate on the personal validation split,
5. export a LoRA adapter and/or merged full weights in the harness format.

This script never reads ``data/holdout/``. The organizer's holdout is the ranking set; the split
made here is only for your own model selection.

Heavy dependencies (torch, transformers, peft, datasets) are imported inside the functions, so this
module can be imported by tests and by the notebook without a GPU environment.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "train.parquet"
DEFAULT_EXPORT_DIR = REPO_ROOT / "training" / "export"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_CATEGORIES = ("mmlu", "data_analysis")
ANSWER_RE = re.compile(r"Answer:\s*([A-D])\b")
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class TrainConfig:
    """Everything the default run needs; change these from the CLI or the notebook."""

    data: Path = DEFAULT_DATA
    hf_dataset: str | None = None
    model_id: str = DEFAULT_MODEL
    categories: tuple[str, ...] = DEFAULT_CATEGORIES
    val_fraction: float = 0.10
    seed: int = 42
    mode: str = "lora"  # "lora" or "full"
    export: str = "both"  # "lora", "full", or "both"
    export_dir: Path = DEFAULT_EXPORT_DIR
    epochs: float = 1.0
    batch_size: int = 1
    grad_accum: int = 8
    lr: float | None = None
    max_length: int = 2048
    eval_samples: int = 50
    display_name: str = "Team Your Name"
    technique: str = "sft"
    notes: str = "SFT with the training boilerplate."


def coerce_reference(value: Any) -> str | None:
    """Turn a JSONL dict/list or a Parquet JSON string into the assistant target."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return text
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    """A chat example, or None when the record has no supervised target."""
    category = str(record.get("category") or "")
    task_type = str(record.get("task_type") or "")
    prompt = str(record.get("prompt") or record.get("question") or "").strip()
    if not prompt:
        return None

    if task_type == "multiple_choice" or category == "mmlu":
        target = record.get("response")
        if not target and record.get("answer"):
            target = f"Answer: {record['answer']}"
    elif task_type == "structured_generation" or category == "data_analysis":
        target = record.get("response") or coerce_reference(record.get("reference"))
    else:
        # instruction_following has prompts and constraints, but no gold answer.
        return None

    if not target:
        return None
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": str(target)},
    ]


def supervised_rows(records: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    rows = [record for record in records if build_messages(record) is not None]
    return rows, len(records) - len(rows)


def load_records(config: TrainConfig) -> list[dict[str, Any]]:
    """Load the public train split. Never loads data/holdout/."""
    if config.hf_dataset:
        from datasets import load_dataset

        rows = list(load_dataset(config.hf_dataset, split="train"))
    elif config.data.is_file():
        from datasets import load_dataset

        rows = list(load_dataset("parquet", data_files=str(config.data), split="train"))
    else:
        sys.path.insert(0, str(REPO_ROOT))
        from tools.load_split import load_split

        rows = load_split("train", root=REPO_ROOT / "data")

    if config.categories:
        rows = [row for row in rows if row.get("category") in config.categories]
    return rows


def split_rows(
    rows: Sequence[dict[str, Any]], *, val_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A deterministic personal train/validation split; the organizer holdout is untouched."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction + 0.5)
    if len(shuffled) > 1:
        n_val = min(max(n_val, 1), len(shuffled) - 1)
    return shuffled[n_val:], shuffled[:n_val]


def tokenize_rows(rows: Sequence[dict[str, Any]], tokenizer: Any, max_length: int):
    """Tokenize chat examples and mask the user prompt from the loss."""
    from datasets import Dataset

    examples: list[dict[str, Any]] = []
    for record in rows:
        messages = build_messages(record)
        if messages is None:
            continue
        prompt_ids = list(
            tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        )
        full_ids = list(
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        )
        prefix = 0
        for prompt_token, full_token in zip(prompt_ids, full_ids, strict=False):
            if prompt_token != full_token:
                break
            prefix += 1
        labels = [-100] * prefix + list(full_ids[prefix:])
        input_ids = list(full_ids)[:max_length]
        labels = labels[:max_length]
        if all(label == -100 for label in labels):
            continue
        examples.append(
            {
                "id": record.get("id", ""),
                "input_ids": input_ids,
                "labels": labels,
                "length": len(input_ids),
            }
        )
    return Dataset.from_list(examples)


class CompletionCollator:
    """Pad input ids and labels; -100 labels are ignored by the loss."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids, labels, attention_mask = [], [], []
        for feature in features:
            ids = list(feature["input_ids"])
            mask = list(feature["labels"])
            padding = max_length - len(ids)
            input_ids.append(ids + [self.tokenizer.pad_token_id] * padding)
            labels.append(mask + [-100] * padding)
            attention_mask.append([1] * len(ids) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention_mask),
        }


def load_model(config: TrainConfig):
    """Load the fixed base model; wrap it in LoRA unless --mode full is set."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. Run this on a GPU, or use a small CPU smoke test.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(config.model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, torch_dtype=dtype, trust_remote_code=False
    )
    model.to("cuda")
    model.config.use_cache = False

    if config.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()

    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, tokenizer, dtype


def train_model(
    config: TrainConfig,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any,
    dtype: Any,
):
    import torch
    from transformers import Trainer, TrainingArguments

    learning_rate = config.lr or (2e-4 if config.mode == "lora" else 1e-5)
    arguments = TrainingArguments(
        output_dir=str(config.export_dir / "checkpoints"),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=config.epochs,
        logging_steps=10,
        save_strategy="no",
        eval_strategy="no",
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CompletionCollator(tokenizer),
    )
    trainer.train()
    return trainer


def parse_answer(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    return matches[-1] if matches else None


def evaluate_model(
    config: TrainConfig,
    model: Any,
    tokenizer: Any,
    trainer: Any,
    validation_rows: Sequence[dict[str, Any]],
) -> dict[str, float | int]:
    """Validation loss plus a small MMLU accuracy/format check."""
    import torch

    metrics: dict[str, float | int] = {}
    if trainer is not None and trainer.eval_dataset is not None and len(trainer.eval_dataset) > 0:
        evaluation = trainer.evaluate()
        if "eval_loss" in evaluation:
            metrics["eval_loss"] = float(evaluation["eval_loss"])

    mmlu_rows = [
        row
        for row in validation_rows
        if (row.get("task_type") == "multiple_choice" or row.get("category") == "mmlu")
        and build_messages(row) is not None
    ][: config.eval_samples]
    if not mmlu_rows:
        return metrics

    device = next(model.parameters()).device
    model.eval()
    correct = 0
    formatted = 0
    with torch.inference_mode():
        for row in mmlu_rows:
            messages = build_messages(row)
            assert messages is not None
            prompt = tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            output = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            text = tokenizer.decode(
                output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
            )
            answer = parse_answer(text)
            if answer is not None:
                formatted += 1
            if answer == row.get("answer"):
                correct += 1

    total = len(mmlu_rows)
    metrics["mmlu_samples"] = total
    metrics["mmlu_accuracy"] = correct / total
    metrics["mmlu_format_rate"] = formatted / total
    return metrics


def export_lora(model: Any, tokenizer: Any, directory: Path) -> Path:
    """Save a PEFT adapter: adapter_config.json + adapter_model.safetensors."""
    from peft import PeftModel

    if not isinstance(model, PeftModel):
        raise ValueError("LoRA export needs --mode lora")
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    if not list(directory.glob("adapter_model*.safetensors")):
        raise RuntimeError(f"no adapter_model*.safetensors was written under {directory}")
    return directory


def export_full(model: Any, tokenizer: Any, directory: Path) -> Path:
    """Merge any adapter and save a full HF checkpoint: config.json + model.safetensors."""
    from peft import PeftModel

    if isinstance(model, PeftModel):
        model = model.merge_and_unload()
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    if not (directory / "config.json").is_file():
        raise RuntimeError(f"no config.json was written under {directory}")
    if not list(directory.glob("*.safetensors")):
        raise RuntimeError(f"no *.safetensors was written under {directory}")
    return directory


def write_manifests(config: TrainConfig) -> list[Path]:
    """Write copyable submission manifests for the exported formats."""
    written: list[Path] = []
    if config.export in ("lora", "both"):
        path = config.export_dir / "submission_lora.yaml"
        payload = {
            "display_name": config.display_name,
            "technique": config.technique,
            "submission_type": "lora_adapter",
            "model_source": "lora",
            "revision": None,
            "system_prompt": None,
            "notes": config.notes,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        written.append(path)
    if config.export in ("full", "both"):
        path = config.export_dir / "submission_full.yaml"
        payload = {
            "display_name": config.display_name,
            "technique": config.technique,
            "submission_type": "local_weights",
            "model_source": "full",
            "revision": None,
            "system_prompt": None,
            "notes": config.notes,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        written.append(path)
    return written


def run(config: TrainConfig) -> dict[str, Any]:
    """The whole boilerplate path. Returns counts, metrics and export paths."""
    if config.mode == "full" and config.export in ("lora", "both"):
        raise SystemExit("--mode full cannot export LoRA weights; use --export full")

    records = load_records(config)
    supervised, skipped = supervised_rows(records)
    if not supervised:
        raise SystemExit(
            "no supervised rows; include mmlu/data_analysis, or provide your own targets"
        )
    train_rows, validation_rows = split_rows(
        supervised, val_fraction=config.val_fraction, seed=config.seed
    )
    print(
        f"loaded {len(records)} rows; supervised {len(supervised)}; skipped {skipped}; "
        f"train {len(train_rows)}; validation {len(validation_rows)}"
    )

    model, tokenizer, dtype = load_model(config)
    train_dataset = tokenize_rows(train_rows, tokenizer, config.max_length)
    validation_dataset = tokenize_rows(validation_rows, tokenizer, config.max_length)
    if len(train_dataset) == 0:
        raise SystemExit("tokenization produced no training examples; check --max-length")
    print(f"tokenized: train {len(train_dataset)}; validation {len(validation_dataset)}")

    trainer = train_model(
        config,
        model,
        tokenizer,
        train_dataset,
        validation_dataset if len(validation_dataset) else None,
        dtype,
    )
    metrics = evaluate_model(config, model, tokenizer, trainer, validation_rows)
    print("validation metrics:", json.dumps(metrics, indent=2, sort_keys=True))

    exports: dict[str, str] = {}
    if config.export in ("lora", "both"):
        exports["lora"] = str(export_lora(model, tokenizer, config.export_dir / "lora"))
    if config.export in ("full", "both"):
        exports["full"] = str(export_full(model, tokenizer, config.export_dir / "full"))
    manifests = [str(path) for path in write_manifests(config)]
    return {
        "records": len(records),
        "supervised": len(supervised),
        "skipped": skipped,
        "train": len(train_rows),
        "validation": len(validation_rows),
        "metrics": metrics,
        "exports": exports,
        "manifests": manifests,
    }


def _categories(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--hf-dataset", default=None, help="HF dataset repo; overrides --data")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("lora", "full"), default="lora")
    parser.add_argument("--export", choices=("lora", "full", "both"), default="both")
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--eval-samples", type=int, default=50)
    parser.add_argument("--display-name", default="Team Your Name")
    parser.add_argument("--technique", default="sft")
    parser.add_argument("--notes", default="SFT with the training boilerplate.")
    args = parser.parse_args(argv)

    config = TrainConfig(
        data=args.data,
        hf_dataset=args.hf_dataset,
        model_id=args.model,
        categories=_categories(args.categories),
        val_fraction=args.val_fraction,
        seed=args.seed,
        mode=args.mode,
        export=args.export,
        export_dir=args.export_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        eval_samples=args.eval_samples,
        display_name=args.display_name,
        technique=args.technique,
        notes=args.notes,
    )
    result = run(config)
    print("\nexports:")
    for name, path in result["exports"].items():
        print(f"  {name}: {path}")
    print("\nmanifests:")
    for path in result["manifests"]:
        print(f"  {path}")
    print(
        "\nNext: copy the exported directory and manifest into submissions/<team>/, then run\n"
        "  hackathon-eval validate submissions/<team>/submission.yaml\n"
        "  hackathon-eval baseline --smoke-test\n"
        "  hackathon-eval run <team> --smoke-test"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
