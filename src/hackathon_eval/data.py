"""Deterministic train/holdout splits for the hackathon datasets.

The split is a data-handling layer, not an evaluation rule: it downloads the same public sources
the harness scores, removes duplicates, and writes a frozen 70/30 partition. Every record carries
its split name, and the loader refuses to hand out holdout records unless the caller opts in, so a
training script cannot mix the two by accident.

Generated files live under ``data/`` and are not committed. The only tracked file is
``data/README.md``; the holdout is written under ``data/holdout/`` and is gitignored.

Usage::

    python -m hackathon_eval.data prepare
    python -m hackathon_eval.data verify
    python -m hackathon_eval.data summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from .config import ChallengeConfig, StrictModel, read_yaml_mapping
from .runners.sanity_runner import build_prompt, load_mmlu_samples, mmlu_id

SPLIT_VERSION = 1
DEFAULT_SPLITS_PATH = Path("configs/splits.yaml")
DEFAULT_CHALLENGE_PATH = Path("configs/challenge.yaml")
DEFAULT_DATA_DIR = Path("data")
HOLDOUT_EVAL_FILENAME = "private_holdout.jsonl"
HOLDOUT_MANIFEST_FILENAME = "manifest.json"


class DataError(RuntimeError):
    """A split cannot be prepared or verified."""


class SplitSettings(StrictModel):
    """The only knobs of the data split: a seed and the training fraction."""

    seed: int = 42
    train_ratio: float = Field(default=0.70, gt=0, lt=1)

    @model_validator(mode="after")
    def _ratio_is_usable(self) -> SplitSettings:
        if not 0.05 <= self.train_ratio <= 0.95:
            raise ValueError("train_ratio must be between 0.05 and 0.95")
        return self

    @property
    def holdout_ratio(self) -> float:
        return 1.0 - self.train_ratio


def load_split_settings(path: Path | str = DEFAULT_SPLITS_PATH) -> SplitSettings:
    target = Path(path)
    try:
        return SplitSettings.model_validate(read_yaml_mapping(target))
    except Exception as exc:
        raise DataError(f"{target}: {exc}") from exc


def data_root(root: Path | str | None = None) -> Path:
    return Path(root) if root is not None else Path(os.environ.get("HACKATHON_DATA_ROOT", "data"))


# --------------------------------------------------------------------------- source records


def _as_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value)
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _is_active(row: dict[str, Any], release_date: date) -> bool:
    """Keep rows released on or before the cutoff and not removed before it."""
    added = _as_date(row.get("livebench_release_date"))
    if added is not None and added > release_date:
        return False
    removed = _as_date(row.get("livebench_removal_date"))
    if removed is not None and removed <= release_date:
        return False
    return True


def _source_revision(repo: str, cache: dict[str, str | None]) -> str | None:
    """The current Hub revision, for sources the config does not pin (development fallback)."""
    if repo in cache:
        return cache[repo]
    revision: str | None = None
    try:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(repo).sha
    except Exception:  # noqa: BLE001 - provenance is recorded when available, never fatal
        revision = None
    cache[repo] = revision
    return revision


def livebench_records(
    config: ChallengeConfig, *, revisions: dict[str, str | None] | None = None
) -> list[dict[str, Any]]:
    """The same release-filtered LiveBench rows the harness evaluates."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on an optional extra
        raise DataError(
            "the dataset tooling is not installed; run: uv pip install -e '.[data]'"
        ) from exc

    settings = config.benchmarks.livebench
    cutoff = date.fromisoformat(settings.release_date)
    revisions = revisions if revisions is not None else {}
    records: list[dict[str, Any]] = []
    for category in settings.categories:
        dataset_name = f"livebench/{category}"
        revision = settings.revisions.get(category) or _source_revision(dataset_name, revisions)
        dataset = load_dataset(dataset_name, split="test", revision=revision)
        for row in dataset:
            if not _is_active(dict(row), cutoff):
                continue
            turns = [str(turn) for turn in (row.get("turns") or [])]
            task = str(row.get("task") or category)
            task_type = (
                "constrained_generation"
                if category == "instruction_following"
                else "structured_generation"
            )
            record = {
                "id": f"livebench:{category}:{row['question_id']}",
                "split": "unsplit",
                "source": dataset_name,
                "source_revision": revision,
                "source_id": str(row["question_id"]),
                "category": category,
                "task_type": task_type,
                "group": task,
                "task": task,
                "prompt": turns[0] if turns else str(row.get("task_prompt") or ""),
                "turns": turns,
                "task_prompt": row.get("task_prompt"),
                "instruction_id_list": row.get("instruction_id_list"),
                "kwargs": row.get("kwargs"),
                "reference": row.get("ground_truth"),
            }
            records.append(record)
    return records


def mmlu_records(
    config: ChallengeConfig, *, revisions: dict[str, str | None] | None = None
) -> list[dict[str, Any]]:
    """The same 100-item MMLU sample the retention suite uses, with a stable id."""
    settings = config.benchmarks.sanity_mmlu
    revisions = revisions if revisions is not None else {}
    revision = settings.revision or _source_revision(settings.dataset, revisions)
    records: list[dict[str, Any]] = []
    for sample in load_mmlu_samples(settings, settings.sample_size, revision=revision):
        identifier = mmlu_id(sample.subject, sample.question, sample.choices)
        records.append(
            {
                "id": identifier,
                "split": "unsplit",
                "source": settings.dataset,
                "source_revision": revision,
                "source_id": identifier,
                "category": "mmlu",
                "task_type": "multiple_choice",
                "group": sample.subject or "unknown",
                "subject": sample.subject,
                "prompt": build_prompt(sample),
                "question": sample.question,
                "choices": list(sample.choices),
                "answer": sample.answer,
                "response": f"Answer: {sample.answer}",
            }
        )
    return records


# --------------------------------------------------------------------------- splitting


def _seed_for(seed: int, source: str) -> int:
    digest = hashlib.sha256(f"{seed}:{source}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def dedupe_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for record in records:
        identifier = str(record["id"])
        if identifier in seen:
            continue
        seen.add(identifier)
        unique.append(record)
    return unique


def split_records(
    records: Sequence[dict[str, Any]], *, train_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A deterministic, duplicate-free, exact 70/30 partition of one source."""
    unique = sorted(dedupe_records(records), key=lambda record: record["id"])
    if len(unique) < 2:
        return unique, []
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    n_train = int(len(shuffled) * train_ratio + 0.5)
    n_train = min(max(n_train, 1), len(shuffled) - 1)
    return shuffled[:n_train], shuffled[n_train:]


def _mark(records: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    marked = []
    for record in records:
        item = dict(record)
        item["split"] = split
        marked.append(item)
    return marked


# --------------------------------------------------------------------------- file helpers


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda item: item["id"]):
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    """A stable, flat row for Parquet; nested values are JSON-encoded strings."""
    return {
        "id": str(record["id"]),
        "split": str(record["split"]),
        "source": str(record.get("source") or ""),
        "source_revision": str(record.get("source_revision") or ""),
        "source_id": str(record.get("source_id") or ""),
        "category": str(record.get("category") or ""),
        "task_type": str(record.get("task_type") or ""),
        "group": str(record.get("group") or ""),
        "task": str(record.get("task") or ""),
        "subject": str(record.get("subject") or ""),
        "prompt": str(record.get("prompt") or ""),
        "question": str(record.get("question") or ""),
        "choices": [str(choice) for choice in (record.get("choices") or [])],
        "answer": str(record.get("answer") or ""),
        "response": str(record.get("response") or ""),
        "reference": (
            json.dumps(record["reference"], ensure_ascii=False, sort_keys=True)
            if record.get("reference") is not None
            else ""
        ),
        "turns": [str(turn) for turn in (record.get("turns") or [])],
        "task_prompt": str(record.get("task_prompt") or ""),
        "instruction_id_list": [
            str(item) for item in (record.get("instruction_id_list") or [])
        ],
        "kwargs": (
            json.dumps(record["kwargs"], ensure_ascii=False, sort_keys=True)
            if record.get("kwargs") is not None
            else ""
        ),
    }


def write_parquet(path: Path, records: Sequence[dict[str, Any]]) -> int:
    """Write one flat Parquet file, the format Hugging Face loads fastest."""
    try:
        from datasets import Dataset
    except ImportError as exc:  # pragma: no cover - depends on the data extra
        raise DataError(
            "Parquet output needs the data extra; run: uv pip install -e '.[data]'"
        ) from exc
    dataset = Dataset.from_list([flatten_record(record) for record in records])
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(path))
    return dataset.num_rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{line_number}: invalid JSON ({exc})") from exc
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_entry(path: Path, count: int) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "count": count}


def parquet_rows(path: Path) -> int | None:
    try:
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover - pyarrow ships with the data extra
        return None
    return pq.read_metadata(str(path)).num_rows


# --------------------------------------------------------------------------- prepare


def prepare_splits(
    config: ChallengeConfig,
    settings: SplitSettings,
    *,
    output_dir: Path | str = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Download, split and write the data. Returns the public manifest."""
    output = Path(output_dir)
    train_dir = output / "train"
    holdout_dir = output / "holdout"
    train_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    revisions: dict[str, str | None] = {}
    livebench = livebench_records(config, revisions=revisions)
    mmlu = mmlu_records(config, revisions=revisions)

    sources: dict[str, list[dict[str, Any]]] = {}
    for category in config.benchmarks.livebench.categories:
        sources[f"livebench_{category}"] = [
            record for record in livebench if record["category"] == category
        ]
    sources["mmlu"] = mmlu

    manifest_files: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "holdout": [],
        "parquet": [],
    }
    counts = {"train": 0, "holdout": 0}
    by_source = {"train": {}, "holdout": {}}
    holdout_ids: dict[str, list[str]] = {}
    all_train: list[dict[str, Any]] = []
    all_holdout: list[dict[str, Any]] = []

    for name, records in sources.items():
        train, holdout = split_records(
            records, train_ratio=settings.train_ratio, seed=_seed_for(settings.seed, name)
        )
        train = _mark(train, "train")
        holdout = _mark(holdout, "holdout")

        train_path = train_dir / f"{name}.jsonl"
        holdout_path = holdout_dir / f"{name}.jsonl"
        train_count = write_jsonl(train_path, train)
        holdout_count = write_jsonl(holdout_path, holdout)

        manifest_files["train"].append(_file_entry(train_path, train_count))
        manifest_files["holdout"].append(_file_entry(holdout_path, holdout_count))
        counts["train"] += train_count
        counts["holdout"] += holdout_count
        by_source["train"][name] = train_count
        by_source["holdout"][name] = holdout_count
        holdout_ids[name] = [record["id"] for record in holdout]
        all_train.extend(train)
        all_holdout.extend(holdout)

        if name.startswith("livebench_"):
            category = name.removeprefix("livebench_")
            holdout_ids[f"livebench_ids_{category}"] = [
                record["source_id"] for record in holdout
            ]

    train_parquet = output / "train.parquet"
    holdout_parquet = output / "holdout.parquet"
    manifest_files["parquet"] = [
        _file_entry(train_parquet, write_parquet(train_parquet, all_train)),
        _file_entry(holdout_parquet, write_parquet(holdout_parquet, all_holdout)),
    ]

    mmlu_holdout = read_jsonl(holdout_dir / "mmlu.jsonl")
    eval_items = []
    for record in mmlu_holdout:
        eval_items.append(
            {
                "id": record["id"],
                "split": "holdout",
                "prompt": record["prompt"],
                "verifier": "multiple_choice",
                "expected": record["answer"],
                "category": "mmlu",
                "task_type": "multiple_choice",
            }
        )
    eval_path = holdout_dir / HOLDOUT_EVAL_FILENAME
    eval_count = write_jsonl(eval_path, eval_items)

    livebench_id_map = {
        category: holdout_ids[f"livebench_ids_{category}"]
        for category in config.benchmarks.livebench.categories
    }
    livebench_ids_path = holdout_dir / "livebench_ids.json"
    livebench_ids_path.write_text(
        json.dumps(livebench_id_map, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    mmlu_ids_path = holdout_dir / "mmlu_ids.json"
    mmlu_ids_path.write_text(
        json.dumps(sorted(holdout_ids["mmlu"]), indent=2) + "\n", encoding="utf-8"
    )

    private_manifest = {
        "version": SPLIT_VERSION,
        "seed": settings.seed,
        "ids": {
            "mmlu": sorted(holdout_ids["mmlu"]),
            "livebench": livebench_id_map,
        },
        "files": {
            "holdout": manifest_files["holdout"],
            "parquet": [manifest_files["parquet"][1]],
            "eval": _file_entry(eval_path, eval_count),
            "livebench_ids": str(livebench_ids_path),
            "mmlu_ids": str(mmlu_ids_path),
        },
    }
    (holdout_dir / HOLDOUT_MANIFEST_FILENAME).write_text(
        json.dumps(private_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_meta = {
        f"livebench/{category}": {
            "revision": revisions.get(f"livebench/{category}"),
            "release_date": config.benchmarks.livebench.release_date,
        }
        for category in config.benchmarks.livebench.categories
    }
    source_meta[config.benchmarks.sanity_mmlu.dataset] = {
        "revision": config.benchmarks.sanity_mmlu.revision
        or revisions.get(config.benchmarks.sanity_mmlu.dataset),
        "subset": config.benchmarks.sanity_mmlu.subset,
        "split": config.benchmarks.sanity_mmlu.split,
        "sample_size": config.benchmarks.sanity_mmlu.sample_size,
    }
    try:
        import datasets

        datasets_version = datasets.__version__
    except ImportError:  # pragma: no cover - prepare already requires it
        datasets_version = None
    public_manifest = {
        "version": SPLIT_VERSION,
        "seed": settings.seed,
        "train_ratio": round(settings.train_ratio, 6),
        "holdout_ratio": round(settings.holdout_ratio, 6),
        "tool_versions": {"datasets": datasets_version},
        "sources": source_meta,
        "counts": {
            "train": counts["train"],
            "holdout": counts["holdout"],
            "by_source": by_source,
        },
        "files": manifest_files,
    }
    (output / "split_manifest.json").write_text(
        json.dumps(public_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return public_manifest


# --------------------------------------------------------------------------- verify


def _read_split_dir(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for file_path in sorted(path.glob("*.jsonl")):
        if file_path.name == HOLDOUT_EVAL_FILENAME:
            continue
        records.extend(read_jsonl(file_path))
    return records


def verify_splits(output_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Recompute hashes and prove the two partitions are disjoint."""
    output = Path(output_dir)
    manifest_path = output / "split_manifest.json"
    if not manifest_path.is_file():
        raise DataError(f"{manifest_path} is missing; run `prepare` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train = _read_split_dir(output / "train")
    holdout = _read_split_dir(output / "holdout")
    if not train:
        raise DataError(f"{output / 'train'} holds no records")
    if not holdout:
        raise DataError(f"{output / 'holdout'} holds no records")

    for split, records in (("train", train), ("holdout", holdout)):
        wrong = [record["id"] for record in records if record.get("split") != split]
        if wrong:
            raise DataError(
                f"{len(wrong)} records under {split}/ are not marked split={split!r} "
                f"(first: {wrong[0]})"
            )
        expected = manifest["files"][split]
        for entry in expected:
            path = Path(entry["path"])
            if not path.is_file():
                raise DataError(f"{path} is missing")
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise DataError(f"{path} changed since the split was written")
            count = len(read_jsonl(path))
            if count != entry["count"]:
                raise DataError(f"{path} holds {count} records, manifest says {entry['count']}")

    expected_rows = {"train.parquet": len(train), "holdout.parquet": len(holdout)}
    for entry in manifest.get("files", {}).get("parquet", []):
        path = Path(entry["path"])
        if not path.is_file():
            raise DataError(f"{path} is missing")
        if sha256_file(path) != entry["sha256"]:
            raise DataError(f"{path} changed since the split was written")
        rows = parquet_rows(path)
        if rows is not None and rows != entry["count"]:
            raise DataError(f"{path} holds {rows} rows, manifest says {entry['count']}")
        if path.name in expected_rows and rows != expected_rows[path.name]:
            raise DataError(f"{path} does not match the JSONL partition")

    train_ids = {record["id"] for record in train}
    holdout_ids = {record["id"] for record in holdout}
    overlap = sorted(train_ids & holdout_ids)
    if overlap:
        raise DataError(f"{len(overlap)} ids appear in both splits (first: {overlap[0]})")

    private_path = output / "holdout" / HOLDOUT_MANIFEST_FILENAME
    if private_path.is_file():
        private = json.loads(private_path.read_text(encoding="utf-8"))
        eval_path = output / "holdout" / HOLDOUT_EVAL_FILENAME
        eval_records = read_jsonl(eval_path)
        mmlu_holdout = {record["id"] for record in holdout if record["category"] == "mmlu"}
        eval_ids = {record["id"] for record in eval_records}
        if not eval_ids <= mmlu_holdout:
            raise DataError("private_holdout.jsonl contains ids outside the MMLU holdout")
        if eval_ids != mmlu_holdout:
            raise DataError("private_holdout.jsonl is not the complete MMLU holdout")
        if sorted(private["ids"]["mmlu"]) != sorted(mmlu_holdout):
            raise DataError("holdout manifest and MMLU holdout file disagree")
        for entry in private["files"]["holdout"]:
            path = Path(entry["path"])
            if sha256_file(path) != entry["sha256"]:
                raise DataError(f"{path} changed since the split was written")

    total = len(train) + len(holdout)
    summary = {
        "train": len(train),
        "holdout": len(holdout),
        "train_pct": 100.0 * len(train) / total,
        "holdout_pct": 100.0 * len(holdout) / total,
        "by_source": {
            "train": dict(Counter(record["source"] for record in train)),
            "holdout": dict(Counter(record["source"] for record in holdout)),
        },
    }
    return summary


def load_split(
    split: str,
    category: str | None = None,
    *,
    allow_holdout: bool = False,
    root: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load one partition. Holdout requires an explicit opt-in."""
    if split not in ("train", "holdout"):
        raise DataError("split must be 'train' or 'holdout'")
    if split == "holdout" and not allow_holdout:
        raise PermissionError(
            "refusing to load the holdout without allow_holdout=True; "
            "training code must use load_split('train')"
        )
    directory = data_root(root) / split
    if not directory.is_dir():
        raise DataError(f"{directory} does not exist; run `python -m hackathon_eval.data prepare`")
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == HOLDOUT_EVAL_FILENAME:
            continue
        for record in read_jsonl(path):
            if record.get("split") != split:
                raise DataError(f"{path} holds a record not marked split={split!r}")
            if category is not None and record.get("category") != category:
                continue
            records.append(record)
    return records


# --------------------------------------------------------------------------- Hugging Face

# Every published path has one canonical local path and one canonical Hub path. The mappings
# below are the single source of truth for both directions (publish and download).

PARQUET_LOCAL_TO_HUB = {
    "train.parquet": "data/train-00000-of-00001.parquet",
    "holdout.parquet": "data/holdout-00000-of-00001.parquet",
}
PUBLIC_MANIFEST_HUB_PATH = "split_manifest.json"
PRIVATE_MANIFEST_HUB_PATH = "holdout_manifest.json"


ID_LIST_NAMES = ("livebench_ids.json", "mmlu_ids.json", "private_holdout.jsonl")


def _hub_path(local_relative: str) -> str:
    """Map a local path under data/ to its path inside the published Hub repository."""
    name = Path(local_relative).name
    if local_relative == "split_manifest.json":
        return PUBLIC_MANIFEST_HUB_PATH
    if local_relative == "holdout/manifest.json":
        return PRIVATE_MANIFEST_HUB_PATH
    if local_relative in PARQUET_LOCAL_TO_HUB.values() or local_relative in PARQUET_LOCAL_TO_HUB:
        return PARQUET_LOCAL_TO_HUB.get(name, local_relative)
    if name in ID_LIST_NAMES:
        return f"ids/{name}"
    parts = Path(local_relative).parts
    if len(parts) == 2 and parts[0] in ("train", "holdout") and name.endswith(".jsonl"):
        return f"splits/{name}"
    raise DataError(f"no published path for {local_relative!r}")


def _card(name: str, split: str, count: int, manifest: dict[str, Any], tag: str) -> str:
    sources = "\n".join(
        f"- `{source}` at `{meta.get('revision') or 'unpinned'}`"
        for source, meta in sorted(manifest.get("sources", {}).items())
    )
    license_note = (
        "LiveBench-derived rows: Apache-2.0 (upstream LiveBench). "
        "MMLU-derived rows: MIT (upstream cais/mmlu). Verify the upstream terms before "
        "redistributing."
    )
    return f"""---
pretty_name: {name}
license: other
license_name: apache-2.0-and-mit
task_categories:
- text-generation
tags:
- livebench
- mmlu
- fine-tuning
- hackathon
---

# {name}

Artifact tag: `{tag}`. Load exactly this tag:

```python
from datasets import load_dataset
ds = load_dataset("{name}", revision="{tag}", split="train")
```

The `{split}` partition of the Sub-1B LLM Fine-Tuning Hackathon data: {count} rows.

Generated with seed `{manifest.get('seed')}` from:

{sources}

The Parquet schema is flat. `reference`, `kwargs` and `instruction_id_list` follow the record
schema in the hackathon repository; `reference` and `kwargs` are JSON-encoded strings.

{license_note}

Do not train on a holdout repository.
"""


def _check_tag_is_free(api: Any, repo_id: str, tag: str) -> None:
    refs = api.list_repo_refs(repo_id=repo_id, repo_type="dataset")
    existing = [ref.tag for ref in refs.tags if ref.tag == tag]
    if existing:
        raise DataError(f"{repo_id} already carries tag {tag!r}; bump the artifact tag instead")


def _upload_plan_train(output: Path) -> list[tuple[Path, str]]:
    plan = [(output / "split_manifest.json", PUBLIC_MANIFEST_HUB_PATH)]
    plan.append((output / "train.parquet", PARQUET_LOCAL_TO_HUB["train.parquet"]))
    for jsonl in sorted((output / "train").glob("*.jsonl")):
        plan.append((jsonl, _hub_path(f"train/{jsonl.name}")))
    return plan


def _upload_plan_holdout(output: Path) -> list[tuple[Path, str]]:
    plan = [
        (output / "holdout.parquet", PARQUET_LOCAL_TO_HUB["holdout.parquet"]),
        (output / "holdout" / HOLDOUT_MANIFEST_FILENAME, PRIVATE_MANIFEST_HUB_PATH),
    ]
    for name in ("livebench_ids.json", "mmlu_ids.json", "private_holdout.jsonl"):
        path = output / "holdout" / name
        if path.is_file():
            plan.append((path, _hub_path(f"holdout/{name}")))
    for jsonl in sorted((output / "holdout").glob("*.jsonl")):
        if jsonl.name == HOLDOUT_EVAL_FILENAME:
            continue
        plan.append((jsonl, _hub_path(f"holdout/{jsonl.name}")))
    return plan


def publish_split(
    *,
    output_dir: Path | str = DEFAULT_DATA_DIR,
    train_repo: str,
    holdout_repo: str,
    tag: str,
    token: str | None = None,
) -> dict[str, Any]:
    """Verify the local split, upload it to two Hub repositories, tag both, prove the round trip.

    The train repository is public; the holdout repository is private and carries the ground
    truth. Consumers load by ``tag`` so a future upstream rotation cannot change what they get.
    """
    if not train_repo.strip() or not holdout_repo.strip():
        raise DataError("--train-repo and --holdout-repo are required")
    if train_repo.strip() == holdout_repo.strip():
        raise DataError("train and holdout must be different repositories")
    if not tag.strip():
        raise DataError("--tag is required, e.g. split-v1")
    output = Path(output_dir)
    verify_splits(output)

    plan_train = _upload_plan_train(output)
    plan_holdout = _upload_plan_holdout(output)
    manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    # fail fast if the private manifest is unreadable; its content is checked by verify_splits
    json.loads((output / "holdout" / HOLDOUT_MANIFEST_FILENAME).read_text(encoding="utf-8"))

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - a core dependency
        raise DataError("huggingface_hub is not installed") from exc
    api = HfApi(token=token)

    try:
        existing = api.dataset_info(holdout_repo)
    except Exception:  # noqa: BLE001 - missing repo or no access; create_repo handles it
        existing = None
    if existing is not None and not getattr(existing, "private", True):
        raise DataError(
            f"{holdout_repo} already exists and is public; refusing to upload the holdout"
        )
    api.create_repo(repo_id=train_repo, repo_type="dataset", private=False, exist_ok=True)
    api.create_repo(repo_id=holdout_repo, repo_type="dataset", private=True, exist_ok=True)
    for repo in (train_repo, holdout_repo):
        _check_tag_is_free(api, repo, tag)

    for plan, repo in ((plan_train, train_repo), (plan_holdout, holdout_repo)):
        for local_path, hub_path in plan:
            if not local_path.is_file():
                raise DataError(f"{local_path} is missing; run `prepare` first")
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=hub_path,
                repo_id=repo,
                repo_type="dataset",
                commit_message=f"publish {hub_path} ({tag})",
            )
    api.upload_file(
        path_or_fileobj=_card(train_repo, "train", manifest["counts"]["train"], manifest, tag)
        .encode("utf-8"),
        path_in_repo="README.md",
        repo_id=train_repo,
        repo_type="dataset",
        commit_message=f"dataset card ({tag})",
    )
    api.upload_file(
        path_or_fileobj=_card(holdout_repo, "holdout", manifest["counts"]["holdout"], manifest, tag)
        .encode("utf-8"),
        path_in_repo="README.md",
        repo_id=holdout_repo,
        repo_type="dataset",
        commit_message=f"dataset card ({tag})",
    )
    for repo in (train_repo, holdout_repo):
        api.create_tag(repo_id=repo, repo_type="dataset", tag=tag)

    _round_trip_check(
        api,
        train_repo_name=train_repo,
        holdout_repo_name=holdout_repo,
        plan_train=plan_train,
        plan_holdout=plan_holdout,
        tag=tag,
    )
    return {
        "train_repo": train_repo,
        "holdout_repo": holdout_repo,
        "tag": tag,
        "train_rows": manifest["counts"]["train"],
        "holdout_rows": manifest["counts"]["holdout"],
        "train_files": [hub_path for _, hub_path in plan_train],
        "holdout_files": [hub_path for _, hub_path in plan_holdout],
    }


def _round_trip_check(
    api: Any,
    *,
    train_repo_name: str,
    holdout_repo_name: str,
    plan_train: list[tuple[Path, str]],
    plan_holdout: list[tuple[Path, str]],
    tag: str,
) -> None:
    """Re-download both repositories at the tag and prove the bytes survived the upload."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        scratch_dir = Path(scratch)
        for repo_name, plan in (
            (train_repo_name, plan_train),
            (holdout_repo_name, plan_holdout),
        ):
            snapshot_dir = scratch_dir / repo_name.replace("/", "__")
            api.snapshot_download(
                repo_id=repo_name, repo_type="dataset", revision=tag, local_dir=str(snapshot_dir)
            )
            for local_path, hub_path in plan:
                downloaded = snapshot_dir / hub_path
                if not downloaded.is_file():
                    raise DataError(f"round trip failed: {repo_name}@{tag} lacks {hub_path}")
                if sha256_file(downloaded) != sha256_file(local_path):
                    raise DataError(
                        f"round trip failed: {hub_path} in {repo_name}@{tag} differs from the "
                        "uploaded bytes"
                    )


def download_split(
    config: ChallengeConfig,
    *,
    output_dir: Path | str = DEFAULT_DATA_DIR,
    tag: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Reassemble the local data/ tree from the published Hub artifact and verify it."""
    artifact = config.data_artifact
    if artifact is None:
        raise DataError(
            "the challenge config does not name a data_artifact; run `publish` first or "
            "prepare locally"
        )
    tag = tag or artifact.tag
    output = Path(output_dir)
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - a core dependency
        raise DataError("huggingface_hub is not installed") from exc
    api = HfApi(token=token)

    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        scratch_dir = Path(scratch)
        for repo, split in (
            (artifact.train_repo, "train"),
            (artifact.holdout_repo, "holdout"),
        ):
            snapshot_dir = scratch_dir / split
            api.snapshot_download(
                repo_id=repo,
                repo_type="dataset",
                revision=tag,
                local_dir=str(snapshot_dir),
            )
            for hub_path in _published_files(snapshot_dir):
                local = _download_target(hub_path, split)
                if local is None:
                    continue
                target = output / local
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snapshot_dir / hub_path, target)
    summary = verify_splits(output)
    return {
        "artifact": {
            "train_repo": artifact.train_repo,
            "holdout_repo": artifact.holdout_repo,
            "tag": tag,
        },
        "summary": summary,
    }


def _published_files(snapshot_dir: Path) -> list[str]:
    return sorted(
        str(path.relative_to(snapshot_dir))
        for path in snapshot_dir.rglob("*")
        if path.is_file() and ".cache" not in path.parts
    )


def _download_target(hub_path: str, split: str) -> str | None:
    """Where one published file lands in the local data/ tree; None skips it (README cards)."""
    if hub_path == "README.md":
        return None  # the repo keeps its own tracked data/README.md, never the Hub card
    if Path(hub_path).name.startswith("."):
        return None  # Hub housekeeping files (.gitattributes, cache metadata)
    parts = Path(hub_path).parts
    if split == "train":
        if hub_path == PUBLIC_MANIFEST_HUB_PATH:
            return "split_manifest.json"
        if hub_path == PARQUET_LOCAL_TO_HUB["train.parquet"]:
            return "train.parquet"
    else:
        if hub_path == PRIVATE_MANIFEST_HUB_PATH:
            return "holdout/manifest.json"
        if hub_path == PARQUET_LOCAL_TO_HUB["holdout.parquet"]:
            return "holdout.parquet"
    if len(parts) == 2 and parts[0] in ("splits", "ids"):
        return f"{split}/{parts[1]}"
    raise DataError(f"unexpected file in the {split} artifact: {hub_path!r}")


# --------------------------------------------------------------------------- CLI


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"train   {summary['train']:>5}  {summary['train_pct']:.1f}%\n"
        f"holdout {summary['holdout']:>5}  {summary['holdout_pct']:.1f}%"
    )
    for split in ("train", "holdout"):
        for source, count in sorted(summary["by_source"][split].items()):
            print(f"  {split:<7} {source:<38} {count}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hackathon_eval.data")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="download and write the 70/30 split")
    prepare.add_argument("--challenge", type=Path, default=DEFAULT_CHALLENGE_PATH)
    prepare.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    prepare.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR)

    for name, help_text in (
        ("verify", "recompute hashes and prove the splits are disjoint"),
        ("summary", "print the split counts without changing anything"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR)

    publish = subparsers.add_parser(
        "publish", help="verify the local split and upload it to two tagged Hub repositories"
    )
    publish.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR)
    publish.add_argument(
        "--train-repo", required=True, help="public dataset repo for the train split"
    )
    publish.add_argument(
        "--holdout-repo", required=True, help="private dataset repo for the holdout split"
    )
    publish.add_argument(
        "--tag", required=True, help="Hub tag pinned on both repositories, e.g. split-v1"
    )

    download = subparsers.add_parser(
        "download", help="reassemble data/ from the published artifact and verify it"
    )
    download.add_argument("--config", type=Path, default=DEFAULT_CHALLENGE_PATH)
    download.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR)
    download.add_argument("--tag", help="override the artifact tag from the config")

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            config = ChallengeConfig.load(args.challenge)
            settings = load_split_settings(args.splits)
            prepare_splits(config, settings, output_dir=args.output)
            print(f"wrote {args.output}/split_manifest.json")
            _print_summary(verify_splits(args.output))
            return 0
        if args.command == "publish":
            info = publish_split(
                output_dir=args.output,
                train_repo=args.train_repo,
                holdout_repo=args.holdout_repo,
                tag=args.tag,
            )
            print(
                f"train   https://huggingface.co/datasets/{info['train_repo']} "
                f"({info['train_rows']} rows, public, tag {info['tag']})"
            )
            print(
                f"holdout https://huggingface.co/datasets/{info['holdout_repo']} "
                f"({info['holdout_rows']} rows, private, tag {info['tag']})"
            )
            print("load with:")
            print(f'  load_dataset("{info["train_repo"]}", revision="{info["tag"]}")')
            print(
                f'  load_dataset("{info["holdout_repo"]}", revision="{info["tag"]}", '
                'split="holdout", token=True)'
            )
            return 0
        if args.command == "download":
            config = ChallengeConfig.load(args.config)
            info = download_split(config, output_dir=args.output, tag=args.tag)
            artifact = info["artifact"]
            print(
                f"downloaded {artifact['train_repo']} and {artifact['holdout_repo']} "
                f"at tag {artifact['tag']}"
            )
            _print_summary(info["summary"])
            return 0
        summary = verify_splits(args.output)
        _print_summary(summary)
        return 0
    except DataError as exc:
        print(f"data: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
