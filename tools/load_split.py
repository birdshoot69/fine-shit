"""Load the hackathon split without installing the harness.

JSONL needs only the standard library. Parquet uses ``datasets`` (or any Parquet reader).
The holdout still requires an explicit opt-in.

    python tools/load_split.py --split train --category mmlu
    python tools/load_split.py --split train --parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_split(
    split: str,
    category: str | None = None,
    *,
    allow_holdout: bool = False,
    root: str | Path = "data",
) -> list[dict[str, Any]]:
    if split not in ("train", "holdout"):
        raise ValueError("split must be 'train' or 'holdout'")
    if split == "holdout" and not allow_holdout:
        raise PermissionError("pass allow_holdout=True to read the holdout")
    directory = Path(root) / split
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} does not exist; run `make data`")
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == "private_holdout.jsonl":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") != split:
                raise ValueError(f"{path} holds a record not marked split={split!r}")
            if category is None or record.get("category") == category:
                records.append(record)
    return records


def load_parquet(split: str, *, root: str | Path = "data"):
    """Return a Hugging Face Dataset from one flat Parquet file."""
    from datasets import load_dataset

    path = Path(root) / f"{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run `make data`")
    return load_dataset("parquet", data_files=str(path), split="train")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "holdout"), default="train")
    parser.add_argument("--category")
    parser.add_argument("--root", default="data")
    parser.add_argument("--parquet", action="store_true")
    parser.add_argument("--allow-holdout", action="store_true")
    args = parser.parse_args()
    if args.split == "holdout" and not args.allow_holdout:
        raise SystemExit("refusing the holdout without --allow-holdout")
    if args.parquet:
        dataset = load_parquet(args.split, root=args.root)
        print(f"{args.split}: {dataset.num_rows} rows; columns={dataset.column_names}")
        return
    records = load_split(
        args.split,
        category=args.category,
        allow_holdout=args.allow_holdout,
        root=args.root,
    )
    print(f"{args.split}: {len(records)} records")
    if records:
        print(f"keys: {sorted(records[0])}")


if __name__ == "__main__":
    main()
