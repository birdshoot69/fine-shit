"""Load the hackathon split: a thin CLI over the harness loader.

The split rules live in ``src/hackathon_eval/data.py``. Participants normally get the data from
the published Hugging Face artifact (``load_dataset("org/hackathon-sub1b-train")``) or the
downloaded ``data/train.parquet``; this CLI reads the local JSONL tree.

    python tools/load_split.py --split train --category mmlu
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "holdout"), default="train")
    parser.add_argument("--category")
    parser.add_argument("--root", default="data")
    parser.add_argument("--parquet", action="store_true")
    parser.add_argument("--allow-holdout", action="store_true")
    args = parser.parse_args()
    try:
        from hackathon_eval.data import load_split
    except ImportError as exc:
        raise SystemExit(
            "the harness is not installed (pip install -e '.[data]'); or load the published "
            "Parquet from the Hugging Face artifact"
        ) from exc
    if args.parquet:
        from datasets import load_dataset

        path = f"{args.root}/{args.split}.parquet"
        dataset = load_dataset("parquet", data_files=path, split="train")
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
