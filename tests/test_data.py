"""The data split is a pure function of records: no network, no GPU, no dataset download."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hackathon_eval.data import (
    DataError,
    _file_entry,
    flatten_record,
    load_split,
    push_to_hub,
    split_records,
    verify_splits,
    write_jsonl,
    write_parquet,
)
from hackathon_eval.runners.sanity_runner import mmlu_id


def _records(count: int, category: str = "livebench_data_analysis") -> list[dict]:
    return [
        {
            "id": f"{category}:{index:03d}",
            "split": "unsplit",
            "source": "livebench/data_analysis",
            "category": category,
            "group": f"task_{index % 3}",
        }
        for index in range(count)
    ]


def test_split_is_deterministic_and_exact():
    records = _records(10)
    train, holdout = split_records(records, train_ratio=0.70, seed=42)
    assert (len(train), len(holdout)) == (7, 3)
    assert {record["id"] for record in train}.isdisjoint({record["id"] for record in holdout})

    again_train, again_holdout = split_records(records, train_ratio=0.70, seed=42)
    assert [record["id"] for record in train] == [record["id"] for record in again_train]
    assert [record["id"] for record in holdout] == [record["id"] for record in again_holdout]


def test_split_ignores_a_different_seed_and_duplicates():
    records = _records(10) + [_records(10)[0]]
    train, holdout = split_records(records, train_ratio=0.70, seed=7)
    assert len(train) + len(holdout) == 10
    assert len({record["id"] for record in train + holdout}) == 10


def test_mmlu_id_is_stable_and_uses_all_fields():
    first = mmlu_id("anatomy", "Question?", ["a", "b", "c", "d"])
    assert first == mmlu_id("anatomy", "Question?", ["a", "b", "c", "d"])
    assert first != mmlu_id("anatomy", "Question?", ["a", "b", "c", "e"])
    assert first.startswith("mmlu:")


def _write_split_tree(root: Path, *, overlap: bool = False) -> None:
    train = [
        {
            "id": "train-1",
            "split": "train",
            "source": "livebench/data_analysis",
            "category": "data_analysis",
        },
        {
            "id": "train-2",
            "split": "train",
            "source": "livebench/data_analysis",
            "category": "data_analysis",
        },
    ]
    holdout = [
        {
            "id": "holdout-1",
            "split": "holdout",
            "source": "livebench/data_analysis",
            "category": "data_analysis",
        }
    ]
    if overlap:
        holdout.append(dict(train[0], split="holdout"))

    train_path = root / "train" / "data_analysis.jsonl"
    holdout_path = root / "holdout" / "data_analysis.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(holdout_path, holdout)

    manifest = {
        "version": 1,
        "seed": 42,
        "train_ratio": 0.7,
        "holdout_ratio": 0.3,
        "counts": {"train": len(train), "holdout": len(holdout)},
        "files": {
            "train": [_file_entry(train_path, len(train))],
            "holdout": [_file_entry(holdout_path, len(holdout))],
        },
    }
    (root / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_verify_accepts_a_disjoint_tree(tmp_path):
    _write_split_tree(tmp_path)
    summary = verify_splits(tmp_path)
    assert summary["train"] == 2
    assert summary["holdout"] == 1
    assert summary["train_pct"] == pytest.approx(200 / 3)


def test_verify_rejects_an_id_in_both_splits(tmp_path):
    _write_split_tree(tmp_path, overlap=True)
    with pytest.raises(DataError, match="both splits"):
        verify_splits(tmp_path)


def test_load_split_requires_an_explicit_holdout_opt_in(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "holdout").mkdir()
    write_jsonl(
        tmp_path / "train" / "mmlu.jsonl",
        [{"id": "a", "split": "train", "category": "mmlu"}],
    )
    write_jsonl(
        tmp_path / "holdout" / "mmlu.jsonl",
        [{"id": "b", "split": "holdout", "category": "mmlu"}],
    )

    assert [record["id"] for record in load_split("train", root=tmp_path)] == ["a"]
    with pytest.raises(PermissionError):
        load_split("holdout", root=tmp_path)
    holdout = load_split("holdout", allow_holdout=True, root=tmp_path)
    assert [record["id"] for record in holdout] == ["b"]


def test_flatten_record_is_stable_and_json_encodes_nested_values():
    record = {
        "id": "x",
        "split": "train",
        "source": "livebench/data_analysis",
        "category": "data_analysis",
        "task_type": "structured_generation",
        "reference": {"label": "a"},
        "kwargs": [{"num_words": 4}],
        "choices": ["a", "b"],
    }
    flat = flatten_record(record)
    assert flat["task_type"] == "structured_generation"
    assert flat["choices"] == ["a", "b"]
    assert json.loads(flat["reference"]) == {"label": "a"}
    assert json.loads(flat["kwargs"]) == [{"num_words": 4}]
    assert flat["turns"] == []


def test_write_parquet_roundtrips_the_flat_schema(tmp_path):
    pytest.importorskip("datasets")
    records = [
        {
            "id": f"id-{index}",
            "split": "train",
            "source": "cais/mmlu",
            "category": "mmlu",
            "task_type": "multiple_choice",
            "prompt": "p",
            "choices": ["a", "b", "c", "d"],
            "answer": "A",
            "response": "Answer: A",
        }
        for index in range(3)
    ]
    path = tmp_path / "train.parquet"
    assert write_parquet(path, records) == 3

    from datasets import load_dataset

    dataset = load_dataset("parquet", data_files=str(path), split="train")
    assert dataset.num_rows == 3
    assert dataset[0]["task_type"] == "multiple_choice"


def test_push_to_hub_refuses_the_same_repository():
    with pytest.raises(DataError, match="different repositories"):
        push_to_hub(train_repo="me/data", holdout_repo="me/data")


def test_push_to_hub_requires_a_prepared_split(tmp_path):
    with pytest.raises(DataError, match="prepare"):
        push_to_hub(output_dir=tmp_path, train_repo="me/train", holdout_repo="me/holdout")


def test_load_split_rejects_a_record_with_the_wrong_label(tmp_path):
    (tmp_path / "train").mkdir()
    write_jsonl(
        tmp_path / "train" / "mmlu.jsonl",
        [{"id": "a", "split": "holdout", "category": "mmlu"}],
    )
    with pytest.raises(DataError, match="not marked"):
        load_split("train", root=tmp_path)
