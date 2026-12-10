"""The data split is a pure function of records: no network, no GPU, no dataset download."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from hackathon_eval.config import ChallengeConfig
from hackathon_eval.data import (
    DataError,
    _file_entry,
    download_split,
    flatten_record,
    load_split,
    publish_split,
    split_records,
    write_jsonl,
    write_parquet,
)
from hackathon_eval.runners.sanity_runner import mmlu_id
from support import challenge_dict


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


def test_load_split_rejects_a_record_with_the_wrong_label(tmp_path):
    (tmp_path / "train").mkdir()
    write_jsonl(
        tmp_path / "train" / "mmlu.jsonl",
        [{"id": "a", "split": "holdout", "category": "mmlu"}],
    )
    with pytest.raises(DataError, match="not marked"):
        load_split("train", root=tmp_path)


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


# --------------------------------------------------------------------------- pinned revisions


@pytest.fixture
def fake_datasets(monkeypatch):
    captured: dict[str, object] = {}

    def load_dataset(name, split=None, revision=None, **kwargs):
        captured["name"] = name
        captured["revision"] = revision
        return [
            {
                "question_id": "q1",
                "turns": ["do the thing"],
                "task": "task_one",
                "task_prompt": None,
                "instruction_id_list": [],
                "kwargs": [],
                "ground_truth": None,
                "livebench_release_date": "2024-06-01",
                "livebench_removal_date": None,
            }
        ]

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", module)
    return captured


def test_livebench_records_download_at_the_pinned_revision(fake_datasets):
    config = ChallengeConfig.model_validate(
        challenge_dict(
            **{"benchmarks__livebench__categories": ["instruction_following"],
               "benchmarks__livebench__revisions": {"instruction_following": "0abc123"}}
        )
    )
    from hackathon_eval.data import livebench_records

    records = livebench_records(config)
    assert fake_datasets["revision"] == "0abc123"
    assert records[0]["id"] == "livebench:instruction_following:q1"


# --------------------------------------------------------------------------- publish / download


class _FakeHfApi:
    """Records every call; snapshot_download replays the uploaded bytes.

    State lives on the class so consecutive publish runs (the tag-refusal test) and pre-seeded
    infos (the public-holdout refusal test) work against the same fake Hub.
    """

    repos: dict[str, bool] = {}
    files: dict[str, dict[str, bytes]] = {}
    tags: dict[str, list[str]] = {}
    dataset_infos: dict[str, SimpleNamespace] = {}
    last: _FakeHfApi | None = None

    def __init__(self, token=None):
        self.token = token
        _FakeHfApi.last = self

    def dataset_info(self, repo_id):
        info = self.dataset_infos.get(repo_id)
        if info is None:
            raise LookupError(repo_id)
        return info

    def create_repo(self, repo_id, repo_type=None, private=False, exist_ok=False):
        self.repos[repo_id] = private
        # the real Hub seeds .gitattributes on creation
        self.files.setdefault(repo_id, {".gitattributes": b"*.gitattributes text"})

    def list_repo_refs(self, repo_id, repo_type=None):
        return SimpleNamespace(
            tags=[SimpleNamespace(name=t) for t in self.tags.get(repo_id, [])]
        )

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, **kwargs):
        if isinstance(path_or_fileobj, (str, Path)):
            data = Path(path_or_fileobj).read_bytes()
        elif isinstance(path_or_fileobj, bytes):
            data = path_or_fileobj
        else:
            data = path_or_fileobj.read()
        self.files.setdefault(repo_id, {})[path_in_repo] = data

    def create_tag(self, repo_id, repo_type=None, tag=None, **kwargs):
        self.tags.setdefault(repo_id, []).append(tag)

    def list_repo_files(self, repo_id, repo_type=None, revision=None):
        return sorted(self.files.get(repo_id, {}))

    def delete_file(self, path_in_repo, repo_id, repo_type=None, **kwargs):
        self.files.get(repo_id, {}).pop(path_in_repo, None)

    def snapshot_download(self, repo_id, repo_type=None, revision=None, local_dir=None):
        for name, data in self.files[repo_id].items():
            path = Path(local_dir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return str(local_dir)


def use_fake_hub(monkeypatch) -> None:
    """Stub HfApi for publish/download. Call after tree building: the real ``datasets``
    package imports huggingface_hub internals while writing parquet fixtures."""
    module = types.ModuleType("huggingface_hub")
    module.HfApi = _FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setattr(
        _FakeHfApi, "repos", {}, raising=False
    )
    _FakeHfApi.files = {}
    _FakeHfApi.tags = {}
    _FakeHfApi.dataset_infos = {}
    _FakeHfApi.last = None
    monkeypatch.setattr(
        _FakeHfApi, "files", {}, raising=False
    )
    monkeypatch.setattr(
        _FakeHfApi, "tags", {}, raising=False
    )
    monkeypatch.setattr(
        _FakeHfApi, "dataset_infos", {}, raising=False
    )
    monkeypatch.setattr(_FakeHfApi, "last", None, raising=False)


def _write_full_split_tree(root: Path) -> None:
    """A tiny but complete split tree: hashes, parquet, private manifest, id lists."""
    pytest.importorskip("datasets")
    train = _records(2, category="mmlu")
    holdout = _records(1, category="mmlu")
    for record in holdout:
        record["id"] = "mmlu:100"  # disjoint from the train ids
    for record in train + holdout:
        record["source"] = "cais/mmlu"
    for record in train:
        record["split"] = "train"
    for record in holdout:
        record["split"] = "holdout"
    write_jsonl(root / "train" / "mmlu.jsonl", train)
    write_jsonl(root / "holdout" / "mmlu.jsonl", holdout)
    write_parquet(root / "train.parquet", train)
    write_parquet(root / "holdout.parquet", holdout)

    eval_items = [
        {
            "id": record["id"],
            "split": "holdout",
            "prompt": "p",
            "verifier": "multiple_choice",
            "expected": "A",
            "category": "mmlu",
            "task_type": "multiple_choice",
        }
        for record in holdout
    ]
    write_jsonl(root / "holdout" / "private_holdout.jsonl", eval_items)
    (root / "holdout" / "livebench_ids.json").write_text(
        json.dumps({"instruction_following": ["if1"], "data_analysis": ["da1"]}), encoding="utf-8"
    )
    (root / "holdout" / "mmlu_ids.json").write_text(
        json.dumps([record["id"] for record in holdout]), encoding="utf-8"
    )

    holdout_entries = [_file_entry(root / "holdout" / "mmlu.jsonl", len(holdout))]
    private = {
        "version": 1,
        "seed": 42,
        "ids": {"mmlu": [record["id"] for record in holdout], "livebench": {}},
        "files": {
            "holdout": holdout_entries,
            "eval": _file_entry(root / "holdout" / "private_holdout.jsonl", len(eval_items)),
            "livebench_ids": str(root / "holdout" / "livebench_ids.json"),
            "mmlu_ids": str(root / "holdout" / "mmlu_ids.json"),
        },
    }
    (root / "holdout" / "manifest.json").write_text(json.dumps(private), encoding="utf-8")

    manifest = {
        "version": 1,
        "seed": 42,
        "train_ratio": 0.7,
        "holdout_ratio": 0.3,
        "counts": {
            "train": len(train),
            "holdout": len(holdout),
            "by_source": {"train": {"mmlu": len(train)}, "holdout": {"mmlu": len(holdout)}},
        },
        "files": {
            "train": [_file_entry(root / "train" / "mmlu.jsonl", len(train))],
            "holdout": holdout_entries,
            "parquet": [
                _file_entry(root / "train.parquet", len(train)),
                _file_entry(root / "holdout.parquet", len(holdout)),
            ],
        },
    }
    (root / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_publish_uploads_everything_tags_both_and_survives_the_round_trip(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    info = publish_split(
        output_dir=root,
        train_repo="me/train",
        holdout_repo="me/holdout",
        tag="split-v1",
    )
    api = _FakeHfApi.last
    assert api is not None
    assert api.repos == {"me/train": False, "me/holdout": True}
    assert api.tags == {"me/train": ["split-v1"], "me/holdout": ["split-v1"]}
    train_paths = set(api.files["me/train"])
    holdout_paths = set(api.files["me/holdout"])
    assert train_paths == {
        ".gitattributes",
        "split_manifest.json",
        "data/train-00000-of-00001.parquet",
        "README.md",
    }
    assert holdout_paths == {
        ".gitattributes",
        "holdout_manifest.json",
        "ids/livebench_ids.json",
        "ids/mmlu_ids.json",
        "ids/private_holdout.jsonl",
        "README.md",
    }
    assert info["train_rows"] == 2 and info["holdout_rows"] == 1
    assert "split-v1" in (api.files["me/train"]["README.md"]).decode()


def test_publish_refuses_a_tag_that_already_exists(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    publish_split(output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="split-v1")
    with pytest.raises(DataError, match="already carries tag"):
        publish_split(
            output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="split-v1"
        )


def test_publish_refuses_a_public_holdout_repository(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    _FakeHfApi.dataset_infos["me/holdout"] = SimpleNamespace(private=False)
    with pytest.raises(DataError, match="already exists and is public"):
        publish_split(output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="v1")


def test_publish_requires_a_prepared_split(tmp_path):
    with pytest.raises(DataError, match="prepare"):
        publish_split(
            output_dir=tmp_path, train_repo="me/train", holdout_repo="me/holdout", tag="v1"
        )


def test_publish_refuses_the_same_repository(tmp_path):
    with pytest.raises(DataError, match="different repositories"):
        publish_split(output_dir=tmp_path, train_repo="me/data", holdout_repo="me/data", tag="v1")


def _artifact_config() -> ChallengeConfig:
    return ChallengeConfig.model_validate(
        challenge_dict(
            **{
                "data_artifact": {
                    "train_repo": "me/train",
                    "holdout_repo": "me/holdout",
                    "tag": "split-v1",
                }
            }
        )
    )


def test_download_reassembles_the_tree_and_verifies(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    publish_split(output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="split-v1")

    fresh = tmp_path / "fresh"
    info = download_split(_artifact_config(), output_dir=fresh)
    assert (fresh / "split_manifest.json").is_file()
    assert not (fresh / "train.parquet").is_file()  # judge mode fetches the manifest only
    assert (fresh / "holdout" / "manifest.json").is_file()
    assert (fresh / "holdout" / "livebench_ids.json").is_file()
    assert (fresh / "holdout" / "mmlu_ids.json").is_file()
    assert (fresh / "holdout" / "private_holdout.jsonl").is_file()
    assert not (fresh / "holdout" / "mmlu.jsonl").exists()  # holdout rows are not published
    assert info["summary"]["train"] == 2 and info["summary"]["holdout"] == 1

    with_rows = tmp_path / "with-rows"
    download_split(_artifact_config(), output_dir=with_rows, rows=True)
    assert (with_rows / "train.parquet").is_file()


def test_download_skips_hub_housekeeping_files(tmp_path, monkeypatch):
    """.gitattributes and the card never land in the assembled tree."""
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    publish_split(output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="split-v1")
    _FakeHfApi.files["me/train"][".gitattributes"] = b"* text=auto"
    _FakeHfApi.files["me/holdout"][".gitattributes"] = b"* text=auto"
    fresh = tmp_path / "fresh"
    download_split(_artifact_config(), output_dir=fresh, rows=True)
    assert not (fresh / ".gitattributes").exists()
    assert not (fresh / "README.md").exists()


def test_published_card_credits_the_sources(tmp_path):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    manifest = json.loads((root / "split_manifest.json").read_text())
    manifest["sources"] = {
        "livebench/data_analysis": {"revision": "31b9661", "release_date": "2024-11-25"},
        "cais/mmlu": {"revision": "c30699e"},
    }
    from hackathon_eval.data import _card

    card = _card("me/train", "train", 2, manifest, "split-v2")
    assert "LiveBench: A Challenging, Contamination-Limited LLM Benchmark" in card
    assert "Measuring Massive Multitask Language Understanding" in card
    assert "github.com/LiveBench/LiveBench" in card
    assert "cais/mmlu" in card
    assert "Apache-2.0" in card and "MIT" in card
    assert "seed **42**" in card and "train ratio **0.7**" in card
    assert "31b9661" in card and "c30699e" in card
    assert card.count("revision `") >= 2


def test_manifest_records_the_config_pinned_livebench_revisions(tmp_path, monkeypatch):
    """A pinned revision must reach the manifest even though nothing is fetched ad hoc."""

    captured = {}

    class _FakeDataset(list):
        def shuffle(self, seed=None):
            return self

        def select(self, rng):
            return [self[i] for i in rng]

    def fake_load_dataset(name, subset=None, split=None, revision=None, **kwargs):
        captured[name] = revision
        if name == "cais/mmlu":
            return _FakeDataset(
                [
                    {
                        "question": "Q?",
                        "choices": ["a", "b", "c", "d"],
                        "answer": 1,
                        "subject": "anatomy",
                    }
                ]
            )
        return [
            {
                "question_id": "q1",
                "turns": ["t"],
                "task": "task_one",
                "task_prompt": None,
                "instruction_id_list": [],
                "kwargs": [],
                "ground_truth": None,
                "livebench_release_date": "2024-06-01",
                "livebench_removal_date": None,
            }
        ]

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    config = ChallengeConfig.model_validate(
        challenge_dict(
            **{"benchmarks__livebench__categories": ["instruction_following"],
               "benchmarks__livebench__revisions": {"instruction_following": "0abc123"}}
        )
    )
    from hackathon_eval.data import SplitSettings, prepare_splits

    prepare_splits(config, SplitSettings(), output_dir=tmp_path)
    manifest = json.loads((tmp_path / "split_manifest.json").read_text())
    assert manifest["sources"]["livebench/instruction_following"]["revision"] == "0abc123"
    assert captured["livebench/instruction_following"] == "0abc123"


def test_flatten_record_bakes_the_training_transformation():
    record = {
        "id": "m",
        "split": "train",
        "category": "mmlu",
        "task_type": "multiple_choice",
        "prompt": "Q?",
        "response": "Answer: B",
        "answer": "B",
    }
    from hackathon_eval.data import flatten_record, messages_for, target_for

    flat = flatten_record(record)
    assert flat["target"] == "Answer: B"
    assert json.loads(flat["messages"]) == [
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "Answer: B"},
    ]
    constrained = {"id": "i", "split": "train", "category": "instruction_following",
                   "task_type": "constrained_generation", "prompt": "Write 5 words."}
    assert target_for(constrained) == "" and messages_for(constrained) == ""
    analysis = {"id": "d", "split": "train", "category": "data_analysis",
                "task_type": "structured_generation", "prompt": "p",
                "reference": {"city": "Paris"}}
    assert json.loads(flatten_record(analysis)["target"]) == {"city": "Paris"}


def test_download_requires_an_artifact(tmp_path):
    config = ChallengeConfig.model_validate(challenge_dict())
    with pytest.raises(DataError, match="data_artifact"):
        download_split(config, output_dir=tmp_path)


def test_download_accepts_a_tag_override(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _write_full_split_tree(root)
    use_fake_hub(monkeypatch)
    publish_split(output_dir=root, train_repo="me/train", holdout_repo="me/holdout", tag="split-v1")
    fresh = tmp_path / "fresh"
    info = download_split(_artifact_config(), output_dir=fresh, tag="split-v1")
    assert info["artifact"]["tag"] == "split-v1"
