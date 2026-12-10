"""The training boilerplate: standalone files over the published, chat-ready split."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "training" / "train.ipynb"


def _notebook_text() -> str:
    payload = json.loads(NOTEBOOK.read_text())
    assert payload["nbformat"] == 4
    return "\n".join("".join(cell["source"]) for cell in payload["cells"])


def test_notebook_is_valid_and_covers_the_flow():
    joined = _notebook_text()
    for fragment in ("load_dataset", "hackathon-sub1b-train", "split-v2", "train", "export"):
        assert fragment in joined, fragment


def test_notebook_is_standalone():
    assert "from training.train import" not in _notebook_text()
    assert "from training import train" not in _notebook_text()


def test_train_py_is_standalone_and_loads_the_published_tag():
    text = (REPO / "training" / "train.py").read_text()
    assert "from training" not in text
    assert "ButterHost/hackathon-sub1b-train" in text
    assert "split-v2" in text
    assert "build_messages" not in text  # the transformation is baked into the dataset


def test_load_rows_returns_the_published_split(monkeypatch):
    from training import train as module

    calls = {}

    def fake_load_dataset(repo, revision=None, split=None):
        calls.update(repo=repo, revision=revision, split=split)
        return [{"messages": "[{\"role\": \"user\"}]"}]

    monkeypatch.setattr(module, "load_dataset", fake_load_dataset)
    rows = module.load_rows()
    assert calls == {
        "repo": "ButterHost/hackathon-sub1b-train",
        "revision": "split-v2",
        "split": "train",
    }
    assert rows[0]["messages"]


def test_train_is_the_participants_job():
    from training.train import train

    with pytest.raises(NotImplementedError):
        train([])
