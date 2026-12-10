# Data splits

The dataset is a **published artifact**: a frozen train/holdout split on the Hugging Face Hub,
tagged `split-v2`, generated from pinned upstream revisions. Every consumer — participants, the
Colab judge, the web backend — loads the same bytes; nobody regenerates the split and hopes.
`docs/dataset-audit.md` records why: the split logic is deterministic, but the LiveBench sources
rotate, so a locally regenerated split is only stable while upstream is quiet.

| Repository | Access | Contents |
| --- | --- | --- |
| `ButterHost/hackathon-sub1b-train` | public | 315 chat-ready train rows (Parquet with baked `target`/`messages`) + public manifest |
| `ButterHost/hackathon-sub1b-holdout` | private | holdout id lists + private manifest (scoring ground truth comes from upstream; the rows are not published) |

## Distribution

| Partition | Share | Records | LiveBench IF | LiveBench DA | MMLU |
| --- | --- | --- | --- | --- | --- |
| Train | 70% | 315 | 140 | 105 | 70 |
| Holdout | 30% | 135 | 60 | 45 | 30 |
| Total | 100% | 450 | 200 | 150 | 100 |

## Loading

**From the Hub (the normal path):**

```python
from datasets import load_dataset

train = load_dataset("ButterHost/hackathon-sub1b-train", revision="split-v2", split="train")
```

The judge also downloads the full tree (JSONL, id lists, manifest) and verifies it:

```bash
export HF_TOKEN=...   # read access to the private holdout repository
python -m hackathon_eval.data download --config configs/challenge.colab-t4.yaml
```

**Local Parquet** (after `make data`, or `data download --rows`):

```python
from datasets import load_dataset

train = load_dataset("parquet", data_files="data/train.parquet", split="train")
```

**Local JSONL, harness loader:**

```python
from hackathon_eval.data import load_split

train = load_split("train")
train_mmlu = load_split("train", category="mmlu")
```

`load_split("holdout")` raises unless you pass `allow_holdout=True`. Training code should never
need that flag; only the organizer's scoring code reads the holdout.

## Where the split comes from

`make data` (regeneration) is a development fallback, not the source of truth. It pins the
upstream revisions from `benchmarks.livebench.revisions` in the challenge config, so a
regeneration reproduces the published split byte for byte as long as those Hub revisions exist:

```bash
make data          # regenerate locally from the pinned revisions
make data-verify   # recompute hashes and prove the partitions are disjoint
make data-publish TRAIN_REPO=... HOLDOUT_REPO=... TAG=split-v2
                   # verify, upload (train public + holdout private), tag both, round-trip check
```

The public `split_manifest.json` records counts, file hashes and the pinned source revisions but
no holdout ids. The holdout's private manifest (published only to the private repository) adds
the id lists.

## Task types

The data is not one task type. There are three:

| `category` | `task_type` | Input | Target |
| --- | --- | --- | --- |
| `mmlu` | `multiple_choice` | Question plus four choices | `Answer: X` (`response`) |
| `data_analysis` | `structured_generation` | Table or data prompt | JSON, table or mapping (`reference`) |
| `instruction_following` | `constrained_generation` | Instruction plus source text | No gold answer; constraints only |

MMLU is a four-way multiple-choice question with an exact letter match. `data_analysis` asks for
a structured transformation, graded by LiveBench's task-specific deterministic checkers
(`cta`, `tablereformat`, `tablejoin`). `instruction_following` is free-form generation checked
against constraints such as word counts, keywords and formats.

## Record shapes

- LiveBench: `id`, `source`, `source_id`, `category`, `task`, `prompt`, `turns`, `task_prompt`,
  `instruction_id_list`, `kwargs`, `reference`. Instruction-following rows have no reference
  answer; data-analysis rows carry the ground truth.
- MMLU: `id`, `source`, `category`, `subject`, `prompt`, `question`, `choices`, `answer`,
  `response`. `response` is the `Answer: X` target for SFT.

The Parquet schema is flat and stable; `reference`, `kwargs` and `instruction_id_list` are
JSON-encoded strings or lists of strings, and the JSONL records keep them nested. Parquet bytes
depend on the writer toolchain; the JSONL files are the byte-stable verification format.

## Leak rules

1. **Never train on the holdout.** The split is the only separation; the files are otherwise the
   same format.
2. **Never publish the holdout publicly.** The holdout repository is private; `data/holdout/` is
   gitignored; the publish step refuses to upload the holdout anywhere public.
3. **Do not publish holdout ids** anywhere except the private repository.
4. **Verify before every run.** `make data-verify` (or the download path's built-in verify) fails
   on a changed file, a wrong `split` label, or an id that appears in both partitions.
5. **Honor system, not secrecy.** LiveBench and MMLU are public, so a participant can find holdout
   items by patience. The split prevents accidents; it cannot prevent deliberate cheating.

## How the harness uses the holdout

- `benchmarks.livebench.holdout_ids_path` (`data/holdout/livebench_ids.json`) filters the inspect
  log to the holdout question ids; a missing id is a hard error, never a partial score.
- `benchmarks.sanity_mmlu.holdout_ids_path` filters the 100-item MMLU sample to its 30 holdout
  items; retention and format compliance are measured on those 30.
- `benchmarks.private_holdout` points at `data/holdout/private_holdout.jsonl` for the optional
  Suite C; leave it disabled unless you replace that file with custom prompts.
- `--smoke-test` scores the full LiveBench source (`--limit 5`) and the first 10 holdout MMLU
  items. Smoke scores are not comparable to full runs; every result records `livebench_scopes`
  and `retention_scope`.

If the holdout id files are absent, the harness falls back to scoring the full source and records
the scope as `full`. Judged runs always have them: they come from the downloaded artifact.

## Licenses

LiveBench-derived rows: Apache-2.0 (upstream LiveBench). MMLU-derived rows: MIT (upstream
`cais/mmlu`). Verify the upstream terms before redistributing.
