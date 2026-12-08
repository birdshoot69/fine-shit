# Data splits

`make data` downloads the same sources the harness evaluates and writes a frozen train/holdout
partition. The split is deterministic: seed `42`, source revisions recorded in
`data/split_manifest.json`. Re-running it on the same revisions produces the same files.

```bash
make data          # download and write the split
make data-verify   # recompute hashes and prove the partitions are disjoint
```

## Distribution

| Partition | Share | Records | LiveBench IF | LiveBench DA | MMLU |
| --- | --- | --- | --- | --- | --- |
| Train | 70% | 315 | 140 | 105 | 70 |
| Holdout | 30% | 135 | 60 | 45 | 30 |
| Total | 100% | 450 | 200 | 150 | 100 |

The ratio is in `configs/splits.yaml`. Change `train_ratio` and rerun `make data` to re-split.
Seventy percent is deliberate: the evaluation pool is small, so a 20% holdout would leave only 90
records, and a 10% holdout only 45. Thirty percent gives the ranking a usable number of items.

## Layout

```text
data/
  train/                                  # public, safe to share
    livebench_instruction_following.jsonl
    livebench_data_analysis.jsonl
    mmlu.jsonl
  holdout/                                # private, gitignored
    livebench_instruction_following.jsonl
    livebench_data_analysis.jsonl
    mmlu.jsonl
    private_holdout.jsonl                 # MMLU holdout in the Suite C verifier format
    livebench_ids.json                    # category -> question_ids
    mmlu_ids.json
    manifest.json
  split_manifest.json                     # counts, hashes, source revisions; no holdout ids
```

Every record carries `"split": "train"` or `"split": "holdout"`. The loader checks that field, so a
file copied into the wrong directory fails instead of silently mixing the partitions.

## Loading

```python
from hackathon_eval.data import load_split

train = load_split("train")                      # all training records
train_mmlu = load_split("train", category="mmlu")
```

`load_split("holdout")` raises unless you pass `allow_holdout=True`. Training code should never need
that flag; only the organizer's scoring code reads the holdout.

Record shapes:

- LiveBench: `id`, `source`, `source_id`, `category`, `task`, `prompt`, `turns`, `task_prompt`,
  `instruction_id_list`, `kwargs`, `reference`. Instruction-following rows have no reference answer;
  data-analysis rows carry the ground truth.
- MMLU: `id`, `source`, `category`, `subject`, `prompt`, `question`, `choices`, `answer`, `response`.
  `response` is the `Answer: X` target for SFT.

## Leak rules

1. **Never train on `data/holdout/`.** The split is the only separation; the files are otherwise the
   same format.
2. **Never commit the holdout.** `data/holdout/` is gitignored. If it was committed once, treat it
   as leaked and regenerate with a new seed or a new source revision.
3. **Do not publish holdout ids.** The public `split_manifest.json` contains counts and hashes, not
   ids. `data/holdout/manifest.json` is private.
4. **Verify before every run.** `make data-verify` fails on a changed file, a wrong `split` label, or
   an id that appears in both partitions.
5. **Honor system, not secrecy.** LiveBench and MMLU are public, so a participant can find the
   holdout items. The split prevents accidents; it cannot prevent deliberate cheating.

## How the harness uses the holdout

When the files exist, the harness scores the holdout partition instead of the full source:

- `benchmarks.livebench.holdout_ids_path` filters the inspect log to the holdout question ids and
  averages only those samples.
- `benchmarks.sanity_mmlu.holdout_ids_path` filters the 100-item MMLU sample to its 30 holdout
  items; retention and format compliance are then measured on those 30.
- `benchmarks.private_holdout.path` points at `data/holdout/private_holdout.jsonl` for the optional
  Suite C. Leave `private_holdout.enabled: false` unless you replace that file with custom prompts;
  the generated file is the same MMLU holdout, so enabling it double-counts MMLU.
- `--smoke-test` cannot select holdout ids for LiveBench, so LiveBench smoke scores use the full
  source. MMLU smoke scores use the first 10 holdout items. Smoke scores are not comparable to full
  runs. Every result records `livebench_scopes` and `retention_scope` so the difference is visible.

If a holdout ids file is absent, the harness falls back to the full source and records the scope as
`full`. The judging machine should have the holdout files; the public repository does not.

## Sharing with Hugging Face

Not required. `make data` is deterministic, so each person can regenerate the same train split.
If you want a Hub dataset, publish `data/train/` as a public dataset and keep `data/holdout/` in a
separate **private** dataset repository. Never put both in one repository.
