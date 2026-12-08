# Training boilerplate

A small, readable starting point for fine-tuning `Qwen/Qwen3-0.6B` on the hackathon data.

Two files:

- `train.py` — CLI and reusable functions.
- `train.ipynb` — the same flow as notebook cells.

It loads the **public train split**, makes a personal 90/10 train/validation split, trains with LoRA
or full weights, evaluates on the personal validation split, and exports either format.

It never reads `data/holdout/`. That partition is for the organizer's ranking run.

## Install

```bash
make setup           # harness + data tooling
make train-setup     # torch, transformers, peft, accelerate
make data            # write data/train.parquet and the holdout
```

`make train-setup` runs `uv pip install -e ".[train]"`. On Colab, install the same packages with
`pip install datasets transformers peft accelerate`; torch is already present.

## Run

```bash
# LoRA, export both the adapter and a merged full checkpoint
.venv/bin/python training/train.py --mode lora --export both

# Full fine-tune, export full weights
.venv/bin/python training/train.py --mode full --export full
```

Useful flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--data` | `data/train.parquet` | Local Parquet or JSONL root |
| `--hf-dataset` | — | Load a Hugging Face dataset instead |
| `--categories` | `mmlu,data_analysis` | Comma-separated `category` values |
| `--val-fraction` | `0.10` | Personal validation share |
| `--seed` | `42` | Personal split seed |
| `--mode` | `lora` | `lora` or `full` |
| `--export` | `both` | `lora`, `full`, or `both` |
| `--epochs`, `--batch-size`, `--grad-accum`, `--lr` | `1`, `1`, `8`, auto | Training knobs |
| `--max-length` | `2048` | Token truncation limit |
| `--eval-samples` | `50` | MMLU generations to check |
| `--display-name`, `--technique`, `--notes` | template values | Written into the manifests |

`instruction_following` is skipped by default because it has prompts and constraints but no gold
response. Add it with `--categories instruction_following,mmlu,data_analysis` only if you have your
own targets or an RL setup; the script reports how many rows it skipped.

## What gets exported

```text
training/export/
  lora/                    # adapter_config.json + adapter_model.safetensors + tokenizer
  full/                    # config.json + model.safetensors + tokenizer
  submission_lora.yaml     # submission_type: lora_adapter, model_source: lora
  submission_full.yaml     # submission_type: local_weights, model_source: full
```

Both directories are in the format the validator accepts. The manifests are templates; edit
`display_name`, `technique` and `notes` before submitting.

## Submit

LoRA:

```bash
mkdir -p submissions/team_you
cp -r training/export/lora submissions/team_you/lora
cp training/export/submission_lora.yaml submissions/team_you/submission.yaml
hackathon-eval validate submissions/team_you/submission.yaml
```

Full weights:

```bash
mkdir -p submissions/team_you
cp -r training/export/full submissions/team_you/full
cp training/export/submission_full.yaml submissions/team_you/submission.yaml
hackathon-eval validate submissions/team_you/submission.yaml
```

Pick one format per submission; do not put both manifests in the same directory.

Official evaluation:

```bash
hackathon-eval baseline --smoke-test
hackathon-eval run team_you --smoke-test
```

Then, on the judging GPU and the same session:

```bash
hackathon-eval baseline --force
hackathon-eval run-all --continue-on-error
hackathon-eval leaderboard --output-dir results/
```

## Notebook

Open `training/train.ipynb` and run the cells in order. It imports the functions from `train.py`, so
the CLI and notebook share one implementation.

## Caveats

- **LoRA is the safe default.** Full fine-tuning of 0.6B on a 16 GB T4 can run out of memory. Use
  LoRA first; switch to `--mode full` only on a larger card.
- **Your validation split is not the ranking set.** The official score uses `data/holdout/` with the
  same baseline session. Do not tune on the organizer holdout.
- **`instruction_following` has no gold answer.** The training split contains prompts and constraints;
  supervised SFT needs a target. Use a teacher model, rejection sampling, or an RL/GRPO setup.
- **MMLU is in the train split.** `retention_accuracy` on the official run is held-out MMLU accuracy,
  not a pure unseen-general-knowledge probe.
- **The script does not submit anything.** It writes files under `training/export/`; copy them into
  `submissions/<team>/` as shown above.
