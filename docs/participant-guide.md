# Participant guide

You are submitting a fine-tuned model to the Sub-1B LLM Fine-Tuning Hackathon. The harness does not
train anything, and it never runs your code: it reads your manifest, checks the model it points at,
serves that model with vLLM on the judging GPU, and scores what the model answers.

## 1. Train your model elsewhere

You can fine-tune `Qwen/Qwen3-0.6B` (the instruct model) or `Qwen/Qwen3-0.6B-Base` (the pre-trained
base model); both are listed in `challenge.allowed_base_models` in `configs/challenge.yaml`, and no
other source is accepted. The baseline anchor is the untouched instruct model `Qwen/Qwen3-0.6B`: your
speed, retention and forgetting flags are measured against it whichever base you pick. The hard rule
is the parameter ceiling: **strictly under 1,000,000,000 parameters in total**, counted as the base
model plus your adapter if you submit a LoRA. Merged checkpoints are counted exactly; LoRA submissions
are counted as base + adapter.

Any training method is allowed — SFT, DPO, GRPO, distillation, a mixture. `technique` is a free-form
string that appears on the leaderboard for transparency, and nothing validates it.

## 2. Use the shared data split

The training data is a **published, frozen artifact** on the Hugging Face Hub — not something every
machine regenerates. Load it by tag so you train on exactly the rows the judge scores against. The Parquet is
chat-ready: the `messages` column is the JSON-encoded user/assistant pair (empty for
instruction-following rows, which publish constraints only), so no local transformation is needed:

```python
import json
from datasets import load_dataset

train = load_dataset("ButterHost/hackathon-sub1b-train", revision="split-v2", split="train")
sft_rows = [json.loads(m) for m in train["messages"] if m]
```

| Partition | Share | Records | Where |
| --- | --- | --- | --- |
| Train | 70% | 315 | `ButterHost/hackathon-sub1b-train` — public, safe to train on |
| Holdout | 30% | 135 | `ButterHost/hackathon-sub1b-holdout` — private, never train on it |

To work from a local checkout instead of the Hub (the judge does exactly this, and it lands the
same bytes):

```bash
export HF_TOKEN=...   # only needed for the holdout side
python -m hackathon_eval.data download --config configs/challenge.colab-t4.yaml
```

which fills `data/` and verifies it: `data/train/` JSONL, `data/train.parquet`, and the public
manifest. Split your own train/validation set out of the train partition. The organizer holds the
holdout back and scores the ranking on it. Every record carries `"split": "train"` or
`"split": "holdout"`, and verification fails if an id appears in both partitions or a file changed
against the published manifest. Do not commit or redistribute the holdout.

The flat Parquet schema is what Hugging Face loads fastest; `reference`, `kwargs` and
`instruction_id_list` are JSON-encoded strings:

```python
from datasets import load_dataset
train = load_dataset("parquet", data_files="data/train.parquet", split="train")
```

The data has three task types, not two. `mmlu` is four-way multiple choice; `data_analysis` is
structured generation graded by task-specific checkers; `instruction_following` is constrained
free-form generation with no gold answer. The `task_type` column names them.

## 3. Choose how to publish the model

There are three submission types. In every case you put one `submission.yaml` in
`submissions/<your_team_name>/`; that directory name is the team identifier used on the leaderboard
and in the result paths.

### `merged_hf` — a merged model on the Hugging Face Hub

```yaml
display_name: "Team Your Name"
technique: "sft"
submission_type: "merged_hf"
model_source: "your-hf-user/qwen3-0.6b-sft"
revision: "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
system_prompt: null
notes: "SFT on 12k examples, 2 epochs."
```

`revision` must be a **commit SHA**, 7 to 40 lowercase hex characters. `main`, a tag that moves, or an
empty field is rejected with `REVISION_NOT_PINNED` — the rule exists so what you submitted on the
deadline is what gets judged. The repository must publish safetensors weights and, for the parameter
audit, the Hub's published safetensors metadata; a repository that publishes none is rejected as
`PARAMETER_COUNT_UNKNOWN`.

### `local_weights` — a checkpoint directory inside your submission

```yaml
display_name: "Team Your Name"
technique: "grpo"
submission_type: "local_weights"
model_source: "weights"
revision: null
system_prompt: null
notes: "Merged GRPO checkpoint, half precision."
```

`model_source` is a path relative to the submission directory, and it must stay inside it: `..`, an
absolute path or a symlink that resolves elsewhere is refused. The directory must contain `config.json`,
`tokenizer_config.json`, `tokenizer.json` and one or more `*.safetensors` files; vLLM serves the
directory directly, so a checkpoint without tokenizer files fails at evaluation even though the
structural checks pass. `submissions/team_example/` is this shape, with the weights deliberately
absent.

### `lora_adapter` — an adapter against the challenge base model

```yaml
display_name: "Team Your Name"
technique: "sft-lora"
submission_type: "lora_adapter"
model_source: "your-hf-user/qwen3-0.6b-lora"
revision: "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
system_prompt: null
notes: "LoRA r=16 on all linear layers."
```

The adapter's `adapter_config.json` must have `base_model_name_or_path` pointing at
`Qwen/Qwen3-0.6B` or `Qwen/Qwen3-0.6B-Base`, otherwise the submission is rejected with
`BASE_MODEL_MISMATCH`; the adapter directory needs `adapter_model*.safetensors`. The harness serves
the base your adapter names. A local adapter directory works the same way with
`model_source: "adapter"` and `revision: null`.

### About `system_prompt`

Optional, at most 512 characters. It is prepended for the MMLU retention suite and the private holdout
only — benchmark prompts belong to the task, so nothing you set there reaches LiveBench. An empty or
null value means the default empty system prompt.

## 4. What the harness checks before it runs anything

`hackathon-eval validate <path>` runs all five checks without a GPU. Each failure carries a
machine-readable reason:

| Check | Reason | What it means |
| --- | --- | --- |
| `schema_and_path` | `SCHEMA_INVALID` | A field is missing, has the wrong type, or an unknown field is present |
| | `MODEL_PATH_NOT_FOUND` | A `local_weights` directory does not exist where `model_source` says |
| | `PATH_TRAVERSAL` / `PATH_ABSOLUTE` / `PATH_OUTSIDE_SUBMISSION_DIR` | `model_source` escapes the submission directory |
| | `REVISION_NOT_PINNED` | A Hub source has no commit SHA in `revision` |
| | `CONFIG_MISSING` / `CONFIG_UNREADABLE` | The model directory has no readable `config.json` |
| | `MISSING_SAFETENSORS` | No `*.safetensors` weights were found |
| | `REMOTE_FETCH_FAILED` | The Hub could not be reached, or the repo or revision does not exist |
| `untrusted_code` | `AUTO_MAP_PRESENT` | `config.json` declares `auto_map`, which would execute participant code |
| | `TRUST_REMOTE_CODE_REQUIRED` | `config.json` sets `trust_remote_code: true` |
| | `QUANTIZED_WEIGHTS` | `config.json` declares `quantization_config`; only full-precision safetensors are accepted |
| | `MODEL_FAMILY_MISMATCH` | A merged checkpoint's `model_type` or `architectures` is not the fixed qwen3 family |
| `parameter_count` | `PARAMETER_LIMIT_EXCEEDED` | Base + adapter is 1B parameters or more |
| | `PARAMETER_COUNT_UNKNOWN` | The weights publish no safetensors metadata to audit |
| | `BASE_MODEL_MISMATCH` | A merged checkpoint declares another model family, or a LoRA adapter was trained against something other than the models in `challenge.allowed_base_models` |
| | `MISSING_ADAPTER_CONFIG` / `MISSING_ADAPTER_WEIGHTS` | The LoRA submission is missing `adapter_config.json` or `adapter_model*.safetensors` |
| | `SAFETENSORS_UNREADABLE` | A safetensors header could not be parsed |
| `system_prompt` | `SYSTEM_PROMPT_TOO_LONG` | The system prompt exceeds 512 characters |
| `fingerprint` | — | SHA-256 over the manifest, `config.json` and every tensor name and size; recorded, never a rejection |

The fingerprint is what makes a result auditable: it is written into `result.json` beside the score, so a
leaderboard entry can be tied to exactly the manifest and weights that produced it.

## 5. Test yourself before the deadline

Two levels, in increasing cost.

### Level 1 — no GPU, seconds

```bash
hackathon-eval validate submissions/team_yourname/submission.yaml
```

This catches every schema and anti-cheat rejection above. It exits 0 and prints
`team_yourname: validation passed (sha256:…)`, or exits non-zero and prints the failing check and reason:

```console
$ hackathon-eval validate submissions/team_example/submission.yaml
team_example: validation FAILED
  schema_and_path: MODEL_PATH_NOT_FOUND - model_source 'weights' is not a directory under …/submissions/team_example
wrote results/runs/team_example/result.json
```

A rejected submission still writes a `FAILED_VALIDATION` record, so the failure is auditable.

### Level 2 — a free T4, about fifteen minutes

Run the smoke test on the same kind of card the judges use. In one Colab session:

```bash
bash colab/setup_colab.sh
bash colab/run_eval.sh baseline --smoke-test
bash colab/run_eval.sh run team_yourname --smoke-test
```

The two commands **must share a session**. The efficiency term divides your model's tokens/sec by the
base model's tokens/sec *measured on the same card*, and `run` refuses to start if `results/baseline.json`
is missing, names a different GPU, or comes from a different session (a different
`/proc/sys/kernel/random/boot_id`). A baseline from someone else's machine is worse than no baseline.

A smoke run is 5 LiveBench items per category and 10 MMLU items, so it exercises the whole pipeline —
validation, server start, both main suites (LiveBench and MMLU), scoring — in a couple of minutes per model.

## 6. What the run measures

| Term | Source | Detail |
| --- | --- | --- |
| `livebench_avg` | LiveBench via the `inspect` CLI | 60 `instruction_following` + 45 `data_analysis` holdout items when `data/holdout/` is present; 200 + 150 otherwise |
| `format_compliance` | The MMLU suite's answers | Balanced `<think>`/`</think>` tags and a final answer the parser can read |
| `retention_accuracy` | MMLU `cais/mmlu` (seed 42) | 30 holdout items when `data/holdout/` is present; the 100-item sample otherwise |
| `median_tps` | The MMLU suite's timed requests | Tokens/sec, compared to the base model on the same GPU |
| `peak_vram_mb`, `wall_clock_sec` | vLLM and the runner | Recorded per run for audit, not scored |

Effective weights across the three task types: LiveBench instruction following 30%, LiveBench data
analysis 30%, MMLU 30% (15% accuracy + 15% format), efficiency 10%. MMLU accuracy is therefore 15%,
not a full third; the other 15% rewards the `Answer: X` format. If you want accuracy to carry the
full 30%, change `format_compliance` to 0.0 and `general_retention` to 0.30 in
`configs/challenge.yaml`. `format_compliance` is also a prerequisite for `retention_accuracy`: a
non-compliant answer is never counted correct. Because 70% of MMLU is in the public train split,
`retention_accuracy` is held-out MMLU accuracy, not a pure measure of unseen general knowledge.

Suite C (`private_holdout`) adds a 20% term only when it is a **separate** holdout task set. The
generated `data/holdout/private_holdout.jsonl` is the MMLU holdout, so enabling Suite C on it
double-counts MMLU. Leave it disabled unless you replace that file with custom items.

When `data/holdout/` is present, the LiveBench and MMLU terms are computed on the 30% holdout
partition; `result.json` records `livebench_scopes` and `retention_scope` so a score can be traced to
the data it was measured on. Without the holdout files, the harness scores the full source. A
`--smoke-test` run uses the full LiveBench source (inspect cannot select holdout ids with `--limit`)
and the first 10 MMLU holdout items, so smoke numbers are not comparable to full runs.

Every run writes to `results/runs/<team_id>/`: `result.json` (metrics, weights, fingerprint),
`sanity_traces.jsonl` (one line per MMLU item — the prompt, what your model actually emitted, whether
its tags were balanced, whether the answer parsed, latency and tokens/sec), `vllm.log`, and
`inspect_logs/<category>/` for LiveBench. When a score surprises you, `sanity_traces.jsonl` is the file
to read.

## 7. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `MODEL_PATH_NOT_FOUND` | `model_source` is a path that does not exist under your submission directory. Check it is relative and the directory is committed. |
| `REVISION_NOT_PINNED` | `revision` is `main`, a tag, or blank. Replace it with the commit SHA (`git rev-parse HEAD` in your model repo, or the commit hash on the Hub's file page). |
| `PARAMETER_LIMIT_EXCEEDED` | Base + adapter reached 1B. A 0.6B base plus a large LoRA can cross the line; shrink the rank or the trained modules. |
| `AUTO_MAP_PRESENT` / `TRUST_REMOTE_CODE_REQUIRED` | The checkpoint needs custom code. Re-export it as plain weights — the harness will not execute participant code. |
| `SERVER_STARTUP_ERROR` | vLLM did not become ready within `startup_timeout_sec` (180 s). Usually out-of-memory or an unsupported dtype: on a T4 use `configs/challenge.colab-t4.yaml`. |
| `EVAL_TIMEOUT` | A LiveBench category hit its 3600 s bound. Usually a server that stopped answering; check `vllm.log`. |
| `FORGETTING_WARNING` | Not a failure — a flag. Your held-out MMLU accuracy fell below 50% of the base model's, so the model lost general ability while gaining its task skill. |

More detail on any of this is in `SPEC.md`, and the readings this harness took where the spec left room
are in [implementation-notes.md](implementation-notes.md).
