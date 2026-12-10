# Sub-1B LLM Fine-Tuning Hackathon

Evaluation harness for fine-tuned models under 1B parameters. Every submission is served with vLLM,
scored programmatically, and ranked on a single leaderboard. No LLM judge is used anywhere.

## Model

| | |
| --- | --- |
| Accepted base models | `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-0.6B-Base` |
| Baseline anchor | `Qwen/Qwen3-0.6B` (the instruct model; speed, retention and forgetting are measured against it) |
| Parameter limit | strictly under 1B total parameters (base + adapter for a LoRA) |
| Accepted weight formats | merged Hugging Face checkpoint (`config.json` + `*.safetensors`; local uploads also need `tokenizer_config.json` + `tokenizer.json`) or a PEFT LoRA adapter (`adapter_config.json` + `adapter_model*.safetensors`) |
| Not accepted | any other base model, quantized weights, GGUF, ONNX, or a repository that requires `trust_remote_code` |

The accepted fine-tune sources are chosen by the organizer and are not negotiable: every submission
must be a fine-tune of `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-0.6B-Base` (`challenge.allowed_base_models`
in `configs/challenge.yaml`). The baseline anchor stays the untouched instruct model
`Qwen/Qwen3-0.6B`. The harness never executes participant code.

## Datasets

| Suite | Dataset | Total | Scored |
| --- | --- | --- | --- |
| Instruction following | LiveBench `instruction_following` (release `2024-11-25`) | 200 items | 60 |
| Data analysis | LiveBench `data_analysis` (release `2024-11-25`) | 150 items | 45 |
| General retention | `cais/mmlu`, subset `all`, split `test`, seed 42 | 100 items | 30 |
| Private holdout (optional) | Custom organizer JSONL with deterministic verifiers | 20–50 items | 20–50 |

The train/holdout split is a **published frozen artifact** on the Hugging Face Hub
(`ButterHost/hackathon-sub1b-train`, public, and `ButterHost/hackathon-sub1b-holdout`, private,
both tagged `split-v2`; seed 42). Scoring uses the 30% holdout, so the judged set is 60
instruction-following, 45 data-analysis and 30 MMLU items. The judge downloads the artifact and
verifies it; nothing regenerates the split at scoring time. If the holdout files are absent (a
deviation, not the norm), the full source is scored instead (200 / 150 / 100) and the result
records that scope.

The generated `data/holdout/private_holdout.jsonl` is the MMLU holdout in Suite C format. Enabling
Suite C on that file double-counts MMLU, because `R` already scores the same items. Leave Suite C
disabled unless you replace it with a different task set.

## What a participant submits

Two things:

1. **The model** — a merged Hugging Face repo pinned to a commit SHA, a local weights directory inside
   `submissions/<team_id>/`, or a LoRA adapter whose `adapter_config.json` names the challenge base
   model.
2. **`submissions/<team_id>/submission.yaml`** — a small manifest. The directory name is the
   `team_id` used on the leaderboard.

No training script, inference code, Docker image or custom model class is submitted or run.

| Field | Required | Meaning |
| --- | --- | --- |
| `display_name` | yes | Name shown on the leaderboard |
| `technique` | yes | Free-form tag (`sft`, `dpo`, `grpo`, `distill`, ...) |
| `submission_type` | yes | `merged_hf`, `local_weights` or `lora_adapter` |
| `model_source` | yes | HF repo ID, or a path relative to the manifest directory |
| `revision` | for HF repos | Full or short commit SHA; branch names such as `main` are rejected |
| `system_prompt` | no | At most 512 characters; applied to the MMLU and holdout suites only |
| `notes` | no | Short description of the training run |

```yaml
display_name: "Team Alpha"
technique: "grpo-lora"
submission_type: "lora_adapter"
model_source: "alice/qwen3-0.6b-grpo"
revision: "a1b2c3d4e5f6"
system_prompt: null
notes: "SFT for 2 epochs, then 500 GRPO steps."
```

## How evaluation works

1. **Validate.** Schema, path safety, pinned revision, no untrusted code, parameter count and system
   prompt length. This step needs no GPU; a rejected submission is recorded, not evaluated.
2. **Baseline.** The untouched `Qwen/Qwen3-0.6B` is evaluated first on the judging GPU.
3. **Serve.** Each submission is loaded alone with vLLM and exposed under the model name `<team_id>`.
   No two submissions run at the same time.
4. **Query.** The harness sends chat-completion requests and records the raw text plus timing.
5. **Grade.** Every score is computed from recorded outputs by deterministic code.
6. **Rank.** Results are written to `LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.

Fixed decoding settings for every request:

| Setting | Value |
| --- | --- |
| `max_tokens` | 1024 |
| `temperature` | 0.6 |
| `top_p` | 0.95 |
| `seed` | 42 |

The input to the model is always a chat-completion request. MMLU and Suite C use one user message
plus the manifest `system_prompt` when set; LiveBench adds its own fixed system prompt. The output
is plain generated text; token counts and finish reason come back in the API response.

## Task types and suites

| Data `task_type` | Suite | What the model must produce | How it is graded |
| --- | --- | --- | --- |
| `constrained_generation` | A1: LiveBench `instruction_following` | Free-form text satisfying constraints | LiveBench constraint checkers |
| `structured_generation` | A2: LiveBench `data_analysis` | JSON, table, join mapping | Task-specific checkers (`cta`, `tablereformat`, `tablejoin`) |
| `multiple_choice` | B: MMLU | `Answer: X` | Format parser + exact letter match |

Inputs: A1 receives an instruction plus source text; A2 receives a table or data prompt; B receives
the fixed multiple-choice prompt below. Suite C is optional and custom: organizer prompts graded by
`multiple_choice`, `exact_match`, `json_keys` or `regex_and_forbidden`.

The MMLU prompt is fixed:

```text
Answer the following multiple-choice question. End your response with exactly 'Answer: X' where X is A, B, C, or D.

Question: {question}
A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}
```

A response is **format-compliant** only if all three hold:

1. `finish_reason` is `stop` — it was not truncated at `max_tokens`.
2. Opening and closing `<think>` tags are balanced, with no orphaned closing tag.
3. After complete `<think>...</think>` blocks are removed, the visible text matches
   `Answer:\s*([A-D])\b`.

MMLU is scored correct only when the response is format-compliant **and** the extracted letter is
right.

## Metrics

| Metric | What it measures | Weight |
| --- | --- | --- |
| LiveBench average (`B`) | Mean of the two LiveBench category scores; each category counts equally regardless of item count | 0.60 |
| Format compliance (`F`) | Share of the scored MMLU responses that are format-compliant | 0.15 |
| General retention (`R`) | Share of the scored MMLU items answered correctly (held-out MMLU accuracy) | 0.15 |
| Inference efficiency (`E`) | Median tokens/sec relative to the base model, capped at 1.25x | 0.10 |

With Suite C disabled, how the weights add up across the three task types:

| Task | Effective weight | Components |
| --- | --- | --- |
| LiveBench instruction following | 0.30 | half of `B` |
| LiveBench data analysis | 0.30 | half of `B` |
| MMLU | 0.30 | 0.15 accuracy (`R`) + 0.15 format (`F`) |
| Inference efficiency | 0.10 | `E` |

MMLU's 30% is split between answer accuracy and output format. `F` is not independent of `R`: a
non-compliant response cannot be counted correct, so format is both a prerequisite and a scored
component. If you want accuracy to carry the full 30%, set `format_compliance: 0.0` and
`general_retention: 0.30` in `configs/challenge.yaml`; format then acts only as a prerequisite.

Because 70% of MMLU is in the public train split, `R` is held-out MMLU accuracy, not a pure measure
of unseen general knowledge. `FORGETTING_WARNING` still compares it to the base model's held-out
MMLU accuracy.

Composite score (0–100):

```text
E     = min(median_tps / base_median_tps, 1.25) / 1.25
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

If Suite C is enabled, the benchmark weight splits into `0.40·B + 0.20·H`, where `H` is Suite C
accuracy. This is only appropriate when Suite C is a separate task set. With the generated MMLU
holdout, `H` measures the same items as `R` and double-counts MMLU; leave Suite C disabled.

Also recorded per run: `livebench_delta` (`B − base_livebench_avg`), `median_tps`,
`p95_latency_sec`, `mean_completion_tokens`, `peak_vram_mb` and `wall_clock_sec`.

## How the inference score works

The inference score is not a separate benchmark. It is measured from the same MMLU requests that
produce the retention and format scores:

1. Three warm-up requests run first and are discarded, so CUDA graph compilation and cache
   initialization do not pollute the numbers.
2. The scored requests then run one at a time against the served model.
3. For each request the harness records wall-clock time with `perf_counter()` and
   `completion_tokens` from the API response.
4. Per-request speed is `completion_tokens / elapsed_sec`; the reported `median_tps` is the median
   across all scored requests. `p95_latency_sec` is the nearest-rank 95th percentile of the elapsed
   times.
5. The untouched base model is measured the same way in the same session. `run` and `run-all` refuse
   to start if `results/baseline.json` is missing, came from a different GPU, or came from a
   different boot session.
6. Efficiency is `E = min(median_tps / base_median_tps, 1.25) / 1.25`: matching the base model earns
   `0.80`, and being 25% faster or more earns `1.00`.

Only completion tokens are counted, and the MMLU stream is sequential, so the number reflects
single-stream generation speed for this model on this GPU.

## Training starter

`training/` holds a minimal boilerplate in both forms:

- `training/train.py` — load rows, export weights; `train()` is a stub to implement.
- `training/train.ipynb` — the same flow as notebook cells.

It loads the public train split, and `export()` writes a PEFT adapter plus merged full weights under
`training/export/`. Implement `train()` to fine-tune `Qwen/Qwen3-0.6B`. It never reads
`data/holdout/`.

```bash
make setup
make train-setup
python -m hackathon_eval.data download --config configs/challenge.yaml
.venv/bin/python training/train.py
```

See [training/README.md](training/README.md) for the export layout.

## Output

`results/` contains `baseline.json`, `runs/<team_id>/result.json`, raw traces for each suite,
`vllm.log`, and the published `LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.

## Held-out evaluation on Colab

From a clean, pushed checkout:

```bash
bash colab/run_on_colab.sh                 # full holdout evaluation on a T4
bash colab/run_on_colab.sh --smoke-test    # quick wiring run
```

The launcher uses the Colab CLI (`colab run --gpu T4`), clones the current commit on a fresh VM,
prepares and verifies the 70/30 split, runs the full baseline and batch on the holdout side, and
downloads the results archive. See [docs/judging-day.md](docs/judging-day.md).

## Web UI

`make web` serves the submission and leaderboard UI at `http://127.0.0.1:8080`. It writes
`submissions/<team>/submission.yaml`, runs the CPU-only validator, and imports
`results/runs/*/result.json` into the leaderboard. **Evaluation is Colab-only and automatic**: when
validation passes, the backend syncs that submission to a temporary git ref, runs the full T4
baseline + submission pipeline, and displays the result directly on the leaderboard. Click a queue
row to see its live stage and log, including per-example progress. The local server never runs vLLM.
See [web/README.md](web/README.md).
