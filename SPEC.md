# Hackathon Evaluation & Scoring Harness — Specification

> **Contamination reality check:** Public LiveBench datasets on Hugging Face (`huggingface.co/datasets/livebench/`) hold questions uploaded through April 7, 2025 (reflecting the `2024-11-25` public release), while newer releases remain held back from public Hugging Face mirrors. Querying `instruction_following` (200 items) and `data_analysis` (150 items) at post-April 2025 dates still runs cleanly, but it evaluates those active `2024-11-25` rows. The accepted fine-tune sources are fixed to `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-0.6B-Base` (`challenge.allowed_base_models`); the baseline anchor stays the untouched instruct model `Qwen/Qwen3-0.6B` (`challenge.base_model`). The generated 70/30 train/holdout split and the optional **Private Holdout Suite** hook are the contamination mitigations.

## 1. Objective & Scope

Build a deterministic, reproducible, CLI-driven evaluation and leaderboard harness (`hackathon-eval`) for a technique-agnostic **Sub-1B LLM Fine-Tuning Hackathon**.

The system must accept participant model submissions (merged Hugging Face weights, local checkpoints, or LoRA adapters), validate them against strict anti-cheat rules, orchestrate isolated `vLLM` inference servers one submission at a time, execute automated evaluation suites, compute a weighted composite score, and publish an auditable leaderboard (`LEADERBOARD.md`, `leaderboard.csv`, and per-team JSON reports).

### Non-Goals

* Do not build training or fine-tuning scripts.
* Do not use LLM-as-a-judge evaluators (all scoring must be 100% programmatic and deterministic).
* Do not execute untrusted participant code (`trust_remote_code=False` everywhere).

## 2. Repository Layout

```text
fine-shit/
├── pyproject.toml                   # Python 3.11 pinned (required by inspect_evals/livebench)
├── Makefile                         # setup / test / lint / demo / data / web entrypoints
├── configs/
│   ├── challenge.yaml               # Single source of truth for rules, base model, weights, limits
│   ├── challenge.colab-t4.yaml      # T4 profile: dtype float16, gpu_memory_utilization 0.90
│   └── splits.yaml                  # Seed and train ratio for the 70/30 train/holdout split
├── data/                            # Downloaded or regenerated split; only data/README.md is tracked
│   └── holdout/                     # Private holdout ids and private_holdout.jsonl (gitignored)
├── submissions/
│   ├── _template/
│   │   └── submission.yaml          # Copyable template for participants
│   └── team_example/
│       └── submission.yaml
├── src/
│   └── hackathon_eval/
│       ├── __init__.py
│       ├── cli.py                   # Typer CLI entrypoint (the five commands of §6.1)
│       ├── config.py                # Pydantic models for challenge.yaml & submission.yaml
│       ├── data.py                  # Frozen train/holdout split: download/publish/verify the Hub artifact
│       ├── validator.py             # Anti-cheat: param count < 1B, base model match, SHA-256 fingerprint
│       ├── vllm_manager.py          # Subprocess lifecycle, health check, VRAM monitor, teardown
│       ├── runners/
│       │   ├── livebench_runner.py  # inspect_evals/livebench wrapper + log parser
│       │   ├── sanity_runner.py     # Fixed 100-item MMLU + format compliance + TPS benchmark
│       │   └── holdout_runner.py    # Optional private verifiable JSONL runner
│       ├── scoring.py               # Composite score math, normalization, tie-breakers
│       ├── leaderboard.py           # Generates LEADERBOARD.md, leaderboard.csv, summary.json
│       ├── mockserver.py            # Local OpenAI-compatible mock model server
│       └── demo.py                  # GPU-free end-to-end mocked pipeline (`make demo`)
├── results/                         # Generated artifacts (runs/ gitignored; baseline and leaderboard stay)
│   ├── baseline.json
│   └── runs/<team_id>/
│       ├── result.json
│       ├── inspect_logs/
│       ├── sanity_traces.jsonl
│       └── vllm.log
├── web/                             # Submission and leaderboard UI plus backend (`make web`)
├── colab/                           # Colab launcher, remote evaluator, and in-VM scripts
├── tools/
│   └── load_split.py                # Standard-library JSONL loader
├── training/                        # Training starter: train.py, train.ipynb, README
└── tests/                           # Hermetic suite: no GPU, no network, no model download
```

## 3. Configuration & Submission Contracts

### 3.1 Challenge Config (`configs/challenge.yaml`)

```yaml
challenge:
  name: "Sub-1B LLM Fine-Tuning Hackathon"
  base_model: "Qwen/Qwen3-0.6B"          # Baseline anchor: the untouched instruct model
  allowed_base_models:                   # A submission may be a fine-tune of any of these
    - "Qwen/Qwen3-0.6B"                  #   the instruct model, which is also the baseline anchor
    - "Qwen/Qwen3-0.6B-Base"             #   the pre-trained base model
  base_model_type: "qwen3"
  base_architectures: ["Qwen3ForCausalLM"]
  max_parameters: 1000000000             # Hard ceiling: strictly under 1B total parameters
  allow_trust_remote_code: false         # Security invariant; never enable

vllm:
  host: "127.0.0.1"
  port: 8000
  max_model_len: 8192
  gpu_memory_utilization: 0.85
  dtype: "bfloat16"
  startup_timeout_sec: 180
  request_timeout_sec: 120
  # Keep reasoning tags raw in completion text so format compliance can audit unclosed tags
  enable_reasoning_parser: false

decoding:
  max_tokens: 1024
  temperature: 0.6
  top_p: 0.95
  seed: 42

benchmarks:
  livebench:
    enabled: true
    release_date: "2024-11-25"           # Public HF release with full IF (200) + DA (150) active sets
    categories:
      - "instruction_following"
      - "data_analysis"
    max_connections: 16
    holdout_ids_path: "data/holdout/livebench_ids.json"
  sanity_mmlu:
    dataset: "cais/mmlu"
    subset: "all"
    split: "test"
    revision: "c30699e8356da336a370243923dbaf21066bb9fe"
    sample_size: 100
    seed: 42
    warmup_requests: 3
    holdout_ids_path: "data/holdout/mmlu_ids.json"
  private_holdout:
    enabled: false
    path: "data/holdout/private_holdout.jsonl"

scoring:
  weights:
    livebench: 0.60
    format_compliance: 0.15
    general_retention: 0.15
    inference_efficiency: 0.10
  # If private_holdout.enabled is true, split the 0.60 benchmark weight: 0.40 livebench + 0.20 holdout
  private_holdout_weight: 0.20
  efficiency_cap_ratio: 1.25             # Caps speed credit at 1.25x base model median TPS
  retention_catastrophic_floor: 0.50     # Flag warning if retention drops below 50% of base model
```

`holdout_ids_path` is optional. When the file exists, the harness scores that partition; the
train/holdout split is generated by `make data` (see `data/README.md`) and is not part of the
challenge rules. A missing file falls back to the full source.

### 3.2 Participant Submission Manifest (`submissions/<team_name>/submission.yaml`)

Participants submit **only** a manifest (plus local weights/adapter or a pinned Hugging Face commit revision).
The submission directory name identifies the team; the manifest does not declare it.

```yaml
display_name: "Team Alpha"
technique: "grpo-lora"                   # Free-form tag for leaderboard transparency (sft, dpo, grpo, distill)
submission_type: "lora_adapter"          # Enum: "merged_hf" | "local_weights" | "lora_adapter"
model_source: "alice/qwen3-0.6b-grpo"    # HF repo ID or relative path under the submission directory
revision: "a1b2c3d4e5f6"                 # Required commit SHA for HF repos (prevents post-deadline edits)
system_prompt: null                      # Optional <= 512 chars; null uses default empty system prompt
notes: "Trained 2 epochs SFT + 500 steps GRPO on synthetic constraint data."
```

## 4. Module Specifications

### 4.1 Pre-Flight Validator (`validator.py`)

Before spinning up `vLLM`, every submission must pass all checks. Any failure writes a `FAILED_VALIDATION` result JSON with exact reasons and skips inference without crashing the batch run.

1. **Schema & Path Safety:** Validate via Pydantic. Reject path traversal (`..`) for local weights and enforce `revision` (pinned git commit hash, not `"main"`) for Hugging Face repos.
2. **Fixed Model, No Untrusted Code:** Inspect `config.json` and fail if `auto_map` exists or requires `trust_remote_code=True`; fail if `quantization_config` is present (full-precision safetensors only); fail if `model_type` or `architectures` do not match `challenge.base_model_type` / `challenge.base_architectures`.
3. **Parameter Count Audit (Anti-Cheat):**
* For `merged_hf` / `local_weights`: Read tensor shapes directly from `*.safetensors` headers (using `safetensors.safe_open(..., framework="pt")` metadata without loading full weights into GPU RAM) and sum total parameter count. Reject if `total_params >= challenge.max_parameters`.
* For `lora_adapter`: Parse `adapter_config.json`, verify `base_model_name_or_path` names one of `challenge.allowed_base_models`, verify adapter weights exist, and verify `base_params + adapter_params < challenge.max_parameters` using the parameter count of the base the adapter names.

4. **System Prompt Cap:** If `system_prompt` is provided, enforce length at or below 512 characters so participants cannot stuff benchmark answers or giant few-shot guides into the prompt.
5. **Immutable Fingerprint:** Compute a deterministic SHA-256 digest over `submission.yaml` + `config.json` (or `adapter_config.json`) + sorted safetensors filenames and sizes, and store it in `result.json`.

### 4.2 vLLM Server Orchestrator (`vllm_manager.py`)

Manages clean, sequential GPU execution for each submission:

* **Launch Command:**
* Merged/Local: `vllm serve <resolved_path> --host 127.0.0.1 --port 8000 --served-model-name <team_id> --max-model-len 8192 --gpu-memory-utilization 0.85 --dtype bfloat16`
* LoRA Adapter: `vllm serve <adapter's named base> --enable-lora --lora-modules <team_id>=<adapter_path> --max-lora-rank 128 ...`

* **Readiness Probe:** Poll `GET /health` and `GET /v1/models` every 2 seconds until `<team_id>` appears in the served model list or `startup_timeout_sec` expires.
* **Logs:** Redirect `stdout` and `stderr` to `results/runs/<team_id>/vllm.log`.
* **Peak VRAM Telemetry:** Run a lightweight background thread polling `pynvml` (fallback to `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`) every 0.5 seconds during evaluation; record `peak_vram_mb`.
* **Guaranteed Teardown:** Implement as a Python context manager (`with VLLMServer(...) as srv:`). On exit or exception, send `SIGTERM`, wait 15 seconds, escalate to `SIGKILL` if alive, and verify the port is closed before returning.

### 4.3 Suite A — LiveBench Runner (`runners/livebench_runner.py`)

* **Dependency Constraint:** Pin the project to **Python 3.11** because upstream `inspect_evals/livebench` uses a Python 3.11-compatible LiveBench fork and breaks on newer Python versions.
* **Execution:** Run `inspect eval inspect_evals/livebench` with environment variables `VLLM_BASE_URL=http://127.0.0.1:8000/v1` and `VLLM_API_KEY=inspectai`:
```bash
inspect eval inspect_evals/livebench \
  --model vllm/<team_id> \
  --max-tokens 1024 \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-connections 16 \
  --log-dir results/runs/<team_id>/inspect_logs/<category> \
  -T livebench_release_date=2024-11-25 \
  -T category=<category>
```

* **Smoke Test Flag:** When `--smoke-test` is passed, append `--limit 5` to verify pipeline wiring in under 2 minutes.
* **Log Extraction:** Use `inspect_ai.log.read_eval_log()` on the generated `.eval` / `.json` log file rather than brittle regex/dict indexing. Extract category mean score and sample count.
* **Aggregation:** Compute `livebench_avg` as the unweighted arithmetic mean across configured categories (`instruction_following`, `data_analysis`).
* **Holdout filter:** When `benchmarks.livebench.holdout_ids_path` names a category -> question_id mapping, average only the per-sample scores whose id is in the mapping. A missing sample is a category error, never a partial score.

### 4.4 Suite B — Retention, Format Compliance & Speed (`runners/sanity_runner.py`)

Uses the official `openai` Python client pointed at `vLLM` (`base_url="http://127.0.0.1:8000/v1"`).

* **Dataset:** `load_dataset("cais/mmlu", "all", split="test").shuffle(seed=42).select(range(100))` (or 10 items in `--smoke-test` mode).
* **Holdout filter:** When `benchmarks.sanity_mmlu.holdout_ids_path` names a list of ids, score only the selected items. The filter is applied to the 100-item sample before the smoke limit; a smoke run uses the first 10 holdout items.
* **Prompt Template (Locked):**
```text
Answer the following multiple-choice question. End your response with exactly 'Answer: X' where X is A, B, C, or D.

Question: {question}
A. {choice_0}
B. {choice_1}
C. {choice_2}
D. {choice_3}
```

* **Warm-Up Phase:** Send `warmup_requests` (default 3) dummy prompts before starting the benchmark loop and discard their timings so CUDA graph compilation and KV cache initialization do not distort latency or tokens/sec.
* **Per-Sample Telemetry & Strict Format Parser:**
For every sample, measure wall-clock elapsed seconds (`time.perf_counter()`), completion token count from `resp.usage.completion_tokens`, and write full raw output to `results/runs/<team_id>/sanity_traces.jsonl`.
A response is **format-compliant** if and only if all three conditions hold:
1. `finish_reason == "stop"` (no truncation at `max_tokens` due to runaway looping).
2. Balanced reasoning tags: count of opening `<think>` equals count of closing `</think>` (and zero orphaned closing tags).
3. After removing any complete `<think>...</think>` blocks, the remaining visible answer matches regex `r"Answer:\s*([A-D])\b"` (take the final match if multiple exist).

* **Accuracy:** Count a sample as correct only if it is format-compliant AND the extracted letter matches ground truth.
* **Speed Metrics:** Compute `median_tps` (median of `completion_tokens / elapsed_sec` across the scored MMLU items: 100 by default, or the holdout subset when configured), `p95_latency_sec`, and `mean_completion_tokens`.

### 4.5 Suite C (Optional) — Private Holdout Runner (`runners/holdout_runner.py`)

Activated when `benchmarks.private_holdout.enabled: true`. Reads organizer-maintained JSONL lines with deterministic verifiers:

```json
{"id": "ph_001", "prompt": "Return a JSON object with keys 'city' and 'count'...", "verifier": "json_keys", "expected": ["city", "count"]}
{"id": "ph_002", "prompt": "List exactly 4 fruits as bullet points without using the letter 'e'.", "verifier": "regex_and_forbidden", "expected": {"min_bullets": 4, "max_bullets": 4, "forbidden_chars": ["e", "E"]}}
```

Implement at least three deterministic verifiers (`exact_match`, `json_keys`, `regex_and_forbidden`) so organizers can drop in 20–50 unseen test prompts on judging day.

## 5. Exact Scoring Formula & Leaderboard Rules (`scoring.py`)

Run the untouched baseline anchor first (`hackathon-eval baseline`) to produce `results/baseline.json`, which locks `base_livebench_avg`, `base_retention_acc`, and `base_median_tps` on the exact judging hardware. The anchor is always the instruct model `challenge.base_model`, whichever accepted base a submission fine-tuned; efficiency and the forgetting flag compare every submission against that single anchor.

### Composite Score (0–100 Scale)

Let:

* $B = \text{livebench\_avg} \in [0, 1]$ (if Private Holdout is enabled, replace $0.60 \cdot B$ with $0.40 \cdot B + 0.20 \cdot H$)
* $F = \text{format\_compliance\_rate} \in [0, 1]$
* $R = \text{retention\_accuracy} \in [0, 1]$
* $E = \min\left(\frac{\text{median\_tps}}{\text{base\_median\_tps}}, \, 1.25\right) \div 1.25 \in [0, 1]$ (normalizing speed against the base model on the same GPU makes efficiency hardware-agnostic; matching base speed earns `0.80`, beating base by 25% earns `1.00`)

$$\text{Composite Score} = 100 \times (0.60 \cdot B + 0.15 \cdot F + 0.15 \cdot R + 0.10 \cdot E)$$

$B$ is the unweighted mean of the two LiveBench category scores: each category counts equally, not in
proportion to its item count. The effective weights across the three task types are:

| Task | Effective weight | Components |
| --- | --- | --- |
| LiveBench instruction following | 0.30 | half of $B$ |
| LiveBench data analysis | 0.30 | half of $B$ |
| MMLU | 0.30 | $0.15 \cdot R$ (accuracy) + $0.15 \cdot F$ (format) |
| Inference efficiency | 0.10 | $E$ |

$R$ is MMLU accuracy on the evaluated MMLU partition. With the generated 70/30 split it is held-out
MMLU accuracy, so it is a retention/forgetting guard rather than a pure measure of unseen general
knowledge. $F$ is a prerequisite for $R$: a non-compliant response is never counted correct, but it
still lowers $F$.

The optional $H$ term is appropriate only when the private holdout is a **separate** task set. The
generated `data/holdout/private_holdout.jsonl` is the MMLU holdout, so enabling Suite C on it
double-counts MMLU ($R$ and $H$ measure the same items). Leave Suite C disabled unless the organizer
supplies custom holdout items.

### Reported Columns & Diagnostic Flags

* Always compute and display `livebench_delta = B - base_livebench_avg` alongside `livebench_avg`.
* Add a non-fatal flag `FORGETTING_WARNING` if $R < 0.50 \times \text{base\_retention\_acc}$.
* Status enum per team: `SUCCESS`, `FAILED_VALIDATION`, `SERVER_STARTUP_ERROR`, `EVAL_TIMEOUT`, `RUNTIME_ERROR`. Non-`SUCCESS` entries appear in a separate **Failed / Disqualified** table at the bottom of `LEADERBOARD.md` with their error summary.

### Tie-Breaking Order

1. Higher `composite_score` (rounded to 2 decimal places)
2. Higher `livebench_avg`
3. Higher `retention_accuracy`
4. Higher `median_tps`

## 6. CLI Specification & Runbooks

### 6.1 Required CLI Commands (`hackathon-eval`)

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `hackathon-eval validate <path>` | Runs anti-cheat & schema validation without GPU | `--config configs/challenge.yaml` |
| `hackathon-eval baseline` | Evaluates the untouched base model and writes `results/baseline.json` | `--smoke-test`, `--force` |
| `hackathon-eval run <team_id>` | Validates and evaluates a single submission | `--smoke-test`, `--force` |
| `hackathon-eval run-all` | Sequentially evaluates every team in `submissions/` (skipping cached `SUCCESS` runs unless `--force`) | `--smoke-test`, `--force`, `--continue-on-error` |
| `hackathon-eval leaderboard` | Aggregates all `results/runs/*/result.json` + `baseline.json` into `LEADERBOARD.md`, `leaderboard.csv`, and `summary.json` | `--output-dir results/` |

### 6.2 Environment Setup (Judging Machine)

Requires Linux, NVIDIA GPU (16 GB+ VRAM recommended; 8 GB works for 0.6B bfloat16 with reduced concurrency), CUDA 12.x, and `uv` (or `venv` with Python 3.11).

```bash
# 1. Create a pinned Python 3.11 environment
uv venv --python 3.11 .venv
source .venv/bin/activate

# 2. Install harness + core dependencies
uv pip install -e ".[dev]"
uv pip install "vllm>=0.8.5" "transformers>=4.51.0" "safetensors" "pynvml" "datasets" "openai" "inspect-ai" "pydantic>=2" "typer" "pyyaml"

# 3. Install inspect_evals LiveBench package
uv pip install "git+https://github.com/UKGovernmentBEIS/inspect_evals.git#subdirectory=packages/livebench"
```

### 6.3 Participant Pre-Submission Workflow

```bash
# 1. Copy template and edit manifest
cp -r submissions/_template submissions/team_yourname
# Edit submissions/team_yourname/submission.yaml with your HF repo + commit SHA

# 2. Run static anti-cheat check (no GPU needed)
hackathon-eval validate submissions/team_yourname/submission.yaml

# 3. Run fast end-to-end smoke test locally (~2 mins on a T4/3060)
hackathon-eval baseline --smoke-test
hackathon-eval run team_yourname --smoke-test
```

### 6.4 Organizer Judging Day Runbook

```bash
# 1. Download the frozen published split and prove it is intact (needs HF_TOKEN with read
#    access to the private holdout repository; falls back to `make data` only off the record)
export HF_TOKEN=...
python -m hackathon_eval.data download --config configs/challenge.yaml
make data-verify

# 2. Freeze configs/challenge.yaml and verify GPU is idle
nvidia-smi

# 3. Validate all submissions upfront (fast fail on bad manifests before burning GPU time)
for f in submissions/*/submission.yaml; do hackathon-eval validate "$f"; done

# 4. Compute canonical baseline on the judging GPU
hackathon-eval baseline --force

# 5. Run full batch evaluation (idempotent: safe to resume if interrupted)
hackathon-eval run-all --continue-on-error

# 6. Generate final shareable leaderboard
hackathon-eval leaderboard --output-dir results/
```
