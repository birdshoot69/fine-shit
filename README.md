# hackathon-eval

Deterministic evaluation and leaderboard harness for the **Sub-1B LLM Fine-Tuning Hackathon**.

Participants submit one manifest plus a model (merged weights, a local checkpoint, or a LoRA
adapter). The harness validates it against the anti-cheat rules in `SPEC.md` §4.1, serves it with
vLLM one submission at a time, runs two evaluation suites and an optional private holdout, computes a
weighted composite score, and publishes `LEADERBOARD.md`, `leaderboard.csv` and `summary.json`.

`SPEC.md` at the repository root is the engineering contract this package implements. Nothing in the
harness executes participant code, and the same submission on the same GPU produces the same score.

- **Deterministic.** Every score is a pure function of recorded metrics, a frozen `challenge.yaml`,
  and a baseline computed on the same card.
- **Auditable.** Each `result.json` carries the manifest fingerprint, the dtype the score was produced
  at, the GPU and session, the metrics, and every weight that turned them into a number.
- **GPU-optional to develop.** The whole test suite and `make demo` run on a CPU-only machine with no
  network and no model download.

---

## Quickstart (no GPU)

```bash
make setup    # uv venv --python 3.11 .venv && uv pip install -e ".[dev]"
make test     # the full suite: hermetic, no GPU, no network, no model download
make demo     # the whole pipeline against a local mock model server
```

`make demo` runs the real validator, sanity runner, holdout runner, scoring and leaderboard
generator against `hackathon_eval.mockserver`, then prints where the artifacts landed. This is a real
run from the build machine:

```text
Mocked end-to-end harness run (no GPU, no model download)
  baseline    LiveBench 0.3500 (fixture) · retention 70.0% · median 2622.2 tok/s
  team_alpha   composite 70.34  SUCCESS  format 100%  retention 70%
  team_beta    composite 43.06  SUCCESS  format 50%  retention 0%  FORGETTING_WARNING
  team_broken  FAILED_VALIDATION  MODEL_PATH_NOT_FOUND
  note        LiveBench scores are fixtures: inspect_evals is not installed on this machine.
LEADERBOARD.md -> results/demo/results/LEADERBOARD.md
```

The LiveBench score is a fixture in the demo (`livebench_source: "fixture"` in the record): Suite A
needs `inspect_evals`, which is an optional dependency. Everything else in that run — validation, the
MMLU traces, the three holdout verifiers, the composite math, the ranking, the failed table — is the
code the judging run uses.

---

## Judging machine install (SPEC.md §6.2)

Requires Linux, an NVIDIA GPU (16 GB+ VRAM recommended; 8 GB works for a 0.6B model at reduced
concurrency), CUDA 12.x, and `uv`.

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

The same sets are available as extras: `gpu = [vllm, transformers, pynvml]` and
`livebench = [inspect-ai, livebench@git]`, with `datasets` in `data`. The command above is the
canonical install; the extras mirror it so a single `uv pip install -e ".[dev,gpu,livebench,data]"`
also works.

Without activating the venv, every command is also available as `.venv/bin/hackathon-eval`.

---

## Running on Colab (T4, 16 GB)

The Colab path is the primary judging path: `colab/hackathon_eval_colab.ipynb` runs the whole
harness on a free T4. The notebook contains **no harness logic** — every cell displays something or
calls a script below, so a failure is reproducible from a plain shell.

| Script | What it does |
| --- | --- |
| `colab/check_runtime.sh` | Fails loudly (with the exact Colab instruction) unless a GPU with compute capability ≥ 7.5 is attached; prints VRAM, driver and compute capability. |
| `colab/setup_colab.sh` | Installs `uv` if needed, creates the 3.11 venv, installs `-e ".[dev,gpu]"`, `datasets`, `inspect-ai` and the LiveBench git package, asserts CUDA is visible, prints resolved versions. **Idempotent**: a marker keyed to `pyproject.toml` makes a second run a no-op. |
| `colab/run_eval.sh` | The thin wrapper the notebook calls: `baseline`, `run <team>`, `run-all`, `leaderboard`, with `--smoke-test` passthrough, always against `configs/challenge.colab-t4.yaml`. |
| `colab/check_server.py` | Starts `vllm serve` once, waits for `/health` and the served model, prints peak VRAM, tears the process group down. This is the "does the model load on this card" check. |
| `colab/link_results.sh` | Optional: symlinks `results/` into a mounted Google Drive folder so a disconnect does not lose a run. Run it **before** the baseline. |
| `colab/env_report.py` | The copy-pasteable ENVIRONMENT REPORT: GPU, VRAM, driver, versions, dtype, peak VRAM and wall clock per phase, every team's status, leaderboard path. |

### The T4 gotcha: no bfloat16

The T4 is Turing, compute capability 7.5, and has **no bfloat16 support**. vLLM refuses the spec's
default outright:

```text
ValueError: Bfloat16 is only supported on GPUs with compute capability >= 8.0
```

So `configs/challenge.colab-t4.yaml` changes exactly two values from `configs/challenge.yaml` —
`vllm.dtype: float16` and `vllm.gpu_memory_utilization: 0.90` — and nothing else. Every
`result.json`, `baseline.json` and the leaderboard record the dtype the score was produced at, so a
score can always be traced to its precision. `dtype` is a config dial end to end: it is passed to
`vllm serve` and recorded beside the fingerprint.

### The baseline and the teams must share a session

The efficiency term is `median_tps / base_median_tps`, measured on the same card. A baseline from
another GPU — or from another Colab session that happened to draw a different GPU — makes every
efficiency score meaningless. `run` and `run-all` therefore refuse to start when
`results/baseline.json` is missing, records a different GPU name, or records a different session
(`/proc/sys/kernel/random/boot_id`). Compute the baseline first, then the teams, in one session.

### Expected runtime (estimates, not measurements)

Item counts are fixed by the config: 200 `instruction_following` + 150 `data_analysis` LiveBench
items, and 100 MMLU items; a smoke run is 5 per LiveBench category and 10 MMLU items.

| Step | T4 estimate | What dominates |
| --- | --- | --- |
| `setup_colab.sh` | 5–12 min | vLLM + torch download |
| `baseline --smoke-test` | 3–6 min | weight download and load, then ~20 requests |
| `run <team> --smoke-test` | 1–3 min | weights already cached |
| `baseline --force` (full) | 25–60 min | 350 LiveBench items + 100 MMLU items |
| `run-all --force` (full, per team) | 25–60 min | the same, per submission |

These are estimates from the item counts on a 0.6B fp16 model and have **not** been measured (the
build machine has no GPU). Every run records `wall_clock_sec` and `peak_vram_mb`, and
`colab/env_report.py` prints them, so the first real session replaces the table above with numbers.

### Surviving a disconnect

Colab sessions die. `colab/link_results.sh` points `results/` at Drive; `run-all` skips cached
`SUCCESS` runs unless `--force`, so re-running after a disconnect resumes instead of starting over.
`hackathon-eval run-all --continue-on-error` also keeps going past a team that fails validation or
loses its server.

---

## Participant workflow (SPEC.md §6.3)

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

`hackathon-eval validate` never touches a GPU and never raises: a rejected submission prints the
reason, exits non-zero, and writes a `FAILED_VALIDATION` record beside the results. The checked-in
example demonstrates it:

```console
$ hackathon-eval validate submissions/team_example/submission.yaml
team_example: validation FAILED
  schema_and_path: MODEL_PATH_NOT_FOUND - model_source 'weights' is not a directory under .../team_example
```

---

## Organizer judging-day runbook (SPEC.md §6.4)

```bash
# 1. Freeze configs/challenge.yaml and verify GPU is idle
nvidia-smi

# 2. Validate all submissions upfront (fast fail on bad manifests before burning GPU time)
for f in submissions/*/submission.yaml; do hackathon-eval validate "$f"; done

# 3. Compute canonical baseline on the judging GPU
hackathon-eval baseline --force

# 4. Run full batch evaluation (idempotent: safe to resume if interrupted)
hackathon-eval run-all --continue-on-error

# 5. Generate final shareable leaderboard
hackathon-eval leaderboard --output-dir results/
```

On Colab, each of those is `bash colab/run_eval.sh <command>` with the same flags; the wrapper always
passes `--config configs/challenge.colab-t4.yaml`.

---

## Commands (SPEC.md §6.1)

| Command | Purpose | Flags |
| --- | --- | --- |
| `hackathon-eval validate <path>` | Anti-cheat and schema checks, no GPU | `--config`, `--output-dir` |
| `hackathon-eval baseline` | Evaluate the untouched base model, write `results/baseline.json` | `--smoke-test`, `--force`, `--config`, `--output-dir` |
| `hackathon-eval run <team_id>` | Validate and evaluate one submission | `--smoke-test`, `--force`, `--config`, `--submissions-dir`, `--output-dir` |
| `hackathon-eval run-all` | Sequentially evaluate every team, skipping cached `SUCCESS` | `--smoke-test`, `--force`, `--continue-on-error`, `--config`, `--submissions-dir`, `--output-dir` |
| `hackathon-eval leaderboard` | Aggregate results into the three artifacts | `--output-dir`, `--config` |

`--smoke-test` genuinely cuts the work down: 5 LiveBench items per category and 10 MMLU items.

---

## Scoring (SPEC.md §5)

With `B` the LiveBench average, `F` the format-compliance rate, `R` the MMLU retention accuracy, and
`E` the efficiency term:

```text
E   = min(median_tps / base_median_tps, 1.25) / 1.25      # matching base = 0.80, +25% = 1.00
score = 100 × (0.60·B + 0.15·F + 0.15·R + 0.10·E)
```

When `benchmarks.private_holdout.enabled` is true, the benchmark term becomes
`0.40·B + 0.20·H` with `H` the holdout accuracy (`scoring.private_holdout_weight` is the 0.20).

`livebench_delta = B − base_livebench_avg` is always reported beside `B`. Ties are broken by higher
composite score (rounded to two decimals), then higher `livebench_avg`, then higher
`retention_accuracy`, then higher `median_tps`.

| Status | Meaning |
| --- | --- |
| `SUCCESS` | Validated, served, evaluated, scored |
| `FAILED_VALIDATION` | Schema, path, untrusted code, parameter count or system prompt check failed |
| `SERVER_STARTUP_ERROR` | vLLM never became ready inside `startup_timeout_sec` |
| `EVAL_TIMEOUT` | A LiveBench category hit its subprocess timeout |
| `RUNTIME_ERROR` | Anything else; the message is in the record |

Non-`SUCCESS` teams appear in the **Failed / Disqualified** table of `LEADERBOARD.md` with their
error summary, never silently dropped. A `FORGETTING_WARNING` flag is added when `R` falls below
50% of the base model's retention (`scoring.retention_catastrophic_floor`).

---

## Implementation notes

Where `SPEC.md` leaves room, this is the reading that was implemented and why. None of these changes
a weight, a normalization rule, an anti-cheat check or the config schema.

1. **`<think>` tags are counted as literal strings.** §4.4 counts opening and closing tags; the
   parser counts exact occurrences and rejects an unbalanced pair. Only *complete* blocks are
   removed before the answer regex runs, so an unclosed block cannot hide an answer behind it.
2. **The composite is rounded to two decimals before it is ranked and published.** §5's first
   tie-break is the rounded value, so the rounded value is the comparison key; the raw number stays
   in `scoring.composite_score_raw` for audit.
3. **A partial LiveBench run is not a score.** If any configured category returns no numeric score,
   `livebench_avg` is `null` and the run is recorded as `EVAL_TIMEOUT` or `RUNTIME_ERROR`. Averaging
   only the categories that finished would reward a crash.
4. **A zero base-model TPS yields a zero efficiency term** instead of a division error, and anything
   at or above the 1.25× cap scores exactly 1.00.
5. **The holdout weight is carved out of the LiveBench weight** (`livebench − private_holdout_weight`),
   so with the shipped defaults the benchmark term is `0.40·B + 0.20·H` and the composite still
   maxes at 100.
6. **`system_prompt` applies to Suites B and C only.** LiveBench's prompts belong to the task and
   inspect offers no hook for a participant prompt; injecting one there would let a submission
   override benchmark instructions.
7. **The Hugging Face parameter audit uses the Hub's published safetensors metadata** (exact totals,
   no shard download). A repository that publishes none is rejected as `PARAMETER_COUNT_UNKNOWN`: an
   unauditable checkpoint is not a fair entry.
8. **`allow_trust_remote_code` and `enable_reasoning_parser` must stay false.** The first would
   execute participant code; the second would let vLLM parse away the reasoning tags the
   format-compliance check exists to audit. Both are refused at config load.
9. **`scoring.weights` must sum to 1.0.** Otherwise the 0–100 scale does not mean what it says.
10. **`submissions/team_example` points at a local weights directory.** §3.2's example is a Hugging
    Face LoRA repo; a checked-in example that referenced one would make `hackathon-eval validate`
    depend on the network, and the promised failure is a readable `MODEL_PATH_NOT_FOUND`. Field order
    and types follow §3.2.
11. **`run-all` skips `submissions/_*` directories**: `_template` is a template, not a team, and
    evaluating it would add a spurious failed row to every batch.
12. **The leaderboard recomputes the composite** from the stored metrics, the canonical
    `baseline.json` and the current `challenge.yaml`. Freezing the config and regenerating is the
    authoritative ranking; the per-run score stays in `result.json` for audit.
13. **The baseline must come from the same GPU and session.** A missing baseline, a different
    `gpu_name`, or a different `boot_id` stops `run` and `run-all` with an explanation.
14. **`p95_latency_sec` is nearest-rank.** The spec does not specify an interpolation method and
    nearest-rank is deterministic.
15. **Each LiveBench category has a 3600 s subprocess bound** (`DEFAULT_CATEGORY_TIMEOUT_SEC`), which
    is what makes `EVAL_TIMEOUT` reachable at all. It is one constant.
16. **`make demo` fabricates the LiveBench score** because `inspect_evals` is optional and the demo
    must run without a GPU; affected records say `livebench_source: "fixture"`. The judging path
    writes `"inspect"`.

---

## Repository layout

```text
SPEC.md                      the engineering contract, verbatim
pyproject.toml               Python 3.11 pinned; gpu / livebench / data extras
configs/challenge.yaml       the rules, weights and limits (SPEC.md §3.1, verbatim)
configs/challenge.colab-t4.yaml  the T4 profile: dtype float16, gpu_memory_utilization 0.90
submissions/_template/       copyable participant manifest
submissions/team_example/    an example whose weights are deliberately absent
src/hackathon_eval/
  cli.py                     the five commands
  config.py                  Pydantic models for both YAML contracts
  validator.py               the five anti-cheat checks and the fingerprint
  vllm_manager.py            subprocess lifecycle, readiness, VRAM telemetry, teardown
  runners/livebench_runner.py  Suite A through the inspect CLI, plus the log parser
  runners/sanity_runner.py     Suite B: MMLU retention, format compliance, speed
  runners/holdout_runner.py    Suite C: exact_match, json_keys, regex_and_forbidden
  scoring.py                 result records, the format parser, composite math, tie-breaks
  leaderboard.py             LEADERBOARD.md, leaderboard.csv, summary.json
  mockserver.py              local OpenAI-compatible mock model server
  demo.py                    the GPU-free end-to-end path (`make demo`)
colab/                       the Colab runtime layer (scripts + notebook)
tests/                       hermetic; no GPU, no network, no model download
```

Artifacts land in `results/`: `baseline.json`, `runs/<team_id>/result.json`,
`runs/<team_id>/sanity_traces.jsonl`, `runs/<team_id>/holdout_traces.jsonl`,
`runs/<team_id>/vllm.log`, `runs/<team_id>/inspect_logs/<category>/`, plus `LEADERBOARD.md`,
`leaderboard.csv` and `summary.json`.

---

## Tests and CI

```bash
make test     # pytest
make lint     # ruff check src tests
```

`tests/` covers each spec gate: `test_validator.py` (every rejection in §4.1), `test_format_parser.py`
and `test_scoring.py` (the §4.4 parser, the §5 math, the cap, the flag, the exact tie-break order),
`test_vllm_manager.py` (a real child process torn down on exit and on an exception, including a child
that ignores SIGTERM), and `test_end_to_end_mock.py` (the whole pipeline against the mock server).
`test_leaderboard.py`, `test_livebench_runner.py`, `test_cli.py` and `test_colab_scripts.py` cover the
artifacts, the inspect command and log parser, the CLI surface, and the Colab scripts (including
`setup_colab.sh`'s idempotency).

`.github/workflows/ci.yml` runs the same on Python 3.11 with no GPU and no Hugging Face download.

---

## What is not verified here

- **No GPU in the build environment.** `vllm serve`, `inspect eval`, the `vllm` provider for inspect,
  and real T4 timings are unverified. The GPU verification phase is what proves them; every value it
  needs is config-driven and the Colab profile is committed.
- **The Colab notebook has not been executed on Colab.** What is verified locally is that it is valid
  ipynb, that every script it calls exists, that every shell script passes `bash -n`, and that
  `setup_colab.sh`'s idempotency short-circuit works.
- **`.github/workflows/ci.yml` has not run on GitHub yet**; the identical commands run locally from a
  clean environment.
