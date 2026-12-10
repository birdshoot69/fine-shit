# Hackathon site and backend

A three-page static UI plus a small Python backend. No build step.

The local backend accepts submissions, runs the CPU-only validator, stores results, and serves the
leaderboard. **Evaluation is Colab-only and automatic**: when validation passes, the backend syncs
that submission to a temporary git ref, runs the full T4 baseline + submission pipeline through
`colab/run_on_colab.sh`, and imports the downloaded result directly into the leaderboard. The local
server never starts vLLM or scores a model.

The Colab run downloads the frozen split from the Hub (`data_artifact` in the challenge config),
so the server process must have `HF_TOKEN` exported (read access to the private holdout
repository); `run_on_colab.sh` forwards it to the VM as `--env`. Without the token the judged run
fails before scoring, with instructions.

```bash
# from the repository root, after `make setup`
make web
# or: .venv/bin/python web/server.py
# open http://127.0.0.1:8080
```

`python3 web/server.py` also works if PyYAML is installed. The backend serves `web/` and the JSON API.

## What the backend does

- `POST /api/submissions` accepts a multipart form. It derives the internal team id from the
  display name, writes `submissions/<team>/submission.yaml`, saves uploaded weights under
  `submissions/<team>/<model_source>/`, records the submission in
  `web/data/hackathon.sqlite`, and launches `hackathon-eval validate` in a background thread.
  Complete local weights must also include `tokenizer_config.json` and `tokenizer.json`.
- `POST /api/submissions/<team>/check` re-runs local validation. On success it starts the direct
  Colab evaluation; a successful re-check clears a prior `FAILED_VALIDATION`.
- After validation succeeds, the backend creates a temporary commit containing exactly
  `submissions/<team>/`, pushes it to a temporary branch, and runs
  `bash colab/run_on_colab.sh --teams <team>`. That run computes the full T4 holdout baseline and
  scores the submission in the same session, then the backend imports the team result and baseline
  into `results/` and the leaderboard.
  This requires the `colab` CLI and an authenticated Colab account; server code changes must be
  committed. Uploaded weights are included in the temporary commit with `git add -f`, so very large
  checkpoints should be published to the Hugging Face Hub and submitted as a pinned link.
- Per-team `POST /api/submissions/<team>/evaluate` is intentionally disabled and returns 410:
  evaluation starts automatically after validation and runs on Colab.
- `DELETE /api/submissions/<team>` removes the database row, the run directory, and
  `submissions/<team>/`; it refuses while validation or a Colab evaluation is running.
- Interruptions and retries: each in-flight job records the owning server process. On start,
  a server re-queues jobs whose owner is gone (a genuine crash or machine restart) and leaves
  jobs owned by another running instance untouched, so starting a second server instance no
  longer resets a live run. Re-queued submissions re-validate and re-evaluate automatically,
  and transient Colab failures (no results archive, pipeline died before a result file) are
  retried within the same budget: `EVAL_MAX_ATTEMPTS` attempts in total per submission
  (default 3, i.e. one run plus two retries) with an escalating pause between attempts
  (`EVAL_RETRY_DELAY_SEC`, default 30). A run that produced a result is never retried, even
  when that result records a failure. `attempts`, `job_started_at` and a live `elapsed_sec`
  are exposed on the submission API rows; the run-details dialog shows them.
- `GET /api/leaderboard` returns scored results, failures, the queue, and the baseline.
- `GET /api/submissions/<team>/log` returns the stage and the tail of the active Colab job log.
  The leaderboard opens it in a live-updating dialog when a queue row is clicked; the submit page
  shows the same log after validation. The CLI emits `[stage]` and `[progress]` lines, including
  per-example MMLU and holdout counts, and inspect streams its LiveBench progress.
- `GET /api/export` downloads the SQLite database.

The leaderboard syncs every `results/runs/*/result.json` on each request. Files are the source of
truth: a SQLite result row whose file has disappeared is removed. After each Colab run the backend
copies that submission's result and the run baseline into `results/` and re-imports them.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address; anything else exposes write endpoints without authentication |
| `PORT` | `8080` | Port |
| `HACKATHON_DB` | `web/data/hackathon.sqlite` | SQLite path |
| `CHALLENGE_CONFIG` | `configs/challenge.colab-t4.yaml` | Config used by local validation and failure records |
| `HACKATHON_EVAL` | auto-detect | Harness prefix used by local validation |
| `MAX_UPLOAD_BYTES` | `10 GiB` | Upload ceiling |
| `COLAB_GPU` | `T4` | Accelerator passed to `colab run` |
| `COLAB_TIMEOUT` | `43200` | Colab execution timeout in seconds |

Without `HACKATHON_EVAL`, the backend uses `.venv/bin/hackathon-eval` if it exists, otherwise
`sys.executable -m hackathon_eval.cli` with `src/` on `PYTHONPATH`.

The `colab` CLI must be installed and authenticated on the machine running the web server
(`uv tool install google-colab-cli`). The local machine does not need a GPU.

## Files

- `index.html` — rules, datasets, and scoring.
- `submit.html` — team name, Hugging Face link or weight upload, and a complete/LoRA toggle.
- `leaderboard.html` — the scored table and the per-submission validation/evaluation queue.
- `assets/` — styles, API helper, page scripts.
- `server.py` — HTTP server, SQLite store, local validator, and Colab dispatcher.

The UI uses ui-sdk for fields, inputs, textareas, segmented controls, file input, buttons, and toasts.

## Notes

- The deadline banner reads `data-deadline` on each page. Update that ISO timestamp in all three pages when the deadline changes.
- The UI never asks for a submission directory. The backend creates one from the display name,
  for example `Team Alpha` becomes `team_alpha`, with a numeric suffix if it already exists.
- Uploaded files are real files under `submissions/<team>/`; `DELETE` removes that directory and
  the team's `results/runs/<team>/` artifacts.
- The backend never runs participant code. It invokes the harness CLI for validation; the
  validator rejects remote code, other model families, quantization configs, and oversized
  checkpoints.
- Each submission runs its own Colab baseline + submission pipeline. Runs are serialized.
- The backend creates the temporary ref automatically; no manual commit or batch step is required.
- The baseline note on the leaderboard is from the latest run; each team result stores the baseline
  metrics it was scored against.
- `web/data/` (the SQLite database and job logs) is never served as a static file.
