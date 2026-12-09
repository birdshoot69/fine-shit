# Hackathon site and backend

A three-page static UI plus a small Python backend. No build step.

The local backend accepts submissions, runs the CPU-only validator, stores results, and serves the
leaderboard. **Evaluation is Colab-only**: the web UI dispatches `colab/run_on_colab.sh`, which runs
the full T4 baseline and batch, and imports the downloaded artifacts. The local server never starts
vLLM or scores a model.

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
- `POST /api/submissions/<team>/check` re-runs local validation. A successful re-check clears a
  prior `FAILED_VALIDATION` so the team leaves the failed queue.
- `POST /api/colab/evaluate` starts the Colab batch. It runs `bash colab/run_on_colab.sh`, which
  computes the full T4 holdout baseline and evaluates every submission in that same session. When
  the archive is downloaded, the backend imports it into `results/` and the leaderboard.
  This endpoint requires the `colab` CLI, an authenticated Colab account, a pushed `HEAD`, and
  every submission manifest tracked in git; otherwise it returns 409 with the reason.
- Per-team `POST /api/submissions/<team>/evaluate` is intentionally disabled and returns 410:
  evaluation is Colab-only.
- `DELETE /api/submissions/<team>` removes the database row, the run directory, and
  `submissions/<team>/`; it refuses while a validation or Colab batch is running.
- `GET /api/leaderboard` returns scored results, failures, the queue, and the baseline.
- `GET /api/export` downloads the SQLite database.

The leaderboard syncs every `results/runs/*/result.json` on each request. Files are the source of
truth: a SQLite result row whose file has disappeared is removed. After a Colab batch the backend
replaces `results/` with the downloaded T4 run and re-imports it.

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

- `index.html` — rules, scoring, and run order.
- `submit.html` — team name, Hugging Face link or weight upload, and a complete/LoRA toggle.
- `leaderboard.html` — scored table, queue, and the **Run Colab evaluation** button.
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
- One Colab batch runs at a time. A second request reports `BUSY`.
- Submissions must be committed and pushed before a Colab batch; the remote run clones the pushed
  ref, so local untracked submissions are not visible to it.
- `web/data/` (the SQLite database and job logs) is never served as a static file.
