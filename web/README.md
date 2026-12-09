# Hackathon site and backend

A three-page static UI plus a small Python backend. No build step.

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
  Complete local weights must also include `tokenizer_config.json` and `tokenizer.json`, because
  vLLM serves the uploaded directory directly.
- `POST /api/submissions/<team>/check` re-runs validation without deleting a scored result. A
  successful re-check clears a prior `FAILED_VALIDATION` so the team leaves the failed queue.
- `POST /api/submissions/<team>/evaluate` launches `hackathon-eval run <team> --force` when
  `results/baseline.json` exists; it adds `--smoke-test` when that baseline is a smoke run, so the
  evaluation scope always matches the baseline. This needs the judging GPU and vLLM.
- `DELETE /api/submissions/<team>` removes the database row, the run directory, and
  `submissions/<team>/`; it refuses while a check or evaluation is running.
- `GET /api/leaderboard` returns scored results, failures, the queue, and the baseline.
- `GET /api/export` downloads the SQLite database.

The leaderboard syncs every `results/runs/*/result.json` on each request, so the web view tracks the
harness's files even when results are produced by the CLI. Files are the source of truth: a SQLite
result row whose file has disappeared is removed.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address; anything else exposes write endpoints without authentication |
| `PORT` | `8080` | Port |
| `HACKATHON_DB` | `web/data/hackathon.sqlite` | SQLite path |
| `CHALLENGE_CONFIG` | `configs/challenge.yaml` | Frozen challenge config; use `configs/challenge.colab-t4.yaml` on a T4 |
| `HACKATHON_EVAL` | auto-detect | Command prefix for the harness, for example `.venv/bin/hackathon-eval` |
| `MAX_UPLOAD_BYTES` | `10 GiB` | Upload ceiling |

Without `HACKATHON_EVAL`, the backend uses `.venv/bin/hackathon-eval` if it exists, otherwise
`sys.executable -m hackathon_eval.cli` with `src/` on `PYTHONPATH`.

On a T4, run `CHALLENGE_CONFIG=configs/challenge.colab-t4.yaml make web`; the default bfloat16
profile cannot start vLLM on Turing.

## Files

- `index.html` — rules, scoring, and run order.
- `submit.html` — team name, Hugging Face link or weight upload, and a complete/LoRA toggle.
- `leaderboard.html` — scored table and the validation/evaluation queue.
- `assets/` — styles, API helper, page scripts.
- `server.py` — HTTP server, SQLite store, and harness job runner.

The UI uses ui-sdk for fields, inputs, textareas, segmented controls, file input, buttons, and toasts.

## Notes

- The deadline banner reads `data-deadline` on each page. Update that ISO timestamp in all three pages when the deadline changes.
- The UI never asks for a submission directory. The backend creates one from the display name,
  for example `Team Alpha` becomes `team_alpha`, with a numeric suffix if it already exists.
- Uploaded files are real files under `submissions/<team>/`; `DELETE` removes that directory and
  the team's `results/runs/<team>/` artifacts.
- The backend never runs participant code. It invokes the harness CLI, whose validator rejects
  remote code, other model families, quantization configs, and oversized checkpoints.
- Evaluation is serialized across teams. A second job for the same team reports `BUSY`.
- `web/data/` (the SQLite database and job logs) is never served as a static file.
