# Training boilerplate

Minimal import/export boilerplate for the accepted base models: `Qwen/Qwen3-0.6B` (instruct) or `Qwen/Qwen3-0.6B-Base` (pre-trained).

- `train.py` — load rows, export weights; `train()` is a stub to implement.
- `train.ipynb` — the same flow as notebook cells.

`load_rows()` reads `data/train.parquet`; `build_messages()` maps rows to chat examples and skips
rows without a supervised target; `train()` must return the trained `(model, tokenizer)`;
`export()` writes the adapter and merged weights:

```text
training/export/
  lora/   # adapter + tokenizer (when the trained model is a PEFT model)
  full/   # merged full weights + tokenizer
```

It never reads `data/holdout/`.

## Run

```bash
make setup
make train-setup
make data
.venv/bin/python training/train.py   # after implementing train()
```

Copy `training/export/lora/` or `training/export/full/` into `submissions/<team>/` and add a
`submission.yaml` (fields in the main README) to submit.

## Notebook

Open `training/train.ipynb` and run the cells in order.
