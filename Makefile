VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: help setup test lint demo data data-verify web clean

help:
	@echo 'targets:'
	@echo '  setup  create the Python 3.11 environment and install the harness with its dev extras'
	@echo '  test   run the test suite (no GPU, no network, no model download)'
	@echo '  lint   ruff check over src and tests'
	@echo '  demo   run the mocked end-to-end pipeline and print where LEADERBOARD.md landed'
	@echo '  data   download and write the 70/30 train/holdout split'
	@echo '  data-verify  recompute hashes and prove the partitions are disjoint'

setup:
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -e ".[dev,data]"

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check src tests

demo:
	$(PY) -m hackathon_eval.demo --workdir results/demo

data:
	$(PY) -m hackathon_eval.data prepare

data-verify:
	$(PY) -m hackathon_eval.data verify

web:
	$(PY) web/server.py

clean:
	rm -rf .pytest_cache .ruff_cache
