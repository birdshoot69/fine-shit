VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: help setup test lint demo clean

help:
	@echo 'targets:'
	@echo '  setup  create the Python 3.11 environment and install the harness with its dev extras'
	@echo '  test   run the test suite (no GPU, no network, no model download)'
	@echo '  lint   ruff check over src and tests'
	@echo '  demo   run the mocked end-to-end pipeline and print where LEADERBOARD.md landed'

setup:
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check src tests

demo:
	$(PY) -m hackathon_eval.demo --workdir results/demo

clean:
	rm -rf .pytest_cache .ruff_cache
