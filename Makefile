VENV ?= .venv
PY := $(VENV)/bin/python
TRAIN_REPO ?=
HOLDOUT_REPO ?=
TAG ?= split-v2
CHALLENGE_CONFIG ?= configs/challenge.colab-t4.yaml

.PHONY: help setup test lint demo data data-verify data-publish train-setup web clean

help:
	@echo 'targets:'
	@echo '  setup  create the Python 3.11 environment; install the light web/test stack (no GPU)'
	@echo '  test   run the test suite (no GPU, no network, no model download)'
	@echo '  lint   ruff check over src, tests, training, tools and colab'
	@echo '  demo   run the mocked end-to-end pipeline and print where LEADERBOARD.md landed'
	@echo '  data   download and write the 70/30 train/holdout split'
	@echo '  data-verify  recompute hashes and prove the partitions are disjoint'
	@echo '  data-publish verify the local split and upload it to the Hub under TAG'
	@echo '  train-setup  install the training extras (torch, transformers, peft, accelerate)'
	@echo '  eval-setup  evaluator stack for a GPU machine (runs colab/setup_colab.sh)'
	@echo '  web    run the web UI; evaluation dispatches to Colab (needs colab CLI auth)'

setup:
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -e ".[dev,data]"

eval-setup:
	bash colab/setup_colab.sh

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check src tests training tools colab web

demo:
	$(PY) -m hackathon_eval.demo --workdir results/demo

data:
	$(PY) -m hackathon_eval.data prepare

data-verify:
	$(PY) -m hackathon_eval.data verify

web:
	CHALLENGE_CONFIG=$(CHALLENGE_CONFIG) $(PY) web/server.py

data-publish:
	$(PY) -m hackathon_eval.data publish \
	  --train-repo "$(TRAIN_REPO)" \
	  --holdout-repo "$(HOLDOUT_REPO)" \
	  --tag "$(TAG)"

train-setup:
	uv pip install --python $(PY) -e ".[train]"

clean:
	rm -rf .pytest_cache .ruff_cache
