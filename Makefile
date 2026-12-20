# Usage: make setup | test | demo | benchmark | evaluate | reproduce
PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
CONFIG ?= configs/benchmark.yaml
# Some sandboxes block the HF "xet" transfer host; plain LFS download works everywhere.
export HF_HUB_DISABLE_XET ?= 1
export TOKENIZERS_PARALLELISM ?= false
export MLFLOW_DISABLE_TELEMETRY ?= true

.PHONY: setup test demo data benchmark probe evaluate extended reproduce lock clean

setup:            ## create venv and install everything (CPU torch)
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
	$(BIN)/pip install -e ".[all]"

test:             ## unit + smoke tests (no network, no pretrained weights)
	$(BIN)/python -m pytest

test-slow:        ## real pretrained checkpoints from the local HF cache
	$(BIN)/python -m pytest -m slow

demo:             ## synthetic end-to-end demonstration (clearly labelled synthetic)
	$(BIN)/ffm demo

data:             ## download M5 (Zenodo, CC-BY-4.0, sha256-verified) into data/raw and build launch table
	$(BIN)/ffm data --config $(CONFIG)

benchmark: data   ## run every experiment (resumable), then latency/memory probes
	$(BIN)/ffm run --config $(CONFIG)
	$(BIN)/ffm probe --config $(CONFIG)

evaluate:         ## metrics, statistics, figures and report tables from cached results
	$(BIN)/ffm evaluate --config $(CONFIG)

extended:         ## 500-product scale check (separate cache and reports/extended)
	$(BIN)/ffm run --config configs/extended.yaml
	$(BIN)/ffm evaluate --config configs/extended.yaml

reproduce: setup test benchmark evaluate

lock:
	$(BIN)/pip freeze --exclude-editable > requirements.lock

clean:
	rm -rf artifacts/smoke .pytest_cache
