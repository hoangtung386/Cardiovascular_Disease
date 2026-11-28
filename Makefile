PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy

.PHONY: setup lint format typecheck test p0 all clean

setup:
	uv venv .venv --python 3.12
	uv pip install --python $(PYTHON) -r requirements.txt

lint:
	$(RUFF) check src tests
	$(RUFF) format --check src tests

format:
	$(RUFF) check --fix src tests
	$(RUFF) format src tests

typecheck:
	$(MYPY) src

test:
	$(PYTEST) tests/ -v

p0:
	$(PYTHON) -m src.cli p0 --config configs/base.yaml --thresholds configs/clean_thresholds.yaml

all: lint typecheck test p0
	@echo "Reproducible pipeline completed through current implemented phases."

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
