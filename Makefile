PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
export PYTHONHASHSEED ?= 42

.PHONY: setup lint format typecheck test test-full p0 p1 p2 p3 p4 p5 p6 p7 p8 manifest verify paper all clean

setup:
	uv sync --frozen --all-groups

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

test-full:
	$(PYTEST) tests/ -v

manifest:
	$(PYTHON) -m src.cli manifest

verify:
	$(PYTHON) -m src.cli verify-results

# Explicit one-shot paper build: consumes the locked holdout, then verifies hashes.
paper: p8 manifest verify

p0:
	$(PYTHON) -m src.cli p0

p1:
	$(PYTHON) -m src.cli p1 --tune --scaler-sensitivity

p2:
	$(PYTHON) -m src.cli p2

p3:
	$(PYTHON) -m src.cli p3

p4:
	$(PYTHON) -m src.cli p4

p5:
	$(PYTHON) -m src.cli p5

p6:
	$(PYTHON) -m src.cli p6

p7:
	$(PYTHON) -m src.cli p7

p8:
	$(PYTHON) -m src.cli p8 --confirm-holdout

# P8 touches the one-shot locked test set, so `all` stops at P7.
all: lint typecheck test p0 p1 p2 p3 p4 p5 p6 p7
	@echo "Pipeline P0-P7 completed. Run 'make p8' to consume the locked holdout once."
	@echo "After P8, run 'make manifest' and 'make verify'."

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
