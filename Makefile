PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy
export PYTHONHASHSEED ?= 42

.PHONY: setup lint format typecheck test p0 p1 p2 p3 p4 p5 p6 p7 p8 all clean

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

p0:
	$(PYTHON) -m src.cli p0

p1:
	$(PYTHON) -m src.cli p1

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
	$(PYTHON) -m src.cli p8

all: lint typecheck test p0 p1 p2 p3 p4 p5 p6 p7 p8
	@echo "Reproducible pipeline P0-P8 completed."

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
