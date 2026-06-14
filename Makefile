PY ?= python

.PHONY: help install dev lint format type test smoke clean

help:
	@echo "install  install package (no deps)"
	@echo "dev      install with dev extras"
	@echo "lint     ruff + isort check"
	@echo "format   black + isort write"
	@echo "type     mypy --strict"
	@echo "test     pytest"
	@echo "smoke    two-step training smoke on _smoke preset"

install:
	$(PY) -m pip install --no-deps -e .

dev:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check .
	isort --check-only .
	black --check .

format:
	isort .
	black .

type:
	$(PY) -m mypy --strict hissps

test:
	$(PY) -m pytest -q

smoke:
	$(PY) -m hissps.wellsite train --config configs/experiment/_smoke.yaml

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache build dist *.egg-info runs
