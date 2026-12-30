PYTHON := .venv/bin/python
RUFF := uvx --from ruff==0.11.12 ruff

.PHONY: help setup check lint test doctor check-local check-log

help:
	@echo "make setup        Install the locked Python 3.12 environment"
	@echo "make check-log    Check experiment records, evidence coverage and generated chronology"
	@echo "make check        Check frozen code, lint and run CPU and dashboard tests"
	@echo "make check-local  Include private data, original inputs and checkpoint"

setup:
	uv sync --locked --group dev --python 3.12

doctor:
	$(PYTHON) -m tools.doctor

lint:
	$(RUFF) check
	$(RUFF) format --check
	node --check training_dashboard/app.js

test:
	$(PYTHON) -m pytest -q --strict-markers
	node --test tests/*.cjs

check-log:
	python3 -S -m tools.experiment_log

check: check-log doctor lint test

check-local: check-log lint
	python3 -S -m tools.experiment_log --local
	$(PYTHON) -m pytest -q --strict-markers --with-local-data
	node --test tests/*.cjs
	$(PYTHON) -m tools.doctor --local --model runs/fresh47-97m-2026-09-16
