PYTHON := .venv/bin/python
RUFF := uvx --from ruff==0.11.12 ruff

.PHONY: help setup check lint test doctor check-local check-log check-evidence check-ollama check-historical

help:
	@echo "make setup        Install the locked Python 3.12 environment"
	@echo "make check-evidence  Verify public research results without private files or MLX"
	@echo "make check-log    Check experiment records, evidence coverage and generated chronology"
	@echo "make check        Check frozen code, lint and run CPU and dashboard tests"
	@echo "make check-local  Check private data, checkpoint and verified December Ollama"
	@echo "make check-ollama  Verify the signed December executable without starting it"
	@echo "make check-historical  Require exact September inputs including Ollama"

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

check-evidence: check-log
	python3 -S -m tools.retention_evidence
	python3 -S -m tools.train_precision_evidence
	python3 -S -m tools.passage_evidence
	python3 -S -m tools.switch_evidence
	python3 -S -m tools.blank_evidence
	python3 -S -m tools.rival_evidence
	python3 -S -m tools.tandem_evidence
	python3 -S -m tools.interleave_evidence
	python3 -S -m tools.clues_evidence
	python3 -S -m tools.day_inputs
	python3 -S -m tools.overnight_evidence
	python3 -S -m tools.portable_evidence
	python3 -S -m tools.learning_evidence
	python3 -S -m tools.recall_evidence
	python3 -S -m tools.evening_evidence
	python3 -S -m tools.acquisition_evidence
	python3 -S -m tools.choice_audit
	python3 -S -m tools.choice_pairs
	python3 -S -m tools.reservoir_audit
	python3 -S -m tools.remaining_groups
	python3 -S -m tools.choice_capacity
	python3 -S -m tools.day_evidence all
	python3 -S -m tools.position_receipt
	python3 -S -m tools.cutoff_bounds

check: check-evidence doctor lint test

check-local: check-evidence lint
	python3 -S -m tools.experiment_log --local
	python3 -S -m tools.day_inputs --local
	$(PYTHON) -m fastcycle.retired_practice
	$(PYTHON) -m fastcycle.retired_interleave
	$(PYTHON) -m fastcycle.retired_tandem
	$(PYTHON) -m fastcycle.retired_rival
	$(PYTHON) -m fastcycle.retired_blank
	$(PYTHON) -m fastcycle.retired_switch
	$(PYTHON) -m fastcycle.retired_passage
	$(PYTHON) -m fastcycle.retired_precision
	$(PYTHON) -m fastcycle.retired_retention
	$(PYTHON) -m pytest -q --strict-markers --with-local-data
	node --test tests/*.cjs
	$(PYTHON) -m tools.doctor --local --current-ollama --model runs/fresh47-97m-2026-09-16

check-ollama:
	$(PYTHON) -m tools.doctor --current-ollama

check-historical:
	$(PYTHON) -m tools.doctor --local --model runs/fresh47-97m-2026-09-16
