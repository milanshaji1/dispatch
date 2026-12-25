.PHONY: setup lock ingest gates features train score backtest forward brief evals test lint dashboard daily

PY := .venv/bin/python

setup:
	python3 -m venv .venv
	.venv/bin/pip install -q -c constraints.txt -e ".[dev]"

lock:  ## refresh the pinned versions in constraints.txt (needs uv)
	uv pip compile pyproject.toml --extra dev --universal --upgrade -q -o constraints.txt

ingest:
	$(PY) -m dispatch.ingest.run

gates:  ## data-quality checks on the live warehouse
	$(PY) -m pytest tests/test_data_quality.py

features:  ## print the feature matrix the model trains on
	$(PY) -m dispatch.models.features

train:  ## retrain on full history, then log today's forecast
	$(PY) -m dispatch.models.train

score:  ## score every logged forecast whose day is over
	$(PY) -m dispatch.models.scorecard

backtest:  ## the published backtest: six months, refit monthly
	$(PY) -m dispatch.models.backtest --start 2026-02-01 --end 2026-07-03

forward:  ## everything since launch, refit daily as the live system does
	$(PY) -m dispatch.models.backtest --start 2026-07-04 --refit day --out reports/forward_test.json

brief:
	$(PY) -m dispatch.analyst.brief

evals:
	$(PY) -m dispatch.analyst.evals

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check .

dashboard:
	.venv/bin/streamlit run dashboard/app.py

daily: ingest gates train score brief
