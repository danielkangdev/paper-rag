API ?= http://localhost:8000
PY ?= python

.PHONY: demo up down install test lint ingest enterprise reconcile ablation answer-eval acl-eval lifecycle-eval docs ui

# docker compose up -d, then: ingest 5 papers through the API and ask one question.
# (Without make: run the two commands below by hand.)
demo:
	docker compose up -d --build
	$(PY) scripts/demo.py --api $(API)

up:
	docker compose up -d --build

down:
	docker compose down

install:
	$(PY) -m pip install -e ".[models,dev]"

lint:
	ruff check scirag tests scripts

test:
	pytest -q

ingest:
	scirag ingest --file data/corpus.txt

enterprise:
	scirag import data/enterprise --manifest data/enterprise/manifest.yaml

reconcile:
	scirag reconcile --repair

ablation:
	$(PY) -m scirag.eval.run_ablation

acl-eval:
	$(PY) -m scirag.eval.run_acl_eval

lifecycle-eval:
	$(PY) -m scirag.eval.run_lifecycle_eval

answer-eval:
	$(PY) -m scirag.eval.run_answer_eval

docs:
	$(PY) -m scirag.eval.report --docs
	$(PY) -m scirag.eval.figures

ui:
	scirag ui
