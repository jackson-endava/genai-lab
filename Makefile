.DEFAULT_GOAL := help

COMPOSE := docker compose --project-directory . -f infra/compose/compose.yaml --profile core
API_PYTHON := .venv/bin/python
TRAINING_VENV ?= .venv-training
TRAINING_PYTHON := $(TRAINING_VENV)/bin/python
API_PORT ?= 8000
WEB_PORT ?= 5173

.PHONY: help bootstrap up health down install-api install-reranker fetch-reranker migrate api worker install-training training-worker install-web web build-web check-docs

help:
	@printf '%s\n' 'make bootstrap  Check prerequisites and initialize local configuration.' \
		'make up         Start and wait for the local database services.' \
		'make health     Check real database readiness and configured Ollama model.' \
		'make down       Stop services without deleting their data.' \
		'make install-api Set up the Python application environment.' \
		'make install-reranker Install the optional CPU reranker dependency after install-api.' \
		'make fetch-reranker Download the small MiniLM reranker for offline use.' \
		'make migrate    Apply the versioned PostgreSQL schema.' \
		'make api        Start the local FastAPI server.' \
		'make worker     Run the local document and evaluation worker.' \
		'make install-training Install the isolated CPU training environment.' \
		'make training-worker Process local fine-tuning and comparison jobs.' \
		'make install-web Install the locked web workspace dependencies.' \
		'make web        Start the local React workbench.' \
		'make build-web  Type-check and build the workbench.' \
		'make check-docs Verify phase and workflow links and ownership.'

bootstrap:
	@python3 scripts/ubuntu/bootstrap.py

up:
	@$(COMPOSE) up --detach --wait --wait-timeout 120

health:
	@python3 scripts/ubuntu/health.py $(COMPOSE)

down:
	@$(COMPOSE) down

$(API_PYTHON):
	@python3 -m venv .venv

install-api: $(API_PYTHON)
	@$(API_PYTHON) -m pip install -r apps/api/requirements.txt

install-reranker: $(API_PYTHON)
	@$(API_PYTHON) -m pip install 'fastembed==0.9.1'

fetch-reranker: $(API_PYTHON)
	@$(API_PYTHON) -m scripts.fetch_reranker

migrate:
	@$(API_PYTHON) -m scripts.migrate

api:
	@$(API_PYTHON) -m uvicorn apps.api.main:app --host 127.0.0.1 --port $(API_PORT) --no-access-log

worker:
	@$(API_PYTHON) -m apps.worker.main

$(TRAINING_PYTHON):
	@python3 -m venv "$(TRAINING_VENV)"

install-training: $(TRAINING_PYTHON)
	@"$(TRAINING_PYTHON)" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
	@"$(TRAINING_PYTHON)" -m pip install -r training/requirements.txt

training-worker:
	@"$(TRAINING_PYTHON)" -m apps.worker.training

install-web:
	@npm ci

web:
	@API_PORT=$(API_PORT) npm run dev --workspace @lab/web -- --host 127.0.0.1 --port $(WEB_PORT) --strictPort

build-web:
	@npm run build --workspace @lab/web

check-docs:
	@python3 scripts/check_docs.py