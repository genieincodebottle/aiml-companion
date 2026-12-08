# Agentic Security Lab - common workflows. Run `make help` for targets.
# Backend uses uv; frontend uses npm.

.DEFAULT_GOAL := help

.PHONY: help install install-backend install-frontend dev-backend dev-frontend \
        list run matrix matrix-live test test-backend test-frontend test-e2e lint fmt clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: install-backend install-frontend ## Install backend + frontend deps

install-backend: ## Install backend deps (incl. dev tools) with uv
	cd backend && uv sync --extra dev

install-frontend: ## Install frontend deps with npm
	cd frontend && npm ci

dev-backend: ## Run the lab API on :8010 (offline with no key; live with GOOGLE_API_KEY)
	cd backend && uv run uvicorn main:app --reload --port 8010

dev-frontend: ## Run the console on :5173
	cd frontend && npm run dev

list: ## List the ten labs and their scenarios
	cd backend && uv run python cli.py list

run: ## One scenario in both builds (LAB=asi01 SCENARIO=hidden-instruction)
	cd backend && uv run python cli.py run $(or $(LAB),asi01) $(or $(SCENARIO),hidden-instruction) --trace

matrix: ## Every scenario, both builds, offline (the worst-case model)
	cd backend && uv run python cli.py matrix --engine offline

matrix-live: ## Every scenario, both builds, against the real model (needs a key; about 24 runs)
	cd backend && uv run python cli.py matrix --engine live

test: test-backend test-frontend ## Run all tests

test-backend: ## Run backend tests (offline; no key needed)
	cd backend && uv run pytest -q

test-frontend: ## Run frontend unit tests
	cd frontend && npm run test

test-e2e: ## Browser journeys against the real backend (offline; starts its own servers)
	cd frontend && npx playwright install chromium && npm run test:e2e

lint: ## Lint backend (ruff) and frontend (eslint)
	cd backend && uv run ruff check . && uv run ruff format --check .
	cd frontend && npm run lint

fmt: ## Auto-format backend (ruff) and frontend (prettier)
	cd backend && uv run ruff check . --fix && uv run ruff format .
	cd frontend && npm run format

clean: ## Remove caches and build output
	rm -rf backend/.pytest_cache backend/.ruff_cache frontend/dist frontend/test-results
