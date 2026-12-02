# Run everything from the repo root. `make help` lists the commands.

BACKEND  := backend
FRONTEND := frontend

.DEFAULT_GOAL := help
.PHONY: help install install-backend install-frontend test lint dev dev-backend dev-frontend build ingest ingest-dry env clean llm-check

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: install-backend install-frontend ## Install backend and frontend dependencies

install-backend: ## Create backend/.venv and install Python deps with uv
	cd $(BACKEND) && uv sync --extra dev

install-frontend: ## Install frontend deps (skipped until the frontend exists)
	@if [ -f $(FRONTEND)/package.json ]; then cd $(FRONTEND) && npm install; else echo "frontend/ not created yet, skipping"; fi

env: ## Create .env (repo root) from .env.example (will not overwrite)
	@if [ -f .env ]; then echo ".env already exists"; else cp .env.example .env && echo "created .env - add your API keys"; fi

test: ## Run backend tests
	cd $(BACKEND) && uv run pytest -q

lint: ## Lint and type-check the backend
	cd $(BACKEND) && uv run ruff check app tests && uv run mypy app

dev-backend: ## Run the API on http://localhost:8000 with auto-reload
	cd $(BACKEND) && uv run uvicorn app.api.main:app --reload --port 8000

dev-frontend: ## Run the frontend on http://localhost:3000
	cd $(FRONTEND) && npm run dev

llm-check: ## Check that every chat model (main, fallback, backup) answers
	cd backend && uv run python -m app.llm_check

build: ## Type-check and build the frontend for production
	cd $(FRONTEND) && npm run build

dev: ## Run backend and frontend together (Ctrl+C stops both)
	@if [ -f $(FRONTEND)/package.json ]; then $(MAKE) -j2 dev-backend dev-frontend; else $(MAKE) dev-backend; fi

ingest-dry: ## Show chunking stats without writing to Qdrant
	cd $(BACKEND) && uv run python -m app.rag.ingest --dry-run

ingest: ## Chunk the policies and upsert them into Qdrant (QDRANT_URL)
	cd $(BACKEND) && uv run python -m app.rag.ingest

clean: ## Remove caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf $(BACKEND)/.pytest_cache $(BACKEND)/.mypy_cache $(BACKEND)/.ruff_cache
