# Backend image: FastAPI + LangGraph agent. Lives at the repo root because it needs backend/ and data/:
#   docker build -t orbitask-backend .
# (Cloud Build's GitHub deploys use the Dockerfile's folder as the build context, so it must be here.)
# Runs on Cloud Run as-is: listens on $PORT (default 8080), non-root, model baked in.
# Plain Dockerfile syntax (no BuildKit cache mounts), so any builder works, including Cloud Build.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    FASTEMBED_CACHE_PATH=/opt/models \
    PATH="/opt/venv/bin:$PATH"
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app/backend

# 1) Dependencies only (cached layer: rebuilt only when pyproject/uv.lock change)
COPY backend/pyproject.toml backend/uv.lock* ./
RUN if [ -f uv.lock ]; then uv sync --frozen --no-dev --no-install-project; \
    else uv sync --no-dev --no-install-project; fi

# 2) Pre-download the embedding model so cold starts don't fetch ~130 MB
ARG EMBEDDINGS_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDINGS_MODEL}', cache_dir='/opt/models')"

# 3) Application code and the policy corpus / mock CRM
COPY backend/app ./app
COPY backend/prompts ./prompts
COPY data /app/data
RUN if [ -f uv.lock ]; then uv sync --frozen --no-dev; else uv sync --no-dev; fi

# 4) Run as an unprivileged user
RUN useradd --create-home --uid 10001 app && chown -R app:app /app /opt/models
USER app

ENV PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8080\")}/api/health', timeout=4)" || exit 1

# One worker: sessions/verification are in memory unless REDIS_URL is set. Scale with instances + Redis.
CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
