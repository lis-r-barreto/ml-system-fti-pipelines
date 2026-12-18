FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

RUN useradd --uid 50000 --gid 0 --create-home --shell /bin/bash feast

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY --chown=50000:0 pyproject.toml uv.lock ./
RUN mkdir -p /app/feature_repo/data /app/data/raw && \
    chown -R 50000:0 /app && \
    uv sync --frozen --no-dev --no-install-project --extra feature

COPY --chown=50000:0 src ./src
COPY --chown=50000:0 feature_repo ./feature_repo

RUN uv sync --frozen --no-dev --no-editable --extra feature && \
    chown -R 50000:0 /app

USER 50000:0

CMD ["sh", "-c", "feast -c /app/feature_repo apply && python -m fti_pipelines.feature.pipeline --repo-path /app/feature_repo --data-dir /app/feature_repo/data"]
