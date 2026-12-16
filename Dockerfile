FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create non-root runtime user and directories
RUN groupadd --gid 10001 jobpilot \
    && useradd --uid 10001 --gid jobpilot --shell /bin/bash --create-home jobpilot \
    && mkdir -p /app/data/profile /app/data/vectorstore /data/jobpilot_data /data/openjarvis

# Install runtime dependencies first for better Docker layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Copy migrations, UI, and sample data scaffolds
COPY alembic.ini ./
COPY alembic ./alembic
COPY ui ./ui
COPY data/eval ./data/eval
COPY data/profile.example.md ./data/profile.example.md
# Only the data dirs need to be writable. Chowning all of /app would copy the
# whole .venv into a new layer and roughly double the image size.
RUN chown -R jobpilot:jobpilot /app/data /data

USER jobpilot

EXPOSE 8000 8501

CMD ["uvicorn", "jobpilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
