FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Install dependencies separately for build caching.
COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

# Install the project.
COPY . .

RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

CMD ["python", "experiments/paper_02_spatial_reconstruction/run.py"]
