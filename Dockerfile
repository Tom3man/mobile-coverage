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

CMD ["python", "experiments/paper_01_coverage_analysis/run.py"]



# FROM python:3.11-slim

# # Install system dependencies
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     libexpat1 \
#     && rm -rf /var/lib/apt/lists/*

# # Install uv
# COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# WORKDIR /app

# ENV UV_COMPILE_BYTECODE=1 \
#     UV_LINK_MODE=copy \
#     PYTHONUNBUFFERED=1

# # Install Python dependencies
# COPY pyproject.toml uv.lock ./
# RUN uv sync --locked --no-dev --no-install-project

# # Install project
# COPY . .
# RUN uv sync --locked --no-dev

# ENV PATH="/app/.venv/bin:$PATH"

# CMD ["python", "experiments/paper_02_spatial_reconstruction/run.py"]
