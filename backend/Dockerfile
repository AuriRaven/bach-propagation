FROM python:3.12-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # IMPORTANT: Hugging Face needs write permission on certain folders
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

# Create a non-root user (good practice on Hugging Face)
RUN useradd -m -u 1000 user
USER user
WORKDIR /app

# Copy dependency files
COPY --chown=user pyproject.toml uv.lock ./

# Install dependencies
# --locked fails if uv.lock is stale; --no-dev keeps pytest and ruff out
RUN uv sync --locked --no-install-project --no-dev

# Copy the rest of the source
COPY --chown=user . .

# The port MUST be 7860 for Hugging Face
EXPOSE 7860

# Command without --reload, pointing at the right port
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]