# Base Python image
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TIKTOKEN_CACHE_DIR=/usr/local/share/tiktoken_cache

# Builder stage for dependencies
FROM base AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_SYSTEM_PYTHON=true

WORKDIR /app

# Copy dependency file for layer caching
COPY ./pyproject.toml /app/pyproject.toml

# Install Python dependencies and pre-download the o200k_base tokenizer
RUN uv pip install --prefix=/install ".[postgresql]" && \
    TIKTOKEN_CACHE_DIR=/install/share/tiktoken_cache python -c "import site, sys; site.addsitedir(f'/install/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'); import tiktoken; tiktoken.get_encoding('o200k_base')" && \
    chmod -R a+rX /install/share/tiktoken_cache

# Final image
FROM base AS final

# Copy installed Python packages
COPY --from=builder /install /usr/local

# Create a user, so that the processes in the containers don't run as root
RUN groupadd -g 1000 aqueduct && useradd -u 1000 -g 1000 -r aqueduct

# Copy app code, set ownership
COPY --chown=aqueduct:aqueduct . /app/

USER aqueduct
WORKDIR /app/aqueduct

EXPOSE 8000

CMD ["sh", "-c", "if [ \"$TRUST_PROXY_HEADERS\" = \"true\" ]; then exec daphne --application-close-timeout 60 --proxy-headers -b 0.0.0.0 -p 8000 aqueduct.asgi:application; else exec daphne --application-close-timeout 60 -b 0.0.0.0 -p 8000 aqueduct.asgi:application; fi"]
