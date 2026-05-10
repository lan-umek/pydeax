# pydeax: reproducible Data Envelopment Analysis toolkit
#
# Build:
#   docker build -t pydeax:latest .
#
# Run a YAML experiment:
#   docker run --rm -v $(pwd)/work:/work pydeax run /work/experiment.yaml
#
# Open a Jupyter session (no GUI tools, runs CLI + library only):
#   docker run --rm -p 8888:8888 -v $(pwd):/home/dea/work pydeax jupyter
#
# Drop into a python shell:
#   docker run --rm -it pydeax python

FROM python:3.11-slim AS base

LABEL org.opencontainers.image.title="pydeax"
LABEL org.opencontainers.image.description="Comprehensive Data Envelopment Analysis toolkit"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# CBC LP solver (PuLP's default backend) + git for editable installs
RUN apt-get update && apt-get install -y --no-install-recommends \
        coin-or-cbc \
        git \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------------------------- builder
FROM base AS builder
WORKDIR /build
COPY pyproject.toml README.md* LICENSE* ./
COPY src/ ./src/
RUN pip install --upgrade pip wheel build && \
    python -m build --wheel --outdir /wheels && \
    pip install /wheels/*.whl[api,report]

# --------------------------------------------------------------------- runtime
FROM base AS runtime

# Non-root user
RUN useradd --create-home --uid 1000 dea
USER dea
WORKDIR /home/dea

# Install pydeax + scientific stack from the builder's wheel
COPY --from=builder /wheels /tmp/wheels
RUN pip install --user /tmp/wheels/*.whl[api,report] jupyterlab && \
    rm -rf /tmp/wheels

ENV PATH="/home/dea/.local/bin:${PATH}"

# Expose Jupyter port for `docker run -p 8888:8888 ... jupyter`
EXPOSE 8888

# Default: print version + help; user typically overrides with subcommand
ENTRYPOINT ["python", "-m", "pydeax"]
CMD ["version"]
