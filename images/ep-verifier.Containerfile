# Apptainer-ready linux/amd64 post-run scientific verifier image for CHTC Execution Points.
# Builds directly on ep-casa-base: zero opencode, zero radio-analyst.
ARG EP_CASA_BASE_IMAGE=localhost/radio-bench-ep-casa-base:latest

FROM ${EP_CASA_BASE_IMAGE}

ENV RADIO_BENCH_REPO_ROOT=/opt/radio-bench \
    OMP_WAIT_POLICY=PASSIVE \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

RUN uv pip install --no-cache --python /opt/casa-venv/bin/python \
        "httpx>=0.27" \
        "tomli-w>=1.0"

COPY radio-bench-src /opt/radio-bench

RUN uv pip install --no-cache --no-deps --python /opt/casa-venv/bin/python /opt/radio-bench \
    && chmod -R a+rX /opt/casa-venv /opt/radio-bench \
    && command -v zstd >/dev/null \
    && test ! -e /usr/local/bin/opencode \
    && /opt/casa-venv/bin/python -c "import importlib.util, radio_bench.grading.runner; assert all(importlib.util.find_spec(m) is None for m in ('ms_inspect', 'ms_modify', 'ms_create', 'casa_tasks'))"

WORKDIR /workspace
