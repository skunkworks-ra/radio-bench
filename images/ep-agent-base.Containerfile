# Apptainer-ready linux/amd64 base and non-tool agent images for CHTC Execution Points.
# Stage 1 (ep-casa-base) is shared by ep-agent-base and ep-verifier.
ARG EP_CASA_BASE_IMAGE=localhost/radio-bench-ep-casa-base:latest

FROM docker.io/library/debian:trixie-slim AS ep-casa-base

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    CASASITECONFIG=/etc/casa/config.py \
    TMPDIR=/var/tmp \
    MPLCONFIGDIR=/var/tmp/mplconfig \
    OMP_WAIT_POLICY=PASSIVE \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PATH="/opt/casa-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git bash xz-utils zstd tar procps util-linux \
        libgfortran5 libgomp1 libquadmath0 libstdc++6 libx11-6 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/casa /opt/casa-data /opt/uv-python /var/tmp/mplconfig /workspace \
    && chmod 1777 /var/tmp/mplconfig

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv python install 3.12 \
    && uv venv --python 3.12 /opt/casa-venv \
    && uv pip install --no-cache --python /opt/casa-venv/bin/python \
        "casatools==6.7.6.14" \
        "casatasks==6.7.6.14" \
        "six>=1.16" \
        "numpy>=1.26" \
        "astropy>=6.0" \
        "scipy>=1.11" \
        "bdsf>=1.14" \
        "pandas>=2.1" \
        "matplotlib>=3.8" \
        "pillow>=10.0" \
        "pyyaml>=6.0" \
        "pydantic>=2.0" \
    && for lib in libssl.so.3 libldap.so.2 liblber.so.2 libcurl.so.4; do \
         if [ -e "/usr/lib/x86_64-linux-gnu/$lib" ]; then \
           ln -sf "/usr/lib/x86_64-linux-gnu/$lib" "/opt/casa-venv/lib/python3.12/site-packages/casatools/__casac__/lib/$lib"; \
         fi; \
       done \
    && chmod -R a+rX /opt/casa-venv /opt/uv-python

# CASA data from PyPI, Earth-rotation and leap-second tables from ASTRON; nothing from NRAO.
# The same step, with the reasons, is in images/apptainer/casa-base.def.
RUN printf 'measurespath = "/opt/casa-data"\ndatapath = ["/opt/casa-data"]\ndata_auto_update = False\nmeasures_auto_update = False\n' > /etc/casa/config.py \
    && uv pip install --no-cache --no-deps --target /opt/casadata-wheel casadata==2025.9.22 \
    && rm -rf /opt/casa-data \
    && mv /opt/casadata-wheel/casadata/__data__ /opt/casa-data \
    && rm -rf /opt/casadata-wheel \
    && /opt/casa-venv/bin/python -c "from casaconfig import measures_update; measures_update('/opt/casa-data', version='./WSRT_Measures_20261119-151507.ztar', measures_site='https://iers.astron.nl/', force=True)" \
    && grep -q 'WSRT_Measures_20261119-151507' /opt/casa-data/geodetic/readme.txt \
    && dirs="$(cd /opt/casa-data && ls -d */)" \
    && printf '# casadata wheel from PyPI\nversion : casadata-2025.9.22\ndate : 2025-09-22\n#\n# manifest\n%s\n' "$dirs" > /opt/casa-data/readme.txt \
    && chmod -R a+rX /opt/casa-data

RUN printf 'export PATH="/opt/casa-venv/bin:$PATH"\nexport CASASITECONFIG="${CASASITECONFIG:-/etc/casa/config.py}"\nexport TMPDIR="${TMPDIR:-/var/tmp}"\nexport MPLCONFIGDIR="${MPLCONFIGDIR:-/var/tmp/mplconfig}"\nexport OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"\nexport OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"\nexport MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"\nexport NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"\n' > /etc/profile.d/casa-venv.sh \
    && chmod 0644 /etc/profile.d/casa-venv.sh \
    && ln -sfn /opt/casa-venv/bin/python /usr/local/bin/python \
    && ln -sfn /opt/casa-venv/bin/python3 /usr/local/bin/python3 \
    && /usr/sbin/useradd -m -u 1000 -s /bin/bash analyst \
    && mkdir -p /root/.casa /home/analyst/.casa \
    && ln -sfn /opt/casa-data /root/.casa/data \
    && ln -sfn /opt/casa-data /home/analyst/.casa/data \
    && cp /etc/casa/config.py /root/.casa/config.py \
    && cp /etc/casa/config.py /home/analyst/.casa/config.py \
    && chown -R analyst:analyst /home/analyst/.casa /workspace \
    && chmod -R a+rX /opt/casa-data /opt/casa-venv /opt/uv-python /etc/casa \
    && command -v zstd >/dev/null \
    && cd /var/tmp && /opt/casa-venv/bin/python -c "import bdsf, casatools, casatasks, six; me = casatools.measures(); assert me.observatory('VLA')" \
    && rm -f /var/tmp/casa-*.log

# Stage 2: Non-tool EP agent image (opencode + run-step.sh; zero radio-analyst, zero radio-bench).
FROM ${EP_CASA_BASE_IMAGE} AS ep-agent-base

ARG OPENCODE_VERSION=1.19.5
ARG RADIO_ANALYST_SHA=unknown
ENV RADIO_ANALYST_SHA=${RADIO_ANALYST_SHA}

COPY run-step.sh /usr/local/bin/run-step.sh
RUN apt-get update && apt-get install -y --no-install-recommends unzip nodejs npm \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/radio-tools/scripts/plugin /opt/agent-tools \
    && cp /usr/local/bin/run-step.sh /opt/radio-tools/scripts/plugin/run-step.sh \
    && chmod 0755 /usr/local/bin/run-step.sh /opt/radio-tools/scripts/plugin/run-step.sh

RUN HOME=/opt/agent-tools OPENCODE_INSTALL_DIR=/opt/agent-tools/.opencode/bin \
        bash -c 'curl -fsSL https://opencode.ai/install | bash -s -- --version "$1"' _ "${OPENCODE_VERSION}" \
    && if [ -x /opt/agent-tools/.opencode/bin/opencode ]; then \
         ln -sfn /opt/agent-tools/.opencode/bin/opencode /usr/local/bin/opencode; \
       elif [ -x /opt/agent-tools/.local/bin/opencode ]; then \
         ln -sfn /opt/agent-tools/.local/bin/opencode /usr/local/bin/opencode; \
       fi \
    && chmod -R a+rX /opt/agent-tools /opt/radio-tools \
    && /usr/local/bin/opencode --version \
    && /opt/casa-venv/bin/python -c "import importlib.util; assert all(importlib.util.find_spec(m) is None for m in ('ms_inspect', 'ms_modify', 'ms_create', 'casa_tasks', 'radio_bench'))" \
    && rm -rf /tmp/opencode /root/.cache

WORKDIR /workspace
