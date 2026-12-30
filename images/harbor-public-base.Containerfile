# Public-registry-safe base image for Track B (Kaggle Benchmarks Partner / Harbor Beta).
#
# Key guarantees:
# 1. Zero proprietary binaries (NO claude, NO opencode) -- Harbor installs its own harness.
# 2. Zero grading or MCP code (NO radio_bench, NO radio-analyst) -- tests/ mounts grader only at verify time.
# 3. NRAO-independent offline CASA measures/rundata:
#    - CASA_DATA_SOURCE=pypi  (default): `casadata` from PyPI plus Earth-rotation tables from ASTRON,
#      requiring zero connectivity to go.nrao.edu.
#    - CASA_DATA_SOURCE=local: copies a pre-staged `casa-data/` directory from the build context.
ARG CASA_DATA_SOURCE=pypi

FROM docker.io/library/debian:trixie-slim AS casa-core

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
    PATH="/opt/casa-venv/bin:/usr/local/bin:/usr/bin:/bin"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git bash xz-utils tar zstd procps util-linux \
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
        "pandas>=2.1" \
        "matplotlib>=3.8" \
        "pillow>=10.0" \
        "pyyaml>=6.0" \
        "pydantic>=2.0" \
        "tomli-w>=1.0" \
    && for lib in libssl.so.3 libldap.so.2 liblber.so.2 libcurl.so.4; do \
         if [ -e "/usr/lib/x86_64-linux-gnu/$lib" ]; then \
           ln -sf "/usr/lib/x86_64-linux-gnu/$lib" "/opt/casa-venv/lib/python3.12/site-packages/casatools/__casac__/lib/$lib"; \
         fi; \
       done \
    && chmod -R a+rX /opt/casa-venv /opt/uv-python

FROM casa-core AS casa-data-pypi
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

FROM casa-core AS casa-data-local
COPY casa-data /opt/casa-data

FROM casa-data-${CASA_DATA_SOURCE} AS harbor-public-base

ENV PATH="/opt/casa-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

RUN printf 'measurespath = "/opt/casa-data"\ndatapath = ["/opt/casa-data"]\ndata_auto_update = False\nmeasures_auto_update = False\n' > /etc/casa/config.py \
    && chmod 0644 /etc/casa/config.py \
    && ln -sfn /opt/casa-venv/bin/python /usr/local/bin/python \
    && ln -sfn /opt/casa-venv/bin/python3 /usr/local/bin/python3 \
    && /usr/sbin/useradd -m -u 1000 -s /bin/bash analyst \
    && mkdir -p /root/.casa /home/analyst/.casa \
    && ln -sfn /opt/casa-data /root/.casa/data \
    && ln -sfn /opt/casa-data /home/analyst/.casa/data \
    && cp /etc/casa/config.py /root/.casa/config.py \
    && cp /etc/casa/config.py /home/analyst/.casa/config.py \
    && chown -R analyst:analyst /home/analyst/.casa /workspace \
    && chmod -R a+rX /etc/casa \
    && cd /var/tmp \
    && /opt/casa-venv/bin/python -c "import ssl, urllib.request, casatools, casatasks; me = casatools.measures(); assert me.observatory('VLA')" \
    && /opt/casa-venv/bin/python -c "import importlib.util; assert all(importlib.util.find_spec(m) is None for m in ('radio_bench', 'ms_inspect', 'ms_modify', 'ms_create'))" \
    && test ! -e /usr/local/bin/claude \
    && test ! -e /usr/local/bin/opencode \
    && rm -f /var/tmp/casa-*.log

WORKDIR /workspace
