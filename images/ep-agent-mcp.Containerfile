# Apptainer-ready linux/amd64 tool-arm EP agent image.
# Keeps radio-analyst packages strictly under /opt/mcp/site-packages so the outer
# namespace runs serve-mcp-sidecar.py via PYTHONPATH while opencode's unshare mount
# namespace masks /opt/mcp and cannot import ms_inspect/ms_modify/ms_create/casa_tasks.
ARG EP_AGENT_BASE_IMAGE=localhost/radio-bench-ep-agent-base:latest

FROM ${EP_AGENT_BASE_IMAGE}

ARG RADIO_ANALYST_SHA=unknown
ARG PACK_ID=ra_local

LABEL org.radio-bench.radio-analyst-sha="${RADIO_ANALYST_SHA}" \
      org.radio-bench.pack-id="${PACK_ID}"

ENV ANALYST_REV=${RADIO_ANALYST_SHA} \
    RADIO_ANALYST_SHA=${RADIO_ANALYST_SHA} \
    RADIO_BENCH_PACK_ID=${PACK_ID}

RUN uv pip install --no-cache --python /opt/casa-venv/bin/python \
        "mcp[cli]>=1.0,<2" \
        "bokeh>=3.4" \
    && mkdir -p /opt/mcp/site-packages /opt/mcp/radio-analyst

COPY radio-analyst-src /opt/mcp/radio-analyst
COPY serve_mcp_sidecar.py /usr/local/bin/serve-mcp-sidecar.py

RUN uv pip install --no-cache --no-deps \
        --python /opt/casa-venv/bin/python \
        --target /opt/mcp/site-packages \
        /opt/mcp/radio-analyst \
    && chmod 0755 /usr/local/bin/serve-mcp-sidecar.py \
    && chmod -R a+rX /opt/casa-venv /opt/mcp \
    && test ! -e /opt/casa-venv/bin/ms-inspect \
    && test ! -e /opt/casa-venv/bin/ms-modify \
    && test ! -e /opt/casa-venv/bin/ms-create \
    && test -d /opt/mcp/radio-analyst/.claude/skills/casa-docs \
    && (! grep -q RADIO_ANALYST_ROOT /opt/mcp/site-packages/ms_inspect/tools/casa_task_spec.py 2>/dev/null || test -d /opt/mcp/radio-analyst/.claude/skills/casa-docs/tasks) \
    && /opt/casa-venv/bin/python -c "import importlib.util; assert all(importlib.util.find_spec(m) is None for m in ('ms_inspect', 'ms_modify', 'ms_create', 'casa_tasks', 'radio_bench'))" \
    && PYTHONPATH=/opt/mcp/site-packages /opt/casa-venv/bin/python -c "import ms_inspect.server, ms_modify.server, ms_create.server, casa_tasks"

WORKDIR /workspace
