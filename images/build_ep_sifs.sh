#!/usr/bin/env bash
# Build linux/amd64 OCI images and Apptainer .sif containers for CHTC Execution Points.
# Resolves host paths and pack sources via radio_bench.config -- never uses /tmp.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT_INIT="$(cd "$SCRIPT_DIR/.." && pwd)"

ONLY_ARG="all"
PACK_ARG=""
OUT_DIR_ARG=""
CONFIG_ARG=""
WORK_DIR_ARG=""
DATA_DIR_ARG=""
RUNS_DIR_ARG=""
SKIP_SIF=0

usage() {
    cat <<'EOF'
Usage: build_ep_sifs.sh [options]

Options:
  --only <base|mcp|verifier|all>
                              Target image set to build (default: all)
  --pack <pack_id>            radio-analyst pack ID from bench.toml / bench.local.toml
  --out-dir <dir>             Output directory for .sif files (default: <work_dir>/sifs)
  --skip-sif                  Build linux/amd64 OCI images only; skip .sif conversion
  --config <path>             Explicit bench.toml path
  --work-dir <dir>            Override work_dir
  --data-dir <dir>            Override data_dir
  --runs-dir <dir>            Override runs_dir
  -h, --help                  Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --only)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --only" >&2
                exit 2
            fi
            ONLY_ARG="$2"
            shift 2
            ;;
        --only=*)
            ONLY_ARG="${1#--only=}"
            shift
            ;;
        --pack)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --pack" >&2
                exit 2
            fi
            PACK_ARG="$2"
            shift 2
            ;;
        --pack=*)
            PACK_ARG="${1#--pack=}"
            shift
            ;;
        --out-dir)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --out-dir" >&2
                exit 2
            fi
            OUT_DIR_ARG="$2"
            shift 2
            ;;
        --out-dir=*)
            OUT_DIR_ARG="${1#--out-dir=}"
            shift
            ;;
        --skip-sif)
            SKIP_SIF=1
            shift
            ;;
        --config)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --config" >&2
                exit 2
            fi
            CONFIG_ARG="$2"
            shift 2
            ;;
        --config=*)
            CONFIG_ARG="${1#--config=}"
            shift
            ;;
        --work-dir)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --work-dir" >&2
                exit 2
            fi
            WORK_DIR_ARG="$2"
            shift 2
            ;;
        --work-dir=*)
            WORK_DIR_ARG="${1#--work-dir=}"
            shift
            ;;
        --data-dir)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --data-dir" >&2
                exit 2
            fi
            DATA_DIR_ARG="$2"
            shift 2
            ;;
        --data-dir=*)
            DATA_DIR_ARG="${1#--data-dir=}"
            shift
            ;;
        --runs-dir)
            if [ "$#" -lt 2 ]; then
                echo "Missing value for --runs-dir" >&2
                exit 2
            fi
            RUNS_DIR_ARG="$2"
            shift 2
            ;;
        --runs-dir=*)
            RUNS_DIR_ARG="${1#--runs-dir=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ONLY_ARG" in
    base|mcp|verifier|all)
        ;;
    *)
        echo "Invalid --only value: ${ONLY_ARG} (expected base|mcp|verifier|all)" >&2
        exit 2
        ;;
esac

PYTHON_BIN="python"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 || ! PYTHONPATH="$REPO_ROOT_INIT/src:${PYTHONPATH:-}" "$PYTHON_BIN" -c "import radio_bench.config" >/dev/null 2>&1; then
    if [ -x "$REPO_ROOT_INIT/.pixi/envs/default/bin/python" ]; then
        PYTHON_BIN="$REPO_ROOT_INIT/.pixi/envs/default/bin/python"
    fi
fi

CFG_CMD=("$PYTHON_BIN" -m radio_bench.config --shell-env)
if [ -n "$CONFIG_ARG" ]; then
    CFG_CMD+=(--config "$CONFIG_ARG")
fi
if [ -n "$WORK_DIR_ARG" ]; then
    CFG_CMD+=(--work-dir "$WORK_DIR_ARG")
fi
if [ -n "$DATA_DIR_ARG" ]; then
    CFG_CMD+=(--data-dir "$DATA_DIR_ARG")
fi
if [ -n "$RUNS_DIR_ARG" ]; then
    CFG_CMD+=(--runs-dir "$RUNS_DIR_ARG")
fi
if [ -n "$PACK_ARG" ]; then
    CFG_CMD+=(--pack "$PACK_ARG")
fi
if [ "$ONLY_ARG" != "verifier" ]; then
    CFG_CMD+=(--materialize-pack)
fi

eval "$(PYTHONPATH="$REPO_ROOT_INIT/src:${PYTHONPATH:-}" "${CFG_CMD[@]}")"

CONTAINER_CLI="${CONTAINER_CLI:-docker}"
EP_PLATFORM="${EP_PLATFORM:-linux/amd64}"
APPTAINER_IMAGE="${APPTAINER_IMAGE:-docker.io/kaczmarj/apptainer:latest}"
OUT_DIR="${OUT_DIR_ARG:-$WORK_DIR/sifs}"

if ! command -v "$CONTAINER_CLI" >/dev/null 2>&1; then
    echo "Container CLI not found: ${CONTAINER_CLI}" >&2
    exit 1
fi

case "$OUT_DIR" in
    /tmp|/tmp/*|/private/tmp|/private/tmp/*)
        echo "Output directory must not reside under /tmp: ${OUT_DIR}" >&2
        exit 2
        ;;
esac

export TMPDIR="$CONTAINER_TMPDIR"
export CONTAINER_TMPDIR
export MPLCONFIGDIR
export CASASITECONFIG
export DOCKER_CONFIG
export DOCKER_HOST
export CONTAINER_CLI

BUILD_FLAGS=(--platform "$EP_PLATFORM")
if [ "$CONTAINER_CLI" = "podman" ]; then
    BUILD_FLAGS+=(--pull=missing)
elif [ "$CONTAINER_CLI" = "docker" ]; then
    export DOCKER_BUILDKIT=1
    export BUILDX_BUILDER=default
fi

mkdir -p "$CONTAINER_TMPDIR" "$MPLCONFIGDIR" "$OUT_DIR"

BUILD_PATHS=(src suites configs images bench.toml pyproject.toml README.md)
if [ -n "$(git -C "$REPO_ROOT" status --porcelain -- "${BUILD_PATHS[@]}")" ]; then
    echo "Uncommitted changes; commit before building:" >&2
    git -C "$REPO_ROOT" status --short -- "${BUILD_PATHS[@]}" >&2
    exit 1
fi
BENCH_SHA="$(git -C "$REPO_ROOT" rev-parse --short=7 HEAD)"
ANALYST_TAG="${RADIO_ANALYST_SHA:-none}"

STAGE_ROOT=""
cleanup() {
    if [ -n "$STAGE_ROOT" ] && [ -d "$STAGE_ROOT" ]; then
        rm -rf "$STAGE_ROOT"
    fi
}
trap cleanup EXIT

STAGE_ROOT="$(mktemp -d "$CONTAINER_TMPDIR/ep_sif_stage.XXXXXX")"

CASA_BASE_IMG="localhost/radio-bench-ep-casa-base:${BENCH_SHA}"
AGENT_BASE_IMG="localhost/radio-bench-ep-agent-base:${ANALYST_TAG}-${BENCH_SHA}"
AGENT_MCP_IMG="localhost/radio-bench-ep-agent-mcp:${ANALYST_TAG}-${BENCH_SHA}"
VERIFIER_IMG="localhost/radio-bench-ep-verifier:${BENCH_SHA}"

image_exists() {
    "$CONTAINER_CLI" image inspect "$1" >/dev/null 2>&1
}

build_casa_base() {
    if [ ! -d "$HOST_CASA_DATA" ]; then
        echo "HOST_CASA_DATA directory not found: ${HOST_CASA_DATA}" >&2
        exit 1
    fi
    echo "[build_ep_sifs] Staging CASA measures data from ${HOST_CASA_DATA}..."
    mkdir -p "$STAGE_ROOT/casa_ctx"
    cp -RL "$HOST_CASA_DATA" "$STAGE_ROOT/casa_ctx/casa-data"
    chmod -R a+rX "$STAGE_ROOT/casa_ctx/casa-data"

    echo "[build_ep_sifs] Building ${CASA_BASE_IMG} (${EP_PLATFORM})..."
    "$CONTAINER_CLI" build \
        "${BUILD_FLAGS[@]}" \
        --target ep-casa-base \
        -t "$CASA_BASE_IMG" \
        -f "$REPO_ROOT/images/ep-agent-base.Containerfile" \
        "$STAGE_ROOT/casa_ctx"

    rm -rf "$STAGE_ROOT/casa_ctx"
}

build_agent_base() {
    if [ -z "${RADIO_ANALYST_REPO:-}" ] || [ ! -d "${RADIO_ANALYST_REPO}" ]; then
        echo "RADIO_ANALYST_REPO directory not found: ${RADIO_ANALYST_REPO:-<unset>}" >&2
        exit 1
    fi
    echo "[build_ep_sifs] Staging run-step.sh at ${RADIO_ANALYST_SHA}..."
    mkdir -p "$STAGE_ROOT/agent_ctx"
    git -C "$RADIO_ANALYST_REPO" show "${RADIO_ANALYST_FULL_SHA}:scripts/plugin/run-step.sh" \
        > "$STAGE_ROOT/agent_ctx/run-step.sh"
    chmod 0755 "$STAGE_ROOT/agent_ctx/run-step.sh"

    echo "[build_ep_sifs] Building ${AGENT_BASE_IMG} (${EP_PLATFORM})..."
    "$CONTAINER_CLI" build \
        "${BUILD_FLAGS[@]}" \
        --target ep-agent-base \
        --build-arg "EP_CASA_BASE_IMAGE=${CASA_BASE_IMG}" \
        --build-arg "RADIO_ANALYST_SHA=${RADIO_ANALYST_SHA}" \
        -t "$AGENT_BASE_IMG" \
        -f "$REPO_ROOT/images/ep-agent-base.Containerfile" \
        "$STAGE_ROOT/agent_ctx"

    rm -rf "$STAGE_ROOT/agent_ctx"
}

build_agent_mcp() {
    if [ -z "${RADIO_ANALYST_REPO:-}" ] || [ ! -d "${RADIO_ANALYST_REPO}" ]; then
        echo "RADIO_ANALYST_REPO directory not found: ${RADIO_ANALYST_REPO:-<unset>}" >&2
        exit 1
    fi
    echo "[build_ep_sifs] Exporting radio-analyst pack ${PACK_ID} at ${RADIO_ANALYST_SHA} (${RADIO_ANALYST_FULL_SHA})..."
    mkdir -p "$STAGE_ROOT/mcp_ctx/radio-analyst-src"
    git -C "$RADIO_ANALYST_REPO" archive --format=tar "$RADIO_ANALYST_FULL_SHA" \
        | tar -xf - -C "$STAGE_ROOT/mcp_ctx/radio-analyst-src"
    rm -rf \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/.git" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/docs" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/design_docs" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/talk" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/tests" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/STATE.md" \
        "$STAGE_ROOT/mcp_ctx/radio-analyst-src/WORKLOG.md"
    chmod -R a+rX "$STAGE_ROOT/mcp_ctx/radio-analyst-src"
    cp "$REPO_ROOT/images/serve_mcp_sidecar.py" "$STAGE_ROOT/mcp_ctx/serve_mcp_sidecar.py"
    chmod 0755 "$STAGE_ROOT/mcp_ctx/serve_mcp_sidecar.py"

    echo "[build_ep_sifs] Building ${AGENT_MCP_IMG} (${EP_PLATFORM})..."
    "$CONTAINER_CLI" build \
        "${BUILD_FLAGS[@]}" \
        --build-arg "EP_AGENT_BASE_IMAGE=${AGENT_BASE_IMG}" \
        --build-arg "RADIO_ANALYST_SHA=${RADIO_ANALYST_SHA}" \
        --build-arg "PACK_ID=${PACK_ID}" \
        -t "$AGENT_MCP_IMG" \
        -f "$REPO_ROOT/images/ep-agent-mcp.Containerfile" \
        "$STAGE_ROOT/mcp_ctx"

    rm -rf "$STAGE_ROOT/mcp_ctx"
}

build_verifier() {
    echo "[build_ep_sifs] Staging radio-bench verifier sources..."
    mkdir -p "$STAGE_ROOT/verifier_ctx/radio-bench-src/configs"
    cp "$REPO_ROOT/pyproject.toml" "$STAGE_ROOT/verifier_ctx/radio-bench-src/pyproject.toml"
    cp -L "$REPO_ROOT/README.md" "$STAGE_ROOT/verifier_ctx/radio-bench-src/README.md"
    cp "$REPO_ROOT/bench.toml" "$STAGE_ROOT/verifier_ctx/radio-bench-src/bench.toml"
    cp "$REPO_ROOT/configs/models.toml" "$STAGE_ROOT/verifier_ctx/radio-bench-src/configs/models.toml"
    cp -rL "$REPO_ROOT/suites" "$STAGE_ROOT/verifier_ctx/radio-bench-src/suites"
    cp -r "$REPO_ROOT/src" "$STAGE_ROOT/verifier_ctx/radio-bench-src/src"
    chmod -R a+rX "$STAGE_ROOT/verifier_ctx/radio-bench-src"

    echo "[build_ep_sifs] Building ${VERIFIER_IMG} (${EP_PLATFORM})..."
    "$CONTAINER_CLI" build \
        "${BUILD_FLAGS[@]}" \
        --build-arg "EP_CASA_BASE_IMAGE=${CASA_BASE_IMG}" \
        -t "$VERIFIER_IMG" \
        -f "$REPO_ROOT/images/ep-verifier.Containerfile" \
        "$STAGE_ROOT/verifier_ctx"

    rm -rf "$STAGE_ROOT/verifier_ctx"
}

BUILT_SIFS=()

convert_to_sif() {
    local oci_img="$1"
    local sif_stem="$2"
    local sif_tag="$3"
    local sif_name="${sif_stem}-${sif_tag}.sif"
    local tar_name="${sif_stem}-${sif_tag}.tar"
    local sif_work="$STAGE_ROOT/sif_work"

    if [ "$SKIP_SIF" -eq 1 ]; then
        echo "[build_ep_sifs] --skip-sif set; skipping conversion for ${oci_img}"
        return 0
    fi

    rm -rf "$sif_work"
    mkdir -p "$sif_work/apptainer_tmp" "$sif_work/apptainer_cache"

    echo "[build_ep_sifs] Saving ${oci_img} to OCI archive..."
    "$CONTAINER_CLI" save -o "$sif_work/$tar_name" "$oci_img"

    if command -v apptainer >/dev/null 2>&1 && [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
        echo "[build_ep_sifs] Converting ${tar_name} -> ${sif_name} via host apptainer..."
        APPTAINER_TMPDIR="$sif_work/apptainer_tmp" \
        APPTAINER_CACHEDIR="$sif_work/apptainer_cache" \
            apptainer build --force "$sif_work/$sif_name" "docker-archive://$sif_work/$tar_name"
    else
        echo "[build_ep_sifs] Converting ${tar_name} -> ${sif_name} via ${APPTAINER_IMAGE} (${EP_PLATFORM})..."
        "$CONTAINER_CLI" run --rm --privileged \
            --platform "$EP_PLATFORM" \
            --entrypoint apptainer \
            -e APPTAINER_TMPDIR=/work/apptainer_tmp \
            -e APPTAINER_CACHEDIR=/work/apptainer_cache \
            -v "$sif_work:/work" \
            "$APPTAINER_IMAGE" \
            build --force "/work/$sif_name" "docker-archive:///work/$tar_name"
    fi

    mv -f "$sif_work/$sif_name" "$OUT_DIR/$sif_name"
    chmod 0644 "$OUT_DIR/$sif_name"
    rm -rf "$sif_work"
    BUILT_SIFS+=("$OUT_DIR/$sif_name")
}

case "$ONLY_ARG" in
    base)
        build_casa_base
        build_agent_base
        convert_to_sif "$AGENT_BASE_IMG" "rb-agent-base" "$ANALYST_TAG"
        ;;
    mcp)
        if ! image_exists "$AGENT_BASE_IMG"; then
            if ! image_exists "$CASA_BASE_IMG"; then
                build_casa_base
            fi
            build_agent_base
        fi
        build_agent_mcp
        convert_to_sif "$AGENT_MCP_IMG" "rb-agent-mcp" "$ANALYST_TAG"
        ;;
    verifier)
        if ! image_exists "$CASA_BASE_IMG"; then
            build_casa_base
        fi
        build_verifier
        convert_to_sif "$VERIFIER_IMG" "rb-verifier" "$BENCH_SHA"
        ;;
    all)
        build_casa_base
        build_agent_base
        convert_to_sif "$AGENT_BASE_IMG" "rb-agent-base" "$ANALYST_TAG"
        build_agent_mcp
        convert_to_sif "$AGENT_MCP_IMG" "rb-agent-mcp" "$ANALYST_TAG"
        build_verifier
        convert_to_sif "$VERIFIER_IMG" "rb-verifier" "$BENCH_SHA"
        ;;
esac

if [ "${#BUILT_SIFS[@]}" -gt 0 ]; then
    echo "[build_ep_sifs] Built SIF artifacts:"
    for sif in "${BUILT_SIFS[@]}"; do
        if command -v sha256sum >/dev/null 2>&1; then
            digest="$(sha256sum "$sif" | awk '{print $1}')"
        else
            digest="$(shasum -a 256 "$sif" | awk '{print $1}')"
        fi
        size="$(du -h "$sif" | awk '{print $1}')"
        echo "  ${sif} (${size}, sha256=${digest})"
    done
fi

echo "[build_ep_sifs] DONE."
