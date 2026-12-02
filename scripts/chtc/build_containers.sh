#!/bin/bash
# Cluster job: build casa-base, then the three containers.
# HTCondor sends any finished output even when the job fails, so the containers are built in
# work/ and get their output names only after all of them are done.
set -euo pipefail
ANALYST_FULL_SHA=$1 ANALYST_SHA=$2 BENCH_FULL_SHA=$3 PACK_ID=$4
export APPTAINER_TMPDIR=$PWD/apptainer_tmp APPTAINER_CACHEDIR=$PWD/apptainer_cache TMPDIR=$PWD/apptainer_tmp
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" work
rm -f agent-base.sif agent-mcp.sif verifier.sif
cp ./*.def work/
cd work

build() {
    echo "== $1 $(date -u +%T)"
    local start=$SECONDS
    apptainer build \
        --build-arg ANALYST_FULL_SHA="$ANALYST_FULL_SHA" --build-arg ANALYST_SHA="$ANALYST_SHA" \
        --build-arg BENCH_FULL_SHA="$BENCH_FULL_SHA" --build-arg PACK_ID="$PACK_ID" \
        --warn-unused-build-args "$1.sif" "$1.def" > "$1.log" 2>&1 || { tail -60 "$1.log"; exit 1; }
    echo "$1 built in $((SECONDS - start)) s, folder now $(du -sm .. | cut -f1) MB"
    ls -l "$1.sif"
}

build casa-base
build agent-base
build agent-mcp
build verifier
sha256sum agent-base.sif agent-mcp.sif verifier.sif
mv agent-base.sif agent-mcp.sif verifier.sif ..
echo BUILD_OK
