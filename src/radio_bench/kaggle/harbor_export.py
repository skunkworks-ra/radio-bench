"""Track B single-container Harbor task exporter for Kaggle Benchmarks Partner Beta.

Exports any ``radio-bench`` task from ``suites/*/suite.toml`` into a standalone
Harbor ``1.0`` directory with:
- ``instruction.md`` (regular file, no symlinks)
- ``task.toml`` (validated via Harbor's ``TaskConfig``; ``agent.user = "analyst"``,
  ``verifier.user = "root"``)
- ``environment/Dockerfile`` (single-container, inheriting a public-registry-safe
  CASA base image with zero ``claude``/``opencode``/``radio_bench``/``radio-analyst``
  and staging ``input.ms`` into ``/workspace/input.ms`` owned by ``analyst``)
- ``solution/solve.sh`` + ``solution/solve.py``
- ``tests/`` (mounted by Harbor ONLY at verification time: reference bundle +
  vendored ``radio_bench`` grading package under ``tests/_grader/`` + ``test.sh``
  running with sanitized ``PATH``/``PYTHONPATH``/``HOME``).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import tomli_w

from radio_bench.build_tasks import (
    _build_runtime_env,
    _copy_regular_file,
    _ground_truth_with_input_retention,
    _hardlink_file,
    _hardlink_tree,
    _write_text_file,
    load_suite_tasks,
)
from radio_bench.config import BenchConfig, load_bench_config, resolve_repo_root
from radio_bench.grading.schema import loads_strict_json

DEFAULT_PUBLIC_BASE_IMAGE = "localhost/radio-bench-harbor-public-base:latest"


def _vendor_grader_package(tests_dir: Path, repo_root: Path) -> None:
    """Copy minimal ``radio_bench`` grading package into ``tests/_grader/radio_bench``."""
    src_pkg = repo_root / "src" / "radio_bench"
    dst_pkg = tests_dir / "_grader" / "radio_bench"
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True, exist_ok=True)

    # Lightweight __init__.py avoids importing Harbor/Podman CLI modules at grading time.
    _write_text_file(
        dst_pkg / "__init__.py",
        '"""Vendored radio_bench grading package for isolated Harbor verification."""\n',
    )
    _copy_regular_file(src_pkg / "config.py", dst_pkg / "config.py")
    shutil.copytree(
        src_pkg / "grading",
        dst_pkg / "grading",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _stage_ms_without_locks(src_ms: Path, dst_ms: Path) -> None:
    """Stage an MS directory cleanly via hardlinks where possible, excluding ``table.lock``."""
    _hardlink_tree(src_ms, dst_ms)
    for lock in dst_ms.rglob("table.lock"):
        lock.unlink(missing_ok=True)


def _render_single_container_dockerfile(
    base_image: str,
    *,
    has_calibrators_ms: bool,
) -> str:
    lines = [
        f"FROM {base_image}",
        "",
        "# Stage read-write visibility data into /workspace owned by non-root analyst.",
        "# Zero grading code, reference truth, or proprietary agent binaries exist in this image.",
        "COPY data/input.ms /workspace/input.ms",
    ]
    if has_calibrators_ms:
        lines.append("COPY data/calibrators.ms /workspace/calibrators.ms")
    lines.extend(
        [
            "RUN find /workspace -name 'table.lock' -delete \\",
            "    && chown -R 1000:1000 /workspace \\",
            "    && chmod -R u+rwX,go+rX /workspace",
            "",
            "WORKDIR /workspace",
            "",
        ]
    )
    return "\n".join(lines)


def _render_single_container_task_toml(spec: Any) -> dict[str, Any]:
    ver_cpus = spec.effective_verifier_cpus
    data: dict[str, Any] = {
        "version": "1.0",
        "metadata": {
            "task_id": spec.task_id,
            "suite": spec.suite,
            "suite_id": spec.suite_id or spec.suite,
            "split": spec.split,
            "stage": spec.stage,
            "stages": list(spec.stages) if spec.stages else [spec.stage],
            "difficulty": spec.difficulty,
            "category": spec.category,
            "tags": list(spec.tags),
        },
        "agent": {
            "user": "analyst",
            "timeout_sec": float(spec.agent_timeout_sec),
        },
        "environment": {
            "build_timeout_sec": 600.0,
            "cpus": int(spec.cpus),
            "memory_mb": int(spec.memory_mb),
            "storage_mb": 24576,
            "network_mode": "no-network",
        },
        "verifier": {
            "user": "root",
            "timeout_sec": float(spec.verifier_timeout_sec),
            "env": _build_runtime_env(str(ver_cpus)),
        },
    }
    try:
        from harbor.models.task.config import TaskConfig

        TaskConfig.model_validate(data)
    except ImportError:
        pass
    return data


def _render_sanitized_test_sh(module: str, verifier_cpus: int) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Sanitize environment against any agent-side PATH/PYTHONPATH/HOME tampering.\n"
        'export PATH="/opt/casa-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"\n'
        'export PYTHONPATH="/tests/_grader"\n'
        'export HOME="/root"\n'
        'export CASASITECONFIG="/etc/casa/config.py"\n'
        'export TMPDIR="/var/tmp"\n'
        'export MPLCONFIGDIR="/var/tmp/mplconfig"\n'
        f'export OMP_NUM_THREADS="{verifier_cpus}"\n'
        'export OMP_WAIT_POLICY="PASSIVE"\n'
        'export OPENBLAS_NUM_THREADS="1"\n'
        'export MKL_NUM_THREADS="1"\n'
        'export NUMEXPR_NUM_THREADS="1"\n'
        "mkdir -p /logs/verifier /var/tmp/mplconfig\n"
        f"/opt/casa-venv/bin/python -B -m {module} "
        "--workspace /workspace --tests-dir /tests --log-dir /logs/verifier\n"
    )


def export_harbor_task(
    task_id: str,
    out_root: Path,
    *,
    base_image: str = DEFAULT_PUBLIC_BASE_IMAGE,
    cfg: BenchConfig | None = None,
    data_root: Path | None = None,
    suites_dir: Path | None = None,
    override_input_ms: Path | None = None,
) -> Path:
    """Export one ``radio-bench`` task as a standalone single-container Harbor ``1.0`` task."""
    resolved_cfg = cfg if cfg is not None else load_bench_config()
    repo_root = resolve_repo_root()
    specs = load_suite_tasks(
        suites_dir=suites_dir,
        data_root=data_root,
        only_task_ids={task_id},
        cfg=resolved_cfg,
    )
    if not specs:
        raise ValueError(f"Task {task_id!r} not found in suites/*/suite.toml")
    spec = specs[0]

    task_dir = out_root.resolve() / task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    env_dir = task_dir / "environment"
    data_dir = env_dir / "data"
    sol_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"
    for d in (env_dir, data_dir, sol_dir, tests_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. instruction.md & task.toml
    _copy_regular_file(spec.effective_instruction_path, task_dir / "instruction.md")
    toml_dict = _render_single_container_task_toml(spec)
    _write_text_file(task_dir / "task.toml", tomli_w.dumps(toml_dict))

    # 2. environment/Dockerfile + staged MS data (zero grading/truth files)
    input_ms = override_input_ms.resolve() if override_input_ms else spec.input_ms
    _stage_ms_without_locks(input_ms, data_dir / "input.ms")
    has_cal = spec.input_calibrators_ms is not None and spec.input_calibrators_ms.is_dir()
    if has_cal and spec.input_calibrators_ms is not None:
        _stage_ms_without_locks(spec.input_calibrators_ms, data_dir / "calibrators.ms")
    _write_text_file(
        env_dir / "Dockerfile",
        _render_single_container_dockerfile(base_image, has_calibrators_ms=has_cal),
    )

    # 3. solution/solve.py + solve.sh
    _copy_regular_file(spec.effective_solve_path, sol_dir / "solve.py", mode=0o755)
    _write_text_file(
        sol_dir / "solve.sh",
        (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            '/opt/casa-venv/bin/python -B "${SCRIPT_DIR}/solve.py" --workspace /workspace\n'
        ),
        mode=0o755,
    )

    # 4. tests/ (reference bundle + vendored grader + sanitized test.sh)
    _vendor_grader_package(tests_dir, repo_root)
    if spec.grader == "guide":
        assert spec.reference_dir is not None
        _hardlink_tree(spec.reference_dir, tests_dir)
        _write_text_file(
            tests_dir / "task.json",
            json.dumps({"task_id": spec.task_id, "stage": spec.stage}, indent=2) + "\n",
        )
        module = "radio_bench.grading.guide.runner"
    else:
        assert spec.rubric_path is not None and spec.extract_config_json is not None
        _write_text_file(tests_dir / "extract_config.json", spec.extract_config_json)
        _copy_regular_file(spec.rubric_path, tests_dir / "rubric.json")
        gt_with_ret = _ground_truth_with_input_retention(spec, tests_dir / "rubric.json")
        if gt_with_ret is not None:
            _write_text_file(tests_dir / "ground_truth.json", gt_with_ret)
        else:
            # Verify strict JSON before staging.
            loads_strict_json(spec.ground_truth.read_text(encoding="utf-8"))
            _hardlink_file(spec.ground_truth, tests_dir / "ground_truth.json")
        for extra_name in spec.extra_test_files:
            _hardlink_file(spec.data_dir / extra_name, tests_dir / extra_name)
        if spec.ref_flags_file:
            src_flags = spec.data_dir / spec.ref_flags_file
            if src_flags.is_file() and not (tests_dir / "ref_flags.npz").exists():
                _hardlink_file(src_flags, tests_dir / "ref_flags.npz")
        if spec.true_target_vis_file:
            src_tvis = spec.data_dir / spec.true_target_vis_file
            if src_tvis.is_file() and not (tests_dir / "true_target_vis.npz").exists():
                _hardlink_file(src_tvis, tests_dir / "true_target_vis.npz")
        module = "radio_bench.grading.runner"

    _write_text_file(
        tests_dir / "test.sh",
        _render_sanitized_test_sh(module, int(spec.effective_verifier_cpus)),
        mode=0o755,
    )
    return task_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export radio-bench tasks into standalone single-container Harbor 1.0 layout."
    )
    ap.add_argument(
        "--task", action="append", required=True, help="Task ID to export (repeatable)."
    )
    ap.add_argument(
        "--out-dir", type=Path, required=True, help="Output directory for exported tasks."
    )
    ap.add_argument(
        "--base-image", default=DEFAULT_PUBLIC_BASE_IMAGE, help="Public Harbor base image."
    )
    ap.add_argument("--data-root", type=Path, default=None, help="Override radio-bench data_dir.")
    args = ap.parse_args(argv)

    exported = []
    for tid in args.task:
        p = export_harbor_task(
            tid,
            args.out_dir,
            base_image=args.base_image,
            data_root=args.data_root,
        )
        exported.append(str(p))
        print(f"Exported {tid} -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
