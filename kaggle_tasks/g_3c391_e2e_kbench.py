# %%
"""Kaggle Benchmarks Track A task: Real VLA 3C391 End-to-End Full-Stokes Reduction (g_3c391_e2e)."""

# %%
# Uncomment on Kaggle when installing dependencies at runtime:
# !pip install -q "casatools==6.7.6.14" "casatasks==6.7.6.14" "casadata>=2025.9.0"

# %%
import os
from pathlib import Path

import kaggle_benchmarks as kbench

from radio_bench.kaggle.tasks import execute_radio_bench_kbench_task

# %%
TASK_ID = "g_3c391_e2e"
GRADER = "guide"
MAX_TOOL_ROUNDS = int(os.environ.get("RADIO_BENCH_MAX_TOOL_ROUNDS", "140"))


def _resolve_task_paths() -> tuple[Path, Path, Path]:
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir() and not os.environ.get("RADIO_BENCH_LOCAL_DATA_DIR"):
        data_root = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_DATA_DIR",
                str(kaggle_in / "radio-bench-3c391-raw"),
            )
        )
        tests_dir = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_TESTS_DIR",
                str(kaggle_in / "radio-bench-3c391-guide-ref"),
            )
        )
        instruction_path = data_root / "instruction.md"
        seed_candidates = [
            data_root / "3c391_ctm_mosaic_10s_spw0.ms.tgz",
            data_root / "g3c391_raw.tar.zst",
            data_root / "input.ms.tar.zst",
            data_root / "input.ms",
        ]
        seed_ms = next((p for p in seed_candidates if p.exists()), seed_candidates[-1])
        return instruction_path, seed_ms, tests_dir

    repo_root = Path(os.environ.get("RADIO_BENCH_REPO_ROOT", ".")).resolve()
    seed_ms = Path(
        os.environ.get(
            "RADIO_BENCH_LOCAL_DATA_DIR",
            str(repo_root / "data" / "guide_3c391_checkpoints" / "raw" / "input.ms"),
        )
    ).resolve()
    tests_dir = Path(
        os.environ.get(
            "RADIO_BENCH_LOCAL_TESTS_DIR",
            str(repo_root / "data" / "guide_3c391_reference"),
        )
    ).resolve()
    instruction_path = repo_root / "task_specs" / "g_3c391_e2e" / "instruction.md"
    return instruction_path, seed_ms, tests_dir


# %%
@kbench.task(
    name="g_3c391_e2e",
    description=(
        "VLA C-band 3C391 end-to-end full-polarization (Stokes I, Q, U, V) continuum mosaic "
        "reduction from raw input.ms to calibrated visibilities and mosaic_target.image/.pb."
    ),
)
def g_3c391_e2e(llm) -> float:
    instruction_path, seed_ms, tests_dir = _resolve_task_paths()
    casa_python = os.environ.get("RADIO_BENCH_CASA_PYTHON") or None
    casa_data = os.environ.get("RADIO_BENCH_CASA_DATA_DIR")
    return execute_radio_bench_kbench_task(
        llm,
        task_id=TASK_ID,
        grader=GRADER,
        instruction_text=instruction_path.read_text(encoding="utf-8"),
        seed_ms=seed_ms,
        tests_dir=tests_dir,
        max_tool_rounds=MAX_TOOL_ROUNDS,
        casa_python=casa_python,
        casa_data_dir=Path(casa_data) if casa_data else None,
        link_slash_workspace=Path("/kaggle/input").is_dir(),
        tool_timeout_sec=1800.0,
        grade_timeout_sec=2400.0,
    )


# %%
if os.environ.get("RADIO_BENCH_KBENCH_SKIP_AUTO_RUN", "") != "1":
    g_3c391_e2e.run(kbench.llm)
