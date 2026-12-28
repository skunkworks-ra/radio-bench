# %%
"""Kaggle Benchmarks Track A task: Synthetic VLA Continuum Calibration (s1_calibrate)."""

# %%
# Uncomment on Kaggle when installing dependencies at runtime:
# !pip install -q "casatools==6.7.6.14" "casatasks==6.7.6.14" "casadata>=2025.9.0" "astropy>=6.0" "pydantic>=2.0"

# %%
import os
from pathlib import Path

import kaggle_benchmarks as kbench

from radio_bench.kaggle.tasks import execute_radio_bench_kbench_task

# %%
TASK_ID = "s1_calibrate"
GRADER = "rubric"
MAX_TOOL_ROUNDS = int(os.environ.get("RADIO_BENCH_MAX_TOOL_ROUNDS", "60"))


def _resolve_task_paths() -> tuple[Path, Path, Path | None, Path]:
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir() and not os.environ.get("RADIO_BENCH_LOCAL_DATA_DIR"):
        data_root = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_DATA_DIR",
                str(kaggle_in / "radio-bench-synth-s1-calibrate"),
            )
        )
        tests_dir = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_TESTS_DIR",
                str(kaggle_in / "radio-bench-synth-s1-calibrate-ref"),
            )
        )
        instruction_path = data_root / "instruction.md"
        seed_candidates = [
            data_root / "input.ms.tar.zst",
            data_root / "input.ms.tgz",
            data_root / "input.ms.tar.gz",
            data_root / "input.ms",
        ]
        seed_ms = next((p for p in seed_candidates if p.exists()), seed_candidates[-1])
        cal_candidates = [
            data_root / "calibrators.ms.tar.zst",
            data_root / "calibrators.ms.tgz",
            data_root / "calibrators.ms",
        ]
        cal_ms = next((p for p in cal_candidates if p.exists()), None)
        return instruction_path, seed_ms, cal_ms, tests_dir

    repo_root = Path(os.environ.get("RADIO_BENCH_REPO_ROOT", ".")).resolve()
    data_dir = Path(
        os.environ.get(
            "RADIO_BENCH_LOCAL_DATA_DIR", str(repo_root / "data" / "synth" / "s1_calibrate")
        )
    ).resolve()
    tests_dir = Path(os.environ.get("RADIO_BENCH_LOCAL_TESTS_DIR", str(data_dir))).resolve()
    instruction_path = repo_root / "task_specs" / "s1_calibrate" / "instruction.md"
    cal_ms = data_dir / "calibrators.ms"
    return instruction_path, data_dir / "input.ms", cal_ms if cal_ms.exists() else None, tests_dir


# %%
@kbench.task(
    name="s1_calibrate",
    description=(
        "Synthetic VLA D-config continuum calibration: solve delay, bandpass, complex gain, "
        "bootstrap phase calibrator flux scale, and write CORRECTED_DATA to input.ms."
    ),
)
def s1_calibrate(llm) -> float:
    instruction_path, seed_ms, cal_ms, tests_dir = _resolve_task_paths()
    casa_python = os.environ.get("RADIO_BENCH_CASA_PYTHON") or None
    casa_data = os.environ.get("RADIO_BENCH_CASA_DATA_DIR")
    return execute_radio_bench_kbench_task(
        llm,
        task_id=TASK_ID,
        grader=GRADER,
        instruction_text=instruction_path.read_text(encoding="utf-8"),
        seed_ms=seed_ms,
        seed_calibrators_ms=cal_ms,
        tests_dir=tests_dir,
        max_tool_rounds=MAX_TOOL_ROUNDS,
        casa_python=casa_python,
        casa_data_dir=Path(casa_data) if casa_data else None,
        link_slash_workspace=Path("/kaggle/input").is_dir(),
    )


# %%
if os.environ.get("RADIO_BENCH_KBENCH_SKIP_AUTO_RUN", "") != "1":
    s1_calibrate.run(kbench.llm)
