# %%
"""Kaggle Benchmarks Track A canary task: Synthetic VLA Continuum Triage (s1_inspect).

Push with:
    kaggle b t push s1-inspect -f kaggle_tasks/s1_inspect_kbench.py \\
        -d <owner>/radio-bench-synth-s1-inspect \\
        -d <owner>/radio-bench-synth-s1-inspect-ref \\
        -d <owner>/radio-bench-casa-data
"""

# %%
# Uncomment on Kaggle when installing dependencies at runtime:
# !pip install -q "casatools==6.7.6.14" "casatasks==6.7.6.14" "casadata>=2025.9.0" "astropy>=6.0" "pydantic>=2.0"

# %%
import os
from pathlib import Path

import kaggle_benchmarks as kbench

from radio_bench.kaggle.tasks import execute_radio_bench_kbench_task

# %%
TASK_ID = "s1_inspect"
GRADER = "rubric"
MAX_TOOL_ROUNDS = int(os.environ.get("RADIO_BENCH_MAX_TOOL_ROUNDS", "40"))


def _resolve_task_paths() -> tuple[Path, Path, Path]:
    """Locate instruction.md, seed input.ms (or archive), and verifier tests dir."""
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir() and not os.environ.get("RADIO_BENCH_LOCAL_DATA_DIR"):
        data_root = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_DATA_DIR",
                str(kaggle_in / "radio-bench-synth-s1-inspect"),
            )
        )
        tests_dir = Path(
            os.environ.get(
                "RADIO_BENCH_KAGGLE_TESTS_DIR",
                str(kaggle_in / "radio-bench-synth-s1-inspect-ref"),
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
        return instruction_path, seed_ms, tests_dir

    repo_root = Path(os.environ.get("RADIO_BENCH_REPO_ROOT", ".")).resolve()
    data_dir = Path(
        os.environ.get(
            "RADIO_BENCH_LOCAL_DATA_DIR", str(repo_root / "data" / "synth" / "s1_inspect")
        )
    ).resolve()
    tests_dir = Path(os.environ.get("RADIO_BENCH_LOCAL_TESTS_DIR", str(data_dir))).resolve()
    instruction_path = repo_root / "task_specs" / "s1_inspect" / "instruction.md"
    return instruction_path, data_dir / "input.ms", tests_dir


# %%
@kbench.task(
    name="s1_inspect",
    description=(
        "Synthetic VLA D-config C-band continuum triage: identify calibrator/target roles, "
        "dead antenna, and bandpass minimum elevation from input.ms."
    ),
)
def s1_inspect(llm) -> float:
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
    )


# %%
if os.environ.get("RADIO_BENCH_KBENCH_SKIP_AUTO_RUN", "") != "1":
    s1_inspect.run(kbench.llm)
