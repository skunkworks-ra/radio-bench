"""Helpers for wiring radio-bench tasks into ``kaggle_benchmarks`` (``@kbench.task``)."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from radio_bench.kaggle.runtime import (
    GraderKind,
    WorkspaceSession,
    build_workspace_tools,
    grade_workspace_subprocess,
)


def _get_tool_limit_exception() -> type[BaseException]:
    try:
        from kaggle_benchmarks.tools.base import ToolInvocationLimitExhausted

        return ToolInvocationLimitExhausted
    except Exception:
        return RuntimeError


def execute_radio_bench_kbench_task(
    llm: Any,
    *,
    task_id: str,
    grader: GraderKind,
    instruction_text: str,
    seed_ms: Path,
    tests_dir: Path,
    seed_calibrators_ms: Path | None = None,
    max_tool_rounds: int = 40,
    casa_python: str | None = None,
    casa_data_dir: Path | None = None,
    scratch_base: Path | None = None,
    link_slash_workspace: bool = False,
    omp_threads: int = 4,
    tool_timeout_sec: float = 300.0,
    grade_timeout_sec: float = 1200.0,
) -> float:
    """Run one ``radio-bench`` task through a ``kbench`` LLM actor and grade it cleanly.

    Catches ``ToolInvocationLimitExhausted`` so partial workspaces are still graded
    physically instead of crashing the benchmark run. Returns a finite float in
    ``[0.0, 1.0]`` without printing or recording any ground-truth values.
    """
    tool_limit_exc = _get_tool_limit_exception()

    with WorkspaceSession(
        seed_ms=seed_ms,
        task_id=task_id,
        seed_calibrators_ms=seed_calibrators_ms,
        scratch_base=scratch_base,
        link_slash_workspace=link_slash_workspace,
    ) as ws:
        tools = build_workspace_tools(
            ws,
            casa_python=casa_python,
            casa_data_dir=casa_data_dir,
            omp_threads=omp_threads,
            default_timeout_sec=tool_timeout_sec,
        )
        prompt = (
            instruction_text.strip()
            + "\n\n## Tool Environment Notes\n"
            + "- Use the provided workspace tools (`list_workspace_files`, `read_workspace_file`, "
            + "`write_workspace_file`, `run_casa_python`) to inspect `/workspace/input.ms` and "
            + "write all deliverables into `/workspace`.\n"
            + "- Always close CASA table/image handles in `try / finally` blocks so zero "
            + "`table.lock` files remain.\n"
        )

        with contextlib.suppress(tool_limit_exc):
            llm.prompt(
                prompt,
                tools=tools,
                extra_api_params={"max_tool_rounds": max_tool_rounds},
            )

        reward = grade_workspace_subprocess(
            grader=grader,
            ws=ws,
            tests_dir=tests_dir,
            casa_python=casa_python,
            casa_data_dir=casa_data_dir,
            scratch_base=scratch_base,
            omp_threads=omp_threads,
            timeout_sec=grade_timeout_sec,
        )

    try:
        import kaggle_benchmarks as kbench

        kbench.assertions.assert_true(
            0.0 <= reward <= 1.0,
            expectation="Normalized physical reward is finite and within [0.0, 1.0].",
        )
    except Exception:
        pass

    return float(reward)
