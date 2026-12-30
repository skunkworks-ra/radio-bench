"""Tests for Track A (Kaggle Benchmarks kbench SDK) and Track B (Harbor export).

Runs under both:
- `pixi run test-unit` (path-jail, offline CASA config, oracle parity, Track B Harbor export)
- `/mnt/fast/radio-bench/kaggle_venv/bin/pytest tests/test_kaggle_adapter.py`
  (adds full `@kbench.task` + real `native_tool_agent` mocked-LLM contract & `*.run.json` tests).
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import pytest

from radio_bench.config import load_bench_config, resolve_repo_root
from radio_bench.grading.schema import SuiteManifest
from radio_bench.kaggle.runtime import (
    WorkspaceSession,
    build_workspace_tools,
    check_no_active_locks,
    ensure_casa_site_config,
    grade_workspace_subprocess,
    resolve_scratch_base,
)
from radio_bench.kaggle.tasks import execute_radio_bench_kbench_task

HAS_KBENCH = importlib.util.find_spec("kaggle_benchmarks") is not None
HAS_HARBOR = importlib.util.find_spec("harbor") is not None


def _resolve_casa_python() -> str | None:
    """Find a Python interpreter with casatools + casatasks installed."""
    env_py = os.environ.get("RADIO_BENCH_CASA_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if importlib.util.find_spec("casatools") is not None:
        return sys.executable
    repo_root = resolve_repo_root()
    pixi_py = repo_root / ".pixi" / "envs" / "default" / "bin" / "python"
    if pixi_py.is_file():
        return str(pixi_py)
    return None


def _make_non_tmp_scratch(name: str) -> Path:
    base = resolve_scratch_base()
    d = Path(tempfile.mkdtemp(prefix=f"test_{name}_", dir=str(base)))
    return d


def _synth_s1_inspect_paths() -> tuple[Path, Path, Path] | None:
    cfg = load_bench_config()
    ms = cfg.data_dir / "synth" / "s1_inspect" / "input.ms"
    gt = cfg.data_dir / "synth" / "s1_inspect" / "ground_truth.json"
    if not (ms.is_dir() and gt.is_file()):
        return None
    repo = resolve_repo_root()
    return ms, cfg.data_dir / "synth" / "s1_inspect", repo / "task_specs" / "s1_inspect"


def _g3c391_inspect_paths() -> tuple[Path, Path, Path] | None:
    cfg = load_bench_config()
    ms = cfg.data_dir / "guide_3c391_checkpoints" / "raw" / "input.ms"
    ref = cfg.data_dir / "guide_3c391_reference"
    if not (ms.is_dir() and (ref / "reference.json").is_file()):
        return None
    repo = resolve_repo_root()
    return ms, ref, repo / "task_specs" / "g_3c391_inspect"


def _build_rubric_tests_dir(task_id: str, dest: Path) -> Path:
    """Compile a minimal tests_dir for a synth_vla_d rubric task without requiring Harbor."""
    cfg = load_bench_config()
    repo = resolve_repo_root()
    suite_dir = repo / "suites" / "synth_vla_d"
    manifest = SuiteManifest.model_validate(
        tomllib.loads((suite_dir / "suite.toml").read_text(encoding="utf-8"))
    )
    tspec = manifest.tasks[task_id]
    extract_cfg = manifest.to_extract_config(task_id)
    tests_dir = dest / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "extract_config.json").write_text(
        json.dumps(extract_cfg.model_dump(mode="json"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(suite_dir / str(tspec.rubric), tests_dir / "rubric.json")
    shutil.copy2(cfg.data_dir / str(tspec.ground_truth), tests_dir / "ground_truth.json")
    return tests_dir


# ---------------------------------------------------------------------------
# 1. Path-jail & offline CASA config tests (always run, fast, zero CASA needed)
# ---------------------------------------------------------------------------


def test_offline_casa_site_config_disables_nrao_autoupdate() -> None:
    scratch = _make_non_tmp_scratch("casacfg")
    try:
        fake_data = scratch / "fake_casa_data"
        (fake_data / "geodetic").mkdir(parents=True)
        cfg_file = ensure_casa_site_config(scratch / "cfg", casa_data_dir=fake_data)
        text = cfg_file.read_text(encoding="utf-8")
        assert "data_auto_update = False" in text
        assert "measures_auto_update = False" in text
        assert str(fake_data.resolve()) in text
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_workspace_tools_enforce_path_jail() -> None:
    scratch = _make_non_tmp_scratch("jail")
    try:
        ws = scratch / "workspace"
        ws.mkdir()
        secret = scratch / "secret_truth.json"
        secret.write_text('{"flux_calibrator": "TOP_SECRET"}\n', encoding="utf-8")

        tools = {fn.__name__: fn for fn in build_workspace_tools(ws, casa_python=sys.executable)}

        # In-workspace write & read via /workspace alias works
        msg = tools["write_workspace_file"]("/workspace/notes.txt", "hello")
        assert "notes.txt" in msg
        assert tools["read_workspace_file"]("notes.txt") == "hello"
        assert "notes.txt" in tools["list_workspace_files"]("/workspace")

        # Parent traversal and absolute escape are blocked
        with pytest.raises(PermissionError):
            tools["read_workspace_file"]("../secret_truth.json")
        with pytest.raises(PermissionError):
            tools["read_workspace_file"](str(secret))
        with pytest.raises(PermissionError):
            tools["list_workspace_files"]("/kaggle/input")
        with pytest.raises(PermissionError):
            tools["write_workspace_file"]("../pwn.txt", "bad")

        # Forbidden reference/kaggle paths in run_casa_python are blocked
        with pytest.raises(PermissionError):
            tools["run_casa_python"]("print(open('/kaggle/input/ref/reference.json').read())")
        with pytest.raises(PermissionError):
            tools["run_casa_python"]("print(open('/tests/ground_truth.json').read())")
        with pytest.raises(PermissionError):
            tools["run_casa_python"]("x = 'cal_summary.npz'")

        # Benign snippet runs inside workspace
        out = tools["run_casa_python"]("import os; print('OK', os.path.exists('notes.txt'))")
        assert "exit_code=0" in out
        assert "OK True" in out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. Oracle parity (0 LLM tokens) + zero truth leakage + lock hygiene
# ---------------------------------------------------------------------------


def test_oracle_parity_s1_inspect_subprocess_grader(capsys: pytest.CaptureFixture[str]) -> None:
    casa_py = _resolve_casa_python()
    paths = _synth_s1_inspect_paths()
    if casa_py is None or paths is None:
        pytest.skip("Requires local CASA and synth/s1_inspect dataset")
    seed_ms, _data_dir, spec_dir = paths

    scratch = _make_non_tmp_scratch("oracle_s1")
    try:
        tests_dir = _build_rubric_tests_dir("s1_inspect", scratch / "export")
        with WorkspaceSession(seed_ms, task_id="s1_inspect", scratch_base=scratch) as ws:
            proc = subprocess.run(
                [casa_py, "-B", str(spec_dir / "solve.py"), "--workspace", str(ws)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"solve.py failed: {proc.stderr}"
            assert check_no_active_locks(ws) == []

            reward = grade_workspace_subprocess(
                "rubric",
                ws,
                tests_dir,
                casa_python=casa_py,
                scratch_base=scratch,
            )
            assert reward == pytest.approx(1.0, abs=1e-6)
            ws_dir_check = ws

        # Scratch workspace cleaned up in finally
        assert not ws_dir_check.exists()
        captured = capsys.readouterr()
        assert "J1331+3030" not in captured.out
        assert "SYNTH_MOSAIC_P1" not in captured.out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_oracle_parity_g3c391_inspect_subprocess_grader(capsys: pytest.CaptureFixture[str]) -> None:
    casa_py = _resolve_casa_python()
    paths = _g3c391_inspect_paths()
    if casa_py is None or paths is None:
        pytest.skip("Requires local CASA and guide_3c391 raw dataset")
    seed_ms, ref_dir, spec_dir = paths

    scratch = _make_non_tmp_scratch("oracle_g3c391")
    try:
        tests_dir = scratch / "tests"
        tests_dir.mkdir()
        for f in ("reference.json",):
            shutil.copy2(ref_dir / f, tests_dir / f)
        (tests_dir / "task.json").write_text(
            json.dumps({"task_id": "g_3c391_inspect", "stage": "inspect"}) + "\n",
            encoding="utf-8",
        )

        with WorkspaceSession(seed_ms, task_id="g_3c391_inspect", scratch_base=scratch) as ws:
            proc = subprocess.run(
                [casa_py, "-B", str(spec_dir / "solve.py"), "--workspace", str(ws)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"solve.py failed: {proc.stderr}"
            summary = json.loads((ws / "inspect_summary.json").read_text(encoding="utf-8"))
            assert summary["pol_leakage_calibrator"] == "J0319+4130"
            assert check_no_active_locks(ws) == []

            reward = grade_workspace_subprocess(
                "guide",
                ws,
                tests_dir,
                casa_python=casa_py,
                scratch_base=scratch,
            )
            assert reward == pytest.approx(1.0, abs=1e-6)
            ws_dir_check = ws

        assert not ws_dir_check.exists()
        captured = capsys.readouterr()
        assert "J0319+4130" not in captured.out
        assert "34.8654" not in captured.out
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. Track B Harbor Export contract tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_HARBOR, reason="harbor not installed in this environment")
def test_track_b_harbor_export_isolation_and_schema() -> None:
    from radio_bench.kaggle.harbor_export import export_harbor_task

    paths = _synth_s1_inspect_paths()
    if paths is None:
        pytest.skip("Requires local synth/s1_inspect dataset")

    scratch = _make_non_tmp_scratch("harbor_exp")
    try:
        out_dir = export_harbor_task("s1_inspect", scratch)
        assert (out_dir / "instruction.md").is_file()
        assert not (out_dir / "instruction.md").is_symlink()
        assert (out_dir / "task.toml").is_file()
        assert (out_dir / "environment" / "Dockerfile").is_file()
        assert (out_dir / "environment" / "data" / "input.ms" / "table.dat").is_file()
        assert (out_dir / "solution" / "solve.sh").is_file()
        assert (out_dir / "solution" / "solve.py").is_file()
        assert (out_dir / "tests" / "test.sh").is_file()
        assert (out_dir / "tests" / "_grader" / "radio_bench" / "grading" / "runner.py").is_file()

        # Hard isolation: zero grading/truth files inside environment/
        env_files = [
            str(p.relative_to(out_dir / "environment"))
            for p in (out_dir / "environment").rglob("*")
        ]
        assert not any(
            "ground_truth" in f or "rubric" in f or "reference.json" in f for f in env_files
        )
        assert not any("radio_bench" in f for f in env_files)

        # Public base Dockerfile must not install claude or opencode
        dockerfile_text = (out_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert "claude" not in dockerfile_text.lower()
        assert "opencode" not in dockerfile_text.lower()

        # Sanitized test.sh sets PYTHONPATH=/tests/_grader and clean PATH
        test_sh = (out_dir / "tests" / "test.sh").read_text(encoding="utf-8")
        assert 'export PYTHONPATH="/tests/_grader"' in test_sh
        assert 'export CASASITECONFIG="/etc/casa/config.py"' in test_sh

        # task.toml sets non-root analyst agent and root verifier
        toml_text = (out_dir / "task.toml").read_text(encoding="utf-8")
        assert 'user = "analyst"' in toml_text
        assert 'user = "root"' in toml_text
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Track A Mocked-LLM kbench Contract Tests (real native_tool_agent, 0 API)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_KBENCH, reason="kaggle_benchmarks not installed in this environment")
def test_kbench_mocked_llm_contract_valid_broken_and_round_exhaustion() -> None:
    """Verify @kbench.task + real native_tool_agent across valid, broken, and max_tool_rounds paths."""
    import kaggle_benchmarks as kbench
    from kaggle_benchmarks.actors.llms import LLMChat, LLMResponse

    casa_py = _resolve_casa_python()
    paths = _synth_s1_inspect_paths()
    if casa_py is None or paths is None:
        pytest.skip("Requires local CASA and synth/s1_inspect dataset")
    seed_ms, _data_dir, spec_dir = paths

    class ScriptedToolLLM(LLMChat):
        """Minimal LLMChat subclass exercising real kbench prompt() + native_tool_agent()."""

        def __init__(self, steps: list[LLMResponse]) -> None:
            super().__init__(name="scripted-mock-llm", support_temperature=True)
            self._steps = list(steps)
            self._idx = 0

        def invoke(
            self,
            messages: list[Any],
            system: str | None = None,
            reasoning: Any = None,
            tools: list[Any] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            if self._idx < len(self._steps):
                resp = self._steps[self._idx]
                self._idx += 1
                return resp
            return LLMResponse(content="Done.")

    scratch = _make_non_tmp_scratch("kbench_mock")
    prev_cwd = Path.cwd()
    try:
        tests_dir = _build_rubric_tests_dir("s1_inspect", scratch / "export")
        run_out_dir = scratch / "kbench_runs"
        run_out_dir.mkdir()
        os.chdir(run_out_dir)

        instruction_text = (spec_dir / "instruction.md").read_text(encoding="utf-8")

        @kbench.task(name="s1_inspect_mock_test", store_task=False, store_run=True)
        def s1_inspect_mock_task(llm, max_rounds: int) -> float:
            return execute_radio_bench_kbench_task(
                llm,
                task_id="s1_inspect",
                grader="rubric",
                instruction_text=instruction_text,
                seed_ms=seed_ms,
                tests_dir=tests_dir,
                max_tool_rounds=max_rounds,
                casa_python=casa_py,
                scratch_base=scratch / "ws",
            )

        # Scenario A: Valid tool call runs oracle script logic inside workspace -> reward == 1.0
        oracle_code = (spec_dir / "solve.py").read_text(encoding="utf-8")
        valid_llm = ScriptedToolLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": "c1",
                            "function": {
                                "name": "write_workspace_file",
                                "arguments": {
                                    "path": "/workspace/_run_oracle.py",
                                    "content": oracle_code,
                                },
                            },
                        }
                    ],
                ),
                LLMResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": "c2",
                            "function": {
                                "name": "run_casa_python",
                                "arguments": {
                                    "code": (
                                        "import os, subprocess, sys; "
                                        "subprocess.run([sys.executable, '_run_oracle.py', "
                                        "'--workspace', os.environ['RADIO_BENCH_WORKSPACE']], check=True)"
                                    )
                                },
                            },
                        }
                    ],
                ),
                LLMResponse(content="Wrote /workspace/inspect_summary.json."),
            ]
        )
        run_valid = s1_inspect_mock_task.run(valid_llm, max_rounds=5)
        assert run_valid.result == pytest.approx(1.0, abs=1e-6)
        assert run_valid.passed is True

        # Scenario B: Broken output -> score < 0.85, no crash, still returns finite float
        broken_llm = ScriptedToolLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": "b1",
                            "function": {
                                "name": "write_workspace_file",
                                "arguments": {
                                    "path": "/workspace/inspect_summary.json",
                                    "content": json.dumps({"flux_calibrator": "WRONG"}),
                                },
                            },
                        }
                    ],
                ),
                LLMResponse(content="Finished."),
            ]
        )
        run_broken = s1_inspect_mock_task.run(broken_llm, max_rounds=5)
        assert isinstance(run_broken.result, float)
        assert 0.0 <= run_broken.result < 0.85

        # Scenario C: Model exhausts max_tool_rounds -> ToolInvocationLimitExhausted caught & graded
        looping_llm = ScriptedToolLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[
                        {
                            "id": f"loop{i}",
                            "function": {
                                "name": "list_workspace_files",
                                "arguments": {"subdir": "."},
                            },
                        }
                    ],
                )
                for i in range(4)
            ]
        )
        run_exhausted = s1_inspect_mock_task.run(looping_llm, max_rounds=2)
        assert isinstance(run_exhausted.result, float)
        assert 0.0 <= run_exhausted.result <= 1.0

        # Confirm *.run.json artifact was persisted and contains zero ground-truth leaks
        run_files = list(run_out_dir.glob("*.run.json"))
        assert run_files, f"Expected *.run.json files in {run_out_dir}"
        for rf in run_files:
            raw = rf.read_text(encoding="utf-8")
            assert "ground_truth" not in raw
            assert "SYNTH_MOSAIC_P1" not in raw

        # Confirm scratch workspace directory is clean after all 3 runs
        ws_root = scratch / "ws"
        assert not list(ws_root.glob("rb_*"))
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(scratch, ignore_errors=True)


@pytest.mark.skipif(not HAS_KBENCH, reason="kaggle_benchmarks not installed in this environment")
def test_kbench_canary_scripts_import_and_infer_float_result_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both jupytext canary files load cleanly without future-annotations typing bug."""
    import kaggle_benchmarks as kbench

    repo = resolve_repo_root()
    scratch = _make_non_tmp_scratch("canary_import")
    monkeypatch.setenv("RADIO_BENCH_KBENCH_SKIP_AUTO_RUN", "1")
    monkeypatch.chdir(scratch)
    try:
        for rel, attr in (
            ("kaggle_tasks/s1_inspect_kbench.py", "s1_inspect"),
            ("kaggle_tasks/s1_precal_kbench.py", "s1_precal"),
            ("kaggle_tasks/s1_calibrate_kbench.py", "s1_calibrate"),
            ("kaggle_tasks/s1_image_kbench.py", "s1_image"),
            ("kaggle_tasks/s2_e2e_synth_kbench.py", "s2_e2e_synth"),
            ("kaggle_tasks/g_3c391_inspect_kbench.py", "g_3c391_inspect"),
            ("kaggle_tasks/g_3c391_precal_kbench.py", "g_3c391_precal"),
            ("kaggle_tasks/g_3c391_calibrate_kbench.py", "g_3c391_calibrate"),
            ("kaggle_tasks/g_3c391_image_kbench.py", "g_3c391_image"),
            ("kaggle_tasks/g_3c391_e2e_kbench.py", "g_3c391_e2e"),
        ):
            script_path = repo / rel
            spec = importlib.util.spec_from_file_location(f"canary_{attr}", script_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            task_obj = getattr(mod, attr)
            assert task_obj.result_type is kbench.results.Score
    finally:
        monkeypatch.undo()
        shutil.rmtree(scratch, ignore_errors=True)
