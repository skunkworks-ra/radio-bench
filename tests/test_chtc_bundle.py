"""Unit tests for CHTC WISC-PATH-EP pack, submit template rendering, runner helpers, and Harbor import."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import yaml
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import TrialResult

from radio_bench.analysis.collect import collect_single_trial, discover_trial_dirs

REPO_ROOT = Path(__file__).resolve().parents[1]
CHTC_DIR = REPO_ROOT / "scripts" / "chtc"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


chtc_bundle = _load_script_module("chtc_bundle_mod", CHTC_DIR / "chtc_bundle.py")
OSDF_ROOT = "osdf:///path-facility/data/test.user"
run_ep_agent = _load_script_module("run_ep_agent_mod", CHTC_DIR / "run_ep_agent.py")
run_ep_verifier = _load_script_module("run_ep_verifier_mod", CHTC_DIR / "run_ep_verifier.py")


def _make_compiled_task(root: Path, variant_name: str = "s2_e2e_synth__ra_local__11_full") -> Path:
    task_dir = root / variant_name
    (task_dir / "environment" / "data" / "input.ms").mkdir(parents=True)
    (task_dir / "environment" / "data" / "input.ms" / "table.dat").write_bytes(b"ms-bytes")
    (task_dir / "environment" / "seed_workspace").mkdir(parents=True)
    (task_dir / "environment" / "seed_workspace" / "AGENTS.md").write_text(
        "Working directory: `/workspace`\n", encoding="utf-8"
    )
    (task_dir / "environment" / "skills" / "radio-interferometry").mkdir(parents=True)
    (task_dir / "environment" / "skills" / "radio-interferometry" / "SKILL.md").write_text(
        "Skill content\n", encoding="utf-8"
    )
    (task_dir / "environment" / "seed_workspace" / "empty_subdir").mkdir(parents=True)
    (task_dir / "environment" / "docker-compose.yaml").write_text(
        "services: {}\n", encoding="utf-8"
    )

    # External file + symlink inside seed_workspace to verify dereference=True.
    ext_file = root / "external_note.txt"
    ext_file.write_text("dereferenced payload\n", encoding="utf-8")
    (task_dir / "environment" / "seed_workspace" / "linked_note.txt").symlink_to(ext_file)

    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "solution" / "solve.py").write_text("print('oracle')\n", encoding="utf-8")
    (task_dir / "solution" / "solve.sh").write_text(
        "#!/bin/sh\npython solve.py\n", encoding="utf-8"
    )

    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "extract_config.json").write_text(
        '{"suite_id": "synth"}\n', encoding="utf-8"
    )
    (task_dir / "tests" / "rubric.json").write_text(
        '{"task_id": "s2_e2e_synth"}\n', encoding="utf-8"
    )
    (task_dir / "tests" / "ground_truth.json").write_text('{"flux": 1.0}\n', encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    (task_dir / "tests" / "docker-compose.yaml").write_text("services: {}\n", encoding="utf-8")

    (task_dir / "instruction.md").write_text(
        "Reduce `/workspace/input.ms` using skills in `/skills`.\n", encoding="utf-8"
    )
    (task_dir / "task.toml").write_text(
        f"""schema_version = "1.4"

[metadata]
task_id = "{variant_name}"
base_task = "s2_e2e_synth"
pack_id = "ra_local"
analyst_sha = "abc1234"
arm = "11_full"
suite = "synth"
stage = "e2e"

[agent]
user = "analyst"
timeout_sec = 1800.0

[environment]
cpus = 4
memory_mb = 8192
workdir = "/workspace"

[verifier]
environment_mode = "separate"
timeout_sec = 600.0

[verifier.environment]
cpus = 4
memory_mb = 8192
""",
        encoding="utf-8",
    )
    return task_dir


def _write_tar_gz(tar_path: Path, files: dict[str, bytes | str]) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    stage = tar_path.parent / f"_stage_{tar_path.stem}"
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="w:gz") as tf:
        for rel, content in files.items():
            fpath = stage / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                fpath.write_bytes(content)
            else:
                fpath.write_text(content, encoding="utf-8")
            tf.add(fpath, arcname=rel)
    return tar_path


def _sample_opencode_jsonl() -> str:
    events = [
        {
            "type": "step_start",
            "timestamp": 1764680001000,
            "sessionID": "ses_chtc_test_001",
            "part": {"id": "prt_start_1", "type": "step-start"},
        },
        {
            "type": "reasoning",
            "timestamp": 1764680002000,
            "sessionID": "ses_chtc_test_001",
            "part": {"id": "prt_reas_1", "type": "reasoning", "text": "Inspect MS fields first."},
        },
        {
            "type": "tool_use",
            "timestamp": 1764680003000,
            "sessionID": "ses_chtc_test_001",
            "part": {
                "id": "prt_tool_1",
                "callID": "call_inspect_1",
                "type": "tool",
                "tool": "ms-inspect_ms_field_list",
                "state": {
                    "status": "completed",
                    "input": {"ms_path": "/srv/scratch/workspace/input.ms"},
                    "output": '{"fields": ["3C286", "TARGET"]}',
                },
            },
        },
        {
            "type": "tool_use",
            "timestamp": 1764680004000,
            "sessionID": "ses_chtc_test_001",
            "part": {
                "id": "prt_tool_2",
                "callID": "call_bash_1",
                "type": "tool",
                "tool": "bash",
                "state": {
                    "status": "completed",
                    "input": {"command": "ls /srv/scratch/workspace"},
                    "output": "input.ms\ninspect_summary.json\n",
                },
            },
        },
        {
            "type": "text",
            "timestamp": 1764680005000,
            "sessionID": "ses_chtc_test_001",
            "part": {
                "id": "prt_txt_1",
                "type": "text",
                "text": "Completed VLA continuum reduction.",
            },
        },
        {
            "type": "step_finish",
            "timestamp": 1764680006000,
            "sessionID": "ses_chtc_test_001",
            "part": {
                "id": "prt_fin_1",
                "type": "step-finish",
                "reason": "stop",
                "cost": 0.0,
                "tokens": {
                    "input": 1200,
                    "output": 350,
                    "reasoning": 100,
                    "cache": {"read": 800, "write": 0},
                },
            },
        },
    ]
    return "\n".join(json.dumps(ev) for ev in events) + "\n"


def test_pack_excludes_oracle_tests_and_compose_and_dereferences(tmp_path: Path) -> None:
    task_dir = _make_compiled_task(tmp_path)
    out_dir = tmp_path / "packed"

    summary = chtc_bundle.pack_task(task_dir, out_dir)
    assert summary["task_id"] == "s2_e2e_synth__ra_local__11_full"
    assert summary["arm"] == "11_full"

    task_tar = Path(summary["task_bundle"])
    tests_tar = Path(summary["tests_bundle"])
    assert task_tar.is_file()
    assert tests_tar.is_file()

    with tarfile.open(task_tar, mode="r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert "task.toml" in names
        assert "instruction.md" in names
        assert "environment/data/input.ms/table.dat" in names
        assert "environment/seed_workspace/AGENTS.md" in names
        assert "environment/seed_workspace/empty_subdir" in names
        assert "environment/skills/radio-interferometry/SKILL.md" in names
        assert "environment/seed_workspace/linked_note.txt" in names

        # Dereference check: symlink must be packed as regular file.
        linked = tf.getmember("environment/seed_workspace/linked_note.txt")
        assert linked.isfile() and not linked.issym()

        # Zero oracle, tests, or docker-compose leaks in agent task bundle.
        for forbidden in (
            "solve.py",
            "solve.sh",
            "solution/",
            "tests/",
            "ground_truth.json",
            "rubric.json",
            "extract_config.json",
            "docker-compose.yaml",
        ):
            assert not any(forbidden in n for n in names), f"Unexpected {forbidden!r} in {names}"

    with tarfile.open(tests_tar, mode="r:gz") as tf:
        tnames = tf.getnames()
        assert "extract_config.json" in tnames
        assert "rubric.json" in tnames
        assert "ground_truth.json" in tnames
        assert "test.sh" in tnames
        assert "docker-compose.yaml" not in tnames

    # Verify --exclude-data omits environment/data/ for OSDF-staged large MS.
    out_nodata = tmp_path / "packed_nodata"
    summary_nodata = chtc_bundle.pack_task(task_dir, out_nodata, exclude_data=True)
    with tarfile.open(summary_nodata["task_bundle"], mode="r:gz") as tf:
        assert not any(n.startswith("environment/data/") for n in tf.getnames())


@pytest.fixture(autouse=True)
def _osdf_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADIO_BENCH_IMAGE_COMMIT", "1234567")
    monkeypatch.setenv("RADIO_BENCH_OSDF_ROOT", OSDF_ROOT)


def test_osdf_root_from_config_and_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADIO_BENCH_OSDF_ROOT", "osdf:///path-facility/data/other.user/")
    assert chtc_bundle.default_container_image("a.sif") == (
        "osdf:///path-facility/data/other.user/containers/radio-bench/a.sif"
    )
    monkeypatch.setenv("RADIO_BENCH_OSDF_ROOT", "/home/x")
    with pytest.raises(ValueError, match="must start with osdf:///"):
        chtc_bundle.resolve_osdf_root()
    monkeypatch.delenv("RADIO_BENCH_OSDF_ROOT")
    monkeypatch.delenv("RADIO_BENCH_CHTC_USER", raising=False)
    monkeypatch.delenv("RADIO_BENCH_CONFIG", raising=False)
    for user, account in (
        ("preshanth", "preshanth.jagannathan"),
        ("krishna", "srikrishna.sekhar"),
    ):
        ucfg = chtc_bundle.load_bench_config(
            env={"RADIO_BENCH_CHTC_USER": user}, ignore_local_config=True
        )
        assert ucfg.osdf_root == f"osdf:///path-facility/data/{account}"
    with pytest.raises(ValueError, match="Unknown chtc_user 'nobody'"):
        chtc_bundle.load_bench_config(
            env={"RADIO_BENCH_CHTC_USER": "nobody"}, ignore_local_config=True
        )
    cfg = chtc_bundle.load_bench_config(ignore_local_config=True)
    monkeypatch.setattr(chtc_bundle, "load_bench_config", lambda: cfg)
    with pytest.raises(ValueError, match="osdf_root is not set"):
        chtc_bundle.default_handoff_url()


def test_submit_template_rendering_hygiene(tmp_path: Path) -> None:
    agent_sub_path = tmp_path / "agent.sub"
    agent_sub = chtc_bundle.render_agent_sub(
        container_image=f"{OSDF_ROOT}/containers/radio-bench/rb-agent-mcp-v1.sif",
        data_osdf_url=f"{OSDF_ROOT}/data/radio-bench/inputs/3c391_input.tar.zst",
        cpus=8,
        memory="28 GB",
        disk="30 GB",
        timeout_sec=1800,
        out_path=agent_sub_path,
    )
    assert agent_sub_path.is_file()
    assert "HoldReasonCode == 12" not in agent_sub
    assert "HoldReasonCode == 13" in agent_sub
    assert "(NumJobStarts ?: 0) == 0" in agent_sub
    assert "log =" not in agent_sub
    assert "/home/" not in agent_sub
    assert '+DESIRED_Sites = "WISC-PATH"' in agent_sub
    assert 'requirements = (GLIDEIN_Site == "WISC-PATH")' in agent_sub
    assert '+JobDurationCategory = "Medium"' in agent_sub
    assert "max_retries = 0" in agent_sub
    assert "encrypt_input_files = jetstream.key" in agent_sub
    assert "transfer_output_files = out/agent_result.tar.gz, ws_handoff.tar.zst" in agent_sub
    assert (
        "osdf:///path-facility/data/test.user/data/outputs/radio-bench/handoff/handoff_$(Cluster)_$(Process).tar.zst"
        in agent_sub
    )
    assert "--data-tar 3c391_input.tar.zst" in agent_sub

    # Query strings in OSDF URLs must be stripped when forming local --data-tar/--handoff-tar names.
    q_agent = chtc_bundle.render_agent_sub(
        container_image=f"{OSDF_ROOT}/containers/radio-bench/rb-agent-mcp-v1.sif",
        data_osdf_url=f"{OSDF_ROOT}/data/radio-bench/inputs/3c391_input.tar.zst?version=2",
    )
    assert "--data-tar 3c391_input.tar.zst " in q_agent
    q_ver = chtc_bundle.render_verifier_sub(
        container_image=f"{OSDF_ROOT}/containers/radio-bench/rb-verifier-v1.sif",
        handoff_osdf_url="osdf:///path-facility/data/test.user/data/outputs/radio-bench/handoff/handoff_1_0.tar.zst?foo=bar",
    )
    assert "--handoff-tar handoff_1_0.tar.zst " in q_ver

    smoke_agent_sub = chtc_bundle.render_agent_sub(
        container_image=f"{OSDF_ROOT}/containers/radio-bench/rb-agent-mcp-v1.sif",
        key_file=None,
        smoke=True,
    )
    assert "encrypt_input_files" not in smoke_agent_sub
    assert "--smoke" in smoke_agent_sub

    handoff_url = (
        "osdf:///path-facility/data/test.user/data/outputs/radio-bench/handoff/"
        "handoff_1392000_0.tar.zst"
    )
    verifier_sub = chtc_bundle.render_verifier_sub(
        container_image=f"{OSDF_ROOT}/containers/radio-bench/rb-verifier-v1.sif",
        handoff_osdf_url=handoff_url,
        cpus=4,
        memory="12 GB",
        disk="10 GB",
    )
    assert "HoldReasonCode == 12" not in verifier_sub
    assert "HoldReasonCode == 13" in verifier_sub
    assert "log =" not in verifier_sub
    assert "transfer_output_files = out/verifier_result.tar.gz\n" in verifier_sub
    assert "/home/" not in verifier_sub
    assert handoff_url in verifier_sub

    # Negative hygiene checks.
    with pytest.raises(ValueError, match="HoldReasonCode == 12"):
        chtc_bundle.validate_submit_text(agent_sub + "\n# HoldReasonCode == 12\n")
    with pytest.raises(ValueError, match="log ="):
        chtc_bundle.validate_submit_text(agent_sub + "\nlog = job.log\n")
    with pytest.raises(ValueError, match="single files"):
        chtc_bundle.validate_submit_text(
            agent_sub.replace(
                "transfer_output_files = out/agent_result.tar.gz, ws_handoff.tar.zst",
                "transfer_output_files = out/, ws_handoff.tar.zst",
            )
        )
    with pytest.raises(ValueError, match="/home/"):
        chtc_bundle.validate_submit_text(agent_sub + "\n# /home/user/foo\n")


def test_import_round_trip_validates_harbor_and_collect(tmp_path: Path) -> None:
    task_dir = _make_compiled_task(tmp_path)
    tars_dir = tmp_path / "ep_outputs"
    job_dir = tmp_path / "runs" / "chtc_mvp_muse_glimmer"

    agent_tar = _write_tar_gz(
        tars_dir / "agent_result_1.tar.gz",
        {
            "opencode.txt": _sample_opencode_jsonl(),
            "mcp_sidecar.log": "[mcp-sidecar] started ms-inspect\n",
            "instruction.md": "Reduce /srv/scratch/workspace/input.ms\n",
            "task_meta.json": json.dumps(
                {
                    "task_id": "s2_e2e_synth__ra_local__11_full",
                    "arm": "11_full",
                    "agent_timeout_sec": 1800.0,
                    "verifier_timeout_sec": 600.0,
                    "metadata": {
                        "task_id": "s2_e2e_synth__ra_local__11_full",
                        "base_task": "s2_e2e_synth",
                        "pack_id": "ra_local",
                        "arm": "11_full",
                        "suite": "synth",
                        "stage": "e2e",
                    },
                }
            ),
            "agent_meta.json": json.dumps(
                {
                    "started_at": "2026-12-02T17:00:00+00:00",
                    "finished_at": "2026-12-02T17:10:00+00:00",
                    "agent_setup_started_at": "2026-12-02T17:00:00+00:00",
                    "agent_setup_finished_at": "2026-12-02T17:00:10+00:00",
                    "agent_execution_started_at": "2026-12-02T17:00:10+00:00",
                    "agent_execution_finished_at": "2026-12-02T17:09:55+00:00",
                    "agent_name": "opencode",
                    "agent_version": "1.19.5",
                    "model_name": "jetstream/muse-glimmer",
                    "base_url": "https://llm.jetstream-cloud.org/api/v1",
                    "api_key_env": "JETSTREAM_API_KEY",
                    "api_format": "openai_chat_completions",
                    "disable_web_search": True,
                    "context_window_tokens": 131072,
                    "max_output_tokens": 32000,
                    "arm": "11_full",
                    "opencode_exit_code": 0,
                    "timed_out": False,
                    "exception_type": None,
                    "exception_message": None,
                    "exception_traceback": None,
                    "exception_occurred_at": None,
                }
            ),
            "workspace_logs/inspect_summary.json": '{"flux_calibrator": "3C286"}\n',
        },
    )

    verifier_tar = _write_tar_gz(
        tars_dir / "verifier_result_1.tar.gz",
        {
            "reward.json": json.dumps({"reward": 0.9994, "passed": 1}),
            "metrics.json": json.dumps(
                {
                    "schema_version": "0.2",
                    "task_id": "s2_e2e_synth",
                    "suite_id": "synth_vla_d",
                    "stage": "e2e",
                    "pass_reward_min": 0.85,
                    "reward": 0.9994,
                    "passed": True,
                    "subscores": {"calibration": 1.0, "image": 0.9988},
                    "truth": {},
                    "measured": {},
                }
            ),
            "test-stdout.txt": '{"task_id": "s2_e2e_synth", "reward": 0.9994, "passed": 1}\n',
            "test-stderr.txt": "",
            "verifier_meta.json": json.dumps(
                {
                    "started_at": "2026-12-02T17:11:00+00:00",
                    "finished_at": "2026-12-02T17:12:30+00:00",
                    "verifier_exit_code": 0,
                    "timed_out": False,
                    "exception_type": None,
                    "exception_message": None,
                    "exception_traceback": None,
                    "exception_occurred_at": None,
                }
            ),
        },
    )

    job_cfg_yaml = tmp_path / "job_config.yaml"
    job_cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "job_name": "chtc_mvp_muse_glimmer",
                "n_attempts": 1,
                "n_concurrent_trials": 1,
                "agents": [
                    {
                        "import_path": "radio_bench.agents:RadioBenchOpenCode",
                        "model_name": "jetstream/muse-glimmer",
                        "base_url": "https://llm.jetstream-cloud.org/api/v1",
                        "model_api_key_name": "JETSTREAM_API_KEY",
                        "model_api_format": "openai_chat_completions",
                        "kwargs": {"version": "1.19.5", "disable_web_search": True},
                    }
                ],
                "tasks": [{"path": str(task_dir), "source": task_dir.parent.name}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    summary = chtc_bundle.import_trial(
        agent_tar=agent_tar,
        verifier_tar=verifier_tar,
        job_dir=job_dir,
        job_config_yaml=job_cfg_yaml,
        task_dir=task_dir,
    )
    assert summary["task_name"] == "s2_e2e_synth__ra_local__11_full"
    assert summary["trajectory_written"] is True
    assert summary["n_total_trials"] == 1

    trial_dir = Path(summary["trial_dir"])
    assert (trial_dir / "verifier" / "test-stdout.txt").is_file()
    assert (trial_dir / "verifier" / "test-stderr.txt").is_file()
    assert (trial_dir / "agent" / "trajectory.json").is_file()
    assert (trial_dir / "artifacts" / "workspace_logs" / "inspect_summary.json").is_file()

    # Validate all four Harbor 0.26.0 Pydantic schemas directly from disk JSON.
    t_cfg = TrialConfig.model_validate_json((trial_dir / "config.json").read_text(encoding="utf-8"))
    t_res = TrialResult.model_validate_json((trial_dir / "result.json").read_text(encoding="utf-8"))
    j_cfg = JobConfig.model_validate_json((job_dir / "config.json").read_text(encoding="utf-8"))
    j_res = JobResult.model_validate_json((job_dir / "result.json").read_text(encoding="utf-8"))

    assert t_res.task_name == "s2_e2e_synth__ra_local__11_full"
    assert t_res.agent_info.name == "opencode"
    assert t_res.agent_info.version == "1.19.5"
    assert t_res.agent_info.model_info is not None
    assert t_res.agent_info.model_info.name == "muse-glimmer"
    assert t_res.agent_info.model_info.provider == "jetstream"
    assert t_res.agent_result is not None
    assert t_res.agent_result.n_input_tokens == 2000  # 1200 uncached + 800 cache read
    assert t_res.agent_result.n_output_tokens == 350
    assert t_res.agent_result.n_cache_tokens == 800
    assert t_res.verifier_result is not None
    assert t_res.verifier_result.rewards == {"reward": 0.9994, "passed": 1}
    assert t_cfg.job_id == j_res.id
    assert j_cfg.job_name == "chtc_mvp_muse_glimmer"
    assert j_res.n_total_trials == 1
    assert j_res.stats.n_completed_trials == 1
    assert j_res.stats.n_errored_trials == 0

    # Verify radio_bench.analysis.collect parses the imported Harbor job cleanly.
    discovered = discover_trial_dirs([job_dir])
    assert len(discovered) == 1
    rec = collect_single_trial(*discovered[0])
    assert rec["task_name"] == "s2_e2e_synth__ra_local__11_full"
    assert rec["base_task"] == "s2_e2e_synth"
    assert rec["pack_id"] == "ra_local"
    assert rec["arm"] == "11_full"
    assert rec["suite"] == "synth"
    assert rec["stage"] == "e2e"
    assert rec["agent_name"] == "opencode"
    assert rec["model_name"] == "jetstream/muse-glimmer"
    assert rec["reward"] == pytest.approx(0.9994)
    assert rec["passed"] == 1
    assert rec["trace_completeness_ok"] is True
    assert rec["mcp_calls_inspect"] == 1
    assert rec["bash_calls"] == 1
    assert rec["n_turns"] == 1
    assert rec["agent_wall_sec"] == pytest.approx(585.0)
    assert rec["verifier_wall_sec"] == pytest.approx(90.0)

    # Incremental second trial with AgentTimeoutError validates ExceptionInfo + JobStats aggregation.
    err_agent_tar = _write_tar_gz(
        tars_dir / "agent_result_2.tar.gz",
        {
            "opencode.txt": "",
            "instruction.md": "Reduce /srv/scratch/workspace/input.ms\n",
            "task_meta.json": json.dumps(
                {"task_id": "s2_e2e_synth__ra_local__00_none", "arm": "00_none"}
            ),
            "agent_meta.json": json.dumps(
                {
                    "started_at": "2026-12-02T17:20:00+00:00",
                    "finished_at": "2026-12-02T17:50:00+00:00",
                    "agent_version": "1.19.5",
                    "model_name": "jetstream/muse-glimmer",
                    "opencode_exit_code": 124,
                    "timed_out": True,
                    "exception_type": "AgentTimeoutError",
                    "exception_message": "OpenCode execution timed out after 1800s",
                    "exception_traceback": "AgentTimeoutError: OpenCode execution timed out after 1800s\n",
                    "exception_occurred_at": "2026-12-02T17:50:00+00:00",
                }
            ),
        },
    )
    summary2 = chtc_bundle.import_trial(
        agent_tar=err_agent_tar,
        verifier_tar=None,
        job_dir=job_dir,
    )
    assert summary2["n_total_trials"] == 2
    assert summary2["exception_type"] == "AgentTimeoutError"
    trial2_dir = Path(summary2["trial_dir"])
    assert (trial2_dir / "exception.txt").is_file()

    t2_res = TrialResult.model_validate_json(
        (trial2_dir / "result.json").read_text(encoding="utf-8")
    )
    assert t2_res.exception_info is not None
    assert t2_res.exception_info.exception_type == "AgentTimeoutError"
    assert t2_res.exception_info.exception_traceback.startswith("AgentTimeoutError:")
    assert t2_res.exception_info.occurred_at is not None

    j_res2 = JobResult.model_validate_json((job_dir / "result.json").read_text(encoding="utf-8"))
    assert j_res2.id == j_res.id
    assert j_res2.n_total_trials == 2
    assert j_res2.stats.n_completed_trials == 2
    assert j_res2.stats.n_errored_trials == 1


def test_run_ep_agent_helpers_paths_config_and_error_classification(tmp_path: Path) -> None:
    ws = Path("/srv/scratch/workspace")
    sk = Path("/srv/scratch/home/.config/opencode/skills")
    rewritten = run_ep_agent._rewrite_ep_paths(
        "Use `/workspace/input.ms`, `/workspace`, and `/skills/radio` (keep /srv/scratch/workspace intact).",
        workspace_dir=ws,
        skills_dir=sk,
    )
    assert "/srv/scratch/workspace/input.ms" in rewritten
    assert "/srv/scratch/home/.config/opencode/skills/radio" in rewritten
    assert "/srv/scratch/srv/scratch" not in rewritten

    with pytest.raises(RuntimeError, match="/tmp"):
        run_ep_agent._assert_not_slash_tmp(Path("/tmp/bad_scratch"))

    cfg_orch = run_ep_agent._build_opencode_config(
        model_name="jetstream/muse-glimmer",
        base_url="https://llm.jetstream-cloud.org/api/v1",
        api_key_env="JETSTREAM_API_KEY",
        api_format="openai_chat_completions",
        context_window=131072,
        max_output_tokens=32000,
        disable_web_search=True,
        arm="11_orchestrated",
        mcp_ports={"ms-inspect": 30001, "ms-modify": 30002, "ms-create": 30003},
    )
    assert cfg_orch["default_agent"] == "orchestrate"
    assert cfg_orch["permission"] == {"websearch": "deny", "webfetch": "deny"}
    assert cfg_orch["provider"]["jetstream"]["options"]["apiKey"] == "{env:JETSTREAM_API_KEY}"
    assert cfg_orch["mcp"]["ms-inspect"]["url"] == "http://127.0.0.1:30001/mcp"

    # Error classification parity tests.
    et, _, _ = run_ep_agent.classify_opencode_run(
        None, exit_code=124, timed_out=True, timeout_sec=60
    )
    assert et == "AgentTimeoutError"

    log_429 = tmp_path / "err429.txt"
    log_429.write_text(
        json.dumps(
            {"type": "error", "error": {"data": {"statusCode": 429, "message": "Rate limit"}}}
        )
        + "\n",
        encoding="utf-8",
    )
    et, _, _ = run_ep_agent.classify_opencode_run(log_429, exit_code=1, timed_out=False)
    assert et == "ApiRateLimitError"

    log_504 = tmp_path / "err504.txt"
    log_504.write_text(
        json.dumps(
            {"type": "error", "error": {"data": {"statusCode": 504, "message": "Gateway timeout"}}}
        )
        + "\n",
        encoding="utf-8",
    )
    et, _, _ = run_ep_agent.classify_opencode_run(log_504, exit_code=1, timed_out=False)
    assert et == "ApiResponseStalledError"

    log_epipe = tmp_path / "epipe.txt"
    log_epipe.write_text(
        _sample_opencode_jsonl() + "Error: EPIPE: broken pipe, write\n",
        encoding="utf-8",
    )
    et, _, diag = run_ep_agent.classify_opencode_run(log_epipe, exit_code=1, timed_out=False)
    assert et is None
    assert diag["agent_exit_status"] == "benign_epipe"


@mock.patch.dict(os.environ)  # run_ep_agent.main writes HOME, CASASITECONFIG etc.
def test_wal_checkpoint_key_unlink_and_verifier_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SQLite WAL checkpoint truncates WAL cleanly.
    db_path = tmp_path / "opencode.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)")
    conn.execute("INSERT INTO t (val) VALUES ('hello')")
    conn.commit()
    conn.close()

    ck = subprocess.run(
        [sys.executable, "-I", "-c", run_ep_agent._CHECKPOINT_CODE, str(db_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ck.stdout.startswith("(0,")

    # Key file is immediately unlinked and never leaked to os.environ or out/agent_result.tar.gz
    # even when task_bundle.tar.gz is missing and main() crashes early.
    work_dir = tmp_path / "ep_work"
    work_dir.mkdir()
    key_file = work_dir / "jetstream.key"
    secret = "sk-test-secret-never-leak-99999"
    key_file.write_text(secret + "\n", encoding="utf-8")

    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("_CONDOR_SCRATCH_DIR", str(work_dir))
    monkeypatch.delenv("JETSTREAM_API_KEY", raising=False)
    rc = run_ep_agent.main(["--task-tar", "missing_bundle.tar.gz", "--key-file", "jetstream.key"])
    assert rc == 1
    assert not key_file.exists()
    assert "JETSTREAM_API_KEY" not in os.environ
    assert (work_dir / "out" / "agent_result.tar.gz").is_file()
    with tarfile.open(work_dir / "out" / "agent_result.tar.gz", mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                fh = tf.extractfile(member)
                assert fh is not None
                assert secret.encode("utf-8") not in fh.read()

    # Verifier helpers: locate handoff, reject /tmp, and pack verifier_result.tar.gz.
    with pytest.raises(RuntimeError, match="/tmp"):
        run_ep_verifier._assert_not_slash_tmp(Path("/tmp/bad"))
    v_dir = tmp_path / "verifier_work"
    v_dir.mkdir()
    handoff_file = v_dir / "handoff_1392000_0.tar.zst"
    handoff_file.write_bytes(b"placeholder")
    assert run_ep_verifier._locate_handoff_tar(None, v_dir) == handoff_file

    v_logs = v_dir / "logs"
    v_logs.mkdir()
    (v_logs / "reward.json").write_text('{"reward": 1.0, "passed": 1}\n', encoding="utf-8")
    (v_logs / "metrics.json").write_text('{"stage": "e2e"}\n', encoding="utf-8")
    (v_logs / "test-stdout.txt").write_text("ok\n", encoding="utf-8")
    (v_logs / "test-stderr.txt").write_text("", encoding="utf-8")
    (v_logs / "verifier_meta.json").write_text('{"verifier_exit_code": 0}\n', encoding="utf-8")
    v_out = v_dir / "out" / "verifier_result.tar.gz"
    run_ep_verifier._pack_verifier_result(out_tar_gz=v_out, logs_verifier_dir=v_logs)
    with tarfile.open(v_out, mode="r:gz") as tf:
        assert set(tf.getnames()) == {
            "reward.json",
            "metrics.json",
            "test-stdout.txt",
            "test-stderr.txt",
            "verifier_meta.json",
        }


def test_chtc_bundle_cli_subcommands(tmp_path: Path, _committed_models: None) -> None:
    task_dir = _make_compiled_task(tmp_path)
    packed = tmp_path / "cli_packed"
    assert chtc_bundle.main(["pack", str(task_dir), "--out-dir", str(packed)]) == 0
    assert (packed / "task_bundle.tar.gz").is_file()
    assert (packed / "tests_bundle.tar.gz").is_file()

    agent_sub = tmp_path / "cli_agent.sub"
    assert (
        chtc_bundle.main(
            [
                "render-agent-sub",
                "--out",
                str(agent_sub),
                "--task-dir",
                str(task_dir),
                "--model",
                "muse-glimmer",
            ]
        )
        == 0
    )
    assert agent_sub.is_file()

    verifier_sub = tmp_path / "cli_verifier.sub"
    handoff = (
        "osdf:///path-facility/data/test.user/data/outputs/radio-bench/handoff/"
        "handoff_100_0.tar.zst"
    )
    assert (
        chtc_bundle.main(
            [
                "render-verifier-sub",
                "--out",
                str(verifier_sub),
                "--task-dir",
                str(task_dir),
                "--handoff-osdf-url",
                handoff,
            ]
        )
        == 0
    )
    assert verifier_sub.is_file()


@pytest.fixture
def _committed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    models = chtc_bundle.load_models_config(ignore_local_config=True, env={})
    monkeypatch.setattr(chtc_bundle, "load_models_config", lambda: models)
    monkeypatch.setattr(chtc_bundle, "_git", lambda *a: "1234567" if a[0] == "rev-parse" else "")


def test_job_files_use_task_and_model_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], _committed_models: None
) -> None:
    task_dir = _make_compiled_task(tmp_path)
    toml = task_dir / "task.toml"
    text = toml.read_text(encoding="utf-8")
    text = text.replace("cpus = 4", "cpus = 8").replace("memory_mb = 8192", "memory_mb = 12288")
    text = text.replace("timeout_sec = 1800.0", "timeout_sec = 3600.0")
    toml.write_text(text.replace("timeout_sec = 600.0", "timeout_sec = 1200.0"), encoding="utf-8")

    base = ["render-agent-sub", "--task-dir", str(task_dir), "--model"]
    assert chtc_bundle.main([*base, "muse-glimmer"]) == 0
    sub = capsys.readouterr().out
    assert "rb-agent-mcp-abc1234-1234567.sif" in sub
    assert "request_cpus = 8" in sub and "request_memory = 12288 MB" in sub
    assert "--timeout-sec 3600.0" in sub
    assert "--context-window 516096" in sub and "--max-output-tokens 8192" in sub
    assert "--base-url https://llm.jetstream-cloud.org/api/v1 " in sub

    ver = ["render-verifier-sub", "--task-dir", str(task_dir)]
    assert chtc_bundle.main([*ver, "--handoff-osdf-url", f"{OSDF_ROOT}/h_1_0.tar.zst"]) == 0
    vsub = capsys.readouterr().out
    assert "request_cpus = 8" in vsub and "--timeout-sec 1200.0" in vsub
    assert "/rb-verifier-1234567.sif" in vsub

    with pytest.raises(ValueError, match="Unknown or ambiguous model"):
        chtc_bundle.main([*base, "no-such-model"])
    with pytest.raises(ValueError, match="does not match task"):
        chtc_bundle.main(
            [
                *base,
                "muse-glimmer",
                "--container-image",
                "osdf:///x/rb-agent-mcp-ffff999-1234567.sif",
            ]
        )
    toml.write_text(toml.read_text().replace("11_full", "00_none"), encoding="utf-8")
    task = chtc_bundle.read_task_settings(task_dir)
    assert chtc_bundle.agent_image_name(task).startswith("rb-agent-base-abc1234-")
    chtc_bundle.check_agent_image("osdf:///x/rb-agent-base-abc1234-1234567.sif", task)


@pytest.mark.parametrize("fail_at", ["", "casa-base", "agent-mcp", "verifier"])
def test_build_script_publishes_all_or_nothing(tmp_path: Path, fail_at: str) -> None:
    fake = tmp_path / "bin" / "apptainer"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/bash\n"
        "def=${!#}; sif=${@: -2:1}; stem=${def%.def}\n"
        'from=$(sed -n "s/^From: //p" "$def")\n'
        "case $from in *.sif) [ -f $from ] || exit 3;; esac\n"
        'echo "$@" >> ../calls.txt\n'
        "echo partial > $sif\n"
        f"[ $stem = '{fail_at}' ] && {{ echo BOOM; exit 1; }}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    job = tmp_path / "job"
    job.mkdir()
    for d in (REPO_ROOT / "images" / "apptainer").glob("*.def"):
        (job / d.name).write_text(d.read_text(encoding="utf-8"), encoding="utf-8")
    res = subprocess.run(
        ["bash", str(CHTC_DIR / "build_containers.sh"), "f" * 40, "fffffff", "b" * 40, "ra_x"],
        cwd=job,
        env={**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    built = sorted(p.name for p in job.glob("*.sif"))
    if fail_at:
        assert res.returncode != 0 and "BOOM" in res.stdout and built == []
        return
    assert res.returncode == 0 and "BUILD_OK" in res.stdout, res.stderr
    assert built == ["agent-base.sif", "agent-mcp.sif", "verifier.sif"]
    calls = (job / "calls.txt").read_text(encoding="utf-8").splitlines()
    assert [c.split()[-1] for c in calls] == [
        "casa-base.def",
        "agent-base.def",
        "agent-mcp.def",
        "verifier.def",
    ]
    assert f"ANALYST_FULL_SHA={'f' * 40} " in calls[0] and f"BENCH_FULL_SHA={'b' * 40} " in calls[0]


def test_build_job_needs_clean_pushed_code(monkeypatch: pytest.MonkeyPatch) -> None:
    git = {"status": "", "branch": "origin/x", "rev-parse": "1234567"}
    monkeypatch.setattr(chtc_bundle, "_git", lambda *a: git[a[0]])
    monkeypatch.setattr(
        chtc_bundle, "materialize_pack_source", lambda *a: (Path("x"), "f" * 40, "fffffff")
    )
    sub = chtc_bundle.render_build_sub("ra_00a11ea")
    root = f"{OSDF_ROOT}/containers/radio-bench"
    assert f"agent-mcp.sif={root}/rb-agent-mcp-fffffff-1234567.sif" in sub
    assert f"verifier.sif={root}/rb-verifier-1234567.sif" in sub
    assert "ON_SUCCESS" in sub
    git["branch"] = ""
    with pytest.raises(ValueError, match="push before building"):
        chtc_bundle.render_build_sub("ra_00a11ea")
    git["status"] = " M src/x.py"
    with pytest.raises(ValueError, match="Uncommitted changes"):
        chtc_bundle.render_build_sub("ra_00a11ea")


def test_image_commit_outlives_head_but_not_content_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real git repo: names stay put on new commits; changed container content stops."""

    def git(*args: str) -> str:
        cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path), *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "-q")
    grader = tmp_path / "src" / "radio_bench" / "grading" / "g.py"
    grader.parent.mkdir(parents=True)
    grader.write_text("a = 1\n", encoding="utf-8")
    git("add", "src")
    git("commit", "-q", "-m", "one")
    built = git("rev-parse", "--short=7", "HEAD")
    monkeypatch.setattr(chtc_bundle, "REPO_DIR", tmp_path)
    monkeypatch.setenv("RADIO_BENCH_IMAGE_COMMIT", built)
    (tmp_path / "notes.txt").write_text("x\n", encoding="utf-8")
    git("add", "notes.txt")
    git("commit", "-q", "-m", "two")
    assert chtc_bundle.verifier_image_name() == f"rb-verifier-{built}.sif"
    grader.write_text("a = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed since containers were built"):
        chtc_bundle.verifier_image_name()
    git("commit", "-q", "-am", "three")
    with pytest.raises(ValueError, match="grading/g.py"):
        chtc_bundle.verifier_image_name()
    task = {"arm": "00_none", "analyst_sha": "abc1234"}
    assert chtc_bundle.agent_image_name(task) == f"rb-agent-base-abc1234-{built}.sif"

    # Other grader code, new files and deleted files also stop; a long or uppercase id is fine.
    git("checkout", "-q", built)
    extra = tmp_path / "src" / "radio_bench" / "config.py"
    extra.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="radio_bench/config.py"):
        chtc_bundle.verifier_image_name()
    extra.unlink()
    grader.unlink()
    with pytest.raises(ValueError, match="grading/g.py"):
        chtc_bundle.verifier_image_name()
    git("checkout", "-q", "--", "src")
    monkeypatch.setenv("RADIO_BENCH_IMAGE_COMMIT", git("rev-parse", built).upper())
    assert chtc_bundle.verifier_image_name() == f"rb-verifier-{built}.sif"
    sidecar = tmp_path / "images" / "serve_mcp_sidecar.py"
    sidecar.parent.mkdir()
    sidecar.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="serve_mcp_sidecar"):
        chtc_bundle.agent_image_name(task)
    for bad, msg in (("HEAD", "must be a commit id"), ("deadbee", "not in this repo")):
        monkeypatch.setenv("RADIO_BENCH_IMAGE_COMMIT", bad)
        with pytest.raises(ValueError, match=msg):
            chtc_bundle.verifier_image_name()


def test_each_provider_gets_only_its_own_key_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    _committed_models: None,
) -> None:
    monkeypatch.setenv("TACC_BASE_URL", "https://tacc.example/v1")
    task_dir = _make_compiled_task(tmp_path)
    names = {"muse-glimmer": "jetstream.key", "nrp_glm5": "nrp.key", "tacc_kimi": "tacc.key"}
    for model, key in names.items():
        cmd = ["render-agent-sub", "--task-dir", str(task_dir), "--model", model]
        assert chtc_bundle.main(cmd) == 0
        sub = capsys.readouterr().out
        assert f"--key-file {key} " in sub and f"encrypt_input_files = {key}\n" in sub
        assert not [k for k in names.values() if k != key and k in sub]


def test_relay_holds_key_and_allows_one_path(tmp_path_factory: pytest.TempPathFactory) -> None:
    import http.client
    import http.server
    import socket
    import threading

    key = "sk-real-secret-777"
    seen: list[tuple[str, str]] = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.path, self.headers["Authorization"]))
            self.send_response(429)
            self.send_header("Retry-After", "7")
            self.end_headers()
            for part in (b"bad key sk-real-", b"secret-777 end"):  # key split across chunks
                self.wfile.write(part)
                self.wfile.flush()

    up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    sock = tmp_path_factory.mktemp("s") / "l"
    server, prefix = run_ep_agent._start_llm_relay(
        sock,
        base_url=f"http://127.0.0.1:{up.server_port}/api/v1",
        api_key=key,
        api_format="openai_chat_completions",
        model_id="muse-glimmer",
    )

    def call(
        method: str, path: str, model: str = "muse-glimmer"
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("x")
        conn.sock = socket.socket(socket.AF_UNIX)
        conn.sock.connect(str(sock))
        body = json.dumps({"model": model})
        conn.request(method, path, body=body, headers={"Authorization": "Bearer held-by-relay"})
        r = conn.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    try:
        status, headers, body = call("POST", f"{prefix}/chat/completions")
        assert status == 429 and headers["Retry-After"] == "7"
        assert body == b"bad key [redacted] end"
        assert seen == [("/api/v1/chat/completions", f"Bearer {key}")]
        for method, path in (
            ("GET", f"{prefix}/models"),
            ("POST", f"{prefix}/files"),
            ("POST", "http://evil.example/api/v1/other"),
        ):
            assert call(method, path)[0] == 403
        assert call("POST", f"{prefix}/chat/completions", model="bigger-model")[0] == 403
        assert len(seen) == 1
    finally:
        server.shutdown()
        server.server_close()
        up.shutdown()


def test_saved_logs_skip_links_planted_by_the_model(tmp_path: Path) -> None:
    secret = tmp_path / "token.txt"
    secret.write_text("storage-pass", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "notes.txt").write_text("ok", encoding="utf-8")
    (ws / "link.txt").symlink_to(secret)
    (ws / "dirlink").symlink_to(tmp_path)
    copied = run_ep_agent._collect_lightweight_workspace_logs(ws, tmp_path / "out")
    assert copied == ["notes.txt"]


def test_model_area_sees_only_its_folders(tmp_path: Path) -> None:
    """Runs the real locked area: no internet, no job folder, no swapping of its own folders."""
    probe = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--net", "--fork"]
    if subprocess.run([*probe, "true"], capture_output=True, check=False).returncode != 0:
        pytest.skip("namespaces not available here")
    scratch = tmp_path / "j"
    for d in ("workspace", "s", ".condor_creds", "out"):
        (scratch / d).mkdir(parents=True)
    (scratch / ".condor_creds" / "t.use").write_text("storage-pass", encoding="utf-8")
    ws = scratch / "workspace"
    code = (
        "import os, socket\n"
        f"print('FILES', sorted(os.listdir({str(scratch)!r})))\n"
        "for label, act in (\n"
        f"    ('SWAP', lambda: os.rename({str(ws)!r}, {str(scratch / 'x')!r})),\n"
        f"    ('RO', lambda: open({str(scratch / 's' / 'f')!r}, 'w')),\n"
        "    ('NET', lambda: socket.create_connection(('1.1.1.1', 443), 3)),\n"
        "):\n"
        "    try:\n        act(); print(label, 'ALLOWED')\n"
        "    except OSError as e:\n        print(label, 'blocked')\n"
        f"open({str(scratch / 'ast.py')!r}, 'w').write('planted')\n"
        "open('made.txt', 'w').write('ok'); print(os.getcwd())\n"
    )
    rc, timed_out, out = run_ep_agent._run_in_two_level_sandbox(
        [sys.executable, "-I", "-c", code],
        cwd=ws,
        env=dict(os.environ),
        timeout_sec=30.0,
        log_path=None,
        mask_dir=tmp_path / "none",
        view={"scratch": str(scratch), "binds": [[str(ws), False], [str(scratch / "s"), True]]},
    )
    assert (rc, timed_out) == (0, False), out
    assert "FILES ['s', 'workspace']" in out
    for label in ("SWAP", "RO", "NET"):
        assert f"{label} blocked" in out
    assert str(ws) in out and (ws / "made.txt").read_text() == "ok"
    assert not (scratch / "ast.py").exists()


def test_version_mismatch_stops_run() -> None:
    run_ep_agent._check_analyst_version("abc1234", "abc1234def")
    for task_sha, image_sha in (("abc1234", "fff1234"), ("", "abc1234"), ("abc1234", None)):
        with pytest.raises(RuntimeError, match="version mismatch"):
            run_ep_agent._check_analyst_version(task_sha, image_sha)


def test_rate_limit_resumes_same_session_and_keeps_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from radio_bench import agents

    assert run_ep_agent.RATE_LIMIT_MAX_RESUMES == agents._DEFAULT_RATE_LIMIT_MAX_RESUMES
    assert run_ep_agent.RATE_LIMIT_BASE_WAIT_SEC == agents._DEFAULT_RATE_LIMIT_BASE_WAIT_SEC
    assert run_ep_agent.RATE_LIMIT_MAX_WAIT_SEC == agents._DEFAULT_RATE_LIMIT_MAX_WAIT_SEC
    assert run_ep_agent.RATE_LIMIT_RESUME_PROMPT == agents._RATE_LIMIT_RESUME_PROMPT

    limited = json.dumps(
        {
            "type": "error",
            "sessionID": "ses_1",
            "error": {
                "name": "APIError",
                "data": {"message": "Too many", "statusCode": 429, "responseHeaders": {}},
            },
        }
    )
    done = json.dumps({"type": "step_finish", "sessionID": "ses_1", "part": {"reason": "stop"}})
    cmds: list[list[str]] = []
    real_popen = subprocess.Popen

    # Skip the namespaces, keep the real log handling.
    def _fake_popen(cmd, **kw):
        inner = json.loads(cmd[-1])["cmd"]
        cmds.append(inner)
        line = done if "--session" in inner else limited
        return real_popen([sys.executable, "-c", f"print({line!r})"], **kw)

    monkeypatch.setattr(run_ep_agent.subprocess, "Popen", _fake_popen)
    log = tmp_path / "opencode.txt"
    waits: list[float] = []
    kw = {"cwd": tmp_path, "env": dict(os.environ), "log_path": log, "sleep": waits.append}
    rc, timed_out, n = run_ep_agent._run_opencode_with_resume(
        ["opencode", "run"], ["--thinking"], "do it", timeout_sec=900.0, **kw
    )
    assert (rc, timed_out, n, waits) == (0, False, 1, [30.0])
    assert cmds[1][2:4] == ["--session", "ses_1"]
    assert log.read_text().splitlines() == [limited, done]
    assert run_ep_agent.classify_opencode_run(log, exit_code=0, timed_out=False)[0] is None

    # A wait that does not fit in the task's time limit counts as a timeout.
    _, timed_out, _ = run_ep_agent._run_opencode_with_resume(
        ["opencode", "run"], ["--thinking"], "do it", timeout_sec=20.0, **kw
    )
    assert timed_out and waits == [30.0]


def test_pid1_reaper_preserves_nonzero_exit_code_and_timeout(tmp_path: Path) -> None:
    # Child exits with 42 after 0.35s (> one 0.2s select/sleep tick); reaper must return 42, not 0.
    r_fd, w_fd = os.pipe()
    os.set_inheritable(r_fd, True)
    try:
        cfg = {
            "orig_uid": os.getuid(),
            "orig_gid": os.getgid(),
            "mask_dir": None,
            "ctrl_fd": r_fd,
            "timeout_sec": 10.0,
            "cmd": [sys.executable, "-c", "import sys, time; time.sleep(0.35); sys.exit(42)"],
            "cwd": str(tmp_path),
            "use_level2_unshare": False,
        }
        proc = subprocess.run(
            [sys.executable, "-c", run_ep_agent._PID1_REAPER_CODE, json.dumps(cfg)],
            pass_fds=(r_fd,),
            timeout=10.0,
            check=False,
        )
        assert proc.returncode == 42
    finally:
        os.close(r_fd)
        os.close(w_fd)

    # Timeout fires cleanly and exits with 124.
    r_fd2, w_fd2 = os.pipe()
    os.set_inheritable(r_fd2, True)
    try:
        cfg_to = {
            "orig_uid": os.getuid(),
            "orig_gid": os.getgid(),
            "mask_dir": None,
            "ctrl_fd": r_fd2,
            "timeout_sec": 0.4,
            "cmd": [sys.executable, "-c", "import time; time.sleep(10)"],
            "cwd": str(tmp_path),
            "use_level2_unshare": False,
        }
        proc_to = subprocess.run(
            [sys.executable, "-c", run_ep_agent._PID1_REAPER_CODE, json.dumps(cfg_to)],
            pass_fds=(r_fd2,),
            timeout=10.0,
            check=False,
        )
        assert proc_to.returncode == 124
    finally:
        os.close(r_fd2)
        os.close(w_fd2)


def test_early_failures_still_write_outputs_and_ifreq_is_40_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing --key-file must be caught inside try: so both ws_handoff.tar.zst and out/agent_result.tar.gz exist.
    ag_dir = tmp_path / "missing_key_work"
    ag_dir.mkdir()
    monkeypatch.chdir(ag_dir)
    monkeypatch.setenv("_CONDOR_SCRATCH_DIR", str(ag_dir))
    rc_ag = run_ep_agent.main(["--key-file", "missing.key"])
    assert rc_ag == 1
    assert (ag_dir / "ws_handoff.tar.zst").is_file()
    assert (ag_dir / "out" / "agent_result.tar.gz").is_file()
    with tarfile.open(ag_dir / "out" / "agent_result.tar.gz", mode="r:gz") as tf:
        meta_fh = tf.extractfile("agent_meta.json")
        assert meta_fh is not None
        meta = json.loads(meta_fh.read().decode("utf-8"))
        assert meta["exception_type"] == "FileNotFoundError"

    # Verifier with /tmp scratch must be caught inside try: and still write out/verifier_result.tar.gz.
    ver_dir = tmp_path / "bad_scratch_ver"
    ver_dir.mkdir()
    monkeypatch.chdir(ver_dir)
    monkeypatch.setenv("_CONDOR_SCRATCH_DIR", "/tmp/bad_scratch_ver")
    rc_ver = run_ep_verifier.main(["--handoff-tar", "missing.tar.zst"])
    assert rc_ver == 1
    assert (ver_dir / "out" / "verifier_result.tar.gz").is_file()
    with tarfile.open(ver_dir / "out" / "verifier_result.tar.gz", mode="r:gz") as tf:
        vmeta_fh = tf.extractfile("verifier_meta.json")
        assert vmeta_fh is not None
        vmeta = json.loads(vmeta_fh.read().decode("utf-8"))
        assert vmeta["exception_type"] == "RuntimeError"

    # Linux x86_64 struct ifreq is 40 bytes (16sH22x), not 32 bytes (16sH14x).
    assert struct.calcsize("16sH22x") == 40
    assert "16sH22x" in run_ep_verifier._OFFLINE_NETNS_LAUNCHER_CODE
    assert "16sH14x" not in run_ep_verifier._OFFLINE_NETNS_LAUNCHER_CODE


def test_agent_sub_runs_do_not_overwrite_each_other() -> None:
    url = "osdf:///x/handoff_$(Cluster)_$(Process).tar.zst"
    text = chtc_bundle.render_agent_sub(container_image="a.sif", handoff_osdf_url=url, runs=6)
    assert text.rstrip().endswith("queue 6")
    for want in ("agent_result_$(Cluster)_$(Process).tar.gz", "agent_$(Cluster)_$(Process).out"):
        assert want in text
    with pytest.raises(ValueError, match="Process"):
        chtc_bundle.render_agent_sub(container_image="a.sif", handoff_osdf_url="osdf:///x", runs=2)
    with pytest.raises(ValueError, match="at least 1"):
        chtc_bundle.render_agent_sub(container_image="a.sif", handoff_osdf_url=url, runs=0)


def test_mcp_unix_probe_sends_host_port_and_handles_non_json(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    import http.server

    expected_port = 18421
    expected_host = f"127.0.0.1:{expected_port}"
    seen: list[tuple[str, str, str | None]] = []
    seen_sessions: list[str | None] = []
    mode = {"corrupt_200": False}

    class FakeMCP(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, *_args: Any) -> None:
            pass

        def _send(
            self,
            status: int,
            body: bytes,
            ctype: str = "text/plain; charset=utf-8",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(body)
            self.close_connection = True

        def _check_host(self) -> bool:
            host = self.headers.get("Host")
            seen.append((self.command, self.path, host))
            if host != expected_host:
                self._send(421, b"Invalid Host header")
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_host():
                return
            self._send(404, b"Not Found")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length else b""
            if not self._check_host():
                return
            if mode["corrupt_200"]:
                self._send(200, b"<html>not json</html>", "text/html")
                return
            req = json.loads(raw.decode("utf-8"))
            method = req.get("method")
            if method == "initialize":
                body = json.dumps(
                    {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {}}}
                ).encode()
                self._send(200, body, "application/json", {"Mcp-Session-Id": "sess-1"})
            elif method == "notifications/initialized":
                self._send(202, b"")
            elif method == "tools/call":
                seen_sessions.append(self.headers.get("Mcp-Session-Id"))
                body = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "result": {
                            "content": [{"type": "text", "text": "ok"}],
                            "isError": False,
                        },
                    }
                ).encode()
                self._send(200, body, "application/json")
            else:
                self._send(400, b"unknown method")

    sock = tmp_path_factory.mktemp("s") / "m0"
    server = run_ep_agent._start_unix_server(sock, FakeMCP)
    fake_proc = mock.Mock()
    fake_proc.poll.return_value = None
    try:
        # Positive path: _wait_for_sockets and _probe_mcp_task_spec send Host: 127.0.0.1:<port>.
        run_ep_agent._wait_for_sockets(
            [(sock, expected_port)], sidecar_proc=fake_proc, timeout_sec=5.0
        )
        res_ok = run_ep_agent._probe_mcp_task_spec(sock, port=expected_port)
        assert res_ok["ok"] is True
        assert res_ok["init_status"] == 200
        assert res_ok["call_status"] == 200
        assert res_ok["has_result"] is True
        assert [h for _, _, h in seen] == [expected_host] * 4
        assert seen_sessions == ["sess-1"]

        # Negative control 1: omitting port reproduces Host: 127.0.0.1 -> 421 plain-text failure
        # without raising JSONDecodeError, reporting status + body snippet.
        seen.clear()
        res_421 = run_ep_agent._probe_mcp_task_spec(sock)
        assert res_421["ok"] is False
        assert res_421["init_status"] == 421
        assert res_421["call_status"] is None
        assert "421" in res_421["error"]
        assert "Invalid Host header" in res_421["body_snippet"]
        assert seen == [("POST", "/mcp", "127.0.0.1")]

        # Negative control 2: 200 OK with non-JSON body never silently succeeds.
        mode["corrupt_200"] = True
        res_bad = run_ep_agent._probe_mcp_task_spec(sock, port=expected_port)
        assert res_bad["ok"] is False
        assert res_bad["init_status"] == 200
        assert "200" in res_bad["error"]
        assert "not json" in res_bad["body_snippet"]
    finally:
        server.shutdown()
        server.server_close()
