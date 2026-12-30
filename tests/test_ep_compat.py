"""Unit tests for CHTC Execution Point (Apptainer) compatibility patches and images."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from radio_bench.grading import runner
from radio_bench.grading.extractors import common

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = REPO_ROOT / "images"
SIDECAR_SCRIPT = IMAGES_DIR / "serve_mcp_sidecar.py"


def _load_sidecar_module() -> Any:
    spec = importlib.util.spec_from_file_location("serve_mcp_sidecar", SIDECAR_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hide_container_sentinels(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if str(self) in {"/.dockerenv", "/run/.containerenv"}:
            return False
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _fake_exists)


# ---------------------------------------------------------------------------
# Apptainer / Singularity container detection (common.py & runner.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_var", ["APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"])
def test_running_in_container_detects_apptainer_and_singularity(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
) -> None:
    _hide_container_sentinels(monkeypatch)
    monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
    monkeypatch.setenv(env_var, "/srv/images/rb-verifier-v1.sif")

    assert common._running_in_container() is True


@pytest.mark.parametrize(
    ("apptainer_val", "singularity_val"),
    [
        (None, None),
        ("", ""),
        ("   ", "\t\n"),
    ],
)
def test_running_in_container_negative_controls(
    monkeypatch: pytest.MonkeyPatch,
    apptainer_val: str | None,
    singularity_val: str | None,
) -> None:
    _hide_container_sentinels(monkeypatch)
    if apptainer_val is None:
        monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    else:
        monkeypatch.setenv("APPTAINER_CONTAINER", apptainer_val)
    if singularity_val is None:
        monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
    else:
        monkeypatch.setenv("SINGULARITY_CONTAINER", singularity_val)

    assert common._running_in_container() is False


def test_resolve_scratch_root_uses_var_tmp_under_apptainer_and_host_cfg_outside(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _hide_container_sentinels(monkeypatch)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)

    fake_var_tmp = tmp_path / "fake_var_tmp"
    fake_var_tmp.mkdir()
    host_cfg_tmp = tmp_path / "host_cfg_tmp"

    class _FakeCfg:
        tmp_dir = host_cfg_tmp

    import radio_bench.config as rb_config

    monkeypatch.setattr(rb_config, "load_bench_config", lambda: _FakeCfg())

    orig_path = common.Path

    def _redirect_var_tmp(arg: Any) -> Path:
        s = str(arg)
        if s == "/var/tmp":
            return fake_var_tmp
        if s == "/var/tmp/radio-bench-verifier":
            return fake_var_tmp / "radio-bench-verifier"
        return orig_path(arg)

    monkeypatch.setattr(common, "Path", _redirect_var_tmp)
    monkeypatch.setattr(
        common.os,
        "access",
        lambda p, mode: True if str(p) == "/var/tmp" else os.access(p, mode),
    )

    # Positive: inside Apptainer -> uses container /var/tmp without loading host bench config.
    monkeypatch.setenv("APPTAINER_CONTAINER", "/srv/images/rb-verifier-v1.sif")
    got_in = common.resolve_scratch_root()
    assert got_in == fake_var_tmp / "radio-bench-verifier"
    assert got_in.is_dir()

    # Negative control: outside container -> falls back to host bench config tmp_dir.
    monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    got_out = common.resolve_scratch_root()
    assert got_out == host_cfg_tmp
    assert got_out.is_dir()


@pytest.mark.parametrize("env_var", ["APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"])
def test_configure_container_scratch_env_recognizes_apptainer_and_respects_tmpdir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_var: str,
) -> None:
    _hide_container_sentinels(monkeypatch)
    monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)

    fake_var_tmp = tmp_path / "var_tmp"
    fake_var_tmp.mkdir()
    host_cfg_tmp = tmp_path / "host_tmp"

    class _FakeCfg:
        tmp_dir = host_cfg_tmp
        casaconfig_path = tmp_path / "missing_casa_cfg.py"

    import radio_bench.config as rb_config

    monkeypatch.setattr(rb_config, "load_bench_config", lambda: _FakeCfg())

    orig_path = runner.Path

    def _redirect_runner_path(arg: Any) -> Path:
        if str(arg) == "/var/tmp":
            return fake_var_tmp
        return orig_path(arg)

    monkeypatch.setattr(runner, "Path", _redirect_runner_path)

    # Positive: unset TMPDIR under Apptainer/Singularity uses container /var/tmp.
    monkeypatch.setenv(env_var, "/cvmfs/images/rb-verifier-v1.sif")
    monkeypatch.delenv("TMPDIR", raising=False)
    scratch = runner.configure_container_scratch_env(task_hint="ep")
    assert scratch.parent == fake_var_tmp
    assert scratch.name == f"verifier_ep_{os.getpid()}"
    assert os.environ["TMPDIR"] == str(scratch)
    assert os.environ["MPLCONFIGDIR"] == str(scratch / "mplconfig")
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"

    # Existing non-/tmp TMPDIR (e.g., $SCRATCH/var_tmp on EP) must be respected.
    ep_scratch_tmp = tmp_path / "ep_scratch_tmp"
    ep_scratch_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(ep_scratch_tmp))
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    scratch_ep = runner.configure_container_scratch_env(task_hint="ep")
    assert scratch_ep.parent == ep_scratch_tmp.resolve()


def test_configure_container_scratch_env_negative_control_falls_back_to_bench_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _hide_container_sentinels(monkeypatch)
    monkeypatch.delenv("APPTAINER_CONTAINER", raising=False)
    monkeypatch.delenv("SINGULARITY_CONTAINER", raising=False)
    monkeypatch.setenv("TMPDIR", "/tmp")
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)

    host_cfg_tmp = tmp_path / "host_cfg_tmp"

    class _FakeCfg:
        tmp_dir = host_cfg_tmp
        casaconfig_path = tmp_path / "missing_casa_cfg.py"

    import radio_bench.config as rb_config

    monkeypatch.setattr(rb_config, "load_bench_config", lambda: _FakeCfg())

    scratch = runner.configure_container_scratch_env(task_hint="host")
    assert scratch.parent == host_cfg_tmp
    assert scratch.is_dir()


# ---------------------------------------------------------------------------
# serve_mcp_sidecar.py binary vs module fallback and PYTHONPATH inheritance
# ---------------------------------------------------------------------------


def test_sidecar_prefers_binary_when_present_and_falls_back_to_module(
    tmp_path: Path,
) -> None:
    mod = _load_sidecar_module()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    for binary in ("ms-inspect", "ms-modify", "ms-create"):
        script = bin_dir / binary
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        script.chmod(0o755)

    # Backwards-compatible Docker Compose mode: existing executable binary wins.
    cmd, used_module = mod.resolve_server_command(
        "ms-inspect",
        env={},
        bin_dir=bin_dir,
        python_executable="/opt/casa-venv/bin/python",
    )
    assert cmd == [str(bin_dir / "ms-inspect")]
    assert used_module is False

    # Explicit RADIO_MCP_USE_MODULE=1 forces `python -m <module>` even when binary exists.
    for binary, expected_module in (
        ("ms-inspect", "ms_inspect.server"),
        ("ms-modify", "ms_modify.server"),
        ("ms-create", "ms_create.server"),
    ):
        cmd_mod, used_mod = mod.resolve_server_command(
            binary,
            env={"RADIO_MCP_USE_MODULE": "1"},
            bin_dir=bin_dir,
            python_executable="/opt/casa-venv/bin/python",
        )
        assert cmd_mod == ["/opt/casa-venv/bin/python", "-m", expected_module]
        assert used_mod is True

    # Missing binary automatically falls back to `python -m <module>`.
    empty_bin_dir = tmp_path / "empty_bin"
    empty_bin_dir.mkdir()
    cmd_fb, used_fb = mod.resolve_server_command(
        "ms-modify",
        env={},
        bin_dir=empty_bin_dir,
        python_executable="/opt/casa-venv/bin/python",
    )
    assert cmd_fb == ["/opt/casa-venv/bin/python", "-m", "ms_modify.server"]
    assert used_fb is True


def test_sidecar_build_server_env_preserves_pythonpath_and_worker_inheritance(
    tmp_path: Path,
) -> None:
    mod = _load_sidecar_module()
    site_pkgs = tmp_path / "opt_mcp" / "site-packages"
    analyst_root = tmp_path / "opt_mcp" / "radio-analyst"
    site_pkgs.mkdir(parents=True)
    analyst_root.mkdir(parents=True)

    # Caller-provided PYTHONPATH is preserved verbatim.
    custom_pp = f"{site_pkgs}{os.pathsep}{tmp_path / 'extra'}"
    env_custom = mod.build_server_env(
        {"PYTHONPATH": custom_pp, "RADIO_ANALYST_ROOT": str(analyst_root)},
        host="127.0.0.1",
        port="18000",
        mcp_dir=str(tmp_path / "mcp_dir"),
        used_module=True,
        mcp_site_packages=site_pkgs,
        mcp_analyst_root=analyst_root,
    )
    assert env_custom["PYTHONPATH"] == custom_pp
    assert env_custom["RADIO_ANALYST_ROOT"] == str(analyst_root)
    assert env_custom["RADIO_MCP_TRANSPORT"] == "http"
    assert env_custom["RADIO_MCP_HOST"] == "127.0.0.1"
    assert env_custom["RADIO_MCP_PORT"] == "18000"

    # Pre-existing PYTHONPATH omitting /opt/mcp/site-packages preserves caller precedence
    # and appends /opt/mcp/site-packages when present.
    pilot_pp = str(tmp_path / "pilot_libs")
    env_pilot = mod.build_server_env(
        {"PYTHONPATH": pilot_pp},
        host="127.0.0.1",
        port="18002",
        mcp_dir=str(tmp_path / "mcp_dir"),
        used_module=True,
        mcp_site_packages=site_pkgs,
        mcp_analyst_root=analyst_root,
    )
    assert env_pilot["PYTHONPATH"] == f"{pilot_pp}{os.pathsep}{site_pkgs}"

    # Empty PYTHONPATH in module mode defaults to existing /opt/mcp/site-packages.
    env_default = mod.build_server_env(
        {},
        host="127.0.0.1",
        port="18001",
        mcp_dir=str(tmp_path / "mcp_dir"),
        used_module=True,
        mcp_site_packages=site_pkgs,
        mcp_analyst_root=analyst_root,
    )
    assert env_default["PYTHONPATH"] == str(site_pkgs)
    assert env_default["RADIO_ANALYST_ROOT"] == str(analyst_root)

    # Binary mode does not inject /opt/mcp/site-packages into PYTHONPATH.
    env_bin = mod.build_server_env(
        {},
        host="0.0.0.0",
        port="8000",
        mcp_dir="/workspace/.radio_mcp",
        used_module=False,
        mcp_site_packages=site_pkgs,
        mcp_analyst_root=analyst_root,
    )
    assert "PYTHONPATH" not in env_bin

    # End-to-end check: child launched via `python -m` inherits PYTHONPATH and forwards sys.path
    # into a dispatch.py-style worker subprocess.
    pkg_dir = site_pkgs / "ms_inspect"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("MARKER = 'ep-mcp-ok'\n", encoding="utf-8")
    (pkg_dir / "worker_probe.py").write_text(
        "import ms_inspect\nprint(ms_inspect.MARKER)\n",
        encoding="utf-8",
    )
    (pkg_dir / "server.py").write_text(
        "import os, subprocess, sys\n"
        "child_env = dict(os.environ)\n"
        "child_env['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)\n"
        "out = subprocess.check_output(\n"
        "    [sys.executable, '-m', 'ms_inspect.worker_probe'],\n"
        "    env=child_env,\n"
        "    text=True,\n"
        ").strip()\n"
        "print(f'server->{out}')\n",
        encoding="utf-8",
    )

    cmd, used_mod = mod.resolve_server_command(
        "ms-inspect",
        env={"RADIO_MCP_USE_MODULE": "1"},
        bin_dir=tmp_path / "missing_bin",
        python_executable=sys.executable,
    )
    assert used_mod is True
    proc = subprocess.run(
        cmd,
        env=env_default,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "server->ep-mcp-ok"


# ---------------------------------------------------------------------------
# EP Containerfiles and build_ep_sifs.sh sanity assertions
# ---------------------------------------------------------------------------


def test_ep_agent_base_containerfile_invariants() -> None:
    text = (IMAGES_DIR / "ep-agent-base.Containerfile").read_text(encoding="utf-8")

    # Guarded TMPDIR and MPLCONFIGDIR in /etc/profile.d/casa-venv.sh (never unguarded).
    assert 'export TMPDIR="${TMPDIR:-/var/tmp}"' in text
    assert 'export MPLCONFIGDIR="${MPLCONFIGDIR:-/var/tmp/mplconfig}"' in text
    assert 'export TMPDIR="/var/tmp"' not in text
    assert 'export MPLCONFIGDIR="/var/tmp/mplconfig"' not in text

    # Required base runtime dependencies and offline CASA setup.
    assert "zstd" in text
    assert "six>=1.16" in text
    assert "ca-certificates" in text
    assert "casatools==6.7.6.14" in text
    assert "casatasks==6.7.6.14" in text
    assert "OPENCODE_VERSION=1.19.5" in text
    assert "run-step.sh" in text
    assert "/opt/casa-data" in text
    assert "/etc/casa/config.py" in text
    assert "chmod -R a+rX" in text

    # Zero radio-analyst or radio-bench code in base agent image.
    assert "/opt/mcp" not in text
    assert "/opt/radio-bench" not in text
    assert "serve_mcp_sidecar.py" not in text


def test_ep_agent_mcp_containerfile_separates_opt_mcp_from_casa_venv() -> None:
    text = (IMAGES_DIR / "ep-agent-mcp.Containerfile").read_text(encoding="utf-8")

    assert "EP_AGENT_BASE_IMAGE" in text
    assert "mcp[cli]>=1.0,<2" in text
    assert "bokeh>=3.4" in text
    assert "COPY radio-analyst-src /opt/mcp/radio-analyst" in text
    assert "COPY serve_mcp_sidecar.py /usr/local/bin/serve-mcp-sidecar.py" in text
    assert "--target /opt/mcp/site-packages" in text
    assert "chmod -R a+rX" in text
    assert "test -d /opt/mcp/radio-analyst/.claude/skills/casa-docs/tasks" in text
    assert "find_spec(m) is None" in text
    assert "PYTHONPATH=/opt/mcp/site-packages" in text

    # Zero radio-bench or test code in agent MCP image.
    assert "/opt/radio-bench" not in text
    assert "radio-bench-src" not in text


def test_ep_verifier_containerfile_invariants() -> None:
    text = (IMAGES_DIR / "ep-verifier.Containerfile").read_text(encoding="utf-8")

    assert "EP_CASA_BASE_IMAGE" in text
    assert "httpx>=0.27" in text
    assert "tomli-w>=1.0" in text
    assert "zstd" in text
    assert "RADIO_BENCH_REPO_ROOT=/opt/radio-bench" in text
    assert "COPY radio-bench-src /opt/radio-bench" in text
    assert "--no-deps" in text
    assert "chmod -R a+rX" in text

    # Zero opencode or radio-analyst code in verifier image.
    assert "opencode.ai/install" not in text
    assert "/opt/mcp" not in text
    assert "test ! -e /usr/local/bin/opencode" in text


def test_build_ep_sifs_script_syntax_and_flags() -> None:
    script = IMAGES_DIR / "build_ep_sifs.sh"
    assert script.is_file()

    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    help_res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0, help_res.stderr
    assert "--tag" not in help_res.stdout
    assert "--only" in help_res.stdout

    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "linux/amd64" in text
    assert "docker.io/kaczmarj/apptainer:latest" in text
    assert "--entrypoint apptainer" in text
    assert 'cp "$REPO_ROOT/configs/models.toml"' in text
    assert 'cp -r "$REPO_ROOT/configs"' not in text
    assert "rb-agent-base" in text
    assert "rb-agent-mcp" in text
    assert '"rb-agent-base" "$ANALYST_TAG"' in text
    assert '"rb-agent-mcp" "$ANALYST_TAG"' in text
    assert '"rb-verifier" "$BENCH_SHA"' in text
    assert "Uncommitted changes" in text
    assert "HOST_CASA_DATA" not in text  # CASA data comes from PyPI, not this machine
    assert "RADIO_ANALYST_REPO" in text
    assert "\u2013" not in text and "\u2014" not in text
