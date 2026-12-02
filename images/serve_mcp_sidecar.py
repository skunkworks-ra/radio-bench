#!/usr/bin/env python3
"""Supervisor launching ms-inspect, ms-modify, and ms-create FastMCP servers over HTTP."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

DEFAULT_SERVERS: list[tuple[str, str, str]] = [
    ("ms-inspect", "RADIO_MCP_PORT_MS_INSPECT", "8000"),
    ("ms-modify", "RADIO_MCP_PORT_MS_MODIFY", "8001"),
    ("ms-create", "RADIO_MCP_PORT_MS_CREATE", "8002"),
]

SERVER_MODULES: dict[str, str] = {
    "ms-inspect": "ms_inspect.server",
    "ms-modify": "ms_modify.server",
    "ms-create": "ms_create.server",
}

DEFAULT_VENV_BIN_DIR = Path("/opt/casa-venv/bin")
DEFAULT_MCP_SITE_PACKAGES = Path("/opt/mcp/site-packages")
DEFAULT_MCP_ANALYST_ROOT = Path("/opt/mcp/radio-analyst")


def _truthy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_server_command(
    binary: str,
    *,
    env: Mapping[str, str] | None = None,
    bin_dir: Path | str = DEFAULT_VENV_BIN_DIR,
    python_executable: str | None = None,
) -> tuple[list[str], bool]:
    """Return `(command, used_module)` for launching one MCP server.

    Prefers the installed console script under `bin_dir` for backwards
    compatibility with Harbor Docker Compose unless `RADIO_MCP_USE_MODULE=1`
    is set or the binary is absent, in which case it falls back to
    `[sys.executable, "-m", module]`.
    """
    eff_env = os.environ if env is None else env
    force_module = _truthy_env(eff_env.get("RADIO_MCP_USE_MODULE"))
    bin_path = Path(bin_dir) / binary
    if not force_module and bin_path.is_file() and os.access(bin_path, os.X_OK):
        return [str(bin_path)], False
    module = SERVER_MODULES[binary]
    py_exe = python_executable or sys.executable
    return [py_exe, "-m", module], True


def build_server_env(
    base_env: Mapping[str, str],
    *,
    host: str,
    port: str,
    mcp_dir: str,
    used_module: bool,
    mcp_site_packages: Path = DEFAULT_MCP_SITE_PACKAGES,
    mcp_analyst_root: Path = DEFAULT_MCP_ANALYST_ROOT,
) -> dict[str, str]:
    """Build the child environment while preserving `PYTHONPATH` for worker subprocesses."""
    env = dict(base_env)
    env["RADIO_MCP_TRANSPORT"] = "http"
    env["RADIO_MCP_HOST"] = host
    env["RADIO_MCP_PORT"] = port
    env["RADIO_MCP_DIR"] = mcp_dir
    if used_module:
        if mcp_site_packages.is_dir():
            site_str = str(mcp_site_packages)
            existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            if site_str not in existing_pp:
                existing_pp.append(site_str)
                env["PYTHONPATH"] = os.pathsep.join(existing_pp)
        if not env.get("RADIO_ANALYST_ROOT", "").strip() and mcp_analyst_root.is_dir():
            env["RADIO_ANALYST_ROOT"] = str(mcp_analyst_root)
    return env


def main() -> int:
    mcp_dir = os.environ.get("RADIO_MCP_DIR", "/workspace/.radio_mcp")
    os.makedirs(mcp_dir, exist_ok=True)
    with contextlib.suppress(PermissionError):
        os.chmod(mcp_dir, 0o775)
    host = os.environ.get("RADIO_MCP_HOST", "0.0.0.0")

    procs: list[tuple[str, subprocess.Popen[bytes]]] = []
    stopping = False

    def _terminate_all(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _terminate_all)
    signal.signal(signal.SIGINT, _terminate_all)

    try:
        for binary, port_env, default_port in DEFAULT_SERVERS:
            port = os.environ.get(port_env, default_port).strip() or default_port
            cmd, used_module = resolve_server_command(binary, env=os.environ)
            env = build_server_env(
                os.environ,
                host=host,
                port=port,
                mcp_dir=mcp_dir,
                used_module=used_module,
            )
            proc = subprocess.Popen(
                cmd,
                env=env,
                start_new_session=True,
            )
            procs.append((binary, proc))
            print(
                f"[mcp-sidecar] started {binary} ({' '.join(cmd)}) on {host}:{port} "
                f"(pid={proc.pid})",
                flush=True,
            )

        while not stopping:
            for binary, proc in procs:
                rc = proc.poll()
                if rc is not None:
                    print(f"[mcp-sidecar] {binary} exited with rc={rc}; shutting down", flush=True)
                    return rc if rc > 0 else (128 + abs(rc) if rc < 0 else 1)
            time.sleep(0.5)
    finally:
        for _, proc in procs:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        for _, proc in procs:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
