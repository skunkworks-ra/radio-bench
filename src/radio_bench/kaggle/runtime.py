"""Runtime workspace, path-jailed CASA tools, and isolated subprocess grading for Kaggle Benchmarks.

Zero grading logic is duplicated here: every physical score comes directly from
``radio_bench.grading.guide.runner`` or ``radio_bench.grading.runner`` executed in a
clean subprocess whose stdout, stderr, metrics, and CASA logs are never leaked into
public notebook output or ``*.run.json`` artifacts.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from radio_bench.config import is_under_slash_tmp, reject_slash_tmp

GraderKind = Literal["guide", "rubric"]

_FORBIDDEN_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kaggle input path", re.compile(r"/kaggle/input\b")),
    ("tests mount path", re.compile(r"(?<![A-Za-z0-9_])/tests(?:/|\b)")),
    (
        "reference truth filename",
        re.compile(r"\b(reference\.json|cal_summary\.npz|ground_truth\.json)\b"),
    ),
)


def resolve_scratch_base(explicit: Path | None = None) -> Path:
    """Resolve a writable scratch root outside ``/tmp`` and outside ``/kaggle/working``."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    env_scratch = os.environ.get("RADIO_BENCH_KAGGLE_SCRATCH", "").strip()
    if env_scratch:
        candidates.append(Path(env_scratch).expanduser())
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK) and not is_under_slash_tmp(var_tmp):
        candidates.append(var_tmp / "radio_bench_kaggle")
    candidates.append(Path.cwd() / ".work" / "kaggle_scratch")

    for cand in candidates:
        resolved = cand.resolve()
        if is_under_slash_tmp(resolved):
            continue
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(resolved, os.W_OK):
            return reject_slash_tmp(resolved, label="kaggle_scratch")
    raise RuntimeError(
        "Could not find a writable non-/tmp scratch directory; set RADIO_BENCH_KAGGLE_SCRATCH."
    )


def resolve_casa_data_dir(explicit: Path | None = None) -> Path | None:
    """Locate offline CASA measures/rundata without contacting NRAO servers.

    Search order:
    1. Explicit path or ``RADIO_BENCH_CASA_DATA_DIR``.
    2. Attached Kaggle Dataset under ``/kaggle/input/*casa*``.
    3. Installed PyPI ``casadata`` package (``casadata.datapath``).
    4. Container ``/opt/casa-data`` or user ``~/.casa/data``.
    """
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    env_dir = os.environ.get("RADIO_BENCH_CASA_DATA_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for child in sorted(kaggle_input.iterdir()):
            if "casa" in child.name.lower() and child.is_dir():
                candidates.append(child)
                nested = child / "casa-data"
                if nested.is_dir():
                    candidates.append(nested)

    with contextlib.suppress(Exception):
        import casadata  # type: ignore[import-not-found]

        dp = getattr(casadata, "datapath", None)
        if dp:
            candidates.append(Path(str(dp)))

    candidates.extend([Path("/opt/casa-data"), Path.home() / ".casa" / "data"])

    for cand in candidates:
        if cand.is_dir() and ((cand / "geodetic").is_dir() or (cand / "ephemerides").is_dir()):
            return cand.resolve()
    return None


def ensure_casa_site_config(
    config_dir: Path,
    *,
    casa_data_dir: Path | None = None,
) -> Path:
    """Write an offline ``CASASITECONFIG`` file disabling NRAO auto-updates."""
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_dir / "casaconfig_offline.py"
    resolved_data = resolve_casa_data_dir(casa_data_dir)
    lines = [
        "data_auto_update = False",
        "measures_auto_update = False",
    ]
    if resolved_data is not None:
        p_repr = repr(str(resolved_data))
        lines.insert(0, f"datapath = [{p_repr}]")
        lines.insert(0, f"measurespath = {p_repr}")
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def _build_casa_env(
    scratch_tmp: Path,
    *,
    casa_data_dir: Path | None = None,
    omp_threads: int = 4,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    scratch_tmp.mkdir(parents=True, exist_ok=True)
    mpl_dir = scratch_tmp / "mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    site_cfg = ensure_casa_site_config(scratch_tmp, casa_data_dir=casa_data_dir)

    env = dict(os.environ)
    env.update(
        {
            "CASASITECONFIG": str(site_cfg),
            "TMPDIR": str(scratch_tmp),
            "MPLCONFIGDIR": str(mpl_dir),
            "OMP_NUM_THREADS": str(omp_threads),
            "OMP_WAIT_POLICY": "PASSIVE",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    return env


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    """Extract a ``.tar.gz``/``.tgz``/``.tar.zst`` archive safely without path traversal."""
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".tar.zst") or name.endswith(".tzst"):
        subprocess.run(
            ["tar", "--zstd", "-xf", str(archive), "-C", str(dest)],
            check=True,
            capture_output=True,
            text=True,
        )
        return
    with tarfile.open(archive, "r:*") as tf:
        dest_resolved = dest.resolve()
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe archive member outside destination: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Symlink/hardlink member disallowed in MS archive: {member.name}")
        tf.extractall(dest)


def _locate_extracted_ms(root: Path) -> Path:
    if (root / "table.dat").is_file():
        return root
    candidates = sorted(p for p in root.rglob("*.ms") if p.is_dir() and (p / "table.dat").is_file())
    if not candidates:
        raise FileNotFoundError(f"No Measurement Set (.ms with table.dat) found under {root}")
    return candidates[0]


def _stage_ms(seed_path: Path, target_ms: Path, extract_tmp: Path) -> None:
    """Copy a seed MS directory or extract a compressed MS archive to ``target_ms``.

    Preserves ``table.lock`` files because casacore stores table sync/row-count metadata
    inside them; deleting ``table.lock`` can silently zero subtable row counts.
    """
    if seed_path.is_dir():
        shutil.copytree(seed_path, target_ms)
        return
    if not seed_path.is_file():
        raise FileNotFoundError(f"Seed MS path does not exist: {seed_path}")
    extract_tmp.mkdir(parents=True, exist_ok=True)
    _safe_extract_tar(seed_path, extract_tmp)
    extracted = _locate_extracted_ms(extract_tmp)
    shutil.move(str(extracted), str(target_ms))


class WorkspaceSession:
    """Ephemeral writable workspace staged outside ``/tmp`` and ``/kaggle/working``."""

    def __init__(
        self,
        seed_ms: Path,
        *,
        task_id: str,
        seed_calibrators_ms: Path | None = None,
        scratch_base: Path | None = None,
        link_slash_workspace: bool = False,
    ) -> None:
        self.seed_ms = Path(seed_ms)
        self.seed_calibrators_ms = Path(seed_calibrators_ms) if seed_calibrators_ms else None
        self.task_id = task_id
        self.scratch_base = resolve_scratch_base(scratch_base)
        self.link_slash_workspace = link_slash_workspace
        self._root: Path | None = None
        self._ws: Path | None = None
        self._created_symlink = False

    @property
    def workspace(self) -> Path:
        if self._ws is None:
            raise RuntimeError("WorkspaceSession has not been entered")
        return self._ws

    def __enter__(self) -> Path:
        run_tag = f"rb_{self.task_id}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self._root = self.scratch_base / run_tag
        self._ws = self._root / "workspace"
        self._ws.mkdir(parents=True, exist_ok=True)

        extract_tmp = self._root / "extract_input"
        _stage_ms(self.seed_ms, self._ws / "input.ms", extract_tmp)
        shutil.rmtree(extract_tmp, ignore_errors=True)

        if self.seed_calibrators_ms is not None:
            cal_tmp = self._root / "extract_cal"
            _stage_ms(self.seed_calibrators_ms, self._ws / "calibrators.ms", cal_tmp)
            shutil.rmtree(cal_tmp, ignore_errors=True)

        if self.link_slash_workspace:
            slash_ws = Path("/workspace")
            if not slash_ws.exists() and not slash_ws.is_symlink():
                with contextlib.suppress(OSError):
                    slash_ws.symlink_to(self._ws)
                    self._created_symlink = True

        return self._ws

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._created_symlink:
            with contextlib.suppress(OSError):
                Path("/workspace").unlink()
            self._created_symlink = False
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None
            self._ws = None


def check_no_active_locks(ws: Path) -> list[str]:
    """Return workspace-relative paths of any CASA tables holding an active POSIX fcntl lock."""
    from radio_bench.grading.extractors.common import has_active_table_lock

    ws_resolved = ws.resolve()
    locked: list[str] = []
    for tdat in sorted(ws_resolved.rglob("table.dat")):
        table_dir = tdat.parent
        if has_active_table_lock(table_dir):
            locked.append(str(table_dir.relative_to(ws_resolved)))
    return locked


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 40
    return f"{text[:head]}\n... [truncated {len(text) - max_chars} chars] ...\n{text[-tail:]}"


def build_workspace_tools(
    ws: Path,
    *,
    casa_python: str | None = None,
    casa_data_dir: Path | None = None,
    omp_threads: int = 4,
    max_output_chars: int = 12000,
    default_timeout_sec: float = 300.0,
) -> list[Callable[..., Any]]:
    """Build path-jailed workspace & CASA Python tools for ``kbench`` ``llm.prompt(tools=...)``.

    All paths starting with ``/workspace`` are mapped transparently into ``ws``.
    Any path resolving outside ``ws`` raises ``PermissionError``.
    """
    ws_resolved = ws.resolve()
    py_exe = casa_python or sys.executable

    def _jail_path(raw: str) -> Path:
        raw_clean = raw.strip()
        if not raw_clean or raw_clean in {".", "/workspace", "/workspace/"}:
            candidate = ws_resolved
        elif raw_clean.startswith("/workspace/"):
            rel = raw_clean.removeprefix("/workspace/")
            candidate = ws_resolved / rel
        elif os.path.isabs(raw_clean):
            candidate = Path(raw_clean)
        else:
            candidate = ws_resolved / raw_clean

        resolved = candidate.resolve()
        if not resolved.is_relative_to(ws_resolved):
            raise PermissionError(
                f"Access outside workspace is forbidden: {raw!r} resolves outside {ws_resolved}"
            )
        return resolved

    def list_workspace_files(subdir: str = ".") -> str:
        """List files and directories inside the workspace (max depth 2)."""
        target = _jail_path(subdir)
        if not target.exists():
            return f"Error: path does not exist: {subdir}"
        if target.is_file():
            return f"{target.relative_to(ws_resolved)} ({target.stat().st_size} bytes)"
        entries: list[str] = []
        for child in sorted(target.iterdir()):
            rel = child.relative_to(ws_resolved)
            suffix = "/" if child.is_dir() else f" ({child.stat().st_size} B)"
            entries.append(f"{rel}{suffix}")
        return "\n".join(entries) if entries else "(empty directory)"

    def read_workspace_file(path: str, max_chars: int = 8000) -> str:
        """Read a UTF-8 text file inside the workspace."""
        target = _jail_path(path)
        if not target.is_file():
            return f"Error: not a file: {path}"
        content = target.read_text(encoding="utf-8", errors="replace")
        return _truncate(content, max(256, min(int(max_chars), max_output_chars)))

    def write_workspace_file(path: str, content: str) -> str:
        """Write UTF-8 text to a file inside the workspace (e.g. inspect_summary.json)."""
        target = _jail_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {target.relative_to(ws_resolved)}"

    def run_casa_python(code: str, timeout_sec: float = default_timeout_sec) -> str:
        """Execute a Python snippet with CASA (casatools/casatasks) inside the workspace.

        Use relative paths (e.g. ``input.ms``, ``inspect_summary.json``) or ``WORKSPACE``
        (available via ``os.environ["RADIO_BENCH_WORKSPACE"]``). Any ``/workspace/...``
        string in code is rewritten to the active workspace directory before execution.
        """
        for label, pattern in _FORBIDDEN_CODE_PATTERNS:
            if pattern.search(code):
                raise PermissionError(f"Blocked forbidden reference in code ({label}).")

        rewritten = (
            code.replace("/workspace/", f"{ws_resolved}/")
            .replace('"/workspace"', repr(str(ws_resolved)))
            .replace("'/workspace'", repr(str(ws_resolved)))
        )

        step_tmp = Path(tempfile.mkdtemp(prefix="rb_step_", dir=str(ws_resolved.parent)))
        script_path = step_tmp / "agent_step.py"
        script_path.write_text(rewritten, encoding="utf-8")
        env = _build_casa_env(
            step_tmp,
            casa_data_dir=casa_data_dir,
            omp_threads=omp_threads,
            extra_env={"RADIO_BENCH_WORKSPACE": str(ws_resolved)},
        )
        eff_timeout = max(5.0, min(float(timeout_sec), 3600.0))
        try:
            proc = subprocess.run(
                [py_exe, "-B", str(script_path)],
                cwd=str(ws_resolved),
                env=env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
            out_parts = [f"exit_code={proc.returncode}"]
            if proc.stdout.strip():
                out_parts.append("STDOUT:\n" + proc.stdout.strip())
            if proc.stderr.strip():
                out_parts.append("STDERR:\n" + proc.stderr.strip())
            return _truncate("\n\n".join(out_parts), max_output_chars)
        except subprocess.TimeoutExpired:
            return f"Error: run_casa_python timed out after {eff_timeout:.1f}s"
        finally:
            for log_file in ws_resolved.glob("casa-*.log"):
                with contextlib.suppress(OSError):
                    log_file.unlink()
            shutil.rmtree(step_tmp, ignore_errors=True)

    return [list_workspace_files, read_workspace_file, write_workspace_file, run_casa_python]


def grade_workspace_subprocess(
    grader: GraderKind,
    ws: Path,
    tests_dir: Path,
    *,
    casa_python: str | None = None,
    casa_data_dir: Path | None = None,
    scratch_base: Path | None = None,
    omp_threads: int = 4,
    timeout_sec: float = 1200.0,
) -> float:
    """Grade ``ws`` in an isolated subprocess without leaking reference truth or logs.

    Runs ``radio_bench.grading.guide.runner`` (``grader="guide"``) or
    ``radio_bench.grading.runner`` (``grader="rubric"``), suppresses all stdout/stderr
    and CASA log files inside a temporary directory deleted in ``finally:``, and
    returns only the validated finite ``reward`` float in ``[0.0, 1.0]``.
    """
    module = (
        "radio_bench.grading.guide.runner" if grader == "guide" else "radio_bench.grading.runner"
    )
    py_exe = casa_python or sys.executable
    base = resolve_scratch_base(scratch_base)
    grade_root = Path(tempfile.mkdtemp(prefix="rb_grade_", dir=str(base)))
    log_dir = grade_root / "logs"
    tmp_dir = grade_root / "tmp"
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = _build_casa_env(tmp_dir, casa_data_dir=casa_data_dir, omp_threads=omp_threads)
    try:
        proc = subprocess.run(
            [
                py_exe,
                "-B",
                "-m",
                module,
                "--workspace",
                str(ws.resolve()),
                "--tests-dir",
                str(tests_dir.resolve()),
                "--log-dir",
                str(log_dir),
            ],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        reward_path = log_dir / "reward.json"
        if proc.returncode != 0 or not reward_path.is_file():
            raise RuntimeError(
                f"Grader {module} failed (exit_code={proc.returncode}, reward_json_exists={reward_path.is_file()})"
            )
        payload = json.loads(reward_path.read_text(encoding="utf-8"))
        reward = float(payload["reward"])
        if not math.isfinite(reward):
            raise ValueError(f"Non-finite reward returned by {module}: {reward!r}")
        return max(0.0, min(1.0, reward))
    finally:
        shutil.rmtree(grade_root, ignore_errors=True)
