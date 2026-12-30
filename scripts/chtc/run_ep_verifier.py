#!/usr/bin/env python3
"""CHTC WISC-PATH-EP Job 2 offline verifier runner for radio-bench.

Unpacks the OSDF workspace handoff tarball and tests_bundle.tar.gz, enters an
in-place Linux user+network namespace (`CLONE_NEWUSER | CLONE_NEWNET`) with only
`lo` brought up (`SIOCSIFFLAGS(IFF_UP)`), executes `radio_bench.grading.runner`,
and unconditionally packages `out/verifier_result.tar.gz`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CASA_PYTHON = Path("/opt/casa-venv/bin/python")

# Executed in the child process before execve() to enforce true kernel network=none:
# unshare(CLONE_NEWUSER | CLONE_NEWNET), 1-to-1 uid/gid map, bring lo up via ioctl, then execve.
_OFFLINE_NETNS_LAUNCHER_CODE = r"""
import ctypes
import fcntl
import json
import os
import socket
import struct
import sys

CLONE_NEWUSER = 0x10000000
CLONE_NEWNET = 0x40000000
SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1

cfg = json.loads(sys.argv[1])
orig_uid = os.getuid()
orig_gid = os.getgid()

libc = ctypes.CDLL("libc.so.6", use_errno=True)
rc = libc.unshare(CLONE_NEWUSER | CLONE_NEWNET)
if rc != 0:
    err = ctypes.get_errno()
    raise OSError(err, f"unshare(CLONE_NEWUSER | CLONE_NEWNET) failed: {os.strerror(err)}")

try:
    with open("/proc/self/setgroups", "w", encoding="utf-8") as fh:
        fh.write("deny\n")
except FileNotFoundError:
    pass

with open("/proc/self/uid_map", "w", encoding="utf-8") as fh:
    fh.write(f"{orig_uid} {orig_uid} 1\n")
with open("/proc/self/gid_map", "w", encoding="utf-8") as fh:
    fh.write(f"{orig_gid} {orig_gid} 1\n")

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    ifreq = struct.pack("16sH22x", b"lo", 0)
    res = fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifreq)
    flags = struct.unpack("16sH22x", res)[1]
    fcntl.ioctl(sock.fileno(), SIOCSIFFLAGS, struct.pack("16sH22x", b"lo", flags | IFF_UP))
finally:
    sock.close()

argv = list(cfg["argv"])
os.execve(argv[0], argv, dict(os.environ))
"""

_SMOKE_VERIFIER_CODE = r"""
import errno
import importlib
import json
import os
import socket
import sys

ws_dir = sys.argv[1]
result = {
    "uid": os.getuid(),
    "gid": os.getgid(),
    "workspace_entries": sorted(os.listdir(ws_dir)) if os.path.isdir(ws_dir) else [],
    "handoff_arrived": False,
    "loopback_ok": False,
    "external_enetunreach": False,
    "external_errno": None,
    "casatools_ok": False,
    "radio_bench_ok": False,
}

result["handoff_arrived"] = len(result["workspace_entries"]) > 0

# Verify 127.0.0.1 loopback works inside offline netns.
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    cli = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    conn, _ = srv.accept()
    cli.sendall(b"ok")
    data = conn.recv(2)
    conn.close()
    cli.close()
    result["loopback_ok"] = data == b"ok"
except Exception as exc:
    result["loopback_error"] = f"{type(exc).__name__}: {exc}"
finally:
    srv.close()

# Verify external sockets fail with ENETUNREACH.
ext = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
ext.settimeout(3.0)
try:
    ext.connect(("1.1.1.1", 443))
    result["external_enetunreach"] = False
except OSError as exc:
    result["external_errno"] = exc.errno
    result["external_error"] = str(exc)
    result["external_enetunreach"] = exc.errno == errno.ENETUNREACH
finally:
    ext.close()

try:
    ct = importlib.import_module("casatools")
    result["casatools_ok"] = True
    try:
        result["casa_version"] = ct.utils().version_string()
    except Exception:
        pass
except Exception as exc:
    result["casatools_error"] = f"{type(exc).__name__}: {exc}"

try:
    importlib.import_module("radio_bench")
    result["radio_bench_ok"] = True
except Exception as exc:
    result["radio_bench_error"] = f"{type(exc).__name__}: {exc}"

print(json.dumps(result))
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _assert_not_slash_tmp(path: Path, label: str = "SCRATCH") -> None:
    resolved = path.resolve()
    tmp_root = Path("/tmp").resolve()
    raw_norm = os.path.normpath(str(path))
    if (
        resolved == tmp_root
        or tmp_root in resolved.parents
        or raw_norm == "/tmp"
        or raw_norm.startswith("/tmp/")
    ):
        raise RuntimeError(f"{label} must not be under /tmp: {path} (resolved: {resolved})")


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    if name_low.endswith((".tar.zst", ".tzst")):
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            zproc = subprocess.Popen([zstd_bin, "-dc", str(archive_path)], stdout=subprocess.PIPE)
            assert zproc.stdout is not None
            try:
                with tarfile.open(fileobj=zproc.stdout, mode="r|*") as tf:
                    tf.extractall(dest_dir, filter="data")
            finally:
                zproc.stdout.close()
                rc = zproc.wait()
                if rc != 0:
                    raise RuntimeError(f"zstd decompression failed for {archive_path} (rc={rc})")
        else:
            subprocess.run(
                ["tar", "--zstd", "-xf", str(archive_path), "-C", str(dest_dir)],
                check=True,
            )
    else:
        with tarfile.open(archive_path, mode="r:*") as tf:
            tf.extractall(dest_dir, filter="data")


def _locate_handoff_tar(explicit: Path | None, cwd: Path) -> Path:
    if explicit is not None:
        cand = explicit if explicit.is_absolute() else (cwd / explicit)
        if not cand.is_file():
            raise FileNotFoundError(f"Handoff tarball not found: {cand}")
        return cand

    for pattern in ("handoff_*.tar.zst", "ws_handoff.tar.zst", "handoff_*.tar.gz"):
        matches = sorted(cwd.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No handoff_*.tar.zst or ws_handoff.tar.zst found in {cwd}")


def _run_in_offline_netns(
    target_argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_sec: float,
) -> tuple[int, bool]:
    """Run target_argv inside in-place unshare(CLONE_NEWUSER|CLONE_NEWNET) capturing stdout/stderr."""
    launcher_py = str(DEFAULT_CASA_PYTHON) if DEFAULT_CASA_PYTHON.is_file() else sys.executable
    cmd = [
        launcher_py,
        "-c",
        _OFFLINE_NETNS_LAUNCHER_CODE,
        json.dumps({"argv": target_argv}),
    ]
    timed_out = False
    with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_fh,
            stderr=err_fh,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait(timeout=5.0)
    return rc, timed_out


def _pack_verifier_result(*, out_tar_gz: Path, logs_verifier_dir: Path) -> None:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_tar_gz.with_name(f".{out_tar_gz.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tf:
            for fname in (
                "reward.json",
                "metrics.json",
                "test-stdout.txt",
                "test-stderr.txt",
                "verifier_meta.json",
            ):
                p = logs_verifier_dir / fname
                if p.is_file():
                    tf.add(p, arcname=fname)
        os.replace(tmp_path, out_tar_gz)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run radio-bench offline verifier on CHTC EP.")
    parser.add_argument("--handoff-tar", type=Path, default=None)
    parser.add_argument("--tests-tar", type=Path, default=Path("tests_bundle.tar.gz"))
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument(
        "--smoke", action="store_true", help="Run offline netns + handoff smoke check."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Always create out/ first so HTCondor transfer_output_files never holds on early crash.
    os.makedirs("out", exist_ok=True)
    Path("out/verifier_result.tar.gz").touch()
    started_at = _utc_now_iso()
    args = parse_args(argv)

    initial_cwd = Path.cwd().resolve()
    scratch = Path(os.environ.get("_CONDOR_SCRATCH_DIR") or str(initial_cwd)).resolve()

    workspace_dir = scratch / "workspace"
    tests_dir = scratch / "tests"
    logs_verifier_dir = scratch / "logs" / "verifier"
    var_tmp = scratch / "var_tmp"
    mpl_dir = scratch / "mplconfig"
    home_dir = scratch / "home"

    verifier_meta: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": None,
        "verifier_exit_code": None,
        "timed_out": False,
        "timeout_sec": float(args.timeout_sec),
        "exception_type": None,
        "exception_message": None,
        "exception_traceback": None,
        "exception_occurred_at": None,
        "smoke_mode": bool(args.smoke),
        "smoke_checks": {},
        "host_info": {
            "hostname": socket.gethostname(),
            "scratch": str(scratch),
            "uid": os.getuid(),
            "gid": os.getgid(),
        },
    }

    rc_out = 0
    try:
        _assert_not_slash_tmp(scratch, label="SCRATCH")
        (scratch / "out").mkdir(parents=True, exist_ok=True)
        for d in (workspace_dir, tests_dir, logs_verifier_dir, var_tmp, mpl_dir, home_dir):
            d.mkdir(parents=True, exist_ok=True)

        stdout_path = logs_verifier_dir / "test-stdout.txt"
        stderr_path = logs_verifier_dir / "test-stderr.txt"
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")

        env = dict(os.environ)
        env.update(
            {
                "HOME": str(home_dir),
                "TMPDIR": str(var_tmp),
                "MPLCONFIGDIR": str(mpl_dir),
                "CASASITECONFIG": "/etc/casa/config.py",
                "OMP_NUM_THREADS": str(int(args.cpus)),
                "OMP_WAIT_POLICY": "PASSIVE",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
        )
        handoff_tar = _locate_handoff_tar(args.handoff_tar, initial_cwd)
        _extract_archive(handoff_tar, workspace_dir)

        py_bin = str(DEFAULT_CASA_PYTHON) if DEFAULT_CASA_PYTHON.is_file() else sys.executable

        if args.smoke:
            tests_tar = (
                args.tests_tar if args.tests_tar.is_absolute() else (initial_cwd / args.tests_tar)
            )
            if tests_tar.is_file():
                _extract_archive(tests_tar, tests_dir)

            rc, timed_out = _run_in_offline_netns(
                [py_bin, "-c", _SMOKE_VERIFIER_CODE, str(workspace_dir)],
                cwd=scratch,
                env=env,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                timeout_sec=min(float(args.timeout_sec), 120.0),
            )
            verifier_meta["verifier_exit_code"] = rc
            verifier_meta["timed_out"] = timed_out

            parsed: dict[str, Any] = {}
            for line in reversed(
                stdout_path.read_text(encoding="utf-8", errors="replace").splitlines()
            ):
                s = line.strip()
                if s.startswith("{"):
                    with contextlib.suppress(json.JSONDecodeError):
                        parsed = json.loads(s)
                        break

            smoke_ok = (
                rc == 0
                and not timed_out
                and bool(parsed.get("handoff_arrived"))
                and bool(parsed.get("loopback_ok"))
                and bool(parsed.get("external_enetunreach"))
                and bool(parsed.get("casatools_ok"))
                and bool(parsed.get("radio_bench_ok"))
            )
            verifier_meta["smoke_checks"] = {**parsed, "smoke_ok": smoke_ok}
            print(json.dumps(verifier_meta["smoke_checks"], indent=2), flush=True)
            if not smoke_ok:
                rc_out = 1
        else:
            tests_tar = (
                args.tests_tar if args.tests_tar.is_absolute() else (initial_cwd / args.tests_tar)
            )
            if not tests_tar.is_file():
                raise FileNotFoundError(f"Tests bundle not found: {tests_tar}")
            _extract_archive(tests_tar, tests_dir)

            rc, timed_out = _run_in_offline_netns(
                [
                    py_bin,
                    "-m",
                    # guide-graded tasks ship task.json + reference.json instead of a rubric
                    "radio_bench.grading.guide.runner"
                    if (tests_dir / "reference.json").is_file()
                    else "radio_bench.grading.runner",
                    "--workspace",
                    str(workspace_dir),
                    "--tests-dir",
                    str(tests_dir),
                    "--log-dir",
                    str(logs_verifier_dir),
                ],
                cwd=scratch,
                env=env,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                timeout_sec=float(args.timeout_sec),
            )
            verifier_meta["verifier_exit_code"] = rc
            verifier_meta["timed_out"] = timed_out

            if timed_out:
                verifier_meta["exception_type"] = "VerifierTimeoutError"
                verifier_meta["exception_message"] = (
                    f"Verifier timed out after {float(args.timeout_sec):.0f}s"
                )
                verifier_meta["exception_traceback"] = (
                    f"VerifierTimeoutError: Verifier timed out after {float(args.timeout_sec):.0f}s\n"
                )
                verifier_meta["exception_occurred_at"] = _utc_now_iso()
                rc_out = 1
            elif rc != 0:
                verifier_meta["exception_type"] = "VerifierOutputParseError"
                verifier_meta["exception_message"] = (
                    f"radio_bench.grading.runner exited with code {rc}"
                )
                verifier_meta["exception_traceback"] = (
                    f"VerifierOutputParseError: radio_bench.grading.runner exited with code {rc}\n"
                )
                verifier_meta["exception_occurred_at"] = _utc_now_iso()
                rc_out = 1
            elif not (logs_verifier_dir / "reward.json").is_file():
                verifier_meta["exception_type"] = "RewardFileNotFoundError"
                verifier_meta["exception_message"] = "Verifier finished without writing reward.json"
                verifier_meta["exception_traceback"] = (
                    "RewardFileNotFoundError: Verifier finished without writing reward.json\n"
                )
                verifier_meta["exception_occurred_at"] = _utc_now_iso()
                rc_out = 1

    except Exception as exc:
        verifier_meta["exception_type"] = type(exc).__name__
        verifier_meta["exception_message"] = str(exc)
        verifier_meta["exception_traceback"] = traceback.format_exc()
        verifier_meta["exception_occurred_at"] = _utc_now_iso()
        traceback.print_exc(file=sys.stderr)
        rc_out = 1
    finally:
        verifier_meta["finished_at"] = _utc_now_iso()
        eff_logs_dir = (
            logs_verifier_dir if logs_verifier_dir.is_dir() else (initial_cwd / "out" / "_vlogs")
        )
        eff_logs_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(Exception):
            (eff_logs_dir / "verifier_meta.json").write_text(
                json.dumps(verifier_meta, indent=2) + "\n", encoding="utf-8"
            )
        out_tar = initial_cwd / "out" / "verifier_result.tar.gz"
        try:
            _pack_verifier_result(out_tar_gz=out_tar, logs_verifier_dir=eff_logs_dir)
        except Exception as pack_exc:
            print(f"[run_ep_verifier] failed to write {out_tar}: {pack_exc}", file=sys.stderr)
        fallback_vlogs = initial_cwd / "out" / "_vlogs"
        if fallback_vlogs.exists():
            shutil.rmtree(fallback_vlogs, ignore_errors=True)

    return rc_out


if __name__ == "__main__":
    raise SystemExit(main())
