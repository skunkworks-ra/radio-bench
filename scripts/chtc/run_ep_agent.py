#!/usr/bin/env python3
"""CHTC WISC-PATH-EP Job 1 runner for radio-bench OpenCode trials.

Pure Python 3.12 stdlib script executed inside the agent Apptainer image
(`rb-agent-base` or `rb-agent-mcp`) without Harbor or radio_bench installed.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import http.server
import json
import os
import re
import shutil
import signal
import socket
import socketserver
import ssl
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TOOL_ARMS = frozenset({"10_tools", "11_full", "11_orchestrated"})
OPENCODE_MCP_TIMEOUT_MS = 1_200_000
MAX_RELAY_BODY_BYTES = 64 * 1024 * 1024
DEFAULT_BASE_URL = "https://llm.jetstream-cloud.org/api/v1"
DEFAULT_MODEL = "jetstream/muse-glimmer"
DEFAULT_API_KEY_ENV = "JETSTREAM_API_KEY"
DEFAULT_API_FORMAT = "openai_chat_completions"
DEFAULT_OPENCODE_VERSION = "1.19.5"
# Same values as radio_bench.agents.
RATE_LIMIT_MAX_RESUMES = 6
RATE_LIMIT_BASE_WAIT_SEC = 30.0
RATE_LIMIT_MAX_WAIT_SEC = 300.0
RATE_LIMIT_RESUME_PROMPT = (
    "The previous upstream API request hit an HTTP 429 rate limit. "
    "Resume immediately from where you stopped and finish the remaining steps "
    "without restarting already completed work."
)
DEFAULT_MCP_OPT_DIR = Path("/opt/mcp")
DEFAULT_SIDECAR_SCRIPT = Path("/usr/local/bin/serve-mcp-sidecar.py")
DEFAULT_CASA_PYTHON = Path("/opt/casa-venv/bin/python")

_WORKSPACE_RE = re.compile(r"(?<![A-Za-z0-9_.-])/workspace(?=/|\b)")
_SKILLS_RE = re.compile(r"(?<![A-Za-z0-9_.-])/skills(?=/|\b)")
_HTTP_STATUS_MSG_RE = re.compile(
    r"(?:error\s+code|status(?:\s+code)?|http)\s*[:=]?\s*([45]\d{2})\b|<title>\s*([45]\d{2})\b",
    re.IGNORECASE,
)
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_CTRL_BYTE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CTRL_BYTE_RUN_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")

_HEAVY_WORKSPACE_SUFFIXES = (
    ".ms",
    ".image",
    ".pbcor",
    ".pb",
    ".residual",
    ".model",
    ".psf",
    ".sumwt",
    ".weight",
    ".mask",
    ".cal",
    ".bcal",
    ".gcal",
    ".kcal",
    ".fcal",
    ".fluxscale",
    ".fits",
    ".npz",
    ".tar",
    ".gz",
    ".zst",
)
_LIGHT_LOG_SUFFIXES = (
    ".json",
    ".txt",
    ".log",
    ".md",
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
)
_MAX_WORKSPACE_LOG_BYTES = 2 * 1024 * 1024

# Level-1 PID-1 reaper shim run inside `unshare --user --map-root-user --mount --pid --fork --mount-proc`.
# Masks /opt/mcp with a read-only tmpfs, spawns Level-2 unshare restoring original uid/gid
# (locking the /opt/mcp mount with MNT_LOCKED), runs the target command as PID 2, forwards SIGTERM
# on timeout or control-pipe EOF, and exits so the kernel reaps all detached children in the PID ns.
_PID1_REAPER_CODE = r"""
import fcntl
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

cfg = json.loads(sys.argv[1])
orig_uid = int(cfg["orig_uid"])
orig_gid = int(cfg["orig_gid"])
mask_dirs = [cfg.get("mask_dir"), *(cfg.get("extra_mask_dirs") or [])]
bridges = cfg.get("bridges") or []
ctrl_fd = cfg.get("ctrl_fd")
timeout_sec = cfg.get("timeout_sec")
child_cmd = list(cfg["cmd"])
child_cwd = cfg.get("cwd")
use_level2_unshare = bool(cfg.get("use_level2_unshare", True))

for mask_dir in mask_dirs:
    if mask_dir and os.path.isdir(mask_dir):
        subprocess.run(
            ["mount", "-t", "tmpfs", "-o", "ro,size=4k,mode=0555", "tmpfs", mask_dir],
            check=True,
        )


view = cfg.get("view")
if view:
    scratch = view["scratch"]
    stage = os.path.join(scratch, ".view")
    os.makedirs(stage, exist_ok=True)
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=16m,mode=0755", "tmpfs", stage], check=True)
    for path, read_only in view["binds"]:
        target = os.path.join(stage, os.path.relpath(path, scratch))
        os.makedirs(target, exist_ok=True)
        subprocess.run(["mount", "--bind", path, target], check=True)
        if read_only:
            subprocess.run(["mount", "-o", "remount,bind,ro", target], check=True)
    subprocess.run(["mount", "--rbind", stage, scratch], check=True)


def _pipe(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _bridge(tcp, target):
    up = socket.socket(socket.AF_INET if isinstance(target, int) else socket.AF_UNIX)
    try:
        up.connect(("127.0.0.1", target) if isinstance(target, int) else target)
    except OSError:
        tcp.close()
        up.close()
        return
    back = threading.Thread(target=_pipe, args=(up, tcp), daemon=True)
    back.start()
    _pipe(tcp, up)
    back.join()
    tcp.close()
    up.close()


def _forward(listener, target):
    while True:
        try:
            conn, _ = listener.accept()
            threading.Thread(target=_bridge, args=(conn, target), daemon=True).start()
        except (OSError, RuntimeError):
            time.sleep(0.2)


if cfg.get("isolate_net"):
    # New network namespace: only loopback, plus listed ports carried over file sockets.
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ifr = fcntl.ioctl(ctl, 0x8913, struct.pack("16sH22x", b"lo", 0))
    flags = struct.unpack("16sH22x", ifr)[1]
    fcntl.ioctl(ctl, 0x8914, struct.pack("16sH22x", b"lo", flags | 1))
    ctl.close()
    for port, upstream_path in bridges:
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", int(port)))
        listener.listen(64)
        threading.Thread(target=_forward, args=(listener, upstream_path), daemon=True).start()


for path, port in cfg.get("serve") or []:
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    os.chmod(path, 0o600)
    listener.listen(64)
    threading.Thread(target=_forward, args=(listener, int(port)), daemon=True).start()

if use_level2_unshare:
    launch_cmd = [
        "unshare",
        "--user",
        f"--map-user={orig_uid}",
        f"--map-group={orig_gid}",
        "--mount",
        "--",
        *child_cmd,
    ]
else:
    launch_cmd = child_cmd

stop_requested = False

def _on_signal(_signum, _frame):
    global stop_requested
    stop_requested = True

signal.signal(signal.SIGTERM, _on_signal)
signal.signal(signal.SIGINT, _on_signal)

proc = subprocess.Popen(launch_cmd, cwd=child_cwd, close_fds=True)
child_pid = proc.pid
proc_rc = None
deadline = (time.monotonic() + float(timeout_sec)) if timeout_sec else None
timed_out = False

def _reap_children():
    global proc_rc
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        except OSError:
            break
        if pid <= 0:
            break
        if pid == child_pid and proc_rc is None:
            raw_rc = os.waitstatus_to_exitcode(status)
            proc_rc = raw_rc if raw_rc >= 0 else 128 + abs(raw_rc)

while True:
    _reap_children()
    if proc_rc is not None:
        sys.exit(proc_rc)

    if deadline is not None and time.monotonic() >= deadline:
        timed_out = True
        stop_requested = True

    if ctrl_fd is not None and not stop_requested:
        try:
            ready, _, _ = select.select([ctrl_fd], [], [], 0.2)
            if ready:
                data = os.read(ctrl_fd, 64)
                if not data:
                    stop_requested = True
        except OSError:
            stop_requested = True
    elif not stop_requested:
        time.sleep(0.2)

    _reap_children()
    if proc_rc is not None:
        sys.exit(proc_rc)

    if stop_requested:
        try:
            os.kill(child_pid, signal.SIGTERM)
        except OSError:
            pass
        grace_end = time.monotonic() + 5.0
        while time.monotonic() < grace_end:
            _reap_children()
            if proc_rc is not None:
                sys.exit(124 if timed_out else proc_rc)
            time.sleep(0.1)
        try:
            os.kill(child_pid, signal.SIGKILL)
        except OSError:
            pass
        kill_end = time.monotonic() + 2.0
        while time.monotonic() < kill_end:
            _reap_children()
            if proc_rc is not None:
                break
            time.sleep(0.05)
        sys.exit(124 if timed_out else (proc_rc if proc_rc is not None else 143))
"""

_SMOKE_SANDBOX_CHECK_CODE = r"""
import errno
import importlib
import json
import os
import socket
import subprocess
import sys

mask_dir = sys.argv[1]
expected_uid = int(sys.argv[2])
result = {
    "uid": os.getuid(),
    "gid": os.getgid(),
    "uid_matches": os.getuid() == expected_uid,
    "pid_count": 0,
    "mcp_dir_exists": os.path.isdir(mask_dir),
    "mcp_masked": True,
    "ms_inspect_blocked": False,
    "mnt_locked_ok": False,
}

try:
    result["pid_count"] = sum(1 for name in os.listdir("/proc") if name.isdigit())
except OSError as exc:
    result["proc_error"] = str(exc)

if os.path.isdir(mask_dir):
    entries = os.listdir(mask_dir)
    result["mcp_entries"] = entries
    result["mcp_masked"] = (not os.path.exists(os.path.join(mask_dir, "radio-analyst"))) and (
        len(entries) == 0
    )
    umount_proc = subprocess.run(
        ["unshare", "--user", "--map-root-user", "--mount", "--", "umount", mask_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    result["umount_rc"] = umount_proc.returncode
    result["umount_stderr"] = umount_proc.stderr.strip()[:200]
    result["mnt_locked_ok"] = umount_proc.returncode != 0
else:
    result["mnt_locked_ok"] = True

result["internet_blocked"] = False
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5).close()
except OSError as exc:
    result["internet_blocked"] = exc.errno == errno.ENETUNREACH
result["job_folder"] = sorted(os.listdir(os.path.dirname(os.getcwd())))
result["job_folder_hidden"] = not {"out", "run_ep_agent.py", ".condor_creds"} & set(
    result["job_folder"]
)
result["tokens_hidden"] = all(not os.path.isdir(d) or not os.listdir(d) for d in sys.argv[3:])
try:
    importlib.import_module("ms_inspect")
    result["ms_inspect_blocked"] = False
except ModuleNotFoundError:
    result["ms_inspect_blocked"] = True
except Exception as exc:
    result["ms_inspect_error"] = f"{type(exc).__name__}: {exc}"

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


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, (int, float)):
        return max(0, int(round(float(val))))
    return 0


def _coerce_http_status_code(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if 100 <= val <= 599 else None
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            iv = int(s)
            return iv if 100 <= iv <= 599 else None
    return None


def _extract_error_event_status_and_text(ev: dict[str, Any]) -> tuple[int | None, str]:
    err_obj = ev.get("error") if isinstance(ev.get("error"), dict) else {}
    data_obj = err_obj.get("data") if isinstance(err_obj.get("data"), dict) else {}

    status_code: int | None = None
    for cand in (
        data_obj.get("statusCode"),
        data_obj.get("status"),
        data_obj.get("code"),
        err_obj.get("statusCode"),
        err_obj.get("status"),
        err_obj.get("code"),
        ev.get("statusCode"),
    ):
        status_code = _coerce_http_status_code(cand)
        if status_code is not None:
            break

    text_parts: list[str] = []
    for raw_field in (
        err_obj.get("name"),
        err_obj.get("message"),
        data_obj.get("message"),
        data_obj.get("responseBody"),
        ev.get("message"),
    ):
        if isinstance(raw_field, str) and raw_field.strip():
            s = raw_field.strip()
            text_parts.append(s)
            if status_code is None and s.startswith("{"):
                with contextlib.suppress(json.JSONDecodeError):
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        nested_err = (
                            parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
                        )
                        for ncand in (
                            parsed.get("statusCode"),
                            parsed.get("status"),
                            parsed.get("code"),
                            nested_err.get("statusCode"),
                            nested_err.get("status"),
                            nested_err.get("code"),
                        ):
                            status_code = _coerce_http_status_code(ncand)
                            if status_code is not None:
                                break
                        if isinstance(nested_err.get("message"), str):
                            text_parts.append(nested_err["message"])

    combined_text = "\n".join(text_parts)
    if status_code is None and combined_text:
        m_sc = _HTTP_STATUS_MSG_RE.search(combined_text)
        if m_sc:
            status_code = _coerce_http_status_code(m_sc.group(1) or m_sc.group(2))
    return status_code, combined_text


def _classify_provider_error(status_code: int | None, err_text: str) -> tuple[str, int | None]:
    low = err_text.lower()
    has_400 = (
        status_code == 400
        or "error code: 400" in low
        or '"code":"400"' in low
        or '"code": "400"' in low
    )
    if has_400 and any(
        tok in low
        for tok in (
            "function calling",
            "tool call",
            "tool_call",
            "mismatched closing tag",
            "failed to parse tool",
            "invalid_function",
        )
    ):
        return "tool_call_parse_400", 400

    if status_code == 429 or (
        status_code is None
        and any(tok in low for tok in ("rate limit", "ratelimiterror", "too many requests"))
    ):
        return "rate_limit_429", (status_code or 429)

    if status_code in (502, 504) or any(
        tok in low
        for tok in (
            "gateway time-out",
            "gateway timeout",
            "504 gateway",
            "502 bad gateway",
            "bad gateway",
            "apiresponsestallederror",
        )
    ):
        eff_sc = status_code
        if eff_sc is None:
            if "504" in low or "gateway time-out" in low or "gateway timeout" in low:
                eff_sc = 504
            elif "502" in low or "bad gateway" in low:
                eff_sc = 502
        return "upstream_timeout_504", eff_sc

    if (status_code is not None and 500 <= status_code < 600) or any(
        tok in low
        for tok in (
            "apiconnectionerror",
            "apiinternalservererror",
            "apioverloadederror",
            "apiconnectionclosederror",
            "networkconnectionerror",
            "connection error",
            "connection closed",
            "connection reset",
            "service unavailable",
            "internal server error",
            "overloaded",
        )
    ):
        eff_5xx = status_code
        if eff_5xx is None:
            if "503" in low or "service unavailable" in low or "overloaded" in low:
                eff_5xx = 503
            elif "500" in low or "internal server error" in low:
                eff_5xx = 500
        return "upstream_connection_or_5xx", eff_5xx

    return "provider_api_error", status_code


def _detect_decoder_collapse(
    text: str, *, hit_length_limit: bool = False
) -> tuple[bool, str | None]:
    if not text:
        return False, None
    cleaned = _ANSI_ESC_RE.sub("", text)
    ctrl_matches = _CTRL_BYTE_RE.findall(cleaned)
    if ctrl_matches:
        max_run = max((len(m.group(0)) for m in _CTRL_BYTE_RUN_RE.finditer(cleaned)), default=0)
        if max_run >= 32 or len(ctrl_matches) >= 64:
            counts: dict[str, int] = {}
            for ch in ctrl_matches:
                counts[ch] = counts.get(ch, 0) + 1
            dom_ch, dom_count = min(counts.items(), key=lambda kv: (-kv[1], ord(kv[0])))
            return True, f"control_byte_loop (0x{ord(dom_ch):02x} x{dom_count})"

    if hit_length_limit and len(text) >= 4000:
        tail = text[-4000:]
        tail_len = len(tail)
        char_counts: dict[str, int] = {}
        for ch in tail:
            char_counts[ch] = char_counts.get(ch, 0) + 1
        if max(char_counts.values()) * 100 >= 85 * tail_len:
            return True, "degenerate_repetition_loop"
        min_cover = (75 * tail_len + 99) // 100
        for period in range(1, 17):
            needed_eq = min_cover - period
            run = 0
            for idx in range(tail_len - period):
                if tail[idx] == tail[idx + period]:
                    run += 1
                    if run >= needed_eq:
                        return True, "degenerate_repetition_loop"
                else:
                    run = 0
    return False, None


def classify_opencode_run(
    opencode_txt_path: Path | None,
    *,
    exit_code: int,
    timed_out: bool,
    timeout_sec: float | None = None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Classify an OpenCode run identically to radio_bench.agents.RadioBenchOpenCode."""
    if timed_out:
        t_desc = f" after {timeout_sec:.0f}s" if timeout_sec is not None else ""
        return (
            "AgentTimeoutError",
            f"OpenCode execution timed out{t_desc}",
            {"agent_exit_status": "agent_timeout", "timed_out": True},
        )

    saw_epipe = False
    provider_error_count = 0
    provider_status_code: int | None = None
    provider_error_kind: str | None = None
    error_messages: list[str] = []
    last_jsonl_type = ""
    last_step_finish_reason = ""
    saw_error_after_last_step_finish = False
    current_reasoning: list[str] = []
    current_text: list[str] = []
    terminal_reasoning: list[str] = []
    terminal_text: list[str] = []

    has_log = opencode_txt_path is not None and opencode_txt_path.is_file()
    if has_log and opencode_txt_path is not None:
        lines = opencode_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for raw_line in lines:
            s = raw_line.strip()
            if not s:
                continue
            if not s.startswith("{"):
                if "epipe: broken pipe" in s.lower():
                    saw_epipe = True
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                if "epipe: broken pipe" in s.lower():
                    saw_epipe = True
                continue
            if not isinstance(ev, dict):
                continue
            etype = str(ev.get("type") or "").strip().lower()
            if etype:
                last_jsonl_type = etype
            if etype in ("step_start", "step-start"):
                current_reasoning = []
                current_text = []
            elif etype == "reasoning":
                part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
                if isinstance(part.get("text"), str) and part["text"]:
                    current_reasoning.append(part["text"])
            elif etype == "text":
                part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
                if isinstance(part.get("text"), str) and part["text"]:
                    current_text.append(part["text"])
            elif etype in ("step_finish", "step-finish"):
                part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
                last_step_finish_reason = str(part.get("reason") or "").strip().lower()
                saw_error_after_last_step_finish = False
                terminal_reasoning = list(current_reasoning)
                terminal_text = list(current_text)
                current_reasoning = []
                current_text = []
            elif etype == "error":
                saw_error_after_last_step_finish = True
                provider_error_count += 1
                ev_sc, ev_txt = _extract_error_event_status_and_text(ev)
                if ev_txt:
                    error_messages.append(ev_txt.splitlines()[0][:240])
                ev_kind, norm_sc = _classify_provider_error(ev_sc, ev_txt)
                if provider_error_kind != "tool_call_parse_400" or ev_kind == "tool_call_parse_400":
                    provider_error_kind = ev_kind
                    if norm_sc is not None:
                        provider_status_code = norm_sc

    has_unclosed_parts = bool(current_reasoning or current_text)
    has_clean_post_error_recovery = bool(
        last_step_finish_reason
        and (not saw_error_after_last_step_finish)
        and (not has_unclosed_parts)
    )

    if has_unclosed_parts:
        cand_reasoning = "".join(current_reasoning)
        cand_text = "".join(current_text)
        eff_hit_length = False
    else:
        cand_reasoning = "".join(terminal_reasoning)
        cand_text = "".join(terminal_text)
        eff_hit_length = last_step_finish_reason == "length"

    raw_collapse = False
    collapse_detail: str | None = None
    for cand in (cand_reasoning, cand_text):
        if cand:
            hit, detail = _detect_decoder_collapse(cand, hit_length_limit=eff_hit_length)
            if hit:
                raw_collapse = True
                collapse_detail = detail
                break

    emitted_error_exc = bool(error_messages and exit_code == 0)
    raw_exc = exit_code != 0 or emitted_error_exc
    hit_output_limit = bool(
        last_step_finish_reason == "length"
        and not saw_error_after_last_step_finish
        and not has_unclosed_parts
    )
    benign_epipe = bool(
        exit_code != 0
        and saw_epipe
        and (provider_error_count == 0 or has_clean_post_error_recovery)
        and not raw_collapse
        and not hit_output_limit
    )
    recovered_prior_error_only = bool(
        has_log
        and has_clean_post_error_recovery
        and (not raw_exc or benign_epipe or emitted_error_exc)
    )
    is_provider_exit = (
        provider_error_kind is not None
        and (raw_exc or last_jsonl_type == "error")
        and not recovered_prior_error_only
    )
    decoder_collapse = bool(
        raw_collapse and not saw_error_after_last_step_finish and not is_provider_exit
    )

    diag = {
        "benign_epipe_exit": benign_epipe,
        "decoder_collapse": decoder_collapse,
        "decoder_collapse_detail": collapse_detail if decoder_collapse else None,
        "provider_error_count": provider_error_count,
        "provider_status_code": provider_status_code,
        "provider_error_kind": provider_error_kind,
        "opencode_exit_code": exit_code,
    }

    if decoder_collapse:
        log_name = opencode_txt_path.name if opencode_txt_path else "opencode.txt"
        return (
            "ApiInternalServerError",
            f"Upstream model decoder collapse detected ({collapse_detail}) in {log_name}",
            {**diag, "agent_exit_status": "decoder_collapse"},
        )

    if is_provider_exit:
        if provider_error_kind == "upstream_connection_or_5xx":
            return (
                "ApiInternalServerError",
                f"Upstream provider 5xx/connection error (HTTP {provider_status_code})",
                {**diag, "agent_exit_status": "provider_api_error"},
            )
        if provider_error_kind == "upstream_timeout_504":
            return (
                "ApiResponseStalledError",
                f"Upstream provider gateway timeout (HTTP {provider_status_code})",
                {**diag, "agent_exit_status": "provider_api_error"},
            )
        if provider_error_kind == "rate_limit_429":
            return (
                "ApiRateLimitError",
                f"Upstream provider rate limit (HTTP {provider_status_code})",
                {**diag, "agent_exit_status": "provider_api_error"},
            )
        if provider_error_kind == "tool_call_parse_400":
            return (
                "NonZeroAgentExitCodeError",
                "Malformed tool call rejected by provider (HTTP 400)",
                {**diag, "agent_exit_status": "provider_api_error"},
            )
        code_sfx = f" (HTTP {provider_status_code})" if provider_status_code is not None else ""
        return (
            "NonZeroAgentExitCodeError",
            f"Fatal upstream provider API error{code_sfx}",
            {**diag, "agent_exit_status": "provider_api_error"},
        )

    if benign_epipe:
        return None, None, {**diag, "agent_exit_status": "benign_epipe"}

    if emitted_error_exc and has_clean_post_error_recovery:
        return None, None, {**diag, "agent_exit_status": "ok"}

    if exit_code != 0:
        return (
            "NonZeroAgentExitCodeError",
            f"opencode exited with code {exit_code}",
            {**diag, "agent_exit_status": "agent_error"},
        )

    if emitted_error_exc:
        return (
            "NonZeroAgentExitCodeError",
            "OpenCode emitted error event(s): " + "; ".join(error_messages[:3]),
            {**diag, "agent_exit_status": "agent_error"},
        )

    return None, None, {**diag, "agent_exit_status": "ok"}


def _rewrite_ep_paths(text: str, *, workspace_dir: Path, skills_dir: Path) -> str:
    rewritten = _WORKSPACE_RE.sub(lambda _: workspace_dir.as_posix(), text)
    rewritten = _SKILLS_RE.sub(lambda _: skills_dir.as_posix(), rewritten)
    return rewritten


def _rewrite_markdown_file(path: Path, *, workspace_dir: Path, skills_dir: Path) -> None:
    if not path.is_file():
        return
    original = path.read_text(encoding="utf-8", errors="replace")
    updated = _rewrite_ep_paths(original, workspace_dir=workspace_dir, skills_dir=skills_dir)
    if updated != original:
        path.write_text(updated, encoding="utf-8")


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


def _create_tar_zst(src_dir: Path, out_tar_zst: Path, *, exclude_names: set[str]) -> None:
    """Archive contents of src_dir into out_tar_zst, excluding top-level names in exclude_names."""
    zstd_bin = shutil.which("zstd")
    tmp_path = out_tar_zst.with_name(f".{out_tar_zst.name}.{os.getpid()}.tmp")
    try:
        if zstd_bin:
            with tmp_path.open("wb") as out_fh:
                zproc = subprocess.Popen(
                    [zstd_bin, "-3", "-T0", "-q", "-c"],
                    stdin=subprocess.PIPE,
                    stdout=out_fh,
                )
                assert zproc.stdin is not None
                try:
                    with tarfile.open(fileobj=zproc.stdin, mode="w|") as tf:
                        for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
                            if entry.name in exclude_names:
                                continue
                            tf.add(entry, arcname=entry.name, recursive=True)
                finally:
                    zproc.stdin.close()
                    rc = zproc.wait()
                    if rc != 0:
                        raise RuntimeError(f"zstd compression failed for {out_tar_zst} (rc={rc})")
        else:
            exclude_args = []
            for ex in sorted(exclude_names):
                exclude_args.extend(["--exclude", f"./{ex}"])
            subprocess.run(
                ["tar", "--zstd", *exclude_args, "-cf", str(tmp_path), "-C", str(src_dir), "."],
                check=True,
            )
        os.replace(tmp_path, out_tar_zst)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _copy_tree_contents(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir(), key=lambda p: p.name):
        target = dst_dir / item.name
        if item.is_dir() and not item.is_symlink():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def _allocate_free_ports(count: int = 3) -> list[int]:
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            ports.append(int(sock.getsockname()[1]))
            sockets.append(sock)
        return ports
    finally:
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.close()


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: Path, timeout: float, *, port: int | None = None) -> None:
        super().__init__("127.0.0.1", port=port, timeout=timeout)
        self._path = str(path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _wait_for_sockets(
    targets: list[tuple[Path, int]],
    *,
    sidecar_proc: subprocess.Popen[bytes],
    timeout_sec: float,
) -> None:
    """Wait until every tool server answers HTTP through its file socket."""
    deadline = time.monotonic() + timeout_sec
    remaining = set(targets)
    while remaining and time.monotonic() < deadline:
        rc = sidecar_proc.poll()
        if rc is not None:
            raise RuntimeError(f"MCP sidecar exited prematurely with rc={rc}")
        for path, port in list(remaining):
            conn = _UnixHTTPConnection(path, timeout=2.0, port=port)
            try:
                conn.request("GET", "/")
                conn.getresponse().read()
                remaining.discard((path, port))
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
        if remaining:
            time.sleep(0.2)
    if remaining:
        raise TimeoutError(
            f"Timed out waiting for tool servers {sorted(str(p) for p, _ in remaining)}"
        )


def _build_opencode_config(
    *,
    model_name: str,
    base_url: str,
    api_key_env: str,
    api_format: str,
    context_window: int,
    max_output_tokens: int,
    disable_web_search: bool,
    arm: str,
    mcp_ports: dict[str, int] | None,
) -> dict[str, Any]:
    npm_pkg = (
        "@ai-sdk/anthropic" if api_format == "anthropic_messages" else "@ai-sdk/openai-compatible"
    )
    if "/" in model_name:
        provider_id, model_id = model_name.split("/", 1)
    else:
        provider_id, model_id = "custom", model_name

    config: dict[str, Any] = {
        "provider": {
            provider_id: {
                "npm": npm_pkg,
                "options": {
                    "baseURL": base_url,
                    "apiKey": f"{{env:{api_key_env}}}",
                },
                "models": {
                    model_id: {
                        "limit": {
                            "context": int(context_window),
                            "output": int(max_output_tokens),
                        }
                    }
                },
            }
        }
    }
    if disable_web_search:
        config["permission"] = {
            "websearch": "deny",
            "webfetch": "deny",
        }
    if mcp_ports:
        config["mcp"] = {
            srv_name: {
                "type": "remote",
                "url": f"http://127.0.0.1:{int(port)}/mcp",
                "oauth": False,
                "timeout": OPENCODE_MCP_TIMEOUT_MS,
            }
            for srv_name, port in mcp_ports.items()
        }
    if arm == "11_orchestrated":
        config["default_agent"] = "orchestrate"
    return config


_CHECKPOINT_CODE = (
    "import sqlite3, sys\n"
    "c = sqlite3.connect(sys.argv[1], timeout=10.0)\n"
    "print(c.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone())\n"
)


def _resolve_opencode_binary(env: dict[str, str]) -> str:
    found = shutil.which("opencode", path=env.get("PATH"))
    if found:
        return found
    for cand in (
        Path("/usr/local/bin/opencode"),
        Path("/opt/nvm/versions/node/current/bin/opencode"),
    ):
        if cand.is_file():
            return str(cand)
    nvm_root = Path("/root/.nvm/versions/node")
    if nvm_root.is_dir():
        for bin_cand in sorted(nvm_root.glob("*/bin/opencode"), reverse=True):
            if bin_cand.is_file():
                return str(bin_cand)
    return "opencode"


def _detect_opencode_version(opencode_bin: str, env: dict[str, str]) -> str:
    try:
        proc = subprocess.run(
            [opencode_bin, "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if lines:
            token = lines[-1].split()[-1].lstrip("v")
            if token:
                return token
    except Exception:
        pass
    return DEFAULT_OPENCODE_VERSION


def _sandbox_command(cfg: dict[str, Any]) -> list[str]:
    """Own mount, process and network area; storage tokens masked.

    `-I` keeps Python from importing files the model left in the workspace.
    """
    full = {
        "orig_uid": os.getuid(),
        "orig_gid": os.getgid(),
        "extra_mask_dirs": _credential_dirs(),
        "isolate_net": True,
        **cfg,
    }
    return [
        "unshare",
        "--user",
        "--map-root-user",
        "--mount",
        "--pid",
        "--net",
        "--fork",
        "--kill-child",
        "--mount-proc",
        "--",
        sys.executable,
        "-I",
        "-c",
        _PID1_REAPER_CODE,
        json.dumps(full),
    ]


def _credential_dirs() -> list[str]:
    """HTCondor puts storage tokens in these folders; the model must not see them."""
    dirs = {os.environ.get("_CONDOR_CREDS", "").strip()}
    scratch = Path(os.environ.get("_CONDOR_SCRATCH_DIR") or ".").resolve()
    for root in (scratch, scratch.parent):
        dirs.update(str(p) for p in root.glob(".condor_creds*") if p.is_dir())
    creds = os.environ.get("_CONDOR_CREDS", "").strip()
    if creds and not os.path.isdir(creds):
        raise RuntimeError("_CONDOR_CREDS is set but its folder cannot be masked")
    return sorted(d for d in dirs if d and os.path.isdir(d))


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 64


def _start_unix_server(path: Path, handler: type) -> _UnixServer:
    server = _UnixServer(str(path), handler)
    path.chmod(0o600)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _start_llm_relay(
    path: Path, *, base_url: str, api_key: str, api_format: str, model_id: str
) -> tuple[_UnixServer, str]:
    """Hold the API key outside the sandbox. Only the one chat path is passed on.

    Returns the server and the URL path prefix the model side must use.
    """
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    prefix = parsed.path
    anthropic = api_format == "anthropic_messages"
    allowed = prefix + ("/messages" if anthropic else "/chat/completions")
    drop = {
        *("authorization", "x-api-key", "host", "connection", "content-length"),
        *("transfer-encoding", "keep-alive", "accept-encoding", "proxy-authorization"),
    }
    allowed_headers = {
        "content-type",
        "accept",
        "user-agent",
        "anthropic-version",
        "anthropic-beta",
    }
    secret = api_key.encode()

    class Relay(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "sandbox"

        def log_message(self, *_args: Any) -> None:
            pass

        def _fail(self, status: int, message: str) -> None:
            body = json.dumps({"error": {"message": message}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def do_GET(self) -> None:
            self._fail(403, "not allowed")

        def do_POST(self) -> None:
            if urllib.parse.urlsplit(self.path).path != allowed:
                self._fail(403, "not allowed")
                return
            try:
                length = int(self.headers.get("Content-Length") or "")
            except ValueError:
                self._fail(411, "Content-Length required")
                return
            if not 0 < length <= MAX_RELAY_BODY_BYTES:
                self._fail(413, "body size not allowed")
                return
            body = self.rfile.read(length)
            try:
                asked = json.loads(body).get("model")
            except (ValueError, AttributeError):
                asked = None
            if asked != model_id:
                self._fail(403, "only the benchmark model is allowed")
                return
            headers = {k: v for k, v in self.headers.items() if k.lower() in allowed_headers}
            headers["x-api-key" if anthropic else "Authorization"] = (
                api_key if anthropic else f"Bearer {api_key}"
            )
            headers["Content-Length"] = str(len(body))
            headers["Accept-Encoding"] = "identity"
            headers["Connection"] = "close"
            if parsed.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    parsed.netloc, timeout=600, context=ssl.create_default_context()
                )
            else:
                conn = http.client.HTTPConnection(parsed.netloc, timeout=600)
            try:
                try:
                    conn.request("POST", allowed, body=body, headers=headers)
                    resp = conn.getresponse()
                except (OSError, http.client.HTTPException) as exc:
                    self._fail(502, f"upstream connection failed: {type(exc).__name__}")
                    return
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in drop and k.lower() != "set-cookie":
                        self.send_header(k, v.replace(api_key, "[redacted]"))
                self.send_header("Connection", "close")
                self.end_headers()
                # Redact across chunk edges: hold back a tail that could start the key.
                held = b""
                while chunk := resp.read1(8192):
                    held = (held + chunk).replace(secret, b"[redacted]")
                    keep = next(
                        (
                            n
                            for n in range(min(len(secret) - 1, len(held)), 0, -1)
                            if held.endswith(secret[:n])
                        ),
                        0,
                    )
                    self.wfile.write(held[: len(held) - keep])
                    self.wfile.flush()
                    held = held[len(held) - keep :]
                self.wfile.write(held)
                self.wfile.flush()
            except OSError:
                pass
            finally:
                self.close_connection = True
                conn.close()

    return _start_unix_server(path, Relay), prefix


def _run_in_two_level_sandbox(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float | None,
    log_path: Path | None,
    mask_dir: Path = DEFAULT_MCP_OPT_DIR,
    append_log: bool = False,
    bridges: list[tuple[int, str]] | None = None,
    view: dict[str, Any] | None = None,
) -> tuple[int, bool, str]:
    """Run cmd inside the 2-level unshare mount+PID sandbox with PID-1 reaper shim.

    Returns ``(exit_code, timed_out, captured_text)``.
    """
    ctrl_r, ctrl_w = os.pipe()
    os.set_inheritable(ctrl_r, True)
    os.set_inheritable(ctrl_w, False)

    outer_cmd = _sandbox_command(
        {
            "mask_dir": str(mask_dir) if mask_dir.is_dir() else None,
            "bridges": [[int(port), path] for port, path in bridges or []],
            "view": view,
            "ctrl_fd": ctrl_r,
            "timeout_sec": timeout_sec,
            "cmd": cmd,
            "cwd": str(cwd),
        }
    )

    captured_chunks: list[str] = []
    timed_out = False
    proc = subprocess.Popen(
        outer_cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        pass_fds=(ctrl_r,),
        start_new_session=True,
    )
    os.close(ctrl_r)

    log_fh = log_path.open("ab" if append_log else "wb") if log_path is not None else None

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                if log_fh is not None:
                    log_fh.write(chunk)
                    log_fh.flush()
                else:
                    captured_chunks.append(chunk.decode("utf-8", errors="replace"))
        finally:
            with contextlib.suppress(OSError):
                proc.stdout.close()

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    outer_stop_triggered = False
    ctrl_w_closed = False

    def _close_ctrl_w() -> None:
        nonlocal ctrl_w_closed
        if not ctrl_w_closed:
            ctrl_w_closed = True
            with contextlib.suppress(OSError):
                os.close(ctrl_w)

    def _request_stop(_signum: int, _frame: object) -> None:
        nonlocal outer_stop_triggered
        outer_stop_triggered = True
        _close_ctrl_w()

    prev_sigterm = signal.signal(signal.SIGTERM, _request_stop)
    try:
        watchdog = (float(timeout_sec) + 30.0) if timeout_sec else None
        try:
            rc = proc.wait(timeout=watchdog)
        except subprocess.TimeoutExpired:
            timed_out = True
            _close_ctrl_w()
            try:
                rc = proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait(timeout=5.0)
        if rc == 124 and timeout_sec is not None and not outer_stop_triggered:
            timed_out = True
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        _close_ctrl_w()
        reader.join(timeout=10.0)
        if log_fh is not None:
            with contextlib.suppress(OSError):
                log_fh.close()

    return rc, timed_out, "".join(captured_chunks)


def _check_analyst_version(task_sha: Any, image_sha: Any) -> None:
    """Refuse to run a task in a container built from another radio-analyst version."""
    t = str(task_sha or "").strip().lower()
    c = str(image_sha or "").strip().lower()
    if min(len(t), len(c)) < 7 or not (t.startswith(c) or c.startswith(t)):
        raise RuntimeError(
            f"radio-analyst version mismatch: task {t or 'unset'!r}, container {c or 'unset'!r}"
        )


def _last_session_and_retry_after(log_path: Path) -> tuple[str | None, float]:
    """Same parsing as radio_bench.agents._extract_last_session_and_retry_after."""
    session_id: str | None = None
    retry_after = 0.0
    if not log_path.is_file():
        return None, 0.0
    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        sid = ev.get("sessionID")
        if isinstance(sid, str) and sid.strip():
            session_id = sid.strip()
        if str(ev.get("type") or "").strip().lower() != "error":
            continue
        err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
        data = err.get("data") if isinstance(err.get("data"), dict) else {}
        headers = data.get("responseHeaders")
        for hk, hv in headers.items() if isinstance(headers, dict) else ():
            if str(hk).strip().lower() == "retry-after":
                with contextlib.suppress(ValueError):
                    retry_after = max(0.0, float(str(hv).strip())) or retry_after
    return session_id, retry_after


def _run_opencode_with_resume(
    base_cmd: list[str],
    tail_flags: list[str],
    instruction: str,
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
    log_path: Path,
    bridges: list[tuple[int, str]] | None = None,
    view: dict[str, Any] | None = None,
    sleep: Any = time.sleep,
) -> tuple[int, bool, int]:
    """Run opencode; on HTTP 429 wait and resume the same session within timeout_sec."""
    deadline = time.monotonic() + timeout_sec
    rc, timed_out, _ = _run_in_two_level_sandbox(
        [*base_cmd, *tail_flags, "--", instruction],
        cwd=cwd,
        env=env,
        timeout_sec=timeout_sec,
        log_path=log_path,
        bridges=bridges,
        view=view,
    )
    resumes = 0
    while not timed_out and resumes < RATE_LIMIT_MAX_RESUMES:
        exc_type, _, _ = classify_opencode_run(log_path, exit_code=rc, timed_out=False)
        if exc_type != "ApiRateLimitError":
            break
        session_id, retry_after = _last_session_and_retry_after(log_path)
        if not session_id:
            break
        resumes += 1
        backoff = min(RATE_LIMIT_BASE_WAIT_SEC * 2 ** (resumes - 1), RATE_LIMIT_MAX_WAIT_SEC)
        wait_sec = max(backoff, retry_after)
        if wait_sec >= deadline - time.monotonic():
            timed_out = True
            break
        print(f"[run_ep_agent] HTTP 429, resume {resumes} in {wait_sec:.0f}s", file=sys.stderr)
        sleep(wait_sec)
        rc, timed_out, _ = _run_in_two_level_sandbox(
            [*base_cmd, "--session", session_id, *tail_flags, "--", RATE_LIMIT_RESUME_PROMPT],
            cwd=cwd,
            env=env,
            timeout_sec=max(1.0, deadline - time.monotonic()),
            log_path=log_path,
            append_log=True,
            bridges=bridges,
            view=view,
        )
    return rc, timed_out, resumes


def _mcp_http_rpc(
    sock_path: Path,
    payload: dict[str, Any],
    *,
    port: int | None = None,
    session_id: str | None = None,
    timeout_sec: float = 20.0,
) -> tuple[int, dict[str, Any], str | None]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    conn = _UnixHTTPConnection(sock_path, timeout=timeout_sec, port=port)
    try:
        conn.request("POST", "/mcp", body=json.dumps(payload).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        status = int(resp.status)
        reason = (resp.reason or "").strip()
        new_sid = resp.headers.get("mcp-session-id") or session_id
        ctype = (resp.headers.get("content-type") or "").lower()
        body_text = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()

    status_label = f"HTTP {status} {reason}".strip()
    if "text/event-stream" in ctype:
        events: list[dict[str, Any]] = []
        data_lines: list[str] = []
        for raw_line in body_text.splitlines():
            if raw_line.startswith("data:"):
                data_lines.append(raw_line[5:].strip())
            elif not raw_line.strip() and data_lines:
                with contextlib.suppress(json.JSONDecodeError):
                    obj = json.loads("\n".join(data_lines))
                    if isinstance(obj, dict):
                        events.append(obj)
                data_lines = []
        if data_lines:
            with contextlib.suppress(json.JSONDecodeError):
                obj = json.loads("\n".join(data_lines))
                if isinstance(obj, dict):
                    events.append(obj)
        if events:
            parsed: Any = events[-1]
        elif body_text.strip():
            parsed = {
                "error": f"{status_label}: non-JSON event-stream response",
                "body_snippet": body_text.strip()[:200],
            }
        else:
            parsed = {}
    elif body_text.strip():
        try:
            parsed = json.loads(body_text)
        except json.JSONDecodeError:
            parsed = {
                "error": f"{status_label}: non-JSON response",
                "body_snippet": body_text.strip()[:200],
            }
    else:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {
            "error": f"{status_label}: unexpected JSON type {type(parsed).__name__}",
            "body_snippet": body_text.strip()[:200],
        }
    return status, parsed, new_sid


def _probe_mcp_task_spec(sock_path: Path, *, port: int | None = None) -> dict[str, Any]:
    st_init, res_init, sid = _mcp_http_rpc(
        sock_path,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "chtc-ep-smoke", "version": "0.1.0"},
            },
        },
        port=port,
    )
    if st_init != 200 or "error" in res_init:
        err: dict[str, Any] = {
            "init_status": st_init,
            "call_status": None,
            "ok": False,
            "has_result": False,
            "init_keys": sorted(res_init.keys()),
        }
        if "error" in res_init:
            err["error"] = res_init["error"]
        if "body_snippet" in res_init:
            err["body_snippet"] = res_init["body_snippet"]
        return err
    with contextlib.suppress(Exception):
        _mcp_http_rpc(
            sock_path,
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            port=port,
            session_id=sid,
        )
    st_call, res_call, _ = _mcp_http_rpc(
        sock_path,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ms_casa_task_spec",
                "arguments": {"params": {"task": "tclean"}},
            },
        },
        port=port,
        session_id=sid,
    )
    call_result = res_call.get("result") if isinstance(res_call.get("result"), dict) else {}
    is_error = bool(call_result.get("isError", False)) or ("error" in res_call)
    out: dict[str, Any] = {
        "init_status": st_init,
        "call_status": st_call,
        "ok": st_init == 200 and st_call == 200 and not is_error and bool(call_result),
        "has_result": bool(call_result),
        "init_keys": sorted(res_init.keys()),
    }
    if "error" in res_call:
        out["error"] = res_call["error"]
    if "body_snippet" in res_call:
        out["body_snippet"] = res_call["body_snippet"]
    return out


def _probe_jetstream_tls(base_url: str) -> dict[str, Any]:
    target = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(target, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return {"url": target, "status": int(resp.status), "tls_ok": True}
    except urllib.error.HTTPError as exc:
        return {"url": target, "status": int(exc.code), "tls_ok": True}
    except Exception as exc:
        return {
            "url": target,
            "status": None,
            "tls_ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _collect_lightweight_workspace_logs(workspace_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    if not workspace_dir.is_dir():
        return copied
    for root_str, dirnames, filenames in os.walk(workspace_dir):
        root = Path(root_str)
        # Prune heavy CASA table/image directories and MCP scratch state.
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d != ".radio_mcp" and not d.lower().endswith(_HEAVY_WORKSPACE_SUFFIXES)
        ]
        for fname in sorted(filenames):
            fpath = root / fname
            low = fname.lower()
            if low.endswith(_HEAVY_WORKSPACE_SUFFIXES):
                continue
            if not low.endswith(_LIGHT_LOG_SUFFIXES):
                continue
            if fpath.is_symlink() or not fpath.is_file():
                continue
            try:
                if fpath.stat().st_size > _MAX_WORKSPACE_LOG_BYTES:
                    continue
            except OSError:
                continue
            rel = fpath.relative_to(workspace_dir)
            out_path = dst_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                shutil.copy2(fpath, out_path)
                copied.append(rel.as_posix())
    return copied


def _pack_agent_result(
    *,
    out_tar_gz: Path,
    logs_agent_dir: Path,
    workspace_logs_dir: Path,
    key_file_name: str | None,
) -> None:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_tar_gz.with_name(f".{out_tar_gz.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tf:
            for fname in (
                "opencode.txt",
                "mcp_sidecar.log",
                "instruction.md",
                "task_meta.json",
                "agent_meta.json",
            ):
                p = logs_agent_dir / fname
                if p.is_file():
                    tf.add(p, arcname=fname)

            oc_db_dir = logs_agent_dir / "opencode" / "xdg-data" / "opencode"
            if oc_db_dir.is_dir():
                for db_file in sorted(oc_db_dir.glob("opencode.db*")):
                    if db_file.is_file() and not db_file.is_symlink():
                        rel = db_file.relative_to(logs_agent_dir)
                        tf.add(db_file, arcname=rel.as_posix())

            if workspace_logs_dir.is_dir():
                for item in sorted(workspace_logs_dir.rglob("*")):
                    if not item.is_file():
                        continue
                    if key_file_name and item.name == key_file_name:
                        continue
                    rel = item.relative_to(workspace_logs_dir)
                    tf.add(item, arcname=f"workspace_logs/{rel.as_posix()}")
        os.replace(tmp_path, out_tar_gz)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _start_mcp_sidecar(
    *,
    workspace_dir: Path,
    base_env: dict[str, str],
    log_path: Path,
    sock_dir: Path,
    view: dict[str, Any],
    home: Path,
) -> tuple[subprocess.Popen[bytes], dict[str, int], Any]:
    ports = _allocate_free_ports(3)
    mcp_ports = {
        "ms-inspect": ports[0],
        "ms-modify": ports[1],
        "ms-create": ports[2],
    }
    sidecar_env = dict(base_env)
    sidecar_env["RADIO_MCP_HOST"] = "127.0.0.1"
    sidecar_env["RADIO_MCP_PORT_MS_INSPECT"] = str(ports[0])
    sidecar_env["RADIO_MCP_PORT_MS_MODIFY"] = str(ports[1])
    sidecar_env["RADIO_MCP_PORT_MS_CREATE"] = str(ports[2])
    sidecar_env["RADIO_MCP_DIR"] = str(workspace_dir / ".radio_mcp")
    sidecar_env["RADIO_MCP_USE_MODULE"] = "1"
    existing_pp = sidecar_env.get("PYTHONPATH", "").strip()
    sidecar_env["PYTHONPATH"] = (
        f"/opt/mcp/site-packages:{existing_pp}" if existing_pp else "/opt/mcp/site-packages"
    )
    sidecar_env["RADIO_ANALYST_ROOT"] = "/opt/mcp/radio-analyst"

    py_bin = str(DEFAULT_CASA_PYTHON) if DEFAULT_CASA_PYTHON.is_file() else sys.executable
    log_fh = log_path.open("wb")
    # The model can write files these servers read, so they get no internet and no tokens either.
    sidecar_env["PYTHONSAFEPATH"] = "1"
    sidecar_env["HOME"] = str(home)  # its own home: the model cannot write there
    socks = [sock_dir / f"m{i}" for i in range(len(ports))]
    proc = subprocess.Popen(
        _sandbox_command(
            {
                "serve": [[str(s), p] for s, p in zip(socks, ports, strict=True)],
                "view": view,
                "cmd": [py_bin, str(DEFAULT_SIDECAR_SCRIPT)],
                "cwd": str(workspace_dir),
            }
        ),
        cwd="/",
        env=sidecar_env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_sockets(
            list(zip(socks, ports, strict=True)), sidecar_proc=proc, timeout_sec=60.0
        )
    except BaseException:
        _stop_sidecar(proc, log_fh)
        raise
    return proc, mcp_ports, log_fh


def _stop_sidecar(proc: subprocess.Popen[bytes] | None, log_fh: Any) -> None:
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)
    if log_fh is not None:
        with contextlib.suppress(OSError):
            log_fh.close()


def _stage_data_tar(data_tar: Path, workspace_dir: Path, staging_dir: Path) -> None:
    _extract_archive(data_tar, staging_dir)
    staged_input = False
    for ms_name in ("input.ms", "calibrators.ms"):
        for cand in (staging_dir / ms_name, staging_dir / "data" / ms_name):
            if cand.is_dir():
                dst = workspace_dir / ms_name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(cand), str(dst))
                if ms_name == "input.ms":
                    staged_input = True
                break
    if not staged_input:
        ms_dirs = sorted(p for p in staging_dir.iterdir() if p.is_dir() and p.name.endswith(".ms"))
        if len(ms_dirs) == 1:
            dst = workspace_dir / "input.ms"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(ms_dirs[0]), str(dst))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run radio-bench OpenCode trial on CHTC EP.")
    parser.add_argument("--task-tar", type=Path, default=Path("task_bundle.tar.gz"))
    parser.add_argument("--data-tar", type=Path, default=None)
    parser.add_argument("--key-file", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", type=str, default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--api-format", type=str, default=DEFAULT_API_FORMAT)
    parser.add_argument("--context-window", type=int, default=131072)
    parser.add_argument("--max-output-tokens", type=int, default=32000)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--cpus", type=int, default=None)
    parser.add_argument("--timeout-sec", type=float, default=None)
    parser.add_argument(
        "--disable-web-search",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run zero-LLM EP isolation smoke check."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Always create out/ first so HTCondor transfer_output_files never holds on early crash.
    os.makedirs("out", exist_ok=True)
    Path("out/agent_result.tar.gz").touch()
    Path("ws_handoff.tar.zst").touch()
    started_at = _utc_now_iso()
    args = parse_args(argv)

    initial_cwd = Path.cwd().resolve()
    scratch = Path(os.environ.get("_CONDOR_SCRATCH_DIR") or str(initial_cwd)).resolve()

    home_dir = scratch / "home"
    skills_dir = home_dir / ".config" / "opencode" / "skills"
    var_tmp = scratch / "var_tmp"
    mpl_dir = scratch / "mplconfig"
    workspace_dir = scratch / "workspace"
    logs_agent_dir = scratch / "logs" / "agent"
    sock_dir = scratch / "s"
    llm_sock_dir = scratch / "l"
    tool_home = scratch / "tool_home"
    xdg_data = logs_agent_dir / "opencode" / "xdg-data"
    xdg_state = logs_agent_dir / "opencode" / "xdg-state"
    workspace_logs_dir = scratch / "workspace_logs_stage"

    api_key: str | None = None
    key_file_name: str | None = args.key_file.name if args.key_file is not None else None
    opencode_env: dict[str, str] = {}
    sidecar_proc: subprocess.Popen[bytes] | None = None
    sidecar_log_fh: Any = None
    mcp_ports: dict[str, int] | None = None
    servers: list[_UnixServer] = []
    model_view: dict[str, Any] | None = None

    agent_meta: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": None,
        "agent_setup_started_at": _utc_now_iso(),
        "agent_setup_finished_at": None,
        "agent_execution_started_at": None,
        "agent_execution_finished_at": None,
        "agent_name": "opencode",
        "agent_version": DEFAULT_OPENCODE_VERSION,
        "model_name": args.model,
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
        "api_format": args.api_format,
        "variant": args.variant,
        "disable_web_search": bool(args.disable_web_search),
        "context_window_tokens": int(args.context_window),
        "max_output_tokens": int(args.max_output_tokens),
        "arm": "00_none",
        "mcp_ports": None,
        "opencode_exit_code": None,
        "timed_out": False,
        "exception_type": None,
        "exception_message": None,
        "exception_traceback": None,
        "exception_occurred_at": None,
        "diagnostics": {},
        "wal_checkpoint": {},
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
        # Read and immediately unlink secret key file before unpacking tasks or launching anything.
        if args.key_file is not None:
            key_path = (
                args.key_file if args.key_file.is_absolute() else (initial_cwd / args.key_file)
            )
            if key_path.is_file():
                api_key = key_path.read_text(encoding="utf-8").strip()
                key_path.unlink(missing_ok=True)
            elif not args.smoke:
                raise FileNotFoundError(f"API key file not found: {key_path}")
        elif not args.smoke:
            default_key = initial_cwd / "jetstream.key"
            if default_key.is_file():
                key_file_name = default_key.name
                api_key = default_key.read_text(encoding="utf-8").strip()
                default_key.unlink(missing_ok=True)

        _assert_not_slash_tmp(scratch, label="SCRATCH")
        (scratch / "out").mkdir(parents=True, exist_ok=True)
        for d in (home_dir, skills_dir, var_tmp, mpl_dir, workspace_dir, xdg_data, xdg_state):
            d.mkdir(parents=True, exist_ok=True)
        for d in (sock_dir, llm_sock_dir, tool_home):
            d.mkdir(mode=0o700, exist_ok=True)
        # What each area may see of the job folder. Everything else in it is hidden.
        common = [str(workspace_dir), str(var_tmp), str(mpl_dir)]
        model_view = {
            "scratch": str(scratch),
            "binds": [
                *([d, False] for d in (*common, str(home_dir), str(xdg_data), str(xdg_state))),
                [str(sock_dir), True],
                [str(llm_sock_dir), True],
            ],
        }
        tool_view = {
            "scratch": str(scratch),
            "binds": [[d, False] for d in (*common, str(tool_home), str(sock_dir))],
        }

        base_env = dict(os.environ)
        base_env.pop(args.api_key_env, None)
        for name in list(base_env):
            if name.startswith(("_CONDOR_", "BEARER_TOKEN", "SCITOKEN", "X509_")):
                base_env.pop(name)
        base_env.update(
            {
                "HOME": str(home_dir),
                "TMPDIR": str(var_tmp),
                "MPLCONFIGDIR": str(mpl_dir),
                "CASASITECONFIG": "/etc/casa/config.py",
                "RADIO_MCP_DIR": str(workspace_dir / ".radio_mcp"),
                "OMP_WAIT_POLICY": "PASSIVE",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OPENCODE_FAKE_VCS": "git",
                "XDG_DATA_HOME": str(xdg_data),
                "XDG_STATE_HOME": str(xdg_state),
            }
        )
        os.environ["HOME"] = str(home_dir)
        os.environ["TMPDIR"] = str(var_tmp)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)
        os.environ["CASASITECONFIG"] = "/etc/casa/config.py"
        os.environ["RADIO_MCP_DIR"] = str(workspace_dir / ".radio_mcp")
        os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        os.environ["OPENCODE_FAKE_VCS"] = "git"
        os.environ["XDG_DATA_HOME"] = str(xdg_data)
        os.environ["XDG_STATE_HOME"] = str(xdg_state)
        if args.smoke:
            agent_meta["agent_setup_finished_at"] = _utc_now_iso()
            agent_meta["agent_execution_started_at"] = _utc_now_iso()
            checks: dict[str, Any] = {}
            if DEFAULT_SIDECAR_SCRIPT.is_file():
                sidecar_proc, mcp_ports, sidecar_log_fh = _start_mcp_sidecar(
                    workspace_dir=workspace_dir,
                    base_env=base_env,
                    log_path=logs_agent_dir / "mcp_sidecar.log",
                    sock_dir=sock_dir,
                    view=tool_view,
                    home=tool_home,
                )
                agent_meta["mcp_ports"] = mcp_ports
                checks["mcp_ports_ready"] = True
                checks["mcp_task_spec"] = _probe_mcp_task_spec(
                    sock_dir / "m0", port=mcp_ports["ms-inspect"]
                )
            else:
                checks["mcp_ports_ready"] = None

            py_bin = str(DEFAULT_CASA_PYTHON) if DEFAULT_CASA_PYTHON.is_file() else sys.executable
            sb_rc, sb_timeout, sb_stdout = _run_in_two_level_sandbox(
                [
                    py_bin,
                    "-c",
                    _SMOKE_SANDBOX_CHECK_CODE,
                    str(DEFAULT_MCP_OPT_DIR),
                    str(os.getuid()),
                    *_credential_dirs(),
                ],
                cwd=workspace_dir,
                env=base_env,
                timeout_sec=60.0,
                log_path=None,
                view=model_view,
            )
            sb_parsed: dict[str, Any] = {}
            for line in reversed(sb_stdout.splitlines()):
                s = line.strip()
                if s.startswith("{"):
                    with contextlib.suppress(json.JSONDecodeError):
                        sb_parsed = json.loads(s)
                        break
            checks["sandbox"] = {
                "rc": sb_rc,
                "timed_out": sb_timeout,
                **sb_parsed,
            }
            checks["jetstream_tls"] = _probe_jetstream_tls(args.base_url)

            smoke_ok = (
                sb_rc == 0
                and not sb_timeout
                and bool(sb_parsed.get("uid_matches"))
                and bool(sb_parsed.get("mcp_masked"))
                and bool(sb_parsed.get("ms_inspect_blocked"))
                and bool(sb_parsed.get("mnt_locked_ok"))
                and bool(sb_parsed.get("internet_blocked"))
                and bool(sb_parsed.get("tokens_hidden"))
                and bool(sb_parsed.get("job_folder_hidden"))
                and bool(checks["jetstream_tls"].get("tls_ok"))
                and (checks.get("mcp_task_spec") is None or bool(checks["mcp_task_spec"].get("ok")))
            )
            checks["smoke_ok"] = smoke_ok
            agent_meta["smoke_checks"] = checks
            agent_meta["opencode_exit_code"] = 0 if smoke_ok else 1
            agent_meta["agent_execution_finished_at"] = _utc_now_iso()

            marker = {
                "smoke": True,
                "smoke_ok": smoke_ok,
                "timestamp": _utc_now_iso(),
                "hostname": socket.gethostname(),
            }
            (workspace_dir / "smoke_marker.txt").write_text(
                json.dumps(marker, indent=2) + "\n", encoding="utf-8"
            )
            (logs_agent_dir / "opencode.txt").write_text("", encoding="utf-8")
            (logs_agent_dir / "task_meta.json").write_text(
                json.dumps({"task_id": "smoke", "arm": "11_full", "smoke": True}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(checks, indent=2), flush=True)
            if not smoke_ok:
                rc_out = 1
        else:
            if not api_key:
                raise RuntimeError(
                    f"Missing API key: pass --key-file containing trimmed {args.api_key_env}"
                )

            task_tar = (
                args.task_tar if args.task_tar.is_absolute() else (initial_cwd / args.task_tar)
            )
            if not task_tar.is_file():
                raise FileNotFoundError(f"Task bundle not found: {task_tar}")

            bundle_dir = scratch / "task_bundle"
            _extract_archive(task_tar, bundle_dir)

            task_toml_path = bundle_dir / "task.toml"
            if not task_toml_path.is_file():
                raise FileNotFoundError(f"Missing task.toml inside {task_tar}")
            task_toml = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
            meta = dict(task_toml.get("metadata") or {})
            agent_sec = dict(task_toml.get("agent") or {})
            env_sec = dict(task_toml.get("environment") or {})
            ver_sec = dict(task_toml.get("verifier") or {})

            _check_analyst_version(meta.get("analyst_sha"), os.environ.get("RADIO_ANALYST_SHA"))
            arm = str(meta.get("arm") or "00_none").strip()
            agent_meta["arm"] = arm
            omp_threads = str(
                args.cpus
                if args.cpus is not None
                else (env_sec.get("cpus") or os.environ.get("OMP_NUM_THREADS") or 4)
            )
            base_env["OMP_NUM_THREADS"] = omp_threads
            os.environ["OMP_NUM_THREADS"] = omp_threads

            agent_timeout_sec = (
                float(args.timeout_sec)
                if args.timeout_sec is not None
                else float(agent_sec.get("timeout_sec") or 1800.0)
            )
            verifier_timeout_sec = float(ver_sec.get("timeout_sec") or 600.0)

            task_meta_payload = {
                "metadata": meta,
                "task_id": str(meta.get("task_id") or bundle_dir.name),
                "arm": arm,
                "agent_timeout_sec": agent_timeout_sec,
                "verifier_timeout_sec": verifier_timeout_sec,
                "cpus": int(omp_threads),
                "memory_mb": int(env_sec.get("memory_mb") or 8192),
                "mcp_servers": list(env_sec.get("mcp_servers") or []),
            }
            (logs_agent_dir / "task_meta.json").write_text(
                json.dumps(task_meta_payload, indent=2) + "\n", encoding="utf-8"
            )

            # Stage input datasets (OSDF --data-tar takes precedence when supplied).
            if args.data_tar is not None:
                dtar = (
                    args.data_tar if args.data_tar.is_absolute() else (initial_cwd / args.data_tar)
                )
                if not dtar.is_file():
                    raise FileNotFoundError(f"Data tarball not found: {dtar}")
                _stage_data_tar(dtar, workspace_dir, scratch / "data_stage")

            bundle_data = bundle_dir / "environment" / "data"
            if bundle_data.is_dir():
                for ms_name in ("input.ms", "calibrators.ms"):
                    src_ms = bundle_data / ms_name
                    dst_ms = workspace_dir / ms_name
                    if src_ms.is_dir() and not dst_ms.exists():
                        shutil.copytree(src_ms, dst_ms)

            seed_ws = bundle_dir / "environment" / "seed_workspace"
            if seed_ws.is_dir():
                _copy_tree_contents(seed_ws, workspace_dir)

            bundle_skills = bundle_dir / "environment" / "skills"
            if bundle_skills.is_dir():
                _copy_tree_contents(bundle_skills, skills_dir)

            oc_cfg_dir = home_dir / ".config" / "opencode"
            oc_cfg_dir.mkdir(parents=True, exist_ok=True)
            if arm == "11_orchestrated":
                ws_opencode = workspace_dir / ".opencode"
                if ws_opencode.is_dir():
                    _copy_tree_contents(ws_opencode, oc_cfg_dir)
                ws_claude = workspace_dir / ".claude"
                if ws_claude.is_dir():
                    _copy_tree_contents(ws_claude, home_dir / ".claude")
                for dup_cfg in (
                    workspace_dir / "opencode.json",
                    workspace_dir / "opencode.jsonc",
                    ws_opencode / "opencode.json",
                    ws_opencode / "opencode.jsonc",
                ):
                    if dup_cfg.is_file():
                        dup_cfg.unlink()

            # Rewrite /workspace and /skills paths across prompt, guides, and agent definitions.
            inst_src = bundle_dir / "instruction.md"
            if not inst_src.is_file():
                raise FileNotFoundError(f"Missing instruction.md inside {task_tar}")
            rendered_instruction = _rewrite_ep_paths(
                inst_src.read_text(encoding="utf-8", errors="replace"),
                workspace_dir=workspace_dir,
                skills_dir=skills_dir,
            )
            (logs_agent_dir / "instruction.md").write_text(rendered_instruction, encoding="utf-8")

            for md_file in (workspace_dir / "AGENTS.md", workspace_dir / "CLAUDE.md"):
                _rewrite_markdown_file(md_file, workspace_dir=workspace_dir, skills_dir=skills_dir)
            for agents_dir in (oc_cfg_dir / "agents", workspace_dir / ".opencode" / "agents"):
                if agents_dir.is_dir():
                    for md_file in sorted(agents_dir.glob("*.md")):
                        _rewrite_markdown_file(
                            md_file, workspace_dir=workspace_dir, skills_dir=skills_dir
                        )

            needs_mcp = arm in TOOL_ARMS or bool(env_sec.get("mcp_servers"))
            if needs_mcp:
                if not DEFAULT_SIDECAR_SCRIPT.is_file():
                    raise FileNotFoundError(
                        f"Tool arm {arm!r} requires {DEFAULT_SIDECAR_SCRIPT} (use rb-agent-mcp image)"
                    )
                sidecar_proc, mcp_ports, sidecar_log_fh = _start_mcp_sidecar(
                    workspace_dir=workspace_dir,
                    base_env=base_env,
                    log_path=logs_agent_dir / "mcp_sidecar.log",
                    sock_dir=sock_dir,
                    view=tool_view,
                    home=tool_home,
                )
                agent_meta["mcp_ports"] = mcp_ports

            # The model gets no key and no internet: only these file-socket bridges.
            relay_server, relay_prefix = _start_llm_relay(
                llm_sock_dir / "llm",
                base_url=args.base_url,
                api_key=api_key,
                api_format=args.api_format,
                model_id=args.model.split("/", 1)[-1],
            )
            servers.append(relay_server)
            relay_port = _allocate_free_ports(1)[0]
            bridges = [(relay_port, str(llm_sock_dir / "llm"))]
            for i, port in enumerate((mcp_ports or {}).values()):
                bridges.append((port, str(sock_dir / f"m{i}")))

            # Write ONE merged opencode.json (no opencode.jsonc).
            stale_jsonc = oc_cfg_dir / "opencode.jsonc"
            if stale_jsonc.exists():
                stale_jsonc.unlink()
            merged_oc_cfg = _build_opencode_config(
                model_name=args.model,
                base_url=f"http://127.0.0.1:{relay_port}{relay_prefix}",
                api_key_env=args.api_key_env,
                api_format=args.api_format,
                context_window=args.context_window,
                max_output_tokens=args.max_output_tokens,
                disable_web_search=bool(args.disable_web_search),
                arm=arm,
                mcp_ports=mcp_ports,
            )
            (oc_cfg_dir / "opencode.json").write_text(
                json.dumps(merged_oc_cfg, indent=2) + "\n", encoding="utf-8"
            )

            opencode_bin = _resolve_opencode_binary(base_env)
            agent_meta["agent_version"] = _detect_opencode_version(opencode_bin, base_env)
            agent_meta["agent_setup_finished_at"] = _utc_now_iso()

            opencode_cmd = [
                opencode_bin,
                f"--model={args.model}",
                "run",
                "--format=json",
            ]
            tail_flags = ["--variant", args.variant] if args.variant else []
            tail_flags += ["--thinking", "--dangerously-skip-permissions"]

            # OpenCode needs some value here; the relay replaces it with the real key.
            opencode_env = dict(base_env)
            opencode_env[args.api_key_env] = "held-by-relay"
            opencode_env["PWD"] = str(workspace_dir)  # OpenCode starts where PWD says
            if int(args.max_output_tokens) > 32000:
                opencode_env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(
                    int(args.max_output_tokens)
                )

            opencode_log_path = logs_agent_dir / "opencode.txt"
            agent_meta["agent_execution_started_at"] = _utc_now_iso()
            oc_rc, oc_timed_out, oc_resumes = _run_opencode_with_resume(
                opencode_cmd,
                tail_flags,
                rendered_instruction,
                cwd=workspace_dir,
                env=opencode_env,
                timeout_sec=agent_timeout_sec,
                log_path=opencode_log_path,
                bridges=bridges,
                view=model_view,
            )
            agent_meta["agent_execution_finished_at"] = _utc_now_iso()
            agent_meta["opencode_exit_code"] = oc_rc
            agent_meta["timed_out"] = oc_timed_out
            agent_meta["rate_limit_resumes"] = oc_resumes

            exc_type, exc_msg, diag = classify_opencode_run(
                opencode_log_path,
                exit_code=oc_rc,
                timed_out=oc_timed_out,
                timeout_sec=agent_timeout_sec,
            )
            agent_meta["diagnostics"] = diag
            if exc_type is not None:
                agent_meta["exception_type"] = exc_type
                agent_meta["exception_message"] = exc_msg
                agent_meta["exception_traceback"] = f"{exc_type}: {exc_msg}\n"
                agent_meta["exception_occurred_at"] = _utc_now_iso()

            # Clear secret reference from memory as soon as opencode exits.
            api_key = None
            opencode_env.clear()

    except Exception as exc:
        agent_meta["exception_type"] = type(exc).__name__
        agent_meta["exception_message"] = str(exc)
        agent_meta["exception_traceback"] = traceback.format_exc()
        agent_meta["exception_occurred_at"] = _utc_now_iso()
        traceback.print_exc(file=sys.stderr)
        rc_out = 1
    finally:
        api_key = None
        opencode_env.clear()
        agent_meta["finished_at"] = _utc_now_iso()
        if agent_meta["agent_setup_finished_at"] is None:
            agent_meta["agent_setup_finished_at"] = agent_meta["finished_at"]

        db_path = xdg_data / "opencode" / "opencode.db"
        agent_meta["wal_checkpoint"] = {"db_exists": db_path.is_file(), "checkpointed": False}
        if model_view is not None and db_path.is_file():
            with contextlib.suppress(Exception):
                ck_rc, _, ck_out = _run_in_two_level_sandbox(
                    [sys.executable, "-I", "-c", _CHECKPOINT_CODE, str(db_path)],
                    cwd=workspace_dir,
                    env={"PATH": "/usr/bin:/bin"},
                    timeout_sec=30.0,
                    log_path=None,
                    view=model_view,
                )
                agent_meta["wal_checkpoint"].update(
                    checkpointed=ck_rc == 0, output=ck_out.strip()[:200]
                )
        _stop_sidecar(sidecar_proc, sidecar_log_fh)
        for server in servers:
            with contextlib.suppress(Exception):
                server.shutdown()
                server.server_close()

        # Fall back to initial_cwd staging dirs if scratch validation failed before mkdir.
        eff_logs_dir = (
            logs_agent_dir if logs_agent_dir.is_dir() else (initial_cwd / "out" / "_logs")
        )
        eff_ws_dir = (
            workspace_dir if workspace_dir.is_dir() else (initial_cwd / "out" / "_empty_ws")
        )
        eff_logs_dir.mkdir(parents=True, exist_ok=True)
        eff_ws_dir.mkdir(parents=True, exist_ok=True)

        with contextlib.suppress(Exception):
            _collect_lightweight_workspace_logs(eff_ws_dir, workspace_logs_dir)

        with contextlib.suppress(Exception):
            (eff_logs_dir / "agent_meta.json").write_text(
                json.dumps(agent_meta, indent=2) + "\n", encoding="utf-8"
            )

        # Unconditionally write ws_handoff.tar.zst and out/agent_result.tar.gz in initial_cwd
        # so HTCondor ON_EXIT transfers succeed even on timeout or failure.
        handoff_path = initial_cwd / "ws_handoff.tar.zst"
        try:
            _create_tar_zst(eff_ws_dir, handoff_path, exclude_names={".radio_mcp"})
        except Exception as handoff_exc:
            print(f"[run_ep_agent] failed to write {handoff_path}: {handoff_exc}", file=sys.stderr)
            rc_out = 1
            with contextlib.suppress(OSError):
                handoff_path.touch()

        out_tar = initial_cwd / "out" / "agent_result.tar.gz"
        try:
            _pack_agent_result(
                out_tar_gz=out_tar,
                logs_agent_dir=eff_logs_dir,
                workspace_logs_dir=workspace_logs_dir,
                key_file_name=key_file_name,
            )
        except Exception as pack_exc:
            print(f"[run_ep_agent] failed to write {out_tar}: {pack_exc}", file=sys.stderr)
            rc_out = 1
        for fallback_tmp in (initial_cwd / "out" / "_logs", initial_cwd / "out" / "_empty_ws"):
            if fallback_tmp.exists():
                shutil.rmtree(fallback_tmp, ignore_errors=True)

    return rc_out


if __name__ == "__main__":
    raise SystemExit(main())
