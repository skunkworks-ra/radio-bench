#!/usr/bin/env python3
"""Local pack, HTCondor submit rendering, and Harbor 0.26.0 import CLI for CHTC EP trials."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import yaml
from harbor.agents.installed.opencode import OpenCode
from harbor.models.agent.context import AgentContext
from harbor.models.job.config import JobConfig
from harbor.models.job.result import JobResult, JobStats
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.task.config import VerifierEnvironmentMode
from harbor.models.task.id import LocalTaskId
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import (
    AgentInfo,
    ExceptionInfo,
    ModelInfo,
    TimingInfo,
    TrialResult,
)
from harbor.models.verifier.result import VerifierResult
from harbor.utils.trajectory_utils import format_trajectory_json, load_model_usage_from_trajectory

from radio_bench.analysis._trace import extract_agent_runtime_diagnostics
from radio_bench.config import load_bench_config, load_models_config, materialize_pack_source
from radio_bench.render_jobs import OPENCODE_IMPORT_PATH, _build_single_agent_dict

SCRIPTS_DIR = Path(__file__).resolve().parent
AGENT_SUB_TMPL = SCRIPTS_DIR / "agent.sub.tmpl"
VERIFIER_SUB_TMPL = SCRIPTS_DIR / "verifier.sub.tmpl"
REPO_DIR = SCRIPTS_DIR.parents[1]
AGENT_IMAGE_PATHS = ("images/apptainer", "images/serve_mcp_sidecar.py")
# bench.toml is left out: it holds image_commit itself and is updated after each build.
VERIFIER_IMAGE_PATHS = (
    "images/apptainer",
    "src",
    "suites",
    "pyproject.toml",
    "configs/models.toml",
)
BUILD_PATHS = (
    "src",
    "suites",
    "configs",
    "images",
    "scripts",
    "bench.toml",
    "pyproject.toml",
    "README.md",
)

DEFAULT_MODEL = "jetstream/muse-glimmer"
DEFAULT_BASE_URL = "https://llm.jetstream-cloud.org/api/v1"
DEFAULT_API_KEY_ENV = "JETSTREAM_API_KEY"
DEFAULT_API_FORMAT = "openai_chat_completions"
DEFAULT_OPENCODE_VERSION = "1.19.5"
TOOL_ARMS = frozenset({"10_tools", "11_full", "11_orchestrated"})


def resolve_osdf_root() -> str:
    """Return the configured OSDF folder; there is no default."""
    root = load_bench_config().osdf_root
    if not root:
        raise ValueError(
            "osdf_root is not set: add [chtc] chtc_user to bench.local.toml "
            "or set RADIO_BENCH_CHTC_USER / RADIO_BENCH_OSDF_ROOT"
        )
    return root


def default_container_image(name: str) -> str:
    return f"{resolve_osdf_root()}/containers/radio-bench/{name}"


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def bench_sha() -> str:
    return _git("rev-parse", "--short=7", "HEAD")


def image_commit(paths: tuple[str, ...]) -> str:
    """Commit the containers were built from; stops if what they contain changed since then."""
    commit = load_bench_config().image_commit
    if not commit:
        raise ValueError("image_commit is not set: add [chtc] image_commit to bench.toml")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit.lower()):
        raise ValueError(f"image_commit must be a commit id, got {commit!r}")
    try:
        commit = _git("rev-parse", "--verify", "--quiet", f"{commit.lower()}^{{commit}}")[:7]
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"image_commit {commit!r} is not in this repo; git fetch first") from exc
    changed = _git("diff", "--name-only", commit, "--", *paths)
    changed += _git("ls-files", "--others", "--exclude-standard", "--", *paths)
    if changed:
        raise ValueError(f"Changed since containers were built at {commit}; rebuild:\n{changed}")
    return commit


def agent_image_name(task: dict[str, Any]) -> str:
    stem = "rb-agent-mcp" if task["arm"] in TOOL_ARMS else "rb-agent-base"
    return f"{stem}-{task['analyst_sha']}-{image_commit(AGENT_IMAGE_PATHS)}.sif"


def verifier_image_name() -> str:
    return f"rb-verifier-{image_commit(VERIFIER_IMAGE_PATHS)}.sif"


def render_build_sub(pack_id: str, out_path: Path | None = None) -> str:
    """Render the container build job for a pack and the current, pushed radio-bench commit."""
    dirty = _git("status", "--porcelain", "--", *BUILD_PATHS)
    if dirty:
        raise ValueError(f"Uncommitted changes; commit before building:\n{dirty}")
    if not _git("branch", "-r", "--contains", "HEAD"):
        raise ValueError("HEAD is not on GitHub; push before building")
    cfg = load_bench_config()
    _, full, short = materialize_pack_source(cfg.get_pack(pack_id), cfg.work_dir)
    bench = bench_sha()
    rendered = _render_template(
        SCRIPTS_DIR / "build.sub.tmpl",
        {
            "arguments": f"{full} {short} {_git('rev-parse', 'HEAD')} {pack_id}",
            "agent_base_url": default_container_image(f"rb-agent-base-{short}-{bench}.sif"),
            "agent_mcp_url": default_container_image(f"rb-agent-mcp-{short}-{bench}.sif"),
            "verifier_url": default_container_image(f"rb-verifier-{bench}.sif"),
        },
    )
    if out_path is not None:
        _atomic_write_text(out_path, rendered)
    return rendered


def read_task_settings(task_dir: Path) -> dict[str, Any]:
    """Read arm, radio-analyst version and limits from a compiled task's task.toml."""
    doc = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    meta, env, ver = doc["metadata"], doc["environment"], doc["verifier"]
    ver_env = ver["environment"]
    return {
        "arm": str(meta["arm"]),
        "analyst_sha": str(meta["analyst_sha"]),
        "agent_cpus": int(env["cpus"]),
        "agent_memory": f"{int(env['memory_mb'])} MB",
        "agent_timeout_sec": float(doc["agent"]["timeout_sec"]),
        "verifier_cpus": int(ver_env["cpus"]),
        "verifier_memory": f"{int(ver_env['memory_mb'])} MB",
        "verifier_timeout_sec": float(ver["timeout_sec"]),
    }


def key_file_name(api_key_env: str) -> str:
    """JETSTREAM_API_KEY -> jetstream.key, NRP_API_KEY -> nrp.key, TACC_API_KEY -> tacc.key."""
    stem = api_key_env.lower().removesuffix("_api_key")
    if not re.fullmatch(r"[a-z0-9_]+", stem):
        raise ValueError(f"Cannot name a key file for {api_key_env!r}; pass --key-file")
    return f"{stem}.key"


def check_agent_image(container_image: str, task: dict[str, Any]) -> None:
    """The radio-analyst version must match; an older radio-bench build may be named by hand."""
    got = Path(urllib.parse.urlsplit(container_image).path).name
    prefix = agent_image_name(task).rsplit("-", 1)[0]
    if not re.fullmatch(re.escape(prefix) + r"-[0-9a-f]{7}\.sif", got):
        raise ValueError(f"Container {got!r} does not match task (expected {prefix}-<commit>.sif)")


def read_model_settings(name: str) -> dict[str, Any]:
    """Resolve a model by key, alias or model name with the same settings as local jobs."""
    models = load_models_config().models
    hits = [
        m for m in models.values() if name == m.key or name == m.model_name or name in m.aliases
    ]
    if len(hits) != 1:
        raise ValueError(f"Unknown or ambiguous model {name!r}; known: {', '.join(sorted(models))}")
    m = hits[0]
    if m.harness != "opencode":
        raise ValueError(f"Model {m.key!r} uses {m.harness}; the cluster runner is opencode only")
    if m.opencode_config:
        raise ValueError(f"Model {m.key!r} has opencode_config, not supported on the cluster")
    if not m.disable_web_search:
        raise ValueError(f"Model {m.key!r} allows web search, not supported on the cluster")
    if m.opencode_version and m.opencode_version != DEFAULT_OPENCODE_VERSION:
        raise ValueError(f"Model {m.key!r} needs opencode {m.opencode_version}")
    cfg = _build_single_agent_dict(m)
    provider, model_id = m.model_name.split("/", 1)
    limit = cfg["kwargs"]["opencode_config"]["provider"][provider]["models"][model_id]["limit"]
    missing = [k for k in ("base_url", "model_api_key_name", "model_api_format") if not cfg.get(k)]
    if missing:
        raise ValueError(f"Model {m.key!r} is missing {', '.join(missing)}")
    return {
        "model": m.model_name,
        "base_url": cfg["base_url"],
        "api_key_env": cfg["model_api_key_name"],
        "api_format": cfg["model_api_format"],
        "context_window": int(limit["context"]),
        "max_output_tokens": int(limit["output"]),
    }


def default_handoff_url() -> str:
    return (
        f"{resolve_osdf_root()}/data/outputs/radio-bench/handoff/"
        "handoff_$(Cluster)_$(Process).tar.zst"
    )


_FORBIDDEN_TASK_BUNDLE_TOP = frozenset({"solution", "tests"})
_FORBIDDEN_TASK_BUNDLE_FILES = frozenset(
    {
        "docker-compose.yaml",
        "docker-compose.yml",
        "solve.py",
        "solve.sh",
        "ground_truth.json",
        "rubric.json",
        "extract_config.json",
    }
)
_UNREPLACED_TMPL_RE = re.compile(r"\{\{[^}]+\}\}")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _parse_iso_dt(val: Any) -> datetime | None:
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=UTC)
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="r:*") as tf:
        tf.extractall(dest_dir, filter="data")


def pack_task(
    compiled_task_dir: Path,
    out_dir: Path,
    *,
    exclude_data: bool = False,
) -> dict[str, Any]:
    """Pack a compiled Harbor task into task_bundle.tar.gz and tests_bundle.tar.gz."""
    task_dir = compiled_task_dir.resolve()
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Compiled task directory not found: {task_dir}")

    task_toml_path = task_dir / "task.toml"
    instruction_path = task_dir / "instruction.md"
    env_dir = task_dir / "environment"
    tests_dir = task_dir / "tests"
    for req in (task_toml_path, instruction_path, env_dir, tests_dir):
        if not req.exists():
            raise FileNotFoundError(f"Compiled task missing required entry: {req}")

    parsed_toml = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
    meta = parsed_toml.get("metadata") if isinstance(parsed_toml.get("metadata"), dict) else {}
    task_id = str(meta.get("task_id") or task_dir.name)
    arm = str(meta.get("arm") or "00_none")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    task_tar = out_dir / "task_bundle.tar.gz"
    tests_tar = out_dir / "tests_bundle.tar.gz"

    task_members: list[str] = []
    with tarfile.open(task_tar, mode="w:gz", dereference=True) as tf:
        tf.add(task_toml_path, arcname="task.toml")
        task_members.append("task.toml")
        tf.add(instruction_path, arcname="instruction.md")
        task_members.append("instruction.md")

        for root_str, dirnames, filenames in os.walk(env_dir, followlinks=True):
            cur = Path(root_str)
            rel_env = cur.relative_to(env_dir)
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _FORBIDDEN_TASK_BUNDLE_TOP:
                    continue
                if exclude_data and rel_env == Path(".") and d == "data":
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            kept_files = [f for f in sorted(filenames) if f not in _FORBIDDEN_TASK_BUNDLE_FILES]
            if not dirnames and not kept_files and rel_env != Path("."):
                arc_dir = (Path("environment") / rel_env).as_posix()
                tf.add(cur, arcname=arc_dir, recursive=False)
                task_members.append(arc_dir)

            for fname in kept_files:
                src_file = cur / fname
                arc = (Path("environment") / rel_env / fname).as_posix()
                tf.add(src_file, arcname=arc)
                task_members.append(arc)

    tests_members: list[str] = []
    with tarfile.open(tests_tar, mode="w:gz", dereference=True) as tf:
        for root_str, dirnames, filenames in os.walk(tests_dir, followlinks=True):
            cur = Path(root_str)
            rel_t = cur.relative_to(tests_dir)
            dirnames[:] = sorted(dirnames)
            for fname in sorted(filenames):
                if fname in {"docker-compose.yaml", "docker-compose.yml"}:
                    continue
                src_file = cur / fname
                arc = (rel_t / fname).as_posix() if rel_t != Path(".") else fname
                tf.add(src_file, arcname=arc)
                tests_members.append(arc)

    return {
        "task_id": task_id,
        "arm": arm,
        "task_bundle": str(task_tar),
        "tests_bundle": str(tests_tar),
        "task_bundle_bytes": task_tar.stat().st_size,
        "tests_bundle_bytes": tests_tar.stat().st_size,
        "task_member_count": len(task_members),
        "tests_member_count": len(tests_members),
        "exclude_data": bool(exclude_data),
    }


def validate_submit_text(text: str) -> None:
    """Enforce CHTC WISC-PATH-EP submit hygiene invariants on rendered submit text."""
    unreplaced = _UNREPLACED_TMPL_RE.findall(text)
    if unreplaced:
        raise ValueError(f"Unreplaced template placeholders in submit file: {unreplaced}")
    if "HoldReasonCode == 12" in text or "HoldReasonCode==12" in text:
        raise ValueError("Submit file must never auto-release HoldReasonCode == 12")
    if "HoldReasonCode == 13" not in text:
        raise ValueError("Submit file must preserve periodic_release for HoldReasonCode == 13")
    if "/home/" in text:
        raise ValueError("Submit file must not reference /home/ paths under MCP submission")
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^log\s*=", stripped, re.IGNORECASE):
            raise ValueError(f"Submit file must omit 'log =' directive: {stripped!r}")
        if stripped.startswith("transfer_output_files") and re.search(r"\bout/?\s*(,|$)", stripped):
            raise ValueError(
                f"transfer_output_files must name single files, not the out folder: {stripped!r}"
            )
    if '+DESIRED_Sites = "WISC-PATH"' not in text:
        raise ValueError('Submit file missing +DESIRED_Sites = "WISC-PATH"')
    if 'requirements = (GLIDEIN_Site == "WISC-PATH")' not in text:
        raise ValueError('Submit file missing requirements = (GLIDEIN_Site == "WISC-PATH")')
    if "max_retries = 0" not in text:
        raise ValueError("Submit file missing max_retries = 0")


def _render_template(tmpl_path: Path, values: dict[str, str]) -> str:
    content = tmpl_path.read_text(encoding="utf-8")
    for key, val in values.items():
        content = content.replace(f"{{{{{key}}}}}", val)
    validate_submit_text(content)
    return content


def render_agent_sub(
    *,
    container_image: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    api_format: str = DEFAULT_API_FORMAT,
    key_file: str | None = "jetstream.key",
    task_tar: str = "task_bundle.tar.gz",
    data_osdf_url: str | None = None,
    handoff_osdf_url: str | None = None,
    cpus: int = 4,
    memory: str = "12 GB",
    disk: str = "10 GB",
    timeout_sec: float | None = None,
    variant: str | None = None,
    context_window: int | None = None,
    max_output_tokens: int | None = None,
    runs: int = 1,
    smoke: bool = False,
    stdout_file: str = "agent_$(Cluster)_$(Process).out",
    stderr_file: str = "agent_$(Cluster)_$(Process).err",
    out_path: Path | None = None,
) -> str:
    """Render HTCondor submit file for Job 1 (Agent)."""
    if runs < 1:
        raise ValueError("--runs must be at least 1")
    if handoff_osdf_url is None:
        handoff_osdf_url = default_handoff_url()
    if runs > 1 and "$(Process)" not in handoff_osdf_url:
        raise ValueError("--runs above 1 needs $(Process) in --handoff-osdf-url")
    inputs: list[str] = ["run_ep_agent.py"]
    arg_parts: list[str] = ["-I", "run_ep_agent.py"]

    if smoke:
        arg_parts.append("--smoke")
        arg_parts.extend(["--base-url", base_url])
        if key_file:
            inputs.append(key_file)
            arg_parts.extend(["--key-file", Path(key_file).name])
    else:
        inputs.append(task_tar)
        arg_parts.extend(["--task-tar", Path(task_tar).name])
        if key_file:
            inputs.append(key_file)
            arg_parts.extend(["--key-file", Path(key_file).name])
        if data_osdf_url:
            inputs.append(data_osdf_url)
            arg_parts.extend(["--data-tar", Path(urllib.parse.urlsplit(data_osdf_url).path).name])
        arg_parts.extend(
            [
                "--model",
                model,
                "--base-url",
                base_url,
                "--api-key-env",
                api_key_env,
                "--api-format",
                api_format,
                "--cpus",
                str(int(cpus)),
            ]
        )
        if timeout_sec is not None:
            arg_parts.extend(["--timeout-sec", str(float(timeout_sec))])
        if variant:
            arg_parts.extend(["--variant", variant])
        if context_window is not None:
            arg_parts.extend(["--context-window", str(int(context_window))])
        if max_output_tokens is not None:
            arg_parts.extend(["--max-output-tokens", str(int(max_output_tokens))])

    encrypt_line = f"encrypt_input_files = {Path(key_file).name}\n" if key_file else ""
    rendered = _render_template(
        AGENT_SUB_TMPL,
        {
            "container_image": container_image,
            "arguments": " ".join(arg_parts),
            "transfer_input_files": ", ".join(inputs),
            "encrypt_input_line": encrypt_line,
            "runs": str(int(runs)),
            "handoff_osdf_url": handoff_osdf_url,
            "stdout_file": stdout_file,
            "stderr_file": stderr_file,
            "request_cpus": str(int(cpus)),
            "request_memory": memory,
            "request_disk": disk,
        },
    )
    if out_path is not None:
        _atomic_write_text(out_path, rendered)
    return rendered


def render_verifier_sub(
    *,
    container_image: str,
    handoff_osdf_url: str,
    tests_tar: str | None = "tests_bundle.tar.gz",
    cpus: int = 4,
    memory: str = "12 GB",
    disk: str = "10 GB",
    timeout_sec: float | None = None,
    smoke: bool = False,
    stdout_file: str = "verifier.out",
    stderr_file: str = "verifier.err",
    out_path: Path | None = None,
) -> str:
    """Render HTCondor submit file for Job 2 (Offline Verifier)."""
    inputs: list[str] = ["run_ep_verifier.py"]
    arg_parts: list[str] = [
        "-I",
        "run_ep_verifier.py",
        "--handoff-tar",
        Path(urllib.parse.urlsplit(handoff_osdf_url).path).name,
        "--cpus",
        str(int(cpus)),
    ]
    if smoke:
        arg_parts.append("--smoke")
        if tests_tar:
            inputs.append(tests_tar)
            arg_parts.extend(["--tests-tar", Path(tests_tar).name])
    else:
        if not tests_tar:
            raise ValueError("tests_tar is required when not rendering --smoke")
        inputs.append(tests_tar)
        arg_parts.extend(["--tests-tar", Path(tests_tar).name])
    if timeout_sec is not None:
        arg_parts.extend(["--timeout-sec", str(float(timeout_sec))])
    inputs.append(handoff_osdf_url)

    rendered = _render_template(
        VERIFIER_SUB_TMPL,
        {
            "container_image": container_image,
            "arguments": " ".join(arg_parts),
            "transfer_input_files": ", ".join(inputs),
            "stdout_file": stdout_file,
            "stderr_file": stderr_file,
            "request_cpus": str(int(cpus)),
            "request_memory": memory,
            "request_disk": disk,
        },
    )
    if out_path is not None:
        _atomic_write_text(out_path, rendered)
    return rendered


def _split_provider_and_model(full_model_name: str) -> tuple[str | None, str]:
    clean = full_model_name.strip()
    if "/" in clean:
        provider, bare = clean.split("/", 1)
        return provider.strip() or None, bare.strip()
    return None, clean


def _compute_task_checksum(
    task_dir: Path | None,
    task_meta: dict[str, Any],
    rendered_instruction: str | None,
) -> str:
    h = hashlib.sha256()
    if task_dir is not None and task_dir.is_dir():
        for fname in ("task.toml", "instruction.md"):
            p = task_dir / fname
            if p.is_file():
                h.update(fname.encode("utf-8"))
                h.update(b"\x00")
                h.update(p.read_bytes())
        return h.hexdigest()
    h.update(json.dumps(task_meta, sort_keys=True).encode("utf-8"))
    if rendered_instruction:
        h.update(b"\x00")
        h.update(rendered_instruction.encode("utf-8"))
    return h.hexdigest()


def _coerce_api_format(raw: Any) -> ModelApiFormat | None:
    if isinstance(raw, ModelApiFormat):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    val = raw.strip()
    for member in ModelApiFormat:
        if member.value == val:
            return member
    return None


def _build_agent_config_from_meta(
    agent_meta: dict[str, Any],
    job_yaml_cfg: JobConfig | None,
) -> AgentConfig:
    if job_yaml_cfg is not None and job_yaml_cfg.agents:
        return job_yaml_cfg.agents[0].model_copy(deep=True)

    full_model = str(agent_meta.get("model_name") or DEFAULT_MODEL)
    agent_version = str(agent_meta.get("agent_version") or DEFAULT_OPENCODE_VERSION)
    kwargs: dict[str, Any] = {
        "version": agent_version,
        "disable_web_search": bool(agent_meta.get("disable_web_search", True)),
    }
    variant = agent_meta.get("variant")
    if isinstance(variant, str) and variant.strip():
        kwargs["variant"] = variant.strip()

    ctx_tok = agent_meta.get("context_window_tokens")
    out_tok = agent_meta.get("max_output_tokens")
    provider, bare_model = _split_provider_and_model(full_model)
    if (
        provider
        and bare_model
        and isinstance(ctx_tok, int)
        and ctx_tok > 0
        and isinstance(out_tok, int)
        and out_tok > 0
    ):
        kwargs["opencode_config"] = {
            "provider": {
                provider: {
                    "models": {
                        bare_model: {
                            "limit": {
                                "context": ctx_tok,
                                "output": out_tok,
                            }
                        }
                    }
                }
            }
        }

    return AgentConfig(
        import_path=OPENCODE_IMPORT_PATH,
        model_name=full_model,
        base_url=str(agent_meta.get("base_url") or DEFAULT_BASE_URL),
        model_api_key_name=str(agent_meta.get("api_key_env") or DEFAULT_API_KEY_ENV),
        model_api_format=_coerce_api_format(agent_meta.get("api_format") or DEFAULT_API_FORMAT),
        kwargs=kwargs,
    )


def _build_exception_info(
    agent_meta: dict[str, Any],
    verifier_meta: dict[str, Any] | None,
    opencode_txt_path: Path | None,
) -> ExceptionInfo | None:
    src: dict[str, Any] | None = None
    if isinstance(agent_meta.get("exception_type"), str) and agent_meta["exception_type"].strip():
        src = agent_meta
    elif (
        isinstance(verifier_meta, dict)
        and isinstance(verifier_meta.get("exception_type"), str)
        and verifier_meta["exception_type"].strip()
    ):
        src = verifier_meta

    if src is not None:
        etype = str(src["exception_type"]).strip()
        emsg = str(src.get("exception_message") or etype).strip()
        etb = str(src.get("exception_traceback") or f"{etype}: {emsg}\n")
        occ = (
            _parse_iso_dt(src.get("exception_occurred_at"))
            or _parse_iso_dt(src.get("finished_at"))
            or _utc_now()
        )
        return ExceptionInfo(
            exception_type=etype,
            exception_message=emsg,
            exception_traceback=etb,
            occurred_at=occ,
        )

    # Defensive check against opencode.txt if agent_meta omitted an error classification.
    if opencode_txt_path is not None and opencode_txt_path.is_file():
        diag = extract_agent_runtime_diagnostics(opencode_txt_path, None, None)
        if diag["decoder_collapse"]:
            msg = (
                "Upstream model decoder collapse detected "
                f"({diag['decoder_collapse_detail']}) in {opencode_txt_path.name}"
            )
            return ExceptionInfo(
                exception_type="ApiInternalServerError",
                exception_message=msg,
                exception_traceback=f"ApiInternalServerError: {msg}\n",
                occurred_at=_parse_iso_dt(agent_meta.get("finished_at")) or _utc_now(),
            )
        if diag["agent_exit_status"] == "provider_api_error":
            p_kind = diag["provider_error_kind"]
            p_code = diag["provider_status_code"]
            if p_kind == "upstream_connection_or_5xx":
                etype, msg = (
                    "ApiInternalServerError",
                    f"Upstream provider 5xx/connection error (HTTP {p_code})",
                )
            elif p_kind == "upstream_timeout_504":
                etype, msg = (
                    "ApiResponseStalledError",
                    f"Upstream provider gateway timeout (HTTP {p_code})",
                )
            elif p_kind == "rate_limit_429":
                etype, msg = (
                    "ApiRateLimitError",
                    f"Upstream provider rate limit (HTTP {p_code})",
                )
            else:
                code_sfx = f" (HTTP {p_code})" if p_code is not None else ""
                etype, msg = (
                    "NonZeroAgentExitCodeError",
                    f"Fatal upstream provider API error{code_sfx}",
                )
            return ExceptionInfo(
                exception_type=etype,
                exception_message=msg,
                exception_traceback=f"{etype}: {msg}\n",
                occurred_at=_parse_iso_dt(agent_meta.get("finished_at")) or _utc_now(),
            )

    return None


def _load_existing_job_id(job_dir: Path) -> UUID:
    res_path = job_dir / "result.json"
    existing = _read_json_dict(res_path)
    if isinstance(existing, dict) and isinstance(existing.get("id"), str):
        with contextlib.suppress(ValueError):
            return UUID(existing["id"])
    return uuid4()


def _collect_existing_trial_results(job_dir: Path) -> list[TrialResult]:
    results: list[TrialResult] = []
    if not job_dir.is_dir():
        return results
    for child in sorted(job_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        res_file = child / "result.json"
        if not res_file.is_file():
            continue
        raw = res_file.read_text(encoding="utf-8")
        results.append(TrialResult.model_validate_json(raw))
    return results


def import_trial(
    *,
    agent_tar: Path,
    verifier_tar: Path | None,
    job_dir: Path,
    job_config_yaml: Path | None = None,
    task_dir: Path | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Import Job 1 + Job 2 CHTC tarballs into a Harbor 0.26.0 job directory."""
    agent_tar = agent_tar.resolve()
    if not agent_tar.is_file():
        raise FileNotFoundError(f"Agent result tarball not found: {agent_tar}")
    if verifier_tar is not None:
        verifier_tar = verifier_tar.resolve()
        if not verifier_tar.is_file():
            raise FileNotFoundError(f"Verifier result tarball not found: {verifier_tar}")

    job_dir = job_dir.resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    job_id = _load_existing_job_id(job_dir)

    job_yaml_cfg: JobConfig | None = None
    if job_config_yaml is not None:
        raw_yaml = yaml.safe_load(job_config_yaml.read_text(encoding="utf-8"))
        if not isinstance(raw_yaml, dict):
            raise ValueError(f"Invalid job config YAML: {job_config_yaml}")
        raw_yaml = dict(raw_yaml)
        raw_yaml["job_name"] = job_dir.name
        raw_yaml["jobs_dir"] = str(job_dir.parent.resolve())
        job_yaml_cfg = JobConfig.model_validate(raw_yaml)

    stage_root = Path(tempfile.mkdtemp(prefix=".chtc_import_", dir=str(job_dir)))
    try:
        agent_stage = stage_root / "agent"
        _safe_extract_tar(agent_tar, agent_stage)
        verifier_stage = stage_root / "verifier"
        if verifier_tar is not None:
            _safe_extract_tar(verifier_tar, verifier_stage)

        task_meta = _read_json_dict(agent_stage / "task_meta.json") or {}
        agent_meta = _read_json_dict(agent_stage / "agent_meta.json") or {}
        verifier_meta = _read_json_dict(verifier_stage / "verifier_meta.json")

        meta_block = (
            task_meta.get("metadata") if isinstance(task_meta.get("metadata"), dict) else {}
        )
        full_task_name = str(
            task_meta.get("task_id")
            or meta_block.get("task_id")
            or (task_dir.name if task_dir is not None else "unknown_task")
        ).strip()

        if task_dir is not None:
            task_path = task_dir.resolve()
            source_name = task_path.parent.name
        else:
            task_path = Path("tasks") / full_task_name
            source_name = "tasks"

        agent_cfg = _build_agent_config_from_meta(agent_meta, job_yaml_cfg)
        trial_cfg = TrialConfig(
            task=TaskConfig(path=task_path, source=source_name),
            trial_name=(trial_name or ""),
            trials_dir=job_dir,
            agent=agent_cfg,
            job_id=job_id,
        )

        trial_dir = job_dir / trial_cfg.trial_name
        tp = TrialPaths(trial_dir)
        tp.mkdir()

        # Copy agent outputs into Harbor's <trial_dir>/agent/ and <trial_dir>/artifacts/.
        for fname in (
            "opencode.txt",
            "mcp_sidecar.log",
            "instruction.md",
            "task_meta.json",
            "agent_meta.json",
        ):
            src = agent_stage / fname
            if src.is_file():
                shutil.copy2(src, tp.agent_dir / fname)

        oc_db_src = agent_stage / "opencode" / "xdg-data" / "opencode"
        if oc_db_src.is_dir():
            oc_db_dst = tp.agent_dir / "opencode" / "xdg-data" / "opencode"
            oc_db_dst.mkdir(parents=True, exist_ok=True)
            for db_file in sorted(oc_db_src.glob("opencode.db*")):
                if db_file.is_file():
                    shutil.copy2(db_file, oc_db_dst / db_file.name)

        ws_logs_src = agent_stage / "workspace_logs"
        if ws_logs_src.is_dir():
            shutil.copytree(ws_logs_src, tp.artifacts_dir / "workspace_logs", dirs_exist_ok=True)

        # Copy verifier outputs into Harbor's <trial_dir>/verifier/.
        if verifier_tar is not None:
            for fname in (
                "reward.json",
                "metrics.json",
                "test-stdout.txt",
                "test-stderr.txt",
                "verifier_meta.json",
            ):
                src = verifier_stage / fname
                if src.is_file():
                    shutil.copy2(src, tp.verifier_dir / fname)

        # Convert opencode.txt JSONL -> ATIF agent/trajectory.json using Harbor's OpenCode converter.
        full_model_name = str(agent_meta.get("model_name") or agent_cfg.model_name or DEFAULT_MODEL)
        agent_version = str(agent_meta.get("agent_version") or DEFAULT_OPENCODE_VERSION)
        rendered_instruction = (
            (tp.agent_dir / "instruction.md").read_text(encoding="utf-8", errors="replace")
            if (tp.agent_dir / "instruction.md").is_file()
            else None
        )

        oc = OpenCode(
            logs_dir=tp.agent_dir,
            model_name=full_model_name,
            version=agent_version,
            skip_model_parsing=True,
        )
        oc._instruction = rendered_instruction
        events = oc._parse_stdout()
        trajectory = oc._convert_events_to_trajectory(events)

        agent_context = AgentContext()
        traj_path = tp.agent_dir / "trajectory.json"
        if trajectory is not None:
            _atomic_write_text(traj_path, format_trajectory_json(trajectory.to_json_dict()))
            if trajectory.final_metrics is not None:
                fm = trajectory.final_metrics
                agent_context.cost_usd = fm.total_cost_usd
                agent_context.n_input_tokens = fm.total_prompt_tokens or 0
                agent_context.n_output_tokens = fm.total_completion_tokens or 0
                agent_context.n_cache_tokens = fm.total_cached_tokens or 0
            with contextlib.suppress(Exception):
                mu = load_model_usage_from_trajectory(traj_path)
                if mu:
                    agent_context.model_usage = mu

        # Build VerifierResult from reward.json.
        reward_dict = _read_json_dict(tp.reward_json_path)
        verifier_result: VerifierResult | None = None
        if reward_dict is not None:
            clean_rewards: dict[str, float | int] = {}
            for k, v in reward_dict.items():
                if isinstance(v, bool):
                    clean_rewards[str(k)] = int(v)
                elif isinstance(v, (int, float)):
                    clean_rewards[str(k)] = v
            if clean_rewards:
                verifier_result = VerifierResult(rewards=clean_rewards)

        provider_name, bare_model_name = _split_provider_and_model(full_model_name)
        agent_info = AgentInfo(
            name="opencode",
            version=agent_version,
            model_info=ModelInfo(name=bare_model_name, provider=provider_name),
        )

        opencode_txt_path = tp.agent_dir / "opencode.txt"
        exception_info = _build_exception_info(
            agent_meta,
            verifier_meta,
            opencode_txt_path if opencode_txt_path.is_file() else None,
        )
        if exception_info is not None:
            _atomic_write_text(tp.exception_message_path, exception_info.exception_traceback)

        now = _utc_now()
        ag_start = _parse_iso_dt(agent_meta.get("started_at")) or now
        ag_end = _parse_iso_dt(agent_meta.get("finished_at")) or ag_start
        ag_setup_start = _parse_iso_dt(agent_meta.get("agent_setup_started_at")) or ag_start
        ag_setup_end = _parse_iso_dt(agent_meta.get("agent_setup_finished_at")) or ag_setup_start
        ag_exec_start = _parse_iso_dt(agent_meta.get("agent_execution_started_at")) or ag_setup_end
        ag_exec_end = _parse_iso_dt(agent_meta.get("agent_execution_finished_at")) or ag_end

        ver_timing: TimingInfo | None = None
        trial_finished = ag_end
        if isinstance(verifier_meta, dict):
            v_start = _parse_iso_dt(verifier_meta.get("started_at"))
            v_end = _parse_iso_dt(verifier_meta.get("finished_at"))
            if v_start is not None or v_end is not None:
                ver_timing = TimingInfo(started_at=v_start, finished_at=v_end)
            if v_end is not None and v_end > trial_finished:
                trial_finished = v_end

        task_checksum = _compute_task_checksum(task_dir, task_meta, rendered_instruction)

        trial_result = TrialResult(
            task_name=full_task_name,
            trial_name=trial_cfg.trial_name,
            trial_uri=trial_dir.resolve().as_uri(),
            task_id=LocalTaskId(path=task_path),
            source=source_name,
            task_checksum=task_checksum,
            config=trial_cfg,
            agent_info=agent_info,
            agent_result=agent_context if not agent_context.is_empty() else None,
            verifier_result=verifier_result,
            verifier_environment_mode=VerifierEnvironmentMode.SEPARATE,
            exception_info=exception_info,
            started_at=ag_start,
            finished_at=trial_finished,
            agent_setup=TimingInfo(started_at=ag_setup_start, finished_at=ag_setup_end),
            agent_execution=TimingInfo(started_at=ag_exec_start, finished_at=ag_exec_end),
            verifier=ver_timing,
        )

        # Round-trip validate before persisting.
        trial_cfg_json = trial_cfg.model_dump_json(indent=2) + "\n"
        TrialConfig.model_validate_json(trial_cfg_json)
        _atomic_write_text(tp.config_path, trial_cfg_json)

        trial_res_json = trial_result.model_dump_json(indent=2) + "\n"
        TrialResult.model_validate_json(trial_res_json)
        _atomic_write_text(tp.result_path, trial_res_json)

        # Regenerate job-level config.json and result.json across all trials in job_dir.
        all_trials = _collect_existing_trial_results(job_dir)
        if job_yaml_cfg is not None:
            final_job_cfg = job_yaml_cfg
        else:
            seen_agents: list[AgentConfig] = []
            seen_agent_keys: set[str] = set()
            seen_tasks: list[TaskConfig] = []
            seen_task_keys: set[str] = set()
            for tr in all_trials:
                akey = tr.config.agent.concurrency_key
                if akey not in seen_agent_keys:
                    seen_agent_keys.add(akey)
                    seen_agents.append(tr.config.agent)
                tkey = str(tr.config.task.path or tr.config.task.name or tr.task_name)
                if tkey not in seen_task_keys:
                    seen_task_keys.add(tkey)
                    seen_tasks.append(tr.config.task)
            final_job_cfg = JobConfig(
                job_name=job_dir.name,
                jobs_dir=job_dir.parent.resolve(),
                agents=seen_agents or [agent_cfg],
                tasks=seen_tasks,
            )

        job_stats = JobStats.from_trial_results(
            all_trials,
            n_total_trials=len(all_trials),
        )
        starts = [tr.started_at for tr in all_trials if tr.started_at is not None]
        finishes = [tr.finished_at for tr in all_trials if tr.finished_at is not None]
        job_result = JobResult(
            id=job_id,
            started_at=min(starts) if starts else now,
            updated_at=now,
            finished_at=max(finishes) if finishes else now,
            n_total_trials=len(all_trials),
            stats=job_stats,
            trial_results=all_trials,
        )

        job_cfg_json = final_job_cfg.model_dump_json(indent=2) + "\n"
        JobConfig.model_validate_json(job_cfg_json)
        _atomic_write_text(job_dir / "config.json", job_cfg_json)

        job_res_json = job_result.model_dump_json(indent=2) + "\n"
        JobResult.model_validate_json(job_res_json)
        _atomic_write_text(job_dir / "result.json", job_res_json)

        return {
            "job_dir": str(job_dir),
            "trial_dir": str(trial_dir),
            "trial_name": trial_cfg.trial_name,
            "task_name": full_task_name,
            "n_total_trials": len(all_trials),
            "trajectory_written": traj_path.is_file(),
            "reward": verifier_result.rewards if verifier_result else None,
            "exception_type": exception_info.exception_type if exception_info else None,
        }
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack tasks, render HTCondor submit files, and import CHTC EP trials into Harbor."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Pack compiled Harbor task into agent + tests tarballs.")
    p_pack.add_argument("compiled_task_dir", type=Path)
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument(
        "--exclude-data",
        action="store_true",
        help="Exclude environment/data/ from task_bundle.tar.gz (when staging large MS on OSDF).",
    )

    p_build = sub.add_parser("render-build-sub", help="Render the container build job.")
    p_build.add_argument("--pack", type=str, required=True)
    p_build.add_argument("--out", type=Path, default=None)

    p_agent = sub.add_parser("render-agent-sub", help="Render HTCondor Job 1 (Agent) submit file.")
    p_agent.add_argument("--out", type=Path, default=None)
    p_agent.add_argument(
        "--container-image",
        type=str,
        default=None,
    )
    p_agent.add_argument("--task-dir", type=Path, default=None, help="Compiled task directory.")
    p_agent.add_argument("--model", type=str, default=None, help="Model from the model files.")
    p_agent.add_argument("--base-url", type=str, default=None)
    p_agent.add_argument("--api-key-env", type=str, default=None)
    p_agent.add_argument("--api-format", type=str, default=None)
    p_agent.add_argument("--key-file", type=str, default=None, help="Default: <provider>.key.")
    p_agent.add_argument("--no-key-file", action="store_true")
    p_agent.add_argument("--task-tar", type=str, default="task_bundle.tar.gz")
    p_agent.add_argument("--data-osdf-url", type=str, default=None)
    p_agent.add_argument("--handoff-osdf-url", type=str, default=None)
    p_agent.add_argument("--cpus", type=int, default=None)
    p_agent.add_argument("--memory", type=str, default=None)
    p_agent.add_argument("--disk", type=str, default="10 GB")
    p_agent.add_argument("--timeout-sec", type=float, default=None)
    p_agent.add_argument("--variant", type=str, default=None)
    p_agent.add_argument("--context-window", type=int, default=None)
    p_agent.add_argument("--max-output-tokens", type=int, default=None)
    p_agent.add_argument("--runs", type=int, default=1, help="Copies of this run in one job file.")
    p_agent.add_argument("--smoke", action="store_true")

    p_ver = sub.add_parser(
        "render-verifier-sub", help="Render HTCondor Job 2 (Verifier) submit file."
    )
    p_ver.add_argument("--out", type=Path, default=None)
    p_ver.add_argument(
        "--container-image",
        type=str,
        default=None,
    )
    p_ver.add_argument("--task-dir", type=Path, default=None, help="Compiled task directory.")
    p_ver.add_argument("--handoff-osdf-url", type=str, required=True)
    p_ver.add_argument("--tests-tar", type=str, default="tests_bundle.tar.gz")
    p_ver.add_argument("--no-tests-tar", action="store_true")
    p_ver.add_argument("--cpus", type=int, default=None)
    p_ver.add_argument("--memory", type=str, default=None)
    p_ver.add_argument("--disk", type=str, default="10 GB")
    p_ver.add_argument("--timeout-sec", type=float, default=None)
    p_ver.add_argument("--smoke", action="store_true")

    p_imp = sub.add_parser("import", help="Import EP agent + verifier tarballs into Harbor layout.")
    p_imp.add_argument("--agent-tar", type=Path, required=True)
    p_imp.add_argument("--verifier-tar", type=Path, default=None)
    p_imp.add_argument("--job-dir", type=Path, required=True)
    p_imp.add_argument("--job-config-yaml", type=Path, default=None)
    p_imp.add_argument("--task-dir", type=Path, default=None)
    p_imp.add_argument("--trial-name", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "pack":
        summary = pack_task(
            args.compiled_task_dir,
            args.out_dir,
            exclude_data=bool(args.exclude_data),
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "render-build-sub":
        print(render_build_sub(args.pack, args.out), end="")
        return 0

    if args.command == "render-agent-sub":
        if args.smoke:
            if not args.container_image:
                raise ValueError("--smoke needs --container-image")
            task: dict[str, Any] = {}
            model: dict[str, Any] = {}
            image = args.container_image
        else:
            if args.task_dir is None or args.model is None:
                raise ValueError("--task-dir and --model are required unless --smoke")
            task = read_task_settings(args.task_dir)
            model = read_model_settings(args.model)
            image = args.container_image or default_container_image(agent_image_name(task))
            check_agent_image(image, task)
        text = render_agent_sub(
            container_image=image,
            model=model.get("model", DEFAULT_MODEL),
            base_url=args.base_url or model.get("base_url", DEFAULT_BASE_URL),
            api_key_env=args.api_key_env or model.get("api_key_env", DEFAULT_API_KEY_ENV),
            api_format=args.api_format or model.get("api_format", DEFAULT_API_FORMAT),
            key_file=None
            if args.no_key_file or args.smoke
            else args.key_file or key_file_name(args.api_key_env or model["api_key_env"]),
            task_tar=args.task_tar,
            data_osdf_url=args.data_osdf_url,
            handoff_osdf_url=args.handoff_osdf_url,
            cpus=args.cpus or task.get("agent_cpus", 4),
            memory=args.memory or task.get("agent_memory", "12 GB"),
            disk=args.disk,
            timeout_sec=args.timeout_sec or task.get("agent_timeout_sec"),
            variant=args.variant,
            context_window=args.context_window or model.get("context_window"),
            max_output_tokens=args.max_output_tokens or model.get("max_output_tokens"),
            runs=args.runs,
            smoke=bool(args.smoke),
            out_path=args.out,
        )
        if args.out is None:
            print(text, end="")
        else:
            print(json.dumps({"rendered": str(args.out.resolve())}, indent=2))
        return 0

    if args.command == "render-verifier-sub":
        if args.task_dir is None and not args.smoke:
            raise ValueError("--task-dir is required unless --smoke")
        task = {} if args.smoke else read_task_settings(args.task_dir)
        text = render_verifier_sub(
            container_image=args.container_image or default_container_image(verifier_image_name()),
            handoff_osdf_url=args.handoff_osdf_url,
            tests_tar=None if args.no_tests_tar else args.tests_tar,
            cpus=args.cpus or task.get("verifier_cpus", 4),
            memory=args.memory or task.get("verifier_memory", "12 GB"),
            disk=args.disk,
            timeout_sec=args.timeout_sec or task.get("verifier_timeout_sec"),
            smoke=bool(args.smoke),
            out_path=args.out,
        )
        if args.out is None:
            print(text, end="")
        else:
            print(json.dumps({"rendered": str(args.out.resolve())}, indent=2))
        return 0

    if args.command == "import":
        summary = import_trial(
            agent_tar=args.agent_tar,
            verifier_tar=args.verifier_tar,
            job_dir=args.job_dir,
            job_config_yaml=args.job_config_yaml,
            task_dir=args.task_dir,
            trial_name=args.trial_name,
        )
        print(json.dumps(summary, indent=2))
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
