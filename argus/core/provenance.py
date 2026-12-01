"""Local, JSON-safe run provenance; collecting it never calls a model or network.

Model identity distinguishes client configuration from an observed response.
Missing metadata stays missing: it is not evidence of zero API use, a clean Git
checkout, or a fixed random seed. Configurations are redacted before hashing.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any
from urllib.parse import urlsplit, urlunsplit


MANIFEST_VERSION = "argus-run-manifest-v1"
REDACTED = "[REDACTED]"
_PACKAGES = ("pydantic", "PyYAML", "numpy", "pandas", "networkx", "biopython",
             "rdkit", "scipy", "scikit-learn", "openai", "anthropic", "pytest",
             "pytest-asyncio")
_PROMPT_FILES = ("core/agent.py", "core/comparison.py", "core/context_policy.py",
                 "agents/schema_agent.py", "agents/evidence_agent.py",
                 "agents/verification_agent.py", "agents/risk_agent.py")


def _sensitive_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return (any(word in normalized for word in ("apikey", "password", "secret", "credential"))
            or normalized in {"token", "auth", "authorization", "authentication", "bearer",
                              "privatekey", "accesskey", "sessionkey", "cookie", "cookies"}
            or normalized.endswith(("accesstoken", "refreshtoken", "authtoken", "bearertoken")))


def _known_secrets(value: Any, sensitive: bool = False, seen: set[int] | None = None) -> set[str]:
    seen = set() if seen is None else seen
    if isinstance(value, str):
        return {value} if sensitive and value else set()
    if not isinstance(value, (Mapping, list, tuple, set)) or id(value) in seen:
        return set()
    seen.add(id(value))
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            found.update(_known_secrets(child, sensitive or _sensitive_key(str(key)), seen))
    else:
        for child in value:
            found.update(_known_secrets(child, sensitive, seen))
    seen.remove(id(value))
    return found


def _safe_string(value: str, secrets: set[str]) -> str:
    # URL userinfo, query strings and fragments can all carry credentials. Omit
    # them in every URL, including values outside the usual base_url key.
    if "://" in value:
        try:
            url = urlsplit(value)
            if url.scheme and url.netloc:
                value = urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
        except ValueError:
            return "[INVALID_URL_REDACTED]"
    for secret in sorted(secrets, key=len, reverse=True):
        if value == secret:
            return REDACTED
        if len(secret) >= 4:
            value = value.replace(secret, REDACTED)
    return value


def safe_configuration(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy configuration as plain JSON, omitting credential values recursively.

    Also scrub known credential values reused in other strings. Unknown objects
    are represented by type only, never repr(), and cycles cannot leak contents.
    No environment variables, client internals, or local credential files are read.
    """
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    secrets = _known_secrets(config)

    def clean(value: Any, ancestors: set[int]) -> Any:
        if isinstance(value, str):
            return _safe_string(value, secrets)
        if value is None or type(value) in {bool, int}:
            return value
        if type(value) is float:
            return value if math.isfinite(value) else None
        if isinstance(value, Path):
            return _safe_string(str(value), secrets)
        if isinstance(value, (Mapping, list, tuple, set)):
            if id(value) in ancestors:
                return "[CYCLE]"
            ancestors = ancestors | {id(value)}
            if isinstance(value, Mapping):
                return {_safe_string(str(k), secrets): REDACTED if _sensitive_key(str(k)) else clean(v, ancestors)
                        for k, v in value.items()}
            result = [clean(v, ancestors) for v in value]
            return sorted(result, key=lambda v: json.dumps(v, sort_keys=True)) if isinstance(value, set) else result
        return f"[UNSUPPORTED:{type(value).__name__}]"

    return clean(config, set())


def describe_llm(llm_client: Any = None, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Describe effective client identity without creating a client or invoking it.

    An unknown injected client stays ``injected`` even when config names a real
    provider. ``actual_model_source`` distinguishes observed from configured model.
    Client call counts are cumulative, not automatically attributable to this run.
    """
    raw_config = dict(config or {})
    llm_config = raw_config.get("llm", {})
    llm_config = llm_config if isinstance(llm_config, Mapping) else {}
    models = llm_config.get("models", {})
    configured_model = llm_config.get("model") or (models.get("reasoning") if isinstance(models, Mapping) else None)
    info = {"configured_provider": llm_config.get("provider"),
            "configured_model": configured_model,
            "effective_provider": "disabled", "client_kind": "disabled",
            "client_class": None, "actual_model": None, "actual_model_source": "disabled",
            "call_count": 0, "call_count_scope": "no_client", "call_count_reason": "No LLM client is attached."}
    if llm_client is not None:
        cls = type(llm_client)
        provider = "injected"
        known = {"MockClient": "mock", "AnthropicClient": "anthropic",
                 "OpenAIClient": "openai", "DeepSeekClient": "deepseek"}
        for base in cls.__mro__:
            if base.__module__ == "argus.llm.client" and base.__name__ in known:
                provider = known[base.__name__]
                break
        info.update(effective_provider=provider, client_kind="mock" if provider == "mock" else ("provider" if provider != "injected" else "injected"),
                    client_class=f"{cls.__module__}.{cls.__name__}", call_count=None,
                    call_count_scope="client_cumulative", call_count_reason="Client does not expose a call counter.")
        # Only inspect public identity/counter attributes; never the SDK client,
        # request histories, credentials, response contents, or environment.
        last_model = getattr(llm_client, "last_model", None)
        model = getattr(llm_client, "model", None)
        info["actual_model"] = last_model if isinstance(last_model, str) and last_model else (model if isinstance(model, str) else None)
        info["actual_model_source"] = "last_response" if isinstance(last_model, str) and last_model else ("client_configuration" if isinstance(model, str) else "unavailable")
        for attr in ("call_count", "total_calls", "model_calls", "calls"):
            value = getattr(llm_client, attr, None)
            count = len(value) if isinstance(value, (list, tuple)) else value
            if type(count) is int and count >= 0:
                info.update(call_count=count, call_count_reason=None, call_count_attribute=attr)
                break
    # Reuse the same sanitizer so a secret copied into a model name is scrubbed.
    return safe_configuration({"configuration": raw_config, "description": info})["description"]


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_descriptor(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    result = {"path": str(source), "sha256": None, "size_bytes": None, "status": "unavailable"}
    try:
        if not source.is_file():
            result["reason"] = "not_a_file_or_missing"
            return result
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result.update(sha256=digest.hexdigest(), size_bytes=source.stat().st_size, status="ok")
    except OSError as exc:
        result["reason"] = type(exc).__name__
    return result


def _git_state(project_root: Path) -> dict[str, Any]:
    # Only the implementation checkout and its immediate project container are
    # candidates. Do not accidentally attribute an unrelated ancestor repository.
    root = next((p for p in (project_root, project_root.parent) if (p / ".git").exists()), None)
    result = {"commit": None, "dirty": None, "status": "unavailable", "reason": None}
    if root is None:
        result["reason"] = "No .git directory or worktree marker in the project checkout."
        return result
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True, timeout=5, check=False, env=env)
        if head.returncode or not re.fullmatch(r"[0-9a-fA-F]{40,64}", head.stdout.strip()):
            result["reason"] = "Git HEAD is unavailable."
            return result
        result["commit"] = head.stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
                                capture_output=True, text=True, timeout=5, check=False, env=env)
        if status.returncode:
            result["reason"] = "Git worktree status is unavailable."
        else:
            result.update(dirty=bool(status.stdout), status="ok")
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["reason"] = type(exc).__name__
    return result


def collect_run_manifest(dataset_path: str | Path, config: Mapping[str, Any] | None,
                         llm_client: Any = None, runtime_mode: str = "legacy_pipeline",
                         artifacts: Mapping[str, str | Path] | None = None,
                         seed: int | None = None, output_path: str | Path | None = None) -> dict[str, Any]:
    """Return a provenance snapshot without writing files or altering runtime state.

    Source hashes cover the live Argus Python package and CLI, excluding frozen
    outputs, other projects, symlinked sources and on-disk credential configs.
    Config SHA256 identifies the *redacted effective config*, not credential values.
    ``seed=None`` means no seed was supplied to this collector; nothing is inferred.
    """
    if seed is not None and type(seed) is not int:
        raise TypeError("seed must be an integer or None")
    project_root = Path(__file__).resolve().parents[2]
    package_root = project_root / "argus"
    source_hashes = {}
    for path in sorted(package_root.rglob("*.py")):
        if path.is_symlink() or not path.resolve().is_relative_to(package_root):
            continue
        file_info = _file_descriptor(path)
        source_hashes[path.relative_to(project_root).as_posix()] = file_info["sha256"]
    cli = project_root / "run_audit.py"
    if cli.is_file() and not cli.is_symlink():
        source_hashes["run_audit.py"] = _file_descriptor(cli)["sha256"]
    prompt_hashes = {path: source_hashes.get(f"argus/{path}") for path in _PROMPT_FILES}
    safe_config = safe_configuration(config)
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {
        "schema_version": MANIFEST_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_mode": runtime_mode,
        "llm": describe_llm(llm_client, config),
        "prompt": {"version": "source_snapshot_v1", "source_hashes": prompt_hashes,
                   "sha256": _json_hash(prompt_hashes),
                   "version_scope": "Hash of current prompt-bearing source files; no manually assigned scientific prompt version is inferred."},
        "dataset": _file_descriptor(dataset_path),
        "artifacts": {str(name): _file_descriptor(path) for name, path in (artifacts or {}).items()},
        "source_hashes": source_hashes,
        "config": safe_config, "config_sha256": _json_hash(safe_config),
        "config_hash_scope": "redacted_effective_configuration",
        "environment": {"python_version": platform.python_version(), "python_implementation": platform.python_implementation(),
                        "executable": sys.executable, "platform": platform.platform(),
                        "machine": platform.machine(), "package_versions": versions,
                        "package_version_scope": "installed distribution metadata; not a dependency lockfile or runtime import check"},
        "git": _git_state(project_root),
        "random_seed": seed,
        "random_seed_reason": "No seed supplied; runtime randomness was not inferred or changed." if seed is None else "Caller-supplied seed; collector does not set random generators.",
        "output_path": str(Path(output_path).expanduser().resolve()) if output_path is not None else None,
    }
    # Redact reused known credentials in any descriptive string as well.
    return safe_configuration({"configuration": dict(config or {}), "manifest": manifest})["manifest"]
