"""Content-addressed materialization for SecondBrain-managed skills.

This module deliberately owns packaging and execution-state assessment only.
Substantive workflow text remains in the canonical source tree named by a
manifest component.  The artifact lock records the exact component hashes,
manifest identity, dependency snapshot, and the last successful verification
instant used for offline policy decisions.

The implementation is content-addressed, not signature-based.  A future
signature can be added over the deterministic lock payload without changing the
state machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform as host_platform
import re
import shutil
import tempfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA_VERSION = "secondbrain-skill/v1"
LOCK_VERSION = 1
REGISTRY_VERSION = "secondbrain-skill-registry/v1"
STATE_VERSION = "secondbrain-materialization-state/v1"
RECEIPT_VERSION = "secondbrain-execution-receipt/v1"
MATERIALIZER_VERSION = "1.1.0"
CURRENT = "CURRENT"
OFFLINE_VALID = "OFFLINE-VALID"
UNVERIFIABLE = "UNVERIFIABLE"
REVOKED = "REVOKED"
STATES = frozenset({CURRENT, OFFLINE_VALID, UNVERIFIABLE, REVOKED})
OFFLINE_POLICIES = frozenset({"refuse", "attorney-ack", "allow"})
ACTIVE_STATUSES = frozenset({"active"})
KNOWN_STATUSES = frozenset({"active", "proposed", "revoked", "superseded"})
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_DEP_RE = re.compile(r"^\s*(>=|<=|==|>|<)?\s*(v?\d+(?:\.\d+)*(?:[-+][0-9A-Za-z.-]+)?)\s*$")


class MaterializerError(ValueError):
    """A manifest, artifact, registry, or dependency is invalid."""


@dataclass(frozen=True)
class StateAssessment:
    state: str
    execution_allowed: bool
    policy: str | None
    reasons: tuple[str, ...]
    skill: str | None = None
    version: str | None = None
    receipt_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "execution_allowed": self.execution_allowed,
            "offline_policy": self.policy,
            "skill": self.skill,
            "version": self.version,
            "receipt_path": self.receipt_path,
            "reasons": list(self.reasons),
        }


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_component_bytes(data: bytes) -> bytes:
    """Normalize text line endings while preserving all other UTF-8 content."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MaterializerError(f"component is not valid UTF-8: {exc}") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def _normalize_manifest_for_hash(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return manifest metadata independent of machine-specific source roots."""
    result = json.loads(json.dumps(dict(data), ensure_ascii=False))
    result.pop("content_sha256", None)
    result.pop("_manifest_path", None)
    result.pop("_manifest_dir", None)
    source = result.get("source")
    if isinstance(source, dict):
        source.pop("root", None)
    return result


def parse_duration(value: Any) -> int:
    """Parse seconds or a compact duration such as ``24h`` or ``7d``."""
    if isinstance(value, bool):
        raise MaterializerError("max_staleness must be a duration, not a boolean")
    if isinstance(value, (int, float)):
        seconds = int(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        match = re.fullmatch(r"(\d+)\s*([smhdw]?)", text)
        if not match:
            raise MaterializerError(f"invalid duration {value!r}; use seconds or e.g. 24h")
        amount = int(match.group(1))
        multiplier = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[match.group(2)]
        seconds = amount * multiplier
    else:
        raise MaterializerError(f"invalid duration {value!r}")
    if seconds <= 0:
        raise MaterializerError("max_staleness must be positive")
    return seconds


def _parse_iso(value: str, field: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise MaterializerError(f"{field} must be ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class McpUnavailable(MaterializerError):
    """The configured MCP endpoint could not be contacted."""


def _mcp_post(
    url: str,
    payload: Mapping[str, Any],
    *,
    session_id: str | None = None,
    timeout: float = 10.0,
) -> tuple[dict[str, Any], str | None]:
    """Perform one read-only JSON-RPC request against a streamable MCP URL."""
    body = _canonical_json(payload)
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            **({"Mcp-Session-Id": session_id} if session_id else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
            returned_session = response.headers.get("Mcp-Session-Id") or session_id
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise McpUnavailable(f"MCP endpoint unavailable: {url}: {exc}") from exc
    messages: list[dict[str, Any]] = []
    for line in response_body.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MaterializerError(f"MCP returned invalid JSON event: {exc}") from exc
        if isinstance(message, dict):
            messages.append(message)
    if not messages:
        try:
            message = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise MaterializerError(f"MCP returned no JSON-RPC message: {exc}") from exc
        if isinstance(message, dict):
            messages.append(message)
    if not messages:
        raise MaterializerError("MCP returned an empty JSON-RPC response")
    message = messages[-1]
    if "error" in message:
        raise MaterializerError(f"MCP JSON-RPC error: {message['error']}")
    result = message.get("result")
    if not isinstance(result, dict):
        raise MaterializerError("MCP JSON-RPC response has no result object")
    return result, returned_session


def _mcp_tool_result(result: Mapping[str, Any]) -> Any:
    """Decode the structured or text result returned by an MCP tool call."""
    structured = result.get("structuredContent")
    if structured is not None:
        return structured
    content = result.get("content")
    if not isinstance(content, list):
        return result
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "text":
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            parsed_yaml = yaml.safe_load(text)
            return parsed_yaml
    return result


def _mcp_call(url: str, tool_name: str, arguments: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    initialize, session_id = _mcp_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "hermes-skill-materializer", "version": MATERIALIZER_VERSION},
            },
        },
    )
    server_info = initialize.get("serverInfo")
    if not isinstance(server_info, dict):
        server_info = {}
    result, _ = _mcp_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": dict(arguments)},
        },
        session_id=session_id,
    )
    return _mcp_tool_result(result), server_info


def _check_registry_components_via_mcp(
    url: str,
    registry: Mapping[str, Any],
    registry_path: str | Path,
) -> dict[str, Any]:
    """Check registry-referenced canonical component bytes through MCP.

    The SecondBrain MCP intentionally exposes Markdown notes, not generated YAML
    registries.  The registry remains the generated local authority; this check
    proves that its referenced canonical Markdown still produces the same entry.
    """
    mismatches: list[str] = []
    registry_file = Path(registry_path).expanduser().resolve()
    for skill_name, entry in sorted((registry.get("skills") or {}).items()):
        if not isinstance(entry, dict):
            mismatches.append(f"registry entry is invalid: {skill_name}")
            continue
        manifest_ref = entry.get("manifest")
        if not isinstance(manifest_ref, str):
            mismatches.append(f"registry manifest is missing: {skill_name}")
            continue
        manifest = load_manifest(registry_file.parent / manifest_ref)
        records: dict[str, dict[str, Any]] = {}
        for key, relative, _source_path in _component_specs(manifest):
            result, _ = _mcp_call(url, "fetch", {"id": relative})
            if not isinstance(result, dict) or result.get("error"):
                mismatches.append(f"canonical component fetch failed: {skill_name}/{key}")
                continue
            text = result.get("text")
            if not isinstance(text, str):
                mismatches.append(f"canonical component has no text: {skill_name}/{key}")
                continue
            normalized = normalize_component_bytes(text.encode("utf-8"))
            artifact_path = f"components/{key}{Path(relative).suffix or '.bin'}"
            records[key] = {
                "source_path": relative,
                "artifact_path": artifact_path,
                "sha256": _sha256_bytes(normalized),
                "size": len(normalized),
            }
        if len(records) != len(manifest["components"]):
            continue
        aggregate = _aggregate_hash(manifest, records)
        if aggregate != entry.get("aggregate_sha256"):
            mismatches.append(f"canonical component hash differs from registry: {skill_name}")
    return {
        "canonical_registry_consistency": "mismatch" if mismatches else "match",
        "canonical_registry_mismatches": mismatches,
    }


def fetch_registry_via_mcp(
    url: str,
    *,
    registry_id: str = "50 Systems/Skills/_registry.yaml",
    fallback_registry_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch or validate the generated registry through the real MCP boundary."""
    try:
        result, server_info = _mcp_call(url, "fetch", {"id": registry_id})
        if isinstance(result, dict) and isinstance(result.get("text"), str):
            result = yaml.safe_load(result["text"])
        if not isinstance(result, dict) or result.get("error"):
            raise MaterializerError(f"MCP registry fetch failed: {result.get('error', result) if isinstance(result, dict) else result}")
        _validate_registry(result)
        return result, {"transport": "mcp", "server": server_info.get("name"), "version": server_info.get("version")}
    except MaterializerError:
        if fallback_registry_path is None:
            raise
        registry = _load_registry(fallback_registry_path)
        consistency = _check_registry_components_via_mcp(url, registry, fallback_registry_path)
        return registry, {
            "transport": "filesystem+canonical-mcp",
            "server": "secondbrain",
            **consistency,
        }


def fetch_governance_via_mcp(url: str) -> dict[str, Any]:
    """Observe governance metadata without retaining policy or client content."""
    result, server_info = _mcp_call(url, "get_vault_policy", {})
    if not isinstance(result, dict) or result.get("valid") is not True:
        raise MaterializerError("MCP governance bundle is missing or invalid")
    policies = result.get("policies")
    if not isinstance(policies, dict) or not policies:
        raise MaterializerError("MCP governance bundle has no policies")
    digest_material: dict[str, Any] = {}
    for key, policy in sorted(policies.items()):
        if not isinstance(policy, dict) or policy.get("valid") is not True:
            raise MaterializerError(f"MCP governance policy is invalid: {key}")
        digest_material[key] = {
            "path": policy.get("path"),
            "sha256": policy.get("sha256"),
            "size": policy.get("size"),
            "valid": policy.get("valid"),
        }
    return {
        "digest": _sha256_bytes(_canonical_json(digest_material)),
        "version": f"{server_info.get('name', 'secondbrain-mcp')}/{server_info.get('version', 'unknown')}",
        "observed_at": _now_iso(),
        "source": "secondbrain-mcp",
    }


def _version_tuple(value: str) -> tuple[int, ...]:
    value = value.lstrip("v")
    numeric = value.split("-", 1)[0].split("+", 1)[0]
    return tuple(int(part) for part in numeric.split("."))


def satisfies_version(available: str, requirement: str) -> bool:
    """Evaluate the intentionally small dependency requirement grammar."""
    match = _DEP_RE.match(str(requirement))
    if not match:
        raise MaterializerError(f"unsupported dependency requirement {requirement!r}")
    operator = match.group(1) or "=="
    required = match.group(2)
    lhs = _version_tuple(str(available))
    rhs = _version_tuple(required)
    if operator == ">=":
        return lhs >= rhs
    if operator == "<=":
        return lhs <= rhs
    if operator == ">":
        return lhs > rhs
    if operator == "<":
        return lhs < rhs
    return lhs == rhs


def _validate_dependencies(requires: Mapping[str, Any], available: Mapping[str, str]) -> list[str]:
    reasons: list[str] = []
    for name, requirement in sorted(requires.items()):
        if name not in available:
            reasons.append(f"missing dependency {name} (requires {requirement})")
            continue
        try:
            ok = satisfies_version(str(available[name]), str(requirement))
        except MaterializerError as exc:
            reasons.append(str(exc))
            continue
        if not ok:
            reasons.append(f"dependency mismatch: {name}={available[name]} does not satisfy {requirement}")
    return reasons


def _safe_relative(root: Path, relative: str, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise MaterializerError(f"{label} must be a non-empty relative path")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise MaterializerError(f"{label} escapes source root: {relative!r}") from exc
    return candidate


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate one manifest without reading component contents."""
    manifest_path = Path(path).expanduser().resolve()
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except OSError as exc:
        raise MaterializerError(f"cannot read manifest {manifest_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise MaterializerError(f"invalid YAML in manifest {manifest_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise MaterializerError("manifest must be a mapping")
    if data.get("schema") != SCHEMA_VERSION:
        raise MaterializerError(f"manifest schema must be {SCHEMA_VERSION!r}")
    name = data.get("name")
    version = data.get("version")
    status = data.get("status")
    if not isinstance(name, str) or not _KEY_RE.fullmatch(name):
        raise MaterializerError("manifest name must be a safe skill identifier")
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise MaterializerError("manifest version must be semantic version text")
    if status not in KNOWN_STATUSES:
        raise MaterializerError(f"unsupported manifest status {status!r}")
    updated = data.get("updated")
    if not isinstance(updated, str):
        raise MaterializerError("manifest updated is required")
    _parse_iso(updated, "updated")
    source = data.get("source")
    if not isinstance(source, dict):
        raise MaterializerError("manifest source mapping is required")
    source_root = source.get("root")
    if not isinstance(source_root, str) or not source_root.strip():
        raise MaterializerError("manifest source.root is required")
    components = data.get("components")
    if not isinstance(components, dict) or not components:
        raise MaterializerError("manifest components must be a non-empty mapping")
    for key, value in components.items():
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            raise MaterializerError(f"unsafe component key {key!r}")
        if isinstance(value, dict):
            component_path = value.get("path")
        else:
            component_path = value
        if not isinstance(component_path, str) or not component_path.strip():
            raise MaterializerError(f"component {key!r} must name a relative path")
    requires = data.get("requires") or {}
    if not isinstance(requires, dict):
        raise MaterializerError("manifest requires must be a mapping")
    execution = data.get("execution") or {}
    if not isinstance(execution, dict):
        raise MaterializerError("manifest execution must be a mapping")
    policy = execution.get("offline_policy")
    if policy not in OFFLINE_POLICIES:
        raise MaterializerError(f"execution.offline_policy must be one of {sorted(OFFLINE_POLICIES)}")
    risk_class = execution.get("risk_class")
    if not isinstance(risk_class, str) or not risk_class.strip():
        raise MaterializerError("execution.risk_class is required")
    max_staleness = execution.get("max_staleness")
    if policy != "refuse":
        parse_duration(max_staleness)
    if "content_sha256" in data:
        raise MaterializerError("content_sha256 is generated; remove it from the author manifest")
    data["_manifest_path"] = str(manifest_path)
    data["_manifest_dir"] = str(manifest_path.parent)
    return data


def _source_root(manifest: Mapping[str, Any]) -> Path:
    manifest_dir = Path(str(manifest["_manifest_dir"]))
    root_value = str(manifest["source"]["root"])
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = manifest_dir / root
    return root.resolve()


def _component_specs(manifest: Mapping[str, Any]) -> list[tuple[str, str, Path]]:
    root = _source_root(manifest)
    specs: list[tuple[str, str, Path]] = []
    for key, value in sorted(manifest["components"].items()):
        relative = value.get("path") if isinstance(value, dict) else value
        source_path = _safe_relative(root, relative, label=f"component {key}")
        specs.append((key, relative, source_path))
    return specs


def _component_records(manifest: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    records: dict[str, dict[str, Any]] = {}
    contents: dict[str, bytes] = {}
    for key, relative, source_path in _component_specs(manifest):
        if not source_path.is_file():
            raise MaterializerError(f"component {key!r} does not exist: {source_path}")
        try:
            normalized = normalize_component_bytes(source_path.read_bytes())
        except OSError as exc:
            raise MaterializerError(f"cannot read component {source_path}: {exc}") from exc
        artifact_name = f"components/{key}{source_path.suffix or '.bin'}"
        contents[artifact_name] = normalized
        records[key] = {
            "source_path": relative,
            "artifact_path": artifact_name,
            "sha256": _sha256_bytes(normalized),
            "size": len(normalized),
        }
    return records, contents


def _aggregate_hash(manifest: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]) -> str:
    payload = {
        "manifest": _normalize_manifest_for_hash(manifest),
        "components": records,
    }
    return _sha256_bytes(_canonical_json(payload))


def _parse_dependency_args(values: list[str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in values or []:
        if "=" not in raw:
            raise MaterializerError(f"dependency must be NAME=VERSION: {raw!r}")
        name, version = raw.split("=", 1)
        if not _KEY_RE.fullmatch(name) or not version.strip():
            raise MaterializerError(f"invalid dependency {raw!r}")
        result[name] = version.strip()
    return result


def _write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    text = yaml.safe_dump(dict(value), allow_unicode=True, sort_keys=True, default_flow_style=False)
    _write_bytes(path, text.encode("utf-8"))


def _state_key(lock: Mapping[str, Any]) -> str:
    return f"{lock.get('name')}@{lock.get('version')}"


def _load_state(path: str | Path) -> dict[str, Any]:
    state_path = Path(path).expanduser().resolve()
    if not state_path.exists():
        return {"schema": STATE_VERSION, "artifacts": {}}
    try:
        value = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaterializerError(f"cannot read state {state_path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != STATE_VERSION:
        raise MaterializerError(f"state must use schema {STATE_VERSION!r}")
    if not isinstance(value.get("artifacts"), dict):
        raise MaterializerError("state artifacts must be a mapping")
    return value


def _save_state(path: str | Path, state: Mapping[str, Any]) -> None:
    state_path = Path(path).expanduser().resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _write_bytes(state_path, _canonical_json(state) + b"\n")


def _record_materialization(
    state_path: str | Path,
    lock: Mapping[str, Any],
    *,
    profile: str,
    adapter: str,
    platform_name: str,
    source_health: Mapping[str, Any],
) -> None:
    state = _load_state(state_path)
    artifacts = state.setdefault("artifacts", {})
    artifacts[_state_key(lock)] = {
        "skill_id": lock.get("name"),
        "release_version": lock.get("version"),
        "aggregate_sha256": lock.get("aggregate_sha256"),
        "materializer_version": lock.get("materializer_version", MATERIALIZER_VERSION),
        "adapter": adapter,
        "platform": platform_name,
        "profile": profile,
        "materialized_at": _now_iso(),
        "last_canonical_verification_at": lock.get("verified_at"),
        "last_registry_check_at": None,
        "last_execution_state": None,
        "dependency_snapshot": dict(lock.get("dependency_snapshot") or {}),
        "governance_bundle": dict(lock.get("governance_bundle") or {}),
        "source_health": dict(source_health),
    }
    _save_state(state_path, state)


def _state_record(state_path: str | Path | None, lock: Mapping[str, Any]) -> dict[str, Any] | None:
    if state_path is None:
        return None
    state = _load_state(state_path)
    record = state["artifacts"].get(_state_key(lock))
    if not isinstance(record, dict):
        return None
    if record.get("aggregate_sha256") != lock.get("aggregate_sha256"):
        return None
    return record


def write_execution_receipt(
    receipt_dir: str | Path,
    lock: Mapping[str, Any],
    assessment: StateAssessment,
    *,
    registry_check_timestamp: str | None,
    dependency_snapshot: Mapping[str, str],
    source_health: Mapping[str, Any],
    profile: str,
    adapter: str,
    platform_name: str,
) -> Path:
    """Write a generic receipt with no workflow or client facts."""
    output_dir = Path(receipt_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": RECEIPT_VERSION,
        "receipt_id": str(uuid.uuid4()),
        "recorded_at": _now_iso(),
        "skill_id": lock.get("name"),
        "release_version": lock.get("version"),
        "aggregate_sha256": lock.get("aggregate_sha256"),
        "materializer_version": lock.get("materializer_version", MATERIALIZER_VERSION),
        "adapter": adapter,
        "platform": platform_name,
        "profile": profile,
        "registry_check_timestamp": registry_check_timestamp,
        "execution_state": assessment.state,
        "execution_allowed": assessment.execution_allowed,
        "dependency_snapshot": dict(dependency_snapshot),
        "source_health": dict(source_health),
        "governance_bundle": dict(lock.get("governance_bundle") or {}),
    }
    path = output_dir / f"{receipt['recorded_at'].replace(':', '').replace('-', '')}-{receipt['receipt_id']}.json"
    _write_bytes(path, _canonical_json(receipt) + b"\n")
    return path


def materialize(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    dependencies: Mapping[str, str] | None = None,
    verified_at: str | None = None,
    governance_bundle: Mapping[str, Any] | None = None,
    state_path: str | Path | None = None,
    profile: str = "unknown",
    adapter: str = "hermes",
    platform_name: str | None = None,
    source_health: Mapping[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build one artifact atomically and return its generated lock."""
    manifest = load_manifest(manifest_path)
    dependencies = dict(dependencies or {})
    governance_bundle = dict(governance_bundle or {})
    platform_name = platform_name or host_platform.platform()
    source_health = dict(source_health or {"canonical_source": "filesystem"})
    dependency_errors = _validate_dependencies(manifest.get("requires") or {}, dependencies)
    if dependency_errors:
        raise MaterializerError("; ".join(dependency_errors))
    records, contents = _component_records(manifest)
    aggregate = _aggregate_hash(manifest, records)
    verified_at = verified_at or _now_iso()
    _parse_iso(verified_at, "verified_at")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and not force:
        raise MaterializerError(f"output already exists: {output} (use --force to replace)")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{manifest['name']}-", dir=str(output.parent)))
    try:
        for artifact_name, content in contents.items():
            _write_bytes(staging / artifact_name, content)
        manifest_copy = dict(manifest)
        manifest_copy.pop("_manifest_path", None)
        manifest_copy.pop("_manifest_dir", None)
        _write_yaml(staging / "manifest.yaml", manifest_copy)
        lock = {
            "lock_version": LOCK_VERSION,
            "schema": SCHEMA_VERSION,
            "name": manifest["name"],
            "version": manifest["version"],
            "status": manifest["status"],
            "updated": manifest["updated"],
            "risk_class": manifest["execution"]["risk_class"],
            "offline_policy": manifest["execution"]["offline_policy"],
            "max_staleness_seconds": parse_duration(manifest["execution"]["max_staleness"])
            if manifest["execution"].get("max_staleness") is not None
            else None,
            "requires": manifest.get("requires") or {},
            "dependency_snapshot": dependencies,
            "materializer_version": MATERIALIZER_VERSION,
            "adapter": adapter,
            "platform": platform_name,
            "profile": profile,
            "source_manifest": str(Path(manifest["_manifest_path"])),
            "components": records,
            "aggregate_sha256": aggregate,
            "verified_at": verified_at,
            "governance_bundle": governance_bundle,
        }
        _write_bytes(staging / "manifest.lock.json", _canonical_json(lock) + b"\n")
        if output.exists():
            shutil.rmtree(output)
        os.replace(staging, output)
        if state_path is not None:
            _record_materialization(
                state_path,
                lock,
                profile=profile,
                adapter=adapter,
                platform_name=platform_name,
                source_health=source_health,
            )
        return lock
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaterializerError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise MaterializerError(f"JSON root must be an object: {path}")
    return value


def verify_artifact(artifact_dir: str | Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Verify the lock and every materialized component independently."""
    artifact = Path(artifact_dir).expanduser().resolve()
    reasons: list[str] = []
    try:
        lock = _read_json(artifact / "manifest.lock.json")
    except MaterializerError as exc:
        return None, [str(exc)]
    if lock.get("lock_version") != LOCK_VERSION or lock.get("schema") != SCHEMA_VERSION:
        reasons.append("unsupported or missing lock version")
    governance = lock.get("governance_bundle")
    if not isinstance(governance, dict):
        reasons.append("governance bundle observation missing")
    else:
        digest = governance.get("digest")
        version = governance.get("version")
        observed_at = governance.get("observed_at")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            reasons.append("governance bundle digest missing or invalid")
        if not isinstance(version, str) or not version.strip():
            reasons.append("governance bundle version missing")
        if not isinstance(observed_at, str):
            reasons.append("governance bundle observation timestamp missing")
        else:
            try:
                _parse_iso(observed_at, "governance observed_at")
            except MaterializerError as exc:
                reasons.append(str(exc))
    records = lock.get("components")
    if not isinstance(records, dict) or not records:
        reasons.append("lock has no components")
        return lock, reasons
    for key, record in sorted(records.items()):
        if not isinstance(record, dict):
            reasons.append(f"component record malformed: {key}")
            continue
        artifact_path = record.get("artifact_path")
        expected = record.get("sha256")
        if not isinstance(artifact_path, str) or not isinstance(expected, str):
            reasons.append(f"component record incomplete: {key}")
            continue
        try:
            path = _safe_relative(artifact, artifact_path, label=f"artifact component {key}")
            actual_bytes = normalize_component_bytes(path.read_bytes())
        except (OSError, MaterializerError) as exc:
            reasons.append(f"component {key} unavailable: {exc}")
            continue
        actual = _sha256_bytes(actual_bytes)
        if actual != expected:
            reasons.append(f"component hash mismatch: {key}")
        if len(actual_bytes) != record.get("size"):
            reasons.append(f"component size mismatch: {key}")
    expected_aggregate = lock.get("aggregate_sha256")
    if isinstance(expected_aggregate, str):
        try:
            manifest_data = yaml.safe_load((artifact / "manifest.yaml").read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            reasons.append(f"materialized manifest unavailable: {exc}")
        else:
            if not isinstance(manifest_data, dict):
                reasons.append("materialized manifest is not a mapping")
            elif _aggregate_hash(manifest_data, records) != expected_aggregate:
                reasons.append("aggregate hash mismatch")
    else:
        reasons.append("lock has no aggregate hash")
    return lock, reasons


def _validate_registry(registry: Any) -> dict[str, Any]:
    if not isinstance(registry, dict) or registry.get("schema") != REGISTRY_VERSION:
        raise MaterializerError(f"registry must use schema {REGISTRY_VERSION!r}")
    if not isinstance(registry.get("skills"), dict):
        raise MaterializerError("registry skills must be a mapping")
    return registry


def _load_registry(path: str | Path) -> dict[str, Any]:
    registry_path = Path(path).expanduser().resolve()
    try:
        with registry_path.open("r", encoding="utf-8") as handle:
            registry = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise MaterializerError(f"cannot read registry {registry_path}: {exc}") from exc
    return _validate_registry(registry)


def build_registry(manifests_dir: str | Path, output_path: str | Path, *, force: bool = False) -> dict[str, Any]:
    """Generate a deterministic registry from all manifest.yaml files."""
    root = Path(manifests_dir).expanduser().resolve()
    if not root.is_dir():
        raise MaterializerError(f"manifest directory does not exist: {root}")
    manifest_paths = sorted(root.rglob("manifest.yaml"))
    if not manifest_paths:
        raise MaterializerError(f"no manifest.yaml files found under {root}")
    skills: dict[str, dict[str, Any]] = {}
    for path in manifest_paths:
        manifest = load_manifest(path)
        records, _ = _component_records(manifest)
        aggregate = _aggregate_hash(manifest, records)
        name = manifest["name"]
        if name in skills:
            raise MaterializerError(f"duplicate skill name in registry: {name}")
        skills[name] = {
            "version": manifest["version"],
            "status": manifest["status"],
            "updated": manifest["updated"],
            "aggregate_sha256": aggregate,
            "manifest": str(path.relative_to(root)),
        }
    registry = {
        "schema": REGISTRY_VERSION,
        "skills": dict(sorted(skills.items())),
    }
    output = Path(output_path).expanduser().resolve()
    if output.exists() and not force:
        raise MaterializerError(f"registry already exists: {output} (use --force to replace)")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_yaml(output, registry)
    return registry


def assess_state(
    artifact_dir: str | Path,
    *,
    registry_path: str | Path | None = None,
    registry_mcp_url: str | None = None,
    registry_id: str = "50 Systems/Skills/_registry.yaml",
    offline: bool = False,
    now: datetime | None = None,
    dependencies: Mapping[str, str] | None = None,
    state_path: str | Path | None = None,
    receipt_dir: str | Path | None = None,
    profile: str = "unknown",
    adapter: str = "hermes",
    platform_name: str | None = None,
    source_health: Mapping[str, Any] | None = None,
    attorney_ack: bool = False,
) -> StateAssessment:
    """Assess a release and persist state/receipt metadata without client facts."""
    lock, integrity_errors = verify_artifact(artifact_dir)
    if lock is None:
        return StateAssessment(UNVERIFIABLE, False, None, tuple(integrity_errors))
    skill = lock.get("name")
    version = lock.get("version")
    policy = lock.get("offline_policy") if isinstance(lock.get("offline_policy"), str) else None
    platform_name = platform_name or host_platform.platform()
    health = dict(source_health or {})
    health.setdefault("artifact", "integrity-valid" if not integrity_errors else "integrity-invalid")
    registry_check_timestamp: str | None = None
    try:
        persisted = _state_record(state_path, lock)
    except MaterializerError as exc:
        persisted = None
        integrity_errors.append(str(exc))
    if state_path is not None and persisted is None:
        integrity_errors.append("no matching persistent materialization state")

    def finish(state: str, allowed: bool, reasons: tuple[str, ...] | list[str]) -> StateAssessment:
        unique_reasons = tuple(dict.fromkeys(str(reason) for reason in reasons))
        if state_path is not None and persisted is not None:
            state_doc = _load_state(state_path)
            record = state_doc["artifacts"].get(_state_key(lock))
            if isinstance(record, dict):
                record["last_execution_state"] = state
                if registry_check_timestamp is not None:
                    record["last_registry_check_at"] = registry_check_timestamp
                record["source_health"] = dict(health)
                if state == REVOKED:
                    record["revoked"] = True
                if any("does not equal the reachable registry" in reason for reason in unique_reasons):
                    record["registry_mismatch"] = True
                elif state == CURRENT:
                    record["registry_mismatch"] = False
                _save_state(state_path, state_doc)
        assessment = StateAssessment(state, allowed, policy, unique_reasons, skill, version)
        receipt_path = None
        if receipt_dir is not None:
            receipt_path = write_execution_receipt(
                receipt_dir,
                lock,
                assessment,
                registry_check_timestamp=registry_check_timestamp,
                dependency_snapshot=dict(dependencies or lock.get("dependency_snapshot") or {}),
                source_health=health,
                profile=profile,
                adapter=adapter,
                platform_name=platform_name,
            )
            assessment = StateAssessment(
                state,
                allowed,
                policy,
                unique_reasons,
                skill,
                version,
                str(receipt_path),
            )
        return assessment

    # A local or previously observed revocation dominates integrity, freshness,
    # dependency, and offline-policy outcomes.
    if lock.get("status") == "revoked" or (persisted and persisted.get("revoked") is True):
        return finish(REVOKED, False, ("release is revoked",))
    if integrity_errors:
        return finish(UNVERIFIABLE, False, integrity_errors)
    if persisted and persisted.get("registry_mismatch") is True and offline:
        return finish(UNVERIFIABLE, False, ("previous registry check found a different release",))
    if policy not in OFFLINE_POLICIES:
        return finish(UNVERIFIABLE, False, ("lock has invalid offline policy",))
    available = dict(dependencies or lock.get("dependency_snapshot") or {})
    dependency_errors = _validate_dependencies(lock.get("requires") or {}, available)
    if dependency_errors:
        return finish(UNVERIFIABLE, False, dependency_errors)

    assessment_now = now or datetime.now(timezone.utc)
    if assessment_now.tzinfo is None:
        assessment_now = assessment_now.replace(tzinfo=timezone.utc)
    assessment_now = assessment_now.astimezone(timezone.utc)

    registry_entry: dict[str, Any] | None = None
    if not offline and registry_mcp_url:
        registry_check_timestamp = _now_iso()
        try:
            registry, mcp_health = fetch_registry_via_mcp(
                registry_mcp_url,
                registry_id=registry_id,
                fallback_registry_path=registry_path,
            )
        except McpUnavailable:
            health.update({"registry": "unreachable", "transport": "mcp"})
            offline = True
        except MaterializerError as exc:
            health.update({"registry": "unverifiable", "transport": "mcp"})
            return finish(UNVERIFIABLE, False, (str(exc),))
        else:
            health.update({"registry": "reachable", **mcp_health})
            if mcp_health.get("canonical_registry_consistency") == "mismatch":
                return finish(
                    UNVERIFIABLE,
                    False,
                    ("canonical component hash does not equal the reachable registry",),
                )
            candidate = registry["skills"].get(skill)
            if isinstance(candidate, dict):
                registry_entry = candidate
            else:
                return finish(UNVERIFIABLE, False, ("skill is absent from reachable registry",))
    elif not offline and registry_path:
        registry_check_timestamp = _now_iso()
        try:
            registry = _load_registry(registry_path)
        except MaterializerError as exc:
            health["registry"] = "unverifiable"
            return finish(UNVERIFIABLE, False, (str(exc),))
        health["registry"] = "reachable"
        candidate = registry["skills"].get(skill)
        if isinstance(candidate, dict):
            registry_entry = candidate
        else:
            return finish(UNVERIFIABLE, False, ("skill is absent from reachable registry",))
    elif not offline:
        health["registry"] = "not-configured"
        offline = True

    if not offline:
        if registry_entry is not None and registry_entry.get("status") == "revoked":
            return finish(REVOKED, False, ("registry marks release revoked",))
        if lock.get("status") != "active":
            return finish(UNVERIFIABLE, False, (f"artifact status is {lock.get('status')!r}, not active",))
        if registry_entry is None or (
            registry_entry.get("version") != version
            or registry_entry.get("aggregate_sha256") != lock.get("aggregate_sha256")
            or registry_entry.get("status") != "active"
        ):
            return finish(UNVERIFIABLE, False, ("local artifact does not equal the reachable registry release",))
        return finish(CURRENT, True, ("registry release and local aggregate hash match",))

    health.setdefault("registry", "unreachable" if registry_mcp_url else "not-checked")
    if lock.get("status") not in ACTIVE_STATUSES:
        return finish(UNVERIFIABLE, False, (f"artifact status is {lock.get('status')!r}, not active",))
    try:
        verified = _parse_iso(str(lock.get("verified_at")), "verified_at")
    except MaterializerError as exc:
        return finish(UNVERIFIABLE, False, (str(exc),))
    max_staleness = lock.get("max_staleness_seconds")
    if max_staleness is None:
        return finish(UNVERIFIABLE, False, ("offline execution has no max_staleness",))
    age = (assessment_now - verified).total_seconds()
    if age < 0:
        return finish(UNVERIFIABLE, False, ("verified_at is in the future",))
    if age > float(max_staleness):
        return finish(UNVERIFIABLE, False, ("last canonical verification exceeds max_staleness",))
    allowed = policy == "allow" or (policy == "attorney-ack" and attorney_ack)
    if policy == "refuse":
        reason = "offline policy refuses execution"
    elif policy == "attorney-ack" and not attorney_ack:
        reason = "offline policy requires attorney acknowledgement"
    else:
        reason = "local artifact is integrity-valid and within max_staleness"
    return finish(OFFLINE_VALID, allowed, (reason,))


def _print_error(exc: Exception) -> int:
    print(json.dumps({"error": str(exc)}, ensure_ascii=False))
    return 2


def materialize_command(args: Any) -> int:
    """CLI adapter for ``hermes skills materialize``."""
    action = getattr(args, "materialize_action", None)
    try:
        if action == "build":
            governance = None
            if args.governance_mcp_url:
                governance = fetch_governance_via_mcp(args.governance_mcp_url)
            elif args.governance_digest:
                governance = {
                    "digest": args.governance_digest,
                    "version": args.governance_version or "unspecified",
                    "observed_at": args.governance_observed_at or _now_iso(),
                    "source": args.governance_source or "operator-supplied",
                }
            else:
                raise MaterializerError(
                    "build requires --governance-mcp-url or --governance-digest"
                )
            lock = materialize(
                args.manifest,
                args.output,
                dependencies=_parse_dependency_args(args.dependency),
                verified_at=args.verified_at,
                governance_bundle=governance,
                state_path=args.state,
                profile=args.profile,
                adapter=args.adapter,
                platform_name=args.platform,
                source_health={
                    "canonical_source": "filesystem",
                    "governance_observed_via": governance.get("source"),
                },
                force=args.force,
            )
            print(json.dumps({"artifact": str(Path(args.output).expanduser().resolve()), "lock": lock}, ensure_ascii=False, indent=2))
            return 0
        if action == "status":
            now = _parse_iso(args.now, "now") if args.now else None
            assessment = assess_state(
                args.artifact,
                registry_path=args.registry,
                registry_mcp_url=args.registry_mcp_url,
                registry_id=args.registry_id,
                offline=args.offline,
                now=now,
                dependencies=_parse_dependency_args(args.dependency),
                state_path=args.state,
                receipt_dir=args.receipt_dir,
                profile=args.profile,
                adapter=args.adapter,
                platform_name=args.platform,
                attorney_ack=args.attorney_ack,
            )
            print(json.dumps(assessment.to_dict(), ensure_ascii=False, indent=2))
            return 0 if assessment.execution_allowed else 1
        if action == "registry":
            registry = build_registry(args.manifests, args.output, force=args.force)
            print(json.dumps({"registry": str(Path(args.output).expanduser().resolve()), "value": registry}, ensure_ascii=False, indent=2))
            return 0
        raise MaterializerError("choose materialize build, status, or registry")
    except (MaterializerError, OSError) as exc:
        return _print_error(exc)
