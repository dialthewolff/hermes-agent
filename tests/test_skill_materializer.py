from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from hermes_cli.skill_materializer import (
    CURRENT,
    OFFLINE_VALID,
    REVOKED,
    UNVERIFIABLE,
    MaterializerError,
    assess_state,
    build_registry,
    materialize,
    normalize_component_bytes,
    verify_artifact,
)

FIXED_VERIFIED_AT = "2026-08-27T12:00:00Z"
TEST_GOVERNANCE = {
    "digest": "0" * 64,
    "version": "secondbrain/0.4.0",
    "observed_at": FIXED_VERIFIED_AT,
    "source": "test-fixture",
}
NOW = datetime(2026, 8, 27, 13, 0, tzinfo=timezone.utc)


def write_manifest(root: Path, *, status: str = "active", policy: str = "attorney-ack") -> Path:
    source = root / "source"
    source.mkdir(parents=True)
    (source / "workflow.md").write_bytes(b"# Matter status\r\n\r\nRead only.\r\n")
    manifest_dir = root / "manifests" / "matter-status-2dbrain"
    manifest_dir.mkdir(parents=True)
    manifest = {
        "schema": "secondbrain-skill/v1",
        "name": "matter-status-2dbrain",
        "version": "1.0.0",
        "status": status,
        "updated": "2026-08-27",
        "source": {"root": "../../source"},
        "components": {"workflow": "workflow.md"},
        "requires": {"secondbrain_mcp": ">=0.2", "ontology": "v3"},
        "execution": {
            "risk_class": "legal-read-only",
            "offline_policy": policy,
            "max_staleness": "24h",
        },
    }
    path = manifest_dir / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest, sort_keys=True), encoding="utf-8")
    return path


def dependencies() -> dict[str, str]:
    return {"secondbrain_mcp": "0.4.0", "ontology": "v3"}


def make_artifact(tmp_path: Path, *, status: str = "active", policy: str = "attorney-ack") -> tuple[Path, Path, Path]:
    manifest = write_manifest(tmp_path, status=status, policy=policy)
    artifact = tmp_path / "cache" / "matter-status-2dbrain-1.0.0"
    materialize(
        manifest,
        artifact,
        dependencies=dependencies(),
        verified_at=FIXED_VERIFIED_AT,
        governance_bundle=TEST_GOVERNANCE,
    )
    registry = tmp_path / "_registry.yaml"
    build_registry(manifest.parent.parent, registry)
    return manifest, artifact, registry


def test_line_endings_are_normalized_before_hashing() -> None:
    assert normalize_component_bytes(b"a\r\nb\r\nc") == b"a\nb\nc"
    assert normalize_component_bytes(b"a\nb\nc") == b"a\nb\nc"


def test_materialize_is_content_addressed_and_verifiable(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    lock, errors = verify_artifact(artifact)
    assert errors == []
    assert lock is not None
    assert len(lock["aggregate_sha256"]) == 64
    assert (artifact / "manifest.lock.json").is_file()
    assert (artifact / "components" / "workflow.md").read_text(encoding="utf-8") == "# Matter status\n\nRead only.\n"


def test_current_requires_matching_reachable_registry(tmp_path: Path) -> None:
    _, artifact, registry = make_artifact(tmp_path)
    result = assess_state(artifact, registry_path=registry, dependencies=dependencies(), now=NOW)
    assert result.state == CURRENT
    assert result.execution_allowed is True


def test_offline_valid_requires_attorney_ack_for_read_only_skill(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    without_ack = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW)
    with_ack = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW, attorney_ack=True)
    assert without_ack.state == OFFLINE_VALID
    assert without_ack.execution_allowed is False
    assert with_ack.state == OFFLINE_VALID
    assert with_ack.execution_allowed is True


def test_offline_refuse_never_executes(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path, policy="refuse")
    result = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW)
    assert result.state == OFFLINE_VALID
    assert result.execution_allowed is False
    assert "refuses" in result.reasons[0]


def test_expired_offline_artifact_is_unverifiable(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    result = assess_state(
        artifact,
        offline=True,
        dependencies=dependencies(),
        now=datetime(2026, 8, 28, 13, 0, tzinfo=timezone.utc),
    )
    assert result.state == UNVERIFIABLE
    assert result.execution_allowed is False
    assert "exceeds max_staleness" in result.reasons[0]


def test_tampered_component_is_unverifiable(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    (artifact / "components" / "workflow.md").write_text("tampered\n", encoding="utf-8")
    result = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW)
    assert result.state == UNVERIFIABLE
    assert any("hash mismatch" in reason for reason in result.reasons)


def test_missing_component_is_unverifiable(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    (artifact / "components" / "workflow.md").unlink()
    result = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW)
    assert result.state == UNVERIFIABLE
    assert any("unavailable" in reason for reason in result.reasons)


def test_dependency_mismatch_is_unverifiable(tmp_path: Path) -> None:
    _, artifact, _ = make_artifact(tmp_path)
    result = assess_state(
        artifact,
        offline=True,
        dependencies={"secondbrain_mcp": "0.1", "ontology": "v3"},
        now=NOW,
    )
    assert result.state == UNVERIFIABLE
    assert any("dependency mismatch" in reason for reason in result.reasons)


def test_registry_revocation_overrides_local_validity(tmp_path: Path) -> None:
    _, artifact, registry = make_artifact(tmp_path)
    data = yaml.safe_load(registry.read_text(encoding="utf-8"))
    data["skills"]["matter-status-2dbrain"]["status"] = "revoked"
    registry.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    result = assess_state(artifact, registry_path=registry, dependencies=dependencies(), now=NOW)
    assert result.state == REVOKED
    assert result.execution_allowed is False


def test_proposed_release_never_becomes_current_or_offline_executable(tmp_path: Path) -> None:
    _, artifact, registry = make_artifact(tmp_path, status="proposed")
    current = assess_state(artifact, registry_path=registry, dependencies=dependencies(), now=NOW)
    offline = assess_state(artifact, offline=True, dependencies=dependencies(), now=NOW, attorney_ack=True)
    assert current.state == UNVERIFIABLE
    assert offline.state == UNVERIFIABLE
    assert current.execution_allowed is False
    assert offline.execution_allowed is False


def test_source_path_traversal_is_rejected(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["components"]["workflow"] = "../../outside.md"
    manifest.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    with pytest.raises(MaterializerError, match="escapes source root"):
        materialize(manifest, tmp_path / "artifact", dependencies=dependencies(), verified_at=FIXED_VERIFIED_AT)


def test_registry_generation_is_deterministic(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path)
    first = tmp_path / "registry-1.yaml"
    second = tmp_path / "registry-2.yaml"
    build_registry(manifest.parent.parent, first)
    build_registry(manifest.parent.parent, second)
    assert first.read_bytes() == second.read_bytes()
