"""Guarded persistence of a Codex-rotated credential back to its store.

The restricted runtime hands Codex a Hermes-owned temporary CODEX_HOME and
deletes it at teardown. Without persistence a legitimate refresh performed
during the turn is discarded and the dedicated store keeps a spent credential,
so the lane needs a manual `codex login` roughly every id_token hour.

These tests pin the guards, not just the happy path: nothing is written unless
the file actually rotated, the store is unchanged, the identity matches, the
payload is well formed, and the destination is still a regular file.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading

import pytest

from agent.transports.codex_app_server_session import (
    _codex_auth_account,
    _persist_rotated_codex_auth,
)


ACCOUNT = "8c7220c8-ccd9-4af7-a355-5e9cf11c9da1"


def _auth(refresh: str, access: str = "access-1", account: str = ACCOUNT) -> bytes:
    return json.dumps(
        {
            "auth_mode": "chatgpt",
            "tokens": {
                "access_token": access,
                "id_token": "id-1",
                "refresh_token": refresh,
                "account_id": account,
            },
        }
    ).encode()


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture()
def lane(tmp_path):
    """A dedicated store plus the session's temporary CODEX_HOME copy."""
    store_dir = tmp_path / "store"
    store_dir.mkdir(mode=0o700)
    source = store_dir / "auth.json"
    original = _auth("refresh-original")
    source.write_bytes(original)
    source.chmod(0o600)

    codex_home = tmp_path / "hermes-codex-xxxx"
    codex_home.mkdir(mode=0o700)
    (codex_home / "auth.json").write_bytes(original)

    return {
        "source": source,
        "codex_home": codex_home,
        "temp_auth": codex_home / "auth.json",
        "original": original,
        "digest": _digest(original),
    }


def _persist(lane, *, account: str | None = ACCOUNT):
    return _persist_rotated_codex_auth(
        str(lane["codex_home"]), str(lane["source"]), lane["digest"], account
    )


def test_successful_rotation_is_persisted(lane):
    rotated = _auth("refresh-rotated", access="access-2")
    lane["temp_auth"].write_bytes(rotated)

    persisted = _persist(lane)

    assert persisted == _digest(rotated)
    assert lane["source"].read_bytes() == rotated
    # The lineage actually moved: the spent refresh token is gone.
    assert _digest(lane["source"].read_bytes()) != lane["digest"]


def test_unchanged_file_is_not_rewritten(lane):
    before = lane["source"].stat()

    assert _persist(lane) is None

    after = lane["source"].stat()
    assert lane["source"].read_bytes() == lane["original"]
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_store_changed_during_session_is_not_clobbered(lane):
    """Compare-and-swap: a newer login must not be rolled back."""
    newer = _auth("refresh-from-a-newer-login")
    lane["source"].write_bytes(newer)
    lane["temp_auth"].write_bytes(_auth("refresh-rotated"))

    assert _persist(lane) is None
    assert lane["source"].read_bytes() == newer


def test_identity_mismatch_is_refused(lane):
    lane["temp_auth"].write_bytes(
        _auth("refresh-rotated", account="00000000-0000-0000-0000-000000000000")
    )

    assert _persist(lane) is None
    assert lane["source"].read_bytes() == lane["original"]


def test_malformed_payload_is_refused(lane):
    lane["temp_auth"].write_bytes(b"{not json")

    assert _persist(lane) is None
    assert lane["source"].read_bytes() == lane["original"]


def test_incomplete_tokens_are_refused(lane):
    lane["temp_auth"].write_bytes(
        json.dumps({"tokens": {"access_token": "access-2", "account_id": ACCOUNT}}).encode()
    )

    assert _persist(lane) is None
    assert lane["source"].read_bytes() == lane["original"]


def test_symlinked_store_is_refused(tmp_path, lane):
    """A symlink or non-regular destination must never be written through."""
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_bytes(_auth("refresh-elsewhere"))
    lane["source"].unlink()
    lane["source"].symlink_to(elsewhere)
    lane["temp_auth"].write_bytes(_auth("refresh-rotated"))

    assert _persist(lane) is None
    assert elsewhere.read_bytes() == _auth("refresh-elsewhere")


def test_persisted_file_keeps_owner_only_permissions(lane):
    lane["temp_auth"].write_bytes(_auth("refresh-rotated"))

    _persist(lane)

    assert stat.S_IMODE(lane["source"].stat().st_mode) == 0o600


def test_write_is_atomic_and_leaves_no_staging_files(lane):
    rotated = _auth("refresh-rotated")
    lane["temp_auth"].write_bytes(rotated)

    _persist(lane)

    directory = lane["source"].parent
    assert lane["source"].read_bytes() == rotated
    assert [p.name for p in directory.iterdir() if p.name.startswith(".auth.")] == [
        ".auth.persist.lock"
    ]


def test_concurrent_persists_serialize_without_corruption(tmp_path, lane):
    """Two sessions racing must leave exactly one intact credential."""
    second_home = tmp_path / "hermes-codex-yyyy"
    second_home.mkdir(mode=0o700)
    (second_home / "auth.json").write_bytes(_auth("refresh-rotated-b", access="access-b"))
    lane["temp_auth"].write_bytes(_auth("refresh-rotated-a", access="access-a"))

    results: list[str | None] = []
    barrier = threading.Barrier(2)

    def run(home):
        barrier.wait()
        results.append(
            _persist_rotated_codex_auth(
                str(home), str(lane["source"]), lane["digest"], ACCOUNT
            )
        )

    threads = [
        threading.Thread(target=run, args=(lane["codex_home"],)),
        threading.Thread(target=run, args=(second_home,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    final = lane["source"].read_bytes()
    # Exactly one writer wins; the loser is refused by the compare-and-swap,
    # and the file is never a blend of the two.
    assert sorted(r is None for r in results) == [False, True]
    assert final in (_auth("refresh-rotated-a", access="access-a"),
                     _auth("refresh-rotated-b", access="access-b"))
    assert json.loads(final)["tokens"]["account_id"] == ACCOUNT


def test_account_helper_tolerates_shapes():
    assert _codex_auth_account({"tokens": {"account_id": ACCOUNT}}) == ACCOUNT
    assert _codex_auth_account({"tokens": {}}) is None
    assert _codex_auth_account({}) is None
    assert _codex_auth_account("nonsense") is None


def test_missing_temp_auth_is_a_noop(lane):
    lane["temp_auth"].unlink()

    assert _persist(lane) is None
    assert lane["source"].read_bytes() == lane["original"]
