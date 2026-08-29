"""Session adapter for codex app-server runtime.

Owns one Codex thread per Hermes session. Drives `turn/start`, consumes
streaming notifications via CodexEventProjector, handles server-initiated
approval requests (apply_patch, exec command), translates cancellation,
and returns a clean turn result that AIAgent.run_conversation() can splice
into its `messages` list.

Lifecycle:
    session = CodexAppServerSession(cwd="/home/x/proj")
    session.ensure_started()                              # spawns + handshake + thread/start
    result = session.run_turn(user_input="hello")         # blocks until turn/completed
    # result.final_text          → assistant text returned to caller
    # result.projected_messages  → list of {role, content, ...} for messages list
    # result.tool_iterations     → how many tool-shaped items completed (skill nudge counter)
    # result.interrupted         → True if Ctrl+C / interrupt_requested fired mid-turn
    session.close()                                       # tears down subprocess

Threading model: the adapter is single-threaded from the caller's perspective.
The underlying CodexAppServerClient owns its own reader threads but exposes
blocking-with-timeout queues that this adapter polls in a loop, so the run_turn
call is synchronous and behaves like AIAgent's existing chat_completions loop.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import json
import re
import shutil
import stat
import tempfile
import threading
import time
import tomllib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.codex_responses_adapter import _format_responses_error
from agent.redact import redact_sensitive_text
from agent.transports.codex_app_server import (
    CodexAppServerClient,
    CodexAppServerError,
)
from agent.transports.codex_event_projector import CodexEventProjector

logger = logging.getLogger(__name__)

_PROOF_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_RESTRICTED_CONFIG = {
    "approval_policy": "never",
    "sandbox_mode": "read-only",
    "web_search": "disabled",
    "sandbox_workspace_write": {"network_access": False},
    "features": {
        "apps": False,
        "browser_use": False,
        "code_mode_host": False,
        "computer_use": False,
        "image_generation": False,
        "in_app_browser": False,
        "shell_snapshot": False,
        "shell_tool": False,
        "unified_exec": False,
        "view_image": False,
    },
}


def restricted_capability_digest(
    dynamic_tools: list[dict[str, Any]],
    *,
    environments: list[Any],
    restricted_config: dict[str, Any],
) -> str:
    """Hash the exact restricted child surface with stable JSON ordering."""
    if environments != [] or restricted_config != _RESTRICTED_CONFIG:
        raise ValueError("Codex restricted capability configuration is malformed")
    canonical_tools: list[dict[str, Any]] = []
    names: set[str] = set()
    for tool in dynamic_tools:
        schema = tool.get("inputSchema") if isinstance(tool, dict) else None
        name = tool.get("name") if isinstance(tool, dict) else None
        if (
            not isinstance(tool, dict)
            or set(tool) != {"type", "name", "description", "inputSchema"}
            or tool.get("type") != "function"
            or not isinstance(name, str)
            or not name
            or name in names
            or not isinstance(tool.get("description"), str)
            or not tool["description"].strip()
            or not isinstance(schema, dict)
            or schema.get("type") != "object"
            or schema.get("additionalProperties") is not False
            or not isinstance(schema.get("properties"), dict)
            or any(
                not isinstance(key, str) or not key or not isinstance(value, dict)
                for key, value in schema["properties"].items()
            )
            or not isinstance(schema.get("required", []), list)
            or any(not isinstance(value, str) or not value for value in schema.get("required", []))
            or len(set(schema.get("required", []))) != len(schema.get("required", []))
            or not set(schema.get("required", [])).issubset(schema["properties"])
        ):
            raise ValueError("Codex dynamic tool isolation is malformed")
        names.add(name)
        canonical_schema = json.loads(
            json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        )
        canonical_schema["required"] = sorted(canonical_schema.get("required", []))
        canonical_tools.append({
            "type": "function",
            "name": name,
            "description": tool["description"],
            "inputSchema": canonical_schema,
        })
    if not canonical_tools:
        raise ValueError("Codex dynamic tool isolation is malformed")
    payload = {
        "dynamicTools": sorted(canonical_tools, key=lambda item: item["name"]),
        "environments": [],
        "restricted_config": restricted_config,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def restricted_dispatch_record(
    tool_name: str,
    call_id: str,
    *,
    completed: bool,
    result_received: bool,
    success: bool,
) -> dict[str, Any]:
    """Build one bounded, content-free dispatch fact for the current turn."""
    if (
        not isinstance(tool_name, str)
        or _PROOF_ID.fullmatch(tool_name) is None
        or not isinstance(call_id, str)
        or not call_id
        or any(not isinstance(value, bool) for value in (completed, result_received, success))
        or success and (not completed or not result_received)
        or result_received and not completed
    ):
        raise ValueError("restricted dispatch proof is invalid")
    return {
        "tool": tool_name,
        "call_id_sha256": hashlib.sha256(
            f"hermes:restricted-dispatch:v1\0{call_id}".encode("utf-8")
        ).hexdigest(),
        "attempted": True,
        "completed": completed,
        "result_received": result_received,
        "success": success,
    }


# How many tailing stderr lines from the codex subprocess to attach to a
# user-facing error when we don't have a more specific classification (OAuth,
# wedge watchdog, etc.). Small enough to keep error messages legible, large
# enough to surface a config/provider/auth diagnostic.
_STDERR_TAIL_LINES = 12


# Permission profile mapping mirrors the docstring in PR proposal:
# Hermes' tools.terminal.security_mode → Codex's permissions profile id.
# Defaults if config is missing → workspace-write (matches Codex's own default).
_HERMES_TO_CODEX_PERMISSION_PROFILE = {
    "auto": "workspace-write",
    "approval-required": "read-only-with-approval",
    "unrestricted": "full-access",
    # Backstop alias used by some skills/tests.
    "yolo": "full-access",
}


@dataclass
class TurnResult:
    """Result of one user→assistant→tool turn through the codex app-server."""

    final_text: str = ""
    projected_messages: list[dict] = field(default_factory=list)
    tool_iterations: int = 0
    interrupted: bool = False
    error: Optional[str] = None  # Set if turn ended in a non-recoverable error
    turn_id: Optional[str] = None
    thread_id: Optional[str] = None
    token_usage_last: Optional[dict[str, Any]] = None
    token_usage_total: Optional[dict[str, Any]] = None
    model_context_window: Optional[int] = None
    compacted: bool = False
    # Hint to the caller that the underlying codex subprocess is likely
    # wedged (turn-level timeout fired, post-tool watchdog tripped, or
    # token-refresh failure killed the child). The caller should retire
    # the session so the next turn respawns codex from scratch instead
    # of riding a CPU-spinning or auth-broken process. Mirrors openclaw
    # beta.8's "retire timed-out app-server clients" fix.
    should_retire: bool = False


# Markers we accept as terminal even when codex never emits turn/completed.
# Some codex versions stream `<turn_aborted>` as raw text in agentMessage
# items when an interrupt or upstream error tears the turn down before the
# normal completion path fires. Mirrors openclaw beta.8 fix.
_TURN_ABORTED_MARKERS = ("<turn_aborted>", "<turn_aborted/>")


def _notification_scope_ids(
    note: dict,
) -> tuple[Optional[str], Optional[str]]:
    """Extract the thread/turn identity carried by a notification."""
    if not isinstance(note, dict):
        return None, None
    params = note.get("params") or {}
    if not isinstance(params, dict):
        return None, None

    nested_turn = params.get("turn") or {}
    nested_item = params.get("item") or {}

    observed_thread_id = params.get("threadId") or params.get("thread_id")
    if observed_thread_id is None and isinstance(nested_turn, dict):
        observed_thread_id = (
            nested_turn.get("threadId")
            or nested_turn.get("thread_id")
        )
    if observed_thread_id is None and isinstance(nested_item, dict):
        observed_thread_id = (
            nested_item.get("threadId")
            or nested_item.get("thread_id")
        )

    observed_turn_id = params.get("turnId") or params.get("turn_id")
    if observed_turn_id is None and isinstance(nested_turn, dict):
        observed_turn_id = nested_turn.get("id") or nested_turn.get("turnId")
    if observed_turn_id is None and isinstance(nested_item, dict):
        observed_turn_id = (
            nested_item.get("turnId")
            or nested_item.get("turn_id")
        )

    return observed_thread_id, observed_turn_id


def _notification_belongs_to_turn(
    note: dict,
    *,
    thread_id: Optional[str],
    turn_id: Optional[str],
) -> bool:
    """Return whether a multiplexed notification belongs to this turn.

    Codex app-server can carry parent and hosted subagent threads over one
    JSON-RPC connection.  An explicitly foreign child or
    stale-turn event must not mutate the active parent's transcript or mark
    its turn complete.  Unscoped notifications remain accepted for protocol
    compatibility.
    """
    if not isinstance(note, dict):
        return False

    observed_thread_id, observed_turn_id = _notification_scope_ids(note)

    if (
        thread_id is not None
        and observed_thread_id is not None
        and str(observed_thread_id) != str(thread_id)
    ):
        return False

    if (
        turn_id is not None
        and observed_turn_id is not None
        and str(observed_turn_id) != str(turn_id)
    ):
        return False

    return True


def _is_forbidden_native_item(note: dict) -> bool:
    """Return whether an app-server notification exposes a native surface."""
    if not isinstance(note, dict):
        return False
    item = (note.get("params") or {}).get("item") or {}
    return isinstance(item, dict) and item.get("type") in {
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "webSearch",
        "webSearchCall",
        "computerUse",
        "imageGeneration",
    }


def _coerce_turn_input_text(user_input: Any) -> str:
    """Collapse Hermes/OpenAI rich content into app-server text input.

    The current `turn/start` path sends text items only. TUI image attachment
    can hand us OpenAI-style content parts, so keep the text/path hints and
    replace opaque image payloads with a small marker instead of putting a
    Python list into the `text` field.
    """
    if isinstance(user_input, str):
        return user_input
    if isinstance(user_input, list):
        parts: list[str] = []
        for item in user_input:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
                continue
            if not isinstance(item, dict):
                if item is not None:
                    parts.append(str(item))
                continue
            item_type = item.get("type")
            if item_type in {"text", "input_text"}:
                text = item.get("text") or item.get("content") or ""
                if text:
                    parts.append(str(text))
            elif item_type in {"image", "image_url", "input_image"}:
                parts.append("[image attached]")
        text = "\n\n".join(p for p in parts if p).strip()
        return text or "What do you see in this image?"
    return "" if user_input is None else str(user_input)


# Substrings in codex stderr / JSON-RPC error messages that signal the
# subprocess died because its OAuth credentials are no longer valid.
# Kept conservative: we only redirect users to `codex login` when we're
# reasonably sure that's the actual failure, otherwise we surface the
# original error verbatim. Mirrors openclaw beta.8's auth-refresh
# classification.
_OAUTH_REFRESH_FAILURE_HINTS = (
    "invalid_grant",
    "invalid grant",
    "refresh token",
    "refresh_token",
    "token refresh",
    "token_refresh",
    "token has expired",
    "expired_token",
    "expired token",
    "not authenticated",
    "unauthenticated",
    "unauthorized",
    "401 unauthorized",
    "re-authenticate",
    "reauthenticate",
    "please log in",
    "please login",
    "auth profile",
    "no auth profile",
    "oauth",
)


def _classify_oauth_failure(*parts: str) -> Optional[str]:
    """Return a user-friendly re-auth hint if any of the provided strings
    look like a codex OAuth/token-refresh failure; otherwise None.

    Used for both `turn/start` JSON-RPC errors and post-mortem stderr
    inspection when the subprocess exits unexpectedly. Conservative on
    purpose — we only redirect users to `codex login` when the signal
    is strong, so unrelated runtime failures still surface verbatim.
    """
    haystack = " ".join(p for p in parts if p).lower()
    if not haystack:
        return None
    for needle in _OAUTH_REFRESH_FAILURE_HINTS:
        if needle in haystack:
            return (
                "Codex authentication failed — your ChatGPT/Codex login "
                "looks expired or invalid. Run `codex login` to refresh, "
                "then retry. (Fall back to default runtime with "
                "`/codex-runtime auto` if the issue persists.)"
            )
    return None


@dataclass
class _ServerRequestRouting:
    """Default policies for codex-side approval requests when no interactive
    callback is wired in. These are only used by tests + cron / non-interactive
    contexts; the live CLI path passes an approval_callback that defers to
    tools.approval.prompt_dangerous_approval()."""

    auto_approve_exec: bool = False
    auto_approve_apply_patch: bool = False


def _codex_auth_account(payload: Any) -> Optional[str]:
    """Return the account identity recorded in a Codex auth payload."""
    tokens = payload.get("tokens") if isinstance(payload, dict) else None
    account = tokens.get("account_id") if isinstance(tokens, dict) else None
    return account if isinstance(account, str) else None


def _persist_rotated_codex_auth(
    codex_home: str, source_path: str, source_digest: str, source_account: Optional[str],
) -> Optional[str]:
    """Persist a Codex-rotated auth file back to its dedicated store.

    The restricted runtime hands Codex a Hermes-owned temporary CODEX_HOME and
    destroys it at teardown, so a legitimate refresh performed during the turn
    is discarded and the dedicated store keeps a spent credential. Copy the
    rotated file back, and only ever that: the caller's own store, the same
    account, an unchanged source, an atomic replace at 0600.

    Returns the persisted digest, or None when nothing was written.
    """
    temp_auth = os.path.join(codex_home, "auth.json")
    try:
        with open(temp_auth, "rb") as rotated_file:
            rotated = rotated_file.read()
    except OSError:
        return None
    digest = hashlib.sha256(rotated).hexdigest()
    if digest == source_digest:
        return None  # Codex did not rotate anything this session.
    try:
        payload = json.loads(rotated)
    except ValueError:
        logger.warning("rotated Codex credential is not valid JSON; not persisted")
        return None
    tokens = payload.get("tokens") if isinstance(payload, dict) else None
    if not isinstance(tokens, dict) or not tokens.get("refresh_token") or not tokens.get("access_token"):
        logger.warning("rotated Codex credential is incomplete; not persisted")
        return None
    if _codex_auth_account(payload) != source_account:
        logger.warning(
            "rotated Codex credential identity differs from the dedicated store; not persisted"
        )
        return None

    directory = os.path.dirname(source_path)
    lock_fd = os.open(os.path.join(directory, ".auth.persist.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        # Symlink/regular-file check under the lock: the store must still be the
        # same kind of file the copy-in accepted.
        if os.path.islink(source_path) or not stat.S_ISREG(os.lstat(source_path).st_mode):
            logger.warning("dedicated Codex store is not a regular file; rotation not persisted")
            return None
        with open(source_path, "rb") as current_file:
            current = current_file.read()
        if hashlib.sha256(current).hexdigest() != source_digest:
            # A newer login or another session already moved the store. Writing
            # here would resurrect the lineage this session started from.
            logger.info("dedicated Codex store changed during this session; rotation not persisted")
            return None
        handle, staged = tempfile.mkstemp(prefix=".auth.", dir=directory)
        try:
            with os.fdopen(handle, "wb") as staged_file:
                staged_file.write(rotated)
            os.chmod(staged, 0o600)
            os.replace(staged, source_path)
        except Exception:
            try:
                os.unlink(staged)
            except OSError:
                pass
            raise
    finally:
        os.close(lock_fd)
    logger.info("persisted rotated restricted Codex credential (%s)", digest[:8])
    return digest


class CodexAppServerSession:
    """One Codex thread per Hermes session, lifetime owned by AIAgent.

    Not thread-safe — one caller drives it at a time, matching how AIAgent's
    run_conversation() loop is structured today. The codex client itself can
    handle interleaved reads/writes via its own threads, but the adapter's
    state (projector, thread_id, turn counter) is owned by the caller thread.
    """

    def __init__(
        self,
        *,
        cwd: Optional[str] = None,
        codex_bin: str = "codex",
        codex_home: Optional[str] = None,
        developer_instructions: Optional[str] = None,
        dynamic_tools: Optional[list[dict[str, Any]]] = None,
        dynamic_tool_handler: Optional[Callable[[str, dict[str, Any], str], Any]] = None,
        restrict_native_tools: bool = False,
        restricted_proof_writer: Optional[Callable[[dict[str, Any]], None]] = None,
        permission_profile: Optional[str] = None,
        approval_callback: Optional[Callable[..., str]] = None,
        on_event: Optional[Callable[[dict], None]] = None,
        request_routing: Optional[_ServerRequestRouting] = None,
        client_factory: Optional[Callable[..., CodexAppServerClient]] = None,
    ) -> None:
        self._cwd = cwd or os.getcwd()
        self._codex_bin = codex_bin
        self._developer_instructions = developer_instructions
        self._dynamic_tools = list(dynamic_tools) if dynamic_tools is not None else None
        self._dynamic_tool_handler = dynamic_tool_handler
        self._restrict_native_tools = restrict_native_tools
        self._restricted_proof_writer = restricted_proof_writer
        self._dynamic_call_ids: set[str] = set()
        self._owns_codex_home = restrict_native_tools
        self._codex_home = codex_home
        self._auth_source_path: Optional[str] = None
        self._auth_source_digest: Optional[str] = None
        self._auth_source_account: Optional[str] = None
        self._private_home = 0
        self._home_mode: Optional[int] = None
        self._config_mode: Optional[int] = None
        self._auth_mode: Optional[int] = None
        if restrict_native_tools:
            self._validate_restricted_boundary()
            auth_home = (
                codex_home
                or os.environ.get("CODEX_HOME")
                or os.path.expanduser("~/.codex")
            )
            self._codex_home = tempfile.mkdtemp(prefix="hermes-codex-")
            try:
                os.chmod(self._codex_home, 0o700)
                auth_source = os.path.join(auth_home, "auth.json")
                auth_target = os.path.join(self._codex_home, "auth.json")
                if os.path.exists(auth_source):
                    if os.path.islink(auth_source) or not stat.S_ISREG(os.stat(auth_source).st_mode):
                        raise ValueError("Codex auth isolation could not be established")
                    shutil.copyfile(auth_source, auth_target)
                    os.chmod(auth_target, 0o600)
                    # Remember exactly what was copied in, so teardown can tell
                    # a Codex-rotated credential from an untouched one and can
                    # refuse to overwrite a store that moved meanwhile.
                    with open(auth_target, "rb") as copied_file:
                        copied = copied_file.read()
                    self._auth_source_path = auth_source
                    self._auth_source_digest = hashlib.sha256(copied).hexdigest()
                    try:
                        self._auth_source_account = _codex_auth_account(json.loads(copied))
                    except ValueError:
                        self._auth_source_account = None
                # A private home with no configured MCP servers, paired with
                # empty protocol environments, prevents inherited Apps,
                # connectors, shell, filesystem, browser, and CLI surfaces.
                config_path = os.path.join(self._codex_home, "config.toml")
                with open(config_path, "w", encoding="utf-8") as config_file:
                    config_file.write(
                        'approval_policy = "never"\n'
                        'sandbox_mode = "read-only"\n'
                        'web_search = "disabled"\n\n'
                        "[sandbox_workspace_write]\n"
                        "network_access = false\n\n"
                        "[features]\n"
                        "apps = false\n"
                        "browser_use = false\n"
                        "code_mode_host = false\n"
                        "computer_use = false\n"
                        "image_generation = false\n"
                        "in_app_browser = false\n"
                        "shell_snapshot = false\n"
                        "shell_tool = false\n"
                        "unified_exec = false\n"
                        "view_image = false\n"
                    )
                os.chmod(config_path, 0o600)
                with open(config_path, "rb") as config_file:
                    self._restricted_config = tomllib.load(config_file)
                if self._restricted_config != _RESTRICTED_CONFIG:
                    raise ValueError("Codex restricted configuration could not be verified")
                self._refresh_private_home_metadata()
            except Exception:
                shutil.rmtree(self._codex_home, ignore_errors=True)
                raise
        self._permission_profile = (
            permission_profile or _HERMES_TO_CODEX_PERMISSION_PROFILE.get(
                os.environ.get("HERMES_TERMINAL_SECURITY_MODE", "auto"),
                "workspace-write",
            )
        )
        self._approval_callback = approval_callback
        self._on_event = on_event  # Display hook (kawaii spinner ticks etc.)
        self._routing = request_routing or _ServerRequestRouting()
        self._client_factory = client_factory or CodexAppServerClient

        self._client: Optional[CodexAppServerClient] = None
        self._thread_id: Optional[str] = None
        self._realized_capability_sha256: Optional[str] = None
        self._interrupt_event = threading.Event()
        self._active_turn_id: Optional[str] = None
        self._active_turn_lock = threading.Lock()
        # Pending file-change items, keyed by item id. Populated on
        # item/started for fileChange items; consumed by the approval
        # bridge when codex sends item/fileChange/requestApproval. The
        # approval params don't carry the changeset, so we cache here
        # to surface a real summary in the approval prompt (quirk #4).
        self._pending_file_changes: dict[str, str] = {}
        self._restricted_proof: Optional[dict[str, Any]] = None
        self._closed = False

    def _refresh_private_home_metadata(self) -> None:
        """Re-stat the private child home; proof fields come from these facts."""
        try:
            home_stat = os.lstat(self._codex_home or "")
            config_stat = os.lstat(os.path.join(self._codex_home or "", "config.toml"))
            auth_stat = os.lstat(os.path.join(self._codex_home or "", "auth.json"))
        except OSError:
            self._private_home = 0
            self._home_mode = self._config_mode = self._auth_mode = None
            return
        self._home_mode = stat.S_IMODE(home_stat.st_mode)
        self._config_mode = stat.S_IMODE(config_stat.st_mode)
        self._auth_mode = stat.S_IMODE(auth_stat.st_mode)
        self._private_home = int(
            stat.S_ISDIR(home_stat.st_mode)
            and not stat.S_ISLNK(home_stat.st_mode)
            and self._home_mode == 0o700
            and stat.S_ISREG(config_stat.st_mode)
            and not stat.S_ISLNK(config_stat.st_mode)
            and self._config_mode == 0o600
            and stat.S_ISREG(auth_stat.st_mode)
            and not stat.S_ISLNK(auth_stat.st_mode)
            and self._auth_mode == 0o600
        )

    def _validate_restricted_boundary(self) -> None:
        """Reject incomplete dynamic-tool isolation before spawning Codex."""
        if not isinstance(self._developer_instructions, str) or not self._developer_instructions.strip():
            raise ValueError("Codex developer instructions are required in restricted mode")
        if not isinstance(self._dynamic_tools, list) or not self._dynamic_tools:
            raise ValueError("Codex dynamic tools are required in restricted mode")
        if not callable(self._dynamic_tool_handler):
            raise ValueError("Codex dynamic tool handler is required in restricted mode")
        names: set[str] = set()
        for tool in self._dynamic_tools:
            schema = tool.get("inputSchema") if isinstance(tool, dict) else None
            name = tool.get("name") if isinstance(tool, dict) else None
            if (
                not isinstance(tool, dict)
                or tool.get("type") != "function"
                or not isinstance(name, str)
                or not name
                or name in names
                or not isinstance(schema, dict)
                or schema.get("type") != "object"
                or schema.get("additionalProperties") is not False
                or not isinstance(schema.get("properties"), dict)
                or not isinstance(schema.get("required", []), list)
                or not set(schema.get("required", [])).issubset(schema["properties"])
            ):
                raise ValueError("Codex dynamic tool isolation is malformed")
            names.add(name)

    # ---------- lifecycle ----------

    def ensure_started(self) -> str:
        """Spawn the subprocess, do the initialize handshake, and start a
        thread. Returns the codex thread id. Idempotent — repeated calls
        return the same thread id."""
        if self._restrict_native_tools:
            self._validate_restricted_boundary()
        if self._thread_id is not None:
            return self._thread_id
        if self._client is None:
            self._client = self._client_factory(
                codex_bin=self._codex_bin, codex_home=self._codex_home
            )
        self._client.initialize(
            client_name="hermes",
            client_title="Hermes Agent",
            client_version=_get_hermes_version(),
            capabilities={"experimentalApi": True} if self._dynamic_tools is not None else {},
        )
        # Permission selection is intentionally NOT sent on thread/start.
        # Two reasons (live-tested against codex 0.130.0):
        #   1. `thread/start.permissions` is gated behind the experimentalApi
        #      capability on this codex version — we'd have to opt in during
        #      initialize and accept the unstable surface.
        #   2. Even with experimentalApi declared and the correct shape
        #      (`{"type": "profile", "id": "..."}`, not `{"profileId": ...}`),
        #      codex requires a matching `[permissions]` table in
        #      ~/.codex/config.toml or it fails the request with
        #      'default_permissions requires a [permissions] table'.
        # Letting codex pick its default (`:read-only` unless the user has
        # configured otherwise in their codex config.toml) is the standard
        # codex CLI workflow and avoids fighting codex's own validation.
        # Users who want a write-capable profile configure it in their
        # ~/.codex/config.toml the same way they would for any codex usage.
        params: dict[str, Any] = {"cwd": self._cwd}
        if self._developer_instructions:
            params["developerInstructions"] = self._developer_instructions
        if self._dynamic_tools is not None:
            params["dynamicTools"] = self._dynamic_tools
        if self._restrict_native_tools:
            params["environments"] = []
        result = self._client.request("thread/start", params, timeout=15)
        # Cross-fill thread.id/sessionId — different codex versions have
        # serialized this under either key. Mirrors openclaw beta.8's
        # tolerance fix so future codex drops/renames don't KeyError us
        # at handshake time.
        thread_obj = result.get("thread") or {}
        thread_id = (
            thread_obj.get("id")
            or thread_obj.get("sessionId")
            or result.get("sessionId")
            or result.get("threadId")
        )
        if not thread_id:
            raise CodexAppServerError(
                code=-32603,
                message=(
                    "codex thread/start returned no thread id "
                    f"(payload keys: {sorted(result.keys())})"
                ),
            )
        self._thread_id = thread_id
        if self._restrict_native_tools:
            self._realized_capability_sha256 = restricted_capability_digest(
                params["dynamicTools"],
                environments=params["environments"],
                restricted_config=self._restricted_config,
            )
            logger.info(
                "codex restricted thread started: dynamic_tools=%s",
                json.dumps(sorted(tool["name"] for tool in self._dynamic_tools or ()),
            )
            )
        logger.info(
            "codex app-server thread started: id=%s profile=%s cwd=%s",
            self._thread_id[:8],
            self._permission_profile,
            self._cwd,
        )
        return self._thread_id

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._active_turn_lock:
            self._active_turn_id = None
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # pragma: no cover - best-effort cleanup
                pass
            self._client = None
        self._thread_id = None
        self._realized_capability_sha256 = None
        self._restricted_proof = None
        if self._owns_codex_home and self._codex_home:
            if self._auth_source_path and self._auth_source_digest:
                try:
                    persisted = _persist_rotated_codex_auth(
                        self._codex_home,
                        self._auth_source_path,
                        self._auth_source_digest,
                        self._auth_source_account,
                    )
                except Exception:  # pragma: no cover - teardown must not raise
                    logger.exception("restricted Codex credential persistence failed")
                else:
                    if persisted:
                        self._auth_source_digest = persisted
            shutil.rmtree(self._codex_home, ignore_errors=True)

    def __enter__(self) -> "CodexAppServerSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------- interrupt ----------

    def request_interrupt(self) -> None:
        """Idempotent: signal the active turn loop to issue turn/interrupt
        and unwind. Called by AIAgent's _interrupt_requested path."""
        self._interrupt_event.set()

    def request_steer(self, text: str) -> bool:
        """Append user guidance to the active Codex turn via ``turn/steer``."""
        cleaned = str(text or "").strip()
        if not cleaned:
            return False
        with self._active_turn_lock:
            turn_id = self._active_turn_id
            thread_id = self._thread_id
            client = self._client
        if not turn_id or not thread_id or client is None:
            return False
        try:
            response = client.request(
                "turn/steer",
                {
                    "threadId": thread_id,
                    "input": [{"type": "text", "text": cleaned}],
                    "expectedTurnId": turn_id,
                },
                timeout=10,
            )
        except (CodexAppServerError, TimeoutError):
            logger.debug("turn/steer rejected for active Codex turn", exc_info=True)
            return False
        accepted_turn_id = response.get("turnId") if isinstance(response, dict) else None
        return accepted_turn_id in {None, turn_id}

    # ---------- diagnostics ----------

    def _format_error_with_stderr(
        self,
        prefix: str,
        exc: Any = "",
        *,
        tail_lines: int = _STDERR_TAIL_LINES,
    ) -> str:
        """Build a user-facing error string for codex failures.

        Appends the last few lines of codex's stderr buffer when available,
        passed through agent.redact with force=True so secrets in provider
        error responses (auth headers, query-string tokens, sk-* keys) never
        leak into chat output or trajectories. The codex CLI's own error
        text ('Internal error', 'turn/start failed: ...') is otherwise
        opaque and forces users to re-run with verbose flags to diagnose
        config / provider / auth-bridge problems.

        Use this for the generic / catch-all branches. Specific
        classifications (OAuth via _classify_oauth_failure, post-tool wedge
        watchdog) already produce a clean hint and should be used instead.
        """
        exc_str = str(exc) if exc != "" and exc is not None else ""
        base = f"{prefix}: {exc_str}" if exc_str else prefix
        if self._client is None:
            return base
        try:
            tail = self._client.stderr_tail(tail_lines)
        except Exception:  # pragma: no cover - diagnostic best-effort
            return base
        if not tail:
            return base
        joined = "\n".join(line.rstrip() for line in tail if line)
        if not joined.strip():
            return base
        redacted = redact_sensitive_text(joined, force=True)
        return f"{base}\ncodex stderr (last {len(tail)} lines):\n{redacted}"

    # ---------- per-turn ----------

    def run_turn(
        self,
        user_input: Any,
        *,
        parent_turn_id: Optional[str] = None,
        expected_capability_sha256: Optional[str] = None,
        initial_dispatches: Optional[list[dict[str, Any]]] = None,
        turn_timeout: float = 600.0,
        notification_poll_timeout: float = 0.25,
        post_tool_quiet_timeout: float = 90.0,
    ) -> TurnResult:
        """Send a user message and block until turn/completed, while
        forwarding server-initiated approval requests and projecting items
        into Hermes' messages shape.

        post_tool_quiet_timeout: if codex emits a tool completion and then
        goes quiet for this many seconds without emitting another item or
        `turn/completed`, fast-fail and mark the session for retirement.
        Mirrors openclaw beta.8's post-tool completion watchdog (#81697)
        so a wedged codex doesn't burn the full turn deadline.
        """
        # Pre-create the result so startup failures (codex subprocess can't
        # spawn, initialize handshake rejects, thread/start blows up) surface
        # the same way per-turn failures do — with a TurnResult.error string
        # the caller can render — instead of bubbling raw codex exceptions
        # up to AIAgent.run_conversation.
        result = TurnResult()
        if self._restrict_native_tools:
            try:
                self._validate_restricted_boundary()
                if (
                    not callable(self._restricted_proof_writer)
                    or not isinstance(parent_turn_id, str)
                    or _PROOF_ID.fullmatch(parent_turn_id) is None
                    or not isinstance(expected_capability_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", expected_capability_sha256) is None
                ):
                    raise ValueError("Codex restricted execution proof is unavailable")
                initial_dispatches = list(initial_dispatches or [])
                dispatch_keys = {
                    "tool", "call_id_sha256", "attempted", "completed",
                    "result_received", "success",
                }
                if len(initial_dispatches) > 16 or any(
                    not isinstance(item, dict)
                    or set(item) != dispatch_keys
                    or not isinstance(item.get("tool"), str)
                    or _PROOF_ID.fullmatch(item["tool"]) is None
                    or not isinstance(item.get("call_id_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", item["call_id_sha256"]) is None
                    or item.get("attempted") is not True
                    or any(not isinstance(item.get(key), bool) for key in (
                        "completed", "result_received", "success",
                    ))
                    or item["success"] and not (item["completed"] and item["result_received"])
                    or item["result_received"] and not item["completed"]
                    for item in initial_dispatches
                ):
                    raise ValueError("restricted dispatch proof is invalid")
            except ValueError as exc:
                result.error = str(exc)
                result.should_retire = True
                return result
        try:
            self.ensure_started()
        except (CodexAppServerError, TimeoutError) as exc:
            result.error = self._format_error_with_stderr(
                "codex app-server startup failed", exc
            )
            # Subprocess almost certainly unhealthy — retire so the next
            # turn re-spawns cleanly.
            result.should_retire = True
            self._interrupt_event.clear()
            return result
        assert self._client is not None and self._thread_id is not None
        result.thread_id = self._thread_id
        if (
            self._restrict_native_tools
            and self._realized_capability_sha256 != expected_capability_sha256
        ):
            result.error = "Codex restricted capability changed before this turn"
            result.should_retire = True
            return result

        # Do not clear here: a hard stop can arrive while ensure_started() is
        # spawning/initializing the subprocess. Honor it before launching a
        # Codex turn instead of erasing the signal.
        if self._interrupt_event.is_set():
            result.interrupted = True
            self._interrupt_event.clear()
            return result
        projector = CodexEventProjector()

        user_input_text = _coerce_turn_input_text(user_input)

        # Send turn/start with the user input. Text-only for now (codex
        # supports rich content but Hermes' text path is the common case).
        try:
            ts = self._client.request(
                "turn/start",
                {
                    "threadId": self._thread_id,
                    "input": [{"type": "text", "text": user_input_text}],
                    **({"environments": []} if self._restrict_native_tools else {}),
                },
                timeout=10,
            )
        except CodexAppServerError as exc:
            # Classify auth/refresh failures so the user gets a clear
            # `codex login` pointer instead of a raw RPC error string.
            stderr_blob = "\n".join(self._client.stderr_tail(40))
            hint = _classify_oauth_failure(exc.message, stderr_blob)
            if hint is not None:
                result.error = hint
                # Subprocess is fine on a JSON-RPC level here, but the
                # token store is broken — retire so the next turn does a
                # clean handshake (and the user has a chance to re-auth
                # via `codex login` between turns).
                result.should_retire = True
            else:
                result.error = self._format_error_with_stderr(
                    "turn/start failed", exc
                )
            self._interrupt_event.clear()
            return result
        except TimeoutError as exc:
            # turn/start hanging is a strong signal the subprocess is wedged.
            stderr_blob = "\n".join(self._client.stderr_tail(40))
            hint = _classify_oauth_failure(stderr_blob)
            result.error = hint or self._format_error_with_stderr(
                "turn/start timed out", exc
            )
            result.should_retire = True
            self._interrupt_event.clear()
            return result

        result.turn_id = (ts.get("turn") or {}).get("id")
        if self._restrict_native_tools:
            try:
                self._start_restricted_proof(
                    parent_turn_id=parent_turn_id or "",
                    child_turn_id=result.turn_id,
                    expected_capability_sha256=expected_capability_sha256 or "",
                    initial_dispatches=initial_dispatches or [],
                )
            except (ValueError, RuntimeError) as exc:
                self._issue_interrupt(result.turn_id)
                result.error = f"Codex restricted execution proof failed: {exc}"
                result.should_retire = True
                return result
        with self._active_turn_lock:
            self._active_turn_id = result.turn_id
        deadline = time.monotonic() + turn_timeout
        turn_complete = False
        # Post-tool watchdog state. last_tool_completion_at is set whenever
        # a tool-shaped item completes; if no further notification arrives
        # within post_tool_quiet_timeout and the turn hasn't completed, we
        # fast-fail and retire the session.
        last_tool_completion_at: Optional[float] = None

        while time.monotonic() < deadline and not turn_complete:
            if self._interrupt_event.is_set():
                self._issue_interrupt(result.turn_id)
                result.interrupted = True
                break

            # Detect a dead subprocess between iterations. If codex exited
            # (e.g. crashed, segfaulted, or its auth refresh thread killed
            # the process), we won't get any more notifications — bail out
            # rather than waiting for the full turn deadline.
            if not self._client.is_alive():
                stderr_blob = "\n".join(self._client.stderr_tail(60))
                hint = _classify_oauth_failure(stderr_blob)
                if hint is not None:
                    result.error = hint
                else:
                    result.error = self._format_error_with_stderr(
                        "codex app-server subprocess exited unexpectedly",
                        tail_lines=20,
                    )
                result.should_retire = True
                break

            # Post-tool watchdog: if a tool completion was the most recent
            # signal and codex has been silent past the quiet timeout, give
            # up on this turn instead of waiting for the outer deadline.
            if (
                last_tool_completion_at is not None
                and (time.monotonic() - last_tool_completion_at)
                    > post_tool_quiet_timeout
            ):
                self._issue_interrupt(result.turn_id)
                result.interrupted = True
                result.error = (
                    f"codex went silent for "
                    f"{post_tool_quiet_timeout:.0f}s after a tool result; "
                    f"retiring app-server session."
                )
                result.should_retire = True
                break

            # Drain any server-initiated requests (approvals) before
            # reading notifications, so the codex side isn't blocked.
            sreq = self._client.take_server_request(timeout=0)
            if sreq is not None:
                # Drain any pending notifications first so per-turn state
                # (e.g. _pending_file_changes for fileChange approvals) is
                # up to date when we make the approval decision. Bounded
                # to avoid starving the server-request response.
                for _ in range(8):
                    pending = self._client.take_notification(timeout=0)
                    if pending is None:
                        break
                    if not _notification_belongs_to_turn(
                        pending,
                        thread_id=self._thread_id,
                        turn_id=result.turn_id,
                    ):
                        logger.debug(
                            "ignoring foreign codex notification while draining "
                            "server request: method=%s",
                            pending.get("method"),
                        )
                        continue
                    if self._restrict_native_tools and _is_forbidden_native_item(pending):
                        self._issue_interrupt(result.turn_id)
                        result.error = "Codex native tool surface escaped containment"
                        result.should_retire = True
                        turn_complete = True
                        break
                    # Mirror the main notification-handling block below so
                    # display events surface and stay in step with projector
                    # state. Without this, item/started / item/completed
                    # events drained as part of the approval-roundtrip
                    # preamble are projected into messages but never reach
                    # the tool-progress display, silently hiding tool
                    # bubbles around approvals.
                    if self._on_event is not None:
                        try:
                            self._on_event(pending)
                        except Exception:  # pragma: no cover - display callback
                            logger.debug(
                                "on_event callback raised", exc_info=True
                            )
                    _apply_token_usage_notification(result, pending)
                    _apply_compaction_notification(result, pending)
                    self._track_pending_file_change(pending)
                    proj = projector.project(pending)
                    if proj.messages:
                        result.projected_messages.extend(proj.messages)
                    if proj.is_tool_iteration:
                        result.tool_iterations += 1
                        last_tool_completion_at = time.monotonic()
                    if proj.final_text is not None:
                        result.final_text = proj.final_text
                        if _has_turn_aborted_marker(proj.final_text):
                            turn_complete = True
                            result.interrupted = True
                            result.error = (
                                result.error
                                or "codex reported turn_aborted"
                            )
                self._handle_server_request(sreq)
                # Activity counts as live signal — reset the post-tool
                # quiet timer so an approval round-trip doesn't trip it.
                last_tool_completion_at = None
                continue

            note = self._client.take_notification(
                timeout=notification_poll_timeout
            )
            if note is None:
                continue

            method = note.get("method", "")
            if not _notification_belongs_to_turn(
                note,
                thread_id=self._thread_id,
                turn_id=result.turn_id,
            ):
                logger.debug(
                    "ignoring foreign codex notification: method=%s", method
                )
                continue

            if self._restrict_native_tools and _is_forbidden_native_item(note):
                self._issue_interrupt(result.turn_id)
                result.error = "Codex native tool surface escaped containment"
                result.should_retire = True
                break

            if self._on_event is not None:
                try:
                    self._on_event(note)
                except Exception:  # pragma: no cover - display callback
                    logger.debug("on_event callback raised", exc_info=True)

            _apply_token_usage_notification(result, note)
            _apply_compaction_notification(result, note)

            # Track in-progress fileChange items so the approval bridge
            # can surface a real change summary when codex requests
            # approval (the approval params themselves don't carry the
            # changeset). Quirk #4 fix.
            self._track_pending_file_change(note)

            # Project into messages
            projection = projector.project(note)
            if projection.messages:
                result.projected_messages.extend(projection.messages)
            if projection.is_tool_iteration:
                result.tool_iterations += 1
                # Arm/refresh the post-tool quiet watchdog whenever a
                # tool-shaped item completes.
                last_tool_completion_at = time.monotonic()
            else:
                # Any non-tool projected activity (assistant message,
                # status update, etc.) means codex is still producing
                # output — clear the quiet timer so we don't fast-fail.
                if projection.messages or projection.final_text is not None:
                    last_tool_completion_at = None
            if projection.final_text is not None:
                # Codex can emit multiple agentMessage items in one turn
                # (e.g. partial then final). Take the last one as canonical.
                result.final_text = projection.final_text
                # Some codex builds tear a turn down by emitting a
                # `<turn_aborted>` marker in the agent message text and
                # never sending turn/completed. Treat the marker itself
                # as terminal so we don't burn the full deadline.
                if _has_turn_aborted_marker(projection.final_text):
                    turn_complete = True
                    result.interrupted = True
                    result.error = (
                        result.error or "codex reported turn_aborted"
                    )

            if method == "turn/completed":
                turn_complete = True
                turn_status = (
                    (note.get("params") or {}).get("turn") or {}
                ).get("status")
                if turn_status and turn_status not in {"completed", "interrupted"}:
                    err_obj = (
                        (note.get("params") or {}).get("turn") or {}
                    ).get("error")
                    if err_obj:
                        err_msg = _format_responses_error(err_obj, str(turn_status))
                        # If the turn failed for an auth/refresh reason,
                        # rewrite the error into a re-auth hint AND mark
                        # the session for retirement.
                        stderr_blob = "\n".join(
                            self._client.stderr_tail(40)
                        )
                        hint = _classify_oauth_failure(err_msg, stderr_blob)
                        if hint is not None:
                            result.error = hint
                            result.should_retire = True
                        else:
                            result.error = self._format_error_with_stderr(
                                f"turn ended status={turn_status}", err_msg
                            )

        if (
            not turn_complete
            and not result.interrupted
            and result.final_text
            and result.error is None
        ):
            logger.warning(
                "codex app-server turn reached deadline after a completed "
                "assistant message but before turn/completed; accepting "
                "the assistant text as the terminal response"
            )
            turn_complete = True

        if not turn_complete and not result.interrupted:
            # Hit the deadline. Issue interrupt to stop wasted compute, and
            # tell the caller to retire the session — a turn that never
            # finished is a strong sign codex is wedged in a way the next
            # turn shouldn't inherit.
            self._issue_interrupt(result.turn_id)
            result.interrupted = True
            if not result.error:
                result.error = self._format_error_with_stderr(
                    f"turn timed out after {turn_timeout}s"
                )
            result.should_retire = True

        with self._active_turn_lock:
            self._active_turn_id = None
        self._interrupt_event.clear()
        if self._restricted_proof is not None:
            self._write_restricted_proof(
                turn_completed=1,
                turn_success=int(turn_complete and not result.error and not result.interrupted),
            )
        return result

    def _start_restricted_proof(
        self,
        *,
        parent_turn_id: str,
        child_turn_id: Any,
        expected_capability_sha256: str,
        initial_dispatches: list[dict[str, Any]],
    ) -> None:
        self._refresh_private_home_metadata()
        invocation_id = os.environ.get("INVOCATION_ID", "")
        raw_main_pid = os.environ.get("MAINPID", "")
        gateway_pid = os.getpid()
        gateway_main_pid = (
            int(raw_main_pid)
            if raw_main_pid.isdigit() and int(raw_main_pid) > 0
            else gateway_pid
        )
        child_pid = getattr(getattr(self._client, "_proc", None), "pid", None)
        identifiers = (parent_turn_id, invocation_id, self._thread_id, child_turn_id)
        if (
            any(not isinstance(value, str) or _PROOF_ID.fullmatch(value) is None for value in identifiers)
            or not isinstance(child_pid, int)
            or child_pid <= 0
            or self._realized_capability_sha256 != expected_capability_sha256
            or self._private_home != 1
            or self._home_mode != 0o700
            or self._config_mode != 0o600
            or self._auth_mode != 0o600
        ):
            raise ValueError("turn identity or capability binding is invalid")
        created_at = time.time()
        self._restricted_proof = {
            "parent_turn_id": parent_turn_id,
            "proof_type": "restricted_codex_execution",
            "execution_version": 1,
            "invocation_id": invocation_id,
            "gateway_pid": gateway_pid,
            "gateway_main_pid": gateway_main_pid,
            "runtime": "restricted_codex",
            "child_pid": child_pid,
            "child_thread_id": self._thread_id,
            "child_turn_id": child_turn_id,
            "sandbox_mode": "read-only",
            "approval_policy": "never",
            "network_access": 0,
            "private_home": self._private_home,
            "home_mode": self._home_mode,
            "config_mode": self._config_mode,
            "auth_mode": self._auth_mode,
            "realized_capability_sha256": self._realized_capability_sha256,
            "expected_capability_sha256": expected_capability_sha256,
            "dispatches": [dict(item) for item in initial_dispatches],
            "turn_completed": 0,
            "turn_success": 0,
            "created_at": created_at,
            "updated_at": created_at,
        }
        self._write_restricted_proof()

    def _write_restricted_proof(self, **changes: Any) -> None:
        if self._restricted_proof is None or not callable(self._restricted_proof_writer):
            raise RuntimeError("proof writer is unavailable")
        self._restricted_proof.update(changes)
        self._restricted_proof["updated_at"] = max(
            time.time(), self._restricted_proof["created_at"]
        )
        dispatches = self._restricted_proof["dispatches"]
        row = {key: value for key, value in self._restricted_proof.items() if key != "dispatches"}
        row.update({
            "dispatches_json": json.dumps(dispatches, sort_keys=True, separators=(",", ":")),
            "dispatch_attempted": int(bool(dispatches)),
            "dispatch_completed": int(bool(dispatches) and all(item["completed"] for item in dispatches)),
            "result_received": int(bool(dispatches) and all(item["result_received"] for item in dispatches)),
            "dispatch_success": int(bool(dispatches) and all(item["success"] for item in dispatches)),
        })
        self._restricted_proof_writer(row)

    def invalidate_restricted_proof(self) -> bool:
        """Make the just-finished row ineligible before another runtime answers."""
        if self._restricted_proof is None:
            return False
        self._write_restricted_proof(turn_completed=1, turn_success=0)
        self._restricted_proof = None
        return True

    def compact_thread(
        self,
        *,
        turn_timeout: float = 600.0,
        notification_poll_timeout: float = 0.25,
    ) -> TurnResult:
        """Trigger Codex-native history compaction for the current thread.

        `thread/compact/start` returns immediately; the actual compaction
        progress streams through the same turn/item notifications as a normal
        turn. We wait for the matching `turn/completed` so callers can treat a
        successful return as a completed compaction boundary.
        """
        result = TurnResult()
        try:
            self.ensure_started()
        except (CodexAppServerError, TimeoutError) as exc:
            result.error = self._format_error_with_stderr(
                "codex app-server startup failed", exc
            )
            result.should_retire = True
            return result

        assert self._client is not None and self._thread_id is not None
        result.thread_id = self._thread_id
        self._interrupt_event.clear()
        projector = CodexEventProjector()

        try:
            self._client.request(
                "thread/compact/start",
                {"threadId": self._thread_id},
                timeout=10,
            )
        except CodexAppServerError as exc:
            stderr_blob = "\n".join(self._client.stderr_tail(40))
            hint = _classify_oauth_failure(exc.message, stderr_blob)
            if hint is not None:
                result.error = hint
                result.should_retire = True
            else:
                result.error = self._format_error_with_stderr(
                    "thread/compact/start failed", exc
                )
            return result
        except TimeoutError as exc:
            stderr_blob = "\n".join(self._client.stderr_tail(40))
            hint = _classify_oauth_failure(stderr_blob)
            result.error = hint or self._format_error_with_stderr(
                "thread/compact/start timed out", exc
            )
            result.should_retire = True
            return result

        deadline = time.monotonic() + turn_timeout
        turn_complete = False

        while time.monotonic() < deadline and not turn_complete:
            if self._interrupt_event.is_set():
                self._issue_interrupt(result.turn_id)
                result.interrupted = True
                break

            if not self._client.is_alive():
                stderr_blob = "\n".join(self._client.stderr_tail(60))
                hint = _classify_oauth_failure(stderr_blob)
                if hint is not None:
                    result.error = hint
                else:
                    result.error = self._format_error_with_stderr(
                        "codex app-server subprocess exited unexpectedly",
                        tail_lines=20,
                    )
                result.should_retire = True
                break

            sreq = self._client.take_server_request(timeout=0)
            if sreq is not None:
                self._handle_server_request(sreq)
                continue

            note = self._client.take_notification(
                timeout=notification_poll_timeout
            )
            if note is None:
                continue

            method = note.get("method", "")
            observed_thread_id, observed_turn_id = _notification_scope_ids(note)
            if result.turn_id is None:
                if method == "turn/started":
                    if (
                        observed_thread_id is not None
                        and str(observed_thread_id) != str(self._thread_id)
                    ):
                        logger.debug(
                            "ignoring foreign compact turn/started: thread=%s",
                            observed_thread_id,
                        )
                        continue
                    if observed_turn_id is None:
                        logger.debug(
                            "ignoring compact turn/started without a turn id"
                        )
                        continue
                    result.turn_id = str(observed_turn_id)
                elif observed_turn_id is not None or method in {
                    "item/completed",
                    "turn/completed",
                }:
                    # thread/compact/start does not return a turn id. Until the
                    # new turn/started arrives, any terminal/projectable event
                    # is stale or cannot be safely attributed to this compaction.
                    logger.debug(
                        "ignoring codex notification before compact turn start: "
                        "method=%s",
                        method,
                    )
                    continue

            if not _notification_belongs_to_turn(
                note,
                thread_id=self._thread_id,
                turn_id=result.turn_id,
            ):
                logger.debug(
                    "ignoring foreign codex notification: method=%s", method
                )
                continue

            if self._on_event is not None:
                try:
                    self._on_event(note)
                except Exception:  # pragma: no cover - display callback
                    logger.debug("on_event callback raised", exc_info=True)

            _apply_token_usage_notification(result, note)
            _apply_compaction_notification(result, note)
            self._track_pending_file_change(note)

            projection = projector.project(note)
            if projection.messages:
                result.projected_messages.extend(projection.messages)
            if projection.is_tool_iteration:
                result.tool_iterations += 1
            if projection.final_text is not None:
                result.final_text = projection.final_text
                if _has_turn_aborted_marker(projection.final_text):
                    turn_complete = True
                    result.interrupted = True
                    result.error = (
                        result.error or "codex reported turn_aborted"
                    )

            if method == "turn/started":
                turn_obj = (note.get("params") or {}).get("turn") or {}
                result.turn_id = turn_obj.get("id") or result.turn_id
            elif method == "turn/completed":
                turn_complete = True
                turn_obj = (note.get("params") or {}).get("turn") or {}
                result.turn_id = turn_obj.get("id") or result.turn_id
                turn_status = turn_obj.get("status")
                if turn_status == "interrupted":
                    result.interrupted = True
                    result.error = result.error or "compact turn interrupted"
                elif turn_status and turn_status != "completed":
                    err_obj = turn_obj.get("error")
                    err_msg = _format_responses_error(err_obj, str(turn_status))
                    stderr_blob = "\n".join(self._client.stderr_tail(40))
                    hint = _classify_oauth_failure(err_msg, stderr_blob)
                    if hint is not None:
                        result.error = hint
                        result.should_retire = True
                    else:
                        result.error = self._format_error_with_stderr(
                            f"compact turn ended status={turn_status}",
                            err_msg,
                        )

        if not turn_complete and not result.interrupted:
            self._issue_interrupt(result.turn_id)
            result.interrupted = True
            if not result.error:
                result.error = self._format_error_with_stderr(
                    f"compact turn timed out after {turn_timeout}s"
                )
            result.should_retire = True

        return result

    # ---------- internals ----------

    def _issue_interrupt(self, turn_id: Optional[str]) -> None:
        if self._client is None or self._thread_id is None or turn_id is None:
            return
        try:
            self._client.request(
                "turn/interrupt",
                {"threadId": self._thread_id, "turnId": turn_id},
                timeout=5,
            )
        except CodexAppServerError as exc:
            # "no active turn to interrupt" is fine — already done.
            logger.debug("turn/interrupt non-fatal: %s", exc)
        except TimeoutError:
            logger.warning("turn/interrupt timed out")

    def _handle_server_request(self, req: dict) -> None:
        """Translate a codex server request (approval) into Hermes' approval
        flow, then send the response.

        Method names verified live against codex 0.130.0 (Apr 2026):
          item/commandExecution/requestApproval — exec approvals
          item/fileChange/requestApproval       — apply_patch approvals
          item/permissions/requestApproval      — permissions changes
                                                  (we decline; user controls
                                                  permission profile in
                                                  ~/.codex/config.toml).
        """
        if self._client is None:
            return
        method = req.get("method", "")
        rid = req.get("id")
        params = req.get("params") or {}

        if method == "item/tool/call":
            self._respond_dynamic_tool_call(rid, params)
        elif self._restrict_native_tools and method in {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
            "item/permissions/requestApproval",
        }:
            # These requests prove a native surface escaped containment.
            # Decline regardless of inherited routing or approval callbacks.
            self._client.respond(rid, {"decision": "decline"})
        elif self._restrict_native_tools and method == "mcpServer/elicitation/request":
            self._client.respond(
                rid, {"action": "decline", "content": None, "_meta": None}
            )
        elif method == "item/commandExecution/requestApproval":
            decision = self._decide_exec_approval(params)
            self._client.respond(rid, {"decision": decision})
        elif method == "item/fileChange/requestApproval":
            decision = self._decide_apply_patch_approval(params)
            self._client.respond(rid, {"decision": decision})
        elif method == "item/permissions/requestApproval":
            # Codex sometimes asks to escalate permissions mid-turn. We
            # always decline — the user already chose their permission
            # profile in ~/.codex/config.toml and surprise escalations
            # shouldn't be silently accepted.
            self._client.respond(rid, {"decision": "decline"})
        elif method == "mcpServer/elicitation/request":
            # Codex's MCP layer asks the user for structured input on
            # behalf of an MCP server (e.g. tool-call confirmation,
            # OAuth, form data). For our own hermes-tools callback we
            # auto-accept — the user already approved Hermes' tools
            # by enabling the runtime, and we never expose anything
            # codex's built-in shell can't already do. For other MCP
            # servers we decline so the user explicitly opts in via
            # codex's own auth flow.
            server_name = params.get("serverName") or ""
            if server_name == "hermes-tools":
                self._client.respond(
                    rid,
                    {"action": "accept", "content": None, "_meta": None},
                )
            else:
                self._client.respond(
                    rid,
                    {"action": "decline", "content": None, "_meta": None},
                )
        else:
            # Unknown server request — codex can extend this surface. Reject
            # cleanly so codex doesn't hang waiting for us.
            logger.warning("Unknown codex server request: %s", method)
            self._client.respond_error(
                rid, code=-32601, message=f"Unsupported method: {method}"
            )

    def _respond_dynamic_tool_call(self, request_id: Any, params: Any) -> None:
        """Dispatch one registered dynamic tool call, otherwise fail closed."""
        if self._client is None:
            return
        failure = {
            "success": False,
            "contentItems": [{"type": "inputText", "text": "Tool call unavailable."}],
        }
        if (
            not self._restrict_native_tools
            or not isinstance(params, dict)
            or params.get("threadId") != self._thread_id
            or params.get("turnId") != self._active_turn_id
        ):
            self._client.respond(request_id, failure)
            return
        call_id = params.get("callId")
        tool_name = params.get("tool")
        arguments = params.get("arguments")
        allowed = {
            tool.get("name")
            for tool in self._dynamic_tools or ()
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        }
        if (
            not isinstance(call_id, str)
            or not call_id
            or call_id in self._dynamic_call_ids
            or not isinstance(tool_name, str)
            or tool_name not in allowed
            or not isinstance(arguments, dict)
            or self._dynamic_tool_handler is None
        ):
            self._client.respond(request_id, failure)
            return
        self._dynamic_call_ids.add(call_id)
        dispatch: Optional[dict[str, Any]] = None
        if self._restricted_proof is not None:
            dispatches = self._restricted_proof["dispatches"]
            if len(dispatches) >= 16:
                self._client.respond(request_id, failure)
                return
            dispatch = restricted_dispatch_record(
                tool_name, call_id, completed=False, result_received=False, success=False,
            )
            dispatches.append(dispatch)
            self._write_restricted_proof()
        try:
            output = self._dynamic_tool_handler(tool_name, arguments, call_id)
        except Exception:
            logger.warning("Codex dynamic tool dispatch failed: %s", tool_name)
            self._client.respond(request_id, failure)
            if dispatch is not None:
                dispatch["completed"] = True
                self._write_restricted_proof()
            return
        if dispatch is not None:
            dispatch["result_received"] = True
        self._client.respond(
            request_id,
            {
                "success": True,
                "contentItems": [{"type": "inputText", "text": str(output)}],
            },
        )
        if dispatch is not None:
            dispatch.update(completed=True, success=True)
            self._write_restricted_proof()

    def _decide_exec_approval(self, params: dict) -> str:
        """Decide a Codex exec approval request.

        This is protocol-level routing only — it carries NO Hermes
        approval-mode/timeout logic. The Hermes-side resolution happens
        upstream: ``agent/codex_runtime.py`` derives
        ``auto_approve_exec`` from the canonical
        ``tools.approval.is_approval_bypass_active()`` (which reads
        ``approvals.mode`` via ``tools.approval._get_approval_mode``),
        and ``self._approval_callback`` itself runs the shared approval
        gate (mode + ``approvals.timeout``) in ``tools/approval.py``.
        Keep it that way — do not re-read approval config here.
        """
        if self._routing.auto_approve_exec:
            return "accept"
        command = params.get("command") or ""
        # Codex's CommandExecutionRequestApprovalParams has cwd as Optional —
        # fall back to the session's cwd when codex doesn't include it so the
        # approval prompt is never empty (quirk #10 fix).
        cwd = params.get("cwd") or self._cwd or "<unknown>"
        reason = params.get("reason")
        description = f"Codex requests exec in {cwd}"
        if reason:
            description += f" — {reason}"
        if self._approval_callback is not None:
            try:
                choice = self._approval_callback(
                    command, description, allow_permanent=False
                )
                return _approval_choice_to_codex_decision(choice)
            except Exception:
                logger.exception("approval_callback raised on exec request")
                return "decline"
        return "decline"  # fail-closed when no callback wired

    def _decide_apply_patch_approval(self, params: dict) -> str:
        """Decide a Codex apply_patch approval request.

        Protocol-level routing only; Hermes approval-mode/timeout
        resolution is delegated to ``tools/approval.py`` upstream — see
        the docstring on ``_decide_exec_approval``.
        """
        if self._routing.auto_approve_apply_patch:
            return "accept"
        if self._approval_callback is not None:
            # FileChangeRequestApprovalParams gives us reason + grantRoot.
            # The actual changeset lives on the corresponding fileChange
            # item which the projector has already cached for us — look it
            # up by item_id so the user sees what's actually changing.
            reason = params.get("reason")
            grant_root = params.get("grantRoot")
            item_id = params.get("itemId") or ""
            change_summary = self._lookup_pending_file_change(item_id)
            description_parts = []
            if reason:
                description_parts.append(reason)
            if change_summary:
                description_parts.append(change_summary)
            if grant_root:
                description_parts.append(f"grants write to {grant_root}")
            description = (
                "; ".join(description_parts)
                if description_parts
                else "Codex requests to apply a patch"
            )
            command_label = (
                f"apply_patch: {change_summary}" if change_summary
                else f"apply_patch: {reason}" if reason
                else "apply_patch"
            )
            try:
                choice = self._approval_callback(
                    command_label,
                    description,
                    allow_permanent=False,
                )
                return _approval_choice_to_codex_decision(choice)
            except Exception:
                logger.exception("approval_callback raised on apply_patch")
                return "decline"
        return "decline"

    def _track_pending_file_change(self, note: dict) -> None:
        """Maintain self._pending_file_changes from item/started + item/completed
        notifications. Lets the apply_patch approval prompt show what's
        actually changing — codex's approval params don't carry the data."""
        method = note.get("method", "")
        params = note.get("params") or {}
        item = params.get("item") or {}
        if item.get("type") != "fileChange":
            return
        item_id = item.get("id") or ""
        if not item_id:
            return
        if method == "item/started":
            changes = item.get("changes") or []
            if not changes:
                self._pending_file_changes[item_id] = "1 change pending"
                return
            kinds: dict[str, int] = {}
            paths: list[str] = []
            for ch in changes:
                if not isinstance(ch, dict):
                    continue
                kind = (ch.get("kind") or {}).get("type") or "update"
                kinds[kind] = kinds.get(kind, 0) + 1
                p = ch.get("path") or ""
                if p:
                    paths.append(p)
            counts = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
            preview = ", ".join(paths[:3])
            if len(paths) > 3:
                preview += f", +{len(paths) - 3} more"
            self._pending_file_changes[item_id] = (
                f"{counts}: {preview}" if preview else counts
            )
        elif method == "item/completed":
            self._pending_file_changes.pop(item_id, None)

    def _lookup_pending_file_change(self, item_id: str) -> Optional[str]:
        """Look up an in-progress fileChange item by id and summarize its
        changes for the approval prompt. Returns None when we don't have
        the item cached (e.g. approval arrived before item/started, or
        fileChange item content not tracked yet)."""
        if not item_id:
            return None
        cached = self._pending_file_changes.get(item_id)
        if not cached:
            return None
        return cached


def _apply_token_usage_notification(result: TurnResult, note: dict) -> None:
    """Capture Codex app-server token usage updates for caller accounting.

    Codex does not put token usage on turn/completed. It emits a separate
    thread/tokenUsage/updated notification containing cumulative totals and
    the latest turn breakdown.
    """
    if not isinstance(note, dict) or note.get("method") != "thread/tokenUsage/updated":
        return
    params = note.get("params") or {}
    token_usage = params.get("tokenUsage") or {}
    if not isinstance(token_usage, dict):
        return
    last = token_usage.get("last")
    total = token_usage.get("total")
    if isinstance(last, dict):
        result.token_usage_last = dict(last)
    if isinstance(total, dict):
        result.token_usage_total = dict(total)
    window = token_usage.get("modelContextWindow")
    if isinstance(window, int) and window > 0:
        result.model_context_window = window


def _apply_compaction_notification(result: TurnResult, note: dict) -> None:
    """Capture Codex-native context compaction boundaries.

    Recent app-server builds expose compaction as a ContextCompaction item.
    Older builds also emit the deprecated thread/compacted notification. Both
    mean the underlying Codex thread history has been compacted.
    """
    if not isinstance(note, dict):
        return
    method = note.get("method") or ""
    params = note.get("params") or {}
    if not isinstance(params, dict):
        return

    if method == "thread/compacted":
        result.compacted = True
        result.thread_id = params.get("threadId") or result.thread_id
        result.turn_id = params.get("turnId") or result.turn_id
        return

    if method not in {"item/started", "item/completed"}:
        return

    item = params.get("item") or {}
    if not isinstance(item, dict) or item.get("type") != "contextCompaction":
        return

    result.compacted = True
    result.thread_id = params.get("threadId") or result.thread_id
    result.turn_id = params.get("turnId") or result.turn_id


def _approval_choice_to_codex_decision(choice: str) -> str:
    """Map Hermes approval choices onto codex's CommandExecutionApprovalDecision
    / FileChangeApprovalDecision wire values.

    Hermes returns 'once', 'session', 'always', or 'deny'.
    Codex expects 'accept', 'acceptForSession', 'decline', or 'cancel'
    (verified against codex-rs/app-server-protocol/src/protocol/v2/item.rs
    on codex 0.130.0).

    This mapping is Codex-protocol-semantic and intentionally lives here,
    NOT in tools/approval.py: the Hermes approval mode/timeout resolution
    and the choice itself come from the shared core (tools/approval.py);
    only the wire-value translation is local.
    """
    if choice in {"once",}:
        return "accept"
    if choice in {"session", "always"}:
        return "acceptForSession"
    # "deny" and "timeout" both map to decline — codex has no wire value for
    # "prompt expired"; the Hermes-side messaging already distinguishes them.
    return "decline"


def _has_turn_aborted_marker(text: str) -> bool:
    """Return True if `text` contains any of the raw markers codex uses
    to signal a turn was aborted without emitting `turn/completed`.

    Codex emits `<turn_aborted>` (and sometimes `<turn_aborted/>`) as raw
    text inside agentMessage items when an interrupt or upstream error
    tears the turn down before the normal completion path fires. Mirrors
    openclaw beta.8's terminal-marker fix so we don't burn the full turn
    deadline waiting for a turn/completed that never comes.
    """
    if not text:
        return False
    for marker in _TURN_ABORTED_MARKERS:
        if marker in text:
            return True
    return False


def _get_hermes_version() -> str:
    """Best-effort Hermes version string for codex's userAgent line."""
    try:
        from importlib.metadata import version

        return version("hermes-agent")
    except Exception:  # pragma: no cover
        return "0.0.0"
