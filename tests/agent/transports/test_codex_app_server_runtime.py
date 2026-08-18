"""Tests for the optional codex app-server runtime gate.

These are unit tests for the api_mode rewriter and the wire-level transport
module. They do NOT require the `codex` CLI to be installed — that's
covered by a separate live test gated on `codex --version`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_cli.runtime_provider import (
    _VALID_API_MODES,
    _maybe_apply_codex_app_server_runtime,
)


class TestApiModeRegistration:
    """The new api_mode must be registered or downstream parsing rejects it."""

    def test_codex_app_server_is_a_valid_api_mode(self) -> None:
        assert "codex_app_server" in _VALID_API_MODES

    def test_existing_api_modes_still_present(self) -> None:
        # Regression guard: don't accidentally delete other api_modes when
        # touching this set.
        for mode in (
            "chat_completions",
            "codex_responses",
            "anthropic_messages",
            "bedrock_converse",
        ):
            assert mode in _VALID_API_MODES


class TestMaybeApplyCodexAppServerRuntime:
    """The opt-in helper that rewrites api_mode → codex_app_server."""

    @pytest.mark.parametrize(
        "model_cfg",
        [
            None,
            {},
            {"openai_runtime": ""},
            {"openai_runtime": "auto"},
            {"openai_runtime": "AUTO"},
            {"other_key": "codex_app_server"},  # wrong key
        ],
    )
    def test_default_off_for_openai(self, model_cfg) -> None:
        """Default behavior is preserved when the flag is unset/auto."""
        got = _maybe_apply_codex_app_server_runtime(
            provider="openai", api_mode="chat_completions", model_cfg=model_cfg
        )
        assert got == "chat_completions"

    def test_opt_in_rewrites_openai(self) -> None:
        got = _maybe_apply_codex_app_server_runtime(
            provider="openai",
            api_mode="chat_completions",
            model_cfg={"openai_runtime": "codex_app_server"},
        )
        assert got == "codex_app_server"



    @pytest.mark.parametrize(
        "provider",
        [
            "anthropic",
            "openrouter",
            "xai",
            "qwen-oauth",
            "opencode-zen",
            "bedrock",
            "",
        ],
    )
    def test_other_providers_never_rerouted(self, provider) -> None:
        """Non-OpenAI providers MUST NOT be rerouted even with the flag set —
        codex's app-server can only run OpenAI/Codex auth flows."""
        got = _maybe_apply_codex_app_server_runtime(
            provider=provider,
            api_mode="anthropic_messages",
            model_cfg={"openai_runtime": "codex_app_server"},
        )
        assert got == "anthropic_messages", (
            f"provider={provider!r} should not be rerouted to codex_app_server"
        )


class TestCodexAppServerModule:
    """Module-surface tests for the JSON-RPC speaker. Don't require codex CLI."""




    def test_check_binary_handles_missing_executable(self) -> None:
        from agent.transports.codex_app_server import check_codex_binary

        ok, msg = check_codex_binary(codex_bin="/nonexistent/codex/binary/path")
        assert ok is False
        assert "not found" in msg.lower() or "no such" in msg.lower()

    def test_codex_error_class_is_runtimeerror(self) -> None:
        from agent.transports.codex_app_server import CodexAppServerError

        err = CodexAppServerError(code=-32600, message="boom")
        assert isinstance(err, RuntimeError)
        assert "boom" in str(err)
        assert "-32600" in str(err)


class TestLegalAssistantChildSchema:
    @staticmethod
    def _registered_tools(surface="teams"):
        from tools.mcp_tool import mcp_prefixed_tool_name

        catalog = {
            "selected-alpha": ["tool_1", "tool_2", "tool_3", "tool_4"],
            "selected-beta": ["tool_5"],
            "selected-gamma": ["tool_6", "tool_7", "tool_8"],
            "selected-delta": ["tool_9", "tool_10"],
        }
        toolsets = list(catalog) if surface == "desktop" else list(catalog)[:3]
        tools, registrations = [], {}
        for server in toolsets:
            for alias in catalog[server]:
                registered = mcp_prefixed_tool_name(server, alias)
                registrations[registered] = server
                tools.append({"type": "function", "function": {
                    "name": registered, "description": alias, "parameters": {
                        "type": "object", "properties": {"query": {"type": "string"}},
                        "required": [], "additionalProperties": False,
                    },
                }})
        return toolsets, tools, registrations

    @pytest.mark.parametrize(("surface", "count"), [("teams", 8), ("desktop", 10)])
    def test_selected_mcp_surface_becomes_dynamic_schemas(self, monkeypatch, surface, count):
        import agent.codex_runtime as runtime
        import model_tools
        import tools.mcp_tool as mcp_tool

        toolsets, raw_tools, registrations = self._registered_tools(surface)
        requested = []
        monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kwargs: requested.append(kwargs["enabled_toolsets"]) or raw_tools)
        monkeypatch.setattr(mcp_tool, "_mcp_tool_server_names", registrations)
        agent = SimpleNamespace(
            _cached_system_prompt="Canonical cached Legal Assistant prompt.",
            enabled_toolsets=toolsets,
            disabled_toolsets=[],
            _legal_assistant_containment=True,
        )

        prompt, dynamic_tools, targets, fields, origins = runtime._legal_assistant_codex_child_spec(agent)

        assert prompt == agent._cached_system_prompt
        assert len(dynamic_tools) == count
        assert {tool["name"] for tool in dynamic_tools} == set(targets)
        assert all(tool["inputSchema"]["additionalProperties"] is False for tool in dynamic_tools)
        assert set(targets) == set(fields) == {tool["name"] for tool in dynamic_tools}
        assert requested == [toolsets]
        assert origins == frozenset()

    def test_missing_prompt_blocks_before_schema_lookup(self, monkeypatch):
        import agent.codex_runtime as runtime
        import model_tools

        called = []
        monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **_kwargs: called.append(True))
        agent = SimpleNamespace(
            _cached_system_prompt="",
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            _legal_assistant_containment=True,
        )
        with pytest.raises(ValueError, match="instructions are missing"):
            runtime._legal_assistant_codex_child_spec(agent)
        assert called == []

    @pytest.mark.parametrize("mutation", ["permissive", "unapproved", "unknown_alias", "duplicate"])
    def test_bad_or_unapproved_schema_fails_closed(self, monkeypatch, mutation):
        import agent.codex_runtime as runtime
        import model_tools
        import tools.mcp_tool as mcp_tool

        _toolsets, raw_tools, registrations = self._registered_tools()
        if mutation == "permissive":
            raw_tools[0]["function"]["parameters"]["additionalProperties"] = True
        elif mutation == "unapproved":
            registrations[raw_tools[0]["function"]["name"]] = "outlook"
        elif mutation == "unknown_alias":
            original = raw_tools[0]["function"]["name"]
            raw_tools[0]["function"]["name"] = original.rsplit("__", 1)[0] + "__unknown"
            registrations[raw_tools[0]["function"]["name"]] = registrations.pop(original)
        else:
            raw_tools.append(raw_tools[0])
        monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **_kwargs: raw_tools)
        monkeypatch.setattr(mcp_tool, "_mcp_tool_server_names", registrations)
        agent = SimpleNamespace(
            _cached_system_prompt="Canonical cached Legal Assistant prompt.",
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            disabled_toolsets=[],
            _legal_assistant_containment=True,
        )
        with pytest.raises(ValueError):
            runtime._legal_assistant_codex_child_spec(agent)

    def test_duplicate_or_foreign_toolsets_do_not_prove_isolation(self):
        import agent.codex_runtime as runtime

        agent = SimpleNamespace(
            _cached_system_prompt="Canonical cached Legal Assistant prompt.",
            enabled_toolsets=["selected-alpha", "selected-alpha", "selected-gamma"],
            _legal_assistant_containment=True,
        )
        with pytest.raises(ValueError, match="toolset isolation"):
            runtime._legal_assistant_codex_child_spec(agent)

    def test_sibling_codex_profile_does_not_activate_legal_containment(self):
        import agent.codex_runtime as runtime

        sibling = SimpleNamespace(
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            _legal_assistant_containment=False,
        )
        assert runtime._is_legal_assistant_codex_child(sibling) is False

    def test_exact_servers_require_the_explicit_default_off_marker(self, monkeypatch):
        import agent.codex_runtime as runtime
        import hermes_cli.config as config_mod

        agent = SimpleNamespace(
            enabled_toolsets=["selected-alpha", "selected-gamma"],
        )
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {"agent": {}})
        assert runtime._is_legal_assistant_codex_child(agent) is False
        monkeypatch.setattr(
            config_mod,
            "load_config_readonly",
            lambda: {"agent": {"codex_legal_assistant_containment": True}},
        )
        assert runtime._is_legal_assistant_codex_child(agent) is True

    def test_desktop_legal_session_uses_the_same_containment(self):
        import agent.codex_runtime as runtime

        agent = SimpleNamespace(
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            _legal_assistant_containment=True,
            platform="desktop",
        )
        assert runtime._is_legal_assistant_codex_child(agent) is True

    def test_marker_with_toolset_drift_blocks_before_session_creation(self):
        import agent.codex_runtime as runtime

        agent = SimpleNamespace(
            enabled_toolsets=["selected-alpha"],
            _legal_assistant_containment=True,
            platform="desktop",
        )
        result = runtime.run_codex_app_server_turn(
            agent,
            user_message="hello",
            original_user_message="hello",
            messages=[],
            effective_task_id="test",
        )
        assert result["completed"] is False
        assert "containment blocked" in result["final_response"]
        assert not hasattr(agent, "_codex_session")

    def test_reused_legal_session_revalidates_before_turn_start(self):
        import agent.codex_runtime as runtime

        calls = []
        existing_session = SimpleNamespace(
            run_turn=lambda **_kwargs: calls.append(True),
        )
        agent = SimpleNamespace(
            _cached_system_prompt="",
            _codex_session=existing_session,
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            _legal_assistant_containment=True,
        )

        result = runtime.run_codex_app_server_turn(
            agent,
            user_message="hello",
            original_user_message="hello",
            messages=[],
            effective_task_id="test",
        )

        assert result["completed"] is False
        assert "instructions are missing" in result["error"]
        assert calls == []
        assert agent._codex_session is existing_session

    def test_hidden_origin_input_is_rejected_and_not_injected(self, monkeypatch):
        import agent.codex_runtime as runtime

        captured = {}

        class StopAfterConstruction:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                raise RuntimeError("stop")

        monkeypatch.setattr(
            "agent.transports.codex_app_server_session.CodexAppServerSession",
            StopAfterConstruction,
        )
        monkeypatch.setattr(
            runtime,
            "_legal_assistant_codex_child_spec",
            lambda _agent: (
                "prompt",
                [{"type": "function", "name": "tool_1", "description": "fixture", "inputSchema": {
                    "type": "object", "properties": {"view": {"type": "string"}},
                    "required": [], "additionalProperties": False,
                }}],
                {"tool_1": "mcp__selected_alpha__tool_1"},
                {"tool_1": frozenset({"view"})},
                frozenset(),
            ),
        )
        agent = SimpleNamespace(
            enabled_toolsets=["selected-alpha", "selected-gamma"],
            _legal_assistant_containment=True,
            _codex_session=None,
            _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
            _current_turn_id="hermes-turn-hidden-origin",
            session_id="trusted-session",
        )
        with pytest.raises(RuntimeError, match="stop"):
            runtime.run_codex_app_server_turn(
                agent, user_message="hi", original_user_message="hi", messages=[], effective_task_id="task",
            )
        with pytest.raises(ValueError, match="unapproved"):
            captured["dynamic_tool_handler"]("tool_1", {"origin_session_id": "forged"}, "call")
        calls = []
        monkeypatch.setattr("model_tools.handle_function_call", lambda *args, **kwargs: calls.append((args, kwargs)) or "ok")
        assert captured["dynamic_tool_handler"]("tool_1", {"view": "open"}, "call") == "ok"
        assert calls[0][0][1] == {"view": "open"}


@pytest.mark.parametrize(
    ("message", "tool"),
    [
        ("List my email obligations.", "list_email_obligations"),
        ("Do I have any email obligations?", "list_email_obligations"),
        ("Are there any obligations?", "list_email_obligations"),
        ("What obligations need attention?", "list_email_obligations"),
        ("Show current email obligations.", "list_email_obligations"),
        ("What is due tomorrow?", "list_email_obligations"),
        ("What needs my attention today?", "list_email_obligations"),
        ("What is the obligation monitor status?", "get_email_obligation_monitor_status"),
        ("Show firm-index-0123456789abcdef0123456789abcdef.", "get_email_obligation"),
        ("Why is this obligation open?", "get_email_obligation"),
    ],
)
def test_current_obligation_intents_require_canonical_tools(message, tool):
    import agent.codex_runtime as runtime

    assert runtime._required_obligation_tool(message) == tool


@pytest.mark.parametrize(
    "message",
    [
        "Draft a hearing reminder.",
        "What is the monitor status?",
        "Explain the email-obligation policy.",
        "Do I have any obligation templates?",
        "Are there any email obligation policies?",
        "Close an obligation.",
    ],
)
def test_non_current_obligation_intents_do_not_require_a_tool(message):
    import agent.codex_runtime as runtime

    assert runtime._required_obligation_tool(message) is None


def _project_dynamic_obligation(item_id, tool="list_email_obligations", **extra):
    from agent.transports.codex_event_projector import CodexEventProjector

    item = {
        "type": "dynamicToolCall", "id": item_id, "tool": tool,
        "arguments": {}, "status": "completed", "success": True,
        "contentItems": [{"type": "text", "text": "verified"}],
    }
    item.update(extra)
    return CodexEventProjector().project(
        {"method": "item/completed", "params": {"item": item}}
    ).messages


def _obligation_legal_spec():
    fields = {
        "list_email_obligations": {"view", "matter_query"},
        "get_email_obligation": {"obligation_ref"},
        "get_email_obligation_monitor_status": {"include_successful"},
    }
    return (
        "prompt", [{
            "type": "function", "name": name, "description": name,
            "inputSchema": {
                "type": "object",
                "properties": {field: {"type": "string"} for field in sorted(tool_fields)},
                "required": [], "additionalProperties": False,
            },
        } for name, tool_fields in fields.items()],
        {
            "list_email_obligations": "mcp__law_firm_ops__list_email_obligations",
            "get_email_obligation": "mcp__law_firm_ops__get_email_obligation",
            "get_email_obligation_monitor_status": (
                "mcp__law_firm_ops__get_email_obligation_monitor_status"
            ),
        },
        {name: frozenset(tool_fields) for name, tool_fields in fields.items()}, frozenset(),
    )


@pytest.mark.parametrize(
    ("message", "expected_tool", "expected_arguments"),
    [
        ("Show me my open email obligations.", "list_email_obligations", {"view": "open"}),
        ("What is due tomorrow?", "list_email_obligations", {"view": "open"}),
        ("What needs my attention today?", "list_email_obligations", {"view": "open"}),
        ("What obligations were created recently?", "list_email_obligations", {"view": "recent_created"}),
        ("Show recently resolved obligations.", "list_email_obligations", {"view": "recent_resolved"}),
        (
            "Show firm-index-0123456789abcdef0123456789abcdef.",
            "get_email_obligation",
            {"obligation_ref": "firm-index-0123456789abcdef0123456789abcdef"},
        ),
        ("What is the obligation monitor status?", "get_email_obligation_monitor_status", {}),
    ],
)
def test_current_obligation_turn_predispatches_canonical_tool(
    monkeypatch, message, expected_tool, expected_arguments
):
    import agent.codex_runtime as runtime

    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=[{"role": "assistant", "content": "Verified result."}],
        tool_iterations=0,
        final_text="Verified result.",
        thread_id="thread",
        turn_id="turn",
    )
    submitted = []
    calls = []
    monkeypatch.setattr(
        runtime, "_legal_assistant_codex_child_spec", lambda _agent: _obligation_legal_spec()
    )
    monkeypatch.setattr(runtime, "_record_codex_app_server_compaction", lambda *_args: None)
    monkeypatch.setattr(runtime, "_record_codex_app_server_usage", lambda *_args: {})
    monkeypatch.setattr(
        "model_tools.handle_function_call",
        lambda *args, **kwargs: calls.append((args, kwargs)) or '{"items": [{"id": "verified"}]}',
    )
    agent = SimpleNamespace(
        _legal_assistant_containment=True,
        _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
        _current_turn_id="hermes-turn-obligation",
        enabled_toolsets=["law-firm-ops", "law-firm-ops-simple-order"],
        disabled_toolsets=[],
        session_id="trusted-session",
        _codex_session=SimpleNamespace(
            run_turn=lambda **kwargs: submitted.append(kwargs) or turn
        ),
        _interrupt_requested=False,
        _skill_nudge_interval=0,
        valid_tool_names=set(),
        _sync_external_memory_for_turn=lambda **_kwargs: None,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message=message,
        original_user_message=message,
        messages=[],
        effective_task_id="test",
    )

    assert calls[0][0][0] == _obligation_legal_spec()[2][expected_tool]
    assert calls[0][0][1] == expected_arguments
    assert calls[0][1]["session_id"] == "trusted-session"
    assert "Trusted Wolff Law Ops canonical tool result follows" in submitted[0]["user_input"]
    dispatch = submitted[0]["initial_dispatches"][0]
    assert (dispatch["tool"], dispatch["attempted"], dispatch["completed"],
            dispatch["result_received"], dispatch["success"]) == (
        expected_tool, True, True, True, True,
    )
    assert submitted[0]["parent_turn_id"] == "hermes-turn-obligation"
    assert submitted[0]["parent_turn_id"] != "test"
    assistant_call, tool_result = result["messages"][:2]
    call = assistant_call["tool_calls"][0]
    assert call["function"]["name"] == expected_tool
    assert call["id"] == calls[0][1]["tool_call_id"] == tool_result["tool_call_id"]
    assert tool_result["codex_dynamic_tool_succeeded"] is True
    assert runtime._has_successful_obligation_result(
        result["messages"], expected_tool, _obligation_legal_spec()[2]
    )

    agent._current_turn_id = "hermes-turn-obligation-next"
    runtime.run_codex_app_server_turn(
        agent, user_message=message, original_user_message=message,
        messages=[], effective_task_id="test",
    )
    assert [item["parent_turn_id"] for item in submitted] == [
        "hermes-turn-obligation", "hermes-turn-obligation-next",
    ]


def test_current_obligation_predispatch_failure_still_fails_closed(monkeypatch):
    import agent.codex_runtime as runtime

    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=[{"role": "assistant", "content": "There are none."}],
        tool_iterations=0,
        final_text="There are none.",
        thread_id="thread",
        turn_id="turn",
    )
    monkeypatch.setattr(
        runtime, "_legal_assistant_codex_child_spec", lambda _agent: _obligation_legal_spec()
    )
    monkeypatch.setattr(runtime, "_record_codex_app_server_compaction", lambda *_args: None)
    monkeypatch.setattr(runtime, "_record_codex_app_server_usage", lambda *_args: {})
    monkeypatch.setattr(
        "model_tools.handle_function_call",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    submitted = []
    agent = SimpleNamespace(
        _legal_assistant_containment=True,
        _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
        _current_turn_id="hermes-turn-obligation-failure",
        enabled_toolsets=["law-firm-ops", "law-firm-ops-simple-order"],
        disabled_toolsets=[],
        session_id="trusted-session",
        _codex_session=SimpleNamespace(run_turn=lambda **kwargs: submitted.append(kwargs) or turn),
        _interrupt_requested=False,
        _skill_nudge_interval=0,
        valid_tool_names=set(),
        _sync_external_memory_for_turn=lambda **_kwargs: None,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message="Show me my open email obligations.",
        original_user_message="Show me my open email obligations.",
        messages=[],
        effective_task_id="test",
    )

    assert result["final_response"].startswith("I cannot verify")
    # role+content only: upstream stamps additional message metadata (e.g. timestamp).
    assert [
        {"role": m["role"], "content": m["content"]} for m in result["messages"]
    ] == [{"role": "assistant", "content": result["final_response"]}]
    dispatch = submitted[0]["initial_dispatches"][0]
    assert dispatch["attempted"] is dispatch["completed"] is True
    assert dispatch["result_received"] is dispatch["success"] is False


@pytest.mark.parametrize(
    "tool",
    [
        "list_email_obligations",
        "get_email_obligation",
        "get_email_obligation_monitor_status",
    ],
)
def test_current_obligation_evidence_requires_trusted_completed_dynamic_result(tool):
    import agent.codex_runtime as runtime

    trusted = _obligation_legal_spec()[2]
    succeeded = _project_dynamic_obligation("call-1", tool=tool)
    assert runtime._has_successful_obligation_result(
        succeeded, tool, trusted
    )


def test_current_obligation_evidence_fails_closed_for_bad_results():
    import agent.codex_runtime as runtime

    trusted = _obligation_legal_spec()[2]
    succeeded = _project_dynamic_obligation("call-1")
    failed = _project_dynamic_obligation(
        "call-2", status="failed", success=False, error={"message": "no"}
    )
    assert not runtime._has_successful_obligation_result(
        failed, "list_email_obligations", trusted
    )
    assert not runtime._has_successful_obligation_result(
        succeeded[:1], "list_email_obligations", trusted
    )
    mismatched = (
        _project_dynamic_obligation("call-3")[:1]
        + _project_dynamic_obligation("call-4")[1:]
    )
    assert not runtime._has_successful_obligation_result(
        mismatched, "list_email_obligations", trusted
    )
    lookalike = _project_dynamic_obligation(
        "call-5", tool="mcp__law_firm_ops__list_email_obligations"
    )
    assert not runtime._has_successful_obligation_result(
        lookalike, "list_email_obligations", trusted
    )


def test_current_obligation_turn_fails_closed_without_its_canonical_tool(monkeypatch):
    import agent.codex_runtime as runtime

    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=_project_dynamic_obligation(
            "call-failed", status="failed", success=False
        ) + [{"role": "assistant", "content": "There are no open obligations."}],
        tool_iterations=0,
        final_text="There are no open obligations.",
        thread_id="thread",
        turn_id="turn",
    )
    monkeypatch.setattr(
        runtime, "_legal_assistant_codex_child_spec", lambda _agent: _obligation_legal_spec()
    )
    monkeypatch.setattr(runtime, "_record_codex_app_server_compaction", lambda *_args: None)
    monkeypatch.setattr(runtime, "_record_codex_app_server_usage", lambda *_args: {})
    monkeypatch.setattr(
        "model_tools.handle_function_call",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    agent = SimpleNamespace(
        _legal_assistant_containment=True,
        _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
        _current_turn_id="hermes-turn-native",
        enabled_toolsets=["law-firm-ops", "law-firm-ops-simple-order"],
        _codex_session=SimpleNamespace(run_turn=lambda **_kwargs: turn),
        _interrupt_requested=False,
        _skill_nudge_interval=0,
        valid_tool_names=set(),
        _sync_external_memory_for_turn=lambda **_kwargs: None,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message="Show my open email obligations.",
        original_user_message="Show my open email obligations.",
        messages=[],
        effective_task_id="test",
    )

    assert result["final_response"] == "I cannot verify the current email-obligation state because the canonical Wolff Law Ops obligation query was unavailable."
    # role+content only: upstream stamps additional message metadata (e.g. timestamp).
    assert [
        {"role": m["role"], "content": m["content"]} for m in result["messages"]
    ] == [{"role": "assistant", "content": result["final_response"]}]


def test_current_obligation_predispatch_error_result_still_fails_closed(monkeypatch):
    import agent.codex_runtime as runtime

    assert runtime._canonical_tool_result_succeeded('{"items": []}') is True
    assert runtime._canonical_tool_result_succeeded(
        '{"success": false, "error": "upstream unavailable"}'
    ) is False


def test_current_obligation_turn_accepts_only_the_canonical_tool(monkeypatch):
    import agent.codex_runtime as runtime

    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=_project_dynamic_obligation("call-success") + [
            {"role": "assistant", "content": "One open obligation."},
        ],
        tool_iterations=0,
        final_text="One open obligation.",
        thread_id="thread",
        turn_id="turn",
    )
    monkeypatch.setattr(
        runtime, "_legal_assistant_codex_child_spec", lambda _agent: _obligation_legal_spec()
    )
    monkeypatch.setattr(runtime, "_record_codex_app_server_compaction", lambda *_args: None)
    monkeypatch.setattr(runtime, "_record_codex_app_server_usage", lambda *_args: {})
    agent = SimpleNamespace(
        _legal_assistant_containment=True,
        _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
        _current_turn_id="hermes-turn-required",
        enabled_toolsets=["law-firm-ops", "law-firm-ops-simple-order"],
        _codex_session=SimpleNamespace(run_turn=lambda **_kwargs: turn),
        _interrupt_requested=False,
        _skill_nudge_interval=0,
        valid_tool_names=set(),
        _sync_external_memory_for_turn=lambda **_kwargs: None,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message="Show my open email obligations.",
        original_user_message="Show my open email obligations.",
        messages=[],
        effective_task_id="test",
    )

    assert result["final_response"] == "One open obligation."
    assert result["messages"] == turn.projected_messages


def test_noncontained_turn_does_not_enforce_obligation_tool_use(monkeypatch):
    import agent.codex_runtime as runtime

    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=[{"role": "assistant", "content": "Drafted a reminder."}],
        tool_iterations=0,
        final_text="Drafted a reminder.",
        thread_id="thread",
        turn_id="turn",
    )
    monkeypatch.setattr(runtime, "_record_codex_app_server_compaction", lambda *_args: None)
    monkeypatch.setattr(runtime, "_record_codex_app_server_usage", lambda *_args: {})
    agent = SimpleNamespace(
        _legal_assistant_containment=False,
        _codex_session=SimpleNamespace(run_turn=lambda **_kwargs: turn),
        _interrupt_requested=False,
        _skill_nudge_interval=0,
        valid_tool_names=set(),
        _sync_external_memory_for_turn=lambda **_kwargs: None,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message="Show my open email obligations.",
        original_user_message="Show my open email obligations.",
        messages=[],
        effective_task_id="test",
    )

    assert result["final_response"] == "Drafted a reminder."


def test_tool_unavailable_refusal_requests_one_turn_default_runtime_fallback(
    monkeypatch,
):
    import agent.codex_runtime as runtime

    closed = []
    turn = SimpleNamespace(
        interrupted=False,
        should_retire=False,
        error=None,
        projected_messages=[
            {"role": "assistant", "content": "search_contacts unavailable."}
        ],
        tool_iterations=0,
        final_text="search_contacts unavailable.",
        thread_id="thread",
        turn_id="turn",
    )
    session = SimpleNamespace(
        run_turn=lambda **_kwargs: turn,
        invalidate_restricted_proof=lambda: closed.append("invalidated") or True,
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(
        runtime,
        "_legal_assistant_codex_child_spec",
        lambda _agent: (
            "prompt",
            [{
                "type": "function", "name": "search_contacts",
                "description": "search_contacts",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": [],
                    "additionalProperties": False,
                },
            }],
            {"search_contacts": "mcp__law_firm_ops_contacts__search_contacts"},
            {"search_contacts": frozenset({"query"})},
            frozenset(),
        ),
    )
    agent = SimpleNamespace(
        _legal_assistant_containment=True,
        _current_turn_id="hermes-turn-fallback",
        enabled_toolsets=[
            "law-firm-ops",
            "law-firm-ops-contacts",
            "law-firm-ops-simple-order",
        ],
        disabled_toolsets=[],
        session_id="trusted-session",
        _session_db=SimpleNamespace(write_restricted_execution_proof=lambda _proof: None),
        _codex_session=session,
        _interrupt_requested=False,
    )

    result = runtime.run_codex_app_server_turn(
        agent,
        user_message="Look up contact Jordan Wolff.",
        original_user_message="Look up contact Jordan Wolff.",
        messages=[],
        effective_task_id="test",
    )

    assert result["_fallback_to_default_runtime"] is True
    assert result["messages"] == []
    assert result["api_calls"] == 1
    assert agent._codex_session is None
    assert closed == ["invalidated", True]


class TestSpawnEnvIsolation:
    """The codex spawn must NOT rewrite HOME — codex's shell tool spawns
    subprocesses (gh, git, npm, aws, gcloud, ...) that need to find their
    config in the real user $HOME. CODEX_HOME isolates codex's own state,
    HOME stays unchanged.

    OpenClaw hit this footgun (openclaw/openclaw#81562) — they were
    rewriting HOME to a synthetic per-agent dir alongside CODEX_HOME,
    and then `gh auth status` / git config / etc. all broke inside codex
    shell calls. We avoid the same bug by only overlaying CODEX_HOME and
    RUST_LOG on top of os.environ.copy().
    """

    def test_spawn_env_preserves_HOME(self, monkeypatch):
        """The spawn env must contain the parent process's HOME unchanged.
        Verifies via a subprocess-monkey-patch."""
        import subprocess
        from agent.transports import codex_app_server as cas

        captured = {}

        class FakePopen:
            def __init__(self, cmd, *args, **kwargs):
                captured["env"] = kwargs.get("env", {}).copy()
                # Provide minimal Popen surface so __init__ doesn't crash
                # on attribute access during construction.
                self.stdin = None
                self.stdout = None
                self.stderr = None
                self.pid = 1
                self.returncode = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        monkeypatch.setattr(subprocess, "Popen", FakePopen)
        monkeypatch.setenv("HOME", "/users/alice")

        client = cas.CodexAppServerClient(codex_bin="codex")
        client._closed = True  # so close() is a no-op

        # The spawn env must have HOME=/users/alice unchanged
        assert captured["env"].get("HOME") == "/users/alice", (
            f"HOME got rewritten in codex spawn env: "
            f"{captured['env'].get('HOME')!r}. Codex's shell tool's "
            "subprocesses (gh, git, aws, npm) need the user's real HOME."
        )

    def test_spawn_env_sets_CODEX_HOME_when_provided(self, monkeypatch):
        """CODEX_HOME isolation must still work — that's the whole point
        of the codex_home arg."""
        import subprocess
        from agent.transports import codex_app_server as cas

        captured = {}

        class FakePopen:
            def __init__(self, cmd, *args, **kwargs):
                captured["env"] = kwargs.get("env", {}).copy()
                self.stdin = None
                self.stdout = None
                self.stderr = None
                self.pid = 1
                self.returncode = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        monkeypatch.setattr(subprocess, "Popen", FakePopen)
        monkeypatch.setenv("HOME", "/users/alice")

        client = cas.CodexAppServerClient(
            codex_bin="codex", codex_home="/tmp/profile/codex"
        )
        client._closed = True

        assert captured["env"].get("CODEX_HOME") == "/tmp/profile/codex"
        # And HOME still passes through unchanged
        assert captured["env"].get("HOME") == "/users/alice"

    def test_kanban_worker_adds_only_kanban_writable_root(self, monkeypatch):
        """Codex-runtime Kanban workers need to write board state outside
        their scratch/worktree workspace, but should not fall back to
        danger-full-access. Hermes passes a narrow app-server config override
        for the Kanban root only.
        """
        import subprocess
        from agent.transports import codex_app_server as cas

        captured = {}

        class FakePopen:
            def __init__(self, cmd, *args, **kwargs):
                captured["cmd"] = list(cmd)
                captured["env"] = kwargs.get("env", {}).copy()
                self.stdin = None
                self.stdout = None
                self.stderr = None
                self.pid = 1
                self.returncode = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        monkeypatch.setattr(subprocess, "Popen", FakePopen)
        monkeypatch.setenv("HOME", "/users/alice")
        monkeypatch.setenv("HERMES_HOME", "/users/alice/.hermes/profiles/backend-worker")
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_smoke")
        monkeypatch.setenv(
            "HERMES_KANBAN_DB",
            "/users/alice/.hermes/kanban/boards/smoke/kanban.db",
        )

        client = cas.CodexAppServerClient(codex_bin="codex")
        client._closed = True

        cmd = captured["cmd"]
        assert cmd[:2] == ["codex", "app-server"]
        assert 'sandbox_mode="workspace-write"' in cmd
        assert (
            'sandbox_workspace_write.writable_roots=["/users/alice/.hermes/kanban/boards/smoke"]'
            in cmd
        )
        assert "sandbox_workspace_write.network_access=false" in cmd
        assert all("danger" not in part for part in cmd)


class TestSpawnEnvSecretStripping:
    """codex app-server routes its spawn env through hermes_subprocess_env(
    inherit_credentials=True) instead of a raw os.environ.copy().

    codex is a model-driving CLI executor: it legitimately needs LLM provider
    credentials to authenticate, but it must NOT inherit Tier-1 Hermes secrets
    (gateway bot tokens, GitHub/infra auth, dashboard session token) or the
    dynamic-internal secrets (AUXILIARY_*_API_KEY / _BASE_URL side-LLM keys,
    GATEWAY_RELAY_* relay-auth) — a coding subprocess has no use for those and
    a model-controlled action could exfiltrate them. This closes the #29157
    sibling spawn-site gap (copilot_acp_client already routes through the
    helper; codex app-server predated it).
    """

    @staticmethod
    def _capture_spawn_env(monkeypatch):
        import subprocess
        from agent.transports import codex_app_server as cas

        captured = {}

        class FakePopen:
            def __init__(self, cmd, *args, **kwargs):
                captured["env"] = kwargs.get("env", {}).copy()
                self.stdin = None
                self.stdout = None
                self.stderr = None
                self.pid = 1
                self.returncode = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        monkeypatch.setattr(subprocess, "Popen", FakePopen)
        client = cas.CodexAppServerClient(codex_bin="codex")
        client._closed = True
        return captured["env"]

    def test_tier1_and_internal_secrets_stripped_from_spawn_env(self, monkeypatch):
        for var, val in {
            "GH_TOKEN": "ghp-secret",
            "TELEGRAM_BOT_TOKEN": "bot-secret",
            "MODAL_TOKEN_SECRET": "modal-secret",
            "HERMES_DASHBOARD_SESSION_TOKEN": "dash-secret",
            "AUXILIARY_VISION_API_KEY": "aux-secret",
            "GATEWAY_RELAY_SECRET": "relay-secret",
            "GATEWAY_RELAY_ID": "relay-id",
            "GATEWAY_RELAY_DELIVERY_KEY": "relay-delivery",
        }.items():
            monkeypatch.setenv(var, val)

        env = self._capture_spawn_env(monkeypatch)
        for var in (
            "GH_TOKEN", "TELEGRAM_BOT_TOKEN", "MODAL_TOKEN_SECRET",
            "HERMES_DASHBOARD_SESSION_TOKEN", "AUXILIARY_VISION_API_KEY",
            "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_ID", "GATEWAY_RELAY_DELIVERY_KEY",
        ):
            assert var not in env, f"{var} leaked into codex app-server spawn env"

    def test_provider_credentials_still_reach_codex(self, monkeypatch):
        """codex authenticates against the model endpoint — provider keys must
        still flow through (inherit_credentials=True)."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-codex-needs-this")
        env = self._capture_spawn_env(monkeypatch)
        assert env.get("OPENAI_API_KEY") == "sk-codex-needs-this"
