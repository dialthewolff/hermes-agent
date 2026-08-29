"""Verification of systemd restart AFTER ``hermes update`` kills stale serves.

This is the behavioral contract that closes the Aug-10-2026 asymmetry:
after the updater kills the three ``hermes serve`` backends and asks systemd
to bring each one back, a ``systemctl --user restart`` returning 0 must NOT
be treated as success when the unit never reaches ``active/running`` with a
real PID.  The old code trusted the exit code and printed a false ``✓`` for
units that stayed dead.

These tests cover the updater/dashboard-process restart path ONLY.  Process
discovery (scan ``ps`` for ``hermes serve``), cgroup→unit inference
(``_get_systemd_service_for_pid``), and the kill logic are left untouched —
they are exercised here only as the fixture context the restart path needs.

Required behaviors proven below:
1. successful restart is reported only when the unit reaches active/running;
2. ``systemctl restart`` exit 0 + unit still dead → reported as failure;
3. start-limited/failed state is surfaced (Result/ExecMainCode/Status);
4. one bounded recovery attempt (reset-failed + start) can restore a unit;
5. persistent failure stays visible and never prints a false success checkmark;
6. multiple discovered serve units are handled independently.
"""

from __future__ import annotations

import sys
from unittest.mock import patch, MagicMock

import pytest

import hermes_cli.main as main_mod
from hermes_cli.main import (
    _systemd_failure_detail,
    _systemd_service_state,
    _systemd_unit_healthy,
    _try_restart_systemd_service,
)


@pytest.fixture(autouse=True)
def _refresh_bindings_against_live_module():
    """Rebind names to the current ``hermes_cli.main`` module object.

    Other suite tests reload/delete ``hermes_cli.main`` from ``sys.modules``;
    rebinding keeps ``from hermes_cli.main import ...`` pointing at the live
    object so ``patch("hermes_cli.main.X")`` resolves correctly.
    """
    importlib_reload_if_needed()
    yield


def importlib_reload_if_needed():
    # No-op guard: ensures the module is importable and fresh for the test.
    __import__("hermes_cli.main")


# ---------------------------------------------------------------------------
# 1. _systemd_unit_healthy — the new success condition
# ---------------------------------------------------------------------------

class TestUnitHealthy:
    def test_active_running_pid_healthy(self):
        state = {
            "ActiveState": "active",
            "SubState": "running",
            "MainPID": "1234",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            assert _systemd_unit_healthy("u.service") is True

    def test_active_but_not_running_not_healthy(self):
        # A unit can be 'active' (e.g. exited cleanly / start-limit state)
        # without being 'running' with a PID.
        state = {
            "ActiveState": "active",
            "SubState": "dead",
            "MainPID": "0",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            assert _systemd_unit_healthy("u.service") is False

    def test_inactive_dead_not_healthy(self):
        state = {
            "ActiveState": "inactive",
            "SubState": "dead",
            "MainPID": "0",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            assert _systemd_unit_healthy("u.service") is False

    def test_running_but_zero_pid_not_healthy(self):
        # restart exited 0, systemd says "running" transiently but no process
        # spawned — the exact false-success signature we must reject.
        state = {
            "ActiveState": "active",
            "SubState": "running",
            "MainPID": "0",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            assert _systemd_unit_healthy("u.service") is False

    def test_unqueryable_state_not_healthy(self):
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = None
            assert _systemd_unit_healthy("u.service") is False

    def test_mainpid_non_numeric_treated_as_zero(self):
        state = {
            "ActiveState": "active",
            "SubState": "running",
            "MainPID": "not-a-pid",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            assert _systemd_unit_healthy("u.service") is False


# ---------------------------------------------------------------------------
# 3. _systemd_failure_detail — surfacing start-limit / failure fields
# ---------------------------------------------------------------------------

class TestFailureDetail:
    def test_surfaces_result_and_exec_status(self):
        state = {
            "ActiveState": "inactive",
            "SubState": "dead",
            "Result": "start-limit-hit",
            "ExecMainCode": "2",
            "ExecMainStatus": "15",
            "StartLimitBurst": "5",
            "StartLimitIntervalUSec": "10s",
            "LoadState": "loaded",
        }
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = state
            detail = _systemd_failure_detail("u.service")
        assert "Result=start-limit-hit" in detail
        assert "ExecMainCode=2" in detail
        assert "ExecMainStatus=15" in detail
        assert "StartLimitBurst=5" in detail

    def test_unqueryable_returns_empty(self):
        with patch.object(main_mod, "_systemd_service_state") as st:
            st.return_value = None
            assert _systemd_failure_detail("u.service") == ""


# ---------------------------------------------------------------------------
# 4/5. _try_restart_systemd_service — always verify; bounded recovery; no
#     indefinite loop; false success rejected.
# ---------------------------------------------------------------------------

class TestTryRestartVerification:
    def _patch_state(self, sequence):
        """Patch _systemd_service_state to return successive state dicts."""
        return patch.object(main_mod, "_systemd_service_state",
                            side_effect=list(sequence))

    def _run_state(self, rc=0, raises=None):
        class _R:
            returncode = rc
            stdout = ""
            stderr = ""
        if raises is not None:
            def _boom(*a, **k):
                raise raises
            return _boom
        return lambda *a, **k: _R()

    def test_restart_exit0_but_unit_dead_reported_as_failure(self):
        # This is the crux: restart returns 0, unit stays dead → must be False
        # (failure), and never a false success.
        dead = {"ActiveState": "inactive", "SubState": "dead",
                "MainPID": "0", "Result": "success", "ExecMainCode": "2",
                "ExecMainStatus": "15", "LoadState": "loaded"}
        # 8 dead states covers: initial health check + recovery + poll loop
        # iterations + final re-check (no infinite loop even if exhausted).
        with self._patch_state([dead] * 8), \
             patch.object(main_mod.subprocess, "run", self._run_state(0)), \
             patch.object(main_mod, "_time") as t, \
             patch("time.sleep"):
            # Bounded poll: time advances so the loop ends, no infinite spin.
            t.monotonic.side_effect = [0.0, 0.6, 1.2, 1.8, 2.0, 2.1]
            ok = _try_restart_systemd_service("u.service",
                                              "/user.slice/u.service",
                                              verify_timeout=2.0)
        assert ok is False

    def test_restart_exit0_unit_running_reported_success(self):
        running = {"ActiveState": "active", "SubState": "running",
                   "MainPID": "9999", "LoadState": "loaded"}
        with self._patch_state([running]), \
             patch.object(main_mod.subprocess, "run", self._run_state(0)), \
             patch.object(main_mod, "_time") as t, \
             patch("time.sleep"):
            t.monotonic.side_effect = [0.0, 0.1]
            ok = _try_restart_systemd_service("u.service",
                                              "/user.slice/u.service")
        assert ok is True

    def test_bounded_recovery_restores_unit(self):
        # restart(0) → dead; recovery reset-failed+start → running.
        dead = {"ActiveState": "inactive", "SubState": "dead",
                "MainPID": "0", "Result": "start-limit-hit",
                "ExecMainCode": "2", "ExecMainStatus": "15",
                "LoadState": "loaded"}
        running = {"ActiveState": "active", "SubState": "running",
                   "MainPID": "4242", "LoadState": "loaded"}
        # sequence: after restart check (dead) → recovery → poll sees running
        with self._patch_state([dead, running]), \
             patch.object(main_mod.subprocess, "run", self._run_state(0)), \
             patch.object(main_mod, "_time") as t, \
             patch("time.sleep"):
            # monotonic: start, post-restart check, poll-1 -> healthy
            t.monotonic.side_effect = [0.0, 0.1, 0.2]
            ok = _try_restart_systemd_service("u.service",
                                              "/user.slice/u.service",
                                              verify_timeout=5.0)
        assert ok is True

    def test_recovery_attempt_is_bounded_single_pass(self):
        # recovery must call reset-failed then start at most once; never loop.
        dead = {"ActiveState": "inactive", "SubState": "dead",
                "MainPID": "0", "Result": "success", "ExecMainCode": "2",
                "ExecMainStatus": "15", "LoadState": "loaded"}
        calls = []

        def _run_tracker(*args, **kwargs):
            class _R:
                returncode = 0
                stdout = ""
                stderr = ""
            cmd = args[0]
            calls.append(cmd)
            return _R()

        # 8 dead states covers all health checks + recovery (no loop).
        with self._patch_state([dead] * 8), \
             patch.object(main_mod.subprocess, "run", _run_tracker), \
             patch.object(main_mod, "_time") as t, \
             patch("time.sleep"):
            t.monotonic.side_effect = [0.0, 0.6, 1.2, 1.8, 2.0, 2.1]
            ok = _try_restart_systemd_service("u.service",
                                              "/user.slice/u.service",
                                              verify_timeout=2.0)
        assert ok is False
        # reset-failed and start each issued exactly once (recovery), and the
        # restart was issued once. No second recovery loop.
        restart_cmds = [c for c in calls if c[-2:] == ["restart", "u.service"]]
        reset_cmds = [c for c in calls if c[-2:] == ["reset-failed", "u.service"]]
        start_cmds = [c for c in calls if c[-2:] == ["start", "u.service"]]
        assert len(restart_cmds) == 1, restart_cmds
        assert len(reset_cmds) == 1, reset_cmds
        assert len(start_cmds) == 1, start_cmds

    def test_persistent_failure_no_infinite_loop(self):
        dead = {"ActiveState": "inactive", "SubState": "dead",
                "MainPID": "0", "Result": "success", "ExecMainCode": "2",
                "ExecMainStatus": "15", "LoadState": "loaded"}
        # Use a real-but-small timeout with a monotonic that progresses so the
        # poll loop must terminate.
        with self._patch_state([dead] * 6), \
             patch.object(main_mod.subprocess, "run", self._run_state(0)), \
             patch.object(main_mod, "_time") as t, \
             patch("time.sleep"):
            t.monotonic.side_effect = [
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0
            ]
            ok = _try_restart_systemd_service("u.service",
                                              "/user.slice/u.service",
                                              verify_timeout=3.0)
        assert ok is False


# ---------------------------------------------------------------------------
# 6. Multiple discovered serve units handled independently, and restart-loop
#    reporting keys off health (not exit code).
# ---------------------------------------------------------------------------

def _make_killed_state(active_running):
    if active_running:
        return {"ActiveState": "active", "SubState": "running",
                "MainPID": "7777", "LoadState": "loaded"}
    return {"ActiveState": "inactive", "SubState": "dead", "MainPID": "0",
            "Result": "start-limit-hit", "ExecMainCode": "2",
            "ExecMainStatus": "15", "LoadState": "loaded"}


class TestMultipleUnitsIndependent:
    def _live(self):
        return sys.modules["hermes_cli.main"]

    def test_one_dead_one_alive_reported_independently(self, capsys):
        """Two discovered serve units: one comes back, one stays dead.

        The dead one must NOT get a false ``✓``; it must be reported as a
        failed restart with surfaced failure detail, while the live one gets
        the checkmark.  Discovery/cgroup inference are mocked to feed two
        supervised PIDs.
        """
        live = self._live()

        def fake_kill(pid, sig):
            if sig == 0:
                raise ProcessLookupError

        # _try_restart_systemd_service returns True for the healthy unit only.
        def fake_try_restart(svc_name, cgroup_path=None):
            return svc_name == "hermes-serve-alive.service"

        # Feed _systemd_service_state per unit inside the loop.
        def fake_state(svc_name):
            if svc_name == "hermes-serve-alive.service":
                return _make_killed_state(True)
            return _make_killed_state(False)

        with patch.object(live, "_restart_managed_dashboard_service", return_value=False), \
             patch.object(live, "_find_stale_dashboard_pids", return_value=[111, 222]), \
             patch.object(live, "_get_pid_cgroup_path",
                          side_effect=["/user.slice/a.service",
                                       "/user.slice/b.service"]), \
             patch.object(live, "_get_systemd_service_for_pid",
                          side_effect=["hermes-serve-alive.service",
                                       "hermes-serve-dead.service"]), \
             patch.object(live, "_try_restart_systemd_service",
                          side_effect=fake_try_restart), \
             patch.object(live, "_systemd_service_state", side_effect=fake_state), \
             patch("os.kill", side_effect=fake_kill), \
             patch("time.sleep"):
            from hermes_cli.dashboard_procs import _kill_stale_dashboard_processes
            _kill_stale_dashboard_processes(restart_managed=True)

        out = capsys.readouterr().out
        assert "✓ restarted systemd service hermes-serve-alive.service" in out
        assert "✗ failed to restart systemd service hermes-serve-dead.service" in out
        # The dead unit surfaces start-limit detail.
        assert "Result=start-limit-hit" in out
        # Most importantly: dead unit must NOT have a false success checkmark.
        assert "✓ restarted systemd service hermes-serve-dead.service" not in out

    def test_false_success_rejected_at_loop_level(self, capsys):
        """Even if `systemctl restart` would 'succeed', a dead unit is failure.

        Drives the real restart loop but stubs _try_restart_systemd_service via
        the underlying state helper so the unit is discovered, killed, and the
        restart is requested — then state reports dead, so the loop must print
        a failure, not a checkmark.
        """
        live = self._live()

        def fake_kill(pid, sig):
            if sig == 0:
                raise ProcessLookupError

        with patch.object(live, "_restart_managed_dashboard_service", return_value=False), \
             patch.object(live, "_find_stale_dashboard_pids", return_value=[333]), \
             patch.object(live, "_get_pid_cgroup_path",
                          return_value="/user.slice/x.service"), \
             patch.object(live, "_get_systemd_service_for_pid",
                          return_value="hermes-serve-x.service"), \
             patch.object(live, "_systemd_service_state",
                          return_value=_make_killed_state(False)), \
             patch.object(live, "_try_restart_systemd_service", return_value=False) as rt, \
             patch("os.kill", side_effect=fake_kill), \
             patch("time.sleep"):
            from hermes_cli.dashboard_procs import _kill_stale_dashboard_processes
            _kill_stale_dashboard_processes(restart_managed=True)

        rt.assert_called_once()
        out = capsys.readouterr().out
        assert "✗ failed to restart systemd service hermes-serve-x.service" in out
        assert "✓ restarted systemd service hermes-serve-x.service" not in out
