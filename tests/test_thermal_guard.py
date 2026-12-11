# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for tools/thermal_guard.py's pure decision logic.

No hardware, no /proc, no /sys access: the throttle/release decision and the
process-exclusion filter are pure functions of their inputs, tested here
against synthetic state.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import thermal_guard as tg  # noqa: E402


# --------------------------------------------------------------------------
# decide_action
# --------------------------------------------------------------------------


def test_log_mode_never_throttles():
    state = tg.ThrottleState()
    for temp in (50.0, 96.0, 100.0, 30.0):
        action = tg.decide_action(mode="log", temp_c=temp, state=state, now=0.0)
        assert action == "none"
        assert state.throttled is False


def test_throttle_mode_fires_once_at_limit():
    state = tg.ThrottleState()
    assert tg.decide_action(mode="throttle", temp_c=90.0, state=state, now=0.0) == "none"
    assert state.throttled is False
    assert tg.decide_action(mode="throttle", temp_c=95.0, state=state, now=1.0) == "throttle"
    assert state.throttled is True


def test_throttle_mode_never_releases_even_when_cool():
    state = tg.ThrottleState()
    tg.decide_action(mode="throttle", temp_c=96.0, state=state, now=0.0)
    assert state.throttled is True
    action = tg.decide_action(mode="throttle", temp_c=30.0, state=state, now=1000.0)
    assert action == "none"
    assert state.throttled is True  # never released


def test_hysteresis_throttles_at_limit():
    state = tg.ThrottleState()
    action = tg.decide_action(mode="hysteresis", temp_c=95.0, state=state, now=0.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "throttle"
    assert state.throttled is True


def test_hysteresis_does_not_release_before_release_s_elapses():
    state = tg.ThrottleState()
    tg.decide_action(mode="hysteresis", temp_c=95.0, state=state, now=0.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    # Drops below release_temp at t=10, only 30s have passed by t=40.
    action = tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=10.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "none"
    action = tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=40.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "none"
    assert state.throttled is True


def test_hysteresis_releases_after_sustained_cool_period():
    state = tg.ThrottleState()
    tg.decide_action(mode="hysteresis", temp_c=95.0, state=state, now=0.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=10.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    action = tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=71.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "release"
    assert state.throttled is False


def test_hysteresis_resets_below_release_timer_if_temp_rises_again():
    state = tg.ThrottleState()
    tg.decide_action(mode="hysteresis", temp_c=95.0, state=state, now=0.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    # Cools, then heats back up before release_s elapses: timer must reset.
    tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=10.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    tg.decide_action(mode="hysteresis", temp_c=90.0, state=state, now=20.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert state.below_release_since is None
    # Even though 10s(cool) + ... would have exceeded 60s from the first dip,
    # the reset means it must cool again for a full 60s before releasing.
    action = tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=75.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "none"
    assert state.throttled is True


def test_hysteresis_can_re_throttle_after_release():
    state = tg.ThrottleState()
    tg.decide_action(mode="hysteresis", temp_c=95.0, state=state, now=0.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=10.0,
                      temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    action = tg.decide_action(mode="hysteresis", temp_c=80.0, state=state, now=71.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "release"
    action = tg.decide_action(mode="hysteresis", temp_c=96.0, state=state, now=100.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "throttle"
    assert state.throttled is True


HYST = dict(mode="hysteresis", temp_limit_c=95.0, release_temp_c=85.0,
            release_s=60.0, max_throttle_s=180.0)


def test_hysteresis_latch_is_broken_by_max_throttle_s():
    state = tg.ThrottleState()
    assert tg.decide_action(temp_c=98.0, state=state, now=0.0, **HYST) == "throttle"
    assert state.throttled_since == 0.0
    # Throttled package stays 82-98 C: never <= 85 C for 60 s.
    temps = [90.0, 84.0, 88.0, 97.0, 82.0, 92.0]
    t = 0.0
    while t + 10.0 < 180.0:
        t += 10.0
        temp = temps[int(t / 10) % len(temps)]
        assert tg.decide_action(temp_c=temp, state=state, now=t, **HYST) == "none"
        assert state.throttled is True
    assert tg.decide_action(temp_c=90.0, state=state, now=180.0, **HYST) == "release"
    assert state.throttled is False
    assert state.throttled_since is None
    assert state.last_release_reason == "timeout"
    assert state.timed_releases == 1


def test_hysteresis_cooled_release_before_limit_reports_cooled():
    state = tg.ThrottleState()
    tg.decide_action(temp_c=98.0, state=state, now=0.0, **HYST)
    tg.decide_action(temp_c=80.0, state=state, now=10.0, **HYST)
    assert tg.decide_action(temp_c=80.0, state=state, now=71.0, **HYST) == "release"
    assert state.last_release_reason == "cooled"
    assert state.timed_releases == 0
    assert state.throttled_since is None


def test_hysteresis_rearms_after_timed_release():
    state = tg.ThrottleState()
    tg.decide_action(temp_c=98.0, state=state, now=0.0, **HYST)
    assert tg.decide_action(temp_c=90.0, state=state, now=180.0, **HYST) == "release"
    assert tg.decide_action(temp_c=90.0, state=state, now=190.0, **HYST) == "none"
    assert state.throttled is False
    assert tg.decide_action(temp_c=96.0, state=state, now=200.0, **HYST) == "throttle"
    assert state.throttled_since == 200.0
    assert tg.decide_action(temp_c=92.0, state=state, now=379.0, **HYST) == "none"
    assert tg.decide_action(temp_c=92.0, state=state, now=380.0, **HYST) == "release"
    assert state.timed_releases == 2
    assert state.last_release_reason == "timeout"


def test_hysteresis_max_throttle_s_zero_disables_the_limit():
    state = tg.ThrottleState()
    kwargs = dict(HYST, max_throttle_s=0.0)
    tg.decide_action(temp_c=98.0, state=state, now=0.0, **kwargs)
    for t in range(10, 5000, 10):
        assert tg.decide_action(temp_c=90.0, state=state, now=float(t), **kwargs) == "none"
    assert state.throttled is True
    assert state.timed_releases == 0


def test_hysteresis_unknown_temperature_never_times_out():
    state = tg.ThrottleState()
    tg.decide_action(temp_c=98.0, state=state, now=0.0, **HYST)
    assert tg.decide_action(temp_c=None, state=state, now=1000.0, **HYST) == "none"
    assert state.throttled is True
    assert state.timed_releases == 0


def test_throttle_mode_never_releases_past_max_throttle_s():
    state = tg.ThrottleState()
    tg.decide_action(mode="throttle", temp_c=98.0, state=state, now=0.0, max_throttle_s=180.0)
    action = tg.decide_action(mode="throttle", temp_c=98.0, state=state, now=5000.0,
                              max_throttle_s=180.0)
    assert action == "none"
    assert state.throttled is True
    assert state.timed_releases == 0


def test_max_throttle_s_argument_default_explicit_and_negative():
    base = ["--pid", "1", "--out-prefix", "x"]
    assert tg.build_parser().parse_args(base).max_throttle_s == tg.DEFAULT_MAX_THROTTLE_S
    assert tg.build_parser().parse_args(base + ["--max-throttle-s", "45"]).max_throttle_s == 45.0
    assert tg.build_parser().parse_args(base + ["--max-throttle-s", "0"]).max_throttle_s == 0.0
    with pytest.raises(SystemExit):
        tg.build_parser().parse_args(base + ["--max-throttle-s", "-1"])


def test_unknown_temperature_never_newly_throttles():
    state = tg.ThrottleState()
    action = tg.decide_action(mode="throttle", temp_c=None, state=state, now=0.0)
    assert action == "none"
    assert state.throttled is False


def test_unknown_mode_raises():
    state = tg.ThrottleState()
    with pytest.raises(ValueError):
        tg.decide_action(mode="bogus", temp_c=50.0, state=state, now=0.0)


# --------------------------------------------------------------------------
# eligible_for_throttle
# --------------------------------------------------------------------------


def test_survey_process_itself_is_never_eligible():
    assert tg.eligible_for_throttle(pid=100, cmdline="python -m cellscan.cli survey",
                                     survey_pid=100) is False


def test_capture_tool_is_never_eligible(monkeypatch):
    monkeypatch.setattr(tg, "capture_process_names", lambda: ("capture-tool",))
    assert tg.eligible_for_throttle(
        pid=200, cmdline="/path/to/capture-tool --backend ota",
        survey_pid=100,
    ) is False


def test_ordinary_worker_descendant_is_eligible():
    assert tg.eligible_for_throttle(pid=300, cmdline="python tools/wcdma_spike.py",
                                     survey_pid=100) is True


def test_child_of_survey_pid_with_different_pid_is_eligible():
    assert tg.eligible_for_throttle(pid=101, cmdline="srsue some_args", survey_pid=100) is True


# --------------------------------------------------------------------------
# find_descendants
# --------------------------------------------------------------------------


def test_find_descendants_simple_tree():
    pid_to_ppid = {
        1: 0,      # init, irrelevant
        100: 1,    # survey process
        101: 100,  # the OTA capture tool, direct child
        102: 100,  # classify worker 1, direct child
        103: 102,  # ssb_file_test, grandchild of survey via worker 1
        104: 1,    # unrelated process, not a descendant
    }
    assert tg.find_descendants(pid_to_ppid, 100) == {101, 102, 103}


def test_find_descendants_no_children():
    pid_to_ppid = {1: 0, 100: 1, 200: 1}
    assert tg.find_descendants(pid_to_ppid, 100) == set()


def test_find_descendants_root_not_present():
    pid_to_ppid = {1: 0, 200: 1}
    assert tg.find_descendants(pid_to_ppid, 999) == set()


# --------------------------------------------------------------------------
# role_for_cmdline
# --------------------------------------------------------------------------


def test_role_for_cmdline_capture_tool(monkeypatch):
    monkeypatch.setattr(tg, "capture_process_names", lambda: ("capture-tool",))
    assert tg.role_for_cmdline("/x/capture-tool --backend ota") == "capture:capture-tool"


def test_role_for_cmdline_known_worker():
    assert tg.role_for_cmdline("python tools/wcdma_spike.py --foo") == "wcdma_spike"
    assert tg.role_for_cmdline("srsue /tmp/conf.conf") == "srsue"


def test_role_for_cmdline_other():
    assert tg.role_for_cmdline("python -m cellscan.cli survey") == "other"


# --------------------------------------------------------------------------
# compute_cpu_pct / compute_rapl_power_w
# --------------------------------------------------------------------------


def test_compute_cpu_pct_basic():
    # 100 ticks/sec clock (CLK_TCK); 100 ticks of CPU time used over 1s
    # wall-clock == 100% of one core, regardless of the host's real CLK_TCK,
    # since we scale by tg.CLK_TCK directly.
    ticks_for_one_core_second = tg.CLK_TCK
    pct = tg.compute_cpu_pct(0, 0.0, ticks_for_one_core_second, 1.0)
    assert pct == pytest.approx(100.0)


def test_compute_cpu_pct_zero_elapsed_time_is_safe():
    assert tg.compute_cpu_pct(0, 5.0, 10, 5.0) == 0.0


def test_compute_cpu_pct_negative_delta_is_safe():
    # Counter reset / pid reuse edge case: never go negative.
    assert tg.compute_cpu_pct(100, 0.0, 10, 1.0) == 0.0


def test_compute_rapl_power_w_basic():
    # 10 W for 1 second == 10,000,000 microjoules.
    watts = tg.compute_rapl_power_w(0, 0.0, 10_000_000, 1.0, max_energy_range_uj=None)
    assert watts == pytest.approx(10.0)


def test_compute_rapl_power_w_handles_wraparound():
    max_range = 1_000_000
    # Counter wrapped from near-max back to a small value.
    watts = tg.compute_rapl_power_w(
        prev_energy_uj=max_range - 100_000, prev_time=0.0,
        cur_energy_uj=50_000, cur_time=1.0, max_energy_range_uj=max_range,
    )
    # Effective delta = (max_range - (max_range - 100_000)) + 50_000 = 150_000 uJ over 1s
    assert watts == pytest.approx(0.15)


def test_compute_rapl_power_w_zero_elapsed_time_is_safe():
    assert tg.compute_rapl_power_w(0, 5.0, 100, 5.0, None) is None


def test_compute_rapl_power_w_negative_delta_without_range_is_unknown():
    assert tg.compute_rapl_power_w(1000, 0.0, 500, 1.0, max_energy_range_uj=None) is None


# --------------------------------------------------------------------------
# apply_throttle / apply_release (mocked os.* calls -- no real /proc or /sys)
# --------------------------------------------------------------------------


def test_apply_throttle_without_also_nice_never_calls_setpriority(monkeypatch):
    """Default throttling (throttle_nice=None, i.e. --also-nice not given)
    must not touch niceness at all."""
    calls = {"setpriority": 0, "setaffinity": []}
    monkeypatch.setattr(tg.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4, 5, 6, 7})
    monkeypatch.setattr(tg.os, "getpriority", lambda which, pid: 0)

    def fake_setpriority(which, pid, value):
        calls["setpriority"] += 1

    def fake_setaffinity(pid, cpus):
        calls["setaffinity"].append((pid, set(cpus)))

    monkeypatch.setattr(tg.os, "setpriority", fake_setpriority)
    monkeypatch.setattr(tg.os, "sched_setaffinity", fake_setaffinity)

    saved: dict[int, tg.OriginalState] = {}
    tg.apply_throttle(pid=42, cpus=[0, 1, 2, 3], throttle_nice=None, saved=saved)

    assert calls["setpriority"] == 0
    assert calls["setaffinity"] == [(42, {0, 1, 2, 3})]
    assert saved[42].nice is None
    assert saved[42].affinity == (0, 1, 2, 3, 4, 5, 6, 7)


def test_apply_throttle_with_also_nice_calls_setpriority(monkeypatch):
    calls = {"setpriority": []}
    monkeypatch.setattr(tg.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(tg.os, "getpriority", lambda which, pid: 0)
    monkeypatch.setattr(tg.os, "setpriority",
                         lambda which, pid, value: calls["setpriority"].append(value))
    monkeypatch.setattr(tg.os, "sched_setaffinity", lambda pid, cpus: None)

    saved: dict[int, tg.OriginalState] = {}
    tg.apply_throttle(pid=42, cpus=[0, 1, 2, 3], throttle_nice=19, saved=saved)

    assert calls["setpriority"] == [19]
    assert saved[42].nice == 0


def test_apply_release_restores_affinity_when_nice_restore_raises_permission_error(monkeypatch):
    """The core bug this fix addresses: an unprivileged nice restore raises
    PermissionError, and that must not stop the affinity restore from
    running or from being reported as successful."""
    saved = {7: tg.OriginalState(nice=0, affinity=(4, 5, 6, 7))}
    affinity_calls = []

    def fake_setaffinity(pid, cpus):
        affinity_calls.append((pid, set(cpus)))

    def fake_setpriority(which, pid, value):
        raise PermissionError("Errno 13")

    monkeypatch.setattr(tg.os, "sched_setaffinity", fake_setaffinity)
    monkeypatch.setattr(tg.os, "setpriority", fake_setpriority)

    affinity_restored, nice_restored = tg.apply_release(7, saved, also_nice=True)

    assert affinity_restored is True
    assert nice_restored is False
    assert affinity_calls == [(7, {4, 5, 6, 7})]
    # Restored (affinity succeeded), so no longer tracked as throttled.
    assert 7 not in saved


def test_apply_release_without_also_nice_never_calls_setpriority(monkeypatch):
    saved = {7: tg.OriginalState(nice=0, affinity=(4, 5, 6, 7))}

    def fail_if_called(*args, **kwargs):
        raise AssertionError("setpriority must not be called without --also-nice")

    monkeypatch.setattr(tg.os, "sched_setaffinity", lambda pid, cpus: None)
    monkeypatch.setattr(tg.os, "setpriority", fail_if_called)

    affinity_restored, nice_restored = tg.apply_release(7, saved, also_nice=False)

    assert affinity_restored is True
    assert nice_restored is None
    assert 7 not in saved


def test_apply_release_keeps_pid_tracked_when_affinity_restore_fails(monkeypatch):
    """If the affinity restore itself fails, the pid must stay in `saved`
    (i.e. still reported as throttled/pinned) rather than being falsely
    reported as released."""
    saved = {7: tg.OriginalState(nice=0, affinity=(4, 5, 6, 7))}

    def fake_setaffinity(pid, cpus):
        raise PermissionError("Errno 13")

    monkeypatch.setattr(tg.os, "sched_setaffinity", fake_setaffinity)
    monkeypatch.setattr(tg.os, "setpriority", lambda which, pid, value: None)

    affinity_restored, nice_restored = tg.apply_release(7, saved, also_nice=True)

    assert affinity_restored is False
    assert 7 in saved  # still considered throttled


def test_apply_release_unknown_pid_is_a_noop():
    saved: dict[int, tg.OriginalState] = {}
    assert tg.apply_release(999, saved, also_nice=True) == (True, None)


def test_apply_release_falls_back_to_all_online_cpus_when_original_unknown(monkeypatch):
    saved = {7: tg.OriginalState(nice=None, affinity=None)}
    calls = []
    monkeypatch.setattr(tg.os, "sched_setaffinity", lambda pid, cpus: calls.append(set(cpus)))
    monkeypatch.setattr(tg, "all_online_cpus", lambda: (0, 1, 2, 3, 4, 5, 6, 7))

    affinity_restored, _ = tg.apply_release(7, saved, also_nice=False)

    assert affinity_restored is True
    assert calls == [{0, 1, 2, 3, 4, 5, 6, 7}]


# --------------------------------------------------------------------------
# release_descendants: inherited-pinned children not explicitly tracked
# --------------------------------------------------------------------------


def test_release_descendants_restores_inherited_pinned_child_to_parent_original(monkeypatch):
    """A child forked after its parent was pinned inherits the parent's
    affinity mask via fork() -- thermal_guard never touched it directly, so
    it is not in `saved`. On release it must still be restored, using its
    tracked ancestor's pre-throttle affinity."""
    saved = {100: tg.OriginalState(nice=None, affinity=(0, 1, 2, 3, 4, 5, 6, 7))}
    pid_to_ppid = {100: 1, 101: 100}  # 101 is a child of throttled pid 100
    throttle_cpus = [0, 1, 2, 3]

    affinities = {100: {0, 1, 2, 3}, 101: {0, 1, 2, 3}}
    monkeypatch.setattr(tg, "all_online_cpus", lambda: (0, 1, 2, 3, 4, 5, 6, 7))

    def fake_getaffinity(pid):
        return affinities[pid]

    restored = {}

    def fake_setaffinity(pid, cpus):
        restored[pid] = set(cpus)
        affinities[pid] = set(cpus)

    monkeypatch.setattr(tg.os, "sched_getaffinity", fake_getaffinity)
    monkeypatch.setattr(tg.os, "sched_setaffinity", fake_setaffinity)
    monkeypatch.setattr(tg.os, "setpriority", lambda which, pid, value: None)

    tg.release_descendants(
        descendants={100, 101}, pid_to_ppid=pid_to_ppid, saved=saved,
        cpus=throttle_cpus, also_nice=False,
    )

    assert restored[100] == {0, 1, 2, 3, 4, 5, 6, 7}
    assert restored[101] == {0, 1, 2, 3, 4, 5, 6, 7}
    assert 100 not in saved


def test_release_descendants_leaves_unpinned_descendants_alone(monkeypatch):
    saved: dict[int, tg.OriginalState] = {}
    pid_to_ppid = {1: 0, 200: 1}
    monkeypatch.setattr(tg.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4, 5, 6, 7})
    calls = []
    monkeypatch.setattr(tg.os, "sched_setaffinity", lambda pid, cpus: calls.append(pid))

    tg.release_descendants(descendants={200}, pid_to_ppid=pid_to_ppid, saved=saved,
                            cpus=[0, 1, 2, 3], also_nice=False)

    assert calls == []  # pid 200's affinity doesn't match the throttle set


# --------------------------------------------------------------------------
# Operator manual mode: control-file parsing, once-per-update semantics,
# and manual suspend/resume of automatic decisions.
# --------------------------------------------------------------------------


def test_parse_control_command_recognises_each_command():
    for cmd in ("manual", "auto", "throttle", "release"):
        assert tg.parse_control_command(cmd) == cmd
        assert tg.parse_control_command(cmd.upper()) == cmd
        assert tg.parse_control_command(f"  {cmd}  \n2026-09-25T00:00:00Z\n") == cmd


def test_parse_control_command_rejects_unknown_or_empty():
    assert tg.parse_control_command("") is None
    assert tg.parse_control_command("\n\n") is None
    assert tg.parse_control_command("bogus") is None
    assert tg.parse_control_command("status") is None  # ctl-only, never written to the file


def test_poll_control_file_missing_file_returns_none(tmp_path):
    state = tg.ControlState()
    assert tg.poll_control_file(tmp_path / "nope", state) is None
    assert state.suspended is False


def test_poll_control_file_acts_on_a_command_exactly_once(tmp_path):
    path = tmp_path / "control"
    path.write_text("manual\n")
    state = tg.ControlState()

    assert tg.poll_control_file(path, state) == "manual"
    assert state.suspended is True
    # Same mtime, same content: not re-reported as a new command.
    assert tg.poll_control_file(path, state) is None
    assert tg.poll_control_file(path, state) is None
    assert state.suspended is True  # unchanged, still suspended


def test_poll_control_file_new_write_is_acted_on_again(tmp_path):
    path = tmp_path / "control"
    path.write_text("manual\n")
    state = tg.ControlState()
    assert tg.poll_control_file(path, state) == "manual"

    # Force the mtime forward so the rewrite is unambiguously "new" even on
    # filesystems with coarse mtime resolution.
    path.write_text("auto\n")
    os.utime(path, (path.stat().st_mtime + 1, path.stat().st_mtime + 1))
    assert tg.poll_control_file(path, state) == "auto"
    assert state.suspended is False


def test_poll_control_file_stale_throttle_not_reapplied_after_release(tmp_path):
    """A `throttle` left in the file must not be re-applied every interval
    once mtime stops changing -- a later `release` must not be undone by a
    stale, unchanged `throttle` from before it."""
    path = tmp_path / "control"
    state = tg.ControlState()

    path.write_text("throttle\n")
    assert tg.poll_control_file(path, state) == "throttle"
    assert tg.poll_control_file(path, state) is None  # not re-applied

    path.write_text("release\n")
    os.utime(path, (path.stat().st_mtime + 1, path.stat().st_mtime + 1))
    assert tg.poll_control_file(path, state) == "release"
    assert tg.poll_control_file(path, state) is None  # not re-applied either


def test_effective_mode_manual_command_suspends_configured_mode():
    assert tg.effective_mode("hysteresis", suspended=False) == "hysteresis"
    assert tg.effective_mode("hysteresis", suspended=True) == "manual"
    assert tg.effective_mode("throttle", suspended=True) == "manual"


def test_effective_mode_manual_flag_is_always_manual():
    assert tg.effective_mode("manual", suspended=False) == "manual"
    assert tg.effective_mode("manual", suspended=True) == "manual"


def test_manual_suspends_hysteresis_decisions_and_auto_resumes_them():
    """End-to-end at the pure-function level: a hysteresis guard that
    receives `manual` must stop deciding to throttle even above the limit,
    and `auto` must hand the decision back."""
    state = tg.ThrottleState()
    control = tg.ControlState()

    # Above the limit, but suspended: no automatic throttle.
    control.suspended = True
    mode = tg.effective_mode("hysteresis", control.suspended)
    action = tg.decide_action(mode=mode, temp_c=99.0, state=state, now=0.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "none"
    assert state.throttled is False

    # Resume: the same temperature now does throttle.
    control.suspended = False
    mode = tg.effective_mode("hysteresis", control.suspended)
    action = tg.decide_action(mode=mode, temp_c=99.0, state=state, now=1.0,
                               temp_limit_c=95.0, release_temp_c=85.0, release_s=60.0)
    assert action == "throttle"
    assert state.throttled is True


def test_manual_mode_never_decides_throttle_or_release_regardless_of_temp():
    """`--mode manual` itself (no control file at all) must never yield an
    automatic throttle or release decision, at any temperature history."""
    state = tg.ThrottleState()
    for temp in (10.0, 95.0, 99.0, 100.0):
        assert tg.decide_action(mode="manual", temp_c=temp, state=state, now=0.0) == "none"
    state.throttled = True
    assert tg.decide_action(mode="manual", temp_c=10.0, state=state, now=1.0) == "none"
    assert state.throttled is True  # decide_action never touches it in manual mode


def test_manual_mode_only_throttles_via_explicit_control_command(monkeypatch):
    """The manual-mode/one-shot throttle path (`do_throttle_action`) must
    only run when an explicit `ctl throttle`-style command is present --
    never as a side effect of the automatic decision in manual mode."""
    calls = []
    monkeypatch.setattr(tg, "apply_throttle",
                         lambda pid, cpus, nice, saved: calls.append(pid))
    monkeypatch.setattr(tg, "read_cmdline", lambda pid: "tools/wcdma_spike.py")

    state = tg.ThrottleState()
    # Automatic decision in manual mode: never "throttle".
    action = tg.decide_action(mode="manual", temp_c=100.0, state=state, now=0.0)
    assert action == "none"
    # Only an explicit command drives do_throttle_action.
    assert calls == []
    tg.do_throttle_action({101, 102}, survey_pid=100, cpus=[0, 1],
                           throttle_nice=None, saved_states={})
    assert sorted(calls) == [101, 102]


def _fake_proc_table(monkeypatch, cmdlines, ppids, self_pid):
    monkeypatch.setattr(tg.os, "getpid", lambda: self_pid)
    monkeypatch.setattr(tg, "list_pids", lambda: list(cmdlines))
    monkeypatch.setattr(tg, "read_cmdline", lambda pid: cmdlines.get(pid, ""))
    monkeypatch.setattr(
        tg, "parse_stat",
        lambda pid: {"pid": pid, "ppid": ppids[pid]} if pid in ppids else None)


def test_find_pid_by_match_excludes_self_and_ancestors(monkeypatch):
    cmdlines = {
        1: "init",
        50: "sudo python thermal_guard.py --match survey_classify",   # wrapper
        60: "python thermal_guard.py --match survey_classify",        # self
        900: "python tools/survey_classify.py",                       # real
    }
    ppids = {60: 50, 50: 1, 1: 0, 900: 1}
    _fake_proc_table(monkeypatch, cmdlines, ppids, self_pid=60)
    assert tg.find_pid_by_match("survey_classify") == 900


def test_find_pid_by_match_only_self_and_ancestors_returns_none(monkeypatch):
    cmdlines = {
        1: "init",
        50: "sudo python thermal_guard.py --match survey_classify",
        60: "python thermal_guard.py --match survey_classify",
    }
    ppids = {60: 50, 50: 1, 1: 0}
    _fake_proc_table(monkeypatch, cmdlines, ppids, self_pid=60)
    assert tg.find_pid_by_match("survey_classify") is None


# --------------------------------------------------------------------------
# format_status_line
# --------------------------------------------------------------------------


def test_format_status_line_basic_has_no_warning_below_threshold():
    lines = tg.format_status_line(
        now_utc="2026-09-25T00:00:00Z", pkg_temp_c=70.0, hottest_core_c=75.0,
        pl1_w=125.0, pl2_w=150.0, power_w=80.0, cpu_pct_sys=42.5,
        ram_used_gib=10.0, ram_avail_gib=20.0, n_desc=5, pinned=0,
        override="auto", warn_temp_c=95.0,
    )
    assert len(lines) == 1
    assert "pkg=70.0C" in lines[0]
    assert "hottest_core=75.0C" in lines[0]
    assert "override=auto" in lines[0]


def test_format_status_line_warns_at_or_above_threshold():
    lines = tg.format_status_line(
        now_utc="2026-09-25T00:00:00Z", pkg_temp_c=95.0, hottest_core_c=96.0,
        pl1_w=None, pl2_w=None, power_w=None, cpu_pct_sys=0.0,
        ram_used_gib=0.0, ram_avail_gib=0.0, n_desc=None, pinned=None,
        override="manual", warn_temp_c=95.0,
    )
    assert len(lines) == 2
    assert lines[1].startswith("WARNING:")


def test_format_status_line_handles_none_values():
    lines = tg.format_status_line(
        now_utc="2026-09-25T00:00:00Z", pkg_temp_c=None, hottest_core_c=None,
        pl1_w=None, pl2_w=None, power_w=None, cpu_pct_sys=None,
        ram_used_gib=None, ram_avail_gib=None, n_desc=None, pinned=None,
        override="auto", warn_temp_c=95.0,
    )
    assert len(lines) == 1
    assert "n/a" in lines[0]


# --------------------------------------------------------------------------
# Subcommand dispatch: old flag-style invocation must be untouched.
# --------------------------------------------------------------------------


def test_is_subcommand_recognises_ctl_and_watch():
    assert tg.is_subcommand("ctl") is True
    assert tg.is_subcommand("watch") is True


def test_is_subcommand_rejects_old_style_flags():
    assert tg.is_subcommand("--pid") is False
    assert tg.is_subcommand("--match") is False
    assert tg.is_subcommand("--out-prefix") is False


def test_build_parser_still_accepts_old_style_invocation_unchanged():
    args = tg.build_parser().parse_args([
        "--match", "cellscan.cli survey", "--out-prefix", "/tmp/x",
        "--mode", "hysteresis", "--temp-limit", "99", "--release-temp", "92",
        "--release-s", "20", "--interval", "5", "-v",
    ])
    assert args.match == "cellscan.cli survey"
    assert args.mode == "hysteresis"
    assert args.temp_limit == 99.0
    assert args.release_temp == 92.0
    assert args.release_s == 20.0
    assert args.interval == 5.0
    assert args.verbose is True
    # New flags default sanely without being specified.
    assert args.warn_temp == tg.DEFAULT_WARN_TEMP_C
    assert args.control_file is None


def test_build_parser_accepts_manual_mode():
    args = tg.build_parser().parse_args([
        "--pid", "123", "--out-prefix", "/tmp/x", "--mode", "manual",
        "--warn-temp", "90",
    ])
    assert args.mode == "manual"
    assert args.warn_temp == 90.0


def test_default_control_file_path_uses_xdg_runtime_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert tg.default_control_file_path() == tmp_path / "thermal_guard" / "control"


def test_default_control_file_path_falls_back_without_xdg_runtime_dir(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(tg.os, "getuid", lambda: 4242)
    assert tg.default_control_file_path() == Path("/tmp/thermal_guard-4242/control")


# --------------------------------------------------------------------------
# `ctl` subcommand
# --------------------------------------------------------------------------


def test_cmd_ctl_writes_command_to_control_file(tmp_path):
    control_path = tmp_path / "sub" / "control"
    rc = tg.cmd_ctl(["throttle", "--control-file", str(control_path)])
    assert rc == 0
    content = control_path.read_text()
    assert content.splitlines()[0] == "throttle"


def test_cmd_ctl_status_reports_missing_file(tmp_path, capsys):
    control_path = tmp_path / "control"
    rc = tg.cmd_ctl(["status", "--control-file", str(control_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "does not exist" in out


def test_cmd_ctl_status_shows_existing_content_and_latest_csv_line(tmp_path, capsys):
    control_path = tmp_path / "control"
    control_path.write_text("manual\n2026-09-25T00:00:00Z\n")
    csv_path = tmp_path / "sweep_system.csv"
    csv_path.write_text("utc,pkg_temp_c\n2026-09-25T00:00:00Z,80.0\n")

    rc = tg.cmd_ctl(["status", "--control-file", str(control_path),
                      "--csv", str(csv_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "manual" in out
    assert "80.0" in out


def test_find_newest_matching_picks_latest_mtime(tmp_path):
    older = tmp_path / "a_system.csv"
    newer = tmp_path / "b_system.csv"
    older.write_text("old")
    newer.write_text("new")
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))
    assert tg.find_newest_matching(str(tmp_path / "*_system.csv")) == newer


def test_find_newest_matching_no_match_returns_none(tmp_path):
    assert tg.find_newest_matching(str(tmp_path / "*_nope.csv")) is None


def test_read_last_csv_line_skips_trailing_blank_lines(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n\n")
    assert tg.read_last_csv_line(path) == "1,2"
