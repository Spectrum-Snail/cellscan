# SPDX-License-Identifier: AGPL-3.0-or-later
"""Survey thermal safety (docs/ARCHITECTURE.md D59): hybrid CPU policy,
preflight and the automatic guard. No hardware: sysfs is faked under tmp_path
and every reader is injected."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cellscan import cli
from cellscan.survey import cpu_policy as cp
from cellscan.survey import thermal as th
from tools import thermal_guard as tg


# --------------------------------------------------------------------------
# cpulist parsing and topology
# --------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("0-3", {0, 1, 2, 3}),
    ("0,2,4-6\n", {0, 2, 4, 5, 6}),
    ("5", {5}),
    ("", set()),
    ("0-1,8-9", {0, 1, 8, 9}),
])
def test_parse_cpulist(text, expected):
    assert cp.parse_cpulist(text) == frozenset(expected)


@pytest.mark.parametrize("bad", ["a-b", "3-1", "0,,x"])
def test_parse_cpulist_rejects_malformed(bad):
    with pytest.raises(ValueError):
        cp.parse_cpulist(bad)


def _fake_sysfs(tmp_path: Path, p: str = "0-3", e: str = "4-7", smt: bool = True):
    (tmp_path / "cpu_core").mkdir()
    (tmp_path / "cpu_atom").mkdir()
    (tmp_path / "cpu_core" / "cpus").write_text(p + "\n")
    (tmp_path / "cpu_atom" / "cpus").write_text(e + "\n")
    root = tmp_path / "system_cpu"
    for cpu in cp.parse_cpulist(p):
        topo = root / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        # two-way SMT pairs (0,1), (2,3) ...
        pair = f"{cpu - cpu % 2}-{cpu - cpu % 2 + 1}" if smt else str(cpu)
        (topo / "thread_siblings_list").write_text(pair + "\n")
    return tmp_path / "cpu_core" / "cpus", tmp_path / "cpu_atom" / "cpus", root


def test_detect_topology_hybrid(tmp_path):
    p, e, root = _fake_sysfs(tmp_path)
    topo = cp.detect_topology(p, e, root)
    assert topo is not None
    assert topo.p_cpus == frozenset({0, 1, 2, 3})
    assert topo.e_cpus == frozenset({4, 5, 6, 7})
    assert topo.p_physical_cores == 2
    assert topo.e_core_count == 4


def test_detect_topology_missing_sysfs_is_none(tmp_path):
    assert cp.detect_topology(tmp_path / "no", tmp_path / "no2", tmp_path) is None


def test_detect_topology_single_core_type_is_none(tmp_path):
    p, e, root = _fake_sysfs(tmp_path)
    e.write_text("\n")
    assert cp.detect_topology(p, e, root) is None


def test_detect_topology_overlapping_sets_is_none(tmp_path):
    p, e, root = _fake_sysfs(tmp_path, p="0-3", e="3-7")
    assert cp.detect_topology(p, e, root) is None


def test_physical_core_count_falls_back_to_logical_without_siblings(tmp_path):
    p, e, _ = _fake_sysfs(tmp_path)
    topo = cp.detect_topology(p, e, tmp_path / "nowhere")
    assert topo is not None and topo.p_physical_cores == 4


# --------------------------------------------------------------------------
# policy, workers, environment
# --------------------------------------------------------------------------


def _hybrid_policy(tmp_path) -> cp.CpuPolicy:
    p, e, root = _fake_sysfs(tmp_path)
    return cp.CpuPolicy(topology=cp.detect_topology(p, e, root))


def test_role_cpus(tmp_path):
    policy = _hybrid_policy(tmp_path)
    assert policy.role_cpus(cp.ROLE_CLASSIFY) == frozenset({4, 5, 6, 7})
    assert policy.role_cpus(cp.ROLE_DECODE) == frozenset({0, 1, 2, 3})
    assert policy.role_cpus(cp.ROLE_PARENT) is None
    with pytest.raises(ValueError):
        policy.role_cpus("bogus")


def test_non_hybrid_policy_restricts_nothing():
    policy = cp.CpuPolicy(topology=None)
    assert all(policy.role_cpus(r) is None for r in cp.ROLES)
    assert policy.max_workers(cp.ROLE_CLASSIFY) is None
    assert policy.guard_cpus() == cp.GUARD_FALLBACK_CPUS


def test_guard_cpus_are_first_four_e_cores(tmp_path):
    p, e, root = _fake_sysfs(tmp_path, p="0-3", e="8-15")
    policy = cp.CpuPolicy(topology=cp.detect_topology(p, e, root))
    assert policy.guard_cpus() == "8,9,10,11"


def test_clamp_workers(tmp_path, caplog):
    policy = _hybrid_policy(tmp_path)  # 4 E-cores, 2 P physical cores
    with caplog.at_level("WARNING"):
        assert cp.clamp_workers(cp.ROLE_CLASSIFY, 8, policy) == 4
        assert cp.clamp_workers(cp.ROLE_DECODE, 3, policy) == 2
    assert "clamped" in caplog.text
    caplog.clear()
    assert cp.clamp_workers(cp.ROLE_CLASSIFY, 4, policy) == 4
    assert cp.clamp_workers(cp.ROLE_DECODE, 2, policy) == 2
    assert "clamped" not in caplog.text
    assert cp.clamp_workers(cp.ROLE_CLASSIFY, 8, cp.CpuPolicy(topology=None)) == 8


def test_apply_worker_policy_pins(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, set(cpus))))
    policy = _hybrid_policy(tmp_path)
    assert cp.apply_worker_policy(cp.ROLE_CLASSIFY, policy) == frozenset({4, 5, 6, 7})
    assert calls == [(0, {4, 5, 6, 7})]
    assert cp.apply_worker_policy(cp.ROLE_PARENT, policy) is None
    assert len(calls) == 1


def test_apply_worker_policy_survives_affinity_error(tmp_path, monkeypatch):
    def boom(pid, cpus):
        raise OSError("nope")
    monkeypatch.setattr(os, "sched_setaffinity", boom)
    assert cp.apply_worker_policy(cp.ROLE_DECODE, _hybrid_policy(tmp_path)) is None


def test_policy_from_env(monkeypatch):
    monkeypatch.delenv(cp.ENV_CPU_POLICY, raising=False)
    assert cp.policy_from_env() == cp.POLICY_NONE
    assert cp.policy_from_env({cp.ENV_CPU_POLICY: "hybrid"}) == cp.POLICY_HYBRID
    assert cp.policy_from_env({cp.ENV_CPU_POLICY: "garbage"}) == cp.POLICY_NONE


def test_load_policy_none_has_no_topology(tmp_path):
    p, e, root = _fake_sysfs(tmp_path)
    topo = cp.detect_topology(p, e, root)
    assert cp.load_policy({cp.ENV_CPU_POLICY: "none"}, topo).topology is None
    assert cp.load_policy({}, topo).topology is None  # default is `none`
    hybrid = {cp.ENV_CPU_POLICY: "hybrid"}
    assert cp.load_policy(hybrid, topo).topology is topo


def test_load_policy_warns_when_not_hybrid(caplog):
    with caplog.at_level("WARNING"):
        policy = cp.load_policy({cp.ENV_CPU_POLICY: "hybrid"}, None, detect=False)
    assert policy.topology is None
    assert "not hybrid" in caplog.text


def test_thread_limit_env_and_parent_configuration(monkeypatch):
    env = cp.thread_limit_env()
    assert set(env) == {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"}
    assert set(env.values()) == {"1"}
    monkeypatch.setattr(os, "environ", dict(os.environ))
    before = os.sched_getaffinity(0)
    cp.configure_parent_environment("none")
    assert os.environ[cp.ENV_CPU_POLICY] == "none"
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.sched_getaffinity(0) == before  # the parent is never pinned
    with pytest.raises(ValueError):
        cp.configure_parent_environment("bogus")


# --------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------


_READERS = th.Readers


def _readers(pl1=100.0, pl2=125.0, temp=40.0, disk=100.0) -> th.Readers:
    return _READERS(
        rapl_limits_w=lambda: (pl1, pl2),
        rapl_present=lambda: True,
        package_temp_c=lambda: temp,
        free_disk_gb=lambda path: disk,
    )


def _run(tmp_path, readers, **opts):
    return th.run_preflight(tmp_path, th.PreflightOptions(**opts), readers)


def test_preflight_passes_when_capped_cool_and_roomy(tmp_path):
    result = _run(tmp_path, _readers())
    assert result.ok and not result.overridden
    record = json.loads((tmp_path / "thermal" / "preflight.json").read_text())
    assert record["ok"] is True
    assert record["readings"]["pl1_w"] == 100.0
    assert record["limits"]["min_free_disk_gb"] == th.MIN_FREE_DISK_GB
    assert not (tmp_path / "thermal" / "refusal.txt").exists()


def test_pl1_boundary_is_inclusive(tmp_path):
    assert _run(tmp_path, _readers(pl1=th.DEFAULT_MAX_PL1_W)).ok
    assert not _run(tmp_path, _readers(pl1=th.DEFAULT_MAX_PL1_W + 1)).ok


def test_pl1_over_limit_refuses_and_names_the_fix(tmp_path):
    result = _run(tmp_path, _readers(pl1=253.0))
    assert not result.ok
    msg = result.refusals[0]
    assert "PL1 is 253 W" in msg and "apply_power_cap.sh" in msg
    assert "docs/THERMAL_POWER_CAP.md" in msg and "--allow-uncapped-power" in msg
    assert (tmp_path / "thermal" / "refusal.txt").read_text().strip() == msg


def test_custom_max_pl1(tmp_path):
    assert _run(tmp_path, _readers(pl1=200.0), max_pl1_w=253.0).ok


def test_allow_uncapped_power_overrides_and_records(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        result = _run(tmp_path, _readers(pl1=253.0), allow_uncapped_power=True)
    assert result.ok and len(result.overridden) == 1
    assert "OVERRIDDEN" in caplog.text
    record = json.loads((tmp_path / "thermal" / "preflight.json").read_text())
    assert record["overridden"] and record["options"]["allow_uncapped_power"] is True


def test_unreadable_rapl_refuses_unless_allowed(tmp_path):
    result = _run(tmp_path, _readers(pl1=None, pl2=None))
    assert not result.ok and "cannot read the RAPL" in result.refusals[0]
    assert _run(tmp_path, _readers(pl1=None), allow_uncapped_power=True).ok


def test_hot_start(tmp_path):
    result = _run(tmp_path, _readers(temp=th.MAX_START_PACKAGE_TEMP_C + 0.5))
    assert not result.ok and "--allow-hot-start" in result.refusals[0]
    assert _run(tmp_path, _readers(temp=th.MAX_START_PACKAGE_TEMP_C)).ok
    assert _run(tmp_path, _readers(temp=90.0), allow_hot_start=True).ok


def test_unreadable_temperature(tmp_path):
    result = _run(tmp_path, _readers(temp=None))
    assert not result.ok and "cannot read the CPU package temperature" in result.refusals[0]
    assert _run(tmp_path, _readers(temp=None), allow_hot_start=True).ok


def test_low_disk(tmp_path):
    result = _run(tmp_path, _readers(disk=th.MIN_FREE_DISK_GB - 0.1))
    assert not result.ok and "--allow-low-disk" in result.refusals[0]
    assert "18-20 GB" in result.refusals[0]
    assert _run(tmp_path, _readers(disk=th.MIN_FREE_DISK_GB)).ok
    assert _run(tmp_path, _readers(disk=1.0), allow_low_disk=True).ok


def test_unreadable_disk(tmp_path):
    assert not _run(tmp_path, _readers(disk=None)).ok
    assert _run(tmp_path, _readers(disk=None), allow_low_disk=True).ok


def test_each_allow_flag_waives_only_its_own_check(tmp_path):
    readers = _readers(pl1=253.0, temp=90.0, disk=1.0)
    result = _run(tmp_path, readers, allow_uncapped_power=True)
    assert len(result.refusals) == 2
    result = _run(tmp_path, readers, allow_uncapped_power=True, allow_hot_start=True,
                  allow_low_disk=True)
    assert result.ok and len(result.overridden) == 3


def test_a_later_passing_preflight_clears_stale_refusal_file(tmp_path):
    _run(tmp_path, _readers(pl1=253.0))
    assert (tmp_path / "thermal" / "refusal.txt").exists()
    _run(tmp_path, _readers())
    assert not (tmp_path / "thermal" / "refusal.txt").exists()


def test_sysfs_readers_on_fake_tree(tmp_path):
    rapl = tmp_path / "rapl"
    rapl.mkdir()
    for i, (name, uw) in enumerate((("long_term", 125_000_000), ("short_term", 150_000_000))):
        (rapl / f"constraint_{i}_name").write_text(name + "\n")
        (rapl / f"constraint_{i}_power_limit_uw").write_text(f"{uw}\n")
    assert th.read_rapl_limits_w(rapl) == (125.0, 150.0)
    assert th.read_rapl_limits_w(tmp_path / "missing") == (None, None)

    hw = tmp_path / "hwmon0"
    hw.mkdir()
    (hw / "name").write_text("coretemp\n")
    (hw / "temp1_label").write_text("Package id 0\n")
    (hw / "temp1_input").write_text("47000\n")
    assert th.read_package_temp_c(str(tmp_path / "hwmon*")) == 47.0
    assert th.read_package_temp_c(str(tmp_path / "nope*")) is None


# --------------------------------------------------------------------------
# guard
# --------------------------------------------------------------------------


def test_build_guard_command(tmp_path):
    cmd = th.build_guard_command(4242, tmp_path, "16,17,18,19", python="/py")
    assert cmd[0] == "/py" and cmd[1].endswith("tools/thermal_guard.py")
    assert cmd[cmd.index("--pid") + 1] == "4242"
    assert cmd[cmd.index("--mode") + 1] == "hysteresis"
    assert cmd[cmd.index("--out-prefix") + 1] == str(tmp_path / "thermal" / "guard")
    assert cmd[cmd.index("--sweep-dir") + 1] == str(tmp_path)
    assert cmd[cmd.index("--cpus") + 1] == "16,17,18,19"
    assert Path(cmd[1]).is_file()


def test_guard_is_never_eligible_for_throttle():
    survey_pid = 100
    assert not tg.eligible_for_throttle(
        200, "python tools/thermal_guard.py --pid 100 --out-prefix survey_out/S/thermal/guard",
        survey_pid)
    assert not tg.eligible_for_throttle(os.getpid(), "anything", survey_pid)
    assert tg.role_for_cmdline(
        "python tools/thermal_guard.py --out-prefix survey_out/S/thermal/guard"
    ) == "thermal_guard"
    assert tg.eligible_for_throttle(300, "python tools/survey_classify.py", survey_pid)


def test_release_restores_original_policy_affinity_not_all_cpus(monkeypatch):
    applied: dict[int, set[int]] = {}
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: applied.__setitem__(pid, set(cpus)))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {4, 5, 6, 7})  # E-core policy mask
    saved: dict[int, tg.OriginalState] = {}
    tg.apply_throttle(500, [4, 5], None, saved)
    assert applied[500] == {4, 5}
    assert saved[500].affinity == (4, 5, 6, 7)
    tg.apply_release(500, saved, also_nice=False)
    assert applied[500] == {4, 5, 6, 7}  # its policy mask, not all online CPUs
    assert 500 not in saved


def test_start_guard_launches_and_stops_a_real_guard(tmp_path):
    proc = th.start_guard(os.getpid(), tmp_path, cp.CpuPolicy(topology=None), settle_s=1.0)
    try:
        assert proc.poll() is None
        assert (tmp_path / "thermal" / th.GUARD_LOG_FILENAME).exists()
        assert os.getpgid(proc.pid) != os.getpgid(os.getpid())  # own session
    finally:
        th.stop_guard(proc)
    assert proc.poll() is not None


def test_start_guard_refuses_when_guard_exits_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(th, "GUARD_SCRIPT", tmp_path / "does_not_exist.py")
    with pytest.raises(RuntimeError, match="exited immediately"):
        th.start_guard(os.getpid(), tmp_path, cp.CpuPolicy(topology=None), settle_s=1.0)


def test_stop_guard_tolerates_none_and_finished():
    th.stop_guard(None)
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    th.stop_guard(done)


# --------------------------------------------------------------------------
# CLI wiring
# --------------------------------------------------------------------------


def test_survey_cli_flags_have_safe_defaults():
    args = cli.build_parser().parse_args(["survey"])
    assert args.cpu_policy == "none"
    assert args.max_pl1_w == th.DEFAULT_MAX_PL1_W
    assert not (args.allow_uncapped_power or args.allow_hot_start
                or args.allow_low_disk or args.no_thermal_guard)
    args = cli.build_parser().parse_args(
        ["survey", "--cpu-policy", "none", "--max-pl1-w", "100", "--allow-hot-start",
         "--allow-low-disk", "--allow-uncapped-power", "--no-thermal-guard"])
    assert args.cpu_policy == "none" and args.max_pl1_w == 100.0
    assert args.allow_hot_start and args.allow_low_disk
    assert args.allow_uncapped_power and args.no_thermal_guard


def _survey_args(tmp_path, **over):
    ns = cli.build_parser().parse_args(
        ["survey", "--output-dir", str(tmp_path / "sweep"), "--sweep-id", "T"])
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def stub_survey(monkeypatch):
    import tools.survey_classify as classify_tool
    monkeypatch.setattr(classify_tool, "require_lte_helper", lambda requested: None)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    calls: list[str] = []
    monkeypatch.setattr(cli, "_run_survey_stages",
                        lambda args, output_dir: calls.append("stages") or 0)
    return calls


def test_run_survey_refuses_on_preflight_before_stages(tmp_path, monkeypatch, stub_survey):
    monkeypatch.setattr(th, "Readers", lambda: _readers(pl1=253.0))
    rc = cli._run_survey(_survey_args(tmp_path))
    assert rc == th.EXIT_PREFLIGHT_REFUSED
    assert stub_survey == []
    assert (tmp_path / "sweep" / "thermal" / "refusal.txt").exists()


def test_run_survey_starts_and_stops_guard_around_stages(tmp_path, monkeypatch, stub_survey):
    monkeypatch.setattr(th, "Readers", lambda: _readers())
    events: list[str] = []
    monkeypatch.setattr(th, "start_guard",
                        lambda pid, out, policy: events.append("start") or object())
    monkeypatch.setattr(th, "stop_guard", lambda proc: events.append("stop"))
    monkeypatch.setattr(cli, "_run_survey_stages",
                        lambda args, output_dir: events.append("stages") or 0)
    assert cli._run_survey(_survey_args(tmp_path)) == 0
    assert events == ["start", "stages", "stop"]
    assert os.environ[cp.ENV_CPU_POLICY] == "none"


def test_run_survey_stops_guard_when_stages_raise(tmp_path, monkeypatch, stub_survey):
    monkeypatch.setattr(th, "Readers", lambda: _readers())
    events: list[str] = []
    monkeypatch.setattr(th, "start_guard", lambda pid, out, policy: events.append("start") or object())
    monkeypatch.setattr(th, "stop_guard", lambda proc: events.append("stop"))

    def boom(args, output_dir):
        raise RuntimeError("stage blew up")
    monkeypatch.setattr(cli, "_run_survey_stages", boom)
    with pytest.raises(RuntimeError):
        cli._run_survey(_survey_args(tmp_path))
    assert events == ["start", "stop"]


def test_run_survey_refuses_when_guard_cannot_start(tmp_path, monkeypatch, stub_survey):
    monkeypatch.setattr(th, "Readers", lambda: _readers())

    def fail(pid, out, policy):
        raise RuntimeError("no guard")
    monkeypatch.setattr(th, "start_guard", fail)
    assert cli._run_survey(_survey_args(tmp_path)) == th.EXIT_PREFLIGHT_REFUSED
    assert stub_survey == []


def test_no_thermal_guard_skips_guard_and_warns(tmp_path, monkeypatch, stub_survey, caplog):
    monkeypatch.setattr(th, "Readers", lambda: _readers())
    monkeypatch.setattr(th, "start_guard", lambda *a, **k: pytest.fail("guard must not start"))
    with caplog.at_level("WARNING"):
        assert cli._run_survey(_survey_args(tmp_path, no_thermal_guard=True)) == 0
    assert "WITHOUT the automatic thermal guard" in caplog.text
    assert stub_survey == ["stages"]


def test_gui_surfaces_preflight_refusal(tmp_path):
    pytest.importorskip("cellscan.gui.server")
    from cellscan.gui.server import _read_preflight_refusal
    psd = tmp_path / "psd"
    psd.mkdir()
    assert _read_preflight_refusal(psd) is None
    (tmp_path / "thermal").mkdir()
    (tmp_path / "thermal" / "refusal.txt").write_text("PL1 too high\n")
    assert _read_preflight_refusal(psd) == "PL1 too high"
