# SPDX-License-Identifier: AGPL-3.0-or-later
"""M35 phase 2 (D85): host profile, worker resolution, guard CPU list.

Synthetic machine profiles exercise the scheduling boundaries. A live-host
check covers machines with a suitable hybrid topology.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from cellscan.survey import cpu_policy, host_profile
from cellscan.survey.host_profile import AUTO, HostProfile, detect_host, resolve_workers

FIXTURES = Path(__file__).parent / "data" / "host_fixtures"
GIB_KIB = 1024 * 1024


def _meminfo(total_gib: float, available_gib: float, swap_gib: float = 8.0) -> str:
    def kib(gib: float) -> int:
        return int(gib * GIB_KIB)
    return (f"MemTotal:       {kib(total_gib)} kB\nMemFree:         1 kB\n"
            f"MemAvailable:   {kib(available_gib)} kB\n"
            f"SwapTotal:      {kib(swap_gib)} kB\nSwapFree:       {kib(swap_gib)} kB\n")


def build_tree(root: Path, *, model: str, online: str, siblings: dict[int, str],
               meminfo: str | None, cpu_core: str = "", cpu_atom: str = "") -> Path:
    (root / "proc").mkdir(parents=True)
    (root / "proc/cpuinfo").write_text(f"processor\t: 0\nmodel name\t: {model}\n")
    if meminfo is not None:
        (root / "proc/meminfo").write_text(meminfo)
    sysdir = root / "sys/devices/system/cpu"
    sysdir.mkdir(parents=True)
    (sysdir / "online").write_text(online + "\n")
    for cpu, text in siblings.items():
        d = sysdir / f"cpu{cpu}/topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(text + "\n")
    if cpu_core:
        (root / "sys/devices/cpu_core").mkdir(parents=True)
        (root / "sys/devices/cpu_core/cpus").write_text(cpu_core + "\n")
        (root / "sys/devices/cpu_atom").mkdir(parents=True)
        (root / "sys/devices/cpu_atom/cpus").write_text(cpu_atom + "\n")
    return root


def desktop_tree(tmp_path: Path, available_gib: float | None = None) -> Path:
    data = json.loads((FIXTURES / "synthetic_hybrid.json").read_text())
    meminfo = data["meminfo"]
    if available_gib is not None:
        meminfo = _meminfo(80, available_gib)
    return build_tree(
        tmp_path / "desktop", model=data["cpuinfo_model_line"].split(":", 1)[1].strip(),
        online=data["online"], siblings={int(k): v for k, v in data["siblings"].items()},
        meminfo=meminfo, cpu_core=data["cpu_core"], cpu_atom=data["cpu_atom"])


def laptop_tree(tmp_path: Path, mem_gib: float, *, name: str = "laptop") -> Path:
    """6 cores / 12 threads, non-hybrid, CPUs 0-5 = cores, 6-11 = siblings."""
    siblings = {i: f"{i},{i + 6}" for i in range(6)}
    siblings.update({i + 6: f"{i},{i + 6}" for i in range(6)})
    siblings = {k: v.replace(",", ",") for k, v in siblings.items()}
    return build_tree(tmp_path / name, model="Synthetic SMT CPU",
                      online="0-11", siblings=siblings, meminfo=_meminfo(mem_gib, mem_gib))


# -- desktop: the invariant ---------------------------------------------------


def test_desktop_fixture_profile(tmp_path):
    profile = detect_host(desktop_tree(tmp_path))
    assert profile.cpu_model == "Synthetic Hybrid CPU"
    assert profile.physical_cores == 14
    assert profile.logical_cpus == 20
    assert profile.hybrid is True
    assert profile.warnings == ()
    assert profile.mem_total_gib == pytest.approx(80.0, abs=0.01)


def test_desktop_fixture_resolves_to_8_and_2(tmp_path):
    resolved = resolve_workers(detect_host(desktop_tree(tmp_path)))
    assert (resolved.classify, resolved.decode) == (8, 2)
    assert resolved.classify_source == resolved.decode_source == "auto"


def test_desktop_guard_cpus_are_0_1_2_3(tmp_path):
    profile = detect_host(desktop_tree(tmp_path))
    assert profile.guard_cpus() == "0,1,2,3"
    # policy none (the default) on the desktop fixture
    assert cpu_policy.CpuPolicy(topology=None).guard_cpus(profile) == "0,1,2,3"


def test_live_host_matches_desktop_configuration():
    profile = detect_host()
    if not profile.hybrid or profile.physical_cores is None or profile.physical_cores < 12:
        pytest.skip("requires a hybrid CPU with at least twelve physical cores")
    assert profile.logical_cpus >= profile.physical_cores
    assert profile.guard_cpus() is not None
    assert cpu_policy.CpuPolicy(topology=None).guard_cpus() == profile.guard_cpus()
    resolved = resolve_workers(profile)
    assert resolved.decode == 2
    if profile.mem_available_gib is not None and profile.mem_available_gib >= 50.0:
        assert resolved.classify == 8
    else:  # a busy desktop: the memory bound is allowed to bite, never raise
        assert 1 <= resolved.classify <= 8


# -- laptop-like fixtures -----------------------------------------------------


@pytest.mark.parametrize("mem_gib,expected", [(8, 1), (16, 2), (32, 4), (64, 4)])
def test_six_core_worker_table(tmp_path, mem_gib, expected):
    profile = detect_host(laptop_tree(tmp_path, mem_gib))
    assert profile.physical_cores == 6 and profile.logical_cpus == 12
    assert profile.hybrid is False
    resolved = resolve_workers(profile)
    assert resolved.decode == 1
    assert resolved.classify == expected


def test_laptop_guard_cpus_are_two_cores_and_siblings(tmp_path):
    profile = detect_host(laptop_tree(tmp_path, 32))
    assert profile.guard_cpus() == "0,1,6,7"
    assert cpu_policy.CpuPolicy(topology=None).guard_cpus(profile) == "0,1,6,7"


def test_low_memory_runs_one_worker_with_warning(tmp_path, caplog):
    profile = detect_host(laptop_tree(tmp_path, 8))
    with caplog.at_level(logging.WARNING):
        resolved = resolve_workers(profile)
    assert resolved.classify == 1
    assert "below the measured memory model" in caplog.text


def test_explicit_request_is_honoured_with_warning_above_auto(tmp_path, caplog):
    profile = detect_host(laptop_tree(tmp_path, 32))
    with caplog.at_level(logging.WARNING):
        resolved = resolve_workers(profile, 6, 3)
    assert (resolved.classify, resolved.decode) == (6, 3)
    assert resolved.classify_source == "explicit"
    assert "exceeds the host's auto value" in caplog.text


def test_explicit_below_auto_is_silent(tmp_path, caplog):
    profile = detect_host(laptop_tree(tmp_path, 32))
    with caplog.at_level(logging.WARNING):
        resolved = resolve_workers(profile, 2, 0)
    assert (resolved.classify, resolved.decode) == (2, 0)
    assert caplog.text == ""


def test_floor_epsilon_gives_two_at_16_gib():
    profile = HostProfile("x", 6, 12, tuple((i,) for i in range(6)), False,
                          16.0, 16.0, 0.0, 0.0)
    assert resolve_workers(profile).classify == 2


# -- unreadable inputs --------------------------------------------------------


def test_empty_root_never_raises_and_is_conservative(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        profile = detect_host(tmp_path / "nothing")
        resolved = resolve_workers(profile)
        guard = cpu_policy.CpuPolicy(topology=None).guard_cpus(profile)
    assert profile.physical_cores is None and profile.mem_available_gib is None
    assert resolved.classify <= host_profile.UNKNOWN_MEMORY_CLASSIFY_CAP
    assert resolved.decode == 1
    assert guard == "0,1,2,3"
    assert "falls back to the fixed" in caplog.text


def test_missing_one_sibling_file_makes_topology_unknown(tmp_path):
    root = laptop_tree(tmp_path, 32)
    (root / "sys/devices/system/cpu/cpu5/topology/thread_siblings_list").unlink()
    profile = detect_host(root)
    assert profile.physical_cores is None
    assert profile.logical_cpus == 12
    assert profile.guard_cpus() is None
    assert resolve_workers(profile).decode == 1


def test_garbage_meminfo_is_unknown_memory(tmp_path):
    root = laptop_tree(tmp_path, 32)
    (root / "proc/meminfo").write_text("MemTotal: lots kB\n")
    profile = detect_host(root)
    assert profile.mem_available_gib is None
    assert resolve_workers(profile).classify <= host_profile.UNKNOWN_MEMORY_CLASSIFY_CAP


# -- argument parsing ---------------------------------------------------------


def test_parse_worker_request():
    assert host_profile.parse_worker_request("auto", minimum=1) == AUTO
    assert host_profile.parse_worker_request(" AUTO ", minimum=1) == AUTO
    assert host_profile.parse_worker_request("4", minimum=1) == 4
    assert host_profile.parse_worker_request("0", minimum=0) == 0
    with pytest.raises(ValueError):
        host_profile.parse_worker_request("0", minimum=1)
    with pytest.raises(ValueError):
        host_profile.parse_worker_request("many", minimum=1)


def test_memory_model_figure():
    assert host_profile.estimate_survey_rss_gib(8, 2) == pytest.approx(29.9)


def test_cli_parser_defaults_and_flags():
    from cellscan import cli
    args = cli.build_parser().parse_args(["survey"])
    assert args.classify_workers == AUTO and args.decode_workers == AUTO
    assert args.timeout_scale is None
    args = cli.build_parser().parse_args(
        ["survey", "--classify-workers", "3", "--decode-workers", "auto", "--timeout-scale", "2.5"])
    assert (args.classify_workers, args.decode_workers, args.timeout_scale) == (3, AUTO, 2.5)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["survey", "--timeout-scale", "0.5"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["survey", "--classify-workers", "0"])
    choices = cli.build_parser()._subparsers._group_actions[0].choices
    for sub in ("lte", "gsm", "wcdma", "nr", "survey"):
        assert "--timeout-scale" in choices[sub].format_help()
