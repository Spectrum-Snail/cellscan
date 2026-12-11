# SPDX-License-Identifier: AGPL-3.0-or-later
"""Resource sampler and optional thermal guard for a running `cellscan survey`.

Replaces the ad-hoc guard embedded in a per-sweep telemetry copy
(`survey_out/<sweep-id>/telemetry/sampler.py`) with a reusable tool. Writes the
same `<out-prefix>_system.csv` / `<out-prefix>_tasks.csv` column layout that
sampler.py wrote, so the existing `analyse.py` / `pertask.py` helpers keep
working unchanged against its output.

Uses only the standard library and `/proc`, `/sys` — psutil is installed on
this host but is not a declared dependency of this project (see
pyproject.toml), and CLAUDE.md rule 6 requires asking before adding one.
Everything sampler.py used psutil for (process discovery, CPU%, RSS,
nice, CPU affinity, package temperature, system CPU/RAM/swap) is available
from `/proc` and `os.sched_*`/`os.*priority` on Linux without it.

Operator rules this tool preserves (see docs/THERMAL_POWER_CAP.md and the
project memory note `cpu-thermal-limit-surveys`):
  - throttle only the survey's descendant *worker* processes;
  - never throttle the survey process itself;
  - never throttle the OTA capture tool (it cannot be un-niced without root, and a
    niced parent would leak niceness into later OTA capture sessions);
  - meant to be launched detached (`setsid nohup ... &`) alongside a survey.

Modes:
  log         -- sample and record only; never touches nice or affinity.
  throttle    -- at >= --temp-limit, pin eligible descendants' CPU affinity
                 to --cpus, and never release.
  hysteresis  -- throttle at >= --temp-limit; once temperature has stayed
                 <= --release-temp for --release-s seconds, restore each
                 affected process's original affinity. A throttle also
                 ends on its own after --max-throttle-s seconds even if
                 the package never cooled to --release-temp (0 disables
                 that limit); the guard is then re-armed and throttles
                 again at the next sample >= --temp-limit.

Throttling pins CPU affinity only by default. Setting nice is deliberately
NOT part of the default: an unprivileged process can raise its own niceness
(e.g. to 19) but cannot lower it back down without CAP_SYS_NICE, so a nice
change applied by an unprivileged thermal_guard cannot be undone by an
unprivileged thermal_guard's own release step. `--also-nice` opts into it
anyway; see its `--help` text and docs/THERMAL_POWER_CAP.md.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import glob
import json
import logging
import os
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import functools

from cellscan.capture import registry as _capture_registry

# Read once per guard process: the backends present do not change while it
# runs, and the guard checks every process on every sample.
capture_process_names = functools.cache(_capture_registry.capture_process_names)

LOGGER = logging.getLogger("thermal_guard")

DEFAULT_INTERVAL_S = 10.0
DEFAULT_TEMP_LIMIT_C = 95.0
DEFAULT_RELEASE_TEMP_C = 85.0
DEFAULT_RELEASE_S = 60.0
# Hysteresis-mode ceiling on one continuous throttle. In live sweep
# one capped sweep (D60) the guard throttled once at 98 C and never released
# for the remaining 651 s: the throttled package ran at 82-98 C, so the
# cooled-release condition (<= 85 C for 60 s) was never met and the
# hysteresis behaved as a latch at ~40% classification throughput.
DEFAULT_MAX_THROTTLE_S = 180.0
RELEASE_REASON_COOLED = "cooled"
RELEASE_REASON_TIMEOUT = "timeout"
DEFAULT_THROTTLE_CPUS = "0,1,2,3"
DEFAULT_THROTTLE_NICE = 19
DEFAULT_WARN_TEMP_C = 95.0
DEFAULT_WATCH_INTERVAL_S = 2.0

# Operator control-file commands (see docs/THERMAL_POWER_CAP.md "Manual mode
# / operator override"). Obeyed by every mode, not only --mode manual.
CONTROL_COMMANDS = ("manual", "auto", "throttle", "release", "status")
# "status" is a `ctl` subcommand only, never written to the control file
# itself; the file only ever holds one of the first four.
CONTROL_FILE_COMMANDS = ("manual", "auto", "throttle", "release")

CLK_TCK = os.sysconf("SC_CLK_TCK")

ROLE_PATTERN = re.compile(
    r"(survey_\w+|lte_cellsearch_file|ssb_file_test|grgsm_\w+|srsue|wcdma_spike)"
)

# Substring of this tool's own command line (`.../tools/thermal_guard.py`).
GUARD_CMDLINE_MARKER = "thermal_guard"

RAPL_PACKAGE_DIR = Path("/sys/class/powercap/intel-rapl:0")


# --------------------------------------------------------------------------
# Pure decision logic (unit-testable without /proc or /sys).
# --------------------------------------------------------------------------


@dataclass
class ThrottleState:
    """Mutable state carried between samples for the hysteresis decision."""

    throttled: bool = False
    below_release_since: float | None = None
    throttled_since: float | None = None
    # "cooled" or "timeout": why the most recent release happened.
    last_release_reason: str | None = None
    timed_releases: int = 0


def decide_action(
    *,
    mode: str,
    temp_c: float | None,
    state: ThrottleState,
    now: float,
    temp_limit_c: float = DEFAULT_TEMP_LIMIT_C,
    release_temp_c: float = DEFAULT_RELEASE_TEMP_C,
    release_s: float = DEFAULT_RELEASE_S,
    max_throttle_s: float = DEFAULT_MAX_THROTTLE_S,
) -> str:
    """Decide this sample's action and update `state` in place.

    Returns one of "none", "throttle", "release". Pure given its inputs:
    no I/O, so it is unit-testable with a synthetic temperature history.

    `mode == "log"` never throttles. `mode == "manual"` also never throttles
    or releases on its own -- the operator decides, via the control file
    (`poll_control_file`/`effective_mode`), not this function; it is
    accepted here so a caller can pass `effective_mode(...)` straight
    through without a separate branch. `mode == "throttle"` throttles once
    `temp_c >= temp_limit_c` and never releases (the original sampler.py
    behaviour). `mode == "hysteresis"` throttles the same way but releases
    after `temp_c <= release_temp_c` has held continuously for `release_s`
    seconds, or, failing that, once it has been throttled for
    `max_throttle_s` seconds (0 disables this limit); after either release
    the guard is re-armed and may throttle again. `state.last_release_reason`
    is "cooled" or "timeout" and `state.timed_releases` counts timeouts.
    """
    if mode in ("log", "manual"):
        return "none"
    if temp_c is None:
        # Unknown temperature: never newly throttle, never release early.
        return "none"

    if mode == "throttle":
        if not state.throttled and temp_c >= temp_limit_c:
            state.throttled = True
            return "throttle"
        return "none"

    if mode == "hysteresis":
        if not state.throttled:
            if temp_c >= temp_limit_c:
                state.throttled = True
                state.below_release_since = None
                state.throttled_since = now
                return "throttle"
            return "none"
        # Currently throttled: watch for a sustained drop below release_temp_c.
        if temp_c <= release_temp_c:
            if state.below_release_since is None:
                state.below_release_since = now
            elif now - state.below_release_since >= release_s:
                state.throttled = False
                state.below_release_since = None
                state.throttled_since = None
                state.last_release_reason = RELEASE_REASON_COOLED
                return "release"
        else:
            state.below_release_since = None
        if (max_throttle_s > 0 and state.throttled_since is not None
                and now - state.throttled_since >= max_throttle_s):
            state.throttled = False
            state.below_release_since = None
            state.throttled_since = None
            state.last_release_reason = RELEASE_REASON_TIMEOUT
            state.timed_releases += 1
            return "release"
        return "none"

    raise ValueError(f"unknown mode: {mode!r}")


def eligible_for_throttle(pid: int, cmdline: str, survey_pid: int) -> bool:
    """True if `pid` may be niced/pinned: not the survey process itself, and
    not a capture-tool process (CLAUDE.md/memory rule: it cannot be
    un-niced without root, and a niced parent leaks niceness into later
    OTA capture sessions)."""
    if pid == survey_pid:
        return False
    if any(name in cmdline for name in capture_process_names()):
        return False
    # The guard is itself a descendant of the survey when `cellscan survey`
    # launches it automatically (docs/ARCHITECTURE.md D59); it must never
    # throttle itself, nor another guard instance.
    if pid == os.getpid() or GUARD_CMDLINE_MARKER in cmdline:
        return False
    return True


def find_descendants(pid_to_ppid: dict[int, int], root: int) -> set[int]:
    """Pure BFS over a pid->ppid map. Testable with a synthetic map."""
    children: dict[int, list[int]] = {}
    for pid, ppid in pid_to_ppid.items():
        children.setdefault(ppid, []).append(pid)
    out: set[int] = set()
    frontier = [root]
    while frontier:
        nxt: list[int] = []
        for p in frontier:
            for c in children.get(p, []):
                if c not in out:
                    out.add(c)
                    nxt.append(c)
        frontier = nxt
    return out


def default_control_file_path() -> Path:
    """Default operator control-file path: `$XDG_RUNTIME_DIR/thermal_guard/
    control`, falling back to `/tmp/thermal_guard-$UID/control` when
    XDG_RUNTIME_DIR is unset. Overridable with `--control-file`."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        return Path(runtime_dir) / "thermal_guard" / "control"
    return Path(f"/tmp/thermal_guard-{os.getuid()}/control")


def parse_control_command(raw: str) -> str | None:
    """Parse the control file's content down to one recognised command, or
    None if the file is empty/unrecognised. Only the first non-blank line
    matters (a timestamp may follow on a second line); matching is
    case-insensitive and surrounding whitespace is ignored. Pure function,
    no I/O -- unit-testable directly."""
    for line in raw.splitlines():
        token = line.strip().lower()
        if token:
            return token if token in CONTROL_FILE_COMMANDS else None
    return None


@dataclass
class ControlState:
    """Mutable state carried between polls of the operator control file.

    `suspended` is the persistent manual/auto override: True after an
    explicit `manual` command, False after an explicit `auto` command
    (or before any command has ever been seen). `last_mtime` lets
    `poll_control_file` act on a given file update exactly once, so a
    stale `throttle` command left in the file doesn't get re-applied
    (e.g. to children created after a later, explicit `release`).
    """

    suspended: bool = False
    last_mtime: float | None = None
    last_command: str | None = None


def poll_control_file(path: Path, state: ControlState) -> str | None:
    """Read `path` if it exists and has changed (by mtime) since the last
    poll, and return the new command if it is one of `manual`/`auto`/
    `throttle`/`release`. Updates `state.suspended` in place for `manual`/
    `auto`; `throttle`/`release` are left to the caller to actually apply
    (this function only performs the file I/O and the once-per-update
    parse, not the throttle/release action itself, so it stays testable
    without mocking `os.sched_setaffinity`).

    Returns None if the file is missing, unreadable, unchanged since the
    last poll, or does not parse to a recognised command.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    if state.last_mtime is not None and st.st_mtime == state.last_mtime:
        return None
    state.last_mtime = st.st_mtime
    try:
        raw = path.read_text()
    except OSError:
        return None
    command = parse_control_command(raw)
    if command is None:
        return None
    state.last_command = command
    if command == "manual":
        state.suspended = True
    elif command == "auto":
        state.suspended = False
    return command


def effective_mode(configured_mode: str, suspended: bool) -> str:
    """The mode `decide_action` should actually use this sample: `manual`
    whenever the operator has suspended automatic decisions (control-file
    `manual`) or the guard was launched with `--mode manual`, otherwise the
    guard's own configured `--mode`."""
    return "manual" if (suspended or configured_mode == "manual") else configured_mode


def role_for_cmdline(cmdline: str) -> str:
    if GUARD_CMDLINE_MARKER in cmdline:
        # Checked first: the guard's own `--out-prefix survey_out/...` would
        # otherwise match ROLE_PATTERN's `survey_\w+`.
        return "thermal_guard"
    for name in capture_process_names():
        if name in cmdline:
            return f"capture:{name}"
    m = ROLE_PATTERN.search(cmdline)
    return m.group(1) if m else "other"


def compute_cpu_pct(
    prev_ticks: int, prev_time: float, cur_ticks: int, cur_time: float
) -> float:
    """CPU percent (of one core) between two (cpu-ticks, wall-time) samples."""
    dt = cur_time - prev_time
    if dt <= 0:
        return 0.0
    d_ticks = cur_ticks - prev_ticks
    if d_ticks < 0:
        return 0.0
    return 100.0 * (d_ticks / CLK_TCK) / dt


def compute_rapl_power_w(
    prev_energy_uj: int, prev_time: float, cur_energy_uj: int, cur_time: float,
    max_energy_range_uj: int | None,
) -> float | None:
    """Average package power in watts between two energy_uj samples,
    handling one counter wraparound (RAPL energy_uj is a wrapping counter)."""
    dt = cur_time - prev_time
    if dt <= 0:
        return None
    d_uj = cur_energy_uj - prev_energy_uj
    if d_uj < 0:
        if max_energy_range_uj is None:
            return None
        d_uj += max_energy_range_uj
    return (d_uj / 1_000_000.0) / dt


# --------------------------------------------------------------------------
# /proc and /sys access (thin, individually mockable I/O helpers).
# --------------------------------------------------------------------------


def list_pids() -> list[int]:
    out = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            out.append(int(name))
    return out


def read_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    parts = [p.decode(errors="replace") for p in raw.split(b"\0") if p]
    return " ".join(parts)


def parse_stat(pid: int) -> dict | None:
    """Parse /proc/<pid>/stat. The comm field (2nd field) is parenthesised
    and may itself contain spaces or parens, so split around the *last*
    ')' rather than naive whitespace splitting."""
    try:
        content = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    try:
        rparen = content.rindex(")")
    except ValueError:
        return None
    before = content[:rparen]
    after = content[rparen + 1:].split()
    pid_field = before.split("(", 1)[0].strip()
    # after[]: state, ppid, pgrp, session, tty_nr, tpgid, flags, minflt, ...
    # indices (0-based) matching `man proc` field numbers minus the first 2
    # (pid, comm) already split off above: field 3 (state) -> after[0],
    # field 4 (ppid) -> after[1]; field 14 (utime) -> after[11];
    # field 15 (stime) -> after[12]; field 19 (nice) -> after[16].
    try:
        ppid = int(after[1])
        utime = int(after[11])
        stime = int(after[12])
        nice = int(after[16])
    except (IndexError, ValueError):
        return None
    return {
        "pid": int(pid_field),
        "ppid": ppid,
        "utime": utime,
        "stime": stime,
        "nice": nice,
    }


def read_rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                kib = int(line.split()[1])
                return kib / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def read_package_temp_c() -> float | None:
    """Find coretemp's 'Package id 0' sensor under /sys/class/hwmon."""
    best_fallback: float | None = None
    for hwmon_dir in glob.glob("/sys/class/hwmon/hwmon*"):
        name_path = Path(hwmon_dir, "name")
        try:
            if name_path.read_text().strip() != "coretemp":
                continue
        except OSError:
            continue
        for label_path in glob.glob(os.path.join(hwmon_dir, "temp*_label")):
            try:
                label = Path(label_path).read_text().strip()
            except OSError:
                continue
            input_path = label_path.replace("_label", "_input")
            try:
                milli_c = int(Path(input_path).read_text().strip())
            except (OSError, ValueError):
                continue
            value_c = milli_c / 1000.0
            if label.startswith("Package"):
                return value_c
            if best_fallback is None or value_c > best_fallback:
                best_fallback = value_c
    return best_fallback


def read_coretemp_sensors() -> dict[str, float]:
    """Return {label: temp_c} for every coretemp hwmon sensor found under
    /sys/class/hwmon -- the package sensor ("Package id 0") and each
    per-core sensor ("Core N"). Used for the manual-mode/`watch` status
    line's "hottest core" figure; `read_package_temp_c` above is left
    untouched to avoid disturbing its existing behaviour."""
    out: dict[str, float] = {}
    for hwmon_dir in glob.glob("/sys/class/hwmon/hwmon*"):
        name_path = Path(hwmon_dir, "name")
        try:
            if name_path.read_text().strip() != "coretemp":
                continue
        except OSError:
            continue
        for label_path in glob.glob(os.path.join(hwmon_dir, "temp*_label")):
            try:
                label = Path(label_path).read_text().strip()
            except OSError:
                continue
            input_path = label_path.replace("_label", "_input")
            try:
                milli_c = int(Path(input_path).read_text().strip())
            except (OSError, ValueError):
                continue
            out[label] = milli_c / 1000.0
    return out


def read_hottest_core_temp_c() -> float | None:
    """Highest per-core ("Core N") coretemp reading, or None if no per-core
    sensor is found. Deliberately excludes the package sensor itself."""
    core_vals = [v for label, v in read_coretemp_sensors().items()
                 if label.startswith("Core")]
    return max(core_vals) if core_vals else None


def read_proc_stat_cpu_totals() -> tuple[int, int] | None:
    """Return (idle_ticks, total_ticks) from the aggregate 'cpu' line of
    /proc/stat."""
    try:
        with open("/proc/stat") as f:
            line = f.readline()
    except OSError:
        return None
    fields = line.split()
    if not fields or fields[0] != "cpu":
        return None
    nums = [int(x) for x in fields[1:]]
    if len(nums) < 4:
        return None
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)  # idle + iowait
    total = sum(nums)
    return idle, total


def read_meminfo_gib() -> tuple[float, float, float]:
    """Return (ram_used_gib, ram_avail_gib, swap_used_gib) from /proc/meminfo."""
    vals: dict[str, int] = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, _, rest = line.partition(":")
            rest = rest.strip().split()
            if rest and rest[0].isdigit():
                vals[key] = int(rest[0])  # kB
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", 0)
    swap_total = vals.get("SwapTotal", 0)
    swap_free = vals.get("SwapFree", 0)
    ram_used_gib = (total - avail) / (1024.0 * 1024.0)
    ram_avail_gib = avail / (1024.0 * 1024.0)
    swap_used_gib = (swap_total - swap_free) / (1024.0 * 1024.0)
    return ram_used_gib, ram_avail_gib, swap_used_gib


def read_rapl_limits_w() -> dict[str, float | None]:
    """Read the current PL1 (long_term) / PL2 (short_term) power limits, in
    watts, from the intel-rapl:0 package domain. Read-only; never writes."""
    out: dict[str, float | None] = {"pl1_w": None, "pl2_w": None}
    for idx, key in ((0, "pl1_w"), (1, "pl2_w")):
        name_path = RAPL_PACKAGE_DIR / f"constraint_{idx}_name"
        limit_path = RAPL_PACKAGE_DIR / f"constraint_{idx}_power_limit_uw"
        try:
            name = name_path.read_text().strip()
            limit_uw = int(limit_path.read_text().strip())
        except (OSError, ValueError):
            continue
        # long_term == PL1, short_term == PL2 (Intel RAPL naming; see
        # docs/THERMAL_POWER_CAP.md).
        if name in ("long_term", "short_term"):
            out["pl1_w" if name == "long_term" else "pl2_w"] = limit_uw / 1_000_000.0
    return out


def read_rapl_energy_uj() -> int | None:
    try:
        return int((RAPL_PACKAGE_DIR / "energy_uj").read_text().strip())
    except (OSError, ValueError):
        return None


def read_rapl_max_energy_range_uj() -> int | None:
    try:
        return int((RAPL_PACKAGE_DIR / "max_energy_range_uj").read_text().strip())
    except (OSError, ValueError):
        return None


def pid_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def find_pid_by_match(substring: str) -> int | None:
    """Find the process whose cmdline contains `substring`, preferring the
    lowest pid among matches (heuristic: the first such process started is
    usually the top of that subtree, e.g. the `cellscan survey` process
    itself rather than one of its later children). The guard's own pid and
    its ancestor chain (shell/`timeout`/`sudo` wrappers, whose cmdlines can
    also contain `substring`) are excluded."""
    excluded = set()
    pid = os.getpid()
    while pid and pid not in excluded:
        excluded.add(pid)
        st = parse_stat(pid)
        pid = st["ppid"] if st else 0
    matches = []
    for pid in list_pids():
        if pid in excluded:
            continue
        cmdline = read_cmdline(pid)
        if substring in cmdline:
            matches.append(pid)
    if not matches:
        return None
    return min(matches)


# --------------------------------------------------------------------------
# Throttle/release actions.
# --------------------------------------------------------------------------


@dataclass
class OriginalState:
    # None when --also-nice was not used (nice was never touched for this
    # pid, so there is nothing to restore) or when the original value could
    # not be read.
    nice: int | None
    affinity: tuple[int, ...] | None


def all_online_cpus() -> tuple[int, ...]:
    """Best-effort "all online CPUs" for restoring a process whose
    pre-throttle affinity is unknown (e.g. an inherited-pinned child seen
    for the first time at release, with no tracked parent)."""
    try:
        return tuple(sorted(os.sched_getaffinity(0)))
    except OSError:
        return tuple(range(os.cpu_count() or 1))


def apply_throttle(pid: int, cpus: list[int], throttle_nice: int | None,
                    saved: dict[int, OriginalState]) -> None:
    """Pin `pid`'s CPU affinity to `cpus`. Also sets nice to `throttle_nice`
    only when it is not None (i.e. --also-nice was given) -- see the module
    docstring for why nice is not part of the default throttle."""
    try:
        if pid not in saved:
            try:
                affinity = tuple(sorted(os.sched_getaffinity(pid)))
            except OSError:
                affinity = None
            nice_orig: int | None = None
            if throttle_nice is not None:
                try:
                    nice_orig = os.getpriority(os.PRIO_PROCESS, pid)
                except OSError:
                    nice_orig = None
            saved[pid] = OriginalState(nice=nice_orig, affinity=affinity)
        os.sched_setaffinity(pid, set(cpus))
        if throttle_nice is not None:
            try:
                os.setpriority(os.PRIO_PROCESS, pid, throttle_nice)
            except (ProcessLookupError, PermissionError, OSError) as exc:
                LOGGER.debug("nice throttle failed for pid %d: %s", pid, exc)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        LOGGER.debug("affinity throttle failed for pid %d: %s", pid, exc)


def apply_release(pid: int, saved: dict[int, OriginalState],
                   also_nice: bool) -> tuple[bool, bool | None]:
    """Restore `pid`'s pre-throttle affinity and, only if `also_nice`, its
    pre-throttle nice. These are two independent try/except blocks: a
    PermissionError restoring nice (the expected outcome for an
    unprivileged process lowering niceness back down -- needs
    CAP_SYS_NICE) must never prevent the affinity restore from running.

    Returns `(affinity_restored, nice_restored)`. `nice_restored` is None
    when `also_nice` is False (nice was never touched, so there is nothing
    to report). `pid` is removed from `saved` (considered no longer
    throttled) only when affinity was actually restored or the process is
    gone -- if affinity restore fails, `pid` stays in `saved` so callers
    (and the CSV `throttled` column) keep reporting it as still pinned.
    """
    original = saved.get(pid)
    if original is None:
        return True, None

    affinity_restored = False
    try:
        target = original.affinity if original.affinity else all_online_cpus()
        os.sched_setaffinity(pid, set(target))
        affinity_restored = True
    except ProcessLookupError:
        affinity_restored = True  # process is gone; nothing left to restore
    except (PermissionError, OSError) as exc:
        LOGGER.warning("affinity release failed for pid %d: %s", pid, exc)

    nice_restored: bool | None = None
    if also_nice:
        nice_restored = False
        try:
            if original.nice is not None:
                os.setpriority(os.PRIO_PROCESS, pid, original.nice)
            nice_restored = True
        except ProcessLookupError:
            nice_restored = True
        except (PermissionError, OSError) as exc:
            LOGGER.warning("nice release failed for pid %d: %s "
                           "(expected without CAP_SYS_NICE)", pid, exc)

    if affinity_restored:
        saved.pop(pid, None)

    nice_desc = "" if nice_restored is None else (
        " nice=restored" if nice_restored else " nice=FAILED(needs root)")
    if affinity_restored:
        LOGGER.info("released pid %d: affinity=restored%s", pid, nice_desc)
    else:
        LOGGER.warning("release incomplete for pid %d: affinity=FAILED "
                        "(still pinned)%s", pid, nice_desc)

    return affinity_restored, nice_restored


def release_descendants(
    descendants: set[int],
    pid_to_ppid: dict[int, int],
    saved: dict[int, OriginalState],
    cpus: list[int],
    also_nice: bool,
) -> None:
    """Release every explicitly-tracked pid in `saved`, then sweep the
    current descendant set for pids that were never in `saved` but are
    still pinned to the throttle CPU set -- children forked *after* their
    parent was pinned inherit the parent's affinity mask automatically
    (Linux `fork()` copies it), so thermal_guard never touched them
    directly and they are not in `saved`. Each such pid is restored to the
    affinity its nearest tracked ancestor had before throttling, or to all
    online CPUs if no tracked ancestor can be found.
    """
    # Snapshot before popping, so inherited-pinned children can still look
    # up an ancestor's pre-throttle affinity after that ancestor is released.
    pre_release = dict(saved)
    for pid in list(saved.keys()):
        apply_release(pid, saved, also_nice)

    cpus_set = set(cpus)
    for pid in descendants:
        if pid in pre_release:
            continue  # already handled above
        try:
            cur_affinity = set(os.sched_getaffinity(pid))
        except OSError:
            continue
        if cur_affinity != cpus_set:
            continue  # not pinned to the throttle set; leave it alone

        restore_to: tuple[int, ...] = all_online_cpus()
        ppid = pid_to_ppid.get(pid)
        seen: set[int] = set()
        while ppid is not None and ppid not in seen:
            seen.add(ppid)
            ancestor = pre_release.get(ppid)
            if ancestor is not None and ancestor.affinity:
                restore_to = ancestor.affinity
                break
            ppid = pid_to_ppid.get(ppid)

        try:
            os.sched_setaffinity(pid, set(restore_to))
            LOGGER.info("released inherited-pinned pid %d: affinity=restored "
                        "(to %s)", pid, sorted(restore_to))
        except (ProcessLookupError, PermissionError, OSError) as exc:
            LOGGER.warning("affinity release failed for inherited-pinned "
                            "pid %d: %s", pid, exc)


# --------------------------------------------------------------------------
# Main sampling loop.
# --------------------------------------------------------------------------


def format_status_line(
    *,
    now_utc: str,
    pkg_temp_c: float | None,
    hottest_core_c: float | None,
    pl1_w: float | None,
    pl2_w: float | None,
    power_w: float | None,
    cpu_pct_sys: float | None,
    ram_used_gib: float | None,
    ram_avail_gib: float | None,
    n_desc: int | None,
    pinned: int | None,
    override: str,
    warn_temp_c: float,
) -> list[str]:
    """Format the manual-mode/`watch` one-line status, plus a trailing
    WARNING line when `pkg_temp_c >= warn_temp_c`. Pure function of its
    inputs (no I/O), so it is unit-testable without /proc or /sys."""

    def fmt(value: float | int | None, unit: str = "", ndigits: int = 1) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, int):
            return f"{value}{unit}"
        return f"{value:.{ndigits}f}{unit}"

    line = (
        f"{now_utc} pkg={fmt(pkg_temp_c, 'C')} "
        f"hottest_core={fmt(hottest_core_c, 'C')} "
        f"PL1={fmt(pl1_w, 'W')} PL2={fmt(pl2_w, 'W')} power={fmt(power_w, 'W')} "
        f"cpu={fmt(cpu_pct_sys, '%')} ram_used={fmt(ram_used_gib, 'GiB', 2)} "
        f"ram_avail={fmt(ram_avail_gib, 'GiB', 2)} desc={fmt(n_desc)} "
        f"pinned={fmt(pinned)} override={override}"
    )
    lines = [line]
    if pkg_temp_c is not None and pkg_temp_c >= warn_temp_c:
        lines.append(
            f"WARNING: package temperature {pkg_temp_c:.1f}C >= "
            f"--warn-temp {warn_temp_c:.1f}C"
        )
    return lines


def find_newest_matching(pattern: str) -> Path | None:
    """Newest (by mtime) file matching a glob `pattern`, or None. Used by
    `ctl status --csv` to find the newest guard system CSV when a glob is
    passed instead of one literal path."""
    matches = [Path(p) for p in glob.glob(pattern)]
    if not matches:
        literal = Path(pattern)
        return literal if literal.exists() else None
    return max(matches, key=lambda p: p.stat().st_mtime)


def read_last_csv_line(path: Path) -> str | None:
    """Last non-empty line of a CSV file, or None if it has none. Reads the
    whole file -- these guard CSVs are small telemetry logs, not a
    performance-sensitive path."""
    try:
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    except OSError:
        return None
    return lines[-1] if lines else None


def read_free_disk_gb(sweep_dir: Path | None) -> float | str:
    """Free space (GB, 2 d.p.) on the filesystem holding the sweep directory
    -- the survey's data filesystem (M30, D75) -- or "" when there is no sweep
    directory or it cannot be read."""
    if sweep_dir is None:
        return ""
    try:
        return round(shutil.disk_usage(sweep_dir).free / 1_000_000_000, 2)
    except OSError:
        return ""


def stage_now(sweep_dir: Path | None) -> str:
    if sweep_dir is None:
        return "-"
    cur = []
    for f in glob.glob(str(sweep_dir / "**" / "*stage_status*.json"), recursive=True):
        try:
            d = json.loads(Path(f).read_text())
            if d.get("status") == "running":
                cur.append(str(d.get("stage")))
        except (OSError, ValueError):
            pass
    return "+".join(sorted(set(cur))) or "-"


def do_throttle_action(
    descendants: set[int], survey_pid: int, cpus: list[int],
    throttle_nice: int | None, saved_states: dict[int, OriginalState],
) -> None:
    """Pin every eligible descendant now. Shared by the automatic
    throttle/hysteresis decision and an operator `ctl throttle` command, so
    both go through the same exclusions (never the survey pid, never
    the OTA capture tool)."""
    for pid in descendants:
        cmdline = read_cmdline(pid)
        if eligible_for_throttle(pid, cmdline, survey_pid):
            apply_throttle(pid, cpus, throttle_nice, saved_states)


def do_release_action(
    descendants: set[int], pid_to_ppid: dict[int, int],
    saved_states: dict[int, OriginalState], cpus: list[int], also_nice: bool,
) -> None:
    """Restore affinity (and, if `also_nice`, nice) for every throttled
    descendant now. Shared by the automatic hysteresis release and an
    operator `ctl release` command."""
    release_descendants(descendants, pid_to_ppid, saved_states, cpus, also_nice)


def run(args: argparse.Namespace) -> int:
    survey_pid = args.pid
    if survey_pid is None:
        survey_pid = find_pid_by_match(args.match)
        if survey_pid is None:
            LOGGER.error("no process found matching %r", args.match)
            return 1
        LOGGER.info("matched survey pid %d for %r", survey_pid, args.match)

    if not pid_alive(survey_pid):
        LOGGER.error("pid %d is not running", survey_pid)
        return 1

    out_prefix = args.out_prefix
    sys_path = Path(f"{out_prefix}_system.csv")
    tasks_path = Path(f"{out_prefix}_tasks.csv")
    sys_path.parent.mkdir(parents=True, exist_ok=True)

    sysf = open(sys_path, "w", newline="")
    tf = open(tasks_path, "w", newline="")
    sw = csv.writer(sysf)
    tw = csv.writer(tf)
    sw.writerow(["utc", "pkg_temp_c", "cpu_pct", "ram_used_gib", "ram_avail_gib",
                 "swap_used_gib", "n_desc", "stage_running", "throttled",
                 "rapl_pl1_w", "rapl_pl2_w", "rapl_power_w", "override",
                 "free_disk_gb"])
    tw.writerow(["utc", "pid", "ppid", "role", "cpu_pct", "rss_mib", "nice", "cmd",
                 "throttled"])

    cpus = [int(c) for c in args.cpus.split(",")]
    throttle_nice: int | None = args.throttle_nice if args.also_nice else None
    state = ThrottleState()
    saved_states: dict[int, OriginalState] = {}
    prev_task_samples: dict[int, tuple[int, float]] = {}
    prev_cpu_totals: tuple[int, int] | None = None
    prev_rapl: tuple[int, float] | None = None
    max_energy_range_uj = read_rapl_max_energy_range_uj()
    control_path = args.control_file or default_control_file_path()
    control_state = ControlState()

    LOGGER.info("thermal_guard mode=%s survey_pid=%d interval=%.0fs "
                "temp_limit=%.1fC release_temp=%.1fC release_s=%.0f "
                "max_throttle_s=%.0f control_file=%s", args.mode, survey_pid,
                args.interval, args.temp_limit, args.release_temp,
                args.release_s, args.max_throttle_s, control_path)

    def _terminate(signum: int, _frame: object) -> None:
        # `cellscan survey` stops its auto-launched guard with SIGTERM at
        # survey end (docs/ARCHITECTURE.md D59); unwind through the `finally`
        # below so the CSVs are closed and any pinned pid is restored.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _terminate)

    try:
        while pid_alive(survey_pid):
            now_wall = time.time()
            now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_wall))

            pid_to_ppid: dict[int, int] = {}
            stats: dict[int, dict] = {}
            for pid in list_pids():
                st = parse_stat(pid)
                if st is None:
                    continue
                stats[pid] = st
                pid_to_ppid[pid] = st["ppid"]

            descendants = find_descendants(pid_to_ppid, survey_pid)
            all_pids = [survey_pid] + sorted(descendants) if survey_pid in stats else sorted(descendants)

            temp = read_package_temp_c()

            # Operator control file: obeyed by every mode (CLAUDE.md-style
            # override; see docs/THERMAL_POWER_CAP.md "Manual mode /
            # operator override"). `manual`/`auto` change the persistent
            # suspend state; `throttle`/`release` are one-shot actions
            # applied immediately, exactly once per file update.
            control_command = poll_control_file(control_path, control_state)
            if control_command == "throttle":
                do_throttle_action(descendants, survey_pid, cpus, throttle_nice, saved_states)
                state.throttled = True
                state.below_release_since = None
                state.throttled_since = now_wall
                LOGGER.warning("operator control: throttled %d descendant(s) "
                                "(ctl throttle)", len(saved_states))
            elif control_command == "release":
                do_release_action(descendants, pid_to_ppid, saved_states, cpus, args.also_nice)
                state.throttled = False
                state.below_release_since = None
                state.throttled_since = None
                LOGGER.info("operator control: released throttle (ctl release)")
            elif control_command in ("manual", "auto"):
                LOGGER.info("operator control: %s (automatic decisions %s)",
                            control_command,
                            "suspended" if control_state.suspended else "resumed")

            mode_now = effective_mode(args.mode, control_state.suspended)
            # decide_action() clears throttled_since on release; keep it to
            # report how long a timed-out throttle lasted.
            throttle_started_wall = state.throttled_since
            action = decide_action(
                mode=mode_now, temp_c=temp, state=state, now=now_wall,
                temp_limit_c=args.temp_limit, release_temp_c=args.release_temp,
                release_s=args.release_s, max_throttle_s=args.max_throttle_s,
            )
            if action == "throttle":
                do_throttle_action(descendants, survey_pid, cpus, throttle_nice, saved_states)
                LOGGER.warning("throttled %d descendant(s) at %.1fC", len(saved_states), temp or -1)
            elif action == "release" and state.last_release_reason == RELEASE_REASON_TIMEOUT:
                held_s = (now_wall - throttle_started_wall
                          if throttle_started_wall is not None else args.max_throttle_s)
                do_release_action(descendants, pid_to_ppid, saved_states, cpus, args.also_nice)
                LOGGER.warning(
                    "timed release at %.1fC after %.0fs throttled (max_throttle_s=%.0f): "
                    "the throttle did not bring the package to the release temperature "
                    "(<= %.1fC for %.0fs); timed releases so far: %d%s",
                    temp if temp is not None else float("nan"), held_s,
                    args.max_throttle_s, args.release_temp, args.release_s,
                    state.timed_releases,
                    f"; {len(saved_states)} pid(s) still pinned: {sorted(saved_states)}"
                    if saved_states else "")
            elif action == "release":
                do_release_action(descendants, pid_to_ppid, saved_states, cpus, args.also_nice)
                if saved_states:
                    LOGGER.warning(
                        "release after temp <= %.1fC for %.0fs is incomplete: "
                        "%d pid(s) still pinned: %s",
                        args.release_temp, args.release_s, len(saved_states),
                        sorted(saved_states),
                    )
                else:
                    LOGGER.info("released throttle after temp <= %.1fC for %.0fs",
                                args.release_temp, args.release_s)

            for pid in all_pids:
                st = stats.get(pid)
                if st is None:
                    prev_task_samples.pop(pid, None)
                    continue
                cmdline = read_cmdline(pid)
                cur_ticks = st["utime"] + st["stime"]
                prev = prev_task_samples.get(pid)
                cpu_pct = 0.0
                if prev is not None:
                    cpu_pct = compute_cpu_pct(prev[0], prev[1], cur_ticks, now_wall)
                prev_task_samples[pid] = (cur_ticks, now_wall)
                rss = read_rss_mib(pid)
                tw.writerow([now_utc, pid, st["ppid"], role_for_cmdline(cmdline),
                             round(cpu_pct, 1), round(rss, 1) if rss is not None else "",
                             st["nice"], cmdline[:160], int(pid in saved_states)])

            cpu_pct_sys = 0.0
            totals = read_proc_stat_cpu_totals()
            if totals is not None and prev_cpu_totals is not None:
                d_idle = totals[0] - prev_cpu_totals[0]
                d_total = totals[1] - prev_cpu_totals[1]
                if d_total > 0:
                    cpu_pct_sys = 100.0 * (1.0 - d_idle / d_total)
            prev_cpu_totals = totals

            ram_used, ram_avail, swap_used = read_meminfo_gib()

            limits = read_rapl_limits_w()
            energy = read_rapl_energy_uj()
            rapl_power_w = None
            if energy is not None:
                if prev_rapl is not None:
                    rapl_power_w = compute_rapl_power_w(
                        prev_rapl[0], prev_rapl[1], energy, now_wall, max_energy_range_uj
                    )
                prev_rapl = (energy, now_wall)

            override_value = "manual" if mode_now == "manual" else "auto"

            if args.mode == "manual":
                hottest_core = read_hottest_core_temp_c()
                for line in format_status_line(
                    now_utc=now_utc, pkg_temp_c=temp, hottest_core_c=hottest_core,
                    pl1_w=limits["pl1_w"], pl2_w=limits["pl2_w"], power_w=rapl_power_w,
                    cpu_pct_sys=cpu_pct_sys, ram_used_gib=ram_used, ram_avail_gib=ram_avail,
                    n_desc=len(descendants), pinned=len(saved_states),
                    override=override_value, warn_temp_c=args.warn_temp,
                ):
                    print(line)

            sw.writerow([
                now_utc,
                temp if temp is not None else "",
                round(cpu_pct_sys, 1),
                round(ram_used, 2),
                round(ram_avail, 2),
                round(swap_used, 2),
                len(descendants),
                stage_now(args.sweep_dir),
                int(bool(saved_states)),
                round(limits["pl1_w"], 1) if limits["pl1_w"] is not None else "",
                round(limits["pl2_w"], 1) if limits["pl2_w"] is not None else "",
                round(rapl_power_w, 1) if rapl_power_w is not None else "",
                override_value,
                read_free_disk_gb(args.sweep_dir),
            ])
            sysf.flush()
            tf.flush()
            time.sleep(args.interval)
    finally:
        sysf.close()
        tf.close()
        # Restore each pinned pid to the affinity it had *before* the guard
        # pinned it (its policy mask, `OriginalState.affinity`), never to
        # "all CPUs" -- see apply_release().
        for pinned_pid in list(saved_states):
            apply_release(pinned_pid, saved_states, args.also_nice)
        if saved_states:
            LOGGER.warning("exiting with %d process(es) still throttled: %s",
                            len(saved_states), sorted(saved_states))

    LOGGER.info("survey pid %d exited; thermal_guard stopping", survey_pid)
    return 0


def non_negative_float(text: str) -> float:
    """argparse `type=` for a duration that may be 0 (disabled) but not negative."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not value >= 0:  # also rejects NaN
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="thermal_guard.py",
        description="Sample CPU/RAM/temperature/RAPL telemetry for a running "
                     "cellscan survey and its descendants, optionally "
                     "throttling worker processes on high package temperature.",
    )
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--pid", type=int, help="PID of the survey process to watch.")
    target.add_argument("--match", type=str,
                         help="cmdline substring identifying the survey process "
                              "(e.g. 'cellscan.cli survey').")
    p.add_argument("--out-prefix", required=True, type=str,
                    help="Output path prefix; writes <prefix>_system.csv and "
                         "<prefix>_tasks.csv.")
    p.add_argument("--sweep-dir", type=Path, default=None,
                    help="Sweep output directory, for stage_status.json "
                         "globbing (stage_running column). Optional.")
    p.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S,
                    help=f"Sample interval in seconds (default {DEFAULT_INTERVAL_S}).")
    p.add_argument("--mode", choices=["log", "throttle", "hysteresis", "manual"],
                    default="log",
                    help="log: never throttle (default). throttle: nice+pin at "
                         "--temp-limit, never release. hysteresis: throttle at "
                         "--temp-limit, release after --release-s below --release-temp. "
                         "manual: never throttle or release on its own -- the operator "
                         "decides, by printing a status line each interval and obeying "
                         "the control file (see --control-file, and `thermal_guard.py "
                         "ctl`/`watch`).")
    p.add_argument("--warn-temp", type=float, default=DEFAULT_WARN_TEMP_C,
                    help="manual mode: package temperature (C) at/above which the "
                         f"status line carries a WARNING (default {DEFAULT_WARN_TEMP_C}).")
    p.add_argument("--control-file", type=Path, default=None,
                    help="Operator control file, obeyed by every mode (default: "
                         "$XDG_RUNTIME_DIR/thermal_guard/control, falling back to "
                         "/tmp/thermal_guard-$UID/control). See `thermal_guard.py ctl`.")
    p.add_argument("--temp-limit", type=float, default=DEFAULT_TEMP_LIMIT_C,
                    help=f"Package temperature (C) at/above which to throttle "
                         f"(default {DEFAULT_TEMP_LIMIT_C}).")
    p.add_argument("--release-temp", type=float, default=DEFAULT_RELEASE_TEMP_C,
                    help=f"hysteresis mode: release once temp stays at/below this "
                         f"(default {DEFAULT_RELEASE_TEMP_C}).")
    p.add_argument("--release-s", type=float, default=DEFAULT_RELEASE_S,
                    help=f"hysteresis mode: seconds temp must stay <= --release-temp "
                         f"before releasing (default {DEFAULT_RELEASE_S}).")
    p.add_argument("--max-throttle-s", type=non_negative_float,
                    default=DEFAULT_MAX_THROTTLE_S,
                    help="hysteresis mode: release a throttle after this many "
                         "seconds even if the package never cooled to --release-temp, "
                         "then re-arm (it throttles again at the next sample >= "
                         f"--temp-limit). 0 disables the limit (default "
                         f"{DEFAULT_MAX_THROTTLE_S}).")
    p.add_argument("--cpus", type=str, default=DEFAULT_THROTTLE_CPUS,
                    help=f"Comma-separated CPU list to pin throttled processes to "
                         f"(default {DEFAULT_THROTTLE_CPUS!r}).")
    p.add_argument("--also-nice", action="store_true",
                    help="In addition to CPU-affinity pinning, also set nice "
                         f"to --throttle-nice (default {DEFAULT_THROTTLE_NICE}) "
                         "when throttling. WARNING: an unprivileged process "
                         "can raise its own niceness but cannot lower it back "
                         "down -- this CANNOT BE UNDONE without root "
                         "(CAP_SYS_NICE) once applied. Off by default; "
                         "affinity-only throttling is fully reversible "
                         "without root.")
    p.add_argument("--throttle-nice", type=int, default=DEFAULT_THROTTLE_NICE,
                    help=f"nice value applied when throttling, only if "
                         f"--also-nice is given (default {DEFAULT_THROTTLE_NICE}).")
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return p


# --------------------------------------------------------------------------
# `ctl` and `watch` subcommands (operator manual-mode control).
# --------------------------------------------------------------------------

SUBCOMMANDS = ("ctl", "watch")


def is_subcommand(token: str) -> bool:
    """True if `token` (argv[1], conventionally) names one of thermal_guard's
    subcommands rather than being the start of the original flag-style
    invocation (which always starts with a `--flag`)."""
    return token in SUBCOMMANDS


def build_ctl_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="thermal_guard.py ctl",
        description="Write a command to the operator control file (obeyed by "
                     "every running thermal_guard.py, every mode), or show its "
                     "current state.",
    )
    p.add_argument("command", choices=["manual", "auto", "throttle", "release", "status"],
                    help="manual: suspend automatic decisions. auto: resume the "
                         "guard's own configured mode. throttle: pin eligible "
                         "descendants now. release: restore affinity now. "
                         "status: show the control file and (with --csv) the "
                         "latest sample.")
    p.add_argument("--control-file", type=Path, default=None,
                    help="Control file to write/read (default: "
                         "$XDG_RUNTIME_DIR/thermal_guard/control, falling back to "
                         "/tmp/thermal_guard-$UID/control).")
    p.add_argument("--csv", type=str, default=None,
                    help="status only: path or glob to a guard's <prefix>_system.csv "
                         "(e.g. 'survey_out/*/telemetry/*_system.csv'); prints the "
                         "newest match's latest sample.")
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return p


def ctl_status(control_path: Path, csv_pattern: str | None) -> int:
    if control_path.exists():
        try:
            content = control_path.read_text().strip()
        except OSError as exc:
            content = f"<unreadable: {exc}>"
        print(f"control file: {control_path}")
        print(content or "<empty>")
    else:
        print(f"control file: {control_path} (does not exist -- guard is in "
              f"its default/auto state)")

    if csv_pattern is not None:
        newest = find_newest_matching(csv_pattern)
        if newest is None:
            print(f"no system CSV found matching {csv_pattern!r}")
        else:
            last_line = read_last_csv_line(newest)
            print(f"latest sample ({newest}):")
            print(last_line if last_line is not None else "<empty>")
    return 0


def cmd_ctl(argv: list[str]) -> int:
    args = build_ctl_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    control_path = args.control_file or default_control_file_path()

    if args.command == "status":
        return ctl_status(control_path, args.csv)

    control_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    control_path.write_text(f"{args.command}\n{now_utc}\n")
    LOGGER.info("wrote %r to %s", args.command, control_path)
    print(f"wrote {args.command!r} to {control_path}")
    return 0


def build_watch_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="thermal_guard.py watch",
        description="Standalone live thermal/power/CPU/RAM view; needs no "
                     "survey pid. Obeys the operator control file like every "
                     "other mode, for visibility into whether a guard "
                     "elsewhere is currently suspended.",
    )
    p.add_argument("--interval", type=float, default=DEFAULT_WATCH_INTERVAL_S,
                    help=f"Sample interval in seconds (default {DEFAULT_WATCH_INTERVAL_S}).")
    p.add_argument("--once", action="store_true", help="Print a single snapshot and exit.")
    p.add_argument("--warn-temp", type=float, default=DEFAULT_WARN_TEMP_C,
                    help=f"Package temperature (C) at/above which the status line "
                         f"carries a WARNING (default {DEFAULT_WARN_TEMP_C}).")
    p.add_argument("--control-file", type=Path, default=None,
                    help="Control file to poll (default: $XDG_RUNTIME_DIR/thermal_guard/"
                         "control, falling back to /tmp/thermal_guard-$UID/control).")
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging.")
    return p


def cmd_watch(argv: list[str]) -> int:
    args = build_watch_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    control_path = args.control_file or default_control_file_path()
    control_state = ControlState()
    max_energy_range_uj = read_rapl_max_energy_range_uj()
    prev_rapl: tuple[int, float] | None = None
    prev_cpu_totals: tuple[int, int] | None = None

    while True:
        now_wall = time.time()
        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_wall))

        poll_control_file(control_path, control_state)
        override_value = "manual" if control_state.suspended else "auto"

        pkg_temp = read_package_temp_c()
        hottest_core = read_hottest_core_temp_c()
        limits = read_rapl_limits_w()
        energy = read_rapl_energy_uj()
        power_w = None
        if energy is not None:
            if prev_rapl is not None:
                power_w = compute_rapl_power_w(
                    prev_rapl[0], prev_rapl[1], energy, now_wall, max_energy_range_uj
                )
            prev_rapl = (energy, now_wall)

        cpu_pct_sys = 0.0
        totals = read_proc_stat_cpu_totals()
        if totals is not None and prev_cpu_totals is not None:
            d_idle = totals[0] - prev_cpu_totals[0]
            d_total = totals[1] - prev_cpu_totals[1]
            if d_total > 0:
                cpu_pct_sys = 100.0 * (1.0 - d_idle / d_total)
        prev_cpu_totals = totals

        ram_used, ram_avail, _swap_used = read_meminfo_gib()

        for line in format_status_line(
            now_utc=now_utc, pkg_temp_c=pkg_temp, hottest_core_c=hottest_core,
            pl1_w=limits["pl1_w"], pl2_w=limits["pl2_w"], power_w=power_w,
            cpu_pct_sys=cpu_pct_sys, ram_used_gib=ram_used, ram_avail_gib=ram_avail,
            n_desc=None, pinned=None, override=override_value, warn_temp_c=args.warn_temp,
        ):
            print(line)

        sensors = read_coretemp_sensors()
        core_items = sorted(
            (label, v) for label, v in sensors.items() if label.startswith("Core")
        )
        if core_items:
            print("  cores: " + " ".join(f"{label}={v:.1f}C" for label, v in core_items))

        if args.once:
            return 0
        time.sleep(args.interval)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and is_subcommand(argv[0]):
        subcommand, rest = argv[0], argv[1:]
        if subcommand == "ctl":
            return cmd_ctl(rest)
        return cmd_watch(rest)

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
