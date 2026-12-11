# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host profile and survey worker-count resolution (M35 phase 2,
docs/ARCHITECTURE.md D85).

A fixed 8 classify + 2 decode worker configuration may not suit every host.
A smaller host needs those counts
derived from its own cores and memory instead of assumed. This module is
bookkeeping only: it reads /proc and /sys (through an injectable root, so tests
use fixtures), computes worker counts, and records why. It makes no RF, DSP,
classification or decode decision.

**Invariant: the reference host's resolved configuration is unchanged.** On the
reference system with sufficient free memory this resolves to classify 8, decode 2
(tests/test_host_profile.py asserts it against a fixture captured from that
machine and, when memory permits, against the live host).

"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cellscan.survey.cpu_policy import parse_cpulist

logger = logging.getLogger(__name__)

AUTO = "auto"

CLASSIFY_WORKER_CAP = 8
# Decode workers: 2 on a host with at least this many physical cores, else 1.
# The reference host's 2 is the historic default; 8 is a project choice so a 6-core
# laptop gets 1.
DECODE_TWO_WORKER_MIN_CORES = 8
DECODE_WORKERS_LARGE_HOST = 2
DECODE_WORKERS_SMALL_HOST = 1
# Cores left free for the OTA capture tool and the parent process.
RESERVED_CORES = 1
MODEL_BASE_GIB = 2.7
MODEL_CLASSIFY_FIT_GIB = 2.7
MODEL_DECODE_FIT_GIB = 2.8
PLAN_CLASSIFY_GIB = 3.0
PLAN_DECODE_GIB = 3.3
MEMORY_HEADROOM_GIB = 4.0
# Used when /proc/meminfo cannot be read: run small rather than guess large.
UNKNOWN_MEMORY_CLASSIFY_CAP = 2
# Rounding guard so e.g. (16 - 2.7 - 3.3 - 4) / 3 == 2.0 is not floored to 1.
_FLOOR_EPSILON = 1e-9

KIB_PER_GIB = 1024 * 1024
PROC_CPUINFO = "proc/cpuinfo"
PROC_MEMINFO = "proc/meminfo"
SYS_CPU = "sys/devices/system/cpu"
SYS_CPU_ONLINE = "sys/devices/system/cpu/online"
SYS_CPU_CORE = "sys/devices/cpu_core/cpus"
SYS_CPU_ATOM = "sys/devices/cpu_atom/cpus"
SIBLINGS_FILE = "topology/thread_siblings_list"

# Guard CPU list: all sibling threads of this many lowest-numbered physical
# cores. Two cores reproduces the legacy fixed "0,1,2,3" on the reference host.
GUARD_CORE_COUNT = 2
GUARD_FALLBACK_CPUS = "0,1,2,3"


RADIO_LARGE_HOST_CORES = 12
RADIO_RESERVED_CORES_LARGE = 4
RADIO_SMALL_HOST_CORES = 6
RADIO_RESERVED_CORES_SMALL = 2


@dataclass(frozen=True)
class HostProfile:
    """What the survey needs to know about the machine it runs on."""

    cpu_model: str | None
    physical_cores: int | None
    logical_cpus: int | None
    # One tuple per physical core, ordered by the core's lowest CPU number;
    # each tuple is that core's sibling CPUs ascending. None if unreadable.
    core_siblings: tuple[tuple[int, ...], ...] | None
    hybrid: bool | None
    mem_total_gib: float | None
    mem_available_gib: float | None
    swap_total_gib: float | None
    swap_free_gib: float | None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["warnings"] = list(self.warnings)
        return out

    def guard_cpus(self) -> str | None:
        """Sibling threads of the `GUARD_CORE_COUNT` lowest-numbered physical
        cores, as a cpulist string, or None if the topology is unknown."""
        if not self.core_siblings:
            return None
        cpus: list[int] = []
        for group in self.core_siblings[:GUARD_CORE_COUNT]:
            cpus.extend(group)
        return ",".join(str(c) for c in sorted(cpus))


@dataclass(frozen=True)
class ResolvedWorkers:
    classify: int
    decode: int
    classify_auto: int
    decode_auto: int
    classify_source: str          # "auto" or "explicit"
    decode_source: str
    estimated_rss_gib: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["reasons"] = list(self.reasons)
        return out


# -- readers ------------------------------------------------------------------


def _read(root: Path, relative: str) -> str | None:
    try:
        return (root / relative).read_text()
    except (OSError, UnicodeDecodeError):
        return None


def parse_cpu_model(cpuinfo: str) -> str | None:
    """First `model name` line of /proc/cpuinfo, or None."""
    for line in cpuinfo.splitlines():
        if line.startswith("model name"):
            _, _, value = line.partition(":")
            return value.strip() or None
    return None


def parse_meminfo(meminfo: str) -> dict[str, float]:
    """`{field: GiB}` for the fields the survey cares about. Pure."""
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    out: dict[str, float] = {}
    for line in meminfo.splitlines():
        name, _, rest = line.partition(":")
        if name not in wanted:
            continue
        parts = rest.split()
        if not parts:
            continue
        try:
            kib = float(parts[0])
        except ValueError:
            continue
        out[name] = kib / KIB_PER_GIB
    return out


def read_core_siblings(
    root: Path, online: frozenset[int],
) -> tuple[tuple[int, ...], ...] | None:
    """Distinct thread-sibling groups of the online CPUs, ordered by lowest
    CPU. None if any online CPU's sibling list cannot be read or parsed."""
    groups: set[tuple[int, ...]] = set()
    for cpu in sorted(online):
        text = _read(root, f"{SYS_CPU}/cpu{cpu}/{SIBLINGS_FILE}")
        if text is None:
            return None
        try:
            group = tuple(sorted(parse_cpulist(text)))
        except ValueError:
            return None
        if not group:
            return None
        groups.add(group)
    return tuple(sorted(groups, key=lambda g: g[0]))


def detect_host(root: Path = Path("/")) -> HostProfile:
    """Read the host profile under `root` (a fixture tree in tests). Never
    raises; anything unreadable becomes None plus a recorded warning."""
    warnings: list[str] = []

    cpuinfo = _read(root, PROC_CPUINFO)
    model = parse_cpu_model(cpuinfo) if cpuinfo is not None else None
    if model is None:
        warnings.append("cpu model unreadable (/proc/cpuinfo)")

    online_text = _read(root, SYS_CPU_ONLINE)
    online: frozenset[int] | None = None
    if online_text is not None:
        try:
            online = parse_cpulist(online_text)
        except ValueError:
            online = None
    if not online:
        warnings.append("online CPU list unreadable (/sys/devices/system/cpu/online)")
        online = None

    siblings = read_core_siblings(root, online) if online else None
    if online and siblings is None:
        warnings.append("thread_siblings_list unreadable for at least one online CPU")

    core = _read(root, SYS_CPU_CORE)
    atom = _read(root, SYS_CPU_ATOM)
    hybrid: bool | None
    if online is None:
        hybrid = None
    else:
        hybrid = bool(core and core.strip() and atom and atom.strip())

    mem: dict[str, float] = {}
    meminfo = _read(root, PROC_MEMINFO)
    if meminfo is not None:
        mem = parse_meminfo(meminfo)
    if "MemTotal" not in mem or "MemAvailable" not in mem:
        warnings.append("memory figures unreadable (/proc/meminfo)")

    for message in warnings:
        logger.warning("host profile: %s", message)
    return HostProfile(
        cpu_model=model,
        physical_cores=len(siblings) if siblings else None,
        logical_cpus=len(online) if online else None,
        core_siblings=siblings,
        hybrid=hybrid,
        mem_total_gib=mem.get("MemTotal"),
        mem_available_gib=mem.get("MemAvailable"),
        swap_total_gib=mem.get("SwapTotal"),
        swap_free_gib=mem.get("SwapFree"),
        warnings=tuple(warnings),
    )


# -- worker resolution --------------------------------------------------------


def radio_cpu_reservation(
    profile: HostProfile, *, avoid: frozenset[int] = frozenset(),
) -> tuple[tuple[int, ...], frozenset[int]]:
    """CPUs for a live radio stream and every CPU kept free for it.

    Returns ``(radio_cpus, reserved_cpus)``: one thread per reserved physical
    core, and those cores with their sibling threads. Empty when the host is
    too small to reserve cores, or its topology is unknown.
    """
    cores = sorted(
        (group for group in (profile.core_siblings or ()) if not avoid & set(group)),
        key=lambda group: (len(group), group[0]),
    )
    physical = len(profile.core_siblings or ())
    wanted = (RADIO_RESERVED_CORES_LARGE if physical >= RADIO_LARGE_HOST_CORES
              else RADIO_RESERVED_CORES_SMALL if physical >= RADIO_SMALL_HOST_CORES
              else 0)
    if not wanted or len(cores) < wanted:
        return (), frozenset()
    chosen = cores[-wanted:]
    return (tuple(group[0] for group in chosen),
            frozenset(cpu for group in chosen for cpu in group))


def estimate_survey_rss_gib(classify: int, decode: int) -> float:
    """Fitted whole-survey peak RSS model, GiB (+/-15% on the reference host)."""
    return MODEL_BASE_GIB + MODEL_CLASSIFY_FIT_GIB * classify + MODEL_DECODE_FIT_GIB * decode


def auto_decode_workers(profile: HostProfile) -> int:
    cores = profile.physical_cores
    if cores is None:
        return DECODE_WORKERS_SMALL_HOST
    return DECODE_WORKERS_LARGE_HOST if cores >= DECODE_TWO_WORKER_MIN_CORES \
        else DECODE_WORKERS_SMALL_HOST


def memory_bound_classify_workers(mem_available_gib: float, decode: int) -> int:
    """floor((MemAvailable - base - 3.3 D - headroom) / 3.0); may be < 1."""
    value = (mem_available_gib - MODEL_BASE_GIB - PLAN_DECODE_GIB * decode
             - MEMORY_HEADROOM_GIB) / PLAN_CLASSIFY_GIB
    return math.floor(value + _FLOOR_EPSILON)


def _is_auto(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() == AUTO)


def parse_worker_request(text: str, *, minimum: int) -> int | str:
    """argparse `type=`: 'auto' or an integer >= `minimum`."""
    cleaned = text.strip().lower()
    if cleaned == AUTO:
        return AUTO
    try:
        value = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"expected 'auto' or an integer, got {text!r}") from exc
    if value < minimum:
        raise ValueError(f"must be >= {minimum}, got {value}")
    return value


def resolve_workers(
    profile: HostProfile,
    requested_classify: int | str | None = AUTO,
    requested_decode: int | str | None = AUTO,
) -> ResolvedWorkers:
    """Worker counts for this host, with the reasons recorded.

    Auto rules: decode = 2 if physical cores >= 8 else 1; classify =
    min(8, cores - 1 - decode, memory bound), floored at 1. An explicit
    integer is honoured as given, with a WARNING if it exceeds the auto value.
    Unreadable topology or memory never raises: the conservative branch is
    taken and a WARNING logged.
    """
    reasons: list[str] = []

    decode_auto = auto_decode_workers(profile)
    if profile.physical_cores is None:
        reasons.append("physical cores unknown: decode auto = 1, classify core bound "
                       "uses logical//2")
        logger.warning("host profile: physical core count unknown; sizing workers "
                       "conservatively")
    decode = decode_auto if _is_auto(requested_decode) else int(requested_decode)

    if profile.physical_cores is not None:
        cores = profile.physical_cores
    elif profile.logical_cpus is not None:
        cores = max(1, profile.logical_cpus // 2)
    else:
        cores = 2
    core_bound = cores - RESERVED_CORES - decode

    if profile.mem_available_gib is None:
        mem_bound = UNKNOWN_MEMORY_CLASSIFY_CAP
        reasons.append(f"memory unknown: classify capped at {UNKNOWN_MEMORY_CLASSIFY_CAP}")
        logger.warning("host profile: memory unknown; capping classify workers at %d",
                       UNKNOWN_MEMORY_CLASSIFY_CAP)
    else:
        mem_bound = memory_bound_classify_workers(profile.mem_available_gib, decode)
        if mem_bound < 1:
            logger.warning(
                "host profile: MemAvailable %.1f GiB is below the measured memory model "
                "(needs about %.1f GiB for 1 classify + %d decode); running 1 classify "
                "worker anyway", profile.mem_available_gib,
                MODEL_BASE_GIB + PLAN_CLASSIFY_GIB + PLAN_DECODE_GIB * decode
                + MEMORY_HEADROOM_GIB, decode)
            reasons.append("memory below the model for even one classify worker; "
                           "running 1 with a warning")

    classify_auto = max(1, min(CLASSIFY_WORKER_CAP, core_bound, mem_bound))
    reasons.append(
        f"classify auto = max(1, min(cap {CLASSIFY_WORKER_CAP}, cores {cores} - "
        f"{RESERVED_CORES} - decode {decode} = {core_bound}, memory {mem_bound})) "
        f"= {classify_auto}")

    if _is_auto(requested_classify):
        classify, classify_source = classify_auto, "auto"
    else:
        classify, classify_source = int(requested_classify), "explicit"
        if classify > classify_auto:
            logger.warning("survey: --classify-workers %d exceeds the host's auto value %d "
                           "(%s); honoured as given", classify, classify_auto, reasons[-1])
            reasons.append(f"explicit classify {classify} exceeds auto {classify_auto}")
    decode_source = "auto" if _is_auto(requested_decode) else "explicit"
    if decode_source == "explicit" and decode > decode_auto:
        logger.warning("survey: --decode-workers %d exceeds the host's auto value %d; "
                       "honoured as given", decode, decode_auto)
        reasons.append(f"explicit decode {decode} exceeds auto {decode_auto}")

    estimate = estimate_survey_rss_gib(classify, decode)
    if profile.mem_available_gib is not None and estimate > profile.mem_available_gib:
        logger.warning("survey: modelled peak RSS %.1f GiB exceeds MemAvailable %.1f GiB",
                       estimate, profile.mem_available_gib)
    return ResolvedWorkers(
        classify=classify, decode=decode, classify_auto=classify_auto,
        decode_auto=decode_auto, classify_source=classify_source,
        decode_source=decode_source, estimated_rss_gib=round(estimate, 1),
        reasons=tuple(reasons),
    )


def describe(profile: HostProfile, workers: ResolvedWorkers) -> str:
    """One INFO line for the survey log."""
    def fmt(value: float | None) -> str:
        return "?" if value is None else f"{value:.1f}"
    return (
        f"host: {profile.cpu_model or '?'}; {profile.physical_cores or '?'} physical "
        f"cores / {profile.logical_cpus or '?'} logical, hybrid={profile.hybrid}; "
        f"MemAvailable {fmt(profile.mem_available_gib)} of {fmt(profile.mem_total_gib)} "
        f"GiB, swap {fmt(profile.swap_free_gib)} of {fmt(profile.swap_total_gib)} GiB free; "
        f"workers classify={workers.classify} ({workers.classify_source}, auto "
        f"{workers.classify_auto}) decode={workers.decode} ({workers.decode_source}, auto "
        f"{workers.decode_auto}); modelled peak RSS {workers.estimated_rss_gib} GiB"
    )


def resolved_config_dict(profile: HostProfile, workers: ResolvedWorkers,
                         extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The additive record stored in run.json / sweep metadata."""
    out: dict[str, Any] = {"host": profile.to_dict(), "workers": workers.to_dict()}
    if extra:
        out.update(extra)
    return out
