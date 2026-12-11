# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hybrid-CPU placement policy for the survey's worker processes
(docs/ARCHITECTURE.md D59, docs/THERMAL_POWER_CAP.md).

On a hybrid Intel part (a reference system) the kernel exposes the
performance-core and efficiency-core CPU sets as
`/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`. Left alone,
every survey worker lands on the P-cores, which is where the heat comes
from. The policy is:

* **classify** workers (Stage C, `tools/survey_classify.py`) -> E-cores;
* **decode** workers (Stage E, `tools/survey_dispatch_capture.py`) -> P-cores
  (their `srsue`/`grgsm_decode` children are latency-sensitive);
* the **parent** survey process, and therefore the OTA capture tool, is never
  restricted.

Nothing here hard-codes a CPU number: the sets come from sysfs, and a host
without the hybrid sysfs files (or one that reports only one core type) gets
"no policy" with a logged warning (CLAUDE.md rule 8: never silent).
Children inherit a worker's affinity mask across `fork`/`exec`, so the
subprocesses a worker spawns follow it with no further code.

"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cellscan.survey.host_profile import HostProfile

logger = logging.getLogger(__name__)

ENV_CPU_POLICY = "CELLSCAN_CPU_POLICY"
POLICY_HYBRID = "hybrid"
POLICY_NONE = "none"
POLICY_CHOICES = (POLICY_HYBRID, POLICY_NONE)
DEFAULT_POLICY = POLICY_NONE

ROLE_CLASSIFY = "classify"
ROLE_DECODE = "decode"
ROLE_PARENT = "parent"
ROLES = (ROLE_CLASSIFY, ROLE_DECODE, ROLE_PARENT)

# Linux kernel ABI: hybrid-CPU PMU device directories
# (Documentation/ABI/testing/sysfs-bus-event_source-devices-cpu_core-atom).
SYSFS_P_CORE_CPUS = Path("/sys/devices/cpu_core/cpus")
SYSFS_E_CORE_CPUS = Path("/sys/devices/cpu_atom/cpus")
SYSFS_CPU_ROOT = Path("/sys/devices/system/cpu")
SIBLINGS_RELATIVE_PATH = "topology/thread_siblings_list"

# Thread-pool caps applied to every worker. Set in the parent's environment
# so a spawned worker has them before it imports numpy (they are otherwise
# only set inside `_worker_init`, i.e. after the import).
THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)
THREAD_LIMIT_VALUE = "1"

# How many E-cores `tools/thermal_guard.py` is given as its throttle set.
GUARD_CPU_COUNT = 4
GUARD_FALLBACK_CPUS = "0,1,2,3"


def parse_cpulist(text: str) -> frozenset[int]:
    """Parse a kernel cpulist (`"0-15"`, `"0,2,4-7"`, `"0-3,8-11\\n"`).

    Raises `ValueError` on malformed input rather than guessing.
    """
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low_text, high_text = part.split("-", 1)
            low, high = int(low_text), int(high_text)
            if high < low:
                raise ValueError(f"descending cpulist range {part!r}")
            cpus.update(range(low, high + 1))
        else:
            cpus.add(int(part))
    return frozenset(cpus)


def format_cpulist(cpus: "frozenset[int] | tuple[int, ...] | list[int]") -> str:
    """Comma-separated CPU numbers, ascending (for a CLI `--cpus` argument)."""
    return ",".join(str(c) for c in sorted(cpus))


@dataclass(frozen=True)
class HybridTopology:
    """P-core and E-core logical CPU sets, plus the P-core physical count."""

    p_cpus: frozenset[int]
    e_cpus: frozenset[int]
    p_physical_cores: int

    @property
    def e_core_count(self) -> int:
        return len(self.e_cpus)


def _read_cpulist(path: Path) -> frozenset[int] | None:
    try:
        return parse_cpulist(path.read_text())
    except (OSError, ValueError):
        return None


def _count_physical_cores(cpus: frozenset[int], cpu_root: Path) -> int:
    """Distinct `thread_siblings_list` values among `cpus`; falls back to the
    logical count (an over-estimate, so the safe direction is *not* assumed --
    the caller logs nothing here, the clamp just becomes looser)."""
    groups: set[frozenset[int]] = set()
    for cpu in sorted(cpus):
        siblings = _read_cpulist(cpu_root / f"cpu{cpu}" / SIBLINGS_RELATIVE_PATH)
        if siblings is None:
            return len(cpus)
        groups.add(siblings)
    return len(groups)


def detect_topology(
    p_path: Path = SYSFS_P_CORE_CPUS,
    e_path: Path = SYSFS_E_CORE_CPUS,
    cpu_root: Path = SYSFS_CPU_ROOT,
) -> HybridTopology | None:
    """The host's hybrid topology, or `None` if it is not hybrid (a missing
    file, an unparsable file, or either set empty)."""
    p_cpus = _read_cpulist(p_path)
    e_cpus = _read_cpulist(e_path)
    if not p_cpus or not e_cpus:
        return None
    if p_cpus & e_cpus:
        return None
    return HybridTopology(
        p_cpus=p_cpus, e_cpus=e_cpus,
        p_physical_cores=_count_physical_cores(p_cpus, cpu_root),
    )


def policy_from_env(environ: "os._Environ[str] | dict[str, str] | None" = None) -> str:
    """The active policy name (`none` when the variable is unset). An
    unrecognised value is logged and treated as `none` -- the default."""
    env = os.environ if environ is None else environ
    value = env.get(ENV_CPU_POLICY, DEFAULT_POLICY).strip().lower()
    if value not in POLICY_CHOICES:
        logger.warning("%s=%r is not one of %s; using %r",
                       ENV_CPU_POLICY, value, POLICY_CHOICES, DEFAULT_POLICY)
        return DEFAULT_POLICY
    return value


@dataclass(frozen=True)
class CpuPolicy:
    """Role -> CPU set. `None` for a role means "leave unrestricted"."""

    topology: HybridTopology | None

    def role_cpus(self, role: str) -> frozenset[int] | None:
        if role not in ROLES:
            raise ValueError(f"unknown CPU-policy role {role!r}; expected one of {ROLES}")
        if self.topology is None:
            return None
        if role == ROLE_CLASSIFY:
            return self.topology.e_cpus
        if role == ROLE_DECODE:
            return self.topology.p_cpus
        return None  # parent / the OTA capture tool: untouched

    def max_workers(self, role: str) -> int | None:
        """Most worker processes `role` may run under this policy, or `None`
        for no limit. Classify <= E-core count; decode <= P physical cores."""
        if self.topology is None:
            return None
        if role == ROLE_CLASSIFY:
            return self.topology.e_core_count
        if role == ROLE_DECODE:
            return self.topology.p_physical_cores
        return None

    def guard_cpus(self, host: "HostProfile | None" = None) -> str:
        """`--cpus` for `tools/thermal_guard.py`: the first
        `GUARD_CPU_COUNT` E-cores on a hybrid host with the `hybrid` policy.
        Otherwise (non-hybrid host or policy `none`) all sibling threads of
        the two lowest-numbered physical cores, read from the host topology
        (M35 phase 2, D85) -- exactly "0,1,2,3" on the reference system, "0,1,6,7"
        on a 6c/12t laptop numbered 0-5 / 6-11. If the topology cannot be
        read, the legacy fixed string with a WARNING."""
        if self.topology is None:
            from cellscan.survey import host_profile

            profile = host if host is not None else host_profile.detect_host()
            derived = profile.guard_cpus()
            if derived is None:
                logger.warning(
                    "cpu-policy: host topology unreadable; thermal guard CPU list "
                    "falls back to the fixed %r", GUARD_FALLBACK_CPUS)
                return GUARD_FALLBACK_CPUS
            return derived
        return format_cpulist(sorted(self.topology.e_cpus)[:GUARD_CPU_COUNT])


def load_policy(environ: "os._Environ[str] | dict[str, str] | None" = None,
                topology: HybridTopology | None = None,
                *, detect: bool = True) -> CpuPolicy:
    """The `CpuPolicy` in force: no topology when the policy is `none` or the
    host is not hybrid (the latter logged as a WARNING)."""
    if policy_from_env(environ) == POLICY_NONE:
        return CpuPolicy(topology=None)
    if topology is None and detect:
        topology = detect_topology()
    if topology is None:
        logger.warning(
            "cpu-policy: host is not hybrid (no %s / %s); no worker affinity "
            "policy will be applied", SYSFS_P_CORE_CPUS, SYSFS_E_CORE_CPUS,
        )
    return CpuPolicy(topology=topology)


def apply_worker_policy(
    role: str, policy: CpuPolicy | None = None,
) -> frozenset[int] | None:
    """Pin the calling process to `role`'s CPU set. Returns the set applied,
    or `None` if nothing was changed. Never raises on an affinity failure."""
    policy = policy if policy is not None else load_policy()
    cpus = policy.role_cpus(role)
    if cpus is None:
        logger.info("cpu-policy: role=%s pid=%d left unrestricted", role, os.getpid())
        return None
    try:
        os.sched_setaffinity(0, cpus)
    except OSError as exc:
        logger.warning("cpu-policy: role=%s pid=%d could not set affinity to %s: %s",
                       role, os.getpid(), format_cpulist(cpus), exc)
        return None
    logger.info("cpu-policy: role=%s pid=%d pinned to CPUs %s",
                role, os.getpid(), format_cpulist(cpus))
    return cpus


def clamp_workers(role: str, requested: int, policy: CpuPolicy | None = None) -> int:
    """`requested`, reduced (with a WARNING) to the policy's limit for `role`."""
    policy = policy if policy is not None else load_policy()
    limit = policy.max_workers(role)
    if limit is not None and requested > limit:
        logger.warning(
            "cpu-policy: %s workers clamped from %d to %d (%s)", role, requested, limit,
            "E-core count" if role == ROLE_CLASSIFY else "P-core physical core count",
        )
        return limit
    return requested


def thread_limit_env() -> dict[str, str]:
    """Environment variables that cap every BLAS/OpenMP pool at one thread."""
    return {var: THREAD_LIMIT_VALUE for var in THREAD_LIMIT_VARS}


def configure_parent_environment(policy_name: str) -> None:
    """Export the thread caps and `CELLSCAN_CPU_POLICY` into `os.environ` so
    every spawned worker inherits them. Deliberately does NOT touch the
    parent's own affinity: the OTA capture tool is a child of the parent and must
    stay unrestricted."""
    if policy_name not in POLICY_CHOICES:
        raise ValueError(f"unknown cpu policy {policy_name!r}")
    os.environ.update(thread_limit_env())
    os.environ[ENV_CPU_POLICY] = policy_name
