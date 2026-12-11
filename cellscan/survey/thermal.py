# SPDX-License-Identifier: AGPL-3.0-or-later
"""Survey thermal safety: preflight checks and the automatic thermal guard
(docs/ARCHITECTURE.md D59, docs/THERMAL_POWER_CAP.md).

Two independent pieces, both run by `cellscan.cli._run_survey` before Stage 0
touches the radio:

* `run_preflight()` refuses to start a sweep when the package power limit
  (RAPL PL1) is above `DEFAULT_MAX_PL1_W`, the package is already hot, or
  the output filesystem cannot hold Stage C's classification IQ -- each
  refusable by an explicit `--allow-*` flag, and every reading recorded in
  `<output_dir>/thermal/preflight.json`.
* `start_guard()` launches `tools/thermal_guard.py` as a detached child.

**Why the sysfs readers live here rather than being imported from
`tools/thermal_guard.py`:** that module is a self-contained operator CLI
(argparse, signal handlers, a sampling loop) whose import has side effects
on a library caller, and it is deliberately runnable with nothing else from
the project. Preflight needs three trivial reads (PL1/PL2, package
temperature, free disk) with injectable seams for tests; duplicating those
few lines keeps `cellscan/` free of a dependency on an operator tool and
keeps the tool free of a dependency on `cellscan`. (`cellscan` does import
`tools/` elsewhere -- the WCDMA plugin -- but only for DSP code that has no
other home.) The RAPL and coretemp paths are the same ones
`thermal_guard.py` documents.
"""

from __future__ import annotations

import glob
import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from cellscan.survey.cpu_policy import CpuPolicy

logger = logging.getLogger(__name__)

# --- Limits (operator-tunable via CLI flags where noted) --------------------

# Default `--max-pl1-w`. 125 W is Intel's own specified PL1 ("processor base
# power") for the reference system; firmware settings vary by host (docs/THERMAL_POWER_CAP.md §2).
DEFAULT_MAX_PL1_W = 125.0

# Refuse to start a sweep with the package already above this. A cold-start
# sweep begins near idle (~35-45 degC); 60 degC means something else is
# loading the machine or it has not cooled since the last sweep.
MAX_START_PACKAGE_TEMP_C = 60.0
MIN_FREE_DISK_GB = 45.0
BYTES_PER_GB = 1_000_000_000

# --- sysfs ------------------------------------------------------------------

RAPL_PACKAGE_DIR = Path("/sys/class/powercap/intel-rapl:0")
HWMON_GLOB = "/sys/class/hwmon/hwmon*"
CORETEMP_NAME = "coretemp"
K10TEMP_NAME = "k10temp"
ZENPOWER_NAME = "zenpower"
UW_PER_W = 1_000_000.0
MILLIDEG_PER_DEG = 1000.0
RAPL_LONG_TERM = "long_term"    # PL1
RAPL_SHORT_TERM = "short_term"  # PL2

THERMAL_SUBDIR = "thermal"
PREFLIGHT_FILENAME = "preflight.json"
REFUSAL_FILENAME = "refusal.txt"
GUARD_LOG_FILENAME = "guard.log"
GUARD_OUT_PREFIX_NAME = "guard"
GUARD_MODE = "hysteresis"
GUARD_SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "thermal_guard.py"
# A guard that has not exited this long after launch is treated as running;
# argument and startup errors surface well inside it.
GUARD_STARTUP_SETTLE_S = 1.5
GUARD_STOP_TIMEOUT_S = 10.0

EXIT_PREFLIGHT_REFUSED = 3
DOC_REFERENCE = "docs/THERMAL_POWER_CAP.md"


# --- Readers ---------------------------------------------------------------


def read_rapl_present(rapl_dir: Path = RAPL_PACKAGE_DIR) -> bool:
    """Missing RAPL is inapplicable; inaccessible RAPL still needs checking."""
    try:
        rapl_dir.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def read_rapl_limits_w(rapl_dir: Path = RAPL_PACKAGE_DIR) -> tuple[float | None, float | None]:
    """`(pl1_w, pl2_w)` from the package domain; `None` for an unreadable one."""
    pl1: float | None = None
    pl2: float | None = None
    for index in (0, 1):
        try:
            name = (rapl_dir / f"constraint_{index}_name").read_text().strip()
            limit_uw = int((rapl_dir / f"constraint_{index}_power_limit_uw").read_text().strip())
        except (OSError, ValueError):
            continue
        if name == RAPL_LONG_TERM:
            pl1 = limit_uw / UW_PER_W
        elif name == RAPL_SHORT_TERM:
            pl2 = limit_uw / UW_PER_W
    return pl1, pl2


def read_package_temp_c(hwmon_glob: str = HWMON_GLOB) -> float | None:
    """coretemp's "Package id 0" temperature; the hottest core sensor if no
    package sensor is present; then AMD Tctl, Tdie, or the hottest input."""
    hottest: float | None = None
    for hwmon in glob.glob(hwmon_glob):
        try:
            if (Path(hwmon) / "name").read_text().strip() != CORETEMP_NAME:
                continue
        except OSError:
            continue
        for label_path in glob.glob(str(Path(hwmon) / "temp*_label")):
            try:
                label = Path(label_path).read_text().strip()
                milli = int(Path(label_path.replace("_label", "_input")).read_text().strip())
            except (OSError, ValueError):
                continue
            value = milli / MILLIDEG_PER_DEG
            if label.startswith("Package"):
                return value
            if hottest is None or value > hottest:
                hottest = value
    if hottest is not None:
        return hottest
    preferred: dict[str, float] = {}
    for hwmon in glob.glob(hwmon_glob):
        root = Path(hwmon)
        try:
            if (root / "name").read_text().strip() not in (K10TEMP_NAME, ZENPOWER_NAME):
                continue
        except OSError:
            continue
        for input_path in root.glob("temp*_input"):
            try:
                value = int(input_path.read_text().strip()) / MILLIDEG_PER_DEG
            except (OSError, ValueError):
                continue
            try:
                label = input_path.with_name(input_path.name.replace("_input", "_label")).read_text().strip()
            except OSError:
                label = ""
            if label in ("Tctl", "Tdie"):
                preferred[label] = max(value, preferred.get(label, value))
            if hottest is None or value > hottest:
                hottest = value
    return preferred.get("Tctl", preferred.get("Tdie", hottest))


def read_free_disk_gb(path: Path) -> float | None:
    try:
        return shutil.disk_usage(path).free / BYTES_PER_GB
    except OSError:
        return None


@dataclass
class Readers:

    rapl_limits_w: Callable[[], tuple[float | None, float | None]] = read_rapl_limits_w
    package_temp_c: Callable[[], float | None] = read_package_temp_c
    free_disk_gb: Callable[[Path], float | None] = read_free_disk_gb
    rapl_present: Callable[[], bool] = read_rapl_present


# --- Preflight --------------------------------------------------------------


@dataclass
class PreflightReadings:
    pl1_w: float | None
    pl2_w: float | None
    package_temp_c: float | None
    free_disk_gb: float | None
    disk_path: str
    rapl_present: bool = True


@dataclass
class PreflightOptions:
    max_pl1_w: float = DEFAULT_MAX_PL1_W
    allow_uncapped_power: bool = False
    allow_hot_start: bool = False
    allow_low_disk: bool = False


@dataclass
class PreflightResult:
    readings: PreflightReadings
    refusals: list[str] = field(default_factory=list)
    overridden: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refusals


def _power_message(readings: PreflightReadings, max_pl1_w: float) -> str | None:
    if not readings.rapl_present:
        return None
    if readings.pl1_w is None:
        return (
            "survey preflight REFUSED: cannot read the RAPL package power limit "
            f"({RAPL_PACKAGE_DIR}/constraint_0_power_limit_uw), so it cannot be "
            "verified that a power cap is in force. Check that intel_rapl is "
            "loaded and the file is readable, or pass --allow-uncapped-power to "
            f"run without the check (not recommended). See {DOC_REFERENCE}."
        )
    if readings.pl1_w > max_pl1_w:
        return (
            f"survey preflight REFUSED: RAPL PL1 is {readings.pl1_w:.0f} W, above the "
            f"{max_pl1_w:.0f} W limit (--max-pl1-w). A sweep runs the CPU flat out "
            "for about 30 minutes and many coolers cannot sustain an uncapped "
            "package power for that long. "
            "Fix: as root run `sudo scripts/thermal/apply_power_cap.sh 125 150` "
            "(or set the package power limit in the BIOS), then confirm with "
            "`cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw`. "
            f"See {DOC_REFERENCE}. Override (not recommended): --allow-uncapped-power."
        )
    return None


def _temp_message(readings: PreflightReadings) -> str | None:
    if readings.package_temp_c is None:
        return (
            "survey preflight REFUSED: cannot read the CPU package temperature "
            "(coretemp under /sys/class/hwmon), so a hot start cannot be ruled "
            "out and the thermal guard would be blind. Load the coretemp module, "
            "or pass --allow-hot-start to run without the check. "
            f"See {DOC_REFERENCE}."
        )
    if readings.package_temp_c > MAX_START_PACKAGE_TEMP_C:
        return (
            f"survey preflight REFUSED: CPU package temperature is "
            f"{readings.package_temp_c:.1f} C, above the {MAX_START_PACKAGE_TEMP_C:.0f} C "
            "start limit. Something else is loading the machine, or it has not "
            "cooled since the last sweep. Let it idle and retry, or pass "
            f"--allow-hot-start. See {DOC_REFERENCE}."
        )
    return None


def _disk_message(readings: PreflightReadings) -> str | None:
    if readings.free_disk_gb is None:
        return (
            f"survey preflight REFUSED: cannot determine free disk space on "
            f"{readings.disk_path}. Pass --allow-low-disk to run without the check."
        )
    if readings.free_disk_gb < MIN_FREE_DISK_GB:
        return (
            f"survey preflight REFUSED: only {readings.free_disk_gb:.1f} GB free on "
            f"{readings.disk_path}, below the {MIN_FREE_DISK_GB:.0f} GB minimum. "
            "Stage C retains 18-20 GB of classification IQ per sweep and a sweep "
            "that started at 27.65 GB ran out of disk (CLAUDE.md §4, D75). Free space (see docs/IQ_CLEANUP_20260921.md), or pass "
            "--allow-low-disk."
        )
    return None


def evaluate_preflight(readings: PreflightReadings, options: PreflightOptions) -> PreflightResult:
    """Pure decision: which checks fail, and which of those an allow flag
    waives. A waived failure is logged at WARNING and kept in `overridden`
    (rule 8: an override is never silent)."""
    result = PreflightResult(readings=readings)
    if not readings.rapl_present:
        result.overridden.append(
            "no RAPL power-capping interface exists on this host so PL1 was not checked"
        )
    checks = (
        (_power_message(readings, options.max_pl1_w), options.allow_uncapped_power,
         "--allow-uncapped-power"),
        (_temp_message(readings), options.allow_hot_start, "--allow-hot-start"),
        (_disk_message(readings), options.allow_low_disk, "--allow-low-disk"),
    )
    for message, allowed, flag in checks:
        if message is None:
            continue
        if allowed:
            result.overridden.append(f"{flag}: {message}")
        else:
            result.refusals.append(message)
    return result


def run_preflight(
    output_dir: Path, options: PreflightOptions, readers: Readers | None = None,
) -> PreflightResult:
    """Take the readings, decide, and record `thermal/preflight.json` (and,
    on refusal, `thermal/refusal.txt`, which the GUI surfaces)."""
    readers = readers or Readers()
    pl1_w, pl2_w = readers.rapl_limits_w()
    readings = PreflightReadings(
        pl1_w=pl1_w, pl2_w=pl2_w,
        package_temp_c=readers.package_temp_c(),
        free_disk_gb=readers.free_disk_gb(output_dir),
        disk_path=str(output_dir),
        rapl_present=readers.rapl_present(),
    )
    result = evaluate_preflight(readings, options)

    thermal_dir = output_dir / THERMAL_SUBDIR
    thermal_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "readings": asdict(readings),
        "options": asdict(options),
        "limits": {
            "max_pl1_w": options.max_pl1_w,
            "max_start_package_temp_c": MAX_START_PACKAGE_TEMP_C,
            "min_free_disk_gb": MIN_FREE_DISK_GB,
        },
        "ok": result.ok,
        "refusals": result.refusals,
        "overridden": result.overridden,
    }
    (thermal_dir / PREFLIGHT_FILENAME).write_text(json.dumps(record, indent=2) + "\n")
    refusal_path = thermal_dir / REFUSAL_FILENAME
    if result.refusals:
        refusal_path.write_text("\n".join(result.refusals) + "\n")
    elif refusal_path.exists():
        refusal_path.unlink()  # our own artefact from an earlier refused attempt
    for line in result.overridden:
        logger.warning("survey preflight OVERRIDDEN by %s", line)
    for line in result.refusals:
        logger.error("%s", line)
    if result.ok:
        logger.info(
            "survey preflight ok: PL1=%s W PL2=%s W package=%s C free=%s GB",
            readings.pl1_w, readings.pl2_w, readings.package_temp_c,
            None if readings.free_disk_gb is None else round(readings.free_disk_gb, 1),
        )
    return result


# --- Automatic guard ---------------------------------------------------------


def build_guard_command(
    survey_pid: int, output_dir: Path, cpus: str, python: str | None = None,
) -> list[str]:
    """`tools/thermal_guard.py` argv for a survey run."""
    thermal_dir = output_dir / THERMAL_SUBDIR
    return [
        python or sys.executable, str(GUARD_SCRIPT),
        "--pid", str(survey_pid),
        "--mode", GUARD_MODE,
        "--out-prefix", str(thermal_dir / GUARD_OUT_PREFIX_NAME),
        "--sweep-dir", str(output_dir),
        "--cpus", cpus,
    ]


def start_guard(
    survey_pid: int, output_dir: Path, policy: CpuPolicy,
    settle_s: float = GUARD_STARTUP_SETTLE_S,
) -> subprocess.Popen:
    """Launch the guard detached (`start_new_session`, so a terminal signal
    aimed at the survey's process group does not kill it separately), with
    its own output in `thermal/guard.log`. Not affinity-restricted: it is
    started before any worker and inherits the parent's full mask.

    Raises `RuntimeError` if it cannot be started or exits during the settle
    window."""
    thermal_dir = output_dir / THERMAL_SUBDIR
    thermal_dir.mkdir(parents=True, exist_ok=True)
    command = build_guard_command(survey_pid, output_dir, policy.guard_cpus())
    logger.debug("thermal guard command: %s", command)
    log_path = thermal_dir / GUARD_LOG_FILENAME
    try:
        with log_path.open("ab") as log:
            proc = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
    except OSError as exc:
        raise RuntimeError(f"could not start thermal guard: {exc}") from exc
    time.sleep(settle_s)
    returncode = proc.poll()
    if returncode is not None:
        raise RuntimeError(
            f"thermal guard exited immediately with code {returncode}; see {log_path}"
        )
    logger.info("thermal guard started: pid=%d cpus=%s log=%s",
                proc.pid, policy.guard_cpus(), log_path)
    return proc


def stop_guard(proc: subprocess.Popen | None) -> None:
    """Terminate the guard (SIGTERM, then SIGKILL after a timeout)."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=GUARD_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        logger.warning("thermal guard pid %d ignored SIGTERM; killing", proc.pid)
        proc.kill()
        proc.wait()
    logger.info("thermal guard stopped")
