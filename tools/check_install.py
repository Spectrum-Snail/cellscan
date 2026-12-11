#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hardware-free install self-check (docs/PORTABILITY.md, M35 phase 1, D84).

    python tools/check_install.py --profile nr|single|survey

Prints one PASS / FAIL / WARN line per check, with the fix for anything that is
not PASS, and exits non-zero when a required check FAILs. WARN never changes the
exit code. It captures nothing, touches no radio and writes nothing.

Every check is a pure function from observations (passed in, so tests mock them)
to `CheckResult` records; `main` only wires the real observations in. Binary paths
come from the runners' own path functions, so a path changed there is followed
here (CLAUDE.md rule 2 / no duplicated constants).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("tools.check_install")

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"

PROFILES = ("nr", "single", "survey")

# Python floor: pyproject.toml `requires-python = ">=3.12"`.
MIN_PYTHON = (3, 12)
# pyproject.toml [project].dependencies / [project.optional-dependencies].dev,
# as import names.
REQUIRED_MODULES = ("numpy", "scipy", "pycrate_asn1dir", "fastapi", "uvicorn", "websockets")
DEV_MODULES = ("pytest", "httpx")

# One NR capture with SIB1 is 30.72 MS/s x 5 s x 8 B = 1.23 GB (docs/ARCHITECTURE.md
# D83 (e)); LTE/WCDMA captures are smaller. FAIL below the floor, WARN below the
# comfortable figure. A survey's own floor is the preflight's (thermal.MIN_FREE_DISK_GB).
SINGLE_DISK_FAIL_GB = 5.0
SINGLE_DISK_WARN_GB = 10.0
BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1024 ** 3
# Fraction of total RAM conservatively treated as available during preflight.
SURVEY_AVAILABLE_FRACTION = 0.9

FFTWISDOM_PATH = Path("~/.srsran_fftwisdom")
CPUINFO_PATH = Path("/proc/cpuinfo")
MEMINFO_PATH = Path("/proc/meminfo")
PROC_ROOT = Path("/proc")

# A binary that cannot even start: shell codes for "cannot execute" / "not found",
# and SIGILL as a negative returncode (a -march=native build from another CPU).
EXEC_FAILURE_CODES = (126, 127)
SIGILL_RETURNCODE = -4
LOADER_ERROR_MARKERS = ("error while loading shared libraries", "cannot execute binary file",
                        "Exec format error")
RUN_TIMEOUT_S = 20.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str
    fix: str = ""


@dataclass(frozen=True)
class BinarySpec:
    name: str
    path: Path
    build_hint: str
    profiles: tuple[str, ...]


# ---------------------------------------------------------------------------
# Pure check functions
# ---------------------------------------------------------------------------


def check_python_version(version_info: Sequence[int]) -> CheckResult:
    have = tuple(version_info[:3])
    if tuple(version_info[:2]) >= MIN_PYTHON:
        return CheckResult("python version", PASS, ".".join(map(str, have)))
    return CheckResult(
        "python version", FAIL, f"{'.'.join(map(str, have))}; need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        "install python3.12 and python3.12-venv, then scripts/install_profile.sh",
    )


def check_modules(modules: Iterable[str], *, required: bool,
                  find_spec: Callable[[str], object | None] = importlib.util.find_spec) -> CheckResult:
    missing = [m for m in modules if find_spec(m) is None]
    label = "python packages" if required else "python dev packages"
    if not missing:
        return CheckResult(label, PASS, "all importable")
    return CheckResult(
        label, FAIL if required else WARN, "missing: " + ", ".join(missing),
        "scripts/install_profile.sh (creates .venv and runs pip install -e '.[dev]'), "
        "then run this check with .venv/bin/python",
    )


def run_probe(command: Sequence[str], timeout_s: float = RUN_TIMEOUT_S) -> tuple[int | None, str]:
    """Run `command` and return (returncode, combined output). `(None, reason)` if it
    could not be started at all or timed out. Used for the binaries' own harmless
    `--help`; none of them reads a file or opens the radio on it."""
    try:
        proc = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout_s:.0f} s"
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def check_binary(spec: BinarySpec, *, probe: Callable[[Sequence[str]], tuple[int | None, str]] = run_probe,
                 is_file: Callable[[Path], bool] = Path.is_file,
                 is_executable: Callable[[Path], bool] = lambda p: os.access(p, os.X_OK)) -> CheckResult:
    label = f"binary {spec.name}"
    if not is_file(spec.path):
        return CheckResult(label, FAIL, f"{spec.path} does not exist", spec.build_hint)
    if not is_executable(spec.path):
        return CheckResult(label, FAIL, f"{spec.path} is not executable", f"chmod +x {spec.path}, or {spec.build_hint}")
    rc, output = probe([str(spec.path), "--help"])
    if rc is None:
        return CheckResult(label, FAIL, f"{spec.path}: {output}", spec.build_hint)
    if rc in EXEC_FAILURE_CODES or any(m in output for m in LOADER_ERROR_MARKERS):
        return CheckResult(label, FAIL, f"{spec.path} will not start: {output.strip()[:200]}",
                           f"missing shared library or wrong architecture; {spec.build_hint}")
    if rc == SIGILL_RETURNCODE:
        return CheckResult(label, FAIL, f"{spec.path} died with an illegal instruction",
                           f"it was built with -march=native for another CPU; rebuild here: {spec.build_hint}")
    return CheckResult(label, PASS, f"{spec.path} starts (exit {rc} on --help)")


def check_avx2(cpuinfo_text: str | None, *, required: bool) -> CheckResult:
    name = "CPU AVX2"
    if cpuinfo_text is None:
        return CheckResult(name, WARN, "could not read /proc/cpuinfo", "check the CPU model by hand")
    flags: set[str] = set()
    for line in cpuinfo_text.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    if "avx2" in flags:
        return CheckResult(name, PASS, "avx2 present")
    status = FAIL if required else WARN
    return CheckResult(name, status, "avx2 absent",
                       "tools/lte_sib1_file is compiled with -mavx2 and will not run on this CPU; use the nr profile only "
                       "or a CPU with AVX2")


def check_free_disk(free_gb: float | None, *, fail_gb: float, warn_gb: float | None, what: str,
                    override_flag: str = "") -> CheckResult:
    name = f"free disk ({what})"
    if free_gb is None:
        return CheckResult(name, WARN, "could not read free space", "check `df -h .`")
    detail = f"{free_gb:.1f} GB free"
    flag = f"; the survey's own override is {override_flag}" if override_flag else ""
    if free_gb < fail_gb:
        return CheckResult(name, FAIL, f"{detail}, need {fail_gb:g} GB", f"free disk space{flag}")
    if warn_gb is not None and free_gb < warn_gb:
        return CheckResult(name, WARN, f"{detail}, comfortable is {warn_gb:g} GB", "free some space before a long session")
    return CheckResult(name, PASS, detail)


def check_fftwisdom(exists: bool) -> CheckResult:
    name = "~/.srsran_fftwisdom"
    if exists:
        return CheckResult(name, PASS, "present")
    return CheckResult(
        name, WARN, "absent: srsRAN's FFTW plans are created on first use",
        "decode repeatability was shown only with a populated file (CLAUDE.md §1, M29); the first decodes on a fresh "
        "machine may differ from later ones. Run one capture and decode to populate it",
    )


def check_rapl(pl1_w: float | None, pl2_w: float | None, max_pl1_w: float) -> CheckResult:
    name = "RAPL power limits readable"
    if pl1_w is None:
        return CheckResult(name, WARN, "/sys/class/powercap/intel-rapl:0 not readable (non-Intel or no powercap)",
                           "a survey's preflight refuses unless you pass --allow-uncapped-power")
    if pl1_w > max_pl1_w:
        return CheckResult(name, WARN, f"PL1 {pl1_w:g} W is above the survey limit {max_pl1_w:g} W",
                           "apply the cap (scripts/thermal/apply_power_cap.sh, root) or pass --allow-uncapped-power")
    return CheckResult(name, PASS, f"PL1 {pl1_w:g} W" + (f", PL2 {pl2_w:g} W" if pl2_w is not None else ""))


def check_coretemp(temp_c: float | None) -> CheckResult:
    name = "coretemp package temperature readable"
    if temp_c is None:
        return CheckResult(name, WARN, "no coretemp hwmon sensor", "a survey's preflight refuses unless you pass --allow-hot-start, "
                           "and the thermal guard cannot protect the host")
    return CheckResult(name, PASS, f"{temp_c:.0f} C")


def check_ram(total_gib: float | None, physical_cores: int | None = None) -> CheckResult:
    """M35 phase 2 (D85): a survey sizes its workers from the host, so low RAM is a
    slower survey, not a refusal; only a host below the model for ONE classify
    and one decode worker fails. MemAvailable is estimated as 90% of MemTotal."""
    name = "RAM for a survey"
    if total_gib is None:
        return CheckResult(name, WARN, "could not read /proc/meminfo", "")
    from cellscan.survey import host_profile as hp

    decode = hp.DECODE_WORKERS_LARGE_HOST if (physical_cores or 0) >= hp.DECODE_TWO_WORKER_MIN_CORES \
        else hp.DECODE_WORKERS_SMALL_HOST
    avail = total_gib * SURVEY_AVAILABLE_FRACTION
    mem_bound = hp.memory_bound_classify_workers(avail, decode)
    detail = (f"{total_gib:.1f} GiB total (about {avail:.0f} GiB available); the memory model allows "
              f"{max(mem_bound, 0)} classify workers beside {decode} decode workers")
    if mem_bound < 1:
        return CheckResult(name, FAIL, detail, "below the measured memory model for even one classify worker; "
                           "add RAM, or use single-frequency mode")
    if mem_bound < hp.CLASSIFY_WORKER_CAP:
        return CheckResult(name, WARN, detail + "; the survey will auto-size to fewer workers and run longer",
                           "close other memory-heavy applications before a sweep (--classify-workers overrides)")
    return CheckResult(name, PASS, detail)


PINNED_SRSUE_RELATIVE = Path("external/srsRAN_4G/build/srsue/src/srsue")


def parse_gnuradio_version(output: str) -> str | None:
    m = re.search(r"(\d+\.\d+\.\d+(?:\.\d+)?)", output)
    return m.group(1) if m else None


def check_grgsm(which: Callable[[str], str | None] = shutil.which,
                probe: Callable[[Sequence[str]], tuple[int | None, str]] = run_probe) -> CheckResult:
    """`grgsm_decode --help` must run, and the GNU Radio version it sits on is
    reported for diagnostics. The build recipe is documented in scripts/build_grgsm.sh."""
    name = "grgsm_decode (gr-gsm)"
    found = which("grgsm_decode")
    fix = ("scripts/build_grgsm.sh (UNTESTED recipe: Ubuntu packaged GNU Radio + the pinned fork), or "
           "docs/PORTABILITY.md for the source-built GNU Radio fallback; without it `cellscan gsm` fails and "
           "a survey can be restricted with --technologies lte,wcdma,nr")
    if not found:
        return CheckResult(name, WARN, "not on PATH (GSM only)", fix)
    rc, output = probe([found, "--help"])
    gr_rc, gr_out = probe(["gnuradio-config-info", "--version"])
    gr_version = parse_gnuradio_version(gr_out) if gr_rc == 0 else None
    gr_text = f"GNU Radio {gr_version}" if gr_version else "GNU Radio version unknown (gnuradio-config-info not usable)"
    if rc is None or rc != 0 or "usage" not in output.lower():
        return CheckResult(name, FAIL, f"{found} --help failed (exit {rc}): {output.strip()[:200]}; {gr_text}", fix)
    return CheckResult(name, PASS, f"{found} --help runs; {gr_text}")


def check_srsue(which: Callable[[str], str | None], probe: Callable[[Sequence[str]], tuple[int | None, str]],
                pinned: Path) -> CheckResult:
    """srsue is the LTE fallback decoder only (D65). Every parser fixture came
    from 23.4.0; the pinned build is 25.10.0, compared on 14 corpus captures only
    (docs/ARCHITECTURE.md D85)."""
    name = "srsue (LTE fallback)"
    found = which("srsue")
    source = "PATH"
    if not found and pinned.is_file():
        found, source = str(pinned), "pinned build (used automatically when srsue is not on PATH)"
    if not found:
        return CheckResult(name, WARN, "not on PATH and no pinned build",
                           "scripts/build_srsran.sh builds external/srsRAN_4G/build/srsue/src/srsue; the default LTE "
                           "path (lte_sib1_file) does not need srsue")
    rc, output = probe([found, "--version"])
    m = re.search(r"Version\s+(\S+)", output)
    version = m.group(1) if m else "unknown version"
    return CheckResult(name, PASS if rc == 0 else WARN, f"{found} from {source}: srsue {version}")


def check_on_path(command: str, *, role: str, which: Callable[[str], str | None] = shutil.which,
                  fix: str) -> CheckResult:
    found = which(command)
    if found:
        return CheckResult(f"{command} on PATH", PASS, found)
    return CheckResult(f"{command} on PATH", WARN, f"not found ({role})", fix)


# ---------------------------------------------------------------------------
# Wiring to the real machine
# ---------------------------------------------------------------------------


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def private_checks() -> ModuleType | None:
    """Load the optional checks only when the private backend is installed."""
    if (importlib.util.find_spec("tools.check_install_ota") is None
            or importlib.util.find_spec("cellscan.capture.ota_runner") is None):
        return None
    return importlib.import_module("tools.check_install_ota")


def binary_specs() -> list[BinarySpec]:
    """Binaries with the paths the runners themselves resolve."""
    from cellscan.decoders.lte import sib1_tool
    from cellscan.decoders.nr import native_windows, sib1_file_runner, ssb_file_test_runner
    from cellscan.survey import lte_cellsearch

    def resolved(fn: Callable[[], Path], fallback: Path) -> Path:
        try:
            return Path(fn())
        except (FileNotFoundError, native_windows.NativeWindowsError):
            return fallback

    nr = ("nr", "single", "survey")
    lte = ("single", "survey")
    private = private_checks()
    return (private.binary_specs() if private is not None else []) + [
        BinarySpec("ssb_file_test", resolved(ssb_file_test_runner.default_ssb_file_test_binary,
                                              ssb_file_test_runner._REPO_ROOT / ssb_file_test_runner.SSB_FILE_TEST_RELATIVE_PATH),
                   "scripts/build_srsran.sh", nr),
        BinarySpec("nr_ssb_windows_file", resolved(native_windows.default_native_binary,
                                                    native_windows._REPO_ROOT / native_windows.NATIVE_BINARY_RELATIVE_PATH),
                   "scripts/build_nr_ssb_windows_file.sh", nr),
        BinarySpec("nr_sib1_file", sib1_file_runner.default_sib1_file_binary(), "scripts/build_nr_sib1_file.sh", nr),
        BinarySpec("nr_sib1_asn1", sib1_file_runner.default_sib1_asn1_binary(), "scripts/build_nr_sib1_asn1.sh", nr),
        BinarySpec("lte_cellsearch_file", lte_cellsearch.helper_path(), "scripts/build_lte_cellsearch_file.sh", lte),
        BinarySpec("lte_sib1_file", sib1_tool.binary_path(), "scripts/build_lte_sib1_file.sh", lte),
    ]


def run_ldd(path: Path) -> str | None:
    rc, output = run_probe(["ldd", str(path)])
    return output if rc is not None else None


def run_checks(profile: str) -> list[CheckResult]:
    results: list[CheckResult] = [
        check_python_version(sys.version_info),
        check_modules(REQUIRED_MODULES, required=True),
        check_modules(DEV_MODULES, required=False),
    ]
    try:
        specs = [s for s in binary_specs() if profile in s.profiles]
    except ImportError as exc:
        results.append(CheckResult("cellscan importable", FAIL, str(exc),
                                   "run with the project's venv: .venv/bin/python tools/check_install.py"))
        specs = []
    for spec in specs:
        results.append(check_binary(spec))
        private = private_checks()
        if private is not None:
            results.extend(private.binary_checks(spec))
    private = private_checks()
    if private is not None:
        results.append(private.check_udev_rule(private.UDEV_RULE_DIRS))
    results.append(check_avx2(_read_text(CPUINFO_PATH), required=profile != "nr"))
    if private is not None:
        results.extend(private.device_checks())

    free_gb: float | None
    try:
        free_gb = shutil.disk_usage(REPO_ROOT).free / BYTES_PER_GB
    except OSError:
        free_gb = None
    if profile == "survey":
        from cellscan.survey import thermal
        results.append(check_free_disk(free_gb, fail_gb=thermal.MIN_FREE_DISK_GB, warn_gb=None,
                                       what="survey preflight minimum", override_flag="--allow-low-disk"))
    else:
        results.append(check_free_disk(free_gb, fail_gb=SINGLE_DISK_FAIL_GB, warn_gb=SINGLE_DISK_WARN_GB,
                                       what="one capture is 0.6-1.2 GB"))
    results.append(check_fftwisdom(FFTWISDOM_PATH.expanduser().exists()))

    if profile == "survey":
        from cellscan.survey import thermal
        pl1, pl2 = thermal.read_rapl_limits_w()
        results.append(check_rapl(pl1, pl2, thermal.DEFAULT_MAX_PL1_W))
        results.append(check_coretemp(thermal.read_package_temp_c()))
        meminfo = _read_text(MEMINFO_PATH)
        total_gib = None
        if meminfo:
            m = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
            total_gib = int(m.group(1)) * 1024 / BYTES_PER_GIB if m else None
        from cellscan.survey import host_profile as _hp
        results.append(check_ram(total_gib, _hp.detect_host().physical_cores))
    if profile in ("single", "survey"):
        results.append(check_grgsm(shutil.which, run_probe))
        results.append(check_srsue(shutil.which, run_probe, REPO_ROOT / PINNED_SRSUE_RELATIVE))
    return results


def format_result(result: CheckResult) -> str:
    line = f"[{result.status}] {result.name}: {result.detail}"
    if result.status != PASS and result.fix:
        line += f"\n        fix: {result.fix}"
    return line


def exit_code(results: Iterable[CheckResult]) -> int:
    return 1 if any(r.status == FAIL for r in results) else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hardware-free install self-check (docs/PORTABILITY.md).")
    parser.add_argument("--profile", choices=PROFILES, required=True,
                        help="nr: cellscan nr; single: adds lte/wcdma tools and the GSM/srsue notes; survey: adds the "
                             "survey's host requirements")
    parser.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    results = run_checks(args.profile)
    for result in results:
        print(format_result(result))
    counts = {s: sum(1 for r in results if r.status == s) for s in (PASS, WARN, FAIL)}
    print(f"\nprofile {args.profile}: {counts[PASS]} PASS, {counts[WARN]} WARN, {counts[FAIL]} FAIL")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
