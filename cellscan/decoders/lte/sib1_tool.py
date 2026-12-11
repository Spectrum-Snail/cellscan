# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parser, runner and CellReport-field mapping for tools/lte_sib1_file (M21.1).

docs/ARCHITECTURE.md D61; docs/LTE_THIN_DECODER_STUDY_20261001.md section 6 is
the contract. `tools/lte_sib1_file` is a small single-threaded C++ program on
srsRAN_4G's own libraries that decodes the MIB and SIB1 of one (file, PCI)
hypothesis from a cf32 capture and prints one JSON object per line. This module
is the Python half:

* **a pure parser** (`parse_jsonl`) from that text to frozen dataclasses. Every
  field is validated against its specification domain
  (`cellscan/model/lte_constants.py`); an out-of-domain or contradictory line
  raises `Sib1ToolParseError` rather than being repaired (CLAUDE.md rules 1, 8).
  Counts in the final `summary` are cross-checked against the event lines, so a
  tool/parser version skew or a truncated stream is loud, not a quiet wrong
  answer. `mib_rejected` events are the one place out-of-domain values are
  *expected* (that is what a false CRC pass looks like, D48), so only their
  structure and violation codes are checked, and the violations the parser can
  re-derive from the fields must be present;
* **a thin subprocess runner** (`run_sib1_tool`): explicit timeout, captured
  stdout/stderr, the full command line logged at DEBUG, private `HOME` and a
  frozen FFTW wisdom file (below);
* **a pure mapping** (`report_fields`) from one parsed per-PCI run to the
  `CellReport` fields it would populate. **No plugin is built or registered
  here**: `cellscan/decoders/lte/plugin.py` (M21.2, behind
  `LtePlugin(thin_decoder=True)`) calls this module.

**Rate and capture gating.** Rule 3 (verified rate, raw mode, quality passed,
zero drops) is the caller's job and is done before a capture reaches this
module (`cellscan.capture`); the tool itself additionally refuses a file whose
sample rate is not the standard rate for `--prb` (`LTE_PRB_TO_SAMPLE_RATE_HZ`),
which is why a 15 MHz (75 PRB) cell needs the existing 30.72 -> 23.04 MS/s
resample upstream.

"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

from cellscan.model.cell_report import Plmn
from cellscan.model.lte_constants import (
    CELL_IDENTITY_BITS,
    LTE_CELL_BARRED_VALUES,
    LTE_CELL_RESERVED_FOR_OPERATOR_VALUES,
    LTE_ENB_ID_BITS,
    LTE_FREQ_BAND_INDICATOR_MAX,
    LTE_FREQ_BAND_INDICATOR_MIN,
    LTE_INTRA_FREQ_RESELECTION_VALUES,
    LTE_MAX_PLMN_ENTRIES,
    LTE_MCC_DIGIT_COUNT,
    LTE_MIB_DL_BANDWIDTH_PRB,
    LTE_MIB_PHICH_DURATIONS,
    LTE_MIB_PHICH_RESOURCES,
    LTE_MNC_DIGIT_COUNTS,
    LTE_N_ID_2_VALUES,
    LTE_PBCH_ANTENNA_PORT_COUNTS,
    LTE_PCI_COUNT,
    LTE_PRB_TO_SAMPLE_RATE_HZ,
    LTE_SFN_MODULUS,
    LTE_TAC_BITS,
    LTE_TDD_SPECIAL_SUBFRAME_PATTERN_COUNT,
    LTE_TDD_SUBFRAME_ASSIGNMENT_COUNT,
    bandwidth_for_prb,
)
from cellscan.runtime_paths import runtime_root

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.decoders.lte.sib1_tool")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Output schema version this parser understands (tools/lte_sib1_file `SCHEMA_VERSION`).
SCHEMA_VERSION = 1

TOOL_NAME = "lte_sib1_file"

# A rejected MIB pass's violation codes. The first three are D48's vocabulary
# (docs/PLUGIN_CONTRACT.md §2 rule 6) extended to the thin decoder's MIB gate;
# `pci_out_of_range` is D48's too but the tool takes its PCI from the command
# line, so it is only ever raised by this module (`validate_start`).
VIOLATION_PCI_OUT_OF_RANGE = "pci_out_of_range"
VIOLATION_DL_PRB_NOT_MIB_ENCODABLE = "dl_prb_not_mib_encodable"
VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK = "n_ports_not_pbch_crc_mask"
VIOLATION_PRB_NE_FILE_RATE = "prb_ne_file_rate"
VIOLATION_CONFIG_INCONSISTENT = "config_inconsistent"
VIOLATION_SFN_INCONSISTENT = "sfn_inconsistent"

#: Codes the *tool* can emit in `mib_rejected.violations` / `mib_rejected_by_code`.
TOOL_VIOLATION_CODES: tuple[str, ...] = (
    VIOLATION_DL_PRB_NOT_MIB_ENCODABLE,
    VIOLATION_PRB_NE_FILE_RATE,
    VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK,
    VIOLATION_CONFIG_INCONSISTENT,
    VIOLATION_SFN_INCONSISTENT,
)

#: exit_reason values that mean the file was processed to a stop.
PROCESSED_EXIT_REASONS: frozenset[str] = frozenset(
    {"eof", "max_frames", "sync_error", "mib_error", "ue_dl_init_failed"}
)
#: exit_reason values that mean the tool could not start (the summary then carries only `detail`).
FATAL_EXIT_REASONS: frozenset[str] = frozenset({"bad_args", "io_error", "init_failed"})
WARMUP_EXIT_REASON = "warmup"

CONFIDENCE_DECODED = "decoded"
CONFIDENCE_PARTIAL = "partial"
CONFIDENCE_UNVERIFIED = "unverified"

DEFAULT_TIMEOUT_S = 60.0
# The warm-up plans six FFT sets with no IQ; it takes a fraction of a second each.
WARMUP_TIMEOUT_S = 120.0
STDERR_TAIL_CHARS = 2000

_REPO_ROOT = runtime_root()
DEFAULT_BINARY_PATH = _REPO_ROOT / "build" / "lte_sib1_file" / "lte_sib1_file"
BINARY_ENV_VAR = "CELLSCAN_LTE_SIB1_BIN"
DEFAULT_STATE_DIR = _REPO_ROOT / "build" / "lte_sib1_file" / "state"
STATE_DIR_ENV_VAR = "CELLSCAN_LTE_SIB1_STATE_DIR"
#: srsRAN's hard-coded wisdom file name under $HOME (dft_fftw.c FFTW_WISDOM_FILE).
WISDOM_FILE_NAME = ".srsran_fftwisdom"
_FROZEN_NAME = "wisdom.frozen"
_META_NAME = "wisdom.frozen.json"
_LOCK_NAME = "wisdom.lock"
_RUN_HOME_DIR = "run_home"


@contextmanager
def _exclusive_file_lock(path: Path):
    """Lock a state file on POSIX or Windows without a platform-specific fallback gap."""
    with path.open("a+b") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            return

        import msvcrt

        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        while True:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)

#: One cell identity's macro eNB / sector split: 20 + 8 bits of the 28 (TS 36.300).
_CELL_SECTOR_MASK = (1 << (CELL_IDENTITY_BITS - LTE_ENB_ID_BITS)) - 1
_CELL_ID_HEX_DIGITS = (CELL_IDENTITY_BITS + 3) // 4  # 7, as docs/PLUGIN_CONTRACT.md §3's "0x01A2B03"
_N_ID_2_COUNT = len(LTE_N_ID_2_VALUES)  # PCI = 3 * N_ID_1 + N_ID_2, TS 36.211 §6.11


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class Sib1ToolError(Exception):
    """Base class for everything this module raises about the tool's output."""


class Sib1ToolParseError(Sib1ToolError, ValueError):
    """The tool's output is malformed, out of domain, or self-contradictory."""


class Sib1ToolReportedFailure(Sib1ToolError):
    """The tool printed a summary saying it could not start (bad args, I/O, init)."""

    def __init__(self, exit_reason: str, detail: str | None) -> None:
        super().__init__(f"{TOOL_NAME} reported {exit_reason}: {detail}")
        self.exit_reason = exit_reason
        self.detail = detail


class Sib1ToolUnavailable(Sib1ToolError):
    """The binary is not built (scripts/build_lte_sib1_file.sh)."""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolStart:
    schema: int
    pci: int
    prb: int
    rate_hz: float
    frame_type: str
    cfo_hint_hz: float | None
    max_frames: int | None
    warmup: bool
    # M21.3: present in the start event only when the tool option was on; None otherwise.
    harq_combine: bool | None = None
    min_sss_ratio: float | None = None


@dataclass(frozen=True)
class AcceptedMib:
    """A CRC-16 pass that cleared every gate (`mib` event)."""

    index: int            # which CRC pass in the file (1-based)
    sfn: int
    prb: int
    ports: int
    phich_length: str
    phich_resources: str
    cfo_hz: float | None
    sample_offset: int
    sf0_start_sample: int
    snr_db: float | None
    sfn_checked: bool     # an SFN counted forward from an earlier pass was compared with this one


@dataclass(frozen=True)
class RejectedMib:
    """A CRC-16 pass the gate refused (`mib_rejected` event). Never a source of cell fields (D48)."""

    index: int
    sfn: int
    prb: int
    ports: int
    phich_length: str
    phich_resources: str
    cfo_hz: float | None
    sample_offset: int
    sf0_start_sample: int
    snr_db: float | None
    violations: tuple[str, ...]

    def as_diagnostic(self, pci_hypothesis: int | None = None) -> dict[str, Any]:
        """The diagnostic record. `pci_hypothesis` (M21.2) names the PCI the
        tool was asked to test when it saw this CRC pass -- carrier-wide
        `extra["rejected_mibs"]` mixes entries from several hypotheses."""
        return {
            "pci_hypothesis": pci_hypothesis,
            "index": self.index,
            "sfn": self.sfn,
            "prb": self.prb,
            "n_ports": self.ports,
            "phich_length": self.phich_length,
            "phich_resources": self.phich_resources,
            "cfo_hz": self.cfo_hz,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class Sib1Attempt:
    index: int
    sfn: int
    dci_found: bool
    rv: int | None
    mcs: int | None
    tbs: int | None
    crc_ok: bool | None
    snr_db: float | None


@dataclass(frozen=True)
class PlmnEntry:
    mcc: str
    mnc: str
    mcc_present: bool            # False: the SIB1 omitted the MCC and `mcc` is the previous entry's
    reserved_for_operator: str


@dataclass(frozen=True)
class TddCfg:
    sf_assignment: int
    special_sf_patterns: int


@dataclass(frozen=True)
class Sib1Message:
    """One distinct CRC-24-passing, ASN.1-unpacked SIB1 (`sib1` event)."""

    occasion_index: int
    sfn: int
    rv: int
    plmns: tuple[PlmnEntry, ...]
    tac: int
    cell_identity: int
    cell_barred: str
    intra_freq_reselection: str
    freq_band_indicator: int
    tdd_cfg: TddCfg | None
    payload_hex: str

    @property
    def cell_id_hex(self) -> str:
        """28-bit cellIdentity as docs/PLUGIN_CONTRACT.md §3's `"0x01A2B03"`."""
        return f"0x{self.cell_identity:0{_CELL_ID_HEX_DIGITS}X}"

    @property
    def enb_id(self) -> int:
        return self.cell_identity >> (CELL_IDENTITY_BITS - LTE_ENB_ID_BITS)

    @property
    def cell_sector_id(self) -> int:
        return self.cell_identity & _CELL_SECTOR_MASK

    def identity(self) -> tuple[tuple[tuple[str, str], ...], int, int]:
        """What must agree between two SIB1s of one cell: PLMN list, TAC, cell identity."""
        return (tuple((p.mcc, p.mnc) for p in self.plmns), self.tac, self.cell_identity)


@dataclass(frozen=True)
class FirstMib:
    sfn: int
    prb: int
    ports: int
    phich_length: str
    phich_resources: str
    cfo_hz: float | None
    snr_db: float | None


@dataclass(frozen=True)
class PayloadStat:
    payload_hex: str
    count: int
    first_sfn: int


@dataclass(frozen=True)
class ToolSummary:
    schema: int
    pci: int
    prb: int
    rate_hz: float
    frame_type: str
    exit_reason: str
    subframes_read: int
    aligned_subframes: int
    sync_losses: int
    mib_attempts: int
    mib_crc_pass: int
    mib_accepted: int
    mib_rejected: int
    mib_rejected_by_code: Mapping[str, int]
    mib_sfn_agreements: int
    mib_confirmed: bool
    mib: FirstMib | None
    mib_events_suppressed: int
    mib_rejected_events_suppressed: int
    sib1_attempts: int
    sib1_attempt_events_suppressed: int
    dci_found: int
    pdsch_crc_pass: int
    sib1_unpacked: int
    other_bcch: int
    unpack_fail: int
    distinct_sib1_payloads: int
    sib1_payloads: tuple[PayloadStat, ...]
    sib1_payloads_dropped: int
    first_sf0_start_sample: int | None
    elapsed_s: float
    peak_rss_kb: int
    # M21.3: present in the summary only when the matching tool option was on; None otherwise.
    sib1_windows_attempted: int | None = None   # --harq-combine: 80 ms windows with >= 1 SIB1 attempt
    sib1_windows_crc_pass: int | None = None    # --harq-combine: windows with >= 1 SIB1 CRC pass
    sync_locks_rejected: int | None = None      # --min-sss-ratio: ue_sync locks returned to the find state


@dataclass(frozen=True)
class Sib1ToolRun:
    """Everything one tool invocation (one file, one PCI hypothesis) reported."""

    start: ToolStart
    mibs: tuple[AcceptedMib, ...]
    rejected_mibs: tuple[RejectedMib, ...]
    attempts: tuple[Sib1Attempt, ...]
    sib1s: tuple[Sib1Message, ...]
    summary: ToolSummary | None   # None only for a --warmup run


# ---------------------------------------------------------------------------
# Field validation helpers
# ---------------------------------------------------------------------------


def _fail(lineno: int, msg: str) -> Sib1ToolParseError:
    return Sib1ToolParseError(f"line {lineno}: {msg}")


def _get(d: Mapping[str, Any], key: str, lineno: int) -> Any:
    if key not in d:
        raise _fail(lineno, f"missing field {key!r} in {d.get('event')!r} event")
    return d[key]


def _int(d: Mapping[str, Any], key: str, lineno: int, lo: int | None = None, hi: int | None = None) -> int:
    v = _get(d, key, lineno)
    if isinstance(v, bool) or not isinstance(v, int):
        raise _fail(lineno, f"{key!r} must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise _fail(lineno, f"{key!r}={v} below {lo}")
    if hi is not None and v > hi:
        raise _fail(lineno, f"{key!r}={v} above {hi}")
    return v


def _opt_int(d: Mapping[str, Any], key: str, lineno: int, lo: int | None = None, hi: int | None = None) -> int | None:
    if _get(d, key, lineno) is None:
        return None
    return _int(d, key, lineno, lo, hi)


def _float(d: Mapping[str, Any], key: str, lineno: int) -> float:
    v = _get(d, key, lineno)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise _fail(lineno, f"{key!r} must be a finite number, got {v!r}")
    return float(v)


def _opt_float(d: Mapping[str, Any], key: str, lineno: int) -> float | None:
    if _get(d, key, lineno) is None:
        return None
    return _float(d, key, lineno)


def _bool(d: Mapping[str, Any], key: str, lineno: int) -> bool:
    v = _get(d, key, lineno)
    if not isinstance(v, bool):
        raise _fail(lineno, f"{key!r} must be a boolean, got {v!r}")
    return v


# M21.3 option fields: the tool emits them only when the option is on, so a key may be
# absent (-> None). A key that is present must be valid; an explicit null is not valid.


def _absent_bool(d: Mapping[str, Any], key: str, lineno: int) -> bool | None:
    return _bool(d, key, lineno) if key in d else None


def _absent_nonneg_float(d: Mapping[str, Any], key: str, lineno: int) -> float | None:
    if key not in d:
        return None
    v = _float(d, key, lineno)
    if v < 0:
        raise _fail(lineno, f"{key!r} must be non-negative, got {v!r}")
    return v


def _absent_nonneg_int(d: Mapping[str, Any], key: str, lineno: int) -> int | None:
    return _int(d, key, lineno, lo=0) if key in d else None


def _opt_bool(d: Mapping[str, Any], key: str, lineno: int) -> bool | None:
    if _get(d, key, lineno) is None:
        return None
    return _bool(d, key, lineno)


def _str_in(d: Mapping[str, Any], key: str, lineno: int, allowed: Sequence[str]) -> str:
    v = _get(d, key, lineno)
    if not isinstance(v, str) or v not in allowed:
        raise _fail(lineno, f"{key!r}={v!r} is not one of {list(allowed)}")
    return v


def _hex_payload(d: Mapping[str, Any], key: str, lineno: int) -> str:
    v = _get(d, key, lineno)
    if (
        not isinstance(v, str)
        or not v
        or len(v) % 2
        or any(c not in "0123456789abcdef" for c in v)
    ):
        raise _fail(lineno, f"{key!r} must be non-empty lower-case hex of whole bytes, got {v!r}")
    return v


def mib_domain_violations(prb: int, ports: int, file_prb: int) -> tuple[str, ...]:
    """The per-pass MIB violations that need no history -- C `mib_pass_violations`'s twin.

    Used to cross-check a tool's `mib_rejected` claim: a rejected pass whose
    fields are out of domain must say so.
    """
    violations: list[str] = []
    if prb not in LTE_MIB_DL_BANDWIDTH_PRB:
        violations.append(VIOLATION_DL_PRB_NOT_MIB_ENCODABLE)
    if prb != file_prb:
        violations.append(VIOLATION_PRB_NE_FILE_RATE)
    if ports not in LTE_PBCH_ANTENNA_PORT_COUNTS:
        violations.append(VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK)
    return tuple(violations)


# ---------------------------------------------------------------------------
# Per-event parsers
# ---------------------------------------------------------------------------


def _parse_start(d: Mapping[str, Any], lineno: int) -> ToolStart:
    schema = _int(d, "schema", lineno)
    if schema != SCHEMA_VERSION:
        raise _fail(lineno, f"schema {schema} is not the version this parser reads ({SCHEMA_VERSION})")
    tool = _get(d, "tool", lineno)
    if tool != TOOL_NAME:
        raise _fail(lineno, f"tool {tool!r} is not {TOOL_NAME!r}")
    pci = _int(d, "pci", lineno)
    if pci not in range(LTE_PCI_COUNT):
        raise _fail(lineno, f"{VIOLATION_PCI_OUT_OF_RANGE}: pci {pci} not in 0..{LTE_PCI_COUNT - 1}")
    prb = _int(d, "prb", lineno)
    if prb not in LTE_PRB_TO_SAMPLE_RATE_HZ:
        raise _fail(lineno, f"prb {prb} is not one of {sorted(LTE_PRB_TO_SAMPLE_RATE_HZ)}")
    rate_hz = _float(d, "rate_hz", lineno)
    if abs(rate_hz - LTE_PRB_TO_SAMPLE_RATE_HZ[prb]) > 1.0:
        raise _fail(lineno, f"rate {rate_hz} Hz is not the standard rate for {prb} PRB")
    return ToolStart(
        schema=schema,
        pci=pci,
        prb=prb,
        rate_hz=rate_hz,
        frame_type=_str_in(d, "frame_type", lineno, ("fdd", "tdd")),
        cfo_hint_hz=_opt_float(d, "cfo_hint_hz", lineno),
        max_frames=_opt_int(d, "max_frames", lineno, lo=1),
        warmup=_bool(d, "warmup", lineno),
        harq_combine=_absent_bool(d, "harq_combine", lineno),
        min_sss_ratio=_absent_nonneg_float(d, "min_sss_ratio", lineno),
    )


def _mib_common(d: Mapping[str, Any], lineno: int, *, accepted: bool) -> dict[str, Any]:
    """Fields shared by `mib` and `mib_rejected`. Domain checks only for an accepted MIB."""
    index = _int(d, "index", lineno, lo=1)
    sfn = _int(d, "sfn", lineno)
    prb = _int(d, "prb", lineno)
    ports = _int(d, "ports", lineno)
    if accepted:
        if sfn not in range(LTE_SFN_MODULUS):
            raise _fail(lineno, f"sfn {sfn} not in 0..{LTE_SFN_MODULUS - 1}")
        if prb not in LTE_MIB_DL_BANDWIDTH_PRB:
            raise _fail(lineno, f"{VIOLATION_DL_PRB_NOT_MIB_ENCODABLE}: accepted MIB with prb {prb}")
        if ports not in LTE_PBCH_ANTENNA_PORT_COUNTS:
            raise _fail(lineno, f"{VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK}: accepted MIB with ports {ports}")
        phich_length = _str_in(d, "phich_length", lineno, LTE_MIB_PHICH_DURATIONS)
        phich_resources = _str_in(d, "phich_resources", lineno, LTE_MIB_PHICH_RESOURCES)
    else:
        # A rejected pass is allowed to be out of domain (that is why it was rejected), but it must
        # still be well-formed: strings, not arbitrary objects.
        phich_length = _get(d, "phich_length", lineno)
        phich_resources = _get(d, "phich_resources", lineno)
        if not isinstance(phich_length, str) or not isinstance(phich_resources, str):
            raise _fail(lineno, "phich_length / phich_resources must be strings")
    return dict(
        index=index,
        sfn=sfn,
        prb=prb,
        ports=ports,
        phich_length=phich_length,
        phich_resources=phich_resources,
        cfo_hz=_opt_float(d, "cfo_hz", lineno),
        sample_offset=_int(d, "sample_offset", lineno),
        sf0_start_sample=_int(d, "sf0_start_sample", lineno, lo=0),
        snr_db=_opt_float(d, "snr_db", lineno),
    )


def _parse_mib(d: Mapping[str, Any], lineno: int) -> AcceptedMib:
    return AcceptedMib(**_mib_common(d, lineno, accepted=True), sfn_checked=_bool(d, "sfn_checked", lineno))


def _parse_mib_rejected(d: Mapping[str, Any], lineno: int, start: ToolStart) -> RejectedMib:
    fields = _mib_common(d, lineno, accepted=False)
    codes = _get(d, "violations", lineno)
    if not isinstance(codes, list) or not codes:
        raise _fail(lineno, "a rejected MIB must carry a non-empty violations list")
    for code in codes:
        if code not in TOOL_VIOLATION_CODES:
            raise _fail(lineno, f"unknown violation code {code!r}")
    if len(set(codes)) != len(codes):
        raise _fail(lineno, f"duplicate violation codes {codes!r}")
    missing = set(mib_domain_violations(fields["prb"], fields["ports"], start.prb)) - set(codes)
    if missing:
        raise _fail(
            lineno,
            f"rejected MIB (prb {fields['prb']}, ports {fields['ports']}) omits the violation(s) "
            f"{sorted(missing)} that its own fields imply",
        )
    return RejectedMib(**fields, violations=tuple(codes))


def _parse_attempt(d: Mapping[str, Any], lineno: int) -> Sib1Attempt:
    dci = _bool(d, "dci_found", lineno)
    attempt = Sib1Attempt(
        index=_int(d, "index", lineno, lo=1),
        sfn=_int(d, "sfn", lineno, lo=0, hi=LTE_SFN_MODULUS - 1),
        dci_found=dci,
        rv=_opt_int(d, "rv", lineno, lo=0),
        mcs=_opt_int(d, "mcs", lineno, lo=0),
        tbs=_opt_int(d, "tbs", lineno, lo=0),
        crc_ok=_opt_bool(d, "crc_ok", lineno),
        snr_db=_opt_float(d, "snr_db", lineno),
    )
    dci_fields = (attempt.rv, attempt.mcs, attempt.tbs, attempt.crc_ok)
    if dci and None in dci_fields or not dci and any(v is not None for v in dci_fields):
        raise _fail(lineno, "sib1_attempt rv/mcs/tbs/crc_ok must be null exactly when no DCI was found")
    return attempt


def _parse_plmns(raw: Any, lineno: int) -> tuple[PlmnEntry, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= LTE_MAX_PLMN_ENTRIES:
        raise _fail(lineno, f"plmns must be a list of 1..{LTE_MAX_PLMN_ENTRIES} entries, got {raw!r}")
    entries: list[PlmnEntry] = []
    for k, e in enumerate(raw):
        if not isinstance(e, dict):
            raise _fail(lineno, f"plmns[{k}] is not an object")
        mcc = _get(e, "mcc", lineno)
        mnc = _get(e, "mnc", lineno)
        mcc_present = _bool(e, "mcc_present", lineno)
        if not (isinstance(mcc, str) and len(mcc) == LTE_MCC_DIGIT_COUNT and mcc.isascii() and mcc.isdigit()):
            raise _fail(lineno, f"plmns[{k}].mcc {mcc!r} is not {LTE_MCC_DIGIT_COUNT} decimal digits")
        if not (isinstance(mnc, str) and len(mnc) in LTE_MNC_DIGIT_COUNTS and mnc.isascii() and mnc.isdigit()):
            raise _fail(lineno, f"plmns[{k}].mnc {mnc!r} is not {list(LTE_MNC_DIGIT_COUNTS)} decimal digits")
        if k == 0 and not mcc_present:
            raise _fail(lineno, "the first PLMN entry must carry its own MCC (TS 36.331 PLMN-IdentityList)")
        entries.append(
            PlmnEntry(
                mcc=mcc,
                mnc=mnc,
                mcc_present=mcc_present,
                reserved_for_operator=_str_in(e, "reserved_for_operator", lineno, LTE_CELL_RESERVED_FOR_OPERATOR_VALUES),
            )
        )
    return tuple(entries)


def _parse_sib1(d: Mapping[str, Any], lineno: int) -> Sib1Message:
    tdd_raw = _get(d, "tdd_cfg", lineno)
    tdd: TddCfg | None = None
    if tdd_raw is not None:
        if not isinstance(tdd_raw, dict):
            raise _fail(lineno, "tdd_cfg must be null or an object")
        tdd = TddCfg(
            sf_assignment=_int(tdd_raw, "sf_assignment", lineno, lo=0, hi=LTE_TDD_SUBFRAME_ASSIGNMENT_COUNT - 1),
            special_sf_patterns=_int(
                tdd_raw, "special_sf_patterns", lineno, lo=0, hi=LTE_TDD_SPECIAL_SUBFRAME_PATTERN_COUNT - 1
            ),
        )
    return Sib1Message(
        occasion_index=_int(d, "occasion_index", lineno, lo=1),
        sfn=_int(d, "sfn", lineno, lo=0, hi=LTE_SFN_MODULUS - 1),
        rv=_int(d, "rv", lineno, lo=0),
        plmns=_parse_plmns(_get(d, "plmns", lineno), lineno),
        tac=_int(d, "tac", lineno, lo=0, hi=(1 << LTE_TAC_BITS) - 1),
        cell_identity=_int(d, "cell_identity", lineno, lo=0, hi=(1 << CELL_IDENTITY_BITS) - 1),
        cell_barred=_str_in(d, "cell_barred", lineno, LTE_CELL_BARRED_VALUES),
        intra_freq_reselection=_str_in(d, "intra_freq_reselection", lineno, LTE_INTRA_FREQ_RESELECTION_VALUES),
        freq_band_indicator=_int(
            d, "freq_band_indicator", lineno, lo=LTE_FREQ_BAND_INDICATOR_MIN, hi=LTE_FREQ_BAND_INDICATOR_MAX
        ),
        tdd_cfg=tdd,
        payload_hex=_hex_payload(d, "payload_hex", lineno),
    )


def _parse_summary(d: Mapping[str, Any], lineno: int, start: ToolStart) -> ToolSummary:
    exit_reason = _get(d, "exit_reason", lineno)
    if exit_reason in FATAL_EXIT_REASONS:
        raise Sib1ToolReportedFailure(exit_reason, d.get("detail"))
    if exit_reason not in PROCESSED_EXIT_REASONS:
        raise _fail(lineno, f"unknown exit_reason {exit_reason!r}")
    schema = _int(d, "schema", lineno)
    if schema != SCHEMA_VERSION:
        raise _fail(lineno, f"summary schema {schema} is not {SCHEMA_VERSION}")

    by_code_raw = _get(d, "mib_rejected_by_code", lineno)
    if not isinstance(by_code_raw, dict) or set(by_code_raw) != set(TOOL_VIOLATION_CODES):
        raise _fail(lineno, f"mib_rejected_by_code must have exactly the keys {list(TOOL_VIOLATION_CODES)}")
    by_code = {k: _int(by_code_raw, k, lineno, lo=0) for k in TOOL_VIOLATION_CODES}

    first_raw = _get(d, "mib", lineno)
    first: FirstMib | None = None
    if first_raw is not None:
        if not isinstance(first_raw, dict):
            raise _fail(lineno, "mib must be null or an object")
        first = FirstMib(
            sfn=_int(first_raw, "sfn", lineno, lo=0, hi=LTE_SFN_MODULUS - 1),
            prb=_int(first_raw, "prb", lineno),
            ports=_int(first_raw, "ports", lineno),
            phich_length=_str_in(first_raw, "phich_length", lineno, LTE_MIB_PHICH_DURATIONS),
            phich_resources=_str_in(first_raw, "phich_resources", lineno, LTE_MIB_PHICH_RESOURCES),
            cfo_hz=_opt_float(first_raw, "cfo_hz", lineno),
            snr_db=_opt_float(first_raw, "snr_db", lineno),
        )
        if first.prb not in LTE_MIB_DL_BANDWIDTH_PRB or first.prb != start.prb:
            raise _fail(lineno, f"first accepted MIB prb {first.prb} is out of domain or not the file's {start.prb}")
        if first.ports not in LTE_PBCH_ANTENNA_PORT_COUNTS:
            raise _fail(lineno, f"first accepted MIB ports {first.ports} out of domain")

    payloads_raw = _get(d, "sib1_payloads", lineno)
    if not isinstance(payloads_raw, list):
        raise _fail(lineno, "sib1_payloads must be a list")
    payloads = tuple(
        PayloadStat(
            payload_hex=_hex_payload(p, "payload_hex", lineno),
            count=_int(p, "count", lineno, lo=1),
            first_sfn=_int(p, "first_sfn", lineno, lo=0, hi=LTE_SFN_MODULUS - 1),
        )
        for p in payloads_raw
    )

    first_sf0 = _opt_int(d, "first_sf0_start_sample", lineno, lo=0)
    windows_attempted = _absent_nonneg_int(d, "sib1_windows_attempted", lineno)
    windows_crc_pass = _absent_nonneg_int(d, "sib1_windows_crc_pass", lineno)
    if windows_attempted is not None and windows_crc_pass is not None and windows_crc_pass > windows_attempted:
        raise _fail(
            lineno,
            f"sib1_windows_crc_pass {windows_crc_pass} exceeds sib1_windows_attempted {windows_attempted}",
        )
    summary = ToolSummary(
        schema=schema,
        pci=_int(d, "pci", lineno),
        prb=_int(d, "prb", lineno),
        rate_hz=_float(d, "rate_hz", lineno),
        frame_type=_str_in(d, "frame_type", lineno, ("fdd", "tdd")),
        exit_reason=exit_reason,
        subframes_read=_int(d, "subframes_read", lineno, lo=0),
        aligned_subframes=_int(d, "aligned_subframes", lineno, lo=0),
        sync_losses=_int(d, "sync_losses", lineno, lo=0),
        mib_attempts=_int(d, "mib_attempts", lineno, lo=0),
        mib_crc_pass=_int(d, "mib_crc_pass", lineno, lo=0),
        mib_accepted=_int(d, "mib_accepted", lineno, lo=0),
        mib_rejected=_int(d, "mib_rejected", lineno, lo=0),
        mib_rejected_by_code=by_code,
        mib_sfn_agreements=_int(d, "mib_sfn_agreements", lineno, lo=0),
        mib_confirmed=_bool(d, "mib_confirmed", lineno),
        mib=first,
        mib_events_suppressed=_int(d, "mib_events_suppressed", lineno, lo=0),
        mib_rejected_events_suppressed=_int(d, "mib_rejected_events_suppressed", lineno, lo=0),
        sib1_attempts=_int(d, "sib1_attempts", lineno, lo=0),
        sib1_attempt_events_suppressed=_int(d, "sib1_attempt_events_suppressed", lineno, lo=0),
        dci_found=_int(d, "dci_found", lineno, lo=0),
        pdsch_crc_pass=_int(d, "pdsch_crc_pass", lineno, lo=0),
        sib1_unpacked=_int(d, "sib1_unpacked", lineno, lo=0),
        other_bcch=_int(d, "other_bcch", lineno, lo=0),
        unpack_fail=_int(d, "unpack_fail", lineno, lo=0),
        distinct_sib1_payloads=_int(d, "distinct_sib1_payloads", lineno, lo=0),
        sib1_payloads=payloads,
        sib1_payloads_dropped=_int(d, "sib1_payloads_dropped", lineno, lo=0),
        first_sf0_start_sample=first_sf0,
        elapsed_s=_float(d, "elapsed_s", lineno),
        peak_rss_kb=_int(d, "peak_rss_kb", lineno, lo=0),
        sib1_windows_attempted=windows_attempted,
        sib1_windows_crc_pass=windows_crc_pass,
        sync_locks_rejected=_absent_nonneg_int(d, "sync_locks_rejected", lineno),
    )
    if (summary.pci, summary.prb, summary.frame_type) != (start.pci, start.prb, start.frame_type):
        raise _fail(lineno, "summary pci/prb/frame_type disagree with the start event")
    return summary


def _check_consistency(
    start: ToolStart,
    s: ToolSummary,
    mibs: Sequence[AcceptedMib],
    rejected: Sequence[RejectedMib],
    attempts: Sequence[Sib1Attempt],
    sib1s: Sequence[Sib1Message],
) -> None:
    """The summary's counts must equal what the event lines show (loud on skew or truncation)."""

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise Sib1ToolParseError(f"summary inconsistent with events: {msg}")

    need(s.mib_crc_pass == s.mib_accepted + s.mib_rejected, "mib_crc_pass != accepted + rejected")
    need(s.mib_accepted == len(mibs) + s.mib_events_suppressed, "mib_accepted != mib events + suppressed")
    need(
        s.mib_rejected == len(rejected) + s.mib_rejected_events_suppressed,
        "mib_rejected != mib_rejected events + suppressed",
    )
    need(sum(s.mib_rejected_by_code.values()) >= s.mib_rejected, "fewer violation codes than rejected MIBs")
    need(s.mib_confirmed == (s.mib_sfn_agreements > 0), "mib_confirmed != (mib_sfn_agreements > 0)")
    need(s.mib_sfn_agreements <= max(s.mib_accepted - 1, 0), "more SFN agreements than accepted MIBs can give")
    need((s.mib is not None) == (s.mib_accepted > 0), "first-MIB block present iff a MIB was accepted")
    if mibs and s.mib is not None:
        m0 = mibs[0]
        need(
            (m0.sfn, m0.prb, m0.ports, m0.phich_length, m0.phich_resources)
            == (s.mib.sfn, s.mib.prb, s.mib.ports, s.mib.phich_length, s.mib.phich_resources),
            "first mib event differs from the summary's first-MIB block",
        )
    for m in mibs:
        need(m.prb == start.prb, f"accepted MIB prb {m.prb} != file prb {start.prb}")
        if s.mib is not None:
            need(
                (m.ports, m.phich_length, m.phich_resources) == (s.mib.ports, s.mib.phich_length, s.mib.phich_resources),
                "accepted MIBs disagree on ports/PHICH (the tool should have rejected one)",
            )
    need(
        s.sib1_attempts == len(attempts) + s.sib1_attempt_events_suppressed,
        "sib1_attempts != sib1_attempt events + suppressed",
    )
    need(s.dci_found <= s.sib1_attempts, "dci_found > sib1_attempts")
    need(s.pdsch_crc_pass <= s.dci_found, "pdsch_crc_pass > dci_found")
    need(
        s.pdsch_crc_pass == s.sib1_unpacked + s.other_bcch + s.unpack_fail,
        "pdsch_crc_pass != sib1_unpacked + other_bcch + unpack_fail",
    )
    need(s.distinct_sib1_payloads == len(s.sib1_payloads), "distinct_sib1_payloads != len(sib1_payloads)")
    need(
        sum(p.count for p in s.sib1_payloads) + s.sib1_payloads_dropped == s.sib1_unpacked,
        "payload counts + dropped != sib1_unpacked",
    )
    need(
        [m.payload_hex for m in sib1s] == [p.payload_hex for p in s.sib1_payloads],
        "sib1 events are not exactly the summary's distinct payloads in first-seen order",
    )
    if s.sib1_unpacked:
        need(s.mib_accepted > 0, "a SIB1 was decoded with no accepted MIB")
    need(len({a.index for a in attempts}) == len(attempts), "duplicate sib1_attempt index")


# ---------------------------------------------------------------------------
# Public parser
# ---------------------------------------------------------------------------


def _no_constant(name: str) -> Any:
    raise ValueError(f"non-JSON constant {name}")


def parse_jsonl(text: str) -> Sib1ToolRun:
    """Parse one tool invocation's stdout. Pure; raises `Sib1ToolParseError` on anything wrong.

    Raises `Sib1ToolReportedFailure` if the tool's own summary says it could not
    start (bad arguments, I/O or initialisation error).
    """
    start: ToolStart | None = None
    summary: ToolSummary | None = None
    mibs: list[AcceptedMib] = []
    rejected: list[RejectedMib] = []
    attempts: list[Sib1Attempt] = []
    sib1s: list[Sib1Message] = []
    warmup_done = False

    lineno = 0
    for raw in text.splitlines():
        lineno += 1
        if not raw.strip():
            continue
        try:
            d = json.loads(raw, parse_constant=_no_constant)
        except ValueError as exc:
            raise _fail(lineno, f"not valid JSON ({exc})") from None
        if not isinstance(d, dict) or not isinstance(d.get("event"), str):
            raise _fail(lineno, "every line must be a JSON object with an 'event' string")
        event = d["event"]
        if summary is not None or warmup_done:
            raise _fail(lineno, f"{event!r} event after the summary")
        if event == "start":
            if start is not None:
                raise _fail(lineno, "second start event")
            start = _parse_start(d, lineno)
            continue
        if start is None:
            raise _fail(lineno, f"{event!r} event before the start event")
        if event == "mib":
            mibs.append(_parse_mib(d, lineno))
        elif event == "mib_rejected":
            rejected.append(_parse_mib_rejected(d, lineno, start))
        elif event == "sib1_attempt":
            attempts.append(_parse_attempt(d, lineno))
        elif event == "sib1":
            sib1s.append(_parse_sib1(d, lineno))
        elif event == "summary":
            if start.warmup:
                if d.get("exit_reason") != WARMUP_EXIT_REASON:
                    if d.get("exit_reason") in FATAL_EXIT_REASONS:
                        raise Sib1ToolReportedFailure(d["exit_reason"], d.get("detail"))
                    raise _fail(lineno, f"warm-up summary exit_reason {d.get('exit_reason')!r}")
                warmup_done = True
            else:
                summary = _parse_summary(d, lineno, start)
        else:
            raise _fail(lineno, f"unknown event {event!r}")

    if start is None:
        raise Sib1ToolParseError("empty output: no start event")
    if start.warmup:
        if not warmup_done:
            raise Sib1ToolParseError("truncated warm-up output: no summary")
        return Sib1ToolRun(start, (), (), (), (), None)
    if summary is None:
        raise Sib1ToolParseError("truncated output: no summary event")
    _check_consistency(start, summary, mibs, rejected, attempts, sib1s)
    return Sib1ToolRun(
        start=start,
        mibs=tuple(mibs),
        rejected_mibs=tuple(rejected),
        attempts=tuple(attempts),
        sib1s=tuple(sib1s),
        summary=summary,
    )


# ---------------------------------------------------------------------------
# CellReport field mapping (pure; no plugin is built here -- M21.2)
# ---------------------------------------------------------------------------


def _thin_decoder_block(run: Sib1ToolRun, *, sib1_conflict: list[dict[str, Any]] | None) -> dict[str, Any]:
    s = run.summary
    assert s is not None
    block: dict[str, Any] = {
        "tool": TOOL_NAME,
        "schema": s.schema,
        "pci_hypothesis": run.start.pci,
        "prb_hint": run.start.prb,
        "frame_type": run.start.frame_type,
        "cfo_hint_hz": run.start.cfo_hint_hz,
        "exit_reason": s.exit_reason,
        "sync_losses": s.sync_losses,
        "mib": {
            "attempts": s.mib_attempts,
            "crc_pass": s.mib_crc_pass,
            "accepted": s.mib_accepted,
            "rejected": s.mib_rejected,
            "rejected_by_code": dict(s.mib_rejected_by_code),
            "sfn_agreements": s.mib_sfn_agreements,
            "confirmed": s.mib_confirmed,
        },
        # `rejected_mibs` itself is top-level `extra["rejected_mibs"]` since M21.2
        # (parallel to D48's `extra["rejected_found_cells"]`); only the count of
        # events the tool suppressed stays here.
        "rejected_mibs_suppressed": s.mib_rejected_events_suppressed,
        "sib1": {
            "attempts": s.sib1_attempts,
            "dci_found": s.dci_found,
            "crc_pass": s.pdsch_crc_pass,
            "unpacked": s.sib1_unpacked,
            "other_bcch": s.other_bcch,
            "unpack_fail": s.unpack_fail,
            "payloads": [
                {"payload_hex": p.payload_hex, "count": p.count, "first_sfn": p.first_sfn} for p in s.sib1_payloads
            ],
            "payloads_dropped": s.sib1_payloads_dropped,
        },
        "sib1_conflict": sib1_conflict,
        "elapsed_s": s.elapsed_s,
        "peak_rss_kb": s.peak_rss_kb,
    }
    # M21.3: record the tool options and their counters only when the tool reported them,
    # so a run without the options produces the same block as before.
    options: dict[str, Any] = {}
    if run.start.harq_combine is not None:
        options["harq_combine"] = run.start.harq_combine
    if run.start.min_sss_ratio is not None:
        options["min_sss_ratio"] = run.start.min_sss_ratio
    for key, value in (
        ("sib1_windows_attempted", s.sib1_windows_attempted),
        ("sib1_windows_crc_pass", s.sib1_windows_crc_pass),
        ("sync_locks_rejected", s.sync_locks_rejected),
    ):
        if value is not None:
            options[key] = value
    if options:
        block["options"] = options
    return block


def report_fields(run: Sib1ToolRun) -> dict[str, Any]:
    """The `CellReport` fields one parsed per-PCI run would populate.

    One call = one (carrier, PCI) hypothesis; the caller builds one report per
    hypothesis that yields something (CLAUDE.md rule 11: no choosing between
    PCIs). Returned keys: `technology`, `pci`, `bandwidth_hz`, `cell_id`,
    `plmn`, `tac_lac`, `confidence` and `extra`; every other `CellReport` field
    (centre frequency, source, decoder, timestamp, ARFCN, band) belongs to the
    caller.

    * **decoded** -- a gated MIB *and* a CRC-24-passing, unpacked SIB1, and
      every SIB1 payload seen agrees on PLMN list, TAC and cell identity.
    * **partial** -- the MIB is established but no usable SIB1 identity:
      either no SIB1 passed its CRC, or distinct SIB1 payloads *disagreed* on
      identity (reported in `extra["thin_decoder"]["sib1_conflict"]`, never
      reconciled: rule 8). "Established" means an SFN-consistent agreement
      between two independent MIB decodes (`mib_confirmed`), or a SIB1 that
      passed CRC-24 (which needs a MIB behind it).
    * **unverified** -- anything else. No cell field is populated, including
      `pci`: the PCI was a hypothesis, not a finding (D48 does the same for an
      all-rejected srsue run). The diagnostics still say what was seen.

    `extra["rejected_mibs"]` (top level, also for `unverified`) lists this run's
    rejected CRC passes, each tagged with its `pci_hypothesis`.

    `plmn` is the first entry of the SIB1's PLMN list (`extra["plmn_list"]`
    carries all of them); `cell_id` is the 7-hex-digit 28-bit cellIdentity.
    `cp` is never reported: the tool assumes normal CP and does not detect it.
    """
    s = run.summary
    if s is None:
        raise ValueError("a warm-up run carries no decode result")

    identities = {m.identity() for m in run.sib1s}
    conflict: list[dict[str, Any]] | None = None
    if len(identities) > 1:
        conflict = [
            {
                "payload_hex": m.payload_hex,
                "plmns": [{"mcc": p.mcc, "mnc": p.mnc} for p in m.plmns],
                "tac": m.tac,
                "cell_id": m.cell_id_hex,
            }
            for m in run.sib1s
        ]
    thin = _thin_decoder_block(run, sib1_conflict=conflict)
    # D48's analogue: false/foreign CRC passes, never a source of any cell field.
    rejected_mibs = [r.as_diagnostic(run.start.pci) for r in run.rejected_mibs]

    have_mib = s.mib is not None and (s.mib_confirmed or bool(run.sib1s))
    if not have_mib:
        return {
            "technology": "lte",
            "pci": None,
            "bandwidth_hz": None,
            "cell_id": None,
            "plmn": None,
            "tac_lac": None,
            "confidence": CONFIDENCE_UNVERIFIED,
            "extra": {"thin_decoder": thin, "rejected_mibs": rejected_mibs},
        }

    mib = s.mib
    assert mib is not None
    extra: dict[str, Any] = {
        "n_id_1": run.start.pci // _N_ID_2_COUNT,
        "n_id_2": run.start.pci % _N_ID_2_COUNT,
        "n_ports": mib.ports,
        "sfn": mib.sfn,
        "phich_length": mib.phich_length,
        "phich_resources": mib.phich_resources,
        "dl_prb": mib.prb,
        "cfo_hz": mib.cfo_hz,
        "thin_decoder": thin,
        "rejected_mibs": rejected_mibs,
    }
    fields: dict[str, Any] = {
        "technology": "lte",
        "pci": run.start.pci,
        "bandwidth_hz": bandwidth_for_prb(mib.prb),
        "cell_id": None,
        "plmn": None,
        "tac_lac": None,
        "confidence": CONFIDENCE_PARTIAL,
        "extra": extra,
    }
    if run.sib1s and conflict is None:
        sib1 = run.sib1s[0]  # first-seen payload; every payload agrees on identity (checked above)
        fields.update(
            cell_id=sib1.cell_id_hex,
            plmn=Plmn(mcc=sib1.plmns[0].mcc, mnc=sib1.plmns[0].mnc),
            tac_lac=sib1.tac,
            confidence=CONFIDENCE_DECODED,
        )
        extra.update(
            enb_id=sib1.enb_id,
            cell_sector_id=sib1.cell_sector_id,
            cell_barred=sib1.cell_barred == "barred",
            intra_freq_reselection=sib1.intra_freq_reselection,
            freq_band_indicator=sib1.freq_band_indicator,
            plmn_list=[
                {"mcc": p.mcc, "mnc": p.mnc, "reserved_for_operator": p.reserved_for_operator}
                for p in sib1.plmns
            ],
        )
        if sib1.tdd_cfg is not None:
            extra["tdd_config"] = {
                "sf_assignment": sib1.tdd_cfg.sf_assignment,
                "special_sf_patterns": sib1.tdd_cfg.special_sf_patterns,
            }
    return fields


# ---------------------------------------------------------------------------
# Runner: binary, private HOME, frozen FFTW wisdom
# ---------------------------------------------------------------------------


def binary_path() -> Path:
    override = os.environ.get(BINARY_ENV_VAR)
    return Path(override) if override else DEFAULT_BINARY_PATH


def state_dir() -> Path:
    override = os.environ.get(STATE_DIR_ENV_VAR)
    if override:
        return Path(override)
    if (_REPO_ROOT / "pyproject.toml").is_file():
        return DEFAULT_STATE_DIR
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "cellscan" / "lte_sib1_file" / "state"


def cpu_fingerprint() -> str:
    """Identify the CPU a wisdom file is valid for: model name + feature flags.

"""
    model = flags = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            key = key.strip()
            if key == "model name" and not model:
                model = value.strip()
            elif key in ("flags", "Features") and not flags:
                flags = " ".join(sorted(value.split()))
            if model and flags:
                break
    except OSError:
        pass
    blob = "|".join([platform.machine(), model, flags])
    return hashlib.sha256(blob.encode()).hexdigest()


#: `libfftw3f`'s own version string symbol (fftw3 `X(version)[]`, an array, not a pointer).
_FFTW_VERSION_SYMBOL = "fftwf_version"
FFTW_VERSION_UNKNOWN = "unknown"
_LDD_TIMEOUT_S = 10.0
_FFTW_LIB_NAME = "libfftw3f"


def _resolve_fftw_library(binary: Path) -> Path | None:
    """The `libfftw3f` shared object `binary` actually loads, from `ldd` output."""
    try:
        proc = subprocess.run(
            ["ldd", str(binary)], capture_output=True, text=True, timeout=_LDD_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in proc.stdout.splitlines():
        name, sep, rest = line.strip().partition("=>")
        if sep and name.strip().startswith(_FFTW_LIB_NAME):
            target = rest.strip().split(" (")[0].strip()
            if target and target != "not found":
                return Path(os.path.realpath(target))
    return None


def _read_fftw_version_string(lib_path: Path) -> str | None:
    """`fftwf_version` from the library itself (stdlib `ctypes`), or None.

    The symbol is a `const char[]`, so it is read as a character array's
    address, not as a `c_char_p` (which would dereference the string bytes as a
    pointer and crash).
    """
    import ctypes

    try:
        lib = ctypes.CDLL(str(lib_path))
        first = ctypes.c_char.in_dll(lib, _FFTW_VERSION_SYMBOL)
        text = ctypes.string_at(ctypes.addressof(first)).decode("ascii", "replace").strip()
    except (OSError, ValueError, AttributeError):
        return None
    return text or None


_fftw_version_cache: dict[tuple[str, int], str] = {}


def fftw_version(binary: Path) -> str:
    """Identify the FFTW build `binary` runs against, for the frozen-wisdom key.

"""
    try:
        key = (str(binary), binary.stat().st_mtime_ns)
    except OSError:
        key = (str(binary), -1)
    cached = _fftw_version_cache.get(key)
    if cached is not None:
        return cached
    lib = _resolve_fftw_library(binary)
    if lib is None:
        logger.warning(
            "could not resolve the libfftw3f that %s loads (ldd); the frozen-wisdom key "
            "will not notice an FFTW upgrade", binary,
        )
        value = FFTW_VERSION_UNKNOWN
    else:
        version = _read_fftw_version_string(lib)
        if version is not None:
            value = version
        else:
            try:
                st = lib.stat()
                value = f"{lib}|{st.st_size}|{st.st_mtime_ns}"
            except OSError:
                logger.warning("could not read %s or stat %s", _FFTW_VERSION_SYMBOL, lib)
                value = FFTW_VERSION_UNKNOWN
    _fftw_version_cache[key] = value
    return value


def _run_tool_process(
    cmd: Sequence[str], home: Path, timeout_s: float
) -> tuple[subprocess.CompletedProcess[str] | None, bool, float]:
    env = dict(os.environ)
    env["HOME"] = str(home)
    timeout_s = scaled(timeout_s)  # M35 phase 2 (D85): CELLSCAN_TIMEOUT_SCALE
    logger.debug("running %s (HOME=%s, timeout %.0fs)", " ".join(cmd), home, timeout_s)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            list(cmd), capture_output=True, text=True, timeout=timeout_s, check=False, env=env
        )
        return proc, False, time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return None, True, time.monotonic() - t0


def ensure_frozen_wisdom(
    *, binary: Path | None = None, state: Path | None = None, timeout_s: float = WARMUP_TIMEOUT_S
) -> Path:
    """Return the frozen wisdom file, creating it on first use (or after a CPU or FFTW-version change).

    See the module docstring. Raises `Sib1ToolError` if a warm-up process fails.
    """
    binary = binary or binary_path()
    state = state or state_dir()
    if not binary.is_file():
        raise Sib1ToolUnavailable(f"{binary} not built -- run scripts/build_lte_sib1_file.sh")
    state.mkdir(parents=True, exist_ok=True)
    frozen = state / _FROZEN_NAME
    meta_path = state / _META_NAME
    fingerprint = cpu_fingerprint()
    fftw = fftw_version(binary)

    def valid() -> bool:
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return False
        return (
            frozen.is_file()
            and meta.get("cpu_fingerprint") == fingerprint
            and meta.get("fftw_version") == fftw  # absent in a pre-M21.2 meta file -> invalid
        )

    if valid():
        return frozen
    with _exclusive_file_lock(state / _LOCK_NAME):
        if valid():
            return frozen
        logger.info("building frozen FFTW wisdom for %s under %s", TOOL_NAME, state)
        with tempfile.TemporaryDirectory(dir=state, prefix="warmup_") as tmp:
            home = Path(tmp)
            sizes: list[int] = []
            for _pass in range(2):  # the second pass proves the plan set is complete
                for prb in sorted(LTE_PRB_TO_SAMPLE_RATE_HZ):
                    cmd = [str(binary), "--warmup", "--prb", str(prb)]
                    proc, timed_out, _ = _run_tool_process(cmd, home, timeout_s)
                    if timed_out or proc is None or proc.returncode != 0:
                        raise Sib1ToolError(
                            f"warm-up for {prb} PRB failed: "
                            f"{'timeout' if timed_out else f'rc={proc.returncode if proc else None}'} "
                            f"{(proc.stderr if proc else '')[-STDERR_TAIL_CHARS:]}"
                        )
                    try:
                        parse_jsonl(proc.stdout)
                    except Sib1ToolError as exc:
                        raise Sib1ToolError(f"warm-up for {prb} PRB gave unusable output: {exc}") from exc
                sizes.append((home / WISDOM_FILE_NAME).stat().st_size)
            wisdom = home / WISDOM_FILE_NAME
            staged = state / (_FROZEN_NAME + ".tmp")
            shutil.copyfile(wisdom, staged)
            os.replace(staged, frozen)  # atomic: a reader never sees a half-written file
        meta_path.write_text(
            json.dumps(
                {
                    "cpu_fingerprint": fingerprint,
                    "fftw_version": fftw,
                    "created_unix": int(time.time()),
                    "size_bytes": frozen.stat().st_size,
                    "size_after_pass": sizes,
                    "stable": len(set(sizes)) == 1,
                    "prb_set": sorted(LTE_PRB_TO_SAMPLE_RATE_HZ),
                },
                indent=1,
            )
        )
        if len(set(sizes)) != 1:
            logger.warning("frozen wisdom grew on the second warm-up pass (%s); plan set may be incomplete", sizes)
    return frozen


@dataclass
class Sib1ToolResult:
    """What one tool invocation produced, or why it did not.

    `run` is the parsed output; `error` is set (and `run` is None) when the tool
    timed out, exited non-zero, reported a fatal summary, or printed something
    the parser rejects. Nothing is silently retried (CLAUDE.md rule 8).
    """

    pci: int
    command: tuple[str, ...]
    returncode: int | None
    timed_out: bool
    elapsed_s: float
    stderr_tail: str
    run: Sib1ToolRun | None
    error: str | None
    wisdom_extended: bool | None = None
    stdout: str = field(default="", repr=False)


def run_sib1_tool(
    iq_path: Path,
    *,
    sample_rate_hz: float,
    pci: int,
    prb: int,
    frame_type: str = "fdd",
    cfo_hz: float | None = None,
    max_frames: int | None = None,
    harq_combine: bool = False,
    min_sss_ratio: float | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: Path | None = None,
    state: Path | None = None,
) -> Sib1ToolResult:
    """Decode one (file, PCI) hypothesis with `tools/lte_sib1_file`.

    `iq_path` is a cf32 file the caller has already gated (CLAUDE.md rule 3).
    Raises `ValueError` for arguments that cannot be a valid invocation (PCI or
    PRB out of domain, rate not the standard rate for `prb`) and
    `Sib1ToolUnavailable` if the binary is not built; every tool-side failure is
    returned in the result instead.
    """
    if pci not in range(LTE_PCI_COUNT):
        raise ValueError(f"{VIOLATION_PCI_OUT_OF_RANGE}: {pci!r}")
    if prb not in LTE_PRB_TO_SAMPLE_RATE_HZ:
        raise ValueError(f"{prb!r} PRB is not one of {sorted(LTE_PRB_TO_SAMPLE_RATE_HZ)}")
    if abs(sample_rate_hz - LTE_PRB_TO_SAMPLE_RATE_HZ[prb]) > 1.0:
        raise ValueError(
            f"{sample_rate_hz!r} Hz is not the standard rate for {prb} PRB "
            f"({LTE_PRB_TO_SAMPLE_RATE_HZ[prb]!r} Hz); resample upstream"
        )
    if frame_type not in ("fdd", "tdd"):
        raise ValueError(f"frame_type must be 'fdd' or 'tdd', got {frame_type!r}")
    if min_sss_ratio is not None and not (math.isfinite(min_sss_ratio) and min_sss_ratio >= 0):
        raise ValueError(f"min_sss_ratio must be a finite non-negative number, got {min_sss_ratio!r}")
    binary = binary or binary_path()
    state = state or state_dir()
    frozen = ensure_frozen_wisdom(binary=binary, state=state)
    frozen_size = frozen.stat().st_size

    cmd = [
        str(binary),
        "--input", str(iq_path),
        "--rate", f"{sample_rate_hz:.0f}",
        "--pci", str(pci),
        "--prb", str(prb),
        "--frame-type", frame_type,
    ]
    if cfo_hz is not None:
        cmd += ["--cfo-hz", repr(float(cfo_hz))]
    if max_frames is not None:
        cmd += ["--max-frames", str(int(max_frames))]
    if harq_combine:
        cmd += ["--harq-combine"]
    if min_sss_ratio is not None and min_sss_ratio > 0:
        cmd += ["--min-sss-ratio", repr(float(min_sss_ratio))]

    run_home_root = state / _RUN_HOME_DIR
    run_home_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run_home_root, prefix="home_") as tmp:
        home = Path(tmp)
        shutil.copyfile(frozen, home / WISDOM_FILE_NAME)  # restore the frozen copy before every run
        proc, timed_out, elapsed = _run_tool_process(cmd, home, timeout_s)
        try:
            extended: bool | None = (home / WISDOM_FILE_NAME).stat().st_size != frozen_size
        except OSError:
            extended = None  # a killed process may not have exported; nothing to compare

    base = dict(pci=pci, command=tuple(cmd), elapsed_s=elapsed, wisdom_extended=extended)
    if timed_out or proc is None:
        return Sib1ToolResult(
            **base, returncode=None, timed_out=True, stderr_tail="", run=None,
            error=f"timeout after {timeout_s:.0f} s",
        )
    tail = proc.stderr[-STDERR_TAIL_CHARS:]
    try:
        parsed = parse_jsonl(proc.stdout)
    except Sib1ToolError as exc:
        return Sib1ToolResult(
            **base, returncode=proc.returncode, timed_out=False, stderr_tail=tail, run=None,
            error=str(exc), stdout=proc.stdout,
        )
    if proc.returncode != 0:
        return Sib1ToolResult(
            **base, returncode=proc.returncode, timed_out=False, stderr_tail=tail, run=None,
            error=f"exit status {proc.returncode} with a complete summary", stdout=proc.stdout,
        )
    return Sib1ToolResult(
        **base, returncode=0, timed_out=False, stderr_tail=tail, run=parsed, error=None, stdout=proc.stdout
    )


def run_sib1_tool_for_pcis(
    iq_path: Path, pcis: Sequence[int], **kwargs: Any
) -> list[Sib1ToolResult]:
    """One independent tool process per PCI hypothesis, in the order given.

    Each PCI is its own result (CLAUDE.md rule 11); process isolation also means
    no library state leaks from one hypothesis into the next.
    """
    if len(set(pcis)) != len(pcis):
        raise ValueError(f"duplicate PCIs in {list(pcis)!r}")
    return [run_sib1_tool(iq_path, pci=pci, **kwargs) for pci in pcis]
