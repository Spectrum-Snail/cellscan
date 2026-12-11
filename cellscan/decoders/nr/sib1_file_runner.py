# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runner, parser and CORESET#0 argument mapping for `tools/nr_sib1_file`
(M14, operator authorisation 2026-10-11, docs/ARCHITECTURE.md D83).

`tools/nr_sib1_file` locks one SS/PBCH block on srsRAN_4G's own PHY, blind-
searches the Type0-PDCCH CORESET#0 for a DCI 1_0 with SI-RNTI, and decodes the
PDSCH it schedules. Its job ends at "CRC-passing DL-SCH transport block bytes,
as hex". This module is the Python half, in the shape of
`cellscan/decoders/lte/sib1_tool.py` and `native_windows.py`:

* **a pure parser** (`parse_sib1_file_jsonl`) from the tool's JSON-lines text
  to frozen dataclasses. It is strict about `schema_version` and about
  structure (first event `start`, last event `summary`, known event names, a
  known `status`); a truncated or garbled stream raises
  `Sib1FileParseError` rather than being repaired (CLAUDE.md rule 8);
* **a subprocess runner** (`run_sib1_file`) with an explicit timeout, captured
  stdout/stderr and the full command line logged at DEBUG. A missing binary,
  a timeout, a non-zero exit or a malformed stream are *returned* as an
  `error_kind`, never raised, so a survey is never killed by this tool;
* **a small runner for `tools/nr_sib1_asn1`** (`run_sib1_asn1`), hex in, strict
  JSON out, with the same never-raise contract;
* **a pure mapping** (`coreset0_geometry`) from (MIB fields, SSB SCS) to the
  tool's explicit CORESET#0 arguments.

Nothing here decodes anything: no LDPC, no polar, no ASN.1.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cellscan.model.nr_constants import coreset0_30_30
from cellscan.runtime_paths import runtime_root

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.decoders.nr.sib1_file_runner")

_REPO_ROOT = runtime_root()
SIB1_FILE_BINARY_RELATIVE_PATH = Path("build/nr_sib1_file/nr_sib1_file")
SIB1_ASN1_BINARY_RELATIVE_PATH = Path("build/nr_sib1_asn1")
SIB1_FILE_BINARY_ENV = "CELLSCAN_NR_SIB1_BIN"
SIB1_ASN1_BINARY_ENV = "CELLSCAN_NR_SIB1_ASN1_BIN"

# tools/nr_sib1_file/README.md "Output (... schema_version 1)".
EXPECTED_SCHEMA_VERSION = 1

DEFAULT_TOOL_TIMEOUT_S = 120.0
DEFAULT_ASN1_TIMEOUT_S = 30.0

# tools/nr_sib1_file/README.md "`status`".
STATUS_DECODED = "decoded"
STATUS_DCI_ONLY = "dci_only"
STATUS_MIB_ONLY = "mib_only"
STATUS_NO_TYPE0_PDCCH = "no_type0_pdcch"
STATUS_NO_MIB = "no_mib"
STATUS_UNSUPPORTED_TABLE = "unsupported_coreset0_table"
STATUS_UNSUPPORTED_RATE = "unsupported_sample_rate"
STATUS_OUTSIDE_CAPTURE = "coreset_outside_capture"
STATUS_NO_SLOTS = "no_slots"
# Statuses the tool prints only under its diagnostic flags (--occasion-profile,
# --force-dci); the plugin never passes those flags, but the parser accepts them
# so a diagnostic run can be read.
STATUS_PROFILE = "profile"
STATUS_DECODED_COMBINED = "decoded_combined"
STATUS_COMBINED_UNCONFIRMED = "combined_unconfirmed"
STATUS_COMBINED_NONE = "combined_none"
TOOL_STATUSES = (
    STATUS_DECODED, STATUS_DCI_ONLY, STATUS_MIB_ONLY, STATUS_NO_TYPE0_PDCCH,
    STATUS_NO_MIB, STATUS_UNSUPPORTED_TABLE, STATUS_UNSUPPORTED_RATE,
    STATUS_OUTSIDE_CAPTURE, STATUS_NO_SLOTS,
    STATUS_PROFILE, STATUS_DECODED_COMBINED, STATUS_COMBINED_UNCONFIRMED, STATUS_COMBINED_NONE,
)

# Statuses that this module adds (the tool never prints them): the run did not
# produce a parseable stream.
ERROR_BINARY_MISSING = "binary_missing"
ERROR_TIMEOUT = "timeout"
ERROR_EXIT = "exit_nonzero"
ERROR_MALFORMED = "malformed_output"
ERROR_OS = "os_error"

_EVENTS = ("start", "mib", "coreset0", "dci", "tb", "summary", "timing_track")
# Summary keys that are not counters. Everything else in the summary (the
# original counters and the additive gating counters `pdcch_*`, `norm_corr_*`,
# `epre_dbfs_*`, `pdcch_corr_thr_effective`, ...) is kept in `counters`, so a
# new additive key never fails the parse.
_SUMMARY_NON_COUNTERS = ("event", "status", "detail", "elapsed_s")


class Sib1FileParseError(ValueError):
    """The tool's output is not a well-formed schema-1 stream."""


@dataclass(frozen=True)
class Sib1FileStart:
    raw: dict[str, Any]

    @property
    def first_symbol_assumed(self) -> int | None:
        return self.raw.get("first_symbol_assumed")

    @property
    def mux_pattern_assumed(self) -> int | None:
        return self.raw.get("mux_pattern_assumed")


@dataclass(frozen=True)
class Sib1FileTimingTrack:
    """The optional `timing_track` event (`--timing-track`): the sample-clock
    slope fitted from the file's own SSB detections."""

    enabled: bool
    windows: int | None
    detections: int | None
    inliers: int | None
    slope_ppm: float | None
    residual_sigma_samples: float | None
    walk_samples_over_file: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "windows": self.windows, "detections": self.detections,
            "inliers": self.inliers, "slope_ppm": self.slope_ppm,
            "residual_sigma_samples": self.residual_sigma_samples,
            "walk_samples_over_file": self.walk_samples_over_file,
        }


@dataclass(frozen=True)
class Sib1FileMib:
    pci: int
    k_ssb: int
    coreset0_idx: int
    ss0_idx: int
    scs_common_khz: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class Sib1FileCoreset0:
    source: str
    n_rb: int
    n_symb: int
    offset_rb: int
    parity: int | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class Sib1FileDci:
    parity: int | None
    slot: int | None
    sfn: int | None
    sii: int | None
    tbs_bytes: int | None
    outcome: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class Sib1FileTb:
    index: int
    tbs_bytes: int
    occurrences: int
    first_sfn: int | None
    first_slot: int | None
    sii: int | None
    parity: int | None
    payload_hex: str


@dataclass(frozen=True)
class Sib1FileSummary:
    status: str
    detail: str
    counters: dict[str, Any]
    elapsed_s: float | None


@dataclass(frozen=True)
class Sib1FileRun:
    """One parsed `nr_sib1_file` stream. Every field is the tool's own."""

    start: Sib1FileStart
    mib: Sib1FileMib | None
    coreset0: tuple[Sib1FileCoreset0, ...]
    dcis: tuple[Sib1FileDci, ...]
    tbs: tuple[Sib1FileTb, ...]
    summary: Sib1FileSummary
    timing_track: Sib1FileTimingTrack | None = None
    ignored_events: tuple[str, ...] = ()
    """Names of optional events this parser does not model (diagnostic modes);
    ignored, not an error."""


def _num(rec: dict[str, Any], key: str) -> float | None:
    value = rec.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int(rec: dict[str, Any], key: str, lineno: int, *, optional: bool = False) -> int | None:
    value = rec.get(key)
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise Sib1FileParseError(f"line {lineno}: {rec.get('event')!r} field {key!r} is not an integer: {value!r}")
    return value


def parse_sib1_file_jsonl(text: str) -> Sib1FileRun:
    """The tool's stdout -> `Sib1FileRun`. Pure; raises `Sib1FileParseError`.

    Strict: the first event is `start` with `schema_version == 1`, the last is
    `summary` with a known `status`, every event name is known, and the
    summary's `distinct_tbs` equals the number of `tb` events (a version skew
    or a truncated stream is loud).
    """
    records: list[tuple[int, dict[str, Any]]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Sib1FileParseError(f"line {lineno} is not JSON: {exc}") from exc
        if not isinstance(rec, dict) or not isinstance(rec.get("event"), str):
            raise Sib1FileParseError(f"line {lineno} is not an event object")
        records.append((lineno, rec))
    if not records:
        raise Sib1FileParseError("empty output")

    first_no, first = records[0]
    if first["event"] != "start":
        raise Sib1FileParseError(f"line {first_no}: first event is {first['event']!r}, not 'start'")
    if first.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise Sib1FileParseError(
            f"schema_version {first.get('schema_version')!r}, this parser reads {EXPECTED_SCHEMA_VERSION}"
        )
    last_no, last = records[-1]
    if last["event"] != "summary":
        raise Sib1FileParseError("stream has no final 'summary' event (truncated?)")

    mib: Sib1FileMib | None = None
    coresets: list[Sib1FileCoreset0] = []
    dcis: list[Sib1FileDci] = []
    tbs: list[Sib1FileTb] = []
    timing_track: Sib1FileTimingTrack | None = None
    ignored: list[str] = []
    for lineno, rec in records[1:-1]:
        event = rec["event"]
        if event not in _EVENTS:
            # Optional events of the tool's diagnostic modes (profile,
            # force_summary, tb_combined, ...): not modelled, not an error.
            if event not in ignored:
                ignored.append(event)
            continue
        if event in ("start", "summary"):
            raise Sib1FileParseError(f"line {lineno}: {event!r} event in the middle of the stream")
        if event == "timing_track":
            enabled = rec.get("enabled")
            if not isinstance(enabled, bool):
                raise Sib1FileParseError(f"line {lineno}: 'timing_track' has no boolean 'enabled'")
            timing_track = Sib1FileTimingTrack(
                enabled=enabled, windows=_int(rec, "windows", lineno, optional=True),
                detections=_int(rec, "detections", lineno, optional=True),
                inliers=_int(rec, "inliers", lineno, optional=True), slope_ppm=_num(rec, "slope_ppm"),
                residual_sigma_samples=_num(rec, "residual_sigma_samples"),
                walk_samples_over_file=_num(rec, "walk_samples_over_file"),
            )
        elif event == "mib":
            if mib is not None:
                raise Sib1FileParseError(f"line {lineno}: second 'mib' event")
            mib = Sib1FileMib(
                pci=_int(rec, "pci", lineno), k_ssb=_int(rec, "k_ssb", lineno),
                coreset0_idx=_int(rec, "coreset0_idx", lineno), ss0_idx=_int(rec, "ss0_idx", lineno),
                scs_common_khz=_int(rec, "scs_common_khz", lineno), raw=rec,
            )
        elif event == "coreset0":
            coresets.append(Sib1FileCoreset0(
                source=str(rec.get("source")), n_rb=_int(rec, "n_rb", lineno),
                n_symb=_int(rec, "n_symb", lineno), offset_rb=_int(rec, "offset_rb", lineno),
                parity=_int(rec, "parity", lineno, optional=True), raw=rec,
            ))
        elif event == "dci":
            if not isinstance(rec.get("outcome"), str):
                raise Sib1FileParseError(f"line {lineno}: 'dci' has no outcome")
            dcis.append(Sib1FileDci(
                parity=_int(rec, "parity", lineno, optional=True), slot=_int(rec, "slot", lineno, optional=True),
                sfn=_int(rec, "sfn", lineno, optional=True), sii=_int(rec, "sii", lineno, optional=True),
                tbs_bytes=_int(rec, "tbs_bytes", lineno, optional=True), outcome=rec["outcome"], raw=rec,
            ))
        elif event == "tb":
            payload = rec.get("payload_hex")
            if (
                not isinstance(payload, str) or not payload or len(payload) % 2
                or any(c not in "0123456789abcdefABCDEF" for c in payload)
            ):
                raise Sib1FileParseError(f"line {lineno}: 'tb' payload_hex is not a non-empty even-length hex string")
            tbs.append(Sib1FileTb(
                index=_int(rec, "index", lineno), tbs_bytes=_int(rec, "tbs_bytes", lineno),
                occurrences=_int(rec, "occurrences", lineno),
                first_sfn=_int(rec, "first_sfn", lineno, optional=True),
                first_slot=_int(rec, "first_slot", lineno, optional=True),
                sii=_int(rec, "sii", lineno, optional=True),
                parity=_int(rec, "parity", lineno, optional=True), payload_hex=payload,
            ))

    status = last.get("status")
    if status not in TOOL_STATUSES:
        raise Sib1FileParseError(f"line {last_no}: unknown status {status!r}")
    counters = {k: v for k, v in last.items() if k not in _SUMMARY_NON_COUNTERS}
    if "distinct_tbs" in counters and counters["distinct_tbs"] != len(tbs):
        raise Sib1FileParseError(
            f"summary says {counters['distinct_tbs']} distinct TBs, the stream holds {len(tbs)}"
        )
    elapsed = last.get("elapsed_s")
    summary = Sib1FileSummary(
        status=status, detail=str(last.get("detail", "")), counters=counters,
        elapsed_s=float(elapsed) if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) else None,
    )
    return Sib1FileRun(
        start=Sib1FileStart(raw=first), mib=mib, coreset0=tuple(coresets),
        dcis=tuple(dcis), tbs=tuple(tbs), summary=summary,
        timing_track=timing_track, ignored_events=tuple(ignored),
    )


# ---------------------------------------------------------------------------
# CORESET#0 arguments


@dataclass(frozen=True)
class Coreset0Geometry:
    """What to hand the tool for CORESET#0.

    `usable` False means no attempt should be made (`reason` says why).
    `explicit` is (n_rb, n_symb, offset_rb) for {30,30} kHz, where srsRAN has
    no table; None means "pass nothing, the tool uses srsRAN's own Tables
    13-1..13-3" (`source` "srsran_tables").
    """

    usable: bool
    source: str | None
    explicit: tuple[int, int, int] | None
    reason: str | None
    table: str | None = None


def coreset0_geometry(
    ssb_scs_khz: int, common_scs_khz: int, coreset0_index: int,
) -> Coreset0Geometry:
    """(SSB SCS, MIB subCarrierSpacingCommon, controlResourceSetZero) -> the
    tool's CORESET#0 arguments. Pure.

    {30, 30}: srsRAN has no row, so Table 13-4 is looked up in
    `cellscan.model.nr_constants.coreset0_30_30` (operator-supplied text,
    docs/spec/TS38213_Table_13-4.txt) and passed explicitly; Table 13-4A
    (shared spectrum) is never used, because no in-scope band is a
    shared-spectrum band. {15,15}, {15,30}, {30,15}: nothing is passed and the
    tool uses srsRAN's own tables (a reserved row there comes back as the
    tool's `unsupported_coreset0_table`). A reserved/absent Table 13-4 row, or
    an SCS pair FR1 does not have, is "not usable" with the reason.
    """
    pair = (ssb_scs_khz, common_scs_khz)
    if pair == (30, 30):
        if not 0 <= coreset0_index <= 15:
            return Coreset0Geometry(False, None, None, f"controlResourceSetZero {coreset0_index} outside 0..15")
        row = coreset0_30_30(coreset0_index, shared_spectrum=False)
        if row is None:
            return Coreset0Geometry(
                False, "TS38213_Table_13-4", None,
                f"Table 13-4 row {coreset0_index} is reserved", table="13-4",
            )
        return Coreset0Geometry(
            True, "TS38213_Table_13-4", (row.n_rb, row.n_symb, row.offset_rb), None, table="13-4",
        )
    if pair in ((15, 15), (15, 30), (30, 15)):
        return Coreset0Geometry(True, "srsran_tables", None, None, table={
            (15, 15): "13-1", (15, 30): "13-2", (30, 15): "13-3",
        }[pair])
    return Coreset0Geometry(
        False, None, None, f"SSB {ssb_scs_khz} kHz / common {common_scs_khz} kHz is not an FR1 pair",
    )


# ---------------------------------------------------------------------------
# Subprocess runners


def default_sib1_file_binary() -> Path:
    return Path(os.environ.get(SIB1_FILE_BINARY_ENV, _REPO_ROOT / SIB1_FILE_BINARY_RELATIVE_PATH))


def default_sib1_asn1_binary() -> Path:
    return Path(os.environ.get(SIB1_ASN1_BINARY_ENV, _REPO_ROOT / SIB1_ASN1_BINARY_RELATIVE_PATH))


@dataclass(frozen=True)
class Sib1FileResult:
    """Outcome of one `run_sib1_file` call: either `run` or `error_kind`."""

    run: Sib1FileRun | None
    error_kind: str | None = None
    error: str | None = None
    command: tuple[str, ...] = field(default_factory=tuple)
    elapsed_s: float | None = None


def build_sib1_file_command(
    binary: Path, data_path: Path, *, sample_rate_hz: float, capture_centre_hz: float,
    ssb_freq_hz: float, ssb_scs_khz: int, pattern: str, duplex: str, pci: int | None,
    geometry: Coreset0Geometry | None, max_frames: int | None = None,
    extra_args: tuple[str, ...] = (),
) -> list[str]:
    """Argument list from `tools/nr_sib1_file/README.md` "CLI" only."""
    if ssb_scs_khz not in (15, 30):
        raise ValueError(f"ssb_scs_khz must be 15 or 30, got {ssb_scs_khz}")
    if pattern not in ("A", "B", "C"):
        raise ValueError(f"pattern must be A, B or C, got {pattern!r}")
    if duplex not in ("tdd", "fdd"):
        raise ValueError(f"duplex must be tdd or fdd, got {duplex!r}")
    command = [
        str(binary), "-i", str(data_path.resolve()), "-r", repr(float(sample_rate_hz)),
        "-f", repr(float(capture_centre_hz)), "-F", repr(float(ssb_freq_hz)),
        "-s", str(int(ssb_scs_khz)), "-p", pattern, "-d", duplex,
    ]
    if pci is not None:
        command += ["-I", str(int(pci))]
    if geometry is not None and geometry.explicit is not None:
        n_rb, n_symb, offset_rb = geometry.explicit
        command += [
            "--coreset0-nrb", str(n_rb), "--coreset0-nsymb", str(n_symb),
            "--coreset0-offset-rb", str(offset_rb),
        ]
    if max_frames is not None:
        command += ["--max-frames", str(int(max_frames))]
    command += list(extra_args)
    return command


def run_sib1_file(
    data_path: Path, *, sample_rate_hz: float, capture_centre_hz: float, ssb_freq_hz: float,
    ssb_scs_khz: int, pattern: str, duplex: str, pci: int | None = None,
    geometry: Coreset0Geometry | None = None, max_frames: int | None = None,
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S, binary: Path | None = None,
    extra_args: tuple[str, ...] = (),
) -> Sib1FileResult:
    """Run `nr_sib1_file` once. Never raises for a tool problem (module doc)."""
    binary_path = binary or default_sib1_file_binary()
    if not binary_path.is_file():
        return Sib1FileResult(
            None, ERROR_BINARY_MISSING,
            f"{binary_path} not found -- run scripts/build_nr_sib1_file.sh",
        )
    command = build_sib1_file_command(
        binary_path, data_path, sample_rate_hz=sample_rate_hz, capture_centre_hz=capture_centre_hz,
        ssb_freq_hz=ssb_freq_hz, ssb_scs_khz=ssb_scs_khz, pattern=pattern, duplex=duplex,
        pci=pci, geometry=geometry, max_frames=max_frames, extra_args=extra_args,
    )
    logger.debug("running: %s", " ".join(command))
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=scaled(timeout_s))
    except subprocess.TimeoutExpired:
        return Sib1FileResult(None, ERROR_TIMEOUT, f"nr_sib1_file timed out after {timeout_s:.0f} s", tuple(command))
    except OSError as exc:
        return Sib1FileResult(None, ERROR_OS, f"nr_sib1_file could not be started: {exc}", tuple(command))
    if proc.returncode != 0:
        return Sib1FileResult(
            None, ERROR_EXIT,
            f"nr_sib1_file exited {proc.returncode}: {proc.stderr.strip()[:300]}", tuple(command),
        )
    try:
        run = parse_sib1_file_jsonl(proc.stdout)
    except Sib1FileParseError as exc:
        return Sib1FileResult(None, ERROR_MALFORMED, f"nr_sib1_file output rejected: {exc}", tuple(command))
    return Sib1FileResult(run, command=tuple(command), elapsed_s=run.summary.elapsed_s)


@dataclass(frozen=True)
class Asn1Result:
    """`json_text` is the tool's stdout when it ran and exited 0."""

    json_text: str | None
    error_kind: str | None = None
    error: str | None = None


def run_sib1_asn1(
    payload_hex: str, *, timeout_s: float = DEFAULT_ASN1_TIMEOUT_S, binary: Path | None = None,
) -> Asn1Result:
    """`tools/nr_sib1_asn1 <hex>` -> its JSON text. Never raises for a tool problem."""
    binary_path = binary or default_sib1_asn1_binary()
    if not binary_path.is_file():
        return Asn1Result(None, ERROR_BINARY_MISSING, f"{binary_path} not found -- run scripts/build_nr_sib1_asn1.sh")
    command = [str(binary_path), payload_hex]
    logger.debug("running: %s", " ".join(command[:1] + [f"<{len(payload_hex) // 2} bytes hex>"]))
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=scaled(timeout_s))
    except subprocess.TimeoutExpired:
        return Asn1Result(None, ERROR_TIMEOUT, f"nr_sib1_asn1 timed out after {timeout_s:.0f} s")
    except OSError as exc:
        return Asn1Result(None, ERROR_OS, f"nr_sib1_asn1 could not be started: {exc}")
    if proc.returncode != 0:
        return Asn1Result(None, ERROR_EXIT, f"nr_sib1_asn1 exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    return Asn1Result(proc.stdout)
