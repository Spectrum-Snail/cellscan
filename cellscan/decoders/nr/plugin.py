# SPDX-License-Identifier: AGPL-3.0-or-later
"""NR decoder plugin -- ssb_file_test driver + parser, wired to the
DecoderPlugin protocol.

docs/ARCHITECTURE.md §5, docs/PLUGIN_CONTRACT.md. Operator decision
2026-09-15 (M14-lite): CLAUDE.md §2's "no registered NR5G decoder" bullet is
lifted for exactly this -- a MIB-level plugin over M11 Stage D's
`ssb_file_test` wrapper (`cellscan/decoders/nr/ssb_file_test_runner.py`,
`.../parsers.py`). SIB1, PLMN, TAC and the 36-bit NR Cell Identity stay M14
and are not attempted here: `plmn`, `cell_id` and `tac_lac` are always
`None`, `confidence` is always `"partial"` on a decoded cell (never
`"decoded"` -- docs/PLUGIN_CONTRACT.md §2 rule 2 reserves that for a fully
CRC-checked identity, and this plugin never has TAC/PLMN to check), and
`bandwidth_hz` is always `None` (the MIB carries no channel bandwidth, only
the SSB's own fixed geometry).

**No blind SCS search exists.** `ssb_file_test` takes `-s {15,30}` as an
assertion, not something it detects (`cellscan/decoders/nr/
ssb_file_test_runner.py::_build_command`). Unlike srsue's LTE cell search,
which is genuinely blind, this plugin resolves the ambiguity the same way
M11 Stage A's PSS sweep did -- by trying both FR1 SSB subcarrier spacings
(TS 38.211 Table 4.3.4.3-1: 15 kHz for Case A/B, 30 kHz for Case C) and
`should_confirm`-style, both duplex hypotheses -- and keeping whichever
combination produces a CRC-valid MIB. That is not a guess: a wrong (SCS,
duplex) hypothesis fails PBCH's CRC-24C the same way a wrong PCI does
(docs/NR_DECODER.md §4.7's negative controls), so trying four cheap
hypotheses and keeping only the CRC-checked one is the direct NR analogue of
srsue's blind search, not a relaxation of rule 8.

**SS block pattern (D81, docs/ARCHITECTURE.md).** The pattern is part of the
hypothesis, not a property of the tool: a 15 kHz hypothesis is Case A and a
30 kHz one Case C (TS 38.104 Table 5.4.3.3-1, carried from the band row by
`search_mib(ss_block_pattern=)`). The duplex hypotheses of a Case A candidate
are labels of one search, because the duplex flag does not enter Case A's
configuration; only the first label runs, the rest are recorded as covered.

**SIB1 (M14, D83, 2026-10-11).** Everything above describes `NrPlugin()` and is
unchanged. `NrPlugin(sib1=True)` additionally runs `tools/nr_sib1_file` per
CRC-confirmed PCI (`cellscan/decoders/nr/sib1_stage.py`) and fills `plmn`,
`cell_id`, `tac_lac` and `confidence: "decoded"` only from a CRC-passing SIB1;
validated on synthetic signals and srsRAN's reference vector only.

**One `CellReport` per PCI, never an argmax** (CLAUDE.md rule 11,
docs/PLUGIN_CONTRACT.md §2 rule 5, mirroring
`cellscan/decoders/wcdma/plugin.py`'s "a capture yields several cells, not
one"): if more than one (SCS, duplex) hypothesis decodes to a *different*
PCI from the same capture, every one becomes its own report.
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from cellscan.capture.base import CaptureResult
from cellscan.capture.sigmf import read_capture_datetime_utc, read_rssi_dbm
from cellscan.decoders.nr import reduced_search as rs
from cellscan.decoders.nr import sib1_stage
from cellscan.decoders.nr.native_windows import (
    NativeWindowsError,
    native_window_count,
    run_native_windowed,
)
from cellscan.decoders.nr.parsers import parse_ssb_file_test, type0_pdcch_fields
from cellscan.decoders.nr.ssb_file_test_runner import (
    CRC_OK_MARKER,
    DEFAULT_WINDOW_DURATION_S,
    SsbFileTestError,
    run_ssb_file_test_windowed,
)
from cellscan.model.arfcn import ArfcnError, hz_to_nrarfcn
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport
from cellscan.model.nr_constants import (
    NR_SIB1_CAPTURE_RATE_HZ,
    SS_BLOCK_PATTERN_FOR_SCS,
    SS_BLOCK_PATTERN_LETTER,
    SS_BLOCK_PATTERN_SEARCHABLE,
    SS_BLOCK_PATTERN_TOOL_DEFAULT,
    SSB_N_SUBCARRIERS,
    ss_block_lmax,
    stock_duplex_flag_for,
)

logger = logging.getLogger("cellscan.decoders.nr.plugin")

# docs/NR_DECODER.md §4.9: the pinned srsRAN_4G submodule commit that builds
# ssb_file_test -- the same tool, same build, LtePlugin's srsue comes from,
# so the version string mirrors _DECODER_VERSION there (docs/srsran_usage.md
# 2026-08-13 build log).
_DECODER_VERSION = "srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16"

# docs/NR_DECODER.md §1.6: 15.36 MS/s, decimation 1/4, is the M11 Stage 0
# verified capture rate for the SSB stages (A-D). It holds a whole 30 kHz-SCS
# SSB (7.20 MHz, SSB_N_SUBCARRIERS * 30 kHz) with 15.36/2 - 7.20 = 0.48 MHz of
# one-sided margin -- the same geometry a real 30 kHz-SCS decode (§4.4)
# ran at -- and a 15 kHz-SCS SSB (3.60 MHz) with room to spare.
CAPTURE_RATE_HZ = 15_360_000.0

# Windowed decoding trades retained samples against processing time.
DEFAULT_DWELL_S = 5.0
_SSB_SCS_KHZ_CANDIDATES: tuple[int, ...] = (30, 15)

# docs/NR_DECODER.md §4.4: every historical decode of the one confirmed local
# cell used `-d tdd`; `-d fdd` was never tried against it. Both are tried
# here, in this order, for the same reason `cellscan/survey/nr_confirm.py`
# tries both -- a wrong duplex hypothesis fails the CRC, so trying it costs
# nothing but time and loses nothing if it is wrong.
_DUPLEX_CANDIDATES: tuple[str, ...] = ("tdd", "fdd")

_BYTES_PER_CF32_SAMPLE = 8


def ssb_span_hz(ssb_scs_khz: int) -> float:
    """Whole-SS/PBCH-block bandwidth `ssb_file_test` needs to see.

    Duplicated from `cellscan.survey.hypotheses.ssb_span_hz` rather than
    imported: `cellscan/decoders/` is a lower layer than `cellscan/survey/`
    (docs/ARCHITECTURE.md), and `cellscan/survey/nr_confirm.py` importing
    *this* module's `search_mib` -- the direction the WCDMA and LTE Stage C
    confirmers already use (`wcdma_confirm.py` imports
    `cellscan.decoders.wcdma.plugin`) -- would become circular the other way
    round. Both compute the same TS 38.211 §7.4.3.1 geometry;
    `tests/test_nr_plugin.py` asserts the two agree.
    """
    return float(SSB_N_SUBCARRIERS * ssb_scs_khz * 1_000)


# srsRAN requires the centre-to-SSB offset to lie on the subcarrier grid;
# block centre frequencies are not guaranteed to satisfy that constraint.
ALIGNMENT_TOLERANCE_HZ = 1e-6


def _residual_offset_hz(capture_centre_hz: float, ssb_freq_hz: float, scs_hz: float) -> float:
    """How far `ssb_freq_hz - capture_centre_hz` sits from the nearest exact
    multiple of `scs_hz` -- the correction `_mixed_copy` has to apply."""
    raw_offset = ssb_freq_hz - capture_centre_hz
    nearest_multiple = round(raw_offset / scs_hz) * scs_hz
    return raw_offset - nearest_multiple


def _mixed_copy(
    data_path: Path, out_path: Path, *, sample_rate_hz: float, shift_hz: float, n_samples: int
) -> None:
    """Write the first `n_samples` of `data_path` to `out_path`, mixed by
    `exp(-2j*pi*shift_hz*t)` -- the same trick
    `cellscan.survey.classify.align_centre` uses for the PSS correlator,
    applied here so `ssb_file_test`'s exact-subcarrier-grid requirement is
    met without physically re-tuning anything. `shift_hz` is at most half a
    subcarrier by construction (`_residual_offset_hz`), well inside the CFO
    search both the PSS pre-screen and the MIB decode already tolerate
    (docs/NR_DECODER.md §2.3's +-22.5/45 kHz grid).
    """
    iq = np.fromfile(data_path, dtype=np.complex64, count=n_samples)
    t = np.arange(iq.size, dtype=np.float64) / float(sample_rate_hz)
    mixed = iq * np.exp(-2j * np.pi * shift_hz * t)
    mixed.astype(np.complex64).tofile(out_path)


@dataclass(frozen=True)
class MibWindowDecode:
    """One CRC-OK window's decode, collected when `search_mib(collect_all=True)`
    runs every window of a capture instead of stopping at the first.

    docs/NR_DECODER.md §7.11's rule-11 follow-up: two sectors of one site can
    share a GSCN (a two-PCI NR carrier) and each occupy different
    windows of the same capture, so every CRC-OK window has to be kept, not
    just the first, for `NrPlugin.decode()` to report both cells."""

    pci: int
    scs_khz: int
    mib: Any
    """`cellscan.decoders.nr.parsers.ParsedNrMib`."""
    search: Any
    """`cellscan.decoders.nr.parsers.ParsedSsbSearch`, `crc_ok` guaranteed True."""
    window_index: int
    duplex: str


@dataclass(frozen=True)
class MibSearchResult:
    """One (SCS, duplex-hypotheses) search's outcome -- the shared core both
    `NrPlugin.decode()` and `cellscan/survey/nr_confirm.py::confirm()` build
    their own result shape from."""

    attempted: bool
    cell_found: bool
    mib: Any = None
    """`cellscan.decoders.nr.parsers.ParsedNrMib` from the FIRST CRC-OK window
    (kept for backward compatibility -- `nr_confirm.confirm()` and existing
    callers read this directly rather than `decodes[0]`)."""
    search: Any = None
    """`cellscan.decoders.nr.parsers.ParsedSsbSearch` alongside `mib`, also
    from the first CRC-OK window."""
    duplex_decoded: str | None = None
    duplex_tried: tuple[str, ...] = field(default_factory=tuple)
    skip_reason: str | None = None
    error: str | None = None
    window_index: int | None = None
    n_windows_run: int = 0
    elapsed_s: float | None = None
    decodes: tuple[MibWindowDecode, ...] = field(default_factory=tuple)
    """Every CRC-OK window found. In first-hit mode (`collect_all=False`,
    the default) this holds exactly the one record `mib`/`search`/
    `window_index` above were taken from. In `collect_all=True` mode it holds
    one record per CRC-OK window across the whole capture."""
    native: dict[str, Any] | None = None
    """M29 (docs/ARCHITECTURE.md D73). `None` unless the native multi-window
    path was requested for this search; then `{"requested": True,
    "hypotheses_native": <n>, "hypotheses_stock_fallback": <n>, "fallbacks":
    [{"duplex": ..., "reason": ...}]}`. Absent entirely on the default path,
    so default-path records are unchanged."""
    reduced: dict[str, Any] | None = None
    """M32 (docs/ARCHITECTURE.md D77). `None` unless `search_mib(reduced_search=
    True)` was requested; then the per-hypothesis plan/evidence/outcome record
    built by `_run_reduced_hypothesis`, the hypotheses skipped by R1b with
    their reasons, and a summary. Absent entirely on the default path."""
    ss_block: dict[str, Any] | None = None
    """D81 (docs/ARCHITECTURE.md). The SS block pattern the search targeted,
    where it came from, and per hypothesis run: the duplex label, the pattern
    and Lmax targeted, which tool ran, the pattern, duplex flag and Lmax it was
    actually configured with, and whether that equals the target (a stock-path
    Case A stand-in does not equal it in pattern, only in Lmax). Always set
    once a search has run; `None` only when the search was skipped."""


def _reduced_out(info: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if info is None else _reduced_summary(info)


def _reduced_summary(info: dict[str, Any]) -> dict[str, Any]:
    """Fill `info["summary"]` from its hypothesis records (idempotent)."""
    hyps = info["hypotheses"]
    info["summary"] = {
        "hypotheses_run": len(hyps),
        "hypotheses_skipped": len(info["skipped"]),
        "extended": sum(1 for h in hyps if h["outcome"] in (rs.OUTCOME_EXTENDED, rs.OUTCOME_W0_COMPLETE)),
        "stopped": sum(1 for h in hyps if h["outcome"] == rs.OUTCOME_STOPPED),
        "crc_in_w0": sum(1 for h in hyps if h["outcome"] == rs.OUTCOME_CRC_IN_W0),
        "full_fallbacks": sum(1 for h in hyps if h["outcome"] == rs.OUTCOME_FULL_FALLBACK),
        "windows_run_reduced_path": sum(h["windows_run"] for h in hyps),
    }
    return info


def _resolve_pattern(ssb_scs_khz: int, ss_block_pattern: str | None) -> tuple[str, str]:
    """(pattern, source). The band row's pattern when the caller supplies one,
    else the one the SCS implies (`SS_BLOCK_PATTERN_FOR_SCS`); anything the
    search cannot configure is an error, not a silent default (rule 8)."""
    if ss_block_pattern is None:
        return SS_BLOCK_PATTERN_FOR_SCS[ssb_scs_khz], "scs_default"
    if ss_block_pattern not in SS_BLOCK_PATTERN_SEARCHABLE:
        raise ValueError(
            f"ss_block_pattern must be one of {SS_BLOCK_PATTERN_SEARCHABLE} or None, got {ss_block_pattern!r}"
        )
    return ss_block_pattern, "band_row"


def _pattern_kwargs(pattern: str) -> dict[str, str]:
    """`ss_block_pattern=` for the native tool only when it is not the tool's
    own default, so a Case C hypothesis calls it exactly as before D81."""
    return {} if pattern == SS_BLOCK_PATTERN_TOOL_DEFAULT else {"ss_block_pattern": pattern}


def _run_reduced_hypothesis(
    aligned_path: Path, info: dict[str, Any], *,
    sample_rate_hz: float, centre_hz: float, ssb_freq_hz: float, window_s: float,
    scs_khz: int, duplex: str, native_binary: Path | None, collect_all: bool,
    pattern: str = SS_BLOCK_PATTERN_TOOL_DEFAULT,
) -> list | None:
    """Reduced-first search of one (SCS, duplex) hypothesis through the native
    tool (M32, D77). Returns the windows run, or `None` to mean "run today's
    full search for this hypothesis" -- every case where the reduced path
    could not be evaluated (native error, evidence missing/malformed, fewer
    than W0 windows). The reduced path is never the cause of less search
    than today's when its evidence could not be read. Appends this
    hypothesis's record to `info["hypotheses"]`."""
    w0_n = rs.NR_REDUCED_W0
    rec: dict[str, Any] = {
        "scs_khz": scs_khz, "duplex": duplex, "windows_total": None, "windows_run": 0,
        "outcome": None, "extended_by": None, "evidence": None, "fallback_reason": None,
    }
    info["hypotheses"].append(rec)

    def full_search(reason: str) -> None:
        rec.update(outcome=rs.OUTCOME_FULL_FALLBACK, fallback_reason=reason, windows_run=0)
        logger.warning(
            "nr reduced search: %.3f MHz (scs=%d duplex=%s) cannot be evaluated (%s) -- "
            "running the full search for this hypothesis",
            ssb_freq_hz / 1e6, scs_khz, duplex, reason,
        )
        return None

    common = dict(
        sample_rate_hz=sample_rate_hz, centre_freq_hz=centre_hz, ssb_freq_hz=ssb_freq_hz,
        window_duration_s=window_s, ssb_scs_khz=scs_khz, duplex=duplex, binary=native_binary,
        stop_on_first_decode=not collect_all, **_pattern_kwargs(pattern),
    )
    try:
        total = native_window_count(aligned_path, sample_rate_hz=sample_rate_hz, window_duration_s=window_s)
        rec["windows_total"] = total
        if total < w0_n:
            return full_search(f"fewer_windows_than_w0 ({total} < {w0_n})")
        first = run_native_windowed(aligned_path, window_limit=w0_n, **common)
    except NativeWindowsError as exc:
        return full_search(f"native_error: {exc}")
    rec["windows_run"] = len(first)

    if any(CRC_OK_MARKER in w.text for w in first):
        if not collect_all:
            rec["outcome"] = rs.OUTCOME_CRC_IN_W0
            return first
        rec["extended_by"] = rs.OUTCOME_CRC_IN_W0       # collect_all: the rest still runs
    else:
        try:
            evidence = rs.evaluate_w0([w.evidence for w in first], w0=w0_n)
        except rs.EvidenceUnavailable as exc:
            return full_search(f"evidence_unavailable: {exc}")
        rec["evidence"] = evidence.as_record()
        if not evidence.extend:
            rec["outcome"] = rs.OUTCOME_STOPPED
            return first
        rec["extended_by"] = evidence.extended_by

    if total == w0_n:
        rec["outcome"] = rs.OUTCOME_W0_COMPLETE      # nothing left to extend into
        return first
    try:
        rest = run_native_windowed(aligned_path, window_offset=w0_n, **common)
    except NativeWindowsError as exc:
        return full_search(f"native_error_on_continuation: {exc}")
    rec["outcome"] = rs.OUTCOME_EXTENDED
    rec["windows_run"] = len(first) + len(rest)
    return [*first, *rest]


def _ss_block_record(
    *, scs_khz: int, label: str, pattern: str, centre_hz: float, used_native: bool,
    stock_flag: str, stock_reason: str | None, covers: list[str], windows_run: int,
) -> dict[str, Any]:
    """What one hypothesis targeted and what the tool that ran was actually
    configured with (D81; docs/PLUGIN_CONTRACT.md §4.3). Never records a
    duplex the band does not have: `duplex_label` is the hypothesis's own
    label, the stock-path flag is a separate field."""
    target_lmax = ss_block_lmax(pattern, label, centre_hz)
    if used_native:
        tool, tool_pattern, tool_flag = "nr_ssb_windows_file", pattern, label
        tool_lmax = target_lmax
        stand_in = None
    else:
        tool, tool_pattern, tool_flag = "ssb_file_test", SS_BLOCK_PATTERN_TOOL_DEFAULT, stock_flag
        tool_lmax = ss_block_lmax(tool_pattern, stock_flag, centre_hz)
        stand_in = None
        if tool_pattern != pattern:
            stand_in = (
                f"stock ssb_file_test has no pattern option and configures {tool_pattern}; "
                f"{pattern} is stood in for by {tool_pattern} with -d {stock_flag} (Lmax {tool_lmax}) "
                f"because {stock_reason}"
            )
    conformant = tool_lmax == target_lmax
    return {
        "scs_khz": scs_khz, "duplex_label": label, "pattern": pattern, "lmax": target_lmax,
        "tool": tool, "tool_pattern": tool_pattern, "tool_duplex_flag": tool_flag,
        "tool_lmax": tool_lmax, "stand_in": stand_in is not None,
        "stand_in_reason": stand_in,
        "lmax_matches_target": conformant,
        **({"nonconformant_reason": (
            f"no stock ssb_file_test duplex flag reproduces {pattern}'s Lmax {target_lmax} at "
            f"{centre_hz / 1e6:.3f} MHz; ran -d {stock_flag} (Lmax {tool_lmax}), which is not "
            f"spec-conformant for this hypothesis; {stock_reason}")} if not conformant else {}),
        "covers_duplex_labels": list(covers), "windows_run": windows_run,
    }


def search_mib(
    data_path: Path,
    *,
    sample_rate_hz: float,
    capture_centre_hz: float,
    ssb_freq_hz: float,
    ssb_scs_khz: int,
    window_duration_s: float = DEFAULT_WINDOW_DURATION_S,
    duplex_candidates: tuple[str, ...] = _DUPLEX_CANDIDATES,
    binary: Path | None = None,
    collect_all: bool = False,
    native_windows: bool = False,
    native_binary: Path | None = None,
    reduced_search: bool = False,
    ss_block_pattern: str | None = None,
) -> MibSearchResult:
    """Run `ssb_file_test`, windowed, at one (frequency, SCS) hypothesis,
    trying each of `duplex_candidates` in turn.

    Default (`collect_all=False`): stop at the first CRC-valid MIB, exactly
    today's behaviour -- `nr_confirm.confirm()` keeps calling it this way,
    since Stage C only needs a technology verdict and cost matters there.

    `collect_all=True`: run every window of the capture
    (`stop_on_first_decode=False`) and collect every CRC-OK window as a
    `MibWindowDecode`, so `NrPlugin.decode()` can report every physical cell
    behind a shared carrier (CLAUDE.md rule 11; docs/NR_DECODER.md §7.11
    found two PCIs sharing one GSCN). Duplex is a property
    of the carrier, not of an individual SSB occasion, so once any window
    CRC-passes under one duplex hypothesis the remaining hypotheses are not
    tried -- but every window of the *successful* hypothesis still runs, to
    collect every cell behind it. Worst-case runtime (no cell anywhere) is
    unchanged either way: the no-cell case already runs every window of
    every duplex hypothesis today (`stop_on_first_decode` never fires), so
    only the found-cell case gets longer under `collect_all=True`.

    The one function both the registered decode path and Stage C's confirmer
    (`cellscan/survey/nr_confirm.py`) call, so the windowing recipe
    (docs/NR_DECODER.md §4.6) and the bandwidth gate below cannot drift
    between the two the way a hand-copied second implementation could.

    `native_windows=True` (M29, D73; default off) runs each (SCS, duplex)
    hypothesis's windows in one `tools/nr_ssb_windows_file` process instead
    of one `ssb_file_test` process per window. Same windows, same order,
    same early stops, same text handed to the same parser. If the native
    tool is missing, fails or returns anything malformed for a hypothesis,
    the stock path runs for that hypothesis and the reason is recorded in
    the result's `native` mapping and logged.

    `ss_block_pattern` (D81) is the band row's SS block pattern, "Case A" or
    "Case C" (TS 38.104 Table 5.4.3.3-1), carried by the hypothesis; None
    takes the pattern the SCS implies. The native tool is configured with it
    (`-p`); the stock `ssb_file_test` always configures Case C, so a Case A
    hypothesis on the stock path runs with the duplex flag that gives Case A's
    Lmax and `MibSearchResult.ss_block` says so. Where the duplex flag is not
    part of the configuration (Case A) the duplex labels of a candidate are one
    search: the first label runs, the others are recorded as covered by it. The
    returned `duplex_decoded` is always the label of the hypothesis that ran,
    never a flag chosen to stand in for a pattern.
    """
    started = time.monotonic()
    pattern, pattern_source = _resolve_pattern(ssb_scs_khz, ss_block_pattern)
    ss_info: dict[str, Any] = {
        "pattern": pattern, "pattern_source": pattern_source, "hypotheses": [], "collapsed": [],
    }
    reduced_info: dict[str, Any] | None = (
        {"requested": True, "w0": rs.NR_REDUCED_W0, "hypotheses": [], "skipped": []}
        if reduced_search else None
    )
    native_info: dict[str, Any] | None = (
        {"requested": True, "hypotheses_native": 0, "hypotheses_stock_fallback": 0, "fallbacks": []}
        if native_windows else None
    )

    needed_hz = ssb_span_hz(ssb_scs_khz)
    if sample_rate_hz < needed_hz:
        return MibSearchResult(
            attempted=False,
            cell_found=False,
            skip_reason=(
                f"{sample_rate_hz / 1e6:.3f} MS/s capture cannot hold the "
                f"{needed_hz / 1e6:.2f} MHz whole SS/PBCH block at "
                f"{ssb_scs_khz} kHz SCS"
            ),
            elapsed_s=round(time.monotonic() - started, 3),
        )
    if not data_path.is_file():
        return MibSearchResult(
            attempted=False, cell_found=False,
            skip_reason=f"{data_path} does not exist",
            elapsed_s=round(time.monotonic() - started, 3),
        )

    available_s = data_path.stat().st_size / _BYTES_PER_CF32_SAMPLE / sample_rate_hz
    window_s = min(window_duration_s, available_s)
    if window_s <= 0:
        return MibSearchResult(
            attempted=False, cell_found=False,
            skip_reason=f"{data_path} holds no samples",
            elapsed_s=round(time.monotonic() - started, 3),
        )

    scs_hz = ssb_scs_khz * 1_000.0
    residual_hz = _residual_offset_hz(capture_centre_hz, ssb_freq_hz, scs_hz)

    n_windows_run = 0
    tried: list[str] = []
    with tempfile.TemporaryDirectory(prefix="cellscan-nr-align-") as tmp:
        if abs(residual_hz) <= ALIGNMENT_TOLERANCE_HZ:
            # Already exact (the common case in a targeted single-frequency
            # capture, where ssb_freq_hz == capture_centre_hz -> offset 0).
            aligned_path = data_path
            aligned_centre_hz = capture_centre_hz
        else:
            n_samples = min(
                int(round(available_s * sample_rate_hz)),
                data_path.stat().st_size // _BYTES_PER_CF32_SAMPLE,
            )
            aligned_path = Path(tmp) / "aligned.cf32"
            _mixed_copy(
                data_path, aligned_path, sample_rate_hz=sample_rate_hz,
                shift_hz=residual_hz, n_samples=n_samples,
            )
            aligned_centre_hz = capture_centre_hz + residual_hz
            logger.debug(
                "nr mib search: %.3f MHz is off the %d kHz subcarrier grid "
                "from a %.3f MHz baseband by %.1f Hz -- mixed that "
                "correction before calling ssb_file_test",
                ssb_freq_hz / 1e6, ssb_scs_khz, capture_centre_hz / 1e6, residual_hz,
            )

        if reduced_info is not None or not rs.duplex_is_configuration(pattern):
            duplex_candidates, skipped = rs.plan_hypotheses(
                ssb_scs_khz, duplex_candidates, aligned_centre_hz, pattern,
            )
            ss_info["collapsed"] = [s.as_record(ssb_scs_khz) for s in skipped]
            if reduced_info is not None:
                reduced_info["skipped"] = [s.as_record(ssb_scs_khz) for s in skipped]
        if reduced_info is not None:
            if not native_windows:
                logger.warning(
                    "nr reduced search requested without the native tool at %.3f MHz "
                    "(scs=%d): per-window evidence is unavailable, so every hypothesis "
                    "runs the full search", ssb_freq_hz / 1e6, ssb_scs_khz,
                )

        for duplex in duplex_candidates:
            tried.append(duplex)
            windows = None
            used_native = False
            stock_reason: str | None = None
            if reduced_info is not None and native_windows:
                windows = _run_reduced_hypothesis(
                    aligned_path, reduced_info,
                    sample_rate_hz=sample_rate_hz, centre_hz=aligned_centre_hz,
                    ssb_freq_hz=ssb_freq_hz, window_s=window_s, scs_khz=ssb_scs_khz,
                    duplex=duplex, native_binary=native_binary, collect_all=collect_all,
                    pattern=pattern,
                )
                if windows is not None:
                    native_info["hypotheses_native"] += 1
                    used_native = True
            elif reduced_info is not None:
                reduced_info["hypotheses"].append({
                    "scs_khz": ssb_scs_khz, "duplex": duplex, "windows_total": None,
                    "windows_run": 0, "outcome": rs.OUTCOME_FULL_FALLBACK,
                    "extended_by": None, "evidence": None,
                    "fallback_reason": "native_windows_not_enabled",
                })
            if windows is None and native_windows:
                try:
                    windows = run_native_windowed(
                        aligned_path,
                        sample_rate_hz=sample_rate_hz,
                        centre_freq_hz=aligned_centre_hz,
                        ssb_freq_hz=ssb_freq_hz,
                        window_duration_s=window_s,
                        ssb_scs_khz=ssb_scs_khz,
                        duplex=duplex,
                        binary=native_binary,
                        stop_on_first_decode=not collect_all,
                        **_pattern_kwargs(pattern),
                    )
                    native_info["hypotheses_native"] += 1
                    used_native = True
                except NativeWindowsError as exc:
                    logger.warning(
                        "nr native windows failed at %.3f MHz (scs=%d duplex=%s): %s -- "
                        "running the stock ssb_file_test path for this hypothesis",
                        ssb_freq_hz / 1e6, ssb_scs_khz, duplex, exc,
                    )
                    native_info["hypotheses_stock_fallback"] += 1
                    native_info["fallbacks"].append({"duplex": duplex, "reason": str(exc)})
                    stock_reason = f"native tool failed: {exc}"
                    windows = None
            if windows is None and stock_reason is None:
                stock_reason = "native tool not enabled (--no-nr-native-windows)"
            stock_flag = duplex
            if windows is None:
                flag = stock_duplex_flag_for(pattern, duplex, aligned_centre_hz)
                stock_flag = duplex if flag is None else flag
            try:
                if windows is None:
                    windows = run_ssb_file_test_windowed(
                        aligned_path,
                        sample_rate_hz=sample_rate_hz,
                        centre_freq_hz=aligned_centre_hz,
                        ssb_freq_hz=ssb_freq_hz,
                        window_duration_s=window_s,
                        ssb_scs_khz=ssb_scs_khz,
                        duplex=stock_flag,
                        binary=binary,
                        stop_on_first_decode=not collect_all,
                    )
            except (SsbFileTestError, FileNotFoundError) as exc:
                logger.warning(
                    "nr mib search failed at %.3f MHz (scs=%d duplex=%s): %s",
                    ssb_freq_hz / 1e6, ssb_scs_khz, duplex, exc,
                )
                return MibSearchResult(
                    attempted=True, cell_found=False,
                    error=f"{type(exc).__name__}: {exc}",
                    duplex_tried=tuple(tried), n_windows_run=n_windows_run,
                    elapsed_s=round(time.monotonic() - started, 3), native=native_info, reduced=_reduced_out(reduced_info), ss_block=ss_info,
                )
            n_windows_run += len(windows)
            ss_info["hypotheses"].append(_ss_block_record(
                scs_khz=ssb_scs_khz, label=duplex, pattern=pattern, centre_hz=aligned_centre_hz,
                used_native=used_native, stock_flag=stock_flag, stock_reason=stock_reason,
                covers=[c["duplex"] for c in ss_info["collapsed"]], windows_run=len(windows),
            ))

            decodes: list[MibWindowDecode] = []
            for w in windows:
                run = parse_ssb_file_test(w.text)
                if not run.decoded:
                    continue
                if not collect_all:
                    # First-hit mode: today's behaviour exactly -- return at
                    # the first CRC-OK window, decodes holds just this one.
                    decode = MibWindowDecode(
                        pci=run.search.pci, scs_khz=ssb_scs_khz,
                        mib=run.mib, search=run.search,
                        window_index=w.index, duplex=duplex,
                    )
                    logger.debug(
                        "nr mib search: %d windows run (scs=%d duplex=%s, "
                        "first-hit, stopped at window %d)",
                        n_windows_run, ssb_scs_khz, duplex, w.index,
                    )
                    return MibSearchResult(
                        attempted=True, cell_found=True,
                        mib=run.mib, search=run.search,
                        duplex_decoded=duplex, duplex_tried=tuple(tried),
                        window_index=w.index, n_windows_run=n_windows_run,
                        elapsed_s=round(time.monotonic() - started, 3), native=native_info, reduced=_reduced_out(reduced_info), ss_block=ss_info,
                        decodes=(decode,),
                    )
                decodes.append(
                    MibWindowDecode(
                        pci=run.search.pci, scs_khz=ssb_scs_khz,
                        mib=run.mib, search=run.search,
                        window_index=w.index, duplex=duplex,
                    )
                )

            if collect_all and decodes:
                # duplex is a property of the carrier (module docstring): one
                # duplex hypothesis already CRC-passed on at least one
                # window, over every window of this capture, so the
                # remaining duplex hypotheses are not tried.
                logger.debug(
                    "nr mib search: %d windows run (scs=%d duplex=%s, "
                    "collect_all, %d CRC-OK) -- stopping duplex search here",
                    n_windows_run, ssb_scs_khz, duplex, len(decodes),
                )
                first = decodes[0]
                return MibSearchResult(
                    attempted=True, cell_found=True,
                    mib=first.mib, search=first.search,
                    duplex_decoded=duplex, duplex_tried=tuple(tried),
                    window_index=first.window_index, n_windows_run=n_windows_run,
                    elapsed_s=round(time.monotonic() - started, 3), native=native_info, reduced=_reduced_out(reduced_info), ss_block=ss_info,
                    decodes=tuple(decodes),
                )

    logger.debug(
        "nr mib search: %d windows run across duplex=%s (scs=%d), no CRC-OK",
        n_windows_run, tried, ssb_scs_khz,
    )
    return MibSearchResult(
        attempted=True, cell_found=False,
        duplex_tried=tuple(tried), n_windows_run=n_windows_run,
        elapsed_s=round(time.monotonic() - started, 3), native=native_info, reduced=_reduced_out(reduced_info), ss_block=ss_info,
    )


def _resolve_arfcn(centre_freq_hz: float) -> int | None:
    """Best-effort NR-ARFCN from the tuned centre alone -- pure TS 38.101-1
    §5.4.2.1 geometry, independent of whether anything was decoded. Mirrors
    `cellscan/decoders/wcdma/plugin.py::_resolve_band_and_arfcn`; unlike
    UARFCN/EARFCN, the NR channel raster is global (no `band=`), so there is
    no `band` half to this to return -- NR's `band` field stays `None`
    always (module docstring: the MIB alone never disambiguates which of
    several candidate bands a GSCN belongs to, docs/NR_DECODER.md §2.7)."""
    try:
        return hz_to_nrarfcn(centre_freq_hz)
    except ArfcnError as exc:
        logger.debug("could not resolve NR-ARFCN for %.0f Hz: %s", centre_freq_hz, exc)
        return None


# The static MIB fields checked for disagreement between two CRC-OK windows
# of the *same* PCI (M14-lite task, docs/NR_DECODER.md §7.11): everything
# that describes the cell's own configuration rather than one SSB occasion.
# `pdcch_config_sib1` is deliberately excluded -- it is assembled from
# `coreset_zero_index`/`search_space_zero_index`, already checked, so
# checking it too would only ever repeat the same finding. `sfn`, `t_offset`,
# `payload_hex` and `window_index` vary by construction across occasions and
# are reported separately (`sfns`, `crc_ok_window_indices`), not compared.
_STATIC_MIB_FIELDS: tuple[str, ...] = (
    "subcarrier_spacing_common_khz",
    "coreset_zero_index",
    "search_space_zero_index",
    "k_ssb",
    "ssb_subcarrier_offset",
    "dmrs_type_a_position",
    "cell_barred",
    "intra_freq_reselection_allowed",
)

# ParsedNrMib attribute name -> the CellReport.extra key decode() already
# uses for it (module history: the extra dict predates this field, so the
# key names are kept as they are rather than renamed to match the attribute).
_STATIC_MIB_FIELD_EXTRA_KEYS: dict[str, str] = {
    "subcarrier_spacing_common_khz": "scs_khz",
    "coreset_zero_index": "coreset0",
    "search_space_zero_index": "search_space_zero_index",
    "k_ssb": "k_ssb",
    "ssb_subcarrier_offset": "ssb_subcarrier_offset",
    "dmrs_type_a_position": "dmrs_type_a_position",
    "cell_barred": "cell_barred",
    "intra_freq_reselection_allowed": "intra_freq_reselection_allowed",
}


def reports_from_decodes(
    scs_results: list[tuple[int, MibSearchResult]],
    *,
    base_kwargs: dict[str, Any],
    rssi_dbm: float | None,
) -> list[CellReport]:
    """Group every CRC-OK window across one or more (SCS, MibSearchResult)
    pairs into one `CellReport` per unique PCI. Pure -- no subprocess, no
    file I/O -- so it is testable directly against hand-built
    `MibSearchResult`/`MibWindowDecode` records, without the binary.

    CLAUDE.md rule 11: several physical cells can share one carrier (two
    sectors on one GSCN, docs/NR_DECODER.md §7.11), so every
    distinct CRC-confirmed PCI gets its own report -- never an argmax over
    them. Report fields are taken from that PCI's *first* CRC-OK window
    (lowest window index within the winning SCS/duplex search); if the
    static MIB fields disagree between two CRC-OK windows of the same PCI,
    that disagreement is recorded rather than reconciled (CLAUDE.md rule 8)
    -- reconciling would silently pick one occasion's answer over another's
    with no basis for preferring either.

    Never called from a window without CRC-OK: `search_mib`'s `decodes`
    field only ever holds `ParsedSsbFileTestRun.decoded` (`mib is not None
    and search is not None and search.crc_ok`) entries -- see
    `cellscan/decoders/nr/parsers.py::ParsedSsbFileTestRun.decoded`.
    """
    # pci -> (scs_khz that produced it, ordered list of (MibSearchResult, MibWindowDecode))
    groups: dict[int, tuple[int, list[tuple[MibSearchResult, MibWindowDecode]]]] = {}
    for scs_khz, result in scs_results:
        if not result.cell_found:
            continue
        for wd in result.decodes:
            if wd.pci not in groups:
                groups[wd.pci] = (scs_khz, [(result, wd)])
                continue
            owning_scs, entries = groups[wd.pci]
            if owning_scs != scs_khz:
                # Same physical cell decoded again under a second SCS
                # hypothesis (should not happen -- a wrong SCS fails the
                # CRC -- but rule 8 says record it as itself, not silently
                # drop it). Keep only the first SCS's windows, as before.
                logger.warning(
                    "nr pci %d decoded again under a second SCS hypothesis "
                    "(%d kHz, first was %d kHz) -- keeping the first",
                    wd.pci, scs_khz, owning_scs,
                )
                continue
            entries.append((result, wd))

    reports: list[CellReport] = []
    for pci in sorted(groups):
        _scs_khz, entries = groups[pci]
        # Order by window index for a deterministic "first CRC-OK window".
        entries.sort(key=lambda pair: pair[1].window_index)
        first_result, first_wd = entries[0]

        disagreements: dict[str, list[Any]] = {}
        for field_name in _STATIC_MIB_FIELDS:
            values = {getattr(wd.mib, field_name) for _, wd in entries}
            if len(values) > 1:
                extra_key = _STATIC_MIB_FIELD_EXTRA_KEYS[field_name]
                disagreements[extra_key] = sorted(values, key=repr)
                logger.warning(
                    "nr pci %d: MIB field %r disagrees across %d CRC-OK "
                    "windows: %s", pci, field_name, len(entries), values,
                )

        extra: dict[str, Any] = {
            "sfn": first_wd.mib.sfn,
            "scs_khz": first_wd.mib.subcarrier_spacing_common_khz,
            "duplex_decoded": first_result.duplex_decoded,
            "duplex_tried": list(first_result.duplex_tried),
            "coreset0": first_wd.mib.coreset_zero_index,
            "search_space_zero_index": first_wd.mib.search_space_zero_index,
            "pdcch_config_sib1": first_wd.mib.pdcch_config_sib1,
            "k_ssb": first_wd.mib.k_ssb,
            "ssb_subcarrier_offset": first_wd.mib.ssb_subcarrier_offset,
            "dmrs_type_a_position": first_wd.mib.dmrs_type_a_position,
            "cell_barred": first_wd.mib.cell_barred,
            "intra_freq_reselection_allowed": first_wd.mib.intra_freq_reselection_allowed,
            "sib1_present": first_wd.mib.sib1_present,
            **type0_pdcch_fields(
                first_wd.mib.k_ssb,
                first_wd.mib.coreset_zero_index,
                first_wd.mib.search_space_zero_index,
            ),
            "t_offset": first_wd.search.t_offset,
            "payload_hex": first_wd.search.payload_hex,
            "window_index": first_wd.window_index,
            "n_windows_run": first_result.n_windows_run,
            "n_crc_ok_windows": len(entries),
            "crc_ok_window_indices": [wd.window_index for _, wd in entries],
            "sfns": [wd.mib.sfn for _, wd in entries],
        }
        if disagreements:
            extra["mib_field_disagreements"] = disagreements
        if first_result.native is not None:
            extra["native_windows"] = first_result.native
        if first_result.reduced is not None:
            extra["reduced_search"] = first_result.reduced
        if first_result.ss_block is not None:
            extra["ss_block"] = first_result.ss_block
        if rssi_dbm is not None:
            extra["power_calibrated"] = False

        reports.append(
            CellReport(pci=pci, confidence="partial", extra=extra, **base_kwargs)
        )
    return reports


class NrPlugin:
    technology = "nr"

    def __init__(
        self, *, native_windows: bool = False, native_binary: Path | None = None,
        reduced_search: bool = False, sib1: bool = False, scs_khz: int | None = None,
        sib1_binary: Path | None = None, sib1_asn1_binary: Path | None = None,
    ) -> None:
        """`native_windows` (M29, D73; default False): run each hypothesis's
        windows in one `tools/nr_ssb_windows_file` process. The stock path is
        the default and the per-hypothesis fallback.

        `sib1` (M14, docs/ARCHITECTURE.md D83; default False, and a bare
        `NrPlugin()` is byte-for-byte what it was): after the MIB search, run
        `tools/nr_sib1_file` once per CRC-confirmed PCI and fill `plmn`,
        `tac_lac` and `cell_id` only from a CRC-passing PDSCH whose ASN.1
        parses as a SIB1 with an MCC (`cellscan/decoders/nr/sib1_stage.py`).
        It changes the declared capture rate to `NR_SIB1_CAPTURE_RATE_HZ`
        (30.72 MS/s) so CORESET#0 is inside the capture. Validated on
        synthetic signals and srsRAN's reference vector only; no real SIB1
        has been decoded."""
        self.native_windows = bool(native_windows)
        self.native_binary = native_binary
        self.reduced_search = bool(reduced_search)
        self.sib1 = bool(sib1)
        # `cellscan nr --scs` (M14): restrict the blind SSB-SCS search to one
        # value. None (every other caller) is the unchanged two-value search.
        if scs_khz is not None and scs_khz not in _SSB_SCS_KHZ_CANDIDATES:
            raise ValueError(f"scs_khz must be one of {_SSB_SCS_KHZ_CANDIDATES} or None, got {scs_khz!r}")
        self.scs_khz = scs_khz
        self.sib1_binary = sib1_binary
        self.sib1_asn1_binary = sib1_asn1_binary

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        if self.sib1:
            return NR_SIB1_CAPTURE_RATE_HZ
        return CAPTURE_RATE_HZ

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return DEFAULT_DWELL_S

    def decode(self, capture: CaptureResult) -> list[CellReport]:
        scs_candidates = _SSB_SCS_KHZ_CANDIDATES if self.scs_khz is None else (self.scs_khz,)
        reports, _searches = self._search(capture, scs_candidates, _DUPLEX_CANDIDATES)
        return reports

    @staticmethod
    def hint_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
        """A Stage C `scores.jsonl` row -> a small, picklable hint dict for
        `decode_with_hint`, or `None` when the row carries nothing usable.

        Survey speed plan phase 3 (docs/PLUGIN_CONTRACT.md §6). For an
        NR row Stage C confirmed (`classify_nr_confirmed`,
        `cellscan/survey/nr_confirm.py::confirm()`), the row's `"scores"`
        list (`[asdict(s) for s in verdict.scores]`,
        `tools/survey_classify.py`) carries the NR `ClassifierScore` whose
        `detail["confirmation"]["mib"]` is `ConfirmedMib.as_record()` --
        that dict's own `"scs_khz"` and `"duplex"` keys are exactly the
        (SCS, duplex) hypothesis Stage C's confirmer decoded a CRC-valid
        MIB under. Returns `None` when no NR score is present, the
        confirmer never reached a MIB (`mib` is `None`), or either field is
        missing -- never guessed.
        """
        for score in row.get("scores") or ():
            if score.get("technology") != "nr":
                continue
            mib = ((score.get("detail") or {}).get("confirmation") or {}).get("mib")
            if not mib:
                return None
            scs_khz, duplex = mib.get("scs_khz"), mib.get("duplex")
            if scs_khz is None or duplex is None:
                return None
            return {"scs_khz": scs_khz, "duplex": duplex}
        return None

    def decode_with_hint(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None
    ) -> list[CellReport]:
        """`decode()`, but willing to search only Stage C's own confirmed
        (SCS, duplex) hypothesis instead of every combination -- survey
        speed plan phase 3.

        `hint=None`, or a hint whose `scs_khz`/`duplex` are not one of this
        plugin's own candidate values, behaves exactly like `decode()`: the
        full four-combination search runs, unchanged. A usable hint narrows
        the search to that one (SCS, duplex) pair, `collect_all=True` as
        always (rule 11: more than one PCI can share a carrier, so a
        successful hinted search still has to see every CRC-OK window of
        its own pair, not just the first). If that narrowed search finds no
        CRC-valid MIB at all, the hinted attempt is discarded and the full,
        unhinted search runs from scratch -- the hint never gets to stand in
        for "no cell here" on its own.
        """
        scs_hint = hint.get("scs_khz") if isinstance(hint, Mapping) else None
        duplex_hint = hint.get("duplex") if isinstance(hint, Mapping) else None
        hint_record = dict(hint) if isinstance(hint, Mapping) else None
        usable = scs_hint in _SSB_SCS_KHZ_CANDIDATES and duplex_hint in _DUPLEX_CANDIDATES

        if not usable:
            reports, _searches = self._search(capture, _SSB_SCS_KHZ_CANDIDATES, _DUPLEX_CANDIDATES)
            reason = (
                "no hint offered" if hint_record is None
                else f"hinted (scs_khz={scs_hint!r}, duplex={duplex_hint!r}) is not "
                     "one of this plugin's own search candidates"
            )
            for report in reports:
                report.extra["decode_hint"] = {
                    "used": False, "hint": hint_record, "path": "unhinted", "reason": reason,
                }
            return reports

        hinted_reports, hinted_searches = self._search(capture, (scs_hint,), (duplex_hint,))
        # `_search` always returns at least one report -- a synthetic
        # "unverified" placeholder when nothing decoded (module docstring) --
        # so "found something" means at least one *real* PCI, not merely a
        # non-empty list.
        hinted_ok = any(report.pci is not None for report in hinted_reports)
        if hinted_ok:
            for report in hinted_reports:
                report.extra["decode_hint"] = {
                    "used": True, "hint": hint_record, "path": "hinted",
                    "reason": "Stage C confirmed (scs_khz, duplex); searched only that pair",
                }
            return hinted_reports

        logger.info(
            "nr %.3f MHz: hinted (scs_khz=%s, duplex=%s) search found no "
            "CRC-valid MIB -- falling back to the full unhinted search",
            capture.actual_centre_hz / 1e6, scs_hint, duplex_hint,
        )
        reports, full_searches = self._search(capture, _SSB_SCS_KHZ_CANDIDATES, _DUPLEX_CANDIDATES)
        for report in reports:
            report.extra["searches"] = [*hinted_searches, *full_searches]
            report.extra["decode_hint"] = {
                "used": True, "hint": hint_record, "path": "fallback_full",
                "reason": "hinted (scs_khz, duplex) search found no CRC-valid MIB",
            }
        return reports

    def _search(
        self, capture: CaptureResult, scs_candidates: tuple[int, ...], duplex_candidates: tuple[str, ...],
    ) -> tuple[list[CellReport], list[dict[str, Any]]]:
        """One decode attempt: try every `scs_candidates` value (each
        internally trying `duplex_candidates`, via `search_mib`), keep every
        CRC-confirmed PCI as its own report (rule 11), or a single
        `"unverified"` report carrying every search's own diagnostics if
        none decoded. Shared by `decode()` (the full four-combination
        search) and `decode_with_hint()` (both its narrowed hinted search
        and its unhinted/fallback full search), so neither path can
        silently drift from the other.
        """
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        source = f"sigmf:{capture.data_path.stem}"
        rssi_dbm = read_rssi_dbm(capture.meta_path)
        arfcn = _resolve_arfcn(capture.actual_centre_hz)

        base_kwargs = dict(
            schema_version=SCHEMA_VERSION,
            technology="nr",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=capture.actual_centre_hz,
            bandwidth_hz=None,
            arfcn=arfcn,
            band=None,
            cell_id=None,
            plmn=None,
            tac_lac=None,
            rssi_dbm=rssi_dbm,
            rsrp_dbm=None,
            rsrq_db=None,
            snr_db=None,
            decoder=_DECODER_VERSION,
            source=source,
        )

        scs_results: list[tuple[int, MibSearchResult]] = []
        searches: list[dict[str, Any]] = []
        for scs_khz in scs_candidates:
            result = search_mib(
                capture.data_path,
                sample_rate_hz=capture.actual_rate_hz,
                capture_centre_hz=capture.actual_centre_hz,
                ssb_freq_hz=capture.actual_centre_hz,
                ssb_scs_khz=scs_khz,
                duplex_candidates=duplex_candidates,
                collect_all=True,
                native_windows=self.native_windows,
                native_binary=self.native_binary,
                **({"reduced_search": True} if self.reduced_search else {}),
            )
            scs_results.append((scs_khz, result))
            searches.append({
                "scs_khz": scs_khz,
                "attempted": result.attempted,
                "cell_found": result.cell_found,
                "skip_reason": result.skip_reason,
                "error": result.error,
                "duplex_tried": list(result.duplex_tried),
                "n_windows_run": result.n_windows_run,
                "elapsed_s": result.elapsed_s,
                **({"native_windows": result.native} if result.native is not None else {}),
                **({"reduced_search": result.reduced} if result.reduced is not None else {}),
                **({"ss_block": result.ss_block} if result.ss_block is not None else {}),
            })

        # CLAUDE.md rule 11: one report per unique CRC-confirmed PCI across
        # both SCS hypotheses -- never an argmax over several cells sharing
        # one carrier (docs/NR_DECODER.md §7.11: a two-PCI NR carrier).
        reports = reports_from_decodes(
            scs_results, base_kwargs=base_kwargs, rssi_dbm=rssi_dbm
        )
        # Ordered by PCI for determinism (reports_from_decodes already sorts
        # its groups by PCI, so this is a no-op today; kept explicit so a
        # future change to that function's own ordering cannot silently
        # break this plugin's determinism guarantee).
        reports.sort(key=lambda r: r.pci if r.pci is not None else -1)

        if not reports:
            extra = {"searches": searches}
            if rssi_dbm is not None:
                extra["power_calibrated"] = False
            reports.append(
                CellReport(
                    pci=None,
                    confidence="unverified",
                    extra=extra,
                    **base_kwargs,
                )
            )
        if self.sib1:
            reports = self._apply_sib1(capture, reports, scs_results)
        return reports, searches

    def _apply_sib1(
        self, capture: CaptureResult, reports: list[CellReport],
        scs_results: list[tuple[int, MibSearchResult]],
    ) -> list[CellReport]:
        """The SIB1 stage (M14, D83): one tool run per CRC-confirmed PCI
        (rule 11), never an argmax. A report whose SIB1 attempt does not give
        an agreed, accepted identity is returned unchanged except for
        `extra["sib1"]`; a report is never made worse than the MIB-only one."""
        out: list[CellReport] = []
        for report in reports:
            if report.pci is None:
                out.append(report)
                continue
            owner = next(
                ((scs, res) for scs, res in scs_results
                 if any(wd.pci == report.pci for wd in res.decodes)),
                None,
            )
            if owner is None:  # cannot happen: the report came from a decode
                out.append(report)
                continue
            ssb_scs_khz, result = owner
            ss_block = result.ss_block or {}
            outcome = sib1_stage.run_cell_sib1(
                capture.data_path, pci=report.pci,
                type0_pdcch=str(report.extra.get("type0_pdcch")),
                coreset0_index=int(report.extra["coreset0"]),
                common_scs_khz=int(report.extra["scs_khz"]),
                ssb_scs_khz=ssb_scs_khz,
                pattern=SS_BLOCK_PATTERN_LETTER[ss_block.get("pattern") or SS_BLOCK_PATTERN_FOR_SCS[ssb_scs_khz]],
                pattern_source=ss_block.get("pattern_source"),
                duplex=report.extra.get("duplex_decoded") or "tdd",
                sample_rate_hz=capture.actual_rate_hz,
                capture_centre_hz=capture.actual_centre_hz,
                ssb_freq_hz=capture.actual_centre_hz,
                binary=self.sib1_binary, asn1_binary=self.sib1_asn1_binary,
            )
            report.extra["sib1"] = outcome.extra
            if outcome.decoded:
                report = replace(
                    report, plmn=outcome.plmn, tac_lac=outcome.tac, cell_id=outcome.cell_id,
                    confidence="decoded",
                )
            out.append(report)
        return out
