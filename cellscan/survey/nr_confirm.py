# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C's NR confirmer: `ssb_file_test` (the M11 Stage D wrapper) as the oracle.

Operator decision 2026-09-15 (M14-lite): CLAUDE.md §2's "no registered NR5G
decoder" bullet is lifted for a MIB-level plugin; SIB1/PLMN stays M14 and is
out of scope here. This module is the Stage C half of that decision, built the
same way `cellscan/survey/lte_cellsearch.py` (ARCHITECTURE.md D38) and
`cellscan/survey/wcdma_confirm.py` (D41) already replaced their own
technology's correlator-margin verdict with the registered decoder's own
answer: a candidate is `classified` as NR when `ssb_file_test` recovers a
CRC-24C-valid MIB at that exact GSCN, and not otherwise. `tools/nr_spike.py`'s
PSS correlator (`cellscan/survey/classify.py::classify_nr`) stays exactly as
M11 Stage A built it -- it is not modified here and it is not the verdict, it
is the ranker that decides which candidates are worth the decoder's time.

**The pre-screen is deliberately more permissive than the correlator's own
gate.** `docs/SURVEY.md` §9V.8 found LTE's weak-tier problem -- a real,
CRC-backed cell scoring below the margin gate in some sessions -- and the NR
facts this module was written against show the same shape: across 11 sweeps
the known live NR cell classified in 5, had no score row at all in 3, and its
surrogate margin ranged -0.16 to 8.98 dB against the 6 dB
inherited gate (`cellscan/survey/detection_thresholds.py`,
`tools/nr_spike.py::SURROGATE_MARGIN_GATE_DB`). A confirmer that only ever
sees rows the margin gate already passed cannot recover any of the below-gate
sessions, so `should_confirm()` keeps only the one clause that separates "an
SSB-shaped peak is here" from "nothing is" -- peak-to-floor at
`PEAK_TO_FLOOR_GATE_DB` -- and drops the margin clause entirely.

**This adds no decode capability to the survey's classification layer**
(CLAUDE.md §2's survey bullet): every line of PHY here is
`ssb_file_test`'s, reached through
`cellscan/decoders/nr/ssb_file_test_runner.py`, the same wrapper
`cellscan/decoders/nr/plugin.py::NrPlugin` uses for the registered decode
path. If this module and a live `NrPlugin.decode()` disagree about a cell,
that is a bug in the wrapper or the parser to raise, not something to patch
around here.

**It IS a CRC**, unlike WCDMA's CPICH/SSCH agreement (see
`wcdma_confirm.py`'s docstring for the contrast). PBCH's CRC-24C is scrambled
with the PCI, so a pass is a checksum over a PCI-dependent payload --
`cellscan/survey/classify.py::decide()`'s CRC short-circuit applies to an NR
row exactly as it already does to LTE's confirmed rows.

**Bandwidth, not just gate, decides whether a candidate can even be tried.**
`tools/nr_spike.py`'s PSS correlator only needs the 127-subcarrier PSS
(3.81 MHz at 30 kHz SCS) inside the block's Nyquist bandwidth, and several
retained Stage C blocks are captured narrower than that on purpose (a block's
own occupied width, not a fixed NR capture rate). `ssb_file_test` demodulates
the *whole* 240-subcarrier SS/PBCH block (7.20 MHz at 30 kHz SCS, 3.60 MHz at
15 kHz -- `cellscan.survey.hypotheses.ssb_span_hz`), so a block narrower than
that cannot be confirmed at all, however strong its PSS peak was. `confirm()`
checks this and returns `attempted=False` with a stated reason rather than
handing `ssb_file_test` a slice that was never going to contain the signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cellscan.decoders.nr.ssb_file_test_runner import DEFAULT_WINDOW_DURATION_S
from cellscan.decoders.nr.parsers import type0_pdcch_fields, type0_pdcch_status
from cellscan.decoders.nr.plugin import search_mib
from cellscan.model.nr_constants import TYPE0_PDCCH_PRESENT
from cellscan.decoders.nr.reduced_search import (  # noqa: F401
    NR_REDUCED_PCI_RECURRENCE,
    NR_REDUCED_SNR_DB,
    NR_REDUCED_W0,
)
from cellscan.survey.hypotheses import ssb_span_hz

logger = logging.getLogger("cellscan.survey.nr_confirm")
_DEFAULT_DUPLEX_CANDIDATES: tuple[str, ...] = ("tdd", "fdd")


def required_bandwidth_hz(ssb_scs_khz: int) -> float:
    """The Nyquist bandwidth `ssb_file_test` needs to see a whole SSB.

    Same span `cellscan.survey.hypotheses._nr_hypotheses` already computes
    for Stage B's own hypotheses -- reused rather than re-derived, so a
    change to the TS 38.211 §7.4.3.1 geometry cannot make the two disagree.
    """
    return ssb_span_hz(ssb_scs_khz)


def should_confirm(score: Any) -> tuple[bool, str | None]:
    """Is this candidate worth a confirmation pass? Returns (yes, why-not).

    Permissive by design (module docstring): peak-to-floor at the M11 gate,
    **no** surrogate-margin clause. The gate is read off the reused detector
    rather than restated, so this cannot drift from `tools/nr_spike.py` the
    way docs/SURVEY.md §9R describes for the old shared-threshold defect.

"""
    if score is None:
        return False, "no nr score at this candidate"

    from cellscan.survey.classify import _load_reused_detector

    spike = _load_reused_detector("nr_spike")
    if score.score_db < spike.PEAK_TO_FLOOR_GATE_DB:
        return False, (
            f"peak-to-floor {score.score_db:.2f} dB is below the "
            f"{spike.PEAK_TO_FLOOR_GATE_DB:.1f} dB gate (no margin gate applied "
            "here -- see should_confirm's docstring)"
        )
    return True, None
NR_CONFIRM_TOP_K = 5


@dataclass(frozen=True)
class ConfirmedMib:
    """One CRC-valid MIB, with the fields task 1 asks the confirmer to record.

    `duplex` is the hypothesis `confirm()` actually decoded under -- not a
    claim about which of a candidate's several candidate bands (e.g. n7 vs.
    n41 on one GSCN) it belongs to; see docs/NR_DECODER.md §2.7's own
    statement that this was never resolved.
    """

    pci: int
    sfn: int
    scs_khz: int
    duplex: str
    coreset0: int
    search_space_zero_index: int
    k_ssb: int
    dmrs_type_a_position: int
    cell_barred: bool
    intra_freq_reselection_allowed: bool
    t_offset: int
    payload_hex: str

    @property
    def sib1_present(self) -> bool:
        """Same meaning as ParsedNrMib.sib1_present: True iff FR1 k_SSB <= 23
        (a Type0-PDCCH CSS set exists). Corrected 2026-10-11 (D82); it used to
        test `coreset0`/`ss0` for non-zero, which is wrong. FR1 is assumed
        (see parsers.type0_pdcch_status)."""
        return type0_pdcch_status(self.k_ssb) == TYPE0_PDCCH_PRESENT

    def as_record(self) -> dict[str, Any]:
        return {
            "pci": self.pci,
            "sfn": self.sfn,
            "scs_khz": self.scs_khz,
            "duplex": self.duplex,
            "coreset0": self.coreset0,
            "search_space_zero_index": self.search_space_zero_index,
            "k_ssb": self.k_ssb,
            "dmrs_type_a_position": self.dmrs_type_a_position,
            "cell_barred": self.cell_barred,
            "intra_freq_reselection_allowed": self.intra_freq_reselection_allowed,
            "sib1_present": self.sib1_present,
            **type0_pdcch_fields(
                self.k_ssb, self.coreset0, self.search_space_zero_index
            ),
            "t_offset": self.t_offset,
            "payload_hex": self.payload_hex,
        }


@dataclass(frozen=True)
class ConfirmResult:
    """What the confirmation pass concluded at one candidate GSCN."""

    attempted: bool
    """False when the row never cleared should_confirm(), or the block's own
    bandwidth cannot hold a whole SSB at this SCS."""
    cell_found: bool
    mib: ConfirmedMib | None = None
    skip_reason: str | None = None
    error: str | None = None
    duplex_tried: tuple[str, ...] = field(default_factory=tuple)
    window_index: int | None = None
    n_windows_run: int = 0
    elapsed_s: float | None = None
    native: dict[str, Any] | None = None
    """M29 (D73): the native multi-window path's usage and any per-hypothesis
    stock fallback with its reason. `None` (and absent from `as_record()`)
    unless `confirm(native_windows=True)` was requested."""
    reduced: dict[str, Any] | None = None
    """M32 (D77): the reduced-first search's per-hypothesis plan, W0 evidence,
    skips (R1b), full-search fallbacks and a summary. `None` (and absent
    from `as_record()`) unless `confirm(reduced_search=True)` was requested."""
    ss_block: dict[str, Any] | None = None
    """D81: the SS block pattern targeted and, per hypothesis run, the tool and
    the pattern / duplex flag / Lmax it was actually configured with
    (`docs/PLUGIN_CONTRACT.md` §4.3). `None` (absent from `as_record()`) when
    no search ran."""

    def as_record(self) -> dict[str, Any]:
        record = self._base_record()
        if self.native is not None:
            record["native_windows"] = self.native
        if self.reduced is not None:
            record["reduced_search"] = self.reduced
        if self.ss_block is not None:
            record["ss_block"] = self.ss_block
        return record

    def _base_record(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "cell_found": self.cell_found,
            "mib": self.mib.as_record() if self.mib is not None else None,
            "skip_reason": self.skip_reason,
            "error": self.error,
            "duplex_tried": list(self.duplex_tried),
            "window_index": self.window_index,
            "n_windows_run": self.n_windows_run,
            "elapsed_s": self.elapsed_s,
        }


def confirm(
    data_path: Path,
    *,
    sample_rate_hz: float,
    capture_centre_hz: float,
    ssb_freq_hz: float,
    ssb_scs_khz: int,
    window_duration_s: float = DEFAULT_WINDOW_DURATION_S,
    duplex_candidates: tuple[str, ...] = _DEFAULT_DUPLEX_CANDIDATES,
    binary: Path | None = None,
    native_windows: bool = False,
    native_binary: Path | None = None,
    reduced_search: bool = False,
    ss_block_pattern: str | None = None,
) -> ConfirmResult:
    """Run `ssb_file_test`, windowed, over one candidate GSCN's own baseband.

    `data_path` is the block capture's own retained `.sigmf-data` -- the
    whole file, not a Stage C analysis-window slice already truncated to
    `classify.ANALYSIS_WINDOW_S` -- because the windowing recipe
    (docs/NR_DECODER.md §4.6) needs whatever dwell the block actually has.
    `capture_centre_hz` and `ssb_freq_hz` are passed straight to the tool's
    `-f`/`-F`, exactly as `cellscan/decoders/nr/ssb_file_test_runner.py`
    documents: the tool mixes the SSB to baseband itself, so a candidate
    several MHz off the block's own tune is its native input, not something
    this function has to re-centre first.

    Tries each of `duplex_candidates` in order, stopping at the first
    CRC-valid MIB from either -- module docstring explains the default
    order. A tooling failure (`SsbFileTestError`, a missing binary) on one
    duplex hypothesis is recorded and the next is still tried, since the two
    are independent invocations over the same bytes, not a retry of the same
    hypothesis.

    Delegates to `cellscan.decoders.nr.plugin.search_mib` -- the same
    windowing loop and bandwidth gate `NrPlugin.decode()` runs, reused rather
    than re-implemented so the two paths cannot silently disagree. Only the
    result *shape* differs here: `ConfirmResult`/`ConfirmedMib` carry the
    provenance fields a Stage C row records (`should_confirm`'s gate, the
    PSS score it travelled with), which `NrPlugin` has no use for.
    """
    result = search_mib(
        data_path,
        sample_rate_hz=sample_rate_hz,
        capture_centre_hz=capture_centre_hz,
        ssb_freq_hz=ssb_freq_hz,
        ssb_scs_khz=ssb_scs_khz,
        window_duration_s=window_duration_s,
        duplex_candidates=duplex_candidates,
        binary=binary,
        native_windows=native_windows,
        native_binary=native_binary,
        **({"reduced_search": True} if reduced_search else {}),
        **({"ss_block_pattern": ss_block_pattern} if ss_block_pattern is not None else {}),
    )
    if not result.attempted:
        return ConfirmResult(
            attempted=False, cell_found=False,
            skip_reason=result.skip_reason, elapsed_s=result.elapsed_s,
            native=result.native, reduced=result.reduced, ss_block=result.ss_block,
        )
    if result.error is not None:
        return ConfirmResult(
            attempted=True, cell_found=False,
            error=result.error, duplex_tried=result.duplex_tried,
            n_windows_run=result.n_windows_run, elapsed_s=result.elapsed_s,
            native=result.native, reduced=result.reduced, ss_block=result.ss_block,
        )
    if not result.cell_found or result.mib is None or result.search is None:
        return ConfirmResult(
            attempted=True, cell_found=False,
            duplex_tried=result.duplex_tried,
            n_windows_run=result.n_windows_run, elapsed_s=result.elapsed_s,
            native=result.native, reduced=result.reduced, ss_block=result.ss_block,
        )

    mib = ConfirmedMib(
        pci=result.search.pci,
        sfn=result.mib.sfn,
        scs_khz=result.mib.subcarrier_spacing_common_khz,
        duplex=result.duplex_decoded,
        coreset0=result.mib.coreset_zero_index,
        search_space_zero_index=result.mib.search_space_zero_index,
        k_ssb=result.mib.k_ssb,
        dmrs_type_a_position=result.mib.dmrs_type_a_position,
        cell_barred=result.mib.cell_barred,
        intra_freq_reselection_allowed=result.mib.intra_freq_reselection_allowed,
        t_offset=result.search.t_offset,
        payload_hex=result.search.payload_hex,
    )
    return ConfirmResult(
        attempted=True, cell_found=True, mib=mib,
        duplex_tried=result.duplex_tried, window_index=result.window_index,
        n_windows_run=result.n_windows_run, elapsed_s=result.elapsed_s,
        native=result.native, reduced=result.reduced, ss_block=result.ss_block,
    )
