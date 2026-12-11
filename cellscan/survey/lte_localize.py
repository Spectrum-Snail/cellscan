# SPDX-License-Identifier: AGPL-3.0-or-later
"""M18 -- LTE Stage E offline localization and MIB preflight.

Promoted from `tools/lte_candidate_decode.py` and `tools/lte_candidate_pipeline.py`
(docs/SURVEY.md §9V.9-11, §9V.10's per-member scan design) so the live Stage E
dispatcher (`tools/survey_dispatch_capture.py`) does not depend on CLI-only
tooling for its own decode path -- CLAUDE.md's working agreement asks
production behaviour to live under `cellscan/`, not to be reached by
`importlib`-loading a script under `tools/`.

**Nothing here takes a hardware capture.** Every function reads IQ already on
disk -- Stage C's retained targeted-capture IQ (docs/SURVEY.md §4.10) -- and
runs one bounded, MIB-only `srsue` search per attempt. This is deliberately
narrower than a full decode: `cellscan/decoders/lte/plugin.py` needs SIB1's
80 ms repetition period and a 20 s dwell to reach PLMN/TAC/cell identity,
which the 0.25 s retained Stage C capture cannot give it. What a 0.25 s
capture *can* give a caller, cheaply, is whether a real, CRC-checked MIB is
transmitting at a candidate centre at all, and -- because the MIB carries the
true PRB count -- what bandwidth the eventual full-identity capture needs to
request instead of guessing it from Stage B's occupied-block estimate.

**Stage E now depends on the retained Stage C IQ surviving until Stage E
runs.** That IQ is captured under the `ambiguous` label
(`tools/survey_classify_capture.py::LABEL`) and therefore lands in
`raw_iq/ambiguous/` -- the exact directory the GUI's Stage 5 retained-IQ
cleanup dialog (docs/GUI.md, docs/ARCHITECTURE.md D33) is allowed to delete
from. A member whose `.sigmf-data` has been cleaned up, or that is missing
because a `--resume` picked up a session whose classification IQ was never
retained, is not a hard failure here -- see `iq_missing` below.
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cellscan.capture.gate import decode_rejection_reason
from cellscan.capture.sigmf import read_capture_result
from cellscan.decoders.lte.parsers import parse_found_cell
from cellscan.decoders.lte.srsue_runner import run_srsue
from cellscan.survey.classify import Subband, align_centre
from cellscan.survey.lte_statistics import LtePssEvidence, LtePssEvidenceCorrelator

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.survey.lte_localize")

# TS 36.101 Table 5.6-1's standard LTE sample rates. srsue's file source is
# handed one of these; nothing else is offered to it.
# tools/lte_candidate_decode.py's own LTE_SAMPLE_RATES_HZ, promoted verbatim.
LTE_SAMPLE_RATES_HZ = (
    1_920_000.0, 3_840_000.0, 7_680_000.0, 15_360_000.0, 23_040_000.0, 30_720_000.0,
)

# The rate a capture is reduced to when its own rate is not an LTE rate --
# 61.44 MS/s tile-style captures are the only case in practice.
FALLBACK_DECODE_RATE_HZ = 30_720_000.0

MIN_CLEARANCE_HZ = 1_920_000.0

# Cell search plus MIB only -- deliberately not `cellscan/decoders/lte/
# plugin.py`'s stop condition, which additionally waits for `"cellIdentity"`
# and needs SIB1's 20 s dwell.
STOP_MARKERS = ("Found Cell:",)

# docs/SURVEY.md §9V.10: every confirmed decode observed across three live
# sessions took 1.4-1.9 s. 15 s is an 8-11x margin over that, comfortably
# short of a full decode's 120 s budget, and cheap enough that scanning every
# member of a cluster remains far less costly than one long attempt each.
MEMBER_TIMEOUT_S = 15.0


class RejectedCaptureError(Exception):
    pass


def load_capture_window(meta_path: Path, window_s: float) -> tuple[np.ndarray, float, float]:
    """

    The production twin of `tools/survey_classify.py::load_window`: raises
    rather than calling `SystemExit`, since this runs inside the live Stage E
    dispatcher rather than a standalone CLI script.
    """
    result = read_capture_result(meta_path)
    reason = decode_rejection_reason(result)
    if reason is not None:
        raise RejectedCaptureError(f"{meta_path}: {reason}")

    fs = result.actual_rate_hz
    want = int(round(fs * window_s))
    iq = np.fromfile(result.data_path, dtype=np.complex64, count=want)
    if iq.size < want:
        raise RejectedCaptureError(
            f"{meta_path}: {iq.size} samples, wanted {want} for a {window_s}s window"
        )
    return iq, fs, result.actual_centre_hz


@dataclass(frozen=True)
class BestCaptureResult:
    """

    `iq`/`fs`/`tune_hz` are the already-loaded, already-`align_centre`'d
    samples behind `evidence` -- carried alongside it so `localize_candidate`
    does not re-read the same file a second time to baseband-mix it."""

    capture: dict[str, Any] | None
    evidence: LtePssEvidence | None
    missing_iq_files: tuple[str, ...] = ()
    iq: np.ndarray | None = None
    fs: float | None = None
    tune_hz: float | None = None


def best_capture(
    captures: list[dict[str, Any]], centre_hz: float, window_s: float
) -> BestCaptureResult:
    """The retained Stage C capture giving `centre_hz` the strongest LTE PSS
    evidence, chosen on the detector's own surrogate margin -- not on which
    covering capture has the most passband to spare (`tools/
    lte_candidate_decode.py`'s own finding: a 61.44 MS/s tile capture holds
    any narrow carrier comfortably and is the *weakest* look at it, because
    its gain was set for a 49 MHz span).

    `capture is None` with `missing_iq_files` empty is the offline tool's
    `no_capture` outcome: nothing on disk has geometric clearance for this
    candidate at all. `capture is None` with `missing_iq_files` non-empty
    means at least one covering capture existed in the manifest but its IQ
    is gone -- the `iq_missing` outcome.
    """
    best, best_score, best_evidence = None, -np.inf, None
    missing: list[str] = []
    for c in captures:
        if c.get("error") or not c.get("meta_path"):
            continue
        half = c["sample_rate_hz"] * 0.8 / 2.0
        if half - abs(centre_hz - c["tune_hz"]) < MIN_CLEARANCE_HZ:
            continue
        meta_path = Path(c["meta_path"])
        data_path = meta_path.with_suffix(".sigmf-data")
        if not data_path.is_file():
            logger.warning(
                "%.3f MHz: retained IQ missing for capture %s (%s) -- deleted "
                "by GUI Stage 5 cleanup, or absent on --resume",
                centre_hz / 1e6, c.get("capture_id"), data_path,
            )
            missing.append(str(data_path))
            continue
        try:
            iq, fs, actual = load_capture_window(meta_path, window_s)
        except RejectedCaptureError as exc:
            logger.warning("%.3f MHz: %s", centre_hz / 1e6, exc)
            continue
        iq, tune = align_centre(iq, fs, actual)
        evidence = LtePssEvidenceCorrelator(iq, fs).evidence(centre_hz, tune, window_s)
        if evidence is None:
            continue
        # On the surrogate margin, not peak-to-floor -- docs/SURVEY.md
        # §9V.9: the margin is the statistic that fires, and a wide tile
        # capture the detector never fired on can still read a higher
        # peak-to-floor while scoring a lower margin.
        if evidence.margin_db > best_score:
            best, best_score, best_evidence = c, evidence.margin_db, evidence
            best_iq, best_fs, best_tune = iq, fs, tune
    if best is None:
        return BestCaptureResult(capture=None, evidence=None, missing_iq_files=tuple(missing))
    return BestCaptureResult(
        capture=best, evidence=best_evidence, missing_iq_files=tuple(missing),
        iq=best_iq, fs=best_fs, tune_hz=best_tune,
    )


@dataclass(frozen=True)
class LocalizationResult:
    """One candidate centre's offline localization + MIB preflight attempt.

    `outcome` is one of `"cell_found"`, `"no_mib"`, `"timeout"`,
    `"no_capture"`, `"iq_missing"`, `"off_grid"`, or `"srsue_error"`. Only
    `"cell_found"` is success -- every other value is a recorded reason, per
    CLAUDE.md rule 8, never a silent absence.
    """

    centre_hz: float
    outcome: str
    capture_id: str | None = None
    pci: int | None = None
    n_prb: int | None = None
    detector_margin_db: float | None = None
    pci_mod_3: int | None = None
    resolved_n_id_2: int | None = None
    n_id_2_agrees: bool | None = None
    """None when no detector evidence was available to check against (should
    not happen once `outcome == "cell_found"`, since a MIB implies a covering
    capture was localized against). False is a recorded disagreement, never
    a rejection -- CLAUDE.md rule 8 / this module's own instruction: PCI mod
    3 vs. the resolved N_ID^(2) is a cross-check, not a gate."""
    elapsed_s: float | None = None
    missing_iq_files: tuple[str, ...] = field(default_factory=tuple)


def localize_candidate(
    centre_hz: float,
    captures: list[dict[str, Any]],
    window_s: float,
    *,
    timeout_s: float = MEMBER_TIMEOUT_S,
) -> LocalizationResult:
    """

    Never takes a hardware capture and never raises for an expected failure
    -- every outcome above is returned, not thrown, so a caller can attempt
    every member of a cluster without a `try`/`except` around each one.
    """
    bc = best_capture(captures, centre_hz, window_s)
    if bc.capture is None:
        outcome = "iq_missing" if bc.missing_iq_files else "no_capture"
        return LocalizationResult(
            centre_hz=centre_hz, outcome=outcome, missing_iq_files=bc.missing_iq_files,
        )

    capture, evidence = bc.capture, bc.evidence
    assert bc.iq is not None and bc.fs is not None and bc.tune_hz is not None
    iq, fs, tune = bc.iq, bc.fs, bc.tune_hz

    if fs in LTE_SAMPLE_RATES_HZ:
        decode_rate = fs
        t = np.arange(len(iq), dtype=np.float64) / fs
        baseband = (iq * np.exp(-2j * np.pi * (centre_hz - tune) * t)).astype(np.complex64)
    else:
        decode_rate = FALLBACK_DECODE_RATE_HZ
        try:
            baseband = Subband(iq, fs).extract(centre_hz - tune, decode_rate)
        except ValueError as exc:
            logger.warning("%.3f MHz: %s", centre_hz / 1e6, exc)
            return LocalizationResult(
                centre_hz=centre_hz, outcome="off_grid", capture_id=capture.get("capture_id"),
                missing_iq_files=bc.missing_iq_files,
            )

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cellscan-lte-localize-") as tmp:
        data_path = Path(tmp) / f"cand_{int(centre_hz)}.sigmf-data"
        baseband.astype(np.complex64).tofile(data_path)
        try:
            text = run_srsue(data_path, decode_rate, timeout_s=timeout_s, stop_markers=STOP_MARKERS)
        except Exception as exc:                          # noqa: BLE001
            logger.error("%.3f MHz: srsue failed: %s", centre_hz / 1e6, exc)
            return LocalizationResult(
                centre_hz=centre_hz, outcome="srsue_error", capture_id=capture.get("capture_id"),
                missing_iq_files=bc.missing_iq_files,
            )
    elapsed = time.monotonic() - started
    cell = parse_found_cell(text)

    if cell is None:
        # D18: against a file source srsue never exits cleanly on its own --
        # at EOF it repeats "Error receiving samples" until killed -- so a
        # search that finds nothing runs to (very close to) the full
        # timeout budget in practice. Distinguishing "timeout" from "no_mib"
        # on elapsed time is the only signal run_srsue()'s text-blob
        # interface exposes without widening that function's contract.
        outcome = "timeout" if elapsed >= scaled(timeout_s) - 0.5 else "no_mib"
        return LocalizationResult(
            centre_hz=centre_hz, outcome=outcome, capture_id=capture.get("capture_id"),
            detector_margin_db=evidence.margin_db if evidence else None,
            elapsed_s=round(elapsed, 1), missing_iq_files=bc.missing_iq_files,
        )

    # TS 36.211 §6.11: PCI = 3*N_ID^(1) + N_ID^(2), so pci % 3 must equal the
    # detector's resolved N_ID^(2) -- a check no correlation score can
    # imitate (docs/SURVEY.md §9V.9). Recorded as a disagreement, never a
    # rejection: this module's own instruction is "record disagreement as a
    # warning ... never let it reject a member."
    pci_mod_3 = cell.pci % 3
    n_id_2_agrees = (pci_mod_3 == evidence.resolved_n_id_2) if evidence else None
    return LocalizationResult(
        centre_hz=centre_hz, outcome="cell_found", capture_id=capture.get("capture_id"),
        pci=cell.pci, n_prb=cell.prb,
        detector_margin_db=evidence.margin_db if evidence else None,
        pci_mod_3=pci_mod_3,
        resolved_n_id_2=evidence.resolved_n_id_2 if evidence else None,
        n_id_2_agrees=n_id_2_agrees,
        elapsed_s=round(elapsed, 1), missing_iq_files=bc.missing_iq_files,
    )


# ---------------------------------------------------------------------------
# Confirmed-carrier suppression
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfirmedLteCarrier:
    """One LTE carrier Stage E has confirmed via a parsed MIB this run.

    `centre_hz`/`bandwidth_hz` are the localized centre and the MIB-derived
    bandwidth -- never Stage B's guess. A carrier counts as confirmed only on
    a parsed MIB (Phase 1 success); a `CellReport` with
    `confidence="unverified"` never adds one.
    """

    centre_hz: float
    bandwidth_hz: float
    pci: int | None

    @property
    def low_hz(self) -> float:
        return self.centre_hz - self.bandwidth_hz / 2.0

    @property
    def high_hz(self) -> float:
        return self.centre_hz + self.bandwidth_hz / 2.0


def confirmed_span_covering(
    confirmed: list[ConfirmedLteCarrier], centre_hz: float
) -> ConfirmedLteCarrier | None:
    """The confirmed carrier whose span strictly contains `centre_hz`, or
    `None`.

    Strict containment only: a candidate exactly on a span edge
    (`Fc - B/2` or `Fc + B/2`) is treated as potentially adjacent, never as a
    duplicate -- confirming an 800 MHz/10 MHz carrier must suppress its own
    799.4-800.7 MHz duplicate hypotheses without touching a separate cluster
    at 810 MHz (docs/ROADMAP.md M19's worked example).
    """
    for carrier in confirmed:
        if carrier.low_hz < centre_hz < carrier.high_hz:
            return carrier
    return None
