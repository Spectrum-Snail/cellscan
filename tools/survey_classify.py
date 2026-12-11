#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the four classifiers over a targeted-capture session.

Offline. `tools/survey_classify_capture.py` takes the captures; this reads
them back, generates Stage B's hypotheses for each block, and classifies every
distinct (technology, centre) pair. No hardware.

**Why (technology, centre) and not (hypothesis).** A hypothesis is a
(technology, band, raster index, bandwidth) tuple. The detectors operate on
technology and centre, so each distinct pair is tested once and its result is
shared by matching hypotheses.

Optional audit centres can be supplied in a local JSON file named by
`CELLSCAN_AUDIT_CONFIG`. It may contain `known_carriers_hz` and
`negative_controls_hz` objects keyed by frequency in Hz. No site-specific
audit data is bundled by default.

Usage:
    python tools/survey_classify.py --session-dir survey_out/SESSION
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict
from typing import Any, Callable
from pathlib import Path

import numpy as np

from cellscan.capture.sigmf import read_capture_result
from cellscan.model.nr_constants import NR_DL_BANDS, SS_BLOCK_PATTERN_SEARCHABLE
from cellscan.survey.classify import (
    ANALYSIS_WINDOW_S,
    GSM_WINDOW_S,
    WCDMA_SUBBAND_RATE_HZ,
    WCDMA_WINDOW_S,
    CandidateClassification,
    ClassifierScore,
    Subband,
    align_centre,
    classify_gsm,
    classify_lte,
    classify_lte_cellsearch,
    classify_nr,
    classify_nr_confirmed,
    classify_wcdma,
    classify_wcdma_confirmed,
    decide,
)
from cellscan.survey.hypotheses import (
    FR1_SSB_SCS_KHZ,
    ChannelHypothesis,
    Technology,
    blocks_from_jsonl,
    hypotheses_for_blocks,
    stitch_blocks,
)
from cellscan.survey import block_timeline, cpu_policy, lte_cellsearch, nr_confirm, wcdma_confirm
from cellscan.survey.lte_pss import LtePssCorrelator
from cellscan.survey.targeted import productive_blocks

logger = logging.getLogger("cellscan.survey.classify_run")

# Optional operator-supplied audit frequencies. The JSON file stays local and
# outside the source tree; the public defaults carry no site truth data.
def _audit_config() -> tuple[dict[float, str], dict[float, str]]:
    path = os.environ.get("CELLSCAN_AUDIT_CONFIG")
    if not path:
        return {}, {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return (
        {float(k): str(v) for k, v in data.get("known_carriers_hz", {}).items()},
        {float(k): str(v) for k, v in data.get("negative_controls_hz", {}).items()},
    )


KNOWN_CARRIERS_HZ, NEGATIVE_CONTROLS_HZ = _audit_config()


# Audit frequencies stay in the searched set; tags let reports distinguish
# them from raster-only candidates.
AUDIT_TAG_KNOWN_CARRIER = "known_carrier"
AUDIT_TAG_NEGATIVE_CONTROL = "negative_control"


def audit_tags_for(freq_hz: float) -> list[str]:
    """Which audit lists (`KNOWN_CARRIERS_HZ`, `NEGATIVE_CONTROLS_HZ`) a
    candidate centre belongs to, matched the way `classify_capture` merges
    them (`round(freq, 3)`). Empty for a raster-only candidate. Pure; it
    changes nothing about what is searched.
    """
    key = round(float(freq_hz), 3)
    tags: list[str] = []
    if any(round(f, 3) == key for f in KNOWN_CARRIERS_HZ):
        tags.append(AUDIT_TAG_KNOWN_CARRIER)
    if any(round(f, 3) == key for f in NEGATIVE_CONTROLS_HZ):
        tags.append(AUDIT_TAG_NEGATIVE_CONTROL)
    return tags


def load_window(meta_path: Path, window_s: float) -> tuple[np.ndarray, float, float]:
    """Read `window_s` of a capture, enforcing CLAUDE.md rule 3's gate.

    Repeated here rather than trusted from the capture manifest because this
    tool can be pointed at any session directory, including one produced by
    something other than `survey_classify_capture.py`.
    """
    result = read_capture_result(meta_path)
    if not result.rate_verified:
        raise SystemExit(f"{meta_path}: ota:actual_rate_verified is false")
    if not result.quality_passed:
        raise SystemExit(f"{meta_path}: ota:quality_passed is false")
    if result.dropped_sample_count:
        raise SystemExit(
            f"{meta_path}: ota:dropped_sample_count is {result.dropped_sample_count}"
        )
    if result.stream_unstable:
        raise SystemExit(f"{meta_path}: ota:stream_unstable is true")

    fs = result.actual_rate_hz
    want = int(round(fs * window_s))
    iq = np.fromfile(result.data_path, dtype=np.complex64, count=want)
    if iq.size < want:
        raise SystemExit(
            f"{meta_path}: {iq.size} samples, wanted {want} for a {window_s}s window"
        )
    return iq, fs, result.actual_centre_hz


def _centres_by_technology(
    hypotheses: list[ChannelHypothesis],
) -> dict[str, dict[float, list[ChannelHypothesis]]]:
    """Distinct centres per technology, each keeping the hypotheses it answers."""
    out: dict[str, dict[float, list[ChannelHypothesis]]] = {}
    for h in hypotheses:
        centre = round(h.centre_hz, 3)
        out.setdefault(h.technology.value, {}).setdefault(centre, []).append(h)
    return out


def _nr_row_pattern(matching_hyps: list[ChannelHypothesis], freq_hz: float, scs_khz: int) -> str | None:
    """The SS block pattern (D81) the band rows give one NR candidate (centre, SCS):
    carried by the hypotheses from nr_constants.py's TS 38.104 Table 5.4.3.3-1 row.
    `None` when there is no hypothesis (an `extra_centres` entry) or the row carries
    none the search can configure (the "unknown" fallback), which leaves it to the
    SCS (`SS_BLOCK_PATTERN_FOR_SCS`). Two different patterns for one (centre, SCS) is
    an error, not a choice (rule 8)."""
    patterns = {h.extra.get("ss_block_pattern") for h in matching_hyps} & set(SS_BLOCK_PATTERN_SEARCHABLE)
    if len(patterns) > 1:
        raise ValueError(
            f"NR candidate {freq_hz / 1e6:.3f} MHz at {scs_khz} kHz carries conflicting "
            f"SS block patterns {sorted(patterns)} from its band rows"
        )
    return next(iter(patterns)) if patterns else None


def classify_capture(
    capture: dict,
    hypotheses: list[ChannelHypothesis],
    extra_centres: tuple[float, ...] = (),
    technologies: frozenset[str] | None = None,
    nr_native_windows: bool = False,
    nr_reduced_search: bool = False,
) -> tuple[list[dict], dict[str, float]]:
    """Classify one block's capture. Returns (rows, per-classifier seconds).

    ``nr_reduced_search`` (M32, docs/ARCHITECTURE.md D77; default off,
    experimental) is passed to Stage C's NR confirmer only: reduced-first
    windows and the R1a/R1b hypothesis skips, with a recorded full-search
    fallback. It needs ``nr_native_windows`` for its per-window evidence.

    ``nr_native_windows`` (M29, docs/ARCHITECTURE.md D73; default off) is
    passed to Stage C's NR confirmer only: each (SCS, duplex) hypothesis's
    windows then run in one `tools/nr_ssb_windows_file` process, falling back
    to the stock `ssb_file_test` path per hypothesis with the reason recorded.

    ``technologies``, when given, restricts which of the four classifiers run
    at all -- a GUI/CLI operator asking to inspect only certain bands against
    only certain technologies (e.g. NR-only). It narrows which classifiers
    are invoked, never which of their answers is kept: a candidate whose
    energy belongs to an excluded technology still ends up
    ``energy_no_match``/``unclassified`` exactly as it would if that
    technology's classifier had run and not fired, per CLAUDE.md's survey
    non-goal (no compensating for a decoder, no new outcome kind).
    """
    meta_path = Path(capture["meta_path"])
    iq, fs, actual_centre = load_window(meta_path, ANALYSIS_WINDOW_S)
    iq, centre = align_centre(iq, fs, actual_centre)

    if technologies is not None:
        hypotheses = [h for h in hypotheses if h.technology.value in technologies]

    by_tech = _centres_by_technology(hypotheses)
    for freq in extra_centres:
        for tech in Technology:
            if technologies is not None and tech.value not in technologies:
                continue
            by_tech.setdefault(tech.value, {}).setdefault(round(float(freq), 3), [])

    cost = {t.value: 0.0 for t in Technology}
    scores: dict[float, list[ClassifierScore]] = {}

    def add(centre_hz: float, score: ClassifierScore | None) -> None:
        if score is not None:
            scores.setdefault(centre_hz, []).append(score)

    subband = Subband(iq, fs)

    # -- LTE: a raster cell search per candidate centre, gated on a confirmed
    # MIB (docs/LTE_CELLSEARCH.md, D38). The PSS correlator is a diagnostic
    # score carried in the row, nothing more -- and since the 2026-09-25
    # operator decision (Phase 2 of the survey speed plan) it is *lazy*: it
    # is only built and run for centres where the cell search already found
    # a CRC-valid MIB. Its margin is only ever consumed downstream for a
    # confirmed row, as an LTE dispatch tie-break
    # (tools/survey_dispatch_capture.py:1096 `dispatch_lte_localized_group`,
    # :1301 `dispatch_lte_cluster`), so an unconfirmed centre no longer pays
    # for it; `decide()` never looks at an undetected score's margin either
    # (cellscan/survey/classify.py `decide()` filters every ranking on
    # `s.detected`, which for an LTE cellsearch score is always
    # `result.cell_found` -- see classify_lte_cellsearch), so skipping the
    # correlator here cannot change a classified/dispatched row. The cell
    # search runs first so this stage knows which centres to skip; the
    # centres run serially here: this function already runs one capture per
    # worker process (main()/run_incremental()), which is the parallelism.
    lte_centres = sorted(by_tech.get(Technology.LTE.value, {}))
    if lte_centres:
        started = time.monotonic()
        cs_iq, cs_fs, cs_centre = lte_cellsearch.load_capture_iq(
            meta_path, lte_cellsearch.DEFAULT_WINDOW_S
        )
        searched = lte_cellsearch.scan_iq(
            cs_iq, cs_fs, cs_centre, lte_centres,
            capture_index=capture.get("index"), capture_id=capture.get("capture_id"),
        )
        del cs_iq
        confirmed_freqs = [
            freq for freq, result in zip(lte_centres, searched) if result.cell_found
        ]
        pss_scores: dict[float, ClassifierScore | None] = {}
        if confirmed_freqs:
            correlator = LtePssCorrelator(iq, fs)
            pss_scores = {
                freq: classify_lte(correlator, freq, centre) for freq in confirmed_freqs
            }
        for freq, result in zip(lte_centres, searched):
            add(
                freq,
                classify_lte_cellsearch(
                    pss_scores.get(freq), result, pss_attempted=freq in pss_scores
                ),
            )
        cost[Technology.LTE.value] += time.monotonic() - started

    # -- NR: the M11 correlator takes the whole candidate list at once, then
    # the top nr_confirm.NR_CONFIRM_TOP_K PSS-shaped candidates per (SCS)
    # pool in this block -- ranked by margin, gated only by the permissive
    # peak-to-floor pre-screen, no margin *cutoff* -- are handed to
    # `ssb_file_test` over this block's own retained IQ
    # (`cellscan/survey/nr_confirm.py`, mirroring docs/SURVEY.md §9V.8's LTE
    # weak-tier fix). The decoder's CRC, not the correlator's margin, becomes
    # the verdict for whichever candidates were confirmed -- the same D38/D41
    # pattern LTE and WCDMA already use below. The correlator's score and
    # margin still travel in every row as diagnostics, confirmed or not.
    nr_centres = sorted(by_tech.get(Technology.NR.value, {}))
    if nr_centres:
        started = time.monotonic()
        # One GSCN per centre is enough: the detector's answer depends on the
        # frequency and the spacing, not on which band's raster proposed it.
        #
        # The SCS(s) to *test* are restricted per candidate, though (task C,
        # 2026-09-15 survey redesign): every Stage B hypothesis already
        # carries the exact TS 38.104 Table 5.4.3.3-1 SSB subcarrier spacing
        # its own band/raster row specifies
        # (cellscan/survey/hypotheses.py::_nr_ss_raster_rows,
        # extra["ssb_scs_khz"], sourced from cellscan/model/nr_constants.py's
        # GscnRasterEntry), so a candidate is tested only at the SCS value(s)
        # some matching band's raster actually lists for it, rather than
        # blanket-testing 15 and 30 kHz for every GSCN regardless of band.
        # Candidates that end up needing the same SCS set are batched into
        # one classify_nr call so the correlator's reference banks are still
        # shared across them, exactly as before this change. A candidate
        # with no hypotheses at all (an `extra_centres` entry, not proposed
        # by any band's raster) keeps the full default -- nothing here says
        # which SCS to expect, so nothing is excluded.
        groups: dict[tuple[int, ...], list[tuple[int, float]]] = {}
        for freq in nr_centres:
            hyps = by_tech[Technology.NR.value][freq]
            gscn = hyps[0].raster_index if hyps else -1
            scs_set = sorted({
                h.extra["ssb_scs_khz"] for h in hyps if "ssb_scs_khz" in h.extra
            })
            scs_key = tuple(scs_set) if scs_set else FR1_SSB_SCS_KHZ
            groups.setdefault(scs_key, []).append((gscn, freq))
        raw_scores: dict[float, list[ClassifierScore]] = {}
        for scs_khz_list, candidates in groups.items():
            for score in classify_nr(iq, fs, centre, candidates, scs_khz_list=scs_khz_list):
                raw_scores.setdefault(round(score.detail["ssb_freq_hz"], 3), []).append(score)

        # Rank each (SCS) pool in this block by surrogate margin and confirm
        # only the top NR_CONFIRM_TOP_K -- nr_confirm.NR_CONFIRM_TOP_K's own
        # docstring has the measured cost (every real PSS score clears the
        # peak-to-floor pre-screen, so without this every candidate a
        # block's raster proposes would be confirmed) and the recall this
        # costs on the historic data (none, measured). `extra_centres`
        # candidates (no Stage B hypothesis at all -- the known-carrier and
        # negative-control list) are exempt: they are a small, fixed,
        # always-audited set, not part of a block's raster-driven pool.
        pools: dict[int, list[tuple[float, ClassifierScore]]] = {}
        for freq, freq_scores in raw_scores.items():
            has_hypothesis = bool(by_tech.get(Technology.NR.value, {}).get(freq))
            if not has_hypothesis:
                continue
            for score in freq_scores:
                pools.setdefault(score.detail["scs_khz"], []).append((freq, score))
        ranked_in: set[tuple[float, int]] = set()
        for scs_khz, entries in pools.items():
            entries.sort(key=lambda fs: fs[1].surrogate_margin_db, reverse=True)
            for freq, score in entries[:nr_confirm.NR_CONFIRM_TOP_K]:
                ranked_in.add((freq, scs_khz))

        # Confirmation reads the block's own whole retained file, not the
        # in-memory ANALYSIS_WINDOW_S slice `iq` above was truncated to --
        # docs/NR_DECODER.md §4.6's windowing recipe needs whatever dwell the
        # block actually has. Cheap: only the .sigmf-meta header is read.
        nr_capture = read_capture_result(meta_path)
        for freq, freq_scores in raw_scores.items():
            for score in freq_scores:
                scs_khz = score.detail["scs_khz"]
                # Duplex to try comes from the candidate's own hypotheses --
                # a GSCN can sit in more than one band with different duplex
                # (GSCN 6648 in both n7 FDD and n41 TDD, docs/NR_DECODER.md
                # §2.7), and nothing here decides between them; both are
                # tried and whichever decodes is what the row records (D81:
                # for a Case A hypothesis the duplex labels are one search,
                # so only the first label runs; the others are recorded as
                # covered). An extra_centres candidate (no hypotheses at all)
                # falls back to nr_confirm's own default order.
                matching_hyps = [
                    h for h in by_tech.get(Technology.NR.value, {}).get(freq, [])
                    if h.extra.get("ssb_scs_khz") == scs_khz
                ]
                duplex_candidates = tuple(dict.fromkeys(
                    NR_DL_BANDS[int(h.band[1:])].duplex.value.lower()
                    for h in matching_hyps
                ))
                # D81: the SS block pattern the band rows give this (centre, SCS).
                row_pattern = _nr_row_pattern(matching_hyps, freq, scs_khz)
                ok, why_not = nr_confirm.should_confirm(score)
                if ok and matching_hyps and (freq, scs_khz) not in ranked_in:
                    ok, why_not = False, (
                        f"ranked outside the top {nr_confirm.NR_CONFIRM_TOP_K} "
                        "candidates by surrogate margin for this block/SCS"
                    )
                if ok:
                    confirmation = nr_confirm.confirm(
                        nr_capture.data_path,
                        sample_rate_hz=nr_capture.actual_rate_hz,
                        capture_centre_hz=nr_capture.actual_centre_hz,
                        ssb_freq_hz=freq,
                        ssb_scs_khz=scs_khz,
                        **({"native_windows": True} if nr_native_windows else {}),
                        **({"reduced_search": True} if nr_reduced_search else {}),
                        **({"ss_block_pattern": row_pattern} if row_pattern is not None else {}),
                        **(
                            {"duplex_candidates": duplex_candidates}
                            if duplex_candidates else {}
                        ),
                    )
                else:
                    confirmation = nr_confirm.ConfirmResult(
                        attempted=False, cell_found=False, skip_reason=why_not
                    )
                add(freq, classify_nr_confirmed(score, confirmation))
        cost[Technology.NR.value] += time.monotonic() - started

    # -- WCDMA: the M12 correlator wants its own baseband per candidate, and
    # since M17 its own window too (classify.WCDMA_WINDOW_S). The window is
    # longer than ANALYSIS_WINDOW_S for the same kind of reason GSM's is: the
    # 15-slot consecutive-run clause needs slots to count them in, and the
    # decoder's own detection chain needs 21 radio frames. It costs no
    # hardware time -- Stage C already dwells 250 ms.
    #
    # The verdict is then the *decoder's*, not the correlator's
    # (cellscan/survey/wcdma_confirm.py, ARCHITECTURE.md D41), exactly as
    # LTE's became the cell search's in D38. The correlator still runs and its
    # score still travels in the row; it now selects which candidates are
    # worth confirming instead of deciding them.
    wcdma_centres = sorted(by_tech.get(Technology.WCDMA.value, {}))
    if wcdma_centres:
        started = time.monotonic()
        try:
            w_iq, w_fs, w_actual = load_window(meta_path, WCDMA_WINDOW_S)
        except SystemExit as exc:
            # A block captured with less than WCDMA_WINDOW_S of IQ is not a
            # reason to lose the carrier: fall back to the shared window and
            # say so in the row, rather than silently dropping the candidate
            # (CLAUDE.md rule 8).
            logger.warning("wcdma window fallback to %.3f s: %s", ANALYSIS_WINDOW_S, exc)
            w_iq, w_fs, w_centre = iq, fs, centre
            w_subband, w_short = subband, True
        else:
            w_iq, w_centre = align_centre(w_iq, w_fs, w_actual)
            w_subband, w_short = Subband(w_iq, w_fs), False
        for freq in wcdma_centres:
            try:
                # Extracted once (M34, D79): the pre-screen and, if it goes
                # on, the confirmation read the same array. The extraction
                # stays inside this `try`, so an off-bin centre is skipped
                # exactly as it was when classify_wcdma extracted it itself.
                band = w_subband.extract(freq - w_centre, WCDMA_SUBBAND_RATE_HZ)
                score = classify_wcdma(w_subband, freq, w_centre, baseband=band)
            except ValueError as exc:
                logger.warning("wcdma at %.3f MHz: %s", freq / 1e6, exc)
                continue
            ok, why_not = wcdma_confirm.should_confirm(score)
            if ok:
                confirmation = wcdma_confirm.confirm(band, WCDMA_SUBBAND_RATE_HZ)
                del band
            else:
                del band
                confirmation = wcdma_confirm.ConfirmResult(
                    attempted=False, cell_found=False, skip_reason=why_not
                )
            confirmed = classify_wcdma_confirmed(score, confirmation)
            if w_short:
                confirmed.detail["window_s"] = ANALYSIS_WINDOW_S
                confirmed.detail["window_truncated"] = True
            else:
                confirmed.detail["window_s"] = WCDMA_WINDOW_S
            add(freq, confirmed)
        if not w_short:
            del w_subband, w_iq
        cost[Technology.WCDMA.value] += time.monotonic() - started

    # -- GSM: cheap, but it wants a longer window than the other three, so it
    # gets its own -- 250 ms holds five FCCH bursts where 100 ms holds two.
    gsm_centres = sorted(by_tech.get(Technology.GSM.value, {}))
    if gsm_centres:
        started = time.monotonic()
        gsm_iq, gsm_fs, gsm_actual = load_window(meta_path, GSM_WINDOW_S)
        gsm_iq, gsm_centre = align_centre(gsm_iq, gsm_fs, gsm_actual)
        gsm_subband = Subband(gsm_iq, gsm_fs)
        for freq in gsm_centres:
            try:
                add(freq, classify_gsm(gsm_subband, freq, gsm_centre))
            except ValueError as exc:
                logger.warning("gsm at %.3f MHz: %s", freq / 1e6, exc)
        cost[Technology.GSM.value] += time.monotonic() - started

    rows = []
    for freq in sorted(scores):
        verdict = decide(freq, scores[freq])
        lte_detail = next(
            (s.detail["cellsearch"] for s in verdict.scores
             if s.technology == Technology.LTE.value and "cellsearch" in s.detail),
            None,
        )
        hyps = [
            h
            for tech in by_tech
            for h in by_tech[tech].get(freq, [])
        ]
        rows.append(
            {
                "capture_index": capture["index"],
                "capture_id": capture["capture_id"],
                "block_low_hz": capture["block_low_hz"],
                "block_high_hz": capture["block_high_hz"],
                "tune_hz": capture["tune_hz"],
                "sample_rate_hz": capture["sample_rate_hz"],
                "centre_hz": freq,
                "n_hypotheses": len(hyps),
                "hypothesis_technologies": sorted({h.technology.value for h in hyps}),
                # M26: [] for a raster-only candidate; otherwise which audit
                # list(s) injected this frequency. A row can carry a tag and
                # also have raster hypotheses (`n_hypotheses` > 0).
                "audit_tag": audit_tags_for(freq),
                "outcome": verdict.outcome.value,
                "technology": verdict.technology,
                "margin_db": verdict.margin_db,
                "runner_up": verdict.runner_up,
                "runner_up_margin_db": verdict.runner_up_margin_db,
                "scores": [asdict(s) for s in verdict.scores],
                # The cell search's identity for an LTE-classified centre
                # (pci, n_rb, cfo_hz, peak, psr, and every decoded cell);
                # None for every other outcome.
                "detail": (
                    lte_detail
                    if verdict.outcome.value == "classified" and verdict.technology == Technology.LTE.value
                    else None
                ),
            }
        )
    return rows, cost


def require_lte_helper(technologies: frozenset[str] | None) -> None:
    """Refuse to start Stage C without the cell-search helper when LTE runs.

    Without this, every LTE centre would record a helper error and classify
    as nothing -- a survey that silently loses LTE (CLAUDE.md rule 8).
    Called by `main()` and, before any hardware stage, by
    `cellscan/cli.py::_run_survey`; `run_incremental()` does not repeat it,
    because by then Stage C's capture thread is already running.
    """
    if technologies is not None and Technology.LTE.value not in technologies:
        return
    helper = lte_cellsearch.helper_path()
    if not helper.is_file():
        raise SystemExit(
            f"{helper} not found: LTE Stage C needs tools/lte_cellsearch_file -- "
            "run scripts/build_lte_cellsearch_file.sh (docs/LTE_CELLSEARCH.md)"
        )


# M16 task 5. Each capture's classification is genuinely independent before
# this was parallelized -- confirmed by inspection, not assumed: classify_capture()
# only ever reads its own capture's .sigmf-data (never another capture's),
# builds fresh Subband/LtePssCorrelator objects per call, and every
# module-level name in cellscan/survey/classify.py this file touches
# (ANALYSIS_WINDOW_S, WCDMA_CFO_GRID_HZ, the detection_thresholds registry,
# etc.) is read-only constant data, never written to by a classifier call.
# There is no cache, no counter, no accumulator shared across captures.
def _worker_init() -> None:
    """Runs once per worker process, before any capture is classified.

    Caps every common BLAS/OpenMP thread pool at 1: each worker already IS
    the unit of parallelism (one process per capture), so a BLAS call
    spawning its own N threads inside a worker would oversubscribe the same
    cores the process pool is already using. Using the "spawn" start method
    (see main()) rather than the Linux default "fork" is what makes setting
    these env vars here actually take effect -- a forked child can inherit
    an already-initialized BLAS thread pool from the parent, where these
    vars would be read too late; a spawned child re-imports numpy fresh,
    after this function has already set them.

    Measured 2026-09-03 (see the worker_count comment in main()): this alone
    was NOT enough to make more workers = more throughput. The classifiers'
    hot path is FFT (pocketfft, single-threaded, never touches BLAS), and
    running many large-array FFTs at once turned out to be
    memory-bandwidth/cache-bound well before 32 workers ran out of cores.
    This function still guards against a real, separate risk -- some other
    numpy/scipy call in the classifier path legitimately going through BLAS
    -- it just isn't the reason the default worker count is 8 and not
    os.cpu_count().
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    # docs/ARCHITECTURE.md D59: classify workers (and the helper processes
    # they spawn, which inherit the mask) run on the E-cores. Honours
    # CELLSCAN_CPU_POLICY, exported by `cellscan survey --cpu-policy`.
    cpu_policy.apply_worker_policy(cpu_policy.ROLE_CLASSIFY)


def _classify_one(
    capture: dict,
    hypotheses: list[ChannelHypothesis],
    here: tuple[float, ...],
    technologies: frozenset[str] | None,
    nr_native_windows: bool = False,
    nr_reduced_search: bool = False,
) -> tuple[list[dict], dict[str, float]]:
    """Top-level (picklable) wrapper around classify_capture, for
    ProcessPoolExecutor.map -- a bound method or closure can't be pickled
    across the spawn boundary, a plain module-level function can.
    """
    if nr_reduced_search:
        return classify_capture(
            capture, hypotheses, here, technologies,
            nr_native_windows=nr_native_windows, nr_reduced_search=True,
        )
    if nr_native_windows:
        return classify_capture(
            capture, hypotheses, here, technologies, nr_native_windows=True
        )
    return classify_capture(capture, hypotheses, here, technologies)


def _classify_one_timed(*args: Any, **kwargs: Any):
    """`_classify_one` plus the worker's own UTC start and finish stamps (M30,
    D75): `((rows, cost), started_utc, finished_utc)`. The stamps are taken in
    the worker so they measure the work itself, not the parent's polling
    delay. `_classify_one` is unchanged and still what direct callers use."""
    started = block_timeline.utc_now_text()
    result = _classify_one(*args, **kwargs)
    return result, started, block_timeline.utc_now_text()


# How far outside a capture's block an `extra_centres` entry may sit and
# still be attached to it. Pre-existing slack (unchanged by the 2026-09-18
# block split), not spec-derived: it lets a known carrier just past a block
# edge still be classified from that block's capture.
EXTRA_CENTRE_SLACK_HZ = 1_000_000.0


def extra_centre_owners(
    productive: list[tuple], extra: tuple[float, ...],
) -> dict[float, int]:
    """Which single block capture each `extra_centres` entry is classified in.

    `cellscan.survey.targeted.productive_blocks` can split one wide Stage B
    block into capture windows whose *spans* overlap (each hypothesis centre
    lands in exactly one window, but a window must hold whole occupied
    extents, so neighbours share spectrum). Attaching an extra centre to
    every window within `EXTRA_CENTRE_SLACK_HZ` then classified a known NR
    carrier three times over in one live sweep
    (D34), and handed Stage E a window with no NR
    hypothesis at that centre. So each centre gets one owner, chosen among
    windows satisfying the slack rule: first the window whose own hypothesis
    list contains that exact centre (any technology; lowest index), else the
    window whose midpoint is nearest (lowest index on a tie). Computed from
    `productive` alone -- capture index == productive index for kind
    "block" -- so it does not depend on manifest arrival order. A centre
    within slack of no window is absent.
    """
    owners: dict[float, int] = {}
    for f in extra:
        covering = [
            i for i, (block, _hyps) in enumerate(productive)
            if block.low_hz - EXTRA_CENTRE_SLACK_HZ <= f <= block.high_hz + EXTRA_CENTRE_SLACK_HZ
        ]
        if not covering:
            continue
        with_hyp = [
            i for i in covering if any(h.centre_hz == f for h in productive[i][1])
        ]
        if with_hyp:
            owners[f] = min(with_hyp)
        else:
            owners[f] = min(
                covering,
                key=lambda i: (abs((productive[i][0].low_hz + productive[i][0].high_hz) / 2.0 - f), i),
            )
    return owners


def _extras_for_capture(
    capture: dict, extra: tuple[float, ...], owners: dict[float, int],
) -> tuple[float, ...]:
    """The `extra_centres` a capture classifies: a block capture only those it
    owns (`extra_centre_owners`); any other kind (the empty control) keeps
    the original slack rule unchanged."""
    if capture["kind"] == "block":
        return tuple(f for f in extra if owners.get(f) == capture["index"])
    return tuple(
        f for f in extra
        if capture["block_low_hz"] - EXTRA_CENTRE_SLACK_HZ
        <= f <= capture["block_high_hz"] + EXTRA_CENTRE_SLACK_HZ
    )


_WorkItem = tuple[dict, list[ChannelHypothesis], tuple[float, ...], "frozenset[str] | None"]


def _prepare_work_item(
    capture: dict,
    productive: list[tuple],
    extra: tuple[float, ...],
    technologies: frozenset[str] | None,
    owners: dict[float, int] | None = None,
) -> _WorkItem | None:
    """One capture's `classify_capture()` arguments, or `None` to skip it.

    The exact skip logic `main()`'s worklist builder used inline before this
    was factored out (task C, 2026-09-15 survey redesign) -- pulled out so
    `run_incremental()` below applies the identical rule instead of drifting
    from it. See `main()`'s own comments for why a quality-rejected or
    no-data capture is skipped here rather than raising past a caller that
    cannot survive a `BaseException`.
    """
    if capture.get("error") or not capture.get("meta_path"):
        logger.warning("capture %d has no data: %s",
                       capture["index"], capture.get("error"))
        return None
    if not capture.get("quality_passed", True):
        logger.warning(
            "capture %d rejected, skipping: %s",
            capture["index"], capture.get("rejection_reason") or "no reason recorded",
        )
        return None
    if capture["kind"] == "block":
        _, hypotheses = productive[capture["index"]]
    else:
        hypotheses = []
    if owners is None:
        owners = extra_centre_owners(productive, extra)
    here = _extras_for_capture(capture, extra, owners)
    return (capture, hypotheses, here, technologies)


def _read_manifest_if_valid(manifest_path: Path) -> dict | None:
    """`manifest.json`, or `None` if it does not exist yet or is unreadable.

    `tools/survey_classify_capture.py::_write_manifest` publishes it via a
    temp-file-plus-`os.replace`, which is atomic on POSIX, so a torn read
    should not be possible in practice -- this guards the belt-and-braces
    case of an unusual filesystem anyway, by retrying on the next poll
    rather than raising out of a background classify loop.
    """
    try:
        return json.loads(manifest_path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        logger.debug("%s: unreadable this poll, retrying", manifest_path)
        return None


def run_incremental(
    session_dir: Path,
    masks_dir: Path,
    output: Path,
    technologies: frozenset[str] | None = None,
    workers: int = 8,
    poll_interval_s: float = 1.0,
    stop_event: "threading.Event | None" = None,
    on_capture_classified: "Callable[[int, list[dict]], None] | None" = None,
    nr_native_windows: bool = False,
    nr_reduced_search: bool = False,
) -> tuple[int, dict[str, float]]:
    """Classify each Stage C capture as soon as its manifest entry lands,
    instead of waiting for the whole capture stage to finish (task C,
    2026-09-15 survey redesign).

    Polls `session_dir/manifest.json` -- the exact atomic snapshot
    `tools/survey_classify_capture.py::_write_manifest` rewrites after every
    capture -- and classifies any capture index not yet seen, appending its
    rows to `output` and flushing immediately rather than batching the whole
    session the way `main()`'s one-shot path does. Capture completes in
    plan (index) order, so what lands in the manifest lands in index order
    too -- the output file ends up in the same order `main()` would have
    written, just interleaved in time with the capture stage instead of
    following it.

    `stop_event`, when given, is the caller's signal that the capture stage
    has finished (successfully or not) -- typically a `threading.Event` set
    from a `finally` block around the capture stage running in another
    thread. Without it this polls forever waiting for
    `completion_status == "completed"`, which is the wrong behaviour for a
    capture stage that died without ever writing that; the caller is
    expected to always eventually set it. Once set, this function makes one
    more full pass over whatever the manifest holds and returns -- it does
    not require `completion_status == "completed"`, since a capture stage
    that failed partway through still leaves earlier captures worth
    classifying (CLAUDE.md rule 8: report what happened, not nothing).

    Captures are *submitted* to the worker pool as soon as they are seen,
    never waited on one at a time -- with `workers > 1` several captures'
    classification genuinely runs concurrently while more captures keep
    arriving, which is the entire point of overlapping this stage with
    Stage C-capture rather than a cosmetic reordering of the same serial
    work. Rows are still flushed to `output` in capture-index order (a
    completed capture whose predecessor has not finished yet is held back
    briefly rather than written out of order), matching what `main()`'s
    one-shot path would have written.

    `on_capture_classified`, when given, is called once per capture with
    `(capture_index, rows)` **immediately after** that capture's rows have
    been written to `output` and flushed -- in the same capture-index order
    the file is written, on this thread, never concurrently. It is how
    `cellscan.cli::_run_survey` feeds Stage E a block at a time while later
    blocks are still classifying (pipelining, step 3). A callback that
    raises is not caught here: classification has already been written, and
    a broken consumer must not be allowed to look like a classification
    failure.

    Returns `(n_rows, total_cost)`, the same shape `main()`'s summary uses.
    """
    manifest_path = session_dir / "manifest.json"
    timeline_path = session_dir / block_timeline.TIMELINE_FILENAME
    blocks = stitch_blocks(blocks_from_jsonl(masks_dir / "blocks.jsonl"))
    per_block = hypotheses_for_blocks(blocks)
    productive = productive_blocks(blocks, per_block)
    extra = tuple(sorted(set(KNOWN_CARRIERS_HZ) | set(NEGATIVE_CONTROLS_HZ)))
    owners = extra_centre_owners(productive, extra)

    output.parent.mkdir(parents=True, exist_ok=True)
    captures_by_index: dict[int, dict] = {}
    submitted: set[int] = set()
    pending: dict[int, "Future"] = {}
    done: dict[int, tuple[list[dict], dict[str, float]]] = {}
    # Capture plans may contain skipped wide blocks, so the first submitted
    # index is not necessarily zero (e.g. a control-only run can begin at 2).
    # Track manifest order explicitly instead of waiting for nonexistent
    # predecessors.
    submitted_order: list[int] = []
    next_to_write = 0
    total_cost = {t.value: 0.0 for t in Technology}
    n_rows = 0

    pool: ProcessPoolExecutor | None = None
    workers = cpu_policy.clamp_workers(cpu_policy.ROLE_CLASSIFY, workers)
    if workers > 1:
        ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init)

    def _submit_new() -> None:
        manifest = _read_manifest_if_valid(manifest_path)
        if manifest is None:
            return
        for capture in manifest.get("captures", []):
            idx = capture["index"]
            if idx in submitted:
                continue
            submitted.add(idx)
            submitted_order.append(idx)
            captures_by_index[idx] = capture
            item = _prepare_work_item(capture, productive, extra, technologies, owners)
            if item is None:
                done[idx] = ([], {})  # skipped: writes nothing, still advances
                continue
            native_kw = {"nr_native_windows": True} if nr_native_windows else {}
            if nr_reduced_search:
                native_kw["nr_reduced_search"] = True
            if pool is not None:
                pending[idx] = pool.submit(_classify_one_timed, *item, **native_kw)
            else:
                started_utc = block_timeline.utc_now_text()
                done[idx] = classify_capture(*item, **native_kw)
                _record_classified(idx, started_utc, block_timeline.utc_now_text())

    def _record_classified(idx: int, started_utc: str, finished_utc: str) -> None:
        block_timeline.record_event(
            timeline_path, idx, block_timeline.EVENT_CLASSIFY_STARTED, utc=started_utc)
        block_timeline.record_event(
            timeline_path, idx, block_timeline.EVENT_CLASSIFY_FINISHED, utc=finished_utc)

    def _harvest() -> None:
        for idx in [i for i, f in pending.items() if f.done()]:
            result, started_utc, finished_utc = pending.pop(idx).result()
            done[idx] = result
            _record_classified(idx, started_utc, finished_utc)

    def _write_ready(fh) -> None:
        nonlocal next_to_write, n_rows
        while next_to_write < len(submitted_order) and submitted_order[next_to_write] in done:
            capture_index = submitted_order[next_to_write]
            rows, cost = done.pop(capture_index)
            capture = captures_by_index[capture_index]
            for key, value in cost.items():
                total_cost[key] += value
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            n_rows += len(rows)
            fh.flush()
            if on_capture_classified is not None:
                on_capture_classified(capture_index, rows)
            if cost:  # empty dict marks a skipped capture -- already logged
                logger.info(
                    "capture %d (%.3f-%.3f MHz): %d candidates, %d classified [%s]",
                    capture["index"], capture["block_low_hz"] / 1e6,
                    capture["block_high_hz"] / 1e6, len(rows),
                    sum(1 for r in rows if r["outcome"] == "classified"),
                    " ".join(f"{k}={v:.1f}s" for k, v in cost.items() if v),
                )
            next_to_write += 1
        fh.flush()

    try:
        with output.open("w") as fh:
            while True:
                _submit_new()
                capture_finished = stop_event is None or stop_event.is_set()
                if capture_finished:
                    # Closes the race between the capture thread's *last*
                    # manifest write and this thread observing stop_event:
                    # stop_event is only set after that write returns, but
                    # this loop's own manifest read a few lines above could
                    # have been scheduled before it landed on disk. One more
                    # read, now that the event is confirmed set, is
                    # guaranteed to see everything the capture stage ever
                    # wrote.
                    _submit_new()

                _harvest()
                _write_ready(fh)

                nothing_outstanding = not pending and next_to_write >= len(submitted_order)
                if capture_finished and nothing_outstanding:
                    break
                if pending:
                    # Wait on the earliest outstanding future rather than a
                    # fixed sleep, so a fast classify does not idle a whole
                    # poll_interval_s once work is already running.
                    try:
                        next(iter(pending.values())).result(timeout=poll_interval_s)
                    except TimeoutError:
                        pass
                else:
                    time.sleep(poll_interval_s)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return n_rows, total_cost


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path,
                        default=Path("tests/data/survey_masks/M15_S0"))
    parser.add_argument("--output", type=Path, default=None,
                        help="JSONL of per-candidate scores (default: <session>/scores.jsonl)")
    parser.add_argument("--only", type=int, nargs="*", default=None,
                        help="classify only these capture indices")
    parser.add_argument("--technologies", default=None,
                        help="comma-separated subset of gsm,wcdma,lte,nr; "
                        "default: all four. Narrows which classifiers run, "
                        "same as running fewer of them by hand -- a candidate "
                        "excluded this way still surfaces as "
                        "unclassified/energy_no_match, never silently dropped.")
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel worker processes, one capture's "
                        "classification per worker (default: 8). --workers 1 runs "
                        "sequentially in this process, useful for debugging or "
                        "reproducing pre-M16 timing.")
    parser.add_argument(
        "--nr-native-windows", action=argparse.BooleanOptionalAction, default=True,
        help="run NR confirmation windows in one "
        "tools/nr_ssb_windows_file process per hypothesis instead of one ssb_file_test "
        "process per window. Enabled by default; "
        "--no-nr-native-windows is the kill switch. Per-hypothesis fallback to the stock path.",
    )
    parser.add_argument(
        "--nr-reduced-search", action=argparse.BooleanOptionalAction, default=False,
        help="M32, docs/ARCHITECTURE.md D77 (EXPERIMENTAL, default OFF): Stage C's NR "
        "confirmer skips configuration-identical duplex hypotheses (R1a/R1b) and runs "
        "each hypothesis's first 4 windows before continuing only on CSI-search "
        "evidence. Needs --nr-native-windows; whenever the evidence cannot be read the "
        "hypothesis gets the full search, with the reason recorded. NR is never disabled.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    technologies: frozenset[str] | None = None
    if args.technologies is not None:
        requested = {t.strip().lower() for t in args.technologies.split(",") if t.strip()}
        valid = {t.value for t in Technology}
        unknown = requested - valid
        if unknown:
            raise SystemExit(f"--technologies: unknown value(s) {sorted(unknown)}, "
                             f"expected a subset of {sorted(valid)}")
        technologies = frozenset(requested)

    require_lte_helper(technologies)
    manifest = json.loads((args.session_dir / "manifest.json").read_text())
    captures = manifest["captures"]
    blocks = stitch_blocks(blocks_from_jsonl(args.masks_dir / "blocks.jsonl"))
    per_block = hypotheses_for_blocks(blocks)
    productive = productive_blocks(blocks, per_block)

    output = args.output or (args.session_dir / "scores.jsonl")
    extra = tuple(sorted(set(KNOWN_CARRIERS_HZ) | set(NEGATIVE_CONTROLS_HZ)))
    owners = extra_centre_owners(productive, extra)

    # Filter first, classify second: builds the exact worklist the old
    # sequential loop classified, one entry per capture that will actually
    # run, so ProcessPoolExecutor.map's results line up index-for-index with
    # to_process and the parallel run writes byte-identical scores.jsonl
    # content to the sequential one (order preserved by .map, unlike
    # as_completed).
    to_process: list[tuple[dict, list[ChannelHypothesis], tuple[float, ...], frozenset[str] | None]] = []
    n_skipped_no_data = 0
    n_skipped_rejected = 0
    for capture in captures:
        if args.only is not None and capture["index"] not in args.only:
            continue
        if capture.get("error") or not capture.get("meta_path"):
            logger.warning("capture %d has no data: %s",
                           capture["index"], capture.get("error"))
            n_skipped_no_data += 1
            continue
        # Stage B/C's own targeted-capture step (tools/survey_classify_capture.py)
        # deliberately keeps a quality-rejected capture rather than discarding it
        # (docs/CAPTURE_INTERFACE.md §6, CLAUDE.md rule 3/4) -- the same "walk
        # past it, don't stop" design tools/survey_sweep.py's docstring states
        # for Stage 0. Skipping here, before load_window() ever opens the file,
        # is what keeps that design intact for Stage C: raising SystemExit from
        # inside a ProcessPoolExecutor worker is fatal to the *entire* survey
        # subprocess, not just this one capture's candidates -- SystemExit is a
        # BaseException, so it is re-raised in the parent process the moment
        # pool.map()'s results are consumed, past every rc-checking `if rc != 0`
        # in cellscan/cli.py::_run_survey. Found 2026-09-05 during GUI Stage 3's
        # live-hardware confirmation (docs/GUI.md, "Live-hardware confirmation").
        # `.get(..., True)` defaults a manifest written before this field
        # existed to "assume it passed", the same style D28 uses for
        # `reference_level_verified` -- never guess *bad*, CLAUDE.md rule 8.
        if not capture.get("quality_passed", True):
            logger.warning(
                "capture %d rejected, skipping: %s",
                capture["index"], capture.get("rejection_reason") or "no reason recorded",
            )
            n_skipped_rejected += 1
            continue
        if capture["kind"] == "block":
            _, hypotheses = productive[capture["index"]]
        else:
            hypotheses = []
        here = _extras_for_capture(capture, extra, owners)
        to_process.append((capture, hypotheses, here, technologies))

    # Bound worker count because the FFT-heavy workload can become limited by
    # memory bandwidth and cache contention before all CPU cores are useful.
    DEFAULT_WORKERS = 8
    worker_count = args.workers if args.workers is not None else DEFAULT_WORKERS
    worker_count = cpu_policy.clamp_workers(cpu_policy.ROLE_CLASSIFY, worker_count)
    worker_count = max(1, min(worker_count, len(to_process))) if to_process else 1
    logger.info("classifying %d captures with %d worker(s)", len(to_process), worker_count)

    started = time.monotonic()
    total_cost = {t.value: 0.0 for t in Technology}
    n_rows = 0
    with output.open("w") as fh:
        if worker_count == 1:
            native_kw = {"nr_native_windows": True} if args.nr_native_windows else {}
            if args.nr_reduced_search:
                native_kw["nr_reduced_search"] = True
            results = (classify_capture(c, h, e, t, **native_kw) for c, h, e, t in to_process)
        else:
            # spawn, not the Linux default fork -- see _worker_init()'s comment.
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=worker_count, mp_context=ctx, initializer=_worker_init
            ) as pool:
                pool_kw = {"nr_native_windows": True} if args.nr_native_windows else {}
                if args.nr_reduced_search:
                    pool_kw["nr_reduced_search"] = True
                classify_fn = (
                    functools.partial(_classify_one, **pool_kw) if pool_kw else _classify_one
                )
                results = list(pool.map(classify_fn, *zip(*to_process)))

        for (capture, _, _, _), (rows, cost) in zip(to_process, results):
            for key, value in cost.items():
                total_cost[key] += value
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            n_rows += len(rows)
            logger.info(
                "capture %d/%d (%.3f-%.3f MHz): %d candidates, %d classified "
                "[%s]",
                capture["index"] + 1, len(captures),
                capture["block_low_hz"] / 1e6, capture["block_high_hz"] / 1e6,
                len(rows), sum(1 for r in rows if r["outcome"] == "classified"),
                " ".join(f"{k}={v:.1f}s" for k, v in cost.items() if v),
            )

    elapsed = time.monotonic() - started
    logger.info("%d candidate centres in %.1f s (%d worker(s))",
                n_rows, elapsed, worker_count)
    for tech, seconds in sorted(total_cost.items()):
        logger.info("  %-6s %8.1f s", tech, seconds)
    if n_skipped_no_data or n_skipped_rejected:
        # CLAUDE.md rule 8: a capture this stage could not classify is
        # reported, not silently absent. There is no per-candidate row for a
        # skipped capture's hypotheses (scores.jsonl is indexed by candidate
        # centre, not by capture, and a capture with no usable IQ never
        # reaches classify_capture() to produce one) -- this summary line is
        # the operator-visible record that the coverage gap exists, same as
        # the per-capture warning already logged above at skip time.
        logger.warning(
            "%d/%d captures skipped (%d no data, %d quality-rejected); "
            "their candidate centres have no scores.jsonl row",
            n_skipped_no_data + n_skipped_rejected, len(captures),
            n_skipped_no_data, n_skipped_rejected,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
