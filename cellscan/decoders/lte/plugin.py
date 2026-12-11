# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE decoder plugin -- srsue driver + parser, wired to the DecoderPlugin protocol.

docs/ARCHITECTURE.md §5, docs/PLUGIN_CONTRACT.md. Owns the one case
cellscan/capture cannot solve alone: a 75-PRB (15 MHz) cell needs 23.04 MS/s
to decode past MIB, which the receiver cannot produce directly (D11/D15) --
whatever rate the capture is actually at, it needs resampling. Which PRB a
capture actually contains is unknown until srsue's own blind cell search
reports it, so this plugin runs srsue once, and only resamples and retries
if that first run shows the 75-PRB / non-23.04-rate symptom documented in
docs/srsran_usage.md (2026-08-16 addendum: a correct MIB decode followed by
a "not divisible" reconfigure failure, no Found PLMN).

The *ratio* is not always 3/4. Found 2026-08-18: a capture requested at
10 MHz bandwidth (15.36 MS/s, per the operator's visual bandwidth estimate)
can still contain a wider real channel -- srsue's blind cell search doesn't
care how much of the channel was captured, only that PSS/SSS/PBCH (in the
central 6 PRB) fit inside it, and reports the true PRB count from the MIB
regardless. 15.36 MS/s -> 23.04 MS/s is a 3/2 ratio, not 3/4. This is
a case where observation_bandwidth_hz undershoots the real channel; --bandwidth here
inherits the same risk. Never assume a fixed ratio or filename suffix --
parse tools/resample_capture.py's own reported output path.
"""

from __future__ import annotations

import copy
import logging
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from cellscan.capture.base import CaptureResult
from cellscan.capture.sigmf import read_capture_datetime_utc, read_capture_result, read_rssi_dbm
from cellscan.decoders.lte import sib1_tool
from cellscan.decoders.lte.parsers import (
    _resolve_band_and_arfcn,
    build_cell_report,
    parse_found_cell,
    parse_metrics_csv,
)
from cellscan.decoders.lte.srsue_runner import (
    DEFAULT_STOP_MARKERS,
    DEFAULT_TIMEOUT_S,
    STOP_REASON_TIMEOUT,
    run_srsue_with_reason,
)
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport
from cellscan.model.lte_constants import (
    LTE_BANDWIDTH_HZ_TO_PRB,
    LTE_BANDWIDTH_HZ_TO_SAMPLE_RATE_HZ,
    LTE_PRB_TO_SAMPLE_RATE_HZ,
    UNAVAILABLE_BANDWIDTH_HZ,
)
from cellscan.runtime_paths import runtime_root

logger = logging.getLogger("cellscan.decoders.lte.plugin")

# docs/ARCHITECTURE.md D11/D15: the receiver cannot produce 23.04 MS/s directly.
# Capture at 30.72 MS/s (the 20 MHz raw-mode rate) and resample offline --
# the rate cellscan itself requests for a 15 MHz decode. Other bandwidths
# can still end up needing a resample too if the real channel turns out
# wider than requested; see the module docstring.
_UNRESAMPLEABLE_CAPTURE_RATE_HZ = 30_720_000.0
_RESAMPLE_TARGET_RATE_HZ = 23_040_000.0
_PRB_NEEDING_RESAMPLE = 75
# tools/resample_capture.py's own "meta  : <filename>" line on success.
_RESAMPLE_OUTPUT_RE = re.compile(r"^meta\s*:\s*(\S+)\s*$", re.MULTILINE)

# docs/srsran_usage.md build log, 2026-08-13. Update if scripts/build_srsran.sh's
# pinned commit ever changes.
_DECODER_VERSION = "srsran_4g@6bcbd9e5bf8686aa7085202cd847c5ddd64a9c16"

# M21.2 (docs/ARCHITECTURE.md D62): the decoder string on a report built from
# tools/lte_sib1_file. It links srsRAN_4G's own PHY/RRC libraries, so it
# carries the same pinned srsRAN version as the srsue path above.
_THIN_DECODER_VERSION = f"lte_sib1_file+{_DECODER_VERSION}"

_THIN_CELLSEARCH_WINDOW_S = 2.0

# M21.3 options (docs/ARCHITECTURE.md D63). Every thin-path tool run and cell
# search passes these; the flag-off path (`thin_decoder=False`) never reads them.
#
_THIN_HARQ_COMBINE = True
# `--min-sss-ratio`: a `ue_sync` lock whose own SSS correlation ratio is below
# this is returned to the find state (tool_exp/results.md, E2). PROVISIONAL: it
# rests on ONE carrier (4 bad starts at ratios 1.22-1.95
# against 36 good ones at >= 3.45), and 2.0 was the largest value tested that
# stayed near-neutral on the 15-pair regression set (R = 3 and 5 changed more;
# at 2.0 only one TDD carrier was delayed by 125 subframes, same payload).
# Other carriers' lock-ratio distributions are untested.
_THIN_MIN_SSS_RATIO = 2.0
# Cell search with `--all-pcis` (cellsearch_exp/results.md): the helper reports
# one cell per N_ID^(2) by default, so a second cell on the same root is never
# looked at. With all PCIs, 2 s window, `frames` unchanged at the default 50,
# K = 1 detection: 17/17 ground-truth cells, 0 extras, +0.93 s per capture on
# average (max +5.4 s). Longer windows or more frames added false MIBs and no
# recall; K = 2 lost one cell (detected once in 50 frames).
#
#
# ON. `tools/lte_cellsearch_file` has carried `--all-pcis` since 2026-10-02, by
# operator decision (docs/LTE_CELLSEARCH.md section 2.4); with the flag off the
# helper's stdout is byte-identical to its earlier output. Stage C itself does
# not pass it (`tools/survey_classify.py` calls `scan_iq` with the default
# `all_pcis=False`); only this thin-decoder cell search does.
_THIN_CELLSEARCH_ALL_PCIS = True
_THIN_CELLSEARCH_MIN_DETECTIONS = 1  # the helper's default; recorded, not passed

_THIN_FALLBACK_MIN_DETECTIONS = 2

# Candidate provenance labels (`extra["decode_path"]["candidates"][*]["sources"]`).
SOURCE_STAGE_C = "stage_c"
SOURCE_CELLSEARCH = "cellsearch"

# Why the srsue fallback ran (`extra["decode_path"]["fallback"]["trigger"]`).
FALLBACK_NO_CANDIDATES = "no_candidates"
FALLBACK_NO_DECODED_CELL = "no_decoded_cell"
# M21.3 (replaces M21.2's "confirmed_candidate_not_decoded", which fired for any
# candidate short of `decoded`): a candidate's tool run could not be evaluated
# (timeout, tool error, binary missing, rate/N_RB unusable, resample failure)...
FALLBACK_CANDIDATE_NOT_EVALUATED = "candidate_not_evaluated"
# ...or was evaluated cleanly and the tool saw no confirmed MIB where the
# candidate's source (Stage C or the cell search) did.
FALLBACK_CONFIRMED_UNVERIFIED = "confirmed_candidate_unverified"

# `extra["decode_path"]["path"]` values.
PATH_THIN = "thin"
PATH_THIN_PLUS_FALLBACK = "thin+srsue_fallback"
PATH_SRSUE_FALLBACK = "srsue_fallback"

# Per-candidate error labels (never silently skipped: CLAUDE.md rule 8).
ERROR_NO_N_RB = "no_n_rb"
ERROR_RATE_MISMATCH = "rate_mismatch"
ERROR_UNSUPPORTED_N_RB = "unsupported_n_rb"

_RATE_TOLERANCE_HZ = 1.0
_FRAME_TYPES = ("fdd", "tdd")
# `build_cell_report` adds these only from a SIB1/RRC dump of the same cell
# as its PLMN/TAC/cell_id; they are withheld together with the identity when
# the identity belongs to another PCI (see `_withhold_identity`).
_IDENTITY_DERIVED_EXTRA_KEYS = ("enb_id", "cell_sector_id", "cell_barred", "freq_band_indicator")

_RESAMPLE_SCRIPT = runtime_root() / "tools" / "resample_capture.py"

# Survey speed plan phase 3, 2026-09-26 (docs/SURVEY_SPEED_PHASE3_20260926.md):
# srsue sporadically stalls (every thread asleep on futex/hrtimer, ~0% CPU)
# under CPU or disk-I/O perturbation, burning the full DEFAULT_TIMEOUT_S
# budget, then decodes the identical file in ~1.5s on a fresh process. One
# clean retry (a brand-new srsue process, not a reused one) recovers those.
#
DEFAULT_RETRY_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class SrsueRetryPolicy:
    """Whether/how `LtePlugin` retries a timed-out srsue pass, once.

"""

    enabled: bool = False
    retry_timeout_s: float = DEFAULT_RETRY_TIMEOUT_S
    retry_on_no_cell: bool = False
DEFAULT_DWELL_S = 10.0

# docs/ROADMAP.md M5: wait for the SIB1 JSON dump too, not just the two
# console lines -- srsue_runner.py's default would stop right after
# "Found PLMN:", before cellIdentity ever prints (see that module's
# docstring for the exact line-order trap this avoids).
_STOP_MARKERS = (*DEFAULT_STOP_MARKERS, '"cellIdentity"')

# docs/ROADMAP.md M8: the metrics period must be below the capture duration
# so at least one tick lands inside the file, but coarse enough that a very
# short capture still gets one -- clamped to [0.1s, 1.0s] and otherwise a
# fifth of the capture's own duration.
_METRICS_PERIOD_MIN_S = 0.1
_METRICS_PERIOD_MAX_S = 1.0


def _metrics_period_s(duration_s: float) -> float:
    return min(_METRICS_PERIOD_MAX_S, max(_METRICS_PERIOD_MIN_S, duration_s / 5.0))


def _run_srsue_collecting_metrics(
    data_path: Path,
    rate_hz: float,
    duration_s: float,
    stop_markers: tuple[str, ...],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> tuple[str, str, str]:
    """run_srsue_with_reason() plus docs/ROADMAP.md M8's metrics CSV, read
    back before its temp file is cleaned up. `metrics_csv_path` is
    deliberately outside run_srsue_with_reason()'s own temp directory (see
    that function's docstring), so this wrapper owns creating and removing
    it. Returns `(text, metrics_csv_text, stop_reason)` -- `stop_reason` is
    srsue_runner's own account of why the pass stopped (see that module),
    consulted by the srsue-retry logic below.
    """
    with tempfile.NamedTemporaryFile(
        prefix="cellscan-metrics-", suffix=".csv", delete=False
    ) as tmp_metrics:
        metrics_path = Path(tmp_metrics.name)
    try:
        text, stop_reason = run_srsue_with_reason(
            data_path, rate_hz, timeout_s=timeout_s, stop_markers=stop_markers,
            metrics_csv_path=metrics_path, metrics_period_s=_metrics_period_s(duration_s),
        )
        metrics_csv_text = metrics_path.read_text() if metrics_path.is_file() else ""
    finally:
        metrics_path.unlink(missing_ok=True)
    return text, metrics_csv_text, stop_reason


def _resample_to_23p04(meta_path: Path) -> Path:
    logger.info("resampling %s to 23.04 MS/s", meta_path)
    proc = subprocess.run(
        [
            sys.executable, str(_RESAMPLE_SCRIPT), str(meta_path),
            "--target-rate", str(int(_RESAMPLE_TARGET_RATE_HZ)),
        ],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"tools/resample_capture.py failed on {meta_path}: {proc.stderr.strip()}"
        )
    match = _RESAMPLE_OUTPUT_RE.search(proc.stdout)
    if match is None:
        raise RuntimeError(
            f"tools/resample_capture.py exited 0 but its stdout didn't report an "
            f"output filename: {proc.stdout.strip()}"
        )
    resampled_meta = meta_path.with_name(match.group(1))
    if not resampled_meta.is_file():
        raise RuntimeError(
            f"tools/resample_capture.py reported {resampled_meta} but it does not "
            f"exist. stdout: {proc.stdout.strip()}"
        )
    return resampled_meta


class LtePlugin:
    technology = "lte"

    def __init__(
        self,
        *,
        srsue_retry: bool = False,
        retry_timeout_s: float = DEFAULT_RETRY_TIMEOUT_S,
        retry_on_no_cell: bool = False,
        thin_decoder: bool = False,
        thin_decoder_timeout_s: float = sib1_tool.DEFAULT_TIMEOUT_S,
    ) -> None:
        """Survey speed plan phase 3, 2026-09-26: the one-clean-retry-after-
        timeout policy (module docstring above `SrsueRetryPolicy`). Off by
        default -- an `LtePlugin()` behaves exactly as before this change.

        M21.2 (docs/ARCHITECTURE.md D62): `thin_decoder=True` makes `decode()`
        and `decode_with_hint()` try `tools/lte_sib1_file` first, one run per
        MIB-confirmed candidate PCI, and fall back to today's srsue path (see
        `_thin_flow`). Off by default; with it off nothing below is reached and
        no new `extra` key exists.
        """
        self._thin_decoder = thin_decoder
        self._thin_decoder_timeout_s = thin_decoder_timeout_s
        self._retry_policy = SrsueRetryPolicy(
            enabled=srsue_retry, retry_timeout_s=retry_timeout_s,
            retry_on_no_cell=retry_on_no_cell,
        )

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        """The rate to *capture* at -- not necessarily the rate srsue decodes at.

        docs/ARCHITECTURE.md D11/D15: every standard bandwidth except 15 MHz
        is captured directly at its own standard decode rate. 15 MHz's
        standard decode rate (23.04 MS/s) is not producible by the receiver's raw
        mode at all, so this returns the 20 MHz capture rate (30.72 MS/s)
        instead; decode() resamples internally when it detects the 75-PRB
        case.
        """
        if bandwidth_hz == UNAVAILABLE_BANDWIDTH_HZ:
            return _UNRESAMPLEABLE_CAPTURE_RATE_HZ
        try:
            return LTE_BANDWIDTH_HZ_TO_SAMPLE_RATE_HZ[bandwidth_hz]
        except KeyError:
            raise ValueError(
                f"{bandwidth_hz!r} Hz is not one of the standard LTE channel "
                f"bandwidths: {sorted(LTE_BANDWIDTH_HZ_TO_PRB)}"
            ) from None

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return DEFAULT_DWELL_S

    def decode(self, capture: CaptureResult) -> list[CellReport]:
        if self._thin_decoder:
            return self._thin_flow(capture, None, hinted_entry=False)
        return self._srsue_decode(capture)

    def _srsue_decode(self, capture: CaptureResult) -> list[CellReport]:
        """Today's `decode()` body, untouched -- shared by the flag-off path
        and the thin path's fallback so both run the identical code."""
        report, _passes = self._full_flow(capture)
        return [report]

    def hint_from_row(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        """A Stage C `scores.jsonl` row -> a small, picklable hint dict for
        `decode_with_hint`, or `None` when the row carries nothing usable.

        Survey speed plan phase 3 (docs/PLUGIN_CONTRACT.md §6). For an
        LTE row Stage C classified via the raster cell search
        (`cellscan/survey/lte_cellsearch.py`, D38), `row["detail"]` IS
        `row_detail(result)` (`tools/survey_classify.py`'s `lte_detail`) --
        not nested under a further key -- so `row["detail"]["n_rb"]` is
        already the confirmed N_RB, present only when every decoded cell at
        that centre agreed on it (`row_detail`'s own docstring); a
        disagreement or an ambiguous multi-cell row already comes back as
        `n_rb=None` there, which this function passes through as "no hint"
        rather than guessing. `row["detail"]` itself is `None` for any row
        that did not classify via the LTE cell search at all (every other
        outcome/technology, per `tools/survey_classify.py`'s row builder).

        **Instance method since M21.2** (docs/PLUGIN_CONTRACT.md §6: it may
        depend on immutable plugin configuration). With `thin_decoder` off the
        return value is exactly what it always was. With it on, the hint also
        carries `"cells"`: every cell Stage C's cell search confirmed at this
        centre, each `{"pci", "n_rb", "cfo_hz", "frame_type"}` (values passed
        through, `None` if absent), so the thin path can hypothesise each PCI
        without a second guess. `None` only when there is neither an `n_rb`
        nor any cell.
        """
        detail = row.get("detail") or {}
        n_rb = detail.get("n_rb")
        if not self._thin_decoder:
            if n_rb is None:
                return None
            return {"n_rb": int(n_rb)}
        hint: dict[str, Any] = {}
        if n_rb is not None:
            hint["n_rb"] = int(n_rb)
        cells = [
            {key: cell.get(key) for key in ("pci", "n_rb", "cfo_hz", "frame_type")}
            for cell in (detail.get("cells") or [])
            if isinstance(cell, Mapping)
        ]
        if cells:
            hint["cells"] = cells
        return hint or None

    def decode_with_hint(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None
    ) -> list[CellReport]:
        if self._thin_decoder:
            return self._thin_flow(capture, hint, hinted_entry=True)
        return self._srsue_decode_with_hint(capture, hint)

    def _srsue_decode_with_hint(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None
    ) -> list[CellReport]:
        """`decode()`, but willing to skip straight to the 23.04 MS/s
        resample pass when Stage C's own cell search already confirmed this
        centre is a 75-PRB (15 MHz) cell -- survey speed plan phase 3.

        `hint=None`, or a hint whose `n_rb` is not 75, or a capture already
        at 23.04 MS/s (nothing to skip), all behave like `decode()` -- run
        today's full flow unchanged, from the native-rate pass. When the
        hint says 75 PRB and the capture is not already at 23.04 MS/s, the
        resample pass runs *first*, with no native-rate pass at all; if that
        hinted pass does not yield a spec-valid `Found Cell:` line (D48 --
        `parse_found_cell` already discards impossible lines), the hinted
        attempt is discarded and today's full flow runs from scratch, so the
        final report is never built from a hint's assumption alone.

        `extra["decode_hint"]` records what happened
        (`{"used", "hint", "path", "reason"}`, `path` one of `"hinted"`,
        `"fallback_full"`, `"unhinted"`) and every srsue pass actually run
        -- including a discarded hinted pass -- is still recorded in
        `extra["decode_timing"]["passes"]` (CLAUDE.md rule 8: a discarded
        attempt is not the same as an attempt that never happened).
        """
        n_rb_hint = hint.get("n_rb") if isinstance(hint, Mapping) else None
        hint_record = dict(hint) if isinstance(hint, Mapping) else None
        already_at_target = abs(capture.actual_rate_hz - _RESAMPLE_TARGET_RATE_HZ) <= 1.0
        usable = n_rb_hint == _PRB_NEEDING_RESAMPLE and not already_at_target

        if not usable:
            if hint_record is None:
                reason = "no hint offered"
            elif n_rb_hint != _PRB_NEEDING_RESAMPLE:
                reason = f"hinted n_rb={n_rb_hint!r} does not need a resample"
            else:
                reason = "capture is already at the 23.04 MS/s resample target"
            report, _passes = self._full_flow(capture)
            report.extra["decode_hint"] = {
                "used": False, "hint": hint_record, "path": "unhinted", "reason": reason,
            }
            return [report]

        report, passes, hinted_ok = self._hinted_resample_pass(capture)
        if hinted_ok:
            report.extra["decode_hint"] = {
                "used": True, "hint": hint_record, "path": "hinted",
                "reason": "Stage C confirmed n_rb=75; resampled straight to "
                          "23.04 MS/s, no native-rate pass run",
            }
            return [report]

        logger.info(
            "lte %.3f MHz: hinted 23.04 MS/s pass produced no spec-valid Found "
            "Cell line -- falling back to the full unhinted search",
            capture.actual_centre_hz / 1e6,
        )
        report, full_passes = self._full_flow(capture)
        report.extra["decode_timing"]["passes"] = [*passes, *full_passes]
        report.extra["decode_hint"] = {
            "used": True, "hint": hint_record, "path": "fallback_full",
            "reason": "hinted resample pass found no spec-valid Found Cell line",
        }
        return [report]

    def _apply_srsue_retry(
        self,
        *,
        data_path: Path,
        rate_hz: float,
        duration_s: float,
        stop_markers: tuple[str, ...],
        text: str,
        metrics_csv_text: str,
        stop_reason: str,
        elapsed_s: float,
        pass_label: str,
    ) -> tuple[str, str, Any, dict[str, object] | None, dict[str, Any]]:
        """One clean retry of `pass_label`'s just-run pass, behind
        `self._retry_policy` -- survey speed plan phase 3, 2026-09-26.

        `text`/`metrics_csv_text`/`stop_reason`/`elapsed_s` are that pass's
        own already-observed results (this never re-runs the pass that
        produced them). `stop_reason` must be srsue_runner's own signal
        (`STOP_REASON_*`), not inferred from `elapsed_s`.

        Returns `(final_text, final_metrics_csv_text, final_cell,
        retry_pass_entry_or_None, srsue_retry_provenance)`. The report is
        always built from the retry's own text when a retry ran, whatever
        its outcome -- CLAUDE.md rule 8 (no reconciling two measurements)
        and rule 11 (no argmax): this never picks "the better" of the two.
        A first/retry `Found Cell:` disagreement is recorded, not resolved.
        """
        cell = parse_found_cell(text)
        policy = self._retry_policy
        # `trigger` names what *would* fire on this pass's own symptom,
        # independent of `enabled`/`retry_on_no_cell` -- a diagnostic value
        # (like the off-by-default test above expects to see even when no
        # retry runs), not a decision. `should_attempt` below is the actual
        # decision, gated by both switches.
        trigger: str | None = None
        if stop_reason == STOP_REASON_TIMEOUT:
            trigger = "timeout_partial" if cell is not None else "timeout_no_cell"
        should_attempt = policy.enabled and trigger is not None and (
            trigger == "timeout_partial" or policy.retry_on_no_cell
        )

        info: dict[str, Any] = {
            "enabled": policy.enabled,
            "attempted": False,
            "trigger": trigger,
            "first_pass": {
                "elapsed_s": elapsed_s,
                "timed_out": stop_reason == STOP_REASON_TIMEOUT,
                "found_cell": (
                    {"pci": cell.pci, "prb": cell.prb} if cell is not None else None
                ),
                "found_plmn": "Found PLMN:" in text,
            },
            "retry_timeout_s": policy.retry_timeout_s,
            "retry": None,
        }

        if not should_attempt:
            return text, metrics_csv_text, cell, None, info

        logger.info(
            "lte %s pass: srsue timed out (%s) -- running one clean retry "
            "at %.0fs (docs/SURVEY_SPEED_PHASE3_20260926.md)",
            pass_label, trigger, policy.retry_timeout_s,
        )
        retry_started = time.perf_counter()
        retry_text, retry_metrics_csv_text, retry_stop_reason = _run_srsue_collecting_metrics(
            data_path, rate_hz, duration_s, stop_markers, timeout_s=policy.retry_timeout_s,
        )
        retry_elapsed = round(time.perf_counter() - retry_started, 4)
        retry_cell = parse_found_cell(retry_text)
        retry_pass_entry = {"pass": f"{pass_label}_srsue_retry", "elapsed_s": retry_elapsed}

        info["attempted"] = True
        info["retry"] = {
            "elapsed_s": retry_elapsed,
            "timed_out": retry_stop_reason == STOP_REASON_TIMEOUT,
            "found_cell": (
                {"pci": retry_cell.pci, "prb": retry_cell.prb} if retry_cell is not None else None
            ),
            "found_plmn": "Found PLMN:" in retry_text,
        }
        if (
            cell is not None and retry_cell is not None
            and (cell.pci, cell.prb) != (retry_cell.pci, retry_cell.prb)
        ):
            # Rule 8: a disagreement between two measurements is reported,
            # never reconciled -- the report itself is still built from the
            # retry pass below (rule 11: no argmax over which is "right").
            info["disagreement"] = {
                "first_pass_found_cell": {"pci": cell.pci, "prb": cell.prb},
                "retry_found_cell": {"pci": retry_cell.pci, "prb": retry_cell.prb},
            }

        return retry_text, retry_metrics_csv_text, retry_cell, retry_pass_entry, info

    def _hinted_resample_pass(
        self, capture: CaptureResult
    ) -> tuple[CellReport, list[dict[str, object]], bool]:
        """The hinted path's own single pass: resample to 23.04 MS/s and run
        srsue there directly, with no native-rate pass first. Returns the
        report that pass would have produced, its timing entry (named
        `"resample_hinted"` so it is never confused with the unhinted flow's
        `"resample_retry"`), and whether it actually found a spec-valid cell
        -- the caller decides whether to keep this report or fall back.

        Subject to `self._retry_policy` exactly like `_full_flow`'s own
        passes: if this pass times out, one clean retry may run before the
        caller ever sees the result -- the report and the returned
        `hinted_ok` flag both reflect the retry's outcome when a retry ran.
        """
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        rssi_dbm = read_rssi_dbm(capture.meta_path)

        pass_started = time.perf_counter()
        resampled_meta = _resample_to_23p04(capture.meta_path)
        resampled = read_capture_result(resampled_meta)
        resampled_duration_s = resampled.sample_count / resampled.actual_rate_hz
        text, metrics_csv_text, stop_reason = _run_srsue_collecting_metrics(
            resampled.data_path, resampled.actual_rate_hz, resampled_duration_s, _STOP_MARKERS,
        )
        source = f"sigmf:{resampled.data_path.stem}"
        elapsed_s = round(time.perf_counter() - pass_started, 4)
        passes: list[dict[str, object]] = [{"pass": "resample_hinted", "elapsed_s": elapsed_s}]

        text, metrics_csv_text, cell, retry_pass_entry, srsue_retry_info = self._apply_srsue_retry(
            data_path=resampled.data_path, rate_hz=resampled.actual_rate_hz,
            duration_s=resampled_duration_s, stop_markers=_STOP_MARKERS,
            text=text, metrics_csv_text=metrics_csv_text, stop_reason=stop_reason,
            elapsed_s=elapsed_s, pass_label="resample_hinted",
        )
        if retry_pass_entry is not None:
            passes.append(retry_pass_entry)

        metrics = parse_metrics_csv(metrics_csv_text, cell.pci) if cell is not None else None
        report = build_cell_report(
            text,
            centre_freq_hz=capture.actual_centre_hz,
            timestamp_utc=timestamp_utc,
            decoder=_DECODER_VERSION,
            source=source,
            metrics=metrics,
            rssi_dbm=rssi_dbm,
            decode_timing={"passes": passes},
        )
        report.extra["srsue_retry"] = srsue_retry_info
        return report, passes, cell is not None

    def _full_flow(
        self, capture: CaptureResult
    ) -> tuple[CellReport, list[dict[str, object]]]:
        """Today's unhinted decode(): a native-rate pass, then a resample
        retry only on the specific 75-PRB / non-23.04-rate / no-PLMN symptom
        (module docstring). Unchanged by the hint extension -- both
        `decode()` and `decode_with_hint()`'s fallback call this and nothing
        else, so the unhinted path stays byte-for-byte what it always was
        (apart from `self._retry_policy`, off by default -- see below).

        **Retry/resample interaction** (survey speed plan phase 3,
        2026-09-26): the 75-PRB/no-PLMN symptom below is *today's* resample
        trigger and takes priority -- a native pass that times out with
        that exact symptom goes straight to the resample pass, never a
        native-rate srsue retry (the resample is the real fix for that
        case). `self._retry_policy` instead applies to whichever pass is
        the *last* one run for this decode: the native pass itself when no
        resample was needed, or the resample pass when one was.
        """
        # docs/CAPTURE_INTERFACE.md §8.5: captures[0].core:datetime is the
        # capture's own start time -- CellReport.timestamp_utc's documented
        # meaning. Reading it here (not datetime.now()) is what makes
        # re-decoding the same file deterministic (docs/ROADMAP.md M5 gate).
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        source = f"sigmf:{capture.data_path.stem}"
        # docs/ROADMAP.md M9 item 3: read from the original capture's own
        # metadata, before retention deletes anything -- read_rssi_dbm reads
        # `.sigmf-meta` fields only, which survive IQ deletion regardless
        # (docs/REPORTING.md §5: only `.sigmf-data` is unlinked). A resample
        # (below) is a signal-processing step on the same RF capture, not a
        # different one, so the original meta's rms/reflevel figure still
        # describes it -- not re-read from the resampled meta.
        rssi_dbm = read_rssi_dbm(capture.meta_path)
        # docs/ROADMAP.md M8: the file's own time budget, not the wall-clock
        # decode timeout -- this is what "below the capture duration" means.
        duration_s = capture.sample_count / capture.actual_rate_hz

        first_pass_started = time.perf_counter()
        text, metrics_csv_text, stop_reason = _run_srsue_collecting_metrics(
            capture.data_path, capture.actual_rate_hz, duration_s, _STOP_MARKERS,
        )
        first_elapsed_s = round(time.perf_counter() - first_pass_started, 4)
        passes: list[dict[str, object]] = [{"pass": "first", "elapsed_s": first_elapsed_s}]
        cell = parse_found_cell(text)

        needs_resample = (
            cell is not None
            and cell.prb == _PRB_NEEDING_RESAMPLE
            and abs(capture.actual_rate_hz - _RESAMPLE_TARGET_RATE_HZ) > 1.0
            and "Found PLMN:" not in text
        )

        if needs_resample:
            logger.info(
                "PRB=%d at %.2f MS/s -- non-standard-rate symptom, resampling "
                "before retry (docs/srsran_usage.md 2026-08-16 addendum)",
                cell.prb, capture.actual_rate_hz / 1e6,
            )
            resample_started = time.perf_counter()
            resampled_meta = _resample_to_23p04(capture.meta_path)
            resampled = read_capture_result(resampled_meta)
            resampled_duration_s = resampled.sample_count / resampled.actual_rate_hz
            r_text, r_metrics_csv_text, r_stop_reason = _run_srsue_collecting_metrics(
                resampled.data_path, resampled.actual_rate_hz, resampled_duration_s, _STOP_MARKERS,
            )
            resample_elapsed_s = round(time.perf_counter() - resample_started, 4)
            source = f"sigmf:{resampled.data_path.stem}"
            passes.append({"pass": "resample_retry", "elapsed_s": resample_elapsed_s})

            text, metrics_csv_text, cell, retry_pass_entry, srsue_retry_info = (
                self._apply_srsue_retry(
                    data_path=resampled.data_path, rate_hz=resampled.actual_rate_hz,
                    duration_s=resampled_duration_s, stop_markers=_STOP_MARKERS,
                    text=r_text, metrics_csv_text=r_metrics_csv_text, stop_reason=r_stop_reason,
                    elapsed_s=resample_elapsed_s, pass_label="resample_retry",
                )
            )
        else:
            text, metrics_csv_text, cell, retry_pass_entry, srsue_retry_info = (
                self._apply_srsue_retry(
                    data_path=capture.data_path, rate_hz=capture.actual_rate_hz,
                    duration_s=duration_s, stop_markers=_STOP_MARKERS,
                    text=text, metrics_csv_text=metrics_csv_text, stop_reason=stop_reason,
                    elapsed_s=first_elapsed_s, pass_label="first",
                )
            )
        if retry_pass_entry is not None:
            passes.append(retry_pass_entry)

        metrics = parse_metrics_csv(metrics_csv_text, cell.pci) if cell is not None else None

        report = build_cell_report(
            text,
            centre_freq_hz=capture.actual_centre_hz,
            timestamp_utc=timestamp_utc,
            decoder=_DECODER_VERSION,
            source=source,
            metrics=metrics,
            rssi_dbm=rssi_dbm,
            decode_timing={"passes": passes},
        )
        report.extra["srsue_retry"] = srsue_retry_info
        return report, passes

    # ------------------------------------------------------------------
    # M21.2: thin-decoder-first flow (docs/ARCHITECTURE.md D62). Only reached
    # with `thin_decoder=True`.
    # ------------------------------------------------------------------

    def _thin_flow(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None, *, hinted_entry: bool
    ) -> list[CellReport]:
        """Tool-first decode, one `tools/lte_sib1_file` run per MIB-confirmed
        candidate PCI, then today's srsue path as the fallback.

"""
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        rssi_dbm = read_rssi_dbm(capture.meta_path)
        passes: list[dict[str, object]] = []

        hint_cells = self._thin_hint_cells(hint)
        search = self._thin_cellsearch(capture)
        passes.append({"pass": "thin_cellsearch", "elapsed_s": search["elapsed_s"]})
        candidates = self._thin_merge_candidates(hint_cells, search["cells"])

        resample_state: dict[str, Any] = {"done": False, "capture": None, "error": None}
        records: list[dict[str, Any]] = []
        chosen_by_pci: dict[int, dict[str, Any]] = {}
        all_rejected: list[dict[str, Any]] = []
        for cand in candidates:
            record, chosen, rejected = self._thin_run_candidate(
                cand, capture, resample_state, passes
            )
            records.append(record)
            all_rejected.extend(rejected)
            if chosen is not None:
                chosen_by_pci[cand["pci"]] = chosen

        decoded_pcis = {
            r["pci"] for r in records if r["confidence"] == sib1_tool.CONFIDENCE_DECODED
        }
        not_decoded = sorted(r["pci"] for r in records if r["pci"] not in decoded_pcis)
        # A record's confidence is None only when its run could not be evaluated
        # (`record["error"]` says why); "unverified" and "partial" are clean results.
        not_evaluated = sorted(r["pci"] for r in records if r["confidence"] is None)
        unverified = sorted(
            r["pci"] for r in records if r["confidence"] == sib1_tool.CONFIDENCE_UNVERIFIED
        )
        partial = sorted(
            r["pci"] for r in records if r["confidence"] == sib1_tool.CONFIDENCE_PARTIAL
        )
        # An `unverified` candidate triggers the fallback only if corroborated
        # (see `_THIN_FALLBACK_MIN_DETECTIONS`); an unreported count (None) is
        # treated as corroborated, the conservative choice.
        cand_by_pci = {c["pci"]: c for c in candidates}

        def _corroborated(pci: int) -> bool:
            cand = cand_by_pci[pci]
            if SOURCE_STAGE_C in cand["sources"]:
                return True
            detections = cand.get("cellsearch_detections")
            return detections is None or detections >= _THIN_FALLBACK_MIN_DETECTIONS

        unverified_corroborated = [p for p in unverified if _corroborated(p)]
        unverified_uncorroborated = [p for p in unverified if not _corroborated(p)]
        triggers: list[str] = []
        if not records:
            triggers.append(FALLBACK_NO_CANDIDATES)
        else:
            if not decoded_pcis:
                triggers.append(FALLBACK_NO_DECODED_CELL)
            if not_evaluated:
                triggers.append(FALLBACK_CANDIDATE_NOT_EVALUATED)
            if unverified_corroborated:
                triggers.append(FALLBACK_CONFIRMED_UNVERIFIED)

        tool_reports: dict[int, CellReport] = {}
        for pci, chosen in chosen_by_pci.items():
            tool_reports[pci] = self._thin_build_report(
                chosen, capture, timestamp_utc=timestamp_utc, rssi_dbm=rssi_dbm
            )

        fallback: dict[str, Any] | None = None
        fallback_report: CellReport | None = None
        fallback_passes: list[dict[str, object]] = []
        if triggers:
            logger.info(
                "lte %.3f MHz: thin decoder did not decode every candidate (%s) -- "
                "running the srsue path", capture.actual_centre_hz / 1e6, triggers,
            )
            fallback = {
                "trigger": triggers, "pcis_not_decoded": not_decoded,
                "pcis_not_evaluated": not_evaluated, "pcis_unverified": unverified,
                "pcis_unverified_uncorroborated": unverified_uncorroborated,
                "srsue_report": None, "elapsed_s": None,
            }
            started = time.perf_counter()
            try:
                fallback_report = self._thin_srsue_fallback(capture, hint, hinted_entry)
            except Exception as exc:  # noqa: BLE001 -- recorded; re-raised below if nothing else was found
                fallback["error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("lte thin decoder: the srsue fallback raised %s", fallback["error"])
                if not tool_reports:
                    raise
            fallback["elapsed_s"] = round(time.perf_counter() - started, 4)
            if fallback_report is not None:
                fallback_passes = list(
                    (fallback_report.extra.get("decode_timing") or {}).get("passes") or []
                )

        emitted, fallback_note = self._merge_fallback(tool_reports, fallback_report)
        if fallback is not None and fallback_note is not None:
            fallback.update(fallback_note)

        if fallback is None:
            path = PATH_THIN
        elif tool_reports:
            path = PATH_THIN_PLUS_FALLBACK
        else:
            path = PATH_SRSUE_FALLBACK
        decode_path = {
            "thin_decoder_enabled": True,
            "path": path,
            "tool_options": {
                "harq_combine": _THIN_HARQ_COMBINE,
                "min_sss_ratio": _THIN_MIN_SSS_RATIO,
            },
            "partial_pcis_without_fallback": partial if fallback is None else [],
            "unverified_pcis_without_fallback": (
                unverified_uncorroborated if fallback is None else []),
            "candidate_search": {
                "window_s": _THIN_CELLSEARCH_WINDOW_S,
                "all_pcis": _THIN_CELLSEARCH_ALL_PCIS,
                "min_detections": _THIN_CELLSEARCH_MIN_DETECTIONS,
                "elapsed_s": search["elapsed_s"],
                "error": search["error"],
                "passband_clipped": search["passband_clipped"],
                "cells": [
                    {"pci": c["pci"], "sources": list(c["sources"]),
                     **({"detections": c["cellsearch_detections"]}
                        if c.get("cellsearch_detections") is not None else {})}
                    for c in candidates
                ],
            },
            "candidates": records,
            "fallback": fallback,
        }
        out: list[CellReport] = []
        for report in emitted:
            extra = report.extra
            extra["decode_path"] = copy.deepcopy(decode_path)
            extra["rejected_mibs"] = copy.deepcopy(all_rejected)
            # Cell search, each tool run, any resample, then the fallback's own
            # srsue passes (an emitted srsue report already carries those).
            extra["decode_timing"] = {"passes": [*passes, *fallback_passes]}
            out.append(report)
        return out

    @staticmethod
    def _thin_hint_cells(hint: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        cells = hint.get("cells") if isinstance(hint, Mapping) else None
        return [dict(c) for c in cells if isinstance(c, Mapping)] if cells else []

    def _thin_cellsearch(self, capture: CaptureResult) -> dict[str, Any]:
        """A fresh cell search on this capture. A helper error, a missing
        helper binary or a rejected capture is recorded (and logged) and the
        flow continues with whatever candidates the hint gave."""
        from cellscan.survey import lte_cellsearch  # lazy: pulls numpy/scipy in

        started = time.perf_counter()
        error: str | None = None
        cells: list[Any] = []
        clipped = False
        try:
            results = lte_cellsearch.scan_capture(
                capture.meta_path, [capture.actual_centre_hz], window_s=_THIN_CELLSEARCH_WINDOW_S,
                all_pcis=_THIN_CELLSEARCH_ALL_PCIS,
            )
            result = results[0] if results else None
            if result is None:
                error = "cell search returned no result"
            else:
                error = result.error
                cells = list(result.cells)
                clipped = bool(result.passband_clipped)
        except Exception as exc:  # noqa: BLE001 -- recorded: rule 8
            error = f"{type(exc).__name__}: {exc}"
        if error:
            logger.warning(
                "lte %.3f MHz: thin decoder cell search failed: %s",
                capture.actual_centre_hz / 1e6, error,
            )
        return {
            "cells": cells, "error": error, "passband_clipped": clipped,
            "elapsed_s": round(time.perf_counter() - started, 4),
        }

    @staticmethod
    def _thin_clean(n_rb: Any, frame_type: Any, cfo_hz: Any) -> dict[str, Any]:
        ft = str(frame_type).lower() if frame_type is not None else None
        return {
            "n_rb": int(n_rb) if n_rb is not None else None,
            "frame_type": ft if ft in _FRAME_TYPES else None,
            "cfo_hz": float(cfo_hz) if cfo_hz is not None else None,
        }

    def _thin_merge_candidates(
        self, hint_cells: list[dict[str, Any]], search_cells: list[Any]
    ) -> list[dict[str, Any]]:
        by_pci: dict[int, dict[str, Any]] = {}

        def add(pci: Any, source: str, values: dict[str, Any]) -> None:
            if pci is None:
                return
            cand = by_pci.setdefault(int(pci), {"pci": int(pci), "sources": [], "by_source": {}})
            if source not in cand["by_source"]:
                cand["sources"].append(source)
                cand["by_source"][source] = values

        for cell in hint_cells:
            add(cell.get("pci"), SOURCE_STAGE_C,
                self._thin_clean(cell.get("n_rb"), cell.get("frame_type"), cell.get("cfo_hz")))
        search_detections: dict[int, int] = {}
        for cell in search_cells:
            add(cell.pci, SOURCE_CELLSEARCH, self._thin_clean(cell.n_rb, cell.frame_type, cell.cfo_hz))
            if getattr(cell, "detections", None) is not None:
                search_detections.setdefault(int(cell.pci), int(cell.detections))

        out: list[dict[str, Any]] = []
        for pci in sorted(by_pci):
            cand = by_pci[pci]
            disagreement: dict[str, Any] = {}
            for key in ("n_rb", "frame_type"):
                values = {
                    src: v[key] for src, v in cand["by_source"].items() if v[key] is not None
                }
                cand[key] = values.get(SOURCE_CELLSEARCH, values.get(SOURCE_STAGE_C))
                if len(set(values.values())) > 1:
                    disagreement[key] = values
            cand["source_disagreement"] = disagreement or None
            cand["cfo_hz_by_source"] = {src: v["cfo_hz"] for src, v in cand["by_source"].items()}
            cand["cellsearch_detections"] = search_detections.get(pci)
            out.append(cand)
        return out

    def _thin_resampled(
        self, capture: CaptureResult, state: dict[str, Any], passes: list[dict[str, object]]
    ) -> CaptureResult | None:
        """The 23.04 MS/s resample, once per capture, shared by every 75-PRB candidate."""
        if not state["done"]:
            state["done"] = True
            started = time.perf_counter()
            try:
                state["capture"] = read_capture_result(_resample_to_23p04(capture.meta_path))
            except Exception as exc:  # noqa: BLE001 -- recorded per candidate: rule 8
                state["error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("lte thin decoder: resample failed: %s", state["error"])
            passes.append({"pass": "thin_resample", "elapsed_s": round(time.perf_counter() - started, 4)})
        return state["capture"]

    def _thin_run_candidate(
        self,
        cand: dict[str, Any],
        capture: CaptureResult,
        resample_state: dict[str, Any],
        passes: list[dict[str, object]],
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
        """One candidate -> (provenance record, the run to build a report
        from or None, that candidate's rejected-MIB diagnostics)."""
        pci, n_rb = cand["pci"], cand["n_rb"]
        record: dict[str, Any] = {
            "pci": pci, "sources": list(cand["sources"]), "n_rb": n_rb,
            "frame_type": cand["frame_type"],
            "cfo_hz_by_source": cand["cfo_hz_by_source"],
            "source_disagreement": cand["source_disagreement"],
            "confidence": None, "error": None, "timed_out": False,
            "elapsed_s": None, "wisdom_extended": None, "file": None, "runs": [],
        }
        if cand.get("cellsearch_detections") is not None:
            record["cellsearch_detections"] = cand["cellsearch_detections"]
        required_rate = LTE_PRB_TO_SAMPLE_RATE_HZ.get(n_rb) if n_rb is not None else None
        data_path: Path
        rate_hz: float
        if n_rb is None:
            record["error"] = ERROR_NO_N_RB
        elif required_rate is None:
            record["error"] = ERROR_UNSUPPORTED_N_RB
        elif abs(capture.actual_rate_hz - required_rate) <= _RATE_TOLERANCE_HZ:
            data_path, rate_hz = capture.data_path, capture.actual_rate_hz
        elif n_rb == _PRB_NEEDING_RESAMPLE:
            resampled = self._thin_resampled(capture, resample_state, passes)
            if resampled is None:
                record["error"] = f"resample_failed: {resample_state['error']}"
            else:
                data_path, rate_hz = resampled.data_path, resampled.actual_rate_hz
        else:
            record["error"] = ERROR_RATE_MISMATCH
            record["capture_rate_hz"] = capture.actual_rate_hz
            record["required_rate_hz"] = required_rate
        if record["error"] is not None:
            logger.warning(
                "lte thin decoder: PCI %d not run (%s)", pci, record["error"],
            )
            return record, None, []

        frame_types = [cand["frame_type"]] if cand["frame_type"] else list(_FRAME_TYPES)
        chosen: dict[str, Any] | None = None
        rejected: list[dict[str, Any]] = []
        total = 0.0
        for ft in frame_types:
            run_rec: dict[str, Any] = {
                "frame_type": ft, "confidence": None, "error": None, "timed_out": False,
                "elapsed_s": None, "wisdom_extended": None, "file": data_path.stem,
            }
            record["runs"].append(run_rec)
            try:
                # No CFO seed (see `_thin_flow`): Stage C's CFO is from another
                # capture/tune; same-capture seeding is an untested option.
                result = sib1_tool.run_sib1_tool(
                    data_path, sample_rate_hz=rate_hz, pci=pci, prb=n_rb, frame_type=ft,
                    cfo_hz=None, harq_combine=_THIN_HARQ_COMBINE,
                    min_sss_ratio=_THIN_MIN_SSS_RATIO, timeout_s=self._thin_decoder_timeout_s,
                )
            except (sib1_tool.Sib1ToolError, ValueError) as exc:
                run_rec["error"] = f"{type(exc).__name__}: {exc}"
                logger.warning("lte thin decoder: PCI %d %s: %s", pci, ft, run_rec["error"])
                continue
            run_rec["elapsed_s"] = round(result.elapsed_s, 4)
            run_rec["timed_out"] = bool(result.timed_out)
            run_rec["wisdom_extended"] = result.wisdom_extended
            total += result.elapsed_s
            passes.append({"pass": f"thin_sib1_pci{pci}_{ft}", "elapsed_s": round(result.elapsed_s, 4)})
            if result.error is not None or result.run is None:
                run_rec["error"] = result.error or "tool returned no run"
                logger.warning("lte thin decoder: PCI %d %s: %s", pci, ft, run_rec["error"])
                continue
            fields = sib1_tool.report_fields(result.run)
            run_rec["confidence"] = fields["confidence"]
            rejected.extend(fields["extra"].get("rejected_mibs") or [])
            chosen_run = {"fields": fields, "data_path": data_path, "frame_type": ft}
            if fields["confidence"] in (sib1_tool.CONFIDENCE_DECODED, sib1_tool.CONFIDENCE_PARTIAL):
                chosen = chosen_run
                break
        last = record["runs"][-1]
        record["confidence"] = (
            chosen["fields"]["confidence"] if chosen is not None else last["confidence"]
        )
        record["frame_type"] = chosen["frame_type"] if chosen is not None else cand["frame_type"]
        record["error"] = None if chosen is not None else last["error"]
        record["timed_out"] = any(r["timed_out"] for r in record["runs"])
        record["elapsed_s"] = round(total, 4)
        record["wisdom_extended"] = (
            None if all(r["wisdom_extended"] is None for r in record["runs"])
            else any(bool(r["wisdom_extended"]) for r in record["runs"])
        )
        record["file"] = data_path.stem
        return record, chosen, rejected

    @staticmethod
    def _thin_build_report(
        chosen: dict[str, Any], capture: CaptureResult, *, timestamp_utc: str,
        rssi_dbm: float | None,
    ) -> CellReport:
        """One `CellReport` from one decoded/partial tool run -- the same
        timestamp, centre, ARFCN/band and RSSI the srsue path fills, from the
        same helpers. RSRP/RSRQ/SNR are None: the tool reports none."""
        fields = chosen["fields"]
        band, arfcn = _resolve_band_and_arfcn(capture.actual_centre_hz)
        extra: dict[str, Any] = dict(fields["extra"])
        if rssi_dbm is not None:
            extra["power_calibrated"] = False
        return CellReport(
            schema_version=SCHEMA_VERSION,
            technology="lte",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=capture.actual_centre_hz,
            bandwidth_hz=fields["bandwidth_hz"],
            arfcn=arfcn,
            band=band,
            cell_id=fields["cell_id"],
            pci=fields["pci"],
            plmn=fields["plmn"],
            tac_lac=fields["tac_lac"],
            rssi_dbm=rssi_dbm,
            rsrp_dbm=None,
            rsrq_db=None,
            snr_db=None,
            decoder=_THIN_DECODER_VERSION,
            source=f"sigmf:{chosen['data_path'].stem}",
            confidence=fields["confidence"],
            extra=extra,
        )

    def _thin_srsue_fallback(
        self, capture: CaptureResult, hint: Mapping[str, Any] | None, hinted_entry: bool
    ) -> CellReport:
        """Today's srsue path, byte for byte: `decode()`'s body when the thin
        flow was entered through `decode()`, `decode_with_hint()`'s when through
        that -- with a hint holding only today's `n_rb` key (or none)."""
        if not hinted_entry:
            return self._srsue_decode(capture)[0]
        n_rb = hint.get("n_rb") if isinstance(hint, Mapping) else None
        srsue_hint = {"n_rb": n_rb} if n_rb is not None else None
        return self._srsue_decode_with_hint(capture, srsue_hint)[0]

    @staticmethod
    def _identity_dict(report: CellReport) -> dict[str, Any]:
        return {
            "plmn": report.plmn.to_dict() if report.plmn is not None else None,
            "tac_lac": report.tac_lac,
            "cell_id": report.cell_id,
        }

    def _merge_fallback(
        self, tool_reports: dict[int, CellReport], fallback: CellReport | None
    ) -> tuple[list[CellReport], dict[str, Any] | None]:
        """Merge the srsue report `R` with the tool reports `T`: one report per
        (carrier, PCI), every disagreement recorded, none reconciled.

        * `R.pci is None`: emit `R` only if `T` is empty.
        * `R.pci` is the PCI of a `decoded` tool report: `R` is not emitted;
          whether (plmn, tac_lac, cell_id) agree is recorded, both sets when
          they differ. (A `partial` `R` has no identity to compare: recorded
          as such, not as a disagreement.)
        * `R.pci` is the PCI of a `partial` tool report: `R` replaces it only if
          `R` is `decoded`; otherwise the tool's partial stays.
        * any other PCI: `R` is its own report.

        **Identity conflict** (never pair a PCI from one cell with a SIB1 from
        another): an `R` about to be emitted whose `cell_id` equals the
        `cell_id` of a *decoded tool report of a different PCI* is emitted with
        PLMN/TAC/cell_id and the identity-derived `extra` keys withheld and
        `confidence="partial"`; the withheld values are recorded.
        """
        ordered = [tool_reports[p] for p in sorted(tool_reports)]
        if fallback is None:
            return ordered, None
        note: dict[str, Any] = {
            "srsue_report": {
                "pci": fallback.pci, "confidence": fallback.confidence,
                **self._identity_dict(fallback), "emitted": False,
            },
        }
        srsue_note = note["srsue_report"]
        if fallback.pci is None:
            if not ordered:
                srsue_note["emitted"] = True
                return [fallback], note
            return ordered, note

        same = tool_reports.get(fallback.pci)
        emit_fallback = True
        if same is not None and same.confidence == sib1_tool.CONFIDENCE_DECODED:
            emit_fallback = False
            if fallback.confidence == sib1_tool.CONFIDENCE_DECODED:
                mine, theirs = self._identity_dict(same), self._identity_dict(fallback)
                if mine == theirs:
                    note["agreement"] = True
                else:
                    note["agreement"] = False
                    note["disagreement"] = {"thin": mine, "srsue": theirs}
            else:
                note["agreement"] = None
                note["agreement_note"] = "srsue report is not decoded; it has no identity to compare"
        elif same is not None and fallback.confidence != sib1_tool.CONFIDENCE_DECODED:
            emit_fallback = False  # keep the tool's partial; srsue did not do better
            note["kept_tool_partial_pci"] = same.pci
        elif same is not None:
            note["replaced_tool_partial_pci"] = same.pci

        if not emit_fallback:
            return ordered, note

        out_report = fallback
        if fallback.cell_id is not None:
            for t in ordered:
                if (
                    t.confidence == sib1_tool.CONFIDENCE_DECODED
                    and t.cell_id == fallback.cell_id
                    and t.pci != fallback.pci
                ):
                    note["identity_conflict"] = {
                        "withheld": self._identity_dict(fallback),
                        "verified_by_tool_for_pci": t.pci,
                        "srsue_pci": fallback.pci,
                    }
                    logger.warning(
                        "lte: srsue reported PCI %s with cell_id %s, but the thin decoder "
                        "verified that cell_id for PCI %s -- identity withheld",
                        fallback.pci, fallback.cell_id, t.pci,
                    )
                    out_report = self._withhold_identity(fallback)
                    break
        srsue_note["emitted"] = True
        merged = [r for r in ordered if r.pci != fallback.pci] + [out_report]
        merged.sort(key=lambda r: (r.pci is None, r.pci if r.pci is not None else -1))
        return merged, note

    @staticmethod
    def _withhold_identity(report: CellReport) -> CellReport:
        extra = {k: v for k, v in report.extra.items() if k not in _IDENTITY_DERIVED_EXTRA_KEYS}
        return replace(
            report, plmn=None, tac_lac=None, cell_id=None, confidence="partial", extra=extra,
        )
