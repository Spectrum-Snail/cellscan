# SPDX-License-Identifier: AGPL-3.0-or-later
"""SigMF metadata reader — the pure-function half of Layer 1's Capturer.

docs/CAPTURE_INTERFACE.md §8.5 lists every field cellscan reads. This module
does exactly that and nothing else: it does not decide whether a capture is
*acceptable* — that policy is cellscan/capture/ota_runner.py's job, per
docs/ARCHITECTURE.md §3. A capture that failed the OTA capture tool's own quality gate
is still well-formed metadata describing a rejected capture, and parses here
without error.

The only things that raise are metadata that cannot be trusted at all:
malformed JSON or a missing required field, or a data file that disagrees
with what the metadata says was written — docs/CAPTURE_INTERFACE.md §8.4, a
SIGINT-interrupted capture.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cellscan.capture.base import DEFAULT_CAPTURE_BACKEND, CaptureResult

# cf32_le: interleaved float32 I/Q, one channel. docs/CAPTURE_INTERFACE.md §8.5.
BYTES_PER_SAMPLE = 8


class MalformedSigMFError(Exception):
    """The .sigmf-meta is missing a required field, or is not valid JSON."""


class InterruptedCaptureError(Exception):
    """The .sigmf-data is missing, or its size disagrees with ota:sample_count.

    docs/CAPTURE_INTERFACE.md §8.4: SIGINT leaves whatever SigMFWriter had
    already flushed, with no signal handler to finalize it. Either symptom
    means the capture must be discarded, never decoded.
    """


def _load(meta_path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedSigMFError(f"{meta_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise MalformedSigMFError(f"{meta_path}: top level is not a JSON object")
    return raw


def _require(d: dict[str, Any], key: str, meta_path: Path) -> Any:
    try:
        return d[key]
    except KeyError:
        raise MalformedSigMFError(f"{meta_path}: missing required field {key!r}") from None


def _require_dict(raw: dict[str, Any], key: str, meta_path: Path) -> dict[str, Any]:
    value = _require(raw, key, meta_path)
    if not isinstance(value, dict):
        raise MalformedSigMFError(f"{meta_path}: {key!r} is not a JSON object")
    return value


def _require_first(raw: dict[str, Any], key: str, meta_path: Path) -> dict[str, Any]:
    value = _require(raw, key, meta_path)
    if not isinstance(value, list) or not value or not isinstance(value[0], dict):
        raise MalformedSigMFError(f"{meta_path}: {key!r} is missing, empty, or malformed")
    return value[0]


def read_iq_deleted(meta_path: Path) -> bool:
    """`global.cellscan:iq_deleted` -- docs/REPORTING.md §5.

    Absent or false means the ordinary interrupted-capture check applies;
    true means a missing `.sigmf-data` is expected (deliberate retention
    deletion, not a SIGINT-truncated capture) and must not raise.
    """
    glob = _require_dict(_load(meta_path), "global", meta_path)
    return bool(glob.get("cellscan:iq_deleted", False))


def read_receiver_mode(meta_path: Path) -> str:
    """`global.ota:receiver_mode` — must be `"raw"` (docs/ARCHITECTURE.md §3).

    Not part of CaptureResult: docs/ARCHITECTURE.md §3 defines that dataclass
    without this field, so it is read separately rather than widening an
    already-implemented, spec-matched shape for one caller-side check.
    """
    glob = _require_dict(_load(meta_path), "global", meta_path)
    return str(_require(glob, "ota:receiver_mode", meta_path))


def read_datatype(meta_path: Path) -> str:
    """`global.core:datatype` (required), e.g. `"cf32_le"`."""
    glob = _require_dict(_load(meta_path), "global", meta_path)
    return str(_require(glob, "core:datatype", meta_path))


def read_capture_provenance(meta_path: Path) -> dict[str, Any] | None:
    """What a recording says about where it came from, or None for a native one.

    None unless `global.ota:capture_backend` names a backend other than
    DEFAULT_CAPTURE_BACKEND, so an OTA recording (which never carries the key)
    has no provenance block. Unknown counters are reported as "unknown", never
    as zero or stable.
    """
    raw = _load(meta_path)
    glob = _require_dict(raw, "global", meta_path)
    backend = str(glob.get("ota:capture_backend", DEFAULT_CAPTURE_BACKEND))
    if backend == DEFAULT_CAPTURE_BACKEND:
        return None
    annotations = raw.get("annotations")
    ann0 = annotations[0] if isinstance(annotations, list) and annotations else None
    ann0 = ann0 if isinstance(ann0, dict) else {}
    dropped = ann0.get("ota:dropped_sample_count")
    unstable = ann0.get("ota:stream_unstable")
    assertions = glob.get("cellscan:assertions")
    import_record = glob.get("cellscan:import")
    return {
        "backend": backend,
        "source_name": import_record.get("source_name") if isinstance(import_record, dict) else None,
        "rate_verified": bool(glob.get("ota:actual_rate_verified", False)),
        "rate_evidence": str(glob.get("ota:actual_rate_evidence", "")),
        "dropped_samples": "unknown" if dropped is None else int(dropped),
        "stream_stability": (
            "unknown" if unstable is None else ("unstable" if unstable else "stable")
        ),
        "assertions": dict(assertions) if isinstance(assertions, dict) else {},
    }


def read_rssi_dbm(meta_path: Path) -> float | None:
    """`ota:rms_dbfs` (annotations[0]) + `ota:reference_level_readback_dbm`
    (global) -- docs/CAPTURE_INTERFACE.md §8.5, docs/ROADMAP.md M9 item 3.

"""
    raw = _load(meta_path)
    glob = raw.get("global")
    annotations = raw.get("annotations")
    ann0 = annotations[0] if isinstance(annotations, list) and annotations else None
    if not isinstance(glob, dict) or not isinstance(ann0, dict):
        return None

    rms_dbfs = ann0.get("ota:rms_dbfs")
    reflevel_dbm = glob.get("ota:reference_level_readback_dbm")
    if rms_dbfs is None or reflevel_dbm is None:
        return None
    return float(rms_dbfs) + float(reflevel_dbm)


def read_capture_datetime_utc(meta_path: Path) -> str:
    """`captures[0].core:datetime` -- `CellReport.timestamp_utc`'s source
    (docs/CAPTURE_INTERFACE.md §8.5), not the wall-clock time a decode
    happens to run at. Not part of CaptureResult for the same reason as
    read_receiver_mode: docs/ARCHITECTURE.md §3's dataclass doesn't carry
    it, so it is read on the side rather than widening that shape.
    """
    raw = _load(meta_path)
    capture0 = _require_first(raw, "captures", meta_path)
    return str(_require(capture0, "core:datetime", meta_path))


def read_capture_result(meta_path: Path) -> CaptureResult:
    """Parse one `.sigmf-meta` into a `CaptureResult`.

    Raises `MalformedSigMFError` for missing fields or unparseable JSON, and
    `InterruptedCaptureError` if the `.sigmf-data` is absent or its size does
    not match `ota:sample_count * BYTES_PER_SAMPLE`. Does not evaluate
    `quality_passed`, `rate_verified`, `receiver_mode`, or
    `dropped_sample_count` against any policy — that belongs to the caller.
    """
    raw = _load(meta_path)
    glob = _require_dict(raw, "global", meta_path)
    capture0 = _require_first(raw, "captures", meta_path)
    ann0 = _require_first(raw, "annotations", meta_path)

    try:
        sample_count = int(_require(glob, "ota:sample_count", meta_path))
        result = CaptureResult(
            data_path=meta_path.with_suffix(".sigmf-data"),
            meta_path=meta_path,
            requested_rate_hz=float(_require(glob, "ota:requested_sample_rate_hz", meta_path)),
            actual_rate_hz=float(_require(glob, "ota:actual_sample_rate_hz", meta_path)),
            rate_verified=bool(_require(glob, "ota:actual_rate_verified", meta_path)),
            decimation=str(_require(glob, "ota:selected_decimation", meta_path)),
            actual_centre_hz=float(_require(capture0, "core:frequency", meta_path)),
            sample_count=sample_count,
            quality_passed=bool(_require(ann0, "ota:quality_passed", meta_path)),
            # Required keys, but JSON null means the source could not know:
            # read as None, never bool(None)/int(None).
            dropped_sample_count=(
                None if (dropped := _require(ann0, "ota:dropped_sample_count", meta_path)) is None
                else int(dropped)
            ),
            stream_unstable=(
                None if (unstable := _require(ann0, "ota:stream_unstable", meta_path)) is None
                else bool(unstable)
            ),
            # Both default rather than _require(): metadata written before
            # docs/CAPTURE_INTERFACE.md §13's fix (or a test fixture that
            # predates it) won't carry these keys at all. Defaulting
            # reference_level_verified to True rather than retroactively
            # flagging every pre-fix capture as unverified with no evidence
            # either way; reference_level_readback_dbm to 0.0, matching what
            # the legacy profile always wrote pre-fix regardless of outcome.
            reference_level_readback_dbm=float(glob.get("ota:reference_level_readback_dbm", 0.0)),
            reference_level_verified=bool(glob.get("ota:reference_level_verified", True)),
            requested_dwell_s=(
                float(glob["ota:requested_dwell_s"])
                if "ota:requested_dwell_s" in glob else None
            ),
            capture_start_utc=(
                str(glob["ota:capture_start_utc"])
                if "ota:capture_start_utc" in glob else None
            ),
            capture_completion_utc=(
                str(glob["ota:capture_completion_utc"])
                if "ota:capture_completion_utc" in glob else None
            ),
            capture_elapsed_s=(
                float(glob["ota:capture_elapsed_s"])
                if "ota:capture_elapsed_s" in glob else None
            ),
            requested_sample_count=(
                int(glob["ota:requested_sample_count"])
                if "ota:requested_sample_count" in glob else None
            ),
            timing_valid=(
                bool(glob["ota:capture_timing_valid"])
                if "ota:capture_timing_valid" in glob else None
            ),
            timing_rejection_reason=(
                str(glob["ota:capture_timing_rejection_reason"])
                if "ota:capture_timing_rejection_reason" in glob else None
            ),
            stream_operations=tuple(glob.get("ota:stream_operations", ())),
            capture_backend=str(glob.get("ota:capture_backend", DEFAULT_CAPTURE_BACKEND)),
        )
    except (TypeError, ValueError) as exc:
        raise MalformedSigMFError(f"{meta_path}: {exc}") from exc

    # docs/REPORTING.md §5: checked *before* the interrupted-capture check --
    # a deliberately deleted .sigmf-data looks identical to a SIGINT-truncated
    # one (missing file) unless this flag says otherwise.
    if bool(glob.get("cellscan:iq_deleted", False)):
        return result

    if not result.data_path.is_file():
        raise InterruptedCaptureError(
            f"{meta_path}: expected data file {result.data_path} is missing "
            "-- SIGINT-interrupted capture, per docs/CAPTURE_INTERFACE.md §8.4"
        )
    actual_size = result.data_path.stat().st_size
    expected_size = sample_count * BYTES_PER_SAMPLE
    if actual_size != expected_size:
        raise InterruptedCaptureError(
            f"{meta_path}: {result.data_path} is {actual_size} bytes, "
            f"expected {expected_size} ({sample_count} samples x "
            f"{BYTES_PER_SAMPLE} bytes) -- SIGINT-interrupted capture, per "
            "docs/CAPTURE_INTERFACE.md §8.4"
        )

    if result.requested_sample_count is not None:
        expected_sample_count = result.requested_sample_count
        resample_ratio = glob.get("cellscan:resample_ratio")
        if resample_ratio is not None:
            # tools/resample_capture.py stamps this on a derived file and
            # deliberately leaves ota:requested_sample_count as the source
            # capture's device-level request (provenance, not a promise about
            # the derived sample count) -- rule 5, and the CLAUDE.md fix note
            # this check was added against. The tool only ever feeds
            # resample_poly whole multiples of `down` input samples
            # (`usable = (buf.size // down) * down`, carrying the remainder
            # forward as `carry`), and its overlap-add bookkeeping makes each
            # chunk's kept output tile the previous chunk's exactly, so the
            # derived file holds exactly floor(N/down)*up samples of the
            # original request N -- verified empirically in
            # tests/test_sigmf.py against the real tool, not assumed.
            up, down = _parse_resample_ratio(resample_ratio, meta_path)
            expected_sample_count = (result.requested_sample_count // down) * up
        if expected_sample_count != result.sample_count:
            raise InterruptedCaptureError(
                f"{meta_path}: returned {result.sample_count} samples, expected "
                f"{expected_sample_count} (requested_sample_count="
                f"{result.requested_sample_count}"
                + (f", resample_ratio={resample_ratio!r}" if resample_ratio is not None else "")
                + ") -- capture sample-count mismatch"
            )

    return result


def _parse_resample_ratio(resample_ratio: Any, meta_path: Path) -> tuple[int, int]:
    """Parse `global.cellscan:resample_ratio`, written as `"<up>/<down>"` by
    tools/resample_capture.py. Both must be positive integers."""
    if not isinstance(resample_ratio, str) or "/" not in resample_ratio:
        raise MalformedSigMFError(
            f"{meta_path}: cellscan:resample_ratio {resample_ratio!r} is not "
            "an '<up>/<down>' string"
        )
    up_str, _, down_str = resample_ratio.partition("/")
    try:
        up, down = int(up_str), int(down_str)
    except ValueError:
        raise MalformedSigMFError(
            f"{meta_path}: cellscan:resample_ratio {resample_ratio!r} does not "
            "parse as two integers"
        ) from None
    if up <= 0 or down <= 0:
        raise MalformedSigMFError(
            f"{meta_path}: cellscan:resample_ratio {resample_ratio!r} must have "
            "positive up and down"
        )
    return up, down
