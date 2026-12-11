# SPDX-License-Identifier: AGPL-3.0-or-later
"""Capturer protocol and CaptureResult — the Layer 1 / Layer 3 boundary.

CaptureResult is defined exactly as docs/ARCHITECTURE.md §3 specifies.
cellscan/capture/ota_runner.py (Milestone 3) is the implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# The backend a CaptureResult comes from when its metadata names none. The OTA capture tool
# never writes `ota:capture_backend`, so every OTA recording reads as this.
DEFAULT_CAPTURE_BACKEND = "ota"


@dataclass(frozen=True)
class CaptureRequest:
    """What the operator (via cellscan.cli) asked for.

    Every field here maps to a required argument of the OTA capture tool
    (docs/CAPTURE_INTERFACE.md §4) that cellscan cannot fill in with a fixed
    constant — `--label`, `--operator`, `--backend`, the receiver-mode option,
    `--capture-profile`, and `--keep-rejected-iq` are fixed per CLAUDE.md §3
    rule 4/5 and live in cellscan/capture/ota_runner.py, not here.

    `band`, `antenna`, and `environment` are operator assertions, logged as
    such — never read back as a decoded
    result. `capture_id` and `output_root` must be supplied by the caller
    rather than generated here, so the resulting `.sigmf-data`/`.sigmf-meta`
    paths are predictable in advance (docs/CAPTURE_INTERFACE.md §8.2).

    `technology` is the cellscan/plugin technology name (the plugin
    registry's key, e.g. `NrPlugin.technology == "nr"`), not necessarily
    what `--label` asserts. The label translation helper in
    `cellscan/capture/ota_runner.py` translates it to the OTA capture tool's
    own OTA --label
    vocabulary (docs/CAPTURE_INTERFACE.md §8.1: "the technology the
    operator asserted, not one the tool detected") and to the matching
    `raw_iq/<ota label>/` output subdirectory (`_predict_paths`) — the two
    vocabularies mostly coincide but diverge for NR ("nr" -> "nr5g";
    the OTA capture tool has no "nr" label, only "nr5g"). Added in M10 when a second
    technology (GSM) joined LTE — before that this was a fixed module
    constant.
    """

    centre_freq_hz: float
    bandwidth_hz: float
    sample_rate_hz: float
    duration_s: float
    gain_db: float
    band: str
    antenna: str
    environment: str
    session_id: str
    location_id: str
    capture_id: str
    output_root: Path
    technology: str


@dataclass(frozen=True)
class CaptureResult:
    """What the OTA capture tool actually did, read back from its SigMF metadata.

    docs/ARCHITECTURE.md §3. `actual_rate_hz`, `rate_verified`, and
    `decimation` come from `ota:actual_sample_rate_hz`,
    `ota:actual_rate_verified`, and `ota:selected_decimation` respectively —
    see docs/CAPTURE_INTERFACE.md §8.5.
    """

    data_path: Path            # .sigmf-data
    meta_path: Path            # .sigmf-meta
    requested_rate_hz: float
    actual_rate_hz: float      # ota:actual_sample_rate_hz — authoritative
    rate_verified: bool        # ota:actual_rate_verified — must be True
    decimation: str            # ota:selected_decimation, e.g. "1 / 32"
    actual_centre_hz: float
    sample_count: int
    quality_passed: bool
    # None means the source could not know (a recording made elsewhere), never
    # "fine": the gate fails closed on it for every live backend.
    dropped_sample_count: int | None
    stream_unstable: bool | None
    reference_level_readback_dbm: float  # ota:reference_level_readback_dbm
    # ota:reference_level_verified — False means the requested --gain was NOT
    # confirmed applied (docs/CAPTURE_INTERFACE.md §13, open defect in the OTA capture tool
    # found 2026-09-03): main/reflevel often silently rejects the
    # write. reference_level_readback_dbm still holds the true current value
    # in that case, which may differ from what --gain requested. The caller
    # decides what to do with this -- read_capture_result does not evaluate
    # it against any policy, same as quality_passed/rate_verified above.
    reference_level_verified: bool
    # Capture-integrity timing, populated by the instrumented OTA capture tool
    # metadata.  None is retained for old offline metadata; the live wrapper
    # rejects such a capture because it cannot prove fresh acquisition.
    requested_dwell_s: float | None = None
    capture_start_utc: str | None = None
    capture_completion_utc: str | None = None
    capture_elapsed_s: float | None = None
    requested_sample_count: int | None = None
    timing_valid: bool | None = None
    timing_rejection_reason: str | None = None
    stream_operations: tuple[str, ...] = ()
    # `ota:capture_backend`, defaulting to DEFAULT_CAPTURE_BACKEND. The gate
    # resolves its rules from this, not from the process's configured backend.
    capture_backend: str = DEFAULT_CAPTURE_BACKEND


class CaptureError(Exception):
    """A hard failure: bad arguments (exit 2), a subprocess timeout, or exit 1
    with no `.sigmf-meta` at all (e.g. device busy — docs/CAPTURE_INTERFACE.md
    §8.3). Not a quality rejection; see `CaptureRejected` for that.
    """


class CaptureRejected(Exception):
    """The capture ran and produced metadata, but failed cellscan's own gate.

    Carries the parsed `CaptureResult` so the caller can report *why* --
    docs/ARCHITECTURE.md §3 requires surfacing the specific reason, never a
    generic "capture failed", and never a silent retry or decode.
    """

    def __init__(self, message: str, result: CaptureResult) -> None:
        super().__init__(message)
        self.result = result


class Capturer(Protocol):
    """A source of CaptureResult from a CaptureRequest.

    The only implementation planned is the OTA capture tool subprocess wrapper
    (M2). The protocol exists so decoders depend on this interface, not on
    the OTA capture tool directly.
    """

    def capture(self, request: CaptureRequest) -> CaptureResult: ...
