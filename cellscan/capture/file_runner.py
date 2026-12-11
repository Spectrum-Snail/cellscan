# SPDX-License-Identifier: AGPL-3.0-or-later
"""``file`` backend: present a recorded SigMF capture as a ``CaptureResult``.

Nothing here imports or runs anything radio-related. The recording is STAGED
under ``<output_root>/file_input/``: the metadata is copied, the data is a
symlink to the resolved source. Everything downstream (decoders, derived
resamples, retention, purge) sees only the staged paths, so the operator's
source files are unreachable by any cleanup. Recordings from other tools must
first go through ``cellscan import-sigmf``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, CaptureResult
from cellscan.capture.gate import rejection_reasons
from cellscan.capture.sigmf import (
    InterruptedCaptureError,
    MalformedSigMFError,
    read_capture_result,
    read_datatype,
    read_receiver_mode,
)

logger = logging.getLogger("cellscan.capture.file_runner")

_CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

META_SUFFIX = ".sigmf-meta"
DATA_SUFFIX = ".sigmf-data"
STAGING_DIRNAME = "file_input"

# The only sample format cellscan's decoders read (docs/CAPTURE_INTERFACE.md §8.5).
SUPPORTED_DATATYPE = "cf32_le"

# Hz. A recording is never resampled, so its rate must equal the plugin's
# declared rate to within float representation.
RATE_MATCH_TOLERANCE_HZ = 1.0
# Hz. The same 1 Hz as docs/CAPTURE_INTERFACE.md §4.
CENTRE_MATCH_TOLERANCE_HZ = 1.0


class FileCaptureError(CaptureError):
    """The recording could not be used at all (not a gate rejection)."""


def _resolve_pair(input_path: Path) -> tuple[Path, Path]:
    name = input_path.name
    if name.endswith(META_SUFFIX):
        base = name[: -len(META_SUFFIX)]
    elif name.endswith(DATA_SUFFIX):
        base = name[: -len(DATA_SUFFIX)]
    else:
        raise FileCaptureError(
            f"{input_path}: expected a {META_SUFFIX} or {DATA_SUFFIX} file"
        )
    meta = input_path.with_name(base + META_SUFFIX)
    data = input_path.with_name(base + DATA_SUFFIX)
    for path in (meta, data):
        if not path.is_file():
            raise FileCaptureError(f"{path}: file not found (need both {META_SUFFIX} and {DATA_SUFFIX})")
    return meta, data


class FileCapturer:
    """`Capturer` over a recorded SigMF file."""

    def __init__(self, input_path: Path | None = None) -> None:
        self.input_path = Path(input_path) if input_path is not None else None

    def capture(self, request: CaptureRequest) -> CaptureResult:
        if self.input_path is None:
            raise FileCaptureError("the file capture backend needs --input <recording>")
        meta_src, data_src = _resolve_pair(self.input_path)
        if not _CAPTURE_ID_RE.match(request.capture_id):
            raise FileCaptureError(
                f"capture_id {request.capture_id!r} contains characters outside "
                f"{_CAPTURE_ID_RE.pattern}"
            )

        staging = request.output_root / STAGING_DIRNAME
        staged_meta = staging / f"{request.capture_id}{META_SUFFIX}"
        staged_data = staging / f"{request.capture_id}{DATA_SUFFIX}"
        for path in (staged_meta, staged_data):
            if path.exists() or path.is_symlink():
                raise FileCaptureError(f"{path}: already exists; refusing to overwrite")
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(meta_src, staged_meta)
        os.symlink(data_src.resolve(), staged_data)

        try:
            result = read_capture_result(staged_meta)
            receiver_mode = read_receiver_mode(staged_meta)
            datatype = read_datatype(staged_meta)
        except (MalformedSigMFError, InterruptedCaptureError) as exc:
            staged_meta.unlink(missing_ok=True)
            staged_data.unlink(missing_ok=True)
            raise FileCaptureError(
                f"{meta_src}: not a recording cellscan can read ({exc}). "
                "If it came from another tool, convert it with `cellscan import-sigmf`."
            ) from exc

        reasons = rejection_reasons(result, receiver_mode)
        if datatype != SUPPORTED_DATATYPE:
            reasons.append(f"core:datatype is {datatype!r}, not {SUPPORTED_DATATYPE!r}")
        if abs(result.actual_rate_hz - request.sample_rate_hz) > RATE_MATCH_TOLERANCE_HZ:
            reasons.append(
                f"recording rate {result.actual_rate_hz:g} Hz is not the "
                f"{request.sample_rate_hz:g} Hz the {request.technology} plugin declares "
                "for this request; cellscan does not resample recordings"
            )
        if abs(result.actual_centre_hz - request.centre_freq_hz) > CENTRE_MATCH_TOLERANCE_HZ:
            reasons.append(
                f"recording centre {result.actual_centre_hz:g} Hz disagrees with the "
                f"requested {request.centre_freq_hz:g} Hz"
            )
        if reasons:
            raise CaptureRejected(
                f"{staged_meta}: recording rejected -- {'; '.join(reasons)}", result
            )

        if result.actual_rate_hz > 0 and result.sample_count / result.actual_rate_hz < request.duration_s:
            logger.warning(
                "recording holds %.3f s, shorter than the %.3f s requested",
                result.sample_count / result.actual_rate_hz, request.duration_s,
            )
        return result
