# SPDX-License-Identifier: AGPL-3.0-or-later
"""``uhd`` backend: USRP SDR capture through tools/uhd_capture.py and resample.

Spawns tools/uhd_capture.py as a subprocess to perform a single capture at a legal
hardware rate (25 MS/s or 12.5 MS/s). If the requested sample rate differs,
resamples using tools/resample_capture.py. Applies the capture gate to both the
hardware capture and the derived capture, keeping the hardware source on disk.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, CaptureResult
from cellscan.capture.gate import rejection_reasons
from cellscan.capture.sigmf import (
    InterruptedCaptureError,
    MalformedSigMFError,
    read_capture_result,
    read_receiver_mode,
)
from tools.resample_capture import resample_recording

logger = logging.getLogger("cellscan.capture.uhd_runner")

_CAPTURE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

META_SUFFIX = ".sigmf-meta"
DATA_SUFFIX = ".sigmf-data"

DEFAULT_ANTENNA = "RX2"

# Hardware sample rate mapping by cellular technology.
HARDWARE_RATE_BY_TECHNOLOGY: dict[str, float] = {
    "gsm": 12_500_000.0,
    "wcdma": 12_500_000.0,
}
DEFAULT_HARDWARE_RATE_HZ = 25_000_000.0

# Subprocess overhead margin added to dwell duration.
SUBPROCESS_TIMEOUT_MARGIN_S = 60.0

# Tolerances for rate and centre frequency verification.
RATE_MATCH_TOLERANCE_HZ = 1.0
CENTRE_MATCH_TOLERANCE_HZ = 1.0


class UhdCaptureError(CaptureError):
    """Failure to execute UHD capture or hard hardware error (not a gate rejection)."""


def _uhd_capture_script() -> Path:
    """Return path to tools/uhd_capture.py relative to repo root."""
    return Path(__file__).resolve().parents[2] / "tools" / "uhd_capture.py"


def _fmt(value: float) -> str:
    """Render a numeric CLI argument cleanly without scientific notation."""
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def hardware_capture_plan(request: CaptureRequest) -> tuple[float, int, int, float]:
    """Hardware rate, rational conversion and aligned acquisition duration."""
    hw_rate = HARDWARE_RATE_BY_TECHNOLOGY.get(
        request.technology.lower(), DEFAULT_HARDWARE_RATE_HZ
    )

    # 2. Compute exact reduced rational ratio target/hardware.
    frac = Fraction(request.sample_rate_hz / hw_rate).limit_denominator(10_000)
    up, down = frac.numerator, frac.denominator
    exact_target_hz = hw_rate * up / down
    if abs(exact_target_hz - request.sample_rate_hz) > RATE_MATCH_TOLERANCE_HZ:
        raise UhdCaptureError(
            f"target rate {request.sample_rate_hz:g} Hz is not exactly reachable from "
            f"hardware rate {hw_rate:g} Hz (nearest rational {up}/{down} = {exact_target_hz:g} Hz)"
        )

    # 3. The hardware request count must be a multiple of down: round the dwell up to next multiple.
    min_hw_samples = int(math.ceil(request.duration_s * hw_rate))
    if min_hw_samples % down != 0:
        hw_sample_count = ((min_hw_samples // down) + 1) * down
    else:
        hw_sample_count = min_hw_samples

    hw_duration_s = hw_sample_count / hw_rate
    return hw_rate, up, down, hw_duration_s


def derived_rejection_reasons(result: CaptureResult, receiver_mode: str, request: CaptureRequest) -> list[str]:
    """Shared delivered-rate and centre checks, in one-shot order."""
    reasons = rejection_reasons(result, receiver_mode)

    if abs(result.actual_rate_hz - request.sample_rate_hz) > RATE_MATCH_TOLERANCE_HZ:
        reasons.append(
            f"actual sample rate {result.actual_rate_hz:g} Hz differs from requested "
            f"{request.sample_rate_hz:g} Hz by > {RATE_MATCH_TOLERANCE_HZ:g} Hz"
        )
    if abs(result.actual_centre_hz - request.centre_freq_hz) > CENTRE_MATCH_TOLERANCE_HZ:
        reasons.append(
            f"actual centre frequency {result.actual_centre_hz:g} Hz differs from requested "
            f"{request.centre_freq_hz:g} Hz by > {CENTRE_MATCH_TOLERANCE_HZ:g} Hz"
        )
    return reasons


class UhdCapturer:
    """`Capturer` protocol implementation driving USRP hardware via UHD."""

    def __init__(
        self,
        device_args: str | None = None,
        antenna: str | None = None,
    ) -> None:
        self.device_args = (
            device_args
            if device_args is not None
            else os.environ.get("CELLSCAN_UHD_ARGS", "")
        )
        self.antenna = (
            antenna
            if antenna is not None
            else os.environ.get("CELLSCAN_UHD_ANTENNA", DEFAULT_ANTENNA)
        )

    def capture(self, request: CaptureRequest) -> CaptureResult:
        # Validate capture_id and output_root per file_runner.py discipline.
        if not _CAPTURE_ID_RE.match(request.capture_id):
            raise UhdCaptureError(
                f"capture_id {request.capture_id!r} contains characters outside {_CAPTURE_ID_RE.pattern}"
            )
        if not request.output_root.is_absolute():
            raise UhdCaptureError(
                f"output_root must be absolute, got {request.output_root}"
            )

        hw_rate, up, down, hw_duration_s = hardware_capture_plan(request)

        # 4. Predict output paths and refuse existing.
        staging_dir = request.output_root / "raw_iq" / "uhd" / request.technology
        hw_stem = staging_dir / request.capture_id
        hw_meta_path = staging_dir / f"{request.capture_id}{META_SUFFIX}"
        hw_data_path = staging_dir / f"{request.capture_id}{DATA_SUFFIX}"
        result_json_path = staging_dir / f"{request.capture_id}.result.json"

        for path in (hw_meta_path, hw_data_path, result_json_path):
            if path.exists():
                raise UhdCaptureError(f"{path}: already exists; refusing to overwrite")

        staging_dir.mkdir(parents=True, exist_ok=True)

        # 5. Execute tools/uhd_capture.py with explicit subprocess timeout.
        timeout_s = hw_duration_s + SUBPROCESS_TIMEOUT_MARGIN_S
        command = [
            sys.executable,
            str(_uhd_capture_script()),
            "--args", self.device_args,
            "--centre-freq", _fmt(request.centre_freq_hz),
            "--rate", _fmt(hw_rate),
            "--gain", _fmt(request.gain_db),
            "--duration", _fmt(hw_duration_s),
            "--antenna", self.antenna,
            "--output-stem", str(hw_stem),
            "--result-json", str(result_json_path),
            "--technology", request.technology,
            "--dwell-s", _fmt(request.duration_s),
        ]
        logger.debug("running: %s", " ".join(command))

        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise UhdCaptureError(
                f"uhd_capture did not exit within {timeout_s:.1f}s "
                f"(hardware capture {hw_duration_s:.1f}s + {SUBPROCESS_TIMEOUT_MARGIN_S:.1f}s margin)"
            ) from exc

        logger.debug("uhd_capture exit=%d stdout=%r stderr=%r", proc.returncode, proc.stdout, proc.stderr)

        if proc.returncode != 0:
            raise UhdCaptureError(
                f"uhd_capture exited with status {proc.returncode}: {proc.stderr.strip()}"
            )

        if not result_json_path.is_file():
            raise UhdCaptureError(
                f"missing result file: {result_json_path} (uhd_capture exited 0 without writing result JSON)"
            )

        # 6. Apply gate to the hardware-rate capture first so lost samples reject before resampling.
        try:
            hw_result = read_capture_result(hw_meta_path)
            hw_receiver_mode = read_receiver_mode(hw_meta_path)
        except (MalformedSigMFError, InterruptedCaptureError) as exc:
            raise UhdCaptureError(str(exc)) from exc

        hw_reasons = rejection_reasons(hw_result, hw_receiver_mode)
        if hw_reasons:
            raise CaptureRejected(
                f"{hw_meta_path}: hardware capture rejected -- {'; '.join(hw_reasons)}",
                hw_result,
            )

        # 7. Resample if necessary, or use file directly if hardware rate equals requested rate.
        if hw_rate == request.sample_rate_hz:
            derived_meta_path = hw_meta_path
            derived_result = hw_result
        else:
            try:
                derived_meta_path = resample_recording(hw_meta_path, up, down)
                derived_result = read_capture_result(derived_meta_path)
            except Exception as exc:
                raise UhdCaptureError(f"resampling failed for {hw_meta_path}: {exc}") from exc

        # 8. Apply gate to the DERIVED result with read_receiver_mode and check frequency and rate.
        derived_receiver_mode = read_receiver_mode(derived_meta_path)
        reasons = derived_rejection_reasons(derived_result, derived_receiver_mode, request)

        if reasons:
            raise CaptureRejected(
                f"{derived_meta_path}: capture rejected -- {'; '.join(reasons)}",
                derived_result,
            )

        return derived_result
