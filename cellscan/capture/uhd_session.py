# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent receive-only UHD child with a dedicated JSON result channel."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from cellscan.capture.base import CaptureError, CaptureRejected, CaptureRequest, CaptureResult
from cellscan.capture.session_fields import _SESSION_SCOPED_FIELDS
from cellscan.capture.sigmf import read_capture_result, read_receiver_mode
from cellscan.capture.gate import rejection_reasons
from cellscan.capture.uhd_capabilities import MAX_CLIPPING_RATIO, MIN_RMS_DBFS
from cellscan.capture.uhd_runner import (
    DEFAULT_ANTENNA, _CAPTURE_ID_RE, _uhd_capture_script,
    hardware_capture_plan, derived_rejection_reasons,
)
from tools.resample_capture import resample_recording

_SESSION_STARTUP_TIMEOUT_S = 30.0
_RESULT_TIMEOUT_MARGIN_S = 20.0
_CLOSE_TIMEOUT_S = 10.0
_LOG_CAPACITY = 64
_MAX_RESULT_BYTES = 1024 * 1024


def _child_command(result_fd: int, device_args: str, antenna: str) -> list[str]:
    """Command seam for hardware-free child process tests."""
    return [sys.executable, str(_uhd_capture_script()), "--session", "--result-fd",
            str(result_fd), "--args", device_args, "--antenna", antenna]


def _remove_recording(meta: Path) -> None:
    meta.unlink(missing_ok=True)
    meta.with_suffix(".sigmf-data").unlink(missing_ok=True)


class UhdSession:
    """Survey session; binary_path is compatibility input for OTA callers.

    UHD must run in this interpreter (where its Python bindings are installed),
    so the OTA executable supplied as binary_path is deliberately ignored.
    """

    def __init__(self, *, binary_path: Path | None = None, technology: str,
                 session_id: str, location_id: str, band: str, antenna: str,
                 environment: str, output_root: Path, sample_rate_hz: float,
                 bandwidth_hz: float, gain_db: float, duration_s: float) -> None:
        self.technology = technology
        self.session_id = session_id
        self.location_id = location_id
        self.band = band
        self.antenna = antenna
        self.environment = environment
        self.output_root = output_root
        self.sample_rate_hz = sample_rate_hz
        self.bandwidth_hz = bandwidth_hz
        self.gain_db = gain_db
        self.duration_s = duration_s
        self.device_args = os.environ.get("CELLSCAN_UHD_ARGS", "")
        self.rx_antenna = (os.environ.get("CELLSCAN_UHD_ANTENNA", DEFAULT_ANTENNA)
                           if antenna == "unknown" else antenna)
        self._proc = None
        self._result_fd = None
        self._result_buffer = b""
        self._closed = False
        self._logs = deque(maxlen=_LOG_CAPACITY)

    def __enter__(self) -> UhdSession:
        if self._closed or self._proc is not None:
            raise CaptureError("UHD session already exited or started")
        if not self.output_root.is_absolute():
            raise CaptureError(f"output_root must be absolute, got {self.output_root}")
        if not _CAPTURE_ID_RE.fullmatch(self.technology) or self.technology in (".", ".."):
            raise CaptureError("unsafe technology path")
        read_fd, write_fd = os.pipe()
        self._result_fd = read_fd
        try:
            self._proc = subprocess.Popen(
                _child_command(write_fd, self.device_args, self.rx_antenna),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                pass_fds=(write_fd,), text=True, errors="replace", bufsize=1,
            )
            threading.Thread(target=self._drain_logs, args=(self._proc.stdout,), daemon=True).start()
        except Exception as exc:
            self.close()
            raise CaptureError(f"UHD session could not start: {exc}") from exc
        finally:
            os.close(write_fd)
        try:
            self.ready = self._read_result(_SESSION_STARTUP_TIMEOUT_S)
            if self.ready.get("ready") is not True:
                raise ValueError(f"expected ready handshake, got {self.ready!r}")
        except Exception as exc:
            self._kill()
            self.close()
            raise CaptureError(f"UHD session could not start: {exc}") from exc
        return self

    def _drain_logs(self, pipe) -> None:
        # Fixed-size chunks bound memory even when UHD never prints a newline.
        try:
            while True:
                chunk = pipe.read(1024)
                if not chunk:
                    break
                self._logs.append(chunk)
        finally:
            pipe.close()

    def _read_result(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while b"\n" not in self._result_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._result_fd], [], [], max(0, remaining))[0]:
                raise TimeoutError("result deadline exceeded")
            chunk = os.read(self._result_fd, 4096)
            if not chunk:
                raise EOFError("EOF on result channel")
            self._result_buffer += chunk
            if len(self._result_buffer) > _MAX_RESULT_BYTES:
                raise ValueError("result line too large")
        line, self._result_buffer = self._result_buffer.split(b"\n", 1)
        try:
            result = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("malformed result JSON") from exc
        if not isinstance(result, dict):
            raise ValueError("malformed result: expected JSON object")
        return result

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=_CLOSE_TIMEOUT_S)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=_CLOSE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=_CLOSE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    self._kill()
        if self._result_fd is not None:
            os.close(self._result_fd)
            self._result_fd = None

    def capture(self, request: CaptureRequest) -> CaptureResult:
        if self._closed or self._proc is None or self._proc.poll() is not None:
            raise CaptureError("UHD session already exited (or was never started)")
        if not _CAPTURE_ID_RE.fullmatch(request.capture_id) or request.capture_id in (".", ".."):
            raise CaptureError(f"unsafe capture_id {request.capture_id!r}")
        for field in _SESSION_SCOPED_FIELDS:
            if getattr(request, field) != getattr(self, field):
                raise CaptureError(f"request.{field} differs from this session's {getattr(self, field)!r}")
        hw_rate, up, down, hw_duration = hardware_capture_plan(request)
        stem = self.output_root / "raw_iq" / "uhd" / self.technology / request.capture_id
        meta = Path(str(stem) + ".sigmf-meta")
        derived_meta = meta if hw_rate == request.sample_rate_hz else meta.with_name(
            f"{meta.stem}_rs{up}on{down}.sigmf-meta")
        for path in {meta, derived_meta, meta.with_suffix(".sigmf-data"), derived_meta.with_suffix(".sigmf-data")}:
            if path.exists():
                raise CaptureError(f"{path}: already exists; refusing to overwrite")
        stem.parent.mkdir(parents=True, exist_ok=True)
        keep_source = os.environ.get("CELLSCAN_UHD_KEEP_SOURCE") == "1"
        try:
            try:
                self._proc.stdin.write(json.dumps({
                    "centre_freq_hz": request.centre_freq_hz, "rate_hz": hw_rate,
                    "gain_db": request.gain_db, "duration_s": hw_duration,
                    "dwell_s": request.duration_s, "output_stem": str(stem),
                    "technology": request.technology,
                }) + "\n")
                self._proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self._kill()
                raise CaptureError(f"UHD session exited unexpectedly: stdin is closed/broken: {exc}") from exc
            try:
                response = self._read_result(hw_duration + _RESULT_TIMEOUT_MARGIN_S)
                if response.get("ok") is not False and response.get("status") != "success":
                    raise ValueError(f"malformed result payload: {response!r}")
            except Exception as exc:
                self._kill()
                raise CaptureError(f"UHD session exited unexpectedly: {exc}") from exc
            if response.get("ok") is False:
                raise CaptureError(str(response.get("error", "capture refused")))
            hardware = read_capture_result(meta)
            reasons = rejection_reasons(hardware, read_receiver_mode(meta))
            annotation = json.loads(meta.read_text())["annotations"][0]
            clipping_only = (
                reasons == ["ota:quality_passed is false"]
                and float(annotation.get("ota:clipping_ratio", 0)) > MAX_CLIPPING_RATIO
                and float(annotation.get("ota:rms_dbfs", -120)) >= MIN_RMS_DBFS
            )
            if reasons and not clipping_only:
                raise CaptureError("hardware capture rejected -- " + "; ".join(reasons))
            if hw_rate != request.sample_rate_hz:
                try:
                    resample_recording(meta, up, down)
                except Exception as exc:
                    raise CaptureError(f"resampling failed for {meta}: {exc}") from exc
            result = read_capture_result(derived_meta)
            derived_reasons = derived_rejection_reasons(result, read_receiver_mode(derived_meta), request)
            if derived_reasons and not (clipping_only and derived_reasons == ["ota:quality_passed is false"]):
                raise CaptureError("derived capture rejected -- " + "; ".join(derived_reasons))
            if derived_meta != meta and not keep_source:
                _remove_recording(meta)
            if clipping_only:
                raise CaptureRejected("capture rejected -- " + "; ".join(derived_reasons), result)
            return result
        except CaptureRejected:
            raise
        except Exception as exc:
            if derived_meta != meta:
                _remove_recording(derived_meta)
            if not keep_source:
                _remove_recording(meta)
            if isinstance(exc, CaptureError):
                raise
            raise CaptureError(str(exc)) from exc
