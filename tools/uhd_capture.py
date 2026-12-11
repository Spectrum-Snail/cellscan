#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Receive-only UHD capture backend for cellscan.

One-shot or persistent process. Opens the USRP device, tunes, captures at a legal
hardware rate, writes SigMF metadata and data files, and writes an atomic
result JSON file. Receive only: no transmit streamer or TX calls of any kind.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

# Direct script execution puts tools/, rather than the repository, on sys.path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.capture.uhd_capabilities import MAX_CLIPPING_RATIO, MIN_RMS_DBFS, RADIO_CPUS_ENV

# Logging to stderr only; UHD itself prints dropped-packet markers (D) to stdout.
logger = logging.getLogger("tools.uhd_capture")

DEFAULT_ANTENNA = "RX2"
LEGAL_SAMPLE_RATES_HZ = (25_000_000.0, 12_500_000.0)
RATE_TOLERANCE_HZ = 1.0
GAIN_TOLERANCE_DB = 0.05
QUEUE_CAPACITY = 64
BUFFER_SAMPLE_COUNT = 1024 * 1024  # 1 Mi complex64 samples = 8 MiB per buffer

TUNE_SETTLING_DELAY_S = 0.2
GAIN_SETTLING_DELAY_S = 0.1
STREAM_START_OFFSET_S = 0.2
RECV_TIMEOUT_S = 2.0
DRAIN_TIMEOUT_S = 0.1
DRAIN_RECV_TIMEOUT_S = 0.1
SESSION_START_LEAD_S = 0.05
SESSION_WARMUP_S = 0.05
LO_LOCK_TIMEOUT_S = 1.0
RECEIVE_LOOP_TIMEOUT_MARGIN_S = 10.0

CLIPPING_AMPLITUDE_THRESHOLD = 0.999
MIN_ELAPSED_FRACTION = 0.75

DATA_FILE_SUFFIX = ".sigmf-data"
META_FILE_SUFFIX = ".sigmf-meta"
SUPPORTED_DATATYPE = "cf32_le"
BACKEND_NAME = "uhd"
RECEIVER_MODE = "uhd_rx"
DEFAULT_SIGMF_VERSION = "1.0.0"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--args", type=str, default="", help="Device arguments (e.g. 'type=b200' or IP)")
    parser.add_argument("--centre-freq", type=float, required=False, help="Centre frequency in Hz")
    parser.add_argument("--rate", type=float, required=False, help="Sample rate in Hz (25e6 or 12.5e6)")
    parser.add_argument("--gain", type=float, required=False, help="Receiver gain in dB")
    parser.add_argument("--duration", type=float, required=False, help="Hardware capture duration in seconds")
    parser.add_argument("--antenna", type=str, default=DEFAULT_ANTENNA, help="RX antenna port (default RX2)")
    parser.add_argument("--output-stem", type=Path, required=False, help="Output path stem without extension")
    parser.add_argument("--result-json", type=Path, required=False, help="Path for atomic result JSON file")
    parser.add_argument("--technology", type=str, default="", help="Cellular technology name (gsm, lte, etc.)")
    parser.add_argument("--dwell-s", type=float, default=None, help="Target dwell duration in seconds")
    parser.add_argument("--session", action="store_true")
    parser.add_argument("--result-fd", type=int)
    return parser


def run_capture(args: argparse.Namespace) -> int:
    """Execute a single receive capture and write SigMF outputs.

    Returns 0 on success, non-zero on failure or refusal.
    """
    # 1. Whitelist validation per contract sections 2 and 5.
    is_whitelisted = any(
        abs(args.rate - legal_rate) <= RATE_TOLERANCE_HZ for legal_rate in LEGAL_SAMPLE_RATES_HZ
    )
    if not is_whitelisted:
        logger.error(
            "requested rate %g Hz is not on the whitelist %s; refusing capture",
            args.rate,
            LEGAL_SAMPLE_RATES_HZ,
        )
        return 1

    # 2. Refuse to overwrite existing files.
    data_path = args.output_stem.with_name(args.output_stem.name + DATA_FILE_SUFFIX)
    meta_path = args.output_stem.with_name(args.output_stem.name + META_FILE_SUFFIX)
    for existing_check in (data_path, meta_path, args.result_json):
        if existing_check.exists():
            logger.error("%s already exists; refusing to overwrite", existing_check)
            return 1

    try:
        data_path.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("failed to create output directory: %s", exc)
        return 1

    requested_samples = int(round(args.duration * args.rate))
    effective_dwell_s = args.dwell_s if args.dwell_s is not None else args.duration

    # 3. Import UHD locally inside this function.
    try:
        import uhd
    except ImportError as exc:
        logger.error("the 'uhd' package is required but could not be imported: %s", exc)
        return 1

    # 4. Device initialisation and configuration.
    try:
        u = uhd.usrp.MultiUSRP(args.args)
    except Exception as exc:
        logger.error("failed to connect to USRP device with args %r: %s", args.args, exc)
        return 1

    try:
        u.set_rx_antenna(args.antenna, 0)
        u.set_rx_rate(args.rate, 0)
        actual_rate = float(u.get_rx_rate(0))
        if abs(actual_rate - args.rate) > RATE_TOLERANCE_HZ:
            logger.error(
                "rate read-back %g Hz differs from requested %g Hz by > 1 Hz; refusing capture",
                actual_rate,
                args.rate,
            )
            return 1

        tune_req = uhd.types.TuneRequest(args.centre_freq)
        res = u.set_rx_freq(tune_req, 0)
        time.sleep(TUNE_SETTLING_DELAY_S)

        actual_rf = float(res.actual_rf_freq)
        actual_dsp = float(res.actual_dsp_freq)
        actual_centre = float(u.get_rx_freq(0))

        lo_sensor = u.get_rx_sensor("lo_locked", 0)
        lo_locked = bool(lo_sensor.to_bool()) if hasattr(lo_sensor, "to_bool") else bool(lo_sensor)
        if not lo_locked:
            logger.error("LO unlocked on centre frequency %g Hz; accepting no capture", args.centre_freq)
            return 1

        u.set_rx_gain(args.gain, 0)
        time.sleep(GAIN_SETTLING_DELAY_S)
        actual_gain = float(u.get_rx_gain(0))

        master_clock = float(u.get_master_clock_rate())
        decimation = int(round(master_clock / args.rate))

        # Model detection per contract section 1: get_mboard_name -> get_usrp_rx_info -> "unknown"
        if hasattr(u, "get_mboard_name"):
            try:
                device_model = str(u.get_mboard_name())
            except Exception:
                device_model = "unknown"
        elif hasattr(u, "get_usrp_rx_info"):
            try:
                rx_info = u.get_usrp_rx_info(0)
                if isinstance(rx_info, dict):
                    device_model = str(rx_info.get("mboard_id", rx_info.get("mboard_name", "unknown")))
                else:
                    device_model = str(rx_info)
            except Exception:
                device_model = "unknown"
        else:
            device_model = "unknown"

        # Streamer setup: sc16 on the wire, fc32 on the host.
        u.set_time_now(uhd.types.TimeSpec(0.0))
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = [0]
        st = u.get_rx_stream(stream_args)
        spp = st.get_max_num_samps()
    except Exception as exc:
        logger.error("hardware configuration failed: %s", exc)
        return 1

    result_data = _receive_capture(
        args, uhd, u, st, actual_rate=actual_rate, actual_gain=actual_gain,
        actual_rf=actual_rf, actual_dsp=actual_dsp, actual_centre=actual_centre,
        lo_locked=lo_locked, master_clock=master_clock, decimation=decimation,
        device_model=device_model, data_path=data_path, meta_path=meta_path,
    )
    if result_data is None:
        return 1

    temp_json = args.result_json.with_name(f"{args.result_json.name}.tmp.{os.getpid()}")
    try:
        with open(temp_json, "xb") as f_res:
            f_res.write(json.dumps(result_data, indent=2).encode("utf-8"))
        os.replace(temp_json, args.result_json)
    except OSError as exc:
        logger.error("failed to write atomic result JSON: %s", exc)
        temp_json.unlink(missing_ok=True)
        return 1

    logger.debug("capture completed successfully: %s", args.output_stem)
    return 0


def _receive_capture(args, uhd, u, st, *, actual_rate, actual_gain,
                     actual_rf, actual_dsp, actual_centre, lo_locked,
                     master_clock, decimation, device_model, data_path, meta_path,
                     start_lead_s=STREAM_START_OFFSET_S, drain_timeout_s=DRAIN_TIMEOUT_S,
                     session=False):
    """Shared receive, bounded writer, loss accounting and SigMF diagnostics."""
    requested_samples = int(round(args.duration * args.rate))
    effective_dwell_s = args.dwell_s if args.dwell_s is not None else args.duration
    is_whitelisted = any(abs(args.rate - r) <= RATE_TOLERANCE_HZ for r in LEGAL_SAMPLE_RATES_HZ)
    spp = st.get_max_num_samps()
    # 5. Bounded writer thread setup.
    write_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=QUEUE_CAPACITY)
    written_samples = 0
    clipped_components = 0
    sum_power = 0.0
    peak_amplitude = 0.0
    writer_error: Exception | None = None

    def writer_worker() -> None:
        nonlocal written_samples, clipped_components, sum_power, peak_amplitude, writer_error
        try:
            with (open(data_path, "xb") if data_path is not None else contextlib.nullcontext()) as fout:
                while True:
                    buffer = write_queue.get()
                    if buffer is None:
                        break
                    if written_samples >= requested_samples:
                        continue
                    needed = requested_samples - written_samples
                    to_write = buffer[:needed]
                    if to_write.size > 0:
                        real_p = to_write.real
                        imag_p = to_write.imag
                        clipped_components += int(np.count_nonzero(np.abs(real_p) >= CLIPPING_AMPLITUDE_THRESHOLD))
                        clipped_components += int(np.count_nonzero(np.abs(imag_p) >= CLIPPING_AMPLITUDE_THRESHOLD))
                        sum_power += float(np.sum(real_p * real_p + imag_p * imag_p))
                        chunk_peak = float(np.max(np.abs(to_write)))
                        if chunk_peak > peak_amplitude:
                            peak_amplitude = chunk_peak
                        if fout is not None:
                            to_write.tofile(fout)
                        written_samples += to_write.size
        except Exception as exc:
            writer_error = exc

    writer_thread = threading.Thread(target=writer_worker, daemon=True)
    writer_thread.start()

    # 6. Stream start command and timestamp capture.
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec = u.get_time_now() + uhd.types.TimeSpec(start_lead_s)
    try:
        st.issue_stream_cmd(cmd)
    except Exception:
        write_queue.put(None)
        writer_thread.join()
        raise

    start_wall_s = time.monotonic()
    start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # 7. Receive loop (bounded, never touching disk).
    chunk = np.zeros((1, spp), dtype=np.complex64)
    md = uhd.types.RXMetadata()

    total_samples_received = 0
    first_timestamp_ticks: int | None = None
    last_timestamp_ticks: int | None = None
    last_packet_len = 0
    error_events = 0
    queue_dropped_samples = 0
    stream_unstable = False

    current_buf = np.empty(BUFFER_SAMPLE_COUNT, dtype=np.complex64)
    buf_fill = 0
    wall_deadline = start_wall_s + args.duration + RECEIVE_LOOP_TIMEOUT_MARGIN_S

    receive_error = None
    try:
        while total_samples_received < requested_samples:
            if time.monotonic() > wall_deadline:
                logger.warning("receive loop timed out waiting for requested samples")
                break

            receive_chunk = chunk[:, :min(spp, requested_samples - total_samples_received)] if session else chunk
            k = st.recv(receive_chunk, md, RECV_TIMEOUT_S)

            is_error = False
            if md.error_code != uhd.types.RXMetadataErrorCode.none:
                is_error = True
            if getattr(md, "out_of_sequence", False):
                is_error = True

            if is_error:
                stream_unstable = True
                error_events += 1

            if k > 0:
                ticks = md.time_spec.to_ticks(master_clock)
                if first_timestamp_ticks is None:
                    first_timestamp_ticks = ticks
                last_timestamp_ticks = ticks
                last_packet_len = k
                total_samples_received += k

                samples = chunk[0, :k]
                pos = 0
                while pos < k:
                    space = BUFFER_SAMPLE_COUNT - buf_fill
                    take = min(k - pos, space)
                    current_buf[buf_fill : buf_fill + take] = samples[pos : pos + take]
                    buf_fill += take
                    pos += take
                    if buf_fill == BUFFER_SAMPLE_COUNT:
                        try:
                            write_queue.put_nowait(current_buf.copy())
                        except queue.Full:
                            stream_unstable = True
                            error_events += 1
                            queue_dropped_samples += BUFFER_SAMPLE_COUNT
                        buf_fill = 0

    except Exception as exc:
        receive_error = exc

    # 8. Stream stop and drain until recv returns 0.
    stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    try:
        st.issue_stream_cmd(stop_cmd)

        drain_chunk = np.zeros((1, spp), dtype=np.complex64)
        drain_md = uhd.types.RXMetadata()
        while True:
            drained = st.recv(drain_chunk, drain_md, drain_timeout_s)
            if drained == 0:
                break
    except Exception as exc:
        receive_error = exc

    completion_wall_s = time.monotonic()
    completion_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    elapsed_s = completion_wall_s - start_wall_s

    # Flush remaining accumulated samples to the writer.
    if buf_fill > 0:
        try:
            write_queue.put_nowait(current_buf[:buf_fill].copy())
        except queue.Full:
            stream_unstable = True
            error_events += 1
            queue_dropped_samples += buf_fill

    while writer_thread.is_alive():
        try:
            write_queue.put(None, timeout=0.1)
            break
        except queue.Full:
            continue
    writer_thread.join()

    if receive_error is not None:
        if session:
            raise SessionRequestError(f"receive stream error: {receive_error}") from receive_error
        raise receive_error
    if writer_error is not None:
        logger.error("writer thread encountered an error: %s", writer_error)
        return None

    # 9. Loss accounting in master ticks only per contract section 4.
    if first_timestamp_ticks is not None and last_timestamp_ticks is not None:
        span_ticks = (last_timestamp_ticks + last_packet_len * decimation) - first_timestamp_ticks
        expected_ticks = total_samples_received * decimation
        net_shift_ticks = span_ticks - expected_ticks
        dropped_from_shift = max(0, net_shift_ticks // decimation)
    else:
        net_shift_ticks = 0
        dropped_from_shift = 0

    if error_events > 0:
        dropped_from_shift = max(dropped_from_shift, error_events)

    shortfall = max(0, requested_samples - total_samples_received)
    if shortfall > 0:
        stream_unstable = True

    total_dropped = dropped_from_shift + shortfall + queue_dropped_samples
    if total_dropped > 0 or error_events > 0:
        stream_unstable = True

    # 10. Rate verification per contract section 5.
    rate_verified = (
        abs(actual_rate - args.rate) <= RATE_TOLERANCE_HZ
        and is_whitelisted
        and (net_shift_ticks == 0)
        and (error_events == 0)
        and (shortfall == 0)
    )
    rate_evidence = (
        "Device clock read-back within 1 Hz on whitelist rate and master-tick net shift 0"
        if rate_verified
        else "Rate verification failed: non-zero master-tick shift, rate mismatch, or error event"
    )

    # 11. Quality calculations on the fly per contract section 9.
    total_components = 2 * written_samples
    clipping_ratio = (clipped_components / total_components) if total_components > 0 else 0.0
    mean_power = (sum_power / written_samples) if written_samples > 0 else 0.0
    rms_linear = math.sqrt(mean_power) if mean_power > 0.0 else 0.0
    rms_dbfs = 20.0 * math.log10(rms_linear) if rms_linear > 1e-12 else -120.0
    peak_dbfs = 20.0 * math.log10(peak_amplitude) if peak_amplitude > 1e-12 else -120.0

    quality_passed = (clipping_ratio <= MAX_CLIPPING_RATIO) and (rms_dbfs >= MIN_RMS_DBFS)

    # 12. Timing validation per timing.py.
    min_elapsed = MIN_ELAPSED_FRACTION * effective_dwell_s
    if effective_dwell_s <= 0.0:
        timing_valid = False
        timing_reason: str | None = "capture timing has a non-positive requested dwell"
    elif elapsed_s < 0.0:
        timing_valid = False
        timing_reason = "capture timing has a negative elapsed duration"
    elif elapsed_s < min_elapsed:
        timing_valid = False
        timing_reason = (
            f"capture completed too quickly: elapsed {elapsed_s:.6f}s < "
            f"{MIN_ELAPSED_FRACTION:.0%} of requested dwell {effective_dwell_s:.6f}s"
        )
    else:
        timing_valid = True
        timing_reason = None

    # Reference verification: gain read back within 0.05 dB of requested.
    reference_verified = abs(actual_gain - args.gain) <= GAIN_TOLERANCE_DB

    if data_path is None:
        if stream_unstable:
            raise SessionRequestError("warm-up stream error or sample loss")
        return {}

    # 13. Write SigMF metadata per contract sections 7 and 13.
    sigmf_meta: dict[str, Any] = {
        "global": {
            "core:datatype": SUPPORTED_DATATYPE,
            "core:sample_rate": actual_rate,
            "core:version": DEFAULT_SIGMF_VERSION,
            "ota:capture_backend": BACKEND_NAME,
            "ota:receiver_mode": RECEIVER_MODE,
            "ota:device_model": device_model,
            "ota:sample_count": written_samples,
            "ota:requested_sample_rate_hz": args.rate,
            "ota:actual_sample_rate_hz": actual_rate,
            "ota:actual_rate_verified": rate_verified,
            "ota:actual_rate_evidence": rate_evidence,
            "ota:selected_decimation": str(decimation),
            # No ota:reference_level_readback_dbm: a USRP has no reference level,
            # and writing one would give every report an invented RSSI.
            # uhd:gain_db holds the true gain.
            "ota:reference_level_verified": reference_verified,
            "ota:requested_dwell_s": effective_dwell_s,
            "ota:capture_start_utc": start_utc,
            "ota:capture_completion_utc": completion_utc,
            "ota:capture_elapsed_s": elapsed_s,
            "ota:requested_sample_count": requested_samples,
            "ota:capture_timing_valid": timing_valid,
            "uhd:gain_db": actual_gain,
            "uhd:requested_gain_db": args.gain,
            "uhd:actual_rf_freq_hz": actual_rf,
            "uhd:actual_dsp_freq_hz": actual_dsp,
            "uhd:lo_locked": lo_locked,
            "uhd:master_clock_rate_hz": master_clock,
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": actual_centre,
                "core:datetime": start_utc,
            }
        ],
        "annotations": [
            {
                "core:sample_start": 0,
                "core:sample_count": written_samples,
                "ota:quality_passed": quality_passed,
                "ota:clipping_ratio": clipping_ratio,
                "ota:rms_dbfs": rms_dbfs,
                "ota:peak_dbfs": peak_dbfs,
                "ota:dropped_sample_count": total_dropped,
                "ota:stream_unstable": stream_unstable,
            }
        ],
    }
    if session:
        sigmf_meta["global"]["uhd:session"] = True
    if timing_reason is not None:
        sigmf_meta["global"]["ota:capture_timing_rejection_reason"] = timing_reason

    try:
        # Open with mode "xb" to guarantee refusal to overwrite.
        with open(meta_path, "xb") as f_meta:
            f_meta.write(json.dumps(sigmf_meta, indent=2).encode("utf-8"))
    except OSError as exc:
        logger.error("failed to write %s: %s", meta_path, exc)
        return None

    return {
        "status": "success",
        "meta_path": str(meta_path),
        "data_path": str(data_path),
        "sample_count": written_samples,
        "requested_sample_count": requested_samples,
        "dropped_sample_count": total_dropped,
        "stream_unstable": stream_unstable,
        "quality_passed": quality_passed,
        "rate_verified": rate_verified,
        "timing_valid": timing_valid,
    }


class SessionRequestError(ValueError):
    """A refused request that leaves the device session usable."""


def _apply_radio_cpus() -> None:
    """Move onto the CPUs the survey reserved for the stream, if it did."""
    cpus = os.environ.get(RADIO_CPUS_ENV, "")
    if cpus:
        os.sched_setaffinity(0, {int(cpu) for cpu in cpus.split(",")})


def run_session(args: argparse.Namespace) -> int:
    """Open one receive device and serve framed requests until stdin EOF."""
    _apply_radio_cpus()
    import uhd

    def stop():
        st.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))

    def acquire(request, *, discard=False):
        rate = float(request.rate)
        if not math.isfinite(rate) or not any(abs(rate - r) <= RATE_TOLERANCE_HZ for r in LEGAL_SAMPLE_RATES_HZ):
            raise SessionRequestError(f"requested rate {rate} is not on the whitelist")
        if not all(math.isfinite(v) for v in (request.gain, request.centre_freq, request.duration)) or request.duration <= 0:
            raise SessionRequestError("invalid capture parameters")
        if float(u.get_rx_rate(0)) != rate:
            u.set_rx_rate(rate, 0)
        actual_rate = float(u.get_rx_rate(0))
        if abs(actual_rate - rate) > RATE_TOLERANCE_HZ:
            raise SessionRequestError("rate read-back differs from requested rate")
        if hasattr(u, "get_rx_gain_range"):
            gain_range = u.get_rx_gain_range(0)
            if not gain_range.start() <= request.gain <= gain_range.stop():
                raise SessionRequestError(f"gain {request.gain} is outside receiver range")
        u.set_rx_gain(request.gain, 0)
        if abs(float(u.get_rx_gain(0)) - request.gain) > GAIN_TOLERANCE_DB:
            raise SessionRequestError("gain read-back differs from requested gain (overrange)")
        tune = u.set_rx_freq(uhd.types.TuneRequest(request.centre_freq), 0)
        deadline = time.monotonic() + LO_LOCK_TIMEOUT_S
        while True:
            sensor = u.get_rx_sensor("lo_locked", 0)
            locked = bool(sensor.to_bool()) if hasattr(sensor, "to_bool") else bool(sensor)
            if locked:
                break
            if time.monotonic() >= deadline:
                raise SessionRequestError("LO unlocked after 1 s")
        master_clock = float(u.get_master_clock_rate())
        return _receive_capture(
            request, uhd, u, st, actual_rate=actual_rate,
            actual_gain=float(u.get_rx_gain(0)), actual_rf=float(tune.actual_rf_freq),
            actual_dsp=float(tune.actual_dsp_freq), actual_centre=float(u.get_rx_freq(0)),
            lo_locked=locked, master_clock=master_clock,
            decimation=int(round(master_clock / rate)), device_model=device_model,
            data_path=None if discard else Path(str(request.output_stem) + DATA_FILE_SUFFIX),
            meta_path=None if discard else Path(str(request.output_stem) + META_FILE_SUFFIX),
            start_lead_s=SESSION_START_LEAD_S, drain_timeout_s=DRAIN_RECV_TIMEOUT_S,
            session=True,
        )

    try:
        u = uhd.usrp.MultiUSRP(args.args)
        u.set_rx_antenna(args.antenna, 0)
        u.set_time_now(uhd.types.TimeSpec(0.0))
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        stream_args.channels = [0]
        st = u.get_rx_stream(stream_args)
        device_model = "unknown"
        if hasattr(u, "get_mboard_name"):
            device_model = str(u.get_mboard_name())
        elif hasattr(u, "get_usrp_rx_info"):
            info = u.get_usrp_rx_info(0)
            device_model = str(info.get("mboard_id", info.get("mboard_name", "unknown"))) if isinstance(info, dict) else str(info)
        warmup = argparse.Namespace(rate=LEGAL_SAMPLE_RATES_HZ[0], gain=float(u.get_rx_gain(0)),
                                    centre_freq=float(u.get_rx_freq(0)), duration=SESSION_WARMUP_S,
                                    dwell_s=SESSION_WARMUP_S)
        acquire(warmup, discard=True)
        with os.fdopen(args.result_fd, "w", buffering=1) as results:
            results.write(json.dumps({"ready": True, "rate_hz": float(u.get_rx_rate(0)),
                                      "centre_freq_hz": float(u.get_rx_freq(0)),
                                      "gain_db": float(u.get_rx_gain(0)), "antenna": args.antenna}) + "\n")
            for line in sys.stdin:
                paths = []
                try:
                    raw = json.loads(line)
                    request = argparse.Namespace(
                        rate=float(raw["rate_hz"]), gain=float(raw["gain_db"]),
                        centre_freq=float(raw["centre_freq_hz"]), duration=float(raw["duration_s"]),
                        dwell_s=float(raw["dwell_s"]), output_stem=Path(raw["output_stem"]),
                        technology=raw["technology"],
                    )
                    predicted = [Path(str(request.output_stem) + suffix) for suffix in (DATA_FILE_SUFFIX, META_FILE_SUFFIX)]
                    if any(p.exists() for p in predicted):
                        raise SessionRequestError("output already exists; refusing to overwrite")
                    paths = predicted
                    request.output_stem.parent.mkdir(parents=True, exist_ok=True)
                    payload = acquire(request)
                    if payload is None or payload["stream_unstable"] or payload["dropped_sample_count"]:
                        raise SessionRequestError(
                            "receive stream error or sample loss"
                            + ("" if payload is None else
                               f" (dropped {payload['dropped_sample_count']}, "
                               f"queue {payload.get('queue_dropped_samples', 0)})"))
                except (ValueError, KeyError, TypeError) as exc:
                    for path in paths:
                        path.unlink(missing_ok=True)
                    payload = {"ok": False, "error": str(exc)}
                results.write(json.dumps(payload) + "\n")
        return 0
    except Exception:
        for path in locals().get("paths", []):
            path.unlink(missing_ok=True)
        logger.exception("fatal UHD session failure")
        return 1
    finally:
        if "st" in locals():
            stop()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.session:
        if args.result_fd is None:
            parser.error("--session requires --result-fd")
        return run_session(args)
    for name in ("centre_freq", "rate", "gain", "duration", "output_stem", "result_json"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    return run_capture(args)


if __name__ == "__main__":
    sys.exit(main())
