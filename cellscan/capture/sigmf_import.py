# SPDX-License-Identifier: AGPL-3.0-or-later
"""Import a third-party SigMF recording into the form cellscan decodes.

A recording made by some other tool cannot prove what the OTA capture tool proves:
its sample rate was never read back from a device, it carries no drop or
stream counters we can trust, and its centre frequency and time are whatever
its author wrote. This module therefore never *upgrades* a claim. It copies
the samples (as cf32_le), writes a new `.sigmf-meta` in the shape
`cellscan.capture.sigmf.read_capture_result` reads, and records every
unknown as unknown:

The source files are only ever read. Output goes to a temp name in the
output directory and is renamed into place, so a refusal or failure leaves
nothing behind. Samples stream in chunks; multi-gigabyte files are never
loaded whole.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# SigMF core:datatype values accepted. cf32_le is what every decoder reads.
SUPPORTED_DATATYPES = ("cf32_le", "ci16_le")
OUTPUT_DATATYPE = "cf32_le"
_DEFAULT_SIGMF_VERSION = "1.0.0"

META_SUFFIX = ".sigmf-meta"
DATA_SUFFIX = ".sigmf-data"
ARCHIVE_SUFFIX = ".sigmf"

STEM_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
DEFAULT_STEM_SUFFIX = ".imported"

# Values written to global ota:* keys (docs/CAPTURE_INTERFACE.md §8.5).
CAPTURE_BACKEND_NAME = "file"
RECEIVER_MODE_IMPORTED = "imported"
DECIMATION_IMPORTED = "none (imported recording)"
RECORDER_NAME = "cellscan import-sigmf"
DEVICE_MODEL_UNKNOWN = "unknown"

# An asserted value agrees with a recorded one within 1 Hz, the same
# tolerance docs/CAPTURE_INTERFACE.md §4 uses for the centre frequency.
ASSERTION_TOLERANCE_HZ = 1.0

# ci16 full scale and the clipping test. The OTA capture tool's own quality defaults
# (docs/CAPTURE_INTERFACE.md §6): clipping ratio above 0.001 or RMS below
# -100 dBFS fails the capture.
CI16_FULL_SCALE = 32768.0
CI16_CLIP_LEVEL = 32767
CLIP_RATIO_MAX = 0.001
RMS_DBFS_MIN = -100.0

# Samples per streamed chunk (8 bytes per cf32 sample: 8 MiB of input).
CHUNK_SAMPLES = 1 << 20

_BYTES_PER_SAMPLE = {"cf32_le": 8, "ci16_le": 4}


class ImportRefused(Exception):
    """The recording cannot be imported; the message says why."""


@dataclass(frozen=True)
class ImportResult:
    meta_path: Path
    data_path: Path
    sample_count: int
    rate_verified: bool


@dataclass
class _Quality:
    """Accumulated while streaming over every sample."""

    n: int = 0
    sum_power: float = 0.0
    peak: float = 0.0
    non_finite: int = 0
    clipped: int = 0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _resolve_pair(source: Path) -> tuple[Path, Path]:
    name = source.name
    if name.endswith(META_SUFFIX):
        base = name[: -len(META_SUFFIX)]
    elif name.endswith(DATA_SUFFIX):
        base = name[: -len(DATA_SUFFIX)]
    elif name.endswith(ARCHIVE_SUFFIX):
        raise ImportRefused(
            f"{source}: a .sigmf archive is not supported; extract it and pass "
            f"the {META_SUFFIX} or {DATA_SUFFIX} file"
        )
    else:
        raise ImportRefused(
            f"{source}: expected a {META_SUFFIX} or {DATA_SUFFIX} file"
        )
    return source.with_name(base + META_SUFFIX), source.with_name(base + DATA_SUFFIX)


def _load_meta(meta_path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(meta_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportRefused(f"{meta_path}: unreadable or invalid SigMF metadata: {exc}") from exc
    if not isinstance(raw, dict):
        raise ImportRefused(f"{meta_path}: top level is not a JSON object")
    if not isinstance(raw.get("global"), dict):
        raise ImportRefused(f"{meta_path}: missing 'global' object")
    return raw


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_assertion(value: float | None, flag: str) -> None:
    if value is None:
        return
    if not _is_number(value) or value <= 0:
        raise ImportRefused(f"{flag} must be a positive, finite number, got {value!r}")


def _reconcile_number(
    recorded: Any, asserted: float | None, what: str, key: str, flag: str
) -> float:
    """Pick the recorded value, or the asserted one when nothing was recorded.

    A disagreement is refused, not reconciled (rule 8).
    """
    if recorded is not None:
        if not _is_number(recorded) or recorded <= 0:
            raise ImportRefused(f"recording's {key} is not a positive number: {recorded!r}")
        if asserted is not None and abs(float(recorded) - asserted) > ASSERTION_TOLERANCE_HZ:
            raise ImportRefused(
                f"{flag} {asserted:g} Hz disagrees with the recording's {key} "
                f"{float(recorded):g} Hz; not reconciled"
            )
        return float(recorded)
    if asserted is None:
        raise ImportRefused(
            f"the recording has no {key}; cellscan does not guess the {what}. "
            f"Re-run with {flag} if you know it"
        )
    return float(asserted)


def _parse_datetime(text: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError) as exc:
        raise ImportRefused(f"cannot parse datetime {text!r} as ISO 8601: {exc}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _reconcile_datetime(recorded: Any, asserted: str | None) -> str:
    asserted_dt = _parse_datetime(asserted) if asserted is not None else None
    if recorded is not None:
        if not isinstance(recorded, str):
            raise ImportRefused(f"recording's core:datetime is not a string: {recorded!r}")
        recorded_dt = _parse_datetime(recorded)
        if asserted_dt is not None and asserted_dt != recorded_dt:
            raise ImportRefused(
                f"--assert-datetime {asserted} disagrees with the recording's "
                f"core:datetime {recorded}; not reconciled"
            )
        return recorded
    if asserted is None:
        raise ImportRefused(
            "the recording has no core:datetime; cellscan never substitutes the "
            "current time. Re-run with --assert-datetime if you know it"
        )
    return asserted


def _validate_source(meta: dict[str, Any], meta_path: Path) -> tuple[str, dict[str, Any]]:
    glob = meta["global"]
    datatype = glob.get("core:datatype")
    if datatype not in SUPPORTED_DATATYPES:
        raise ImportRefused(
            f"{meta_path}: core:datatype {datatype!r} is not supported; "
            f"supported: {', '.join(SUPPORTED_DATATYPES)}"
        )
    channels = glob.get("core:num_channels", 1)
    if not isinstance(channels, int) or isinstance(channels, bool) or channels > 1:
        raise ImportRefused(f"{meta_path}: core:num_channels {channels!r}; only one channel is supported")
    if "core:dataset" in glob:
        raise ImportRefused(f"{meta_path}: core:dataset names an external data file, which is not supported")
    if glob.get("core:metadata_only"):
        raise ImportRefused(f"{meta_path}: core:metadata_only recording has no samples")
    if glob.get("core:trailing_bytes"):
        raise ImportRefused(f"{meta_path}: core:trailing_bytes is non-zero, which is not supported")
    captures = meta.get("captures")
    if not isinstance(captures, list) or not captures or not all(isinstance(c, dict) for c in captures):
        raise ImportRefused(f"{meta_path}: 'captures' is missing, empty, or malformed")
    if len(captures) != 1:
        raise ImportRefused(
            f"{meta_path}: {len(captures)} capture segments; a second segment is a "
            "gap or a retune and decoders need one continuous recording "
            "(docs/CAPTURE_INTERFACE.md §5)"
        )
    cap = captures[0]
    if cap.get("core:sample_start", 0) != 0:
        raise ImportRefused(f"{meta_path}: capture core:sample_start is non-zero")
    if cap.get("core:header_bytes", 0) != 0:
        raise ImportRefused(f"{meta_path}: capture core:header_bytes is non-zero")
    return datatype, cap


def _source_annotation_values(meta: dict[str, Any]) -> tuple[int | None, bool | None]:
    anns = meta.get("annotations")
    ann0 = anns[0] if isinstance(anns, list) and anns and isinstance(anns[0], dict) else {}
    drops = ann0.get("ota:dropped_sample_count")
    if not (isinstance(drops, int) and not isinstance(drops, bool) and drops >= 0):
        drops = None
    unstable = ann0.get("ota:stream_unstable")
    if not isinstance(unstable, bool):
        unstable = None
    return drops, unstable


def _sha256_hex(digest: Any) -> str:
    return str(digest.hexdigest())


def _stream_convert(
    src: Path, dst_tmp: Path, datatype: str, n_samples: int
) -> tuple[_Quality, str]:
    """Stream src to dst_tmp as cf32_le, hashing the source and gathering quality."""
    bps = _BYTES_PER_SAMPLE[datatype]
    quality = _Quality()
    digest = hashlib.sha256()
    remaining = n_samples
    with src.open("rb") as fin, dst_tmp.open("wb") as fout:
        while remaining > 0:
            take = min(CHUNK_SAMPLES, remaining)
            raw = fin.read(take * bps)
            if len(raw) != take * bps:
                raise ImportRefused(f"{src}: file changed size while being read")
            digest.update(raw)
            if datatype == "ci16_le":
                ints = np.frombuffer(raw, dtype="<i2").astype(np.int32)
                quality.clipped += int(
                    np.count_nonzero(
                        (np.abs(ints[0::2]) >= CI16_CLIP_LEVEL)
                        | (np.abs(ints[1::2]) >= CI16_CLIP_LEVEL)
                    )
                )
                floats = (ints.astype(np.float32) / np.float32(CI16_FULL_SCALE)).astype("<f4")
            else:
                floats = np.frombuffer(raw, dtype="<f4")
            finite = np.isfinite(floats)
            bad = int(floats.size - np.count_nonzero(finite))
            quality.non_finite += bad
            iq = floats.astype(np.float64)
            if bad:
                iq = np.where(finite, iq, 0.0)
            pair = iq.reshape(-1, 2)
            power = pair[:, 0] ** 2 + pair[:, 1] ** 2
            quality.sum_power += float(power.sum())
            if power.size:
                quality.peak = max(quality.peak, float(np.sqrt(power.max())))
            quality.n += take
            fout.write(floats.tobytes())
            remaining -= take
    return quality, _sha256_hex(digest)


def _assess_quality(q: _Quality, datatype: str) -> dict[str, Any]:
    reasons: list[str] = []
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    clipping_ratio: float | None = None
    if q.sum_power > 0 and q.n:
        rms_dbfs = 10.0 * math.log10(q.sum_power / q.n)
    if q.peak > 0:
        peak_dbfs = 20.0 * math.log10(q.peak)
    if q.non_finite:
        reasons.append(f"{q.non_finite} non-finite (NaN or Inf) values")
    if q.sum_power == 0:
        reasons.append("all samples are zero power")
    if datatype == "ci16_le":
        clipping_ratio = q.clipped / q.n
        if clipping_ratio > CLIP_RATIO_MAX:
            reasons.append(
                f"clipping ratio {clipping_ratio:.6f} exceeds {CLIP_RATIO_MAX}"
            )
        if rms_dbfs is not None and rms_dbfs < RMS_DBFS_MIN:
            reasons.append(f"rms {rms_dbfs:.1f} dBFS is below {RMS_DBFS_MIN} dBFS")
        evidence = "; ".join(reasons) if reasons else "ok"
    else:
        evidence = "; ".join(reasons) if reasons else "ok"
        evidence += (
            " (cf32_le: full scale is undefined, so clipping and the rms floor "
            "are not assessed; rms and peak are relative to 1.0)"
        )
    return {
        "passed": not reasons,
        "clipping_ratio": clipping_ratio,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "evidence": evidence,
    }


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def import_recording(
    source_meta: Path,
    output_dir: Path,
    *,
    stem: str | None = None,
    assert_sample_rate_hz: float | None = None,
    assert_centre_freq_hz: float | None = None,
    assert_datetime: str | None = None,
) -> ImportResult:
    """Convert a third-party SigMF recording; see the module docstring.

    An interrupted import may leave metadata marked ``cellscan:import_pending``
    and partial data. Purge refuses such pairs because the marker cannot prove
    ownership of the data. Inspect the destination and source, then manually
    remove only files confirmed to belong to the incomplete import before retrying.
    """
    src_meta, src_data = _resolve_pair(Path(source_meta))
    if not src_meta.is_file():
        raise ImportRefused(f"{src_meta}: metadata file does not exist")
    meta = _load_meta(src_meta)
    datatype, cap = _validate_source(meta, src_meta)
    glob = meta["global"]

    if stem is None:
        stem = src_meta.name[: -len(META_SUFFIX)] + DEFAULT_STEM_SUFFIX
    if not STEM_PATTERN.match(stem):
        raise ImportRefused(f"stem {stem!r} must match {STEM_PATTERN.pattern}")

    _check_assertion(assert_sample_rate_hz, "--assert-sample-rate")
    _check_assertion(assert_centre_freq_hz, "--assert-centre-freq")

    rate = _reconcile_number(
        glob.get("core:sample_rate"), assert_sample_rate_hz,
        "sample rate", "core:sample_rate", "--assert-sample-rate",
    )
    centre = _reconcile_number(
        cap.get("core:frequency"), assert_centre_freq_hz,
        "centre frequency", "captures[0].core:frequency", "--assert-centre-freq",
    )
    dt_text = _reconcile_datetime(cap.get("core:datetime"), assert_datetime)

    if not src_data.is_file():
        raise ImportRefused(f"{src_data}: data file does not exist")
    size = src_data.stat().st_size
    bps = _BYTES_PER_SAMPLE[datatype]
    if size % bps:
        raise ImportRefused(
            f"{src_data}: size {size} bytes is not a multiple of the {datatype} "
            f"sample size ({bps} bytes)"
        )
    n_samples = size // bps
    if n_samples == 0:
        raise ImportRefused(f"{src_data}: contains zero samples")

    out_meta = Path(output_dir) / (stem + META_SUFFIX)
    out_data = Path(output_dir) / (stem + DATA_SUFFIX)
    for dest in (out_meta, out_data):
        if _same_file(dest, src_meta) or _same_file(dest, src_data):
            raise ImportRefused(f"{dest}: would overwrite a source file; choose another --stem or --output-dir")
        if dest.exists() or dest.is_symlink():
            raise ImportRefused(f"{dest}: already exists; not overwriting")

    src_drops, src_unstable = _source_annotation_values(meta)
    rate_verified = assert_sample_rate_hz is not None

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    from cellscan.capture._file_lock import file_lock
    with file_lock(out_meta):
        # Metadata is created first so interrupted sample writes remain discoverable.
        created_meta = False
        created_data = False
        tmp_meta = None
        try:
            with out_meta.open("x", encoding="utf-8") as f:
                created_meta = True
                json.dump({"global": {"cellscan:import_pending": True},
                           "captures": [], "annotations": []}, f)
                f.flush()
                os.fsync(f.fileno())
            with out_data.open("xb"):
                created_data = True
            quality, src_sha = _stream_convert(src_data, out_data, datatype, n_samples)
            q = _assess_quality(quality, datatype)
            now = _now_iso()

            assertions: dict[str, Any] = {}
            for key, value, flag in (
                ("sample_rate_hz", assert_sample_rate_hz, "--assert-sample-rate"),
                ("centre_freq_hz", assert_centre_freq_hz, "--assert-centre-freq"),
                ("datetime", assert_datetime, "--assert-datetime"),
            ):
                if value is not None:
                    assertions[key] = {
                        "value": value, "flag": flag, "by": "operator", "asserted_at": now,
                    }
            if rate_verified:
                rate_evidence = (
                    f"operator assertion: --assert-sample-rate {assert_sample_rate_hz:.3f}; "
                    "not measured by cellscan"
                )
            else:
                rate_evidence = "unverified: taken from core:sample_rate of a third-party SigMF recording"

            out_global: dict[str, Any] = {
                "core:datatype": OUTPUT_DATATYPE,
                "core:version": str(glob.get("core:version", _DEFAULT_SIGMF_VERSION)),
                "core:sample_rate": rate,
                "core:recorder": RECORDER_NAME,
                "ota:capture_backend": CAPTURE_BACKEND_NAME,
                "ota:receiver_mode": RECEIVER_MODE_IMPORTED,
                "ota:sample_count": n_samples,
                "ota:requested_sample_rate_hz": rate,
                "ota:actual_sample_rate_hz": rate,
                "ota:actual_rate_verified": rate_verified,
                "ota:actual_rate_evidence": rate_evidence,
                "ota:selected_decimation": DECIMATION_IMPORTED,
                "ota:device_model": str(glob.get("core:hw") or DEVICE_MODEL_UNKNOWN),
                "ota:agc_enabled": None,
                "ota:reference_level_verified": False,
                "cellscan:import": {
                    "tool": RECORDER_NAME,
                    "imported_at": now,
                    "source_name": src_data.name,
                    "source_datatype": datatype,
                    "source_data_sha256": src_sha,
                },
                "cellscan:assertions": assertions,
            }
            out_meta_obj = {
                "global": out_global,
                "captures": [{
                    "core:sample_start": 0,
                    "core:frequency": centre,
                    "core:datetime": dt_text,
                }],
                "annotations": [{
                    "core:sample_start": 0,
                    "core:sample_count": n_samples,
                    "ota:quality_passed": q["passed"],
                    "ota:clipping_ratio": q["clipping_ratio"],
                    "ota:rms_dbfs": q["rms_dbfs"],
                    "ota:peak_dbfs": q["peak_dbfs"],
                    "ota:quality_evidence": q["evidence"],
                    "ota:dropped_sample_count": src_drops,
                    "ota:stream_unstable": src_unstable,
                }],
            }
            fd, name = tempfile.mkstemp(prefix=f".{out_meta.name}.", suffix=".tmp", dir=out_meta.parent)
            tmp_meta = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(out_meta_obj, indent=2, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_meta, out_meta)
            tmp_meta = None
        except BaseException:
            if tmp_meta is not None:
                tmp_meta.unlink(missing_ok=True)
            if created_data:
                # If removal fails, retain the pending metadata alongside the IQ.
                out_data.unlink(missing_ok=True)
            if created_meta:
                out_meta.unlink(missing_ok=True)
            raise

        logger.info("imported %s -> %s (%d samples)", src_data, out_data, n_samples)
        return ImportResult(
            meta_path=out_meta, data_path=out_data, sample_count=n_samples,
            rate_verified=rate_verified,
        )
