# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage 0 — Welch power spectral density from a survey tile's IQ.

This module measures. It does not detect: there is no threshold, no noise
floor estimate and no occupancy mask anywhere in it. Those are Stage A, which
reads the files this module writes and never touches the radio.

The `.sigmf-data` a tile produces is 246 MB at the survey's 0.5 s dwell and is
deleted the moment the PSD is written (`tools/survey_sweep.py`), so the `.npz`
this module writes is the *only* durable record of a tile. It therefore
carries everything a later stage needs to interpret the numbers -- centre,
rate, gain, timestamp, resolution, sweep id -- and is readable with numpy
alone, offline, with no hardware and no cellscan import.

Levels are **uncalibrated dBFS**, as everything in this project is:
`reflevel = -gain_db` is a spectrum-analyzer convention, not a calibration
(docs/ROADMAP.md M15 "Power figures stay uncalibrated", M8, M9 item 3). Two
PSDs taken at different gains are not comparable in absolute terms, which is
why `gain_db` is in every file.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from cellscan.capture.sigmf import BYTES_PER_SAMPLE

# ---------------------------------------------------------------------------
# Welch parameters
# ---------------------------------------------------------------------------
#
# Chosen deliberately; the reasoning matters more than the numbers.
#
# Segment length. At the survey's 61.44 MS/s a 32768-point segment gives a
# frequency resolution of 61.44e6 / 32768 = **1875.0 Hz** per bin, which is
# exact rather than a rounding (61.44e6 = 32768 * 1875). 1875 Hz puts ~107
# bins across a 200 kHz GSM channel, ~2500 across a WCDMA carrier and ~747
# across the narrowest LTE channel, which is far more than any Stage A
# percentile floor or occupancy mask needs, while keeping one tile's PSD to
# 32768 float32 bins = 131 kB. Going finer buys resolution no later stage has
# a use for and makes the committed fixtures large; going coarser starts to
# smear the edges of a GSM carrier.
DEFAULT_NPERSEG = 32768

# Window. Hann. Its -31.5 dB first sidelobe and 18 dB/octave rolloff keep a
# strong carrier from leaking across the tile and raising the apparent floor
# next to it -- the exact failure mode that would corrupt Stage A's
# low-percentile noise floor. A rectangular window's -13 dB sidelobes would
# not; a Blackman-Harris would be better still but costs resolution this
# module has no need to spend.
DEFAULT_WINDOW = "hann"

# Overlap. 50 %, the standard pairing with Hann: consecutive Hann segments at
# 50 % overlap sum to unity, so no sample is under-weighted, and the variance
# reduction per unit of arithmetic is near its optimum (Welch 1967).
DEFAULT_OVERLAP_FRACTION = 0.5

# How many segments to FFT at a time. Bounds peak memory during the transform
# to roughly `nperseg * batch * 16` bytes (8 MB at the defaults) rather than
# the whole 246 MB capture.
_SEGMENT_BATCH = 64

# On-disk format version for the tile `.npz`, carried in `meta` and versioned
# independently of `PLUGIN_CONTRACT.md`'s frozen `CellReport.schema_version` --
# the same pattern `SurveyFinding.survey_schema_version` already uses
# (docs/ARCHITECTURE.md D21, docs/SURVEY.md §8.2).
#
#   "1.0"  freq_hz, psd_dbfs, meta                      (M15 Stage 0)
#   "1.1"  + psd_dbfs_max, the per-bin max-hold trace   (GUI Stage 4, D32)
#
# Additive only: every "1.0" key keeps its name, dtype and meaning in "1.1".
# A file written before this field existed carries no `psd_format_version` at
# all, so `read_tile_psd` stamps such a file `PSD_FORMAT_VERSION_NO_MAX`
# rather than letting the dataclass default make an old file claim to be new.
PSD_FORMAT_VERSION = "1.1"
PSD_FORMAT_VERSION_NO_MAX = "1.0"


class WelchResult(NamedTuple):
    """

    `power_per_bin` is the mean over the segments -- the estimate Stage A's
    noise floor and occupancy mask have always used -- and `max_power_per_bin`
    is the per-bin maximum over the *same* segments, from the same arithmetic
    (GUI Stage 4, docs/ARCHITECTURE.md D32). Both are linear power. The max
    is what makes a bursty or idle carrier visible: an LTE or NR downlink with
    no traffic transmits its SSB/CRS for a few percent of the frame and
    averages down into the floor, while its peak does not.
    """

    freq_hz: np.ndarray
    power_per_bin: np.ndarray
    n_segments: int
    max_power_per_bin: np.ndarray


@dataclass(frozen=True)
class PsdMetadata:
    """Everything needed to interpret a tile's PSD without the IQ or hardware.

    Serialised verbatim into the `.npz` as a JSON string under the key
    ``meta``, so `np.load(path)["meta"]` plus `json.loads` is the whole reader
    for anyone who does not want to import cellscan.
    """

    sweep_id: str
    tile_index: int
    centre_hz: float
    sample_rate_hz: float
    gain_db: float
    timestamp_utc: str
    resolution_hz: float
    nperseg: int
    window: str
    overlap_fraction: float
    n_segments: int
    dwell_s: float
    # Noise bandwidth of one bin, in Hz: `resolution_hz * sum(w**2) *
    # nperseg / sum(w)**2`. Stage A needs it to compare a per-bin level
    # against anything expressed per hertz. 1.5 * resolution_hz for Hann.
    equivalent_noise_bandwidth_hz: float
    # docs/ROADMAP.md M15: never true anywhere in this project.
    power_calibrated: bool = False
    # The OTA capture tool's own quality verdict for the tile, and cellscan's reason
    # for rejecting it if it did. A rejected tile still gets a PSD written --
    # docs/ROADMAP.md M15 Stage 0 requires a quality-gate rejection to be a
    # recorded outcome, not an exception -- and this is where a later stage
    # finds out not to trust it.
    quality_passed: bool = True
    rejection_reason: str | None = None
    # Which keys the `.npz` carries; see PSD_FORMAT_VERSION. Read it rather
    # than probing for `psd_dbfs_max` if you want to know *why* a trace is
    # missing: "1.0" means the sweep predates max-hold, "1.1" with no array
    # means something went wrong.
    psd_format_version: str = PSD_FORMAT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TilePsd:
    """A tile's PSD: absolute frequencies, uncalibrated dBFS, and metadata."""

    freq_hz: np.ndarray      # float64, ascending, absolute (centre applied)
    psd_dbfs: np.ndarray     # float32, mean power per resolution bin
    meta: PsdMetadata
    # float32 max-hold: the largest value each bin took across the same Welch
    # segments the mean averages. `None` for a format-"1.0" file, which never
    # had one -- never a zero-filled or mean-copied stand-in (CLAUDE.md rule
    # 8). Always >= `psd_dbfs` bin for bin when present, by construction.
    psd_dbfs_max: np.ndarray | None = None


def _window(name: str, n: int) -> np.ndarray:
    if name != "hann":
        raise ValueError(f"unsupported window {name!r}; only 'hann' is characterised")
    # Periodic Hann (`sym=False`), the correct form for spectral estimation:
    # the symmetric variant repeats its endpoint and biases the estimate very
    # slightly. numpy.hanning is symmetric, hence the explicit expression.
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def welch_psd(
    samples: np.ndarray,
    sample_rate_hz: float,
    *,
    nperseg: int = DEFAULT_NPERSEG,
    window: str = DEFAULT_WINDOW,
    overlap_fraction: float = DEFAULT_OVERLAP_FRACTION,
) -> WelchResult:
    """Welch PSD of a complex baseband buffer.

    Returns a `WelchResult` -- mean and per-bin max over the same segments --
    with the
    frequency axis fftshifted to ascending order and *not* offset by any
    centre frequency. ``power_per_bin`` is linear power, normalised by the
    window's coherent gain so a full-scale complex exponential landing on a
    bin centre reads 1.0 (0 dBFS) whatever the window.

    Pure function of the buffer; `welch_psd_from_file` is the streaming
    wrapper that keeps a 246 MB capture out of memory.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("samples must be one-dimensional complex baseband")
    step = nperseg - int(round(nperseg * overlap_fraction))
    if step < 1:
        raise ValueError(f"overlap_fraction {overlap_fraction} leaves no advance")
    if samples.size < nperseg:
        raise ValueError(
            f"{samples.size} samples is fewer than one {nperseg}-point segment"
        )

    w = _window(window, nperseg)
    scale = 1.0 / np.sum(w)

    accum = np.zeros(nperseg, dtype=np.float64)
    # Max-hold rides the same loop: one elementwise np.maximum over the
    # magnitude array the mean is already accumulating, and one more
    # nperseg-sized float64 buffer. No second pass over the samples, no
    # second FFT, no per-segment retention.
    peak = np.zeros(nperseg, dtype=np.float64)
    n_segments = 0
    starts = range(0, samples.size - nperseg + 1, step)
    for start in starts:
        seg = samples[start:start + nperseg] * w
        spec = np.fft.fft(seg) * scale
        mag2 = np.abs(spec) ** 2
        accum += mag2
        np.maximum(peak, mag2, out=peak)
        n_segments += 1

    accum /= n_segments
    freq = np.fft.fftshift(np.fft.fftfreq(nperseg, d=1.0 / sample_rate_hz))
    return WelchResult(freq, np.fft.fftshift(accum), n_segments,
                       np.fft.fftshift(peak))


def equivalent_noise_bandwidth_hz(
    sample_rate_hz: float, nperseg: int, window: str = DEFAULT_WINDOW
) -> float:
    """Noise bandwidth of one bin, for the given window and resolution."""
    w = _window(window, nperseg)
    resolution = sample_rate_hz / nperseg
    return float(resolution * nperseg * np.sum(w**2) / np.sum(w) ** 2)


def welch_psd_from_file(
    data_path: Path,
    sample_rate_hz: float,
    *,
    nperseg: int = DEFAULT_NPERSEG,
    window: str = DEFAULT_WINDOW,
    overlap_fraction: float = DEFAULT_OVERLAP_FRACTION,
    max_samples: int | None = None,
) -> WelchResult:
    """`welch_psd` over a `cf32_le` SigMF data file, without loading it whole.

    docs/CAPTURE_INTERFACE.md §8.5: `cf32_le` is interleaved float32 I/Q, one
    channel, 8 bytes per sample. Memory-mapped and consumed in batches of
    `_SEGMENT_BATCH` segments.
    """
    data_path = Path(data_path)
    n_samples = data_path.stat().st_size // BYTES_PER_SAMPLE
    if max_samples is not None:
        n_samples = min(n_samples, max_samples)
    step = nperseg - int(round(nperseg * overlap_fraction))
    if step < 1:
        raise ValueError(f"overlap_fraction {overlap_fraction} leaves no advance")
    if n_samples < nperseg:
        raise ValueError(
            f"{data_path}: {n_samples} samples is fewer than one "
            f"{nperseg}-point segment"
        )

    raw = np.memmap(data_path, dtype=np.float32, mode="r", shape=(n_samples, 2))
    w = _window(window, nperseg)
    scale = 1.0 / np.sum(w)

    accum = np.zeros(nperseg, dtype=np.float64)
    peak = np.zeros(nperseg, dtype=np.float64)
    n_segments = 0
    starts = list(range(0, n_samples - nperseg + 1, step))
    for batch_start in range(0, len(starts), _SEGMENT_BATCH):
        batch = starts[batch_start:batch_start + _SEGMENT_BATCH]
        span = raw[batch[0]:batch[-1] + nperseg]
        block = span[:, 0].astype(np.float64) + 1j * span[:, 1].astype(np.float64)
        offsets = np.asarray(batch) - batch[0]
        seg = block[offsets[:, None] + np.arange(nperseg)[None, :]] * w
        spec = np.fft.fft(seg, axis=1) * scale
        mag2 = np.abs(spec) ** 2
        accum += np.sum(mag2, axis=0)
        # Reduce the batch first, then fold it in: the per-segment maximum of
        # a batch maximum is the maximum over every segment, so batching
        # cannot change the answer (`test_file_and_buffer_paths_agree`).
        np.maximum(peak, np.max(mag2, axis=0), out=peak)
        n_segments += len(batch)

    del raw
    accum /= n_segments
    freq = np.fft.fftshift(np.fft.fftfreq(nperseg, d=1.0 / sample_rate_hz))
    return WelchResult(freq, np.fft.fftshift(accum), n_segments,
                       np.fft.fftshift(peak))


def to_dbfs(power_per_bin: np.ndarray) -> np.ndarray:
    """Linear per-bin power to dBFS, with an exact-zero bin floored, not NaN."""
    power = np.asarray(power_per_bin, dtype=np.float64)
    floor = np.finfo(np.float64).tiny
    return (10.0 * np.log10(np.maximum(power, floor))).astype(np.float32)


# ---------------------------------------------------------------------------
# On-disk form
# ---------------------------------------------------------------------------
#
# `.npz` rather than JSON or CSV: a 32768-bin float32 array is 131 kB raw and
# compresses to well under half that, where the same numbers as JSON text
# would be several hundred kB and lossy at the last decimal. numpy alone reads
# it, which is the requirement -- no cellscan import, no hardware.


def write_tile_psd(path: Path, psd: TilePsd) -> Path:
    """Write one tile's PSD. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "freq_hz": np.asarray(psd.freq_hz, dtype=np.float64),
        "psd_dbfs": np.asarray(psd.psd_dbfs, dtype=np.float32),
        "meta": np.array(json.dumps(asdict(psd.meta), sort_keys=True)),
    }
    if psd.psd_dbfs_max is not None:
        arrays["psd_dbfs_max"] = np.asarray(psd.psd_dbfs_max, dtype=np.float32)
    np.savez_compressed(path, **arrays)
    return path


def read_tile_psd(path: Path) -> TilePsd:
    """Read back what `write_tile_psd` wrote."""
    with np.load(Path(path), allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        # A pre-GUI-Stage-4 file has no version key at all; stamp it "1.0"
        # here rather than letting the dataclass default claim otherwise.
        meta.setdefault("psd_format_version", PSD_FORMAT_VERSION_NO_MAX)
        return TilePsd(
            freq_hz=npz["freq_hz"],
            psd_dbfs=npz["psd_dbfs"],
            meta=PsdMetadata(**meta),
            psd_dbfs_max=(
                npz["psd_dbfs_max"] if "psd_dbfs_max" in npz.files else None
            ),
        )
