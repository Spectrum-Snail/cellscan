# SPDX-License-Identifier: AGPL-3.0-or-later
"""LTE Stage C by cell search: the PBCH CRC is the gate, not a surrogate margin.

**What runs, per (retained Stage C capture, EARFCN centre):**

1. The capture is gated exactly as `tools/survey_classify.py::load_window`
   gates it (CLAUDE.md rule 3), and up to `DEFAULT_WINDOW_S` of it is read.
2. `channelise()` shifts the centre to DC and resamples to exactly
   `LTE_CELLSEARCH_SAMPLE_RATE_HZ` (1.92 MS/s) with
   `scipy.signal.resample_poly(x, 1, D)`. Every capture ladder rate is
   1.92 MS/s x 2^k (`cellscan/survey/targeted.py::RATE_LADDER_HZ`), so D is an
   exact integer and nothing is interpolated.
3. The 1.92 MS/s buffer is written to a temporary cf32 file and
   `tools/lte_cellsearch_file` (srsRAN's own `srsran_ue_cellsearch_*` and
   `srsran_ue_mib_sync_*`, no srsue) searches all three N_ID^(2) and tries a
   MIB for every root with a PSS peak.
4. A centre has a cell iff at least one candidate has `mib_found`. Every
   decoded cell is kept -- several cells on one carrier are several results,
   never the strongest one (CLAUDE.md rule 11).

**The anti-alias filter (not a boxcar -- ARCHITECTURE.md D16).** Kaiser
low-pass stages designed with `scipy.signal.kaiserord`/`firwin`, 80 dB design
ripple (`FILTER_ATTENUATION_DB`):

* stage 1 (captures at 7.68 MS/s and up): capture rate -> 3.84 MS/s,
  passband 540 kHz, stopband 2.88 MHz (`STAGE1_STOPBAND_EDGE_HZ`);
* stage 2 (every decimating rate): 3.84 -> 1.92 MS/s, passband 540 kHz
  (`FILTER_PASSBAND_EDGE_HZ`, half of TS 36.211 §6.6.4's 72 central
  subcarriers), stopband 960 kHz (`FILTER_STOPBAND_EDGE_HZ`, output Nyquist).

| capture rate | taps | passband ripple (|f| <= 540 kHz) | alias suppression onto PBCH band (|f| >= 1380 kHz) | alias suppression into the output (|f| >= 960 kHz) |
|---|---|---|---|---|
| 3.84 MS/s | 47 | 0.0018 dB | 91.74 dB | 79.47 dB |
| 7.68 MS/s | 19 + 47 | 0.0034 dB | 80.54 dB | 79.65 dB |
| 15.36 MS/s | 35 + 47 | 0.0025 dB | 81.04 dB | 79.72 dB |
| 30.72 MS/s | 67 + 47 | 0.0025 dB | 81.79 dB | 79.76 dB |
| 61.44 MS/s | 133 + 47 | 0.0025 dB | 82.65 dB | 79.76 dB |

So: **>= 80.5 dB** of suppression for anything that folds onto the
PSS/SSS/PBCH band and **>= 79.4 dB** for anything that folds anywhere into the
1.92 MS/s output, at every rate. For comparison D16 puts `rf_file`'s boxcar
at roughly 13 dB. `tests/test_lte_cellsearch.py` re-measures these and fails
if they drift. A capture already at 1.92 MS/s is mixed and not filtered.

A capture already at 1.92 MS/s (`d == 1`) is still mixed directly, no FFT.
`channelise()` (single centre) is `channelise_many()` with one offset; it
recomputes the shared FFT on every call, so callers that channelise many
centres from one capture -- `scan_iq()` is the only one -- must call
`channelise_many()` to get the sharing this design exists for.

"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import fft as spfft
from scipy import signal

from cellscan.capture.gate import decode_rejection_reason
from cellscan.capture.sigmf import read_capture_result
from cellscan.model.lte_constants import (
    LTE_CELLSEARCH_SAMPLE_RATE_HZ,
    LTE_SYNC_PBCH_BANDWIDTH_HZ,
)
from cellscan.runtime_paths import runtime_root

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.survey.lte_cellsearch")

_REPO_ROOT = runtime_root()

# scripts/build_lte_cellsearch_file.sh's output. CELLSCAN_LTE_CELLSEARCH_BIN
# overrides it (tests, or a helper built elsewhere).
DEFAULT_HELPER_PATH = _REPO_ROOT / "build" / "lte_cellsearch_file" / "lte_cellsearch_file"
HELPER_ENV_VAR = "CELLSCAN_LTE_CELLSEARCH_BIN"

# Half of the 72 central subcarriers: everything the search and PBCH use.
FILTER_PASSBAND_EDGE_HZ = LTE_SYNC_PBCH_BANDWIDTH_HZ / 2.0
# The output Nyquist frequency: the final stage's stopband edge.
FILTER_STOPBAND_EDGE_HZ = LTE_CELLSEARCH_SAMPLE_RATE_HZ / 2.0
# Kaiser design ripple, both bands, both stages. A choice, not a spec value:
# comfortably past the receiver's own in-band dynamic range (docs/SURVEY.md §2.5's
# DC spur is 51-69 dB over the floor), so the filter is never the limit.
FILTER_ATTENUATION_DB = 80.0
# Anything at or beyond this offset folds onto the PSS/SSS/PBCH band after
# decimation to 1.92 MS/s: fs_out - passband edge.
PBCH_ALIAS_EDGE_HZ = LTE_CELLSEARCH_SAMPLE_RATE_HZ - FILTER_PASSBAND_EDGE_HZ

# Two stages when D >= 4. Stage 1 takes the capture to 3.84 MS/s with a
# filter shifted to the centre; its stopband starts where content would fold
# into the final 1.92 MS/s output band after that decimation
# (3.84 MS/s - 960 kHz = 2.88 MHz), so its transition band is 2.34 MHz wide
# instead of 420 kHz and it needs ~5.6x fewer taps. Stage 2 is the 540/960 kHz
# filter at 3.84 MS/s. A 2x input (3.84 MS/s) uses stage 2 only.
INTERMEDIATE_RATE_HZ = 2.0 * LTE_CELLSEARCH_SAMPLE_RATE_HZ
STAGE1_STOPBAND_EDGE_HZ = INTERMEDIATE_RATE_HZ - FILTER_STOPBAND_EDGE_HZ

DEFAULT_WINDOW_S = 0.5

# tools/lte_cellsearch_file --frames: 5 ms PSS frames per N_ID^(2), the
# helper's own default. 50 frames = 250 ms, and the helper shortens it on its
# own when the buffer is shorter (its `frames_used` output says by how much).
DEFAULT_FRAMES = 50

# Hard subprocess timeout. The helper takes ~0.1 s on 0.5 s of IQ; this only
# exists so a wedged helper cannot hang a survey (CLAUDE.md §6).
HELPER_TIMEOUT_S = 30.0


class HelperError(RuntimeError):
    """tools/lte_cellsearch_file failed: missing binary, non-zero exit, bad output."""


class RejectedCaptureError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Channeliser
# ---------------------------------------------------------------------------


def decimation_for(input_rate_hz: float) -> int:
    """The exact integer D with input_rate / D == 1.92 MS/s, or ValueError."""
    ratio = float(input_rate_hz) / LTE_CELLSEARCH_SAMPLE_RATE_HZ
    d = int(round(ratio))
    if d < 1 or abs(ratio - d) > 1e-9:
        raise ValueError(
            f"{input_rate_hz} Hz is not an integer multiple of "
            f"{LTE_CELLSEARCH_SAMPLE_RATE_HZ} Hz"
        )
    return d


def _kaiser_lowpass(rate_hz: float, pass_edge_hz: float, stop_edge_hz: float) -> np.ndarray:
    """Real, odd-length, linear-phase Kaiser low-pass with unity DC gain."""
    numtaps, beta = signal.kaiserord(
        FILTER_ATTENUATION_DB, (stop_edge_hz - pass_edge_hz) / (rate_hz / 2.0)
    )
    numtaps |= 1  # odd: a whole-sample group delay, centred taps
    taps = signal.firwin(
        numtaps, (pass_edge_hz + stop_edge_hz) / 2.0, window=("kaiser", beta), fs=rate_hz
    )
    taps.setflags(write=False)
    return taps


@lru_cache(maxsize=None)
def design_antialias_filter(input_rate_hz: float) -> tuple[np.ndarray, ...]:
    """The filter stages `channelise` applies at `input_rate_hz`, in order.

    Empty for 1.92 MS/s (no decimation); one stage (540/960 kHz at 3.84 MS/s)
    for 3.84 MS/s; two stages otherwise. Cached per rate per process.
    """
    d = decimation_for(input_rate_hz)
    if d == 1:
        return ()
    final = _kaiser_lowpass(INTERMEDIATE_RATE_HZ, FILTER_PASSBAND_EDGE_HZ, FILTER_STOPBAND_EDGE_HZ)
    if d == 2:
        return (final,)
    stage1 = _kaiser_lowpass(float(input_rate_hz), FILTER_PASSBAND_EDGE_HZ, STAGE1_STOPBAND_EDGE_HZ)
    return (stage1, final)


@dataclass(frozen=True)
class FilterMeasurement:

    input_rate_hz: float
    numtaps: tuple[int, ...]
    passband_ripple_db: float
    """Peak-to-peak gain variation over |f| <= FILTER_PASSBAND_EDGE_HZ."""
    alias_suppression_pbch_db: float
    """Minimum attenuation over |f| >= PBCH_ALIAS_EDGE_HZ (folds onto PBCH)."""
    alias_suppression_output_db: float
    """Minimum attenuation over |f| >= FILTER_STOPBAND_EDGE_HZ."""


def _composite_gain(freqs_hz: np.ndarray, input_rate_hz: float,
                    stages: tuple[np.ndarray, ...]) -> np.ndarray:
    """|H(f)| of the cascade `stages` designs, at arbitrary (signed) `freqs_hz`.

    Shared by `measure_filter` (frequencies 0 .. input Nyquist, unaffected by
    `np.abs` since already nonnegative) and `_channelise_fft` (frequencies
    relative to a centre, signed). Stage 2 runs after stage 1's decimation, so
    an input frequency f meets stage 2 at f folded into the intermediate
    (3.84 MS/s) band; the composite gain is |H1(f)| * |H2(fold(f))|.
    """
    afreqs = np.abs(np.asarray(freqs_hz, dtype=np.float64))
    if len(stages) == 1:
        _, response = signal.freqz(stages[0], worN=afreqs, fs=input_rate_hz)
        return np.abs(response)
    _, h1 = signal.freqz(stages[0], worN=afreqs, fs=input_rate_hz)
    folded = (afreqs + INTERMEDIATE_RATE_HZ / 2.0) % INTERMEDIATE_RATE_HZ - INTERMEDIATE_RATE_HZ / 2.0
    _, h2 = signal.freqz(stages[1], worN=np.abs(folded), fs=INTERMEDIATE_RATE_HZ)
    return np.abs(h1) * np.abs(h2)


def measure_filter(input_rate_hz: float, n_points: int = 1 << 18) -> FilterMeasurement:
    """Measure the cascade's composite response rather than trusting the design.

"""
    stages = design_antialias_filter(float(input_rate_hz))
    if not stages:
        raise ValueError(f"{input_rate_hz} Hz is not decimated; there is no filter to measure")
    freqs = np.linspace(0.0, input_rate_hz / 2.0, n_points, endpoint=False)
    gain = _composite_gain(freqs, float(input_rate_hz), stages)
    gain_db = 20.0 * np.log10(np.maximum(gain, 1e-300))
    passband = gain_db[freqs <= FILTER_PASSBAND_EDGE_HZ]
    return FilterMeasurement(
        input_rate_hz=float(input_rate_hz),
        numtaps=tuple(int(t.size) for t in stages),
        passband_ripple_db=round(float(passband.max() - passband.min()), 4),
        alias_suppression_pbch_db=round(float(-gain_db[freqs >= PBCH_ALIAS_EDGE_HZ].max()), 2),
        alias_suppression_output_db=round(float(-gain_db[freqs >= FILTER_STOPBAND_EDGE_HZ].max()), 2),
    )


def measure_channelise_response(input_rate_hz: float, n_points: int = 1 << 18) -> FilterMeasurement:
    """`measure_filter`'s equivalent for what `_channelise_fft` actually applies.

    In-window (|f| <= the extracted window's own edge, the output Nyquist
    `FILTER_STOPBAND_EDGE_HZ` to within less than one DFT bin -- `n_out/n_in`
    is `1/d` to a `ceil()` rounding of at most one sample, and a real
    capture's bin spacing is a few Hz against a 960 kHz edge) the response is
    `_composite_gain`, identical to `measure_filter`. Outside it,
    `_channelise_fft` never includes those DFT bins in the inverse transform
    at all -- exactly zero, not merely attenuated -- so this reports `-inf`
    there, floored the same way `measure_filter` floors its own near-zero
    gains before the log. This is an analytic model of the real extraction
    (same window edge, same gain function `_channelise_fft` calls), not a
    separate approximation.
    """
    stages = design_antialias_filter(float(input_rate_hz))
    if not stages:
        raise ValueError(f"{input_rate_hz} Hz is not decimated; there is no filter to measure")
    freqs = np.linspace(0.0, input_rate_hz / 2.0, n_points, endpoint=False)
    window_edge_hz = FILTER_STOPBAND_EDGE_HZ
    gain = _composite_gain(freqs, float(input_rate_hz), stages)
    gain = np.where(freqs <= window_edge_hz, gain, 0.0)
    gain_db = 20.0 * np.log10(np.maximum(gain, 1e-300))
    passband = gain_db[freqs <= FILTER_PASSBAND_EDGE_HZ]
    return FilterMeasurement(
        input_rate_hz=float(input_rate_hz),
        numtaps=tuple(int(t.size) for t in stages),
        passband_ripple_db=round(float(passband.max() - passband.min()), 4),
        alias_suppression_pbch_db=round(float(-gain_db[freqs >= PBCH_ALIAS_EDGE_HZ].max()), 2),
        alias_suppression_output_db=round(float(-gain_db[freqs >= FILTER_STOPBAND_EDGE_HZ].max()), 2),
    )


def output_length_for(n_in: int, d: int) -> int:
    """The exact sample count `channelise`/`channelise_many` produce for
    `n_in` input samples at decimation `d` -- matches
    `ceil(ceil(n_in/(d//2))/2)`, the two-stage `resample_poly` chain's own
    length (`ceil(len(x)*up/down)` per stage, up=1)."""
    if d == 1:
        return n_in
    if d == 2:
        return -(-n_in // 2)
    l1 = -(-n_in // (d // 2))
    return -(-l1 // 2)


def _channelise_k_and_gain(n_in: int, input_rate_hz: float, d: int,
                           stages: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The per-bin index offsets `k` and composite gain, shared by every centre.

"""
    n_out = output_length_for(n_in, d)
    df = float(input_rate_hz) / n_in
    half_lo = n_out // 2
    half_hi = n_out - half_lo
    k = np.concatenate([np.arange(0, half_hi), np.arange(-half_lo, 0)])
    gain = _composite_gain(k * df, float(input_rate_hz), stages).astype(np.float32)
    return k, gain


def _channelise_fft(X: np.ndarray, n_in: int, input_rate_hz: float,
                    offset_hz: float, d: int, k: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """`offset_hz` to DC at 1.92 MS/s, from `X = scipy.fft.fft(iq)` (d > 1).

    Filtering-then-decimating-to-1.92-MS/s is a DFT bin selection: take the
    `n_out`-wide window of `X` centred on `offset_hz`'s nearest bin, shape it
    with the cascade's own composite gain (`_composite_gain`, the same
    function and values `measure_filter` reports), and inverse-transform at
    the shorter length. See the module docstring for the derivation, the
    circular-convolution/edge-effect argument and the residual-CFO bound.

    `k` and `gain` are `_channelise_k_and_gain`'s output for this
    `(n_in, input_rate_hz, d, stages)` -- precomputed once by the caller and
    shared across every centre of a capture, since neither depends on
    `offset_hz`.
    """
    n_out = k.size
    df = float(input_rate_hz) / n_in
    b0 = int(round(float(offset_hz) / df)) % n_in
    idx = (b0 + k) % n_in
    y_spec = X[idx].copy()
    y_spec *= gain
    y = spfft.ifft(y_spec, workers=1) * (n_out / n_in)
    return y.astype(np.complex64)


def channelise(iq: np.ndarray, input_rate_hz: float, offset_hz: float) -> np.ndarray:
    """`offset_hz` (relative to the capture centre) to DC, at 1.92 MS/s.

    One centre's worth of `channelise_many` -- computes its own forward FFT.
    `scan_iq` calls `channelise_many` directly to share that FFT across a
    capture's centres instead; use this for a single centre.
    """
    return channelise_many(iq, input_rate_hz, [offset_hz])[0]


def channelise_many(iq: np.ndarray, input_rate_hz: float,
                    offsets_hz: Iterable[float]) -> list[np.ndarray]:
    """`channelise` at every offset in `offsets_hz`, sharing one forward FFT
    of `iq` (2026-09-25 operator decision: restructured for speed, see the
    module docstring). A capture already at 1.92 MS/s (`d == 1`) needs no FFT
    at all -- each offset is a direct mix.
    """
    x = np.asarray(iq, dtype=np.complex64)
    d = decimation_for(input_rate_hz)
    offsets = list(offsets_hz)
    if d == 1:
        n = np.arange(x.size, dtype=np.float64)
        out = []
        for offset_hz in offsets:
            omega = 2.0 * np.pi * float(offset_hz) / float(input_rate_hz)
            out.append((x * np.exp(-1j * omega * n)).astype(np.complex64))
        return out
    stages = design_antialias_filter(float(input_rate_hz))
    X = spfft.fft(x, workers=1)
    k, gain = _channelise_k_and_gain(x.size, float(input_rate_hz), d, stages)
    return [_channelise_fft(X, x.size, input_rate_hz, offset_hz, d, k, gain) for offset_hz in offsets]


class _LazyChanneliser:
    """`channelise_many`'s FFT-sharing, one centre at a time.

    `channelise_many` returns every centre's samples at once, which is fine
    when nothing else happens between centres. `scan_iq` interleaves each
    centre's channelise step with a file write, a `tools/lte_cellsearch_file`
    subprocess and its own timing, so it needs the shared FFT computed lazily,
    on the first centre that actually needs it, and reused after that.
    """

    def __init__(self, iq: np.ndarray, input_rate_hz: float) -> None:
        self._x = np.asarray(iq, dtype=np.complex64)
        self._rate = float(input_rate_hz)
        self._d = decimation_for(self._rate)
        self._stages = design_antialias_filter(self._rate) if self._d > 1 else ()
        self._X: np.ndarray | None = None
        self._k: np.ndarray | None = None
        self._gain: np.ndarray | None = None

    def channelise(self, offset_hz: float) -> np.ndarray:
        if self._d == 1:
            n = np.arange(self._x.size, dtype=np.float64)
            omega = 2.0 * np.pi * float(offset_hz) / self._rate
            return (self._x * np.exp(-1j * omega * n)).astype(np.complex64)
        if self._X is None:
            self._X = spfft.fft(self._x, workers=1)
            self._k, self._gain = _channelise_k_and_gain(
                self._x.size, self._rate, self._d, self._stages
            )
        return _channelise_fft(
            self._X, self._x.size, self._rate, offset_hz, self._d, self._k, self._gain
        )


def _shift_and_decimate(x: np.ndarray, rate_hz: float, offset_hz: float,
                        taps: np.ndarray, factor: int) -> np.ndarray:
    """resample_poly(x * exp(-j w n), 1, factor, window=taps), computed by
    shifting the taps instead of the signal.

    With w = 2 pi offset / rate and linear-phase taps centred on `half`,
    sum_k h[k] x[mD+half-k] e^{-jw(mD+half-k)} = e^{-jwmD} sum_k (h[k] e^{jw(k-half)}) x[...],
    so filter with the modulated taps and de-rotate the (short) output.

    Restored verbatim (2026-09-25, hybrid FFT-screen/FIR-confirm decision,
    module docstring) from the FIR channeliser this repo ran before the
    same-day FFT restructure -- `channelise_fir` below is its only caller,
    and its whole purpose is to reproduce that baseline exactly.
    """
    omega = 2.0 * np.pi * float(offset_hz) / float(rate_hz)
    half = (taps.size - 1) // 2
    k = np.arange(taps.size, dtype=np.float64) - half
    shifted = (taps * np.exp(1j * omega * k)).astype(np.complex64)
    y = signal.resample_poly(x, 1, factor, window=shifted)
    m = np.arange(y.size, dtype=np.float64)
    return (y * np.exp(-1j * omega * factor * m)).astype(np.complex64)


def channelise_fir(iq: np.ndarray, input_rate_hz: float, offset_hz: float) -> np.ndarray:
    """`offset_hz` (relative to the capture centre) to DC, at 1.92 MS/s -- the
    two-stage FIR chain (`resample_poly` with modulated taps), restored
    byte-for-byte from before the 2026-09-25 FFT restructure.

    Equal, to float32 rounding, to mixing `iq` by -offset_hz and running
    `resample_poly` through each stage of `design_antialias_filter` in turn
    (`test_channelise_fir_is_bit_identical_to_the_pre_fft_algorithm`).

    `scan_iq` calls this only as the FIR-confirm pass at a centre where the
    FFT screen (`channelise`/`channelise_many`, above) already found a
    CRC-passing candidate -- see the module docstring, "FFT screen, FIR
    confirm". It is deliberately not FFT-sharing across centres the way
    `channelise_many` is: it exists to reproduce the pre-restructure
    baseline exactly on the rare centre that needs it, not to be the hot
    path.
    """
    x = np.asarray(iq, dtype=np.complex64)
    d = decimation_for(input_rate_hz)
    stages = design_antialias_filter(float(input_rate_hz))
    if d == 1:
        n = np.arange(x.size, dtype=np.float64)
        omega = 2.0 * np.pi * float(offset_hz) / float(input_rate_hz)
        return (x * np.exp(-1j * omega * n)).astype(np.complex64)
    if d == 2:
        return _shift_and_decimate(x, input_rate_hz, offset_hz, stages[0], 2)
    y = _shift_and_decimate(x, input_rate_hz, offset_hz, stages[0], d // 2)
    return signal.resample_poly(y, 1, 2, window=stages[1].astype(np.float32)).astype(np.complex64)


# ---------------------------------------------------------------------------
# Helper invocation and parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HelperCandidate:
    """One JSON line of tools/lte_cellsearch_file: one N_ID^(2) with a PSS peak.

    `mib_found` is the helper's *confirmed* MIB: two CRC-passing decodes from
    separate acquisitions agreeing on dl-Bandwidth, PHICH and ports, with an
    SFN advance equal to the radio frames between them. `n_rb`, `nof_ports`,
    `phich` and `sfn` belong to that confirmed MIB. `first_crc_pass` is the
    first single CRC pass whether or not it was ever confirmed -- diagnostics
    only (docs/LTE_CELLSEARCH.md §2 explains why one pass is not a detection).
    """

    n_id_2: int
    pci: int
    cp: str
    frame_type: str
    peak: float
    psr: float
    detect_ratio: float
    cfo_hz: float
    mib_found: bool
    n_rb: int | None
    nof_ports: int | None
    phich: dict[str, str] | None
    sfn: int | None
    mib_offset_samples: int | None
    confirming_offset_samples: int | None
    first_crc_pass: dict[str, Any] | None
    crc_passes: int
    mib_attempts: int
    search_cfo_hz: float
    frames_used: int
    samples: int
    # M21.3: present on a line only when the helper ran with `--all-pcis`
    # (`tools/lte_cellsearch_file`): the number of the scan's per-frame PSS
    # detections that named this PCI, the scan's total detected frames, and the
    # wall time of this PCI's MIB schedule. None when the helper did not emit
    # them. They are left out of `CentreResult.as_record()` when None, so a
    # Stage C row is byte-identical to its pre-M21.3 form with the flag off.
    detections: int | None = None
    n_detected_frames: int | None = None
    cell_elapsed_s: float | None = None


_CANDIDATE_OPTIONAL_FIELDS = ("detections", "n_detected_frames", "cell_elapsed_s")
_CANDIDATE_FIELDS = tuple(
    f for f in HelperCandidate.__dataclass_fields__ if f not in _CANDIDATE_OPTIONAL_FIELDS
)


def parse_helper_output(text: str) -> list[HelperCandidate]:
    """Pure: helper stdout -> candidates. Raises HelperError on a malformed line.

    The helper's contract is one JSON object per line and nothing else, so an
    unparseable line is a broken helper, not noise to skip.
    """
    out: list[HelperCandidate] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HelperError(f"line {lineno} is not JSON: {line[:120]!r}") from exc
        missing = [f for f in _CANDIDATE_FIELDS if f not in raw]
        if missing:
            raise HelperError(f"line {lineno} lacks {missing}: {line[:120]!r}")
        optional = {f: raw[f] for f in _CANDIDATE_OPTIONAL_FIELDS if f in raw}
        for f in ("detections", "n_detected_frames"):
            v = optional.get(f)
            if f in optional and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
                raise HelperError(f"line {lineno}: {f} must be a non-negative integer: {line[:120]!r}")
        v = optional.get("cell_elapsed_s")
        if "cell_elapsed_s" in optional and (
            isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0
        ):
            raise HelperError(f"line {lineno}: cell_elapsed_s must be a non-negative number: {line[:120]!r}")
        candidate = HelperCandidate(**{f: raw[f] for f in _CANDIDATE_FIELDS}, **optional)
        if candidate.mib_found and candidate.n_rb is None:
            raise HelperError(f"line {lineno}: mib_found without n_rb")
        if candidate.pci % 3 != candidate.n_id_2:
            # TS 36.211 §6.11: PCI = 3*N_ID^(1) + N_ID^(2). The helper derives
            # the PCI from the root it searched, so this can only mean a bug.
            raise HelperError(f"line {lineno}: pci {candidate.pci} is not on root {candidate.n_id_2}")
        out.append(candidate)
    return out


def helper_path() -> Path:
    override = os.environ.get(HELPER_ENV_VAR)
    return Path(override) if override else DEFAULT_HELPER_PATH


def run_helper(
    data_path: Path,
    *,
    frames: int = DEFAULT_FRAMES,
    binary: Path | None = None,
    timeout_s: float = HELPER_TIMEOUT_S,
    all_pcis: bool = False,
    min_detections: int = 1,
) -> list[HelperCandidate]:
    """Run the helper on one 1.92 MS/s cf32 file. Raises HelperError on failure.

    `all_pcis` (M21.3, default off) adds `--all-pcis`: one JSON line per distinct
    PCI the scan detected (with at least `min_detections` per-frame detections,
    except the library's own mode PCI, which is always reported) instead of one
    line per N_ID^(2). With it off the command line, and so the output, is
    unchanged. `min_detections` is only meaningful with `all_pcis`.
    """
    if min_detections < 1:
        raise ValueError(f"min_detections must be >= 1, got {min_detections!r}")
    if min_detections != 1 and not all_pcis:
        raise ValueError("min_detections other than 1 requires all_pcis=True")
    exe = binary or helper_path()
    if not exe.is_file():
        raise HelperError(f"{exe} not found -- run scripts/build_lte_cellsearch_file.sh")
    cmd = [str(exe), "--input", str(data_path), "--frames", str(int(frames))]
    if all_pcis:
        cmd.append("--all-pcis")
        if min_detections != 1:
            cmd += ["--min-detections", str(int(min_detections))]
    logger.debug("running: %s", " ".join(cmd))
    timeout_s = scaled(timeout_s)  # M35 phase 2 (D85): CELLSCAN_TIMEOUT_SCALE
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise HelperError(f"timed out after {timeout_s} s: {' '.join(cmd)}") from exc
    if proc.returncode != 0:
        raise HelperError(
            f"exit {proc.returncode}: {' '.join(cmd)}: {proc.stderr.strip()[-500:]}"
        )
    return parse_helper_output(proc.stdout)


# ---------------------------------------------------------------------------
# Per-centre scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CentreResult:

    centre_hz: float
    capture_index: int | None
    capture_id: str | None
    input_rate_hz: float | None
    decimation: int | None
    offset_hz: float | None
    window_s: float | None
    passband_clipped: bool
    """True when centre +/- 540 kHz reaches past the capture's own Nyquist
    band -- the search ran on a partial PBCH band and a miss there is weak
    evidence. Recorded, never used to skip (rule 8)."""
    candidates: list[HelperCandidate] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float | None = None
    channelise_elapsed_s: float | None = None
    helper_elapsed_s: float | None = None
    channeliser: str = "fft"
    """Which channeliser produced `candidates` (module docstring, "FFT
    screen, FIR confirm"): `"fft"` when the FFT screen found no CRC pass at
    all and its own result stands unconfirmed, `"fir_confirm"` when a screen
    CRC pass triggered a FIR re-channelise and `candidates` is the FIR
    pass's own result."""
    screen_candidates: list[HelperCandidate] | None = None
    """The FFT screen's own candidates, kept only when `channeliser ==
    "fir_confirm"` so a screen/confirm disagreement is visible (CLAUDE.md
    rule 8) rather than overwritten silently. `None` when no confirm ran --
    `candidates` above already *is* the screen's result in that case."""
    confirm_channelise_elapsed_s: float | None = None
    """Wall time in `channelise_fir()` for the confirm pass. `None` when no
    confirm ran."""
    confirm_helper_elapsed_s: float | None = None
    """Wall time in `run_helper()` for the confirm pass. `None` when no
    confirm ran."""

    @property
    def cells(self) -> list[HelperCandidate]:
        """Every candidate with a confirmed MIB, in N_ID^(2) order."""
        return [c for c in self.candidates if c.mib_found]

    @property
    def cell_found(self) -> bool:
        return bool(self.cells)

    def as_record(self) -> dict[str, Any]:
        record = asdict(self)
        # M21.3: the three optional helper fields exist only for an `--all-pcis`
        # run; a None one is dropped so a flag-off record has no new key.
        for key in ("candidates", "screen_candidates"):
            for cand in record.get(key) or []:
                for f in _CANDIDATE_OPTIONAL_FIELDS:
                    if cand.get(f) is None:
                        cand.pop(f, None)
        record["cell_found"] = self.cell_found
        return record


def row_detail(result: CentreResult) -> dict[str, Any]:
    """The `detail` a Stage C row carries for a cell-search-classified centre.

    `cells` holds every cell with a confirmed MIB (rule 11). The scalar `pci`, `n_rb`,
    `cfo_hz`, `peak`, `psr` fields are filled only when they are unambiguous:
    `pci` and its companions when exactly one cell decoded, `n_rb` whenever
    every decoded cell agrees on it (co-located sectors on one carrier share
    the channel). Otherwise they are None and the disagreement is recorded, not
    resolved.

"""
    def _candidate_dict(c: HelperCandidate) -> dict[str, Any]:
        return {
            "pci": c.pci, "n_id_2": c.n_id_2, "n_rb": c.n_rb, "cfo_hz": c.cfo_hz,
            "peak": c.peak, "psr": c.psr, "frame_type": c.frame_type, "cp": c.cp,
            "nof_ports": c.nof_ports, "phich": c.phich, "sfn": c.sfn,
            "crc_passes": c.crc_passes, "mib_found": c.mib_found,
        }

    cells = [_candidate_dict(c) for c in result.cells]
    single = cells[0] if len(cells) == 1 else None
    n_rbs = sorted({c["n_rb"] for c in cells})
    return {
        "gate": "pbch_crc",
        "pci": single["pci"] if single else None,
        "n_rb": n_rbs[0] if len(n_rbs) == 1 else None,
        "n_rb_disagreement": n_rbs if len(n_rbs) > 1 else None,
        "cfo_hz": single["cfo_hz"] if single else None,
        "peak": single["peak"] if single else None,
        "psr": single["psr"] if single else None,
        "pcis": [c["pci"] for c in cells],
        "cells": cells,
        "passband_clipped": result.passband_clipped,
        "window_s": result.window_s,
        "elapsed_s": result.elapsed_s,
        "channelise_elapsed_s": result.channelise_elapsed_s,
        "helper_elapsed_s": result.helper_elapsed_s,
        "channeliser": result.channeliser,
        "screen_candidates": (
            [_candidate_dict(c) for c in result.screen_candidates]
            if result.screen_candidates is not None else None
        ),
        "confirm_channelise_elapsed_s": result.confirm_channelise_elapsed_s,
        "confirm_helper_elapsed_s": result.confirm_helper_elapsed_s,
    }


def load_capture_iq(meta_path: Path, max_window_s: float) -> tuple[np.ndarray, float, float]:
    """

    Unlike `tools/survey_classify.py::load_window` a shorter file is not an
    error: sweeps before 2026-09-15 retained 0.25 s, and the helper reports the
    frames it could use.
    """
    result = read_capture_result(Path(meta_path))
    reason = decode_rejection_reason(result)
    if reason is not None:
        raise RejectedCaptureError(f"{meta_path}: {reason}")
    fs = float(result.actual_rate_hz)
    want = int(round(fs * max_window_s))
    iq = np.fromfile(result.data_path, dtype=np.complex64, count=want)
    return iq, fs, float(result.actual_centre_hz)


def scan_iq(
    iq: np.ndarray,
    input_rate_hz: float,
    capture_centre_hz: float,
    centres_hz: Iterable[float],
    *,
    capture_index: int | None = None,
    capture_id: str | None = None,
    frames: int = DEFAULT_FRAMES,
    binary: Path | None = None,
    tmp_dir: Path | None = None,
    all_pcis: bool = False,
) -> list[CentreResult]:
    """Cell search at each centre of one already-loaded capture, serially.

    **FFT screen, FIR confirm** (module docstring): every centre runs the FFT
    channeliser first. Only where that screen's own candidates show any
    `crc_passes > 0` or `mib_found` does a second pass re-channelise the same
    centre with `channelise_fir` and re-run the helper; that FIR pass's
    candidates are the centre's final result and the screen's own candidates
    are kept in `CentreResult.screen_candidates`. A centre with no CRC pass
    on any screen candidate keeps the screen's result, unconfirmed.

    `all_pcis` (M21.3, default off) is passed to both helper runs, the FFT
    screen and the FIR confirm, so every detected PCI is reported by each.
    """
    window_s = iq.size / float(input_rate_hz)
    try:
        decimation = decimation_for(input_rate_hz)
    except ValueError as exc:
        return [
            CentreResult(
                centre_hz=float(c), capture_index=capture_index, capture_id=capture_id,
                input_rate_hz=input_rate_hz, decimation=None, offset_hz=None,
                window_s=window_s, passband_clipped=False, error=str(exc),
            )
            for c in centres_hz
        ]
    # Passed only when on, so a flag-off call is exactly the pre-M21.3 call.
    helper_extra: dict[str, Any] = {"all_pcis": True} if all_pcis else {}
    out: list[CentreResult] = []
    # One channeliser per capture: its forward FFT is computed once, on the
    # first centre below that needs it, and shared by every later centre
    # (docstring: "one capture-rate FFT, not one FIR pass per centre").
    channeliser = _LazyChanneliser(iq, input_rate_hz)
    with tempfile.TemporaryDirectory(prefix="cellscan-lte-cellsearch-", dir=tmp_dir) as tmp:
        data_path = Path(tmp) / "centre.cf32"
        for centre in centres_hz:
            started = time.monotonic()
            offset = float(centre) - float(capture_centre_hz)
            clipped = abs(offset) + FILTER_PASSBAND_EDGE_HZ > input_rate_hz / 2.0
            base = dict(
                centre_hz=float(centre), capture_index=capture_index, capture_id=capture_id,
                input_rate_hz=float(input_rate_hz), decimation=decimation, offset_hz=offset,
                window_s=round(window_s, 6), passband_clipped=clipped,
            )
            channelise_elapsed_s: float | None = None
            helper_elapsed_s: float | None = None
            confirm_channelise_elapsed_s: float | None = None
            confirm_helper_elapsed_s: float | None = None
            channeliser_used = "fft"
            screen_candidates: list[HelperCandidate] | None = None
            try:
                channelise_started = time.monotonic()
                channeliser.channelise(offset).tofile(data_path)
                channelise_elapsed_s = round(time.monotonic() - channelise_started, 4)
                helper_started = time.monotonic()
                candidates = run_helper(data_path, frames=frames, binary=binary, **helper_extra)
                helper_elapsed_s = round(time.monotonic() - helper_started, 4)
                error = None
            except HelperError as exc:
                logger.error("lte cellsearch (fft screen) at %.3f MHz: %s", float(centre) / 1e6, exc)
                candidates, error = [], str(exc)

            if error is None and any(c.crc_passes > 0 or c.mib_found for c in candidates):
                screen_candidates = candidates
                channeliser_used = "fir_confirm"
                try:
                    confirm_started = time.monotonic()
                    channelise_fir(iq, input_rate_hz, offset).tofile(data_path)
                    confirm_channelise_elapsed_s = round(time.monotonic() - confirm_started, 4)
                    confirm_helper_started = time.monotonic()
                    candidates = run_helper(data_path, frames=frames, binary=binary, **helper_extra)
                    confirm_helper_elapsed_s = round(time.monotonic() - confirm_helper_started, 4)
                    error = None
                except HelperError as exc:
                    logger.error(
                        "lte cellsearch (fir confirm) at %.3f MHz: %s", float(centre) / 1e6, exc
                    )
                    # A confirm-pass failure is still an error, never a
                    # silent "no cell" (CLAUDE.md rule 8) -- it is not
                    # papered over by falling back to the screen's own
                    # (unconfirmed, by design) candidates.
                    candidates, error = [], f"fir_confirm: {exc}"

            out.append(CentreResult(
                **base, candidates=candidates, error=error,
                elapsed_s=round(time.monotonic() - started, 4),
                channelise_elapsed_s=channelise_elapsed_s,
                helper_elapsed_s=helper_elapsed_s,
                channeliser=channeliser_used,
                screen_candidates=screen_candidates,
                confirm_channelise_elapsed_s=confirm_channelise_elapsed_s,
                confirm_helper_elapsed_s=confirm_helper_elapsed_s,
            ))
    return out


def scan_capture(
    meta_path: Path,
    centres_hz: Sequence[float],
    *,
    window_s: float = DEFAULT_WINDOW_S,
    capture_index: int | None = None,
    capture_id: str | None = None,
    frames: int = DEFAULT_FRAMES,
    binary: Path | None = None,
    all_pcis: bool = False,
) -> list[CentreResult]:
    """

    `all_pcis` (M21.3, default off): see `scan_iq`."""
    try:
        iq, fs, actual_centre = load_capture_iq(Path(meta_path), window_s)
    except (RejectedCaptureError, OSError) as exc:
        logger.warning("%s: %s", meta_path, exc)
        return [
            CentreResult(
                centre_hz=float(c), capture_index=capture_index, capture_id=capture_id,
                input_rate_hz=None, decimation=None, offset_hz=None, window_s=None,
                passband_clipped=False, error=str(exc),
            )
            for c in centres_hz
        ]
    return scan_iq(
        iq, fs, actual_centre, centres_hz, capture_index=capture_index,
        capture_id=capture_id, frames=frames, binary=binary,
        all_pcis=all_pcis,
    )


# ---------------------------------------------------------------------------
# Parallel scan over many captures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScanJob:

    meta_path: str
    centres_hz: tuple[float, ...]
    capture_index: int | None = None
    capture_id: str | None = None


def _worker_init() -> None:
    # Same reasoning as tools/survey_classify.py::_worker_init: each worker is
    # already the unit of parallelism.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


# One loaded capture per worker process: consecutive chunks of the same
# capture reuse it rather than re-reading up to 245 MB.
_worker_cache: dict[str, tuple[np.ndarray, float, float]] = {}


def _scan_chunk(
    meta_path: str, centres: tuple[float, ...], capture_index: int | None,
    capture_id: str | None, window_s: float, frames: int, binary: str | None,
) -> list[CentreResult]:
    if meta_path not in _worker_cache:
        _worker_cache.clear()
        try:
            _worker_cache[meta_path] = load_capture_iq(Path(meta_path), window_s)
        except (RejectedCaptureError, OSError) as exc:
            return [
                CentreResult(
                    centre_hz=float(c), capture_index=capture_index, capture_id=capture_id,
                    input_rate_hz=None, decimation=None, offset_hz=None, window_s=None,
                    passband_clipped=False, error=str(exc),
                )
                for c in centres
            ]
    iq, fs, actual_centre = _worker_cache[meta_path]
    return scan_iq(
        iq, fs, actual_centre, centres, capture_index=capture_index, capture_id=capture_id,
        frames=frames, binary=Path(binary) if binary else None,
    )


def scan_jobs(
    jobs: Sequence[ScanJob],
    *,
    workers: int = 8,
    chunk_size: int = 8,
    window_s: float = DEFAULT_WINDOW_S,
    frames: int = DEFAULT_FRAMES,
    binary: Path | None = None,
) -> list[CentreResult]:
    """Scan every (capture, centre) pair, centres chunked across a process pool.

    Results come back in job order, centres in the order given. `workers=1`
    runs in this process.
    """
    chunks: list[tuple] = []
    for job in jobs:
        centres = tuple(float(c) for c in job.centres_hz)
        for i in range(0, len(centres), chunk_size):
            chunks.append((
                job.meta_path, centres[i:i + chunk_size], job.capture_index, job.capture_id,
                window_s, frames, str(binary) if binary else None,
            ))
    if not chunks:
        return []
    if workers <= 1:
        return [r for chunk in chunks for r in _scan_chunk(*chunk)]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(chunks)), mp_context=ctx, initializer=_worker_init
    ) as pool:
        results = pool.map(_scan_chunk, *zip(*chunks))
        return [r for chunk_results in results for r in chunk_results]


def filter_table(rates_hz: Iterable[float]) -> list[FilterMeasurement]:
    """`measure_filter` over several rates, skipping D = 1 (no filter runs)."""
    return [measure_filter(r) for r in rates_hz if decimation_for(r) > 1]


__all__ = [
    "CentreResult", "FilterMeasurement", "HelperCandidate", "HelperError",
    "RejectedCaptureError", "ScanJob", "channelise", "channelise_fir", "channelise_many", "decimation_for",
    "design_antialias_filter", "filter_table", "load_capture_iq", "measure_channelise_response",
    "measure_filter", "output_length_for", "parse_helper_output", "row_detail", "run_helper",
    "scan_capture", "scan_iq", "scan_jobs",
]
