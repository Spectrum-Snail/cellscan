#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12 Stage A spike: is there a UMTS carrier at this frequency at all?

Correlates a capture against the TS 25.213 §5.2.3.1 primary synchronisation
code and looks for the one signature only a real WCDMA FDD downlink
produces: a correlation peak train with **2560-chip periodicity**, sustained
across consecutive slots.

Why periodicity and not simply "a big peak": the PSC's own aperiodic
autocorrelation has sidelobes only 12.04 dB down (64 against a mainlobe of
256 -- tests/test_wcdma_sync_codes.py pins that number), and noise throws up
tall isolated peaks routinely. docs/CHANNEL_CATALOGUE.md §5 is a whole
session lost to a plausible single detection on a WCDMA-asserted frequency
that never reproduced. Amplitude alone is not evidence.

Four independent measurements are reported, and the gate needs all four:

1. **Peak-to-floor**, from folding |correlation| into one slot's worth of
   bins and summing. This assumes the 2560 hypothesis, so it cannot be the
   only evidence.
2. **Measured period**, from folding at every period from 1200 to 4000
   chips and asking which one produces the sharpest peak. This assumes
   nothing -- 2560 has to win against 2800 competitors. Folding at a wrong
   period smears the peak away, so unlike a spectral-line estimator it is
   not fooled by co-channel signals that happen to have energy at a
   harmonic of the slot rate.
3. **PSC specificity**, from repeating the whole measurement with random
   256-chip sequences in place of the PSC. A real UMTS carrier's peak is
   matched to that exact Golay sequence and collapses when the reference is
   wrong; structure that merely happens to be periodic does not care what
   it is correlated against. This is the measurement that tells a genuine
   detection apart from a detector bug.
4. **Consecutive slots** showing a peak at the detected offset, which
   separates a sustained carrier from a burst or a transient.

Measurement 2 replaced a spectral-line periodicity estimator that ran on the
whole correlation magnitude sequence. That estimator was wrong and this is
recorded because the failure is instructive: on two band 8 captures it
reported 1 ms and 2 ms rather than 666.67 us, because the strongest
periodicity in a 5 MHz window of band 8 belongs to a co-channel LTE or GSM
carrier, not to the PSC peak train it was supposed to be measuring. Note
that 2560 chips is exactly one fifteenth of a 10 ms frame and one third of
2 ms, so *any* LTE-like signal puts a line there -- a spectral estimator
cannot separate the two, and a fold sweep can.

This is deliberately the straightforward FFT correlation, not the
hierarchical fast correlator (docs/ROADMAP.md M12: "the hierarchical
structure is an optimization, not a requirement, and should not be attempted
first").

Usage:
    python tools/wcdma_spike.py path/to/capture.sigmf-meta
    python tools/wcdma_spike.py capture.sigmf-meta --frames 40 --save-profile p.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellscan.capture.sigmf import read_capture_result  # noqa: E402
from cellscan.decoders.wcdma.sync_codes import psc_samples  # noqa: E402
from cellscan.model.arfcn import ArfcnError, nearest_uarfcn  # noqa: E402
from cellscan.model.wcdma_constants import (  # noqa: E402
    CHIP_RATE_CPS,
    CHIPS_PER_SLOT,
    PSC_LENGTH_CHIPS,
    SLOTS_PER_FRAME,
    UARFCN_STEP_HZ,
)

# ---------------------------------------------------------------------------
# Constants. None of these is a spec value; each is a detector design choice,
# so each carries the reason it has the value it has.
# ---------------------------------------------------------------------------

# The floor is the correlator output away from the PSC arrival, so it must
# exclude the sidelobe skirt either side of the peak. Those sidelobes are a
# deterministic property of the sequence (TS 25.213 Annex A), not noise, and
# folding across slots accumulates them exactly as it accumulates the peak.
# One PSC length either side covers the whole skirt: the aperiodic
# autocorrelation is identically zero beyond +/-255 chips.
_FLOOR_GUARD_CHIPS = PSC_LENGTH_CHIPS

# A slot counts as "showing a peak" when its own correlation magnitude at
# the detected offset exceeds this factor times that slot's median
# magnitude. 3.0 is ~9.5 dB -- just under the 10 dB SNR gate, so the slot
# count is not implicitly gated on the quantity it is meant to corroborate.
_PER_SLOT_PEAK_FACTOR = 3.0

# Peaks used for the reported median spacing must clear the floor by this
# much. Diagnostic only: the gate uses the spectral period, which needs no
# peak picking at all.
_PERIODICITY_PEAK_FACTOR = 4.0
_MAX_PEAK_CANDIDATES = 20_000
_SPACING_TOL_CHIPS = 0.5

# Fold-period sweep band: half a slot to just over one and a half slots,
# at 1-chip resolution. Wide enough that 2560 wins on merit rather than by
# being the only candidate offered, and it contains the periods that
# actually compete here -- 1280 (half-slot alias), 1920 (LTE 0.5 ms slot),
# 3840 (LTE 1 ms subframe), which is what the negative controls select.
_PERIOD_SWEEP_LO_CHIPS = 1_200
_PERIOD_SWEEP_HI_CHIPS = 4_000

# A fold one or two chips either side of the true period still catches most
# of the peak, so "the best wrong period" has to stand clear of the winner.
_PERIOD_ALIAS_GUARD_CHIPS = 8

# Surrogate sequences for the specificity test. Eight is enough to bound the
# best-of-surrogates: on live captures the spread across eight was under
# 0.5 dB. Fixed seed so a rerun on the same file gives the same number --
# reproducibility across two captures is the gate, and a detector whose own
# output wandered would make that impossible to judge.
_N_SURROGATES = 8
_SURROGATE_SEED = 20260822

# Carrier frequency offset search. Widened from +/-10 kHz / 2.5 kHz to
# +/-60 kHz / 2 kHz in M12 Stage A2, and the reason is the whole of that
# stage.
#
# The offset that matters here is not the ECO's LO error. That is small: M2
# measured cfo_hz near -412 Hz on LTE at 1852.5 MHz, 0.2 ppm. It is the
# **channel raster**. TS 25.101 §5.4.2 puts every UTRA carrier on an exact
# 200 kHz multiple, but docs/CHANNEL_CATALOGUE.md's centres are read visually
# off a spectrum application sweep and are not raster-snapped -- three of the five
# hspa_wcdma rows are off-raster by 25 or 50 kHz
# (cellscan/model/arfcn.py::nearest_uarfcn). Tuning there puts the carrier
# that far from DC, and a 256-chip coherent correlation spans 66.67 us, so
# the response is sinc(df * T):
#
#     df =  2 kHz (half a grid step) ->  -0.3 dB
#     df =  4 kHz                    ->  -1.0 dB
#     df = 25 kHz (half a raster step / 2) -> -15.6 dB
#     df = 50 kHz (half a raster step)     -> -21.7 dB
#
# The old +/-10 kHz grid could not reach either failure and its own endpoints
# already cost -7.7 dB. +/-60 kHz covers a full half-raster-step miss with
# margin; a 2 kHz step leaves at most 1 kHz residual, -0.06 dB.
#
# This stays in the tool permanently rather than being replaced by "capture
# on the raster". Catalogue centres will keep being approximate, a real cell
# has its own LO error on top, and a search that can be pointed at a negative
# result and shown to have covered the offset is worth more than one that
# cannot.
_CFO_SEARCH_LO_HZ = -60_000.0
_CFO_SEARCH_HI_HZ = 60_000.0
_CFO_SEARCH_STEP_HZ = 2_000.0
_CFO_SEARCH_HZ = np.arange(
    _CFO_SEARCH_LO_HZ, _CFO_SEARCH_HI_HZ + 1.0, _CFO_SEARCH_STEP_HZ
)

# docs/ROADMAP.md M12 Gate A: "at least 10 dB above the correlation floor".
GATE_SNR_DB = 10.0
# One full radio frame of consecutive slots. Below this it is a burst, not
# a carrier.
GATE_MIN_CONSECUTIVE_SLOTS = SLOTS_PER_FRAME
# How far the PSC must beat the best random 256-chip sequence. Measured on
# this session's live captures: both negative controls came in at +0.09 and
# -0.04 dB (i.e. the PSC is worth nothing there, which is correct), while
# synthetic UMTS gave +12.05 dB and the two band 8 carriers +9.07 and
# +9.15 dB. 6.0 sits far above the controls and comfortably below every
# real detection observed.
GATE_PSC_SPECIFICITY_DB = 6.0


@dataclass(frozen=True)
class PeakSpacing:
    """Diagnostic peak-to-peak spacing, measured without assuming 2560."""

    median_chips: float | None
    iqr_chips: float | None
    n_peaks: int
    fraction_at_2560: float


@dataclass(frozen=True)
class SpikeResult:
    """Everything Gate A is judged on, plus the diagnostics that show why.

    Serialized to JSON so two independent captures can be diffed against
    each other -- reproducibility across captures is half the gate.
    """

    n_samples: int
    sample_rate_hz: float
    samples_per_chip: int
    n_slots_analysed: int

    best_cfo_hz: float
    """Winning CFO hypothesis, in hertz, over the grid below."""
    cfo_search_lo_hz: float
    cfo_search_hi_hz: float
    cfo_search_step_hz: float
    psc_fold_snr_at_zero_cfo_db: float
    """Fold SNR with no CFO correction -- what Stage A would have measured."""
    cfo_gain_db: float
    """best_cfo_hz's fold SNR minus psc_fold_snr_at_zero_cfo_db."""
    best_surrogate_cfo_hz: float
    """The CFO the strongest surrogate won at. Diagnostic: a surrogate that
    wins at the same offset as the PSC is tracking a real carrier's energy,
    not the sequence."""

    peak_offset_chips: float
    peak_to_floor_db: float

    measured_period_chips: int
    measured_period_snr_db: float
    period_margin_db: float
    period_matches_slot: bool

    psc_fold_snr_db: float
    best_surrogate_snr_db: float
    psc_specificity_db: float

    median_peak_spacing_chips: float | None
    peak_spacing_iqr_chips: float | None
    n_peaks_found: int
    fraction_spacings_at_2560: float

    longest_consecutive_slot_run: int
    slots_with_peak: int

    detected: bool
    reason: str


def samples_per_chip(sample_rate_hz: float) -> int:
    """Integer samples per chip, or a hard error.

    Both usable ECO rates are exact multiples of 3.84 Mcps (7.68 -> 2,
    3.84 -> 1), so a non-integer here means the capture is at a rate this
    spike was never meant to read. Quietly resampling would be exactly the
    "smooth over uncertainty" this milestone forbids.
    """
    ratio = sample_rate_hz / CHIP_RATE_CPS
    nearest = int(round(ratio))
    if nearest < 1 or abs(ratio - nearest) > 1e-9:
        raise ValueError(
            f"sample rate {sample_rate_hz} Hz is not an integer multiple of the "
            f"{CHIP_RATE_CPS} cps chip rate (ratio {ratio}); decimate first "
            f"with tools/resample_capture.py rather than resampling in here"
        )
    return nearest


def prepare_signal(samples: np.ndarray) -> np.ndarray:
    """Mean-removed, complex64 signal, ready to correlate.

    The mean is removed because the PSC's chips sum to 16, not zero, so a DC
    offset or a centre-frequency spur leaks straight through the correlator
    as a constant pedestal that would inflate every peak equally.

    Done once per capture rather than once per CFO hypothesis: with 61
    hypotheses and 8 surrogates the inner loop runs 549 times, and none of
    them changes the signal.
    """
    return (samples - samples.mean()).astype(np.complex64)


def _matched_kernel(reference: np.ndarray, cfo_hz: float, fs: float) -> np.ndarray:
    """The conj-reversed, CFO-rotated matched filter `correlate()` convolves
    `x` against. Factored out of `correlate()` so the shared-FFT batch path
    below (`_correlate_batch`) builds the exact same kernel it would.

    The CFO hypothesis is applied by rotating the **reference**, not the
    signal. That is not an approximation, it is the same quantity:

        y[n] = sum_k x[n+k] . conj(r[k]) . e^(-j.2.pi.f.(n+k)/fs)
             = e^(-j.2.pi.f.n/fs) . sum_k x[n+k] . conj(r[k].e^(+j.2.pi.f.k/fs))

    so rotating r by +f gives an output differing from rotating x by -f only
    by a per-sample phase ramp, and `correlate()` returns a magnitude. It is
    much cheaper -- the reference is 512 samples, the signal is 1.5 million.
    """
    if cfo_hz:
        k = np.arange(reference.size, dtype=np.float64)
        reference = reference * np.exp(2j * np.pi * cfo_hz * k / fs)
    return np.conj(reference)[::-1].astype(np.complex64)  # correlation = convolution


def correlate(x: np.ndarray, reference: np.ndarray, cfo_hz: float, fs: float) -> np.ndarray:
    """|correlation| of prepared signal `x` against `reference`, one output per sample.

    Single-hypothesis path, kept exactly as it has always behaved (plain
    `fftconvolve`, one FFT of `x` per call) because it is the one every
    existing test calls directly. `search_cfo` and `best_surrogate` no
    longer call this in their hot loop -- see `_correlate_batch` -- but
    every value it returns is unchanged.
    """
    matched = _matched_kernel(reference, cfo_hz, fs)
    return np.abs(fftconvolve(x, matched, mode="valid"))


def correlate_psc(samples: np.ndarray, sps: int, cfo_hz: float, fs: float) -> np.ndarray:
    """|correlation| of raw `samples` against the PSC. Convenience wrapper."""
    return correlate(prepare_signal(samples), psc_samples(sps), cfo_hz, fs)


# Per-process ceiling on `_KernelFftCache`. Not a spec value: sized to hold
# Stage C's whole 45-kernel set (5 CFOs x PSC + 8 surrogates at
# WCDMA_SUBBAND_RATE_HZ over WCDMA_WINDOW_S, 0.644 GiB measured 2026-09-22)
# with headroom, so Stage C's per-candidate speed-up is untouched, while the
# 61-point default grid's 6.6 GiB can no longer be retained per process.
_KERNEL_FFT_CACHE_MAX_BYTES = 1 << 30


class _KernelFftCache:
    """Process-lifetime cache of conj(FFT) reference kernels.

    docs/SURVEY.md §4.9: the WCDMA classifier was measured at 36x the GSM
    classifier's per-test cost and 2.3x the NR one, because every one of a
    candidate's 45 (CFO, sequence) hypotheses ran its own independent
    `fftconvolve`, which FFTs the ~768 000-sample analysis window from
    scratch every time. That FFT is the dominant cost and it does not
    depend on the window's *content* -- only `x` does. What is cacheable is
    the *other* side of the multiply: the PSC and all eight surrogates are
    fixed content (`sync_codes.psc_samples` and `surrogate_references`'s
    fixed `_SURROGATE_SEED`), and Stage C's CFO grid and subband rate are
    fixed constants too (`cellscan/survey/classify.py`'s
    `WCDMA_CFO_GRID_HZ`, `WCDMA_SUBBAND_RATE_HZ`), so the 45 kernels this
    keys on are identical across every candidate in a sweep -- 284 WCDMA
    tests in the M15SC session -- and only ever need building once.

    Keyed on content (`reference.tobytes()`), not identity, because
    `psc_samples()` and `surrogate_references()` allocate a fresh array
    each call even though the values never change for a fixed `sps`.

    **Bounded by bytes** (`max_bytes`, docs/MEMORY_INVESTIGATION_20260922.md).
    Each entry is a full `fshape`-point spectrum, not a kernel-length one,
    so the cache is only cheap for Stage C's 5-point grid: 45 entries,
    0.644 GiB measured. The default 61-point grid that `analyse()` runs with
    no `cfo_grid` -- `WcdmaPlugin.decode` and `cellscan/survey/wcdma_confirm.py`
    -- makes 549 entries, 6.6 GiB measured, and before this bound every process
    that ever ran one kept all of it for life: every Stage C classify worker
    that confirmed a WCDMA candidate and every Stage E decode worker. That is
    what exhausted host memory in one live sweep (D50). Entries are admitted
    until the budget is reached and never evicted -- LRU would thrash on the
    cyclic 549-entry pattern and keep nothing useful. A kernel that does not
    fit is computed exactly as it would be on a miss and returned uncached,
    so every result is bit-identical with or without the bound.
    """

    def __init__(self, max_bytes: int = _KERNEL_FFT_CACHE_MAX_BYTES) -> None:
        self._cache: dict[tuple[int, float, float, bytes], np.ndarray] = {}
        self.max_bytes = int(max_bytes)
        self.nbytes = 0

    def get(
        self, reference: np.ndarray, cfo_hz: float, fs: float, fshape: int
    ) -> np.ndarray:
        key = (fshape, float(fs), float(cfo_hz), reference.tobytes())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        kernel = _matched_kernel(reference, cfo_hz, fs)
        spectrum = sp_fft.fft(kernel, n=fshape)
        if self.nbytes + spectrum.nbytes <= self.max_bytes:
            self._cache[key] = spectrum
            self.nbytes += spectrum.nbytes
        return spectrum


_KERNEL_FFT_CACHE = _KernelFftCache()


def _correlate_batch(
    x: np.ndarray,
    reference: np.ndarray,
    cfo_grid: np.ndarray,
    fs: float,
    signal_spectrum: np.ndarray,
    fshape: int,
    full_len: int,
    len_matched: int,
) -> list[np.ndarray]:
    """|correlation| of `x` against `reference`, once per CFO in `cfo_grid`.

    Produces exactly what `[correlate(x, reference, cfo, fs) for cfo in
    cfo_grid]` would (see `test_correlate_batch_matches_correlate_exactly`),
    by replaying `scipy.signal.fftconvolve`'s own complex-input algorithm
    (`fft -> multiply -> ifft -> slice to 'valid'`, confirmed against
    `scipy.signal._signaltools._freq_domain_conv`/`_apply_conv_mode`) with
    `signal_spectrum = FFT(x)` computed once by the caller and shared across
    every hypothesis, and the reference side drawn from `_KERNEL_FFT_CACHE`
    instead of being refit every call.
    """
    valid_start = len_matched - 1
    valid_len = x.size - len_matched + 1
    out = []
    for cfo in cfo_grid:
        kernel_spectrum = _KERNEL_FFT_CACHE.get(reference, float(cfo), fs, fshape)
        full = sp_fft.ifft(signal_spectrum * kernel_spectrum, n=fshape)[:full_len]
        out.append(np.abs(full[valid_start : valid_start + valid_len]))
    return out


def search_cfo(
    x: np.ndarray,
    reference: np.ndarray,
    sps: int,
    fs: float,
    cfo_grid: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """Best (cfo_hz, folded peak-to-floor dB, correlation) over the CFO grid.

    Identical for the PSC and for every surrogate. That symmetry is
    load-bearing: the specificity margin is a difference of two maxima, and
    if only one side were allowed to maximise over 61 hypotheses the margin
    would be inflated by the search itself rather than by the sequence. With
    the old 9-point grid the bias was small enough to ignore; at 61 points it
    is not, and the honest fix is to give both sides the same grid rather
    than to argue about the size of the bias.

    `x` is FFT'd once here and shared across the whole grid (`_correlate_batch`,
    docs/SURVEY.md M16 task 6) rather than once per CFO hypothesis.
    """
    grid = _CFO_SEARCH_HZ if cfo_grid is None else cfo_grid
    slot_samples = CHIPS_PER_SLOT * sps
    len_matched = reference.size
    full_len = x.size + len_matched - 1
    fshape = sp_fft.next_fast_len(full_len, False)
    signal_spectrum = sp_fft.fft(x, n=fshape)
    corrs = _correlate_batch(
        x, reference, grid, fs, signal_spectrum, fshape, full_len, len_matched
    )
    best: tuple[float, float, np.ndarray] | None = None
    for cfo, corr in zip(grid, corrs):
        snr = fold_snr_at_period(corr, slot_samples)
        if best is None or snr > best[1]:
            best = (float(cfo), snr, corr)
    assert best is not None
    return best


def fold_slots(corr: np.ndarray, sps: int) -> tuple[np.ndarray, int]:
    """Sum |corr| into one slot's worth of bins. Returns (profile, n_slots).

    This is where the 2560-chip hypothesis enters, and it is why the folded
    SNR cannot stand alone as evidence -- `measure_period` tests the same
    hypothesis without assuming it.
    """
    slot_len = CHIPS_PER_SLOT * sps
    n_slots = corr.size // slot_len
    if n_slots < 1:
        raise ValueError(
            f"capture yields {corr.size} correlator outputs, "
            f"less than one {slot_len}-sample slot"
        )
    return corr[: n_slots * slot_len].reshape(n_slots, slot_len).sum(axis=0), n_slots


def peak_to_floor_db(profile: np.ndarray, sps: int) -> tuple[int, float]:
    """(peak index, peak-to-floor in dB), floor excluding the sidelobe skirt."""
    peak_idx = int(np.argmax(profile))
    guard = _FLOOR_GUARD_CHIPS * sps
    mask = np.ones(profile.size, dtype=bool)
    mask[(np.arange(-guard, guard + 1) + peak_idx) % profile.size] = False
    if not mask.any():
        raise ValueError("guard band covers the whole slot; slot length too short")
    floor = float(np.median(profile[mask]))
    if floor <= 0.0:
        return peak_idx, float("inf")
    return peak_idx, float(20.0 * np.log10(profile[peak_idx] / floor))


def fold_snr_at_period(corr: np.ndarray, period_samples: int) -> float:
    """Peak-to-floor in dB of `corr` folded at an arbitrary period."""
    n_folds = corr.size // period_samples
    if n_folds < 2:
        return float("-inf")
    profile = corr[: n_folds * period_samples].reshape(n_folds, period_samples).sum(axis=0)
    try:
        _, snr = peak_to_floor_db(profile, 1)  # guard is in samples here
    except ValueError:
        return float("-inf")
    return snr


def measure_period(corr: np.ndarray, sps: int) -> tuple[int, float, float]:
    """Measure the peak train's period by folding at every candidate period.

    Returns (winning period in chips, its peak-to-floor dB, margin in dB
    over the best *wrong* period). Nothing here knows that 2560 is the
    answer -- it is one of 2801 candidates, and the caller compares.

    Folding at the wrong period spreads a periodic peak train across many
    bins and destroys the peak, which is what makes this robust against a
    co-channel signal with energy at a harmonic of the slot rate. It is
    also cheap: the correlation is computed once and each fold is a reshape
    and a sum.

    The "best wrong period" excludes a few chips either side of 2560 (the
    same peak, one bin over) and of 1280 (the half-slot alias: folding at
    half the true period still stacks every second peak at one offset, so
    it is a genuine alias rather than an independent competitor). 3840 is
    deliberately *not* excluded -- on the negative controls it is the
    winner, being LTE's 1 ms subframe, and hiding it would be hiding
    exactly the competitor that matters.
    """
    periods = np.arange(_PERIOD_SWEEP_LO_CHIPS, _PERIOD_SWEEP_HI_CHIPS + 1)
    snrs = np.array([fold_snr_at_period(corr, int(p) * sps) for p in periods])

    winner = int(periods[int(np.argmax(snrs))])
    winner_snr = float(snrs.max())

    aliased = np.zeros(periods.size, dtype=bool)
    for alias in (CHIPS_PER_SLOT, CHIPS_PER_SLOT // 2):
        aliased |= np.abs(periods - alias) <= _PERIOD_ALIAS_GUARD_CHIPS
    best_wrong = float(snrs[~aliased].max()) if (~aliased).any() else float("-inf")

    at_slot = float(snrs[periods == CHIPS_PER_SLOT][0])
    return winner, winner_snr, at_slot - best_wrong


def surrogate_references(sps: int, n_surrogates: int) -> list[np.ndarray]:
    """Random 256-chip QPSK-alphabet sequences, at `sps` samples per chip.

    Fixed seed, so a rerun on the same file gives the same number --
    reproducibility across two captures is the gate, and a detector whose own
    output wandered would make that impossible to judge.
    """
    rng = np.random.default_rng(_SURROGATE_SEED)
    references = []
    for _ in range(n_surrogates):
        chips = (rng.integers(0, 2, PSC_LENGTH_CHIPS) * 2 - 1) + 1j * (
            rng.integers(0, 2, PSC_LENGTH_CHIPS) * 2 - 1
        )
        references.append(np.repeat(chips, sps).astype(np.complex64))
    return references


def best_surrogate(
    x: np.ndarray,
    sps: int,
    fs: float,
    n_surrogates: int,
    cfo_grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """(best surrogate fold SNR, the CFO it won at), over the same CFO grid.

    The surrogates are run through the identical pipeline as the PSC --
    same sequence length, sample rate, CFO grid, folding and floor
    estimation -- and change only *which* sequence is being matched. If the
    peak survives that change it was never a PSC detection.

    Giving them the full CFO search matters more than it looks. The reported
    specificity is (best PSC over the grid) - (best surrogate over the grid);
    searching only one side would let the width of the search show up as
    sequence specificity. It also makes the surrogate a slightly *harder*
    competitor than in Stage A, so a margin measured here is not inflated
    relative to that one.

    `x` is FFT'd once for the whole (surrogate, CFO) sweep -- 8 x
    `len(cfo_grid)` hypotheses -- and shared across it, the same construction
    `search_cfo` uses for the PSC (docs/SURVEY.md M16 task 6).
    """
    grid = _CFO_SEARCH_HZ if cfo_grid is None else np.asarray(cfo_grid, dtype=float)
    slot_samples = CHIPS_PER_SLOT * sps
    references = surrogate_references(sps, n_surrogates)
    len_matched = references[0].size
    full_len = x.size + len_matched - 1
    fshape = sp_fft.next_fast_len(full_len, False)
    signal_spectrum = sp_fft.fft(x, n=fshape)

    best_snr = float("-inf")
    best_cfo = 0.0
    for reference in references:
        corrs = _correlate_batch(
            x, reference, grid, fs, signal_spectrum, fshape, full_len, len_matched
        )
        for cfo, corr in zip(grid, corrs):
            snr = fold_snr_at_period(corr, slot_samples)
            if snr > best_snr:
                best_snr, best_cfo = snr, float(cfo)
    return best_snr, best_cfo


def measure_peak_spacing(corr: np.ndarray, sps: int) -> PeakSpacing:
    """Diagnostic: median spacing between individually detected peaks.

    Peaks are selected greedily, strongest first, with a minimum separation
    of one PSC length. That is not a tuning knob -- the PSC's aperiodic
    autocorrelation is non-zero only within +/-255 chips of an arrival, so
    two maxima closer than 256 chips are one arrival's sidelobe skirt, not
    two arrivals. Without it, a strong carrier's own skirt is counted as
    extra peaks; that was observed on synthetic signal before it was fixed.
    """
    floor = float(np.median(corr))
    if floor <= 0.0:
        return PeakSpacing(None, None, 0, 0.0)
    candidates = np.flatnonzero(corr > floor * _PERIODICITY_PEAK_FACTOR)
    if candidates.size == 0:
        return PeakSpacing(None, None, 0, 0.0)

    order = candidates[np.argsort(corr[candidates])[::-1]][:_MAX_PEAK_CANDIDATES]
    min_sep = PSC_LENGTH_CHIPS * sps
    accepted: list[int] = []
    for pos in order.tolist():
        if all(abs(pos - a) >= min_sep for a in accepted):
            accepted.append(pos)
    if len(accepted) < 2:
        return PeakSpacing(None, None, len(accepted), 0.0)

    positions = np.sort(np.asarray(accepted, dtype=np.int64))
    spacings = np.diff(positions.astype(np.float64)) / sps
    at_2560 = float(np.mean(np.abs(spacings - CHIPS_PER_SLOT) <= _SPACING_TOL_CHIPS))
    q75, q25 = np.percentile(spacings, [75, 25])
    return PeakSpacing(float(np.median(spacings)), float(q75 - q25), len(positions), at_2560)


def count_consecutive_slots(corr: np.ndarray, sps: int, peak_idx: int) -> tuple[int, int]:
    """(longest consecutive run, total slots) showing a peak at `peak_idx`."""
    slot_len = CHIPS_PER_SLOT * sps
    n_slots = corr.size // slot_len
    slots = corr[: n_slots * slot_len].reshape(n_slots, slot_len)
    hit = slots[:, peak_idx] > np.median(slots, axis=1) * _PER_SLOT_PEAK_FACTOR

    longest = run = 0
    for h in hit.tolist():
        run = run + 1 if h else 0
        longest = max(longest, run)
    return longest, int(hit.sum())


def analyse_cfo_and_profile(
    samples: np.ndarray,
    sample_rate_hz: float,
    cfo_grid: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Stage A's minimal mode: only the best CFO and the slot profile.

    Returns ``(best_cfo_hz, slot_profile)``, bit-identical to what
    `analyse` returns for the same input (its ``result.best_cfo_hz`` and its
    profile): the same `prepare_signal`, the same `search_cfo` over the same
    grid, the same `fold_slots`. It does **not** run the surrogate sweep, the
    at-zero-CFO correlation, the period sweep, the peak-spacing diagnostic or
    the gate arithmetic, so it has no verdict and no `SpikeResult`.

    It exists for `WcdmaPlugin.decode` and `cellscan/survey/wcdma_confirm.py`,
    which read nothing else from Stage A (M34, docs/ARCHITECTURE.md D79).
    Anything that wants a verdict or a diagnostic calls `analyse`.
    """
    sps = samples_per_chip(sample_rate_hz)
    x = prepare_signal(samples)
    cfo, _psc_snr, corr = search_cfo(x, psc_samples(sps), sps, sample_rate_hz, cfo_grid)
    profile, _n_slots = fold_slots(corr, sps)
    return cfo, profile


def analyse(
    samples: np.ndarray,
    sample_rate_hz: float,
    cfo_grid: np.ndarray | None = None,
    *,
    diagnostics: bool = True,
) -> tuple[SpikeResult, np.ndarray]:
    """Run the detector over the CFO grid. Returns the result and slot profile.

    ``diagnostics=False`` (M34, docs/ARCHITECTURE.md D79) skips the two
    measurements no gate reads and returns them as *not measured*:
    ``psc_fold_snr_at_zero_cfo_db`` and ``cfo_gain_db`` as NaN, and the
    peak-spacing fields as ``None`` / ``0`` / ``0.0``. Every other field,
    including ``detected`` and ``reason``, is bit-identical to the default.
    Only `cellscan/survey/classify.py::classify_wcdma` asks for it, and it
    reads none of the four. The default is the full analysis.

    ``cfo_grid`` overrides the module-level grid. It exists for the unit
    tests: the default grid is 61 hypotheses and every one of them is also
    run for each of the 8 surrogates, so a full analysis is ~550 correlations
    and takes tens of seconds. Tests that are not *about* frequency offset
    pass a short grid; the ones that are use the default. Nothing in the
    command-line path passes it.
    """
    sps = samples_per_chip(sample_rate_hz)
    x = prepare_signal(samples)
    grid = _CFO_SEARCH_HZ if cfo_grid is None else np.asarray(cfo_grid, dtype=float)

    # The CFO grid is searched with exactly the criterion the specificity
    # margin is measured with (fold_snr_at_period at the slot period), so the
    # PSC and the surrogates are selected on like for like.
    cfo, psc_snr, corr = search_cfo(x, psc_samples(sps), sps, sample_rate_hz, cfo_grid)
    profile, n_slots = fold_slots(corr, sps)
    peak_idx, snr = peak_to_floor_db(profile, sps)

    # How much the search was worth: peak-to-floor at the winning offset minus
    # peak-to-floor at nominal centre. A large positive number means the
    # capture was tuned off the carrier -- which for a WCDMA catalogue centre
    # usually means off the 200 kHz UARFCN raster (TS 25.101 §5.4.2).
    if diagnostics:
        at_zero = fold_snr_at_period(
            correlate(x, psc_samples(sps), 0.0, sample_rate_hz), CHIPS_PER_SLOT * sps
        )
        cfo_gain = psc_snr - at_zero
    else:
        at_zero = cfo_gain = float("nan")

    period, period_snr, period_margin = measure_period(corr, sps)
    surrogate_snr, surrogate_cfo = best_surrogate(
        x, sps, sample_rate_hz, _N_SURROGATES, cfo_grid
    )
    specificity = psc_snr - surrogate_snr
    spacing = (
        measure_peak_spacing(corr, sps) if diagnostics
        else PeakSpacing(median_chips=None, iqr_chips=None, n_peaks=0, fraction_at_2560=0.0)
    )
    longest_run, slots_with_peak = count_consecutive_slots(corr, sps, peak_idx)

    period_matches = period == CHIPS_PER_SLOT

    reasons: list[str] = []
    if snr < GATE_SNR_DB:
        reasons.append(f"peak-to-floor {snr:.1f} dB < {GATE_SNR_DB} dB")
    if not period_matches:
        reasons.append(
            f"fold sweep selects {period} chips, not {CHIPS_PER_SLOT}"
        )
    if specificity < GATE_PSC_SPECIFICITY_DB:
        reasons.append(
            f"PSC beats random sequences by only {specificity:.1f} dB "
            f"< {GATE_PSC_SPECIFICITY_DB} dB -- not PSC-specific"
        )
    if longest_run < GATE_MIN_CONSECUTIVE_SLOTS:
        reasons.append(
            f"longest consecutive slot run {longest_run} < {GATE_MIN_CONSECUTIVE_SLOTS}"
        )

    result = SpikeResult(
        n_samples=int(samples.size),
        sample_rate_hz=float(sample_rate_hz),
        samples_per_chip=sps,
        n_slots_analysed=int(n_slots),
        best_cfo_hz=cfo,
        cfo_search_lo_hz=float(grid[0]),
        cfo_search_hi_hz=float(grid[-1]),
        cfo_search_step_hz=(
            float(grid[1] - grid[0]) if grid.size > 1 else 0.0
        ),
        psc_fold_snr_at_zero_cfo_db=at_zero,
        cfo_gain_db=cfo_gain,
        best_surrogate_cfo_hz=surrogate_cfo,
        peak_offset_chips=peak_idx / sps,
        peak_to_floor_db=snr,
        measured_period_chips=period,
        measured_period_snr_db=period_snr,
        period_margin_db=period_margin,
        period_matches_slot=bool(period_matches),
        psc_fold_snr_db=psc_snr,
        best_surrogate_snr_db=surrogate_snr,
        psc_specificity_db=specificity,
        median_peak_spacing_chips=spacing.median_chips,
        peak_spacing_iqr_chips=spacing.iqr_chips,
        n_peaks_found=spacing.n_peaks,
        fraction_spacings_at_2560=spacing.fraction_at_2560,
        longest_consecutive_slot_run=longest_run,
        slots_with_peak=slots_with_peak,
        detected=not reasons,
        reason="slot-periodic PSC peak train" if not reasons else "; ".join(reasons),
    )
    return result, profile


def load_samples(meta_path: Path, n_frames: int) -> tuple[np.ndarray, float]:
    """Read a bounded window of IQ, enforcing CLAUDE.md rule 3's capture gate.

    The explicit checks repeat what `ota_runner` already applies, because
    this tool can be pointed at any file on disk, including one that never
    went through the wrapper.
    """
    result = read_capture_result(meta_path)
    if not result.rate_verified:
        raise SystemExit(f"{meta_path}: ota:actual_rate_verified is false -- rejected")
    if not result.quality_passed:
        raise SystemExit(f"{meta_path}: ota:quality_passed is false -- rejected")
    if result.dropped_sample_count:
        raise SystemExit(
            f"{meta_path}: ota:dropped_sample_count is "
            f"{result.dropped_sample_count} -- rejected"
        )
    if result.stream_unstable:
        raise SystemExit(f"{meta_path}: ota:stream_unstable is true -- rejected")

    fs = result.actual_rate_hz
    sps = samples_per_chip(fs)
    want = n_frames * SLOTS_PER_FRAME * CHIPS_PER_SLOT * sps
    samples = np.fromfile(result.data_path, dtype=np.complex64, count=want)
    if samples.size < CHIPS_PER_SLOT * sps:
        raise SystemExit(f"{meta_path}: only {samples.size} samples, under one slot")
    return samples, fs


def describe_raster(meta_path: Path) -> str:
    """One line on where this capture's centre sits relative to the UARFCN raster.

    Printed on every run because M12 Stage A spent two rounds on three
    frequencies that were never legal UMTS channel centres, and nothing in the
    tool's output said so. A capture 50 kHz off the raster is not a marginal
    detection, it is a detection thrown away
    (cellscan/model/arfcn.py::UarfcnMatch.coherent_loss_db).

    Never fatal: the tool must stay able to analyse a capture at an off-raster
    or out-of-band centre, since demonstrating that such a capture fails is
    itself a measurement.
    """
    try:
        centre_hz = read_capture_result(meta_path).actual_centre_hz
    except Exception as exc:  # pragma: no cover - diagnostics must not fail a run
        return f"unavailable ({exc})"
    try:
        match = nearest_uarfcn(centre_hz)
    except ArfcnError as exc:
        return f"{centre_hz/1e6:.3f} MHz -- not in a transcribed UTRA DL band ({exc})"
    if match.on_raster:
        return (
            f"{centre_hz/1e6:.3f} MHz = UARFCN {match.uarfcn} (band {match.band}), "
            f"ON the {int(UARFCN_STEP_HZ/1000)} kHz raster"
        )
    return (
        f"{centre_hz/1e6:.3f} MHz is {match.offset_hz/1e3:+.1f} kHz OFF the "
        f"{int(UARFCN_STEP_HZ/1000)} kHz raster; nearest is UARFCN {match.uarfcn} "
        f"at {match.freq_hz/1e6:.3f} MHz (band {match.band}). Uncorrected that "
        f"costs {match.coherent_loss_db():.1f} dB of coherent gain -- the CFO "
        f"search below is what recovers it"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_path", type=Path)
    parser.add_argument(
        "--frames", type=int, default=20,
        help="radio frames (10 ms each) to analyse; default 20 = 300 slots",
    )
    parser.add_argument("--save-profile", type=Path, help="write the folded slot profile as .npy")
    parser.add_argument("--json", action="store_true", help="emit the result as JSON only")
    args = parser.parse_args(argv)

    samples, fs = load_samples(args.meta_path, args.frames)
    raster = describe_raster(args.meta_path)
    result, profile = analyse(samples, fs)

    if args.save_profile:
        args.save_profile.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_profile, profile.astype(np.float32))

    if args.json:
        payload = asdict(result)
        payload["raster"] = raster
        print(json.dumps(payload, indent=2))
        return 0 if result.detected else 1

    print(f"file             : {args.meta_path.name}")
    print(f"centre / raster  : {raster}")
    print(f"sample rate      : {fs/1e6:.3f} MS/s ({result.samples_per_chip} samples/chip)")
    print(f"analysed         : {result.n_samples} samples, {result.n_slots_analysed} slots")
    print(
        f"best CFO         : {result.best_cfo_hz:+.0f} Hz "
        f"(grid {_CFO_SEARCH_LO_HZ:+.0f}..{_CFO_SEARCH_HI_HZ:+.0f} Hz "
        f"step {_CFO_SEARCH_STEP_HZ:.0f}); worth {result.cfo_gain_db:+.2f} dB "
        f"over no correction ({result.psc_fold_snr_at_zero_cfo_db:.2f} dB)"
    )
    print()
    print(f"peak-to-floor    : {result.peak_to_floor_db:6.2f} dB   (gate >= {GATE_SNR_DB})")
    print(f"peak offset      : {result.peak_offset_chips:.1f} chips into the slot")
    print(
        f"fold sweep wins  : {result.measured_period_chips} chips "
        f"({result.measured_period_snr_db:.2f} dB), out of "
        f"{_PERIOD_SWEEP_LO_CHIPS}-{_PERIOD_SWEEP_HI_CHIPS} -> "
        f"{'MATCH' if result.period_matches_slot else 'NO MATCH'} vs {CHIPS_PER_SLOT}"
    )
    print(
        f"  margin over    : best non-alias period, {result.period_margin_db:+.2f} dB"
    )
    print(
        f"PSC specificity  : {result.psc_specificity_db:+6.2f} dB   "
        f"(PSC {result.psc_fold_snr_db:.2f} dB at {result.best_cfo_hz:+.0f} Hz "
        f"vs best of {_N_SURROGATES} random {result.best_surrogate_snr_db:.2f} dB "
        f"at {result.best_surrogate_cfo_hz:+.0f} Hz; gate >= {GATE_PSC_SPECIFICITY_DB})"
    )
    spacing = result.median_peak_spacing_chips
    print(
        "median peak gap  : "
        + (
            f"{spacing:.1f} chips (IQR {result.peak_spacing_iqr_chips:.1f}) over "
            f"{result.n_peaks_found} peaks, {result.fraction_spacings_at_2560:.0%} exactly 2560"
            if spacing is not None
            else "no peaks above threshold"
        )
    )
    print(
        f"consecutive slots: {result.longest_consecutive_slot_run} "
        f"(gate >= {GATE_MIN_CONSECUTIVE_SLOTS}); {result.slots_with_peak} slots total"
    )
    print()
    print(f"VERDICT          : {'DETECTED' if result.detected else 'no detection'}")
    print(f"                   {result.reason}")
    return 0 if result.detected else 1


if __name__ == "__main__":
    sys.exit(main())
