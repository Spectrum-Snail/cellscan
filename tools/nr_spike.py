# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage A — NR SSB existence test by PSS correlation.

The NR analogue of `tools/wcdma_spike.py`. It answers one question and no
others: **is there an SS/PBCH block on any GSCN candidate the hardware can
reach?** It does not decode anything, it does not identify a cell, and it is
not a plugin (docs/M11_NR5G_PLAN.md Stage A; CLAUDE.md §2).

Four things are in this tool from its first commit, each because M12 paid for
learning that they were not optional:

* **A coarse CFO search across at least +/-20 kHz.** M12 Stage A shipped with
  a +/-10 kHz grid sized against the receiver's LO error, which is small; the
  thing that actually matters is raster and convention error, which is not.
  That omission cost an entire extra stage (docs/WCDMA_DECODER.md §3). Here
  the known convention ambiguity alone -- whether SS_REF is subcarrier 119.5
  or 120 of the SSB -- is worth up to 15 kHz, and at 15 kHz SCS a 15 kHz
  error puts a coherent single-symbol matched filter in an exact null.
* **A surrogate-sequence test as the primary measurement.** A peak-to-floor
  number on its own says only "something periodic and sharp is here". The
  measurement that says "and it is *this sequence*" is the margin over
  shuffled sequences of the same length and the same +/-1 balance, searched
  over the same CFO grid so the comparison is fair. This is the number Gate A
  turns on.
* **Both SSB subcarrier spacings and their candidate-position patterns**
  (TS 38.211 Table 7.4.3.1-1), because which one a local carrier uses is
  unknown.
* **A synthetic-SSB injection mode.** Without it a null result is
  uninterpretable: "found nothing" and "cannot find anything" look identical.
  Gate A(b) requires this, and it is run as part of the standard sweep, not
  as a separate favour.

How the search is made cheap enough to run over the whole raster
---------------------------------------------------------------
1664 GSCN points x 2 SCS x 3 N_ID2 x 9 surrogates x a CFO grid is a lot of
correlations, but almost all of the work is shared. One FFT is taken of the
whole analysis window at the capture rate. Every hypothesis is then a
*contiguous slice* of that one spectrum:

* mixing the SSB down to baseband is choosing where the slice starts;
* a CFO hypothesis is shifting the slice by a few bins -- free;
* band-limiting to the PSS's own 128 subcarriers and discarding the rest is
  what the slice *is*, and it is matched-filter optimal, since the discarded
  bins carry no PSS energy;
* correlating is one multiply by a pre-computed reference spectrum and one
  inverse FFT.

The inverse FFT is the only per-hypothesis cost, and they are batched.

Nothing here is tuned against live data: the tool was written and its
thresholds fixed before any capture was looked at, which is the whole reason
`tools/nr_sweep_capture.py` ran first.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import multiprocessing
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cellscan.capture.sigmf import read_capture_result, read_receiver_mode
from cellscan.decoders.nr.sync_signals import (
    pss_sequence,
    pss_subcarrier_offsets_from_ssb_centre,
    ssb_candidate_first_symbols,
)
from cellscan.model.arfcn import enumerate_gscn
from cellscan.model.nr_constants import (
    NR_DL_BANDS,
    N_ID_2_VALUES,
    PSS_LENGTH,
    SSB_DEFAULT_PERIODICITY_MS,
    SSB_PERIODICITIES_MS,
)

logger = logging.getLogger("nr_spike")

# ---------------------------------------------------------------------------
# Detector parameters. Every one of these was fixed before any live capture
# was analysed; see the module docstring.
# ---------------------------------------------------------------------------

# TS 38.211 §7.4.3.1: the SSB is 240 subcarriers, but the PSS is 127 of them.
# The matched filter is built on a 128-subcarrier grid -- the smallest power
# of two that holds the PSS -- and everything outside it is discarded.
PSS_GRID_SUBCARRIERS = 128

# Two samples per PSS resolution cell. At one sample per cell the correlation
# is critically sampled and a peak falling between samples loses up to 3.9 dB
# purely to straddle. Costs one doubling of the inverse-FFT length.
OVERSAMPLE = 2

# Analysis window. 100 ms is five SSB occasions at the 20 ms periodicity a UE
# assumes for initial search (TS 38.213 §4.1) and twenty at the 5 ms minimum.
ANALYSIS_WINDOW_S = 0.100

# CFO grid, in units of the SSB subcarrier spacing. Half-subcarrier steps out
# to +/-1.5 subcarriers: +/-22.5 kHz at 15 kHz SCS, +/-45 kHz at 30 kHz, both
# wider than the +/-20 kHz the stage requires. Half-subcarrier spacing bounds
# the worst-case straddle loss of the grid itself at 3.9 dB.
CFO_GRID_SUBCARRIERS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)

# Fine CFO grid, applied only to hypotheses that clear the gate on the coarse
# grid. The coarse grid's half-subcarrier spacing is enough to *find* a
# carrier but bounds the reported offset only to +/-3.75 kHz at 15 kHz SCS,
# which is not a useful number to hand to Stage B. 250 Hz steps over one
# coarse cell either side.
FINE_CFO_STEP_HZ = 250.0

# docs/WCDMA_DECODER.md §2.2 used eight random sequences; same here.
N_SURROGATES = 8
SURROGATE_SEED = 20260826  # fixed, so the whole sweep is reproducible

# Gate A thresholds, from docs/M11_NR5G_PLAN.md and M12's measured values
# (docs/WCDMA_DECODER.md §2.2). Fixed before any live data was seen.
PEAK_TO_FLOOR_GATE_DB = 10.0
SURROGATE_MARGIN_GATE_DB = 6.0


@dataclass
class Hypothesis:
    """One (GSCN, SCS) result: the best over N_ID^(2) and the CFO grid."""

    gscn: int
    ssb_freq_hz: float
    offset_hz: float
    scs_khz: int
    best_n_id_2: int
    best_cfo_hz: float
    peak_to_floor_db: float
    surrogate_best_db: float
    surrogate_margin_db: float
    peak_sample: int
    peak_time_s: float
    fold_period_ms: float
    detected: bool
    notes: str = ""


@dataclass
class CaptureAnalysis:
    capture_id: str
    meta_path: str
    centre_hz: float
    sample_rate_hz: float
    hypotheses: list[Hypothesis] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Reference construction
# ---------------------------------------------------------------------------


def pss_time_symbol(sequence: np.ndarray) -> np.ndarray:
    """One PSS OFDM symbol body, sampled at OVERSAMPLE x 128 x SCS.

    The 127 sequence values are placed on the subcarriers TS 38.211
    Table 7.4.3.1-1 assigns them, expressed as offsets from SS_REF (see
    `pss_subcarrier_offsets_from_ssb_centre`), and the symbol is the inverse
    DFT of that grid. Sample rate is implied by the SCS of the caller: the
    same array serves 15 kHz and 30 kHz, only the rate it is played at
    differs.
    """
    grid_len = PSS_GRID_SUBCARRIERS * OVERSAMPLE
    grid = np.zeros(grid_len, dtype=np.complex128)
    offsets = pss_subcarrier_offsets_from_ssb_centre().astype(int)
    grid[offsets % grid_len] = sequence
    return np.fft.ifft(grid) * grid_len


def surrogate_sequences(rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffles of a real PSS: same length, same +/-1 balance, wrong order.

    Shuffling rather than drawing fresh random signs matters. A PSS has 64
    values of one sign and 63 of the other; a freshly drawn random sequence
    would not, and would have a slightly different DC content, which is a
    difference the detector could pick up on for reasons that have nothing to
    do with the sequence. A permutation cannot differ in that way.
    """
    base = pss_sequence(0)
    return [rng.permutation(base) for _ in range(N_SURROGATES)]


# ---------------------------------------------------------------------------
# The correlator
# ---------------------------------------------------------------------------


class PssCorrelator:
    """Holds one FFT of one analysis window and correlates slices of it."""

    def __init__(self, iq: np.ndarray, sample_rate_hz: float) -> None:
        self.n = len(iq)
        self.sample_rate_hz = sample_rate_hz
        self.bin_hz = sample_rate_hz / self.n
        logger.debug("window %d samples, %.3f Hz/bin", self.n, self.bin_hz)
        self.spectrum = np.fft.fft(iq.astype(np.complex64))
        self._reference_cache: dict[tuple[int, int], np.ndarray] = {}
        self._subband_geometry: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _reference_bank(self, scs_hz: float, sequences: list[np.ndarray]) -> np.ndarray:
        """conj(FFT) of every reference, zero-padded to the correlation length."""
        m = self._correlation_length(scs_hz)
        bank = np.zeros((len(sequences), m), dtype=np.complex64)
        for i, seq in enumerate(sequences):
            h = pss_time_symbol(seq)
            padded = np.zeros(m, dtype=np.complex64)
            padded[: len(h)] = h
            bank[i] = np.conj(np.fft.fft(padded))
        return bank

    def _slice_length(self, scs_hz: float) -> int:
        length = PSS_GRID_SUBCARRIERS * scs_hz / self.bin_hz
        if abs(length - round(length)) > 1e-6:
            raise ValueError(
                f"PSS band of {PSS_GRID_SUBCARRIERS * scs_hz / 1e6:.3f} MHz is not a "
                f"whole number of {self.bin_hz:.3f} Hz bins -- choose an analysis "
                "window whose length divides the subcarrier spacing exactly"
            )
        return int(round(length))

    def _correlation_length(self, scs_hz: float) -> int:
        return self._slice_length(scs_hz) * OVERSAMPLE

    def _subband_geometry_for(
        self, slice_len: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(signed, dest_idx, buffer)`` for `_sub_band_spectrum`, cached per
        `slice_len` (i.e. per SCS -- NR sweeps 15 and 30 kHz in one capture,
        unlike `cellscan/survey/lte_pss.py`'s single-SCS cache this mirrors).

        ``signed`` is added to `centre_bin` and wrapped mod `self.n` to gather
        from `self.spectrum`. ``dest_idx`` is ``signed % m``, where the
        gathered values land inside the zero-padded, oversampled slice.
        ``buffer`` is a reused scratch array: every call overwrites the same
        `dest_idx` positions with fresh content and the remaining positions
        are always zero padding, so one allocation safely stands in for what
        used to be a fresh ``np.zeros(m)`` on every call.
        """
        cached = self._subband_geometry.get(slice_len)
        if cached is not None:
            return cached
        m = slice_len * OVERSAMPLE
        signed = np.arange(-(slice_len // 2), slice_len - slice_len // 2)
        dest_idx = signed % m
        buffer = np.zeros(m, dtype=np.complex64)
        geometry = (signed, dest_idx, buffer)
        self._subband_geometry[slice_len] = geometry
        return geometry

    def _sub_band_spectrum(self, offset_hz: float, scs_hz: float) -> np.ndarray:
        """The PSS's own 128 subcarriers, mixed to baseband, in the frequency
        domain and zero-padded to the OVERSAMPLE-ed correlation length.

        `offset_hz` is where SS_REF sits relative to the capture's own centre,
        already including any CFO hypothesis. The band-limiting is not an
        approximation of the matched filter's frequency response — it *is*
        that response, since bins outside the PSS's subcarriers carry no PSS
        energy and are simply never copied.
        """
        slice_len = self._slice_length(scs_hz)
        m = slice_len * OVERSAMPLE
        centre_bin = offset_hz / self.bin_hz
        if abs(centre_bin - round(centre_bin)) > 1e-6:
            raise ValueError(
                f"offset {offset_hz} Hz is not a whole number of {self.bin_hz} Hz bins"
            )
        centre_bin = int(round(centre_bin))

        signed, dest_idx, a = self._subband_geometry_for(slice_len)
        a[dest_idx] = self.spectrum[(centre_bin + signed) % self.n]
        return a

    def correlate(
        self, offset_hz: float, scs_hz: float, bank: np.ndarray
    ) -> np.ndarray:
        """|correlation| of every reference in `bank` against one sub-band."""
        a = self._sub_band_spectrum(offset_hz, scs_hz)
        return np.abs(np.fft.ifft(a[None, :] * bank, axis=-1))

    def baseband(self, offset_hz: float, scs_hz: float) -> np.ndarray:
        """The same sub-band as a time series, at 128 * OVERSAMPLE * SCS.

        Added for M11 Stage B (`tools/nr_sss_spike.py`), which needs the SSB's
        own baseband to lift the SSS out of symbol 2 — the PSS correlation
        only ever needed magnitudes. The sample rate is
        `PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz` exactly, so a sample
        index in this series and a peak index from `correlate()` are the same
        timebase and can be added directly.
        """
        a = self._sub_band_spectrum(offset_hz, scs_hz)
        return np.fft.ifft(a) * len(a)


def _peak_to_floor_db(magnitude: np.ndarray) -> tuple[float, int]:
    """Peak over median-power floor, in dB, and where the peak is.

    No guard band is excluded around the peak, unlike the WCDMA detector
    (docs/WCDMA_DECODER.md §2.2). It is not needed: a length-127 m-sequence
    has ideal periodic autocorrelation -1, so the skirt around a genuine
    arrival is 42.1 dB down rather than the PSC's 12.04 dB, and cannot lift
    a median-based floor.
    """
    power = magnitude.astype(np.float64) ** 2
    peak_idx = int(np.argmax(power))
    floor = float(np.median(power))
    if floor <= 0.0:
        return float("inf"), peak_idx
    return float(10.0 * np.log10(power[peak_idx] / floor)), peak_idx


# A period scoring within this fraction of the best is treated as equally
# good, so the *shortest* such period wins. See `_fold_period_ms`.
FOLD_HARMONIC_TOLERANCE = 0.7


def _fold_period_ms(magnitude: np.ndarray, rate_hz: float) -> float:
    """Which SSB periodicity the peak train actually has.

    The NR counterpart of the WCDMA fold-period sweep
    (docs/WCDMA_DECODER.md §2.3), and it exists for the same reason: an
    assumed periodicity must not be allowed to confirm itself. Folding at a
    wrong period smears a periodic peak train across bins and destroys it, so
    a co-channel signal at an unrelated rhythm cannot win.

    **The highest-scoring period is not the answer, and taking it is a bug
    this function had for its first hour.** Every *multiple* of the true
    period also folds cleanly, and multiples score *higher*, because a 100 ms
    window holds five 20 ms occasions but only two 40 ms frames — so the
    40 ms fold lands three occasions in one bin against two folds of noise
    (1.5x) while the 20 ms fold lands five against five (1.0x). Reporting
    40 ms for a 20 ms signal would be a confidently wrong answer of exactly
    the kind §2.3 was written about. So the winner is the *shortest* period
    scoring within `FOLD_HARMONIC_TOLERANCE` of the best.

    TS 38.331 allows {5, 10, 20, 40, 80, 160} ms; anything else is not an SSB
    rhythm, and a fit to none of them is itself informative.
    """
    power = magnitude.astype(np.float64) ** 2
    scores: dict[int, float] = {}
    for period_ms in SSB_PERIODICITIES_MS:
        length = int(round(rate_hz * period_ms / 1000.0))
        folds = len(power) // length
        if folds < 2:
            continue
        folded = power[: folds * length].reshape(folds, length).sum(axis=0)
        scores[period_ms] = float(folded.max() / np.median(folded))
    if not scores:
        return float("nan")
    best = max(scores.values())
    return float(min(p for p, s in scores.items() if s >= FOLD_HARMONIC_TOLERANCE * best))


def _best_over_cfo(
    correlator: "PssCorrelator",
    base_offset_hz: float,
    scs_hz: float,
    bank: np.ndarray,
    cfo_hz_list: list[float],
) -> dict | None:
    """Best PSS hypothesis over a CFO grid, with the surrogate max over the
    *same* grid.

    The asymmetry to avoid: taking the PSS score at its best CFO but the
    surrogate score only at that same CFO would hand the PSS a search the
    surrogates never got, and the margin would then be partly measuring the
    size of the grid. Both maxima are taken over the whole grid.
    """
    best: dict | None = None
    surrogate_best = -np.inf
    for cfo_hz in cfo_hz_list:
        try:
            mags = correlator.correlate(base_offset_hz + cfo_hz, scs_hz, bank)
        except ValueError as exc:
            logger.debug("skipping offset %.0f Hz: %s", base_offset_hz + cfo_hz, exc)
            return None
        scores = [_peak_to_floor_db(m) for m in mags]
        pss_scores = scores[: len(N_ID_2_VALUES)]
        surrogate_best = max(surrogate_best, max(s[0] for s in scores[len(N_ID_2_VALUES) :]))
        n_id_2 = int(np.argmax([s[0] for s in pss_scores]))
        if best is None or pss_scores[n_id_2][0] > best["ptf"]:
            best = {
                "cfo_hz": cfo_hz,
                "n_id_2": n_id_2,
                "ptf": pss_scores[n_id_2][0],
                "peak": pss_scores[n_id_2][1],
                "mag": mags[n_id_2],
            }
    if best is not None:
        best["sur"] = float(surrogate_best)
    return best


# ---------------------------------------------------------------------------
# Per-capture analysis
# ---------------------------------------------------------------------------


def analyse_window(
    iq: np.ndarray,
    sample_rate_hz: float,
    centre_hz: float,
    candidates: list[tuple[int, float]],
    scs_khz_list: tuple[int, ...] = (15, 30),
) -> list[Hypothesis]:
    """Run the full hypothesis sweep over one analysis window.

    `candidates` is a list of (GSCN, SS_REF frequency in Hz).
    """
    correlator = PssCorrelator(iq, sample_rate_hz)
    rng = np.random.default_rng(SURROGATE_SEED)
    surrogates = surrogate_sequences(rng)
    pss_bank_sequences = [pss_sequence(k) for k in N_ID_2_VALUES]
    all_sequences = pss_bank_sequences + surrogates

    results: list[Hypothesis] = []
    banks = {
        scs: correlator._reference_bank(scs * 1000.0, all_sequences) for scs in scs_khz_list
    }

    for gscn, ssb_hz in candidates:
        base_offset = ssb_hz - centre_hz
        for scs_khz in scs_khz_list:
            scs_hz = scs_khz * 1000.0
            rate_hz = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
            coarse = [c * scs_hz for c in CFO_GRID_SUBCARRIERS]
            best = _best_over_cfo(correlator, base_offset, scs_hz, banks[scs_khz], coarse)
            if best is None:
                continue
            margin = best["ptf"] - best["sur"]
            detected = (
                best["ptf"] >= PEAK_TO_FLOOR_GATE_DB
                and margin >= SURROGATE_MARGIN_GATE_DB
            )
            note = ""
            if detected:
                # Only now is a fine CFO search worth its cost. Centred on the
                # coarse winner, one coarse cell either side.
                span = 0.5 * scs_hz
                n_steps = int(span / FINE_CFO_STEP_HZ)
                fine = [
                    best["cfo_hz"] + k * FINE_CFO_STEP_HZ
                    for k in range(-n_steps, n_steps + 1)
                ]
                refined = _best_over_cfo(
                    correlator, base_offset, scs_hz, banks[scs_khz], fine
                )
                if refined is not None and refined["ptf"] >= best["ptf"]:
                    note = f"coarse CFO {best['cfo_hz']:+.0f} Hz refined"
                    best = refined
                    margin = best["ptf"] - best["sur"]
                    detected = (
                        best["ptf"] >= PEAK_TO_FLOOR_GATE_DB
                        and margin >= SURROGATE_MARGIN_GATE_DB
                    )
            results.append(
                Hypothesis(
                    gscn=gscn,
                    ssb_freq_hz=ssb_hz,
                    offset_hz=base_offset,
                    scs_khz=scs_khz,
                    best_n_id_2=best["n_id_2"],
                    best_cfo_hz=best["cfo_hz"],
                    peak_to_floor_db=round(best["ptf"], 2),
                    surrogate_best_db=round(best["sur"], 2),
                    surrogate_margin_db=round(margin, 2),
                    peak_sample=best["peak"],
                    peak_time_s=best["peak"] / rate_hz,
                    fold_period_ms=_fold_period_ms(best["mag"], rate_hz),
                    detected=detected,
                    notes=note,
                )
            )
    return results


def load_window(
    meta_path: Path, window_s: float = ANALYSIS_WINDOW_S
) -> tuple[np.ndarray, float, float]:
    """Read the first `window_s` of a SigMF capture, plus its rate and centre.

    CLAUDE.md §3 rule 3: the applied rate is read back and never assumed, and
    a capture that failed its gate is not analysed -- not "analysed with a
    caveat", not analysed. The gate itself is not re-implemented here;
    `cellscan.capture.sigmf` already parses the metadata (the quality fields
    live in `annotations[0]`, not in `global`, which is a mistake this
    function made once) and `cellscan.capture.ota_runner` already owns the
    policy, so this applies the same five conditions to a file read from disk.
    """
    result = read_capture_result(meta_path)
    if not result.rate_verified:
        raise ValueError(f"{meta_path}: ota:actual_rate_verified is false")
    if read_receiver_mode(meta_path) != "raw":
        raise ValueError(f"{meta_path}: ota:receiver_mode is not raw")
    if not result.quality_passed:
        raise ValueError(f"{meta_path}: ota:quality_passed is false")
    if result.dropped_sample_count != 0:
        raise ValueError(
            f"{meta_path}: ota:dropped_sample_count is {result.dropped_sample_count}"
        )
    if result.stream_unstable:
        raise ValueError(f"{meta_path}: ota:stream_unstable is true")

    count = int(round(result.actual_rate_hz * window_s))
    iq = np.fromfile(result.data_path, dtype=np.complex64, count=count)
    if len(iq) < count:
        raise ValueError(f"{result.data_path}: wanted {count} samples, got {len(iq)}")
    return iq, result.actual_rate_hz, result.actual_centre_hz


# ---------------------------------------------------------------------------
# Synthetic injection — what makes a null result interpretable
# ---------------------------------------------------------------------------


def synthesise_ssb_capture(
    sample_rate_hz: float,
    centre_hz: float,
    ssb_freq_hz: float,
    scs_khz: int,
    n_id_2: int,
    snr_db: float,
    duration_s: float = ANALYSIS_WINDOW_S,
    periodicity_ms: int = SSB_DEFAULT_PERIODICITY_MS,
    cfo_hz: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A clean PSS burst train in AWGN, at a stated in-band SNR.

    Only the PSS symbol is generated. SSS, PBCH and its DMRS are Stage B and
    later and are absent by design (CLAUDE.md §2) -- and their absence makes
    this injection *harder* to detect than a real SSB, not easier, because a
    real SSB puts three more symbols of energy on the air that this detector
    would never look at anyway.

    SNR is defined in the PSS's own occupied bandwidth (127 subcarriers), so
    it is the number a link budget would use, not a full-capture-bandwidth
    figure that would flatter the result by ~9 dB at 15 kHz SCS.
    """
    rng = rng or np.random.default_rng(SURROGATE_SEED)
    n = int(round(sample_rate_hz * duration_s))
    scs_hz = scs_khz * 1000.0

    symbol = pss_time_symbol(pss_sequence(n_id_2))
    native_rate = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
    upsample = sample_rate_hz / native_rate
    if abs(upsample - round(upsample)) > 1e-9:
        raise ValueError(f"{sample_rate_hz} is not an integer multiple of {native_rate}")
    upsample = int(round(upsample))
    # Band-limited interpolation by zero-padding the symbol's spectrum: the
    # PSS occupies only its own 127 subcarriers at any rate.
    spectrum = np.fft.fft(symbol)
    padded = np.zeros(len(symbol) * upsample, dtype=np.complex128)
    half = len(symbol) // 2
    padded[:half] = spectrum[:half]
    padded[-half:] = spectrum[half:]
    symbol_up = np.fft.ifft(padded) * upsample

    signal = np.zeros(n, dtype=np.complex128)
    step = int(round(sample_rate_hz * periodicity_ms / 1000.0))
    # An arbitrary, non-zero start offset, so a detector cannot pass by
    # assuming the burst begins at sample 0.
    start = int(round(0.137 * step))
    for pos in range(start, n - len(symbol_up), step):
        signal[pos : pos + len(symbol_up)] += symbol_up

    # Mix to the SSB's frequency, plus any CFO being simulated.
    t = np.arange(n) / sample_rate_hz
    signal *= np.exp(2j * np.pi * (ssb_freq_hz - centre_hz + cfo_hz) * t)

    # Noise power scaled so that SNR is measured in the PSS band alone.
    occupied_fraction = PSS_LENGTH * scs_hz / sample_rate_hz
    burst_power = float(np.mean(np.abs(symbol_up) ** 2))
    duty = len(symbol_up) * max(1, (n - start) // step) / n
    signal_power = burst_power * duty
    noise_power_in_band = signal_power / (10.0 ** (snr_db / 10.0))
    noise_power_total = noise_power_in_band / occupied_fraction
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(
        noise_power_total / 2.0
    )
    return (signal + noise).astype(np.complex64)


def run_injection_test(
    snr_list: tuple[float, ...] = (0.0, -3.0, -6.0, -9.0, -12.0, -15.0, -18.0),
    sample_rate_hz: float = 15.36e6,
    centre_hz: float = 1_840_000_000.0,
    ssb_offset_hz: float = 3_000_000.0,
    scs_khz_list: tuple[int, ...] = (15, 30),
    n_id_2: int = 1,
    cfo_hz: float = 4_300.0,
) -> list[dict]:
    """Sensitivity curve: at what in-band SNR does the detector stop firing?

    The injected SSB is deliberately awkward: a non-zero frequency offset from
    the capture centre, an SNR sweep, a CFO of 4.3 kHz that lands on no grid
    point, and N_ID^(2) = 1 rather than 0. A detector that only works on
    tidy inputs fails here.
    """
    rows = []
    for scs_khz in scs_khz_list:
        for snr_db in snr_list:
            iq = synthesise_ssb_capture(
                sample_rate_hz=sample_rate_hz,
                centre_hz=centre_hz,
                ssb_freq_hz=centre_hz + ssb_offset_hz,
                scs_khz=scs_khz,
                n_id_2=n_id_2,
                snr_db=snr_db,
                cfo_hz=cfo_hz,
            )
            hyps = analyse_window(
                iq,
                sample_rate_hz,
                centre_hz,
                [(0, centre_hz + ssb_offset_hz)],
                scs_khz_list=(scs_khz,),
            )
            h = hyps[0]
            rows.append(
                {
                    "scs_khz": scs_khz,
                    "snr_db": snr_db,
                    "peak_to_floor_db": h.peak_to_floor_db,
                    "surrogate_margin_db": h.surrogate_margin_db,
                    "n_id_2_found": h.best_n_id_2,
                    "n_id_2_true": n_id_2,
                    "cfo_found_hz": h.best_cfo_hz,
                    "cfo_true_hz": cfo_hz,
                    "fold_period_ms": h.fold_period_ms,
                    "detected": h.detected,
                    "n_id_2_correct": h.best_n_id_2 == n_id_2,
                }
            )
            logger.info(
                "inject scs=%d SNR=%+.0f dB -> ptf %.2f dB, margin %.2f dB, "
                "N_ID2 %d (true %d), CFO %+.0f Hz, period %.0f ms, %s",
                scs_khz, snr_db, h.peak_to_floor_db, h.surrogate_margin_db,
                h.best_n_id_2, n_id_2, h.best_cfo_hz, h.fold_period_ms,
                "DETECTED" if h.detected else "no",
            )
    return rows


def analyse_record(record: dict, window_s: float) -> dict:
    """Analyse one manifest row. Module-level so it can be sent to a worker.

    The sweep is ~140 captures of entirely independent work, and a 32-core
    machine does in four minutes what one core does in an hour and three
    quarters. Nothing is shared between captures, so this is the whole of the
    parallelism.
    """
    meta_path = Path(record["meta_path"])
    try:
        iq, rate, centre = load_window(meta_path, window_s)
    except (ValueError, FileNotFoundError) as exc:
        return {"capture_id": record["capture_id"], "error": str(exc)}
    hypotheses = analyse_window(iq, rate, centre, list(zip(record["gscn"], record["gscn_hz"])))
    return asdict(
        CaptureAnalysis(
            capture_id=record["capture_id"],
            meta_path=str(meta_path),
            centre_hz=centre,
            sample_rate_hz=rate,
            hypotheses=hypotheses,
        )
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def fold_profile(
    meta_path: Path,
    ssb_freq_hz: float,
    scs_khz: int,
    n_id_2: int,
    cfo_hz: float = 0.0,
    window_s: float = ANALYSIS_WINDOW_S,
    periodicity_ms: int = SSB_DEFAULT_PERIODICITY_MS,
) -> np.ndarray:
    """The correlation magnitude folded at one SSB periodicity.

    This is the NR counterpart of M12's `.slotprofile.npy`
    (docs/WCDMA_DECODER.md §2.7), and it exists for the same reason: it is the
    smallest object that still carries the evidence. A 20 ms fold at 3.84 MS/s
    is 76800 float32, about 300 KB, against 246 MB for the capture it came
    from -- so a sweep's worth of them can be committed while the raw IQ
    cannot (M12's retention decision, and this stage's boundary).
    """
    iq, rate, centre = load_window(meta_path, window_s)
    correlator = PssCorrelator(iq, rate)
    scs_hz = scs_khz * 1000.0
    bank = correlator._reference_bank(scs_hz, [pss_sequence(n_id_2)])
    magnitude = correlator.correlate(ssb_freq_hz - centre + cfo_hz, scs_hz, bank)[0]
    out_rate = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
    length = int(round(out_rate * periodicity_ms / 1000.0))
    folds = len(magnitude) // length
    power = magnitude[: folds * length].astype(np.float64) ** 2
    return (power.reshape(folds, length).mean(axis=0)).astype(np.float32)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarise(analyses: list[dict], manifest: list[dict]) -> list[dict]:
    """Collapse a round's hypotheses to one row per (band, SCS).

    The sweep produces thousands of rows per round, which is not a table anyone
    can read. What matters per band is the *extreme* — the single strongest
    surrogate margin anywhere in it, since that is the number Gate A turns on
    and one detection anywhere is a detection — together with how much of the
    band was actually measured. The per-GSCN detail stays in the JSON.

    Band membership is recomputed per GSCN from `enumerate_gscn`, **not** taken
    from the tile's band list. A tile is a slice of spectrum and may straddle
    two bands (n20/n28 around 800 MHz, n7/n38/n41 around 2.6 GHz); attributing
    all of a straddling tile's points to both of its bands inflates the counts,
    which is a mistake this function made once and which showed up as n38
    reporting 144 candidates against a raster of 126.
    """
    membership: dict[int, list[int]] = {}
    totals: dict[int, int] = {}
    for band in sorted(NR_DL_BANDS):
        entries = enumerate_gscn(band)
        totals[band] = len(entries)
        for entry in entries:
            membership.setdefault(entry.gscn, []).append(band)

    kinds = {r["capture_id"]: r.get("kind", "raster") for r in manifest}

    rows: dict[tuple[str, int], dict] = {}
    for analysis in analyses:
        capture_id = analysis["capture_id"]
        kind = kinds.get(capture_id, "raster")
        for hypothesis in analysis["hypotheses"]:
            if kind == "raster":
                band_keys = [f"n{b}" for b in membership.get(hypothesis["gscn"], [])]
            else:
                # A control is its own row: it belongs to no band, and
                # folding it into one would hide it.
                band_keys = [capture_id]
            for band_key in band_keys:
                key = (band_key, hypothesis["scs_khz"])
                row = rows.setdefault(
                    key,
                    {
                        "band": band_key,
                        "scs_khz": hypothesis["scs_khz"],
                        "kind": kind,
                        "gscn_seen": set(),
                        "gscn_total": totals.get(
                            int(band_key[1:]) if band_key.startswith("n") and
                            band_key[1:].isdigit() else -1, 0
                        ),
                        "n_detected": 0,
                        "best_margin_db": -np.inf,
                        "best": None,
                    },
                )
                row["gscn_seen"].add(hypothesis["gscn"])
                row["n_detected"] += int(hypothesis["detected"])
                if hypothesis["surrogate_margin_db"] > row["best_margin_db"]:
                    row["best_margin_db"] = hypothesis["surrogate_margin_db"]
                    row["best"] = {**hypothesis, "capture_id": capture_id}

    out = []
    for row in rows.values():
        row["n_gscn_analysed"] = len(row.pop("gscn_seen"))
        out.append(row)
    return sorted(out, key=lambda r: (r["kind"], r["band"], r["scs_khz"]))


def print_summary(rows: list[dict]) -> None:
    header = (
        f"{'band':>22} {'SCS':>4} {'GSCN swept':>12} {'det':>4} {'GSCN':>6} "
        f"{'freq MHz':>10} {'NID2':>4} {'ptf dB':>7} {'margin dB':>9} "
        f"{'CFO Hz':>8} {'per':>4}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        best = row["best"] or {}
        total = row["gscn_total"]
        coverage = (
            f"{row['n_gscn_analysed']:>4}/{total:<4}" if total else
            f"{row['n_gscn_analysed']:>4}     "
        )
        print(
            f"{row['band']:>22} {row['scs_khz']:>4} {coverage:>12} "
            f"{row['n_detected']:>4} {best.get('gscn', 0):>6} "
            f"{best.get('ssb_freq_hz', 0) / 1e6:>10.3f} "
            f"{best.get('best_n_id_2', 0):>4} "
            f"{best.get('peak_to_floor_db', float('nan')):>7.2f} "
            f"{row['best_margin_db']:>9.2f} "
            f"{best.get('best_cfo_hz', 0):>8.0f} "
            f"{best.get('fold_period_ms', float('nan')):>4.0f}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="a nr_sweep_capture.py manifest")
    parser.add_argument("--meta", type=Path, help="analyse one .sigmf-meta")
    parser.add_argument("--gscn", type=int, nargs="*", help="GSCN to test with --meta")
    parser.add_argument("--inject", action="store_true", help="run the injection test only")
    parser.add_argument("--out", type=Path, help="write results as JSON")
    parser.add_argument("--window", type=float, default=ANALYSIS_WINDOW_S)
    parser.add_argument("--delete-iq", action="store_true",
                        help="delete each .sigmf-data after analysing it")
    parser.add_argument("--report", type=Path, nargs=2, metavar=("RESULTS", "MANIFEST"),
                        help="summarise a finished round instead of analysing")
    parser.add_argument("--jobs", type=int,
                        default=max(1, (multiprocessing.cpu_count() or 2) - 2))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )

    if args.report:
        results_path, manifest_path = args.report
        rows = summarise(
            json.loads(results_path.read_text()), json.loads(manifest_path.read_text())
        )
        print_summary(rows)
        if args.out:
            args.out.write_text(json.dumps(rows, indent=1, default=str))
        return 0

    if args.inject:
        rows = run_injection_test()
        if args.out:
            args.out.write_text(json.dumps(rows, indent=1))
        return 0

    if args.manifest:
        all_records = json.loads(args.manifest.read_text())
        records = [r for r in all_records if r.get("ok")]
        logger.info(
            "%d captures to analyse, %d skipped (rejected by the capture gate, "
            "CLAUDE.md rule 3)",
            len(records), len(all_records) - len(records),
        )
        analyses: list[dict] = []
        with multiprocessing.Pool(args.jobs) as pool:
            for analysis in pool.imap_unordered(
                functools.partial(analyse_record, window_s=args.window), records
            ):
                if "error" in analysis:
                    logger.error("%s: %s", analysis["capture_id"], analysis["error"])
                    continue
                analyses.append(analysis)
                hypotheses = analysis["hypotheses"]
                best = max((h["peak_to_floor_db"] for h in hypotheses), default=float("nan"))
                best_margin = max(
                    (h["surrogate_margin_db"] for h in hypotheses), default=float("nan")
                )
                n_detected = sum(1 for h in hypotheses if h["detected"])
                logger.info(
                    "[%3d/%3d] %s %10.3f MHz: %3d hypotheses, best ptf %6.2f dB, "
                    "best margin %6.2f dB, %d over gate",
                    len(analyses), len(records), analysis["capture_id"],
                    analysis["centre_hz"] / 1e6, len(hypotheses), best, best_margin,
                    n_detected,
                )
                if args.out:
                    args.out.write_text(json.dumps(analyses, indent=1))
        if args.out:
            args.out.write_text(json.dumps(analyses, indent=1))
        logger.info("analysed %d captures", len(analyses))
        return 0

    if args.meta:
        iq, rate, centre = load_window(args.meta, args.window)
        candidates = [(g, float(g)) for g in (args.gscn or [])]
        from cellscan.model.arfcn import gscn_to_hz

        candidates = [(g, gscn_to_hz(g)) for g in (args.gscn or [])]
        for h in analyse_window(iq, rate, centre, candidates):
            logger.info("%s", h)
        return 0

    parser.error("one of --manifest, --meta or --inject is required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
