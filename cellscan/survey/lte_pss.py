# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the LTE PSS correlator.

The one detector Stage C had to write. The WCDMA PSC correlator (M12 Stage A,
`tools/wcdma_spike.py`) and the NR PSS correlator (M11 Stage A,
`tools/nr_spike.py`) already exist and are reused unchanged; GSM's FCCH is a
pure tone and lives in `cellscan/survey/gsm_fcch.py`.

**It is deliberately the same shape as `tools/nr_spike.py`'s correlator**, and
that symmetry is not tidiness — it is what makes the LTE-versus-NR comparison
in docs/SURVEY.md §4 mean anything. Both detectors band-limit to 128
subcarriers of their own spacing, oversample by 2, correlate against three
sequences plus eight surrogates, maximise over the same shaped CFO grid
(half-subcarrier steps to ±1.5 subcarriers), and score peak-over-median-power.
The only thing that differs between them is **the sequence**: LTE's is a
length-62 punctured Zadoff-Chu on a 15 kHz grid, NR's is a length-127
m-sequence on a 15 or 30 kHz grid. If one fires and the other does not, that
difference is the reason.

Two things this correlator does *not* do, both on purpose:

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.decoders.lte.sync_signals import (
    pss_sequence,
    pss_subcarrier_offsets_from_carrier_centre,
)
from cellscan.survey.detection_thresholds import threshold_for
from cellscan.survey.hypotheses import Technology
from cellscan.model.lte_constants import (
    LTE_N_ID_2_VALUES,
    LTE_PSS_LENGTH,
    LTE_PSS_PERIOD_S,
    LTE_SUBCARRIER_SPACING_HZ,
)

logger = logging.getLogger("cellscan.survey.lte_pss")

# The PSS occupies 62 subcarriers (TS 36.211 §6.11.1.2). 128 is the smallest
# power of two that holds them, and everything outside is discarded -- which
# is the matched filter's own frequency response, not an approximation of it,
# since no PSS energy lies outside. Same figure and same reasoning as
# `tools/nr_spike.py::PSS_GRID_SUBCARRIERS`, which is what lets the two
# detectors be compared.
PSS_GRID_SUBCARRIERS = 128

# Two samples per resolution cell. At one sample per cell a peak falling
# between samples loses up to 3.9 dB to straddle alone.
OVERSAMPLE = 2

# Correlation output rate implied by the two constants above: 3.84 MS/s.
CORRELATION_RATE_HZ = PSS_GRID_SUBCARRIERS * OVERSAMPLE * LTE_SUBCARRIER_SPACING_HZ
CFO_GRID_SUBCARRIERS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)

# docs/WCDMA_DECODER.md §2.2 used eight surrogates and docs/NR_DECODER.md §2.3
# repeated it; the third detector does not get to pick a different number.
N_SURROGATES = 8
SURROGATE_SEED = 20260827
THRESHOLD = threshold_for(Technology.LTE)
PEAK_TO_FLOOR_GATE_DB = THRESHOLD.peak_to_floor_db
SURROGATE_MARGIN_GATE_DB = THRESHOLD.surrogate_margin_db
WEAK_CANDIDATE_MARGIN_GATE_DB = THRESHOLD.weak_candidate_margin_db

# Periodicities the fold sweep competes 5 ms against. Diagnostic only, exactly
# as the SSB periodicity is in `tools/nr_spike.py`: an assumed periodicity must
# not be able to confirm itself, but neither detector gates on it.
# 1 ms is LTE's subframe, 0.5 ms its slot, and 10 ms its radio frame; 0.6667 ms
# is the WCDMA slot, included so that the one rhythm a co-channel UMTS carrier
# would put here competes explicitly rather than being absent from the list.
FOLD_PERIODS_S = (0.5e-3, 2.0e-3 / 3.0, 1.0e-3, 2.0e-3, 5.0e-3, 10.0e-3, 20.0e-3)

# A period scoring within this fraction of the best is treated as equally
# good, so the *shortest* such period wins -- M11 Stage A's fold-harmonic bug
# (docs/NR_DECODER.md §2.3), which reported 40 ms for a 20 ms signal because
# multiples of the true period fold cleanly too and score higher.
FOLD_HARMONIC_TOLERANCE = 0.7
FOLD_GATE_REJECTED_PERIOD_MS = 20.0


def fold_gate_ok(measured_fold_period_ms: float) -> bool:
    """

    A pure predicate, deliberately separate from `LtePssResult.detected`'s
    computation, so it can be tested against the exact fold values the decode
    record produced without re-running a correlator.
    """
    return measured_fold_period_ms != FOLD_GATE_REJECTED_PERIOD_MS


def candidate_tier(
    peak_to_floor_db: float,
    surrogate_margin_db: float,
    fold_period_ms: float,
    threshold=THRESHOLD,
) -> str:
    """`"normal"`, `"weak"`, or `"none"` -- never a detection by itself.

"""
    if peak_to_floor_db < threshold.peak_to_floor_db:
        return "none"
    if not fold_gate_ok(fold_period_ms):
        return "none"
    if surrogate_margin_db >= threshold.surrogate_margin_db:
        return "normal"
    if (
        threshold.weak_candidate_margin_db is not None
        and surrogate_margin_db >= threshold.weak_candidate_margin_db
    ):
        return "weak"
    return "none"


@dataclass(frozen=True)
class LtePssResult:

    centre_hz: float
    offset_hz: float
    best_n_id_2: int
    best_cfo_hz: float
    peak_to_floor_db: float
    surrogate_best_db: float
    surrogate_margin_db: float
    peak_sample: int
    peak_time_s: float
    fold_period_ms: float
    detected: bool
    tier: str = "none"
    """`candidate_tier`'s result: `"normal"` (== `detected`), `"weak"`, or
    `"none"`. A separate field rather than inferred from `detected` because
    `"weak"` is not `detected` and still needs to be told apart from
    `"none"` downstream."""


def pss_time_symbol(sequence: np.ndarray) -> np.ndarray:
    """One PSS OFDM symbol body, sampled at OVERSAMPLE x 128 x 15 kHz.

    The 62 values are placed on the subcarriers TS 36.211 §6.11.1.2 assigns
    them, expressed as offsets from the carrier's DC subcarrier, and the
    symbol is the inverse DFT of that grid. No cyclic prefix: the matched
    filter is the symbol body, and including a CP would match only one of the
    two CP lengths TS 36.211 §6.12 allows.
    """
    grid_len = PSS_GRID_SUBCARRIERS * OVERSAMPLE
    grid = np.zeros(grid_len, dtype=np.complex128)
    offsets = pss_subcarrier_offsets_from_carrier_centre().astype(int)
    grid[offsets % grid_len] = sequence
    return np.fft.ifft(grid) * grid_len


def surrogate_sequences(rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffles of a real PSS: same 62 values, wrong order.

    Permutation rather than fresh random phases, for M11 Stage A's reason
    (docs/NR_DECODER.md §2.3): a surrogate that differed from the PSS in its
    *value distribution* would let the detector separate on something other
    than the sequence. A Zadoff-Chu sequence's values are 63rd roots of unity
    with a particular multiset; a permutation keeps that multiset exactly,
    keeps the constant modulus, and keeps the flat spectrum, while destroying
    the quadratic phase that makes it a ZC sequence at all.
    """
    base = pss_sequence(0)
    return [rng.permutation(base) for _ in range(N_SURROGATES)]


def _peak_to_floor_db(magnitude: np.ndarray) -> tuple[float, int]:
    """Peak over median-power floor, in dB, and where the peak is.

    No guard band around the peak, unlike the WCDMA detector
    (docs/WCDMA_DECODER.md §2.2, whose PSC sidelobes are only 12.04 dB down).
    A punctured length-62 ZC has sidelobes near 1/sqrt(62), about 18 dB down,
    and they extend over at most 124 of a correlation window that is hundreds
    of thousands of samples long, so they cannot move a median.
    """
    power = magnitude.astype(np.float64) ** 2
    peak_idx = int(np.argmax(power))
    floor = float(np.median(power))
    if floor <= 0.0:
        return float("inf"), peak_idx
    return float(10.0 * np.log10(power[peak_idx] / floor)), peak_idx


def fold_period_ms(magnitude: np.ndarray, rate_hz: float) -> float:
    """Which periodicity the peak train actually has, in milliseconds.

    The LTE counterpart of `tools/nr_spike.py::_fold_period_ms` and
    `tools/wcdma_spike.py::measure_period`, and it exists for their reason:
    folding at a wrong period smears a periodic peak train across bins and
    destroys the peak, so an assumed 5 ms cannot confirm itself.
    """
    power = magnitude.astype(np.float64) ** 2
    scores: dict[float, float] = {}
    for period_s in FOLD_PERIODS_S:
        length = int(round(rate_hz * period_s))
        folds = len(power) // length
        if folds < 2:
            continue
        folded = power[: folds * length].reshape(folds, length).sum(axis=0)
        scores[period_s] = float(folded.max() / np.median(folded))
    if not scores:
        return float("nan")
    best = max(scores.values())
    winner = min(p for p, s in scores.items() if s >= FOLD_HARMONIC_TOLERANCE * best)
    return winner * 1e3


class LtePssCorrelator:
    """One FFT of one analysis window, correlated against slices of itself.

    Structurally `tools/nr_spike.py::PssCorrelator` with LTE's sequence and a
    fixed 15 kHz spacing. It is a separate class rather than a modification of
    that one because docs/ROADMAP.md M15 Stage C forbids touching the M11 and
    M12 detectors: a shared base class would have meant editing `nr_spike`.
    """

    def __init__(self, iq: np.ndarray, sample_rate_hz: float) -> None:
        self.n = len(iq)
        self.sample_rate_hz = float(sample_rate_hz)
        self.bin_hz = self.sample_rate_hz / self.n
        self.spectrum = np.fft.fft(np.asarray(iq, dtype=np.complex64))
        self._bank: np.ndarray | None = None
        self._slice_len_cache: int | None = None
        self._subband_geometry: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # -- geometry -----------------------------------------------------------

    def _slice_length(self) -> int:
        if self._slice_len_cache is not None:
            return self._slice_len_cache
        length = PSS_GRID_SUBCARRIERS * LTE_SUBCARRIER_SPACING_HZ / self.bin_hz
        if abs(length - round(length)) > 1e-6:
            raise ValueError(
                f"the PSS's {PSS_GRID_SUBCARRIERS * LTE_SUBCARRIER_SPACING_HZ / 1e6:.3f} "
                f"MHz band is not a whole number of {self.bin_hz:.6f} Hz bins -- "
                "choose an analysis window whose length divides the subcarrier "
                "spacing exactly"
            )
        self._slice_len_cache = int(round(length))
        return self._slice_len_cache

    def _subband_geometry_for(self, slice_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(src_offsets, dest_idx, buffer)`` for `_sub_band_spectrum`.

        ``src_offsets`` is `signed` -- added to `centre_bin` and wrapped mod
        `self.n` to gather from `self.spectrum`. ``dest_idx`` is
        ``signed % m``, where the gathered values land inside the
        zero-padded, oversampled slice. ``buffer`` is the reused scratch
        array: every call writes the same `dest_idx` positions with fresh
        content, and the remaining positions are always zero padding, so one
        allocation safely stands in for what used to be a fresh
        ``np.zeros(m)`` on every call.
        """
        if self._subband_geometry is not None:
            return self._subband_geometry
        m = slice_len * OVERSAMPLE
        signed = np.arange(-(slice_len // 2), slice_len - slice_len // 2)
        dest_idx = signed % m
        buffer = np.zeros(m, dtype=np.complex64)
        self._subband_geometry = (signed, dest_idx, buffer)
        return self._subband_geometry

    @property
    def correlation_rate_hz(self) -> float:
        return CORRELATION_RATE_HZ

    def _reference_bank(self, sequences: list[np.ndarray]) -> np.ndarray:
        m = self._slice_length() * OVERSAMPLE
        bank = np.zeros((len(sequences), m), dtype=np.complex64)
        for i, seq in enumerate(sequences):
            h = pss_time_symbol(seq)
            padded = np.zeros(m, dtype=np.complex64)
            padded[: len(h)] = h
            bank[i] = np.conj(np.fft.fft(padded))
        return bank

    def _sub_band_spectrum(self, offset_hz: float) -> np.ndarray:
        slice_len = self._slice_length()
        centre_bin = offset_hz / self.bin_hz
        if abs(centre_bin - round(centre_bin)) > 1e-6:
            raise ValueError(
                f"offset {offset_hz} Hz is not a whole number of "
                f"{self.bin_hz} Hz bins"
            )
        centre_bin = int(round(centre_bin))
        signed, dest_idx, a = self._subband_geometry_for(slice_len)
        a[dest_idx] = self.spectrum[(centre_bin + signed) % self.n]
        return a

    def correlate(self, offset_hz: float, bank: np.ndarray) -> np.ndarray:
        """|correlation| of every reference in `bank` against one sub-band."""
        a = self._sub_band_spectrum(offset_hz)
        return np.abs(np.fft.ifft(a[None, :] * bank, axis=-1))


    def analyse(self, centre_hz: float, capture_centre_hz: float) -> LtePssResult | None:
        """Measure one candidate carrier centre. `None` if it is off-grid.

        The PSS maximum and the surrogate maximum are both taken over the
        whole CFO grid. Giving only one side the search would let the width of
        the grid show up as sequence specificity -- docs/NR_DECODER.md §2.3
        and docs/WCDMA_DECODER.md §2.2 both make the point, and it is the same
        point here.
        """
        if self._bank is None:
            rng = np.random.default_rng(SURROGATE_SEED)
            sequences = [pss_sequence(k) for k in LTE_N_ID_2_VALUES]
            sequences += surrogate_sequences(rng)
            self._bank = self._reference_bank(sequences)

        base_offset = float(centre_hz) - float(capture_centre_hz)
        n_pss = len(LTE_N_ID_2_VALUES)

        best: dict | None = None
        surrogate_best = -np.inf
        for cfo_cells in CFO_GRID_SUBCARRIERS:
            cfo_hz = cfo_cells * LTE_SUBCARRIER_SPACING_HZ
            try:
                mags = self.correlate(base_offset + cfo_hz, self._bank)
            except ValueError as exc:
                logger.debug("skipping %.0f Hz: %s", base_offset + cfo_hz, exc)
                return None
            scores = [_peak_to_floor_db(m) for m in mags]
            surrogate_best = max(surrogate_best, max(s[0] for s in scores[n_pss:]))
            n_id_2 = int(np.argmax([s[0] for s in scores[:n_pss]]))
            if best is None or scores[n_id_2][0] > best["ptf"]:
                best = {
                    "cfo_hz": cfo_hz,
                    "n_id_2": n_id_2,
                    "ptf": scores[n_id_2][0],
                    "peak": scores[n_id_2][1],
                    "mag": mags[n_id_2],
                }
        assert best is not None

        margin = best["ptf"] - float(surrogate_best)
        measured_fold_period_ms = fold_period_ms(best["mag"], CORRELATION_RATE_HZ)
        tier = candidate_tier(best["ptf"], margin, measured_fold_period_ms)
        return LtePssResult(
            centre_hz=float(centre_hz),
            offset_hz=base_offset,
            best_n_id_2=best["n_id_2"],
            best_cfo_hz=best["cfo_hz"],
            peak_to_floor_db=round(best["ptf"], 2),
            surrogate_best_db=round(float(surrogate_best), 2),
            surrogate_margin_db=round(margin, 2),
            peak_sample=best["peak"],
            peak_time_s=best["peak"] / CORRELATION_RATE_HZ,
            fold_period_ms=measured_fold_period_ms,
            detected=(tier == "normal"),
            tier=tier,
        )


def synthesise_pss_train(
    n_samples: int,
    sample_rate_hz: float,
    offset_hz: float,
    n_id_2: int,
    *,
    snr_db: float,
    cfo_hz: float = 0.0,
    start_fraction: float = 0.137,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """

    The LTE counterpart of `tools/nr_spike.py::synthesise_ssb_capture`, and it
    exists for Gate A(b)'s reason carried forward: a null result is
    uninterpretable unless "found nothing" can be told apart from "cannot find
    anything".

    **The SNR convention is copied from that function deliberately, line for
    line**, because the two sensitivity figures are compared in
    docs/SURVEY.md §4: `snr_db` is the *average* signal power -- burst power
    times duty cycle -- against the noise power inside the PSS's own occupied
    bandwidth. Note what that convention does to a like-for-like reading: LTE's
    PSS repeats every 5 ms and NR's SSB every 20 ms, so at the same stated SNR
    the LTE burst is four times (6 dB) *weaker* than the NR one. The figures
    are comparable as received power, which is what a survey cares about; they
    are not a statement that one sequence is 6 dB better than the other.
    """
    rng = rng or np.random.default_rng(SURROGATE_SEED)
    n = int(n_samples)

    symbol = pss_time_symbol(pss_sequence(n_id_2))
    upsample = sample_rate_hz / CORRELATION_RATE_HZ
    if abs(upsample - round(upsample)) > 1e-9:
        raise ValueError(
            f"{sample_rate_hz} is not an integer multiple of the PSS's own "
            f"{CORRELATION_RATE_HZ} Hz grid rate"
        )
    upsample = int(round(upsample))
    spectrum = np.fft.fft(symbol)
    padded = np.zeros(len(symbol) * upsample, dtype=np.complex128)
    half = len(symbol) // 2
    padded[:half] = spectrum[:half]
    padded[-half:] = spectrum[half:]
    symbol_up = np.fft.ifft(padded) * upsample

    signal = np.zeros(n, dtype=np.complex128)
    step = int(round(sample_rate_hz * LTE_PSS_PERIOD_S))
    # A non-zero start, so a detector cannot pass by assuming sample 0.
    start = int(round(start_fraction * step))
    for pos in range(start, n - len(symbol_up), step):
        signal[pos : pos + len(symbol_up)] += symbol_up

    t = np.arange(n) / sample_rate_hz
    signal *= np.exp(2j * np.pi * (offset_hz + cfo_hz) * t)

    occupied_fraction = (
        LTE_PSS_LENGTH * LTE_SUBCARRIER_SPACING_HZ / sample_rate_hz
    )
    burst_power = float(np.mean(np.abs(symbol_up) ** 2))
    duty = len(symbol_up) * max(1, (n - start) // step) / n
    signal_power = burst_power * duty
    noise_power_total = (
        signal_power / (10.0 ** (snr_db / 10.0)) / occupied_fraction
    )
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(
        noise_power_total / 2.0
    )
    return (signal + noise).astype(np.complex64)
