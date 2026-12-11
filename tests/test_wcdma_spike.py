# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the M12 Stage A PSC detector, tools/wcdma_spike.py.

Two kinds of coverage, both hardware-free (CLAUDE.md §5):

* **Synthetic**, where the ground truth is known by construction -- a PSC
  planted every 2560 chips under QPSK interference and noise, and pure
  noise with no PSC at all. This is what pins that the detector detects and
  that it does not detect nothing.
* **Folded profiles**, built in the test, for the SNR gate. These profiles exercise the peak and false-positive thresholds.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.wcdma.sync_codes import primary_sync_code
from cellscan.model.wcdma_constants import CHIPS_PER_SLOT

_TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load_spike_module():
    """Import tools/wcdma_spike.py, which is a script rather than a package."""
    spec = importlib.util.spec_from_file_location(
        "wcdma_spike", _TOOLS / "wcdma_spike.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["wcdma_spike"] = module
    spec.loader.exec_module(module)
    return module


spike = _load_spike_module()

SAMPLE_RATE = 7_680_000.0  # the rate every live Stage A capture used
SPS = 2

# cellscan/survey/classify.py's ANALYSIS_WINDOW_S (0.1 s) at SAMPLE_RATE --
# the real window size the M16 task 6 shared-FFT batch path was written for.
SAMPLE_RATE_WINDOW_SAMPLES = 768_000

# The production CFO grid is 61 hypotheses, and each is also run for each of
# the 8 surrogates, so one full analysis is ~550 correlations. That is the
# right cost on a 3-second capture and the wrong cost in a unit test that is
# not about frequency offset at all, so those tests pass this short grid
# instead. Every test that *is* about the offset uses the real grid, and
# test_production_cfo_grid_spans_a_half_raster_step pins the real one.
FAST_CFO_GRID = np.array([0.0])


def synth_wcdma(
    n_slots: int = 300,
    psc_rel_db: float = -10.0,
    snr_db: float = 0.0,
    cfo_hz: float = 0.0,
    seed: int = 1,
) -> np.ndarray:
    """A synthetic WCDMA-like downlink: PSC in the first 256 chips of every
    slot, QPSK chips everywhere (standing in for CPICH, P-CCPCH and traffic,
    which a real cell transmits *over* the whole slot), then AWGN.

    `psc_rel_db` is the PSC's amplitude relative to the interference, and is
    negative because in a real cell the SCH is a small fraction of the total
    transmitted power -- a detector tested only against a PSC in clean noise
    would be tested against a signal that does not exist.
    """
    rng = np.random.default_rng(seed)
    psc = primary_sync_code() / np.sqrt(2)
    chips = (
        rng.integers(0, 2, (n_slots, CHIPS_PER_SLOT)) * 2
        - 1
        + 1j * (rng.integers(0, 2, (n_slots, CHIPS_PER_SLOT)) * 2 - 1)
    ) / np.sqrt(2)
    chips[:, : psc.size] += 10 ** (psc_rel_db / 20) * psc

    x = np.repeat(chips.reshape(-1), SPS)
    power = np.mean(np.abs(x) ** 2)
    noise = rng.normal(0, 1, x.size) + 1j * rng.normal(0, 1, x.size)
    x = x + noise * np.sqrt(power / 10 ** (snr_db / 10) / 2)
    if cfo_hz:
        x = x * np.exp(2j * np.pi * cfo_hz * np.arange(x.size) / SAMPLE_RATE)
    return x.astype(np.complex64)


def synth_noise(n_slots: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = n_slots * CHIPS_PER_SLOT * SPS
    return (rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n)).astype(np.complex64)


# --------------------------------------------------------------------------
# Sample-rate handling
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rate,expected", [(3_840_000.0, 1), (7_680_000.0, 2), (15_360_000.0, 4)]
)
def test_samples_per_chip_for_exact_multiples(rate, expected):
    assert spike.samples_per_chip(rate) == expected


@pytest.mark.parametrize("rate", [1_920_000.0, 30_720_000.5, 5_000_000.0])
def test_samples_per_chip_rejects_non_integer_rates(rate):
    """CLAUDE.md rule 8: fail loudly rather than resample behind the operator."""
    with pytest.raises(ValueError, match="integer multiple"):
        spike.samples_per_chip(rate)


# --------------------------------------------------------------------------
# Synthetic: does it detect, and does it refuse to?
# --------------------------------------------------------------------------


def test_detects_synthetic_wcdma():
    result, _ = spike.analyse(synth_wcdma(), SAMPLE_RATE, FAST_CFO_GRID)
    assert result.detected, result.reason
    assert result.measured_period_chips == CHIPS_PER_SLOT
    assert result.peak_to_floor_db >= spike.GATE_SNR_DB
    assert result.psc_specificity_db >= spike.GATE_PSC_SPECIFICITY_DB
    assert result.longest_consecutive_slot_run >= spike.GATE_MIN_CONSECUTIVE_SLOTS


def test_detects_synthetic_wcdma_with_carrier_frequency_offset():
    """The CFO grid exists so a negative result cannot be blamed on offset."""
    result, _ = spike.analyse(synth_wcdma(cfo_hz=4_000.0), SAMPLE_RATE)
    assert result.detected, result.reason
    assert result.best_cfo_hz == pytest.approx(4_000.0)  # on the 2 kHz grid


def test_does_not_detect_pure_noise():
    for seed in (7, 99, 123):
        result, _ = spike.analyse(synth_noise(seed=seed), SAMPLE_RATE, FAST_CFO_GRID)
        assert not result.detected
        assert result.peak_to_floor_db < spike.GATE_SNR_DB
        assert result.psc_specificity_db < spike.GATE_PSC_SPECIFICITY_DB


def test_does_not_detect_interference_without_a_psc():
    """QPSK chips at the same power, no PSC planted. The correlator sees a
    signal, but not *this* signal."""
    rng = np.random.default_rng(11)
    n = 300 * CHIPS_PER_SLOT
    chips = (
        rng.integers(0, 2, n) * 2 - 1 + 1j * (rng.integers(0, 2, n) * 2 - 1)
    ) / np.sqrt(2)
    result, _ = spike.analyse(
        np.repeat(chips, SPS).astype(np.complex64), SAMPLE_RATE, FAST_CFO_GRID
    )
    assert not result.detected
    assert result.psc_specificity_db < spike.GATE_PSC_SPECIFICITY_DB


def test_period_is_measured_not_assumed():
    """Plant the PSC every 3000 chips instead of 2560; the fold sweep must
    report 3000 and the gate must therefore fail. This is what stops the
    detector confirming its own hypothesis."""
    rng = np.random.default_rng(3)
    period, n_periods = 3000, 250
    psc = primary_sync_code() / np.sqrt(2)
    chips = (
        rng.integers(0, 2, (n_periods, period)) * 2
        - 1
        + 1j * (rng.integers(0, 2, (n_periods, period)) * 2 - 1)
    ) / np.sqrt(2)
    chips[:, : psc.size] += 10 ** (-6 / 20) * psc
    x = np.repeat(chips.reshape(-1), SPS).astype(np.complex64)

    result, _ = spike.analyse(x, SAMPLE_RATE, FAST_CFO_GRID)
    assert result.measured_period_chips == period
    assert not result.detected


def test_folding_at_the_wrong_period_destroys_the_peak():
    """The property the fold sweep relies on, asserted directly."""
    corr = spike.correlate_psc(synth_wcdma(), SPS, 0.0, SAMPLE_RATE)
    right = spike.fold_snr_at_period(corr, CHIPS_PER_SLOT * SPS)
    wrong = spike.fold_snr_at_period(corr, 2111 * SPS)
    assert right > wrong + 5.0


# --------------------------------------------------------------------------
# Folded slot profiles built in the test
# --------------------------------------------------------------------------
#
# The recorded live profiles are in tests/private/. The gate is a function of
# the 5120-sample folded profile alone, so it is exercised here on arrays with
# a known peak-to-floor ratio.


def _profile(peak_db: float | None, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    profile = np.abs(1.0 + 0.1 * rng.standard_normal(CHIPS_PER_SLOT * SPS)).astype(np.float32)
    if peak_db is not None:
        profile[1234] = 10.0 ** (peak_db / 20.0)
    return profile


@pytest.mark.parametrize("peak_db", [12.0, 16.0, 25.0])
def test_a_profile_with_a_strong_peak_clears_the_snr_gate(peak_db):
    index, snr = spike.peak_to_floor_db(_profile(peak_db), SPS)
    assert index == 1234
    assert snr == pytest.approx(peak_db, abs=0.5)
    assert snr >= spike.GATE_SNR_DB


def test_a_flat_profile_stays_below_the_gate():
    _, snr = spike.peak_to_floor_db(_profile(None), SPS)
    assert snr < spike.GATE_SNR_DB


def test_a_peak_just_under_the_gate_does_not_clear_it():
    _, snr = spike.peak_to_floor_db(_profile(spike.GATE_SNR_DB - 2.0), SPS)
    assert snr < spike.GATE_SNR_DB


# --------------------------------------------------------------------------
# M12 Stage A2: the UARFCN raster / CFO hypothesis
# --------------------------------------------------------------------------
#
# Stage A detected UMTS on both band 8 rows and on neither of the three band 1
# rows. Every row that detected was exactly on the 200 kHz UARFCN raster and
# every row that failed was 25-50 kHz off it (tests/test_uarfcn.py pins that).
# These tests establish the mechanism in isolation, on synthetic signal where
# the ground truth is known by construction: an offset of that size really is
# enough to hide a carrier that is unmistakably there, and the widened CFO
# search really does recover it.


STAGE_A_CFO_GRID = np.arange(-10_000.0, 10_000.0 + 1.0, 2_500.0)
"""The grid Stage A ran with. Kept so the two can be compared directly."""


def test_production_cfo_grid_spans_a_half_raster_step() -> None:
    """The grid must reach the worst error a wrong raster snap can produce.

    A UTRA centre can be at most half a raster step -- 100 kHz -- from the
    nearest channel, but a catalogue centre that far out would snap to the
    *other* channel, so the largest error a raster miss actually leaves after
    snapping to the nearest channel is what matters. The three off-raster
    catalogue rows are 25 and 50 kHz out. +/-60 kHz covers them with margin.
    """
    from cellscan.model.wcdma_constants import UARFCN_STEP_HZ

    assert spike._CFO_SEARCH_HZ.min() <= -UARFCN_STEP_HZ / 4
    assert spike._CFO_SEARCH_HZ.max() >= UARFCN_STEP_HZ / 4
    # Worst residual after the search is half a step, and it must be cheap.
    residual_hz = spike._CFO_SEARCH_STEP_HZ / 2
    t_s = spike.PSC_LENGTH_CHIPS / spike.CHIP_RATE_CPS
    loss_db = 20 * np.log10(abs(np.sinc(residual_hz * t_s)))
    assert loss_db > -0.2


def test_fifty_kilohertz_offset_destroys_the_correlation_peak() -> None:
    """A 50 kHz offset gutting the peak, measured rather than asserted.

    Worth reading carefully, because the two numbers involved are not the
    same number. The *coherent* loss is sinc(50 kHz * 66.67 us) = -21.7 dB
    (tests/test_uarfcn.py pins that). What the detector reports is
    peak-to-floor of an incoherent sum of |correlation| across slots, and the
    floor is noise-dominated, so it does not fall by the full 21.7 dB -- here
    it moves about 8.5 dB. That is still decisive: it takes a comfortable
    detection straight through the 10 dB gate. The lesson for reading the
    live tables is that peak-to-floor understates how much an off-raster
    capture is losing.
    """
    clean = synth_wcdma(n_slots=60, snr_db=10.0)
    slot_samples = CHIPS_PER_SLOT * SPS
    x = spike.prepare_signal(clean)
    reference = spike.psc_samples(SPS)

    on_tune = spike.fold_snr_at_period(
        spike.correlate(x, reference, 0.0, SAMPLE_RATE), slot_samples
    )
    off_tune = spike.fold_snr_at_period(
        spike.correlate(x, reference, 50_000.0, SAMPLE_RATE), slot_samples
    )
    assert on_tune - off_tune > 6.0
    assert on_tune > spike.GATE_SNR_DB > off_tune


def test_stage_a_grid_misses_a_raster_sized_offset_and_the_new_one_does_not():
    """The Stage A2 hypothesis, end to end, on signal known to contain a PSC.

    The synthetic carrier has a 50 kHz offset. A +/-10 kHz search misses
    it and a +/-60 kHz search detects it with the same signal and gates.
    """
    offset_hz = 50_000.0
    samples = synth_wcdma(n_slots=60, snr_db=10.0, cfo_hz=offset_hz)

    stage_a, _ = spike.analyse(samples, SAMPLE_RATE, STAGE_A_CFO_GRID)
    assert not stage_a.detected
    assert "peak-to-floor" in stage_a.reason

    stage_a2, _ = spike.analyse(samples, SAMPLE_RATE)
    assert stage_a2.detected, stage_a2.reason
    assert stage_a2.best_cfo_hz == pytest.approx(offset_hz)
    assert stage_a2.measured_period_chips == CHIPS_PER_SLOT
    # The search is worth most of what the offset cost. See
    # test_fifty_kilohertz_offset_destroys_the_correlation_peak for why this
    # is ~9 dB and not the 21.7 dB of coherent gain the offset destroys.
    assert stage_a2.cfo_gain_db > 6.0


def test_cfo_search_is_free_when_the_capture_is_on_tune() -> None:
    """On an on-raster carrier the search must report ~0 Hz and buy ~nothing.

    Otherwise the wider grid would be manufacturing gain out of noise, and a
    detection at a large offset would mean nothing. This is the guard on the
    guard.
    """
    result, _ = spike.analyse(synth_wcdma(n_slots=60, snr_db=10.0), SAMPLE_RATE)
    assert result.detected, result.reason
    assert abs(result.best_cfo_hz) <= spike._CFO_SEARCH_STEP_HZ
    assert result.cfo_gain_db < 1.0


def test_wide_search_does_not_manufacture_a_detection_from_noise() -> None:
    """61 hypotheses times 9 sequences is a lot of maxima to take.

    The concern the widened grid raises is selection bias: a bigger search
    finds a bigger maximum in pure noise too. The surrogates get the same
    grid precisely so the *margin* is unbiased, and this asserts the result --
    noise must stay under every gate with the production grid, not only with
    the short one.
    """
    for seed in (7, 99):
        result, _ = spike.analyse(synth_noise(n_slots=60, seed=seed), SAMPLE_RATE)
        assert not result.detected
        assert result.psc_specificity_db < spike.GATE_PSC_SPECIFICITY_DB


def test_rotating_the_reference_matches_rotating_the_signal() -> None:
    """correlate() applies the CFO to the reference; prove that is equivalent.

    The identity is in correlate()'s docstring; this checks the code actually
    implements it, since the speedup it buys is what makes giving the
    surrogates a full CFO search affordable.
    """
    samples = synth_wcdma(n_slots=4, snr_db=10.0)
    x = spike.prepare_signal(samples)
    reference = spike.psc_samples(SPS)
    cfo = 37_000.0

    via_reference = spike.correlate(x, reference, cfo, SAMPLE_RATE)

    n = np.arange(x.size, dtype=np.float64)
    rotated_signal = (x * np.exp(-2j * np.pi * cfo * n / SAMPLE_RATE)).astype(
        np.complex64
    )
    via_signal = spike.correlate(rotated_signal, reference, 0.0, SAMPLE_RATE)

    scale = np.median(via_signal)
    assert np.allclose(via_reference / scale, via_signal / scale, atol=2e-3)


def test_correlate_batch_matches_correlate_exactly() -> None:
    """M16 task 6: the shared-FFT batch path search_cfo/best_surrogate use
    must reproduce correlate()'s own untouched fftconvolve path bit for bit,
    not just closely -- docs/SURVEY.md §4.9 named the per-hypothesis
    fftconvolve as the WCDMA classifier's dominant cost, and the fix shares
    one FFT of `x` across every (CFO, sequence) hypothesis instead of
    computing it 45 times. `_correlate_batch` was built by replaying
    scipy.signal.fftconvolve's own complex-input algorithm rather than
    approximating it, so equality is expected to be exact, not merely close.
    """
    rng = np.random.default_rng(1234)
    x = (
        rng.standard_normal(SAMPLE_RATE_WINDOW_SAMPLES)
        + 1j * rng.standard_normal(SAMPLE_RATE_WINDOW_SAMPLES)
    ).astype(np.complex64)
    reference = spike.psc_samples(SPS)
    grid = np.array([-4_000.0, -2_000.0, 0.0, 2_000.0, 4_000.0])

    expected = [spike.correlate(x, reference, float(c), SAMPLE_RATE) for c in grid]

    len_matched = reference.size
    full_len = x.size + len_matched - 1
    fshape = spike.sp_fft.next_fast_len(full_len, False)
    signal_spectrum = spike.sp_fft.fft(x, n=fshape)
    actual = spike._correlate_batch(
        x, reference, grid, SAMPLE_RATE, signal_spectrum, fshape, full_len, len_matched
    )

    for e, a in zip(expected, actual):
        assert np.array_equal(e, a)


def test_kernel_fft_cache_is_bounded_and_uncached_kernels_are_identical() -> None:
    """docs/MEMORY_INVESTIGATION_20260922.md: the kernel cache retained every
    full-length spectrum for the life of the process -- 6.6 GiB per process
    for the 61-point default grid -- which exhausted host memory once many
    workers held a copy. It must now stop admitting at its byte budget, keep
    what it already holds, and return exactly the same spectrum for a kernel
    it declined to store as for one it cached.
    """
    reference = spike.psc_samples(SPS)
    fshape = 4096
    one = spike.sp_fft.fft(spike._matched_kernel(reference, 0.0, SAMPLE_RATE), n=fshape)
    cache = spike._KernelFftCache(max_bytes=2 * one.nbytes)
    unbounded = spike._KernelFftCache(max_bytes=1 << 40)

    grid = [-4_000.0, -2_000.0, 0.0, 2_000.0, 4_000.0]
    for cfo in grid:
        got = cache.get(reference, cfo, SAMPLE_RATE, fshape)
        assert np.array_equal(got, unbounded.get(reference, cfo, SAMPLE_RATE, fshape))

    assert len(cache._cache) == 2
    assert cache.nbytes == 2 * one.nbytes <= cache.max_bytes
    assert len(unbounded._cache) == len(grid)
    # A second pass hits the two admitted entries and recomputes the rest.
    for cfo in grid:
        assert np.array_equal(
            cache.get(reference, cfo, SAMPLE_RATE, fshape),
            unbounded.get(reference, cfo, SAMPLE_RATE, fshape),
        )
    assert len(cache._cache) == 2


def test_default_kernel_fft_cache_holds_stage_c_grid() -> None:
    """The default budget must keep Stage C's whole 45-kernel set (5 CFOs x
    PSC + 8 surrogates, 0.644 GiB at the production window) resident, or the
    M16 task 6 speed-up is silently lost."""
    fshape = 1_920_800  # measured: Stage C's WCDMA_WINDOW_S at WCDMA_SUBBAND_RATE_HZ
    entry_bytes = fshape * np.dtype(np.complex64).itemsize
    assert 45 * entry_bytes <= spike._KERNEL_FFT_CACHE.max_bytes
    assert 549 * entry_bytes > spike._KERNEL_FFT_CACHE.max_bytes


def test_search_cfo_and_best_surrogate_unchanged_by_the_shared_fft_rewrite() -> None:
    """search_cfo/best_surrogate's *public* return values -- not just the
    underlying correlation arrays -- must be identical after the M16 task 6
    rewrite. Compares against a hand-built reference implementation using
    the pre-rewrite algorithm (correlate() called once per hypothesis, which
    itself was not touched) so this test would fail if the rewrite silently
    changed a result rather than only its cost.
    """
    samples = synth_wcdma(n_slots=60, snr_db=8.0)
    x = spike.prepare_signal(samples)
    grid = np.array([-4_000.0, -2_000.0, 0.0, 2_000.0, 4_000.0])

    def reference_search_cfo(x, reference, sps, fs, cfo_grid):
        slot_samples = spike.CHIPS_PER_SLOT * sps
        best = None
        for cfo in cfo_grid:
            corr = spike.correlate(x, reference, float(cfo), fs)
            snr = spike.fold_snr_at_period(corr, slot_samples)
            if best is None or snr > best[1]:
                best = (float(cfo), snr, corr)
        return best

    def reference_best_surrogate(x, sps, fs, n_surrogates, cfo_grid):
        best_snr, best_cfo = float("-inf"), 0.0
        for reference in spike.surrogate_references(sps, n_surrogates):
            cfo, snr, _ = reference_search_cfo(x, reference, sps, fs, cfo_grid)
            if snr > best_snr:
                best_snr, best_cfo = snr, cfo
        return best_snr, best_cfo

    exp_cfo, exp_snr, exp_corr = reference_search_cfo(
        x, spike.psc_samples(SPS), SPS, SAMPLE_RATE, grid
    )
    act_cfo, act_snr, act_corr = spike.search_cfo(
        x, spike.psc_samples(SPS), SPS, SAMPLE_RATE, grid
    )
    assert act_cfo == exp_cfo
    assert act_snr == exp_snr
    assert np.array_equal(act_corr, exp_corr)

    exp_surr = reference_best_surrogate(x, SPS, SAMPLE_RATE, 8, grid)
    act_surr = spike.best_surrogate(x, SPS, SAMPLE_RATE, 8, grid)
    assert act_surr == exp_surr


def test_describe_raster_flags_an_off_raster_catalogue_centre(tmp_path) -> None:
    """The tool must say so on every run, not only when someone goes looking."""
    import json

    meta = {
        "global": {
            "ota:actual_sample_rate_hz": 7_680_000.0,
            "ota:requested_sample_rate_hz": 7_680_000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 8",
            "ota:receiver_mode": "raw",
            "ota:sample_count": 0,
            "cellscan:iq_deleted": True,
            "cellscan:iq_deleted_at": "2000-01-01T00:00:00Z",
            "cellscan:iq_sha256": "n/a",
            "cellscan:iq_bytes": 0,
        },
        "captures": [
            {"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 2_144_350_000.0}
        ],
        "annotations": [
            {
                "ota:quality_passed": True,
                "ota:dropped_sample_count": 0,
                "ota:stream_unstable": False,
            }
        ],
    }
    meta_path = tmp_path / "off.sigmf-meta"
    meta_path.write_text(json.dumps(meta))

    text = spike.describe_raster(meta_path)
    assert "OFF the 200 kHz raster" in text
    assert "UARFCN 10722" in text
    assert "2144.400 MHz" in text
