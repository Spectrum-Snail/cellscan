# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage 0 — the Welch PSD and the tile PSD file format.

No hardware. The synthetic cases pin the estimator's calibration (a full-scale
tone reads 0 dBFS, a tone lands in the right bin, the noise floor is stable);
the generated-tile cases pin the file format.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cellscan.survey.band_plan import SURVEY_SAMPLE_RATE_HZ
from cellscan.survey.psd import (
    DEFAULT_NPERSEG,
    PSD_FORMAT_VERSION,
    PSD_FORMAT_VERSION_NO_MAX,
    DEFAULT_OVERLAP_FRACTION,
    DEFAULT_WINDOW,
    PsdMetadata,
    TilePsd,
    equivalent_noise_bandwidth_hz,
    read_tile_psd,
    to_dbfs,
    welch_psd,
    welch_psd_from_file,
    write_tile_psd,
)

FS = 1_000_000.0
N = 4096


def _tone(freq_hz: float, n: int, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(n) / FS
    return amplitude * np.exp(2j * np.pi * freq_hz * t)


# --- calibration ------------------------------------------------------------


def test_full_scale_tone_on_a_bin_centre_reads_0_dbfs():
    """The coherent-gain normalisation, which is what makes dBFS mean dBFS."""
    bin_hz = FS / N
    freq, power, n_seg, _ = welch_psd(_tone(10 * bin_hz, 16 * N), FS, nperseg=N)
    assert to_dbfs(power).max() == pytest.approx(0.0, abs=0.01)
    assert n_seg == 31


def test_tone_lands_in_the_bin_it_should():
    bin_hz = FS / N
    freq, power, _, _ = welch_psd(_tone(-137 * bin_hz, 16 * N), FS, nperseg=N)
    assert freq[int(np.argmax(power))] == pytest.approx(-137 * bin_hz, abs=1e-6)


def test_frequency_axis_is_ascending_and_spans_the_rate():
    freq, power, _, _ = welch_psd(_tone(0.0, 16 * N), FS, nperseg=N)
    assert freq.size == power.size == N
    assert np.all(np.diff(freq) > 0)
    assert freq[0] == pytest.approx(-FS / 2)
    assert freq[-1] == pytest.approx(FS / 2 - FS / N)


def test_hann_sidelobes_keep_a_strong_tone_from_flooding_the_band():
    """Why the window is not rectangular: Stage A's percentile floor depends
    on a loud carrier not raising the apparent floor across the whole tile."""
    bin_hz = FS / N
    _, power, _, _ = welch_psd(_tone(10 * bin_hz, 16 * N), FS, nperseg=N)
    db = to_dbfs(power)
    far = np.abs(np.arange(N) - int(np.argmax(power))) > 50
    assert db[far].max() < -80.0


def test_noise_floor_estimate_is_stable_across_realisations():
    rng = np.random.default_rng(20260827)
    medians = []
    for _ in range(4):
        noise = (rng.standard_normal(64 * N) + 1j * rng.standard_normal(64 * N)) / 2
        _, power, _, _ = welch_psd(noise, FS, nperseg=N)
        medians.append(float(np.median(to_dbfs(power))))
    assert max(medians) - min(medians) < 0.2


@pytest.mark.requires_ota_backend
def test_equivalent_noise_bandwidth_is_1_5_bins_for_hann():
    resolution = SURVEY_SAMPLE_RATE_HZ / DEFAULT_NPERSEG
    assert resolution == 1875.0
    enbw = equivalent_noise_bandwidth_hz(SURVEY_SAMPLE_RATE_HZ, DEFAULT_NPERSEG)
    assert enbw == pytest.approx(1.5 * resolution, rel=1e-4)


def test_to_dbfs_floors_an_empty_bin_instead_of_returning_nan():
    db = to_dbfs(np.array([0.0, 1.0]))
    assert np.isfinite(db).all()
    assert db[1] == pytest.approx(0.0)


def test_unsupported_window_raises():
    with pytest.raises(ValueError, match="hann"):
        welch_psd(_tone(0.0, 16 * N), FS, nperseg=N, window="blackman")


def test_buffer_shorter_than_one_segment_raises():
    with pytest.raises(ValueError, match="fewer than one"):
        welch_psd(_tone(0.0, N // 2), FS, nperseg=N)


# --- the streaming reader agrees with the in-memory one ---------------------


def test_file_and_buffer_paths_agree(tmp_path):
    """`welch_psd_from_file` exists only to bound memory; it must not change
    the answer."""
    rng = np.random.default_rng(7)
    samples = (rng.standard_normal(40 * N) + 1j * rng.standard_normal(40 * N)) / 2
    samples[: 40 * N] += _tone(123_456.0, 40 * N, 0.3)

    path = tmp_path / "x.sigmf-data"
    interleaved = np.empty(2 * samples.size, dtype=np.float32)
    interleaved[0::2] = samples.real
    interleaved[1::2] = samples.imag
    path.write_bytes(interleaved.tobytes())

    f_mem, p_mem, n_mem, m_mem = welch_psd(samples, FS, nperseg=N)
    f_file, p_file, n_file, m_file = welch_psd_from_file(path, FS, nperseg=N)

    assert n_file == n_mem
    np.testing.assert_allclose(f_file, f_mem)
    np.testing.assert_allclose(to_dbfs(p_file), to_dbfs(p_mem), atol=1e-3)
    # ...and the batched max-hold must agree with the unbatched one too.
    np.testing.assert_allclose(to_dbfs(m_file), to_dbfs(m_mem), atol=1e-3)


# --- the file format --------------------------------------------------------


def _meta(**overrides) -> PsdMetadata:
    base = dict(
        sweep_id="SWEEPTEST",
        tile_index=3,
        centre_hz=1_840_000_000.0,
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ,
        gain_db=45.0,
        timestamp_utc="2026-08-27T08:24:00Z",
        resolution_hz=1875.0,
        nperseg=DEFAULT_NPERSEG,
        window=DEFAULT_WINDOW,
        overlap_fraction=DEFAULT_OVERLAP_FRACTION,
        n_segments=1874,
        dwell_s=0.5,
        equivalent_noise_bandwidth_hz=2812.5,
    )
    base.update(overrides)
    return PsdMetadata(**base)


def test_round_trip(tmp_path):
    psd = TilePsd(
        freq_hz=np.linspace(-1e6, 1e6, 128),
        psd_dbfs=np.linspace(-120.0, -60.0, 128, dtype=np.float32),
        meta=_meta(),
    )
    path = write_tile_psd(tmp_path / "tile_003.npz", psd)
    back = read_tile_psd(path)
    np.testing.assert_allclose(back.freq_hz, psd.freq_hz)
    np.testing.assert_allclose(back.psd_dbfs, psd.psd_dbfs)
    assert back.meta == psd.meta


def test_a_rejected_tile_still_writes_a_psd(tmp_path):
    """Gate 0: a quality-gate rejection is a recorded outcome, not an
    exception. The PSD must exist and must say so."""
    psd = TilePsd(
        freq_hz=np.zeros(4),
        psd_dbfs=np.zeros(4, dtype=np.float32),
        meta=_meta(quality_passed=False,
                   rejection_reason="ota:quality_passed is false"),
    )
    back = read_tile_psd(write_tile_psd(tmp_path / "t.npz", psd))
    assert back.meta.quality_passed is False
    assert "quality_passed" in back.meta.rejection_reason


def test_power_is_never_claimed_calibrated(tmp_path):
    """docs/ROADMAP.md M15: reflevel = -gain_db is a convention, not a
    calibration, and nothing in this project may say otherwise."""
    assert _meta().power_calibrated is False



def test_the_file_is_readable_with_numpy_alone(tmp_path):
    """No cellscan import, no hardware -- the requirement for later stages."""
    write_tile_psd(tmp_path / "t.npz", TilePsd(
        freq_hz=np.arange(4, dtype=np.float64),
        psd_dbfs=np.arange(4, dtype=np.float32),
        meta=_meta(),
    ))
    with np.load(tmp_path / "t.npz", allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        assert meta["centre_hz"] == 1_840_000_000.0
        assert meta["gain_db"] == 45.0
        assert meta["resolution_hz"] == 1875.0
        assert meta["sweep_id"] == "SWEEPTEST"
        assert npz["psd_dbfs"].dtype == np.float32


# --- generated fixtures (format 1.0 and 1.1) ---------------------------------


def _generated_tile(tmp_path, *, with_max: bool, name: str = "tile_000.npz"):
    """A noise floor plus two tones, written through the module's own writer."""
    rng = np.random.default_rng(5)
    nperseg = DEFAULT_NPERSEG
    meta = _meta(
        nperseg=nperseg, n_segments=1874,
        resolution_hz=SURVEY_SAMPLE_RATE_HZ / nperseg,
        psd_format_version=PSD_FORMAT_VERSION if with_max else PSD_FORMAT_VERSION_NO_MAX,
    )
    freq = meta.centre_hz + (np.arange(nperseg) - nperseg // 2) * meta.resolution_hz
    mean = -110.0 + rng.normal(0.0, 0.5, nperseg)
    mean[nperseg // 3] = -40.0
    mean[2 * nperseg // 3] = -55.0
    mean = np.minimum(mean, -1.0).astype(np.float32)
    peak = None
    if with_max:
        peak = np.minimum(mean + 3.0 + np.abs(rng.normal(0.0, 0.5, nperseg)), -0.5).astype(np.float32)
    path = write_tile_psd(
        tmp_path / name,
        TilePsd(freq_hz=freq, psd_dbfs=mean, psd_dbfs_max=peak, meta=meta),
    )
    return path


def test_power_is_never_claimed_calibrated_generated(tmp_path):
    assert read_tile_psd(_generated_tile(tmp_path, with_max=False)).meta.power_calibrated is False


def test_generated_tile_is_self_describing_and_self_consistent(tmp_path):
    psd = read_tile_psd(_generated_tile(tmp_path, with_max=False))
    m = psd.meta
    assert psd.freq_hz.size == psd.psd_dbfs.size == m.nperseg
    assert m.resolution_hz == pytest.approx(m.sample_rate_hz / m.nperseg)
    assert psd.freq_hz[0] < m.centre_hz < psd.freq_hz[-1]
    assert np.all(np.diff(psd.freq_hz) > 0)
    assert m.sample_rate_hz == SURVEY_SAMPLE_RATE_HZ
    assert m.n_segments > 500
    assert m.timestamp_utc and m.sweep_id
    assert np.isfinite(psd.psd_dbfs).all()
    assert psd.psd_dbfs.max() <= 0.0


def test_no_iq_is_written_alongside_a_psd(tmp_path):
    _generated_tile(tmp_path, with_max=False)
    assert not list(tmp_path.glob("*.sigmf-data"))


def test_format_1_0_tile_has_no_max_hold_and_still_reads(tmp_path):
    psd = read_tile_psd(_generated_tile(tmp_path, with_max=False))
    assert psd.meta.psd_format_version == PSD_FORMAT_VERSION_NO_MAX
    assert psd.psd_dbfs_max is None
    assert psd.freq_hz.size == psd.psd_dbfs.size == psd.meta.nperseg


def test_format_1_1_max_hold_is_populated_and_sane(tmp_path):
    psd = read_tile_psd(_generated_tile(tmp_path, with_max=True))
    assert psd.meta.psd_format_version == PSD_FORMAT_VERSION
    peak = psd.psd_dbfs_max
    assert peak is not None and peak.dtype == np.float32
    assert peak.shape == psd.psd_dbfs.shape == psd.freq_hz.shape
    assert np.isfinite(peak).all()
    assert np.all(peak >= psd.psd_dbfs)
    assert peak.max() <= 0.0
    assert float(np.median(peak - psd.psd_dbfs)) > 1.0


#
# The live-sweep confirmation of these properties on real air is
# tests/test_survey_psd_max_hold_hardware.py; everything below runs with no
# hardware.


def test_max_hold_is_never_below_the_mean_at_any_bin():
    """The defining property. A per-bin maximum over the same segments the
    mean averages cannot be smaller than that mean at any bin -- if it ever
    is, the two traces did not come from the same segments."""
    rng = np.random.default_rng(11)
    samples = (rng.standard_normal(64 * N) + 1j * rng.standard_normal(64 * N)) / 2
    samples += _tone(37 * FS / N, 64 * N, 0.4)
    _, mean, n_seg, peak = welch_psd(samples, FS, nperseg=N)
    assert n_seg > 1
    assert np.all(peak >= mean)


def test_max_hold_sees_a_burst_the_mean_averages_away():
    """Why the field exists: an idle LTE/NR carrier transmits for a small
    fraction of the dwell, and the mean divides that energy by every segment
    while the max keeps it. Documented gap in docs/SURVEY.md §1.8."""
    n = 64 * N
    rng = np.random.default_rng(3)
    samples = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-3
    # One ~2 % duty-cycle burst, well away from DC.
    burst = slice(0, n // 50)
    samples[burst] += _tone(300 * FS / N, n, 0.5)[burst]

    _, mean, _, peak = welch_psd(samples, FS, nperseg=N)
    mean_db, peak_db = to_dbfs(mean), to_dbfs(peak)
    carrier = int(np.argmax(peak_db))
    floor = float(np.median(mean_db))
    assert peak_db[carrier] - mean_db[carrier] > 10.0
    assert peak_db[carrier] - floor > 20.0


def test_a_constant_tone_reads_the_same_in_both_traces():
    """The converse: with nothing bursty in the buffer the max-hold must not
    invent headroom, so a steady carrier's two traces agree closely."""
    _, mean, _, peak = welch_psd(_tone(10 * FS / N, 64 * N), FS, nperseg=N)
    bin_index = int(np.argmax(mean))
    assert to_dbfs(peak)[bin_index] == pytest.approx(
        to_dbfs(mean)[bin_index], abs=0.01
    )


def test_max_hold_round_trips_and_is_readable_with_numpy_alone(tmp_path):
    psd = TilePsd(
        freq_hz=np.linspace(-1e6, 1e6, 128),
        psd_dbfs=np.linspace(-120.0, -60.0, 128, dtype=np.float32),
        psd_dbfs_max=np.linspace(-110.0, -50.0, 128, dtype=np.float32),
        meta=_meta(),
    )
    path = write_tile_psd(tmp_path / "tile_003.npz", psd)
    back = read_tile_psd(path)
    np.testing.assert_allclose(back.psd_dbfs_max, psd.psd_dbfs_max)
    assert back.meta.psd_format_version == PSD_FORMAT_VERSION
    with np.load(path, allow_pickle=False) as npz:
        assert npz["psd_dbfs_max"].dtype == np.float32
        assert json.loads(str(npz["meta"]))["psd_format_version"] == PSD_FORMAT_VERSION


def test_a_file_written_without_a_max_hold_carries_no_empty_stand_in(tmp_path):
    """CLAUDE.md rule 8: absent is absent, not a zero-filled array."""
    path = write_tile_psd(tmp_path / "t.npz", TilePsd(
        freq_hz=np.arange(4, dtype=np.float64),
        psd_dbfs=np.arange(4, dtype=np.float32),
        meta=_meta(),
    ))
    with np.load(path, allow_pickle=False) as npz:
        assert "psd_dbfs_max" not in npz.files
    assert read_tile_psd(path).psd_dbfs_max is None
