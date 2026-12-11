# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage A — noise floor, occupancy mask, and the false-alarm accounting.

No hardware. Everything here runs against synthetic arrays. The assertions
about a real sweep's committed masks are in tests/private/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cellscan.survey.band_plan import TILE_PASSBAND_HZ
from cellscan.survey.noise_floor import (
    DESIGN_PFA,
    NoiseFloor,
    design_margin_db,
    design_pfa_for_margin,
    measure_effective_averages,
    os_cfar_floor,
    percentile_floor,
)
from cellscan.survey.occupancy import (
    CLOCK_SPUR_FUNDAMENTAL_HZ,
    DC_EXCLUSION_HALFWIDTH_HZ,
    DEFAULT_DILATE_HZ,
    TILE_TRIM_HZ,
    OccupancyMask,
    OccupiedBlock,
    artefact_mask,
    count_false_alarms,
    dilate_blocks,
    evaluation_mask,
    image_frequency_hz,
    is_clock_spur,
    occupancy_mask,
    read_occupancy_mask,
    segment_blocks,
    trim_mask,
    write_occupancy_mask,
)
from cellscan.survey.psd import read_tile_psd


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------


def _flat_tile(n_bins: int = 4096, floor_dbfs: float = -140.0, seed: int = 0):
    """A synthetic tile: flat floor, realistic per-bin fluctuation, no signal.

    The fluctuation matches the survey's own Welch estimate -- ~1800 effective
    averages puts a noise bin's standard deviation near 0.1 dB.
    """
    rng = np.random.default_rng(seed)
    freq = np.arange(n_bins, dtype=np.float64) * 1875.0
    psd = floor_dbfs + rng.normal(0.0, 0.1, n_bins)
    return freq, psd


def _add_carrier(psd, freq, centre_hz, width_hz, level_db):
    band = np.abs(freq - centre_hz) <= width_hz / 2.0
    out = psd.copy()
    out[band] += level_db
    return out


# ---------------------------------------------------------------------------
# Noise floor — percentile
# ---------------------------------------------------------------------------


def test_percentile_floor_finds_a_flat_floor():
    freq, psd = _flat_tile()
    floor = percentile_floor(psd, percentile=15.0)
    assert floor.method == "percentile"
    assert not floor.is_per_bin
    assert float(floor.floor_dbfs) == pytest.approx(-140.0, abs=0.2)


def test_percentile_floor_survives_contiguous_occupancy():
    """The property CA-CFAR does not have, and the reason for this estimator.

    Eighty per cent of the tile is one contiguous carrier 40 dB up. The 15th
    percentile still reads the floor.
    """
    freq, psd = _flat_tile()
    occupied = _add_carrier(psd, freq, freq[int(0.6 * freq.size)],
                            0.8 * freq[-1], 40.0)
    floor = percentile_floor(occupied, percentile=15.0)
    assert float(floor.floor_dbfs) == pytest.approx(-140.0, abs=0.3)


def test_percentile_floor_breaks_down_above_its_stated_limit():
    """Documented, not hidden: q = 15 fails once occupancy passes ~85 %."""
    freq, psd = _flat_tile()
    occupied = _add_carrier(psd, freq, freq[freq.size // 2], 0.95 * freq[-1], 40.0)
    floor = percentile_floor(occupied, percentile=15.0)
    assert float(floor.floor_dbfs) > -110.0


def test_percentile_floor_honours_exclude():
    freq, psd = _flat_tile()
    psd[100] = -50.0          # a spur that must not vote
    exclude = np.zeros(psd.size, dtype=bool)
    exclude[100] = True
    floor = percentile_floor(psd, exclude=exclude)
    assert floor.n_bins_excluded == 1
    assert float(floor.floor_dbfs) == pytest.approx(-140.0, abs=0.2)


def test_percentile_floor_rejects_a_bad_percentile():
    _, psd = _flat_tile()
    with pytest.raises(ValueError):
        percentile_floor(psd, percentile=0.0)


def test_percentile_floor_raises_when_everything_is_excluded():
    _, psd = _flat_tile()
    with pytest.raises(ValueError, match="every bin was excluded"):
        percentile_floor(psd, exclude=np.ones(psd.size, dtype=bool))


# ---------------------------------------------------------------------------
# Noise floor — OS-CFAR
# ---------------------------------------------------------------------------


def test_os_cfar_floor_tracks_a_tilted_passband():
    """The property the scalar percentile does not have."""
    n = 4096
    freq = np.arange(n, dtype=np.float64) * 1875.0
    tilt = np.linspace(-6.0, 6.0, n)
    rng = np.random.default_rng(1)
    psd = -140.0 + tilt + rng.normal(0.0, 0.1, n)
    floor = os_cfar_floor(psd, guard_bins=32, train_bins=128, rank_fraction=0.10)
    assert floor.is_per_bin
    mid = slice(512, n - 512)
    assert np.allclose(floor.floor_dbfs[mid], (-140.0 + tilt)[mid], atol=1.5)


def test_os_cfar_low_order_statistic_beats_the_mean_under_occupancy():
    """docs/ROADMAP.md M15 design decision 1, as an executable statement.

    A cell under test sits in a gap between two strong carriers. The
    cell-averaging estimate a CA-CFAR would form from the same training cells
    is dragged up to the carriers; the low order statistic is not.
    """
    n = 4096
    freq = np.arange(n, dtype=np.float64) * 1875.0
    rng = np.random.default_rng(2)
    psd = -140.0 + rng.normal(0.0, 0.1, n)
    cut = n // 2
    # Two carriers filling most of the training window either side.
    psd[cut - 400:cut - 60] += 40.0
    psd[cut + 60:cut + 400] += 40.0

    floor = os_cfar_floor(psd, guard_bins=48, train_bins=400, rank_fraction=0.10)
    ca_cfar_equivalent = np.mean(
        np.concatenate((psd[cut - 448:cut - 48], psd[cut + 49:cut + 449]))
    )

    assert floor.floor_dbfs[cut] == pytest.approx(-140.0, abs=1.0)
    assert ca_cfar_equivalent > -110.0          # inflated by the neighbours
    assert ca_cfar_equivalent - floor.floor_dbfs[cut] > 25.0


def test_os_cfar_exclude_keeps_a_skirt_out_of_the_training_set():
    """Without it the low order statistic takes the anti-alias skirt as floor."""
    n = 4096
    freq = np.arange(n, dtype=np.float64) * 1875.0
    rng = np.random.default_rng(3)
    psd = -140.0 + rng.normal(0.0, 0.1, n)
    psd[:400] -= 15.0                            # the skirt
    psd[-400:] -= 15.0
    exclude = np.zeros(n, dtype=bool)
    exclude[:400] = exclude[-400:] = True

    naive = os_cfar_floor(psd, guard_bins=32, train_bins=300, rank_fraction=0.10)
    guarded = os_cfar_floor(psd, guard_bins=32, train_bins=300,
                            rank_fraction=0.10, exclude=exclude)

    probe = 500                                  # just inside the good region
    assert naive.floor_dbfs[probe] < -150.0      # reads the skirt
    assert guarded.floor_dbfs[probe] == pytest.approx(-140.0, abs=0.5)


def test_os_cfar_raises_when_an_evaluated_bin_has_no_training_cell():
    n = 4096
    rng = np.random.default_rng(4)
    psd = -140.0 + rng.normal(0.0, 0.1, n)
    exclude = np.ones(n, dtype=bool)
    exclude[2048] = False                        # the one bin we evaluate
    with pytest.raises(ValueError, match="no unexcluded training cell"):
        os_cfar_floor(psd, guard_bins=8, train_bins=64,
                      rank_fraction=0.10, exclude=exclude)


def test_os_cfar_rejects_a_window_wider_than_the_tile():
    _, psd = _flat_tile(n_bins=256)
    with pytest.raises(ValueError, match="too short"):
        os_cfar_floor(psd, guard_bins=100, train_bins=100)


# ---------------------------------------------------------------------------
# The designed false-alarm rate
# ---------------------------------------------------------------------------


def test_design_margin_and_pfa_are_inverses():
    for n_eff in (16.0, 256.0, 1800.0):
        margin = design_margin_db(n_eff, DESIGN_PFA)
        assert design_pfa_for_margin(n_eff, margin) == pytest.approx(
            DESIGN_PFA, rel=1e-6
        )


def test_design_margin_shrinks_as_averaging_grows():
    assert design_margin_db(16.0) > design_margin_db(256.0) > design_margin_db(1800.0)


def test_design_margin_at_the_survey_averaging_is_under_a_decibel():
    """The whole reason Stage A's measured rate is the one that counts.

    At ~1800 effective averages the ideal-noise model asks for less than half
    a decibel of margin -- far less than the receiver's own residual passband
    ripple. docs/SURVEY.md §2.
    """
    assert design_margin_db(1794.0, 1e-4) < 0.5


def test_measured_effective_averages_is_close_to_but_below_the_segment_count():
    """50 %-overlapped Hann segments are correlated, so n_eff < n_segments."""
    ratio = measure_effective_averages(200, trials=6, seed=7) / 200.0
    assert 0.85 < ratio < 1.0


# ---------------------------------------------------------------------------
# Masks — artefacts and trimming
# ---------------------------------------------------------------------------


def test_artefact_mask_covers_only_the_tile_centre():
    freq = np.linspace(1000e6 - 25e6, 1000e6 + 25e6, 4096)
    mask = artefact_mask(freq, 1000e6)
    assert mask.any()
    assert np.all(np.abs(freq[mask] - 1000e6) <= DC_EXCLUSION_HALFWIDTH_HZ)
    assert not mask[0] and not mask[-1]


def test_trim_is_derived_from_the_tile_plan_overlap():
    """Trimming must cost no coverage: it is exactly half the tile overlap."""
    assert TILE_TRIM_HZ == pytest.approx(TILE_PASSBAND_HZ * 0.20 / 2.0)
    freq = np.linspace(1000e6 - 25e6, 1000e6 + 25e6, 8192)
    mask = trim_mask(freq, 1000e6)
    kept = freq[~mask]
    assert kept.max() - kept.min() == pytest.approx(
        TILE_PASSBAND_HZ - 2 * TILE_TRIM_HZ, rel=1e-3
    )


def test_evaluation_mask_is_the_union_of_both():
    freq = np.linspace(1000e6 - 25e6, 1000e6 + 25e6, 8192)
    expected = artefact_mask(freq, 1000e6) | trim_mask(freq, 1000e6)
    assert np.array_equal(evaluation_mask(freq, 1000e6), expected)


def test_image_frequency_mirrors_about_the_tile_centre():
    assert image_frequency_hz(1860.4e6, 1855.4e6) == pytest.approx(1850.4e6)
    assert image_frequency_hz(1850.4e6, 1855.4e6) == pytest.approx(1860.4e6)


def test_clock_spur_recognises_synthetic_harmonics():
    fundamental = 10e6
    for offset in (-750., 0., 750.):
        assert is_clock_spur(90 * fundamental + offset, fundamental_hz=fundamental, tolerance_hz=1000.)
    assert not is_clock_spur(90 * fundamental + 1500., fundamental_hz=fundamental, tolerance_hz=1000.)


@pytest.mark.requires_ota_backend
def test_clock_spur_fundamental_divides_the_survey_sample_rate():
    from cellscan.survey.band_plan import SURVEY_SAMPLE_RATE_HZ
    assert SURVEY_SAMPLE_RATE_HZ % CLOCK_SPUR_FUNDAMENTAL_HZ == 0


# ---------------------------------------------------------------------------
# Masks — thresholding and segmentation
# ---------------------------------------------------------------------------


def test_occupancy_mask_finds_a_synthetic_carrier():
    freq, psd = _flat_tile()
    centre = float(freq[2048])
    psd = _add_carrier(psd, freq, centre, 200e3, 30.0)
    floor = percentile_floor(psd)
    mask = occupancy_mask(freq, psd, floor, margin_db=6.0)
    assert len(mask.blocks) == 1
    block = mask.blocks[0]
    assert block.low_hz == pytest.approx(centre - 100e3, abs=4000.0)
    assert block.high_hz == pytest.approx(centre + 100e3, abs=4000.0)
    assert block.peak_over_floor_db == pytest.approx(30.0, abs=1.0)


def test_adjacent_carriers_merge_into_one_block():
    """Expected behaviour, and Stage B's problem -- not a bug to tune away.

    docs/ROADMAP.md M15 design decision 2: an occupancy mask gives blobs, and
    a blob's centroid is not a legal channel centre.
    """
    freq, psd = _flat_tile()
    a, b = float(freq[2000]), float(freq[2100])
    psd = _add_carrier(psd, freq, a, 200e3, 30.0)
    psd = _add_carrier(psd, freq, b, 200e3, 30.0)
    mask = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0)
    assert len(mask.blocks) == 1
    assert mask.blocks[0].width_hz > 200e3


def test_a_real_gap_is_not_closed():
    freq, psd = _flat_tile()
    a, b = float(freq[1000]), float(freq[3000])
    psd = _add_carrier(psd, freq, a, 200e3, 30.0)
    psd = _add_carrier(psd, freq, b, 200e3, 30.0)
    mask = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0)
    assert len(mask.blocks) == 2


def test_gap_closing_bridges_a_single_bin_dropout():
    freq, psd = _flat_tile()
    centre = float(freq[2048])
    psd = _add_carrier(psd, freq, centre, 200e3, 30.0)
    psd[2048] -= 40.0                    # an OFDM DC notch
    mask = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0)
    assert len(mask.blocks) == 1


def test_excluded_bins_are_never_reported_occupied_and_never_counted():
    freq, psd = _flat_tile()
    centre = float(freq[2048])
    psd[2048] += 60.0                    # a DC/LO spur exactly at tile centre
    mask = occupancy_mask(freq, psd, percentile_floor(psd),
                          margin_db=6.0, centre_hz=centre)
    assert not mask.occupied[2048]
    assert mask.excluded[2048]
    assert mask.n_evaluated == mask.n_bins - int(mask.excluded.sum())
    assert mask.n_occupied == 0


def test_the_threshold_is_relative_and_never_absolute():
    """M8's uncalibrated-power finding, as an executable invariant.

    Shifting the whole PSD by 25 dB -- exactly what changing gain does -- must
    not change a single decision. If any absolute dBm or dBFS threshold ever
    creeps into this path, this test fails.
    """
    freq, psd = _flat_tile()
    psd = _add_carrier(psd, freq, float(freq[2048]), 200e3, 30.0)
    a = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0)
    shifted = psd + 25.0
    b = occupancy_mask(freq, shifted, percentile_floor(shifted), margin_db=6.0)
    assert np.array_equal(a.occupied, b.occupied)
    assert [x.low_hz for x in a.blocks] == [x.low_hz for x in b.blocks]


def test_segment_blocks_reports_outer_edges_not_bin_centres():
    freq = np.arange(10, dtype=np.float64) * 1875.0
    occupied = np.zeros(10, dtype=bool)
    occupied[4] = True
    blocks = segment_blocks(freq, occupied, np.full(10, -100.0), np.full(10, -140.0))
    assert len(blocks) == 1
    assert blocks[0].width_hz == pytest.approx(1875.0)
    assert blocks[0].centre_hz == pytest.approx(freq[4])


def test_min_width_filter_drops_only_what_it_is_told_to():
    freq, psd = _flat_tile()
    psd = _add_carrier(psd, freq, float(freq[2048]), 200e3, 30.0)
    psd[500] += 30.0                     # a one-bin spike
    floor = percentile_floor(psd)
    unfiltered = occupancy_mask(freq, psd, floor, margin_db=6.0)
    filtered = occupancy_mask(freq, psd, floor, margin_db=6.0, min_width_hz=50e3)
    assert len(unfiltered.blocks) == 2
    assert len(filtered.blocks) == 1


def test_mask_rejects_mismatched_shapes():
    freq, psd = _flat_tile()
    with pytest.raises(ValueError):
        occupancy_mask(freq, psd[:-1], percentile_floor(psd))


# ---------------------------------------------------------------------------
# False-alarm accounting
# ---------------------------------------------------------------------------


def test_count_false_alarms_sums_over_tiles():
    masks = []
    for seed in range(3):
        freq, psd = _flat_tile(seed=seed)
        masks.append(occupancy_mask(freq, psd, percentile_floor(psd),
                                    margin_db=6.0))
    counts = count_false_alarms(masks)
    assert counts.tiles == 3
    assert counts.bins_evaluated == 3 * freq.size
    assert counts.per_bin_rate == counts.detections / counts.bins_evaluated


# ---------------------------------------------------------------------------
# On-disk round trip
# ---------------------------------------------------------------------------


def test_mask_round_trips_through_disk(tmp_path):
    freq, psd = _flat_tile()
    centre = float(freq[2048])
    psd = _add_carrier(psd, freq, float(freq[1000]), 200e3, 30.0)
    mask = occupancy_mask(freq, psd, percentile_floor(psd),
                          margin_db=6.0, centre_hz=centre,
                          meta={"sweep_id": "TEST", "tile_index": 3})
    path = write_occupancy_mask(tmp_path / "mask_003.npz", mask)
    back = read_occupancy_mask(path)
    assert np.array_equal(back.occupied, mask.occupied)
    assert np.array_equal(back.excluded, mask.excluded)
    assert back.margin_db == mask.margin_db
    assert back.method == mask.method
    assert back.blocks == mask.blocks
    assert back.meta["sweep_id"] == "TEST"


def test_a_written_mask_reads_with_numpy_alone(tmp_path):
    """No cellscan import required to interpret a mask file."""
    freq, psd = _flat_tile()
    mask = occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0,
                          centre_hz=float(freq[2048]))
    path = write_occupancy_mask(tmp_path / "mask_000.npz", mask)
    with np.load(path, allow_pickle=False) as npz:
        occupied = npz["occupied"].astype(bool)
        meta = json.loads(str(npz["meta"]))
    assert occupied.size == freq.size
    assert meta["floor_method"] == "percentile"
    assert meta["margin_db"] == 6.0


def test_generated_control_has_far_fewer_detections_than_a_busy_tile():
    quiet, busy = [], []
    for seed in range(4):
        freq, psd = _flat_tile(seed=seed)
        quiet.append(occupancy_mask(freq, psd, percentile_floor(psd), margin_db=6.0))
        loud = _add_carrier(psd, freq, float(freq[1000]), 400e3, 30.0)
        busy.append(occupancy_mask(freq, loud, percentile_floor(loud), margin_db=6.0))
    assert count_false_alarms(busy).detections > 10 * max(1, count_false_alarms(quiet).detections)


def test_a_synthetic_carrier_is_rediscovered_with_margin_over_the_floor():
    freq, psd = _flat_tile()
    target = float(freq[1500])
    loud = _add_carrier(psd, freq, target, 300e3, 30.0)
    mask = occupancy_mask(freq, loud, percentile_floor(loud), margin_db=6.0)
    hits = [b for b in mask.blocks if b.low_hz <= target <= b.high_hz]
    assert hits and max(b.peak_over_floor_db for b in hits) > 10.0


def test_stage_a_does_not_read_the_catalogue():
    """docs/ROADMAP.md M15 design decision 6, enforced in the repository.

    Naming the catalogue in prose -- to say it is deliberately not read -- is
    fine, so the check is over *executable* string constants: any literal that
    is not a docstring. A path opened at runtime would be one of those.
    """
    import ast

    root = Path(__file__).resolve().parents[1]
    for path in list((root / "cellscan" / "survey").rglob("*.py")) + [
        root / "tools" / "survey_occupancy.py"
    ]:
        tree = ast.parse(path.read_text())
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in docstrings):
                assert "channel_catalogue" not in node.value, (path, node.value)




def _block(low_hz, high_hz, peak_dbfs=-50.0, n_bins=10):
    return OccupiedBlock(
        low_hz=low_hz, high_hz=high_hz, peak_hz=0.5 * (low_hz + high_hz),
        peak_dbfs=peak_dbfs, peak_over_floor_db=peak_dbfs + 100.0, n_bins=n_bins,
    )


def test_dilate_blocks_widens_both_edges():
    blocks = [_block(1_000_000.0, 1_100_000.0)]
    out = dilate_blocks(blocks, 10_000_000.0)
    assert len(out) == 1
    assert out[0].low_hz == pytest.approx(1_000_000.0 - 10_000_000.0)
    assert out[0].high_hz == pytest.approx(1_100_000.0 + 10_000_000.0)


def test_dilate_blocks_zero_or_negative_is_a_no_op():
    blocks = [_block(1_000_000.0, 1_100_000.0)]
    out = dilate_blocks(blocks, 0.0)
    assert out == blocks
    out = dilate_blocks(blocks, -5.0)
    assert out == blocks


def test_dilate_blocks_merges_overlapping_results_and_keeps_the_stronger_peak():
    weak = _block(0.0, 1_000.0, peak_dbfs=-60.0)
    strong = _block(1_000_000.0, 1_001_000.0, peak_dbfs=-30.0)
    out = dilate_blocks([weak, strong], 600_000.0)
    assert len(out) == 1
    merged = out[0]
    assert merged.low_hz == pytest.approx(-600_000.0)
    assert merged.high_hz == pytest.approx(1_601_000.0)
    assert merged.peak_dbfs == -30.0  # the stronger of the two survives
    assert merged.n_bins == weak.n_bins + strong.n_bins


def test_dilate_blocks_does_not_merge_blocks_that_stay_apart():
    a = _block(0.0, 1_000.0)
    b = _block(10_000_000.0, 10_001_000.0)
    out = dilate_blocks([a, b], 1_000_000.0)
    assert len(out) == 2


def test_default_dilate_hz_is_half_the_widest_lte_channel():
    from cellscan.model.lte_constants import LTE_BANDWIDTH_HZ_TO_PRB
    assert DEFAULT_DILATE_HZ == max(LTE_BANDWIDTH_HZ_TO_PRB) / 2.0
    assert DEFAULT_DILATE_HZ == pytest.approx(10e6)


def test_no_absolute_power_threshold_is_written_down_anywhere():
    """Every Stage A constant is a margin in dB, never a level in dBm/dBFS."""
    root = Path(__file__).resolve().parents[1] / "cellscan" / "survey"
    for name in ("noise_floor.py", "occupancy.py"):
        text = (root / name).read_text()
        for token in ("_DBM", "dbm=", "_THRESHOLD_DBFS"):
            assert token not in text, (name, token)
