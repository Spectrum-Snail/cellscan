# SPDX-License-Identifier: AGPL-3.0-or-later
"""tools/survey_occupancy.py's `--trace` and `--dilate-hz` (task B, 2026-09-15
survey redesign, memory survey-redesign-mandate-2026-09-15).

No hardware: everything here runs against generated PSD tiles (format "1.0",
no max-hold; and format "1.1", has psd_dbfs_max). The same tests against the
real committed tiles are in tests/private/test_survey_occupancy_tool.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from cellscan.survey.band_plan import SURVEY_SAMPLE_RATE_HZ
from cellscan.survey.psd import (
    DEFAULT_OVERLAP_FRACTION,
    DEFAULT_WINDOW,
    PSD_FORMAT_VERSION,
    PSD_FORMAT_VERSION_NO_MAX,
    PsdMetadata,
    TilePsd,
    read_tile_psd,
    write_tile_psd,
)
from tools.survey_occupancy import _mask_for, _trace_for, main

_NPERSEG = 4096


def _write_tile(directory: Path, index: int, with_max: bool) -> Path:
    """A generated tile: flat floor, three carriers, written by the module's own writer."""
    rng = np.random.default_rng(index)
    centre = 1_840_000_000.0
    res = SURVEY_SAMPLE_RATE_HZ / _NPERSEG
    freq = centre + (np.arange(_NPERSEG) - _NPERSEG // 2) * res
    mean = -120.0 + rng.normal(0.0, 0.1, _NPERSEG)
    for k, width in ((900, 40), (1000, 40), (2600, 200)):
        mean[k:k + width] += 35.0
    mean = np.minimum(mean, -1.0).astype(np.float32)
    peak = (mean + 3.0).astype(np.float32) if with_max else None
    meta = PsdMetadata(
        sweep_id="SWEEP_TEST_A", tile_index=index, centre_hz=centre,
        sample_rate_hz=SURVEY_SAMPLE_RATE_HZ, gain_db=45.0,
        timestamp_utc="2000-01-01T00:00:00Z", resolution_hz=res, nperseg=_NPERSEG,
        window=DEFAULT_WINDOW, overlap_fraction=DEFAULT_OVERLAP_FRACTION,
        n_segments=1874, dwell_s=0.5, equivalent_noise_bandwidth_hz=1.5 * res,
        psd_format_version=PSD_FORMAT_VERSION if with_max else PSD_FORMAT_VERSION_NO_MAX,
    )
    return write_tile_psd(directory / f"tile_{index:03d}.npz",
                          TilePsd(freq_hz=freq, psd_dbfs=mean, psd_dbfs_max=peak, meta=meta))


@pytest.fixture()
def maxhold_dir(tmp_path):
    d = tmp_path / "maxhold"
    d.mkdir()
    for i in (2, 4):
        _write_tile(d, i, True)
    return d


@pytest.fixture()
def live_dir(tmp_path):
    d = tmp_path / "live"
    d.mkdir()
    for i in (2, 4):
        _write_tile(d, i, False)
    return d


def test_trace_for_mean_never_warns(caplog, maxhold_dir, live_dir):
    tile = read_tile_psd(maxhold_dir / "tile_004.npz")
    with caplog.at_level(logging.WARNING):
        psd, used = _trace_for(tile, "mean")
    assert used == "mean"
    np.testing.assert_array_equal(psd, tile.psd_dbfs.astype(np.float64))
    assert not caplog.records


def test_trace_for_max_uses_max_hold_when_present(caplog, maxhold_dir, live_dir):
    tile = read_tile_psd(maxhold_dir / "tile_004.npz")
    assert tile.psd_dbfs_max is not None
    with caplog.at_level(logging.WARNING):
        psd, used = _trace_for(tile, "max")
    assert used == "max"
    np.testing.assert_array_equal(psd, tile.psd_dbfs_max.astype(np.float64))
    assert not caplog.records
    # D32's own contract: max-hold is never below the mean, bin for bin.
    assert np.all(tile.psd_dbfs_max >= tile.psd_dbfs)


def test_trace_for_max_falls_back_to_mean_with_a_logged_warning_when_absent(caplog, maxhold_dir, live_dir):
    tile = read_tile_psd(live_dir / "tile_004.npz")
    assert tile.psd_dbfs_max is None  # format "1.0" fixture, predates D32
    with caplog.at_level(logging.WARNING):
        psd, used = _trace_for(tile, "max")
    assert used == "mean"
    np.testing.assert_array_equal(psd, tile.psd_dbfs.astype(np.float64))
    assert any("psd_dbfs_max" in r.message for r in caplog.records)
    # Never zero-filled (CLAUDE.md rule 8): the fallback is the actual mean
    # trace, not an array of zeros standing in for the missing one.
    assert not np.allclose(psd, 0.0)


def test_trace_for_rejects_unknown_trace(maxhold_dir, live_dir):
    tile = read_tile_psd(live_dir / "tile_004.npz")
    with pytest.raises(ValueError, match="unknown trace"):
        _trace_for(tile, "peak_hold")


def test_mask_for_dilate_widens_and_can_merge_blocks(maxhold_dir, live_dir):
    path = maxhold_dir / "tile_004.npz"
    _, mask_nodilate = _mask_for(path, "percentile", 6.0, trace="max", dilate_hz=0.0)
    _, mask_dilated = _mask_for(path, "percentile", 6.0, trace="max", dilate_hz=10e6)
    assert mask_nodilate.blocks  # the generated tile has occupied blocks
    for plain, wide in zip(
        sorted(mask_nodilate.blocks, key=lambda b: b.low_hz),
        sorted((b for b in mask_dilated.blocks), key=lambda b: b.low_hz),
    ):
        # Every original block's span is covered by *some* dilated block
        # (merging can only grow spans, never shrink them below the original).
        assert any(w.low_hz <= plain.low_hz and w.high_hz >= plain.high_hz
                   for w in mask_dilated.blocks)
    # A large dilation over adjacent blocks should never increase the
    # block count relative to no dilation.
    assert len(mask_dilated.blocks) <= len(mask_nodilate.blocks)


def test_mask_for_dilate_hz_and_trace_are_recorded_in_meta(maxhold_dir, live_dir):
    path = maxhold_dir / "tile_004.npz"
    _, mask = _mask_for(path, "percentile", 6.0, trace="max", dilate_hz=5e6)
    assert mask.meta["trace"] == "max"
    assert mask.meta["trace_requested"] == "max"
    assert mask.meta["dilate_hz"] == 5e6


def test_cmd_mask_cli_wires_trace_and_dilate_hz(tmp_path, maxhold_dir, live_dir):
    out = tmp_path / "masks"
    rc = main([
        "mask", "--psd-dir", str(maxhold_dir), "--output-dir", str(out),
        "--trace", "mean", "--dilate-hz", "2000000",
    ])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trace"] == "mean"
    assert summary["dilate_hz"] == 2_000_000.0


def test_cmd_mask_cli_defaults_to_max_trace_and_default_dilate(tmp_path, maxhold_dir, live_dir):
    out = tmp_path / "masks"
    rc = main(["mask", "--psd-dir", str(maxhold_dir), "--output-dir", str(out)])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trace"] == "max"
    assert summary["dilate_hz"] == pytest.approx(10e6)
