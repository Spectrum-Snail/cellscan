# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for tools/resample_capture.py with small synthetic arrays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

from tools.resample_capture import resample_recording


def _write_synthetic_sigmf(
    stem: Path,
    data: np.ndarray,
    rate_hz: float,
    verified: bool | None = None,
    annotation_sample_count: int | None = None,
) -> Path:
    meta_path = stem.with_suffix(".sigmf-meta")
    data_path = stem.with_suffix(".sigmf-data")
    data_path.parent.mkdir(parents=True, exist_ok=True)

    data.astype(np.complex64).tofile(data_path)

    glob: dict[str, object] = {
        "core:datatype": "cf32_le",
        "core:sample_rate": rate_hz,
        "core:version": "0.0.2",
        "ota:capture_backend": "uhd",
        "ota:receiver_mode": "uhd_rx",
        "ota:sample_count": len(data),
        "ota:requested_sample_rate_hz": rate_hz,
        "ota:actual_sample_rate_hz": rate_hz,
        "ota:requested_sample_count": len(data),
    }
    if verified is not None:
        glob["ota:actual_rate_verified"] = verified

    meta: dict[str, object] = {
        "global": glob,
        "captures": [
            {
                "core:sample_start": 0,
                "core:frequency": 1_850_000_000.0,
                "core:datetime": "2026-11-01T12:00:00.000000Z",
            }
        ],
    }

    if annotation_sample_count is not None:
        meta["annotations"] = [
            {
                "core:sample_start": 0,
                "core:sample_count": annotation_sample_count,
                "ota:quality_passed": True,
            }
        ]

    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path


def test_exact_counts(tmp_path: Path) -> None:
    # Test cases: (input_samples, up, down, expected_out)
    test_cases = [
        (100, 3, 4, 75),
        (1250, 96, 625, 192),
        (625, 384, 625, 384),
        (625, 768, 625, 768),
        (1875, 768, 625, 2304),
    ]

    for i, (n_in, up, down, expected_out) in enumerate(test_cases):
        stem = tmp_path / f"exact_count_{i}"
        synthetic_data = np.zeros(n_in, dtype=np.complex64)
        meta_in = _write_synthetic_sigmf(stem, synthetic_data, 25_000_000.0)

        out_meta = resample_recording(meta_in, up, down)
        out_data = out_meta.with_suffix(".sigmf-data")

        written_samples = out_data.stat().st_size // 8
        assert written_samples == expected_out

        meta_parsed = json.loads(out_meta.read_text())
        assert meta_parsed["global"]["ota:sample_count"] == expected_out


def test_equality_with_whole_array_resample_poly(tmp_path: Path) -> None:
    # Generate synthetic multi-tone signal with noise
    n_samples = 1250  # 2 * 625
    fs = 25_000_000.0
    t = np.arange(n_samples) / fs
    f1, f2 = 500_000.0, 2_000_000.0
    signal = (
        0.4 * np.exp(2j * np.pi * f1 * t)
        + 0.3 * np.exp(2j * np.pi * f2 * t)
        + 0.05 * (np.random.randn(n_samples) + 1j * np.random.randn(n_samples))
    ).astype(np.complex64)

    up, down = 384, 625
    stem = tmp_path / "equality_test"
    meta_in = _write_synthetic_sigmf(stem, signal, fs)

    # Use a small chunk size to force multiple chunk boundaries across the input
    chunk_size = 64
    out_meta = resample_recording(meta_in, up, down, chunk_size=chunk_size)
    out_data_path = out_meta.with_suffix(".sigmf-data")
    chunked_result = np.fromfile(out_data_path, dtype=np.complex64)

    # Whole-array reference
    expected_full = resample_poly(signal, up, down).astype(np.complex64)

    assert len(chunked_result) == len(expected_full)
    # Inside numerical tolerance across chunk boundaries
    np.testing.assert_allclose(chunked_result, expected_full, atol=1e-4, rtol=1e-4)


def test_annotation_fix(tmp_path: Path) -> None:
    n_in = 625
    up, down = 768, 625
    expected_out = 768

    stem = tmp_path / "annotation_test"
    synthetic_data = np.zeros(n_in, dtype=np.complex64)
    # Stale sample count in annotation
    meta_in = _write_synthetic_sigmf(stem, synthetic_data, 25_000_000.0, annotation_sample_count=99999)

    out_meta = resample_recording(meta_in, up, down)
    meta_parsed = json.loads(out_meta.read_text())

    assert meta_parsed["annotations"][0]["core:sample_count"] == expected_out
    assert meta_parsed["global"]["ota:sample_count"] == expected_out


def test_unverified_flag_stays_unverified(tmp_path: Path) -> None:
    up, down = 3, 4
    synthetic_data = np.zeros(100, dtype=np.complex64)

    # Case 1: source has verified = False
    stem_false = tmp_path / "unverified_false"
    meta_false = _write_synthetic_sigmf(stem_false, synthetic_data, 20_000_000.0, verified=False)
    out_false = resample_recording(meta_false, up, down)
    parsed_false = json.loads(out_false.read_text())
    assert parsed_false["global"]["ota:actual_rate_verified"] is False

    # Case 2: source lacks ota:actual_rate_verified entirely
    stem_none = tmp_path / "unverified_none"
    meta_none = _write_synthetic_sigmf(stem_none, synthetic_data, 20_000_000.0, verified=None)
    out_none = resample_recording(meta_none, up, down)
    parsed_none = json.loads(out_none.read_text())
    assert parsed_none["global"]["ota:actual_rate_verified"] is False

    # Case 3: source has verified = True
    stem_true = tmp_path / "verified_true"
    meta_true = _write_synthetic_sigmf(stem_true, synthetic_data, 20_000_000.0, verified=True)
    out_true = resample_recording(meta_true, up, down)
    parsed_true = json.loads(out_true.read_text())
    assert parsed_true["global"]["ota:actual_rate_verified"] is True


def test_refuse_existing_output(tmp_path: Path) -> None:
    stem = tmp_path / "refuse_exist"
    synthetic_data = np.zeros(100, dtype=np.complex64)
    meta_in = _write_synthetic_sigmf(stem, synthetic_data, 20_000_000.0)

    # Create destination file before resample
    out_meta = stem.with_name(f"{stem.name}_rs3on4.sigmf-meta")
    out_meta.write_text("existing")

    with pytest.raises(FileExistsError):
        resample_recording(meta_in, 3, 4)


def test_single_resample_metadata_unchanged(tmp_path: Path) -> None:
    """A single resample stamps the ratio unreduced and the source rate, as before the chain fix."""
    data = np.random.default_rng(1).standard_normal(1250) + 0j
    meta = _write_synthetic_sigmf(tmp_path / "s", data, 25e6, verified=True, annotation_sample_count=1250)
    out = resample_recording(meta, 4, 2)
    gl = json.loads(out.read_text())["global"]
    assert gl["cellscan:resample_ratio"] == "4/2"          # not reduced
    assert gl["cellscan:resampled_from_hz"] == 25e6
    assert gl["cellscan:filter"] == (
        "scipy.signal.resample_poly up=4 down=2 (Kaiser-windowed FIR, default beta)"
    )
    assert gl["core:sample_rate"] == 50e6
    assert gl["cellscan:source_file"] == "s.sigmf-data"


def test_chained_resample_composes_ratio_and_keeps_earliest_rate(tmp_path: Path) -> None:
    """768/625 then 3/4 stamps 576/625, from the original rate, and the written
    count equals (requested // down) * up of the composed ratio."""
    n = 625 * 40
    data = np.random.default_rng(2).standard_normal(n) + 0j
    meta = _write_synthetic_sigmf(tmp_path / "c", data, 25e6, verified=True, annotation_sample_count=n)
    first = resample_recording(meta, 768, 625)
    second = resample_recording(first, 3, 4)
    gl = json.loads(second.read_text())["global"]
    assert gl["cellscan:resample_ratio"] == "576/625"
    assert gl["cellscan:resampled_from_hz"] == 25e6
    assert gl["core:sample_rate"] == pytest.approx(23.04e6)
    assert gl["ota:sample_count"] == (n // 625) * 576
    assert second.with_suffix(".sigmf-data").stat().st_size == gl["ota:sample_count"] * 8
    requested = gl["ota:requested_sample_count"]
    assert (requested // 625) * 576 == gl["ota:sample_count"]


def test_chain_count_formula_exactness_condition() -> None:
    """Composition is exact when stage 2's down divides stage 1's up (768, 4);
    it is not for e.g. 3/2 then 1/2 on an odd stage-1 count."""
    from tools.resample_capture import chained_ratio
    assert chained_ratio({"cellscan:resample_ratio": "768/625", "cellscan:resampled_from_hz": 25e6}, 3, 4, 30.72e6) == ("576/625", 25e6)
    n = 7  # stage 1: 3/2 -> floor(7/2)*3 = 9 ; stage 2: 1/2 -> floor(9/2)*1 = 4
    assert ((n // 2) * 3 // 2) * 1 == 4
    ratio, _ = chained_ratio({"cellscan:resample_ratio": "3/2"}, 1, 2, 1.0)
    assert ratio == "3/4" and (n // 4) * 3 == 3          # composed figure differs: documented limit
