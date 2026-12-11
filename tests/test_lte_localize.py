# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/survey/lte_localize.py (M18 -- LTE Stage E offline
MIB localization/preflight, promoted from tools/lte_candidate_decode.py and
tools/lte_candidate_pipeline.py).

No hardware, no real srsue, no real PSS correlator: `best_capture`'s tests
fake `LtePssEvidenceCorrelator` so the "pick the highest margin" and
"clearance/missing-IQ" wiring can be checked without satisfying the real
correlator's FFT-bin-alignment constraints; `localize_candidate`'s tests
fake `best_capture` itself and `run_srsue`, since the real correlator and the
real srsue subprocess wrapper each have their own dedicated test suites.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

import cellscan.survey.lte_localize as lte_localize
from cellscan.survey.lte_localize import (
    MEMBER_TIMEOUT_S,
    BestCaptureResult,
    ConfirmedLteCarrier,
    best_capture,
    confirmed_span_covering,
    localize_candidate,
)


# ---------------------------------------------------------------------------
# confirmed_span_covering -- pure, no I/O
# ---------------------------------------------------------------------------


def test_strictly_inside_a_confirmed_span_is_covered():
    confirmed = [ConfirmedLteCarrier(centre_hz=800.0e6, bandwidth_hz=10e6, pci=102)]
    hit = confirmed_span_covering(confirmed, 800.3e6)
    assert hit is not None
    assert hit.centre_hz == 800.0e6


def test_exactly_on_a_span_edge_is_not_covered():
    confirmed = [ConfirmedLteCarrier(centre_hz=800.0e6, bandwidth_hz=10e6, pci=102)]
    assert confirmed_span_covering(confirmed, 805.0e6) is None  # Fc + B/2
    assert confirmed_span_covering(confirmed, 795.0e6) is None  # Fc - B/2


def test_outside_every_confirmed_span_is_not_covered():
    confirmed = [ConfirmedLteCarrier(centre_hz=800.0e6, bandwidth_hz=10e6, pci=102)]
    assert confirmed_span_covering(confirmed, 810.3e6) is None


def test_a_separate_confirmed_carrier_does_not_suppress_a_different_span():
    """docs/ROADMAP.md M19's worked example: confirming 800/10 MHz must not
    swallow a separate cluster around 810 MHz."""
    confirmed = [
        ConfirmedLteCarrier(centre_hz=800.0e6, bandwidth_hz=10e6, pci=102),
        ConfirmedLteCarrier(centre_hz=810.0e6, bandwidth_hz=10e6, pci=112),
    ]
    assert confirmed_span_covering(confirmed, 799.7e6) is not None
    assert confirmed_span_covering(confirmed, 809.7e6) is not None
    hit = confirmed_span_covering(confirmed, 809.7e6)
    assert hit.centre_hz == 810.0e6


# ---------------------------------------------------------------------------
# best_capture -- real files on disk, fake correlator
# ---------------------------------------------------------------------------


class _FakeEvidence:
    def __init__(self, margin_db: float, resolved_n_id_2: int = 1):
        self.margin_db = margin_db
        self.resolved_n_id_2 = resolved_n_id_2


class _FakeCorrelator:
    """Stands in for LtePssEvidenceCorrelator: the fake margin is read
    straight off the (marker-valued) IQ this test wrote to disk, so
    `best_capture`'s "pick the highest margin" logic is exercised without
    needing input that satisfies the real correlator's FFT-bin geometry."""

    def __init__(self, iq: np.ndarray, fs: float) -> None:
        self._iq = iq

    def evidence(self, centre_hz, tune_hz, window_s):
        return _FakeEvidence(margin_db=float(self._iq[0].real))


@pytest.fixture(autouse=True)
def _patch_correlator(monkeypatch):
    monkeypatch.setattr(lte_localize, "LtePssEvidenceCorrelator", _FakeCorrelator)


_SAMPLE_RATE_HZ = 15_360_000.0  # a real LTE rate; 0.8x/2 gives 6.14 MHz clearance
_WINDOW_S = 0.0001
_N_SAMPLES = 1536  # 15.36 MS/s * 0.0001 s


def _write_retained(
    tmp_path: Path, *, capture_id: str, tune_hz: float, margin_marker: float,
    sample_rate_hz: float = _SAMPLE_RATE_HZ, n_samples: int = _N_SAMPLES,
    write_data: bool = True,
) -> dict:
    """One retained-capture manifest row, plus (unless `write_data` is
    False) a well-formed `.sigmf-meta`/`.sigmf-data` pair on disk.
    `tune_hz` must be a multiple of 100 kHz so `align_centre` mixes by
    exactly zero and the marker value survives untouched into the fake
    correlator."""
    meta_path = tmp_path / f"{capture_id}.sigmf-meta"
    data_path = tmp_path / f"{capture_id}.sigmf-data"
    meta = {
        "global": {
            "ota:sample_count": n_samples,
            "ota:requested_sample_rate_hz": sample_rate_hz,
            "ota:actual_sample_rate_hz": sample_rate_hz,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 4",
        },
        "captures": [{"core:frequency": tune_hz, "core:datetime": "2026-09-13T00:00:00Z"}],
        "annotations": [
            {"ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False}
        ],
    }
    meta_path.write_text(json.dumps(meta))
    if write_data:
        iq = np.full(n_samples, margin_marker, dtype=np.complex64)
        iq.tofile(data_path)
    return {
        "capture_id": capture_id, "meta_path": str(meta_path),
        "tune_hz": tune_hz, "sample_rate_hz": sample_rate_hz, "error": None,
    }


@pytest.mark.requires_ota_backend
def test_picks_the_capture_with_the_highest_margin(tmp_path):
    low = _write_retained(tmp_path, capture_id="low", tune_hz=800.0e6, margin_marker=1.0)
    high = _write_retained(tmp_path, capture_id="high", tune_hz=800.0e6, margin_marker=5.0)
    result = best_capture([low, high], 800.0e6, _WINDOW_S)
    assert result.capture is not None
    assert result.capture["capture_id"] == "high"
    assert result.evidence.margin_db == pytest.approx(5.0)
    assert result.missing_iq_files == ()


def test_a_capture_without_geometric_clearance_is_not_a_candidate(tmp_path):
    far = _write_retained(tmp_path, capture_id="far", tune_hz=800.0e6, margin_marker=9.0,
                          sample_rate_hz=1_000_000.0)
    # half-passband(0.8*1e6/2 = 400kHz) - |810.0e6 - 800.0e6| is deeply negative
    result = best_capture([far], 810.0e6, _WINDOW_S)
    assert result.capture is None
    assert result.missing_iq_files == ()


def test_a_row_flagged_with_an_error_is_skipped(tmp_path):
    row = _write_retained(tmp_path, capture_id="bad", tune_hz=800.0e6, margin_marker=9.0)
    row["error"] = "capture rejected"
    result = best_capture([row], 800.0e6, _WINDOW_S)
    assert result.capture is None


def test_missing_retained_iq_is_reported_and_not_selected(tmp_path):
    missing = _write_retained(tmp_path, capture_id="gone", tune_hz=800.0e6,
                              margin_marker=9.0, write_data=False)
    result = best_capture([missing], 800.0e6, _WINDOW_S)
    assert result.capture is None
    assert len(result.missing_iq_files) == 1
    assert result.missing_iq_files[0].endswith("gone.sigmf-data")


@pytest.mark.requires_ota_backend
def test_missing_iq_on_one_capture_does_not_block_a_working_one(tmp_path):
    missing = _write_retained(tmp_path, capture_id="gone", tune_hz=800.0e6,
                              margin_marker=9.0, write_data=False)
    present = _write_retained(tmp_path, capture_id="present", tune_hz=800.0e6, margin_marker=3.0)
    result = best_capture([missing, present], 800.0e6, _WINDOW_S)
    assert result.capture is not None
    assert result.capture["capture_id"] == "present"
    assert len(result.missing_iq_files) == 1


def test_no_capture_at_all_with_clearance_is_reported_as_such(tmp_path):
    result = best_capture([], 800.0e6, _WINDOW_S)
    assert result.capture is None
    assert result.missing_iq_files == ()


# ---------------------------------------------------------------------------
# localize_candidate -- fakes best_capture() and run_srsue()
# ---------------------------------------------------------------------------


def _fake_bc(*, capture_id="cap", margin_db=3.0, resolved_n_id_2=1,
            fs=1_920_000.0, tune_hz=800.0e6) -> BestCaptureResult:
    return BestCaptureResult(
        capture={"capture_id": capture_id, "meta_path": f"/fake/{capture_id}.sigmf-meta"},
        evidence=_FakeEvidence(margin_db=margin_db, resolved_n_id_2=resolved_n_id_2),
        iq=np.zeros(8, dtype=np.complex64), fs=fs, tune_hz=tune_hz,
    )


def test_cell_found_reports_pci_and_prb_and_agreeing_n_id_2(monkeypatch):
    monkeypatch.setattr(lte_localize, "best_capture",
                        lambda captures, centre_hz, window_s: _fake_bc(resolved_n_id_2=1))
    monkeypatch.setattr(
        lte_localize, "run_srsue",
        lambda *a, **k: "Found Cell:  Mode=FDD, PCI=112, PRB=50, Ports=2, CP=Normal, CFO=0.0 KHz\n",
    )
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=15.0)
    assert result.outcome == "cell_found"
    assert result.pci == 112
    assert result.n_prb == 50
    assert result.pci_mod_3 == 112 % 3
    assert result.n_id_2_agrees is True  # 112 % 3 == 1 == resolved_n_id_2


def test_pci_mod_3_disagreement_is_recorded_not_rejected(monkeypatch):
    """112 % 3 == 1; resolved_n_id_2 deliberately set to 0 so they disagree --
    the outcome must still be cell_found."""
    monkeypatch.setattr(lte_localize, "best_capture",
                        lambda captures, centre_hz, window_s: _fake_bc(resolved_n_id_2=0))
    monkeypatch.setattr(
        lte_localize, "run_srsue",
        lambda *a, **k: "Found Cell:  Mode=FDD, PCI=112, PRB=50, Ports=2, CP=Normal, CFO=0.0 KHz\n",
    )
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=15.0)
    assert result.outcome == "cell_found"
    assert result.n_id_2_agrees is False


def test_no_capture_outcome_passes_through(monkeypatch):
    monkeypatch.setattr(
        lte_localize, "best_capture",
        lambda captures, centre_hz, window_s: BestCaptureResult(capture=None, evidence=None),
    )
    result = localize_candidate(800.0e6, [], 0.25)
    assert result.outcome == "no_capture"


def test_iq_missing_outcome_passes_through(monkeypatch):
    monkeypatch.setattr(
        lte_localize, "best_capture",
        lambda captures, centre_hz, window_s: BestCaptureResult(
            capture=None, evidence=None, missing_iq_files=("/fake/x.sigmf-data",),
        ),
    )
    result = localize_candidate(800.0e6, [], 0.25)
    assert result.outcome == "iq_missing"
    assert result.missing_iq_files == ("/fake/x.sigmf-data",)


def test_no_mib_when_srsue_finds_nothing_quickly(monkeypatch):
    monkeypatch.setattr(lte_localize, "best_capture", lambda *a, **k: _fake_bc())
    monkeypatch.setattr(lte_localize, "run_srsue", lambda *a, **k: "")
    # run_srsue is faked to return instantly, so elapsed << timeout_s.
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=15.0)
    assert result.outcome == "no_mib"


def test_timeout_when_srsue_runs_the_full_budget(monkeypatch):
    monkeypatch.setattr(lte_localize, "best_capture", lambda *a, **k: _fake_bc())

    def _slow_srsue(*a, **k):
        time.sleep(0.05)
        return ""

    monkeypatch.setattr(lte_localize, "run_srsue", _slow_srsue)
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=0.05)
    assert result.outcome == "timeout"


def test_srsue_exception_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(lte_localize, "best_capture", lambda *a, **k: _fake_bc())

    def _raise(*a, **k):
        raise RuntimeError("srsue binary not found")

    monkeypatch.setattr(lte_localize, "run_srsue", _raise)
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=15.0)
    assert result.outcome == "srsue_error"


def test_localize_candidate_never_takes_a_hardware_capture(monkeypatch):
    """No subprocess.Popen (capture tool) call anywhere in this path --
    only run_srsue (faked here) touches a subprocess."""
    import subprocess

    def _forbidden(*a, **k):
        raise AssertionError("localize_candidate must never invoke the capture tool")

    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    monkeypatch.setattr(lte_localize, "best_capture", lambda *a, **k: _fake_bc())
    monkeypatch.setattr(
        lte_localize, "run_srsue",
        lambda *a, **k: "Found Cell:  Mode=FDD, PCI=1, PRB=6, Ports=1, CP=Normal, CFO=0.0 KHz\n",
    )
    result = localize_candidate(800.0e6, [], 0.25, timeout_s=15.0)
    assert result.outcome == "cell_found"


def test_default_timeout_is_the_member_timeout_constant():
    import inspect

    sig = inspect.signature(localize_candidate)
    assert sig.parameters["timeout_s"].default == MEMBER_TIMEOUT_S
