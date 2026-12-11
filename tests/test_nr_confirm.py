# SPDX-License-Identifier: AGPL-3.0-or-later
"""M14-lite task 1: the NR confirmation pass (`cellscan/survey/nr_confirm.py`).

No hardware and no real ssb_file_test: subprocess.run is monkeypatched, the
same way tests/test_nr_ssb_file_test_runner.py does. What is tested here is
the decision layer -- which candidates get confirmed, what bandwidth rules a
candidate out before any subprocess runs, and what a confirmed row reports --
not srsRAN's own PHY, which tests/test_nr_ssb_file_test_runner.py and
tests/test_nr_parsers.py already cover against synthetic tool transcripts.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cellscan.decoders.nr.ssb_file_test_runner import (
    BYTES_PER_CF32_SAMPLE,
    DEFAULT_WINDOW_DURATION_S,
)
from cellscan.survey import nr_confirm as nc
from cellscan.survey.classify import ClassifierScore, classify_nr_confirmed
from cellscan.survey.hypotheses import Technology

_DATA = Path(__file__).parent / "data" / "nr"
_DECODE_TEXT = (_DATA / "ssb_file_test_mib_decode_a.log").read_text()
_NO_CELL_TEXT = (_DATA / "ssb_file_test_crc_ko_after_measure.log").read_text()

_CENTRE_HZ = 2_668_800_000.0
_RATE_30KHZ_OK_HZ = 15_360_000.0  # >= ssb_span_hz(30) = 7.2 MHz


@pytest.fixture(autouse=True)
def _ssb_binary_stand_in(monkeypatch):
    """The subprocess is mocked; binary discovery must not need a local build."""
    from cellscan.decoders.nr import ssb_file_test_runner

    monkeypatch.setattr(
        ssb_file_test_runner, "default_ssb_file_test_binary",
        lambda: Path("/fake/ssb_file_test"),
    )


class _FakeCompletedProcess:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def _write_capture(path: Path, n_samples: int) -> Path:
    path.write_bytes(b"\x00" * (n_samples * BYTES_PER_CF32_SAMPLE))
    return path


def _score(*, score_db: float, margin_db: float = 0.0, detected: bool = False) -> ClassifierScore:
    return ClassifierScore(
        technology=Technology.NR.value,
        score_db=score_db,
        surrogate_margin_db=margin_db,
        detected=detected,
        threshold=None,
        detail={"gscn": 6672, "ssb_freq_hz": _CENTRE_HZ, "scs_khz": 30},
    )


# --- should_confirm: permissive peak-to-floor gate, no margin clause ------


def test_no_score_is_not_confirmed():
    ok, why = nc.should_confirm(None)
    assert not ok and "no nr score" in why


def test_a_row_far_below_the_peak_gate_is_not_confirmed():
    ok, why = nc.should_confirm(_score(score_db=3.0, margin_db=-5.0))
    assert not ok
    assert "peak-to-floor" in why


def test_a_row_at_the_peak_gate_with_negative_margin_is_still_confirmed():
    """A strong acquisition peak can justify decoding despite negative surrogate margin."""
    ok, why = nc.should_confirm(_score(score_db=10.0, margin_db=-0.25))
    assert ok and why is None


def test_a_row_that_already_fired_is_confirmed():
    ok, why = nc.should_confirm(_score(score_db=42.0, margin_db=6.5, detected=True))
    assert ok and why is None


# --- confirm(): bandwidth gate, before any subprocess ----------------------


def test_bandwidth_too_narrow_for_30khz_ssb_skips_without_running_anything(
    tmp_path, monkeypatch
):
    """docs/SURVEY.md/task 1: a block captured at 3.84 MS/s (a survey
    block's real rate) cannot hold a 7.2 MHz whole SSB at
    30 kHz SCS, even though the 127-subcarrier PSS correlator was happy
    with it."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 1_920_000)

    def fake_run(*a, **k):  # pragma: no cover -- must not be reached
        raise AssertionError("subprocess.run should not have been called")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = nc.confirm(
        data_path, sample_rate_hz=3_840_000.0, capture_centre_hz=_CENTRE_HZ,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30,
    )
    assert result.attempted is False
    assert result.cell_found is False
    assert "3.84" in result.skip_reason and "7.2" in result.skip_reason


def test_bandwidth_sufficient_for_15khz_but_not_30khz():
    assert nc.required_bandwidth_hz(15) == 3_600_000.0
    assert nc.required_bandwidth_hz(30) == 7_200_000.0


def test_missing_capture_file_skips_without_running_anything(tmp_path, monkeypatch):
    def fake_run(*a, **k):  # pragma: no cover
        raise AssertionError("subprocess.run should not have been called")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = nc.confirm(
        tmp_path / "does-not-exist.sigmf-data", sample_rate_hz=_RATE_30KHZ_OK_HZ,
        capture_centre_hz=_CENTRE_HZ, ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30,
    )
    assert result.attempted is False
    assert "does-not-exist" in result.skip_reason


# --- confirm(): a real decode, and the duplex fallback ---------------------


def test_a_crc_ok_decode_is_reported_with_the_mib_fields(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", int(2 * _RATE_30KHZ_OK_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
    )
    result = nc.confirm(
        data_path, sample_rate_hz=_RATE_30KHZ_OK_HZ, capture_centre_hz=2_673_000_000.0,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
    )
    assert result.attempted and result.cell_found
    mib = result.mib
    assert mib is not None
    assert mib.pci == 201
    assert mib.sfn == 404
    assert mib.scs_khz == 30
    assert mib.duplex == "tdd"
    assert mib.coreset0 == 9
    assert mib.search_space_zero_index == 5
    assert mib.k_ssb == 31
    assert mib.dmrs_type_a_position == 2
    assert mib.cell_barred is False
    assert mib.intra_freq_reselection_allowed is True
    # Corrected 2026-10-11 (D82): k_SSB 31 -> no SIB1 on this SSB.
    assert mib.sib1_present is False
    assert mib.as_record()["type0_pdcch"] == "none_in_gscn_range"
    assert mib.t_offset == 15360
    assert mib.payload_hex == "33 f4 ac"
    # Only "tdd" was needed -- "fdd" is never tried once the first decodes.
    assert result.duplex_tried == ("tdd",)
    record = result.as_record()
    assert record["mib"]["pci"] == 201
    assert record["cell_found"] is True


def test_tdd_failing_falls_back_to_fdd(tmp_path, monkeypatch):
    """A one-window-long (25 ms) capture, so each duplex hypothesis gets
    exactly one ssb_file_test call -- isolating the "tdd exhausted, then fdd
    tried" behaviour from the runner's separate per-duplex window budget
    (covered by test_search_mib_runs_up_to_ten_windows_per_duplex_on_a_
    quarter_second_block in tests/test_nr_plugin.py)."""
    window_samples = int(round(DEFAULT_WINDOW_DURATION_S * _RATE_30KHZ_OK_HZ))
    data_path = _write_capture(tmp_path / "cap.sigmf-data", window_samples)
    calls: list[str] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        duplex = command[command.index("-d") + 1]
        calls.append(duplex)
        if duplex == "fdd":
            return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = nc.confirm(
        data_path, sample_rate_hz=_RATE_30KHZ_OK_HZ, capture_centre_hz=2_673_000_000.0,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30, duplex_candidates=("tdd", "fdd"),
    )
    assert result.cell_found
    assert result.mib.duplex == "fdd"
    assert result.duplex_tried == ("tdd", "fdd")
    assert calls == ["tdd", "fdd"]  # tdd tried and exhausted before fdd


def test_neither_duplex_decodes_is_a_clean_no_cell(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", int(2 * _RATE_30KHZ_OK_HZ))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )
    result = nc.confirm(
        data_path, sample_rate_hz=_RATE_30KHZ_OK_HZ, capture_centre_hz=2_673_000_000.0,
        ssb_freq_hz=_CENTRE_HZ, ssb_scs_khz=30,
    )
    assert result.attempted is True
    assert result.cell_found is False
    assert result.mib is None
    assert result.duplex_tried == ("tdd", "fdd")


# --- classify_nr_confirmed: the row the survey actually emits --------------


def test_classify_nr_confirmed_sets_crc_verified_and_keeps_pss_diagnostics():
    pss = _score(score_db=42.0, margin_db=6.5, detected=True)
    confirmation = nc.ConfirmResult(
        attempted=True, cell_found=True,
        mib=nc.ConfirmedMib(
            pci=201, sfn=404, scs_khz=30, duplex="tdd", coreset0=9,
            search_space_zero_index=5, k_ssb=31, dmrs_type_a_position=2,
            cell_barred=False, intra_freq_reselection_allowed=True,
            t_offset=15360, payload_hex="33 f4 ac",
        ),
        duplex_tried=("tdd",), window_index=0, n_windows_run=1, elapsed_s=1.6,
    )
    verdict = classify_nr_confirmed(pss, confirmation)
    assert verdict.detected is True
    assert verdict.score_db == pss.score_db
    assert verdict.surrogate_margin_db == pss.surrogate_margin_db
    assert verdict.detail["crc_verified"] is True
    assert verdict.detail["nr_detected_at_registry_gate"] is True
    assert verdict.detail["confirmation"]["mib"]["pci"] == 201
    # The raw PSS detail (gscn, ssb_freq_hz, ...) survives into the row.
    assert verdict.detail["gscn"] == 6672


def test_classify_nr_confirmed_with_no_cell_is_not_detected():
    pss = _score(score_db=10.0, margin_db=-0.25)
    confirmation = nc.ConfirmResult(attempted=True, cell_found=False, duplex_tried=("tdd", "fdd"))
    verdict = classify_nr_confirmed(pss, confirmation)
    assert verdict.detected is False
    assert verdict.detail["crc_verified"] is False


def test_classify_nr_confirmed_without_a_pss_score_still_works():
    """An extra_centres candidate the correlator never scored (should not
    happen once should_confirm requires a score, but the row must not crash
    if it is ever called this way)."""
    confirmation = nc.ConfirmResult(attempted=False, cell_found=False, skip_reason="no nr score")
    verdict = classify_nr_confirmed(None, confirmation)
    assert verdict.detected is False
    assert verdict.score_db == 0.0
    assert verdict.detail["pss_absent"] is True
