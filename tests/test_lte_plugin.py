# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/lte/plugin.py.

No hardware: cellscan.decoders.lte.plugin.run_srsue and
cellscan.decoders.lte.plugin._resample_to_23p04 are monkeypatched. What's
under test is the plugin's own logic -- required_sample_rate()'s D11/D15
special case, and decode()'s decision to resample-and-retry only on the
specific 75-PRB / no-PLMN symptom.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cellscan.decoders.lte.plugin as plugin_module
from cellscan.capture.base import CaptureResult
from cellscan.decoders.lte.plugin import LtePlugin

M2_LOG = (Path(__file__).parent / "data" / "srsue_sib1_decoded.log").read_text()
NO_CELL_LOG = (Path(__file__).parent / "data" / "srsue_no_cell_stdrates.log").read_text()


def _capture_result(actual_rate_hz: float, data_path: Path) -> CaptureResult:
    meta_path = data_path.with_suffix(".sigmf-meta")
    # decode() reads captures[0].core:datetime straight off disk
    # (docs/CAPTURE_INTERFACE.md §8.5) rather than using wall-clock time, so
    # a minimal real file is needed here, not just the CaptureResult object.
    meta_path.write_text(json.dumps({
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
    }))
    return CaptureResult(
        data_path=data_path,
        meta_path=meta_path,
        requested_rate_hz=actual_rate_hz,
        actual_rate_hz=actual_rate_hz,
        rate_verified=True,
        decimation="1 / 2",
        actual_centre_hz=1845000000.0,
        sample_count=100,
        quality_passed=True,
        dropped_sample_count=0,
        stream_unstable=False,
        reference_level_readback_dbm=0.0,
        reference_level_verified=True,
    )


@pytest.mark.parametrize(
    "bandwidth_hz,expected_hz",
    [
        (1.4e6, 1.92e6),
        (3e6, 3.84e6),
        (5e6, 7.68e6),
        (10e6, 15.36e6),
        (20e6, 30.72e6),
    ],
)
def test_required_sample_rate_matches_standard_rate(bandwidth_hz, expected_hz):
    assert LtePlugin().required_sample_rate(bandwidth_hz) == expected_hz


def test_required_sample_rate_15mhz_returns_capturable_30p72(tmp_path):
    # The supported 30.72 MS/s input is resampled to the LTE-native rate.
    assert LtePlugin().required_sample_rate(15e6) == 30_720_000.0


def test_required_sample_rate_rejects_unknown_bandwidth():
    with pytest.raises(ValueError, match="not one of the standard"):
        LtePlugin().required_sample_rate(6e6)


def test_decode_populates_rssi_dbm_from_meta(tmp_path, monkeypatch):
    """docs/ROADMAP.md M9 item 3: rssi_dbm comes from the capture's own
    .sigmf-meta (rms_dbfs + reference_level_readback_dbm), not from srsue."""
    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        return M2_LOG, "stop_markers"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    data_path = tmp_path / "cap.sigmf-data"
    meta_path = data_path.with_suffix(".sigmf-meta")
    meta_path.write_text(json.dumps({
        "global": {"ota:reference_level_readback_dbm": -30.0},
        "captures": [{"core:datetime": "2000-01-01T00:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{"ota:rms_dbfs": -71.0}],
    }))
    capture = CaptureResult(
        data_path=data_path, meta_path=meta_path,
        requested_rate_hz=23_040_000.0, actual_rate_hz=23_040_000.0,
        rate_verified=True, decimation="1 / 2", actual_centre_hz=1845000000.0,
        sample_count=100, quality_passed=True, dropped_sample_count=0,
        stream_unstable=False,
        reference_level_readback_dbm=0.0,
        reference_level_verified=True,
    )
    reports = LtePlugin().decode(capture)
    assert reports[0].rssi_dbm == -101.0
    assert reports[0].extra["power_calibrated"] is False


def test_decode_no_resample_when_already_at_target_rate(tmp_path, monkeypatch):
    """A capture already at 23.04 MS/s that fully decodes must not trigger
    the resample path -- it's neither needed nor is there anything further
    to resample from."""
    calls = {"run_srsue": 0, "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"] += 1
        return M2_LOG, "stop_markers"

    def fake_resample(meta_path):
        calls["resample"] += 1
        raise AssertionError("resample must not be called")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)

    capture = _capture_result(23_040_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert calls["run_srsue"] == 1
    assert calls["resample"] == 0
    assert reports[0].confidence == "decoded"
    assert reports[0].pci == 100

    # Measurement-only instrumentation: exactly one "first" pass recorded,
    # no resample retry, and both a pass label and an elapsed time.
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first"]
    assert isinstance(passes[0]["elapsed_s"], float)
    assert passes[0]["elapsed_s"] >= 0.0


def test_resample_to_23p04_parses_non_3on4_ratio_from_stdout(tmp_path, monkeypatch):
    """Real bug, 2026-08-18: a 10 MHz-bandwidth capture (15.36 MS/s) whose
    actual channel turned out to be 75 PRB needed a 3/2 resample, not the
    assumed-fixed 3/4 -- tools/resample_capture.py's own output filename
    reflects the real ratio (e.g. "..._rs3on2.sigmf-meta"), and the plugin
    must read that back rather than assuming "_rs3on4"."""
    meta_path = tmp_path / "cap.sigmf-meta"
    meta_path.write_text("{}")
    resampled_meta = tmp_path / "cap_rs3on2.sigmf-meta"
    resampled_meta.write_text("{}")

    fake_stdout = (
        "in    : 15.3600 MS/s\n"
        "out   : 23.0400 MS/s   (3/2)\n"
        "  ... 100 samples out\n"
        "wrote : 100 samples (0.001 GB)\n"
        "meta  : cap_rs3on2.sigmf-meta\n"
        "\n"
        "Pass to srsRAN as base_srate=23040000.\n"
    )

    def fake_run(command, capture_output, text, timeout):
        return type("R", (), {"returncode": 0, "stdout": fake_stdout, "stderr": ""})()

    monkeypatch.setattr(plugin_module.subprocess, "run", fake_run)
    result = plugin_module._resample_to_23p04(meta_path)
    assert result == resampled_meta


def test_decode_resamples_and_retries_on_75prb_no_plmn_symptom(tmp_path, monkeypatch):
    mib_only_75prb_log = (
        "Found Cell:  Mode=FDD, PCI=100, PRB=75, Ports=2, CP=Normal, CFO=0.3 KHz\n"
        "ue_sync.c:772: Error receiving samples\n"
    )

    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((data_path, base_srate_hz))
        if len(calls["run_srsue"]) == 1:
            return mib_only_75prb_log, "timeout"
        return M2_LOG, "stop_markers"

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    def fake_read_capture_result(meta_path):
        assert meta_path == resampled_meta
        return _capture_result(23_040_000.0, resampled_data)

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(plugin_module, "read_capture_result", fake_read_capture_result)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert calls["resample"] == 1
    assert len(calls["run_srsue"]) == 2
    assert calls["run_srsue"][0] == (tmp_path / "cap.sigmf-data", 30_720_000.0)
    assert calls["run_srsue"][1] == (resampled_data, 23_040_000.0)
    assert reports[0].confidence == "decoded"
    assert reports[0].source == "sigmf:cap_rs3on4"

    # Measurement-only instrumentation: both passes recorded, in order, each
    # with its own elapsed time.
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first", "resample_retry"]
    assert all(isinstance(p["elapsed_s"], float) and p["elapsed_s"] >= 0.0 for p in passes)


def test_decode_no_resample_when_no_cell_found(tmp_path, monkeypatch):
    calls = {"resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        return NO_CELL_LOG, "eof"

    def fake_resample(meta_path):
        calls["resample"] += 1
        raise AssertionError("resample must not be called when no cell was found")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert calls["resample"] == 0
    assert reports[0].confidence == "unverified"


def test_decode_no_resample_for_non_75_prb_partial(tmp_path, monkeypatch):
    """PRB=50 (10 MHz) at a non-23.04 rate with no PLMN is a real partial
    decode, not the 15 MHz symptom -- must not trigger a resample."""
    mib_only_50prb_log = (
        "Found Cell:  Mode=FDD, PCI=100, PRB=50, Ports=2, CP=Normal, CFO=-1.2 KHz\n"
    )
    calls = {"resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        return mib_only_50prb_log, "timeout"

    def fake_resample(meta_path):
        calls["resample"] += 1
        raise AssertionError("resample must not be called for PRB=50")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert calls["resample"] == 0
    assert reports[0].confidence == "partial"
    assert reports[0].pci == 100


def test_decode_populates_metrics_from_csv(tmp_path, monkeypatch):
    """docs/ROADMAP.md M8: run_srsue is asked to write metrics CSV to a path
    plugin.py owns, and decode() must parse it back for the decoded PCI."""
    metrics_csv = (
        "time;cc;earfcn;pci;rsrp;pl;cfo;pci_neigh;rsrp_neigh;cfo_neigh;"
        "dl_mcs;dl_snr;dl_turbo;dl_brate;dl_bler;ul_ta;distance_km;speed_kmph;"
        "ul_mcs;ul_buff;ul_brate;ul_bler;rf_o;rf_u;rf_l;is_attached;"
        "proc_rmem;proc_rmem_kB;proc_vmem_kB;sys_mem;sys_load;thread_count\n"
        "1000;0;1600;100;-90.25;10.00;0.20;n/a;n/a;n/a;10.00;18.25;2.00;500.00;0.0;"
        "0.00;0.00;0.00;0.00;0;0.00;0.0;0.00;0.00;0.00;1.0;10.00;1024;2048;5.00;1.00;5\n"
        "#eof\n"
    )

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        metrics_path = kwargs["metrics_csv_path"]
        metrics_path.write_text(metrics_csv)
        return M2_LOG, "stop_markers"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(23_040_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert reports[0].pci == 100
    assert reports[0].rsrp_dbm == -90.25
    assert reports[0].snr_db == 18.25
    assert reports[0].rssi_dbm is None
    assert reports[0].rsrq_db is None
    assert reports[0].extra["power_calibrated"] is False


def test_decode_metrics_csv_temp_file_cleaned_up(tmp_path, monkeypatch):
    written_path = {}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        written_path["path"] = kwargs["metrics_csv_path"]
        return M2_LOG, "stop_markers"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(23_040_000.0, tmp_path / "cap.sigmf-data")
    LtePlugin().decode(capture)

    assert not written_path["path"].exists()


# ---------------------------------------------------------------------------
# Survey speed plan phase 3: decode_with_hint / hint_from_row
# ---------------------------------------------------------------------------


def test_hint_from_row_reads_confirmed_n_rb_from_stage_c_detail():
    """docs/PLUGIN_CONTRACT.md §6: for an LTE row, `row["detail"]` IS the
    cell-search's own `row_detail()` dict (tools/survey_classify.py), so
    `n_rb` is a direct key -- not nested under a further "cellsearch" key."""
    assert LtePlugin().hint_from_row({"detail": {"n_rb": 75, "pci": 100}}) == {"n_rb": 75}


def test_hint_from_row_none_when_n_rb_is_none_or_detail_missing():
    # n_rb disagreement across confirmed cells -> row_detail() already
    # leaves n_rb None; hint_from_row must not guess.
    assert LtePlugin().hint_from_row({"detail": {"n_rb": None, "pci": None}}) is None
    # No detail at all (row didn't classify via the LTE cell search).
    assert LtePlugin().hint_from_row({"detail": None}) is None
    assert LtePlugin().hint_from_row({}) is None


def test_decode_with_hint_n_rb_75_skips_the_native_pass(tmp_path, monkeypatch):
    """A hint confirming n_rb=75 against a non-23.04 MS/s capture must go
    straight to the resample pass -- no native-rate pass at all -- and, when
    that pass decodes, the report is built from it directly."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((data_path, base_srate_hz))
        return M2_LOG, "stop_markers"

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    def fake_read_capture_result(meta_path):
        assert meta_path == resampled_meta
        return _capture_result(23_040_000.0, resampled_data)

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(plugin_module, "read_capture_result", fake_read_capture_result)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode_with_hint(capture, {"n_rb": 75})

    assert calls["resample"] == 1
    assert len(calls["run_srsue"]) == 1
    assert calls["run_srsue"][0] == (resampled_data, 23_040_000.0)
    assert len(reports) == 1
    report = reports[0]
    assert report.confidence == "decoded"
    assert report.pci == 100
    assert report.extra["decode_hint"] == {
        "used": True, "hint": {"n_rb": 75}, "path": "hinted",
        "reason": "Stage C confirmed n_rb=75; resampled straight to "
                  "23.04 MS/s, no native-rate pass run",
    }
    passes = report.extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["resample_hinted"]


def test_decode_with_hint_falls_back_to_full_flow_when_hinted_pass_finds_nothing(
    tmp_path, monkeypatch,
):
    """The hinted resample pass finds no spec-valid Found Cell line -- the
    hinted attempt is discarded and today's full flow (native pass first)
    runs from scratch, exactly as the unhinted decode() would."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((data_path, base_srate_hz))
        if len(calls["run_srsue"]) == 1:
            return NO_CELL_LOG, "eof"  # the hinted resample pass: nothing found
        return M2_LOG, "stop_markers"  # the fallback full flow's native pass: decodes

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    def fake_read_capture_result(meta_path):
        return _capture_result(23_040_000.0, resampled_data)

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(plugin_module, "read_capture_result", fake_read_capture_result)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode_with_hint(capture, {"n_rb": 75})

    assert calls["resample"] == 1  # only the hinted pass resampled
    assert len(calls["run_srsue"]) == 2
    assert calls["run_srsue"][0] == (resampled_data, 23_040_000.0)  # hinted pass
    assert calls["run_srsue"][1] == (tmp_path / "cap.sigmf-data", 30_720_000.0)  # fallback native pass

    assert len(reports) == 1
    report = reports[0]
    assert report.confidence == "decoded"
    assert report.pci == 100
    assert report.extra["decode_hint"] == {
        "used": True, "hint": {"n_rb": 75}, "path": "fallback_full",
        "reason": "hinted resample pass found no spec-valid Found Cell line",
    }
    # Both the discarded hinted pass and the full flow's own pass(es) are
    # recorded -- CLAUDE.md rule 8, a discarded attempt still happened.
    passes = report.extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["resample_hinted", "first"]


@pytest.mark.parametrize("hint", [None, {"n_rb": None}, {"n_rb": 50}])
def test_decode_with_hint_matches_decode_when_hint_is_none_or_unusable(
    tmp_path, monkeypatch, hint,
):
    """hint=None, an n_rb=None hint, or an n_rb that doesn't need a resample
    must all run exactly decode()'s own flow -- same call sequence, same
    decoded cell fields."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((data_path, base_srate_hz))
        return M2_LOG, "stop_markers"

    def fake_resample(meta_path):
        calls["resample"] += 1
        raise AssertionError("resample must not be called")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode_with_hint(capture, hint)
    plain_reports = LtePlugin().decode(capture)

    assert calls["resample"] == 0
    assert len(calls["run_srsue"]) == 2  # one call per decode() invocation above
    assert calls["run_srsue"][0] == calls["run_srsue"][1] == (tmp_path / "cap.sigmf-data", 30_720_000.0)

    assert reports[0].pci == plain_reports[0].pci == 100
    assert reports[0].confidence == plain_reports[0].confidence == "decoded"
    assert reports[0].source == plain_reports[0].source
    assert reports[0].plmn == plain_reports[0].plmn
    hint_detail = reports[0].extra.pop("decode_hint")
    assert hint_detail["used"] is False
    assert hint_detail["path"] == "unhinted"
    assert "decode_hint" not in plain_reports[0].extra

    def _zero_elapsed(extra):
        # decode() and decode_with_hint() ran as two separate real srsue
        # passes here (mocked, but still timed with time.perf_counter()),
        # so their elapsed_s fields -- both in decode_timing and in the
        # (disabled by default) srsue_retry diagnostic -- are real
        # wall-clock noise, not a behavioural difference; zero them before
        # comparing everything else field-for-field.
        for pass_entry in extra["decode_timing"]["passes"]:
            pass_entry["elapsed_s"] = 0.0
        extra["srsue_retry"]["first_pass"]["elapsed_s"] = 0.0
        return extra

    # Apart from the added decode_hint diagnostic (already popped above)
    # and real timing noise (zeroed above), extra is unchanged.
    assert _zero_elapsed(reports[0].extra) == _zero_elapsed(plain_reports[0].extra)


def test_decode_with_hint_no_resample_when_capture_already_at_target_rate(tmp_path, monkeypatch):
    """A hinted n_rb=75 against a capture already at 23.04 MS/s has nothing
    to skip -- must run the plain flow, not the hinted resample pass."""
    calls = {"run_srsue": 0, "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"] += 1
        return M2_LOG, "stop_markers"

    def fake_resample(meta_path):
        calls["resample"] += 1
        raise AssertionError("resample must not be called")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)

    capture = _capture_result(23_040_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode_with_hint(capture, {"n_rb": 75})

    assert calls["resample"] == 0
    assert calls["run_srsue"] == 1
    assert reports[0].extra["decode_hint"]["used"] is False
    assert reports[0].extra["decode_hint"]["path"] == "unhinted"


def test_decode_with_hint_fallback_respects_d48_rejection(tmp_path, monkeypatch):
    """D48: a hinted pass whose only 'Found Cell:' line is spec-impossible
    must be treated the same as no cell found at all -- fall back."""
    impossible_log = "Found Cell:  Mode=FDD, PCI=1, PRB=150, Ports=2, CP=Normal, CFO=0.3 KHz\n"

    calls = {"run_srsue": []}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(base_srate_hz)
        if len(calls["run_srsue"]) == 1:
            return impossible_log, "timeout"
        return M2_LOG, "stop_markers"

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", lambda meta_path: resampled_meta)
    monkeypatch.setattr(
        plugin_module, "read_capture_result",
        lambda meta_path: _capture_result(23_040_000.0, resampled_data),
    )

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode_with_hint(capture, {"n_rb": 75})

    assert len(calls["run_srsue"]) == 2  # hinted pass, then fallback's native pass
    assert reports[0].extra["decode_hint"]["path"] == "fallback_full"
    assert reports[0].confidence == "decoded"


# ---------------------------------------------------------------------------
# Survey speed plan phase 3, 2026-09-26: one clean srsue retry after timeout
# ---------------------------------------------------------------------------
#
# Evidence: srsue sporadically stalls (every thread asleep on futex/hrtimer,
# ~0% CPU) under CPU or disk-I/O perturbation until DEFAULT_TIMEOUT_S, then
# decodes the identical file in ~1.5s on a fresh process
# (docs/SURVEY_SPEED_PHASE3_20260926.md). `run_srsue_with_reason`'s own
# `stop_reason` ("timeout" | "eof" | "stop_markers" | "closed") is the only
# signal these tests use to decide whether a retry should have fired --
# never elapsed time.

_MIB_ONLY_50PRB_LOG = (
    "Found Cell:  Mode=FDD, PCI=100, PRB=50, Ports=2, CP=Normal, CFO=-1.2 KHz\n"
)
_MIB_ONLY_50PRB_LOG_PCI_ALT = (
    "Found Cell:  Mode=FDD, PCI=101, PRB=50, Ports=2, CP=Normal, CFO=-1.1 KHz\n"
)
_MIB_ONLY_75PRB_LOG = (
    "Found Cell:  Mode=FDD, PCI=100, PRB=75, Ports=2, CP=Normal, CFO=0.3 KHz\n"
    "ue_sync.c:772: Error receiving samples\n"
)


def test_srsue_retry_off_by_default_matches_today_call_sequence(tmp_path, monkeypatch):
    """`LtePlugin()` with no retry kwargs: a pass that times out with a
    partial decode is NOT retried -- exactly one srsue call, report built
    straight from that pass's own (partial) text, byte-for-byte what
    decode() always did."""
    calls = {"run_srsue": []}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(kwargs.get("timeout_s"))
        return _MIB_ONLY_50PRB_LOG, "timeout"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin().decode(capture)

    assert len(calls["run_srsue"]) == 1
    assert reports[0].confidence == "partial"
    assert reports[0].pci == 100
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first"]
    retry_info = reports[0].extra["srsue_retry"]
    assert retry_info["enabled"] is False
    assert retry_info["attempted"] is False
    assert retry_info["trigger"] == "timeout_partial"  # what *would* have fired
    assert retry_info["retry"] is None


def test_srsue_retry_on_non_75prb_native_timeout_with_found_cell(tmp_path, monkeypatch):
    """A non-75-PRB native pass that times out with a Found Cell (no PLMN)
    gets exactly one retry, at retry_timeout_s, as a fresh call -- and the
    report is built from the retry's text."""
    calls = {"run_srsue": []}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(kwargs.get("timeout_s"))
        return M2_LOG, "stop_markers"  # retry decodes cleanly

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    def fake_first_then_retry(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(kwargs.get("timeout_s"))
        if len(calls["run_srsue"]) == 1:
            return _MIB_ONLY_50PRB_LOG, "timeout"
        return M2_LOG, "stop_markers"

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_first_then_retry)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    plugin = LtePlugin(srsue_retry=True, retry_timeout_s=17.5)
    reports = plugin.decode(capture)

    assert len(calls["run_srsue"]) == 2
    assert calls["run_srsue"][0] == plugin_module.DEFAULT_TIMEOUT_S
    assert calls["run_srsue"][1] == 17.5
    assert reports[0].confidence == "decoded"
    assert reports[0].pci == 100  # M2_LOG's own PCI -- report built from the retry
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first", "first_srsue_retry"]
    retry_info = reports[0].extra["srsue_retry"]
    assert retry_info["enabled"] is True
    assert retry_info["attempted"] is True
    assert retry_info["trigger"] == "timeout_partial"
    assert retry_info["first_pass"]["found_cell"] == {"pci": 100, "prb": 50}
    assert retry_info["retry"]["timed_out"] is False


def test_srsue_retry_when_retry_also_times_out_no_second_retry(tmp_path, monkeypatch):
    """The retry itself timing out builds the report from the retry's own
    (still-partial) text -- and does not trigger a second retry."""
    calls = {"run_srsue": []}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(kwargs.get("timeout_s"))
        if len(calls["run_srsue"]) == 1:
            return _MIB_ONLY_50PRB_LOG, "timeout"  # first pass: PCI 100, times out
        return _MIB_ONLY_50PRB_LOG_PCI_ALT, "timeout"  # retry: PCI 101, times out too

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    plugin = LtePlugin(srsue_retry=True)
    reports = plugin.decode(capture)

    assert len(calls["run_srsue"]) == 2  # first + one retry, never a third call
    assert reports[0].confidence == "partial"
    assert reports[0].pci == 101  # the retry's own PCI -- rule 11, no argmax
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first", "first_srsue_retry"]
    retry_info = reports[0].extra["srsue_retry"]
    assert retry_info["attempted"] is True
    assert retry_info["retry"]["timed_out"] is True
    # First (PCI 100) vs retry (PCI 101) disagree -- recorded, not reconciled.
    assert retry_info["disagreement"] == {
        "first_pass_found_cell": {"pci": 100, "prb": 50},
        "retry_found_cell": {"pci": 101, "prb": 50},
    }


def test_srsue_retry_75prb_timeout_goes_to_resample_not_native_retry(tmp_path, monkeypatch):
    """The 75-PRB/no-PLMN native-pass timeout is today's resample trigger
    and takes priority over a native retry -- even with retry enabled, the
    75-PRB timeout goes straight to the resample pass, never a native-rate
    srsue retry."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((base_srate_hz, kwargs.get("timeout_s")))
        if len(calls["run_srsue"]) == 1:
            return _MIB_ONLY_75PRB_LOG, "timeout"
        return M2_LOG, "stop_markers"  # the resample pass decodes cleanly

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    def fake_read_capture_result(meta_path):
        return _capture_result(23_040_000.0, resampled_data)

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(plugin_module, "read_capture_result", fake_read_capture_result)

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    plugin = LtePlugin(srsue_retry=True, retry_timeout_s=17.5)
    reports = plugin.decode(capture)

    assert calls["resample"] == 1
    assert len(calls["run_srsue"]) == 2  # native pass, then the resample pass -- no native retry
    assert calls["run_srsue"][0] == (30_720_000.0, plugin_module.DEFAULT_TIMEOUT_S)
    assert calls["run_srsue"][1] == (23_040_000.0, plugin_module.DEFAULT_TIMEOUT_S)
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first", "resample_retry"]
    assert reports[0].confidence == "decoded"


def test_srsue_retry_of_resample_pass_when_it_times_out(tmp_path, monkeypatch):
    """When the 75-PRB resample pass (not the native pass) is the one that
    times out, that resample pass itself gets the one clean retry."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append((base_srate_hz, kwargs.get("timeout_s")))
        n = len(calls["run_srsue"])
        if n == 1:
            return _MIB_ONLY_75PRB_LOG, "timeout"  # native pass -- triggers resample
        if n == 2:
            return _MIB_ONLY_75PRB_LOG, "timeout"  # resample pass -- times out too
        return M2_LOG, "stop_markers"  # resample retry -- decodes

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(
        plugin_module, "read_capture_result",
        lambda meta_path: _capture_result(23_040_000.0, resampled_data),
    )

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    plugin = LtePlugin(srsue_retry=True, retry_timeout_s=17.5)
    reports = plugin.decode(capture)

    assert calls["resample"] == 1  # only one resample -- the retry reuses the resampled file
    assert len(calls["run_srsue"]) == 3
    assert calls["run_srsue"][2] == (23_040_000.0, 17.5)
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["first", "resample_retry", "resample_retry_srsue_retry"]
    assert reports[0].confidence == "decoded"
    assert reports[0].pci == 100


def test_srsue_retry_of_hinted_resample_pass_when_it_times_out(tmp_path, monkeypatch):
    """decode_with_hint(n_rb=75): the hinted resample pass itself is
    subject to the retry policy -- and the retry happens *before* the
    hinted->full-fallback decision, so a retry that recovers a spec-valid
    cell stays on the hinted path (no fallback native pass at all)."""
    calls = {"run_srsue": [], "resample": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"].append(kwargs.get("timeout_s"))
        if len(calls["run_srsue"]) == 1:
            return _MIB_ONLY_75PRB_LOG, "timeout"  # hinted pass times out, partial
        return M2_LOG, "stop_markers"  # hinted retry decodes

    resampled_meta = tmp_path / "cap_rs3on4.sigmf-meta"
    resampled_data = tmp_path / "cap_rs3on4.sigmf-data"
    resampled_data.write_bytes(b"\x00" * 800)

    def fake_resample(meta_path):
        calls["resample"] += 1
        return resampled_meta

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)
    monkeypatch.setattr(plugin_module, "_resample_to_23p04", fake_resample)
    monkeypatch.setattr(
        plugin_module, "read_capture_result",
        lambda meta_path: _capture_result(23_040_000.0, resampled_data),
    )

    capture = _capture_result(30_720_000.0, tmp_path / "cap.sigmf-data")
    plugin = LtePlugin(srsue_retry=True, retry_timeout_s=17.5)
    reports = plugin.decode_with_hint(capture, {"n_rb": 75})

    assert calls["resample"] == 1  # resampled once -- the retry reuses that file
    assert len(calls["run_srsue"]) == 2  # hinted pass + its retry, no fallback native pass
    assert calls["run_srsue"] == [plugin_module.DEFAULT_TIMEOUT_S, 17.5]
    assert reports[0].extra["decode_hint"]["path"] == "hinted"  # retry resolved it -- no fallback
    assert reports[0].confidence == "decoded"
    passes = reports[0].extra["decode_timing"]["passes"]
    assert [p["pass"] for p in passes] == ["resample_hinted", "resample_hinted_srsue_retry"]


def test_srsue_retry_on_no_cell_gated_by_its_own_switch(tmp_path, monkeypatch):
    """A pass that times out with NO `Found Cell:` line at all is not
    retried unless retry_on_no_cell is separately turned on, even with
    srsue_retry itself enabled."""
    calls = {"run_srsue": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"] += 1
        return NO_CELL_LOG, "timeout"  # genuinely timed out with nothing decoded

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")

    # retry_on_no_cell defaults to False even with srsue_retry=True.
    reports = LtePlugin(srsue_retry=True).decode(capture)
    assert calls["run_srsue"] == 1
    assert reports[0].confidence == "unverified"
    retry_info = reports[0].extra["srsue_retry"]
    assert retry_info["trigger"] == "timeout_no_cell"
    assert retry_info["attempted"] is False

    calls["run_srsue"] = 0
    reports = LtePlugin(srsue_retry=True, retry_on_no_cell=True).decode(capture)
    assert calls["run_srsue"] == 2
    retry_info = reports[0].extra["srsue_retry"]
    assert retry_info["attempted"] is True
    assert retry_info["trigger"] == "timeout_no_cell"


def test_srsue_retry_not_triggered_by_eof_or_clean_stop(tmp_path, monkeypatch):
    """A pass that ends by real EOF, or by all stop markers seen, is not a
    timeout -- no retry, however the retry policy is configured."""
    calls = {"run_srsue": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"] += 1
        return NO_CELL_LOG, "eof"  # real EOF, not a stall

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    reports = LtePlugin(srsue_retry=True, retry_on_no_cell=True).decode(capture)

    assert calls["run_srsue"] == 1
    assert reports[0].confidence == "unverified"
    assert reports[0].extra["srsue_retry"]["trigger"] is None
    assert reports[0].extra["srsue_retry"]["attempted"] is False


def test_srsue_retry_not_triggered_by_exception_from_run_srsue(tmp_path, monkeypatch):
    """A real srsue failure (e.g. the binary missing) raises straight out
    of the first pass -- there is no text/stop_reason to retry on, and the
    retry helper is never reached."""
    calls = {"run_srsue": 0}

    def fake_run_srsue(data_path, base_srate_hz, **kwargs):
        calls["run_srsue"] += 1
        raise FileNotFoundError("srsue not found on PATH")

    monkeypatch.setattr(plugin_module, "run_srsue_with_reason", fake_run_srsue)

    capture = _capture_result(15_360_000.0, tmp_path / "cap.sigmf-data")
    with pytest.raises(FileNotFoundError):
        LtePlugin(srsue_retry=True, retry_on_no_cell=True).decode(capture)

    assert calls["run_srsue"] == 1


# ---------------------------------------------------------------------------
# Survey speed plan phase 3: constructor / policy defaults
# ---------------------------------------------------------------------------


def test_lte_plugin_default_construction_has_retry_disabled():
    plugin = LtePlugin()
    assert plugin._retry_policy.enabled is False
    assert plugin._retry_policy.retry_on_no_cell is False
    assert plugin._retry_policy.retry_timeout_s == plugin_module.DEFAULT_RETRY_TIMEOUT_S
