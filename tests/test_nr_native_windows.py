# SPDX-License-Identifier: AGPL-3.0-or-later
"""M29 (docs/ARCHITECTURE.md D73): native multi-window NR tool wrapper, the
opt-in switch, its fallback, and flag threading. No hardware and no built
binary needed: the wrapper is exercised against captured crc=KO tool output
saved under tests/data/nr/ (README_nr_ssb_windows_file_fixtures.md)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from cellscan import cli
from cellscan.decoders.nr import native_windows as nw
from cellscan.decoders.nr import plugin as plug
from cellscan.decoders.nr.parsers import parse_ssb_file_test
from cellscan.decoders.nr.ssb_file_test_runner import SsbFileTestWindow
from cellscan.survey import nr_confirm

DATA = Path(__file__).parent / "data" / "nr"
SYNTH = (DATA / "nr_ssb_windows_file_synthetic_5windows.jsonl").read_text()
KO3 = (DATA / "nr_ssb_windows_file_crc_ko_3windows.jsonl").read_text()
RATE = 15_360_000.0
WIN = 384_000  # 25 ms at 15.36 MS/s

pytestmark = pytest.mark.usefixtures("_thermal_safety_isolated")


def _data_file(tmp_path: Path, n_windows: int) -> Path:
    path = tmp_path / "x.cf32"
    with path.open("wb") as fh:
        fh.truncate(n_windows * WIN * 8)  # sparse; the fake tool never reads it
    return path


def _fake_run(monkeypatch, *, stdout="", returncode=0, stderr="", seen=None, raises=None):
    def fake(command, **kwargs):
        if seen is not None:
            seen.append(command)
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(nw.subprocess, "run", fake)


@pytest.fixture
def fake_binary(tmp_path: Path) -> Path:
    b = tmp_path / "nr_ssb_windows_file"
    b.write_text("#!/bin/sh\n")
    return b


def _run(tmp_path, binary, n_windows, **kw):
    return nw.run_native_windowed(
        _data_file(tmp_path, n_windows), sample_rate_hz=RATE, centre_freq_hz=2668.80e6,
        ssb_freq_hz=2668.80e6, binary=binary, **kw,
    )


def test_text_of_each_window_is_the_stock_text_and_parses(monkeypatch, tmp_path, fake_binary):
    _fake_run(monkeypatch, stdout=SYNTH)
    windows = _run(tmp_path, fake_binary, 5, stop_on_first_decode=False)
    assert [w.index for w in windows] == [0, 1, 2, 3, 4]
    assert [w.start_sample for w in windows] == [i * WIN for i in range(5)]
    assert all(isinstance(w, SsbFileTestWindow) and w.nof_samples == WIN for w in windows)
    expected_text = [json.loads(line)["text"] for line in SYNTH.splitlines()]
    assert [w.text for w in windows] == expected_text
    pcis = [parse_ssb_file_test(w.text).search.pci for w in windows]
    assert pcis == [201, 202, 201, 100, 201]
    assert all(parse_ssb_file_test(w.text).search.crc_ok for w in windows)
    # The cell-found-but-not-a-MIB window: search line only, null MIB (rule 8).
    assert parse_ssb_file_test(windows[4].text).mib is None
    assert parse_ssb_file_test(windows[0].text).mib is not None


def test_first_hit_mode_passes_stop_flag_and_returns_one_window(monkeypatch, tmp_path, fake_binary):
    seen: list = []
    first_only = SYNTH.splitlines()[0] + "\n"
    _fake_run(monkeypatch, stdout=first_only, seen=seen)
    windows = _run(tmp_path, fake_binary, 5)  # stop_on_first_decode defaults True
    assert len(windows) == 1 and windows[0].index == 0
    cmd = seen[0]
    assert "-S" in cmd and cmd[cmd.index("-n") + 1] == str(WIN) and cmd[cmd.index("-c") + 1] == "5"
    assert cmd[cmd.index("-s") + 1] == "30" and cmd[cmd.index("-d") + 1] == "tdd"
    assert cmd[cmd.index("-r") + 1] == repr(RATE) and cmd[cmd.index("-t") + 1] == str(WIN)


def test_collect_all_mode_does_not_pass_stop_flag(monkeypatch, tmp_path, fake_binary):
    seen: list = []
    _fake_run(monkeypatch, stdout=KO3, seen=seen)
    windows = _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)
    assert len(windows) == 3 and "-S" not in seen[0]
    assert not any(parse_ssb_file_test(w.text).decoded for w in windows)


def test_capture_shorter_than_one_window_runs_nothing(tmp_path, fake_binary):
    assert _run(tmp_path, fake_binary, 0) == []


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        (dict(returncode=3, stderr="short read"), "exited 3"),
        (dict(stdout="not json\n"), "not JSON"),
        (dict(stdout="[1]\n"), "not an object"),
        (dict(stdout=""), "returned 0 of 3"),
        (dict(raises=subprocess.TimeoutExpired("x", 1)), "timed out"),
        (dict(raises=OSError("nope")), "could not be started"),
    ],
)
def test_tool_failures_raise_native_error(monkeypatch, tmp_path, fake_binary, kwargs, needle):
    _fake_run(monkeypatch, **kwargs)
    with pytest.raises(nw.NativeWindowsError, match=needle):
        _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)


def test_search_error_record_raises(monkeypatch, tmp_path, fake_binary):
    rec = {"window": 0, "start_sample": 0, "nof_samples": WIN, "status": "error", "error": "srsran_ssb_search failed"}
    _fake_run(monkeypatch, stdout=json.dumps(rec) + "\n")
    with pytest.raises(nw.NativeWindowsError, match="srsran_ssb_search failed"):
        _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)


def test_inconsistent_records_are_rejected(monkeypatch, tmp_path, fake_binary):
    lines = [json.loads(line) for line in KO3.splitlines()]
    bad_crc = [dict(lines[0], crc=True), *lines[1:]]
    _fake_run(monkeypatch, stdout="\n".join(json.dumps(r) for r in bad_crc))
    with pytest.raises(nw.NativeWindowsError, match="crc field disagrees"):
        _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)
    bad_geo = [dict(lines[0], start_sample=5), *lines[1:]]
    _fake_run(monkeypatch, stdout="\n".join(json.dumps(r) for r in bad_geo))
    with pytest.raises(nw.NativeWindowsError, match="does not match"):
        _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)
    no_text = [dict(lines[0], text=""), *lines[1:]]
    _fake_run(monkeypatch, stdout="\n".join(json.dumps(r) for r in no_text))
    with pytest.raises(nw.NativeWindowsError, match="no text"):
        _run(tmp_path, fake_binary, 3, stop_on_first_decode=False)


def test_missing_binary_raises_native_error(tmp_path):
    with pytest.raises(nw.NativeWindowsError, match="not found"):
        _run(tmp_path, tmp_path / "absent", 3)


def test_bad_hypothesis_values_are_rejected_like_the_stock_runner(tmp_path, fake_binary):
    with pytest.raises(ValueError):
        _run(tmp_path, fake_binary, 3, ssb_scs_khz=20)
    with pytest.raises(ValueError):
        _run(tmp_path, fake_binary, 3, duplex="half")


# --- search_mib switch and fallback -----------------------------------------


def _stock_windows(n=3):
    text = KO3.splitlines()[0]
    return [SsbFileTestWindow(i, i * WIN, WIN, json.loads(text)["text"]) for i in range(n)]


def _search(tmp_path, **kw):
    return plug.search_mib(
        _data_file(tmp_path, 3), sample_rate_hz=RATE, capture_centre_hz=2668.80e6,
        ssb_freq_hz=2668.80e6, ssb_scs_khz=30, window_duration_s=0.025, **kw,
    )


def test_default_never_touches_the_native_path(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("native path used while switched off")

    monkeypatch.setattr(plug, "run_native_windowed", boom)
    monkeypatch.setattr(plug, "run_ssb_file_test_windowed", lambda *a, **k: _stock_windows())
    result = _search(tmp_path)
    assert result.native is None and result.attempted and not result.cell_found
    assert result.n_windows_run == 6  # 3 windows x (tdd, fdd)


def test_switch_on_uses_native_and_records_it(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(plug, "run_native_windowed", lambda *a, **k: calls.append(k) or _stock_windows())
    monkeypatch.setattr(
        plug, "run_ssb_file_test_windowed",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("stock used")),
    )
    result = _search(tmp_path, native_windows=True)
    assert len(calls) == 2  # one process per hypothesis: tdd, fdd
    assert result.native == {
        "requested": True, "hypotheses_native": 2, "hypotheses_stock_fallback": 0, "fallbacks": [],
    }


def test_native_failure_falls_back_to_stock_with_reason(monkeypatch, tmp_path, caplog):
    def fail(*a, **k):
        raise nw.NativeWindowsError("native tool exited 4")

    monkeypatch.setattr(plug, "run_native_windowed", fail)
    monkeypatch.setattr(plug, "run_ssb_file_test_windowed", lambda *a, **k: _stock_windows())
    with caplog.at_level("WARNING"):
        result = _search(tmp_path, native_windows=True)
    assert result.native["hypotheses_native"] == 0 and result.native["hypotheses_stock_fallback"] == 2
    assert [f["duplex"] for f in result.native["fallbacks"]] == ["tdd", "fdd"]
    assert all("exited 4" in f["reason"] for f in result.native["fallbacks"])
    assert "running the stock ssb_file_test path" in caplog.text
    assert result.n_windows_run == 6 and result.error is None


def test_fallback_to_a_stock_failure_is_still_an_error_not_a_fabrication(monkeypatch, tmp_path):
    from cellscan.decoders.nr.ssb_file_test_runner import SsbFileTestError

    monkeypatch.setattr(plug, "run_native_windowed", lambda *a, **k: (_ for _ in ()).throw(nw.NativeWindowsError("x")))
    monkeypatch.setattr(plug, "run_ssb_file_test_windowed", lambda *a, **k: (_ for _ in ()).throw(SsbFileTestError("bad")))
    result = _search(tmp_path, native_windows=True)
    assert result.error is not None and "bad" in result.error and not result.cell_found
    assert result.native["hypotheses_stock_fallback"] == 1


def test_native_decode_reaches_a_cell_report_through_the_plugin_grouping(monkeypatch, tmp_path):
    windows = [
        SsbFileTestWindow(i, i * WIN, WIN, json.loads(line)["text"])
        for i, line in enumerate(SYNTH.splitlines())
    ]
    monkeypatch.setattr(plug, "run_native_windowed", lambda *a, **k: windows)
    result = _search(tmp_path, native_windows=True, collect_all=True, duplex_candidates=("tdd",))
    assert result.cell_found
    assert sorted({d.pci for d in result.decodes}) == [100, 201, 202]  # rule 11: every PCI kept
    assert result.native["hypotheses_native"] == 1


# --- plugin / confirmer / registration ---------------------------------------


def test_plugin_default_is_stock_and_option_is_stored():
    assert plug.NrPlugin().native_windows is False
    assert plug.NrPlugin(native_windows=True).native_windows is True


def test_register_plugin_forwards_options():
    from cellscan.decoders import nr
    from cellscan.decoders.registry import get

    nr.register_plugin(native_windows=True)
    assert get("nr").native_windows is True
    nr.register_plugin()
    assert get("nr").native_windows is False


def test_confirm_record_is_unchanged_when_off_and_carries_native_when_on(monkeypatch, tmp_path):
    seen = {}

    def fake_search_mib(*a, **k):
        seen.update(k)
        return plug.MibSearchResult(
            attempted=True, cell_found=False, duplex_tried=("tdd", "fdd"), n_windows_run=6, elapsed_s=0.1,
            native=({"requested": True, "hypotheses_native": 2, "hypotheses_stock_fallback": 0, "fallbacks": []}
                    if k.get("native_windows") else None),
        )

    monkeypatch.setattr(nr_confirm, "search_mib", fake_search_mib)
    common = dict(sample_rate_hz=RATE, capture_centre_hz=2668.80e6, ssb_freq_hz=2668.80e6, ssb_scs_khz=30)
    off = nr_confirm.confirm(tmp_path / "x", **common)
    assert seen["native_windows"] is False and "native_windows" not in off.as_record()
    on = nr_confirm.confirm(tmp_path / "x", native_windows=True, **common)
    assert seen["native_windows"] is True and on.as_record()["native_windows"]["hypotheses_native"] == 2


# --- flag threading -----------------------------------------------------------


def test_cli_flag_defaults_on_and_parses():
    # Default ON since 2026-10-04 (operator decision); --no- is the kill switch.
    p = cli.build_parser()
    assert p.parse_args(["survey"]).nr_native_windows is True
    assert p.parse_args(["survey", "--nr-native-windows"]).nr_native_windows is True
    assert p.parse_args(["survey", "--no-nr-native-windows"]).nr_native_windows is False


def test_dispatch_tool_flag_builds_nr_options(monkeypatch, tmp_path):
    import tools.survey_dispatch_capture as dc

    def captured_for(extra):
        captured: dict = {}

        def fake_register_all(*args):
            captured["args"] = args
            raise RuntimeError("stop-after-register")

        monkeypatch.setattr(dc, "_register_all", fake_register_all)
        argv = ["--scores", str(tmp_path / "s.jsonl"), "--masks-dir", str(tmp_path),
                "--session-dir", str(tmp_path), "--sweep-id", "NATIVE_TEST", *extra]
        with pytest.raises(RuntimeError, match="stop-after-register"):
            dc.main(argv)
        return captured["args"]

    # Default ON since 2026-10-04; --no-nr-native-windows gives the previous call shape.
    assert len(captured_for(["--no-nr-native-windows"])) == 1
    for extra in ([], ["--nr-native-windows"]):
        args = captured_for(extra)
        assert len(args) == 2 and args[1] == {"native_windows": True}


def test_register_all_passes_nr_options_and_default_call_is_unchanged(monkeypatch):
    import tools.survey_dispatch_capture as dc

    calls = []
    monkeypatch.setattr(dc, "register_lte_plugin", lambda **k: None)
    monkeypatch.setattr(dc, "register_gsm_plugin", lambda: None)
    monkeypatch.setattr(dc, "register_wcdma_plugin", lambda: None)
    monkeypatch.setattr(dc, "register_nr_plugin", lambda **k: calls.append(k))
    dc._register_all(None)
    dc._register_all(None, {"native_windows": True})
    assert calls == [{}, {"native_windows": True}]


def test_decode_pool_initargs_gain_nr_options_only_when_requested(monkeypatch):
    import tools.survey_dispatch_capture as dc

    captured = {}

    class FakeExecutor:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(dc.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(dc.cpu_policy, "clamp_workers", lambda role, n: n)
    dc.DecodePool(max_workers=2, lte_options={"a": 1})
    assert captured["initargs"] == ({"a": 1},)
    dc.DecodePool(max_workers=2, lte_options={"a": 1}, nr_options={"native_windows": True})
    assert captured["initargs"] == ({"a": 1}, {"native_windows": True})


def test_decode_worker_init_forwards_nr_options(monkeypatch):
    import tools.survey_dispatch_capture as dc

    got = []
    monkeypatch.setattr(dc, "_register_all", lambda *a: got.append(a))
    monkeypatch.setattr(dc.cpu_policy, "apply_worker_policy", lambda role: None)
    dc._decode_worker_init({"x": 1})
    dc._decode_worker_init({"x": 1}, {"native_windows": True})
    assert got == [({"x": 1},), ({"x": 1}, {"native_windows": True})]


@pytest.mark.parametrize(
    "flags,on", [([], True), (["--nr-native-windows"], True), (["--no-nr-native-windows"], False)]
)
def test_survey_forwards_native_flag_to_stage_c_and_stage_e_per_default_and_kill_switch(
    tmp_path, monkeypatch, flags, on, _lte_helper_stand_in
):
    from tests.test_cli import _patch_through_stage_c
    import tools.survey_classify as classify_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool

    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)
    incremental_kwargs: list[dict] = []

    def fake_run_incremental(session_dir, masks_dir, output, **kwargs):
        incremental_kwargs.append(kwargs)
        return 0, {}

    monkeypatch.setattr(classify_tool, "run_incremental", fake_run_incremental)
    dispatch_argvs: list[list[str]] = []
    original = dispatch_capture_tool.main

    def spy(argv, *, row_batches=None):
        dispatch_argvs.append(argv)
        return original(argv, row_batches=row_batches)

    monkeypatch.setattr(dispatch_capture_tool, "main", spy)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "NATIVE_FLAG_TEST", "--allow-hot-start", "--allow-low-disk", *flags])
    cli._run_survey(args)

    assert dispatch_argvs, "dispatch never ran"
    assert ("--nr-native-windows" in dispatch_argvs[0]) is on
    assert ("--no-nr-native-windows" in dispatch_argvs[0]) is (not on)
    assert incremental_kwargs and (incremental_kwargs[0].get("nr_native_windows") is True) is on


def test_classify_one_threads_flag_to_classify_capture(monkeypatch):
    import tools.survey_classify as sc

    seen = []
    monkeypatch.setattr(sc, "classify_capture", lambda *a, **k: seen.append((a, k)) or ([], {}))
    sc._classify_one({}, [], (), None)
    sc._classify_one({}, [], (), None, nr_native_windows=True)
    assert seen[0][1] == {} and seen[1][1] == {"nr_native_windows": True}


def test_survey_default_on_missing_native_binary_warns_and_does_not_block(
    tmp_path, monkeypatch, caplog, _lte_helper_stand_in
):
    """Default ON with the native tool unbuilt: one start-of-survey WARNING, and
    the survey is not refused (NR degrades to stock per hypothesis)."""
    from tests.test_cli import _patch_through_stage_c
    import tools.survey_classify as classify_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool

    monkeypatch.chdir(tmp_path)
    _patch_through_stage_c(monkeypatch, dispatch_rc=1)

    def missing():
        raise nw.NativeWindowsError("build/nr_ssb_windows_file/nr_ssb_windows_file not found")

    monkeypatch.setattr(cli, "default_native_binary", missing)
    monkeypatch.setattr(classify_tool, "run_incremental", lambda *a, **k: (0, {}))
    monkeypatch.setattr(dispatch_capture_tool, "main", lambda argv, *, row_batches=None: 1)
    args = cli.build_parser().parse_args(["survey", "--sweep-id", "NATIVE_MISSING_TEST", "--allow-hot-start", "--allow-low-disk"])
    with caplog.at_level("WARNING"):
        cli._run_survey(args)
    msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("native NR tool is missing" in m and "stock ssb_file_test" in m for m in msgs)
    assert not any("refus" in r.getMessage() for r in caplog.records if "native" in r.getMessage())


def test_unbuilt_native_binary_degrades_to_stock_with_warning_and_reason(monkeypatch, tmp_path, caplog):
    """Real run_native_windowed with a binary that does not exist: no exception
    reaches the caller; stock runs per hypothesis; reason recorded; WARNING logged."""
    monkeypatch.setattr(plug, "run_ssb_file_test_windowed", lambda *a, **k: _stock_windows())
    with caplog.at_level("WARNING"):
        result = _search(tmp_path, native_windows=True, native_binary=tmp_path / "does_not_exist")
    assert result.native["hypotheses_native"] == 0 and result.native["hypotheses_stock_fallback"] == 2
    assert all("not found" in f["reason"] for f in result.native["fallbacks"])
    assert "running the stock ssb_file_test path" in caplog.text
    assert result.error is None
