# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/decoders/nr/ssb_file_test_runner.py.

No hardware and no real ssb_file_test: subprocess.run is monkeypatched.

The measured fact this wrapper's shape rests on (docs/NR_DECODER.md §5.1):
`ssb_file_test` exits on its own with rc=0 in 1.6 s for a 2 s buffer, so this
is the grgsm_decode shape -- a plain bounded subprocess.run() -- not srsue's
D18 stream-until-marker-then-kill loop. What is under test here is the command
line built, the windowing recipe of §4.6, and the fact that rc=0 says nothing
about whether a cell was found.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cellscan.decoders.nr.ssb_file_test_runner import (
    BYTES_PER_CF32_SAMPLE,
    CRC_OK_MARKER,
    DEFAULT_WINDOW_DURATION_S,
    SsbFileTestError,
    default_ssb_file_test_binary,
    run_ssb_file_test,
    run_ssb_file_test_windowed,
)
from cellscan.model.nr_constants import SSB_DEFAULT_PERIODICITY_MS, SSB_HALF_FRAME_MS

_DATA = Path(__file__).parent / "data" / "nr"

_DECODE_TEXT = (_DATA / "ssb_file_test_mib_decode_a.log").read_text()
_NO_CELL_TEXT = (_DATA / "ssb_file_test_crc_ko_after_measure.log").read_text()
_NO_MIB_TEXT = (_DATA / "ssb_file_test_synthetic_no_mib.log").read_text()

_RATE_HZ = 15_360_000.0
_CENTRE_HZ = 2_673_000_000.0
_SSB_HZ = 2_668_800_000.0


class _FakeCompletedProcess:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _write_capture(path: Path, n_samples: int) -> Path:
    path.write_bytes(b"\x00" * (n_samples * BYTES_PER_CF32_SAMPLE))
    return path


def test_command_line_matches_the_stage_c_invocation(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)
    captured: dict[str, object] = {}

    def fake_run(command, capture_output, text, timeout):
        captured["command"] = command
        captured["timeout"] = timeout
        return _FakeCompletedProcess(0, stdout=_DECODE_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    output = run_ssb_file_test(
        data_path,
        sample_rate_hz=_RATE_HZ,
        centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ,
        nof_samples=30_720_000,
        ssb_scs_khz=30,
        duplex="tdd",
        binary=Path("ssb_file_test"),
    )
    assert output == _DECODE_TEXT

    command = [str(part) for part in captured["command"]]
    assert command[0] == "ssb_file_test"
    assert command[command.index("-i") + 1] == str(data_path.resolve())
    # -v is load-bearing: INFO() is gated on the verbose level, so without it
    # the tool prints nothing and every decode looks like a no-cell result.
    assert "-v" in command
    assert command[command.index("-r") + 1] == repr(_RATE_HZ)
    assert command[command.index("-f") + 1] == repr(_CENTRE_HZ)
    assert command[command.index("-F") + 1] == repr(_SSB_HZ)
    assert command[command.index("-n") + 1] == "30720000"
    assert command[command.index("-s") + 1] == "30"
    assert command[command.index("-d") + 1] == "tdd"


def test_stdout_and_stderr_are_both_captured(tmp_path, monkeypatch):
    """srsRAN's INFO() prints to stdout today (measured); docs/NR_DECODER.md
    §4.9 had recorded stderr. Both are read so a logging change upstream
    cannot silently blank the parser's input."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: _FakeCompletedProcess(0, stdout="on-stdout\n", stderr="on-stderr\n"),
    )
    output = run_ssb_file_test(
        data_path, sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, nof_samples=16, binary=Path("ssb_file_test"),
    )
    assert "on-stdout" in output and "on-stderr" in output


def test_a_crc_ko_run_is_a_normal_return_not_an_error(tmp_path, monkeypatch):
    """A synthetic CRC failure exits successfully. The search line carries the verdict."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )
    output = run_ssb_file_test(
        data_path, sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, nof_samples=16, binary=Path("ssb_file_test"),
    )
    assert CRC_OK_MARKER not in output


def test_nonzero_exit_before_any_search_line_raises(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: _FakeCompletedProcess(255, stdout="[ERROR]: Error opening file\n"),
    )
    with pytest.raises(SsbFileTestError, match="Error opening file") as excinfo:
        run_ssb_file_test(
            data_path, sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ,
            ssb_freq_hz=_SSB_HZ, nof_samples=16, binary=Path("ssb_file_test"),
        )
    # The evidence travels with the error rather than being swallowed.
    assert "Error opening file" in excinfo.value.output


def test_nonzero_exit_after_a_search_line_keeps_the_cell(tmp_path, monkeypatch):
    """The cell-found-but-no-MIB case: srsran_pbch_msg_nr_mib_unpack() rejects
    a non-MIB payload and main() exits non-zero *after* printing a crc=OK
    search line. Raising would throw the detection away."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(255, stdout=_NO_MIB_TEXT)
    )
    output = run_ssb_file_test(
        data_path, sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, nof_samples=16, binary=Path("ssb_file_test"),
    )
    assert CRC_OK_MARKER in output
    assert "PBCH-MIB" not in output


def test_timeout_raises(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)

    def fake_run(command, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd=command, timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SsbFileTestError, match="did not finish"):
        run_ssb_file_test(
            data_path, sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ,
            ssb_freq_hz=_SSB_HZ, nof_samples=16, timeout_s=5.0,
            binary=Path("ssb_file_test"),
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"ssb_scs_khz": 60}, "ssb_scs_khz"),
        ({"duplex": "sdd"}, "duplex"),
        ({"nof_samples": 0}, "nof_samples"),
    ],
)
def test_unsupported_arguments_are_refused_before_the_subprocess(
    tmp_path, monkeypatch, kwargs, match
):
    """ssb_file_test.c's parse_args() silently coerces an unrecognised -s to
    30 kHz rather than complaining, so a typo would otherwise decode the wrong
    hypothesis and look like a clean null."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 16)

    def fake_run(*args, **kw):  # pragma: no cover -- must not be reached
        raise AssertionError("subprocess.run should not have been called")

    monkeypatch.setattr(subprocess, "run", fake_run)
    call = dict(
        sample_rate_hz=_RATE_HZ, centre_freq_hz=_CENTRE_HZ, ssb_freq_hz=_SSB_HZ,
        nof_samples=16, binary=Path("ssb_file_test"),
    )
    call.update(kwargs)
    with pytest.raises(ValueError, match=match):
        run_ssb_file_test(data_path, **call)


# --------------------------------------------------------------------------
# The §4.6 windowing recipe
# --------------------------------------------------------------------------


def test_windowing_slices_by_sample_rate_and_stops_at_the_first_decode(
    tmp_path, monkeypatch
):
    """docs/NR_DECODER.md §4.6: srsran_ssb_search() decodes exactly one SSB
    occasion per buffer, so a 5 s capture gets five attempts only if it is cut
    into five. The synthetic process fails the first 1 s window and decodes the second. window_duration_s=1.0 is passed explicitly here --
    this test is about the slicing/stopping mechanics, not about
    DEFAULT_WINDOW_DURATION_S's own value (see
    test_default_window_duration_matches_the_ts_38_213_derivation)."""
    # Five 1 s windows at a scaled-down rate, so the fixture stays small.
    rate_hz = 1000.0
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 5000)
    outputs = [_NO_CELL_TEXT, _DECODE_TEXT, _NO_CELL_TEXT, _NO_CELL_TEXT, _NO_CELL_TEXT]
    calls: list[tuple[int, bytes]] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        slice_path = Path(command[command.index("-i") + 1])
        nof = int(command[command.index("-n") + 1])
        calls.append((nof, slice_path.read_bytes()))
        return _FakeCompletedProcess(0, stdout=outputs[len(calls) - 1])

    monkeypatch.setattr(subprocess, "run", fake_run)

    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=rate_hz, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
    )

    assert len(windows) == 2, "should stop at the first crc=OK, not run all five"
    assert [w.index for w in windows] == [0, 1]
    assert [w.start_sample for w in windows] == [0, 1000]
    assert all(w.nof_samples == 1000 for w in windows)
    assert CRC_OK_MARKER in windows[-1].text
    # Every slice was a whole window's worth of bytes, handed to -n intact.
    assert [nof for nof, _ in calls] == [1000, 1000]
    assert all(len(payload) == 1000 * BYTES_PER_CF32_SAMPLE for _, payload in calls)


def test_windowing_slices_the_right_bytes(tmp_path, monkeypatch):
    """A window must be the samples at its own offset -- an off-by-one here
    would silently analyse the same second five times."""
    rate_hz = 4.0
    data_path = tmp_path / "cap.sigmf-data"
    # 12 samples: 4 per window, each sample a distinct recognisable byte run.
    data_path.write_bytes(b"".join(bytes([i]) * BYTES_PER_CF32_SAMPLE for i in range(12)))
    seen: list[bytes] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        seen.append(Path(command[command.index("-i") + 1]).read_bytes())
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)

    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=rate_hz, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
    )
    assert [w.start_sample for w in windows] == [0, 4, 8]
    assert [payload[0] for payload in seen] == [0, 4, 8]
    assert [payload[-1] for payload in seen] == [3, 7, 11]


def test_windowing_drops_a_trailing_partial_window(tmp_path, monkeypatch):
    """A short buffer changes which single occasion the argmax lands on, for
    no benefit -- so the remainder is dropped, not run short."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 2500)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )
    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=1000.0, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
    )
    assert [(w.start_sample, w.nof_samples) for w in windows] == [(0, 1000), (1000, 1000)]


def test_a_capture_shorter_than_one_window_runs_nothing(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 100)

    def fake_run(*args, **kw):  # pragma: no cover -- must not be reached
        raise AssertionError("subprocess.run should not have been called")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_ssb_file_test_windowed(
        data_path, sample_rate_hz=1000.0, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
    ) == []


def test_stop_on_first_decode_can_be_turned_off(tmp_path, monkeypatch):
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 3000)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_DECODE_TEXT)
    )
    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=1000.0, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
        stop_on_first_decode=False,
    )
    assert len(windows) == 3


def test_only_one_slice_is_on_disk_at_a_time(tmp_path, monkeypatch):
    """At 15.36 MS/s a 1 s slice is 123 MB and a 5 s capture is 614 MB; the
    windowing must not materialise the whole capture a second time."""
    data_path = _write_capture(tmp_path / "cap.sigmf-data", 5000)
    peaks: list[int] = []

    def fake_run(command, capture_output, text, timeout):
        command = [str(part) for part in command]
        slice_dir = Path(command[command.index("-i") + 1]).parent
        peaks.append(sum(p.stat().st_size for p in slice_dir.iterdir()))
        return _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)

    monkeypatch.setattr(subprocess, "run", fake_run)
    run_ssb_file_test_windowed(
        data_path, sample_rate_hz=1000.0, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, window_duration_s=1.0, binary=Path("ssb_file_test"),
    )
    assert peaks and max(peaks) == 1000 * BYTES_PER_CF32_SAMPLE


def test_a_caller_supplied_sample_count_that_disagrees_is_flagged(
    tmp_path, monkeypatch, caplog
):
    """`ota:sample_count` from the `.sigmf-meta` against the file's own length.
    CLAUDE.md rule 8: surfaced, never reconciled silently."""
    import logging

    data_path = _write_capture(tmp_path / "cap.sigmf-data", 3000)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )
    with caplog.at_level(
        logging.WARNING, logger="cellscan.decoders.nr.ssb_file_test_runner"
    ):
        windows = run_ssb_file_test_windowed(
            data_path, sample_rate_hz=1000.0, centre_freq_hz=_CENTRE_HZ,
            ssb_freq_hz=_SSB_HZ, total_samples=2000, window_duration_s=1.0,
            binary=Path("ssb_file_test"),
        )
    assert len(windows) == 2
    assert "3000" in caplog.text and "2000" in caplog.text


def test_the_pinned_binary_is_where_stage_c_left_it():
    """docs/NR_DECODER.md §4.9: a *test* binary, built today only because
    `make` builds everything. Asserted explicitly rather than discovered
    missing at decode time. Skipped where the submodule is not built -- this
    is a build artifact, not hardware."""
    try:
        binary = default_ssb_file_test_binary()
    except FileNotFoundError:
        pytest.skip("srsRAN_4G submodule not built; run scripts/build_srsran.sh")
    assert binary.is_file()


# --------------------------------------------------------------------------
# §7 (2026-09-18): the 25 ms window fix
# --------------------------------------------------------------------------


def test_default_window_duration_matches_the_ts_38_213_derivation():
    """DEFAULT_WINDOW_DURATION_S is 20 ms (assumed SSB periodicity, TS 38.213
    §4.1) + 5 ms (the half-frame an SS burst is confined to), not a re-derived
    literal -- so a future edit to either nr_constants.py value moves this
    default with it instead of silently drifting apart."""
    assert DEFAULT_WINDOW_DURATION_S == (
        SSB_DEFAULT_PERIODICITY_MS + SSB_HALF_FRAME_MS
    ) / 1000.0
    assert DEFAULT_WINDOW_DURATION_S == 0.025


def test_default_window_slices_a_quarter_second_block_into_ten_windows(
    tmp_path, monkeypatch
):
    """A retained Stage C block is 0.25 s (docs/NR_DECODER.md §7); at the new
    25 ms default that is exactly ten whole windows, i.e. ten independent
    argmax attempts instead of the old default's one."""
    rate_hz = 1000.0  # scaled down so the fixture stays small
    window_samples = int(round(rate_hz * DEFAULT_WINDOW_DURATION_S))
    data_path = _write_capture(tmp_path / "cap.sigmf-data", window_samples * 10)

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeCompletedProcess(0, stdout=_NO_CELL_TEXT)
    )

    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=rate_hz, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, binary=Path("ssb_file_test"),
    )
    assert len(windows) == 10
    assert all(w.nof_samples == window_samples for w in windows)


def test_default_window_stops_at_the_first_crc_ok_among_ten(tmp_path, monkeypatch):
    """search_mib/confirm run up to ten 25 ms windows over a 0.25 s block per
    duplex hypothesis and stop at the first crc=OK -- exercised here directly
    against run_ssb_file_test_windowed, the function both callers share."""
    rate_hz = 1000.0
    window_samples = int(round(rate_hz * DEFAULT_WINDOW_DURATION_S))
    data_path = _write_capture(tmp_path / "cap.sigmf-data", window_samples * 10)
    # crc=OK only on the sixth window.
    outputs = [_NO_CELL_TEXT] * 5 + [_DECODE_TEXT] + [_NO_CELL_TEXT] * 4
    calls: list[int] = []

    def fake_run(command, capture_output, text, timeout):
        calls.append(1)
        return _FakeCompletedProcess(0, stdout=outputs[len(calls) - 1])

    monkeypatch.setattr(subprocess, "run", fake_run)

    windows = run_ssb_file_test_windowed(
        data_path, sample_rate_hz=rate_hz, centre_freq_hz=_CENTRE_HZ,
        ssb_freq_hz=_SSB_HZ, binary=Path("ssb_file_test"),
    )
    assert len(windows) == 6
    assert CRC_OK_MARKER in windows[-1].text
    assert len(calls) == 6, "must not run windows past the first crc=OK"
