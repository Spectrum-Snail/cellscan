# SPDX-License-Identifier: AGPL-3.0-or-later
"""M21.3: `tools/lte_cellsearch_file --all-pcis` on the Python side.

The helper itself is exercised by tests/test_lte_cellsearch.py's binary tests
(unchanged); here: the optional `detections` / `n_detected_frames` /
`cell_elapsed_s` fields, the `run_helper` command line, the pass-through of
`all_pcis` to both helper runs of `scan_iq`, and -- the Stage C guarantee --
that with the flag off no new key reaches `CentreResult.as_record()` or
`row_detail()`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cellscan.survey import lte_cellsearch as lc

_DATA = Path(__file__).parent / "data" / "lte_cellsearch"


def _lines() -> list[dict]:
    return [json.loads(x) for x in (_DATA / "two_cells.helper_stdout.jsonl").read_text().splitlines()]


def _text(extra: dict | None = None, *, only: int | None = None) -> str:
    lines = _lines()
    if only is not None:
        lines = lines[only:only + 1]
    return "\n".join(json.dumps({**x, **(extra or {})}) for x in lines) + "\n"


def _result(candidates, **kw) -> lc.CentreResult:
    base = dict(centre_hz=800e6, capture_index=1, capture_id="cap", input_rate_hz=30.72e6,
                decimation=16, offset_hz=-5e6, window_s=0.5, passband_clipped=False)
    base.update(kw)
    return lc.CentreResult(**base, candidates=candidates)


def test_optional_fields_present_are_parsed():
    extra = {"detections": 17, "n_detected_frames": 50, "cell_elapsed_s": 0.375}
    cands = lc.parse_helper_output(_text(extra))
    assert all((c.detections, c.n_detected_frames, c.cell_elapsed_s) == (17, 50, 0.375) for c in cands)


def test_optional_fields_absent_are_none():
    cands = lc.parse_helper_output(_text())
    assert all((c.detections, c.n_detected_frames, c.cell_elapsed_s) == (None, None, None) for c in cands)


@pytest.mark.parametrize("extra", [
    {"detections": -1}, {"detections": 1.5}, {"detections": True}, {"detections": None},
    {"n_detected_frames": "50"}, {"cell_elapsed_s": -0.1}, {"cell_elapsed_s": "1"},
])
def test_invalid_optional_fields_are_refused(extra):
    with pytest.raises(lc.HelperError):
        lc.parse_helper_output(_text(extra))


def test_required_fields_are_still_required():
    raw = _lines()[0]
    del raw["crc_passes"]
    with pytest.raises(lc.HelperError, match="lacks"):
        lc.parse_helper_output(json.dumps(raw))


def test_as_record_has_no_new_key_with_the_flag_off():
    cands = lc.parse_helper_output(_text())
    record = _result(cands, screen_candidates=cands).as_record()
    required = set(lc._CANDIDATE_FIELDS)
    for key in ("candidates", "screen_candidates"):
        assert all(set(c) == required for c in record[key])
        assert not any(set(c) & set(lc._CANDIDATE_OPTIONAL_FIELDS) for c in record[key])
    assert record == json.loads(json.dumps(record))


def test_as_record_carries_the_fields_when_the_helper_reported_them():
    extra = {"detections": 3, "n_detected_frames": 50, "cell_elapsed_s": 0.2}
    cands = lc.parse_helper_output(_text(extra))
    record = _result(cands).as_record()
    assert all(c["detections"] == 3 and c["cell_elapsed_s"] == 0.2 for c in record["candidates"])
    assert record["screen_candidates"] is None


def test_row_detail_is_independent_of_the_optional_fields():
    plain = lc.parse_helper_output(_text())
    rich = lc.parse_helper_output(_text({"detections": 3, "n_detected_frames": 50, "cell_elapsed_s": 0.2}))
    assert lc.row_detail(_result(plain)) == lc.row_detail(_result(rich))
    assert not any(set(c) & set(lc._CANDIDATE_OPTIONAL_FIELDS) for c in lc.row_detail(_result(plain))["cells"])


def test_run_helper_command_line(tmp_path, monkeypatch):
    exe = tmp_path / "helper"
    exe.write_text("")
    seen: list[list[str]] = []

    class P:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(lc.subprocess, "run", lambda cmd, **k: seen.append(cmd) or P())
    lc.run_helper(tmp_path / "x.cf32", binary=exe)
    lc.run_helper(tmp_path / "x.cf32", binary=exe, all_pcis=True)
    lc.run_helper(tmp_path / "x.cf32", binary=exe, all_pcis=True, min_detections=2)
    base = [str(exe), "--input", str(tmp_path / "x.cf32"), "--frames", "50"]
    assert seen == [base, base + ["--all-pcis"], base + ["--all-pcis", "--min-detections", "2"]]


def test_run_helper_refuses_incoherent_options(tmp_path):
    exe = tmp_path / "helper"
    exe.write_text("")
    with pytest.raises(ValueError):
        lc.run_helper(tmp_path / "x.cf32", binary=exe, min_detections=2)
    with pytest.raises(ValueError):
        lc.run_helper(tmp_path / "x.cf32", binary=exe, all_pcis=True, min_detections=0)


def test_scan_iq_passes_all_pcis_to_both_the_screen_and_the_confirm_run(monkeypatch):
    confirmed = lc.parse_helper_output(_text())
    calls: list[dict] = []

    def fake_run_helper(data_path, **kw):
        calls.append(kw)
        return confirmed  # has CRC passes: triggers the FIR confirm

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    iq = np.zeros(2 * 30_720_000 // 8, dtype=np.complex64)
    lc.scan_iq(iq, 30.72e6, 800e6, [800e6], all_pcis=True)
    assert len(calls) == 2 and all(c.get("all_pcis") is True for c in calls)


def test_scan_iq_flag_off_calls_run_helper_exactly_as_before(monkeypatch):
    calls: list[dict] = []

    def fake_run_helper(data_path, *, frames, binary):  # the pre-M21.3 signature
        calls.append({"frames": frames, "binary": binary})
        return lc.parse_helper_output(_text())

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    iq = np.zeros(2 * 30_720_000 // 8, dtype=np.complex64)
    lc.scan_iq(iq, 30.72e6, 800e6, [800e6])
    assert len(calls) == 2
