# SPDX-License-Identifier: AGPL-3.0-or-later
"""M21.3 additions to tools/lte_sib1_file's Python half: the optional
`--harq-combine` / `--min-sss-ratio` start and summary fields, the runner's
extra command-line options, and the thin-decoder block that records them.

No hardware, no binary: output is built with `tests/test_lte_sib1_tool.py`'s
consistent-run builder and the runner is driven through its fake executable.
"""

from __future__ import annotations

import json

import pytest

from cellscan.decoders.lte import sib1_tool as t
from tests.test_lte_sib1_tool import (  # noqa: F401  (operator_home is a fixture)
    _make_fake,
    _run,
    make_run,
    operator_home,
    to_text,
)

_SUMMARY_NEW = {"sib1_windows_attempted": 126, "sib1_windows_crc_pass": 123, "sync_locks_rejected": 1}


def _with_options(**start_over):
    lines = make_run(summary_over=dict(_SUMMARY_NEW))
    lines[0].update(start_over)
    return lines


def test_options_present_are_parsed_and_recorded_in_the_thin_decoder_block():
    run = t.parse_jsonl(to_text(_with_options(harq_combine=True, min_sss_ratio=2.0)))
    assert run.start.harq_combine is True and run.start.min_sss_ratio == 2.0
    s = run.summary
    assert (s.sib1_windows_attempted, s.sib1_windows_crc_pass, s.sync_locks_rejected) == (126, 123, 1)
    block = t.report_fields(run)["extra"]["thin_decoder"]
    assert block["options"] == {
        "harq_combine": True, "min_sss_ratio": 2.0, "sib1_windows_attempted": 126,
        "sib1_windows_crc_pass": 123, "sync_locks_rejected": 1,
    }


def test_options_absent_parse_to_none_and_add_no_key_to_the_block():
    run = t.parse_jsonl(to_text(make_run()))
    assert run.start.harq_combine is None and run.start.min_sss_ratio is None
    s = run.summary
    assert s.sib1_windows_attempted is None and s.sib1_windows_crc_pass is None
    assert s.sync_locks_rejected is None
    assert "options" not in t.report_fields(run)["extra"]["thin_decoder"]


def test_only_one_option_on_records_only_its_own_fields():
    lines = make_run(summary_over={"sync_locks_rejected": 3})
    lines[0]["min_sss_ratio"] = 2.0
    run = t.parse_jsonl(to_text(lines))
    assert t.report_fields(run)["extra"]["thin_decoder"]["options"] == {
        "min_sss_ratio": 2.0, "sync_locks_rejected": 3}


@pytest.mark.parametrize("where,key,value", [
    (0, "harq_combine", "yes"),
    (0, "harq_combine", None),
    (0, "min_sss_ratio", -1.0),
    (0, "min_sss_ratio", "2.0"),
    (0, "min_sss_ratio", float("nan")),
    (-1, "sib1_windows_attempted", -1),
    (-1, "sib1_windows_attempted", 1.5),
    (-1, "sib1_windows_crc_pass", True),
    (-1, "sync_locks_rejected", -2),
    (-1, "sync_locks_rejected", None),
])
def test_invalid_option_fields_are_refused(where, key, value):
    lines = _with_options(harq_combine=True, min_sss_ratio=2.0)
    lines[where][key] = value
    text = "\n".join(
        json.dumps(x, allow_nan=True) for x in lines) + "\n"
    with pytest.raises(t.Sib1ToolParseError):
        t.parse_jsonl(text)


def test_windows_crc_pass_may_not_exceed_windows_attempted():
    lines = make_run(summary_over={"sib1_windows_attempted": 5, "sib1_windows_crc_pass": 6})
    with pytest.raises(t.Sib1ToolParseError, match="exceeds"):
        t.parse_jsonl(to_text(lines))


def test_runner_adds_the_options_to_the_command_line_only_when_asked(tmp_path, operator_home, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    exe = _make_fake(tmp_path)

    _run(tmp_path, exe)
    plain = json.loads(log.read_text().splitlines()[-1])["args"]
    assert "--harq-combine" not in plain and "--min-sss-ratio" not in plain

    _run(tmp_path, exe, harq_combine=True, min_sss_ratio=2.0)
    args = json.loads(log.read_text().splitlines()[-1])["args"]
    assert args == plain + ["--harq-combine", "--min-sss-ratio", "2.0"]

    _run(tmp_path, exe, min_sss_ratio=0.0)  # 0 = disabled: no option
    assert json.loads(log.read_text().splitlines()[-1])["args"] == plain


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_runner_refuses_a_bad_min_sss_ratio(tmp_path, operator_home, bad):
    with pytest.raises(ValueError, match="min_sss_ratio"):
        _run(tmp_path, _make_fake(tmp_path), min_sss_ratio=bad)
