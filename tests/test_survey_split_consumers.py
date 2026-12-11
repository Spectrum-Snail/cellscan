# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage C assigns audit frequencies to one capture window each.
Stage E respects the receiver bandwidth when a candidate spans a wide block.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import tools.survey_dispatch_capture as dc
from cellscan.decoders import registry
from cellscan.decoders.lte.plugin import LtePlugin
from cellscan.decoders.nr.plugin import CAPTURE_RATE_HZ as NR_RATE_HZ, NrPlugin
from cellscan.survey.hypotheses import (
    SurveyBlock,
    Technology,
    hypotheses_for_block,
)
from cellscan.survey.targeted import passband_hz, split_for_capture
from tools.survey_classify import _extras_for_capture, extra_centre_owners

SYNTHETIC_NR_HZ = 2_673_750_000.0


def _block(low_hz: float, high_hz: float) -> SurveyBlock:
    return SurveyBlock(
        low_hz=low_hz, high_hz=high_hz, peak_hz=(low_hz + high_hz) / 2.0,
        peak_over_floor_db=20.0, n_bins=100, tiles=(0,),
    )


@pytest.fixture(scope="module")
def synthetic_windows() -> list[tuple]:
    """Split a synthetic n7 block with a fixed maximum window span."""
    block = _block(2_636_000_000.0, 2_687_000_000.0)
    return split_for_capture(block, hypotheses_for_block(block), max_width_hz=24e6)


def test_windows_overlap_so_the_old_rule_matched_several(synthetic_windows):
    covering = [
        i for i, (b, _) in enumerate(synthetic_windows)
        if b.low_hz - 1e6 <= SYNTHETIC_NR_HZ <= b.high_hz + 1e6
    ]
    assert len(covering) > 1


def test_known_carrier_has_exactly_one_owner_holding_its_hypothesis(synthetic_windows):
    owners = extra_centre_owners(synthetic_windows, (SYNTHETIC_NR_HZ,))
    owner = owners[SYNTHETIC_NR_HZ]
    hyps = synthetic_windows[owner][1]
    assert any(h.centre_hz == SYNTHETIC_NR_HZ and h.technology is Technology.NR for h in hyps)
    attached = [
        i for i in range(len(synthetic_windows))
        if SYNTHETIC_NR_HZ in _extras_for_capture(
            {"kind": "block", "index": i, "block_low_hz": 0.0, "block_high_hz": 0.0},
            (SYNTHETIC_NR_HZ,), owners,
        )
    ]
    assert attached == [owner]


def test_no_hypothesis_falls_back_to_nearest_midpoint():
    windows = [(_block(100e6, 120e6), []), (_block(110e6, 130e6), []), (_block(125e6, 145e6), [])]
    assert extra_centre_owners(windows, (121e6,)) == {121e6: 1}


def test_tie_goes_to_lowest_index():
    windows = [(_block(100e6, 120e6), []), (_block(100e6, 120e6), [])]
    assert extra_centre_owners(windows, (110e6,)) == {110e6: 0}


def test_centre_outside_every_window_is_absent():
    windows = [(_block(100e6, 120e6), [])]
    assert extra_centre_owners(windows, (500e6,)) == {}


def test_control_capture_keeps_the_slack_rule():
    control = {"kind": "control_empty", "index": 9, "block_low_hz": 2148.75e6, "block_high_hz": 2153.75e6}
    assert _extras_for_capture(control, (2151.25e6, 3000e6), {}) == (2151.25e6,)


class _RecordingCapturer:
    def __init__(self) -> None:
        self.requests: list = []

    def capture(self, request):
        self.requests.append(request)
        from cellscan.capture.ota_runner import OtaCaptureError

        raise OtaCaptureError("stop after recording the request")


@pytest.fixture
def _registry():
    saved = dict(registry._REGISTRY) if hasattr(registry, "_REGISTRY") else None
    registry.register(NrPlugin())
    registry.register(LtePlugin())
    yield
    if saved is not None:
        registry._REGISTRY.clear()
        registry._REGISTRY.update(saved)


def _request_for(technology: str, bandwidth_hz: float, tmp_path: Path):
    capturer = _RecordingCapturer()
    dc._capture_and_decode(
        technology=technology, centre_hz=SYNTHETIC_NR_HZ, bandwidth_hz=bandwidth_hz,
        capture_index=2, capturer=capturer, output_root=tmp_path,
        session_id="TEST", keep_iq=True,
    )
    assert len(capturer.requests) == 1
    return capturer.requests[0]


@pytest.mark.requires_ota_backend
def test_nr_fallback_bandwidth_is_capped_to_the_plugin_rate_passband(_registry, tmp_path):
    request = _request_for("nr", 24.1e6, tmp_path)
    assert request.sample_rate_hz == NR_RATE_HZ
    assert request.bandwidth_hz == passband_hz(NR_RATE_HZ)
    assert request.technology == "nr"


@pytest.mark.requires_ota_backend
def test_lte_bandwidth_within_passband_is_unchanged(_registry, tmp_path):
    request = _request_for("lte", 20e6, tmp_path)
    assert request.bandwidth_hz == 20e6
    assert request.bandwidth_hz <= passband_hz(request.sample_rate_hz)
