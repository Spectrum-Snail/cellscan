# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C — the targeted re-capture plan (`cellscan.survey.targeted`).

No hardware. The plan is pure arithmetic over Stage B's blocks and every
property that matters about it is checkable here: that the block is always
covered, that DC is always outside it, and that the rate chosen is the
cheapest one on the ladder that achieves both.
"""

from __future__ import annotations

import math

import pytest

from cellscan.survey.hypotheses import SurveyBlock
from cellscan.survey.targeted import (
    DC_GUARD_HZ,
    RATE_LADDER_HZ,
    TargetedPlanError,
    passband_hz,
    plan_bytes,
    plan_capture,
    plan_captures,
)


def _block(low_mhz: float, high_mhz: float) -> SurveyBlock:
    return SurveyBlock(
        low_hz=low_mhz * 1e6,
        high_hz=high_mhz * 1e6,
        peak_hz=(low_mhz + high_mhz) / 2 * 1e6,
        peak_over_floor_db=20.0,
        n_bins=100,
        tiles=(0,),
    )


@pytest.mark.requires_ota_backend
def test_passband_is_floored_to_a_whole_hertz():
    # docs/SURVEY.md §1.1: the unfloored product is 49200000.00000001 and
    # makes the OTA capture tool exit 2 on every capture.
    assert passband_hz(61.44e6) == 49_200_000
    assert float(passband_hz(61.44e6)).is_integer()


@pytest.mark.parametrize(
    "low_mhz,high_mhz",
    [
        (926.000, 929.250),
        (946.000, 958.000),
        (1834.500, 1844.250),
        (2630.000, 2648.250),
        (3484.000, 3496.250),
        (931.100, 931.280),
    ],
)
@pytest.mark.requires_ota_backend
def test_the_block_is_inside_the_passband_and_dc_is_not(low_mhz, high_mhz):
    capture = plan_capture(0, low_mhz * 1e6, high_mhz * 1e6)
    assert capture.passband_low_hz <= low_mhz * 1e6
    assert capture.passband_high_hz >= high_mhz * 1e6
    # DC sits at the tune, and the whole block is strictly below it by at
    # least the guard. This is the property the GSM FCCH detector depends on:
    # a DC spur at a candidate's +67.708 kHz FCCH offset would be a false
    # detection of exactly the thing being looked for.
    assert capture.tune_hz >= high_mhz * 1e6 + DC_GUARD_HZ


@pytest.mark.parametrize("width_mhz", [0.1, 0.5, 1.0, 2.5, 5.0, 11.0, 18.6])
def test_the_rate_chosen_is_the_cheapest_that_works(width_mhz):
    capture = plan_capture(0, 1.0e9, 1.0e9 + width_mhz * 1e6)
    cheaper = [r for r in RATE_LADDER_HZ if r < capture.sample_rate_hz]
    for rate in cheaper:
        # Every cheaper rate must fail the same requirement this one passes.
        assert passband_hz(rate) / 2.0 < width_mhz * 1e6 + DC_GUARD_HZ


def test_a_block_too_wide_for_the_ladder_raises_rather_than_silently_clipping():
    # 49.2 MHz of passband puts the limit at 24.6 MHz of block plus guard.
    with pytest.raises(TargetedPlanError, match="passband"):
        plan_capture(0, 1.0e9, 1.0e9 + 30e6)


def test_a_zero_width_block_raises():
    with pytest.raises(TargetedPlanError, match="no width"):
        plan_capture(0, 1.0e9, 1.0e9)


def test_covers_and_offset_agree_with_the_passband_edges():
    capture = plan_capture(0, 900e6, 902e6)
    assert capture.covers(901e6)
    assert not capture.covers(capture.passband_low_hz - 1.0)
    assert not capture.covers(capture.passband_high_hz + 1.0)
    assert capture.offset_hz(capture.tune_hz) == 0.0
    assert capture.offset_hz(901e6) == pytest.approx(901e6 - capture.tune_hz)


def test_plan_captures_indexes_in_order():
    blocks = [_block(900, 901), _block(1800, 1810), _block(2600, 2618)]
    captures = plan_captures(blocks)
    assert [c.index for c in captures] == [0, 1, 2]
    assert [c.block_low_hz for c in captures] == [900e6, 1800e6, 2600e6]


def test_plan_bytes_is_eight_bytes_per_complex_sample():
    captures = plan_captures([_block(900, 901)])
    assert plan_bytes(captures, 0.25) == int(
        round(captures[0].sample_rate_hz * 0.25) * 8
    )
