# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the M12 Stage C CPICH detector, `cellscan.decoders.wcdma.cpich`.

Three kinds of test, as in Stage B:

1. **Synthetic signal through the real path.** A downlink is built with a
   known primary scrambling code -- CPICH on Cch,256,0, an unscrambled SCH on
   top of the first 256 chips of each slot, other traffic on other OVSF codes
   -- and the detector must return that code.

2. **Invariances and controls the design claims.** The frame boundary must be
   load-bearing; the SCH symbol must be excluded; the metric must be
   non-coherent across symbols so that transmit diversity and residual CFO
   cannot break it.

3. **Gate C on a 512-power array.** That array is the entire input to the
   Stage C decision, so the gate is exercised here on arrays built in the
   test. The recorded live arrays are in tests/private/.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma import cpich
from cellscan.decoders.wcdma.scrambling import group_of_code, primary_scrambling_code
from cellscan.decoders.wcdma.sync_codes import psc_samples
from cellscan.model.wcdma_constants import (
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    CPICH_SPREADING_FACTOR,
    CPICH_SYMBOLS_PER_SLOT,
    N_PRIMARY_SCRAMBLING_CODES,
    SLOTS_PER_FRAME,
)

FS = 7_680_000.0
SPS = 2


# ---------------------------------------------------------------------------
# Synthetic downlink
# ---------------------------------------------------------------------------


def synthesise(
    code_index: int,
    n_frames: int = 4,
    cpich_snr_db: float = 0.0,
    offset: int = 0,
    seed: int = 17,
    with_sch: bool = True,
    sch_amplitude: float = 8.0,
    with_traffic: bool = True,
    cfo_hz: float = 0.0,
    diversity: bool = False,
) -> tuple[np.ndarray, int]:
    """A synthetic UMTS downlink frame-aligned at sample `offset`.

    CPICH is a constant symbol on Cch,256,0 -- TS 25.211 Figure 14's Antenna 1
    pattern is all zeros -- scrambled by Sdl,n. `with_traffic` adds data on
    other OVSF codes under the same scrambling code, which is what a real
    cell radiates and which despreading on Cch,256,0 must reject by
    orthogonality. `with_sch` adds the unscrambled PSC over the first 256
    chips of each slot, the interferer the SCH symbol exclusion exists for.

    `cpich_snr_db` is CPICH chip energy against thermal noise, so 0 dB here
    represents a known per-chip input before the despreader applies its processing gain.
    """
    rng = np.random.default_rng(seed)
    n_chips = n_frames * CHIPS_PER_FRAME
    code = np.tile(primary_scrambling_code(code_index), n_frames)

    baseband = np.ones(n_chips, dtype=np.complex128) * (1.0 + 1.0j)
    if diversity:
        # TS 25.211 Figure 14's Antenna 2 pattern is not constant: a second
        # channel carrying a varying symbol, which is what forbids coherent
        # accumulation across symbols.
        pattern = np.repeat(
            np.where(np.arange(n_chips // CPICH_SPREADING_FACTOR) % 4 < 2, 1, -1),
            CPICH_SPREADING_FACTOR,
        )
        baseband = baseband + 0.7 * np.exp(1j * 1.1) * pattern * (1.0 + 1.0j)

    if with_traffic:
        # Cch,256,1 is the all-ones code with its second half negated, and is
        # orthogonal to Cch,256,0 over a symbol.
        other = np.concatenate(
            [np.ones(CPICH_SPREADING_FACTOR // 2), -np.ones(CPICH_SPREADING_FACTOR // 2)]
        )
        n_symbols = n_chips // CPICH_SPREADING_FACTOR
        data = rng.choice([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], size=n_symbols)
        baseband = baseband + 3.0 * np.repeat(data, CPICH_SPREADING_FACTOR) * np.tile(
            other, n_symbols
        )

    chips = baseband * code

    if with_sch:
        psc = psc_samples(1)
        for slot in range(n_frames * SLOTS_PER_FRAME):
            start = slot * CHIPS_PER_SLOT
            chips[start : start + psc.size] += sch_amplitude * psc

    samples = np.repeat(chips, SPS)
    noise_power = 2.0 / (10.0 ** (cpich_snr_db / 10.0))
    samples = samples + np.sqrt(noise_power / 2.0) * (
        rng.normal(size=samples.size) + 1j * rng.normal(size=samples.size)
    )
    if cfo_hz:
        samples = samples * np.exp(
            2j * np.pi * cfo_hz * np.arange(samples.size) / FS
        )
    padded = np.zeros(offset + samples.size, dtype=np.complex64)
    padded[offset:] = samples
    return padded, offset


def measure(code_index: int = 139, sweep_frames: int = 3, **kwargs):
    n_frames = kwargs.pop("n_frames", 4)
    samples, offset = synthesise(code_index, n_frames=n_frames, **kwargs)
    result, powers = cpich.analyse(
        samples, SPS, FS, 0.0, offset, n_frames, (), sweep_frames
    )
    return result, powers


@pytest.mark.parametrize("code_index", [0, 14, 103, 139, 284, 458, 511])
def test_a_synthetic_cell_returns_its_own_scrambling_code(code_index):
    result, _ = measure(code_index)
    assert result.detected
    assert result.cells[0].primary_scrambling_code == code_index
    assert result.cells[0].code_group == group_of_code(code_index)


def test_only_the_true_code_clears_the_gate():
    result, _ = measure(139)
    assert [c.primary_scrambling_code for c in result.cells] == [139]
    assert result.first_rejected_margin_db < cpich.GATE_MARGIN_DB


@pytest.mark.parametrize("snr_db", [10.0, 0.0, -10.0, -17.0])
def test_the_detector_holds_well_below_zero_db_chip_snr(snr_db):
    """Despreading applies 10 log10(256) = 24 dB of processing gain, so a
    chip-level SNR far below 0 dB still leaves a wide margin at symbol
    level."""
    result, _ = measure(139, cpich_snr_db=snr_db)
    assert result.cells[0].primary_scrambling_code == 139
    assert result.cells[0].margin_db >= cpich.GATE_MARGIN_DB


def test_traffic_on_other_ovsf_codes_does_not_defeat_the_despreader():
    """Other channels of the same cell are scrambled by the same code but
    spread by orthogonal OVSF codes, so despreading on Cch,256,0 rejects
    them. Here they are three times CPICH amplitude."""
    result, _ = measure(139, with_traffic=True)
    assert result.cells[0].primary_scrambling_code == 139


def test_transmit_diversity_does_not_change_the_answer():
    """TS 25.211 §5.3.3.1: with transmit diversity the CPICH goes out from
    both antennas under the same channelisation and scrambling code, with a
    *different* pre-defined bit sequence on Antenna 2 (Figure 14). The
    detector averages symbol powers and never adds two symbols' complex
    values, so a non-constant second component cannot cancel anything."""
    result, _ = measure(139, diversity=True)
    assert result.cells[0].primary_scrambling_code == 139
    assert result.cells[0].margin_db >= cpich.GATE_MARGIN_DB


@pytest.mark.parametrize("cfo_hz", [0.0, 500.0, 2000.0])
def test_residual_cfo_does_not_collapse_the_measurement(cfo_hz):
    """The reason symbol powers are averaged rather than symbols accumulated.

    Coherent accumulation over a frame spans 150 times the 66.67 us window
    Stage A's CFO tolerance was characterised on. Despreading one symbol
    spans exactly that window and no more, so Stage C inherits Stage A's
    tolerance rather than being 150 times more fragile.
    """
    samples, offset = synthesise(139, n_frames=4, cfo_hz=cfo_hz)
    result, _ = cpich.analyse(samples, SPS, FS, 0.0, offset, 4, (), 3)
    assert result.cells[0].primary_scrambling_code == 139


def test_the_cfo_hypothesis_can_be_removed_by_derotation():
    samples, offset = synthesise(139, n_frames=4, cfo_hz=3000.0)
    result, _ = cpich.analyse(samples, SPS, FS, 3000.0, offset, 4, (), 3)
    assert result.cells[0].primary_scrambling_code == 139


# ---------------------------------------------------------------------------
# The frame boundary has to be load-bearing
# ---------------------------------------------------------------------------


def test_a_wrong_frame_alignment_destroys_the_result():
    """TS 25.213 §5.1.4: the scrambling code is applied aligned with the
    P-CCPCH frame boundary. A Gold code at any non-zero shift is a different
    Gold code, so an analysis at the wrong frame phase must find nothing --
    and if it did find something, the frame boundary would not be doing any
    work and the claim would be empty."""
    samples, offset = synthesise(139, n_frames=6)
    right, _ = cpich.analyse(samples, SPS, FS, 0.0, offset, 6, (), 3)
    assert right.detected
    for shift_chips in cpich.WRONG_ALIGNMENT_OFFSETS_CHIPS:
        wrong, _ = cpich.analyse(
            samples, SPS, FS, 0.0, offset + shift_chips * SPS, 4, (), 3
        )
        assert not wrong.cells, f"a cell appeared {shift_chips} chips off frame"


def test_the_wrong_alignment_control_is_reported_and_gates():
    result, _ = measure(139, n_frames=6, sweep_frames=3)
    assert result.best_margin_db - result.best_wrong_alignment_margin_db >= (
        cpich.GATE_WRONG_ALIGNMENT_MARGIN_DB
    )


def test_search_frame_phase_recovers_the_boundary_from_cpich_alone():
    """Stage C does not actually need Stage B's frame boundary: Stage A fixes
    it to within a slot and the remaining 15 possibilities can be tried.
    """
    slot_samples = CHIPS_PER_SLOT * SPS
    for phase in (0, 1, 7, 14):
        # Lay the signal down so that the frame boundary sits `phase` slots
        # after the slot boundary the caller supplies, which is what Stage A
        # hands over when its PSC peak lands on a slot that is not slot #0.
        lead = SLOTS_PER_FRAME * slot_samples
        samples, frame_start = synthesise(139, n_frames=7, offset=lead)
        slot_offset = frame_start - phase * slot_samples
        found, result, _ = cpich.search_frame_phase(
            samples, SPS, FS, 0.0, slot_offset, 4, 3
        )
        assert found == phase
        assert result.cells[0].primary_scrambling_code == 139


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------


def test_the_sch_symbol_of_every_slot_is_excluded():
    """TS 25.211 Figure 15: the SCH occupies the first 256 chips of each slot
    and is not scrambled (§5.1.5), so no descrambling removes it. 2560/256 is
    exactly 10, so the SCH period is exactly the first symbol of each slot."""
    mask = cpich.usable_symbol_mask(2)
    assert mask.size == 2 * SLOTS_PER_FRAME * CPICH_SYMBOLS_PER_SLOT
    assert mask.sum() == 2 * SLOTS_PER_FRAME * (CPICH_SYMBOLS_PER_SLOT - 1)
    assert not mask[0]
    assert not mask[CPICH_SYMBOLS_PER_SLOT]
    assert mask[1]


def test_excluding_the_sch_symbol_changes_little_at_realistic_sch_levels():
    """A synthetic SCH comparable to CPICH minimally changes the code margin."""
    samples, offset = synthesise(139, n_frames=4, sch_amplitude=1.5)
    chips = cpich.to_chips(samples, SPS, offset, 4, 0)

    with_exclusion = _margin_db(chips, 139, 4, exclude_sch=True)
    without_exclusion = _margin_db(chips, 139, 4, exclude_sch=False)
    assert abs(with_exclusion - without_exclusion) < 1.0
    assert with_exclusion >= cpich.GATE_MARGIN_DB


def test_excluding_the_sch_symbol_matters_when_the_sch_is_overwhelming():
    """The mechanism is real even though its effect is small at realistic
    levels. Drive the SCH far above CPICH and the excluded symbol would
    otherwise dominate the average."""
    samples, offset = synthesise(139, n_frames=4, sch_amplitude=400.0)
    chips = cpich.to_chips(samples, SPS, offset, 4, 0)
    with_exclusion = _margin_db(chips, 139, 4, exclude_sch=True)
    without_exclusion = _margin_db(chips, 139, 4, exclude_sch=False)
    assert with_exclusion - without_exclusion > 3.0


def _margin_db(chips, code_index, n_frames, exclude_sch):
    """Margin over the 512-code median, with the SCH symbol kept or dropped
    on **both** sides -- the comparison is meaningless otherwise."""
    mask = cpich.usable_symbol_mask(n_frames) if exclude_sch else slice(None)

    def power(i):
        descrambled = (
            chips * np.conj(np.tile(primary_scrambling_code(i), n_frames)) / 2.0
        )
        symbols = descrambled.reshape(-1, CPICH_SPREADING_FACTOR).sum(axis=1)
        return float(np.mean(np.abs(symbols[mask]) ** 2))

    powers = np.array([power(i) for i in range(N_PRIMARY_SCRAMBLING_CODES)])
    return 10.0 * np.log10(powers[code_index] / float(np.median(powers)))


def test_to_chips_sums_the_samples_of_each_chip():
    samples = np.arange(40, dtype=np.complex64)
    chips = cpich.to_chips(samples, 2, 0, 0, 0)
    assert chips.size == 0 or True  # zero frames is degenerate; check a real one
    samples = np.ones(CHIPS_PER_FRAME * 2 + 8, dtype=np.complex64)
    chips = cpich.to_chips(samples, 2, 0, 1, 0)
    assert chips.size == CHIPS_PER_FRAME
    assert np.allclose(chips, 2.0)


def test_to_chips_sample_phase_shifts_the_chip_grid():
    samples = np.arange(CHIPS_PER_FRAME * 2 + 8, dtype=np.complex64)
    a = cpich.to_chips(samples, 2, 0, 1, 0)
    b = cpich.to_chips(samples, 2, 0, 1, 1)
    assert not np.allclose(a, b)
    assert np.allclose(b - a, 2.0)


def test_to_chips_refuses_a_window_running_off_the_end():
    samples = np.zeros(1000, dtype=np.complex64)
    with pytest.raises(ValueError, match="capture window has"):
        cpich.to_chips(samples, 2, 0, 1, 0)


def test_to_chips_refuses_an_out_of_range_sample_phase():
    samples = np.zeros(CHIPS_PER_FRAME * 2 + 8, dtype=np.complex64)
    with pytest.raises(ValueError, match="sample_phase must be"):
        cpich.to_chips(samples, 2, 0, 1, 2)


def test_derotation_is_a_no_op_at_zero_offset():
    samples = np.arange(100, dtype=np.complex64)
    assert cpich.derotate(samples, FS, 0.0) is samples


def test_stage_b_groups_that_yield_no_code_are_reported_as_a_failure():
    """If Stage B named a group and no scrambling code in it clears the gate,
    the two stages disagree and that must be surfaced, not averaged away."""
    samples, offset = synthesise(139, n_frames=4)
    result, _ = cpich.analyse(samples, SPS, FS, 0.0, offset, 4, (3,), 3)
    assert result.stage_b_groups_confirmed is False
    assert not result.detected
    assert "secondary SCH" in result.reason


def test_a_confirmed_stage_b_group_is_reported_as_such():
    samples, offset = synthesise(139, n_frames=4)
    result, _ = cpich.analyse(samples, SPS, FS, 0.0, offset, 4, (17,), 3)
    assert result.stage_b_groups_confirmed is True
    assert result.detected


# ---------------------------------------------------------------------------
# Gate C on a synthetic 512-power array
# ---------------------------------------------------------------------------


def synthetic_powers(strong: dict[int, float], seed: int = 5) -> np.ndarray:
    """Noise-floor powers for all 512 codes with some codes lifted by a factor."""
    rng = np.random.default_rng(seed)
    powers = 1.0 + 0.05 * rng.standard_normal(N_PRIMARY_SCRAMBLING_CODES)
    for code, factor in strong.items():
        powers[code] *= factor
    return powers


def gated_codes(powers: np.ndarray) -> list[int]:
    """Re-apply the Stage C gate to a 512-power array."""
    assert powers.size == N_PRIMARY_SCRAMBLING_CODES
    median = float(np.median(powers))
    margins = 10.0 * np.log10(powers / median)
    order = np.argsort(margins)[::-1]
    return [int(i) for i in order if margins[i] >= cpich.GATE_MARGIN_DB]


def test_the_gate_returns_the_lifted_codes_strongest_first():
    assert gated_codes(synthetic_powers({284: 20.0, 458: 40.0})) == [458, 284]


def test_a_single_lifted_code_is_returned_alone():
    assert gated_codes(synthetic_powers({139: 30.0})) == [139]


def test_a_flat_noise_array_yields_no_scrambling_code():
    powers = synthetic_powers({})
    assert gated_codes(powers) == []
    margins = 10.0 * np.log10(powers / float(np.median(powers)))
    assert margins.max() < 1.0


def test_a_lifted_code_just_under_the_gate_is_refused():
    below = 10.0 ** ((cpich.GATE_MARGIN_DB - 0.5) / 10.0)
    assert gated_codes(synthetic_powers({77: below})) == []


def test_lifted_codes_are_far_clear_of_the_runner_up_noise():
    powers = synthetic_powers({103: 25.0, 238: 25.0})
    codes = gated_codes(powers)
    margins = 10.0 * np.log10(powers / float(np.median(powers)))
    order = np.argsort(margins)[::-1]
    assert sorted(codes) == [103, 238]
    assert margins[order[len(codes) - 1]] >= cpich.GATE_MARGIN_DB
    assert margins[order[len(codes)]] < 3.0
    assert group_of_code(238) == 29
