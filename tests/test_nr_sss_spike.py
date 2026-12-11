# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage B — the SSS detector, `tools/nr_sss_spike.py`.

Three kinds of test, and they are not interchangeable:

* **Synthetic**, against an injected SSB at a known PCI — the only place the
  detector can be checked against ground truth.
* **The SSB collapse**, which is task 4b's deliverable and the reason
  `collapse_to_cells` exists.
* **Accumulated c(k) built in the test** — a known SSS sequence plus noise,
  and noise alone, scored the way Stage B scores a live accumulator. The
  recorded live accumulators are in tests/private/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.nr.sync_signals import (
    pci_from_n_id,
    sss_sequence_bank,
    symbol_period_s,
)
from tools.nr_sss_spike import (
    SSS_SURROGATE_MARGIN_GATE_DB,
    analyse_window,
    collapse_to_cells,
    group_occasions,
    smooth_channel,
    sss_surrogate_bank,
    synthesise_ssb_with_sss,
    SsbDetection,
)

DATA = Path(__file__).parent / "data" / "nr"
RATE = 15.36e6
CENTRE = 2_644_200_000.0
SSB_HZ = 2_640_000_000.0
GSCN = 6600


def _hypothesis(iq, scs_khz=30):
    return analyse_window(
        iq, RATE, CENTRE, [(GSCN, SSB_HZ)], (scs_khz,), require_pss_gate=False
    )[0]


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


def test_recovers_the_injected_pci():
    """N_ID^(1) = 217 is in the third m0 block and N_ID^(2) = 1, so both shift
    formulas of §7.4.2.3.1 are exercised rather than just m1."""
    iq = synthesise_ssb_with_sss(RATE, CENTRE, SSB_HZ, 30, 217, 1, -6.0, cfo_hz=4300.0)
    hyp = _hypothesis(iq)
    assert len(hyp.cells) == 1
    assert hyp.cells[0].pci == pci_from_n_id(217, 1) == 652
    assert hyp.cells[0].n_id_1 == 217


@pytest.mark.parametrize("n_id_1,n_id_2", [(0, 0), (111, 2), (112, 0), (335, 2)])
def test_recovers_pci_at_the_m0_block_boundaries(n_id_1, n_id_2):
    """0, 111, 112 and 335 are the edges of the three m0 blocks. A
    floor-division or off-by-one in `sss_shifts` shows up here first."""
    iq = synthesise_ssb_with_sss(RATE, CENTRE, SSB_HZ, 30, n_id_1, n_id_2, 0.0)
    hyp = _hypothesis(iq)
    assert hyp.cells and hyp.cells[0].pci == pci_from_n_id(n_id_1, n_id_2)


def test_noise_alone_yields_no_cell_and_no_consistent_pci():
    """The property that gives every null in this stage its meaning."""
    rng = np.random.default_rng(7)
    n = int(RATE * 0.1)
    noise = (
        (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    ).astype(np.complex64)
    hyp = _hypothesis(noise)
    assert hyp.cells == []
    assert hyp.best_ungated_sss_surrogate_margin_db < SSS_SURROGATE_MARGIN_GATE_DB
    # And the ungated answers are scattered rather than agreeing on anything.
    assert hyp.n_distinct_ungated_pci > hyp.n_ssb_scored // 2


# ---------------------------------------------------------------------------
# The wrong-symbol gate
# ---------------------------------------------------------------------------


def test_a_clean_ssb_beats_every_wrong_delay():
    iq = synthesise_ssb_with_sss(RATE, CENTRE, SSB_HZ, 30, 145, 0, -6.0)
    det = _hypothesis(iq).cells[0].detections[0]
    assert det.sss_delay_margin_db > 10.0


def test_reading_the_wrong_symbol_finds_nothing():
    """Deliberately mis-set the PSS-to-SSS spacing and the detection dies.

    Not a redundant test: it is the failure mode that produced a stable,
    reproducible, wrong PCI on live data before the delay gate existed
    (docs/NR_DECODER.md §3.5). It is checked by moving the *signal*, which
    leaves the detector untouched.
    """
    import tools.nr_sss_spike as sp

    iq = synthesise_ssb_with_sss(RATE, CENTRE, SSB_HZ, 30, 145, 0, -6.0)
    original = sp.sss_delay_from_pss_s
    try:
        sp.sss_delay_from_pss_s = lambda scs_hz: 3.0 * symbol_period_s(scs_hz)
        hyp = _hypothesis(iq)
    finally:
        sp.sss_delay_from_pss_s = original
    assert hyp.cells == []


# ---------------------------------------------------------------------------
# Task 4b — the SSB collapse
# ---------------------------------------------------------------------------


def test_many_ssbs_of_one_cell_collapse_to_one_cell():
    """Four beams per burst, five bursts: twenty detections, one cell.

    The headline behaviour task 4b asked for. Collapsing on PCI is what makes
    it work; the twenty arrivals are at twenty different times and would
    produce twenty cells under any timing-based key.
    """
    iq = synthesise_ssb_with_sss(
        RATE, CENTRE, SSB_HZ, 30, 217, 1, -6.0, n_ssb_per_burst=4
    )
    hyp = _hypothesis(iq)
    assert len(hyp.cells) == 1
    cell = hyp.cells[0]
    assert cell.pci == 652
    assert cell.n_ssb_detections == 4
    # Four distinct beams, each seen at five occasions.
    assert len(cell.ssb_arrival_times_s) == 4
    assert len(set(cell.ssb_arrival_times_s)) == 4
    for det in cell.detections:
        assert len(det.occasion_times_s) == 5
        assert set(det.per_occasion_n_id_1) == {217}


def test_two_cells_in_one_capture_stay_two_cells():
    """The other half of the decision, and the distinct problem.

    docs/WCDMA_DECODER.md §5.5's hazard in its NR form: two PCIs in one
    capture. Collapsing merges beams, and it must not merge cells. Built by
    adding two injections at different N_ID^(1) — note they share N_ID^(2),
    because two cells that differed there would already be separated by
    Stage A and would not test anything.
    """
    a = synthesise_ssb_with_sss(
        RATE, CENTRE, SSB_HZ, 30, 217, 1, -6.0,
        rng=np.random.default_rng(11),
    )
    b = synthesise_ssb_with_sss(
        RATE, CENTRE, SSB_HZ, 30, 40, 1, -6.0,
        rng=np.random.default_rng(12),
    )
    # Six symbols apart, which is Case C's own minimum SSB separation
    # ({2, 8, 16, 22} + 14n, TS 38.211 Table 7.4.3.1-1) and therefore the
    # closest two SSBs can physically be at this SCS.
    shift = int(round(6 * symbol_period_s(30e3) * RATE))
    hyp = _hypothesis((a + np.roll(b, shift)).astype(np.complex64))
    assert sorted(c.pci for c in hyp.cells) == sorted(
        [pci_from_n_id(217, 1), pci_from_n_id(40, 1)]
    )


def test_two_cells_closer_than_five_symbols_are_not_resolved():
    """The measured limit, pinned rather than left as folklore.

    Two SSBs less than five OFDM symbols apart are read as one — the
    correlation guard in `find_arrivals` blanks the second. That is a real
    limitation and docs/NR_DECODER.md §3.7 records it, but it is not a
    limitation that bites: Case C's candidates are six symbols apart at the
    closest, so no legal NR geometry lands inside it. If a future edit widens
    the guard past five symbols this fails and says so.
    """
    a = synthesise_ssb_with_sss(
        RATE, CENTRE, SSB_HZ, 30, 217, 1, 0.0, rng=np.random.default_rng(11)
    )
    b = synthesise_ssb_with_sss(
        RATE, CENTRE, SSB_HZ, 30, 40, 1, 0.0, rng=np.random.default_rng(12)
    )

    def pcis(n_symbols):
        shift = int(round(n_symbols * symbol_period_s(30e3) * RATE))
        return {c.pci for c in _hypothesis((a + np.roll(b, shift)).astype(np.complex64)).cells}

    assert len(pcis(4)) == 1
    assert pcis(5) == {pci_from_n_id(217, 1), pci_from_n_id(40, 1)}


def test_collapse_groups_only_on_pci():
    """`collapse_to_cells` is a pure function; pin its contract directly."""
    def det(pci, t, margin):
        return SsbDetection(
            arrival_time_s=t, occasion_times_s=[t], per_occasion_n_id_1=[pci // 3],
            pss_peak_to_floor_db=50.0, n_id_1=pci // 3, n_id_2=pci % 3, pci=pci,
            sss_peak_to_floor_db=20.0, sss_surrogate_margin_db=margin,
            sss_delay_margin_db=10.0, best_wrong_delay_symbols=0.0,
            sss_margin_db=10.0, second_n_id_1=1, detected=True,
        )

    cells = collapse_to_cells(
        [det(201, 0.001, 8.0), det(201, 0.003, 9.0), det(300, 0.002, 7.0)],
        GSCN, SSB_HZ, 30, 0.0,
    )
    assert [c.pci for c in cells] == [201, 300]  # strongest first
    assert cells[0].n_ssb_detections == 2
    assert cells[0].best_sss_surrogate_margin_db == 9.0
    assert cells[1].n_ssb_detections == 1


def test_collapse_drops_ungated_detections():
    """A detection that did not clear the gate never becomes a cell."""
    d = SsbDetection(
        arrival_time_s=0.0, occasion_times_s=[0.0], per_occasion_n_id_1=[1],
        pss_peak_to_floor_db=50.0, n_id_1=1, n_id_2=0, pci=3,
        sss_peak_to_floor_db=5.0, sss_surrogate_margin_db=1.0,
        sss_delay_margin_db=0.0, best_wrong_delay_symbols=0.0,
        sss_margin_db=1.0, second_n_id_1=2, detected=False,
    )
    assert collapse_to_cells([d], GSCN, SSB_HZ, 30, 0.0) == []


def test_occasion_grouping_is_modulo_the_periodicity():
    rate, scs = 7.68e6, 30e3
    period = int(round(rate * 0.020))
    starts = [1000, 1000 + period, 1000 + 2 * period, 50_000, 50_000 + period]
    groups = group_occasions(starts, rate, scs, 20.0)
    assert sorted(len(g) for g in groups) == [2, 3]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_smoothing_preserves_length_and_does_not_zero_the_edges():
    """Zero padding would attenuate both ends of every hypothesis equally,
    which a surrogate test cannot see. Mirroring does not."""
    h = np.exp(1j * np.linspace(0, 3, 127))
    out = smooth_channel(h, 5)
    assert out.shape == h.shape
    assert abs(out[0]) > 0.9
    assert abs(out[-1]) > 0.9


def test_surrogate_bank_has_the_same_shape_and_balance():
    real = sss_sequence_bank(0)
    sur = sss_surrogate_bank(0, np.random.default_rng(3))
    assert sur.shape == real.shape
    np.testing.assert_array_equal(np.sort(sur, axis=1), np.sort(real, axis=1))
    assert not np.array_equal(sur, real)


# ---------------------------------------------------------------------------
# Accumulated c(k), built in the test
# ---------------------------------------------------------------------------


def _score(c: np.ndarray, n_id_2: int):
    assert c.shape == (127,)
    real = sss_sequence_bank(n_id_2)
    scores = np.abs(real @ c)
    sur = float(np.abs(sss_surrogate_bank(n_id_2, np.random.default_rng(101)) @ c).max())
    order = np.argsort(scores)[::-1]
    return {
        "n_id_1": int(order[0]),
        "second": int(order[1]),
        "ptf_db": 20 * np.log10(scores[order[0]] / np.median(scores)),
        "surrogate_db": 20 * np.log10(scores[order[0]] / sur),
    }


def _accumulator(n_id_1: int, n_id_2: int, amplitude: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(127) + 1j * rng.standard_normal(127)
    return amplitude * sss_sequence_bank(n_id_2)[n_id_1] + noise


@pytest.mark.parametrize("seed", [1, 2])
def test_a_planted_sequence_is_recovered_with_its_pci(seed):
    got = _score(_accumulator(67, 0, amplitude=1.5, seed=seed), 0)
    assert got["n_id_1"] == 67
    assert pci_from_n_id(got["n_id_1"], 0) == 201
    assert got["ptf_db"] > 12.0
    assert got["surrogate_db"] > SSS_SURROGATE_MARGIN_GATE_DB


@pytest.mark.parametrize("seed,n_id_2", [(11, 0), (12, 1), (13, 2)])
def test_a_noise_only_accumulator_does_not_clear_the_surrogate_gate(seed, n_id_2):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(127) + 1j * rng.standard_normal(127)
    got = _score(c, n_id_2)
    assert got["surrogate_db"] < SSS_SURROGATE_MARGIN_GATE_DB
