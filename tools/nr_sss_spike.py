# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 Stage B — SSS decode to a physical cell identity.

Stage A found an SS/PBCH block and fixed N_ID^(2) (docs/NR_DECODER.md §2).
This tool finds N_ID^(1), which is the other 336-way half of the identity, and
reports

    PCI = 3 * N_ID^(1) + N_ID^(2),   0 <= PCI <= 1007.

It decodes nothing else. No PBCH, no DMRS, no MIB, no plugin, no CLI
subcommand — those are Stage C and later and are the stated boundaries of this
stage.

What is different from Stage A, and why
---------------------------------------
Stage A correlated against the PSS in the time domain and never needed a phase.
The SSS cannot be done that way: it lives in symbol 2 of the block, two OFDM
symbols after the PSS, and the correlation that separates 336 hypotheses is
coherent. So this tool lifts the SSB's own baseband out of the capture
(`PssCorrelator.baseband`), takes a 127-subcarrier DFT of symbol 0 and of
symbol 2 at each PSS arrival, and correlates

    c(k) = r_SSS(k) * conj(r_PSS(k)) * d_PSS(k)

against every d_SSS(., N_ID^(1)). Two things fall out of the differential form
for free, and both are the reason it was chosen over an explicit channel
estimate:

* **The channel cancels.** r_PSS = H d_PSS and r_SSS = H d_SSS over the *same*
  127 subcarriers (Table 7.4.3.1-1 puts both on 56..182), so the product is
  |H|^2 d_SSS with no division and no noise enhancement where |H| is small.
* **A timing error inside the cyclic prefix cancels too.** It is a phase ramp
  across subcarriers, identical in both symbols, so it divides out. That
  matters: the PSS peak is located to 0.13 us at 30 kHz SCS against a 2.34 us
  prefix, and without this the residual would rotate the correlation apart.

A constant phase from carrier offset over the two-symbol gap survives, and is
harmless because the score is a magnitude.

The three hazards this stage was told to expect
-----------------------------------------------
1. **Argmax over two cells** (docs/WCDMA_DECODER.md §5.5, the same error three
   times in one milestone). The NR form is two cells with different PCIs in
   one capture. The answer is the same as M12's: do not take a single argmax.
   Every PSS arrival is scored independently and gated on its own, and the
   result is a *list* of cells.
2. **Several SSBs per cell.** One NR cell sends up to eight SSBs per burst
   below 3 GHz, all carrying the same PCI. Several detections must collapse to
   one cell. They are grouped by PCI — see `collapse_to_cells` and
   docs/NR_DECODER.md §3.3.
3. **The two are not the same problem.** Hazard 1 makes several cells out of
   one capture; hazard 2 makes one cell out of several detections. Both are
   handled here, and the output structure keeps them distinct: a list of
   cells, each holding a list of SSB detections.

Every threshold below was fixed before any Stage B capture was analysed, and
the captures were taken first (`tools/nr_sss_capture.py`), exactly as in
Stage A.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cellscan.decoders.nr.sync_signals import (
    pci_from_n_id,
    pss_sequence,
    pss_subcarrier_offsets_from_ssb_centre,
    sss_delay_from_pss_s,
    sss_sequence_bank,
    symbol_period_s,
)
from cellscan.model.nr_constants import (
    N_ID_1_COUNT,
    N_ID_2_VALUES,
    SSS_LENGTH,
)
from tools.nr_spike import (
    ANALYSIS_WINDOW_S,
    _fold_period_ms,
    CFO_GRID_SUBCARRIERS,
    OVERSAMPLE,
    PSS_GRID_SUBCARRIERS,
    SURROGATE_SEED,
    PssCorrelator,
    _best_over_cfo,
    load_window,
    surrogate_sequences,
    synthesise_ssb_capture,
)

logger = logging.getLogger("nr_sss_spike")

# ---------------------------------------------------------------------------
# Detector parameters. Fixed before any Stage B capture was analysed.
# ---------------------------------------------------------------------------

# How many PSS arrivals to score per (GSCN, SCS) hypothesis. A 100 ms window
# at 20 ms periodicity holds five bursts, and a burst below 3 GHz holds up to
# eight SSBs, so forty is the ceiling the geometry allows. Probing all of them
# unconditionally is docs/WCDMA_DECODER.md §4.5's rule -- the gate decides
# what is real, never a peak-height cutoff, because a cutoff is what hid the
# second WCDMA cell.
N_ARRIVALS = 40

# Minimum separation between two arrivals, in OFDM symbols. Case C's SSB
# first symbols are {2, 8, 16, 22}, i.e. six symbols apart at the closest, so
# a two-symbol guard cannot merge two genuine SSBs while still stopping the
# same arrival being counted twice through its own correlation skirt.
ARRIVAL_GUARD_SYMBOLS = 2

# The surrogate bank is 336 shuffled sequences, not eight. The real search
# takes a maximum over 336 hypotheses; comparing that against a maximum over
# eight would hand the real bank a search the surrogates never got and the
# margin would partly measure the size of the bank. Same size, same length,
# same +/-1 balance per row (a permutation cannot change the balance), wrong
# order. This is docs/NR_DECODER.md §2.3's rule applied to a 336-way search.
N_SSS_SURROGATES = N_ID_1_COUNT

# Channel-estimate smoothing, in subcarriers. The PSS gives a per-subcarrier
# estimate H(k) = r_PSS(k) d_PSS(k) whose noise is as large as the SSS's own;
# averaging it over neighbours trades a bias against that noise, and the
# bandwidth over which it is safe follows from the cyclic prefix rather than
# from any measurement. A signal whose delay spread exceeded the 2.34 us
# prefix at 30 kHz SCS would already be un-decodable, so the coherence
# bandwidth is at least 1/2.34 us = 427 kHz = 14 subcarriers. Smoothing over
# five is comfortably inside that.
CHANNEL_SMOOTH_SUBCARRIERS = 5

# SSB occasions of one beam repeat at the SSB periodicity, carrying the same
# sequence through the same channel, so their c(k) may be summed *coherently*
# before the 336-way correlation. A 100 ms window at 20 ms holds five, worth
# up to 7 dB. This is not optional: without it the per-occasion score on the
# live carrier sits at 17 dB peak-to-floor and does not lock (§3.5).
ACCUMULATE_OVER_OCCASIONS = True

# How close two arrivals must be, modulo the periodicity, to be occasions of
# the same SSB. One symbol.
OCCASION_TOLERANCE_SYMBOLS = 1.0

# Wrong-delay hypotheses for the third gate criterion. Offsets from the PSS
# symbol, in symbol periods; the true SSS is at exactly +2 (Table 7.4.3.1-1).
# Half-symbol entries are there because a wrong *convention* would be a whole
# number of symbols out while a wrong *timebase* would not.
WRONG_DELAY_SYMBOLS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 4.0)

# Gate. Under noise alone the best of 336 Rayleigh-distributed scores sits
# about sqrt(ln(336)/ln(2)) = 2.9 in amplitude over the median, i.e. ~9.3 dB,
# so a peak-to-floor gate has to clear that with room. 12 dB does.
SSS_PEAK_TO_FLOOR_GATE_DB = 12.0

# The measurement the gate really turns on, as in Stage A. A clean SSS scores
# 127|H|^2 against a surrogate's ~sqrt(127)|H|^2 times the same 2.9 order
# statistic, i.e. about 11.8 dB; under noise alone both are a maximum over 336
# of the same distribution and the margin collapses to ~0 dB.
SSS_SURROGATE_MARGIN_GATE_DB = 6.0

# The third criterion, and the one this stage would not have without a
# mistake first: the same score computed with the SSS taken from the wrong
# OFDM symbol. It is a surrogate test in *time* rather than in sequence, and
# it is independent of the other two -- a detector reading the wrong slot, or
# a signal whose apparent consistency comes from a transmitter repeating
# something that is not an SSS, fails here while passing both of the others.
# See docs/NR_DECODER.md §3.5 for the failure that put it in.
#
# Set to 6.0 dB for consistency with the surrogate gate above rather than
# fitted to anything: it is the same "six decibels of separation" standard
# Stage A and M12 both used. It is the one threshold in this stage NOT fixed
# before live data was seen, and §3.5 says so plainly.
SSS_DELAY_MARGIN_GATE_DB = 6.0

# Stage A's own gate, applied here to decide which arrivals are worth scoring
# at all. Imported rather than restated so the two stages cannot drift.
from tools.nr_spike import (  # noqa: E402
    PEAK_TO_FLOOR_GATE_DB,
    SURROGATE_MARGIN_GATE_DB,
)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class SsbDetection:
    """One SSB — one beam — with every occasion of it in the window summed.

    Not one PSS arrival: arrivals that repeat at the SSB periodicity are
    occasions of the *same* SSB carrying the *same* sequence through the same
    channel, and summing their c(k) before the 336-way correlation is worth up
    to 7 dB over 100 ms. `occasion_times_s` lists what was summed and
    `per_occasion_n_id_1` what each occasion said on its own, so a group that
    was wrongly merged is visible rather than hidden inside an average.
    """

    arrival_time_s: float
    occasion_times_s: list[float]
    per_occasion_n_id_1: list[int]
    pss_peak_to_floor_db: float
    n_id_1: int
    n_id_2: int
    pci: int
    sss_peak_to_floor_db: float
    sss_surrogate_margin_db: float
    # The same score with the SSS read from the wrong OFDM symbol. See
    # SSS_DELAY_MARGIN_GATE_DB.
    sss_delay_margin_db: float
    best_wrong_delay_symbols: float
    # Best over second-best among the 336 N_ID^(1) hypotheses. Reported
    # because the prompt asks for it; NOT the gate, and see `NrCell` for why
    # it is the wrong number to gate on when two cells share a capture.
    sss_margin_db: float
    second_n_id_1: int
    detected: bool


@dataclass
class NrCell:
    """One cell: every SSB detection that agreed on one PCI.

    This is the Stage B answer, and its shape is the answer to task 4b. One
    NR cell transmits up to eight SSBs per burst below 3 GHz, all carrying the
    same PCI, so several detections collapse into one of these. A capture with
    two cells in it produces two of these, which is M12 Stage C2's
    one-report-per-cell rule (docs/WCDMA_DECODER.md §6 item 1) and not a new
    mechanism.
    """

    pci: int
    n_id_1: int
    n_id_2: int
    gscn: int
    ssb_freq_hz: float
    scs_khz: int
    cfo_hz: float
    n_ssb_detections: int
    # Aggregates over the collapsed detections. The best is what a report
    # would carry; the spread is what says the collapse was legitimate.
    best_sss_surrogate_margin_db: float
    median_sss_surrogate_margin_db: float
    best_sss_margin_db: float
    ssb_arrival_times_s: list[float]
    detections: list[SsbDetection] = field(default_factory=list)


@dataclass
class HypothesisResult:
    """One (GSCN, SCS) hypothesis of one capture."""

    gscn: int
    ssb_freq_hz: float
    scs_khz: int
    pss_detected: bool
    pss_peak_to_floor_db: float
    pss_surrogate_margin_db: float
    best_n_id_2: int
    cfo_hz: float
    n_ssb_scored: int  # SSBs (occasion groups), not raw PSS arrivals
    fold_period_ms: float = float("nan")
    # The best SSS surrogate margin found at ANY scored arrival, gated or
    # not, and the PCI that produced it. Without this a negative control
    # could only report an absence; with it, it reports a measurement --
    # which is the difference docs/NR_DECODER.md §2.6 insisted on for the
    # Stage A nulls and the same rule applies here.
    best_ungated_sss_surrogate_margin_db: float = float("-inf")
    best_ungated_pci: int | None = None
    n_distinct_ungated_pci: int = 0
    cells: list[NrCell] = field(default_factory=list)


@dataclass
class CaptureAnalysis:
    capture_id: str
    meta_path: str
    centre_hz: float
    sample_rate_hz: float
    kind: str
    hypotheses: list[HypothesisResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sequence banks
# ---------------------------------------------------------------------------


def sss_surrogate_bank(n_id_2: int, rng: np.random.Generator) -> np.ndarray:
    """336 independent shuffles of the 336 real SSS sequences.

    Row `k` is a permutation of `sss_sequence(k, n_id_2)`, so the bank has the
    same size, the same length and the same per-row +/-1 balance as the real
    one. What it does not have is the Gold-code structure, which is precisely
    the thing under test.
    """
    real = sss_sequence_bank(n_id_2)
    return np.stack([rng.permutation(row) for row in real])


# ---------------------------------------------------------------------------
# Symbol extraction
# ---------------------------------------------------------------------------


def _subcarrier_bins(n_fft: int) -> np.ndarray:
    """FFT bin index of each of the 127 PSS/SSS subcarriers.

    Offsets from SS_REF run -64..+62 (`pss_subcarrier_offsets_from_ssb_centre`),
    and the DFT of one symbol body has bins spaced exactly one subcarrier
    apart, so this is a plain modulo.
    """
    offsets = pss_subcarrier_offsets_from_ssb_centre().astype(int)
    return offsets % n_fft


def extract_symbol(
    baseband: np.ndarray, start_sample: int, rate_hz: float, scs_hz: float
) -> np.ndarray | None:
    """The 127 occupied subcarriers of one OFDM symbol body.

    `start_sample` is the first sample of the *useful* part, the cyclic prefix
    already skipped. Returns None if the symbol runs off the end of the
    window, which is a real condition near the last arrival and must not be
    papered over with zero padding -- a zero-padded symbol scores like noise
    and would quietly join the surrogate population.
    """
    n_fft = int(round(rate_hz / scs_hz))
    if start_sample < 0 or start_sample + n_fft > len(baseband):
        return None
    grid = np.fft.fft(baseband[start_sample : start_sample + n_fft])
    return grid[_subcarrier_bins(n_fft)]


def find_arrivals(
    magnitude: np.ndarray, rate_hz: float, scs_hz: float, n: int = N_ARRIVALS
) -> list[int]:
    """Sample index of the strongest `n` PSS arrivals, greedily with a guard.

    No height threshold: docs/WCDMA_DECODER.md §4.5 removed one from the
    WCDMA detector because it was excusing the negative controls from being
    probed, and the same rule holds here. The arrivals are handed to the SSS
    gate, and the gate decides.
    """
    guard = int(round(ARRIVAL_GUARD_SYMBOLS * symbol_period_s(scs_hz) * rate_hz))
    work = magnitude.astype(np.float64).copy()
    out: list[int] = []
    for _ in range(n):
        idx = int(np.argmax(work))
        if not np.isfinite(work[idx]) or work[idx] <= 0.0:
            break
        out.append(idx)
        lo, hi = max(0, idx - guard), min(len(work), idx + guard + 1)
        work[lo:hi] = 0.0
    return out


# ---------------------------------------------------------------------------
# The SSS search
# ---------------------------------------------------------------------------


def smooth_channel(h: np.ndarray, width: int = CHANNEL_SMOOTH_SUBCARRIERS) -> np.ndarray:
    """Moving average of a channel estimate across subcarriers.

    Edges are handled by mirroring rather than by zero padding: the SSS's
    outermost subcarriers are as real as the middle ones, and zero padding
    would attenuate exactly the two ends of the sequence, which biases the
    correlation for every hypothesis in the same direction and is therefore
    invisible in a surrogate test.
    """
    if width <= 1:
        return h
    pad = width // 2
    extended = np.concatenate([h[1 : pad + 1][::-1], h, h[-pad - 1 : -1][::-1]])
    kernel = np.ones(width) / width
    return np.convolve(extended, kernel, mode="valid")


def group_occasions(
    arrivals: list[int], rate_hz: float, scs_hz: float, period_ms: float
) -> list[list[int]]:
    """Partition PSS arrivals into occasions of the same SSB.

    Two arrivals belong to the same SSB when they are the same distance into
    the SSB period, to within one OFDM symbol. Grouping on arrival time
    modulo the periodicity is safe *here* and unsafe as a cell-grouping key
    (`collapse_to_cells`), and the difference is worth being clear about:
    this groups repetitions of one beam so their sequences can be summed,
    which is a statement about time only. Deciding cell identity from timing
    is what merged two WCDMA cells in docs/WCDMA_DECODER.md §4.5.

    Its one real limitation: two co-channel cells whose SSBs sit at the same
    candidate position would be merged, and the accumulated c(k) would be a
    mixture. `per_occasion_n_id_1` is reported so that shows up.
    """
    if not np.isfinite(period_ms) or period_ms <= 0:
        return [[a] for a in arrivals]
    period = rate_hz * period_ms / 1000.0
    tol = OCCASION_TOLERANCE_SYMBOLS * symbol_period_s(scs_hz) * rate_hz
    groups: list[list[int]] = []
    phases: list[float] = []
    for a in sorted(arrivals):
        phase = a % period
        for i, ref in enumerate(phases):
            delta = abs(phase - ref)
            if min(delta, period - delta) <= tol:
                groups[i].append(a)
                break
        else:
            groups.append([a])
            phases.append(phase)
    return groups


def _accumulate(
    baseband: np.ndarray,
    starts: list[int],
    delay_samples: int,
    rate_hz: float,
    scs_hz: float,
    d_pss: np.ndarray,
) -> np.ndarray | None:
    """Sum c(k) = r_SSS(k) conj(H_smooth(k)) over every occasion of one SSB.

    c(k) ~= |H(k)|^2 d_SSS(k) times a constant phase set by the carrier offset
    over the two-symbol gap. That phase is the same at every occasion, so the
    sum is coherent and 5 occasions are worth 7 dB.
    """
    total = np.zeros(SSS_LENGTH, dtype=np.complex128)
    used = 0
    for start in starts:
        r_pss = extract_symbol(baseband, start, rate_hz, scs_hz)
        r_sss = extract_symbol(baseband, start + delay_samples, rate_hz, scs_hz)
        if r_pss is None or r_sss is None:
            continue
        total += r_sss * np.conj(smooth_channel(r_pss * d_pss))
        used += 1
    return total if used else None


def _db(num: float, den: float) -> float:
    if den <= 0.0 or num <= 0.0:
        return float("-inf")
    return float(20.0 * np.log10(num / den))


def score_ssb(
    baseband: np.ndarray,
    starts: list[int],
    rate_hz: float,
    scs_hz: float,
    n_id_2: int,
    real_bank: np.ndarray,
    surrogate_bank: np.ndarray,
    pss_peak_to_floor_db: float,
) -> SsbDetection | None:
    """Score all 336 N_ID^(1) hypotheses for one SSB, over all its occasions."""
    d_pss = pss_sequence(n_id_2)
    nominal = int(round(sss_delay_from_pss_s(scs_hz) * rate_hz))
    c = _accumulate(baseband, starts, nominal, rate_hz, scs_hz, d_pss)
    if c is None:
        return None

    scores = np.abs(real_bank @ c)
    surrogate = float(np.abs(surrogate_bank @ c).max())
    order = np.argsort(scores)[::-1]
    best, second = int(order[0]), int(order[1])
    floor = float(np.median(scores))
    ptf = _db(scores[best], floor)

    # The wrong-delay control, run over exactly the same occasions and the
    # same 336 hypotheses, so the only thing that differs is which OFDM
    # symbol the SSS is read from.
    symbol = symbol_period_s(scs_hz) * rate_hz
    wrong_ptf, wrong_at = float("-inf"), float("nan")
    for k in WRONG_DELAY_SYMBOLS:
        w = _accumulate(
            baseband, starts, int(round(k * symbol)), rate_hz, scs_hz, d_pss
        )
        if w is None:
            continue
        ws = np.abs(real_bank @ w)
        p = _db(float(ws.max()), float(np.median(ws)))
        if p > wrong_ptf:
            wrong_ptf, wrong_at = p, k

    per_occasion = []
    for start in starts:
        one = _accumulate(baseband, [start], nominal, rate_hz, scs_hz, d_pss)
        if one is not None:
            per_occasion.append(int(np.argmax(np.abs(real_bank @ one))))

    margin_sur = _db(scores[best], surrogate)
    margin_2nd = _db(scores[best], scores[second])
    margin_delay = ptf - wrong_ptf

    return SsbDetection(
        arrival_time_s=min(starts) / rate_hz,
        occasion_times_s=[round(s / rate_hz, 7) for s in sorted(starts)],
        per_occasion_n_id_1=per_occasion,
        pss_peak_to_floor_db=round(pss_peak_to_floor_db, 2),
        n_id_1=best,
        n_id_2=n_id_2,
        pci=pci_from_n_id(best, n_id_2),
        sss_peak_to_floor_db=round(ptf, 2),
        sss_surrogate_margin_db=round(margin_sur, 2),
        sss_delay_margin_db=round(margin_delay, 2),
        best_wrong_delay_symbols=wrong_at,
        sss_margin_db=round(margin_2nd, 2),
        second_n_id_1=second,
        detected=(
            ptf >= SSS_PEAK_TO_FLOOR_GATE_DB
            and margin_sur >= SSS_SURROGATE_MARGIN_GATE_DB
            and margin_delay >= SSS_DELAY_MARGIN_GATE_DB
        ),
    )


def collapse_to_cells(
    detections: list[SsbDetection],
    gscn: int,
    ssb_freq_hz: float,
    scs_khz: int,
    cfo_hz: float,
) -> list[NrCell]:
    """Group gated SSB detections by PCI. One group is one cell.

    **The decision recorded in docs/NR_DECODER.md §3.3.** The grouping key is
    the PCI and nothing else: not the arrival time, not the SSB index, not a
    beam number. An NR cell's SSBs differ in beam and in time but are
    identical in PCI by construction (TS 38.211 §7.4.2.1 -- the sequence is a
    function of N_ID^cell alone), so PCI is the only field that is invariant
    across the thing being collapsed and different across the thing that must
    not be.

    Deliberately *not* used as the key, and why:

    * **Arrival time modulo the periodicity.** Two cells at one site are
      frame-synchronous, so this would merge them -- exactly the WCDMA
      957.400 MHz failure (docs/WCDMA_DECODER.md §4.5) in a new costume.
    * **SSB candidate index.** It needs the half-frame boundary, which comes
      from the PBCH payload, which is Stage C. Deriving the collapse from
      something this stage cannot measure would make it untestable here.
    * **Correlation strength.** Beams differ in strength by design; that is
      what a beam *is*. Grouping on it would split one cell in two.

    The result is a list, never a single cell, and that is the second half of
    the decision: distinct PCIs in one capture stay distinct, producing one
    `NrCell` each. M12 Stage C2 settled that a capture yields several reports
    sharing one `source` (docs/WCDMA_DECODER.md §6 item 1); this follows it
    rather than inventing a parallel mechanism.
    """
    gated = [d for d in detections if d.detected]
    by_pci: dict[int, list[SsbDetection]] = {}
    for d in gated:
        by_pci.setdefault(d.pci, []).append(d)

    cells: list[NrCell] = []
    for pci, group in sorted(by_pci.items()):
        group.sort(key=lambda d: d.arrival_time_s)
        margins = [d.sss_surrogate_margin_db for d in group]
        cells.append(
            NrCell(
                pci=pci,
                n_id_1=group[0].n_id_1,
                n_id_2=group[0].n_id_2,
                gscn=gscn,
                ssb_freq_hz=ssb_freq_hz,
                scs_khz=scs_khz,
                cfo_hz=cfo_hz,
                n_ssb_detections=len(group),
                best_sss_surrogate_margin_db=round(max(margins), 2),
                median_sss_surrogate_margin_db=round(float(np.median(margins)), 2),
                best_sss_margin_db=round(max(d.sss_margin_db for d in group), 2),
                ssb_arrival_times_s=[round(d.arrival_time_s, 7) for d in group],
                detections=group,
            )
        )
    # Strongest cell first, but every cell is reported.
    cells.sort(key=lambda c: c.best_sss_surrogate_margin_db, reverse=True)
    return cells


# ---------------------------------------------------------------------------
# Per-capture analysis
# ---------------------------------------------------------------------------


def analyse_window(
    iq: np.ndarray,
    sample_rate_hz: float,
    centre_hz: float,
    candidates: list[tuple[int, float]],
    scs_khz_list: tuple[int, ...] = (30,),
    require_pss_gate: bool = True,
) -> list[HypothesisResult]:
    """Run Stage A's PSS stage then Stage B's SSS stage over one window.

    `require_pss_gate=False` runs the SSS stage at every hypothesis whether or
    not the PSS cleared Stage A's gate. That is how the negative controls are
    run: a control on which the SSS detector never executes is not a control
    on the SSS detector at all, it is an inherited Stage A null. This is the
    same reasoning that put a real GSCN candidate list on Stage A's controls
    (`tools/nr_sweep_capture.py`).
    """
    correlator = PssCorrelator(iq, sample_rate_hz)
    rng = np.random.default_rng(SURROGATE_SEED)
    pss_surrogates = surrogate_sequences(rng)
    pss_bank_sequences = [pss_sequence(k) for k in N_ID_2_VALUES]
    banks = {
        scs: correlator._reference_bank(
            scs * 1000.0, pss_bank_sequences + pss_surrogates
        )
        for scs in scs_khz_list
    }
    real_banks = {k: sss_sequence_bank(k) for k in N_ID_2_VALUES}
    surrogate_banks = {
        k: sss_surrogate_bank(k, np.random.default_rng(SURROGATE_SEED + 1 + k))
        for k in N_ID_2_VALUES
    }

    results: list[HypothesisResult] = []
    for gscn, ssb_hz in candidates:
        base_offset = ssb_hz - centre_hz
        for scs_khz in scs_khz_list:
            scs_hz = scs_khz * 1000.0
            rate_hz = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
            coarse = [c * scs_hz for c in CFO_GRID_SUBCARRIERS]
            best = _best_over_cfo(correlator, base_offset, scs_hz, banks[scs_khz], coarse)
            if best is None:
                continue
            pss_margin = best["ptf"] - best["sur"]
            pss_detected = (
                best["ptf"] >= PEAK_TO_FLOOR_GATE_DB
                and pss_margin >= SURROGATE_MARGIN_GATE_DB
            )
            result = HypothesisResult(
                gscn=gscn,
                ssb_freq_hz=ssb_hz,
                scs_khz=scs_khz,
                pss_detected=pss_detected,
                pss_peak_to_floor_db=round(best["ptf"], 2),
                pss_surrogate_margin_db=round(pss_margin, 2),
                best_n_id_2=best["n_id_2"],
                cfo_hz=best["cfo_hz"],
                n_ssb_scored=0,
            )
            if pss_detected or not require_pss_gate:
                n_id_2 = best["n_id_2"]
                baseband = correlator.baseband(base_offset + best["cfo_hz"], scs_hz)
                arrivals = find_arrivals(best["mag"], rate_hz, scs_hz)
                period_ms = _fold_period_ms(best["mag"], rate_hz)
                result.fold_period_ms = float(period_ms)
                groups = group_occasions(arrivals, rate_hz, scs_hz, period_ms)
                detections = []
                for group in groups:
                    det = score_ssb(
                        baseband, group, rate_hz, scs_hz, n_id_2,
                        real_banks[n_id_2], surrogate_banks[n_id_2],
                        best["ptf"],
                    )
                    if det is not None:
                        detections.append(det)
                result.n_ssb_scored = len(detections)
                if detections:
                    top = max(detections, key=lambda d: d.sss_surrogate_margin_db)
                    result.best_ungated_sss_surrogate_margin_db = round(
                        top.sss_surrogate_margin_db, 2
                    )
                    result.best_ungated_pci = top.pci
                    result.n_distinct_ungated_pci = len({d.pci for d in detections})
                result.cells = collapse_to_cells(
                    detections, gscn, ssb_hz, scs_khz, best["cfo_hz"]
                )
            results.append(result)
    return results


def analyse_capture(
    meta_path: Path,
    candidates: list[tuple[int, float]],
    kind: str,
    scs_khz_list: tuple[int, ...] = (30,),
    window_s: float = ANALYSIS_WINDOW_S,
) -> CaptureAnalysis:
    iq, rate_hz, centre_hz = load_window(meta_path, window_s)
    hypotheses = analyse_window(
        iq, rate_hz, centre_hz, candidates, scs_khz_list,
        require_pss_gate=(kind != "negative_control"),
    )
    return CaptureAnalysis(
        capture_id=meta_path.stem,
        meta_path=str(meta_path),
        centre_hz=centre_hz,
        sample_rate_hz=rate_hz,
        kind=kind,
        hypotheses=hypotheses,
    )


# ---------------------------------------------------------------------------
# Injection — the SSS counterpart of Stage A §2.4
# ---------------------------------------------------------------------------


def synthesise_ssb_with_sss(
    sample_rate_hz: float,
    centre_hz: float,
    ssb_freq_hz: float,
    scs_khz: int,
    n_id_1: int,
    n_id_2: int,
    snr_db: float,
    duration_s: float = ANALYSIS_WINDOW_S,
    periodicity_ms: int = 20,
    cfo_hz: float = 0.0,
    n_ssb_per_burst: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A PSS+SSS burst train in AWGN, at a stated in-band SNR.

    Built on Stage A's `synthesise_ssb_capture`, which already produces the
    PSS train and the noise at a calibrated in-band SNR; this adds the SSS two
    symbol periods after each PSS arrival, at the same amplitude, so the two
    stages' sensitivity numbers are measured against the same signal.

    `n_ssb_per_burst` repeats the block at Case C's candidate spacing, which
    is what exercises the SSB collapse: several detections, one PCI.
    """
    rng = rng or np.random.default_rng(SURROGATE_SEED)
    base = synthesise_ssb_capture(
        sample_rate_hz, centre_hz, ssb_freq_hz, scs_khz, n_id_2, snr_db,
        duration_s=duration_s, periodicity_ms=periodicity_ms, cfo_hz=cfo_hz,
        rng=rng,
    )
    scs_hz = scs_khz * 1000.0
    n = len(base)

    # Rebuild the PSS symbol exactly as Stage A does, then swap the sequence
    # for the SSS -- guaranteeing identical amplitude, rate and band-limiting.
    from tools.nr_spike import pss_time_symbol

    def upsampled(seq: np.ndarray) -> np.ndarray:
        sym = pss_time_symbol(seq)
        native = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
        up = int(round(sample_rate_hz / native))
        spec = np.fft.fft(sym)
        pad = np.zeros(len(sym) * up, dtype=np.complex128)
        half = len(sym) // 2
        pad[:half] = spec[:half]
        pad[-half:] = spec[half:]
        return np.fft.ifft(pad) * up

    sss_sym = upsampled(sss_sequence_bank(n_id_2)[n_id_1])
    pss_sym = upsampled(pss_sequence(n_id_2))

    sss_offset = int(round(sss_delay_from_pss_s(scs_hz) * sample_rate_hz))
    block_step = int(round(6 * symbol_period_s(scs_hz) * sample_rate_hz))
    step = int(round(sample_rate_hz * periodicity_ms / 1000.0))
    start = int(round(0.137 * step))

    extra = np.zeros(n, dtype=np.complex128)
    for burst in range(start, n - len(pss_sym), step):
        for b in range(n_ssb_per_burst):
            p = burst + b * block_step
            if p + sss_offset + len(sss_sym) >= n:
                break
            extra[p + sss_offset : p + sss_offset + len(sss_sym)] += sss_sym
            if b > 0:  # Stage A's helper only laid down the first PSS.
                extra[p : p + len(pss_sym)] += pss_sym

    t = np.arange(n) / sample_rate_hz
    extra *= np.exp(2j * np.pi * (ssb_freq_hz - centre_hz + cfo_hz) * t)
    return (base + extra).astype(np.complex64)


def run_injection_test(
    snr_list: tuple[float, ...] = (0.0, -6.0, -12.0, -18.0, -21.0, -24.0, -27.0, -30.0),
    sample_rate_hz: float = 15.36e6,
    centre_hz: float = 2_600_000_000.0,
    ssb_freq_hz: float = 2_595_800_000.0,
    scs_khz: int = 30,
    n_id_1: int = 217,
    n_id_2: int = 1,
    cfo_hz: float = 4_300.0,
) -> list[dict]:
    """At what in-band SNR does the SSS stop resolving 336 hypotheses?

    Deliberately awkward, as Stage A's was: N_ID^(2) = 1 rather than Stage A's
    detected 0, an N_ID^(1) in the third m0 block so both shift formulas are
    exercised, and a CFO on no grid point.
    """
    out = []
    true_pci = pci_from_n_id(n_id_1, n_id_2)
    for snr_db in snr_list:
        iq = synthesise_ssb_with_sss(
            sample_rate_hz, centre_hz, ssb_freq_hz, scs_khz, n_id_1, n_id_2,
            snr_db, cfo_hz=cfo_hz,
            rng=np.random.default_rng(SURROGATE_SEED + int(snr_db * 10)),
        )
        hyp = analyse_window(
            iq, sample_rate_hz, centre_hz, [(6648, ssb_freq_hz)], (scs_khz,),
            require_pss_gate=False,
        )[0]
        cells = hyp.cells
        out.append(
            {
                "snr_db": snr_db,
                "pss_ptf_db": hyp.pss_peak_to_floor_db,
                "pss_margin_db": hyp.pss_surrogate_margin_db,
                "n_cells": len(cells),
                "pci": cells[0].pci if cells else None,
                "correct": bool(cells) and cells[0].pci == true_pci,
                "n_ssb": cells[0].n_ssb_detections if cells else 0,
                "sss_margin_db": cells[0].best_sss_margin_db if cells else None,
                "sss_surrogate_margin_db": (
                    cells[0].best_sss_surrogate_margin_db if cells else None
                ),
            }
        )
        logger.info(
            "SNR %+6.1f dB  cells=%d  pci=%s (true %d)  margin=%s  surrogate=%s",
            snr_db, out[-1]["n_cells"], out[-1]["pci"], true_pci,
            out[-1]["sss_margin_db"], out[-1]["sss_surrogate_margin_db"],
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def dump_accumulation(
    meta_path: Path, gscn: int, scs_khz: int, out_path: Path,
    window_s: float = ANALYSIS_WINDOW_S,
) -> np.ndarray:
    """Write the accumulated c(k) of the strongest SSB at one hypothesis.

    127 complex numbers -- 2 KB against the 246 MB capture they came from,
    and the smallest object that still carries the whole Stage B result. The
    NR counterpart of Stage A's `.foldprofile.npy` (docs/NR_DECODER.md §2.8),
    and it exists for the same reason: the raw IQ is deleted after a decode
    run (docs/REPORTING.md §5), so without this the live result would rest on
    a log line.

    `tests/test_nr_sss_spike.py` correlates these against a locally generated
    sequence bank and re-derives the PCI, so the live finding is reproducible
    with no hardware attached.
    """
    from cellscan.model.arfcn import gscn_to_hz

    iq, rate_hz, centre_hz = load_window(meta_path, window_s)
    correlator = PssCorrelator(iq, rate_hz)
    rng = np.random.default_rng(SURROGATE_SEED)
    bank = correlator._reference_bank(
        scs_khz * 1000.0,
        [pss_sequence(k) for k in N_ID_2_VALUES] + surrogate_sequences(rng),
    )
    scs_hz = scs_khz * 1000.0
    ssb_hz = gscn_to_hz(gscn)
    base_offset = ssb_hz - centre_hz
    best = _best_over_cfo(
        correlator, base_offset, scs_hz, bank,
        [c * scs_hz for c in CFO_GRID_SUBCARRIERS],
    )
    if best is None:
        raise ValueError(f"{meta_path}: no PSS hypothesis at GSCN {gscn}")
    rate = PSS_GRID_SUBCARRIERS * OVERSAMPLE * scs_hz
    baseband = correlator.baseband(base_offset + best["cfo_hz"], scs_hz)
    arrivals = find_arrivals(best["mag"], rate, scs_hz)
    groups = group_occasions(
        arrivals, rate, scs_hz, _fold_period_ms(best["mag"], rate)
    )
    nominal = int(round(sss_delay_from_pss_s(scs_hz) * rate))
    d_pss = pss_sequence(best["n_id_2"])
    real = sss_sequence_bank(best["n_id_2"])
    chosen, chosen_score = None, -np.inf
    for group in groups:
        c = _accumulate(baseband, group, nominal, rate, scs_hz, d_pss)
        if c is None:
            continue
        score = float(np.abs(real @ c).max() / np.median(np.abs(real @ c)))
        if score > chosen_score:
            chosen, chosen_score = c, score
    if chosen is None:
        raise ValueError(f"{meta_path}: no scorable SSB at GSCN {gscn}")
    np.save(out_path, chosen.astype(np.complex128))
    logger.info("wrote %s (N_ID2=%d, peak/median %.2f dB)",
                out_path, best["n_id_2"], 20 * np.log10(chosen_score))
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="a Stage B capture manifest")
    parser.add_argument("--meta", type=Path, nargs="*", default=[])
    parser.add_argument("--gscn", type=int, nargs="*", default=None)
    parser.add_argument("--scs", type=int, nargs="*", default=[30])
    parser.add_argument("--kind", default="raster")
    parser.add_argument("--inject", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--window-s", type=float, default=ANALYSIS_WINDOW_S)
    parser.add_argument("--dump-acc", type=Path, default=None,
                        help="write the accumulated c(k) of --meta/--gscn/--scs here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.dump_acc:
        dump_accumulation(
            args.meta[0], args.gscn[0], args.scs[0], args.dump_acc, args.window_s
        )
        return 0

    if args.inject:
        rows = run_injection_test()
        if args.out:
            args.out.write_text(json.dumps(rows, indent=1))
        return 0

    from cellscan.model.arfcn import gscn_to_hz

    jobs: list[tuple[Path, list[tuple[int, float]], str]] = []
    if args.manifest:
        for rec in json.loads(args.manifest.read_text()):
            if not rec.get("ok"):
                logger.warning("skipping %s: %s", rec["capture_id"], rec.get("error"))
                continue
            cand = list(zip(rec["gscn"], rec["gscn_hz"]))
            if args.gscn:
                cand = [c for c in cand if c[0] in args.gscn]
            jobs.append((Path(rec["meta_path"]), cand, rec["kind"]))
    for meta in args.meta:
        gscn = args.gscn or []
        jobs.append((meta, [(g, gscn_to_hz(g)) for g in gscn], args.kind))

    analyses = []
    for meta, cand, kind in jobs:
        logger.info("%s: %d GSCN x %d SCS [%s]", meta.stem, len(cand), len(args.scs), kind)
        try:
            a = analyse_capture(meta, cand, kind, tuple(args.scs), args.window_s)
        except ValueError as exc:
            logger.error("%s rejected: %s", meta.stem, exc)
            continue
        analyses.append(a)
        for h in a.hypotheses:
            for c in h.cells:
                logger.info(
                    "  GSCN %d %.3f MHz %d kHz -> PCI %d (N_ID1=%d N_ID2=%d) "
                    "%d SSB, surrogate %.2f dB, 2nd-best %.2f dB",
                    h.gscn, h.ssb_freq_hz / 1e6, h.scs_khz, c.pci, c.n_id_1,
                    c.n_id_2, c.n_ssb_detections, c.best_sss_surrogate_margin_db,
                    c.best_sss_margin_db,
                )
    if args.out:
        args.out.write_text(json.dumps([asdict(a) for a in analyses], indent=1))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
