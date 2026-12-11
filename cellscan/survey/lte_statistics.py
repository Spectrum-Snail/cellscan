# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage C remediation — candidate decision statistics for the LTE PSS.

This module does **not** change the correlator. It changes only *what is read
off it*. `LtePssEvidence` is one pass of `cellscan.survey.lte_pss`'s own
correlator — same 128-subcarrier band limit, same x2 oversampling, same three
roots plus eight permuted surrogates, same seven-point half-subcarrier CFO
grid — recording enough per-root, per-CFO and per-occasion detail that six
candidate statistics can be scored from it *without re-correlating*. That is
what makes the bake-off in docs/SURVEY.md §9 a comparison of statistics rather
than a comparison of search configurations.

The six candidates, each a pure function of one `LtePssEvidence`:

| | Statistic |
|---|---|
| `S0` | the current permutation-surrogate margin, unchanged — the baseline |
| `S1` | best root minus second-best root, already computed inside the detector |
| `S2` | peak-to-floor alone |
| `S3` | structural conjunction: peak-to-floor AND 5 ms fold AND stable N_ID^(2) AND bounded, consistent CFO |
| `S4` | `S1` AND `S3` |
| `S5` | `S3` with non-coherent accumulation across PSS occasions before scoring |

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from cellscan.decoders.lte.sync_signals import pss_sequence
from cellscan.model.lte_constants import (
    LTE_N_ID_2_VALUES,
    LTE_PSS_PERIOD_S,
    LTE_SUBCARRIER_SPACING_HZ,
)
from cellscan.survey.lte_pss import (
    CFO_GRID_SUBCARRIERS,
    CORRELATION_RATE_HZ,
    FOLD_HARMONIC_TOLERANCE,
    FOLD_PERIODS_S,
    LtePssCorrelator,
    N_SURROGATES,
    SURROGATE_SEED,
    surrogate_sequences,
)

logger = logging.getLogger("cellscan.survey.lte_statistics")

# Half a subcarrier. The CFO grid's own step (`CFO_GRID_SUBCARRIERS`), so
# "within half a subcarrier" is exactly "the grid's centre three points" and
# involves no new number. TS 36.211 §6.12 fixes the 15 kHz spacing.
HALF_SUBCARRIER_HZ = LTE_SUBCARRIER_SPACING_HZ / 2.0

# One PSS occasion is one 5 ms period, TS 36.211 §6.11.1.2 ("the last OFDM
# symbol in slots 0 and 10", FDD — two per 10 ms radio frame).
OCCASION_S = LTE_PSS_PERIOD_S


def resolve_n_id_2(
    occasion_n_id_2: Sequence[int], argmax_n_id_2: int, n_roots: int
) -> tuple[int, tuple[int, ...]]:
    """The N_ID^(2) most 5 ms occasions independently chose, not the single
    largest peak in the whole window.

    A tie keeps `argmax_n_id_2`, since a tie carries no information the
    argmax lacks; a real disagreement takes the plurality's smallest root
    index, for a total order with no dependence on dict/tuple iteration.

    Pure and independent of the correlator, so it is tested directly against
    the exact §9.6 vote tally rather than through a captured fixture.
    """
    votes = tuple(sum(1 for k in occasion_n_id_2 if k == r) for r in range(n_roots))
    if not occasion_n_id_2:
        return argmax_n_id_2, votes
    best_count = max(votes)
    winners = [r for r, v in enumerate(votes) if v == best_count]
    resolved = argmax_n_id_2 if argmax_n_id_2 in winners else winners[0]
    return resolved, votes


def _ptf_db(power: np.ndarray) -> float:
    """Peak over median power, in dB. `lte_pss._peak_to_floor_db`'s statistic."""
    floor = float(np.median(power))
    if floor <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(float(power.max()) / floor))


@dataclass(frozen=True)
class LtePssEvidence:
    """Everything six statistics need, from one pass of one correlator."""

    centre_hz: float
    offset_hz: float
    sample_rate_hz: float
    window_s: float

    # -- per-root, per-CFO peak-to-floor, in dB. Shape (3, len(CFO grid)).
    ptf_db: tuple[tuple[float, ...], ...]
    # -- the best any of the eight permutation surrogates reached, over the
    #    same CFO grid. S0's `surrogate_best_db`.
    surrogate_best_db: float

    best_n_id_2: int
    best_cfo_hz: float
    best_ptf_db: float
    peak_sample: int

    fold_period_ms: float

    # -- per-occasion detail at the winning CFO, one entry per 5 ms period.
    n_occasions: int
    occasion_n_id_2: tuple[int, ...]
    occasion_cfo_hz: tuple[float, ...]
    occasion_peak_offset: tuple[int, ...]
    """Sample index of each occasion's peak *within* its own 5 ms period."""

    # -- accumulation across occasions, both ways, at the winning (root, CFO).
    noncoherent_ptf_db: float
    coherent_ptf_db: float

    # -- `resolve_n_id_2`'s output. `best_n_id_2` above stays the raw
    # single-window argmax deliberately -- it is what `best_ptf_db` and
    # therefore S0's margin are indexed by, and S0 has to keep reproducing
    # `LtePssCorrelator.analyse` exactly. `resolved_n_id_2` is the corrected
    # value a report or a decode-comparison should read.
    resolved_n_id_2: int = -1
    n_id_2_votes: tuple[int, ...] = ()
    """Occasion count per root, indexed by N_ID^(2) (0, 1, 2)."""

    @property
    def margin_db(self) -> float:
        """S0's scalar: peak-to-floor over the best surrogate. `score_s0`'s
        value, exposed here so a consumer that only needs the gate does not
        have to import the scorer."""
        return self.best_ptf_db - self.surrogate_best_db

    @property
    def best_root_ptf_db(self) -> float:
        return max(self.ptf_db[self.best_n_id_2])

    @property
    def second_root_ptf_db(self) -> float:
        """The best peak-to-floor either *other* root reached, over the grid.

        Both sides see the whole CFO grid, for docs/SURVEY.md §4.4's reason:
        giving only one side the search would let the width of the grid show
        up as sequence specificity.
        """
        return max(
            max(self.ptf_db[r]) for r in LTE_N_ID_2_VALUES if r != self.best_n_id_2
        )

    @property
    def n_id_2_agreeing_occasions(self) -> int:
        """How many occasions independently chose the winning N_ID^(2)."""
        if not self.occasion_n_id_2:
            return 0
        return sum(1 for k in self.occasion_n_id_2 if k == self.best_n_id_2)

    @property
    def cfo_agreeing_occasions(self) -> int:
        """How many occasions independently chose the winning CFO hypothesis."""
        if not self.occasion_cfo_hz:
            return 0
        return sum(1 for f in self.occasion_cfo_hz if f == self.best_cfo_hz)


class LtePssEvidenceCorrelator(LtePssCorrelator):
    """`LtePssCorrelator` with the phase kept and the occasions resolved.

    Subclassed rather than modified so that `cellscan/survey/classify.py`'s
    production path is untouched and `S0` is reproduced by the *same* code
    that produced docs/SURVEY.md §4.5, not by a re-implementation of it.

    Two things are read off the correlation that the base class discards:

    * the **complex** correlation rather than its magnitude, which is what
      coherent accumulation across occasions needs;
    * the correlation resolved into 5 ms PSS occasions, which is what a
      per-occasion N_ID^(2) and a per-occasion CFO need.

    Neither changes the correlation. The band limit, the oversampling, the
    reference bank, the CFO grid and the peak-over-median-power score are the
    base class's, inherited unchanged.
    """

    def correlate_complex(self, offset_hz: float, bank: np.ndarray) -> np.ndarray:
        a = self._sub_band_spectrum(offset_hz)
        return np.fft.ifft(a[None, :] * bank, axis=-1)

    def evidence(
        self, centre_hz: float, capture_centre_hz: float, window_s: float
    ) -> LtePssEvidence | None:
        if self._bank is None:
            rng = np.random.default_rng(SURROGATE_SEED)
            sequences = [pss_sequence(k) for k in LTE_N_ID_2_VALUES]
            sequences += surrogate_sequences(rng)
            self._bank = self._reference_bank(sequences)

        base_offset = float(centre_hz) - float(capture_centre_hz)
        n_pss = len(LTE_N_ID_2_VALUES)
        occ_len = int(round(CORRELATION_RATE_HZ * OCCASION_S))

        n_cfo = len(CFO_GRID_SUBCARRIERS)
        ptf = np.full((n_pss, n_cfo), -np.inf)
        peak_idx = np.zeros((n_pss, n_cfo), dtype=int)
        surrogate_best = -np.inf
        # Per-occasion peak magnitude, for every root and every CFO. This is
        # the reduction that makes the per-occasion tests affordable: the full
        # (root, CFO, sample) cube is never held, only its per-occasion maxima.
        occ_peak: np.ndarray | None = None
        occ_arg: np.ndarray | None = None
        keep: dict[int, np.ndarray] = {}

        for j, cfo_cells in enumerate(CFO_GRID_SUBCARRIERS):
            cfo_hz = cfo_cells * LTE_SUBCARRIER_SPACING_HZ
            try:
                corr = self.correlate_complex(base_offset + cfo_hz, self._bank)
            except ValueError as exc:
                logger.debug("skipping %.0f Hz: %s", base_offset + cfo_hz, exc)
                return None
            power = np.abs(corr) ** 2
            n_occ = power.shape[1] // occ_len
            if occ_peak is None:
                occ_peak = np.zeros((n_pss, n_cfo, max(n_occ, 1)))
                occ_arg = np.zeros((n_pss, n_cfo, max(n_occ, 1)), dtype=int)
            for r in range(n_pss):
                ptf[r, j] = _ptf_db(power[r])
                peak_idx[r, j] = int(np.argmax(power[r]))
                if n_occ >= 1:
                    folded = power[r, : n_occ * occ_len].reshape(n_occ, occ_len)
                    occ_peak[r, j, :n_occ] = folded.max(axis=1)
                    occ_arg[r, j, :n_occ] = folded.argmax(axis=1)
            surrogate_best = max(
                surrogate_best, max(_ptf_db(power[r]) for r in range(n_pss, len(corr)))
            )
            keep[j] = corr[:n_pss].copy()

        # The winner, chosen exactly as `LtePssCorrelator.analyse` chooses it:
        # the largest peak-to-floor any root reached at any CFO.
        flat = int(np.argmax(ptf))
        best_r, best_j = divmod(flat, n_cfo)
        best_cfo_hz = CFO_GRID_SUBCARRIERS[best_j] * LTE_SUBCARRIER_SPACING_HZ
        best_corr = keep[best_j][best_r]
        n_occ = len(best_corr) // occ_len

        assert occ_peak is not None and occ_arg is not None
        occ_n_id_2 = tuple(int(x) for x in occ_peak[:, best_j, :n_occ].argmax(axis=0))
        occ_cfo = tuple(
            float(CFO_GRID_SUBCARRIERS[int(j)] * LTE_SUBCARRIER_SPACING_HZ)
            for j in occ_peak[best_r, :, :n_occ].argmax(axis=0)
        )
        occ_offset = tuple(int(x) for x in occ_arg[best_r, best_j, :n_occ])

        # Accumulation across occasions, at the winning (root, CFO).
        if n_occ >= 2:
            block = best_corr[: n_occ * occ_len].reshape(n_occ, occ_len)
            noncoherent = _ptf_db((np.abs(block) ** 2).sum(axis=0))
            coherent = _ptf_db(np.abs(block.sum(axis=0)) ** 2)
        else:
            noncoherent = coherent = float("nan")

        resolved_n_id_2, n_id_2_votes = resolve_n_id_2(occ_n_id_2, int(best_r), n_pss)

        return LtePssEvidence(
            centre_hz=float(centre_hz),
            offset_hz=base_offset,
            sample_rate_hz=self.sample_rate_hz,
            window_s=float(window_s),
            ptf_db=tuple(tuple(float(v) for v in row) for row in ptf),
            surrogate_best_db=float(surrogate_best),
            best_n_id_2=int(best_r),
            best_cfo_hz=float(best_cfo_hz),
            best_ptf_db=float(ptf[best_r, best_j]),
            peak_sample=int(peak_idx[best_r, best_j]),
            fold_period_ms=_fold_period_ms_from_power(
                np.abs(best_corr) ** 2, CORRELATION_RATE_HZ
            ),
            n_occasions=int(n_occ),
            occasion_n_id_2=occ_n_id_2,
            occasion_cfo_hz=occ_cfo,
            occasion_peak_offset=occ_offset,
            noncoherent_ptf_db=float(noncoherent),
            coherent_ptf_db=float(coherent),
            resolved_n_id_2=resolved_n_id_2,
            n_id_2_votes=n_id_2_votes,
        )


def _fold_period_ms_from_power(power: np.ndarray, rate_hz: float) -> float:
    """`lte_pss.fold_period_ms`, taking power directly to avoid a second abs()."""
    scores: dict[float, float] = {}
    for period_s in FOLD_PERIODS_S:
        length = int(round(rate_hz * period_s))
        folds = len(power) // length
        if folds < 2:
            continue
        folded = power[: folds * length].reshape(folds, length).sum(axis=0)
        scores[period_s] = float(folded.max() / np.median(folded))
    if not scores:
        return float("nan")
    best = max(scores.values())
    return min(p for p, s in scores.items() if s >= FOLD_HARMONIC_TOLERANCE * best) * 1e3


# ---------------------------------------------------------------------------
# The six candidate statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatisticScore:
    """One statistic's reading of one candidate. No gate is applied here."""

    name: str
    value_db: float
    """The scalar the gate is compared against."""
    structural_ok: bool
    """Whether every non-threshold predicate this statistic requires passed."""
    detail: dict = field(default_factory=dict)


def score_s0(ev: LtePssEvidence) -> StatisticScore:
    """S0 — the current permutation-surrogate margin, unchanged.

    `cellscan/survey/lte_pss.py`'s own statistic, reproduced from the same
    correlator output. It is the baseline the others are compared to, and
    reproducing docs/SURVEY.md §4.5's published table from it is what proves
    this harness faithful before any comparison is made.
    """
    return StatisticScore(
        "S0",
        round(ev.best_ptf_db - ev.surrogate_best_db, 2),
        True,
        {"peak_to_floor_db": round(ev.best_ptf_db, 2),
         "surrogate_best_db": round(ev.surrogate_best_db, 2)},
    )


def score_s1(ev: LtePssEvidence) -> StatisticScore:
    """S1 — best root minus second-best root.

    `SURVEY_GAP_ANALYSIS.md` §9.5's F1. The detector already correlates all
    three roots to report `n_id_2`, so this margin costs nothing extra; the
    question it asks is *is this root 25, or is it 29 or 34?* rather than *is
    this a PSS, or a reordering of one?*

"""
    return StatisticScore(
        "S1",
        round(ev.best_root_ptf_db - ev.second_root_ptf_db, 2),
        True,
        {"best_root_ptf_db": round(ev.best_root_ptf_db, 2),
         "second_root_ptf_db": round(ev.second_root_ptf_db, 2)},
    )


def score_s2(ev: LtePssEvidence) -> StatisticScore:
    """S2 — peak-to-floor alone, with no surrogate at all.

"""
    return StatisticScore("S2", round(ev.best_ptf_db, 2), True,
                          {"peak_to_floor_db": round(ev.best_ptf_db, 2)})


@dataclass(frozen=True)
class StructuralTolerances:
    """S3's non-threshold predicates. Derived from the negative controls.

    Every field here is chosen by `tools/lte_statistic_bakeoff.py` from the
    negative population and recorded in docs/SURVEY.md §9, never from a
    positive (§9.0 protection 4).
    """

    fold_period_ms: float = 5.0
    """TS 36.211 §6.11.1.2: PSS is in the last symbol of slots 0 and 10."""
    fold_tolerance_ms: float = 0.0
    min_agreeing_occasions: int = 0
    """N in "N_ID^(2) stable across >= N occasions"."""
    max_cfo_hz: float = HALF_SUBCARRIER_HZ
    min_cfo_agreeing_occasions: int = 0


def structural_predicates(
    ev: LtePssEvidence, tol: StructuralTolerances
) -> dict[str, bool]:
    """The four structural clauses of S3, each reported separately."""
    return {
        "fold_5ms": abs(ev.fold_period_ms - tol.fold_period_ms) <= tol.fold_tolerance_ms,
        "n_id_2_stable": ev.n_id_2_agreeing_occasions >= tol.min_agreeing_occasions,
        "cfo_bounded": abs(ev.best_cfo_hz) <= tol.max_cfo_hz,
        "cfo_consistent": ev.cfo_agreeing_occasions >= tol.min_cfo_agreeing_occasions,
    }


def score_s3(ev: LtePssEvidence, tol: StructuralTolerances) -> StatisticScore:
    """S3 — peak-to-floor gated on a four-clause structural conjunction.

"""
    p = structural_predicates(ev, tol)
    return StatisticScore("S3", round(ev.best_ptf_db, 2), all(p.values()),
                          {"peak_to_floor_db": round(ev.best_ptf_db, 2),
                           "n_id_2_agreeing": ev.n_id_2_agreeing_occasions,
                           "cfo_agreeing": ev.cfo_agreeing_occasions,
                           "n_occasions": ev.n_occasions,
                           "fold_period_ms": ev.fold_period_ms, **p})


def score_s4(ev: LtePssEvidence, tol: StructuralTolerances) -> StatisticScore:
    """S4 — S1 and S3 together: the inter-root margin, structurally gated."""
    p = structural_predicates(ev, tol)
    return StatisticScore(
        "S4",
        round(ev.best_root_ptf_db - ev.second_root_ptf_db, 2),
        all(p.values()),
        {"best_root_ptf_db": round(ev.best_root_ptf_db, 2),
         "second_root_ptf_db": round(ev.second_root_ptf_db, 2),
         "n_id_2_agreeing": ev.n_id_2_agreeing_occasions,
         "cfo_agreeing": ev.cfo_agreeing_occasions,
         "n_occasions": ev.n_occasions,
         "fold_period_ms": ev.fold_period_ms, **p},
    )


def score_s5(ev: LtePssEvidence, tol: StructuralTolerances) -> StatisticScore:
    """S5 — S3, but scored on the non-coherently accumulated occasions.

    `SURVEY_GAP_ANALYSIS.md` §9.5's F4 folded into F3. The 5 ms fold is summed
    in power across the window's occasions before the peak-to-floor is taken,
    so the scalar carries the integration gain that §4.6 correctly found does
    *not* help the surrogate margin — because folding lifts the surrogates
    exactly as much as the PSS, which is one more argument that the margin was
    the wrong statistic and peak-to-floor is not.
    """
    p = structural_predicates(ev, tol)
    return StatisticScore(
        "S5", round(ev.noncoherent_ptf_db, 2), all(p.values()),
        {"noncoherent_ptf_db": round(ev.noncoherent_ptf_db, 2),
         "coherent_ptf_db": round(ev.coherent_ptf_db, 2),
         "peak_to_floor_db": round(ev.best_ptf_db, 2),
         "accumulation_gain_db": round(ev.noncoherent_ptf_db - ev.best_ptf_db, 2),
         "n_id_2_agreeing": ev.n_id_2_agreeing_occasions,
         "cfo_agreeing": ev.cfo_agreeing_occasions,
         "n_occasions": ev.n_occasions,
         "fold_period_ms": ev.fold_period_ms, **p},
    )


STATISTICS = ("S0", "S1", "S2", "S3", "S4", "S5")


def score_all(
    ev: LtePssEvidence, tol: StructuralTolerances
) -> dict[str, StatisticScore]:
    """Every candidate statistic, from one evidence record."""
    return {
        "S0": score_s0(ev),
        "S1": score_s1(ev),
        "S2": score_s2(ev),
        "S3": score_s3(ev, tol),
        "S4": score_s4(ev, tol),
        "S5": score_s5(ev, tol),
    }
