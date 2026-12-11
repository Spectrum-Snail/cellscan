# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12 Stage B: secondary SCH -> scrambling code group and frame boundary.

Stage A found a PSC peak train, which fixes the **slot** boundary and proves a
UMTS carrier is present. It cannot go further: the PSC is identical in every
UMTS cell on earth. The secondary SCH is the first cell-specific thing on the
air. Sixteen SSCs, one transmitted in each slot in parallel with the PSC over
the same first 256 chips; the length-15 sequence of them across a radio frame
names one of 64 scrambling code groups (TS 25.213 V19.0.0 §5.2.3.2 Table 4)
and, because every cyclic shift of every row of that table is distinct, names
the **frame boundary** at the same time.

Three properties of the signal determine how this module is built, and all
three were established from the specification before any of it was written.

**1. The SCH is not scrambled.** TS 25.213 §5.1.5: the P-SCH and S-SCH are
weighted and then combined with the other physical channels by complex
addition -- they are added *after* scrambling, not passed through it. So the
SSCs can be correlated against raw IQ with no knowledge of the cell's
scrambling code, which is exactly why Stage B can precede Stage C.

**2. The synchronisation codes carry a +/-1 modulation, and it is per cell,
not per slot.** TS 25.211 V19.0.0 §5.3.3.5: "The primary and secondary
synchronization codes are modulated by the symbol a ... which indicates the
presence/absence of STTD encoding on the P-CCPCH", with a = +1 when the
P-CCPCH is STTD encoded and a = -1 when it is not. It multiplies the PSC and
every SSC alike and does not change from slot to slot, so it is a **global
sign ambiguity** on the whole 15-slot observation. A sign-sensitive match
across the 15 positions would therefore be right for one cell and exactly
wrong for another, with nothing in the observation to say which.

**3. TSTD, where deployed, changes the channel from slot to slot.**
§5.3.3.5.1: under Time Switched Transmit Diversity "in even numbered slots
both PSC and SSC are transmitted on antenna 1, and in odd numbered slots both
PSC and SSC are transmitted on antenna 2". Two antennas, two propagation
paths, two phases -- alternating every slot. TSTD is optional in UTRAN and
cannot be known in advance.

(2) and (3) both say the same thing: **combine the 15 slots non-coherently,
on magnitudes.** That is also what keeps Stage B's frequency-offset tolerance
equal to Stage A's. A coherent accumulation across a 10 ms frame integrates
for 150 times as long as Stage A's 66.67 us correlation window and would be
150 times as sensitive to residual CFO -- a few hundred hertz, harmless to
Stage A, would collapse it. Nothing here ever adds two slots' complex
correlations together.

"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cellscan.decoders.wcdma.sync_codes import ssc_samples
from cellscan.model.wcdma_constants import (
    CHIPS_PER_SLOT,
    N_CODE_GROUPS,
    N_SSC,
    SLOTS_PER_FRAME,
    SSC_CODE_GROUPS,
    SSC_LENGTH_CHIPS,
)

# Surrogate count. Each surrogate is itself a maximum over all 64 x 15
# hypotheses (see `surrogate_tables`), so the surrogate statistic is far
# tighter than Stage A's best-of-8-random-sequences and eight draws bound it
# well. Kept at 8 for symmetry with Stage A, whose spread across eight was
# under 0.5 dB.
N_SURROGATE_TABLES = 8

# Fixed seed, for the reason Stage A fixed one: reproducibility across two
# captures is the gate, and a detector whose own output wandered between runs
# would make that impossible to judge.
SURROGATE_SEED = 20260822

# Wrong slot periods for the sanity sweep. 2560 chips is 1/15 of a 10 ms
# radio frame and LTE has a 10 ms radio frame too (docs/WCDMA_DECODER.md
# §2.2), so "the answer came out at the slot rate" is not by itself evidence
# of anything. Stepping the SSC extraction window at a wrong period must
# destroy the result. 3840 is LTE's 1 ms subframe, which is what both of
# Stage A's negative controls selected; 1280 is the half-slot alias; the
# others are simply near misses that keep part of the window overlapping.
WRONG_PERIOD_CHIPS = (1_280, 2_432, 2_496, 2_624, 2_688, 3_840)


@dataclass(frozen=True)
class SschResult:
    """Everything Gate B is judged on, plus the diagnostics that show why.

    Serialised to JSON so two independent captures can be diffed, exactly as
    Stage A's `SpikeResult` is.
    """

    n_slots: int
    n_frames: int

    code_group: int
    """Winning scrambling code group, 0..63 (TS 25.213 §5.2.2's j)."""
    frame_shift_slots: int
    """Winning cyclic shift: analysed slot n carries Table 4 slot
    (n + frame_shift_slots) mod 15."""
    frame_start_slot_index: int
    """Which analysed slot is spec slot #0, i.e. (-frame_shift_slots) mod 15."""

    best_score: float
    """Mean over slots of the hypothesised SSC's per-slot normalised
    magnitude. 1.0 is what pure noise gives; 16.0 is the ceiling."""
    runner_up_score: float
    """Best score over hypotheses belonging to any *other* code group."""
    group_margin_db: float
    """20 log10(best_score / runner_up_score). **Diagnostic, not a gate** --
    see `apply_gate` for why a small value here does not mean an ambiguous
    answer."""
    second_group: int
    second_shift: int
    """The runner-up hypothesis. On a carrier with more than one cell on it
    this is another cell, not an artefact of the winner."""
    n_groups_above_surrogate: int
    """How many distinct code groups have a hypothesis scoring above the best
    surrogate table. A cell-count-agnostic read of the score landscape: 1 is
    one cell, 2 is two, 0 is nothing there."""

    best_surrogate_score: float
    best_surrogate_group: int
    specificity_db: float
    surrogate_score_spread_db: float

    frames_agreeing: int
    """Frames whose own 15 slots pick the same (group, shift) as the whole."""
    first_half_group: int
    first_half_shift: int
    second_half_group: int
    second_half_shift: int
    halves_agree: bool

    best_wrong_period_score: float
    wrong_period_margin_db: float
    """20 log10(best_score / best_wrong_period_score). Stepping the SSC
    window at a wrong period must destroy the result."""

    detected: bool
    reason: str


# ---------------------------------------------------------------------------
# Hypothesis space
# ---------------------------------------------------------------------------


def _table_as_zero_based() -> np.ndarray:
    """Table 4 as a (64, 15) array of 0-based SSC indices.

    The spec numbers the SSCs 1..16 and Table 4's entries are written in that
    convention. The 1-based form is what `sync_codes.secondary_sync_code`
    takes; this is the only place the shift to 0-based array indexing
    happens, so the two conventions cannot be silently mixed anywhere else.
    """
    return np.asarray(SSC_CODE_GROUPS, dtype=np.int64) - 1


def hypothesis_indices(n_slots: int) -> np.ndarray:
    """(64, 15, n_slots) array: SSC index for each (group, shift, slot).

    Under hypothesis (g, phi), analysed slot n carries the SSC that Table 4
    puts in spec slot (n + phi) mod 15 of group g.
    """
    table = _table_as_zero_based()
    slots = np.arange(n_slots)
    shifts = np.arange(SLOTS_PER_FRAME)
    # (15, n_slots) spec-slot index for each shift
    spec_slot = (slots[None, :] + shifts[:, None]) % SLOTS_PER_FRAME
    return table[:, spec_slot]


def normalise_slots(magnitudes: np.ndarray) -> np.ndarray:
    """Divide each slot's 16 SSC magnitudes by that slot's mean.

    Fading and AGC-free capture mean slot energies differ by several dB
    across a capture; without this a handful of strong slots would decide the
    answer. After it, a slot contributes "how far above its own average this
    SSC came out", every slot on the same footing, and pure noise scores 1.0.

"""
    if magnitudes.ndim != 2 or magnitudes.shape[1] != N_SSC:
        raise ValueError(
            f"expected an (n_slots, {N_SSC}) magnitude array, got {magnitudes.shape}"
        )
    means = magnitudes.mean(axis=1, keepdims=True)
    if not np.all(means > 0):
        raise ValueError("a slot has zero total SSC correlation magnitude")
    return magnitudes / means


def score_hypotheses(normalised: np.ndarray, table_indices: np.ndarray) -> np.ndarray:
    """(64, 15) score array: mean over slots of the hypothesised SSC's value.

    `table_indices` is `hypothesis_indices(n_slots)` for the real table, or
    the relabelled equivalent for a surrogate. Non-coherent throughout --
    `normalised` holds magnitudes and this only ever sums them.
    """
    n_slots = normalised.shape[0]
    if table_indices.shape != (N_CODE_GROUPS, SLOTS_PER_FRAME, n_slots):
        raise ValueError(
            f"table_indices {table_indices.shape} does not match "
            f"{n_slots} slots"
        )
    picked = np.take_along_axis(
        normalised.T[None, None, :, :],
        table_indices[:, :, None, :],
        axis=2,
    )[:, :, 0, :]
    return picked.mean(axis=2)


def surrogate_tables(n_tables: int, seed: int = SURROGATE_SEED) -> list[np.ndarray]:
    """`n_tables` relabellings of Table 4, as (64, 15) 0-based index arrays.

    **This is the part of Stage B most able to produce a confident wrong
    answer, so the construction is argued rather than asserted.**

    Stage A's surrogate was a random 256-chip sequence in place of the PSC:
    one alternative hypothesis against one real one, like for like. Stage B's
    real statistic is not one hypothesis, it is a maximum over 64 code groups
    x 15 frame shifts = 960 of them. A surrogate that is a single shuffled
    SSC sequence is a maximum over *one*, and every code group would beat it
    comfortably -- the margin would be measuring the width of the search, not
    the sequence. That is the same asymmetry Stage A2 found and fixed in the
    CFO grid (docs/WCDMA_DECODER.md §3.1), one stage later and much larger.

    So a surrogate here is a whole 64 x 15 *table*, and it is scored by the
    same maximum over the same 960 hypotheses. The two sides then search
    identical spaces and the margin means what it says.

    The relabelling is a random permutation of the SSC alphabet {1..16}
    applied to every entry of the real table. That keeps everything about the
    hypothesis space fixed -- 64 groups, 15 shifts, the multiplicity of each
    SSC within each row, the cyclic-shift uniqueness that makes the shifts
    distinguishable -- and breaks only the one thing under test: which actual
    Golay-Hadamard code each entry points at. A table of uniformly random
    entries would be a weaker null, because it would also destroy the
    structure and so could not be reached by a mere labelling error.

    16! is about 2 x 10^13, so eight independent draws are effectively
    independent, and the identity permutation will not turn up.
    """
    table = _table_as_zero_based()
    rng = np.random.default_rng(seed)
    return [table_relabelled(table, rng.permutation(N_SSC)) for _ in range(n_tables)]


def table_relabelled(table: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Apply an SSC-alphabet permutation to a 0-based (64, 15) table."""
    return np.asarray(permutation, dtype=np.int64)[table]


def _expand(table: np.ndarray, n_slots: int) -> np.ndarray:
    """(64, 15) table -> (64, 15, n_slots) hypothesis indices."""
    slots = np.arange(n_slots)
    shifts = np.arange(SLOTS_PER_FRAME)
    spec_slot = (slots[None, :] + shifts[:, None]) % SLOTS_PER_FRAME
    return table[:, spec_slot]


# ---------------------------------------------------------------------------
# Signal -> per-slot, per-SSC magnitudes
# ---------------------------------------------------------------------------


def slot_ssc_magnitudes(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    slot_offset_samples: int,
    n_slots: int,
    slot_period_chips: int = CHIPS_PER_SLOT,
) -> np.ndarray:
    """(n_slots, 16) array of |correlation| against each SSC, slot by slot.

    `slot_offset_samples` is where Stage A's PSC peak train says the SCH
    starts inside `samples`; the SSC occupies the same 256 chips as the PSC
    (TS 25.211 §5.3.3.5), so the same offset serves for both.

    The CFO hypothesis rotates the 256-chip *reference*, not the signal --
    the identity Stage A relies on and proves
    (tools/wcdma_spike.py::correlate), and here it means one rotation of a
    512-sample block rather than one of the whole capture.

    `slot_period_chips` exists for the wrong-period sanity sweep. Nothing in
    the detection path passes anything but the spec value.
    """
    codes = ssc_samples(samples_per_chip)  # (16, 256*sps)
    window = SSC_LENGTH_CHIPS * samples_per_chip
    if cfo_hz:
        k = np.arange(window, dtype=np.float64)
        codes = codes * np.exp(2j * np.pi * cfo_hz * k / sample_rate_hz)[None, :]
    reference = np.conj(codes).astype(np.complex64)

    step = slot_period_chips * samples_per_chip
    starts = slot_offset_samples + step * np.arange(n_slots)
    if starts[-1] + window > samples.size:
        raise ValueError(
            f"{n_slots} slots at period {slot_period_chips} chips need "
            f"{starts[-1] + window} samples, capture window has {samples.size}"
        )

    # Mean removed for the reason Stage A removes it: a DC offset or a centre
    # spur leaks through any correlator whose reference does not sum to zero.
    block = np.stack([samples[s : s + window] for s in starts]).astype(np.complex64)
    block = block - block.mean(axis=1, keepdims=True)
    return np.abs(block @ reference.T)




def _mask_groups(scores: np.ndarray, exclude: frozenset[int]) -> np.ndarray:
    """Remove already-claimed code groups from a score landscape.

    Applied to the real table and to every surrogate table alike, so both
    sides of the specificity margin always search the same (64 - k) x 15
    space. Excluding a group from one side only would reintroduce, one cell
    down, exactly the asymmetry `surrogate_tables` exists to avoid.
    """
    if not exclude:
        return scores
    masked = scores.copy()
    masked[sorted(exclude), :] = -np.inf
    return masked


def _argmax2d(scores: np.ndarray) -> tuple[int, int, float]:
    flat = int(np.argmax(scores))
    g, phi = divmod(flat, SLOTS_PER_FRAME)
    return g, phi, float(scores[g, phi])


def analyse_magnitudes(
    magnitudes: np.ndarray,
    n_surrogates: int = N_SURROGATE_TABLES,
    seed: int = SURROGATE_SEED,
    exclude_groups: frozenset[int] = frozenset(),
) -> tuple[SschResult, np.ndarray]:
    """Pure function from an (n_slots, 16) magnitude array to a result.

    Returns the result with `best_wrong_period_score` left at 0.0 and the
    (64, 15) score array; `analyse` fills the sweep in.
    """
    normalised = normalise_slots(magnitudes)
    n_slots = normalised.shape[0]
    n_frames = n_slots // SLOTS_PER_FRAME

    real = hypothesis_indices(n_slots)
    scores = _mask_groups(score_hypotheses(normalised, real), exclude_groups)
    group, shift, best = _argmax2d(scores)

    other = scores.copy()
    other[group, :] = -np.inf
    second_group, second_shift, runner_up = _argmax2d(other)

    surrogate_bests = []
    surrogate_groups = []
    for table in surrogate_tables(n_surrogates, seed):
        s = _mask_groups(
            score_hypotheses(normalised, _expand(table, n_slots)), exclude_groups
        )
        g, _, v = _argmax2d(s)
        surrogate_bests.append(v)
        surrogate_groups.append(g)
    best_surrogate = float(max(surrogate_bests))
    best_surrogate_group = surrogate_groups[int(np.argmax(surrogate_bests))]

    # Per-frame agreement: each frame's own 15 slots vote independently. The
    # frame boundary is fixed for the whole capture, so a real detection has
    # every frame naming the same (group, shift) -- this is Stage A's
    # "consecutive slots carrying a peak" one level up.
    frames_agreeing = 0
    for f in range(n_frames):
        chunk = normalised[f * SLOTS_PER_FRAME : (f + 1) * SLOTS_PER_FRAME]
        s = _mask_groups(
            score_hypotheses(chunk, hypothesis_indices(chunk.shape[0])), exclude_groups
        )
        g, phi, _ = _argmax2d(s)
        # A frame starting at analysed slot f*15 sees the same shift as the
        # whole capture, because the window length is a whole number of
        # frames and 15 divides it.
        if g == group and phi == shift:
            frames_agreeing += 1

    half = (n_frames // 2) * SLOTS_PER_FRAME
    halves = []
    for chunk in (normalised[:half], normalised[half : 2 * half]):
        s = _mask_groups(
            score_hypotheses(chunk, hypothesis_indices(chunk.shape[0])), exclude_groups
        )
        g, phi, _ = _argmax2d(s)
        halves.append((g, phi))

    return (
        SschResult(
            n_slots=n_slots,
            n_frames=n_frames,
            code_group=group,
            frame_shift_slots=shift,
            frame_start_slot_index=(-shift) % SLOTS_PER_FRAME,
            best_score=best,
            runner_up_score=runner_up,
            group_margin_db=_db(best, runner_up),
            second_group=second_group,
            second_shift=second_shift,
            n_groups_above_surrogate=int(
                (scores.max(axis=1) > best_surrogate).sum()
            ),
            best_surrogate_score=best_surrogate,
            best_surrogate_group=best_surrogate_group,
            specificity_db=_db(best, best_surrogate),
            surrogate_score_spread_db=_db(max(surrogate_bests), min(surrogate_bests)),
            frames_agreeing=frames_agreeing,
            first_half_group=halves[0][0],
            first_half_shift=halves[0][1],
            second_half_group=halves[1][0],
            second_half_shift=halves[1][1],
            halves_agree=halves[0] == halves[1],
            best_wrong_period_score=0.0,
            wrong_period_margin_db=0.0,
            detected=False,
            reason="wrong-period sweep not run",
        ),
        scores,
    )


def _db(numerator: float, denominator: float) -> float:
    """20 log10 of a ratio of magnitudes. Matches Stage A's convention."""
    if denominator <= 0.0:
        return float("inf")
    return float(20.0 * np.log10(numerator / denominator))


# ---------------------------------------------------------------------------
# Gate B thresholds
# ---------------------------------------------------------------------------
#
#
# Specificity and wrong-period gates reject unsupported code groups.
GATE_SPECIFICITY_DB = 2.0
GATE_WRONG_PERIOD_MARGIN_DB = 2.0

# Per-frame agreement. Each frame's own 15 slots vote independently for a
# (group, shift); the frame boundary does not move within a capture, so a
# real detection has every frame naming the same pair. The synthetic control
# gave 20 of 20 at every SNR down to -16 dB and the null gave 0. Two thirds
# leaves room for deep fades without admitting anything close to noise.
GATE_FRAME_AGREEMENT_FRACTION = 2.0 / 3.0


def apply_gate(result: SschResult) -> SschResult:
    """Return `result` with `detected` and `reason` filled in.

"""
    reasons: list[str] = []
    if result.specificity_db < GATE_SPECIFICITY_DB:
        reasons.append(
            f"specificity {result.specificity_db:+.2f} dB < {GATE_SPECIFICITY_DB} dB "
            f"-- the real table beats relabelled tables by too little"
        )
    if result.wrong_period_margin_db < GATE_WRONG_PERIOD_MARGIN_DB:
        reasons.append(
            f"wrong-period margin {result.wrong_period_margin_db:+.2f} dB < "
            f"{GATE_WRONG_PERIOD_MARGIN_DB} dB -- stepping the window at a wrong "
            f"period did not destroy the result"
        )
    needed = int(np.ceil(result.n_frames * GATE_FRAME_AGREEMENT_FRACTION))
    if result.frames_agreeing < needed:
        reasons.append(
            f"only {result.frames_agreeing}/{result.n_frames} frames agree "
            f"(need {needed})"
        )
    if not result.halves_agree:
        reasons.append(
            f"halves disagree: first ({result.first_half_group}, "
            f"{result.first_half_shift}) vs second ({result.second_half_group}, "
            f"{result.second_half_shift})"
        )
    return replace(
        result,
        detected=not reasons,
        reason=(
            f"code group {result.code_group}, frame shift "
            f"{result.frame_shift_slots} slots"
            if not reasons
            else "; ".join(reasons)
        ),
    )


def analyse(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    slot_offset_samples: int,
    n_slots: int,
    n_surrogates: int = N_SURROGATE_TABLES,
    seed: int = SURROGATE_SEED,
    exclude_groups: frozenset[int] = frozenset(),
) -> tuple[SschResult, np.ndarray, np.ndarray]:
    """

    Returns (gated result, the (n_slots, 16) magnitude matrix, the (64, 15)
    score array). The magnitude matrix is what gets committed as a fixture:
    it is ~20 KB, it is the whole input to `analyse_magnitudes`, and unlike
    raw IQ it can go in git (docs/ROADMAP.md M12 housekeeping).
    """
    magnitudes = slot_ssc_magnitudes(
        samples, samples_per_chip, sample_rate_hz, cfo_hz, slot_offset_samples, n_slots
    )
    result, scores = analyse_magnitudes(
        magnitudes, n_surrogates, seed, exclude_groups
    )

    # The wrong-period sanity sweep. 2560 chips is 1/15 of a 10 ms frame and
    # LTE has a 10 ms frame, so the fold period alone proves nothing
    # (docs/WCDMA_DECODER.md §2.2-2.3). Stepping the SSC extraction window at
    # a wrong period breaks the alignment between the window and the SCH
    # burst, and must take the score with it.
    wrong_best = 0.0
    for period in WRONG_PERIOD_CHIPS:
        window = SSC_LENGTH_CHIPS * samples_per_chip
        usable = (samples.size - slot_offset_samples - window) // (
            period * samples_per_chip
        ) + 1
        n = min(n_slots, (usable // SLOTS_PER_FRAME) * SLOTS_PER_FRAME)
        if n < 2 * SLOTS_PER_FRAME:
            continue
        m = slot_ssc_magnitudes(
            samples,
            samples_per_chip,
            sample_rate_hz,
            cfo_hz,
            slot_offset_samples,
            n,
            slot_period_chips=period,
        )
        r, _ = analyse_magnitudes(m, n_surrogates, seed, exclude_groups)
        wrong_best = max(wrong_best, r.best_score)

    result = replace(
        result,
        best_wrong_period_score=wrong_best,
        wrong_period_margin_db=_db(result.best_score, wrong_best),
    )
    return apply_gate(result), magnitudes, scores

MAX_CELLS = 4
"""Ceiling on the greedy extraction. Not a spec value and not a claim about
how many cells a carrier can have -- just a bound so a noisy capture cannot
spend an unbounded amount of time failing to find a fifth cell. The search
stops at the first candidate that fails the gate in any case."""


def detect_cells(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    slot_offset_samples: int,
    n_slots: int,
    max_cells: int = MAX_CELLS,
    n_surrogates: int = N_SURROGATE_TABLES,
    seed: int = SURROGATE_SEED,
) -> tuple[list[SschResult], SschResult, np.ndarray]:
    """Greedily extract every code group on this carrier that clears the gate.

    Returns (accepted cells in the order found, the first rejected candidate,
    the magnitude matrix). The rejected candidate is returned rather than
    discarded because it is the evidence that the search stopped for a
    reason, and on a negative control it is the whole result.
    """
    accepted: list[SschResult] = []
    excluded: set[int] = set()
    magnitudes = np.empty((0, N_SSC))
    rejected: SschResult | None = None
    for _ in range(max_cells):
        result, magnitudes, _ = analyse(
            samples,
            samples_per_chip,
            sample_rate_hz,
            cfo_hz,
            slot_offset_samples,
            n_slots,
            n_surrogates,
            seed,
            frozenset(excluded),
        )
        if not result.detected:
            rejected = result
            break
        accepted.append(result)
        excluded.add(result.code_group)
    else:
        rejected = None
    assert rejected is not None or len(accepted) == max_cells
    return accepted, rejected, magnitudes

N_ARRIVALS_PROBED = 3


def psc_arrivals(
    slot_profile: np.ndarray,
    samples_per_chip: int,
    max_arrivals: int = N_ARRIVALS_PROBED,
) -> list[int]:
    """Sample offsets of the strongest PSC arrivals in a folded slot profile.

    Picked greedily, strongest first, with a minimum separation of one PSC
    length. That separation is not a tuning knob: the PSC's aperiodic
    autocorrelation is non-zero only within +/-255 chips of an arrival, so
    two maxima closer than 256 chips are one arrival's sidelobe skirt rather
    than two arrivals -- the same reasoning, and the same constant, that
    `tools/wcdma_spike.py::measure_peak_spacing` already uses.
    """
    order = np.argsort(slot_profile)[::-1]
    min_sep = SSC_LENGTH_CHIPS * samples_per_chip
    accepted: list[int] = []
    for pos in order.tolist():
        if all(abs(pos - a) >= min_sep for a in accepted):
            accepted.append(int(pos))
        if len(accepted) >= max_arrivals:
            break
    return accepted
