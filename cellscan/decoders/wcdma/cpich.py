# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12 Stage C: the primary scrambling code, confirmed on CPICH.

Stage B read the secondary SCH and returned a **scrambling code group**, one
of 64, which narrows the primary scrambling code to 8 candidates out of 512
(TS 25.213 §5.2.2). This module chooses among them, and is the first thing in
`cellscan` that produces a number identifying *this cell* rather than a
property shared by every UMTS cell on earth.

The method, and why each piece is what it is:

**Descramble, then despread on Cch,256,0.** TS 25.213 §5.2.1: "The
channelisation code for the Primary CPICH is fixed to Cch,256,0", and Figure
4's code tree -- read from the source document rather than recalled -- makes
Cch,256,0 the all-ones code, so despreading is a plain sum over each 256-chip
symbol. TS 25.211 §5.3.3.1: the CPICH "carries a pre-defined bit sequence",
and Figure 14, also read from the document, gives that sequence for Antenna 1
as **all zeros** -- a constant symbol -- and says "In case of no transmit
diversity, the bit sequence of Antenna 1 in figure 14 is used".

**Why the metric is nevertheless non-coherent across symbols.** A constant
pilot symbol invites accumulating the despread symbols coherently, which
would buy another 10 log10(N) dB. Two things forbid it, and both are the same
hazards Stage B had to handle:

- TS 25.211 §5.3.3.1: "In case transmit diversity is used on P-CCPCH and SCH,
  the CPICH shall be transmitted from both antennas using the same
  channelization and scrambling code. In this case, the pre-defined bit
  sequence of the CPICH is different for Antenna 1 and Antenna 2". Figure
  14's Antenna 2 pattern is *not* constant, so what arrives is a constant
  term plus a patterned term through a second channel, and transmit
  diversity cannot be known in advance.
- Coherent accumulation over a frame is 150 times as long as the 66.67 us
  span Stage A's CFO tolerance was characterised on, so a residual offset
  harmless to Stages A and B would collapse it.

So each 256-chip symbol is despread coherently -- the same 66.67 us span as
Stage A's PSC correlation, no more -- and the **symbol powers** are averaged.
Nothing here ever adds two symbols' complex values together.

**The first symbol of every slot is excluded.** TS 25.211 Figure 15: "The
Primary CCPCH is not transmitted during the first 256 chips of each slot.
Instead, Primary SCH and Secondary SCH are transmitted during this period."
The CPICH *is* transmitted throughout, but the SCH is not scrambled
(§5.1.5, it is added after scrambling) and is far stronger, so for exactly
one symbol in ten it lands on top of the CPICH as an interferer that no
descrambling removes. 2560/256 = 10, so the SCH period is exactly the first
symbol of each slot and dropping it is exact rather than approximate.

"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, replace

from functools import lru_cache

import numpy as np

from cellscan.decoders.wcdma.scrambling import (
    codes_in_group,
    group_of_code,
    primary_scrambling_code,
)
from cellscan.model.wcdma_constants import (
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    CPICH_SPREADING_FACTOR,
    CPICH_SYMBOLS_PER_SLOT,
    N_PRIMARY_SCRAMBLING_CODES,
    SCH_SYMBOL_INDEX_IN_SLOT,
    SLOTS_PER_FRAME,
)

SWEEP_FRAMES = 8

# Frame offsets, in chips, for the wrong-alignment control. The scrambling
# code is applied aligned to the P-CCPCH frame boundary (TS 25.213 §5.1.4),
# so a capture analysed at the wrong frame phase must lose the cell
# completely -- a Gold code correlated against itself at any non-zero shift
# is another Gold code. These are deliberately not multiples of 256: an
# offset that kept symbol alignment would be a weaker control.
WRONG_ALIGNMENT_OFFSETS_CHIPS = (37, 1_000, 9_631, 20_000)


@dataclass(frozen=True)
class CpichCell:
    """One cell found on this carrier at this frame boundary."""

    primary_scrambling_code: int
    """0..511. This is the index i of TS 25.213 §5.2.2's n = 16*i, which is
    what operators, drive-test tools and `docs/ROADMAP.md` M12's `pci` field
    all mean by "the scrambling code"."""
    code_group: int
    """`primary_scrambling_code // 8` -- what Stage B should independently
    have said, from a different channel and a different code family."""
    margin_db: float
    """10 log10(this code's CPICH power / the 512-code median)."""
    power: float


@dataclass(frozen=True)
class CpichResult:
    """Everything Gate C is judged on, plus the diagnostics that show why.

"""

    n_frames: int
    n_symbols: int
    """CPICH symbols averaged, after dropping the SCH symbol of each slot."""
    sample_phase: int
    """Which of the `samples_per_chip` sub-chip phases was used. Chosen once
    per capture on total CPICH energy and applied identically to all 512
    codes, so it cannot favour one hypothesis over another."""

    cells: tuple[CpichCell, ...]
    """Every primary scrambling code clearing the gate, strongest first."""

    median_power: float
    """Median CPICH power over all 512 codes: the noise floor, and the null
    this stage gets for free."""
    best_margin_db: float
    first_rejected_code: int
    first_rejected_margin_db: float
    """The strongest code that did *not* clear the gate -- the evidence that
    the search stopped for a reason rather than running out of codes."""

    best_wrong_alignment_margin_db: float

    stage_b_groups: tuple[int, ...]
    """The code groups Stage B read off the secondary SCH at this frame
    boundary, if any were supplied."""
    groups_found: tuple[int, ...]
    """The code groups of the gated cells."""
    stage_b_groups_confirmed: bool | None
    """Whether every Stage B group at this boundary has a gated Stage C cell.
    Independent confirmation: the two stages share no sequence family, no
    physical channel and no code construction, so agreement by chance is
    8/512 per cell."""
    groups_beyond_stage_b: tuple[int, ...]
    """Groups Stage C gated that Stage B did not report. Not a failure --
    CPICH is continuous and gets the full 256-fold processing gain over a
    whole frame, where the secondary SCH offers 15 symbols per frame, so
    Stage C being the more sensitive of the two is expected."""

    detected: bool
    reason: str


# ---------------------------------------------------------------------------
# Signal preparation
# ---------------------------------------------------------------------------


def to_chips(
    samples: np.ndarray,
    samples_per_chip: int,
    frame_start_sample: int,
    n_frames: int,
    sample_phase: int = 0,
) -> np.ndarray:
    """Chip-rate sequence of `n_frames` frames, starting at the frame boundary.

"""
    if not 0 <= sample_phase < samples_per_chip:
        raise ValueError(
            f"sample_phase must be 0..{samples_per_chip - 1}, got {sample_phase}"
        )
    n_chips = n_frames * CHIPS_PER_FRAME
    start = frame_start_sample + sample_phase
    needed = n_chips * samples_per_chip
    if start < 0 or start + needed > samples.size:
        raise ValueError(
            f"{n_frames} frames from sample {start} need {needed} samples, "
            f"capture window has {samples.size - start} available"
        )
    block = samples[start : start + needed].astype(np.complex64)
    return block.reshape(n_chips, samples_per_chip).sum(axis=1)


@lru_cache(maxsize=None)
def _usable_symbol_mask_cached(n_frames: int) -> np.ndarray:
    per_frame = SLOTS_PER_FRAME * CPICH_SYMBOLS_PER_SLOT
    mask = np.ones(per_frame, dtype=bool)
    mask[SCH_SYMBOL_INDEX_IN_SLOT::CPICH_SYMBOLS_PER_SLOT] = False
    out = np.tile(mask, n_frames)
    out.setflags(write=False)
    return out


def usable_symbol_mask(n_frames: int) -> np.ndarray:
    """Boolean mask over symbols, dropping the SCH symbol of every slot.

"""
    return _usable_symbol_mask_cached(n_frames).copy()


def cpich_power(chips: np.ndarray, code_index: int, n_frames: int) -> float:
    """Mean CPICH symbol power for one primary scrambling code.

    Descramble by conj(Sdl,n)/2 -- the /2 because every scrambling chip is
    (+/-1) + j(+/-1) and so has squared magnitude 2 -- then despread by
    summing each 256-chip symbol, which is what Cch,256,0 being the all-ones
    code amounts to. Symbol powers, never symbol values, are averaged.
    """
    code = primary_scrambling_code(code_index)
    # `np.tile(code, n_frames)` used to materialise an n_frames x 38 400 copy
    # of the code on every one of the 85 008 calls a detection run makes
    # (M17 task 4). Broadcasting the single frame against a (n_frames, 38400)
    # view of the chips is the same elementwise product -- the code repeats
    # every radio frame by construction, TS 25.213 §5.2.2 -- with no copy,
    # and the subsequent reshape sees an identical C-order buffer, so the
    # symbol sums and the returned power are bit-identical.
    frames = chips.reshape(n_frames, -1)
    descrambled = frames * (np.conj(code) / 2.0)
    symbols = descrambled.reshape(-1, CPICH_SPREADING_FACTOR).sum(axis=1)
    usable = symbols[_usable_symbol_mask_cached(n_frames)]
    return float(np.mean(np.abs(usable) ** 2))


def cpich_powers(
    chips: np.ndarray, n_frames: int, code_indices: list[int] | None = None
) -> np.ndarray:
    """Mean CPICH symbol power for each candidate code, in the given order."""
    indices = (
        list(range(N_PRIMARY_SCRAMBLING_CODES))
        if code_indices is None
        else code_indices
    )
    return np.array([cpich_power(chips, i, n_frames) for i in indices])


# ---------------------------------------------------------------------------
# Gate C
# ---------------------------------------------------------------------------
#
# The threshold below was fixed from the null before any live carrier was
# scored, the same order Stage B used. The null here needs no construction:
# a carrier carries at most a handful of cells, so ~500 of the 512 codes are
# genuine wrong answers of exactly the right kind, and the statistic is the
# winner over their median.
#

GATE_MARGIN_DB = 6.0

# A cell must also survive the frame boundary being deliberately wrong being
# *worse* than it by this much -- i.e. the winner at the true alignment must
# beat the best winner at four wrong alignments. The scrambling code is
# applied aligned to the P-CCPCH frame boundary (TS 25.213 §5.1.4), so this
# is testing that the frame boundary Stage B returned is load-bearing rather
# than incidental.
GATE_WRONG_ALIGNMENT_MARGIN_DB = 4.0


def _db(numerator: float, denominator: float) -> float:
    """10 log10 of a power ratio. Stages A and B used 20 log10 because their
    statistics were magnitudes; this one is a power, so the factor is 10."""
    if denominator <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(numerator / denominator))


def derotate(samples: np.ndarray, sample_rate_hz: float, cfo_hz: float) -> np.ndarray:
    """

    Stages A and B rotate the *reference* rather than the signal, because
    theirs is 512 samples against 1.5 million. Here the reference is a whole
    38400-chip frame and there are 512 of them, so rotating the signal once
    is the cheap direction. The two are identical up to a per-sample phase
    ramp that every downstream operation takes the magnitude of.
    """
    if not cfo_hz:
        return samples
    k = np.arange(samples.size, dtype=np.float64)
    return (samples * np.exp(-2j * np.pi * cfo_hz * k / sample_rate_hz)).astype(
        np.complex64
    )


class _CallScope:
    """Per-call reuse for one `WcdmaPlugin._find_cells` (M34, D79).

    Within one call the same samples are de-rotated by the same CFO for every
    `analyse` and every phase of every `search_frame_phase`, and the winning
    phase of a phase search is the very `analyse` the final loop then repeats
    at that boundary. The scope holds the one de-rotation and the winners'
    results so each is computed once. It is created by `call_scope`, found
    through a context variable (so functions a test or tool has swapped out
    are unaffected), keyed on the identity of the samples, the sample rate
    and the CFO (a call that differs in any of them gets no reuse), and
    emptied -- every reference dropped -- when the `with` block exits.
    Nothing is kept for the process lifetime, and nothing is shared between
    calls: that is the D50 lesson.
    """

    def __init__(self, samples: np.ndarray, sample_rate_hz: float, cfo_hz: float) -> None:
        self.samples: np.ndarray | None = samples
        self.sample_rate_hz = sample_rate_hz
        self.cfo_hz = cfo_hz
        self._derotated: np.ndarray | None = None
        self.winners: dict[tuple, tuple] = {}

    def matches(self, samples: np.ndarray, sample_rate_hz: float, cfo_hz: float) -> bool:
        return (
            self.samples is samples
            and self.sample_rate_hz == sample_rate_hz
            and self.cfo_hz == cfo_hz
        )

    def derotated(self) -> np.ndarray:
        if self._derotated is None:
            assert self.samples is not None
            self._derotated = derotate(self.samples, self.sample_rate_hz, self.cfo_hz)
        return self._derotated

    def close(self) -> None:
        self.samples = None
        self._derotated = None
        self.winners.clear()


_SCOPE: contextvars.ContextVar[_CallScope | None] = contextvars.ContextVar(
    "wcdma_cpich_call_scope", default=None
)


@contextlib.contextmanager
def call_scope(samples: np.ndarray, sample_rate_hz: float, cfo_hz: float):
    """Reuse de-rotation and phase-search winners inside this block only.

    Results are bit-identical to running without it. Inside the block
    `search_frame_phase` also runs the wrong-alignment control for the
    winning phase only (see its docstring); outside it, or with
    ``control_every_phase`` left at its default, nothing changes.
    """
    scope = _CallScope(samples, sample_rate_hz, cfo_hz)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)
        scope.close()


def _active_scope(samples: np.ndarray, sample_rate_hz: float, cfo_hz: float) -> _CallScope | None:
    scope = _SCOPE.get()
    if scope is not None and scope.matches(samples, sample_rate_hz, cfo_hz):
        return scope
    return None


class _Sweep:
    """The wrong-alignment-independent half of `analyse`: sub-chip alignment,
    the 512-code power sweep and everything derived from it. Internal; the
    two halves exist so `search_frame_phase` can rank phases without paying
    for a control it never reads (M34, docs/ARCHITECTURE.md D79)."""

    __slots__ = (
        "best_phase", "powers", "median", "order", "margins", "cells",
        "rejected", "best_margin",
    )

    def __init__(self, best_phase, powers, median, order, margins, cells, rejected, best_margin):
        self.best_phase = best_phase
        self.powers = powers
        self.median = median
        self.order = order
        self.margins = margins
        self.cells = cells
        self.rejected = rejected
        self.best_margin = best_margin


def _sweep(
    samples: np.ndarray,
    samples_per_chip: int,
    frame_start_sample: int,
    stage_b_code_groups: tuple[int, ...],
    sweep_frames: int,
) -> _Sweep:
    """`analyse` up to and including the 512-code sweep. `samples` is already
    de-rotated. Same statements, same order, as `analyse` always ran them."""
    # Sub-chip alignment, chosen once on total CPICH energy over the codes
    # Stage B allows when it named a group, or over a fixed spread of codes
    # when it did not. Applied identically to all 512 afterwards, so it
    # cannot favour one hypothesis over another.
    probe_codes: list[int] = []
    for group in stage_b_code_groups:
        probe_codes.extend(codes_in_group(group))
    if not probe_codes:
        probe_codes = list(range(0, N_PRIMARY_SCRAMBLING_CODES, 64))

    best_phase, best_phase_power = 0, -np.inf
    for phase in range(samples_per_chip):
        chips = to_chips(
            samples, samples_per_chip, frame_start_sample, sweep_frames, phase
        )
        power = float(cpich_powers(chips, sweep_frames, probe_codes).max())
        if power > best_phase_power:
            best_phase, best_phase_power = phase, power

    chips = to_chips(
        samples, samples_per_chip, frame_start_sample, sweep_frames, best_phase
    )
    powers = cpich_powers(chips, sweep_frames)

    median = float(np.median(powers))
    order = [int(i) for i in np.argsort(powers)[::-1]]
    margins = {i: _db(float(powers[i]), median) for i in order}

    cells = tuple(
        CpichCell(
            primary_scrambling_code=i,
            code_group=group_of_code(i),
            margin_db=margins[i],
            power=float(powers[i]),
        )
        for i in order
        if margins[i] >= GATE_MARGIN_DB
    )
    rejected = next(i for i in order if margins[i] < GATE_MARGIN_DB)
    best_margin = cells[0].margin_db if cells else margins[order[0]]
    return _Sweep(best_phase, powers, median, order, margins, cells, rejected, best_margin)


def _wrong_alignment_best_db(
    samples: np.ndarray,
    samples_per_chip: int,
    frame_start_sample: int,
    sweep_frames: int,
    best_phase: int,
) -> float:
    """Wrong-alignment control: the same sweep with the frame boundary moved.
    A Gold code correlated against itself at any non-zero shift is another
    Gold code, so a cell found at the wrong frame phase would mean the
    frame boundary was not doing any work. `samples` is already de-rotated."""
    wrong_best = -np.inf
    for offset in WRONG_ALIGNMENT_OFFSETS_CHIPS:
        shifted = frame_start_sample + offset * samples_per_chip
        try:
            wrong_chips = to_chips(
                samples, samples_per_chip, shifted, sweep_frames, best_phase
            )
        except ValueError:
            continue
        wrong_powers = cpich_powers(wrong_chips, sweep_frames)
        wrong_best = max(
            wrong_best,
            _db(float(wrong_powers.max()), float(np.median(wrong_powers))),
        )
    return float(wrong_best)


def _finish(
    sw: _Sweep,
    wrong_best: float,
    stage_b_code_groups: tuple[int, ...],
    sweep_frames: int,
) -> tuple[CpichResult, np.ndarray]:
    """The verdict half of `analyse`: gates, reasons and the `CpichResult`."""
    cells, order, margins = sw.cells, sw.order, sw.margins
    groups_found = tuple(sorted({c.code_group for c in cells}))
    confirmed = (
        None
        if not stage_b_code_groups
        else set(stage_b_code_groups) <= set(groups_found)
    )
    beyond = tuple(sorted(set(groups_found) - set(stage_b_code_groups)))
    best_margin = sw.best_margin

    reasons: list[str] = []
    if not cells:
        reasons.append(
            f"no code clears {GATE_MARGIN_DB} dB over the 512-code median; "
            f"best is code {order[0]} at {margins[order[0]]:.2f} dB"
        )
    if best_margin - wrong_best < GATE_WRONG_ALIGNMENT_MARGIN_DB:
        reasons.append(
            f"a deliberately wrong frame alignment scores {wrong_best:.2f} dB, "
            f"within {GATE_WRONG_ALIGNMENT_MARGIN_DB} dB of the "
            f"{best_margin:.2f} dB claimed -- the frame boundary is not "
            f"load-bearing"
        )
    if confirmed is False:
        missing = sorted(set(stage_b_code_groups) - set(groups_found))
        reasons.append(
            f"Stage B read code group(s) {missing} off the secondary SCH at "
            f"this frame boundary and no scrambling code in them clears the gate"
        )

    result = CpichResult(
        n_frames=sweep_frames,
        n_symbols=int(usable_symbol_mask(sweep_frames).sum()),
        sample_phase=sw.best_phase,
        cells=cells,
        median_power=sw.median,
        best_margin_db=best_margin,
        first_rejected_code=sw.rejected,
        first_rejected_margin_db=margins[sw.rejected],
        best_wrong_alignment_margin_db=float(wrong_best),
        stage_b_groups=tuple(stage_b_code_groups),
        groups_found=groups_found,
        stage_b_groups_confirmed=confirmed,
        groups_beyond_stage_b=beyond,
        detected=not reasons,
        reason=(
            "primary scrambling code(s) "
            + ", ".join(str(c.primary_scrambling_code) for c in cells)
            if not reasons
            else "; ".join(reasons)
        ),
    )
    return result, sw.powers


def analyse(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    frame_start_sample: int,
    n_frames: int,
    stage_b_code_groups: tuple[int, ...] = (),
    sweep_frames: int = SWEEP_FRAMES,
) -> tuple[CpichResult, np.ndarray]:
    """Find every primary scrambling code on CPICH at this frame boundary.

    Returns (result, the 512 CPICH powers). The search is over **all 512
    primary scrambling codes**, not over the 8 that a `stage_b_code_groups`
    entry allows. Stage B's 8 would be enough to get an answer and would be
    64 times cheaper; running all 512 buys something worth far more than the
    time, which is an independent check on Stage B. The two stages share no
    sequence family, no physical channel and no code construction, so a
    Stage C cell landing in a Stage B group is a 1-in-64 coincidence if
    either is wrong.

    Inside a `call_scope` over these same samples, CFO and rate, the
    de-rotation is taken from the scope, and a phase-search winner at this
    exact boundary is returned as is -- the same computation, not a different
    one (docs/ARCHITECTURE.md D79).
    """
    scope = _active_scope(samples, sample_rate_hz, cfo_hz)
    if scope is not None:
        hit = scope.winners.get((frame_start_sample, tuple(stage_b_code_groups), sweep_frames))
        if hit is not None:
            return hit
        derotated = scope.derotated()
    else:
        derotated = derotate(samples, sample_rate_hz, cfo_hz)
    sw = _sweep(
        derotated, samples_per_chip, frame_start_sample,
        stage_b_code_groups, sweep_frames,
    )
    wrong_best = _wrong_alignment_best_db(
        derotated, samples_per_chip, frame_start_sample, sweep_frames, sw.best_phase
    )
    return _finish(sw, wrong_best, stage_b_code_groups, sweep_frames)


def confirm(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    frame_start_sample: int,
    n_frames: int,
    code_index: int,
    sample_phase: int,
) -> tuple[float, float]:
    """(margin over the 512-code median, best power) for one code over
    `n_frames`, used to re-measure a sweep winner on the full window."""
    samples = derotate(samples, sample_rate_hz, cfo_hz)
    chips = to_chips(
        samples, samples_per_chip, frame_start_sample, n_frames, sample_phase
    )
    powers = cpich_powers(chips, n_frames)
    return _db(float(powers[code_index]), float(np.median(powers))), float(
        powers[code_index]
    )

def search_frame_phase(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    slot_offset_sample: int,
    n_frames: int,
    sweep_frames: int = SWEEP_FRAMES,
    *,
    control_every_phase: bool = True,
) -> tuple[int, CpichResult, np.ndarray]:
    """Recover the frame boundary from CPICH alone, over all 15 slot phases.

    `slot_offset_sample` is a PSC arrival from Stage A, which fixes the
    boundary to within one slot. Returns (winning phase in slots, its result,
    its 512 powers). The phase is reported so the caller can check it against
    Stage B where Stage B had an answer.

    The phases are ranked on `best_margin_db` alone, which does not depend on
    the wrong-alignment control. ``control_every_phase=True`` (the default,
    and what every caller before M34 got) runs that control for all 15
    phases; ``False`` runs it for the winning phase only, and so does any call
    made inside a `call_scope` over these samples. The returned result is
    identical either way -- the winner's control is the same computation -- so
    this saves 14 controls and changes no answer (docs/ARCHITECTURE.md D79).
    Inside a `call_scope` the winner is also recorded so the `analyse` that
    would repeat it at that boundary is not run again.
    """
    scope = _active_scope(samples, sample_rate_hz, cfo_hz)
    if control_every_phase and scope is None:
        best: tuple[float, int, CpichResult, np.ndarray] | None = None
        for phase in range(SLOTS_PER_FRAME):
            frame_start = slot_offset_sample + phase * CHIPS_PER_SLOT * samples_per_chip
            try:
                result, powers = analyse(
                    samples, samples_per_chip, sample_rate_hz, cfo_hz,
                    frame_start, n_frames, (), sweep_frames,
                )
            except ValueError:
                continue
            if best is None or result.best_margin_db > best[0]:
                best = (result.best_margin_db, phase, result, powers)
        if best is None:
            raise ValueError(
                f"no frame phase from slot offset {slot_offset_sample} leaves "
                f"{sweep_frames} frames inside the capture window"
            )
        return best[1], best[2], best[3]

    derotated = (
        scope.derotated() if scope is not None
        else derotate(samples, sample_rate_hz, cfo_hz)
    )
    winner: tuple[float, int, int, _Sweep] | None = None
    for phase in range(SLOTS_PER_FRAME):
        frame_start = slot_offset_sample + phase * CHIPS_PER_SLOT * samples_per_chip
        try:
            sw = _sweep(derotated, samples_per_chip, frame_start, (), sweep_frames)
        except ValueError:
            continue
        if winner is None or sw.best_margin > winner[0]:
            winner = (sw.best_margin, phase, frame_start, sw)
    if winner is None:
        raise ValueError(
            f"no frame phase from slot offset {slot_offset_sample} leaves "
            f"{sweep_frames} frames inside the capture window"
        )
    _margin, phase, frame_start, sw = winner
    wrong_best = _wrong_alignment_best_db(
        derotated, samples_per_chip, frame_start, sweep_frames, sw.best_phase
    )
    result, powers = _finish(sw, wrong_best, (), sweep_frames)
    if scope is not None:
        scope.winners[(frame_start, (), sweep_frames)] = (result, powers)
    return phase, result, powers
