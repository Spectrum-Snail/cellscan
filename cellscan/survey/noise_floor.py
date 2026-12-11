# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 Stage A — per-tile noise floor estimation for the survey PSDs.

Two estimators, both deliberately robust to *contiguous occupancy*, because
that is the property of cellular downlink that breaks the textbook answer.

docs/ROADMAP.md M15 design decision 1 is settled and is not re-argued here:
**cell-averaging CFAR is rejected for this application.** CA-CFAR estimates
the floor from training cells either side of the cell under test and assumes
those cells contain noise only. Band 1 and DCS-1800 are close to contiguously
occupied at this location, so a CA-CFAR training window centred on one carrier
sits on its neighbours, the estimated floor rises to the neighbours' level,
the threshold inflates with it, and the strongest carrier in a block masks the
rest. There is no CA-CFAR in this module and there must not be one.

What is here instead:

``percentile_floor``
    One scalar floor per tile: the q-th percentile of the tile's PSD bins,
    q in 10-20. Survives any occupancy up to (100 - q) % of the tile. Blind
    to passband tilt, because it is one number for 49.2 MHz.

``os_cfar_floor``
    Order-statistic CFAR with a **low** order statistic: per bin, the k-th
    smallest of a training window that excludes a guard band around the cell
    under test. Survives any occupancy up to (1 - k/M) of the *window*, and
    tracks passband tilt because it is local. Costs a sort per bin.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Design point
# ---------------------------------------------------------------------------
#
# The per-bin false-alarm probability the threshold is *designed* for. One
# false bin in ten thousand: ~3.3 per 32768-bin tile, ~92 across a 28-tile
# sweep. Chosen so that a sweep's worth of false alarms is a number a human
# can read, not a number that vanishes.
DESIGN_PFA = 1e-4

# Percentile estimator default. docs/ROADMAP.md M15 design decision 1 names
# the 10th-20th percentile band; 15 is its midpoint. A tile is occupied up to
# ~85 % before this biases high, which no tile in the Stage 0 sweep approaches.
DEFAULT_PERCENTILE = 15.0

# OS-CFAR defaults, in bins. At the survey's 1875.0 Hz resolution:
#   guard  = 1600 bins = 3.00 MHz either side of the cell under test, so a
#            carrier up to 6 MHz wide (GSM, WCDMA, LTE/NR to 5 MHz) never has
#            its own energy inside its own training window;
#   train  = 4000 bins = 7.50 MHz either side beyond the guard, so the window
#            spans 21 MHz and is long enough for a low order statistic to
#            find genuine floor even next to a wide carrier;
#   rank   = the 0.10 quantile of the training set. Survives 90 % occupancy
#            of the window.
DEFAULT_GUARD_BINS = 1600
DEFAULT_TRAIN_BINS = 4000
DEFAULT_RANK_FRACTION = 0.10

# Rows of the sliding-window matrix to sort at a time. See `os_cfar_floor`.
_OS_CFAR_ROW_CHUNK = 1024


@dataclass(frozen=True)
class NoiseFloor:
    """A tile's estimated noise floor, in the PSD's own uncalibrated dBFS.

    ``floor_dbfs`` is either a scalar broadcastable over the tile
    (``percentile``) or one value per bin (``os_cfar``). Callers add a margin
    in dB to it; they never compare it against an absolute level.
    """

    method: str
    floor_dbfs: np.ndarray          # scalar-shaped () or (n_bins,)
    n_bins: int
    n_bins_excluded: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_per_bin(self) -> bool:
        return np.ndim(self.floor_dbfs) > 0

    def as_array(self, n_bins: int | None = None) -> np.ndarray:
        """The floor broadcast to one value per bin."""
        n = self.n_bins if n_bins is None else n_bins
        return np.broadcast_to(np.asarray(self.floor_dbfs, dtype=np.float64), (n,))

    @property
    def median_dbfs(self) -> float:
        return float(np.median(np.asarray(self.floor_dbfs, dtype=np.float64)))


# ---------------------------------------------------------------------------
# Estimator 1 — low percentile over the whole tile
# ---------------------------------------------------------------------------


def percentile_floor(
    psd_dbfs: np.ndarray,
    *,
    percentile: float = DEFAULT_PERCENTILE,
    exclude: np.ndarray | None = None,
) -> NoiseFloor:
    """The q-th percentile of a tile's PSD bins, as one scalar floor.

    ``exclude`` is a boolean mask of bins to leave out of the estimate --
    instrument artefacts, chiefly the DC/LO bin at tile centre (see
    ``cellscan.survey.occupancy.artefact_mask``). Excluded bins still get a
    threshold; they simply do not vote on where the floor is.

    Pure function of the array. Percentile is taken in dB rather than in
    linear power on purpose: with ~1874 Welch averages a noise bin's spread is
    ~0.1 dB, so the two agree to well under the resolution of any decision
    made from them, and the dB percentile is the one that is robust to a
    single enormous carrier.
    """
    psd = np.asarray(psd_dbfs, dtype=np.float64)
    if psd.ndim != 1:
        raise ValueError("psd_dbfs must be one-dimensional")
    if not 0.0 < percentile < 100.0:
        raise ValueError(f"percentile {percentile} is not in (0, 100)")

    kept = psd if exclude is None else psd[~np.asarray(exclude, dtype=bool)]
    if kept.size == 0:
        raise ValueError("every bin was excluded; no floor can be estimated")

    floor = float(np.percentile(kept, percentile))
    return NoiseFloor(
        method="percentile",
        floor_dbfs=np.asarray(floor),
        n_bins=psd.size,
        n_bins_excluded=psd.size - kept.size,
        params={"percentile": percentile},
    )


# ---------------------------------------------------------------------------
# Estimator 2 — OS-CFAR with a low order statistic
# ---------------------------------------------------------------------------


def os_cfar_floor(
    psd_dbfs: np.ndarray,
    *,
    guard_bins: int = DEFAULT_GUARD_BINS,
    train_bins: int = DEFAULT_TRAIN_BINS,
    rank_fraction: float = DEFAULT_RANK_FRACTION,
    exclude: np.ndarray | None = None,
) -> NoiseFloor:
    """Per-bin floor: the k-th smallest of a guarded two-sided training window.

    For bin *i* the training set is
    ``[i - guard - train, i - guard) U (i + guard, i + guard + train]`` and
    the floor is its ``rank_fraction`` quantile by *order*, i.e. the k-th
    smallest with ``k = max(1, round(rank_fraction * 2 * train_bins)) - 1``.

    A **low** k is the whole point (docs/ROADMAP.md M15 design decision 1).
    The classical OS-CFAR choice of k ~ 0.75 M is tuned for sparse targets in
    noise and fails the same way CA-CFAR does when the window is mostly
    occupied; k = 0.10 M reads the floor correctly as long as at least 10 % of
    the window is unoccupied.

    Edges are handled by reflection, so the first and last ``guard + train``
    bins get a floor from the spectrum folded back on itself rather than a
    truncated window.
    """
    psd = np.asarray(psd_dbfs, dtype=np.float64)
    if psd.ndim != 1:
        raise ValueError("psd_dbfs must be one-dimensional")
    if guard_bins < 0 or train_bins < 1:
        raise ValueError("guard_bins must be >= 0 and train_bins >= 1")
    if not 0.0 < rank_fraction <= 1.0:
        raise ValueError(f"rank_fraction {rank_fraction} is not in (0, 1]")
    half = guard_bins + train_bins
    if psd.size < 2 * half + 1:
        raise ValueError(
            f"{psd.size} bins is too short for a {2 * half + 1}-bin window"
        )

    n_excluded = 0
    if exclude is not None:
        exclude = np.asarray(exclude, dtype=bool)
        if exclude.shape != psd.shape:
            raise ValueError("exclude must be the same shape as psd_dbfs")
        if exclude.all():
            raise ValueError("every bin was excluded; no floor can be estimated")
        n_excluded = int(np.count_nonzero(exclude))
        psd = np.where(exclude, np.inf, psd)

    padded = np.pad(psd, half, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    # Columns [train_bins, train_bins + 2*guard_bins] inclusive are the guard
    # band and the cell under test; everything either side of them is training.
    n_training = 2 * train_bins
    k = max(1, int(round(rank_fraction * n_training))) - 1

    # `sliding_window_view` is a view, but the concatenate that drops the guard
    # band is not: at 32768 bins and an 8000-column training set that is 2 GB
    # in one allocation. Chunk it, so peak memory is
    # `_OS_CFAR_ROW_CHUNK * n_training * 8` bytes (~66 MB at the defaults)
    # whatever the tile size.
    floor = np.empty(psd.size, dtype=np.float64)
    for start in range(0, psd.size, _OS_CFAR_ROW_CHUNK):
        stop = min(start + _OS_CFAR_ROW_CHUNK, psd.size)
        block = windows[start:stop]
        training = np.concatenate(
            (block[:, :train_bins], block[:, train_bins + 2 * guard_bins + 1:]),
            axis=1,
        )
        floor[start:stop] = np.partition(training, k, axis=1)[:, k]

    # A bin whose entire training set was excluded has no floor. Deep inside
    # the excluded skirt that is expected and harmless -- the bin is never
    # evaluated. On a bin that *will* be evaluated it is a configuration error
    # and is raised, not papered over (CLAUDE.md rule 8).
    bad = ~np.isfinite(floor)
    if bad.any():
        evaluated_bad = bad if exclude is None else (bad & ~exclude)
        if evaluated_bad.any():
            raise ValueError(
                f"{int(np.count_nonzero(evaluated_bad))} evaluated bins had no "
                f"unexcluded training cell; widen the window or narrow the "
                f"exclusion"
            )
        floor[bad] = np.median(floor[~bad])

    return NoiseFloor(
        method="os_cfar",
        floor_dbfs=floor,
        n_bins=psd.size,
        n_bins_excluded=n_excluded,
        params={
            "guard_bins": guard_bins,
            "train_bins": train_bins,
            "rank_fraction": rank_fraction,
            "order_k": k,
            "training_bins": int(n_training),
        },
    )


# ---------------------------------------------------------------------------
# The designed false-alarm rate, and the effective number of averages
# ---------------------------------------------------------------------------
#
# A noise-only Welch bin is the mean of `n_eff` independent exponential
# periodogram values, i.e. Gamma(shape=n_eff, scale=P/n_eff). `n_eff` is NOT
# the segment count when the segments overlap -- 50 % overlapped Hann segments
# are correlated. Rather than recall a variance-reduction figure, this module
# offers `measure_effective_averages`, which measures it by pushing synthetic
# complex AWGN through the *actual* PSD code path.


def design_margin_db(n_eff: float, pfa: float = DESIGN_PFA) -> float:
    """dB above the true floor that gives per-bin ``pfa`` under noise only.

    The ideal model: bins independent, floor known exactly, per-bin power
    Gamma(``n_eff``, 1/``n_eff``) about it. This is the *design* figure. Stage
    A's job is to measure how far reality departs from it, so it is deliberately
    kept separate from any operating threshold.
    """
    if n_eff <= 0:
        raise ValueError("n_eff must be positive")
    if not 0.0 < pfa < 1.0:
        raise ValueError(f"pfa {pfa} is not in (0, 1)")
    ratio = stats.gamma.isf(pfa, a=n_eff, scale=1.0 / n_eff)
    return float(10.0 * np.log10(ratio))


def design_pfa_for_margin(n_eff: float, margin_db: float) -> float:
    """Inverse of `design_margin_db`: the ideal-model pfa at a given margin."""
    if n_eff <= 0:
        raise ValueError("n_eff must be positive")
    return float(stats.gamma.sf(10.0 ** (margin_db / 10.0), a=n_eff,
                                scale=1.0 / n_eff))


def measure_effective_averages(
    n_segments: int,
    *,
    nperseg: int = 1024,
    overlap_fraction: float = 0.5,
    window: str = "hann",
    trials: int = 24,
    seed: int = 0,
) -> float:
    """Measure `n_eff` by running AWGN through `psd.welch_psd` itself.

"""
    from cellscan.survey.psd import welch_psd  # local: avoid an import cycle

    rng = np.random.default_rng(seed)
    step = nperseg - int(round(nperseg * overlap_fraction))
    n_samples = step * (n_segments - 1) + nperseg

    ratios = []
    for _ in range(trials):
        noise = (rng.standard_normal(n_samples)
                 + 1j * rng.standard_normal(n_samples)) / np.sqrt(2.0)
        _, power, got, _ = welch_psd(
            noise, 1.0, nperseg=nperseg, window=window,
            overlap_fraction=overlap_fraction,
        )
        if got != n_segments:  # pragma: no cover - arithmetic above is exact
            raise AssertionError(f"expected {n_segments} segments, got {got}")
        ratios.append(float(np.mean(power) ** 2 / np.var(power)))
    return float(np.mean(ratios))
