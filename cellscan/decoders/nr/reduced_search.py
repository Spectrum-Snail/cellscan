# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reduced-first NR MIB search: pure planning and evidence logic (M32, D77).

* **R1b -- skip a hypothesis whose effective configuration equals one already
  run for the same candidate.** The effective configuration of a run is
  (SCS, SS block pattern, Lmax) since D81 (it was (SCS, Lmax) in M32). The
  duplex flag changes nothing else in the SSB search (`nr_constants.py`, SSB
  candidate-count boundaries; cited there from
  `external/srsRAN_4G/lib/src/phy/sync/ssb.c:234-236`), so a second duplex
  whose key equals the first's is the same search over the same bytes.
* **R1a (M32, retired by D81).** It ran `fdd` only for a 15 kHz candidate
  whose `tdd` flag searched a Lmax other than Case A's, because the tools
  always configured Case C. With the pattern explicit that situation cannot
  arise (a Case A hypothesis is searched as Case A, or on the stock path with
  the duplex flag that gives Case A's Lmax), so the rule follows from R1b's
  key and is no longer a rule of its own.
* **Reduced-first windows.** Run the first `NR_REDUCED_W0` windows of each
  hypothesis; if none CRC-passes, look at the per-window CSI-search evidence
  and either continue with the remaining windows (exactly today's search) or
  stop that hypothesis.

"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cellscan.model.nr_constants import (
    NR_PCI_COUNT,
    SS_BLOCK_PATTERN_CASE_A,
    SS_BLOCK_PATTERN_FOR_SCS,
    SS_BLOCK_PATTERN_TOOL_DEFAULT,
    ss_block_lmax,
)

NR_REDUCED_W0 = 4
"""Windows run before the evidence rule is applied."""
NR_REDUCED_PCI_RECURRENCE = 2
NR_REDUCED_SNR_DB = 0.0
"""E2: any window's CSI SNR strictly above this level (dB)."""

# Rule names recorded in `extra`.
RULE_R1A = "R1a"
"""M32 rule, no longer emitted since D81 (see `plan_hypotheses`); kept so old records stay readable."""
RULE_R1B = "R1b"

# `outcome` values recorded per hypothesis.
OUTCOME_CRC_IN_W0 = "crc_in_w0"
OUTCOME_EXTENDED = "extended"
OUTCOME_STOPPED = "stopped"
OUTCOME_FULL_FALLBACK = "full_fallback"
OUTCOME_W0_COMPLETE = "w0_covers_capture"


class EvidenceUnavailable(ValueError):
    """The per-window CSI evidence could not be read; the caller runs the full
    search for the hypothesis (never a smaller one)."""


@dataclass(frozen=True)
class SkippedHypothesis:
    duplex: str
    rule: str
    reason: str

    def as_record(self, scs_khz: int) -> dict[str, Any]:
        return {"scs_khz": scs_khz, "duplex": self.duplex, "rule": self.rule, "reason": self.reason}


def effective_config(
    scs_khz: int, duplex: str, centre_freq_hz: float, pattern: str | None = None,
) -> tuple[int, str, int]:
    """(SCS, SS block pattern, Lmax) -- everything about the SSB search that
    the duplex flag can change (D81; was (SCS, Lmax) in M32 when the tools
    always configured Case C). `pattern` None means the pattern the SCS
    implies (`SS_BLOCK_PATTERN_FOR_SCS`). `centre_freq_hz` is the tool's `-f`
    (the aligned capture centre). For Case A the duplex flag is not part of
    the configuration at all (`ssb.c:177-195`), so every duplex label has the
    same key."""
    pattern = pattern or SS_BLOCK_PATTERN_FOR_SCS[scs_khz]
    return scs_khz, pattern, ss_block_lmax(pattern, duplex, centre_freq_hz)


def duplex_is_configuration(pattern: str) -> bool:
    """True when the duplex flag changes the tool's configuration (Case C:
    `ssb.c:234-236`); False when it cannot (Case A: `ssb.c:177-195`), so the
    duplex hypotheses of such a pattern are labels of one search, not
    different searches."""
    return pattern != SS_BLOCK_PATTERN_CASE_A


def plan_hypotheses(
    scs_khz: int, duplex_candidates: Sequence[str], centre_freq_hz: float, pattern: str | None = None,
) -> tuple[list[str], list[SkippedHypothesis]]:
    """Which duplex hypotheses to run, and which are skipped and why. Order of
    the kept hypotheses is the caller's order (so `tdd` still precedes `fdd`).

    D81: with the SS block pattern explicit in the key, a 15 kHz Case A
    hypothesis is one search however many duplex labels the candidate's bands
    carry, and the first label (the caller's order) is the one recorded. The
    M32 rule R1a ("run `fdd` only, because the Case C `tdd` flag searches
    Lmax 8 where Case A has 4") no longer exists: no Case A hypothesis is ever
    run with a configuration that differs from Case A's, so there is nothing
    for it to correct. Only R1b remains, applied over the extended key."""
    pattern = pattern or SS_BLOCK_PATTERN_FOR_SCS[scs_khz]
    seen: dict[tuple[int, str, int], str] = {}
    result: list[str] = []
    skipped: list[SkippedHypothesis] = []
    for duplex in duplex_candidates:
        cfg = effective_config(scs_khz, duplex, centre_freq_hz, pattern)
        if cfg in seen:
            skipped.append(SkippedHypothesis(
                duplex, RULE_R1B,
                f"effective configuration (scs {cfg[0]} kHz, "
                f"{'' if cfg[1] == SS_BLOCK_PATTERN_TOOL_DEFAULT else cfg[1] + ', '}Lmax {cfg[2]}) at "
                f"{centre_freq_hz / 1e6:.3f} MHz is identical to the already-run {seen[cfg]}",
            ))
            continue
        seen[cfg] = duplex
        result.append(duplex)
    return result, skipped


@dataclass(frozen=True)
class W0Evidence:
    n_windows: int
    n_measured: int
    pci_counts: Mapping[int, int]
    modal_pci: int | None
    modal_count: int
    max_snr_db: float | None
    e1: bool
    e2: bool

    @property
    def extend(self) -> bool:
        return self.e1 or self.e2

    @property
    def extended_by(self) -> str | None:
        if self.e1 and self.e2:
            return "E1+E2"
        return "E1" if self.e1 else ("E2" if self.e2 else None)

    def as_record(self) -> dict[str, Any]:
        return {
            "windows": self.n_windows,
            "measured_windows": self.n_measured,
            "pci_counts": {str(k): v for k, v in sorted(self.pci_counts.items())},
            "modal_pci": self.modal_pci,
            "modal_count": self.modal_count,
            "max_snr_db": self.max_snr_db,
            "e1": self.e1,
            "e2": self.e2,
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def evaluate_w0(evidences: Sequence[Mapping[str, Any] | None], *, w0: int = NR_REDUCED_W0) -> W0Evidence:
    """Apply the E1/E2 rule to the first `w0` windows' native evidence.

"""
    if len(evidences) < w0:
        raise EvidenceUnavailable(f"only {len(evidences)} windows, fewer than W0={w0}")
    pcis: Counter[int] = Counter()
    snrs: list[float] = []
    n_measured = 0
    for i, ev in enumerate(evidences[:w0]):
        if not isinstance(ev, Mapping):
            raise EvidenceUnavailable(f"window {i}: no native evidence record")
        nof_re = ev.get("csi_nof_re")
        if not _is_int(nof_re) or nof_re < 0:
            raise EvidenceUnavailable(f"window {i}: csi_nof_re missing or malformed ({nof_re!r})")
        if nof_re == 0:
            continue                                   # no CSI measurement
        pci, snr = ev.get("csi_pci"), ev.get("csi_snr_dB")
        if not _is_int(pci) or not 0 <= pci < NR_PCI_COUNT:
            raise EvidenceUnavailable(f"window {i}: csi_pci missing or out of range ({pci!r})")
        if isinstance(snr, bool) or not isinstance(snr, (int, float)) or not math.isfinite(snr):
            raise EvidenceUnavailable(f"window {i}: csi_snr_dB missing or not finite ({snr!r})")
        n_measured += 1
        pcis[pci] += 1
        snrs.append(float(snr))
    modal_pci, modal_count = pcis.most_common(1)[0] if pcis else (None, 0)
    max_snr = max(snrs) if snrs else None
    return W0Evidence(
        n_windows=w0, n_measured=n_measured, pci_counts=dict(pcis),
        modal_pci=modal_pci, modal_count=modal_count, max_snr_db=max_snr,
        e1=modal_count >= NR_REDUCED_PCI_RECURRENCE,
        e2=max_snr is not None and max_snr > NR_REDUCED_SNR_DB,
    )
