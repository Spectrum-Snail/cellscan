# SPDX-License-Identifier: AGPL-3.0-or-later
"""BCH soft bits to a named MIB: the M13 Stage D join.

This module owns exactly one thing -- the seam between the three halves M13
built separately:

    Stage C (`pccpch.extract`)  ->  270 soft bits per radio frame
    Stage A (`bch_codec.decode_bch`)  ->  246-bit transport block + CRC-16
    Stage B (`rrc_asn1`, `sib_reassembler`)  ->  named ASN.1 fields

No signal processing lives here and no FEC lives here. What does live here is
the sweep: a 10 ms frame boundary does not say which of two radio frames
starts a 20 ms BCH TTI (TS 25.212 §4.2.6 / TS 25.302 Table A.1), so both
pairings and every TTI position in the observation window are tried and
**the CRC-16 is the sole adjudicator**. Nothing here scores, ranks or
prefers a hypothesis by any other means: per CLAUDE.md rule 8 an attempt
that does not clear the CRC contributes nothing at all, not a weak vote.

**Bit packing.** TS 25.331 §12.1 transmits the RRC message's first bit
first, so a 246-bit transport block packs big-endian, left-justified, into
31 bytes with two trailing zero pad bits. UPER decoding consumes only as
many bits as the type needs and ignores the tail, which is what makes the
padding safe -- the same argument `sib_reassembler._concatenate_bits`
already relies on.

**A CRC-16 leaves ~2^-16 of undetected error per failed block.** A sweep of
N attempts over a channel carrying nothing therefore expects N / 65536
spurious passes, and a decoder that reports a MIB on a single unrepeated
CRC pass is reporting noise about that often. The residual defence is the
ASN.1: a random 246-bit block that happens to clear the CRC still has to
decode as a `BCCH-BCH-Message`, which most such blocks do not. Both filters
are counted separately in :class:`SweepReport` so the arithmetic can be
checked rather than asserted.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cellscan.decoders.wcdma import rrc_asn1, sib_reassembler
from cellscan.decoders.wcdma.bch_codec import decode_bch
from cellscan.model.wcdma_constants import BCH_TRANSPORT_BLOCK_BITS

logger = logging.getLogger("cellscan.decoders.wcdma.bch_system_info")

MIB_SIB_TYPE = "masterInformationBlock"
"""The `SIB-Type` enumeration value tagging a MIB segment (TS 25.331 §11.2)."""


def transport_block_to_bytes(transport_block: np.ndarray) -> bytes:
    """Pack a 246-bit BCH transport block into 31 bytes, MSB first.

    TS 25.331 §12.1: the first bit of the encoded message is the first bit
    transmitted, so the block is left-justified and the two spare bits at the
    end are zero padding, not data.
    """
    bits = np.asarray(transport_block, dtype=np.uint8).reshape(-1)
    if bits.shape != (BCH_TRANSPORT_BLOCK_BITS,):
        raise ValueError(
            f"BCH transport block must be {BCH_TRANSPORT_BLOCK_BITS} bits, "
            f"got {bits.shape}"
        )
    padded = np.zeros(((BCH_TRANSPORT_BLOCK_BITS + 7) // 8) * 8, dtype=np.uint8)
    padded[:BCH_TRANSPORT_BLOCK_BITS] = bits
    return np.packbits(padded).tobytes()


@dataclass(frozen=True)
class BchAttempt:
    """One (TTI hypothesis, TTI position) pair pushed through the whole chain.

    `crc_ok` is the only field that licenses believing any of the others.
    """

    tti_hypothesis: int
    """Index of the radio frame the TTI pairing starts on: 0 or 1."""
    tti_index: int
    """Which 20 ms TTI within that pairing, counting from its first frame."""
    crc_ok: bool
    transport_block: np.ndarray
    sfn_prime: int | None = None
    """`SystemInformation-BCH.sfn-Prime`, SFN div 2 (TS 25.331 §10.3.8.15).
    Read out here because it falls out of the same decode; **Stage D does not
    use it to choose a hypothesis** -- the CRC does that. Stage E's business."""
    payload_branch: str | None = None
    mib: dict[str, Any] | None = None
    plmn: tuple[str, str] | None = None
    asn1_error: str | None = None
    """Why a CRC-passing block did not yield a MIB, if it did not. A block
    that clears CRC-16 by chance usually fails here, which is the second
    filter §10 counts separately."""


@dataclass
class SweepReport:
    """The result of sweeping one cell's soft bits. Counts, then findings."""

    n_attempts: int = 0
    n_crc_pass: int = 0
    n_asn1_ok: int = 0
    n_mib: int = 0
    attempts: list[BchAttempt] = field(default_factory=list)

    @property
    def passes(self) -> list[BchAttempt]:
        return [a for a in self.attempts if a.crc_ok]

    @property
    def mibs(self) -> list[BchAttempt]:
        return [a for a in self.attempts if a.mib is not None]

    @property
    def expected_chance_passes(self) -> float:
        """Attempts times 2^-16 -- what a channel carrying nothing yields."""
        return self.n_attempts / 65536.0

    def plmn_consensus(self) -> tuple[str, str] | None:
        """The PLMN every MIB agrees on, or ``None``.

        Returns ``None`` if no MIB decoded **or if the decoded MIBs disagree**.
        A disagreement is a finding (two cells in one observation window,
        docs/WCDMA_DECODER.md §5.5) and must not be resolved by majority vote
        here; the caller reads `mibs` and says what happened.
        """
        found = {a.plmn for a in self.mibs if a.plmn is not None}
        if len(found) != 1:
            return None
        return found.pop()

    def tti_hypothesis_consensus(self) -> int | None:
        """The TTI pairing the CRC selected, or ``None`` if it did not select.

        ``None`` covers both "nothing passed" and "both pairings passed",
        the second of which would mean the adjudicator did not adjudicate.
        """
        hypotheses = {a.tti_hypothesis for a in self.passes}
        if len(hypotheses) != 1:
            return None
        return hypotheses.pop()


def decode_transport_block(
    tti_soft: np.ndarray, tti_hypothesis: int = 0, tti_index: int = 0
) -> BchAttempt:
    """One 20 ms TTI of soft bits, shape (2, 270), all the way to a MIB.

    The ASN.1 stage runs only on a CRC-passing block. Any exception from
    the UPER decoder is caught and recorded as `asn1_error` rather than raised:
    over a sweep, a chance CRC pass on noise is expected to land here, and
    that is data, not a failure of this function.
    """
    transport_block, crc_ok = decode_bch(tti_soft)
    if not crc_ok:
        return BchAttempt(tti_hypothesis, tti_index, False, transport_block)

    try:
        message = rrc_asn1.decode_bcch_bch_message(
            transport_block_to_bytes(transport_block)
        )
    except Exception as exc:  # malformed UPER can raise several decoder exceptions
        return BchAttempt(
            tti_hypothesis, tti_index, True, transport_block,
            asn1_error=f"{type(exc).__name__}: {exc}",
        )

    bch = message["message"]
    sfn_prime = bch.get("sfn-Prime")
    branch = bch["payload"][0]
    try:
        segments = sib_reassembler.extract_segments(bch["payload"])
    except ValueError as exc:
        return BchAttempt(
            tti_hypothesis, tti_index, True, transport_block,
            sfn_prime=sfn_prime, payload_branch=branch,
            asn1_error=f"ValueError: {exc}",
        )

    mib_segments = [s for s in segments if s.sib_type == MIB_SIB_TYPE]
    if not mib_segments:
        return BchAttempt(
            tti_hypothesis, tti_index, True, transport_block,
            sfn_prime=sfn_prime, payload_branch=branch,
            asn1_error="no masterInformationBlock segment in this payload",
        )

    # A MIB is never segmented across TTIs in practice, but the spec permits
    # it and the reassembler is the only thing entitled to say so. A partial
    # returns None and is reported as such -- never a partial MIB.
    reassembled = sib_reassembler.reassemble(mib_segments)
    if reassembled is None:
        return BchAttempt(
            tti_hypothesis, tti_index, True, transport_block,
            sfn_prime=sfn_prime, payload_branch=branch,
            asn1_error="MIB segments present but incomplete in this TTI",
        )

    _sib_type, payload_bytes = reassembled
    try:
        mib = rrc_asn1.decode_mib(payload_bytes)
    except Exception as exc:
        return BchAttempt(
            tti_hypothesis, tti_index, True, transport_block,
            sfn_prime=sfn_prime, payload_branch=branch,
            asn1_error=f"{type(exc).__name__}: {exc}",
        )

    return BchAttempt(
        tti_hypothesis, tti_index, True, transport_block,
        sfn_prime=sfn_prime, payload_branch=branch,
        mib=mib, plmn=rrc_asn1.plmn_from_mib(mib),
    )


def sweep(tti_by_hypothesis: dict[int, np.ndarray]) -> SweepReport:
    """Every TTI position of both TTI pairings, adjudicated by CRC.

"""
    report = SweepReport()
    for hypothesis in sorted(tti_by_hypothesis):
        block = np.asarray(tti_by_hypothesis[hypothesis], dtype=np.float64)
        for index in range(block.shape[0]):
            attempt = decode_transport_block(block[index], hypothesis, index)
            report.attempts.append(attempt)
            report.n_attempts += 1
            if attempt.crc_ok:
                report.n_crc_pass += 1
                if attempt.asn1_error is None or attempt.payload_branch is not None:
                    report.n_asn1_ok += 1
            if attempt.mib is not None:
                report.n_mib += 1
    logger.debug(
        "BCH sweep: %d attempts, %d CRC passes, %d MIBs (chance expectation %.4f)",
        report.n_attempts, report.n_crc_pass, report.n_mib,
        report.expected_chance_passes,
    )
    return report


def plmn_string(plmn: tuple[str, str] | None) -> str | None:
    """`("001", "01")` -> `"00101"`, the form M2 and M10 report."""
    return None if plmn is None else f"{plmn[0]}{plmn[1]}"


def plmn_counts(reports: list[SweepReport]) -> Counter[str]:
    """How many MIB decodes across several sweeps named each PLMN."""
    counts: Counter[str] = Counter()
    for report in reports:
        for attempt in report.mibs:
            text = plmn_string(attempt.plmn)
            if text is not None:
                counts[text] += 1
    return counts


#
# Stage A (docs/WCDMA_DECODER.md §7.7) committed a BER/BLER curve against
# E_b/N_0 for symbols +-1 in real AWGN of variance N_0/2, E_b being energy per
# *transport block* bit so the code rate R = 246/540 scales the SNR. To ask
# "are these live soft bits good enough", the live bits have to be placed on
# that same axis, and they arrive with an unknown gain: the P-CCPCH-to-CPICH
# power ratio is not known and the channel estimate is normalised arbitrarily.
#
# The scale-free statistic Stage C already uses does the work.  Model a soft
# bit as `x = A b + n`, `b = +-1`, `n ~ N(0, s^2)`.  Then
#
#     E|x|  = A erf(A / (s sqrt2)) + s sqrt(2/pi) exp(-A^2 / 2 s^2)
#     E x^2 = A^2 + s^2
#
# so the modulation index `MI = (E|x|)^2 / E x^2` depends only on `r = A / s`
# and is strictly increasing in it.  Inverting MI gives `r`, and Stage A's
# axis is then `E_s/N_0 = r^2 / 2` (amplitude A against noise variance
# s^2 = N_0/2) and `E_b/N_0 = E_s/N_0 / R`.
#

BCH_CODE_RATE = BCH_TRANSPORT_BLOCK_BITS / 540.0
"""R = 246/540, Stage A §7.7's rate scaling. CRC and tail are overhead."""


def _modulation_index_of_ratio(r: float) -> float:
    """`MI` for a BPSK-in-Gaussian amplitude-to-sigma ratio `r`, sigma = 1."""
    from math import erf, exp, pi, sqrt

    m1 = r * erf(r / sqrt(2.0)) + sqrt(2.0 / pi) * exp(-0.5 * r * r)
    return m1 * m1 / (r * r + 1.0)


def amplitude_to_noise_ratio(modulation_index: float) -> float:
    """Invert `MI` to `r = A / sigma` by bisection. `MI <= 2/pi` gives 0.

    `2/pi` is the no-signal null for soft bits through a *known* channel
    (docs/WCDMA_DECODER.md §9.6); anything at or below it carries no
    recoverable amplitude and the honest answer is zero, not a small
    positive number extrapolated past the end of the model.
    """
    from math import pi

    if not np.isfinite(modulation_index) or modulation_index <= 2.0 / pi:
        return 0.0
    if modulation_index >= 1.0:
        return float("inf")
    lo, hi = 0.0, 64.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _modulation_index_of_ratio(mid) < modulation_index:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def estimated_eb_n0_db(soft_bits: np.ndarray) -> float:
    """Live soft bits placed on Stage A §7.7's E_b/N_0 axis, in dB.

    Returns ``-inf`` for soft bits at or below the no-signal null.
    """
    from cellscan.decoders.wcdma.pccpch import modulation_index

    r = amplitude_to_noise_ratio(modulation_index(np.asarray(soft_bits)))
    if r <= 0.0:
        return float("-inf")
    es_n0 = 0.5 * r * r
    return float(10.0 * np.log10(es_n0 / BCH_CODE_RATE))
