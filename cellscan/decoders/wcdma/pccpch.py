# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage C: P-CCPCH soft bits from live IQ.

M12 Stage C (`cpich.py`) ends with a primary scrambling code and a 10 ms frame
boundary. This module turns those into the 270 soft bits per radio frame that
`bch_codec.decode_bch` consumes, and stops there: no Viterbi, no CRC, no ASN.1
(those are Stages D and E).

Everything below was confirmed against the source documents before it was
coded, per CLAUDE.md rule 8. The five questions the prompt put, and their
answers:

**1. The OVSF channelization code.** TS 25.213 V19.0.0 §5.2.1: "the
channelisation code for the Primary CPICH is fixed to Cch,256,0 and the
channelisation code for the Primary CCPCH is fixed to Cch,256,1." Figure 4's
code tree, read from `25213-j00.docx` `word/media/image16.wmf`, pins the
recursion; index 1 at SF 256 comes out as 128 chips of +1 followed by 128 of
-1. The recalled value in the roadmap was right.

**2. The SCH-blanked region.** TS 25.211 V19.0.0 §5.3.3.3: "The Primary CCPCH
is not transmitted during the first 256 chips of each slot. Instead, Primary
SCH and Secondary SCH are transmitted during this period." 256 chips is
exactly one SF-256 symbol, so the exclusion lands on a symbol boundary and is
exact rather than approximate -- the same arithmetic that made M12's CPICH
exclusion exact.

**3. Bits per slot and per frame.** TS 25.211 §5.3.3.3 Figure 15, read from
`25211-j00.docx` `word/media/image25.wmf`, labels the slot "Tslot = 2560
chips, 20 bits", the blanked head "256 chips (Tx OFF)" and the data field
"Ndata1 = 18 bits". 18 x 15 = 270 per radio frame, 540 per 20 ms TTI. The
roadmap's recalled figures were right, and 270 is exactly `BCH_CODED_BITS / 2`
-- which is what makes rate matching a no-op (Stage A, §7.1).

**4. Constellation and bit ordering.** TS 25.213 §5.1.1.1: "the binary value
'0' is mapped to the real value +1, the binary value '1' is mapped to the real
value -1 ... Each pair of two consecutive real-valued symbols is first
converted from serial to parallel and mapped to an I and Q branch ... even and
odd numbered symbols are mapped to the I and Q branch respectively ... symbol
number zero is defined as the first symbol in each frame." So bit 2m of the
frame is the I component of QPSK symbol m and bit 2m+1 is its Q component,
with the pair grid anchored to the radio frame. This is the same clause Stage
A read backwards to fix the soft-bit sign convention, which is why
``bits_to_soft`` is imported from `bch_codec` here rather than restated
(docs/WCDMA_DECODER.md §7.3).

**5. STTD.** Yes, P-CCPCH may use it, and unlike M12 Stage B's version of the
question it cannot be shrugged off here. TS 25.211 §5.3.3.3.1: "In case the
diversity antenna is present in UTRAN and the P-CCPCH is to be transmitted
using open loop transmit diversity, the data bits of the P-CCPCH are STTD
encoded as given in subclause 5.3.1.1.1." §5.3.1.1.1 Figure 8 gives the QPSK
encoder: antenna 1 sends <b0,b1,b2,b3>, antenna 2 sends <NOT b2, b3, b0,
NOT b1>, which under §5.1.1.1's mapper is the Alamouti pair (-conj(S1),
conj(S0)). A receiver that ignores it and equalises with the antenna 1 channel
alone recovers S0 - (h2/h1) conj(S1): with two comparable paths that is not a
degraded signal, it is a destroyed one. So STTD is *implemented* here, not
merely detected.

The straddling is real and is handled: §5.3.3.3.1 continues "The last two data
bits in even numbered slots are STTD encoded together with the first two data
bits in the following slot, except for slot #14 where the two last data bits
are not STTD encoded and instead transmitted with equal power from both the
antennas". 18 bits per slot is not a multiple of the 4-bit STTD block, so the
blocks tile the frame's 270 bits from bit 0 -- 67 blocks and a 2-bit remainder
-- rather than tiling each slot. Figure 16 (`word/media/image26.wmf`) draws
exactly that.

**How STTD is detected.** §5.3.3.3.1 offers three routes -- the higher-layer
message, the SCH, or both. The higher-layer message is in the MIB, which is
what this stage exists to make decodable, so it is unavailable by
construction. That leaves the SCH's modulation symbol a (§5.3.3.5: a = +1 if
P-CCPCH is STTD encoded, a = -1 if not), and one route the spec does not list
but that is a plain consequence of §5.3.3.1: "In case transmit diversity is
used on P-CCPCH and SCH, the CPICH shall be transmitted from both antennas
using the same channelisation and scrambling code. In this case, the
pre-defined bit sequence of the CPICH is different for Antenna 1 and Antenna
2". So the antenna 2 CPICH is present if and only if transmit diversity is in
use, and its power is directly measurable.

**Channel estimation.** Antenna 1's CPICH pattern is all zeros (TS 25.211
Figure 14), a constant (1+j); antenna 2's is the period-4 sign sequence
(+,-,-,+) restarting each frame. Since both antennas carry the *same*
constant magnitude and differ only by that real sign, the despread CPICH
symbol is

    u(n) = a1 + a2 * s(n) + noise,     s(n) in {+1,-1}

and the two channels separate by an ordinary two-column least squares over any
window containing both signs. No assumption about which antennas are active is
needed: with one antenna, a2 comes out as noise, and the antenna-2 power ratio
that falls out of the same fit is the STTD detector.

**The averaging window** is `DEFAULT_CHANNEL_WINDOW_SYMBOLS`, centred on each
symbol; §9.3 of docs/WCDMA_DECODER.md records the sweep that chose it.

**What is deliberately not done.** No RAKE and no equaliser: the channel model
is one complex tap per symbol interval, estimated at the chip phase M12 chose.
Multipath beyond a chip shows up as an irreducible noise floor on the soft
bits, and if a cell fails at Stage D that is the first thing to suspect.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from cellscan.decoders.wcdma import sync_codes
# Re-exported deliberately, not incidentally. docs/WCDMA_DECODER.md §7.3:
# "Stage C is required to import bits_to_soft / soft_to_bits from bch_codec
# rather than restate this." Stage C's own output needs no conversion -- a
# channel-corrected P-CCPCH symbol *is* a soft bit under TS 25.213 §5.1.1.1's
# mapper, with no sign flip anywhere -- so these exist here so that Stage D
# and the tests take the convention from one place.
from cellscan.decoders.wcdma.bch_codec import bits_to_soft, soft_to_bits
from cellscan.decoders.wcdma.cpich import to_chips
from cellscan.decoders.wcdma.scrambling import primary_scrambling_code
from cellscan.model.wcdma_constants import (
    BCH_TTI_RADIO_FRAMES,
    BITS_PER_QPSK_SYMBOL,
    CHIPS_PER_FRAME,
    CHIPS_PER_SLOT,
    CPICH_ANTENNA2_SIGNS,
    CPICH_CHANNELISATION_CODE_INDEX,
    CPICH_SPREADING_FACTOR,
    CPICH_SYMBOLS_PER_FRAME,
    CPICH_SYMBOLS_PER_SLOT,
    PCCPCH_BITS_PER_FRAME,
    PCCPCH_CHANNELISATION_CODE_INDEX,
    PCCPCH_FIRST_SYMBOL_INDEX_IN_SLOT,
    PCCPCH_SPREADING_FACTOR,
    PCCPCH_SYMBOLS_PER_FRAME,
    PCCPCH_SYMBOLS_PER_SLOT,
    SCH_SYMBOL_INDEX_IN_SLOT,
    SLOTS_PER_FRAME,
    STTD_BLOCK_SYMBOLS,
    STTD_UNENCODED_TAIL_BITS,
)

logger = logging.getLogger("cellscan.decoders.wcdma.pccpch")

__all__ = [
    "bits_to_soft",
    "soft_to_bits",
    "ChannelEstimate",
    "PccpchResult",
    "SttdEvidence",
    "DEFAULT_CHANNEL_WINDOW_SYMBOLS",
    "STTD_ANTENNA2_GATE_DB",
    "NOISE_MODULATION_INDEX",
    "channelisation_code",
    "cpich_antenna2_signs",
    "despread",
    "estimate_channel",
    "extract",
    "extract_from_chips",
    "modulation_index",
    "ovsf_code",
    "pccpch_symbol_indices",
    "read_sch_modulation_symbol",
    "soft_bits_from_symbols",
    "tti_hypotheses",
]


# ---------------------------------------------------------------------------
# TS 25.213 §4.3.1 Figure 4 -- OVSF codes
# ---------------------------------------------------------------------------


def ovsf_code(spreading_factor: int, index: int) -> np.ndarray:
    """Cch,SF,index as a float array of +/-1, chip 0 transmitted first.

    Figure 4's recursion, applied `log2(SF)` times from the root Cch,1,0 = (1):
    Cch,2n,2k = (Cch,n,k, Cch,n,k) and Cch,2n,2k+1 = (Cch,n,k, -Cch,n,k). The
    bits of `index` read most-significant first are exactly the sequence of
    branch choices, so no recursion is needed at runtime.
    """
    if spreading_factor < 1 or spreading_factor & (spreading_factor - 1):
        raise ValueError(f"spreading factor must be a power of two, got {spreading_factor}")
    if not 0 <= index < spreading_factor:
        raise ValueError(f"index must be 0..{spreading_factor - 1}, got {index}")
    levels = int(spreading_factor).bit_length() - 1
    code = np.ones(1, dtype=np.float64)
    for level in range(levels):
        bit = (index >> (levels - 1 - level)) & 1
        code = np.concatenate([code, -code if bit else code])
    return code


def channelisation_code(index: int) -> np.ndarray:
    """The SF-256 channelisation code `index`, memoised for the two we use."""
    return _SF256_CODES.setdefault(index, ovsf_code(PCCPCH_SPREADING_FACTOR, index))


_SF256_CODES: dict[int, np.ndarray] = {}


# ---------------------------------------------------------------------------
# TS 25.211 §5.3.3.1 Figure 14 -- the antenna 2 CPICH pattern
# ---------------------------------------------------------------------------


def cpich_antenna2_signs(n_frames: int) -> np.ndarray:
    """The +/-1 sign antenna 2's CPICH symbol carries, per CPICH symbol.

    Figure 14's antenna 2 bit pairs are 00/11 only, so every antenna 2 symbol
    is +(1+j) or -(1+j) -- the same constant antenna 1 carries, times a sign.
    The pattern has period 4 in the symbol index *within the radio frame*;
    150 symbols per frame is not a multiple of 4, so it restarts at each frame
    boundary rather than running on, which is what the figure draws.
    """
    within_frame = np.arange(CPICH_SYMBOLS_PER_FRAME)
    signs = np.array(CPICH_ANTENNA2_SIGNS, dtype=np.float64)[
        within_frame % len(CPICH_ANTENNA2_SIGNS)
    ]
    return np.tile(signs, n_frames)


def sch_symbol_mask(n_frames: int) -> np.ndarray:
    """True where a CPICH symbol overlaps the SCH, i.e. symbol 0 of each slot."""
    mask = np.zeros(CPICH_SYMBOLS_PER_FRAME, dtype=bool)
    mask[SCH_SYMBOL_INDEX_IN_SLOT::CPICH_SYMBOLS_PER_SLOT] = True
    return np.tile(mask, n_frames)


def pccpch_symbol_indices(n_frames: int) -> np.ndarray:
    """CPICH-grid symbol index of each P-CCPCH symbol, shape (n_frames, 135).

    P-CCPCH and CPICH share the SF-256 symbol grid exactly (both are 30 kbps,
    SF=256, TS 25.211 §5.3.3.1 and §5.3.3.3), so a P-CCPCH symbol and the
    CPICH symbol that estimates its channel occupy the same 256 chips. Symbol
    j of slot k, j = 0..8, sits at grid index 10k + j + 1 -- the +1 being the
    SCH-blanked symbol the P-CCPCH does not use.
    """
    slot = np.arange(SLOTS_PER_FRAME)[:, None]
    within = np.arange(PCCPCH_SYMBOLS_PER_SLOT)[None, :]
    per_frame = (slot * CPICH_SYMBOLS_PER_SLOT + within
                 + PCCPCH_FIRST_SYMBOL_INDEX_IN_SLOT).ravel()
    frames = np.arange(n_frames)[:, None] * CPICH_SYMBOLS_PER_FRAME
    return frames + per_frame[None, :]


# ---------------------------------------------------------------------------
# Descrambling and despreading
# ---------------------------------------------------------------------------


def despread(chips: np.ndarray, code_index: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """(CPICH symbols, P-CCPCH symbols) on the shared SF-256 grid.

"""
    if chips.size != n_frames * CHIPS_PER_FRAME:
        raise ValueError(
            f"{n_frames} frames need {n_frames * CHIPS_PER_FRAME} chips, got {chips.size}"
        )
    code = primary_scrambling_code(code_index)
    descrambled = chips * np.conj(np.tile(code, n_frames)) / 2.0
    grid = descrambled.reshape(-1, CPICH_SPREADING_FACTOR)
    cpich = grid.sum(axis=1)  # Cch,256,0 is all ones: despreading is a sum
    pccpch = grid @ channelisation_code(PCCPCH_CHANNELISATION_CODE_INDEX)
    return cpich, pccpch


# ---------------------------------------------------------------------------
# Channel estimation
# ---------------------------------------------------------------------------
DEFAULT_CHANNEL_WINDOW_SYMBOLS = 40


@dataclass(frozen=True)
class ChannelEstimate:
    """Per-symbol complex amplitudes of the two transmit antennas' channels.

    `a1` and `a2` are the coefficients of TS 25.211 Figure 14's two CPICH
    patterns, on the despread scale -- i.e. `a1` already has the known
    (1+j) pilot symbol divided out, so a P-CCPCH QPSK symbol S arrives as
    `a1 * S` under one antenna. Both arrays are length 150 * n_frames and are
    indexed on the shared SF-256 symbol grid.
    """

    a1: np.ndarray
    a2: np.ndarray
    window_symbols: int
    sch_symbols_excluded: bool
    residual_noise_power: float
    """Mean |u - (a1 + a2 s)|^2 over the fitted symbols: what the two-column
    model does not explain, which is noise plus every other code on the
    carrier."""
    antenna1_power: float
    antenna2_power: float
    """Mean |a1|^2 and |a2|^2, **debiased**. A least squares estimate of an
    absent quantity is not zero, it is noise of variance ~sigma^2/N, so a raw
    mean |a2|^2 would report a second antenna on every single-antenna cell.
    The correction subtracts that variance; it can go slightly negative on a
    genuinely absent antenna, which is left visible rather than clipped."""


def _windowed_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Sum of `values` over a `window`-long span centred on each index.

    Spans are clipped to the array, keeping the full window length wherever
    possible, so the first and last few symbols use an off-centre window
    rather than a short one.
    """
    n = values.size
    width = min(window, n)
    cumulative = np.concatenate([np.zeros(1, dtype=values.dtype), np.cumsum(values)])
    lo = np.clip(np.arange(n) - width // 2, 0, n - width)
    return cumulative[lo + width] - cumulative[lo]


def estimate_channel(
    cpich_symbols: np.ndarray,
    n_frames: int,
    window_symbols: int = DEFAULT_CHANNEL_WINDOW_SYMBOLS,
    exclude_sch_symbols: bool = True,
) -> ChannelEstimate:
    """Least-squares split of the despread CPICH into two antenna channels.

    The model is `u(n) = a1 + a2 s(n)`, with u the despread CPICH symbol
    divided by the known constant pilot (1+j) and s the antenna 2 sign
    sequence. Over a window the normal equations are 2x2 with a closed form,
    so this is four cumulative sums rather than a loop.

"""
    u = np.asarray(cpich_symbols, dtype=np.complex128) / (1.0 + 1.0j)
    s = cpich_antenna2_signs(n_frames)
    if u.size != s.size:
        raise ValueError(f"expected {s.size} CPICH symbols for {n_frames} frames, got {u.size}")
    keep = ~sch_symbol_mask(n_frames) if exclude_sch_symbols else np.ones(u.size, dtype=bool)
    w = keep.astype(np.float64)

    count = _windowed_sum(w, window_symbols)
    sum_s = _windowed_sum(s * w, window_symbols)
    sum_u = _windowed_sum(u * w, window_symbols)
    sum_us = _windowed_sum(u * s * w, window_symbols)

    # [count, sum_s; sum_s, count] [a1; a2] = [sum_u; sum_us], since s^2 == 1.
    det = count * count - sum_s * sum_s
    if np.any(det == 0.0):
        raise ValueError(
            f"channel window of {window_symbols} symbols is degenerate -- it does "
            f"not contain both antenna 2 signs somewhere in the capture"
        )
    a1 = (count * sum_u - sum_s * sum_us) / det
    a2 = (count * sum_us - sum_s * sum_u) / det

    residual = u - (a1 + a2 * s)
    noise = float(np.mean(np.abs(residual[keep]) ** 2))
    # Variance of each least-squares coefficient is sigma^2 * (X^H X)^-1 on the
    # diagonal, which for this design matrix is sigma^2 * count / det.
    estimator_var = float(np.mean(noise * count / det))
    return ChannelEstimate(
        a1=a1,
        a2=a2,
        window_symbols=window_symbols,
        sch_symbols_excluded=exclude_sch_symbols,
        residual_noise_power=noise,
        antenna1_power=float(np.mean(np.abs(a1) ** 2)) - estimator_var,
        antenna2_power=float(np.mean(np.abs(a2) ** 2)) - estimator_var,
    )


# ---------------------------------------------------------------------------
# STTD
# ---------------------------------------------------------------------------
STTD_ANTENNA2_GATE_DB = -6.0

STTD_AMBIGUOUS_MARGIN_DB = 3.0
SCH_MIN_ALIGNMENT = 0.30


@dataclass(frozen=True)
class SttdEvidence:
    """Two independent readings of TS 25.211 §5.3.3.3.1's STTD question.

    **Only meaningful for a cell that has already passed M12's Gate C.** On a
    capture carrying no cell on this scrambling code both `a1` and `a2` are
    noise of the same variance, so `antenna2_ratio_db` sits near 0 dB and the
    detector says "STTD" -- correctly, in the sense that it is reporting two
    equal-power components, and uselessly, in the sense that neither exists.
    Nothing here is a cell detector; that job belongs to `cpich.analyse` and
    is done before this module is called.
    """

    antenna2_ratio_db: float
    """10 log10(debiased mean |a2|^2 / mean |a1|^2). -inf when the debiased
    antenna 2 power comes out non-positive, which is the clean single-antenna
    outcome."""
    sttd: bool | None
    """True, False, or None when the ratio lands in the ambiguous band and
    both hypotheses are emitted."""
    sch_symbol_a: int | None
    """The SCH modulation symbol a of TS 25.211 §5.3.3.5: +1 means P-CCPCH is
    STTD encoded, -1 means it is not. None when the reading was too weak to
    sign."""
    sch_alignment: float
    """Re(sum of aligned SCH correlations) / sum of their magnitudes, in
    [-1, 1]. Near +1 or -1 the SCH and the CPICH agree on a phase across
    every slot and the sign is `a`; near 0 they do not agree and there is no
    reading to be had.

    **Not** the cosine of the summed phase, which was the first version and
    was wrong as a confidence measure: for a uniformly distributed phase
    cos has an arcsine distribution that *piles up* at +/-1, so pure noise
    produces |cos| > 0.9 about 29% of the time. The ratio used instead is a
    coherent-over-incoherent gain whose null is ~1/sqrt(N) -- about 0.08
    over the 150 even slots of a 20-frame window -- so a confident-looking
    reading on noise is genuinely rare rather than routine."""
    agrees: bool | None
    """Whether the two readings agree. None if either abstained."""


def read_sch_modulation_symbol(
    chips: np.ndarray,
    channel: ChannelEstimate,
    n_frames: int,
    min_alignment: float = SCH_MIN_ALIGNMENT,
) -> tuple[int | None, float]:
    """Read TS 25.211 §5.3.3.5's symbol a off the primary SCH.

    The SCH is added *after* scrambling (TS 25.213 §5.1.5), so it is read from
    the raw chips with no descrambling: the first 256 chips of each slot
    correlated against conj(Cpsc)/2, where TS 25.213 §5.2.3.1's Cpsc already
    carries the (1+j). What comes back is `a * h1 * 256 * G_sch/G_cpich`, so
    dividing out the sign of the antenna 1 channel leaves `a` times a positive
    real -- the gain ratio is unknown and does not matter.

    The correlation is compared against `a1` **slot by slot** before summing,
    so a residual carrier frequency offset that rotates the channel across the
    200 ms window cancels instead of averaging the reading away.

    Only even-numbered slots are used. Under TSTD (TS 25.211 §5.3.3.5.1,
    optional in UTRAN and not knowable in advance) "in even numbered slots
    both PSC and SSC are transmitted on antenna 1, and in odd numbered slots
    ... on antenna 2", so even slots are antenna 1 either way and odd slots
    are antenna 1 only if TSTD is off. Restricting to even slots costs 3 dB
    and removes the ambiguity entirely.

    Returns (a, alignment). `a` is None when the alignment does not clear
    `min_alignment` -- abstaining rather than signing noise.
    """
    psc = sync_codes.primary_sync_code()
    n_slots = n_frames * SLOTS_PER_FRAME
    heads = chips[: n_slots * CHIPS_PER_SLOT].reshape(n_slots, CHIPS_PER_SLOT)[
        :, : psc.size
    ]
    corr = (heads @ np.conj(psc)) / 2.0

    # a1 at the SCH symbol of each slot -- grid index 10k for slot k.
    a1_at_slot = channel.a1[
        np.arange(n_slots) * CPICH_SYMBOLS_PER_SLOT + SCH_SYMBOL_INDEX_IN_SLOT
    ]
    aligned = corr[0::2] * np.conj(a1_at_slot[0::2])
    incoherent = float(np.sum(np.abs(aligned)))
    if incoherent == 0.0:
        return None, 0.0
    alignment = float(np.real(np.sum(aligned)) / incoherent)
    if abs(alignment) < min_alignment:
        return None, alignment
    return (1 if alignment > 0 else -1), alignment


# ---------------------------------------------------------------------------
# Equalisation and soft bits
# ---------------------------------------------------------------------------
GAUSSIAN_MODULATION_INDEX = 2.0 / np.pi
NOISE_MODULATION_INDEX = 0.5


def modulation_index(soft_bits: np.ndarray) -> float:
    """mean(|x|)^2 / mean(x^2) over soft bits: 1 for clean QPSK, 1/2 for a
    dead channel, 2/pi for signal-free symbols through a known channel.

    A dimensionless, scale-free measure of how bimodal the soft bits are --
    scale-free being the point, since the P-CCPCH-to-CPICH gain ratio is not
    known and the Viterbi metric does not care about it either
    (docs/WCDMA_DECODER.md §7.3). For noiseless QPSK every component is +/-A
    and the ratio is exactly 1; it falls monotonically with SNR towards
    whichever null applies. See NOISE_MODULATION_INDEX above for the two
    nulls and their derivations.
    """
    x = np.asarray(soft_bits, dtype=np.float64).ravel()
    mean_square = float(np.mean(x * x))
    if mean_square <= 0.0:
        return 0.0
    return float(np.mean(np.abs(x)) ** 2 / mean_square)


def soft_bits_from_symbols(symbols: np.ndarray) -> np.ndarray:
    """Interleave equalised QPSK symbols into soft bits, I first then Q.

    TS 25.213 §5.1.1.1: even-numbered mapper inputs go to I and odd-numbered
    to Q, so bit 2m of the frame is Re(z_m) and bit 2m+1 is Im(z_m). No sign
    flip appears anywhere: the same clause's "'0' is mapped to +1" *is* the
    soft-bit convention `bch_codec` documents (docs/WCDMA_DECODER.md §7.3),
    which is why this module imports `bits_to_soft` from there rather than
    restating it.
    """
    z = np.asarray(symbols)
    out = np.empty(z.shape[:-1] + (z.shape[-1] * BITS_PER_QPSK_SYMBOL,), dtype=np.float64)
    out[..., 0::2] = np.real(z)
    out[..., 1::2] = np.imag(z)
    return out


def _equalise_single_antenna(y: np.ndarray, a1: np.ndarray, scale: float) -> np.ndarray:
    """Matched filter against the one-antenna channel: conj(a1) y / scale.

    Dividing by `a1` per symbol would be the textbook zero-forcing move and is
    wrong here: on a capture with no cell on this code, `a1` is noise and the
    quotient is a ratio of Gaussians with no finite variance, which would give
    the negative controls heavy tails and a meaningless soft-bit histogram.
    The matched filter is what a soft-decision Viterbi decoder wants anyway --
    symbols arriving through a stronger channel get proportionally more weight
    -- and `scale` is a single constant over the whole capture, so it cannot
    reshape the distribution.
    """
    return np.conj(a1) * y / scale


def _equalise_sttd(
    y: np.ndarray, a1: np.ndarray, a2: np.ndarray, scale: float
) -> np.ndarray:
    """Alamouti combining over TS 25.211 Figure 8's symbol pairs.

    With antenna 1 sending (S0, S1) and antenna 2 sending (-conj(S1),
    conj(S0)), the two received symbols are
        r0 = a1 S0 - a2 conj(S1),   r1 = a1 S1 + a2 conj(S0)
    and the combiner
        z0 = conj(a1) r0 + a2 conj(r1),   z1 = conj(a1) r1 - a2 conj(r0)
    returns (|a1|^2 + |a2|^2) S0 and (|a1|^2 + |a2|^2) S1 exactly, with the
    cross terms cancelling. The last symbol of the frame is not STTD encoded
    and is "transmitted with equal power from both the antennas"
    (§5.3.3.3.1), so its channel is a1 + a2 and it gets a plain matched
    filter against that sum.

    `a1` and `a2` are averaged across each pair: the pair spans two symbol
    intervals and the sliding-window estimates at the two positions differ by
    one symbol's worth of window, so either would do and the mean is the
    unbiased choice.
    """
    n_paired = (y.shape[-1] - STTD_UNENCODED_TAIL_BITS // BITS_PER_QPSK_SYMBOL)
    if n_paired % STTD_BLOCK_SYMBOLS:
        raise ValueError(
            f"{y.shape[-1]} symbols per frame do not tile into "
            f"{STTD_BLOCK_SYMBOLS}-symbol STTD blocks with a "
            f"{STTD_UNENCODED_TAIL_BITS}-bit tail"
        )
    r = y[..., :n_paired].reshape(y.shape[:-1] + (n_paired // STTD_BLOCK_SYMBOLS, STTD_BLOCK_SYMBOLS))
    h1 = a1[..., :n_paired].reshape(r.shape).mean(axis=-1)[..., None]
    h2 = a2[..., :n_paired].reshape(r.shape).mean(axis=-1)[..., None]
    r0, r1 = r[..., 0], r[..., 1]
    z0 = np.conj(h1[..., 0]) * r0 + h2[..., 0] * np.conj(r1)
    z1 = np.conj(h1[..., 0]) * r1 - h2[..., 0] * np.conj(r0)
    paired = np.stack([z0, z1], axis=-1).reshape(y.shape[:-1] + (n_paired,))

    tail_h = a1[..., n_paired:] + a2[..., n_paired:]
    tail = np.conj(tail_h) * y[..., n_paired:]
    return np.concatenate([paired, tail], axis=-1) / scale


# ---------------------------------------------------------------------------
# TTI hypotheses
# ---------------------------------------------------------------------------


def tti_hypotheses(frames_soft: np.ndarray) -> dict[int, np.ndarray]:
    """Both pairings of radio frames into 20 ms BCH TTIs.

    A 10 ms frame boundary does not say which of two consecutive frames starts
    the TTI -- that is the system frame number's parity, which is carried
    inside the MIB this stage cannot yet read. Both pairings are returned,
    keyed by the index of the first frame used, and Stage D adjudicates on the
    CRC. Guessing one and proceeding would make a wrong guess look exactly
    like a failed decode.
    """
    frames = np.asarray(frames_soft, dtype=np.float64)
    out: dict[int, np.ndarray] = {}
    for offset in range(BCH_TTI_RADIO_FRAMES):
        usable = (frames.shape[0] - offset) // BCH_TTI_RADIO_FRAMES * BCH_TTI_RADIO_FRAMES
        out[offset] = frames[offset : offset + usable].reshape(
            -1, BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME
        )
    return out


# ---------------------------------------------------------------------------
# Stage C
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PccpchResult:
    """Everything Stage D needs, plus the evidence that Stage C did its job."""

    primary_scrambling_code: int
    n_frames: int
    sample_phase: int

    frames_soft: np.ndarray
    """(n_frames, 270) soft bits, positive meaning logical 0."""
    tti: dict[int, np.ndarray]
    """{first frame index: (n_tti, 2, 270)} -- both TTI hypotheses."""

    channel: ChannelEstimate
    sttd: SttdEvidence
    sttd_applied: bool
    """Which STTD hypothesis produced `frames_soft`. When
    `sttd.sttd is None` the other hypothesis is in `frames_soft_alternate`."""
    frames_soft_alternate: np.ndarray | None
    tti_alternate: dict[int, np.ndarray] | None

    modulation_index: float
    """`modulation_index(frames_soft)`; NOISE_MODULATION_INDEX = 1/2 is the
    null for a capture carrying no cell on this scrambling code."""
    sch_blank_ratio_db: float
    sch_blank_modulation_index: float


def extract(
    samples: np.ndarray,
    samples_per_chip: int,
    sample_rate_hz: float,
    cfo_hz: float,
    frame_start_sample: int,
    n_frames: int,
    primary_scrambling_code_index: int,
    sample_phase: int = 0,
    window_symbols: int = DEFAULT_CHANNEL_WINDOW_SYMBOLS,
    exclude_sch_symbols: bool = True,
    force_sttd: bool | None = None,
) -> PccpchResult:
    """P-CCPCH soft bits for one cell at one frame boundary.

    `frame_start_sample`, `cfo_hz`, `sample_phase` and
    `primary_scrambling_code_index` all come from M12 Stage C
    (`cpich.analyse`). Nothing here re-derives them.

    `force_sttd` overrides the detector, for tests and for a Stage D that
    wants to try the other hypothesis explicitly.
    """
    from cellscan.decoders.wcdma.cpich import derotate

    samples = derotate(samples, sample_rate_hz, cfo_hz)
    chips = to_chips(samples, samples_per_chip, frame_start_sample, n_frames, sample_phase)
    return extract_from_chips(
        chips,
        n_frames,
        primary_scrambling_code_index,
        sample_phase=sample_phase,
        window_symbols=window_symbols,
        exclude_sch_symbols=exclude_sch_symbols,
        force_sttd=force_sttd,
    )


def extract_from_chips(
    chips: np.ndarray,
    n_frames: int,
    primary_scrambling_code_index: int,
    sample_phase: int = 0,
    window_symbols: int = DEFAULT_CHANNEL_WINDOW_SYMBOLS,
    exclude_sch_symbols: bool = True,
    force_sttd: bool | None = None,
) -> PccpchResult:
    """:func:`extract`, starting from an already-assembled chip sequence.

    `extract` builds `chips` from one frame boundary and a single chip grid,
    which is correct only while the transmitter's and receiver's clocks agree
    to within a fraction of a sample over the window. Clock drift can move
    the boundary, so long windows use frame starts supplied by a timing
    estimate. That assembly is
    :func:`cellscan.decoders.wcdma.timing.to_chips_tracked`, and this
    function is the rest of Stage C applied to whatever it produces.

    `sample_phase` is carried through to :class:`PccpchResult` for the
    record only; the caller has already applied it in building `chips`.
    """
    cpich_symbols, pccpch_symbols = despread(chips, primary_scrambling_code_index, n_frames)

    channel = estimate_channel(
        cpich_symbols, n_frames, window_symbols, exclude_sch_symbols
    )

    ratio_db = (
        10.0 * np.log10(channel.antenna2_power / channel.antenna1_power)
        if channel.antenna2_power > 0.0 and channel.antenna1_power > 0.0
        else -np.inf
    )
    sch_a, alignment = read_sch_modulation_symbol(chips, channel, n_frames)
    if force_sttd is not None:
        sttd: bool | None = force_sttd
    elif ratio_db >= STTD_ANTENNA2_GATE_DB:
        sttd = True
    elif ratio_db < STTD_ANTENNA2_GATE_DB - STTD_AMBIGUOUS_MARGIN_DB:
        sttd = False
    else:
        sttd = None
    evidence = SttdEvidence(
        antenna2_ratio_db=float(ratio_db),
        sttd=sttd,
        sch_symbol_a=sch_a,
        sch_alignment=alignment,
        agrees=None if (sch_a is None or sttd is None) else ((sch_a > 0) == sttd),
    )

    index = pccpch_symbol_indices(n_frames)
    y = pccpch_symbols[index]
    a1 = channel.a1[index]
    a2 = channel.a2[index]
    scale = float(np.mean(np.abs(channel.a1) ** 2 + np.abs(channel.a2) ** 2))
    if scale <= 0.0:
        raise ValueError("channel estimate has no energy at all")

    def soft_for(use_sttd: bool) -> np.ndarray:
        z = (
            _equalise_sttd(y, a1, a2, scale)
            if use_sttd
            else _equalise_single_antenna(y, a1, scale)
        )
        return soft_bits_from_symbols(z)

    primary = sttd if sttd is not None else True
    frames_soft = soft_for(primary)
    alternate = None if sttd is not None else soft_for(not primary)

    blank_mask = (
        np.arange(n_frames * CPICH_SYMBOLS_PER_FRAME) % CPICH_SYMBOLS_PER_SLOT
        == SCH_SYMBOL_INDEX_IN_SLOT
    )
    blanked = pccpch_symbols[blank_mask]
    blank_power = float(np.mean(np.abs(blanked) ** 2))
    data_power = float(np.mean(np.abs(y) ** 2))
    # The blanked symbols equalised exactly as the data symbols are, so their
    # modulation index is comparable with the data field's. Always the
    # single-antenna form: an STTD pairing over symbols that are not a
    # transmitted pair would be meaningless.
    blank_soft = soft_bits_from_symbols(
        _equalise_single_antenna(blanked, channel.a1[blank_mask], scale)
    )

    logger.debug(
        "psc=%d frames=%d sttd=%s a2/a1=%.2f dB sch_a=%s (cos=%.2f) mod_index=%.3f",
        primary_scrambling_code_index, n_frames, sttd, ratio_db, sch_a, alignment,
        modulation_index(frames_soft),
    )

    return PccpchResult(
        primary_scrambling_code=primary_scrambling_code_index,
        n_frames=n_frames,
        sample_phase=sample_phase,
        frames_soft=frames_soft,
        tti=tti_hypotheses(frames_soft),
        channel=channel,
        sttd=evidence,
        sttd_applied=primary,
        frames_soft_alternate=alternate,
        tti_alternate=None if alternate is None else tti_hypotheses(alternate),
        modulation_index=modulation_index(frames_soft),
        sch_blank_ratio_db=(
            10.0 * np.log10(blank_power / data_power)
            if data_power > 0.0 and blank_power > 0.0
            else float("nan")
        ),
        sch_blank_modulation_index=modulation_index(blank_soft),
    )
