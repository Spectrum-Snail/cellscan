# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic UTRA FDD downlink transmitter -- M13 Stage C's oracle.

**Test support only.** `cellscan` receives; it never transmits. Nothing under
`cellscan/` imports this and it is not reachable from the CLI, exactly as
`bch_codec.encode_bch` is not (docs/WCDMA_DECODER.md §7.4).

Builds a chip-rate downlink out of the spec rather than out of the receiver:
CPICH on Cch,256,0 with antenna 1's all-zero pattern and antenna 2's Figure 14
sign pattern (TS 25.211 §5.3.3.1), P-CCPCH on Cch,256,1 carrying
`encode_bch`'s output (TS 25.213 §5.2.1), the SCH added *after* scrambling
(TS 25.213 §5.1.5) modulated by §5.3.3.5's symbol a, and optional STTD per
§5.3.1.1.1 Figure 8.

This is the same trap Stage A named in §7.4 -- an encoder and a decoder
written by the same hand agree with each other, not with 3GPP -- so the
transmitter is deliberately written from the *transmit-side* clauses and the
receiver from the *receive-side* ones, and the tests that matter most are the
ones checking each half against a figure rather than against the other half.
"""
from __future__ import annotations
import numpy as np

from cellscan.decoders.wcdma.bch_codec import encode_bch
from cellscan.decoders.wcdma import sync_codes
from cellscan.decoders.wcdma.pccpch import (
    channelisation_code, cpich_antenna2_signs, pccpch_symbol_indices,
)
from cellscan.decoders.wcdma.scrambling import primary_scrambling_code
from cellscan.model.wcdma_constants import (
    CHIPS_PER_FRAME, CHIPS_PER_SLOT, CPICH_CHANNELISATION_CODE_INDEX,
    CPICH_SPREADING_FACTOR, CPICH_SYMBOLS_PER_FRAME,
    PCCPCH_CHANNELISATION_CODE_INDEX, PCCPCH_SYMBOLS_PER_FRAME,
    SLOTS_PER_FRAME, STTD_UNENCODED_TAIL_BITS, BITS_PER_QPSK_SYMBOL,
)


def qpsk(bits: np.ndarray) -> np.ndarray:
    """TS 25.213 §5.1.1.1: 0 -> +1, 1 -> -1; even bit -> I, odd bit -> Q."""
    m = 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)
    return m[..., 0::2] + 1j * m[..., 1::2]


def sttd_encode(symbols: np.ndarray) -> np.ndarray:
    """Antenna 2's symbols for TS 25.211 Figure 8, per radio frame.

    Frame's 135 symbols: 67 blocks of 2 STTD-encoded, then one symbol that is
    "transmitted with equal power from both the antennas" (§5.3.3.3.1) and so
    goes out unchanged.
    """
    n_tail = STTD_UNENCODED_TAIL_BITS // BITS_PER_QPSK_SYMBOL
    n_paired = symbols.shape[-1] - n_tail
    pairs = symbols[..., :n_paired].reshape(symbols.shape[:-1] + (n_paired // 2, 2))
    out = np.empty_like(pairs)
    out[..., 0] = -np.conj(pairs[..., 1])
    out[..., 1] = np.conj(pairs[..., 0])
    return np.concatenate(
        [out.reshape(symbols.shape[:-1] + (n_paired,)), symbols[..., n_paired:]], axis=-1
    )


def build_frames(
    n_frames: int,
    code_index: int,
    *,
    sttd: bool = False,
    cpich_gain: float = 1.0,
    pccpch_gain: float = 0.7,
    sch_gain: float = 1.4,
    transport_blocks: list[np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """(antenna-1 chips, antenna-2 chips, transport blocks).

    Both chip arrays are length n_frames * 38400 and already scrambled, with
    the SCH added afterwards (TS 25.213 §5.1.5) on antenna 1 only.
    """
    rng = rng or np.random.default_rng(0)
    n_tti = n_frames // 2
    if transport_blocks is None:
        transport_blocks = [
            rng.integers(0, 2, 246).astype(np.uint8) for _ in range(n_tti)
        ]
    frame_bits = np.concatenate([encode_bch(tb) for tb in transport_blocks])
    if frame_bits.shape[0] < n_frames:
        raise ValueError("need n_frames even and enough transport blocks")

    c_cpich = channelisation_code(CPICH_CHANNELISATION_CODE_INDEX)
    c_pccpch = channelisation_code(PCCPCH_CHANNELISATION_CODE_INDEX)
    a2_signs = cpich_antenna2_signs(1)
    idx = pccpch_symbol_indices(1)[0]

    ant1 = np.zeros(n_frames * CHIPS_PER_FRAME, dtype=np.complex128)
    ant2 = np.zeros_like(ant1)
    scode = primary_scrambling_code(code_index)

    for f in range(n_frames):
        g1 = np.zeros((CPICH_SYMBOLS_PER_FRAME, CPICH_SPREADING_FACTOR), dtype=np.complex128)
        g2 = np.zeros_like(g1)
        # CPICH: antenna 1 constant (1+j), antenna 2 the Figure 14 sign pattern.
        g1 += cpich_gain * (1 + 1j) * c_cpich[None, :]
        s = qpsk(frame_bits[f])
        if sttd:
            g2 += cpich_gain * (1 + 1j) * a2_signs[:, None] * c_cpich[None, :]
            g1[idx] += pccpch_gain * s[:, None] * c_pccpch[None, :]
            g2[idx] += pccpch_gain * sttd_encode(s)[:, None] * c_pccpch[None, :]
        else:
            g1[idx] += pccpch_gain * s[:, None] * c_pccpch[None, :]
        sl = slice(f * CHIPS_PER_FRAME, (f + 1) * CHIPS_PER_FRAME)
        ant1[sl] = g1.ravel() * scode
        ant2[sl] = g2.ravel() * scode

    # SCH after scrambling, antenna 1, modulated by a (TS 25.211 §5.3.3.5).
    a = +1 if sttd else -1
    psc = sync_codes.primary_sync_code()
    for k in range(n_frames * SLOTS_PER_FRAME):
        lo = k * CHIPS_PER_SLOT
        ant1[lo : lo + psc.size] += a * sch_gain * psc
    return ant1, ant2, transport_blocks


def to_samples(
    ant1: np.ndarray, ant2: np.ndarray, *, h1: complex = 1.0, h2: complex = 0.0,
    samples_per_chip: int = 2, snr_db: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng(1)
    chips = h1 * ant1 + h2 * ant2
    x = np.repeat(chips, samples_per_chip) / samples_per_chip
    if snr_db is not None:
        p = float(np.mean(np.abs(x) ** 2))
        sigma = np.sqrt(p / (2 * 10 ** (snr_db / 10)))
        x = x + sigma * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    return x.astype(np.complex64)
