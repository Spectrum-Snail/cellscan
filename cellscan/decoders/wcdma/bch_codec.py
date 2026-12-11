# SPDX-License-Identifier: AGPL-3.0-or-later
"""BCH transport-channel codec, 3GPP TS 25.212 V19.0.0 §4.2 (M13 Stage A).

This module inverts the transport-channel coding chain that sits between a
246-bit BCH transport block and the 270 bits a P-CCPCH radio frame carries.
It is the half of the WCDMA system-information path that has nothing to do
with a signal: no IQ, no descrambling, no despreading, no ASN.1.

**The encoder is a test oracle.** ``encode_bch`` exists so that the decoder
can be proved to invert it. `cellscan` never transmits, so nothing in the
runtime path calls it and it is not reachable from the CLI. It is exported
because Stage C and Stage D need it to build synthetic P-CCPCH bits with
known content.

The chain
---------

TS 25.212 Figure 2A gives the downlink order, which is *not* the uplink
order -- rate matching precedes the 1st interleaver in the downlink and
follows radio frame segmentation in the uplink. For BCH the chain reduces to:

===============================  =========================  ==============
Step                             Clause                     Bits out
===============================  =========================  ==============
transport block                  TS 25.302 Table A.1         246
CRC attachment (CRC-16)          TS 25.212 §4.2.1            262
TrBk concat / code block seg.    TS 25.212 §4.2.2            262 (no-op)
tail bits                        TS 25.212 §4.2.3.1          270
convolutional coding, rate 1/2   TS 25.212 §4.2.3.1          540
rate matching                    TS 25.212 §4.2.7            540 (no-op)
1st DTX insertion                TS 25.212 §4.2.9.1          540 (no-op)
1st interleaving                 TS 25.212 §4.2.5.2          540
radio frame segmentation         TS 25.212 §4.2.6            2 x 270
TrCH multiplexing                TS 25.212 §4.2.8            270 (no-op)
2nd DTX insertion                TS 25.212 §4.2.9.2          270 (no-op)
physical channel segmentation    TS 25.212 §4.2.10           270 (no-op)
2nd interleaving                 TS 25.212 §4.2.11           270
physical channel mapping         TS 25.212 §4.2.12           270 (no-op)
===============================  =========================  ==============

Five of those steps are no-ops, and each is a no-op for a stated reason
rather than by exemption; the reasons are recorded in
`docs/WCDMA_DECODER.md` §7 and, for rate matching, on ``rate_match`` below.
Only the CRC, the tail, the convolutional code, the two interleavers and the
segmenter actually move bits, and each of those is a separate function here
so it can be shown to invert on its own.

Soft-bit sign convention
------------------------

**A positive soft value means logical 0; a negative soft value means logical
1; zero is an erasure.** This is not an arbitrary choice -- it is exactly
TS 25.213 V19.0.0 §5.1.1.1's modulation mapper read backwards: "the binary
value '0' is mapped to the real value +1, the binary value '1' is mapped to
the real value -1 and 'DTX' is mapped to the real value 0". A descrambled,
despread, channel-corrected P-CCPCH symbol therefore *is* a soft bit under
this convention with no sign flip anywhere, which is the point: Stage C
imports ``bits_to_soft`` / ``soft_to_bits`` from here rather than restating
the convention and getting it backwards.

The Viterbi metric is a correlation, so it is invariant to any positive
scaling of the soft bits. Stage C does not need to normalise, and a channel
estimate that is right in phase but wrong in amplitude costs nothing.
"""

from __future__ import annotations

import logging

import numpy as np

from cellscan.model.wcdma_constants import (
    BCH_CODE_BLOCK_BITS,
    BCH_CODED_BITS,
    BCH_CRC_BITS,
    BCH_TRANSPORT_BLOCK_BITS,
    BCH_TTI_RADIO_FRAMES,
    CONV_MEMORY,
    CONV_RATE_1_2_GENERATORS,
    CONV_TAIL_BITS,
    CRC16_POLYNOMIAL_LOW,
    FIRST_INTERLEAVER_PERMUTATION_20MS,
    PCCPCH_BITS_PER_FRAME,
    SECOND_INTERLEAVER_COLUMNS,
    SECOND_INTERLEAVER_PERMUTATION,
)

logger = logging.getLogger(__name__)

# The metric assigned to a trellis state that cannot have been reached. Not
# -inf: a survivor comparison between two unreachable states would then be a
# comparison of infinities, and the first eight steps of a 256-state trellis
# contain plenty of those.
_UNREACHABLE = -1.0e12


# ---------------------------------------------------------------------------
# Soft-bit convention (TS 25.213 §5.1.1.1)
# ---------------------------------------------------------------------------


def bits_to_soft(bits: np.ndarray) -> np.ndarray:
    """Map hard bits to ideal soft values: 0 -> +1.0, 1 -> -1.0.

    TS 25.213 V19.0.0 §5.1.1.1's QPSK modulation mapper, which is also this
    module's soft-bit sign convention. See the module docstring.
    """
    hard = np.asarray(bits)
    if not np.all((hard == 0) | (hard == 1)):
        raise ValueError("bits_to_soft expects an array of 0s and 1s")
    return 1.0 - 2.0 * hard.astype(np.float64)


def soft_to_bits(soft: np.ndarray) -> np.ndarray:
    """Hard-decide soft values: positive -> 0, negative or zero -> 1.

    Zero is an erasure and has no correct hard decision; it is mapped to 1
    only so that the function is total. Nothing in the decode path uses this
    -- the Viterbi decoder consumes the soft values directly -- so the tie
    break never affects a decoded transport block.
    """
    return (np.asarray(soft, dtype=np.float64) <= 0.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# §4.2.1 CRC attachment
# ---------------------------------------------------------------------------


def crc16_parity(bits: np.ndarray) -> np.ndarray:
    """Return the 16 CRC parity bits p_1..p_16 for ``bits``.

    TS 25.212 V19.0.0 §4.2.1.1: the parity bits are defined so that

        a_1 D^(A+15) + ... + a_A D^16 + p_1 D^15 + ... + p_15 D + p_16

    is divisible by gCRC16(D) = D^16 + D^12 + D^5 + 1. That is the remainder
    of the message polynomial shifted left by 16, so ``p_1`` is the D^15
    coefficient -- the *most* significant bit of the remainder -- and ``p_16``
    the D^0 coefficient. The returned array is in p_1..p_16 order.

    Implemented as the textbook MSB-first shift register, which computes
    exactly that remainder. With a zero initial register, no input or output
    reflection and no final XOR this is the CRC-16/XMODEM parameterisation;
    ``tests/test_wcdma_bch_codec.py`` pins it against that catalogue's
    published check value, which is an oracle from outside 3GPP.
    """
    message = np.asarray(bits)
    if message.ndim != 1:
        raise ValueError("crc16_parity expects a 1-D bit array")
    if not np.all((message == 0) | (message == 1)):
        raise ValueError("crc16_parity expects an array of 0s and 1s")

    register = 0
    mask = (1 << BCH_CRC_BITS) - 1
    top = 1 << (BCH_CRC_BITS - 1)
    for bit in message.astype(np.uint8).tolist():
        feedback = ((register & top) >> (BCH_CRC_BITS - 1)) ^ bit
        register = (register << 1) & mask
        if feedback:
            register ^= CRC16_POLYNOMIAL_LOW
    return np.array(
        [(register >> (BCH_CRC_BITS - 1 - k)) & 1 for k in range(BCH_CRC_BITS)],
        dtype=np.uint8,
    )


def attach_crc(transport_block: np.ndarray) -> np.ndarray:
    """Attach the CRC-16 to a transport block, TS 25.212 §4.2.1.2.

    **The parity bits go on backwards.** §4.2.1.2 defines

        b_k = p_(L + 1 - (k - A))   for k = A+1 ... A+L

    so the first parity bit on the wire is p_L, the D^0 coefficient of the
    remainder, and the last is p_1, the D^15 coefficient. The CRC field is
    therefore transmitted least-significant-coefficient first. This was read
    off a rendered page of the specification, not only from extracted text,
    because it is exactly the kind of detail an encoder and a decoder written
    by the same hand would agree on while both being wrong -- see
    `docs/WCDMA_DECODER.md` §7.
    """
    block = np.asarray(transport_block, dtype=np.uint8)
    if block.shape != (BCH_TRANSPORT_BLOCK_BITS,):
        raise ValueError(
            f"BCH transport block must be {BCH_TRANSPORT_BLOCK_BITS} bits "
            f"(TS 25.302 Table A.1), got shape {block.shape}"
        )
    parity = crc16_parity(block)
    return np.concatenate([block, parity[::-1]])


def check_crc(code_block: np.ndarray) -> tuple[np.ndarray, bool]:
    """Split a 262-bit code block into (transport block, CRC ok).

    The exact inverse of :func:`attach_crc`, including its reversal of the
    parity field.
    """
    block = np.asarray(code_block, dtype=np.uint8)
    if block.shape != (BCH_CODE_BLOCK_BITS,):
        raise ValueError(
            f"BCH code block must be {BCH_CODE_BLOCK_BITS} bits, "
            f"got shape {block.shape}"
        )
    transport_block = block[:BCH_TRANSPORT_BLOCK_BITS]
    received = block[BCH_TRANSPORT_BLOCK_BITS:][::-1]
    expected = crc16_parity(transport_block)
    return transport_block, bool(np.array_equal(received, expected))


# ---------------------------------------------------------------------------
# §4.2.3.1 tail bits and convolutional coding
# ---------------------------------------------------------------------------


def append_tail(code_block: np.ndarray) -> np.ndarray:
    """Append the 8 zero tail bits, TS 25.212 §4.2.3.1.

    "8 tail bits with binary value 0 shall be added to the end of the code
    block before encoding." The code block already carries its CRC at this
    point (Figure 2A puts CRC attachment three blocks upstream of channel
    coding), so the tail follows the CRC rather than preceding it.
    """
    block = np.asarray(code_block, dtype=np.uint8)
    return np.concatenate([block, np.zeros(CONV_TAIL_BITS, dtype=np.uint8)])


def strip_tail(bits: np.ndarray) -> np.ndarray:
    """Remove the 8 tail bits appended by :func:`append_tail`."""
    return np.asarray(bits, dtype=np.uint8)[:-CONV_TAIL_BITS]


def _generator_taps(generator: int) -> np.ndarray:
    """Expand an octal generator to taps ordered [current, delay 1 ... 8].

    TS 25.212 Figure 3(a) draws the coder input feeding a chain of 8 delay
    elements. The generator's most significant bit is the tap on the input
    and its least significant bit the tap on the eighth delay element, which
    is the reading that puts G0 = 561's five ones on the four adders drawn on
    the Output 0 line plus the direct connection from the input.
    """
    return np.array(
        [(generator >> (CONV_MEMORY - k)) & 1 for k in range(CONV_MEMORY + 1)],
        dtype=np.uint8,
    )


def convolutional_encode(bits: np.ndarray) -> np.ndarray:
    """Rate 1/2, constraint length 9 convolutional encoder, TS 25.212 §4.2.3.1.

    G0 = 561 octal, G1 = 753 octal. "The initial value of the shift register
    of the coder shall be 'all 0'", so the input is zero-padded on the left.
    Outputs are emitted "output 0, output 1, output 0, output 1, ...", one
    pair per input bit.
    """
    data = np.asarray(bits, dtype=np.uint8)
    if data.ndim != 1:
        raise ValueError("convolutional_encode expects a 1-D bit array")
    if not np.all((data == 0) | (data == 1)):
        raise ValueError("convolutional_encode expects an array of 0s and 1s")

    padded = np.concatenate([np.zeros(CONV_MEMORY, dtype=np.uint8), data])
    # windows[i] is [u(i-8), ..., u(i)]; reversed it is [u(i), ..., u(i-8)],
    # which is the tap order _generator_taps produces.
    windows = np.lib.stride_tricks.sliding_window_view(padded, CONV_MEMORY + 1)
    windows = windows[:, ::-1].astype(np.uint8)

    outputs = [
        (windows @ _generator_taps(g)) & 1 for g in CONV_RATE_1_2_GENERATORS
    ]
    return np.stack(outputs, axis=1).reshape(-1).astype(np.uint8)


def _build_trellis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the rate 1/2 trellis.

    A state is the 8 delay elements packed with the most recent input bit in
    the most significant position, matching ``convolutional_encode``'s shift
    register. Returns ``(predecessors, input_bit_of_state, edge_signs)``:

    - ``predecessors[ns, i]`` -- the two states that can precede ``ns``.
    - ``input_bit_of_state[ns]`` -- the input bit that produced ``ns``. It is
      determined by ``ns`` alone, because that bit *is* the state's top bit.
    - ``edge_signs[i, j, ns]`` -- the +-1 sign of coded output ``j`` on the
      edge from ``predecessors[ns, i]`` into ``ns``, under this module's
      soft-bit convention (bit 0 -> +1).
    """
    n_states = 1 << CONV_MEMORY
    taps = [_generator_taps(g) for g in CONV_RATE_1_2_GENERATORS]

    states = np.arange(n_states)
    predecessors = np.stack(
        [(states << 1) & (n_states - 1), ((states << 1) & (n_states - 1)) | 1],
        axis=1,
    )
    input_bit_of_state = states >> (CONV_MEMORY - 1)

    edge_signs = np.empty((2, len(taps), n_states), dtype=np.float64)
    for i in range(2):
        prev = predecessors[:, i]
        # Register contents seen by the encoder on this edge: the input bit
        # in position CONV_MEMORY, the predecessor state below it.
        register = (input_bit_of_state.astype(np.int64) << CONV_MEMORY) | prev
        bits = np.stack(
            [(register >> (CONV_MEMORY - k)) & 1 for k in range(CONV_MEMORY + 1)],
            axis=1,
        ).astype(np.uint8)
        for j, tap in enumerate(taps):
            coded = (bits @ tap) & 1
            edge_signs[i, j] = 1.0 - 2.0 * coded

    return predecessors, input_bit_of_state, edge_signs


_PREDECESSORS, _INPUT_BIT_OF_STATE, _EDGE_SIGNS = _build_trellis()


def viterbi_decode(soft_bits: np.ndarray, n_info_bits: int | None = None) -> np.ndarray:
    """Soft-decision Viterbi decode of the rate 1/2, K=9 code.

    ``soft_bits`` is a flat array of 2 * N values in transmission order
    (output 0, output 1, output 0, ...), positive meaning logical 0. The
    trellis starts in state 0 and is forced to end in state 0, which the 8
    zero tail bits guarantee; the returned array is all N decoded input bits
    *including* the tail, so a caller can check that the tail decoded to zero
    if it wants a second, weaker integrity signal alongside the CRC.

    The metric is a correlation (sum of soft value times +-1 expected sign),
    maximised. That makes it the maximum-likelihood sequence under AWGN and
    invariant to any positive scaling of the input.
    """
    soft = np.asarray(soft_bits, dtype=np.float64)
    if soft.ndim != 1 or soft.size % 2:
        raise ValueError(
            f"viterbi_decode expects a flat array of an even number of soft "
            f"bits, got shape {soft.shape}"
        )
    pairs = soft.reshape(-1, 2)
    n_steps = pairs.shape[0]
    if n_info_bits is not None and n_info_bits != n_steps:
        raise ValueError(
            f"{soft.size} soft bits is {n_steps} rate 1/2 steps, "
            f"not the {n_info_bits} requested"
        )

    n_states = _PREDECESSORS.shape[0]
    metrics = np.full(n_states, _UNREACHABLE, dtype=np.float64)
    metrics[0] = 0.0
    survivors = np.empty((n_steps, n_states), dtype=bool)

    pred0 = _PREDECESSORS[:, 0]
    pred1 = _PREDECESSORS[:, 1]
    s0a, s0b = _EDGE_SIGNS[0, 0], _EDGE_SIGNS[0, 1]
    s1a, s1b = _EDGE_SIGNS[1, 0], _EDGE_SIGNS[1, 1]

    for k in range(n_steps):
        r_a, r_b = pairs[k, 0], pairs[k, 1]
        cand0 = metrics[pred0] + s0a * r_a + s0b * r_b
        cand1 = metrics[pred1] + s1a * r_a + s1b * r_b
        take1 = cand1 > cand0
        survivors[k] = take1
        metrics = np.where(take1, cand1, cand0)

    decoded = np.empty(n_steps, dtype=np.uint8)
    state = 0  # tail-terminated: the encoder ends in the all-zero state
    for k in range(n_steps - 1, -1, -1):
        decoded[k] = _INPUT_BIT_OF_STATE[state]
        state = int(_PREDECESSORS[state, 1 if survivors[k, state] else 0])
    return decoded


# ---------------------------------------------------------------------------
# §4.2.7 rate matching -- a no-op for BCH, but for a reason
# ---------------------------------------------------------------------------


def rate_match(coded_bits: np.ndarray) -> np.ndarray:
    """Rate matching for BCH: identity, TS 25.212 §4.2.7.

    Not an exemption. §4.2.13.6 makes a BCH CCTrCH carry exactly one transport
    channel on exactly one physical channel, so equation (1) of §4.2.7 gives
    Z_1 = N_data and hence dN_1 = N_data - N_1 = 270 - 270 = 0. §4.2.7.2.1.1
    then says in terms: "If dN_i,max = 0 then, for TrCH i, the output data of
    the rate matching is the same as the input data and the rate matching
    algorithm of subclause 4.2.7.5 does not need to be executed."

    The two 270s are independent: 270 = 540/2 falls out of the transport
    format (TS 25.302 Table A.1) and the rate 1/2 code, while the other 270 =
    18 x 15 falls out of the P-CCPCH slot format (TS 25.211 §5.3.3.3 Figure
    15). They agree because the transport format was chosen to make them
    agree, and this function asserts that they still do rather than trusting
    it. The same argument makes both DTX insertion steps (§4.2.9) no-ops:
    G_i = D_i = 540 at the first and S = R = 270 at the second, so there is
    no room for a DTX indication bit anywhere.
    """
    bits = np.asarray(coded_bits)
    if bits.shape != (BCH_CODED_BITS,):
        raise ValueError(
            f"BCH rate matching expects {BCH_CODED_BITS} coded bits "
            f"(TS 25.212 §4.2.3), got shape {bits.shape}"
        )
    return bits


def rate_dematch(soft_bits: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rate_match`: identity, with the same length check."""
    soft = np.asarray(soft_bits)
    if soft.shape != (BCH_CODED_BITS,):
        raise ValueError(
            f"BCH rate dematching expects {BCH_CODED_BITS} soft bits, "
            f"got shape {soft.shape}"
        )
    return soft


# ---------------------------------------------------------------------------
# §4.2.5.2 first interleaving
# ---------------------------------------------------------------------------


def _block_interleave(values: np.ndarray, permutation: tuple[int, ...]) -> np.ndarray:
    """Write row by row into an R x C matrix, permute columns, read column by
    column. Shared by both interleavers; ``len(values)`` must be a multiple of
    ``len(permutation)``."""
    columns = len(permutation)
    rows, remainder = divmod(len(values), columns)
    if remainder:
        raise ValueError(
            f"{len(values)} values do not fill a {columns}-column matrix"
        )
    matrix = np.asarray(values).reshape(rows, columns)
    return matrix[:, list(permutation)].T.reshape(-1)


def _block_deinterleave(values: np.ndarray, permutation: tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`_block_interleave`.

    Written from the specification's matrix description rather than as
    ``argsort`` of the forward permutation. That costs a few lines and buys
    the per-step round-trip tests their meaning: an inverse derived from the
    forward map is an inverse of whatever the forward map happens to do,
    including its bugs.
    """
    columns = len(permutation)
    rows, remainder = divmod(len(values), columns)
    if remainder:
        raise ValueError(
            f"{len(values)} values do not fill a {columns}-column matrix"
        )
    permuted = np.asarray(values).reshape(columns, rows).T
    matrix = np.empty_like(permuted)
    matrix[:, list(permutation)] = permuted
    return matrix.reshape(-1)


def first_interleave(values: np.ndarray) -> np.ndarray:
    """1st interleaving for a 20 ms TTI, TS 25.212 §4.2.5.2 and Table 4.

    C1 = 2 columns, R1 = X/2 rows, inter-column permutation <0,1>. The
    permutation is the identity, so all this step does is separate
    even-indexed from odd-indexed bits -- which is precisely what makes the
    two radio frames of the TTI carry interleaved halves of the code word
    instead of its first and second halves. Losing one radio frame therefore
    punctures the code word evenly rather than deleting a contiguous run.

    Note that §4.2.5.1 is *Void* in Release 19; the operative clause is
    §4.2.5.2. ``values`` may be bits or soft bits.
    """
    array = np.asarray(values)
    if array.shape != (BCH_CODED_BITS,):
        raise ValueError(
            f"BCH 1st interleaving expects {BCH_CODED_BITS} values, "
            f"got shape {array.shape}"
        )
    return _block_interleave(array, FIRST_INTERLEAVER_PERMUTATION_20MS)


def first_deinterleave(values: np.ndarray) -> np.ndarray:
    """Inverse of :func:`first_interleave`."""
    array = np.asarray(values)
    if array.shape != (BCH_CODED_BITS,):
        raise ValueError(
            f"BCH 1st deinterleaving expects {BCH_CODED_BITS} values, "
            f"got shape {array.shape}"
        )
    return _block_deinterleave(array, FIRST_INTERLEAVER_PERMUTATION_20MS)


# ---------------------------------------------------------------------------
# §4.2.6 radio frame segmentation
# ---------------------------------------------------------------------------


def segment_radio_frames(values: np.ndarray) -> np.ndarray:
    """Split one 20 ms TTI into F=2 radio frames, TS 25.212 §4.2.6.

    "y_(i,ni,k) = x_(i,((ni-1) x Y_i) + k)", i.e. consecutive slices, and
    "in downlink, the ni-th segment is mapped to the radio frame ni-1 of the
    transmission time interval" -- so row 0 of the returned array is the first
    radio frame of the TTI in time. Returns shape (2, 270).
    """
    array = np.asarray(values)
    if array.shape != (BCH_CODED_BITS,):
        raise ValueError(
            f"BCH radio frame segmentation expects {BCH_CODED_BITS} values, "
            f"got shape {array.shape}"
        )
    return array.reshape(BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)


def concatenate_radio_frames(frames: np.ndarray) -> np.ndarray:
    """Inverse of :func:`segment_radio_frames`: (2, 270) -> 540."""
    array = np.asarray(frames)
    if array.shape != (BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME):
        raise ValueError(
            f"BCH radio frame concatenation expects shape "
            f"({BCH_TTI_RADIO_FRAMES}, {PCCPCH_BITS_PER_FRAME}), "
            f"got {array.shape}"
        )
    return array.reshape(-1)


# ---------------------------------------------------------------------------
# §4.2.11 second interleaving
# ---------------------------------------------------------------------------


def _second_interleaver_read_mask(n_values: int) -> tuple[int, np.ndarray]:
    """Rows, and the column-by-column read mask marking real (non-dummy) cells.

    TS 25.212 §4.2.11 steps (2), (3) and (5): R2 is the least integer with
    U <= R2 x 30, the matrix is padded to R2 x 30 with dummy bits written
    after the real ones in row-major order, and the dummies are pruned from
    the column-by-column read. For BCH, U = 270 and R2 = 9 exactly, so there
    are no dummies at all -- the padding path exists because the function is
    written from the clause rather than from the BCH special case, and it is
    tested on a length that does need it.
    """
    columns = SECOND_INTERLEAVER_COLUMNS
    rows = -(-n_values // columns)  # ceil
    order = np.arange(rows * columns).reshape(rows, columns)
    return rows, order[:, list(SECOND_INTERLEAVER_PERMUTATION)].T.reshape(-1) < n_values


def second_interleave(values: np.ndarray) -> np.ndarray:
    """2nd interleaving, TS 25.212 §4.2.11 with Table 7's 30-column pattern.

    Operates on one radio frame of one physical channel. ``values`` may be
    bits or soft bits.
    """
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("second_interleave expects a 1-D array")
    columns = SECOND_INTERLEAVER_COLUMNS
    rows, mask = _second_interleaver_read_mask(array.size)
    padded = np.zeros(rows * columns, dtype=array.dtype)
    padded[: array.size] = array
    read = _block_interleave(padded, SECOND_INTERLEAVER_PERMUTATION)
    return read[mask]


def second_deinterleave(values: np.ndarray) -> np.ndarray:
    """Inverse of :func:`second_interleave`.

    The dummy positions are recomputed from the length rather than carried
    alongside the data, because a receiver knows U and therefore knows
    exactly which cells of the matrix were pruned. Their soft value is left
    at zero, which under this module's convention is an erasure -- the
    honest value for a bit that was never transmitted.
    """
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError("second_deinterleave expects a 1-D array")
    columns = SECOND_INTERLEAVER_COLUMNS
    rows, mask = _second_interleaver_read_mask(array.size)
    read = np.zeros(rows * columns, dtype=array.dtype)
    read[mask] = array
    padded = _block_deinterleave(read, SECOND_INTERLEAVER_PERMUTATION)
    return padded[: array.size]


# ---------------------------------------------------------------------------
# Whole chain
# ---------------------------------------------------------------------------


def encode_bch(transport_block: np.ndarray) -> np.ndarray:
    """Encode a 246-bit BCH transport block to 2 x 270 P-CCPCH frame bits.

    **Test oracle only.** `cellscan` receives; it never transmits. Nothing on
    the runtime path calls this and it is not reachable from the CLI.

    Returns shape (2, 270), row 0 being the first radio frame of the 20 ms
    TTI, in physical-channel transmission order (TS 25.212 §4.2.12 maps the
    bits "in ascending order with respect to k", so no further permutation
    stands between this array and the air).
    """
    code_block = attach_crc(transport_block)
    coded = convolutional_encode(append_tail(code_block))
    interleaved = first_interleave(rate_match(coded))
    frames = segment_radio_frames(interleaved)
    return np.stack([second_interleave(frame) for frame in frames])


def decode_bch(frames_soft: np.ndarray) -> tuple[np.ndarray, bool]:
    """Decode 2 x 270 P-CCPCH soft bits to (transport block, CRC ok).

    ``frames_soft`` is shape (2, 270), row 0 the first radio frame of the
    20 ms TTI, positive values meaning logical 0 (see the module docstring).
    A flat 540-value array is also accepted, on the understanding that the
    first 270 values are the first radio frame.

    The returned transport block is always 246 bits and is always the Viterbi
    decoder's best guess. **Only ``crc_ok`` says whether to believe it.** Per
    CLAUDE.md rule 8, a caller that gets ``crc_ok=False`` must report nothing
    rather than report a guess.

    **The all-erasure degeneracy.** If every soft bit is exactly zero, every
    path through the trellis has metric zero, the survivor is decided entirely
    by tie-break, and the tie-break returns the all-zero path -- whose
    transport block is all zeros and whose CRC is all zeros, so it *passes*.
    That is correct maximum-likelihood behaviour on a code word that really is
    in the code, and it is also exactly the shape of "a dead channel invents a
    cell". It is refused here. The check is an exact test for no information
    at all, not an energy threshold: thresholds are Stage C's business, they
    need a noise estimate, and a wrong one here would silently discard weak
    but real cells. Note what this does *not* cover -- soft bits that are
    merely tiny, or a channel estimate that has collapsed towards zero, still
    reach the decoder and are still governed by the CRC alone.
    """
    soft = np.asarray(frames_soft, dtype=np.float64)
    expected = (BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)
    if soft.shape == (BCH_CODED_BITS,):
        soft = soft.reshape(expected)
    if soft.shape != expected:
        raise ValueError(
            f"decode_bch expects soft bits of shape {expected} or "
            f"({BCH_CODED_BITS},), got {soft.shape}"
        )

    if not np.any(soft):
        logger.debug("BCH soft bits are all erasures; refusing to decode")
        return np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8), False

    deinterleaved = np.stack([second_deinterleave(frame) for frame in soft])
    coded = rate_dematch(
        first_deinterleave(concatenate_radio_frames(deinterleaved))
    )
    code_block = strip_tail(viterbi_decode(coded))
    transport_block, crc_ok = check_crc(code_block)
    if not crc_ok:
        logger.debug("BCH CRC-16 failed; transport block is not trustworthy")
    return transport_block, crc_ok
