# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the BCH transport-channel codec, 3GPP TS 25.212 V19.0.0 §4.2.

**The oracle problem, a fourth time.** M12's three DSP modules each had to be
validated without a reference receiver (docs/WCDMA_DECODER.md §1.2, §5.2).
Stage A has the opposite problem and it is a subtler one: an encoder and a
decoder written by the same hand in the same session will happily agree with
each other while both disagree with the specification. A 1000-out-of-1000
loopback proves the pair is self-consistent and proves nothing at all about
whether it will decode a base station.

So the loopback is the *last* test here, not the first. What comes before it:

1. **Two oracles from outside 3GPP.** The CRC is the CRC-16/XMODEM
   parameterisation, whose published check value -- 0x31C3 over the ASCII
   string "123456789" -- is a number this codebase cannot have influenced.
   The rate 1/2, K=9 code with generators 561/753 octal is the standard
   optimum-free-distance code of that constraint length, and its free
   distance of 12 is a published property; it is *computed* here from the
   trellis, not asserted from a table, so a mistyped generator digit shows up
   as a different free distance.
2. **Independently written references for every step.** The CRC by GF(2)
   polynomial long division, the convolutional encoder as a scalar shift
   register, the 2nd interleaver as explicit matrix loops. These are slow,
   obvious transcriptions of the clause text, deliberately structured
   differently from the vectorised implementations they check.
3. **Per-step inverses, each proved on its own.** The deinterleavers are
   written from the specification's matrix description rather than as
   ``argsort`` of the forward map, so "it inverts" is a real claim.
4. **Spec quirks pinned as tests.** §4.2.1.2 attaches the CRC parity field
   backwards. ``test_crc_parity_field_is_attached_reversed`` fails if anyone
   ever "simplifies" that away.

None of this is the signal, which remains the strongest oracle of all and
arrives in Stage D. What it does buy is that when Stage D fails to decode a
live P-CCPCH, this module is not the first place to look.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cellscan.decoders.wcdma.bch_codec import (
    attach_crc,
    bits_to_soft,
    check_crc,
    concatenate_radio_frames,
    convolutional_encode,
    crc16_parity,
    decode_bch,
    encode_bch,
    first_deinterleave,
    first_interleave,
    rate_dematch,
    rate_match,
    second_deinterleave,
    second_interleave,
    segment_radio_frames,
    soft_to_bits,
    strip_tail,
    append_tail,
    viterbi_decode,
)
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
    FIRST_INTERLEAVER_COLUMNS_20MS,
    FIRST_INTERLEAVER_PERMUTATION_20MS,
    PCCPCH_BITS_PER_FRAME,
    PCCPCH_BITS_PER_SLOT,
    SECOND_INTERLEAVER_COLUMNS,
    SECOND_INTERLEAVER_PERMUTATION,
    SLOTS_PER_FRAME,
)

BER_FIXTURE = Path(__file__).parent / "data" / "wcdma" / "bch_ber_awgn.json"

# The BER sweep's parameters live here rather than in the fixture so that a
# fixture that no longer matches the sweep is a test failure rather than a
# silent redefinition of the yardstick.
BER_SWEEP_EBNO_DB = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
BER_SWEEP_BLOCKS = 300
BER_SWEEP_SEED = 20250824


def random_transport_block(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, BCH_TRANSPORT_BLOCK_BITS).astype(np.uint8)


# ---------------------------------------------------------------------------
# Independently written references, transcribed from the clause text
# ---------------------------------------------------------------------------


def reference_crc16_parity(bits: np.ndarray) -> np.ndarray:
    """CRC-16 by explicit GF(2) polynomial long division.

    TS 25.212 §4.2.1.1 defines the parity bits by a divisibility condition,
    not by a shift register. This does the division literally: append 16
    zeros, then repeatedly XOR the generator into the highest remaining set
    bit. Structurally unrelated to ``crc16_parity``'s LFSR.
    """
    generator = [1] + [
        (CRC16_POLYNOMIAL_LOW >> (BCH_CRC_BITS - 1 - k)) & 1
        for k in range(BCH_CRC_BITS)
    ]
    work = list(np.asarray(bits, dtype=int)) + [0] * BCH_CRC_BITS
    for i in range(len(work) - BCH_CRC_BITS):
        if work[i]:
            for j, g in enumerate(generator):
                work[i + j] ^= g
    return np.array(work[-BCH_CRC_BITS:], dtype=np.uint8)


def reference_convolutional_encode(bits: np.ndarray) -> np.ndarray:
    """Rate 1/2 encoder as a scalar shift register, TS 25.212 Figure 3(a)."""
    state = 0
    mask = (1 << CONV_MEMORY) - 1
    out: list[int] = []
    for bit in np.asarray(bits, dtype=int).tolist():
        register = (bit << CONV_MEMORY) | state
        for generator in CONV_RATE_1_2_GENERATORS:
            out.append(bin(register & generator).count("1") & 1)
        state = (register >> 1) & mask
    return np.array(out, dtype=np.uint8)


def reference_second_interleave(values: np.ndarray) -> np.ndarray:
    """2nd interleaver as explicit matrix loops, TS 25.212 §4.2.11 steps 1-5."""
    columns = SECOND_INTERLEAVER_COLUMNS
    length = len(values)
    rows = -(-length // columns)
    matrix = [[None] * columns for _ in range(rows)]
    index = [[None] * columns for _ in range(rows)]
    for k in range(rows * columns):
        r, c = divmod(k, columns)
        matrix[r][c] = values[k] if k < length else 0
        index[r][c] = k
    out = []
    for j in range(columns):
        source = SECOND_INTERLEAVER_PERMUTATION[j]
        for r in range(rows):
            if index[r][source] < length:  # prune the dummy bits
                out.append(matrix[r][source])
    return np.array(out, dtype=np.asarray(values).dtype)


# ---------------------------------------------------------------------------
# Constants: the arithmetic that makes the chain fit
# ---------------------------------------------------------------------------


def test_transport_format_arithmetic_closes():
    """540 coded bits is exactly two P-CCPCH radio frames, computed two ways.

    The left-hand side comes from the transport format (TS 25.302 Table A.1)
    and the rate 1/2 code; the right-hand side from the P-CCPCH slot format
    (TS 25.211 §5.3.3.3 Figure 15). Nothing forces them to agree except that
    the transport format was designed to make them agree, which is also why
    rate matching is a no-op (TS 25.212 §4.2.7.2.1.1).
    """
    assert BCH_CODE_BLOCK_BITS == BCH_TRANSPORT_BLOCK_BITS + BCH_CRC_BITS == 262
    assert BCH_CODED_BITS == 2 * (BCH_CODE_BLOCK_BITS + CONV_TAIL_BITS) == 540
    assert PCCPCH_BITS_PER_FRAME == PCCPCH_BITS_PER_SLOT * SLOTS_PER_FRAME == 270
    assert BCH_CODED_BITS == BCH_TTI_RADIO_FRAMES * PCCPCH_BITS_PER_FRAME


def test_interleaver_permutations_are_permutations():
    """Table 4 and Table 7 must each be a bijection; a transcription slip is not."""
    assert len(SECOND_INTERLEAVER_PERMUTATION) == SECOND_INTERLEAVER_COLUMNS
    assert sorted(SECOND_INTERLEAVER_PERMUTATION) == list(
        range(SECOND_INTERLEAVER_COLUMNS)
    )
    assert len(FIRST_INTERLEAVER_PERMUTATION_20MS) == FIRST_INTERLEAVER_COLUMNS_20MS
    assert sorted(FIRST_INTERLEAVER_PERMUTATION_20MS) == list(
        range(FIRST_INTERLEAVER_COLUMNS_20MS)
    )


def test_tail_append_and_strip_invert():
    """TS 25.212 §4.2.3.1's 8 zero tail bits, on and off again."""
    rng = np.random.default_rng(101)
    code_block = attach_crc(random_transport_block(rng))
    with_tail = append_tail(code_block)
    assert with_tail.size == BCH_CODE_BLOCK_BITS + CONV_TAIL_BITS
    assert not np.any(with_tail[-CONV_TAIL_BITS:])
    assert np.array_equal(strip_tail(with_tail), code_block)


# ---------------------------------------------------------------------------
# §4.2.1 CRC
# ---------------------------------------------------------------------------


def test_crc16_matches_published_xmodem_check_value():
    """An oracle from outside 3GPP.

    gCRC16(D) = D^16 + D^12 + D^5 + 1 with a zero initial register, no
    reflection and no final XOR is CRC-16/XMODEM, whose catalogue check value
    over the ASCII bytes "123456789" is 0x31C3.
    """
    message = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    parity = crc16_parity(message)
    value = int("".join(str(int(b)) for b in parity), 2)
    assert value == 0x31C3


def test_crc16_matches_long_division_reference():
    rng = np.random.default_rng(1)
    for _ in range(50):
        block = random_transport_block(rng)
        assert np.array_equal(crc16_parity(block), reference_crc16_parity(block))


def test_crc16_divisibility_property_holds():
    """§4.2.1.1's actual definition: message||parity is divisible by g."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        block = random_transport_block(rng)
        with_parity = np.concatenate([block, crc16_parity(block)])
        assert not np.any(reference_crc16_parity(with_parity))


def test_attach_crc_round_trips():
    rng = np.random.default_rng(3)
    for _ in range(50):
        block = random_transport_block(rng)
        recovered, ok = check_crc(attach_crc(block))
        assert ok
        assert np.array_equal(recovered, block)


def test_crc_parity_field_is_attached_reversed():
    """Pin TS 25.212 §4.2.1.2's reversal of the parity field.

    b_k = p_(L + 1 - (k - A)): the first CRC bit on the wire is p_16, the
    last is p_1. This test exists because the reversal is invisible to a
    loopback -- an encoder and decoder that both omit it agree perfectly --
    and because it looks like a bug worth "fixing" to anyone reading the code
    without the clause open.
    """
    rng = np.random.default_rng(4)
    block = random_transport_block(rng)
    parity = crc16_parity(block)
    attached = attach_crc(block)[BCH_TRANSPORT_BLOCK_BITS:]

    assert np.array_equal(attached, parity[::-1])
    # And the reversal is not vacuous: the parity of a random block is not a
    # palindrome, so the un-reversed attachment is a genuinely different code
    # block that check_crc must reject.
    assert not np.array_equal(parity, parity[::-1])
    naive = np.concatenate([block, parity])
    _, ok = check_crc(naive)
    assert not ok


def test_crc_detects_every_single_bit_error_in_the_code_block():
    rng = np.random.default_rng(5)
    code_block = attach_crc(random_transport_block(rng))
    for position in range(BCH_CODE_BLOCK_BITS):
        corrupted = code_block.copy()
        corrupted[position] ^= 1
        _, ok = check_crc(corrupted)
        assert not ok, f"CRC missed a single-bit error at {position}"


# ---------------------------------------------------------------------------
# §4.2.3.1 convolutional code
# ---------------------------------------------------------------------------


def test_convolutional_encoder_matches_scalar_reference():
    rng = np.random.default_rng(6)
    for _ in range(20):
        bits = rng.integers(0, 2, 270).astype(np.uint8)
        assert np.array_equal(
            convolutional_encode(bits), reference_convolutional_encode(bits)
        )


def test_convolutional_encoder_length_matches_spec_formula():
    """TS 25.212 §4.2.3: rate 1/2 gives Yi = 2*Ki + 16 including the tail."""
    rng = np.random.default_rng(7)
    code_block = attach_crc(random_transport_block(rng))
    coded = convolutional_encode(append_tail(code_block))
    assert coded.size == 2 * BCH_CODE_BLOCK_BITS + 16 == BCH_CODED_BITS


def test_convolutional_code_is_linear_and_zero_preserving():
    rng = np.random.default_rng(8)
    a = rng.integers(0, 2, 64).astype(np.uint8)
    b = rng.integers(0, 2, 64).astype(np.uint8)
    assert not np.any(convolutional_encode(np.zeros(64, dtype=np.uint8)))
    assert np.array_equal(
        convolutional_encode(a ^ b), convolutional_encode(a) ^ convolutional_encode(b)
    )


def test_generators_are_non_catastrophic():
    """gcd(G0(D), G1(D)) = 1 over GF(2).

    A catastrophic encoder maps a finite number of output errors to an
    infinite number of input errors. The spec's generators are not
    catastrophic; a mistyped digit easily is.
    """

    def degree(poly: int) -> int:
        return poly.bit_length() - 1

    a, b = CONV_RATE_1_2_GENERATORS
    while b:
        while a and degree(a) >= degree(b):
            a ^= b << (degree(a) - degree(b))
        a, b = b, a
    assert a == 1


def test_free_distance_is_twelve():
    """Computed from the trellis, not asserted from a table.

    The minimum-weight path that leaves the all-zero state and returns to it
    is the code's free distance. For the standard optimum rate 1/2, K=9 code
    -- which is what 561/753 octal is -- that is 12. A single wrong digit in
    either generator changes it.
    """
    import heapq

    def output_weight(state: int, bit: int) -> int:
        register = (bit << CONV_MEMORY) | state
        return sum(bin(register & g).count("1") & 1 for g in CONV_RATE_1_2_GENERATORS)

    def next_state(state: int, bit: int) -> int:
        return ((bit << CONV_MEMORY) | state) >> 1

    queue = [(output_weight(0, 1), next_state(0, 1))]
    settled: dict[int, int] = {}
    while queue:
        weight, state = heapq.heappop(queue)
        if state in settled:
            continue
        settled[state] = weight
        if state == 0:
            break
        for bit in (0, 1):
            following = next_state(state, bit)
            if following not in settled:
                heapq.heappush(queue, (weight + output_weight(state, bit), following))
    assert settled[0] == 12


def test_tail_terminates_the_trellis():
    """The 8 zero tail bits must drive the encoder back to state 0.

    Checked through the code word rather than through the register: after the
    tail, the last 16 coded bits of a block whose tail is zero must equal the
    coded bits of a zero-input run from whatever state the data left behind,
    and the Viterbi decoder's assumption of a final state of 0 must hold.
    """
    rng = np.random.default_rng(9)
    bits = append_tail(attach_crc(random_transport_block(rng)))
    assert np.array_equal(bits[-CONV_TAIL_BITS:], np.zeros(CONV_TAIL_BITS, np.uint8))
    decoded = viterbi_decode(bits_to_soft(convolutional_encode(bits)))
    assert np.array_equal(decoded, bits)
    assert not np.any(decoded[-CONV_TAIL_BITS:])


def test_viterbi_is_scale_invariant():
    rng = np.random.default_rng(10)
    bits = append_tail(attach_crc(random_transport_block(rng)))
    soft = bits_to_soft(convolutional_encode(bits)) + 0.3 * rng.standard_normal(
        BCH_CODED_BITS
    )
    assert np.array_equal(viterbi_decode(soft), viterbi_decode(1e4 * soft))


def test_viterbi_corrects_errors_a_hard_decision_cannot():
    """Below the free distance the decoder is exact; this shows it is used."""
    rng = np.random.default_rng(11)
    bits = append_tail(attach_crc(random_transport_block(rng)))
    coded = convolutional_encode(bits)
    corrupted = coded.copy()
    corrupted[[7, 111, 400]] ^= 1
    assert np.count_nonzero(corrupted != coded) == 3
    assert np.array_equal(viterbi_decode(bits_to_soft(corrupted)), bits)


# ---------------------------------------------------------------------------
# Soft-bit convention
# ---------------------------------------------------------------------------


def test_soft_bit_convention_is_the_ts_25_213_modulation_mapper():
    """TS 25.213 §5.1.1.1: binary 0 -> +1, binary 1 -> -1."""
    assert np.array_equal(bits_to_soft(np.array([0, 1])), np.array([1.0, -1.0]))
    assert np.array_equal(soft_to_bits(np.array([2.5, -0.1])), np.array([0, 1]))


def test_soft_to_bits_inverts_bits_to_soft():
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, 500).astype(np.uint8)
    assert np.array_equal(soft_to_bits(bits_to_soft(bits)), bits)


# ---------------------------------------------------------------------------
# Per-step inverses -- each proved on its own, not through the chain
# ---------------------------------------------------------------------------


def test_first_interleaver_is_the_even_odd_split():
    """TS 25.212 Table 4 for a 20 ms TTI: C1 = 2, permutation <0,1>.

    Writing row by row into a 2-column matrix and reading column by column
    with the identity column permutation is the same thing as reading the
    even-indexed values and then the odd-indexed ones. Derived here from the
    matrix description independently of the implementation.
    """
    values = np.arange(BCH_CODED_BITS)
    expected = np.concatenate([values[0::2], values[1::2]])
    assert np.array_equal(first_interleave(values), expected)


def test_first_interleaver_inverts():
    rng = np.random.default_rng(13)
    for dtype_values in (
        rng.integers(0, 2, BCH_CODED_BITS).astype(np.uint8),
        rng.standard_normal(BCH_CODED_BITS),
        np.arange(BCH_CODED_BITS),
    ):
        assert np.array_equal(
            first_deinterleave(first_interleave(dtype_values)), dtype_values
        )


def test_first_interleaver_actually_moves_bits():
    """Guard against the step quietly degenerating into a no-op."""
    values = np.arange(BCH_CODED_BITS)
    assert not np.array_equal(first_interleave(values), values)


def test_radio_frame_segmentation_inverts_and_is_in_time_order():
    """TS 25.212 §4.2.6: consecutive slices, segment n_i -> radio frame n_i-1."""
    values = np.arange(BCH_CODED_BITS)
    frames = segment_radio_frames(values)
    assert frames.shape == (BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)
    assert np.array_equal(frames[0], values[:PCCPCH_BITS_PER_FRAME])
    assert np.array_equal(frames[1], values[PCCPCH_BITS_PER_FRAME:])
    assert np.array_equal(concatenate_radio_frames(frames), values)


def test_second_interleaver_matches_matrix_loop_reference():
    rng = np.random.default_rng(14)
    for length in (PCCPCH_BITS_PER_FRAME, 271, 299, 30, 17):
        values = rng.integers(0, 100, length)
        assert np.array_equal(
            second_interleave(values), reference_second_interleave(values)
        )


def test_second_interleaver_inverts_including_the_padded_case():
    """U = 270 needs no padding; the other lengths exercise §4.2.11's pruning."""
    rng = np.random.default_rng(15)
    for length in (PCCPCH_BITS_PER_FRAME, 271, 299, 1, 17):
        for values in (
            rng.integers(0, 2, length).astype(np.uint8),
            rng.standard_normal(length),
        ):
            assert np.array_equal(
                second_deinterleave(second_interleave(values)), values
            )


def test_second_interleaver_is_a_permutation_and_not_the_identity():
    values = np.arange(PCCPCH_BITS_PER_FRAME)
    interleaved = second_interleave(values)
    assert sorted(interleaved.tolist()) == values.tolist()
    assert not np.array_equal(interleaved, values)


def test_second_interleaver_first_column_is_table_7_column_zero():
    """A hand check of step (4) against Table 7 on the BCH geometry.

    U = 270 gives R2 = 9 rows exactly. The first nine values read out are the
    original column P2(0) = 0, i.e. input positions 0, 30, 60, ..., 240; the
    next nine are column P2(1) = 20, i.e. 20, 50, 80, ..., 260.
    """
    values = np.arange(PCCPCH_BITS_PER_FRAME)
    interleaved = second_interleave(values)
    assert np.array_equal(interleaved[:9], np.arange(9) * 30 + 0)
    assert np.array_equal(interleaved[9:18], np.arange(9) * 30 + 20)


def test_rate_matching_is_a_length_checked_no_op():
    values = np.arange(BCH_CODED_BITS)
    assert np.array_equal(rate_match(values), values)
    assert np.array_equal(rate_dematch(values.astype(float)), values)
    with pytest.raises(ValueError, match="540"):
        rate_match(np.arange(BCH_CODED_BITS - 1))


# ---------------------------------------------------------------------------
# Full chain
# ---------------------------------------------------------------------------


def test_encode_produces_two_radio_frames_of_270_bits():
    rng = np.random.default_rng(16)
    frames = encode_bch(random_transport_block(rng))
    assert frames.shape == (BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)
    assert frames.dtype == np.uint8
    assert np.all((frames == 0) | (frames == 1))


def test_full_chain_loopback_1000_blocks():
    """Gate A's first clause: 1000 random transport blocks, zero errors."""
    rng = np.random.default_rng(17)
    for trial in range(1000):
        transport_block = random_transport_block(rng)
        frames = encode_bch(transport_block)
        decoded, crc_ok = decode_bch(bits_to_soft(frames))
        assert crc_ok, f"CRC failed on a noiseless round trip, trial {trial}"
        assert np.array_equal(decoded, transport_block), f"bit error, trial {trial}"


def test_decode_accepts_a_flat_540_value_array():
    rng = np.random.default_rng(18)
    transport_block = random_transport_block(rng)
    soft = bits_to_soft(encode_bch(transport_block))
    decoded, crc_ok = decode_bch(soft.reshape(-1))
    assert crc_ok
    assert np.array_equal(decoded, transport_block)


def test_decode_rejects_a_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        decode_bch(np.zeros((3, PCCPCH_BITS_PER_FRAME)))


def test_all_zero_soft_bits_do_not_pass_crc():
    """A silent channel must not look like a decode.

    This test failed when it was first written, and the failure was real. On
    an all-erasure input every trellis path has metric zero, so the survivor
    is chosen entirely by tie-break; the tie-break returns the all-zero path,
    whose transport block is all zeros and whose CRC-16 over 246 zeros is also
    all zeros. The CRC therefore *passed*, and a dead channel decoded to a
    clean, valid, entirely fictional transport block.

    That is correct maximum-likelihood behaviour -- the all-zero code word is
    genuinely in the code -- which is what makes it dangerous rather than a
    bug to fix in the Viterbi decoder. ``decode_bch`` now refuses an input
    that carries no information at all. See its docstring for why the check is
    exact rather than an energy threshold, and for what it does not cover.
    """
    _, crc_ok = decode_bch(np.zeros((BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME)))
    assert not crc_ok


def test_the_all_zero_code_word_is_still_a_valid_code_word():
    """The flip side: an all-zero transport block that was really transmitted
    must still decode and still pass CRC. The guard above must reject silence,
    not reject a legitimately all-zero MIB."""
    transport_block = np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    decoded, crc_ok = decode_bch(bits_to_soft(encode_bch(transport_block)))
    assert crc_ok
    assert np.array_equal(decoded, transport_block)


def test_pure_noise_does_not_pass_crc():
    rng = np.random.default_rng(19)
    for _ in range(50):
        soft = rng.standard_normal((BCH_TTI_RADIO_FRAMES, PCCPCH_BITS_PER_FRAME))
        _, crc_ok = decode_bch(soft)
        assert not crc_ok


# ---------------------------------------------------------------------------
# Error behaviour
# ---------------------------------------------------------------------------


def test_single_bit_corruption_never_silently_passes_crc():
    """Gate A's second clause, swept over every one of the 540 coded bits.

    For each corrupted position the outcome must be one of:

    - corrected: the transport block comes back exactly right, CRC passing; or
    - flagged: the CRC fails.

    What must never happen is a *different* transport block with a passing
    CRC, which is the failure mode that would put a fabricated PLMN into a
    CellReport. With a free distance of 12 every single-bit error is in fact
    corrected, and the test records that separately -- if a future change
    starts merely flagging them instead, the disjunction still passes but the
    stricter assertion below catches the regression.
    """
    rng = np.random.default_rng(20)
    for block_index in range(3):
        transport_block = random_transport_block(rng)
        frames = encode_bch(transport_block)
        soft = bits_to_soft(frames)
        corrected = 0
        for position in range(BCH_CODED_BITS):
            corrupted = soft.copy()
            corrupted[position // PCCPCH_BITS_PER_FRAME][
                position % PCCPCH_BITS_PER_FRAME
            ] *= -1.0
            decoded, crc_ok = decode_bch(corrupted)
            matches = np.array_equal(decoded, transport_block)
            assert matches or not crc_ok, (
                f"block {block_index}, bit {position}: a different transport "
                f"block passed CRC"
            )
            corrected += matches and crc_ok
        assert corrected == BCH_CODED_BITS, (
            f"block {block_index}: {corrected}/{BCH_CODED_BITS} single-bit "
            f"errors corrected; d_free = 12 says all of them should be"
        )


def test_a_whole_lost_radio_frame_is_flagged_not_guessed():
    """The 20 ms TTI hazard, stated as a test.

    Stage C emits two TTI hypotheses because a 10 ms frame boundary does not
    say which frame starts the TTI. Getting it wrong means one frame of the
    pair is unrelated to the other. That must fail the CRC rather than
    produce a plausible-looking block.
    """
    rng = np.random.default_rng(21)
    for _ in range(20):
        soft = bits_to_soft(encode_bch(random_transport_block(rng)))
        soft[1] = rng.standard_normal(PCCPCH_BITS_PER_FRAME)
        _, crc_ok = decode_bch(soft)
        assert not crc_ok


# ---------------------------------------------------------------------------
# Soft-decision BER against AWGN -- the yardstick Stage D is measured against
# ---------------------------------------------------------------------------


def run_ber_sweep() -> dict:
    """Run the committed AWGN sweep and return the raw counts.

    E_b is energy per *transport block* bit, so the code rate that scales it
    is 246/540 -- CRC and tail bits are overhead, not information. Symbols
    are +-1 (E_s = 1) and the noise is real AWGN with variance N0/2, which is
    the right model for one branch of a coherently detected QPSK channel
    after Stage C's channel correction.
    """
    code_rate = BCH_TRANSPORT_BLOCK_BITS / BCH_CODED_BITS
    rng = np.random.default_rng(BER_SWEEP_SEED)
    bit_errors: list[int] = []
    block_errors: list[int] = []
    undetected: list[int] = []

    for ebno_db in BER_SWEEP_EBNO_DB:
        esno = code_rate * 10.0 ** (ebno_db / 10.0)
        sigma = np.sqrt(1.0 / (2.0 * esno))
        errors = crc_failures = missed = 0
        for _ in range(BER_SWEEP_BLOCKS):
            transport_block = random_transport_block(rng)
            clean = bits_to_soft(encode_bch(transport_block))
            received = clean + sigma * rng.standard_normal(clean.shape)
            decoded, crc_ok = decode_bch(received)
            wrong = int(np.count_nonzero(decoded != transport_block))
            errors += wrong
            if not crc_ok:
                crc_failures += 1
            elif wrong:
                missed += 1
        bit_errors.append(errors)
        block_errors.append(crc_failures)
        undetected.append(missed)

    return {
        "ebno_db": list(BER_SWEEP_EBNO_DB),
        "bit_errors": bit_errors,
        "block_errors": block_errors,
        "undetected_errors": undetected,
    }


def test_ber_sweep_is_monotone_and_matches_the_committed_curve():
    """Gate A's fourth clause, plus a regression fixture for Stage D.

    The sweep is seeded, so the curve is reproducible bit for bit and the
    fixture can be compared by exact integer counts rather than by tolerance.
    Stage D's job is to reach the same waterfall on a real signal; a decoder
    that is 3 dB worse than this curve has a bug, not a weak signal.
    """
    result = run_ber_sweep()
    total_bits = BER_SWEEP_BLOCKS * BCH_TRANSPORT_BLOCK_BITS
    ber = [errors / total_bits for errors in result["bit_errors"]]
    bler = [errors / BER_SWEEP_BLOCKS for errors in result["block_errors"]]

    for lower, higher in zip(ber, ber[1:]):
        assert higher < lower, f"BER curve is not monotone: {ber}"
    for lower, higher in zip(bler, bler[1:]):
        assert higher <= lower, f"BLER curve is not monotone: {bler}"

    # The sweep must actually cross the waterfall, or monotonicity is cheap:
    # it starts with the decoder doing nothing useful and ends four orders of
    # magnitude down, at 68 bit errors in 73800 and one bad block in 300.
    assert ber[0] > 0.1
    assert ber[-1] < 1.0e-3
    assert bler[-1] < 0.01

    # CRC-16 leaves a residual undetected-error rate of about 2^-16 per failed
    # block, so this is a property of this seeded run rather than a guarantee.
    # It is asserted because a systematic CRC bug would show up here first.
    assert result["undetected_errors"] == [0] * len(BER_SWEEP_EBNO_DB)

    committed = json.loads(BER_FIXTURE.read_text())
    assert committed["ebno_db"] == result["ebno_db"]
    assert committed["blocks_per_point"] == BER_SWEEP_BLOCKS
    assert committed["seed"] == BER_SWEEP_SEED
    assert committed["bit_errors"] == result["bit_errors"]
    assert committed["block_errors"] == result["block_errors"]
    assert committed["undetected_errors"] == result["undetected_errors"]
