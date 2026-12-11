# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 Stage D: the join from BCH soft bits to a named MIB.

No hardware, no capture, no IQ -- every soft bit in this file comes from
Stage A's encoder oracle or from a random number generator. The live results
are in `docs/WCDMA_DECODER.md` §10 and were produced by
`tools/wcdma_stage_d.py`, which does not run here because 2.1 GB of IQ does
not belong in a test suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from cellscan.decoders.wcdma import bch_system_info, rrc_asn1
from cellscan.decoders.wcdma.bch_codec import bits_to_soft, encode_bch
from cellscan.decoders.wcdma.bch_system_info import (
    BCH_CODE_RATE,
    amplitude_to_noise_ratio,
    decode_transport_block,
    estimated_eb_n0_db,
    sweep,
    transport_block_to_bytes,
)
from cellscan.model.wcdma_constants import (
    BCH_TRANSPORT_BLOCK_BITS,
    PCCPCH_BITS_PER_FRAME,
)


def _digits(s: str) -> list[int]:
    return [int(c) for c in s]


def _mib(mcc: str = "001", mnc: str = "05") -> dict:
    return {
        "mib-ValueTag": 3,
        "plmn-Type": (
            "gsm-MAP",
            {"plmn-Identity": {"mcc": _digits(mcc), "mnc": _digits(mnc)}},
        ),
        "sibSb-ReferenceList": [
            {
                "sibSb-Type": ("sysInfoType1", 5),
                "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 0)}},
            },
            {
                "sibSb-Type": ("sysInfoType3", 2),
                "scheduling": {"scheduling": {"segCount": 1, "sib-Pos": ("rep8", 1)}},
            },
        ],
    }


def _transport_block_carrying_mib(mcc: str = "001", mnc: str = "05", sfn_prime: int = 7):
    """A real 246-bit BCH transport block carrying a complete MIB.

    Built through Stage B's own encoder, so the bits this returns are the
    bits a base station would send -- not a fixture typed out by hand.
    """
    mib_bytes = rrc_asn1.encode_mib(_mib(mcc, mnc))
    message = {
        "message": {
            "sfn-Prime": sfn_prime,
            "payload": (
                "completeSIB-List",
                [
                    {
                        "sib-Type": "masterInformationBlock",
                        "sib-Data-variable": (mib_bytes, len(mib_bytes) * 8),
                    }
                ],
            ),
        }
    }
    encoded = rrc_asn1.encode_bcch_bch_message(message)
    bits = np.unpackbits(np.frombuffer(encoded, dtype=np.uint8))
    if bits.size > BCH_TRANSPORT_BLOCK_BITS:
        raise AssertionError("MIB does not fit one BCH transport block")
    block = np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    block[: bits.size] = bits
    return block


# ---------------------------------------------------------------------------
# Bit packing, TS 25.331 §12.1
# ---------------------------------------------------------------------------


def test_transport_block_packs_msb_first_into_31_bytes():
    block = np.zeros(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    block[0] = 1
    packed = transport_block_to_bytes(block)
    assert len(packed) == 31
    assert packed[0] == 0x80, "the first bit of the block is the MSB of byte 0"


def test_transport_block_trailing_pad_bits_are_zero():
    block = np.ones(BCH_TRANSPORT_BLOCK_BITS, dtype=np.uint8)
    packed = transport_block_to_bytes(block)
    # 246 bits = 30 full bytes + 6 bits; the last two bits are padding.
    assert packed[-1] == 0b11111100


def test_transport_block_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="246 bits"):
        transport_block_to_bytes(np.zeros(245, dtype=np.uint8))


def test_packing_round_trips_through_unpackbits():
    rng = np.random.default_rng(11)
    block = rng.integers(0, 2, BCH_TRANSPORT_BLOCK_BITS).astype(np.uint8)
    recovered = np.unpackbits(
        np.frombuffer(transport_block_to_bytes(block), dtype=np.uint8)
    )[:BCH_TRANSPORT_BLOCK_BITS]
    assert np.array_equal(recovered, block)


# ---------------------------------------------------------------------------
# The join itself, on noiseless soft bits
# ---------------------------------------------------------------------------


def test_a_clean_tti_yields_the_mib_that_was_encoded():
    block = _transport_block_carrying_mib("001", "05")
    attempt = decode_transport_block(bits_to_soft(encode_bch(block)))
    assert attempt.crc_ok
    assert attempt.asn1_error is None
    assert attempt.plmn == ("001", "05")
    assert bch_system_info.plmn_string(attempt.plmn) == "00105"


def test_the_decoded_mib_matches_the_encoded_mib_field_for_field():
    block = _transport_block_carrying_mib("001", "07")
    attempt = decode_transport_block(bits_to_soft(encode_bch(block)))
    assert attempt.mib == _mib("001", "07")


def test_sfn_prime_survives_the_join():
    block = _transport_block_carrying_mib(sfn_prime=123)
    attempt = decode_transport_block(bits_to_soft(encode_bch(block)))
    assert attempt.sfn_prime == 123


def test_the_payload_branch_is_reported():
    block = _transport_block_carrying_mib()
    attempt = decode_transport_block(bits_to_soft(encode_bch(block)))
    assert attempt.payload_branch == "completeSIB-List"


def test_a_different_plmn_is_not_flattened_to_a_default():
    """The one thing a fabricated decoder would get wrong.

    `docs/WCDMA_DECODER.md` §10 reports three different MNCs off the air. If
    this module had a favourite, that result would be worthless.
    """
    for mnc in ("05", "07", "99"):
        block = _transport_block_carrying_mib("001", mnc)
        attempt = decode_transport_block(bits_to_soft(encode_bch(block)))
        assert bch_system_info.plmn_string(attempt.plmn) == f"001{mnc}"


# ---------------------------------------------------------------------------
# A CRC pass that is not a MIB is data, not an exception
# ---------------------------------------------------------------------------


def test_a_crc_passing_block_that_is_not_asn1_records_an_error_and_does_not_raise():
    from cellscan.decoders.wcdma.bch_codec import attach_crc

    rng = np.random.default_rng(5)
    for seed_block in rng.integers(0, 2, (40, BCH_TRANSPORT_BLOCK_BITS)).astype(np.uint8):
        # A genuinely CRC-valid code block carrying random content: exactly
        # what a chance CRC pass on noise produces.
        assert attach_crc(seed_block).size == BCH_TRANSPORT_BLOCK_BITS + 16
        attempt = decode_transport_block(bits_to_soft(encode_bch(seed_block)))
        assert attempt.crc_ok
        if attempt.mib is None:
            assert attempt.asn1_error is not None
            return
    pytest.fail("40 random transport blocks all decoded as MIBs, which cannot be right")


def test_a_failed_crc_yields_no_mib_and_no_asn1_attempt():
    rng = np.random.default_rng(3)
    soft = rng.normal(0.0, 1.0, (2, PCCPCH_BITS_PER_FRAME))
    attempt = decode_transport_block(soft)
    if attempt.crc_ok:
        pytest.skip("this seed happened to clear CRC-16; the point is the other branch")
    assert attempt.mib is None
    assert attempt.payload_branch is None
    assert attempt.plmn is None


# ---------------------------------------------------------------------------
# The sweep, and the CRC as sole adjudicator of the TTI hypothesis
# ---------------------------------------------------------------------------


def _tti_hypotheses_with_signal_on(hypothesis: int, n_tti: int = 6, seed: int = 19):
    """Both TTI pairings, only one of which carries a coherent transport block."""
    rng = np.random.default_rng(seed)
    out = {}
    for h in (0, 1):
        blocks = []
        for i in range(n_tti):
            if h == hypothesis:
                block = _transport_block_carrying_mib(sfn_prime=i)
                blocks.append(bits_to_soft(encode_bch(block)))
            else:
                blocks.append(rng.normal(0.0, 1.0, (2, PCCPCH_BITS_PER_FRAME)))
        out[h] = np.stack(blocks)
    return out


@pytest.mark.parametrize("hypothesis", [0, 1])
def test_the_crc_selects_the_tti_hypothesis_and_nothing_else_does(hypothesis):
    report = sweep(_tti_hypotheses_with_signal_on(hypothesis))
    assert report.n_attempts == 12
    assert report.tti_hypothesis_consensus() == hypothesis
    assert report.n_mib == 6
    assert bch_system_info.plmn_string(report.plmn_consensus()) == "00105"


def test_sweep_does_not_stop_at_the_first_success():
    """The negative controls are reported as a *count*, so every attempt runs."""
    report = sweep(_tti_hypotheses_with_signal_on(0, n_tti=4))
    assert report.n_attempts == 8
    assert len(report.attempts) == 8


def test_sfn_prime_increments_by_one_per_tti_on_a_clean_sweep():
    """The corroboration §10 leans on: consecutive TTIs carry consecutive SFN'.

    A chance CRC pass carries a random `sfn-Prime`, so an unbroken run is
    evidence the decode is real that the CRC alone does not supply.
    """
    report = sweep(_tti_hypotheses_with_signal_on(1, n_tti=5))
    sfns = [a.sfn_prime for a in report.passes]
    assert sfns == list(range(5))


def test_plmn_consensus_refuses_to_break_a_tie():
    """Two cells in one observation window is §5.5's hazard; it is reported."""
    rng = np.random.default_rng(2)
    blocks = [
        bits_to_soft(encode_bch(_transport_block_carrying_mib("001", "05"))),
        bits_to_soft(encode_bch(_transport_block_carrying_mib("001", "07"))),
    ]
    report = sweep({0: np.stack(blocks), 1: rng.normal(0, 1, (1, 2, PCCPCH_BITS_PER_FRAME))})
    assert report.n_mib == 2
    assert report.plmn_consensus() is None, "a disagreement must not be voted on"
    assert sorted(bch_system_info.plmn_string(a.plmn) for a in report.mibs) == [
        "00105",
        "00107",
    ]


def test_pure_noise_yields_no_mib_over_a_long_sweep():
    """The negative control, in miniature and without a capture.

    2000 attempts on white noise: `expected_chance_passes` is 0.031, so a
    CRC pass here would be a 3% event and a *MIB* would be far rarer still,
    since a chance-passing block still has to decode as a BCCH-BCH-Message.
    """
    rng = np.random.default_rng(20250824)
    tti = {
        0: rng.normal(0.0, 1.0, (1000, 2, PCCPCH_BITS_PER_FRAME)),
        1: rng.normal(0.0, 1.0, (1000, 2, PCCPCH_BITS_PER_FRAME)),
    }
    report = sweep(tti)
    assert report.n_attempts == 2000
    assert report.expected_chance_passes == pytest.approx(2000 / 65536.0)
    assert report.n_mib == 0
    assert report.n_crc_pass <= 2, (
        f"{report.n_crc_pass} CRC passes in 2000 noise trials is far above the "
        f"{report.expected_chance_passes:.3f} chance expectation"
    )


# ---------------------------------------------------------------------------
# Soft-bit quality on Stage A's E_b/N_0 axis
# ---------------------------------------------------------------------------


def test_amplitude_to_noise_ratio_is_monotone():
    indices = np.linspace(0.65, 0.99, 40)
    ratios = [amplitude_to_noise_ratio(m) for m in indices]
    assert all(b > a for a, b in zip(ratios, ratios[1:]))


def test_the_no_signal_null_maps_to_zero_amplitude():
    """2/pi is §9.6's null for signal-free symbols through a known channel."""
    assert amplitude_to_noise_ratio(2.0 / np.pi) == 0.0
    assert amplitude_to_noise_ratio(0.5) == 0.0
    assert estimated_eb_n0_db(np.array([0.0])) == float("-inf")


def test_the_estimator_recovers_a_known_eb_n0_from_stage_a_s_own_channel():
    """Calibration against the model Stage A §7.7's committed curve was swept on.

    Symbols +-1, real AWGN of variance N0/2, E_b per transport-block bit so
    the rate R = 246/540 scales the SNR -- the same axis, constructed the same
    way. The estimator has no access to the true bits; it works from the
    modulation index alone.
    """
    rng = np.random.default_rng(4242)
    block = _transport_block_carrying_mib()
    coded = bits_to_soft(encode_bch(block)).ravel()
    for target_db in (0.0, 1.0, 2.0, 3.0, 5.0):
        es_n0 = 10.0 ** (target_db / 10.0) * BCH_CODE_RATE
        sigma = np.sqrt(1.0 / (2.0 * es_n0))
        x = np.tile(coded, 60) + rng.normal(0.0, sigma, coded.size * 60)
        assert estimated_eb_n0_db(x) == pytest.approx(target_db, abs=0.5)


def test_a_noiseless_channel_reads_far_above_the_waterfall():
    block = _transport_block_carrying_mib()
    clean = bits_to_soft(encode_bch(block)).ravel().astype(float)
    assert estimated_eb_n0_db(clean) > 10.0


# ---------------------------------------------------------------------------
# Committed transport blocks, reproducible without IQ
#
# `tests/data/wcdma/mib_stage_d.json` is a synthetic fixture with the shape of
# the live tool's output: every transport block in it was encoded by
# `rrc_asn1` for an invented PLMN (001/05, 07, 99) by
# `tests/data/wcdma/make_synthetic_wcdma_fixtures.py`. Re-decoding the blocks
# checks the ASN.1 half of the join on every `pytest` run. The real-capture
# equivalents are in tests/private/.
# ---------------------------------------------------------------------------

import json
from pathlib import Path

FIXTURE = Path(__file__).parent / "data" / "wcdma" / "mib_stage_d.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _decode_committed(hex_block: str):
    from cellscan.decoders.wcdma import sib_reassembler

    message = rrc_asn1.decode_bcch_bch_message(bytes.fromhex(hex_block))["message"]
    segments = [
        s
        for s in sib_reassembler.extract_segments(message["payload"])
        if s.sib_type == bch_system_info.MIB_SIB_TYPE
    ]
    if not segments:
        return message["sfn-Prime"], None
    reassembled = sib_reassembler.reassemble(segments)
    if reassembled is None:
        return message["sfn-Prime"], None
    return message["sfn-Prime"], rrc_asn1.decode_mib(reassembled[1])


def _sightings():
    for capture in _fixture()["captures"]:
        if capture["control"]:
            continue
        for sighting in capture["sightings"]:
            yield capture, sighting


def test_the_committed_transport_blocks_reproduce_the_recorded_plmn():
    checked = 0
    for _capture, sighting in _sightings():
        for record in sighting["passes"]:
            if record["plmn"] is None:
                continue
            _sfn, mib = _decode_committed(record["transport_block_hex"])
            assert mib is not None
            assert bch_system_info.plmn_string(rrc_asn1.plmn_from_mib(mib)) == record["plmn"]
            checked += 1
    assert checked == _fixture()["live_totals_20_frames"]["mib"] > 0


def test_the_committed_blocks_without_a_mib_decode_to_none():
    seen = 0
    for _capture, sighting in _sightings():
        for record in sighting["passes"]:
            if record["plmn"] is not None:
                continue
            _sfn, mib = _decode_committed(record["transport_block_hex"])
            assert mib is None
            seen += 1
    assert seen > 0


def test_the_committed_blocks_reproduce_the_recorded_sfn_prime():
    for _capture, sighting in _sightings():
        for record in sighting["passes"]:
            sfn, _mib = _decode_committed(record["transport_block_hex"])
            assert sfn == record["sfn_prime"]


def test_every_sighting_decoded_a_mib_with_a_consensus_plmn():
    sightings = list(_sightings())
    assert len(sightings) == _fixture()["live_totals_20_frames"]["sightings"]
    assert all(s["n_mib"] > 0 for _c, s in sightings)
    assert all(s["plmn_consensus"] is not None for _c, s in sightings)


def test_the_committed_plmns_are_the_invented_network_with_three_mncs():
    mncs = set()
    for _capture, sighting in _sightings():
        plmn = sighting["plmn_consensus"]
        assert plmn.startswith("001"), plmn
        mncs.add(plmn[3:])
    assert mncs == {"05", "07", "99"}


def test_one_carrier_yields_one_plmn_and_the_carriers_differ():
    by_carrier: dict[str, set[str]] = {}
    for capture, sighting in _sightings():
        carrier = capture["capture"].split("_", 2)[-1]
        by_carrier.setdefault(carrier, set()).add(sighting["plmn_consensus"])
    assert all(len(v) == 1 for v in by_carrier.values()), by_carrier
    assert len({next(iter(v)) for v in by_carrier.values()}) == 3


def test_the_controls_yielded_no_crc_pass():
    controls = [c for c in _fixture()["captures"] if c["control"]]
    assert controls
    for capture in controls:
        for sighting in capture["sightings"]:
            assert sighting["n_crc_pass"] == 0 and sighting["n_mib"] == 0
            assert sighting["passes"] == []


def test_mib_appears_only_at_sfn_prime_divisible_by_four():
    """TS 25.331 §8.1.1: the MIB repeats every 8 frames, so SFN' mod 4 == 0."""
    seen = 0
    for _capture, sighting in _sightings():
        for record in sighting["passes"]:
            if record["plmn"] is None:
                continue
            assert record["sfn_prime"] % 4 == 0, record
            seen += 1
    assert seen > 0


def test_sfn_prime_stays_inside_the_spec_range():
    """SFN is 0..4095 (TS 25.331 §10.3.8.15), so SFN' is 0..2047."""
    for _capture, sighting in _sightings():
        for record in sighting["passes"]:
            assert 0 <= record["sfn_prime"] <= 2047
