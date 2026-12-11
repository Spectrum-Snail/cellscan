# SPDX-License-Identifier: AGPL-3.0-or-later
"""WCDMA Stage E identity payloads, re-checked without a radio (synthetic).

`tests/data/wcdma/identity_stage_e.json` has the shape of what
`tools/wcdma_stage_e.py` writes, but every SIB1 and SIB3 payload in it was
encoded by `rrc_asn1` for an invented network (PLMN 001 with MNC 05, 07 and 99, invented
location areas and cell identities) by
`tests/data/wcdma/make_synthetic_wcdma_fixtures.py`. Re-decoding the payloads
checks the ASN.1 and NAS half of an identity claim on every `pytest` run. The
checks that assert recorded live measurements (timing, controls) live in
tests/private/test_wcdma_identity_fixture.py against the real fixture.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from cellscan.decoders.wcdma import rrc_asn1

FIXTURE = Path(__file__).parent / "data" / "wcdma" / "identity_stage_e.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _carrier(capture: str) -> str:
    return capture.split("_", 2)[-1]


def _live_cells():
    for capture in _fixture()["captures"]:
        if capture["control"]:
            continue
        for cell in capture["cells"]:
            yield capture, cell


def test_the_committed_sib1_payloads_reproduce_the_recorded_lac():
    checked = 0
    for _capture, cell in _live_cells():
        for payload in cell["sib1_payloads_distinct"]:
            sib1 = rrc_asn1.decode_sib1(bytes.fromhex(payload))
            assert rrc_asn1.lac_from_sib1(sib1) == cell["identity"]["lac"]
            checked += 1
    assert checked == len(list(_live_cells())) > 0


def test_the_committed_sib3_payloads_reproduce_the_recorded_cell_identity():
    checked = 0
    for _capture, cell in _live_cells():
        for payload in cell["sib3_payloads_distinct"]:
            sib3 = rrc_asn1.decode_sib3(bytes.fromhex(payload))
            assert rrc_asn1.cell_identity_from_sib3(sib3) == cell["identity"]["cell_identity"]
            checked += 1
    assert checked == len(list(_live_cells())) > 0


def test_the_cs_domain_element_reads_back_the_recorded_t3212():
    for _capture, cell in _live_cells():
        sib1 = rrc_asn1.decode_sib1(bytes.fromhex(cell["sib1_payloads_distinct"][0]))
        domains = rrc_asn1.cn_domain_sys_info_from_sib1(sib1)
        assert domains["cs"].t3212_decihours == cell["identity"]["cn_domain"]["cs"]["t3212_decihours"]


def test_every_live_cell_has_a_complete_identity_set():
    for _capture, cell in _live_cells():
        identity = cell["identity"]
        assert identity is not None and identity["complete"]
        assert identity["notes"] == []


def test_cells_on_one_carrier_share_a_lac_and_a_plmn():
    lacs, plmns = defaultdict(set), defaultdict(set)
    for capture, cell in _live_cells():
        lacs[_carrier(capture["capture"])].add(cell["identity"]["lac"])
        plmns[_carrier(capture["capture"])].add(cell["identity"]["plmn"])
    assert lacs == {"carrier_a": {0x0101}, "carrier_b": {0x0102}, "carrier_c": {0x0103}}
    assert plmns == {"carrier_a": {"00105"}, "carrier_b": {"00107"}, "carrier_c": {"00199"}}


def test_distinct_scrambling_codes_never_share_a_cell_identity():
    by_identity = defaultdict(set)
    for capture, cell in _live_cells():
        by_identity[(_carrier(capture["capture"]), cell["identity"]["cell_identity"])].add(cell["psc"])
    assert {k: v for k, v in by_identity.items() if len(v) > 1} == {}
    assert len(by_identity) == 6


def test_every_cell_reproduces_across_two_captures():
    seen = defaultdict(set)
    for capture, cell in _live_cells():
        key = (_carrier(capture["capture"]), cell["psc"])
        seen[key].add((capture["capture"], cell["identity"]["lac"], cell["identity"]["cell_identity"]))
    assert len(seen) == 6
    for key, sightings in seen.items():
        assert len(sightings) == 2, key
        assert len({(lac, cid) for _c, lac, cid in sightings}) == 1, key


def test_the_control_capture_has_no_identity():
    controls = [c for c in _fixture()["captures"] if c["control"]]
    assert controls
    for capture in controls:
        for cell in capture["cells"]:
            assert cell["identity"] is None
            assert cell["sib1_payloads_distinct"] == [] and cell["sib3_payloads_distinct"] == []
