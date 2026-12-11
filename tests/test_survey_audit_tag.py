# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit / negative-control frequency tagging (M26). Tagging only: what is
searched, in what order and at what budget is not touched."""

from __future__ import annotations

import pytest

import tools.survey_classify as sc
from tools.survey_truth_compare import IdentityTruth, audit_tags_for_truth


@pytest.fixture(autouse=True)
def synthetic_audit_frequencies(monkeypatch):
    monkeypatch.setattr(sc, "KNOWN_CARRIERS_HZ", (944.8e6, 1845e6))
    monkeypatch.setattr(sc, "NEGATIVE_CONTROLS_HZ", (2181.25e6, 1845e6))


def test_each_audit_list_member_is_tagged_and_raster_only_is_not():
    assert sc.audit_tags_for(944_800_000.0) == ["known_carrier"]
    assert sc.audit_tags_for(2_181_250_000.0) == ["negative_control"]
    assert sc.audit_tags_for(800_000_000.0) == []


def test_a_frequency_in_both_lists_carries_both_tags():
    assert sc.audit_tags_for(1_845_000_000.0) == ["known_carrier", "negative_control"]


def test_tag_matches_the_way_classify_capture_merges_extras():
    assert sc.audit_tags_for(944_800_000.0004) == ["known_carrier"]       # round(freq, 3)
    assert sc.audit_tags_for(944_800_001.0) == []


def test_every_injected_frequency_is_tagged():
    injected = set(sc.KNOWN_CARRIERS_HZ) | set(sc.NEGATIVE_CONTROLS_HZ)
    assert all(sc.audit_tags_for(f) for f in injected)


def test_truth_tool_prefers_the_row_tag_and_falls_back_to_the_lists():
    truth = IdentityTruth("T", "wcdma", 944.8e6, None, 1, None)
    assert audit_tags_for_truth(truth, [{"centre_hz": 944.8e6, "audit_tag": []}]) == []
    assert audit_tags_for_truth(truth, [{"centre_hz": 944.8e6, "audit_tag": ["known_carrier"]}]) == ["known_carrier"]
    assert audit_tags_for_truth(truth, []) == ["known_carrier"]            # sweep from before M26
