# SPDX-License-Identifier: AGPL-3.0-or-later
"""Backend-aware transient IQ space, with unchanged OTA arithmetic."""
import pytest
from cellscan.survey import disk_floor


@pytest.mark.parametrize("technology,rate,hardware", [
    ("lte",1.92e6,25e6), ("gsm",1.92e6,12.5e6), ("wcdma",7.68e6,12.5e6),
    ("nr",30.72e6,25e6), ("ambiguous",25e6,25e6)])
def test_uhd_floor(technology, rate, hardware):
    expected = round(rate * .5) * 8
    if rate != hardware:
        expected += round(hardware * .5) * 8
    assert disk_floor.floor_bytes_for(rate,.5,backend="uhd",technology=technology) == expected + 2_000_000_000


@pytest.mark.parametrize("rate", [1.92e6,3.84e6,7.68e6,15.36e6,30.72e6,61.44e6])
@pytest.mark.requires_ota_backend
def test_ota_arithmetic_unchanged(rate, monkeypatch):
    monkeypatch.delenv("CELLSCAN_CAPTURE_BACKEND", raising=False)
    assert disk_floor.capture_bytes(rate,.5) == round(rate * .5) * 8
    assert disk_floor.floor_bytes_for(rate,.5) == round(rate * .5) * 8 + 2_000_000_000


@pytest.mark.requires_ota_backend
def test_disk_check_uses_selected_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("CELLSCAN_CAPTURE_BACKEND","uhd")
    with pytest.raises(disk_floor.DiskFloorError):
        disk_floor.check_before_capture(tmp_path,1.92e6,10,what="GSM",technology="gsm",
                                        free_bytes=lambda path: 3_000_000_000)
    disk_floor.check_before_capture(tmp_path,1.92e6,10,what="GSM",technology="gsm",backend="ota",
                                    free_bytes=lambda path: 3_000_000_000)
