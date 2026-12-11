# SPDX-License-Identifier: AGPL-3.0-or-later
"""Portable temperature and power preflight readers, with fake sysfs trees."""

from pathlib import Path

import pytest

from cellscan.survey import thermal as th


def _sensor(root: Path, name: str, sensors: list[tuple[str, int]]) -> None:
    root.mkdir()
    (root / "name").write_text(name)
    for index, (label, milli) in enumerate(sensors, 1):
        (root / f"temp{index}_input").write_text(str(milli))
        if label:
            (root / f"temp{index}_label").write_text(label)


@pytest.mark.parametrize("name", [th.K10TEMP_NAME, th.ZENPOWER_NAME])
@pytest.mark.parametrize("sensors, expected", [
    ([("Tdie", 45000), ("Tctl", 55000), ("", 90000)], 55.0),
    ([("Tdie", 45000), ("", 90000)], 45.0),
    ([("", 45000), ("", 90000)], 90.0),
])
def test_amd_temperature(tmp_path, name, sensors, expected):
    _sensor(tmp_path / "hwmon0", name, sensors)
    assert th.read_package_temp_c(str(tmp_path / "hwmon*")) == expected


@pytest.mark.parametrize("label", ["Package id 0", "Core 0"])
def test_coretemp_preferred(tmp_path, label):
    _sensor(tmp_path / "hwmon0", th.K10TEMP_NAME, [("Tctl", 80000)])
    _sensor(tmp_path / "hwmon1", th.CORETEMP_NAME, [(label, 42000)])
    assert th.read_package_temp_c(str(tmp_path / "hwmon*")) == 42.0


def test_missing_rapl_is_recorded_and_warned(tmp_path, caplog):
    readers = th.Readers(
        rapl_limits_w=lambda: (None, None), rapl_present=lambda: False,
        package_temp_c=lambda: 40.0, free_disk_gb=lambda path: 100.0,
    )
    with caplog.at_level("WARNING"):
        result = th.run_preflight(tmp_path, th.PreflightOptions(), readers)
    assert result.ok and len(result.overridden) == 1
    assert "no RAPL power-capping interface exists on this host so PL1 was not checked" in result.overridden[0]
    assert any(r.levelname == "WARNING" and result.overridden[0] in r.message for r in caplog.records)


def test_rapl_presence_and_unreadable_limits(tmp_path, monkeypatch):
    rapl = tmp_path / "intel-rapl:0"
    assert not th.read_rapl_present(rapl)
    rapl.mkdir()
    assert th.read_rapl_present(rapl)
    original = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path.parent == rapl:
            raise PermissionError("unreadable RAPL")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    pl1, pl2 = th.read_rapl_limits_w(rapl)
    readings = th.PreflightReadings(pl1, pl2, 40.0, 100.0, str(tmp_path), rapl_present=True)
    result = th.evaluate_preflight(readings, th.PreflightOptions())
    assert not result.ok and not result.overridden
    assert result.refusals == [th._power_message(readings, th.DEFAULT_MAX_PL1_W)]
    assert "cannot read the RAPL package power limit" in result.refusals[0]


def test_pl1_refusal_is_host_neutral():
    readings = th.PreflightReadings(253.0, 253.0, 40.0, 100.0, ".")
    result = th.evaluate_preflight(readings, th.PreflightOptions())
    assert not result.ok
    assert "and many coolers cannot sustain an uncapped package power for that long" in result.refusals[0]
