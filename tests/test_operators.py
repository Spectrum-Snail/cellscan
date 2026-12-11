# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/model/operators.py -- docs/REPORTING.md §3."""

from __future__ import annotations

from cellscan.model.operators import load_operators, render_operator_name


def _write(tmp_path, text):
    path = tmp_path / "operators.toml"
    path.write_text(text)
    return path


def test_known_plmn_resolves_verified_name(tmp_path):
    path = _write(
        tmp_path,
        '[meta]\nrevision = "2026-08-18"\n\n[plmn."001-02"]\nname = "Example Net A"\n'
        'country = "Examplestan"\nverified = true\n',
    )
    table = load_operators(path)
    name, verified = render_operator_name("001", "02", table)
    assert name == "Example Net A"
    assert verified is True


def test_unverified_flag_is_carried_through(tmp_path):
    path = _write(
        tmp_path,
        '[plmn."001-01"]\nname = "Example Net B"\nverified = false\n',
    )
    table = load_operators(path)
    _, verified = render_operator_name("001", "01", table)
    assert verified is False


def test_missing_entry_renders_raw_plmn_not_unknown(tmp_path):
    path = _write(tmp_path, '[plmn."001-01"]\nname = "Example Net B"\nverified = true\n')
    table = load_operators(path)
    name, verified = render_operator_name("001", "05", table)
    assert name == "001-05"
    assert verified is False


def test_mnc_leading_zero_is_a_different_network(tmp_path):
    path = _write(
        tmp_path,
        '[plmn."001-1"]\nname = "wrong-network"\nverified = true\n',
    )
    table = load_operators(path)
    name, verified = render_operator_name("001", "01", table)
    assert name == "001-01"  # "001-1" must not match "001-01"
    assert verified is False


def test_absent_file_is_not_an_error(tmp_path):
    table = load_operators(tmp_path / "does_not_exist.toml")
    name, verified = render_operator_name("001", "02", table)
    assert name == "001-02"
    assert verified is False
