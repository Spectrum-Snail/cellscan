# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for cellscan/capture/retention.py -- docs/REPORTING.md §5.

No hardware: real small files stand in for `.sigmf-data`/`.sigmf-meta`.
"""

from __future__ import annotations

import hashlib
import json

from cellscan.capture.retention import delete_all_iq, delete_iq, purge
from cellscan.capture.sigmf import read_capture_result


def _write_pair(tmp_path, stem: str, sample_count: int = 4):
    data_path = tmp_path / f"{stem}.sigmf-data"
    meta_path = tmp_path / f"{stem}.sigmf-meta"
    payload = b"\x00" * (sample_count * 8)
    data_path.write_bytes(payload)
    meta_path.write_text(json.dumps({
        "global": {
            "ota:actual_sample_rate_hz": 1920000.0,
            "ota:requested_sample_rate_hz": 1920000.0,
            "ota:actual_rate_verified": True,
            "ota:selected_decimation": "1 / 32",
            "ota:receiver_mode": "raw",
            "ota:sample_count": sample_count,
        },
        "captures": [{"core:datetime": "2026-08-18T09:00:00Z", "core:frequency": 1845000000.0}],
        "annotations": [{
            "ota:quality_passed": True, "ota:dropped_sample_count": 0, "ota:stream_unstable": False,
        }],
    }))
    return data_path, meta_path, payload


def test_delete_iq_removes_data_and_stamps_meta(tmp_path):
    data_path, meta_path, payload = _write_pair(tmp_path, "cap1")
    expected_hash = hashlib.sha256(payload).hexdigest()

    delete_iq(meta_path)

    assert not data_path.exists()
    stamped = json.loads(meta_path.read_text())
    assert stamped["global"]["cellscan:iq_deleted"] is True
    assert stamped["global"]["cellscan:iq_sha256"] == expected_hash
    assert stamped["global"]["cellscan:iq_bytes"] == len(payload)
    assert "cellscan:iq_deleted_at" in stamped["global"]


def test_delete_iq_is_a_noop_when_already_deleted(tmp_path):
    _, meta_path, _ = _write_pair(tmp_path, "cap1")
    delete_iq(meta_path)
    delete_iq(meta_path)  # must not raise


def test_stamped_meta_parses_without_interrupted_error(tmp_path):
    """docs/REPORTING.md §5: sigmf.py must not mistake a deliberate deletion
    for a SIGINT-truncated capture."""
    _, meta_path, _ = _write_pair(tmp_path, "cap1")
    delete_iq(meta_path)
    result = read_capture_result(meta_path)  # must not raise InterruptedCaptureError
    assert result.sample_count == 4


def test_delete_all_iq_covers_raw_and_resampled(tmp_path):
    _, meta_raw, payload_raw = _write_pair(tmp_path, "cap1")
    _, meta_rs, payload_rs = _write_pair(tmp_path, "cap1_rs3on4")
    freed = delete_all_iq([meta_raw, meta_rs])
    assert freed == len(payload_raw) + len(payload_rs)
    assert not (tmp_path / "cap1.sigmf-data").exists()
    assert not (tmp_path / "cap1_rs3on4.sigmf-data").exists()


def test_purge_sweeps_output_root(tmp_path):
    output_root = tmp_path / "ota_dataset"
    lte_dir = output_root / "raw_iq" / "lte"
    lte_dir.mkdir(parents=True)
    _, _, payload = _write_pair(lte_dir, "orphan1")
    _write_pair(lte_dir, "orphan2")

    files_deleted, bytes_freed = purge(output_root)

    assert files_deleted == 2
    assert bytes_freed == 2 * len(payload)
    assert list(lte_dir.glob("*.sigmf-data")) == []


def test_purge_skips_data_with_no_meta(tmp_path):
    output_root = tmp_path / "ota_dataset"
    lte_dir = output_root / "raw_iq" / "lte"
    lte_dir.mkdir(parents=True)
    (lte_dir / "orphan.sigmf-data").write_bytes(b"\x00" * 8)

    files_deleted, bytes_freed = purge(output_root)

    assert files_deleted == 0
    assert bytes_freed == 0
    assert (lte_dir / "orphan.sigmf-data").exists()


def test_unlink_failure_never_marks_deleted(tmp_path, monkeypatch):
    import pytest
    data, meta, _ = _write_pair(tmp_path, "fail")
    original = type(data).unlink
    def fail(self, *args, **kwargs):
        if self == data:
            raise PermissionError("injected")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(type(data), "unlink", fail)
    with pytest.raises(PermissionError):
        delete_iq(meta)
    assert data.exists()
    glob = json.loads(meta.read_text())["global"]
    assert not glob.get("cellscan:iq_deleted", False)
    assert "cellscan:iq_delete_pending" in glob


def test_purge_recovers_post_unlink_failure_and_respects_refusal(tmp_path, monkeypatch):
    import pytest
    from cellscan.capture import retention
    data, meta, _ = _write_pair(tmp_path, "recover")
    write = retention._write_meta_atomic
    n = 0
    def fail_second(path, raw):
        nonlocal n
        n += 1
        if n == 2:
            raise OSError("injected")
        return write(path, raw)
    monkeypatch.setattr(retention, "_write_meta_atomic", fail_second)
    with pytest.raises(OSError):
        delete_iq(meta)
    assert not data.exists()
    assert not json.loads(meta.read_text())["global"].get("cellscan:iq_deleted", False)
    monkeypatch.setattr(retention, "_write_meta_atomic", write)
    assert purge(tmp_path, refuse=lambda _: "protected") == (0, 0)
    assert not json.loads(meta.read_text())["global"].get("cellscan:iq_deleted", False)
    assert purge(tmp_path) == (0, 0)
    assert json.loads(meta.read_text())["global"]["cellscan:iq_deleted"] is True


def test_changed_data_is_not_deleted_under_pending_record(tmp_path, monkeypatch):
    import pytest
    data, meta, _ = _write_pair(tmp_path, "changed")
    original = type(data).unlink
    def fail(self, *args, **kwargs):
        if self == data:
            raise PermissionError("injected")
        return original(self, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(type(data), "unlink", fail)
        with pytest.raises(PermissionError):
            delete_iq(meta)
    data.write_bytes(b"new samples")
    with pytest.raises(RuntimeError, match="changed"):
        delete_iq(meta)
    assert data.read_bytes() == b"new samples"


def test_missing_pair_is_noop(tmp_path):
    delete_iq(tmp_path / "missing.sigmf-meta")


def test_symlink_deletion_keeps_source(tmp_path):
    import pytest
    data, meta, _ = _write_pair(tmp_path, "link")
    source = tmp_path / "source.iq"
    source.write_bytes(b"sensitive recording")
    data.unlink()
    try:
        data.symlink_to(source)
    except OSError:
        pytest.skip("symlink creation unavailable")
    delete_iq(meta)
    assert not data.exists()
    assert source.read_bytes() == b"sensitive recording"


def test_concurrent_deletions_count_only_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    data, meta, payload = _write_pair(tmp_path, "concurrent")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(delete_iq, [meta] * 4))
    assert results.count(len(payload)) == 1
    assert results.count(None) == 3
    assert not data.exists()


def test_cli_purge_finishes_pending_deletion(tmp_path, monkeypatch):
    import pytest
    from cellscan.capture import retention
    from cellscan.cli import main
    data, meta, _ = _write_pair(tmp_path, "cli_pending")
    write = retention._write_meta_atomic
    calls = 0
    def fail_second(path, raw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected")
        return write(path, raw)
    monkeypatch.setattr(retention, "_write_meta_atomic", fail_second)
    with pytest.raises(OSError):
        delete_iq(meta)
    monkeypatch.setattr(retention, "_write_meta_atomic", write)
    assert not data.exists()
    assert main(["purge", "--output-root", str(tmp_path)]) == 0
    assert json.loads(meta.read_text())["global"]["cellscan:iq_deleted"] is True


def test_purge_skips_unrelated_bad_or_protected_metadata(tmp_path, monkeypatch):
    (tmp_path / "bad.sigmf-meta").write_text("not json")
    protected = tmp_path / "protected.sigmf-meta"
    protected.write_text("not json")
    original = type(protected).read_text
    def check(self, *args, **kwargs):
        if self == protected:
            raise AssertionError("protected metadata was read")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(type(protected), "read_text", check)
    assert purge(tmp_path, refuse=lambda path: "protected" if path.stem == "protected" else None) == (0, 0)


def test_replaced_same_bytes_under_pending_record_are_not_deleted(tmp_path, monkeypatch):
    import os
    import pytest
    data, meta, payload = _write_pair(tmp_path, "replaced")
    original = type(data).unlink
    def fail(self, *args, **kwargs):
        if self == data:
            raise PermissionError("injected")
        return original(self, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(type(data), "unlink", fail)
        with pytest.raises(PermissionError):
            delete_iq(meta)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(payload)
    os.replace(replacement, data)
    with pytest.raises(RuntimeError, match="changed"):
        delete_iq(meta)
    assert data.read_bytes() == payload
