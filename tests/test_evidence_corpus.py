# SPDX-License-Identifier: AGPL-3.0-or-later
"""M23A evidence corpus manifest, verifier and build tool. No hardware, no real corpus."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from cellscan.evidence_corpus import (
    MANIFEST_NAME,
    ManifestError,
    evidence_corpus_root,
    load_manifest,
    sha256_file,
    verify_manifest,
)

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "evidence_corpus.py"
_spec = importlib.util.spec_from_file_location("evidence_corpus_tool", _TOOL)
assert _spec and _spec.loader
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

SWEEP = "SWEEP_T"


def _make_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    raw = repo / "ota_dataset" / "raw_iq" / "lte"
    raw.mkdir(parents=True)
    (raw / f"{SWEEP}_a.sigmf-data").write_bytes(b"\x01\x02" * 64)
    (raw / f"{SWEEP}_a.sigmf-meta").write_text(json.dumps({
        "global": {"core:sample_rate": 1920000.0},
        "captures": [{"core:frequency": 800e6}],
    }))
    spec = {
        "schema_version": 1,
        "sweep_id": SWEEP,
        "entries": [{
            "capture_id": f"{SWEEP}_a",
            "original_data_path": f"ota_dataset/raw_iq/lte/{SWEEP}_a.sigmf-data",
            "corpus_subdir": "lte_dispatch",
            "role": "lte_dispatch",
            "technology": "lte",
            "centre_frequency_hz": 800e6,
            "sample_rate_hz": 1920000.0,
            "evidences": [{"kind": "review_claim", "ref": "x", "text": "t", "source": "s"}],
        }],
    }
    spec_dir = repo / "corpus"
    spec_dir.mkdir()
    (spec_dir / "corpus_spec.json").write_text(json.dumps(spec))
    return repo, spec_dir


def _built(tmp_path: Path) -> tuple[Path, Path]:
    repo, corpus = _make_repo(tmp_path)
    spec = tool.load_spec(corpus / "corpus_spec.json")
    tool.build(spec, corpus, repo)
    return repo, corpus


def test_root_is_outside_scoped_dirs() -> None:
    root = evidence_corpus_root()
    assert root.name == "evidence_corpus"
    assert "survey_out" not in root.parts and "ota_dataset" not in root.parts


def test_clean_manifest_verifies(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    assert verify_manifest(corpus) == []
    assert len(load_manifest(corpus).rows) == 2


def test_hash_mismatch_names_file(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    target = corpus / "lte_dispatch" / f"{SWEEP}_a.sigmf-meta"
    raw = bytearray(target.read_bytes())
    raw[0:1] = b"["  # same size, different content
    target.write_bytes(bytes(raw))
    problems = verify_manifest(corpus)
    assert any("HASH MISMATCH" in p and "sigmf-meta" in p for p in problems)


def test_size_mismatch(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    meta = corpus / "lte_dispatch" / f"{SWEEP}_a.sigmf-meta"
    meta.write_bytes(meta.read_bytes() + b" ")
    assert any("SIZE MISMATCH" in p for p in verify_manifest(corpus))


def test_listed_but_missing(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    meta = corpus / "lte_dispatch" / f"{SWEEP}_a.sigmf-meta"
    meta.unlink()
    assert any("MISSING" in p and "sigmf-meta" in p for p in verify_manifest(corpus))


def test_unlisted_extra_file(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    (corpus / "lte_dispatch" / "stray.bin").write_bytes(b"x")
    assert any("UNLISTED" in p and "stray.bin" in p for p in verify_manifest(corpus))


def test_malformed_manifest(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    (corpus / MANIFEST_NAME).write_text("{not json")
    problems = verify_manifest(corpus)
    assert len(problems) == 1 and "MALFORMED MANIFEST" in problems[0]
    (corpus / MANIFEST_NAME).write_text(json.dumps({"schema_version": 1, "rows": []}))
    assert "MALFORMED MANIFEST" in verify_manifest(corpus)[0]
    with pytest.raises(ManifestError):
        load_manifest(corpus)


def test_data_hardlink_meta_copy(tmp_path: Path) -> None:
    repo, corpus = _built(tmp_path)
    orig_d = repo / "ota_dataset/raw_iq/lte" / f"{SWEEP}_a.sigmf-data"
    orig_m = orig_d.with_suffix(".sigmf-meta")
    new_d = corpus / "lte_dispatch" / orig_d.name
    new_m = corpus / "lte_dispatch" / orig_m.name
    assert os.stat(new_d).st_ino == os.stat(orig_d).st_ino
    assert os.stat(orig_d).st_nlink == 2
    assert os.stat(new_m).st_ino != os.stat(orig_m).st_ino
    assert sha256_file(new_m) == sha256_file(orig_m)


def test_build_idempotent_and_refuses_overwrite(tmp_path: Path) -> None:
    repo, corpus = _built(tmp_path)
    spec = tool.load_spec(corpus / "corpus_spec.json")
    tool.build(spec, corpus, repo)  # already-correct destination accepted
    assert verify_manifest(corpus) == []
    meta = corpus / "lte_dispatch" / f"{SWEEP}_a.sigmf-meta"
    meta.write_text("different")
    with pytest.raises(tool.BuildError):
        tool.build(spec, corpus, repo)
    assert meta.read_text() == "different"  # not overwritten


def test_build_refuses_non_link_data_destination(tmp_path: Path) -> None:
    repo, corpus = _make_repo(tmp_path)
    dst = corpus / "lte_dispatch"
    dst.mkdir()
    (dst / f"{SWEEP}_a.sigmf-data").write_bytes(b"copy, not a link")
    with pytest.raises(tool.BuildError):
        tool.build(tool.load_spec(corpus / "corpus_spec.json"), corpus, repo)


def test_cli_verify_exit_codes(tmp_path: Path) -> None:
    _, corpus = _built(tmp_path)
    assert tool.main(["verify", "--corpus-dir", str(corpus)]) == 0
    meta = corpus / "lte_dispatch" / f"{SWEEP}_a.sigmf-meta"
    meta.write_bytes(meta.read_bytes() + b" ")
    assert tool.main(["verify", "--corpus-dir", str(corpus)]) == 1


def test_hash_originals_format(tmp_path: Path) -> None:
    repo, corpus = _make_repo(tmp_path)
    out = tmp_path / "before.sha256"
    n = tool.hash_originals(tool.load_spec(corpus / "corpus_spec.json"), out, repo)
    assert n == 2
    first = out.read_text().splitlines()[0]
    digest, path = first.split("  ")
    assert len(digest) == 64 and path.startswith("ota_dataset/raw_iq/lte/")
    assert out.with_name("before.sizes.tsv").read_text().startswith("path\tbytes")


# --- a second corpus beside the M23A one (M28) -------------------------------


def test_second_corpus_with_null_technology_builds_verifies_and_is_guarded(tmp_path: Path) -> None:
    """A negative-control capture (technology null) in a second corpus directory
    builds and verifies on its own, and a retained-IQ deletion aimed at its
    corpus path is refused because it lies under the shared corpus root."""
    from cellscan.survey.retained_iq import delete_retained_iq

    repo = tmp_path / "repo"
    raw = repo / "ota_dataset" / "raw_iq" / "nr5g"
    raw.mkdir(parents=True)
    (raw / "M28_ctl.sigmf-data").write_bytes(b"\x03\x04" * 64)
    (raw / "M28_ctl.sigmf-meta").write_text(json.dumps({
        "global": {"core:sample_rate": 15360000.0},
        "captures": [{"core:frequency": 2182.75e6}],
    }))
    root = tmp_path / "evidence_corpus"
    second = root / "NR_M28_T"
    second.mkdir(parents=True)
    other = root / "SWEEP_OTHER"
    other.mkdir()
    spec = {"schema_version": 1, "sweep_id": "NR_M28_T", "entries": [{
        "capture_id": "M28_ctl",
        "original_data_path": "ota_dataset/raw_iq/nr5g/M28_ctl.sigmf-data",
        "corpus_subdir": "captures", "role": "negative_control_empty_spectrum",
        "technology": None, "centre_frequency_hz": 2182.75e6, "sample_rate_hz": 15360000.0,
        "evidences": [{"kind": "m28_capture", "ref": "r", "text": "t", "source": "s"}],
    }]}
    (second / "corpus_spec.json").write_text(json.dumps(spec))
    tool.build(tool.load_spec(second / "corpus_spec.json"), second, repo)
    assert verify_manifest(second) == []
    assert load_manifest(second).rows[0].technology is None

    victim = second / "captures" / "M28_ctl.sigmf-data"
    output_root = tmp_path / "survey_out_like"
    (output_root / "classify" / "raw_iq" / "ambiguous").mkdir(parents=True)
    result = delete_retained_iq(output_root, [str(victim)], corpus_root=root)
    assert result.deleted == () and len(result.refused) == 1
    assert victim.is_file()
