# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI Stage 5 — retained survey tile IQ (docs/ARCHITECTURE.md D33).

No hardware. Every case below builds its own fake `ota_dataset` tree; nothing
here can see, let alone delete, the repository's real `raw_iq/`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cellscan.survey.retained_iq import (
    SURVEY_LABEL,
    delete_retained_iq,
    list_retained_iq,
    retained_iq_dir,
    sweep_id_from_iq_name,
)


def _root(tmp_path: Path, *names: str, size: int = 16) -> Path:
    directory = tmp_path / "raw_iq" / SURVEY_LABEL
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"\0" * size)
    return tmp_path


# --- filename attribution ---------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("SWEEP_00000101T000000Z_t005.sigmf-data", "SWEEP_00000101T000000Z"),
        ("SWEEP_00000101T010000Z_MAXHOLD_t027.sigmf-data", "SWEEP_00000101T010000Z_MAXHOLD"),
        ("SYNTH_1_t000.sigmf-data", "SYNTH_1"),
        # Not a guess when the shape is unfamiliar (CLAUDE.md rule 8).
        ("something_else.sigmf-data", None),
        ("_t005.sigmf-data", None),
        ("SWEEP_tXYZ.sigmf-data", None),
    ],
)
def test_sweep_id_is_parsed_or_reported_as_unknown(name, expected):
    assert sweep_id_from_iq_name(name) == expected


# --- listing ----------------------------------------------------------------


def test_listing_a_missing_directory_is_empty_with_a_reason(tmp_path):
    listing = list_retained_iq(tmp_path)
    assert listing.files == ()
    assert listing.total_bytes == 0
    assert listing.reason is not None


def test_listing_reports_size_sweep_and_total(tmp_path):
    root = _root(tmp_path, "S1_t000.sigmf-data", "S2_t001.sigmf-data", size=100)
    listing = list_retained_iq(root)
    assert {f.name for f in listing.files} == {"S1_t000.sigmf-data", "S2_t001.sigmf-data"}
    assert listing.total_bytes == 200
    assert {f.sweep_id for f in listing.files} == {"S1", "S2"}
    assert all(f.modified_utc.endswith("+00:00") for f in listing.files)


def test_listing_ignores_metadata_and_other_labels(tmp_path):
    root = _root(tmp_path, "S1_t000.sigmf-data")
    (root / "raw_iq" / SURVEY_LABEL / "S1_t000.sigmf-meta").write_text("{}")
    lte = root / "raw_iq" / "lte"
    lte.mkdir(parents=True)
    (lte / "KEEPME_t000.sigmf-data").write_bytes(b"\0" * 99)

    listing = list_retained_iq(root)
    assert [f.name for f in listing.files] == ["S1_t000.sigmf-data"]


# --- deletion ---------------------------------------------------------------


def test_delete_all_listed(tmp_path):
    root = _root(tmp_path, "S1_t000.sigmf-data", "S1_t001.sigmf-data", size=50)
    result = delete_retained_iq(root)
    assert len(result.deleted) == 2
    assert result.freed_bytes == 100
    assert result.failed == () and result.refused == ()
    assert list_retained_iq(root).files == ()


def test_delete_only_the_named_files(tmp_path):
    root = _root(tmp_path, "S1_t000.sigmf-data", "S2_t000.sigmf-data")
    keep = retained_iq_dir(root) / "S2_t000.sigmf-data"
    result = delete_retained_iq(root, [str(retained_iq_dir(root) / "S1_t000.sigmf-data")])
    assert len(result.deleted) == 1
    assert keep.is_file()


def test_deletion_refuses_anything_outside_the_survey_label(tmp_path):
    """The 23 GB of decoder IQ one directory over must be unreachable from
    here, by traversal or by an absolute path."""
    root = _root(tmp_path, "S1_t000.sigmf-data")
    lte = root / "raw_iq" / "lte"
    lte.mkdir(parents=True)
    victim = lte / "KEEPME_t000.sigmf-data"
    victim.write_bytes(b"\0" * 99)

    result = delete_retained_iq(root, [
        str(victim),
        "../lte/KEEPME_t000.sigmf-data",
        str(root / "raw_iq" / SURVEY_LABEL / "S1_t000.sigmf-meta"),
    ])
    assert result.deleted == ()
    assert len(result.refused) == 3
    assert victim.is_file()
    assert (retained_iq_dir(root) / "S1_t000.sigmf-data").is_file()


def test_deletion_refuses_a_running_sweeps_iq(tmp_path):
    """Deleting a live capture out from under the capture tool would corrupt the
    sweep in progress."""
    root = _root(tmp_path, "LIVE_t003.sigmf-data", "OLD_t000.sigmf-data")
    result = delete_retained_iq(root, protected_sweep_ids={"LIVE"})
    assert [Path(d).name for d in result.deleted] == ["OLD_t000.sigmf-data"]
    assert len(result.refused) == 1
    assert "still running" in result.refused[0]["reason"]
    assert (retained_iq_dir(root) / "LIVE_t003.sigmf-data").is_file()


def test_a_missing_file_is_reported_not_raised(tmp_path):
    root = _root(tmp_path, "S1_t000.sigmf-data")
    ghost = str(retained_iq_dir(root) / "GONE_t000.sigmf-data")
    result = delete_retained_iq(root, [ghost])
    assert result.deleted == ()
    assert len(result.failed) == 1
    assert result.failed[0]["path"] == ghost


def test_nothing_in_this_module_deletes_without_being_asked(tmp_path):
    """CLAUDE.md rule 10: no automatic retention pass. Listing must never
    remove anything, and there is no scheduled or on-exit variant."""
    root = _root(tmp_path, "S1_t000.sigmf-data")
    for _ in range(3):
        list_retained_iq(root)
    assert (retained_iq_dir(root) / "S1_t000.sigmf-data").is_file()

    source = Path("cellscan/survey/retained_iq.py").read_text()
    assert "shutil.rmtree" not in source
    assert source.count(".unlink()") == 1   # one deletion site, in delete_retained_iq


def test_retained_iq_label_matches_the_sweep_tool():
    """The two constants must never drift apart -- a mismatch would point
    this dialog at a directory no sweep writes to."""
    from tools.survey_sweep import SURVEY_LABEL as SWEEP_LABEL

    assert SURVEY_LABEL == SWEEP_LABEL


# --- the sweep tool's own post-sweep scan -----------------------------------


def test_gate_0_still_fails_on_this_sweeps_own_surviving_iq(tmp_path):
    """Unchanged and deliberately so: the invariant Gate 0 guarantees is
    that *this* sweep deleted *its own* IQ (docs/SURVEY.md §1.9)."""
    from tools.survey_sweep import classify_survivors

    root = _root(tmp_path, "MYSWEEP_t003.sigmf-data")
    own, retained = classify_survivors(root, "MYSWEEP")
    assert [p.name for p in own] == ["MYSWEEP_t003.sigmf-data"]
    assert retained == []


def test_an_earlier_sweeps_iq_is_reported_not_fatal(tmp_path):
    """GUI Stage 5: the file is named, sized and attributed, and it is not
    this sweep's failure."""
    from tools.survey_sweep import classify_survivors

    root = _root(tmp_path, "OLDSWEEP_t005.sigmf-data", size=321)
    own, retained = classify_survivors(root, "MYSWEEP")
    assert own == []
    assert len(retained) == 1
    assert retained[0]["sweep_id"] == "OLDSWEEP"
    assert retained[0]["size_bytes"] == 321
    # ...and reporting it did not delete it.
    assert (retained_iq_dir(root) / "OLDSWEEP_t005.sigmf-data").is_file()


def test_both_kinds_at_once_are_kept_apart(tmp_path):
    from tools.survey_sweep import classify_survivors

    root = _root(tmp_path, "MYSWEEP_t001.sigmf-data", "OLDSWEEP_t005.sigmf-data")
    own, retained = classify_survivors(root, "MYSWEEP")
    assert [p.name for p in own] == ["MYSWEEP_t001.sigmf-data"]
    assert [r["name"] for r in retained] == ["OLDSWEEP_t005.sigmf-data"]


# --- the evidence corpus is never deletable from here (M23A criterion 3) -----


def _corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "evidence_corpus"
    corpus.mkdir()
    victim = corpus / "KEEP_t000.sigmf-data"
    victim.write_bytes(b"corpus-bytes")
    return corpus, victim


def test_deletion_refuses_an_absolute_path_inside_the_corpus(tmp_path):
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    result = delete_retained_iq(root, [str(victim)], corpus_root=corpus)
    assert result.deleted == ()
    assert len(result.refused) == 1
    assert "inside the evidence corpus" in result.refused[0]["reason"]
    assert victim.read_bytes() == b"corpus-bytes"


def test_deletion_refuses_a_dotdot_traversal_into_the_corpus(tmp_path):
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    rel = "../../../evidence_corpus/KEEP_t000.sigmf-data"
    assert (retained_iq_dir(root) / rel).resolve() == victim.resolve()
    result = delete_retained_iq(
        root, [rel, str(retained_iq_dir(root) / rel)], corpus_root=corpus
    )
    assert result.deleted == ()
    assert len(result.refused) == 2
    assert all("evidence corpus" in r["reason"] for r in result.refused)
    assert all("traverses" in r["reason"] for r in result.refused)
    assert victim.read_bytes() == b"corpus-bytes"


def test_deletion_refuses_a_symlink_to_a_corpus_file(tmp_path):
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    link = retained_iq_dir(root) / "LINK_t000.sigmf-data"
    link.symlink_to(victim)
    result = delete_retained_iq(root, [str(link)], corpus_root=corpus)
    assert result.deleted == ()
    assert "symlink into the evidence corpus" in result.refused[0]["reason"]
    assert link.is_symlink()
    assert victim.read_bytes() == b"corpus-bytes"


def test_deletion_refuses_through_a_symlinked_directory_component(tmp_path):
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    linkdir = retained_iq_dir(root) / "sub"
    linkdir.symlink_to(corpus, target_is_directory=True)
    result = delete_retained_iq(
        root, [str(linkdir / victim.name)], corpus_root=corpus
    )
    assert result.deleted == ()
    assert "symlink into the evidence corpus" in result.refused[0]["reason"]
    assert victim.read_bytes() == b"corpus-bytes"


def test_a_symlink_not_into_the_corpus_is_refused_and_its_target_survives(tmp_path):
    root = _root(tmp_path / "ds", "REAL_t000.sigmf-data")
    corpus, _ = _corpus(tmp_path)
    real = retained_iq_dir(root) / "REAL_t000.sigmf-data"
    link = retained_iq_dir(root) / "LINK_t001.sigmf-data"
    link.symlink_to(real)
    result = delete_retained_iq(root, [str(link)], corpus_root=corpus)
    assert result.deleted == ()
    assert "symlink" in result.refused[0]["reason"]
    assert link.is_symlink() and real.is_file()


def test_mixed_request_deletes_the_legitimate_file_only(tmp_path):
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    good = retained_iq_dir(root) / "S1_t000.sigmf-data"
    result = delete_retained_iq(root, [str(victim), str(good)], corpus_root=corpus)
    assert [Path(d).name for d in result.deleted] == ["S1_t000.sigmf-data"]
    assert len(result.refused) == 1
    assert "evidence corpus" in result.refused[0]["reason"]
    assert victim.read_bytes() == b"corpus-bytes"


def test_delete_all_never_touches_a_listed_corpus_link(tmp_path):
    """Defence in depth for `paths is None`."""
    root = _root(tmp_path / "ds", "S1_t000.sigmf-data")
    corpus, victim = _corpus(tmp_path)
    link = retained_iq_dir(root) / "LINK_t000.sigmf-data"
    link.symlink_to(victim)
    result = delete_retained_iq(root, corpus_root=corpus)
    assert [Path(d).name for d in result.deleted] == ["S1_t000.sigmf-data"]
    assert "evidence corpus" in result.refused[0]["reason"]
    assert link.is_symlink()
    assert victim.read_bytes() == b"corpus-bytes"


def test_a_hard_link_may_be_unlinked_and_the_corpus_copy_keeps_its_content(tmp_path):
    """Intended corpus mechanism: the corpus shares bytes with retained IQ by
    hard link, so unlinking the raw_iq name frees no data and cannot damage
    the corpus copy."""
    root = _root(tmp_path / "ds")
    corpus, victim = _corpus(tmp_path)
    hard = retained_iq_dir(root) / "HARD_t000.sigmf-data"
    os.link(victim, hard)
    result = delete_retained_iq(root, [str(hard)], corpus_root=corpus)
    assert [Path(d).name for d in result.deleted] == ["HARD_t000.sigmf-data"]
    assert not hard.exists()
    assert victim.read_bytes() == b"corpus-bytes"


def test_the_default_corpus_root_is_evidence_corpus_root(tmp_path, monkeypatch):
    evidence = pytest.importorskip("cellscan.evidence_corpus")
    corpus, victim = _corpus(tmp_path)
    monkeypatch.setattr(evidence, "evidence_corpus_root", lambda: corpus)
    root = _root(tmp_path / "ds")
    result = delete_retained_iq(root, [str(victim)])
    assert result.deleted == ()
    assert "inside the evidence corpus" in result.refused[0]["reason"]
    assert victim.read_bytes() == b"corpus-bytes"


# --- M24: corpus guard shared with purge; run-record protection ------------------


def test_delete_retained_iq_uses_the_protection_reason_given(tmp_path):
    root = _root(tmp_path, "LIVE1_t000.sigmf-data", "OLD_t000.sigmf-data")
    result = delete_retained_iq(
        root, None, corpus_root=tmp_path / "no_corpus",
        protected_sweep_ids={"LIVE1"},
        protected_reasons={"LIVE1": "run record is unknown (cannot read /proc)"},
    )
    assert [Path(p).name for p in result.deleted] == ["OLD_t000.sigmf-data"]
    assert result.refused[0]["reason"] == "run record is unknown (cannot read /proc)"
    assert (retained_iq_dir(root) / "LIVE1_t000.sigmf-data").exists()


def test_corpus_refusal_reason_matches_the_three_cases(tmp_path):
    from cellscan.survey.retained_iq import corpus_refusal_reason

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    real = corpus / "a.sigmf-data"
    real.write_bytes(b"x")
    link = tmp_path / "link.sigmf-data"
    link.symlink_to(real)
    corp = corpus.resolve()
    assert "inside the evidence corpus" in corpus_refusal_reason(real, real.resolve(), corp, real.parts)
    assert "symlink into the evidence corpus" in corpus_refusal_reason(link, link.resolve(), corp, link.parts)
    assert "traverses" in corpus_refusal_reason(
        tmp_path / "x" / ".." / "corpus" / "a.sigmf-data", real.resolve(), corp,
        (tmp_path / "x" / ".." / "corpus" / "a.sigmf-data").parts,
    )
    outside = tmp_path / "other.sigmf-data"
    outside.write_bytes(b"x")
    assert corpus_refusal_reason(outside, outside.resolve(), corp, outside.parts) is None


# --- M24: `cellscan purge` guard ------------------------------------------------------


def _meta(data: Path) -> None:
    data.with_suffix(".sigmf-meta").write_text('{"global": {}}')


def _iq(path: Path, content: bytes = b"iq") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    _meta(path)
    return path


def test_purge_refuses_corpus_files_and_still_purges_ordinary_ones(tmp_path, caplog):
    from cellscan import cli

    corpus = tmp_path / "evidence_corpus"
    kept = _iq(corpus / "lte" / "evidence.sigmf-data")
    ordinary = _iq(tmp_path / "ota_dataset" / "raw_iq" / "lte" / "plain.sigmf-data")
    refuse = cli._purge_refusal(corpus_root=corpus, survey_out_root=None)

    from cellscan.capture.retention import purge
    refused: list = []
    # output root is the "repository root" containing the corpus
    deleted, _ = purge(tmp_path, refuse=refuse, refused_out=refused)

    assert kept.exists() and not ordinary.exists()
    assert deleted == 1
    assert [p for p, _r in refused] == [kept]
    assert "evidence corpus" in refused[0][1]
    assert "REFUSED" in caplog.text


def test_purge_refuses_when_the_output_root_is_the_corpus_itself(tmp_path):
    from cellscan import cli
    from cellscan.capture.retention import purge

    corpus = tmp_path / "evidence_corpus"
    kept = _iq(corpus / "a.sigmf-data")
    deleted, freed = purge(corpus, refuse=cli._purge_refusal(corpus_root=corpus))
    assert (deleted, freed) == (0, 0) and kept.exists()


def test_purge_refuses_a_symlink_into_the_corpus(tmp_path):
    from cellscan import cli
    from cellscan.capture.retention import purge

    corpus = tmp_path / "evidence_corpus"
    target = _iq(corpus / "a.sigmf-data")
    root = tmp_path / "ota_dataset"
    root.mkdir()
    (root / "alias.sigmf-data").symlink_to(target)
    _meta(root / "alias.sigmf-data")
    refused: list = []
    deleted, _ = purge(root, refuse=cli._purge_refusal(corpus_root=corpus), refused_out=refused)
    assert deleted == 0 and target.exists() and (root / "alias.sigmf-data").is_symlink()
    assert "symlink into the evidence corpus" in refused[0][1]


def test_run_purge_applies_the_corpus_guard_end_to_end(tmp_path, monkeypatch):
    import argparse

    from cellscan import cli
    import cellscan.evidence_corpus as ec

    corpus = tmp_path / "evidence_corpus"
    kept = _iq(corpus / "a.sigmf-data")
    gone = _iq(tmp_path / "x" / "b.sigmf-data")
    monkeypatch.setattr(ec, "evidence_corpus_root", lambda: corpus)
    rc = cli._run_purge(argparse.Namespace(output_root=tmp_path, survey_out_root=None))
    assert rc == 0 and kept.exists() and not gone.exists()


def _live_run_json(sweep_dir: Path, sweep_id: str, *, pid: int) -> None:
    from datetime import UTC, datetime

    from cellscan.survey import run_record as rr

    sweep_dir.mkdir(parents=True, exist_ok=True)
    now = rr._utc_text(datetime.now(UTC))
    rec = rr.RunRecord(
        schema_version=1, sweep_id=sweep_id, pid=pid, start_ticks=rr.read_pid_start_ticks(pid) or 1,
        boot_id=rr.read_boot_id(), hostname=rr.socket.gethostname(), output_dir=str(sweep_dir),
        started_utc=now, heartbeat_utc=now, heartbeat_interval_s=5.0, stage="stageC_capture",
        state="running",
    )
    (sweep_dir / "run.json").write_text(__import__("json").dumps(rec.to_dict()))


def test_purge_skips_iq_of_a_live_run_by_ancestor_and_by_sweep_id(tmp_path):
    from cellscan import cli
    from cellscan.capture.retention import purge

    survey_out = tmp_path / "survey_out"
    _live_run_json(survey_out / "LIVE1", "LIVE1", pid=os.getpid())
    in_survey_out = _iq(survey_out / "LIVE1" / "classify" / "raw_iq" / "c0.sigmf-data")
    legacy = _iq(survey_out / "LEGACY" / "classify" / "raw_iq" / "c0.sigmf-data")
    tile = _iq(tmp_path / "ota_dataset" / "raw_iq" / "ambiguous" / "LIVE1_t003.sigmf-data")
    other_tile = _iq(tmp_path / "ota_dataset" / "raw_iq" / "ambiguous" / "OLD_t003.sigmf-data")

    refuse = cli._purge_refusal(corpus_root=tmp_path / "nocorpus", survey_out_root=survey_out)
    refused: list = []
    deleted, _ = purge(tmp_path, refuse=refuse, refused_out=refused)

    assert in_survey_out.exists() and tile.exists()
    assert not legacy.exists() and not other_tile.exists()      # no run.json: as before
    assert deleted == 2 and len(refused) == 2
    assert all("live" in r for _p, r in refused)


def test_purge_protects_an_unknown_liveness_run(tmp_path):
    from cellscan import cli
    from cellscan.capture.retention import purge

    survey_out = tmp_path / "survey_out"
    (survey_out / "BAD").mkdir(parents=True)
    (survey_out / "BAD" / "run.json").write_text("{corrupt")
    kept = _iq(survey_out / "BAD" / "classify" / "raw_iq" / "c0.sigmf-data")
    deleted, _ = purge(
        tmp_path, refuse=cli._purge_refusal(corpus_root=tmp_path / "nc", survey_out_root=survey_out),
    )
    assert deleted == 0 and kept.exists()
