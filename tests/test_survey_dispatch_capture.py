# SPDX-License-Identifier: AGPL-3.0-or-later
"""M18 -- two-phase LTE Stage E dispatch: offline MIB localization/preflight
on retained Stage C IQ (Phase 1), then one targeted hardware recapture at the
MIB-derived bandwidth (Phase 2).

docs/SURVEY.md §9V.1/§9V.9-10 found the 2.00 dB LTE gate does not localise:
a real carrier fires across several adjacent EARFCN raster points. Before
M18, `tools/survey_dispatch_capture.py` tried one real *hardware* recapture
per ragged member and stopped as soon as any member's `LtePlugin.decode()`
call returned a non-empty `reports` list -- which is always true, because
the real plugin returns exactly one `CellReport` per attempt, `unverified`
with no PCI when nothing was found, never `[]`. These tests cover the fix:
`localize_candidate` (mocked here; see tests/test_lte_localize.py for its
own unit tests) drives Phase 1 entirely offline against retained IQ, a real
MIB (`outcome == "cell_found"`) is what stops the member loop, and only the
winning member ever reaches a real hardware capture.

No hardware: `subprocess.Popen` is monkeypatched with the same fake
`--stdin-session` responder `tests/test_technology_session_pool.py` uses,
extended to echo the requested centre frequency and bandwidth back into the
capture's metadata / a recorded request log.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import tools.survey_dispatch_capture as dc

from cellscan.decoders import registry
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport
from cellscan.model.survey_finding import SurveyOutcome
from cellscan.survey.lte_localize import ConfirmedLteCarrier, LocalizationResult
from tests.test_technology_session_pool import WELL_FORMED_META, _FakeStdin, _FakeStdout
from tools.survey_dispatch_capture import (
    TechnologySessionPool,
    _cluster_lte_rows,
    _group_localized_lte_rows,
    _localization_from_cellsearch,
    _split_localized_lte_rows,
    dispatch_lte_cluster,
    dispatch_lte_localized_group,
)


@pytest.fixture(autouse=True)
def _restore_registry():
    before = dict(registry._REGISTRY)
    yield
    registry._REGISTRY.clear()
    registry._REGISTRY.update(before)


# ---------------------------------------------------------------------------
# _cluster_lte_rows -- pure grouping, unchanged by M18, no hardware
# ---------------------------------------------------------------------------


def _row(centre_hz: float, margin_db: float, capture_index: int = 0,
        block_span_hz: float = 2e6) -> dict:
    return {
        "capture_index": capture_index,
        "centre_hz": centre_hz,
        "technology": "lte",
        "outcome": "classified",
        "margin_db": margin_db,
        "runner_up": None,
        "runner_up_margin_db": None,
        "block_low_hz": centre_hz - block_span_hz / 2,
        "block_high_hz": centre_hz + block_span_hz / 2,
    }


def test_adjacent_earfcn_fires_within_gap_form_one_cluster():
    rows = [_row(1840.0e6, 2.1), _row(1840.1e6, 3.4), _row(1840.2e6, 2.9)]
    clusters = _cluster_lte_rows(rows, gap_hz=500_000.0)
    assert len(clusters) == 1
    assert len(clusters[0]) == 3


def test_fires_beyond_the_gap_form_separate_clusters():
    rows = [_row(1840.0e6, 2.1), _row(801.0e6, 3.0)]
    clusters = _cluster_lte_rows(rows, gap_hz=500_000.0)
    assert len(clusters) == 2


def test_empty_input_produces_no_clusters():
    assert _cluster_lte_rows([], gap_hz=500_000.0) == []


def test_duplicate_centre_from_two_captures_is_not_dropped():
    rows = [_row(1840.0e6, 2.1, capture_index=0), _row(1840.0e6, 3.0, capture_index=5)]
    clusters = _cluster_lte_rows(rows, gap_hz=500_000.0)
    assert len(clusters) == 1
    assert len(clusters[0]) == 2
    assert {m["capture_index"] for m in clusters[0]} == {0, 5}


# ---------------------------------------------------------------------------
# dispatch_lte_cluster -- real hardware path (Phase 2), no real hardware
# ---------------------------------------------------------------------------


class _FreqEchoingPopen:
    """Like test_technology_session_pool.py's _FakePopen, but stamps the
    *requested* centre frequency into the returned metadata instead of a
    fixed constant, and records every request's full JSON line, so a test
    can see exactly what bandwidth/centre Phase 2 actually asked for."""

    def __init__(self, technology: str, output_root: Path, log: list[dict]):
        self.stdin = _FakeStdin(self)
        self.stdout = _FakeStdout()
        self.returncode = None
        self._technology = technology
        self._output_root = output_root
        self._log = log

    def _handle_line(self, line):
        request = json.loads(line)
        self._log.append(request)
        base = self._output_root / "raw_iq" / self._technology / request["capture_id"]
        base.parent.mkdir(parents=True, exist_ok=True)
        meta = json.loads(json.dumps(WELL_FORMED_META))
        meta["captures"][0]["core:frequency"] = request["center_freq_hz"]
        base.with_suffix(".sigmf-meta").write_text(json.dumps(meta))
        base.with_suffix(".sigmf-data").write_bytes(b"\x00" * 800)
        self.stdout._push({"capture_id": request["capture_id"], "status": "ok", "error": None})

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.returncode = -9


def _report(centre_freq_hz: float, *, confidence: str = "partial", pci: int | None = 6) -> CellReport:
    return CellReport(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc="2026-09-06T10:00:00Z",
        centre_freq_hz=centre_freq_hz,
        bandwidth_hz=15e6,
        arfcn=1444,
        band=3,
        cell_id="0x0069015" if pci is not None else None,
        pci=pci,
        plmn=None,
        tac_lac=None,
        rssi_dbm=None,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder="test",
        source="sigmf:cap",
        confidence=confidence,
        extra={},
    )


class _FakeLtePlugin:
    """Matches the real `LtePlugin`: `decode()` always returns exactly one
    `CellReport`, `confidence="unverified"` with `pci=None` when the
    requested centre isn't the one this fake considers a hit -- never `[]`.
    This is the assumption the pre-M18 dispatch loop got wrong (it treated
    any non-empty `reports` as success), and every test below that reaches
    Phase 2 exercises it.
    """

    technology = "lte"

    def __init__(self, success_hz: float | None):
        self._success_hz = success_hz
        self.decoded_centres_hz: list[float] = []
        self.decoded_bandwidths_hz: list[float] = []

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        # The real plugin's bandwidth -> rate map: a fixed 1.92 MS/s against a
        # 10 MHz capture is a request the OTA capture tool rejects with exit 2, and
        # Stage E now caps --bandwidth to the rate's passband rather than
        # sending it (2026-09-18 stabilization).
        from cellscan.decoders.lte.plugin import LtePlugin
        return LtePlugin().required_sample_rate(bandwidth_hz)

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return 20.0

    def decode(self, capture) -> list[CellReport]:
        self.decoded_centres_hz.append(capture.actual_centre_hz)
        if self._success_hz is not None and capture.actual_centre_hz == self._success_hz:
            return [_report(capture.actual_centre_hz)]
        return [CellReport(
            schema_version=SCHEMA_VERSION, technology="lte",
            timestamp_utc="2026-09-06T10:00:00Z", centre_freq_hz=capture.actual_centre_hz,
            bandwidth_hz=None, arfcn=None, band=None, cell_id=None, pci=None, plmn=None,
            tac_lac=None, rssi_dbm=None, rsrp_dbm=None, rsrq_db=None, snr_db=None,
            decoder="test", source="sigmf:cap", confidence="unverified", extra={},
        )]


@pytest.fixture
def fake_popen(tmp_path, monkeypatch):
    captured: list[dict] = []

    def fake_popen(command, **kwargs):
        label = command[command.index("--label") + 1]
        return _FreqEchoingPopen(label, tmp_path, captured)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    return tmp_path, captured


def _pool(output_root: Path) -> TechnologySessionPool:
    return TechnologySessionPool(
        binary_path=Path("/fake/capture-tool"), session_id="sess_test", output_root=output_root,
    )


def _scripted_localize(monkeypatch, outcomes: dict[float, LocalizationResult]):
    """Patches `localize_candidate` (imported by name into
    tools.survey_dispatch_capture) with a lookup driven purely by centre_hz,
    recording call order so tests can assert margin-descending, strictly
    serial attempts."""
    calls: list[float] = []

    def fake(centre_hz, captures, window_s, *, timeout_s=15.0):
        calls.append(centre_hz)
        try:
            return outcomes[centre_hz]
        except KeyError:
            raise AssertionError(f"unexpected localize_candidate call at {centre_hz}") from None

    import tools.survey_dispatch_capture as dispatch_capture_module
    monkeypatch.setattr(dispatch_capture_module, "localize_candidate", fake)
    return calls


def _lr(centre_hz: float, outcome: str, **kw) -> LocalizationResult:
    return LocalizationResult(centre_hz=centre_hz, outcome=outcome, **kw)


def _dispatch(
    members, *, capturer, output_root, confirmed_carriers=None, dwell_s=0.25,
) -> tuple[list, list[str]]:
    return dispatch_lte_cluster(
        members, stage_c_captures=[], dwell_s=dwell_s, timestamps={}, capturer=capturer,
        output_root=output_root, session_id="sess_test", keep_iq=True,
        confirmed_carriers=confirmed_carriers if confirmed_carriers is not None else [],
    )


# --- localization finds the true centre, dispatches one real capture ------


@pytest.mark.requires_ota_backend
def test_localization_finds_the_true_centre_and_takes_one_hardware_capture(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(799.7e6, 3.4), _row(1840.0e6, 2.9), _row(1840.3e6, 2.1)]
    calls = _scripted_localize(monkeypatch, {
        799.7e6: _lr(799.7e6, "no_mib"),
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
        1840.3e6: _lr(1840.3e6, "no_mib"),
    })
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    # margin-descending: 1839.7 (3.4) tried first, no MIB; 1840.0 (2.9) tried
    # second, finds a MIB; 1840.3 (2.1, lowest margin) never tried at all.
    assert calls == [799.7e6, 1840.0e6]
    assert len(requests) == 1, "exactly one real hardware capture for the whole cluster"
    assert requests[0]["center_freq_hz"] == 1840.0e6
    assert requests[0]["bandwidth_hz"] == 10e6  # 50 PRB -> 10 MHz, from the MIB
    assert plugin.decoded_centres_hz == [1840.0e6]
    assert len(pairs) == 1
    finding, report = pairs[0]
    assert finding.centre_freq_hz == 1840.0e6
    assert report.confidence == "partial"


@pytest.mark.requires_ota_backend
def test_stage_b_5mhz_guess_is_overridden_by_50_prb_mib(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.0, block_span_hz=5e6)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
    })
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert requests[0]["bandwidth_hz"] == 10e6


@pytest.mark.requires_ota_backend
def test_stage_b_1p4mhz_guess_is_overridden_by_50_prb_mib(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.0, block_span_hz=1.4e6)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
    })
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert requests[0]["bandwidth_hz"] == 10e6


# --- separate clusters localized and dispatched independently -------------


@pytest.mark.requires_ota_backend
def test_separate_clusters_each_localized_and_dispatched_and_confirming_one_does_not_skip_the_other(
    fake_popen, monkeypatch,
):
    output_root, requests = fake_popen
    cluster_800 = [_row(1840.0e6, 3.0)]
    cluster_810 = [_row(1850.0e6, 3.0)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
        1850.0e6: _lr(1850.0e6, "cell_found", pci=7, n_prb=50, resolved_n_id_2=1, pci_mod_3=1),
    })
    plugin = _FakeLtePlugin(success_hz=None)  # both centres succeed in this plugin below instead
    plugin._success_hz = None

    class _BothPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz, pci=6 if capture.actual_centre_hz == 1840.0e6 else 7)]

    plugin = _BothPlugin(success_hz=None)
    registry.register(plugin)

    pool = _pool(output_root)
    confirmed: list[ConfirmedLteCarrier] = []
    pairs_800, warnings_800 = _dispatch(cluster_800, capturer=pool, output_root=output_root,
                                        confirmed_carriers=confirmed)
    pairs_810, warnings_810 = _dispatch(cluster_810, capturer=pool, output_root=output_root,
                                        confirmed_carriers=confirmed)
    pool.close_all()

    assert len(requests) == 2
    assert {r["center_freq_hz"] for r in requests} == {1840.0e6, 1850.0e6}
    assert len(pairs_800) == 1 and len(pairs_810) == 1
    assert len(confirmed) == 2
    assert warnings_810 == [], "confirming 1840 MHz must not suppress the separate 1850 MHz cluster"


def test_confirmed_span_suppresses_only_strictly_inside_members(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    # 1840.3 MHz falls inside an already-confirmed 1840.0/10 MHz span
    # (795.0-805.0 MHz); it must never be localized or captured.
    members = [_row(1840.3e6, 3.0)]
    calls = _scripted_localize(monkeypatch, {})  # must never be called
    confirmed = [ConfirmedLteCarrier(centre_hz=1840.0e6, bandwidth_hz=10e6, pci=6)]

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root,
                                confirmed_carriers=confirmed)
    pool.close_all()

    assert calls == []
    assert requests == []
    assert pairs == []
    assert any("suppressed" in w for w in warnings)
    assert any("1840.3" in w or "1840.300" in w for w in warnings)


@pytest.mark.requires_ota_backend
def test_a_cluster_where_one_unverified_phase2_result_does_not_block_the_next_cluster(
    fake_popen, monkeypatch,
):
    """Cluster A's Phase 2 capture comes back unverified (no PCI); cluster B
    must still be localized and dispatched independently -- the whole point
    of clustering per-carrier rather than treating the run as one loop that
    can be short-circuited by one member's report."""
    output_root, requests = fake_popen
    cluster_a = [_row(1840.0e6, 3.0)]
    cluster_b = [_row(1850.0e6, 3.0)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
        1850.0e6: _lr(1850.0e6, "cell_found", pci=7, n_prb=50, resolved_n_id_2=1, pci_mod_3=1),
    })
    # success_hz=None -> every capture decodes as unverified (no PCI), the
    # real plugin's own shape for "captured but nothing found".
    plugin = _FakeLtePlugin(success_hz=None)
    registry.register(plugin)

    pool = _pool(output_root)
    confirmed: list[ConfirmedLteCarrier] = []
    pairs_a, _ = _dispatch(cluster_a, capturer=pool, output_root=output_root, confirmed_carriers=confirmed)
    pairs_b, _ = _dispatch(cluster_b, capturer=pool, output_root=output_root, confirmed_carriers=confirmed)
    pool.close_all()

    assert len(requests) == 2, "cluster B's own hardware capture must still happen"
    assert len(pairs_a) == 1 and pairs_a[0][1].confidence == "unverified"
    assert len(pairs_b) == 1 and pairs_b[0][1].confidence == "unverified"


# --- serial, single-session hardware use -----------------------------------


@pytest.mark.requires_ota_backend
def test_only_one_sdr_session_open_at_a_time_across_clusters(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    cluster_a = [_row(1840.0e6, 3.0)]
    cluster_b = [_row(1850.0e6, 3.0)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
        1850.0e6: _lr(1850.0e6, "cell_found", pci=7, n_prb=50, resolved_n_id_2=1, pci_mod_3=1),
    })

    class _BothPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz)]

    registry.register(_BothPlugin(success_hz=None))

    pool = _pool(output_root)
    assert pool._session is None
    _dispatch(cluster_a, capturer=pool, output_root=output_root)
    # Same technology (lte) throughout -> the pool reuses one open session
    # rather than closing and reopening between clusters.
    assert pool._session is not None
    session_after_a = pool._session
    _dispatch(cluster_b, capturer=pool, output_root=output_root)
    assert pool._session is session_after_a, "one lte session reused, never two open at once"
    pool.close_all()
    assert pool._session is None


def test_localization_calls_are_strictly_serial_margin_descending(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 2.1), _row(1840.1e6, 3.4), _row(1840.2e6, 2.9)]
    calls = _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
        1840.1e6: _lr(1840.1e6, "no_mib"),
        1840.2e6: _lr(1840.2e6, "no_mib"),
    })
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert calls == [1840.1e6, 1840.2e6, 1840.0e6]  # margin-descending, one at a time


# --- PCI mod-3 disagreement: warning, never a rejection --------------------


@pytest.mark.requires_ota_backend
def test_pci_mod3_disagreement_is_recorded_as_a_warning_not_a_rejection(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.0)]
    _scripted_localize(monkeypatch, {
        # resolved_n_id_2 deliberately disagrees with pci_mod_3.
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=2, pci_mod_3=0,
                    n_id_2_agrees=False),
    })
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert len(requests) == 1, "the disagreement must not block the hardware capture"
    assert len(pairs) == 1
    assert any("disagree" in w for w in warnings)


# --- no MIB anywhere: zero hardware captures, one decode_failed -----------


def test_cluster_with_no_mib_anywhere_takes_zero_hardware_captures(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.4), _row(1840.1e6, 2.9), _row(1840.2e6, 2.1)]
    calls = _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "no_mib"),
        1840.1e6: _lr(1840.1e6, "timeout"),
        1840.2e6: _lr(1840.2e6, "no_capture"),
    })

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert requests == [], "zero hardware captures for the whole cluster"
    assert calls == [1840.0e6, 1840.1e6, 1840.2e6]
    assert len(pairs) == 1
    finding, report = pairs[0]
    assert finding.outcome is SurveyOutcome.DECODE_FAILED
    assert finding.technology == "lte"
    assert report is None
    assert finding.centre_freq_hz == 1840.0e6  # attributed to the best-margin member
    attempted = finding.detail["attempted_centres"]
    assert [a["centre_hz"] for a in attempted] == [1840.0e6, 1840.1e6, 1840.2e6]
    assert [a["outcome"] for a in attempted] == ["no_mib", "timeout", "no_capture"]


# --- missing retained IQ: recorded, next member still tried ---------------


@pytest.mark.requires_ota_backend
def test_member_with_missing_retained_iq_is_recorded_and_next_member_still_tried(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.4), _row(1840.1e6, 2.9)]
    calls = _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "iq_missing", missing_iq_files=("/fake/gone.sigmf-data",)),
        1840.1e6: _lr(1840.1e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
    })
    plugin = _FakeLtePlugin(success_hz=1840.1e6)
    registry.register(plugin)

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert calls == [1840.0e6, 1840.1e6]
    assert any("missing" in w for w in warnings)
    assert len(requests) == 1
    assert requests[0]["center_freq_hz"] == 1840.1e6
    assert len(pairs) == 1


# --- unrecognised PRB: decode_failed, never Stage B's bandwidth -----------


def test_unrecognised_prb_gives_decode_failed_and_never_takes_a_hardware_capture(
    fake_popen, monkeypatch,
):
    output_root, requests = fake_popen
    members = [_row(1840.0e6, 3.0, block_span_hz=5e6)]
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=999, resolved_n_id_2=0, pci_mod_3=0),
    })

    pool = _pool(output_root)
    pairs, warnings = _dispatch(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert requests == [], "an unrecognised PRB count must never fall back to Stage B's bandwidth"
    assert len(pairs) == 1
    finding, report = pairs[0]
    assert finding.outcome is SurveyOutcome.DECODE_FAILED
    assert report is None
    assert finding.detail["reason"] == "unrecognised_prb_count"
    assert finding.detail["n_prb"] == 999
    assert any("999" in w for w in warnings)


# --- rows classified by Stage C's cell search (docs/LTE_CELLSEARCH.md, D38) --
# Step 4: these rows carry an exact centre + confirmed PCI/N_RB already, so
# they never reach dispatch_lte_cluster's offline srsue localization at all
# -- see dispatch_lte_localized_group below instead.


def _cellsearch_row(centre_hz: float, margin_db: float, **detail) -> dict:
    row = _row(centre_hz, margin_db, block_span_hz=5e6)
    row["detail"] = {"gate": "pbch_crc", **detail}
    return row


def test_localization_from_cellsearch_ignores_rows_without_the_crc_gate():
    assert _localization_from_cellsearch(_row(1840.0e6, 3.0)) is None
    legacy = _row(1840.0e6, 3.0)
    legacy["detail"] = {"pci": 6, "n_rb": 50}  # no gate marker
    assert _localization_from_cellsearch(legacy) is None
    result = _localization_from_cellsearch(_cellsearch_row(1850.0e6, 0.4, pci=7, n_rb=50))
    assert result is not None
    assert (result.outcome, result.pci, result.n_prb, result.pci_mod_3) == ("cell_found", 7, 50, 1)


# --- _split_localized_lte_rows -- pure routing, no hardware -----------------


def _cells(*pci_n_rb):
    return [{"pci": p, "n_rb": n, "cfo_hz": 0.0, "frame_type": "fdd"} for p, n in pci_n_rb]


def _multicell_row(centre_hz, margin_db, *pci_n_rb, **extra):
    """A Stage C multi-cell row as `row_detail()` builds it: scalar pci None,
    scalar n_rb set only when the cells agree."""
    n_rbs = sorted({n for _, n in pci_n_rb})
    return _cellsearch_row(
        centre_hz, margin_db, pci=None, n_rb=n_rbs[0] if len(n_rbs) == 1 else None,
        n_rb_disagreement=n_rbs if len(n_rbs) > 1 else None,
        pcis=[p for p, _ in pci_n_rb], cells=_cells(*pci_n_rb), **extra,
    )


def test_split_routes_pci_and_n_rb_rows_to_localized():
    # M25: the pre-M25 version of this test asserted, verbatim,
    #   ambiguous_row = _cellsearch_row(1850.0e6, 1.0, pci=None, n_rb=50, pcis=[6, 250])
    #   assert needs_offline == [ambiguous_row, legacy_row]
    # i.e. a row with several confirmed PCIs lands in needs_offline. M25 routes
    # it to the localized path when it carries its cells array.
    localized_row = _cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50)
    multicell_row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 50))
    legacy_row = _row(820.0e6, 2.0)  # no detail["gate"] at all -- pre-D38 shape

    localized, needs_offline = _split_localized_lte_rows(
        [localized_row, multicell_row, legacy_row]
    )

    assert localized == [localized_row, multicell_row]
    assert needs_offline == [legacy_row]
    assert "lte_handoff_fallback" not in legacy_row.get("detail", {})


def test_split_multicell_row_without_cells_array_stays_legacy():
    # `pcis` alone (no `cells`) cannot be localized: no per-cell n_rb to check.
    row = _cellsearch_row(1850.0e6, 1.0, pci=None, n_rb=50, pcis=[6, 250])
    localized, needs_offline = _split_localized_lte_rows([row])
    assert localized == [] and needs_offline == [row]


def test_split_mixed_valid_and_invalid_n_rb_takes_whole_row_to_legacy_with_reason():
    row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 999))
    row["detail"]["n_rb"] = None
    localized, needs_offline = _split_localized_lte_rows([row])
    assert localized == []
    assert needs_offline == [row]
    fb = row["detail"]["lte_handoff_fallback"]
    assert fb["reason"] == "n_rb_invalid"
    assert fb["n_rb_values"] == [50, 999]
    assert fb["pcis"] == [6, 250]  # no cell dropped
    assert len(row["detail"]["cells"]) == 2


def test_split_missing_n_rb_on_one_cell_is_invalid():
    row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 50))
    row["detail"]["cells"][1]["n_rb"] = None
    row["detail"]["n_rb"] = None
    _, needs_offline = _split_localized_lte_rows([row])
    assert needs_offline == [row]
    assert row["detail"]["lte_handoff_fallback"]["reason"] == "n_rb_invalid"


def test_split_disagreeing_valid_n_rb_takes_whole_row_to_legacy_with_distinct_reason():
    # The thin tool needs the capture at each cell's own standard rate, so a
    # 10 MHz cell cannot be decoded from a capture covering a 20 MHz cell.
    row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 100))
    localized, needs_offline = _split_localized_lte_rows([row])
    assert localized == []
    assert needs_offline == [row]
    fb = row["detail"]["lte_handoff_fallback"]
    assert fb["reason"] == "n_rb_disagreement"
    assert fb["n_rb_values"] == [50, 100]
    assert len(row["detail"]["cells"]) == 2


def test_split_multicell_cell_without_pci_takes_legacy_with_reason():
    row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 50))
    row["detail"]["cells"][0]["pci"] = None
    _, needs_offline = _split_localized_lte_rows([row])
    assert needs_offline == [row]
    assert row["detail"]["lte_handoff_fallback"]["reason"] == "cell_pci_missing"


def test_split_multicell_row_without_gate_marker_takes_legacy_path_unannotated():
    row = _multicell_row(1850.0e6, 1.0, (6, 50), (250, 50))
    del row["detail"]["gate"]
    localized, needs_offline = _split_localized_lte_rows([row])
    assert localized == [] and needs_offline == [row]
    assert "lte_handoff_fallback" not in row["detail"]


# --- _group_localized_lte_rows -- duplicate guard, not ragged clustering ----


def test_group_merges_same_pci_overlapping_span_as_one_carrier():
    # Both confirm PCI 6, 50 PRB (10 MHz): 1840.0 MHz's span is
    # 1835.0-1845.0 MHz, 1840.3 MHz's is 1835.3-1845.3 MHz -- they overlap.
    rows = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50),
            _cellsearch_row(1840.3e6, 0.9, pci=6, n_rb=50)]
    groups = _group_localized_lte_rows(rows)
    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_group_keeps_different_pci_at_the_same_centre_separate():
    rows = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50),
            _cellsearch_row(1840.0e6, 0.9, pci=250, n_rb=50)]
    groups = _group_localized_lte_rows(rows)
    assert len(groups) == 2


def test_group_keeps_non_overlapping_same_pci_separate():
    # 22 MHz apart, per docs/SURVEY.md §9V.9: real distinct clusters are
    # never this close, but the predicate itself must still not merge them.
    rows = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50),
            _cellsearch_row(822.0e6, 0.9, pci=6, n_rb=50)]
    groups = _group_localized_lte_rows(rows)
    assert len(groups) == 2


def test_group_merges_same_multicell_pci_set_overlapping_span():
    rows = [_multicell_row(1840.0e6, 1.2, (6, 50), (250, 50)),
            _multicell_row(1840.3e6, 0.9, (250, 50), (6, 50))]
    groups = _group_localized_lte_rows(rows)
    assert len(groups) == 1 and len(groups[0]) == 2


def test_group_keeps_multicell_rows_with_different_pci_sets_separate():
    rows = [_multicell_row(1840.0e6, 1.2, (6, 50), (250, 50)),
            _multicell_row(1840.0e6, 0.9, (6, 50), (300, 50))]
    assert len(_group_localized_lte_rows(rows)) == 2


def test_group_keeps_multicell_row_apart_from_single_pci_row_at_same_centre():
    rows = [_multicell_row(1840.0e6, 1.2, (6, 50), (250, 50)),
            _cellsearch_row(1840.0e6, 0.9, pci=6, n_rb=50)]
    assert len(_group_localized_lte_rows(rows)) == 2


def test_group_never_merges_an_unrecognised_prb_row():
    rows = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=999),
            _cellsearch_row(1840.1e6, 0.9, pci=6, n_rb=999)]
    groups = _group_localized_lte_rows(rows)
    assert len(groups) == 2
    assert all(len(g) == 1 for g in groups)


# --- dispatch_lte_localized_group -- real hardware path, no offline srsue --


def _dispatch_localized(members, *, capturer, output_root, confirmed_carriers=None):
    return dispatch_lte_localized_group(
        members, timestamps={}, capturer=capturer, output_root=output_root,
        session_id="sess_test", keep_iq=True,
        confirmed_carriers=confirmed_carriers if confirmed_carriers is not None else [],
    )


@pytest.mark.requires_ota_backend
def test_localized_row_dispatches_directly_with_no_offline_localization(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50)]
    calls = _scripted_localize(monkeypatch, {})  # any call raises
    plugin = _FakeLtePlugin(success_hz=1840.0e6)
    registry.register(plugin)

    pool = _pool(output_root)
    pairs, _ = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert calls == [], "the row's confirmed MIB is Stage C's own answer; no srsue localization"
    assert len(requests) == 1
    assert requests[0]["center_freq_hz"] == 1840.0e6
    assert requests[0]["bandwidth_hz"] == 10e6  # 50 PRB from the row, not Stage B's 5 MHz
    assert len(pairs) == 1


@pytest.mark.requires_ota_backend
def test_duplicate_raster_points_dispatch_only_the_higher_margin_member(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [
        _cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50),
        _cellsearch_row(1840.3e6, 3.4, pci=6, n_rb=50),  # higher margin -- wins
    ]
    registry.register(_FakeLtePlugin(success_hz=1840.3e6))

    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert len(requests) == 1, "one physical carrier confirmed at two raster points -> one capture"
    assert requests[0]["center_freq_hz"] == 1840.3e6
    assert len(pairs) == 1
    finding, _ = pairs[0]
    assert finding.detail["duplicate_centres"][0]["centre_hz"] == 1840.0e6
    assert any("duplicate" in w for w in warnings)


def test_confirmed_span_suppresses_localized_group_members(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_cellsearch_row(1840.3e6, 3.0, pci=6, n_rb=50)]
    confirmed = [ConfirmedLteCarrier(centre_hz=1840.0e6, bandwidth_hz=10e6, pci=6)]

    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(
        members, capturer=pool, output_root=output_root, confirmed_carriers=confirmed,
    )
    pool.close_all()

    assert requests == []
    assert pairs == []
    assert any("suppressed" in w for w in warnings)


def test_localized_group_unrecognised_prb_never_takes_a_hardware_capture(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_cellsearch_row(1840.0e6, 3.0, pci=6, n_rb=999)]

    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert requests == []
    assert len(pairs) == 1
    finding, report = pairs[0]
    assert finding.outcome is SurveyOutcome.DECODE_FAILED
    assert report is None
    assert finding.detail["reason"] == "unrecognised_prb_count"
    assert any("999" in w for w in warnings)


@pytest.mark.requires_ota_backend
def test_localized_group_cross_check_warns_on_pci_disagreement(fake_popen, monkeypatch):
    """Task 2: Phase 2's real srsue decode disagreeing with Stage C's
    classified PCI is recorded, never reconciled."""
    output_root, requests = fake_popen
    members = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50)]

    class _DisagreeingPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz, pci=99)]

    registry.register(_DisagreeingPlugin(success_hz=None))

    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()

    assert len(requests) == 1
    # D74: the decoded cell (PCI 99) is unchanged, and Stage C's CRC-confirmed
    # PCI 6, which Stage E produced no report for, now has its own finding
    # (was: `assert len(pairs) == 1`).
    assert len(pairs) == 2
    finding, report = pairs[0]
    assert report.pci == 99
    assert any("disagrees with the classified PCI 6" in w for w in warnings)
    assert finding.detail["cross_check_warnings"]
    confirmed_finding, confirmed_report = pairs[1]
    assert confirmed_report.pci == 6 and confirmed_report.confidence == "partial"
    assert confirmed_finding.detail["identity_status"] == "unverified"


@pytest.mark.requires_ota_backend
def test_localized_multicell_row_is_one_capture_and_cross_check_gets_every_pci(fake_popen, monkeypatch):
    """M25: one capture at the shared n_rb's bandwidth; the cross-check
    receives every confirmed PCI, so a decoded cell that is one of them is not
    a disagreement, and a report per cell is returned (rule 11)."""
    output_root, requests = fake_popen
    members = [_multicell_row(1840.0e6, 1.2, (6, 50), (250, 50))]
    _scripted_localize(monkeypatch, {})

    class _TwoCellPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz, pci=250),
                    _report(capture.actual_centre_hz, pci=6)]

    registry.register(_TwoCellPlugin(success_hz=None))
    carriers: list = []
    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(
        members, capturer=pool, output_root=output_root, confirmed_carriers=carriers,
    )
    pool.close_all()

    assert len(requests) == 1 and requests[0]["bandwidth_hz"] == 10e6
    assert sorted(r.pci for _, r in pairs) == [6, 250]
    assert not any("disagree" in w or "do not include" in w for w in warnings)
    assert pairs[0][0].detail["localized_pcis"] == [6, 250]
    assert pairs[0][0].detail["localized_pci"] is None
    assert sorted(c.pci for c in carriers) == [6, 250]


@pytest.mark.requires_ota_backend
def test_localized_multicell_cross_check_warns_when_no_confirmed_pci_decoded(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_multicell_row(1840.0e6, 1.2, (6, 50), (250, 50))]

    class _WrongPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz, pci=99)]

    registry.register(_WrongPlugin(success_hz=None))
    pool = _pool(output_root)
    pairs, warnings = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()
    assert any("decoded PCI 99 is not among the classified PCIs [6, 250]" in w for w in warnings)


def test_cross_check_expected_pcis_helper_single_and_multi_report():
    from cellscan.model.cell_report import CellReport  # noqa: F401
    r6, r250 = _report(1840.0e6, pci=6), _report(1840.0e6, pci=250)
    assert dc._lte_cross_check_warnings(1840.0e6, None, 50, [r6], expected_pcis=[6, 250]) == []
    assert dc._lte_cross_check_warnings(1840.0e6, None, 50, [r6, r250], expected_pcis=[6, 250]) == []
    assert dc._lte_cross_check_warnings(
        1840.0e6, None, 50, [_report(1840.0e6, pci=5), r6], expected_pcis=[250, 300])


@pytest.mark.requires_ota_backend
def test_cluster_path_cross_check_gets_every_confirmed_pci_and_fallback_reason_recorded(
    fake_popen, monkeypatch,
):
    """M25: the legacy cluster path's cross-check also receives every PCI the
    Stage C row confirmed, and the handoff-fallback reason reaches the
    finding. Row has disagreeing valid n_rb -> legacy, whole row."""
    output_root, requests = fake_popen
    row = _multicell_row(1840.0e6, 2.9, (6, 50), (250, 100))
    _split_localized_lte_rows([row])  # records the fallback reason on the row
    _scripted_localize(monkeypatch, {
        1840.0e6: _lr(1840.0e6, "cell_found", pci=6, n_prb=50, resolved_n_id_2=0, pci_mod_3=0),
    })

    class _OtherCellPlugin(_FakeLtePlugin):
        def decode(self, capture):
            self.decoded_centres_hz.append(capture.actual_centre_hz)
            return [_report(capture.actual_centre_hz, pci=250)]

    registry.register(_OtherCellPlugin(success_hz=None))
    pool = _pool(output_root)
    pairs, warnings = _dispatch([row], capturer=pool, output_root=output_root)
    pool.close_all()

    # the one decoded PCI (250) is a confirmed cell: with expected_pcis it is
    # not reported as disagreeing with the localized PCI 6 alone.
    assert not any("is not among" in w or "disagrees with the classified PCI" in w for w in warnings)
    finding, _ = pairs[0]
    assert finding.detail["lte_handoff_fallback"][0]["reason"] == "n_rb_disagreement"


@pytest.mark.requires_ota_backend
def test_localized_group_records_capture_and_decode_timing(fake_popen, monkeypatch):
    output_root, requests = fake_popen
    members = [_cellsearch_row(1840.0e6, 1.2, pci=6, n_rb=50)]
    registry.register(_FakeLtePlugin(success_hz=1840.0e6))

    pool = _pool(output_root)
    pairs, _ = _dispatch_localized(members, capturer=pool, output_root=output_root)
    pool.close_all()

    finding, _ = pairs[0]
    timing = finding.detail["timing"]
    assert "capture_s" in timing and "decode_s" in timing
    assert timing["capture_s"] >= 0.0 and timing["decode_s"] >= 0.0


@pytest.mark.requires_ota_backend
def test_capture_tool_timing_reads_present_fields_only():
    """`_capture_tool_timing` reads the OTA capture tool's own recorded timing
    (`docs/CAPTURE_INTERFACE.md` §17) rather than inventing anything
    (CLAUDE.md rule 2): present when the metadata has it, absent -- not
    zero -- for older offline metadata that predates that instrumentation."""
    from cellscan.capture.base import CaptureResult

    def _capture(requested_dwell_s, capture_elapsed_s):
        return CaptureResult(
            data_path=Path("cap.sigmf-data"), meta_path=Path("cap.sigmf-meta"),
            requested_rate_hz=7_680_000.0, actual_rate_hz=7_680_000.0, rate_verified=True,
            decimation="1 / 8", actual_centre_hz=957_400_000.0, sample_count=1,
            quality_passed=True, dropped_sample_count=0, stream_unstable=False,
            reference_level_readback_dbm=-55.0, reference_level_verified=True,
            requested_dwell_s=requested_dwell_s, capture_elapsed_s=capture_elapsed_s,
        )

    timed = dc._capture_tool_timing(_capture(0.25, 0.31))
    assert timed == {"ota_requested_dwell_s": 0.25, dc.device_capabilities("ota").capture_elapsed_timing_key: 0.31}

    untimed = dc._capture_tool_timing(_capture(None, None))
    assert untimed == {}


# ---------------------------------------------------------------------------
# M17 task 4: decode workers
# ---------------------------------------------------------------------------


def _fake_capture(tmp_path, name="cap"):
    from cellscan.capture.base import CaptureResult

    data = tmp_path / f"{name}.sigmf-data"
    meta = tmp_path / f"{name}.sigmf-meta"
    data.write_bytes(b"\x00" * 8)
    meta.write_text("{}")
    return CaptureResult(
        data_path=data, meta_path=meta, requested_rate_hz=7_680_000.0,
        actual_rate_hz=7_680_000.0, rate_verified=True, decimation="1 / 8",
        actual_centre_hz=957_400_000.0, sample_count=1, quality_passed=True,
        dropped_sample_count=0, stream_unstable=False,
        reference_level_readback_dbm=-55.0, reference_level_verified=True,
    )


def test_decode_worker_deletes_iq_after_the_decode_never_before(tmp_path, monkeypatch):
    """CLAUDE.md-adjacent ordering, pinned: the decoder must still see its
    bytes. If deletion moved ahead of the decode the plugin would read an
    absent file and the survey would silently lose every cell."""
    capture = _fake_capture(tmp_path)
    seen: dict[str, bool] = {}

    class _Plugin:
        def decode(self, cap):
            seen["data_present_during_decode"] = cap.data_path.exists()
            return ["report"]

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    out = dc._decode_in_worker("wcdma", capture, False)

    assert seen["data_present_during_decode"] is True
    assert out["error"] is None and out["reports"] == ["report"]
    assert not capture.data_path.exists()


def test_decode_worker_still_deletes_iq_when_the_decoder_raises(tmp_path, monkeypatch):
    capture = _fake_capture(tmp_path)

    class _Plugin:
        def decode(self, cap):
            raise RuntimeError("decoder exploded")

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    out = dc._decode_in_worker("wcdma", capture, False)

    assert "decoder exploded" in out["error"]
    assert out["reports"] is None
    assert not capture.data_path.exists()


def test_keep_iq_survives_the_worker(tmp_path, monkeypatch):
    capture = _fake_capture(tmp_path)

    class _Plugin:
        def decode(self, cap):
            return []

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    dc._decode_in_worker("wcdma", capture, True)
    assert capture.data_path.exists()


# ---------------------------------------------------------------------------
# Survey speed plan phase 3: decode hints
# ---------------------------------------------------------------------------


def test_decode_worker_calls_plain_decode_when_use_hints_is_false(tmp_path, monkeypatch):
    """The kill switch: even a plugin that supports decode_with_hint must
    never have it called while --decode-hints is off (the default)."""
    capture = _fake_capture(tmp_path)
    calls: dict[str, object] = {}

    class _Plugin:
        def decode(self, cap):
            calls["decode"] = cap
            return ["report"]

        def decode_with_hint(self, cap, hint):
            calls["decode_with_hint"] = (cap, hint)
            return ["hinted report"]

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    out = dc._decode_in_worker("lte", capture, False, hint={"n_rb": 75}, use_hints=False)

    assert out["reports"] == ["report"]
    assert "decode" in calls
    assert "decode_with_hint" not in calls


def test_decode_worker_calls_decode_with_hint_when_enabled_and_supported(tmp_path, monkeypatch):
    capture = _fake_capture(tmp_path)
    calls: dict[str, object] = {}

    class _Plugin:
        def decode(self, cap):
            calls["decode"] = cap
            return ["report"]

        def decode_with_hint(self, cap, hint):
            calls["decode_with_hint"] = (cap, hint)
            return ["hinted report"]

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    out = dc._decode_in_worker("lte", capture, False, hint={"n_rb": 75}, use_hints=True)

    assert out["reports"] == ["hinted report"]
    assert calls["decode_with_hint"] == (capture, {"n_rb": 75})
    assert "decode" not in calls


def test_decode_worker_falls_back_to_plain_decode_when_plugin_lacks_hint_support(
    tmp_path, monkeypatch,
):
    """WCDMA/GSM: --decode-hints on, but the plugin never defines
    decode_with_hint at all -- must call decode() exactly as always."""
    capture = _fake_capture(tmp_path)
    calls: dict[str, object] = {}

    class _Plugin:
        def decode(self, cap):
            calls["decode"] = cap
            return ["report"]

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    out = dc._decode_in_worker("wcdma", capture, False, hint=None, use_hints=True)

    assert out["reports"] == ["report"]
    assert "decode" in calls


def test_hint_for_row_returns_none_when_use_hints_is_false():
    class _Plugin:
        @staticmethod
        def hint_from_row(row):
            return {"n_rb": 75}

    assert dc._hint_for_row("lte", {"detail": {"n_rb": 75}}, False) is None


def test_hint_for_row_returns_none_when_plugin_has_no_hint_from_row(monkeypatch):
    class _Plugin:
        pass

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    assert dc._hint_for_row("wcdma", {"detail": None}, True) is None


def test_hint_for_row_delegates_to_the_plugins_own_extraction(monkeypatch):
    class _Plugin:
        @staticmethod
        def hint_from_row(row):
            return {"n_rb": row["detail"]["n_rb"]}

    monkeypatch.setattr(dc, "get_plugin", lambda tech: _Plugin())
    assert dc._hint_for_row("lte", {"detail": {"n_rb": 75}}, True) == {"n_rb": 75}


def test_hint_for_row_none_when_technology_not_registered(monkeypatch):
    def _raise(tech):
        raise KeyError(tech)

    monkeypatch.setattr(dc, "get_plugin", _raise)
    assert dc._hint_for_row("unknown", {}, True) is None


def test_decode_hint_detail_none_when_hints_are_off():
    assert dc._decode_hint_detail(False, {"n_rb": 75}, [object()]) is None


def test_decode_hint_detail_reads_used_and_path_from_the_report():
    class _Report:
        extra = {"decode_hint": {"used": True, "path": "hinted", "hint": {"n_rb": 75}}}

    detail = dc._decode_hint_detail(True, {"n_rb": 75}, [_Report()])
    assert detail == {"offered": True, "used": True, "path": "hinted"}


def test_decode_hint_detail_for_decode_failed_has_no_report_to_read():
    detail = dc._decode_hint_detail(True, {"n_rb": 75}, None)
    assert detail == {"offered": True, "used": False, "path": None}

    detail_no_hint = dc._decode_hint_detail(True, None, None)
    assert detail_no_hint == {"offered": False, "used": False, "path": None}


def test_hint_dicts_from_real_plugins_are_picklable():
    """The hinted decode runs in a `ProcessPoolExecutor` worker
    (`DecodePool`), so the hint has to survive `submit()`'s own pickling --
    both real plugins' hints are plain str/int/None, never a capture object
    or anything else that would fail to pickle."""
    import pickle

    from cellscan.decoders.lte.plugin import LtePlugin
    from cellscan.decoders.nr.plugin import NrPlugin

    lte_hint = LtePlugin().hint_from_row({"detail": {"n_rb": 75, "pci": 243}})
    nr_hint = NrPlugin.hint_from_row({
        "scores": [{"technology": "nr", "detail": {
            "confirmation": {"mib": {"scs_khz": 30, "duplex": "tdd"}},
        }}],
    })
    assert pickle.loads(pickle.dumps(lte_hint)) == lte_hint == {"n_rb": 75}
    assert pickle.loads(pickle.dumps(nr_hint)) == nr_hint == {"scs_khz": 30, "duplex": "tdd"}


def test_decode_pool_disabled_by_default_runs_inline():
    pool = dc.DecodePool(max_workers=0)
    assert pool.enabled is False
    assert pool.submit_decode("wcdma", None, False) is None
    pool.close()


def test_decode_pool_bounds_how_many_decodes_are_in_flight():
    """The queue bound is what keeps retained IQ from piling up across a whole
    sweep while the decoders fall behind."""
    pool = dc.DecodePool(max_workers=0)
    pool.max_pending = 2
    released = []
    for i in range(5):
        item = dc.DeferredDispatch(
            future=None, finalize=lambda r, t, i=i: ([i], []), checkpoint_key=str(i),
        )
        released.extend(pool.track(item))
    # every inline item is immediately ready, so nothing is ever left waiting
    assert [i.checkpoint_key for i in released] == ["0", "1", "2", "3", "4"]
    assert pool.drain() == []
    pool.close()


def test_deferred_dispatch_resolve_raises_the_worker_error():
    import concurrent.futures

    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result({"reports": None, "decode_s": 1.0, "error": "ValueError: nope"})
    item = dc.DeferredDispatch(future=fut, finalize=lambda r, t: ([], []))
    with pytest.raises(dc.DecodeWorkerError, match="nope"):
        item.resolve()


def test_deferred_dispatch_resolve_passes_worker_timing_into_the_finding():
    import concurrent.futures

    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result({"reports": ["r"], "decode_s": 12.5, "error": None})
    captured: dict = {}

    def _finalize(reports, timing):
        captured.update(reports=reports, timing=timing)
        return [("finding", None)], []

    item = dc.DeferredDispatch(
        future=fut, finalize=_finalize, timing={"capture_s": 3.1},
    )
    pairs, warns = item.resolve()
    assert pairs == [("finding", None)]
    # the capture's own time and the worker's decode time both survive
    assert captured["timing"] == {"capture_s": 3.1, "decode_s": 12.5}


# ---------------------------------------------------------------------------
# Survey speed plan phase 3, 2026-09-26: hints on by default; LTE srsue
# clean-retry-after-timeout threaded through to decode workers.
# ---------------------------------------------------------------------------


def test_decode_hints_default_true_lte_retry_flags_default_off(monkeypatch, tmp_path):
    """`--decode-hints` is on by default (operator decision 2026-09-26,
    `--no-decode-hints` is the kill switch); the LTE srsue-retry policy
    flags all default off. Aborted right after `_register_all` so no real
    scores.jsonl/masks-dir/session-dir content is needed."""
    captured: dict = {}

    original_parse_args = dc.argparse.ArgumentParser.parse_args

    def spy_parse_args(self, args=None, namespace=None):
        ns = original_parse_args(self, args, namespace)
        captured["args"] = ns
        return ns

    def fake_register_all(lte_options=None, nr_options=None):
        captured["lte_options"] = lte_options
        captured["nr_options"] = nr_options
        raise RuntimeError("stop-after-register")

    monkeypatch.setattr(dc.argparse.ArgumentParser, "parse_args", spy_parse_args)
    monkeypatch.setattr(dc, "_register_all", fake_register_all)

    argv = [
        "--scores", str(tmp_path / "scores.jsonl"),
        "--masks-dir", str(tmp_path),
        "--session-dir", str(tmp_path),
        "--sweep-id", "DEFAULTS_TEST",
    ]
    with pytest.raises(RuntimeError, match="stop-after-register"):
        dc.main(argv)

    args = captured["args"]
    assert args.decode_hints is True
    assert args.lte_srsue_retry is False
    assert args.lte_srsue_retry_timeout_s == dc.lte_plugin.DEFAULT_RETRY_TIMEOUT_S
    assert args.lte_srsue_retry_on_no_cell is False
    # `_register_all` receives a generic "plugin options" mapping -- never a
    # technology-name branch in this dispatcher (CLAUDE.md §2).
    assert captured["lte_options"] == {
        "srsue_retry": False,
        "retry_timeout_s": dc.lte_plugin.DEFAULT_RETRY_TIMEOUT_S,
        "retry_on_no_cell": False,
        "thin_decoder": True,  # M21.2; default ON since 2026-10-02
    }
    # M29/D73: native NR windows default ON since 2026-10-04.
    assert args.nr_native_windows is True
    assert captured["nr_options"] == {"native_windows": True}


def test_no_decode_hints_and_lte_retry_flags_thread_into_lte_options(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_register_all(lte_options=None, nr_options=None):
        captured["lte_options"] = lte_options
        captured["nr_options"] = nr_options
        raise RuntimeError("stop-after-register")

    monkeypatch.setattr(dc, "_register_all", fake_register_all)

    argv = [
        "--scores", str(tmp_path / "scores.jsonl"),
        "--masks-dir", str(tmp_path),
        "--session-dir", str(tmp_path),
        "--sweep-id", "RETRY_FLAGS_TEST",
        "--no-decode-hints",
        "--lte-srsue-retry",
        "--lte-srsue-retry-timeout-s", "12.5",
        "--lte-srsue-retry-on-no-cell",
    ]
    with pytest.raises(RuntimeError, match="stop-after-register"):
        dc.main(argv)

    assert captured["lte_options"] == {
        "srsue_retry": True,
        "retry_timeout_s": 12.5,
        "retry_on_no_cell": True,
        "thin_decoder": True,  # default ON since 2026-10-02; the retry flags do not change it
    }


def test_register_all_forwards_lte_options_to_register_lte_plugin(monkeypatch):
    captured: dict = {}

    def fake_register_lte_plugin(**kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(dc, "register_lte_plugin", fake_register_lte_plugin)
    monkeypatch.setattr(dc, "register_gsm_plugin", lambda: None)
    monkeypatch.setattr(dc, "register_wcdma_plugin", lambda: None)
    monkeypatch.setattr(dc, "register_nr_plugin", lambda: None)

    dc._register_all({"srsue_retry": True, "retry_timeout_s": 9.0, "retry_on_no_cell": True})
    assert captured["kwargs"] == {
        "srsue_retry": True, "retry_timeout_s": 9.0, "retry_on_no_cell": True,
    }

    captured.clear()
    dc._register_all(None)
    assert captured["kwargs"] == {}


def test_decode_worker_init_forwards_lte_options_to_register_all(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(dc, "_register_all", lambda lte_options=None: captured.update(
        lte_options=lte_options,
    ))
    dc._decode_worker_init({"srsue_retry": True, "retry_timeout_s": 5.0, "retry_on_no_cell": False})
    assert captured["lte_options"] == {
        "srsue_retry": True, "retry_timeout_s": 5.0, "retry_on_no_cell": False,
    }


def test_decode_pool_threads_lte_options_through_process_pool_initargs(monkeypatch):
    """The only way a "spawn" worker receives the operator's LTE srsue-retry
    policy is `ProcessPoolExecutor`'s own `initargs` -- confirm `DecodePool`
    passes it through, and that the mapping itself is picklable (plain
    bool/float values only), since "spawn" pickles `initargs` to hand to
    each fresh worker process."""
    import pickle

    captured: dict = {}

    class _FakeExecutor:
        def __init__(self, *, max_workers, initializer, initargs, mp_context):
            captured["initializer"] = initializer
            captured["initargs"] = initargs

        def submit(self, *a, **kw):
            raise AssertionError("not exercised in this test")

        def shutdown(self, wait=True):
            pass

    monkeypatch.setattr(dc.concurrent.futures, "ProcessPoolExecutor", _FakeExecutor)

    lte_options = {"srsue_retry": True, "retry_timeout_s": 12.5, "retry_on_no_cell": False}
    pool = dc.DecodePool(max_workers=2, lte_options=lte_options)
    pool.close()

    assert captured["initializer"] is dc._decode_worker_init
    assert captured["initargs"] == (lte_options,)
    # picklable, as "spawn" itself requires -- plain bool/float only.
    assert pickle.loads(pickle.dumps(lte_options)) == lte_options


def test_lte_srsue_retry_cli_flags_forwarded_verbatim(monkeypatch, tmp_path):
    """`cellscan.cli`'s own forwarding of --lte-srsue-retry* is asserted
    against `tools/survey_dispatch_capture.py`'s real parser here, not a
    hand-duplicated one -- parses cleanly and the values match."""
    argv = [
        "--scores", str(tmp_path / "scores.jsonl"),
        "--masks-dir", str(tmp_path),
        "--session-dir", str(tmp_path),
        "--sweep-id", "S",
        "--lte-srsue-retry",
        "--lte-srsue-retry-timeout-s", "42.0",
        "--lte-srsue-retry-on-no-cell",
    ]
    captured: dict = {}

    def fake_register_all(lte_options=None, nr_options=None):
        captured["lte_options"] = lte_options
        captured["nr_options"] = nr_options
        raise RuntimeError("stop")

    monkeypatch.setattr(dc, "_register_all", fake_register_all)
    with pytest.raises(RuntimeError):
        dc.main(argv)
    assert captured["lte_options"]["retry_timeout_s"] == 42.0


# ---------------------------------------------------------------------------
# _srsue_retry_detail: dispatch-level SurveyFinding.detail["srsue_retry"]
# ---------------------------------------------------------------------------


def test_srsue_retry_detail_none_when_no_reports():
    assert dc._srsue_retry_detail(None) is None
    assert dc._srsue_retry_detail([]) is None


def test_srsue_retry_detail_none_when_report_has_no_srsue_retry_key():
    class _Report:
        extra = {}

    assert dc._srsue_retry_detail([_Report()]) is None


def test_srsue_retry_detail_none_when_disabled():
    class _Report:
        extra = {"srsue_retry": {"enabled": False, "attempted": False, "trigger": None}}

    assert dc._srsue_retry_detail([_Report()]) is None


def test_srsue_retry_detail_reads_attempted_trigger_and_retry_when_enabled():
    class _Report:
        extra = {"srsue_retry": {
            "enabled": True, "attempted": True, "trigger": "timeout_partial",
            "retry": {"elapsed_s": 1.2, "timed_out": False},
        }}

    detail = dc._srsue_retry_detail([_Report()])
    assert detail == {
        "attempted": True, "trigger": "timeout_partial",
        "retry": {"elapsed_s": 1.2, "timed_out": False},
    }


# ---------------------------------------------------------------------------
# M21.2: --lte-thin-decoder
# ---------------------------------------------------------------------------


def _lte_options_for(monkeypatch, tmp_path, extra_argv):
    captured: dict = {}

    def fake_register_all(lte_options=None, nr_options=None):
        captured["lte_options"] = lte_options
        captured["nr_options"] = nr_options
        raise RuntimeError("stop-after-register")

    monkeypatch.setattr(dc, "_register_all", fake_register_all)
    argv = [
        "--scores", str(tmp_path / "scores.jsonl"), "--masks-dir", str(tmp_path),
        "--session-dir", str(tmp_path), "--sweep-id", "THIN_TEST", *extra_argv,
    ]
    with pytest.raises(RuntimeError, match="stop-after-register"):
        dc.main(argv)
    return captured["lte_options"]


def test_lte_thin_decoder_defaults_on_and_threads_into_lte_options(monkeypatch, tmp_path):
    assert _lte_options_for(monkeypatch, tmp_path, [])["thin_decoder"] is True
    assert _lte_options_for(monkeypatch, tmp_path, ["--no-lte-thin-decoder"])["thin_decoder"] is False
    assert _lte_options_for(monkeypatch, tmp_path, ["--lte-thin-decoder"])["thin_decoder"] is True


def test_parent_and_worker_plugins_get_the_same_thin_decoder_setting(monkeypatch):
    """`_hint_for_row` calls `hint_from_row` on the parent's registered instance
    while the decode runs on a worker's: both registrations receive the one
    `lte_options` mapping, so the hint shape always matches the decoder."""
    row = {"detail": {"n_rb": 50, "cells": [{"pci": 201, "n_rb": 50, "cfo_hz": 1.0, "frame_type": "fdd"}]}}
    for thin, expected in (
        (False, {"n_rb": 50}),
        (True, {"n_rb": 50, "cells": [{"pci": 201, "n_rb": 50, "cfo_hz": 1.0, "frame_type": "fdd"}]}),
    ):
        options = {"srsue_retry": False, "retry_timeout_s": 60.0, "retry_on_no_cell": False,
                   "thin_decoder": thin}
        dc._register_all(options)                      # the parent's registration
        assert dc._hint_for_row("lte", row, True) == expected
        registry._REGISTRY.pop("lte")
        dc._register_all(options)                      # a worker's registration: same call, same dict
        assert registry.get("lte")._thin_decoder is thin
