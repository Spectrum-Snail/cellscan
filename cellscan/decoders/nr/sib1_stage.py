# SPDX-License-Identifier: AGPL-3.0-or-later
"""The SIB1 stage of `NrPlugin(sib1=True)` (M14, docs/ARCHITECTURE.md D83).

For one CRC-confirmed NR cell (one PCI, rule 11) this runs `tools/nr_sib1_file`
and, for every transport block it returns, `tools/nr_sib1_asn1` and
`cellscan.decoders.nr.sib1.parse_sib1_json`, then decides what the cell's
`CellReport` may say. Nothing here decodes anything itself.

**Acceptance rule.** A transport block is accepted as SIB1 only if the ASN.1
message is `systemInformationBlockType1` AND `parse_sib1_json` yields at least
one `PLMN-IdentityInfo` entry with at least one PLMN carrying a resolvable MCC
and a 36-bit cellIdentity. A byte-misaligned decode that still unpacks (no
MCC, `tests/data/nr/sib1_misaligned_offset3_decoy.json`) is therefore rejected.
Every TB's verdict is recorded; none is dropped silently.

**Disagreement (rule 8).** If the accepted TBs do not all give the same
(PLMN list, TAC, NCI), nothing is picked: the identity stays null and every
reading is recorded under `disagreement`.

**Validation status.** NO real NR SIB1 has been decoded by this project. The
chain is validated on srsRAN's own reference vector and on synthetic signals
(`VALIDATION_NOTE`), and that note is written into every result.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from cellscan.decoders.nr import sib1_file_runner as runner
from cellscan.decoders.nr.sib1 import Sib1Identity, parse_sib1_json
from cellscan.decoders.nr.sib1_file_runner import (
    Coreset0Geometry,
    Sib1FileResult,
    Sib1FileTb,
    coreset0_geometry,
)
from cellscan.model.cell_report import Plmn
from cellscan.model.nr_constants import (
    NR_SIB1_MIN_OCCURRENCES,
    NR_SIB1_TOOL_CORR_THR,
    NR_SIB1_TOOL_MAX_FRAMES,
    NR_SIB1_TOOL_TIMING_TRACK,
)

logger = logging.getLogger("cellscan.decoders.nr.sib1_stage")

VALIDATION_NOTE = (
    "tools/nr_sib1_file is validated on srsRAN's own SI reference vector, on synthetic signals and on "
    "independent MATLAB 5G Toolbox waveforms only (MIB, CORESET#0, PDCCH and PDSCH for the cases MATLAB "
    "covered). No real NR SIB1 has been decoded by this project."
)

# extra["sib1"]["status"] values added by this stage (the tool's own statuses
# are passed through unchanged).
STATUS_NO_TYPE0_PDCCH = "no_type0_pdcch"
STATUS_GEOMETRY_UNAVAILABLE = "geometry_unavailable"
STATUS_PCI_MISMATCH = "pci_mismatch"
STATUS_MIB_MISMATCH = "mib_mismatch"
STATUS_NO_ACCEPTED_SIB1 = "no_accepted_sib1"
STATUS_SINGLE_OCCURRENCE = "single_occurrence"
STATUS_DISAGREEMENT = "disagreement"
STATUS_IDENTITY = "decoded"  # the tool's own word: an accepted, agreeing SIB1 identity

VERDICT_ACCEPTED = "accepted_sib1"
VERDICT_NOT_SIB1 = "not_sib1"
VERDICT_NO_USABLE_IDENTITY = "sib1_without_usable_identity"
VERDICT_ASN1_FAILED = "asn1_failed"

def tool_extra_args() -> tuple[str, ...]:
    """The only optional arguments the plugin passes to `nr_sib1_file`."""
    args: list[str] = ["--corr-thr", str(NR_SIB1_TOOL_CORR_THR)]
    if NR_SIB1_TOOL_TIMING_TRACK:
        args.append("--timing-track")
    args += ["--max-frames", str(NR_SIB1_TOOL_MAX_FRAMES)]
    return tuple(args)


Asn1Runner = Callable[[str], "runner.Asn1Result"]


@dataclass(frozen=True)
class Sib1Reading:
    """One accepted TB's identity, comparable for agreement."""

    plmns: tuple[tuple[str, str], ...]
    tac: int | None
    cell_id: str

    def as_dict(self) -> dict[str, Any]:
        return {"plmns": [{"mcc": m, "mnc": n} for m, n in self.plmns], "tac": self.tac, "cell_id": self.cell_id}


@dataclass(frozen=True)
class Sib1Outcome:
    """What `run_cell_sib1` decided for one cell."""

    extra: dict[str, Any]
    plmn: Plmn | None = None
    tac: int | None = None
    cell_id: str | None = None

    @property
    def decoded(self) -> bool:
        return self.cell_id is not None


def reading_from_identity(identity: Sib1Identity | None) -> tuple[Sib1Reading | None, str]:
    """(reading, reason). The first entry that has at least one PLMN with a
    resolvable MCC is the reading; its PLMN list, TAC and 36-bit NCI."""
    if identity is None:
        return None, "not a systemInformationBlockType1 message"
    for entry in identity.entries:
        if entry.plmns:
            return Sib1Reading(
                plmns=tuple((p.mcc, p.mnc) for p in entry.plmns),
                tac=entry.tac, cell_id=entry.cell_id_hex,
            ), "ok"
    return None, "SIB1 parsed but no PLMN carries a resolvable MCC (misaligned decode or malformed)"


def evaluate_tb(tb: Sib1FileTb, asn1_runner: Asn1Runner) -> tuple[dict[str, Any], Sib1Reading | None]:
    """One transport block -> (recorded verdict, reading if accepted)."""
    record: dict[str, Any] = {
        "index": tb.index, "sii": tb.sii, "occurrences": tb.occurrences, "tbs_bytes": tb.tbs_bytes,
        "first_sfn": tb.first_sfn, "parity": tb.parity,
    }
    asn1 = asn1_runner(tb.payload_hex)
    if asn1.json_text is None:
        record.update(verdict=VERDICT_ASN1_FAILED, reason=f"{asn1.error_kind}: {asn1.error}")
        return record, None
    identity = parse_sib1_json(asn1.json_text)
    reading, reason = reading_from_identity(identity)
    if reading is None:
        record.update(
            verdict=VERDICT_NOT_SIB1 if identity is None else VERDICT_NO_USABLE_IDENTITY, reason=reason,
        )
        if identity is not None and identity.warnings:
            record["warnings"] = list(identity.warnings)
        return record, None
    record.update(verdict=VERDICT_ACCEPTED, reason="ok", reading=reading.as_dict())
    return record, reading


def reconcile(readings: list[Sib1Reading]) -> tuple[Sib1Reading | None, list[Sib1Reading]]:
    """(agreed reading, distinct readings). Agreed only if exactly one distinct
    reading exists; with several there is no pick (rule 8)."""
    distinct: list[Sib1Reading] = []
    for reading in readings:
        if reading not in distinct:
            distinct.append(reading)
    return (distinct[0] if len(distinct) == 1 else None), distinct


def _geometry_record(geometry: Coreset0Geometry | None, file_run: runner.Sib1FileRun | None) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    if geometry is not None:
        rec.update(
            source=geometry.source, table=geometry.table,
            explicit_row=(
                {"n_rb": geometry.explicit[0], "n_symb": geometry.explicit[1], "offset_rb": geometry.explicit[2]}
                if geometry.explicit is not None else None
            ),
        )
    if file_run is not None and file_run.coreset0:
        rec["searched"] = [
            {"source": c.source, "n_rb": c.n_rb, "n_symb": c.n_symb, "offset_rb": c.offset_rb, "parity": c.parity}
            for c in file_run.coreset0
        ]
    return rec


def run_cell_sib1(
    data_path: Path, *, pci: int, type0_pdcch: str, coreset0_index: int, common_scs_khz: int,
    ssb_scs_khz: int, pattern: str, pattern_source: str | None, duplex: str,
    sample_rate_hz: float, capture_centre_hz: float, ssb_freq_hz: float,
    binary: Path | None = None, asn1_binary: Path | None = None,
    timeout_s: float = runner.DEFAULT_TOOL_TIMEOUT_S,
) -> Sib1Outcome:
    """The SIB1 attempt for one CRC-confirmed PCI. Never raises for a tool
    problem; every outcome is a recorded `extra["sib1"]["status"]`."""
    extra: dict[str, Any] = {
        "requested": True, "pci": pci, "type0_pdcch": type0_pdcch,
        "validation": VALIDATION_NOTE,
        "first_symbol_assumed": 0, "mux_pattern_assumed": 1,
        "ssb_scs_khz": ssb_scs_khz, "common_scs_khz": common_scs_khz,
        "pattern": pattern, "pattern_source": pattern_source, "duplex": duplex,
        "sample_rate_hz": sample_rate_hz, "tool_ran": False,
    }

    if type0_pdcch != "present":
        extra.update(status=STATUS_NO_TYPE0_PDCCH, reason=(
            f"MIB k_SSB gives type0_pdcch {type0_pdcch!r}: no Type0-PDCCH CORESET#0 exists for this "
            "SSB, so no SIB1 is broadcast on it; the tool was not run"
        ))
        return Sib1Outcome(extra=extra)

    geometry = coreset0_geometry(ssb_scs_khz, common_scs_khz, coreset0_index)
    extra["coreset0"] = _geometry_record(geometry, None)
    extra["coreset0"]["index"] = coreset0_index
    if not geometry.usable:
        extra.update(status=STATUS_GEOMETRY_UNAVAILABLE, reason=geometry.reason)
        return Sib1Outcome(extra=extra)

    result: Sib1FileResult = runner.run_sib1_file(
        data_path, sample_rate_hz=sample_rate_hz, capture_centre_hz=capture_centre_hz,
        ssb_freq_hz=ssb_freq_hz, ssb_scs_khz=ssb_scs_khz, pattern=pattern, duplex=duplex,
        pci=pci, geometry=geometry, binary=binary, timeout_s=timeout_s,
        extra_args=tool_extra_args(),
    )
    extra["tool_ran"] = result.run is not None
    if result.run is None:
        extra.update(status=result.error_kind, reason=result.error)
        logger.warning("nr pci %d: SIB1 tool did not produce a result: %s (%s)", pci, result.error_kind, result.error)
        return Sib1Outcome(extra=extra)

    run = result.run
    extra["tool_status"] = run.summary.status
    extra["counters"] = dict(run.summary.counters)
    extra["tool_args"] = list(tool_extra_args())
    extra["timing_track"] = run.timing_track.as_dict() if run.timing_track is not None else None
    extra["tool_detail"] = run.summary.detail
    extra["tool_elapsed_s"] = run.summary.elapsed_s
    extra["first_symbol_assumed"] = run.start.first_symbol_assumed
    extra["mux_pattern_assumed"] = run.start.mux_pattern_assumed
    extra["coreset0"] = _geometry_record(geometry, run) | {"index": coreset0_index}
    extra["status"] = run.summary.status

    if run.mib is not None and run.mib.pci != pci:
        extra.update(status=STATUS_PCI_MISMATCH, reason=(
            f"the tool locked PCI {run.mib.pci}, not the hinted PCI {pci}; nothing taken from it"
        ))
        return Sib1Outcome(extra=extra)

    if run.mib is not None and (
        run.mib.coreset0_idx != coreset0_index or run.mib.scs_common_khz != common_scs_khz
    ):
        extra.update(status=STATUS_MIB_MISMATCH, reason=(
            f"the tool's MIB (controlResourceSetZero {run.mib.coreset0_idx}, common SCS "
            f"{run.mib.scs_common_khz} kHz) differs from the one CORESET#0 geometry was chosen from "
            f"({coreset0_index}, {common_scs_khz} kHz); nothing taken from it"
        ))
        return Sib1Outcome(extra=extra)

    if run.summary.status != runner.STATUS_DECODED:
        extra["reason"] = run.summary.detail or f"tool status {run.summary.status}"
        return Sib1Outcome(extra=extra)

    def asn1_runner(hex_text: str) -> runner.Asn1Result:
        return runner.run_sib1_asn1(hex_text, binary=asn1_binary)

    verdicts: list[dict[str, Any]] = []
    readings: list[Sib1Reading] = []
    accepted_parities: list[int] = []
    for tb in run.tbs:
        record, reading = evaluate_tb(tb, asn1_runner)
        verdicts.append(record)
        if reading is not None:
            readings.append(reading)
            if tb.parity is not None and tb.parity not in accepted_parities:
                accepted_parities.append(tb.parity)
    extra["tbs"] = verdicts
    extra["parity_used"] = accepted_parities or sorted({t.parity for t in run.tbs if t.parity is not None})

    agreed, distinct = reconcile(readings)
    if not readings:
        extra.update(status=STATUS_NO_ACCEPTED_SIB1, reason=(
            "the tool decoded PDSCH transport block(s) but none is an accepted SIB1 (see tbs)"
        ))
        return Sib1Outcome(extra=extra)
    if agreed is None:
        extra.update(status=STATUS_DISAGREEMENT, reason=(
            f"{len(distinct)} accepted SIB1 transport blocks disagree on (PLMN list, TAC, NCI); none picked"
        ))
        extra["disagreement"] = [r.as_dict() for r in distinct]
        logger.warning("nr pci %d: SIB1 readings disagree: %s", pci, extra["disagreement"])
        return Sib1Outcome(extra=extra)

    occurrences = sum(
        rec["occurrences"] for rec in verdicts if rec["verdict"] == VERDICT_ACCEPTED
    )
    extra["accepted_occurrences"] = occurrences
    extra["min_occurrences"] = NR_SIB1_MIN_OCCURRENCES
    if occurrences < NR_SIB1_MIN_OCCURRENCES:
        extra.update(status=STATUS_SINGLE_OCCURRENCE, reason=(
            f"an accepted SIB1 was seen in {occurrences} occasion(s) in total, fewer than the "
            f"{NR_SIB1_MIN_OCCURRENCES} required (the PDCCH correlation gate is off and the TB CRC is "
            "16 bits for small blocks, so one occurrence can be chance); identity not filled"
        ))
        extra["unconfirmed_identity"] = agreed.as_dict()
        return Sib1Outcome(extra=extra)

    plmn = Plmn(mcc=agreed.plmns[0][0], mnc=agreed.plmns[0][1])
    extra.update(status=STATUS_IDENTITY, reason="ok", identity=agreed.as_dict(), accepted_tbs=len(readings))
    return Sib1Outcome(extra=extra, plmn=plmn, tac=agreed.tac, cell_id=agreed.cell_id)
