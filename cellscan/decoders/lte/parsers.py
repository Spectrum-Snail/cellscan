# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure functions: srsue stdout text blob -> CellReport.

docs/ARCHITECTURE.md D5: parsers are pure functions over text, testable
without hardware. cellscan/decoders/lte/srsue_runner.py produces the text
blob; nothing here touches a subprocess or a file.

The two regexes match srsue's own print format strings exactly, confirmed by
reading the source rather than the observed log (docs/ARCHITECTURE.md D12's
successor rule, CLAUDE.md rule 2):

  srsue/src/phy/search.cc:204
    "Found Cell:  Mode=%s, PCI=%d, PRB=%d, Ports=%d, CP=%s, CFO=%.1f KHz\n"

  srsue/src/stack/upper/nas_idle_procedures.cc:88-89
    "Found PLMN:  Id=%s, TAC=%d"   (also mirrored to console())

`plmn_id_t::to_string()` (lib/include/srsran/interfaces/rrc_interface_types.h)
concatenates a 3-digit MCC string with a 2- or 3-digit MNC string, no
separator and no forced-width padding beyond what's already in the digit
count -- so the Id string is 5 or 6 digits, first 3 always MCC.

`cell_id` (docs/PLUGIN_CONTRACT.md §3, docs/ROADMAP.md M5) needs one field
`Found PLMN:` doesn't carry: the 28-bit `cellIdentity`. It's only present in
srsue's `--log.rrc_level debug` JSON dump of the decoded SIB1
(docs/srsran_usage.md 2026-08-18 addendum), confirmed there against the real
field names srsue's own ASN1 JSON serializer emits -- not against srsue's
one-line summary `SIB1 received, CellID=<n>`, which is a *different*,
non-spec value (same addendum: the JSON cellIdentity differs from the summary line's value
for the same SIB1 -- not a truncation of one another).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from cellscan.model.arfcn import (
    ArfcnError,
    OffRasterError,
    bands_containing_hz,
    hz_to_earfcn,
    nearest_earfcn,
)
from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.lte_constants import (
    LTE_MIB_DL_BANDWIDTH_PRB,
    LTE_PBCH_ANTENNA_PORT_COUNTS,
    LTE_PCI_COUNT,
    LTE_PRB_TO_BANDWIDTH_HZ,
)

# docs/ARCHITECTURE.md defines decode(self, capture: CaptureResult) with no
# band parameter, and CaptureResult itself carries no band -- an operator
# assertion that only the CLI layer has. What
# this module *can* do without guessing is resolve band/EARFCN from the
# capture's own centre frequency wherever exactly one transcribed band
# covers it (cellscan/model/arfcn.py, pure TS 36.101 geometry, not a
# operator assertion). Inside an overlap or
# outside every transcribed band, this comes back (None, None) rather than
# guessing -- docs/ROADMAP.md M1b is where operator-asserted band gets
# plumbed through the CLI for those cases.

logger = logging.getLogger("cellscan.decoders.lte.parsers")

# Canonical inverse lives in cellscan/model/lte_constants.py (CLAUDE.md rule
# 1: no bare numerals, one owner per mapping) -- kept as a module-level alias
# here since this name is already part of this module's public surface.
PRB_TO_LTE_BANDWIDTH_HZ = LTE_PRB_TO_BANDWIDTH_HZ

_FOUND_CELL_RE = re.compile(
    r"Found Cell:\s+Mode=(?P<mode>\S+?),\s*PCI=(?P<pci>\d+),\s*PRB=(?P<prb>\d+),\s*"
    r"Ports=(?P<ports>\d+),\s*CP=(?P<cp>\S+?),\s*CFO=(?P<cfo>-?[0-9.]+)\s*KHz"
)
_FOUND_PLMN_RE = re.compile(r"Found PLMN:\s+Id=(?P<id>\d{5,6}),\s*TAC=(?P<tac>\d+)")

# Matched directly against field names in srsue's JSON SIB1 dump (RRC debug
# level), not a full JSON parse -- the dump is embedded in a larger log
# stream with per-line timestamp prefixes on everything else, so it isn't
# valid standalone JSON to begin with. One field per line, per-field regex.
_CELL_IDENTITY_RE = re.compile(r'"cellIdentity":\s*"([01]{28})"')
_CELL_BARRED_RE = re.compile(r'"cellBarred":\s*"(notBarred|barred)"')
_FREQ_BAND_INDICATOR_RE = re.compile(r'"freqBandIndicator":\s*(\d+)')

_ENB_ID_BITS = 20  # docs/PLUGIN_CONTRACT.md §3: "Macro eNB ID is the 20 MSBs"


@dataclass(frozen=True)
class ParsedFoundCell:
    mode: str
    pci: int
    prb: int
    n_ports: int
    cp: str
    cfo_hz: float


# D48 (docs/ARCHITECTURE.md): machine-readable violation codes for a "Found
# Cell:" line whose fields fall outside the LTE specification domain -- see
# found_cell_violations() below. Order matches the order they're checked in.
VIOLATION_PCI_OUT_OF_RANGE = "pci_out_of_range"
VIOLATION_DL_PRB_NOT_MIB_ENCODABLE = "dl_prb_not_mib_encodable"
VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK = "n_ports_not_pbch_crc_mask"


def found_cell_violations(cell: ParsedFoundCell) -> tuple[str, ...]:
    """Which of `cell`'s fields, if any, cannot be a real PBCH decode.

    D48: srsue prints "Found Cell:" as soon as the PBCH CRC-16 passes
    (srsue/src/phy/search.cc:204), *before* its own `srsran_cell_isvalid()`
    check -- and PBCH's CRC is only 16 bits while srsue makes up to ~90
    blind decode attempts per radio frame (frame offsets x 1/2/4-port CRC
    masks, D38), each with roughly a 2^-16 chance of a false pass on noise.
    A false pass still has to unpack *some* MIB field values, and
    those can land outside what TS 36.331's MIB encoding or TS 36.211's PCI
    range can actually represent -- that's the tell.

"""
    violations: list[str] = []
    if cell.pci not in range(LTE_PCI_COUNT):
        violations.append(VIOLATION_PCI_OUT_OF_RANGE)
    if cell.prb not in LTE_MIB_DL_BANDWIDTH_PRB:
        violations.append(VIOLATION_DL_PRB_NOT_MIB_ENCODABLE)
    if cell.n_ports not in LTE_PBCH_ANTENNA_PORT_COUNTS:
        violations.append(VIOLATION_N_PORTS_NOT_PBCH_CRC_MASK)
    return tuple(violations)


@dataclass(frozen=True)
class RejectedFoundCell:
    """A "Found Cell:" line srsue itself would have discarded (D48) -- kept
    only as a diagnostic, never as a source for any CellReport field."""

    cell: ParsedFoundCell
    violations: tuple[str, ...]

    def as_diagnostic(self) -> dict:
        return {
            "pci": self.cell.pci,
            "prb": self.cell.prb,
            "n_ports": self.cell.n_ports,
            "cp": self.cell.cp,
            "mode": self.cell.mode,
            "cfo_hz": self.cell.cfo_hz,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class ParsedFoundPlmn:
    mcc: str
    mnc: str
    tac: int


@dataclass(frozen=True)
class ParsedMetrics:
    """docs/ROADMAP.md M8. Only `rsrp_dbm` and `snr_db` -- srsue's CSV metrics
    writer (srsue/src/metrics_csv.cc set_metrics_helper()) never writes rssi
    or rsrq columns at all, even though the underlying ch_metrics_t struct
    carries both (srsue/hdr/phy/phy_metrics.h). Confirmed by reading the
    writer, not assumed: the header row it emits is `rsrp;pl;cfo` for
    channel metrics and `dl_snr` (= phy.ch[r].sinr) further along, with no
    `rssi` or `rsrq` field anywhere in the row. rssi_dbm and rsrq_db are
    therefore always null from this source -- not modifiable without editing
    external/srsRAN_4G, which CLAUDE.md forbids.
    """

    rsrp_dbm: float
    snr_db: float


_METRICS_CSV_HEADER_PREFIX = "time;cc;earfcn;pci;rsrp;pl;cfo;"
_METRICS_CSV_COLUMNS = (
    "time", "cc", "earfcn", "pci", "rsrp", "pl", "cfo",
    "pci_neigh", "rsrp_neigh", "cfo_neigh",
    "dl_mcs", "dl_snr", "dl_turbo", "dl_brate", "dl_bler",
    "ul_ta", "distance_km", "speed_kmph", "ul_mcs", "ul_buff", "ul_brate", "ul_bler",
    "rf_o", "rf_u", "rf_l", "is_attached",
    "proc_rmem", "proc_rmem_kB", "proc_vmem_kB", "sys_mem", "sys_load", "thread_count",
)


def parse_metrics_csv(text: str, pci: int) -> ParsedMetrics | None:
    """The last metrics row for `pci` in srsue's `--general.metrics_csv_enable`
    output, or None if the file is empty, has no header, or never reports
    that PCI (e.g. metrics ticked before cell search locked).

    Takes the *last* matching row, not the first: later samples reflect a
    more settled lock than the first tick right after acquisition.
    """
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if not lines or not lines[0].startswith(_METRICS_CSV_HEADER_PREFIX):
        return None

    pci_idx = _METRICS_CSV_COLUMNS.index("pci")
    rsrp_idx = _METRICS_CSV_COLUMNS.index("rsrp")
    snr_idx = _METRICS_CSV_COLUMNS.index("dl_snr")

    result: ParsedMetrics | None = None
    for line in lines[1:]:
        fields = line.split(";")
        if len(fields) <= max(pci_idx, rsrp_idx, snr_idx):
            continue
        try:
            row_pci = int(fields[pci_idx])
        except ValueError:
            continue
        if row_pci != pci:
            continue
        try:
            result = ParsedMetrics(rsrp_dbm=float(fields[rsrp_idx]), snr_db=float(fields[snr_idx]))
        except ValueError:
            continue
    return result


@dataclass(frozen=True)
class ParsedSib1:
    cell_id_hex: str          # "0x0000001" (illustrative) -- docs/PLUGIN_CONTRACT.md §3 format
    enb_id: int                # 20 MSBs of cellIdentity
    cell_sector_id: int        # 8 LSBs of cellIdentity
    cell_barred: bool | None   # None if the field wasn't present to parse
    freq_band_indicator: int | None


def _parsed_found_cell_from_match(match: re.Match[str]) -> ParsedFoundCell:
    return ParsedFoundCell(
        mode=match["mode"],
        pci=int(match["pci"]),
        prb=int(match["prb"]),
        n_ports=int(match["ports"]),
        cp=match["cp"],
        cfo_hz=float(match["cfo"]) * 1000.0,  # source prints KHz
    )


def parse_found_cells(text: str) -> list[ParsedFoundCell]:
    """Every `Found Cell:` line in `text`, in the order srsue printed them."""
    return [_parsed_found_cell_from_match(m) for m in _FOUND_CELL_RE.finditer(text)]


def parse_rejected_found_cells(text: str) -> list[RejectedFoundCell]:
    """Every `Found Cell:` line in `text` whose fields fall outside the LTE
    specification domain (D48) -- kept as diagnostics only."""
    rejected = []
    for cell in parse_found_cells(text):
        violations = found_cell_violations(cell)
        if violations:
            rejected.append(RejectedFoundCell(cell=cell, violations=violations))
    return rejected


def parse_found_cell(text: str) -> ParsedFoundCell | None:
    """First spec-valid `Found Cell:` line in `text`, or None if there isn't
    one.

    A line outside the spec domain (`found_cell_violations` non-empty) is
    therefore never a candidate for the report: this returns the first
    semantically valid `Found Cell:` candidate that survives these checks --
    not necessarily the first line srsue's own `srsran_cell_isvalid()` would
    have accepted, since that check is not reproduced here (D48 only rejects
    what is spec-*impossible*). Each rejected line is logged at WARNING and,
    via `build_cell_report`, recorded in the report's
    `extra["rejected_found_cells"]` diagnostic -- never used to populate any
    CellReport field (CLAUDE.md rule 8).

    Semantic validity is a necessary check, not independent proof of a real
    LTE cell: a false PBCH CRC-16 pass whose randomly-unpacked fields happen
    to land inside all three legal domains (in-range PCI, MIB-encodable PRB,
    a legal port count) passes every check here exactly as a genuine
    acquisition would. Distinguishing those two cases needs evidence this
    function does not have -- decode repeatability, Stage C agreement, or a
    higher-layer decode -- and is an open follow-up
    (`docs/ROADMAP.md` "LTE decoder-backed confirmation from independent
    evidence"), not something this parser claims to do.
    """
    for cell in parse_found_cells(text):
        violations = found_cell_violations(cell)
        if violations:
            logger.warning(
                "rejecting out-of-spec Found Cell line: PCI=%d PRB=%d Ports=%d "
                "violations=%s -- srsue's own srsran_cell_isvalid() would have "
                "discarded this too (D48)",
                cell.pci, cell.prb, cell.n_ports, violations,
            )
            continue
        return cell
    return None


def parse_found_plmn(text: str) -> ParsedFoundPlmn | None:
    """First `Found PLMN:` line in `text`, or None if there isn't one.

    srsue can report more than one PLMN per cell (NAS iterates
    `found_plmns`); only the first is used here, matching the single M2
    result this plugin was built against. Revisit if a multi-PLMN cell is
    ever actually observed.
    """
    match = _FOUND_PLMN_RE.search(text)
    if match is None:
        return None
    plmn_id = match["id"]
    return ParsedFoundPlmn(mcc=plmn_id[:3], mnc=plmn_id[3:], tac=int(match["tac"]))


def parse_cell_identity(text: str) -> ParsedSib1 | None:
    """The 28-bit `cellIdentity` and its neighbours from srsue's RRC-debug
    JSON SIB1 dump, or None if that dump isn't in `text` at all (RRC debug
    wasn't on, or SIB1 was never decoded -- docs/ROADMAP.md M5's "if
    cellIdentity is not obtainable at any log level, say so plainly" case).
    """
    match = _CELL_IDENTITY_RE.search(text)
    if match is None:
        return None

    bits = match.group(1)
    value = int(bits, 2)
    enb_id = value >> (28 - _ENB_ID_BITS)
    cell_sector_id = value & ((1 << (28 - _ENB_ID_BITS)) - 1)
    cell_id_hex = f"0x{value:07X}"

    barred_match = _CELL_BARRED_RE.search(text)
    cell_barred = barred_match.group(1) == "barred" if barred_match else None

    band_match = _FREQ_BAND_INDICATOR_RE.search(text)
    freq_band_indicator = int(band_match.group(1)) if band_match else None

    return ParsedSib1(
        cell_id_hex=cell_id_hex,
        enb_id=enb_id,
        cell_sector_id=cell_sector_id,
        cell_barred=cell_barred,
        freq_band_indicator=freq_band_indicator,
    )


def _resolve_band_and_arfcn(centre_freq_hz: float) -> tuple[int | None, int | None]:
    """Band needs only an unambiguous covering row (bands_containing_hz);
    EARFCN additionally needs the frequency to sit exactly on the 100 kHz
    raster (hz_to_earfcn), which catalogue-sourced centre frequencies often
    don't -- they may be estimated, not
    guaranteed on-raster. Found 2026-08-18: treating "off-raster" and "no
    band" as the same failure blanked out `band` on every catalogue
    frequency that wasn't already round (e.g. 2129.75 MHz -> band 1
    unambiguously, but 50 kHz off-raster), which is a much bigger loss than
    what OffRasterError is actually about. So band and EARFCN are resolved
    independently: an ambiguous or unknown band leaves both null (nothing
    to snap into); an unambiguous band with an off-raster frequency still
    reports that band, with EARFCN snapped via nearest_earfcn and the
    residual offset logged rather than silently dropped.
    """
    bands = bands_containing_hz(centre_freq_hz)
    if len(bands) != 1:
        logger.debug(
            "could not resolve a unique band for %.0f Hz: %s",
            centre_freq_hz, "no covering band" if not bands else f"ambiguous: {bands}",
        )
        return None, None
    band = bands[0]

    try:
        arfcn = hz_to_earfcn(centre_freq_hz, band)
    except OffRasterError:
        match = nearest_earfcn(centre_freq_hz, band)
        logger.debug(
            "%.0f Hz is %+.0f Hz off the EARFCN raster in band %d; snapped to EARFCN %d",
            centre_freq_hz, match.offset_hz, band, match.earfcn,
        )
        arfcn = match.earfcn
    except ArfcnError as exc:  # pragma: no cover -- band is already confirmed valid above
        logger.debug("could not resolve EARFCN for %.0f Hz in band %d: %s", centre_freq_hz, band, exc)
        arfcn = None

    return band, arfcn


def build_cell_report(
    text: str,
    *,
    centre_freq_hz: float,
    timestamp_utc: str,
    decoder: str,
    source: str,
    metrics: ParsedMetrics | None = None,
    rssi_dbm: float | None = None,
    decode_timing: dict[str, object] | None = None,
) -> CellReport:
    """Turn one srsue run's stdout into one CellReport.

    docs/PLUGIN_CONTRACT.md §2 rule 2: `confidence` is "decoded" only when
    every non-null field came from a CRC-checked transmission -- Found Cell
    alone (MIB, CRC-checked) without Found PLMN (SIB1, also CRC-checked) is
    "partial"; neither line at all is "unverified". D6: a partial report is
    still a valid, returned CellReport, never dropped.

    `rssi_dbm` is the capture's own uncalibrated in-band power figure
    (docs/ROADMAP.md M9 item 3: `ota:rms_dbfs + ota:reference_level_readback_dbm`
    from the `.sigmf-meta`, read by the caller since it has nothing to do with
    srsue's output) -- present regardless of whether a cell was found, since
    it describes the capture, not the decode.

"""
    cell = parse_found_cell(text)
    plmn = parse_found_plmn(text)
    band, arfcn = _resolve_band_and_arfcn(centre_freq_hz)
    base_extra: dict[str, object] = {}
    if rssi_dbm is not None:
        base_extra["power_calibrated"] = False
    rejected = parse_rejected_found_cells(text)
    if rejected:
        base_extra["rejected_found_cells"] = [r.as_diagnostic() for r in rejected]
    if decode_timing:
        base_extra["decode_timing"] = decode_timing

    if cell is None:
        return CellReport(
            schema_version=SCHEMA_VERSION,
            technology="lte",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=centre_freq_hz,
            bandwidth_hz=None,
            arfcn=arfcn,
            band=band,
            cell_id=None,
            pci=None,
            plmn=None,
            tac_lac=None,
            rssi_dbm=rssi_dbm,
            rsrp_dbm=None,
            rsrq_db=None,
            snr_db=None,
            decoder=decoder,
            source=source,
            confidence="unverified",
            extra=base_extra,
        )

    bandwidth_hz = PRB_TO_LTE_BANDWIDTH_HZ.get(cell.prb)
    if bandwidth_hz is None:
        logger.warning("PRB=%d has no entry in LTE_BANDWIDTH_HZ_TO_PRB", cell.prb)

    extra = {
        **base_extra,
        "n_ports": cell.n_ports,
        "cp": cell.cp.lower(),
        "cfo_hz": cell.cfo_hz,
        "mode": cell.mode,
        "dl_prb": cell.prb,
    }

    # docs/ROADMAP.md M8/M9. rsrq_db stays null regardless -- see
    # ParsedMetrics' docstring: srsue's CSV metrics writer never emits it.
    # `power_calibrated` is recorded alongside any populated figure per
    # docs/REPORTING.md §7: reflevel = -gain_db is a convention, not a
    # calibration.
    rsrp_dbm = metrics.rsrp_dbm if metrics else None
    snr_db = metrics.snr_db if metrics else None
    if metrics is not None:
        extra["power_calibrated"] = False

    if plmn is None:
        return CellReport(
            schema_version=SCHEMA_VERSION,
            technology="lte",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=centre_freq_hz,
            bandwidth_hz=bandwidth_hz,
            arfcn=arfcn,
            band=band,
            cell_id=None,
            pci=cell.pci,
            plmn=None,
            tac_lac=None,
            rssi_dbm=rssi_dbm,
            rsrp_dbm=rsrp_dbm,
            rsrq_db=None,
            snr_db=snr_db,
            decoder=decoder,
            source=source,
            confidence="partial",
            extra=extra,
        )

    sib1 = parse_cell_identity(text)
    if sib1 is None:
        logger.warning(
            "Found PLMN but no cellIdentity in the RRC debug dump -- "
            "cell_id will be null. docs/ROADMAP.md M5: say so plainly, "
            "don't guess it."
        )
        cell_id = None
    else:
        cell_id = sib1.cell_id_hex
        extra["enb_id"] = sib1.enb_id
        extra["cell_sector_id"] = sib1.cell_sector_id
        if sib1.cell_barred is not None:
            extra["cell_barred"] = sib1.cell_barred
        if sib1.freq_band_indicator is not None:
            extra["freq_band_indicator"] = sib1.freq_band_indicator

    return CellReport(
        schema_version=SCHEMA_VERSION,
        technology="lte",
        timestamp_utc=timestamp_utc,
        centre_freq_hz=centre_freq_hz,
        bandwidth_hz=bandwidth_hz,
        arfcn=arfcn,
        band=band,
        cell_id=cell_id,
        pci=cell.pci,
        plmn=Plmn(mcc=plmn.mcc, mnc=plmn.mnc),
        tac_lac=plmn.tac,
        rssi_dbm=rssi_dbm,
        rsrp_dbm=rsrp_dbm,
        rsrq_db=None,
        snr_db=snr_db,
        decoder=decoder,
        source=source,
        confidence="decoded",
        extra=extra,
    )
