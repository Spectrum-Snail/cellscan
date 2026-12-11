# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure functions: grgsm_decode stdout text blob -> CellReport.

docs/ARCHITECTURE.md D5: parsers are pure functions over text, testable
without hardware. cellscan/decoders/gsm/grgsm_runner.py produces the text
blob; nothing here touches a subprocess.

grgsm_decode's `-v` output is `gr::gsm::message_printer`
(/usr/src/gr-gsm/lib/misc_utils/message_printer_impl.cc): one line per
message, `"<frame_nr> <fn_count>:  <hex bytes, space-separated>\n"`. Every
line printed this way has already passed a Fire-code CRC check --
`control_channels_decoder_impl::decode()` (/usr/src/gr-gsm/lib/decoding/
control_channels_decoder_impl.cc) only forwards a message when
`gsm0503_xcch_decode()` returns other than -1, i.e. the CRC passed. This is
what makes `confidence: "decoded"` (docs/PLUGIN_CONTRACT.md §2 rule 2) true
for every field pulled from a parsed frame here -- there is no separate
"detected but CRC failed" case to distinguish, unlike LTE's MIB/SIB1 split.

Each message is exactly 23 bytes (`DATA_BYTES` in the same .cc file):
  byte 0        L2 pseudo-length octet (TS 44.006 §3.5) -- not consumed
  byte 1        skip indicator (high nibble) | protocol discriminator (low)
  byte 2        RR message type
  bytes 3-22    message body, layout depends on message type

System Information Type 3 (TS 44.018 §9.1.35) body, confirmed field-by-field
against a real decode in the M10 spike (docs/GSM_DECODER.md):
  bytes 3-4     Cell Identity (TS 44.018 §10.5.1.1)
  bytes 5-9     Location Area Identification (§10.5.1.3): MCC/MNC (3) + LAC (2)
  bytes 10-22   Control Channel Description, Cell Options, Cell Selection
                Parameters, RACH Control Parameters, SI3 Rest Octets -- not
                needed for docs/PLUGIN_CONTRACT.md's CellReport fields

BSIC (docs/PLUGIN_CONTRACT.md §3's GSM `extra` field) is not obtainable from
this output: it is decoded from the SCH burst during synchronization, inside
`gr::gsm::receiver`, and never forwarded as a message -- confirmed by reading
/usr/src/gr-gsm/lib/receiver/receiver_impl.cc, where the BSIC decode result
is consumed internally for `C0` timing and not emitted on any message port.
`extra["bsic"]` is therefore always `None` here (CLAUDE.md rule 8: null, not
a guess).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from cellscan.model.cell_report import SCHEMA_VERSION, CellReport, Plmn
from cellscan.model.gsm_arfcn import GsmArfcnError, hz_to_gsm_arfcn
from cellscan.model.gsm_constants import (
    CHANNEL_SPACING_HZ,
    GSM_ARFCN_BANDS,
    RR_MESSAGE_TYPE_SYSTEM_INFORMATION_3,
    RR_PROTOCOL_DISCRIMINATOR,
)

logger = logging.getLogger("cellscan.decoders.gsm.parsers")

# message_printer_impl.cc: "<frame_nr>" <fn_count> ": " then " xx" per byte.
_MESSAGE_LINE_RE = re.compile(
    r"^\s*\d+\s+\d+:\s+(?P<hex>(?:[0-9a-fA-F]{2}\s*)+)$"
)

_SI3_MIN_LEN = 10  # bytes 0-9: pseudo-length, PD, msg type, CI (2), LAI (5)


@dataclass(frozen=True)
class ParsedSystemInformation3:
    cell_identity: int  # 16-bit, TS 44.018 §10.5.1.1
    mcc: str
    mnc: str
    lac: int  # 16-bit, TS 44.018 §10.5.1.3


def parse_frames(text: str) -> list[bytes]:
    """Every message_printer line in `text`, decoded from hex to bytes.

    A line that doesn't match the expected format (log noise, a truncated
    final line) is skipped and logged at DEBUG rather than raising --
    mirroring cellscan/decoders/lte/parsers.py's tolerance of surrounding
    log text.
    """
    frames: list[bytes] = []
    for line in text.splitlines():
        match = _MESSAGE_LINE_RE.match(line)
        if match is None:
            continue
        hex_bytes = match.group("hex").split()
        try:
            frames.append(bytes(int(b, 16) for b in hex_bytes))
        except ValueError:
            logger.debug("unparseable hex on line: %r", line)
    return frames


def parse_output_counters(text: str) -> dict[str, object]:
    """Counters over one `grgsm_decode -v` stdout blob (M27).

    Only what that output actually contains: `message_printer` lines (see the
    module docstring) and anything that is not one. `grgsm_decode` emits no
    synchronisation, burst or CRC-failure counter on stdout or stderr --
    stderr was empty in all 135 corpus runs (tests/data/grgsm_*), so there is
    nothing to parse there and nothing is invented. Message types are
    reported as the raw RR message-type octet in hex; only SI3 is named,
    because it is the only one this module's constants name.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    frames = parse_frames(text)
    rr = [f for f in frames if _is_rr_frame(f)]
    types: dict[str, int] = {}
    for frame in rr:
        key = f"0x{frame[2]:02x}"
        types[key] = types.get(key, 0) + 1
    return {
        "n_output_lines": len(lines),
        "n_message_frames": len(frames),
        "n_unparsed_lines": len(lines) - len(frames),
        "n_rr_frames": len(rr),
        "n_non_rr_frames": len(frames) - len(rr),
        "rr_message_types": dict(sorted(types.items())),
        "n_si3_frames": sum(1 for f in rr if parse_system_information_3(f) is not None),
    }


def _is_rr_frame(frame: bytes) -> bool:
    return len(frame) >= 3 and (frame[1] & 0x0F) == RR_PROTOCOL_DISCRIMINATOR


def _decode_mcc_mnc(o1: int, o2: int, o3: int) -> tuple[str, str]:
    """TS 24.008 §10.5.1.3 MCC/MNC digit packing.

    octet1: digit1 (low nibble), digit2 (high nibble)
    octet2: digit3 (low nibble), MNC digit3 or 0xF filler (high nibble)
    octet3: MNC digit1 (low nibble), MNC digit2 (high nibble)
    """
    d1, d2 = o1 & 0x0F, (o1 >> 4) & 0x0F
    d3, mnc3 = o2 & 0x0F, (o2 >> 4) & 0x0F
    mnc1, mnc2 = o3 & 0x0F, (o3 >> 4) & 0x0F
    mcc = f"{d1}{d2}{d3}"
    mnc = f"{mnc1}{mnc2}" if mnc3 == 0xF else f"{mnc1}{mnc2}{mnc3}"
    return mcc, mnc


def parse_system_information_3(frame: bytes) -> ParsedSystemInformation3 | None:
    if len(frame) < _SI3_MIN_LEN or not _is_rr_frame(frame):
        return None
    if frame[2] != RR_MESSAGE_TYPE_SYSTEM_INFORMATION_3:
        return None
    cell_identity = (frame[3] << 8) | frame[4]
    mcc, mnc = _decode_mcc_mnc(frame[5], frame[6], frame[7])
    lac = (frame[8] << 8) | frame[9]
    return ParsedSystemInformation3(cell_identity=cell_identity, mcc=mcc, mnc=mnc, lac=lac)


def _resolve_band_and_arfcn(centre_freq_hz: float) -> tuple[str | None, int | None]:
    """Best-effort ARFCN/band-name resolution from the tuned centre alone.

    Mirrors cellscan/decoders/lte/parsers.py's _resolve_band_and_arfcn:
    pure TS 45.005 geometry, independent of whether anything decoded. GSM's
    `CellReport.band` is `int | None` per the frozen contract, and TS 45.005
    bands have no numeric identifier the way E-UTRA bands do -- so the band
    *name* (e.g. "P-GSM-900") goes in extra, and this function's band-name
    return value is for that, not for CellReport.band directly.
    """
    try:
        arfcn = hz_to_gsm_arfcn(centre_freq_hz)
    except GsmArfcnError as exc:
        logger.debug("could not resolve GSM ARFCN for %.0f Hz: %s", centre_freq_hz, exc)
        return None, None
    for band in GSM_ARFCN_BANDS:
        if band.arfcn_low <= arfcn <= band.arfcn_high:
            return band.name, arfcn
    return None, arfcn  # pragma: no cover -- hz_to_gsm_arfcn only returns an in-band ARFCN


def build_cell_report(
    text: str,
    *,
    centre_freq_hz: float,
    timestamp_utc: str,
    decoder: str,
    source: str,
    rssi_dbm: float | None = None,
    diagnostics: dict[str, object] | None = None,
) -> CellReport:
    """Turn one grgsm_decode run's stdout into one CellReport.

    docs/PLUGIN_CONTRACT.md §2 rule 2: every message_printer line has
    already passed a CRC check (this module's docstring), so there is no
    "CRC failed" case here the way LTE distinguishes MIB-only from SIB1 --
    only "nothing decoded at all" (unverified) vs. "some RR frame decoded
    but not SI3" (partial, no PLMN/cell identity yet) vs. "SI3 decoded"
    (decoded, full identity). D6: a partial or unverified report is still a
    valid, returned CellReport, never dropped.
    """
    frames = parse_frames(text)
    rr_frames = [f for f in frames if _is_rr_frame(f)]
    band_name, arfcn = _resolve_band_and_arfcn(centre_freq_hz)
    base_extra: dict[str, object] = {"bsic": None}  # see module docstring
    if band_name is not None:
        base_extra["gsm_band"] = band_name
    if rssi_dbm is not None:
        base_extra["power_calibrated"] = False
    if diagnostics is not None:
        # M27: new, additive key only; no field above or below reads it.
        base_extra["grgsm_decode"] = diagnostics

    if not rr_frames:
        return CellReport(
            schema_version=SCHEMA_VERSION,
            technology="gsm",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=centre_freq_hz,
            bandwidth_hz=None,
            arfcn=arfcn,
            band=None,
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

    si3 = next(
        (m for f in rr_frames if (m := parse_system_information_3(f)) is not None), None
    )

    if si3 is None:
        return CellReport(
            schema_version=SCHEMA_VERSION,
            technology="gsm",
            timestamp_utc=timestamp_utc,
            centre_freq_hz=centre_freq_hz,
            bandwidth_hz=CHANNEL_SPACING_HZ,
            arfcn=arfcn,
            band=None,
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
            confidence="partial",
            extra=base_extra,
        )

    return CellReport(
        schema_version=SCHEMA_VERSION,
        technology="gsm",
        timestamp_utc=timestamp_utc,
        centre_freq_hz=centre_freq_hz,
        bandwidth_hz=CHANNEL_SPACING_HZ,
        arfcn=arfcn,
        band=None,
        cell_id=f"{si3.lac}-{si3.cell_identity}",
        pci=None,
        plmn=Plmn(mcc=si3.mcc, mnc=si3.mnc),
        tac_lac=si3.lac,
        rssi_dbm=rssi_dbm,
        rsrp_dbm=None,
        rsrq_db=None,
        snr_db=None,
        decoder=decoder,
        source=source,
        confidence="decoded",
        extra=base_extra,
    )
