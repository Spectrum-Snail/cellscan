# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure functions: ssb_file_test output text -> NR MIB records.

docs/ARCHITECTURE.md D5: parsers are pure functions over text, testable
without hardware. cellscan/decoders/nr/ssb_file_test_runner.py produces the
text; nothing here touches a subprocess or a file.

Stage D's boundaries (docs/M11_NR5G_PLAN.md) stop short of a CellReport:
there is no NR plugin, no CLI subcommand and no store integration until
Stage F, so this module's output type is a MIB record, not a CellReport.

Three regexes, matched against srsRAN's own print format strings rather than
against the observed log (CLAUDE.md rule 2, docs/ARCHITECTURE.md D12's
successor rule):

  lib/src/phy/sync/test/ssb_file_test.c:203
    INFO("measure - search pci=%d %s", N_id, str)
  lib/src/phy/common/phy_common_nr.c:436  (the %s above)
    "rsrp=%+.1f epre=%+.1f n0=%+.1f snr=%+.1f cfo=%+.1f cfo_max=%.0f delay=%+.1f"

  lib/src/phy/sync/test/ssb_file_test.c:214
    INFO("search - t_offset=%d pci=%d %s crc=%s", ...)
  lib/src/phy/phch/pbch_msg_nr.c:145  (the %s above)
    "payload=" <hex> " sfn_lsb=%d ssb_idx=%d k_ssb_msb=%d hrf=%d "
    -- note the trailing space, which is why the observed line has two
    spaces before `crc=`.

  lib/src/phy/sync/test/ssb_file_test.c:229
    INFO("PBCH-MIB: %s", mib_info)
  lib/src/phy/phch/pbch_msg_nr.c:173  (the %s above)
    "sfn=%d ssb_idx=%d hrf=%c scs=%d ssb_offset=%d dmrs_typeA_pos=%s "
    "coreset0=%d ss0=%d barred=%c intra_freq_reselection=%c spare=%d"

Two traps this module exists to not fall into
-----------------------------------------------------------------------
1. **The `measure` line is not a detection** (docs/NR_DECODER.md §4.7).
   `srsran_ssb_csi_search()` is an ungated argmax and always names a PCI, on
   any input, including noise. `parse_measurement()` therefore returns
   *diagnostics* -- rsrp, snr, cfo -- and its `pci` field is deliberately
   named `argmax_pci` so nothing downstream can mistake it for an identity.

2. **The `PBCH-MIB` line is printed unconditionally**, including after a
   crc=KO search, where it reports the zeroed struct as a plausible-looking
   MIB. `parse_ssb_file_test()`
   therefore gates the MIB on `crc=OK` on the `search` line and leaves
   `mib=None` otherwise -- CLAUDE.md rule 8, and the single most likely way
   for this parser to invent a cell that is not there.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from typing import Any

from cellscan.model.nr_constants import (
    K_SSB_NO_TYPE0_PDCCH_IN_GSCN_RANGE_FR1,
    K_SSB_OTHER_SSB_FIRST_FR1,
    K_SSB_OTHER_SSB_LAST_FR1,
    K_SSB_RESERVED_FR1,
    K_SSB_TYPE0_PDCCH_MAX_FR1,
    MIB_SSB_SUBCARRIER_OFFSET_MAX,
    SEARCH_SPACE_ZERO_INDEX_BITS,
    TYPE0_PDCCH_NONE_IN_GSCN_RANGE,
    TYPE0_PDCCH_OTHER_SSB_OFFSET,
    TYPE0_PDCCH_PRESENT,
    TYPE0_PDCCH_RESERVED,
)

logger = logging.getLogger("cellscan.decoders.nr.parsers")


def type0_pdcch_status(k_ssb: int) -> str:
    """Classify an assembled FR1 k_SSB (corrected 2026-10-11, D82).

    The FR1 rule is applied unconditionally: every carrier this project
    handles is FR1 (the in-scope NR bands are n1..n78 below 6 GHz), and the
    parser has no FR knowledge. For FR2 the limit would be 11, not 23.
    PROVENANCE LIMIT: the TS 38.213 clause 13 text is not in the repository;
    see nr_constants.py (TODO(spec)).
    """
    if k_ssb <= K_SSB_TYPE0_PDCCH_MAX_FR1:
        return TYPE0_PDCCH_PRESENT
    if K_SSB_OTHER_SSB_FIRST_FR1 <= k_ssb <= K_SSB_OTHER_SSB_LAST_FR1:
        return TYPE0_PDCCH_OTHER_SSB_OFFSET
    if k_ssb == K_SSB_RESERVED_FR1:
        return TYPE0_PDCCH_RESERVED
    if k_ssb == K_SSB_NO_TYPE0_PDCCH_IN_GSCN_RANGE_FR1:
        return TYPE0_PDCCH_NONE_IN_GSCN_RANGE
    raise ValueError(f"k_SSB {k_ssb} outside the 5-bit FR1 range 0..31")


def type0_pdcch_fields(
    k_ssb: int, coreset0: int, search_space_zero: int
) -> dict[str, Any]:
    """The explicit `type0_pdcch` keys for a report's `extra`. For k_SSB 31 the
    GSCN range offsets are N_start = controlResourceSetZero value and
    N_end = searchSpaceZero value (the range is [N_ref - N_start, N_ref + N_end])."""
    status = type0_pdcch_status(k_ssb)
    fields: dict[str, Any] = {"type0_pdcch": status}
    if status == TYPE0_PDCCH_NONE_IN_GSCN_RANGE:
        fields["type0_pdcch_gscn_n_start"] = coreset0
        fields["type0_pdcch_gscn_n_end"] = search_space_zero
    return fields

_MEASURE_RE = re.compile(
    r"measure - search pci=(?P<pci>\d+)\s+"
    r"rsrp=(?P<rsrp>[-+][0-9.]+)\s+epre=(?P<epre>[-+][0-9.]+)\s+"
    r"n0=(?P<n0>[-+][0-9.]+)\s+snr=(?P<snr>[-+][0-9.]+)\s+"
    r"cfo=(?P<cfo>[-+][0-9.]+)\s+cfo_max=(?P<cfo_max>[0-9.]+)\s+"
    r"delay=(?P<delay>[-+][0-9.]+)"
)

_SEARCH_RE = re.compile(
    r"search - t_offset=(?P<t_offset>\d+)\s+pci=(?P<pci>\d+)\s+"
    r"payload=\[(?P<payload>[0-9a-f ]*)\]\s+"
    r"sfn_lsb=(?P<sfn_lsb>\d+)\s+ssb_idx=(?P<ssb_idx>\d+)\s+"
    r"k_ssb_msb=(?P<k_ssb_msb>\d+)\s+hrf=(?P<hrf>\d+)\s+"
    r"crc=(?P<crc>OK|KO)"
)

_MIB_RE = re.compile(
    r"PBCH-MIB:\s+sfn=(?P<sfn>\d+)\s+ssb_idx=(?P<ssb_idx>\d+)\s+"
    r"hrf=(?P<hrf>[yn])\s+scs=(?P<scs>\d+)\s+ssb_offset=(?P<ssb_offset>\d+)\s+"
    r"dmrs_typeA_pos=(?P<dmrs>pos2|pos3)\s+"
    r"coreset0=(?P<coreset0>\d+)\s+ss0=(?P<ss0>\d+)\s+"
    r"barred=(?P<barred>[yn])\s+intra_freq_reselection=(?P<ifr>[yn])\s+"
    r"spare=(?P<spare>\d+)"
)


@dataclass(frozen=True)
class ParsedSsbMeasurement:
    """The `measure` line. Diagnostics only -- see trap 1 in the module
    docstring. `argmax_pci` is the ungated argmax of `srsran_ssb_csi_search()`
    and is **not** a cell identity; the identity is `ParsedSsbSearch.pci` on a
    crc=OK line."""

    argmax_pci: int
    rsrp_dbfs: float
    epre_dbfs: float
    n0_dbfs: float
    snr_db: float
    cfo_hz: float
    cfo_max_hz: float
    delay_us: float


@dataclass(frozen=True)
class ParsedSsbSearch:
    """The `search` line -- the only line that says whether a cell is there.

    docs/NR_DECODER.md §4.7: "a cell is crc=OK on the `search` line. Nothing
    else is." The CRC is PBCH's CRC-24C, and it is scrambled with the PCI, so
    a pass is also independent confirmation of `pci`.
    """

    t_offset: int
    pci: int
    payload_hex: str      # e.g. "5f f5 a4" -- the 3-byte PBCH transport block
    sfn_lsb: int
    ssb_idx: int
    k_ssb_msb: int
    hrf: bool
    crc_ok: bool


@dataclass(frozen=True)
class ParsedNrMib:
    """The `PBCH-MIB` line, unpacked by `srsran_pbch_msg_nr_mib_unpack()`.

    Only meaningful when the accompanying `search` line was crc=OK -- trap 2
    in the module docstring.
    """

    sfn: int
    ssb_idx: int
    hrf: bool
    subcarrier_spacing_common_khz: int
    ssb_subcarrier_offset: int          # the 4-bit TS 38.331 IE
    k_ssb: int                          # the assembled 5-bit FR1 value
    dmrs_type_a_position: int           # 2 or 3
    coreset_zero_index: int             # pdcch-ConfigSIB1 4 MSBs
    search_space_zero_index: int        # pdcch-ConfigSIB1 4 LSBs
    pdcch_config_sib1: int              # the whole 8-bit field
    cell_barred: bool                   # True == barred
    intra_freq_reselection_allowed: bool
    spare: int

    @property
    def sib1_present(self) -> bool:
        """True iff the SSB has a Type0-PDCCH CSS set, i.e. FR1 k_SSB <= 23
        (TS 38.213 clause 13; provenance limit and TODO(spec) in
        nr_constants.py). **Corrected 2026-10-11 (D82):** this used to be
        `pdcch_config_sib1 != 0`, which is wrong -- for k_SSB > 23 the field
        is not a CORESET#0 index pair at all. See `type0_pdcch`."""
        return self.type0_pdcch == TYPE0_PDCCH_PRESENT

    @property
    def type0_pdcch(self) -> str:
        """"present" | "other_ssb_offset" | "reserved" | "none_in_gscn_range"."""
        return type0_pdcch_status(self.k_ssb)


@dataclass(frozen=True)
class ParsedSsbFileTestRun:
    """One `ssb_file_test` invocation's three lines.

    `mib` is None whenever there is nothing trustworthy to report: no
    `PBCH-MIB` line at all (the tool exited before printing one, because
    `srsran_pbch_msg_nr_mib_unpack()` rejected a non-MIB payload -- the
    cell-found-but-no-MIB case), or a `PBCH-MIB` line printed after a crc=KO
    search, which describes a zeroed struct rather than a transmission.
    """

    measurement: ParsedSsbMeasurement | None
    search: ParsedSsbSearch | None
    mib: ParsedNrMib | None

    @property
    def decoded(self) -> bool:
        """A CRC-valid MIB was recovered. The only true statement of success."""
        return self.mib is not None and self.search is not None and self.search.crc_ok


def parse_measurement(text: str) -> ParsedSsbMeasurement | None:
    """First `measure - search` line in `text`, or None."""
    match = _MEASURE_RE.search(text)
    if match is None:
        return None
    return ParsedSsbMeasurement(
        argmax_pci=int(match["pci"]),
        rsrp_dbfs=float(match["rsrp"]),
        epre_dbfs=float(match["epre"]),
        n0_dbfs=float(match["n0"]),
        snr_db=float(match["snr"]),
        cfo_hz=float(match["cfo"]),
        cfo_max_hz=float(match["cfo_max"]),
        delay_us=float(match["delay"]),
    )


def parse_search(text: str) -> ParsedSsbSearch | None:
    """First `search - t_offset=` line in `text`, or None if the tool never
    got as far as printing one."""
    match = _SEARCH_RE.search(text)
    if match is None:
        return None
    return ParsedSsbSearch(
        t_offset=int(match["t_offset"]),
        pci=int(match["pci"]),
        payload_hex=" ".join(match["payload"].split()),
        sfn_lsb=int(match["sfn_lsb"]),
        ssb_idx=int(match["ssb_idx"]),
        k_ssb_msb=int(match["k_ssb_msb"]),
        hrf=match["hrf"] != "0",
        crc_ok=match["crc"] == "OK",
    )


def parse_mib(text: str) -> ParsedNrMib | None:
    """First `PBCH-MIB:` line in `text`, or None.

    Parses the line on its own terms; it does **not** check the CRC, because
    it cannot see the `search` line. Callers should use
    `parse_ssb_file_test()`, which applies that gate.
    """
    match = _MIB_RE.search(text)
    if match is None:
        return None

    # srsRAN prints the assembled FR1 k_SSB (k_ssb_msb << 4 | the 4-bit IE),
    # not the IE (pbch_msg_nr.c srsran_pbch_msg_nr_mib_unpack()). Recover the
    # IE by masking; keep both, since they are different spec fields.
    k_ssb = int(match["ssb_offset"])
    ssb_subcarrier_offset = k_ssb & MIB_SSB_SUBCARRIER_OFFSET_MAX

    coreset0 = int(match["coreset0"])
    ss0 = int(match["ss0"])

    return ParsedNrMib(
        sfn=int(match["sfn"]),
        ssb_idx=int(match["ssb_idx"]),
        hrf=match["hrf"] == "y",
        subcarrier_spacing_common_khz=int(match["scs"]),
        ssb_subcarrier_offset=ssb_subcarrier_offset,
        k_ssb=k_ssb,
        dmrs_type_a_position=2 if match["dmrs"] == "pos2" else 3,
        coreset_zero_index=coreset0,
        search_space_zero_index=ss0,
        pdcch_config_sib1=(coreset0 << SEARCH_SPACE_ZERO_INDEX_BITS) | ss0,
        cell_barred=match["barred"] == "y",
        intra_freq_reselection_allowed=match["ifr"] == "y",
        spare=int(match["spare"]),
    )


def parse_ssb_file_test(text: str) -> ParsedSsbFileTestRun:
    """One run's output -> one record, with the crc gate applied.

    Never raises and never returns None: a run that found nothing is a
    ParsedSsbFileTestRun with `search.crc_ok` False and `mib` None, which is a
    result rather than an error (docs/ARCHITECTURE.md D6).
    """
    measurement = parse_measurement(text)
    search = parse_search(text)
    mib = parse_mib(text)

    if search is None:
        if mib is not None:
            # Would mean srsRAN reordered its own prints. Refuse to report a
            # MIB whose CRC we cannot see -- CLAUDE.md rule 8.
            logger.warning(
                "PBCH-MIB line with no search line to check its CRC against; "
                "discarding the MIB"
            )
            mib = None
    elif not search.crc_ok:
        if mib is not None:
            # The expected shape, not an anomaly: ssb_file_test.c prints
            # PBCH-MIB unconditionally, so a crc=KO run still emits a MIB line
            # describing a zeroed struct. Debug, not warning.
            logger.debug(
                "discarding PBCH-MIB line from a crc=KO run (t_offset=%d)",
                search.t_offset,
            )
            mib = None
    elif mib is None:
        # crc=OK but no MIB line: srsran_pbch_msg_nr_mib_unpack() rejected the
        # payload as not-a-MIB and ssb_file_test exited before printing.
        logger.warning(
            "crc=OK on PCI %d but no PBCH-MIB line -- the PBCH payload is not a "
            "MIB; reporting the cell with a null MIB rather than guessing",
            search.pci,
        )

    return ParsedSsbFileTestRun(measurement=measurement, search=search, mib=mib)


def first_decoded(runs: list[ParsedSsbFileTestRun]) -> ParsedSsbFileTestRun | None:
    """The first run in window order that recovered a CRC-valid MIB, or None.

    docs/NR_DECODER.md §4.6/§5.2: `srsran_ssb_search()` decodes exactly one SSB
    occasion per buffer, so which window succeeds is not reproducible -- only
    that one of them does.
    """
    for run in runs:
        if run.decoded:
            return run
    return None
