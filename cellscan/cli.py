# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan command-line entry point.

Wires the capture registry (M3) and cellscan/decoders/lte (M4)
behind the CLI shape M1 already committed to: operator supplies centre
frequency and bandwidth (plus band, where CAPTURE_INTERFACE.md §4 requires
it as a capture-provenance argument), cellscan captures, decodes, and writes
CellReport records to a JSONL sink.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import queue
import threading
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Callable
from typing import Any, Iterator

from cellscan.capture.base import (
    DEFAULT_CAPTURE_BACKEND, Capturer, CaptureError, CaptureRejected, CaptureRequest, CaptureResult,
)
from cellscan.capture.registry import configured_device_capabilities, device_capabilities, open_capturer
from cellscan.capture.retention import delete_all_iq, purge as purge_iq
from cellscan.capture.sigmf import read_capture_provenance
from cellscan.capture.sigmf_import import ImportRefused, import_recording
from cellscan.decoders.gsm import plugin as gsm_plugin
from cellscan.decoders.gsm import register_plugin as register_gsm_plugin
from cellscan.decoders.lte import plugin as lte_plugin
from cellscan.decoders.lte import register_plugin as register_lte_plugin
from cellscan.decoders.nr import register_plugin as register_nr_plugin
from cellscan.decoders.nr.native_windows import NativeWindowsError, default_native_binary
from cellscan.decoders.registry import get as get_plugin
from cellscan.decoders.wcdma import plugin as wcdma_plugin
from cellscan.decoders.wcdma import register_plugin as register_wcdma_plugin
from cellscan.model.arfcn import check_uarfcn_raster
from cellscan.model.cell_report import CellReport
from cellscan.model.gsm_constants import CHANNEL_SPACING_HZ as GSM_CHANNEL_SPACING_HZ
from cellscan.model.lte_constants import LTE_BANDWIDTH_HZ_TO_PRB
from cellscan.model.operators import DEFAULT_OPERATORS_PATH, load_operators
from cellscan.model.wcdma_constants import NOMINAL_CHANNEL_BANDWIDTH_HZ
from cellscan.report import CoverageStats, render_report
from cellscan.sinks.jsonl import write_jsonl
from cellscan.sinks.sqlite import write_sqlite
from cellscan.store import Location, import_jsonl, import_report, open_store
from cellscan import timeouts
from cellscan.survey import block_timeline, cpu_policy, disk_floor, host_profile, temp_root, thermal
from cellscan.survey.run_record import (
    Probes as RunProbes,
    RunRecorder,
    assess_run_dir,
    default_probes as default_run_probes,
    protected_sweep_ids_from_runs,
)
from cellscan.survey.coverage_loss import (
    load_coverage_loss,
    not_classified_from_manifest,
    span_label,
    write_not_classified,
)
from cellscan.survey.stage_status import (
    StageStatus,
    close_if_running as close_stage_if_running,
    fingerprint_file,
    fingerprint_inputs,
    finish as finish_stage_status,
    is_resumable,
    read_status as read_stage_status,
    start as start_stage_status,
    write_status as write_stage_status,
)

logger = logging.getLogger("cellscan")

# CLI defaults below are just that -- defaults, all overridable, and none of
# them are read back as findings (CAPTURE_INTERFACE.md §4/§4b/§5). They exist
# so the minimal operator invocation (centre-freq, bandwidth, band) works at
# all; a real survey overrides gain/antenna/environment per site.
# Gains are per-backend data (cellscan/capture/ota_capabilities.py carries the
# sourcing).
_CAPS = configured_device_capabilities()
_DEFAULT_GAIN_DB = _CAPS.gain_db("default") if _CAPS is not None else None
_DEFAULT_ANTENNA = "default"
_DEFAULT_ENVIRONMENT = "indoor"
# docs/ARCHITECTURE.md D24 (M15 Stage E): each plugin's own dwell is now
# canonical on the plugin (`required_dwell_s`), not a literal here -- a
# targeted survey re-capture asks the registry the same question this CLI
# does. See each module's own DEFAULT_DWELL_S docstring for why that number.
_DEFAULT_DURATION_S = lte_plugin.DEFAULT_DWELL_S
_DEFAULT_OUTPUT_ROOT = Path("ota_dataset")
_DEFAULT_JSONL_OUTPUT = Path("cellscan_output.jsonl")
_DEFAULT_SQLITE_OUTPUT = Path("cellscan_output.sqlite3")  # docs/ROADMAP.md M5
_DEFAULT_SURVEY_OUT_ROOT = Path("survey_out")  # CLAUDE.md §5: survey_out/<sweep-id>

_DEFAULT_GSM_DURATION_S = gsm_plugin.DEFAULT_DWELL_S
_DEFAULT_GSM_GAIN_DB = _CAPS.gain_db("gsm") if _CAPS is not None else None

_DEFAULT_WCDMA_DURATION_S = wcdma_plugin.DEFAULT_DWELL_S
_DEFAULT_NR_GAIN_DB = _CAPS.gain_db("nr") if _CAPS is not None else None


def _workers_arg(text: str, minimum: int) -> "int | str":
    try:
        return host_profile.parse_worker_request(text, minimum=minimum)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _decode_workers_arg(text: str) -> "int | str":
    return _workers_arg(text, 0)


def _classify_workers_arg(text: str) -> "int | str":
    return _workers_arg(text, 1)


def _timeout_scale_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from exc
    if not value >= timeouts.DEFAULT_SCALE or value == float("inf"):
        raise argparse.ArgumentTypeError("must be a finite number >= 1.0")
    return value


def _add_timeout_scale(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--timeout-scale", type=_timeout_scale_arg, default=None, metavar="F",
        help="multiply every decoder/helper subprocess timeout by F (>= 1.0; "
        "default 1.0, or $CELLSCAN_TIMEOUT_SCALE if set). For a host slower "
        "than the reference host the timeouts were measured on (M35 phase 2, D85; "
        "tools/host_benchmark.py recommends a value). Does not scale the OTA capture tool.",
    )


def _add_input(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--input", type=Path, default=None, metavar="PATH",
        help="Use a recording prepared by cellscan import-sigmf; no radio. "
        "The recording's own centre and rate must match the request. "
        "The source file is never deleted.",
    )


def _open_capturer_for(args: argparse.Namespace) -> Capturer:
    if getattr(args, "input", None) is None:
        return open_capturer()
    return open_capturer("file", input_path=args.input)


def _annotate_file_reports(
    reports: list[CellReport], capture: CaptureResult,
) -> list[CellReport]:
    # A native capture never reads its metadata here: the OTA backend's path gains no new
    # way to fail after a successful decode.
    if capture.capture_backend == DEFAULT_CAPTURE_BACKEND:
        return reports
    provenance = read_capture_provenance(capture.meta_path)
    if provenance is None:
        return reports
    if not device_capabilities(capture.capture_backend).is_recording:
        return [
            dataclasses.replace(
                report, extra={**report.extra, "capture_provenance": provenance},
            )
            for report in reports
        ]
    logger.warning(
        "recording rate evidence: %s; dropped samples: %s; stream stability: %s; "
        "a cell not reported is no evidence of absence",
        provenance["rate_evidence"], provenance["dropped_samples"],
        provenance["stream_stability"],
    )
    return [
        dataclasses.replace(
            report, source="file:" + report.source.removeprefix("sigmf:"),
            extra={**report.extra, "capture_provenance": provenance},
        )
        for report in reports
    ]


def _run_import_sigmf(args: argparse.Namespace) -> int:
    try:
        result = import_recording(
            args.source, args.output_dir, stem=args.stem,
            assert_sample_rate_hz=args.assert_sample_rate,
            assert_centre_freq_hz=args.assert_centre_freq,
            assert_datetime=args.assert_datetime,
        )
    except ImportRefused as exc:
        logger.error("%s", exc)
        return 1
    logger.info("imported recording: %s and %s", result.meta_path, result.data_path)
    if not result.rate_verified:
        logger.warning(
            "decode will reject this recording until re-imported with --assert-sample-rate"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cellscan", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    lte = subparsers.add_parser("lte", help="LTE downlink identification")
    lte.add_argument(
        "--centre-freq", type=float, required=True, help="Centre frequency in Hz"
    )
    lte.add_argument(
        "--bandwidth",
        type=float,
        required=True,
        choices=sorted(LTE_BANDWIDTH_HZ_TO_PRB),
        help="Channel bandwidth in Hz, read visually from the vendor's spectrum application",
    )
    lte.add_argument(
        "--band",
        type=int,
        required=True,
        help="Operating band, e.g. 3 -- an assertion recorded in capture "
        "provenance (CAPTURE_INTERFACE.md §4), never read back as a result",
    )
    lte.add_argument("--gain", type=float, default=_DEFAULT_GAIN_DB, help="Gain in dB")
    lte.add_argument("--antenna", default=_DEFAULT_ANTENNA)
    lte.add_argument("--environment", default=_DEFAULT_ENVIRONMENT)
    lte.add_argument("--duration", type=float, default=_DEFAULT_DURATION_S, help="Seconds")
    lte.add_argument("--session-id", default="cellscan-cli")
    lte.add_argument("--location-id", default="unspecified")
    lte.add_argument("--capture-id", default=None, help="Default: generated from freq + time")
    lte.add_argument(
        "--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT, help="the OTA capture tool output root"
    )
    lte.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_JSONL_OUTPUT,
        help="JSONL output path (default: cellscan_output.jsonl)",
    )
    lte.add_argument(
        "--sqlite-output",
        type=Path,
        default=_DEFAULT_SQLITE_OUTPUT,
        help="SQLite output path (default: cellscan_output.sqlite3) -- holds both "
        "the flat cell_reports table and the cells/observations survey store",
    )
    lte.add_argument("--location-lat", type=float, default=None, help="Observation latitude")
    lte.add_argument("--location-lon", type=float, default=None, help="Observation longitude")
    lte.add_argument("--location-label", default=None, help="Free-text location label")
    lte.add_argument(
        "--location-source",
        choices=["manual", "gps", "estimated"],
        default=None,
        help="How the location was obtained (docs/REPORTING.md §4)",
    )
    lte.add_argument(
        "--keep-iq",
        action="store_true",
        help="Do not delete the captured IQ after this decode (docs/REPORTING.md §5)",
    )
    lte.add_argument(
        "--srsue-retry", action="store_true",
        help="one clean srsue retry after a timed-out pass. Off by default.",
    )
    lte.add_argument(
        "--srsue-retry-timeout-s", type=float, default=lte_plugin.DEFAULT_RETRY_TIMEOUT_S,
        help="timeout for the one clean srsue retry, when --srsue-retry "
        "is on. Default 60.0s.",
    )
    lte.add_argument(
        "--srsue-retry-on-no-cell", action="store_true",
        help="also retry a pass that timed out with no `Found Cell:` line "
        "at all; off by default even with --srsue-retry on.",
    )
    lte.add_argument(
        "--thin-decoder", dest="thin_decoder", action=argparse.BooleanOptionalAction,
        default=True,
        help="decode with tools/lte_sib1_file first (one run per MIB-confirmed "
        "candidate PCI), falling back to srsue unless every candidate decoded "
        "On by default; --no-thin-decoder selects the srsue-only path.",
    )
    lte.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    gsm = subparsers.add_parser("gsm", help="GSM downlink identification (docs/ROADMAP.md M10)")
    gsm.add_argument(
        "--centre-freq", type=float, required=True,
        help="Downlink carrier centre frequency in Hz -- must land on the GSM "
        "200 kHz ARFCN raster (cellscan/model/gsm_arfcn.py), not a scan-region "
        "centre (wideband regions are not individual channel centres)",
    )
    gsm.add_argument(
        "--band", required=True,
        help="Operating band, e.g. GSM-900 or DCS-1800 -- an assertion recorded "
        "in capture provenance (CAPTURE_INTERFACE.md §4), never read back as a result",
    )
    gsm.add_argument("--gain", type=float, default=_DEFAULT_GSM_GAIN_DB, help="Gain in dB")
    gsm.add_argument("--antenna", default=_DEFAULT_ANTENNA)
    gsm.add_argument("--environment", default=_DEFAULT_ENVIRONMENT)
    gsm.add_argument("--duration", type=float, default=_DEFAULT_GSM_DURATION_S, help="Seconds")
    gsm.add_argument("--session-id", default="cellscan-cli")
    gsm.add_argument("--location-id", default="unspecified")
    gsm.add_argument("--capture-id", default=None, help="Default: generated from freq + time")
    gsm.add_argument(
        "--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT, help="the OTA capture tool output root"
    )
    gsm.add_argument(
        "--output", type=Path, default=_DEFAULT_JSONL_OUTPUT,
        help="JSONL output path (default: cellscan_output.jsonl)",
    )
    gsm.add_argument(
        "--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT,
        help="SQLite output path (default: cellscan_output.sqlite3)",
    )
    gsm.add_argument("--location-lat", type=float, default=None, help="Observation latitude")
    gsm.add_argument("--location-lon", type=float, default=None, help="Observation longitude")
    gsm.add_argument("--location-label", default=None, help="Free-text location label")
    gsm.add_argument(
        "--location-source", choices=["manual", "gps", "estimated"], default=None,
        help="How the location was obtained (docs/REPORTING.md §4)",
    )
    gsm.add_argument(
        "--keep-iq", action="store_true",
        help="Do not delete the captured IQ after this decode (docs/REPORTING.md §5)",
    )
    gsm.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    wcdma = subparsers.add_parser(
        "wcdma", help="WCDMA/UMTS downlink identification (docs/ROADMAP.md M12)"
    )
    wcdma.add_argument(
        "--centre-freq", type=float, required=True,
        help="Downlink carrier centre frequency in Hz -- should land on the 200 kHz "
        "UARFCN raster (TS 25.101 §5.4.2); see --snap-to-raster",
    )
    wcdma.add_argument(
        "--band", type=int, required=True,
        help="UTRA operating band, e.g. 1 or 8 -- an assertion recorded in capture "
        "provenance (CAPTURE_INTERFACE.md §4), never read back as a result",
    )
    wcdma.add_argument(
        "--snap-to-raster", action="store_true",
        help="Capture at the nearest legal UARFCN centre instead of --centre-freq "
        "verbatim, when the two differ (docs/WCDMA_DECODER.md §3). Off-raster is "
        "always warned about either way",
    )
    wcdma.add_argument("--gain", type=float, default=_DEFAULT_GAIN_DB, help="Gain in dB")
    wcdma.add_argument("--antenna", default=_DEFAULT_ANTENNA)
    wcdma.add_argument("--environment", default=_DEFAULT_ENVIRONMENT)
    wcdma.add_argument(
        "--duration", type=float, default=_DEFAULT_WCDMA_DURATION_S, help="Seconds"
    )
    wcdma.add_argument("--session-id", default="cellscan-cli")
    wcdma.add_argument("--location-id", default="unspecified")
    wcdma.add_argument("--capture-id", default=None, help="Default: generated from freq + time")
    wcdma.add_argument(
        "--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT, help="the OTA capture tool output root"
    )
    wcdma.add_argument(
        "--output", type=Path, default=_DEFAULT_JSONL_OUTPUT,
        help="JSONL output path (default: cellscan_output.jsonl)",
    )
    wcdma.add_argument(
        "--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT,
        help="SQLite output path (default: cellscan_output.sqlite3)",
    )
    wcdma.add_argument("--location-lat", type=float, default=None, help="Observation latitude")
    wcdma.add_argument("--location-lon", type=float, default=None, help="Observation longitude")
    wcdma.add_argument("--location-label", default=None, help="Free-text location label")
    wcdma.add_argument(
        "--location-source", choices=["manual", "gps", "estimated"], default=None,
        help="How the location was obtained (docs/REPORTING.md §4)",
    )
    wcdma.add_argument(
        "--keep-iq", action="store_true",
        help="Do not delete the captured IQ after this decode (docs/REPORTING.md §5)",
    )
    wcdma.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    nr = subparsers.add_parser(
        "nr", help="NR (5G) downlink identification: MIB, and SIB1 identity where one is broadcast "
        "(docs/ROADMAP.md M14, docs/NR_DECODER.md section 9)"
    )
    nr.add_argument(
        "--centre-freq", type=float, required=True,
        help="SS/PBCH block centre frequency in Hz (the GSCN frequency, e.g. 2659.35e6). The "
        "capture is centred on it. TS 38.104 section 5.4.3.3 raster; not checked here",
    )
    nr.add_argument(
        "--scs", type=int, choices=(15, 30), default=None,
        help="SS/PBCH block subcarrier spacing in kHz. Default: try both (30 then 15), keeping "
        "whichever gives a CRC-valid MIB",
    )
    nr.add_argument(
        "--sib1", dest="sib1", action=argparse.BooleanOptionalAction, default=True,
        help="After a CRC-valid MIB, run tools/nr_sib1_file and fill plmn, tac_lac and cell_id from a "
        "CRC-passing SIB1 (M14, docs/ARCHITECTURE.md D83). Captures at 30.72 MS/s instead of 15.36. "
        "On by default for this subcommand; --no-sib1 gives the MIB-only decode. Validated on "
        "synthetic signals and srsRAN's reference vector only -- no real SIB1 has been decoded",
    )
    nr.add_argument("--band", default=None, help="Operating band label recorded in capture provenance "
                    "(an assertion, never read back as a result); default: unknown")
    nr.add_argument("--gain", type=float, default=_DEFAULT_NR_GAIN_DB, help="Gain in dB")
    nr.add_argument("--antenna", default=_DEFAULT_ANTENNA)
    nr.add_argument("--environment", default=_DEFAULT_ENVIRONMENT)
    nr.add_argument("--duration", type=float, default=None,
                    help="Seconds (default: the plugin's own required_dwell_s)")
    nr.add_argument("--session-id", default="cellscan-cli")
    nr.add_argument("--location-id", default="unspecified")
    nr.add_argument("--capture-id", default=None, help="Default: generated from freq + time")
    nr.add_argument("--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT, help="the OTA capture tool output root")
    nr.add_argument("--output", type=Path, default=_DEFAULT_JSONL_OUTPUT,
                    help="JSONL output path (default: cellscan_output.jsonl)")
    nr.add_argument("--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT,
                    help="SQLite output path (default: cellscan_output.sqlite3)")
    nr.add_argument("--location-lat", type=float, default=None, help="Observation latitude")
    nr.add_argument("--location-lon", type=float, default=None, help="Observation longitude")
    nr.add_argument("--location-label", default=None, help="Free-text location label")
    nr.add_argument("--location-source", choices=["manual", "gps", "estimated"], default=None,
                    help="How the location was obtained (docs/REPORTING.md section 4)")
    nr.add_argument("--keep-iq", action="store_true",
                    help="Do not delete the captured IQ after this decode (docs/REPORTING.md section 5)")
    nr.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    purge = subparsers.add_parser(
        "purge", help="Sweep every .sigmf-data under the output root and delete it"
    )
    purge.add_argument(
        "--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT, help="the OTA capture tool output root"
    )
    purge.add_argument(
        "--survey-out-root", type=Path, default=_DEFAULT_SURVEY_OUT_ROOT,
        help="survey output root; IQ of a live or unknown-liveness run recorded "
             "there (run.json) is never purged",
    )
    purge.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    import_cmd = subparsers.add_parser(
        "import", help="Import CellReport records from a JSONL file into the survey store"
    )
    import_cmd.add_argument("jsonl_path", type=Path)
    import_cmd.add_argument("--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT)
    import_cmd.add_argument("--location-lat", type=float, default=None)
    import_cmd.add_argument("--location-lon", type=float, default=None)
    import_cmd.add_argument("--location-label", default=None)
    import_cmd.add_argument("--location-source", choices=["manual", "gps", "estimated"], default=None)
    import_cmd.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    report = subparsers.add_parser("report", help="Render the survey store as a report")
    report.add_argument("--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT)
    report.add_argument("--operators", type=Path, default=DEFAULT_OPERATORS_PATH)
    report.add_argument("--output", type=Path, default=None, help="Write to a file instead of stdout")
    report.add_argument(
        "--sweep-id", default=None,
        help="M15 Stage F: restrict the undecoded-findings sections to this sweep",
    )
    report.add_argument(
        "--psd-summary", type=Path, default=None,
        help="M15 Stage F: <output-dir>/psd/summary.json from `cellscan survey`, "
             "for the coverage statement's tile/rejection counts",
    )
    report.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    survey = subparsers.add_parser(
        "survey",
        help="M15: sweep, classify and dispatch a full band survey (docs/SURVEY.md)",
    )
    survey.add_argument(
        "--output-dir", type=Path, default=None,
        help="session directory; holds psd/, masks/ and classify/ subdirectories. "
        "Default: survey_out/<sweep-id>. --resume requires this to be given explicitly.",
    )
    survey.add_argument(
        "--sweep-id", default=None,
        help="Default: SWEEP_<UTC timestamp, YYYYMMDDTHHMMSSZ>",
    )
    survey.add_argument(
        "--resume", action="store_true",
        help="skip any stage whose output already exists under --output-dir "
        "instead of re-capturing it (docs/ROADMAP.md M15 Stage E task 5). "
        "Requires --output-dir naming the sweep being resumed.",
    )
    survey.add_argument("--empty-control-hz", type=float, help="optional local empty-spectrum control frequency (Hz)")
    survey.add_argument("--output-root", type=Path, default=_DEFAULT_OUTPUT_ROOT)
    survey.add_argument("--binary", type=Path, default=None)
    survey.add_argument(
        "--floor", choices=("percentile", "os_cfar"), default="percentile",
        help="Stage A noise-floor estimator (docs/SURVEY.md §2.3)",
    )
    survey.add_argument("--margin-db", type=float, default=None,
                        help="Stage A occupancy margin; default: that stage's own")
    survey.add_argument(
        "--trace", choices=("mean", "max"), default=None,
        help="Stage A Welch trace to threshold; default: that stage's own "
        "('max' when a tile's PSD has one, D32)",
    )
    survey.add_argument(
        "--dilate-hz", type=float, default=None,
        help="Stage A: widen each occupied block by this many Hz before "
        "Stage B hypothesizes channels; default: that stage's own (half "
        "the widest in-scope LTE channel)",
    )
    survey.add_argument("--sqlite-output", type=Path, default=_DEFAULT_SQLITE_OUTPUT)
    survey.add_argument("--location-lat", type=float, default=None)
    survey.add_argument("--location-lon", type=float, default=None)
    survey.add_argument("--location-label", default=None)
    survey.add_argument("--location-source", choices=["manual", "gps", "estimated"], default=None)
    survey.add_argument("--keep-iq", action="store_true")
    survey.add_argument(
        "--cpu-policy", choices=cpu_policy.POLICY_CHOICES,
        default=cpu_policy.DEFAULT_POLICY,
        help="worker CPU placement on a hybrid CPU (docs/ARCHITECTURE.md D59): "
        "opt-in 'hybrid' pins Stage C classify workers to the E-cores and Stage E "
        "decode workers to the P-cores (the parent and the OTA capture tool stay "
        "unrestricted); 'none' (the default) applies no affinity. A non-hybrid host gets "
        "no policy either way.",
    )
    survey.add_argument(
        "--max-pl1-w", type=float, default=thermal.DEFAULT_MAX_PL1_W,
        help="preflight: refuse to start if RAPL PL1 exceeds this many watts "
        "(default %(default)s; docs/THERMAL_POWER_CAP.md)",
    )
    survey.add_argument(
        "--allow-uncapped-power", action="store_true",
        help="preflight: proceed although RAPL PL1 is above --max-pl1-w or "
        "unreadable (logged as a WARNING)",
    )
    survey.add_argument(
        "--allow-hot-start", action="store_true",
        help="preflight: proceed although the package temperature at start "
        "is above %.0f C or unreadable" % thermal.MAX_START_PACKAGE_TEMP_C,
    )
    survey.add_argument(
        "--allow-low-disk", action="store_true",
        help="preflight: proceed although free space on the output "
        "filesystem is below %.0f GB or unreadable" % thermal.MIN_FREE_DISK_GB,
    )
    survey.add_argument(
        "--no-thermal-guard", action="store_true",
        help="do not launch tools/thermal_guard.py alongside the sweep "
        "(logged as a WARNING; docs/THERMAL_POWER_CAP.md)",
    )
    survey.add_argument(
        "--gsm-neighbour-dedup", action="store_true",
        help="skip a classified GSM candidate whose immediate +/-200 kHz "
             "neighbour already decoded a full identity at a higher margin. "
             "Off by default because it can omit distinct GSM channels.",
    )
    survey.add_argument(
        "--decode-workers", type=_decode_workers_arg, default=host_profile.AUTO,
        metavar="N|auto",
        help="Stage E decode worker processes, forwarded to "
        "tools/survey_dispatch_capture.py's own --decode-workers (M17 task "
        "4). 'auto' (the default) = 2 on a host with at least 8 physical "
        "cores, else 1 (M35 phase 2, D85); an integer is honoured as given "
        "(0 decodes inline).",
    )
    survey.add_argument(
        "--classify-workers", type=_classify_workers_arg, default=host_profile.AUTO,
        metavar="N|auto",
        help="Stage C classification worker processes. 'auto' (the default) = "
        "min(8, physical cores - 1 - decode workers, memory bound), at least 1 "
        "(M35 phase 2, D85). An "
        "integer is honoured as given, with a WARNING if it exceeds the auto value.",
    )
    survey.add_argument(
        "--decode-hints",
        dest="decode_hints", action=argparse.BooleanOptionalAction, default=True,
        help="Stage E: let a decode reuse Stage C's own classification "
        "evidence as a hint (docs/PLUGIN_CONTRACT.md §6), forwarded to "
        "tools/survey_dispatch_capture.py's own --decode-hints/"
        "--no-decode-hints. On by default; --no-decode-hints disables it.",
    )
    survey.add_argument(
        "--lte-srsue-retry", action="store_true",
        help="Stage E, LTE only: one clean srsue retry after a timed-out "
        "pass, forwarded to "
        "tools/survey_dispatch_capture.py's own --lte-srsue-retry. Off by "
        "default.",
    )
    survey.add_argument(
        "--lte-srsue-retry-timeout-s", type=float, default=None,
        help="timeout for the one clean srsue retry; default: that "
        "tool's own default (60.0s). An absolute value in seconds; it is then "
        "multiplied by --timeout-scale like every other decoder timeout.",
    )
    survey.add_argument(
        "--lte-srsue-retry-on-no-cell", action="store_true",
        help="also retry a pass that timed out with no `Found Cell:` line "
        "at all; off by default even with --lte-srsue-retry on.",
    )
    survey.add_argument(
        "--lte-thin-decoder",
        dest="lte_thin_decoder", action=argparse.BooleanOptionalAction, default=True,
        help="Stage E, LTE only: decode with tools/lte_sib1_file first, falling "
        "back to srsue unless every candidate decoded (M21.2, "
        "docs/ARCHITECTURE.md D61), forwarded to "
        "tools/survey_dispatch_capture.py's own --lte-thin-decoder/"
        "--no-lte-thin-decoder. On by default; --no-lte-thin-decoder disables it.",
    )
    survey.add_argument(
        "--nr-native-windows",
        dest="nr_native_windows", action=argparse.BooleanOptionalAction, default=True,
        help="NR only (M29, docs/ARCHITECTURE.md D73): run each NR hypothesis's "
        "analysis windows in one tools/nr_ssb_windows_file process instead of one "
        "ssb_file_test process per window, in both Stage C's NR confirmer and "
        "Stage E's NrPlugin. On by default; --no-nr-native-windows is "
        "the kill switch (the stock ssb_file_test path). If the native tool is "
        "missing, fails or returns malformed output for a hypothesis, the stock path "
        "runs for that hypothesis and the reason is recorded. Build it with "
        "scripts/build_nr_ssb_windows_file.sh.",
    )
    survey.add_argument(
        "--nr-reduced-search",
        dest="nr_reduced_search", action=argparse.BooleanOptionalAction, default=False,
        help="NR only (M32, docs/ARCHITECTURE.md D77) -- EXPERIMENTAL, default OFF: skip "
        "configuration-identical NR duplex hypotheses (R1a/R1b) and run each "
        "hypothesis's first 4 windows before continuing with the rest only on CSI-search "
        "evidence, in both Stage C's NR confirmer and Stage E's NrPlugin. Needs the "
        "native tool (--nr-native-windows); whenever its evidence cannot be read the "
        "hypothesis gets the full search with the reason recorded. NR is never "
        "disabled. --no-nr-reduced-search is the default.",
    )
    survey.add_argument(
        "--nr-sib1",
        dest="nr_sib1", action=argparse.BooleanOptionalAction, default=False,
        help="NR only (M14, docs/ARCHITECTURE.md D83), **default OFF**: Stage E's NrPlugin captures at "
        "30.72 MS/s and, for each CRC-valid MIB with a Type0-PDCCH CORESET (k_SSB <= 23), runs "
        "tools/nr_sib1_file to fill plmn, tac_lac and cell_id from a CRC-passing SIB1. Stage C is "
        "unchanged. Validated on synthetic signals and srsRAN's reference vector only; no real SIB1 "
        "has been decoded, and a real NR cell with k_SSB 31 has no SIB1 (docs/ARCHITECTURE.md D82). "
        "Build with scripts/build_nr_sib1_file.sh and scripts/build_nr_sib1_asn1.sh. "
        "--no-nr-sib1 is the default.",
    )
    survey.add_argument("--limit", type=int, default=None,
                        help="Stage 0/C: take only the first N tiles/captures (smoke test)")
    survey.add_argument(
        "--bands", default=None,
        help="restrict Stage 0 to tiles overlapping these bands only, as "
        "comma-separated 'technology:band' keys from `cellscan.gui.data_access."
        "list_survey_bands()` (e.g. 'nr:n78,lte:3'); default: every in-scope "
        "band. Gate 0's full-coverage check still runs against the full plan, "
        "unaffected by this restriction.",
    )
    survey.add_argument(
        "--technologies", default=None,
        help="restrict Stage C to classifying candidates against this "
        "comma-separated subset of gsm,wcdma,lte,nr; default: all four. A "
        "candidate outside the requested set still surfaces as "
        "unclassified/energy_no_match, never silently dropped.",
    )
    survey.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    import_sigmf = subparsers.add_parser(
        "import-sigmf", help="Prepare a SigMF recording for file decoding"
    )
    import_sigmf.add_argument("source", type=Path)
    import_sigmf.add_argument(
        "--output-dir", type=Path, default=_DEFAULT_OUTPUT_ROOT / "imported"
    )
    import_sigmf.add_argument("--stem", default=None, help="Output name (default: <source>.imported)")
    import_sigmf.add_argument(
        "--assert-sample-rate", type=float, default=None, metavar="HZ",
        help="State the sample rate as true. Recorded as an operator assertion, not a measurement; "
        "without it the rate stays unverified and decoding rejects the recording. Must agree with "
        "the recording's own core:sample_rate",
    )
    import_sigmf.add_argument(
        "--assert-centre-freq", type=float, default=None, metavar="HZ",
        help="Supply a centre frequency the recording lacks; recorded as an operator assertion",
    )
    import_sigmf.add_argument(
        "--assert-datetime", default=None, metavar="ISO8601",
        help="Supply a capture time the recording lacks; recorded as an operator assertion",
    )
    import_sigmf.add_argument("-v", "--verbose", action="store_true", help="enable DEBUG logging")

    for _sub in (lte, gsm, wcdma, nr):
        _add_input(_sub)
    for _sub in (lte, gsm, wcdma, nr, survey):
        _add_timeout_scale(_sub)
    return parser


def _default_capture_id(technology: str, centre_freq_hz: float) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"cellscan_{technology}_{int(centre_freq_hz)}_{stamp}"


def _run_lte(args: argparse.Namespace) -> int:
    # Survey speed plan phase 3, 2026-09-26: the same srsue-retry policy
    # tools/survey_dispatch_capture.py's --lte-srsue-retry threads through
    # to the survey's decode workers is available here too -- the plugin
    # construction is the same one-line `register_lte_plugin(**kwargs)`
    # call either way, so there is no reason single-frequency `cellscan
    # lte` should be unable to use it.
    register_lte_plugin(
        srsue_retry=args.srsue_retry,
        retry_timeout_s=args.srsue_retry_timeout_s,
        retry_on_no_cell=args.srsue_retry_on_no_cell,
        thin_decoder=getattr(args, "thin_decoder", True),
    )
    plugin = get_plugin("lte")

    try:
        sample_rate_hz = plugin.required_sample_rate(args.bandwidth)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    output_root = args.output_root.resolve()
    request = CaptureRequest(
        centre_freq_hz=args.centre_freq,
        bandwidth_hz=args.bandwidth,
        sample_rate_hz=sample_rate_hz,
        duration_s=args.duration,
        gain_db=args.gain,
        band=f"B{args.band}",
        antenna=args.antenna,
        environment=args.environment,
        session_id=args.session_id,
        location_id=args.location_id,
        capture_id=args.capture_id or _default_capture_id("lte", args.centre_freq),
        output_root=output_root,
        technology="lte",
    )

    logger.info(
        "capturing: centre=%.1f MHz bandwidth=%.1f MHz sample_rate=%.2f MS/s "
        "duration=%.0fs gain=%.0f dB",
        args.centre_freq / 1e6, args.bandwidth / 1e6, sample_rate_hz / 1e6,
        args.duration, args.gain,
    )
    try:
        capture = _open_capturer_for(args).capture(request)
    except CaptureRejected as exc:
        logger.error("capture rejected: %s", exc)
        # docs/REPORTING.md §5: a rejected capture still wrote IQ
        # (--keep-rejected-iq) -- retention is unconditional, not
        # contingent on cellscan having decoded it.
        _delete_capture_iq(exc.result.meta_path, keep=args.keep_iq)
        return 1
    except CaptureError as exc:
        logger.error("capture failed: %s", exc)
        return 1

    logger.info(
        "capture OK: decimation=%s rate_verified=%s -- decoding",
        capture.decimation, capture.rate_verified,
    )
    try:
        reports = _annotate_file_reports(plugin.decode(capture), capture)
    finally:
        # docs/REPORTING.md §5: unconditional, on every decode attempt --
        # success or failure -- via a finally block so a crash mid-decode
        # doesn't leave gigabytes behind. Covers the raw capture and any
        # resampled intermediate sharing its capture-id stem.
        _delete_capture_iq(capture.meta_path, keep=args.keep_iq)

    write_jsonl(reports, args.output)
    write_sqlite(reports, args.sqlite_output)

    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    conn = open_store(args.sqlite_output)
    try:
        for report in reports:
            import_report(conn, report, location)
    finally:
        conn.close()

    logger.info(
        "wrote %d record(s) to %s and %s", len(reports), args.output, args.sqlite_output
    )
    for report in reports:
        logger.info(
            "confidence=%s pci=%s cell_id=%s plmn=%s tac_lac=%s",
            report.confidence, report.pci, report.cell_id,
            f"{report.plmn.mcc}{report.plmn.mnc}" if report.plmn else None,
            report.tac_lac,
        )
    return 0


def _run_gsm(args: argparse.Namespace) -> int:
    register_gsm_plugin()
    plugin = get_plugin("gsm")

    sample_rate_hz = plugin.required_sample_rate(GSM_CHANNEL_SPACING_HZ)

    output_root = args.output_root.resolve()
    request = CaptureRequest(
        centre_freq_hz=args.centre_freq,
        bandwidth_hz=GSM_CHANNEL_SPACING_HZ,
        sample_rate_hz=sample_rate_hz,
        duration_s=args.duration,
        gain_db=args.gain,
        band=args.band,
        antenna=args.antenna,
        environment=args.environment,
        session_id=args.session_id,
        location_id=args.location_id,
        capture_id=args.capture_id or _default_capture_id("gsm", args.centre_freq),
        output_root=output_root,
        technology="gsm",
    )

    logger.info(
        "capturing: centre=%.1f MHz sample_rate=%.2f MS/s duration=%.0fs gain=%.0f dB",
        args.centre_freq / 1e6, sample_rate_hz / 1e6, args.duration, args.gain,
    )
    try:
        capture = _open_capturer_for(args).capture(request)
    except CaptureRejected as exc:
        logger.error("capture rejected: %s", exc)
        # docs/REPORTING.md §5: a rejected capture still wrote IQ
        # (--keep-rejected-iq) -- retention is unconditional, not
        # contingent on cellscan having decoded it.
        _delete_capture_iq(exc.result.meta_path, keep=args.keep_iq)
        return 1
    except CaptureError as exc:
        logger.error("capture failed: %s", exc)
        return 1

    logger.info(
        "capture OK: decimation=%s rate_verified=%s -- decoding",
        capture.decimation, capture.rate_verified,
    )
    try:
        reports = _annotate_file_reports(plugin.decode(capture), capture)
    finally:
        # docs/REPORTING.md §5: unconditional, on every decode attempt --
        # success or failure -- via a finally block so a crash mid-decode
        # doesn't leave gigabytes behind.
        _delete_capture_iq(capture.meta_path, keep=args.keep_iq)

    write_jsonl(reports, args.output)
    write_sqlite(reports, args.sqlite_output)

    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    conn = open_store(args.sqlite_output)
    try:
        for report in reports:
            import_report(conn, report, location)
    finally:
        conn.close()

    logger.info(
        "wrote %d record(s) to %s and %s", len(reports), args.output, args.sqlite_output
    )
    for report in reports:
        logger.info(
            "confidence=%s cell_id=%s plmn=%s tac_lac=%s",
            report.confidence, report.cell_id,
            f"{report.plmn.mcc}{report.plmn.mnc}" if report.plmn else None,
            report.tac_lac,
        )
    return 0


def _run_wcdma(args: argparse.Namespace) -> int:
    register_wcdma_plugin()
    plugin = get_plugin("wcdma")

    sample_rate_hz = plugin.required_sample_rate(NOMINAL_CHANNEL_BANDWIDTH_HZ)

    # docs/WCDMA_DECODER.md §3: an off-raster centre is not a legal UMTS
    # channel at all (TS 25.101 §5.4.2) and costs real coherent correlation
    # gain uncorrected. Always warns; --snap-to-raster additionally captures
    # at the corrected centre rather than the one the operator typed.
    match = check_uarfcn_raster(args.centre_freq, args.band)
    centre_freq_hz = match.freq_hz if args.snap_to_raster else args.centre_freq
    if args.snap_to_raster and not match.on_raster:
        logger.info(
            "--snap-to-raster: capturing at UARFCN %d (%.0f Hz) instead of "
            "the requested %.0f Hz", match.uarfcn, match.freq_hz, args.centre_freq,
        )

    output_root = args.output_root.resolve()
    request = CaptureRequest(
        centre_freq_hz=centre_freq_hz,
        bandwidth_hz=NOMINAL_CHANNEL_BANDWIDTH_HZ,
        sample_rate_hz=sample_rate_hz,
        duration_s=args.duration,
        gain_db=args.gain,
        band=f"B{args.band}",
        antenna=args.antenna,
        environment=args.environment,
        session_id=args.session_id,
        location_id=args.location_id,
        capture_id=args.capture_id or _default_capture_id("wcdma", centre_freq_hz),
        output_root=output_root,
        technology="wcdma",
    )

    logger.info(
        "capturing: centre=%.1f MHz sample_rate=%.2f MS/s duration=%.0fs gain=%.0f dB",
        centre_freq_hz / 1e6, sample_rate_hz / 1e6, args.duration, args.gain,
    )
    try:
        capture = _open_capturer_for(args).capture(request)
    except CaptureRejected as exc:
        logger.error("capture rejected: %s", exc)
        # docs/REPORTING.md §5: a rejected capture still wrote IQ
        # (--keep-rejected-iq) -- retention is unconditional, not
        # contingent on cellscan having decoded it.
        _delete_capture_iq(exc.result.meta_path, keep=args.keep_iq)
        return 1
    except CaptureError as exc:
        logger.error("capture failed: %s", exc)
        return 1

    logger.info(
        "capture OK: decimation=%s rate_verified=%s -- decoding",
        capture.decimation, capture.rate_verified,
    )
    try:
        reports = _annotate_file_reports(plugin.decode(capture), capture)
    finally:
        # docs/REPORTING.md §5: unconditional, on every decode attempt --
        # success or failure -- via a finally block so a crash mid-decode
        # doesn't leave gigabytes behind.
        _delete_capture_iq(capture.meta_path, keep=args.keep_iq)

    write_jsonl(reports, args.output)
    write_sqlite(reports, args.sqlite_output)

    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    conn = open_store(args.sqlite_output)
    try:
        for report in reports:
            import_report(conn, report, location)
    finally:
        conn.close()

    logger.info(
        "wrote %d record(s) to %s and %s", len(reports), args.output, args.sqlite_output
    )
    for report in reports:
        logger.info(
            "confidence=%s pci=%s extra=%s",
            report.confidence, report.pci, report.extra,
        )
    return 0


def _run_nr(args: argparse.Namespace) -> int:
    """`cellscan nr` (M14, operator authorisation 2026-10-11): one NR SSB frequency,
    captured at the plugin's own declared rate (30.72 MS/s with SIB1, else 15.36)."""
    from cellscan.survey.targeted import passband_hz

    register_nr_plugin(sib1=bool(args.sib1), scs_khz=args.scs)
    plugin = get_plugin("nr")

    sample_rate_hz = plugin.required_sample_rate(None)
    duration_s = args.duration if args.duration is not None else plugin.required_dwell_s(None)
    output_root = args.output_root.resolve()
    request = CaptureRequest(
        centre_freq_hz=args.centre_freq,
        # The plugin chose the rate; the capture filter can never exceed what that rate passes.
        bandwidth_hz=passband_hz(sample_rate_hz),
        sample_rate_hz=sample_rate_hz,
        duration_s=duration_s,
        gain_db=args.gain,
        band=args.band or "unknown",
        antenna=args.antenna,
        environment=args.environment,
        session_id=args.session_id,
        location_id=args.location_id,
        capture_id=args.capture_id or _default_capture_id("nr", args.centre_freq),
        output_root=output_root,
        technology="nr",
    )

    logger.info(
        "capturing: centre=%.3f MHz sample_rate=%.2f MS/s duration=%.0fs gain=%.0f dB sib1=%s",
        args.centre_freq / 1e6, sample_rate_hz / 1e6, duration_s, args.gain, args.sib1,
    )
    try:
        capture = _open_capturer_for(args).capture(request)
    except CaptureRejected as exc:
        logger.error("capture rejected: %s", exc)
        _delete_capture_iq(exc.result.meta_path, keep=args.keep_iq)
        return 1
    except CaptureError as exc:
        logger.error("capture failed: %s", exc)
        return 1

    logger.info(
        "capture OK: decimation=%s rate_verified=%s -- decoding",
        capture.decimation, capture.rate_verified,
    )
    try:
        reports = _annotate_file_reports(plugin.decode(capture), capture)
    finally:
        _delete_capture_iq(capture.meta_path, keep=args.keep_iq)

    write_jsonl(reports, args.output)
    write_sqlite(reports, args.sqlite_output)

    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    conn = open_store(args.sqlite_output)
    try:
        for report in reports:
            import_report(conn, report, location)
    finally:
        conn.close()

    logger.info("wrote %d record(s) to %s and %s", len(reports), args.output, args.sqlite_output)
    for report in reports:
        sib1 = report.extra.get("sib1") or {}
        logger.info(
            "confidence=%s pci=%s cell_id=%s plmn=%s tac_lac=%s sib1_status=%s",
            report.confidence, report.pci, report.cell_id,
            f"{report.plmn.mcc}{report.plmn.mnc}" if report.plmn else None,
            report.tac_lac, sib1.get("status"),
        )
    return 0


def _delete_capture_iq(meta_path: Path, *, keep: bool) -> None:
    if keep:
        logger.info("--keep-iq set -- not deleting %s", meta_path)
        return
    related = sorted(meta_path.parent.glob(f"{meta_path.stem}*.sigmf-meta"))
    freed = delete_all_iq(related)
    logger.info("retention: freed %d bytes across %d file(s)", freed, len(related))


def _purge_classification_iq(classify_dir: Path, *, keep: bool) -> None:
    """Delete this sweep's own Stage C classification IQ, keeping every
    `.sigmf-meta` (stamped `cellscan:iq_deleted`, docs/REPORTING.md §5).

    Called only after Stage E has finished with it: Stage E's offline LTE
    localization reads this IQ (`cellscan/survey/lte_localize.py`). Scoped to
    `<sweep>/classify/raw_iq`, never `ota_dataset/` or another sweep, and
    skipped under `--keep-iq`. A sweep that stops early keeps its IQ so
    `--resume` still has it.
    """
    if keep:
        logger.info("--keep-iq set -- retaining classification IQ under %s", classify_dir)
        return
    files_deleted, bytes_freed = purge_iq(classify_dir / "raw_iq")
    logger.info("retention: classification IQ -- deleted %d file(s), freed %d bytes",
                files_deleted, bytes_freed)


def _purge_refusal(
    *,
    corpus_root: Path | None = None,
    survey_out_root: Path | None = None,
    probes: RunProbes | None = None,
) -> Callable[[Path], str | None]:
    """The per-file guard `cellscan purge` applies (M24).

    Refuses (a) anything that resolves inside the evidence corpus, by the same
    logic `delete_retained_iq` uses, including via symlink and when the output
    root is the repository root or the corpus itself; and (b) the IQ of a
    survey run whose `run.json` is `live` or `unknown` -- found by sweep id in
    the filename (ota_dataset tile IQ) or by an ancestor directory holding
    such a `run.json` (survey_out classification IQ). A sweep with no
    `run.json` (every sweep before M24) is not protected here, as before.
    """
    from cellscan.evidence_corpus import evidence_corpus_root
    from cellscan.survey.retained_iq import corpus_refusal_reason, sweep_id_from_iq_name

    corpus = Path(corpus_root if corpus_root is not None else evidence_corpus_root()).resolve()
    probes = probes or default_run_probes()
    protected_ids = (
        protected_sweep_ids_from_runs(survey_out_root, probes)
        if survey_out_root is not None else set()
    )
    ancestor_cache: dict[Path, str | None] = {}

    def _ancestor_reason(directory: Path) -> str | None:
        if directory not in ancestor_cache:
            assessment = assess_run_dir(directory, probes)
            ancestor_cache[directory] = (
                f"run {assessment.record.sweep_id if assessment.record else directory.name} "
                f"is {assessment.liveness.value} ({assessment.reason}); its IQ is in use"
                if assessment is not None and assessment.protected else None
            )
        return ancestor_cache[directory]

    def refuse(data_path: Path) -> str | None:
        reason = corpus_refusal_reason(data_path, data_path.resolve(), corpus, data_path.parts)
        if reason is not None:
            return reason
        sweep_id = sweep_id_from_iq_name(data_path.name)
        if sweep_id is not None and sweep_id in protected_ids:
            return f"sweep {sweep_id} has a live or unknown-liveness run.json; its IQ is in use"
        for directory in data_path.parents:
            reason = _ancestor_reason(directory)
            if reason is not None:
                return reason
        return None

    return refuse


def _run_purge(args: argparse.Namespace) -> int:
    survey_out_root = getattr(args, "survey_out_root", None)
    refused: list[tuple[Path, str]] = []
    files_deleted, bytes_freed = purge_iq(
        args.output_root.resolve(),
        refuse=_purge_refusal(
            survey_out_root=Path(survey_out_root).resolve() if survey_out_root is not None else None,
        ),
        refused_out=refused,
    )
    logger.info("purge: deleted %d file(s), freed %d bytes, refused %d file(s)",
                files_deleted, bytes_freed, len(refused))
    for path, reason in refused:
        logger.warning("purge: refused %s: %s", path, reason)
    return 0


def _run_import(args: argparse.Namespace) -> int:
    location = Location(
        lat=args.location_lat, lon=args.location_lon,
        label=args.location_label, source=args.location_source,
    )
    conn = open_store(args.sqlite_output)
    try:
        results = import_jsonl(conn, args.jsonl_path, location)
    finally:
        conn.close()
    cells_created = sum(1 for r in results if r.cell_created)
    observations_created = sum(1 for r in results if r.observation_created)
    logger.info(
        "import: %d record(s) read, %d new cell(s), %d new observation(s)",
        len(results), cells_created, observations_created,
    )
    return 0


def _build_coverage_stats(args: argparse.Namespace) -> CoverageStats | None:
    import json as _json

    from cellscan.survey import band_plan
    from cellscan.survey.occupancy import (
        DEFAULT_MARGIN_DB,
        MEASURED_FALSE_ALARM_RATE_PER_BIN,
    )

    if args.psd_summary is None:
        return None
    if not args.psd_summary.is_file():
        logger.warning("--psd-summary %s not found; coverage statement omitted", args.psd_summary)
        return None

    summary = _json.loads(args.psd_summary.read_text())
    rejected_tiles = tuple(summary.get("rejected_tiles", []))

    # M26: Stage C classification captures lost, read from the sibling
    # classify/manifest.json (psd/ and classify/ share the sweep directory).
    # Absent manifest -> None (unknown), never "no loss".
    from cellscan.survey.coverage_loss import load_coverage_loss

    stage_c_loss = load_coverage_loss(args.psd_summary.parent.parent / "classify")

    gaps = band_plan.tile_coverage_gaps()
    bands_with_gaps = tuple(sorted({f"{rat.value} {band}" for rat, band, _, _ in gaps}))
    all_bands = sorted({f"{r.rat.value} {r.band}" for r in band_plan.in_scope_ranges()})
    bands_swept = tuple(b for b in all_bands if b not in bands_with_gaps)

    return CoverageStats(
        sweep_id=summary.get("sweep_id") or args.sweep_id,
        tile_count=summary.get("tile_count", 0),
        rejected_tile_count=len(rejected_tiles),
        rejected_tiles=rejected_tiles,
        bands_swept=bands_swept,
        bands_with_gaps=bands_with_gaps,
        measured_false_alarm_rate_per_bin=MEASURED_FALSE_ALARM_RATE_PER_BIN,
        false_alarm_operating_margin_db=DEFAULT_MARGIN_DB,
        stage_c_coverage_loss=None if stage_c_loss is None else tuple(stage_c_loss),
    )


def _run_report(args: argparse.Namespace) -> int:
    operators = load_operators(args.operators)
    coverage = _build_coverage_stats(args)
    conn = open_store(args.sqlite_output)
    try:
        text = render_report(conn, operators, sweep_id=args.sweep_id, coverage=coverage)
    finally:
        conn.close()
    if args.output:
        args.output.write_text(text)
        logger.info("wrote report to %s", args.output)
    else:
        print(text, end="")
    return 0


def render_audit_rows(scores_path: Path) -> str:
    """The candidates the audit lists injected into the searched set (M26),
    named in the persisted report so a result at one of them is not read as a
    raster-only blind-search result. Rows carry `audit_tag` from this milestone
    on; a missing or tag-less file renders nothing rather than a guess."""
    try:
        rows = [json.loads(line) for line in scores_path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return ""
    tagged = [r for r in rows if r.get("audit_tag")]
    if not tagged:
        return ""
    lines = ["", "AUDIT / NEGATIVE-CONTROL FREQUENCIES SEARCHED", "-" * 72,
             "  These centres are in the searched set because a fixed list names them, "
             "not (only) because the raster proposed them:"]
    for r in tagged:
        raster = "also a raster candidate" if r.get("n_hypotheses") else "injected only"
        lines.append(
            f"  {r['centre_hz'] / 1e6:>10.3f} MHz  {r.get('outcome')}"
            f"{' ' + str(r['technology']) if r.get('technology') else ''}  "
            f"[{', '.join(r['audit_tag'])}]  {raster}"
        )
    return "\n".join(lines) + "\n"


def render_stage_timings(stage_timings: dict[str, dict]) -> str:
    """The per-stage timing/count block appended to `report.txt`.

    `overlap` is what step 3's pipelining makes visible and a bare total
    would hide: stages now run concurrently, so the stage wall clocks sum to
    more than the sweep takes, and the difference is the time the overlap
    actually saved.
    """
    lines = ["", "STAGE TIMINGS", "-" * 72]
    if not stage_timings:
        lines.append("  (no stage ran in this invocation)")
        return "\n".join(lines) + "\n"

    lines.append(
        f"  {'stage':<18}{'status':<10}{'wall_clock':>11}"
        f"{'items':>8}{'done':>8}{'skipped':>9}{'failed':>8}"
    )
    total = 0.0
    for name, s in stage_timings.items():
        wall = s.get("wall_clock_s")
        total += wall or 0.0
        lines.append(
            f"  {name:<18}{s['status']:<10}"
            f"{(f'{wall:.1f}s' if wall is not None else '?'):>11}"
            f"{s['item_count']:>8}{s['completed_count']:>8}"
            f"{s['skipped_count']:>9}{s['failure_count']:>8}"
        )
    lines.append("-" * 72)
    lines.append(f"  {'sum of stages':<18}{'':<10}{total:>10.1f}s")
    overlapped = [
        name for name, s in stage_timings.items()
        if (s.get("detail") or {}).get("overlapped_with")
    ]
    if overlapped:
        lines.append(
            f"  note: {', '.join(overlapped)} ran concurrently with other "
            "stages, so the sum above exceeds the sweep's wall clock"
        )
    # M26: a stage whose status reads "complete" can still have lost
    # coverage; say so where the status is read.
    for name, s_ in stage_timings.items():
        detail = s_.get("detail") or {}
        if detail.get("coverage_complete") is False:
            lines.append(
                f"  note: {name} is \"{s_['status']}\" but lost "
                f"{detail.get('coverage_loss_count')} classification span(s) "
                "-- coverage INCOMPLETE (see COVERAGE above)"
            )
    return "\n".join(lines) + "\n"


def _stage0_counts(psd_manifest_path: Path) -> dict[str, int]:
    """Stage 0's real per-tile counts, read back from the PSD manifest it
    just wrote: one row per planned tile, each carrying its own
    `quality_passed` / `rejection_reason` / `error`.

    A tile that failed the quality gate is a `failure`, not a silent absence
    -- that distinction ("how many tiles failed the gate, distinctly from
    stage success") is the one
    docs/SURVEY_ORCHESTRATION_STATUS.md's "Left / not implemented" item 1
    named as the reason whole-stage 1/0 counts were not enough.
    """
    if not psd_manifest_path.is_file():
        return {}
    tiles = [
        json.loads(line) for line in psd_manifest_path.read_text().splitlines()
        if line.strip()
    ]
    failed = sum(1 for t in tiles if not t.get("quality_passed") or t.get("error"))
    return {
        "item_count": len(tiles),
        "completed_count": len(tiles) - failed,
        "skipped_count": 0,
        "failure_count": failed,
    }


def _stageA_counts(masks_summary_path: Path) -> dict[str, int]:
    """Stage A's item is an occupied block, and `summary.json` counts them
    alongside the tiles it evaluated. Nothing here can fail per item -- a
    tile Stage 0 rejected never reaches Stage A -- so `failure_count` stays
    0 and the tiles it read are kept in `detail` rather than conflated with
    the blocks it produced."""
    if not masks_summary_path.is_file():
        return {}
    summary = json.loads(masks_summary_path.read_text())
    blocks = int(summary.get("blocks") or 0)
    return {
        "item_count": blocks,
        "completed_count": blocks,
        "skipped_count": 0,
        "failure_count": 0,
    }


def _stageC_capture_counts(classify_manifest_path: Path) -> dict[str, int]:
    """Stage C-capture's items are the captures its plan called for. A block
    the planner could not fit under any ladder rate is `skipped` (the
    manifest's own `skipped_blocks`, which Stage E later turns into
    `energy_no_match` findings), and a capture that ran but failed its
    quality gate is a `failure` -- three genuinely different things that the
    old whole-stage 1/0 count collapsed into one."""
    if not classify_manifest_path.is_file():
        return {}
    manifest = json.loads(classify_manifest_path.read_text())
    captures = manifest.get("captures") or []
    skipped = len(manifest.get("skipped_blocks") or [])
    failed = sum(
        1 for c in captures
        if c.get("error") or c.get("quality_passed") is False or not c.get("meta_path")
    )
    return {
        "item_count": len(captures) + skipped,
        "completed_count": len(captures) - failed,
        "skipped_count": skipped,
        "failure_count": failed,
    }


def _classify_units(scores_path: Path, n_rows: int) -> dict[str, int]:
    """Stage C-classify's counting units (M26): `rows` are the candidate rows
    (`item_count`); `classified_rows` are those a technology was named for;
    `carriers` are the distinct centres among them. Read from `scores.jsonl`;
    a missing or unreadable file leaves only `rows`, never a guess."""
    units = {"rows": n_rows}
    try:
        classified = [
            r for r in (json.loads(line) for line in scores_path.read_text().splitlines() if line.strip())
            if r.get("outcome") == "classified"
        ]
    except (OSError, json.JSONDecodeError):
        return units
    units["classified_rows"] = len(classified)
    units["carriers"] = len({r.get("centre_hz") for r in classified})
    return units


# --- M30 (D75): exit-path closing of stage records --------------------------

# Stage name -> status path, for every stage record this process has started
# and not yet seen closed. `_close_open_stages` closes whatever still reads
# `running` on any exit path the process can observe.
_OPEN_STAGES: dict[str, Path] = {}
_STAGE_CLASSIFY = "stageC_classify"
_STAGE_CAPTURE = "stageC_capture"


def _note_failure(stage: str, message: str) -> None:
    """Tell the run record which stage failed and why (M30 defect 3)."""
    if _active_run_recorder is not None:
        _active_run_recorder.note_failure(stage, message)


def _classify_progress(classify_dir: Path) -> dict[str, Any]:
    """What classification actually did, from the files it left: rows scored,
    blocks classified (a block with a `classify_finished` event counts even if
    it produced no candidate row; without a timeline the distinct
    `capture_index` values in `scores.jsonl` are the fallback) and the usable
    captures never scored (M30 defects 2 and 5)."""
    scores_path = classify_dir / "scores.jsonl"
    rows = 0
    indices_in_scores: set[int] = set()
    try:
        for line in scores_path.read_text().splitlines():
            if not line.strip():
                continue
            rows += 1
            try:
                idx = json.loads(line).get("capture_index")
            except json.JSONDecodeError:
                continue
            if isinstance(idx, int):
                indices_in_scores.add(idx)
    except OSError:
        pass
    events = block_timeline.load_events(classify_dir / block_timeline.TIMELINE_FILENAME)
    classified = block_timeline.classified_capture_indices(events) | indices_in_scores
    try:
        manifest = json.loads((classify_dir / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        manifest = {}
    missing = not_classified_from_manifest(manifest, classified)
    return {
        "rows_scored": rows,
        "blocks_classified": len(classified),
        "blocks_not_classified": len(missing),
        "not_classified": missing,
    }


def _close_classify_failed(
    status_path: Path, classify_dir: Path, *, reason: str, error: str | None = None,
    exit_handler: bool = True,
) -> StageStatus | None:
    """Close a classify record that did not finish: `failed`, with the rows
    and blocks it really processed, and the blocks it never scored recorded as
    coverage loss (sidecar read by `load_coverage_loss`, so the report, the GUI
    and the Stage C capture record all show the sweep as incomplete). Sweep
    metadata only: no `SurveyFinding`, no store change."""
    progress = _classify_progress(classify_dir)
    missing = progress.pop("not_classified")
    if missing:
        write_not_classified(classify_dir, missing)
        _refresh_capture_coverage(classify_dir / "stage_status.json", classify_dir)
        for entry in missing:
            logger.warning(
                "survey: COVERAGE LOSS -- Stage C block %s (%s) %s: %s",
                entry["capture_index"], span_label(entry), entry["reason"], entry["detail"],
            )
    detail: dict[str, Any] = {
        "reason": reason,
        **({"error": error} if error else {}),
        "units": {
            "rows": progress["rows_scored"],
            "blocks_classified": progress["blocks_classified"],
            "blocks_not_classified": progress["blocks_not_classified"],
        },
        "coverage_complete": not missing,
        "coverage_loss_count": len(missing),
        "not_classified_blocks": [e["capture_index"] for e in missing],
    }
    return close_stage_if_running(
        status_path, ok=False, completed_count=progress["rows_scored"],
        item_count=progress["rows_scored"], detail=detail, exit_handler=exit_handler,
    )


def _refresh_capture_coverage(capture_status_path: Path, classify_dir: Path) -> None:
    """Rewrite the Stage C capture record's coverage fields so they include
    the not-classified sidecar. Status, counts and timing are untouched."""
    current = read_stage_status(capture_status_path)
    loss = load_coverage_loss(classify_dir)
    if current is None or loss is None:
        return
    write_stage_status(capture_status_path, dataclasses.replace(current, detail={
        **current.detail,
        "coverage_complete": not loss,
        "coverage_loss_count": len(loss),
        "coverage_loss": loss,
    }))


def _stage_started_after(path: Path, started_utc: str) -> bool:
    try:
        return path.stat().st_mtime >= datetime.fromisoformat(started_utc).timestamp()
    except (OSError, ValueError):
        return False


def _close_open_stages(output_dir: Path, *, reason: str) -> None:
    """Close every stage record this process opened that still reads
    `running`, with real counts and a finish time (M30 decision A). Status
    vocabulary stays `complete | failed`: a stage that demonstrably finished
    its own work is `complete`, anything else `failed` with
    `detail.closed_by_exit_handler` and the reason."""
    psd_dir, masks_dir, classify_dir = (output_dir / n for n in ("psd", "masks", "classify"))
    for name, path in list(_OPEN_STAGES.items()):
        current = read_stage_status(path)
        if current is None or current.status != "running":
            _OPEN_STAGES.pop(name, None)
            continue
        if name == _STAGE_CLASSIFY:
            closed = _close_classify_failed(path, classify_dir, reason=reason)
        elif name == "stageE_dispatch":
            timings = classify_dir / "dispatch_timings.json"
            counts: dict[str, int] = {}
            finished_own_work = False
            if _stage_started_after(timings, current.started_utc):
                try:
                    raw = json.loads(timings.read_text()).get("counts") or {}
                    counts = {k: int(raw[k]) for k in (
                        "item_count", "completed_count", "skipped_count", "failure_count") if k in raw}
                    finished_own_work = len(counts) == 4
                except (OSError, json.JSONDecodeError):
                    pass
            closed = close_stage_if_running(
                path, ok=finished_own_work,
                **(counts or {"completed_count": 0, "failure_count": 1}),
                detail={"reason": reason},
            )
        else:
            counts = {
                "stage0": lambda: _stage0_counts(psd_dir / "manifest.jsonl"),
                "stageA": lambda: _stageA_counts(masks_dir / "summary.json"),
                _STAGE_CAPTURE: lambda: _stageC_capture_counts(classify_dir / "manifest.json"),
            }.get(name, lambda: {})() or {"completed_count": 0, "failure_count": 1}
            closed = close_stage_if_running(path, ok=False, detail={"reason": reason}, **counts)
        if closed is not None:
            logger.warning("survey: stage %s was still 'running' at exit (%s); recorded as %s",
                           name, reason, closed.status)
        _OPEN_STAGES.pop(name, None)


def _check_stage_counts(name: str, counts: dict[str, int]) -> None:
    """`item_count == completed + skipped + failure` is the invariant a
    reader of a stage-status record should be able to rely on. A stage that
    breaks it is reported, never quietly reconciled (CLAUDE.md rule 8)."""
    if not counts:
        return
    parts = counts["completed_count"] + counts["skipped_count"] + counts["failure_count"]
    if parts != counts["item_count"]:
        logger.warning(
            "survey: %s stage-status counts do not add up: item_count=%d but "
            "completed+skipped+failure=%d; recorded as measured",
            name, counts["item_count"], parts,
        )
    # M26: rows and cells are different units; a stage that reports both can
    # never have more cells than findings.
    if "cell_count" in counts and "finding_count" in counts \
            and counts["cell_count"] > counts["finding_count"]:
        logger.warning(
            "survey: %s stage-status counts are inconsistent: cell_count=%d exceeds "
            "finding_count=%d; recorded as measured",
            name, counts["cell_count"], counts["finding_count"],
        )


class BlockFeed:
    """A hand-off of classified rows from Stage C-classify to Stage E.

    Stage C-classify calls `publish()` once per Stage C block, in block
    order, as soon as that block's rows are written to `scores.jsonl`.
    Stage E consumes `batches()`, which yields each block's rows in the same
    order and then stops once `close()` has been called and the backlog is
    drained.

    Deliberately a plain `queue.Queue` behind two methods rather than a
    shared list: the producer and the consumer are different threads, the
    consumer must *block* rather than spin while the producer is still
    classifying, and the end of the stream has to be unambiguous even when
    the producer died. `close()` is idempotent and is called from the
    producer's `finally`, so a classify failure ends the stream instead of
    hanging Stage E forever.

    Rows are handed over, never shared: Stage C does not touch a batch again
    after publishing it.
    """

    _SENTINEL = object()

    def __init__(self, timeline_path: Path | None = None) -> None:
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._closed = threading.Event()
        self.published_blocks = 0
        self._timeline_path = timeline_path

    def publish(self, capture_index: int, rows: list[dict[str, Any]]) -> None:
        if self._closed.is_set():   # a late publish after close is a bug, not data loss
            logger.warning("survey: block %d classified after the feed closed; "
                           "its rows reach Stage E only on a later --resume", capture_index)
            return
        self.published_blocks += 1
        self._queue.put((capture_index, rows))
        block_timeline.record_event(
            self._timeline_path, capture_index, block_timeline.EVENT_PUBLISHED)

    def close(self) -> None:
        if not self._closed.is_set():
            self._closed.set()
            self._queue.put(self._SENTINEL)

    def batches(self) -> "Iterator[list[dict[str, Any]]]":
        while True:
            block_timeline.record_event(
                self._timeline_path, None, block_timeline.EVENT_STAGE_E_WAIT_STARTED)
            item = self._queue.get()
            if item is self._SENTINEL:
                block_timeline.record_event(
                    self._timeline_path, None, block_timeline.EVENT_STAGE_E_FEED_CLOSED)
                return
            capture_index, rows = item
            block_timeline.record_event(
                self._timeline_path, capture_index, block_timeline.EVENT_STAGE_E_RECEIVED)
            logger.info("survey: Stage E received block %d (%d row(s)) from Stage C",
                        capture_index, len(rows))
            yield rows


def _run_survey(args: argparse.Namespace) -> int:
    """M15 Stage E task 5: run a full sweep end to end, or resume from a
    stored sweep's PSDs without re-capturing.

    Orchestrates the existing per-stage tools by calling their own `main()`
    functions with a constructed argv, exactly as if each had been run by
    hand -- Stage 0's `survey_sweep`, Stage A's `survey_occupancy mask`,
    Stage C's `survey_classify_capture` and `survey_classify`, and Stage E's
    own `survey_dispatch_capture`. No stage's logic is reimplemented here.
    `--resume` skips a stage whose output artifact already exists under
    `--output-dir`, which is what makes debugging one stage at a time
    possible without re-capturing the ones before it.
    """
    import tools.survey_classify as classify_tool

    if args.resume and args.output_dir is None:
        logger.error(
            "survey: --resume requires an explicit --output-dir naming the "
            "directory of the sweep being resumed; refusing to guess one"
        )
        return 1

    # LTE Stage C runs tools/lte_cellsearch_file (docs/LTE_CELLSEARCH.md).
    # Checked before any stage touches the radio: discovering it missing
    # once Stage C's capture thread is already running would abandon a live
    # capture session.
    requested = (
        frozenset(t.strip().lower() for t in args.technologies.split(",") if t.strip())
        if args.technologies else None
    )
    try:
        classify_tool.require_lte_helper(requested)
    except SystemExit as exc:
        logger.error("survey: %s", exc)
        return 2
    # NR native multi-window tool (M29, D73): on by default, but a missing
    # binary must never block a survey -- each NR hypothesis falls back to the
    # stock ssb_file_test path with a recorded reason. Warn once, up front.
    if (
        getattr(args, "nr_native_windows", True)
        and (requested is None or "nr" in requested)
    ):
        try:
            default_native_binary()
        except NativeWindowsError as exc:
            logger.warning(
                "survey: native NR tool is missing (%s); the stock ssb_file_test "
                "path will be used for every NR hypothesis", exc,
            )

    # NR SIB1 tools (M14, D83): off by default; when asked for, a missing binary
    # never blocks a survey -- the cell stays MIB-level with the reason recorded.
    if getattr(args, "nr_sib1", False) and (requested is None or "nr" in requested):
        from cellscan.decoders.nr.sib1_file_runner import (
            default_sib1_asn1_binary,
            default_sib1_file_binary,
        )

        for binary in (default_sib1_file_binary(), default_sib1_asn1_binary()):
            if not binary.is_file():
                logger.warning(
                    "survey: --nr-sib1 is on but %s is missing; NR cells will stay MIB-level "
                    "with the reason recorded (scripts/build_nr_sib1_file.sh, "
                    "scripts/build_nr_sib1_asn1.sh)", binary,
                )

    sweep_id = args.sweep_id or f"SWEEP_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = (args.output_dir or (_DEFAULT_SURVEY_OUT_ROOT / sweep_id)).resolve()
    logger.info("survey: sweep-id=%s output-dir=%s", sweep_id, output_dir)
    print(f"sweep-id: {sweep_id}")
    print(f"output-dir: {output_dir}")

    args.sweep_id = sweep_id
    output_dir.mkdir(parents=True, exist_ok=True)
    psd_dir = output_dir / "psd"
    masks_dir = output_dir / "masks"
    classify_dir = output_dir / "classify"
    for d in (psd_dir, masks_dir, classify_dir):
        d.mkdir(parents=True, exist_ok=True)

    # M24: the durable run record is written as soon as the output directory
    # exists and before the preflight, the thermal guard or any capture. The
    # survey process, not whatever launched it, owns the fact that it runs.
    try:
        recorder = RunRecorder(output_dir, sweep_id)
        recorder.start()
    except (OSError, ValueError) as exc:
        logger.error("survey: cannot write %s (%s); refusing to run without a "
                     "durable run record -- nothing was captured",
                     output_dir / "run.json", exc)
        return 1
    global _active_run_recorder
    try:
        with recorder.observing():
            rc = _run_survey_guarded(args, output_dir, recorder)
            recorder.finish_from_exit_code(rc)
    finally:
        _active_run_recorder = None
    return rc


# The run record of the survey in this process, read by `_run_survey_stages`
# (whose signature tests stub, so it is not threaded through as a parameter).
_active_run_recorder: RunRecorder | None = None


def _begin_stage(
    name: str, fingerprint: str, status_path: Path,
    run_recorder: RunRecorder | None, item_count: int = 0,
):
    """Start a stage and publish its `running` record at once (M24), and tell
    the run record which stage is current. Returns what `start_stage_status`
    does, so the caller's `finish` is unchanged."""
    status, t0 = start_stage_status(name, fingerprint, item_count)
    write_stage_status(status_path, status)
    _OPEN_STAGES[name] = status_path
    if run_recorder is not None:
        run_recorder.set_stage(name)
    return status, t0


def _reserve_radio_cpus(
    sweep_id: str, profile: host_profile.HostProfile, guard_cpus: str | None,
) -> None:
    """Keep every survey process off the cores receiving the radio stream."""
    if not device_capabilities().survey_reserve_radio_cpus:
        return
    from cellscan.capture.uhd_capabilities import RADIO_CPUS_ENV

    avoid = frozenset(cpu_policy.parse_cpulist(guard_cpus)) if guard_cpus else frozenset()
    radio, reserved = host_profile.radio_cpu_reservation(profile, avoid=avoid)
    if not radio:
        logger.warning("survey %s: no CPUs reserved for the radio stream on this "
                       "host; expect sample loss under classify load", sweep_id)
        return
    os.environ[RADIO_CPUS_ENV] = ",".join(str(cpu) for cpu in radio)
    os.sched_setaffinity(0, os.sched_getaffinity(0) - reserved)
    logger.info("survey %s: radio CPUs %s, workers kept off %s",
                sweep_id, radio, sorted(reserved))


def _resolve_survey_workers(args: argparse.Namespace) -> host_profile.ResolvedWorkers:
    """Resolve (once per `args`) the classify and decode worker counts from
    the host profile (M35 phase 2, D85). Never raises: unreadable /proc or
    /sys degrades to conservative counts with WARNINGs."""
    cached = getattr(args, "_resolved_workers", None)
    if cached is not None:
        return cached
    profile = host_profile.detect_host()
    resolved = host_profile.resolve_workers(
        profile, getattr(args, "classify_workers", host_profile.AUTO),
        getattr(args, "decode_workers", host_profile.AUTO),
    )
    args._host_profile = profile
    args._resolved_workers = resolved
    return resolved


def _record_host_config(args: argparse.Namespace, recorder: RunRecorder) -> None:
    """Log the resolved host profile and worker counts at INFO and store them
    in `run.json` (additive `host_config`)."""
    resolved = _resolve_survey_workers(args)
    profile: host_profile.HostProfile = args._host_profile
    logger.info("survey %s: %s", args.sweep_id, host_profile.describe(profile, resolved))
    for reason in resolved.reasons:
        logger.info("survey %s: worker sizing: %s", args.sweep_id, reason)
    guard_cpus = cpu_policy.load_policy().guard_cpus(profile)
    scale = timeouts.timeout_scale()
    logger.info("survey %s: thermal guard CPUs %s; decoder timeout scale %.2f",
                args.sweep_id, guard_cpus, scale)
    recorder.annotate(host_config=host_profile.resolved_config_dict(
        profile, resolved, {"guard_cpus": guard_cpus, "timeout_scale": scale}))


def _run_survey_guarded(
    args: argparse.Namespace, output_dir: Path, recorder: RunRecorder
) -> int:
    """Preflight, thermal guard and stages, run inside `_run_survey`'s run
    record."""
    global _active_run_recorder
    _active_run_recorder = recorder
    _OPEN_STAGES.clear()
    disk_floor.reset_observations()
    recorder.set_stage("preflight")
    _record_host_config(args, recorder)
    # M30 (D75) decision G: report, never delete, `cellscan-*` temp directories
    # earlier runs left behind (one may belong to a process still running).
    temp_root.warn_leftover_temp_dirs()
    # Thermal safety (docs/ARCHITECTURE.md D59): before anything touches the
    # radio. The env vars are exported for the workers spawned later; the
    # parent's own affinity is deliberately untouched so the OTA capture tool is not
    # restricted.
    cpu_policy.configure_parent_environment(args.cpu_policy)
    _reserve_radio_cpus(args.sweep_id, args._host_profile,
                        cpu_policy.load_policy().guard_cpus(args._host_profile))
    preflight = thermal.run_preflight(
        output_dir,
        thermal.PreflightOptions(
            max_pl1_w=args.max_pl1_w,
            allow_uncapped_power=args.allow_uncapped_power,
            allow_hot_start=args.allow_hot_start,
            allow_low_disk=args.allow_low_disk,
        ),
    )
    if not preflight.ok:
        logger.error("survey: preflight refused (%d check(s)); nothing was captured",
                     len(preflight.refusals))
        _note_failure("preflight", "; ".join(preflight.refusals))
        return thermal.EXIT_PREFLIGHT_REFUSED

    guard_proc = None
    if args.no_thermal_guard:
        logger.warning("survey: --no-thermal-guard set -- running WITHOUT the "
                       "automatic thermal guard")
    else:
        try:
            guard_proc = thermal.start_guard(
                os.getpid(), output_dir, cpu_policy.load_policy(),
            )
        except RuntimeError as exc:
            logger.error("survey: thermal guard failed to start: %s. Refusing to "
                         "run unguarded; fix it or pass --no-thermal-guard.", exc)
            _note_failure("preflight", f"thermal guard failed to start: {exc}")
            return thermal.EXIT_PREFLIGHT_REFUSED

    # One per-sweep temp root for every cellscan temp directory (decision G),
    # removed when the survey exits on any path it can observe.
    sweep_temp = temp_root.SweepTempRoot(args.sweep_id)
    sweep_temp.create()
    finalised = threading.Event()

    def _finalise(reason: str) -> None:
        """Everything that must happen once, however the survey ends: close
        stage records still `running`, record the minimum free disk, report a
        failed write by the OTA capture tool's leftover `.tmp` files, remove the temp
        root. Idempotent; also registered as the run record's exit hook so the
        SIGTERM path runs it. Never raises."""
        if finalised.is_set():
            return
        finalised.set()
        try:
            _close_open_stages(output_dir, reason=reason)
        except Exception:  # noqa: BLE001 -- the survey's own exit must not be masked
            logger.exception("survey: closing open stage records failed")
        try:
            observed = [
                v for v in (
                    disk_floor.min_free_from_guard_csv(
                        output_dir / thermal.THERMAL_SUBDIR
                        / f"{thermal.GUARD_OUT_PREFIX_NAME}_system.csv"),
                    None if disk_floor.min_observed_free_bytes() is None
                    else disk_floor.min_observed_free_bytes() / disk_floor.BYTES_PER_GB,
                ) if v is not None
            ]
            if observed:
                minimum = round(min(observed), 2)
                recorder.annotate(min_free_disk_gb=minimum)
                logger.info("survey %s: minimum free disk observed %.2f GB", args.sweep_id, minimum)
            temp_root.warn_leftover_sigmf_tmp([Path(args.output_root), output_dir], args.sweep_id)
        except Exception:  # noqa: BLE001
            logger.exception("survey: end-of-run disk reporting failed")
        sweep_temp.cleanup()

    recorder.add_exit_hook(lambda: _finalise("interrupted by signal or unobserved exit"))
    try:
        return _run_survey_stages(args, output_dir)
    finally:
        thermal.stop_guard(guard_proc)
        _finalise("survey exited before this stage finished")


def _run_survey_stages(args: argparse.Namespace, output_dir: Path) -> int:
    """The survey's stages, run between preflight and guard shutdown by
    `_run_survey`."""
    run_recorder = _active_run_recorder
    import tools.survey_classify as classify_tool
    import tools.survey_classify_capture as classify_capture_tool
    import tools.survey_dispatch_capture as dispatch_capture_tool
    import tools.survey_occupancy as occupancy_tool
    import tools.survey_sweep as sweep_tool

    psd_dir = output_dir / "psd"
    masks_dir = output_dir / "masks"
    classify_dir = output_dir / "classify"

    binary_argv = ["--binary", str(args.binary)] if args.binary else []
    limit_argv = ["--limit", str(args.limit)] if args.limit is not None else []

    tiles_argv: list[str] = []
    if args.bands:
        from cellscan.survey.band_plan import in_scope_ranges, tile_plan

        wanted = {b.strip() for b in args.bands.split(",") if b.strip()}
        ranges = [r for r in in_scope_ranges() if f"{r.rat.value}:{r.band}" in wanted]
        found = {f"{r.rat.value}:{r.band}" for r in ranges}
        unknown = wanted - found
        if unknown:
            logger.error("survey: --bands: unknown band key(s) %s", sorted(unknown))
            return 1
        indices = sorted({
            tile.index
            for tile in tile_plan()
            for r in ranges
            if tile.low_hz <= r.high_hz and tile.high_hz >= r.low_hz
        })
        if not indices:
            logger.error("survey: --bands %s matched no tile (should be unreachable "
                         "given Gate 0's coverage guarantee)", sorted(wanted))
            return 1
        logger.info("survey: --bands restricts sweep to %d/%d tile(s)",
                    len(indices), len(tile_plan()))
        tiles_argv = ["--tiles", ",".join(str(i) for i in indices)]

    technologies_argv = (
        ["--technologies", args.technologies] if args.technologies else []
    )
    nr_native_windows = bool(getattr(args, "nr_native_windows", True))
    # Forwarded explicitly both ways to tools/survey_classify.py (on by default
    # since 2026-10-04), so the two defaults can never silently drift apart.
    technologies_argv = [
        *technologies_argv,
        "--nr-native-windows" if nr_native_windows else "--no-nr-native-windows",
    ]
    nr_reduced_search = bool(getattr(args, "nr_reduced_search", False))
    technologies_argv = [
        *technologies_argv,
        "--nr-reduced-search" if nr_reduced_search else "--no-nr-reduced-search",
    ]

    # Stage status records (cellscan/survey/stage_status.py): one per stage,
    # under that stage's own output directory. `--resume` skips a stage only
    # when its status record exists, is 'complete', AND its recorded input
    # fingerprint matches this run's -- existence of the output artifact
    # alone (the pre-existing behaviour) is no longer sufficient, so a resume
    # with different --bands/--technologies, or over a partially-written
    # artifact, re-runs the stage instead of silently reusing stale output.
    stage_timings: dict[str, dict] = {}

    def _gate(name: str, status_path: Path, fingerprint: str) -> bool:
        """Returns True if the stage should be skipped. Always logs why,
        whichever way it goes (CLAUDE.md rule 8)."""
        if not args.resume:
            return False
        skip, reason = is_resumable(status_path, expected_fingerprint=fingerprint)
        if skip:
            logger.info("survey: resuming -- %s: %s", name, reason)
        else:
            logger.info("survey: not resuming %s (re-running): %s", name, reason)
        return skip

    # --- Stage 0: sweep -----------------------------------------------------
    stage0_status_path = psd_dir / "stage_status.json"
    stage0_fingerprint = fingerprint_inputs("stage0", tiles_argv, limit_argv, args.sweep_id)
    if _gate("Stage 0 (sweep)", stage0_status_path, stage0_fingerprint):
        pass
    else:
        status, t0 = _begin_stage("stage0", stage0_fingerprint, stage0_status_path, run_recorder)
        rc = sweep_tool.main([
            "--output-dir", str(psd_dir), "--output-root", str(args.output_root.resolve()),
            "--sweep-id", args.sweep_id, *binary_argv, *tiles_argv,
            *( ["--keep-iq"] if args.keep_iq else [] ),
        ])
        counts = _stage0_counts(psd_dir / "manifest.jsonl") or {
            "item_count": 0, "completed_count": 1 if rc == 0 else 0,
            "skipped_count": 0, "failure_count": 0 if rc == 0 else 1,
        }
        _check_stage_counts("Stage 0", counts)
        write_stage_status(stage0_status_path, finish_stage_status(
            status, t0, ok=rc == 0, **counts,
        ))
        stage_timings["stage0"] = read_stage_status(stage0_status_path).to_dict()
        if rc != 0:
            logger.error("survey: Stage 0 sweep failed (exit %d)", rc)
            _note_failure("stage0", f"Stage 0 sweep exited with code {rc}")
            return rc

    # --- Stage A: occupancy masking -----------------------------------------
    stageA_status_path = masks_dir / "stage_status.json"
    psd_manifest_path = psd_dir / "manifest.jsonl"
    psd_fp = fingerprint_file(psd_manifest_path) if psd_manifest_path.is_file() else "no-manifest"
    stageA_fingerprint = fingerprint_inputs(
        "stageA", args.floor, args.margin_db, args.trace, args.dilate_hz, psd_fp,
    )
    if _gate("Stage A (occupancy)", stageA_status_path, stageA_fingerprint):
        pass
    else:
        status, t0 = _begin_stage("stageA", stageA_fingerprint, stageA_status_path, run_recorder)
        occ_argv = ["mask", "--psd-dir", str(psd_dir), "--output-dir", str(masks_dir),
                    "--floor", args.floor]
        if args.margin_db is not None:
            occ_argv += ["--margin-db", str(args.margin_db)]
        if args.trace is not None:
            occ_argv += ["--trace", args.trace]
        if args.dilate_hz is not None:
            occ_argv += ["--dilate-hz", str(args.dilate_hz)]
        rc = occupancy_tool.main(occ_argv)
        counts = _stageA_counts(masks_dir / "summary.json") or {
            "item_count": 0, "completed_count": 1 if rc == 0 else 0,
            "skipped_count": 0, "failure_count": 0 if rc == 0 else 1,
        }
        _check_stage_counts("Stage A", counts)
        write_stage_status(stageA_status_path, finish_stage_status(
            status, t0, ok=rc == 0, **counts,
        ))
        stage_timings["stageA"] = read_stage_status(stageA_status_path).to_dict()
        if rc != 0:
            logger.error("survey: Stage A occupancy masking failed (exit %d)", rc)
            _note_failure("stageA", f"Stage A occupancy masking exited with code {rc}")
            return rc

    # --- Stage C, capture + classify -----------------------------------------
    # Stage C-capture keeps its own pre-existing atomic manifest +
    # `completion_status` mechanism (tools/survey_classify_capture.py) --
    # left as-is per this task's instructions, not folded into stage_status.
    # A stage_status record is still written alongside it purely so its
    # timing appears in the end-of-run summary (task 8) on equal footing
    # with the other stages.
    classify_manifest = classify_dir / "manifest.json"
    stageC1_status_path = classify_dir / "stage_status.json"
    scores_path = classify_dir / "scores.jsonl"
    stageC2_status_path = classify_dir / "classify_stage_status.json"
    blocks_path = masks_dir / "blocks.jsonl"
    blocks_fp = fingerprint_file(blocks_path) if blocks_path.is_file() else "no-blocks"
    stageC1_fingerprint = fingerprint_inputs("stageC_capture", limit_argv, blocks_fp)
    if args.resume and classify_manifest.exists() and not classify_capture_tool.manifest_is_complete(classify_manifest):
        logger.error("survey: Stage C manifest is incomplete; refusing to treat partial IQ as complete")
        _note_failure(_STAGE_CAPTURE, "Stage C manifest is incomplete on --resume")
        return 2
    manifest_complete = classify_capture_tool.manifest_is_complete(classify_manifest)
    resumable_c1, reason_c1 = (
        is_resumable(stageC1_status_path, expected_fingerprint=stageC1_fingerprint)
        if args.resume else (False, "not a resume run")
    )
    classify_overlapped = False
    block_feed: "BlockFeed | None" = None
    classify_thread: threading.Thread | None = None
    classify_outcome: dict[str, Any] = {}
    t0_c2 = 0.0
    status_c2_running: StageStatus | None = None
    if args.resume and manifest_complete and resumable_c1:
        logger.info("survey: resuming -- Stage C (capture): %s", reason_c1)
    else:
        if args.resume and manifest_complete and not resumable_c1:
            logger.info(
                "survey: not resuming Stage C (capture) despite a complete "
                "manifest -- inputs changed since it was captured (%s); re-running", reason_c1,
            )
        # Overlapped capture + classify (task C part 3, 2026-09-15 survey
        # redesign): a fresh capture is about to run, so Stage C-classify's
        # own inputs are stale regardless of its resume gate below -- this
        # branch always classifies fresh too, concurrently rather than
        # after. Stage C-capture runs in a background thread while this
        # thread classifies each capture as soon as its manifest entry
        # lands (tools.survey_classify.run_incremental), instead of waiting
        # for the whole capture stage to finish first.
        status_c1, t0_c1 = _begin_stage(
            "stageC_capture", stageC1_fingerprint, stageC1_status_path, run_recorder,
        )
        t0_c2 = t0_c1  # classify's real work starts alongside capture's
        # M24: classify's record exists, `running`, from its real start. Its
        # input fingerprint is not known until the capture manifest is final,
        # so the closing record below carries the final one; a `running`
        # record is never resumable regardless of fingerprint.
        status_c2_running, _ = start_stage_status(
            "stageC_classify",
            fingerprint_inputs("stageC_classify", args.technologies, "pending"),
        )
        write_stage_status(stageC2_status_path, status_c2_running)
        _OPEN_STAGES[_STAGE_CLASSIFY] = stageC2_status_path

        capture_argv = [
            "--output-dir", str(classify_dir), "--masks-dir", str(masks_dir),
            "--session-id", args.sweep_id, *binary_argv, *limit_argv,
        ]
        if getattr(args, "empty_control_hz", None) is not None:
            capture_argv.extend(["--empty-control-hz", str(args.empty_control_hz)])
        capture_result: list[int] = []
        capture_errors: list[BaseException] = []
        stop_event = threading.Event()

        def _run_capture_stage() -> None:
            try:
                capture_result.append(classify_capture_tool.main(capture_argv))
            except BaseException as exc:            # noqa: BLE001 -- surfaced below
                # M30: an exception out of the capture tool (the in-sweep
                # disk floor, for one) must reach the survey's failure path
                # with its own message, not die as a thread traceback.
                capture_errors.append(exc)
            finally:
                stop_event.set()

        capture_thread = threading.Thread(target=_run_capture_stage, daemon=True)
        capture_thread.start()

        technologies = frozenset(
            t.strip().lower() for t in args.technologies.split(",") if t.strip()
        ) if args.technologies else None

        # Pipelining (step 3). Classification now runs on its own thread and
        # publishes each block's rows to `block_feed` the moment they are
        # written to scores.jsonl, so Stage E can begin dispatching that
        # block while later blocks are still being classified.
        #
        # **Stage E still cannot start until Stage C-capture has exited.**
        # The OTA backend's receiver is a single-owner device enforced by process lifetime
        # (CLAUDE.md §4) and Stage C-capture holds it through its own
        # `PersistentOtaCapturer` for the whole of that stage; two open
        # sessions is exactly the failure D36 reproduced against real
        # hardware. So the main thread below joins the capture thread first
        # and only then dispatches. That costs almost nothing: Stage
        # C-capture is ~20 s of the sweep while Stage C-classify is ~16 min,
        # and it is classify that Stage E now overlaps.
        block_feed = BlockFeed(classify_dir / block_timeline.TIMELINE_FILENAME)

        def _run_classify_stage() -> None:
            try:
                n, cost = classify_tool.run_incremental(
                    classify_dir, masks_dir, scores_path,
                    technologies=technologies, stop_event=stop_event,
                    workers=_resolve_survey_workers(args).classify,
                    on_capture_classified=lambda idx, rows: block_feed.publish(idx, rows),
                    **({"nr_native_windows": True} if nr_native_windows else {}),
                    **({"nr_reduced_search": True} if nr_reduced_search else {}),
                )
                classify_outcome["n_rows"] = n
                classify_outcome["cost"] = cost
            except BaseException as exc:            # noqa: BLE001 -- re-raised below
                classify_outcome["error"] = exc
            finally:
                # Always close the feed, including on a classify failure, so
                # a Stage E consuming it terminates instead of hanging.
                block_feed.close()

        classify_thread = threading.Thread(target=_run_classify_stage, daemon=True)
        classify_thread.start()

        capture_thread.join()
        rc = capture_result[0] if capture_result else 1
        if capture_errors:
            logger.error("survey: Stage C capture stopped: %s", capture_errors[0])
            _note_failure(_STAGE_CAPTURE, f"{type(capture_errors[0]).__name__}: {capture_errors[0]}")

        counts_c1 = _stageC_capture_counts(classify_manifest) or {
            "item_count": 0, "completed_count": 1 if rc == 0 else 0,
            "skipped_count": 0, "failure_count": 0 if rc == 0 else 1,
        }
        _check_stage_counts("Stage C (capture)", counts_c1)
        # M26: coverage loss is recorded beside the completion state, never
        # in place of it -- `status` stays "complete"/"failed", and the lost
        # spans are named here and in the report's COVERAGE section.
        c1_detail: dict[str, Any] = {}
        c1_loss = load_coverage_loss(classify_dir)
        if c1_loss is not None:
            c1_detail = {
                "units": {"captures": counts_c1["item_count"]},
                "coverage_complete": not c1_loss,
                "coverage_loss_count": len(c1_loss),
                "coverage_loss": c1_loss,
            }
            for entry in c1_loss:
                logger.warning(
                    "survey: COVERAGE LOSS -- Stage C block %s (%s) %s: %s",
                    entry["capture_index"], span_label(entry), entry["reason"], entry["detail"],
                )
        write_stage_status(stageC1_status_path, finish_stage_status(
            status_c1, t0_c1, ok=rc == 0, detail=c1_detail, **counts_c1,
        ))
        _OPEN_STAGES.pop(_STAGE_CAPTURE, None)
        stage_timings["stageC_capture"] = read_stage_status(stageC1_status_path).to_dict()
        if rc != 0:
            # Unchanged failure semantics: a failed capture stage aborts the
            # sweep before Stage E dispatches anything. The classify thread
            # is joined first so it is never left running behind a return.
            classify_thread.join()
            _close_classify_failed(
                stageC2_status_path, classify_dir,
                reason="stage C capture failed; classify abandoned", exit_handler=False,
            )
            _OPEN_STAGES.pop(_STAGE_CLASSIFY, None)
            logger.error("survey: Stage C targeted capture failed (exit %d)", rc)
            if not capture_errors:
                _note_failure(_STAGE_CAPTURE, f"Stage C capture exited with code {rc}")
            return rc

        classify_overlapped = True

    # --- Stage C, classify (only when capture above was resumed/skipped) -----
    if classify_overlapped:
        pass
    else:
        classify_manifest_fp = (
            fingerprint_file(classify_manifest) if classify_manifest.is_file() else "no-manifest"
        )
        stageC2_fingerprint = fingerprint_inputs(
            "stageC_classify", args.technologies, classify_manifest_fp,
        )
        if _gate("Stage C (classify)", stageC2_status_path, stageC2_fingerprint):
            pass
        else:
            status, t0 = _begin_stage(
                "stageC_classify", stageC2_fingerprint, stageC2_status_path, run_recorder,
            )
            rc = classify_tool.main([
                "--session-dir", str(classify_dir), "--masks-dir", str(masks_dir),
                "--output", str(scores_path), *technologies_argv,
            ])
            n_scores_rows = sum(
                1 for line in scores_path.read_text().splitlines() if line.strip()
            ) if scores_path.is_file() else 0
            write_stage_status(stageC2_status_path, finish_stage_status(
                status, t0, item_count=n_scores_rows,
                completed_count=n_scores_rows if rc == 0 else 0,
                failure_count=0 if rc == 0 else n_scores_rows,
                ok=rc == 0,
            ))
            stage_timings["stageC_classify"] = read_stage_status(stageC2_status_path).to_dict()
            if rc != 0:
                logger.error("survey: Stage C classification failed (exit %d)", rc)
                _note_failure(_STAGE_CLASSIFY, f"Stage C classification exited with code {rc}")
                return rc

    # --- Stage E: dispatch ----------------------------------------------------
    # Stage E has its own row/cluster-level checkpoint
    # (tools/survey_dispatch_capture.py's --checkpoint, default
    # <classify_dir>/dispatch_checkpoint.json) rather than a single
    # whole-stage skip -- a re-invocation always re-runs Stage E, but rows
    # and clusters already dispatched are skipped internally.
    dispatch_argv = [
        "--scores", str(scores_path), "--masks-dir", str(masks_dir),
        "--session-dir", str(classify_dir), "--sweep-id", args.sweep_id,
        "--sqlite-output", str(args.sqlite_output), "--output-root", str(args.output_root.resolve()),
        *binary_argv,
    ]
    if args.location_lat is not None:
        dispatch_argv += ["--location-lat", str(args.location_lat)]
    if args.location_lon is not None:
        dispatch_argv += ["--location-lon", str(args.location_lon)]
    if args.location_label is not None:
        dispatch_argv += ["--location-label", args.location_label]
    if args.location_source is not None:
        dispatch_argv += ["--location-source", args.location_source]
    if args.keep_iq:
        dispatch_argv += ["--keep-iq"]
    if getattr(args, "gsm_neighbour_dedup", False):
        dispatch_argv += ["--gsm-neighbour-dedup"]
    # Always forwarded as the resolved integer (M35 phase 2, D85): 'auto' is
    # resolved here from the host profile, so the dispatch tool's own default
    # never decides a survey's worker count.
    dispatch_argv += ["--decode-workers", str(_resolve_survey_workers(args).decode)]
    # Always forwarded explicitly (on by default since 2026-09-26) rather
    # than only on operator override, so this CLI's own default can never
    # silently drift from tools/survey_dispatch_capture.py's own --
    # both defaults are True today, but a future change to either one
    # would otherwise go unnoticed here.
    dispatch_argv += ["--decode-hints" if getattr(args, "decode_hints", True) else "--no-decode-hints"]
    # Same reasoning as --decode-hints above: forwarded explicitly both ways.
    dispatch_argv += [
        "--lte-thin-decoder" if getattr(args, "lte_thin_decoder", True) else "--no-lte-thin-decoder"
    ]
    dispatch_argv += [
        "--nr-native-windows" if nr_native_windows else "--no-nr-native-windows"
    ]
    dispatch_argv += [
        "--nr-reduced-search" if nr_reduced_search else "--no-nr-reduced-search"
    ]
    # M14 (D83): default OFF, forwarded explicitly both ways like the two above.
    dispatch_argv += ["--nr-sib1" if getattr(args, "nr_sib1", False) else "--no-nr-sib1"]
    if getattr(args, "lte_srsue_retry", False):
        dispatch_argv += ["--lte-srsue-retry"]
    if getattr(args, "lte_srsue_retry_timeout_s", None) is not None:
        dispatch_argv += ["--lte-srsue-retry-timeout-s", str(args.lte_srsue_retry_timeout_s)]
    if getattr(args, "lte_srsue_retry_on_no_cell", False):
        dispatch_argv += ["--lte-srsue-retry-on-no-cell"]
    stageE_status_path = classify_dir / "dispatch_stage_status.json"
    stageE_fingerprint = fingerprint_inputs("stageE", str(scores_path))
    status, t0 = _begin_stage(
        "stageE_dispatch", stageE_fingerprint, stageE_status_path, run_recorder,
    )
    # Pipelining (step 3). When Stage C classified fresh on its own thread
    # above, Stage E consumes that thread's per-block feed and starts
    # dispatching the first block while the last ones are still classifying.
    # When Stage C was resumed or skipped, there is no producer and no
    # overlap to win: `row_batches=None` makes Stage E read the finished
    # `scores.jsonl` in one batch, exactly as it always did.
    if block_feed is not None:
        rc = dispatch_capture_tool.main(dispatch_argv, row_batches=block_feed.batches())
    else:
        rc = dispatch_capture_tool.main(dispatch_argv)
    classify_error: BaseException | None = None
    if classify_thread is not None:
        # Stage E's generator only returns once the feed is closed, which
        # happens in the classify thread's `finally`, so by here the thread
        # has finished its work; join() is the formality that makes that
        # guaranteed rather than probable.
        classify_thread.join()
        classify_error = classify_outcome.get("error")

    # Stage E's own record is closed FIRST, before anything about
    # classification can raise (M30 defect 1): Stage E logged "dispatch done"
    # and its record said `running` because the classify error was raised
    # before this was written. A Stage E that finished its own work is
    # `complete` even though classification failed behind it; what it was
    # never given is recorded in its detail.
    dispatch_timings_path = scores_path.parent / "dispatch_timings.json"
    dispatch_detail: dict[str, Any] = {}
    stageE_counts: dict[str, int] = {}
    if dispatch_timings_path.is_file():
        try:
            written = json.loads(dispatch_timings_path.read_text())
            dispatch_detail["timing_by_technology"] = written.get("summary", {})
            raw_counts = written.get("counts") or {}
            dispatch_detail["outcomes"] = raw_counts.get("outcomes", {})
            dispatch_detail["batches"] = raw_counts.get("batches")
            # M26: rows, carriers, findings and cells are four different
            # units; item/completed/skipped/failure above are rows.
            units_e = {
                k: raw_counts[k] for k in
                ("row_count", "carrier_count", "finding_count", "cell_count")
                if k in raw_counts
            }
            if units_e:
                dispatch_detail["units"] = units_e
            stageE_counts = {
                k: int(raw_counts[k]) for k in
                ("item_count", "completed_count", "skipped_count", "failure_count")
                if k in raw_counts
            }
        except json.JSONDecodeError:
            logger.warning("survey: %s is not valid JSON; omitting from stage-status detail",
                            dispatch_timings_path)
    if len(stageE_counts) != 4:
        stageE_counts = {
            "item_count": 0, "completed_count": 1 if rc == 0 else 0,
            "skipped_count": 0, "failure_count": 0 if rc == 0 else 1,
        }
    if classify_error is not None:
        dispatch_detail["upstream_classify_failed"] = True
        dispatch_detail["input_incomplete"] = (
            "the classify stage failed; Stage E dispatched only the blocks it was given"
        )
    _check_stage_counts("Stage E", {**stageE_counts, **dispatch_detail.get("units", {})})
    write_stage_status(stageE_status_path, finish_stage_status(
        status, t0, ok=rc == 0, detail=dispatch_detail, **stageE_counts,
    ))
    stage_timings["stageE_dispatch"] = read_stage_status(stageE_status_path).to_dict()

    if classify_thread is not None:
        if classify_error is not None:
            # Name the real failing stage and error in the run record before
            # raising (M30 defect 3), and record what classification actually
            # did (defects 2 and 5): rows scored, blocks classified, blocks
            # never classified -- the latter as coverage loss.
            _note_failure(_STAGE_CLASSIFY, repr(classify_error))
            _close_classify_failed(
                stageC2_status_path, classify_dir,
                reason="a classify worker raised", error=repr(classify_error),
                exit_handler=False,
            )
            logger.error("survey: Stage C classification failed: %s", classify_error)
            raise classify_error
        # Written now rather than before Stage E, because with pipelining
        # classification is still running when Stage E starts and its real
        # wall clock is only known here. `t0_c2` was taken when capture and
        # classify began together, so the recorded figure still covers the
        # whole of classify's elapsed time, overlap included.
        classify_manifest_fp = (
            fingerprint_file(classify_manifest) if classify_manifest.is_file()
            else "no-manifest"
        )
        stageC2_fingerprint = fingerprint_inputs(
            "stageC_classify", args.technologies, classify_manifest_fp,
        )
        n_rows = classify_outcome.get("n_rows", 0)
        units_c2 = _classify_units(scores_path, n_rows)
        assert status_c2_running is not None  # set whenever classify_thread is
        status_c2 = dataclasses.replace(
            status_c2_running, input_fingerprint=stageC2_fingerprint
        )
        write_stage_status(stageC2_status_path, finish_stage_status(
            status_c2, t0_c2, item_count=n_rows, completed_count=n_rows, ok=True,
            detail={
                "total_classify_cost_s": classify_outcome.get("cost"),
                "blocks_published_to_stage_e": block_feed.published_blocks,
                "overlapped_with": ["stageC_capture", "stageE_dispatch"],
                "units": units_c2,
            },
        ))
        stage_timings["stageC_classify"] = read_stage_status(stageC2_status_path).to_dict()
        logger.info(
            "survey: Stage C classify (overlapped with capture and Stage E) "
            "-- %d candidate rows over %d block(s)",
            n_rows, block_feed.published_blocks,
        )
    if rc != 0:
        logger.error("survey: Stage E dispatch failed (exit %d)", rc)
        _note_failure("stageE_dispatch", f"Stage E dispatch exited with code {rc}")
        return rc

    logger.info("survey %s complete: results in %s (sqlite: %s)",
                args.sweep_id, output_dir, args.sqlite_output)
    final_loss = load_coverage_loss(classify_dir)
    if final_loss:
        logger.warning(
            "survey %s: exit 0, but coverage is INCOMPLETE -- %d Stage C span(s) lost: %s",
            args.sweep_id, len(final_loss), "; ".join(span_label(e) for e in final_loss),
        )
    _purge_classification_iq(classify_dir, keep=args.keep_iq)

    # Task 8: a logged summary of each stage's timing/item counts. No RF/DSP
    # meaning attached -- purely orchestration bookkeeping, pulled straight
    # from the stage_status records just written.
    stage_order = ("stage0", "stageA", _STAGE_CAPTURE, _STAGE_CLASSIFY, "stageE_dispatch")
    stage_timings = {
        **{k: stage_timings[k] for k in stage_order if k in stage_timings},
        **{k: v for k, v in stage_timings.items() if k not in stage_order},
    }
    logger.info("survey %s stage timings:", args.sweep_id)
    for name, s in stage_timings.items():
        logger.info(
            "  %-16s status=%-8s wall_clock_s=%s completed=%d skipped=%d failure=%d",
            name, s["status"],
            f"{s['wall_clock_s']:.1f}" if s["wall_clock_s"] is not None else "?",
            s["completed_count"], s["skipped_count"], s["failure_count"],
        )

    report_args = argparse.Namespace(
        sqlite_output=args.sqlite_output,
        operators=DEFAULT_OPERATORS_PATH,
        sweep_id=args.sweep_id,
        psd_summary=psd_dir / "summary.json",
        output=None,
    )
    operators = load_operators(report_args.operators)
    coverage = _build_coverage_stats(report_args)
    conn = open_store(args.sqlite_output)
    try:
        report_text = render_report(conn, operators, sweep_id=args.sweep_id, coverage=coverage)
    finally:
        conn.close()
    # Task 4 item 2: the stage timings now reach the persisted artifact, not
    # just the log stream.
    report_text = report_text + render_stage_timings(stage_timings)
    report_text = report_text + render_audit_rows(scores_path)
    (output_dir / "report.txt").write_text(report_text)
    print(report_text, end="")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "timeout_scale", None) is not None:
        # Exported before any worker spawns so the whole process tree inherits it.
        timeouts.set_scale_for_process_tree(args.timeout_scale)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
    )

    dispatch = {
        "lte": _run_lte,
        "gsm": _run_gsm,
        "wcdma": _run_wcdma,
        "nr": _run_nr,
        "purge": _run_purge,
        "import": _run_import,
        "import-sigmf": _run_import_sigmf,
        "report": _run_report,
        "survey": _run_survey,
    }
    handler = dispatch.get(args.command)
    if handler is None:
        parser.error(f"unknown command: {args.command}")
        return 2
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
