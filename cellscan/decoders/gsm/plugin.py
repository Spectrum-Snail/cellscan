# SPDX-License-Identifier: AGPL-3.0-or-later
"""GSM decoder plugin -- grgsm_decode driver + parser, wired to the
DecoderPlugin protocol.

docs/ARCHITECTURE.md §5, docs/PLUGIN_CONTRACT.md, docs/ROADMAP.md M10. This
plugin is the first one after LTE, so it is also the first real exercise of
the plugin contract's claim that "no change to Layer 1, Layer 4, the sinks,
or this schema should be required" for a new RAT -- confirmed true here:
this file, cellscan/decoders/gsm/{grgsm_runner,parsers}.py, and the
registry/CLI wiring in cellscan/decoders/gsm/__init__.py and cellscan/cli.py
are the only things this milestone touches.

Sample rate: 1.92 MS/s (`1 / 32`), the same raw-mode decimation already
proven for LTE cell search. GSM's 270.833 kHz symbol rate has no integer
relationship to the receiver's 61.44 MHz clock, but grgsm_decode's `gsm_input`
block resamples internally from an arbitrary input rate -- confirmed in the
M10 spike (docs/GSM_DECODER.md), not assumed.
"""

from __future__ import annotations

import logging

from cellscan.capture.base import CaptureResult
from cellscan.capture.sigmf import read_capture_datetime_utc, read_rssi_dbm
from pathlib import Path

from cellscan.decoders.gsm.grgsm_runner import GrgsmOutput, run_grgsm_decode, write_run_artifacts
from cellscan.decoders.gsm.parsers import build_cell_report, parse_output_counters
from cellscan.evidence_corpus import evidence_corpus_root
from cellscan.model.cell_report import CellReport

logger = logging.getLogger("cellscan.decoders.gsm.plugin")

# docs/GSM_DECODER.md: the M10 spike's `gr-gsm` build, installed system-wide
# rather than vendored under external/ (CLAUDE.md §2's amended GNU Radio
# rule -- an external tool behind the subprocess boundary, not a dependency
# cellscan/ links against). Update if the installed package version changes.
_DECODER_VERSION = "gr-gsm@20250224-1"

# docs/ROADMAP.md M10: the receiver's proven 1/32 raw-mode decimation.
_CAPTURE_SAMPLE_RATE_HZ = 1_920_000.0

# `cellscan gsm`'s own `--duration` default. Canonical here since M15 Stage E
# (docs/ARCHITECTURE.md D24) -- `cellscan.cli` imports it rather than
# carrying its own literal, so a targeted re-capture through the registry
# gets the identical figure the single-frequency CLI always has.
#
#

DEFAULT_DWELL_S = 10.0


CORPUS_SKIP_REASON = (
    "capture is inside the evidence corpus (read-only, hashed); "
    "pass GsmPlugin(artifact_dir=...) to retain grgsm_decode output elsewhere"
)


def _inside_evidence_corpus(data_path: Path) -> bool:
    """True if `data_path` resolves under `evidence_corpus_root()`."""
    try:
        data_path.resolve().relative_to(evidence_corpus_root().resolve())
    except ValueError:
        return False
    return True


class GsmPlugin:
    technology = "gsm"

    def __init__(self, artifact_dir: Path | None = None) -> None:
        self._artifact_dir = artifact_dir

    def required_sample_rate(self, bandwidth_hz: float) -> float:
        """GSM has one channel bandwidth (200 kHz, TS 45.005 §2) and no
        operator-supplied bandwidth choice -- `bandwidth_hz` is accepted
        only to satisfy the DecoderPlugin protocol shape shared with LTE
        and is not consulted.
        """
        return _CAPTURE_SAMPLE_RATE_HZ

    def required_dwell_s(self, bandwidth_hz: float) -> float:
        return DEFAULT_DWELL_S

    def decode(self, capture: CaptureResult) -> list[CellReport]:
        timestamp_utc = read_capture_datetime_utc(capture.meta_path)
        source = f"sigmf:{capture.data_path.stem}"
        rssi_dbm = read_rssi_dbm(capture.meta_path)

        text = run_grgsm_decode(
            capture.data_path, capture.actual_centre_hz, capture.actual_rate_hz
        )

        diagnostics = None
        if isinstance(text, GrgsmOutput):
            if self._artifact_dir is None and _inside_evidence_corpus(capture.data_path):
                artifacts = {"skipped": CORPUS_SKIP_REASON}
            else:
                artifacts = write_run_artifacts(
                    text, self._artifact_dir or capture.data_path.parent, capture.data_path.stem
                )
            diagnostics = {
                "returncode": text.returncode,
                "stderr_bytes": len(text.stderr.encode("utf-8", errors="replace")),
                "stderr_lines": len([ln for ln in text.stderr.splitlines() if ln.strip()]),
                "artifacts": artifacts,
                **parse_output_counters(str(text)),
            }

        report = build_cell_report(
            text,
            centre_freq_hz=capture.actual_centre_hz,
            timestamp_utc=timestamp_utc,
            decoder=_DECODER_VERSION,
            source=source,
            rssi_dbm=rssi_dbm,
            diagnostics=diagnostics,
        )
        return [report]
