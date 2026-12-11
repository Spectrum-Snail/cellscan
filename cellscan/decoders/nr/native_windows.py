# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wrapper for `tools/nr_ssb_windows_file`: all windows of one (SCS, duplex)
hypothesis in a single process (docs/ARCHITECTURE.md D73, M29).

This is the opt-in alternative to `run_ssb_file_test_windowed()`. It returns
the *same* `SsbFileTestWindow` objects, each carrying the text the stock
`ssb_file_test -v` would have printed for that window, so
`cellscan/decoders/nr/parsers.py::parse_ssb_file_test` and everything above it
are unchanged. The tool prints that text verbatim in each JSON line's `text`
field; the other fields are the same values at full precision and are used
here only to cross-check the text (a disagreement is a malformed result).

Nothing here substitutes for or fabricates a result. Any problem with the
native tool -- missing binary, non-zero exit, timeout, malformed or
inconsistent output, a per-window srsRAN error -- raises
`NativeWindowsError`, and the caller (`plugin.search_mib`) then runs the stock
path for that hypothesis and records the reason.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

from cellscan.model.nr_constants import SS_BLOCK_PATTERN_LETTER, SS_BLOCK_PATTERN_SEARCHABLE
from cellscan.runtime_paths import runtime_root
from cellscan.decoders.nr.ssb_file_test_runner import (
    BYTES_PER_CF32_SAMPLE,
    CRC_OK_MARKER,
    DEFAULT_TIMEOUT_S,
    DEFAULT_WINDOW_DURATION_S,
    SsbFileTestWindow,
    _SUPPORTED_DUPLEX,
    _SUPPORTED_SSB_SCS_KHZ,
    _slice_windows,
)

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.decoders.nr.native_windows")

_REPO_ROOT = runtime_root()
NATIVE_BINARY_RELATIVE_PATH = Path("build/nr_ssb_windows_file/nr_ssb_windows_file")
NATIVE_BINARY_ENV = "CELLSCAN_NR_WINDOWS_BIN"

NATIVE_PER_WINDOW_TIMEOUT_S = 10.0

_OK_STATUSES = ("ok", "mib_unpack_failed")

# The native tool's CSI-search fields the reduced-first search reads (M32, D77).
EVIDENCE_FIELDS = ("csi_pci", "csi_snr_dB", "csi_nof_re")


def native_window_count(
    data_path: Path, *, sample_rate_hz: float, window_duration_s: float = DEFAULT_WINDOW_DURATION_S,
) -> int:
    """How many whole windows `run_native_windowed` would slice `data_path`
    into -- the stock module's own geometry (`_slice_windows`)."""
    total = data_path.stat().st_size // BYTES_PER_CF32_SAMPLE
    window_samples = int(round(sample_rate_hz * window_duration_s))
    return len(_slice_windows(data_path, window_samples=window_samples, total_samples=total))


class NativeWindowsError(RuntimeError):
    """The native multi-window tool could not give a trustworthy answer for a
    hypothesis. The caller falls back to the stock path; nothing is guessed."""


def default_native_binary() -> Path:
    """Built by `scripts/build_nr_ssb_windows_file.sh`; absence is an error the
    caller turns into a recorded fallback."""
    binary = Path(os.environ.get(NATIVE_BINARY_ENV, _REPO_ROOT / NATIVE_BINARY_RELATIVE_PATH))
    if not binary.is_file():
        raise NativeWindowsError(
            f"{NATIVE_BINARY_RELATIVE_PATH} not found -- run "
            "scripts/build_nr_ssb_windows_file.sh"
        )
    return binary


def parse_native_output(stdout: str) -> list[dict]:
    """JSON lines -> records, validated. Pure; raises NativeWindowsError."""
    records: list[dict] = []
    for lineno, line in enumerate(stdout.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NativeWindowsError(f"output line {lineno} is not JSON: {exc}") from exc
        if not isinstance(rec, dict):
            raise NativeWindowsError(f"output line {lineno} is not an object")
        records.append(rec)
    return records


def _validate_record(rec: dict, expected_index: int, expected_start: int, expected_n: int) -> str:
    if rec.get("status") == "error":
        raise NativeWindowsError(
            f"native tool reported a search error at window {rec.get('window')}: {rec.get('error')}"
        )
    if rec.get("status") not in _OK_STATUSES:
        raise NativeWindowsError(f"unexpected status {rec.get('status')!r} in window record")
    text = rec.get("text")
    if not isinstance(text, str) or not text:
        raise NativeWindowsError(f"window {expected_index}: record carries no text")
    if (rec.get("window"), rec.get("start_sample"), rec.get("nof_samples")) != (
        expected_index, expected_start, expected_n,
    ):
        raise NativeWindowsError(
            f"window record {rec.get('window')}/{rec.get('start_sample')}/{rec.get('nof_samples')} "
            f"does not match the expected {expected_index}/{expected_start}/{expected_n}"
        )
    crc = rec.get("crc")
    if not isinstance(crc, bool) or crc != (CRC_OK_MARKER in text):
        raise NativeWindowsError(f"window {expected_index}: crc field disagrees with the printed text")
    return text


def run_native_windowed(
    data_path: Path,
    *,
    sample_rate_hz: float,
    centre_freq_hz: float,
    ssb_freq_hz: float,
    total_samples: int | None = None,
    window_duration_s: float = DEFAULT_WINDOW_DURATION_S,
    ssb_scs_khz: int = 30,
    duplex: str = "tdd",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: Path | None = None,
    stop_on_first_decode: bool = True,
    window_offset: int = 0,
    window_limit: int | None = None,
    ss_block_pattern: str | None = None,
) -> list[SsbFileTestWindow]:
    """Same contract as `run_ssb_file_test_windowed`, one process per call.

    Window geometry is taken from the stock module's own `_slice_windows`, so
    the two paths cannot disagree about which samples a window holds.

    `window_offset` / `window_limit` (M32, D77; defaults run every window, as
    before) select windows `[offset, offset + limit)` of that same geometry --
    the tool's own `-o` / `-c` -- so "the first W0, then the rest" is two runs
    of the one binary over the same file. Returned `SsbFileTestWindow.index`
    values stay absolute (the window's position in the whole capture).

    `ss_block_pattern` (D81; default None = the tool's own default, Case C,
    no `-p` on the command line) is the band row's TS 38.104 Table 5.4.3.3-1
    pattern string ("Case A" / "Case C"); it is passed as `-p A|C`, which
    sets srsRAN's own `srsran_ssb_cfg_t.pattern`.
    """
    if ssb_scs_khz not in _SUPPORTED_SSB_SCS_KHZ:
        raise ValueError(f"ssb_scs_khz must be one of {_SUPPORTED_SSB_SCS_KHZ}, got {ssb_scs_khz}")
    if duplex not in _SUPPORTED_DUPLEX:
        raise ValueError(f"duplex must be one of {_SUPPORTED_DUPLEX}, got {duplex!r}")
    if ss_block_pattern is not None and ss_block_pattern not in SS_BLOCK_PATTERN_LETTER:
        raise ValueError(
            f"ss_block_pattern must be one of {SS_BLOCK_PATTERN_SEARCHABLE} or None, got {ss_block_pattern!r}"
        )

    binary_path = binary or default_native_binary()
    if not binary_path.is_file():
        raise NativeWindowsError(f"{binary_path} not found")

    file_samples = data_path.stat().st_size // BYTES_PER_CF32_SAMPLE
    if total_samples is None:
        total_samples = file_samples
    elif total_samples != file_samples:
        logger.warning(
            "%s: caller says %d samples, file length says %d -- using the caller's",
            data_path, total_samples, file_samples,
        )

    window_samples = int(round(sample_rate_hz * window_duration_s))
    windows = _slice_windows(data_path, window_samples=window_samples, total_samples=total_samples)
    if not windows:
        logger.warning(
            "%s: %d samples is shorter than one %.1fs window (%d samples); nothing run",
            data_path, total_samples, window_duration_s, window_samples,
        )
        return []
    if window_offset < 0 or (window_limit is not None and window_limit <= 0):
        raise ValueError("window_offset must be >= 0 and window_limit positive")
    windows = (
        windows[window_offset:] if window_limit is None
        else windows[window_offset:window_offset + window_limit]
    )
    if not windows:
        return []

    command = [
        str(binary_path),
        "-i", str(data_path.resolve()),
        "-r", repr(float(sample_rate_hz)),
        "-f", repr(float(centre_freq_hz)),
        "-F", repr(float(ssb_freq_hz)),
        "-n", str(window_samples),
        "-c", str(len(windows)),
        "-o", str(windows[0][0]),
        "-t", str(window_samples),
        "-s", str(int(ssb_scs_khz)),
        "-d", duplex,
    ]
    if ss_block_pattern is not None:
        command += ["-p", SS_BLOCK_PATTERN_LETTER[ss_block_pattern]]
    if stop_on_first_decode:
        command.append("-S")
    logger.debug("running: %s", " ".join(command))

    try:
        proc = subprocess.run(
            command, capture_output=True, text=True,
            timeout=scaled(timeout_s + NATIVE_PER_WINDOW_TIMEOUT_S * len(windows)),
        )
    except subprocess.TimeoutExpired as exc:
        raise NativeWindowsError(f"native tool timed out on {data_path}") from exc
    except OSError as exc:
        raise NativeWindowsError(f"native tool could not be started: {exc}") from exc

    if proc.returncode != 0:
        raise NativeWindowsError(
            f"native tool exited {proc.returncode} on {data_path}: {proc.stderr.strip()[:300]}"
        )

    records = parse_native_output(proc.stdout)
    results: list[SsbFileTestWindow] = []
    for index, rec in enumerate(records):
        if index >= len(windows):
            raise NativeWindowsError(f"{len(records)} records for {len(windows)} windows")
        start, n = windows[index]
        text = _validate_record(rec, index, start, n)
        if rec["status"] == "mib_unpack_failed":
            # Same representation as the stock runner's cell-found-but-no-MIB case.
            logger.warning(
                "native tool: window %d on %s printed a search line but the PBCH payload "
                "is not a MIB; reporting the search result with a null MIB", index, data_path,
            )
        results.append(SsbFileTestWindow(
            index=window_offset + index, start_sample=start, nof_samples=n, text=text,
            evidence={k: rec[k] for k in EVIDENCE_FIELDS if k in rec},
        ))
        if stop_on_first_decode and CRC_OK_MARKER in text:
            break

    stopped_on_crc = bool(results) and CRC_OK_MARKER in results[-1].text and stop_on_first_decode
    if len(results) != len(windows) and not stopped_on_crc:
        raise NativeWindowsError(
            f"native tool returned {len(results)} of {len(windows)} windows without a CRC-OK stop"
        )
    if len(records) != len(results):
        raise NativeWindowsError("native tool produced records past the first CRC-OK window")
    return results
