# SPDX-License-Identifier: AGPL-3.0-or-later
"""ssb_file_test subprocess wrapper -- runs the decode and hands back a text
blob, one blob per analysis window.

docs/ARCHITECTURE.md §5 / D5: only this module touches a subprocess or a
built srsRAN; cellscan/decoders/nr/parsers.py never does.

The tool is `ssb_file_test`, the srsRAN_4G test harness over
`srsran_ssb_csi_search()` / `srsran_ssb_search()` /
`srsran_pbch_msg_nr_mib_unpack()`, selected by the Stage C spike
(docs/NR_DECODER.md §4.3, Gate C verdict WRAPPER). It is built from the
pinned submodule commit 6bcbd9e5; it is a *test* binary rather than an
installed one, so `default_ssb_file_test_binary()` asserts its presence
explicitly instead of letting a decode discover it missing (§4.9).

- **rc=0 does not mean a cell was found.** The verdict lives on the `search` line (§4.7: "a cell is crc=OK
  on the `search` line, nothing else is"), never in the exit status. A
  non-zero exit means a *tooling* failure -- unreadable file, bad arguments,
  a failed malloc -- and raises here, with the one documented exception of a
  crc=OK PBCH message that is not a MIB (see run_ssb_file_test()).
- **Diagnostics go to stdout, not stderr**, and only under `-v`
  (`INFO()` in lib/include/srsran/phy/utils/debug.h fprintf()s to stdout).
  docs/NR_DECODER.md §4.9 recorded stderr; that was wrong, and §5.1 records
  the correction. Both streams are captured and concatenated anyway so a
  future srsRAN logging change cannot silently blank the parser's input.
- Windowing limits memory use for large inputs.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from cellscan.model.nr_constants import SSB_DEFAULT_PERIODICITY_MS, SSB_HALF_FRAME_MS
from cellscan.runtime_paths import runtime_root

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.decoders.nr.ssb_file_test_runner")

# ms -> s, for the window-length derivation below. Named rather than a bare
# 1000.0 per CLAUDE.md §6.
_MS_PER_S = 1000.0

# docs/NR_DECODER.md §4.9. A *test* binary from the pinned submodule, not an
# installed one -- there is no PATH lookup to fall back on, unlike srsue and
# grgsm_decode.
_REPO_ROOT = runtime_root()
SSB_FILE_TEST_BINARY_ENV = "CELLSCAN_NR_SSB_FILE_TEST_BIN"
SSB_FILE_TEST_RELATIVE_PATH = Path(
    "external/srsRAN_4G/build/lib/src/phy/sync/test/ssb_file_test"
)

# The OTA capture tool writes SigMF `cf32_le`, and srsran_filesource_init() is opened
# with SRSRAN_COMPLEX_FLOAT_BIN -- the same interleaved float32 pairs, so a
# window is a byte-range copy with no conversion (docs/NR_DECODER.md §4.3).
BYTES_PER_CF32_SAMPLE = 8
DEFAULT_WINDOW_DURATION_S = (SSB_DEFAULT_PERIODICITY_MS + SSB_HALF_FRAME_MS) / _MS_PER_S

# Bounded generously above the 0.8 s (1 s window) / 4.0 s (5 s buffer)
# measurements above -- a safety net against a hang, not a tuned figure.
DEFAULT_TIMEOUT_S = 120.0

# The runner's stop condition, kept as a marker substring rather than a call
# into parsers.py so that D5's one-way dependency holds (runner -> text,
# parsers -> record; never the reverse). The two spaces are real: srsRAN's
# srsran_pbch_msg_info() format string ends in a trailing space and
# ssb_file_test.c's own format adds " crc=%s".
CRC_OK_MARKER = " crc=OK"

# The point past which the tool has already said something worth keeping. A
# non-zero exit *before* this line is a tooling failure; a non-zero exit
# *after* it is a decode outcome the parser can represent honestly -- see
# run_ssb_file_test().
SEARCH_LINE_MARKER = "search - t_offset="

_SUPPORTED_SSB_SCS_KHZ = (15, 30)  # ssb_file_test.c parse_args(): -s takes 15 or 30
_SUPPORTED_DUPLEX = ("fdd", "tdd")  # ssb_file_test.c parse_args(): -d


class SsbFileTestError(RuntimeError):
    """ssb_file_test exited non-zero, timed out, or was not built.

    `output` carries whatever the tool managed to print before failing, so a
    caller is never forced to choose between handling the error and seeing the
    evidence.
    """

    def __init__(self, message: str, *, output: str = "") -> None:
        super().__init__(message)
        self.output = output


def default_ssb_file_test_binary() -> Path:
    """The pinned submodule's built `ssb_file_test`.

    docs/NR_DECODER.md §4.9: `scripts/build_srsran.sh` builds this today only
    because `make` builds everything, and nothing guarantees that -- so this
    is an explicit assertion with a repair instruction, not a silent absence.
    """
    binary = Path(os.environ.get(SSB_FILE_TEST_BINARY_ENV, _REPO_ROOT / SSB_FILE_TEST_RELATIVE_PATH))
    if not binary.is_file():
        raise FileNotFoundError(
            f"{SSB_FILE_TEST_RELATIVE_PATH} not found -- run scripts/build_srsran.sh "
            "to build the pinned srsRAN_4G submodule (docs/NR_DECODER.md §4.9)"
        )
    return binary


@dataclass(frozen=True)
class SsbFileTestWindow:
    """One `ssb_file_test` invocation over one slice of one capture."""

    index: int
    start_sample: int
    nof_samples: int
    text: str
    evidence: Mapping[str, Any] | None = field(default=None, compare=False)
    """M32 (D77): the native tool's own full-precision CSI-search fields for
    this window (`csi_pci`, `csi_snr_dB`, `csi_nof_re`), carried only by the
    native path and read only by `reduced_search`. `None` on the stock path.
    Never part of equality, so existing comparisons are unchanged."""


def _build_command(
    binary: Path,
    data_path: Path,
    *,
    sample_rate_hz: float,
    centre_freq_hz: float,
    ssb_freq_hz: float,
    nof_samples: int,
    ssb_scs_khz: int,
    duplex: str,
) -> list[str]:
    if ssb_scs_khz not in _SUPPORTED_SSB_SCS_KHZ:
        raise ValueError(
            f"ssb_scs_khz must be one of {_SUPPORTED_SSB_SCS_KHZ}, got {ssb_scs_khz}"
        )
    if duplex not in _SUPPORTED_DUPLEX:
        raise ValueError(f"duplex must be one of {_SUPPORTED_DUPLEX}, got {duplex!r}")
    if nof_samples <= 0:
        raise ValueError(f"nof_samples must be positive, got {nof_samples}")

    # Argument set verbatim from docs/NR_DECODER.md §4.9. `-v` is load-bearing:
    # INFO() is gated on the verbose level, so without it the tool prints
    # nothing at all and every decode looks like a no-cell result.
    return [
        str(binary),
        "-i", str(data_path.resolve()),
        "-v",
        "-r", repr(float(sample_rate_hz)),
        "-f", repr(float(centre_freq_hz)),
        "-F", repr(float(ssb_freq_hz)),
        "-n", str(int(nof_samples)),
        "-s", str(int(ssb_scs_khz)),
        "-d", duplex,
    ]


def run_ssb_file_test(
    data_path: Path,
    *,
    sample_rate_hz: float,
    centre_freq_hz: float,
    ssb_freq_hz: float,
    nof_samples: int,
    ssb_scs_khz: int = 30,
    duplex: str = "tdd",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: Path | None = None,
) -> str:
    """Run `ssb_file_test` once over `nof_samples` samples of `data_path`.

    Returns the combined stdout+stderr text -- the entire artifact this
    function hands to cellscan/decoders/nr/parsers.py. A crc=KO result is a
    normal return, not an error: the exit status is 0 either way (module
    docstring). SsbFileTestError is raised only for a genuine tooling failure.

    `centre_freq_hz` is the capture's baseband centre and `ssb_freq_hz` the
    SS_REF of the SSB to try; the tool mixes the offset itself, so a tile
    capture with the SSB several MHz off centre is its native input. Both
    have to be supplied by the caller because the tool has no search of its
    own over frequency -- docs/NR_DECODER.md §4.9 decision (b): Stage A/B's
    detector runs first and this consumes its GSCN.
    """
    binary_path = binary or default_ssb_file_test_binary()
    command = _build_command(
        binary_path,
        data_path,
        sample_rate_hz=sample_rate_hz,
        centre_freq_hz=centre_freq_hz,
        ssb_freq_hz=ssb_freq_hz,
        nof_samples=nof_samples,
        ssb_scs_khz=ssb_scs_khz,
        duplex=duplex,
    )
    logger.debug("running: %s", " ".join(command))

    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=scaled(timeout_s),
        )
    except subprocess.TimeoutExpired as exc:
        raise SsbFileTestError(
            f"ssb_file_test did not finish within {timeout_s:.0f}s: {data_path}"
        ) from exc

    output = proc.stdout + proc.stderr

    if proc.returncode != 0:
        if SEARCH_LINE_MARKER in output:
            # The cell-found-but-no-MIB case. `ssb_file_test` prints the
            # `search` line, then exits non-zero from
            # srsran_pbch_msg_nr_mib_unpack() when the PBCH payload's first bit
            # is not 0, i.e. the message is not a MIB. Raising here would throw
            # away a crc=OK detection, so the text is returned and the parser
            # reports the cell with `mib=None` -- CLAUDE.md rule 8, fail loudly
            # rather than either guessing a MIB or losing the cell.
            logger.warning(
                "ssb_file_test exited %d after printing a search line on %s -- "
                "the PBCH payload is not a MIB; reporting the search result "
                "with a null MIB",
                proc.returncode, data_path,
            )
            return output
        # Anything earlier is a genuine tooling failure: unreadable file, bad
        # arguments, or a failed malloc of an over-large -n.
        raise SsbFileTestError(
            f"ssb_file_test exited {proc.returncode} on {data_path}: {output.strip()}",
            output=output,
        )

    return output


def _slice_windows(
    data_path: Path, *, window_samples: int, total_samples: int
) -> list[tuple[int, int]]:
    """(start_sample, nof_samples) per whole window; a trailing partial window
    is dropped rather than run short, since a truncated buffer changes which
    single SSB occasion the argmax lands on for no benefit."""
    return [
        (start, window_samples)
        for start in range(0, total_samples - window_samples + 1, window_samples)
    ]


def run_ssb_file_test_windowed(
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
) -> list[SsbFileTestWindow]:
    """Slice `data_path` into ~`window_duration_s` windows and run the tool on
    each, stopping at the first window whose output carries CRC_OK_MARKER.

    `total_samples` defaults to the file's own length. The file is cf32_le by
    construction (the OTA capture tool's only datatype), so length/8 is exact; a
    caller that has already read `ota:sample_count` from the `.sigmf-meta`
    should pass it, and a mismatch is logged rather than reconciled silently.

    Returns one SsbFileTestWindow per window actually run, in order. An empty
    list means the capture was shorter than one window.
    """
    binary_path = binary or default_ssb_file_test_binary()

    file_samples = data_path.stat().st_size // BYTES_PER_CF32_SAMPLE
    if total_samples is None:
        total_samples = file_samples
    elif total_samples != file_samples:
        logger.warning(
            "%s: caller says %d samples, file length says %d -- using the caller's",
            data_path, total_samples, file_samples,
        )

    window_samples = int(round(sample_rate_hz * window_duration_s))
    windows = _slice_windows(
        data_path, window_samples=window_samples, total_samples=total_samples
    )
    if not windows:
        logger.warning(
            "%s: %d samples is shorter than one %.1fs window (%d samples); nothing run",
            data_path, total_samples, window_duration_s, window_samples,
        )
        return []

    results: list[SsbFileTestWindow] = []
    with tempfile.TemporaryDirectory(prefix="cellscan-ssb-window-") as tmp:
        slice_path = Path(tmp) / "window.cf32"
        with data_path.open("rb") as source:
            for index, (start_sample, nof_samples) in enumerate(windows):
                source.seek(start_sample * BYTES_PER_CF32_SAMPLE)
                payload = source.read(nof_samples * BYTES_PER_CF32_SAMPLE)
                slice_path.write_bytes(payload)
                text = run_ssb_file_test(
                    slice_path,
                    sample_rate_hz=sample_rate_hz,
                    centre_freq_hz=centre_freq_hz,
                    ssb_freq_hz=ssb_freq_hz,
                    nof_samples=nof_samples,
                    ssb_scs_khz=ssb_scs_khz,
                    duplex=duplex,
                    timeout_s=timeout_s,
                    binary=binary_path,
                )
                results.append(
                    SsbFileTestWindow(
                        index=index,
                        start_sample=start_sample,
                        nof_samples=nof_samples,
                        text=text,
                    )
                )
                if stop_on_first_decode and CRC_OK_MARKER in text:
                    logger.debug(
                        "crc=OK in window %d (sample %d); stopping", index, start_sample
                    )
                    break

    return results
