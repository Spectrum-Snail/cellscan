# SPDX-License-Identifier: AGPL-3.0-or-later
"""grgsm_decode subprocess wrapper -- runs the decode and hands back a text
blob.

docs/ARCHITECTURE.md §5 / D5: only this module touches a subprocess; parsers
never do. CLAUDE.md §2's amended GNU Radio rule: gr-gsm is an external tool
invoked behind the same subprocess boundary as srsRAN, and nothing under
cellscan/ imports gnuradio or gsm bindings directly -- this module shells
out to the `grgsm_decode` executable and never `import gnuradio`.

Unlike cellscan/decoders/lte/srsue_runner.py's D18, `grgsm_decode` against a
file source (blocks.file_source(..., repeat=False)) reaches EOF and exits
on its own -- confirmed in the M10 spike (exit 0, sub-second, no repeating
error). No stream-until-marker/kill loop is needed; a plain bounded
subprocess.run() is the whole wrapper. A non-zero exit (e.g. a missing or
unreadable capture file) is a real failure here, unlike srsue's meaningless
exit code -- it raises rather than being silently ignored.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from cellscan.timeouts import scaled

logger = logging.getLogger("cellscan.decoders.gsm.grgsm_runner")

DEFAULT_TIMEOUT_S = 120.0

# docs/ROADMAP.md M10: capture at 1.92 MS/s (1/32, already proven for LTE
# cell search) and let grgsm_decode's internal resampler handle GSM's
# 270.833 kHz symbol rate -- confirmed working in the M10 spike rather than
# assumed.
_CHAN_MODE_BCCH = "BCCH"


class GrgsmDecodeError(RuntimeError):
    """grgsm_decode exited non-zero or was not found on PATH."""


class GrgsmOutput(str):
    """`grgsm_decode`'s stdout, as a plain `str` that also remembers the rest
    of the run (M27).

    It *is* the stdout text -- it compares, slices and parses exactly like the
    `str` `run_grgsm_decode` has always returned, so every existing caller
    and test is unaffected -- but it additionally carries `stderr` and
    `returncode` so a caller that wants the stderr as a retained artifact
    (`write_run_artifacts`) can have it without a second subprocess or a
    changed return type.
    """

    stderr: str
    returncode: int

    def __new__(cls, stdout: str, stderr: str = "", returncode: int = 0) -> "GrgsmOutput":
        obj = super().__new__(cls, stdout)
        obj.stderr = stderr
        obj.returncode = returncode
        return obj


# M27: one retained text file per stream per decode run. The cap bounds the
# artifact: the largest observed stdout over 135 corpus runs of 10 s captures
# was a few KB, and stderr was empty in all of them, so this is a safety net
# against a pathological run, not an expected size.
ARTIFACT_MAX_BYTES = 64 * 1024
STDOUT_ARTIFACT_SUFFIX = ".grgsm_decode.stdout.txt"
STDERR_ARTIFACT_SUFFIX = ".grgsm_decode.stderr.txt"


def _write_capped(path: Path, text: str) -> dict[str, object]:
    raw = text.encode("utf-8", errors="replace")
    truncated = len(raw) > ARTIFACT_MAX_BYTES
    path.write_bytes(raw[:ARTIFACT_MAX_BYTES])
    return {"path": str(path), "bytes": len(raw), "truncated": truncated}


def write_run_artifacts(output: "GrgsmOutput", directory: Path, stem: str) -> dict[str, object]:
    """Retain one run's stdout and stderr as `<stem>.grgsm_decode.{stdout,stderr}.txt`
    under `directory`, each capped at `ARTIFACT_MAX_BYTES`.

    An empty stderr is still written (a zero-byte file is evidence that it
    was empty, CLAUDE.md rule 8). Never raises: a failure to write is
    returned as `{"error": ...}` so a diagnostic can never cost a decode.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return {
            "stdout": _write_capped(directory / f"{stem}{STDOUT_ARTIFACT_SUFFIX}", str(output)),
            "stderr": _write_capped(directory / f"{stem}{STDERR_ARTIFACT_SUFFIX}", output.stderr),
        }
    except OSError as exc:
        logger.warning("could not retain grgsm_decode output for %s: %s", stem, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}


def default_grgsm_decode_binary() -> str:
    resolved = shutil.which("grgsm_decode")
    if resolved is None:
        raise FileNotFoundError(
            "grgsm_decode not found on PATH -- install gr-gsm per the M10 spike notes "
            "in docs/GSM_DECODER.md"
        )
    return resolved


def run_grgsm_decode(
    data_path: Path,
    centre_freq_hz: float,
    sample_rate_hz: float,
    *,
    timeslot: int = 0,
    chan_mode: str = _CHAN_MODE_BCCH,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: str | None = None,
) -> GrgsmOutput:
    """Run grgsm_decode against one `.sigmf-data` file and return its stdout
    (a `GrgsmOutput`: the stdout `str`, plus `.stderr` and `.returncode`).

    `data_path` must be `cf32_le` -- the same datatype SigMF captures write
    and grgsm_decode's `--cfile` option reads, with no conversion step.
    Raises GrgsmDecodeError on a non-zero exit or a timeout; the caller
    decides what a decode failure means for the CellReport (e.g. no cell
    found vs. a genuine tooling problem), so stderr is included in the
    exception rather than swallowed.
    """
    binary_path = binary or default_grgsm_decode_binary()
    command = [
        binary_path,
        "--cfile", str(data_path.resolve()),
        "--fc", repr(float(centre_freq_hz)),
        "--samp-rate", repr(float(sample_rate_hz)),
        "--mode", chan_mode,
        "--timeslot", str(timeslot),
        "--verbose",
    ]
    logger.debug("running: %s", " ".join(command))

    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=scaled(timeout_s),
        )
    except subprocess.TimeoutExpired as exc:
        raise GrgsmDecodeError(
            f"grgsm_decode did not finish within {timeout_s:.0f}s: {data_path}"
        ) from exc

    if proc.returncode != 0:
        raise GrgsmDecodeError(
            f"grgsm_decode exited {proc.returncode} on {data_path}: {proc.stderr.strip()}"
        )

    logger.debug("grgsm_decode produced %d line(s) of output", proc.stdout.count("\n"))
    return GrgsmOutput(proc.stdout, proc.stderr, proc.returncode)
