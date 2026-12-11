# SPDX-License-Identifier: AGPL-3.0-or-later
"""srsue subprocess wrapper -- runs the decode and hands back a text blob.

docs/ARCHITECTURE.md §5 / D5: only this module touches a subprocess or a
built srsRAN; cellscan/decoders/lte/parsers.py never does.

D18: srsue never exits cleanly against a file source -- at EOF it repeats
`Error receiving samples` indefinitely (docs/srsran_usage.md, thousands of
lines observed). The runner therefore streams stdout, stops as soon as every
line in `stop_markers` has been seen (or a hard timeout elapses), and kills
the process itself. Exit code is never consulted.

2026-09-15: the timeout-only fallback meant a capture that reached
`Found Cell:`/`Found PLMN:` but never printed the requested tail marker (e.g.
`"cellIdentity"`, cellscan/decoders/lte/plugin.py's third stop marker) burned
the full budget every time, even though the stream had already told us,
within a few lines, that there was nothing left to read
(`tests/data/srsue_sib1_decoded.log`: `Found Cell:`/`Found PLMN:` at lines
26/29, no `cellIdentity`, then 2988 consecutive `Error receiving samples`
lines to EOF). `eof_markers` lets the reader give up as soon as one of them
has been seen `eof_repeat_count` times, not necessarily on strictly adjacent
lines -- at the debug RRC log level cellscan always runs with, the EOF
message interleaves with a companion `SYNC: Receiving from radio.` line and,
less regularly, RRC `MEAS` lines (`tests/data/srsue_sib1_decoded_debug.log`
lines 2409-2425), so counting only back-to-back lines would rarely fire in
practice. A small repeat count survives a one-off transient without waiting
out the whole timeout for a real EOF.

docs/ROADMAP.md M5 trap, found 2026-08-18: `Found PLMN:` prints *before* the
SIB1 JSON dump that carries `cellIdentity`
(`tests/data/srsue_sib1_decoded_debug.log:297` vs. `:327`), so the original
two-marker stop condition would kill srsue before cellIdentity ever arrives.
`stop_markers` is therefore a caller-supplied tuple, not a hard-coded pair --
cellscan/decoders/lte/plugin.py adds a third marker when it wants cell_id.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Sequence

from cellscan.timeouts import scaled
from cellscan.runtime_paths import runtime_root

logger = logging.getLogger("cellscan.decoders.lte.srsue_runner")

_TEMPLATE_PATH = Path(__file__).with_name("ue.conf.template")

# docs/ARCHITECTURE.md D14: the default reduced symbol size cannot demodulate
# a real eNB past MIB. Always on for cellscan, never left to the config file.
_LTE_SAMPLE_RATES_FLAG = "true"

# docs/ROADMAP.md M5: cell_id needs the SIB1 contents dumped, which needs RRC
# debug level -- and the config's default filename (/tmp/ue.log) is not
# writable in every environment this has been run in (permission denied,
# docs/srsran_usage.md 2026-08-18 addendum), so stdout is forced explicitly
# rather than left to the template.
_LOG_RRC_LEVEL = "debug"
_LOG_FILENAME = "stdout"

# M4's original stop condition -- kept as the default so callers that don't
# need cell_id (and existing tests) see unchanged behaviour.
DEFAULT_STOP_MARKERS: tuple[str, ...] = ("Found Cell:", "Found PLMN:")

# D18, 2026-09-15: the only message srsue prints once its file source is
# exhausted (rf_file_imp.c returns SRSRAN_ERROR_RX_EOF, D13). Never observed
# printed for any other reason across every fixture in tests/data/.
DEFAULT_EOF_MARKERS: tuple[str, ...] = ("Error receiving samples",)

# How many times an EOF marker must be seen (cumulatively, not necessarily on
# adjacent lines -- see the module docstring) before the reader gives up
# early. Small enough to fast-fail well inside DEFAULT_TIMEOUT_S once EOF is
# real, large enough that one spurious line doesn't cut off a decode that was
# about to succeed.
DEFAULT_EOF_REPEAT_COUNT = 3

DEFAULT_TIMEOUT_S = 120.0

# Grace period for SIGTERM before SIGKILL.
_TERMINATE_GRACE_S = 5.0

# `run_srsue_with_reason`'s own report of *why* `_stream_until_decoded`
# stopped reading -- survey speed plan phase 3 retry work, 2026-09-26. A
# caller that needs to react specifically to a stall (docs/SURVEY_SPEED_
# PHASE3_20260926.md: srsue sporadically hangs on futex/hrtimer until the
# timeout, then decodes the same file in ~1.5s on a fresh run) must read
# this, not infer a timeout from elapsed wall-clock time -- a slow but
# genuinely-decoding pass and a stalled one both take a long time.
STOP_REASON_STOP_MARKERS = "stop_markers"
STOP_REASON_EOF = "eof"
STOP_REASON_TIMEOUT = "timeout"
STOP_REASON_CLOSED = "closed"


ENV_SRSUE_BINARY = "CELLSCAN_SRSUE_BINARY"
# The pinned srsRAN_4G build (scripts/build_srsran.sh), used only when no
# `srsue` is on PATH (M35 phase 2, D85). It is version 25.10.0; every parser
# fixture in the project came from the system srsue 23.4.0, so a fallback to
# it is logged at WARNING and its output has been compared with 23.4.0's only
# on the captures recorded in docs/ARCHITECTURE.md D85.
PINNED_SRSUE_RELATIVE = Path("external/srsRAN_4G/build/srsue/src/srsue")
_REPO_ROOT = runtime_root()


def default_srsue_binary() -> str:
    """Resolve the `srsue` binary.

    1. `$CELLSCAN_SRSUE_BINARY`, if set (explicit operator/test override; used
       to run the pinned build offline against the PATH one).
    2. `srsue` on PATH, as a shell would -- every session so far has run the
       system-installed `/usr/local/bin/srsue` (docs/M2_PROCEDURE.md, D12).
    3. The pinned build under `external/srsRAN_4G/build/`, if it exists (new,
       M35 phase 2: a fresh machine has no system srsue).
    """
    override = os.environ.get(ENV_SRSUE_BINARY)
    if override:
        if not Path(override).is_file():
            raise FileNotFoundError(f"{ENV_SRSUE_BINARY}={override!r} is not a file")
        logger.debug("srsue binary from %s: %s", ENV_SRSUE_BINARY, override)
        return override
    resolved = shutil.which("srsue")
    if resolved is not None:
        logger.debug("srsue binary from PATH: %s", resolved)
        return resolved
    pinned = _REPO_ROOT / PINNED_SRSUE_RELATIVE
    if pinned.is_file():
        logger.warning(
            "srsue is not on PATH; using the pinned build %s (srsRAN 25.10.0 -- parser "
            "fixtures come from 23.4.0, see docs/ARCHITECTURE.md D85)", pinned)
        return str(pinned)
    raise FileNotFoundError(
        "srsue not found on PATH or at the pinned build "
        f"{pinned} -- install via srsran_install_configs.sh or "
        "scripts/build_srsran.sh, per docs/M2_PROCEDURE.md §7"
    )


def render_ue_conf(destination_dir: Path, template_path: Path | None = None) -> Path:
    """Copy the cellscan-owned ue.conf template to a fresh temp path.

    docs/ARCHITECTURE.md D17: cellscan owns this file rather than depending
    on a per-user, untracked `~/.config/srsran/ue.conf`, so a decode's
    result does not depend on a file nobody tracks. No substitution is
    needed -- every value that varies per decode (device args, sample-rate
    mode) is passed as a CLI override, not baked into the file.
    """
    template = template_path or _TEMPLATE_PATH
    rendered = destination_dir / "ue.conf"
    rendered.write_text(template.read_text())
    return rendered


def _stream_until_decoded(
    proc: subprocess.Popen[str],
    timeout_s: float,
    stop_markers: Sequence[str],
    eof_markers: Sequence[str] = DEFAULT_EOF_MARKERS,
    eof_repeat_count: int = DEFAULT_EOF_REPEAT_COUNT,
) -> tuple[str, str]:
    """Returns `(text, stop_reason)` -- `stop_reason` is one of the
    `STOP_REASON_*` constants above, and is this function's own account of
    why it stopped, not something a caller should re-derive from timing."""
    q: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            q.put(line)
        q.put(None)  # process closed its stdout

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    lines: list[str] = []
    seen = {marker: False for marker in stop_markers}
    eof_count = 0
    timeout_s = scaled(timeout_s)  # M35 phase 2 (D85): CELLSCAN_TIMEOUT_SCALE
    deadline = time.monotonic() + timeout_s
    stop_reason = STOP_REASON_TIMEOUT

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.debug("srsue timed out after %.0fs without a full decode", timeout_s)
            stop_reason = STOP_REASON_TIMEOUT
            break
        try:
            line = q.get(timeout=remaining)
        except queue.Empty:
            logger.debug("srsue timed out after %.0fs without a full decode", timeout_s)
            stop_reason = STOP_REASON_TIMEOUT
            break
        if line is None:
            logger.debug("srsue closed stdout on its own after %d lines", len(lines))
            stop_reason = STOP_REASON_CLOSED
            break
        lines.append(line)
        for marker in seen:
            if marker in line:
                seen[marker] = True
        if all(seen.values()):
            logger.debug("all stop markers seen after %d lines: %s", len(lines), stop_markers)
            stop_reason = STOP_REASON_STOP_MARKERS
            break
        if eof_markers and any(marker in line for marker in eof_markers):
            eof_count += 1
            if eof_count >= eof_repeat_count:
                logger.debug(
                    "EOF marker seen %d times after %d lines, stopping early "
                    "instead of waiting out the %.0fs timeout",
                    eof_count, len(lines), timeout_s,
                )
                stop_reason = STOP_REASON_EOF
                break

    return "".join(lines), stop_reason


# Flush the CSV to disk every second regardless of metrics_period_secs, so a
# hard SIGKILL (the runner's timeout fallback) still leaves whatever rows
# were written durable -- metrics_csv::stop()'s own flush only fires on the
# clean-shutdown path (SIGTERM caught by srsue's own signal_handler),
# confirmed against srsue/src/main.cc. Key confirmed against
# srsue/src/main.cc's option registration, not guessed.
_METRICS_CSV_FLUSH_PERIOD_S = "1"


def run_srsue(
    data_path: Path,
    base_srate_hz: float,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: str | None = None,
    template_path: Path | None = None,
    stop_markers: Sequence[str] = DEFAULT_STOP_MARKERS,
    eof_markers: Sequence[str] = DEFAULT_EOF_MARKERS,
    eof_repeat_count: int = DEFAULT_EOF_REPEAT_COUNT,
    metrics_csv_path: Path | None = None,
    metrics_period_s: float | None = None,
) -> str:
    """`run_srsue_with_reason()`, keeping this function's original
    text-only contract for every caller that predates the stop-reason
    extension (`tools/lte_candidate_decode.py`, `tools/
    lte_decode_repeatability.py`, `cellscan/survey/lte_localize.py`) --
    none of them need `stop_reason`, and widening this function's return
    type would have broken all three for no benefit to them.
    """
    text, _stop_reason = run_srsue_with_reason(
        data_path, base_srate_hz,
        timeout_s=timeout_s, binary=binary, template_path=template_path,
        stop_markers=stop_markers, eof_markers=eof_markers, eof_repeat_count=eof_repeat_count,
        metrics_csv_path=metrics_csv_path, metrics_period_s=metrics_period_s,
    )
    return text


def run_srsue_with_reason(
    data_path: Path,
    base_srate_hz: float,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    binary: str | None = None,
    template_path: Path | None = None,
    stop_markers: Sequence[str] = DEFAULT_STOP_MARKERS,
    eof_markers: Sequence[str] = DEFAULT_EOF_MARKERS,
    eof_repeat_count: int = DEFAULT_EOF_REPEAT_COUNT,
    metrics_csv_path: Path | None = None,
    metrics_period_s: float | None = None,
) -> tuple[str, str]:
    """Run srsue against one `.sigmf-data` file; return `(text, stop_reason)`.

    `stop_reason` is one of the `STOP_REASON_*` constants above -- this
    module's own, authoritative account of why it stopped reading, for a
    caller (the LTE plugin's clean-retry-after-timeout logic,
    docs/SURVEY_SPEED_PHASE3_20260926.md) that must react specifically to
    `STOP_REASON_TIMEOUT` and must not infer it from elapsed wall-clock
    time, since a slow-but-genuinely-decoding pass and a stalled one both
    take a long time.

    Exit code is ignored (D18) -- against a file source srsue never exits on
    its own until killed, so the exit code carries no information the
    caller needs. The returned text is the entire artifact this function
    hands to cellscan/decoders/lte/parsers.py.

    Stops reading and kills the process once every string in `stop_markers`
    has appeared as a substring of some line, once any string in
    `eof_markers` has appeared `eof_repeat_count` times (real EOF, D18), or
    once `timeout_s` elapses, whichever comes first. Pass `eof_markers=()`
    to disable the EOF fast-fail entirely and fall back to the pure
    stop-marker/timeout behaviour.

    docs/ROADMAP.md M8: when `metrics_csv_path` is given (with
    `metrics_period_s`), srsue's periodic PHY metrics are enabled to that
    path -- deliberately *not* inside this function's own temp directory,
    since that directory is removed before the caller can read it back.
    `metrics_csv_path` must therefore be a path the caller owns and cleans
    up itself. Config keys confirmed against srsue/src/main.cc's
    boost::program_options registration:
    `general.metrics_csv_enable`, `general.metrics_period_secs`,
    `general.metrics_csv_filename`, `general.metrics_csv_flush_period_sec`.
    """
    binary_path = binary or default_srsue_binary()

    with tempfile.TemporaryDirectory(prefix="cellscan-srsue-") as tmp:
        conf_path = render_ue_conf(Path(tmp), template_path)
        device_args = f"rx_file={data_path.resolve()},base_srate={int(round(base_srate_hz))}"
        command = [
            binary_path,
            str(conf_path),
            "--rf.device_name", "file",
            "--rf.device_args", device_args,
            "--expert.lte_sample_rates", _LTE_SAMPLE_RATES_FLAG,
            "--log.rrc_level", _LOG_RRC_LEVEL,
            "--log.filename", _LOG_FILENAME,
        ]
        if metrics_csv_path is not None:
            if metrics_period_s is None:
                raise ValueError("metrics_period_s is required when metrics_csv_path is given")
            command += [
                "--general.metrics_csv_enable", "true",
                "--general.metrics_period_secs", repr(float(metrics_period_s)),
                "--general.metrics_csv_filename", str(metrics_csv_path),
                "--general.metrics_csv_flush_period_sec", _METRICS_CSV_FLUSH_PERIOD_S,
            ]
        logger.debug("running: %s", " ".join(command))

        proc = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        try:
            output = _stream_until_decoded(
                proc, timeout_s, stop_markers, eof_markers, eof_repeat_count
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=_TERMINATE_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=_TERMINATE_GRACE_S)

        return output
