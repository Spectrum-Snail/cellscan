#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample host and process-tree memory while a command runs. Linux only.

The tool records memory figures continuously from `/proc` without adding a
dependency.

Per sample (every `--interval` seconds):

- host: `MemTotal`, `MemAvailable`, `SwapTotal`, `SwapFree`, `Shmem` from
  `/proc/meminfo`; "used" is `MemTotal - MemAvailable`, the same quantity
  `free`'s "available" column is the complement of.
- every process in the tree rooted at the command (or `--pid`): `VmRSS`,
  `VmHWM` (the kernel's own per-process peak RSS, so a spike shorter than the
  sampling interval is still caught), `VmSwap`, and -- every `--pss-every`
  samples, because `smaps_rollup` is costlier to read -- `Pss`.

A summary JSON (peaks per host and per process, plus the per-process peak
by role) is written at exit. Roles are guessed from the command line only
as a reading aid; the raw cmdline is kept in every record.

Usage:
    python tools/proc_mem_sampler.py --output run.jsonl -- python tools/x.py ...
    python tools/proc_mem_sampler.py --output run.jsonl --pid 12345
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from cellscan.capture.registry import capture_process_names

logger = logging.getLogger("cellscan.tools.proc_mem_sampler")

KIB = 1024


def read_meminfo() -> dict[str, int]:
    """`/proc/meminfo` fields of interest, in KiB."""
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Shmem"}
    out: dict[str, int] = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in wanted:
                out[key] = int(rest.split()[0])
    return out


def _status_fields(pid: int) -> dict[str, int | str] | None:
    try:
        with open(f"/proc/{pid}/status") as fh:
            text = fh.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    out: dict[str, int | str] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile", "RssShmem"):
            out[key] = int(rest.split()[0])
        elif key in ("PPid",):
            out[key] = int(rest.split()[0])
        elif key == "Name":
            out[key] = rest.strip()
    return out


def _pss_kib(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    return None


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            return fh.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return ""


def process_tree(root: int) -> list[int]:
    """`root` and every descendant, by walking `/proc/*/status` PPid links."""
    parent_of: dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        fields = _status_fields(int(entry))
        if fields and "PPid" in fields:
            parent_of[int(entry)] = int(fields["PPid"])
    children: dict[int, list[int]] = {}
    for pid, ppid in parent_of.items():
        children.setdefault(ppid, []).append(pid)
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        if pid in parent_of or pid == root:
            out.append(pid)
            stack.extend(children.get(pid, []))
    return out


def guess_role(cmdline: str) -> str:
    """A reading aid only -- never used to decide anything."""
    if "multiprocessing.spawn" in cmdline or "spawn_main" in cmdline:
        return "spawn_worker"
    if "resource_tracker" in cmdline:
        return "resource_tracker"
    for tool in ("lte_cellsearch_file", "ssb_file_test", "srsue", "grgsm", *capture_process_names()):
        if tool in cmdline:
            return tool
    return "python" if "python" in cmdline else "other"


def sample(root: int, with_pss: bool, cmd_cache: dict[int, str]) -> dict:
    mem = read_meminfo()
    procs = []
    for pid in process_tree(root):
        fields = _status_fields(pid)
        if fields is None:
            continue
        if pid not in cmd_cache:
            cmd_cache[pid] = _cmdline(pid)
        rec = {
            "pid": pid,
            "ppid": fields.get("PPid"),
            "name": fields.get("Name"),
            "rss_kib": fields.get("VmRSS", 0),
            "hwm_kib": fields.get("VmHWM", 0),
            "swap_kib": fields.get("VmSwap", 0),
            "anon_kib": fields.get("RssAnon", 0),
            "shmem_kib": fields.get("RssShmem", 0),
        }
        if with_pss:
            rec["pss_kib"] = _pss_kib(pid)
        procs.append(rec)
    return {
        "t": time.time(),
        "host_used_kib": mem["MemTotal"] - mem["MemAvailable"],
        "swap_used_kib": mem["SwapTotal"] - mem["SwapFree"],
        "shmem_kib": mem.get("Shmem", 0),
        "tree_rss_kib": sum(p["rss_kib"] for p in procs),
        "tree_pss_kib": (sum(p.get("pss_kib") or 0 for p in procs) if with_pss else None),
        "tree_swap_kib": sum(p["swap_kib"] for p in procs),
        "procs": procs,
    }


def summarise(samples: list[dict], cmd_cache: dict[int, str], baseline: dict) -> dict:
    per_pid: dict[int, dict] = {}
    for s in samples:
        for p in s["procs"]:
            d = per_pid.setdefault(p["pid"], {
                "pid": p["pid"], "ppid": p["ppid"], "name": p["name"],
                "role": guess_role(cmd_cache.get(p["pid"], "")),
                "cmdline": cmd_cache.get(p["pid"], "")[:300],
                "first_t": s["t"], "max_rss_kib": 0, "max_hwm_kib": 0,
                "max_pss_kib": 0, "max_swap_kib": 0,
            })
            d["last_t"] = s["t"]
            d["last_rss_kib"] = p["rss_kib"]
            d["max_rss_kib"] = max(d["max_rss_kib"], p["rss_kib"])
            d["max_hwm_kib"] = max(d["max_hwm_kib"], p["hwm_kib"])
            d["max_swap_kib"] = max(d["max_swap_kib"], p["swap_kib"])
            if p.get("pss_kib"):
                d["max_pss_kib"] = max(d["max_pss_kib"], p["pss_kib"])
    if not samples:
        return {"n_samples": 0}
    peak_host = max(samples, key=lambda s: s["host_used_kib"])
    pss_samples = [s for s in samples if s["tree_pss_kib"] is not None]
    return {
        "n_samples": len(samples),
        "duration_s": round(samples[-1]["t"] - samples[0]["t"], 2),
        "baseline_host_used_gib": round(baseline["host_used_kib"] / KIB / KIB, 3),
        "baseline_swap_used_gib": round(baseline["swap_used_kib"] / KIB / KIB, 3),
        "peak_host_used_gib": round(peak_host["host_used_kib"] / KIB / KIB, 3),
        "peak_host_delta_gib": round(
            (peak_host["host_used_kib"] - baseline["host_used_kib"]) / KIB / KIB, 3),
        "peak_swap_used_gib": round(max(s["swap_used_kib"] for s in samples) / KIB / KIB, 3),
        "peak_tree_rss_gib": round(max(s["tree_rss_kib"] for s in samples) / KIB / KIB, 3),
        "peak_tree_pss_gib": (
            round(max(s["tree_pss_kib"] for s in pss_samples) / KIB / KIB, 3)
            if pss_samples else None),
        "peak_tree_swap_gib": round(max(s["tree_swap_kib"] for s in samples) / KIB / KIB, 3),
        "max_concurrent_procs": max(len(s["procs"]) for s in samples),
        "processes": sorted(per_pid.values(), key=lambda d: -d["max_hwm_kib"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True,
                        help="JSONL of samples; the summary goes to <output>.summary.json")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--pss-every", type=int, default=4,
                        help="read smaps_rollup PSS every N samples (default 4)")
    parser.add_argument("--pid", type=int, default=None,
                        help="sample an already-running process tree instead of a command")
    parser.add_argument("--abort-host-used-gib", type=float, default=None,
                        help="SIGTERM the command's process group if host used memory "
                        "exceeds this -- a guard so an experiment cannot exhaust the host")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if (args.pid is None) == (not cmd):
        parser.error("give exactly one of --pid or a command after --")

    baseline = sample(os.getpid(), False, {})
    proc: subprocess.Popen | None = None
    if cmd:
        proc = subprocess.Popen(cmd, start_new_session=True)
        root = proc.pid
    else:
        root = args.pid

    cmd_cache: dict[int, str] = {}
    samples: list[dict] = []
    aborted = False
    n = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        while True:
            alive = proc.poll() is None if proc else os.path.exists(f"/proc/{root}")
            if not alive:
                break
            s = sample(root, n % args.pss_every == 0, cmd_cache)
            n += 1
            samples.append(s)
            fh.write(json.dumps(s) + "\n")
            if (args.abort_host_used_gib is not None and proc is not None
                    and s["host_used_kib"] / KIB / KIB > args.abort_host_used_gib):
                logger.error("host used %.1f GiB > %.1f GiB guard: terminating command",
                             s["host_used_kib"] / KIB / KIB, args.abort_host_used_gib)
                os.killpg(proc.pid, signal.SIGTERM)
                aborted = True
            time.sleep(args.interval)

    summary = summarise(samples, cmd_cache, baseline)
    summary["command"] = cmd
    summary["returncode"] = proc.returncode if proc else None
    summary["aborted_by_guard"] = aborted
    Path(str(args.output) + ".summary.json").write_text(json.dumps(summary, indent=1))
    logger.info("peak host used %.2f GiB (+%.2f over baseline), peak swap %.2f GiB, "
                "peak tree RSS %.2f GiB, peak tree PSS %s GiB",
                summary.get("peak_host_used_gib", 0), summary.get("peak_host_delta_gib", 0),
                summary.get("peak_swap_used_gib", 0), summary.get("peak_tree_rss_gib", 0),
                summary.get("peak_tree_pss_gib"))
    return (proc.returncode or 0) if proc else 0


if __name__ == "__main__":
    sys.exit(main())
