# SPDX-License-Identifier: AGPL-3.0-or-later
"""tools/check_install.py: pure check functions with every observation mocked
(docs/PORTABILITY.md, M35 phase 1). No hardware, no real binaries."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_install as ci  # noqa: E402


def _spec() -> ci.BinarySpec:
    return ci.BinarySpec("tool", Path("/x/tool"), "scripts/build_tool.sh", ("nr",))


def test_python_version() -> None:
    assert ci.check_python_version((3, 12, 3)).status == ci.PASS
    r = ci.check_python_version((3, 11, 9))
    assert r.status == ci.FAIL and "python3.12" in r.fix


def test_modules_required_and_dev() -> None:
    find = lambda m: None if m == "scipy" else object()  # noqa: E731
    r = ci.check_modules(("numpy", "scipy"), required=True, find_spec=find)
    assert r.status == ci.FAIL and "scipy" in r.detail
    assert ci.check_modules(("scipy",), required=False, find_spec=find).status == ci.WARN
    assert ci.check_modules(("numpy",), required=True, find_spec=find).status == ci.PASS


def test_binary_missing_not_executable_and_ok() -> None:
    r = ci.check_binary(_spec(), is_file=lambda p: False)
    assert r.status == ci.FAIL and r.fix == "scripts/build_tool.sh"
    r = ci.check_binary(_spec(), is_file=lambda p: True, is_executable=lambda p: False)
    assert r.status == ci.FAIL and "chmod" in r.fix
    ok = ci.check_binary(_spec(), probe=lambda c: (2, "usage: tool"), is_file=lambda p: True,
                         is_executable=lambda p: True)
    assert ok.status == ci.PASS


def test_binary_start_failures() -> None:
    kw = dict(is_file=lambda p: True, is_executable=lambda p: True)
    loader = ci.check_binary(_spec(), probe=lambda c: (127, "error while loading shared libraries: libx.so"), **kw)
    assert loader.status == ci.FAIL and "shared library" in loader.fix
    sigill = ci.check_binary(_spec(), probe=lambda c: (-4, ""), **kw)
    assert sigill.status == ci.FAIL and "march=native" in sigill.fix
    timeout = ci.check_binary(_spec(), probe=lambda c: (None, "timed out after 20 s"), **kw)
    assert timeout.status == ci.FAIL


def test_avx2() -> None:
    with_avx2 = "processor : 0\nflags : fpu sse avx avx2 fma\n"
    assert ci.check_avx2(with_avx2, required=True).status == ci.PASS
    assert ci.check_avx2("flags : fpu sse\n", required=True).status == ci.FAIL
    assert ci.check_avx2("flags : fpu sse\n", required=False).status == ci.WARN
    assert ci.check_avx2(None, required=True).status == ci.WARN


def test_free_disk_thresholds() -> None:
    kw = dict(fail_gb=5.0, warn_gb=10.0, what="x")
    assert ci.check_free_disk(2.0, **kw).status == ci.FAIL
    assert ci.check_free_disk(7.0, **kw).status == ci.WARN
    assert ci.check_free_disk(50.0, **kw).status == ci.PASS
    assert ci.check_free_disk(None, **kw).status == ci.WARN
    survey = ci.check_free_disk(30.0, fail_gb=45.0, warn_gb=None, what="s", override_flag="--allow-low-disk")
    assert survey.status == ci.FAIL and "--allow-low-disk" in survey.fix


def test_fftwisdom_warns_with_reason() -> None:
    assert ci.check_fftwisdom(True).status == ci.PASS
    r = ci.check_fftwisdom(False)
    assert r.status == ci.WARN and "repeatab" in r.fix


def test_survey_host_checks() -> None:
    assert ci.check_rapl(None, None, 125.0).status == ci.WARN
    assert "--allow-uncapped-power" in ci.check_rapl(None, None, 125.0).fix
    assert ci.check_rapl(253.0, 253.0, 125.0).status == ci.WARN
    assert ci.check_rapl(90.0, 125.0, 125.0).status == ci.PASS
    assert ci.check_coretemp(None).status == ci.WARN and "--allow-hot-start" in ci.check_coretemp(None).fix
    assert ci.check_coretemp(45.0).status == ci.PASS
    # M35 phase 2: workers auto-size, so low RAM warns; only below the model for one worker fails.
    assert ci.check_ram(8.0, 6).status == ci.FAIL
    assert ci.check_ram(31.0, 6).status == ci.WARN and "classify" in ci.check_ram(31.0, 6).detail
    assert ci.check_ram(62.0, 24).status == ci.PASS
    assert ci.check_ram(None).status == ci.WARN


def test_check_grgsm_and_srsue() -> None:
    probe_ok = lambda cmd: (0, "usage: grgsm_decode ...") if cmd[1] == "--help" and "grgsm" in cmd[0] else (0, "3.10.9.2")
    r = ci.check_grgsm(lambda c: "/usr/local/bin/grgsm_decode", probe_ok)
    assert r.status == ci.PASS and "3.10.9.2" in r.detail
    assert ci.check_grgsm(lambda c: None).status == ci.WARN
    bad = ci.check_grgsm(lambda c: "/x/grgsm_decode", lambda cmd: (1, "ImportError: gnuradio"))
    assert bad.status == ci.FAIL and "build_grgsm" in bad.fix
    ver = lambda cmd: (0, "Version 25.10.0")
    assert ci.check_srsue(lambda c: "/usr/local/bin/srsue", ver, Path("/nope")).status == ci.PASS
    pinned = ci.check_srsue(lambda c: None, ver, Path(__file__))
    assert pinned.status == ci.PASS and "pinned build" in pinned.detail and "25.10.0" in pinned.detail
    assert ci.check_srsue(lambda c: None, ver, Path("/nope")).status == ci.WARN


def test_on_path() -> None:
    assert ci.check_on_path("srsue", role="r", which=lambda c: "/usr/bin/srsue", fix="f").status == ci.PASS
    r = ci.check_on_path("grgsm_decode", role="GSM", which=lambda c: None, fix="install it")
    assert r.status == ci.WARN and r.fix == "install it"


def test_exit_code_and_format() -> None:
    warn = ci.CheckResult("a", ci.WARN, "d", "fix it")
    fail = ci.CheckResult("b", ci.FAIL, "d", "fix it too")
    assert ci.exit_code([warn]) == 0
    assert ci.exit_code([warn, fail]) == 1
    assert "fix: fix it" in ci.format_result(warn)
    assert "fix:" not in ci.format_result(ci.CheckResult("c", ci.PASS, "ok", "unused"))


def test_run_probe_reports_unstartable_command() -> None:
    rc, output = ci.run_probe(["/nonexistent/binary"])
    assert rc is None and "FileNotFoundError" in output


def test_binary_specs_follow_runner_paths(monkeypatch) -> None:
    monkeypatch.setenv("CELLSCAN_LTE_SIB1_BIN", "/elsewhere/lte_sib1_file")
    specs = {s.name: s for s in ci.binary_specs()}
    assert specs["lte_sib1_file"].path == Path("/elsewhere/lte_sib1_file")
    assert {"ssb_file_test", "nr_ssb_windows_file", "nr_sib1_file", "nr_sib1_asn1"} <= {
        n for n, s in specs.items() if "nr" in s.profiles}
    assert "lte_sib1_file" not in {n for n, s in specs.items() if "nr" in s.profiles}


def test_private_checks_require_both_modules(monkeypatch) -> None:
    for missing in ("tools.check_install_ota", "cellscan.capture.ota_runner"):
        monkeypatch.setattr(ci.importlib.util, "find_spec", lambda name: None if name == missing else object())
        monkeypatch.setattr(ci.importlib, "import_module", lambda name: (_ for _ in ()).throw(
            AssertionError("private checks must not be imported")))
        assert ci.private_checks() is None
