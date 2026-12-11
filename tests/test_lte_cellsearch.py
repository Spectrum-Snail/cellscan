# SPDX-License-Identifier: AGPL-3.0-or-later
"""cellscan/survey/lte_cellsearch.py and tools/lte_cellsearch_file.

No hardware. The helper tests run the compiled binary against committed
synthetic fixtures (tests/data/lte_cellsearch/README.md); they skip, naming the build
script, when scripts/build_lte_cellsearch_file.sh has not been run -- the same
footing as srsRAN itself, which the helper links.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import fft as spfft
from scipy import signal

from cellscan.survey import lte_cellsearch as lc
from cellscan.survey.classify import (
    ClassifierScore,
    Outcome,
    classify_lte_cellsearch,
    decide,
)

_DATA = Path(__file__).parent / "data" / "lte_cellsearch"
_FIXTURES = json.loads((_DATA / "fixtures.json").read_text())
_LADDER = (3.84e6, 7.68e6, 15.36e6, 30.72e6, 61.44e6)

needs_helper = pytest.mark.skipif(
    not lc.helper_path().is_file(),
    reason=f"{lc.helper_path()} not built -- run scripts/build_lte_cellsearch_file.sh",
)


_PDSCH_ENODEB = (
    Path(__file__).resolve().parents[1]
    / "external" / "srsRAN_4G" / "build" / "lib" / "examples" / "pdsch_enodeb"
)
needs_pdsch = pytest.mark.skipif(
    not _PDSCH_ENODEB.is_file(),
    reason=f"{_PDSCH_ENODEB} not built -- run scripts/build_srsran.sh",
)
_SAMPLES_SYNTHETIC = 230400


def _quantise(x: np.ndarray, scale: float, clip: int) -> np.ndarray:
    """complex64 samples -> int16 [I, Q] rows: float32 product, round, clip."""
    s = np.float32(scale)
    re = np.clip(np.round(x.real * s), -clip, clip).astype(np.int16)
    im = np.clip(np.round(x.imag * s), -clip, clip).astype(np.int16)
    return np.stack([re, im], axis=1)


@functools.cache
def _noise_terminated_int16() -> np.ndarray:
    """numpy default_rng(20261102) complex Gaussian noise, quantised at the recorded scale.

    The recorded sha256 is of the saved .npy file, so it pins both the bytes
    and the npy header; it must match exactly.
    """
    rng = np.random.default_rng(20261102)
    n = _FIXTURES["noise_terminated"]["samples"]
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    q = _quantise(x, _FIXTURES["noise_terminated"]["scale"], clip=8000)
    buf = io.BytesIO()
    np.save(buf, q)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    assert digest == _FIXTURES["noise_terminated"]["sha256"], digest
    return q


@functools.cache
def _synthetic_6prb_int16() -> np.ndarray:
    """First 230400 samples of `pdsch_enodeb -p 6 -c 101 -n 40 -l 0.5`, quantised.

    Not sha256-checked: the output's last-bit rounding depends on the FFTW
    wisdom in effect, so the bytes are not fixed across hosts.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "s6.cf32"
        proc = subprocess.run(
            [str(_PDSCH_ENODEB), "-p", "6", "-c", "101", "-n", "40", "-l", "0.5", "-o", str(out)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f"pdsch_enodeb failed (exit {proc.returncode}): {proc.stderr[-500:]}")
        x = np.fromfile(out, dtype=np.complex64, count=_SAMPLES_SYNTHETIC)
    if x.size != _SAMPLES_SYNTHETIC:
        raise RuntimeError(f"pdsch_enodeb wrote {x.size} samples, need {_SAMPLES_SYNTHETIC}")
    return _quantise(x, _FIXTURES["synthetic_6prb"]["scale"], clip=32000)


def _fixture_iq(name: str) -> np.ndarray:
    if name == "noise_terminated":
        q = _noise_terminated_int16()
    elif name == "synthetic_6prb":
        q = _synthetic_6prb_int16()
    else:
        raise KeyError(name)
    return ((q[:, 0] + 1j * q[:, 1]) / _FIXTURES[name]["scale"]).astype(np.complex64)


def _run(binary_args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(lc.helper_path()), *binary_args], capture_output=True, text=True, timeout=60
    )


# ---------------------------------------------------------------------------
# Channeliser
# ---------------------------------------------------------------------------


def test_every_ladder_rate_decimates_exactly_and_others_are_refused():
    assert [lc.decimation_for(r) for r in (1.92e6, *_LADDER)] == [1, 2, 4, 8, 16, 32]
    with pytest.raises(ValueError):
        lc.decimation_for(5e6)
    with pytest.raises(ValueError):
        lc.decimation_for(0.96e6)


@pytest.mark.parametrize("rate_hz", _LADDER)
def test_measured_alias_suppression_matches_the_module_docstring(rate_hz):
    """The docstring's table is a measurement; this re-takes it."""
    m = lc.measure_filter(rate_hz)
    assert m.passband_ripple_db <= 0.005
    assert m.alias_suppression_pbch_db >= 80.5
    assert m.alias_suppression_output_db >= 79.4


def test_filter_is_not_a_boxcar():
    for rate in _LADDER:
        for taps in lc.design_antialias_filter(rate):
            assert not np.allclose(taps, taps[0]), "D16: a boxcar is exactly what this replaces"
            assert np.allclose(taps, taps[::-1]), "linear phase"
            assert taps.size % 2 == 1


@pytest.mark.parametrize("rate_hz,offset_hz", [
    (1.92e6, 300_000.0), (3.84e6, -700_000.0), (7.68e6, 2_100_000.0), (61.44e6, -5_062_812.5),
])
def test_channelise_output_shape_and_energy_match_the_fir_reference(rate_hz, offset_hz):
    """2026-09-25 operator decision: `channelise()` was restructured for speed
    (module docstring, "one capture-rate FFT, not one FIR pass per centre").
    It is no longer bit-identical to mix-then-resample_poly -- the frequency-
    domain filter is zero-phase (magnitude only, `_composite_gain`), while the
    displaced FIR reference below is linear-phase with its own group delay --
    so this checks output shape and in-band energy instead of exact samples.
    `test_channelise_moves_a_tone_...` below is the precision check (tone
    position and out-of-band rejection); the CRC-MIB gate in
    docs/LTE_CELLSEARCH.md s2.3 is the one that matters for correctness.
    """
    rng = np.random.default_rng(7)
    n = int(rate_hz * 0.05)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    mixed = (x * np.exp(-2j * np.pi * offset_hz * np.arange(n) / rate_hz)).astype(np.complex64)
    reference = mixed
    stages = lc.design_antialias_filter(rate_hz)
    d = lc.decimation_for(rate_hz)
    if len(stages) == 1:
        reference = signal.resample_poly(mixed, 1, 2, window=stages[0].astype(np.float32))
    elif len(stages) == 2:
        reference = signal.resample_poly(mixed, 1, d // 2, window=stages[0].astype(np.float32))
        reference = signal.resample_poly(reference, 1, 2, window=stages[1].astype(np.float32))
    out = lc.channelise(x, rate_hz, offset_hz)
    assert out.shape == reference.shape
    assert out.dtype == np.complex64
    ref_power = float(np.mean(np.abs(reference) ** 2))
    out_power = float(np.mean(np.abs(out) ** 2))
    assert abs(out_power - ref_power) / ref_power < 0.1, "same passband, should pass ~the same power"


@pytest.mark.parametrize("rate_hz,offset_hz", [
    (1.92e6, 300_000.0), (3.84e6, -700_000.0), (7.68e6, 2_100_000.0), (61.44e6, -5_062_812.5),
])
def test_channelise_fir_matches_mix_then_resample(rate_hz, offset_hz):
    """`channelise_fir` (2026-09-25 hybrid FFT-screen/FIR-confirm decision,
    module docstring) is the pre-restructure FIR channeliser, restored
    byte-for-byte -- this is the same precision check the plain `channelise`
    test above carried before this session's FFT restructure, now pointed at
    `channelise_fir` instead."""
    rng = np.random.default_rng(7)
    n = int(rate_hz * 0.05)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    mixed = (x * np.exp(-2j * np.pi * offset_hz * np.arange(n) / rate_hz)).astype(np.complex64)
    reference = mixed
    stages = lc.design_antialias_filter(rate_hz)
    d = lc.decimation_for(rate_hz)
    if len(stages) == 1:
        reference = signal.resample_poly(mixed, 1, 2, window=stages[0].astype(np.float32))
    elif len(stages) == 2:
        reference = signal.resample_poly(mixed, 1, d // 2, window=stages[0].astype(np.float32))
        reference = signal.resample_poly(reference, 1, 2, window=stages[1].astype(np.float32))
    out = lc.channelise_fir(x, rate_hz, offset_hz)
    assert out.shape == reference.shape
    assert out.dtype == np.complex64
    assert np.max(np.abs(out - reference)) / np.max(np.abs(reference)) < 1e-5


def test_channelise_fir_is_bit_identical_to_the_pre_fft_algorithm():
    """`channelise_fir`'s whole purpose is to reproduce the pre-2026-09-25
    FIR chain exactly, so this checks it against a reference inlined here
    (mix, then per-stage `resample_poly` with modulated taps) rather than
    just calling the function under test to test itself."""
    def shift_and_decimate(x, rate_hz, offset_hz, taps, factor):
        omega = 2.0 * np.pi * float(offset_hz) / float(rate_hz)
        half = (taps.size - 1) // 2
        k = np.arange(taps.size, dtype=np.float64) - half
        shifted = (taps * np.exp(1j * omega * k)).astype(np.complex64)
        y = signal.resample_poly(x, 1, factor, window=shifted)
        m = np.arange(y.size, dtype=np.float64)
        return (y * np.exp(-1j * omega * factor * m)).astype(np.complex64)

    rng = np.random.default_rng(99)
    offset_hz = 1_234_567.0
    for rate_hz in _LADDER:
        n = int(rate_hz * 0.02)
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
        stages = lc.design_antialias_filter(rate_hz)
        d = lc.decimation_for(rate_hz)
        if len(stages) == 1:
            reference = shift_and_decimate(x, rate_hz, offset_hz, stages[0], 2)
        else:
            y = shift_and_decimate(x, rate_hz, offset_hz, stages[0], d // 2)
            reference = signal.resample_poly(y, 1, 2, window=stages[1].astype(np.float32)).astype(np.complex64)
        got = lc.channelise_fir(x, rate_hz, offset_hz)
        assert np.array_equal(got, reference), rate_hz


def test_channelise_equals_channelise_many_with_one_offset():
    rng = np.random.default_rng(3)
    fs = 61.44e6
    n = int(fs * 0.01)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    offset = -2_345_600.0
    single = lc.channelise(x, fs, offset)
    batch = lc.channelise_many(x, fs, [offset])
    assert len(batch) == 1
    assert np.array_equal(single, batch[0])


def test_channelise_many_shares_one_fft_and_matches_per_centre_channelise():
    """The whole point of `channelise_many`/`_LazyChanneliser`: several
    offsets from one capture produce exactly what calling `channelise()`
    separately for each would, just computed from one shared FFT."""
    rng = np.random.default_rng(11)
    fs = 30.72e6
    n = int(fs * 0.05)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    offsets = [-4_000_000.0, -700_300.0, 0.0, 1_234_500.0, 9_876_500.0]
    batch = lc.channelise_many(x, fs, offsets)
    separate = [lc.channelise(x, fs, off) for off in offsets]
    assert len(batch) == len(offsets)
    for b, s in zip(batch, separate):
        assert np.array_equal(b, s)


@pytest.mark.parametrize("rate_hz", [61.44e6, 30.72e6])
def test_channelise_matches_the_old_per_centre_composite_gain_computation(rate_hz):
    """2026-09-25 perf fix: `_channelise_fft` used to recompute
    `_composite_gain(k * df, rate, stages)` (two `scipy.signal.freqz` calls)
    on every centre; `k`/`gain` are now precomputed once per (n_in, rate) by
    `_channelise_k_and_gain` and reused. This checks the new per-centre path
    is bit-identical to computing the gain the old way, inline, per offset."""
    rng = np.random.default_rng(42)
    n = int(rate_hz * 0.05)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    d = lc.decimation_for(rate_hz)
    stages = lc.design_antialias_filter(rate_hz)
    n_out = lc.output_length_for(n, d)
    df = rate_hz / n
    half_lo = n_out // 2
    half_hi = n_out - half_lo
    k_ref = np.concatenate([np.arange(0, half_hi), np.arange(-half_lo, 0)])
    X = spfft.fft(x, workers=1)
    for offset_hz in (-6_000_000.0, -123_450.0, 0.0, 500_000.5, 7_654_321.0):
        b0 = int(round(offset_hz / df)) % n
        idx = (b0 + k_ref) % n
        gain_ref = lc._composite_gain(k_ref * df, rate_hz, stages).astype(np.float32)
        y_spec_ref = X[idx].copy()
        y_spec_ref *= gain_ref
        reference = (spfft.ifft(y_spec_ref, workers=1) * (n_out / n)).astype(np.complex64)
        got = lc.channelise(x, rate_hz, offset_hz)
        assert np.array_equal(got, reference)


def test_output_length_for_matches_the_two_stage_resample_poly_chain():
    for rate_hz in _LADDER:
        d = lc.decimation_for(rate_hz)
        for n_in in (1000, 1001, 614_400, 30_720_000 - 7):
            taps = lc.design_antialias_filter(rate_hz)
            x = np.zeros(n_in, dtype=np.complex64)
            if len(taps) == 1:
                expect = signal.resample_poly(x, 1, 2, window=taps[0]).size
            else:
                y = signal.resample_poly(x, 1, d // 2, window=taps[0])
                expect = signal.resample_poly(y, 1, 2, window=taps[1]).size
            assert lc.output_length_for(n_in, d) == expect
    assert lc.output_length_for(12345, 1) == 12345


@pytest.mark.parametrize("rate_hz", _LADDER)
def test_measured_channelise_response_matches_or_exceeds_the_fir_table(rate_hz):
    """Gate 1 (2026-09-25 speed work): the FFT-domain channeliser's own
    alias-suppression table, analogous to `measure_filter`'s for the FIR
    design it replaced as the hot path. `measure_channelise_response` models
    exactly what `_channelise_fft` computes: `_composite_gain` in-window,
    exact zero (not merely attenuated) outside it."""
    m = lc.measure_channelise_response(rate_hz)
    assert m.passband_ripple_db <= 0.005
    assert m.alias_suppression_pbch_db >= 80.5
    assert m.alias_suppression_output_db >= 79.4
    # In-window the response is literally measure_filter's, so it cannot be
    # worse; out-of-window it is an exact zero, so it cannot be worse there
    # either.
    fir = lc.measure_filter(rate_hz)
    assert m.alias_suppression_pbch_db >= fir.alias_suppression_pbch_db
    assert m.alias_suppression_output_db >= fir.alias_suppression_output_db


def test_channelise_moves_a_tone_at_the_offset_to_dc_and_rejects_one_beyond_the_band():
    fs, offset = 30.72e6, 4_000_000.0
    n = np.arange(int(fs * 0.02))
    wanted = np.exp(2j * np.pi * (offset + 15_000.0) * n / fs)
    unwanted = np.exp(2j * np.pi * (offset + 2_500_000.0) * n / fs)  # folds onto +580 kHz
    out = lc.channelise((wanted + unwanted).astype(np.complex64), fs, offset)[500:-500]
    spectrum = np.abs(np.fft.fft(out)) / out.size
    freqs = np.fft.fftfreq(out.size, 1 / lc.LTE_CELLSEARCH_SAMPLE_RATE_HZ)
    assert abs(freqs[np.argmax(spectrum)] - 15_000.0) < 200.0
    alias = spectrum[np.argmin(np.abs(freqs - 580_000.0))]
    assert 20 * np.log10(alias / spectrum.max()) < -70.0


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parse_the_two_cell_helper_output_sample():
    candidates = lc.parse_helper_output((_DATA / "two_cells.helper_stdout.jsonl").read_text())
    assert [(c.n_id_2, c.pci, c.mib_found, c.n_rb) for c in candidates] == [
        (0, 99, True, 50), (1, 100, True, 50), (2, 101, False, None),
    ]
    confirmed = candidates[0]
    assert confirmed.crc_passes == 2 and confirmed.first_crc_pass["sfn"] == 183
    assert confirmed.phich == {"length": "normal", "resources": "1"}


def test_parse_empty_output_is_no_candidates():
    assert lc.parse_helper_output("") == []
    assert lc.parse_helper_output((_DATA / "noise_terminated.helper_stdout.jsonl").read_text()) == []


def test_parse_refuses_non_json_and_incomplete_lines():
    with pytest.raises(lc.HelperError):
        lc.parse_helper_output("[INFO]: srsran chatter\n")
    with pytest.raises(lc.HelperError):
        lc.parse_helper_output('{"n_id_2": 0}\n')


def test_parse_refuses_a_pci_that_is_not_on_its_root():
    line = (_DATA / "two_cells.helper_stdout.jsonl").read_text().splitlines()[0]
    raw = json.loads(line)
    raw["pci"] = 22  # 22 mod 3 = 1, searched root 0
    with pytest.raises(lc.HelperError, match="not on root"):
        lc.parse_helper_output(json.dumps(raw))


def _result(candidates, **kw) -> lc.CentreResult:
    base = dict(centre_hz=800e6, capture_index=1, capture_id="cap", input_rate_hz=30.72e6,
                decimation=16, offset_hz=-5e6, window_s=0.5, passband_clipped=False)
    base.update(kw)
    return lc.CentreResult(**base, candidates=candidates)


def test_row_detail_keeps_every_cell_and_names_a_pci_only_when_there_is_one():
    candidates = lc.parse_helper_output((_DATA / "two_cells.helper_stdout.jsonl").read_text())
    both = lc.row_detail(_result(candidates))
    assert both["pci"] is None, "two cells decoded: no argmax (CLAUDE.md rule 11)"
    assert both["pcis"] == [99, 100]
    assert both["n_rb"] == 50 and both["n_rb_disagreement"] is None
    assert both["gate"] == "pbch_crc"

    one = lc.row_detail(_result(candidates[:1]))
    assert (one["pci"], one["n_rb"], one["cfo_hz"], one["psr"]) == (99, 50, 233.4, 8.1443)


def test_row_detail_carries_measurement_only_timing():
    """CLAUDE.md rule 8/measurement-only instrumentation: elapsed_s and the
    channelise/helper split ride straight through from CentreResult, never
    consulted by decide()."""
    candidates = lc.parse_helper_output((_DATA / "two_cells.helper_stdout.jsonl").read_text())
    result = _result(candidates, elapsed_s=1.2345, channelise_elapsed_s=0.01, helper_elapsed_s=1.2)
    detail = lc.row_detail(result)
    assert detail["elapsed_s"] == 1.2345
    assert detail["channelise_elapsed_s"] == 0.01
    assert detail["helper_elapsed_s"] == 1.2

    # Absent (None), not zero or missing, when nothing timed the centre yet.
    untimed = lc.row_detail(_result(candidates))
    assert untimed["elapsed_s"] is None
    assert untimed["channelise_elapsed_s"] is None
    assert untimed["helper_elapsed_s"] is None


# ---------------------------------------------------------------------------
# Stage C decision
# ---------------------------------------------------------------------------


def _score(tech: str, margin: float, detected: bool = True, **detail) -> ClassifierScore:
    return ClassifierScore(technology=tech, score_db=20.0, surrogate_margin_db=margin,
                           detected=detected, detail=detail)


def test_a_crc_verified_lte_cell_outranks_a_louder_margin():
    verdict = decide(800e6, [_score("nr", 9.0), _score("lte", 0.3, crc_verified=True)])
    assert verdict.outcome is Outcome.CLASSIFIED
    assert verdict.technology == "lte"
    assert verdict.runner_up == "nr"


def test_two_crc_verified_technologies_are_ambiguous_not_resolved():
    verdict = decide(800e6, [_score("nr", 1.0, crc_verified=True), _score("lte", 5.0, crc_verified=True)])
    assert verdict.outcome is Outcome.AMBIGUOUS
    assert verdict.technology is None


def test_without_a_mib_the_pss_margin_no_longer_classifies_lte():
    pss = _score("lte", 4.0, detected=True, tier="normal")
    lte = classify_lte_cellsearch(pss, _result([]))
    assert lte.detected is False
    assert lte.detail["pss_detected_at_registry_gate"] is True
    assert lte.surrogate_margin_db == 4.0, "kept as a diagnostic"
    assert lte.threshold is None
    assert decide(800e6, [lte]).outcome is Outcome.UNCLASSIFIED


def test_cellsearch_score_carries_the_identity_for_the_row():
    candidates = lc.parse_helper_output((_DATA / "two_cells.helper_stdout.jsonl").read_text())
    lte = classify_lte_cellsearch(None, _result(candidates[:1]))
    assert lte.detected and lte.detail["crc_verified"] and lte.detail["pss_off_grid"]
    assert lte.detail["cellsearch"]["pci"] == 99


def test_a_skipped_correlator_is_distinguishable_from_an_off_grid_one():
    """2026-09-25 Phase 2: the caller now skips the PSS correlator entirely
    for an unconfirmed centre, rather than running it and getting `None`
    back for landing off the bin grid. `pss_score=None` alone is ambiguous
    between those two facts, so the caller states which one happened via
    `pss_attempted`."""
    lte = classify_lte_cellsearch(None, _result([]), pss_attempted=False)
    assert lte.detected is False, "no MIB -- unconfirmed regardless of the correlator"
    assert lte.detail["pss_skipped"] == "no_crc_mib"
    assert lte.detail["pss_off_grid"] is False, "never actually checked against the grid"
    assert lte.detail["pss_detected_at_registry_gate"] is None
    assert lte.detail["pss_threshold"] is None
    # The established 0.0 sentinel, not None: CLAUDE.md rule 8 plus
    # tools/survey_truth_compare.py's classify_leak() ranks these
    # numerically across rows without a None guard.
    assert (lte.score_db, lte.surrogate_margin_db) == (0.0, 0.0)
    assert decide(800e6, [lte]).outcome is Outcome.UNCLASSIFIED


def test_an_off_grid_correlator_result_is_unchanged_by_the_new_parameter():
    """`pss_attempted` defaults to True, so every existing caller (an
    attempted-but-off-grid `pss_score=None`) keeps its old behaviour."""
    candidates = lc.parse_helper_output((_DATA / "two_cells.helper_stdout.jsonl").read_text())
    lte = classify_lte_cellsearch(None, _result(candidates[:1]))
    assert lte.detail["pss_off_grid"] is True
    assert lte.detail.get("pss_skipped") is None


# ---------------------------------------------------------------------------
# The helper, against fixture files
# ---------------------------------------------------------------------------


@needs_helper
@needs_pdsch
def test_helper_confirms_the_cell_on_the_synthetic_6prb_fixture(tmp_path):
    path = tmp_path / "pos.cf32"
    _fixture_iq("synthetic_6prb").tofile(path)
    candidates = lc.run_helper(path)
    cells = {(c.pci, c.n_rb, c.nof_ports) for c in candidates if c.mib_found}
    assert cells == {(101, 6, 1)}
    for c in candidates:
        if c.mib_found:
            # The confirming decode's SFN advanced by the frames between the two.
            assert c.crc_passes >= 2
            assert c.confirming_offset_samples > c.mib_offset_samples


@needs_helper
@needs_pdsch
def test_helper_output_is_deterministic_and_finds_the_cell(tmp_path):
    path = tmp_path / "pos.cf32"
    _fixture_iq("synthetic_6prb").tofile(path)
    first, second = _run(["--input", str(path)]), _run(["--input", str(path)])
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    parsed = lc.parse_helper_output(first.stdout)
    assert 101 in {c.pci for c in parsed if c.mib_found}


@needs_helper
def test_helper_finds_nothing_on_terminated_input(tmp_path):
    path = tmp_path / "neg.cf32"
    _fixture_iq("noise_terminated").tofile(path)
    proc = _run(["--input", str(path)])
    assert proc.returncode == 0
    assert not any(c.mib_found for c in lc.parse_helper_output(proc.stdout))


@needs_helper
def test_helper_finds_no_mib_in_white_noise(tmp_path):
    rng = np.random.default_rng(1)
    n = int(lc.LTE_CELLSEARCH_SAMPLE_RATE_HZ * 0.5)
    noise = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4).astype(np.complex64)
    path = tmp_path / "noise.cf32"
    noise.tofile(path)
    proc = _run(["--input", str(path)])
    assert proc.returncode == 0, proc.stderr
    assert not any(c.mib_found for c in lc.parse_helper_output(proc.stdout))


@needs_helper
@needs_pdsch
def test_helper_exits_zero_with_nothing_on_a_buffer_shorter_than_a_frame(tmp_path):
    path = tmp_path / "short.cf32"
    _fixture_iq("synthetic_6prb")[:5000].tofile(path)
    proc = _run(["--input", str(path)])
    assert (proc.returncode, proc.stdout) == (0, "")


@needs_helper
def test_helper_fails_on_io_and_argument_errors(tmp_path):
    assert _run(["--input", str(tmp_path / "missing.cf32")]).returncode == 1
    odd = tmp_path / "odd.cf32"
    odd.write_bytes(b"\x00" * 13)
    assert _run(["--input", str(odd)]).returncode == 1
    assert _run([]).returncode == 2
    assert _run(["--input", str(odd), "--frames", "zero"]).returncode == 2
    with pytest.raises(lc.HelperError, match="exit 1"):
        lc.run_helper(tmp_path / "missing.cf32")


def test_run_helper_names_the_build_script_when_the_binary_is_missing(tmp_path):
    with pytest.raises(lc.HelperError, match="build_lte_cellsearch_file.sh"):
        lc.run_helper(tmp_path / "x.cf32", binary=tmp_path / "no_such_helper")


@needs_helper
@needs_pdsch
def test_scan_iq_end_to_end_through_the_channeliser(tmp_path):
    """The synthetic 1.92 MS/s fixture, re-embedded at 7.68 MS/s 1.5 MHz off the tune,
    comes back out through channelise() and the helper at its raster point
    and nowhere 100 kHz away. The in-band centre has a CRC pass on the FFT
    screen, so this also exercises the real FIR-confirm pass end to end."""
    base = _fixture_iq("synthetic_6prb")
    fs, offset, tune = 7.68e6, 1_500_000.0, 798_500_000.0
    up = signal.resample_poly(base, 4, 1).astype(np.complex64)
    iq = (up * np.exp(2j * np.pi * offset * np.arange(up.size) / fs)).astype(np.complex64)
    results = lc.scan_iq(iq, fs, tune, [800_000_000.0, 800_100_000.0], tmp_dir=tmp_path)
    assert [r.error for r in results] == [None, None]
    assert {c.pci for c in results[0].cells} == {101}
    assert results[1].cells == []
    assert results[0].channeliser == "fir_confirm", "the synthetic cell has a CRC pass on the screen"
    assert results[0].screen_candidates is not None
    assert results[1].channeliser == "fft", "no CRC pass anywhere off-tune -- no confirm pass"
    assert results[1].screen_candidates is None

    # Measurement-only timing: total elapsed and its channelise/helper split
    # are recorded for every centre, successful or not.
    for r in results:
        assert r.elapsed_s is not None and r.elapsed_s >= 0.0
        assert r.channelise_elapsed_s is not None and r.channelise_elapsed_s >= 0.0
        assert r.helper_elapsed_s is not None and r.helper_elapsed_s >= 0.0
        assert r.elapsed_s >= r.channelise_elapsed_s + r.helper_elapsed_s - 1e-6
    assert results[0].confirm_channelise_elapsed_s is not None
    assert results[0].confirm_helper_elapsed_s is not None
    assert results[1].confirm_channelise_elapsed_s is None
    assert results[1].confirm_helper_elapsed_s is None


def _fake_candidate(**kw) -> lc.HelperCandidate:
    base = dict(
        n_id_2=0, pci=0, cp="normal", frame_type="fdd", peak=1.0, psr=5.0, detect_ratio=1.0,
        cfo_hz=0.0, mib_found=False, n_rb=None, nof_ports=None, phich=None, sfn=None,
        mib_offset_samples=None, confirming_offset_samples=None, first_crc_pass=None,
        crc_passes=0, mib_attempts=1, search_cfo_hz=0.0, frames_used=50, samples=1000,
    )
    base.update(kw)
    return lc.HelperCandidate(**base)


def _tiny_iq(fs: float = 1.92e6, seconds: float = 0.05) -> np.ndarray:
    return np.zeros(int(fs * seconds), dtype=np.complex64)


def test_scan_iq_skips_the_fir_confirm_pass_when_the_screen_has_no_crc_pass(tmp_path, monkeypatch):
    """No candidate on the screen has a CRC pass -- module docstring's
    ~99.98% clean-no-cell case -- so the helper runs exactly once and the
    FFT screen's own (empty) result stands, unconfirmed."""
    calls = []

    def fake_run_helper(data_path, *, frames, binary):
        calls.append(1)
        return [_fake_candidate(crc_passes=0, mib_found=False)]

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    results = lc.scan_iq(_tiny_iq(), 1.92e6, 800e6, [800e6], tmp_dir=tmp_path)
    assert len(calls) == 1, "only the screen pass ran"
    r = results[0]
    assert r.channeliser == "fft"
    assert r.screen_candidates is None
    assert r.confirm_channelise_elapsed_s is None and r.confirm_helper_elapsed_s is None
    assert r.error is None


def test_scan_iq_fir_confirm_runs_on_any_crc_pass_and_its_result_is_final(tmp_path, monkeypatch):
    """A screen candidate with `crc_passes > 0` (confirmed or not) triggers a
    second, FIR-channelised pass; that pass's candidates -- not the screen's
    -- become the centre's result, and the screen's own candidates are kept
    alongside for comparison (module docstring, "FFT screen, FIR confirm")."""
    screen_candidates = [_fake_candidate(pci=342, n_id_2=0, crc_passes=1, mib_found=False)]
    confirm_candidates = [
        _fake_candidate(
            pci=342, n_id_2=0, crc_passes=2, mib_found=True, n_rb=50, nof_ports=2,
            phich={"length": "normal", "resources": "1"}, sfn=7,
        )
    ]
    calls = []

    def fake_run_helper(data_path, *, frames, binary):
        calls.append(1)
        return screen_candidates if len(calls) == 1 else confirm_candidates

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    results = lc.scan_iq(_tiny_iq(), 1.92e6, 800e6, [800e6], tmp_dir=tmp_path)
    assert len(calls) == 2, "screen, then confirm"
    r = results[0]
    assert r.channeliser == "fir_confirm"
    assert r.candidates == confirm_candidates
    assert r.screen_candidates == screen_candidates
    assert r.error is None
    assert [c.pci for c in r.cells] == [342]
    assert r.confirm_channelise_elapsed_s is not None and r.confirm_channelise_elapsed_s >= 0.0
    assert r.confirm_helper_elapsed_s is not None and r.confirm_helper_elapsed_s >= 0.0

    detail = lc.row_detail(r)
    assert detail["channeliser"] == "fir_confirm"
    assert detail["pci"] == 342
    assert detail["screen_candidates"] == [
        {
            "pci": 342, "n_id_2": 0, "n_rb": None, "cfo_hz": 0.0, "peak": 1.0, "psr": 5.0,
            "frame_type": "fdd", "cp": "normal", "nof_ports": None, "phich": None, "sfn": None,
            "crc_passes": 1, "mib_found": False,
        }
    ]
    assert detail["confirm_channelise_elapsed_s"] is not None
    assert detail["confirm_helper_elapsed_s"] is not None


def test_scan_iq_a_fir_confirm_helper_failure_is_an_error_not_a_silent_no_cell(tmp_path, monkeypatch):
    """CLAUDE.md rule 8: a helper failure on the confirm pass must be
    surfaced as an error, and must not silently fall back to treating the
    screen's (deliberately unconfirmed) candidates as the result."""
    screen_candidates = [_fake_candidate(pci=342, n_id_2=0, crc_passes=1)]
    calls = []

    def fake_run_helper(data_path, *, frames, binary):
        calls.append(1)
        if len(calls) == 1:
            return screen_candidates
        raise lc.HelperError("boom")

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    results = lc.scan_iq(_tiny_iq(), 1.92e6, 800e6, [800e6], tmp_dir=tmp_path)
    r = results[0]
    assert len(calls) == 2
    assert r.channeliser == "fir_confirm"
    assert r.candidates == []
    assert r.error is not None and "fir_confirm" in r.error and "boom" in r.error
    assert r.screen_candidates == screen_candidates, "the screen's own result is still recorded"


def test_scan_iq_a_screen_pass_helper_failure_never_attempts_a_confirm_pass(tmp_path, monkeypatch):
    calls = []

    def fake_run_helper(data_path, *, frames, binary):
        calls.append(1)
        raise lc.HelperError("screen boom")

    monkeypatch.setattr(lc, "run_helper", fake_run_helper)
    results = lc.scan_iq(_tiny_iq(), 1.92e6, 800e6, [800e6], tmp_dir=tmp_path)
    r = results[0]
    assert len(calls) == 1, "a screen failure never triggers a confirm pass"
    assert r.channeliser == "fft"
    assert r.candidates == []
    assert r.error == "screen boom"
    assert r.screen_candidates is None


def test_live_sweep_judge_reads_only_confirmed_cell_search_rows():
    from tools.lte_cellsearch_validate import lte_cells_from_scores

    rows = [
        {"centre_hz": 800e6, "technology": "lte", "outcome": "classified",
         "detail": {"gate": "pbch_crc", "cells": [{"pci": 99, "n_rb": 50}, {"pci": 100, "n_rb": 50}]}},
        # a pre-D38 margin-classified row carries no cell-search detail
        {"centre_hz": 810.6e6, "technology": "lte", "outcome": "classified", "detail": None},
        {"centre_hz": 944.8e6, "technology": "wcdma", "outcome": "classified", "detail": None},
    ]
    assert lte_cells_from_scores(rows) == [(800e6, 99, 50), (800e6, 100, 50)]
