import math

import numpy as np
import pytest

from signal_doctor.checks import detect_clipping, detect_dc_offset
from signal_doctor.reader import read_sigmf_bytes
from signal_doctor.samples import generate_sample_sigmf


def _qpsk(rng: np.random.Generator, n: int, level: float, noise: float) -> np.ndarray:
    i_val = rng.choice([-level, level], n) + rng.normal(0.0, noise, n)
    q_val = rng.choice([-level, level], n) + rng.normal(0.0, noise, n)
    return (i_val + 1j * q_val).astype(np.complex64)


def test_builtin_samples_detected_from_samples_only():
    meta_c, data_c = generate_sample_sigmf("clean_qpsk")
    clean = read_sigmf_bytes(meta_c, data_c).samples
    clip_clean = detect_clipping(clean)
    dc_clean = detect_dc_offset(clean)
    assert clip_clean.status == "not_detected"
    assert clip_clean.label == "no hard clipping found"
    assert dc_clean.status == "not_detected"

    meta_cl, data_cl = generate_sample_sigmf("clipped")
    clipped = read_sigmf_bytes(meta_cl, data_cl).samples
    clip_res = detect_clipping(clipped)
    assert clip_res.status == "detected"
    assert clip_res.fix
    rails = {(r["channel"], r["side"]): r["level"] for r in clip_res.evidence["rails"]}
    assert rails[("I", "pos")] == pytest.approx(0.75)
    assert rails[("I", "neg")] == pytest.approx(-0.75)
    assert rails[("Q", "pos")] == pytest.approx(0.75)
    assert rails[("Q", "neg")] == pytest.approx(-0.75)
    assert len(clip_res.evidence["clipped_indices"]) > 500
    assert detect_dc_offset(clipped).status == "not_detected"

    meta_dc, data_dc = generate_sample_sigmf("dc_offset")
    dc_sig = read_sigmf_bytes(meta_dc, data_dc).samples
    dc_res = detect_dc_offset(dc_sig)
    assert dc_res.status == "detected"
    assert dc_res.fix
    assert dc_res.evidence["mean_i"] == pytest.approx(0.32, abs=0.05)
    assert dc_res.evidence["mean_q"] == pytest.approx(0.24, abs=0.05)
    assert detect_clipping(dc_sig).status == "not_detected"


def test_too_few_samples_and_all_zeros_return_cant_tell():
    short = np.linspace(-1.0, 1.0, 32, dtype=np.float32).astype(np.complex64)
    assert detect_clipping(short).status == "cant_tell"
    assert detect_dc_offset(short).status == "cant_tell"

    zeros = np.zeros(256, dtype=np.complex64)
    assert detect_clipping(zeros).status == "cant_tell"
    assert detect_dc_offset(zeros).status == "cant_tell"


def test_pure_constant_nonzero_signal():
    const = np.full(256, 0.5 - 0.25j, dtype=np.complex64)
    assert detect_clipping(const).status == "cant_tell"
    dc_res = detect_dc_offset(const)
    assert dc_res.status == "detected"
    assert dc_res.fix


def test_noiseless_discrete_qpsk_and_256qam_do_not_false_alarm():
    rng = np.random.default_rng(7)
    n = 4096

    qpsk = _qpsk(rng, n, level=0.7, noise=0.0)
    assert detect_clipping(qpsk).status == "cant_tell"

    levels = np.arange(-15, 16, 2, dtype=np.float32)
    qam256 = (rng.choice(levels, n) + 1j * rng.choice(levels, n)).astype(np.complex64)
    res_256 = detect_clipping(qam256)
    assert res_256.status == "cant_tell"
    assert "discrete" in res_256.measured.lower()


@pytest.mark.parametrize("period", [10, 20, 32, 100])
def test_noiseless_periodic_tones_do_not_false_alarm(period: int):
    t = np.arange(4096, dtype=np.float64)
    tone = np.exp(1j * 2.0 * math.pi * t / period).astype(np.complex64)
    assert detect_clipping(tone).status != "detected"
    assert detect_dc_offset(tone).status == "not_detected"


def test_ci16_le_full_scale_clipping_detected():
    rng = np.random.default_rng(12)
    n = 4096
    raw = _qpsk(rng, n, level=0.9, noise=0.18)
    i_int = np.clip(np.round(raw.real * 32768.0), -32768, 32767).astype("<i2")
    q_int = np.clip(np.round(raw.imag * 32768.0), -32768, 32767).astype("<i2")
    interleaved = np.empty(2 * n, dtype="<i2")
    interleaved[0::2] = i_int
    interleaved[1::2] = q_int

    meta = '{"global": {"core:datatype": "ci16_le", "core:sample_rate": 100000.0}}'
    rec = read_sigmf_bytes(meta, interleaved.tobytes())
    res = detect_clipping(rec.samples)
    assert res.status == "detected"
    assert res.evidence["clipped_count"] > 100


def test_dc_offset_confidence_floor_rule():
    # For N = 256: 4 / sqrt(256) = 0.25 (25%).
    # Build an exact zero-mean base signal and shift it to 12% of RMS
    # (above 5%, below 25%) -> must return "cant_tell".
    t = np.arange(256, dtype=np.float64)
    base = np.exp(1j * 2.0 * math.pi * t / 16.0)
    base = base - np.mean(base)
    ac_rms = float(np.sqrt(np.mean(np.abs(base) ** 2)))

    mid_shift = (base + 0.12 * ac_rms).astype(np.complex64)
    mid_res = detect_dc_offset(mid_shift)
    assert mid_res.status == "cant_tell"
    assert "below" in mid_res.measured.lower()

    high_shift = (base + 0.30 * ac_rms).astype(np.complex64)
    assert detect_dc_offset(high_shift).status == "detected"

    low_shift = (base + 0.02 * ac_rms).astype(np.complex64)
    assert detect_dc_offset(low_shift).status == "not_detected"


def test_quiet_scaled_dc_offset_detected_relative_to_rms():
    rng = np.random.default_rng(9)
    quiet = _qpsk(rng, 4096, level=0.001, noise=0.0001) + np.complex64(0.0005 + 0.0j)
    res = detect_dc_offset(quiet)
    assert res.status == "detected"


def test_clean_signals_sweep_no_false_alarms():
    n = 4096
    t = np.arange(n, dtype=np.float64)

    for seed in range(10):
        rng = np.random.default_rng(seed)
        signals = [
            _qpsk(rng, n, level=0.65, noise=0.06),
            _qpsk(rng, n, level=0.65, noise=0.25),
            (
                rng.choice([-3, -1, 1, 3], n) * 0.2
                + rng.normal(0, 0.08, n)
                + 1j * (rng.choice([-3, -1, 1, 3], n) * 0.2 + rng.normal(0, 0.08, n))
            ).astype(np.complex64),
            (
                rng.choice([-0.8, 0.8], n)
                + rng.normal(0, 0.08, n)
                + 1j * rng.normal(0, 0.08, n)
            ).astype(np.complex64),
            (rng.normal(0, 0.35, n) + 1j * rng.normal(0, 0.35, n)).astype(np.complex64),
            (
                np.exp(1j * 2.0 * math.pi * 0.137123 * t)
                + 0.05 * (rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n))
            ).astype(np.complex64),
        ]
        for sig in signals:
            assert detect_clipping(sig).status != "detected"
            assert detect_dc_offset(sig).status != "detected"


def test_post_clip_noise_limitation_is_documented_and_measured():
    # Post-clip Gaussian noise >= 1e-4 smears the rail beyond tol=1e-4*peak.
    n = 4096
    rng = np.random.default_rng(0)
    raw = _qpsk(rng, n, level=0.82, noise=0.14)
    clipped = (
        np.clip(raw.real, -0.75, 0.75) + 1j * np.clip(raw.imag, -0.75, 0.75)
    ).astype(np.complex64)
    assert detect_clipping(clipped).status == "detected"

    smeared = clipped + (
        rng.normal(0, 1e-3, n) + 1j * rng.normal(0, 1e-3, n)
    ).astype(np.complex64)
    smeared_res = detect_clipping(smeared)
    assert smeared_res.label == "no hard clipping found"


@pytest.mark.parametrize(
    ("channel", "side", "lo", "hi"),
    [
        ("I", "pos", -10.0, 0.70),
        ("I", "neg", -0.70, 10.0),
        ("Q", "pos", -10.0, 0.70),
        ("Q", "neg", -0.70, 10.0),
    ],
)
def test_one_sided_clipping_detected_per_channel(
    channel: str,
    side: str,
    lo: float,
    hi: float,
):
    n = 4096
    rng = np.random.default_rng(2026)
    i_vals = rng.normal(0.0, 0.4, n)
    q_vals = rng.normal(0.0, 0.4, n)
    if channel == "I":
        i_vals = np.clip(i_vals, lo, hi)
    else:
        q_vals = np.clip(q_vals, lo, hi)

    res = detect_clipping((i_vals + 1j * q_vals).astype(np.complex64))
    assert res.status == "detected"
    assert any(r["channel"] == channel and r["side"] == side for r in res.evidence["rails"])


def test_asymmetric_clip_on_quieter_channel_detected():
    n = 4096
    rng = np.random.default_rng(3030)
    i_vals = np.clip(rng.normal(0.0, 0.4, n), -10.0, 0.70)
    q_vals = rng.normal(0.0, 0.8, n)
    res = detect_clipping((i_vals + 1j * q_vals).astype(np.complex64))
    assert res.status == "detected"
    assert any(r["channel"] == "I" and r["side"] == "pos" for r in res.evidence["rails"])


def test_oversampled_qpsk_does_not_trigger_high_dc_false_alarms():
    # Unseen seeds (2000..2049) verifying block-means uncertainty controls FA
    n = 4096
    for osr in (4, 16, 64):
        false_alarms = 0
        for seed in range(2000, 2050):
            rng = np.random.default_rng(seed)
            n_sym = max(1, n // osr)
            syms = rng.choice([-0.65, 0.65], n_sym) + 1j * rng.choice([-0.65, 0.65], n_sym)
            sig = np.repeat(syms, osr)[:n].astype(np.complex64)
            if detect_dc_offset(sig).status == "detected":
                false_alarms += 1
        assert false_alarms <= 2, f"Too many DC false alarms at {osr}x: {false_alarms}/50"
