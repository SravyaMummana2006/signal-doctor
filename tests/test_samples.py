import numpy as np
import pytest

from signal_doctor.reader import read_sigmf_bytes
from signal_doctor.samples import (
    SAMPLE_COUNT,
    SAMPLE_LABELS,
    SAMPLE_RATE,
    generate_sample_sigmf,
)


@pytest.mark.parametrize("name", list(SAMPLE_LABELS))
def test_sample_reads_cleanly_and_is_deterministic(name: str):
    meta_1, data_1 = generate_sample_sigmf(name)
    meta_2, data_2 = generate_sample_sigmf(name)

    assert meta_1 == meta_2
    assert data_1 == data_2

    rec = read_sigmf_bytes(meta_1, data_1)
    assert rec.datatype == "cf32_le"
    assert rec.sample_count == SAMPLE_COUNT
    assert rec.sample_rate == SAMPLE_RATE
    assert rec.duration == pytest.approx(SAMPLE_COUNT / SAMPLE_RATE)
    assert np.all(np.isfinite(rec.samples))


def test_clean_qpsk_is_centered_with_four_quadrants():
    meta, data = generate_sample_sigmf("clean_qpsk")
    rec = read_sigmf_bytes(meta, data)

    assert abs(float(np.mean(rec.samples.real))) < 0.05
    assert abs(float(np.mean(rec.samples.imag))) < 0.05
    for i_sign in (-1, 1):
        for q_sign in (-1, 1):
            in_quad = (rec.samples.real * i_sign > 0) & (rec.samples.imag * q_sign > 0)
            assert int(np.sum(in_quad)) > 800


def test_clipped_sample_hits_rails():
    meta, data = generate_sample_sigmf("clipped")
    rec = read_sigmf_bytes(meta, data)

    assert float(np.max(np.abs(rec.samples.real))) == pytest.approx(0.75)
    assert float(np.max(np.abs(rec.samples.imag))) == pytest.approx(0.75)
    assert int(np.sum(np.abs(rec.samples.real) == 0.75)) > 500
    assert int(np.sum(np.abs(rec.samples.imag) == 0.75)) > 500


def test_dc_offset_sample_is_shifted_from_origin():
    meta, data = generate_sample_sigmf("dc_offset")
    rec = read_sigmf_bytes(meta, data)

    assert float(np.mean(rec.samples.real)) == pytest.approx(0.32, abs=0.05)
    assert float(np.mean(rec.samples.imag)) == pytest.approx(0.24, abs=0.05)


def test_unknown_sample_raises():
    with pytest.raises(ValueError, match="Unknown sample"):
        generate_sample_sigmf("not_a_sample")
