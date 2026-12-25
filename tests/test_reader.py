import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest

from signal_doctor.reader import read_sigmf, read_sigmf_bytes


def _write_recording(
    tmp_path: Path,
    name: str,
    meta: dict | str | bytes,
    data: bytes,
) -> tuple[Path, Path]:
    meta_path = tmp_path / f"{name}.sigmf-meta"
    data_path = tmp_path / f"{name}.sigmf-data"

    if isinstance(meta, dict):
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    elif isinstance(meta, str):
        meta_path.write_text(meta, encoding="utf-8")
    else:
        meta_path.write_bytes(meta)

    data_path.write_bytes(data)
    return meta_path, data_path


def test_read_cf32_le_exact_values(tmp_path: Path):
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 4.0,
        }
    }
    raw = struct.pack("<6f", 1.0, -2.0, 0.5, 0.25, -0.75, 0.0)
    meta_path, data_path = _write_recording(tmp_path, "tone", meta, raw)

    rec_from_meta = read_sigmf(meta_path)
    rec_from_data = read_sigmf(data_path)

    expected = np.array([1.0 - 2.0j, 0.5 + 0.25j, -0.75 + 0.0j], dtype=np.complex64)
    for rec in (rec_from_meta, rec_from_data):
        assert rec.datatype == "cf32_le"
        assert rec.sample_rate == 4.0
        assert rec.sample_count == 3
        assert rec.duration == 0.75
        assert rec.samples.dtype == np.complex64
        assert np.array_equal(rec.samples, expected)


def test_read_cf32_le_explicit_single_channel(tmp_path: Path):
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 2.0,
            "core:num_channels": 1,
        }
    }
    raw = struct.pack("<2f", 0.25, -0.5)
    meta_path, _ = _write_recording(tmp_path, "single", meta, raw)

    rec = read_sigmf(meta_path)
    assert rec.sample_count == 1
    assert rec.duration == 0.5
    assert np.array_equal(rec.samples, np.array([0.25 - 0.5j], dtype=np.complex64))


def test_read_ci16_le_exact_scaled_values(tmp_path: Path):
    meta = {
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": 10.0,
        }
    }
    raw = struct.pack("<6h", -32768, 32767, 16384, -16384, 0, 8192)
    meta_path, _ = _write_recording(tmp_path, "int16", meta, raw)

    rec = read_sigmf(meta_path)
    expected = np.array(
        [
            np.complex64(-1.0 + (32767.0 / 32768.0) * 1j),
            np.complex64(0.5 - 0.5j),
            np.complex64(0.0 + 0.25j),
        ],
        dtype=np.complex64,
    )
    assert rec.datatype == "ci16_le"
    assert rec.sample_rate == 10.0
    assert rec.sample_count == 3
    assert rec.duration == 0.3
    assert rec.samples.dtype == np.complex64
    assert np.array_equal(rec.samples, expected)
    assert np.all((rec.samples.real >= -1.0) & (rec.samples.real <= 1.0))
    assert np.all((rec.samples.imag >= -1.0) & (rec.samples.imag <= 1.0))


def test_read_sigmf_bytes_matches_file_reader():
    meta_text = json.dumps(
        {"global": {"core:datatype": "ci16_le", "core:sample_rate": 2.0}}
    )
    raw = struct.pack("<4h", 16384, -16384, 0, 32767)

    rec = read_sigmf_bytes(meta_text, raw)
    assert rec.sample_count == 2
    assert rec.sample_rate == 2.0
    assert rec.duration == 1.0
    assert np.array_equal(
        rec.samples,
        np.array(
            [
                np.complex64(0.5 - 0.5j),
                np.complex64(0.0 + (32767.0 / 32768.0) * 1j),
            ],
            dtype=np.complex64,
        ),
    )


def test_wrong_extension_raises(tmp_path: Path):
    bad = tmp_path / "recording.bin"
    bad.write_bytes(b"abc")
    with pytest.raises(ValueError, match=r"\.sigmf-meta or \.sigmf-data"):
        read_sigmf(bad)


def test_missing_meta_file_raises(tmp_path: Path):
    data_path = tmp_path / "missing.sigmf-data"
    data_path.write_bytes(struct.pack("<2f", 1.0, 2.0))
    with pytest.raises(FileNotFoundError, match="Missing SigMF metadata file"):
        read_sigmf(data_path)


def test_missing_data_file_raises(tmp_path: Path):
    meta_path = tmp_path / "missing.sigmf-meta"
    meta_path.write_text(
        json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": 100.0}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing SigMF data file"):
        read_sigmf(meta_path)


def test_invalid_utf8_meta_raises(tmp_path: Path):
    meta_path, _ = _write_recording(
        tmp_path,
        "badutf8",
        b"\xff\xfe\xfd",
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="not valid UTF-8"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("empty_meta", ["", "   \n\t  "])
def test_empty_meta_raises(tmp_path: Path, empty_meta: str):
    meta_path, _ = _write_recording(
        tmp_path,
        "emptymeta",
        empty_meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="metadata file is empty"):
        read_sigmf(meta_path)


def test_empty_data_raises(tmp_path: Path):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 100.0}}
    meta_path, _ = _write_recording(tmp_path, "emptydata", meta, b"")
    with pytest.raises(ValueError, match="data file is empty"):
        read_sigmf(meta_path)


def test_broken_json_raises(tmp_path: Path):
    meta_path, _ = _write_recording(
        tmp_path,
        "broken",
        "{not valid json",
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="not valid JSON"):
        read_sigmf(meta_path)


def test_non_object_json_raises(tmp_path: Path):
    meta_path, _ = _write_recording(
        tmp_path,
        "listjson",
        "[1, 2, 3]",
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="JSON object"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("meta", [{}, {"global": "not-a-dict"}])
def test_missing_or_invalid_global_raises(tmp_path: Path, meta: dict):
    meta_path, _ = _write_recording(
        tmp_path,
        "badglobal",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="valid 'global' object"):
        read_sigmf(meta_path)


def test_missing_datatype_raises(tmp_path: Path):
    meta = {"global": {"core:sample_rate": 1000.0}}
    meta_path, _ = _write_recording(
        tmp_path,
        "nodatatype",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="missing 'core:datatype'"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("datatype", ["ci8", "cf32_be", "rf32_le", 123, None])
def test_unsupported_datatype_raises(tmp_path: Path, datatype):
    meta = {"global": {"core:datatype": datatype, "core:sample_rate": 1000.0}}
    meta_path, _ = _write_recording(
        tmp_path,
        "baddtype",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="Unsupported datatype"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("channels", [2, 4])
def test_multichannel_rejected(tmp_path: Path, channels: int):
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 1000.0,
            "core:num_channels": channels,
        }
    }
    meta_path, _ = _write_recording(
        tmp_path,
        "multich",
        meta,
        struct.pack("<4f", 0.0, 0.0, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="Multi-channel recordings are not supported"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("channels", [0, -1, 1.5, True, "1", None])
def test_invalid_num_channels_rejected(tmp_path: Path, channels):
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 1000.0,
            "core:num_channels": channels,
        }
    }
    meta_path, _ = _write_recording(
        tmp_path,
        "badch",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="Invalid 'core:num_channels'"):
        read_sigmf(meta_path)


def test_missing_sample_rate_raises(tmp_path: Path):
    meta = {"global": {"core:datatype": "cf32_le"}}
    meta_path, _ = _write_recording(
        tmp_path,
        "nosr",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="missing 'core:sample_rate'"):
        read_sigmf(meta_path)


@pytest.mark.parametrize(
    "sample_rate",
    [0, -100.0, True, False, "1000", None],
)
def test_invalid_sample_rate_raises(tmp_path: Path, sample_rate):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": sample_rate}}
    meta_path, _ = _write_recording(
        tmp_path,
        "badsr",
        meta,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="Invalid 'core:sample_rate'"):
        read_sigmf(meta_path)


@pytest.mark.parametrize("raw_sr", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_sample_rate_raises(tmp_path: Path, raw_sr: str):
    meta_text = f'{{"global": {{"core:datatype": "cf32_le", "core:sample_rate": {raw_sr}}}}}'
    meta_path, _ = _write_recording(
        tmp_path,
        "nonfinitesr",
        meta_text,
        struct.pack("<2f", 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="Invalid 'core:sample_rate'"):
        read_sigmf(meta_path)


@pytest.mark.parametrize(
    ("datatype", "raw"),
    [
        ("cf32_le", b"\x00" * 5),
        ("cf32_le", b"\x00" * 12),
        ("ci16_le", b"\x00" * 2),
        ("ci16_le", b"\x00" * 6),
    ],
)
def test_truncated_data_raises(tmp_path: Path, datatype: str, raw: bytes):
    meta = {"global": {"core:datatype": datatype, "core:sample_rate": 1000.0}}
    meta_path, _ = _write_recording(tmp_path, "trunc", meta, raw)
    with pytest.raises(ValueError, match="not a multiple of"):
        read_sigmf(meta_path)


@pytest.mark.parametrize(
    ("i_val", "q_val"),
    [
        (math.nan, 0.0),
        (0.0, math.nan),
        (math.inf, 0.0),
        (0.0, -math.inf),
    ],
)
def test_cf32_le_nan_or_inf_rejected(tmp_path: Path, i_val: float, q_val: float):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 1000.0}}
    raw = struct.pack("<2f", i_val, q_val)
    meta_path, _ = _write_recording(tmp_path, "nonfinite", meta, raw)
    with pytest.raises(ValueError, match="NaN or infinite"):
        read_sigmf(meta_path)
