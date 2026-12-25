import json
from pathlib import Path
import struct

import pytest

from signal_doctor.cli import main


def _write_recording(
    tmp_path: Path,
    name: str,
    meta: dict | str,
    data: bytes,
) -> tuple[Path, Path]:
    meta_path = tmp_path / f"{name}.sigmf-meta"
    data_path = tmp_path / f"{name}.sigmf-data"
    if isinstance(meta, dict):
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    else:
        meta_path.write_text(meta, encoding="utf-8")
    data_path.write_bytes(data)
    return meta_path, data_path


def test_cli_valid_cf32_le(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 4.0}}
    raw = struct.pack("<6f", 1.0, -2.0, 0.5, 0.25, -0.75, 0.0)
    meta_path, _ = _write_recording(tmp_path, "tone", meta, raw)

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.startswith("Samples: 3\nSample rate: 4.0 Hz\nDuration: 0.75 s\n")
    assert "Clipping: can't tell" in captured.out
    assert "DC offset: can't tell" in captured.out


def test_cli_valid_ci16_le_via_data_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    meta = {"global": {"core:datatype": "ci16_le", "core:sample_rate": 10.0}}
    raw = struct.pack("<4h", -32768, 32767, 0, 16384)
    _, data_path = _write_recording(tmp_path, "int16", meta, raw)

    exit_code = main([str(data_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.startswith("Samples: 2\nSample rate: 10.0 Hz\nDuration: 0.2 s\n")
    assert "Clipping: can't tell" in captured.out
    assert "DC offset: can't tell" in captured.out


def test_cli_reports_detected_faults_and_fixes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    from signal_doctor.samples import generate_sample_sigmf

    meta_text, data_bytes = generate_sample_sigmf("clipped")
    meta_path = tmp_path / "clipped.sigmf-meta"
    data_path = tmp_path / "clipped.sigmf-data"
    meta_path.write_text(meta_text, encoding="utf-8")
    data_path.write_bytes(data_bytes)

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "Samples: 4096" in captured.out
    assert "Clipping: detected" in captured.out
    assert "Fix: Lower receiver gain" in captured.out
    assert "DC offset: not detected" in captured.out


def test_cli_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    missing = tmp_path / "does_not_exist.sigmf-meta"

    exit_code = main([str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: Missing SigMF metadata file:")
    assert "Traceback" not in captured.err


def test_cli_empty_meta_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    meta_path, _ = _write_recording(
        tmp_path,
        "empty_meta",
        "",
        struct.pack("<2f", 0.0, 0.0),
    )

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Error: SigMF metadata file is empty.\n"
    assert "Traceback" not in captured.err


def test_cli_empty_data_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 100.0}}
    meta_path, _ = _write_recording(tmp_path, "empty_data", meta, b"")

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err == "Error: SigMF data file is empty.\n"
    assert "Traceback" not in captured.err


def test_cli_broken_json_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    meta_path, _ = _write_recording(
        tmp_path,
        "broken",
        "{bad json",
        struct.pack("<2f", 0.0, 0.0),
    )

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: SigMF metadata is not valid JSON:")
    assert "Traceback" not in captured.err


def test_cli_truncated_data_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 100.0}}
    meta_path, _ = _write_recording(tmp_path, "trunc", meta, b"\x00" * 5)

    exit_code = main([str(meta_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "not a multiple of 8 bytes" in captured.err
    assert "Traceback" not in captured.err
