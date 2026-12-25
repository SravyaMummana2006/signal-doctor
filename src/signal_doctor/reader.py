"""SigMF reader for single-channel cf32_le and ci16_le recordings."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_SIZES: dict[str, int] = {
    "cf32_le": 8,  # two little-endian float32 values (I, Q)
    "ci16_le": 4,  # two little-endian int16 values (I, Q)
}

INT16_SCALE = np.float32(32768.0)


@dataclass(frozen=True)
class SigMFRecording:
    """Decoded single-channel SigMF recording and basic metadata."""

    samples: np.ndarray
    sample_rate: float
    sample_count: int
    duration: float
    datatype: str


def _parse_metadata(meta_text: str) -> tuple[str, float]:
    """Validate SigMF metadata JSON and return (datatype, sample_rate)."""
    if not meta_text.strip():
        raise ValueError("SigMF metadata file is empty.")

    try:
        meta: Any = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"SigMF metadata is not valid JSON: {exc.msg}.") from exc

    if not isinstance(meta, dict):
        raise ValueError("SigMF metadata must be a JSON object.")

    global_section = meta.get("global")
    if not isinstance(global_section, dict):
        raise ValueError("SigMF metadata is missing a valid 'global' object.")

    if "core:datatype" not in global_section:
        raise ValueError("SigMF metadata is missing 'core:datatype'.")
    datatype = global_section["core:datatype"]
    if not isinstance(datatype, str) or datatype not in SAMPLE_SIZES:
        supported = ", ".join(sorted(SAMPLE_SIZES))
        raise ValueError(
            f"Unsupported datatype {datatype!r}. Supported datatypes: {supported}."
        )

    if "core:num_channels" in global_section:
        num_channels = global_section["core:num_channels"]
        if isinstance(num_channels, bool) or not isinstance(num_channels, int):
            raise ValueError(
                f"Invalid 'core:num_channels': {num_channels!r}. Must be the integer 1."
            )
        if num_channels < 1:
            raise ValueError(
                f"Invalid 'core:num_channels': {num_channels}. Must be at least 1."
            )
        if num_channels > 1:
            raise ValueError(
                f"Multi-channel recordings are not supported (found {num_channels} channels; only 1 channel is supported)."
            )

    if "core:sample_rate" not in global_section:
        raise ValueError("SigMF metadata is missing 'core:sample_rate'.")
    sample_rate = global_section["core:sample_rate"]
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, (int, float))
        or not math.isfinite(sample_rate)
        or sample_rate <= 0
    ):
        raise ValueError(
            f"Invalid 'core:sample_rate': {sample_rate!r}. Must be a positive finite number."
        )

    return datatype, float(sample_rate)


def _decode_samples(datatype: str, data_bytes: bytes) -> np.ndarray:
    """Decode raw SigMF bytes into a complex64 NumPy array."""
    if not data_bytes:
        raise ValueError("SigMF data file is empty.")

    sample_size = SAMPLE_SIZES[datatype]
    if len(data_bytes) % sample_size != 0:
        raise ValueError(
            f"SigMF data length ({len(data_bytes)} bytes) is not a multiple of "
            f"{sample_size} bytes for '{datatype}'."
        )

    if datatype == "cf32_le":
        samples = np.frombuffer(data_bytes, dtype="<c8").copy()
        if not np.all(np.isfinite(samples)):
            raise ValueError("SigMF data contains NaN or infinite sample values.")
        return samples

    if datatype == "ci16_le":
        iq = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / INT16_SCALE
        samples = np.empty(iq.size // 2, dtype=np.complex64)
        samples.real = iq[0::2]
        samples.imag = iq[1::2]
        return samples

    raise ValueError(f"Unsupported datatype {datatype!r}.")


def read_sigmf_bytes(meta_text: str, data_bytes: bytes) -> SigMFRecording:
    """Read a SigMF recording from metadata text and raw data bytes.

    Shared by both the CLI (via read_sigmf) and the browser Pyodide UI.
    """
    datatype, sample_rate = _parse_metadata(meta_text)
    samples = _decode_samples(datatype, data_bytes)
    sample_count = int(samples.shape[0])
    duration = sample_count / sample_rate
    return SigMFRecording(
        samples=samples,
        sample_rate=sample_rate,
        sample_count=sample_count,
        duration=duration,
        datatype=datatype,
    )


def _resolve_pair(path: Path) -> tuple[Path, Path]:
    """Resolve matching (.sigmf-meta, .sigmf-data) paths from either file."""
    name = path.name
    if name.endswith(".sigmf-meta"):
        stem = name[: -len(".sigmf-meta")]
        return path, path.with_name(f"{stem}.sigmf-data")
    if name.endswith(".sigmf-data"):
        stem = name[: -len(".sigmf-data")]
        return path.with_name(f"{stem}.sigmf-meta"), path
    raise ValueError(
        f"Expected a .sigmf-meta or .sigmf-data file, got: {path.name!r}."
    )


def read_sigmf(path: str | Path) -> SigMFRecording:
    """Read a SigMF recording given the path to its .sigmf-meta or .sigmf-data file."""
    meta_path, data_path = _resolve_pair(Path(path))

    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing SigMF metadata file: {meta_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing SigMF data file: {data_path}")

    try:
        meta_text = meta_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"SigMF metadata file is not valid UTF-8: {meta_path}") from exc

    data_bytes = data_path.read_bytes()
    return read_sigmf_bytes(meta_text, data_bytes)
