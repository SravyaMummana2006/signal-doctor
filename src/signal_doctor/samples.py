"""Deterministic synthetic SigMF sample recordings for Signal Doctor."""

import json

import numpy as np

DEFAULT_SEED = 42
SAMPLE_COUNT = 4096
SAMPLE_RATE = 100_000.0

SAMPLE_LABELS: dict[str, str] = {
    "clean_qpsk": "Clean QPSK",
    "clipped": "Clipped",
    "dc_offset": "DC offset",
}


def _make_qpsk(
    rng: np.random.Generator,
    count: int,
    level: float,
    noise_std: float,
) -> np.ndarray:
    """Generate unit-pattern QPSK symbols with complex Gaussian noise."""
    signs = np.array([-1.0, 1.0], dtype=np.float32)
    i_sym = rng.choice(signs, size=count) * np.float32(level)
    q_sym = rng.choice(signs, size=count) * np.float32(level)
    i_val = i_sym + rng.normal(0.0, noise_std, size=count).astype(np.float32)
    q_val = q_sym + rng.normal(0.0, noise_std, size=count).astype(np.float32)

    samples = np.empty(count, dtype=np.complex64)
    samples.real = i_val
    samples.imag = q_val
    return samples


def generate_sample_sigmf(name: str, seed: int = DEFAULT_SEED) -> tuple[str, bytes]:
    """Generate a deterministic (meta_text, data_bytes) cf32_le SigMF recording."""
    if name not in SAMPLE_LABELS:
        available = ", ".join(SAMPLE_LABELS)
        raise ValueError(f"Unknown sample {name!r}. Available samples: {available}.")

    rng = np.random.default_rng(seed)

    if name == "clean_qpsk":
        samples = _make_qpsk(rng, SAMPLE_COUNT, level=0.65, noise_std=0.06)
    elif name == "clipped":
        raw = _make_qpsk(rng, SAMPLE_COUNT, level=0.82, noise_std=0.14)
        samples = np.empty(SAMPLE_COUNT, dtype=np.complex64)
        samples.real = np.clip(raw.real, -0.75, 0.75)
        samples.imag = np.clip(raw.imag, -0.75, 0.75)
    elif name == "dc_offset":
        raw = _make_qpsk(rng, SAMPLE_COUNT, level=0.55, noise_std=0.055)
        samples = np.empty(SAMPLE_COUNT, dtype=np.complex64)
        samples.real = raw.real + np.float32(0.32)
        samples.imag = raw.imag + np.float32(0.24)
    else:
        raise ValueError(f"Unknown sample {name!r}.")

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": SAMPLE_RATE,
            "core:description": f"Synthetic {SAMPLE_LABELS[name]} sample (seed={seed})",
        }
    }
    data_bytes = np.ascontiguousarray(samples, dtype="<c8").tobytes()
    return json.dumps(meta), data_bytes
