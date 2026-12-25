"""Signal fault detectors operating solely on decoded I/Q sample arrays."""

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

MIN_SAMPLES = 64
MIN_AMPLITUDE_LEVELS = 8
MAX_DISCRETE_LEVELS_WITH_GAP = 32
CLIP_RAIL_FRACTION = 0.005
CLIP_MIN_RAIL_COUNT = 4
CLIP_RAIL_TOL_RATIO = 1e-4
CLIP_BAND_RATIO = 0.02
CLIP_EXCESS_FACTOR = 1.5
DC_MIN_RATIO = 0.05
DC_CONFIDENCE_SIGMA = 4.0
DC_BLOCK_COUNT = 16

CLIPPING_FIX = (
    "Lower receiver gain (or transmit drive level) and re-record so peaks "
    "stay well below the full-scale limit."
)
DC_OFFSET_FIX = (
    "Subtract the complex mean (or enable DC-offset removal / high-pass "
    "filtering in your receiver) before demodulating."
)


@dataclass(frozen=True)
class CheckResult:
    """Result from a single signal-quality check."""

    name: str
    status: str  # "detected", "not_detected", "cant_tell"
    label: str  # Short human-readable status text
    measured: str
    value: float | None
    fix: str
    evidence: dict[str, Any] = field(default_factory=dict)


def _format_rail(rail: dict[str, Any]) -> str:
    sign = "+" if rail["side"] == "pos" else "-"
    return f"{rail['channel']}{sign}={rail['level']:+.3f}"


def detect_clipping(samples: np.ndarray) -> CheckResult:
    """Detect hard amplitude clipping independently on each I/Q rail.

    Checks all four rails (I+, I-, Q+, Q-) separately so one-sided clipping
    or clipping on a quieter channel is still caught.

    Limits:
    - Noiseless discrete constellations (such as 256-QAM) or perfectly periodic
      tones can mimic or pile up on the peak; discrete signals with an empty
      gap below the peak return "can't tell".
    - Because the rail tolerance is 1e-4 * channel_peak, noise added after
      clipping (>= ~1e-4 * peak) smears the rail and will be missed — hence
      the non-detection label is "no hard clipping found".
    """
    n = int(samples.size)
    if n < MIN_SAMPLES:
        return CheckResult(
            name="clipping",
            status="cant_tell",
            label="can't tell",
            measured=f"only {n} samples (need at least {MIN_SAMPLES})",
            value=None,
            fix="",
        )

    i_vals = np.asarray(samples.real, dtype=np.float64)
    q_vals = np.asarray(samples.imag, dtype=np.float64)
    all_vals = np.concatenate((i_vals, q_vals))
    peak = float(np.max(np.abs(all_vals)))

    if peak == 0.0 or not math.isfinite(peak):
        return CheckResult(
            name="clipping",
            status="cant_tell",
            label="can't tell",
            measured="signal is all zeros",
            value=None,
            fix="",
        )

    abs_levels = np.unique(np.round(np.abs(all_vals) / peak, 4))
    if abs_levels.size < MIN_AMPLITUDE_LEVELS:
        return CheckResult(
            name="clipping",
            status="cant_tell",
            label="can't tell",
            measured=(
                f"only {int(abs_levels.size)} distinct amplitude levels "
                "(could be constant or noiseless discrete signal)"
            ),
            value=None,
            fix="",
        )

    min_count = max(CLIP_MIN_RAIL_COUNT, int(math.ceil(CLIP_RAIL_FRACTION * n)))
    flagged_rails: list[dict[str, Any]] = []
    clipped_mask = np.zeros(n, dtype=bool)
    ambiguous_discrete_gap = False

    for ch_name, ch_vals in (("I", i_vals), ("Q", q_vals)):
        ch_peak = float(np.max(np.abs(ch_vals)))
        if ch_peak == 0.0:
            continue

        ch_levels = np.unique(np.round(np.abs(ch_vals) / ch_peak, 4))
        tol = CLIP_RAIL_TOL_RATIO * ch_peak
        band = CLIP_BAND_RATIO * ch_peak

        max_val = float(np.max(ch_vals))
        pos_hits = ch_vals >= (max_val - tol)
        pos_count = int(np.sum(pos_hits))
        pos_interior = int(
            np.sum((ch_vals < (max_val - tol)) & (ch_vals >= (max_val - band)))
        )
        if pos_count >= min_count:
            if pos_interior == 0 and ch_levels.size <= MAX_DISCRETE_LEVELS_WITH_GAP:
                ambiguous_discrete_gap = True
            elif pos_interior == 0 or pos_count >= CLIP_EXCESS_FACTOR * pos_interior:
                flagged_rails.append(
                    {"channel": ch_name, "side": "pos", "level": max_val, "count": pos_count}
                )
                clipped_mask |= pos_hits

        min_val = float(np.min(ch_vals))
        neg_hits = ch_vals <= (min_val + tol)
        neg_count = int(np.sum(neg_hits))
        neg_interior = int(
            np.sum((ch_vals > (min_val + tol)) & (ch_vals <= (min_val + band)))
        )
        if neg_count >= min_count:
            if neg_interior == 0 and ch_levels.size <= MAX_DISCRETE_LEVELS_WITH_GAP:
                ambiguous_discrete_gap = True
            elif neg_interior == 0 or neg_count >= CLIP_EXCESS_FACTOR * neg_interior:
                flagged_rails.append(
                    {"channel": ch_name, "side": "neg", "level": min_val, "count": neg_count}
                )
                clipped_mask |= neg_hits

    if not flagged_rails and ambiguous_discrete_gap:
        return CheckResult(
            name="clipping",
            status="cant_tell",
            label="can't tell",
            measured=(
                f"{int(abs_levels.size)} discrete amplitude levels with an empty gap "
                "below peak (cannot separate noiseless constellation from hard clipping)"
            ),
            value=None,
            fix="",
        )

    clipped_count = int(np.sum(clipped_mask))
    clipped_fraction = clipped_count / n

    if flagged_rails and clipped_fraction >= CLIP_RAIL_FRACTION:
        rail_desc = ", ".join(_format_rail(r) for r in flagged_rails)
        return CheckResult(
            name="clipping",
            status="detected",
            label="detected",
            measured=(
                f"{clipped_fraction * 100:.2f}% of samples ({clipped_count:,}) "
                f"pinned at {rail_desc}"
            ),
            value=clipped_fraction,
            fix=CLIPPING_FIX,
            evidence={
                "rails": flagged_rails,
                "clipped_indices": np.flatnonzero(clipped_mask).tolist(),
                "clipped_count": clipped_count,
            },
        )

    return CheckResult(
        name="clipping",
        status="not_detected",
        label="no hard clipping found",
        measured=f"{clipped_fraction * 100:.2f}% pinned (peak {peak:.3f})",
        value=clipped_fraction,
        fix="",
    )


def _block_mean_stderr(i_vals: np.ndarray, q_vals: np.ndarray) -> float:
    """Estimate standard error of the complex mean via non-overlapping block means.

    Accounts for autocorrelation in oversampled or filtered signals where
    neighboring samples are not statistically independent.
    """
    n = int(i_vals.size)
    k = DC_BLOCK_COUNT
    block_len = n // k
    usable = k * block_len

    i_blocks = i_vals[:usable].reshape(k, block_len).mean(axis=1)
    q_blocks = q_vals[:usable].reshape(k, block_len).mean(axis=1)

    se_i = float(np.std(i_blocks, ddof=1)) / math.sqrt(k)
    se_q = float(np.std(q_blocks, ddof=1)) / math.sqrt(k)
    return math.hypot(se_i, se_q)


def detect_dc_offset(samples: np.ndarray) -> CheckResult:
    """Detect constant complex DC offset relative to AC RMS from samples alone.

    Uses float64 accumulation and estimates mean uncertainty from 16
    non-overlapping block means so correlated / oversampled signals widen the
    uncertainty floor instead of triggering false alarms.

    Requires dc_ratio >= max(0.05, 4/sqrt(N), 4*se_block/ac_rms) to report
    "detected". Values >= 0.05 but below that floor return "can't tell".
    """
    n = int(samples.size)
    if n < MIN_SAMPLES:
        return CheckResult(
            name="dc_offset",
            status="cant_tell",
            label="can't tell",
            measured=f"only {n} samples (need at least {MIN_SAMPLES})",
            value=None,
            fix="",
        )

    i_vals = np.asarray(samples.real, dtype=np.float64)
    q_vals = np.asarray(samples.imag, dtype=np.float64)

    mean_i = float(np.mean(i_vals))
    mean_q = float(np.mean(q_vals))
    dc_mag = math.hypot(mean_i, mean_q)

    ac_rms = math.sqrt(float(np.mean((i_vals - mean_i) ** 2 + (q_vals - mean_q) ** 2)))
    if ac_rms == 0.0:
        if dc_mag == 0.0:
            return CheckResult(
                name="dc_offset",
                status="cant_tell",
                label="can't tell",
                measured="signal is all zeros",
                value=None,
                fix="",
            )
        return CheckResult(
            name="dc_offset",
            status="detected",
            label="detected",
            measured=f"pure constant DC ({mean_i:+.4f}{mean_q:+.4f}j, no AC variation)",
            value=None,
            fix=DC_OFFSET_FIX,
            evidence={"mean_i": mean_i, "mean_q": mean_q, "dc_mag": dc_mag},
        )

    dc_ratio = dc_mag / ac_rms
    indep_floor = DC_CONFIDENCE_SIGMA / math.sqrt(n)
    block_floor = DC_CONFIDENCE_SIGMA * _block_mean_stderr(i_vals, q_vals) / ac_rms
    detect_threshold = max(DC_MIN_RATIO, indep_floor, block_floor)

    floor_source = (
        f"block uncertainty {block_floor * 100:.1f}%"
        if block_floor > indep_floor
        else f"4/\u221aN floor {indep_floor * 100:.1f}%"
    )

    if dc_ratio >= detect_threshold:
        return CheckResult(
            name="dc_offset",
            status="detected",
            label="detected",
            measured=(
                f"{dc_ratio * 100:.1f}% of RMS "
                f"(mean {mean_i:+.4f}{mean_q:+.4f}j, threshold {detect_threshold * 100:.1f}%)"
            ),
            value=dc_ratio,
            fix=DC_OFFSET_FIX,
            evidence={"mean_i": mean_i, "mean_q": mean_q, "dc_mag": dc_mag},
        )

    if dc_ratio >= DC_MIN_RATIO:
        return CheckResult(
            name="dc_offset",
            status="cant_tell",
            label="can't tell",
            measured=(
                f"{dc_ratio * 100:.1f}% of RMS is above 5.0% "
                f"but below {floor_source}"
            ),
            value=dc_ratio,
            fix="",
            evidence={"mean_i": mean_i, "mean_q": mean_q, "dc_mag": dc_mag},
        )

    return CheckResult(
        name="dc_offset",
        status="not_detected",
        label="not detected",
        measured=(
            f"{dc_ratio * 100:.1f}% of RMS "
            f"(mean {mean_i:+.4f}{mean_q:+.4f}j, threshold {detect_threshold * 100:.1f}%)"
        ),
        value=dc_ratio,
        fix="",
        evidence={"mean_i": mean_i, "mean_q": mean_q, "dc_mag": dc_mag},
    )
