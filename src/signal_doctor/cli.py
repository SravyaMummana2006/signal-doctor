"""Command-line interface for Signal Doctor."""

import argparse
import sys

from signal_doctor.checks import detect_clipping, detect_dc_offset
from signal_doctor.reader import read_sigmf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="signal-doctor",
        description="Read a SigMF radio recording and run basic fault checks.",
    )
    parser.add_argument(
        "file",
        help="Path to a .sigmf-meta or .sigmf-data file.",
    )
    args = parser.parse_args(argv)

    try:
        recording = read_sigmf(args.file)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Samples: {recording.sample_count}")
    print(f"Sample rate: {recording.sample_rate} Hz")
    print(f"Duration: {recording.duration} s")

    for result in (
        detect_clipping(recording.samples),
        detect_dc_offset(recording.samples),
    ):
        title = "Clipping" if result.name == "clipping" else "DC offset"
        print(f"{title}: {result.label} ({result.measured})")
        if result.fix:
            print(f"  Fix: {result.fix}")

    return 0
