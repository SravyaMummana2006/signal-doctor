"""Command-line interface for Signal Doctor."""

import argparse
import sys

from signal_doctor.reader import read_sigmf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="signal-doctor",
        description="Read a SigMF radio recording and print basic summary info.",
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
    return 0
