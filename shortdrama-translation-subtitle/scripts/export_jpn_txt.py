"""Export or byte-verify a Japanese timestamp/text prompt file for every SRT."""
import argparse
from pathlib import Path
import sys

from srt_utils import cli, discover, read_srt, write_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpn", required=True, type=Path, help="Japanese SRT file or directory")
    parser.add_argument("--out", required=True, type=Path, help="Dedicated TXT directory")
    parser.add_argument("--verify", action="store_true", help="Read-only check, exit 1 on any difference")
    args = parser.parse_args()
    sources = discover(args.jpn, ".srt")
    changed, errors = 0, []
    expected = set()
    for path in sources.values():
        dest = args.out / (path.stem + ".txt")
        expected.add(dest)
        data = "".join(f"{cue.timestamp}\n{cue.text}\n" for cue in read_srt(path)).encode("utf-8")
        current = dest.read_bytes() if dest.is_file() else None
        if current != data:
            if args.verify:
                errors.append(f"Missing or different: {dest}")
            else:
                write_bytes(dest, data)
                changed += 1
                if dest.read_bytes() != data:
                    errors.append(f"Readback mismatch: {dest}")
    if args.jpn.is_dir():
        errors.extend(f"Unexpected TXT: {p}" for p in sorted(args.out.glob("*.txt")) if p not in expected)
    for error in errors:
        print(error, file=sys.stderr)
    print(f"{len(expected)} expected, {changed} updated, {len(errors)} mismatches")
    return int(bool(errors))


if __name__ == "__main__":
    cli(main)
