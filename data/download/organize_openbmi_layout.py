#!/usr/bin/env python3
"""Normalize OpenBMI filenames into session/subject folder layout.

Input filename pattern expected:
  sess01_subj01_EEG_MI.mat

Output layout:
  session1/s1/EEG_MI.mat
  session2/s1/EEG_MI.mat
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

PATTERN = re.compile(r"sess(\d+)_subj(\d+)_EEG_MI\.mat$", re.IGNORECASE)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Input folder with source .mat files")
    parser.add_argument("--output", type=Path, required=True, help="Output folder root")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--copy", action="store_true", help="Copy files")
    mode.add_argument("--move", action="store_true", help="Move files")
    parser.add_argument("--dry-run", action="store_true", help="Only print operations")
    args = parser.parse_args()

    src = args.input.expanduser().resolve()
    dst_root = args.output.expanduser().resolve()

    if not src.exists():
        print(f"ERROR: input folder not found: {src}")
        return 1

    files = sorted([p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".mat"])
    matched = 0

    for f in files:
        m = PATTERN.match(f.name)
        if not m:
            continue

        sess = int(m.group(1))
        subj = int(m.group(2))

        dest_dir = dst_root / f"session{sess}" / f"s{subj}"
        dest_file = dest_dir / "EEG_MI.mat"

        matched += 1
        if args.dry_run:
            print(f"[dry-run] {f} -> {dest_file}")
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        if args.copy:
            shutil.copy2(f, dest_file)
            print(f"[copy] {f.name} -> {dest_file}")
        else:
            shutil.move(str(f), str(dest_file))
            print(f"[move] {f.name} -> {dest_file}")

    print(f"Matched files: {matched}")
    if matched == 0:
        print("No files matched pattern: sessXX_subjXX_EEG_MI.mat")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
