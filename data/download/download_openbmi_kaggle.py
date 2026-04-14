#!/usr/bin/env python3
"""Download OpenBMI/Korea dataset from Kaggle mirror using kagglehub.

Dataset: imaginer369/openbmi-dataset
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="imaginer369/openbmi-dataset",
        help="Kaggle dataset id",
    )
    parser.add_argument(
        "--link-to",
        type=Path,
        default=None,
        help="Optional symlink destination (e.g., ../korea/originalData)",
    )
    args = parser.parse_args()

    try:
        import kagglehub
    except Exception as e:
        print("ERROR: kagglehub is required. Install with: pip install kagglehub")
        print(f"Import error: {e}")
        return 1

    print(f"Downloading dataset: {args.dataset}")
    cache_path = Path(kagglehub.dataset_download(args.dataset)).expanduser().resolve()
    print(f"Downloaded/cached at: {cache_path}")

    if args.link_to is not None:
        dst = args.link_to.expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() or dst.is_symlink():
            if dst.is_symlink():
                dst.unlink()
            else:
                print(f"ERROR: destination exists and is not a symlink: {dst}")
                print("Please remove/rename it first, then rerun.")
                return 2

        os.symlink(cache_path, dst, target_is_directory=True)
        print(f"Symlink created: {dst} -> {cache_path}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
