#!/usr/bin/env python3
"""Validate BCIC IV-2a originalData folder completeness."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../bci42a/originalData"),
        help="Path to BCIC originalData folder",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.exists():
        print(f"ERROR: data dir not found: {data_dir}")
        return 1

    gdf = sorted(data_dir.glob("*.gdf"))
    mat = sorted(data_dir.glob("*.mat"))

    print(f"BCIC folder: {data_dir}")
    print(f".gdf count: {len(gdf)}")
    print(f".mat count: {len(mat)}")

    if len(gdf) == 18 and len(mat) == 18:
        print("OK: expected BCIC file counts present (18 gdf + 18 mat)")
        return 0

    print("WARNING: expected counts are 18 gdf + 18 mat")
    print("Please verify manual download/extraction from bbci.de")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
