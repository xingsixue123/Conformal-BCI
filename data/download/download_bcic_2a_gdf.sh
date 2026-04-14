#!/usr/bin/env bash
set -euo pipefail

# Download BCIC IV-2a GDF archive from BCI Competition IV download page.
# URL (verified reachable):
#   https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip
#
# Usage:
#   bash download_bcic_2a_gdf.sh [OUT_DIR] [--extract]
#
# Example:
#   bash download_bcic_2a_gdf.sh ../bci42a/originalData --extract

OUT_DIR="${1:-$(pwd)}"
EXTRACT_FLAG="${2:-}"
URL="https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip"
ZIP_PATH="${OUT_DIR}/BCICIV_2a_gdf.zip"

mkdir -p "${OUT_DIR}"

echo "Downloading BCIC IV-2a GDF zip from: ${URL}"
echo "Saving to: ${ZIP_PATH}"
wget -O "${ZIP_PATH}" "${URL}"

echo "Download complete: ${ZIP_PATH}"

if [[ "${EXTRACT_FLAG}" == "--extract" ]]; then
  if command -v unzip >/dev/null 2>&1; then
    echo "Extracting zip into: ${OUT_DIR}"
    unzip -o "${ZIP_PATH}" -d "${OUT_DIR}"
    echo "Extraction complete"
  else
    echo "unzip is not installed; skipped extraction"
  fi
fi

echo "Done."
