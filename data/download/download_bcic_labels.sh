#!/usr/bin/env bash
set -euo pipefail

# Download BCIC IV-2a evaluation labels (true_labels.zip)
# Source: http://bbci.de/competition/iv/results/ds2a/true_labels.zip
#
# Usage:
#   bash download_bcic_labels.sh [OUT_DIR] [--extract]
#
# Examples:
#   bash download_bcic_labels.sh ../bci42a/originalData
#   bash download_bcic_labels.sh ../bci42a/originalData --extract

OUT_DIR="${1:-$(pwd)}"
EXTRACT_FLAG="${2:-}"
URL="http://bbci.de/competition/iv/results/ds2a/true_labels.zip"
ZIP_PATH="${OUT_DIR}/bci_data_2a_label.zip"

mkdir -p "${OUT_DIR}"

echo "Downloading BCIC labels from: ${URL}"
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
