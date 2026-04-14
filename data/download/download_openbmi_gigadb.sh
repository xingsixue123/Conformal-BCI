#!/usr/bin/env bash
set -euo pipefail

# Download OpenBMI/Korea EEG_MI.mat files directly from GigaDB/Wasabi mirror.
#
# Usage:
#   bash download_openbmi_gigadb.sh [OUT_DIR] [START_SUBJECT] [END_SUBJECT]
#
# Example:
#   bash download_openbmi_gigadb.sh ../korea/originalData 1 54

OUT_DIR="${1:-./korea_originalData}"
START_SUBJECT="${2:-1}"
END_SUBJECT="${3:-54}"

BASE_URL="https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542"

mkdir -p "${OUT_DIR}"

echo "Output directory: ${OUT_DIR}"
echo "Subjects: ${START_SUBJECT}..${END_SUBJECT}"

download_one() {
  local sess="$1"
  local subj="$2"

  local sess2
  local subj2
  sess2=$(printf "%02d" "${sess}")
  subj2=$(printf "%02d" "${subj}")

  local dest_dir="${OUT_DIR}/session${sess}/s${subj}"
  local dest_file="${dest_dir}/EEG_MI.mat"
  local url="${BASE_URL}/session${sess}/s${subj}/sess${sess2}_subj${subj2}_EEG_MI.mat"

  mkdir -p "${dest_dir}"

  if [[ -s "${dest_file}" ]]; then
    echo "[skip] session${sess} s${subj}: exists"
    return
  fi

  echo "[get ] session${sess} s${subj}: ${url}"
  wget --continue --tries=3 --timeout=30 --output-document "${dest_file}" "${url}"
}

for sess in 1 2; do
  for subj in $(seq "${START_SUBJECT}" "${END_SUBJECT}"); do
    download_one "${sess}" "${subj}"
  done
done

echo "Download finished."
