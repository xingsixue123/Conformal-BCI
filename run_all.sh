#!/bin/bash
# run_all.sh — Training-only pipeline script
# Usage: cd conformal_bci && conda activate CNN && bash run_all.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGFILE="$SCRIPT_DIR/run.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M')] $*" | tee -a "$LOGFILE"
}

log "=== STAGE 2: Training (stop after logs) ==="

log "Starting Korea training..."
conda run -n CNN --no-capture-output python -W ignore \
    "$SCRIPT_DIR/code/conformal/ho_train_korea_62.py" 1 deepConvNet 1
log "Korea training DONE"

log "Starting BCIC training..."
conda run -n CNN --no-capture-output python -W ignore \
    "$SCRIPT_DIR/code/conformal/ho_train_bcic.py" 0 deepConvNet 1
log "BCIC training DONE"

log "=== TRAINING COMPLETE ==="
log "Stopping before parse/stats/compare by design."
log "Expected BCIC log folders:"
log "  outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib1"
log "  outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib2"
log "  outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calibmix"
log "  outputs/logs/deepconvnet/bcic/4_quantile_within_session1"
log "  outputs/logs/deepconvnet/bcic/4_quantile_within_session2"
log "Expected OpenBMI/Korea log folders:"
log "  outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib1"
log "  outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib2"
log "  outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calibmix"
log "  outputs/logs/deepconvnet/korea_erd_62ch/within_session1"
log "  outputs/logs/deepconvnet/korea_erd_62ch/within_session2"
