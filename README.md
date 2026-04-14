# conformal_bci — Standalone Training Pipeline

## Overview

This repository keeps the conformal BCI pipeline runnable in a standalone way.

To download both datasets, see `data/download/`.

Current default behavior is **training-only**:
- run Korea + BCIC training
- stop after training logs are generated
- do **not** run parse/stats/compare stages automatically

## Environment

Conda environment: `CNN`

## One-Command Run (Training-Only)

```bash
cd /home/xing/project/bci/dl/reproduce/conformal_bci
conda activate CNN
bash run_all.sh
```

Equivalent manual commands:

```bash
conda run -n CNN --no-capture-output python -W ignore \
    code/conformal/ho_train_korea_62.py 1 deepConvNet 1

conda run -n CNN --no-capture-output python -W ignore \
    code/conformal/ho_train_bcic.py 0 deepConvNet 1
```

## Expected Output Folders

After training, these folders should exist:

- `outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib1`
- `outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib2`
- `outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calibmix`
- `outputs/logs/deepconvnet/bcic/4_quantile_within_session1`
- `outputs/logs/deepconvnet/bcic/4_quantile_within_session2`
- `outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib1`
- `outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib2`
- `outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calibmix`
- `outputs/logs/deepconvnet/korea_erd_62ch/within_session1`
- `outputs/logs/deepconvnet/korea_erd_62ch/within_session2`

## Directory Structure

```
conformal_bci/
├── README.md
├── run_all.sh
├── requirements.txt
├── reproduce_spec.yaml
├── run.log
├── status/
├── data/
├── code/
│   ├── conformal/            # training scripts + CP utils
│   ├── centralRepo/          # shared modules
│   ├── parse_logs_korea.py
│   ├── parse_log_bcic.py
│   ├── dump_decision_stats.py
│   ├── paired_stats_decision_distribution.py
│   └── paired_stats_decision_distribution2.py
├── reference/
└── outputs/
```

## Notes

- Parse/stats/compare scripts are kept in-repo, but not run by `run_all.sh`.
- Korea raw data is symlinked (~61G), never copied.
- Training uses GPU 0 (NVIDIA RTX A5000).
- Dataset download instructions and helper scripts are in `data/download/README.md`.
