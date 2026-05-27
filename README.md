# Conformal-BCI

Conformal prediction + selective gating for motor-imagery EEG classifiers. Trains a deep CNN on Session 1, calibrates a conformal/selective gate, and reports decision-rate / accuracy-conditioned-on-decision on Session 2 across three calibration strategies.

![Pipeline](docs/pipeline.png)

The gating layer wraps the base classifier with either a conformal predictor (THR, RAPS) or a Chow-style selective predictor. Each decision is either **decisive** (singleton prediction set) or **abstain** (empty / multi-label set).

## Datasets

| Dataset | Subjects | Trials / session | Sessions | Source |
|---|---|---|---|---|
| BCIC IV-2a | 9 | 288 | 2 | [bbci.de/competition/iv](http://www.bbci.de/competition/iv/) |
| OpenBMI (Korea) | 54 | 200 | 2 | [GigaDB 10.5524/100542](http://gigadb.org/dataset/100542) |

Download helpers and validation scripts live in [data/download/](data/download/) — see its README for direct-download URLs, Kaggle mirror, and layout normalization.

## Environment

Pinned package versions are in [requirements.txt](https://github.com/xingsixue123/Conformal-BCI/blob/main/requirements.txt) (Python 3.8, PyTorch 2.4.1 + CUDA 11.8). Set up with conda:

```bash
conda create -n CNN python=3.8 -y
conda activate CNN
pip install -r requirements.txt
```

## Quick start

```bash
conda activate CNN
bash run_all.sh
```

This runs both training pipelines in sequence (Korea ~hours, BCIC ~hours, GPU 0) and writes logs under `outputs/logs/`. Parse / stats / compare stages are intentionally **not** run by `run_all.sh`.


Equivalent manual commands:

```bash
conda run -n CNN --no-capture-output python -W ignore \
    code/conformal/ho_train_korea_62.py 1 deepConvNet 1

conda run -n CNN --no-capture-output python -W ignore \
    code/conformal/ho_train_bcic.py 0 deepConvNet 1
```


## Expected output

After a full run:

```
outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib1/
outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calib2/
outputs/logs/deepconvnet/bcic/4_quantile_cross_session_calibmix/
outputs/logs/deepconvnet/bcic/4_quantile_within_session1/
outputs/logs/deepconvnet/bcic/4_quantile_within_session2/
outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib1/
outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calib2/
outputs/logs/deepconvnet/korea_erd_62ch/cross_session_calibmix/
outputs/logs/deepconvnet/korea_erd_62ch/within_session1/
outputs/logs/deepconvnet/korea_erd_62ch/within_session2/
```

Each directory contains one log file per CP method: `thr.log`, `raps.log`, `raps_opti.log`, `chow.log`.

## Repository layout

```
conformal_bci/
├── README.md
├── run_all.sh                 # one-shot driver (Korea + BCIC)
├── requirements.txt
├── reproduce_spec.yaml        # seeds + tolerances for reproduction
├── docs/
│   └── pipeline.png
├── code/
│   ├── conformal/
│   │   ├── ho_train_bcic.py        # BCIC entry point
│   │   ├── ho_train_korea_62.py    # OpenBMI entry point
│   │   ├── cp_utils.py             # THR / RAPS / RAPS-Opt / Chow + F0.5
│   │   ├── training_utils.py
│   │   └── training_utils_62.py
│   ├── centralRepo/                # shared model + data modules
│   │   ├── baseModel.py
│   │   ├── networks.py             # deepConvNet et al.
│   │   ├── eegDataset.py
│   │   ├── transforms.py
│   │   ├── saveData.py             # BCIC loader
│   │   └── saveData_62_channel.py  # OpenBMI loader
│   ├── parse_log_bcic.py           # log → CSV
│   ├── parse_logs_korea.py
│   ├── dump_decision_stats.py
│   └── paired_stats_decision_distribution{,2}.py
├── data/
│   └── download/                   # dataset acquisition scripts
├── reference/                      # reference CSVs for validation
└── outputs/                        # generated at runtime
```

## Notes

- Training uses a single GPU (NVIDIA RTX A6000 in the reference environment).
- OpenBMI raw data (~61 GB)
