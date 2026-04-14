# Dataset download helpers (BCIC + OpenBMI/Korea)

This folder adapts the available dataset acquisition methods into one place for `conformal_bci`.

## 1) BCIC (BCI Competition IV-2a)

### Method A: official competition pages

- http://www.bbci.de/competition/iv/
- http://bbci.de/competition/iv/download

### Method B: direct BCIC 2a GDF archive (public download page link)

Direct link discovered from the competition download page:

- `https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip`

Script:

- `download_bcic_2a_gdf.sh`

Run examples:

- `bash download_bcic_2a_gdf.sh ../bci42a/originalData`
- `bash download_bcic_2a_gdf.sh ../bci42a/originalData --extract`

### Labels helper script

Use this script to fetch the test labels zip:

- source: `http://bbci.de/competition/iv/results/ds2a/true_labels.zip`
- script: `download_bcic_labels.sh`

Run examples:

- `bash download_bcic_labels.sh ../bci42a/originalData`
- `bash download_bcic_labels.sh ../bci42a/originalData --extract`

### Note on full FBCNet format

FBCNet expects BCIC files in `originalData` with the classic 18 `.gdf` + 18 `.mat` layout.
If your direct download path does not produce all expected `.mat` label files, use the official competition instructions/registration flow to complete the missing files.

Expected destination for extracted files:

- `../bci42a/originalData`

Expected file count after manual download + extraction:

- `18` `.gdf` files
- `18` `.mat` files

### Validate BCIC folder

Use:

- `python verify_bcic_dataset.py --data-dir ../bci42a/originalData`

---

## 2) OpenBMI / Korea MI (10.5524/100542)

### Method A (your custom path): Kaggle mirror

Script:

- `download_openbmi_kaggle.py`

It downloads Kaggle dataset:

- `imaginer369/openbmi-dataset`

Run examples:

- `python download_openbmi_kaggle.py`
- `python download_openbmi_kaggle.py --link-to ../korea/originalData`

### Method B (your custom path): direct GigaDB/Wasabi HTTPS

Script:

- `download_openbmi_gigadb.sh`

Uses base URL:

- `https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542`

Run examples:

- `bash download_openbmi_gigadb.sh ../korea/originalData`
- `bash download_openbmi_gigadb.sh ../korea/originalData 1 54`

### Optional layout normalization

If downloaded files are flat with names like `sess01_subj01_EEG_MI.mat`, normalize to:

- `session1/s1/EEG_MI.mat`
- `session2/s1/EEG_MI.mat`

Script:

- `organize_openbmi_layout.py`

Run examples:

- `python organize_openbmi_layout.py --input /path/to/files --output ../korea/originalData --copy`
- `python organize_openbmi_layout.py --input /path/to/files --output ../korea/originalData --move`

---

## Legacy internal FTP note

Original FBCNet internal downloader (`codes/centralRepo/saveData.py`) uses FTP:

- `ftp://parrot.genomics.cn/gigadb/pub/10.5524/100001_101000/100542/`

In many environments this endpoint is not reachable now (timeouts). The scripts in this folder provide practical alternatives.
