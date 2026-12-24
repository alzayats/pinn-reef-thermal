# Code for the Coral Reefs manuscript

Code for *Depth-Resolved Coral Reef Thermal Fields from Satellite SST and Sparse In-Situ Loggers Using Physics-Informed Neural Networks* (Saleh and Rahimi Azghadi), in revision at *Coral Reefs*.

`run_all.sh` goes from the downloaded data to every number, table and figure of the paper. A full rerun reproduced the saved results exactly on the same computer (about 20 minutes, RTX 4090).

## Results included here

`results/` holds the final test scores (`FINAL_scores.txt`), the values behind each figure and table (`.csv`, `.txt`) and the figures (`paper_figures/`).

## Data (not included, except AIMS deployment details)

| Data | Source | Folder | How |
|---|---|---|---|
| Loggers, Davies, Kelso, Myrmidon and Rib | [AIMS](https://doi.org/10.25845/5b4eb0f9bb848) | `data/ALZ/` | download the CSV files from the [Time Series Explorer](https://apps.aims.gov.au/ts-explorer/) |
| Loggers, other 16 reefs | AIMS | `data/new_reefs/hourly/` | `exp35_hourly.py`; needs a free AIMS API key saved in `~/.aims_api_key` |
| Satellite temperature and heat stress | NOAA Coral Reef Watch v3.1 | `data/crw_full/`, `data/new_reefs/` | `exp18_download_crw.py`; `exp35_download.py sat` |
| Weather | ERA5 through [Open-Meteo](https://open-meteo.com) | `outputs/exp29/era5/`, `data/new_reefs/` | `exp29_download_era5.py`; `exp35_download.py era5` |

`exp35_check.py` compares the downloaded hourly data with the daily means published by AIMS; it needs `exp35_download.py daily` first.

## Running

```bash
conda create -n reef python=3.11 numpy pandas scipy scikit-learn matplotlib cartopy requests
conda activate reef
pip install torch
./run_all.sh
```

| Step | Scripts |
|---|---|
| Central reefs: hourly data and checks | `exp17_build_daily`, `exp20_qc_and_empirical`, `exp21_sensitivity` |
| Hidden-logger tests | `exp36_data`, `exp37_grids` |
| Model (PINN) and its development | `exp28_model`, `exp36_model`, `exp36_run` |
| Final test on seven reefs | `exp37_final`, `exp37_score` |
| Measured results | `exp39_bleaching_depth`, `exp40_robust`, `exp41_numbers` |
| Figures and tables | `exp42_figures`, `exp43_tables` |

The seven test reefs were scored once, after all choices were fixed. Scores of a changed model on the same reefs are no longer an independent test.
