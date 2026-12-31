# Code for the Coral Reefs manuscript

Code for *Depth-Resolved Coral Reef Thermal Fields from Satellite SST and Sparse In-Situ Loggers Using Physics-Informed Neural Networks* (Saleh and Rahimi Azghadi), in revision at *Coral Reefs*.

`run_all.sh` goes from the downloaded data to every number, table and figure of the paper. On 31 December 2026, a rerun with the stored test estimates (without training the models again) reproduced all tables and figures exactly on the same computer.

## Results included here

`results/` holds the final test scores (`FINAL_scores.txt`), the values behind the figures and tables (`.csv`, `.txt`) and the figures (`paper_figures/`, numbered as in the paper).

## Data (not included, except AIMS deployment details)

The data belong to the providers below. Please download them from the source, and check and cite each provider's terms.

Main analysis:

| Data | Source | Folder | How |
|---|---|---|---|
| Loggers, Davies, Kelso, Myrmidon and Rib | [AIMS](https://doi.org/10.25845/5b4eb0f9bb848) | `data/ALZ/` | download the CSV files from the [Time Series Explorer](https://apps.aims.gov.au/ts-explorer/) |
| Loggers, other 16 reefs | AIMS | `data/new_reefs/hourly/` | `exp35_hourly.py`; needs a free AIMS API key saved in `~/.aims_api_key` |
| Satellite temperature and heat stress | NOAA Coral Reef Watch v3.1 | `data/crw_full/`, `data/new_reefs/` | `exp18_download_crw.py`; `exp35_download.py sat` |
| Weather | ERA5 through [Open-Meteo](https://open-meteo.com) | `outputs/exp29/era5/`, `data/new_reefs/` | `exp29_download_era5.py`; `exp35_download.py era5` |

`exp35_check.py` compares the downloaded hourly data with the daily means published by AIMS; it needs `exp35_download.py daily` first.

Moorings, bleaching surveys and extra loggers, all under `data/depth_evidence/`:

| Data | Source | Folder | How |
|---|---|---|---|
| Moorings GBRMYR, GBRPPS, GBRHIN, GBRHIS, GBROTE, GBRCCH | IMOS, [Australian Ocean Data Network](https://portal.aodn.org.au) | `imos/` | gridded temperature product of each site, saved as `GBRMYR.nc` and so on |
| Satellite temperature at the moorings | NOAA Coral Reef Watch v3.1 | `sat/` | `exp46_download_sat.py`, after the mooring files |
| Loggers at the bleaching survey sites (EcoRRAP) | [AIMS](https://apps.aims.gov.au/metadata/view/778cc4e3-7979-4601-8fdf-772f345d8956) | `ecorrap/` | NetCDF files of Davies, Heron, Lizard, Moore and Pelorus |
| Bleaching by depth, 2022 | [Álvarez-Noriega et al. 2025](https://github.com/open-AIMS/2022-Bleaching-central-GBR) | `aims2022/` | `bleaching_data.csv` |
| Bleaching by depth, 2002 | [Muir et al. 2021](https://zenodo.org/records/6824099) | `muir2021/` | `Bleaching.data.GBR_Dryad.csv` |
| Aerial bleaching scores, 1998-2020 | [Hughes et al. 2021](https://doi.org/10.17632/tncdys47mh) | `hughes2021/` | unpack the archive so that its `data/` folder is inside |
| Loggers at 10 and 40 m, Great Detached and Tijou reefs | [Frade et al. 2018](https://github.com/pimbongaerts/monitoring) | `bongaerts/` | `gbr_grdet.csv`, `gbr_tijou.csv`; satellite data with `exp56_download.py` |

## Running

```bash
conda create -n reef python=3.11 numpy pandas scipy scikit-learn matplotlib cartopy shapely requests h5py
conda activate reef
pip install torch
./run_all.sh
```

`SKIP_MODEL=1 ./run_all.sh` skips training and uses estimates already in `outputs/exp37/`. Before running everything again, remove `outputs/exp36/` and `outputs/exp37/`: the scripts refuse to open or score the seven test reefs a second time.

| Step | Scripts |
|---|---|
| Central reefs: hourly data and checks | `exp17_build_daily`, `exp20_qc_and_empirical`, `exp21_sensitivity` |
| Hidden-logger tests | `exp36_data`, `exp37_grids` |
| Model (PINN) and its development | `exp28_model`, `exp36_model`, `exp36_run` |
| Final test on seven reefs | `exp37_final`, `exp37_score`, `exp53_test_by_setting`, `exp54_extra_numbers` |
| Temperature with depth, heat stress, wind | `exp39_bleaching_depth`, `exp40_robust`, `exp41_numbers`, `exp47_revision_numbers`, `exp48_site_stats`, `exp50_model_wind_tables` |
| Checks for logger offsets and satellite drift | `exp46_series_daily`, `exp46_winter_screen`, `exp46_satellite_years` |
| Moorings and 40 m loggers | `exp46_mmm`, `exp46_moorings`, `exp56_gbr40m` |
| Bleaching surveys | `exp46_ecorrap_daily`, `exp46_colocated`, `exp51_bleaching_2002`, `exp52_severity` |
| Figures and tables | `exp42_figures`, `exp43_tables`, `exp49_esm_tables`, `exp55_more_tables` |

The seven test reefs were scored once, after all choices were fixed. Scores of a changed model on the same reefs are no longer an independent test.
