#!/usr/bin/env bash
# From downloaded data to every number, table and figure of the paper. Needs a GPU for the "Final test" step. See README.md for the data.
set -euo pipefail
cd "$(dirname "$0")"; PY="${PYTHON:-python} -W ignore"; O=outputs/exp46
mkdir -p outputs/{exp17,exp20,exp36,exp37,exp39,exp46,figures,tables}
echo "1 Central reefs: hourly data and checks"
$PY scripts/exp17_build_daily.py; $PY scripts/exp20_qc_and_empirical.py > outputs/exp20_log.txt; $PY scripts/exp21_sensitivity.py > outputs/exp21_log.txt
echo "2 Hidden-logger tests: 13 development reefs, 7 test reefs"
$PY scripts/exp36_data.py dev > outputs/exp36_dev_log.txt; $PY scripts/exp36_data.py LOCKED > outputs/exp36_test_log.txt; $PY scripts/exp37_grids.py
if [ -z "${SKIP_MODEL:-}" ]; then
echo "3 Final test"
for m in ridge trees pinn_old pinn_all current net_old net_all; do $PY scripts/exp37_final.py $m FINAL; done
$PY scripts/exp37_score.py FINAL > outputs/exp37/FINAL_scores.txt
fi
echo "4 Measured results at the 20 reefs"
$PY scripts/exp39_bleaching_depth.py > outputs/exp39/result.txt; $PY scripts/exp40_robust.py > outputs/exp39/robust.txt; $PY scripts/exp41_numbers.py > outputs/exp39/numbers.txt
$PY scripts/exp47_revision_numbers.py B > $O/rev_B.txt; $PY scripts/exp48_site_stats.py > $O/site_stats.txt
$PY scripts/exp47_revision_numbers.py A > $O/rev_A.txt; $PY scripts/exp47_revision_numbers.py C > $O/rev_C.txt
for k in model water table more; do $PY scripts/exp50_model_wind_tables.py $k > $O/checks_$k.txt; done
$PY scripts/exp46_series_daily.py > /dev/null; $PY scripts/exp46_winter_screen.py > $O/winter_screen.txt; $PY scripts/exp46_satellite_years.py > $O/satellite_years.txt
$PY scripts/exp53_test_by_setting.py > $O/test_by_setting.txt; $PY scripts/exp54_extra_numbers.py > $O/extra_numbers.txt
echo "5 Moorings, bleaching surveys and 40 m loggers"
$PY scripts/exp46_mmm.py > /dev/null; $PY scripts/exp46_moorings.py > $O/moorings.txt; $PY scripts/exp46_ecorrap_daily.py; $PY scripts/exp46_colocated.py > $O/colocated.txt
$PY scripts/exp51_bleaching_2002.py > $O/bleaching_2002.txt; $PY scripts/exp52_severity.py > $O/severity.txt; $PY scripts/exp56_gbr40m.py > $O/gbr40m.txt
echo "6 Tables and figures"
$PY scripts/exp43_tables.py > /dev/null; $PY scripts/exp49_esm_tables.py > /dev/null; $PY scripts/exp50_model_wind_tables.py tabs > /dev/null; $PY scripts/exp55_more_tables.py > /dev/null; $PY scripts/exp42_figures.py
echo done
