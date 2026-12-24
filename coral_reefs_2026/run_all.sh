#!/usr/bin/env bash
# From downloaded data to every number, table and figure of the paper. Needs a GPU for the "Final test" step. See README.md for the data.
set -euo pipefail
cd "$(dirname "$0")"; PY="${PYTHON:-python} -W ignore"
mkdir -p outputs/{exp17,exp20,exp36,exp37,exp39,figures,tables}
echo "1 Central reefs: hourly data and checks"
$PY scripts/exp17_build_daily.py; $PY scripts/exp20_qc_and_empirical.py > outputs/exp20_log.txt; $PY scripts/exp21_sensitivity.py > outputs/exp21_log.txt
echo "2 Hidden-logger tests: 13 development reefs, 7 test reefs"
$PY scripts/exp36_data.py dev > outputs/exp36_dev_log.txt; $PY scripts/exp36_data.py LOCKED > outputs/exp36_test_log.txt; $PY scripts/exp37_grids.py
echo "3 Final test"
for m in ridge trees pinn_old pinn_all current net_old net_all; do $PY scripts/exp37_final.py $m FINAL; done
$PY scripts/exp37_score.py FINAL > outputs/exp37/FINAL_scores.txt
echo "4 Measured results, figures and tables"
$PY scripts/exp39_bleaching_depth.py > outputs/exp39/result.txt; $PY scripts/exp40_robust.py > outputs/exp39/robust.txt; $PY scripts/exp41_numbers.py > outputs/exp39/numbers.txt
$PY scripts/exp42_figures.py; $PY scripts/exp43_tables.py > /dev/null
echo done
