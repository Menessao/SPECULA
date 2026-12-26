#!/bin/bash
# All the budgets, detached: LBT dx then ekarus on GPU 0, LBT sx on GPU 1; each LBT side starts as soon as its optical gains are ready.
# usage: setsid nohup bash run_all.sh > /dev/null 2>&1 < /dev/null &     logs: results/lbt/eb_lbt/<side>/sweeps.log, results/ekarus/eb_ekarus/run_all.log
cd "$(dirname "$(readlink -f "$0")")/.."
{ bash lbt_eb/run_sweeps_lbt.sh dx 0; bash ekarus/run_all_ekarus.sh 0; } &
bash lbt_eb/run_sweeps_lbt.sh sx 1 & wait
