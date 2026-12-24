#!/bin/bash
# OG (simpc) calibration of both LBT sides in parallel, detached-friendly: dx on GPU 0, sx on GPU 1.
# usage: setsid nohup bash run_simpc_lbt.sh > /dev/null 2>&1 < /dev/null &   logs: calibration/SOUL/eb_<side>/simpc.log
cd "$(dirname "$(readlink -f "$0")")"
export PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH
CUDA_VISIBLE_DEVICES=0 python -u main_error_budget_lbt.py dx simpc > /raid1/mmenessini/calibration/SOUL/eb_dx/simpc.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u main_error_budget_lbt.py sx simpc > /raid1/mmenessini/calibration/SOUL/eb_sx/simpc.log 2>&1 &
wait
echo "SIMPC DONE $(date)" >> /raid1/mmenessini/calibration/SOUL/eb_dx/simpc.log
