#!/bin/bash
# Perfect-correction OG level (levels.PERFECT) for LBT dx (GPU 0), LBT sx and ekarus (GPU 1); existing levels are skipped.
# usage: setsid nohup bash run_perfect_level.sh > /dev/null 2>&1 < /dev/null &   logs: simpc_perfect.log in each calibration root
cd "$(dirname "$(readlink -f "$0")")"
export PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12     # three jobs in parallel on 80 cores
C=/raid1/mmenessini/calibration
CUDA_VISIBLE_DEVICES=0 python -u main_error_budget_lbt.py dx simpc > $C/SOUL/eb_dx/simpc_perfect.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u main_error_budget_lbt.py sx simpc > $C/SOUL/eb_sx/simpc_perfect.log 2>&1 &
(cd ../ekarus && CUDA_VISIBLE_DEVICES=1 python -u main_error_budget.py > $C/ekarus/simpc_perfect.log 2>&1) &
wait
echo "PERFECT LEVEL DONE $(date)" > $C/SOUL/eb_dx/simpc_perfect.done
