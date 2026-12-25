#!/bin/bash
# Production optical gains around closed-loop residuals (levels.CALIB_LEVELS, saeb_core/loop_levels.py): LBT dx (GPU 0), LBT sx and
# ekarus (GPU 1). Existing loops and optical gains are kept, so it can be stopped and started again.
# usage: setsid nohup bash run_og_loops.sh > /dev/null 2>&1 < /dev/null &   logs: og_loops.log in each calibration root; end: og_loops.done
cd "$(dirname "$(readlink -f "$0")")"
export PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
C=/raid1/mmenessini/calibration; rm -f $C/SOUL/eb_dx/og_loops.done
CUDA_VISIBLE_DEVICES=0 python -u main_error_budget_lbt.py dx simpc > $C/SOUL/eb_dx/og_loops.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u main_error_budget_lbt.py sx simpc > $C/SOUL/eb_sx/og_loops.log 2>&1 &
(cd ../ekarus && CUDA_VISIBLE_DEVICES=1 python -u main_error_budget.py > $C/ekarus/og_loops.log 2>&1) &
wait
grep -l Traceback $C/SOUL/eb_dx/og_loops.log $C/SOUL/eb_sx/og_loops.log $C/ekarus/og_loops.log | sed 's/^/ERROR in /' > $C/SOUL/eb_dx/og_loops.done
echo "OG LOOPS DONE $(date)" >> $C/SOUL/eb_dx/og_loops.done
