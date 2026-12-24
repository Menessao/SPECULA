#!/bin/bash
# All the samplings of one LBT side, one after the other on one GPU, as soon as the perfect-correction OG level of that
# side is calibrated (12 files per sampling, checked by content). Nominal latency of eb_lbt.py (1.1718 ms + 240 us / binning).
# usage: setsid nohup bash run_sweeps_lbt.sh SIDE GPU > /dev/null 2>&1 < /dev/null &     log: results/lbt/eb_lbt/<SIDE>/sweeps.log
SIDE=$1; GPU=$2
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/mmenessini/.conda/envs/specula/bin/python
OG=/raid1/mmenessini/calibration/SOUL/eb_$SIDE/optgains
LOG=/raid1/mmenessini/results/lbt/eb_lbt/$SIDE/sweeps.log
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec > "$LOG" 2>&1
echo "WAITING for the perfect level $(date)"
n=0
until [ "$(ls $OG/*_c1.000-1.000-f1.00_og_pl.fits 2>/dev/null | wc -l)" -ge 60 ]; do
  n=$((n + 1)); [ $n -gt 1440 ] && { echo "GAVE UP after 12 h: calibration incomplete $(date)"; exit 1; }
  sleep 30
done
sleep 10
$PY - "$OG" <<'P' || { echo "CHECK FAILED $(date)"; exit 1; }
import sys, glob, numpy as np
from astropy.io import fits
F = glob.glob(sys.argv[1] + '/*_c1.000-1.000-f1.00_og_pl.fits')
bad = [f for f in F for a, b in [(fits.getdata(f), fits.getdata(f.replace('c1.000-1.000-f1.00', 'w1000')))]
       if not np.isfinite(a).all() or a.min() <= 0 or np.median(a / b) < 0.98]
print(len(F), 'perfect-level files checked, bad:', bad)
sys.exit(bool(bad) or len(F) != 60)
P
for c in "10 54" "13 100" "20 250" "40 600" "40 500"; do
  set -- $c
  echo "START $SIDE ${1}x${1} $2 modes $(date)"
  bash run_eb_lbt.sh $SIDE $1 $2 cuda:$GPU cuda:$GPU
  D=/raid1/mmenessini/results/lbt/eb_lbt/$SIDE/${1}x${1}_${2}modes
  grep -lE 'Traceback|OutOfMemory' $D/*.log | sed 's/^/ERROR in /'
done
AO_DEVICE=cuda:$GPU $PY eb_lbt.py --side $SIDE sr 40x40_600modes 40x40_500modes 20x20_250modes 13x13_100modes 10x10_54modes
echo "ALL DONE $SIDE $(date)"
