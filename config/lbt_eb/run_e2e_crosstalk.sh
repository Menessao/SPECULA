#!/bin/bash
# Closed-loop crosstalk cases (e2e_crosstalk.py), one after the other on one GPU, each as soon as the perfect-correction OG level
# it needs is calibrated.   usage: setsid nohup bash run_e2e_crosstalk.sh SIDE GPU > /dev/null 2>&1 < /dev/null &
# log: results/lbt/eb_lbt_paper/<SIDE>/e2e_crosstalk/runs.log, ends with ALL DONE
SIDE=$1; GPU=$2
cd "$(dirname "$(readlink -f "$0")")"
export PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export AO_DEVICE=cuda:$GPU E2E_GPU=$GPU
OG=/raid1/mmenessini/calibration/SOUL/eb_$SIDE/optgains
D=/raid1/mmenessini/results/lbt/eb_lbt_paper/$SIDE/e2e_crosstalk; mkdir -p $D
exec > $D/runs.log 2>&1
for c in "40 600 1.0" "40 600 1.3" "40 600 0.7" "20 250 1.0" "20 250 1.3" "20 250 0.7"; do
  set -- $c
  f=$OG/pyr3.0_${1}x${1}_s${3}_${2}modes_c1.000-1.000-f1.00_og_pl.fits; n=0
  echo "WAITING for $(basename $f) $(date)"
  until [ -f $f ]; do n=$((n + 1)); [ $n -gt 1440 ] && break; sleep 30; done
  [ -f $f ] || { echo "GAVE UP on $c after 12 h $(date)"; continue; }
  sleep 5
  echo "START $c $(date)"
  L=$D/log_${1}x${1}_s${3}.txt
  python e2e_crosstalk.py all $SIDE $1 $3 > $L 2>&1 || echo "ERROR in $L"
  grep -A8 'closure error' $L
done
python e2e_crosstalk.py figure $SIDE 2>&1 | tail -1
echo "ALL DONE $SIDE $(date)"
