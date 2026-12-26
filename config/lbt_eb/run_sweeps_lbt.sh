#!/bin/bash
# Budget of all the samplings of one LBT side on one GPU, one after the other, as soon as all its optical gains are calibrated
# (saeb_core/og_pca.py SIDE check). Resumable: finished designs are kept. Detached: survives the terminal that started it.
# usage: setsid nohup bash run_sweeps_lbt.sh SIDE GPU > /dev/null 2>&1 < /dev/null &     log: results/lbt/eb_lbt/<SIDE>/sweeps.log
SIDE=$1; GPU=$2
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/mmenessini/.conda/envs/specula/bin/python; R=/raid1/mmenessini/results/lbt/eb_lbt/$SIDE
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec > $R/sweeps.log 2>&1
echo "WAITING for the optical gains $(date)"
n=0
until $PY ../saeb_core/og_pca.py $SIDE check > $R/og_check.log 2>&1; do
  n=$((n + 1)); [ $n -gt 720 ] && { echo "GAVE UP after 24 h: optical gains incomplete, see og_check.log $(date)"; exit 1; }
  sleep 120
done
C="40x40_600modes 40x40_500modes 20x20_250modes 13x13_100modes 10x10_54modes"
for c in $C; do
  n=${c%%x*}; m=${c#*_}
  echo "START $SIDE $c $(date)"
  bash run_eb_lbt.sh $SIDE $n ${m%modes} cuda:$GPU cuda:$GPU
  grep -lE 'Traceback|OutOfMemory' $R/$c/*.log | sed 's/^/ERROR in /'
done
AO_DEVICE=cuda:$GPU $PY eb_lbt.py --side $SIDE sr $C
AO_DEVICE=cuda:$GPU $PY eb_lbt.py --side $SIDE best_binning $C
echo "ALL DONE $SIDE $(date)"
