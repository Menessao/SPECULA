#!/bin/bash
# LBT SAEB error budget (eb_lbt.py, copy of run_eb_ekarus.sh) on two GPUs, detached-friendly and resumable.
# usage: bash run_eb_lbt.sh SIDE NSUB NMODES [GPU_A GPU_B] [extra eb_lbt.py options, e.g. --seeings 0.7 1 1.3]
#   e.g. setsid nohup bash run_eb_lbt.sh dx 20 250 cuda:1 cuda:0 > eb_dx_20x20.log 2>&1 < /dev/null &
# 1) spectra, 2) Wiener full grid per seeing (+ exact), 3) leaky (GPU_B) / IIR2 (GPU_A) local search (+ exact), 4) plot.
# Logs in results/lbt/eb_lbt/<SIDE>/<NSUB>x<NSUB>_<NMODES>modes/.
SIDE=$1; NSUB=$2; NM=$3; GA=${4:-cuda:1}; GB=${5:-cuda:0}; shift 5 2>/dev/null || shift $#
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/mmenessini/.conda/envs/specula/bin/python
EB="$PY -u eb_lbt.py"
OPT="--side $SIDE --nsub $NSUB --nmodes $NM $*"      # after the stage: --flux-e etc. take several values
O=/raid1/mmenessini/results/lbt/eb_lbt/${SIDE}/${NSUB}x${NSUB}_${NM}modes
mkdir -p $O
AO_DEVICE=$GA $EB spectra $OPT > $O/spectra.log 2>&1 || { echo "SPECTRA FAILED $(date)"; exit 1; }
SEE=$($PY -c "import json;print(' '.join(str(s) for s in json.load(open('$O/config.json'))['seeings']))")
run() { AO_DEVICE=$1 $EB search $2 $3 $OPT > $O/search_$2_s$3.log 2>&1 && AO_DEVICE=$1 $EB best $2 $3 $OPT > $O/best_$2_s$3.log 2>&1; }
i=0; for s in $SEE; do g=$GA; [ $((i % 3)) -eq 2 ] && g=$GB; run $g wiener $s & i=$((i + 1)); done
wait; echo "WIENER DONE $(date)"
for s in $SEE; do run $GA iir2 $s & done
for s in $SEE; do run $GB leaky $s & done
wait; echo "LEAKY IIR2 DONE $(date)"
$EB plot $OPT > $O/plot.log 2>&1
echo "EB DONE $(date)"
