#!/bin/bash
# ekarus SAEB error budget (eb_ekarus.py) on two GPUs, detached-friendly and resumable.
# usage: bash run_eb_ekarus.sh NSUB NMODES [GPU_A GPU_B] [extra eb_ekarus.py options, e.g. --seeings 1 1.5 2]
#   e.g. setsid nohup bash run_eb_ekarus.sh 20 220 cuda:1 cuda:0 > eb_20x20.log 2>&1 < /dev/null &
# 1) spectra, 2) Wiener full grid per seeing (+ exact), 3) leaky (GPU_B) / IIR2 (GPU_A) local search (+ exact), 4) plot.
# Logs in results/ekarus/eb_ekarus/<NSUB>x<NSUB>_<NMODES>modes/.
NSUB=$1; NM=$2; GA=${3:-cuda:1}; GB=${4:-cuda:0}; shift 4 2>/dev/null || shift $#
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/mmenessini/.conda/envs/specula/bin/python
EB="$PY -u eb_ekarus.py"
OPT="--nsub $NSUB --nmodes $NM $*"      # after the stage: --flux-e etc. take several values
O=/raid1/mmenessini/results/ekarus${EKARUS_DM:+_$EKARUS_DM}/eb_ekarus/${NSUB}x${NSUB}_${NM}modes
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
