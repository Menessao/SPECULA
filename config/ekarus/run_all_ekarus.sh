#!/bin/bash
# The three ekarus samplings (run_eb_ekarus.sh), then SR-vs-magnitude and comparison plots. With GPU (0 or 1): one after the
# other on that GPU; without: overlapped on both GPUs.
# usage: setsid nohup bash run_all_ekarus.sh [GPU] > /dev/null 2>&1 < /dev/null &   log: results/ekarus/eb_ekarus/run_all.log (ALL DONE)
cd "$(dirname "$(readlink -f "$0")")"
N40=350; [ -n "$EKARUS_DM" ] && N40=300                       # modes of the 40x40: ekarus_setup.NM
PY=/home/mmenessini/.conda/envs/specula/bin/python; R=/raid1/mmenessini/results/ekarus${EKARUS_DM:+_$EKARUS_DM}/eb_ekarus
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec > $R/run_all.log 2>&1
one() {  # NSUB NMODES GPU_A (spectra, 2 of 3 Wiener, IIR2) GPU_B (Wiener, leaky)
  D=$R/${1}x${1}_${2}modes; mkdir -p $D; echo "START ${1}x${1} $2 modes $(date)"
  bash run_eb_ekarus.sh $1 $2 $3 $4 > $D/run.log 2>&1
  grep -lE 'Traceback|OutOfMemory' $D/*.log | sed 's/^/ERROR in /'; echo "END ${1}x${1}: $(tail -n 1 $D/run.log)"
}
if [ -n "$1" ]; then
  g=cuda:$1; one 40 $N40 $g $g; one 20 220 $g $g; one 10 54 $g $g
else
  one 40 $N40 cuda:1 cuda:0 & one 20 220 cuda:0 cuda:1 & one 10 54 cuda:0 cuda:1 & wait      # IIR2 split over the GPUs
fi
AO_DEVICE=cpu $PY eb_ekarus.py sr 40x40_${N40}modes 20x20_220modes 10x10_54modes
AO_DEVICE=cpu $PY eb_ekarus.py compare 40x40_${N40}modes 20x20_220modes 10x10_54modes
AO_DEVICE=cpu $PY eb_ekarus.py best_binning 40x40_${N40}modes 20x20_220modes 10x10_54modes
echo "ALL DONE $(date)"
