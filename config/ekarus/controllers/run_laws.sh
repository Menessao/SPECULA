#!/bin/bash
# Leaky / IIR2 coefficient laws (controller_laws.py, family_pca.py) of several cases on one GPU: optimum of each mode -> laws and PCA, with the
# margin and with closed-loop stability only -> figures, formulas, checks. Existing opt_*.npz are kept: move them away after a new OG calibration.
# usage: [EKARUS_DM=oopao_meas] bash run_laws.sh GPU NSUB:NMODES:LATENCY_US:FS ...      e.g. bash run_laws.sh 0 40:300:1000:1400 20:220:720:500
cd "$(dirname "$(readlink -f "$0")")"
export AO_DEVICE=cuda:$1 PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; shift
r() { local l=$1; shift; python -u family_pca.py "$@" >> $L.$l.log 2>&1 || { echo "FAILED $T ${MARGIN:-margin} $*"; touch $L.failed; }; }
# IIR2: its fit starts from the leaky law of the same margin
fit() { [ $1 = iir2 ] && r iir2$2 laws.fit iir2; r $1$2 trend $1 + spikes $1 + pca $1; }
figs() { r figs$1 laws.plot + laws.formulas + laws.check + plot + check + spectra; }
for T in "$@"; do
  IFS=: read NSUB NMODES LAT FS <<< $T; export NSUB NMODES LAT FS; t=$SECONDS
  L=$(python -c "import controller_laws as O; O.init(); print(O.OUT)" 2> /dev/null | tail -1)/logs; mkdir -p $L; rm -f $L/*; L=$L/laws
  r run laws.run
  [ -e $L.failed ] || { r leaky laws.fit leaky; fit leaky "" & fit iir2 "" & wait; }
  [ -e $L.failed ] || (export MARGIN=none; r leaky_stab laws.fit leaky; fit leaky _stab & fit iir2 _stab & wait)
  [ -e $L.failed ] || { figs "" & (export MARGIN=none; figs _stab) & wait; }
  grep -hE "all stable False" $L.figs*.log | sed "s/^/UNSTABLE $T /"
  [ -e $L.failed ] && echo "$T STOPPED" || echo "$T DONE $(date '+%d %H:%M') $((SECONDS - t)) s"
done
