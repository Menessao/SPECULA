#!/bin/bash
# Everything for the OOPAO commands on the measured influence functions (EKARUS_DM=oopao_meas), both GPUs, resumable:
# products -> OGs of the budget -> error budgets -> controller laws and PCA (rMod 3) -> wide OG grid (rMod 2-6, 1-2", 40x40 also with 220 modes) -> OG PCA and probes.
# Once before: python make_measured_basis.py. usage: setsid nohup bash run_oopao_meas.sh > /dev/null 2>&1 < /dev/null &
# logs: calibration/ekarus_oopao_meas/logs/ (chain.log: stages, ALL DONE or FAILED)
cd "$(dirname "$(readlink -f "$0")")"
export EKARUS_DM=oopao_meas PATH=/home/mmenessini/.conda/envs/specula/bin:$PATH OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
L=/raid1/mmenessini/calibration/ekarus_oopao_meas/logs; R=/raid1/mmenessini/results/ekarus_oopao_meas; mkdir -p $L $R/eb_ekarus $R/saeb $R/og_pca
touch $L/chain.log; sed -i 's/^FAILED/failed before/' $L/chain.log            # before exec: sed -i replaces the file
exec >> $L/chain.log 2>&1
say() { echo "$1 $(date '+%d %H:%M')"; }
job() { local g=$1 n=$2; shift 2; CUDA_VISIBLE_DEVICES=$g python -u "$@" > $L/$n.log 2>&1 || echo "FAILED $n"; }
check() { if grep -q '^FAILED' $L/chain.log; then say "STOPPED after $1"; exit 1; fi; say "$1 DONE"; }
say START
P="main_error_budget.py --products --cases 40:300 40:220 20:220 20:150 10:54 --rmods"
job 1 products_3 $P 3 & job 0 products_4 $P 4 & job 1 products_52 $P 5 2 & job 0 products_6 $P 6 & wait
check PRODUCTS
B="--seeings 1 1.5 2 --rmods"
cat > $L/spectra.py <<'X'
import sys
sys.path.insert(0, '.')
import eb_ekarus as E
for c in sys.argv[1:]:
    n, N = map(int, c.split(':'))
    E.N, E.NMODES = n, N
    for rm in (2., 3., 4., 5., 6.):
        E.spectra.cache_clear(); E.spectra(rm)
X
PYTHONPATH=$PWD job 0 spectra_a $L/spectra.py 40:300 & PYTHONPATH=$PWD job 1 spectra_b $L/spectra.py 40:220 20:220 20:150 10:54 & wait
check SPECTRA
job 0 og_a og_extend.py 40:300 $B 3 5 & job 1 og_b og_extend.py 40:300 $B 4 & job 1 og_c og_extend.py 20:220 $B 3 4 5 & job 0 og_d og_extend.py 10:54 $B 3 4 5 & wait
check "BUDGET OG"
bash run_all_ekarus.sh; grep -h '^ERROR' $R/eb_ekarus/run_all.log | sed 's/^/FAILED /'
check BUDGETS
laws() {  # GPU NSUB
  export AO_DEVICE=cuda:$1 NSUB=$2; local o=$L/laws_$2.log; cd controllers; : > $o
  r() { python -u "$@" >> $o 2>&1 || echo "FAILED laws $NSUB $*"; }
  r controller_laws.py run 10 15 20
  for m in margin none; do
    [ $m = none ] && export MARGIN=none
    for k in leaky iir2; do r controller_laws.py fit $k; r family_pca.py trend $k; r family_pca.py spikes $k; r family_pca.py pca $k; done
    for x in plot formulas check; do r controller_laws.py $x; done
    for x in plot check spectra; do r family_pca.py $x; done
  done
}
(laws 0 40) & (laws 1 20) & wait
check LAWS
job 0 og_e og_extend.py 40:300 & job 1 og_f og_extend.py 40:220 --rmods 3 2 & job 1 og_g og_extend.py 40:220 --rmods 4 5 6 & job 0 og_h og_extend.py 20:220 & job 0 og_i og_extend.py 20:150 & wait
check "WIDE OG"
cd ../saeb_core; job 0 og_pca og_pca.py ekarus wide; job 0 og_probes og_probes.py ekarus wide
check "ALL"
