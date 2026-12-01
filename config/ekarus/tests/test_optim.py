"""Test 5: batched optimiser vs the Nelder-Mead reference (sd_model.optimize_iir2 / optimize_leaky,
re-run on the README_sensitivity.md cases, 2^15 grid, 23 dB guard): J/J_bound <= 1.001 x reference.
IIR3: README value 1.017 (no Nelder-Mead reference)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from test_bounds import readme_case, FS
from ao_control import Loop

# case: (n, ratios, {kind: README J/J_Wiener})
CASES = [(2, (1, 0.01, 0.01), dict(iir2=1.07832, leaky=1.32190, iir3=1.017)),
         (2, (1, 5.2e-6, 1.7e-6), dict(iir2=1.01007, leaky=5.38488)),
         (45, (1, 0.35, 0.25), dict(iir2=1.00652, leaky=1.14353))]


def test_optimizer():
    for n, ratios, ref in CASES:
        sp, _, vn = readme_case(n, ratios)
        loop = Loop(sp, FS, 2.0, noise=vn, n_freq=2 ** 15, nfold=40)
        Jb = loop.bound()['J'][0]
        for kind, r in ref.items():
            t = time.time()
            c = loop.optimize(kind, sens_max_db=10 * np.log10(1 / 0.005))
            got = c.J[0] / Jb
            print(f'n={n} {ratios}: {kind:5s} J/Jb {got:.4f} (README {r}) {time.time() - t:.1f}s')
            assert got <= r * 1.001


if __name__ == '__main__':
    test_optimizer()
