"""Tests 3-4: SISO bound = sd_model / wiener_bound, J(F_opt) = bound, exact plant with a DM;
MIMO: decoupled = sum of SISO, coupled <= SISO, delayed copy = direct Wilson (wiener_bound.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import _backend as bk
import sd_model as sd
from wiener_bound import wiener_bound
from ao_control import Loop, FuncSpectra, plant

FS = 2000.0


def readme_case(n=2, ratios=(1, 0.01, 0.01)):
    """README_sensitivity system: D 8 m, V 20 m/s, L0 25 m, fs 2 kHz, 40x40 (knee 50 Hz)."""
    lay = [dict(w=1.0, v=20.0, h=0.0)]
    T, Al = sd.Turbulence(n, 8.0, 25.0, lay, FS), sd.Aliasing(lay, FS, 8.0 / 40)
    vt, va, vn = ratios
    sp = FuncSpectra([lambda nu: vt * T(nu / FS) / FS], [lambda nu: va * Al(nu / FS) / FS])
    return sp, sd.Condition(T, Al, vt, va, vn, Delta=2.0, N=2 ** 15, nfold=40), vn


def test_siso_bound():
    for case in [(2, (1, 0.01, 0.01)), (45, (1, 0.35, 0.25))]:
        sp, cond, vn = readme_case(*case)
        loop = Loop(sp, FS, 2.0, noise=vn, n_freq=2 ** 15, nfold=40)
        b = loop.bound('siso', return_filter=True)
        Jsd = cond.bound()
        f = lambda x: lambda nu: x(nu)[:, None, None].astype(complex)
        Jwb = wiener_bound(f(lambda v: sp.f['pp'][0](v * FS) * FS), f(lambda v: sp.f['aa'][0](v * FS) * FS),
                           np.array([[vn]]), None, 1.0, np.array([cond.var_phi]), N=2 ** 15, nfold=2000)[0][0]
        JF = float(loop.cost_F(b['F'])[0])
        print('bound', b['J'][0], 'sd_model', Jsd, 'wiener_bound', Jwb, 'J(F_opt)', JF)
        assert abs(b['J'][0] / Jsd - 1) < 1e-4 and abs(b['J'][0] / Jwb - 1) < 1e-4 and abs(JF / b['J'][0] - 1) < 1e-4


def test_plant_dm():
    """Rational P_d(z) with a 2nd-order DM and fractional delay = the folded continuous path."""
    dm, Delta = (700.0, 0.2), 2.3
    num, den = plant(Delta, dm, FS)
    w = np.arange(513) / 1024
    z1 = np.exp(-2j * np.pi * w)
    P = np.polyval(num[::-1], z1) / np.polyval(den[::-1], z1)
    w0 = 2 * np.pi * dm[0] / FS
    Pf = 0
    for n in range(-4000, 4001):
        f = w + n
        s = 2j * np.pi * f
        Pf = Pf + np.sinc(f) ** 2 * np.exp(-2j * np.pi * f * Delta) * w0 ** 2 / (s * s + 2 * dm[1] * w0 * s + w0 ** 2)
    print('plant max error', np.abs(P - Pf).max())
    assert np.abs(P - Pf).max() < 1e-3


def _ou2(a):
    q = 4 * a ** 3
    return lambda f: q / (a * a + (2 * np.pi * f) ** 2) ** 2


def test_mimo():
    a1, a2, c12, tau0, fs = 2 * np.pi * 0.04, 2 * np.pi * 0.08, 0.8, 3.0, 1.0
    s1, s2 = _ou2(a1), _ou2(a2)
    sig = np.array([0.02, 0.05])

    def blk(coupled):
        def B(nu):
            S = np.zeros((nu.size, 2, 2), complex)
            S[:, 0, 0] = s1(nu)
            if coupled:
                S[:, 0, 1] = c12 * s1(nu) * np.exp(2j * np.pi * nu * tau0)
                S[:, 1, 0] = np.conj(S[:, 0, 1])
                S[:, 1, 1] = c12 ** 2 * s1(nu) + 0.36 * s2(nu)
            else:
                S[:, 1, 1] = s2(nu)
            return S
        return B
    for coupled in (False, True):
        B = blk(coupled)
        pp = [lambda nu: B(np.atleast_1d(nu))[:, 0, 0].real, lambda nu: B(np.atleast_1d(nu))[:, 1, 1].real]
        sp = FuncSpectra(pp, bpp=B, numax=None)
        loop = Loop(sp, fs, 1.5, noise=sig, n_freq=2 ** 13, nfold=300)
        Js, Jm = loop.bound('siso')['J'], loop.bound('mimo', 2, n_mimo=2 ** 13, correct=False, single=False)['J']
        var = np.array([1.0, c12 ** 2 + 0.36 if coupled else 1.0])
        Jw = wiener_bound(B, lambda f: np.zeros((f.size, 2, 2), complex), np.diag(sig), None, 0.5, var, N=2 ** 13, nfold=2000)[0]
        print('coupled' if coupled else 'decoupled', 'SISO', Js, 'MIMO', Jm, 'wiener_bound', Jw)
        assert np.allclose(Jm, Jw, rtol=1e-4)
        if coupled:
            assert Jm[1] < Js[1] * 0.99 and np.all(Jm <= Js * (1 + 1e-6))
        else:
            assert np.allclose(Jm, Js, rtol=1e-4)


if __name__ == '__main__':
    test_plant_dm(); test_siso_bound(); test_mimo(); test_ar_var()


def test_ar_var():
    """FIR on POL: AR(order) -> SISO bound and VAR(order) -> MIMO bound for long filters; VAR <= AR;
    cost() of the fitted filters = their design value."""
    a1, a2, c12, tau0 = 2 * np.pi * 0.04, 2 * np.pi * 0.08, 0.8, 3.0
    s1, s2 = _ou2(a1), _ou2(a2)

    def B(nu):
        S = np.zeros((nu.size, 2, 2), complex)
        S[:, 0, 0] = s1(nu)
        S[:, 0, 1] = c12 * s1(nu) * np.exp(2j * np.pi * nu * tau0)
        S[:, 1, 0] = np.conj(S[:, 0, 1])
        S[:, 1, 1] = c12 ** 2 * s1(nu) + 0.36 * s2(nu)
        return S
    pp = [lambda nu: B(np.atleast_1d(nu))[:, 0, 0].real, lambda nu: B(np.atleast_1d(nu))[:, 1, 1].real]
    loop = Loop(FuncSpectra(pp, bpp=B), 1.0, 1.5, noise=np.array([0.02, 0.05]), n_freq=2 ** 13, nfold=300)
    Js, Jm = loop.bound('siso')['J'], loop.bound('mimo', 2, n_mimo=2 ** 13, single=False)['J']
    for o in (2, 60):
        ar = loop.optimize_fir('ar', o)
        var = loop.optimize_fir('var', o, n_mimo=2 ** 13, single=False)
        print(f'order {o}: AR {ar.J} (SISO {Js}), VAR {var.J} (MIMO {Jm}), VAR cost {loop.cost(var)}')
        assert np.all(var.J <= ar.J * (1 + 1e-9)) and np.all(ar.J >= Js * (1 - 1e-6)) and np.all(var.J >= Jm * (1 - 1e-4))
        assert np.allclose(loop.cost(var), var.J, rtol=1e-6) and np.allclose(loop.cost(ar), ar.J, rtol=1e-9)
    assert np.allclose(ar.J, Js, rtol=2e-3) and np.allclose(var.J, Jm, rtol=2e-3)
    # greedy selection: with all the modes allowed it equals the full VAR; n = 1 equals AR on the block grid
    v2 = loop.optimize_fir('var', 2, n_mimo=2 ** 13, single=False)
    g2 = loop.optimize_fir('var', 2, n_inputs=2, n_mimo=2 ** 13, single=False)
    g1 = loop.optimize_fir('var', 2, n_inputs=1, n_mimo=2 ** 13, single=False)
    a2 = loop.optimize_fir('ar', 2)
    assert np.allclose(g2.J, v2.J, rtol=1e-9) and np.allclose(g1.J, a2.J, rtol=1e-9)
    assert list(g2.inputs[0]) == [0, 1] and list(g2.inputs[1]) == [1, 0]
    # gains: own-AR gain + added gains = var - J (block grid, before the fine-grid correction)
    vb = loop._var_moments(2, 2, 2 ** 13, False)[2].cpu().numpy()
    assert np.allclose(vb - loop.var_gains.sum(1), loop.var_raw, rtol=1e-8)
