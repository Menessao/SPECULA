"""Test 1: Conan 1995 / Plantet 2022 / Noll 1976 through the engine (analytic Zernike responses).
Test 6: r0, wind_scale and speed_spread applied in Loop = full recomputation of the spectra."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import _backend as bk
import ao_spectra as A
import ekarus_setup as EK                    # ekarus reference products
from ao_control import Loop


def _slope(nu, y, a, b):
    """log-log slope; for a decreasing spectrum, of its upper envelope (Bessel zeros), as the notebook."""
    m = (nu > a) & (nu < b)
    s = np.polyfit(np.log(nu[m]), np.log(np.abs(y[m])), 1)[0]
    if s < 0:
        env = np.maximum.accumulate(np.abs(y)[::-1])[::-1]
        s = np.polyfit(np.log(nu[m]), np.log(env[m]), 1)[0]
    return s


def test_conan_plantet_noll():
    D, v, r0, s = 8.0, 10.0, 0.16, 10.0
    nu = np.geomspace(1e-3, 1e3, 400)
    g = np.geomspace(1e-7, 1000 / D, 4000)
    p = np.concatenate([-g[::-1], [0.0], g])
    zr = A.zernike_ft([2, 4, 8], D)

    def resp(fx, fy, lamh):          # tip, defocus, coma, and tip seen by a 2nd aperture at +s along x
        Z = zr(fx, fy)
        return bk.t(np.concatenate([bk.n(Z), bk.n(Z[:1]) * np.exp(-2j * np.pi * bk.n(fx) * s)]))
    grp = [dict(u=(1.0, 0.0), lamh=0.0, W=A.wspec(r0, np.inf), layers=[(1.0, v)])]
    S = bk.n(A.line_spectra(resp, grp, nu / v, p, nu)[0, 0]).astype(complex)
    tip, coma, tt = S[:, 0, 0].real, S[:, 2, 2].real, 2 * S[:, 0, 3].real
    sl = [_slope(nu, tip, 1e-3, 1e-2), _slope(nu, tip, 30, 300), _slope(nu, coma, 1e-3, 1e-2), _slope(nu, coma, 30, 300)]
    print('slopes tip low/high, coma low/high', np.round(sl, 2), ' (-2/3, -17/3, +2, -17/3)')
    assert np.allclose(sl, [-2 / 3, -17 / 3, 2, -17 / 3], atol=0.15)
    zc = nu[np.flatnonzero(np.diff(np.sign(tt)) != 0)[:2]]
    print('tip x tip, 10 m: first zeros', zc, ' (Plantet: v/2s (1/2 + k) = 0.25, 0.75)')
    assert np.allclose(zc, [0.25, 0.75], rtol=0.03)
    var = 2 * (np.trapezoid(tip, nu) + 3 * nu[0] * tip[0])
    noll = 0.448 * (D / r0) ** (5 / 3) * (500 / 2 / np.pi) ** 2          # Noll: Delta_1 - Delta_2 (Z2)
    print('tip variance / Noll', var / noll)
    assert abs(var / noll - 1) < 0.01


def test_loop_variations():
    sp = EK.ekarus(n_modes=10, n_block=0, verbose=False)
    loop = lambda s, **kw: Loop(s, 1000.0, 2.0, noise=1e-2, n_freq=2 ** 13, **kw)
    v = np.array(sp.params['atm']['v'])
    rel = lambda L1, L2: max(float(((L1.Sp - L2.Sp).abs() / L2.Sp).max()), float(((L1.Xi - L2.Xi).abs().amax(1) / L2.Xi.abs().amax(1)).max()))
    e_w = rel(loop(sp, wind_scale=1.5), loop(sp.regenerate(v=list(1.5 * v))))
    e_r = rel(loop(sp, r0=sp.r0 / 2), loop(sp.regenerate(r0=sp.r0 / 2)))
    L = loop(sp, speed_spread=0.3, n_spread=3)
    Sp, Xi = 0, 0
    for k, w in L.speeds:
        Lk = loop(sp.regenerate(v=list(k * v)))
        Sp, Xi = Sp + w * (Lk.Sp - 1e-2), Xi + w * Lk.Xi
    e_s = max(float(((L.Sp - 1e-2 - Sp).abs() / Sp).max()), float(((L.Xi - Xi).abs().amax(1) / Xi.abs().amax(1)).max()))
    print(f'max relative difference: wind {e_w:.1e}, r0 {e_r:.1e}, speed spread {e_s:.1e}')
    assert max(e_w, e_r, e_s) < 2e-2


if __name__ == '__main__':
    test_conan_plantet_noll(); test_loop_variations()
