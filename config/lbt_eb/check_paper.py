"""Check of the LBT budget (eb_lbt.py) with a pure integrator against Agapito & Pinna 2019 (JATIS 5, 049001), tables 2-4.

usage (specula env, AO_DEVICE=cuda:N):  python check_paper.py tables TAU_MS [--side dx] [--wind SCALE]   # loop costs, cached
The budget itself is untouched: same spectra, aliasing, OG, noise and plant; only the controller (g / (1 - z^-1), one gain
for all the modes) and the latency change. Costs are tabulated on loop gains gl = g x OG, per mode:
  T = turbulence, A = aliasing per unit input variance, Nz = white noise per unit variance (all exact, linear in the inputs).
Outputs in results/lbt/eb_lbt_paper (spectra and fitting are links to eb_lbt).
"""
import os
import sys
import time
import numpy as np
import torch
import eb_lbt as E
import lbt_setup as L
import ao_control as C
import ao_spectra as A
import levels as LV

OUTP = '/raid1/mmenessini/results/lbt/eb_lbt_paper'
SETS = {40: 600, 20: 250, 13: 100, 10: 54}
RM = (2.0, 3.0, 4.0)
FS = (100, 200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1400, 1500)
GL = np.concatenate([np.geomspace(0.005, 0.1, 12)[:-1], np.arange(0.1, 1.6001, 0.02)])
VIB = (8.0, 13.5, 20.0, 30.0)                    # candidate tip/tilt vibration peaks [Hz], damping 0.01


def setup(side, n):
    E.ROOTS = OUTP
    os.makedirs(f'{OUTP}/{side}', exist_ok=True)
    for f in ('spectra', 'fitting_kl_s1.0.npy'):
        if not os.path.lexists(f'{OUTP}/{side}/{f}'):
            os.symlink(f'/raid1/mmenessini/results/lbt/eb_lbt/{side}/{f}', f'{OUTP}/{side}/{f}')
    E.configure(side=side, nsub=n, nmodes=SETS[n], check=False)


def stable(gl, num):
    """closed loop 1 - z^-1 + gl num(z^-1): all poles inside the unit circle"""
    p = np.pad(np.array([1.0, -1.0]), (0, max(0, len(num) - 2))) + gl * np.pad(num, (0, max(0, 2 - len(num))))
    return np.abs(np.roots(p)).max() < 0.999


def costs(sp, fs, delay, s=1.0, vib=(), wind=1.0):
    kw = dict(r0=A.r0_from_seeing(s), wind_scale=wind)
    lt = C.Loop(sp, fs, delay, alias_scale=0.0, **kw)
    la = C.Loop(sp, fs, delay, alias_var=np.ones(sp.M), **kw)          # unit input variance per mode
    ok = np.array([stable(g, lt.num) for g in GL])
    g = torch.as_tensor(GL, device=lt.Pd.device)[:, None]
    F = g / ((1 - lt.z1) + g * lt.Pd)                                    # C / (1 + C P_d)
    F2 = F.abs() ** 2 * lt.wts
    T = lt.var_phi[:, None] + lt.Sp @ (F2 * lt.Gam).T - 2 * ((lt.Xi @ (F * lt.wts).T).real)
    Al = (la.Sp - lt.Sp) @ F2.T
    Nz = F2.sum(1)
    V = []
    for f0 in vib:
        m = [0]
        l0 = C.Loop(sp, fs, delay, alias_scale=0.0, modes=m, **kw)
        lv = C.Loop(sp, fs, delay, alias_scale=0.0, modes=m, vibrations=[(0, f0, 0.01, 1e6)], **kw)
        c = lambda l: l.var_phi[:, None] + l.Sp @ (F2 * l.Gam).T - 2 * ((l.Xi @ (F * l.wts).T).real)
        V.append(((c(lv) - c(l0))[0] / 1e6).cpu().numpy())
    x = [v.cpu().numpy() for v in (T, Al, Nz)]
    for v in x:
        v[..., ~ok] = np.inf
    return x[0], x[1], x[2], np.array(V)


def tables(tau_ms, side, wind=1.0):
    f = f'{OUTP}/{side}/costs_tau{tau_ms:.2f}' + (f'_w{wind:.2f}' if wind != 1 else '') + '.npz'
    if os.path.exists(f):
        return
    out, t0 = {}, time.time()
    for n in SETS:
        setup(side, n)
        for rm in RM:
            sp = E.spectra(rm)
            for fs in FS:
                T, Al, Nz, V = costs(sp, fs, 1 + tau_ms * 1e-3 * fs, vib=VIB if n == 10 and rm == RM[0] else (), wind=wind)
                if rm == RM[0]:
                    out[f'T_{n}_{fs}'], out[f'N_{fs}'] = T.astype(np.float32), Nz
                out[f'A_{n}_{rm:.0f}_{fs}'] = Al.astype(np.float32)
                if len(V):
                    out[f'V_{fs}'] = V
        print(f'tau {tau_ms} ms, {n}x{n} done, {time.time() - t0:.0f} s', flush=True)
    np.savez(f, **out)


if __name__ == '__main__':
    side = sys.argv[sys.argv.index('--side') + 1] if '--side' in sys.argv else 'dx'
    if sys.argv[1] == 'tables':
        tables(float(sys.argv[2]), side, float(sys.argv[sys.argv.index('--wind') + 1]) if '--wind' in sys.argv else 1.0)
