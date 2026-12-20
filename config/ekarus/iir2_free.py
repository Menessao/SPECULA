"""
IIR2 on all the 350 modes, free poles (real or complex), no leaky part; conditions: 10 / 15 / 20 m/s, 1 / 1.5 / 2", 2 / 10 / 50 / 100 e-/ms/subap40.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N); needs the files of leaky_smooth.py and iir2_families.py (minima):
  python iir2_free.py unjump [TOL WL]      # minima of every mode -> sequence without cheap jumps (TOL: largest extra rms of a mode, %)
  python iir2_free.py leaky [TOL WL]       # the same for the leaky integrator
  python iir2_free.py plot                 # coefficients, residuals vs the Wiener bound, csv
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/iir2_free*

No curve is fitted: each mode takes one of its own local minima, a minimum of a mode close by, or a point between two of its own minima.
"""
import csv
import sys
import time
import numpy as np
import torch
import _backend as bk
import ao_control as C
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I
import iir2_hybrid as H

T, D, AR, FLUX = I.T, I.D, np.arange(350), tuple(H.CUT)


def feats(b, a):
    """poles and zeros: mean, signed half distance (< 0: imaginary part of a pair); 0.2 ln DC."""
    (m, h), (zm, zh) = H.rts(a), H.rts(b)
    return np.stack([m, h, np.clip(zm, -1.5, 1.5), np.clip(zh, -1.5, 1.5), 0.2 * np.log(np.maximum(b.sum(-1) / a.sum(-1), 1e-3))], -1)


def from_feats(x):
    m, h, zm, zh, dc = np.moveaxis(x, -1, 0)
    p = lambda m, h: np.stack([np.ones_like(m), -2 * m, m ** 2 - np.sign(h) * h ** 2], -1)
    n, a = p(zm, zh), p(m, h)
    return (np.exp(5 * dc) * a.sum(-1) / n.sum(-1))[..., None] * n, a


def steps(b, a, lim=0.15):
    """modes after which a pole or zero moves by more than lim."""
    return np.where(np.abs(np.diff(feats(b, a), axis=0))[:, :4].max(1) > lim)[0] + 1


def fname(v, s, f):
    return f'{LS.OUT}/iir2_minima/free_V{v:g}_s{s:g}_f{f:g}.npz'


def path(f, lc):
    """f (candidate, mode, feature), lc (candidate, mode): least sum of (step / 0.1)^2 + lc."""
    f, lc = T(np.nan_to_num(f)), T(lc)
    lev, back = lc[:, 0], []
    for m in range(1, f.shape[1]):
        v, i = (torch.cdist(f[:, m], f[:, m - 1]) ** 2 / 0.01 + lev[None]).min(1)
        back.append(i)
        lev = lc[:, m] + v
    k = [int(lev.argmin())]
    for i in back[::-1]:
        k.append(int(i[k[-1]]))
    return np.array(k[::-1])


def unjump(tol=5.0, wl=0.1):
    tot = []
    for v in LS.WIND:
        t0, cell = time.time(), Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in H.conds(v):
            d, r, J0 = H.load(*c)
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            ok = np.isfinite(d['J']) & (d['dec'] < 1e-5) & (d['neg'] > -1e-5)
            J, idx = H.distinct(np.where(ok, d['J'], np.inf), np.tile(np.arange(len(ok))[:, None, None], (1, 350, 1)), d['b'], d['a'], 6)
            idx = idx[..., 0]
            mb, ma = d['b'][idx, AR], d['a'][idx, AR]
            own = feats(mb, ma)
            own[~np.isfinite(J)] = np.nan
            raw = [d[x][r['best'], AR] for x in 'ba']
            B, A, Fs = [raw[0][None], mb], [raw[1][None], ma], [feats(*raw)[None], own]
            for k in (1, 2, 3, 5, 8, 12, 20):            # minima of the modes close by
                for sg in (-k, k):
                    q = np.clip(AR + sg, 0, 349)
                    B.append(mb[:4, q]); A.append(ma[:4, q]); Fs.append(own[:4, q])
            for i in range(4):                           # between two own minima
                for j in range(i + 1, 4):
                    for q in np.arange(0.1, 0.95, 0.1):
                        x = ((1 - q) * own[i] + q * own[j])[None]
                        b, a = from_feats(np.nan_to_num(x, nan=0.5))
                        B.append(b); A.append(a); Fs.append(x)
            b, a, f = (np.concatenate(x) for x in (B, A, Fs))
            tb, ta = T(b), T(a)
            ct = K._poly(tb) / K._poly(ta)
            J1 = K.cost_F(ct / (1 + ct * K.Pd), torch.arange(350, device=D))
            J1 = bk.n(torch.where(K._cl_stable(tb, ta) & torch.isfinite(J1), J1, torch.inf))
            stable = (np.abs(a[..., 2]) < 1) & (np.abs(a[..., 1]) < 1 + a[..., 2])
            J1 = np.where(np.isfinite(f).all(-1) & stable, J1, np.inf)
            l = 100 * (np.sqrt(np.maximum(J1 / J1.min(0), 1)) - 1)
            k = path(f, np.where(l <= tol, wl * l, np.inf))
            new = b[k, AR], a[k, AR]
            run = lambda x: np.sqrt(Q.frozen(cell, C.Controller('iir2', *x, AR), c[1], c[2]))
            rms, rms0, s0, s1, loss = run(new), run(raw), steps(*raw), steps(*new), l[k, AR]
            lo = 100 * (np.sqrt(J1[k, AR][:9].sum() / J1.min(0)[:9].sum()) - 1)
            tot.append((len(s0), len(s1), 100 * (rms / rms0 - 1), lo))
            print(*c, f'{rms0:.2f} -> {rms:.2f} nm ({tot[-1][2]:+.2f} %, modes 1-9 {lo:+.2f} %); steps > 0.15: {len(s0)} -> {len(s1)}, after modes {list(map(int, s1))}', flush=True)
            np.savez(fname(*c), b=new[0], a=new[1], raw_b=raw[0], raw_a=raw[1], rms=rms, rms_raw=rms0, jumps=s1, loss=loss, og=Q.og_of(LS.RM, c[1], rms ** 2))
        print(f'{v:g} m/s: {time.time() - t0:.0f} s', flush=True)
    x = np.array(tot)
    print(f'tol {tol:g} wl {wl:g}: steps {x[:, 0].sum():.0f} -> {x[:, 1].sum():.0f}; extra residual mean {x[:, 2].mean():.2f}, worst {x[:, 2].max():.2f} %; modes 1-9 worst {x[:, 3].max():.2f} %', flush=True)


def leaky_minima(K, g0, l0, n=3):
    """local minima of the cost of every mode in (gain, leak): table of leaky_smooth.py, then two finer local tables; first one: the saved optimum."""
    def J(g, l):                                         # (candidates, modes)
        g, l = T(g), T(l)
        ct = g[..., None] / (1 - l[..., None] * K.z1)
        j = K.cost_F(ct / (1 + ct * K.Pd), torch.arange(350, device=D))
        ok = K._cl_stable(g[..., None], torch.stack([torch.ones_like(l), -l], -1))
        return bk.n(torch.where(ok & torch.isfinite(j), j, torch.inf))
    G, L, one = LS.G_T, LS.L_T, np.ones(350)
    tab = np.array([J(G[:, None] * one, l * np.ones((len(G), 350))) for l in L])                 # leak, gain, mode
    pad = np.pad(tab, ((1, 1), (1, 1), (0, 0)), constant_values=np.inf)
    loc = np.isfinite(tab)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            loc &= tab <= pad[1 + i:pad.shape[0] - 1 + i, 1 + j:pad.shape[1] - 1 + j]
    g, l = np.full((n + 1, 350), np.nan), np.full((n + 1, 350), np.nan)
    g[0], l[0] = g0, l0
    for m in AR:
        i, j = np.where(loc[..., m])
        o = np.argsort(tab[i, j, m])[:n]
        g[1:len(o) + 1, m], l[1:len(o) + 1, m] = G[j[o]], L[i[o]]
    dg, dl = 0.06, 0.6                                   # half width: ln gain, ln(1 - leak)
    for _ in range(3):
        u = np.linspace(-1, 1, 13)
        for q in range(1, n + 1):
            gg = g[q] * np.exp(dg * u)[:, None, None] * np.ones((1, 13, 1))
            ll = np.maximum(1 - (1 - l[q]) * np.exp(dl * u)[None, :, None] * np.ones((13, 1, 1)), 0)
            gg, ll = gg.reshape(-1, 350), ll.reshape(-1, 350)
            k = np.where(np.isfinite(gg[0]), np.nan_to_num(J(np.nan_to_num(gg, nan=0.1), np.nan_to_num(ll)), nan=np.inf), 0).argmin(0)
            g[q], l[q] = gg[k, AR], ll[k, AR]
        dg, dl = dg / 5, dl / 5
    return g, l, J


def lname(v, s, f):
    return f'{LS.OUT}/iir2_minima/leaky_V{v:g}_s{s:g}_f{f:g}.npz'


def leaky(tol=5.0, wl=0.1):
    """leaky integrator: same choice (own minima, minima of modes close by, points between two own minima)."""
    tot = []
    ft = lambda g, l: np.stack([l, g, 0.2 * np.log(g / np.maximum(1 - l, 1e-9))], -1)
    st = lambda g, l: np.where(np.abs(np.diff(ft(g, l), axis=0))[:, :2].max(1) > 0.15)[0] + 1
    for v in LS.WIND:
        t0, cell = time.time(), Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in H.conds(v):
            d = np.load(LS.fname(*c))
            K = I.Cond(cell.loop(c[1], c[2], d['mode|og']))
            raw = d['mode|gain'], d['mode|leak']
            mg, ml, cost = leaky_minima(K, *raw)
            G, L = [mg], [ml]
            for k in (1, 2, 3, 5, 8, 12, 20):
                for sg in (-k, k):
                    q = np.clip(AR + sg, 0, 349)
                    G.append(mg[:, q]); L.append(ml[:, q])
            for i in range(len(mg)):
                for j in range(i + 1, len(mg)):
                    for q in np.arange(0.1, 0.95, 0.1):
                        G.append(((1 - q) * mg[i] + q * mg[j])[None]); L.append(((1 - q) * ml[i] + q * ml[j])[None])
            g, l = np.concatenate(G), np.concatenate(L)
            ok = np.isfinite(g) & np.isfinite(l)
            g, l = np.where(ok, g, 0.1), np.where(ok, l, 0.5)
            J1 = np.where(ok, cost(g, l), np.inf)
            x = 100 * (np.sqrt(np.maximum(J1 / J1.min(0), 1)) - 1)
            k = path(ft(g, l), np.where(x <= tol, wl * x, np.inf))
            new = g[k, AR], l[k, AR]
            run = lambda y: np.sqrt(Q.frozen(cell, LS.ctrl(*y), c[1], c[2]))
            rms, rms0, s0, s1 = run(new), run(raw), st(*raw), st(*new)
            lo = 100 * (np.sqrt(J1[k, AR][:9].sum() / J1.min(0)[:9].sum()) - 1)
            tot.append((len(s0), len(s1), 100 * (rms / rms0 - 1), lo))
            print(*c, f'leaky {rms0:.2f} -> {rms:.2f} nm ({tot[-1][2]:+.2f} %, modes 1-9 {lo:+.2f} %; saved per mode {np.sqrt(d["mode|J"].sum()):.2f}, best of the minima vs saved {100 * (np.sqrt(J1.min(0).sum() / J1[0].sum()) - 1):+.3f} %); steps > 0.15: {len(s0)} -> {len(s1)}, after modes {list(map(int, s1))}', flush=True)
            np.savez(lname(*c), gain=new[0], leak=new[1], raw_gain=raw[0], raw_leak=raw[1], rms=rms, rms_raw=rms0, jumps=s1, loss=x[k, AR], og=Q.og_of(LS.RM, c[1], rms ** 2))
        print(f'{v:g} m/s: {time.time() - t0:.0f} s', flush=True)
    x = np.array(tot)
    print(f'leaky, tol {tol:g} wl {wl:g}: steps {x[:, 0].sum():.0f} -> {x[:, 1].sum():.0f}; extra residual mean {x[:, 2].mean():.2f}, worst {x[:, 2].max():.2f} %; modes 1-9 worst {x[:, 3].max():.2f} %', flush=True)


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m = LS.S, AR + 1
    R = {c: np.load(fname(*c)) for v in LS.WIND for c in H.conds(v)}
    rows = (('Poles, real part', lambda p, z, g: [p[0] + np.maximum(p[1], 0), p[0] - np.maximum(p[1], 0)], (-1.02, 1.02)),
            ('Poles, |imag. part|', lambda p, z, g: [np.maximum(-p[1], 0)], (-0.01, 0.5)),
            ('Zeros, real part', lambda p, z, g: [z[0] + np.maximum(z[1], 0), z[0] - np.maximum(z[1], 0)], (-1.5, 1.5)),
            ('Zeros, |imag. part|', lambda p, z, g: [np.maximum(-z[1], 0)], (-0.02, 1)),
            ('DC gain', lambda p, z, g: [g], None))
    fig, ax = S.fig_mm(230, 230, len(rows), len(FLUX), sharex=True, sharey='row')
    for (v, s, f), d in R.items():
        q = H.rts(d['a']), H.rts(d['b']), d['b'].sum(1) / d['a'].sum(1)
        for r, (_, fun, _) in enumerate(rows):
            for y in fun(*q):
                ax[r, FLUX.index(f)].plot(m, y, color=LS.COL[v], ls=LS.LS[s], lw=0.9)
    for k, f in enumerate(FLUX):
        for r, (lab, _, yl) in enumerate(rows):
            x = ax[r, k]
            x.set(xscale='log', xlim=(1, 350), **(dict(yscale='log') if yl is None else dict(ylim=yl)))
            x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
            if k == 0:
                x.set_ylabel(lab)
        ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
        ax[-1, k].set_xlabel('KL mode')
    hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    hs += [Line2D([], [], color=S.GREY, ls=LS.LS[s], lw=1.5, label=f'seeing {s:g}″') for s in LS.SEE]
    fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/iir2_free_coeffs.{e}')
    Lk = {c: np.load(lname(*c)) for c in R}
    lr = (('Gain', lambda d: d['gain'], (0, 1.25)), ('Leak', lambda d: d['leak'], (-0.02, 1.02)), ('DC gain', lambda d: d['gain'] / np.maximum(1 - d['leak'], 1e-6), None))
    fig, ax = S.fig_mm(230, 150, 3, len(FLUX), sharex=True, sharey='row')
    for (v, s, f), d in Lk.items():
        for r, (_, fun, _) in enumerate(lr):
            ax[r, FLUX.index(f)].plot(m, fun(d), color=LS.COL[v], ls=LS.LS[s], lw=0.9)
    for k, f in enumerate(FLUX):
        for r, (lab, _, yl) in enumerate(lr):
            x = ax[r, k]
            x.set(xscale='log', xlim=(1, 350), **(dict(yscale='log') if yl is None else dict(ylim=yl)))
            x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
            if k == 0:
                x.set_ylabel(lab)
        ax[0, k].set_title(f'{f:g} e$^-$/ms/subap', fontsize=9.5)
        ax[-1, k].set_xlabel('KL mode')
    fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/leaky_free_coeffs.{e}')
    fig, ax = S.fig_mm(200, 175, 3, 3, sharex=True, sharey=True)
    tab = {f: [] for f in FLUX}
    with open(f'{LS.OUT}/iir2_free_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'wiener [nm]', 'IIR2 jumps removed [nm]', 'IIR2 per mode [nm]', 'leaky jumps removed [nm]', 'leaky per mode [nm]', 'IIR2 steps > 0.15 after modes'])
        for r, s in enumerate(LS.SEE):
            for c, v in enumerate(LS.WIND):
                y = []
                for f in FLUX:
                    d, lk = R[v, s, f], np.load(LS.fname(v, s, f))
                    y.append((np.sqrt(lk['wiener']), float(d['rms']), float(d['rms_raw']), float(Lk[v, s, f]['rms']), np.sqrt(lk['mode|J'].sum())))
                    w.writerow([v, s, f, *(f'{x:.2f}' for x in y[-1]), ' '.join(map(str, d['jumps']))])
                    tab[f].append(100 * (np.array(y[-1][1:]) / y[-1][0] - 1))
                y = np.array(y) / np.array(y)[:, :1]
                for i, (l, col, ls) in enumerate((('Wiener bound', '#D62728', ':'), ('IIR2, jumps removed', '#2A78D6', '-'), ('IIR2, optimum of each mode', '#FF7F0E', '--'), ('Leaky, jumps removed', '#000000', '-'), ('Leaky, optimum of each mode', '#8A8A8A', '--'))):
                    ax[r, c].plot(FLUX, y[:, i], color=col, ls=ls, marker='o', ms=3.5, lw=1.6, label=l)
                ax[r, c].set(xscale='log', ylim=(0.97, 1.5), title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
                ax[r, c].set_xticks(FLUX, [f'{f:g}' for f in FLUX])
                ax[r, c].xaxis.set_minor_locator(NullLocator())
                if c == 0:
                    ax[r, c].set_ylabel('Residual / Wiener bound')
                if r == 2:
                    ax[r, c].set_xlabel('Flux [e$^-$/ms/subap]')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=2, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/iir2_free_residual.{e}')
    for f, x in tab.items():
        x = np.array(x)
        print(f'{f:g} e-: % above Wiener, mean (min-max): ' + ', '.join(f'{n} {x[:, i].mean():.1f} ({x[:, i].min():.1f}-{x[:, i].max():.1f})' for i, n in enumerate(('IIR2 jumps removed', 'IIR2 per mode', 'leaky jumps removed', 'leaky per mode'))))


if __name__ == '__main__':
    LS.init()
    dict(unjump=unjump, leaky=leaky, plot=plot)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
