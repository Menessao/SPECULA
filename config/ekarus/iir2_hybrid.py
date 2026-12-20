"""
Hybrid controller: IIR2 up to mode CUT(flux), smooth leaky integrator (leaky_smooth.py, 'mono') above; conditions: 10 / 15 / 20 m/s,
1 / 1.5 / 2", 2 / 10 / 50 / 100 e-/ms/subap40.

usage (config/ekarus, specula env, AO_DEVICE=cuda:N); needs the files of leaky_smooth.py, iir2_law.py and iir2_families.py:
  python iir2_hybrid.py onepole            # test: cost of ONE real pole + two zeros (p2 = 0), mode by mode
  python iir2_hybrid.py modes [TOL]        # IIR2 up to CUT mode by mode, sequence of minima without jumps (TOL: % per mode)
  python iir2_hybrid.py unjump [TOL WL]    # then: cheap jumps removed (neighbour's coefficients or between two own minima)
  python iir2_hybrid.py plot               # coefficients, residuals vs the Wiener bound, csv
  python iir2_hybrid.py spectra V SEEING FLUX [MODES ...]
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/iir2_hybrid*

IIR2: two real poles in [0, 1), b0, b1, b2 free. No curve is fitted (user, 2026-12-20): every mode sits on one of its own local minima;
modes() only chooses which one, so that poles and zeros step as little as possible from one mode to the next.
Every hybrid is scored at its own OG fixed point. All the conditions of one wind are one GPU batch.
"""
import os
import csv
import sys
import time
import types
import numpy as np
import torch
import _backend as bk
import ao_control as C
import eb_ekarus as E
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I
import iir2_law as M
import iir2_families as F

T, D, AR = I.T, I.D, np.arange(350)
CUT = {2.0: 50, 10.0: 100, 50.0: 150, 100.0: 200}        # last IIR2 mode (user, 2026-12-20)
_to_ba = I.to_ba


def to_ba(fam, th):
    """'one': b0, b1, b2, logit p1, unused. 'pos': b, logit p1, logit p2."""
    if fam not in ('one', 'pos'):
        return _to_ba(fam, th)
    b, p1 = th[..., :3], C.RHO * torch.sigmoid(th[..., 3])
    p2 = C.RHO * torch.sigmoid(th[..., 4]) if fam == 'pos' else 0 * p1
    return b, torch.stack([torch.ones_like(p1), -(p1 + p2), p1 * p2], -1)


I.to_ba = to_ba


def batch(Ks):
    """several iir_smooth.Cond (same frequencies and plant) as one with len(Ks) x 350 'modes'."""
    L = types.SimpleNamespace(**{k: torch.cat([getattr(K, k) for K in Ks]) for k in ('Sp', 'Xi', 'var_phi', 'W')},
                              **{k: getattr(Ks[0], k) for k in ('Gam', 'wts', 'z1', 'Pd', 'num', 'den')})
    for k in ('_poly', 'cost_F', '_cl_stable'):
        setattr(L, k, types.MethodType(getattr(I.Cond, k), L))
    return L


def conds(v):
    return [(v, s, f) for f in CUT for s in LS.SEE]


def lg(x):
    return np.log(x / (1 - x))


def leaky(v, s, f, kind='mono'):
    d = np.load(LS.fname(v, s, f))
    g, l = d[kind + '|gain'], d[kind + '|leak']
    return np.c_[g, 0 * g, 0 * g], np.c_[0 * g + 1, -l, 0 * g]


def splice(lo, hi, cut):
    return tuple(np.r_[x[:cut], y[cut:]] for x, y in zip(lo, hi))


def load(v, s, f):
    d = np.load(F.mname(v, s, f))
    r, J0 = F.families(d)
    return d, r, J0


def onepole():
    """mode by mode: one real pole + two zeros, OG of the IIR2 law; extra rms over the IIR2 optimum up to CUT."""
    out = {}
    for v in LS.WIND:
        t0, cs, cell, Ks = time.time(), conds(v), Q.Cell(LS.RM, LS.FS, v / LS.V0), []
        for c in cs:
            d, _, _ = load(*c)
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            Ks.append(K)
        L, sel = batch(Ks), np.arange(350 * len(cs))
        gl = [leaky(*c) for c in cs]
        b, a = (np.concatenate([x[i] for x in gl]) for i in (0, 1))
        st = lambda b, p: np.c_[b, lg(np.clip(p, 0.02, 0.9999)), 0 * p]
        law = [np.load(M.fname(*c)) for c in cs]
        S0 = [st(b, -a[:, 1]), st(np.concatenate([d['nc5|b'] for d in law]), np.concatenate([d['nc5|q'][:, 1] for d in law])),
              st(b[:, :1] * [1.5, -0.5, 0.1], -a[:, 1]), st(b[:, :1] * [1.2, -0.9, 0.4], 0.9 + 0 * b[:, 0]), st(b[:, :1] * [1, -0.3, 0], 0.97 + 0 * b[:, 0])]
        th, J = I.newton(L, 'one', T(np.array(S0)), sel, 80)
        for _ in range(3):                               # restart from the neighbouring modes
            i = torch.nan_to_num(J, nan=torch.inf).argmin(0)
            best = th[i, torch.arange(len(sel), device=D)].reshape(len(cs), 350, 5)
            th, J = I.newton(L, 'one', torch.stack([best[:, np.clip(AR + k, 0, 349)].reshape(-1, 5) for k in (0, -4, -1, 1, 4)]), sel, 40)
        i = J.argmin(0)
        J = bk.n(J.amin(0)).reshape(len(cs), 350)
        for k, c in enumerate(cs):
            d, _, J0 = load(*c)
            W, n = d['W'], CUT[c[2]]
            l = lambda i, j: 100 * (np.sqrt((J[k] * W)[i:j].sum() / (J0 * W)[i:j].sum()) - 1)
            out[c] = l(0, 9), l(9, 25), l(25, 50), l(50, 100) if n > 50 else np.nan, l(100, n) if n > 100 else np.nan
            print(*c, 'extra % modes 1-9, 10-25, 26-50, 51-100, 101-CUT:', np.round(out[c], 1), flush=True)
        print(f'{v:g} m/s: {time.time() - t0:.1f} s', flush=True)
    np.savetxt(f'{LS.OUT}/iir2_hybrid_onepole.csv', [[*c, *x] for c, x in out.items()], delimiter=',', fmt='%.4g', comments='',
               header='V_eff,seeing,flux,extra % modes 1-9,10-25,26-50,51-100,101-CUT')


def rts(x):
    """roots of x0 + x1 z^-1 + x2 z^-2: mean and signed half distance (> 0: two real roots, < 0: imaginary part of a pair)."""
    x0 = np.where(np.abs(x[..., 0]) < 1e-12, 1e-12, x[..., 0])
    m = -x[..., 1] / x0 / 2
    d = m ** 2 - x[..., 2] / x0
    return m, np.sign(d) * np.sqrt(np.abs(d))


def feats(b, a):
    """p1, p2, zeros (mean, half distance), 0.2 ln DC: what must not jump from one mode to the next."""
    (m, h), (zm, zh) = rts(a), rts(b)
    h = np.maximum(h, 0)
    return np.stack([m + h, m - h, np.clip(zm, -1.5, 1.5), np.clip(zh, -1.5, 1.5), 0.2 * np.log(np.maximum(b.sum(-1) / a.sum(-1), 1e-3))], -1)


def distinct(J, th, b, a, n=8):
    """the n best different minima of every mode: J (n, modes), th."""
    f, o = feats(b, a), np.argsort(J, 0)
    out = np.full((n, J.shape[1]), -1)
    for m in range(J.shape[1]):
        c = []
        for k in o[:, m]:
            if not np.isfinite(J[k, m]) or len(c) == n:
                break
            if all(np.abs(f[k, m] - f[q, m]).max() > 0.01 or abs(J[k, m] / J[q, m] - 1) > 1e-3 for q in c):
                c.append(k)
        out[:len(c), m] = c
    i, j = np.maximum(out, 0), np.arange(J.shape[1])
    return np.where(out < 0, np.inf, J[i, j]), th[i, j]


def follow(J, b, a, best, tol):
    """sequence of minima with the shortest path in feats (+ 0.01 per % of extra rms); tol: largest extra rms [%] of a mode."""
    l = 100 * (np.sqrt(np.maximum(J / best, 1)) - 1)
    f = feats(b, a)
    c = np.where(l <= np.maximum(tol, l.min(0) + 1e-6), 0.01 * l, np.inf)
    lev, back = c[:, 0], []
    for m in range(1, J.shape[1]):
        s = np.abs(f[:, m, None] - f[None, :, m - 1]).sum(-1) + lev[None]
        back.append(s.argmin(1))
        lev = c[:, m] + s.min(1)
    k = [int(lev.argmin())]
    for q in back[::-1]:
        k.append(int(q[k[-1]]))
    return np.array(k[::-1])


def modes(tol=3.0):
    """mode by mode (no smoothing): every local minimum with two real poles in [0, 1), then the sequence without jumps."""
    for v in LS.WIND:
        t0, cs, cell = time.time(), conds(v), Q.Cell(LS.RM, LS.FS, v / LS.V0)
        ds, Ks = [load(*c) for c in cs], []
        for c, (d, _, _) in zip(cs, ds):
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            Ks.append(K)
        L, N = batch(Ks), len(cs)
        mm = np.arange(max(CUT.values()))
        sel = (np.arange(N)[:, None] * 350 + mm).ravel()

        def start(b, a):
            m, h = rts(a)
            h = np.maximum(h, 1e-3)
            return np.concatenate([b, lg(np.clip(np.stack([m + h, m - h], -1), 0.01, 0.9999))], -1)

        S0 = []
        for k in range(0, 31, 2):                        # minima of iir2_families.py, poles made real
            S0.append(np.concatenate([np.nan_to_num(start(d['b'][k][mm], d['a'][k][mm])) for d, _, _ in ds]))
        for c2 in range(N):                              # laws of the other conditions: same solutions offered to everybody
            q = np.load(M.fname(*cs[c2]))
            S0.append(np.tile(start(q['nc5|b'][mm], q['nc5|a'][mm]), (N, 1)))
        S0.append(np.concatenate([start(*(x[mm] for x in leaky(*c))) for c in cs]))
        th, J = I.newton(L, 'pos', T(np.array(S0)), sel, 60)
        J, th = bk.n(J), bk.n(th)
        for _ in range(4):                               # hand every minimum over to the neighbouring modes
            b, a = (bk.n(x) for x in to_ba('pos', T(th)))
            J, th = distinct(np.nan_to_num(J, nan=np.inf), th, b, a)
            x = th.reshape(len(th), N, len(mm), 5)
            S1 = np.concatenate([x[:, :, np.clip(mm + k, 0, len(mm) - 1)] for k in (-1, 1)]).reshape(-1, len(sel), 5)
            t1, J1 = I.newton(L, 'pos', T(S1), sel, 50)
            J, th = np.concatenate([J, bk.n(J1)]), np.concatenate([th, bk.n(t1)])
        b, a = (bk.n(x) for x in to_ba('pos', T(th)))
        J, th = distinct(np.nan_to_num(J, nan=np.inf), th, b, a, 10)
        b, a = (bk.n(x) for x in to_ba('pos', T(th)))
        for i, c in enumerate(cs):
            n, (d, r, J0) = CUT[c[2]], ds[i]
            q = slice(i * len(mm), i * len(mm) + n)
            Ji, bi, ai = J[:, q], b[:, q], a[:, q]
            o = {}
            for key, k in (('best', Ji.argmin(0)), ('follow', follow(Ji, bi, ai, Ji.min(0), tol))):
                o[key] = splice((bi[k, AR[:n]], ai[k, AR[:n]]), (np.zeros((0, 3)),) * 2, n)
                o[key] = tuple(np.r_[x, y[n:]] for x, y in zip(o[key], leaky(*c)))
                o[key + '|J'] = Ji[k, AR[:n]] * d['W'][:n]
            ref = splice((d['b'][r['best'], AR], d['a'][r['best'], AR]), leaky(*c), n)
            rms = {k: np.sqrt(Q.frozen(cell, C.Controller('iir2', *x, AR), c[1], c[2])) for k, x in (('any', ref), ('best', o['best']), ('follow', o['follow']))}
            st = np.abs(np.diff(feats(*(x[:n] for x in o['follow'])), axis=0))[:, :4].max(1)
            jump = np.where(st > 0.15)[0] + 1
            sb = np.abs(np.diff(feats(*(x[:n] for x in o['best'])), axis=0))[:, :4].max(1)
            lo = 100 * (np.sqrt(o['follow|J'][:35].sum() / (J0 * d['W'])[:35].sum()) - 1)
            print(*c, f'hybrid {rms["follow"]:.2f} nm: {100 * (rms["follow"] / rms["any"] - 1):+.2f} % vs any poles (best real poles {100 * (rms["best"] / rms["any"] - 1):+.2f} %), '
                  f'modes 1-35 {lo:+.2f} %; steps > 0.15: {len(jump)} (best of each mode: {(sb > 0.15).sum()}) after modes {list(map(int, jump))}', flush=True)
            og = Q.og_of(LS.RM, c[1], rms['follow'] ** 2)
            np.savez(hname(*c), b=o['follow'][0], a=o['follow'][1], best_b=o['best'][0], best_a=o['best'][1], og=og, rms=rms['follow'], rms_best=rms['best'], rms_any=rms['any'],
                     jumps=jump, minJ=Ji * d['W'][:n], minb=bi, mina=ai)
        print(f'{v:g} m/s: {time.time() - t0:.0f} s', flush=True)


def from_feats(x):
    """b, a from feats()."""
    p1, p2, zm, zh, dc = np.moveaxis(x, -1, 0)
    n = np.stack([np.ones_like(zm), -2 * zm, zm ** 2 - np.sign(zh) * zh ** 2], -1)
    return (np.exp(5 * dc) * (1 - p1) * (1 - p2) / n.sum(-1))[..., None] * n, np.stack([np.ones_like(p1), -(p1 + p2), p1 * p2], -1)


def unjump(tol=3.0, wl=0.1, quiet=False):
    """remove the cheap jumps of modes(), no curve: each mode takes one of its own minima, a minimum of a mode close by, or a point
    between two of its own minima, if it costs the mode < tol % rms over its best; path with the least sum (step / 0.1)^2 + wl loss [%]."""
    tot = []
    for v in LS.WIND:
        cell = Q.Cell(LS.RM, LS.FS, v / LS.V0)
        for c in conds(v):
            n, h, (d, r, _) = CUT[c[2]], dict(np.load(hname(*c))), load(*c)
            raw = [h.get('raw_' + k, h[k]) for k in 'ba']
            K = I.Cond(cell.loop(c[1], c[2], d['og']))
            K.W = T(d['W'])
            J, mm = h['minJ'], np.arange(n)
            own = np.concatenate([feats(*(x[:n] for x in raw))[None], feats(h['minb'], h['mina'])])
            own[1:][~np.isfinite(J)] = np.nan
            cand = [own]
            for k in (1, 2, 3, 5, 8):
                for sg in (-k, k):
                    cand.append(own[:5, np.clip(mm + sg, 0, n - 1)])
            for i in range(4):
                for j in range(i + 1, 5):
                    cand += [((1 - q) * own[i] + q * own[j])[None] for q in (0.2, 0.4, 0.6, 0.8)]
            f = np.concatenate(cand)
            b, a = from_feats(np.nan_to_num(f, nan=0.5))
            # the minima themselves exactly (feats clips the zeros)
            b[:1], a[:1], b[1:len(own)], a[1:len(own)] = raw[0][:n], raw[1][:n], h['minb'], h['mina']
            tb, ta = T(b), T(a)
            ct = K._poly(tb) / K._poly(ta)
            J1 = K.cost_F(ct / (1 + ct * K.Pd), torch.arange(n, device=D))
            J1 = torch.where(K._cl_stable(tb, ta) & torch.isfinite(J1), J1, torch.inf)
            J1 = np.where(np.isfinite(f).all(-1), bk.n(J1), np.inf)
            l = 100 * (np.sqrt(np.maximum(J1 / J1.min(0), 1)) - 1)
            lc = np.where(l <= tol, wl * l, np.inf)
            f = np.nan_to_num(f)
            lev, back = lc[:, 0], []
            for m in range(1, n):
                s = ((f[:, m, None] - f[None, :, m - 1]) ** 2).sum(-1) / 0.01 + lev[None]
                back.append(s.argmin(1))
                lev = lc[:, m] + s.min(1)
            k = [int(lev.argmin())]
            for q in back[::-1]:
                k.append(int(q[k[-1]]))
            k = np.array(k[::-1])
            new = [np.r_[x[k, mm], y[n:]] for x, y in zip((b, a), raw)]
            run = lambda x: np.sqrt(Q.frozen(cell, C.Controller('iir2', *x, AR), c[1], c[2]))
            rms, rms0, full = run(new), run(raw), run((d['b'][r['best'], AR], d['a'][r['best'], AR]))
            st = lambda x: np.where(np.abs(np.diff(feats(*(y[:n] for y in x)), axis=0))[:, :4].max(1) > 0.15)[0] + 1
            s0, s1 = st(raw), st(new)
            lo = 100 * (np.sqrt(J1[k, mm][:9].sum() / J1.min(0)[:9].sum()) - 1)
            tot.append((len(s0), len(s1), 100 * (rms / rms0 - 1), lo))
            if not quiet:
                print(*c, f'{rms0:.2f} -> {rms:.2f} nm ({100 * (rms / rms0 - 1):+.2f} %, modes 1-9 {lo:+.2f} %); unconstrained IIR2 {full:.2f}; steps > 0.15: {len(s0)} -> {len(s1)}, after modes {list(map(int, s1))}', flush=True)
            h.update(b=new[0], a=new[1], raw_b=raw[0], raw_a=raw[1], rms=rms, rms_raw=rms0, rms_iir2=full, jumps=s1, og=Q.og_of(LS.RM, c[1], rms ** 2))
            np.savez(hname(*c), **h)
    x = np.array(tot)
    print(f'tol {tol:g} wl {wl:g}: steps {x[:, 0].sum():.0f} -> {x[:, 1].sum():.0f}; extra residual mean {x[:, 2].mean():.2f}, worst {x[:, 2].max():.2f} %; modes 1-9 worst {x[:, 3].max():.2f} %', flush=True)


def hname(v, s, f):
    return f'{LS.OUT}/iir2_minima/hybrid_V{v:g}_s{s:g}_f{f:g}.npz'


def plot():
    """coefficients of all the conditions (IIR2 | leaky above the switch), residuals vs the Wiener bound, csv."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    S, m = LS.S, AR + 1
    R = {c: np.load(hname(*c)) for v in LS.WIND for c in conds(v)}
    fig, ax = S.fig_mm(230, 230, 5, len(CUT), sharex=True, sharey='row')
    for (v, s, f), d in R.items():
        k, n, b, a = list(CUT).index(f), CUT[f], d['b'], d['a']
        (pm, ph), (zm, zh) = rts(a), rts(b)
        kw = dict(color=LS.COL[v], ls=LS.LS[s], lw=0.9)
        for r, y in enumerate((pm + np.maximum(ph, 0), pm - np.maximum(ph, 0), zm, np.maximum(-zh, 0), b.sum(1) / a.sum(1))):
            if r in (0, 4):                              # leak and DC gain of the leaky integrator go on above the switch
                ax[r, k].plot(m[n:], y[n:], alpha=0.45, **kw)
            ax[r, k].plot(m[:n], y[:n], **kw)
    for k, (f, n) in enumerate(CUT.items()):
        for r, (lab, yl) in enumerate((('Pole $p_1$ (leak above)', (0, 1.02)), ('Pole $p_2$', (-0.02, 1.02)), ('Zeros, real part', (-0.5, 1.1)), ('Zeros, |imag. part|', (0, 0.8)), ('DC gain', None))):
            x = ax[r, k]
            x.axvline(n + 0.5, color=S.RED, lw=0.8)
            x.set(xscale='log', xlim=(1, 350), **(dict(yscale='log') if yl is None else dict(ylim=yl)))
            x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
            if k == 0:
                x.set_ylabel(lab)
        ax[0, k].set_title(f'{f:g} e$^-$/ms/subap: IIR2 to mode {n}', fontsize=9.5)
        ax[-1, k].set_xlabel('KL mode')
    hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    hs += [Line2D([], [], color=S.GREY, ls=LS.LS[s], lw=1.5, label=f'seeing {s:g}″') for s in LS.SEE]
    fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/iir2_hybrid_coeffs.{e}')
    fig, ax = S.fig_mm(200, 175, 3, 3, sharex=True, sharey=True)
    with open(f'{LS.OUT}/iir2_hybrid_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'last IIR2 mode', 'wiener [nm]', 'hybrid [nm]', 'IIR2 per mode, unconstrained [nm]', 'leaky per mode [nm]', 'steps > 0.15 after modes'])
        for r, s in enumerate(LS.SEE):
            for c, v in enumerate(LS.WIND):
                y = []
                for f in CUT:
                    d, lk = R[v, s, f], np.load(LS.fname(v, s, f))
                    z = np.sqrt(lk['wiener']), float(d['rms']), float(d['rms_iir2']), np.sqrt(lk['mode|J'].sum())
                    y.append(z)
                    w.writerow([v, s, f, CUT[f], *(f'{x:.2f}' for x in z), ' '.join(map(str, d['jumps']))])
                y = np.array(y) / np.array(y)[:, :1]
                for i, (l, col) in enumerate((('Wiener bound', '#D62728'), ('Hybrid: IIR2 (real poles) to mode 50 / 100 / 150 / 200, smooth leaky above', '#2A78D6'), ('IIR2, optimum of each mode, no constraint', '#FF7F0E'), ('Leaky, optimum of each mode', '#000000'))):
                    ax[r, c].plot(list(CUT), y[:, i], color=col, ls='-' if i else ':', marker='o', ms=3.5, lw=1.6, label=l)
                ax[r, c].set(xscale='log', ylim=(0.97, 1.5), title=f'$V_{{eff}}$ {v:g} m/s, seeing {s:g}″')
                ax[r, c].set_xticks(list(CUT), [f'{f:g}' for f in CUT])
                ax[r, c].xaxis.set_minor_locator(NullLocator())
                if c == 0:
                    ax[r, c].set_ylabel('Residual / Wiener bound')
                if r == 2:
                    ax[r, c].set_xlabel('Flux [e$^-$/ms/subap]')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=1, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/iir2_hybrid_residual.{e}')


def spectra(v=15.0, s=1.5, f=50.0, *ms):
    """disturbance + |RTF|^2 and noise, aliasing + |NTF|^2 of the modes ms (default: around the first jump above mode 35): leaky, hybrid,
    and the coefficients of the mode before the first one shown applied to all of them (what 'no jump' would cost)."""
    d, lk = np.load(hname(v, s, f)), leaky(v, s, f)
    if not ms:
        j = [x for x in d['jumps'] if x > 35][0]
        ms = (j, j + 1, j + 2)
    ms = [int(x) for x in ms]
    p = ms[0] - 1                                        # 0-based index of the first mode shown
    same = [np.repeat(x[p:p + 1], 350, 0) for x in (d['b'], d['a'])]
    for m in ms:
        (pm, ph), (zm, zh) = rts(d['a'][m - 1]), rts(d['b'][m - 1])
        print(f'mode {m}: p1 {pm + max(ph, 0):.3f}, p2 {pm - max(ph, 0):.3f}, zeros {zm:.3f} ' + (f'+- {-zh:.3f} i' if zh < 0 else f'+- {zh:.3f}'))
    LS.spectra(v, s, f, modes=tuple(ms), og=d['og'], name='spectra_hybrid_m' + '-'.join(map(str, ms)), ctrls={
        'Leaky, smooth': ('#000000', '-', *lk), 'IIR2, this mode': ('#FF7F0E', '-', d['b'], d['a']),
        f'IIR2, coefficients of mode {ms[0]}': ('#2A78D6', '--', *same)})


if __name__ == '__main__':
    LS.init()
    dict(onepole=onepole, modes=modes, unjump=unjump, plot=plot, spectra=spectra)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
