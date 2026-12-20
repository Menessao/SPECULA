"""
Slow / fast solutions of the IIR2 controller, mode by mode (conditions of leaky_smooth.py without 20 and 200 e-).

usage (config/ekarus, specula env, AO_DEVICE=cuda:N), needs the iir2_law_* files of iir2_law.py (OG, Wiener bound, starts):
  python iir2_families.py minima K N             # every local minimum of every mode, part K of N (resumable)
  python iir2_families.py select                 # csv, coefficient figures
  python iir2_families.py spectra V SEEING FLUX [MODES ...]
Results: results/ekarus/eb_ekarus/40x40_350modes/leaky_smooth/iir2_minima, iir2_families_*

The cost of a mode has two good minima: 'fast' = two real poles, 'slow' = resonant complex-conjugate poles (0.93 +- 0.2 i).
Choice by residual, max |S| and jumps along the modes (2026-12-20): |S| peaks within ~1.5 dB of each other, so the jumps and the
residual decide. Modes <= LOW: best minimum. Above: fast below the switch mode, slow from it on; SWITCH depends on the flux only.
"""
import os
import csv
import sys
import time
import numpy as np
import torch
import _backend as bk
import ao_control as C
import eb_ekarus as E
import sensitivity_ekarus as Q
import leaky_smooth as LS
import iir_smooth as I
from iir2_law import T, D, to_ba, fname

FLUX, LOW = (2.0, 10.0, 50.0, 100.0), 35
SWITCH = {2.0: 36, 10.0: 36, 50.0: 150, 100.0: 200}      # first slow mode
AR = np.arange(350)


def mname(v, s, f):
    return f'{LS.OUT}/iir2_minima/V{v:g}_s{s:g}_f{f:g}.npz'


def minima(k=0, n=1):
    """J / Wiener, Newton decrement, min / max Hessian eigenvalue, noise gain, b, a of every start (starts x modes)."""
    os.makedirs(f'{LS.OUT}/iir2_minima', exist_ok=True)
    k, n = int(k), int(n)
    th0, fam0 = C._starts('iir2', 10, 1)
    b0, a0 = (bk.n(x) for x in C._theta_to_ba('iir2', T(th0), torch.as_tensor(fam0, device=D)))
    order = [(v, s, f) for v in LS.WIND for f in FLUX for s in LS.SEE][k::n]
    cells = {}
    for v,s,f in order:
      t0=time.time(); d=np.load(fname(v,s,f))
      out=mname(v,s,f)
      if os.path.exists(out): continue
      if v not in cells: cells.clear(); torch.cuda.empty_cache(); cells[v]=Q.Cell(LS.RM,LS.FS,v/LS.V0)
      L=cells[v].loop(s,f,d['og']); K=I.Cond(L); K.W=T(d['W'])
      wt=bk.n(K.Sp[0])*0  # noise gain weights: white spectrum on the condensed bins
      e=[0.5]
      while e[-1]<L.N/2+.5: e.append(e[-1]+max(1,round(min(I.BIN*e[-1],I.WMAX*L.N))))
      ix=torch.as_tensor(np.searchsorted(np.array(e),np.arange(L.N//2+1)),device=D)
      wn=torch.zeros(int(ix.max())+1,dtype=torch.float64,device=D).index_add_(0,ix,L.wts); wn=wn/wn.sum()
      extra=[(d['mode|b'],d['mode|a']),(d['nc5|b'],d['nc5|a'])]
      for g in LS.FLUX:
        if g!=f:
          q=np.load(fname(v,s,g)); extra.append((q['mode|b'],q['mode|a']))
      def solve(b,a,its):
       R=[]
       for m in np.array_split(np.arange(350),10):
        th,J=I.newton(K,'any',T(I.from_ba('any',b[:,m],a[:,m])),m,its)
        J,g,H=I.derivs(K,'any',th,m)
        e_,V=torch.linalg.eigh(torch.nan_to_num(H)); gv=(V.mT@g[...,None])[...,0]
        dec=0.5*(gv**2/(e_.abs()+1e-9*e_.abs().amax(-1,keepdim=True))).sum(-1)/J
        neg=e_[...,0]/e_[...,-1]
        bb,aa=to_ba('any',th); c=K._poly(bb)/K._poly(aa); F=c/(1+c*K.Pd); ng=((F*K.Pd).abs()**2*wn).sum(-1)
        R.append([bk.n(x) for x in (J,dec,neg,ng,bb,aa)])
       return [np.concatenate(x,1) for x in zip(*R)]
      full=lambda x:np.repeat(x[:,None],350,1)
      R=solve(np.concatenate([full(b0)]+[x[0][None] for x in extra]),np.concatenate([full(a0)]+[x[1][None] for x in extra]),50)
      for it in range(2):                                   # follow the slow (complex) and fast (real) families along the modes
        J,dec,neg,ng,bb,aa=R; ok=np.isfinite(J)&(dec<1e-5)&(neg>-1e-5); cp=aa[...,1]**2<4*aa[...,2]
        Bn,An=[],[]
        for fam in (cp,~cp&(aa[...,2]<0.5)):
          JJ=np.where(ok&fam,J,np.inf); i=JJ.argmin(0); has=np.where(np.isfinite(JJ.min(0)))[0]
          if not len(has): continue
          for sh in (-6,-2,-1,1,2,6):
            tgt=np.clip(np.arange(350)+sh,0,349); src=has[np.abs(has[:,None]-tgt[None]).argmin(0)]
            Bn.append(bb[i[src],src]); An.append(aa[i[src],src])
        R2=solve(np.array(Bn),np.array(An),50)
        R=[np.concatenate([x,y],0) for x,y in zip(R,R2)]
      np.savez(out,**dict(zip(('J','dec','neg','ng','b','a'),R)),og=d['og'],W=d['W'],J0=d['mode|J'])
      print(v,s,f,f'{time.time()-t0:.0f}s',flush=True)


def families(d):
    """index of the best converged minimum per mode: slow, fast (-1: none) and best; J / Wiener of the best."""
    J, a = d['J'], d['a']
    ok, cp, r = np.isfinite(J) & (d['dec'] < 1e-5) & (d['neg'] > -1e-5), a[..., 1] ** 2 < 4 * a[..., 2], {}
    for k, m in (('slow', cp), ('fast', ~cp)):
        JJ = np.where(ok & m, J, np.inf)
        r[k] = np.where(np.isfinite(JJ.min(0)), JJ.argmin(0), -1)
    JJ = np.where(d['dec'] < 1e-5, J, np.inf)
    r['best'] = JJ.argmin(0)
    return r, JJ.min(0)


def choose(d, sw):
    r, J0 = families(d)
    k = np.where(AR < LOW, r['best'], np.where(AR + 1 < sw, r['fast'], r['slow']))
    miss = k < 0                                         # the family does not exist there: best minimum
    k = np.where(miss, r['best'], k)
    return k, miss, (J0 * d['W'])


def select():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    S, m, R = LS.S, AR + 1, {}
    with open(f'{LS.OUT}/iir2_families_summary.csv', 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['V_eff [m/s]', 'seeing', 'flux [e-/ms/subap]', 'first slow mode', 'optimum of each mode [nm]', 'chosen [nm]', 'loss % all',
                    'loss % modes 36-100', 'loss % modes 101-200', 'loss % modes 201-350', 'modes without the family'])
        for v in LS.WIND:
            for s in LS.SEE:
                for f in FLUX:
                    d = np.load(mname(v, s, f))
                    k, miss, J0 = choose(d, SWITCH[f])
                    b, a, J = d['b'][k, AR], d['a'][k, AR], d['J'][k, AR] * d['W']
                    R[v, s, f] = b, a
                    l = lambda i, j: 100 * (np.sqrt(J[i:j].sum() / J0[i:j].sum()) - 1)
                    row = [v, s, f, SWITCH[f], *(f'{np.sqrt(x.sum()):.2f}' for x in (J0, J)), *(f'{l(*x):.2f}' for x in ((0, 350), (35, 100), (100, 200), (200, 350))), ' '.join(map(str, m[miss]))]
                    w.writerow(row)
                    print(*row)
                    np.savetxt(f'{LS.OUT}/iir2_families_V{v:g}_s{s:g}_f{f:g}_per_mode.csv', np.c_[m, b, a[:, 1:], d['og'], np.sqrt(J), np.sqrt(J0)],
                               delimiter=',', comments='', fmt='%.9g', header='mode,b0,b1,b2,a1,a2,og,rms_nm,rms_best_nm')
    rt = lambda x: np.array([sorted(np.roots(y), key=lambda z: (z.real, z.imag)) for y in x])
    hs = [Line2D([], [], color=LS.COL[v], lw=2, label=f'$V_{{eff}}$ {v:g} m/s') for v in LS.WIND]
    hs += [Line2D([], [], color=S.GREY, ls=LS.LS[s], lw=1.5, label=f'seeing {s:g}″') for s in LS.SEE]
    rows = (('Poles, real part', lambda b, a: rt(a).real, (-1.02, 1.02)), ('Poles, |imag. part|', lambda b, a: np.abs(rt(a).imag[:, :1]), (0, 0.5)),
            ('Zeros, real part', lambda b, a: rt(b).real, (-1.5, 1.5)), ('Zeros, |imag. part|', lambda b, a: np.abs(rt(b).imag[:, :1]), (0, 1)),
            ('DC gain', lambda b, a: (b.sum(1) / a.sum(1))[:, None], None))
    fig, ax = S.fig_mm(230, 230, len(rows), len(FLUX), sharex=True, sharey='row')
    for c, f in enumerate(FLUX):
        for r, (lab, fun, yl) in enumerate(rows):
            x = ax[r, c]
            for (v, s, g), (b, a) in R.items():
                if g == f:
                    x.plot(m, fun(b, a), color=LS.COL[v], ls=LS.LS[s], lw=0.9)
            x.axvline(SWITCH[f], color=S.RED, lw=0.8)
            x.set(xscale='log', xlim=(1, 350), **(dict(yscale='log') if yl is None else dict(ylim=yl)))
            x.xaxis.set_major_formatter(FuncFormatter(lambda u, _: f'{u:g}'))
            if c == 0:
                x.set_ylabel(lab)
        ax[0, c].set_title(f'{f:g} e$^-$/ms/subap')
        ax[-1, c].set_xlabel('KL mode')
    fig.legend(handles=hs, loc='outside lower center', ncol=6, fontsize=9.5)
    for e in ('png', 'pdf'):
        fig.savefig(f'{LS.OUT}/iir2_families_coeffs.{e}')


def spectra(v=20.0, s=1.5, flux=2.0, *modes):
    d, law = np.load(mname(v, s, flux)), np.load(fname(v, s, flux))
    r, _ = families(d)
    modes = tuple(int(x) for x in modes) or (150, 200, 250)
    for k in ('slow', 'fast'):
        print('no', k, 'minimum at modes', [x for x in modes if r[k][x - 1] < 0])
    q = {k: [np.where((r[k] < 0)[:, None], np.nan, d[y][r[k], AR]) for y in 'ba'] for k in ('slow', 'fast')}     # nan: not drawn
    LS.spectra(v, s, flux, modes=modes, og=d['og'], name='spectra_iir2_families', ctrls={
        'Leaky, smooth': ('#000000', '-', law['leaky|b'], law['leaky|a']),
        'IIR2 slow (complex poles)': ('#FF7F0E', '-', *q['slow']), 'IIR2 fast (real poles)': ('#2A78D6', '--', *q['fast'])})


if __name__ == '__main__':
    LS.init()
    dict(minima=minima, select=select, spectra=spectra)[sys.argv[1]](*[float(x) for x in sys.argv[2:]])
