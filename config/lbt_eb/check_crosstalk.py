"""Is the extra partial-correction error of check_alias_og.py crosstalk between the controlled modes?
Same screens / levels. For every screen the in-band part of the measurement, D = R [s(out + in) - s(out)], is split with the
Jacobian G_k of that screen (at half the in-band residual) and the mean matrix G = R IM_PC (SPECULA pcim, 69 screens):
  D = diag(G) x + offdiag(G) x + offdiag(G_k - G) x + diag(G_k - G) x + rest,   x = in-band residual
all the terms / OG (phase units). usage: python check_crosstalk.py run SIDE NSUB SEEING RMOD NSCREENS | plot SIDE SEEING RMOD"""
import sys, time
import numpy as np
OUT = '/raid1/mmenessini/results/lbt/eb_lbt_paper'


def run(side, n, s, rm, ns):
    import torch
    from astropy.io import fits
    import eb_lbt as E, lbt_setup as L, lbt_common as S, _backend as bk, ao_spectra as A, levels as LV
    from pyramid import Pyramid
    N = L.NMODES[n][0]
    E.ROOTS = OUT
    E.configure(side=side, nsub=n, nmodes=N, check=False)
    modes, mask = L.load_basis(side)
    M = bk.t(A.remove_piston(modes)[:N], bk.F64); idx = bk.t(np.flatnonzero(mask))
    p = L.pyramid(side, n, rm)
    py = Pyramid.from_specula(p['yml'], overrides=p['overrides'], pupil=mask, pupdata=p['pupdata'], binning=p['binning'])
    k = 2 * np.pi / py.lam_nm
    R = bk.t(fits.getdata(f'{E.CAL}/rec/pyr{rm:.1f}_{n}x{n}_{N}modes.fits', 1).astype(float), bk.F64)
    lev = [c for c in LV.GRID_LEVELS[n] if c != LV.PERFECT]
    img = lambda v: torch.zeros((v.shape[0], py.n * py.n), dtype=bk.F64, device=bk.DEV).index_copy_(1, idx, v).reshape(-1, py.n, py.n)
    Mi = img(M * k)
    sig = lambda ph: py.signal(img(ph[None] * k)[0]) @ R.T

    def jac(ph):                                              # (N, N): modes measured <- modes applied, per nm
        E1 = py.E * torch.exp(1j * img(ph[None] * k)[0])
        A0 = py._F(py._embed(E1)); b = py._bin((A0.abs() ** 2).mean(0)); f = b.sum() / py.cnt; s0 = py._comb(b) / f
        out = []
        for i in range(0, N, 6):
            dA = py._F(py._embed(1j * E1[None] * Mi[i:i + 6, None]))
            db = py._bin(2 * (A0.conj()[None] * dA).real.mean(1))
            out.append((py._comb(db) / f - s0 * db.sum(-1, keepdim=True) / b.sum()) @ R.T)
        return torch.cat(out).T
    t0, T, X2, res = time.time(), [], [], {}
    acc = {q: [] for q in range(len(lev))}
    G2 = [0] * len(lev)
    lam = torch.zeros(N, dtype=bk.F64, device=bk.DEV); nl = 0
    for ph in S.screens(A.atmosphere(L.YML[side], s), mask, 200, seed=3):
        lam += ((ph.double() @ M.T / M.shape[1]) ** 2).sum(0); nl += ph.shape[0]
    lam /= nl
    Gm = [R @ bk.t(fits.getdata(E.pcim_file(rm, s, c)).astype(float)[:, :N], bk.F64) for c in lev]
    done = 0
    for pair in S.screens(A.atmosphere(L.YML[side], s), mask, (ns + 1) // 2, seed=21):
        for ph in pair.double():
            if done == ns:
                break
            a = ph @ M.T / M.shape[1]; out = ph - a @ M; m0 = sig(out)
            for q, c in enumerate(lev):
                C = bk.t(LV.correction(c, side, N)[:N].copy(), bk.F64); x = a * (1 - C); inb = x @ M
                D = sig(out + inb) - m0
                Gk = jac(out + 0.5 * inb); G = Gm[q]; og = torch.diagonal(G)
                off = lambda Z: Z @ x - torch.diagonal(Z) * x
                acc[q].append(bk.n(torch.stack([x, D - G @ x, off(G), off(Gk - G), torch.diagonal(Gk - G) * x, D - Gk @ x, D - og * x])
                                   / torch.cat([torch.ones(1, N, device=bk.DEV), og.expand(6, N)])))
                G2[q] = G2[q] + Gk ** 2 / ns
            done += 1
    for q, c in enumerate(lev):
        C = bk.t(LV.correction(c, side, N)[:N].copy(), bk.F64); sx = lam * (1 - C) ** 2; og = torch.diagonal(Gm[q])
        o2 = lambda Z2: bk.n(((Z2 - torch.diag(torch.diagonal(Z2))) @ sx) / og ** 2)
        A7 = np.array(acc[q]); res[f't{q}'] = A7.var(0, ddof=1)       # (7, N) variances per mode, mean over the screens (slope null) removed
        res[f'mean{q}'] = A7.mean(0)
        res[f'user{q}'], res[f'inst{q}'] = o2(Gm[q] ** 2), o2(G2[q])     # rms off-diagonal, mean matrix / per-screen matrices
        res[f'G{q}'], res[f'Grms{q}'] = bk.n(Gm[q] / og[:, None]).astype(np.float32), bk.n(torch.sqrt(G2[q]) / og[:, None]).astype(np.float32)
        v = np.sqrt(res[f't{q}'].sum(1))
        print(f'{n}x{n} {c:9s} in-band {v[0]:5.0f} | extra term {v[1]:5.1f} | mean crosstalk: actual {v[2]:5.1f}, predicted from R IM_PC {np.sqrt(res[f"user{q}"].sum()):5.1f} | '
              f'per-screen crosstalk (fluctuation) {v[3]:5.1f}, predicted from rms of per-screen matrices {np.sqrt(res[f"inst{q}"].sum()):5.1f} | gain fluctuation {v[4]:5.1f} | '
              f'rest {v[5]:5.1f} | extra with only diag(G) removed {v[6]:5.1f} | mean of the extra term (removed) {np.sqrt((res[f"mean{q}"][1] ** 2).sum()):5.1f}', flush=True)
    np.savez(f'{OUT}/{side}/crosstalk_{n}_s{s:g}_rmod{rm:g}.npz', levels=lev, **res)
    print(f'{n}x{n}: {ns} screens, {time.time() - t0:.0f} s', flush=True)


def plot(side, s, rm):
    import lbt_common as S
    plt = S.plt
    f = plt.figure(figsize=(200 / 25.4 * S.PPI / 300, 160 / 25.4 * S.PPI / 300)); gs = f.add_gridspec(3, 4)
    cur = (('extra term', 1, 'k', '-'), ('mean crosstalk (R·IM$_{PC}$ off-diagonal)', 2, S.MB, '-'), ('per-screen crosstalk', 3, S.MO, '-'),
           ('gain fluctuation', 4, S.MG, '-'), ('higher order', 5, S.MP, '-'))
    for c, n in enumerate((40, 20, 13, 10)):
        d = np.load(f'{OUT}/{side}/crosstalk_{n}_s{s:g}_rmod{rm:g}.npz'); nl = len(d['levels'])
        T = [d[f't{q}'] for q in range(nl)]; x = [np.sqrt(t[0].sum()) for t in T]
        a = f.add_subplot(gs[0, c])
        for l, i, col, ls in cur:
            a.loglog(x, [np.sqrt(t[i].sum()) for t in T], ls, color=col, marker='o', ms=3, label=l)
        a.loglog(x, [np.sqrt(d[f'user{q}'].sum()) for q in range(nl)], ':', color=S.MB, marker='x', ms=4, label='rms off-diagonal of R·IM$_{PC}$ / OG')
        a.set(title=f'{n}×{n}', xlabel='in-band residual [nm]')
        a.xaxis.set_minor_formatter(S.matplotlib.ticker.NullFormatter()); a.xaxis.set_major_locator(S.matplotlib.ticker.FixedLocator((20, 50, 100, 200, 500)))
        a.xaxis.set_major_formatter(S.matplotlib.ticker.FormatStrFormatter('%g'))
        b = f.add_subplot(gs[1, c]); q = nl - 2; j = np.arange(1, T[q].shape[1] + 1)
        for l, i, col, ls in cur[:4]:
            b.loglog(j, np.sqrt(T[q][i]), ls, color=col, lw=0.9)
        b.loglog(j, np.sqrt(T[q][0]), '--', color=S.GREY, lw=0.9, label='in-band residual'); b.set(xlabel='mode', title=f'per mode, {x[q]:.0f} nm residual')
        if c == 0:
            a.set_ylabel('total [nm rms]'); b.set_ylabel('per mode [nm rms]'); f.legend(*a.get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=8); b.legend(fontsize=7)
        if c < 2:
            for w, (key, tt) in enumerate((('G', 'mean matrix R·IM$_{PC}$ / OG'), ('Grms', 'rms of per-screen matrices / OG'))):
                e = f.add_subplot(gs[2, 2 * c + w]); im = e.imshow(np.log10(np.abs(d[f'{key}{q}']) + 1e-6), vmin=-3, vmax=0, cmap='Blues', interpolation='nearest')
                e.grid(False); e.set(title=f'{n}×{n}: {tt}', xlabel='applied mode', ylabel='measured mode'); e.title.set_fontsize(8)
                f.colorbar(im, ax=e, label='log$_{10}$')
    p = f'{OUT}/{side}/crosstalk_s{s:g}_rmod{rm:g}.png'; f.savefig(p); print(p)


if __name__ == '__main__':
    a = sys.argv
    run(a[2], int(a[3]), float(a[4]), float(a[5]), int(a[6])) if a[1] == 'run' else plot(a[2], float(a[3]), float(a[4]))
