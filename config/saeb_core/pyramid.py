"""Pyramid WFS (circular modulation, field stop): diffractive model, its exact linearisation around
a flat wavefront for phase AND log-amplitude, and the adjoints of both (for the analytic covariance
and spectral models). Batched on the compute backend (_backend.DEV), complex128.

Signals are SPECULA's PyrSlopec signals, normalised by the flux of the SAME frame (the linearisation keeps the
normalisation term):
- 'slopes_from_intensity' (default): the 4 pupil images on the valid pixels (A, B, C, D), divided by the mean flux
  per valid pixel (total / (4 n_valid));
- slopes (slopes=True, PyrSlopec default normalisation): sx = A + B - C - D, sy = B + C - A - D (signal order
  sx, sy), divided by the mean flux per subaperture (total / n_valid).
Detector: the focal-plane image (N x N FFT plane) is rebinned to the toccd_side x toccd_side pyramid image by area
weighting (SPECULA toccd / overlap_weights: any N / toccd_side ratio), centred in the camera frame
(output_resolution), and summed over binning x binning camera pixels (SPECULA CCD binning).
"""
import numpy as np
import torch
import _backend as bk


class Pyramid:
    def __init__(self, n_pup, os, pad=2.5, sep=0.6, pupil=None, fp_radius=None, rmod=0.0,
                 n_mod=None, flux_norm=True, valid_idx=None, slopes=False, det=None):
        """n_pup: simulation pixels across the pupil; os: simulation pixels per detector pixel.
        pad: FFT size / n_pup (focal sampling in pixels per lambda/D); sep: pupil-image offset from
        the centre / n_pup (each axis); pupil: (n_pup, n_pup) bool mask (default: full disc);
        fp_radius: field-stop radius [focal pixels] (None: none); rmod: modulation radius [lambda/D];
        n_mod: modulation points (default SPECULA's round(2 rmod) * 4); flux_norm: normalise by the
        instantaneous total flux (SPECULA), else by the reference flux; valid_idx: (nv, 4) flat
        indices of the valid pixels of each pupil image in the (N/os)^2 detector (SPECULA pupdata
        ind_pup, signal order A, B, C, D); default: pixels more than half inside the pupil.
        slopes: sx, sy signals instead of the 4 intensities (see the module docstring).
        det: dict(side, frame, binning): general detector (any os = N / side, need not be an integer):
        toccd_side, camera frame (output_resolution) and CCD binning; valid_idx are then flat indices in
        the binned frame (frame // binning)^2, as in the SPECULA pupdata of that frame."""
        self.n, self.os, self.rmod, self.flux_norm, self.slopes = n_pup, os, rmod, flux_norm, slopes
        N = int(np.ceil(pad * n_pup / 2 - 1e-9) * 2)
        self.N, self.shift = N, sep * n_pup          # pupil-image offset [FFT pixels], not necessarily an integer
        c = (np.arange(n_pup) - (n_pup - 1) / 2) / (n_pup / 2)
        X, Y = np.meshgrid(c, c)
        P = (X ** 2 + Y ** 2 <= 1.0) if pupil is None else np.asarray(pupil, bool)
        self.P = P
        # pyramid tip on a focal-pixel corner, as in SPECULA: the field gets a half-pixel focal
        # shift (tilt below) and the faces / field stop are symmetric about U, V = -1/2
        u = np.fft.fftfreq(N) * N + 0.5
        U, V = np.meshgrid(u, u)
        mask = np.exp(2j * np.pi * self.shift * (np.abs(U) + np.abs(V)) / N)
        if fp_radius is not None:
            mask = mask * (U ** 2 + V ** 2 <= fp_radius ** 2)
        self.o0 = N // 2 - n_pup // 2
        c0 = self.o0
        sh = int(round(self.shift))
        self.win = [((c0 + sy) % N, (c0 + sx) % N) for sy in (-sh, sh) for sx in (-sh, sh)]
        if det is None:
            nd = n_pup // os
            self.nd = nd
            self.valid = P.reshape(nd, os, nd, os).mean((1, 3)) > 0.5
            self.nv = int(self.valid.sum())
        npt = 1 if rmod == 0 else int(n_mod or max(1, round(2 * rmod)) * 4)
        al = 2 * np.pi * np.arange(npt) / npt
        ix = np.arange(n_pup) + N // 2 - n_pup // 2
        half = np.exp(-1j * np.pi * (ix[None, :] + ix[:, None]) / N)
        E = np.array([P * half * np.exp(1j * np.pi * rmod * (X * np.cos(a) + Y * np.sin(a))) for a in al])
        self.mask = bk.t(mask, bk.C128)
        self.E = bk.t(E, bk.C128)                                    # (npt, n, n)
        self.Pt = bk.t(P, bk.F64)
        if det is not None:
            assert valid_idx is not None, 'a general detector needs the pupdata indices'
            gidx, gw = self._det_weights(np.asarray(valid_idx), N, **det)
        else:
            rows, cols = np.nonzero(self.valid)
            if valid_idx is None:                      # detector (row, col) of each signal, per pupil
                rc = [(y // os + rows, x // os + cols) for (y, x) in self.win]
            else:
                valid_idx = np.asarray(valid_idx)
                self.nv = valid_idx.shape[0]
                rc = [divmod(valid_idx[:, q], N // os) for q in range(4)]
            g = []                                     # gather index (4 nv, os^2) into the flat N*N plane
            for r, c_ in rc:
                yy = (r[:, None, None] * os + np.arange(os)[None, :, None]) % N
                xx = (c_[:, None, None] * os + np.arange(os)[None, None, :]) % N
                g.append((yy * N + xx).reshape(self.nv, os * os))
            gidx = np.concatenate(g)
            gw = np.ones(gidx.shape)
        self.gidx, self.gw = bk.t(gidx, torch.int64), bk.t(gw, bk.F64)
        self.cnt = self.nv if slopes else 4 * self.nv               # signals normalised by total / cnt
        self.A0 = self._F(self._embed(self.E))                       # (npt, N, N)
        I0 = (self.A0.abs() ** 2).mean(0)
        b0 = self._bin(I0)
        self.b0 = b0
        self.norm = float(b0.sum()) / self.cnt                       # mean flux per valid pixel / subaperture
        self.s_ref = self._comb(b0) / self.norm                      # intensities: sums to 4 nv

    def _det_weights(self, valid_idx, N, side, frame, binning=1):
        """gather indices and weights (4 nv, K) of the valid binned pixels in the flat N x N plane: SPECULA's
        toccd (overlap_weights N -> side), centred in the frame x frame camera, then binning x binning sums."""
        from specula.lib.toccd import overlap_weights
        iw, ww = overlap_weights(N, side)                     # (side, k)
        off = (frame - side) // 2 if frame >= side else -((side - frame) // 2)
        fb = frame // binning
        self.nv = valid_idx.shape[0]

        def axis(p):                                          # binned pixel -> (idx, w) over the N axis
            cam = p[:, None] * binning + np.arange(binning)[None, :] - off          # (n, b) toccd pixels
            ok = (cam >= 0) & (cam < side)
            cam = np.clip(cam, 0, side - 1)
            idx = iw[cam].reshape(len(p), -1)                                      # (n, b k)
            w = (ww[cam] * ok[..., None]).reshape(len(p), -1)
            return idx, w
        G, W = [], []
        for q in range(4):
            r, c = divmod(valid_idx[:, q].astype(np.int64), fb)
            ir, wr = axis(r)
            ic, wc = axis(c)
            G.append((ir[:, :, None] * N + ic[:, None, :]).reshape(self.nv, -1))
            W.append((wr[:, :, None] * wc[:, None, :]).reshape(self.nv, -1))
        return np.concatenate(G), np.concatenate(W)

    def _comb(self, b):
        """(..., 4 nv) pupil intensities A, B, C, D -> signals (intensities, or sx, sy)."""
        if not self.slopes:
            return b
        A, B, C, D = b.split(self.nv, -1)
        return torch.cat([A + B - C - D, B + C - A - D], -1)

    def _comb_T(self, s):
        if not self.slopes:
            return s
        sx, sy = s.split(self.nv, -1)
        return torch.cat([sx - sy, sx + sy, sy - sx, -sx - sy], -1)

    @classmethod
    def from_specula(cls, params, overrides=None, pupil=None, pupdata=None, binning=None, slopes=None, **kw):
        """Geometry of SPECULA's ModulatedPyramid. params: yml path or dict with 'main' and 'pyr';
        overrides: dict merged into 'pyr' (e.g. pup_diam, pup_dist, mod_amp); pupdata: SPECULA
        pupdata FITS (valid pixels and signal order of the real chain), on the (binned) camera frame.
        binning: CCD binning (default: params['ocam']['binning'] or 1); slopes: sx, sy signals (default: not
        params['pyr_slopes']['slopes_from_intensity'])."""
        import yaml
        import specula
        specula.init(-1)
        from specula.data_objects.simul_params import SimulParams
        from specula.processing_objects.modulated_pyramid import ModulatedPyramid
        if isinstance(params, str):
            with open(params) as f:
                params = yaml.safe_load(f)
        m, p = params['main'], {**params['pyr'], **(overrides or {})}
        if binning is None:
            binning = int(params.get('ocam', {}).get('binning', 1))
        if slopes is None:
            slopes = not params.get('pyr_slopes', {}).get('slopes_from_intensity', False)
        sp = SimulParams(pixel_pupil=m['pixel_pupil'], pixel_pitch=m['pixel_pitch'],
                         time_step=m.get('time_step', 1e-3))
        keys = ('wavelengthInNm', 'fov', 'pup_diam', 'output_resolution', 'mod_amp', 'pup_dist',
                'fft_res', 'mod_step', 'pup_margin', 'fov_errinf', 'fov_errsup', 'min_pup_dist')
        sp_pyr = ModulatedPyramid(sp, **{k: p[k] for k in keys if k in p})
        n_pup, N = m['pixel_pupil'], sp_pyr.fft_totsize
        assert sp_pyr.fft_sampling == n_pup, 'SPECULA resamples the pupil (field of view larger than the pupil grid gives)'
        side = sp_pyr.toccd_side
        os = N / side
        if pupdata is not None:
            from astropy.io import fits
            # pupdata indices refer to the (binned) camera frame (output_resolution / binning), where SPECULA centres
            # the toccd_side x toccd_side pyramid image: 10x10 / 20x20 use 30 / 60 px of the 120 px frame
            frame = int(p['output_resolution'])
            idx = fits.getdata(pupdata, 1).astype(np.int64)
            fb = frame // binning
            assert idx.max() < fb * fb, 'pupdata indices outside the (binned) camera frame'
            kw['valid_idx'], kw['det'] = idx, dict(side=side, frame=frame, binning=binning)
        else:
            assert binning == 1 and float(os).is_integer() and n_pup % int(os) == 0, \
                'non-integer detector binning: give the pupdata'
            os = int(os)
        out = cls(n_pup, os, pad=N / n_pup, sep=p['pup_dist'] * N / side / 2 / n_pup, pupil=pupil,
                  fp_radius=sp_pyr.fp_masking * N / 2, rmod=p['mod_amp'], n_mod=sp_pyr.mod_steps, slopes=slopes, **kw)
        out.lam_nm = float(p['wavelengthInNm'])
        out.geometry = dict(N=N, os=os, side=side, binning=binning, slopes=slopes, pup_dist=p['pup_dist'],
                            pup_diam=p['pup_diam'], fp_radius=sp_pyr.fp_masking * N / 2, mod_amp=p['mod_amp'],
                            mod_steps=sp_pyr.mod_steps, lam_nm=out.lam_nm)
        return out

    # -- optics (batched over leading dims)
    def _embed(self, f):
        g = torch.zeros(f.shape[:-2] + (self.N, self.N), dtype=bk.C128, device=f.device)
        g[..., self.o0:self.o0 + self.n, self.o0:self.o0 + self.n] = f
        return g

    def _crop(self, g):
        return g[..., self.o0:self.o0 + self.n, self.o0:self.o0 + self.n]

    def _F(self, E):
        return torch.fft.ifft2(self.mask * torch.fft.fft2(E))

    def _FH(self, A):
        return torch.fft.ifft2(self.mask.conj() * torch.fft.fft2(A))

    def _bin(self, I):
        """(..., N, N) detector plane -> (..., 4 nv) signal (unnormalised)."""
        return (I.reshape(I.shape[:-2] + (-1,))[..., self.gidx] * self.gw).sum(-1)

    def _bin_T(self, s):
        W = torch.zeros(s.shape[:-1] + (self.N * self.N,), dtype=s.dtype, device=s.device)
        W.index_add_(-1, self.gidx.ravel(), (s.unsqueeze(-1) * self.gw).reshape(s.shape[:-1] + (-1,)))
        return W.reshape(s.shape[:-1] + (self.N, self.N))

    def _norm_lin(self, b):
        u = b / self.norm
        s = self._comb(u)
        return s - self.s_ref * u.sum(-1, keepdim=True) / self.cnt if self.flux_norm else s

    def _norm_T(self, s):
        u = self._comb_T(s)
        if self.flux_norm:
            u = u - (s * self.s_ref).sum(-1, keepdim=True) / self.cnt
        return u / self.norm

    def _lin(self, x, kind):
        """x (B, n, n) real -> (B, 4 nv); kind 'phase' (i E x) or 'amp' (E x)."""
        x = bk.t(x, bk.F64)
        fac = 1j if kind == 'phase' else 1.0
        dA = self._F(self._embed(fac * self.E[None] * x[:, None]))           # (B, npt, N, N)
        dI = 2 * (self.A0.conj()[None] * dA).real.mean(1)
        return self._norm_lin(self._bin(dI))

    def _lin_T(self, s, kind):
        s = bk.t(s, bk.F64)
        W = self._bin_T(self._norm_T(s))                                       # (B, N, N)
        g = self._crop(self._FH(W[:, None] * self.A0[None])) * self.E.conj()[None]
        return 2 * (g.imag if kind == 'phase' else g.real).mean(1) * self.Pt

    # -- public (phi, chi in rad / nepers on the pupil grid; batched (B, n, n) or single (n, n))
    def signal(self, phi):
        """nonlinear normalised signal minus reference."""
        phi = bk.t(phi, bk.F64)
        A = self._F(self._embed(self.E * torch.exp(1j * phi)))
        b = self._bin((A.abs() ** 2).mean(0))
        return self._comb(b) / (b.sum() / self.cnt if self.flux_norm else self.norm) - self.s_ref

    @staticmethod
    def _batched(f, x, kind, single_dim, chunk):
        x = bk.t(x)
        single = x.dim() == single_dim
        x = x[None] if single else x
        out = torch.cat([f(x[i:i + chunk], kind) for i in range(0, x.shape[0], chunk)])
        return out[0] if single else out

    def signal_lin(self, phi, chunk=8):
        return self._batched(self._lin, phi, 'phase', 2, chunk)

    def signal_lin_T(self, s, chunk=8):
        return self._batched(self._lin_T, s, 'phase', 1, chunk)

    def amp_lin(self, chi, chunk=8):
        return self._batched(self._lin, chi, 'amp', 2, chunk)

    def amp_T(self, s, chunk=8):
        return self._batched(self._lin_T, s, 'amp', 1, chunk)

    def noise_var(self, n_ph_pix):
        """Photon-noise variance of each normalised signal, n_ph_pix photons per valid pixel (a slope sums the
        variances of its 4 pixels; sx and sy of a subaperture are also correlated, not returned here)."""
        q = (self._comb(self.b0) if not self.slopes else self.b0.reshape(4, -1).sum(0).repeat(2)) / self.norm
        return q * self.cnt / (4 * self.nv * n_ph_pix)


def dot_test(py, seed=0):
    """<s, L phi> vs <L^T s, phi> for phase and log-amplitude."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((py.n, py.n)) * py.P
    s = rng.standard_normal(4 * py.nv)
    out = []
    for f, fT in ((py.signal_lin, py.signal_lin_T), (py.amp_lin, py.amp_T)):
        out.append((float(s @ bk.n(f(x))), float(np.sum(x * bk.n(fT(s))))))
    return out
