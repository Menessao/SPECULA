"""
Exact causal Wiener bound for a sampled-data AO loop:
frame-averaging WFS, ZOH command at loop rate, latency tau_c, LTI DM G(f).
(Reference implementation, kept unchanged: ao_control.py is the vectorised/GPU version.)

Units: time in frames (T = 1), frequency in units of fs.

Cost  J = tr Sigma_phi + int tr[Gamma F S_p F^H] - 2 Re int tr[F Xi]   (dw/2pi)
  S_p(w)   = sum_n sinc^2(f_n) [S_phi + S_pa + S_ap + S_a](f_n) + Sigma_n
  Gamma(w) = sum_n sinc^2(f_n) G(f_n)^H G(f_n)
  Xi(w)    = sum_n sinc^2(f_n) exp(-2i pi f_n Delta) [S_phi + S_aphi](f_n) G(f_n)
  f_n = w/2pi + n,  Delta = 1 + tau_c
Continuous CPSD convention: E[x(t+tau) y(t)^T] = int S_xy(f) exp(+2i pi f tau) df.

Bound: S_p = L L^H, Gamma = M^H M (L, M causal, minimum phase),
       K = M^-H Xi^H L^-H,   J* = tr Sigma_phi - sum_{l>=0} ||K_l||_F^2
       F_opt = M^-1 [K]_+ L^-1
"""
import numpy as np


def fold(fun, N, nfold):
    """Sum fun(f_n) over aliases; fun returns array (..., Nf) or (Nf, M, M)."""
    w = np.arange(N) / N            # f in [0,1) cycles/frame
    acc = None
    for n in range(-nfold, nfold + 1):
        v = fun(w + n)
        acc = v if acc is None else acc + v
    return acc


def plus_wilson(g):
    """Causal part of a matrix sequence on the grid; lag 0 -> upper triangle + half diag."""
    gam = np.fft.ifft(g, axis=0)
    N = g.shape[0]
    gp = np.zeros_like(gam)
    g0 = gam[0]
    gp[0] = np.triu(g0, 1) + np.diag(np.diag(g0)) / 2
    gp[1:N // 2] = gam[1:N // 2]
    return np.fft.fft(gp, axis=0)


def wilson(S, tol=1e-12, maxit=200):
    """Matrix spectral factorisation S(w) = psi psi^H, psi causal min-phase.
    S: (N, M, M) Hermitian PD on uniform grid w_m = 2 pi m / N (numpy fft convention)."""
    N, M, _ = S.shape
    R0 = np.real(np.fft.ifft(S, axis=0)[0])
    psi = np.broadcast_to(np.linalg.cholesky(R0).astype(complex), S.shape).copy()
    I = np.eye(M)
    for it in range(maxit):
        pinv = np.linalg.inv(psi)
        g = pinv @ S @ np.conj(np.swapaxes(pinv, 1, 2)) + I
        psi_new = psi @ plus_wilson(g)
        err = np.max(np.abs(psi_new - psi)) / np.max(np.abs(psi))
        psi = psi_new
        if err < tol:
            break
    return psi, it


def cepstral(S):
    """Scalar minimum-phase factor: S = |L|^2, L causal."""
    N = S.shape[0]
    c = np.fft.ifft(np.log(S)).real
    cp = np.zeros(N)
    cp[0] = c[0] / 2
    cp[1:N // 2] = c[1:N // 2]
    cp[N // 2] = c[N // 2] / 2      # Nyquist bin (usually ~0)
    return np.exp(np.fft.fft(cp))


def wiener_bound(Sphi, Sa, Sn, Gdm, tau_c, var_phi, N=2**13, nfold=300,
                 Sphia=None, return_filter=False):
    """
    Sphi(f)  -> (Nf, M, M) continuous CPSD of controlled modes
    Sa(f)    -> (Nf, M, M) continuous CPSD of aliasing (frame-averaged like phi)
    Sphia(f) -> (Nf, M, M) cross CPSD  E[phi(t+tau) a(t)^T]  (None = independent)
    Sn       -> (M, M) noise covariance per frame
    Gdm(f)   -> (Nf, M, M) DM transfer at s = 2 i pi f (Gdm=None -> identity)
    var_phi  -> (M,) per-mode variance of phi
    Returns per-mode bound (valid for modally-diagonal Gamma), total, and optional F.
    """
    Delta = 1.0 + tau_c
    s2 = lambda f: np.sinc(f)[:, None, None] ** 2
    eye = lambda f: np.broadcast_to(np.eye(Sn.shape[0]), (f.size,) + Sn.shape).astype(complex)
    G = Gdm if Gdm is not None else eye
    X = Sphia if Sphia is not None else (lambda f: 0 * eye(f))

    def Sp_fun(f):
        Xf = X(f)
        return s2(f) * (Sphi(f) + Xf + np.conj(np.swapaxes(Xf, 1, 2)) + Sa(f))

    Sp = fold(Sp_fun, N, nfold) + Sn[None]
    Sp = 0.5 * (Sp + np.conj(np.swapaxes(Sp, 1, 2)))
    Gam = fold(lambda f: s2(f) * np.conj(np.swapaxes(G(f), 1, 2)) @ G(f), N, nfold)
    Gam = 0.5 * (Gam + np.conj(np.swapaxes(Gam, 1, 2)))
    Xi = fold(lambda f: s2(f) * np.exp(-2j * np.pi * f * Delta)[:, None, None]
              * (Sphi(f) + np.conj(np.swapaxes(X(f), 1, 2))) @ G(f), N, nfold)

    L, _ = wilson(Sp)
    Mt, _ = wilson(np.swapaxes(Gam, 1, 2))     # Gamma^T = psi psi^H -> M = psi^T
    Mf = np.swapaxes(Mt, 1, 2)
    H = lambda A: np.conj(np.swapaxes(A, 1, 2))
    K = np.linalg.inv(H(Mf)) @ H(Xi) @ np.linalg.inv(H(L))
    k = np.fft.ifft(K, axis=0)[:N // 2]                  # causal lags l >= 0
    gain = np.real(np.einsum('lij,lij->i', k, np.conj(k)))   # row sums: per-mode if Gamma ~ diag
    Jmode = var_phi - gain
    out = (Jmode, Jmode.sum())
    if return_filter:
        kp = np.zeros_like(np.fft.ifft(K, axis=0)); kp[:N // 2] = k
        Fopt = np.linalg.inv(Mf) @ np.fft.fft(kp, axis=0) @ np.linalg.inv(L)
        out = out + (Fopt,)
    return out
