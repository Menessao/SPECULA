"""
Brute-force time-domain check of wiener_bound.py (validation script, ~10 min: python tests/wiener_bound_verify.py).
Two modes, smooth 2nd-order processes, mode 2 contains a delayed copy of mode 1
(frozen-flow-like cross-modal predictability), white noise, SOS DM, fractional delay.
Optimal FIR controller of length Lf fitted by least squares on the continuous-time
(fine-grid) residual, which includes inter-sample error and DM ringing.
"""
import os
import sys
import numpy as np
from scipy.linalg import expm, solve
from scipy.signal import ss2tf, lfilter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wiener_bound import wiener_bound

rng = np.random.default_rng(1)
Ns = 32                      # fine steps per frame
dt = 1.0 / Ns
Kf = 150_000                 # frames
tau_c = 0.5                  # latency (frames): d=0, w=0.5
dly = int(round(tau_c * Ns))
Lf = 60                      # FIR taps per input mode

# ---- processes: critically damped 2nd order, S(f) = q / (a^2 + (2 pi f)^2)^2
def sim_ou2(a, n):
    A = np.array([[0, 1], [-a * a, -2 * a]])
    B = np.array([[0], [1]])
    q = 4 * a ** 3                    # unit variance
    # exact discretisation (Van Loan)
    Mv = np.block([[-A, B @ B.T * q], [np.zeros((2, 2)), A.T]]) * dt
    E = expm(Mv)
    Ad = E[2:, 2:].T
    Qd = Ad @ E[:2, 2:]
    Cq = np.linalg.cholesky(Qd + 1e-18 * np.eye(2))
    nb = 20000
    w = rng.standard_normal((n + nb, 2)) @ Cq.T
    out = np.zeros(n + nb)
    for col in range(2):
        e = np.zeros(2); e[col] = 1
        b, a_ = ss2tf(Ad, e[:, None], np.array([[1.0, 0.0]]), np.zeros((1, 1)))
        out += lfilter(b[0], a_, w[:, col])
    return out[nb:], q

def S_ou2(f, a, q):
    return q / (a * a + (2 * np.pi * f) ** 2) ** 2

a1, a2 = 2 * np.pi * 0.04, 2 * np.pi * 0.08
c12, tau0 = 0.8, 3.0                     # mode 2 = c12 * mode1(t - tau0) + own
n = Kf * Ns + int(tau0 * Ns) + 10
x1, q1 = sim_ou2(a1, n)
x2o, q2 = sim_ou2(a2, n)
sh = int(tau0 * Ns)
phi1 = x1[sh:sh + Kf * Ns]
phi2 = c12 * x1[:Kf * Ns] + 0.6 * x2o[sh:sh + Kf * Ns]
phi = np.vstack([phi1, phi2])
var_phi = np.array([1.0, c12 ** 2 + 0.36])

sig_n2 = np.array([0.02, 0.05])
p = phi.reshape(2, Kf, Ns).mean(axis=2) + np.sqrt(sig_n2)[:, None] * rng.standard_normal((2, Kf))

# ---- DM: SOS, f0 = 0.625 fs, zeta = 0.1 ; exact ZOH discretisation on fine grid
f0, zeta = 0.625, 0.1
w0 = 2 * np.pi * f0
Ac = np.array([[0, 1], [-w0 ** 2, -2 * zeta * w0]]); Bc = np.array([0, w0 ** 2])
Md = expm(np.block([[Ac, Bc[:, None]], [np.zeros((1, 3))]]) * dt)
Ad, Bd = Md[:2, :2], Md[:2, 2]

def dm_response(u):
    """DM output on fine grid for frame commands u (len Kf); u_k applied at (k+1)T + tau_c."""
    v = np.zeros(Kf * Ns)
    start = Ns + dly
    up = np.repeat(u, Ns)[: Kf * Ns - start]
    v[start:] = up
    b, a_ = ss2tf(Ad, Bd[:, None], np.array([[1.0, 0.0]]), np.zeros((1, 1)))
    # y[i] = x_i[0] (state before update) -> strictly proper, ss2tf gives that directly
    return lfilter(b[0], a_, v)

def dm_ideal(u):
    v = np.zeros(Kf * Ns); start = Ns + dly
    v[start:] = np.repeat(u, Ns)[: Kf * Ns - start]
    return v

def fir_bound(dmfun, joint):
    z = np.vstack([dmfun(p[0]), dmfun(p[1])])        # response to unit-FIR tap 0, per input mode
    cut = (Lf + 5) * Ns                              # discard transient
    T0 = Kf * Ns - cut
    # covariances via shifts: regressor (i, l)(t) = z_i(t - l Ns)
    def seg(i, l):
        return z[i, cut - l * Ns: cut - l * Ns + T0]
    # stationary (in frames) Gram: E[z_i(t - l Ns) z_k(t - m Ns)] = Rz[i,k](m - l)
    Rz = {}
    for i in range(2):
        for k2 in range(2):
            for d_ in range(-(Lf - 1), Lf):
                Rz[(i, k2, d_)] = np.dot(seg(i, 0), seg(k2, d_)) / T0 if d_ >= 0 else np.dot(seg(i, -d_), seg(k2, 0)) / T0
    res = []
    for j in range(2):
        inputs = [0, 1] if joint else [j]
        regs = [(i, l) for i in inputs for l in range(Lf)]
        Gm = np.array([[Rz[(i, k2, m - l)] for (k2, m) in regs] for (i, l) in regs])
        y = phi[j, cut:cut + T0]
        c = np.array([np.dot(y, seg(i, l)) / T0 for (i, l) in regs])
        th = solve(Gm, c, assume_a='pos')
        res.append(np.mean(y ** 2) - c @ th)
    return np.array(res)

# ---- analytic
def Sphi(f):
    s1 = S_ou2(f, a1, q1); s2_ = S_ou2(f, a2, q2)
    S = np.zeros((f.size, 2, 2), complex)
    S[:, 0, 0] = s1
    S[:, 0, 1] = c12 * s1 * np.exp(2j * np.pi * f * tau0)
    S[:, 1, 0] = np.conj(S[:, 0, 1])
    S[:, 1, 1] = c12 ** 2 * s1 + 0.36 * s2_
    return S

zeroS = lambda f: np.zeros((f.size, 2, 2), complex)
def Gsos(f):
    s = 2j * np.pi * f
    g = w0 ** 2 / (s * s + 2 * zeta * w0 * s + w0 ** 2)
    G = np.zeros((f.size, 2, 2), complex); G[:, 0, 0] = g; G[:, 1, 1] = g
    return G

# AR analytic: scalar problems
def ar_analytic(Gdm):
    out = []
    for j in range(2):
        Sj = lambda f, j=j: Sphi(f)[:, j:j+1, j:j+1]
        Gj = None if Gdm is None else (lambda f: Gdm(f)[:, :1, :1])
        Jm, _ = wiener_bound(Sj, lambda f: np.zeros((f.size, 1, 1), complex),
                             np.array([[sig_n2[j]]]), Gj, tau_c, var_phi[j:j+1])
        out.append(Jm[0])
    return np.array(out)

for name, dmf, G in [("ZOH ideal DM", dm_ideal, None), ("SOS DM f0=0.625fs z=0.1", dm_response, Gsos)]:
    Jv, _ = wiener_bound(Sphi, zeroS, np.diag(sig_n2), G, tau_c, var_phi)
    Ja = ar_analytic(G)
    bA = fir_bound(dmf, joint=False)
    bV = fir_bound(dmf, joint=True)
    emp_var = phi.var(axis=1)
    print(f"--- {name}")
    print(" sample var / model var :", emp_var, var_phi)
    print(" AR    analytic:", Ja, " brute FIR:", bA, " ratio:", bA / Ja)
    print(" joint analytic:", Jv, " brute FIR:", bV, " ratio:", bV / Jv)
