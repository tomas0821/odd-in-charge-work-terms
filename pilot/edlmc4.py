"""Primitive-model planar double-layer MC, v4 = v3 (tagged trace reactant, frozen Wang-Landau bias) + statistics of the
electrostatic potential phi (in kT/e) at the tag centre created by every OTHER charge and the electrode sheets.

phi(r_t) = lB sum_j q_j erfc(a r)/r  +  (lB/V) sum_k A_k Re[S_o(k) e^{-ik.r_t}]  +  4 pi lB Mz_o z_t / V  -  4 pi lB sig_n z_t,
with S_o, Mz_o excluding the tag. For a neutral tag (q_t = 0) this is the cavity potential of the linear-response
(cumulant) analysis  W_z(x) - W_0(x) = -ln < exp(-z phi) >_{0,x}  ~  z <phi>_0 - z^2 <dphi^2>_0 / 2.
Per tag bin (width H/nbt) and production sample it accumulates: count, sum phi^1..4, and sum exp(-z phi) for
z in ZS = (-3, -2, -1, 1, 2, 3) after subtracting a fixed reference phi_ref (kept in the output; set it to the first
measured value so the exponentials stay in range).
Sampling: phi is measured every `every` tagged move attempts during production.
"""
import numpy as np
from numba import njit
import math
from edlmc2 import kvecs, _axis, setup, profiles, sig_n_of  # noqa: F401
from edlmc3 import _dE_move, unbias  # noqa: F401

ZS = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])


@njit(cache=True)
def _phi_at(t, pos, q, L, Lz, alpha, rc, lB, kn, A, kmax, kzmax, S, ex, ey, ez, V, Mz, sig_n):
    xt, yt, zt = pos[t, 0], pos[t, 1], pos[t, 2]
    phi = 0.0
    for j in range(pos.shape[0]):
        if j == t:
            continue
        dx = xt - pos[j, 0]; dy = yt - pos[j, 1]; dz = zt - pos[j, 2]
        dx -= L * round(dx / L); dy -= L * round(dy / L)
        r2 = dx * dx + dy * dy + dz * dz
        if r2 < rc * rc:
            r = math.sqrt(r2)
            phi += lB * q[j] * math.erfc(alpha * r) / r
    _axis(xt, yt, zt, L, Lz, kmax, kzmax, ex, ey, ez)
    pk = 0.0
    for k in range(kn.shape[0]):
        e = ex[kn[k, 0]] * ey[kmax + kn[k, 1]] * ez[kzmax + kn[k, 2]]
        So = S[k] - q[t] * e
        pk += A[k] * (So.real * e.real + So.imag * e.imag)
    phi += lB * pk / V
    Mzo = Mz - q[t] * zt
    phi += 4 * math.pi * lB * Mzo * zt / V
    phi += -4 * math.pi * lB * sig_n * zt
    return phi


@njit(cache=True)
def run_tagged4(pos, q, d, sp, nsp, L, H, Lz, lB, sig_n, alpha, rc, kn, A, kmax, kzmax,
                nsweep, nwl, dmax, nbins, seed, tag, nextra, pjump, B, nbt, f0, tau, every, ZS):
    np.random.seed(seed)
    N = pos.shape[0]; nk = kn.shape[0]; nz = ZS.shape[0]
    ex = np.empty(kmax + 1, np.complex128); ey = np.empty(2 * kmax + 1, np.complex128); ez = np.empty(2 * kzmax + 1, np.complex128)
    fx = np.empty(kmax + 1, np.complex128); fy = np.empty(2 * kmax + 1, np.complex128); fz = np.empty(2 * kzmax + 1, np.complex128)
    gx = np.empty(kmax + 1, np.complex128); gy = np.empty(2 * kmax + 1, np.complex128); gz = np.empty(2 * kzmax + 1, np.complex128)
    S = np.zeros(nk, np.complex128)
    for i in range(N):
        _axis(pos[i, 0], pos[i, 1], pos[i, 2], L, Lz, kmax, kzmax, ex, ey, ez)
        for k in range(nk):
            S[k] += q[i] * ex[kn[k, 0]] * ey[kmax + kn[k, 1]] * ez[kzmax + kn[k, 2]]
    V = L * L * Lz
    Mz = 0.0
    for i in range(N):
        Mz += q[i] * pos[i, 2]
    hist = np.zeros((nsp, nbins)); dzb = H / nbins
    htag = np.zeros(nbt); dzt = H / nbt
    pm = np.zeros((nbt, 5)); pe = np.zeros((nbt, nz))
    phi_ref = np.nan
    dS = np.empty(nk, np.complex128)
    acc = 0; tried = 0; nsamp = 0; tacc = 0; ttried = 0; tcount = 0
    nmoves = N + nextra
    for sweep in range(nsweep):
        f = f0 / (1.0 + sweep / tau) if sweep < nwl else 0.0
        for m in range(nmoves):
            if m < N:
                i = np.random.randint(N)
            else:
                i = tag
            xo, yo, zo = pos[i, 0], pos[i, 1], pos[i, 2]
            if i == tag and np.random.random() < pjump:
                xn = L * np.random.random(); yn = L * np.random.random()
                zn = 0.5 * d[i] + (H - d[i]) * np.random.random()
            else:
                xn = xo + dmax * (2 * np.random.random() - 1); yn = yo + dmax * (2 * np.random.random() - 1)
                zn = zo + dmax * (2 * np.random.random() - 1)
                xn -= L * math.floor(xn / L); yn -= L * math.floor(yn / L)
            tried += 1
            if i == tag:
                ttried += 1
            ok = not (zn < 0.5 * d[i] or zn > H - 0.5 * d[i])
            if ok:
                dE, ov, Mzn = _dE_move(i, xo, yo, zo, xn, yn, zn, pos, q, d, L, Lz, alpha, rc, lB, kn, A, kmax,
                                       kzmax, S, dS, ex, ey, ez, fx, fy, fz, V, Mz, sig_n)
                if ov:
                    ok = False
            if ok:
                if i == tag:
                    bo = min(int(zo / dzt), nbt - 1); bn = min(int(zn / dzt), nbt - 1)
                    dE += B[bn] - B[bo]
                if dE <= 0 or np.random.random() < math.exp(-dE):
                    pos[i, 0] = xn; pos[i, 1] = yn; pos[i, 2] = zn
                    for k in range(nk):
                        S[k] += dS[k]
                    Mz = Mzn; acc += 1
                    if i == tag:
                        tacc += 1
            if i == tag:
                bt = min(int(pos[tag, 2] / dzt), nbt - 1)
                if sweep < nwl:
                    B[bt] += f
                else:
                    htag[bt] += 1.0
                    tcount += 1
                    if tcount % every == 0:
                        ph = _phi_at(tag, pos, q, L, Lz, alpha, rc, lB, kn, A, kmax, kzmax, S, gx, gy, gz, V, Mz, sig_n)
                        if np.isnan(phi_ref):
                            phi_ref = ph
                        u = ph - phi_ref
                        pm[bt, 0] += 1.0; pm[bt, 1] += u; pm[bt, 2] += u * u; pm[bt, 3] += u * u * u; pm[bt, 4] += u * u * u * u
                        for a in range(nz):
                            pe[bt, a] += math.exp(-ZS[a] * u)
        if sweep >= nwl:
            for i in range(N):
                if i == tag:
                    continue
                b = min(int(pos[i, 2] / dzb), nbins - 1)
                hist[sp[i], b] += 1
            nsamp += 1
    return hist, nsamp, htag, B, acc / max(tried, 1), tacc / max(ttried, 1), pm, pe, phi_ref
