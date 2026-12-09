"""Primitive-model planar double-layer MC, v3: v2 engine + one tagged trace reactant with an adaptive bias.

Walls at z=0 (+sigma) and z=H (-sigma); periodic in x,y; EW3DC slab correction; energies in kT, lengths in A.
The tagged particle (index `tag`) feels an extra bias B(z) (kT, on bins of width H/nbt). During the first `nwl`
sweeps B is built Wang-Landau style (B[b] += f at every tagged-move attempt, f shrinking as f0/(1+sweep/tau)), then
frozen. Production histograms of the tagged particle are unbiased afterwards: W(z) = -ln Hb(z) - B(z) + const.
Tagged particle also gets 'jump' moves: uniform re-insertion in z (and x,y) with probability pjump per attempt
(symmetric proposal -> plain Metropolis). Salt histograms are collected for the mean potential.
"""
import numpy as np
from numba import njit
import math
from edlmc2 import kvecs, _axis, _real_one, setup, profiles, sig_n_of  # noqa: F401


@njit(cache=True)
def _dE_move(i, xo, yo, zo, xn, yn, zn, pos, q, d, L, Lz, alpha, rc, lB, kn, A, kmax, kzmax, S, dS,
             ex, ey, ez, fx, fy, fz, V, Mz, sig_n):
    En, ov = _real_one(i, xn, yn, zn, pos, q, d, L, alpha, rc, lB)
    if ov:
        return 0.0, True, Mz
    Eo, _ = _real_one(i, xo, yo, zo, pos, q, d, L, alpha, rc, lB)
    dE = En - Eo
    _axis(xn, yn, zn, L, Lz, kmax, kzmax, ex, ey, ez)
    _axis(xo, yo, zo, L, Lz, kmax, kzmax, fx, fy, fz)
    dEk = 0.0
    for k in range(kn.shape[0]):
        en = ex[kn[k, 0]] * ey[kmax + kn[k, 1]] * ez[kzmax + kn[k, 2]]
        eo = fx[kn[k, 0]] * fy[kmax + kn[k, 1]] * fz[kzmax + kn[k, 2]]
        dS[k] = q[i] * (en - eo)
        Sn = S[k] + dS[k]
        dEk += A[k] * ((Sn.real * Sn.real + Sn.imag * Sn.imag) - (S[k].real * S[k].real + S[k].imag * S[k].imag))
    dE += lB * dEk / (2.0 * V)
    Mzn = Mz + q[i] * (zn - zo)
    dE += lB * 2 * math.pi * (Mzn * Mzn - Mz * Mz) / V
    dE += -4 * math.pi * lB * sig_n * q[i] * (zn - zo)
    return dE, False, Mzn


@njit(cache=True)
def run_tagged(pos, q, d, sp, nsp, L, H, Lz, lB, sig_n, alpha, rc, kn, A, kmax, kzmax,
               nsweep, nwl, dmax, nbins, seed, tag, nextra, pjump, B, nbt, f0, tau):
    np.random.seed(seed)
    N = pos.shape[0]; nk = kn.shape[0]
    ex = np.empty(kmax + 1, np.complex128); ey = np.empty(2 * kmax + 1, np.complex128); ez = np.empty(2 * kzmax + 1, np.complex128)
    fx = np.empty(kmax + 1, np.complex128); fy = np.empty(2 * kmax + 1, np.complex128); fz = np.empty(2 * kzmax + 1, np.complex128)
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
    dS = np.empty(nk, np.complex128)
    acc = 0; tried = 0; nsamp = 0; tacc = 0; ttried = 0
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
        if sweep >= nwl:
            for i in range(N):
                if i == tag:
                    continue
                b = min(int(pos[i, 2] / dzb), nbins - 1)
                hist[sp[i], b] += 1
            nsamp += 1
    return hist, nsamp, htag, B, acc / max(tried, 1), tacc / max(ttried, 1)


def unbias(htag, B, d_tag, H, mid_halfwidth=8.0):
    """W(z) in kT relative to the mid-box plateau; NaN where never visited."""
    nbt = htag.size; dz = H / nbt
    z = (np.arange(nbt) + 0.5) * dz
    with np.errstate(divide="ignore"):
        W = -np.log(htag) - B
    W[htag == 0] = np.nan
    # bins straddling the hard-wall limits are only partly accessible: correct the histogram by the accessible fraction
    lo = np.arange(nbt) * dz; hi = lo + dz
    frac = (np.clip(hi, d_tag / 2, H - d_tag / 2) - np.clip(lo, d_tag / 2, H - d_tag / 2)) / dz
    part = (frac > 0) & (frac < 1)
    W[part] += np.log(frac[part])
    mid = np.abs(z - H / 2) < mid_halfwidth
    W -= np.nanmean(W[mid])
    W[frac <= 0] = np.nan
    return z, W
