"""Primitive-model planar double-layer MC, v5 = v4 + the kill-panel-2 protocol fixes (2026-12-08).
1. Salt pre-equilibration: npre sweeps with the bias frozen and nothing recorded, so Wang-Landau never runs while the double
   layer is still forming (v4 over-dug the attracting-wall bias: W_est -14.5 vs ~ -9).
2. Target-weighted Wang-Landau: B[b] += f * ginv[b]; at convergence visits ~ 1/ginv (e.g. 10x near the walls). The frozen-bias
   unbiasing W = -ln h - B is unchanged because the bias is frozen in production.
3. Per-species step size dms[sp] (never position-dependent), tag step dmax_tag; no adaptation (detailed balance kept).
5. (2026-12-08, kill panel 3) Association counts: at every phi sample, salt ions of each sign within shell radii rsh[k] of the tag
   (min-image in x, y), accumulated per tag bin in nbc[bin, shell, species].
4. Cavity statistics in two gauges: full phi (as v4) and phi_loc = phi - 4 pi lB Mz_o z_t / V (EW3DC slab-term fluctuation removed;
   mean restored in post-processing from <Mz_o z_t>, accumulated per bin). Moments 1-4 and exp(-z u) sums for ZS in both.
"""
import numpy as np
from numba import njit
import math
from edlmc2 import kvecs, _axis, setup, profiles, sig_n_of  # noqa: F401
from edlmc3 import _dE_move, unbias  # noqa: F401
from edlmc4 import _phi_at

ZS = np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])


@njit(cache=True)
def run_tagged5(pos, q, d, sp, nsp, L, H, Lz, lB, sig_n, alpha, rc, kn, A, kmax, kzmax,
                npre, nwl, nprod, dms, dmax_tag, nbins, seed, tag, nextra, pjump, B, ginv, nbt, f0, tau, every, ZS, rsh):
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
    pm = np.zeros((nbt, 5)); pe = np.zeros((nbt, nz)); pl = np.zeros((nbt, 5)); ple = np.zeros((nbt, nz)); pmz = np.zeros(nbt)
    nsh = rsh.shape[0]; nbc = np.zeros((nbt, nsh, 2))
    phi_ref = np.nan; loc_ref = np.nan
    dS = np.empty(nk, np.complex128)
    acc = 0; tried = 0; nsamp = 0; tacc = 0; ttried = 0; tcount = 0
    nmoves = N + nextra
    nsweep = npre + nwl + nprod
    for sweep in range(nsweep):
        wl = sweep >= npre and sweep < npre + nwl
        prod = sweep >= npre + nwl
        f = f0 / (1.0 + (sweep - npre) / tau) if wl else 0.0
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
                dm = dmax_tag if i == tag else dms[sp[i]]
                xn = xo + dm * (2 * np.random.random() - 1); yn = yo + dm * (2 * np.random.random() - 1)
                zn = zo + dm * (2 * np.random.random() - 1)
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
                if wl:
                    B[bt] += f * ginv[bt]
                elif prod:
                    htag[bt] += 1.0
                    tcount += 1
                    if tcount % every == 0:
                        ph = _phi_at(tag, pos, q, L, Lz, alpha, rc, lB, kn, A, kmax, kzmax, S, gx, gy, gz, V, Mz, sig_n)
                        zt = pos[tag, 2]
                        mzt = 4 * math.pi * lB * (Mz - q[tag] * zt) * zt / V
                        lo = ph - mzt
                        if np.isnan(phi_ref):
                            phi_ref = ph; loc_ref = lo
                        u = ph - phi_ref; v = lo - loc_ref
                        pm[bt, 0] += 1.0; pm[bt, 1] += u; pm[bt, 2] += u * u; pm[bt, 3] += u * u * u; pm[bt, 4] += u * u * u * u
                        pl[bt, 0] += 1.0; pl[bt, 1] += v; pl[bt, 2] += v * v; pl[bt, 3] += v * v * v; pl[bt, 4] += v * v * v * v
                        pmz[bt] += mzt
                        for j in range(N):
                            if j == tag or sp[j] > 1:
                                continue
                            ddx = pos[j, 0] - pos[tag, 0]; ddy = pos[j, 1] - pos[tag, 1]; ddz = pos[j, 2] - zt
                            ddx -= L * round(ddx / L); ddy -= L * round(ddy / L)
                            rr = ddx * ddx + ddy * ddy + ddz * ddz
                            for kk in range(nsh):
                                if rr < rsh[kk] * rsh[kk]:
                                    nbc[bt, kk, sp[j]] += 1.0
                        for a in range(nz):
                            pe[bt, a] += math.exp(-ZS[a] * u)
                            ple[bt, a] += math.exp(-ZS[a] * v)
        if prod:
            for i in range(N):
                if i == tag:
                    continue
                b = min(int(pos[i, 2] / dzb), nbins - 1)
                hist[sp[i], b] += 1
            nsamp += 1
    return hist, nsamp, htag, B, acc / max(tried, 1), tacc / max(ttried, 1), pm, pe, phi_ref, pl, ple, loc_ref, pmz, nbc
