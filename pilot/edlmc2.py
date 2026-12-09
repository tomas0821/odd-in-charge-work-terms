"""Primitive-model planar double-layer MC (canonical), v2: per-axis Ewald recurrences.
Walls at z=0 (+sigma) and z=H (-sigma); periodic in x,y; EW3DC slab correction; kT units, Angstrom.
Optional trace species get extra move attempts (fixed selection probabilities keep detailed balance)."""
import numpy as np
from numba import njit
import math

def kvecs(L, Lz, kmax, kzmax, alpha):
    ks = []
    for nx in range(0, kmax + 1):
        for ny in range(-kmax, kmax + 1):
            for nz in range(-kzmax, kzmax + 1):
                if nx == 0 and (ny < 0 or (ny == 0 and nz <= 0)):
                    continue
                if (nx / kmax) ** 2 + (ny / kmax) ** 2 + (nz / kzmax) ** 2 > 1.0:
                    continue
                kx, ky, kz = 2*np.pi*nx/L, 2*np.pi*ny/L, 2*np.pi*nz/Lz
                k2 = kx*kx + ky*ky + kz*kz
                ks.append((nx, ny, nz, 2.0 * (4*np.pi/k2) * np.exp(-k2/(4*alpha*alpha))))
    n = np.array([k[:3] for k in ks], np.int64); A = np.array([k[3] for k in ks])
    return n, A

@njit(cache=True)
def _axis(x, y, z, L, Lz, kmax, kzmax, ex, ey, ez):
    cx = complex(math.cos(2*math.pi*x/L), math.sin(2*math.pi*x/L))
    cy = complex(math.cos(2*math.pi*y/L), math.sin(2*math.pi*y/L))
    cz = complex(math.cos(2*math.pi*z/Lz), math.sin(2*math.pi*z/Lz))
    ex[0] = 1.0; ey[kmax] = 1.0; ez[kzmax] = 1.0
    for n in range(1, kmax + 1):
        ex[n] = ex[n-1] * cx
        ey[kmax+n] = ey[kmax+n-1] * cy
        ey[kmax-n] = ey[kmax+n].conjugate()
    for n in range(1, kzmax + 1):
        ez[kzmax+n] = ez[kzmax+n-1] * cz
        ez[kzmax-n] = ez[kzmax+n].conjugate()

@njit(cache=True)
def _real_one(i, xi, yi, zi, pos, q, d, L, alpha, rc, lB):
    E = 0.0
    for j in range(pos.shape[0]):
        if j == i:
            continue
        dx = xi - pos[j, 0]; dy = yi - pos[j, 1]; dz = zi - pos[j, 2]
        dx -= L * round(dx / L); dy -= L * round(dy / L)
        r2 = dx*dx + dy*dy + dz*dz
        dij = 0.5 * (d[i] + d[j])
        if r2 < dij * dij:
            return 0.0, True
        if r2 < rc * rc:
            r = math.sqrt(r2)
            E += lB * q[i] * q[j] * math.erfc(alpha * r) / r
    return E, False

@njit(cache=True)
def run_mc(pos, q, d, sp, nsp, L, H, Lz, lB, sig_n, alpha, rc, kn, A, kmax, kzmax,
           nsweep, neq, dmax, nbins, seed, extra, nextra):
    np.random.seed(seed)
    N = pos.shape[0]; nk = kn.shape[0]
    ex = np.empty(kmax+1, np.complex128); ey = np.empty(2*kmax+1, np.complex128); ez = np.empty(2*kzmax+1, np.complex128)
    fx = np.empty(kmax+1, np.complex128); fy = np.empty(2*kmax+1, np.complex128); fz = np.empty(2*kzmax+1, np.complex128)
    S = np.zeros(nk, np.complex128)
    for i in range(N):
        _axis(pos[i,0], pos[i,1], pos[i,2], L, Lz, kmax, kzmax, ex, ey, ez)
        for k in range(nk):
            S[k] += q[i] * ex[kn[k,0]] * ey[kmax+kn[k,1]] * ez[kzmax+kn[k,2]]
    V = L * L * Lz
    Mz = 0.0
    for i in range(N):
        Mz += q[i] * pos[i, 2]
    hist = np.zeros((nsp, nbins)); dzb = H / nbins
    dS = np.empty(nk, np.complex128)
    acc = 0; tried = 0; nsamp = 0
    nmoves = N + nextra * extra.shape[0]
    for sweep in range(nsweep):
        for m in range(nmoves):
            if m < N:
                i = np.random.randint(N)
            else:
                i = extra[(m - N) % extra.shape[0]]
            xo, yo, zo = pos[i,0], pos[i,1], pos[i,2]
            xn = xo + dmax*(2*np.random.random()-1); yn = yo + dmax*(2*np.random.random()-1)
            zn = zo + dmax*(2*np.random.random()-1)
            xn -= L*math.floor(xn/L); yn -= L*math.floor(yn/L)
            tried += 1
            if zn < 0.5*d[i] or zn > H - 0.5*d[i]:
                continue
            En, ov = _real_one(i, xn, yn, zn, pos, q, d, L, alpha, rc, lB)
            if ov:
                continue
            Eo, _ = _real_one(i, xo, yo, zo, pos, q, d, L, alpha, rc, lB)
            dE = En - Eo
            _axis(xn, yn, zn, L, Lz, kmax, kzmax, ex, ey, ez)
            _axis(xo, yo, zo, L, Lz, kmax, kzmax, fx, fy, fz)
            dEk = 0.0
            for k in range(nk):
                en = ex[kn[k,0]] * ey[kmax+kn[k,1]] * ez[kzmax+kn[k,2]]
                eo = fx[kn[k,0]] * fy[kmax+kn[k,1]] * fz[kzmax+kn[k,2]]
                dS[k] = q[i] * (en - eo)
                Sn = S[k] + dS[k]
                dEk += A[k] * ((Sn.real*Sn.real + Sn.imag*Sn.imag) - (S[k].real*S[k].real + S[k].imag*S[k].imag))
            dE += lB * dEk / (2.0 * V)
            Mzn = Mz + q[i]*(zn - zo)
            dE += lB * 2*math.pi*(Mzn*Mzn - Mz*Mz) / V
            dE += -4*math.pi*lB*sig_n*q[i]*(zn - zo)
            if dE <= 0 or np.random.random() < math.exp(-dE):
                pos[i,0] = xn; pos[i,1] = yn; pos[i,2] = zn
                for k in range(nk):
                    S[k] += dS[k]
                Mz = Mzn; acc += 1
        if sweep >= neq:
            for i in range(N):
                b = int(pos[i,2] / dzb)
                if b >= nbins: b = nbins - 1
                hist[sp[i], b] += 1
            nsamp += 1
    return hist, nsamp, acc / max(tried, 1)

def setup(species, H, L, rng):
    q, d, sp = [], [], []
    for s, (n, z, dia) in enumerate(species):
        q += [z]*n; d += [dia]*n; sp += [s]*n
    q = np.array(q, float); d = np.array(d, float); sp = np.array(sp, np.int64)
    N = len(q); pos = np.zeros((N, 3))
    order = np.argsort(-d)
    placed = []
    for i in order:
        for _ in range(200000):
            p = np.array([rng.random()*L, rng.random()*L, d[i]/2 + rng.random()*(H - d[i])])
            ok = True
            for j in placed:
                dx = p[:2] - pos[j,:2]; dx -= L*np.round(dx/L)
                if dx@dx + (p[2]-pos[j,2])**2 < (0.5*(d[i]+d[j]))**2:
                    ok = False; break
            if ok:
                pos[i] = p; placed.append(i); break
        else:
            raise RuntimeError("insertion failed")
    return pos, q, d, sp

def profiles(hist, nsamp, species, L, H, lB, sig_n):
    nsp, nb = hist.shape; dz = H / nb
    z = (np.arange(nb) + 0.5) * dz
    rho = hist / (nsamp * L * L * dz)
    qz = np.array([s[1] for s in species], float)
    rq = (qz[:, None] * rho).sum(0)
    Ez = 4*np.pi*lB*(sig_n + np.cumsum(rq)*dz - 0.5*rq*dz)
    psi = -np.cumsum(Ez)*dz + 0.5*Ez*dz
    psi -= psi[nb//2]
    return z, rho, psi

def sig_n_of(s):  # C/m^2 -> e/A^2
    return s / 1.602176634e-19 * 1e-20
