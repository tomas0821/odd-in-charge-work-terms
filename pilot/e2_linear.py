"""Exact linear-response (z -> 0) self term of test-charge NLPB on the tier-C grid, vs MPB5's u2, per state.
Run from pilot/ with the edlmc venv:  python e2_linear.py [d s c ...]   (default: all 40 states of the analysis)
Same geometry, grid and profiles as nlpb_mc.py (tier C): ion-free sphere R = (d + d_s)/2 centred at x_r + 0.375 A, unit charge on a
shell of radius R/2, salt background from the z = 0 runs of the tier-C prefix (S3/states.txt), zero for x < d_s/2; Dirichlet 0 at
s = max(40, 4 lambda_D), x = -s and x = max(60, 6 lambda_D). Linearising exp(-q phi) gives (Lap - k2(r)) G = -4 pi lB unit,
k2 = 4 pi lB (rho+ + rho-) outside the sphere. Self term e2 = (G_c(wall) - G_c(bulk))/2 (kT per e^2), bulk = uniform cmid, no wall.
Variants (all minus the same bulk solve):
  A  inhomogeneous k2(x) from the MC profile             -> e2_lin, the exact z -> 0 limit of tier C's even/z^2
  B  uniform k2 = k2_loc(x_c) for x >= d_s/2 (wall)       -> what MPB5 assumes (local constant kappa), solved exactly
  C  uniform k2 = k0^2 (bulk) for x >= d_s/2 (wall)       -> pure wall geometry at bulk kappa
MPB5 counterparts at the same x_c: (lB/2R)(2/(2 + k h1) - f0), h1 = x_c + R - d_s/2, f0 = 1/(1 + k0 R)."""
import numpy as np, glob, sys, re, time
import scipy.sparse as sp, scipy.sparse.linalg as spl

lB = 7.14; ds = 3.5; w = 0.75; h = 0.25
PRE = {tuple(l.split()[1:]): l.split()[0] for l in open("S3/states.txt") if l.strip()}


def build(c):
    lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
    s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
    NS, NZ = s.size, zz.size
    idx = np.arange(NS * NZ).reshape(NS, NZ); rows, cols, vals = [], [], []; diag = np.zeros((NS, NZ))
    cE = ((s + h / 2) / s) / h ** 2; cW = ((s - h / 2) / s) / h ** 2
    for i in range(NS):
        diag[i] -= cE[i]
        if i < NS - 1:
            rows.append(idx[i]); cols.append(idx[i + 1]); vals.append(np.full(NZ, cE[i]))
        if i > 0:
            rows.append(idx[i]); cols.append(idx[i - 1]); vals.append(np.full(NZ, cW[i])); diag[i] -= cW[i]
    for j in range(NZ):
        if j < NZ - 1:
            rows.append(idx[:, j]); cols.append(idx[:, j + 1]); vals.append(np.full(NS, 1 / h ** 2))
        if j > 0:
            rows.append(idx[:, j]); cols.append(idx[:, j - 1]); vals.append(np.full(NS, 1 / h ** 2))
    diag -= 2 / h ** 2
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    Lap = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NS * NZ, NS * NZ))
    return s, zz, Lap


def Gc(s, zz, Lap, tot, xc, R):
    """tot: total salt density (rho+ + rho-) on zz (A^-3). Returns the linear-response potential at the centre for unit charge."""
    S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
    dist = np.sqrt(S ** 2 + (Z - xc) ** 2); out = dist >= R; shell = np.abs(dist - R / 2) < h / 2
    unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel()
    K2 = 4 * np.pi * lB * np.where(out, tot[None, :], 0.0).ravel()
    phi = spl.spsolve((Lap - sp.diags(K2)).tocsc(), -4 * np.pi * lB * unit)
    jc = np.argmin(np.abs(zz - xc)); return phi.reshape(S.shape)[0, jc]


def state(d, sg, c):
    dt = float(d); R = (dt + ds) / 2; xc = dt / 2 + w / 2; pre = PRE[(d, sg, c)]
    fs = sorted(glob.glob(f"r2/{pre}_{sg}_{c}_0_{dt}_*.npz")); rs = [np.load(f) for f in fs]
    zs = rs[0]["zs"]; rt = np.mean([r["rho"][0] + r["rho"][1] for r in rs], axis=0); H = float(rs[0]["H"])
    n0 = np.mean([float(r["cmid"]) for r in rs]) * 6.022e-4
    s, zz, Lap = build(c)
    mid = float(np.mean(rt[np.abs(zs - H / 2) < 8]))
    totA = np.interp(zz, zs, rt, left=0.0, right=mid); totA[zz < ds / 2] = 0.0
    j = np.argmin(np.abs(zs - xc)); tloc = rt[j]                        # closure_band 'c' mode: total density at the nearest bin
    totB = np.where(zz >= ds / 2, tloc, 0.0); totC = np.where(zz >= ds / 2, 2 * n0, 0.0); totBulk = np.full(zz.size, 2 * n0)
    gb = Gc(s, zz, Lap, totBulk, xc, R)
    eA = (Gc(s, zz, Lap, totA, xc, R) - gb) / 2; eB = (Gc(s, zz, Lap, totB, xc, R) - gb) / 2; eC = (Gc(s, zz, Lap, totC, xc, R) - gb) / 2
    k0 = np.sqrt(8 * np.pi * lB * n0); kl = np.sqrt(4 * np.pi * lB * tloc); f0 = 1 / (1 + k0 * R); h1 = xc + R - ds / 2
    mB = lB / (2 * R) * (2 / (2 + kl * h1) - f0); mC = lB / (2 * R) * (2 / (2 + k0 * h1) - f0)
    # bulk DH check: (G_bulk - G_vac)/2 should be -lB k0/(2(1 + k0 R)); G_vac on the same grid is BC-contaminated, so report the
    # difference of two bulk solves at k0 and 2 k0 against the analytic difference instead
    gb2 = Gc(s, zz, Lap, np.full(zz.size, 4 * n0), xc, R); k1 = np.sqrt(2) * k0
    dh_num = (gb2 - gb) / 2; dh_an = -lB * k1 / (2 * (1 + k1 * R)) + lB * k0 / (2 * (1 + k0 * R))
    return dict(eA=eA, eB=eB, eC=eC, mB=mB, mC=mC, kl_k0=kl / k0, dh_num=dh_num, dh_an=dh_an, N=s.size * zz.size, pre=pre, nf=len(fs))


if __name__ == "__main__":
    keys = [tuple(sys.argv[i:i + 3]) for i in range(1, len(sys.argv), 3)] if len(sys.argv) > 1 else \
        [k for k in PRE if k[2] != "1.0"]
    print(f"{'d':>4} {'sig':>5} {'c':>5} | {'k_loc/k0':>8} | e2_lin(A)  e2_Bloc  e2_Cbulk | MPB5_B(xc) MPB5_C(xc) | "
          f"DH check num/an | N")
    for k in keys:
        t0 = time.time(); r = state(*k)
        print(f"{k[0]:>4} {k[1]:>5} {k[2]:>5} | {r['kl_k0']:8.2f} | {r['eA']:+.4f}  {r['eB']:+.4f}  {r['eC']:+.4f}  | "
              f"{r['mB']:+.4f}    {r['mC']:+.4f}    | {r['dh_num']:+.4f}/{r['dh_an']:+.4f} | {r['N']} ({time.time() - t0:.0f} s)",
              flush=True)
