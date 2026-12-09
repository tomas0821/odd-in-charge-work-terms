"""TIER C (adopted 2026-12-08 from KP7): nlpb.py with the solver domain scaled to the Debye length (Smax = max(40, 4 lambda_D)).
Tier 4: nonlinear (Boltzmann) response of the local ionic atmosphere to the reactant's charge (the 'nonlinear version of
Eq. (6)' of Bhuiyan & Outhwaite CMP 2017), on the MC background profiles.

Reactant = ion-free sphere of radius R = (d + d_s)/2 centred at x; its charge lam is put on a shell of radius R/2 (potential
outside identical to a point charge; the shell self-energy cancels against the bulk reference on the same grid). Outside the
sphere the salt responds as  rho_s(z) exp(-q_s phi) on top of the MC background rho_s(z) of the neutral-cavity runs:
   lap phi = -4 pi lB [ rho_ext + chi_out sum_s q_s rho_s(z) (exp(-q_s phi) - 1) ]
(axisymmetric, Newton). Charging work at x relative to the bulk (uniform cmid, same grid):
   dW_ch(z) = int_0^z [phi_c^wall(lam) - phi_c^bulk(lam)] dlam,
and the tier-4 work term  W(z) - W0 = z <phi>_cav(MC, contact - mid) + dW_ch(z).
Linearising exp gives the trace-MPB-like Gaussian self term (even in z); the quadratic term  sum_s q_s^3 rho_s = rho_q(z)
(local charge density of the double layer) gives the odd z^3 term.
usage: nlpb.py <prefix> <d> <sigma> <c> [h=0.25] [Smax=40 (also -zmin)]   (run from pilot/)
"""
import numpy as np, glob, sys
import scipy.sparse as sp, scipy.sparse.linalg as spl

lB = 7.14; ds = 3.5; w = 0.75
pre, dt, sg, c = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
h = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
R = (dt + ds) / 2; xr = dt / 2; xc0 = xr + w / 2
lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
s = (np.arange(int(Smax / h)) + 0.5) * h
zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
NS, NZ = s.size, zz.size
S, Z = np.meshgrid(s, zz, indexing="ij")
vol = 2 * np.pi * S * h * h


def laplacian():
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
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NS * NZ, NS * NZ))


Lap = laplacian()


def charging(rp, rm, xc, lams):
    """rp, rm: background cation/anion densities on the zz grid (A^-3). Returns potential at the centre for each lam."""
    dist = np.sqrt(S ** 2 + (Z - xc) ** 2)
    out = dist >= R
    shell = np.abs(dist - R / 2) < h / 2
    unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel()
    RP = np.where(out, rp[None, :], 0.0).ravel(); RM = np.where(out, rm[None, :], 0.0).ravel()
    jc = np.argmin(np.abs(zz - xc)); kc = jc        # cell (0, jc) is inside the shell: potential ~ constant there
    phi = np.zeros(NS * NZ); res = []
    for lam in lams:
        for it in range(40):
            ep, em = np.exp(-phi), np.exp(phi)
            F = Lap @ phi + 4 * np.pi * lB * (lam * unit + RP * (ep - 1) - RM * (em - 1))
            J = Lap - sp.diags(4 * np.pi * lB * (RP * ep + RM * em))
            dphi = spl.spsolve(J.tocsc(), -F)
            phi += dphi
            if np.max(np.abs(dphi)) < 1e-7:
                break
        res.append(phi.reshape(NS, NZ)[0, kc])
    return np.array(res)


def profiles():
    fs = sorted(glob.glob(f"r2/{pre}_{sg}_{c}_0_{dt}_*.npz"))
    rs = [np.load(f) for f in fs]
    zs = rs[0]["zs"]; rp = np.mean([r["rho"][0] for r in rs], axis=0); rm = np.mean([r["rho"][1] for r in rs], axis=0)
    H = float(rs[0]["H"]); n0 = np.mean([float(r["cmid"]) for r in rs]) * 6.022e-4
    return zs, rp, rm, H, n0, len(fs)


zs, rp, rm, H, n0, nf = profiles()
# wall-0 background on the solver grid (zero inside the wall and beyond the box; the far wall is >= 60 A away)
RPg = np.interp(zz, zs, rp, left=0.0, right=float(np.mean(rp[np.abs(zs - H / 2) < 8])))
RMg = np.interp(zz, zs, rm, left=0.0, right=float(np.mean(rm[np.abs(zs - H / 2) < 8])))
RPg[zz < ds / 2] = 0.0; RMg[zz < ds / 2] = 0.0
B = np.full(NZ, n0)
lam_pos = np.arange(0, 4.0001, 0.25); lam_neg = -lam_pos
out = {}
for lab, lams in (("+", lam_pos), ("-", lam_neg)):
    pw = charging(RPg, RMg, xc0, lams); pb = charging(B, B, xc0, lams)
    d = pw - pb
    Wch = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(lams))])
    for z in (2, 3, 4):
        k = int(round(z / 0.25)); out[(1 if lab == "+" else -1) * z] = Wch[k]
print(f"{pre} d={dt} sigma={sg} c={c}: {nf} neutral seeds, n0={n0/6.022e-4:.3f} M, h={h}, contact x={xc0:.2f}")
print(" z   dW_charge(NLPB)   linear-response part (from small lam)")
for z in (4, 3, 2, -2, -3, -4):
    print(f" {z:+d}   {out[z]:+.3f}")
print(" odd/z (charging only) and even/z^2:")
for z in (2, 3, 4):
    print(f" z={z}: odd/z {(out[z]-out[-z])/2/z:+.4f}   even/z^2 {(out[z]+out[-z])/2/z**2:+.4f}")
c3s = [-(out[z] - out[-z]) / 2 / z / z ** 2 for z in (2, 3, 4)]
print(f"MCPROF d={dt} sigma={sg} c={c}: c3_NL(z=2,3,4) = {c3s[0]:.4f} {c3s[1]:.4f} {c3s[2]:.4f}")
