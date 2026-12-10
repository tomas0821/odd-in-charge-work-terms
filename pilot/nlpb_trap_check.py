"""Pre-submission check (2026-12-09): is the 1-3 % gap between c3^(0) and 'full NLPB at z -> 0' in Appendix B a trapezoid-rule artefact of the
charging integral?  Same grid, background and solver as pilot/closed_form_check.py (which used dlam = 0.05 up to z = 0.25).
Also quantifies the trapezoid bias of the production NLPB charging (dlam = 0.25, Table S4) at z = 2, 3, 4.
usage (from pilot/): python nlpb_trap_check.py <prefix> <d> <sigma> <c>"""
import numpy as np, glob, sys, time
import scipy.sparse as sp, scipy.sparse.linalg as spl
lB = 7.14; ds = 3.5; w = 0.75
pre, dt, sg, c = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]; h = 0.25
R = (dt + ds) / 2; xr = dt / 2; xc0 = xr + w / 2
lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
NS, NZ = s.size, zz.size; S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
src = open("nlpb_mc.py").read()
exec("def laplacian():" + src.split("def laplacian():")[1].split("Lap = laplacian()")[0])
Lap = laplacian()
fs = sorted(glob.glob(f"r2/{pre}_{sg}_{c}_0_{dt}_*.npz")); rs = [np.load(f) for f in fs]
zs = rs[0]["zs"]; rp = np.mean([r["rho"][0] for r in rs], axis=0); rm = np.mean([r["rho"][1] for r in rs], axis=0)
H = float(rs[0]["H"]); n0 = np.mean([float(r["cmid"]) for r in rs]) * 6.022e-4
RPg = np.interp(zz, zs, rp, left=0.0, right=float(np.mean(rp[np.abs(zs - H / 2) < 8])))
RMg = np.interp(zz, zs, rm, left=0.0, right=float(np.mean(rm[np.abs(zs - H / 2) < 8])))
RPg[zz < ds / 2] = 0.0; RMg[zz < ds / 2] = 0.0; B = np.full(NZ, n0)
dist = np.sqrt(S ** 2 + (Z - xc0) ** 2); out = dist >= R; shell = np.abs(dist - R / 2) < h / 2
unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel(); jc = np.argmin(np.abs(zz - xc0))


def solve(rp_, rm_, lam, phi0=None, tol=1e-11):
    RP = np.where(out, rp_[None, :], 0.0).ravel(); RM = np.where(out, rm_[None, :], 0.0).ravel()
    phi = np.zeros(NS * NZ) if phi0 is None else phi0.copy()
    for it in range(60):
        ep, em = np.exp(-phi), np.exp(phi)
        F = Lap @ phi + 4 * np.pi * lB * (lam * unit + RP * (ep - 1) - RM * (em - 1))
        J = Lap - sp.diags(4 * np.pi * lB * (RP * ep + RM * em))
        dphi = spl.spsolve(J.tocsc(), -F); phi += dphi
        if np.max(np.abs(dphi)) < tol: break
    return phi


def centre(lams, rp_, rm_):
    res = []; phi = None
    for lam in lams:
        phi = solve(rp_, rm_, lam, phi); res.append(phi.reshape(NS, NZ)[0, jc])
    return np.array(res)


def charging(lams):
    """W(+z) and W(-z) on the grid lams (wall minus bulk), cumulative trapezoid."""
    W = {}
    for sgn in (1, -1):
        d = centre(sgn * lams, RPg, RMg) - centre(sgn * lams, B, B)
        W[sgn] = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(sgn * lams))])
    return W


t0 = time.time()
# closed form with the inhomogeneous G
RP = np.where(out, RPg[None, :], 0.0).ravel(); RM = np.where(out, RMg[None, :], 0.0).ravel()
G = spl.spsolve((Lap - sp.diags(4 * np.pi * lB * (RP + RM))).tocsc(), -4 * np.pi * lB * unit)
c30 = -float(np.sum((RP - RM) * G ** 3 * vol.ravel())) / 6
print(f"{pre} d={dt} sigma={sg} c={c}: n0={n0 / 6.022e-4:.3f} M, grid {NS}x{NZ}; closed form c3^(0) = {c30:.5f}")
# small z: dlam = 0.0125 up to z = 0.5; subsample to dlam = 0.025, 0.05
lf = np.linspace(0, 0.5, 41)
# recompute cleanly from the stored centre potentials
dfine = {}
for sgn in (1, -1):
    dfine[sgn] = centre(sgn * lf, RPg, RMg) - centre(sgn * lf, B, B)
for step, lab in ((1, 0.0125), (2, 0.025), (4, 0.05)):
    for zq in (0.25, 0.5):
        k = int(round(zq / 0.0125)); idx = np.arange(0, k + 1, step)
        Wp = np.trapezoid(dfine[1][idx], lf[idx]); Wm = np.trapezoid(dfine[-1][idx], -lf[idx])
        print(f"  dlam {lab:.4f}: c3_NL(z={zq}) = {-(Wp - Wm) / 2 / zq ** 3:.5f}   (trapezoid lam^2 bias h^2/(2z^2) = {100 * lab ** 2 / (2 * zq ** 2):.2f}%)")
print(f"  [{time.time() - t0:.0f}s]", flush=True)
# production charges: dlam = 0.25 (Table S4) vs 0.125, Richardson
lp = np.arange(0, 4.0001, 0.125); dp = {sgn: centre(sgn * lp, RPg, RMg) - centre(sgn * lp, B, B) for sgn in (1, -1)}
for zq in (2, 3, 4):
    k = int(round(zq / 0.125)); r = {}
    for step in (1, 2):
        idx = np.arange(0, k + 1, step)
        Wp = np.trapezoid(dp[1][idx], lp[idx]); Wm = np.trapezoid(dp[-1][idx], -lp[idx])
        r[step] = (-(Wp - Wm) / 2 / zq ** 3, (Wp + Wm) / 2 / zq ** 2)
    c3R = r[1][0] + (r[1][0] - r[2][0]) / 3; evR = r[1][1] + (r[1][1] - r[2][1]) / 3
    print(f"  z={zq}: c3_NL dlam 0.25 {r[2][0]:.5f}, 0.125 {r[1][0]:.5f}, Richardson {c3R:.5f} (0.25 biased by {100 * (r[2][0] / c3R - 1):+.2f}%); "
          f"even/z^2 0.25 {r[2][1]:+.5f}, Richardson {evR:+.5f}")
print(f"  [{time.time() - t0:.0f}s]")
