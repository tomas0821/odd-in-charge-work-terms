"""L and P: closed form c3^(0) = -(1/6) int rho_q G^3 with (a) the inhomogeneous linear-response G of tier C's own NLPB problem and
(b) a bulk Debye-Hueckel sphere G (the kill_panel5 route); NLPB small-lambda check of phi^(2) sign; c3_NL(z) at small and large z.
Same grid, background and geometry as pilot/nlpb_mc.py (copied functions)."""
import numpy as np, glob, sys, math
import scipy.sparse as sp, scipy.sparse.linalg as spl
lB = 7.14; ds = 3.5; w = 0.75
pre, dt, sg, c = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]; h = 0.25
R = (dt + ds) / 2; xr = dt / 2; xc0 = xr + w / 2
lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
NS, NZ = s.size, zz.size; S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
exec(open("nlpb_mc.py").read().split("def laplacian():")[1].split("Lap = laplacian()")[0].join(["def laplacian():", ""]) if False else "")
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

def solve(rp_, rm_, lam, phi0=None):
    RP = np.where(out, rp_[None, :], 0.0).ravel(); RM = np.where(out, rm_[None, :], 0.0).ravel()
    phi = np.zeros(NS * NZ) if phi0 is None else phi0.copy()
    for it in range(60):
        ep, em = np.exp(-phi), np.exp(phi)
        F = Lap @ phi + 4 * np.pi * lB * (lam * unit + RP * (ep - 1) - RM * (em - 1))
        J = Lap - sp.diags(4 * np.pi * lB * (RP * ep + RM * em))
        dphi = spl.spsolve(J.tocsc(), -F); phi += dphi
        if np.max(np.abs(dphi)) < 1e-10: break
    return phi, RP, RM

def linear(rp_, rm_):
    RP = np.where(out, rp_[None, :], 0.0).ravel(); RM = np.where(out, rm_[None, :], 0.0).ravel()
    J = Lap - sp.diags(4 * np.pi * lB * (RP + RM)); G = spl.spsolve(J.tocsc(), -4 * np.pi * lB * unit)
    return G, RP, RM

Gw, RP, RM = linear(RPg, RMg); Gb, _, _ = linear(B, B)
rq = (RP - RM); V = vol.ravel()
I3 = float(np.sum(rq * Gw ** 3 * V))
c30 = -I3 / 6
print(f"{pre} d={dt} sigma={sg} c={c}: n0={n0/6.022e-4:.3f} M, grid {NS}x{NZ}")
print(f"  closed form, tier-C's own inhomogeneous G:  int rho_q G^3 = {I3:+.5f};  c3^(0) = -(1/6) int = {c30:+.5f}")
# second-order potential at the centre: numerical vs +1/2 int rho_q G^3
for lam in (0.05, 0.1):
    pp, *_ = solve(RPg, RMg, lam); pm, *_ = solve(RPg, RMg, -lam)
    phi2 = (pp.reshape(NS, NZ)[0, jc] + pm.reshape(NS, NZ)[0, jc]) / 2 / lam ** 2
    print(f"  lam={lam}: phi2(centre) from NLPB = {phi2:+.5f}  vs  +1/2 int rho_q G^3 = {I3/2:+.5f}  (-1/2 int = {-I3/2:+.5f})")
# NLPB c3 at small z: charging integral over fine lambda, wall minus bulk
def wch(lams, rp_, rm_):
    res = []; phi = None
    for lam in lams:
        phi, *_ = solve(rp_, rm_, lam, phi); res.append(phi.reshape(NS, NZ)[0, jc])
    return np.array(res)
lp = np.linspace(0, 1.0, 21)
W = {}
for sgn in (1, -1):
    d = wch(sgn * lp, RPg, RMg) - wch(sgn * lp, B, B)
    Wc = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(sgn * lp))])
    for zq in (0.25, 0.5, 1.0):
        W[sgn * zq] = Wc[int(round(zq / 0.05))]
for zq in (0.25, 0.5, 1.0):
    print(f"  c3_NL(z={zq}) = {-(W[zq] - W[-zq]) / 2 / zq ** 3:+.5f}")
# DH-sphere bulk G (kill_panel5 route): G = lB exp(-k(r-R))/((1+kR) r), r >= R, integrated over the salt half-space
k0 = math.sqrt(4 * np.pi * lB * 2 * n0)
GD = np.where(out, lB * np.exp(-k0 * (dist - R)) / ((1 + k0 * R) * np.maximum(dist, R)), 0.0).ravel()
I3D = float(np.sum(rq * GD ** 3 * V))
print(f"  closed form with bulk DH-sphere G: c3^(0) = {-I3D/6:+.5f};   G_c(centre) inhom {Gw.reshape(NS,NZ)[0,jc]:.3f}, bulk {Gb.reshape(NS,NZ)[0,jc]:.3f}")
