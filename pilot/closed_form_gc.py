"""Closed-form c3^(0) = -(1/6) int rho_q G^3 on ANALYTIC Gouy-Chapman profiles (one linear solve on the NLPB grid of nlpb_mc.py).
Usage from pilot/: python closed_form_gc.py <d> <sigma> <c>; the three Appendix B states are 8.4 0.1 0.1, 6.6 0.05 0.1 and 6.6 0.15 0.03
(referee panel round 2, R1)."""
# closed-form c3^(0) on analytic GC profiles (same grid/geometry as nlpb_gc.py / closed_form_check.py); linear solve only
import numpy as np, sys, math
import scipy.sparse as sp, scipy.sparse.linalg as spl
lB = 7.14; ds = 3.5; w = 0.75; h = 0.25
dt, sgv, cv = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
R = (dt + ds) / 2; xr = dt / 2; xc0 = xr + w / 2
lamD = 3.04 / np.sqrt(cv); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
NS, NZ = s.size, zz.size; S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
src = open("nlpb_mc.py").read()
exec("def laplacian():" + src.split("def laplacian():")[1].split("Lap = laplacian()")[0])
Lap = laplacian()
n0 = cv * 6.022e-4; kap = 1 / lamD; sn = sgv / 16.02
p0 = 2 * np.arcsinh(2 * np.pi * lB * sn / kap)
psiG = np.where(zz >= ds / 2, 4 * np.arctanh(np.tanh(p0 / 4) * np.exp(-kap * np.clip(zz - ds / 2, 0, None))), 0.0)
RPg = np.where(zz >= ds / 2, n0 * np.exp(-psiG), 0.0); RMg = np.where(zz >= ds / 2, n0 * np.exp(psiG), 0.0)
dist = np.sqrt(S ** 2 + (Z - xc0) ** 2); out = dist >= R; shell = np.abs(dist - R / 2) < h / 2
unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel()
RP = np.where(out, RPg[None, :], 0.0).ravel(); RM = np.where(out, RMg[None, :], 0.0).ravel()
J = Lap - sp.diags(4 * np.pi * lB * (RP + RM)); G = spl.spsolve(J.tocsc(), -4 * np.pi * lB * unit)
I3 = float(np.sum((RP - RM) * G ** 3 * vol.ravel()))
print(f"GC-profile closed form d={dt} sigma={sgv} c={cv}: c3^(0) = {-I3/6:+.5f}")
