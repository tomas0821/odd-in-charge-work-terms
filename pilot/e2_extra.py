"""Extra even-part checks. Run from pilot/ with the edlmc venv:  python e2_extra.py <e2_linear_output.txt>
(1) subgroup chi2 of MC e2 - e2_lin and MC e2 - MPB5 by sigma; (2) MPB5 u2 on analytic GC profiles (nominal c and measured cmid),
window-averaged over 8 points in [x_r, x_r + 0.75] like closure_band.py; (3) hybrid residual at z = 4 in the sigma 0.15 / d 8.4 group."""
import io, contextlib, re, math, sys
import numpy as np
from scipy.stats import chi2 as C2
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("even_part_stats.py").read())
LIN = {}
for l in open(sys.argv[1]):
    m = re.match(r"\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|\s+([\d.]+)\s+\|\s+([-+\d.]+)", l)
    if m: LIN[(m[1], m[2], m[3])] = float(m[5])
K = [r["key"] for r in rows]; e2 = np.array([r["e2"] for r in rows]); se2 = np.array([r["se2"] for r in rows])
m5 = np.array([r["m5c"] for r in rows]); eA = np.array([LIN[k] for k in K]); w = 1 / se2 ** 2


def grp(lab, dd, m):
    x = float(np.sum((dd[m] / se2[m]) ** 2)); mu = np.sum(w[m] * dd[m]) / np.sum(w[m]); s = math.sqrt(1 / np.sum(w[m]))
    return f"{lab}: wmean {mu:+.4f} ± {s:.4f} ({mu / s:+.1f} s.e.), chi2 about 0 {x:.1f}/{len(m)} (p {C2.sf(x, len(m)):.3f})"


print("(1) subgroups")
for lab, m in (("sigma <= 0.05 (20)", [i for i, k in enumerate(K) if float(k[1]) <= 0.05]),
               ("sigma >= 0.1 (20)", [i for i, k in enumerate(K) if float(k[1]) >= 0.1]),
               ("sigma 0.1 (10)", [i for i, k in enumerate(K) if k[1] == "0.1"]), ("sigma 0.15 (10)", [i for i, k in enumerate(K) if k[1] == "0.15"]),
               ("all (40)", list(range(40)))):
    print(f"  {lab:20s} " + grp("MC - lin", e2 - eA, m) + " | " + grp("MC - MPB5", e2 - m5, m))

print("(2) MPB5 u2 on analytic GC profiles")
lB = 7.14; ds = 3.5; X2 = 1.75


def gc_tot(sig, c, x):
    sn = sig / 1.602176634e-19 * 1e-20; kap = math.sqrt(c) / 3.04; n0 = c * 6.022e-4
    p2 = 2 * math.asinh(2 * math.pi * lB * sn / kap); psi = 4 * math.atanh(math.tanh(p2 / 4) * math.exp(-kap * (x - X2)))
    return 2 * n0 * math.cosh(psi)


def mpb5(d, sig, c):
    R = (d + ds) / 2; xr = d / 2; k0 = math.sqrt(8 * math.pi * lB * c * 6.022e-4); f0 = 1 / (1 + k0 * R)
    fs = [2 / (2 + math.sqrt(4 * math.pi * lB * gc_tot(sig, c, x)) * (x + R - ds / 2)) for x in np.linspace(xr, xr + 0.75, 8)]
    return lB / (2 * R) * (np.mean(fs) - f0)


for lab, cfun in (("nominal c", lambda k, r: float(k[2])), ("measured cmid", lambda k, r: S[k]["cm"])):
    g = np.array([mpb5(float(k[0]), float(k[1]), cfun(k, r)) for k, r in zip(K, rows)])
    dd = e2 - g
    print(f"  GC profiles, {lab}: MPB5(GC) - MPB5(MC profiles) mean {np.mean(g - m5):+.4f} (range {np.min(g - m5):+.4f}..{np.max(g - m5):+.4f}); "
          + grp("MC e2 - MPB5(GC)", dd, list(range(40))) + f"; positive {int(np.sum(dd > 0))}/40; |pull|>3 {int(np.sum(np.abs(dd / se2) > 3))}")
    m = [i for i, k in enumerate(K) if k[0] == "8.4" and k[1] == "0.15"]
    print("     " + grp("sigma 0.15 / d 8.4 group", dd, m))

print("(3) hybrid residual at z = 4 (MC even/z^2 - [MPB5 + NLPB increment]) by group")
mc = np.array([r["evz"][4.0][0] for r in rows]); se = np.array([r["evz"][4.0][1] for r in rows])
hyb = np.array([r["m5c"] + (r["tc"][4][1] - r["e2tc"]) for r in rows]); dd = mc - hyb; ww = 1 / se ** 2
for lab, m in (("sigma 0.15, d 8.4", [i for i, k in enumerate(K) if k[0] == "8.4" and k[1] == "0.15"]), ("other 35", [i for i, k in enumerate(K) if not (k[0] == "8.4" and k[1] == "0.15")])):
    mu = np.sum(ww[m] * dd[m]) / np.sum(ww[m]); s = math.sqrt(1 / np.sum(ww[m])); x = float(np.sum((dd[m] / se[m]) ** 2))
    print(f"  {lab}: wmean {mu:+.4f} ± {s:.4f} ({mu / s:+.1f} s.e.), chi2 {x:.1f}/{len(m)}, max |pull| {np.max(np.abs(dd[m] / se[m])):.1f}")
print(f"  all: max |pull| {np.max(np.abs(dd / se)):.2f}; pulls > 2: {int(np.sum(np.abs(dd / se) > 2))}/40")
