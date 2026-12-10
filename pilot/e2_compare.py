"""Compare e2 estimates per state: MC e2 (FIT, errors incl. W0), MPB5 u2 (tier B window mean, as in Table S1), tier C's two-point
e2^NL (even_part_stats.py: e4 = (ev4 - ev2)/12, e2 = ev2 - 4 e4), and the exact linear-response e2_lin from e2_linear.py
(A: inhomogeneous profile; B: uniform local kappa; MPB5 formula at x_c).
Usage (from pilot/, edlmc venv): python e2_compare.py <e2_linear output>"""
import io, contextlib, re, math, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("even_part_stats.py").read())          # defines rows (e2, se2, m5c, e2tc, e4tc, key ...)
LIN = {}
for l in open(sys.argv[1]):
    m = re.match(r"\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\|\s+([\d.]+)\s+\|\s+([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)\s+\|\s+([-+\d.]+)\s+([-+\d.]+)", l)
    if m:
        k = (m[1], m[2], m[3]); LIN[k] = dict(kl=float(m[4]), eA=float(m[5]), eB=float(m[6]), eC=float(m[7]), mB=float(m[8]), mC=float(m[9]))


def summ(lab, dd, ee=None):
    s = f"{lab}: mean {dd.mean():+.4f}, sd {dd.std(ddof=1):.4f}, range {dd.min():+.4f}..{dd.max():+.4f}, positive {int(np.sum(dd > 0))}/{len(dd)}"
    if ee is not None:
        w = 1 / ee ** 2; m = np.sum(w * dd) / np.sum(w)
        s += f"; wmean {m:+.4f} ± {math.sqrt(1 / np.sum(w)):.4f}; chi2 about 0 {np.sum((dd / ee) ** 2):.1f}/{len(dd)}; |pull|>3 {int(np.sum(np.abs(dd / ee) > 3))}"
    print(s)


K = [r["key"] for r in rows]
e2 = np.array([r["e2"] for r in rows]); se2 = np.array([r["se2"] for r in rows]); m5 = np.array([r["m5c"] for r in rows])
e2tc = np.array([r["e2tc"] for r in rows]); eA = np.array([LIN[k]["eA"] for k in K]); eB = np.array([LIN[k]["eB"] for k in K])
mB = np.array([LIN[k]["mB"] for k in K]); kl = np.array([LIN[k]["kl"] for k in K]); eC = np.array([LIN[k]["eC"] for k in K]); mC = np.array([LIN[k]["mC"] for k in K])
print(f"{'d':>4} {'sig':>5} {'c':>5} | kloc/k0 | MC e2 ± se       | MPB5(tab) MPB5@xc | e2_lin  e2NL(2pt) | e2_Bloc | MC-lin  pull | MPB5-lin | locK err  f-formula err")
for i, k in enumerate(K):
    print(f"{k[0]:>4} {k[1]:>5} {k[2]:>5} | {kl[i]:7.2f} | {e2[i]:+.4f} ± {se2[i]:.4f} | {m5[i]:+.4f}  {mB[i]:+.4f} | {eA[i]:+.4f} {e2tc[i]:+.4f}  | "
          f"{eB[i]:+.4f} | {e2[i] - eA[i]:+.4f} {(e2[i] - eA[i]) / se2[i]:+5.1f} | {m5[i] - eA[i]:+.4f}  | {eB[i] - eA[i]:+.4f}   {mB[i] - eB[i]:+.4f}")
print()
summ("tier C two-point e2^NL - exact z->0 e2_lin", e2tc - eA)
summ("MPB5 u2 (Table S1) - e2_lin  [MPB5's approximation error vs the same linearised equation]", m5 - eA)
summ("  local-constant-kappa part: e2_B(uniform k_loc, exact) - e2_lin", eB - eA)
summ("  near-wall f-formula part at k_loc: MPB5(x_c, k_loc) - e2_B", mB - eB)
summ("  f-formula at bulk kappa: MPB5(x_c, k0) - e2_C", mC - eC)
summ("  window/8-point vs centre: MPB5(Table S1) - MPB5(x_c)", m5 - mB)
summ("MC e2 - e2_lin (beyond linear test-charge on the same profiles)", e2 - eA, se2)
summ("MC e2 - e2^NL two-point (paper: -(0.0117 ± 0.0023))", e2 - e2tc, se2)
summ("MC e2 - MPB5 (paper: +0.0027 ± 0.0023)", e2 - m5, se2)
# how much of MPB5's agreement is its approximation error: compare (MC - lin) with (MPB5 - lin) state by state
r = np.corrcoef(e2 - eA, m5 - eA)[0, 1]
print(f"corr(MC - lin, MPB5 - lin) over 40 states: {r:+.2f}; corr(MPB5 - lin, k_loc/k0) {np.corrcoef(m5 - eA, kl)[0, 1]:+.2f}; "
      f"corr(MC - lin, k_loc/k0) {np.corrcoef(e2 - eA, kl)[0, 1]:+.2f}")
w = 1 / se2 ** 2
b = np.sum(w * (m5 - eA) * (e2 - eA)) / np.sum(w * (m5 - eA) ** 2)
chi_b = np.sum(((e2 - eA) - b * (m5 - eA)) ** 2 * w)
print(f"weighted fit MC - lin = b (MPB5 - lin): b = {b:.2f} ± {math.sqrt(1 / np.sum(w * (m5 - eA) ** 2)):.2f}, chi2 {chi_b:.1f}/39")
for sg in ("0.025", "0.05", "0.1", "0.15"):
    m = [i for i, k in enumerate(K) if k[1] == sg]
    print(f"  sigma {sg}: MPB5 - lin mean {np.mean((m5 - eA)[m]):+.4f}; MC - lin wmean {np.sum(w[m] * (e2 - eA)[m]) / np.sum(w[m]):+.4f} "
          f"± {math.sqrt(1 / np.sum(w[m])):.4f}; local-kappa part {np.mean((eB - eA)[m]):+.4f}")
    print(f"      e2^NL - MC e2 wmean {np.sum(w[m] * (e2tc - e2)[m]) / np.sum(w[m]):+.4f} ± {math.sqrt(1 / np.sum(w[m])):.4f} "
          f"(chi2 {np.sum(((e2tc - e2) / se2)[m] ** 2):.1f}/{len(m)}); MC e2 - MPB5 wmean {np.sum(w[m] * (e2 - m5)[m]) / np.sum(w[m]):+.4f} "
          f"± {math.sqrt(1 / np.sum(w[m])):.4f}; MPB5 binds more than lin in {int(np.sum((m5 - eA)[m] < 0))}/{len(m)}")
for cc in ("0.03", "0.06", "0.1", "0.3", "0.6"):
    m = [i for i, k in enumerate(K) if k[2] == cc]
    print(f"  c {cc}: MPB5 - lin mean {np.mean((m5 - eA)[m]):+.4f}; MC - lin wmean {np.sum(w[m] * (e2 - eA)[m]) / np.sum(w[m]):+.4f} "
          f"± {math.sqrt(1 / np.sum(w[m])):.4f}")
for dd in ("6.6", "8.4"):
    m = [i for i, k in enumerate(K) if k[0] == dd]
    print(f"  d {dd}: MPB5 - lin mean {np.mean((m5 - eA)[m]):+.4f}; MC - lin wmean {np.sum(w[m] * (e2 - eA)[m]) / np.sum(w[m]):+.4f} "
          f"± {math.sqrt(1 / np.sum(w[m])):.4f}; MC - MPB5 wmean {np.sum(w[m] * (e2 - m5)[m]) / np.sum(w[m]):+.4f}")
# sign count of the paper's 29/40 (NLPB e2 less binding than MC e2)
print(f"NLPB two-point e2 > MC e2 (less binding) in {int(np.sum(e2tc > e2))}/40; e2_lin > MC e2 in {int(np.sum(eA > e2))}/40")
# C4: statistical power, e2 errors vs even(4)/16 errors
e4z = np.array([r["evz"][4.0][1] for r in rows]); e3z = np.array([r["evz"][3.0][1] for r in rows])
print(f"s.e. of e2 (incl W0): median {np.median(se2):.4f}, range {se2.min():.4f}-{se2.max():.4f}; s.e. of even(4)/16 (incl W0/16): median "
      f"{np.median(e4z):.4f}, range {e4z.min():.4f}-{e4z.max():.4f}; even(3)/9: median {np.median(e3z):.4f}")
# C4: chi2 of e2 - MPB5 excluding the sigma 0.15 / d 8.4 group, and excluding all sigma 0.15
dd = e2 - m5
for lab, m in (("all 40", list(range(40))), ("without sigma 0.15, d 8.4 (35)", [i for i, k in enumerate(K) if not (k[0] == "8.4" and k[1] == "0.15")]),
               ("without all sigma 0.15 (30)", [i for i, k in enumerate(K) if k[1] != "0.15"]), ("sigma 0.15, d 8.4 only (5)", [i for i, k in enumerate(K) if k[0] == "8.4" and k[1] == "0.15"])):
    from scipy.stats import chi2 as C2
    x = np.sum((dd[m] / se2[m]) ** 2); print(f"  e2 - MPB5 chi2 {lab}: {x:.1f}/{len(m)} (p = {C2.sf(x, len(m)):.3f}); wmean {np.sum(w[m] * dd[m]) / np.sum(w[m]):+.4f} ± {math.sqrt(1 / np.sum(w[m])):.4f}")
from scipy.stats import chi2 as C2
print(f"  hybrid z=4 chi2 108.2/40: p = {C2.sf(108.2, 40):.1e}; z=3 69.3/40: p = {C2.sf(69.3, 40):.4f}; MPB5-alone z=4 305/40 p = {C2.sf(305.1, 40):.1e}")
