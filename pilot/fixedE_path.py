"""Pre-submission check (2026-12-09; read-only; run from pilot/): how much does a fixed-E path (inner-layer capacity C_i) change the reacting charge vs the fixed-sigma
Frumkin-Petrii slope of S4_frumkin.py?  Works at off-grid sigma: excess over GC, W - z<psi_GC>_win, interpolated linearly in sigma
at each c, GC part recomputed at the actual sigma. Cation frame (charge symmetry), alpha = 0.5."""
import os, sys, math, numpy as np
sys.path.insert(0, ".")   # run from pilot/
src = open("S4_frumkin.py").read()
exec(src.split("# z_eff (i): cubic contribution")[0])          # FIT, NEU, R, wdiff, gc, gcw; writes nothing
kTe = 0.025693  # V
def cmid(d, c): return float(np.mean([S[(d, s_, c)]["cm"] for s_ in SIGS if (d, s_, c) in S]))
def psi2(sig, c): return gc(sig, c, X2)[0]                        # magnitude, kT/e
def win(sig, c, key): return gcw(sig, c, XW[key])[1]             # magnitude averaged over the window
def excess(d, c, sig, z, nocub=False):
    """W(z) incl. W0 minus the GC work -z<psi_GC>_win (attracting, cation frame), interpolated in sigma at fixed c"""
    sg = [s for s in SIGS if (d, s, c) in R]; xs = np.array([float(s) for s in sg]); ys = []
    for s in sg:
        k = (d, s, c); w, _ = wdiff(k, z); w += NEU[k]["W0"]
        if nocub: w -= R[k]["c3"] * z ** 3
        ys.append(w - (-z * R[k]["pr"]))
    return float(np.interp(sig, xs, ys))
def lnj_fixedE(d, c, sig, zo, zr, nocub=False):
    W = lambda z: excess(d, c, sig, z, nocub) - z * win(sig, cmid(d, c), (d, "0.1", c))
    return -((1 - AL) * W(zo) + AL * W(zr))
def lnj_gc(d, c, sig, zo, zr):
    return -((1 - AL) * (-zo) + AL * (-zr)) * win(sig, cmid(d, c), (d, "0.1", c))
def sigma_at(E, c, Ci):
    lo, hi = 1e-4, 0.6
    for _ in range(80):
        m = (lo + hi) / 2; f = m / Ci + psi2(m, c) * kTe - E
        lo, hi = (m, hi) if f < 0 else (lo, m)
    return (lo + hi) / 2
CS3 = ("0.03", "0.06", "0.1")
for d, (zo, zr) in (("6.6", (3, 2)), ("8.4", (3, 4))):
    for s0 in (0.05, 0.1):
        # fixed sigma (no -alpha psi term needed: we use the fixed-E definition z = alpha + d ln j / d|psi2| on both paths for comparability)
        for lab, Ci in (("fixed sigma", None), ("fixed E, C_i = 20 uF/cm2", 0.20), ("fixed E, C_i = 40 uF/cm2", 0.40)):
            if Ci is None: sg = [s0] * 3
            else:
                E = s0 / Ci + psi2(s0, cmid(d, "0.03")) * kTe; sg = [sigma_at(E, cmid(d, c), Ci) for c in CS3]
            X = np.array([psi2(s, cmid(d, c)) for s, c in zip(sg, CS3)])
            Y = np.array([lnj_fixedE(d, c, s, zo, zr) for s, c in zip(sg, CS3)])
            Yn = np.array([lnj_fixedE(d, c, s, zo, zr, True) for s, c in zip(sg, CS3)])
            Yg = np.array([lnj_gc(d, c, s, zo, zr) for s, c in zip(sg, CS3)])
            sl = lambda y: AL + np.polyfit(X, y, 1)[0]
            print(f"{d} {zo}/{zr} sigma(0.03 M) = {s0}: {lab:26s} sigma over 0.03-0.1 M = {sg[0]:.3f}-{sg[2]:.3f}  "
                  f"z(MC) {sl(Y):.2f}  z(no cubic) {sl(Yn):.2f}  z(GC) {sl(Yg):.2f}  MC-GC {sl(Y) - sl(Yg):+.2f}")
