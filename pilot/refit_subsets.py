"""Pre-submission check (2026-12-09; writes nothing): global refits on state subsets and with the odd-|z| salt correction. Run from pilot/ with the edlmc venv:
    python refit_subsets.py
Reproduces the headline global statistics (resolved count, free exponent p, NLPB share s, e2 - MPB5, e4, NLPB e2 shortfall,
hybrid z = 4 chi^2) from S4_states.pkl, then
  (B1) excludes the low-Q_wall states (Q_wall = L^2 sigma / e below a threshold), recomputing the pooled errors on the subset;
  (W3) corrects the odd-z (|z| = 1, 3) data for the +0.5 salt pair that split neutralisation leaves in the bulk, using
       d(odd/z)/dln c from GC at the window and d(even/z^2)/dln c from profile-evaluated MPB5 + W0 finite differences."""
import io, contextlib, math, re, pickle, glob, sys
import numpy as np
sys.path.insert(0, ".")
# neutral references (W0, W0se) exactly as S4_frumkin.py builds them; only the read-only part of that script is executed
src = open("S4_frumkin.py").read().split("# per-state fits")[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
S0, _ = pickle.load(open("S4_states.pkl", "rb"))
ALL = sorted([k for k in S0 if k[2] != "1.0"], key=lambda k: (k[0], float(k[1]), float(k[2])))
LB, DS = 7.14, 3.5

# box geometry per state from a neutral run
GEO = {}
for key in ALL:
    d, s, c = key; neup, spec = spec_for(d, s, c)
    f = sorted(glob.glob(f"r2/{neup.split(',')[0]}_{s}_{c}_0_{float(d)}_*.npz"))[0]; r = np.load(f)
    H, Lb = float(r["H"]), float(r["L"]); GEO[key] = dict(H=H, L=Lb, Q=Lb * Lb * float(s) / 16.0218,
                                                       nb=float(r["cmid"]) * 6.02214e-4 * Lb * Lb * H)


def tierC(d, s, c):
    rows = re.findall(r"z=(\d): odd/z ([-+\d.]+)\s+even/z\^2 ([-+\d.]+)", open(f"S3/tierC_{d}_{s}_{c}.txt").read())
    return {int(z): (float(o), float(e)) for z, o, e in rows[-3:]}


def tierB(d, s, c):
    t = open(f"S3/tierB_{d}_{s}_{c}.txt").read()
    ev = [float(e) for z, e in re.findall(r"^\s*(\d)\s+[+-][\d.]+ \([\d.]+\)\s+[+-][\d.]+ \([\d.]+\)\s+\|\s+[+-][\d.]+\s+([+-][\d.]+)", t, re.M)]
    return float(np.mean(ev))


def wls(X, y, e):
    M = np.vstack([np.ones_like(X), X]).T; Wm = np.diag(1 / e ** 2); C = np.linalg.inv(M.T @ Wm @ M); b = C @ M.T @ Wm @ y
    return b, C, float(np.sum(((y - M @ b) / e) ** 2))


def analyse(keys, S, label):
    pooled = {}
    for part in ("odd", "even"):
        for d in ("8.4", "6.6"):
            for k in sorted({kk for key in keys if key[0] == d for kk in S[key][part]}):
                dev = [S[key][part][k] - S[key][part][k].mean() for key in keys if key[0] == d and k in S[key][part] and len(S[key][part][k]) > 1]
                dof = sum(len(x) - 1 for x in dev)
                if dof: pooled[(part, d, k)] = np.sqrt(sum(np.sum(x ** 2) for x in dev) / dof)
    out = {}
    # odd: anchored fits, resolved count, p profile
    def sfit(key, law=2.0):
        d = key[0]; D = S[key]["odd"]; ks = sorted(D)
        y = np.array([D[k].mean() for k in ks]); e = np.array([pooled[("odd", d, k)] / np.sqrt(len(D[k])) for k in ks])
        b, C, chi = wls(np.array([k ** law for k in ks]), y, e); return -b[1], math.sqrt(C[1, 1]), chi, len(ks) - 2
    F = {k: sfit(k) for k in keys}
    out["n"] = len(keys); out["res"] = sum(F[k][0] / F[k][1] >= 3 for k in keys)
    ps = np.linspace(1.0, 3.0, 201); prof = np.array([sum(sfit(k, p)[2] for k in keys) for p in ps]); i = int(np.argmin(prof))
    dof = sum(F[k][3] for k in keys) - 1; red = prof[i] / dof
    ins = ps[prof <= prof[i] + 3.84]; inss = ps[prof <= prof[i] + 3.84 * max(1, red)]
    out["p"] = (ps[i], ins.min(), ins.max(), inss.min(), inss.max(), prof[i], dof, prof[100], prof[0])
    # share
    x = []; y = []; e = []
    for key in keys:
        d = key[0]; tc = tierC(*key); ew = np.array([pooled.get(("odd", d, float(z)), pooled[("odd", d, 4.0)]) for z in (2, 3, 4)])
        X = np.array([4.0, 9.0, 16.0]); Y = np.array([-tc[z][0] for z in (2, 3, 4)])
        x.append(float(np.sum(X * Y / ew ** 2) / np.sum(X ** 2 / ew ** 2))); y.append(F[key][0]); e.append(F[key][1])
    x, y, e = map(np.array, (x, y, e)); kk = np.sum(x * y / e ** 2) / np.sum(x ** 2 / e ** 2); chi = float(np.sum(((y - kk * x) / e) ** 2))
    bi = max(1, math.sqrt(chi / (len(x) - 1))); sek = math.sqrt(1 / np.sum(x ** 2 / e ** 2)) * bi
    out["share"] = (1 / kk, sek / kk ** 2, chi, len(x) - 1, float(np.sum(((y - x) / e) ** 2)))
    # even: e2/e4 fits with the W0 covariance, as S4_frumkin.FIT
    rows = []
    for key in keys:
        d = key[0]; E = S[key]["even"]; ke = sorted(k for k in E if k >= 1)
        ee = np.array([pooled[("even", d, k)] / np.sqrt(len(E[k])) for k in ke])
        be, Ce, _ = wls(np.array(ke) ** 2, np.array([E[k].mean() for k in ke]), ee)
        M_ = np.vstack([np.ones(len(ke)), np.array(ke) ** 2]).T; Wm_ = np.diag(1 / ee ** 2)
        sens = np.linalg.inv(M_.T @ Wm_ @ M_) @ M_.T @ Wm_ @ (-1 / np.array(ke) ** 2)
        w0se = NEU[key]["W0se"]; Ce = Ce + np.outer(sens, sens) * w0se ** 2
        tc = tierC(*key); e4tc = (tc[4][1] - tc[2][1]) / 12; e2tc = tc[2][1] - 4 * e4tc
        ev4 = (E[4.0].mean(), math.hypot(pooled[("even", d, 4.0)] / math.sqrt(len(E[4.0])), w0se / 16))
        rows.append(dict(e2=be[0], se2=math.sqrt(Ce[0, 0]), e4=be[1], se4=math.sqrt(Ce[1, 1]), m5=tierB(*key), e2tc=e2tc, e4tc=e4tc,
                         ev4=ev4, hyb4=tierB(*key) + (tc[4][1] - e2tc)))
    e2 = np.array([r["e2"] for r in rows]); se2 = np.array([r["se2"] for r in rows]); m5 = np.array([r["m5"] for r in rows])
    w = 1 / se2 ** 2; dd = e2 - m5
    out["e2m5"] = (np.sum(w * dd) / np.sum(w), math.sqrt(1 / np.sum(w)), float(np.sum((dd / se2) ** 2)), len(dd))
    sh = np.array([r["e2tc"] for r in rows]) - e2
    out["nlshort"] = (np.sum(w * sh) / np.sum(w), math.sqrt(1 / np.sum(w)), int(np.sum(sh > 0)))
    e4 = np.array([r["e4"] for r in rows]); w4 = 1 / np.array([r["se4"] for r in rows]) ** 2
    out["e4"] = (np.sum(w4 * e4) / np.sum(w4), math.sqrt(1 / np.sum(w4)), float(np.mean([r["e4tc"] for r in rows])))
    mc4 = np.array([r["ev4"][0] for r in rows]); s4 = np.array([r["ev4"][1] for r in rows])
    out["chi4"] = (float(np.sum(((mc4 - m5) / s4) ** 2)), float(np.sum(((mc4 - np.array([r["hyb4"] for r in rows])) / s4) ** 2)), len(rows))
    p = out["p"]; s_ = out["share"]
    print(f"{label:48s} n={out['n']:2d} resolved {out['res']:2d}/{out['n']} | p {p[0]:.2f} (95% {p[1]:.2f}-{p[2]:.2f}; scaled {p[3]:.2f}-{p[4]:.2f}) "
          f"chi2min {p[5]:.1f}/{p[6]} chi2(p=2) {p[7]:.1f} chi2(p=1) {p[8]:.1f} | share {s_[0]:.3f} ± {s_[1]:.3f} (chi2 {s_[2]:.1f}/{s_[3]}; s=1: {s_[4]:.1f}) | "
          f"e2-MPB5 {out['e2m5'][0]:+.4f} ± {out['e2m5'][1]:.4f} chi2 {out['e2m5'][2]:.0f}/{out['e2m5'][3]} | e4 {out['e4'][0]:.5f} ± {out['e4'][1]:.5f} (NL {out['e4'][2]:.5f}) | "
          f"NLe2-MCe2 {out['nlshort'][0]:+.4f} ± {out['nlshort'][1]:.4f} ({out['nlshort'][2]}) | z=4 chi2 MPB5 {out['chi4'][0]:.0f}, hybrid {out['chi4'][1]:.0f} /{out['chi4'][2]}")
    return out


print("Box geometry and Q_wall for the analysed states with Q_wall < 15 e:")
for key in ALL:
    g = GEO[key]
    if g["Q"] < 15: print(f"  {key}: H {g['H']:.1f}  L {g['L']:.1f}  Q_wall {g['Q']:.2f} e  bulk pairs ~{g['nb']:.0f}")
print()
base = analyse(ALL, S0, "baseline (40 states)")
for thr in (8.0, 10.0, 13.0):
    keep = [k for k in ALL if GEO[k]["Q"] >= thr]
    analyse(keep, S0, f"B1: exclude Q_wall < {thr:.0f} e ({len(ALL) - len(keep)} states out)")
keep = [k for k in ALL if k[2] != "0.6"]
analyse(keep, S0, "B1: exclude all 0.6 M states (8 out)")

# ---------------- W3: odd-z bulk-salt correction ----------------
def gcpsi(sig, c, x):
    sn = sig / 16.0218; kap = math.sqrt(c) / 3.04; p2 = 2 * math.asinh(2 * math.pi * LB * sn / kap)
    return 4 * math.atanh(math.tanh(p2 / 4) * math.exp(-kap * (x - 1.75)))


print("\nW3: odd-z runs: measured cmid shift and implied corrections")
S1 = {}; shifts = []
CS = ("0.03", "0.06", "0.1", "0.3", "0.6")
for key in ALL:
    d, s, c = key; cm = S0[key]["cm"]; xc = float(d) / 2 + 0.375
    dl = 0.5 / GEO[key]["nb"]                                   # expected dln c for odd |z| (+0.5 pair in the bulk)
    dodd = (gcpsi(float(s), cm * math.exp(0.01), xc) - gcpsi(float(s), cm * math.exp(-0.01), xc)) / 0.02   # d psi_GC / dln c
    # d(even/z^2)/dln c and dW0/dln c from neighbouring concentrations at the same (d, sigma)
    i = CS.index(c); j0, j1 = max(i - 1, 0), min(i + 1, len(CS) - 1)
    ka, kb = (d, s, CS[j0]), (d, s, CS[j1]); dlc = math.log(float(CS[j1]) / float(CS[j0]))
    dm5 = (tierB(*kb) - tierB(*ka)) / dlc; dw0 = (NEU[kb]["W0"] - NEU[ka]["W0"]) / dlc
    new = dict(odd={}, even={}, ff=S0[key]["ff"], cm=cm)
    for k, v in S0[key]["odd"].items():
        new["odd"][k] = v - (dodd * dl if k in (1.0, 3.0) else 0.0)
    for k, v in S0[key]["even"].items():
        # even(z) = (a+b)/2 - W0(c_even); at c_odd the measured (a+b)/2 carries z^2 d(even/z^2) + dW0 per dln c
        new["even"][k] = v - ((dm5 + dw0 / k ** 2) * dl if k in (1.0, 3.0) else 0.0)
    S1[key] = new; shifts.append((key, dl, dodd * dl, (dm5 + dw0) * dl, (dm5 + dw0 / 9) * dl))
sh = np.array([x[2] for x in shifts]); se1 = np.array([x[3] for x in shifts]); se3 = np.array([x[4] for x in shifts])
print(f"  expected dln c (odd |z|): {np.mean([x[1] for x in shifts]) * 100:.2f}% mean ({min(x[1] for x in shifts) * 100:.2f}-{max(x[1] for x in shifts) * 100:.2f}%)")
print(f"  implied shift of odd/z at |z| = 1, 3: mean {sh.mean():+.4f}, range {sh.min():+.4f} to {sh.max():+.4f} kT/e")
print(f"  implied shift of even/z^2 at |z| = 1: {se1.mean():+.4f} ({se1.min():+.4f} to {se1.max():+.4f}); at |z| = 3: {se3.mean():+.4f} ({se3.min():+.4f} to {se3.max():+.4f})")
analyse(ALL, S1, "W3: odd-|z| data corrected to the even-|z| bulk c")
# MC check of d phi1 / dln c (anchor means across neighbouring c) against GC at the window centre
rat = []
for key in ALL:
    d, s, c = key; i = CS.index(c); j0, j1 = max(i - 1, 0), min(i + 1, len(CS) - 1)
    ka, kb = (d, s, CS[j0]), (d, s, CS[j1]); dlc = math.log(S0[kb]["cm"] / S0[ka]["cm"])
    mc = (S0[kb]["odd"][0.0].mean() - S0[ka]["odd"][0.0].mean()) / dlc
    xc = float(d) / 2 + 0.375; cm = S0[key]["cm"]
    g = (gcpsi(float(s), cm * math.exp(0.01), xc) - gcpsi(float(s), cm * math.exp(-0.01), xc)) / 0.02
    rat.append((key, mc, g))
print("  dphi1/dln c, MC anchor finite difference vs GC (window centre): median MC/GC = %.2f; MC range %.2f to %.2f, GC range %.2f to %.2f" % (
    np.median([m / g for _, m, g in rat]), min(m for _, m, _ in rat), max(m for _, m, _ in rat), min(g for *_, g in rat), max(g for *_, g in rat)))
for key in (("6.6", "0.1", "0.1"), ("8.4", "0.1", "0.1")):
    m, g = next((m, g) for k, m, g in rat if k == key); print(f"   {key}: MC {m:+.3f}, GC {g:+.3f}")
# measured cmid shift (odd |z| minus even |z|, split runs), pooled over the grid
rel = []
for key in ALL:
    d, s, c = key; byz = {}
    for f in glob.glob(f"r2/*_{s}_{c}_*_{float(d)}_*.npz"):
        pre = f.split("/")[-1].split("_")[0]
        if pre not in ("S2", "sm", "sa", "r5", "lz6", "sg", "sf"): continue
        r = np.load(f); zt = float(r["zt"])
        if zt != 0 and ("split" not in r.files or int(r["split"]) != 1): continue
        if abs(zt) in (0.0, 1.0, 3.0, 4.0): byz.setdefault(abs(zt) in (1.0, 3.0), []).append(float(r["cmid"]))
    if True in byz and False in byz:
        rel.append((np.mean(byz[True]) / np.mean(byz[False]) - 1, math.sqrt(np.var(byz[True], ddof=1) / len(byz[True]) + np.var(byz[False], ddof=1) / len(byz[False])) / np.mean(byz[False])))
r_ = np.array([x[0] for x in rel]); re_ = np.array([x[1] for x in rel]); w = 1 / re_ ** 2
print(f"  measured cmid(odd |z|)/cmid(even |z|) - 1 over {len(rel)} states: weighted mean {np.sum(w * r_) / np.sum(w) * 100:+.2f}% ± {math.sqrt(1 / np.sum(w)) * 100:.2f}%; "
      f"unweighted mean {r_.mean() * 100:+.2f}%")

# ---- W3 variants: MC-derived d phi1/dln c, measured grid-mean dln c; c3 changes ----
def corrected(dlfun, derivfun):
    out = {}
    for key in ALL:
        d, s, c = key; dl = dlfun(key); dodd = derivfun(key)
        i = CS.index(c); j0, j1 = max(i - 1, 0), min(i + 1, len(CS) - 1)
        ka, kb = (d, s, CS[j0]), (d, s, CS[j1]); dlc = math.log(float(CS[j1]) / float(CS[j0]))
        dm5 = (tierB(*kb) - tierB(*ka)) / dlc; dw0 = (NEU[kb]["W0"] - NEU[ka]["W0"]) / dlc
        out[key] = dict(odd={k: v - (dodd * dl if k in (1.0, 3.0) else 0.0) for k, v in S0[key]["odd"].items()},
                        even={k: v - ((dm5 + dw0 / k ** 2) * dl if k in (1.0, 3.0) else 0.0) for k, v in S0[key]["even"].items()},
                        ff=S0[key]["ff"], cm=S0[key]["cm"])
    return out
MCD = {k: m for k, m, g in rat}
GCD = {k: g for k, m, g in rat}
S2v = corrected(lambda k: 0.5 / GEO[k]["nb"], lambda k: MCD[k]); analyse(ALL, S2v, "W3 variant: MC finite-difference dphi1/dlnc")
S3v = corrected(lambda k: 0.0088, lambda k: GCD[k]); analyse(ALL, S3v, "W3 variant: measured grid-mean dln c 0.88%")
S4v = corrected(lambda k: 0.5 / GEO[k]["nb"], lambda k: 0.5 * GCD[k]); analyse(ALL, S4v, "W3 variant: half the GC derivative")
# c3 changes (anchored fit, baseline pooled errors)
pooled0 = {}
for part in ("odd",):
    for d in ("8.4", "6.6"):
        for k in sorted({kk for key in ALL if key[0] == d for kk in S0[key][part]}):
            dev = [S0[key][part][k] - S0[key][part][k].mean() for key in ALL if key[0] == d and k in S0[key][part] and len(S0[key][part][k]) > 1]
            pooled0[(part, d, k)] = np.sqrt(sum(np.sum(x ** 2) for x in dev) / sum(len(x) - 1 for x in dev))
def c3of(S, key):
    d = key[0]; D = S[key]["odd"]; ks = sorted(D)
    b, C, _ = wls(np.array(ks, float) ** 2, np.array([D[k].mean() for k in ks]), np.array([pooled0[("odd", d, k)] / np.sqrt(len(D[k])) for k in ks]))
    return -b[1], math.sqrt(C[1, 1])
dc = np.array([c3of(S1, k)[0] - c3of(S0, k)[0] for k in ALL]); se = np.array([c3of(S0, k)[1] for k in ALL])
print(f"  c3 change from the W3 correction (GC derivative): mean {dc.mean():+.5f}, range {dc.min():+.5f} to {dc.max():+.5f}; in s.e. units mean {np.mean(dc / se):+.2f}, max |.| {np.max(np.abs(dc / se)):.2f}")
for key in (("6.6", "0.1", "0.1"), ("8.4", "0.1", "0.1")):
    print(f"   {key}: c3 {c3of(S0, key)[0]:.4f} -> {c3of(S1, key)[0]:.4f}")
