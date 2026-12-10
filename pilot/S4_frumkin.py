"""S4 Frumkin numbers on the S2 grid (plan §12 'still to do'; KP6 #8, KP8 C). Run from pilot/ after S4_analyse.py (uses S4_states.pkl).

Conventions (stated in the paper):
  * Attracting electrode, magnitudes (charge symmetry: cation at the negative wall == anion at the positive wall).
  * Charge-dependent work W(z) - W0 at the reactant contact window (x_r = d/2, 0.75 A wide), W0 = neutral cavity, both relative to the
    mid-box bulk. From the S4 odd/even parts: W_attr(z) - W0 = z^2 even(z) - z odd(z).
  * GC (the Frumkin correction in practice): W_GC = z <psi_GC>_win, GC diffuse layer measured from the salt closest-approach plane
    x2 = d_s/2 = 1.75 A, at the MC mid-box salt concentration; phi2 = psi_GC(x2). <.>_win = mean over the SAME 0.25 A bins as the MC
    contact work (bin centres in (x_r, x_r + 0.75)); referee panel 2026-12-08 major 2 (was psi_GC(x_r), the window edge).
  * Decomposition: W - z <psi_GC>_win = W0 [neutral cavity] - z (phi1 - |<psi_GC>_win|) [mean potential at the cavity] + c3 z^3 [odd, cubic] + z^2 e(z) [even];
    surface-concentration factors include W0 (referee panel round 2). GC at the salt plane (z phi2) is reported for comparison.
  * z_eff, two routes, alpha = 0.5:
      (i) cubic contribution in Fawcett's convention z_app = alpha + [L(sigma) - L(0)]/phi2:  delta|z| = -[(1-a) c3 zO^3 + a c3 zR^3]/|phi2|;
      (ii) Frumkin-Petrii slope at fixed sigma: z_FP = -d ln j / d phi2_GC over c = 0.03-0.6 M, ln j = -s a psi_MC(x2) - L,
           L = (1-a) W(zO) + a W(zR) (with W0), s = +1 for a cation couple (zR = zO - 1), -1 for an anion couple (zR = zO + 1).
           GC world in the same convention (phi2 at x2, work terms over the contact window) gives z_FP slightly below zO
           (reported per sigma as the reference column).
  * Couples: 3+/2+ at d = 6.6 (Co/Ru(NH3)6 size), 3-/4- at d = 8.4 (Fe(CN)6 size). z values not simulated (z = 2 off the 0.1 M grid)
    come from the per-state fits odd/z = phi1 - c3 z^2 (anchored) and even/z^2 = e2 + e4 z^2; measured z = 3, 4 are also given model-free.
  * Reaction zone (pilot states): rate integrated over distance with kappa_el ~ exp[-a (x - x_r)], a = 1/A, vs contact.
writes S4_FRUMKIN.md"""
import numpy as np, glob, os, sys, pickle, math
sys.path.insert(0, ".")
src = open("S4_analyse.py").read().split("# ---------------- extraction")[0]
exec(src)  # identical spec_for, run_stats (filter), anchor, unbias, WIN, MODE
S, NDROP = pickle.load(open(f"S4_states{SUF}.pkl", "rb"))
CLAIM = sorted([k for k in S if k[2] != "1.0"], key=lambda k: (k[0], float(k[1]), float(k[2])))
lB = 7.14; AL = 0.5; X2 = 1.75

pooled = {}
for part in ("odd", "even"):
    for d in ("8.4", "6.6"):
        for k in sorted({kk for key in CLAIM if key[0] == d for kk in S[key][part]}):
            dev = [S[key][part][k] - S[key][part][k].mean() for key in CLAIM if key[0] == d and k in S[key][part] and len(S[key][part][k]) > 1]
            dof = sum(len(x) - 1 for x in dev)
            if dof: pooled[(part, d, k)] = np.sqrt(sum(np.sum(x ** 2) for x in dev) / dof)


def wlsC(X, y, e):
    M = np.vstack([np.ones_like(X), X]).T; Wm = np.diag(1 / e ** 2); C = np.linalg.inv(M.T @ Wm @ M); return C @ M.T @ Wm @ y, C


def gc(sig, c, x):
    sn = sig / 1.602176634e-19 * 1e-20; kap = math.sqrt(c) / 3.04
    p2 = 2 * math.asinh(2 * math.pi * lB * sn / kap)
    return p2, 4 * math.atanh(math.tanh(p2 / 4) * math.exp(-kap * (x - X2)))


def gcw(sig, c, xs):
    """GC phi2 and the GC potential magnitude averaged over the MC contact-window bin centres xs"""
    return gc(sig, c, xs[0])[0], float(np.mean([gc(sig, c, x)[1] for x in xs]))


# neutral reference per state: W0, its s.e., psi_MC at x2 and x_r (attracting magnitude, symmetrised)
NEU = {}; XW = {}
for key in CLAIM:
    d, s, c = key; dt = float(d); neup, spec = spec_for(d, s, c)
    rows = []
    for p in neup.split(","):
        for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_0_{dt}_*.npz")):
            r = np.load(f); a, b, q, *_ = run_stats(r, dt)
            rows.append((q >= 1, (a + b) / 2, r["zs"], r["psi"], float(r["H"])))
    ok = [x for x in rows if x[0]] or rows
    w0 = np.array([x[1] for x in ok])
    r0 = np.load(sorted(glob.glob(f"r2/{neup.split(',')[0]}_{s}_{c}_0_{dt}_*.npz"))[0]); nb = r0["htag"].size; H0 = float(r0["H"])
    zc = (np.arange(nb) + 0.5) * H0 / nb; XW[key] = zc[(zc > dt / 2) & (zc < dt / 2 + WIN)]
    def att(x, X):  # attracting-wall magnitude (negative), symmetrised: (psi(H-x) - psi(x))/2
        zs, psi, H = x[2], x[3], x[4]; return (np.interp(H - X, zs, psi) - np.interp(X, zs, psi)) / 2
    NEU[key] = dict(W0=w0.mean(), W0se=w0.std(ddof=1) / np.sqrt(len(w0)), psi2=np.mean([att(x, X2) for x in ok]),
                    psir=np.mean([np.mean([att(x, X) for X in XW[key]]) for x in ok]))

# per-state fits
FIT = {}
for key in CLAIM:
    d = key[0]; D = S[key]["odd"]; E = S[key]["even"]
    ko = sorted(D); bo, Co = wlsC(np.array(ko) ** 2, np.array([D[k].mean() for k in ko]), np.array([pooled[("odd", d, k)] / np.sqrt(len(D[k])) for k in ko]))
    ke = sorted(k for k in E if k >= 1)
    ee = np.array([pooled[("even", d, k)] / np.sqrt(len(E[k])) for k in ke])
    be, Ce = wlsC(np.array(ke) ** 2, np.array([E[k].mean() for k in ke]), ee)
    # W0 is shared by every z at a state (even/z^2 shifts by -dW0/z^2): add its covariance (referee panel round 2, R1)
    M_ = np.vstack([np.ones(len(ke)), np.array(ke) ** 2]).T; Wm_ = np.diag(1 / ee ** 2)
    sens = np.linalg.inv(M_.T @ Wm_ @ M_) @ M_.T @ Wm_ @ (-1 / np.array(ke) ** 2)
    Ce = Ce + np.outer(sens, sens) * NEU[key]["W0se"] ** 2
    FIT[key] = (bo, Co, be, Ce)


def wdiff(key, z):
    """fit-based W_attr(z) - W0 and its s.e."""
    bo, Co, be, Ce = FIT[key]
    go = np.array([-z, -z ** 3]); ge = np.array([z ** 2, z ** 4])
    return go @ bo + ge @ be, math.sqrt(go @ Co @ go + ge @ Ce @ ge)


def wdiff_mf(key, z):
    """model-free W_attr(z) - W0 at a simulated |z|"""
    d = key[0]; o = S[key]["odd"][float(z)]; e = S[key]["even"][float(z)]
    so = pooled[("odd", d, float(z))] / math.sqrt(len(o)); se = pooled[("even", d, float(z))] / math.sqrt(len(e))
    return z * z * e.mean() - z * o.mean(), math.sqrt(z ** 4 * se ** 2 + z ** 2 * so ** 2)


L = ["# S4 Frumkin numbers on the S2 grid (attracting electrode; conventions in S4_frumkin.py docstring)", "",
     f"Sampling filter: {MODE}. GC from the salt closest-approach plane x2 = {X2} A at the MC mid-box concentration; alpha = {AL}.", "",
     "## 1. GC under-binding and its decomposition (z = 3 and 4, model-free)", "",
     "| d | σ | c | c_mid | φ2_GC | ⟨ψ_GC⟩win | ⟨ψ_MC⟩win | φ1 | W−W0 (3) | GC (3) | Δ(3) | W−W0 (4) | GC (4) | Δ(4) | Δ(4): mean-pot | cubic | even | cubic/abs(even) | W0 | Δ(4) incl W0 | Δ(4) vs zφ2, incl W0 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
R = {}
for key in CLAIM:
    d, s, c = key; dt = float(d); cm = S[key]["cm"]; p2, pr = gcw(float(s), cm, XW[key]); pre = gc(float(s), cm, dt / 2)[1]
    bo, Co, be, Ce = FIT[key]; phi1 = bo[0]; c3 = -bo[1]
    row = {}
    for z in (3, 4):
        w, we = wdiff_mf(key, z); g = -z * pr; row[z] = (w, we, g, w - g)
    z = 4; mp = -z * (phi1 - pr); cub = c3 * z ** 3; ev = z ** 2 * (be[0] + be[1] * z ** 2)
    w0 = NEU[key]["W0"]  # neutral-cavity work: part of the reactant's surface concentration, absent from GC
    full = {z: row[z][3] + w0 for z in (3, 4)}; vs2 = {z: row[z][0] + w0 - (-z * p2) for z in (3, 4)}  # vs2: GC at the salt plane
    R[key] = dict(row=row, p2=p2, pr=pr, pre=pre, phi1=phi1, c3=c3, mp=mp, cub=cub, ev=ev, cm=cm, w0=w0, full=full, vs2=vs2,
                  vs2x={z: row[z][0] - (-z * p2) for z in (3, 4)}, c3se=math.sqrt(Co[1, 1]), resid=row[4][3] - (mp + cub + ev))
    rat = f"{cub / abs(ev):.2f}" if ev < 0 else "(even > 0)"
    L.append(f"| {d} | {s} | {c} | {cm:.3f} | −{p2:.2f} | −{pr:.2f} | {NEU[key]['psir']:+.2f} | {phi1:.3f} | "
             f"{row[3][0]:+.2f} ± {row[3][1]:.2f} | {row[3][2]:+.2f} | {row[3][3]:+.2f} | {row[4][0]:+.2f} ± {row[4][1]:.2f} | {row[4][2]:+.2f} | "
             f"{row[4][3]:+.2f} | {mp:+.2f} | {cub:+.2f} | {ev:+.2f} | {rat} | {w0:+.2f} | {full[4]:+.2f} | {vs2[4]:+.2f} |")

G = ["", "## Global", ""]
for d in ("6.6", "8.4"):
    for z in (3, 4):
        ks = [k for k in CLAIM if k[0] == d]
        D = np.array([R[k]["row"][z][3] for k in ks]); hi = [R[k]["row"][z][3] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1]
        G.append(f"- d = {d}, z = {z}: MC − GC from {D.min():+.2f} to {D.max():+.2f} kT over 20 states (median {np.median(D):+.2f}); "
                 f"σ ≥ 0.1, c ≤ 0.1 M: {min(hi):+.2f} to {max(hi):+.2f} (surface concentration ×{math.exp(-max(hi)):.1f}–{math.exp(-min(hi)):.1f} above GC); "
                 f"GC under-binds (Δ < 0 at ≥ 2σ) in {sum(1 for k in ks if R[k]['row'][z][3] < -2 * R[k]['row'][z][1])}/20.")
        Ff = np.array([R[k]["full"][z] for k in ks]); hf = [R[k]["full"][z] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1]
        V2 = np.array([R[k]["vs2"][z] for k in ks]); V2x = np.array([R[k]["vs2x"][z] for k in ks])
        h2 = [R[k]["vs2"][z] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1]; h2x = [R[k]["vs2x"][z] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1]
        G.append(f"  - incl. W0 (surface concentration): grid {Ff.min():+.2f} to {Ff.max():+.2f}; σ ≥ 0.1, c ≤ 0.1 M: {min(hf):+.2f} to {max(hf):+.2f} "
                 f"(×{math.exp(-max(hf)):.1f}–{math.exp(-min(hf)):.1f}); W0 there {min(R[k]['w0'] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1):+.2f} to "
                 f"{max(R[k]['w0'] for k in ks if float(k[1]) >= 0.1 and float(k[2]) <= 0.1):+.2f}.")
        G.append(f"  - GC at the salt plane (zφ2): MC − GC incl. W0 grid {V2.min():+.2f} to {V2.max():+.2f} (GC over-binds in {int(np.sum(V2 > 0))}/20); "
                 f"σ ≥ 0.1, c ≤ 0.1 M {min(h2):+.2f} to {max(h2):+.2f}; excl. W0 grid {V2x.min():+.2f} to {V2x.max():+.2f}, strong {min(h2x):+.2f} to {max(h2x):+.2f}.")
for d in ("6.6", "8.4"):
    ks = [k for k in CLAIM if k[0] == d]
    mp = np.array([R[k]["mp"] for k in ks]); cu = np.array([R[k]["cub"] for k in ks]); ev = np.array([R[k]["ev"] for k in ks])
    neg = [k for k in ks if R[k]["ev"] < 0]
    rats = np.array([R[k]["cub"] / abs(R[k]["ev"]) for k in neg])
    G.append(f"- d = {d}, z = 4 decomposition (median over 20 states): W0 {np.median([R[k]['w0'] for k in ks]):+.2f}, mean-potential {np.median(mp):+.2f}, cubic {np.median(cu):+.2f}, even {np.median(ev):+.2f} kT. "
             f"Even part negative (binding) in {len(neg)}/20 states; there the cubic term cancels {np.median(rats):.0%} of it (range {rats.min():.0%}–{rats.max():.0%}).")

# z_eff (i): cubic contribution, Fawcett convention
G += ["", "## 2. Effective charge", "", "### (i) Cubic contribution in Fawcett's convention (relative reduction of |z_eff| vs nominal |z_O|)", ""]
CP = {"6.6": (3, 2, +1, "3+/2+"), "8.4": (3, 4, -1, "3−/4−")}
for d in ("6.6", "8.4"):
    zo, zr, sgn, lab = CP[d]; out = []
    for key in [k for k in CLAIM if k[0] == d]:
        c3 = R[key]["c3"]; p2 = R[key]["p2"]; out.append((key, ((1 - AL) * c3 * zo ** 3 + AL * c3 * zr ** 3) / p2 / zo))
    v = np.array([x[1] for x in out]); hi = [x[1] for x in out if float(x[0][1]) >= 0.1]
    G.append(f"- d = {d} ({lab}): cubic term lowers |z_eff| by {np.median(v):.1%} (median; range {v.min():.1%}–{v.max():.1%}); σ ≥ 0.1: {min(hi):.1%}–{max(hi):.1%}.")
G.append("- Fawcett (CMP 2005) reports z_eff about 30 % below nominal for Co(NH3)6 3+ on Hg; the primitive-model cubic term is a partial contribution.")

# z_eff (ii): Frumkin-Petrii slope at fixed sigma
G += ["", "### (ii) Frumkin–Petrii slope at fixed σ (c = 0.03–0.6 M), z_FP = −d ln j / d φ2_GC (GC world: see reference column)", "",
      "ln j is curved in φ2 over 0.03–0.6 M, so slopes are given separately for 0.03–0.1 M (lo) and 0.1–0.6 M (hi), unscaled errors; "
      "χ²/3 of a linear fit over all five concentrations and the quadratic coefficient (in units of its error) are shown for the full MC curve.", "",
      "| d | couple | σ | z_FP lo (MC) | GC world lo | MC − GC lo | z_FP hi (MC) | GC world hi | MC − GC hi | lin χ²/3 (all c) | quad/se | no W0 (lo) | no cubic (lo) | mean field zψ_MC (lo) |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
FP = {}
for d in ("6.6", "8.4"):
    zo, zr, sgn, lab = CP[d]
    for s in SIGS:
        ks = [k for k in CLAIM if k[0] == d and k[1] == s]
        if len(ks) < 3: continue
        X = []; Y = {"full": [], "now0": [], "nocub": [], "mf": [], "gc": []}; E = []
        for k in ks:
            n = NEU[k]; p2 = R[k]["p2"]; X.append(-p2)
            wo, eo = wdiff(k, zo); wr, er = wdiff(k, zr); c3 = R[k]["c3"]
            Lw = (1 - AL) * wo + AL * wr
            Y["full"].append(-sgn * AL * n["psi2"] - (Lw + n["W0"]))
            Y["now0"].append(-sgn * AL * n["psi2"] - Lw)
            Y["nocub"].append(-sgn * AL * n["psi2"] - (Lw - (1 - AL) * c3 * zo ** 3 - AL * c3 * zr ** 3 + n["W0"]))
            Y["mf"].append(-sgn * AL * n["psi2"] - ((1 - AL) * zo + AL * zr) * n["psir"])
            Y["gc"].append(-sgn * AL * (-p2) - ((1 - AL) * zo + AL * zr) * (-R[k]["pr"]))
            E.append(math.hypot((1 - AL) * eo + AL * er, n["W0se"]))  # O and R from the same fit: errors add linearly (conservative)
        X = np.array(X); E = np.array(E); CC = [k[2] for k in ks]; res = {}
        for rng, cs in (("lo", ("0.03", "0.06", "0.1")), ("hi", ("0.1", "0.3", "0.6")), ("all", tuple(CC))):
            ii = [i for i, c_ in enumerate(CC) if c_ in cs]
            for lab2, y in Y.items():
                yy = np.array(y)[ii]; b, C = wlsC(X[ii], yy, E[ii]); chi = float(np.sum(((yy - b[0] - b[1] * X[ii]) / E[ii]) ** 2))
                res[(rng, lab2)] = (-b[1], math.sqrt(C[1, 1]), chi)
        Mq = np.vstack([np.ones_like(X), X, X ** 2]).T; Wq = np.diag(1 / E ** 2); Cq = np.linalg.inv(Mq.T @ Wq @ Mq); bq = Cq @ Mq.T @ Wq @ np.array(Y["full"])
        res["quad"] = bq[2] / math.sqrt(Cq[2, 2])
        FP[(d, s)] = res
        lo, hi = (lambda q: res[("lo", q)]), (lambda q: res[("hi", q)])
        G.append(f"| {d} | {lab} | {s} | {lo('full')[0]:.2f} ± {lo('full')[1]:.2f} | {lo('gc')[0]:.2f} | {lo('full')[0] - lo('gc')[0]:+.2f} | "
                 f"{hi('full')[0]:.2f} ± {hi('full')[1]:.2f} | {hi('gc')[0]:.2f} | {hi('full')[0] - hi('gc')[0]:+.2f} | {res[('all', 'full')][2] / 3:.1f} | "
                 f"{res['quad']:+.1f} | {lo('now0')[0]:.2f} | {lo('nocub')[0]:.2f} | {lo('mf')[0]:.2f} |")

# contact kinetic factor at the pilot states: eq. (F) with the fitted (anchored) c3 is THE estimator; model-free check; the
# equivalent z-independent shift of the reaction-plane potential, delta = c3 [(1-a) zO^3 + a zR^3] / [(1-a) zO + a zR]
G += ["", "## 2b. Contact kinetic factor (pilot states): eq. (F) with the fitted c3; model-free check; equivalent potential shift", ""]
KIN = {}
for key, (zo, zr) in ((("6.6", "0.1", "0.1"), (3, 2)), (("8.4", "0.1", "0.1"), (3, 4))):
    r_ = R[key]; c3, c3se, phi1 = r_["c3"], r_["c3se"], r_["phi1"]; mom = (1 - AL) * zo ** 3 + AL * zr ** 3; lin = (1 - AL) * zo + AL * zr
    F = math.exp(c3 * mom); Fse = F * mom * c3se; dlt = c3 * mom / lin
    D = S[key]["odd"]; mf = []
    for ref, lab3 in ((phi1, "fit intercept"), (D[0.0].mean() if 0.0 in D else phi1, "cavity anchor")):
        ex = 0.0
        for zz_, w_ in ((zo, 1 - AL), (zr, AL)):
            if float(zz_) in D: ex += w_ * (-zz_) * (D[float(zz_)].mean() - ref)
            else: ex = float("nan")
        mf.append((lab3, math.exp(ex)))
    m4 = (1 - AL) * zo ** 4 + AL * zr ** 4; e4s = FIT[key][2][1]
    e4g = float(np.average([FIT[k][2][1] for k in CLAIM], weights=[1 / FIT[k][3][1, 1] for k in CLAIM]))
    Q = math.exp(e4s * m4); Qg = math.exp(e4g * m4)
    KIN[key] = dict(F=F, Fse=Fse, delta=dlt, frac=dlt / phi1, mf=mf, mom=mom, lin=lin, Q=Q, Qg=Qg)
    G.append(f"- {key[0]}/{key[1]}/{key[2]}, couple {zo}/{zr}: F = exp(c3 Σ) = ×{F:.2f} ± {Fse:.2f} (c3 = {c3:.4f} ± {c3se:.4f}, Σ = {mom:g}); "
             f"model-free " + ", ".join(f"{l}: ×{v:.2f}" for l, v in mf) + f"; equivalent shift δ = {mom / lin:g} c3 = {dlt:.3f} kT/e "
             f"({dlt / phi1:.1%} of φ1 = {phi1:.3f}). Attracting rate ×1/F, repelling ×F, relative to the same work without the cubic term. "
             f"Quartic even term (absent from Gaussian closures; lowers the rate at both electrodes): ×{Q:.2f} with this state's e4 = {e4s:.5f}, "
             f"×{Qg:.2f} with the grid-mean e4 = {e4g:.5f}; total departure from a Gaussian closure: attracting ×1/{F * Qg:.2f}, repelling ×{F / Qg:.2f} (grid-mean e4).")
for zo, zr, lab3 in ((2, 1, "2+/1+"), (3, 2, "3+/2+"), (3, 4, "3−/4− (Ox/Red)"), (4, 3, "4+/3+")):
    G.append(f"- shift coefficient for {lab3}: δ/c3 = {((1 - AL) * zo ** 3 + AL * zr ** 3) / ((1 - AL) * zo + AL * zr):.2f}")

# reaction zone at the pilot states: does the cubic kinetic factor survive integration over distance?
# Per distance x from each wall, odd/z(x; z) = (W_rep - W_attr)/(2z) is fitted over the simulated z >= 0.5 as phi1(x) - c3(x) z^2.
# Counterfactual without the cubic term: W_nc,attr = W_attr - c3(x) z^3, W_nc,rep = W_rep + c3(x) z^3. Factor per electrode
# F = k_nc / k_MC = exp(L_MC - L_nc) with L = -ln \int exp[-(1-a) W_O - a W_R] exp[-(x - x_r)/1 A] dx. At contact F = exp[a-weighted c3 z^3].
G += ["", "## 3. Reaction zone (pilot states): cubic kinetic factor with the rate integrated over distance", "",
      "Weight exp[−(x − x_r)/λ_el], λ_el = 1 Å (and 0.5, 2 Å), integrated from contact to 25 Å. F = k(no cubic)/k(MC); F > 1 = the cubic",
      "term slows the reaction (attracting electrode), F < 1 = it speeds it (repelling).", ""]
for key, (zo, zr) in ((("6.6", "0.1", "0.1"), (3, 2)), (("8.4", "0.1", "0.1"), (3, 4))):
    d, s, c = key; dt = float(d); xr = dt / 2; neup, spec = spec_for(d, s, c); dx = 0.25; xg = np.arange(xr + dx / 2, 25, dx)
    prof = {}
    for item in spec.split(";"):
        zs_, pres = item.split(":"); zt = float(zs_)
        if zt < 0.5: continue
        P = []
        for p in pres.split(","):
            for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_{zs_}_{dt}_*.npz")):
                r = np.load(f); a_, b_, q, z, W, H = run_stats(r, dt)
                if q < 1: continue
                ok = np.isfinite(W)
                P.append((np.interp(xg, z[ok], W[ok]), np.interp(H - xg, z[ok], W[ok])))  # (repelling wall at 0, attracting at H)
        if P: prof[zt] = np.nanmean(np.array(P), axis=0)
    zz = np.array(sorted(prof)); odd = np.array([(prof[k][0] - prof[k][1]) / 2 / k for k in zz])  # shape (nz, nx)
    M = np.vstack([np.ones_like(zz), -zz ** 2]).T; coef = np.linalg.lstsq(M, odd, rcond=None)[0]; c3x = coef[1]
    near = xg < xr + WIN
    c3x_raw = np.mean(c3x[near]); c3x = c3x * R[key]["c3"] / c3x_raw  # one estimator: profile shape, contact value = fitted c3
    G.append(f"- {d}/{s}/{c}, couple {zo}/{zr} (z fitted: {', '.join(f'{k:g}' for k in zz)}): unweighted c3(x) contact {c3x_raw:.4f}, rescaled to "
             f"the fitted c3 = {R[key]['c3']:.4f}; rescaled c3(x) contact {np.mean(c3x[near]):.4f}, "
             f"1–2 Å out {np.mean(c3x[(xg > xr + 1) & (xg < xr + 2)]):.4f}, 3–4 Å out {np.mean(c3x[(xg > xr + 3) & (xg < xr + 4)]):.4f}")
    for lam in (1.0, 0.5, 2.0):
        wt = np.exp(-(xg - xr) / lam); out = []
        for wall, sg in ((1, +1), (0, -1)):  # attracting: MC contains +c3 z^3; repelling: -c3 z^3
            Lmc = (1 - AL) * prof[float(zo)][wall] + AL * prof[float(zr)][wall]
            Lnc = Lmc - sg * c3x * ((1 - AL) * zo ** 3 + AL * zr ** 3)
            Fi = math.exp(-math.log(np.sum(np.exp(-Lmc) * wt) * dx) + math.log(np.sum(np.exp(-Lnc) * wt) * dx))
            Fc = math.exp(np.mean(Lmc[near]) - np.mean(Lnc[near]))
            out.append((Fi, Fc))
        G.append(f"  λ_el = {lam:g} Å: attracting F = ×{out[0][0]:.2f} (contact ×{out[0][1]:.2f}); repelling F = ×{out[1][0]:.2f} "
                 f"(contact ×{out[1][1]:.2f}); integration changes ln F by {math.log(out[0][0]) / math.log(out[0][1]) - 1:+.0%} (attracting), "
                 f"{math.log(out[1][0]) / math.log(out[1][1]) - 1:+.0%} (repelling)")

open(f"S4_FRUMKIN{SUF}.md", "w").write("\n".join(L + G) + "\n"); print("\n".join(L + G))
