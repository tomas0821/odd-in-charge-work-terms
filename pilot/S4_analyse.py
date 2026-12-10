"""S4 analysis with the rules fixed in advance in plan §12 (after kill panel 7). Run from pilot/ with the edlmc venv.

Rules applied:
  1. Sampling filter: a run is used only if >= 1 % of its tag samples fall in EACH 0.75 A contact window. Failed runs are replaced by
     new seeds (S4_replace_jobs.txt); 1 M is reported in the SI only.
  2. Errors: pooled seed spread per (d, |z|) over all states of that d (not the per-state percentile bootstrap).
  3. Odd part: symmetrised neutral reference; c3 from odd/z = phi1 - c3 z^2 with the z = 0 anchor (cavity first moment); also
     without the anchor (SI). Shape: free exponent p in odd/z = phi1 - a |z|^p, global chi^2 profile per d.
  4. Tier C (test-charge NLPB on the MC profiles, S3/tierC_*.txt from nlpb_mc.py): c3_NL extracted the same way as MC
     (z^2 fit over z = 2, 3, 4 with the MC errors as weights). Share = 1/k from the fit c3_MC = k c3_NL (Birge-inflated).
  5. Even part: even/z^2 (MC) vs tier C and vs profile-evaluated MPB5 (tier B, S3/tierB_*.txt).
  6. Far field: chi^2 test of the seed-mean W - z psi at max(3 lambda_D, 12 A) and 1.3x that (capped at H/2 - d), both walls.
usage: python S4_analyse.py   -> writes S4_RESULTS.md and S4_states.pkl"""
import numpy as np, glob, sys, os, re, pickle
sys.path.insert(0, ".")
from edlmc3 import unbias
WIN = 0.75
# Sampling filter. Plan §12 wrote "≥ 1 % of samples in each contact window"; an absolute fraction scales as 1/H and fails perfectly
# sampled neutral runs in the 227 A boxes at 0.03 M (uniform = 0.34 %). The box-independent form used by default is the window
# ENRICHMENT, the fraction divided by the uniform-sampler fraction WIN/(H - d), required to be >= 1. S4_FILTER=none|abs1 gives the
# sensitivity variants (abs1 keeps a state's neutral runs if all would fail).
MODE = os.environ.get("S4_FILTER", "enrich1"); SUF = "" if MODE == "enrich1" else "_" + MODE
SIGS = ("0.025", "0.05", "0.1", "0.15"); CS = ("0.03", "0.06", "0.1", "0.3", "0.6", "1.0")
OLD = {("8.4", "0.1", "0.1"): ("lz6", "1:sm;2:sm,lz6;3:sm,lz6;4:sm,lz6"),
       ("6.6", "0.1", "0.1"): ("r5,sa", "0.5:sf;1:sm,sa;-1:sf;1.5:sf;2:sm,r5;3:sm,r5;4:sm"),
       ("8.4", "0.025", "0.1"): ("sg", "2:sg;4:sg")}


def spec_for(d, s, c):
    neu, spec = OLD.get((d, s, c), (None, None))
    zs = sorted({f.split("_")[3] for f in glob.glob(f"r2/S2_{s}_{c}_*_{d}_*.npz")} - {"0"}, key=float)
    if neu is None:
        if not zs or not glob.glob(f"r2/S2_{s}_{c}_0_{d}_*.npz"):
            return None
        return "S2", ";".join(f"{z}:S2" for z in zs)
    neu = neu + ",S2" if glob.glob(f"r2/S2_{s}_{c}_0_{d}_*.npz") else neu
    have = [i.split(":")[0] for i in spec.split(";")]
    spec = ";".join([i + ",S2" if glob.glob(f"r2/S2_{s}_{c}_{i.split(':')[0]}_{d}_*.npz") else i for i in spec.split(";")]
                    + [f"{z}:S2" for z in zs if z not in have])
    return neu, spec


def run_stats(r, dt):
    H = float(r["H"]); xr = dt / 2; z, W = unbias(r["htag"], r["B"], dt, H)
    h = r["htag"].astype(float); n = h.size; zc = (np.arange(n) + 0.5) * H / n
    oa = h[(zc > xr) & (zc < xr + WIN)].sum() / h.sum(); ob = h[(zc < H - xr) & (zc > H - xr - WIN)].sum() / h.sum()
    a = np.nanmean(W[(z > xr) & (z < xr + WIN)]); b = np.nanmean(W[(z < H - xr) & (z > H - xr - WIN)])
    frac = min(oa, ob)
    q = {"enrich1": frac / (WIN / (H - dt)), "abs1": frac / 0.01, "none": 1.0}[MODE]
    return a, b, q, z, W, H


def anchor(r, dt):
    H = float(r["H"]); xr = dt / 2; pm = r["pm"]; n = pm[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = pm[:, 1] / n
    nbt = n.size; zc = (np.arange(nbt) + 0.5) * H / nbt; idx = np.where((zc > xr) & (zc < xr + WIN))[0]
    return np.nanmean((m[idx] - m[nbt - 1 - idx]) / 2)


def ffres(z, W, H, zt, zs, psi, cm, dt):
    xr = dt / 2; out = []; x1 = min(max(3 * 3.04 / np.sqrt(cm), 12.0), H / 2 - dt - xr)
    for x in (x1, min(1.3 * x1, H / 2 - dt - xr)):
        for xx in (xr + x, H - xr - x):
            m = np.abs(z - xx) < 1.5; out.append(np.nanmean(W[m]) - zt * np.interp(xx, zs, psi))
    return np.array(out)


# ---------------- extraction ----------------
if os.path.exists(f"S4_states{SUF}.pkl") and "--reuse" in sys.argv:
    S, NDROP = pickle.load(open(f"S4_states{SUF}.pkl", "rb"))
else:
    S = {}; NDROP = []
    for d in ("8.4", "6.6"):
        dt = float(d)
        for s in SIGS:
            for c in CS:
                sp = spec_for(d, s, c)
                if sp is None:
                    continue
                neup, spec = sp; SC = f"{s}_{c}"
                neu = [(f, np.load(f)) for p in neup.split(",") for f in sorted(glob.glob(f"r2/{p}_{SC}_0_{dt}_*.npz"))]
                NS = []; ND = []
                for f, r in neu:
                    a, b, occ, *_ = run_stats(r, dt)
                    (NS if occ >= 1 else ND).append((a, b, anchor(r, dt), r, f))
                if not NS: NS = ND; ND = []
                NDROP += [x[4] for x in ND]
                W0 = np.mean([x[:2] for x in NS]); A0 = np.array([x[2] for x in NS])
                psi = np.mean([x[3]["psi"] for x in NS], axis=0); zs = NS[0][3]["zs"]; cm = float(np.mean([float(x[3]["cmid"]) for x in NS]))
                odd = {0.0: A0}; even = {}; ff = {}
                for item in spec.split(";"):
                    zs_, pres = item.split(":"); zt = float(zs_); k = abs(zt)
                    for p in pres.split(","):
                        for f in sorted(glob.glob(f"r2/{p}_{SC}_{zs_}_{dt}_*.npz")):
                            r = np.load(f); a, b, occ, z, W, H = run_stats(r, dt)
                            if occ < 1: NDROP.append(f); continue
                            odd.setdefault(k, []).append(((a - W0) - (b - W0)) / 2 / zt)
                            even.setdefault(k, []).append(((a - W0) + (b - W0)) / 2 / zt ** 2)
                            ff.setdefault(k, []).append(ffres(z, W, H, zt, zs, psi, float(r["cmid"]), dt))
                S[(d, s, c)] = dict(odd={k: np.array(v) for k, v in odd.items()}, even={k: np.array(v) for k, v in even.items()},
                                    ff={k: np.array(v) for k, v in ff.items()}, cm=cm)
                print(d, s, c, {k: len(v) for k, v in S[(d, s, c)]["odd"].items()}, flush=True)
    pickle.dump((S, NDROP), open(f"S4_states{SUF}.pkl", "wb"))

# ---------------- pooled errors ----------------
CLAIM = [k for k in S if k[2] != "1.0"]
pooled = {}
for part in ("odd", "even"):
    for d in ("8.4", "6.6"):
        for k in sorted({kk for key in CLAIM if key[0] == d for kk in S[key][part]}):
            dev = [S[key][part][k] - S[key][part][k].mean() for key in CLAIM if key[0] == d and k in S[key][part] and len(S[key][part][k]) > 1]
            dof = sum(len(x) - 1 for x in dev)
            if dof: pooled[(part, d, k)] = np.sqrt(sum(np.sum(x ** 2) for x in dev) / dof)


def wls(X, y, e):
    M = np.vstack([np.ones_like(X), X]).T; Wm = np.diag(1 / e ** 2); C = np.linalg.inv(M.T @ Wm @ M); b = C @ M.T @ Wm @ y
    return b, np.sqrt(np.diag(C)), float(np.sum(((y - M @ b) / e) ** 2))


def state_fit(key, law=2.0, use0=True):
    d = key[0]; D = S[key]["odd"]; ks = [k for k in sorted(D) if (use0 or k > 0)]
    y = np.array([D[k].mean() for k in ks]); e = np.array([pooled[("odd", d, k)] / np.sqrt(len(D[k])) for k in ks])
    b, eb, chi = wls(np.array([k ** law for k in ks]), y, e)
    return -b[1], eb[1], chi, len(ks) - 2


# ---------------- tier C and tier B ----------------
def tierC(d, s, c):
    f = f"S3/tierC_{d}_{s}_{c}.txt"
    if not os.path.exists(f): return None
    t = open(f).read(); rows = re.findall(r"z=(\d): odd/z ([-+\d.]+)\s+even/z\^2 ([-+\d.]+)", t)
    if not rows: return None
    return {int(z): (float(o), float(e)) for z, o, e in rows[-3:]}


def tierB(d, s, c):
    f = f"S3/tierB_{d}_{s}_{c}.txt"
    if not os.path.exists(f): return None
    m = re.findall(r"^\s*(\d)\s+[+-][\d.]+ \([\d.]+\)\s+[+-][\d.]+ \([\d.]+\)\s+\|\s+([+-][\d.]+)\s+([+-][\d.]+)", open(f).read(), re.M)
    return {int(z): float(ev) for z, od, ev in m} if m else None


L = [f"# S4 results (plan §12 rules; sampling filter mode: {MODE})", ""]
L.append(f"Sampling filter ({MODE}) dropped {len(NDROP)} runs:")
L += [""] + [f"- {os.path.basename(f)}" for f in NDROP] + [""]
L.append("| d | σ | c (M) | n(z=0,…) | c3 MC ± se | c3/se | c3 no-anchor ± se | c3 tier C (matched) | even/z² MC | tier C | MPB5 (tier B) | far-field χ²/dof |")
L.append("|---" * 12 + "|")
R = []
for key in sorted(S, key=lambda k: (k[0], float(k[1]), float(k[2]))):
    d, s, c = key; D = S[key]["odd"]; E = S[key]["even"]
    c3, se, chi, dof = state_fit(key); c3n, sen, chin, dofn = state_fit(key, use0=False) if len([k for k in D if k > 0]) >= 2 else (np.nan,) * 4
    tc = tierC(d, s, c); tb = tierB(d, s, c)
    # matched tier-C extraction: odd/z deviation -c3 z^2 at z = 2,3,4 weighted by the MC errors at those z
    if tc:
        zz = [z for z in (2, 3, 4) if z in tc]; ew = np.array([pooled.get(("odd", d, float(z)), pooled[("odd", d, 4.0)]) for z in zz])
        X = np.array([z ** 2 for z in zz], float); y = np.array([-tc[z][0] for z in zz])
        c3nl = float(np.sum(X * y / ew ** 2) / np.sum(X ** 2 / ew ** 2)); evnl = np.mean([tc[z][1] for z in zz])
    else:
        c3nl = evnl = np.nan
    # even part compared at matched z (2, 3, 4 where tier C exists), inverse-variance weights with pooled errors
    ks = [k for k in E if (k in (2.0, 3.0, 4.0) and tc and int(k) in tc)] or [k for k in E if k >= 1]
    wk = [len(E[k]) / pooled[("even", d, k)] ** 2 for k in ks]
    ev = np.average([E[k].mean() for k in ks], weights=wk) if ks else np.nan
    eve = np.sqrt(1 / sum(wk)) if ks else np.nan
    if tc and ks and all(int(k) in tc for k in ks):
        evnl = float(np.average([tc[int(k)][1] for k in ks], weights=wk))
    evb = np.mean(list(tb.values())) if tb else np.nan
    F = S[key]["ff"]; fchi = fdof = 0
    for k, A in F.items():
        if len(A) > 1:
            m = np.nanmean(A, axis=0); sd = np.nanstd(A, axis=0, ddof=1) / np.sqrt(len(A)); ok = sd > 0
            fchi += float(np.sum((m[ok] / sd[ok]) ** 2)); fdof += int(ok.sum())
    n = ", ".join(str(len(D[k])) for k in sorted(D))
    R.append(dict(key=key, c3=c3, se=se, chi=chi, dof=dof, c3n=c3n, sen=sen, nl=c3nl, ev=ev, eve=eve, evnl=evnl, evb=evb, fchi=fchi, fdof=fdof))
    L.append(f"| {d} | {s} | {c} | {n} | {c3:.4f} ± {se:.4f} | {c3 / se:.1f} | {c3n:.4f} ± {sen:.4f} | {c3nl:.4f} | {ev:+.4f} ± {eve:.4f} | "
             f"{evnl:+.4f} | {evb:+.4f} | {fchi:.0f}/{fdof} |")

# ---------------- global claims ----------------
C = [r for r in R if r["key"][2] != "1.0"]
G = ["", "## Global (0.03–0.6 M; 1 M in the SI only)"]
nres = sum(r["c3"] / r["se"] >= 3 for r in C); G.append(f"- c3 resolved (≥ 3σ, pooled errors): {nres}/{len(C)} states.")
for d in ("8.4", "6.6", None):
    keys = [r["key"] for r in C if d is None or r["key"][0] == d]
    ps = np.linspace(1.0, 3.0, 201); prof = [sum(state_fit(k, law=p)[2] for k in keys) for p in ps]; i = int(np.argmin(prof))
    inside = ps[np.array(prof) <= prof[i] + 3.84]; dof = sum(state_fit(k)[3] for k in keys) - 1
    profn = [sum(state_fit(k, law=p, use0=False)[2] for k in keys if len([q for q in S[k]["odd"] if q > 0]) >= 3) for p in ps]; j = int(np.argmin(profn))
    insn = ps[np.array(profn) <= profn[j] + 3.84]
    G.append(f"- Free exponent ({'all' if d is None else 'd = ' + d}): p = {ps[i]:.2f} (95% {inside.min():.2f}–{inside.max():.2f}), χ²min {prof[i]:.1f}/{dof}; "
             f"χ²(p=2) {prof[100]:.1f}, χ²(p=1) {prof[0]:.1f}; without anchor p = {ps[j]:.2f} (95% {insn.min():.2f}–{insn.max():.2f}).")
T = [r for r in C if np.isfinite(r["nl"])]
if T:
    x = np.array([r["nl"] for r in T]); y = np.array([r["c3"] for r in T]); e = np.array([r["se"] for r in T])
    k = np.sum(x * y / e ** 2) / np.sum(x ** 2 / e ** 2); chi = float(np.sum(((y - k * x) / e) ** 2)); birge = max(1, np.sqrt(chi / (len(T) - 1)))
    sek = np.sqrt(1 / np.sum(x ** 2 / e ** 2)) * birge
    G.append(f"- Tier C share (fit c3_MC = k·c3_NL over {len(T)} states): NL/MC = 1/k = {1 / k:.3f} ± {sek / k ** 2:.3f}; "
             f"χ² about the fit {chi:.1f}/{len(T) - 1} (Birge {birge:.2f}); χ²(NL = MC) {float(np.sum(((y - x) / e) ** 2)):.1f}/{len(T)}.")
    for cc in ("0.03", "0.06", "0.1", "0.3", "0.6"):
        m = [i for i, r in enumerate(T) if r["key"][2] == cc]
        if m:
            kk = np.sum(x[m] * y[m] / e[m] ** 2) / np.sum(x[m] ** 2 / e[m] ** 2); sk = np.sqrt(1 / np.sum(x[m] ** 2 / e[m] ** 2))
            G.append(f"  - c = {cc} M: NL/MC = {1 / kk:.2f} ± {sk / kk ** 2:.2f} ({len(m)} states)")
EV = [r for r in C if np.isfinite(r["evnl"]) and np.isfinite(r["ev"])]
if EV:
    dd = np.array([r["ev"] - r["evnl"] for r in EV]); de = np.array([r["eve"] for r in EV]); nb = int(np.sum(dd < 0)); ns = int(np.sum(dd / de <= -3))
    G.append(f"- Even part, MC − tier C (negative = MC binds more): MC binds more in {nb}/{len(EV)} states, at ≥ 3σ in {ns}; "
             f"weighted mean {np.sum(dd / de ** 2) / np.sum(1 / de ** 2):+.4f} ± {np.sqrt(1 / np.sum(1 / de ** 2)):.4f} kT per z².")
    sel = [r for r in EV if float(r["key"][1]) >= 0.1 and float(r["key"][2]) <= 0.1]
    if sel: G.append(f"  - σ ≥ 0.1, c ≤ 0.1 M: MC − tier C = {np.mean([r['ev'] - r['evnl'] for r in sel]):+.4f} kT per z² "
                     f"(range {min(r['ev'] - r['evnl'] for r in sel):+.4f} to {max(r['ev'] - r['evnl'] for r in sel):+.4f}; {len(sel)} states)")
EB = [r for r in C if np.isfinite(r["evb"]) and np.isfinite(r["ev"])]
if EB:
    db = np.array([r["ev"] - r["evb"] for r in EB]); dbe = np.array([r["eve"] for r in EB])
    G.append(f"- Even part, MC − MPB5 (profile-evaluated; positive = MPB5 over-binds): {int(np.sum(db > 0))}/{len(EB)} states positive; "
             f"weighted mean {np.sum(db / dbe ** 2) / np.sum(1 / dbe ** 2):+.4f} kT per z²; relative |MC − MPB5|/|MC| median "
             f"{np.median(np.abs(db) / np.abs([r['ev'] for r in EB])):.2f}.")
fc = sum(r["fchi"] for r in C); fd = sum(r["fdof"] for r in C); G.append(f"- Far-field χ² test (seed-mean W − zψ): {fc:.0f}/{fd} over all states.")
for key, zo, zr in ((("6.6", "0.1", "0.1"), 3, 2), (("8.4", "0.1", "0.1"), -4, -3)):
    r = next(q for q in R if q["key"] == key); fac = lambda c3: np.exp(0.5 * c3 * abs(zo ** 3 + zr ** 3))
    G.append(f"- Kinetics {zo:+d}/{zr:+d} at d {key[0]}, σ 0.1, 0.1 M: factor exp[½ c3 |z_O³ + z_R³|] = {fac(r['c3']):.2f} "
             f"(± {fac(r['c3'] + r['se']) - fac(r['c3']):.2f}).")
open(f"S4_RESULTS{SUF}.md", "w").write("\n".join(L + G) + "\n"); print("\n".join(L + G))
