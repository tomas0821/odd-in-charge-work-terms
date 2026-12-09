"""S2 analysis: per state (d, sigma, c), c3 from fit_c3_bootstrap.py (symmetrised, floored errors, seed bootstrap) vs the tier-4
GC pre-screen (prescreen/gc_*.txt). Writes S2_RESULTS.md. usage (from pilot/): python S2_analyse.py [states=all present]"""
import glob, os, re, subprocess, sys
PY = sys.executable
SIGS = ("0.025", "0.05", "0.1", "0.15"); CS = ("0.03", "0.06", "0.1", "0.3", "0.6", "1.0")
OLD = {("8.4", "0.1", "0.1"): ("lz6", "1:sm;2:sm,lz6;3:sm,lz6;4:sm,lz6"),
       ("6.6", "0.1", "0.1"): ("r5,sa", "0.5:sf;1:sm,sa;-1:sf;1.5:sf;2:sm,r5;3:sm,r5;4:sm"),
       ("8.4", "0.025", "0.1"): ("sg", "2:sg;4:sg")}
def nl(d, s, c):
    f = f"prescreen/gc_{d}_{s}_{c.replace('1.0', '1')}.txt"
    m = re.search(r"c3_NL\(z=2,3,4\) = ([\d.]+) ([\d.]+) ([\d.]+)", open(f).read()) if os.path.exists(f) else None
    return float(m.group(2)) if m else float("nan")
def run(d, s, c):
    neu, spec = OLD.get((d, s, c), (None, None))
    zs = sorted({f.split("_")[3] for f in glob.glob(f"r2/S2_{s}_{c}_*_{d}_*.npz")} - {"0"}, key=float)
    if neu is None:
        if not zs or not glob.glob(f"r2/S2_{s}_{c}_0_{d}_*.npz"): return None
        neu, spec = "S2", ";".join(f"{z}:S2" for z in zs)
    else:
        neu = neu + ",S2" if glob.glob(f"r2/S2_{s}_{c}_0_{d}_*.npz") else neu
        extra = [z for z in zs if z not in [i.split(":")[0] for i in spec.split(";")]]
        spec = ";".join([i if not glob.glob(f"r2/S2_{s}_{c}_{i.split(':')[0]}_{d}_*.npz") else i + ",S2" for i in spec.split(";")]
                        + [f"{z}:S2" for z in extra])
    out = subprocess.run([PY, "fit_c3_bootstrap.py", d, neu, spec], capture_output=True, text=True,
                         env=dict(os.environ, SIG=s, CONC=c)).stdout
    g = lambda lab: re.search(lab + r" law: phi1 ([\d.-]+)\s+coef ([\d.-]+)\s+boot95 \[([\d.-]+), ([\d.-]+)\]\s+chi2 ([\d.]+)/(\d+)", out)
    a, b = g(r"with anchor, z2 "), g(r"with anchor, abs")
    n = [int(x) for x in re.findall(r"\|z\|=\s*[\d.]+: n=\s*(\d+)", out)]
    return dict(c3=float(a.group(2)), lo=float(a.group(3)), hi=float(a.group(4)), chi=float(a.group(5)), dof=int(a.group(6)),
                chiabs=float(b.group(5)), nmin=min(n) if n else 0, nl=nl(d, s, c))
rows = []
for d in ("8.4", "6.6"):
    for s in SIGS:
        for c in CS:
            r = run(d, s, c)
            if r: rows.append((d, s, c, r)); print(d, s, c, r, flush=True)
L = ["# S2 results: c3 per state (MC, symmetrised, floored seed errors, 2000-sample seed bootstrap) vs tier-4 NLPB on GC profiles",
     "", "| d | σ | c (M) | c3 MC [95 % CI] | c3/se | χ² z² | χ² \\|z\\| | c3 NL (tier 4) | NL/MC | min seeds |", "|---" * 10 + "|"]
for d, s, c, r in rows:
    se = (r["hi"] - r["lo"]) / 3.92
    L.append(f"| {d} | {s} | {c} | {r['c3']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] | {r['c3']/se:.1f} | {r['chi']:.1f}/{r['dof']} | "
             f"{r['chiabs']:.1f}/{r['dof']} | {r['nl']:.4f} | {r['nl']/r['c3'] if r['c3'] > 0 else float('nan'):.2f} | {r['nmin']} |")
open("S2_RESULTS.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
# ---- global statistics over the core grid (sigma >= 0.05, 0.06-0.3 M), errors inflated by sqrt(chi2/dof) of the z^2 fits ----
import numpy as np
core = [(d, s, c, r) for d, s, c, r in rows if s != "0.025" and c in ("0.06", "0.1", "0.3") and r["dof"] >= 2]
chi2 = sum(r["chi"] for *_, r in core); chia = sum(r["chiabs"] for *_, r in core); dof = sum(r["dof"] for *_, r in core)
infl = max(1.0, np.sqrt(chi2 / dof))
se = np.array([(r["hi"] - r["lo"]) / 3.92 * infl for *_, r in core]); mc = np.array([r["c3"] for *_, r in core])
nlv = np.array([r["nl"] for *_, r in core]); pull = (mc - nlv) / se
w = 1 / (se / mc) ** 2; ratio = nlv / mc; rw = np.sum(w * ratio) / np.sum(w); rse = np.sqrt(1 / np.sum(w)) * np.sqrt(max(1, np.sum(w * (ratio - rw) ** 2) / (len(core) - 1)))
G = ["", f"## Global, core grid ({len(core)} states: σ ≥ 0.05, 0.06–0.3 M, both d)",
     f"- Shape: Σχ² z² law {chi2:.1f}/{dof} vs |z| law {chia:.1f}/{dof} (Δχ² = {chia - chi2:.1f}). Error inflation √(χ²/dof) = {infl:.2f}.",
     f"- c3 > 0 at ≥ 3 inflated s.e. in {int(np.sum(mc / se >= 3))}/{len(core)} states; min {np.min(mc / se):.1f} s.e.",
     f"- Tier 4 vs MC: weighted mean NL/MC = {rw:.3f} ± {rse:.3f}; pulls (MC − NL)/se: mean {pull.mean():+.2f}, χ²(NL = MC) = {np.sum(pull ** 2):.1f}/{len(core)};",
     f"  states with MC > NL at ≥ 3 s.e.: {', '.join(f'{d}/{s}/{c}' for (d, s, c, _), p in zip(core, pull) if p >= 3) or 'none'};",
     f"  states with NL > MC at ≥ 2 s.e.: {', '.join(f'{d}/{s}/{c}' for (d, s, c, _), p in zip(core, pull) if p <= -2) or 'none'}."]
for c_ in ("0.06", "0.1", "0.3"):
    m = [i for i, (d, s, c, _) in enumerate(core) if c == c_]
    if m: G.append(f"  - c = {c_} M: weighted NL/MC = {np.sum(w[m] * ratio[m]) / np.sum(w[m]):.2f} over {len(m)} states")
open("S2_RESULTS.md", "a").write("\n".join(G) + "\n"); print("\n".join(G))
