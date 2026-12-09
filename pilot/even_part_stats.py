"""Even-part statistics quoted in the manuscript (Section 3.4, Appendix A, Discussion; errors of Table S1 and Fig. 4).
Run from pilot/ with the edlmc venv after S4_analyse.py. Replaces the session-scratch scripts kp8_analysis/a5_hybrid.py and
a2_w0.py. Every error includes the sampling error of the neutral-reactant work W0, which is common to all z at a state
(referee panel round 2, R1); the fit-only numbers are printed alongside for comparison."""
import io, contextlib, re, math
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("S4_frumkin.py").read())
LB, DS = 7.14, 3.5


def tierC(d, s, c):
    rows = re.findall(r"z=(\d): odd/z ([-+\d.]+)\s+even/z\^2 ([-+\d.]+)", open(f"S3/tierC_{d}_{s}_{c}.txt").read())
    return {int(z): (float(o), float(e)) for z, o, e in rows[-3:]}


def tierB(d, s, c):
    t = open(f"S3/tierB_{d}_{s}_{c}.txt").read()
    ev = [float(e) for z, e in re.findall(r"^\s*(\d)\s+[+-][\d.]+ \([\d.]+\)\s+[+-][\d.]+ \([\d.]+\)\s+\|\s+[+-][\d.]+\s+([+-][\d.]+)", t, re.M)]
    F = {m[0]: float(m[1]) for m in re.findall(r"^\s+(MPB5 /[cs])\s+[+-][\d.]+\s+([\d.]+)", t, re.M)}
    R_ = (float(d) + DS) / 2
    return np.mean(ev), np.mean(ev) + LB / (2 * R_) * (F["MPB5 /s"] - F["MPB5 /c"])  # local-kappa and kappa^2-averaged MPB5


def stats(dd, ee, lab):
    w = 1 / ee ** 2; m = np.sum(w * dd) / np.sum(w); se = math.sqrt(1 / np.sum(w))
    return f"{lab}: wmean {m:+.4f} ± {se:.4f}; chi2 about 0 {np.sum((dd / ee) ** 2):.1f}/{len(dd)}; about mean {np.sum(((dd - m) / ee) ** 2):.1f}/{len(dd) - 1}; |pull|>3: {int(np.sum(np.abs(dd / ee) > 3))}"


rows = []
for key in CLAIM:
    d = key[0]; E = S[key]["even"]; bo, Co, be, Ce = FIT[key]; w0se = NEU[key]["W0se"]
    ke = sorted(k for k in E if k >= 1); ee = np.array([pooled[("even", d, k)] / np.sqrt(len(E[k])) for k in ke])
    _, Cf = wlsC(np.array(ke) ** 2, np.array([E[k].mean() for k in ke]), ee)
    m5c, m5s = tierB(*key); tc = tierC(*key); e4tc = (tc[4][1] - tc[2][1]) / 12; e2tc = tc[2][1] - 4 * e4tc
    evz = {k: (E[k].mean(), math.hypot(pooled[("even", d, k)] / math.sqrt(len(E[k])), w0se / k ** 2)) for k in ke}
    rows.append(dict(key=key, e2=be[0], se2=math.sqrt(Ce[0, 0]), se2f=math.sqrt(Cf[0, 0]), e4=be[1], se4=math.sqrt(Ce[1, 1]),
                     m5c=m5c, m5s=m5s, tc=tc, e2tc=e2tc, e4tc=e4tc, evz=evz, w0se=w0se))
e2 = np.array([r["e2"] for r in rows]); se2 = np.array([r["se2"] for r in rows]); se2f = np.array([r["se2f"] for r in rows])
m5c = np.array([r["m5c"] for r in rows]); m5s = np.array([r["m5s"] for r in rows])
print(f"W0 standard error: median {np.median([r['w0se'] for r in rows]):.4f}, range {min(r['w0se'] for r in rows):.4f}-{max(r['w0se'] for r in rows):.4f} kT")
print(f"sigma(e2): fit-only median {np.median(se2f):.4f}; incl W0 median {np.median(se2):.4f}")
print(stats(e2 - m5c, se2f, "e2 - MPB5 (fit-only errors)"))
print(stats(e2 - m5c, se2, "e2 - MPB5 (incl W0)"))
g = [i for i, r in enumerate(rows) if r["key"][0] == "8.4" and r["key"][1] == "0.15"]
for lab, ee in (("fit-only", se2f), ("incl W0", se2)):
    w = 1 / ee[g] ** 2; mg = np.sum(w * (e2 - m5c)[g]) / np.sum(w); sg = math.sqrt(1 / np.sum(w))
    print(f"  sigma 0.15, d 8.4 group ({len(g)} states, {lab}): {mg:+.4f} ± {sg:.4f} ({abs(mg) / sg:.1f} sigma); x16 = {16 * mg:+.2f} kT at z = 4")
print(stats(e2 - m5s, se2, "Appendix A: e2 - kappa^2-averaged MPB5 (incl W0)"))
print(f"  |MPB5/s - MPB5/c|: mean {np.mean(np.abs(m5s - m5c)):.4f}, max {np.max(np.abs(m5s - m5c)):.4f}; signed mean {np.mean(m5s - m5c):+.4f}")
for z in (3.0, 4.0):
    sel = [r for r in rows if z in r["evz"]]
    mc = np.array([r["evz"][z][0] for r in sel]); se = np.array([r["evz"][z][1] for r in sel])
    hyb = np.array([r["m5c"] + (r["tc"][int(z)][1] - r["e2tc"]) for r in sel]); m5 = np.array([r["m5c"] for r in sel])
    print(f"z={z:.0f}: " + stats(mc - m5, se, "MC - MPB5") + " || " + stats(mc - hyb, se, "MC - (MPB5 + NLPB increment)"))
print(stats(np.array([r["e2tc"] for r in rows]) - e2, se2, "NLPB e2 - MC e2 (NLPB shortfall)"))
e4 = np.array([r["e4"] for r in rows]); se4 = np.array([r["se4"] for r in rows]); w = 1 / se4 ** 2
print(f"e4 MC grid wmean {np.sum(w * e4) / np.sum(w):+.5f} ± {math.sqrt(1 / np.sum(w)):.5f}; NLPB e4 mean {np.mean([r['e4tc'] for r in rows]):+.5f}")
for key in (("6.6", "0.1", "0.1"), ("8.4", "0.1", "0.1")):
    r = next(q for q in rows if q["key"] == key); print(key, f"e2 {r['e2']:+.4f} ± {r['se2']:.4f} (fit-only {r['se2f']:.4f}); e4 {r['e4']:+.5f} ± {r['se4']:.5f}")
