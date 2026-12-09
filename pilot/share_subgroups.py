"""Share of the simulated cubic term captured by test-charge NLPB: sensitivity to the NLPB charge set, single-charge
(model-free) ratios, and subgroups by diameter and surface charge. Deposited 2026-12-08 (round 2) from the round-1 referee
check a3_tierc.py; reads S4_states.pkl (S4_analyse.py) and S3/tier*_*.txt.
usage: python share_subgroups.py > ../deep_plan/share_subgroups_2026-12-08_r2.txt"""
import numpy as np, pickle, re, os
P = os.path.dirname(os.path.abspath(__file__)) + "/"
S, ND = pickle.load(open(P + "S4_states.pkl", "rb"))
CLAIM = sorted([k for k in S if k[2] != "1.0"], key=lambda k: (k[0], float(k[1]), float(k[2])))
pooled = {}
for part in ("odd", "even"):
    for d in ("8.4", "6.6"):
        for k in sorted({kk for key in CLAIM if key[0] == d for kk in S[key][part]}):
            dev = [S[key][part][k] - S[key][part][k].mean() for key in CLAIM if key[0] == d and k in S[key][part] and len(S[key][part][k]) > 1]
            dof = sum(len(x) - 1 for x in dev)
            if dof: pooled[(part, d, k)] = np.sqrt(sum(np.sum(x ** 2) for x in dev) / dof)
def tierC(d, s, c):
    t = open(P + f"S3/tierC_{d}_{s}_{c}.txt").read()
    rows = re.findall(r"z=(\d): odd/z ([-+\d.]+)\s+even/z\^2 ([-+\d.]+)", t)
    return {int(z): (float(o), float(e)) for z, o, e in rows[-3:]}
def tierB(d, s, c):
    f = P + f"S3/tierB_{d}_{s}_{c}.txt"; t = open(f).read()
    m = re.findall(r"^\s*(\d)\s+[+-][\d.]+ \([\d.]+\)\s+[+-][\d.]+ \([\d.]+\)\s+\|\s+([+-][\d.]+)\s+([+-][\d.]+)", t, re.M)
    v = {}
    for lab in ("MPB5 /c", "MPB5 /s", "newF /c", "newF /s", "bulkF/c", "bulkF/s"):
        mm = re.search(re.escape(lab) + r"\s+([+-][\d.]+)\s+([\d.]+)\s+([\d.]+)", t)
        v[lab] = (float(mm.group(1)), float(mm.group(2)), float(mm.group(3)))
    return {int(z): float(ev) for z, od, ev in m}, v
def wls(X, y, e):
    M = np.vstack([np.ones_like(X), X]).T; Wm = np.diag(1 / e ** 2); C = np.linalg.inv(M.T @ Wm @ M); b = C @ M.T @ Wm @ y
    return b, np.sqrt(np.diag(C))
rows = []
lB = 7.14; ds = 3.5
for key in CLAIM:
    d, s, c = key; D = S[key]["odd"]; E = S[key]["even"]; tc = tierC(d, s, c); tbz, tbv = tierB(d, s, c)
    ks = sorted(D); y = np.array([D[k].mean() for k in ks]); e = np.array([pooled[("odd", d, k)] / np.sqrt(len(D[k])) for k in ks])
    b, eb = wls(np.array(ks) ** 2, y, e); c3 = -b[1]; se = eb[1]; phi1 = b[0]
    # tier C: c3 at each z, and variants
    c3z = {z: -tc[z][0] / z ** 2 for z in tc}
    ew = {z: pooled.get(("odd", d, float(z)), pooled[("odd", d, 4.0)]) for z in tc}
    def thr(zz):
        X = np.array([z ** 2 for z in zz], float); yy = np.array([-tc[z][0] for z in zz]); w = np.array([1 / ew[z] ** 2 for z in zz])
        return float(np.sum(w * X * yy) / np.sum(w * X ** 2))
    nl234 = thr([2, 3, 4]); nl34 = thr([3, 4])
    # "MC-like" tier C: synthetic odd/z = phi1 + charging odd/z at MC z-set (z=1 via c3z[2] extrapolation), fit with intercept and MC errors
    syn = []
    for k in ks:
        if k == 0: syn.append(0.0)
        elif int(k) in tc and k == int(k): syn.append(tc[int(k)][0])
        else: syn.append(-c3z[2] * k ** 2)   # z<2 (0.5,1,1.5): use c3(z=2)
    bb, _ = wls(np.array(ks) ** 2, np.array(syn), e); nlmc = -bb[1]
    # model-free deviation at z = 3, 4: MC Delta(z) = odd/z(z) - phi1(fit intercept) vs tier C charging odd/z(z)
    dmc = {z: D[float(z)].mean() - D[0.0].mean() for z in (3, 4) if float(z) in D}
    dse = {z: np.hypot(pooled[("odd", d, float(z))] / np.sqrt(len(D[float(z)])), pooled[("odd", d, 0.0)] / np.sqrt(len(D[0.0]))) for z in dmc}
    # even part per z
    ev = {k: (E[k].mean(), pooled[("even", d, k)] / np.sqrt(len(E[k]))) for k in E}
    # e2 + e4 z^2 fit over all z in E (z>=1 integer and fractional)
    kz = sorted(E); be, ebe = wls(np.array(kz) ** 2, np.array([ev[k][0] for k in kz]), np.array([ev[k][1] for k in kz]))
    mpb5c = lB / (2 * (float(d) + ds) / 2) * (tbv["MPB5 /c"][1] - tbv["MPB5 /c"][2])
    mpb5s = lB / (2 * (float(d) + ds) / 2) * (tbv["MPB5 /s"][1] - tbv["MPB5 /s"][2])
    band = [lB / (float(d) + ds) * (v[1] - v[2]) for v in tbv.values()]
    rows.append(dict(key=key, c3=c3, se=se, nl234=nl234, nl34=nl34, nlmc=nlmc, c3z=c3z, dmc=dmc, dse=dse, tc=tc, ev=ev, e2=be[0], e2se=ebe[0],
                     e4=be[1], e4se=ebe[1], mpb5c=mpb5c, mpb5s=mpb5s, band=(min(band), max(band)), tbz=tbz))
def kfit(x, y, e):
    k = np.sum(x * y / e ** 2) / np.sum(x ** 2 / e ** 2); chi = np.sum(((y - k * x) / e) ** 2); bi = max(1, np.sqrt(chi / (len(x) - 1)))
    sek = np.sqrt(1 / np.sum(x ** 2 / e ** 2)) * bi; return 1 / k, sek / k ** 2, chi
y = np.array([r["c3"] for r in rows]); e = np.array([r["se"] for r in rows])
for lab in ("nl234", "nl34", "nlmc"):
    x = np.array([r[lab] for r in rows]); sh, ssh, chi = kfit(x, y, e); print(f"share via {lab}: {sh:.3f} ± {ssh:.3f}  chi {chi:.1f}/39")
print("tier C c3(z) ratio z4/z2 (mean over states):", np.mean([r["c3z"][4] / r["c3z"][2] for r in rows]).round(3), " range",
      np.min([r["c3z"][4] / r["c3z"][2] for r in rows]).round(3), np.max([r["c3z"][4] / r["c3z"][2] for r in rows]).round(3))
for z in (3, 4):
    x = np.array([-r["tc"][z][0] for r in rows]); yy = np.array([-r["dmc"][z] for r in rows]); ee = np.array([r["dse"][z] for r in rows])
    sh, ssh, chi = kfit(x, yy, ee); print(f"model-free share at z={z} (anchor-referenced Delta): {sh:.3f} ± {ssh:.3f}  chi {chi:.1f}/39")
# per d
for d in ("6.6", "8.4"):
    m = [i for i, r in enumerate(rows) if r["key"][0] == d]; x = np.array([rows[i]["nl234"] for i in m])
    sh, ssh, chi = kfit(x, y[m], e[m]); print(f"share d={d}: {sh:.3f} ± {ssh:.3f} chi {chi:.1f}/{len(m)-1}")
for sg in ("0.025", "0.05", "0.1", "0.15"):
    m = [i for i, r in enumerate(rows) if r["key"][1] == sg]; x = np.array([rows[i]["nl234"] for i in m])
    sh, ssh, chi = kfit(x, y[m], e[m]); print(f"share sigma={sg}: {sh:.3f} ± {ssh:.3f} chi {chi:.1f}/{len(m)-1}")
# fits without the z = 0 anchor (cavity moment): MC c3 from z > 0 only, same NLPB extraction (added 2026-12-08, cross-model review)
un = []
for key in CLAIM:
    d, s, c = key; D = S[key]["odd"]; tc = tierC(d, s, c); ks = [k for k in sorted(D) if k > 0]
    if len(ks) < 3: continue
    yy = np.array([D[k].mean() for k in ks]); ee = np.array([pooled[("odd", d, k)] / np.sqrt(len(D[k])) for k in ks])
    b, eb = wls(np.array(ks) ** 2, yy, ee)
    ew = {z: pooled.get(("odd", d, float(z)), pooled[("odd", d, 4.0)]) for z in tc}
    X = np.array([z ** 2 for z in (2, 3, 4)], float); Y = np.array([-tc[z][0] for z in (2, 3, 4)]); w = np.array([1 / ew[z] ** 2 for z in (2, 3, 4)])
    un.append((-b[1], eb[1], float(np.sum(w * X * Y) / np.sum(w * X ** 2))))
uy = np.array([u[0] for u in un]); ue = np.array([u[1] for u in un]); ux = np.array([u[2] for u in un])
sh, ssh, chi = kfit(ux, uy, ue)
print(f"without the anchor: share {sh:.3f} ± {ssh:.3f}  chi {chi:.1f}/{len(un) - 1}; resolved (>= 3σ) {int(np.sum(uy / ue >= 3))}/{len(un)}")
