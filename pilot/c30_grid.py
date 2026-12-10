"""Pre-submission check (2026-12-09): weak-coupling c3^(0) = -(1/6) int rho_q G^3 (inhomogeneous G, one linear solve on the NLPB grid) at all 40
analysed states, on (a) the simulated z = 0 profiles and (b) analytic GC profiles at the nominal concentration, against test-charge
NLPB on the same profiles (tier C fitted c3_NL and c3(z=2..4); PRESCREEN c3(z=3) on GC profiles). Run from pilot/."""
import numpy as np, glob, re, math, sys
import scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0, ".")
lB = 7.14; ds = 3.5; w = 0.75; h = 0.25
src = open("nlpb_mc.py").read(); LAPSRC = "def laplacian():" + src.split("def laplacian():")[1].split("Lap = laplacian()")[0]
t = open("prescreen/PRESCREEN.md").read(); GCP = {}
for blk, d in ((t.split("## d = 8.4")[1].split("## d = 6.6")[0], "8.4"), (t.split("## d = 6.6")[1], "6.6")):
    for line in blk.splitlines():
        m = re.match(r"\| (0\.\d+) \| (.*)", line)
        if m:
            for c, v in zip(("0.03", "0.06", "0.1", "0.3", "0.6", "1.0"), re.findall(r"(0\.\d{4}) /", m.group(2))): GCP[(d, m.group(1), c)] = float(v)
PRE = {(l.split()[1], l.split()[2], l.split()[3]): l.split()[0] for l in open("S3/states.txt") if l.strip()}   # tier C prefixes
rows = []
for c in ("0.03", "0.06", "0.1", "0.3", "0.6"):
    lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
    s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
    NS, NZ = s.size, zz.size; S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
    exec(LAPSRC); Lap = laplacian()
    for d in ("6.6", "8.4"):
        dt = float(d); R = (dt + ds) / 2; xc0 = dt / 2 + w / 2
        dist = np.sqrt(S ** 2 + (Z - xc0) ** 2); out = dist >= R; shell = np.abs(dist - R / 2) < h / 2
        unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel()
        for sg in ("0.025", "0.05", "0.1", "0.15"):
            key = (d, sg, c); pre = PRE[key]
            fs = sorted(glob.glob(f"r2/{pre}_{sg}_{c}_0_{dt}_*.npz")); rs = [np.load(f) for f in fs]
            zs = rs[0]["zs"]; H = float(rs[0]["H"])
            rp = np.mean([r["rho"][0] for r in rs], axis=0); rm = np.mean([r["rho"][1] for r in rs], axis=0)
            RPg = np.interp(zz, zs, rp, left=0.0, right=float(np.mean(rp[np.abs(zs - H / 2) < 8])))
            RMg = np.interp(zz, zs, rm, left=0.0, right=float(np.mean(rm[np.abs(zs - H / 2) < 8])))
            RPg[zz < ds / 2] = 0.0; RMg[zz < ds / 2] = 0.0
            n0 = float(c) * 6.022e-4; kap = 1 / lamD; sn = float(sg) / 16.02; p0 = 2 * np.arcsinh(2 * np.pi * lB * sn / kap)
            psiG = np.where(zz >= ds / 2, 4 * np.arctanh(np.tanh(p0 / 4) * np.exp(-kap * np.clip(zz - ds / 2, 0, None))), 0.0)
            GP = np.where(zz >= ds / 2, n0 * np.exp(-psiG), 0.0); GM = np.where(zz >= ds / 2, n0 * np.exp(psiG), 0.0)
            res = []
            for P, M in ((RPg, RMg), (GP, GM)):
                RP = np.where(out, P[None, :], 0.0).ravel(); RM = np.where(out, M[None, :], 0.0).ravel()
                G = spl.spsolve((Lap - sp.diags(4 * np.pi * lB * (RP + RM))).tocsc(), -4 * np.pi * lB * unit)
                res.append(-float(np.sum((RP - RM) * G ** 3 * vol.ravel())) / 6)
            tc = [float(v) for v in re.search(r"c3_NL\(z=2,3,4\) = ([\d.]+) ([\d.]+) ([\d.]+)", open(f"S3/tierC_{d}_{sg}_{c}.txt").read()).groups()]
            rows.append((key, pre, res[0], res[1], tc, GCP[key]))
            print(f"{d} {sg:5} {c:4} [{pre}] c3^(0) MC-prof {res[0]:.5f}  NLPB z=2,3,4 {tc[0]:.4f} {tc[1]:.4f} {tc[2]:.4f}  ratio c30/NL(z=2) {res[0] / tc[0]:.3f} /NL(z=4) {res[0] / tc[2]:.3f} | "
                  f"GC-prof c3^(0) {res[1]:.5f} NLPB-GC(z=3) {GCP[key]:.4f} ratio {res[1] / GCP[key]:.3f}", flush=True)
r2 = np.array([x[2] / x[4][0] for x in rows]); r4 = np.array([x[2] / x[4][2] for x in rows]); r3 = np.array([x[2] / x[4][1] for x in rows])
rg = np.array([x[3] / x[5] for x in rows])
print(f"\nMC profiles: c3^(0)/NLPB c3(z=2) mean {r2.mean():.3f} range {r2.min():.3f}-{r2.max():.3f}; /c3(z=3) mean {r3.mean():.3f} range {r3.min():.3f}-{r3.max():.3f}; "
      f"/c3(z=4) mean {r4.mean():.3f} range {r4.min():.3f}-{r4.max():.3f}")
print(f"GC profiles: c3^(0)/NLPB c3(z=3) mean {rg.mean():.3f} range {rg.min():.3f}-{rg.max():.3f}")
