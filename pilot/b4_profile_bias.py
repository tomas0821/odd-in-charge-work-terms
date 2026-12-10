"""Pre-submission check (2026-12-09): the z = 0 background profiles rho_s(x) are accumulated every production sweep with the Wang-Landau-biased
neutral cavity present (edlmc5.run_tagged5: hist[sp, bin] += 1 for every salt ion, no reweighting). Estimate the near-wall
salt depletion this causes (pure-exclusion model: a cavity at X removes salt centres from a sphere of radius a = (d + d_s)/2),
compare biased vs physical (unbiased) cavity residence, and propagate it into
  (i) profile-evaluated MPB5 even/z^2 via the local k_D at the window centre, and
  (ii) test-charge NLPB (c3_NL and even/z^2) by re-solving with the depletion undone.
usage (from pilot/): python b4_profile_bias.py <prefix> <d> <sigma> <c> [nlpb=1]"""
import numpy as np, glob, sys, math
import scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0, ".")
lB = 7.14; ds = 3.5; w = 0.75; h = 0.25
pre, dt, sg, c = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]; do_nl = int(sys.argv[5]) if len(sys.argv) > 5 else 1
a = (dt + ds) / 2; xr = dt / 2; xc0 = xr + w / 2
fs = sorted(glob.glob(f"r2/{pre}_{sg}_{c}_0_{dt}_*.npz")); rs = [np.load(f) for f in fs]
H = float(rs[0]["H"]); L = float(rs[0]["L"]); zs = rs[0]["zs"]
rp = np.mean([r["rho"][0] for r in rs], axis=0); rm = np.mean([r["rho"][1] for r in rs], axis=0)
hB = np.sum([r["htag"] for r in rs], axis=0).astype(float)
h0 = np.sum([(lambda q: q / q.sum())(r["htag"] * np.exp(r["B"] - r["B"].max())) for r in rs], axis=0)   # bias removed per seed, each seed normalised
nbt = hB.size; X = (np.arange(nbt) + 0.5) * H / nbt
pB = hB / hB.sum(); p0 = h0 / h0.sum()
near = (X < xr + 3) | (X > H - xr - 3)
print(f"{pre} d={dt} sigma={sg} c={c}: H {H:.1f} L {L:.1f}, {len(fs)} neutral seeds; cavity within 3 A of a contact plane: "
      f"biased {100 * pB[near].sum() / 2:.1f}% per wall, physical {100 * p0[near].sum() / 2:.1f}% per wall")


def depletion(p, x):
    A = np.pi * np.clip(a * a - (x[:, None] - X[None, :]) ** 2, 0, None) / (L * L)
    return A @ p
DB = depletion(pB, zs); D0 = depletion(p0, zs)
DBs = (DB + DB[::-1]) / 2; D0s = (D0 + D0[::-1]) / 2       # both walls (the profile is symmetric in |sigma| for both species swapped)
ic = np.argmin(np.abs(zs - xc0)); imx = np.argmax(DBs[: len(zs) // 2])
print(f"  salt depletion at the window centre x = {xc0:.2f}: biased {100 * DBs[ic]:.2f}%, physical {100 * D0s[ic]:.2f}%, bias-only {100 * (DBs[ic] - D0s[ic]):.2f}%;"
      f" max biased {100 * DBs[imx]:.2f}% at x = {zs[imx]:.2f}; mid-box biased {100 * DBs[len(zs) // 2]:.3f}%")
# net charge removed near the +sigma wall per area by the bias-only part, and a dipole-layer bound on the potential shift
rq = rp - rm; half = zs < H / 2
dq = float(np.sum(((DB - D0) * rq)[half]) * (zs[1] - zs[0]))
print(f"  bias-only excluded net charge near the +sigma wall: {dq:+.2e} e/A^2 ({100 * dq / (float(sg) / 16.0218):+.2f}% of sigma); "
      f"dipole bound |dpsi| <~ 4 pi lB |dq| a = {4 * np.pi * lB * abs(dq) * a:.4f} kT/e")
# (i) MPB5 u2 sensitivity: f = 2/(2 + kD h1), u2 = lB/(2a) (f - f0)
rt = rp[ic] + rm[ic]; kD = math.sqrt(4 * np.pi * lB * rt); h1 = xc0 + a - ds / 2; f = 2 / (2 + kD * h1)
for lab, D in (("vs cavity-free", DBs[ic]), ("bias only", DBs[ic] - D0s[ic])):
    dlnk = 0.5 * D / (1 - D)                                  # undoing the depletion raises k_D
    print(f"  MPB5 even/z^2 change when the depletion is undone ({lab}): {lB / (2 * a) * (-f * (1 - f)) * dlnk:+.5f} kT/e^2 (k_D {kD:.3f}, f {f:.3f})")
if not do_nl:
    sys.exit()
# (ii) NLPB with the original and the depletion-corrected background (same grid/solver as nlpb_mc.py)
lamD = 3.04 / np.sqrt(float(c)); Smax = max(40.0, 4 * lamD); zmin = -Smax; zmax = max(60.0, 6 * lamD)
s = (np.arange(int(Smax / h)) + 0.5) * h; zz = zmin + (np.arange(int((zmax - zmin) / h)) + 0.5) * h
NS, NZ = s.size, zz.size; S, Z = np.meshgrid(s, zz, indexing="ij"); vol = 2 * np.pi * S * h * h
src = open("nlpb_mc.py").read()
exec("def laplacian():" + src.split("def laplacian():")[1].split("Lap = laplacian()")[0])
Lap = laplacian()
n0 = np.mean([float(r["cmid"]) for r in rs]) * 6.022e-4
dist = np.sqrt(S ** 2 + (Z - xc0) ** 2); out = dist >= a; shell = np.abs(dist - a / 2) < h / 2
unit = np.where(shell, 1.0 / np.sum(vol[shell]), 0.0).ravel(); jc = np.argmin(np.abs(zz - xc0))


def grid(rho, corr):
    g = np.interp(zz, zs, rho / (1 - corr), left=0.0, right=float(np.mean(rho[np.abs(zs - H / 2) < 8])))
    g[zz < ds / 2] = 0.0; return g


def centre(lams, rp_, rm_):
    RP = np.where(out, rp_[None, :], 0.0).ravel(); RM = np.where(out, rm_[None, :], 0.0).ravel(); phi = np.zeros(NS * NZ); res = []
    for lam in lams:
        for it in range(60):
            ep, em = np.exp(-phi), np.exp(phi)
            F = Lap @ phi + 4 * np.pi * lB * (lam * unit + RP * (ep - 1) - RM * (em - 1))
            J = Lap - sp.diags(4 * np.pi * lB * (RP * ep + RM * em)); dphi = spl.spsolve(J.tocsc(), -F); phi += dphi
            if np.max(np.abs(dphi)) < 1e-9: break
        res.append(phi.reshape(NS, NZ)[0, jc])
    return np.array(res)


lp = np.arange(0, 4.0001, 0.25); Bk = np.full(NZ, n0)
bulk = {sgn: centre(sgn * lp, Bk, Bk) for sgn in (1, -1)}
res = {}
for lab, corr in (("as used", np.zeros_like(zs)), ("depletion undone (vs cavity-free)", DBs), ("bias-only undone", DBs - D0s)):
    P, M = grid(rp, corr), grid(rm, corr); Wz = {}
    for sgn in (1, -1):
        d = centre(sgn * lp, P, M) - bulk[sgn]; Wz[sgn] = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(sgn * lp))])
    r_ = {}
    for zq in (2, 3, 4):
        k = int(round(zq / 0.25)); r_[zq] = (-(Wz[1][k] - Wz[-1][k]) / 2 / zq ** 3, (Wz[1][k] + Wz[-1][k]) / 2 / zq ** 2)
    res[lab] = r_
    print(f"  NLPB {lab:36s}: c3(z=2,3,4) = " + " ".join(f"{r_[z][0]:.5f}" for z in (2, 3, 4)) + "; even/z^2 = " + " ".join(f"{r_[z][1]:+.5f}" for z in (2, 3, 4)), flush=True)
b = res["as used"]
for lab in ("depletion undone (vs cavity-free)", "bias-only undone"):
    print(f"  change ({lab}): c3 at z=4 {100 * (res[lab][4][0] / b[4][0] - 1):+.2f}%, even/z^2 at z=4 {res[lab][4][1] - b[4][1]:+.5f} kT/e^2")
