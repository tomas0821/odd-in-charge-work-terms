"""v5 production run (edlmc5: salt pre-equilibration with frozen bias, shallow-side initial bias, wall-weighted WL target,
per-species salt step, cavity statistics in the full and slab-fluctuation-free gauges). Based on prod4:
v4 production run (edlmc4: + cavity-potential statistics; salt loaded with the Gouy-Chapman surface excess so the
mid-box concentration is near the target; the measured mid-box c is saved as cmid).
 one tagged trace reactant (valence zt, diameter dt) in a 1:1 primitive-model double layer.
usage: prod5.py seed sigma[C/m2] c[M] zt dt nprod nwl npre [ds=3.5] [out_prefix=p5] [Lmult=1] [gwall=10] [shallow=0.4] [Lz/H=3] [split=0]
Box: H = max(60, 12*lambda_D + 2*dt), L from >= npair_min salt pairs (>= 30 A). Counter-charge of the reactant is added
as extra salt ions of the opposite sign. Writes <prefix>_<sigma>_<c>_<zt>_<dt>_<seed>.npz."""
import sys, time
import numpy as np
import math
from edlmc5 import kvecs, setup, run_tagged5, unbias, profiles, sig_n_of, ZS

seed = int(sys.argv[1]); sig = float(sys.argv[2]); c = float(sys.argv[3])
zt = float(sys.argv[4]); zt = int(zt) if zt.is_integer() else zt   # fractional tag allowed (KP5 #1)
dt = float(sys.argv[5]); nsw = int(sys.argv[6]); nwl = int(sys.argv[7]); npre = int(sys.argv[8])
ds = float(sys.argv[9]) if len(sys.argv) > 9 else 3.5
prefix = sys.argv[10] if len(sys.argv) > 10 else "p5"
gwall = float(sys.argv[12]) if len(sys.argv) > 12 else 10.0
shallow = float(sys.argv[13]) if len(sys.argv) > 13 else 0.4
lzm = float(sys.argv[14]) if len(sys.argv) > 14 else 3.0   # Lz = lzm * H (slab-artefact scan)
lB = 7.14
lamD = 3.04 / np.sqrt(c)
H = max(60.0, 12 * lamD + 2 * dt)
npair_min = 60
L = max(30.0, np.sqrt(npair_min / (c * 6.02214e-4 * H))) * (float(sys.argv[11]) if len(sys.argv) > 11 else 1.0)
sn = sig_n_of(sig)
cn = c * 6.02214e-4; kap0 = math.sqrt(c) / 3.04
y0 = 2 * math.asinh(2 * math.pi * lB * abs(sn) / kap0)
gex = 4 * cn / kap0 * (math.cosh(y0 / 2) - 1)          # GC net salt adsorption per wall area (counter excess - co deficit)
npair = int(round(cn * L * L * H + gex * L * L))
# salt mode (argv[15]): 0 = add |zt| counter-ions (v5 default); 1 = 'split': add ceil(|zt|/2) counter-ions and remove
# floor(|zt|/2) co-ions, so the bulk salt is not raised by the tag's atmosphere (KP4 condition 1, 2026-12-08)
split = int(sys.argv[15]) if len(sys.argv) > 15 else 0
# fractional tag: the integer part is neutralised as above, the remainder frac by ONE extra counter-ion of charge frac
za = abs(zt); zi = int(math.floor(za)); frac = za - zi
nco = zi // 2 if split else 0; nci = zi - nco + (1 if frac > 0 else 0)
if zt > 0:
    species = [(npair - nco, +1, ds), (npair + nci, -1, ds), (1, zt, dt)]
elif zt < 0:
    species = [(npair + nci, +1, ds), (npair - nco, -1, ds), (1, zt, dt)]
else:
    species = [(npair, +1, ds), (npair, -1, ds), (1, 0, dt)]
rng = np.random.default_rng(seed)
pos, q, d, sp = setup(species, H, L, rng)
if frac > 0:   # the last counter-ion carries the fractional remainder (same species index, so profiles count it as one ion)
    jc = int(np.where(sp == (1 if zt > 0 else 0))[0][-1]); q[jc] = -np.sign(zt) * frac
assert abs(q.sum()) < 1e-9, f'box not neutral: {q.sum()}'
tag = int(np.where(sp == 2)[0][0])
Lz = lzm * H; alpha = 3.1 / (L / 2); rc = L / 2; kcut = 6.2 * alpha
kmax = int(np.ceil(kcut * L / (2 * np.pi))); kzmax = int(np.ceil(kcut * Lz / (2 * np.pi)))
kn, A = kvecs(L, Lz, kmax, kzmax, alpha)
nbins = int(H / 0.25); nbt = int(H / 0.25)
# initial bias = minus the mean-field (Gouy-Chapman, both walls) work of the tag; WL then only refines it
import math
kap = np.sqrt(c) / 3.04; x2 = ds / 2
def phigc(x):
    p2 = 2 * math.asinh(2 * math.pi * lB * sn / kap)
    return 4 * np.arctanh(np.tanh(p2 / 4) * np.exp(-kap * np.clip(x - x2, 0, None)))
zb = (np.arange(nbt) + 0.5) * (H / nbt)
Wgc = zt * (phigc(zb) - phigc(H - zb))
B = -Wgc - shallow * np.abs(Wgc)          # shallow side everywhere: bins start over-visited, which WL corrects fast
near = (zb < dt / 2 + 3.0) | (zb > H - dt / 2 - 3.0)
ginv = np.where(near, 1.0 / gwall, 1.0)    # WL target: gwall x more visits within 3 A of each tag contact plane
dsalt = float(np.clip(0.35 * lamD, 1.2, 6.0))
dms = np.array([dsalt, dsalt, 1.2])
t0 = time.time()
Rx = (dt + ds) / 2
rsh = np.array([Rx + 0.5, Rx + 1.0, Rx + 2.0, 2 * lB])   # last = Bjerrum distance z lB / 2 for z = 4
(hist, ns, htag, B, acc, tacc, pm, pe, phref, pl, ple, locref, pmz, nbc) = run_tagged5(
    pos, q, d, sp, 3, L, H, Lz, lB, sn, alpha, rc, kn, A, kmax, kzmax, npre, nwl, nsw, dms, 1.2, nbins, seed, tag, 80, 0.02,
    B, ginv, nbt, 0.01, max(nwl / 10, 1), 8, ZS, rsh)
z, W = unbias(htag, B, dt, H)
zs, rho, _ = profiles(hist, ns, [(0, 1, 0), (0, -1, 0), (0, 0, 0)], L, H, lB, sn)
# mean potential including the tag's unbiased density (the z=0 runs give the reactant-free reference psi_0)
pt = np.where(np.isnan(W), 0.0, np.exp(-np.nan_to_num(W, nan=50.0)))
pt = pt / (pt.sum() * (H / nbt)) / (L * L)
rq = rho[0] - rho[1] + zt * pt
dzz = H / nbins
Ez = 4 * np.pi * lB * (sn + np.cumsum(rq) * dzz - 0.5 * rq * dzz)
psi = -np.cumsum(Ez) * dzz + 0.5 * Ez * dzz
psi -= psi[np.abs(zs - H / 2) < 8].mean()
mm = np.abs(zs - H / 2) < 10
cmid = 0.5 * (rho[0][mm].mean() + rho[1][mm].mean()) / 6.02214e-4
out = f"{prefix}_{sig}_{c}_{zt}_{dt}_{seed}.npz"
np.savez(out, z=z, W=W, htag=htag, B=B, zs=zs, rho=rho, psi=psi, H=H, L=L, npair=npair, sig=sig, c=c, zt=zt, dt=dt,
         ds=ds, nsw=nsw, nwl=nwl, npre=npre, acc=acc, tacc=tacc, nk=len(A), cmid=cmid, pm=pm, pe=pe, phref=phref, ZS=ZS,
         pl=pl, ple=ple, locref=locref, pmz=pmz, nbc=nbc, rsh=rsh, ginv=ginv, dsalt=dsalt, shallow=shallow, lzm=lzm, split=split)
print(out, f"cmid={cmid:.3f} H={H:.0f} L={L:.0f} N={len(q)} nk={len(A)} dsalt={dsalt:.1f} acc={acc:.2f} tacc={tacc:.2f} {time.time()-t0:.0f}s", flush=True)
