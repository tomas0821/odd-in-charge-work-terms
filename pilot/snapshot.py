"""Equilibrated configurations for the model figure (illustration only; no statistics are taken from them).
Same state, box, salt loading (split neutralisation), Ewald set-up and engine (edlmc5.run_tagged5, unchanged) as prod5.py.
The reactant is held in the analysis contact window (x_r, x_r + 0.75 A) of one wall by a frozen bias (0 inside the window,
+200 kT outside); the salt is then equilibrated for npre sweeps and the final configuration is written.
usage (from pilot/, edlmc venv): python snapshot.py [seed=11] [npre=4000]
writes snapshots/snapshot_<wall>.npz for wall = attr (reactant at the -sigma wall, x = H) and rep (at the +sigma wall, x = 0)."""
import os, sys, math, time
import numpy as np
from edlmc5 import kvecs, setup, run_tagged5, sig_n_of, ZS

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11
npre = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
sig, c, zt, dt, ds, lzm, split = 0.1, 0.1, 3, 8.4, 3.5, 6.0, 1     # reference state of Figures 2 and 4
lB = 7.14
lamD = 3.04 / np.sqrt(c)
H = max(60.0, 12 * lamD + 2 * dt)
L = max(30.0, np.sqrt(60 / (c * 6.02214e-4 * H)))
sn = sig_n_of(sig)
cn = c * 6.02214e-4; kap0 = math.sqrt(c) / 3.04
y0 = 2 * math.asinh(2 * math.pi * lB * abs(sn) / kap0)
gex = 4 * cn / kap0 * (math.cosh(y0 / 2) - 1)
npair = int(round(cn * L * L * H + gex * L * L))
zi = abs(zt); nco = zi // 2 if split else 0; nci = zi - nco
species = [(npair - nco, +1, ds), (npair + nci, -1, ds), (1, zt, dt)]
Lz = lzm * H; alpha = 3.1 / (L / 2); rc = L / 2; kcut = 6.2 * alpha
kmax = int(np.ceil(kcut * L / (2 * np.pi))); kzmax = int(np.ceil(kcut * Lz / (2 * np.pi)))
kn, A = kvecs(L, Lz, kmax, kzmax, alpha)
nbt = int(H / 0.25); zb = (np.arange(nbt) + 0.5) * (H / nbt)
dsalt = float(np.clip(0.35 * lamD, 1.2, 6.0)); dms = np.array([dsalt, dsalt, 1.2])
xr = dt / 2
os.makedirs("snapshots", exist_ok=True)


def place_tag(pos, d, tag, x, rng):
    """Put the reactant at height x (random lateral position) and re-insert any salt ion that it overlaps."""
    pos[tag] = [rng.random() * L, rng.random() * L, x]
    for i in range(len(d)):
        if i == tag:
            continue
        while True:
            dx = pos[i, :2] - pos[tag, :2]; dx -= L * np.round(dx / L)
            if dx @ dx + (pos[i, 2] - x) ** 2 >= (0.5 * (d[i] + d[tag])) ** 2:
                break
            p = np.array([rng.random() * L, rng.random() * L, d[i] / 2 + rng.random() * (H - d[i])])
            dd = pos[:, :2] - p[:2]; dd -= L * np.round(dd / L)
            r2 = (dd ** 2).sum(1) + (pos[:, 2] - p[2]) ** 2; r2[i] = np.inf
            if np.all(r2 >= (0.5 * (d + d[i])) ** 2):
                pos[i] = p


for wall in ("attr", "rep"):
    rng = np.random.default_rng(seed)
    pos, q, d, sp = setup(species, H, L, rng)
    assert abs(q.sum()) < 1e-9
    tag = int(np.where(sp == 2)[0][0])
    lo, hi = (xr, xr + 0.75) if wall == "rep" else (H - xr - 0.75, H - xr)
    place_tag(pos, d, tag, 0.5 * (lo + hi), rng)
    B = np.where((zb > lo) & (zb < hi), 0.0, 200.0)
    t0 = time.time()
    out = run_tagged5(pos, q, d, sp, 3, L, H, Lz, lB, sn, alpha, rc, kn, A, kmax, kzmax, npre, 0, 0, dms, 1.2,
                      int(H / 0.25), seed, tag, 80, 0.02, B, np.ones(nbt), nbt, 0.0, 1.0, 8, ZS,
                      np.array([1.0, 2.0, 3.0, 4.0]))
    acc = out[4]
    xt = pos[tag, 2]
    dzt = H / nbt; ok = np.where(B == 0)[0]; elo, ehi = ok.min() * dzt, (ok.max() + 1) * dzt   # allowed bins' edges
    assert elo <= xt <= ehi, (wall, xt, elo, ehi)
    # hard-core check of the final configuration
    dd = pos[:, None, :2] - pos[None, :, :2]; dd -= L * np.round(dd / L)
    r = np.sqrt((dd ** 2).sum(-1) + (pos[:, None, 2] - pos[None, :, 2]) ** 2); np.fill_diagonal(r, np.inf)
    minsep = (r / (0.5 * (d[:, None] + d[None, :]))).min()
    np.savez(f"snapshots/snapshot_{wall}.npz", pos=pos, q=q, d=d, sp=sp, H=H, L=L, sig=sig, c=c, zt=zt, dt=dt, ds=ds,
             seed=seed, npre=npre, window=(elo, ehi), tag=tag)
    print(f"{wall}: H {H:.1f} L {L:.1f} N {len(q)} (cations {int((sp == 0).sum())}, anions {int((sp == 1).sum())}), "
          f"reactant at x = {xt:.2f} (bins {elo:.2f}-{ehi:.2f}), acc {acc:.2f}, min separation/contact {minsep:.3f}, "
          f"{time.time() - t0:.0f} s", flush=True)
