"""Graphical abstract for Molecular Physics (separate file, 525 px wide): Fig. 1(c) on its own. Run from pilot/."""
import io, contextlib, math
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("make_figures.py").read().split("# ---------- Fig 1")[0])
key = PILOT[0]; d = key[0]; bo, Co, be, Ce = FIT[key]; phi1 = bo[0]; c3 = -bo[1]; e2, e4 = be
Zs, Ws, Es = [], [], []
for k in sorted(k for k in S[key]["odd"] if k >= 1):
    o = S[key]["odd"][k]; e = S[key]["even"][k]
    so = pooled[("odd", d, k)] / math.sqrt(len(o)); se = pooled[("even", d, k)] / math.sqrt(len(e))
    err = math.sqrt(k ** 4 * se ** 2 + k ** 2 * so ** 2)
    Zs += [k, -k]; Ws += [k * k * e.mean(), k * k * e.mean()]; Es += [err, err]
    Ws[-2] -= k * o.mean() - k * phi1; Ws[-1] += k * o.mean() - k * phi1
zg = np.linspace(-4.3, 4.3, 200)
fig, ax = plt.subplots(figsize=(3.5, 2.1))
ax.plot(zg, e2 * zg ** 2, color="#257de0", ls="--", lw=1.0, label="Gaussian closure (symmetric in z)")
ax.plot(zg, c3 * zg ** 3 + e2 * zg ** 2 + e4 * zg ** 4, color=INK, lw=1.0, label=r"fit: Gaussian $+\,c_3z^3 + e_4z^4$")
Zs, Ws, Es = map(np.array, (Zs, Ws, Es)); fr = Zs != np.round(Zs)
ax.errorbar(Zs[~fr], Ws[~fr], Es[~fr], fmt="o", color=INK, mfc="white", ms=3.5, capsize=0, label=r"MC ($d$ = 6.6 Å, 0.1 C m$^{-2}$, 0.1 M)")
if fr.any(): ax.errorbar(Zs[fr], Ws[fr], Es[fr], fmt="^", color=INK, mfc="white", ms=3.5, capsize=0)
ax.axhline(0, color="#cccccc", lw=0.5)
ax.set_xlabel("ion charge z  (z > 0: attracted by the electrode)", fontsize=6.5)
ax.set_ylabel(r"work $-$ linear term ($k_BT$)", fontsize=6.5); ax.tick_params(labelsize=6)
ax.set_title("Work of an ion at a charged wall is asymmetric in its charge", fontsize=7)
ax.legend(loc="lower center", bbox_to_anchor=(0.55, 0.02), fontsize=5.6, frameon=False)
fig.tight_layout(); fig.savefig("../figures/GraphicalAbstract1.png", dpi=150)
print("written ../figures/GraphicalAbstract1.png")
