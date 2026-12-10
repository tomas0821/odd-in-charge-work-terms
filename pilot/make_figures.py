"""Manuscript figures 2-6 (figures/fig1-5.pdf/.png; Figure 1 is make_snapshot_figure.py). Run from pilot/ with the edlmc venv after S4_analyse.py.
Reuses the S4 extraction, pooled errors and fits by executing S4_frumkin.py (which executes the S4_analyse.py header)."""
import io, contextlib, re, math, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with contextlib.redirect_stdout(io.StringIO()):
    exec(open("S4_frumkin.py").read())

OUT = "../figures"
os.makedirs(OUT, exist_ok=True)
SIGC = {"0.025": "#257de0", "0.05": "#f47230", "0.1": "#00b894", "0.15": "#f2a600"}   # validated categorical slots 1-4
SIGM = {"0.025": "o", "0.05": "s", "0.1": "^", "0.15": "D"}
INK = "#222222"; GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#555555", "ytick.color": "#555555",
                     "text.color": INK, "axes.labelcolor": INK, "lines.linewidth": 1.2, "lines.markersize": 4.5,
                     "legend.frameon": False, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "savefig.dpi": 300})
PILOT = (("6.6", "0.1", "0.1"), ("8.4", "0.1", "0.1"))


def tierC(d, s, c):
    t = open(f"S3/tierC_{d}_{s}_{c}.txt").read()
    rows = re.findall(r"z=(\d): odd/z ([-+\d.]+)\s+even/z\^2 ([-+\d.]+)", t)
    return {int(z): (float(o), float(e)) for z, o, e in rows[-3:]}


def tierB(d, s, c):
    m = re.findall(r"^\s*(\d)\s+[+-][\d.]+ \([\d.]+\)\s+[+-][\d.]+ \([\d.]+\)\s+\|\s+([+-][\d.]+)\s+([+-][\d.]+)", open(f"S3/tierB_{d}_{s}_{c}.txt").read(), re.M)
    return {int(z): float(ev) for z, od, ev in m}


def c3_state(key):
    bo, Co, be, Ce = FIT[key]; return -bo[1], math.sqrt(Co[1, 1])


def c3_nl(key):
    d = key[0]; tc = tierC(*key); zz = [z for z in (2, 3, 4) if z in tc]
    ew = np.array([pooled.get(("odd", d, float(z)), pooled[("odd", d, 4.0)]) for z in zz]); X = np.array([z ** 2 for z in zz], float)
    y = np.array([-tc[z][0] for z in zz]); return float(np.sum(X * y / ew ** 2) / np.sum(X ** 2 / ew ** 2))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight"); plt.close(fig)


def lab(ax, t):
    ax.text(-0.14, 1.04, t, transform=ax.transAxes, va="bottom", ha="left", fontweight="bold", fontsize=9)


from matplotlib.ticker import NullFormatter
def cticks(ax):
    ax.set_xticks([0.03, 0.06, 0.1, 0.3, 0.6]); ax.set_xticklabels(["0.03", "0.06", "0.1", "0.3", "0.6"])
    ax.xaxis.set_minor_formatter(NullFormatter())


# ---------- Fig 1: contact work at one charged wall vs signed reactant charge ----------
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
for j, key in enumerate(PILOT):
    d = key[0]; bo, Co, be, Ce = FIT[key]; phi1 = bo[0]; c3 = -bo[1]; e2, e4 = be
    pr = R[key]["pr"]  # GC averaged over the MC contact-window bins
    zz = sorted(k for k in S[key]["odd"] if k >= 1)
    Zs, Ws, Es = [], [], []
    for k in zz:
        o = S[key]["odd"][k]; e = S[key]["even"][k]
        so = pooled[("odd", d, k)] / math.sqrt(len(o)); se = pooled[("even", d, k)] / math.sqrt(len(e))
        err = math.sqrt(k ** 4 * se ** 2 + k ** 2 * so ** 2)
        Zs += [k, -k]; Ws += [k * k * e.mean() - k * o.mean(), k * k * e.mean() + k * o.mean()]; Es += [err, err]  # +z attracted, -z repelled
    Zs = np.array(Zs); Ws = np.array(Ws); Es = np.array(Es); zg = np.linspace(-4.3, 4.3, 200)
    full = -zg * phi1 + c3 * zg ** 3 * np.sign(zg) ** 0 * 1.0 + e2 * zg ** 2 + e4 * zg ** 4
    full = np.where(zg >= 0, -zg * phi1 + c3 * zg ** 3, -zg * phi1 + c3 * zg ** 3) + e2 * zg ** 2 + e4 * zg ** 4
    gauss = -zg * phi1 + e2 * zg ** 2
    ax = axs[0, j]
    ax.plot(zg, -zg * pr, color=GREY, ls=":", label=r"GC, $z\langle\psi_{GC}\rangle_\mathrm{win}$")
    ax.plot(zg, gauss, color="#257de0", ls="--", label=r"Gaussian ($\phi_1$, $e_2$ only)")
    ax.plot(zg, full, color=INK, lw=1.0, label=r"fit: $-z\phi_1+c_3z^3+e_2z^2+e_4z^4$")
    fr = (Zs % 1) != 0  # fractional charges drawn with their own marker
    ax.errorbar(Zs[~fr], Ws[~fr], Es[~fr], fmt="o", color=INK, mfc="white", ms=4.5, capsize=0, label="MC")
    if fr.any(): ax.errorbar(Zs[fr], Ws[fr], Es[fr], fmt="^", color=INK, mfc="white", ms=4.5, capsize=0, label="MC, z = ±1.5")
    ax.axhline(0, color="#cccccc", lw=0.5); ax.set_ylabel(r"contact work $W-W_0$  ($k_BT$)")
    ax.set_title(f"d = {d} Å, σ = −0.1 C m$^{{-2}}$ wall, c = 0.1 M", fontsize=8)
    lab(ax, "ab"[j])
    if j == 0: ax.legend(loc="lower left", fontsize=6.3)
    ax = axs[1, j]
    ax.errorbar(Zs[~fr], (Ws + Zs * phi1)[~fr], Es[~fr], fmt="o", color=INK, mfc="white", ms=4.5, capsize=0)
    if fr.any(): ax.errorbar(Zs[fr], (Ws + Zs * phi1)[fr], Es[fr], fmt="^", color=INK, mfc="white", ms=4.5, capsize=0)
    ax.plot(zg, gauss + zg * phi1, color="#257de0", ls="--"); ax.plot(zg, full + zg * phi1, color=INK, lw=1.0)
    ax.axhline(0, color="#cccccc", lw=0.5); ax.set_xlabel("signed reactant charge z (z > 0: attracted)")
    ax.set_ylabel(r"$W-W_0+z\phi_1$  ($k_BT$)"); lab(ax, "cd"[j])
fig.tight_layout(); save(fig, "fig1_contact_work")

# ---------- Fig 2: the odd-in-charge term ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
ax = axs[0]
for key, col, mk in ((PILOT[0], "#257de0", "o"), (PILOT[1], "#f47230", "s")):
    d = key[0]; bo, Co, *_ = FIT[key]; phi1 = bo[0]; c3 = -bo[1]; D = S[key]["odd"]
    ks = sorted(D); x = np.array(ks) ** 2
    y = np.array([D[k].mean() - phi1 for k in ks]); e = np.array([pooled[("odd", d, k)] / math.sqrt(len(D[k])) for k in ks])
    fr = np.array([k != int(k) for k in ks]); xo = x + (0.2 if d == "8.4" else 0.0)
    ax.errorbar(xo[~fr], y[~fr], e[~fr], fmt=mk, color=col, ms=4.5, capsize=0, label=f"MC, d = {d} Å")
    if fr.any(): ax.errorbar(xo[fr], y[fr], e[fr], fmt="^", color=col, mfc="white", ms=4.5, capsize=0)
    xg = np.linspace(0, 17, 50); ax.plot(xg, -c3 * xg, color=col, lw=1.0)
    tc = tierC(*key); ax.plot([z ** 2 for z in (2, 3, 4)], [tc[z][0] for z in (2, 3, 4)], ls="--", marker=mk, mfc="white", color=col,
                              lw=0.9, label=f"test-charge NLPB, d = {d} Å")
ax.axhline(0, color=GREY, ls=":", lw=1.0, label="Gaussian closures (GC, MPB5)")
ax.set_xlabel(r"$z^2$"); ax.set_ylabel(r"$\Delta_{odd}=\mathrm{odd}/z-\phi_1$  ($k_BT$ per e)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2)
lab(ax, "a")
ax = axs[1]
for key, col, mk in ((PILOT[0], "#257de0", "o"), (PILOT[1], "#f47230", "s")):
    d, s, c = key; dt = float(d); xr = dt / 2; neup, spec = spec_for(d, s, c); dx = 0.25; xg = np.arange(xr + dx / 2, 30, dx); prof = {}
    for item in spec.split(";"):
        zs_, pres = item.split(":"); zt = float(zs_)
        if zt < 0.5: continue
        P = []
        for p in pres.split(","):
            for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_{zs_}_{dt}_*.npz")):
                r = np.load(f); a_, b_, q, z, W, H = run_stats(r, dt)
                if q < 1: continue
                ok = np.isfinite(W); P.append((np.interp(xg, z[ok], W[ok]), np.interp(H - xg, z[ok], W[ok])))
        if P: prof[zt] = np.nanmean(np.array(P), axis=0)
    zz = np.array(sorted(prof)); odd = np.array([(prof[k][0] - prof[k][1]) / 2 / k for k in zz])
    M = np.vstack([np.ones_like(zz), -zz ** 2]).T; c3x = np.linalg.lstsq(M, odd, rcond=None)[0][1]
    sm = np.convolve(c3x, np.ones(5) / 5, mode="valid")   # 5-bin running mean, no zero padding at the ends
    ax.plot((xg - xr)[2:-2], sm, color=col, label=f"d = {d} Å")
lam = 3.04 / math.sqrt(0.1); ax.axvline(lam, color=GREY, ls=":", lw=0.8); ax.text(lam + 0.3, 0.0005, r"$\lambda_D$", color=GREY, fontsize=7)
ax.axhline(0, color="#cccccc", lw=0.5); ax.set_xlim(0, 22)
ax.set_xlabel(r"distance from contact, $x-x_r$ (Å)"); ax.set_ylabel(r"$c_3(x)$ ($k_BT$ per e$^3$)"); ax.legend(loc="upper right")
lab(ax, "b")
fig.tight_layout(); save(fig, "fig2_odd_term")

# ---------- Fig 3: c3 over the grid, MC vs test-charge NLPB ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
for j, d in enumerate(("6.6", "8.4")):
    ax = axs[j]
    for s in SIGS:
        ks = [k for k in CLAIM if k[0] == d and k[1] == s]; cc = np.array([float(k[2]) for k in ks])
        v = np.array([c3_state(k) for k in ks]); nl = np.array([c3_nl(k) for k in ks])
        fo = {"0.025": 0.95, "0.05": 0.983, "0.1": 1.017, "0.15": 1.05}[s]
        ax.errorbar(cc * fo, v[:, 0], v[:, 1], fmt=SIGM[s], color=SIGC[s], ms=4.5, capsize=0, label=f"σ = {s} C m$^{{-2}}$")
        ax.plot(cc * fo, nl, ls="--", marker=SIGM[s], mfc="white", color=SIGC[s], lw=0.8, ms=3.5)
    ax.set_xscale("log"); cticks(ax); ax.axhline(0, color="#cccccc", lw=0.5); ax.set_xlabel("c (M)"); ax.set_title(f"d = {d} Å", fontsize=8)
    lab(ax, "ab"[j])
axs[0].set_ylabel(r"$c_3$ ($k_BT$ per e$^3$)")
axs[0].legend(loc="upper right", fontsize=6.5, title="MC (filled) / NLPB (open)", title_fontsize=6.5)
fig.tight_layout(); save(fig, "fig3_c3_grid")

# ---------- Fig 4: even part ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
ax = axs[0]
for key, col, mk in ((PILOT[0], "#257de0", "o"), (PILOT[1], "#f47230", "s")):
    d = key[0]; E = S[key]["even"]
    for ks, fm, lb in (([k for k in sorted(E) if k >= 1 and k == int(k)], mk, f"MC, d = {d} Å"), ([k for k in sorted(E) if k >= 1 and k != int(k)], "^", None)):
        if not ks: continue
        ax.errorbar(np.array(ks) ** 2 + (0.2 if d == "8.4" else 0.0), [E[k].mean() for k in ks], [math.hypot(pooled[("even", d, k)] / math.sqrt(len(E[k])), NEU[key]["W0se"] / k ** 2) for k in ks],
                    fmt=fm, color=col, ms=4.5, capsize=0, label=lb, **({"mfc": "white"} if fm == "^" else {}))
    tb = tierB(*key); tc = tierC(*key); m5 = np.mean(list(tb.values()))
    ax.axhline(m5, color=col, ls=":", lw=1.0)
    e4 = (tc[4][1] - tc[2][1]) / 12; e2 = tc[2][1] - 4 * e4
    ax.plot([z ** 2 for z in (2, 3, 4)], [tc[z][1] for z in (2, 3, 4)], ls="--", marker=mk, mfc="white", color=col, lw=0.9, ms=3.5)
    xg = np.linspace(0, 17, 40); ax.plot(xg, m5 + e4 * xg, color=col, lw=1.0)
ax.plot([], [], color=GREY, ls=":", label="profile-evaluated MPB5")
ax.plot([], [], color=GREY, ls="--", marker="o", mfc="white", label="test-charge NLPB")
ax.plot([], [], color=GREY, lw=1.0, label=r"MPB5 + NLPB increment beyond $z^2$")
ax.set_xlabel(r"$z^2$"); ax.set_ylabel(r"even$/z^2$ ($k_BT$ per e$^2$)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2); lab(ax, "a")
ax = axs[1]
lo = 0; hi = 0
for key in CLAIM:
    d, s, c = key; bo, Co, be, Ce = FIT[key]; m5 = np.mean(list(tierB(*key).values()))
    ax.errorbar(m5, be[0], math.sqrt(Ce[0, 0]), fmt="o" if d == "6.6" else "D", color=SIGC[s], mfc=SIGC[s], ms=4, capsize=0)
    lo = min(lo, m5, be[0]); hi = max(hi, m5, be[0])
g = np.linspace(lo - 0.01, hi + 0.01, 10); ax.plot(g, g, color=GREY, lw=0.8)
for s in SIGS: ax.plot([], [], ls="-", lw=3, color=SIGC[s], label=f"σ = {s} C m$^{{-2}}$")
ax.plot([], [], "o", color=GREY, label="d = 6.6 Å"); ax.plot([], [], "D", color=GREY, label="d = 8.4 Å")
ax.set_xlabel(r"MPB5 even$/z^2$ ($k_BT$ per e$^2$)"); ax.set_ylabel(r"MC $z^2$ coefficient $e_2$ ($k_BT$ per e$^2$)"); ax.legend(loc="lower right", fontsize=6.2)
lab(ax, "b")
fig.tight_layout(); save(fig, "fig4_even_part")

# ---------- Fig 5: Frumkin correction error at the attracting electrode ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
for j, d in enumerate(("6.6", "8.4")):
    ax = axs[j]
    for s in SIGS:
        ks = [k for k in CLAIM if k[0] == d and k[1] == s]; cc = np.array([float(k[2]) for k in ks])
        e = np.array([math.hypot(R[k]["row"][4][1], NEU[k]["W0se"]) for k in ks])  # W0 included: GC has no cavity work
        v = np.array([R[k]["full"][4] for k in ks]); v2 = np.array([R[k]["vs2"][4] for k in ks])
        ax.errorbar(cc, v, e, fmt=SIGM[s], color=SIGC[s], ms=4.5, capsize=0, ls="-", lw=0.8, label=f"σ = {s} C m$^{{-2}}$")
        ax.errorbar(cc * 1.04, v2, e, fmt=SIGM[s], color=SIGC[s], mfc="white", ms=4.0, capsize=0, ls=":", lw=0.8)
    ax.axhline(0, color=GREY, lw=0.6); ax.set_xscale("log"); cticks(ax); ax.set_xlabel("c (M)"); ax.set_title(f"d = {d} Å, z = 4", fontsize=8)
    lab(ax, "ab"[j])
axs[0].plot([], [], "o", color=GREY, label=r"GC at reactant centre"); axs[0].plot([], [], "o", color=GREY, mfc="white", ls=":", label=r"GC at salt plane $x_2$")
axs[0].set_ylabel(r"$W_{MC}-W_{GC}$  ($k_BT$)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.3, frameon=False)
fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "fig5_frumkin_gc_error")
print("figures written to", OUT)
