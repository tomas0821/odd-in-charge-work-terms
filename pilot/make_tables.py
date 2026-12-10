"""Manuscript Table 1 and SI Tables S1-S3 (LaTeX) from the same analysis state as the figures. Run from pilot/."""
import io, contextlib, math, glob, re
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("make_figures.py").read().split("# ---------- Fig 1")[0])

M = "../manuscript"
# ---- Table 1: box parameters per concentration (from the S2 run logs) ----
rows = {}
for f in glob.glob("r2/S2_*.log"):
    t = open(f).read(); m = re.search(r"_([0-9.]+)_([0-9.]+)_([-0-9.]+)_([0-9.]+)_\d+\.npz cmid=([0-9.]+) H=(\d+) L=(\d+) N=(\d+)", t)
    if not m: continue
    s, c, zt, d, cm, H, L, N = m.groups(); r = rows.setdefault(c, {"H": set(), "L": set(), "N": []})
    r["H"].add(int(H)); r["L"].add(int(L)); r["N"].append(int(N))
T = [r"\begin{table}[t]", r"\centering", r"\caption{Simulation boxes. $H$: wall separation (both diameters); $L$: lateral side; $N$: number of ions"
     r" (range over $\sigma$ and $z$).}", r"\label{tab:params}", r"\begin{tabular}{ccccc}", r"\toprule",
     r"$c$ (M) & $\lambda_\mathrm{D}$ (\AA) & $H$ (\AA) & $L$ (\AA) & $N$ \\", r"\midrule"]
for c in sorted(rows, key=float):
    r = rows[c]; rg = lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)}--{max(v)}"
    T.append(f"{c} & {3.04 / math.sqrt(float(c)):.1f} & {rg(r['H'])} & {rg(r['L'])} & {rg(r['N'])} \\\\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{M}/table1_params.tex", "w").write("\n".join(T) + "\n")

# ---- S1: per-state coefficients (40 claim states + 1 M) ----
def fit_any(key):
    if key in FIT: return FIT[key]  # 0.03-0.6 M: even-part errors include W0's sampling error
    d = key[0]; D = S[key]["odd"]; E = S[key]["even"]
    ko = sorted(D); eo = np.array([pooled.get(("odd", d, k), pooled[("odd", d, 4.0)]) / math.sqrt(len(D[k])) for k in ko])
    bo, Co = wlsC(np.array(ko) ** 2, np.array([D[k].mean() for k in ko]), eo)
    ke = sorted(k for k in E if k >= 1)
    if len(ke) >= 2:
        ee = np.array([pooled.get(("even", d, k), pooled[("even", d, 4.0)]) / math.sqrt(len(E[k])) for k in ke])
        be, Ce = wlsC(np.array(ke) ** 2, np.array([E[k].mean() for k in ke]), ee)
    else:
        be = np.array([np.nan, np.nan]); Ce = np.full((2, 2), np.nan)
    return bo, Co, be, Ce
S1 = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{cccccccccc}", r"\caption{Per-state results. $d$ in \AA, $\sigma$ in C\,m$^{-2}$, $c$ and $c_\mathrm{mid}$ (measured"
      r" bulk concentration) in M. $n$: seeds used at $|z| = 0, 1, 3, 4$ after the sampling filter. $c_3$ (MC): weighted fit of"
      r" $\mathrm{odd}/z = \phi_1 - c_3z^2$ including the $z = 0$ cavity moment, pooled standard error ($\kT$ per $e^3$); NL: test-charge"
      r" NLPB. $e_2$, $e_4$: fit of $\mathrm{even}/z^2 = e_2 + e_4 z^2$ ($\kT$ per $e^2$, per $e^4$); their errors include the sampling error of $W_0$, which is common to all $z$ at a state (0.03--0.6~M rows). The 1~M rows ($z = 0$ and 4 only) are not analysed (Section~2.4) and are shown for completeness. MPB5: profile-evaluated"
      r" $\mathrm{even}/z^2$.}\\", r"\toprule",
      r"$d$ & $\sigma$ & $c$ & $c_\mathrm{mid}$ & $n$ & $c_3$ (MC) & $c_3$ (NL) & $e_2$ (MC) & $e_4$ (MC) & MPB5 \\", r"\midrule",
      r"\endfirsthead", r"\caption[]{(continued)}\\", r"\toprule",
      r"$d$ & $\sigma$ & $c$ & $c_\mathrm{mid}$ & $n$ & $c_3$ (MC) & $c_3$ (NL) & $e_2$ (MC) & $e_4$ (MC) & MPB5 \\", r"\midrule", r"\endhead"]
for key in sorted(S, key=lambda k: (k[0], float(k[1]), float(k[2]))):
    d, s, c = key; bo, Co, be, Ce = fit_any(key)
    try: nl = f"{c3_nl(key):.4f}"
    except Exception: nl = "--"
    try: m5 = f"{np.mean(list(tierB(*key).values())):+.4f}"
    except Exception: m5 = "--"
    e2 = f"{be[0]:+.4f} $\\pm$ {math.sqrt(Ce[0, 0]):.4f}" if np.isfinite(be[0]) else "--"
    e4 = f"{be[1]:+.4f} $\\pm$ {math.sqrt(Ce[1, 1]):.4f}" if np.isfinite(be[1]) else "--"
    nn = "/".join(str(len(S[key]["odd"][k])) if k in S[key]["odd"] else "--" for k in (0.0, 1.0, 3.0, 4.0))
    S1.append(f"{d} & {s} & {c} & {S[key]['cm']:.3f} & {nn} & {-bo[1]:.4f} $\\pm$ {math.sqrt(Co[1, 1]):.4f} & {nl} & {e2} & {e4} & {m5} \\\\")
S1 += [r"\bottomrule", r"\end{longtable}", r"}"]

# ---- S2: GC error decomposition (attracting electrode, z = 4) ----
S2 = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{ccccccccccccc}",
      r"\caption{Attracting electrode: simulated $W - W_0$ at $z = 4$, GC work $z\langle\psi_\mathrm{GC}\rangle_\mathrm{win}$ (averaged over the"
      r" same contact-window bins as the simulation), difference $\Delta = W - W_0 - z\langle\psi_\mathrm{GC}\rangle_\mathrm{win}$ (also at $z = 3$),"
      r" and the parts of $\Delta(4)$ from the per-state fits: mean potential $-z(\phi_1 - |\langle\psi_\mathrm{GC}\rangle_\mathrm{win}|)$, cubic"
      r" $c_3z^3$ and even $z^2(e_2 + e_4z^2)$; they sum to the model-free $\Delta(4)$ to within 0.14~$\kT$. The reactant's surface"
      r" concentration relative to GC is $\exp[-(\Delta + W_0)]$, with $W_0$ the neutral-cavity work. Last column: the same comparison"
      r" with GC evaluated at the salt plane of closest approach, $z\psi_\mathrm{GC}(x_2)$ (positive: GC overbinds). All in $\kT$;"
      r" $d$ in \AA, $\sigma$ in C\,m$^{-2}$, $c$ in M.}\\", r"\toprule",
      r"$d$ & $\sigma$ & $c$ & $W - W_0$ & GC & $\Delta(4)$ & $\Delta(3)$ & $W_0$ & mean pot. & cubic & even & $\Delta(4) + W_0$ & vs $x_2$ \\",
      r"\midrule", r"\endfirsthead", r"\caption[]{(continued)}\\", r"\toprule",
      r"$d$ & $\sigma$ & $c$ & $W - W_0$ & GC & $\Delta(4)$ & $\Delta(3)$ & $W_0$ & mean pot. & cubic & even & $\Delta(4) + W_0$ & vs $x_2$ \\",
      r"\midrule", r"\endhead"]
for key in CLAIM:
    d, s, c = key; r_ = R[key]; w, we, g, dd = r_["row"][4]; d3 = r_["row"][3][3]
    S2.append(f"{d} & {s} & {c} & {w:+.2f} $\\pm$ {we:.2f} & {g:+.2f} & {dd:+.2f} & {d3:+.2f} & {r_['w0']:+.2f} & {r_['mp']:+.2f} & "
              f"{r_['cub']:+.2f} & {r_['ev']:+.2f} & {r_['full'][4]:+.2f} & {r_['vs2'][4]:+.2f} \\\\")
S2 += [r"\bottomrule", r"\end{longtable}", r"}"]

# ---- S3: Frumkin-Petrii slopes ----
S3 = [r"\begin{table}[h]", r"\centering", r"\caption{Frumkin--Petrii reacting charge $z_\mathrm{FP} = -\mathrm{d}\ln j/\mathrm{d}\psi_\mathrm{GC}(x_2)$,"
      r" with $\ln j = \text{const}(\sigma) - \alpha\psi(x_2) - (1-\alpha)W_\mathrm{O} - \alpha W_\mathrm{R}$ (simulated $\psi(x_2)$ and contact works; signed potentials, magnitude given for 3$-$/4$-$), at the attracting electrode at fixed $\sigma$ (C\,m$^{-2}$); nominal charge 3 (GC's own value is below 3 because its work is taken at the reactant's plane and $\psi_\mathrm{GC}(x_2)$ at the salt plane). The plots of $\ln j$ against $\psi_\mathrm{GC}(x_2)$"
      r" are curved, so slopes are given separately for 0.03--0.1~M (low $c$) and 0.1--0.6~M (high $c$), with unscaled errors; also the"
      r" $\chi^2$ per degree of freedom of a linear fit over all five concentrations and the quadratic coefficient in units of its error."
      r" MC: full simulated work. GC: the same analysis applied to GC work terms in the same convention. No cubic: simulated work without"
      r" the cubic term (low $c$). Couples written Ox/Red. In Fawcett's convention the cubic term alone lowers the effective charge"
      r" $z_\mathrm{eff} = \alpha + [\Lambda(\sigma) - \Lambda(0)]/\psi_\mathrm{GC}(x_2)$, $\Lambda = (1-\alpha)W_\mathrm{O} + \alpha W_\mathrm{R}$, by 1--7\%.}",
      r"\begin{tabular}{cccccccccc}", r"\toprule",
      r" & & & \multicolumn{2}{c}{low $c$} & \multicolumn{2}{c}{high $c$} & \multicolumn{2}{c}{all $c$} & low $c$ \\",
      r"$d$ (\AA) & couple & $\sigma$ & MC & GC & MC & GC & $\chi^2/3$ & quad./s.e. & no cubic \\", r"\midrule"]
for (d, s), res in sorted(FP.items(), key=lambda k: (k[0][0], float(k[0][1]))):
    cp = "3+/2+" if d == "6.6" else "3$-$/4$-$"; lo = lambda q: res[("lo", q)]; hi = lambda q: res[("hi", q)]
    S3.append(f"{d} & {cp} & {s} & {lo('full')[0]:.2f} $\\pm$ {lo('full')[1]:.2f} & {lo('gc')[0]:.2f} & {hi('full')[0]:.2f} $\\pm$ {hi('full')[1]:.2f} & "
              f"{hi('gc')[0]:.2f} & {res[('all', 'full')][2] / 3:.1f} & {res['quad']:+.1f} & {lo('nocub')[0]:.2f} \\\\")
S3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

SI_S4 = [r"\section*{S4. Sampling-filter variants}",
      r"Default: window enrichment $\ge 1$ (Section~2.4 of the main text; 17 runs removed). The absolute criterion fixed before the analysis"
      r" ($\ge 1\%$ of samples per window) fails well-sampled neutral runs in the 227~\AA\ boxes at 0.03~M, where a uniform sampler gives"
      r" 0.34\%. The main claims under the three choices:", "",
      r"\begin{tabular}{lccc}", r"\toprule", r"filter & resolved ($\ge 3$ s.e.) & $p$ (95\%, unscaled) & NLPB share \\", r"\midrule",
      r"enrichment $\ge 1$ (default) & 34/40 & 1.89 (1.66--2.15) & $0.866 \pm 0.022$ \\",
      r"none & 33/40 & 1.89 (1.66--2.16) & $0.865 \pm 0.022$ \\",
      r"absolute 1\% & 35/40 & 1.92 (1.68--2.19) & $0.868 \pm 0.022$ \\", r"\bottomrule", r"\end{tabular}", "",
      r"The NLPB share by salt concentration (0.03, 0.06, 0.1, 0.3, 0.6~M) is 0.81, 0.87, 0.89, 0.99 and 0.87, each $\pm 0.03$--0.09;"
      r" a linear trend in $\log c$ is $0.10 \pm 0.06$ per decade, not significant."]
SI_S5 = [r"\section*{S5. Validation and finite-size tests}",
      r"\begin{itemize}",
      r"\item Ewald energy: the energy change of a reactant move agrees with the potential at the reactant to $10^{-6}$.",
      r"\item Benchmarks: the open primitive-model data of Valisk\'o \textit{et al.}\ (2018; main-text reference) for trivalent cations ($d_+ = 6$~\AA, 0.1~M)"
      r" are reproduced, the contact-plane potential to within 0.2\% at $|\sigma| = 0.1$ and 1.0\% at 0.25~C\,m$^{-2}$. The contact theorem holds"
      r" to within 2\% on seed means at $\sigma = 0.1$~C\,m$^{-2}$ and 0.03, 0.1 and 1~M.",
      r"\item Starting bias ($z = 4$, $d = 8.4$~\AA, 0.1~C\,m$^{-2}$, 0.1~M; a separate test, not pooled, with a box $3H$ long normal to the walls):"
      r" starting from the unshifted GC work (2 seeds) instead of the shifted one (4 seeds) changes the contact work by $0.15 \pm 0.18$"
      r" (repelling) and $0.20 \pm 0.18~\kT$ (attracting).",
      r"\item Lateral box size: $L \times 1.5$ (130.2 vs 86.8~\AA) at $d = 8.4$~\AA, 0.1~C\,m$^{-2}$, 0.1~M, $z = 0$ and 4, 2 seeds each:"
      r" $\Delta(\mathrm{even}/z^2) = -0.005 \pm 0.014~\kT$ per $e^2$, $\Delta(\mathrm{odd}/z) = +0.012 \pm 0.046$; the test is not"
      r" sensitive at the level of the even-part comparisons, nor at that of the 13\% odd remainder (about 0.02 in $\mathrm{odd}/z$ here)."
      r" At $\sigma = 0.025$~C\,m$^{-2}$ the wall charge per lateral cell, $L^2\sigma/e$, is 6.2--6.5 at 0.3~M and 4.1--4.3 at 0.6~M,"
      r" comparable to $|z| = 4$. Dropping the states with $L^2\sigma/e < 8$, $< 10$ or $< 13$ (4, 6 or 10 states) leaves the resolved"
      r" fraction, $p$ (1.83--1.88), the NLPB share (0.860--0.868) and $e_2 - \mathrm{MPB5}$ ($-0.0002$ to $+0.0026$, each"
      r" $\pm 0.0024$--0.0028) within their errors (pilot/refit\_subsets.py). A reactant next to the ion-free region behind the wall interacts with its"
      r" lateral periodic images through a term decaying as $r^{-3}$ (one-sided screening). Its self-image energy is estimated as"
      r" $\phi_0^2 \times 9.033/(16\pi^2 l_\mathrm{B} L^3)$ per $e^2$, with $\phi_0 = \partial\psi(x_r)/\partial\sigma_n$ the response of the"
      r" potential at the reactant to the wall charge density (lattice sum 9.033 for a square lattice; pilot/lateral\_r3\_estimate.py)."
      r" It is positive and even in $z$ to order $z^2$: 0--0.004~$\kT$ per $e^2$ with $\phi_0$ from GC (median 0.0009) and 0.0002--0.0036"
      r" with $\phi_0$ from the simulated $\phi_1(\sigma)$ (median 0.0014), against 0.006--0.011 for bulk Debye--H\"uckel screening."
      r" Subtracting it would lower the grid-mean $e_2 - \mathrm{MPB5}$ by about 0.001.",
      r"\item Box length normal to the walls: $6H \to 9H$ at 1~M changes $\mathrm{odd}/z$ by $0.047 \pm 0.057$ (a weak test, at 1~M only);"
      r" one seed pair gives bit-identical histograms.",
      r"\item Salt matching: under the split scheme of Table~S4 the bulk of an odd-$|z|$ run holds half a salt pair more than that of"
      r" an even-$|z|$ run (every box holds about 62 bulk pairs); the measured mid-box concentration of odd-$|z|$ runs is higher by"
      r" $0.88 \pm 0.10\%$ over the 40 states. With $\mathrm{d}\phi_1/\mathrm{d}\ln c$ from GC (the simulated cavity moments give 5\% less)"
      r" this lowers $\mathrm{odd}/z$ at $|z| = 1$ and 3 by 0.002--0.008~$\kT/e$ and changes $\mathrm{even}/z^2$ by less than 0.001."
      r" Correcting for it changes no $c_3$ by more than 0.06 standard errors and leaves the resolved count (34/40) and the NLPB share"
      r" ($0.866 \pm 0.022$) unchanged; $e_2 - \mathrm{MPB5}$ becomes $+0.0023 \pm 0.0023$ and the free exponent rises from 1.89 to"
      r" 2.08--2.11 (scaled 95\% interval 1.82--2.41; 1.99 with half the derivative), closer to the cubic law (pilot/refit\_subsets.py)."
      r" Neutralising with $|z|$ added counter-ions instead changes $\mathrm{odd}/z$ at $z = 4$, $d = 8.4$~\AA, 0.1~C\,m$^{-2}$, 0.1~M"
      r" from 2.462 to $2.461 \pm 0.012$, a test without power at this level. Twenty of the 120 earlier"
      r" runs pooled at the two reference states and at $d = 8.4$~\AA, 0.025~C\,m$^{-2}$, 0.1~M used the added-ion scheme.",
      r"\item Mirrored charge ($z = -1$ runs pooled into $|z| = 1$), fractional charges ($z = 0.5, 1.5$; pulls, i.e.\ residual over"
      r" standard error, of $-1.0$ and $+1.3$ from the $z^2$ line) and $\sigma = 0$ (odd part $-0.016 \pm 0.029$) are consistent with the model.",
      r"\end{itemize}"]
SI_S6 = [r"\section*{S6. Far field and fits without the anchor}",
      r"The far-field check, fixed before the analysis, compares the seed-mean $W - z\psi$ at $x_1 = \max(3\lambda_\mathrm{D}, 12~\text{\AA})$"
      r" and $1.3x_1$ from each wall, with $\psi$ the simulated mean potential. Even residual: $+0.0003 \pm 0.0016~\kT$. Odd residual"
      r" (weighted means): $+0.0098$, $+0.0115$ and $+0.0048~\kT$ at $|z| = 1$, 3 and 4. $\chi^2 = 1218$ for 520 points; because each term"
      r" is normalised by its own 6--8-seed sample error, its expectation under the null is about 830 ($\nu/(\nu - 2)$ per term, $\nu = n - 1$). The null $W = z\psi$ is not correct"
      r" for the odd part, which is $z\phi_\mathrm{cav}(x) - c_3(x)z^3$. The neutral-cavity potential exceeds $\psi$ at $x_1$ by"
      r" $\varepsilon = 0.010~\kT/e$ (median over states, from the $z = 0$ runs; pilot/far\_field\_odd.py). Subtracting $z\varepsilon$ leaves"
      r" $-0.0016 \pm 0.0017$, $-0.020 \pm 0.006$ and $-0.041 \pm 0.008~\kT$ at $|z| = 1$, 3 and 4, i.e.\ $-\gamma z^3$ with"
      r" $\gamma \approx 0.0007$. The bin-by-bin $c_3(x)$ at 27--30~\AA\ from contact at the two reference states, an independent"
      r" measurement, is 0.0007 and 0.0006 (pilot/c3\_profile\_tail.py). The far-field odd residual is therefore consistent with the"
      r" exclusion term and the tail of the cubic term.", "",
      r"Free exponent: one $p$ for all 40 states, $\chi^2_\mathrm{min} = 111.1$ on 89 degrees of freedom; 95\% interval 1.66--2.15 unscaled,"
      r" 1.63--2.19 scaled by the reduced $\chi^2$. Per diameter: 1.89 (1.59--2.24, $d = 6.6$~\AA) and 1.89 (1.44--2.48, $d = 8.4$~\AA),"
      r" scaled. Without the $z = 0$ cavity moment: $p = 1.79$ (1.41--2.18); the NLPB share is $0.869 \pm 0.028$ ($\chi^2 = 36.8$ on 39) and $c_3$ is"
      r" resolved in 31 of 40 states, against $0.866 \pm 0.022$ and 34 with it (pilot/share\_subgroups.py)."]
SI_S7 = [r"\section*{S7. Reaction zone}",
      r"The rate is integrated over distance with weight $\exp[-(x - x_r)/\lambda_\mathrm{el}]$ from contact to 25~\AA, using the simulated"
      r" $W(x)$ for $z_\mathrm{O}$ and $z_\mathrm{R}$ and, for the counterfactual without the cubic term, $c_3(x)$ from unweighted bin-by-bin fits"
      r" rescaled so that its contact value equals the fitted $c_3$ of the state. The factor at the attracting electrode is unchanged by the"
      r" integration (1.27 and 1.56). At the repelling electrode $\ln K$ is lowered by 0, 6 and 25\% (3+/2+) and 1, 11 and 30\% (3$-$/4$-$)"
      r" for $\lambda_\mathrm{el} = 0.5$, 1 and 2~\AA. With an anchored, weighted $c_3(x)$ instead the changes differ by at most 3 points.",
      r" Model-free check of $K$ (eq.~3 with the measured $\Delta_\mathrm{odd}$ at $z_\mathrm{O}$ and $z_\mathrm{R}$ in place of $-c_3z^2$): 1.32"
      r" (3+/2+) and 1.57 (3$-$/4$-$) with $\phi_1$ from the fitted intercept, 1.35 and 1.55 with the cavity moment."]
SI_S8 = [r"\section*{S8. Simulation and NLPB parameters}", r"\begin{table}[h]", r"\centering",
      r"\caption{Parameters of the simulations and of the test-charge NLPB calculations.}", r"\begin{tabular}{lp{12.5cm}}", r"\toprule",
      r"Ewald & $\eta = 6.2/L$ (splitting parameter), real-space cutoff $L/2$, $k_\mathrm{cut} = 6.2\eta$; box $6H$ normal to the walls (an empty gap of $5H$, 5.7--9.4 lateral periods); Yeh--Berkowitz correction \\",
      r"Sweep & one attempted move per salt ion plus 80 reactant moves \\",
      r"Salt moves & displacement $0.35\lambda_\mathrm{D}$, clipped to 1.2--6~\AA \\",
      r"Reactant moves & 80 per sweep, displacement 1.2~\AA, 2\% non-local jumps \\",
      r"Initial bias & $-W_\mathrm{GC} - 0.4|W_\mathrm{GC}|$ (shifted to the over-visited side) \\",
      r"Wang--Landau & 8000 sweeps, increment $f_\mathrm{WL} = 0.01/(1 + t/\tau)$, $\tau = 800$ sweeps; target $10\times$ within 3~\AA\ of each contact plane \\",
      r"Production & 2000 pre-equilibration + 30\,000 sweeps with frozen bias; reactant histogram in 0.25~\AA\ bins \\",
      r"Contact window & bins with centres in $(x_r, x_r + 0.75~\text{\AA})$, three bins; partly accessible bins corrected by their accessible fraction \\",
      r"Cavity potential & sampled every 8th reactant move in $z = 0$ runs \\",
      r"Background profiles & $\rho_s(x)$, and $\psi(x)$ from it, accumulated every production sweep of the $z = 0$ runs with the biased cavity present, not reweighted; the cavity's exclusion lowers the salt density in the contact window by at most 1.2\% at 0.6~M (0.2\% at 0.1~M), which shifts MPB5's and NLPB's $\mathrm{even}/z^2$ by less than 0.001~$\kT$ per $e^2$ and NLPB's $c_3$ by less than 0.5\% (pilot/b4\_profile\_bias.py) \\",
      r"Neutralisation & $\lceil |z|/2\rceil$ counter-ions added, $\lfloor |z|/2\rfloor$ co-ions removed; for $z = 0.5, 1.5$ the fractional remainder by one extra counter-ion of charge 0.5 \\",
      r"Runs & 1\,158 production runs on the grid (including 12 replacements and 4 added neutral runs) and 120 earlier runs at three states; 1\,261 pass the sampling filter \\",
      r"NLPB grid & axisymmetric, spacing 0.25~\AA\ ($h = 0.2$ changes $\mathrm{odd}/z$ and $\mathrm{even}/z^2$ by $\le 0.001$ at one state); Dirichlet boundaries at $s = \max(40~\text{\AA}, 4\lambda_\mathrm{D})$ laterally (55~\AA\ changes them by $\le 0.0005$), at $x = -s$ behind the wall and at $x = \max(60~\text{\AA}, 6\lambda_\mathrm{D})$; reactant centre at $x_r + 0.375$~\AA \\",
      r"NLPB charging & $\lambda$ steps of 0.25, trapezoid rule (against Richardson extrapolation at one state it overestimates $c_3^\mathrm{NL}$ by 0.8, 0.3 and 0.2\% at $z = 2$, 3, 4; pilot/nlpb\_trap\_check.py); Newton iteration; bulk reference on the same grid \\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]

SI = [r"\documentclass[10pt]{article}", r"\usepackage[margin=2cm]{geometry}", r"\usepackage{amsmath,booktabs,longtable}",
      r"\usepackage[T1]{fontenc}", r"\usepackage{lmodern}", r"\newcommand{\kT}{k_\mathrm{B}T}", r"\renewcommand{\thetable}{S\arabic{table}}",
      r"\title{Supplementary Material: Odd-in-charge work terms of trace multivalent ions in the primitive-model double layer}",
      r"\date{}", r"\begin{document}", r"\maketitle",
      r"This Supplementary Material gives the per-state numbers behind the figures (S1--S3), the analysis variants and checks referred to"
      r" in the main text (S4--S7) and the simulation parameters (S8, Table~S4). The analysis scripts named here are in the deposited pilot/ folder.",
      r"\section*{S1. Per-state results}"] + S1 + [r"\section*{S2. Gouy--Chapman error}"] + S2 + \
     [r"\section*{S3. Frumkin--Petrii slopes}", r"Table~S3 gives the Frumkin--Petrii slopes of Section~3.5 of the main text."] + S3 + SI_S4 + SI_S5 + SI_S6 + SI_S7 + SI_S8 + [r"\end{document}"]

open(f"{M}/supplementary.tex", "w").write("\n".join(SI) + "\n")
print("written table1_params.tex, supplementary.tex")
