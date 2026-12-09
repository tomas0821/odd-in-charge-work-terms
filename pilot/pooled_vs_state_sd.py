"""Ratio of the pooled seed standard deviation (per diameter and |z|) to each state's own seed standard deviation, for the odd and
even parts, compared with the ratio expected if every state shared the pooled variance (sigma/s for s from nu = n - 1 seeds).
Deposited 2026-12-08 (cross-model review). Reads S4_states.pkl. usage: python pooled_vs_state_sd.py"""
import numpy as np, pickle
from scipy import stats
S, ND = pickle.load(open("S4_states.pkl", "rb"))
CLAIM = [k for k in S if k[2] != "1.0"]
for part in ("odd", "even"):
    rat, expm, expmed = [], [], []
    for d in ("6.6", "8.4"):
        for z in (0.0, 1.0, 3.0, 4.0):
            dev = [S[k][part][z] - S[k][part][z].mean() for k in CLAIM if k[0] == d and z in S[k][part] and len(S[k][part][z]) > 2]
            dof = sum(len(x) - 1 for x in dev)
            if not dof: continue
            sp = np.sqrt(sum(np.sum(x ** 2) for x in dev) / dof)
            for x in dev:
                s = np.sqrt(np.sum(x ** 2) / (len(x) - 1))
                if s > 0:
                    rat.append(sp / s); nu = len(x) - 1
                    q = stats.chi2(nu); xs = np.linspace(q.ppf(1e-6), q.ppf(1 - 1e-6), 20001); pdf = q.pdf(xs)
                    expm.append(np.trapezoid(np.sqrt(nu / xs) * pdf, xs)); expmed.append(np.sqrt(nu / q.median()))
    print(f"{part}: pooled/state sd mean {np.mean(rat):.2f} median {np.median(rat):.2f} (n = {len(rat)}); "
          f"expected under a common variance: mean {np.mean(expm):.2f} median {np.median(expmed):.2f}")
