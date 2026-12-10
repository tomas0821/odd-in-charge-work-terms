"""Share of the simulated c3 'captured' by c3^(0) (MC and GC profiles) vs by fitted NLPB c3_NL, same k-fit as S4_analyse.
Usage (from pilot/): python c30_share.py <c30_grid output>."""
import re, pickle, math, sys, numpy as np
S, _ = pickle.load(open("S4_states.pkl", "rb"))
CL = sorted([k for k in S if k[2] != "1.0"], key=lambda k: (k[0], float(k[1]), float(k[2])))
pooled = {}
for d in ("8.4", "6.6"):
    for k in sorted({kk for key in CL if key[0] == d for kk in S[key]["odd"]}):
        dev = [S[key]["odd"][k] - S[key]["odd"][k].mean() for key in CL if key[0] == d and k in S[key]["odd"] and len(S[key]["odd"][k]) > 1]
        pooled[(d, k)] = math.sqrt(sum((x ** 2).sum() for x in dev) / sum(len(x) - 1 for x in dev))
def fit(key):
    D = S[key]["odd"]; ks = sorted(D); X = np.array(ks) ** 2; y = np.array([D[k].mean() for k in ks]); e = np.array([pooled[(key[0], k)] / math.sqrt(len(D[k])) for k in ks])
    M = np.vstack([np.ones_like(X), X]).T; W = np.diag(1 / e ** 2); C = np.linalg.inv(M.T @ W @ M); b = C @ M.T @ W @ y; return -b[1], math.sqrt(C[1, 1])
C30 = {}
for l in open(sys.argv[1]):
    m = re.match(r"(\S+) (\S+)\s+(\S+)\s+\[\S+\] c3\^\(0\) MC-prof ([\d.]+)\s+NLPB z=2,3,4 ([\d.]+) ([\d.]+) ([\d.]+).*GC-prof c3\^\(0\) ([\d.]+)", l)
    if m: C30[(m[1], m[2], m[3])] = (float(m[4]), float(m[8]), [float(m[5]), float(m[6]), float(m[7])])
y = np.array([fit(k)[0] for k in CL]); e = np.array([fit(k)[1] for k in CL])
def kfit(x):
    k = np.sum(x * y / e ** 2) / np.sum(x ** 2 / e ** 2); chi = np.sum(((y - k * x) / e) ** 2); bi = max(1, math.sqrt(chi / (len(x) - 1)))
    return 1 / k, math.sqrt(1 / np.sum(x ** 2 / e ** 2)) * bi / k ** 2, chi
for lab, x in (("c3^(0), simulated profiles", np.array([C30[k][0] for k in CL])), ("c3^(0), GC profiles (nominal c)", np.array([C30[k][1] for k in CL])),
               ("NLPB c3(z=2) only", np.array([C30[k][2][0] for k in CL])), ("NLPB c3(z=4) only", np.array([C30[k][2][2] for k in CL]))):
    s, se, chi = kfit(x); print(f"{lab:34s}: share {s:.3f} ± {se:.3f} (chi2 {chi:.1f}/39)")
