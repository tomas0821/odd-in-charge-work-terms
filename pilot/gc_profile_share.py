"""Share of the simulated cubic term captured by test-charge NLPB on analytic Gouy-Chapman profiles (prescreen/PRESCREEN.md, c3 at
z = 3, nominal bulk concentration: the cheap predictor) and on the simulated profiles (S3/tierC_*.txt, z = 3 extraction, like for
like). Replaces kp8_analysis/a7_gc.py, which read a session-scratch pickle (referee panel round 2, R1). Run from pilot/ with the
edlmc venv after S4_analyse.py."""
import io, contextlib, re, math
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("S4_frumkin.py").read())
t = open("prescreen/PRESCREEN.md").read(); GCP = {}
for blk, d in ((t.split("## d = 8.4")[1].split("## d = 6.6")[0], "8.4"), (t.split("## d = 6.6")[1], "6.6")):
    for line in blk.splitlines():
        m = re.match(r"\| (0\.\d+) \| (.*)", line)
        if m:
            for c, v in zip(("0.03", "0.06", "0.1", "0.3", "0.6", "1.0"), re.findall(r"(0\.\d{4}) /", m.group(2))): GCP[(d, m.group(1), c)] = float(v)
MCP = {}
for key in CLAIM:
    m = re.search(r"c3_NL\(z=2,3,4\) = ([\d.]+) ([\d.]+) ([\d.]+)", open(f"S3/tierC_{key[0]}_{key[1]}_{key[2]}.txt").read())
    MCP[key] = [float(v) for v in m.groups()]
y = np.array([-FIT[k][0][1] for k in CLAIM]); e = np.array([math.sqrt(FIT[k][1][1, 1]) for k in CLAIM])
for lab, x in (("NLPB on GC profiles, c3(z=3)", np.array([GCP[k] for k in CLAIM])), ("NLPB on simulated profiles, c3(z=3)", np.array([MCP[k][1] for k in CLAIM]))):
    k_ = np.sum(x * y / e ** 2) / np.sum(x ** 2 / e ** 2); chi = np.sum(((y - k_ * x) / e) ** 2); bi = max(1, math.sqrt(chi / (len(y) - 1)))
    print(f"{lab}: share {1 / k_:.3f} ± {math.sqrt(1 / np.sum(x ** 2 / e ** 2)) * bi / k_ ** 2:.3f} (chi2 {chi:.1f}/{len(y) - 1})")
r = np.array([GCP[k] / MCP[k][1] for k in CLAIM]); print(f"GC-/simulated-profile NLPB c3(z=3): mean {r.mean():.3f}, range {r.min():.3f}-{r.max():.3f}")
for k in (("8.4", "0.1", "0.1"), ("6.6", "0.05", "0.1"), ("6.6", "0.15", "0.03")):
    print(k, f"NLPB c3(z=3): GC profile {GCP[k]:.4f}, simulated profile {MCP[k][1]:.4f} (z=2,3,4: {MCP[k]})")
