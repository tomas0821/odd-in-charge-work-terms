"""Whole-grid statistics from S2_RESULTS.md (run S2_analyse.py first). 1 M states are bounds only (4 seeds, z = 0 and 4) and are
excluded; errors inflated by sqrt(chi2/dof) of the z^2 fits within each selection. usage: python3 S2_global.py >> S2_RESULTS.md"""
import re, math
rows = []
for l in open("S2_RESULTS.md"):
    m = re.match(r"\| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([-\d.]+) \[([-\d.]+), ([-\d.]+)\] \| [-\d.]+ \| ([\d.]+)/(\d+) \| ([\d.]+)/(\d+) \| ([\d.]+) \|", l)
    if m: rows.append(dict(d=m[1], s=m[2], c=m[3], c3=float(m[4]), lo=float(m[5]), hi=float(m[6]), chi=float(m[7]), dof=int(m[8]),
                           chia=float(m[9]), nl=float(m[11])))
def stats(sel, lab):
    R = [r for r in rows if sel(r)]
    chi = sum(r["chi"] for r in R); chia = sum(r["chia"] for r in R); dof = sum(r["dof"] for r in R); infl = max(1, math.sqrt(chi / dof))
    se = [(r["hi"] - r["lo"]) / 3.92 * infl for r in R]; nres = sum(1 for r, e in zip(R, se) if r["c3"] / e >= 3)
    W = [(r["c3"] / e) ** 2 for r, e in zip(R, se) if r["c3"] > 0]; Q = [r["nl"] / r["c3"] for r in R if r["c3"] > 0]
    rw = sum(w * q for w, q in zip(W, Q)) / sum(W)
    rs = math.sqrt(1 / sum(W)) * math.sqrt(max(1, sum(w * (q - rw) ** 2 for w, q in zip(W, Q)) / (len(Q) - 1)))
    pulls = [(r["c3"] - r["nl"]) / e for r, e in zip(R, se)]
    return (f"| {lab} | {len(R)} | {chi:.1f}/{dof} | {chia:.1f}/{dof} | {chia - chi:.1f} | {nres}/{len(R)} | {rw:.3f} ± {rs:.3f} | "
            f"{sum(p * p for p in pulls):.1f}/{len(R)} |")
print("\n## Whole grid, 0.03–0.6 M (1 M = bounds only)\n")
print("| selection | states | χ² z² | χ² \\|z\\| | Δχ² | c3 ≥ 3σ | NL/MC (weighted) | χ²(NL = MC) |\n" + "|---" * 8 + "|")
print(stats(lambda r: r["c"] != "1.0" and r["dof"] >= 1, "all"))
for c in ("0.03", "0.06", "0.1", "0.3", "0.6"): print(stats(lambda r, c=c: r["c"] == c, f"c = {c} M"))
for s in ("0.025", "0.05", "0.1", "0.15"): print(stats(lambda r, s=s: r["s"] == s and r["c"] != "1.0", f"σ = {s}"))
for d in ("8.4", "6.6"): print(stats(lambda r, d=d: r["d"] == d and r["c"] != "1.0", f"d = {d}"))
print("\n1 M (4 seeds; per-state 4-seed bootstrap intervals are unreliable, e.g. 6.6/0.025 has four seeds agreeing to 0.02): with"
      " errors pooled over the 1 M states, |c3| ≲ 0.01 kT everywhere, consistent with tier 4 (0.001–0.005). Reported as bounds.")
