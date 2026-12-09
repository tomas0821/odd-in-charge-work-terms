"""O: image coefficient from the k->0 analysis: U(rho) = phi0^2/(8 pi^2 lB rho^3), phi0 = potential at the reactant per unit
laterally smeared surface charge at the wall = d psi(x_r)/d sigma_n (reciprocity). Self-image energy per e^2 = phi0^2*9.033/(16 pi^2 lB L^3).
(a) phi0 from GC (no cavity); (b) phi0 from the MC cavity moment phi1(sigma) at fixed (d, c) (includes the cavity, data-driven)."""
import numpy as np, glob, pickle, math, re
lB = 7.14; X2 = 1.75; e0 = 1.602176634e-19
S, ND = pickle.load(open("S4_states.pkl", "rb"))
CLAIM = sorted([k for k in S if k[2] != "1.0"], key=lambda k: (k[0], float(k[1]), float(k[2])))
def psi(sn, c, x):
    kap = math.sqrt(c) / 3.04; p2 = 2 * math.asinh(2 * math.pi * lB * sn / kap)
    return 4 * math.atanh(math.tanh(p2 / 4) * math.exp(-kap * (x - X2)))
txt = open("S4_FRUMKIN.md").read(); PHI1 = {}
for line in txt.splitlines():
    m = re.match(r"\| (\d\.\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|(.*)", line)
    if m: PHI1[(m.group(1), m.group(2), m.group(3))] = float(m.group(5).split("|")[3])
Lb = {}
for key in CLAIM:
    d, s, c = key; f = sorted(glob.glob(f"r2/*_{s}_{c}_0_{d}_*.npz"))[0]; Lb[key] = float(np.load(f)["L"])
out = []
for key in CLAIM:
    d, s, c = key; cm = S[key]["cm"]; sn = float(s) / e0 * 1e-20; xr = float(d) / 2; L = Lb[key]
    h = 1e-6; phi0 = (psi(sn + h, cm, xr) - psi(sn - h, cm, xr)) / (2 * h)
    estGC = phi0 ** 2 * 9.033 / (16 * math.pi ** 2 * lB * L ** 3)
    lam = 3.04 / math.sqrt(cm); estDH = lB * lam ** 2 * 9.033 / L ** 3
    # MC: d phi1 / d sigma_n by finite differences along sigma at fixed (d, c)
    sg = ["0.025", "0.05", "0.1", "0.15"]; i = sg.index(s)
    xs = [float(q) / e0 * 1e-20 for q in sg]; ys = [PHI1[(d, q, c)] for q in sg]
    if i == 0: dphi = (ys[1] - ys[0]) / (xs[1] - xs[0])   # crude; phi1(0) = 0 would give a chord too
    elif i == 3: dphi = (ys[3] - ys[2]) / (xs[3] - xs[2])
    else: dphi = (ys[i + 1] - ys[i - 1]) / (xs[i + 1] - xs[i - 1])
    estMC = dphi ** 2 * 9.033 / (16 * math.pi ** 2 * lB * L ** 3)
    out.append((key, L, estDH, estGC, estMC))
    print(f"{key} L={L:.1f}  DH {estDH:.4f}  GC-derivative {estGC:.4f}  MC dphi1/dsigma {estMC:.4f}  (phi0 GC {phi0:.0f}, MC {dphi:.0f}, DH {4*math.pi*lB*lam:.0f})")
a = np.array([o[2:] for o in out])
for j, lab in enumerate(("DH bulk", "GC derivative", "MC dphi1/dsigma")):
    print(f"{lab}: {a[:,j].min():.4f}-{a[:,j].max():.4f} kT/e^2, median {np.median(a[:,j]):.4f}; at z=4: up to {16*a[:,j].max():.3f} kT")
k = [o for o in out if o[0] == ("8.4", "0.1", "0.1")][0]
print(f"8.4/0.1/0.1: predicted change of even/z^2 for L x1.5: DH {-(1-1/3.375)*k[2]:+.4f}, GC {-(1-1/3.375)*k[3]:+.4f}, MC {-(1-1/3.375)*k[4]:+.4f}; measured -0.0047 +- 0.0142")
