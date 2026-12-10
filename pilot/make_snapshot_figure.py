"""Model figure: the two configurations written by snapshot.py, rendered with OVITO (Tachyon, ambient occlusion), side view
along a lateral axis, with the walls, labels and scale bar added by matplotlib. Illustration only.
usage (from pilot/): python make_snapshot_figure.py   (needs the ovito Python module 3.17, matplotlib and pillow; on headless
Linux OVITO's renderer may need libOpenGL.so.0 on LD_LIBRARY_PATH). Writes ../figures/fig0_model_snapshot.pdf/.png."""
import os, tempfile
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer

INK = "#222222"
plt.rcParams.update({"font.size": 8, "text.color": INK, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "savefig.dpi": 300})
COL = {0: "#d0453a", 1: "#2b6cb0", 2: "#e8a317"}          # cation, anion, reactant
WALL = {+1: "#f2b8b2", -1: "#b5cde8"}
TMP = tempfile.mkdtemp()
MX, MZ = 4.0, 1.5                                         # margins (A) around the box in the image
PX_H = 1300                                               # rendered image height (px)


def render(s):
    pos, d, sp, H, L, tag, dt = s["pos"], s["d"], s["sp"], float(s["H"]), float(s["L"]), int(s["tag"]), float(s["dt"])
    # Periodic re-wrapping only (same configuration): reactant at the front in depth and centred vertically.
    dep = np.mod(pos[:, 1] - pos[tag, 1] + dt / 2 + 0.3, L)
    ver = np.mod(pos[:, 0] - pos[tag, 0] + L / 2, L)
    xyz = np.column_stack([pos[:, 2], dep, ver])
    dc = DataCollection()
    cell = dc.create_cell(np.array([[H, 0, 0, 0], [0, L, 0, 0], [0, 0, L, 0]], float), pbc=(False, True, True))
    cell.vis.enabled = False
    p = dc.create_particles(count=len(d))
    p.create_property("Position", data=xyz)
    p.create_property("Radius", data=d / 2)
    p.create_property("Color", data=np.array([to_rgb(COL[int(k)]) for k in sp]))
    pipe = Pipeline(source=StaticSource(data=dc)); pipe.add_to_scene()
    half_h = L / 2 + MZ; half_w = H / 2 + MX
    size = (int(round(PX_H * half_w / half_h)), PX_H)
    center = np.array([H / 2, L / 2, L / 2]); direction = np.array([0.0, 1.0, 0.0])
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(direction), camera_pos=tuple(center - 300 * direction), fov=half_h)
    vp.camera_up = (0, 0, 1)
    f = os.path.join(TMP, "r.png")
    vp.render_image(size=size, filename=f, background=(1, 1, 1),
                    renderer=TachyonRenderer(ambient_occlusion=True, antialiasing_samples=12, shadows=False))
    pipe.remove_from_scene()
    img = np.asarray(Image.open(f).convert("RGB"))
    return img, (H / 2 - half_w, H / 2 + half_w, L / 2 - half_h, L / 2 + half_h), H, L


panels = [("attr", "(a)", "reactant at the attracting wall"), ("rep", "(b)", "reactant at the repelling wall")]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
for ax, (w, tag, title) in zip(axes, panels):
    s = np.load(f"snapshots/snapshot_{w}.npz")
    img, ext, H, L = render(s)
    ax.imshow(img, extent=ext, interpolation="lanczos")
    for x0, sgn, lab in ((-2.2, +1, "$+\\sigma$\n$x = 0$"), (H, -1, "$-\\sigma$\n$x = H$")):
        ax.add_patch(Rectangle((x0, 0), 2.2, L, color=WALL[sgn], lw=0))
        ax.text(x0 + 1.1, -2.0, lab, ha="center", va="top", fontsize=7.5, linespacing=1.3)
    ax.plot([H / 2 - 10, H / 2 + 10], [-4.0, -4.0], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(H / 2, -5.5, "20 Å", ha="center", va="top", fontsize=7)
    ax.set_xlim(-7, H + 7); ax.set_ylim(-15, L + 6); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-7, L + 2.0, tag, ha="left", va="bottom", fontweight="bold", fontsize=9)
    ax.text(H / 2, L + 2.0, title, ha="center", va="bottom", fontsize=8)
h = [plt.Line2D([], [], ls="", marker="o", ms=m, mfc=COL[k], mec="none", label=t)
     for k, m, t in ((0, 4, "cation (+1, 3.5 Å)"), (1, 4, "anion (−1, 3.5 Å)"), (2, 8, "reactant (+3, 8.4 Å)"))]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.10, wspace=0.04)
os.makedirs("../figures", exist_ok=True)
fig.savefig("../figures/fig0_model_snapshot.pdf", bbox_inches="tight")
fig.savefig("../figures/fig0_model_snapshot.png", bbox_inches="tight")
print("wrote ../figures/fig0_model_snapshot.pdf/.png")
