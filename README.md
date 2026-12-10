# Data and code for "Odd-in-charge work terms of trace multivalent ions in the primitive-model double layer: the cubic term that Gaussian closures miss"

Tomas Rojas (ORCID 0000-0001-5745-4255), Centro de Investigación en Ciencia e Ingeniería de Materiales (CICIMA) and Sede de
Occidente, Universidad de Costa Rica. Paper submitted to Molecular Physics.

Archived on Zenodo from the GitHub repository https://github.com/tomas0821/odd-in-charge-work-terms:
- version 1.1, as submitted with the paper: DOI assigned on release (see the Zenodo record);
- version 1.0: https://doi.org/10.5281/zenodo.25027403;
- all versions (concept DOI): https://doi.org/10.5281/zenodo.25027402.

Changes in 1.1 (pre-submission review, 2026-12-09): new check scripts and their outputs (listed below); corrected labels and
interval definitions in `S4_analyse.py` and `S4_frumkin.py` (no number changes); `make_tables.py` writes the revised
Supplementary Material; `pilot/prescreen/` (GC-profile NLPB values) is now included; the model figure (Figure 1:
`snapshot.py`, `make_snapshot_figure.py`, `pilot/snapshots/`) is new.

Licences:
- code (`pilot/*.py`): MIT, see `LICENSE`;
- data and text outputs (everything else): CC BY 4.0, see `LICENSE-DATA.md`.

## What is here
- `pilot/r2/` holds one `.npz` file and one `.log` file per Monte Carlo run. The analysed production runs are `S2_<sigma>_<c>_<z>_<d>_<seed>.npz`:
  - sigma: |surface charge density|, C m⁻²;
  - c: nominal salt concentration, M;
  - z: reactant charge;
  - d: reactant diameter, Å.

  The earlier runs pooled at three states, and the validation runs of SM Section S5, carry other prefixes (for example `lx15_`, lateral box ×1.5; `s6_`/`s9_`, box length 6H/9H). Which prefixes are pooled at each state is listed in `pilot/S4_analyse.py`.

  Each `.npz` holds:
  - the reactant-position grid `z` and the unbiased potential of mean force `W`;
  - the Wang–Landau bias `B`;
  - the salt and charge profiles `rho` and the mean potential `psi`;
  - the box (`H`, `L`, `npair`), the state (`sig`, `c`, `zt`, `dt`, `ds`), the sweep counts (`nsw`, `nwl`, `npre`) and the measured mid-box concentration `cmid`;
  - further arrays the analysis uses (potential moments `pm`, `pe`, `pl`, `ple`), which `prod5.py` writes and `S4_analyse.py` reads.
- `pilot/S3/` holds the theory outputs per state: `tierC_*` (test-charge NLPB, from `nlpb_mc.py`) and `tierB_*` (profile-evaluated MPB5).
- `pilot/*.py` holds the simulation engine (`edlmc2–5.py`, `prod5.py`), the analysis (`S4_analyse.py`, `S4_frumkin.py`, `even_part_stats.py`, `share_subgroups.py`, `pooled_vs_state_sd.py`, `far_field_odd.py`, `c3_profile_tail.py`, `lateral_r3_estimate.py`, `gc_profile_share.py`, `closed_form_*.py`), the checks added in 1.1 (`e2_linear.py`, `e2_compare.py`, `e2_extra.py`: exact linear-response z² term versus MPB5; `refit_subsets.py`: odd-|z| salt correction and low-wall-charge subsets; `c30_grid.py`, `c30_share.py`: weak-coupling c3 over the grid; `nlpb_trap_check.py`: NLPB charging-step error; `b4_profile_bias.py`: cavity bias in the z = 0 profiles; `fixedE_path.py`: Frumkin–Petrii slopes at fixed electrode potential), the NLPB solvers (`nlpb*.py`) and the figure and table builders (`make_figures.py`, `make_tables.py`, `make_graphical_abstract.py`). The full list is in `MANIFEST_scripts.txt`.
- `pilot/prescreen/` holds NLPB on analytic Gouy–Chapman profiles (`PRESCREEN.md`, `gc_*.txt`).
- `outputs/` holds the text outputs that the paper's numbers are quoted from (`S4_RESULTS.md`, `S4_FRUMKIN.md`, `*_2026-12-08*.txt`, and the 1.1 checks `*_2026-12-09.txt`).
- `SHA256SUMS` holds a checksum for every file.

## Reproducing the paper's numbers and figures
Python 3.12 with numpy 2.5, numba 0.68, scipy 1.18 and matplotlib 3.11. Run the commands from `pilot/`:

    python S4_analyse.py        # per-state fits and shares; writes S4_RESULTS.md and S4_states.pkl (a copy is included)
    python S4_frumkin.py        # kinetic factors, Frumkin–Petrii slopes; writes S4_FRUMKIN.md
    python make_tables.py       # Table 1 and the Supplementary Material (../manuscript/)
    python make_figures.py      # Figures 2–6 (../figures/fig1–fig5)
    # Figure 1 (model): configurations, then the OVITO render (OVITO 3.17 Python module, e.g. pip install ovito)
    python snapshot.py 11 4000  # writes snapshots/snapshot_attr.npz, snapshot_rep.npz (copies included)
    python make_snapshot_figure.py   # ../figures/fig0_model_snapshot.pdf
    python make_graphical_abstract.py
    # checks added in 1.1 (outputs in ../outputs/*_2026-12-09.txt)
    python e2_linear.py > e2_linear.txt && python e2_compare.py e2_linear.txt && python e2_extra.py e2_linear.txt
    python refit_subsets.py; python c30_grid.py > c30_grid.txt && python c30_share.py c30_grid.txt
    python nlpb_trap_check.py lz6 8.4 0.1 0.1; python fixedE_path.py
    python b4_profile_bias.py S2 8.4 0.15 0.6     # likewise for the other states in outputs/b4_profile_bias_2026-12-09.txt

To run new simulations, use `prod5.py` (the parameters are in SM Table S4). Each run builds its own Wang–Landau bias, then freezes it for production.
