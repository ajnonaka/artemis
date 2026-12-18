#!/usr/bin/env python3
"""
Frame-by-frame E and B vector plots for the x-directed microstrip runs
(inputs_microstrip_x_pec_50ohm and inputs_microstrip_x_thinfilm).

Companion to plot_microstrip_x_frames.py (same command line; it imports that
script's plotfile reader and geometry, so keep both files in the same directory).
For each plotfile it writes one PNG with, for each run, an E panel and a B panel:
arrows = in-plane components of the field, color = |field| (all 3 components).
The geometry is read from the run's warpx_used_inputs (or --inputs).

Default plane is the line cross-section (y-z) at x = half way between the
source and the +x strip end, where the quasi-TEM fields lie: E from strip to
ground, B circling the strip.

  python plot_microstrip_x_vectors.py run_R/diags --out vec_R
  python plot_microstrip_x_vectors.py run_R/diags run_open/diags \
      --labels "matched loads" "open ends" --out vec_compare

Options:
  --plane yz|xz|xy  slice plane (default yz). xz = side view through y = 0,
                    xy = top view at mid-substrate height
  --slice S         position of the slice along the normal axis, in um
                    (default: x = half the strip half-length for yz, y = 0 for xz,
                    mid-substrate for xy)
  --hlim A B        horizontal axis limits in um (zoom; default for yz: the ground
                    plane +/- 2 um)
  --vlim A B        vertical axis limits in um (zoom)
  --narrows N       approximate number of arrows across the horizontal axis (default 28)
  --inputs F        inputs file for the geometry (default: <run>/warpx_used_inputs)
  --every N         use every N-th plotfile
Arrow lengths and colors use one fixed scale per field over all frames and runs,
so frames can be compared directly.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_microstrip_x_frames import Plotfile, list_plotfiles, Geometry, find_inputs

AXES = {"x": 0, "y": 1, "z": 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diags", nargs="+", help="one or two diags directories containing plt* plotfiles")
    ap.add_argument("--labels", nargs="+", help="a label per run")
    ap.add_argument("--out", default="vectors")
    ap.add_argument("--plane", default="yz", choices=["yz", "xz", "xy"])
    ap.add_argument("--slice", type=float, help="slice position along the plane normal, in um")
    ap.add_argument("--hlim", nargs=2, type=float)
    ap.add_argument("--vlim", nargs=2, type=float)
    ap.add_argument("--narrows", type=int, default=28)
    ap.add_argument("--inputs", help="inputs file of the run (default: warpx_used_inputs next to the first diags)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()

    runs = args.diags
    if len(runs) > 2:
        raise SystemExit("give one or two diags directories")
    labels = args.labels or [os.path.basename(os.path.dirname(os.path.abspath(r))) or r for r in runs]
    pflists = [list_plotfiles(r)[::args.every] for r in runs]
    nframes = min(len(p) for p in pflists)
    if len(runs) == 2 and len(pflists[0]) != len(pflists[1]):
        print(f"note: runs have {len(pflists[0])} and {len(pflists[1])} plotfiles; using the first {nframes}")

    pf0 = Plotfile(pflists[0][0])
    for c in ["Ex", "Ey", "Ez", "Bx", "By", "Bz"]:
        if c not in pf0.names:
            raise SystemExit(f"{c} is not in the plotfile; add it to plt.fields_to_plot")
    um = 1e6
    geo = Geometry(args.inputs or find_inputs(runs[0]))
    print(geo.describe())

    # plane: horizontal axis a, vertical axis b, normal axis n
    a_name, b_name = args.plane[0], args.plane[1]
    n_name = ({"x", "y", "z"} - {a_name, b_name}).pop()
    ia, ib, inn = AXES[a_name], AXES[b_name], AXES[n_name]
    default_slice = {"x": 0.5 * geo.x_strip[1], "y": 0.0, "z": 0.5 * geo.h_sub}[n_name]
    s_pos = args.slice * 1e-6 if args.slice is not None else default_slice
    cn = pf0.centers(inn)
    d = np.abs(cn - s_pos)
    ks = np.where(d <= d.min() + 1e-6 * pf0.dx[inn])[0]   # 1 cell, or the 2 cells straddling a node
    s_used = cn[ks].mean()
    ca, cb = pf0.centers(ia) * um, pf0.centers(ib) * um
    print(f"plane {args.plane} at {n_name} = {s_used * um:.3f} um")

    def cut(F):
        """2D slice of a 3D array on the chosen plane, indexed [a, b]."""
        sl = np.take(F, ks, axis=inn).mean(axis=inn)
        return sl if ia < ib else sl.T

    comp = {"x": 0, "y": 1, "z": 2}

    # pass 1: read the slices
    frames = []
    for j in range(nframes):
        row = []
        for p in pflists:
            pf = Plotfile(p[j])
            f = {}
            for F in "EB":
                c3 = [cut(pf.get(F + ax)) for ax in "xyz"]
                f[F] = (c3[comp[a_name]], c3[comp[b_name]], np.sqrt(c3[0] ** 2 + c3[1] ** 2 + c3[2] ** 2))
            row.append((pf.time, pf.step, f))
        frames.append(row)
        print(f"read {j + 1}/{nframes}", end="\r")
    print()

    # window and arrow grid
    full_a = [ca[0] - 0.5 * pf0.dx[ia] * um, ca[-1] + 0.5 * pf0.dx[ia] * um]
    full_b = [cb[0] - 0.5 * pf0.dx[ib] * um, cb[-1] + 0.5 * pf0.dx[ib] * um]
    if args.hlim:
        hlim = args.hlim
    elif args.plane == "yz":
        hw = (0.5 * geo.W_gnd + 2e-6) * um
        hlim = [max(-hw, full_a[0]), min(hw, full_a[1])]
    else:
        hlim = full_a
    vlim = args.vlim or full_b
    ina = (ca >= hlim[0]) & (ca <= hlim[1])
    inb = (cb >= vlim[0]) & (cb <= vlim[1])
    stride = max(1, int(round(ina.sum() / args.narrows)))
    stride_b = max(1, min(stride, int(inb.sum() // 10)))      # at least ~10 arrow rows
    ja = np.where(ina)[0][stride // 2::stride]
    jb = np.where(inb)[0][stride_b // 2::stride_b]
    A, Bg = np.meshgrid(ca[ja], cb[jb], indexing="ij")
    spacing = min(stride * pf0.dx[ia], stride_b * pf0.dx[ib]) * um   # longest arrow ~ smaller spacing

    # fixed scales per field over all frames/runs (99.5th percentile inside the window)
    vmax, ascale = {}, {}
    for F in "EB":
        mags = np.concatenate([r[2][F][2][np.ix_(ina, inb)].ravel() for row in frames for r in row])
        vmax[F] = np.percentile(mags, 99.5) or 1.0
        inplane = np.concatenate([np.hypot(r[2][F][0], r[2][F][1])[np.ix_(ja, jb)].ravel() for row in frames for r in row])
        ascale[F] = (np.percentile(inplane, 99.5) or 1.0) / (1.1 * spacing)   # field per um of arrow
    units = {"E": "V/m", "B": "T"}

    # pass 2: draw
    os.makedirs(args.out, exist_ok=True)
    nr = len(runs)
    wide = (hlim[1] - hlim[0]) / (vlim[1] - vlim[0])
    if wide < 3:      # compact planes: E and B side by side
        nrows, ncols = nr, 2
        panel_w = 5.6
        figsize = (2 * panel_w + 1.2, nr * (panel_w / wide + 0.9))
    else:             # long planes (x-z, x-y, or a wide y-z window): E above B
        nrows, ncols = 2 * nr, 1
        panel_w = 11
        figsize = (panel_w + 1.2, 2 * nr * (max(panel_w / wide, 1.2) + 0.8))
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axs = axs.ravel()
    cbs = [None] * len(axs)

    for j, row in enumerate(frames):
        for r, (t, step, f) in enumerate(row):
            for q, F in enumerate("EB"):
                k = 2 * r + q
                ax = axs[k]
                ax.clear()
                fa, fb, mag = f[F]
                im = ax.pcolormesh(ca, cb, mag.T, cmap="viridis", vmin=0, vmax=vmax[F], shading="nearest")
                ax.quiver(A, Bg, fa[np.ix_(ja, jb)] / ascale[F], fb[np.ix_(ja, jb)] / ascale[F],
                          angles="xy", scale_units="xy", scale=1, color="w", width=0.0025,
                          headwidth=3.5, headlength=4, headaxislength=3.5, minlength=0)
                geo.draw(ax, args.plane, None if args.plane == "xy" else s_used)
                for ln in ax.lines:   # outlines in a color visible on viridis
                    ln.set_color("#ff6060" if ln.get_linestyle() == "-" else "#ffb0b0")
                ax.set_xlim(hlim)
                ax.set_ylim(vlim)
                ax.set_aspect("equal" if wide < 3 else "auto")
                ax.set_xlabel(f"{a_name} (um)")
                ax.set_ylabel(f"{b_name} (um)")
                ax.set_title(f"{labels[r]}: {F} ({F}{a_name}, {F}{b_name} arrows; |{F}| color)\n"
                             f"{n_name} = {s_used * um:.2f} um, t = {t * 1e12:.3f} ps, step {step}",
                             fontsize=9, loc="left")
                if cbs[k] is None:
                    cbs[k] = fig.colorbar(im, ax=ax, label=f"|{F}| ({units[F]})", shrink=0.9, pad=0.02)
                else:
                    cbs[k].update_normal(im)
        if j == 0:
            fig.tight_layout()
        fn = os.path.join(args.out, f"frame_{j:05d}.png")
        fig.savefig(fn, dpi=args.dpi)
        print(f"wrote {fn}", end="\r")
    print(f"\nwrote {nframes} frames to {args.out}/  "
          f"(|E| color limit {vmax['E']:.3g} V/m, |B| color limit {vmax['B']:.3g} T, arrows every {stride} x {stride_b} cells)")


if __name__ == "__main__":
    main()
