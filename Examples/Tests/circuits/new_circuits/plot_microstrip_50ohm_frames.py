#!/usr/bin/env python3
"""
Frame-by-frame visualization of the microstrip runs (inputs_microstrip_50ohm).

Reads AMReX plotfiles directly with numpy (no yt needed) and writes one PNG per
plotfile. Each frame shows, for each run:
  - top view (y-x plane) of the field at mid-substrate height, with the strip outline
  - side view (y-z plane) of the field through the strip center (x = 0)
and, at the bottom, the line voltage V(y) = -int_0^h Ez dz under the strip
center for every run, so absorbed vs reflected pulses are easy to compare.

Give one diags directory, or two to compare (e.g. resistors on vs off):

  python plot_microstrip_50ohm_frames.py run_R50/diags --out frames_R50
  python plot_microstrip_50ohm_frames.py run_R50/diags run_open/diags \
      --labels "50 ohm loads" "open ends" --out frames_compare

Frames from different runs are matched by plotfile index, so use the same
plt.intervals in both runs. Make a movie afterwards with e.g.
  ffmpeg -framerate 10 -i frames_compare/frame_%05d.png -pix_fmt yuv420p movie.mp4

Options:
  --field F     field to show in the maps (default Ez; any plotted field works)
  --vmax V      fixed color limit for the maps (default: 99.9th percentile of
                |field| over all frames and runs)
  --zslice Z    height of the top-view slice in um (default: mid-substrate)
  --every N     use every N-th plotfile
"""
import argparse
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# minimal AMReX plotfile reader (single level, cell-centered data)
# ----------------------------------------------------------------------------
class Plotfile:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "Header")) as f:
            lines = [l.rstrip("\n") for l in f]
        ncomp = int(lines[1])
        self.names = lines[2:2 + ncomp]
        i = 2 + ncomp
        self.ndim = int(lines[i]); i += 1
        self.time = float(lines[i]); i += 1
        i += 1  # finest level
        self.prob_lo = np.array(lines[i].split(), float); i += 1
        self.prob_hi = np.array(lines[i].split(), float); i += 1
        i += 1  # refinement ratios (empty for one level)
        dlo, dhi = re.findall(r"\(([-\d,]+)\)", lines[i])[:2]; i += 1
        # the index box need not start at 0 (e.g. plotfiles restricted with diag_lo/diag_hi)
        self.ilo = np.array(dlo.split(","), int)
        self.n = np.array(dhi.split(","), int) - self.ilo + 1
        self.step = int(lines[i].split()[0]); i += 1
        self.dx = np.array(lines[i].split(), float)

        with open(os.path.join(path, "Level_0", "Cell_H")) as f:
            cell_h = f.read()
        self.boxes = [(np.array(lo.split(","), int), np.array(hi.split(","), int))
                      for lo, hi, _ in re.findall(r"\(\(([-\d,]+)\) \(([-\d,]+)\) \(([-\d,]+)\)\)", cell_h)]
        self.fabs = re.findall(r"FabOnDisk: (\S+) (\d+)", cell_h)

    def get(self, name):
        """Return the full 3D array (nx, ny, nz) of one component."""
        c = self.names.index(name)
        out = np.empty(tuple(self.n), dtype=np.float64)
        for (lo, hi), (fname, off) in zip(self.boxes, self.fabs):
            shape = hi - lo + 1
            ncell = int(np.prod(shape))
            fn = os.path.join(self.path, "Level_0", fname)
            with open(fn, "rb") as f:
                f.seek(int(off))
                header = f.readline().decode()
                order = re.search(r"\(8, \(([\d ]+)\)\)\)", header).group(1).split()
                dtype = "<f8" if order[0] == "8" else ">f8"
                f.seek(c * ncell * 8, 1)
                data = np.fromfile(f, dtype=dtype, count=ncell)
            lo, hi = lo - self.ilo, hi - self.ilo
            out[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = data.reshape(shape, order="F")
        return out

    def centers(self, d):
        return self.prob_lo[d] + (np.arange(self.n[d]) + 0.5) * self.dx[d]


def list_plotfiles(diags):
    pfs = sorted(p for p in glob.glob(os.path.join(diags, "plt*")) if os.path.isfile(os.path.join(p, "Header")))
    if not pfs:
        raise SystemExit(f"no plotfiles found in {diags}")
    return pfs


# ----------------------------------------------------------------------------
# geometry from the sigma field: strip footprint and substrate height
# ----------------------------------------------------------------------------
def strip_geometry(pf):
    if "sigma" not in pf.names:
        raise SystemExit("sigma is not in the plotfile; add it to plt.fields_to_plot")
    sig = pf.get("sigma")
    mask = sig > 0.5 * sig.max()
    ks = np.where(mask.any(axis=(0, 1)))[0]
    k_strip = ks.min()                             # first cell of the strip
    h_sub = pf.prob_lo[2] + k_strip * pf.dx[2]     # bottom of strip = top of substrate
    return mask.any(axis=2), mask[mask.shape[0] // 2 - 1:mask.shape[0] // 2 + 1].any(axis=0), k_strip, h_sub


def extract(pf, field, k_slice, k_strip):
    """Slices for one frame: top view (nx, ny), side view (ny, nz), V(y) (ny)."""
    nx = pf.n[0]
    ic = slice(nx // 2 - 1, nx // 2 + 1)           # the two cells straddling x = 0
    F = pf.get(field)
    top = F[:, :, k_slice]
    side = F[ic].mean(axis=0)
    Ez = F if field == "Ez" else pf.get("Ez")
    V = -Ez[ic, :, :k_strip].mean(axis=0).sum(axis=1) * pf.dx[2]
    return top, side, V


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diags", nargs="+", help="one or two diags directories containing plt* plotfiles")
    ap.add_argument("--labels", nargs="+", help="a label per run")
    ap.add_argument("--field", default="Ez")
    ap.add_argument("--out", default="frames")
    ap.add_argument("--vmax", type=float)
    ap.add_argument("--zslice", type=float, help="top-view slice height in um")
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
    strip_xy, strip_yz, k_strip, h_sub = strip_geometry(pf0)
    z = pf0.centers(2)
    k_slice = int(np.argmin(abs(z - (args.zslice * 1e-6 if args.zslice is not None else 0.5 * h_sub))))
    um = 1e6
    ext_top = [pf0.prob_lo[1] * um, pf0.prob_hi[1] * um, pf0.prob_lo[0] * um, pf0.prob_hi[0] * um]
    ext_side = [pf0.prob_lo[1] * um, pf0.prob_hi[1] * um, pf0.prob_lo[2] * um, pf0.prob_hi[2] * um]
    y = pf0.centers(1) * um
    ys_strip = y[strip_xy.any(axis=0)]
    y_ends = (ys_strip.min() - 0.5 * pf0.dx[1] * um, ys_strip.max() + 0.5 * pf0.dx[1] * um)
    print(f"strip: y = [{y_ends[0]:.1f}, {y_ends[1]:.1f}] um, substrate h = {h_sub * um:.2f} um, "
          f"top view at z = {z[k_slice] * um:.2f} um")

    # pass 1: read everything we need (slices are small)
    frames = []
    for j in range(nframes):
        row = []
        for p in pflists:
            pf = Plotfile(p[j])
            row.append((pf.time, pf.step) + extract(pf, args.field, k_slice, k_strip))
        frames.append(row)
        print(f"read {j + 1}/{nframes}: " + ", ".join(os.path.basename(p[j]) for p in pflists), end="\r")
    print()

    vmax = args.vmax or max(np.percentile(np.abs(np.concatenate([f[2].ravel(), f[3].ravel()])), 99.9)
                            for row in frames for f in row) or 1.0
    Vmax = 1.1 * max(np.abs(f[4]).max() for row in frames for f in row) or 1.0
    units = {"E": "V/m", "B": "T"}.get(args.field[0], "")

    # pass 2: draw
    os.makedirs(args.out, exist_ok=True)
    nr = len(runs)
    ratios = sum([[1.4, 0.9] for _ in range(nr)], []) + [1.3]
    fig = plt.figure(figsize=(11, 1.6 + 2.0 * nr + 1.6))
    gs = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, width_ratios=[1, 0.015], hspace=0.45, wspace=0.02)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(len(ratios))]
    for a in axes[1:]:
        a.sharex(axes[0])
    cax = fig.add_subplot(gs[:2 * nr, 1])
    styles = ["-", "--"]

    for j, row in enumerate(frames):
        for a in axes:
            a.clear()
        for r, (t, step, top, side, V) in enumerate(row):
            at, as_ = axes[2 * r], axes[2 * r + 1]
            im = at.imshow(top, origin="lower", extent=ext_top, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            at.contour(y, pf0.centers(0) * um, strip_xy.astype(float), levels=[0.5], colors="k", linewidths=0.8)
            at.set_ylabel("x (um)")
            at.set_title(f"{labels[r]}: {args.field}, top view at z = {z[k_slice] * um:.1f} um   "
                         f"(t = {t * 1e12:.2f} ps, step {step})", fontsize=10, loc="left")
            as_.imshow(side.T, origin="lower", extent=ext_side, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            as_.contour(y, z * um, strip_yz.T.astype(float), levels=[0.5], colors="k", linewidths=0.8)
            as_.axhline(h_sub * um, color="0.4", lw=0.6, ls=":")
            as_.set_ylabel("z (um)")
            as_.set_title(f"{labels[r]}: side view at x = 0", fontsize=10, loc="left")
            axes[-1].plot(y, V * 1e3, styles[r], color=f"C{r}", lw=1.6, label=labels[r])
        av = axes[-1]
        for ye in y_ends:
            av.axvline(ye, color="0.5", lw=0.8)
        av.axvline(0.0, color="0.5", lw=0.8, ls=":")
        av.axhline(0.0, color="0.7", lw=0.5)
        av.set_ylim(-Vmax * 1e3, Vmax * 1e3)
        av.set_xlim(ext_top[0], ext_top[1])
        av.set_xlabel("y (um)    [solid gray: strip ends / resistors, dotted: source]")
        av.set_ylabel("V (mV)")
        av.set_title("line voltage under strip center, V = -int Ez dz", fontsize=10, loc="right")
        if nr > 1:
            av.legend(loc="upper right", fontsize=9)
        for a in axes[:-1]:
            plt.setp(a.get_xticklabels(), visible=False)
        fig.colorbar(im, cax=cax, label=f"{args.field} ({units})" if units else args.field)
        fn = os.path.join(args.out, f"frame_{j:05d}.png")
        fig.savefig(fn, dpi=args.dpi, bbox_inches="tight")
        print(f"wrote {fn}", end="\r")
    print(f"\nwrote {nframes} frames to {args.out}/  (color limit {vmax:.3g}, |V| limit {Vmax * 1e3:.3g} mV)")


if __name__ == "__main__":
    main()
