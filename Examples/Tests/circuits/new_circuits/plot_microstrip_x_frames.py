#!/usr/bin/env python3
"""
Frame-by-frame visualization of the x-directed thin-film microstrip runs
(inputs_microstrip_x_pec_50ohm and inputs_microstrip_x_thinfilm).

Reads AMReX plotfiles directly with numpy (no yt needed), including plotfiles
restricted with plt.diag_lo/diag_hi, and writes one PNG per plotfile. Each frame
shows, for each run:
  - top view (x-y plane) of the field at mid-substrate height, with the strip and
    ground-plane outlines
  - side view (x-z plane) of the field through the strip center (y = 0)
and, at the bottom, the line voltage V(x) = -int Ez dz across the substrate
(ground-plane top to strip bottom) under the strip center for every run, so
absorbed vs reflected pulses are easy to compare.

The geometry (strip, ground plane, substrate) is read from the run's
warpx_used_inputs (next to the diags directory), since PEC sheets do not show up
in any plotted field; use --inputs to point at another inputs file.

Give one diags directory, or two to compare (e.g. resistors on vs off):

  python plot_microstrip_x_frames.py run_R/diags --out frames_R
  python plot_microstrip_x_frames.py run_R/diags run_open/diags \
      --labels "matched loads" "open ends" --out frames_compare

Frames from different runs are matched by plotfile index, so use the same
plt.intervals in both runs. Make a movie afterwards with e.g.
  ffmpeg -framerate 10 -i frames_compare/frame_%05d.png -pix_fmt yuv420p movie.mp4

Options:
  --field F     field to show in the maps (default Ez; any plotted field works)
  --vmax V      fixed color limit for the maps (default: 99.9th percentile of
                |field| over all frames and runs)
  --zslice Z    height of the top-view slice in um (default: mid-substrate)
  --xlim A B    x range to show in um (default: the whole plotfile)
  --inputs F    inputs file for the geometry (default: <run>/warpx_used_inputs)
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
        # the index box need not start at 0 (plotfiles restricted with diag_lo/diag_hi)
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
# geometry from the run's warpx_used_inputs
# ----------------------------------------------------------------------------
def read_constants(path):
    """my_constants.NAME = <number> entries of an inputs file (expressions are skipped)."""
    consts = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*my_constants\.(\w+)\s*=\s*([-+.\deE]+)\s*(#.*)?$", line)
            if m:
                try:
                    consts[m.group(1)] = float(m.group(2))
                except ValueError:
                    pass
    return consts


def find_inputs(diags):
    """warpx_used_inputs written by the run, next to (or inside) the diags directory."""
    for d in (os.path.dirname(os.path.abspath(diags)), os.path.abspath(diags)):
        fn = os.path.join(d, "warpx_used_inputs")
        if os.path.isfile(fn):
            return fn
    raise SystemExit(f"no warpx_used_inputs found next to {diags}; pass the inputs file with --inputs")


class Geometry:
    """Strip, ground plane and substrate boxes from the inputs (inputs_microstrip_x_*).

    z = 0 is the top of the ground plane. Conductor thicknesses t_strip / t_gnd are
    0 (PEC sheets) when the inputs file does not define them.
    Box attributes are ((x0, x1), (y0, y1), (z0, z1)) in m.
    """

    def __init__(self, inputs):
        c = read_constants(inputs)
        need = ["L_line", "w_strip", "h_sub", "L_gnd", "W_gnd"]
        missing = [k for k in need if k not in c]
        if missing:
            raise SystemExit(f"{inputs} does not set {missing} as plain numbers")
        self.inputs = inputs
        self.L_line, self.w_strip, self.h_sub = c["L_line"], c["w_strip"], c["h_sub"]
        self.t_strip, self.t_gnd = c.get("t_strip", 0.0), c.get("t_gnd", 0.0)
        self.L_gnd, self.W_gnd = c["L_gnd"], c["W_gnd"]
        self.strip = ((-self.L_line / 2, self.L_line / 2), (-self.w_strip / 2, self.w_strip / 2),
                      (self.h_sub, self.h_sub + self.t_strip))
        self.ground = ((-self.L_gnd / 2, self.L_gnd / 2), (-self.W_gnd / 2, self.W_gnd / 2), (-self.t_gnd, 0.0))
        self.substrate = ((-self.L_gnd / 2, self.L_gnd / 2), (-self.W_gnd / 2, self.W_gnd / 2), (0.0, self.h_sub))
        self.x_strip = self.strip[0]

    def k_sub(self, pf):
        """z cell indices of the substrate (ground top to strip bottom)."""
        z = pf.centers(2)
        return np.where((z > 0.0) & (z < self.h_sub))[0]

    def describe(self):
        um = 1e6
        kind = "PEC sheets" if self.t_strip == 0 and self.t_gnd == 0 else \
            f"metal t_strip = {self.t_strip * um:.3f} um, t_gnd = {self.t_gnd * um:.3f} um"
        return (f"geometry from {self.inputs}:\n  strip {self.L_line * um:.1f} x {self.w_strip * um:.2f} um, "
                f"ground {self.L_gnd * um:.1f} x {self.W_gnd * um:.2f} um, substrate h = {self.h_sub * um:.3f} um, {kind}")

    def draw(self, ax, plane, s=None, um=1e6):
        """Outline the blocks on a plane 'xy', 'xz' or 'yz' (axes in that order).
        s = position along the plane normal (m): a block is drawn only where the plane
        cuts it (within half a cell is the caller's job); s = None draws footprints."""
        ia, ib = "xyz".index(plane[0]), "xyz".index(plane[1])
        inn = 3 - ia - ib
        for box, style in [(self.substrate, dict(color="0.55", lw=0.7, ls=":")),
                           (self.ground, dict(color="0.25", lw=1.0, ls="--")),
                           (self.strip, dict(color="k", lw=1.2, ls="-"))]:
            if s is not None and not (box[inn][0] - 1e-12 <= s <= box[inn][1] + 1e-12):
                continue
            (a0, a1), (b0, b1) = box[ia], box[ib]
            ax.plot(np.array([a0, a1, a1, a0, a0]) * um, np.array([b0, b0, b1, b1, b0]) * um, **style)


def center_cells(pf, d, pos=0.0):
    """Cell indices along d nearest pos: 1 cell, or the 2 cells straddling a node."""
    c = pf.centers(d)
    dist = np.abs(c - pos)
    return np.where(dist <= dist.min() + 1e-6 * pf.dx[d])[0]


def extract(pf, field, k_slice, jc, geo):
    """Slices for one frame: top view (nx, ny), side view (nx, nz), V(x) (nx)."""
    F = pf.get(field)
    top = F[:, :, k_slice]
    side = F[:, jc, :].mean(axis=1)
    Ez = F if field == "Ez" else pf.get("Ez")
    V = -Ez[:, jc][:, :, geo.k_sub(pf)].mean(axis=1).sum(axis=1) * pf.dx[2]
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
    ap.add_argument("--xlim", nargs=2, type=float, help="x range in um")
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
    geo = Geometry(args.inputs or find_inputs(runs[0]))
    um = 1e6
    z = pf0.centers(2)
    z_top_view = args.zslice * 1e-6 if args.zslice is not None else 0.5 * geo.h_sub
    k_slice = int(np.argmin(abs(z - z_top_view)))
    jc = center_cells(pf0, 1, 0.0)
    x, y = pf0.centers(0) * um, pf0.centers(1) * um
    ext_top = [pf0.prob_lo[0] * um, pf0.prob_hi[0] * um, pf0.prob_lo[1] * um, pf0.prob_hi[1] * um]
    ext_side = [pf0.prob_lo[0] * um, pf0.prob_hi[0] * um, pf0.prob_lo[2] * um, pf0.prob_hi[2] * um]
    xlim = args.xlim or ext_top[:2]
    print(geo.describe())
    print(f"top view at z = {z[k_slice] * um:.3f} um, side view at y = {pf0.centers(1)[jc].mean() * um:.3f} um")

    # pass 1: read everything we need (slices are small)
    frames = []
    for j in range(nframes):
        row = []
        for p in pflists:
            pf = Plotfile(p[j])
            row.append((pf.time, pf.step) + extract(pf, args.field, k_slice, jc, geo))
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
    ratios = sum([[1.3, 0.9] for _ in range(nr)], []) + [1.3]
    fig = plt.figure(figsize=(12, 1.6 + 2.0 * nr + 1.6))
    gs = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, width_ratios=[1, 0.015], hspace=0.5, wspace=0.02)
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
            im = at.imshow(top.T, origin="lower", extent=ext_top, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            geo.draw(at, "xy")
            at.set_ylabel("y (um)")
            at.set_title(f"{labels[r]}: {args.field}, top view at z = {z[k_slice] * um:.2f} um   "
                         f"(t = {t * 1e12:.3f} ps, step {step})   [solid: strip, dashed: ground, dotted: SiO2]",
                         fontsize=10, loc="left")
            as_.imshow(side.T, origin="lower", extent=ext_side, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            geo.draw(as_, "xz", 0.0)
            as_.set_ylabel("z (um)")
            as_.set_title(f"{labels[r]}: side view at y = 0", fontsize=10, loc="left")
            axes[-1].plot(x, V * 1e3, styles[r], color=f"C{r}", lw=1.6, label=labels[r])
        av = axes[-1]
        for xe in geo.x_strip:
            av.axvline(xe * um, color="0.5", lw=0.8)
        av.axvline(0.0, color="0.5", lw=0.8, ls=":")
        av.axhline(0.0, color="0.7", lw=0.5)
        av.set_ylim(-Vmax * 1e3, Vmax * 1e3)
        av.set_xlim(xlim)
        av.set_xlabel("x (um)    [solid gray: strip ends / resistors, dotted: source]")
        av.set_ylabel("V (mV)")
        av.set_title("line voltage under strip center, V = -int Ez dz (ground to strip)", fontsize=10, loc="right")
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
