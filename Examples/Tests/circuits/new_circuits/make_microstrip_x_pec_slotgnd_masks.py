#!/usr/bin/env python3
"""
Write the numpy PEC-mask layers for inputs_microstrip_x_pec_slotgnd and
inputs_microstrip_x_pec_slotgnd_ramp.

Three files (float64, shape (n_cellx, n_celly, 1), 1 = metal cell); --prefix changes
the start of the names:
  microstrip_x_pec_slotgnd_ground_slotted.npy  ground plane with slots under the strip
  microstrip_x_pec_slotgnd_ground_solid.npy    same ground plane, no slots (for comparison)
  microstrip_x_pec_slotgnd_strip.npy           signal line

With algo.use_PEC_mask = 1 the code reads each layer once at startup and makes
every Ex and Ey edge that touches a metal cell (on the node plane at the bottom
of z-cell npy_k_index) a PEC edge, so metal shapes and slots end exactly on grid
nodes. The array x/y sizes must equal n_cellx/n_celly of the run.

All dimensions are read from the inputs file (plain-number my_constants), so the
masks always match it:

  python make_microstrip_x_pec_slotgnd_masks.py inputs_microstrip_x_pec_slotgnd
  python make_microstrip_x_pec_slotgnd_masks.py inputs_microstrip_x_pec_slotgnd_ramp \
      --prefix microstrip_x_pec_slotgnd_ramp

Override constants (they must also be overridden on the run's command line), e.g.
for a short test:
  python make_microstrip_x_pec_slotgnd_masks.py inputs_microstrip_x_pec_slotgnd \
      --set L_line=10.e-6 L_gnd=10.e-6 buf_x=2.e-6 n_cellx=280 --outdir test_run

Slot pattern (in the ground plane, directly under the strip):
  slots w_slot wide (in x) on a pitch_slot pitch, W_slot_y long (in y, centered),
  placed symmetrically about the line center x = 0 (a metal bar is centered on
  x = 0); only slots that lie entirely within |x| <= L_line/2 - x_slot_margin.
"""
import argparse
import os
import re

import numpy as np


def read_constants(path):
    consts = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*my_constants\.(\w+)\s*=\s*([-+.\deE]+)\s*(#.*)?$", line)
            if m:
                consts[m.group(1)] = float(m.group(2))
    return consts


def read_k_indices(path):
    ks = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*macroscopic\.(npy_k_index2?)\s*=\s*(\d+)", line)
            if m:
                ks[m.group(1)] = int(m.group(2))
    return ks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", help="inputs file (inputs_microstrip_x_pec_slotgnd or ..._ramp)")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="override my_constants")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--prefix", default="microstrip_x_pec_slotgnd", help="output file name prefix")
    args = ap.parse_args()

    c = read_constants(args.inputs)
    for kv in args.set:
        k, v = kv.split("=")
        c[k] = float(v)
    need = ["n_cellx", "n_celly", "n_cellz", "buf_x", "buf_y", "buf_z", "pad_z", "L_line", "w_strip",
            "h_sub", "L_gnd", "W_gnd", "w_slot", "pitch_slot", "W_slot_y", "x_slot_margin"]
    missing = [k for k in need if k not in c]
    if missing:
        raise SystemExit(f"missing plain-number my_constants: {missing}")

    nx, ny, nz = int(c["n_cellx"]), int(c["n_celly"]), int(c["n_cellz"])
    Lx = c["L_line"] + 2 * c["buf_x"]
    Ly = c["W_gnd"] + 2 * c["buf_y"]
    z_lo = -c["buf_z"]
    Lz = c["h_sub"] + 2 * c["buf_z"] + c["pad_z"]
    dx, dy, dz = Lx / nx, Ly / ny, Lz / nz
    x = -Lx / 2 + (np.arange(nx) + 0.5) * dx           # cell centers
    y = -Ly / 2 + (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    def on_node(v, d, x0):
        r = (v - x0) / d
        return abs(r - round(r)) < 1e-6

    # every shape edge must sit on a grid node
    for name, v, d, x0 in [("L_line/2", c["L_line"] / 2, dx, -Lx / 2), ("L_gnd/2", c["L_gnd"] / 2, dx, -Lx / 2),
                           ("w_strip/2", c["w_strip"] / 2, dy, -Ly / 2), ("W_gnd/2", c["W_gnd"] / 2, dy, -Ly / 2),
                           ("W_slot_y/2", c["W_slot_y"] / 2, dy, -Ly / 2),
                           ("slot edge", 0.5 * c["pitch_slot"] - 0.5 * c["w_slot"], dx, -Lx / 2),
                           ("slot edge", 0.5 * c["pitch_slot"] + 0.5 * c["w_slot"], dx, -Lx / 2)]:
        if not on_node(v, d, x0):
            raise SystemExit(f"{name} = {v:.4g} m is not on a grid node (d = {d:.4g} m)")
    k_gnd = (0.0 - z_lo) / dz
    k_strip = (c["h_sub"] - z_lo) / dz
    for name, k in [("ground", k_gnd), ("strip", k_strip)]:
        if abs(k - round(k)) > 1e-6:
            raise SystemExit(f"the {name} plane is not on a z node (k = {k:.4f})")
    k_gnd, k_strip = int(round(k_gnd)), int(round(k_strip))

    tol = 1e-3 * dx
    ground = (np.abs(X) < c["L_gnd"] / 2) & (np.abs(Y) < c["W_gnd"] / 2)
    strip = (np.abs(X) < c["L_line"] / 2) & (np.abs(Y) < c["w_strip"] / 2)

    # slots: centers at (m + 1/2) * pitch, so a metal bar is centered on x = 0
    p, w = c["pitch_slot"], c["w_slot"]
    x_lim = c["L_line"] / 2 - c["x_slot_margin"]
    m = np.floor(X / p)
    xc = (m + 0.5) * p                                  # nearest slot center below/around each cell
    in_slot_x = (np.abs(X - xc) < w / 2) & (np.abs(xc) + w / 2 <= x_lim + tol)
    slot = in_slot_x & (np.abs(Y) < c["W_slot_y"] / 2)
    ground_slotted = ground & ~slot

    n_slots = int(np.sum(np.abs((np.arange(-10 ** 6, 10 ** 6) + 0.5) * p) + w / 2 <= x_lim + tol))
    span = (np.abs(x[in_slot_x.any(axis=1)]).max() + dx / 2) if in_slot_x.any() else 0.0

    os.makedirs(args.outdir, exist_ok=True)
    files = {
        args.prefix + "_ground_slotted.npy": ground_slotted,
        args.prefix + "_ground_solid.npy": ground,
        args.prefix + "_strip.npy": strip,
    }
    for fn, mask in files.items():
        np.save(os.path.join(args.outdir, fn), mask.astype(np.float64)[:, :, None])

    um, nm = 1e6, 1e9
    print(f"grid: {nx} x {ny} x {nz} cells, dx = {dx * nm:.1f} nm, dy = {dy * nm:.1f} nm, dz = {dz * nm:.1f} nm")
    print(f"ground plane z = 0      -> macroscopic.npy_k_index  = {k_gnd}")
    print(f"strip        z = {c['h_sub'] * um:.3f} um -> macroscopic.npy_k_index2 = {k_strip}")
    ks = read_k_indices(args.inputs)
    if ks and (ks.get("npy_k_index") != k_gnd or ks.get("npy_k_index2") != k_strip):
        print(f"WARNING: the inputs file has npy_k_index = {ks.get('npy_k_index')}, "
              f"npy_k_index2 = {ks.get('npy_k_index2')}; set them to {k_gnd} and {k_strip}")
    print(f"slots: {n_slots} slots, {w * nm:.0f} nm wide on a {p * nm:.0f} nm pitch, {c['W_slot_y'] * um:.2f} um long in y, "
          f"spanning |x| <= {span * um:.3f} um (unpatterned ends: {(c['L_line'] / 2 - span) * um:.3f} um)")
    print(f"metal cells: ground slotted {ground_slotted.sum()}, ground solid {ground.sum()}, strip {strip.sum()}")
    for fn in files:
        print("wrote", os.path.join(args.outdir, fn))


if __name__ == "__main__":
    main()
