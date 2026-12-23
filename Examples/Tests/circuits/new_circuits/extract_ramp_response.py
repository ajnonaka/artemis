#!/usr/bin/env python3
"""Single-frequency (e.g. 5 GHz) fields from a ramp-and-hold run of
inputs_microstrip_x_pec_slotgnd_ramp.

The problem is linear and time invariant, so for any probe P and the source
current I_src
    H(f) = P(f)/I_src(f) = FT[dP/dt](f) / FT[dI_src/dt](f)
Both derivatives are zero once the fields have settled, so the run only has to
cover the settling, not a period of f. Each transform is a direct sum at the one
frequency f (no FFT grid).

A source current I0*sin(2 pi f t) then gives  P(t) = I0*|H|*sin(2 pi f t + phase).
Printed amplitudes are peak values for I0 = --current. "drift" is how much the
trace still changes over the last 20% of the run, relative to its largest value;
it should be small for every component that matters.

Probe names give the nominal depth. Ez, Bx and By are stored half a cell higher
(dz/2 = 0.125 um); the CSV column depth_um is the actual depth of each value.
The CSV also records the frequency and the source current.

usage: python extract_ramp_response.py RUN_DIR [--freq 5e9] [--current 1e-3] [--csv out.csv]
"""
import argparse
import math
import os
import re

import numpy as np


def constants(path):
    """Evaluate the my_constants of a warpx_used_inputs file (last definition wins)."""
    raw, val = {}, {}
    with open(path) as fh:
        for line in fh:
            m = re.match(r"\s*my_constants\.(\w+)\s*=\s*(.*?)\s*(?:#.*)?$", line)
            if m:
                raw[m.group(1)] = m.group(2).strip('"').replace("^", "**")
    funcs = {"sqrt": math.sqrt, "exp": math.exp, "floor": math.floor, "abs": abs}
    while raw:
        done = []
        for k, e in raw.items():
            try:
                val[k] = float(eval(e, {"__builtins__": {}}, {**funcs, **val}))
                done.append(k)
            except NameError:
                pass
        if not done:
            raise SystemExit(f"cannot evaluate my_constants: {sorted(raw)}")
        for k in done:
            raw.pop(k)
    return val


def ft_deriv(t, p, f):
    """FT[dp/dt] at frequency f; exact for p linear between samples, p(0) = 0."""
    t = np.concatenate([[0.0], t[t > 0]])
    p = np.concatenate([[0.0], p[-(len(t) - 1):]])
    tm = 0.5 * (t[1:] + t[:-1])
    return np.sum(np.diff(p) * np.sinc(f * np.diff(t)) * np.exp(-2j * np.pi * f * tm))


def drift(t, p):
    big = np.max(np.abs(p))
    return np.ptp(p[t >= 0.8 * t[-1]]) / big if big > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--freq", type=float, default=5e9)
    ap.add_argument("--current", type=float, default=1e-3)
    ap.add_argument("--csv")
    a = ap.parse_args()

    c = constants(os.path.join(a.run_dir, "warpx_used_inputs"))
    dx, dy, dz = c["dx"], c["dy"], c["dz"]
    T = c["T_rise"]
    if a.freq > 0.5 / T:
        print(f"WARNING: the ramp has little content above {0.5/T/1e9:.0f} GHz")

    def load(name):
        return np.loadtxt(os.path.join(a.run_dir, "diags", "reducedfiles", name + ".txt"), ndmin=2)

    v = load("V_load")
    t = v[:, 1]
    if t[-1] <= T:
        raise SystemExit("the run stopped before the end of the ramp")
    i_src = c["I_src_amp"] * np.where(t < T, 0.5 * (1 - np.cos(np.pi * t / T)), 1.0)
    ref = ft_deriv(t, i_src, a.freq)
    v_load = -v[:, 4] / (dx * dy)
    Hv = ft_deriv(t, v_load, a.freq) / ref

    print(f"f = {a.freq/1e9:g} GHz, source current {a.current*1e3:g} mA peak, run {t[-1]*1e12:.2f} ps")
    print(f"load: V = {abs(Hv)*a.current*1e3:.4g} mV, I = {abs(Hv)*a.current/c['R_load']*1e3:.4g} mA, "
          f"drift {100*drift(t, v_load):.2g}%\n")

    # line parameters between the quarter points, from charge and flux conservation
    def current(p):
        g = lambda s, q: load(f"Iloop_{p}_{s}")[:, q]
        return ((g("bottom", 3) - g("top", 3)) / (dx * dz * c["mu_0"])
                + (g("yhi", 4) - g("ylo", 4)) / (dx * dy * c["mu_0"]))
    volt = lambda p: -load("V_" + p)[:, 4] / (dx * dy)
    w = 2 * np.pi * a.freq
    F = lambda p: ft_deriv(t, p, a.freq)
    ell = c["L_line"] / 2
    Cl = ((F(current("q1")) - F(current("q3"))) / (1j * w * ell * F(volt("mid")))).real
    Ll = ((F(volt("q1")) - F(volt("q3"))) / (1j * w * ell * F(current("mid")))).real
    if Cl > 0 and Ll > 0:
        print(f"line: C' = {Cl*1e12:.4g} pF/m, L' = {Ll*1e9:.4g} nH/m, "
              f"Z0 = {math.sqrt(Ll/Cl):.2f} ohm (R_load = {c['R_load']:g}), v = {1/math.sqrt(Ll*Cl):.3e} m/s\n")

    print(f"{'probe':15s}{'comp':5s}{'amplitude':>12s} {'unit':4s}{'phase(deg)':>11s}{'drift(%)':>10s}")
    rows, worst = [], 0.0
    for f_, unit in (("E", "V/m"), ("B", "T")):
        for kind in ("slot", "metal"):
            for d in ("0p5um", "1um", "2um", "4um"):
                name = f"{f_}_{kind}_{d}"
                nominal = float(d[:-2].replace("p", ".")) * 1e-6
                dat = load(name)
                P = dat[:, 2:5] / (dx * dy * dz)
                H = [ft_deriv(dat[:, 1], P[:, q], a.freq) / ref for q in range(3)]
                big = max(abs(h) for h in H)
                for q, ax in enumerate("xyz"):
                    dr = drift(dat[:, 1], P[:, q])
                    if abs(H[q]) > 0.05 * big:
                        worst = max(worst, dr)
                    r = (name, f_ + ax, abs(H[q]) * a.current, unit, np.degrees(np.angle(H[q])), 100 * dr,
                         1e6 * (nominal - (dz / 2 if f_ + ax in ("Ez", "Bx", "By") else 0.0)), a.freq, a.current)
                    rows.append(r)
                    print(f"{r[0]:15s}{r[1]:5s}{r[2]:12.4e} {r[3]:4s}{r[4]:11.2f}{r[5]:10.2g}")
    print(f"\nlargest drift among the significant components: {100*worst:.2g}%"
          + ("" if worst < 0.02 else "  -> NOT settled, increase my_constants.t_stop"))
    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("probe,component,amplitude_peak,unit,phase_deg,drift_percent,depth_um,freq_hz,current_a_peak\n")
            for r in rows:
                fh.write("%s,%s,%.8e,%s,%.4f,%.4g,%.4g,%.8g,%.8g\n" % r)


if __name__ == "__main__":
    main()
