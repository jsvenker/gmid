"""Example 6.9: sizing a transmission-gate switch (Figures 6.35 to 6.37).

Book: a transmission gate switches C = 1 pF and must settle to 0.1 % in half a period of a 100 MHz clock. The first-order
RC rule gives ron = 724 ohm. Step 1: choose the p/n width ratio k that minimizes the variation of ron over the input
range (k = 2.6 in 65 nm); step 2: scale both widths so that the peak of ron meets the requirement (ron,max = 380.7 ohm for
10 um devices, so Wn = 5.3 um and Wp = 13.7 um). ron = 1/gds at VDS = 0.
"""

import math

import numpy as np

from bookkit import Report, eng, figure, spice, tech

VDD = 1.2
C_LOAD = 1e-12
F_CLK = 100e6
ED = 1e-3
W_REF = 10e-6        # the width of the book's default-width devices (Figures 6.36 and 6.37)
FINGER = tech.FINGER_WIDTH
RON_REQ = 1 / (2 * F_CLK * C_LOAD * math.log(1 / ED))
STEP_SMALL = 10e-3   # V, the small input step at the worst input voltage
OFFSET = 1e-3        # V across the switch in the ron measurement of ngspice
CORNERS = [("tt", 27), ("ss", 125), ("ss", -40), ("ff", -40), ("ff", 125), ("sf", 27), ("fs", 27)]
K_GRID = np.round(np.arange(0.5, 6.0001, 0.1), 1)
BOOK = {"ron": 724.0, "k": 2.6, "ron_max": 380.7, "Wn": 5.3e-6, "Wp": 13.7e-6, "ron_0": 48.0, "ron_vdd": 126.0}
BLUE, ORANGE, GREEN, PURPLE = "#1f4e79", "#c55a11", "#548235", "#7030a0"


# --- the lookups ------------------------------------------------------------------------------------------

def conductances(nch, pch, Ln, Lp, vdd, vin):
    """Channel conductance at VDS = 0 per metre of width (S/m) of the n-channel and the p-channel device of a transmission gate
    whose input sits at `vin`: the n-channel device has VGS = VDD - vin and VSB = vin, the p-channel one VSG = vin and VSB = VDD - vin."""
    vin = np.asarray(vin, dtype=float)
    gn = np.asarray(nch.lookup("GDS", VGS=vdd - vin, VSB=vin, VDS=0.0, L=Ln)) / nch.W
    gp = np.asarray(pch.lookup("GDS", VGS=vin, VSB=vdd - vin, VDS=0.0, L=Lp)) / pch.W
    return gn, gp


def stack(nch, pch, Ln, Lp, vdd, step=0.01):
    vin = np.linspace(0, vdd, int(round(vdd / step)) + 1)
    return (vin, *conductances(nch, pch, Ln, Lp, vdd, vin))


def design(nch, pch, Ln, Lp, vdd, k):
    """The book's two steps for a given k: the peak of ron of a switch with a 10 um n-channel device, and the widths that make the
    peak, with the switch's own drain capacitance added to the load, meet the settling requirement. The capacitance that both devices
    add at the output is taken from CDD of the tables at the input voltage of the peak (gate at a supply rail, VDS = 0); the widths are
    scaled together, so the peak of ron times Wn is a constant r_wn and the capacitance grows with Wn."""
    vin, gn, gp = stack(nch, pch, Ln, Lp, vdd)
    ron10 = 1.0 / ((gn + k * gp) * W_REF)
    i = int(np.argmax(ron10))
    v_peak, peak10 = float(vin[i]), float(ron10[i])
    cdd_n = float(nch.lookup("CDD_W", VGS=vdd - v_peak, VSB=v_peak, VDS=0.0, L=Ln))
    cdd_p = float(pch.lookup("CDD_W", VGS=v_peak, VSB=vdd - v_peak, VDS=0.0, L=Lp))
    c_wn = cdd_n + k * cdd_p                              # F per metre of n-channel width
    r_wn = peak10 * W_REF                                 # ohm m
    room = RON_REQ * C_LOAD - r_wn * c_wn                 # what is left of the time-constant budget after the switch's own capacitance
    Wn = r_wn * C_LOAD / room if room > 0 else math.inf
    return {"k": k, "vin": vin, "gn": gn, "gp": gp, "ron10": ron10, "peak10": peak10, "v_peak": v_peak, "variation": float(ron10.max() / ron10.min()),
            "c_wn": c_wn, "r_wn": r_wn, "Wn": Wn, "Wp": k * Wn, "area": Wn * Ln + k * Wn * Lp, "c_self": c_wn * Wn,
            "Wn_book": W_REF * peak10 / RON_REQ}


def settle_time(r_wn, Wn, c_wn):
    """ron C ln(1/ed) with the capacitance of the switch itself in the load, for a switch of peak ron r_wn / Wn."""
    return (r_wn / Wn) * (C_LOAD + c_wn * Wn) * math.log(1 / ED)


def k_sweep(nch, pch, Ln, Lp, vdd, ks=K_GRID):
    """design() for every k of the grid, and the k of least variation of ron (the book's rule) and of least gate area."""
    designs = [design(nch, pch, Ln, Lp, vdd, float(k)) for k in ks]
    variation = np.array([d["variation"] for d in designs])
    area = np.array([d["area"] for d in designs])
    return designs, variation, area, int(np.argmin(variation)), int(np.nanargmin(area))


# --- ngspice ----------------------------------------------------------------------------------------------

def gate_lines(nch, pch, name, drain, source, Wn, Wp, Ln, Lp, table_fingers):
    """The two devices of a transmission gate between `drain` and `source`. With `table_fingers` they have the tables' 2 um fingers at any
    total width (two fingers and a fractional multiplier, not a layout); otherwise the fingers of `Mos.instance`, which keeps an even
    number of fingers near 2 um."""
    if table_fingers:
        w = 2 * FINGER
        return (nch.instance(f"MN{name}", drain, "vdd", source, "0", W=w, L=Ln, m=Wn / w, ng=2),
                pch.instance(f"MP{name}", drain, "0", source, "vdd", W=w, L=Lp, m=Wp / w, ng=2))
    return (nch.instance(f"MN{name}", drain, "vdd", source, "0", W=Wn, L=Ln), pch.instance(f"MP{name}", drain, "0", source, "vdd", W=Wp, L=Lp))


def sim_ron(tag, nch, pch, Wn, Wp, Ln, Lp, vdd, table_fingers=False, step=0.025):
    """DC sweep of the input of an n-channel switch, a p-channel switch and the transmission gate of the same two devices, each between the
    input and a node held OFFSET above it: ron = OFFSET / current."""
    n1, _ = gate_lines(nch, pch, "1", "on", "in", Wn, Wp, Ln, Lp, table_fingers)
    _, p2 = gate_lines(nch, pch, "2", "op", "in", Wn, Wp, Ln, Lp, table_fingers)
    n3, p3 = gate_lines(nch, pch, "3", "ot", "in", Wn, Wp, Ln, Lp, table_fingers)
    lines = [f"* switch on-resistance: {tag}", *tech.header(nch, pch), f"VDD vdd 0 {vdd:g}", "VIN in 0 DC 0",
             f"VDN on in DC {OFFSET:g}", n1, f"VDP op in DC {OFFSET:g}", p2, f"VDT ot in DC {OFFSET:g}", n3, p3,
             ".control", f"dc VIN 0 {vdd:g} {step:g}", f"write {tag}.raw i(vdn) i(vdp) i(vdt)", ".endc", ".end"]
    raw = spice.run(tag, lines).raw(f"{tag}.raw")
    resistance = lambda name: OFFSET / np.maximum(np.abs(raw[name].real), 1e-30)
    return {"vin": raw["v(v-sweep)"].real, "ronn": resistance("i(vdn)"), "ronp": resistance("i(vdp)"), "ron": resistance("i(vdt)")}


def refined_peak(vin, ron):
    """The peak of a sampled ron(vin) curve and its input voltage, from a parabola through the highest point and its neighbours."""
    i = int(np.argmax(ron))
    j = slice(max(i - 1, 0), i + 2)
    a, b, c = np.polyfit(vin[j], ron[j], 2)
    if a >= 0 or j.stop - j.start < 3:
        return float(vin[i]), float(ron[i])
    v = float(-b / (2 * a))
    return v, float(np.polyval((a, b, c), v))


def sim_step(tag, nch, pch, Wn, Wp, Ln, Lp, vdd, v0, v1, t_stop, pulse_width, table_fingers=False, edge=20e-12):
    """The transmission gate charging C_LOAD from a source that steps from v0 to v1 at 1 ns (and back after pulse_width)."""
    n, p = gate_lines(nch, pch, "", "out", "in", Wn, Wp, Ln, Lp, table_fingers)
    lines = [f"* switch settling: {tag}", *tech.header(nch, pch), f"VDD vdd 0 {vdd:g}",
             f"VIN in 0 PULSE({v0:.6g} {v1:.6g} 1n {edge:g} {edge:g} {pulse_width:g} {10 * t_stop:g})", n, p, f"CL out 0 {C_LOAD:g}",
             ".options reltol=1e-6 vntol=1e-9 abstol=1e-13", ".control", "op", f"tran 5p {t_stop:g} 0 5p", f"write {tag}.raw v(in) v(out)", ".endc", ".end"]
    raw = spice.run(tag, lines).raw(f"{tag}.raw")
    return {"t": raw["time"].real, "vin": raw["v(in)"].real, "out": raw["v(out)"].real}


def settling(t, v, t_edge, v_start, v_end, t_window=None, ed=ED):
    """Time (s) from `t_edge` until |v - v_end| stays below ed |v_end - v_start| (NaN if it does not within the window), and the error along the response."""
    err = np.abs(v - v_end) / abs(v_end - v_start)
    valid = (t > t_edge) & (np.ones_like(t, dtype=bool) if t_window is None else t < t_window)
    outside = np.nonzero(valid & (err > ed))[0]
    k = int(outside[-1])
    if k + 1 >= len(t) or (t_window is not None and t[k + 1] >= t_window):
        return math.nan, err
    w = (math.log(ed) - math.log(err[k])) / (math.log(err[k + 1]) - math.log(err[k]))
    return float(t[k] + w * (t[k + 1] - t[k]) - t_edge), err


def small_step(tag, nch, pch, Wn, Wp, L, v_peak, table_fingers=False):
    """Settling of a STEP_SMALL step around the input voltage `v_peak`."""
    v0, v1 = v_peak - STEP_SMALL / 2, v_peak + STEP_SMALL / 2
    s = sim_step(tag, nch, pch, Wn, Wp, L, L, VDD, v0, v1, t_stop=60e-9, pulse_width=500e-9, table_fingers=table_fingers)
    ts, err = settling(s["t"], s["out"], 1e-9 + 10e-12, v0, v1)
    return {"t": s["t"], "out": s["out"], "ts": ts, "err": err}


def comparison_rows(nch, pch, Wn, Wp, L, sim, step_ts, ts_pred):
    """(quantity, lookup, ngspice) rows of the sized switch: ron at five input voltages, its peak, the position of the peak and the variation."""
    gn, gp = conductances(nch, pch, L, L, VDD, sim["vin"])
    look = 1.0 / (gn * Wn + gp * Wp)
    fine = np.linspace(0, VDD, 1201)
    gf, pf = conductances(nch, pch, L, L, VDD, fine)
    look_fine = 1.0 / (gf * Wn + pf * Wp)
    v_sim, peak_sim = refined_peak(sim["vin"], sim["ron"])
    pick = lambda v: int(round(v / 0.025))
    return [
        ("ron at VIN = 0 (Ω)", look[pick(0.0)], sim["ron"][pick(0.0)]),
        ("ron at VIN = 0.3 V (Ω)", look[pick(0.3)], sim["ron"][pick(0.3)]),
        ("ron at VIN = 0.6 V (Ω)", look[pick(0.6)], sim["ron"][pick(0.6)]),
        ("ron at VIN = 0.9 V (Ω)", look[pick(0.9)], sim["ron"][pick(0.9)]),
        ("ron at VIN = VDD (Ω)", look[pick(VDD)], sim["ron"][pick(VDD)]),
        ("peak of ron (Ω)", float(look_fine.max()), peak_sim),
        ("input voltage of the peak (V)", float(fine[np.argmax(look_fine)]), v_sim),
        ("ron,max / ron,min", float(look_fine.max() / look_fine.min()), float(sim["ron"].max() / sim["ron"].min())),
        ("settling to 0.1 %, small step at the peak (ns)", ts_pred * 1e9, step_ts * 1e9),
    ], float(look_fine.max()), v_sim, peak_sim


def main():
    rep = Report("6.9", "Sizing a transmission gate switch", pages="390-393")
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    L = nch.lmin

    rep.text(f"""
    A transmission gate (an n-channel and a p-channel device in parallel, Figure 6.35 of the book) switches a capacitance C = {eng(C_LOAD, 'F')} and must
    settle to within {ED * 100:g} % in half a period of a {eng(F_CLK, 'Hz')} clock. The first-order rule for an RC network, ts = ron C ln(1/εd) = 1/(2 fclk), asks for
    ron = {RON_REQ:.1f} Ω in the worst case. The book's procedure has two steps: choose the ratio k = Wp/Wn that gives the least variation of ron over the input range,
    then scale both widths together until the largest ron meets the requirement. The on-resistance is ron = 1/gds at VDS = 0, read from the tables with VGS = VDD − VIN and
    VSB = VIN for the n-channel device and VSG = VIN and VSB = VDD − VIN for the p-channel device. In 65 nm at L = Lmin the book finds k = {BOOK['k']}, ron,max = {BOOK['ron_max']} Ω
    for 10 µm devices, and therefore Wn = {BOOK['Wn'] * 1e6:.1f} µm and Wp = {BOOK['Wp'] * 1e6:.1f} µm; its Figure 6.36 has ron = {BOOK['ron_0']:.0f} Ω at VIN = 0 and {BOOK['ron_vdd']:.0f} Ω at VIN = VDD.
    """)

    # --- the candidates
    rep.heading("Device choice")
    cases = {}
    cases["LV transmission gate, L = 0.13 µm"] = (("sg13_lv_nmos", "sg13_lv_pmos"), 0.13e-6, 0.13e-6, VDD)
    for length in (0.15e-6, 0.2e-6, 0.3e-6):
        cases[f"LV transmission gate, L = {length * 1e6:.2f} µm"] = (("sg13_lv_nmos", "sg13_lv_pmos"), length, length, VDD)
    cases["LV RF transmission gate, L = 0.13 µm"] = (("sg13_lv_rf_nmos", "sg13_lv_rf_pmos"), 0.13e-6, 0.13e-6, VDD)
    cases["HV transmission gate, L = 0.45 µm (n), 0.40 µm (p), 3.3 V"] = (("sg13_hv_nmos", "sg13_hv_pmos"), 0.45e-6, 0.40e-6, 3.3)
    chosen_key = "LV transmission gate, L = 0.13 µm"
    sweeps = {}
    for key, (pair, Ln_, Lp_, vdd_) in cases.items():
        n_, p_ = tech.device(pair[0]), tech.device(pair[1])
        designs, variation, area, i_var, i_area = k_sweep(n_, p_, Ln_, Lp_, vdd_)
        sweeps[key] = {"designs": designs, "variation": variation, "area": area, "i_var": i_var, "i_area": i_area, "pair": pair, "vdd": vdd_}
    sw = sweeps[chosen_key]
    d_book = sw["designs"][sw["i_var"]]
    k = d_book["k"]
    vin0, gn0, gp0 = stack(nch, pch, L, L, VDD)
    single_n, single_p = 1.0 / (gn0 * W_REF), 1.0 / (gp0 * W_REF)
    ref = sw["designs"][sw["i_var"]]
    rows = {
        "LV n-channel only, L = 0.13 µm": {
            "supply (V)": VDD, "k": "n/a", "Wn (µm)": "none", "Wp (µm)": "n/a", "gate area (µm²)": "n/a", "node capacitance (fF)": "n/a", "ron variation": "unbounded",
            "peak ron, 10 µm n-channel (Ω)": f"{single_n.max():.1e} at VIN = {vin0[np.argmax(single_n)]:.2f} V",
            "verdict": f"fails: at VIN = VDD the device has VGS = 0 and ron is {single_n[-1]:.1e} Ω"},
        "LV p-channel only, L = 0.13 µm": {
            "supply (V)": VDD, "k": "n/a", "Wn (µm)": "n/a", "Wp (µm)": "none", "gate area (µm²)": "n/a", "node capacitance (fF)": "n/a", "ron variation": "unbounded",
            "peak ron, 10 µm n-channel (Ω)": f"{single_p.max():.1e} at VIN = {vin0[np.argmax(single_p)]:.2f} V",
            "verdict": f"fails: at VIN = 0 the device has VGS = 0 and ron is {single_p[0]:.1e} Ω"},
    }
    for key, s in sweeps.items():
        d = s["designs"][s["i_var"]]
        pair = cases[key][0]
        if key == chosen_key:
            verdict = "least area at the 1.2 V supply, with the book's k"
        elif "HV" in key:
            verdict = f"needs a 3.3 V supply; {d['area'] / ref['area']:.1f} times the area, {d['variation']:.1f} against {ref['variation']:.1f} in the variation of ron"
        elif "RF" in key:
            verdict = (f"the same ron (the RF tables differ in the capacitances only) and {100 * (d['c_self'] / ref['c_self'] - 1):+.0f} % node capacitance, "
                       "for a different layout: no gain")
        else:
            verdict = f"{d['area'] / ref['area']:.2f} times the area for {d['variation'] / ref['variation']:.2f} times the variation of ron"
        rows[key] = {"supply (V)": s["vdd"], "k": f"{d['k']:.1f}", "Wn (µm)": d["Wn"] * 1e6, "Wp (µm)": d["Wp"] * 1e6, "gate area (µm²)": d["area"] * 1e12,
                     "node capacitance (fF)": d["c_self"] * 1e15, "ron variation": d["variation"],
                     "peak ron, 10 µm n-channel (Ω)": f"{d['peak10']:.1f} at VIN = {d['v_peak']:.2f} V", "verdict": verdict}
    hv_key = next(key for key in cases if key.startswith("HV"))
    rf_key = next(key for key in cases if "RF" in key)
    rep.text(f"""
    The deciding quantity is the one the book names for switches: the least area for the required on-resistance, held over the whole input range from 0 to VDD, since the signal can sit
    anywhere in it. The candidates are the n-channel device alone, the p-channel device alone and the transmission gate of the standard LV devices at four lengths (0.13, 0.15, 0.20 and 0.30 µm) and of
    the RF variant at the shortest, and, for information, of the 3.3 V devices. A single device cannot do the job: the n-channel switch has VGS = 0 when its input is at VDD, and the p-channel switch has it
    at 0 V, so that ron grows without bound ({single_n[-1]:.0e} Ω and {single_p[0]:.0e} Ω for 10 µm). Each transmission gate gets the k of least variation of ron, to one decimal as the book
    gives it, and is scaled until its worst-case ron, with the drain capacitance of its own two devices added to the load, settles in half a clock period; the gate area is Wn Ln + Wp Lp.
    """)
    rep.candidates(rows, chosen_key, caption=f"The candidates scaled to the same settling requirement (worst-case ron about {RON_REQ:.0f} Ω). The node capacitance is what the two devices add at the output "
                   "(CDD of the tables at the input voltage of the peak of ron); the peak ron column is that of a switch whose n-channel device is 10 µm wide and whose p-channel device is k times wider, "
                   "as in Figure 6.37(b) of the book.")
    rep.text(f"""
    The standard LV pair at the shortest channel needs the least area. At a given gate drive ron scales with L/W, so a longer channel needs proportionally wider devices and the area
    grows with the square of the length ({rows['LV transmission gate, L = 0.30 µm']['gate area (µm²)'] / rows[chosen_key]['gate area (µm²)']:.1f} times at 0.30 µm); what the longer channels buy is a smaller variation of ron, which the specification does not ask for.
    The RF variant has the same ron, since the model changes only the capacitances, and its node capacitance differs by only {100 * (rows[rf_key]['node capacitance (fF)'] / rows[chosen_key]['node capacitance (fF)'] - 1):+.0f} %, so it gains nothing. The 3.3 V devices have a much smaller
    variation of ron ({rows[hv_key]['ron variation']:.1f} against {rows[chosen_key]['ron variation']:.1f}), because their supply is large against their threshold voltage, but they need that supply and {rows[hv_key]['gate area (µm²)'] / rows[chosen_key]['gate area (µm²)']:.1f} times the area.
    """)

    # --- Figure 6.36 and 6.37
    rep.heading("Design")
    nodes = np.arange(0, 13) * 0.1  # the VSB points of the table
    gn_nodes, gp_nodes = conductances(nch, pch, L, L, VDD, nodes)
    sim36 = sim_ron("ex6_09_fig36", nch, pch, W_REF, W_REF, L, L, VDD, table_fingers=True)
    ron_k1 = 1.0 / ((gn0 + gp0) * W_REF)
    fig, ax = figure(size=(6.4, 4.2))
    ax.semilogy(sim36["vin"], sim36["ronn"], "-", color=BLUE, linewidth=0.9, label=r"$r_{onn}$, ngspice")
    ax.semilogy(sim36["vin"], sim36["ronp"], "--", color=ORANGE, linewidth=0.9, label=r"$r_{onp}$, ngspice")
    ax.semilogy(sim36["vin"], sim36["ron"], "-", color="k", linewidth=2.0, label=r"$r_{on}$, ngspice")
    ax.semilogy(nodes, 1.0 / (gn_nodes * W_REF), "o", color=BLUE, markerfacecolor="none", markersize=4)
    ax.semilogy(nodes, 1.0 / (gp_nodes * W_REF), "o", color=ORANGE, markerfacecolor="none", markersize=4)
    ax.semilogy(nodes, 1.0 / ((gn_nodes + gp_nodes) * W_REF), "o", color="k", markerfacecolor="none", markersize=4, label="lookup tables")
    ax.set_ylim(10, 5e3)
    ax.set_xlabel(r"$V_{IN}$ (V)")
    ax.set_ylabel(r"$r_{on}$ (Ω)")
    ax.legend(fontsize=8)
    rep.figure(fig, "fig6_36", f"Cf. the book's Figure 6.36: on-resistance of the n-channel device, the p-channel device and their parallel connection against the input voltage, for "
               f"Wn = Wp = 10 µm at L = 0.13 µm; markers: the lookup tables at their VSB points, lines: ngspice with the tables' 2 µm fingers. The parallel ron is {ron_k1[0]:.0f} Ω at VIN = 0 and {ron_k1[-1]:.0f} Ω at VDD.")

    sim_ks = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    sim_var = []
    for kk in sim_ks:
        s = sim_ron(f"ex6_09_k{kk:g}".replace(".", "p"), nch, pch, W_REF, kk * W_REF, L, L, VDD, table_fingers=True)
        sim_var.append(float(s["ron"].max() / s["ron"].min()))
    sim_b = sim_ron("ex6_09_fig37b", nch, pch, W_REF, k * W_REF, L, L, VDD, table_fingers=True)
    fig, axes = figure(1, 2, size=(10.0, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(K_GRID, sw["variation"], color=BLUE, linewidth=1.4, label="lookup tables")
    ax.plot(sim_ks, sim_var, "o", color=ORANGE, markerfacecolor="none", markersize=5, label="ngspice")
    ax.axvline(k, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"Sizing ratio $k = W_p/W_n$")
    ax.set_ylabel(r"$r_{on,max}/r_{on,min}$")
    ax.set_xlim(0.5, 6)
    ax.set_ylim(0, 14)
    ax.legend(fontsize=8, loc="upper right")
    ax2 = ax.twinx()
    ax2.plot(K_GRID, sw["area"] * 1e12, "--", color=GREEN, linewidth=1.0)
    ax2.set_ylabel("Gate area at the settling requirement (µm², dashed)")
    ax2.set_ylim(0, 8)
    ax = axes[1]
    ax.plot(d_book["vin"], d_book["ron10"], color=BLUE, linewidth=1.4, label="lookup tables")
    ax.plot(sim_b["vin"], sim_b["ron"], "o", color=ORANGE, markerfacecolor="none", markersize=4, label="ngspice")
    ax.plot(d_book["v_peak"], d_book["peak10"], "s", color="k", markerfacecolor="none", markersize=7)
    ax.annotate(f"ron,max = {d_book['peak10']:.1f} Ω", (d_book["v_peak"], d_book["peak10"]), textcoords="offset points", xytext=(8, -2), fontsize=9)
    ax.set_xlabel(r"$V_{IN}$ (V)")
    ax.set_ylabel(r"$r_{on}$ (Ω)")
    ax.set_ylim(0, 1.1 * d_book["ron10"].max())
    ax.legend(fontsize=8, loc="upper left")
    rep.figure(fig, "fig6_37", f"Cf. the book's Figure 6.37: (a) variation of the on-resistance over the input range against the sizing ratio k, and, dashed, the gate area of the switch scaled to the settling "
               f"requirement; (b) on-resistance of the switch with k = {k:.1f} and Wn = 10 µm. Lines: lookup tables; markers: ngspice with the tables' 2 µm fingers.")
    k_area = float(K_GRID[sw["i_area"]])
    area_gain = 1 - sw["area"][sw["i_area"]] / sw["area"][sw["i_var"]]
    rep.text(f"""
    The variation of ron is least at k = {k:.1f} ({sw['variation'][sw['i_var']]:.2f}). It is reached where the two end values of ron are equal, so that k equals the ratio of the on-resistances of the two devices at full gate
    drive: {ron_k1[-1]:.0f} Ω / {ron_k1[0]:.0f} Ω = {ron_k1[-1] / ron_k1[0]:.2f} for equal widths, as the book's {BOOK['ron_vdd']:.0f} Ω / {BOOK['ron_0']:.0f} Ω = {BOOK['ron_vdd'] / BOOK['ron_0']:.1f} gives its k = {BOOK['k']}. The peak of ron for the 10 µm n-channel device
    is {d_book['peak10']:.1f} Ω at VIN = {d_book['v_peak']:.2f} V; the book's is {BOOK['ron_max']} Ω. The gate area for the settling requirement is least at k = {k_area:.1f}, {100 * area_gain:.0f} % below that at k = {k:.1f}, but there the variation of ron is
    {sw['variation'][sw['i_area']]:.2f}; the book's rule is kept, since the variation of ron is what distorts a sampled signal.
    """)

    # --- the sizing
    Wn, Wp = d_book["Wn"], d_book["Wp"]
    ts_book_widths = settle_time(d_book["r_wn"], d_book["Wn_book"], d_book["c_wn"])
    area_design = d_book["area"]
    rep.table(["Step", "Value"], [
        ["required ron = 1 / (2 fclk C ln(1/εd))", f"{RON_REQ:.1f} Ω"],
        ["k of least variation of ron", f"{k:.1f}"],
        ["peak of ron for Wn = 10 µm and Wp = k Wn", f"{d_book['peak10']:.1f} Ω at VIN = {d_book['v_peak']:.2f} V"],
        ["scale = ron,max (10 µm) / required ron", f"{d_book['peak10'] / RON_REQ:.4f}"],
        ["Wn, Wp as the book scales them", f"{d_book['Wn_book'] * 1e6:.2f} µm, {k * d_book['Wn_book'] * 1e6:.2f} µm"],
        ["capacitance added at the output by those widths (CDD of both devices)", f"{d_book['c_wn'] * d_book['Wn_book'] * 1e15:.1f} fF"],
        ["settling time with that capacitance in the load", f"{ts_book_widths * 1e9:.3f} ns (requirement {0.5 / F_CLK * 1e9:.1f} ns)"],
        ["Wn, Wp with the switch's own capacitance in the load", f"{Wn * 1e6:.2f} µm, {Wp * 1e6:.2f} µm"],
        ["fingers of Wn, Wp (an even number near 2 µm each)", f"{nch.fingers(Wn)} ({Wn / nch.fingers(Wn) * 1e6:.2f} µm each), {pch.fingers(Wp)} ({Wp / pch.fingers(Wp) * 1e6:.2f} µm each)"],
        ["gate area Wn L + Wp L", f"{area_design * 1e12:.2f} µm²"],
        ["capacitance added at the output", f"{d_book['c_self'] * 1e15:.1f} fF"],
    ], caption="Cf. the book's script of Example 6.9: the sizing steps.", align="lr")
    rep.text(f"""
    The scaling is the book's: the widths grow in proportion until the peak of ron is {RON_REQ:.0f} Ω, which gives {d_book['Wn_book'] * 1e6:.2f} µm and {k * d_book['Wn_book'] * 1e6:.2f} µm (the book: {BOOK['Wn'] * 1e6:.1f} µm and {BOOK['Wp'] * 1e6:.1f} µm).
    The rule treats the node as the capacitance C alone, but the devices add their own drain capacitance, {d_book['c_wn'] * d_book['Wn_book'] * 1e15:.0f} fF at those widths ({100 * d_book['c_wn'] * d_book['Wn_book'] / C_LOAD:.1f} % of C), which
    lengthens the settling to {ts_book_widths * 1e9:.2f} ns. The widths are therefore scaled once more, to Wn = {Wn * 1e6:.2f} µm and Wp = {Wp * 1e6:.2f} µm, so that the half-period requirement holds with the load that the node really has.
    """)

    # --- ngspice check at the design widths
    rep.heading("ngspice check")
    sim = sim_ron("ex6_09_design", nch, pch, Wn, Wp, L, L, VDD)
    sim_t = sim_ron("ex6_09_design_tables", nch, pch, Wn, Wp, L, L, VDD, table_fingers=True)
    v_pk_sim, _ = refined_peak(sim["vin"], sim["ron"])
    v_pk_sim_t, _ = refined_peak(sim_t["vin"], sim_t["ron"])
    step_real = small_step("ex6_09_small", nch, pch, Wn, Wp, L, v_pk_sim)
    step_tab = small_step("ex6_09_small_tables", nch, pch, Wn, Wp, L, v_pk_sim_t, table_fingers=True)
    gn_f, gp_f = conductances(nch, pch, L, L, VDD, np.linspace(0, VDD, 1201))
    peak_look = float((1.0 / (gn_f * Wn + gp_f * Wp)).max())
    ts_pred = settle_time(peak_look * Wn, Wn, d_book["c_wn"])
    rows_real, _, _, peak_real = comparison_rows(nch, pch, Wn, Wp, L, sim, step_real["ts"], ts_pred)
    rows_tab, _, _, peak_tab = comparison_rows(nch, pch, Wn, Wp, L, sim_t, step_tab["ts"], ts_pred)
    n_fing, p_fing = nch.fingers(Wn), pch.fingers(Wp)
    rep.compare(rows_real, caption=f"The sized transmission gate (Wn = {Wn * 1e6:.2f} µm in {n_fing} fingers, Wp = {Wp * 1e6:.2f} µm in {p_fing}, L = {L * 1e6:.2f} µm) as it would be drawn: lookup tables against ngspice "
                f"({OFFSET * 1e3:g} mV across the switch). The last row is the settling rule with the capacitance of the two devices, against a {STEP_SMALL * 1e3:g} mV step around the worst input voltage.", digits=4)
    rep.compare(rows_tab, caption="The same two devices with the tables' 2 µm fingers (two fingers and a fractional multiplier; an experiment, not a layout).", digits=4,
                labels=("Lookup tables", "ngspice, 2 µm fingers"))
    ratio_finger = (Wn / n_fing) / FINGER
    spread_tab = max(abs(100 * (b / a - 1)) for _, a, b in rows_tab if a)
    rep.text(f"""
    With the fingers that Mos.instance draws, the peak of ron in ngspice is {abs(100 * (peak_real / peak_look - 1)):.1f} % {'below' if peak_real < peak_look else 'above'} the tables' and the settling time {abs(100 * (step_real['ts'] / ts_pred - 1)):.1f} % {'shorter' if step_real['ts'] < ts_pred else 'longer'}.
    The cause is the finger width, not the model: the tables hold devices of 20 fingers of 2 µm, whereas the n-channel device of this size has {n_fing} fingers of {Wn / n_fing * 1e6:.2f} µm ({ratio_finger:.2f} times as wide), and the
    model's current at low gate drive, which sets the peak of ron, depends on the width of a finger. With the tables' 2 µm fingers every row agrees within {spread_tab:.1f} %. The lookups are therefore accurate for
    the geometry of the tables, and a design that departs from 2 µm per finger moves away from them; here the move is towards a lower ron, on the safe side.
    """)

    fig, axes = figure(2, 1, size=(6.6, 6.0), constrained_layout=True)
    ax = axes[0]
    ax.semilogy(sim["vin"], sim["ronn"], "-", color=BLUE, linewidth=0.9, label=r"$r_{onn}$")
    ax.semilogy(sim["vin"], sim["ronp"], "--", color=ORANGE, linewidth=0.9, label=r"$r_{onp}$")
    ax.semilogy(sim["vin"], sim["ron"], "-", color="k", linewidth=1.8, label=r"$r_{on}$, ngspice")
    gn_s, gp_s = conductances(nch, pch, L, L, VDD, sim["vin"])
    ax.semilogy(sim["vin"], 1.0 / (gn_s * Wn + gp_s * Wp), "o", color="k", markerfacecolor="none", markersize=3.5, label="lookup tables")
    ax.axhline(RON_REQ, color="gray", linewidth=0.8, linestyle=":")
    ax.set_ylim(10, 5e3)
    ax.set_xlabel(r"$V_{IN}$ (V)")
    ax.set_ylabel(r"$r_{on}$ (Ω)")
    ax.legend(fontsize=8, ncol=2)
    big = sim_step("ex6_09_big", nch, pch, Wn, Wp, L, L, VDD, 0.0, VDD, t_stop=44e-9, pulse_width=20e-9)
    ts_up, err_up = settling(big["t"], big["out"], 1e-9 + 10e-12, 0.0, VDD, t_window=21e-9)
    ts_down, err_down = settling(big["t"], big["out"], 21e-9 + 10e-12, VDD, 0.0)
    ax = axes[1]
    ax.semilogy((step_real["t"] - 1e-9) * 1e9, np.maximum(step_real["err"], 1e-7), color=BLUE, label=f"{STEP_SMALL * 1e3:g} mV step at {v_pk_sim:.2f} V")
    tb = big["t"]
    rising, falling = (tb > 1e-9) & (tb < 21e-9), tb > 21e-9
    ax.semilogy((tb[rising] - 1e-9) * 1e9, np.maximum(err_up[rising], 1e-7), color=GREEN, label="0 to 1.2 V")
    ax.semilogy((tb[falling] - 21e-9) * 1e9, np.maximum(err_down[falling], 1e-7), color=PURPLE, label="1.2 V to 0")
    ax.axhline(ED, color="gray", linewidth=0.8, linestyle=":")
    ax.axvline(0.5 / F_CLK * 1e9, color=ORANGE, linewidth=0.8, linestyle="--")
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-4, 2)
    ax.set_xlabel("Time after the step (ns)")
    ax.set_ylabel("Settling error")
    ax.legend(fontsize=8)
    rep.figure(fig, "settling", f"Top: on-resistance of the sized switch in ngspice (lines) and from the lookup tables (markers); the dotted line is {RON_REQ:.0f} Ω. Bottom: settling error of the output "
               f"against the time after the step, for a small step at the worst input voltage and for the two full-scale steps; the dotted line is {ED * 100:g} %, the dashed line half a clock period.")
    rep.text(f"""
    The small step at the worst input voltage, {v_pk_sim:.2f} V, settles to {ED * 100:g} % in {step_real['ts'] * 1e9:.2f} ns, inside the {0.5 / F_CLK * 1e9:.0f} ns of half a clock period. The full-scale steps settle in
    {ts_up * 1e9:.2f} ns (rising) and {ts_down * 1e9:.2f} ns (falling): at the end of those transients the signal sits at a rail, where ron is low, so the worst case is the small step in the middle of the range, as the book assumes.
    """)

    # --- corners
    rep.heading("Process and temperature")
    rows_c, curves = [], {}
    for corner, temperature in CORNERS:
        n_c, p_c = tech.device("sg13_lv_nmos", corner, temperature), tech.device("sg13_lv_pmos", corner, temperature)
        d_c = design(n_c, p_c, L, L, VDD, k)
        vt_n = float(n_c.lookup("VT", VGS=0.6, VSB=0.6, VDS=0.0, L=L))
        vt_p = float(p_c.lookup("VT", VGS=0.6, VSB=0.6, VDS=0.0, L=L))
        peak_nominal_design = d_c["peak10"] * W_REF / Wn
        rows_c.append({"corner": corner, "T": temperature, "peak": peak_nominal_design, "v_peak": d_c["v_peak"], "variation": d_c["variation"], "Wn": d_c["Wn"],
                       "ts": settle_time(d_c["r_wn"], Wn, d_c["c_wn"]), "vt_n": vt_n, "vt_p": vt_p, "design": d_c})
        curves[(corner, temperature)] = (d_c["vin"], 1.0 / (d_c["gn"] * Wn + d_c["gp"] * Wp))
        tech.device.cache_clear()
        tech._table.cache_clear()
    nominal = rows_c[0]
    worst = max(rows_c, key=lambda r: r["peak"])
    fig, ax = figure(size=(6.4, 4.0))
    for (corner, temperature), (vc, rc) in curves.items():
        ax.plot(vc, rc, linewidth=1.8 if (corner, temperature) == ("tt", 27) else 0.9, label=f"{corner}, {temperature} °C")
    ax.axhline(RON_REQ, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"$V_{IN}$ (V)")
    ax.set_ylabel(r"$r_{on}$ (Ω)")
    ax.set_ylim(0, 1.5 * worst["peak"])
    ax.legend(fontsize=7, ncol=2)
    rep.figure(fig, "corners", f"On-resistance of the sized switch (Wn = {Wn * 1e6:.2f} µm, Wp = {Wp * 1e6:.2f} µm) at the process corners and temperatures of the tables; the dotted line is {RON_REQ:.0f} Ω.")
    rep.table(["Corner", "Temperature (°C)", "VT of the n-channel device at VSB = 0.6 V (V)", "VT of the p-channel device (V)", "peak of ron of this design (Ω)", "at VIN (V)",
               "settling by the rule (ns)", "Wn that meets the requirement (µm)"],
              [[r["corner"], r["T"], r["vt_n"], r["vt_p"], r["peak"], r["v_peak"], r["ts"] * 1e9, r["Wn"] * 1e6] for r in rows_c],
              caption="The sized switch from the lookup tables at the corners of the tables (thresholds at VGS = VSB = 0.6 V and VDS = 0, the bias of the peak), and the n-channel width, with k = " + f"{k:.1f}" + ", that each corner needs for the same requirement.", digits=4)
    guard = worst["design"]
    Wn_g, Wp_g = guard["Wn"], guard["Wp"]
    n_w, p_w = tech.device("sg13_lv_nmos", worst["corner"], worst["T"]), tech.device("sg13_lv_pmos", worst["corner"], worst["T"])
    sim_w = sim_ron("ex6_09_worst", n_w, p_w, Wn, Wp, L, L, VDD)
    sim_w_t = sim_ron("ex6_09_worst_tables", n_w, p_w, Wn, Wp, L, L, VDD, table_fingers=True)
    v_w, peak_w = refined_peak(sim_w["vin"], sim_w["ron"])
    v_w_t, peak_w_t = refined_peak(sim_w_t["vin"], sim_w_t["ron"])
    step_w = small_step("ex6_09_worst_step", n_w, p_w, Wn, Wp, L, v_w)
    sim_g = sim_ron("ex6_09_guarded", n_w, p_w, Wn_g, Wp_g, L, L, VDD)
    v_g, peak_g = refined_peak(sim_g["vin"], sim_g["ron"])
    step_g = small_step("ex6_09_guarded_step", n_w, p_w, Wn_g, Wp_g, L, v_g)
    rep.table(["Switch in the " + f"{worst['corner']}, {worst['T']} °C corner", "Wn (µm)", "Wp (µm)", "gate area (µm²)", "peak of ron in ngspice (Ω)", "settling of the small step (ns)"], [
        ["sized at tt, 27 °C", Wn * 1e6, Wp * 1e6, area_design * 1e12, peak_w, step_w["ts"] * 1e9],
        ["sized for this corner", Wn_g * 1e6, Wp_g * 1e6, guard["area"] * 1e12, peak_g, step_g["ts"] * 1e9],
    ], caption=f"ngspice at the slowest corner of the tables: the nominal design against the one sized for that corner (its peak of ron from the tables is {guard['peak10'] / nominal['design']['peak10']:.2f} times the nominal one for equal widths).", digits=4)
    gf_w, pf_w = conductances(n_w, p_w, L, L, VDD, np.linspace(0, VDD, 1201))
    peak_g_look = float((1.0 / (gf_w * Wn_g + pf_w * Wp_g)).max())
    rep.compare([("peak of ron of the nominal design, fingers as drawn (Ω)", worst["peak"], peak_w), ("peak of ron of the nominal design, 2 µm fingers (Ω)", worst["peak"], peak_w_t),
                 ("peak of ron of the corner-sized design, fingers as drawn (Ω)", peak_g_look, peak_g)],
                caption="Lookup tables against ngspice at the slowest corner.", digits=4)
    rep.text(f"""
    The book sizes at the nominal corner. Over the corners and temperatures of the tables the peak of ron of the nominal design runs from {min(r['peak'] for r in rows_c):.0f} Ω to {worst['peak']:.0f} Ω ({worst['peak'] / nominal['peak']:.1f} times the nominal value at
    {worst['corner']}, {worst['T']} °C). The threshold voltage decides it: the peak lies at {worst['v_peak']:.2f} V, where both devices are close to threshold, and the thresholds are {worst['vt_n']:.2f} V and {worst['vt_p']:.2f} V in that corner against
    {nominal['vt_n']:.2f} V and {nominal['vt_p']:.2f} V nominally. A switch that must settle in every corner needs Wn = {Wn_g * 1e6:.1f} µm and Wp = {Wp_g * 1e6:.1f} µm, {Wn_g / Wn:.1f} times the nominal widths and {guard['area'] / area_design:.1f} times the area; in ngspice at that
    corner the nominal design settles in {step_w['ts'] * 1e9:.1f} ns and the corner-sized one in {step_g['ts'] * 1e9:.2f} ns. At 1.2 V the gate drive is marginal in the middle of the input range when the thresholds rise;
    a bootstrapped switch, the book's other option, keeps the gate drive constant and does not have this peak.
    """)

    # --- values and summary
    for key, value, unit in (("k", k, ""), ("ron_required", RON_REQ, "ohm"), ("ron_max_10um", d_book["peak10"], "ohm"), ("Wn", Wn, "m"), ("Wp", Wp, "m"), ("L", L, "m"),
                             ("gate_area", area_design, "m2"), ("ron_peak_sim", peak_real, "ohm"), ("ron_peak_lookup", peak_look, "ohm"), ("ts_small", step_real["ts"], "s"),
                             ("ts_up", ts_up, "s"), ("ts_down", ts_down, "s"), ("Wn_corner", Wn_g, "m"), ("Wp_corner", Wp_g, "m"), ("ts_corner_sized", step_g["ts"], "s")):
        rep.value(key, value, unit)
    rep.value("device", ["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.summary("Transmission-gate switch, 1 pF, 0.1 % in 5 ns",
                f"LV n/p pair, L = {L * 1e6:.2f} µm, k = {k:.1f}: Wn = {Wn * 1e6:.2f} µm, Wp = {Wp * 1e6:.2f} µm; ron,max = {peak_real:.0f} Ω at {v_pk_sim:.2f} V, small step settles in {step_real['ts'] * 1e9:.2f} ns; "
                f"{Wn_g / Wn:.1f} times the width for the slowest corner", devices=["sg13_lv_nmos", "sg13_lv_pmos"])

    rep.heading("Differences from the book")
    rep.bullets([
        f"Technology: IHP LV devices at 1.2 V and L = {L * 1e6:.2f} µm in place of 65 nm; k = {k:.1f} against the book's {BOOK['k']}, and Wn = {Wn * 1e6:.2f} µm, Wp = {Wp * 1e6:.2f} µm against {BOOK['Wn'] * 1e6:.1f} µm and {BOOK['Wp'] * 1e6:.1f} µm.",
        f"The book's scaling is followed and corrected once for the capacitance that the two devices add to the node ({100 * d_book['c_wn'] * d_book['Wn_book'] / C_LOAD:.1f} % of C), so that the requirement holds with it.",
        f"Finger width: the sized widths are drawn with the fingers of Mos.instance, and the peak of ron in ngspice is {abs(100 * (peak_real / peak_look - 1)):.1f} % below the tables' because the n-channel fingers are {ratio_finger:.2f} times the tables' 2 µm; with 2 µm fingers the two agree.",
        "The input voltage is stepped on a 10 mV grid, and between the tables' VSB points by their own interpolation, in place of the book's spline through the table points.",
        "The RF devices give the same ron and more capacitance, the HV devices need 3.3 V; both are in the device table for information.",
        f"Corners: the book sizes at one corner; the slowest corner of the tables needs {Wn_g / Wn:.1f} times the width.",
    ])
    rep.save()


if __name__ == "__main__":
    main()
