"""Example 4.6: sizing of a resistively loaded CS stage with low HD2 on a 1.2 V supply (book p. 213-217).

Book: the null of Example 4.5 needed a supply of 1.57 V. Here the supply is fixed first: for each gm/ID from 5 to
20 S/A the VDS is searched at which VDS and the drop across the nulling load add up to 1.2 V (L = 60 nm; Figure 4.29
and Table 4.2, for gm = 2 pi fu CL with fu = 1 GHz and CL = 1 pF). The design at 15 S/A (VGS = 0.4813 V,
VDS = 0.4446 V, |a1| = 5.13, ID = 419 uA, W = 43.51 um, R = 1.803 kohm) is checked in SPICE: gm/ID = 14.99,
|a1| = 5.15, fu = 978 MHz, the lowest HD2 near -78 dB (Figure 4.30); HD2 stays below -70 dB within +-8 mV of VDS and
below -60 dB within +-27 mV; the load resistance is much less critical.
"""

import numpy as np
from scipy.optimize import brentq

from _ch4 import (cs_derivatives, cs_hd_from_taylor, cs_null_at_supply, cs_resistor_deck, cs_resistor_hd, cs_taylor, harmonic_phasors, hd2_cs_table,
                  hd_db, run_parallel)
from bookkit import Report, eng, figure, spice, tech

VDD = 1.2  # V
FU, CL = 1e9, 1e-12
GM = 2 * np.pi * FU * CL
VIN = 10e-3  # amplitude of the gate signal, V
F0 = 1e5  # signal frequency of the transient runs
G_ROWS = np.arange(5, 21)  # the gm/ID values of the book's Table 4.2, S/A
G_SIM = 15  # the row that is validated in SPICE
LEVELS = (-70.0, -60.0)  # dB, the HD2 levels whose tolerances are asked for
# the book's Table 4.2: gm/ID -> VGS (V), VDS (V), |a1|, ID (uA), W (um), R (ohm)
BOOK = {5: (0.7726, 0.6233, 2.13, 1257, 8.14, 459), 6: (0.7218, 0.5682, 2.59, 1047, 9.30, 603), 7: (0.6794, 0.5302, 3.00, 898, 10.81, 746),
        8: (0.6431, 0.5034, 3.36, 785, 12.71, 887), 9: (0.6114, 0.4850, 3.68, 698, 15.06, 1024), 10: (0.5836, 0.4714, 3.98, 628, 17.91, 1160),
        11: (0.5588, 0.4615, 4.24, 571, 21.36, 1293), 12: (0.5366, 0.4547, 4.49, 524, 25.49, 1424), 13: (0.5165, 0.4499, 4.72, 483, 30.43, 1552),
        14: (0.4981, 0.4484, 4.94, 449, 36.35, 1675), 15: (0.4813, 0.4446, 5.13, 419, 43.51, 1803), 16: (0.4656, 0.4424, 5.31, 397, 52.18, 1929),
        17: (0.4505, 0.4453, 5.51, 370, 62.73, 2042), 18: (0.4368, 0.4396, 5.65, 349, 76.05, 2178), 19: (0.4228, 0.4430, 5.84, 331, 92.78, 2289),
        20: (0.4099, 0.4365, 5.96, 314, 114.9, 2430)}
BOOK_SPICE = dict(gmid=14.99, ID=419.7e-6, VGS=0.4815, a1=5.15, fu=978e6, hd2_min=-78.0, tol70=8e-3, tol60=27e-3)


def supply_of(mos):
    return VDD if mos.family == "lv" else mos.vdd


def table(mos, g=G_ROWS):
    """Table 4.2 of the book for one device: the null at the supply VDD (the 3.3 V devices at their own supply)."""
    L = mos.lmin
    vdd = supply_of(mos)
    grid = np.arange(0.10, vdd - 0.10, 0.01 if mos.family == "lv" else 0.02)
    z = cs_null_at_supply(mos, L, g, vdd, grid)
    ID = GM / g
    W = ID / z["jd"]
    return dict(mos=mos, L=L, vdd=vdd, g=np.asarray(g, dtype=float), vgs=z["vgs"], vds=z["vds"], a1=z["a1"], ID=ID, W=W, R=(vdd - z["vds"]) / ID, jd=z["jd"])


def row_design(t, k):
    """The design of row k of a table as a dict."""
    return dict(mos=t["mos"], L=t["L"], vdd=t["vdd"], g=t["g"][k], vgs=t["vgs"][k], vds=t["vds"][k], a1=t["a1"][k], ID=t["ID"][k], W=t["W"][k], R=t["R"][k], jd=t["jd"][k])


def taylor_vs_vds(c, R, vds):
    """HD2 (dB) and gain of the stage with the load R and the supply of the design when VDS is set to `vds` (the gate follows),
    from the tables' derivatives: the model of the book's Figure 4.30."""
    mos = c["mos"]
    jd = (c["vdd"] - vds) / (R * c["W"])
    vgs = mos.lookup_vgs(ID_W=jd, L=c["L"], VDS=vds)
    d = cs_derivatives(mos, c["W"], L=c["L"], VGS=vgs, VDS=vds)
    a1, a2, a3 = cs_taylor(d, 1.0 / R)
    hd2, _ = cs_hd_from_taylor(a1, a2, a3, VIN)
    return 20 * np.log10(np.maximum(hd2, 1e-30)), np.abs(a1)


def taylor_fixed_gate(c, R):
    """HD2 (dB) and the resulting VDS for the load R at the design's gate voltage and supply: the drain voltage settles where
    ID R + VDS = VDD."""
    mos = c["mos"]
    current = lambda v: mos.lookup("ID", L=c["L"], VGS=c["vgs"], VDS=v) * c["W"] / mos.W
    vds = brentq(lambda v: current(v) * R - (c["vdd"] - v), 0.05, c["vdd"] - 0.05)
    d = cs_derivatives(mos, c["W"], L=c["L"], VGS=c["vgs"], VDS=vds)
    a1, a2, a3 = cs_taylor(d, 1.0 / R)
    hd2, _ = cs_hd_from_taylor(a1, a2, a3, VIN)
    return float(20 * np.log10(max(hd2, 1e-30))), float(vds)


def window(x, db, level):
    """The interval of x around the minimum of db in which db < level (linear interpolation of the edges); NaN, NaN if the minimum
    does not reach it."""
    k = int(np.argmin(db))
    if db[k] >= level:
        return float("nan"), float("nan")
    i = k
    while i > 0 and db[i - 1] < level:
        i -= 1
    j = k
    while j < len(x) - 1 and db[j + 1] < level:
        j += 1
    low = x[i] if i == 0 else x[i - 1] + (level - db[i - 1]) / (db[i] - db[i - 1]) * (x[i] - x[i - 1])
    high = x[j] if j == len(x) - 1 else x[j] + (level - db[j]) / (db[j + 1] - db[j]) * (x[j + 1] - x[j])
    return float(low), float(high)


def simulate(c, R, vds, tag, ac_file=None):
    """The stage in ngspice at the supply of the design: the gate is set by a loop so that VDS has the wanted value."""
    hint = c["mos"].lookup_vgs(GM_ID=c["g"], L=c["L"], VDS=vds)
    return cs_resistor_hd(c["mos"], c["W"], c["L"], R, c["vdd"], vds, VIN, tag, f0=F0, CL=CL, vgs_hint=hint, ac_file=ac_file)


def simulate_fixed_gate(c, R, vg, tag):
    """The stage with a fixed gate voltage `vg` (the design's), the load R and the supply of the design: VDS follows."""
    mos = c["mos"]
    sim = spice.run(tag, cs_resistor_deck(mos, c["W"], c["L"], R, c["vdd"], c["vds"], VIN, tag, vg=vg, f0=F0, CL=CL))
    data = sim.raw(f"{tag}.raw")
    phasors = harmonic_phasors(data["time"].real, data["v(out)"].real, F0, 8)
    amplitude = 2 * np.abs(phasors)
    amplitude[0] = phasors[0].real
    return dict(hd2=hd_db(amplitude, 2), vds=sim["m1_vds"], gain=amplitude[1] / VIN)


def unity_gain_frequency(f, v):
    magnitude = np.abs(v)
    below = np.nonzero((magnitude[:-1] >= 1) & (magnitude[1:] < 1))[0]
    if len(below) == 0:
        return float("nan")
    i = below[0]
    x = np.log(magnitude[i]) / (np.log(magnitude[i]) - np.log(magnitude[i + 1]))
    return float(np.exp(np.log(f[i]) + x * (np.log(f[i + 1]) - np.log(f[i]))))


def main():
    rep = Report("4.6", "The resistor-loaded common-source stage redesigned for a 1.2 V supply", pages="213-217")
    b15 = BOOK[G_SIM]
    rep.text(f"""
        Book: the load that nulls HD2 in Example 4.5 needs a supply of 1.57 V. Here the supply is fixed at {VDD:g} V and the stage is sized so that the null falls on it: for each gm/ID from
        5 to 20 S/A the VDS is found at which VDS plus the drop across the nulling load equals {VDD:g} V (Figure 4.29, Table 4.2), with gm = 2π fu CL = {eng(GM, 'S')} (fu = {FU / 1e9:g} GHz,
        CL = {CL * 1e12:g} pF), L = 60 nm. The book validates the 15 S/A design in SPICE and finds HD2 within -70 and -60 dB for VDS tolerances of ±{BOOK_SPICE['tol70'] * 1e3:g} and
        ±{BOOK_SPICE['tol60'] * 1e3:g} mV (Figure 4.30), with far looser tolerances on R. At 15 S/A its 65 nm design has VGS = {b15[0]:.4f} V, VDS = {b15[1]:.4f} V, |a1| = {b15[2]:.2f}, ID = {b15[3]:.0f} µA,
        W = {b15[4]:.2f} µm and R = {b15[5] / 1e3:.3f} kΩ.
    """)

    devices = {name: tech.device(name) for name in tech.STANDARD}
    tables = {name: table(mos) for name, mos in devices.items()}
    k15 = int(np.nonzero(G_ROWS == G_SIM)[0][0])
    designs = {name: row_design(t, k15) for name, t in tables.items()}

    # ---- Taylor windows of VDS for the two LV devices (the quantity the book asks for) and ngspice at every row
    lv = [name for name in devices if "_lv_" in name]
    windows = {}
    for name in devices:
        c = designs[name]
        v = c["vds"] + np.linspace(-0.08, 0.08, 641)
        hd2, _ = taylor_vs_vds(c, c["R"], v)
        windows[name] = {level: tuple(1e3 * (np.array(window(v, hd2, level)) - c["vds"])) for level in LEVELS}

    def row_job(job):
        name, k = job
        t = tables[name]
        c = row_design(t, k)
        return simulate(c, c["R"], c["vds"], f"ex4_06_{name[8:]}_g{int(c['g'])}", ac_file=f"ex4_06_{name[8:]}_g{int(c['g'])}_ac.raw" if int(c["g"]) == G_SIM else None)

    jobs = [(name, k) for name in lv for k in range(len(G_ROWS))]
    sims = dict(zip(jobs, run_parallel(row_job, jobs, workers=3)))

    # ---- device choice
    rows = {}
    for name, c in designs.items():
        c["mos"]
        row = {"VDD (V)": c["vdd"], "L (µm)": c["L"] * 1e6, "VDS (V)": c["vds"], "VGS (V)": c["vgs"], "abs(a1)": abs(c["a1"]), "W (µm)": c["W"] * 1e6, "R (kΩ)": c["R"] / 1e3,
               "VDS window -70 dB (mV)": f"{windows[name][LEVELS[0]][0]:+.1f} to {windows[name][LEVELS[0]][1]:+.1f}",
               "VDS window -60 dB (mV)": f"{windows[name][LEVELS[1]][0]:+.1f} to {windows[name][LEVELS[1]][1]:+.1f}",
               "HD2 ngspice at the design (dB)": sims[(name, k15)]["hd2"] if name in lv else float("nan")}
        rows[name] = row
    width_60 = {name: windows[name][LEVELS[1]][1] - windows[name][LEVELS[1]][0] for name in lv}
    chosen = max(lv, key=lambda name: width_60[name])
    c = designs[chosen]
    other = [name for name in lv if name != chosen][0]
    for name, row in rows.items():
        if name == chosen:
            row["verdict"] = f"widest VDS window of the 1.2 V devices ({width_60[name]:.0f} mV at -60 dB) and the narrowest transistor"
        elif "_hv_" in name:
            row["verdict"] = f"needs a 3.3 V supply (the null is computed for VDD = {designs[name]['vdd']:g} V); {designs[name]['W'] / c['W']:.1f}x the width"
        else:
            row["verdict"] = f"{width_60[name] / width_60[chosen]:.2f}x the VDS window and {designs[name]['W'] / c['W']:.1f}x the width"
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"The 15 S/A row of Table 4.2 for each device at its shortest channel: the null on the {VDD:g} V supply (the 3.3 V devices on their own 3.3 V supply, for information); the range of VDS "
                   f"around the design's in which the Taylor expansion gives HD2 below -70 and -60 dB, and HD2 of ngspice at the design (vgs,pk = {VIN * 1e3:g} mV).", digits=4)
    hv = designs["sg13_hv_nmos"]
    rep.text(f"""
        Every device of both polarities has a null on its supply; what separates them is how precisely VDS must be set and how big the transistor is. The VDS window at -60 dB is
        {width_60[chosen]:.0f} mV wide for {chosen} and {width_60[other]:.0f} mV for {other}, at -70 dB {windows[chosen][LEVELS[0]][1] - windows[chosen][LEVELS[0]][0]:.0f} and
        {windows[other][LEVELS[0]][1] - windows[other][LEVELS[0]][0]:.0f} mV, and {chosen} needs {c['W'] * 1e6:.0f} µm against {designs[other]['W'] * 1e6:.0f} µm. The 3.3 V devices have nulls too ({hv['W'] * 1e6:.0f} µm and
        |a1| = {abs(hv['a1']):.0f} for the n-channel one at its VDD = {hv['vdd']:g} V), but a 1.2 V design cannot use them. {chosen} is the device. The RF variants are not considered, since the signal frequency
        is far below fT.
    """)

    # ---- Table 4.2 and Figure 4.29
    rep.heading("Design")
    t = tables[chosen]
    table_rows = []
    for k, g in enumerate(G_ROWS):
        s = sims[(chosen, k)]
        bk = BOOK[int(g)]
        table_rows.append([int(g), t["vgs"][k], t["vds"][k], abs(t["a1"][k]), t["ID"][k] * 1e6, t["W"][k] * 1e6, t["R"][k], s["hd2"], bk[1], bk[2], bk[4], bk[5]])
    rep.table(["gm/ID (S/A)", "VGS (V)", "VDS (V)", "abs(a1)", "ID (µA)", "W (µm)", "R (Ω)", "HD2 ngspice (dB)", "Book: VDS (V)", "Book: abs(a1)", "Book: W (µm)", "Book: R (Ω)"],
              table_rows, caption=f"{chosen}, L = {eng(t['L'], 'm')}, VDD = {VDD:g} V: the null of each gm/ID (the book's Table 4.2). ID = gm/(gm/ID) with gm = {eng(GM, 'S')}, W = ID/JD, R = (VDD - VDS)/ID. "
                                  "HD2 ngspice: the stage of each row simulated at its own VDS (vgs,pk = 10 mV). The last four columns are the book's values for its 65 nm device.", digits=4)
    g_plot = np.arange(5.0, 20.01, 0.25)
    fig, ax = figure()
    ax2 = ax.twinx()
    for name, style in ((chosen, "-"), (other, "--")):
        z = cs_null_at_supply(devices[name], devices[name].lmin, g_plot, VDD, np.arange(0.10, VDD - 0.10, 0.01))
        ax.plot(g_plot, z["vds"], style, color="C0", label=f"VDS, {name}")
        ax2.plot(g_plot, np.abs(z["a1"]) / 10, style, color="C1", label=f"|a1|/10, {name}")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("VDS that nulls HD2 (V)", color="C0")
    ax2.set_ylabel("|a1| / 10", color="C1")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax.set_ylim(0.2, 0.8)
    ax2.set_ylim(0, 1)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper center", fontsize=8)
    rep.figure(fig, "figure29", f"Drain-source voltage and voltage gain (divided by ten) that null HD2 of a resistively loaded stage on a {VDD:g} V supply, along gm/ID (the book's Figure 4.29): "
                                f"{chosen} (solid) and {other} (dashed), shortest channels; they hold for any stage of that length.")

    # ---- ngspice at 15 S/A: Figure 4.30
    k = k15
    s0 = sims[(chosen, k)]
    s = s0["sim"]
    ac = s.raw(f"ex4_06_{chosen[8:]}_g{G_SIM}_ac.raw")
    fu_sim = unity_gain_frequency(ac["frequency"].real, ac["v(out)"])
    cdd = c["mos"].lookup("CDD", L=c["L"], VGS=c["vgs"], VDS=c["vds"]) * c["W"] / c["mos"].W
    fu_pred = GM * np.sqrt(1 - 1 / c["a1"] ** 2) / (2 * np.pi * (CL + cdd))
    sweep_v = c["vds"] + np.arange(-0.06, 0.06 + 1e-9, 0.0025)
    factors = (1.0, 0.9, 1.1)
    scan_jobs = [(f, v) for f in factors for v in sweep_v]
    scan_out = run_parallel(lambda job: simulate(c, c["R"] * job[0], job[1], f"ex4_06_vds_{int(round(job[0] * 100))}_{int(round((job[1] - sweep_v[0]) * 1e4))}"), scan_jobs, workers=3)
    scan = {f: np.array([scan_out[i]["hd2"] for i, job in enumerate(scan_jobs) if job[0] == f]) for f in factors}
    scan_a2 = {f: np.array([scan_out[i]["a2_over_a1sq"] for i, job in enumerate(scan_jobs) if job[0] == f]) for f in factors}
    fig, ax = figure()
    labels = {1.0: "nominal R", 0.9: "R - 10 %", 1.1: "R + 10 %"}
    styles = {1.0: "-", 0.9: ":", 1.1: "--"}
    fine_v = c["vds"] + np.linspace(-0.06, 0.06, 481)
    for f in factors:
        ax.plot(sweep_v * 1e3, scan[f], styles[f], color="C0", marker="o", markersize=3, label=f"ngspice, {labels[f]}")
        ax.plot(fine_v * 1e3, taylor_vs_vds(c, c["R"] * f, fine_v)[0], styles[f], color="gray", linewidth=0.9, label=f"tables, {labels[f]}" if f == 1.0 else None)
    for level in LEVELS:
        ax.axhline(level, color="C3", linewidth=0.6, linestyle="-.")
    ax.set_ylim(-100, -40)
    ax.set_xlabel("VDS (mV)")
    ax.set_ylabel("HD2 (dB)")
    ax.legend(loc="upper right", fontsize=8)
    rep.figure(fig, "figure30", f"HD2 of the {chosen} stage against VDS for vgs,pk = {VIN * 1e3:g} mV (the book's Figure 4.30): the 15 S/A design (W = {c['W'] * 1e6:.1f} µm, R = {c['R']:.0f} Ω, VDD = {VDD:g} V) "
                                f"and the load ±10 %, in ngspice (dots; the gate is moved to set VDS) and from the tables (grey); dash-dotted: -70 and -60 dB.")
    win_sim = {level: [1e3 * (x - c["vds"]) for x in window(sweep_v, scan[1.0], level)] for level in LEVELS}
    minimum = {f: (sweep_v[int(np.argmin(scan[f]))], float(np.min(scan[f]))) for f in factors}
    # the null from the sign of a2: the VDS at which a2/a1^2 changes sign, for the nominal load
    null_sim = {}
    for f in factors:
        index = np.nonzero(np.sign(scan_a2[f][:-1]) * np.sign(scan_a2[f][1:]) < 0)[0]
        i = index[0] if len(index) else None
        null_sim[f] = float("nan") if i is None else float(sweep_v[i] - scan_a2[f][i] * (sweep_v[i + 1] - sweep_v[i]) / (scan_a2[f][i + 1] - scan_a2[f][i]))

    # ---- the practical tolerance on R: the gate bias fixed, the load changes and VDS follows
    deviations = np.linspace(-0.08, 0.08, 33)
    fixed = [simulate_fixed_gate(c, c["R"] * (1 + dev), s0["vg"], f"ex4_06_fixed_{k}") for k, dev in enumerate(deviations)]
    fixed_hd2 = np.array([r["hd2"] for r in fixed])
    fixed_vds = np.array([r["vds"] for r in fixed])
    taylor_fixed = [taylor_fixed_gate(c, c["R"] * (1 + dev)) for dev in deviations]
    r_window = {level: [100 * x for x in window(deviations, fixed_hd2, level)] for level in LEVELS}
    r_window_tables = {level: [100 * x for x in window(deviations, np.array([x[0] for x in taylor_fixed]), level)] for level in LEVELS}

    # ---- ngspice check
    rep.heading("ngspice check")
    rep.compare([
        ("ID (µA)", c["ID"] * 1e6, s["m1_id"] * 1e6),
        ("gm/ID (S/A)", G_SIM, s["m1_gm"] / s["m1_id"]),
        ("VGS (V)", c["vgs"], s["m1_vgs"]),
        ("VDS (V)", c["vds"], s["m1_vds"]),
        ("abs(a1), low-frequency gain (AC at 1 kHz)", abs(c["a1"]), s["av0"]),
        ("VDS at which a2 changes sign, nominal R (V)", c["vds"], null_sim[1.0]),
        ("Unity-gain frequency, gm / (2π CL) (GHz)", FU / 1e9, fu_sim / 1e9),
        ("Unity-gain frequency with the drain capacitance, gm (1 - 1/a1²)^0.5 / (2π (CL + CDD)) (GHz)", fu_pred / 1e9, fu_sim / 1e9),
    ], caption=f"{chosen}, W = {c['W'] * 1e6:.2f} µm in {c['mos'].fingers(c['W'])} fingers, L = {eng(c['L'], 'm')}, R = {c['R']:.1f} Ω, VDD = {VDD:g} V, CL = {eng(CL, 'F')}; VDS is set to the design's by the DC loop "
               "(Figure 3.5's circuit). The null of the simulation is where the signed ratio of the second harmonic to the fundamental's square changes sign between the swept VDS values.")
    rep.table(["Load", "Lowest HD2 (dB)", "at VDS (mV from the design's)", "VDS where a2 changes sign (mV from the design's)"],
              [[labels[f], minimum[f][1], 1e3 * (minimum[f][0] - c["vds"]), 1e3 * (null_sim[f] - c["vds"])] for f in factors],
              caption="Lowest HD2 of the three curves of the VDS scan (2.5 mV steps), and where the second harmonic's sign changes.", digits=4)
    rep.table(["Condition", "Level (dB)", "Tolerance of VDS, ngspice (mV)", "Tolerance of VDS, tables (mV)", "Book (mV)"],
              [[f"HD2 below {level:g} dB", level, f"{win_sim[level][0]:+.1f} to {win_sim[level][1]:+.1f}", f"{windows[chosen][level][0]:+.1f} to {windows[chosen][level][1]:+.1f}",
                f"±{BOOK_SPICE['tol70' if level == -70 else 'tol60'] * 1e3:g}"] for level in LEVELS],
              caption="Range of VDS around the design's in which HD2 stays below the level (nominal load).", digits=4, align="lrrrr")
    fig, axes = figure(2, 1, size=(6.4, 5.6), sharex=True)
    axes[0].plot(100 * deviations, fixed_hd2, "o", color="C0", markersize=3, label="ngspice")
    axes[0].plot(100 * deviations, [x[0] for x in taylor_fixed], "-", color="gray", label="tables")
    for level in LEVELS:
        axes[0].axhline(level, color="C3", linewidth=0.6, linestyle="-.")
    axes[0].set_ylim(-100, -40)
    axes[0].set_ylabel("HD2 (dB)")
    axes[0].legend(loc="upper center")
    axes[1].plot(100 * deviations, 1e3 * (fixed_vds - c["vds"]), "o", color="C0", markersize=3, label="ngspice")
    axes[1].plot(100 * deviations, [1e3 * (x[1] - c["vds"]) for x in taylor_fixed], "-", color="gray", label="tables")
    axes[1].set_ylabel("VDS - design's (mV)")
    axes[1].set_xlabel("Load resistance relative to the design's (%)")
    axes[1].legend(loc="upper right")
    rep.figure(fig, "load_tolerance", f"HD2 (top) and drain voltage (bottom) of the {chosen} stage when the load changes at a fixed gate voltage and supply: VDS moves by ID R x (relative change), which sets the tolerance on R.")
    # the depth of the null depends on the signal frequency: the reactive terms of the stage change the phase of the second harmonic
    f_list = (1e4, 1e5, 1e6, 1e7, 3e7, 1e8)
    freq = run_parallel(lambda f: cs_resistor_hd(c["mos"], c["W"], c["L"], c["R"], VDD, null_sim[1.0], VIN, f"ex4_06_f{int(round(10 * np.log10(f)))}", f0=f, CL=CL, vgs_hint=c["vgs"]), f_list, workers=3)
    rep.table(["Signal frequency", "HD2 at the null (dB)", "HD3 at the null (dB)"], [[eng(f, "Hz", 3), r["hd2"], r["hd3"]] for f, r in zip(f_list, freq)],
              caption=f"Second and third harmonic of the 10 mV signal at the VDS where a2 changes sign ({1e3 * (null_sim[1.0] - c['vds']):+.2f} mV from the design's), against the signal frequency.", digits=4)
    f_pole = GM / abs(c["a1"]) / (2 * np.pi * (CL + cdd))
    at_grounded = dict(L=c["L"], VGS=c["mos"].lookup_vgs(GM_ID=G_SIM, L=c["L"], VDS=0.6), VDS=0.6)
    hd2_grounded = float(20 * np.log10(hd2_cs_table(c["mos"], **at_grounded) * VIN))
    rep.text(f"""
        At gm/ID = {G_SIM} S/A the stage built from the table's row has gm/ID = {s['m1_gm'] / s['m1_id']:.2f} S/A and ID = {s['m1_id'] * 1e6:.1f} µA in ngspice (the book's SPICE: {BOOK_SPICE['gmid']:.2f} S/A and
        {BOOK_SPICE['ID'] * 1e6:.1f} µA); its gain is {s['av0']:.2f}, {100 * (s['av0'] / abs(c['a1']) - 1):+.1f} % from the tables' {abs(c['a1']):.2f} (the book's SPICE: {BOOK_SPICE['a1']:.2f}, for a design value of {b15[2]:.2f}).
        The unity-gain frequency is {fu_sim / 1e6:.0f} MHz instead of {FU / 1e6:.0f} MHz (the book: {BOOK_SPICE['fu'] / 1e6:.0f} MHz) because the drain capacitance ({cdd * 1e15:.0f} fF from the tables) adds to CL; with it the tables predict
        {fu_pred / 1e6:.0f} MHz. With the gate set for the table's VDS the 10 mV signal gives HD2 = {sims[(chosen, k15)]['hd2']:.1f} dB, and {minimum[1.0][1]:.1f} dB at the best VDS step of the scan (the book's SPICE: about
        {BOOK_SPICE['hd2_min']:.0f} dB at best); with an AC-grounded drain the same transistor would give {hd2_grounded:.1f} dB (the book: -33 dB, Figure 4.17). The null of the simulation lies
        {1e3 * (null_sim[1.0] - c['vds']):+.1f} mV from the VDS of the table. The VDS range with HD2 below -70 dB is {win_sim[LEVELS[0]][0]:+.1f} to {win_sim[LEVELS[0]][1]:+.1f} mV around the design's in ngspice and
        {windows[chosen][LEVELS[0]][0]:+.1f} to {windows[chosen][LEVELS[0]][1]:+.1f} mV from the tables, and below -60 dB {win_sim[LEVELS[1]][0]:+.1f} to {win_sim[LEVELS[1]][1]:+.1f} mV and {windows[chosen][LEVELS[1]][0]:+.1f} to
        {windows[chosen][LEVELS[1]][1]:+.1f} mV (the book: ±{BOOK_SPICE['tol70'] * 1e3:g} and ±{BOOK_SPICE['tol60'] * 1e3:g} mV).
    """)
    rep.text(f"""
        The depth of the notch depends on the signal frequency, which the book does not state: HD2 at the null rises by about 20 dB per decade, from {freq[0]['hd2']:.0f} dB at {eng(f_list[0], 'Hz', 2)} to
        {freq[2]['hd2']:.0f} dB at {eng(f_list[2], 'Hz', 2)} and {freq[4]['hd2']:.0f} dB at {eng(f_list[4], 'Hz', 2)}, because the load capacitance gives the stage's second-order terms a phase that the real load R cannot cancel (the pole of the stage is at
        {f_pole / 1e6:.0f} MHz). The null is a low-frequency result; the figures above are for {eng(F0, 'Hz')}. The curves for the load ±10 % have their lowest HD2 at {1e3 * (minimum[0.9][0] - c['vds']):+.1f} and
        {1e3 * (minimum[1.1][0] - c['vds']):+.1f} mV from the nominal design's VDS ({1e3 * (minimum[1.0][0] - c['vds']):+.1f} mV for the nominal load), so the load moves the best VDS by a few millivolts only, as in the book. At a fixed gate
        voltage the load does set VDS, however: a change of R by x moves it by (VDD - VDS) x = {1e3 * (VDD - c['vds']):.0f} mV for x = 100 %, and HD2 stays below -60 dB for R within {r_window[LEVELS[1]][0]:+.1f} to
        {r_window[LEVELS[1]][1]:+.1f} % and below -70 dB within {r_window[LEVELS[0]][0]:+.1f} to {r_window[LEVELS[0]][1]:+.1f} % (the tables: {r_window_tables[LEVELS[1]][0]:+.1f} to {r_window_tables[LEVELS[1]][1]:+.1f} % and
        {r_window_tables[LEVELS[0]][0]:+.1f} to {r_window_tables[LEVELS[0]][1]:+.1f} %; Figure {rep.example}-3). A bias that holds VDS, such as a replica loop, would let R vary by ±10 % with the best VDS moving by the few millivolts above.
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The shortest channel is {c['L'] * 1e6:.2f} µm, not 60 nm. For the same gm and gm/ID = {G_SIM} S/A, ID is the book's {c['ID'] * 1e6:.0f} µA; the null falls at a lower VDS ({c['vds']:.3f} V against {b15[1]:.4f} V) with a higher gain
        ({abs(c['a1']):.2f} against {b15[2]:.2f}), and W = {c['W'] * 1e6:.1f} µm (the book: {b15[4]:.1f} µm) at R = {c['R'] / 1e3:.3f} kΩ (the book: {b15[5] / 1e3:.3f} kΩ). The VDS that nulls HD2 (Figure {rep.example}-1) falls from {t['vds'][0]:.2f} V at 5 S/A
        to {np.nanmin(t['vds']):.2f} V at {t['g'][int(np.nanargmin(t['vds']))]:.0f} S/A and rises again to {t['vds'][-1]:.2f} V at 20 S/A, whereas the book's curve (Figure 4.29) falls from 0.62 V to about 0.44 V and stays there from 15 S/A on; the gain rises from
        {abs(t['a1'][0]):.1f} to {abs(t['a1'][-1]):.1f} over the range (the book: {BOOK[5][2]:.2f} to {BOOK[20][2]:.2f}). The simulated VDS windows for -70 and -60 dB, {win_sim[LEVELS[0]][1] - win_sim[LEVELS[0]][0]:.0f} and {win_sim[LEVELS[1]][1] - win_sim[LEVELS[1]][0]:.0f} mV wide, compare with the
        book's {2 * BOOK_SPICE['tol70'] * 1e3:g} and {2 * BOOK_SPICE['tol60'] * 1e3:g} mV, and the lowest HD2 of the scan, {minimum[1.0][1]:.0f} dB, with its -78 dB; every row of the table gives {max(sims[(chosen, k)]['hd2'] for k in range(len(G_ROWS))):.1f} dB or better at {eng(F0, 'Hz')}.
    """)

    for key, unit in (("g", "S/A"), ("vgs", "V"), ("vds", "V"), ("a1", ""), ("ID", "A"), ("W", "m"), ("R", "ohm")):
        rep.value(key, c[key], unit)
    rep.value("device", chosen)
    rep.value("tolerance_vds_70dB_ngspice_mV", win_sim[LEVELS[0]], "mV")
    rep.value("tolerance_vds_60dB_ngspice_mV", win_sim[LEVELS[1]], "mV")
    rep.value("fu_ngspice", fu_sim, "Hz")
    rep.summary(
        f"Resistively loaded CS stage, HD2 nulled on a {VDD:g} V supply: gm/ID = {G_SIM} S/A, fu = {FU / 1e9:g} GHz, CL = {CL * 1e12:g} pF",
        f"W = {c['W'] * 1e6:.1f} µm, ID = {c['ID'] * 1e6:.0f} µA, L = {c['L'] * 1e6:.2f} µm, R = {c['R'] / 1e3:.3f} kΩ, VDS = {c['vds']:.3f} V; |Av| = {s['av0']:.2f}, fu = {fu_sim / 1e6:.0f} MHz, "
        f"HD2 below -70 / -60 dB within {win_sim[LEVELS[0]][0]:+.0f} to {win_sim[LEVELS[0]][1]:+.0f} / {win_sim[LEVELS[1]][0]:+.0f} to {win_sim[LEVELS[1]][1]:+.0f} mV of VDS (ngspice)",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
