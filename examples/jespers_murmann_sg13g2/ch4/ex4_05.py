"""Example 4.5: sizing of a resistively loaded common-source stage with low HD2 (book p. 209-213).

Book: a common-source stage with a resistive load has a load that nulls the second harmonic (Figure 4.25). For
gm/ID = 15 S/A, fu = 1 GHz, L = 60 nm, CL = 1 pF and VDS = 0.6 V, the stage is sized as in Chapter 3 (ID = 419 uA,
JD = 10.04 uA/um, W = 41.72 um, VGS = 0.4683 V) and the null of eqs. (4.41) and (4.42) gives a1 = -6.024 and
R = 2.321 kohm, with ID R = 0.972 V, so that the supply must be 1.57 V; Figure 4.28 shows HD2 and the gain against R
(Taylor expansion and SPICE).
"""

import numpy as np
from scipy.optimize import brentq

from _ch4 import cs_derivatives, cs_hd_from_taylor, cs_null, cs_resistor_hd, cs_taylor, run_parallel
from bookkit import Report, eng, figure, tech

GMID = 15.0  # S/A
FU, CL = 1e9, 1e-12  # unity-gain frequency and load capacitance
VDS_SPEC = 0.6  # V, of the 1.2 V devices; the 3.3 V devices are taken at half their supply
VIN = 10e-3  # amplitude of the gate signal, V
F0 = 1e5  # signal frequency of the transient runs: low enough that the stage's own poles do not matter
MAX_SUPPLY = {"lv": 1.5, "hv": 3.6}  # absolute maximum supply of the two families, V
BOOK = dict(ID=419e-6, JD=10.04, W=41.72, VGS=0.4683, a1=-6.024, R=2321.0, VR=0.972, VDD=1.57)
R_SCAN = np.linspace(0.5e3, 4e3, 36)  # the load resistances of the book's Figure 4.28
HD_LEVELS = (-60.0, -70.0)  # dB, the levels whose tolerance on R is reported
G_AXIS = np.linspace(3.0, 25.0, 221)  # the gm/ID axis of the sweet-spot plot (the book's Figure 4.25)
R_FIG25 = (100.0, 1e3, 1e4, 1e5, 1e6)  # the load resistances of the book's Figure 4.25 (W = 1 um)


def vds_of(mos):
    return VDS_SPEC if mos.family == "lv" else mos.vdd / 2


def design(mos):
    """The book's flow for one device: Chapter 3 sizing for gm = 2 pi fu CL and gm/ID, then the load that nulls HD2."""
    L = mos.lmin
    vds = vds_of(mos)
    at = dict(GM_ID=GMID, L=L, VDS=vds)
    gm = 2 * np.pi * FU * CL
    ID = gm / GMID
    jd = mos.lookup("ID_W", **at)
    W = ID / jd
    vgs = mos.lookup_vgs(**at)
    null = cs_null(mos, L, GMID, vds)
    R = 1.0 / (null["y_w"] * W)
    derivatives = cs_derivatives(mos, W, L=L, VGS=vgs, VDS=vds)
    return dict(mos=mos, L=L, vds=vds, gm=gm, ID=ID, jd=jd, W=W, ng=mos.fingers(W), vgs=vgs, a1=float(null["a1"]), R=float(R), vr=float(null["vr"]),
                vdd=float(vds + null["vr"]), d=derivatives, y=1.0 / float(R))


def hd_curves(d, R):
    """HD2 (dB), HD3 (dB) and the gain magnitude of the stage against the load resistance R, from the 2D Taylor
    expansion at the bias of the design (everything else constant, as in the book's Figure 4.28)."""
    a1, a2, a3 = cs_taylor(d["d"], 1.0 / R)
    hd2, hd3 = cs_hd_from_taylor(a1, a2, a3, VIN)
    return 20 * np.log10(np.maximum(hd2, 1e-30)), 20 * np.log10(np.maximum(hd3, 1e-30)), np.abs(a1)


def tolerance(d, level):
    """The lower and upper load resistance at which the Taylor HD2 reaches `level` dB, as fractions of the null's R."""
    f = lambda r: hd_curves(d, np.array(r))[0] - level
    low = brentq(f, 0.2 * d["R"], d["R"] * (1 - 1e-9))
    high = brentq(f, d["R"] * (1 + 1e-9), 5 * d["R"])
    return low / d["R"] - 1, high / d["R"] - 1


def simulate(d, R, tag, ac_file=None):
    """The stage in ngspice with the load R, the bias fixed at that of the design (VDS held at the design value
    by the supply, VDD = VDS + ID R, and the gate set by the DC loop)."""
    mos = d["mos"]
    vdd = d["vds"] + d["ID"] * R
    hint = mos.lookup_vgs(GM_ID=GMID, L=d["L"], VDS=d["vds"])
    return cs_resistor_hd(mos, d["W"], d["L"], R, vdd, d["vds"], VIN, tag, f0=F0, CL=CL, vgs_hint=hint, ac_file=ac_file)


def unity_gain_frequency(f, v):
    """The frequency at which |v| falls through 1 (log-log interpolation); NaN if it does not."""
    magnitude = np.abs(v)
    below = np.nonzero((magnitude[:-1] >= 1) & (magnitude[1:] < 1))[0]
    if len(below) == 0:
        return float("nan")
    i = below[0]
    x = np.log(magnitude[i]) / (np.log(magnitude[i]) - np.log(magnitude[i + 1]))
    return float(np.exp(np.log(f[i]) + x * (np.log(f[i + 1]) - np.log(f[i]))))


def zero_crossing(x, y):
    """The x at which y changes sign (linear interpolation), the crossing closest to the middle of the range."""
    index = np.nonzero(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
    if len(index) == 0:
        return float("nan")
    i = index[np.argmin(np.abs(index - len(x) / 2))]
    return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def main():
    rep = Report("4.5", "Common-source stage with a resistor load that cancels the second harmonic", pages="209-213")
    rep.text(f"""
        Book: a common-source stage with a resistive load can be given a load that nulls HD2 (the sweet spot of Figure 4.25). The
        n-channel stage is specified at {GMID:g} S/A for gm/ID, a unity-gain frequency of {FU / 1e9:g} GHz, a load capacitance of {CL * 1e12:g} pF, a 60 nm channel and a drain-source voltage of {VDS_SPEC:g} V,
        and the book then checks in SPICE how sensitive it is to the value of the load. In the book's 65 nm process Chapter 3's sizing gives ID = {BOOK['ID'] * 1e6:.0f} µA, JD = {BOOK['JD']:.2f} µA/µm,
        W = {BOOK['W']:.2f} µm and VGS = {BOOK['VGS']:.4f} V; the null of eqs. (4.41) and (4.42) is at a1 = {BOOK['a1']:.3f} with R = {BOOK['R'] / 1e3:.3f} kΩ, which drops
        {BOOK['VR']:.3f} V, so that the supply must be {BOOK['VDD']:.2f} V (Example 4.6 repeats the design for 1.2 V).
    """)

    devices = {name: tech.device(name) for name in tech.STANDARD}
    designs = {name: design(mos) for name, mos in devices.items()}

    # ---- ngspice runs of the two 1.2 V devices at their nulls
    lv = [name for name in devices if "_lv_" in name]
    nulls = dict(zip(lv, run_parallel(lambda name: simulate(designs[name], designs[name]["R"], f"ex4_05_null_{name[8:]}", ac_file=f"ex4_05_null_{name[8:]}_ac.raw"), lv, workers=2)))

    # ---- device choice
    rows = {}
    for name, d in designs.items():
        mos = d["mos"]
        low60, high60 = tolerance(d, HD_LEVELS[0])
        row = {
            "L (µm)": d["L"] * 1e6, "VDS (V)": d["vds"], "W (µm)": d["W"] * 1e6, "JD (µA/µm)": d["jd"], "abs(a1)": abs(d["a1"]), "R (kΩ)": d["R"] / 1e3,
            "ID R (V)": d["vr"], "VDD for the null (V)": d["vdd"], "Rating (V)": MAX_SUPPLY[mos.family],
            "R for HD2 < -60 dB (%)": 100 * (high60 - low60) / 2,
        }
        rows[name] = row
    feasible = [name for name in lv if designs[name]["vdd"] <= MAX_SUPPLY["lv"]]
    chosen = min(feasible, key=lambda name: designs[name]["vdd"])
    c = designs[chosen]
    for name, row in rows.items():
        d = designs[name]
        if name == chosen:
            row["verdict"] = f"lowest supply and narrowest of the 1.2 V devices ({d['vdd']:.2f} V, within the {MAX_SUPPLY['lv']:g} V rating)"
        elif "_hv_" in name:
            row["verdict"] = f"needs a 3.3 V supply (VDS = {d['vds']:.2f} V); the null alone needs {d['vdd']:.1f} V, above its {MAX_SUPPLY['hv']:g} V rating"
        else:
            row["verdict"] = f"the null needs {d['vdd']:.2f} V, above the {MAX_SUPPLY['lv']:g} V rating of the 1.2 V devices; {d['W'] / c['W']:.1f}x the width"
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"The book's flow for gm/ID = {GMID:g} S/A, gm = 2π fu CL = {eng(c['gm'], 'S')}, ID = {eng(c['ID'], 'A')} and each device's shortest channel, with the load that nulls HD2. "
                   "The last numeric column is the half-width of the window of R, around the null, in which the Taylor expansion gives HD2 below -60 dB "
                   f"(vgs,pk = {VIN * 1e3:g} mV).", digits=4)
    n_p = designs["sg13_lv_pmos"]
    n_hv = designs["sg13_hv_nmos"]
    rep.text(f"""
        Current and gm are fixed by the specification, so the devices differ in the width they need for it and in what the null asks of the supply. The null requires a voltage gain of
        {abs(c['a1']):.2f} (n-channel) to {abs(n_p['a1']):.2f} (p-channel LV device) and a load that drops {c['vr']:.2f} and {n_p['vr']:.2f} V at ID. Added to VDS = {VDS_SPEC:g} V, that is {c['vdd']:.2f} V for {chosen}, which
        just fits the 1.5 V rating of the 1.2 V devices, and {n_p['vdd']:.2f} V for the p-channel device, which exceeds it; the 3.3 V devices have far higher gains at their
        longer channels ({abs(n_hv['a1']):.0f} for the n-channel one), so that their nulls need {n_hv['vdd']:.1f} V and {designs['sg13_hv_pmos']['vdd']:.0f} V. {chosen} is the choice; it is also the narrowest
        ({c['W'] * 1e6:.0f} µm against {n_p['W'] * 1e6:.0f} µm for the p-channel device). The RF variants are not considered: the circuit's signal frequency is far below fT.
    """)
    fig, ax = figure()
    g_axis = np.linspace(5, 20, 31)
    for name, d in designs.items():
        mos = d["mos"]
        vdd_needed = d["vds"] + cs_null(mos, d["L"], g_axis, d["vds"])["vr"]
        ax.plot(g_axis, vdd_needed, label=f"{name}, VDS = {d['vds']:.2f} V")
    ax.axhline(MAX_SUPPLY["lv"], color="gray", linestyle="--", linewidth=0.9)
    ax.axhline(1.2, color="gray", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 30)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("Supply voltage that nulls HD2, VDS + ID R (V)")
    ax.legend(loc="upper left", fontsize=8)
    rep.figure(fig, "supply", "Supply voltage that the HD2 null of a resistively loaded stage needs along gm/ID, shortest channels, VDS = half the nominal supply of each family "
                              "(0.6 V for the 1.2 V devices); dashed: 1.5 V, the rating of the 1.2 V devices; dotted: their nominal 1.2 V.")

    # ---- the book's Figure 4.25 for the chosen device
    mos = c["mos"]
    fig, ax = figure()
    vgs_axis = mos.lookup_vgs(GM_ID=G_AXIS, L=c["L"], VDS=c["vds"])
    one_um = cs_derivatives(mos, 1e-6, L=c["L"], VGS=vgs_axis, VDS=c["vds"])
    for resistance in R_FIG25:
        a1, a2, a3 = cs_taylor(one_um, 1.0 / resistance)
        hd2, _ = cs_hd_from_taylor(a1, a2, a3, VIN)
        ax.plot(G_AXIS, 20 * np.log10(np.maximum(hd2, 1e-30)), label=f"R = {eng(resistance, 'Ω', 3)}")
    ax.set_ylim(-100, -20)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("HD2 (dB)")
    ax.legend(loc="lower right", fontsize=8)
    rep.figure(fig, "sweet_spot", f"HD2 of a resistively loaded {mos.name} stage against gm/ID for several load resistors (the book's Figure 4.25): VDS = {c['vds']:g} V, "
                                  f"vgs,pk = {VIN * 1e3:g} mV, W = 1 µm, L = {c['L'] * 1e6:.2f} µm, from the tables' derivatives.")
    # where each notch of the plot lies
    notches = {}
    for resistance in R_FIG25:
        a1, a2, a3 = cs_taylor(one_um, 1.0 / resistance)
        hd2, _ = cs_hd_from_taylor(a1, a2, a3, VIN)
        db = 20 * np.log10(np.maximum(hd2, 1e-30))
        inner = np.nonzero((db[1:-1] < db[:-2]) & (db[1:-1] < db[2:]) & (db[1:-1] < -60))[0] + 1
        notches[resistance] = [float(G_AXIS[i]) for i in inner]

    # ---- design
    rep.heading("Design")
    d = c["d"]
    rep.table(["Step", "Quantity", "Value"], [
        ["1", "gm = 2π fu CL (mS)", c["gm"] * 1e3],
        ["2", "ID = gm / (gm/ID) (µA)", c["ID"] * 1e6],
        ["3", f"JD at gm/ID = {GMID:g} S/A, VDS = {c['vds']:g} V (µA/µm)", c["jd"]],
        ["4", "W = ID / JD (µm)", c["W"] * 1e6],
        ["5", "Fingers of the layout", c["ng"]],
        ["6", "VGS from lookupVGS (V)", c["vgs"]],
        ["7", "gm1, gds1 at this bias (mS)", f"{d['GM'] * 1e3:.4g}, {d['GDS'] * 1e3:.4g}"],
        ["8", "gm2, gds2, x11 at this bias (mS/V)", f"{d['GM2'] * 1e3:.4g}, {d['GDS2'] * 1e3:.4g}, {d['X11'] * 1e3:.4g}"],
        ["9", "a1 that nulls HD2, eq. (4.41)", c["a1"]],
        ["10", "R = 1/Y = -(gm1/a1 + gds1)^-1, eq. (4.42) (Ω)", c["R"]],
        ["11", "Drop ID R (V)", c["vr"]],
        ["12", "Supply VDS + ID R (V)", c["vdd"]],
    ], caption=f"{chosen}, L = {eng(c['L'], 'm')}: the book's steps.", digits=5)

    # ---- ngspice: the load scan of Figure 4.28
    sim_r = np.unique(np.concatenate([R_SCAN, c["R"] * (1 + np.linspace(-0.1, 0.1, 21))]))
    scan = run_parallel(lambda k: simulate(c, sim_r[k], f"ex4_05_scan{k}"), range(len(sim_r)), workers=3)
    scan_hd2 = np.array([r["hd2"] for r in scan])
    scan_gain = np.array([r["gain"] for r in scan])
    scan_a2 = np.array([r["a2_over_a1sq"] for r in scan])
    refined = np.abs(sim_r / c["R"] - 1) <= 0.1 + 1e-9
    r_null_sim = zero_crossing(sim_r[refined], scan_a2[refined])
    taylor_r = np.linspace(R_SCAN[0], R_SCAN[-1], 701)
    hd2_t, hd3_t, gain_t = hd_curves(c, taylor_r)
    fig, axes = figure(2, 1, size=(6.4, 6.0), sharex=True)
    axes[0].plot(taylor_r / 1e3, hd2_t, "k-", label="tables, 2D Taylor expansion")
    axes[0].plot(sim_r / 1e3, scan_hd2, "o", color="gray", markersize=4, label="ngspice")
    axes[0].set_ylabel("HD2 (dB)")
    axes[0].set_ylim(-100, -20)
    axes[0].legend(loc="lower right")
    axes[1].plot(taylor_r / 1e3, gain_t, "k-", label="tables")
    axes[1].plot(sim_r / 1e3, scan_gain, "o", color="gray", markersize=4, label="ngspice")
    axes[1].set_ylabel("|Av|")
    axes[1].set_xlabel("Load resistance R (kΩ)")
    axes[1].set_ylim(0, 10)
    axes[1].legend(loc="lower right")
    rep.figure(fig, "scan", f"HD2 (top) and voltage gain (bottom) of the {chosen} stage against the load resistance (the book's Figure 4.28): the expansion at the design's bias with only R changed, "
                            f"and ngspice with the bias held (VDS = {c['vds']:g} V, VDD = VDS + ID R), vgs,pk = {VIN * 1e3:g} mV.")
    tolerances = {level: tolerance(c, level) for level in HD_LEVELS}
    sim_within = {level: sim_r[scan_hd2 < level] for level in HD_LEVELS}

    # ---- ngspice check at the null
    rep.heading("ngspice check")
    nominal = nulls[chosen]
    s = nominal["sim"]
    ac = s.raw(f"ex4_05_null_{chosen[8:]}_ac.raw")
    fu_sim = unity_gain_frequency(ac["frequency"].real, ac["v(out)"])
    cdd = c["mos"].lookup("CDD", L=c["L"], VGS=c["vgs"], VDS=c["vds"]) * c["W"] / c["mos"].W
    fu_pred = c["gm"] * np.sqrt(1 - 1 / c["a1"] ** 2) / (2 * np.pi * (CL + cdd))
    rep.compare([
        ("ID (µA)", c["ID"] * 1e6, s["m1_id"] * 1e6),
        ("gm/ID (S/A)", GMID, s["m1_gm"] / s["m1_id"]),
        ("gm (mS)", c["gm"] * 1e3, s["m1_gm"] * 1e3),
        ("VGS (V)", c["vgs"], s["m1_vgs"]),
        ("VDS (V)", c["vds"], s["m1_vds"]),
        ("gds (mS)", c["d"]["GDS"] * 1e3, s["m1_gds"] * 1e3),
        ("abs(a1), low-frequency gain (AC at 1 kHz)", abs(c["a1"]), s["av0"]),
        ("abs(a1), fundamental over the input amplitude (large signal)", abs(c["a1"]), nominal["gain"]),
        ("R that nulls HD2 (Ω)", c["R"], r_null_sim),
        ("Unity-gain frequency, gm / (2π CL) (GHz)", FU / 1e9, fu_sim / 1e9),
        ("Unity-gain frequency with the drain capacitance, gm (1 - 1/a1²)^0.5 / (2π (CL + CDD)) (GHz)", fu_pred / 1e9, fu_sim / 1e9),
    ], caption=f"{chosen}, W = {c['W'] * 1e6:.2f} µm in {c['ng']} fingers, R = {c['R']:.1f} Ω, VDD = {c['vdd']:.3f} V, CL = {eng(CL, 'F')}. The load that nulls HD2 in ngspice is where the signed "
               "ratio a2/a1² of the second harmonic to the fundamental's square (a sine input, transient and FFT at "
               f"{eng(F0, 'Hz')}) crosses zero between the simulated loads within ±10 % of R.")
    hd2_null = nominal["hd2"]
    np.min(scan_hd2)
    rep.table(["Load", "R (Ω)", "HD2 ngspice (dB)", "HD3 ngspice (dB)", "abs(Av) ngspice", "HD2 tables (dB)"],
              [["Null from the tables", c["R"], hd2_null, nominal["hd3"], nominal["gain"], np.nan]]
              + [[f"{100 * dev:+.0f} %", c["R"] * (1 + dev), simulate(c, c["R"] * (1 + dev), f"ex4_05_dev{k}")["hd2"], np.nan, np.nan, float(hd_curves(c, np.array(c["R"] * (1 + dev)))[0])]
                 for k, dev in enumerate((-0.1, -0.02, 0.02, 0.1))],
              caption="HD2 around the null: ngspice against the Taylor expansion at the design's bias.", digits=4)
    pm = designs["sg13_lv_pmos"]
    sim_p = nulls["sg13_lv_pmos"]
    rep.text(f"""
        The load that the lookup tables give nulls the second harmonic in ngspice to within {100 * abs(r_null_sim / c['R'] - 1):.1f} % of R; at the null itself HD2 is {hd2_null:.1f} dB in ngspice
        (the book's Taylor curve in Figure 4.28 dips to about -100 dB), HD3 is {nominal['hd3']:.1f} dB. Away from it the expansion follows ngspice
        closely (Figure {rep.example}-3). The window of R in which HD2 stays below -60 dB is {100 * tolerances[HD_LEVELS[0]][0]:+.1f} to {100 * tolerances[HD_LEVELS[0]][1]:+.1f} % around the null
        and below -70 dB {100 * tolerances[HD_LEVELS[1]][0]:+.1f} to {100 * tolerances[HD_LEVELS[1]][1]:+.1f} % (the tables), against {100 * (sim_within[HD_LEVELS[0]].min() / c['R'] - 1):+.1f} to {100 * (sim_within[HD_LEVELS[0]].max() / c['R'] - 1):+.1f} %
        and {100 * (sim_within[HD_LEVELS[1]].min() / c['R'] - 1):+.1f} to {100 * (sim_within[HD_LEVELS[1]].max() / c['R'] - 1):+.1f} % among the simulated loads: a resistor within a few percent is enough for -60 dB, but a deep null needs the load to
        a fraction of a percent. The gain follows the load as the book's Figure 4.28b shows. The unity-gain frequency of the sized stage is {fu_sim / 1e9:.2f} GHz instead of {FU / 1e9:g} GHz: gm/CL
        does not include the stage's own drain capacitance, which loads the output as well ({cdd * 1e15:.0f} fF from the tables against CL = {CL * 1e12:g} pF). The p-channel device, simulated at its own null,
        reaches {sim_p['hd2']:.1f} dB with {sim_p['gain']:.2f} gain at R = {pm['R']:.0f} Ω from a {pm['vdd']:.2f} V supply, above its rating.
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The shortest channel is {c['L'] * 1e6:.2f} µm instead of 60 nm. With gm and gm/ID fixed the current is the book's {c['ID'] * 1e6:.0f} µA, and the width is
        {c['W'] * 1e6:.1f} µm instead of {BOOK['W']:.1f} µm because JD is {c['jd']:.2f} µA/µm instead of {BOOK['JD']:.2f} µA/µm. The null needs |a1| = {abs(c['a1']):.2f} (the book: {abs(BOOK['a1']):.2f}) from R = {c['R'] / 1e3:.3f} kΩ
        (the book: {BOOK['R'] / 1e3:.3f} kΩ), a drop of {c['vr']:.3f} V (the book: {BOOK['VR']:.3f} V) and a supply of {c['vdd']:.2f} V (the book: {BOOK['VDD']:.2f} V): as in the book, the supply that the null asks for
        exceeds the nominal 1.2 V, which Example 4.6 resolves by fixing the supply first. The notch positions of the sweet-spot plot differ from the book's: for R = 100 kΩ at W = 1 µm
        the null lies at {', '.join(f'{x:.1f}' for x in notches[1e5]) or 'no value'} S/A (the book: 15 S/A), for 10 kΩ at {', '.join(f'{x:.1f}' for x in notches[1e4]) or 'no value'} S/A (the book: about 6.5 S/A).
        The 3.3 V devices need a null supply far above 3.6 V and are not an option.
    """)

    for key, unit in (("ID", "A"), ("W", "m"), ("vgs", "V"), ("R", "ohm"), ("vdd", "V"), ("a1", ""), ("jd", "uA/um")):
        rep.value(key, c[key], unit)
    rep.value("device", chosen)
    rep.value("R_null_ngspice", r_null_sim, "ohm")
    rep.value("hd2_at_null_ngspice", hd2_null, "dB")
    rep.value("fu_ngspice", fu_sim, "Hz")
    rep.summary(
        f"Resistively loaded CS stage, HD2 nulled: gm/ID = {GMID:g} S/A, fu = {FU / 1e9:g} GHz, CL = {CL * 1e12:g} pF, VDS = {VDS_SPEC:g} V",
        f"W = {c['W'] * 1e6:.1f} µm, ID = {c['ID'] * 1e6:.0f} µA, L = {c['L'] * 1e6:.2f} µm, R = {c['R'] / 1e3:.3f} kΩ, supply {c['vdd']:.2f} V; null in ngspice at {r_null_sim / 1e3:.3f} kΩ, "
        f"HD2 = {hd2_null:.1f} dB, |Av| = {nominal['gain']:.2f}, fu = {fu_sim / 1e9:.2f} GHz",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
