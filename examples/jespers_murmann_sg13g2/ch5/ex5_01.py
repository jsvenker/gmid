"""Example 5.1: sizing of a constant-transconductance bias circuit (Figure 5.1).

Book: ID1 = ID2 = 50 uA, VDD = 1.2 V, VR = 0.1 V, all L = 0.5 um. Sweep the transconductance
efficiency of the diode-connected M2 from strong to weak inversion, compute VGS2 and the current
densities of M2, M1 and M3, and from them the widths (Figure 5.4); pick W2 = 15 um (65 nm: W1 =
82.59 um, W3 = 6.99 um, (gm/ID) = 13.29, 21.59, 6.86 S/A for M2, M1, M3); simulate the change of
ID2 and gm2 with temperature (Figure 5.5: ID2 -20 % ... +30 %, gm2 +0.5 % ... -0.8 %) and with
the supply (Figure 5.6).
"""

import numpy as np

import _bias_circuit as bc
from bookkit import Report, eng, figure, spice, tech

W2_BOOK = 15e-6  # the book's pick: "taking for instance W2 = 15 um"
GM_ID_SWEEP = np.linspace(5.0, 20.0, 61)
TEMPERATURES = (-40, 27, 125)
SUPPLY_FACTORS = (0.9, 1.0, 1.1)  # of VDD: the lookup markers of Figure 5.6 (VDD of the figure: 1.08 ... 1.32 V)
BOOK = {"W1": 82.59e-6, "W3": 6.99e-6, "gm_id": (21.59, 13.29, 6.86), "VGS2": 0.5137, "ID2": 50.6e-6, "gm2_ex510": 658.8e-6}


def deck(nch, pch, d, analysis, *, bulk1="s", nodeset=True):
    """The circuit of Figure 5.1; the lookup values of the design are the start-up condition of
    the DC solver (`.nodeset`)."""
    lines = ["* Example 5.1: constant-gm bias circuit", *tech.header(nch, pch), *bc.core(nch, pch, d, vsb_bulk=bulk1),
             f"VDD vdd 0 {bc.VDD}"]
    if nodeset:
        lines.append(f".nodeset v(g)={d['VGS2']:.6g} v(p)={d['VGS2']:.6g} v(s)={bc.VR:.6g}")
    return [*lines, ".control", *analysis, ".endc", ".end"]


def operating_point(nch, pch):
    lines = ["op"]
    for name, mos in (("M1", nch), ("M2", nch), ("M3", pch), ("M4", pch)):
        lines += spice.operating_point(name, mos, ["id", "vgs", "vds", "vsb", "gm", "gds", "vth", "vdsat"])
    return lines + ["print v(g) v(p) v(s)"]


def simulate_op(name, nch, pch, d, **kwargs):
    return spice.run(name, deck(nch, pch, d, operating_point(nch, pch), **kwargs))


def sweep_deck(nch, pch, d, command):
    return deck(nch, pch, d, [f"save v(g) v(p) v(s) {bc.probes(nch, pch)}", command, "write ex5_01_sweep.raw"])


def read_sweep(raw, axis, nch, pch):
    """The vectors of a swept deck: the sweep variable, the node voltages, and each device's drain
    current and gm as magnitudes."""
    out = {"x": raw[axis].real, "g": raw["v(g)"].real, "p": raw["v(p)"].real, "s": raw["v(s)"].real}
    for name, mos in (("m1", nch), ("m2", nch), ("m3", pch), ("m4", pch)):
        out[f"id{name[1]}"] = np.abs(raw[f"i(@{mos.probe(name)}[ids])"].real)
        out[f"gm{name[1]}"] = np.abs(raw[f"@{mos.probe(name)}[gm]"].real)
    return out


def percent(values, reference):
    return 100 * (np.asarray(values) / reference - 1)


def um(width):
    """A width in micrometres for a table cell."""
    return f"{width * 1e6:.4g}" if width < 1e-2 else f"{width * 1e6:.0f}"


def ekv_f(rho, ratio):
    """The factor F of equation (5.3), gm2 R = F, at the normalized transconductance efficiency rho of M2
    and the width ratio W1/W2, with q2 from (5.1) (rho = 1/(1 + q2)) and q1 from (5.4)."""
    q2 = 1 / rho - 1
    q1 = (-1 + np.sqrt(1 + 4 * (q2 ** 2 + q2) / ratio)) / 2
    return (2 * (q2 - q1) + np.log(q2 / q1)) / (1 + q2)


def four_panels(x, id2, gm2, nominal, marker, xlabel, xlim):
    """The layout of the book's Figures 5.5 and 5.6: (a) ID2, (b) gm2, (c) and (d) their deviations from
    the nominal point (circle). `marker` is the lookup solution: (x, ID2, gm2) of a few points."""
    fig, ax = figure(2, 2, size=(7.4, 5.6))
    mx, mid2, mgm2 = marker
    panels = ((ax[0, 0], id2 * 1e6, mid2 * 1e6, "ID2 (µA)"), (ax[0, 1], gm2 * 1e3, mgm2 * 1e3, "gm2 (mS)"),
              (ax[1, 0], percent(id2, id2[nominal]), percent(mid2, id2[nominal]), "Deviation of ID2 (%)"),
              (ax[1, 1], percent(gm2, gm2[nominal]), percent(mgm2, gm2[nominal]), "Deviation of gm2 (%)"))
    for axis, y, my, label in panels:
        axis.plot(x, y, "k-", label="ngspice")
        axis.plot(x[nominal], y[nominal], "o", mfc="none", mec="k", ms=8)
        axis.plot(mx, my, "s", color="tab:red", ms=4, label="lookup tables")
        axis.set_xlabel(xlabel)
        axis.set_ylabel(label)
        axis.set_xlim(xlim[0] - 0.04 * (xlim[1] - xlim[0]), xlim[1] + 0.04 * (xlim[1] - xlim[0]))
        axis.grid(True, alpha=0.4)
    ax[0, 0].legend(loc="upper left", fontsize=8)
    return fig


def main():
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    hnch, hpch = tech.device("sg13_hv_nmos"), tech.device("sg13_hv_pmos")
    rep = Report("5.1", "Sizing of a constant transconductance bias circuit", pages="237-243")

    # ---- the design flow ------------------------------------------------------------------------
    sw = bc.sweep(nch, pch, GM_ID_SWEEP)
    d = bc.at_width(nch, pch, W2_BOOK)
    dh = bc.at_width(hnch, hpch, W2_BOOK)
    d_sub = bc.at_width(nch, pch, W2_BOOK, vsb1=bc.VR)  # M1 in the common substrate: VSB1 = VR
    gm2_lookup = d["W2"] * nch.lookup("GM_W", VGS=d["VGS2"], VDS=d["VGS2"], L=bc.L)
    ratio = d["W1"] / d["W2"]

    rep.text(f"""
        Book: a self-biased constant-gm current generator (Figure 5.1: two current mirrors, M1-M2 in n-channel with the resistor R at the
        source of M1, M3-M4 in p-channel) with ID1 = ID2 = {eng(bc.ID, 'A')}, VDD = {bc.VDD:g} V, VR = {bc.VR:g} V (R = VR/ID =
        {eng(bc.R, 'Ω')}) and all L = {eng(bc.L, 'm')}. The gm/ID of M2 is swept from strong to weak inversion and the widths of M1, M2 and
        M3 = M4 follow from the current densities (Figure 5.4); the point is picked by taking M2 {eng(W2_BOOK, 'm')} wide. In the book's 65 nm
        process this gives W1 = {BOOK['W1'] * 1e6:.2f} µm, W3 = {BOOK['W3'] * 1e6:.2f} µm and gm/ID = {BOOK['gm_id'][1]:g} (M2), {BOOK['gm_id'][0]:g} (M1),
        {BOOK['gm_id'][2]:g} (M3) S/A. SPICE gives ID2 = {BOOK['ID2'] * 1e6:.1f} µA at 27 °C, a change of ID2 of -20 % to +30 % and of gm2 of +0.5 % to
        -0.8 % over -40 to 125 °C (Figure 5.5), and, read from Figure 5.6, -6 % to +5 % of ID2 and -4 % to +3.5 % of gm2 for VDD ±10 % (the text says
        about ±10 %).
    """)

    # ---- device choice ----------------------------------------------------------------------------
    rep.heading("Device choice")
    lv_sim = simulate_op("ex5_01_op", nch, pch, d)
    hv_sim = simulate_op("ex5_01_op_hv", hnch, hpch, dh)
    sub_sim = simulate_op("ex5_01_op_substrate", nch, pch, d_sub, bulk1="0")
    zero_sim = spice.run("ex5_01_op_zero", [line.replace(f".nodeset v(g)={d['VGS2']:.6g} v(p)={d['VGS2']:.6g} v(s)={bc.VR:.6g}",
                                                         f".nodeset v(g)=0 v(p)={bc.VDD} v(s)=0")
                                            for line in deck(nch, pch, d, operating_point(nch, pch))])
    vt = {name: dict(n=mos[0].lookup("VT", VGS=dd["VGS2"], VDS=dd["VGS2"], L=bc.L), p=mos[1].lookup("VT", VGS=dd["VSG3"], VDS=dd["VSG3"], L=bc.L))
          for name, mos, dd in (("lv", (nch, pch), d), ("hv", (hnch, hpch), dh))}
    name_lv, name_hv = "sg13_lv_nmos + sg13_lv_pmos", "sg13_hv_nmos + sg13_hv_pmos"
    rows = {}
    for name, dd, sim in ((name_lv, d, lv_sim), (name_hv, dh, hv_sim)):
        rows[name] = {
            "(gm/ID)2 (S/A)": dd["gm_id2"], "VGS2 (V)": dd["VGS2"], "VSG3 (V)": dd["VSG3"],
            "(gm/ID)3 (S/A)": dd["gm_id3"], "W1 (µm)": um(dd["W1"]), "W2 (µm)": um(dd["W2"]),
            "W3 = W4 (µm)": um(dd["W3"]), "ID2 ngspice (µA)": sim["m2_id"] * 1e6,
            "verdict": "meets the specification" if name == name_lv else
            f"W3 = {dd['W3'] * 1e3:.1f} mm, {dd['W3'] / d['W3']:.0f} times the LV device's",
        }
    rep.candidates(rows, name_lv, caption=(
        f"The same flow for each family at L = {eng(bc.L, 'm')}, W2 = {eng(W2_BOOK, 'm')}, ID = {eng(bc.ID, 'A')}, VR = {bc.VR:g} V and "
        f"VDD = {bc.VDD:g} V."))
    rep.text(f"""
        The circuit is a 1.2 V one, and the book's balanced mirrors make the two diode voltages add up to the supply: VGS2 + VSG3 = VDD.
        M1 and M2 are n-channel because the circuit biases an n-channel pair (M5 mirrors M2); M3 and M4 are p-channel. The 3.3 V devices have the
        larger thresholds ({vt['hv']['n']:.2f} V and {vt['hv']['p']:.2f} V at these points against {vt['lv']['n']:.2f} V and {vt['lv']['p']:.2f} V): with
        W2 = {eng(W2_BOOK, 'm')}, M2 takes {dh['VGS2']:.2f} V and leaves {dh['VSG3']:.2f} V for M3, which then runs in weak inversion
        ({dh['gm_id3']:.1f} S/A) and needs {dh['W3'] * 1e3:.1f} mm of width for {eng(bc.ID, 'A')}. The circuit does bias in ngspice ({hv_sim['m2_id'] * 1e6:.1f} µA), but
        the LV pair does the same with M3 {d['W3'] * 1e6:.1f} µm wide. The LV pair is the device.
    """)

    # ---- design ------------------------------------------------------------------------------------
    rep.heading("Design")
    fig, ax = figure(2, 1, size=(6.4, 6.6), sharex=True)
    ax[0].semilogy(GM_ID_SWEEP, sw["W1"] * 1e6, "k-", label="M1")
    ax[0].semilogy(GM_ID_SWEEP, sw["W2"] * 1e6, "k--", label="M2")
    ax[0].semilogy(GM_ID_SWEEP, sw["W3"] * 1e6, "-", color="tab:gray", label="M3 = M4")
    ax[0].set_ylabel("Widths (µm)")
    ax[1].plot(GM_ID_SWEEP, sw["gm_id1"], "k-", label="M1")
    ax[1].plot(GM_ID_SWEEP, GM_ID_SWEEP, "k--", label="M2")
    ax[1].plot(GM_ID_SWEEP, sw["gm_id3"], "-", color="tab:gray", label="M3 = M4")
    ax[1].set_ylabel("gm/ID (S/A)")
    ax[1].set_xlabel("(gm/ID)2 (S/A)")
    for axis in ax:
        axis.axvline(d["gm_id2"], color="tab:red", linewidth=0.8, linestyle=":")
        axis.grid(True, alpha=0.4)
        axis.legend(fontsize=8, ncol=3, loc="upper center" if axis is ax[0] else "upper left")
    rep.figure(fig, "sweep", f"Widths (a) and transconductance efficiencies (b) of the current reference versus the gm/ID of M2 (the "
               f"book's Figure 5.4), ID = {eng(bc.ID, 'A')}, L = {eng(bc.L, 'm')}. The dotted line marks W2 = {eng(W2_BOOK, 'm')}.")

    rep.table(
        ["", "M1", "M2", "M3 = M4"],
        [["W (µm)", d["W1"] * 1e6, d["W2"] * 1e6, d["W3"] * 1e6],
         ["Fingers", nch.fingers(d["W1"]), nch.fingers(d["W2"]), pch.fingers(d["W3"])],
         ["gm/ID (S/A)", d["gm_id1"], d["gm_id2"], d["gm_id3"]],
         ["Gate-source voltage (V)", d["VGS1"], d["VGS2"], d["VSG3"]],
         ["Current density ID/W (A/m)", bc.ID / d["W1"], bc.ID / d["W2"], bc.ID / d["W3"]]],
        caption=f"The design at W2 = {eng(W2_BOOK, 'm')}: L = {eng(bc.L, 'm')}, R = {eng(bc.R, 'Ω')}, VGS1 = VGS2 - VR.")
    rep.text(f"""
        Taking W2 = {eng(W2_BOOK, 'm')} as the book does puts M2 at {d['gm_id2']:.2f} S/A (moderate inversion), M1 at {d['gm_id1']:.1f} S/A (near weak
        inversion) and M3 at {d['gm_id3']:.2f} S/A (strong inversion), with W1/W2 = {ratio:.2f}: the arrangement of the book's {BOOK['gm_id'][1]:g},
        {BOOK['gm_id'][0]:g} and {BOOK['gm_id'][2]:g} S/A. The widths are ID/JD with the three current densities of the book's code: M2 and M3
        diode-connected (VDS = VGS), M1 at VGS = VDS = VGS2 - VR, its bulk tied to its source as the book's lookup (without VSB) assumes. With the bulk of
        M1 in the common substrate (VSB1 = VR) M1 would have to be {d_sub['W1'] * 1e6:.0f} µm wide, {d_sub['W1'] / d['W1']:.1f} times more, to
        compensate its higher threshold ({sub_sim['m2_id'] * 1e6:.1f} µA in ngspice with that width).
    """)

    # Figure 5.2: the relation between the lower mirror's input and output current
    id1 = np.linspace(0.2e-6, 60e-6, 300)
    vgs1 = nch.lookup_vgs(ID_W=id1 / d["W1"], VDS=0.3, L=bc.L)
    for _ in range(6):
        vgs1 = nch.lookup_vgs(ID_W=id1 / d["W1"], VDS=vgs1, L=bc.L)
    vgs2 = vgs1 + bc.R * id1
    id2 = d["W2"] * nch.lookup("ID_W", VGS=vgs2, VDS=vgs2, L=bc.L)
    fig, ax = figure(size=(5.2, 3.8))
    ax.plot(id2 * 1e6, id1 * 1e6, "k-")
    ax.plot([0, 60], [0, 60], "k--")
    marks = np.arange(5e-6, 55e-6, 5e-6)
    ax.plot(np.interp(marks, id1, id2) * 1e6, marks * 1e6, "k+", ms=7)
    ax.plot(bc.ID * 1e6, bc.ID * 1e6, "ko", mfc="none", ms=9)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.set_xlabel("ID2 (µA)")
    ax.set_ylabel("ID1 (µA)")
    ax.grid(True, alpha=0.4)
    rep.figure(fig, "mirror", "Output current ID1 of the lower current mirror (M1 with R) against its input current ID2, from the lookup "
               "tables (the book's Figure 5.2): the dashed line is ID1 = ID2, the circle the equilibrium that the upper mirror forces.")

    # ---- ngspice -------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    sim = lv_sim
    gm_id_sim = {k: sim[f"m{k}_gm"] / sim[f"m{k}_id"] for k in (1, 2, 3)}
    rep.text(f"""
        Start-up. The circuit has a second DC solution with every current zero; the book leaves out the start-up circuit that avoids it. ngspice
        is given the lookup values as start-up condition (`.nodeset v(g) = v(p) = VGS2`, `v(s) = VR`), which puts its DC solver on the intended
        solution, and each step of a sweep starts from the previous one. The zero state is not stable in these models: the lower mirror has a current
        gain of W1/W2 = {ratio:.1f} at small currents, where the drop across R is negligible, so the loop gain of the two mirrors exceeds one. With
        the zero state as start-up condition (`.nodeset v(g) = 0`, `v(p) = VDD`) the DC solver still ends at ID2 = {zero_sim['m2_id'] * 1e6:.2f} µA, and a
        transient that starts from it (all currents zero, VDD = {bc.VDD:g} V from t = 0) leaves it by itself (below).
    """)
    rep.compare([
        ("VGS2 (V)", d["VGS2"], sim["v(g)"]),
        ("VR (V)", bc.VR, sim["v(s)"]),
        ("VSG3 (V)", d["VSG3"], bc.VDD - sim["v(p)"]),
        ("VDS1 (V)", d["VGS2"] - bc.VR, sim["m1_vds"]),
        ("ID1 (µA)", bc.ID * 1e6, sim["m1_id"] * 1e6),
        ("ID2 (µA)", bc.ID * 1e6, sim["m2_id"] * 1e6),
        ("ID3 (µA)", bc.ID * 1e6, sim["m3_id"] * 1e6),
        ("ID4 (µA)", bc.ID * 1e6, sim["m4_id"] * 1e6),
        ("(gm/ID)2 (S/A)", d["gm_id2"], gm_id_sim[2]),
        ("(gm/ID)1 (S/A)", d["gm_id1"], gm_id_sim[1]),
        ("(gm/ID)3 (S/A)", d["gm_id3"], gm_id_sim[3]),
        ("gm2 (µS)", gm2_lookup * 1e6, sim["m2_gm"] * 1e6),
    ], caption=f"Operating point at 27 °C: W1, W2, W3 = {d['W1'] * 1e6:.2f}, {d['W2'] * 1e6:.2f}, {d['W3'] * 1e6:.2f} µm "
               f"({nch.fingers(d['W1'])}, {nch.fingers(d['W2'])}, {pch.fingers(d['W3'])} fingers), M1's bulk at its source.")

    # temperature
    t = read_sweep(spice.run("ex5_01_temp", sweep_deck(nch, pch, d, "dc temp -40 125 2.5")).raw("ex5_01_sweep.raw"), "temp-sweep", nch, pch)
    k27 = int(np.argmin(np.abs(t["x"] - 27)))
    lookup_t = {temp: bc.solve(tech.device("sg13_lv_nmos", "tt", temp), tech.device("sg13_lv_pmos", "tt", temp), d) for temp in TEMPERATURES}
    marker_t = (np.array(TEMPERATURES, dtype=float), np.array([lookup_t[x]["ID2"] for x in TEMPERATURES]),
                np.array([lookup_t[x]["gm2"] for x in TEMPERATURES]))
    rep.figure(four_panels(t["x"], t["id2"], t["gm2"], k27, marker_t, "Temperature (°C)", (-40, 125)), "temperature",
               "ID2 (a) and gm2 (b) of the circuit against temperature in ngspice (the book's Figure 5.5), with the percentage deviations (c, d) shown the percentage deviations from "
               "the value at 27 °C (circle). Squares: the lookup solution of Example 5.10's procedure with the tt tables of each temperature.")

    # the book's EKV analysis of the temperature dependence: equations (5.3) and (5.4), Figure 5.3
    ekv_points = []
    for temp in TEMPERATURES:
        sol = lookup_t[temp]
        gm_id_max = float(np.nanmax(tech.device("sg13_lv_nmos", "tt", temp).lookup("GM_ID", L=bc.L, VDS=sol["VGS2"])))
        rho = sol["gm2"] / sol["ID2"] / gm_id_max
        ekv_points.append((rho, sol["gm2"] * bc.R, ekv_f(rho, ratio)))
    ekv_points = np.array(ekv_points)
    fig, ax = figure(size=(6.0, 3.8))
    rho = np.linspace(0.005, 0.999, 300)
    for width_ratio in (2, 5, 10, 20):
        ax.plot(rho, ekv_f(rho, width_ratio), "k-")
        ax.plot(0, 2 * (1 - width_ratio ** -0.5), "k*", ms=6)
        ax.plot(1, np.log(width_ratio), "ko", mfc="none", ms=6)
        ax.text(0.97, ekv_f(0.9, width_ratio) + 0.08, f"W1/W2 = {width_ratio}", ha="right", fontsize=8)
    ax.plot(rho, ekv_f(rho, ratio), "--", color="tab:gray", label=f"W1/W2 = {ratio:.1f} (this design)")
    ax.plot(ekv_points[:, 0], ekv_points[:, 1], "s", color="tab:red", ms=5, label="gm2 R from the tables at -40, 27, 125 °C")
    ax.set_xlabel("ρ = (gm/ID)2 / (gm/ID)max")
    ax.set_ylabel("F = gm2 R")
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="upper left", fontsize=8)
    rep.figure(fig, "ekv", "The factor F of equation (5.3) against the normalized transconductance efficiency ρ of M2 for four width ratios "
               "(the book's Figure 5.3; asterisks: equation (5.6), circles: (5.5)), the ratio of this design, and gm2 R of the lookup solution "
               "at three temperatures.")
    # supply
    s = read_sweep(spice.run("ex5_01_supply", sweep_deck(nch, pch, d, "dc VDD 1.08 1.32 0.01")).raw("ex5_01_sweep.raw"), "v(v-sweep)", nch, pch)
    k12 = int(np.argmin(np.abs(s["x"] - bc.VDD)))
    lookup_v = {f: bc.solve(nch, pch, d, vdd=bc.VDD * f) for f in SUPPLY_FACTORS}
    marker_v = (np.array([bc.VDD * f for f in SUPPLY_FACTORS]), np.array([lookup_v[f]["ID2"] for f in SUPPLY_FACTORS]),
                np.array([lookup_v[f]["gm2"] for f in SUPPLY_FACTORS]))
    rep.figure(four_panels(s["x"], s["id2"], s["gm2"], k12, marker_v, "VDD (V)", (1.08, 1.32)), "supply",
               "ID2 (a) and gm2 (b) against the supply voltage in ngspice (the book's Figure 5.6), with the percentage deviations (c, d) shown the percentage deviations from "
               "the value at 1.2 V (circle). Squares: the lookup solution at 0.9, 1.0 and 1.1 times VDD.")

    def at(x, key, value):
        return float(np.interp(value, x["x"], x[key]))

    lo, hi, glo, ghi = at(t, "id2", -40), at(t, "id2", 125), at(t, "gm2", -40), at(t, "gm2", 125)
    id27, gm27 = t["id2"][k27], t["gm2"][k27]
    rep.compare([
        ("ID2 at -40 °C (µA)", lookup_t[-40]["ID2"] * 1e6, lo * 1e6),
        ("ID2 at 125 °C (µA)", lookup_t[125]["ID2"] * 1e6, hi * 1e6),
        ("gm2 at -40 °C (µS)", lookup_t[-40]["gm2"] * 1e6, glo * 1e6),
        ("gm2 at 125 °C (µS)", lookup_t[125]["gm2"] * 1e6, ghi * 1e6),
        ("VGS2 at -40 °C (V)", lookup_t[-40]["VGS2"], at(t, "g", -40)),
        ("VGS2 at 125 °C (V)", lookup_t[125]["VGS2"], at(t, "g", 125)),
        ("ID2 at VDD = 1.08 V (µA)", lookup_v[0.9]["ID2"] * 1e6, at(s, "id2", 1.08) * 1e6),
        ("ID2 at VDD = 1.32 V (µA)", lookup_v[1.1]["ID2"] * 1e6, at(s, "id2", 1.32) * 1e6),
        ("gm2 at VDD = 1.08 V (µS)", lookup_v[0.9]["gm2"] * 1e6, at(s, "gm2", 1.08) * 1e6),
        ("gm2 at VDD = 1.32 V (µS)", lookup_v[1.1]["gm2"] * 1e6, at(s, "gm2", 1.32) * 1e6),
    ], caption="The circuit at the temperature and supply extremes: Example 5.10's lookup procedure (tt tables of -40 °C and 125 °C; the 27 °C "
               "tables at 0.9 and 1.1 times VDD) against the sweeps.")
    rows = [
        ["ID2 at -40 °C", "-20 %", f"{percent(lo, id27):+.1f} %"],
        ["ID2 at 125 °C", "+30 %", f"{percent(hi, id27):+.1f} %"],
        ["gm2 at -40 °C", "+0.5 %", f"{percent(glo, gm27):+.1f} %"],
        ["gm2 at 125 °C", "-0.8 %", f"{percent(ghi, gm27):+.1f} %"],
        ["ID2 at VDD = 1.08 V", "-6 %", f"{percent(at(s, 'id2', 1.08), s['id2'][k12]):+.1f} %"],
        ["ID2 at VDD = 1.32 V", "+5 %", f"{percent(at(s, 'id2', 1.32), s['id2'][k12]):+.1f} %"],
        ["gm2 at VDD = 1.08 V", "-4 %", f"{percent(at(s, 'gm2', 1.08), s['gm2'][k12]):+.1f} %"],
        ["gm2 at VDD = 1.32 V", "+3.5 %", f"{percent(at(s, 'gm2', 1.32), s['gm2'][k12]):+.1f} %"],
    ]
    rep.table(["Change relative to 27 °C and 1.2 V", "Book (65 nm; Figures 5.5 and 5.6)", "IHP SG13G2, ngspice"], rows,
              caption="Sensitivity to temperature and supply.")

    # start-up transient from the zero state
    zero = deck(nch, pch, d, ["save v(g) v(p) v(s)", "tran 1n 5u uic", "write ex5_01_startup.raw"], nodeset=False)
    zero.insert(zero.index(".control"), f".ic v(g)=0 v(p)={bc.VDD} v(s)=0")
    up = spice.run("ex5_01_startup", zero).raw("ex5_01_startup.raw")
    tt, i1 = up["time"].real, up["v(s)"].real / bc.R
    k = int(np.argmax(i1 >= 0.9 * i1[-1]))
    t90 = float(np.interp(0.9 * i1[-1], i1[k - 1:k + 1], tt[k - 1:k + 1]))
    fig, ax = figure(size=(6.4, 3.4))
    ax.plot(tt * 1e6, i1 * 1e6, "k-", label="ID1 = V(s)/R")
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("ID1 (µA)")
    ax.grid(True, alpha=0.4)
    twin = ax.twinx()
    twin.plot(tt * 1e6, up["v(g)"].real, "-", color="tab:gray", label="V(g)")
    twin.set_ylabel("V(g) (V)")
    ax.legend(loc="center left", fontsize=8)
    twin.legend(loc="center right", fontsize=8)
    rep.figure(fig, "startup", "Power-up from the zero-current state in ngspice: the current ID1 = V(s)/R and the gate voltage of M1 and M2.")
    rep.text(f"""
        The transient reaches 90 % of its final current after {t90 * 1e6:.2f} µs and ends at ID1 = {i1[-1] * 1e6:.2f} µA, the point of the DC analysis
        ({sim['m1_id'] * 1e6:.2f} µA): gmin and the models' subthreshold currents are enough to leave the zero state in a simulation. A real chip still needs
        the book's start-up circuit.
    """)

    # how the temperature drift depends on the inversion level of M2
    scan = np.array([6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
    drift = []
    for g in scan:
        dg = {key: float(v) for key, v in bc.sweep(nch, pch, g).items()}
        x = read_sweep(spice.run("ex5_01_drift", sweep_deck(nch, pch, dg, "dc temp -40 125 5")).raw("ex5_01_sweep.raw"), "temp-sweep", nch, pch)
        k = int(np.argmin(np.abs(x["x"] - 27)))
        drift.append([percent(x["id2"][0], x["id2"][k]), percent(x["id2"][-1], x["id2"][k]),
                      percent(x["gm2"][0], x["gm2"][k]), percent(x["gm2"][-1], x["gm2"][k])])
    drift = np.array(drift)
    fig, ax = figure(1, 2, size=(7.4, 3.4))
    for axis, columns, label in ((ax[0], (0, 1), "Change of ID2 vs 27 °C (%)"), (ax[1], (2, 3), "Change of gm2 vs 27 °C (%)")):
        axis.plot(scan, drift[:, columns[0]], "k-o", ms=4, label="-40 °C")
        axis.plot(scan, drift[:, columns[1]], "k--s", ms=4, label="125 °C")
        axis.axvline(d["gm_id2"], color="tab:red", linewidth=0.8, linestyle=":")
        axis.set_xlabel("(gm/ID)2 (S/A)")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.4)
        axis.legend(fontsize=8)
    rep.figure(fig, "drift", f"Change of ID2 and gm2 at -40 °C and 125 °C with the design of every point of the sweep simulated in ngspice "
               f"(dotted: the W2 = {eng(W2_BOOK, 'm')} design).")

    # ---- differences -------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.text(f"""
        The flow is the book's. At the same width W2 = {eng(W2_BOOK, 'm')} the IHP device sits at {d['gm_id2']:.2f} S/A (book {BOOK['gm_id'][1]:g}), with
        W1 = {d['W1'] * 1e6:.1f} µm (book {BOOK['W1'] * 1e6:.1f}) and W3 = {d['W3'] * 1e6:.2f} µm (book {BOOK['W3'] * 1e6:.2f}); VGS2 is {d['VGS2']:.3f} V (book
        {BOOK['VGS2']:.3f} V in Example 5.10), the p-channel mirror taking the rest of the supply. The simulated ID2 is {sim['m2_id'] * 1e6:.1f} µA (book
        {BOOK['ID2'] * 1e6:.1f} µA) and gm2 {sim['m2_gm'] * 1e6:.0f} µS (the book quotes {BOOK['gm2_ex510'] * 1e6:.1f} µS in Example 5.10 and shows about 725 µS in
        Figure 5.5).
    """)
    rep.text(f"""
        The current follows the book's trend: ID2 changes by {percent(lo, id27):+.0f} % at -40 °C and {percent(hi, id27):+.0f} % at 125 °C (book -20 % and
        +30 %), as it should for a current proportional to the absolute temperature. The transconductance is stabilized less well than in the book:
        gm2 changes by {percent(glo, gm27):+.1f} % and {percent(ghi, gm27):+.1f} % (book +0.5 % and -0.8 %). This does not depend on the pick: the drift
        is {drift[:, 2].min():+.1f} to {drift[:, 2].max():+.1f} % at -40 °C and {drift[:, 3].min():+.1f} to {drift[:, 3].max():+.1f} % at 125 °C for every
        (gm/ID)2 from {scan[0]:g} to {scan[-1]:g} S/A. Nor does the book's EKV analysis predict it: equation (5.3) with the inversion level of M2 that the
        tables give at each temperature (ρ = {ekv_points[0, 0]:.2f}, {ekv_points[1, 0]:.2f}, {ekv_points[2, 0]:.2f}) puts F = gm2 R at
        {percent(ekv_points[0, 2], ekv_points[1, 2]):+.1f} % and {percent(ekv_points[2, 2], ekv_points[1, 2]):+.1f} % of its 27 °C value, where the tables give
        {percent(ekv_points[0, 1], ekv_points[1, 1]):+.1f} % and {percent(ekv_points[2, 1], ekv_points[1, 1]):+.1f} % (and F itself lies
        {-percent(ekv_points[1, 1], ekv_points[1, 2]):.1f} % below the EKV value at 27 °C). The PSP model of this process departs from the EKV picture, which
        has equal thresholds and drain voltages for M1 and M2 (here VDS1 = {sim['m1_vds']:.2f} V and VDS2 = {sim['m2_vds']:.2f} V); I did not isolate
        which effect carries the extra drift. R is an ideal resistor here; a real polysilicon resistor adds its temperature coefficient to gm2 = F/R. The
        supply sensitivity is of the book's size: M1 and M4 absorb the change of VDD, and their finite output conductance moves ID2.
    """)
    rep.text("""
        Not in the book: the HV attempt, the bulk of M1 (a separate well, as the book assumes; an isolated p-well needs a buried n-layer ring in a
        p-substrate process) and the start-up transient. The book's remark that M5 and M6a,b must have the channel length of M2 for the gm of the pair
        to follow gm2 (equation 5.7) is not simulated here.
    """)

    for key, value, unit in (("ID", bc.ID, "A"), ("R", bc.R, "Ω"), ("L", bc.L, "m"), ("W1", d["W1"], "m"), ("W2", d["W2"], "m"),
                             ("W3", d["W3"], "m"), ("gm_id2", d["gm_id2"], "S/A"), ("VGS2", d["VGS2"], "V"),
                             ("gm2", sim["m2_gm"], "S"), ("ID2_ngspice", sim["m2_id"], "A"),
                             ("dID2_cold_percent", percent(lo, id27), "%"), ("dID2_hot_percent", percent(hi, id27), "%"),
                             ("dgm2_cold_percent", percent(glo, gm27), "%"), ("dgm2_hot_percent", percent(ghi, gm27), "%")):
        rep.value(key, value, unit)
    rep.value("devices", ["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.summary(
        f"Constant-gm bias, ID = {eng(bc.ID, 'A')} from {bc.VDD:g} V",
        f"W1/W2/W3 = {d['W1'] * 1e6:.1f}/{d['W2'] * 1e6:.1f}/{d['W3'] * 1e6:.2f} µm at L = {bc.L * 1e6:.1f} µm, R = {eng(bc.R, 'Ω')}; "
        f"ID2 = {sim['m2_id'] * 1e6:.1f} µA, gm2 = {sim['m2_gm'] * 1e6:.0f} µS; -40 to 125 °C: ID2 {percent(lo, id27):+.0f} to "
        f"{percent(hi, id27):+.0f} %, gm2 {percent(glo, gm27):+.1f} to {percent(ghi, gm27):+.1f} %",
        devices=["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.save()


if __name__ == "__main__":
    main()
