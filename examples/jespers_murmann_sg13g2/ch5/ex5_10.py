"""Example 5.10: the constant-gm bias circuit of Example 5.1 across process corners.

Book: the circuit sized in Example 5.1 (ID = 50 uA, R = 2 kOhm, VDD = 1.2 V, all L = 0.5 um, W1 = 82.59 um,
W2 = 15 um, W3 = 6.985 um) is put into the fast/cold and slow/hot corners; the changes of the gate voltage, the
currents and gm2 are found with the lookup tables by shifting VGS2 until ID1 = ID3, and compared with SPICE in
Table 5.15 (VGS2 -30 mV / +16 mV, ID1 -22.5 % / +33.7 %, ID2 -21.0 % / +31.5 %, gm2 +4.0 % / -4.2 %, SPICE within
1.5 points).
"""

import numpy as np

import _bias_circuit as bc
from bookkit import Report, eng, figure, spice, tech

W2_BOOK = 15e-6
CONDITIONS = {"Fast/cold": ("ff", -40), "Slow/hot": ("ss", 125)}
NOMINAL = ("tt", 27)
CORNERS = ("tt", "ff", "ss", "sf", "fs")
TEMPERATURES = (-40, 27, 125)
COLORS = {"tt": "k", "ff": "tab:blue", "ss": "tab:red", "sf": "tab:green", "fs": "tab:orange"}
BOOK = {"W1": 82.59e-6, "W3": 6.985e-6, "VGS2": 0.5137, "gm2": 658.8e-6}


def percent(value, nominal):
    return 100 * (value / nominal - 1)


def simulate(corner, temperature, nch, pch, d, guess):
    """The circuit at one corner and temperature; the lookup solution is the start-up condition."""
    lines = [f"* Example 5.10: constant-gm bias circuit, {corner} {temperature} C", *tech.header(nch, pch),
             *bc.core(nch, pch, d), f"VDD vdd 0 {bc.VDD}",
             f".nodeset v(g)={guess['VGS2']:.6g} v(p)={guess['Vp']:.6g} v(s)={guess['VR']:.6g}", ".control", "op"]
    for name, mos in (("M1", nch), ("M2", nch), ("M3", pch), ("M4", pch)):
        lines += spice.operating_point(name, mos, ["id", "gm", "vgs", "vds"])
    tag = f"m{-temperature}" if temperature < 0 else f"{temperature}"
    return spice.run(f"ex5_10_{corner}_{tag}", [*lines, "print v(g) v(p) v(s)", ".endc", ".end"])


def all_conditions(d, nch27, pch27):
    """Example 5.10's lookup solution and an ngspice operating point at every corner and temperature
    (the tables of each are read once and dropped), the Matlab-style search curves of three of them, and
    the transconductance of M2 at a fixed current for comparison."""
    lookup, sim, curves, constant_id = {}, {}, {}, {}
    for corner in CORNERS:
        for temperature in TEMPERATURES:
            key = (corner, temperature)
            if key == NOMINAL:
                nch, pch = nch27, pch27
            else:
                nch, pch = tech.Mos("sg13_lv_nmos", corner, temperature), tech.Mos("sg13_lv_pmos", corner, temperature)
            lookup[key] = bc.solve(nch, pch, d)
            sim[key] = simulate(corner, temperature, nch, pch, d, lookup[key])
            if key == NOMINAL or key in CONDITIONS.values():
                grid = lookup[key]["VGS2"] + np.linspace(-0.06, 0.06, 41)
                curves[key] = (grid, bc.currents(nch, pch, d, grid))
                constant_id[key] = bc.ID * float(nch.lookup("GM_ID", ID_W=bc.ID / d["W2"], VDS=d["VGS2"], L=bc.L))
    return lookup, sim, curves, constant_id


def hv_conditions(w2):
    """The 3.3 V pair at the nominal condition and the two corners: its design at W2 and the lookup solutions."""
    out = {}
    nch, pch = tech.Mos("sg13_hv_nmos", *NOMINAL), tech.Mos("sg13_hv_pmos", *NOMINAL)
    design = bc.at_width(nch, pch, w2)
    out[NOMINAL] = bc.solve(nch, pch, design)
    for key in CONDITIONS.values():
        nch, pch = tech.Mos("sg13_hv_nmos", *key), tech.Mos("sg13_hv_pmos", *key)
        out[key] = bc.solve(nch, pch, design)
    return design, out


def cell(value, nominal, scale, relative):
    """A cell of Table 5.15: the value and its change from the nominal one."""
    change = f"{percent(value, nominal):+.1f} %" if relative else f"{(value - nominal) * scale:+.0f} mV"
    return f"{value * scale:.4g} ({change})"


def main():
    rep = Report("5.10", "Constant transconductance bias circuit performance across process corners", pages="298-306")
    nch27, pch27 = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    d = bc.at_width(nch27, pch27, W2_BOOK)  # the design of Example 5.1
    lookup, sim, curves, constant_id = all_conditions(d, nch27, pch27)
    dh, hv = hv_conditions(W2_BOOK)
    tech._table.cache_clear()  # the corner tables are not needed any more
    fc, sh = CONDITIONS["Fast/cold"], CONDITIONS["Slow/hot"]
    nom, ns = lookup[NOMINAL], sim[NOMINAL]

    rep.text(f"""
        Book: the constant-gm bias circuit of Example 5.1 (ID = {eng(bc.ID, 'A')}, R = {eng(bc.R, 'Ω')}, VDD = {bc.VDD:g} V, all L = {eng(bc.L, 'm')}; in the
        book W1 = {BOOK['W1'] * 1e6:.2f} µm, W2 = {W2_BOOK * 1e6:g} µm, W3 = {BOOK['W3'] * 1e6:.3f} µm, VGS2 = {BOOK['VGS2'] * 1e3:.1f} mV, gm2 =
        {BOOK['gm2'] * 1e6:.1f} µS) is put into the fast/cold and slow/hot corners with its widths and R unchanged. The book finds the changes of VGS2, ID1, ID2
        and gm2 in Matlab by shifting VGS2 until ID1 = ID3, and compares them with SPICE in Table 5.15: VGS2 -30 mV and +16 mV, ID1 -22.5 % and +33.7 %, ID2
        -21.0 % and +31.5 %, gm2 +4.0 % and -4.2 % (the printed table gives the gm2 changes the opposite signs; its values 685 and 631 µS lie above and below the
        nominal 658.8 µS), SPICE within 1.5 points. Here the corners are ff at -40 °C and ss at 125 °C.
    """)

    # ---- device choice -----------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rows = {}
    for name, design, results in (("sg13_lv_nmos + sg13_lv_pmos", d, lookup), ("sg13_hv_nmos + sg13_hv_pmos", dh, hv)):
        base = results[NOMINAL]
        f, s = results[fc], results[sh]
        rows[name] = {
            "W3 (µm)": f"{design['W3'] * 1e6:.4g}" if design["W3"] < 1e-2 else f"{design['W3'] * 1e6:.0f}",
            "dVGS2 fast/cold (mV)": (f["VGS2"] - base["VGS2"]) * 1e3, "dVGS2 slow/hot (mV)": (s["VGS2"] - base["VGS2"]) * 1e3,
            "dID2 fast/cold (%)": percent(f["ID2"], base["ID2"]), "dID2 slow/hot (%)": percent(s["ID2"], base["ID2"]),
            "dgm2 fast/cold (%)": percent(f["gm2"], base["gm2"]), "dgm2 slow/hot (%)": percent(s["gm2"], base["gm2"]),
            "verdict": "meets the specification (Example 5.1)" if design is d else f"excluded in Example 5.1: W3 = {design['W3'] * 1e3:.1f} mm for the same W2",
        }
    rep.candidates(rows, "sg13_lv_nmos + sg13_lv_pmos", caption=(
        "The lookup solution of the same circuit (widths of Example 5.1, W2 = 15 µm) for each device family in the two corner conditions, as changes "
        "from the family's own tt, 27 °C solution."))
    rep.text(f"""
        The criterion here is the spread of gm2 over the corners, among the devices that meet the specification. The circuit and its specification are
        Example 5.1's: a 1.2 V supply and L = {eng(bc.L, 'm')}, which exclude the 3.3 V pair (it would need W3 = {dh['W3'] * 1e3:.1f} mm). That pair, with M3 in weak inversion
        at {dh['gm_id3']:.1f} S/A, would in fact have the smaller gm2 spread, {percent(hv[fc]['gm2'], hv[NOMINAL]['gm2']):+.1f} % and {percent(hv[sh]['gm2'], hv[NOMINAL]['gm2']):+.1f} %
        against {percent(lookup[fc]['gm2'], nom['gm2']):+.1f} % and {percent(lookup[sh]['gm2'], nom['gm2']):+.1f} % for the LV pair, but a larger spread of the current. The LV pair
        is the device.
    """)

    # ---- design: Example 5.10's procedure -------------------------------------------------------------------------
    rep.heading("Design")
    rep.text(f"""
        The sizes are those of Example 5.1: W1 = {d['W1'] * 1e6:.2f} µm, W2 = {d['W2'] * 1e6:.2f} µm, W3 = W4 = {d['W3'] * 1e6:.3f} µm and R = {eng(bc.R, 'Ω')}, found with the
        tt tables at 27 °C. At a corner the book's procedure runs on that corner's tables: VGS2 is shifted and gives ID2 of M2; the gate voltage of M4 that carries ID2 at
        VSD4 = VDD - VGS2 gives the current ID3 of the diode-connected M3 and with it (Kirchhoff's law at the drain of M1) the drop R ID3 across R; the gate and drain
        voltages of M1 are then known and give ID1. VGS2 is adjusted until ID1 = ID3 (Figure 5.10-1).
    """)
    fig, ax = figure(1, 3, size=(9.0, 3.3), sharey=True)
    for axis, (name, key) in zip(ax, (("Nominal", NOMINAL), *CONDITIONS.items())):
        grid, c = curves[key]
        axis.plot(grid * 1e3, c["ID1"] * 1e6, "k-", label="ID1 (from VGS2 and R ID3)")
        axis.plot(grid * 1e3, c["ID3"] * 1e6, "k--", label="ID3 (from ID2)")
        axis.plot(lookup[key]["VGS2"] * 1e3, lookup[key]["ID1"] * 1e6, "o", mfc="none", mec="tab:red", ms=8)
        axis.set_title(f"{name}: {key[0]}, {key[1]} °C", fontsize=9)
        axis.set_xlabel("VGS2 (mV)")
    ax[0].set_ylabel("Current (µA)")
    ax[0].legend(fontsize=7, loc="upper left")
    rep.figure(fig, "procedure", "The book's Matlab procedure at the nominal condition and the two corners: ID1 and ID3 against the assumed VGS2; the circle marks the "
               "VGS2 where they are equal.")

    # ---- ngspice check: Table 5.15 ---------------------------------------------------------------------------------
    rep.heading("ngspice check")
    headers = ["Quantity"]
    for name in CONDITIONS:
        headers += [f"{name}: lookup tables", f"{name}: ngspice"]
    table = []
    for quantity, scale, key_l, key_s, relative in (("gate voltage VGS2 (mV)", 1e3, "VGS2", "v(g)", False), ("current ID1 (µA)", 1e6, "ID1", "m1_id", True),
                                                     ("current ID2 (µA)", 1e6, "ID2", "m2_id", True), ("transconductance gm2 (µS)", 1e6, "gm2", "m2_gm", True)):
        row = [quantity]
        for key in CONDITIONS.values():
            row += [cell(lookup[key][key_l], nom[key_l], scale, relative), cell(sim[key][key_s], ns[key_s], scale, relative)]
        table.append(row)
    rep.table(headers, table, caption=(
        f"Table 5.15 for this process: value and change from the nominal condition of the same method (tt, 27 °C: VGS2 = {nom['VGS2'] * 1e3:.1f} mV, ID1 = {nom['ID1'] * 1e6:.2f} µA, "
        f"ID2 = {nom['ID2'] * 1e6:.2f} µA, gm2 = {nom['gm2'] * 1e6:.1f} µS in the tables; {ns['v(g)'] * 1e3:.1f} mV, {ns['m1_id'] * 1e6:.2f} µA, {ns['m2_id'] * 1e6:.2f} µA, "
        f"{ns['m2_gm'] * 1e6:.1f} µS in ngspice)."))
    compare = []
    for name, key in (("nominal", NOMINAL), ("fast/cold", fc), ("slow/hot", sh)):
        compare += [(f"VGS2 {name} (V)", lookup[key]["VGS2"], sim[key]["v(g)"]), (f"ID1 {name} (µA)", lookup[key]["ID1"] * 1e6, sim[key]["m1_id"] * 1e6),
                    (f"ID2 {name} (µA)", lookup[key]["ID2"] * 1e6, sim[key]["m2_id"] * 1e6), (f"gm2 {name} (µS)", lookup[key]["gm2"] * 1e6, sim[key]["m2_gm"] * 1e6)]
    rep.compare(compare, caption="The same results as values: the lookup solution against ngspice at the nominal condition and the two corners.")

    fig, ax = figure(1, 2, size=(7.6, 3.6))
    for corner in CORNERS:
        for axis, key_l, key_s in ((ax[0], "ID2", "m2_id"), (ax[1], "gm2", "m2_gm")):
            axis.plot(TEMPERATURES, [sim[corner, t][key_s] * 1e6 for t in TEMPERATURES], "-", color=COLORS[corner], marker="o", ms=4, label=corner)
            axis.plot(TEMPERATURES, [lookup[corner, t][key_l] * 1e6 for t in TEMPERATURES], "s", mfc="none", mec=COLORS[corner], ms=8)
    ax[0].set_ylabel("ID2 (µA)")
    ax[1].set_ylabel("gm2 (µS)")
    for axis in ax:
        axis.set_xlabel("Temperature (°C)")
        axis.set_xticks(TEMPERATURES)
    ax[0].legend(title="corner", fontsize=8, ncol=2)
    rep.figure(fig, "corners", "ID2 and gm2 at all five corners and the three temperatures: ngspice (lines) and the lookup solution (open squares).")
    id2_all = {k: v["m2_id"] for k, v in sim.items()}
    gm2_all = {k: v["m2_gm"] for k, v in sim.items()}
    lo_id, hi_id, lo_gm, hi_gm = min(id2_all, key=id2_all.get), max(id2_all, key=id2_all.get), min(gm2_all, key=gm2_all.get), max(gm2_all, key=gm2_all.get)
    rep.table(["All 15 conditions (ngspice)", "Lowest", "Highest"],
              [["ID2 (µA)", f"{id2_all[lo_id] * 1e6:.1f} at {lo_id[0]}, {lo_id[1]} °C ({percent(id2_all[lo_id], ns['m2_id']):+.1f} %)",
                f"{id2_all[hi_id] * 1e6:.1f} at {hi_id[0]}, {hi_id[1]} °C ({percent(id2_all[hi_id], ns['m2_id']):+.1f} %)"],
               ["gm2 (µS)", f"{gm2_all[lo_gm] * 1e6:.0f} at {lo_gm[0]}, {lo_gm[1]} °C ({percent(gm2_all[lo_gm], ns['m2_gm']):+.1f} %)",
                f"{gm2_all[hi_gm] * 1e6:.0f} at {hi_gm[0]}, {hi_gm[1]} °C ({percent(gm2_all[hi_gm], ns['m2_gm']):+.1f} %)"]],
              caption="Extremes of ID2 and gm2 over the five corners at -40, 27 and 125 °C; the book's two conditions are the ff, -40 °C and ss, 125 °C entries.")
    worst_i = max(abs(percent(lookup[k][a], sim[k][b])) for k in sim for a, b in (("ID1", "m1_id"), ("ID2", "m2_id")))
    worst_g = max(abs(percent(lookup[k]["gm2"], sim[k]["m2_gm"])) for k in sim)
    worst_v = max(abs(lookup[k]["VGS2"] - sim[k]["v(g)"]) for k in sim) * 1e3
    cid = constant_id
    rep.text(f"""
        The lookup procedure and ngspice agree within {worst_i:.1f} % in ID1 and ID2, {worst_g:.1f} % in gm2 and {worst_v:.1f} mV in VGS2 at each of the 15 conditions.
        As in the book the transconductance is much less sensitive than the current: in the two conditions gm2 changes by {percent(sim[fc]['m2_gm'], ns['m2_gm']):+.1f} %
        and {percent(sim[sh]['m2_gm'], ns['m2_gm']):+.1f} % while ID2 changes by {percent(sim[fc]['m2_id'], ns['m2_id']):+.1f} % and {percent(sim[sh]['m2_id'], ns['m2_id']):+.1f} %.
        A fixed current of {eng(bc.ID, 'A')} in the same M2 would give gm = {cid[fc] * 1e6:.0f} µS and {cid[sh] * 1e6:.0f} µS ({percent(cid[fc], cid[NOMINAL]):+.1f} % and
        {percent(cid[sh], cid[NOMINAL]):+.1f} % of the nominal {cid[NOMINAL] * 1e6:.0f} µS, from the tables; the book's tables give about ±30 % for its 100 nm device). The
        circuit cuts the largest change of gm from {max(abs(percent(cid[fc], cid[NOMINAL])), abs(percent(cid[sh], cid[NOMINAL]))):.0f} % to
        {max(abs(percent(sim[fc]['m2_gm'], ns['m2_gm'])), abs(percent(sim[sh]['m2_gm'], ns['m2_gm']))):.0f} % here, from about 30 % to 4 % in the book.
    """)

    # ---- differences -----------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.text(f"""
        The method is the book's, on this process's tables: VGS2 moves by {(lookup[fc]['VGS2'] - nom['VGS2']) * 1e3:+.0f} mV and {(lookup[sh]['VGS2'] - nom['VGS2']) * 1e3:+.0f} mV
        (book -30 mV and +16 mV), ID2 by {percent(lookup[fc]['ID2'], nom['ID2']):+.1f} % and {percent(lookup[sh]['ID2'], nom['ID2']):+.1f} % (book -21.0 % and +31.5 %) and
        gm2 by {percent(lookup[fc]['gm2'], nom['gm2']):+.1f} % and {percent(lookup[sh]['gm2'], nom['gm2']):+.1f} % (book +4.0 % and -4.2 %). The IHP corners change the current
        less than the book's, and the transconductance more: Example 5.1 found a drift of gm2 with temperature alone ({percent(lookup['tt', -40]['gm2'], nom['gm2']):+.1f} % at
        -40 °C and {percent(lookup['tt', 125]['gm2'], nom['gm2']):+.1f} % at 125 °C in tt), which the corners' own effect adds to. The agreement of the lookup procedure with
        simulation is as good as the book's (ID2: {max(abs(percent(lookup[k]['ID2'], sim[k]['m2_id'])) for k in (fc, sh)):.1f} % at most here, 1.5 points there). R is an ideal
        resistor, as in the book.
    """)

    for name, key in (("fast_cold", fc), ("slow_hot", sh)):
        rep.value(f"VGS2_{name}", sim[key]["v(g)"], "V")
        rep.value(f"ID2_{name}", sim[key]["m2_id"], "A")
        rep.value(f"gm2_{name}", sim[key]["m2_gm"], "S")
        rep.value(f"dID2_{name}_percent", percent(sim[key]["m2_id"], ns["m2_id"]), "%")
        rep.value(f"dgm2_{name}_percent", percent(sim[key]["m2_gm"], ns["m2_gm"]), "%")
    for key in ("W1", "W2", "W3"):
        rep.value(key, d[key], "m")
    rep.value("devices", ["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.summary(
        "Constant-gm bias circuit across process corners (ff/-40 °C, ss/125 °C)",
        f"VGS2 {(sim[fc]['v(g)'] - ns['v(g)']) * 1e3:+.0f}/{(sim[sh]['v(g)'] - ns['v(g)']) * 1e3:+.0f} mV; ID2 {percent(sim[fc]['m2_id'], ns['m2_id']):+.0f}/"
        f"{percent(sim[sh]['m2_id'], ns['m2_id']):+.0f} %; gm2 {percent(sim[fc]['m2_gm'], ns['m2_gm']):+.1f}/{percent(sim[sh]['m2_gm'], ns['m2_gm']):+.1f} % "
        f"(fast/cold, slow/hot, ngspice)",
        devices=["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.save()


if __name__ == "__main__":
    main()
