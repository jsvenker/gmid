"""Example 5.8: charge amplifier sizing.

Book: size the charge amplifier of Figure 5.27 for fc = 3 GHz and an input noise of 50 pA/rtHz at fc with
the least current, CS = 1 pF, CFtot/C1 = 3, L = 100 nm, and validate it in SPICE (Figure 5.33). (65 nm:
at the optimum of Example 5.7, gm/ID = 21.9 S/A and fT = 7.5 GHz, so CS + CF = 3.30 pF, CF = 2.30 pF,
Cgg = 511 fF, gm = 24 mS, ID = 1.09 mA, W = 495 um, CB = 658 fF; SPICE: fc = 3.19 GHz, 49 pA/rtHz.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice, tech

import _chargeamp as ca

L = 0.13e-6  # the shortest channel in place of the book's 100 nm
RF_CELLS = 25  # parallel cells of the RF layout in the candidate comparison
CELLS = (1, 2, 5, 10, 25, 50, 100)
# The book's numbers for its 65 nm process (pages 294 to 296), for the comparison
BOOK = dict(gm_id=21.9, fT=7.5e9, ratio=0.155, gamma=0.7, cs_cf=3.30e-12, cf=2.30e-12, cgg=511e-15, gm=24e-3,
            ID=1.09e-3, JD=2.2, W=495e-6, cgd=164e-15, cb=658e-15, fo_buffer=3.5, gm_sim=23.6e-3, vds_sim=0.427,
            gain_db=-8.47, fc=3.19e9, noise=49e-12)


def simulate(name, mos, d, *, cells=1, cb=None):
    """Runs Figure 5.33 for the design `d` with the device `mos` (as `cells` parallel devices)."""
    sim = spice.run(name, ca.deck(mos, name, d, cells=cells, cb=cb))
    return sim, ca.measure(sim, name)


def rg_equivalent(sim, m, m_ref, d):
    """The noise of run `m` beyond that of the reference run `m_ref`, as a series resistance at the gate: the noise density of
    (5.24) grows by 4 k T Rg w^2 (CS + CF + Cgg)^2 when a resistance Rg joins the gate."""
    ctot = d["cs"] + d["cf"] + sim["m1_cgg"]
    return (m["noise"] ** 2 - m_ref["noise"] ** 2) / (4 * tech.kB * 300.15 * (2 * np.pi * ca.FC * ctot) ** 2)


def main():
    rep = Report("5.8", "Charge amplifier sizing", pages="294-297")
    spec = f"fc = {eng(ca.FC, 'Hz')}, {eng(ca.NOISE, 'A')}/rtHz at fc, CS = {eng(ca.CS, 'F')}, CFtot/C1 = {ca.FO:g}"
    rep.text(f"""
        The charge amplifier of Figure 5.27 (M1 with its bias current ID, a wideband unity-gain buffer, the feedback capacitor CF and the transducer's CS) is
        sized for {spec}, with the least current, at L = 100 nm, and checked in SPICE (Figure 5.33). The flow takes the inversion level of Example 5.7's
        optimum, then Cgg/(CS + CF) from (5.32) and CS + CF from (5.25); gm = wT Cgg, ID = gm/(gm/ID) and W = ID/JD follow, and the buffer's input
        capacitance from (5.21). The book's 65 nm result, with gamma = {BOOK['gamma']}: gm/ID = {BOOK['gm_id']} S/A, fT = {eng(BOOK['fT'], 'Hz')}, CS + CF = {eng(BOOK['cs_cf'], 'F')},
        CF = {eng(BOOK['cf'], 'F')}, Cgg = {eng(BOOK['cgg'], 'F')}, gm = {eng(BOOK['gm'], 'S')}, ID = {eng(BOOK['ID'], 'A')}, W = {BOOK['W'] * 1e6:.0f} µm, CB = {eng(BOOK['cb'], 'F')}.
        SPICE gives fc = {eng(BOOK['fc'], 'Hz')} and {eng(BOOK['noise'], 'A')}/rtHz at 3 GHz.
    """)

    # --- device choice -------------------------------------------------------------------------
    rep.heading("Device choice")
    cands = {ca.label(name, length): ca.candidate(name, length) for name, length in ca.CANDIDATES}
    sims = {}
    for i, (key, c) in enumerate(cands.items()):
        d = c["design"]
        if d is not None and np.isfinite(d["ID"]) and d["cb"] > 0:
            sims[key] = simulate(f"ex5_08_cand{i}", c["mos"], d, cells=RF_CELLS if c["mos"].rfmode else 1)

    def misses(key):
        """What the candidate's own simulation misses of the specification, as short texts."""
        if key not in sims:
            return []
        m = sims[key][1]
        return ([f"ngspice: {m['fc'] / 1e9:.2f} GHz < {ca.FC / 1e9:g}"] if m["fc"] < ca.FC else []) + \
               ([f"ngspice: {m['noise'] * 1e12:.1f} pA/rtHz > {ca.NOISE * 1e12:g}"] if m["noise"] > ca.NOISE else [])

    usable = [k for k, c in cands.items() if not c["flags"] and np.isfinite(c["figure"]) and not misses(k)]
    best_figure = min(cands[k]["figure"] for k in usable)
    chosen_key = min(usable, key=lambda k: (cands[k]["figure"], cands[k]["design"]["area"]))
    rows = {}
    for key, c in cands.items():
        d = c["design"]
        ok = d is not None and np.isfinite(d["ID"])
        verdict = [] if key == chosen_key or not np.isfinite(c["figure"]) else [f"{c['figure'] / best_figure:.2f}x the current at equal CS + CF"]
        verdict += c["flags"] + misses(key)
        m = sims[key][1] if key in sims else None
        rows[key] = {
            "gm/ID (S/A)": c["g"], "fT (GHz)": d["fT"] / 1e9 if d else None, "gamma": d["gamma"] if d else None,
            "current at equal CS + CF": c["figure"] / best_figure if np.isfinite(c["figure"]) else None,
            "ID (mA)": d["ID"] * 1e3 if ok else None, "W (µm)": d["W"] * 1e6 if ok else None,
            "CF (pF)": d["cf"] * 1e12 if ok else None, "CB (fF)": d["cb"] * 1e15 if ok else None, "CF/CB": d["buffer_fo"] if ok else None,
            "fc, ngspice (GHz)": m["fc"] / 1e9 if m else None, "noise at 3 GHz, ngspice (pA/rtHz)": m["noise"] * 1e12 if m else None,
            "verdict": "; ".join(verdict),
        }
    chosen = cands[chosen_key]
    name, mos, d = chosen["name"], chosen["mos"], chosen["design"]
    rep.candidates(rows, chosen_key, caption=(
        f"Every device at the K optimum (5.34) of Example 5.7 for the book's specification, sized with the flow of this example and simulated in Figure 5.33 as sized (the RF "
        f"variants as {RF_CELLS} parallel cells; none is simulated where CB would be negative). 'Current at equal CS + CF' is gamma K (5.33) relative to the best device. "
        f"The 3.3 V devices are at VDS = {tech.device('sg13_hv_nmos').vds_default:g} V, half their supply."), digits=3)
    pmos = cands[ca.label("sg13_lv_pmos", 0.13e-6)]
    hv = cands[ca.label("sg13_hv_nmos", 0.45e-6)]
    rf = cands[ca.label("sg13_lv_rf_nmos", 0.13e-6)]
    other_l = cands[ca.label("sg13_lv_nmos", 0.2e-6)]
    rf_noise = sims[ca.label("sg13_lv_rf_nmos", 0.13e-6)][1]["noise"]
    rep.text(f"""
        The criterion is the least drain current at the noise and bandwidth targets: gamma K, the factor of (5.33), ranks the devices at equal CS + CF, and a design
        counts only if its simulation meets both targets. {chosen_key} needs the least. The p-channel device needs {pmos['figure'] / best_figure:.1f} times the current at equal
        CS + CF (fT = {eng(pmos['design']['fT'], 'Hz')} at its optimum against {eng(d['fT'], 'Hz')}, gamma = {pmos['design']['gamma']:.2f} against {d['gamma']:.2f}), and its buffer would need a
        fan-out of {pmos['design']['buffer_fo']:.1f}, above the 2 to 5 of the book. The RF n-channel variant needs {rf['figure'] / best_figure:.2f} times by the tables and, with the gate
        resistance of its layout, reaches {rf_noise * 1e12:.1f} pA/rtHz in ngspice at these sizes (below). The same device at L = {other_l['L'] * 1e6:g} µm needs
        {other_l['figure'] / best_figure:.2f} times. The 3.3 V devices need a 3.3 V supply and are shown for information (the n-channel one would need {hv['figure'] / best_figure:.1f} times).
        L = {L * 1e6:g} µm is the length nearest to the book's 100 nm.
    """)

    # --- design ---------------------------------------------------------------------------------
    rep.heading("Design")
    ng = mos.fingers(d["W"])
    rep.table(
        ["Quantity", "Book, 65 nm", f"{name}, L = {L * 1e6:g} µm"],
        [
            ["gm/ID at the optimum (S/A)", BOOK["gm_id"], d["gm_id"]],
            ["fT (GHz)", BOOK["fT"] / 1e9, d["fT"] / 1e9],
            ["Cgg/(CS + CF), (5.32)", BOOK["ratio"], d["ratio"]],
            ["gamma", BOOK["gamma"], d["gamma"]],
            ["CS + CF (pF), (5.25)", BOOK["cs_cf"] * 1e12, d["cs_cf"] * 1e12],
            ["CF (pF)", BOOK["cf"] * 1e12, d["cf"] * 1e12],
            ["Cgg (fF)", BOOK["cgg"] * 1e15, d["cgg"] * 1e15],
            ["gm = wT Cgg (mS)", BOOK["gm"] * 1e3, d["gm"] * 1e3],
            ["ID (mA)", BOOK["ID"] * 1e3, d["ID"] * 1e3],
            ["JD (µA/µm)", BOOK["JD"], d["JD"]],
            ["W (µm)", BOOK["W"] * 1e6, d["W"] * 1e6],
            ["Cgd (fF)", BOOK["cgd"] * 1e15, d["cgd"] * 1e15],
            ["Cdd (fF)", None, d["cdd"] * 1e15],
            ["CB (fF)", BOOK["cb"] * 1e15, d["cb"] * 1e15],
            ["CF/CB", BOOK["fo_buffer"], d["buffer_fo"]],
        ],
        caption=f"Sizing for {spec}. CB is C1 - Cdd here, which is what (5.21) asks for; the book's value is C1 - Cgd. "
                f"W = {d['W'] * 1e6:.1f} µm is {ng} fingers; VGS = {d['vgs']:.3f} V at VDS = {mos.vdd / 2:g} V.",
        digits=4,
    )
    sweep = ca.size(mos, L, ca.GM_ID)
    buildable = ca.feasible(sweep)
    i_low = int(np.argmin(np.where(buildable, sweep["ID"], np.inf)))
    rep.text(f"""
        Because CF comes from the noise equation, the current in this flow is not exactly proportional to gamma K and keeps falling slowly toward weak inversion
        beyond the K optimum. The buffer's fan-out CF/CB passes {ca.FO_BUFFER_MAX:g} above gm/ID = {ca.GM_ID[buildable].max():.1f} S/A, so the buildable minimum is {eng(sweep['ID'][i_low], 'A')}
        at {ca.GM_ID[i_low]:.1f} S/A, only {100 * (1 - sweep['ID'][i_low] / d['ID']):.1f} % below the optimum's {eng(d['ID'], 'A')} (with W = {sweep['W'][i_low] * 1e6:.0f} µm instead of {d['W'] * 1e6:.0f} µm).
        The design stays at the K optimum, {d['gm_id']:.1f} S/A, where the fan-out is {d['buffer_fo']:.2f} (book: {BOOK['fo_buffer']}).
    """)

    # --- ngspice ----------------------------------------------------------------------------------
    rep.heading("ngspice check")
    rep.text(f"""
        The netlist is Figure 5.33: M1 with an ideal current source ID from the supply into its drain, CB from the drain to ground, an ideal unity-gain
        voltage source from the drain to the output, CF and a {eng(ca.R_BIAS, 'ohm')} resistor from the output to the gate, and CS in series with the test
        source vtest at the gate. The resistor sets the gate's DC voltage equal to the drain's, so that VDS = VGS. The input noise current is the noise referred to vtest
        times w CS.
    """)
    sim, m = sims[chosen_key]
    op = ca.operating_point(mos, L, d["W"], d["ID"])
    gain_ideal = ca.CS / (d["cf"] + sim["m1_cgd"])
    rep.compare([
        ("VGS (V), lookup at VDS = VGS", op["vgs"], sim["m1_vgs"]),
        ("VDS (V), the sizing assumes half the supply", mos.vdd / 2, sim["m1_vds"]),
        ("gm (mS), lookup at VDS = VGS", op["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm (mS), sizing at VDS = 0.6 V", d["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm/ID (S/A)", d["gm_id"], sim["m1_gm"] / sim["m1_id"]),
        ("Cgg (fF), lookup at VDS = VGS", op["cgg"] * 1e15, sim["m1_cgg"] * 1e15),
        ("Cgg (fF), sizing at VDS = 0.6 V", d["cgg"] * 1e15, sim["m1_cgg"] * 1e15),
        ("Cgd (fF), sizing at VDS = 0.6 V", d["cgd"] * 1e15, sim["m1_cgd"] * 1e15),
        ("Cdd (fF), sizing at VDS = 0.6 V", d["cdd"] * 1e15, sim["m1_cdd"] * 1e15),
        ("gamma", d["gamma"], sim["m1_sth"] / (ca.kt4(mos) * sim["m1_gm"])),
        ("mid-band gain, CS/(CF + Cgd)", gain_ideal, m["mid"]),
        ("fc (GHz)", ca.FC / 1e9, m["fc"] / 1e9),
        ("noise at 3 GHz (pA/rtHz)", ca.NOISE * 1e12, m["noise"] * 1e12),
    ], caption=f"Figure 5.33 in ngspice: M1 W = {d['W'] * 1e6:.1f} µm in {ng} fingers, L = {L * 1e6:g} µm, ID = {eng(d['ID'], 'A')}, "
               f"CF = {eng(d['cf'], 'F')}, CB = {eng(d['cb'], 'F')}, CS = {eng(ca.CS, 'F')}.", digits=4)

    # what the book's formulas leave out
    ps = dict(gm=sim["m1_gm"], gds=sim["m1_gds"], cgs=sim["m1_cgs"], cgd=sim["m1_cgd"], cdd=sim["m1_cdd"],
              sth=sim["m1_sth"], cgg=sim["m1_cgg"])
    f = m["f"]
    models = {}
    for label_, p, kwargs in (("two nodes, gds = 0, ngspice's operating point", ps, {"gds": False}),
                              ("two nodes with gds, ngspice's operating point", ps, {}),
                              ("... and the PSP capacitances' non-reciprocal part", {**ps, "dcg": sim["m1_dcg"]}, {}),
                              ("two nodes with gds, lookups at the circuit's bias", op, {})):
        gain, noise = ca.small_signal(f, p, d, **kwargs)
        mid, fc = ca.bandwidth_of(f, gain)
        models[label_] = (mid, fc, float(np.exp(np.interp(np.log(ca.FC), np.log(f), np.log(noise)))), gain, noise)
    book_fc = ca.book_bandwidth(ps, d)
    book_noise = ca.book_noise(ps, ca.FC, d)
    rep.table(
        ["Model of the circuit", "mid-band gain (dB)", "fc (GHz)", "noise at 3 GHz (pA/rtHz)"],
        [["(5.22) to (5.24), ngspice's operating point", 20 * np.log10(gain_ideal), book_fc / 1e9, book_noise * 1e12],
         *[[k, 20 * np.log10(v[0]), v[1] / 1e9, v[2] * 1e12] for k, v in models.items()],
         ["ngspice", 20 * np.log10(m["mid"]), m["fc"] / 1e9, m["noise"] * 1e12]],
        caption="Where ngspice and the book's formulas part. The exact two-node analysis keeps what (5.23) drops: the gate follows the drain through CF, so "
                "Cgd loads the drain by Cgd (1 - CFtot/(CF + CS + Cgg)) and not by the full Cgd; Cgd also feeds the gate signal forward to the drain "
                "(a zero at gm/Cgd); and gds adds to the conductance of the loop.",
        digits=4,
    )
    f_gds0 = models["two nodes, gds = 0, ngspice's operating point"][1]
    f_gds = models["two nodes with gds, ngspice's operating point"][1]
    f_dcg = models["... and the PSP capacitances' non-reciprocal part"][1]

    fig, (ax1, ax2) = figure(rows=2, size=(6.4, 6.4))
    ax1.semilogx(f, 20 * np.log10(m["h"]), label="ngspice")
    two_node = models["two nodes with gds, lookups at the circuit's bias"]
    ax1.semilogx(f, 20 * np.log10(np.abs(two_node[3])), "--", label="two-node model, lookups")
    ax1.plot([m["fc"]], [20 * np.log10(m["mid"] / np.sqrt(2))], "ko", fillstyle="none")
    ax1.annotate(f"{m['fc'] / 1e9:.2f} GHz", (m["fc"], 20 * np.log10(m["mid"] / np.sqrt(2))), textcoords="offset points", xytext=(8, 6))
    ax1.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax1.set_xlim(1e7, 1e11)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("abs(vo/vtest) (dB)")
    ax1.legend(loc="lower left")
    ax2.loglog(m["fn"], m["i_noise"] * 1e12, label="ngspice")
    ax2.loglog(f, two_node[4] * 1e12, "--", label="two-node model, lookups")
    ax2.plot([ca.FC], [m["noise"] * 1e12], "ko", fillstyle="none")
    ax2.annotate(f"{m['noise'] * 1e12:.1f} pA/rtHz", (ca.FC, m["noise"] * 1e12), textcoords="offset points", xytext=(-70, 8))
    ax2.axhline(ca.NOISE * 1e12, color="gray", linestyle=":", linewidth=1)
    ax2.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax2.set_xlim(1e7, 1e11)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Input noise (pA/rtHz)")
    ax2.legend(loc="upper left")
    rep.figure(fig, "response", "The sized amplifier in ngspice and in the two-node model with table values: (a) magnitude of the transfer function vo/vtest with its -3 dB point, "
                                "(b) the input-referred noise current (the noise referred to vtest times w CS) with its value at 3 GHz; dotted lines mark 3 GHz and 50 pA/rtHz "
                                "(cf. the book's Figure 5.34).")

    ratio_fb = (d["cf"] + sim["m1_cgd"]) / (d["cf"] + ca.CS + sim["m1_cgg"])
    c1 = sim["m1_cdd"] + d["cb"]
    cb_book = d["c1"] - d["cgd"]
    sim_book, m_book = simulate("ex5_08_cb_book", mos, d, cb=cb_book)
    rep.text(f"""
        The operating point lands on the lookups: gm is within {abs(100 * (sim['m1_gm'] / op['gm'] - 1)):.1f} % of the table at the circuit's own
        VDS = VGS = {sim['m1_vds']:.3f} V (the sizing assumed {mos.vdd / 2:g} V; the book's SPICE has {BOOK['vds_sim'] * 1e3:.0f} mV), and {abs(100 * (sim['m1_gm'] / d['gm'] - 1)):.1f} % below
        the sizing's gm, as in the book ({BOOK['gm_sim'] * 1e3:.1f} against {BOOK['gm'] * 1e3:.0f} mS). The noise at 3 GHz, {m['noise'] * 1e12:.1f} pA/rtHz against 50, confirms (5.24).
        The bandwidth does not follow (5.23): ngspice gives fc = {eng(m['fc'], 'Hz')}, {100 * (m['fc'] / ca.FC - 1):.0f} % above the target (book: {100 * (BOOK['fc'] / ca.FC - 1):.0f} %),
        while (5.23) with the simulation's own element values gives {eng(book_fc, 'Hz')}.
    """)
    rep.text(f"""
        The two-node analysis accounts for the difference. The gate follows the drain through CF by CFtot/(CF + CS + Cgg) = {ratio_fb:.2f}, so Cgd loads the drain by
        Cgd (1 - {ratio_fb:.2f}) and the capacitance there is {eng(c1 - sim['m1_cgd'] * ratio_fb, 'F')} in place of C1 = {eng(c1, 'F')}; Cgd also feeds forward, with a zero at
        gm/Cgd = {eng(sim['m1_gm'] / sim['m1_cgd'] / (2 * np.pi), 'Hz')}. Without gds that gives {eng(f_gds0, 'Hz')}; gds (gm/gds = {sim['m1_gm'] / sim['m1_gds']:.0f}) adds to the loop's conductance
        and gives {eng(f_gds, 'Hz')}; the non-reciprocal part of the PSP capacitances (Cdg - Cgd = {eng(sim['m1_dcg'], 'F')}, which the tables do not hold) brings it to
        {eng(f_dcg, 'Hz')}, {abs(100 * (f_dcg / m['fc'] - 1)):.1f} % from ngspice. gds alone accounts for the mid-band gain being {abs(20 * np.log10(m['mid'] / gain_ideal)):.2f} dB
        below CS/(CF + Cgd), as in the book. The design meets both targets in ngspice, the bandwidth with {100 * (m['fc'] / ca.FC - 1):.0f} % to spare.
        The book's rule CB = C1 - Cgd would leave the drain junction ({eng(sim['m1_cdd'] - sim['m1_cgd'], 'F')} here) on top of C1; with that CB ({eng(cb_book, 'F')}) the same circuit gives
        fc = {eng(m_book['fc'], 'Hz')} and {m_book['noise'] * 1e12:.1f} pA/rtHz, which is one reason why the book's simulated bandwidth lies closer to its target.
    """)

    # the RF model: the gate resistance of the layout
    mos_rf = tech.device("sg13_lv_rf_nmos")
    rf_runs = {cells: simulate(f"ex5_08_rf{cells}", mos_rf, d, cells=cells) for cells in CELLS}
    rg_eq = {cells: rg_equivalent(*rf_runs[cells], m, d) for cells in CELLS}
    rg_tolerated = (ca.NOISE ** 2 - m["noise"] ** 2) / (4 * tech.kB * 300.15 * (2 * np.pi * ca.FC * (d["cs"] + d["cf"] + sim["m1_cgg"])) ** 2)
    shown = (1, 5, 25, 100)
    rep.table(
        ["M1 (same sizes as above)", "gm (mS)", "Cgg (fF)", "mid-band gain (dB)", "fc (GHz)", "noise at 3 GHz (pA/rtHz)", "excess noise as gate resistance (ohm)"],
        [["standard model", sim["m1_gm"] * 1e3, sim["m1_cgg"] * 1e15, 20 * np.log10(m["mid"]), m["fc"] / 1e9, m["noise"] * 1e12, 0.0],
         *[[f"RF model, {cells} cell{'s' if cells > 1 else ''}", rf_runs[cells][0]["m1_gm"] * 1e3, rf_runs[cells][0]["m1_cgg"] * 1e15, 20 * np.log10(rf_runs[cells][1]["mid"]),
            rf_runs[cells][1]["fc"] / 1e9, rf_runs[cells][1]["noise"] * 1e12, rg_eq[cells]] for cells in shown],
         ["standard model, CB = C1 - Cgd as in the book", sim_book["m1_gm"] * 1e3, sim_book["m1_cgg"] * 1e15, 20 * np.log10(m_book["mid"]), m_book["fc"] / 1e9, m_book["noise"] * 1e12, None]],
        caption="The same design with the PDK's RF model of the transistor (rfmode = 1: a non-quasi-static model with a gate resistance of 40 ohm per cell and the "
                "gate's sheet resistance, and a different geometry) split into parallel cells of W/cells, and, in the last row, with the book's rule for CB. The last column expresses "
                "the noise beyond the standard model's as a resistance in series with the gate.",
        digits=4,
    )
    fig, ax = figure(size=(6.4, 3.4))
    ax.semilogx(CELLS, [rf_runs[c][1]["noise"] * 1e12 for c in CELLS], "o-", label="RF model")
    ax.axhline(m["noise"] * 1e12, color="C1", linestyle="--", label="standard model")
    ax.axhline(ca.NOISE * 1e12, color="gray", linestyle=":", label="target")
    ax.set_xlabel("Parallel cells of the RF layout")
    ax.set_ylabel("Input noise at 3 GHz (pA/rtHz)")
    ax.legend()
    rep.figure(fig, "rf_cells", f"Input noise current at 3 GHz of the sized amplifier with the RF model of M1 against the number of parallel cells it is split into, compared with the "
                                f"standard model (dashed) and the {ca.NOISE * 1e12:g} pA/rtHz target (dotted).")
    rf1, rf25 = rf_runs[1][1], rf_runs[RF_CELLS][1]
    rep.text(f"""
        The standard model has no gate resistance, so its result is the best case: the design reaches {m['noise'] * 1e12:.1f} pA/rtHz and tolerates a gate resistance of only
        {rg_tolerated:.1f} ohm before it passes {ca.NOISE * 1e12:g}, against the channel's own noise resistance gamma/gm = {d['gamma'] / sim['m1_gm']:.0f} ohm. The RF variant of the same
        transistor adds about {rg_eq[1]:.0f} ohm per cell: one {d['W'] * 1e6:.0f} µm device gives {rf1['noise'] * 1e12:.1f} pA/rtHz, and {RF_CELLS} cells
        {rf25['noise'] * 1e12:.1f}. Even {CELLS[-1]} cells stay at {rf_runs[CELLS[-1]][1]['noise'] * 1e12:.1f} pA/rtHz, because the RF model's gate capacitance is {100 * (rf_runs[1][0]['m1_cgg'] / sim['m1_cgg'] - 1):.0f} % larger.
        The sizes found for the standard device therefore do not carry over to the RF layout; the standard device is the choice by current, and its
        layout must keep the gate resistance of the whole device near {rg_tolerated:.0f} ohm or below to hold the target.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"Process: IHP SG13G2 LV n-channel at its shortest channel, L = {L * 1e6:g} µm in place of 100 nm; the same flow gives gm/ID = {d['gm_id']:.1f} S/A "
        f"and fT = {eng(d['fT'], 'Hz')} (book: {BOOK['gm_id']} S/A, {eng(BOOK['fT'], 'Hz')}), ID = {eng(d['ID'], 'A')} (book {eng(BOOK['ID'], 'A')}) and W = {d['W'] * 1e6:.0f} µm (book {BOOK['W'] * 1e6:.0f} µm). "
        "The specification is not scaled: the tables reach it (Example 5.7 shows how far each device can go).",
        f"gamma = {d['gamma']:.2f} from the tables at the operating point; the book assumes 0.7.",
        "CB = C1 - Cdd, which includes the drain junction; the book subtracts Cgd only.",
        f"The simulated bandwidth is {100 * (m['fc'] / ca.FC - 1):.0f} % above the target (book {100 * (BOOK['fc'] / ca.FC - 1):.0f} %). The book attributes its excess to gds; here the loading and "
        "feed-forward through Cgd matter more, as the two-node analysis shows.",
        "The bias resistor makes VDS = VGS in ngspice, as in the book; the sizing uses VDS = 0.6 V, as the book does.",
        "The standard model carries no gate resistance (the book's SPICE does not say what its model includes); the RF comparison above puts a number on what a real layout may cost.",
    ])

    for key, value, unit in (("ID", d["ID"], "A"), ("W", d["W"], "m"), ("L", L, "m"), ("CF", d["cf"], "F"), ("CB", d["cb"], "F"),
                             ("gm_id", d["gm_id"], "S/A"), ("fT", d["fT"], "Hz"), ("fc_ngspice", m["fc"], "Hz"),
                             ("noise_ngspice", m["noise"], "A/rtHz")):
        rep.value(key, value, unit)
    rep.value("device", name)
    rep.summary(
        f"Charge amplifier, {spec}",
        f"W = {d['W'] * 1e6:.0f} µm in {ng} fingers, L = {L * 1e6:g} µm, ID = {eng(d['ID'], 'A')}, CF = {eng(d['cf'], 'F')}, CB = {eng(d['cb'], 'F')}; "
        f"simulated fc = {eng(m['fc'], 'Hz')}, {m['noise'] * 1e12:.1f} pA/rtHz at 3 GHz",
    )
    rep.save()


if __name__ == "__main__":
    main()
