"""Example 5.2: basic sizing of a low-dropout regulator (Figure 5.13).

Book: ILOAD = 10 mA, VOUT = 0.9 V, VDD = 1.2 V; size the p-channel series transistor M1 and the differential amplifier
(n-channel pair, p-channel mirror) for the largest loop gain, find PSR and the output resistance, validate in SPICE.
(65 nm: L1 = 100 nm and (gm/ID)1 = 10 S/A give W1 = 890 um and A1 = 4.78; Lp = Ln = 0.5 um and (gm/ID)n = 20 S/A give
a loop gain of 120, PSR = 259 and Rout = 0.4 Ohm, Table 5.6.)
"""

import numpy as np

import _ldo_circuit as lc
from bookkit import Report, eng, figure, spice, tech

GM_ID1 = np.arange(7.0, 12.1, 1.0)  # Table 5.4
LENGTHS = (0.13e-6, 0.2e-6)         # the book's 100 nm and 200 nm: the shortest LV length and the next one the table has
GM_ID_N_MAX = 20.0                  # the pair's inversion level is searched up to here (the book's pick is 20 S/A)
AMP_LENGTHS = (0.5e-6, 1e-6, 2e-6)  # the book's 0.5 um, and longer channels for the amplifier
VOUTS = np.arange(0.40, 1.1501, 0.01)
VS_GRID = np.arange(0.01, 0.6, 0.002)
BOOK = {
    "A1": (3.37, 3.86, 4.33, 4.78, 5.20, 5.61), "W1": (419, 544, 700, 890, 1122, 1402),
    "VGS1": (0.7266, 0.6916, 0.6620, 0.6366, 0.6146, 0.5952), "Cgs1": (0.393, 0.497, 0.622, 0.770, 0.942, 1.143),
    "Cgd1": (0.170, 0.213, 0.267, 0.334, 0.415, 0.513),
    "gm_id_n": (12, 16, 20, 22, 25), "loop": (65, 90, 120, 145, 170),
    "Aa": 25.25, "VS": 0.404, "VDS": 0.1594, "PSR": 259, "PSR_OL": 2.13, "Rout": 0.40, "Wp": 20.43e-6, "Wn": 127.1e-6,
    "gma": 2e-3, "gdsa": 79.2e-6, "spice": dict(VS=0.4034, VDS=0.1594, A1=4.78, Aa=25.7, PSR=257, Rout=0.39),
}


def um(length):
    return f"{length * 1e6:g} µm"


def percent(value, reference):
    return 100 * (value / reference - 1)


def best_amplifier(nmos, pmos, ser_vgs, a1, ln, lp, gm_id_max=GM_ID_N_MAX):
    """The loop gain A1 Aa at its maximum over the source voltage of the pair (the inversion level of the pair
    searched up to gm_id_max), behind a pass device with gate-source voltage ser_vgs and gain a1."""
    amp = lc.amplifier(nmos, pmos, ser_vgs, VS_GRID, ln=ln, lp=lp)
    loop = np.where(amp["gm_idn"][0] <= gm_id_max, a1 * amp["Aa"][0], np.nan)
    k = int(np.nanargmax(loop))
    gm_id_n = float(amp["gm_idn"][0, k])
    flat = amp["gm_idn"][0][np.nan_to_num(loop, nan=0.0) >= 0.99 * loop[k]]
    return dict(gm_id_n=gm_id_n, VS=float(VS_GRID[k]), VDSn=float(lc.VDD - ser_vgs - VS_GRID[k]), Aa=float(amp["Aa"][0, k]), loop=float(loop[k]),
                gdsa=float(lc.TAIL_FRACTION * lc.IL / 2 * gm_id_n / amp["Aa"][0, k]), flat=(float(flat.min()), float(flat.max())))


def main():
    nmos, pmos = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    hnmos, hpmos = tech.device("sg13_hv_nmos"), tech.device("sg13_hv_pmos")
    rep = Report("5.2", "Basic sizing of an LDO", pages="252-260")
    l1 = lc.L1

    rep.text(f"""
        Book: the regulator of Figure 5.13 has a p-channel series transistor M1 that carries the load and a differential amplifier (n-channel pair, p-channel
        mirror) that compares VOUT with VREF. It must supply ILOAD = {eng(lc.IL, 'A')} at VOUT = {lc.VOUT:g} V from VDD = {lc.VDD:g} V, a dropout of {lc.DROPOUT:g} V.
        M1 and the amplifier are sized for the largest loop gain A1 Aa, the amplifier's tail current being 2 % of the load; PSR and Rout follow and a SPICE run
        validates the design. In the book's 65 nm process M1 has L1 = 100 nm and (gm/ID)1 = 10 S/A (W1 = {BOOK['W1'][3]} µm, A1 = {BOOK['A1'][3]}), the amplifier Lp = Ln = 0.5 µm
        and (gm/ID)n = 20 S/A, and the loop gain is {BOOK['loop'][2]}, PSR {BOOK['PSR']} (M1 alone: {BOOK['PSR_OL']}) and Rout {BOOK['Rout']} Ω.
    """)

    # ---- the candidates ------------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    sers = {l: {k: float(v) for k, v in lc.series(pmos, lc.GM_ID1, l).items()} for l in LENGTHS}
    ser, amp = lc.sized(nmos, pmos)
    hser = {k: float(v) for k, v in lc.series(hpmos, lc.GM_ID1, hpmos.lmin).items()}
    cd = {k: float(v) for k, v in lc.follower(nmos, lc.VDD, l1).items()}
    hcd = {k: float(v) for k, v in lc.follower(hnmos, lc.VDD, hnmos.lmin).items()}
    loops = {l: best_amplifier(nmos, pmos, sers[l]["VGS"], sers[l]["A1"], lc.LN, lc.LP) for l in LENGTHS}

    def per_area(l):
        return loops[l]["loop"] / (sers[l]["W"] * l * 1e12)  # loop gain per µm² of the series transistor's gate

    pass_names = {l: f"sg13_lv_pmos, common source, L1 = {um(l)}" for l in LENGTHS}
    pass_rows = {}
    for l in LENGTHS:
        s = sers[l]
        pass_rows[pass_names[l]] = {"gm/ID (S/A)": lc.GM_ID1, "W1": eng(s["W"], "m"), "VGS1 (V)": s["VGS"], "VDsat (V)": s["vdsat"], "A1": s["A1"],
                                    "Loop gain": loops[l]["loop"], "Loop gain per µm² of gate": per_area(l)}
    area_ratio = sers[LENGTHS[1]]["W"] * LENGTHS[1] / (sers[LENGTHS[0]]["W"] * LENGTHS[0])
    pass_rows[pass_names[LENGTHS[1]]]["verdict"] = f"{percent(loops[LENGTHS[1]]['loop'], loops[LENGTHS[0]]['loop']):+.0f} % loop gain for {area_ratio:.1f} times the gate area"
    nan = float("nan")
    pass_rows["sg13_lv_nmos, common drain, gate at VDD"] = {
        "gm/ID (S/A)": cd["gm_id"], "W1": eng(cd["W"], "m"), "VGS1 (V)": cd["VGS"], "VDsat (V)": nan, "A1": cd["gain"], "Loop gain": nan, "Loop gain per µm² of gate": nan,
        "verdict": f"VGS is only {cd['VGS']:.2f} V: {eng(cd['W'], 'm')} of width"}
    pass_rows["sg13_hv_pmos, common source (3.3 V device)"] = {
        "gm/ID (S/A)": lc.GM_ID1, "W1": eng(hser["W"], "m"), "VGS1 (V)": hser["VGS"], "VDsat (V)": hser["vdsat"], "A1": hser["A1"], "Loop gain": nan, "Loop gain per µm² of gate": nan,
        "verdict": f"needs a 3.3 V supply; {hser['W'] / sers[l1]['W']:.1f} times the LV width"}
    pass_rows["sg13_hv_nmos, common drain (3.3 V device)"] = {
        "gm/ID (S/A)": hcd["gm_id"], "W1": eng(hcd["W"], "m"), "VGS1 (V)": hcd["VGS"], "VDsat (V)": nan, "A1": hcd["gain"], "Loop gain": nan, "Loop gain per µm² of gate": nan,
        "verdict": "needs a 3.3 V supply; not feasible"}

    amp_rows = {}
    pair = "sg13_lv_nmos pair + sg13_lv_pmos mirror"
    amp_names = {l: f"{pair}, Ln = Lp = {um(l)}" for l in AMP_LENGTHS}
    best = {l: best_amplifier(nmos, pmos, ser["VGS"], ser["A1"], l, l) for l in AMP_LENGTHS}
    for l in AMP_LENGTHS:
        b = best[l]
        amp_rows[amp_names[l]] = {"(gm/ID)n (S/A)": b["gm_id_n"], "VS (V)": b["VS"], "VDSn (V)": b["VDSn"], "Aa": b["Aa"], "gdsa (µS)": b["gdsa"] * 1e6, "Loop gain": b["loop"]}
    for l in AMP_LENGTHS[1:]:
        amp_rows[amp_names[l]]["verdict"] = (f"{percent(best[l]['loop'], best[lc.LN]['loop']):+.0f} % loop gain, gdsa {best[l]['gdsa'] / best[lc.LN]['gdsa']:.2f} times: "
                                             "the book keeps 0.5 µm and so does this design")
    gm_ids = np.arange(5.0, GM_ID_N_MAX + 0.1, 1.0)
    vsg_p = pmos.lookup_vgs(GM_ID=gm_ids, VDS=0.3, L=lc.LP)
    k = int(np.nanargmin(vsg_p))
    amp_rows["sg13_lv_pmos pair + sg13_lv_nmos mirror (tail to VDD)"] = {
        "(gm/ID)n (S/A)": float(gm_ids[k]), "VS (V)": float(lc.VOUT + vsg_p[k]), "VDSn (V)": nan, "Aa": nan, "gdsa (µS)": nan, "Loop gain": nan,
        "verdict": f"its tail would have to sit at {lc.VOUT + float(vsg_p[k]):.2f} V at best, above VDD"}
    hb = best_amplifier(hnmos, hpmos, ser["VGS"], ser["A1"], lc.LN, lc.LP)
    amp_rows["sg13_hv_nmos pair + sg13_hv_pmos mirror (3.3 V devices), Ln = Lp = 0.5 µm"] = {
        "(gm/ID)n (S/A)": hb["gm_id_n"], "VS (V)": hb["VS"], "VDSn (V)": hb["VDSn"], "Aa": hb["Aa"], "gdsa (µS)": hb["gdsa"] * 1e6, "Loop gain": hb["loop"],
        "verdict": f"needs a 3.3 V supply; {hb['loop'] / best[lc.LN]['loop']:.1f} times the loop gain"}
    chosen = [pass_names[LENGTHS[0]], amp_names[lc.LN]]
    rep.candidates(pass_rows, chosen, caption=(
        f"Series transistor M1 for {eng(lc.IL, 'A')} at VOUT = {lc.VOUT:g} V (VDS = {lc.DROPOUT:g} V); the common-source devices at (gm/ID)1 = {lc.GM_ID1:g} S/A. "
        "The loop gain is that of the amplifier of the next table behind each M1."))
    rep.candidates(amp_rows, chosen, caption=(
        f"Differential amplifier behind M1 (L1 = {um(l1)}, VGS1 = {ser['VGS']:.3f} V): the loop gain at the inversion level of the pair that maximizes it (searched up to "
        f"{GM_ID_N_MAX:g} S/A). The gate of the pair is at VOUT and its drain at VD = VDD - VGS1 = {lc.VDD - ser['VGS']:.3f} V."))

    series_curves = {g: lc.common_source_curves(pmos, g, VOUTS, l1) for g in (5, 10, 15, 20)}
    follower = lc.follower(nmos, lc.VDD, l1, vout=VOUTS)
    fig, ax = figure(1, 2, size=(8.4, 3.7))
    for g, (width, resistance) in series_curves.items():
        ax[0].semilogy(VOUTS, width * 1e6, "-", label=f"p-channel, common source, {g} S/A")
        ax[1].plot(VOUTS, resistance, "-", label=f"{g} S/A")
    ax[0].semilogy(VOUTS, follower["W"] * 1e6, "k--", label="n-channel, common drain, gate at VDD")
    ax[0].set_ylim(5e1, 1e8)
    ax[0].set_xlabel("VOUT (V)")
    ax[0].set_ylabel("W of the series transistor (µm)")
    ax[0].legend(fontsize=6.5, loc="upper left")
    ax[1].set_xlabel("VOUT (V)")
    ax[1].set_ylabel("1/gds of the p-channel series transistor (Ω)")
    ax[1].legend(fontsize=7, title="gm/ID")
    rep.figure(fig, "series", f"The two ways to build the series transistor from LV devices at L = {um(l1)}, with {eng(lc.IL, 'A')} load current and a {lc.VDD:g} V supply: "
               "(a) the width each needs for a given VOUT, (b) the output resistance of the common-source one (compare the book's Figures 5.11 and 5.12).")

    gm_id_vdsat = np.arange(4.0, 16.0, 0.05)
    vdsat = pmos.lookup("VDSAT", GM_ID=gm_id_vdsat, VDS=lc.DROPOUT, L=l1)
    gm_id_min = float(np.interp(lc.DROPOUT, vdsat[::-1], gm_id_vdsat[::-1]))
    merit = {g: loops_g / (float(lc.series(pmos, g, l1)["W"]) * l1 * 1e12) for g, loops_g in
             ((g, best_amplifier(nmos, pmos, float(lc.series(pmos, g, l1)["VGS"]), float(lc.series(pmos, g, l1)["A1"]), lc.LN, lc.LP)["loop"]) for g in range(8, 13))}
    g_best = max(merit, key=merit.get)
    rep.text(f"""
        Series transistor. In common source the LV p-channel device needs {eng(sers[l1]['W'], 'm')} for the load at {lc.GM_ID1:g} S/A. An n-channel follower, whose gate cannot go above the
        {lc.VDD:g} V supply, has only VGS = {cd['VGS']:.2f} V at VOUT = {lc.VOUT:g} V (with the body effect of VSB = VOUT), which takes {eng(cd['W'], 'm')} of width; the figure shows its width
        climbing with VOUT where the common-source one stays flat. The 3.3 V devices are {hser['W'] / sers[l1]['W']:.1f} times wider for the same current and need a 3.3 V supply. For the length
        the book's argument is that a longer channel buys gain at the price of area: per µm² of gate the loop gain is {per_area(LENGTHS[0]):.2f} at {um(LENGTHS[0])} and {per_area(LENGTHS[1]):.2f} at
        {um(LENGTHS[1])}, so M1 takes the shortest length. At that length the same figure of merit peaks at {g_best} S/A ({merit[g_best]:.3f} per µm²) and is within
        {100 * (1 - merit[10] / merit[g_best]):.1f} % of it at the book's {lc.GM_ID1:g} S/A, which the design keeps. For the dropout of {lc.DROPOUT:g} V the book's rule VDsat = 2/(gm/ID) asks for at least
        {2 / lc.DROPOUT:.1f} S/A (the book quotes 6.6), and the tables' VDSAT of this device for at least {gm_id_min:.1f} S/A.
    """)
    rep.text(f"""
        Amplifier. A p-channel pair would need its tail {float(vsg_p[k]):.2f} V above VOUT even at {GM_ID_N_MAX:g} S/A, above the supply, so the pair is n-channel and the mirror p-channel, as in the book.
        The loop gain is flat at its maximum: it stays within 1 % of it from {best[lc.LN]['flat'][0]:.1f} to {best[lc.LN]['flat'][1]:.1f} S/A. Longer channels raise the maximum a little, to
        {best[AMP_LENGTHS[1]]['loop']:.0f} at {um(AMP_LENGTHS[1])} and {best[AMP_LENGTHS[2]]['loop']:.0f} at {um(AMP_LENGTHS[2])}, and cut gdsa, which sets the pole of the amplifier's output node (Example 5.3); the
        book's {um(lc.LN)} is kept. The 3.3 V pair is shown for information. The RF variants are meant for circuits that run near a tenth of fT, which this regulator, a few MHz wide, does not.
    """)

    # ---- design -------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    tables = {l: lc.series(pmos, GM_ID1, l) for l in LENGTHS}
    body = []
    for l in LENGTHS:
        t = tables[l]
        label = f"L1 = {um(l)}"
        body += [[f"A1, {label}"] + list(t["A1"]), [f"W1 (µm), {label}"] + list(t["W"] * 1e6), [f"VGS1 (V), {label}"] + list(t["VGS"]),
                 [f"Cgs1 (pF), {label}"] + list(t["Cgs"] * 1e12), [f"Cgd1 (pF), {label}"] + list(t["Cgd"] * 1e12)]
    rep.table(["(gm/ID)1 (S/A)"] + [f"{g:g}" for g in GM_ID1], body, digits=4,
              caption=f"Sizing data of the series transistor for {eng(lc.IL, 'A')} at VOUT = {lc.VOUT:g} V (the book's Table 5.4); A1 = gm1/(YL + gds1) with YL = ILOAD/VOUT.")
    t0, k10 = tables[l1], int(np.argmin(np.abs(GM_ID1 - lc.GM_ID1)))
    rep.table(["At 10 S/A", f"IHP, L1 = {um(l1)}", "Book, L1 = 100 nm"],
              [["A1", t0["A1"][k10], BOOK["A1"][3]], ["W1 (µm)", t0["W"][k10] * 1e6, BOOK["W1"][3]], ["VGS1 (V)", t0["VGS"][k10], BOOK["VGS1"][3]],
               ["Cgs1 (pF)", t0["Cgs"][k10] * 1e12, BOOK["Cgs1"][3]], ["Cgd1 (pF)", t0["Cgd"][k10] * 1e12, BOOK["Cgd1"][3]]],
              caption="The series transistor at the book's pick, next to the book's numbers.")

    fig, ax = figure(1, 2, size=(8.6, 3.8), sharey=True)
    maxima = {}
    for axis, l in zip(ax, LENGTHS):
        t = tables[l]
        picks = [int(np.argmin(np.abs(GM_ID1 - g))) for g in range(8, 13)]
        grid = lc.amplifier(nmos, pmos, t["VGS"][picks], VS_GRID, ln=lc.LN, lp=lc.LP)
        loop = t["A1"][picks][:, None] * grid["Aa"]
        for i, g in enumerate(range(8, 13)):
            x = grid["gm_idn"][i]
            ok = np.isfinite(loop[i]) & (x <= 25)
            axis.plot(x[ok], loop[i][ok], "k-", linewidth=1.0)
            j = int(np.nanargmax(np.where(ok, loop[i], np.nan)))
            axis.plot(x[j], loop[i][j], "o", color="tab:red", ms=4)
            axis.text(x[ok][-1] + 0.2, loop[i][ok][-1], f"{g}", fontsize=7, va="center")
            maxima[l, g] = (float(x[j]), float(loop[i][j]))
        axis.set_xlabel("(gm/ID)n (S/A)")
        axis.set_title(f"L1 = {um(l)}", fontsize=9)
        axis.set_xlim(2, 26)
    ax[0].set_ylabel("Loop gain A1 Aa")
    ax[0].text(0.03, 0.04, "curves labelled with (gm/ID)1 in S/A; dots: maxima", transform=ax[0].transAxes, fontsize=7)
    rep.figure(fig, "loop_gain", f"Loop gain against the pair's inversion level for (gm/ID)1 = 8 to 12 S/A, with M1 at L1 = {um(LENGTHS[0])} (a) and {um(LENGTHS[1])} (b) and "
               f"Ln = Lp = {um(lc.LN)} (the counterpart of the book's Figure 5.14).")
    rep.table(["(gm/ID)1 (S/A)"] + [str(g) for g in range(8, 13)],
              [["(gm/ID)n at the maximum (S/A)"] + [maxima[l1, g][0] for g in range(8, 13)], ["Loop gain at the maximum"] + [maxima[l1, g][1] for g in range(8, 13)],
               ["Book: (gm/ID)n (S/A)"] + list(BOOK["gm_id_n"]), ["Book: loop gain"] + list(BOOK["loop"])],
              caption=f"Inversion level of the pair at the maximum of the loop gain, and the loop gain there, for L1 = {um(l1)} (the book's Table 5.5, whose entries are read off its plot).")
    rep.text(f"""
        The design takes the book's choices, L1 = {um(l1)} and (gm/ID)1 = {lc.GM_ID1:g} S/A for M1 and Lp = Ln = {um(lc.LN)} for the amplifier. The pair is put at {amp['gm_id_n']:g} S/A, in the
        flat top of its curve (the maximum, {best[lc.LN]['loop']:.2f}, lies at {best[lc.LN]['gm_id_n']:.1f} S/A). Its source voltage VS = VOUT - VGSn comes from the lookup with the pair's drain and gate
        voltage given (VDB = {amp['VD']:.3f} V, VGB = {lc.VOUT:g} V); the mirror's gate-source and drain-source voltages both equal VGS1. The tail current is 2 % of the load, 2 IDn = {eng(2 * amp['IDn'], 'A')}.
    """)
    fingers = dict(M1=pmos.fingers(ser["W"]), Mp=pmos.fingers(amp["Wp"]), Mn=nmos.fingers(amp["Wn"]))
    rep.table(["Quantity", "This design", "Book"],
              [["W1, L1", f"{ser['W'] * 1e6:.1f} µm, {um(l1)} ({fingers['M1']} fingers)", f"{BOOK['W1'][3]} µm, 0.1 µm"],
               ["Wp of Mpa and Mpb, Lp", f"{amp['Wp'] * 1e6:.2f} µm, {um(amp['Lp'])} ({fingers['Mp']} fingers)", f"{BOOK['Wp'] * 1e6:.2f} µm, 0.5 µm"],
               ["Wn of Mna and Mnb, Ln", f"{amp['Wn'] * 1e6:.2f} µm, {um(amp['Ln'])} ({fingers['Mn']} fingers)", f"{BOOK['Wn'] * 1e6:.1f} µm, 0.5 µm"],
               ["(gm/ID)1, (gm/ID)n (S/A)", f"{lc.GM_ID1:g}, {amp['gm_id_n']:g}", "10, 20"],
               ["VGS1, VD = VDD - VGS1 (V)", f"{ser['VGS']:.4f}, {amp['VD']:.4f}", "0.6366, 0.5634"],
               ["VS, VDS of the pair (mV)", f"{amp['VS'] * 1e3:.1f}, {amp['VDSn'] * 1e3:.1f}", f"{BOOK['VS'] * 1e3:.0f}, {BOOK['VDS'] * 1e3:.1f}"],
               ["gma (mS), gdsa (µS)", f"{amp['gma'] * 1e3:.3f}, {amp['gdsa'] * 1e6:.1f}", f"{BOOK['gma'] * 1e3:g}, {BOOK['gdsa'] * 1e6:.1f}"],
               ["A1, Aa, A1 Aa", f"{ser['A1']:.3f}, {amp['Aa']:.2f}, {amp['loop']:.1f}", f"{BOOK['A1'][3]}, {BOOK['Aa']}, 120"],
               ["PSR (5.11), PSR of M1 alone (5.9)", f"{amp['PSR']:.1f}, {ser['psr_ol']:.2f}", f"{BOOK['PSR']}, {BOOK['PSR_OL']}"],
               ["Rout (5.12) (Ω)", f"{amp['Rout']:.3f}", f"{BOOK['Rout']}"]],
              caption="The sized regulator from the lookup tables, next to the book's numbers.")

    # ---- ngspice -----------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    runs = {kind: spice.run(f"ex5_02_{kind}", lc.deck(nmos, pmos, ser, amp, l1, kind, name="ex5_02")) for kind in ("op", "loop", "psr", "rout")}
    op = runs["op"]
    loop_raw = runs["loop"].raw("ex5_02_loop.raw")
    t_loop, aa_sim = float(np.abs(loop_raw["v(out)"][0])), float(np.abs(loop_raw["v(v1)"][0]))
    a1_sim = t_loop / aa_sim
    psr_sim = 1 / float(np.abs(runs["psr"].raw("ex5_02_psr.raw")["v(out)"][0]))
    rout_sim = float(np.abs(runs["rout"].raw("ex5_02_rout.raw")["v(out)"][0]))
    gma_sim, gdsa_sim = op["mnb_gm"], op["mnb_gds"] + op["mpb_gds"]
    psr_nodal = 1 / abs(lc.small_signal(op, vdd=1.0)["out"])
    psr_lumped = (op["m1_gm"] * gma_sim / (op["m1_gds"] * gdsa_sim)) + (lc.YL + op["m1_gds"]) / op["m1_gds"]
    rep.compare([
        ("VOUT (V)", lc.VOUT, op["v(out)"]),
        ("VS (mV)", amp["VS"] * 1e3, op["v(s)"] * 1e3),
        ("VDS of the pair (mV)", amp["VDSn"] * 1e3, op["mnb_vds"] * 1e3),
        ("VGS1 (V)", ser["VGS"], op["m1_vgs"]),
        ("ID of M1 (mA)", lc.IL * 1e3, op["m1_id"] * 1e3),
        ("gm1 (mS)", ser["gm"] * 1e3, op["m1_gm"] * 1e3),
        ("gds1 (mS)", ser["gds"] * 1e3, op["m1_gds"] * 1e3),
        ("gma (mS)", amp["gma"] * 1e3, gma_sim * 1e3),
        ("gdsa (µS)", amp["gdsa"] * 1e6, gdsa_sim * 1e6),
        ("A1 (loop analysis)", ser["A1"], a1_sim),
        ("Aa (loop analysis)", amp["Aa"], aa_sim),
        ("Loop gain A1 Aa", amp["loop"], t_loop),
        ("PSR", amp["PSR"], psr_sim),
        ("Rout, equation (5.12) (Ω)", amp["Rout"], rout_sim),
        ("Rout with YL and gds1 added (Ω)", amp["Rout_exact"], rout_sim),
    ], caption=("The design in ngspice at 27 °C (the book's Table 5.6 and more). The loop gain comes from the loop opened at the gate of Mna, with a DC feedback through 1 MΩ and 1 F that is "
                "open at AC; PSR is 1/|vout/vdd| for 1 V AC on VDD and Rout is |vout| for 1 A AC into VOUT, all at 1 Hz."))

    line = spice.run("ex5_02_line", lc.deck(nmos, pmos, ser, amp, l1, "custom", name="ex5_02", analysis=["dc VDD 1.6 0.8 -0.005", "write ex5_02_line.raw v(out)"])).raw("ex5_02_line.raw")
    load = spice.run("ex5_02_load", lc.deck(nmos, pmos, ser, amp, l1, "custom", name="ex5_02", analysis=["dc IX -5m 30m 0.25m", "write ex5_02_load.raw v(out)"])).raw("ex5_02_load.raw")
    vdd_s, vout_l = line["v(v-sweep)"].real, line["v(out)"].real
    ix, vout_x = load["i(i-sweep)"].real, load["v(out)"].real
    i_load = vout_x / lc.RL + ix
    window = vout_l < lc.VOUT * 0.99
    first = int(np.argmax(window))
    vdd_drop = float(np.interp(lc.VOUT * 0.99, [vout_l[first], vout_l[first - 1]], [vdd_s[first], vdd_s[first - 1]])) if window.any() else nan
    k = int(np.argmin(np.abs(i_load - lc.IL)))
    slope_load = float((vout_x[k + 2] - vout_x[k - 2]) / (ix[k + 2] - ix[k - 2]))
    k = int(np.argmin(np.abs(vdd_s - lc.VDD)))
    slope_line = float((vout_l[k - 2] - vout_l[k + 2]) / (vdd_s[k - 2] - vdd_s[k + 2]))
    fig, ax = figure(1, 2, size=(8.4, 3.5))
    ax[0].plot(vdd_s, vout_l * 1e3, "k-")
    ax[0].axvline(lc.VDD, color="gray", linewidth=0.8, linestyle="--")
    ax[0].set_xlabel("VDD (V)")
    ax[0].set_ylabel("VOUT (mV)")
    ax[0].set_ylim(lc.VOUT * 1e3 - 60, lc.VOUT * 1e3 + 10)
    ax[1].plot(i_load * 1e3, vout_x * 1e3, "k-")
    ax[1].axvline(lc.IL * 1e3, color="gray", linewidth=0.8, linestyle="--")
    ax[1].set_xlabel("Load current (mA)")
    ax[1].set_ylabel("VOUT (mV)")
    rep.figure(fig, "regulation", f"DC regulation in ngspice: (a) VOUT against the supply with the {eng(lc.IL, 'A')} load (dashed: the nominal 1.2 V); (b) VOUT against the load current, "
               "which is the resistor RL plus an extra current source (dashed: the design current).")
    rep.compare([
        ("Line regulation at 1.2 V (mV/V)", 1e3 / psr_sim, 1e3 * slope_line),
        ("Load regulation at 10 mA (mΩ)", rout_sim * 1e3, -slope_load * 1e3),
    ], caption="The DC sweeps against the AC analyses (1/PSR and Rout).", labels=("AC analysis", "DC sweep"))
    rep.text(f"""
        The operating point lands on the lookup values: VS within {abs(percent(op['v(s)'], amp['VS'])):.1f} %, the pair's VDS within {abs(percent(op['mnb_vds'], amp['VDSn'])):.1f} % and VOUT
        {abs(op['v(out)'] - lc.VOUT) * 1e3:.2f} mV from VREF. The loop gain measured with the loop opened is {t_loop:.1f} against {amp['loop']:.1f} by lookup ({percent(t_loop, amp['loop']):+.1f} %), with A1 and Aa each
        within {max(abs(percent(a1_sim, ser['A1'])), abs(percent(aa_sim, amp['Aa']))):.1f} %. PSR is {percent(psr_sim, amp['PSR']):+.1f} % from (5.11); the book's own check is {BOOK['PSR']} against {BOOK['spice']['PSR']}. Even with the
        conductances that ngspice reports, (5.11) gives {psr_lumped:.1f} because it lumps the amplifier into one current source gma and one conductance gdsa. Solving the small-signal circuit of the five transistors,
        which keeps the mirror's diode node, gives {psr_nodal:.1f}, the value of the AC analysis ({psr_sim:.1f}). Equation (5.12) is {percent(amp['Rout'], rout_sim):+.1f} % from the simulated output resistance, because it neglects YL + gds1 next to gm1 Aa; with them it is
        {percent(amp['Rout_exact'], rout_sim):+.1f} % off. With the load fixed at {eng(lc.IL, 'A')}, VOUT stays within 1 % of {lc.VOUT:g} V down to VDD = {vdd_drop:.2f} V, a dropout of
        {(vdd_drop - lc.VOUT) * 1e3:.0f} mV against the {lc.DROPOUT * 1e3:.0f} mV that the design assumes.
    """)

    # ---- differences -----------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    book_vgsn = lc.VOUT - BOOK["VS"]
    ihp_at_book = float(nmos.lookup("GM_ID", VGS=book_vgsn, VDS=amp["VD"] - BOOK["VS"], VSB=BOOK["VS"], L=lc.LN))
    rep.text(f"""
        The series transistor behaves as in the book (Table 5.4): at {lc.GM_ID1:g} S/A the {um(l1)} device needs {ser['W'] * 1e6:.0f} µm (book {BOOK['W1'][3]} µm at 100 nm) and gives A1 = {ser['A1']:.2f}
        (book {BOOK['A1'][3]}), with a gate voltage {abs(ser['VGS'] - BOOK['VGS1'][3]) * 1e3:.0f} mV lower. The amplifier does not. The loop gain is {amp['loop']:.0f} against the book's {BOOK['loop'][2]}, and
        its maximum lies at (gm/ID)n = {amp['gm_id_n']:g} S/A instead of 20 S/A. The pair's output conductance per ampere is the same as in the book ((gds/ID)n + (gds/ID)p = {amp['gds_idn'] + amp['gds_idp']:.2f} /V here,
        {BOOK['gdsa'] / (BOOK['gma'] / 20):.2f} /V there), so the gain is set by the pair's gm/ID, which this process cannot raise: at the book's VGSn = {book_vgsn * 1e3:.0f} mV and VSB = {BOOK['VS'] * 1e3:.0f} mV the pair
        reaches only {ihp_at_book:.1f} S/A, and a higher gm/ID means a smaller VGSn, a higher VS and less of the {amp['VD']:.2f} V at the pair's drain left as VDS ({amp['VDSn'] * 1e3:.0f} mV now). The pair then nears triode and the
        loop gain falls steeply to the right of the maximum in the loop-gain figure. PSR ({psr_sim:.0f} against {BOOK['PSR']}) and the load regulation ({rout_sim:.2f} Ω against {BOOK['Rout']} Ω) are correspondingly worse. A longer pair
        gains little ({best[AMP_LENGTHS[1]]['loop']:.0f} at {um(AMP_LENGTHS[1])}, {best[AMP_LENGTHS[2]]['loop']:.0f} at {um(AMP_LENGTHS[2])}) for the same reason, and the 3.3 V devices that have the gain need a 3.3 V supply. The book's remark that a more
        elaborate amplifier would be needed to improve on this design holds here with more force.
    """)
    rep.text("""
        The remaining assumptions are the book's: the tail current source, VREF and the load are ideal, the pair's bulk is at ground (VSB = VS) and M1's bulk at VDD. M1 is 542 fingers of
        about 2 µm each, as the tables' reference device is built; a layout would fold them into several rows.
    """)

    for key, value, unit in (("W1", ser["W"], "m"), ("L1", l1, "m"), ("gm_id1", lc.GM_ID1, "S/A"), ("A1", ser["A1"], ""), ("VGS1", ser["VGS"], "V"),
                             ("Cgs1", ser["Cgs"], "F"), ("Cgd1", ser["Cgd"], "F"), ("gm1", ser["gm"], "S"), ("gds1", ser["gds"], "S"),
                             ("Wp", amp["Wp"], "m"), ("Wn", amp["Wn"], "m"), ("Lp", amp["Lp"], "m"), ("Ln", amp["Ln"], "m"),
                             ("gm_id_n", amp["gm_id_n"], "S/A"), ("VS", amp["VS"], "V"), ("gma", amp["gma"], "S"), ("gdsa", amp["gdsa"], "S"),
                             ("Aa", amp["Aa"], ""), ("loop_gain", amp["loop"], ""), ("PSR", amp["PSR"], ""), ("Rout", amp["Rout"], "Ω"),
                             ("loop_gain_ngspice", t_loop, ""), ("PSR_ngspice", psr_sim, ""), ("Rout_ngspice", rout_sim, "Ω")):
        rep.value(key, value, unit)
    rep.value("devices", ["sg13_lv_pmos", "sg13_lv_nmos"])
    rep.summary(
        f"LDO, {eng(lc.IL, 'A')} at {lc.VOUT:g} V from {lc.VDD:g} V",
        f"M1 {ser['W'] * 1e6:.0f}/{l1 * 1e6:.2f} µm, pair {amp['Wn'] * 1e6:.1f}/{amp['Ln'] * 1e6:.1f} µm, mirror {amp['Wp'] * 1e6:.1f}/{amp['Lp'] * 1e6:.1f} µm, 2IDn = {eng(2 * amp['IDn'], 'A')}; "
        f"loop gain {t_loop:.1f}, PSR {psr_sim:.0f}, Rout {rout_sim:.2f} Ω (ngspice)",
        devices=["sg13_lv_pmos", "sg13_lv_nmos"])
    rep.save()


if __name__ == "__main__":
    main()
