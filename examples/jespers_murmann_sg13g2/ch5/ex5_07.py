"""Example 5.7: charge amplifier optimization at constant noise and bandwidth.

Book: find the inversion level of the input device that gives the least current for a given noise and
bandwidth, CFtot/C1 = 3, fc = 3 GHz, L = 60, 100, 200 and 400 nm: the minimum of K (5.34) over gm/ID
(Figure 5.32), and at it gm/ID, fT and Cgg/(CS + CF) (Table 5.13). (65 nm: 20.7, 21.9, 17.0 and 10.0 S/A,
fT = 9.6, 7.5, 5.1 and 3.9 GHz; the first-order result (5.36) and (5.37) is fT = 3 GHz and 0.5.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice, tech

import _chargeamp as ca

LENGTHS = [0.13e-6, 0.2e-6, 0.4e-6, 0.8e-6]  # the shortest channel, then 1.5, 3 and 6 times as long: the book's 60, 100, 200, 400 nm
BOOK = {  # Table 5.13, 65 nm: gm/ID (S/A), fT (GHz), Cgg/(CS + CF)
    60: (20.7, 9.6, 0.116), 100: (21.9, 7.5, 0.155), 200: (17.0, 5.1, 0.247), 400: (10.0, 3.9, 0.345),
}


def main():
    rep = Report("5.7", "Charge amplifier optimization (constant noise and bandwidth)", pages="291-294")
    rep.text(f"""
        For a given noise and bandwidth the drain current of the charge amplifier is ID = 4kT gamma wc^2 (CS + CF)^2 / in^2 * K, with
        K = (ID/gm) / (1 - (C1/CFtot) wc/wT)^2 (5.33, 5.34). K trades the transit frequency against gm/ID: a higher fT shrinks the bracket,
        but it comes with a lower gm/ID. For CFtot/C1 = {ca.FO:g} and fc = {eng(ca.FC, 'Hz')} the book evaluates K on a sweep of gm/ID = 5 to 25 S/A with
        the tables for L = 60, 100, 200 and 400 nm (Figure 5.32), lists the optima (Table 5.13), and computes Cgg/(CS + CF) from (5.32). The first-order
        theory (5.36, 5.37) puts the optimum at fT = 3 (C1/CFtot) fc = {eng(3 / ca.FO * ca.FC, 'Hz')} and Cgg = (CS + CF)/2. The book's 65 nm devices give
        gm/ID = {', '.join(f'{BOOK[b][0]:g}' for b in BOOK)} S/A and fT = {', '.join(f'{BOOK[b][1]:g}' for b in BOOK)} GHz at L = 60, 100, 200 and 400 nm.
        IHP's LV gate lengths 0.13, 0.2, 0.4 and 0.8 µm stand in for these four: the shortest, then about 1.5, 3 and 6 times as long.
    """)

    # --- device choice: can each device build the specification? --------------------------------------------
    rep.heading("Device choice")
    cands = {ca.label(name, length): ca.candidate(name, length) for name, length in ca.CANDIDATES}
    limits = {key: (ca.fc_limit(c["mos"], c["L"], at_optimum=True), ca.fc_limit(c["mos"], c["L"], at_optimum=False)) for key, c in cands.items()}
    usable = [k for k, c in cands.items() if not c["flags"] and np.isfinite(c["figure"])]
    best = min(c["figure"] for k, c in cands.items() if k in usable)
    chosen_key = min(usable, key=lambda k: (cands[k]["figure"], cands[k]["design"]["area"]))
    rows = {}
    for key, c in cands.items():
        d = c["design"]
        verdict = "; ".join(c["flags"])
        if np.isfinite(c["figure"]) and key != chosen_key:
            verdict = "; ".join(part for part in (f"{c['figure'] / best:.2f}x the current at equal CS + CF", verdict) if part)
        rows[key] = {
            "gm/ID at K min (S/A)": c["g"], "fT (GHz)": d["fT"] / 1e9 if d else None,
            "Cgg/(CS + CF)": d["ratio"] if d and np.isfinite(d["ratio"]) else None, "gamma": d["gamma"] if d else None,
            "current at equal CS + CF": c["figure"] / best if np.isfinite(c["figure"]) else None,
            "highest fc, optimum buildable (GHz)": limits[key][0] / 1e9,
            "highest fc, any gm/ID buildable (GHz)": limits[key][1] / 1e9,
            "verdict": verdict,
        }
    chosen = cands[chosen_key]
    name, mos = chosen["name"], chosen["mos"]
    rep.candidates(rows, chosen_key, caption=(
        f"Every device at the minimum of K for fc = {eng(ca.FC, 'Hz')} and CFtot/C1 = {ca.FO:g}. 'Current at equal CS + CF' is gamma K, the factor of (5.33) with the table's gamma, "
        f"relative to the best device. The last two columns are the highest bandwidth for which an amplifier with {eng(ca.NOISE, 'A')}/rtHz at fc and CS = {eng(ca.CS, 'F')} can "
        f"be built (CF > 0, CB > 0 and a buffer fan-out CF/CB of at most {ca.FO_BUFFER_MAX:g}), at the K minimum itself and at any inversion level. The 3.3 V devices are "
        f"at VDS = {tech.device('sg13_hv_nmos').vds_default:g} V, half their supply."), digits=3)
    pmos = cands[ca.label("sg13_lv_pmos", 0.13e-6)]
    hv = cands[ca.label("sg13_hv_nmos", 0.45e-6)]
    rf = cands[ca.label("sg13_lv_rf_nmos", 0.13e-6)]
    other_l = cands[ca.label("sg13_lv_nmos", 0.2e-6)]
    lim_n, lim_p = limits[chosen_key], limits[ca.label("sg13_lv_pmos", 0.13e-6)]

    fig, ax = figure()
    k_ref = chosen["figure"]
    styles = ("-", (0, (5, 1)), "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (1, 1)))
    for (key, c), style in zip(cands.items(), styles):
        m = c["mos"]
        _, _, k, _ = ca.optimum(m, c["L"], weigh_gamma=True)
        ax.plot(ca.GM_ID, k / k_ref, linestyle=style, linewidth=2.2 if key == chosen_key else 1.2, label=key.replace(", L = ", ", "))
        if np.isfinite(c["figure"]):
            ax.plot([c["g"]], [c["figure"] / k_ref], "o", mfc="none", color="black", markersize=4)
    ax.set_xlim(5, 25)
    ax.set_ylim(0, 8)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("Drain current at equal CS + CF, gamma K (relative)")
    ax.legend(loc="upper right", fontsize=7)
    rep.figure(fig, "devices", f"The current factor gamma K (the table's gamma times K of (5.34)) against gm/ID for the candidate devices, fc = {eng(ca.FC, 'Hz')}, "
                               f"relative to the least value of {chosen_key.split(',')[0]} at L = {chosen['L'] * 1e6:g} µm; circles mark the minimum of K alone, which is the operating point of the table above.")
    rep.text(f"""
        The criterion is the drain current at the noise and bandwidth targets, which for a given CS + CF is gamma K (5.33). {chosen_key} needs the least. The p-channel
        LV device needs {pmos['figure'] / best:.1f} times as much, as its fT at the optimum is {eng(pmos['design']['fT'], 'Hz')} against {eng(chosen['design']['fT'], 'Hz')} and its gamma
        {pmos['design']['gamma']:.2f} against {chosen['design']['gamma']:.2f}. The RF n-channel variant needs {rf['figure'] / best:.2f} times and the same device at L = {other_l['L'] * 1e6:g} µm
        {other_l['figure'] / best:.2f} times. The 3.3 V devices need a 3.3 V supply and are listed for information; the n-channel one would need {hv['figure'] / best:.1f} times the
        current. The specification is within reach of the chosen device without scaling, but not by much: at its K minimum it can build an amplifier up to {lim_n[0] / 1e9:.2f} GHz
        ({lim_n[1] / 1e9:.2f} GHz with any inversion level) against the {ca.FC / 1e9:g} GHz asked, while the p-channel device reaches {lim_p[0] / 1e9:.2f} GHz at its minimum.
        The gate resistance of the RF layout is not in the tables; Example 5.8 simulates it.
    """)

    # --- design: Figure 5.32 and Table 5.13 -----------------------------------------------------------------
    rep.heading("Design")
    curves = {}
    for length in LENGTHS:
        g_opt, fT_opt, k, wt = ca.optimum(mos, length)
        g_w, fT_w, _, _ = ca.optimum(mos, length, weigh_gamma=True)
        curves[length] = dict(g=g_opt, fT=fT_opt, k=k, wt=wt, g_weighted=g_w, kmin=float(np.nanmin(k)))
    k_ref = curves[LENGTHS[0]]["kmin"]
    rep.table(
        ["L (µm)", "gm/ID (S/A)", "fT (GHz)", "Cgg/(CS + CF)", "K min, relative", "Book: L (nm)", "gm/ID", "fT (GHz)", "Cgg/(CS + CF)", "gm/ID with gamma (S/A)"],
        [[length * 1e6, c["g"], c["fT"] / 1e9, 1 / (ca.FO * c["fT"] / ca.FC - 1), c["kmin"] / k_ref, book_l, *BOOK[book_l], c["g_weighted"]]
         for (length, c), book_l in zip(curves.items(), BOOK)],
        caption=f"{name} at the minimum of K (the left half; the right half is the book's Table 5.13, 65 nm). The last column is the minimum of gamma K, with the gamma of the table at each "
                "inversion level in place of the book's constant.",
        digits=3,
    )
    fig, ax = figure()
    styles = [dict(linewidth=2.2), dict(linewidth=1.2), dict(linestyle="--"), dict(linestyle="-.")]
    for length, style in zip(LENGTHS, styles):
        c = curves[length]
        line, = ax.plot(ca.GM_ID, c["k"] / k_ref, label=f"L = {length * 1e6:g} µm", **style)
        ax.plot([c["g"]], [c["kmin"] / k_ref], "o", color=line.get_color(), fillstyle="none")
    ax.set_xlim(5, 25)
    ax.set_ylim(0, 1.15 * max(c["kmin"] for c in curves.values()) / k_ref)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel(f"K factor of (5.34), relative to the minimum at L = {LENGTHS[0] * 1e6:g} µm")
    ax.legend(loc="upper right")
    rep.figure(fig, "k_factor", f"The factor K of (5.34), which sets the drain current at fixed noise and bandwidth, against gm/ID for {name} at four gate lengths "
                                f"(fc = {eng(ca.FC, 'Hz')}, CFtot/C1 = {ca.FO:g}), relative to its minimum at {LENGTHS[0] * 1e6:g} µm; circles mark the minima (cf. the book's Figure 5.32).")
    c0, c1, c2, c3 = (curves[x] for x in LENGTHS)
    shallow = np.nan_to_num(c0["k"] / k_ref, nan=np.inf) <= 1.05
    rep.text(f"""
        The minima are shallow, and the shortest channel is barely better than the next: at L = {LENGTHS[0] * 1e6:g} µm K stays within 5 % of its minimum from
        {ca.GM_ID[shallow].min():.1f} to {ca.GM_ID[shallow].max():.1f} S/A, and the minimum at {LENGTHS[1] * 1e6:g} µm is {100 * (c1['kmin'] / k_ref - 1):.0f} % higher. Longer channels push the
        optimum into strong inversion (gm/ID = {c2['g']:.1f} S/A at {LENGTHS[2] * 1e6:g} µm, {c3['g']:.1f} S/A at {LENGTHS[3] * 1e6:g} µm) and cost
        {c2['kmin'] / k_ref:.1f} and {c3['kmin'] / k_ref:.1f} times the current. The first-order optimum, fT = {eng(3 / ca.FO * ca.FC, 'Hz')} and Cgg/(CS + CF) = 0.5, is not
        reached by the shortest device (fT = {eng(c0['fT'], 'Hz')}, ratio {1 / (ca.FO * c0['fT'] / ca.FC - 1):.2f}); the longest channel comes closest ({eng(c3['fT'], 'Hz')},
        {1 / (ca.FO * c3['fT'] / ca.FC - 1):.2f}), where the device is in strong inversion, as in the book.
    """)

    # --- ngspice: the data behind the table ------------------------------------------------------------------
    rep.heading("ngspice check")
    rows_cmp = []
    for length in LENGTHS:
        c = curves[length]
        d = ca.size(mos, length, c["g"])
        run = f"ex5_07_L{round(length * 1e9)}"
        sim = spice.run(run, ca.bias_deck(mos, run, d["W"], length, d["ID"], mos.vdd / 2))
        rows_cmp += [
            (f"L = {length * 1e6:g} µm: gm/ID (S/A)", c["g"], sim["m1_gm"] / sim["m1_id"]),
            (f"L = {length * 1e6:g} µm: fT = gm/(2 pi Cgg) (GHz)", c["fT"] / 1e9, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e9),
        ]
    rep.compare(rows_cmp, caption=(
        f"The book does not simulate this example. ngspice checks what its Table 5.13 reports: each optimum transistor, sized with the flow of Example 5.8 "
        f"(ID from (5.33)), biased at VDS = {mos.vdd / 2:g} V."))
    rep.text(f"""
        The transit frequency from the tables is within {max(abs(r[2] / r[1] - 1) for r in rows_cmp[1::2]) * 100:.1f} % of the simulated one at every length; the gm/ID rows
        confirm that the width and current of the flow land on the table's operating point.
    """)

    # --- the K analysis against the exact small-signal model ----------------------------------------------------
    refined = {length: ca.candidate_refined(name, length) for length in LENGTHS}
    pm_r = ca.candidate_refined("sg13_lv_pmos", 0.13e-6)
    rows_r = []
    for length in LENGTHS:
        r = refined[length]
        rb = ca.size(mos, length, curves[length]["g"])
        rows_r.append([length * 1e6, curves[length]["g"], rb["ID"] * 1e3, r["g"], r["figure"] * 1e3, 100 * (r["figure"] / rb["ID"] - 1),
                       r["figure"] / refined[LENGTHS[0]]["figure"], curves[length]["kmin"] / k_ref])
    rep.table(["L (µm)", "gm/ID at the K minimum (S/A)", "ID there, closed forms (mA)", "gm/ID of the least current, exact model (S/A)", "its ID (mA)", "difference of ID (%)",
               "ID relative to L = 0.13 µm, exact model", "K min relative to L = 0.13 µm"], rows_r,
              caption="The K analysis of this example (closed forms (5.23) to (5.25)) against the exact small-signal model of Example 5.8 for the same device: the model has the current falling "
                      "toward weak inversion until the buffer's fan-out limit stops it, so its least-current inversion level lies above the K minimum, and the current is lower. The ranking of the lengths "
                      "is the same.", digits=3)
    rep.text(f"""
        The K factor is the book's measure of the trade between fT and gm/ID, and it ranks the devices and the lengths as the exact model does: the current relative to the shortest channel is
        {', '.join(f'{r[6]:.2f}' for r in rows_r)} with the model against {', '.join(f'{r[7]:.2f}' for r in rows_r)} for K. Its absolute currents differ ({rows_r[0][5]:+.0f} % at L = {LENGTHS[0] * 1e6:g} µm), because (5.23) neglects the
        feed-forward and loading through Cgd and the output conductance (Example 5.8 sizes with the exact model).
        The K figure of merit also leaves out how the buffer's fan-out limit and the device's gamma enter the real current: with the exact model the LV p-channel device at L = {pm_r['L'] * 1e6:g} µm needs
        {eng(pm_r['figure'], 'A')} against {eng(refined[LENGTHS[0]]['figure'], 'A')} for the n-channel one, the opposite order to the K ranking of the candidate table above; Example 5.8 uses the exact model for the choice.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"Process and lengths: IHP SG13G2 LV n-channel at L = {', '.join(f'{x * 1e6:g}' for x in LENGTHS)} µm in place of 60, 100, 200 and 400 nm. The optima sit "
        f"at gm/ID = {', '.join(f'{curves[x]['g']:.1f}' for x in LENGTHS)} S/A (book {', '.join(f'{BOOK[b][0]:g}' for b in BOOK)}), with fT = "
        f"{', '.join(f'{curves[x]['fT'] / 1e9:.1f}' for x in LENGTHS)} GHz (book {', '.join(f'{BOOK[b][1]:g}' for b in BOOK)}): lower fT throughout, as IHP's channels are slower, but the same pattern of "
        "a shallow optimum at high gm/ID for the short channels and a move into strong inversion for the long ones.",
        "The specification (fc = 3 GHz, CFtot/C1 = 3) is the book's and is kept: the chosen device reaches it, so nothing is scaled.",
        f"A buildable amplifier also needs CB > 0 and a buffer fan-out CF/CB of at most {ca.FO_BUFFER_MAX:g} (the upper end of the 2 to 5 that the book names, page 284); the book's "
        "flow does not check them. They limit the bandwidth that each device can reach at its optimum, as the last two columns of the candidate table show.",
    ])

    for key, value, unit in (("gm_id_L0", c0["g"], "S/A"), ("fT_L0", c0["fT"], "Hz")):
        rep.value(key, value, unit)
    rep.value("optimum_gm_id", {f"{x * 1e6:g}": curves[x]["g"] for x in LENGTHS})
    rep.value("device", name)
    rep.summary(
        f"Charge amplifier, inversion level at constant noise and bandwidth (fc = {eng(ca.FC, 'Hz')})",
        f"{name}: optimum gm/ID = {', '.join(f'{curves[x]['g']:.1f}' for x in LENGTHS)} S/A at L = {', '.join(f'{x * 1e6:g}' for x in LENGTHS)} µm; "
        f"fT = {c0['fT'] / 1e9:.1f} GHz at {LENGTHS[0] * 1e6:g} µm",
    )
    rep.save()


if __name__ == "__main__":
    main()
