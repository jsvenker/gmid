"""Example 5.6: charge amplifier optimization at constant drain current.

Book: with ID = 1 mA and CF + CS = 1 pF, sweep the transistor width and plot the noise factor
(CF + CS + Cgg)^2/gm of (5.24) against Cgg/(CF + CS) for L = 60, 100, 200 and 400 nm (Figure 5.31); tabulate
Cgg/(CF + CS), gm/ID, fT and W at the minima (Table 5.12). (65 nm, L = 60 nm: 0.14, 17.1 S/A, 18.5 GHz, 169 um;
the square-law result (5.29) is Cgg = (CF + CS)/3.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice, tech

import _chargeamp as ca

ID = 1e-3
CFS = 1e-12  # CF + CS
LENGTHS = [0.13e-6, 0.2e-6, 0.4e-6, 0.8e-6]  # the shortest channel, then 1.5, 3 and 6 times as long: the book's 60, 100, 200, 400 nm
BOOK = {  # Table 5.12, 65 nm: Cgg/(CS + CF), gm/ID (S/A), fT (GHz), W (um)
    60: (0.14, 17.1, 18.5, 169.1), 100: (0.19, 17.0, 14.0, 168.7), 200: (0.23, 12.6, 8.6, 117.4), 400: (0.28, 8.4, 4.8, 73.0),
}
BOOK_SQUARE_LAW = dict(penalty=15, width=2.4)  # page 289: sizing per the square law costs 15 % noise and 2.4 times the width
W = np.arange(5, 1000.5, 1.0) * 1e-6
CANDIDATES = [c for c in ca.CANDIDATES if c != ("sg13_lv_nmos", 0.2e-6)]  # every device at its shortest channel
F_REF = 1e9  # the noise of different devices is compared at 1 GHz


def sweep(mos, L):
    """Cgg, gm and the drain noise density of the whole device for ID = 1 mA at the widths W (lookups by
    current density, the book's lookup(nch, 'CGG_W', 'ID_W', ID./W, 'L', L))."""
    jd = ID / W
    return (W * mos.lookup("CGG_W", ID_W=jd, L=L), W * mos.lookup("GM_W", ID_W=jd, L=L),
            W * mos.lookup("STH_W", ID_W=jd, L=L))


def optimum(mos, L):
    """The width that minimizes (CF + CS + Cgg)^2/gm, and what is there."""
    cgg, gm, sth = sweep(mos, L)
    factor = (CFS + cgg) ** 2 / gm
    i = int(np.nanargmin(factor))
    noise = np.sqrt(sth) / gm * 2 * np.pi * F_REF * (CFS + cgg)  # (5.24) along the sweep, with the table's gamma
    return dict(i=i, W=W[i], ratio=cgg[i] / CFS, gm_id=gm[i] / ID, fT=gm[i] / (2 * np.pi * cgg[i]), factor=factor,
                cgg=cgg[i], gm=gm[i], gamma=sth[i] / (ca.kt4(mos) * gm[i]), noise=noise[i], noise_sweep=noise,
                cgg_sweep=cgg, gm_sweep=gm)


def main():
    rep = Report("5.6", "Charge amplifier optimization (constant ID)", pages="287-289")
    rep.text(f"""
        The input noise of the charge amplifier (5.24) is proportional to (CS + CF + Cgg)^2/gm. At a fixed drain current
        ID = {eng(ID, 'A')} and a fixed CF + CS = {eng(CFS, 'F')} the width W moves both Cgg and, through the current density, gm, so the
        factor has a minimum. The book finds it numerically for four gate lengths, because the square-law estimate
        Cgg = (CF + CS)/3 (5.29) ignores moderate inversion and mobility degradation: it sweeps W = 5 to 1000 µm, plots the factor against
        Cgg/(CF + CS) (Figure 5.31) and lists Cgg/(CF + CS), gm/ID, fT and W at the minima (Table 5.12). In the book's 65 nm process the minimum
        at L = 60 nm lies at Cgg/(CF + CS) = {BOOK[60][0]}, with gm/ID = {BOOK[60][1]} S/A, fT = {BOOK[60][2]} GHz and W = {BOOK[60][3]} µm.
        IHP's LV gate lengths 0.13, 0.2, 0.4 and 0.8 µm stand in for 60, 100, 200 and 400 nm: the shortest, then about 1.5, 3 and 6 times as long.
    """)

    # --- device choice ------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    best = {ca.label(name, length): optimum(tech.device(name), length) for name, length in CANDIDATES}
    needs_hv = {ca.label(name, length): tech.device(name).family == "hv" for name, length in CANDIDATES}
    buildable = [k for k in best if not needs_hv[k]]
    chosen_key = min(buildable, key=lambda k: best[k]["noise"])
    least = best[chosen_key]["noise"]
    rows = {}
    for key, o in best.items():
        verdict = [] if key == chosen_key else [f"{o['noise'] / least:.2f}x the noise"]
        if needs_hv[key]:
            verdict.append("needs a 3.3 V supply")
        rows[key] = {
            "W (µm)": o["W"] * 1e6, "Cgg/(CS + CF)": o["ratio"], "gm/ID (S/A)": o["gm_id"], "fT (GHz)": o["fT"] / 1e9, "gamma": o["gamma"],
            "factor (pF^2/mS)": o["factor"][o["i"]] / 1e-12 ** 2 * 1e-3, "noise at 1 GHz (pA/rtHz)": o["noise"] * 1e12,
            "verdict": "; ".join(verdict),
        }
    name = chosen_key.split(",")[0]
    mos = tech.device(name)
    chosen = best[chosen_key]
    rep.candidates(rows, chosen_key, caption=(
        f"Every device at its shortest channel, at the width where the factor (CF + CS + Cgg)^2/gm is least for ID = {eng(ID, 'A')} and CF + CS = {eng(CFS, 'F')}. "
        f"The noise is (5.24) at 1 GHz with the table's own gamma at that point. The 3.3 V devices are at VDS = {tech.device('sg13_hv_nmos').vds_default:g} V, half their supply."), digits=3)
    pmos, hv = best[ca.label("sg13_lv_pmos", 0.13e-6)], best[ca.label("sg13_hv_nmos", 0.45e-6)]
    rf = best[ca.label("sg13_lv_rf_nmos", 0.13e-6)]
    fig, ax = figure()
    for (n, length), (key, o), style in zip(CANDIDATES, best.items(), ("-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1)))):
        ax.plot(o["cgg_sweep"] / CFS, o["noise_sweep"] * 1e12, linestyle=style, linewidth=2.2 if key == chosen_key else 1.2, label=key.replace(", L = ", ", "))
        ax.plot([o["ratio"]], [o["noise"] * 1e12], "o", mfc="none", color="black", markersize=4)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.9 * least * 1e12, 2.5 * least * 1e12)
    ax.set_xlabel("Cgg/(CS + CF)")
    ax.set_ylabel("Noise density at 1 GHz (pA/rtHz)")
    ax.legend(loc="upper right", fontsize=7)
    rep.figure(fig, "devices", f"Input noise density (5.24) at 1 GHz against Cgg/(CS + CF) for the candidate devices at ID = {eng(ID, 'A')}, CF + CS = {eng(CFS, 'F')}, "
                               "each at its shortest channel; circles mark the minima of the factor.")
    rep.text(f"""
        The criterion is the lowest noise at the given current and capacitance. {chosen_key.split(',')[0]} gives {least * 1e12:.2f} pA/rtHz at 1 GHz;
        the p-channel LV device is {pmos['noise'] / least:.2f} times as noisy, because its fT at the optimum is {eng(pmos['fT'], 'Hz')} against
        {eng(chosen['fT'], 'Hz')} and its gamma {pmos['gamma']:.2f} against {chosen['gamma']:.2f}. The RF n-channel variant is level with it ({rf['noise'] / least:.2f} times) in this
        quasi-static comparison; the gate resistance of its layout, which the tables do not hold, is simulated in Example 5.8. The 3.3 V devices are listed for
        information with their numbers at half their own supply: they need a 3.3 V supply, which the 1.2 V circuit of the book does not have, and the n-channel
        one would be {hv['noise'] / least:.2f} times as noisy ({eng(hv['fT'], 'Hz')} at its optimum).
    """)

    # --- design: Figure 5.31, Table 5.12 -----------------------------------------------------------------------
    rep.heading("Design")
    curves = {length: optimum(mos, length) for length in LENGTHS}
    ref = curves[LENGTHS[0]]["factor"][curves[LENGTHS[0]]["i"]]
    rep.table(
        ["L (µm)", "Cgg/(CS + CF) at the minimum", "gm/ID there (S/A)", "fT there (GHz)", "width W (µm)", "noise, relative", "Book: L (nm)", "Cgg/(CS + CF)", "gm/ID", "fT (GHz)", "W (µm)"],
        [[length * 1e6, c["ratio"], c["gm_id"], c["fT"] / 1e9, c["W"] * 1e6, c["factor"][c["i"]] / ref, book_l, *BOOK[book_l]]
         for (length, c), book_l in zip(curves.items(), BOOK)],
        caption=f"{name} at the minima of the factor (cf. the book's Table 5.12, whose values are in the right half; 65 nm). 'Noise, relative' is the minimum of "
                f"(CF + CS + Cgg)^2/gm against that of L = {LENGTHS[0] * 1e6:g} µm.",
        digits=3,
    )
    fig, ax = figure()
    styles = [dict(linewidth=2.2), dict(linewidth=1.2), dict(linestyle="--"), dict(linestyle="-.")]
    for length, style in zip(LENGTHS, styles):
        c = curves[length]
        line, = ax.plot(c["cgg_sweep"] / CFS, c["factor"] / ref, label=f"L = {length * 1e6:g} µm", **style)
        ax.plot([c["ratio"]], [c["factor"][c["i"]] / ref], "o", color=line.get_color(), fillstyle="none")
    ax.axvline(1 / 3, color="black", linestyle=":", linewidth=1.5)
    ax.annotate("square law, 1/3", (1 / 3, 0), textcoords="offset points", xytext=(4, 56), rotation=90, fontsize=8)
    ax.set_xlim(0, 0.7)
    ax.set_ylim(0.8, 3.2)
    ax.set_xlabel("Cgg/(CS + CF)")
    ax.set_ylabel(f"Noise factor (relative to the minimum at L = {LENGTHS[0] * 1e6:g} µm)")
    ax.legend(loc="upper right")
    rep.figure(fig, "noise_vs_cgg", f"Noise factor (CF + CS + Cgg)^2/gm of {name} at ID = {eng(ID, 'A')} and CF + CS = {eng(CFS, 'F')} against Cgg/(CS + CF), "
                                    f"for four gate lengths and relative to the minimum at {LENGTHS[0] * 1e6:g} µm; circles mark the minima, the dotted line the square-law "
                                    "optimum (cf. the book's Figure 5.31).")
    # sizing per the square law, as the book does for its shortest channel
    c0, c3 = curves[LENGTHS[0]], curves[LENGTHS[3]]
    x0 = c0["cgg_sweep"] / CFS
    j = int(np.nanargmin(np.abs(x0 - 1 / 3)))
    penalty = 100 * (c0["factor"][j] / c0["factor"][c0["i"]] - 1)
    width = W[j] / c0["W"]
    shallow = np.nan_to_num(c0["factor"] / c0["factor"][c0["i"]], nan=np.inf) <= 1.05
    growth = c3["factor"][c3["i"]] / ref
    rep.text(f"""
        The minima are shallow: at L = {LENGTHS[0] * 1e6:g} µm the factor stays within 5 % of its minimum for Cgg/(CS + CF) from
        {x0[shallow].min():.2f} to {x0[shallow].max():.2f}. The optimum, {c0['ratio']:.2f}, lies well below the square-law 1/3; sizing at 1/3 would cost
        {penalty:.0f} % noise and a device {width:.1f} times as wide (book: {BOOK_SQUARE_LAW['penalty']} % and {BOOK_SQUARE_LAW['width']} times). Longer channels move the optimum
        toward 1/3 ({c3['ratio']:.2f} at {LENGTHS[3] * 1e6:g} µm), into strong inversion (gm/ID falls from {c0['gm_id']:.1f} to {c3['gm_id']:.1f} S/A) and to
        smaller devices ({c0['W'] * 1e6:.0f} to {c3['W'] * 1e6:.0f} µm). In the square law the minimum noise grows in proportion to L (5.28), a factor
        {LENGTHS[3] / LENGTHS[0]:.1f} over this range; here it grows by {growth:.1f} (book: 2.5 over a length ratio of 6.7), because mobility degradation and
        moderate inversion weaken the dependence.
    """)

    # Figure 5.30: the noise of (5.25) against the total capacitance
    fig, ax = figure()
    total = np.logspace(-1, 1, 100) * 1e-12
    gamma_book = 0.8  # the book's value for this figure
    for fc, style in ((0.1e9, dict(linewidth=1.0)), (1e9, dict(linewidth=2.4)), (10e9, dict(linestyle="--"))):
        noise = np.sqrt(4 * tech.kB * 300.15 * gamma_book * 2 * np.pi * fc * total * ca.FO)
        ax.loglog(total * 1e12, noise * 1e12, label=f"fc = {fc / 1e9:g} GHz", **style)
    ax.set_xlabel("CS + CF + Cgg (pF)")
    ax.set_ylabel("Input noise density at f = fc (pA/rtHz)")
    ax.legend(loc="upper left")
    rep.figure(fig, "noise_vs_capacitance", f"Input noise density from (5.25) at ω = ωc against the total capacitance at the input node, for CFtot/C1 = {ca.FO:g} and "
                                            f"γ = {gamma_book:g}, at three bandwidths (cf. the book's Figure 5.30).")

    # --- ngspice ----------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    rows_cmp = []
    for length in LENGTHS:
        c = curves[length]
        run = f"ex5_06_L{round(length * 1e9)}"
        sim = spice.run(run, ca.bias_deck(mos, run, c["W"], length, ID, mos.vdd / 2))
        factor_sim = (CFS + sim["m1_cgg"]) ** 2 / sim["m1_gm"]
        rows_cmp += [
            (f"L = {length * 1e6:g} µm: gm (mS)", c["gm"] * 1e3, sim["m1_gm"] * 1e3),
            (f"L = {length * 1e6:g} µm: Cgg (fF)", c["cgg"] * 1e15, sim["m1_cgg"] * 1e15),
            (f"L = {length * 1e6:g} µm: (CF + CS + Cgg)^2/gm (pF^2/mS)", c["factor"][c["i"]] * 1e21, factor_sim * 1e21),
        ]
    rep.compare(rows_cmp, caption=(
        f"The book does not simulate this example. ngspice checks the lookups the result rests on: {name} at the width of each minimum, ID = {eng(ID, 'A')}, "
        f"VDS = {mos.vdd / 2:g} V."))
    worst = {key: max(abs(r[2] / r[1] - 1) for r in rows_cmp[i::3]) * 100 for key, i in (("gm", 0), ("cgg", 1), ("factor", 2))}
    rep.text(f"""
        The tables agree with the simulator at the optima. The noise factor, which Figure 5.31 plots, differs by at most
        {worst['factor']:.1f} %, the transconductance by {worst['gm']:.2f} % and the gate capacitance by {worst['cgg']:.1f} %.
    """)

    ratios, gm_ids, fts, widths = (np.array([curves[x][key] for x in LENGTHS]) for key in ("ratio", "gm_id", "fT", "W"))
    trend = np.all(np.diff(ratios) > 0) and np.all(np.diff(gm_ids) < 0) and np.all(np.diff(fts) < 0) and np.all(np.diff(widths) < 0)
    rep.heading("Differences from the book")
    rep.bullets([
        f"Process and lengths: IHP SG13G2 LV n-channel at L = {', '.join(f'{x * 1e6:g}' for x in LENGTHS)} µm in place of 60, 100, 200 and 400 nm. At the shortest channel "
        f"the optimum is Cgg/(CS + CF) = {c0['ratio']:.2f} at gm/ID = {c0['gm_id']:.1f} S/A, fT = {c0['fT'] / 1e9:.1f} GHz, W = {c0['W'] * 1e6:.0f} µm (book, 60 nm: "
        f"{BOOK[60][0]}, {BOOK[60][1]} S/A, {BOOK[60][2]} GHz, {BOOK[60][3]} µm): the minimum lies at lower gm/ID and fT, as IHP's shortest channel is slower than 60 nm. "
        + ("With the length the optimum moves as in the book: Cgg/(CS + CF) rises, gm/ID, fT and W fall." if trend else "The optima do not all move with the length as in the book."),
        "The plotted factor assumes a constant gamma, as the book does; the candidate table uses the gamma of each device's table at its optimum.",
        "The book has no SPICE step here; the ngspice check above covers the lookups behind the result.",
    ])

    for key, value, unit in (("optimum_ratio", c0["ratio"], ""), ("optimum_gm_id", c0["gm_id"], "S/A"), ("optimum_fT", c0["fT"], "Hz"), ("optimum_W", c0["W"], "m")):
        rep.value(key, value, unit)
    rep.value("device", name)
    rep.summary(
        f"Charge amplifier at constant ID = {eng(ID, 'A')}, CF + CS = {eng(CFS, 'F')}",
        f"{name}, L = {LENGTHS[0] * 1e6:g} µm: noise minimum at Cgg/(CS + CF) = {c0['ratio']:.2f}, W = {c0['W'] * 1e6:.0f} µm, gm/ID = {c0['gm_id']:.1f} S/A, fT = {c0['fT'] / 1e9:.1f} GHz",
    )
    rep.save()


if __name__ == "__main__":
    main()
