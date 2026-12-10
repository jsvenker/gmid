"""Example 5.9: charge amplifier re-sizing for smaller area.

Book: redo Example 5.8 at gm/ID = 18 S/A instead of the optimum and quantify the change in current and
width. (65 nm: fT = 12.5 GHz, Cgg/(CF + CS) = 0.087, ID = 1.33 mA, W = 272 µm, CF = 2.50 pF; against
Example 5.8 the current is 22 % higher and the width 45 % smaller.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice

import _chargeamp as ca

L = 0.13e-6
GM_ID_RESIZED = 18.0  # S/A, the book's value
RF_CELLS = 25  # parallel cells of the RF layout in the candidate comparison
TIE = 0.03  # currents within this fraction of the least count as equal
TOL = 0.02  # a simulated design meets the specification within this fraction
BOOK_58 = dict(gm_id=21.9, fT=7.5e9, ratio=0.155, cf=2.30e-12, ID=1.09e-3, W=495e-6)
BOOK_59 = dict(gm_id=18.0, fT=12.5e9, ratio=0.087, cf=2.50e-12, ID=1.33e-3, W=272e-6)
CANDIDATES = [
    ("sg13_lv_nmos", 0.13e-6), ("sg13_lv_nmos", 0.2e-6), ("sg13_lv_pmos", 0.13e-6),
    ("sg13_lv_rf_nmos", 0.13e-6), ("sg13_lv_rf_pmos", 0.13e-6), ("sg13_hv_nmos", 0.45e-6), ("sg13_hv_pmos", 0.4e-6),
]


def label(name, length):
    return ca.label(name, length)


def percent(new, old):
    return 100 * (new / old - 1)


def main():
    rep = Report("5.9", "Charge amplifier re-sizing for smaller area", pages="296-297")
    spec = f"fc = {eng(ca.FC, 'Hz')}, {eng(ca.NOISE, 'A')}/rtHz at fc, CS = {eng(ca.CS, 'F')}, CFtot/C1 = {ca.FO:g}"
    rep.text(f"""
        Book: the minimum of K in Example 5.7 is shallow, so a lower inversion level costs little current and saves much width.
        Example 5.9 redoes the sizing of Example 5.8 at gm/ID = {GM_ID_RESIZED:g} S/A for the same specification ({spec}). In the book's 65 nm
        process the device has fT = {eng(BOOK_59['fT'], 'Hz')} there, Cgg/(CF + CS) = {BOOK_59['ratio']}, and the design needs ID = {eng(BOOK_59['ID'], 'A')},
        W = {BOOK_59['W'] * 1e6:.0f} µm and CF = {eng(BOOK_59['cf'], 'F')}: {percent(BOOK_59['ID'], BOOK_58['ID']):+.0f} % current, {percent(BOOK_59['W'], BOOK_58['W']):+.0f} % width
        and {percent(BOOK_59['cf'], BOOK_58['cf']):+.0f} % CF against Example 5.8.
    """)

    rep.text(f"""
        The sizing uses the exact small-signal model of Figure 5.33 built from the lookups (Example 5.8) in place of the closed forms (5.23) to (5.25): at the given inversion level the width and CF
        are solved so that the model gives fc = {eng(ca.FC, 'Hz')} and {eng(ca.NOISE, 'A')}/rtHz at fc, with the device biased as the circuit biases it (VDS = VGS). The book flow stays as the reference.
    """)

    # --- device choice --------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    cands = {label(name, length): ca.candidate_refined(name, length, gm_id=GM_ID_RESIZED) for name, length in CANDIDATES}
    sims = {}
    for i, (key, c) in enumerate(cands.items()):
        dd = c["design"]
        if dd is not None and dd["cb"] > 0 and not ca.refined_problems(dd):
            sims[key] = (spice.run(f"ex5_09_cand{i}", ca.deck(c["mos"], f"ex5_09_cand{i}", dd, cells=RF_CELLS if c["mos"].rfmode else 1)), None)
            sims[key] = (sims[key][0], ca.measure(sims[key][0], f"ex5_09_cand{i}"))

    def misses(key):
        if key not in sims:
            return []
        mm = sims[key][1]
        return ([f"ngspice: {mm['fc'] / 1e9:.2f} GHz < {ca.FC / 1e9:g}"] if mm["fc"] < ca.FC * (1 - TOL) else []) + \
               ([f"ngspice: {mm['noise'] * 1e12:.1f} pA/rtHz > {ca.NOISE * 1e12:g}"] if mm["noise"] > ca.NOISE * (1 + TOL) else [])

    usable = [k for k, c in cands.items() if not c["flags"] and np.isfinite(c["figure"]) and not misses(k)]
    best = min(cands[k]["figure"] for k in usable)
    tied = [k for k in usable if cands[k]["figure"] <= (1 + TIE) * best]  # currents within TIE of the least count as equal: the smaller gate area decides
    chosen_key = min(tied, key=lambda k: (cands[k]["design"]["area"], cands[k]["figure"]))
    rows = {}
    for key, c in cands.items():
        d = c["design"]
        ok = d is not None
        verdict = "; ".join(c["flags"] + misses(key))
        if ok and key != chosen_key:
            verdict = "; ".join(part for part in (f"{c['figure'] / best:.2f}x the current", verdict) if part)
        rows[key] = {
            "fT (GHz)": d["fT"] / 1e9 if ok else None, "Cgg/(CS + CF)": d["ratio"] if ok else None,
            "ID (mA)": d["ID"] * 1e3 if ok else None, "W (µm)": d["W"] * 1e6 if ok else None,
            "W L (µm^2)": d["area"] * 1e12 if ok else None, "CF (pF)": d["cf"] * 1e12 if ok else None,
            "CB (fF)": d["cb"] * 1e15 if ok else None, "CF/CB": d["buffer_fo"] if ok else None,
            "ID, book flow (mA)": c["book"]["design"]["ID"] * 1e3 if c["book"]["design"] is not None and np.isfinite(c["book"]["design"]["ID"]) else None,
            "fc, ngspice (GHz)": sims[key][1]["fc"] / 1e9 if key in sims else None, "noise at 3 GHz, ngspice (pA/rtHz)": sims[key][1]["noise"] * 1e12 if key in sims else None, "verdict": verdict,
        }
    chosen = cands[chosen_key]
    name, mos, d1, curves = chosen["name"], chosen["mos"], chosen["design"], chosen["curves"]
    rep.candidates(rows, chosen_key, caption=(
        f"Every device at gm/ID = {GM_ID_RESIZED:g} S/A, sized with the exact small-signal model and simulated as sized (the RF variants as {RF_CELLS} parallel cells; the 3.3 V devices for the circuit's own bias VDS = VGS, as every device here). "
        f"'ID, book flow' is the current of the book's closed-form flow at the same inversion level."), digits=3)
    unbuildable = [k for k, c in cands.items() if c["flags"] or misses(k)]
    cands[label("sg13_lv_nmos", 0.13e-6)]
    p58 = ca.candidate_refined("sg13_lv_pmos", 0.13e-6)
    rep.text(f"""
        The criterion is the one of Example 5.8, the least current at the noise and bandwidth targets, now at the fixed inversion level of {GM_ID_RESIZED:g} S/A and, since this example is about area, with currents within {100 * TIE:.0f} % of the least counted as equal and the smaller gate area W L deciding among them ({', '.join(tied)}): {chosen_key} needs {eng(d1['ID'], 'A')} and {d1['area'] * 1e12:.1f} µm².
        {len(unbuildable)} of the {len(cands)} candidates do not build or miss the targets at this level (last column); the RF n-channel variant needs
        less current by the tables but misses the noise target in ngspice because of its gate resistance (Example 5.8). The device Example 5.8 chose, the LV p-channel one, reaches its fan-out limit at {p58['g']:.1f} S/A, below {GM_ID_RESIZED:g}, so its
        optimum is already the lower-inversion design that this example looks for and the trade of this example does not exist for it; the n-channel devices have their optimum above {GM_ID_RESIZED:g} S/A, and the comparison
        below is for the best of them.
    """)

    # --- design ---------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    opt = ca.candidate_refined(name, L)
    d0 = opt["design"]
    ng0, ng1 = mos.fingers(d0["W"]), mos.fingers(d1["W"])
    b0, b1 = opt["book"]["design"], chosen["book"]["design"]

    rep.table(
        ["Quantity", "Book, Example 5.8", "Book, Example 5.9", f"{name}, optimum", f"{name}, gm/ID = {GM_ID_RESIZED:g}"],
        [
            ["gm/ID (S/A)", BOOK_58["gm_id"], BOOK_59["gm_id"], d0["gm_id"], d1["gm_id"]],
            ["fT (GHz)", BOOK_58["fT"] / 1e9, BOOK_59["fT"] / 1e9, d0["fT"] / 1e9, d1["fT"] / 1e9],
            ["Cgg/(CS + CF)", BOOK_58["ratio"], BOOK_59["ratio"], d0["ratio"], d1["ratio"]],
            ["CF (pF)", BOOK_58["cf"] * 1e12, BOOK_59["cf"] * 1e12, d0["cf"] * 1e12, d1["cf"] * 1e12],
            ["Cgg (fF)", None, None, d0["cgg"] * 1e15, d1["cgg"] * 1e15],
            ["gm (mS)", None, None, d0["gm"] * 1e3, d1["gm"] * 1e3],
            ["ID (mA)", BOOK_58["ID"] * 1e3, BOOK_59["ID"] * 1e3, d0["ID"] * 1e3, d1["ID"] * 1e3],
            ["JD (µA/µm)", BOOK_58["ID"] / BOOK_58["W"], BOOK_59["ID"] / BOOK_59["W"], d0["JD"], d1["JD"]],
            ["W (µm)", BOOK_58["W"] * 1e6, BOOK_59["W"] * 1e6, d0["W"] * 1e6, d1["W"] * 1e6],
            ["CB (fF)", None, None, d0["cb"] * 1e15, d1["cb"] * 1e15],
            ["CF/CB", None, None, d0["buffer_fo"], d1["buffer_fo"]],
            ["ID against the optimum (%)", None, percent(BOOK_59["ID"], BOOK_58["ID"]), 0.0, percent(d1["ID"], d0["ID"])],
            ["W against the optimum (%)", None, percent(BOOK_59["W"], BOOK_58["W"]), 0.0, percent(d1["W"], d0["W"])],
            ["CF against the optimum (%)", None, percent(BOOK_59["cf"], BOOK_58["cf"]), 0.0, percent(d1["cf"], d0["cf"])],
        ],
        caption=f"Sizing for {spec} with the exact small-signal model. W = {d1['W'] * 1e6:.1f} µm is {ng1} fingers (the optimum: {d0['W'] * 1e6:.1f} µm, {ng0} fingers).",
        digits=4,
    )
    designs = [x for x in ca.size_refined(curves, L, np.arange(12.0, 23.0, 0.1)) if x is not None]
    sweep_g = np.array([x["gm_id"] for x in designs])
    ok = np.array([ca.feasible_design(x) for x in designs])
    fig, ax = figure()
    ax.plot(sweep_g, np.array([x["ID"] for x in designs]) * 1e3, color="C0")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("ID (mA)", color="C0")
    ax2 = ax.twinx()
    ax2.plot(sweep_g, np.array([x["W"] for x in designs]) * 1e6, color="C1")
    ax2.set_ylabel("W (µm)", color="C1")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    beyond = sweep_g[~ok & (sweep_g > d0["gm_id"])]
    if len(beyond):
        ax.axvspan(beyond.min(), sweep_g.max(), color="gray", alpha=0.15)
    for g, d_, tag in ((d0["gm_id"], d0, "optimum"), (GM_ID_RESIZED, d1, "Example 5.9")):
        ax.plot([g], [d_["ID"] * 1e3], "o", color="C0")
        ax2.plot([g], [d_["W"] * 1e6], "s", color="C1")
        ax.annotate(tag, (g, d_["ID"] * 1e3), textcoords="offset points", xytext=(4, 10), fontsize=8)
    rep.figure(fig, "tradeoff", f"Current (left) and width (right) of the amplifier sized with the exact model against gm/ID for {name} at L = {L * 1e6:g} µm: the current-area trade-off "
                                f"behind Example 5.9. The shaded part is where the buffer's fan-out CF/CB exceeds {ca.FO_BUFFER_MAX:g}.")
    rep.text(f"""
        Against the optimum ({d0['gm_id']:.1f} S/A) the {GM_ID_RESIZED:g} S/A design needs {percent(d1['ID'], d0['ID']):+.1f} % current, {percent(d1['W'], d0['W']):+.1f} % width
        and {percent(d1['cf'], d0['cf']):+.1f} % CF (book: {percent(BOOK_59['ID'], BOOK_58['ID']):+.0f} %, {percent(BOOK_59['W'], BOOK_58['W']):+.0f} %, {percent(BOOK_59['cf'], BOOK_58['cf']):+.0f} %). The trade is the book's: the width
        falls by more than the current rises. With the book flow's closed forms the same step gave {percent(b1['ID'], b0['ID']):+.0f} % current and {percent(b1['W'], b0['W']):+.0f} % width.
    """)

    # --- ngspice ---------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    runs = {}
    for tag, d in (("ex5_09_opt", d0), ("ex5_09_resized", d1), ("ex5_09_book_resized", b1)):
        sim = spice.run(tag, ca.deck(mos, tag, d))
        runs[tag] = (sim, ca.measure(sim, tag))
    sim, m = runs["ex5_09_resized"]
    sim0, m0 = runs["ex5_09_opt"]
    simb, mb = runs["ex5_09_book_resized"]
    gain_ideal = ca.CS / (d1["cf"] + sim["m1_cgd"])
    rep.compare([
        ("VGS (V)", d1["vgs"], sim["m1_vgs"]),
        ("VDS (V), equal to VGS through the bias resistor", d1["vds"], sim["m1_vds"]),
        ("gm (mS)", d1["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm/ID (S/A)", d1["gm_id"], sim["m1_gm"] / sim["m1_id"]),
        ("gds (mS)", d1["gds"] * 1e3, sim["m1_gds"] * 1e3),
        ("Cgg (fF)", d1["cgg"] * 1e15, sim["m1_cgg"] * 1e15),
        ("Cgd (fF)", d1["cgd"] * 1e15, sim["m1_cgd"] * 1e15),
        ("Cdd (fF)", d1["cdd"] * 1e15, sim["m1_cdd"] * 1e15),
        ("mid-band gain, exact model", d1["model_mid"], m["mid"]),
        ("fc (GHz), exact model", d1["model_fc"] / 1e9, m["fc"] / 1e9),
        ("noise at 3 GHz (pA/rtHz), exact model", d1["model_noise"] * 1e12, m["noise"] * 1e12),
    ], caption=f"The re-sized amplifier of Figure 5.33 in ngspice: M1 W = {d1['W'] * 1e6:.1f} µm in {ng1} fingers, L = {L * 1e6:g} µm, ID = {eng(d1['ID'], 'A')}, "
               f"CF = {eng(d1['cf'], 'F')}, CB = {eng(d1['cb'], 'F')}.")
    ps = dict(gm=sim["m1_gm"], gds=sim["m1_gds"], cgs=sim["m1_cgs"], cgd=sim["m1_cgd"], cdd=sim["m1_cdd"], sth=sim["m1_sth"], cgg=sim["m1_cgg"])
    rep.book_formula([
        ("mid-band gain CS/(CF + Cgd)", gain_ideal, m["mid"]),
        ("fc (GHz), (5.23)", ca.book_bandwidth(ps, d1) / 1e9, m["fc"] / 1e9),
        ("noise at 3 GHz (pA/rtHz), (5.24)", ca.book_noise(ps, ca.FC, d1) * 1e12, m["noise"] * 1e12),
    ], caption="The book's closed forms with the circuit's own element values (the simulator's operating point) against the simulation.", digits=4)
    models = []
    for label_, p_, kwargs in (("two nodes, gds = 0", ps, {"gds": False}), ("two nodes with gds", ps, {}),
                               ("... and the non-reciprocal part of the PSP capacitances", {**ps, "dcg": sim["m1_dcg"]}, {}),
                               ("two nodes with gds, lookups at the circuit's bias (the prediction)", d1["p"], {})):
        gain_, noise_ = ca.small_signal(m["f"], p_, d1, **kwargs)
        mid_, fc_ = ca.bandwidth_of(m["f"], gain_)
        models.append((label_, mid_, fc_, float(np.exp(np.interp(np.log(ca.FC), np.log(m["f"]), np.log(noise_))))))
    rep.table(
        ["Model of the circuit", "mid-band gain (dB)", "fc (GHz)", "noise at 3 GHz (pA/rtHz)"],
        [["(5.22) to (5.24), ngspice's operating point", 20 * np.log10(gain_ideal), ca.book_bandwidth(ps, d1) / 1e9, ca.book_noise(ps, ca.FC, d1) * 1e12],
         *[[k, 20 * np.log10(v1), v2 / 1e9, v3 * 1e12] for k, v1, v2, v3 in models],
         ["ngspice", 20 * np.log10(m["mid"]), m["fc"] / 1e9, m["noise"] * 1e12]],
        caption="Where ngspice and the book's formulas part for the re-sized design, with the two-node analysis of Example 5.8 (the gate follows the drain through CF, "
                "Cgd feeds forward, gds and the non-reciprocal capacitance of the PSP model are kept).",
        digits=4,
    )
    rep.text(f"""
        The exact model predicts the bandwidth within {abs(percent(m['fc'], d1['model_fc'])):.1f} % and the noise within {abs(percent(m['noise'], d1['model_noise'])):.1f} %; what is left of the bandwidth gap is the non-reciprocal part of the
        PSP capacitances (Cdg - Cgd = {eng(sim['m1_dcg'], 'F')}), which the tables do not hold. (5.23) with the simulation's own element values gives {eng(ca.book_bandwidth(ps, d1), 'Hz')} where ngspice gives {eng(m['fc'], 'Hz')}
        ({percent(m['fc'], ca.book_bandwidth(ps, d1)):+.0f} %): it treats the feedback through CF as one-way, puts the whole Cgd on the drain node and drops gds, and these terms weigh more for IHP's slower device
        with its lower gm/gds than for the book's 65 nm one. (5.24) holds within {abs(percent(m['noise'], ca.book_noise(ps, ca.FC, d1))):.1f} %.
    """)
    rep.table(
        ["ngspice", "gm/ID (S/A)", "ID (mA)", "W (µm)", "fc (GHz)", "noise at 3 GHz (pA/rtHz)"],
        [[f"Example 5.8 sizing, optimum, gm/ID = {d0['gm_id']:.1f}", sim0["m1_gm"] / sim0["m1_id"], d0["ID"] * 1e3, d0["W"] * 1e6, m0["fc"] / 1e9, m0["noise"] * 1e12],
         [f"Example 5.9 sizing, gm/ID = {GM_ID_RESIZED:g}", sim["m1_gm"] / sim["m1_id"], d1["ID"] * 1e3, d1["W"] * 1e6, m["fc"] / 1e9, m["noise"] * 1e12],
         [f"Example 5.9, book flow, gm/ID = {GM_ID_RESIZED:g} (before)", simb["m1_gm"] / simb["m1_id"], b1["ID"] * 1e3, b1["W"] * 1e6, mb["fc"] / 1e9, mb["noise"] * 1e12]],
        caption="Both refined designs meet the targets; the book-flow design is listed for the before-and-after comparison (it overshoots the bandwidth).",
        digits=4,
    )
    fig, (ax1, ax2) = figure(rows=2, size=(6.4, 6.4))
    for tag, mm, text in (("optimum", m0, f"gm/ID = {d0['gm_id']:.1f}"), ("Example 5.9", m, f"gm/ID = {GM_ID_RESIZED:g}")):
        ax1.semilogx(mm["f"], 20 * np.log10(mm["h"]), label=f"{tag}, {text}")
        ax2.loglog(mm["fn"], mm["i_noise"] * 1e12, label=f"{tag}, {text}")
    ax1.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax1.set_xlim(1e7, 1e11)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("abs(vo/vtest) (dB)")
    ax1.legend(loc="lower left")
    ax2.axhline(ca.NOISE * 1e12, color="gray", linestyle=":", linewidth=1)
    ax2.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax2.set_xlim(1e7, 1e11)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Input noise (pA/rtHz)")
    ax2.legend(loc="upper left")
    rep.figure(fig, "response", "ngspice: (a) frequency response vo/vtest and (b) input-referred noise current of the two refined designs; dotted lines mark 3 GHz and 50 pA/rtHz.")

    rep.heading("Differences from the book")
    rep.bullets([
        f"Process: IHP SG13G2 {name}, L = {L * 1e6:g} µm. At {GM_ID_RESIZED:g} S/A it has fT = {eng(d1['fT'], 'Hz')} (book {eng(BOOK_59['fT'], 'Hz')}) and the design needs "
        f"{eng(d1['ID'], 'A')} and {d1['W'] * 1e6:.0f} µm (book {eng(BOOK_59['ID'], 'A')}, {BOOK_59['W'] * 1e6:.0f} µm): {percent(d1['ID'], d0['ID']):+.0f} % current and {percent(d1['W'], d0['W']):+.0f} % width "
        f"against {percent(BOOK_59['ID'], BOOK_58['ID']):+.0f} % and {percent(BOOK_59['W'], BOOK_58['W']):+.0f} %.",
        f"Sizing with the exact small-signal model in place of (5.23) to (5.25): {eng(d1['ID'], 'A')} and {d1['W'] * 1e6:.0f} µm against {eng(b1['ID'], 'A')} and {b1['W'] * 1e6:.0f} µm from the closed forms, and a simulated bandwidth of "
        f"{eng(m['fc'], 'Hz')} against {eng(mb['fc'], 'Hz')} ({percent(mb['fc'], ca.FC):+.0f} % from the target).",
        f"The optimum of the refined flow for this device is at {d0['gm_id']:.1f} S/A ({BOOK_58['gm_id']} S/A in the book), set by the buffer's fan-out limit of {ca.FO_BUFFER_MAX:g}.",
        "The specification is the book's, no scaling. CB = C1 - Cdd and gamma from the tables, as in Example 5.8.",
    ])

    for key, value, unit in (("ID", d1["ID"], "A"), ("W", d1["W"], "m"), ("L", L, "m"), ("CF", d1["cf"], "F"), ("CB", d1["cb"], "F"),
                             ("fT", d1["fT"], "Hz"), ("fc_ngspice", m["fc"], "Hz"), ("noise_ngspice", m["noise"], "A/rtHz")):
        rep.value(key, value, unit)
    rep.value("device", name)
    rep.summary(
        f"Charge amplifier re-sized at gm/ID = {GM_ID_RESIZED:g} S/A for smaller area",
        f"W = {d1['W'] * 1e6:.0f} µm in {ng1} fingers, L = {L * 1e6:g} µm, ID = {eng(d1['ID'], 'A')} ({percent(d1['ID'], d0['ID']):+.0f} %), width {percent(d1['W'], d0['W']):+.0f} % against Example 5.8; "
        f"simulated fc = {eng(m['fc'], 'Hz')}, {m['noise'] * 1e12:.1f} pA/rtHz at 3 GHz",
    )
    rep.save()


if __name__ == "__main__":
    main()
