"""Example 5.9: charge amplifier re-sizing for smaller area.

Book: redo Example 5.8 at gm/ID = 18 S/A instead of the optimum and quantify the change in current and
width. (65 nm: fT = 12.5 GHz, Cgg/(CF + CS) = 0.087, ID = 1.33 mA, W = 272 µm, CF = 2.50 pF; against
Example 5.8 the current is 22 % higher and the width 45 % smaller.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice, tech

import _chargeamp as ca

L = 0.13e-6
GM_ID_RESIZED = 18.0  # S/A, the book's value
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

    # --- device choice --------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    cands = {label(name, length): ca.candidate(name, length, gm_id=GM_ID_RESIZED) for name, length in CANDIDATES}
    usable = [k for k, c in cands.items() if not c["flags"] and np.isfinite(c["figure"])]
    best = min(cands[k]["figure"] for k in usable)
    chosen_key = min(usable, key=lambda k: (cands[k]["figure"], cands[k]["design"]["area"]))
    rows = {}
    for key, c in cands.items():
        d = c["design"]
        ok = d is not None and np.isfinite(d["ID"])
        verdict = "; ".join(c["flags"])
        if np.isfinite(c["figure"]) and key != chosen_key:
            verdict = "; ".join(part for part in (f"{c['figure'] / best:.2f}x the current at equal CS + CF", verdict) if part)
        rows[key] = {
            "fT (GHz)": d["fT"] / 1e9 if d else None, "Cgg/(CS + CF)": d["ratio"] if ok else None,
            "current at equal CS + CF": c["figure"] / best if np.isfinite(c["figure"]) else None,
            "ID (mA)": d["ID"] * 1e3 if ok else None, "W (µm)": d["W"] * 1e6 if ok else None,
            "W L (µm^2)": d["area"] * 1e12 if ok else None, "CF (pF)": d["cf"] * 1e12 if ok else None,
            "CB (fF)": d["cb"] * 1e15 if ok else None, "CF/CB": d["buffer_fo"] if ok else None, "verdict": verdict,
        }
    chosen = cands[chosen_key]
    name, mos, d1 = chosen["name"], chosen["mos"], chosen["design"]
    rep.candidates(rows, chosen_key, caption=(
        f"Every device at gm/ID = {GM_ID_RESIZED:g} S/A, sized by Example 5.8's flow (the 3.3 V devices at VDS = {tech.device('sg13_hv_nmos').vds_default:g} V, half their supply). 'Current at equal CS + CF' is gamma K (5.33) "
        f"at that inversion level, relative to the best device."), digits=3)
    pmos, hv, rf = cands[label("sg13_lv_pmos", 0.13e-6)], cands[label("sg13_hv_nmos", 0.45e-6)], cands[label("sg13_lv_rf_nmos", 0.13e-6)]
    unbuildable = [k for k, c in cands.items() if c["flags"]]
    rep.text(f"""
        The criterion is the one of Example 5.8, the least current at the noise and bandwidth targets, now at the fixed inversion level: {chosen_key}
        needs the least (gamma K at equal CS + CF; the p-channel device {pmos['figure'] / best:.1f} times, the 3.3 V n-channel device {hv['figure'] / best:.1f}, the RF n-channel device
        {rf['figure'] / best:.2f}). {len(unbuildable)} of the {len(cands)} candidates do not build at this level (last column).
    """)

    # --- design ---------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    g_opt, _, _, _ = ca.optimum(mos, L)
    d0 = ca.size(mos, L, g_opt)
    ng0, ng1 = mos.fingers(d0["W"]), mos.fingers(d1["W"])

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
        caption=f"Sizing for {spec}. W = {d1['W'] * 1e6:.1f} µm is {ng1} fingers (the optimum: {d0['W'] * 1e6:.1f} µm, {ng0} fingers).",
        digits=4,
    )
    sweep_g = np.arange(12.0, 23.0, 0.1)
    sweep = ca.size(mos, L, sweep_g)
    ok = ca.feasible(sweep)
    fig, ax = figure()
    ax.plot(sweep_g, sweep["ID"] * 1e3, color="C0")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("ID (mA)", color="C0")
    ax2 = ax.twinx()
    ax2.plot(sweep_g, sweep["W"] * 1e6, color="C1")
    ax2.set_ylabel("W (µm)", color="C1")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    beyond = sweep_g[~ok & (sweep_g > g_opt)]
    if len(beyond):
        ax.axvspan(beyond.min(), sweep_g.max(), color="gray", alpha=0.15)
    for g, d_, tag in ((d0["gm_id"], d0, "Example 5.8"), (GM_ID_RESIZED, d1, "Example 5.9")):
        ax.plot([g], [d_["ID"] * 1e3], "o", color="C0")
        ax2.plot([g], [d_["W"] * 1e6], "s", color="C1")
        ax.annotate(tag, (g, d_["ID"] * 1e3), textcoords="offset points", xytext=(4, 10), fontsize=8)
    rep.figure(fig, "tradeoff", f"Current (left) and width (right) of the sized amplifier against gm/ID for {name} at L = {L * 1e6:g} µm: the current-area trade-off "
                                f"behind Example 5.9. The shaded part is where the buffer's fan-out CF/CB exceeds {ca.FO_BUFFER_MAX:g}.")
    rep.text(f"""
        Against the optimum of Example 5.8 ({d0['gm_id']:.1f} S/A) the {GM_ID_RESIZED:g} S/A design needs {percent(d1['ID'], d0['ID']):+.1f} % current, {percent(d1['W'], d0['W']):+.1f} % width
        and {percent(d1['cf'], d0['cf']):+.1f} % CF (book: {percent(BOOK_59['ID'], BOOK_58['ID']):+.0f} %, {percent(BOOK_59['W'], BOOK_58['W']):+.0f} %, {percent(BOOK_59['cf'], BOOK_58['cf']):+.0f} %). The optimum is shallow here too: the
        current rises by less than the width falls, and the rise is larger than the K curve alone would give because CF
        grows with fT (CS + CF follows from (5.25)), as in the book. IHP's optimum is already at a lower inversion level than the book's
        ({d0['gm_id']:.1f} against {BOOK_58['gm_id']} S/A), so {GM_ID_RESIZED:g} S/A is a smaller step from it.
    """)

    # --- ngspice ---------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    runs = {}
    for tag, d in (("ex5_09_opt", d0), ("ex5_09_resized", d1)):
        sim = spice.run(tag, ca.deck(mos, tag, d))
        runs[tag] = (sim, ca.measure(sim, tag), ca.operating_point(mos, L, d["W"], d["ID"]))
    sim, m, op = runs["ex5_09_resized"]
    sim0, m0, _ = runs["ex5_09_opt"]
    gain_ideal = ca.CS / (d1["cf"] + sim["m1_cgd"])
    rep.compare([
        ("VGS (V), lookup at VDS = VGS", op["vgs"], sim["m1_vgs"]),
        ("gm (mS), lookup at VDS = VGS", op["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm (mS), sizing at VDS = 0.6 V", d1["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm/ID (S/A)", d1["gm_id"], sim["m1_gm"] / sim["m1_id"]),
        ("Cgg (fF), sizing at VDS = 0.6 V", d1["cgg"] * 1e15, sim["m1_cgg"] * 1e15),
        ("Cgd (fF), sizing at VDS = 0.6 V", d1["cgd"] * 1e15, sim["m1_cgd"] * 1e15),
        ("Cdd (fF), sizing at VDS = 0.6 V", d1["cdd"] * 1e15, sim["m1_cdd"] * 1e15),
        ("mid-band gain, CS/(CF + Cgd)", gain_ideal, m["mid"]),
        ("fc (GHz)", ca.FC / 1e9, m["fc"] / 1e9),
        ("noise at 3 GHz (pA/rtHz)", ca.NOISE * 1e12, m["noise"] * 1e12),
    ], caption=f"The re-sized amplifier of Figure 5.33 in ngspice: M1 W = {d1['W'] * 1e6:.1f} µm in {ng1} fingers, L = {L * 1e6:g} µm, ID = {eng(d1['ID'], 'A')}, "
               f"CF = {eng(d1['cf'], 'F')}, CB = {eng(d1['cb'], 'F')}.")
    ps = dict(gm=sim["m1_gm"], gds=sim["m1_gds"], cgs=sim["m1_cgs"], cgd=sim["m1_cgd"], cdd=sim["m1_cdd"], sth=sim["m1_sth"], cgg=sim["m1_cgg"])
    models = []
    for label_, p_, kwargs in (("two nodes, gds = 0", ps, {"gds": False}), ("two nodes with gds", ps, {}),
                               ("... and the non-reciprocal part of the PSP capacitances", {**ps, "dcg": sim["m1_dcg"]}, {}),
                               ("two nodes with gds, lookups at the circuit's bias", op, {})):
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
        The bandwidth is {percent(m['fc'], ca.FC):+.0f} % from the target, as in Example 5.8: (5.23) with the simulation's own element values gives {eng(ca.book_bandwidth(ps, d1), 'Hz')}, the exact
        two-node analysis {eng(models[2][2], 'Hz')} ({percent(models[2][2], m['fc']):+.1f} % from ngspice), so the excess is the effect of the loading and feed-forward through Cgd and of gds, which the
        formulas of the book drop, and not a flaw of the tables (gm and the capacitances are within {max(abs(percent(sim['m1_gm'], d1['gm'])), abs(percent(sim['m1_cgg'], d1['cgg'])), abs(percent(sim['m1_cdd'], d1['cdd']))):.1f} %
        of the lookups). The noise agrees within {abs(percent(m['noise'], ca.NOISE)):.1f} %.
    """)
    rep.table(
        ["ngspice", "gm/ID (S/A)", "ID (mA)", "W (µm)", "fc (GHz)", "noise at 3 GHz (pA/rtHz)"],
        [[f"Example 5.8, gm/ID = {d0['gm_id']:.1f}", sim0["m1_gm"] / sim0["m1_id"], d0["ID"] * 1e3, d0["W"] * 1e6, m0["fc"] / 1e9, m0["noise"] * 1e12],
         [f"Example 5.9, gm/ID = {GM_ID_RESIZED:g}", sim["m1_gm"] / sim["m1_id"], d1["ID"] * 1e3, d1["W"] * 1e6, m["fc"] / 1e9, m["noise"] * 1e12]],
        caption="Both designs meet the targets; the bandwidth exceeds the target as in Example 5.8, for the reasons given there.",
        digits=4,
    )
    fig, (ax1, ax2) = figure(rows=2, size=(6.4, 6.4))
    for tag, mm, text in (("Example 5.8", m0, f"gm/ID = {d0['gm_id']:.1f}"), ("Example 5.9", m, f"gm/ID = {GM_ID_RESIZED:g}")):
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
    rep.figure(fig, "response", "ngspice: (a) frequency response vo/vtest and (b) input-referred noise current of the two designs; dotted lines mark 3 GHz and 50 pA/rtHz.")

    rep.heading("Differences from the book")
    rep.bullets([
        f"Process: IHP SG13G2 LV n-channel, L = {L * 1e6:g} µm. At {GM_ID_RESIZED:g} S/A it has fT = {eng(d1['fT'], 'Hz')} (book {eng(BOOK_59['fT'], 'Hz')}) and the design needs "
        f"{eng(d1['ID'], 'A')} and {d1['W'] * 1e6:.0f} µm (book {eng(BOOK_59['ID'], 'A')}, {BOOK_59['W'] * 1e6:.0f} µm): {percent(d1['ID'], d0['ID']):+.0f} % current and {percent(d1['W'], d0['W']):+.0f} % width "
        f"against {percent(BOOK_59['ID'], BOOK_58['ID']):+.0f} % and {percent(BOOK_59['W'], BOOK_58['W']):+.0f} %.",
        f"The optimum of Example 5.8 is at {d0['gm_id']:.1f} S/A here ({BOOK_58['gm_id']} S/A in the book), so the same {GM_ID_RESIZED:g} S/A is a smaller step from it and saves less width.",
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
