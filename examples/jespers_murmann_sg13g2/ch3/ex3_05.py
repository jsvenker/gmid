"""Example 3.5: sizing in weak inversion given a width constraint.

Book: an ultra-low-power IGS with CL = 1 pF and ID = 0.8 nA; find L for a low-frequency gain of about 150 with W >= 5 µm; compute
VGS, fT and fu; verify in SPICE; VDS = 0.6 V, VSB = 0. (65 nm: JD = 0.16 nA/µm, L = 500 nm, gm/ID = 30.5 S/A, fT = 445 kHz,
gm = 24.4 nS, fu = 3.82 kHz, VGS = 128 mV; SPICE gain 145, gm/ID 30.5, fT 442 kHz, fu 3.87 kHz, VGS 128 mV.)
"""

import numpy as np

from _igs_tradeoff import COLORS, SHORT, crossing, devices, simulate_igs
from bookkit import Report, eng, figure, tech

ID = 0.8e-9
CL = 1e-12
W_MIN = 5e-6
GAIN = 150.0
# ngspice at nanoamps: the default absolute current tolerance (1e-12 A) and gmin (1e-12 S) are the size of the signal here
TIGHT = [".options abstol=1e-18 gmin=1e-18 reltol=1e-6 vntol=1e-9 itl1=1000 gminsteps=200"]
L_SETS = {"lv": [0.2e-6, 0.5e-6, 1.0e-6, 2.0e-6], "hv": [0.8e-6, 1.5e-6, 3.0e-6, 5.0e-6]}


def design(mos, jd, L):
    """gm/ID, fT, VGS, gain at a current density and length (the book: lookup(nch,'GM_ID','ID_W',JD,'L',L) ...)."""
    gm_id = mos.lookup("GM_ID", ID_W=jd, L=L)
    ft = mos.lookup("GM_CGG", ID_W=jd, L=L) / (2 * np.pi)
    gm = gm_id * ID
    return dict(L=L, gm_id=gm_id, ft=ft, gm=gm, fu=gm / (2 * np.pi * CL), VGS=mos.lookup_vgs(ID_W=jd, L=L, METHOD="linear"),
                gain=mos.lookup("GM_GDS", ID_W=jd, L=L), cdd_w=mos.lookup("CDD_W", ID_W=jd, L=L), cgg_w=mos.lookup("CGG_W", ID_W=jd, L=L))


def main():
    jd = ID / W_MIN
    rep = Report("3.5", "Sizing in weak inversion given a width constraint", pages="127-131")
    rep.text(f"""
        Book: an ultra-low-power intrinsic gain stage with CL = {eng(CL, 'F')} and ID = {eng(ID, 'A')} (the differential pair of a sensor node that draws 1 nW from 0.6 V); find L for a low-frequency gain of about {GAIN:g}
        with a width of at least {W_MIN * 1e6:g} µm, and compute VGS, fT and fu; verify in SPICE; VDS = half the supply, VSB = 0. The width of {W_MIN * 1e6:g} µm gives JD = ID/W = {jd * 1e9 * 1e-6:.2f} nA/µm, far into weak inversion, so
        gm/ID is almost constant and L sets the gain. In the book's 65 nm process: L = 500 nm, gm/ID = 30.5 S/A, fT = 445 kHz, gm = 24.4 nS, fu = 3.82 kHz, VGS = 128 mV (SPICE: gain 145, fu 3.87 kHz).
    """)

    mos_all = devices()
    L_axis = {n: np.geomspace(m.L[0], m.L[-1], 400) for n, m in mos_all.items()}
    gain_L = {n: mos_all[n].lookup("GM_GDS", ID_W=jd, L=L_axis[n]) for n in mos_all}
    L_need = {n: float(crossing(L_axis[n], gain_L[n][:, None], GAIN)[0]) for n in mos_all}

    rep.heading("Device choice")
    designs = {n: design(mos_all[n], jd, L_need[n]) for n in mos_all if np.isfinite(L_need[n])}
    chosen = min((n for n in designs if mos_all[n].family == "lv"), key=lambda n: W_MIN * designs[n]["L"])  # 1.2 V supply: LV devices only
    rows = {}
    for n, mos in mos_all.items():
        d = designs.get(n)
        rows[n] = {
            "VDS (V)": mos.vdd / 2,
            "max abs(Av0), L up to table end": float(np.nanmax(gain_L[n])),
            "L for abs(Av0) = 150 (µm)": d["L"] * 1e6 if d else float("nan"),
            "gate area at W = 5 µm (µm²)": W_MIN * d["L"] * 1e12 if d else float("nan"),
            "gm/ID (S/A)": d["gm_id"] if d else float("nan"),
            "VGS (mV)": d["VGS"] * 1e3 if d else float("nan"),
            "fT (kHz)": d["ft"] / 1e3 if d else float("nan"),
            "fu (kHz)": d["fu"] / 1e3 if d else float("nan"),
            "verdict": (f"area {W_MIN * d['L'] * 1e12 / (W_MIN * designs[chosen]['L'] * 1e12):.2f}× the smallest" if n != chosen else "smallest gate area") if d else f"gain {GAIN:g} not reached below {mos.L[-1] * 1e6:g} µm",
        }
    first = chosen
    rows = {first: rows[first], **{k: v for k, v in rows.items() if k != first}}
    for n in rows:  # the book's supply is 1.2 V: an HV device is information only
        if tech.DEVICES[n][0] == "hv":
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    rep.candidates(rows, chosen, caption=f"Each device at ID = {eng(ID, 'A')} and W = {W_MIN * 1e6:g} µm (JD = {jd:.2e} A/m), VDS = half the supply: the L for a gain of {GAIN:g}.")
    d = designs[chosen]
    mos = mos_all[chosen]
    rep.text(f"""
        The current is fixed, so there is no current to minimize; the criterion is the smallest gate area, since width and length both cost area and capacitance and the gain only has to reach {GAIN:g}. At this current
        density every device is in weak inversion (gm/ID = {min(x['gm_id'] for x in designs.values()):.1f} to {max(x['gm_id'] for x in designs.values()):.1f} S/A) and fu follows from gm/ID alone, so the devices differ in the length they need. {chosen} needs L = {d['L'] * 1e6:.2f} µm,
        the others {', '.join(f"{designs[n]['L'] * 1e6:.2f} µm ({n})" for n in designs if n != chosen)}.
        {'The LV n-channel device reaches only a gain of ' + f"{float(np.nanmax(gain_L['sg13_lv_nmos'])):.0f} at {mos_all['sg13_lv_nmos'].L[-1] * 1e6:g} µm, its longest table length, and is not a candidate." if 'sg13_lv_nmos' not in designs else ''}
        At VDS = {mos.vdd / 2:g} V and JD = {jd:.2e} A/m, VGS = {d['VGS'] * 1e3:.0f} mV, below the threshold voltage of the device
        ({mos.lookup('VT', ID_W=jd, L=d['L']) * 1e3:.0f} mV there); the table's current density at VGS = 0 is {mos.lookup('ID_W', VGS=0.0, L=d['L']):.2e} A/m, so the design current density is {jd / mos.lookup('ID_W', VGS=0.0, L=d['L']):.1f} times that at VGS = 0: the stage works in the
        subthreshold tail of the PSP model, which the tables hold and the ngspice run below confirms.
    """)

    rep.heading("Design")
    rep.table(["Quantity", "Value"], [
        ["JD = ID/W (A/m)", jd], ["L (µm)", d["L"] * 1e6], ["W (µm)", W_MIN * 1e6], ["Fingers", mos.fingers(W_MIN)], ["abs(Av0)", d["gain"]], ["gm/ID (S/A)", d["gm_id"]], ["fT (kHz)", d["ft"] / 1e3],
        ["gm = gm/ID·ID (nS)", d["gm"] * 1e9], ["fu = gm/(2π CL) (kHz)", d["fu"] / 1e3], ["VGS (mV)", d["VGS"] * 1e3], ["fan-out fT/fu", d["ft"] / d["fu"]],
    ], caption=f"{chosen}: the book's calculation with lookups at JD and L.")

    # Figure 3.15: gm/ID against JD; Figure 3.16: gain and fT against JD
    jd_axis = np.logspace(-5, 2, 200)  # A/m
    fig, axes = figure(2, 2, size=(11, 7))
    for ax, (n, m) in zip(axes.flat, mos_all.items()):
        ls = [m.L[0]] + (L_SETS["lv"] if "_lv_" in n else L_SETS["hv"])
        for l in ls:
            ax.semilogx(jd_axis * 1e-6, m.lookup("GM_ID", ID_W=jd_axis, L=l), label=f"L = {l * 1e6:g} µm")
        ax.axvline(jd * 1e-6, color="black", linewidth=1.5)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("JD (A/µm)")
        ax.set_ylabel("gm/ID (S/A)")
        ax.set_ylim(5, 35)
        ax.legend(fontsize=7, loc="lower left")
    rep.figure(fig, "fig3_15", f"gm/ID against drain current density for several gate lengths, VDS = half the supply; the vertical line is JD = {jd * 1e-6 * 1e9:.2f} nA/µm of the design: the book's Figure 3.15 for the four devices.")
    fig, axes = figure(4, 2, size=(10, 13))
    for (a, b), (n, m) in zip(axes, mos_all.items()):
        ls = [m.L[0]] + (L_SETS["lv"] if "_lv_" in n else L_SETS["hv"])
        for l in ls:
            a.plot(jd_axis * 1e-6, m.lookup("GM_GDS", ID_W=jd_axis, L=l), label=f"L = {l * 1e6:g} µm")
            a.set_xscale("log")
            b.loglog(jd_axis * 1e-6, m.lookup("GM_CGG", ID_W=jd_axis, L=l) / (2 * np.pi), label=f"L = {l * 1e6:g} µm")
        for x in (a, b):
            x.axvline(jd * 1e-6, color="black", linewidth=1.5)
            x.set_xlabel("JD (A/µm)")
        a.set_ylabel("gm/gds")
        b.set_ylabel("fT (Hz)")
        a.set_title(n, fontsize=9)
        a.legend(fontsize=7)
        a.set_yscale("log")
        a.set_ylim(10, 3e4)
        b.set_ylim(1e3, 1e11)
    rep.figure(fig, "fig3_16", "Intrinsic gain (left) and transit frequency (right) against drain current density for several gate lengths: the book's Figure 3.16 for the four devices.")
    fig, ax = figure()
    for n, m in mos_all.items():
        ax.semilogx(L_axis[n] * 1e6, gain_L[n], color=COLORS[n], label=n)
        if n in designs:
            ax.plot([designs[n]["L"] * 1e6], [GAIN], "o", color=COLORS[n])
    ax.axhline(GAIN, color="gray", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("L (µm)")
    ax.set_ylabel(f"abs(Av0) at JD = {jd * 1e-6 * 1e9:.2f} nA/µm")
    ax.legend(fontsize=8)
    rep.figure(fig, "devices", f"Gain against L at the design's current density for the four devices; dots: gain {GAIN:g}.")

    rep.heading("ngspice check")
    sim = simulate_igs("ex3_05", mos, W_MIN, d["L"], ID, CL, vgs=d["VGS"], f_start=1e-2, f_stop=1e8, options=TIGHT, points_per_decade=40)
    rep.compare([
        ("VGS (mV)", d["VGS"] * 1e3, sim["m1_vgs"] * 1e3),
        ("VDS (V)", mos.vdd / 2, sim["m1_vds"]),
        ("ID (nA)", ID * 1e9, sim["m1_id"] * 1e9),
        ("gm/ID (S/A)", d["gm_id"], sim["m1_gm"] / sim["m1_id"]),
        ("gm (nS)", d["gm"] * 1e9, sim["m1_gm"] * 1e9),
        ("abs(Av0), operating point", d["gain"], sim["m1_gm"] / sim["m1_gds"]),
        ("abs(Av0), AC analysis", d["gain"], sim["av0"]),
        ("fT (kHz)", d["ft"] / 1e3, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e3),
        ("fu (kHz)", d["fu"] / 1e3, sim["fu"] / 1e3),
    ], caption=f"{chosen}, W = {W_MIN * 1e6:g} µm in {mos.fingers(W_MIN)} fingers, L = {eng(d['L'], 'm')}, ID = {eng(ID, 'A')}.")
    # the table's reference device is 40 µm wide in 20 fingers: the edge capacitances per µm differ from those of 5 µm in 2 fingers
    scale = 40e-6 / W_MIN
    ref = simulate_igs("ex3_05_ref", mos, 40e-6, d["L"], ID * scale, CL * scale, vgs=d["VGS"], f_start=1e-2, f_stop=1e8, options=TIGHT, points_per_decade=20)
    ft_small, ft_ref = sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]), ref["m1_gm"] / (2 * np.pi * ref["m1_cgg"])
    rep.text(f"""
        fT is {100 * (ft_small / d['ft'] - 1):+.1f} % from the lookup: the table's capacitances are those of a 40 µm device in 20 fingers, and at this current Cgg is mostly overlap and fringe capacitance, which per µm of width
        depends on the finger count ({mos.fingers(W_MIN)} fingers here). The same stage built as the table's reference device (W = 40 µm in {mos.fingers(40e-6)} fingers, 8 times the current and CL) gives
        fT = {eng(ft_ref, 'Hz')} in ngspice, {100 * (ft_ref / d['ft'] - 1):+.1f} % from the lookup: the difference is the geometry, not the model.
    """)
    # the tolerances matter at this current
    rows_tol = []
    for tag, opts in (("ngspice default options", []), ("abstol = gmin = 1e-18, reltol = 1e-6, itl1 = 1000, gminsteps = 200 (used)", TIGHT)):
        s = simulate_igs(f"ex3_05_{'def' if not opts else 'tight'}", mos, W_MIN, d["L"], ID, CL, vgs=d["VGS"], f_start=1e-2, f_stop=1e8, options=opts, points_per_decade=20)
        rows_tol.append([tag, s["m1_id"] * 1e9, s["m1_gm"] / s["m1_gds"], s["av0"], s["fu"] / 1e3])
    rep.table(["Options", "ID in the device (nA)", "gm/gds, operating point", "abs(Av0), AC", "fu (kHz)"], rows_tol,
              caption="Tolerances for a nanoamp circuit: the default gmin (1e-12 S) in parallel with the junctions and the default abstol change the DC current and the AC gain.")
    rep.text(f"""
        With ngspice's defaults the AC gain is {100 * (rows_tol[0][3] / rows_tol[0][2] - 1):+.1f} % away from the operating-point gm/gds, because gmin = 1e-12 S, of the order of the stage's output
        conductance ({eng(sim['m1_gds'], 'S')}), loads the output; with `.options abstol=1e-18 gmin=1e-18 reltol=1e-6 vntol=1e-9 itl1=1000 gminsteps=200` the two agree to {100 * (sim['av0'] / (sim['m1_gm'] / sim['m1_gds']) - 1):+.2f} %.
        The gate bias comes from the same DC feedback loop as in Example 3.1, started at the lookup's VGS with a `.nodeset`.
    """)
    sims = []
    for i, l in enumerate(np.unique(np.concatenate([[mos.L[0]], np.geomspace(mos.L[0], 3 * d["L"], 4)[1:-1], [d["L"]], [3 * d["L"]]]))):
        dl = design(mos, jd, l)
        s = simulate_igs(f"ex3_05_L{i + 1}", mos, W_MIN, l, ID, CL, vgs=dl["VGS"], f_start=1e-2, f_stop=1e8, options=TIGHT, points_per_decade=20)
        sims.append((l, dl, s))
    rep.table(["L (µm)", "abs(Av0) lookup", "abs(Av0) ngspice", "gm/ID lookup", "gm/ID ngspice", "VGS lookup (mV)", "VGS ngspice (mV)", "fu lookup (kHz)", "fu ngspice (kHz)"],
              [[l * 1e6, dl["gain"], s["av0"], dl["gm_id"], s["m1_gm"] / s["m1_id"], dl["VGS"] * 1e3, s["m1_vgs"] * 1e3, dl["fu"] / 1e3, s["fu"] / 1e3] for l, dl, s in sims],
              caption=f"The same stage at other gate lengths (W = {W_MIN * 1e6:g} µm, ID = {eng(ID, 'A')}).")
    fig, ax = figure()
    ax.loglog(L_axis[chosen] * 1e6, gain_L[chosen], color="black", label="lookup")
    ax.loglog([x[0] * 1e6 for x in sims], [x[2]["av0"] for x in sims], "o", color="tab:red", label="ngspice")
    ax.set_xlabel("L (µm)")
    ax.set_ylabel("abs(Av0)")
    ax.legend()
    rep.figure(fig, "check", f"Gain of the {chosen} stage against L at {eng(ID, 'A')} and W = {W_MIN * 1e6:g} µm: lookup against ngspice.")

    rep.heading("Differences from the book")
    lvp = designs.get("sg13_lv_pmos")
    rep.text(f"""
        The book has an n-channel device at L = 500 nm with a gain of 150 at JD = 0.16 nA/µm; the LV n-channel IHP device does not reach that gain at any length of the tables ({float(np.nanmax(gain_L['sg13_lv_nmos'])):.0f} at {mos_all['sg13_lv_nmos'].L[-1] * 1e6:g} µm).
        The criterion above picks {chosen}, an IGS of the other polarity; the HV devices have the gain too, at {', '.join(f"{designs[n]['L'] * 1e6:.2f} µm ({n})" for n in designs if '_hv_' in n)}, but they are 3.3 V parts and larger. The book's gm/ID = 30.5 S/A (n = 1.27 at 300 K) is {d['gm_id']:.1f} S/A here (n = {1 / (d['gm_id'] * 0.025865):.2f}), so fu is {d['fu'] / 1e3:.2f} kHz against 3.82 kHz. The simulated gain is {100 * (sim['av0'] / d['gain'] - 1):+.1f} % from the lookup, against the
        book's SPICE 145 for a calculation of about 150. The lookups interpolate the tables in L on a logarithmic scale: at gain 150 the L found is {d['L'] * 1e6:.3f} µm.
    """)

    for key, unit in (("L", "m"), ("gm_id", "S/A"), ("ft", "Hz"), ("gm", "S"), ("fu", "Hz"), ("VGS", "V"), ("gain", "")):
        rep.value(key, d[key], unit)
    rep.value("W", W_MIN, "m")
    rep.value("ID", ID, "A")
    rep.value("device", chosen)
    rep.summary(
        f"Weak-inversion IGS, ID = {eng(ID, 'A')}, W ≥ {W_MIN * 1e6:g} µm, gain {GAIN:g}",
        f"{SHORT[chosen]}: W = {W_MIN * 1e6:g} µm, L = {d['L'] * 1e6:.2f} µm, VGS = {sim['m1_vgs'] * 1e3:.0f} mV, |Av0| = {sim['av0']:.0f}, fu = {eng(sim['fu'], 'Hz')} in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
