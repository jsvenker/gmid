"""Example 3.2: sizing the intrinsic gain stage at constant gm/ID.

Book: an IGS with CL = 1 pF and gm/ID = 15 S/A; find combinations of L, W and ID that give fu = 100 MHz and the
low-frequency gain and fan-out of each; VDS = 0.6 V, VSB = 0. (65 nm: ID = 41.89 µA for every L, fT from 0.4 to 26.5 GHz,
fan-out of at least 10 up to Lmax = 0.60 µm, where |Av0| is about 100.)
"""

import numpy as np

from _igs_tradeoff import COLORS, FAN_OUT_MIN, SHORT, crossing, devices, fine_lengths, gain_ft, simulate_igs, size_igs
from bookkit import Report, eng, figure, tech

FU = 100e6
CL = 1e-12
GM_ID = 15.0
LMAX_STUDY = 3e-6  # the studies' gate lengths run to 3 µm (the fan-out limit is far below)


def study(mos, gm):
    """The design at every gate length: the book's `JD = lookup(...); W = ID./JD; fT = ...; FO = fT/fu`."""
    L = fine_lengths(mos, LMAX_STUDY)
    d = size_igs(mos, np.full(len(L), GM_ID), L, gm)
    d["L"] = L
    d["FO"] = d["ft"] / FU
    # Lmax: the longest gate length with fan-out >= 10 (fT falls with L), found on the interpolated curve
    d["Lmax"] = float(crossing(L, d["FO"][:, None], FAN_OUT_MIN)[0]) if d["FO"][0] >= FAN_OUT_MIN else np.nan
    return d


def main():
    gm = 2 * np.pi * FU * CL
    ID = gm / GM_ID
    rep = Report("3.2", "Sizing at constant gm/ID", pages="117-120")
    rep.text(f"""
        Book: an intrinsic gain stage with CL = {eng(CL, 'F')} and gm/ID = {GM_ID:g} S/A; find the combinations of L, W and ID that give
        fu = {eng(FU, 'Hz')}, with their low-frequency gain and fan-out FO = fT/fu, for VDS = half the supply and VSB = 0. gm = 2π·fu·CL = {eng(gm, 'S')} and
        ID = gm/{GM_ID:g} = {eng(ID, 'A')} whatever L is. The fan-out must stay at {FAN_OUT_MIN} or above (Section 3.1.1), which sets Lmax. In the book's
        65 nm process fT falls from 26.5 GHz at 60 nm to 0.4 GHz at 1 µm, Lmax = 0.60 µm and the largest gain is about 100.
    """)

    mos_all = devices()
    studies = {name: study(mos, gm) for name, mos in mos_all.items()}

    rep.heading("Device choice")
    feasible = [n for n, s in studies.items() if np.isfinite(s["Lmax"])]
    designs = {}
    for name, s in studies.items():
        mos = mos_all[name]
        if name in feasible:
            designs[name] = size_igs(mos, GM_ID, s["Lmax"], gm)
    lv_designs = {n: d_ for n, d_ in designs.items() if mos_all[n].family == "lv"}  # the book's 1.2 V supply: only LV devices can be chosen
    chosen = max(lv_designs, key=lambda n: lv_designs[n]["gain"])
    rows = {}
    for name, s in studies.items():
        d = designs.get(name)
        best_fo = float(np.nanmax(s["FO"]))
        rows[name] = {
            "VDS (V)": mos_all[name].vdd / 2,
            "fT at shortest L (GHz)": float(s["ft"][0]) / 1e9,
            "Lmax (µm)": s["Lmax"] * 1e6 if d else float("nan"),
            "W (µm)": d["W"] * 1e6 if d else float("nan"),
            "VGS (V)": d["VGS"] if d else float("nan"),
            "abs(Av0) at Lmax": d["gain"] if d else float("nan"),
            "fT at Lmax (GHz)": d["ft"] / 1e9 if d else float("nan"),
            "verdict": ("needs a 3.3 V supply, information only" if mos_all[name].family == "hv" else f"gain {d['gain']:.0f} below {designs[chosen]['gain']:.0f}" if name != chosen else "") if d else (
                "needs a 3.3 V supply, information only; " if mos_all[name].family == "hv" else "") + f"FO < {FAN_OUT_MIN} at every L (best {best_fo:.1f})",
        }
    hv_designs = {n: d_ for n, d_ in designs.items() if mos_all[n].family == "hv"}
    rep.candidates(rows, chosen, caption=f"Each device at gm/ID = {GM_ID:g} S/A, ID = {eng(ID, 'A')}, fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')} and the longest L with fan-out {FAN_OUT_MIN}; VDS = half the supply.")
    mos, d = mos_all[chosen], designs[chosen]
    other_lv = [n for n in lv_designs if n != chosen]
    rep.text(f"""
        The current is the same in every device (gm and gm/ID are given), and the gain grows with L while fT falls, so the best design of each device is
        its Lmax. The book's stage runs from 1.2 V, so only the LV devices can be chosen. The criterion is the largest gain at fan-out {FAN_OUT_MIN}: {SHORT[chosen]} ({chosen}) reaches
        |Av0| = {d['gain']:.1f} at L = {eng(d['L'], 'm')}, against {', '.join(f"{lv_designs[n]['gain']:.1f} for {n}" for n in other_lv)}.
        At a given L the p-channel devices have the larger gm/gds (the dashed curves of Figure 3.7), so for the same fan-out
        they win by more than their lower fT costs. The HV devices are listed for information: they need a 3.3 V supply (VDS = {mos_all['sg13_hv_nmos'].vdd / 2:g} V, half of it) and could not
        work in this 1.2 V stage. {'The HV n-channel device would reach ' + f"|Av0| = {hv_designs['sg13_hv_nmos']['gain']:.1f} at L = {eng(hv_designs['sg13_hv_nmos']['L'], 'm')}" + ' at that supply; ' if 'sg13_hv_nmos' in hv_designs else ''}{'the HV p-channel device reaches fT = ' + f"{studies['sg13_hv_pmos']['ft'][0] / 1e9:.2f} GHz at its shortest L and could not meet the fan-out at any length." if 'sg13_hv_pmos' not in designs else ''}
    """)

    rep.heading("Design")
    rep.table(["gm (mS)", "ID (µA)", "JD (A/m)", "W (µm)", "Fingers", "VGS (V)", "abs(Av0)", "fT (GHz)", "FO", "VA (V)"],
              [[gm * 1e3, ID * 1e6, d["jd"], d["W"] * 1e6, mos.fingers(d["W"]), d["VGS"], d["gain"], d["ft"] / 1e9, d["ft"] / FU, d["VA"]]],
              caption=f"{chosen}, L = Lmax = {eng(d['L'], 'm')} (found on the interpolated fan-out curve), VDS = {d['VDS']:g} V, gm/ID = {GM_ID:g} S/A.")
    s = studies[chosen]

    # Figure 3.7: fT and Aintr against gm/ID for four equally spaced lengths, the four devices
    gm_axis = np.arange(1.5, 30.0, 0.25)
    fig, axes = figure(2, 2, size=(10.5, 7))
    for ax, (name, m) in zip(axes.flat, mos_all.items()):
        ls = np.linspace(m.L[0], 3 * m.L[0], 4)
        gain, ft = gain_ft(m, gm_axis, ls)
        twin = ax.twinx()
        for j, l in enumerate(ls):
            ax.plot(gm_axis, ft[:, j] / 1e9, color="black", linewidth=1.2)
            twin.plot(gm_axis, gain[:, j], "--", color="black", linewidth=1.0)
            k = int(np.nanargmin(np.abs(gm_axis - 6)))
            ax.annotate(f"{l * 1e9:.0f} nm", (gm_axis[k], ft[k, j] / 1e9), fontsize=7)
        ax.set_title(f"{name}: L = {ls[0] * 1e6:.2f} to {ls[-1] * 1e6:.2f} µm", fontsize=9)
        ax.set_xlabel("gm/ID (S/A)")
        ax.set_ylabel("fT (GHz), solid")
        twin.set_ylabel("Aintr = gm/gds, dashed")
        twin.spines["right"].set_visible(True)
        ax.set_xlim(0, 30)
    rep.figure(fig, "fig3_7", "fT (solid) and Aintr (dashed) against gm/ID for four equally spaced gate lengths from Lmin to 3·Lmin, VDS = half the supply: the book's Figure 3.7 for the four devices.")

    # Figure 3.8: the chosen device
    ls = np.unique(np.round(np.geomspace(mos.L[0], 1e-6, 6) / 1e-8) * 1e-8)
    gain, ft = gain_ft(mos, gm_axis, ls)
    fig, (a, b) = figure(1, 2, size=(11, 4))
    for j, l in enumerate(ls):
        a.semilogy(gm_axis, gain[:, j], "--", color="black", linewidth=1.0)
        a.semilogy(gm_axis, ft[:, j] / 1e9, color="black", linewidth=1.2)
    a.axvline(GM_ID, color="black", linewidth=2.5)
    a.semilogy([GM_ID] * len(ls), mos.lookup("GM_GDS", GM_ID=GM_ID, L=ls), "s", mfc="none", color="black")
    a.semilogy([GM_ID] * len(ls), mos.lookup("GM_CGG", GM_ID=GM_ID, L=ls) / 2 / np.pi / 1e9, "o", mfc="none", color="black")
    a.annotate(f"L = {ls[-1] * 1e6:g} µm", (GM_ID + 1.5, gain[int(np.argmin(abs(gm_axis - GM_ID))), -1] * 1.25), fontsize=8)
    a.annotate(f"L = {ls[0] * 1e6:g} µm", (GM_ID + 1.5, gain[int(np.argmin(abs(gm_axis - GM_ID))), 0] * 1.25), fontsize=8)
    a.set_ylim(1e-1, 1e3)
    a.set_xlim(0, 30)
    a.set_xlabel("gm/ID (S/A)")
    a.set_ylabel("abs(Av0) (dashed), fT (GHz, solid)")
    a.set_title(f"(a) {chosen}", fontsize=9)
    L_all = s["L"]
    b.semilogy(L_all * 1e6, s["gain"], "--", color="black", label="abs(Av0)")
    b.semilogy(L_all * 1e6, s["ft"] / 1e9, color="black", label="fT (GHz)")
    b.semilogy(ls * 1e6, mos.lookup("GM_GDS", GM_ID=GM_ID, L=ls), "s", mfc="none", color="black")
    b.semilogy(ls * 1e6, mos.lookup("GM_CGG", GM_ID=GM_ID, L=ls) / 2 / np.pi / 1e9, "o", mfc="none", color="black")
    b.set_ylim(1e-1, 1e3)
    b.set_xlabel("L (µm)")
    b.set_title(f"(b) gm/ID = {GM_ID:g} S/A", fontsize=9)
    b.legend()
    rep.figure(fig, "fig3_8", "(a) Low-frequency gain and fT against gm/ID for several gate lengths; the bold line marks gm/ID = 15 S/A. (b) The gain and fT where that line "
               "cuts the curves of (a), against L: the book's Figure 3.8 for the chosen device.")

    # Figure 3.9: gain, width, fan-out up to Lmax
    keep = L_all <= s["Lmax"] * (1 + 1e-9)
    Lk = np.append(L_all[keep], s["Lmax"])
    dk = size_igs(mos, np.full(len(Lk), GM_ID), Lk, gm)
    fig, ax = figure()
    ax.plot(Lk * 1e6, dk["gain"], "--", color="black")
    ax.plot(Lk * 1e6, dk["W"] * 1e6, color="black")
    ax.plot(Lk * 1e6, dk["ft"] / FU, "-.", color="black")
    ax.annotate("abs(Av0)", (Lk[-1] * 1e6 * 0.62, dk["gain"][-1] * 0.82), fontsize=8)
    ax.annotate("W (µm)", (Lk[-1] * 1e6 * 0.8, dk["W"][-1] * 1e6 * 0.72), fontsize=8)
    ax.annotate("FO", (Lk[0] * 1e6 * 1.1, dk["ft"][0] / FU * 0.85), fontsize=8)
    ax.set_xlabel("L (µm)")
    ax.set_ylim(0, None)
    ax.set_title(f"{chosen}", fontsize=9)
    rep.figure(fig, "fig3_9", f"Low-frequency gain, device width and fan-out against gate length up to Lmax = {s['Lmax'] * 1e6:.2f} µm (fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}, gm/ID = {GM_ID:g} S/A): the book's Figure 3.9.")

    # the four devices against each other
    fig, ax = figure()
    for name, st in studies.items():
        ok = st["FO"] >= FAN_OUT_MIN
        ax.semilogx(st["L"] * 1e6, st["gain"], color=COLORS[name], linestyle=":", linewidth=1.0)
        ax.semilogx(st["L"][ok] * 1e6, st["gain"][ok], color=COLORS[name], label=name)
        if name in designs:
            ax.plot([st["Lmax"] * 1e6], [designs[name]["gain"]], "o", color=COLORS[name])
    ax.set_xlabel("L (µm)")
    ax.set_ylabel("abs(Av0) at gm/ID = 15 S/A")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    rep.figure(fig, "devices", "Gain at gm/ID = 15 S/A against L for the four devices; solid where the fan-out is 10 or more, dotted beyond; dots mark each Lmax.")

    rep.heading("ngspice check")
    lengths = np.unique(np.concatenate([[mos.L[0]], np.geomspace(mos.L[0], s["Lmax"], 5)[1:-1], [s["Lmax"]]]))
    sims = []
    for i, l in enumerate(lengths):
        dl = size_igs(mos, GM_ID, l, gm)
        sim = simulate_igs(f"ex3_02_L{i + 1}", mos, dl["W"], l, dl["ID"], CL, vgs=dl["VGS"])
        sims.append((l, dl, sim))
    l, dl, sim = sims[-1]
    rep.compare([
        ("VGS (V)", d["VGS"], sim["m1_vgs"]),
        ("VDS (V)", d["VDS"], sim["m1_vds"]),
        ("ID (µA)", ID * 1e6, sim["m1_id"] * 1e6),
        ("gm/ID (S/A)", GM_ID, sim["m1_gm"] / sim["m1_id"]),
        ("gm (mS)", gm * 1e3, sim["m1_gm"] * 1e3),
        ("abs(Av0), operating point", d["gain"], sim["m1_gm"] / sim["m1_gds"]),
        ("abs(Av0), AC analysis", d["gain"], sim["av0"]),
        ("fT (GHz)", d["ft"] / 1e9, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e9),
        ("fu (MHz)", FU / 1e6, sim["fu"] / 1e6),
    ], caption=f"The Lmax design of {chosen}: W = {d['W'] * 1e6:.2f} µm in {mos.fingers(d['W'])} fingers, L = {eng(d['L'], 'm')}.")
    rep.table(["L (µm)", "W (µm)", "abs(Av0) lookup", "abs(Av0) ngspice", "fT lookup (GHz)", "fu ngspice (MHz)", "fu error (%)", "Cdd/CL (lookup)"],
              [[l * 1e6, dl["W"] * 1e6, dl["gain"], sim["av0"], dl["ft"] / 1e9, sim["fu"] / 1e6, 100 * (sim["fu"] / FU - 1), dl["W"] * dl["cdd_w"] / CL] for l, dl, sim in sims],
              caption="The design at several gate lengths, simulated.")
    fig, (a, b) = figure(1, 2, size=(10.5, 3.8))
    a.semilogx(L_all * 1e6, s["gain"], color="black", label="lookup")
    a.semilogx([x[0] * 1e6 for x in sims], [x[2]["av0"] for x in sims], "o", color="tab:red", label="ngspice")
    a.set_xlabel("L (µm)")
    a.set_ylabel("abs(Av0)")
    a.legend()
    b.semilogx([x[0] * 1e6 for x in sims], [x[2]["fu"] / 1e6 for x in sims], "o-", color="tab:red", label="ngspice")
    b.axhline(FU / 1e6, color="gray", linewidth=0.8)
    b.set_xlabel("L (µm)")
    b.set_ylabel("fu (MHz)")
    b.legend()
    rep.figure(fig, "check", f"Gain and unity-gain frequency of the {chosen} stage in ngspice against the lookup design at several lengths (the gray line is the specified fu).")
    cdd_ratio_max = max(x[1]["W"] * x[1]["cdd_w"] / CL for x in sims)
    rep.text(f"""
        The operating points land on the lookup values. The unity-gain frequency is {100 * (1 - sim['fu'] / FU):.1f} % below the specification at Lmax
        (and between {100 * (1 - max(x[2]['fu'] for x in sims) / FU):.1f} and {100 * (1 - min(x[2]['fu'] for x in sims) / FU):.1f} % over the lengths): the sizing took CL alone as the load and the transistor adds its own drain
        capacitance, up to {100 * cdd_ratio_max:.1f} % of CL by the tables; Example 3.7 sizes with it.
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The book's 65 nm device has gm/ID = 15 at fT = 26.5 GHz, 0.6 µm for FO = 10 and a gain of 100 there. The IHP devices reach fT = {studies['sg13_lv_nmos']['ft'][0] / 1e9:.1f} GHz (LV n-channel) at gm/ID = 15
        and the shortest L, which is {mos_all['sg13_lv_nmos'].L[0] * 1e6:.2f} µm here, and the fan-out of 10 is reached at {studies['sg13_lv_nmos']['Lmax'] * 1e6:.2f} µm (LV n),
        {studies['sg13_lv_pmos']['Lmax'] * 1e6:.2f} µm (LV p) and {studies['sg13_hv_nmos']['Lmax'] * 1e6:.2f} µm (HV n, at 3.3 V only). The n-channel LV gain is only {designs['sg13_lv_nmos']['gain']:.0f} there
        (the book's n-channel has about 100); the p-channel devices have more. The book's L values are replaced by the tables' (0.13 µm for LV, 0.45 µm for HV n);
        the fine L grid is interpolated (log scale) between the tables' lengths.
    """)

    rep.value("device", chosen)
    for key, unit in (("ID", "A"), ("W", "m"), ("L", "m"), ("VGS", "V"), ("gain", ""), ("ft", "Hz")):
        rep.value(key, d[key], unit)
    rep.summary(
        f"IGS at gm/ID = {GM_ID:g} S/A, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}",
        f"L = {d['L'] * 1e6:.2f} µm, W = {d['W'] * 1e6:.1f} µm, ID = {eng(ID, 'A')}, |Av0| = {sim['av0']:.0f}, fu = {eng(sim['fu'], 'Hz')} in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
