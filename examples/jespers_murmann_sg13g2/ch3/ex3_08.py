"""Example 3.8: a common-source stage with active load (self-loading included).

Book: the IGS of Example 3.3 (fu = 1 GHz, CL = 1 pF, FO = 10) gets a p-channel load, VDD = 1.2 V,
VOUT = VDD/2, (gm/ID)2 = 10 S/A; evaluate L2 = 0.3, 0.5 and 1 um on all other geometries and the
current, compare with Example 3.3 and validate L2 = 0.5 um in SPICE. (65 nm: for L2 = 0.5 um
|Av0| = 22.6, (gm/ID)1 = 13.55, L1 = 170 nm, ID = 537 uA, W1 = 67.2 um, W2 = 176 um, fu = 1013 MHz in SPICE.)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import is_p, lookup_nan, size_active_load, size_igs, stage_deck  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

FU, CL, FO, VDD = 1e9, 1e-12, 10, 1.2
GM_ID2 = 10.0
L2_LIST = [1.0e-6, 0.5e-6, 0.3e-6]
L2_VALIDATE = 0.5e-6
PAIRS = {  # candidate: (driver M1, load M2)
    "n driver / p load, LV": ("sg13_lv_nmos", "sg13_lv_pmos"),
    "p driver / n load, LV": ("sg13_lv_pmos", "sg13_lv_nmos"),
    "n driver / p load, LV RF": ("sg13_lv_rf_nmos", "sg13_lv_rf_pmos"),
    "p driver / n load, LV RF": ("sg13_lv_rf_pmos", "sg13_lv_rf_nmos"),
    "n driver / p load, HV": ("sg13_hv_nmos", "sg13_hv_pmos"),
    "p driver / n load, HV": ("sg13_hv_pmos", "sg13_hv_nmos"),
}


def best_ft(mos):
    """The highest transit frequency the device reaches at its shortest channel and VDS = VDD/2."""
    return float(np.nanmax(mos.lookup("GM_CGG", L=mos.lmin, VDS=VDD / 2))) / (2 * np.pi)


def simulate(drv, load, d, name, raw=None):
    deck = stage_deck(drv, load, d, name, analyses=[
        "print v(out)",
        "ac dec 100 1e3 100e9",
        "meas ac av0 find vm(out) at=1e4",
        "meas ac fu when vm(out)=1",
        *([f"write {raw} v(out)"] if raw else []),
    ])
    return spice.run(name, deck)


def main():
    rep = Report("3.8", "Sizing a CS stage with active load", pages="147-150")
    rep.text(f"""
        Book: the intrinsic gain stage of Example 3.3 (fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}, FO = {FO}, so fT = {eng(FU * FO, 'Hz')})
        gets a saturated load transistor, VDD = {VDD} V, VOUT = VDD/2, (gm/ID)2 = {GM_ID2:g} S/A. For L2 = 0.3, 0.5 and 1 µm
        the sizing sweeps L1, takes (gm/ID)1 from the transit frequency, picks the maximum of
        (3.12) and de-normalizes with self-loading (the drain capacitances of both devices are added to
        CL until the current converges). In the book's 65 nm process, L2 = 0.5 µm gives |Av0| = 22.6,
        (gm/ID)1 = 13.55, L1 = 170 nm, ID = 537 µA, W1 = 67.2 µm, W2 = 176 µm, and fu = 1013 MHz in SPICE.
    """)

    # ---- device choice ------------------------------------------------------------------------
    rep.heading("Device choice")
    devices = {name: (tech.device(a), tech.device(b)) for name, (a, b) in PAIRS.items()}
    designs = {name: size_active_load(drv, load, VDD, FU, CL, FO, GM_ID2, L2_VALIDATE) for name, (drv, load) in devices.items()}
    ref = designs["n driver / p load, LV"]
    rows = {}
    for name, (drv, load) in devices.items():
        d = designs[name]
        if not d["feasible"]:
            rows[name] = {"driver L1 (µm)": float("nan"), "(gm/ID)1 (S/A)": float("nan"), "abs(Av0)": float("nan"),
                          "ID (µA)": float("nan"), "W1 (µm)": float("nan"), "W2 (µm)": float("nan"),
                          "VGS1 (V)": float("nan"), "VGS2 (V)": float("nan"), "swing (V)": float("nan"),
                          "verdict": ("needs a 3.3 V supply, information only; " if drv.family == "hv" else "") + f"fT = {eng(FU * FO, 'Hz')} not reached: the driver's best fT is {eng(best_ft(drv), 'Hz', 3)} at VDD/2"}
            continue
        swing = VDD - d["vdsat1"] - d["vdsat2"]
        verdict = ""
        if "HV" in name:
            verdict = (f"needs a 3.3 V supply, information only (here run at {VDD} V): VGS1 = {d['VGS1']:.2f} V of the {VDD} V supply, "
                       f"ID = {eng(d['ID'], 'A', 3)}, W2 = {eng(d['W2'], 'm', 3)}")
        elif "RF" in name:
            verdict = (f"{100 * (d['gain'] / ref['gain'] - 1):+.0f} % gain, which comes from the RF model's smaller tabulated "
                       f"capacitances (RF layout); the standard device meets the specification")
        elif is_p(drv):
            verdict = f"{100 * (d['gain'] / ref['gain'] - 1):+.0f} % gain: p-channel fT is lower, the driver needs a stronger inversion"
        rows[name] = {"driver L1 (µm)": d["L1"] * 1e6, "(gm/ID)1 (S/A)": d["gm_id1"], "abs(Av0)": d["gain"],
                      "ID (µA)": d["ID"] * 1e6, "W1 (µm)": d["W1"] * 1e6, "W2 (µm)": d["W2"] * 1e6,
                      "VGS1 (V)": d["VGS1"], "VGS2 (V)": d["VGS2"], "swing (V)": swing, "verdict": verdict}
    standard_lv = [n for n in PAIRS if "RF" not in n and "HV" not in n and designs[n]["feasible"]]
    chosen_name = max(standard_lv, key=lambda n: designs[n]["gain"])
    rows[chosen_name]["verdict"] = "highest gain at fT = FO fu in a 1.2 V standard device"
    rep.candidates(rows, chosen_name,
                   caption=f"Pairs of driver and load, each sized by the book's flow for L2 = {L2_VALIDATE * 1e6:g} µm, (gm/ID)2 = {GM_ID2:g} S/A, "
                           f"fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}, FO = {FO}, VDD = {VDD} V, VOUT = VDD/2. "
                           f"Swing: VDD - VDsat1 - VDsat2 from the tables.")
    drv, load = devices[chosen_name]
    n_hv = designs["n driver / p load, HV"]
    rep.text(f"""
        The supply is a specification: {VDD} V means the LV devices. The HV pair is listed to show why it does not fit: its
        driver needs VGS1 = {n_hv['VGS1']:.2f} V and the load {n_hv['VGS2']:.2f} V of the {VDD} V supply, with a drain current of
        {eng(n_hv['ID'], 'A', 3)} and a load {eng(n_hv['W2'], 'm', 3)} wide; with a p-channel HV driver the transit frequency
        FO fu is not reached at all (best {eng(best_ft(devices['p driver / n load, HV'][0]), 'Hz', 3)}). Between the LV polarities, the
        figure of merit is the gain at the required speed (the book maximizes it): the n-channel driver reaches
        fT = {eng(FU * FO, 'Hz')} at a weaker inversion than the p-channel one, which has the lower mobility, so the
        n-driver/p-load stage has {designs[chosen_name]['gain'] / designs['p driver / n load, LV']['gain']:.2f} times the gain, at
        {designs[chosen_name]['ID'] / designs['p driver / n load, LV']['ID']:.2f} times the current. The output swing is the same for both
        ({VDD - designs[chosen_name]['vdsat1'] - designs[chosen_name]['vdsat2']:.2f} V between the saturation edges). The RF variants are listed
        because fu is a tenth of fT; they are not taken, since their gain advantage comes only from smaller
        tabulated capacitances and the standard device meets the specification. Bias: the load's gate sits at
        VDD - VSG2 = {VDD - designs[chosen_name]['VGS2']:.3f} V (a mirror reference or a bias voltage), the driver's gate at {designs[chosen_name]['VGS1']:.3f} V
        sets VOUT; the input common level is {designs[chosen_name]['VGS1']:.3f} V, which the stage before must provide.
    """)

    # ---- design --------------------------------------------------------------------------------
    rep.heading("Design")
    igs = size_igs(drv, VDD, FU, CL, FO)
    by_l2 = {L2: size_active_load(drv, load, VDD, FU, CL, FO, GM_ID2, L2) for L2 in L2_LIST}
    rep.table(
        ["", "IGS (Example 3.3)"] + [f"L2 = {L2 * 1e6:g} µm" for L2 in L2_LIST],
        [
            ["abs(Av0max)", igs["gain"]] + [by_l2[L2]["gain"] for L2 in L2_LIST],
            ["(gm/ID)1 (S/A)", igs["gm_id1"]] + [by_l2[L2]["gm_id1"] for L2 in L2_LIST],
            ["ID (µA)", igs["ID"] * 1e6] + [by_l2[L2]["ID"] * 1e6 for L2 in L2_LIST],
            ["L1 (nm)", igs["L1"] * 1e9] + [by_l2[L2]["L1"] * 1e9 for L2 in L2_LIST],
            ["W1 (µm)", igs["W1"] * 1e6] + [by_l2[L2]["W1"] * 1e6 for L2 in L2_LIST],
            ["W2 (µm)", "-"] + [by_l2[L2]["W2"] * 1e6 for L2 in L2_LIST],
            ["Cself (pF)", "-"] + [by_l2[L2]["cself"] * 1e12 for L2 in L2_LIST],
        ],
        caption=f"{drv.name} with {load.name} load: IGS and p-channel load stages designed for maximum LF gain at fu = {eng(FU, 'Hz')}, "
                f"CL = {eng(CL, 'F')}, FO = {FO} (the book's Table 3.11). The IGS ignores self-loading, as in Example 3.3.",
    )
    gm_id2_list = [9.0, 10.0, 11.0]
    by_g2 = {g: size_active_load(drv, load, VDD, FU, CL, FO, g, L2_VALIDATE) for g in gm_id2_list}
    rep.table(
        ["(gm/ID)2 (S/A)", "abs(Av0max)", "(gm/ID)1 (S/A)", "L1 (nm)", "W1 (µm)", "W2 (µm)", "ID (µA)"],
        [[g, by_g2[g]["gain"], by_g2[g]["gm_id1"], by_g2[g]["L1"] * 1e9, by_g2[g]["W1"] * 1e6, by_g2[g]["W2"] * 1e6, by_g2[g]["ID"] * 1e6]
         for g in gm_id2_list],
        caption=f"Small changes of (gm/ID)2 at L2 = {L2_VALIDATE * 1e6:g} µm (the book's Table 3.12).",
    )

    # Figure 3.24: (gds/ID)2 of the load against its gm/ID
    fig, ax = figure()
    gm_grid = np.linspace(3, 28, 120)
    for L in (0.2e-6, 0.3e-6, 0.5e-6, 0.7e-6, 1.0e-6):
        ax.plot(gm_grid, lookup_nan(load, "GDS_ID", GM_ID=gm_grid, L=L, VDS=VDD / 2), label=f"L = {L * 1e9:.0f} nm")
    ax.axvline(GM_ID2, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("(gm/ID)2 (S/A)")
    ax.set_ylabel("(gds/ID)2 (S/A)")
    ax.legend()
    rep.figure(fig, "gds_id_load", f"(gds/ID)2 of the {load.name} load against its gm/ID for several channel lengths "
                                   f"(VDS = {VDD / 2:g} V, VSB = 0 V; the book's Figure 3.24). The dashed line marks (gm/ID)2 = {GM_ID2:g} S/A.")

    # Figure 3.25: geometries, current and gain against L2
    L2_sweep = np.concatenate(([drv.lmin], np.arange(0.2e-6, 1.0e-6 + 1e-12, 0.1e-6)))
    sweep = [size_active_load(drv, load, VDD, FU, CL, FO, GM_ID2, L2) for L2 in L2_sweep]
    fig, (ax1, ax2) = figure(1, 2, size=(9.5, 3.6))
    ax1.plot(L2_sweep * 1e6, [s["W2"] * 1e6 for s in sweep], label="W2 (µm)")
    ax1.plot(L2_sweep * 1e6, [s["L1"] * 1e9 for s in sweep], label="L1 (nm)")
    ax1.plot(L2_sweep * 1e6, [s["W1"] * 1e6 for s in sweep], label="W1 (µm)")
    ax1.set_xlabel("L2 (µm)")
    ax1.set_ylabel("Geometry")
    ax1.legend()
    ax2.plot(L2_sweep * 1e6, [s["ID"] * 1e6 for s in sweep], label="ID (µA)")
    ax2.plot(L2_sweep * 1e6, [10 * s["gain"] for s in sweep], label="10 x abs(Av0max)")
    ax2.set_xlabel("L2 (µm)")
    ax2.legend()
    rep.figure(fig, "geometry_vs_l2", "The sized stage as the load length L2 varies: (a) driver and load lengths and widths, "
                                      "(b) bias current and the largest gain reached; cf. the book's Figure 3.25.")
    # the gain against L1 for the three loads (the maximum the flow picks)
    fig, ax = figure()
    for L2 in L2_LIST:
        s = by_l2[L2]
        ax.plot(s["sweep"]["L1"] * 1e6, s["sweep"]["gain"], label=f"L2 = {L2 * 1e6:g} µm")
        ax.plot(s["L1"] * 1e6, s["gain"], "o", color="k")
    ax.plot(igs["sweep"]["L1"] * 1e6, igs["sweep"]["gain"], "--", color="gray", label="IGS")
    ax.set_xlabel("L1 (µm)")
    ax.set_ylabel("abs(Av0) at fT = 10 GHz")
    ax.legend()
    rep.figure(fig, "gain_vs_l1", "The gain (3.12) against the driver's length when (gm/ID)1 is set by fT = FO fu; the circles mark the maxima.")

    # ---- ngspice ---------------------------------------------------------------------------------
    rep.heading("ngspice check")
    sims = {}
    for L2 in L2_LIST:
        tag = f"ex3_08_l2_{L2 * 1e6:.1f}".replace(".", "p")
        sims[L2] = simulate(drv, load, by_l2[L2], tag, raw="ex3_08_ac.raw" if L2 == L2_VALIDATE else None)
    d, s = by_l2[L2_VALIDATE], sims[L2_VALIDATE]
    rows = [
        ("(gm/ID)1 (S/A)", d["gm_id1"], s["m1_gm"] / s["m1_id"]),
        ("(gm/ID)2 (S/A)", d["gm_id2"], s["m2_gm"] / s["m2_id"]),
        ("ID (µA)", d["ID"] * 1e6, s["m1_id"] * 1e6),
        ("abs(Av0), operating point", d["gain"], s["m1_gm"] / (s["m1_gds"] + s["m2_gds"])),
        ("abs(Av0), AC analysis", d["gain"], s["av0"]),
        ("VGS1 (V)", d["VGS1"], s["m1_vgs"]),
        ("VGS2 (V)", d["VGS2"], s["m2_vgs"]),
        ("VOUT (V)", d["vout"], s["v(out)"]),
        ("fu (MHz)", FU / 1e6, s["fu"] / 1e6),
        ("Cself (pF)", d["cself"] * 1e12, (s["m1_cdd"] + s["m2_cdd"]) * 1e12),
    ]
    rep.compare(rows, caption=f"{drv.name} (L1 = {eng(d['L1'], 'm')}, W1 = {eng(d['W1'], 'm')}) with {load.name} (L2 = {eng(d['L2'], 'm')}, W2 = {eng(d['W2'], 'm')}). "
               f"The design values of L and W are the inputs of the simulation.")
    rep.table(
        ["L2 (µm)", "abs(Av0) design", "abs(Av0) ngspice", "fu design (MHz)", "fu ngspice (MHz)", "ID design (µA)", "ID ngspice (µA)"],
        [[L2 * 1e6, by_l2[L2]["gain"], sims[L2]["av0"], FU / 1e6, sims[L2]["fu"] / 1e6, by_l2[L2]["ID"] * 1e6, sims[L2]["m1_id"] * 1e6]
         for L2 in L2_LIST],
        caption="The same simulation for the three load lengths.",
    )
    ac = s.raw("ex3_08_ac.raw")
    fig, ax = figure()
    ax.loglog(ac["frequency"].real, np.abs(ac["v(out)"]))
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.axvline(FU, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("abs(Av)")
    rep.figure(fig, "response", f"Frequency response of the sized stage (L2 = {L2_VALIDATE * 1e6:g} µm) in ngspice; the dashed line marks {eng(FU, 'Hz')}.")
    rep.text(f"""
        Every quantity of the operating point and the AC analysis lies within {max(abs(100 * (b / a - 1)) for _, a, b in rows):.1f} % of the lookup
        value. Self-loading is in the sizing, so fu comes out {100 * (s['fu'] / FU - 1):+.1f} % from the target (book: +1.3 %). The sizing ran at
        VDS = VDD/2 for both devices, and the simulated output sits there because a DC loop sets it.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"The driver's length is limited to the shortest channel of the LV device, {eng(drv.lmin, 'm')} (book: 60 nm); the load lengths L2 = 0.3, 0.5 and 1 µm are kept, "
        f"the device offers them. The L1 sweep runs from {eng(drv.lmin, 'm')} to 0.8 µm in 5 nm steps.",
        f"With the transit frequency of this process the maximum-gain driver is {d['L1'] * 1e9:.0f} nm long at (gm/ID)1 = {d['gm_id1']:.1f} S/A "
        f"(book: 170 nm, 13.55 S/A), and the gain of the stage is {d['gain']:.1f} (book: 22.6): IHP's n-channel transistor reaches fT = 10 GHz only in a stronger inversion.",
        f"The IGS reference loses {100 * (1 - d['gain'] / igs['gain']):.0f} % of its gain to the load at L2 = 0.5 µm "
        f"({100 * (1 - by_l2[L2_LIST[0]]['gain'] / igs['gain']):.0f} % at {L2_LIST[0] * 1e6:g} µm, {100 * (1 - by_l2[L2_LIST[-1]]['gain'] / igs['gain']):.0f} % at {L2_LIST[-1] * 1e6:g} µm); the book finds more than 40 %.",
    ])

    for key, unit in (("ID", "A"), ("W1", "m"), ("W2", "m"), ("L1", "m"), ("L2", "m"), ("gm_id1", "S/A"), ("gm_id2", "S/A"), ("gain", ""),
                      ("VGS1", "V"), ("VGS2", "V"), ("cself", "F")):
        rep.value(key, d[key], unit)
    rep.value("driver", drv.name)
    rep.value("load", load.name)
    rep.value("fu_ngspice", s["fu"], "Hz")
    rep.summary(
        f"CS stage with active load, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}, FO = {FO}",
        f"M1 {d['W1'] * 1e6:.1f} µm / {d['L1'] * 1e9:.0f} nm, M2 {d['W2'] * 1e6:.1f} µm / {d['L2'] * 1e9:.0f} nm, ID = {eng(d['ID'], 'A')}, "
        f"|Av0| = {s['av0']:.1f}, fu = {eng(s['fu'], 'Hz')} in ngspice",
        devices=[drv.name, load.name],
    )
    rep.save()


if __name__ == "__main__":
    main()
