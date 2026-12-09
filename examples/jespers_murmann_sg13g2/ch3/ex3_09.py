"""Example 3.9: the large-signal characteristic of the CS stage with active load.

Book: build vOUT against vIN of the stage of Table 3.13 (Example 3.8, L2 = 0.5 um) by finding, for
every vOUT, the gate voltage of M1 that makes ID1 equal to the current of the load M2; compare the
slope at VOUT = VDD/2 with the small-signal gain, find the output swing, compare with SPICE.
(65 nm: slope -22.60 = the gain of Table 3.13; saturation edges at VDsat1 = 0.2 V and VDD - VDsat2 = 1.0 V.)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import is_p, size_active_load  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

FU, CL, FO, VDD = 1e9, 1e-12, 10, 1.2
GM_ID2 = 10.0
L2 = 0.5e-6
PAIRS = {
    "n driver / p load, LV": ("sg13_lv_nmos", "sg13_lv_pmos"),
    "p driver / n load, LV": ("sg13_lv_pmos", "sg13_lv_nmos"),
}


def lookup_characteristic(drv, load, d, vout):
    """The book's construction: ID2 of the load at each vOUT, and the gate voltage of M1 with the same current.
    Returns the input voltage (of the stage, from ground) and the |VGS| of the two devices."""
    p = is_p(drv)
    vds1 = (VDD - vout) if p else vout  # |VDS| of the driver
    vds2 = VDD - vds1
    id2 = d["W2"] * load.lookup("ID_W", VGS=d["VGS2"], VDS=vds2, L=d["L2"])
    id1 = d["W1"] * drv.lookup("ID_W", VGS=drv.VGS[None, :], VDS=vds1[:, None], L=d["L1"])
    vgs1 = np.empty(len(vout))
    for m in range(len(vout)):
        row = np.maximum(id1[m], 1e-18)
        vgs1[m] = np.interp(np.log(id2[m]), np.log(row), drv.VGS)
    vin = (VDD - vgs1) if p else vgs1
    vdsat1 = drv.lookup("VDSAT", VGS=vgs1, VDS=vds1, L=d["L1"])
    vdsat2 = load.lookup("VDSAT", VGS=d["VGS2"], VDS=vds2, L=d["L2"])
    return dict(vin=vin, vgs1=vgs1, id2=id2, vds1=vds1, vds2=vds2, vdsat1=vdsat1, vdsat2=vdsat2)


def swing_edges(vout, ch):
    """(lowest, highest) output voltage with both devices saturated, from the lookups along the curve:
    |VDS| - VDsat crosses zero (linear interpolation between the grid points of vOUT)."""
    f1 = ch["vds1"] - ch["vdsat1"]
    f2 = ch["vds2"] - ch["vdsat2"]
    # both differences are monotonic in vOUT: one rises and the other falls (which one depends on the polarity)
    edges = []
    for f in (f1, f2):
        k = np.nonzero(np.diff(np.sign(f)))[0]
        k = k[0]
        edges.append(float(vout[k] + (vout[k + 1] - vout[k]) * f[k] / (f[k] - f[k + 1])))
    return min(edges), max(edges)


def sim_deck(drv, load, d):
    p = is_p(drv)
    rail1, rail2 = ("vdd", "0") if p else ("0", "vdd")
    vg2 = d["VGS2"] if p else VDD - d["VGS2"]
    p1, p2 = f"@{drv.probe('M1')}", f"@{load.probe('M2')}"
    start, stop = (VDD - 0.65, VDD - 0.4) if p else (0.4, 0.65)
    return [
        "* Example 3.9: DC transfer characteristic", *tech.header(drv, load),
        drv.instance("M1", "out", "g", rail1, rail1, W=d["W1"], L=d["L1"]),
        load.instance("M2", "out", "g2", rail2, rail2, W=d["W2"], L=d["L2"]),
        f"VDD vdd 0 {VDD}",
        f"VG2 g2 0 {vg2}",
        f"VIN g 0 {start}",
        ".control",
        "save v(out) " + f"{p1}[vds] {p1}[vdss] {p2}[vds] {p2}[vdss] {p1}[gm] {p1}[gds] {p2}[gds]",
        f"dc VIN {start} {stop} 0.0005",
        "let vds1 = abs(" + f"{p1}[vds])",
        "let vdsat1 = abs(" + f"{p1}[vdss])",
        "let vds2 = abs(" + f"{p2}[vds])",
        "let vdsat2 = abs(" + f"{p2}[vdss])",
        "let gain = abs(" + f"{p1}[gm]) / ({p1}[gds] + {p2}[gds])",
        "write ex3_09_dc.raw v(out) vds1 vdsat1 vds2 vdsat2 gain",
        ".endc",
        ".end",
    ]


def main():
    rep = Report("3.9", "Large-signal characteristic of a CS stage with active load", pages="151-152")
    rep.text(f"""
        Book: the transfer characteristic vOUT(vIN) of the stage of Table 3.13 (Example 3.8 with L2 = {L2 * 1e6:g} µm), built from
        the tables by finding for each vOUT the gate voltage of M1 that makes ID1 equal to the load current ID2; the
        slope at VOUT = VDD/2 is compared with the small-signal gain and the output swing is read from VDsat = 2/(gm/ID).
        In the book's 65 nm process the slope is -22.60 (the gain of Table 3.13), both transistors have VDsat = 200 mV and
        the swing is about ±400 mV around 0.6 V.
    """)

    rep.heading("Device choice")
    devices = {name: (tech.device(a), tech.device(b)) for name, (a, b) in PAIRS.items()}
    vout = np.arange(0.05, 1.15 + 1e-9, 0.01)
    designs, chars, swings = {}, {}, {}
    for name, (drv, load) in devices.items():
        d = size_active_load(drv, load, VDD, FU, CL, FO, GM_ID2, L2)
        designs[name] = d
        chars[name] = lookup_characteristic(drv, load, d, vout)
        swings[name] = swing_edges(vout, chars[name])
    rows = {}
    for name, d in designs.items():
        lo, hi = swings[name]
        ch = chars[name]
        q = int(np.argmin(np.abs(vout - VDD / 2)))
        slope = np.gradient(vout, ch["vin"])[q]
        rows[name] = {"abs(Av0)": d["gain"], "abs(slope), lookups": abs(slope), "VOUT low (V)": lo, "VOUT high (V)": hi,
                      "swing (V)": hi - lo, "VDsat1 (V)": d["vdsat1"], "VDsat2 (V)": d["vdsat2"], "ID (µA)": d["ID"] * 1e6}
    chosen_name = max(designs, key=lambda n: designs[n]["gain"])
    for name in rows:
        rows[name]["verdict"] = "highest gain at the same speed and swing (Example 3.8)" if name == chosen_name else "lower gain at the same speed"
    rep.candidates(rows, chosen_name, caption=f"The two LV polarities of the Example 3.8 stage at L2 = {L2 * 1e6:g} µm, (gm/ID)2 = {GM_ID2:g} S/A, designed for "
                                              f"fT = FO fu; the saturation edges come from the table's VDSAT along each characteristic.")
    drv, load = devices[chosen_name]
    d, ch = designs[chosen_name], chars[chosen_name]
    other = [n for n in designs if n != chosen_name][0]
    rep.text(f"""
        The stage is the one of Example 3.8 ({drv.name} driver, {load.name} load; the p-channel driver has {100 * (1 - designs[other]['gain'] / d['gain']):.0f} % less gain at the same speed). The
        swing is set by the two saturation voltages, which are alike for both polarities at the same gm/ID, so the choice of the
        gain decides, as there. The 3.3 V devices are out for the reason given in Example 3.8. The design (L1 = {eng(d['L1'], 'm')},
        W1 = {eng(d['W1'], 'm')}, W2 = {eng(d['W2'], 'm')}, VSG2 = {d['VGS2']:.3f} V) is recomputed here with the same flow.
    """)

    rep.heading("Design")
    q = int(np.argmin(np.abs(vout - d["vout"])))
    slope = np.gradient(vout, ch["vin"])
    # the operating point: VGS1 at VOUT = VDD/2 from the characteristic against the design's lookup value
    vgs1_q = float(np.interp(d["vout"], vout, ch["vgs1"]))
    lo, hi = swings[chosen_name]
    two_over = 2 / d["gm_id1"], 2 / d["gm_id2"]
    rep.table(
        ["Quantity", "Value"],
        [["VGS1 at VOUT = VDD/2 from the characteristic (V)", vgs1_q],
         ["VGS1 from lookupVGS (V)", d["VGS1"]],
         ["Small-signal gain abs(Av0) of Example 3.8", d["gain"]],
         ["Slope of vOUT(vIN) at VOUT = VDD/2, lookups", abs(float(np.interp(d["vout"], vout, slope)))],
         ["VDsat1, VDsat2 by 2/(gm/ID) (V)", f"{two_over[0]:.3f}, {two_over[1]:.3f}"],
         ["VDsat1, VDsat2 by the tables (V)", f"{d['vdsat1']:.3f}, {d['vdsat2']:.3f}"],
         ["Both saturated: VOUT from (V)", lo],
         ["Both saturated: VOUT to (V)", hi]],
        caption=f"{drv.name} / {load.name}, L1 = {eng(d['L1'], 'm')}, L2 = {eng(d['L2'], 'm')}, W1 = {eng(d['W1'], 'm')}, W2 = {eng(d['W2'], 'm')}.",
    )

    rep.heading("ngspice check")
    s = spice.run("ex3_09", sim_deck(drv, load, d))
    dc = s.raw("ex3_09_dc.raw")
    sweep_name = next(name for name in dc if "sweep" in name)
    order = np.argsort(dc["v(out)"].real)  # vOUT rising
    vin_s, vout_s = dc[sweep_name].real[order], dc["v(out)"].real[order]
    vin_at = lambda v: float(np.interp(v, vout_s, vin_s))
    slope_s = np.gradient(vout_s, vin_s)
    sim_slope = abs(float(np.interp(d["vout"], vout_s, slope_s)))
    vds1, vdsat1, vds2, vdsat2 = (dc[f"v({n})"].real[order] for n in ("vds1", "vdsat1", "vds2", "vdsat2"))
    ok = (vds1 >= vdsat1) & (vds2 >= vdsat2)
    sim_lo, sim_hi = float(vout_s[ok].min()), float(vout_s[ok].max())
    # input-voltage error of the lookup curve against ngspice, at equal vOUT
    vin_lookup_at_sim = np.interp(vout_s, vout, ch["vin"])
    inside = (vout_s >= 0.05) & (vout_s <= 1.15)
    err = np.abs(vin_lookup_at_sim[inside] - vin_s[inside])
    vgs1_sim = vin_at(d["vout"]) if not is_p(drv) else VDD - vin_at(d["vout"])
    rep.compare([
        ("VGS1 at VOUT = VDD/2 (V)", vgs1_q, vgs1_sim),
        ("abs(slope) at VOUT = VDD/2", abs(float(np.interp(d["vout"], vout, slope))), sim_slope),
        ("abs(slope) against the small-signal gain of 3.8", d["gain"], sim_slope),
        ("VOUT, lowest with both saturated (V)", lo, sim_lo),
        ("VOUT, highest with both saturated (V)", hi, sim_hi),
        ("Swing between the edges (V)", hi - lo, sim_hi - sim_lo),
    ], caption=f"DC sweep of the input of the sized stage in ngspice (gate of M2 fixed at {VDD - d['VGS2'] if not is_p(drv) else d['VGS2']:.3f} V). "
               f"The saturation edges of ngspice are those where |VDS| = VDSS of the PSP model.")
    fig, (ax1, ax2) = figure(1, 2, size=(10, 3.9))
    ax1.plot(ch["vin"], vout, color="0.65", linewidth=4.5, label="Lookup tables")
    ax1.plot(vin_s, vout_s, "k", linewidth=0.9, label="ngspice")
    ax1.plot(vin_at(d["vout"]), d["vout"], "o", mfc="none", color="k", label="OP point")
    if not is_p(drv):
        ax1.axhline(VDD - d["vdsat2"], color="gray", linestyle="--", linewidth=0.8)
        ax1.axhline(d["vdsat1"], color="gray", linestyle="--", linewidth=0.8)
        ax1.text(vin_s.min(), VDD - d["vdsat2"] + 0.02, "VDD - VDsat2", fontsize=8)
        ax1.text(vin_s.max(), d["vdsat1"] + 0.02, "VDsat1", fontsize=8, ha="right")
    else:
        ax1.axhline(VDD - d["vdsat1"], color="gray", linestyle="--", linewidth=0.8)
        ax1.axhline(d["vdsat2"], color="gray", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("vIN (V)")
    ax1.set_ylabel("vOUT (V)")
    ax1.legend()
    ax2.plot(vout, np.abs(slope), color="0.65", linewidth=4.5, label="Lookup tables")
    ax2.plot(vout_s, np.abs(slope_s), "k", linewidth=0.9, label="ngspice")
    ax2.axhline(d["gain"], color="gray", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("vOUT (V)")
    ax2.set_ylabel("abs(dvOUT/dvIN)")
    ax2.legend()
    ax2.set_xlim(0, VDD)
    rep.figure(fig, "transfer", f"(a) Transfer characteristic of the actively loaded stage (the book's Figure 3.26), from the tables and from ngspice; "
                                f"the dashed lines mark VDsat1 and VDD - VDsat2. (b) Its slope against vOUT; the dashed line is the small-signal gain {d['gain']:.1f}.")
    rep.text(f"""
        The characteristic from the tables follows ngspice within {1e3 * err.max():.1f} mV of input voltage (largest, rms {1e3 * np.sqrt(np.mean(err ** 2)):.1f} mV) over vOUT from 0.05 to 1.15 V. The slope at
        VOUT = VDD/2 is {abs(float(np.interp(d['vout'], vout, slope))):.2f} from the tables and {sim_slope:.2f} from ngspice, against {d['gain']:.2f} for the small-signal
        expression (the tables' slope is a difference quotient of the characteristic on the 10 mV grid of vOUT). Both transistors stay
        saturated for VOUT from {sim_lo:.2f} to {sim_hi:.2f} V in ngspice ({lo:.2f} to {hi:.2f} V from the tables), a swing of ±{1e3 * (sim_hi - sim_lo) / 2:.0f} mV around
        {(sim_hi + sim_lo) / 2:.2f} V. The book's rule 2/(gm/ID) gives {1e3 * two_over[0]:.0f} mV and {1e3 * two_over[1]:.0f} mV for VDsat; the models' VDsat is {1e3 * d['vdsat1']:.0f} mV and {1e3 * d['vdsat2']:.0f} mV.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        "The stage is that of Example 3.8 for IHP (n-channel driver, p-channel load, L1 and gm/ID from the transit frequency of this process), not the book's 65 nm numbers.",
        "The saturation edges are found along the curve from the table's VDSAT and in ngspice from the PSP model's VDSS; the book marks 2/(gm/ID) as approximate.",
    ])

    for key, val, unit in (("slope_lookup", abs(float(np.interp(d["vout"], vout, slope))), ""), ("slope_ngspice", sim_slope, ""),
                           ("swing_low", sim_lo, "V"), ("swing_high", sim_hi, "V"), ("gain", d["gain"], "")):
        rep.value(key, val, unit)
    rep.summary(
        "Large-signal characteristic of the CS stage with active load",
        f"slope at VOUT = VDD/2: {sim_slope:.1f} in ngspice ({abs(float(np.interp(d['vout'], vout, slope))):.1f} from the tables), both devices saturated "
        f"for VOUT = {sim_lo:.2f} to {sim_hi:.2f} V, characteristic within {1e3 * err.max():.0f} mV of ngspice",
        devices=[drv.name, load.name],
    )
    rep.save()


if __name__ == "__main__":
    main()
