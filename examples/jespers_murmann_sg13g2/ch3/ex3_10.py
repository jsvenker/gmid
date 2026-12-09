"""Example 3.10: a CS stage with resistive load (VDS, L and the load resistor for maximum gain).

Book: CL = 1 pF, fu = 1 GHz, VDD = 1.2 V, FO = 10. Find the VDS and L that maximize the LF gain
(3.13) at fT = 10 GHz, compute the load resistor, size with self-loading and validate in SPICE.
(65 nm: |Av0| = 8.49 at L = 0.11 um, VDS = 0.4 V, gm/ID = 18.04; ID = 368.4 uA, W = 87.92 um,
R = 2.172 kOhm; SPICE 8.493, fu = 1000 MHz.)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import is_p, lookup_nan  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

FU, CL, FO, VDD = 1e9, 1e-12, 10, 1.2
FT = FU * FO
UDS = np.round(np.arange(0.10, 0.90 + 1e-9, 0.05), 3)  # the book: 0.2 to 0.6 in 0.1 steps
CANDIDATES = ["sg13_lv_nmos", "sg13_lv_pmos", "sg13_lv_rf_nmos", "sg13_lv_rf_pmos", "sg13_hv_nmos", "sg13_hv_pmos"]


def size_resistive(mos, uds=UDS, ll=None, iterations=10):
    """The book's flow: gm/ID and gds/ID at fT = FO fu over a grid of (L, VDS), the gain (3.13) with the drop of
    the load VDD - VDS = ID R, its maximum, and the de-normalization with the drain capacitance."""
    if ll is None:
        ll = np.round(np.arange(mos.lmin, 0.6e-6 + 1e-12, 0.01e-6), 9)
    gm_id = lookup_nan(mos, "GM_ID", GM_CGG=2 * np.pi * FT, L=ll[:, None], VDS=uds[None, :])
    gds_id = lookup_nan(mos, "GDS_ID", GM_ID=gm_id, L=ll[:, None], VDS=uds[None, :])
    gain = gm_id / (gds_id + 1 / (VDD - uds[None, :]))
    out = dict(L=ll, UDS=uds, gm_id=gm_id, gds_id=gds_id, gain=gain, feasible=bool(np.isfinite(gain).any()))
    if not out["feasible"]:
        return out
    i, j = np.unravel_index(np.nanargmax(gain), gain.shape)
    L, vds, g = float(ll[i]), float(uds[j]), float(gm_id[i, j])
    jd = float(mos.lookup("ID_W", GM_ID=g, VDS=vds, L=L))
    cdd_w = float(mos.lookup("CDD_W", GM_ID=g, VDS=vds, L=L))
    cdd = 0.0
    history = []
    for _ in range(iterations):
        gm = 2 * np.pi * FU * (CL + cdd)
        ID = gm / g
        W = ID / jd
        cdd = W * cdd_w
        history.append(ID)
    out.update(
        Lopt=L, VDS=vds, gm_id1=g, gain_max=float(gain[i, j]), gm=gm, ID=ID, W=W, cdd=cdd, R=(VDD - vds) / ID, history=history,
        VGS=float(mos.lookup_vgs(GM_ID=g, VDS=vds, L=L)), vdsat=float(mos.lookup("VDSAT", GM_ID=g, VDS=vds, L=L)),
        fT=float(mos.lookup("GM_CGG", GM_ID=g, VDS=vds, L=L)) / (2 * np.pi),
    )
    return out


def simulate(mos, d, name):
    p = is_p(mos)
    rail = "vdd" if p else "0"
    vout = VDD - d["VDS"] if p else d["VDS"]
    vg = VDD - d["VGS"] if p else d["VGS"]
    deck = [
        f"* {name}", *tech.header(mos),
        mos.instance("M1", "out", "g", rail, rail, W=d["W"], L=d["Lopt"]),
        f"VDD vdd 0 {VDD}",
        f"R1 {'out 0' if p else 'vdd out'} {d['R']}",
        f"CL out 0 {CL}",
        f"VREF ref 0 {vout}",
        "EFB fb 0 out ref 1000",
        "RFB fb gdc 1G",
        "CFB gdc 0 1",
        "VIN g gdc DC 0 AC 1",
        f".nodeset v(out)={vout} v(g)={vg} v(gdc)={vg} v(fb)={vg}",
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        "print v(out)",
        "ac dec 100 1e3 100e9",
        "meas ac av0 find vm(out) at=1e4",
        "meas ac fu when vm(out)=1",
        "write ex3_10_ac.raw v(out)",
        ".endc",
        ".end",
    ]
    return spice.run(name, deck)


def main():
    rep = Report("3.10", "Sizing a CS stage with resistive load", pages="153-156")
    rep.text(f"""
        Book: a CS stage with a load resistor (Figure 3.23(b)), CL = {eng(CL, 'F')}, fu = {eng(FU, 'Hz')}, VDD = {VDD} V, FO = {FO}
        (fT = {eng(FT, 'Hz')}). The LF gain (3.13), -(gm/ID) / (gds/ID + 1/(ID R)) with ID R = VDD - VDS, is evaluated over L and VDS where
        gm/ID follows from fT, its maximum is taken, and the stage is sized with self-loading and simulated. In the book's 65 nm process:
        |Av0| = 8.49 at L = 0.11 µm, VDS = 0.4 V, gm/ID = 18.04, ID = 368.4 µA, W = 87.92 µm, R = 2.172 kΩ; SPICE |Av0| = 8.493, fu = 1000 MHz.
    """)

    rep.heading("Device choice")
    mos_all = {name: tech.device(name) for name in CANDIDATES}
    designs = {name: size_resistive(m) for name, m in mos_all.items()}
    rows = {}
    for name, d in designs.items():
        m = mos_all[name]
        if not d["feasible"]:
            best = float(np.nanmax(m.lookup("GM_CGG", L=m.lmin, VDS=VDD / 2))) / (2 * np.pi)
            rows[name] = {"L (µm)": float("nan"), "VDS (V)": float("nan"), "gm/ID (S/A)": float("nan"), "abs(Av0)": float("nan"), "ID (µA)": float("nan"),
                          "W (µm)": float("nan"), "R (kΩ)": float("nan"), "VGS (V)": float("nan"), "VDS - VDsat (V)": float("nan"),
                          "verdict": ("needs a 3.3 V supply, information only; " if m.family == "hv" else "") + f"fT = {eng(FT, 'Hz')} not reached (best {eng(best, 'Hz', 3)})"}
            continue
        rows[name] = {"L (µm)": d["Lopt"] * 1e6, "VDS (V)": d["VDS"], "gm/ID (S/A)": d["gm_id1"], "abs(Av0)": d["gain_max"], "ID (µA)": d["ID"] * 1e6,
                      "W (µm)": d["W"] * 1e6, "R (kΩ)": d["R"] * 1e-3, "VGS (V)": d["VGS"], "VDS - VDsat (V)": d["VDS"] - d["vdsat"], "verdict": ""}
    standard_lv = [n for n in CANDIDATES if "RF" not in n.upper() and "_hv_" not in n and designs[n]["feasible"]]
    chosen_name = max(standard_lv, key=lambda n: designs[n]["gain_max"])
    ref = designs[chosen_name]
    for name, d in designs.items():
        if not d["feasible"]:
            continue
        gain_ratio = f"{100 * (d['gain_max'] / ref['gain_max'] - 1):+.0f} % gain"
        if name == chosen_name:
            rows[name]["verdict"] = "highest gain at fT = FO fu among the standard 1.2 V devices"
        elif "_hv_" in name:
            rows[name]["verdict"] = f"needs a 3.3 V supply, information only (here run at {VDD} V): {gain_ratio}, ID = {eng(d['ID'], 'A', 3)}, VGS = {d['VGS']:.2f} V, W = {eng(d['W'], 'm', 3)}"
        elif "_rf_" in name:
            rows[name]["verdict"] = f"{gain_ratio} from the RF model's smaller tabulated capacitances (RF layout); the standard device meets the specification"
        else:
            rows[name]["verdict"] = f"{gain_ratio}: fT = FO fu needs {d['gm_id1']:.1f} S/A against {ref['gm_id1']:.1f} S/A"
    rep.candidates(rows, chosen_name, caption=f"Each device sized by the book's flow (maximum gain (3.13) over L and VDS at fT = {eng(FT, 'Hz')}), "
                                               f"fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}, VDD = {VDD} V. VDS from {UDS[0]:g} to {UDS[-1]:g} V in {UDS[1] - UDS[0]:g} V steps, L from the shortest to 0.6 µm in 10 nm steps.")
    mos, d = mos_all[chosen_name], designs[chosen_name]
    p_lv = designs["sg13_lv_pmos"]
    rep.text(f"""
        The figure of merit is the gain at the required speed. A p-channel driver, with its load resistor to ground, reaches
        fT = {eng(FT, 'Hz')} only at a stronger inversion ({p_lv['gm_id1']:.1f} S/A against {d['gm_id1']:.1f} S/A) and has
        {100 * (1 - p_lv['gain_max'] / d['gain_max']):.0f} % less gain. The HV devices are specified for 3.3 V; at {VDD} V the n-channel one needs
        {eng(designs['sg13_hv_nmos']['ID'], 'A', 3)} and VGS = {designs['sg13_hv_nmos']['VGS']:.2f} V for {designs['sg13_hv_nmos']['gain_max']:.1f} of gain, the p-channel one does not reach the transit
        frequency. The RF variants gain only through their smaller tabulated capacitances. Consequences of the choice: the n-channel driver
        with the resistor to VDD puts the output at VDS = {d['VDS']:.2f} V, {d['VDS'] - d['vdsat']:.2f} V above its saturation edge
        (VDsat = {d['vdsat'] * 1e3:.0f} mV), which is the swing available downward; upward the output can rise to the supply while the gain falls
        (Figure 3.10-2). The input common-mode level of the stage is VGS = {d['VGS']:.3f} V.
    """)

    rep.heading("Design")
    fig, ax = figure()
    for i in range(0, len(d["L"]), 5):
        if not np.isfinite(d["gain"][i]).any():
            continue
        ax.plot(d["UDS"], d["gain"][i], label=f"L = {d['L'][i] * 1e6:.2f} µm")
    ax.plot(d["VDS"], d["gain_max"], "o", color="k", label="maximum")
    ax.set_xlabel("VDS (V)")
    ax.set_ylabel("abs(Av0) at fT = 10 GHz")
    ax.set_ylim(top=1.3 * float(np.nanmax(d["gain"])))
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    rep.figure(fig, "gain_map", f"LF gain (3.13) of the {mos.name} stage against VDS for several lengths, gm/ID following from fT = {eng(FT, 'Hz')}; the circle is the maximum.")
    rep.table(
        ["L (nm)", "VDS (V)", "gm/ID (S/A)", "gds/ID (S/A)", "abs(Av0max)", "gm (mS)", "ID (µA)", "W (µm)", "Cdd (fF)", "R (kΩ)", "VGS (V)"],
        [[d["Lopt"] * 1e9, d["VDS"], d["gm_id1"], float(mos.lookup('GDS_ID', GM_ID=d['gm_id1'], VDS=d['VDS'], L=d['Lopt'])), d["gain_max"], d["gm"] * 1e3,
          d["ID"] * 1e6, d["W"] * 1e6, d["cdd"] * 1e15, d["R"] * 1e-3, d["VGS"]]],
        caption=f"{mos.name}. The maximum of the gain over the grid, de-normalized with self-loading (current after {len(d['history'])} iterations; the first estimate was "
                f"{eng(d['history'][0], 'A', 4)}).",
    )

    # Figure 3.27: gain against VDS for two inversion levels and four lengths
    vds = np.arange(0.05, 1.15 + 1e-9, 0.01)
    lengths = [mos.lmin, 0.2e-6, 0.5e-6, 1.0e-6]
    fig, axes = figure(1, 2, size=(9.5, 3.8), sharey=True)
    top = 0.0
    for ax, g in zip(axes, (5.0, 20.0)):
        for n, L in enumerate(lengths):
            gds_id = lookup_nan(mos, "GDS_ID", GM_ID=g, L=L, VDS=vds)
            gain = g / (gds_id + 1 / (VDD - vds))
            ax.plot(vds, gain, "k", linewidth=1.0, label="(3.13)" if n == 0 else None)
            k = int(np.nanargmax(gain))
            ax.plot(vds[k], gain[k], "o", mfc="none", color="k")
            top = max(top, float(gain[k]))
        ax.plot(vds, g * (VDD - vds), "k--", label="(3.14)")
        ax.axvline(VDD / 2, color="k", linestyle=":", linewidth=0.8)
        ax.set_title(f"gm/ID = {g:g} S/A", fontsize=9)
        ax.set_xlabel("VDS1 (V)")
    for ax in axes:
        ax.set_ylim(0, 1.15 * top)
    axes[0].set_ylabel("abs(Av0)")
    axes[0].legend(loc="upper right")
    rep.figure(fig, "gain_vs_vds", f"LF gain of the resistively loaded stage ({mos.name}) against VDS1: (a) gm/ID = 5 S/A, (b) gm/ID = 20 S/A, "
                                   f"VDD = {VDD} V, L1 = {', '.join(f'{L * 1e6:.2f}' for L in lengths)} µm (bottom up); solid: (3.13), dashed: (3.14), circles: the maxima "
                                   f"(the book's Figure 3.27).")

    rep.heading("ngspice check")
    s = simulate(mos, d, "ex3_10")
    rep.compare([
        ("gm/ID (S/A)", d["gm_id1"], s["m1_gm"] / s["m1_id"]),
        ("ID (µA)", d["ID"] * 1e6, s["m1_id"] * 1e6),
        ("VDS (V)", d["VDS"], s["m1_vds"]),
        ("VGS (V)", d["VGS"], s["m1_vgs"]),
        ("abs(Av0), AC analysis", d["gain_max"], s["av0"]),
        ("abs(Av0), operating point (3.13)", d["gain_max"], s["m1_gm"] / (s["m1_gds"] + 1 / d["R"])),
        ("fu (MHz)", FU / 1e6, s["fu"] / 1e6),
        ("Cdd (fF)", d["cdd"] * 1e15, s["m1_cdd"] * 1e15),
        ("fT (GHz)", d["fT"] / 1e9, s["m1_gm"] / (2 * np.pi * s["m1_cgg"]) / 1e9),
    ], caption=f"{mos.name}, W = {eng(d['W'], 'm')} in {mos.fingers(d['W'])} fingers, L = {eng(d['Lopt'], 'm')}, R = {eng(d['R'], 'Ω')}.")
    ac = s.raw("ex3_10_ac.raw")
    fig, ax = figure()
    ax.loglog(ac["frequency"].real, np.abs(ac["v(out)"]))
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.axvline(FU, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("abs(Av)")
    rep.figure(fig, "response", f"Frequency response of the sized stage in ngspice; the dashed line marks {eng(FU, 'Hz')}.")
    diffs = [abs(100 * (b / a - 1)) for _, a, b in [
        (0, d["gm_id1"], s["m1_gm"] / s["m1_id"]), (0, d["ID"], s["m1_id"]), (0, d["gain_max"], s["av0"]), (0, FU, s["fu"])]]
    rep.text(f"""
        gm/ID, ID and the gain agree within {max(diffs[:3]):.1f} %. The sizing includes Cdd, so fu is {100 * (s['fu'] / FU - 1):+.1f} % from {eng(FU, 'Hz')}
        (the book simulates 1000 MHz): the gain here is only {s['av0']:.1f}, and the frequency at which the response of a single pole falls to
        1 is fu sqrt(1 - 1/Av0²) = {1e-6 * FU * np.sqrt(1 - 1 / s['av0'] ** 2):.0f} MHz, not the gm/(2π C) the sizing equates to fu.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"The shortest L of the LV device is {eng(mos.lmin, 'm')} (book 60 nm); L is swept to 0.6 µm. The grid of VDS is wider than the book's 0.2 to 0.6 V "
        f"(0.1 to 0.9 V in 50 mV steps) so that the maximum is an interior point of the grid.",
        f"The maximum of the gain is at L = {d['Lopt'] * 1e9:.0f} nm, VDS = {d['VDS']:.2f} V, gm/ID = {d['gm_id1']:.1f} S/A (book: 110 nm, 0.4 V, 18.04) with |Av0| = {d['gain_max']:.2f} "
        f"(book 8.49); in IHP's technology fT = 10 GHz needs a stronger inversion.",
    ])
    for key, unit in (("ID", "A"), ("W", "m"), ("Lopt", "m"), ("VDS", "V"), ("gm_id1", "S/A"), ("gain_max", ""), ("VGS", "V"), ("R", "Ohm"), ("cdd", "F")):
        rep.value(key, d[key], unit)
    rep.value("device", mos.name)
    rep.value("fu_ngspice", s["fu"], "Hz")
    rep.summary(
        f"Resistively loaded CS stage, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}, FO = {FO}",
        f"W = {d['W'] * 1e6:.1f} µm, L = {d['Lopt'] * 1e9:.0f} nm, VDS = {d['VDS']:.2f} V, R = {eng(d['R'], 'Ω')}, ID = {eng(d['ID'], 'A')}, "
        f"|Av0| = {s['av0']:.2f}, fu = {eng(s['fu'], 'Hz')} in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
