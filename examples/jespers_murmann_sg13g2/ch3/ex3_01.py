"""Example 3.1: a basic sizing example (intrinsic gain stage, given L and gm/ID).

Book: size an intrinsic gain stage for fu = 1 GHz into CL = 1 pF at gm/ID = 15 S/A and the
shortest channel, VDS = VDD/2, VSB = 0; find the low-frequency gain and the Early voltage;
check in SPICE. (65 nm, L = 60 nm: ID = 419 uA, W = 41.72 um, |Av0| = 10.25, fT = 26.5 GHz.)
"""

import numpy as np

from bookkit import Report, eng, figure, spice, tech

FU = 1e9
CL = 1e-12
GM_ID = 15.0
FAN_OUT_MIN = 10  # below it the quasi-static model of the stage no longer holds at fu (Section 3.1.1)


def size(mos, L):
    """The stage in one device: everything follows from gm = 2 pi fu CL and the lookups."""
    gm = 2 * np.pi * FU * CL
    ID = gm / GM_ID
    at = dict(GM_ID=GM_ID, L=L, VDS=mos.vdd / 2, VSB=0.0)
    W = ID / mos.lookup("ID_W", **at)
    gain = mos.lookup("GM_GDS", **at)
    fT = mos.lookup("GM_CGG", **at) / (2 * np.pi)
    return dict(gm=gm, ID=ID, W=W, L=L, VDS=mos.vdd / 2, VGS=mos.lookup_vgs(**at), gain=gain, fT=fT,
                fan_out=fT / FU, VA=ID / (gm / gain), ng=mos.fingers(W))


def simulate(mos, d):
    """The book's Figure 3.5: an ideal current source as load, and a loop that sets the gate so
    that VDS is the wanted one at DC and that is open at every frequency of the analysis."""
    deck = [
        "* Example 3.1: intrinsic gain stage",
        *tech.header(mos),
        mos.instance("M1", "out", "g", "0", "0", W=d["W"], L=d["L"]),
        f"ID vdd out DC {d['ID']}",
        f"VDD vdd 0 {mos.vdd}",
        f"CL out 0 {CL}",
        f"VREF ref 0 {d['VDS']}",
        "EFB fb 0 out ref 1000",
        "RFB fb gdc 1G",
        "CFB gdc 0 1",
        "VIN g gdc DC 0 AC 1",
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        "ac dec 100 1e3 100e9",
        "meas ac av0 find vm(out) at=1e4",
        "meas ac fu when vm(out)=1",
        "write ex3_01_ac.raw v(out)",
        ".endc",
        ".end",
    ]
    return spice.run("ex3_01", deck)


def main():
    rep = Report("3.1", "A basic sizing example", pages="112-116")
    rep.text(f"""
        Book: an intrinsic gain stage (one transistor, an ideal current source as its load, a
        capacitor CL) is sized for fu = {eng(FU, 'Hz')} into CL = {eng(CL, 'F')} at
        gm/ID = {GM_ID:g} S/A and the shortest channel, with VDS = VDD/2 and VSB = 0. In the book's
        65 nm process: ID = 419 µA, W = 41.72 µm, |Av0| = 10.25, fT = 26.5 GHz.
    """)

    rep.heading("Device choice")
    designs = {name: size(tech.device(name), tech.device(name).lmin) for name in tech.STANDARD}
    fast_enough = [name for name, d in designs.items() if d["fan_out"] >= FAN_OUT_MIN]
    chosen = max(fast_enough, key=lambda name: designs[name]["gain"])
    rep.candidates(
        {name: {"L (µm)": d["L"] * 1e6, "VDS (V)": d["VDS"], "W (µm)": d["W"] * 1e6, "VGS (V)": d["VGS"],
                "abs(Av0)": d["gain"], "fT (GHz)": d["fT"] / 1e9, "FO = fT/fu": d["fan_out"],
                "verdict": "" if name in fast_enough else f"FO < {FAN_OUT_MIN}"}
         for name, d in designs.items()},
        chosen,
        caption=f"Each device at its shortest channel, gm/ID = {GM_ID:g} S/A, ID = {eng(designs['sg13_lv_nmos']['ID'], 'A')}, VDS = half its supply.",
    )
    mos, d = tech.device(chosen), designs[chosen]
    rep.text(f"""
        The current is the same in every device, gm/ID being given; what differs is the width, the
        gain and how far the transit frequency lies above fu. The stage's model needs a fan-out
        fT/fu of at least {FAN_OUT_MIN} (Section 3.1.1): {', '.join(fast_enough)} {'reaches' if len(fast_enough) == 1 else 'reach'}
        it, and the one with the highest gain among them is the device. The 3.3 V devices have
        more gain at this inversion level, but their transit frequency is below
        {eng(max(designs[n]['fT'] for n in designs if '_hv_' in n), 'Hz', 2)}.
    """)

    rep.heading("Design")
    rep.table(
        ["gm (mS)", "ID (µA)", "JD (A/m)", "W (µm)", "Fingers", "VGS (V)", "abs(Av0)", "fT (GHz)", "VA (V)"],
        [[d["gm"] * 1e3, d["ID"] * 1e6, d["ID"] / d["W"], d["W"] * 1e6, d["ng"], d["VGS"], d["gain"], d["fT"] / 1e9, d["VA"]]],
        caption=f"{chosen}, L = {eng(d['L'], 'm')}, VDS = {d['VDS']:g} V.",
    )

    rep.heading("ngspice check")
    sim = simulate(mos, d)
    rep.compare([
        ("VGS (V)", d["VGS"], sim["m1_vgs"]),
        ("VDS (V)", d["VDS"], sim["m1_vds"]),
        ("ID (µA)", d["ID"] * 1e6, sim["m1_id"] * 1e6),
        ("gm (mS)", d["gm"] * 1e3, sim["m1_gm"] * 1e3),
        ("gm/ID (S/A)", GM_ID, sim["m1_gm"] / sim["m1_id"]),
        ("abs(Av0), operating point", d["gain"], sim["m1_gm"] / sim["m1_gds"]),
        ("abs(Av0), AC analysis", d["gain"], sim["av0"]),
        ("fu (GHz)", FU / 1e9, sim["fu"] / 1e9),
        ("fT (GHz)", d["fT"] / 1e9, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e9),
    ], caption=f"W = {d['W'] * 1e6:.2f} µm in {d['ng']} fingers, L = {eng(d['L'], 'm')}.")
    ac = sim.raw("ex3_01_ac.raw")
    fig, ax = figure()
    ax.semilogx(ac["frequency"].real, 20 * np.log10(np.abs(ac["v(out)"])))
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(FU, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("abs(Av) (dB)")
    rep.figure(fig, "response", "Magnitude response of the sized stage in ngspice; the dashed line marks 1 GHz.")
    cdd = d["W"] * mos.lookup("CDD_W", GM_ID=GM_ID, L=d["L"])
    rep.text(f"""
        The operating point lands on the lookup values. The unity-gain frequency is
        {100 * (1 - sim['fu'] / FU):.1f} % low, as in the book (3 % there): the sizing took CL alone
        as the load, and the transistor adds its own drain capacitance, Cdd = {eng(cdd, 'F')} by
        the tables, {100 * cdd / CL:.1f} % of CL. Example 3.7 sizes with it.
    """)

    for key, unit in (("ID", "A"), ("W", "m"), ("L", "m"), ("VGS", "V"), ("gain", ""), ("fT", "Hz"), ("VA", "V")):
        rep.value(key, d[key], unit)
    rep.value("device", chosen)
    rep.value("fu_ngspice", sim["fu"], "Hz")
    rep.summary(
        f"Intrinsic gain stage, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}",
        f"W = {d['W'] * 1e6:.1f} µm in {d['ng']} fingers, L = {d['L'] * 1e6:.2f} µm, ID = {eng(d['ID'], 'A')}, "
        f"|Av0| = {d['gain']:.1f}, fu = {eng(sim['fu'], 'Hz')} in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
