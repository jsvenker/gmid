"""Example 3.11: a differential pair with ideal current-source loads.

Book: size the amplifier of Figure 3.31 for fu = 1 GHz into CL = 1 pF at gm/ID = 15 S/A and L = 60 nm, with
the input common mode VIC = 0.7 V and the output common mode VOC = 1 V forced by a CMFB block; plot the
large-signal characteristic from the differential input to the differential drain current, verify in
SPICE. (65 nm: ID = 419 uA, W = 41.06 um, VGS = 0.475 V, VSB = VS = 225.4 mV, VDS = 0.5254 V, gm/ID = 15.06 in
SPICE, |Av| = 10.33, fu = 0.976 GHz; the EKV characteristic is within 0.3 % of SPICE for |vid| < 0.2 V,
the source voltage within 8 mV.)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import ekv_diffpair, is_p, xtract2  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

FU, CL, GM_ID = 1e9, 1e-12, 15.0
VIC, VOC, VDD = 0.7, 1.0, 1.2
FAN_OUT_MIN = 10
TAIL_MIN = 0.1  # V the tail current source needs: VDsat = 2/(gm/ID) of a source at gm/ID = 20 S/A
CANDIDATES = ["sg13_lv_nmos", "sg13_lv_pmos", "sg13_lv_rf_nmos", "sg13_lv_rf_pmos", "sg13_hv_nmos", "sg13_hv_pmos"]
GM = 2 * np.pi * FU * CL


def bias_pair(mos, L):
    """Operating point of one half of the pair for gm/ID = GM_ID at VIC and VOC. An n-channel device has its bulk at ground, so its
    source node VS = VSB (the book's lookupVGS with VDB and VGB); a p-channel device sits in a well tied to its own source
    (VSB = 0) with its tail current source to VDD: its source is VIC + VSG."""
    if not is_p(mos):
        vgs = float(mos.lookup_vgs(GM_ID=GM_ID, VDB=VOC, VGB=VIC, L=L))
        vsb = VIC - vgs
        vs, vds = vsb, VOC - vsb
        tail = vs
    else:
        vsg = 0.5
        for _ in range(8):
            vs = VIC + vsg
            vds = max(vs - VOC, 0.02)
            vsg = float(mos.lookup_vgs(GM_ID=GM_ID, VDS=vds, VSB=0.0, L=L))
        vgs, vsb = vsg, 0.0
        vs = VIC + vsg
        vds = vs - VOC
        tail = VDD - vs
    out = dict(L=L, VGS=vgs, VSB=vsb, VS=vs, VDS=vds, tail=tail)
    if vds <= 0 or not np.isfinite(vgs) or not (0 <= vsb <= mos.VSB[-1]) or vds > mos.VDS[-1]:
        out["feasible"] = False
        return out
    ID = GM / GM_ID
    kw = dict(GM_ID=GM_ID, VSB=vsb, VDS=vds, L=L)
    jd = float(mos.lookup("ID_W", **kw))
    out.update(
        feasible=True, ID=ID, jd=jd, W=ID / jd, gain=float(mos.lookup("GM_GDS", **kw)), fT=float(mos.lookup("GM_CGG", **kw)) / (2 * np.pi),
        vdsat=float(mos.lookup("VDSAT", **kw)), cdd_w=float(mos.lookup("CDD_W", **kw)),
    )
    out["fan_out"] = out["fT"] / FU
    out["margin"] = vds - out["vdsat"]
    return out


def build_deck(mos, d, name, kind):
    """kind "ac": Figure 3.31 with a CMFB made of an ideal controlled current (the sum of the two load currents follows
    the output common mode); kind "dc": the drains held at VOC by voltage sources, to read the drain currents."""
    I0 = 2 * d["ID"]
    lines = [
        f"* {name}", *tech.header(mos),
        mos.instance("M1", "d1", "g1", "s", "0", W=d["W"], L=d["L"]),
        mos.instance("M2", "d2", "g2", "s", "0", W=d["W"], L=d["L"]),
        f"ITAIL s 0 {I0}",
        f"VDD vdd 0 {VDD}",
        f"VIC ic 0 {VIC}",
    ]
    if kind == "ac":
        lines += [
            "V1 g1 ic DC 0 AC 0.5",
            "V2 g2 ic DC 0 AC -0.5",
            f"BL1 vdd d1 I = {d['ID']} - 0.1 * ((v(d1) + v(d2)) / 2 - {VOC})",
            f"BL2 vdd d2 I = {d['ID']} - 0.1 * ((v(d1) + v(d2)) / 2 - {VOC})",
            f"CL1 d1 0 {CL}", f"CL2 d2 0 {CL}",
            "EOD od 0 d1 d2 1",
            f".nodeset v(d1)={VOC} v(d2)={VOC} v(s)={d['VS']}",
        ]
    else:
        lines += [
            "VP vp 0 0",
            "E1 g1 ic vp 0 0.5",
            "E2 g2 ic vp 0 -0.5",
            f"VD1 d1 0 {VOC}", f"VD2 d2 0 {VOC}",
            f".nodeset v(s)={d['VS']}",
        ]
    return lines


def simulate_ac(mos, d):
    deck = build_deck(mos, d, "ex3_11 differential pair, CMFB by controlled sources", "ac") + [
        ".control", "op",
        *spice.operating_point("M1", mos), *spice.operating_point("M2", mos),
        "print v(s) v(d1) v(d2)",
        "ac dec 100 1e3 100e9",
        "meas ac av0 find vm(od) at=1e4",
        "meas ac fu when vm(od)=1",
        "write ex3_11_ac.raw v(od)",
        ".endc", ".end",
    ]
    return spice.run("ex3_11", deck)


def simulate_dc(mos, d):
    deck = build_deck(mos, d, "ex3_11 large-signal characteristic", "dc") + [
        ".control",
        "dc VP -0.3 0.3 0.005",
        "let id1 = -i(VD1)",
        "let id2 = -i(VD2)",
        "write ex3_11_dc.raw id1 id2 v(s)",
        ".endc", ".end",
    ]
    return spice.run("ex3_11_dc", deck)


def main():
    rep = Report("3.11", "Sizing a differential pair with ideal current source loads", pages="161-164")
    rep.text(f"""
        Book: the differential amplifier of Figure 3.31 (M1 and M2 with an ideal tail current I0 and ideal current-source loads I0/2, whose
        sum is controlled by a CMFB block) for fu = {eng(FU, 'Hz')} into CL = {eng(CL, 'F')} per output at gm/ID = {GM_ID:g} S/A and the shortest
        channel, with VIC = {VIC} V and VOC = {VOC:g} V. The tail node is not at ground, so VGS comes from lookupVGS with VDB and VGB and the
        current density from a lookup at the VSB and VDS that result. Then the large-signal characteristic iod/I0 against vid is compared with
        the basic EKV model of Section 3.3 (equations (3.16) and (3.18)) and with SPICE. In the book's 65 nm process: ID = 419 µA, W = 41.06 µm,
        VGS = 0.475 V, VS = 225.4 mV, VDS = 0.5254 V, |Av| = 10.33, fu = 0.976 GHz; the EKV curve is within 0.3 % of SPICE for |vid| < 0.2 V, the source voltage within 8 mV.
    """)

    rep.heading("Device choice")
    mos_all = {name: tech.device(name) for name in CANDIDATES}
    designs = {name: bias_pair(m, m.lmin) for name, m in mos_all.items()}
    rows = {}
    for name, d in designs.items():
        row = {"L (µm)": d["L"] * 1e6, "VGS (V)": d["VGS"], "VS (V)": d["VS"], "tail headroom (V)": d["tail"], "VDS (V)": d["VDS"],
               "VDS - VDsat (V)": d.get("margin", float("nan")), "W (µm)": d.get("W", float("nan")) * 1e6, "abs(Av)": d.get("gain", float("nan")),
               "fT (GHz)": d.get("fT", float("nan")) / 1e9, "FO = fT/fu": d.get("fan_out", float("nan"))}
        reasons = []
        if not d["feasible"]:
            reasons.append("VDS or VSB out of range")
        else:
            if d["tail"] < TAIL_MIN:
                reasons.append(f"tail source has {d['tail'] * 1e3:.0f} mV < {TAIL_MIN * 1e3:.0f} mV")
            if d["margin"] < 0:
                reasons.append("M1 not saturated")
            if d["fan_out"] < FAN_OUT_MIN:
                reasons.append(f"FO < {FAN_OUT_MIN}")
        d["ok"] = not reasons
        row["verdict"] = "; ".join(reasons)
        rows[name] = row
    feasible_std = [n for n in CANDIDATES if designs[n]["ok"] and "_rf_" not in n and tech.DEVICES[n][0] == "lv"]  # 1.2 V supply: LV devices only
    chosen_name = max(feasible_std, key=lambda n: designs[n]["gain"])
    ref = designs[chosen_name]
    for name in CANDIDATES:
        if designs[name]["ok"] and name == chosen_name:
            rows[name]["verdict"] = "highest gain at the given speed among the devices that fit the bias"
        elif designs[name]["ok"] and "_rf_" in name:
            rows[name]["verdict"] = f"fits, {100 * (designs[name]['gain'] / ref['gain'] - 1):+.1f} % gain: the RF model gives no advantage here; standard layout"
    for n in rows:  # the book's supply is 1.2 V: an HV device is information only
        if tech.DEVICES[n][0] == "hv":
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    rep.candidates(rows, chosen_name,
                   caption=f"The pair in each device at its shortest channel, gm/ID = {GM_ID:g} S/A, ID = {eng(GM / GM_ID, 'A', 4)}, VIC = {VIC} V, VOC = {VOC:g} V, VDD = {VDD} V. "
                           f"An n-channel pair has its bulk at ground (VS = VSB); a p-channel pair has its well on its own source and the tail source to VDD. "
                           f"The tail source needs at least {TAIL_MIN * 1e3:.0f} mV.")
    mos, d = mos_all[chosen_name], designs[chosen_name]
    pl = designs["sg13_lv_pmos"]
    rep.text(f"""
        The input common level of {VIC} V is a specification. With it the n-channel pair puts the tail node at {d['VS'] * 1e3:.0f} mV, leaving the tail current
        source {d['tail'] * 1e3:.0f} mV; the p-channel pair would put it at {pl['VS']:.2f} V, {pl['tail'] * 1e3:.0f} mV below the {VDD} V supply, so no tail source fits (and its transit
        frequency at this inversion is lower: FO = {pl.get('fan_out', float('nan')):.1f}). The HV devices need a 3.3 V supply and would fail anyway on the tail headroom and the transit frequency
        (FO = {designs['sg13_hv_nmos']['fan_out']:.1f} and {designs['sg13_hv_pmos']['fan_out']:.1f} against the {FAN_OUT_MIN} the stage model needs). The RF n-channel device fits and has the same gain, so the standard device,
        whose layout is the one one would draw for a 1 GHz stage, is kept. All fitting candidates have the same current (gm/ID is given); the
        n-channel device wins with a gain of {d['gain']:.1f}. Biasing: gates at VIC, tail node at VS = {d['VS']:.3f} V, drains at VOC = {VOC:g} V
        (VDS = {d['VDS']:.3f} V, {d['margin'] * 1e3:.0f} mV above VDsat): the pair stays saturated for output voltages down to {d['VS'] + d['vdsat']:.2f} V; the upward swing is
        limited by the current sources.
    """)

    rep.heading("Design")
    nfing = mos.fingers(d["W"])
    rep.table(
        ["gm (mS)", "ID (µA)", "I0 (µA)", "VGS (V)", "VSB = VS (mV)", "VDS (V)", "JD (µA/µm)", "W (µm)", "Fingers", "abs(Av)", "fT (GHz)"],
        [[GM * 1e3, d["ID"] * 1e6, 2 * d["ID"] * 1e6, d["VGS"], d["VSB"] * 1e3, d["VDS"], d["jd"], d["W"] * 1e6, nfing, d["gain"], d["fT"] / 1e9]],
        caption=f"{mos.name}, L = {eng(d['L'], 'm')}. Step by step: gm = 2π fu CL, ID = gm/(gm/ID), VGS = lookupVGS(GM_ID, VDB = {VOC:g} V, VGB = {VIC} V), "
                f"VSB = VGB - VGS, JD = lookup(ID_W, GM_ID, VSB, VDS = VDB - VSB), W = ID/JD.",
    )
    # the book's 3.1 value at the same L and VSB = 0, VDS = VDD/2 for comparison
    jd0 = float(mos.lookup("ID_W", GM_ID=GM_ID, L=d["L"], VDS=VDD / 2, VSB=0.0))
    vgs0 = float(mos.lookup_vgs(GM_ID=GM_ID, L=d["L"], VDS=VDD / 2))
    rep.text(f"""
        Against an IGS with a grounded source and VDS = VDD/2 (Example 3.1) the width is {100 * (d['W'] / (d['ID'] / jd0) - 1):+.1f} %
        ({eng(d['ID'] / jd0, 'm', 4)} there), because VGS is larger ({d['VGS']:.3f} V against {vgs0:.3f} V) from the body effect of VSB = {d['VSB'] * 1e3:.0f} mV and VDS is
        {'smaller' if d['VDS'] < VDD / 2 else 'larger'} ({d['VDS']:.3f} V against {VDD / 2:g} V), which matters through DIBL (book: 41.06 against 41.72 µm).
    """)

    rep.heading("ngspice check")
    s = simulate_ac(mos, d)
    rep.compare([
        ("VGS (V)", d["VGS"], s["m1_vgs"]),
        ("VS = VSB (mV)", d["VSB"] * 1e3, s["v(s)"] * 1e3),
        ("VOC (V)", VOC, (s["v(d1)"] + s["v(d2)"]) / 2),
        ("VDS (V)", d["VDS"], s["m1_vds"]),
        ("ID (µA)", d["ID"] * 1e6, s["m1_id"] * 1e6),
        ("gm (mS)", GM * 1e3, s["m1_gm"] * 1e3),
        ("gm/ID (S/A)", GM_ID, s["m1_gm"] / s["m1_id"]),
        ("abs(Av), operating point", d["gain"], s["m1_gm"] / s["m1_gds"]),
        ("abs(Av), AC analysis", d["gain"], s["av0"]),
        ("fu (GHz)", FU / 1e9, s["fu"] / 1e9),
        ("fT (GHz)", d["fT"] / 1e9, s["m1_gm"] / (2 * np.pi * s["m1_cgg"]) / 1e9),
    ], caption=f"W = {eng(d['W'], 'm')} in {nfing} fingers per transistor, L = {eng(d['L'], 'm')}, I0 = {eng(2 * d['ID'], 'A')}; the CMFB is an ideal current source "
               f"I(d1) = I(d2) = ID - 0.1 S (vOC - {VOC:g} V), so the output common mode is exactly {VOC:g} V.")
    ac = s.raw("ex3_11_ac.raw")
    fig, ax = figure()
    ax.loglog(ac["frequency"].real, np.abs(ac["v(od)"]))
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.plot(s["fu"], 1, "o", mfc="none", color="k")
    ax.annotate(f"{s['av0']:.2f}", (1e4, s["av0"]), textcoords="offset points", xytext=(40, 4))
    ax.annotate(f"{s['fu'] / 1e9:.3f} GHz", (s["fu"], 1), textcoords="offset points", xytext=(6, 10))
    ax.set_xlim(1e4, 1e10)
    ax.set_ylim(0.1, 2 * s["av0"])
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("abs(Av)")
    rep.figure(fig, "response", "Frequency response of the differential gain vod/vid in ngspice (the book's Figure 3.32).")
    cdd = d["W"] * d["cdd_w"]
    rep.text(f"""
        The operating point lands on the lookups. The unity-gain frequency is {100 * (1 - s['fu'] / FU):.1f} % low (book: 2.4 %): the sizing took CL alone as the
        load, and each output also carries the drain capacitance of its transistor, Cdd = {eng(cdd, 'F')} ({100 * cdd / CL:.1f} % of CL). With it
        gm/(2π (CL + Cdd)) sqrt(1 - 1/Av²) = {1e-9 * GM / (2 * np.pi * (CL + cdd)) * np.sqrt(1 - 1 / s['av0'] ** 2):.3f} GHz, against {s['fu'] / 1e9:.3f} GHz simulated; scaling
        current and widths by 1/(1 - Cdd/CL) = {1 / (1 - cdd / CL):.3f} (Section 3.1.7) would correct it. The tail node sits at {s['v(s)'] * 1e3:.0f} mV, against {d['VSB'] * 1e3:.0f} mV from the tables
        (book: 226 against 225.4 mV).
    """)

    # ---- large-signal characteristic --------------------------------------------------------------
    sd = simulate_dc(mos, d)
    dc = sd.raw("ex3_11_dc.raw")
    sweep = next(k for k in dc if "sweep" in k)
    vid_s = dc[sweep].real
    I0 = 2 * d["ID"]
    vec = lambda name: dc[next(k for k in (name, f"v({name})", f"i({name})") if k in dc)].real  # the raw reader may wrap a name in v() or i()
    iod_s = (vec("id1") - vec("id2")) / I0
    vs_s = dc["v(s)"].real
    jd = mos.lookup("ID_W", VGS=mos.VGS, VSB=d["VSB"], VDS=d["VDS"], L=d["L"])
    ekv = xtract2(mos.VGS, jd)
    i0n = I0 / (ekv["JS"] * d["W"])
    iod_e, vs_e = ekv_diffpair(ekv["n"], ekv["UT"], i0n, vid_s)
    vs_e = d["VSB"] + vs_e
    window = np.abs(vid_s) <= 0.2 + 1e-9
    err_iod = np.max(np.abs(iod_e - iod_s)[window])
    err_vs = np.max(np.abs(vs_e - vs_s)[window])
    # the lookup's own characteristic: the table's drain currents at the quiescent VS of every vid are not needed; compare gm at vid = 0
    gm_ss = (iod_s[len(iod_s) // 2 + 1] - iod_s[len(iod_s) // 2 - 1]) * I0 / (vid_s[len(vid_s) // 2 + 1] - vid_s[len(vid_s) // 2 - 1])
    rep.table(
        ["n", "VT (V)", "JS (µA/µm)", "IS (µA)", "I0/IS", "Largest error of iod/I0, |vid| < 0.2 V", "Largest error of vS, |vid| < 0.2 V (mV)"],
        [[ekv["n"], ekv["VT"], ekv["JS"], ekv["JS"] * d["W"] * 1e6, i0n, err_iod, err_vs * 1e3]],
        caption=f"EKV parameters extracted by XTRACT2 from JD(VGS) at VSB = {d['VSB'] * 1e3:.0f} mV, VDS = {d['VDS']:.3f} V, L = {eng(d['L'], 'm')} (rho = 0.6, 300 K), "
                f"and the agreement of the EKV characteristic with ngspice.",
    )
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.0), sharex=True)
    ax1.plot(vid_s, iod_s, "k", label="iod/I0, ngspice")
    ax1.plot(vid_s[::6], iod_e[::6], "k+", label="iod/I0, EKV")
    ax1.set_ylabel("iod/I0")
    ax1.legend(loc="upper left")
    ax2.plot(vid_s, vs_s, "k--", label="vS, ngspice")
    ax2.plot(vid_s[::6], vs_e[::6], "kx", label="vS, EKV")
    ax2.set_xlabel("vid (V)")
    ax2.set_ylabel("vS (V)")
    ax2.legend(loc="upper center")
    rep.figure(fig, "large_signal", "Normalized differential drain current and tail-node voltage against the differential input: ngspice and the basic EKV model "
                                    "(the book's Figure 3.33).")
    # the book's Figure 3.29: the universal curves
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.0), sharex=True)
    vid_g = 0.01 * np.arange(-20, 21)
    for i0 in 2 * np.logspace(-2, 2, 5):
        iod_g, vs_g = ekv_diffpair(1.2, 0.026, i0, vid_g)
        ax1.plot(vid_g, iod_g, "k")
        ax2.plot(vid_g, vs_g - vs_g[len(vid_g) // 2], "k")
    ax2.set_ylim(0, 0.05)
    ax1.set_ylabel("iod/I0")
    ax2.set_ylabel("vs (V)")
    ax2.set_xlabel("vid (V)")
    rep.figure(fig, "ekv_curves", "Large-signal characteristic of the differential pair in the basic EKV model, n = 1.2, UT = 26 mV, i0 = I0/IS = 0.02, 0.2, 2, 20, 200 "
                                  "(weak to strong inversion; the book's Figure 3.29): (a) iod/I0, (b) incremental source voltage.")
    rep.text(f"""
        The EKV characteristic with the parameters of the quiescent bias, n = {ekv['n']:.3f}, follows ngspice within {100 * err_iod:.2f} % of I0 for |vid| < 0.2 V (book: 0.3 %;
        the largest error is at vid = {1e3 * vid_s[window][np.argmax(np.abs(iod_e - iod_s)[window])]:.0f} mV) and the source voltage within {1e3 * err_vs:.1f} mV (book: 8 mV). The basic EKV model
        has no mobility degradation, and takes VSB and VDS at their quiescent values while the source moves with vid. The small-signal transconductance from the
        simulated characteristic at vid = 0 is {gm_ss * 1e3:.2f} mS (gm = {GM * 1e3:.2f} mS by design).
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"L = {eng(d['L'], 'm')}, the shortest channel of the LV device, in place of 60 nm; gm/ID = {GM_ID:g} S/A, VIC and VOC are kept.",
        "The CMFB is an ideal controlled current source, as the book's block: both load currents are I0/2 - 0.1 S (vOC - VOC); for the large-signal sweep the drains are held at VOC "
        "by voltage sources, which is the bias at which the EKV parameters were extracted.",
        "The EKV parameters come from XTRACT2 (rho = 0.6): n from the maximum of gm/ID, VT and the specific current from the reference point at 60 % of it (Appendix 1), reimplemented here with a numerical derivative of the table's JD(VGS).",
        "The book does not consider the polarity of the pair; here the p-channel pair is rejected for the tail headroom at VIC = 0.7 V and its lower fT.",
    ])
    for key, unit in (("ID", "A"), ("W", "m"), ("L", "m"), ("VGS", "V"), ("VSB", "V"), ("VDS", "V"), ("gain", ""), ("fT", "Hz")):
        rep.value(key, d[key], unit)
    rep.value("device", mos.name)
    rep.value("fu_ngspice", s["fu"], "Hz")
    rep.value("ekv_n", ekv["n"])
    rep.summary(
        f"Differential pair, ideal current-source loads, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}, VIC = {VIC} V",
        f"W = {d['W'] * 1e6:.1f} µm in {nfing} fingers, L = {d['L'] * 1e6:.2f} µm, ID = {eng(d['ID'], 'A')} per side, VS = {s['v(s)'] * 1e3:.0f} mV, "
        f"|Av| = {s['av0']:.1f}, fu = {eng(s['fu'], 'Hz')} in ngspice; EKV characteristic within {100 * err_iod:.2f} % of I0",
    )
    rep.save()


if __name__ == "__main__":
    main()
