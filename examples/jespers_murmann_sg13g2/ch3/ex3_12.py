"""Example 3.12: a differential amplifier with current-mirror load.

Book: design the amplifier of Figure 3.34 for fu = 100 MHz with CL = 1 pF, VIC = 0.7 V and VDD = 1.2 V, re-using Example 3.6
(the CS stage of the same fu with gain 80 at maximum fan-out: L = 0.34 um, gm/ID = 17 S/A, FO = 21.2), Section 3.2.1
((gm/ID)2 = 10 S/A) and Figure 3.25 (L2 = 0.5 um). Find VGS1, VGS2, VDS1, the gain, ID and the widths, and
check in SPICE. (65 nm: VGS1 = 0.467 V, VGS2 = 0.5858 V, VS = 0.233 V, VDS1 = 0.3812 V, Av0 = 31.06, ID = 36.96 uA,
W1 = 18.07 um, W2 = 12.13 um; SPICE 30.74, fu = 94.2 MHz, VOUT = 0.6142 V, doublet pole at fT2/2 = 580 MHz.)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import is_p, lookup_nan  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

FU, CL, VIC, VDD = 100e6, 1e-12, 0.7, 1.2
FO_MIN = 10  # fT >= 1 GHz, as in Example 3.6
GAIN_FRACTION = 80 / 102  # Example 3.6(b): gain 80 against the maximum of 102
GM_ID2 = 10.0
L2 = 0.5e-6
TAIL_MIN = 0.1
PAIRS = {
    "n pair / p mirror, LV": ("sg13_lv_nmos", "sg13_lv_pmos"),
    "p pair / n mirror, LV": ("sg13_lv_pmos", "sg13_lv_nmos"),
    "n pair / p mirror, HV": ("sg13_hv_nmos", "sg13_hv_pmos"),
    "p pair / n mirror, HV": ("sg13_hv_pmos", "sg13_hv_nmos"),
}
GM = 2 * np.pi * FU * CL


def igs_gain_design(mos, vds=0.6):
    """Example 3.6 for one device: the largest IGS gain at fT = FO_MIN fu (Table 3.7), the gain locus at GAIN_FRACTION of it
    in the (L, gm/ID) plane, and the point of that locus with the largest fan-out."""
    L = np.round(np.arange(mos.lmin, 1.0e-6 + 1e-12, 0.01e-6), 9)
    g_ft = lookup_nan(mos, "GM_ID", GM_CGG=2 * np.pi * FU * FO_MIN, L=L, VDS=vds)
    a_ft = lookup_nan(mos, "GM_GDS", GM_ID=g_ft, L=L, VDS=vds)
    if not np.isfinite(a_ft).any():
        return dict(feasible=False)
    k = int(np.nanargmax(a_ft))
    amax = float(a_ft[k])
    target = GAIN_FRACTION * amax
    g = np.linspace(3, 32, 291)
    gain = lookup_nan(mos, "GM_GDS", GM_ID=g[None, :], L=L[:, None], VDS=vds)
    points = []
    for i in range(len(L)):
        d = gain[i] - target
        for j in np.nonzero(np.isfinite(d[:-1]) & np.isfinite(d[1:]) & (d[:-1] * d[1:] < 0))[0]:
            t = d[j] / (d[j] - d[j + 1])
            gi = g[j] + t * (g[j + 1] - g[j])
            points.append((float(L[i]), float(gi)))
    for j in range(len(g)):  # and along L, where the locus runs parallel to the gm/ID axis
        d = gain[:, j] - target
        for i in np.nonzero(np.isfinite(d[:-1]) & np.isfinite(d[1:]) & (d[:-1] * d[1:] < 0))[0]:
            t = d[i] / (d[i] - d[i + 1])
            points.append((float(L[i] + t * (L[i + 1] - L[i])), float(g[j])))
    if not points:
        return dict(feasible=False, amax=amax, target=target)
    pl, pg = np.array(points).T
    fo = lookup_nan(mos, "GM_CGG", GM_ID=pg, L=pl, VDS=vds) / (2 * np.pi * FU)
    ok = np.isfinite(fo) & (fo >= FO_MIN)
    if not ok.any():
        return dict(feasible=False, amax=amax, target=target)
    b = int(np.nanargmax(np.where(ok, fo, -np.inf)))
    return dict(feasible=True, amax=amax, target=target, L1=float(pl[b]), gm_id1=float(pg[b]), fan_out=float(fo[b]),
                locus=(pl, pg, fo), igs_max=(float(L[k]), float(g_ft[k])))


def bias_amp(drv, load, g1, L1, g2=GM_ID2, L2=L2):
    """The book's bias calculation for the amplifier of Figure 3.34. An n-channel pair has its bulk at ground (VSB1 = VS, as in
    Example 3.11); a p-channel pair has its well on the source (VSB = 0) and its tail current source to VDD."""
    vsg2 = 0.5
    for _ in range(10):  # the mirror's diode: VDS2 = VGS2
        vsg2 = float(load.lookup_vgs(GM_ID=g2, L=L2, VDS=vsg2))
    if not is_p(drv):
        vd1 = VDD - vsg2  # drain of M1a,b: the diode node, also the output when balanced
        vgs1 = float(drv.lookup_vgs(GM_ID=g1, L=L1, VDB=vd1, VGB=VIC))
        vs = VIC - vgs1
        vsb, vds1, tail = vs, vd1 - vs, vs
    else:
        vd1 = vsg2  # the nmos mirror's diode voltage
        vsg1 = 0.5
        for _ in range(10):
            vs = VIC + vsg1
            vsg1 = float(drv.lookup_vgs(GM_ID=g1, L=L1, VDS=max(vs - vd1, 0.02), VSB=0.0))
        vgs1 = vsg1
        vs = VIC + vgs1
        vsb, vds1, tail = 0.0, vs - vd1, VDD - vs
    out = dict(VGS1=vgs1, VGS2=vsg2, VS=vs, VSB=vsb, VDS1=vds1, VD1=vd1, VOUT=vd1, tail=tail, feasible=False)
    if not np.isfinite(vgs1) or vds1 <= 0 or not (0 <= vsb <= drv.VSB[-1]) or vds1 > drv.VDS[-1]:
        if not is_p(drv):  # no source voltage at or above ground gives gm/ID: the gate needs more than VIC even at VSB = 0
            out["VGS1"] = float(drv.lookup_vgs(GM_ID=g1, L=L1, VDS=vd1, VSB=0.0))
            out["VS"] = out["tail"] = VIC - out["VGS1"]
            out["reason"] = f"VGS1 = {out['VGS1']:.2f} V needs more than VIC = {VIC} V"
        return out
    k1 = dict(GM_ID=g1, L=L1, VSB=vsb, VDS=vds1)
    k2 = dict(GM_ID=g2, L=L2, VDS=vsg2)
    gds_id1, gds_id2 = float(drv.lookup("GDS_ID", **k1)), float(load.lookup("GDS_ID", **k2))
    ID = GM / g1
    jd1, jd2 = float(drv.lookup("ID_W", **k1)), float(load.lookup("ID_W", **k2))
    out.update(
        feasible=True, gain=g1 / (gds_id1 + gds_id2), ID=ID, W1=ID / jd1, W2=ID / jd2, L1=L1, L2=L2, gm_id1=g1, gm_id2=g2,
        gds_id1=gds_id1, gds_id2=gds_id2, margin=vds1 - float(drv.lookup("VDSAT", **k1)),
        fT1=float(drv.lookup("GM_CGG", **k1)) / (2 * np.pi), fT2=float(load.lookup("GM_CGG", **k2)) / (2 * np.pi),
        cdd1=ID / jd1 * float(drv.lookup("CDD_W", **k1)), cdd2=ID / jd2 * float(load.lookup("CDD_W", **k2)),
    )
    out["cself"] = out["cdd1"] + out["cdd2"]
    return out


def deck(drv, load, d, name, scale=1.0, loop=True, gate_offset=0.0, analyses=()):
    """Figure 3.34: n-channel pair M1a,b with a p-channel mirror M2a,b. The output offset of the mirror is removed by a DC loop
    (open at AC) on the gate of M1b, as in Example 3.1; with loop=False that gate sits at VIC + gate_offset."""
    W1, W2, I0 = d["W1"] * scale, d["W2"] * scale, 2 * d["ID"] * scale
    lines = [
        f"* {name}", *tech.header(drv, load),
        drv.instance("M1a", "dm", "g1", "s", "0", W=W1, L=d["L1"]),
        drv.instance("M1b", "out", "g2", "s", "0", W=W1, L=d["L1"]),
        load.instance("M2a", "dm", "dm", "vdd", "vdd", W=W2, L=d["L2"]),
        load.instance("M2b", "out", "dm", "vdd", "vdd", W=W2, L=d["L2"]),
        f"ITAIL s 0 {I0}",
        f"VDD vdd 0 {VDD}",
        f"VIC ic 0 {VIC}",
        f"CL out 0 {CL}",
        "V1 g1 ic DC 0 AC -0.5",
    ]
    if loop:
        lines += [
            f"VREF ref 0 {d['VOUT']}",
            "EFB fb ic out ref 1000",
            "RFB fb gdc 1G",
            "CFB gdc ic 1",
            "V2 g2 gdc DC 0 AC 0.5",
        ]
    else:
        lines += [f"V2 g2 ic DC {gate_offset} AC 0.5"]
    lines += [f".nodeset v(s)={d['VS']} v(out)={d['VOUT']} v(dm)={d['VOUT']}", ".control", "op",
              *spice.operating_point("M1a", drv), *spice.operating_point("M1b", drv),
              *spice.operating_point("M2a", load), *spice.operating_point("M2b", load),
              "print v(s) v(out) v(dm) v(g2)", *analyses, ".endc", ".end"]
    return lines


def main():
    rep = Report("3.12", "Sizing a differential amplifier with current-mirror load", pages="164-167")
    rep.text(f"""
        Book: the amplifier of Figure 3.34 (n-channel pair M1a,b, p-channel mirror M2a,b, ideal tail current I0, single-ended output into
        CL = {eng(CL, 'F')}) for fu = {eng(FU, 'Hz')} with VIC = {VIC} V and VDD = {VDD} V. The pair's gm/ID and length are taken from Example 3.6
        (the CS stage of the same fu with gain 80 at maximum fan-out), the mirror's from Section 3.2.1 ((gm/ID)2 = {GM_ID2:g} S/A) and Figure 3.25 (L2 = {L2 * 1e6:g} µm).
        The sources and drains follow from lookupVGS, the gain from (3.12), the currents and widths as in the CS stage. In the book's 65 nm process:
        VGS1 = 0.467 V, VGS2 = 0.5858 V, VS = 0.233 V, VDS1 = 0.3812 V, Av0 = 31.06, ID = 36.96 µA, W1 = 18.07 µm, W2 = 12.13 µm; SPICE: Av0 = 30.74,
        fu = 94.2 MHz, the doublet pole at fT2/2 = 580 MHz.
    """)

    # ---- device choice ------------------------------------------------------------------------
    rep.heading("Device choice")
    rows, designs, igs = {}, {}, {}
    for name, (dn, ln) in PAIRS.items():
        drv, load = tech.device(dn), tech.device(ln)
        g = igs_gain_design(drv)
        igs[name] = g
        if not g["feasible"]:
            rows[name] = {"IGS: L (µm)": float("nan"), "IGS: gm/ID (S/A)": float("nan"), "IGS: FO": float("nan"), "VGS1 (V)": float("nan"), "VS (V)": float("nan"),
                          "tail headroom (V)": float("nan"), "VDS1 - VDsat1 (V)": float("nan"), "abs(Av0)": float("nan"), "ID (µA)": float("nan"),
                          "W1 (µm)": float("nan"), "W2 (µm)": float("nan"),
                          "verdict": f"no point of the gain locus reaches fT = {FO_MIN} fu"}
            designs[name] = dict(feasible=False)
            continue
        d = bias_amp(drv, load, g["gm_id1"], g["L1"])
        designs[name] = d
        reasons = []
        if not d["feasible"]:
            reasons.append(d.get("reason", "bias out of the table's range"))
        else:
            if d["tail"] < TAIL_MIN:
                reasons.append(f"tail source has {d['tail'] * 1e3:.0f} mV < {TAIL_MIN * 1e3:.0f} mV")
            if d["margin"] < 0:
                reasons.append("M1 not saturated")
        d["ok"] = not reasons
        rows[name] = {"IGS: L (µm)": g["L1"] * 1e6, "IGS: gm/ID (S/A)": g["gm_id1"], "IGS: FO": g["fan_out"], "VGS1 (V)": d["VGS1"], "VS (V)": d["VS"],
                      "tail headroom (V)": d["tail"], "VDS1 - VDsat1 (V)": d.get("margin", float("nan")), "abs(Av0)": d.get("gain", float("nan")),
                      "ID (µA)": d.get("ID", float("nan")) * 1e6, "W1 (µm)": d.get("W1", float("nan")) * 1e6, "W2 (µm)": d.get("W2", float("nan")) * 1e6,
                      "verdict": "; ".join(reasons)}
    chosen_name = max((n for n in PAIRS if designs[n].get("ok") and not n.endswith("HV")), key=lambda n: designs[n]["gain"])
    rows[chosen_name]["verdict"] = "fits the input common mode; highest gain"
    for n in rows:  # the book's supply is 1.2 V: an HV pair is information only
        if n.endswith("HV"):
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    rep.candidates(rows, chosen_name,
                   caption=f"Each pair polarity and supply family sized as the book does: Example 3.6's gain locus (|Av0| = {GAIN_FRACTION:.3f} of the largest IGS gain at fT = {FO_MIN} fu, VDS = 0.6 V) "
                           f"gives L1 and gm/ID of the pair at maximum fan-out; the mirror has (gm/ID)2 = {GM_ID2:g} S/A and L2 = {L2 * 1e6:g} µm; "
                           f"VIC = {VIC} V, VDD = {VDD} V, fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}. The tail source needs at least {TAIL_MIN * 1e3:.0f} mV.")
    dn, ln = PAIRS[chosen_name]
    drv, load = tech.device(dn), tech.device(ln)
    d, g = designs[chosen_name], igs[chosen_name]
    pl = designs["p pair / n mirror, LV"]
    rep.text(f"""
        The input common level of {VIC} V decides: with it the n-channel pair puts the tail node at {d['VS'] * 1e3:.0f} mV, which leaves the tail current source
        {d['tail'] * 1e3:.0f} mV; a p-channel pair would put it at {pl['VS']:.2f} V, {pl['tail'] * 1e3:.0f} mV below the supply. The HV pair does not meet the
        condition either (its input threshold and its tail headroom, and the supply of {VDD} V is below its specification). RF variants are not candidates: fu is only fT/{g['fan_out']:.0f}, far from the tenth of fT where they matter. The figure of merit of a differential amplifier with a mirror is the gain at the given
        speed, set by the pair and the mirror in the same way as in Example 3.8: the n-channel pair with the p-channel mirror. Bias: gates at {VIC} V, tail at {d['VS']:.3f} V, the diode node and the
        balanced output at VDD - VSG2 = {d['VOUT']:.3f} V.
    """)

    # ---- design --------------------------------------------------------------------------------
    rep.heading("Design")
    amax = g["amax"]
    rep.table(
        ["Step", "Value"],
        [
            ["IGS: largest gain at fT = 1 GHz (Table 3.7)", f"{amax:.1f} at L = {g['igs_max'][0] * 1e6:.2f} µm, gm/ID = {g['igs_max'][1]:.1f} S/A"],
            [f"IGS gain target ({GAIN_FRACTION:.3f} of it; book: 80 of 102)", g["target"]],
            ["Maximum-fan-out point on that locus: L1 (µm)", g["L1"] * 1e6],
            ["Same point: gm/ID1 (S/A)", g["gm_id1"]],
            ["Same point: FO = fT/fu", g["fan_out"]],
            ["(gm/ID)2, L2", f"{GM_ID2:g} S/A, {L2 * 1e6:g} µm"],
            ["VSG2 (V), diode: VDS2 = VSG2", d["VGS2"]],
            ["VD1 = VDD - VSG2 (V)", d["VD1"]],
            ["VGS1 from lookupVGS(VDB, VGB) (V)", d["VGS1"]],
            ["VS = VSB1 = VIC - VGS1 (V)", d["VS"]],
            ["VDS1 = VD1 - VS (V)", d["VDS1"]],
            ["abs(Av0) = (gm/ID)1 / ((gds/ID)1 + (gds/ID)2)", d["gain"]],
            ["gm1 = 2π fu CL (mS)", GM * 1e3],
            ["ID (µA)", d["ID"] * 1e6],
            ["W1 (µm), fingers", f"{d['W1'] * 1e6:.2f}, {drv.fingers(d['W1'])}"],
            ["W2 (µm), fingers", f"{d['W2'] * 1e6:.2f}, {load.fingers(d['W2'])}"],
            ["fT2/2 of the mirror (MHz): the doublet", d["fT2"] / 2e6],
        ],
        caption=f"{drv.name} pair with {load.name} mirror.",
    )
    # the gain locus and the fan-out along it
    pl_, pg_, pf_ = g["locus"]
    fig, (ax1, ax2, ax3) = figure(1, 3, size=(12.5, 3.6))
    order = np.argsort(pg_)
    ax3.plot(pg_[order], GM / pg_[order] * 1e6, ".", ms=3)
    ax3.plot(g["gm_id1"], GM / g["gm_id1"] * 1e6, "o", mfc="none", color="k")
    ax3.set_xlabel("gm/ID (S/A)")
    ax3.set_ylabel("ID per side (µA)")
    ax1.plot(pg_[order], pl_[order] * 1e6, ".", ms=3)
    ax1.plot(g["gm_id1"], g["L1"] * 1e6, "o", mfc="none", color="k")
    ax1.set_xlabel("gm/ID (S/A)")
    ax1.set_ylabel("L (µm)")
    ax2.plot(pg_[order], pf_[order], ".", ms=3)
    ax2.axhline(FO_MIN, color="gray", linewidth=0.8, linestyle="--")
    ax2.plot(g["gm_id1"], g["fan_out"], "o", mfc="none", color="k")
    ax2.set_xlabel("gm/ID (S/A)")
    ax2.set_ylabel("FO = fT/fu")
    rep.figure(fig, "gain_locus", f"The points of the IGS gain locus |Av0| = {g['target']:.1f} (VDS = 0.6 V): length, fan-out and drain current against gm/ID; the circle is the maximum-fan-out point "
                                  f"used (Example 3.6 analogue); the dashed line is FO = {FO_MIN}.")

    # ---- ngspice -------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    analyses = ["ac dec 100 1e3 100e9", "meas ac av0 find vm(out) at=1e4", "meas ac fu when vm(out)=1", "write ex3_12_ac.raw v(out)"]
    s = spice.run("ex3_12", deck(drv, load, d, "ex3_12 differential amplifier with mirror load", analyses=analyses))
    offset = s["v(g2)"] - VIC
    # the same circuit with the loop replaced by its DC result: the pole-zero analysis needs it, and the transfer is checked once more
    S = 1 / (1 - d["cself"] / CL)
    s_corr = spice.run("ex3_12_scaled", deck(drv, load, d, "ex3_12 widths and current scaled by S", scale=S, analyses=analyses))
    compare = [
        ("VGS1 (V)", d["VGS1"], s["m1b_vgs"]),
        ("VS (V)", d["VS"], s["v(s)"]),
        ("VSG2 (V)", d["VGS2"], s["m2a_vgs"]),
        ("VOUT (V)", d["VOUT"], s["v(out)"]),
        ("VDS1b (V)", d["VDS1"], s["m1b_vds"]),
        ("ID (µA)", d["ID"] * 1e6, s["m1b_id"] * 1e6),
        ("(gm/ID)1 (S/A)", d["gm_id1"], s["m1b_gm"] / s["m1b_id"]),
        ("(gm/ID)2 (S/A)", d["gm_id2"], s["m2b_gm"] / s["m2b_id"]),
        ("abs(Av0), operating point", d["gain"], s["m1b_gm"] / (s["m1b_gds"] + s["m2b_gds"])),
        ("abs(Av0), AC analysis", d["gain"], s["av0"]),
        ("fu (MHz)", FU / 1e6, s["fu"] / 1e6),
        ("Cself = Cdd1 + Cdd2 (fF)", d["cself"] * 1e15, (s["m1b_cdd"] + s["m2b_cdd"]) * 1e15),
    ]
    rep.compare(compare, caption=f"W1 = {eng(d['W1'], 'm')}, L1 = {eng(d['L1'], 'm')} (M1a,b); W2 = {eng(d['W2'], 'm')}, L2 = {eng(d['L2'], 'm')} (M2a,b); I0 = {eng(2 * d['ID'], 'A')}. "
                                f"The gate of M1b is set by a DC loop (open at AC) so that the output sits at the mirror's balanced value; the loop needs "
                                f"a gate offset of {offset * 1e3:+.2f} mV on M1b.")
    rep.table(
        ["Design", "abs(Av0)", "fu (MHz)", "ID (µA)"],
        [["From the book's flow (self-loading neglected)", s["av0"], s["fu"] / 1e6, s["m1b_id"] * 1e6],
         [f"Current and widths scaled by S = 1/(1 - Cself/CL) = {S:.3f}", s_corr["av0"], s_corr["fu"] / 1e6, s_corr["m1b_id"] * 1e6]],
        caption="Effect of the correction the book mentions (Section 3.1.7).",
    )
    ac = s.raw("ex3_12_ac.raw")
    f = ac["frequency"].real
    mag = np.abs(ac["v(out)"])
    fig, ax = figure()
    ax.loglog(f, mag)
    ax.axhline(1, color="gray", linewidth=0.8)
    ax.plot(s["fu"], 1, "o", mfc="none", color="k")
    ax.annotate(f"{s['av0']:.2f}", (1e4, s["av0"]), textcoords="offset points", xytext=(30, 4))
    ax.annotate(f"{s['fu'] / 1e6:.1f} MHz", (s["fu"], 1), textcoords="offset points", xytext=(6, 8))
    ax.axvline(d["fT2"] / 2, color="gray", linestyle=":", linewidth=0.8)
    ax.text(d["fT2"] / 2, 0.02, " fT2/2", fontsize=8)
    ax.set_xlim(1e4, 1e10)
    ax.set_xlabel("f (Hz)")
    ax.set_ylabel("abs(Av)")
    rep.figure(fig, "response", "Frequency response in ngspice (the book's Figure 3.35); the dotted line marks fT2/2 of the mirror transistors, where the pole of the pole-zero doublet should lie.")

    # the poles and zeros: ngspice's pz analysis finds only poles above 70 GHz in this circuit, so they come from a fit to the AC response
    window = (f >= 1e4) & (f <= 2e10)
    poles, zeros, order, fit_error = fit_rational(f[window], ac["v(out)"][window])
    poles = poles[np.argsort(np.abs(poles))]
    zeros = zeros[np.argsort(np.abs(zeros))]
    f_d = d["fT2"] / 2
    doublet_pole = poles[np.argmin(np.abs(np.log(np.abs(poles) / f_d)))]
    doublet_zero = zeros[np.argmin(np.abs(np.log(np.abs(zeros) / f_d)))]
    fmt = lambda z: eng(abs(z), "Hz", 4) + ("" if abs(z.imag) < 1e-6 * abs(z) else f" (complex, Q = {abs(z) / (-2 * z.real):.2f})") + (" (right half-plane)" if z.real > 0 else "")
    rep.table(
        ["Pole or zero", "Frequency", "Remark"],
        [["dominant pole", fmt(poles[0]), f"fu/|Av0| = {s['fu'] / s['av0'] / 1e6:.2f} MHz"],
         ["pole of the doublet", fmt(doublet_pole), f"fT2/2 = {f_d / 1e6:.1f} MHz (book: 580 MHz for 65 nm)"],
         ["zero of the doublet", fmt(doublet_zero), f"ratio zero/pole = {abs(doublet_zero) / abs(doublet_pole):.2f}"]]
        + [[f"other pole {k + 1}", fmt(z), ""] for k, z in enumerate(p for p in poles if p not in (poles[0], doublet_pole) and abs(p) < 2e10)]
        + [[f"other zero {k + 1}", fmt(z), ""] for k, z in enumerate(z for z in zeros if z != doublet_zero and abs(z) < 2e10)],
        caption=f"Poles and zeros of the transfer function vout/vid from a rational fit ({order[0]} poles, {order[1]} zeros) of the AC response from 10 kHz to 20 GHz, "
                f"largest relative error {100 * fit_error:.2f} %.",
    )
    single = s["av0"] / np.sqrt(1 + (f / (s["fu"] / s["av0"])) ** 2)
    # the response with the doublet divided out: where would |Av| = 1 be without it?
    without = mag * np.abs(1 + 1j * f / abs(doublet_pole)) / np.abs(1 + 1j * f / abs(doublet_zero))
    fu_without = float(np.interp(1.0, without[::-1], f[::-1]))
    rep.text(f"""
        The sizing meets fu within {100 * (1 - s['fu'] / FU):.1f} % ({eng(s['fu'], 'Hz')}; book: 94.2 MHz) and the gain within {abs(100 * (s['av0'] / d['gain'] - 1)):.1f} % of (3.12) (book: 30.74 against 31.06).
        Self-loading, which the book's flow neglects, explains part of the shortfall in fu: Cself = Cdd1 + Cdd2 = {eng(d['cself'], 'F')}, {100 * d['cself'] / CL:.1f} % of CL; scaling the current and the widths by S
        gives fu = {eng(s_corr['fu'], 'Hz')}, still {100 * (1 - s_corr['fu'] / FU):.1f} % short: the doublet of the mirror lowers |Av| near fu, and with it divided out
        the unity-gain frequency of the unscaled design would be {eng(fu_without, 'Hz')}. The doublet of the mirror has its pole at {abs(doublet_pole) / 1e6:.0f} MHz, near fT2/2 = {f_d / 1e6:.0f} MHz (book: 580 MHz), and its zero at
        {abs(doublet_zero) / 1e6:.0f} MHz; at fT2/2 the simulated gain is {np.interp(f_d, f, mag):.3f} against {np.interp(f_d, f, single):.3f} for the dominant pole alone. At fu the doublet is
        {abs(doublet_pole) / s['fu']:.1f} times higher in frequency, so it matters little here; a shorter L2 moves it up.
    """)

    pl_, pg_, pf_ = g["locus"]
    alt = int(np.argmin(np.abs(pg_ - 17.0)))  # the book's gm/ID of Table 3.9(b)
    rep.heading("Differences from the book")
    rep.bullets([
        f"Example 3.6's design is recomputed for IHP, not reused: the largest IGS gain at fT = 1 GHz is {amax:.1f} here (book: 102), so the target of the gain locus is {g['target']:.1f}, "
        f"the same fraction ({GAIN_FRACTION:.3f}) of it as the book's 80; the maximum-fan-out point is L1 = {g['L1'] * 1e6:.2f} µm, gm/ID = {g['gm_id1']:.1f} S/A, FO = {g['fan_out']:.1f} (book: 0.34 µm, 17 S/A, 21.2).",
        f"The fan-out along the gain locus has its maximum in strong inversion here (FO = {g['fan_out']:.0f} at {g['gm_id1']:.1f} S/A, ID = {eng(d['ID'], 'A', 3)} per side) and a shoulder at the book's gm/ID of 17 S/A "
        f"(L = {pl_[alt] * 1e6:.2f} µm, FO = {pf_[alt]:.0f}, ID = {eng(GM / pg_[alt], 'A', 3)}), which would halve the current; the book's rule, maximum fan-out, is kept (Figure 3.12-1).",
        f"The mirror keeps (gm/ID)2 = {GM_ID2:g} S/A and L2 = {L2 * 1e6:g} µm: the gain at L2 = 0.5 µm is {100 * lookup_gain_ratio(load, drv, g, d):.0f} % of that at 1 µm for this pair, the diminishing return of Figure 3.25.",
        f"The bulk of the n-channel pair is the substrate (ground), so VSB1 = VS = {d['VS'] * 1e3:.0f} mV; the book ties it to the source (VSB1 = 0). The standard IHP n-channel device shares the p substrate, "
        f"and the lookups of the pair use the body effect (VGS1 and W1 follow from lookupVGS with VDB and VGB, as in Example 3.11).",
        f"A DC loop (open at AC) holds the output at the balanced value VDD - VSG2 = {d['VOUT']:.3f} V; the book's simulation has no loop and finds it at 0.6142 V as predicted. Here the loop needs a gate offset of {offset * 1e3:+.2f} mV.",
        "The lengths of the Example 3.6 search stop at 1 µm, the longest channel of the book's tables; the largest IGS gain at fT = 1 GHz sits at that end of the range, as in the book's Table 3.7 for low fT.",
    ])

    for key, unit in (("ID", "A"), ("W1", "m"), ("W2", "m"), ("L1", "m"), ("L2", "m"), ("gm_id1", "S/A"), ("gm_id2", "S/A"), ("gain", ""), ("VGS1", "V"), ("VGS2", "V"),
                      ("VS", "V"), ("VDS1", "V"), ("cself", "F")):
        rep.value(key, d[key], unit)
    rep.value("pair", drv.name)
    rep.value("mirror", load.name)
    rep.value("fu_ngspice", s["fu"], "Hz")
    rep.value("fu_ngspice_scaled", s_corr["fu"], "Hz")
    rep.summary(
        f"Differential amplifier with current-mirror load, fu = {eng(FU, 'Hz')} into {eng(CL, 'F')}",
        f"M1: {d['W1'] * 1e6:.1f} µm / {d['L1'] * 1e9:.0f} nm, M2: {d['W2'] * 1e6:.1f} µm / {d['L2'] * 1e9:.0f} nm, ID = {eng(d['ID'], 'A')} per side, "
        f"|Av0| = {s['av0']:.1f}, fu = {eng(s['fu'], 'Hz')} in ngspice ({eng(s_corr['fu'], 'Hz')} with the self-loading correction)",
        devices=[drv.name, load.name],
    )
    rep.save()


def fit_rational(f, h, f0=1e8):
    """Poles and zeros (Hz) of a rational function fitted to the complex response h(f): Sanathanan-Koerner iteration, the model order the
    smallest of a few that reproduces the data within 1 %. Returns (poles, zeros, order, largest relative error)."""
    w = 2j * np.pi * f / (2 * np.pi * f0)  # s normalized to f0
    for n_poles, n_zeros in ((3, 1), (3, 2), (4, 2), (4, 3), (5, 3), (5, 4)):
        weight = np.ones(len(f))
        for _ in range(30):
            # N(s) - h (D(s) - 1) = h, unknowns: b0..b_nz, a1..a_np, weighted by the previous denominator
            A = np.hstack([w[:, None] ** np.arange(n_zeros + 1), -h[:, None] * w[:, None] ** np.arange(1, n_poles + 1)])
            rhs = h
            scale = weight / np.abs(h)  # relative error
            M = np.vstack([(A * scale[:, None]).real, (A * scale[:, None]).imag])
            y = np.concatenate([(rhs * scale).real, (rhs * scale).imag])
            x = np.linalg.lstsq(M, y, rcond=None)[0]
            b, a = x[: n_zeros + 1], np.concatenate(([1.0], x[n_zeros + 1:]))
            weight = 1 / np.abs(np.polyval(a[::-1], w))
        model = np.polyval(b[::-1], w) / np.polyval(a[::-1], w)
        error = float(np.max(np.abs(model / h - 1)))
        if error < 0.01:
            break
    poles = np.roots(a[::-1]) * f0
    zeros = np.roots(b[::-1]) * f0
    return poles, zeros, (n_poles, n_zeros), error


def lookup_gain_ratio(load, drv, g, d):
    """Gain with L2 = 0.5 um over the gain with L2 = 1 um, the pair and (gm/ID)1 unchanged."""
    def gain(L2_):
        gds2 = float(load.lookup("GDS_ID", GM_ID=GM_ID2, L=L2_, VDS=d["VGS2"]))
        return d["gm_id1"] / (d["gds_id1"] + gds2)
    return gain(L2) / gain(1.0e-6)


if __name__ == "__main__":
    main()
