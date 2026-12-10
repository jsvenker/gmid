"""Example 3.13: a differential amplifier with resistive loads and a resistive input driver.

Book: design the amplifier of Figure 3.36 for a differential gain |Av0| = 4 with CL = 50 fF, RD = 1 kOhm, RS = 10 kOhm,
VSC = 0.7 V, VDD = 1.2 V, L = 100 nm and gm/ID = 15 S/A; estimate the dominant and the non-dominant pole by the
dominant-pole expressions (3.20) and (3.21) (Miller effect included) and validate with SPICE (operating point, then pole-zero).
(65 nm: gm = 4.93 mS, I0 = 2 x 328 uA, W = 36.46 um, Cgs = 27.94 fF, Cgd = 12.13 fF, Cdb = 10.76 fF, fp1 = 166 MHz, fp2 = 5.50 GHz;
SPICE: gm/ID = 15.09, gm = 4.95 mS, |Av0| = 4.06, Cgs = 28.01 fF, Cgd = 12.20 fF, Cdb = 9.2 fF, fp1 = 167 MHz, fp2 = 6.10 GHz.)
"""

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cs_diffpair import is_p  # noqa: E402

from bookkit import Report, eng, figure, spice, tech  # noqa: E402

AV0, CL, RL, RS = 4.0, 50e-15, 1e3, 10e3
VSC, VDD = 0.7, 1.2
GM_ID = 15.0
TAIL_MIN = 0.1
CANDIDATES = ["sg13_lv_nmos", "sg13_lv_pmos", "sg13_hv_nmos", "sg13_hv_pmos"]


def poles(gm, cgs, cgd, cdb, rl=RL, av0=AV0):
    """Equations (3.20) and (3.21): the dominant and non-dominant poles (Hz) of the stage with the Miller effect. The book writes the load
    as RL; `rl` can be RL in parallel with the transistor's output resistance, which the gain |Av0| = gm (RL || ro) contains."""
    cltot = CL + cdb
    b1 = RS * (cgs + cgd * (1 + av0)) + rl * (cltot + cgd)
    b2 = RS * rl * (cgs * cltot + cgs * cgd + cltot * cgd)
    return 1 / b1 / (2 * np.pi), b1 / b2 / (2 * np.pi)


def design(mos, L, refine):
    """The book's flow: gm from the gain, ID = gm/(gm/ID), W = ID/JD, the capacitances from the tables, the poles by (3.20) and (3.21).
    refine=False takes VDS = VDD/2 and VSB = 0 for every lookup, as the book does; refine=True finds the true bias of the pair
    (VD = VDD - ID RL for an n-channel pair, VGS and VSB from lookupVGS with VDB and VGB) and repeats the sizing with it."""
    p = is_p(mos)
    vds, vsb = VDD / 2, 0.0
    ID = None
    for _ in range(12 if refine else 1):
        gm_gds = float(mos.lookup("GM_GDS", GM_ID=GM_ID, L=L, VDS=vds, VSB=vsb))
        gm = 1 / RL / (1 / AV0 - 1 / gm_gds)
        ID = gm / GM_ID
        if not refine:
            break
        if not p:
            vd = VDD - ID * RL
            vgs = float(mos.lookup_vgs(GM_ID=GM_ID, L=L, VDB=vd, VGB=VSC))
            vsb = VSC - vgs
            vs = vsb
            vds = vd - vs
        else:  # bulk on the source, load resistors to ground
            vd = ID * RL
            vsg = 0.5
            for _ in range(8):
                vs = VSC + vsg
                vsg = float(mos.lookup_vgs(GM_ID=GM_ID, L=L, VDS=max(vs - vd, 0.02), VSB=0.0))
            vgs, vs = vsg, VSC + vsg
            vsb, vds = 0.0, vs - vd
    if not refine:  # the book's bias values, for the record: VS and VDS follow from the same lookups
        vgs = float(mos.lookup_vgs(GM_ID=GM_ID, L=L, VDS=vds, VSB=0.0))
    k = dict(GM_ID=GM_ID, L=L, VDS=vds, VSB=vsb)
    ok = bool(np.isfinite(vds) and 0 < vds <= mos.VDS[-1] and 0 <= vsb <= mos.VSB[-1])
    out = dict(feasible=ok, L=L, gm=gm, ID=ID, vds=vds, vsb=vsb, vgs=vgs, gm_gds=gm_gds)
    if not ok:
        return out
    W = ID / float(mos.lookup("ID_W", **k))
    cgs, cgd, cdd = (W * float(mos.lookup(n, **k)) for n in ("CGS_W", "CGD_W", "CDD_W"))
    fp1, fp2 = poles(gm, cgs, cgd, cdd - cgd)
    # the lookups' own prediction: the load the gain gm (RL || ro) contains is also the resistance the poles see
    fp1r, fp2r = poles(gm, cgs, cgd, cdd - cgd, 1 / (1 / RL + gm / gm_gds), AV0)
    out.update(W=W, cgs=cgs, cgd=cgd, cdd=cdd, cdb=cdd - cgd, fp1=fp1, fp2=fp2, fp1r=fp1r, fp2r=fp2r, vdsat=float(mos.lookup("VDSAT", **k)), fT=float(mos.lookup("GM_CGG", **k)) / (2 * np.pi))
    return out


def bias_voltages(mos, d):
    """Source node and tail headroom of a pair design."""
    if is_p(mos):
        vs = VSC + d["vgs"]
        return vs, VDD - vs
    return VSC - d["vgs"], VSC - d["vgs"]


def rl_par(s):
    """RL in parallel with the simulated output resistance of the transistor."""
    return 1 / (1 / RL + s["m1a_gds"])


def parse_pz(log):
    """Poles and zeros (Hz, complex) that ngspice's pz analysis printed as pole(k) = re,im and zero(k) = re,im in rad/s."""
    found = {"pole": [], "zero": []}
    for kind, re_, im_ in re.findall(r"^(pole|zero)\(\d+\)\s*=\s*(\S+?),(\S+)\s*$", log, flags=re.M):
        found[kind].append(complex(float(re_), float(im_)) / (2 * np.pi))
    return found["pole"], found["zero"]


def decks(mos, d, name):
    """Figure 3.36 (differential, for op and AC) and its half circuit (the pole-zero analysis of the differential mode)."""
    W, L, I0 = d["W"], d["L"], 2 * d["ID"]
    full = [
        f"* {name}", *tech.header(mos),
        mos.instance("M1a", "d1", "g1", "s", "0", W=W, L=L),
        mos.instance("M1b", "d2", "g2", "s", "0", W=W, L=L),
        f"ITAIL s 0 {I0}",
        f"VDD vdd 0 {VDD}",
        f"RD1 vdd d1 {RL}", f"RD2 vdd d2 {RL}",
        f"CL1 d1 0 {CL}", f"CL2 d2 0 {CL}",
        f"VSC sc 0 {VSC}",
        "VS1 a1 sc DC 0 AC 0.5", "VS2 a2 sc DC 0 AC -0.5",
        f"RS1 a1 g1 {RS}", f"RS2 a2 g2 {RS}",
        "EOD od 0 d1 d2 1",
        f".nodeset v(s)={VSC - d['vgs']} v(d1)={VDD - d['ID'] * RL} v(d2)={VDD - d['ID'] * RL}",
        ".control", "op",
        *spice.operating_point("M1a", mos),
        "print v(s) v(d1)",
        "ac dec 100 1e3 100e9",
        "meas ac av0 find vm(od) at=1e4",
        "let av0lf = vm(od)[0]",
        "let target = av0lf / sqrt(2)",
        "meas ac f3db when vm(od)=target",
        f"write {name}_ac.raw v(od)",
        ".endc", ".end",
    ]
    return full


def half_deck(mos, d, vs, name):
    W, L = d["W"], d["L"]
    return [
        f"* {name} half circuit of the differential mode: the tail node is an AC ground", *tech.header(mos),
        mos.instance("M1", "d1", "g1", "s", "0", W=W, L=L),
        f"VS s 0 {vs}",
        f"VDD vdd 0 {VDD}",
        f"RD1 vdd d1 {RL}",
        f"CL1 d1 0 {CL}",
        f"VSC a1 0 DC {VSC} AC 1",
        f"RS1 a1 g1 {RS}",
        ".control", "op",
        "pz a1 0 d1 0 vol pz",
        *[f"print pole({k})" for k in range(1, 5)], *[f"print zero({k})" for k in range(1, 3)],
        ".endc", ".end",
    ]


def main():
    rep = Report("3.13", "Differential amplifier with a resistive driver and resistive loads: sizing", pages="167-170")
    L = tech.device("sg13_lv_nmos").lmin
    rep.text(f"""
        Book: the differential amplifier of Figure 3.36 for a differential gain |Av0| = {AV0:g} with CL = {eng(CL, 'F')} at each output, RD = {eng(RL, 'Ω')}, RS = {eng(RS, 'Ω')},
        VSC = {VSC} V, VDD = {VDD} V, gm/ID = {GM_ID:g} S/A at the shortest channel (L = 100 nm in the book; {eng(L, 'm')} in the LV device here).
        gm follows from the gain, gm = (1/RL) (1/|Av0| - 1/(gm/gds))^-1; the poles from the dominant-pole expressions (3.20) and (3.21), where Cgd is multiplied by
        1 + |Av0| (Miller effect). In the book's 65 nm process: gm = 4.93 mS, I0 = 2 x 328 µA, W = 36.46 µm, Cgs = 27.94 fF, Cgd = 12.13 fF, Cdb = 10.76 fF, fp1 = 166 MHz,
        fp2 = 5.50 GHz; SPICE: gm/ID = 15.09, |Av0| = 4.06, fp1 = 167 MHz, fp2 = 6.10 GHz.
    """)

    rep.heading("Device choice")
    mos_all = {n: tech.device(n) for n in CANDIDATES}
    book = {n: design(m, m.lmin, False) for n, m in mos_all.items()}
    refined = {n: design(m, m.lmin, True) for n, m in mos_all.items()}
    rows = {}
    for n, m in mos_all.items():
        d = refined[n]
        if not d["feasible"]:
            rows[n] = {"L (µm)": d["L"] * 1e6, "gm (mS)": d["gm"] * 1e3, "ID (µA)": d["ID"] * 1e6, "W (µm)": float("nan"), "VS (V)": float("nan"),
                       "tail headroom (V)": float("nan"), "VDS (V)": d["vds"], "fp1 (MHz)": float("nan"), "fp2 (GHz)": float("nan"),
                       "verdict": "bias out of the table's range: the pair does not fit VSC = 0.7 V"}
            continue
        vs, tail = bias_voltages(m, d)
        reasons = []
        if tail < TAIL_MIN:
            reasons.append(f"tail source has {tail * 1e3:.0f} mV < {TAIL_MIN * 1e3:.0f} mV")
        if d["vds"] < d["vdsat"]:
            reasons.append("M1 not saturated")
        d["ok"] = not reasons
        rows[n] = {"L (µm)": d["L"] * 1e6, "gm (mS)": d["gm"] * 1e3, "ID (µA)": d["ID"] * 1e6, "W (µm)": d["W"] * 1e6, "VS (V)": vs, "tail headroom (V)": tail,
                   "VDS (V)": d["vds"], "fp1 (MHz)": d["fp1r"] / 1e6, "fp2 (GHz)": d["fp2r"] / 1e9, "verdict": "; ".join(reasons)}
    feasible = [n for n in CANDIDATES if refined[n].get("ok") and tech.DEVICES[n][0] == "lv"]  # 1.2 V supply: LV devices only
    chosen_name = max(feasible, key=lambda n: refined[n]["fp1r"])
    rows[chosen_name]["verdict"] = "fits VSC = 0.7 V; the widest bandwidth at the required gain"
    for n in rows:  # the book's supply is 1.2 V: an HV device is information only
        if tech.DEVICES[n][0] == "hv":
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    rep.candidates(rows, chosen_name,
                   caption=f"The pair in each device at its shortest channel, gm/ID = {GM_ID:g} S/A, |Av0| = {AV0:g}, RL = {eng(RL, 'Ω')}, RS = {eng(RS, 'Ω')}, CL = {eng(CL, 'F')}, VSC = {VSC} V, "
                           f"VDD = {VDD} V, sized with the true bias (an n-channel pair has its bulk at ground, a p-channel pair its well on the source and the tail source to VDD; "
                           f"load resistors to VDD or ground). The tail source needs at least {TAIL_MIN * 1e3:.0f} mV.")
    mos = mos_all[chosen_name]
    d, db = refined[chosen_name], book[chosen_name]
    pl = refined["sg13_lv_pmos"]
    vs_p, tail_p = bias_voltages(mos_all["sg13_lv_pmos"], pl)
    rep.text(f"""
        With VSC = {VSC} V as a specification, the n-channel pair puts the tail node at {bias_voltages(mos, d)[0] * 1e3:.0f} mV, which leaves the tail source {bias_voltages(mos, d)[1] * 1e3:.0f} mV; the p-channel
        pair would put it at {vs_p:.2f} V, {tail_p * 1e3:.0f} mV below the supply (it would need {pl['ID'] * 1e6:.0f} µA per side and have fp1 = {eng(pl['fp1r'], 'Hz', 3)}). The HV
        devices do not fit either: the n-channel one needs VGS1 = {refined['sg13_hv_nmos']['vgs']:.2f} V at this gm/ID, so the source would be at {VSC - refined['sg13_hv_nmos']['vgs']:.2f} V and the supply of {VDD} V
        is below their specification. The bandwidth of the amplifier ({eng(d['fp1r'], 'Hz', 3)} and {eng(d['fp2r'], 'Hz', 3)}) is {100 * d['fp1r'] / d['fT']:.1f} % of fT = {eng(d['fT'], 'Hz', 3)}, so
        RF variants are not candidates. The figure of merit is the bandwidth at the required gain; the n-channel pair is the only one that fits. Bias: gates at {VSC} V (through RS, no DC current), tail node at
        {bias_voltages(mos, d)[0]:.3f} V, drains at VDD - ID RL = {VDD - d['ID'] * RL:.3f} V (VDS = {d['vds']:.3f} V, {1e3 * (d['vds'] - d['vdsat']):.0f} mV above VDsat), so each output can swing
        {1e3 * (VDD - d['ID'] * RL - (bias_voltages(mos, d)[0] + d['vdsat'])):.0f} mV down before M1 leaves saturation and the output common level falls with the drain current.
    """)

    rep.heading("Design")
    rows_design = [
        ["VDS (V) used by the lookups", db["vds"], d["vds"]],
        ["VSB (V) used by the lookups", db["vsb"], d["vsb"]],
        ["gm/gds", db["gm_gds"], d["gm_gds"]],
        ["gm (mS)", db["gm"] * 1e3, d["gm"] * 1e3],
        ["ID (µA); I0 = 2 ID", db["ID"] * 1e6, d["ID"] * 1e6],
        ["W (µm)", db["W"] * 1e6, d["W"] * 1e6],
        ["Fingers", mos.fingers(db["W"]), mos.fingers(d["W"])],
        ["Cgs (fF)", db["cgs"] * 1e15, d["cgs"] * 1e15],
        ["Cgd (fF)", db["cgd"] * 1e15, d["cgd"] * 1e15],
        ["Cdb = Cdd - Cgd (fF)", db["cdb"] * 1e15, d["cdb"] * 1e15],
        ["fp1 (MHz), the book's (3.20)", db["fp1"] / 1e6, d["fp1"] / 1e6],
        ["fp2 (GHz), the book's (3.21)", db["fp2"] / 1e9, d["fp2"] / 1e9],
        ["fp1 (MHz), (3.20) with RL || ro for RL", db["fp1r"] / 1e6, d["fp1r"] / 1e6],
        ["fp2 (GHz), (3.21) with RL || ro for RL", db["fp2r"] / 1e9, d["fp2r"] / 1e9],
    ]
    rep.table(["Quantity", "Book's flow: VDS = VDD/2, VSB = 0", "With the true bias"], rows_design,
              caption=f"{mos.name}, L = {eng(d['L'], 'm')}. The first column follows the book (all lookups at VDS = {VDD / 2:g} V, VSB = 0); "
                      f"the second repeats the sizing with the drain voltage VDD - ID RL and the source voltage of the pair (the book mentions this refinement and skips it).")

    rep.heading("ngspice check")
    results = {}
    for tag, dd in (("book", db), ("refined", d)):
        name = f"ex3_13_{tag}"
        s = spice.run(name, decks(mos, dd, name))
        vs = s["v(s)"]
        hp = spice.run(f"{name}_pz", half_deck(mos, dd, vs, f"{name}_pz"), check=False)
        p_, z_ = parse_pz(hp.log)
        keep = sorted((x for x in p_ if abs(x) < 1e11), key=abs)
        results[tag] = dict(s=s, poles=keep, zeros=[x for x in z_ if abs(x) < 1e11], vs=vs)
    for tag, dd in (("book", db), ("refined", d)):
        r = results[tag]
        s = r["s"]
        pz1, pz2 = abs(r["poles"][0]), abs(r["poles"][1])
        cdb_sim = s["m1a_cdd"] - s["m1a_cgd"]
        rep.compare([
            ("gm/ID (S/A)", GM_ID, s["m1a_gm"] / s["m1a_id"]),
            ("gm (mS)", dd["gm"] * 1e3, s["m1a_gm"] * 1e3),
            ("ID (µA)", dd["ID"] * 1e6, s["m1a_id"] * 1e6),
            ("VDS (V)", dd["vds"], s["m1a_vds"]),
            ("VSB = VS (V)", dd["vsb"], s["v(s)"]),
            ("abs(Av0), AC analysis", AV0, s["av0"]),
            ("abs(Av0), operating point gm RL || ro", AV0, s["m1a_gm"] / (1 / RL + s["m1a_gds"])),
            ("Cgs (fF)", dd["cgs"] * 1e15, s["m1a_cgs"] * 1e15),
            ("Cgd (fF)", dd["cgd"] * 1e15, s["m1a_cgd"] * 1e15),
            ("Cdb (fF)", dd["cdb"] * 1e15, cdb_sim * 1e15),
            ("fp1 (MHz): (3.20) with RL || ro for RL, from the lookups", dd["fp1r"] / 1e6, pz1 / 1e6),
            ("fp2 (GHz): (3.21) with RL || ro for RL, from the lookups", dd["fp2r"] / 1e9, pz2 / 1e9),
            ("-3 dB frequency of the differential AC response (MHz)", dd["fp1r"] / 1e6, s["f3db"] / 1e6),
        ], caption=("The book's flow" if tag == "book" else "Sizing with the true bias") + f": W = {eng(dd['W'], 'm')} in {mos.fingers(dd['W'])} fingers, L = {eng(dd['L'], 'm')}. "
                    f"The poles of the pole-zero analysis are those of the half circuit (the differential mode, tail node held at its DC voltage).")
        rep.book_formula([
            ("fp1 (MHz): (3.20) against pole-zero analysis", dd["fp1"] / 1e6, pz1 / 1e6),
            ("fp2 (GHz): (3.21) against pole-zero analysis", dd["fp2"] / 1e9, pz2 / 1e9),
            ("fp1 (MHz): (3.20) with the simulated gm and capacitances", poles(s["m1a_gm"], s["m1a_cgs"], s["m1a_cgd"], cdb_sim)[0] / 1e6, pz1 / 1e6),
            ("fp2 (GHz): (3.21) with the simulated gm and capacitances", poles(s["m1a_gm"], s["m1a_cgs"], s["m1a_cgd"], cdb_sim)[1] / 1e9, pz2 / 1e9),
        ], caption="The book's closed forms (3.20) and (3.21) for the same circuit: they take RL where the gain has RL || ro, so the second pole comes out low; not counted.")
    r = results["refined"]
    ac = r["s"].raw("ex3_13_refined_ac.raw")
    f = ac["frequency"].real
    fig, ax = figure()
    ax.loglog(f, np.abs(ac["v(od)"]))
    ax.axvline(abs(r["poles"][0]), color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(abs(r["poles"][1]), color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(0.05, 8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("abs(vod/vsd)")
    rep.figure(fig, "response", "Differential gain of the sized amplifier in ngspice (true-bias design); the dashed lines mark the two poles of the pole-zero analysis.")
    zero_text = "; ".join(f"{eng(abs(z), 'Hz', 3)}{' (right half-plane)' if z.real > 0 else ''}" for z in r["zeros"]) or "none"
    rb = results["book"]
    s_r = r["s"]
    cdb_r = s_r["m1a_cdd"] - s_r["m1a_cgd"]
    pw = poles(s_r["m1a_gm"], s_r["m1a_cgs"], s_r["m1a_cgd"], cdb_r, rl_par(s_r), s_r["av0"])
    pb = poles(s_r["m1a_gm"], s_r["m1a_cgs"], s_r["m1a_cgd"], cdb_r)
    pz1, pz2 = abs(r["poles"][0]), abs(r["poles"][1])
    rep.text(f"""
        For the true-bias design the pole-zero analysis finds poles at {eng(pz1, 'Hz', 3)} and {eng(pz2, 'Hz', 3)} and a zero at {zero_text} (poles and zeros above 100 GHz and the
        cancelling pole-zero pair of the analysis are left out); for the book's flow, with the dimensions it sizes, {eng(abs(rb['poles'][0]), 'Hz', 3)} and {eng(abs(rb['poles'][1]), 'Hz', 3)}.
        The dominant pole of (3.20) is {100 * (d['fp1'] / pz1 - 1):+.1f} % from the analysis, the non-dominant pole of (3.21) {100 * (d['fp2'] / pz2 - 1):+.0f} % (the book: 5.50 GHz estimated, 6.10 GHz simulated, -10 %).
        The cause is in the expression, not in the tables: with the simulated gm and capacitances (3.21) gives {eng(pb[1], 'Hz', 3)}, and with RL replaced by RL || ro, the load the
        gain |Av0| = gm (RL || ro) includes (gds = {1e3 * s_r['m1a_gds']:.3f} mS, RL || ro = {eng(rl_par(s_r), 'Ω', 3)}), the two poles come out at {eng(pw[0], 'Hz', 3)} and {eng(pw[1], 'Hz', 3)}, within
        {max(abs(100 * (pw[0] / pz1 - 1)), abs(100 * (pw[1] / pz2 - 1))):.1f} % of the analysis. The expressions leave out the output conductance in the resistance seen by CLtot and Cgd while the Miller factor uses the
        gain that has it; with the n-channel device's lower output resistance (gm/gds = {d['gm_gds']:.1f}) the effect is larger than at 65 nm. The book's flow differs from the simulation also through the bias it assumes
        (VDS = {VDD / 2:g} V and VSB = 0 against VDS = {rb['s']['m1a_vds']:.2f} V and VSB = {rb['vs']:.2f} V in the simulation), which changes gm/gds, the capacitances and, with the body effect, VGS;
        sizing with the true bias removes that part: gm/ID, gm, ID, the gain and the capacitances then agree within {max(abs(100 * (b_ / a_ - 1)) for a_, b_ in [(d['gm'], s_r['m1a_gm']), (d['ID'], s_r['m1a_id']), (AV0, s_r['av0']), (d['cgs'], s_r['m1a_cgs']), (d['cgd'], s_r['m1a_cgd'])]):.1f} %.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"L = {eng(d['L'], 'm')}, the shortest channel of the LV device, in place of 100 nm; gm/ID = {GM_ID:g} S/A, the gain, the resistors, the capacitor and the voltages are the book's.",
        f"The n-channel pair has its bulk at the substrate (ground), so VSB = VS = {d['vsb'] * 1e3:.0f} mV; the lookups of the book's flow ignore it (VSB = 0), the second column of the design table includes it.",
        "The poles of ngspice's pole-zero analysis are those of the half circuit: the differential mode of a symmetric circuit with an ideal tail source sees the tail node as an AC ground. "
        "A pz analysis of the full differential circuit did not converge reliably on this OSDI model, so the half circuit is used; the differential AC response of the full circuit confirms it (its -3 dB frequency is in the table).",
        "The book obtains Cdb as Cdd - Cgd; the same split is used in the simulation (cdd and cgd of the model's operating point, with overlaps).",
    ])
    for key, unit in (("gm", "S"), ("ID", "A"), ("W", "m"), ("L", "m"), ("fp1", "Hz"), ("fp2", "Hz"), ("cgs", "F"), ("cgd", "F"), ("cdb", "F")):
        rep.value(key, d[key], unit)
    rep.value("device", mos.name)
    rep.value("fp1_ngspice", abs(r["poles"][0]), "Hz")
    rep.value("fp2_ngspice", abs(r["poles"][1]), "Hz")
    rep.summary(
        f"Differential amplifier, resistive loads and driver, |Av0| = {AV0:g}, RS = {eng(RS, 'Ω')}",
        f"W = {d['W'] * 1e6:.1f} µm, L = {d['L'] * 1e9:.0f} nm, I0 = {eng(2 * d['ID'], 'A')}, |Av0| = {r['s']['av0']:.2f}, "
        f"poles {eng(abs(r['poles'][0]), 'Hz', 3)} and {eng(abs(r['poles'][1]), 'Hz', 3)} in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
