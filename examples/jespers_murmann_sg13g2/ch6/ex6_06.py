"""Example 6.6: sizing of the folded-cascode OTA and its SPICE validation (Figures 6.20 to 6.23).

Book: complete the sizing of the folded-cascode OTA from the final point of Example 6.5 ((gm/ID)1 = 18.7 S/A, ID1 = 163 uA)
through the current densities and (6.44), then validate loop gain, settling and noise in SPICE. (65 nm: M1 119/0.2, M2 129/0.4,
M3 64.5/0.4, M4, M5 142/0.4 um; CF = 224 fF, CS = 448 fF, CL = 224 fF; L0 = 38.9 dB (88), fu = 207.93 MHz, PM = 81.11 deg,
ts = 4.39 ns, integrated output noise 396.8 uV.)

The lookups' prediction of the sized circuit is the small-signal analysis of `_folded_cascode` (nodal analysis of the half circuit
with the conductances and capacitances of the tables: loop gain by Middlebrook's injection, step response, noise by device);
the book's closed forms (6.50) to (6.54), the two-pole results of Tables 6.4 and 6.5 are shown beside it as the book's formulas.
"""

import dataclasses
import math

import numpy as np
from matplotlib.patches import Rectangle

import _basic_ota as ota
import _folded_cascode as fc
from bookkit import Report, eng, figure, tech

BOOK = {"sizes": {"M1": (119.0, 0.2), "M2": (129.0, 0.4), "M3": (64.5, 0.4), "M4": (142.0, 0.4), "M5": (142.0, 0.4)},
        "CF": 224e-15, "CS": 448e-15, "CL": 224e-15, "L0": 88.0, "L0_db": 38.9, "fu": 207.93e6, "pm": 81.11,
        "ts": 4.39e-9, "vn": 396.8e-6, "step": 19.78e-3, "ID1": 163e-6, "gm_id1": 18.7, "fT1": 2.5e9, "alpha": 4.2}
DEVICE_ROWS = ("M1", "M2", "M3", "M4", "M5")
CLOSED = "the book's closed forms, κ from the tables"
LITERAL = f"the book's closed forms, κ = {fc.BOOK_KAPPA:g}"
STANDARD = "all devices standard (this design)"
MARGIN = "loop sized for the settling specification in the analysis"


def draw_stack(ax, cfg, d, tail):
    """One half circuit of Figure 6.15 as a stack of boxes with the sized dimensions (the book's Figure 6.20); `tail` is the
    sizing of the tail transistor (shared by the two halves, so it carries 2 ID1)."""
    dev = d["devices"]
    boxes = {"M2": (7.0, 8.0), "M3": (7.0, 6.0), "M4": (7.0, 4.0), "M5": (7.0, 2.0), "M1": (4.5, 7.0), "tail": (2.0, 4.0)}
    for role, (x, y) in boxes.items():
        if role == "tail":
            label = f"tail (both halves)\n{tail['W'] * 1e6:.0f}/{tail['L'] * 1e6:.2f}\n{2 * d['ID1'] * 1e6:.0f} µA"
            ax.add_patch(Rectangle((x - 0.95, y - 0.55), 1.9, 1.1, facecolor="#eee8d5", edgecolor="0.4"))
        else:
            w, l = dev[role]["W"] * 1e6, dev[role]["L"] * 1e6
            label = f"{role}\n{w:.0f}/{l:.2f}\n{dev[role]['ID'] * 1e6:.0f} µA"
            ax.add_patch(Rectangle((x - 0.9, y - 0.55), 1.8, 1.1, facecolor="#dbe5f1" if role in ("M1", "M4", "M5") else "#fde9d9", edgecolor="0.4"))
        ax.text(x, y, label, ha="center", va="center", fontsize=8)
    # the wires of one half: vdd - M2 - x - M3 - outp - M4 - y - M5 - gnd, M1 from x to the tail node
    for x, y0, y1 in ((7.0, 9.4, 8.55), (7.0, 7.45, 6.55), (7.0, 5.45, 4.55), (7.0, 3.45, 2.55), (7.0, 1.45, 0.6)):
        ax.plot([x, x], [y0, y1], "k", linewidth=1)
    ax.plot([7.0, 5.4], [7.0, 7.0], "k", linewidth=1)
    ax.plot([3.6, 2.0], [7.0, 7.0], "k", linewidth=1)
    ax.plot([2.0, 2.0], [7.0, 4.55], "k", linewidth=1)
    ax.plot([2.0, 2.0], [3.45, 0.6], "k", linewidth=1)
    ax.plot([2.0, 7.0], [0.6, 0.6], "k", linewidth=1)
    ax.text(7.0, 9.6, "VDD", ha="center", fontsize=9)
    ax.text(7.0, 0.35, "VSS", ha="center", fontsize=9)
    for text, (x, y) in (("xa", (6.3, 7.25)), ("outp", (7.9, 5.0)), ("ya", (6.3, 3.0)), ("tail", (2.5, 6.6))):
        ax.text(x, y, text, fontsize=8, color="#1f4e79")
    ax.plot([], [], " ", label=f"CF = {d['CF'] * 1e15:.0f} fF, CS = {d['CS'] * 1e15:.0f} fF,\nCL = {d['CL'] * 1e15:.0f} fF")
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0.1, 9.9)
    ax.axis("off")
    ax.legend(loc="upper left", fontsize=8, frameon=False)


def run_design(tag, cfg, d, ed, points=30, **options):
    """Loop gain, step response and integrated noise of a sized circuit in one dict (the options are those of `fc.circuit`)."""
    lg = fc.simulate_loop_gain(f"ex6_06_{tag}_lg", cfg, d, points=points, **options)
    st = fc.simulate_step(f"ex6_06_{tag}_st", cfg, d, **options)
    r = fc.settling_time(st["t"], st["vod"], fc.T_STEP, ed)
    nz = fc.simulate_noise(f"ex6_06_{tag}_nz", cfg, d, points=points, **options)
    return {"lg": lg, "ts": r["ts"], "final": r["final"], "vn": fc.integrate_noise(nz["f"], nz["onoise"], 1e6)[1][-1]}


def book_loop(s, p):
    """The book's closed forms for the loop of the sized circuit, from the lookups' parameters (`p` of `fc.predict`):
    (6.50) with (6.51) and (6.52) for L0; the unity-gain frequency and phase margin of Table 6.4 and the settling time of the two-pole loop (Table 6.5)
    with (6.42) for fu1 and (6.38) for the pole; (6.53) with (6.54) for the noise."""
    ratio = p["fp2_638"] / p["fu1_book"]
    _, x, pm = fc.pole_ratio_metrics(ratio)
    return {"L0_650": p["L0_650"], "L0_652": p["L0_652"], "fu": float(x) * p["fu1_book"], "pm": float(pm),
            "ts": fc.settling_two_pole(ratio, s.ed) / (2 * math.pi * p["fu1_book"]), "vn": p["vn_tables_gm"], "ratio": ratio}


def main():
    rep = Report("6.6", "Sizing and SPICE validation of the folded-cascode OTA", pages="357-362")
    s0 = fc.Spec()
    cfg = fc.CHOSEN
    c = fc.choose(cfg, s0)
    s, d, opt, pick = c["spec"], c["design"], c["opt"], c["pick"]
    p = fc.predict(cfg, s, d)
    dv = p["devices"]
    an = fc.analyze(s, d, dv)
    bk = book_loop(s, p)
    tab_c = fc.choose(cfg, s0, flow="book")
    lit_c = fc.choose(cfg, s0, flow="book", kappa=fc.BOOK_KAPPA)
    lit_pick = lit_c["pick"]
    book_power = 4 * BOOK["ID1"] * cfg.vdd
    p_lit = fc.predict(cfg, lit_c["spec"], lit_c["design"])

    def node_pole(dev):
        """Pole of the node between M4 and M5 (their own node): (gm4 + gmb4)/(Css4 + Cdd5), Hz."""
        return (dev["M4"]["gm"] + dev["M4"]["gmb"]) / (dev["M4"]["css"] + dev["M5"]["cdd"]) / (2 * math.pi)

    fy_std, fy_lit = node_pole(dv), node_pole(p_lit["devices"])

    rep.text(f"""
        Book: finish the sizing of the folded-cascode OTA from the design point of Example 6.5 ((gm/ID)1 = {opt['gm_id1']:.1f} S/A, ID1 = {eng(opt['ID1'], 'A')}) by computing every width from its current density and the capacitors from (6.44), then validate the
        circuit in SPICE against the three specifications: the low-frequency loop gain above {s.L0_min:g}, a settling time of {eng(s.ts, 's')} to {100 * s.ed:g} % and {eng(s.vod_noise, 'V')}rms of integrated output noise. In the book's 65 nm process the widths are
        M1 119/0.2, M2 129/0.4, M3 64.5/0.4 and M4, M5 142/0.4 µm, CF = {eng(BOOK['CF'], 'F')}, CS = {eng(BOOK['CS'], 'F')} and CL = {eng(BOOK['CL'], 'F')}; the simulation gives a loop gain of {BOOK['L0_db']:.1f} dB ({BOOK['L0']:.0f}), fu = {eng(BOOK['fu'], 'Hz')},
        a phase margin of {BOOK['pm']:.2f}°, a settling time of {eng(BOOK['ts'], 's')} and {eng(BOOK['vn'], 'V')}rms of output noise (from 1 MHz).
    """)

    # ---- device choice of the remaining role: the tail current source -------------------------------------------------
    rep.heading("Device choice")
    first = fc.input_pair(cfg, c["L1"], np.array([opt["gm_id1"]]))
    d_in = {"ID": opt["ID1"], "gm": opt["gm1"], "gm_gds": float(first["gm_gds"][0]), "gamma": float(first["gamma"][0])}
    rows = {}
    ref_tail = ota.role_design(tech.device("sg13_lv_nmos"), "tail", d_in)
    for name in ("sg13_lv_nmos", "sg13_lv_rf_nmos", "sg13_hv_nmos"):
        mos = tech.device(name)
        r = ota.role_design(mos, "tail", d_in)
        if r is None:
            rows[name] = {"L (µm)": float("nan"), "verdict": "no design: VDSAT cannot be kept below the tail node's 0.2 V"}
            continue
        row = {"L (µm)": r["L"] * 1e6, "gm/ID (S/A)": r["gm_id"], "W (µm)": r["W"] * 1e6, "VDSAT (V)": r["VDSAT"], "gate bias (V)": r["VGS"],
               "area W·L (µm²)": r["area"] * 1e12, "gm/gds": r["gm"] / r["gds"]}
        if name == "sg13_lv_nmos":
            row["verdict"] = "smallest device that keeps 50 mV above VDSAT; standard layout"
        elif "_rf_" in name:
            row["verdict"] = f"same design, area × {r['area'] / ref_tail['area']:.2f}: the RF layout adds nothing at these frequencies"
        else:
            row["verdict"] = "needs a 3.3 V supply; much larger for the same current"
        rows[name] = row
    tail_design = ota.role_design(tech.device("sg13_lv_nmos"), "tail", d_in)
    tail_sizing = {"device": tech.device("sg13_lv_nmos"), "W": tail_design["W"], "L": tail_design["L"], "ng": tail_design["ng"], "vgs": tail_design["VGS"]}
    rep.candidates(rows, "sg13_lv_nmos", digits=4,
                   caption=(f"Tail current source (drawn as an ideal 2 ID1 = {eng(2 * opt['ID1'], 'A')} in Figure 6.15): the lowest inversion level whose VDSAT keeps 50 mV below the {cfg.v_cas:g} V of the tail node, at the "
                            f"shortest length. Its noise is common-mode; its conductance matters for the common-mode loop and for the supply rejection."))
    rep.text(f"""
        **The other devices are those of Examples 6.4 and 6.5** (the choice is made there, with its candidates): M1 the LV n-channel device at L = {eng(c['L1'], 'm')}, M2 and M3 the LV p-channel pair at {eng(pick['L23'], 'm')}, M4 and M5 the LV n-channel pair at {eng(pick['L45'], 'm')},
        gm/ID = {s.gm_id_cas:g} S/A for M2 to M5, all of standard layout. The tail is the LV n-channel device above at {eng(2 * d_in['ID'], 'A')}. The common-mode feedback and the bias voltages are ideal in this test bench, as in the book.
    """)

    # ---- sizing --------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    rows = []
    for role in DEVICE_ROWS:
        x = d["devices"][role]
        book_w, book_l = BOOK["sizes"][role]
        rows.append([role, x["device"].replace("sg13_", ""), x["ID"] * 1e6, x["gm_id"], x["L"] * 1e6, book_l, x["W"] * 1e6, book_w, x["ng"],
                     x["VGS"], x["VDS"], x["VSB"], float(cfg.look(role, "VDSAT", GM_ID=x["gm_id"], L=x["L"]))])
    rep.table(["Device", "Role", "ID (µA)", "gm/ID (S/A)", "L (µm)", "book L", "W (µm)", "book W", "fingers", "VGS (V)", "VDS (V)", "VSB (V)", "VDSAT (V)"], rows,
              caption=("Sizes from the current densities at each device's own bias and the final point of Example 6.5. The book's widths are the same quantities in its 65 nm process; its VGS, VDS and VSB are not published. "
                       "The widths are realized as even finger counts of about 2 µm (`Mos.fingers`)."),
              digits=4, align="llrrrrrrrrrrr")
    area_m2 = fc.area(d)
    bias = fc.gate_biases(cfg, d)
    rep.text(f"""
        **Capacitors.** (6.44) with β = {opt['beta']:.4f}, CLtot − Cself = {eng(opt['cltot'] - opt['cself_next'], 'F')} and G = {s.G:g}, FO = {s.FO:g} gives CF = {eng(d['CF'], 'F')}, CS = {eng(d['CS'], 'F')} and CL = {eng(d['CL'], 'F')} (the book: {eng(BOOK['CF'], 'F')}, {eng(BOOK['CS'], 'F')} and {eng(BOOK['CL'], 'F')}).
        The ten transistors take {area_m2 / 1e-12:.0f} µm² of gate area. The gate bias voltages from the lookups at the design point are vb2 = {bias['vb2']:.3f} V, vb3 = {bias['vb3']:.3f} V, vb4 = {bias['vb4']:.3f} V and vb5 = {bias['vb5']:.3f} V, and the input common mode is {bias['vg1']:.3f} V.
        The supply delivers 4 ID1 = {eng(4 * opt['ID1'], 'A')} ({eng(4 * opt['ID1'] * cfg.vdd, 'W')} at {cfg.vdd:g} V; the book's ID1 of {eng(BOOK['ID1'], 'A')} would take {eng(book_power, 'W')}).
    """)
    fig, ax = figure(size=(7.2, 5.2))
    draw_stack(ax, cfg, d, tail_sizing)
    rep.figure(fig, "sizes", "Sizing of one half of the folded-cascode OTA (cf. the book's Figure 6.20): width/length in µm and drain current of each transistor, and the feedback capacitors; the other half is its mirror.")

    rep.text(f"""
        **The test bench** is Figure 6.1's capacitive feedback network around the OTA: an ideal balun drives the 10 mV differential input step (as in the book's transient simulation), the input pair's gates are biased through 1 GΩ to the
        common mode, the feedback capacitors CF close the loop, and an ideal common-mode feedback holds the output common mode at VDD/2 = {cfg.v_out:g} V by moving the gates of M2a,b (Example 6.2 explains why the ideal CMFB needs a 1 µs filter to be stable in the transient).
        **The prediction** is the small-signal analysis of the sized circuit from the lookups (`_folded_cascode.analyze`): the half circuit in differential mode, four nodes (the input gate, the fold node, the output and the node between M4 and M5)
        with the conductances gm, gmb and gds of every device, the capacitances Cgg, Cgd, Cdd, Css and the transcapacitance of the channel (the tables hold the symmetric capacitances only, but the drain current also responds to the gate and source voltages through the channel charge: it is taken
        as {fc.PARTITION_D * 100:.0f} % of the intrinsic gate capacitance Cgg − 2 Cgd − Cbg for the gate and {fc.SOURCE_TO_DRAIN:g} times that for the source; the classical Ward and Dutton split gives the drain 40 % of the channel charge in saturation, and PSP's own capacitance matrix 33 to 40 % for these devices, with 1.09 to 1.16 for the source over the gate; the two numbers are not in the tables, and the comparison below tests them),
        the capacitive feedback network, and each device's channel noise from the tables' STH and SFL.
        It gives L0 = {an['T0']:.1f}, a unity-gain frequency of {eng(an['fu'], 'Hz')}, a phase margin of {an['pm']:.1f}°, a settling time of {eng(an['ts'], 's')} to {100 * s.ed:g} % and {an['noise'] * 1e6:.0f} µV of noise.
    """)

    # ---- ngspice --------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    op = fc.simulate_op("ex6_06_op", cfg, d)
    rows = []
    for role in DEVICE_ROWS:
        x = dv[role]
        name = f"{role.lower()}a"
        rows += [(f"{role}: gm/ID (S/A)", x["gm"] / x["id"], op[f"{name}_gm"] / op[f"{name}_id"]),
                 (f"{role}: VGS (V)", x["vgs"], op[f"{name}_vgs"]),
                 (f"{role}: gm/gds", x["gm"] / x["gds"], op[f"{name}_gm"] / op[f"{name}_gds"]),
                 (f"{role}: VDSAT (V)", x["vdsat"], op[f"{name}_vdsat"])]
    rows += [("Cdd of M3 (fF)", dv["M3"]["cdd"] * 1e15, op["m3a_cdd"] * 1e15), ("Cdd of M4 (fF)", dv["M4"]["cdd"] * 1e15, op["m4a_cdd"] * 1e15),
             ("Css of M3 (fF)", dv["M3"]["css"] * 1e15, op["m3a_css"] * 1e15)]
    rep.compare(rows, caption="Operating point of the ten transistors: lookups against ngspice.")

    lg = fc.simulate_loop_gain("ex6_06_lg", cfg, d, points=50)
    freq, T = lg["f"], lg["T"]
    st = fc.simulate_step("ex6_06_step", cfg, d)
    r = fc.settling_time(st["t"], st["vod"], fc.T_STEP, s.ed)
    t, vod = st["t"], st["vod"]
    tight = fc.simulate_step("ex6_06_step_tight", cfg, d, reltol=1e-6)
    ts_tight = fc.settling_time(tight["t"], tight["vod"], fc.T_STEP, s.ed)["ts"]
    nz = fc.simulate_noise("ex6_06_noise", cfg, d)
    f_n, v_n = nz["f"], nz["onoise"]
    f_int, v_int = fc.integrate_noise(f_n, v_n, 1e6)
    rep.compare([
        ("Low-frequency loop gain L0", an["T0"], lg["T0"]),
        ("Unity-gain frequency (MHz)", an["fu"] / 1e6, lg["fu"] / 1e6),
        ("Phase margin (°)", an["pm"], lg["pm"]),
        ("Settling time to 0.1 % of the final value (ns)", an["ts"] * 1e9, r["ts"] * 1e9),
        ("Final output step for the 10 mV input step (mV)", an["final"] * 10, r["final"] * 1e3),
        ("Integrated output noise from 1 MHz (µV)", an["noise"] * 1e6, v_int[-1] * 1e6),
    ], caption=(f"The loop, its step response and its noise (the book's Figures 6.21 to 6.23): small-signal analysis from the lookups against ngspice (Middlebrook's double injection at CF; transient; noise analysis). "
                f"The book: L0 = {BOOK['L0']:.0f} ({BOOK['L0_db']:.1f} dB), fu = {eng(BOOK['fu'], 'Hz')}, PM = {BOOK['pm']:.2f}°, ts = {eng(BOOK['ts'], 's')}, {eng(BOOK['vn'], 'V')}rms."))
    rep.book_formula([
        ("L0, (6.50) with (6.51) and the lookups' parameters", bk["L0_650"], lg["T0"]),
        ("L0, (6.52): one gm/ID for all five devices", bk["L0_652"], lg["T0"]),
        ("Unity-gain frequency (MHz): Table 6.4 with (6.42) and (6.38)", bk["fu"] / 1e6, lg["fu"] / 1e6),
        ("Phase margin (°): Table 6.4 with (6.38)", bk["pm"], lg["pm"]),
        ("Settling time (ns): the two-pole loop of Table 6.5", bk["ts"] * 1e9, r["ts"] * 1e9),
        ("Integrated output noise (µV): (6.53) with (6.54)", bk["vn"] * 1e6, v_int[-1] * 1e6),
    ], caption="The book's closed forms for the same quantities, with the parameters of the lookups, against ngspice.")

    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.4))
    ax1.semilogx(freq, 20 * np.log10(np.abs(T)), label="ngspice")
    ax1.semilogx(an["f"], 20 * np.log10(np.abs(an["T"])), "--", label="small-signal analysis")
    ax1.axhline(0, color="0.5", linewidth=0.8)
    ax1.axvline(lg["fu"], color="0.5", linestyle=":", linewidth=0.8)
    ax1.set_ylabel("|loop gain| (dB)")
    ax1.set_ylim(-20, 45)
    ax2.semilogx(freq, np.degrees(np.unwrap(np.angle(T))), label="ngspice")
    ax2.semilogx(an["f"], np.degrees(np.unwrap(np.angle(an["T"]))), "--", label="small-signal analysis")
    ax2.axvline(lg["fu"], color="0.5", linestyle=":", linewidth=0.8)
    ax2.set_ylabel("phase of T (°)")
    ax2.set_xlabel("frequency (Hz)")
    ax1.legend(loc="lower left")
    ax2.legend(loc="lower left")
    for ax in (ax1, ax2):
        ax.set_xlim(1e3, 1e11)
    rep.figure(fig, "loop", f"Loop gain of the OTA in its feedback network from ngspice and from the small-signal analysis of the lookups: unity gain at {eng(lg['fu'], 'Hz')} with {lg['pm']:.1f}° of phase margin in ngspice (the book's Figure 6.21).")

    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.4))
    ax1.plot((t - fc.T_STEP) * 1e9, vod * 1e3, label="ngspice")
    ax1.plot(an["t"] * 1e9, an["step"] * 10, "--", label="small-signal analysis")
    ax1.set_xlim(-1, 11)
    ax1.set_xlabel("time after the input step (ns)")
    ax1.set_ylabel(r"$v_{od}$ (mV)")
    ax1.legend(loc="lower right")
    ok = t > fc.T_STEP
    ax2.semilogy((t[ok] - fc.T_STEP) * 1e9, r["err"][ok], label="ngspice")
    err_an = np.abs(1 - an["step"] / an["final"])
    ax2.semilogy(an["t"][an["t"] > 0] * 1e9, err_an[an["t"] > 0], "--", label="small-signal analysis")
    ax2.axhline(s.ed, color="#c55a11", linestyle="-.", linewidth=0.9)
    ax2.axvline(r["ts"] * 1e9, color="0.5", linestyle=":", linewidth=0.8)
    ax2.text(r["ts"] * 1e9 + 0.2, 3e-4, f"ts = {r['ts'] * 1e9:.2f} ns", fontsize=8)
    ax2.set_xlim(-0.1, 11)
    ax2.set_ylim(1e-5, 2)
    ax2.set_xlabel("time after the input step (ns)")
    ax2.set_ylabel(r"$\epsilon_d$")
    ax2.legend(loc="upper right")
    rep.figure(fig, "step", f"Step response to a 10 mV differential input step (the book's Figure 6.22): {r['ts'] * 1e9:.2f} ns to {100 * s.ed:g} % of the final value of {r['final'] * 1e3:.2f} mV in ngspice, with the small-signal analysis beside it.")

    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.4))
    ax1.loglog(f_n, v_n * 1e9, label="ngspice")
    ax1.loglog(an["fn"], an["onoise"] * 1e9, "--", label="small-signal analysis")
    ax1.set_ylabel("output noise (nV/√Hz)")
    band = f_n >= 1e6
    ax1.set_ylim(0.5 * v_n[band].min() * 1e9, 2 * v_n[band].max() * 1e9)
    ax1.legend(loc="lower left")
    f_an, v_an = fc.integrate_noise(an["fn"], an["onoise"], 1e6)
    ax2.semilogx(f_int, v_int * 1e6, label="ngspice")
    ax2.semilogx(f_an, v_an * 1e6, "--", label="small-signal analysis")
    ax2.axhline(s.vod_noise * 1e6, color="#c55a11", linestyle="-.", linewidth=0.9)
    ax2.set_ylabel("integrated noise (µV rms)")
    ax2.set_xlabel("frequency (Hz)")
    ax2.legend(loc="lower right")
    for ax in (ax1, ax2):
        ax.set_xlim(1e6, 1e11)
    rep.figure(fig, "noise", f"Output noise of the sized OTA (the book's Figure 6.23): spectrum and running integral from 1 MHz, {v_int[-1] * 1e6:.1f} µV rms in ngspice and {an['noise'] * 1e6:.1f} µV in the small-signal analysis.")

    book_rows = [
        ["Settling time to 0.1 % of a 10 mV step (ns)", f"{s.ts * 1e9:g}", BOOK["ts"] * 1e9, r["ts"] * 1e9],
        ["Final output step (mV)", "20", BOOK["step"] * 1e3, r["final"] * 1e3],
        ["Low-frequency loop gain L0", f"> {s.L0_min:g}", BOOK["L0"], lg["T0"]],
        ["Unity-gain frequency (MHz)", f"{s.fu1 / 1e6:.0f} (fu1)", BOOK["fu"] / 1e6, lg["fu"] / 1e6],
        ["Phase margin (°)", "", BOOK["pm"], lg["pm"]],
        ["Integrated output noise from 1 MHz (µV)", f"{s.vod_noise * 1e6:g}", BOOK["vn"] * 1e6, v_int[-1] * 1e6],
    ]
    rep.table(["Quantity", "Target", "Book (65 nm, SPICE)", "This design (ngspice)"], book_rows,
              caption="The three specifications (settling time, loop gain, noise) and the book's simulated results next to this design's: a different process and a different circuit, so the numbers differ; every target is met.",
              digits=4, align="lrrr")

    # ---- what the noise is made of ---------------------------------------------------------------------------------------
    src = fc.simulate_noise_sources("ex6_06_src", cfg, d)
    by = src["by_source"]
    totals = {role: math.sqrt(sum(v * v for (r_, _), v in by.items() if r_ == role)) for role in DEVICE_ROWS}
    rows = []
    for role in DEVICE_ROWS:
        rows.append([role, by.get((role, "idid"), 0.0) * 1e6, by.get((role, "flicker"), 0.0) * 1e6, by.get((role, "igig"), 0.0) * 1e6, totals[role] * 1e6])
    rows.append(["sum of the ten", math.sqrt(sum((by.get((role, "idid"), 0.0)) ** 2 for role in DEVICE_ROWS)) * 1e6,
                 math.sqrt(sum((by.get((role, "flicker"), 0.0)) ** 2 for role in DEVICE_ROWS)) * 1e6,
                 math.sqrt(sum((by.get((role, "igig"), 0.0)) ** 2 for role in DEVICE_ROWS)) * 1e6, src["total"] * 1e6])
    rep.table(["Device", "channel thermal (µV)", "flicker (µV)", "induced gate (µV)", "total (µV)"], rows,
              caption="ngspice's noise analysis source by source, both halves added in power (from 1 MHz to 100 GHz): what the output noise is made of. The drain-junction noise of the model is negligible and not listed.",
              digits=3, align="lrrrr")
    both = {role: math.hypot(by.get((role, "idid"), 0.0), by.get((role, "igig"), 0.0)) for role in DEVICE_ROWS}
    flicker_ng = math.sqrt(sum(by.get((role, "flicker"), 0.0) ** 2 for role in DEVICE_ROWS))
    flicker_an = math.sqrt(sum(v**2 for v in an["flicker_by_device"].values()))
    resid = {role: 100 * (both[role] / an["thermal_by_device"][role] - 1) for role in DEVICE_ROWS}
    worst_role = max(resid, key=lambda role: abs(resid[role]))
    rep.compare([(f"{role}: thermal noise (µV)", an["thermal_by_device"][role] * 1e6, both[role] * 1e6) for role in DEVICE_ROWS]
                + [("flicker noise of the ten devices (µV)", flicker_an * 1e6, flicker_ng * 1e6)],
                labels=("Tables' density, analysis", "ngspice: idid and igig in power"),
                caption=("The noise of each device from the tables' thermal density (STH) and flicker density (SFL) through the transfer function of the small-signal analysis, against ngspice's noise analysis, in which the channel's thermal noise is "
                         "two sources, idid (the channel current) and igig (the induced gate noise), added in power (both halves)."))

    bands = [(1e6, 1e8), (1e8, 1e9), (1e9, 1e10), (1e10, 1e11)]
    band_rows, band_power = [], []
    for k, (f1, f2) in enumerate(bands):
        sb = fc.simulate_noise_sources(f"ex6_06_band{k}", cfg, d, points=40, fstart=f1, fstop=f2)["by_source"]
        fb = np.logspace(math.log10(f1), math.log10(f2), 40 * int(round(math.log10(f2 / f1))) + 1)
        nb = fc.noise_model(dv, d["CF"], d["CS"], d["CL"], fb)
        diff = [100 * (math.hypot(sb.get((role, "idid"), 0.0), sb.get((role, "igig"), 0.0)) / fc.integrate_power(fb, nb["power_thermal"][role], fmin=f1) - 1) for role in DEVICE_ROWS]
        share = 100 * sum(fc.integrate_power(fb, v, fmin=f1) ** 2 for v in nb["power_by_device"].values()) / an["noise"] ** 2
        band_rows.append([f"{eng(f1, 'Hz')} to {eng(f2, 'Hz')}", *diff, share])
        band_power.append(share)
    rep.table(["Band", *[f"{role} (%)" for role in DEVICE_ROWS], "share of the noise power (%)"], band_rows,
              caption=("Where the thermal-noise differences of the table above come from: the same comparison in four bands (difference of ngspice's idid and igig in power from the analysis, and the band's share of the analysis's noise power). "
                       "M1, M2 and M5, whose sources are at a supply or the tail's virtual ground, agree to 1 % up to 10 GHz; M3 and M4, whose sources are the floating fold node and the node between M4 and M5, differ from 100 MHz on. "
                       f"The band above 10 GHz, where the differences are largest, carries {band_power[3]:.1f} % of the power."),
              digits=3, align="lrrrrrr")

    # ---- the output branch with ideal current sources, and the tail as a transistor -----------------------------------------
    lit_run = run_design("literal", cfg, lit_c["design"], s.ed)
    sinks = {}
    for key, c_x in (("std", c), ("literal", lit_c)):
        cdd4 = fc.predict(cfg, c_x["spec"], c_x["design"])["devices"]["M4"]["cdd"]
        sinks[key] = run_design(f"{key}_sinks", cfg, c_x["design"], s.ed, ideal_sinks=cdd4)
    std_run = {"lg": lg, "ts": r["ts"], "final": r["final"], "vn": v_int[-1]}
    ti = std_run
    tt = run_design("tail_transistor", cfg, d, s.ed, tail=tail_sizing)
    op_mt = fc.simulate_op("ex6_06_tail_op", cfg, d, tail=tail_sizing)
    op_ideal = op

    gm_ratio = dv["M1"]["gm"] / dv["M3"]["gm"]
    extra_power = totals["M3"] ** 2 + totals["M4"] ** 2
    three = math.sqrt(sum(totals[role] ** 2 for role in ("M1", "M2", "M5")))
    gmb_effect = (p["A0"] / (p["L0_650"] / p["beta_book"])) - 1  # exact output conductance and current division against (6.51) and (6.43)
    miller_effect = p["beta_lf"] / p["beta_book"] - 1
    rep.text(f"""
        **Loop gain.** {lg['T0']:.1f} in ngspice against {an['T0']:.1f} from the analysis ({100 * (lg['T0'] / an['T0'] - 1):+.1f} %). The book's (6.50) with (6.51) gives {bk['L0_650']:.1f} ({100 * (lg['T0'] / bk['L0_650'] - 1):+.0f} %) by two errors that nearly cancel: (6.51) leaves
        out the body transconductance of the cascodes (with gds3 in the current division it raises the gain from the gate to the output of the exact circuit by {100 * gmb_effect:.0f} %), and (6.46) with (6.47) takes the Miller gain of the fold node as gm1/gm3 = {gm_ratio:.2f}
        ({p['Ax_hf']:.2f} at the crossover with all the node's conductances) for the input capacitance at every frequency, while the plateau of the loop sees the gain of the whole OTA from the gate to the fold node ({p['Ax_lf']:.1f}), a larger input capacitance and a feedback factor {100 * -miller_effect:.0f} % lower ({p['beta_lf']:.3f} against {p['beta_book']:.3f}). The simplified (6.52) is {100 * (1 - bk['L0_652'] / lg['T0']):.0f} % below ngspice: it also assumes one gm/ID for all five
        transistors, and here M1 runs at {opt['gm_id1']:.1f} S/A while the others run at {s.gm_id_cas:g} S/A (gm1/gm3 = {gm_ratio:.2f}). The unity-gain frequency is {100 * (lg['fu'] / an['fu'] - 1):+.1f} % and the phase margin {lg['pm'] - an['pm']:+.1f}° from the analysis.
        **Settling.** The loop settles in {r['ts'] * 1e9:.2f} ns (an integration tolerance ten times tighter changes it by {'less than 0.01 %' if abs(ts_tight / r['ts'] - 1) < 1e-4 else format(100 * (ts_tight / r['ts'] - 1), '+.2f') + ' %'}), {100 * (r['ts'] / s.ts):.0f} % of the {s.ts * 1e9:.0f} ns target and {100 * (r['ts'] / BOOK['ts']):.0f} % of the book's result;
        the analysis gives {an['ts'] * 1e9:.2f} ns ({100 * (r['ts'] / an['ts'] - 1):+.1f} %). The speed-up against the one-pole {s.ts * 1e9:.0f} ns comes from the second pole, as Table 6.5 says, and the sizing ignores it, as the book's does; the two-pole loop of Table 6.5 with (6.38)
        and (6.42) predicts {bk['ts'] * 1e9:.2f} ns ({100 * (r['ts'] / bk['ts'] - 1):+.0f} %): it has one non-dominant pole and a constant feedback factor, while the loop has the pole-zero pair of the feedback factor's change between the plateau and the crossover and the zero of M1's gate-drain coupling.
        With ideal current sources of the same current (and M4's drain capacitance) in place of M4 and M5 it settles in {sinks['std']['ts'] * 1e9:.2f} ns ({100 * (sinks['std']['ts'] / r['ts'] - 1):+.1f} %): at L4,5 = {eng(pick['L45'], 'm')} the output branch costs no settling time; at {eng(lit_pick['L45'], 'm')} (the book-literal stack, below) it costs {100 * (lit_run['ts'] / sinks['literal']['ts'] - 1):.0f} %.
        **Noise.** {v_int[-1] * 1e6:.1f} µV against the {s.vod_noise * 1e6:.0f} µV target ({100 * (v_int[-1] / s.vod_noise - 1):+.1f} %) and {an['noise'] * 1e6:.1f} µV from the analysis. (6.53) with (6.54) gives {bk['vn'] * 1e6:.0f} µV ({100 * (v_int[-1] / bk['vn'] - 1):+.1f} %): it counts M1, M2 and M5 only
        (in ngspice these three give {three * 1e6:.0f} µV, and the cascodes M3 and M4 add {100 * extra_power / v_int[-1] ** 2:.0f} % of the noise power) and takes the noise bandwidth of a single-pole loop. The noise is thermal (flicker adds {100 * (flicker_ng / src['total']) ** 2:.0f} % of the power, from 1 MHz on),
        and M2 contributes the most ({totals['M2'] * 1e6:.0f} µV): its γ of {dv['M2']['gamma']:.2f} is twice that of the n-channel devices and it carries twice their current. Per device, the thermal noise of the analysis is within {max(abs(v) for v in resid.values()):.1f} % of ngspice's idid and igig added in power
        (the furthest is {worst_role}, {resid[worst_role]:+.1f} %, {100 * (totals[worst_role] / src['total']) ** 2:.1f} % of the noise power; it comes from the band between {eng(bands[1][0], 'Hz')} and {eng(bands[2][1], 'Hz')}, see the band table); with idid alone ngspice is up to {100 * (1 - min(by[(role, 'idid')] / an['thermal_by_device'][role] for role in DEVICE_ROWS)):.0f} % below the tables' thermal noise, and the induced gate noise is the difference.
    """)

    rep.heading("The output branch and the tail")
    rep.table(["Circuit", "L0", "fu (MHz)", "PM (°)", "ts (ns)", "noise (µV)"],
              [["this design (L4,5 = %s): M4, M5 as transistors" % eng(pick["L45"], "m"), lg["T0"], lg["fu"] / 1e6, lg["pm"], r["ts"] * 1e9, v_int[-1] * 1e6],
               ["this design: M4, M5 as ideal current sources", sinks["std"]["lg"]["T0"], sinks["std"]["lg"]["fu"] / 1e6, sinks["std"]["lg"]["pm"], sinks["std"]["ts"] * 1e9, sinks["std"]["vn"] * 1e6],
               [f"book-literal stack (L4,5 = {eng(lit_pick['L45'], 'm')}): M4, M5 as transistors", lit_run["lg"]["T0"], lit_run["lg"]["fu"] / 1e6, lit_run["lg"]["pm"], lit_run["ts"] * 1e9, lit_run["vn"] * 1e6],
               ["book-literal stack: M4, M5 as ideal current sources", sinks["literal"]["lg"]["T0"], sinks["literal"]["lg"]["fu"] / 1e6, sinks["literal"]["lg"]["pm"], sinks["literal"]["ts"] * 1e9, sinks["literal"]["vn"] * 1e6]],
              caption="What the output cascode and source cost: M4 and M5 replaced by ideal current sources of the same current, with the drain capacitance of M4 left at the output (a diagnostic, not a design; the ideal sources are noiseless, so the noise column of those rows lacks M4 and M5).",
              digits=4, align="lrrrrr")
    rep.table(["Tail", "supply current (µA)", "VDS of the tail (V)", "L0", "fu (MHz)", "PM (°)", "ts (ns)", "noise (µV)"],
              [["ideal current source (the book's test bench)", -op_ideal["i(vdd)"] * 1e6, op_ideal["v(tail)"], ti["lg"]["T0"], ti["lg"]["fu"] / 1e6, ti["lg"]["pm"], ti["ts"] * 1e9, ti["vn"] * 1e6],
               [f"LV n-channel transistor, {tail_sizing['W'] * 1e6:.0f}/{tail_sizing['L'] * 1e6:.2f} µm", -op_mt["i(vdd)"] * 1e6, op_mt["v(tail)"], tt["lg"]["T0"], tt["lg"]["fu"] / 1e6, tt["lg"]["pm"], tt["ts"] * 1e9, tt["vn"] * 1e6]],
              caption=f"The sized OTA with the tail current source and with the tail as the LV n-channel transistor of the device choice, its gate on an ideal bias voltage of {tail_sizing['vgs']:.3f} V.",
              digits=4, align="lrrrrrrr")
    rep.text(f"""
        **The tail transistor changes nothing in the differential response** (loop gain {100 * (tt['lg']['T0'] / ti['lg']['T0'] - 1):+.1f} %, unity-gain frequency {100 * (tt['lg']['fu'] / ti['lg']['fu'] - 1):+.1f} %, settling {100 * (tt['ts'] / ti['ts'] - 1):+.1f} %, noise {100 * (tt['vn'] / ti['vn'] - 1):+.1f} %):
        the tail node is a virtual ground for a differential signal, so its conductance ({eng(op_mt['mt_gds'], 'S')}, gm/gds = {op_mt['mt_gm'] / op_mt['mt_gds']:.0f}) enters only the common-mode response, which the ideal CMFB of this bench does not exercise. The transistor carries {eng(op_mt['mt_id'], 'A')}
        (design {eng(2 * opt['ID1'], 'A')}) at VDS = {op_mt['mt_vds']:.3f} V and VDSAT = {op_mt['mt_vdsat']:.3f} V, saturated with {1e3 * (op_mt['mt_vds'] - op_mt['mt_vdsat']):.0f} mV to spare. **The output cascode and source** cost
        {100 * (r['ts'] / sinks['std']['ts'] - 1):.1f} % of the settling time here and {100 * (lit_run['ts'] / sinks['literal']['ts'] - 1):.0f} % for the book-literal stack, whose {eng(lit_pick['L45'], 'm')}-long n-channel pair loads the loop more: the node between M4 and M5 has its pole at (gm4 + gmb4)/(2π (Css4 + Cdd5)) =
        {eng(fy_std, 'Hz')} ({fy_std / s.fu1:.1f} fu1) here and at {eng(fy_lit, 'Hz')} ({fy_lit / s.fu1:.1f} fu1) for the book-literal stack.
    """)

    # ---- the variants in simulation: the RF layouts, the closed forms' stacks, and the settling margin --------------------------------
    rep.heading("The variants in simulation")
    variants = {STANDARD: {"c": c, **std_run, "area": fc.area(d) / 1e-12}}
    for role in fc.ALL_ROLES:
        cfg_v = cfg.rf(role)
        c_v = fc.choose(cfg_v, s0, L1=c["L1"])
        variants[f"RF layout of {role} only"] = {"c": c_v, **run_design(f"rf_{role.lower()}", cfg_v, c_v["design"], s.ed), "area": fc.area(c_v["design"]) / 1e-12}
    cfg_all = cfg.rf()
    c_all = fc.choose(cfg_all, s0, L1=c["L1"])
    variants["RF layout of all five"] = {"c": c_all, **run_design("rf_all", cfg_all, c_all["design"], s.ed), "area": fc.area(c_all["design"]) / 1e-12}
    variants[CLOSED] = {"c": tab_c, **run_design("closed", cfg, tab_c["design"], s.ed), "area": fc.area(tab_c["design"]) / 1e-12}
    variants[LITERAL] = {"c": lit_c, **lit_run, "area": fc.area(lit_c["design"]) / 1e-12}
    # the settling margin: the fu1 at which the analysis settles in the specified time
    ts_spec = s0.ts / (an["ts"] / s0.ts)
    for _ in range(8):
        c_m = fc.choose(cfg, dataclasses.replace(s0, ts=ts_spec))
        an_m = fc.analyze(c_m["spec"], c_m["design"], fc.predict(cfg, c_m["spec"], c_m["design"])["devices"])
        if abs(an_m["ts"] / s0.ts - 1) < 0.005:
            break
        ts_spec *= s0.ts / an_m["ts"]
    variants[MARGIN] = {"c": c_m, **run_design("margin", cfg, c_m["design"], s.ed), "area": fc.area(c_m["design"]) / 1e-12}
    std_v = variants[STANDARD]
    table = []
    for name, v in variants.items():
        o_v, pk_v = v["c"]["opt"], v["c"]["pick"]
        table.append([name, v["c"]["L1"] * 1e6, pk_v["L23"] * 1e6, pk_v["L45"] * 1e6, o_v["ID1"] * 1e6, v["lg"]["T0"], v["lg"]["fu"] / 1e6, v["lg"]["pm"], v["ts"] * 1e9, v["vn"] * 1e6, v["area"]])
    rep.table(["Design", "L1 (µm)", "L2,3 (µm)", "L4,5 (µm)", "ID1 (µA)", "L0", "fu (MHz)", "PM (°)", "ts (ns)", "noise (µV)", "area (µm²)"], table,
              caption=(f"Variants of the sized circuit in simulation, each sized by the whole flow of Examples 6.4 to 6.6 (lengths, input pair, widths) for {s.vod_noise * 1e6:g} µV of noise by the analysis: RF layout of one role at a time and of all five, the stacks that the book's closed forms "
                       f"(6.52) and (6.38) pick (κ from the tables, the book's κ = {fc.BOOK_KAPPA:g}), and the loop sized so that the analysis settles in {s.ts * 1e9:g} ns (fu1 = {eng(c_m['spec'].fu1, 'Hz')} instead of {eng(s.fu1, 'Hz')}). The specifications are L0 > {s.L0_min:g}, ts ≤ {s.ts * 1e9:g} ns and {s.vod_noise * 1e6:g} µV of noise."),
              digits=4, align="lrrrrrrrrrr")
    swaps = {role: variants[f"RF layout of {role} only"] for role in fc.ALL_ROLES}
    corrected = {role: v["c"]["opt"]["ID1"] * (v["vn"] / s.vod_noise) ** 2 for role, v in swaps.items()}
    ref_corr = opt["ID1"] * (v_int[-1] / s.vod_noise) ** 2
    paper_best = min(swaps, key=lambda role: swaps[role]["c"]["opt"]["ID1"])
    all_v, lit_v, tab_v, mar_v = variants["RF layout of all five"], variants[LITERAL], variants[CLOSED], variants[MARGIN]
    rep.text(f"""
        **Standard or RF.** In the analysis the RF layout of {paper_best} alone needs {100 * (swaps[paper_best]['c']['opt']['ID1'] / opt['ID1'] - 1):+.1f} % current; the other swaps change it by
        {', '.join(f"{role} {100 * (v['c']['opt']['ID1'] / opt['ID1'] - 1):+.1f} %" for role, v in swaps.items() if role != paper_best)}, and all five RF by {100 * (all_v['c']['opt']['ID1'] / opt['ID1'] - 1):+.1f} %. Simulated, the RF M3 design
        has {swaps[paper_best]['vn'] * 1e6:.0f} µV of noise ({100 * (swaps[paper_best]['vn'] / s.vod_noise - 1):+.1f} % over the specification, against {100 * (v_int[-1] / s.vod_noise - 1):+.1f} % for the standard design): the RF model's own resistors add noise that the tables do not hold, and the current for {s.vod_noise * 1e6:g} µV is {corrected[paper_best] * 1e6:.1f} µA
        against {ref_corr * 1e6:.1f} µA ({100 * (corrected[paper_best] / ref_corr - 1):+.1f} %). At the specified noise no swap beats the standard devices, which are kept (the decision of Example 6.4, with its ngspice noise measure, is confirmed by the full simulation: loop gain, settling and noise are in the table).
        **The stacks of the closed forms.** With κ from the tables (6.52) and (6.38) pick L2,3 = {eng(tab_c['pick']['L23'], 'm')} and L4,5 = {eng(tab_c['pick']['L45'], 'm')}: the circuit needs {100 * (tab_v['c']['opt']['ID1'] / opt['ID1'] - 1):+.1f} % current and has L0 = {tab_v['lg']['T0']:.0f}, which is {100 * (tab_v['lg']['T0'] / s.L0_min - 1):.0f} % above the specification
        (the closed form put it at {tab_c['pick']['first_scan']['L0_652']:.0f}); with the book's κ = {fc.BOOK_KAPPA:g} the pair is {eng(lit_pick['L23'], 'm')} and {eng(lit_pick['L45'], 'm')}, {100 * (lit_v['c']['opt']['ID1'] / opt['ID1'] - 1):+.0f} % current, {lit_v['area'] / std_v['area']:.1f} times the gate area, {lit_v['ts'] * 1e9:.2f} ns of settling and L0 = {lit_v['lg']['T0']:.0f}.
        **The settling margin.** The sizing rule (6.11) gives the loop the unity-gain frequency of a one-pole loop that settles in {s.ts * 1e9:g} ns, and the real loop settles in {r['ts'] * 1e9:.2f} ns. Sized so that the analysis settles in {s.ts * 1e9:g} ns the loop needs fu1 = {eng(c_m['spec'].fu1, 'Hz')} and {mar_v['c']['opt']['ID1'] * 1e6:.1f} µA
        ({100 * (mar_v['c']['opt']['ID1'] / opt['ID1'] - 1):+.0f} %), and ngspice gives {mar_v['ts'] * 1e9:.2f} ns, L0 = {mar_v['lg']['T0']:.0f}, {mar_v['vn'] * 1e6:.0f} µV: that is what the book's rule leaves unused; the design of this example keeps the rule, as the book does.
    """)

    # ---- differences -------------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"Every specification is met in simulation: settling {r['ts'] * 1e9:.2f} ns against {s.ts * 1e9:.0f} ns, L0 {lg['T0']:.0f} against {s.L0_min:g}, noise {v_int[-1] * 1e6:.0f} µV against {s.vod_noise * 1e6:.0f} µV. The book's circuit settles in {BOOK['ts'] * 1e9:.2f} ns, with L0 {BOOK['L0']:.0f}, fu {eng(BOOK['fu'], 'Hz')} and {BOOK['vn'] * 1e6:.0f} µV.",
        f"The loop gain is {lg['T0']:.0f} against the book's {BOOK['L0']:.0f}: the lengths follow from the small-signal analysis (L2,3 = {eng(pick['L23'], 'm')}, L4,5 = {eng(pick['L45'], 'm')}), which puts L0 at the specification's margin, and (6.52), which both flows would use, is {100 * (1 - bk['L0_652'] / lg['T0']):.0f} % low here.",
        f"The supply current is {eng(4 * opt['ID1'], 'A')} against {eng(4 * BOOK['ID1'], 'A')} for the book's ID1 of {eng(BOOK['ID1'], 'A')}, for a similar input transconductance ({eng(opt['gm1'], 'S')} here, {eng(BOOK['gm_id1'] * BOOK['ID1'], 'S')} in the book): the input pair of this process keeps a high fT deeper into weak inversion ({eng(opt['fT1'], 'Hz')} at {opt['gm_id1']:.1f} S/A and {eng(c['L1'], 'm')}, against the book's {eng(BOOK['fT1'], 'Hz')} at {BOOK['gm_id1']} S/A and 200 nm), so the optimum sits at a higher gm/ID and the same transconductance costs less current. The noisier p-channel devices push the other way (α of {p['alpha_tables_gm']:.1f} against the book's {BOOK['alpha']}).",
        f"The device types and lengths differ for the reasons of Examples 6.4 and 6.5 (n-channel input pair, p-channel M2 and M3, L1 = {eng(c['L1'], 'm')}), and the capacitances follow from the resulting CLtot and β.",
        "The common-mode feedback and the bias voltages are ideal, as in the book; a transistor-level CMFB and bias network would add their own poles and noise. The tail is checked as a transistor. The noise integral starts at 1 MHz, the band of the book's Figure 6.23.",
    ])
    rep.value("W", {role: d["devices"][role]["W"] for role in DEVICE_ROWS}, "m")
    rep.value("L", {role: d["devices"][role]["L"] for role in DEVICE_ROWS}, "m")
    rep.value("CF", d["CF"], "F")
    rep.value("CS", d["CS"], "F")
    rep.value("CL", d["CL"], "F")
    rep.value("L0_sim", lg["T0"])
    rep.value("fu_sim", lg["fu"], "Hz")
    rep.value("pm_sim", lg["pm"], "deg")
    rep.value("ts_sim", r["ts"], "s")
    rep.value("vn_sim", v_int[-1], "V")
    rep.value("area", area_m2, "m^2")
    rep.value("supply_current", 4 * opt["ID1"], "A")
    rep.summary("folded-cascode OTA: sizing and SPICE validation",
                f"M1 {eng(d['devices']['M1']['W'], 'm')}/{eng(c['L1'], 'm')}, M2 = M3 {eng(d['devices']['M2']['W'], 'm')}/{eng(pick['L23'], 'm')}, M4 = M5 {eng(d['devices']['M4']['W'], 'm')}/{eng(pick['L45'], 'm')}, tail {eng(tail_sizing['W'], 'm')}/{eng(tail_sizing['L'], 'm')}; "
                f"CF = {eng(d['CF'], 'F')}, CS = {eng(d['CS'], 'F')}, CL = {eng(d['CL'], 'F')}; supply {eng(4 * opt['ID1'], 'A')}; simulated L0 = {lg['T0']:.0f}, fu = {eng(lg['fu'], 'Hz')}, PM = {lg['pm']:.1f}°, ts = {r['ts'] * 1e9:.2f} ns, noise {v_int[-1] * 1e6:.0f} µV",
                devices=["sg13_lv_nmos (M1, M4, M5, tail)", "sg13_lv_pmos (M2, M3)"])
    rep.save()


if __name__ == "__main__":
    main()
