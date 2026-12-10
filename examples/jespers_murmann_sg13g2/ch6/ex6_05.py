"""Example 6.5: optimization of the folded-cascode OTA (Figures 6.18 and 6.19).

Book: find the inversion level of the input pair of the folded-cascode OTA for the least current, with the stack of
Example 6.4, ts = 5 ns to 0.1 %, 400 uV rms of differential output noise, G = 2, FO = 0.5, input lengths of 100 to 400 nm,
gamma = 0.7 for all transistors and self-loading accounted for. (65 nm, L1 = 200 nm: fu1 = 220 MHz, fp2/fu1 = 6.6, PM = 81 deg,
gm/ID1 = 18.7 S/A, ID1 = 163 uA, beta/betamax = 0.728, CLtot = 508 fF, Cself/CLtot = 0.23, fT1 = 2.5 GHz = 11 fu1.)

The design curve uses the current division and the Miller gain of the fold node with all its conductances (`fold_division`), and
the noise factor that makes the small-signal analysis of the sized circuit have the specified noise (`Spec.noise_scale`).
"""

import dataclasses
import math

import numpy as np

import _folded_cascode as fc
from bookkit import Report, eng, figure

BOOK = {"fu1": 220e6, "ratio": 6.6, "pm": 81.0, "L1": 0.2e-6, "gm_id1": 18.7, "ID1": 163e-6, "beta_rel": 0.728, "cltot": 508e-15,
        "rself": 0.23, "fT1": 2.5e9, "fT1_over_fu1": 11.0}
G_SWEEP = np.arange(3.0, 27.0001, 0.01)  # the book's gm/ID axis of the first pass
BOOK_LENGTHS = (0.13e-6, 0.2e-6, 0.3e-6, 0.4e-6)  # the book's 100, 200, 300 and 400 nm, the first one at the shortest length of the device
COLORS = ["#1f4e79", "#7f7f7f", "#c55a11", "#548235", "#7030a0"]
STYLES = [("-", 2.4), ("-", 1.2), ("--", 1.4), ("-.", 1.4), (":", 1.6)]


def sim_params(op, role, side="a"):
    """Small-signal parameters of one device from ngspice's operating point, as `fc.loop_quantities` takes them."""
    name = f"{role.lower()}{side}"
    return {k: op[f"{name}_{k}"] for k in ("gm", "gds", "gmb", "cgg", "cgd", "cdd", "css")}


def candidate_row(cfg_, s, o, gm_id_cas, Lcas):
    d = fc.size(cfg_, s, o, gm_id_cas, Lcas)
    return {"L1 (µm)": o["L1"] * 1e6, "gm/ID1 (S/A)": o["gm_id1"], "ID1 (µA)": o["ID1"] * 1e6, "β/βmax": o["beta"] / s.beta_max,
            "CLtot (fF)": o["cltot"] * 1e15, "Cself/CLtot": o["cself_over_cltot"], "fT1 (GHz)": o["fT1"] / 1e9, "fT1/fu1": o["fT1"] / s.fu1,
            "W1 (µm)": d["devices"]["M1"]["W"] * 1e6}


NO_DESIGN = {"L1 (µm)": float("nan"), "gm/ID1 (S/A)": float("nan"), "ID1 (µA)": float("nan"), "β/βmax": float("nan"), "CLtot (fF)": float("nan"),
             "Cself/CLtot": float("nan"), "fT1 (GHz)": float("nan"), "fT1/fu1": float("nan"), "W1 (µm)": float("nan")}


def main():
    rep = Report("6.5", "Optimization of the folded-cascode OTA", pages="352-357")
    s0 = fc.Spec()
    cfg = fc.CHOSEN
    c = fc.choose(cfg, s0)
    s = c["spec"]  # with the noise factor of the design curve that the final design settled on
    pick, gm_id_cas, Lcas = c["pick"], c["gm_id_cas"], c["Lcas"]
    L1, opt = c["L1"], c["opt"]
    by_L1 = {x: fc.optimize(cfg, s, x, gm_id_cas, Lcas, iterations=40) for x in fc.M1_LENGTHS}  # the same noise factor for every input length
    ratio = pick["ratio"]
    Q, x_u, pm = (float(v) for v in fc.pole_ratio_metrics(ratio))
    book_ratio = BOOK["ratio"]
    ts_two = fc.settling_two_pole(ratio, s.ed) / (2 * math.pi * s.fu1)

    rep.text(f"""
        Book: with the output branch of Example 6.4 fixed, find the inversion level of the input pair M1 that needs the least current for a settling time of {eng(s.ts, 's')} to {100 * s.ed:g} %,
        {eng(s.vod_noise, 'V')}rms of integrated differential output noise, G = {s.G:g} and FO = CL/CS = {s.FO:g}. First the unity-gain frequency of the loop and the phase margin that the pole of Example 6.4
        leaves, then a two-dimensional search over the feedback factor β and the inversion level (gm/ID)1 for input lengths of 100, 200, 300 and 400 nm, with γ = 0.7 for all devices and the self-loading of the output
        taken into account by iteration. In the book's 65 nm process (L1 = {eng(BOOK['L1'], 'm')}): fu1 = {eng(BOOK['fu1'], 'Hz')}, fp2/fu1 = {book_ratio:g}, a phase margin of about {BOOK['pm']:.0f}°, and finally
        (gm/ID)1 = {BOOK['gm_id1']:g} S/A, ID1 = {eng(BOOK['ID1'], 'A')}, β/βmax = {BOOK['beta_rel']}, CLtot = {eng(BOOK['cltot'], 'F')}, Cself/CLtot = {BOOK['rself']} and fT1 about {eng(BOOK['fT1'], 'Hz')} ({BOOK['fT1_over_fu1']:.0f} fu1).
    """)
    rep.text(f"""
        **Required unity-gain frequency.** The first-order estimate (6.11), fu1 = ln(1/εd)/(2π ts), gives {eng(s.fu1, 'Hz')} (the book: {eng(BOOK['fu1'], 'Hz')}). The stack of Example 6.4 has its pole at fp2 = {eng(pick['fp2'], 'Hz')},
        so fp2/fu1 = {ratio:.2f} (the book: {book_ratio:g}); Table 6.4's two-pole loop then has Q = {Q:.2f}, ωu/ωu1 = {x_u:.3f} and a phase margin of {pm:.0f}° (the book: about {BOOK['pm']:.0f}°). The ratio is above 4, so the loop does not
        overshoot. The second pole also speeds the response up: the two-pole loop of Section 6.2.1 with this fu1 reaches {eng(ts_two, 's')} to {100 * s.ed:g} % (Table 6.5), {100 * (1 - ts_two / s.ts):.0f} % under the {eng(s.ts, 's')} that (6.11) asks for with a single pole; the sizing ignores that margin, as the book does (its simulation settles in 4.39 ns).
    """)

    # ---- device choice -------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rows = {}
    ref = opt["ID1"]
    chosen_label = f"sg13_lv_nmos, L = {L1 * 1e6:.2f} µm"
    shown = sorted(set(BOOK_LENGTHS) | {L1})  # the book's lengths and the one with the least current
    for length in shown:
        o = by_L1[length]
        label = f"sg13_lv_nmos, L = {length * 1e6:.2f} µm"
        if not o["feasible"]:
            rows[label] = {**NO_DESIGN, "L1 (µm)": length * 1e6, "verdict": "no self-consistent design"}
            continue
        row = candidate_row(cfg, s, o, gm_id_cas, Lcas)
        if label == chosen_label:
            row["verdict"] = "least current"
        else:
            row["verdict"] = f"+{100 * (o['ID1'] / ref - 1):.1f} % current" + (" (the book's length)" if abs(length - BOOK["L1"]) < 1e-9 else "")
        rows[label] = row
    rf_cfg = fc.Config("n-input", "sg13_lv_rf_nmos", "sg13_lv_pmos", "sg13_lv_nmos")
    for length in sorted({fc.M1_LENGTHS[0], L1}):
        o = fc.optimize(rf_cfg, s, length, gm_id_cas, Lcas, iterations=40)
        label = f"sg13_lv_rf_nmos, L = {length * 1e6:.2f} µm"
        row = candidate_row(rf_cfg, s, o, gm_id_cas, Lcas)
        row["verdict"] = f"+{100 * (o['ID1'] / ref - 1):.1f} % current: RF layout, larger Cgg and drain capacitance, lower fT1"
        rows[label] = row
    # the other polarity and the 3.3 V devices, each with the output branch that its own Example 6.4 gives
    others = (("sg13_lv_pmos (p-input, LV)", fc.Config("p-input", "sg13_lv_pmos", "sg13_lv_nmos", "sg13_lv_pmos")),
              ("sg13_hv_nmos (n-input, 3.3 V)", fc.Config("n-input", "sg13_hv_nmos", "sg13_hv_pmos", "sg13_hv_nmos")),
              ("sg13_hv_pmos (p-input, 3.3 V)", fc.Config("p-input", "sg13_hv_pmos", "sg13_hv_nmos", "sg13_hv_pmos")))
    other_notes = {}
    for name, c_other in others:
        L1_o = float(c_other.device("M1").L[0]) if c_other.vdd != 1.2 else L1
        flow = "exact" if c_other.vdd == 1.2 or c_other.n_input else "book"  # the 3.3 V p-channel input pair has no design the exact analysis can use
        _, pk, o_other = fc.stack_choice(c_other, s0, L1_o, flow=flow)
        g_o, L_o = fc.stack(s0, pk["L23"], pk["L45"])
        o = fc.optimize(c_other, dataclasses.replace(s0, noise_scale=pk["nu"]), L1_o, g_o, L_o, iterations=40)
        label = f"{name}, L = {L1_o * 1e6:.2f} µm"
        ratio_o = pk["ratio"] if flow == "exact" else pk["ratio_book"]
        pm_o = float(fc.pole_ratio_metrics(ratio_o)[2])
        other_notes[name] = (pk, o)
        if o["feasible"]:
            row = candidate_row(c_other, s0, o, g_o, L_o)
            row["verdict"] = (f"stack fails the pole limit: fp2/fu1 = {ratio_o:.2f} ({pm_o:.0f}° from Table 6.4); " if ratio_o < s.ratio_min else "") \
                + ("needs 3.3 V; " if c_other.vdd != 1.2 else "") + f"{o['ID1'] / ref:.2f} × the current"
        else:
            edge = fc.edge_current(c_other, s0, pk)
            row = {**NO_DESIGN, "L1 (µm)": L1_o * 1e6, "ID1 (µA)": edge * 1e6}
            row["verdict"] = (f"needs 3.3 V; by the closed forms the stack meets the pole limit (fp2/fu1 = {ratio_o:.1f}), but the input pair's self-consistent designs end at the current shown "
                              f"({edge / ref:.1f} × the chosen design's), where the curve is still falling: no optimum")
        rows[label] = row
    rep.candidates(rows, chosen_label, digits=4,
                   caption=(f"Input pair M1 for the least current at ts = {eng(s.ts, 's')} and {eng(s.vod_noise, 'V')}rms: the minimum of the self-consistent design curve after the self-loading iteration. "
                            f"The LV n-channel rows and the RF rows use the output branch of Example 6.4 (L2,3 = {eng(pick['L23'], 'm')}, L4,5 = {eng(pick['L45'], 'm')}); the other rows use the branch that Example 6.4 gives their own polarity; "
                            f"M1 of 3.3 V devices is evaluated at that supply and its shortest length. The book's 100 nm becomes the shortest length of the device, 0.13 µm."))
    vt1 = float(cfg.look("M1", "VT", GM_ID=opt["gm_id1"], L=L1))
    vgs1 = float(cfg.vgs("M1", GM_ID=opt["gm_id1"], L=L1))
    o02 = by_L1[0.2e-6]
    shorter = by_L1[fc.M1_LENGTHS[0]]
    rep.text(f"""
        **The input pair is the LV n-channel device at L = {eng(L1, 'm')}.** The current of the self-consistent design is flat within {100 * (o02['ID1'] / ref - 1):.0f} % from {eng(fc.M1_LENGTHS[0], 'm')} to 200 nm and has its shallow
        minimum at {eng(L1, 'm')} (Figure 6.5-3): the shortest length costs {100 * (shorter['ID1'] / ref - 1):+.1f} %, the book's 200 nm {100 * (o02['ID1'] / ref - 1):+.1f} %, and from there the current climbs steeply, {100 * (by_L1[0.3e-6]['ID1'] / ref - 1):+.0f} % at 0.3 µm
        and {100 * (by_L1[0.4e-6]['ID1'] / ref - 1):+.0f} % at 0.4 µm, because a longer M1 has more gate capacitance, which lowers β at the same transconductance, and its drain capacitance loads the fold node. The book keeps 200 nm
        because its curve flattens there; the minimum of the IHP device is at {eng(L1, 'm')}, a length of the tables, so that is the choice. The pair sits at (gm/ID)1 = {opt['gm_id1']:.1f} S/A, just below threshold
        (VGS = {vgs1:.3f} V, VT = {vt1:.3f} V), where the transit frequency is {eng(opt['fT1'], 'Hz')} ({opt['fT1'] / s.fu1:.0f} fu1). The RF variant of the same device needs more current, as in Example 6.4. A p-channel input pair would need the output
        branch of the book's polarity, which fails the pole limit; the 3.3 V devices are slower still (see the table).
    """)

    # ---- design: the two-dimensional search (Figure 6.18) ----------------------------------------------------------------
    rep.heading("Design")
    b = {r: fc.branch(cfg, r, gm_id_cas[r], Lcas[r]) for r in fc.ROLES}
    first = {}
    for length in shown:
        in1 = fc.input_pair(cfg, length, G_SWEEP)
        curve = fc.design_curve(s, G_SWEEP, in1, gm_id_cas, b, 0.0)
        # the self-loading that the design at each gm/ID would have (the book's Figure 6.18b)
        cself_curve = curve["ID1"] * (gm_id_cas["M3"] * b["M3"]["cdd_gm"] + gm_id_cas["M4"] * b["M4"]["cdd_gm"])
        first[length] = {"curve": curve, "cself_over_cltot": cself_curve / (curve["cltot"] + cself_curve), "m": fc.interior_minimum(curve["ID1"])}
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.4))
    for (length, f), (style, width), color in zip(first.items(), STYLES, COLORS):
        label = f"{length * 1e9:.0f} nm"
        ax1.plot(G_SWEEP, f["curve"]["ID1"] * 1e6, style, linewidth=width, color=color, label=label)
        ax2.plot(G_SWEEP, f["cself_over_cltot"], style, linewidth=width, color=color, label=label)
        if f["m"] is not None:
            ax1.plot(G_SWEEP[f["m"]], f["curve"]["ID1"][f["m"]] * 1e6, "o", color=color, markerfacecolor="none", markersize=7)
    ax1.set_ylim(0, 600)
    ax2.set_ylim(0, 0.7)
    ax1.set_xlim(5, 27)
    ax2.set_xlim(5, 27)
    ax1.set_ylabel(r"$I_{D1}$ (µA)")
    ax2.set_ylabel(r"$C_{self}/C_{Ltot}$")
    for ax in (ax1, ax2):
        ax.set_xlabel(r"$(g_m/I_D)_1$ (S/A)")
    ax1.legend(loc="upper center", ncol=2)
    rep.figure(fig, "fig6_18", "Cf. the book's Figure 6.18: first pass of the search (no self-loading assumed): (a) drain current of the self-consistent designs against the inversion level of M1 for the channel lengths of the candidate table (the book's four and the one with the least current), "
                               "circles at the minima; (b) the self-loading capacitance that each design would have, relative to its CLtot.")

    # ---- design: the self-loading iteration (Figure 6.19) -----------------------------------------------------------------
    hist = opt["history"][:6]
    iteration = np.arange(1, len(hist) + 1)
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.6))
    ax1.plot(iteration, [h["cself"] / h["cltot"] for h in hist], "k-o", markerfacecolor="none", markersize=7)
    ax2.plot(iteration, [h["ID1"] * 1e6 for h in hist], "k-o", markerfacecolor="none", markersize=7)
    o_alt = by_L1[0.2e-6]
    ax1.plot(iteration, [h["cself"] / h["cltot"] for h in o_alt["history"][:6]], "-s", color="#c55a11", markerfacecolor="none", markersize=6, linewidth=1, label="L1 = 200 nm")
    ax2.plot(iteration, [h["ID1"] * 1e6 for h in o_alt["history"][:6]], "-s", color="#c55a11", markerfacecolor="none", markersize=6, linewidth=1, label="L1 = 200 nm")
    ax1.plot([], [], "k-o", markerfacecolor="none", label=f"L1 = {L1 * 1e9:.0f} nm")
    ax2.set_ylim(0, 1.15 * max(h["ID1"] for h in hist) * 1e6)
    ax1.set_ylim(0, 0.4)
    ax1.set_ylabel(r"$C_{self}/C_{Ltot}$")
    ax2.set_ylabel(r"$I_{D1}$ (µA)")
    ax1.legend(loc="lower right")
    for ax in (ax1, ax2):
        ax.set_xlabel("iteration")
        ax.set_xticks(iteration)
    rep.figure(fig, "fig6_19", "Cf. the book's Figure 6.19: (a) self-loading assumed at the start of each pass (the first pass assumes none), relative to the CLtot that pass finds; (b) minimum current of each pass. "
                               "The chosen input length and, for comparison, 200 nm.")

    # ---- design: the length of M1 -----------------------------------------------------------------------------------------
    scan_L1 = np.concatenate((np.arange(0.13, 0.30, 0.01), np.arange(0.30, 0.451, 0.025))) * 1e-6
    scan_o = [fc.optimize(cfg, s, float(x), gm_id_cas, Lcas, iterations=60) for x in scan_L1]
    fig, (ax1, ax2) = figure(1, 2, size=(8.4, 3.4))
    ok = [o for o in scan_o if o["feasible"]]
    ax1.plot([o["L1"] * 1e6 for o in ok], [o["ID1"] * 1e6 for o in ok], "-", color="#1f4e79")
    ax1.plot([x * 1e6 for x in fc.M1_LENGTHS], [by_L1[x]["ID1"] * 1e6 for x in fc.M1_LENGTHS], "o", color="#1f4e79", markerfacecolor="none")
    ax1.plot(L1 * 1e6, by_L1[L1]["ID1"] * 1e6, "o", color="#c55a11", markersize=9, markerfacecolor="none", markeredgewidth=1.6)
    ax2.plot([o["L1"] * 1e6 for o in ok], [o["gm_id1"] for o in ok], "-", color="#548235", label=r"$(g_m/I_D)_1$ (S/A)")
    ax2.plot([o["L1"] * 1e6 for o in ok], [o["beta"] / s.beta_max * 10 for o in ok], "--", color="#c55a11", label=r"$10\,\beta/\beta_{max}$")
    ax1.set_xlabel(r"$L_1$ (µm)")
    ax2.set_xlabel(r"$L_1$ (µm)")
    ax1.set_ylabel(r"$I_{D1}$ at the minimum (µA)")
    ax2.legend(loc="center right")
    rep.figure(fig, "l1", "Minimum drain current after the self-loading iteration (a) and the inversion level and feedback factor at that minimum (b) against the length of M1; small circles: the lengths of the tables, the large one the minimum.")

    # ---- the book's flow, step by step ----------------------------------------------------------------------------------------
    in1 = fc.input_pair(cfg, L1, G_SWEEP)
    sweep_gm, sweep_id, sweep_beta = fc.design_curve_sweep(s, G_SWEEP, in1, gm_id_cas, b, cself=opt["cself"])
    int(np.nanargmin(sweep_id))
    s07 = dataclasses.replace(s0, gamma=0.7)
    o07 = fc.optimize(cfg, s07, L1, gm_id_cas, Lcas, iterations=40)
    vn07 = fc.model_noise(cfg, s, fc.size(cfg, s07, o07, gm_id_cas, Lcas))  # the analysis's noise of the circuit sized with gamma = 0.7 (tables' gamma in the devices)
    p_design = fc.predict(cfg, s, c["design"])
    alpha_design = p_design["alpha_tables_gm"]
    vn_design = fc.model_noise(cfg, s, c["design"])
    lit = fc.choose(cfg, s0, flow="book", kappa=fc.BOOK_KAPPA)
    o_lit = lit["opt"]
    vn_lit = fc.model_noise(cfg, lit["spec"], lit["design"])
    vn02 = fc.model_noise(cfg, s, fc.size(cfg, s, o02, gm_id_cas, Lcas))
    s_slew = dataclasses.replace(s, vod_step=0.8)
    sw_gm, sw_id, sw_beta = fc.design_curve_sweep(s_slew, G_SWEEP, in1, gm_id_cas, b, cself=opt["cself"])
    ks = int(np.nanargmin(sw_id))
    rows = [
        ["fu1, (6.11) (MHz)", s.fu1 / 1e6, BOOK["fu1"] / 1e6],
        ["fp2/fu1", ratio, book_ratio],
        ["phase margin from Table 6.4 (°)", pm, BOOK["pm"]],
        ["L1 (µm)", L1 * 1e6, BOOK["L1"] * 1e6],
        ["(gm/ID)1 (S/A)", opt["gm_id1"], BOOK["gm_id1"]],
        ["ID1 (µA)", opt["ID1"] * 1e6, BOOK["ID1"] * 1e6],
        ["β/βmax", opt["beta"] / s.beta_max, BOOK["beta_rel"]],
        ["CLtot (fF)", opt["cltot"] * 1e15, BOOK["cltot"] * 1e15],
        ["Cself/CLtot", opt["cself_over_cltot"], BOOK["rself"]],
        ["rself of (6.45) = Cself/(CL + (1 − β) CF)", opt["rself"], float("nan")],
        ["fT1 (GHz)", opt["fT1"] / 1e9, BOOK["fT1"] / 1e9],
        ["fT1/fu1", opt["fT1"] / s.fu1, BOOK["fT1_over_fu1"]],
        ["κ, current division at the fold node", opt["kappa"], float("nan")],
        ["α (6.54), γ from the tables", p_design["alpha_tables_gm"], 4.2],
        ["iterations to converge (change of Cself < 0.1 %)", float(next((i + 1 for i, h in enumerate(opt["history"]) if abs(h["cself_next"] / max(h["cself"], 1e-30) - 1) < 1e-3), len(opt["history"]))), 4.0],
    ]
    rep.table(["Quantity", "This design", "Book (65 nm)"], rows, caption="The result of the search for the chosen input length, against the book's. (The book's α comes from γ = 0.7 for all devices: α = 2 γ (1 + 3 · 15/18.7) = 4.2.)",
              digits=4, align="lrr")
    variants = [
        ["this design: γ from the tables", opt["gm_id1"], opt["ID1"] * 1e6, opt["beta"] / s.beta_max, opt["cltot"] * 1e15, vn_design * 1e6],
        ["γ = 0.7 for all devices (the book's assumption)", o07["gm_id1"], o07["ID1"] * 1e6, o07["beta"] / s07.beta_max, o07["cltot"] * 1e15, vn07 * 1e6],
        [f"the book's closed forms with κ = {fc.BOOK_KAPPA:g}: L4,5 = {eng(lit['pick']['L45'], 'm')}", o_lit["gm_id1"], o_lit["ID1"] * 1e6, o_lit["beta"] / s.beta_max, o_lit["cltot"] * 1e15, vn_lit * 1e6],
        ["L1 = 0.2 µm (the book's length)", o02["gm_id1"], o02["ID1"] * 1e6, o02["beta"] / s.beta_max, o02["cltot"] * 1e15, vn02 * 1e6],
        [f"with slewing of a {s_slew.vod_step:g} V output step ((6.58) corrected; the converged self-loading of the first line)", float(sw_gm[ks]), float(sw_id[ks]) * 1e6, float(sw_beta[ks] / s.beta_max),
         float("nan"), float("nan")],
    ]
    rep.table(["Design", "(gm/ID)1 (S/A)", "ID1 (µA)", "β/βmax", "CLtot (fF)", "noise of the analysis (µV)"], variants,
              caption=(f"Variants of the flow. The γ = 0.7 design is smaller, but the thermal-noise factor of the p-channel devices of the tables is about 1.4, so the noise it would really have (last column: the small-signal analysis of "
                       f"that circuit with the tables' γ in its devices) is higher than the target of {s.vod_noise * 1e6:g} µV; the other designs are sized for it. The line with slewing is the book's remark of Section 6.2.3: only the required unity-gain frequency changes."),
              digits=4, align="lrrrrr")
    gammas = {r: fc.branch(cfg, r, gm_id_cas[r], Lcas[r])["gamma"] for r in ("M2", "M5")}
    gamma1 = float(fc.input_pair(cfg, L1, np.array([opt["gm_id1"]]))["gamma"][0])
    rep.text(f"""
        **Search and self-loading.** Figure 6.5-1 is the first pass: for each input length the book's loop over β (here the equivalent closed form, a quadratic in β for each (gm/ID)1, which gives the same curve without a loop;
        the loop over β of the book's code finds the same minimum ({float(np.nanmin(sweep_id)) * 1e6:.1f} µA, as the closed form after the same iteration), so the closed form is used for the figures) gives the current of the self-consistent design along the inversion level.
        The optimum is shallow and sits near weak inversion ({opt['gm_id1']:.1f} S/A), where the gm/ID of the device is close to its maximum, so a larger transconductance is cheap and the transit frequency is still {opt['fT1'] / s.fu1:.0f} times the loop's fu1. The self-loading
        of the output, {eng(opt['cself'], 'F')} from M3 and M4, is {100 * opt['cself_over_cltot']:.0f} % of CLtot after the iteration, which converges in {sum(1 for h in opt['history'] if abs(h['cself_next'] / max(h['cself'], 1e-30) - 1) > 1e-3) + 1} passes (Figure 6.5-2); the first pass without self-loading underestimates the current by {100 * (1 - opt['history'][0]['ID1'] / opt['ID1']):.0f} %.
        With γ = 0.7 for every device the design would need {eng(o07['ID1'], 'A')}, but IHP's p-channel devices have γ = {gammas['M2']:.2f} (tables, M2 at the chosen bias) against {gamma1:.2f} for M1 and {gammas['M5']:.2f} for M5,
        and M2 carries twice the current of M1: that circuit would have {vn07 * 1e6:.0f} µV of noise, {100 * (vn07 / s.vod_noise - 1):.0f} % over the specification. The design uses the tables' γ, which the book names as the refinement of its own assumption.
    """)

    # ---- ngspice: the quantities the search balanced, in the sized OTA ------------------------------------------------------
    rep.heading("ngspice check")
    d = c["design"]
    p = fc.predict(cfg, s, d)
    op = fc.simulate_op("ex6_05_op", cfg, d)
    sim = {r: sim_params(op, r) for r in fc.ALL_ROLES}
    q_sim = fc.loop_quantities(s, d, *(sim[r] for r in fc.ALL_ROLES))
    dv = p["devices"]
    rep.text(f"""
        The book simulates the sized circuit in Example 6.6. Here the operating point of that circuit (input pair of {eng(d['devices']['M1']['W'], 'm')} / {eng(L1, 'm')} in {d['devices']['M1']['ng']} fingers, the stack of Example 6.4, CF = {eng(d['CF'], 'F')},
        CS = {eng(d['CS'], 'F')}, CL = {eng(d['CL'], 'F')}) is read from ngspice and the quantities that the search balanced are recomputed from the simulated small-signal parameters, to see whether the lookups carry them correctly.
    """)
    rep.compare([
        ("M1: gm/ID (S/A)", opt["gm_id1"], op["m1a_gm"] / op["m1a_id"]),
        ("M1: VGS (V)", dv["M1"]["vgs"], op["m1a_vgs"]),
        ("M1: fT = gm/(2π Cgg) (GHz)", opt["fT1"] / 1e9, op["m1a_gm"] / (2 * math.pi * op["m1a_cgg"]) / 1e9),
        ("M1: Cgd/Cgg", dv["M1"]["cgd"] / dv["M1"]["cgg"], op["m1a_cgd"] / op["m1a_cgg"]),
        ("M1: γ = Sth/(4 k T gm)", dv["M1"]["gamma"], op["m1a_sth"] / (4 * fc.KB * 300.15 * op["m1a_gm"])),
        ("M2: γ", dv["M2"]["gamma"], op["m2a_sth"] / (4 * fc.KB * 300.15 * op["m2a_gm"])),
        ("M5: γ", dv["M5"]["gamma"], op["m5a_sth"] / (4 * fc.KB * 300.15 * op["m5a_gm"])),
        ("Cin, input capacitance with the Miller gain of the fold node (fF)", p["Cin"] * 1e15, q_sim["Cin"] * 1e15),
        ("β, feedback factor at the crossover", p["beta"], q_sim["beta"]),
        ("κ, current division at the fold node", p["kappa"], q_sim["kappa"]),
        ("Cself = Cdd3 + Cdd4 (fF)", p["cself"] * 1e15, q_sim["cself"] * 1e15),
        ("CLtot, (6.44) (fF)", p["cltot"] * 1e15, q_sim["cltot"] * 1e15),
        ("fu1 = β κ gm1/CLtot (MHz)", p["fu1"] / 1e6, q_sim["fu1"] / 1e6),
        ("fp2, pole of the fold node with all its conductances (MHz)", p["fp2"] / 1e6, q_sim["fp2"] / 1e6),
        ("α (6.54) with the tables' γ", p["alpha_tables_gm"], fc.alpha_by_gm(op["m1a_sth"] / (4 * fc.KB * 300.15 * op["m1a_gm"]), op["m2a_sth"] / (4 * fc.KB * 300.15 * op["m2a_gm"]),
                                                                  op["m5a_sth"] / (4 * fc.KB * 300.15 * op["m5a_gm"]), op["m1a_gm"], op["m2a_gm"], op["m5a_gm"])),
    ], caption="Operating point of the sized OTA: lookups against ngspice, and the quantities of the search recomputed from the simulated small-signal parameters.")
    rep.text(f"""
        The operating point agrees with the lookups to about a percent (the largest differences are in capacitances, up to {max(abs(100 * (q_sim[k] / p[k] - 1)) for k in ('Cin', 'cself', 'cltot')):.1f} % in Cin, Cself and CLtot), so the design point of the search is the one that the circuit has. The
        loop itself, its settling and its noise are simulated in Example 6.6.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"Input pair: LV n-channel (the output branch of Example 6.4 forces the polarity), L1 = {eng(L1, 'm')} instead of the book's 200 nm; the least current is at {eng(L1, 'm')}; the 200 nm design needs {100 * (o02['ID1'] / ref - 1):.1f} % more.",
        f"Result: (gm/ID)1 = {opt['gm_id1']:.1f} S/A and ID1 = {eng(opt['ID1'], 'A')} against 18.7 S/A and {eng(BOOK['ID1'], 'A')} (β/βmax = {opt['beta'] / s.beta_max:.2f} against 0.73; CLtot = {eng(opt['cltot'], 'F')} against {eng(BOOK['cltot'], 'F')}).",
        f"γ comes from the tables instead of 0.7 for every device: the p-channel devices M2 and M3 are noisier, which raises α from the book's 4.2 to {alpha_design:.1f} and costs {100 * (opt['ID1'] / o07['ID1'] - 1):.0f} % of current relative to the 0.7 assumption, whose circuit would miss the noise specification by {100 * (vn07 / s.vod_noise - 1):.0f} %.",
        f"The stack of Example 6.4 puts the pole at {ratio:.1f} fu1 (the book: {book_ratio:g}): {pm:.0f}° of phase margin from Table 6.4 (the book: {BOOK['pm']:.0f}°).",
        f"The current division and the Miller gain of the fold node are those of the whole node (gm3 + gmb3 + gds3 against gds1 + gds2) instead of (6.43) and (6.47); the noise factor of the design curve is the one that gives the specified noise in the small-signal analysis of the sized circuit ({s.noise_scale:.3f} times (6.54)'s).",
        "The slewing option of Section 6.2.3 is shown as one line of the variants table with the corrected (6.58); the book's own example does not include it.",
    ])
    rep.value("L1", L1, "m")
    rep.value("gm_id1", opt["gm_id1"], "S/A")
    rep.value("ID1", opt["ID1"], "A")
    rep.value("beta_rel", opt["beta"] / s.beta_max)
    rep.value("CLtot", opt["cltot"], "F")
    rep.value("Cself_over_CLtot", opt["cself_over_cltot"])
    rep.value("fu1", s.fu1, "Hz")
    rep.value("fp2_over_fu1", ratio)
    rep.value("ID1_gamma07", o07["ID1"], "A")
    rep.value("ID1_book_kappa", o_lit["ID1"], "A")
    rep.summary("folded-cascode OTA: input pair and inversion level",
                f"n-channel M1, L = {eng(L1, 'm')}, (gm/ID)1 = {opt['gm_id1']:.1f} S/A, ID1 = {eng(opt['ID1'], 'A')} (tail {eng(2 * opt['ID1'], 'A')}), β/βmax = {opt['beta'] / s.beta_max:.2f}, "
                f"CLtot = {eng(opt['cltot'], 'F')}, CF = {eng(d['CF'], 'F')}")
    rep.save()


if __name__ == "__main__":
    main()
