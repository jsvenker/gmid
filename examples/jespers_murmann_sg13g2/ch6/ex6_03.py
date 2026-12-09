"""Example 6.3: sizing of the basic OTA in presence of slewing (Figures 6.13 and 6.14).

Book: size the basic OTA for minimum current at ts = 1.1 ns (0.1 % settling accuracy) and 100 uVrms of output noise,
G = 2, FO = 1, L = 100 nm, for differential output swings of 10 mV (small signal), 800 mV and 1600 mV by the
two-dimensional search of the book's Matlab code; width and all capacitors for 800 mV, validated in SPICE
(Figure 6.14). (65 nm, 800 mV: gm/ID = 19.55 S/A, beta = 0.2773, ID = 2.6 mA, CLtot = 2.09 pF, W = 713.5 um,
CFtot = 768 fF, CS = CL = 1.536 pF, CF = 532 fF, SR = 2.449 V/ns, tslew = 0.176 ns; simulated ts = 1.12 ns.)
"""

import numpy as np

import _basic_ota as ota
from bookkit import Report, eng, figure, tech

SWINGS = [0.01, 0.8, 1.6]
SWING_NAMES = {0.01: "SS (10 mV)", 0.8: "0.8 V", 1.6: "1.6 V"}
BOOK = {"gm_id": 19.55, "beta": 0.2773, "ID": 2.6e-3, "CLtot": 2.0909e-12, "W": 713.5175e-6, "CFtot": 7.6796e-13, "CS": 1.5359e-12,
        "CL": 1.5359e-12, "CF": 5.3203e-13, "SR": 2.4488e9, "tslew": 1.7606e-10, "ts_sim": 1.12e-9, "gamma": 0.7}
LENGTHS = {"sg13_lv_nmos": [0.13e-6, 0.2e-6, 0.3e-6], "sg13_lv_pmos": [0.13e-6, 0.2e-6, 0.3e-6]}
WIDE = np.arange(3.0, 28.01, 0.01)     # gm/ID range of the candidate comparison (the book's figure uses 5 to 28)
STYLE = {0.01: ("--", 1.2, "#548235"), 0.8: ("-", 2.4, "#1f4e79"), 1.6: ("-.", 1.4, "#c55a11")}


def design_for(mos, L, swing, gm_id=None):
    """Minimum-current design of the 2-D search for one swing, or None (no design, or a minimum at the edge of the
    swept gm/ID range or of the beta grid, which is not a minimum)."""
    search = ota.slew_search(mos, L, ota.TS, swing, gm_id=gm_id)
    i = ota.slew_optimum(search)
    if i is None or i in (0, len(search["ID"]) - 1) or not np.isfinite(search["ID"][i]):
        return None, search
    lo = float(np.nanmin(search["gm_id"]))
    if float(search["gm_id"][i]) <= lo + 0.05:
        return None, search
    return ota.design_slewing(mos, L, ota.TS, swing, search=search), search


def observed_slewing(t, v, d, t_step):
    """What the step response shows of slewing: the average slope between 15 % and 85 % of the output excursion
    that the model slews through, the time to reach it and the settling error at the end of it."""
    v_slew = d["vod_final"] - d["vod_lin"]
    slope, t_lo, t_hi = ota.slope_between(t, v, 0.15 * v_slew, 0.85 * v_slew)
    t_end = ota.crossing(t, v, v_slew, rising=True)
    return {"SR": slope, "t_end": t_end - t_step, "v_slew": v_slew, "t_lo": t_lo, "t_hi": t_hi}


def main():
    rep = Report("6.3", "Sizing of the basic OTA in presence of slewing", pages="331-340")
    nch = tech.device("sg13_lv_nmos")
    L = nch.lmin
    t_step = ota.T_STEP + ota.T_RISE / 2

    rep.text(f"""
        Book: size the basic OTA for minimum current at ts = {eng(ota.TS, 's')} for a 0.1 % dynamic settling error and {eng(ota.VN, 'V')}rms of output noise
        (G = 2, FO = 1, L = 100 nm) for differential output steps of 10 mV (small signal), 800 mV and 1600 mV. The settling time is
        slewing plus linear settling (6.35); the book searches for the self-consistent pair (β, gm/ID) over a grid with the
        corrected equations (6.34), (6.35) and (6.37) of its errata, and sizes the 800 mV design for SPICE (Figure 6.14). In the book's 65 nm process the
        800 mV design has gm/ID = {BOOK['gm_id']} S/A, β = {BOOK['beta']}, ID = {eng(BOOK['ID'], 'A')}, W = {eng(BOOK['W'], 'm')}, CS = CL = {eng(BOOK['CS'], 'F')},
        CF = {eng(BOOK['CF'], 'F')}, SR = {BOOK['SR'] / 1e9:.2f} V/ns and tslew = {eng(BOOK['tslew'], 's')}; the simulated settling time is {eng(BOOK['ts_sim'], 's')}.
    """)

    # ---- device choice ----------------------------------------------------------------------------
    rep.heading("Device choice")
    candidates = {}
    for name, lengths in LENGTHS.items():
        for length in lengths:
            candidates[(name, length)] = {sw: design_for(tech.device(name), length, sw, WIDE)[0] for sw in SWINGS}
    for name in ("sg13_hv_nmos", "sg13_hv_pmos", "sg13_lv_rf_nmos", "sg13_lv_rf_pmos"):
        mos = tech.device(name)
        candidates[(name, mos.lmin)] = {sw: design_for(mos, mos.lmin, sw, WIDE)[0] for sw in SWINGS}
    chosen_key = ("sg13_lv_nmos", L)
    best = candidates[chosen_key][0.8]
    rows = {}
    for (name, length), by_swing in candidates.items():
        mos = tech.device(name)
        d8 = by_swing[0.8]
        key = f"{name}, L = {length * 1e6:.2f} µm"
        row = {"ID, SS (mA)": by_swing[0.01]["ID"] * 1e3 if by_swing[0.01] else "no design",
               "ID, 0.8 V (mA)": d8["ID"] * 1e3 if d8 else "no design",
               "ID, 1.6 V (mA)": by_swing[1.6]["ID"] * 1e3 if by_swing[1.6] else "no design"}
        if d8:
            v_gate = ota.bias_voltages(mos, d8)["vb"]
            row.update({"gm/ID (S/A)": d8["gm_id"], "β/βmax": d8["beta_rel"], "tslew/ts": d8["slew_fraction"], "W (µm)": d8["W"] * 1e6,
                        "gate bias (V)": v_gate, "static error (%)": 100 * d8["eps_s_exact"]})
            ratio = d8["ID"] / best["ID"]
            if (name, length) == chosen_key:
                verdict = "least current of the 1.2 V devices"
            elif "_hv_" in name:
                headroom = (ota.VDD - v_gate) if ota.is_n(mos) else v_gate
                verdict = (f"rejected, ID × {ratio:.1f}: 3.3 V device, threshold {mos.lookup('VT', GM_ID=d8['gm_id'], L=length, **ota.condition(mos)):.2f} V, "
                           f"gate bias {v_gate:.2f} V on a {ota.VDD:g} V supply")
            elif "_rf_" in name:
                verdict = f"ID × {ratio:.2f}: no gain from the RF layout"
            else:
                verdict = f"ID × {ratio:.2f}" + (": longer channel" if length > L else "")
        else:
            row.update({"gm/ID (S/A)": "no design", "β/βmax": "", "tslew/ts": "", "W (µm)": "", "gate bias (V)": "", "static error (%)": ""})
            verdict = "cannot meet ts = 1.1 ns at 0.8 V above gm/ID = 3 S/A"
        row["verdict"] = verdict
        rows[key] = row
    first = rows[next(iter(rows))]
    rows = {k: {c: r.get(c, "") for c in [*first, "verdict"]} for k, r in rows.items()}
    rep.candidates(rows, f"sg13_lv_nmos, L = {L * 1e6:.2f} µm",
                   caption=(f"Minimum-current designs of the 2-D search for ts = {eng(ota.TS, 's')} at 0.1 %, {eng(ota.VN, 'V')}rms, G = 2, FO = 1, for the three output swings "
                            f"(columns 2 to 4); the other columns describe the 0.8 V design. VDS = {ota.VDS:g} V, VSB = {ota.VTAIL:g} V for the n-channel pair (p-channel: its well at its source). "
                            f"The search runs over gm/ID from 3 to 28 S/A here (the book's figure: 5 to 28)."))
    fti_book_point = float(nch.lookup("GM_CGS", GM_ID=BOOK["gm_id"], L=L, **ota.condition(nch))) / (2 * np.pi)
    rf_n = candidates[("sg13_lv_rf_nmos", L)][0.8]
    p8 = candidates[("sg13_lv_pmos", L)][0.8]
    hvn8 = candidates[("sg13_hv_nmos", tech.device("sg13_hv_nmos").lmin)][0.8]
    hvp8 = candidates[("sg13_hv_pmos", tech.device("sg13_hv_pmos").lmin)][0.8]
    rep.text(f"""
        **The specification is kept: ts = {eng(ota.TS, 's')} is feasible.** The book's operating point cannot be reached (it has fTi = 15.6 GHz at gm/ID = 20.4 S/A; the LV
        n-channel device has {eng(float(nch.lookup('GM_CGS', GM_ID=20.4, L=L, **ota.condition(nch))) / (2 * np.pi), 'Hz')} there), but the search finds a self-consistent
        design for every swing at a slightly lower gm/ID: {candidates[chosen_key][0.01]['gm_id']:.1f} S/A for 10 mV, {best['gm_id']:.1f} S/A for 0.8 V and
        {candidates[chosen_key][1.6]['gm_id']:.1f} S/A for 1.6 V, so neither ts nor fu is scaled; the price is current, {eng(best['ID'], 'A')} at 0.8 V against the book's {eng(BOOK['ID'], 'A')}.
        The n-channel device again needs the least current: the p-channel pair needs {p8['ID'] / best['ID']:.1f} times as much, being slower (lower fTi at the same gm/ID) and
        noisier (γn = {p8['gamma']:.2f} against {best['gamma']:.2f}), and longer channels cost current (L = 0.3 µm: {candidates[('sg13_lv_nmos', 0.3e-6)][0.8]['ID'] / best['ID']:.1f} times) for a little more gain.
        The RF layout of the n-channel device saves {100 * (1 - rf_n['ID'] / best['ID']):.0f} % of the current at 0.8 V, too little to justify a layout whose capacitances differ from the standard
        device's, so the standard layout is kept. The 3.3 V devices do not fit the 1.2 V supply: the n-channel one needs {eng(hvn8['ID'], 'A')} ({hvn8['ID'] / best['ID']:.1f} times) with a gate bias of
        {ota.bias_voltages(tech.device('sg13_hv_nmos'), hvn8)['vb']:.2f} V, the p-channel one a gate bias of {ota.bias_voltages(tech.device('sg13_hv_pmos'), hvp8)['vb']:.2f} V (below the ground rail).
        The pair is the **LV n-channel device at L = {L * 1e6:.2f} µm**.
    """)

    # the tail and the loads of the 800 mV design
    roles = ota.report_roles(rep, best, "6.3")
    (tail_name, tl), (load_name, ld) = roles["tail"], roles["load"]
    rep.text(f"""
        **Tail and loads.** As in Example 6.2 (where the reasoning is given), the tail is the n-channel device at the lowest inversion level that its {ota.VTAIL:g} V of headroom allows, here {eng(tl['ID'], 'A')} in
        {eng(tl['W'], 'm')} of width, and the loads are p-channel devices of L = {eng(ld['L'], 'm')} at gm/ID = {ld['gm_id']:.1f} S/A, {eng(ld['W'], 'm')} wide, whose conductance is {100 * ld['gds_ratio']:.0f} % of the pair's and whose noise
        power is {100 * ld['noise_ratio']:.0f} % of an input device's. With the larger current of the slewing design nothing changes in the choice; a transistor-level check follows the ideal-source simulation.
    """)

    # ---- design: the search (Figure 6.13) ----------------------------------------------------------------
    rep.heading("Design")
    results = {sw: design_for(nch, L, sw) for sw in SWINGS}
    searches = {sw: r[1] for sw, r in results.items()}
    designs = {sw: r[0] for sw, r in results.items()}
    d = designs[0.8]
    fig, (ax1, ax2, ax3) = figure(3, 1, size=(6.4, 8.8))
    for sw in SWINGS:
        style, width, color = STYLE[sw]
        s, dd = searches[sw], designs[sw]
        i = ota.slew_optimum(s)
        ax1.plot(s["gm_id"], s["ID"] * 1e3, style, linewidth=width, color=color, label=SWING_NAMES[sw])
        ax1.plot(dd["gm_id"], dd["ID"] * 1e3, "o", color=color, markerfacecolor="none", markersize=7)
        ax2.plot(s["gm_id"], s["beta_rel"], style, linewidth=width, color=color, label=SWING_NAMES[sw])
        ax2.plot(dd["gm_id"], dd["beta_rel"], "o", color=color, markerfacecolor="none", markersize=7)
        ax3.plot(s["gm_id"], s["slew_fraction"], style, linewidth=width, color=color, label=SWING_NAMES[sw])
        ax3.plot(dd["gm_id"], dd["slew_fraction"], "o", color=color, markerfacecolor="none", markersize=7)
    ax1.set_ylabel(r"$I_D$ (mA)")
    ax1.set_ylim(0, 8)
    ax1.legend(loc="upper center")
    ax2.set_ylabel(r"$\beta/\beta_{max}$")
    ax2.set_ylim(0.4, 1)
    ax3.set_ylabel(r"$t_{slew}/t_s$")
    ax3.set_ylim(-0.02, 0.45)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel(r"$g_m/I_D$ (S/A)")
        ax.set_xlim(5, 28)
    rep.figure(fig, "fig6_13", "Cf. the book's Figure 6.13: the search of the LV n-channel pair for ts = 1.1 ns and 100 µV, for three differential output swings (SS: small signal). "
                               "Along gm/ID, from the top: the current of the self-consistent designs, their β/βmax, and the fraction of ts spent slewing. Circles: the minimum-current design.")

    rows = []
    for sw in SWINGS:
        dd = designs[sw]
        rows.append([SWING_NAMES[sw], dd["gm_id"], dd["fTi"] / 1e9, dd["beta_rel"], dd["X"], dd["ID"] * 1e3, dd["W"] * 1e6, dd["CLtot"] * 1e12, dd["SR"] / 1e9, dd["tslew"] * 1e9, dd["slew_fraction"]])
    rep.table(["Swing", "gm/ID (S/A)", "fTi (GHz)", "β/βmax", "X (6.36)", "ID (mA)", "W (µm)", "CLtot (pF)", "SR (V/ns)", "tslew (ns)", "tslew/ts"], rows,
              caption=f"The minima of Figure 6.13 (LV n-channel, L = {L * 1e6:.2f} µm). The 10 mV case is the small-signal design of Example 6.2, with ts = {eng(ota.TS, 's')} in place of "
                      f"ln(1/εd)/ωu; the book finds slewing times of 16 % (0.8 V) and 32 % (1.6 V) of ts.", digits=4)
    rep.table(["Quantity", "This design (0.8 V)", "Book (65 nm)"],
              [["gm/ID (S/A)", d["gm_id"], BOOK["gm_id"]], ["β", d["beta"], BOOK["beta"]], ["ID (mA)", d["ID"] * 1e3, BOOK["ID"] * 1e3],
               ["CLtot = 2 γn kT / (β v²od) (pF)", d["CLtot"] * 1e12, BOOK["CLtot"] * 1e12], ["W (µm)", d["W"] * 1e6, BOOK["W"] * 1e6],
               ["CFtot = CLtot / (FO·G + 1 − β) (fF)", d["CFtot"] * 1e15, BOOK["CFtot"] * 1e15], ["CS (pF)", d["CS"] * 1e12, BOOK["CS"] * 1e12],
               ["CL (pF)", d["CL"] * 1e12, BOOK["CL"] * 1e12], ["Cgd = W lookup(CGD_W) (fF)", d["Cgd"] * 1e15, float("nan")],
               ["CF = CFtot − Cgd (fF)", d["CF"] * 1e15, BOOK["CF"] * 1e15], ["SR = 2 ID / CLtot (V/ns)", d["SR"] / 1e9, BOOK["SR"] / 1e9],
               ["tslew = τ (X − 1) (ns)", d["tslew"] * 1e9, BOOK["tslew"] * 1e9], ["γn", d["gamma"], BOOK["gamma"]]],
              caption=f"The 800 mV design in the book's list of results; W is realized in {d['ng']} fingers.", digits=5)

    # the two flows
    rows = []
    short = {sw: ota.design_slewing_short_flow(nch, L, ota.TS, sw, gamma=designs[sw]["gamma"]) for sw in SWINGS}
    for sw in SWINGS:
        a, b = designs[sw], short[sw]
        rows.append([SWING_NAMES[sw], a["gm_id"], a["beta_rel"], a["ID"] * 1e3, a["slew_fraction"], b["gm_id"], b["beta_rel"], b["ID"] * 1e3, b["ID"] / a["ID"] - 1, b["slew_fraction"]])
    rep.table(["Swing", "gm/ID", "β/βmax", "ID (mA)", "tslew/ts", "gm/ID", "β/βmax", "ID (mA)", "ID excess", "tslew/ts"], rows,
              caption="The exact 2-D search (columns 2 to 5) against the book's simpler flow of page 340, β = 0.75 βmax with the slewing budget iterated from tslew/ts = 0.3 (columns 6 to 10), "
                      "at the same γn.", digits=4)
    rep.text(f"""
        As in the book, the small-signal case gives the minimum current and the cases with slewing need more, with the optima at lower gm/ID. With IHP's device the slewing time is
        {100 * designs[0.8]['slew_fraction']:.0f} % of ts at 0.8 V and {100 * designs[1.6]['slew_fraction']:.0f} % at 1.6 V (the book: 16 % and 32 %), and the current rises by
        {100 * (designs[0.8]['ID'] / designs[0.01]['ID'] - 1):.0f} % and {100 * (designs[1.6]['ID'] / designs[0.01]['ID'] - 1):.0f} % over the small-signal design. The optima are shallow: the book's
        β = 0.75 βmax flow lands within {100 * max(abs(short[sw]['ID'] / designs[sw]['ID'] - 1) for sw in SWINGS):.1f} % of the exact minimum current for all three swings.
    """)

    # ---- ngspice check ---------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    a0 = d["g"] * d["L0"] / (1 + d["L0"])
    freq = ota.simulate_frequency("ex6_03_f", nch, d)
    op = freq
    ac = freq.raw("ex6_03_f_ac.raw")
    f, h = ac["frequency"].real, ac["v(op)"] - ac["v(om)"]
    a0_sim, fc = ota.closed_loop_bandwidth(f, h)
    nz = freq.raw("ex6_03_f_noise.raw")
    fn, sn = nz["frequency"].real, nz["noise1.onoise_spectrum"].real
    noise = ota.integrate_noise(fn, sn, 1e6)
    vstep, step = ota.step_to_output("ex6_03_t", nch, d, 0.8, 0.8 / a0, sense=True)
    tr = step.raw("ex6_03_t_tran.raw")
    t, vod = tr["time"].real, (tr["v(op)"] - tr["v(om)"]).real
    ia, ib = ota.channel_currents(nch, tr)      # channel currents of the model, without the displacement currents of Cgd and Cdb
    ta, tb = np.abs(tr["i(vma)"].real), np.abs(tr["i(vmb)"].real)
    vs = tr["v(s)"].real
    v0, vf, err, ts_sim = ota.settling_time(t, vod)
    obs = observed_slewing(t, vod, d, t_step)
    dvdt = np.gradient(vod, t)
    window = (t >= obs["t_lo"]) & (t <= obs["t_hi"])        # where the slew rate is measured
    iA, iB = float(np.mean(ia[window])), float(np.mean(ib[window]))
    tA, tB = float(np.mean(ta[window])), float(np.mean(tb[window]))
    tail = 2 * d["ID"]
    steer = (iB - iA) / tail
    # the book's equations (6.30) to (6.35) with what the tables say about the circuit as it is: the pole and the
    # output capacitance of the refined model (Cdb, Cgb and rds kept), without and with the steering efficiency measured above
    model = ota.refined_model(nch, L, d)

    def book_ts(tau, sr):
        x = max(0.8 / (tau * sr), 1.0)
        return tau * (x - 1 + np.log(1 / (ota.ED * x))), tau * (x - 1)

    ts_refined, tslew_refined = book_ts(model["tau"], 2 * d["ID"] / model["CLtot"])
    ts_steer, tslew_steer = book_ts(model["tau"], steer * 2 * d["ID"] / model["CLtot"])
    # does a tighter integration tolerance change the settling time?
    tight = ota.simulate_step("ex6_03_t_tight", nch, d, vstep, reltol=1e-6)
    trt = tight.raw("ex6_03_t_tight_tran.raw")
    ts_tight = ota.settling_time(trt["time"].real, (trt["v(op)"] - trt["v(om)"]).real)[3]
    fu_lin = 1 / (2 * np.pi * d["tau"])
    ccdb = d["Cdb"]

    rep.text(f"""
        Figure 6.8's circuit with the 800 mV design: M1A and M1B of W = {eng(d['W'], 'm')} in {d['ng']} fingers, L = {eng(L, 'm')}, an ideal tail source of 2 ID = {eng(tail, 'A')}, ideal load
        sources and CMFB at {ota.bias_voltages(nch, d)['vocm']:.1f} V, CS = CL = {eng(d['CS'], 'F')}, CF = {eng(d['CF'], 'F')}, 50 MΩ gate bias at {ota.bias_voltages(nch, d)['vb']:.3f} V (DC only), and a
        differential input step at 1 ns of {vstep:.3f} V, which the secant iteration of the script sized to give an output step of exactly 800 mV (a small-signal gain would give
        {0.8 / a0:.3f} V; the step is {100 * (vstep * a0 / 0.8 - 1):+.1f} % from it). The 1.6 V design is not simulated: its output would swing from 0 to 1.6 V on a 1.2 V supply, as the book says.
    """)
    rep.compare([
        ("VGS (V)", d["VGS"], op["m1a_vgs"]), ("ID (mA)", d["ID"] * 1e3, op["m1a_id"] * 1e3), ("gm (mS)", d["gm"] * 1e3, op["m1a_gm"] * 1e3),
        ("gm/gds", d["gm_gds"], op["m1a_gm"] / op["m1a_gds"]), ("Cgs (fF)", d["Cgs"] * 1e15, op["m1a_cgs"] * 1e15), ("Cgd (fF)", d["Cgd"] * 1e15, op["m1a_cgd"] * 1e15),
        ("Cdb = Cdd − Cgd (fF)", d["Cdb"] * 1e15, (op["m1a_cdd"] - op["m1a_cgd"]) * 1e15),
    ], caption="Operating point of the 800 mV design: lookups against ngspice.")
    rep.compare([
        ("Settling time to 0.1 % of a 0.8 V step (ns)", ota.TS * 1e9, ts_sim * 1e9),
        ("Slew rate (V/ns): 2 ID / CLtot against the average slope between 15 % and 85 % of the slewed output excursion", d["SR"] / 1e9, obs["SR"] / 1e9),
        ("Time to the end of slewing (ns): τ (X − 1) against the time to reach vod,final − vod,lin", d["tslew"] * 1e9, obs["t_end"] * 1e9),
        ("Closed-loop −3 dB frequency (GHz): 1/(2π τ), τ from (6.37)", fu_lin / 1e9, fc / 1e9),
        ("Low-frequency gain |vod/vsd|: G L0/(1 + L0)", a0, a0_sim),
        ("Integrated output noise from 1 MHz (µV)", ota.VN * 1e6, noise * 1e6),
        ("Final output step (V)", 0.8, vf),
    ], caption=(f"The 800 mV design in a step response of {vstep:.3f} V against the equations of the book (tolerance check: with the integration tolerance ten times tighter "
                f"the settling time changes by {100 * (ts_tight / ts_sim - 1):+.2f} %)."))
    h_model = model["A0"] * (1 - 1j * f / model["fz"]) / (1 + 1j * f / model["fp"])
    rep.compare([
        ("Low-frequency gain |vod/vsd|", model["A0"], a0_sim),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(f, h_model)[1] / 1e9, fc / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model["noise"] * 1e6, noise * 1e6),
        ("Slew rate (V/ns): 2 ID / CLtot with Cdb in CLtot", 2 * d["ID"] / model["CLtot"] / 1e9, obs["SR"] / 1e9),
        ("Slew rate (V/ns): as above, times the share of 2 ID that the channels steer (measured)", steer * 2 * d["ID"] / model["CLtot"] / 1e9, obs["SR"] / 1e9),
        ("Settling time (ns): (6.35) with the refined τ and slew rate", ts_refined * 1e9, ts_sim * 1e9),
        ("Settling time (ns): (6.35) with the refined τ and the measured steering", ts_steer * 1e9, ts_sim * 1e9),
    ], labels=("Equations with the refined circuit", "ngspice"),
        caption=("The same equations with what the book neglects kept (drain junction Cdb, gate-bulk capacitance, rds: the refined small-signal model of Example 6.2, from the tables), "
                 "and with the share of the tail current that the channels deliver to the output, measured in the plateau."))

    # the same step with the tail and the loads as transistors
    real = ota.real_bias("ex6_03_real_dc", nch, d, tech.device(tail_name), tl, tech.device(load_name), ld)
    freq_r = ota.simulate_frequency("ex6_03_real_f", nch, d, real=real)
    acr = freq_r.raw("ex6_03_real_f_ac.raw")
    a0_r, fc_r = ota.closed_loop_bandwidth(acr["frequency"].real, acr["v(op)"] - acr["v(om)"])
    nzr = freq_r.raw("ex6_03_real_f_noise.raw")
    noise_r = ota.integrate_noise(nzr["frequency"].real, nzr["noise1.onoise_spectrum"].real, 1e6)
    step_r = ota.simulate_step("ex6_03_real_t", nch, d, vstep, sense=True, real=real)
    trr = step_r.raw("ex6_03_real_t_tran.raw")
    tr_t, vod_r = trr["time"].real, (trr["v(op)"] - trr["v(om)"]).real
    vf_r = float(vod_r[-1])
    ts_r = ota.settling_time(tr_t, vod_r)[3]
    obs_r = observed_slewing(tr_t, vod_r, dict(d, vod_final=vf_r), t_step)
    op_max = float(trr["v(op)"].real.max())
    cm_dev = float(np.max(np.abs((trr["v(op)"] + trr["v(om)"]).real / 2 - (trr["v(op)"] + trr["v(om)"]).real[0] / 2)))
    op_limit = ota.VDD - ld["VDSAT"]
    rep.text(f"""
        With the tail ({tail_name}) and the loads ({load_name}) as transistors (bias and common-mode feedback as in Example 6.2) the same input step of {vstep:.3f} V gives an output step of
        {vf_r:.3f} V, not 0.8 V: the output swings {100 * (1 - vf_r / vf):.0f} % less. **The 800 mV swing does not fit the 1.2 V supply with transistor loads.** The loads, designed for VDSAT = {ld['VDSAT']:.2f} V at VSD = {ld['VDS']:.1f} V,
        stay saturated only while the output is below {op_limit:.2f} V; the output reaches {op_max:.2f} V, so the load of the rising side runs into the triode region and its current falls, while the
        falling side is limited by the pair; the output common mode moves by {cm_dev:.2f} V, which the 1 µs common-mode feedback of this test bench does not correct within the
        {tr_t[-1] * 1e9:.0f} ns of the run (a fast CMFB driving the gates is unstable, Example 6.2), so the settling time of the transistor circuit is not a design number. The book's ideal sources have no such limit (and its 1.6 V case is impractical for the same reason, as it says). A real design for this swing needs a higher supply, a load with a lower VDSAT
        (more noise: the noise of a load grows with its gm) or a lower output common mode; the sizing of the pair above stays valid as the starting point. The comparison below is at the same input step, with the
        settling measured against each circuit's own final value.
    """)
    rep.compare([
        ("Final output step (V)", vf, vf_r),
        ("Settling time to 0.1 % of the final value (ns)", ts_sim * 1e9, ts_r * 1e9),
        ("Slew rate in the plateau (V/ns)", obs["SR"] / 1e9, obs_r["SR"] / 1e9),
        ("Closed-loop −3 dB frequency (GHz)", fc / 1e9, fc_r / 1e9),
        ("Low-frequency gain |vod/vsd|", a0_sim, a0_r),
        ("Integrated output noise from 1 MHz (µV)", noise * 1e6, noise_r * 1e6),
    ], labels=("Ideal current sources", "Transistor tail and loads"),
        caption="The 800 mV design with ideal sources (above) and with the tail and the loads as transistors, at the same input step.")

    # Figure 6.14
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.0))
    tn = (t - ota.T_STEP) * 1e9 + 1.0
    ax1.plot(tn, vod * 1e3, color="#1f4e79")
    ax1.plot([t_step * 1e9 + ts_sim * 1e9], [vod[np.argmin(abs(t - t_step - ts_sim))] * 1e3], "o", color="#c55a11", markerfacecolor="none")
    ax1.annotate(f"ts = {ts_sim * 1e9:.2f} ns", ((t_step + ts_sim) * 1e9, vod[np.argmin(abs(t - t_step - ts_sim))] * 1e3), textcoords="offset points", xytext=(-52, -22), fontsize=8)
    ax1.set_ylabel("vod (mV)")
    ax1.set_xlim(0.8, 2.2)
    ax1.set_ylim(-60, 900)
    ax2.plot(tn, dvdt / 1e9, color="#1f4e79", label="ngspice")
    ax2.plot([t_step * 1e9, t_step * 1e9 + d["tslew"] * 1e9, t_step * 1e9 + d["tslew"] * 1e9], [d["SR"] / 1e9, d["SR"] / 1e9, 0], color="black", linewidth=2.0, label="computed SR and tslew")
    ax2.plot([t_step * 1e9 + obs["t_end"] * 1e9], [0], "o", color="#c55a11", markerfacecolor="none", label="output at vod,final − vod,lin")
    ax2.set_ylabel("dvod/dt (V/ns)")
    ax2.set_ylim(-0.2, 4)
    ax2.set_xlim(0.8, 2.2)
    ax2.legend(fontsize=7, loc="upper right")
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "fig6_14", "Cf. the book's Figure 6.14: the 800 mV design in ngspice. Top: differential output, with the 0.1 % settling instant marked. Bottom: its time derivative, with the slew rate "
                               "and slewing time of the design (black) and the instant at which the output reaches the level where the model ends slewing (circle).")

    # currents
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.4))
    ax1.plot(tn, ia / tail, color="#c55a11", label="M1A, channel (turned off by the step)")
    ax1.plot(tn, ib / tail, color="#1f4e79", label="M1B, channel (turned on)")
    ax1.plot(tn, (ia + ib) / tail, color="gray", linestyle="--", linewidth=1.0, label="sum of the channels")
    ax1.plot(tn, ta / tail, color="#c55a11", linewidth=0.8, linestyle=":", label="M1A, drain terminal")
    ax1.plot(tn, tb / tail, color="#1f4e79", linewidth=0.8, linestyle=":", label="M1B, drain terminal")
    ax1.axhline(1.0, color="gray", linewidth=0.6)
    ax1.set_ylabel(r"Current / (2 $I_D$)")
    ax1.set_xlim(0.8, 2.2)
    ax1.set_ylim(-0.05, 1.45)
    ax1.legend(fontsize=7, loc="upper right")
    ax2.plot(tn, vs, color="#548235")
    ax2.set_ylabel("Tail node voltage (V)")
    ax2.set_xlim(0.8, 2.2)
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "currents", "Currents of the two input devices as a fraction of the tail current, and the voltage of the tail node, in the 800 mV step response: the channel current "
                                "of the model (solid) and the current through the drain terminal (dotted), which also carries the charging currents of Cgd and Cdb. During the slewing plateau the "
                                "channel of the 'off' device is closed, while the tail node, pushed up by the step, gives back charge through its capacitance.")
    rep.text(f"""
        **The settling time agrees with the specification: {eng(ts_sim, 's')} in ngspice against {eng(ota.TS, 's')} ({100 * (ts_sim / ota.TS - 1):+.1f} %), the book's {eng(BOOK['ts_sim'], 's')}.**
        The slew rate in the plateau is {100 * (1 - obs['SR'] / d['SR']):.0f} % below 2 ID/CLtot, the same two causes as in the book, now quantified. (1) The drain junction capacitance
        ({eng(ccdb, 'F')}, {100 * ccdb / d['CLtot']:.0f} % of CLtot) is not in CLtot of the design. (2) The pair does not deliver the whole tail current to the output: the channel of M1A is
        closed ({100 * iA / tail:.1f} % of 2 ID) and that of M1B carries {100 * iB / tail:.0f} %, so the channels steer {100 * steer:.0f} % of 2 ID; the remaining {100 * (1 - (iA + iB) / tail):.0f} % charges the tail node,
        which the step pushes up from {vs[np.searchsorted(t, ota.T_STEP) - 1]:.3f} V to {np.max(vs):.3f} V. Both together give a slew rate of {steer * 2 * d['ID'] / model['CLtot'] / 1e9:.2f} V/ns against
        the {obs['SR'] / 1e9:.2f} V/ns observed (second table). The currents through the drain terminals ({100 * tA / tail:.0f} % and {100 * tB / tail:.0f} % of 2 ID in the plateau) look as if M1A kept conducting,
        but the difference is the displacement current of Cgd and Cdb, which flows through the terminal and not in the channel: the dotted curves of the figure are not the currents that charge the load.
        The derivative of the output has the initial spike of the book's Figure 6.14(b): the tail capacitance releases its charge into the pair ({100 * (np.max(ia + ib) / tail - 1):.0f} % above 2 ID in the channels at the peak).
        The end of slewing in the model comes {1e12 * (obs['t_end'] - d['tslew']):.0f} ps late, and the linear settling that follows is faster than (6.34) assumes. The refined pole, which has Cdb and rds in it, explains this
        ({100 * (model['fp'] / fu_lin - 1):+.0f} % in bandwidth, ngspice {100 * (fc / fu_lin - 1):+.0f} %; the noise, {100 * (noise / ota.VN - 1):+.0f} %, follows the same Cdb and rds as in Example 6.2), and (6.35) with the refined pole and the measured steering
        gives {eng(ts_steer, 's')} against {eng(ts_sim, 's')} in ngspice, where the design equations give {eng(ota.TS, 's')}: the slower slewing and the faster linear settling nearly cancel in ts.
    """)

    # ---- differences ----------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The device is the LV n-channel transistor at L = {eng(L, 'm')} (100 nm in the book); G, FO, ts, the swings and the noise are the book's, and ts is not scaled because the book's specification is feasible (Device choice).",
        f"The noise factor γn is the table's value at the optimum ({d['gamma']:.3f} for 0.8 V, found by iterating the search; the book fixes 0.7). The self-consistent β is interpolated between the grid points where β(actual) crosses β(assumed) "
        "in place of the book's nearest grid point; the grids are the book's (gm/ID in steps of 0.01 S/A, β from 0.25 βmax in steps of 0.001), so the minima agree with the book's method to its resolution.",
        "The corrected (6.34), (6.35) and (6.37) of the errata are used (the book's own Matlab code has the corrected sign, `X - 1 - log(ed*X)`).",
        f"The 1.6 V swing is sized but not simulated (its output swings through the whole 1.2 V supply, as the book notes). The small-signal case reproduces the design of Example 6.2 ({designs[0.01]['ID'] * 1e3:.3f} mA against {1e3 * ota.design_at_optimum(nch, L, 1 / (2 * np.pi * designs[0.01]['tau']))['ID']:.3f} mA at its fu).",
        f"The input step is sized by iteration to give exactly {0.8:g} V at the output, and the settling time is measured from the step to the last instant at which the output is more than 0.1 % of its step away from its final value.",
        "The 50 MΩ gate bias resistors are noiseless (they set DC only); the DC gate level and the tail source are as in Example 6.2.",
        f"The tail ({tail_name}) and the loads ({load_name}) are chosen and simulated as transistors; the book's ideal sources would allow the whole 0.8 V swing, the loads do not "
        f"(output {vf_r:.2f} V instead of 0.8 V at the same input step).",
    ])

    rep.value("device", "sg13_lv_nmos")
    for key, val, unit in (("ID", d["ID"], "A"), ("W", d["W"], "m"), ("L", L, "m"), ("gm_id", d["gm_id"], "S/A"), ("beta", d["beta"], ""), ("CLtot", d["CLtot"], "F"), ("CFtot", d["CFtot"], "F"),
                           ("CS", d["CS"], "F"), ("CL", d["CL"], "F"), ("CF", d["CF"], "F"), ("SR", d["SR"], "V/s"), ("tslew", d["tslew"], "s"),
                           ("ts_ngspice", ts_sim, "s"), ("SR_ngspice", obs["SR"], "V/s"), ("ID_ss", designs[0.01]["ID"], "A"), ("ID_1v6", designs[1.6]["ID"], "A")):
        rep.value(key, val, unit)
    rep.summary(
        "Basic OTA with slewing: ts = 1.1 ns, 0.8 V output step, 100 µV",
        devices=list(dict.fromkeys(["sg13_lv_nmos", tail_name, load_name])),
        headline=
        f"W = {d['W'] * 1e6:.0f} µm in {d['ng']} fingers, L = {L * 1e6:.2f} µm, ID = {eng(d['ID'], 'A')} at gm/ID = {d['gm_id']:.1f} S/A, CS = CL = {eng(d['CS'], 'F')}, CF = {eng(d['CF'], 'F')}; "
        f"ngspice: ts = {eng(ts_sim, 's')}, SR {obs['SR'] / 1e9:.2f} V/ns (design {d['SR'] / 1e9:.2f}); small-signal {designs[0.01]['ID'] * 1e3:.2f} mA, 1.6 V {designs[1.6]['ID'] * 1e3:.2f} mA; with transistor loads the same step gives {vf_r:.2f} V",
    )
    rep.save()


if __name__ == "__main__":
    main()
