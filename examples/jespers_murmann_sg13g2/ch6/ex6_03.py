"""Example 6.3: sizing of the basic OTA in presence of slewing (Figures 6.13 and 6.14).

Book: size the basic OTA for minimum current at ts = 1.1 ns (0.1 % settling accuracy) and 100 uVrms of output noise,
G = 2, FO = 1, L = 100 nm, for differential output swings of 10 mV (small signal), 800 mV and 1600 mV by the
two-dimensional search of the book's Matlab code; width and all capacitors for 800 mV, validated in SPICE
(Figure 6.14). (65 nm, 800 mV: gm/ID = 19.55 S/A, beta = 0.2773, ID = 2.6 mA, CLtot = 2.09 pF, W = 713.5 um,
CFtot = 768 fF, CS = CL = 1.536 pF, CF = 532 fF, SR = 2.449 V/ns, tslew = 0.176 ns; simulated ts = 1.12 ns.)

The book's circuit has ideal current sources for the tail and the loads. With transistors in their place the 800 mV output step does not fit
the 1.2 V supply: the section sizes the book's design as the book does (its closed forms against ngspice), then the circuit with transistors for
the largest swing at which a design exists, by the lookup tables' transient (`_basic_ota.TableOta`), and verifies it in ngspice.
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
VS_REAL = 0.16                         # V, the tail node of the circuit with transistors (the book's ideal source is given 0.2 V)
STUDY_SWINGS = [0.4, 0.5, 0.6, 0.7, 0.71, 0.72, 0.75, 0.8]
STUDY_LOAD_L = 0.2e-6                  # m, the load length of the swing study (the length rule picks it at the chosen swing, below)
LOAD_LENGTHS = [0.13e-6, 0.2e-6, 0.3e-6, 0.5e-6, 0.8e-6]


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


def waveform_figures(t, v):
    """Of a differential output step: the final value, the average slope between 20 % and 60 % of it (V/s) and the time (from the step) to reach 90 % of it."""
    vf = float(v[-1])
    t_step = ota.T_STEP + ota.T_RISE / 2
    slope = ota.slope_between(t, v, 0.2 * vf, 0.6 * vf)[0]
    return {"vf": vf, "slope": slope, "t90": ota.crossing(t, v, 0.9 * vf, rising=True) - t_step}


def real_roles(d, mos, pch, L_load, vs, vocm):
    """The tail and the loads as transistors (`real` of `circuit` without biases) for a design d at the bias (vs, vocm): the tail at the strongest inversion
    its drain voltage allows, the load at the strongest its VSD allows, both with ota.SATURATION_MARGIN above VDSAT."""
    one = {"gm": d["gm"], "gds": d["gm"] / d["gm_gds"], "sth": ota.per_current_at(mos, d["L"], d["gm_id"], **{k.lower(): v for k, v in ota.condition(mos, d).items()})["sth"] * d["ID"]}
    vsd = ota.VDD - vocm
    g_l = ota.lowest_inversion(pch, L_load, vsd, vsd - ota.SATURATION_MARGIN)
    g_t = ota.tail_inversion(mos, d["L"], vs)
    return {"tail_mos": mos, "tail": ota.role_at(mos, "tail", 2 * d["ID"], vs, d["L"], g_t, one), "load_mos": pch, "load": ota.role_at(pch, "load", d["ID"], vsd, L_load, g_l, one)}


def simulate_design(tag, mos, d, vstep, real=None, step_to=None):
    """ngspice runs of a design: operating point, closed-loop AC and noise, and the step (sized for the output step `step_to` if given, else the input step vstep).
    Returns a dict (freq result, f, h, A0, fc, noise, vstep, t, vod, step result)."""
    freq = ota.simulate_frequency(f"ex6_03_{tag}_f", mos, d, real=real)
    ac = freq.raw(f"ex6_03_{tag}_f_ac.raw")
    f, h = ac["frequency"].real, ac["v(op)"] - ac["v(om)"]
    a0, fc = ota.closed_loop_bandwidth(f, h)
    nz = freq.raw(f"ex6_03_{tag}_f_noise.raw")
    fn, sn = nz["frequency"].real, nz["noise1.onoise_spectrum"].real
    if step_to is not None:
        vstep, step = ota.step_to_output(f"ex6_03_{tag}_t", mos, d, step_to, vstep, sense=True, real=real)
    else:
        step = ota.simulate_step(f"ex6_03_{tag}_t", mos, d, vstep, sense=True, real=real)
    tr = step.raw(f"ex6_03_{tag}_t_tran.raw")
    t, vod = tr["time"].real, (tr["v(op)"] - tr["v(om)"]).real
    v0, vf, err, ts = ota.settling_time(t, vod)
    return {"freq": freq, "f": f, "h": h, "A0": a0, "fc": fc, "fn": fn, "sn": sn, "noise": ota.integrate_noise(fn, sn, 1e6), "vstep": vstep, "tr": tr,
            "t": t, "vod": vod, "vf": vf, "ts": ts, "err": err, "op": freq}


def main():
    rep = Report("6.3", "Sizing of the basic OTA in presence of slewing", pages="331-340")
    nch = tech.device("sg13_lv_nmos")
    pch = tech.device("sg13_lv_pmos")
    L = nch.lmin
    t_step = ota.T_STEP + ota.T_RISE / 2
    margin = ota.SATURATION_MARGIN

    rep.text(f"""
        Book: size the basic OTA for minimum current at ts = {eng(ota.TS, 's')} for a 0.1 % dynamic settling error and {eng(ota.VN, 'V')}rms of output noise
        (G = 2, FO = 1, L = 100 nm) for differential output steps of 10 mV (small signal), 800 mV and 1600 mV. The settling time is
        slewing plus linear settling (6.35); the book searches for the self-consistent pair (β, gm/ID) over a grid with the
        corrected equations (6.34), (6.35) and (6.37) of its errata, and sizes the 800 mV design for SPICE (Figure 6.14). In the book's 65 nm process the
        800 mV design has gm/ID = {BOOK['gm_id']} S/A, β = {BOOK['beta']}, ID = {eng(BOOK['ID'], 'A')}, W = {eng(BOOK['W'], 'm')}, CS = CL = {eng(BOOK['CS'], 'F')},
        CF = {eng(BOOK['CF'], 'F')}, SR = {BOOK['SR'] / 1e9:.2f} V/ns and tslew = {eng(BOOK['tslew'], 's')}; the simulated settling time is {eng(BOOK['ts_sim'], 's')}.
    """)
    rep.text("""
        This section has two parts. First the book's design, with the book's ideal current sources for the tail and the loads: its search, its closed forms against ngspice, and the
        large-signal analysis of the lookup tables that replaces them. Then the circuit with transistors in place of the sources: with them the 800 mV step does not fit the
        1.2 V supply, so the swing is scaled by the least amount that works and the whole OTA is sized again for it.
    """)

    # ---- the book's flow ----------------------------------------------------------------------------------------------
    candidates = {}
    for name, lengths in LENGTHS.items():
        for length in lengths:
            candidates[(name, length)] = {sw: design_for(tech.device(name), length, sw, WIDE)[0] for sw in SWINGS}
    for name in ("sg13_hv_nmos", "sg13_hv_pmos", "sg13_lv_rf_nmos", "sg13_lv_rf_pmos"):
        mos = tech.device(name)
        candidates[(name, mos.lmin)] = {sw: design_for(mos, mos.lmin, sw, WIDE)[0] for sw in SWINGS}
    chosen_key = ("sg13_lv_nmos", L)
    best = candidates[chosen_key][0.8]
    results = {sw: design_for(nch, L, sw) for sw in SWINGS}
    searches = {sw: r[1] for sw, r in results.items()}
    designs = {sw: r[0] for sw, r in results.items()}
    d = designs[0.8]

    # ---- device choice ----------------------------------------------------------------------------------------------
    rep.heading("Device choice")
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
    rows = {k: {c_: r.get(c_, "") for c_ in [*first, "verdict"]} for k, r in rows.items()}
    rep.candidates(rows, f"sg13_lv_nmos, L = {L * 1e6:.2f} µm",
                   caption=(f"Minimum-current designs of the book's 2-D search (ideal sources) for ts = {eng(ota.TS, 's')} at 0.1 %, {eng(ota.VN, 'V')}rms, G = 2, FO = 1, for the three output swings "
                            f"(columns 2 to 4); the other columns describe the 0.8 V design. VDS = {ota.VDS:g} V, VSB = {ota.VTAIL:g} V for the n-channel pair (p-channel: its well at its source). "
                            f"The search runs over gm/ID from 3 to 28 S/A here (the book's figure: 5 to 28)."))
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
        The pair is the **LV n-channel device at L = {L * 1e6:.2f} µm**. The tail and the loads, which the book draws as ideal sources, get their devices further down, where their headroom is analysed.
    """)

    # ---- design: the search (Figure 6.13) ----------------------------------------------------------------
    rep.heading("Design")
    fig, (ax1, ax2, ax3) = figure(3, 1, size=(6.4, 8.8))
    for sw in SWINGS:
        style, width, color = STYLE[sw]
        s, dd = searches[sw], designs[sw]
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
              caption=f"The minima of Figure 6.13 (LV n-channel, L = {L * 1e6:.2f} µm, ideal sources). The 10 mV case is the small-signal design of Example 6.2, with ts = {eng(ota.TS, 's')} in place of "
                      f"ln(1/εd)/ωu; the book finds slewing times of 16 % (0.8 V) and 32 % (1.6 V) of ts.", digits=4)
    rep.table(["Quantity", "This design (0.8 V)", "Book (65 nm)"],
              [["gm/ID (S/A)", d["gm_id"], BOOK["gm_id"]], ["β", d["beta"], BOOK["beta"]], ["ID (mA)", d["ID"] * 1e3, BOOK["ID"] * 1e3],
               ["CLtot = 2 γn kT / (β v²od) (pF)", d["CLtot"] * 1e12, BOOK["CLtot"] * 1e12], ["W (µm)", d["W"] * 1e6, BOOK["W"] * 1e6],
               ["CFtot = CLtot / (FO·G + 1 − β) (fF)", d["CFtot"] * 1e15, BOOK["CFtot"] * 1e15], ["CS (pF)", d["CS"] * 1e12, BOOK["CS"] * 1e12],
               ["CL (pF)", d["CL"] * 1e12, BOOK["CL"] * 1e12], ["Cgd = W lookup(CGD_W) (fF)", d["Cgd"] * 1e15, float("nan")],
               ["CF = CFtot − Cgd (fF)", d["CF"] * 1e15, BOOK["CF"] * 1e15], ["SR = 2 ID / CLtot (V/ns)", d["SR"] / 1e9, BOOK["SR"] / 1e9],
               ["tslew = τ (X − 1) (ns)", d["tslew"] * 1e9, BOOK["tslew"] * 1e9], ["γn", d["gamma"], BOOK["gamma"]]],
              caption=f"The 800 mV design of the book's flow in the book's list of results; W is realized in {d['ng']} fingers.", digits=5)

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

    # ---- ngspice check of the book's design ----------------------------------------------------------------------------------
    rep.heading("ngspice check")
    a0 = d["g"] * d["L0"] / (1 + d["L0"])
    sa = simulate_design("book", nch, d, 0.8 / a0, step_to=0.8)
    op = sa["op"]
    f, fc, noise = sa["f"], sa["fc"], sa["noise"]
    t, vod, vf, ts_sim, vstep = sa["t"], sa["vod"], sa["vf"], sa["ts"], sa["vstep"]
    tr = sa["tr"]
    ia, ib = ota.channel_currents(nch, tr)      # channel currents of the model, without the displacement currents of Cgd and Cdb
    ta, tb = np.abs(tr["i(vma)"].real), np.abs(tr["i(vmb)"].real)
    vs = tr["v(s)"].real
    obs = observed_slewing(t, vod, d, t_step)
    dvdt = np.gradient(vod, t)
    window = (t >= obs["t_lo"]) & (t <= obs["t_hi"])        # where the slew rate is measured
    iA, iB = float(np.mean(ia[window])), float(np.mean(ib[window]))
    tA, tB = float(np.mean(ta[window])), float(np.mean(tb[window]))
    tail_i = 2 * d["ID"]
    steer = (iB - iA) / tail_i
    # the table-driven transient of the same circuit and input step
    ode_a = ota.TableOta(nch, d)
    ra = ode_a.step(vstep)
    vod_a = ra["vop"] - ra["vom"]
    v0m, vfm, errm, ts_ode = ota.settling_time(ra["t"], vod_a)
    obs_ode = observed_slewing(ra["t"], vod_a, d, t_step)
    model = ota.refined_model(nch, L, d)

    rep.text(f"""
        Figure 6.8's circuit with the 800 mV design: M1A and M1B of W = {eng(d['W'], 'm')} in {d['ng']} fingers, L = {eng(L, 'm')}, an ideal tail source of 2 ID = {eng(tail_i, 'A')}, ideal load
        sources and CMFB at {ota.bias_voltages(nch, d)['vocm']:.1f} V, CS = CL = {eng(d['CS'], 'F')}, CF = {eng(d['CF'], 'F')}, 50 MΩ gate bias at {ota.bias_voltages(nch, d)['vb']:.3f} V (DC only), and a
        differential input step at 1 ns of {vstep:.3f} V, which the secant iteration of the script sized to give an output step of exactly 800 mV (a small-signal gain would give
        {0.8 / a0:.3f} V; the step is {100 * (vstep * a0 / 0.8 - 1):+.1f} % from it). The 1.6 V design is not simulated: its output would swing from 0 to 1.6 V on a 1.2 V supply, as the book says.
    """)
    rep.compare([
        ("VGS (V)", d["VGS"], op["m1a_vgs"]), ("ID (mA)", d["ID"] * 1e3, op["m1a_id"] * 1e3), ("gm (mS)", d["gm"] * 1e3, op["m1a_gm"] * 1e3),
        ("gm/gds", d["gm_gds"], op["m1a_gm"] / op["m1a_gds"]), ("Cgs (fF)", d["Cgs"] * 1e15, op["m1a_cgs"] * 1e15), ("Cgd (fF)", d["Cgd"] * 1e15, op["m1a_cgd"] * 1e15),
        ("Cdb = Cdd − Cgd (fF)", d["Cdb"] * 1e15, (op["m1a_cdd"] - op["m1a_cgd"]) * 1e15),
    ], caption="Operating point of the 800 mV design: lookups against ngspice.")
    fu_lin = 1 / (2 * np.pi * d["tau"])
    book_err = max(abs(100 * (fc / fu_lin - 1)), abs(100 * (obs["SR"] / d["SR"] - 1)), abs(100 * (obs["t_end"] / d["tslew"] - 1)), abs(100 * (noise / ota.VN - 1)))
    rep.book_formula([
        ("Settling time to 0.1 % of a 0.8 V step (ns): the design value", ota.TS * 1e9, ts_sim * 1e9),
        ("Slew rate (V/ns): 2 ID / CLtot against the average slope between 15 % and 85 % of the slewed output excursion", d["SR"] / 1e9, obs["SR"] / 1e9),
        ("Time to the end of slewing (ns): τ (X − 1) against the time to reach vod,final − vod,lin", d["tslew"] * 1e9, obs["t_end"] * 1e9),
        ("Closed-loop −3 dB frequency (GHz): 1/(2π τ), τ from (6.37)", fu_lin / 1e9, fc / 1e9),
        ("Low-frequency gain |vod/vsd|: G L0/(1 + L0)", a0, sa["A0"]),
        ("Integrated output noise from 1 MHz (µV)", ota.VN * 1e6, noise * 1e6),
    ], caption=(f"The book's closed forms (6.30) to (6.37) and its noise equation against ngspice for the 800 mV design of the book's flow in a step response of {vstep:.3f} V (not counted in the "
                f"agreement of the section: they are formulas of the book). They leave out the drain junction Cdb in CLtot, the gate-bulk capacitance, rds and the share of the tail current that "
                f"the channels do not deliver to the output; with L0 = {d['L0']:.1f} (the book: about 6.7) they err by {abs(100 * (fc / fu_lin - 1)):.0f} % in the bandwidth and "
                f"{abs(100 * (obs['SR'] / d['SR'] - 1)):.0f} % in the slew rate."))
    h_model = model["A0"] * (1 - 1j * f / model["fz"]) / (1 + 1j * f / model["fp"])
    rep.compare([
        ("Low-frequency gain |vod/vsd|", model["A0"], sa["A0"]),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(f, h_model)[1] / 1e9, fc / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model["noise"] * 1e6, noise * 1e6),
        ("Final output step for the same input step (V)", vfm, vf),
        ("Settling time to 0.1 % of the final value (ns)", ts_ode * 1e9, ts_sim * 1e9),
        ("Slew rate (V/ns): average slope between 15 % and 85 % of the slewed excursion", obs_ode["SR"] / 1e9, obs["SR"] / 1e9),
        ("Time to the end of slewing (ns)", obs_ode["t_end"] * 1e9, obs["t_end"] * 1e9),
        ("Highest voltage of the tail node (V)", float(ra["vs"].max()), float(vs.max())),
        ("Input step that gives the 0.8 V output step (V)", ota.ode_settling(nch, d, None, 0.8, a0)["vstep"], vstep),
    ], labels=("Tables: refined model and transient", "ngspice"),
        caption=("The same circuit analysed from the tables alone: the refined small-signal model (drain junction Cdb, gate-bulk capacitance, rds: the first three rows) and the table-driven transient "
                 "of the circuit (nonlinear drain currents of the input pair from the tables, the tables' capacitances at the operating point: the rest), for the input step that the ngspice run "
                 "needed. The transient takes the share of the tail current that the channels deliver, which the closed forms assume to be all of it, from the circuit itself."))

    # Figure 6.14
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.0))
    tn = (t - ota.T_STEP) * 1e9 + 1.0
    ax1.plot(tn, vod * 1e3, color="#1f4e79", label="ngspice")
    ax1.plot((ra["t"] - ota.T_STEP) * 1e9 + 1.0, vod_a * 1e3, "--", color="#c55a11", linewidth=1.0, label="tables: transient")
    ax1.plot([t_step * 1e9 + ts_sim * 1e9], [vod[np.argmin(abs(t - t_step - ts_sim))] * 1e3], "o", color="#c55a11", markerfacecolor="none")
    ax1.annotate(f"ts = {ts_sim * 1e9:.2f} ns", ((t_step + ts_sim) * 1e9, vod[np.argmin(abs(t - t_step - ts_sim))] * 1e3), textcoords="offset points", xytext=(-52, -22), fontsize=8)
    ax1.set_ylabel("vod (mV)")
    ax1.set_xlim(0.8, 2.2)
    ax1.set_ylim(-60, 900)
    ax1.legend(fontsize=7, loc="lower right")
    ax2.plot(tn, dvdt / 1e9, color="#1f4e79", label="ngspice")
    ax2.plot([t_step * 1e9, t_step * 1e9 + d["tslew"] * 1e9, t_step * 1e9 + d["tslew"] * 1e9], [d["SR"] / 1e9, d["SR"] / 1e9, 0], color="black", linewidth=2.0, label="computed SR and tslew")
    ax2.plot([t_step * 1e9 + obs["t_end"] * 1e9], [0], "o", color="#c55a11", markerfacecolor="none", label="output at vod,final − vod,lin")
    ax2.set_ylabel("dvod/dt (V/ns)")
    ax2.set_ylim(-0.2, 4)
    ax2.set_xlim(0.8, 2.2)
    ax2.legend(fontsize=7, loc="upper right")
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "fig6_14", "Cf. the book's Figure 6.14: the 800 mV design in ngspice and in the table-driven transient. Top: differential output, with the 0.1 % settling instant marked. Bottom: its time derivative, "
                               "with the slew rate and slewing time of the design (black) and the instant at which the output reaches the level where the model ends slewing (circle).")

    # currents
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.4))
    ax1.plot(tn, ia / tail_i, color="#c55a11", label="M1A, channel (turned off by the step)")
    ax1.plot(tn, ib / tail_i, color="#1f4e79", label="M1B, channel (turned on)")
    ax1.plot(tn, (ia + ib) / tail_i, color="gray", linestyle="--", linewidth=1.0, label="sum of the channels")
    ax1.plot(tn, ta / tail_i, color="#c55a11", linewidth=0.8, linestyle=":", label="M1A, drain terminal")
    ax1.plot(tn, tb / tail_i, color="#1f4e79", linewidth=0.8, linestyle=":", label="M1B, drain terminal")
    ax1.axhline(1.0, color="gray", linewidth=0.6)
    ax1.set_ylabel(r"Current / (2 $I_D$)")
    ax1.set_xlim(0.8, 2.2)
    ax1.set_ylim(-0.05, 1.45)
    ax1.legend(fontsize=7, loc="upper right")
    ax2.plot(tn, vs, color="#548235", label="ngspice")
    ax2.plot((ra["t"] - ota.T_STEP) * 1e9 + 1.0, ra["vs"], "--", color="#c55a11", linewidth=1.0, label="tables: transient")
    ax2.set_ylabel("Tail node voltage (V)")
    ax2.set_xlim(0.8, 2.2)
    ax2.legend(fontsize=7, loc="upper right")
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "currents", "Currents of the two input devices as a fraction of the tail current, and the voltage of the tail node, in the 800 mV step response: the channel current "
                                "of the model (solid) and the current through the drain terminal (dotted), which also carries the charging currents of Cgd and Cdb. During the slewing plateau the "
                                "channel of the 'off' device is closed, while the tail node, pushed up by the step, gives back charge through its capacitance.")
    rep.text(f"""
        **The settling time agrees with the specification: {eng(ts_sim, 's')} in ngspice against {eng(ota.TS, 's')} ({100 * (ts_sim / ota.TS - 1):+.1f} %), the book's {eng(BOOK['ts_sim'], 's')}.**
        The slew rate in the plateau is {100 * (1 - obs['SR'] / d['SR']):.0f} % below 2 ID/CLtot, the same two causes as in the book, now quantified. (1) The drain junction capacitance
        ({eng(d['Cdb'], 'F')}, {100 * d['Cdb'] / d['CLtot']:.0f} % of CLtot) is not in CLtot of the design. (2) The pair does not deliver the whole tail current to the output: the channel of M1A is
        closed ({100 * iA / tail_i:.1f} % of 2 ID) and that of M1B carries {100 * iB / tail_i:.0f} %, so the channels steer {100 * steer:.0f} % of 2 ID; the remaining {100 * (1 - (iA + iB) / tail_i):.0f} % charges the tail node,
        which the step pushes up from {vs[np.searchsorted(t, ota.T_STEP) - 1]:.3f} V to {np.max(vs):.3f} V. The table-driven transient reproduces this from the tables alone: it has the tail node at {np.max(ra['vs']):.3f} V and a slew rate of
        {obs_ode['SR'] / 1e9:.2f} V/ns against the {obs['SR'] / 1e9:.2f} V/ns observed. The currents through the drain terminals ({100 * tA / tail_i:.0f} % and {100 * tB / tail_i:.0f} % of 2 ID in the plateau) look as if M1A kept conducting,
        but the difference is the displacement current of Cgd and Cdb, which flows through the terminal and not in the channel: the dotted curves of the figure are not the currents that charge the load.
        The derivative of the output has the initial spike of the book's Figure 6.14(b): the tail capacitance releases its charge into the pair ({100 * (np.max(ia + ib) / tail_i - 1):.0f} % above 2 ID in the channels at the peak).
        The end of slewing in the model comes {1e12 * (obs['t_end'] - d['tslew']):.0f} ps late, and the linear settling that follows is faster than (6.34) assumes: the refined pole, which has Cdb and rds in it, is
        {100 * (model['fp'] / fu_lin - 1):+.0f} % from the book's (ngspice {100 * (fc / fu_lin - 1):+.0f} %), and the noise is {100 * (noise / ota.VN - 1):+.0f} % from the specification for the same reasons as in Example 6.2. The slower slewing and the faster linear settling
        nearly cancel in ts.
    """)

    # ---- the circuit with transistors ----------------------------------------------------------------------------------------------
    rep.heading("Tail and loads as transistors: the swing at 1.2 V")
    vocm_a = ota.VTAIL + ota.VDS
    real_a = real_roles(d, nch, pch, STUDY_LOAD_L, ota.VTAIL, vocm_a)
    rb_a = ota.real_bias("ex6_03_book_real_dc", nch, d, nch, real_a["tail"], pch, real_a["load"])
    sar = simulate_design("book_real", nch, d, vstep, real=rb_a)
    ode_ar = ota.TableOta(nch, d, real_a)
    rar = ode_ar.step(vstep)
    vod_ar = rar["vop"] - rar["vom"]
    rep.text(f"""
        With ideal sources the output of the 800 mV design reaches {ota.bias_voltages(nch, d)['vocm'] + 0.4:.1f} V, the supply, and nothing stops it. With transistors the same design
        (tail {real_a['tail_mos'].name}, {eng(real_a['tail']['W'], 'm')}, at its lowest inversion level; loads {real_a['load_mos'].name}, L = {eng(real_a['load']['L'], 'm')}, {eng(real_a['load']['W'], 'm')}, at the strongest inversion
        that keeps {margin * 1e3:.0f} mV above VDSAT at the book's {ota.VDD - vocm_a:.1f} V of VSD; the book's bias, with the ideal common-mode feedback of Example 6.2 in parallel with the loads) gives, for the same input step of {vstep:.3f} V,
        an output step of {sar['vf']:.3f} V (the tables' transient: {float(vod_ar[-1]):.3f} V). The load of the rising output runs into the triode region before the output gets to the supply, and the loads
        and the tail also add noise and capacitance:
    """)
    rep.circuits([
        ("Final output step for the same input step (V)", vf, sar["vf"]),
        ("Settling time to 0.1 % of the final value (ns)", ts_sim * 1e9, sar["ts"] * 1e9),
        ("Closed-loop −3 dB frequency (GHz)", fc / 1e9, sar["fc"] / 1e9),
        ("Low-frequency gain |vod/vsd|", sa["A0"], sar["A0"]),
        ("Integrated output noise from 1 MHz (µV)", noise * 1e6, sar["noise"] * 1e6),
    ], labels=("Ideal current sources", "Transistor tail and loads"),
        caption="The book's 800 mV design with ideal sources and with the tail and the loads as transistors, at the same input step (two ngspice circuits compared with each other).")

    # the headroom: what the swing leaves for the three roles
    vs_t = VS_REAL
    g_tail = ota.tail_inversion(nch, L, vs_t)
    tail_spec = (nch, L, g_tail)
    pair_vdsat = float(nch.lookup("VDSAT", GM_ID=18.0, L=L, VDS=0.16, VSB=vs_t))      # of the pair at its lowest output (VDS about 0.16 V)
    tail_vdsat = float(nch.lookup("VDSAT", GM_ID=g_tail, L=L, VDS=vs_t, VSB=0.0))
    floor_tail = float(np.nanmin(nch.lookup("VDSAT", GM_ID=ota.ROLE_GM_ID[ota.ROLE_GM_ID <= ota.ROLE_GM_MAX], L=L, VDS=0.15, VSB=0.0)))
    floor_pair = float(np.nanmin(nch.lookup("VDSAT", GM_ID=ota.ROLE_GM_ID[ota.ROLE_GM_ID <= ota.ROLE_GM_MAX], L=L, VDS=0.15, VSB=vs_t)))
    gs_all = ota.ROLE_GM_ID[ota.ROLE_GM_ID <= ota.ROLE_GM_MAX]
    study = []
    for S in STUDY_SWINGS:
        plan = ota.room_for_loads(vs_t, S, pair_vdsat, margin)
        g_l = ota.lowest_inversion(pch, STUDY_LOAD_L, plan["vsd"], plan["load_vdsat_max"], vdsat_at=plan["vsd_min"])
        floor = float(np.nanmin(pch.lookup("VDSAT", GM_ID=gs_all, L=STUDY_LOAD_L, VDS=max(plan["vsd_min"], 0.05), VSB=0.0)))
        real_d, real_r = None, None
        if g_l is not None:
            real_d, real_r = ota.design_for_settling(nch, L, vs_t, plan["vocm"], (pch, STUDY_LOAD_L, g_l), tail_spec, S, ota.TS)[:2]
        ideal_d = ota.design_for_settling(nch, L, ota.VTAIL, vocm_a, None, None, S, ota.TS)[0]
        works = real_d is not None and real_r["load"]["gds_ratio"] <= ota.LOAD_GDS_FRACTION
        study.append({"S": S, "plan": plan, "g_l": g_l, "floor": floor, "d": real_d, "real": real_r, "ideal": ideal_d, "works": works})
    S_c = max(r["S"] for r in study if r["works"])
    rep.text(f"""
        **Where the swing goes.** The three roles stack between the rails: the tail node, the lowest output above it (the pair's VDS) and the highest output below the supply (the loads' VSD)
        add up to the supply minus the swing, VDD − S, because each output moves by S/2 about the common mode. Every device keeps {margin * 1e3:.0f} mV above its VDSAT at its extreme. The tail takes
        {vs_t:.2f} V at gm/ID = {g_tail:.1f} S/A (its VDSAT, {tail_vdsat:.2f} V, hardly falls with weaker inversion), the pair
        {pair_vdsat + margin:.2f} V (VDSAT {pair_vdsat:.2f} V at gm/ID = 18 S/A), and the common mode is placed so that the loads get what is left. At the book's 0.8 V that is
        {ota.room_for_loads(vs_t, 0.8, pair_vdsat, margin)['vsd_min']:.3f} V of VSD for the loads, less than the {study[-1]['floor']:.3f} V of VDSAT that even their weakest inversion has: **with that margin no p-channel
        load, at any length or inversion level, can deliver the book's 0.8 V at 1.2 V.** (The book says the same of its 1.6 V design.) Without any margin the three saturation voltages at their weakest-inversion
        floors ({floor_tail:.3f} V for the tail, {floor_pair:.3f} V for the pair, {study[-1]['floor']:.3f} V for the loads) would take {floor_tail + floor_pair + study[-1]['floor']:.3f} V of the {ota.VDD - 0.8:.1f} V that remain, which leaves {1e3 * (ota.VDD - 0.8 - floor_tail - floor_pair - study[-1]['floor']):.0f} mV
        of slack for three devices and exists only in a corner where every device is at gm/ID = {ota.ROLE_GM_MAX:g} S/A, the loads' noise equals the pair's and their widths run to many millimetres: not a design (the swing study shows where the designs end). The loads' VDSAT sets their inversion level, and their inversion level their noise:
        gm/ID rises as VDSAT falls, and a load at the weak-inversion end of the range has as much thermal-noise current as an input device. The table follows the least current that meets ts, the noise
        and the swing with the transistor tail and loads as the swing grows, against the ideal-source circuit.
    """)
    rows = []
    for r in study:
        pl, dd, di = r["plan"], r["d"], r["ideal"]
        verdict = ("no load: the VDSAT allowed is below what the weakest inversion has" if r["g_l"] is None else
                   "headroom exists, no design meets ts and the noise" if dd is None else
                   f"a design exists, but the loads would take {100 * r['real']['load']['gds_ratio']:.0f} % of the pair's conductance" if not r["works"] else
                   "chosen: the largest swing that works" if r["S"] == S_c else "")
        rows.append([r["S"], pl["vds_min"], pl["vsd_min"], pl["load_vdsat_max"], r["floor"], r["g_l"] if r["g_l"] is not None else float("nan"),
                     dd["gm_id"] if dd else float("nan"), dd["ID"] * 1e3 if dd else float("nan"), di["ID"] * 1e3 if di else float("nan"),
                     dd["ID"] / di["ID"] if dd and di else float("nan"), verdict])
    rep.table(["Swing (V)", "pair VDS at the lowest output (V)", "load VSD at the highest output (V)", "VDSAT the load may have (V)", "VDSAT of the weakest inversion (V)",
               "load gm/ID (S/A)", "pair gm/ID (S/A)", "ID, transistors (mA)", "ID, ideal sources (mA)", "ratio", "verdict"], rows,
              caption=f"The swing study: for each differential output swing the common mode that gives the loads the most room (the tail node at {vs_t:.2f} V; every device {margin * 1e3:.0f} mV above its VDSAT), the loads' inversion level "
                      f"(L = {eng(STUDY_LOAD_L, 'm')}) and the least-current design that meets ts = {eng(ota.TS, 's')}, {eng(ota.VN, 'V')}rms and the swing by the table-driven transient; "
                      f"the ideal-source circuit at the book's bias for comparison.", digits=3, align="r" * 10 + "l")
    fig, ax = figure(1, 1, size=(6.0, 4.0))
    xs = [r["S"] for r in study if r["ideal"]]
    ax.plot(xs, [r["ideal"]["ID"] * 1e3 for r in study if r["ideal"]], "-o", color="#548235", markerfacecolor="none", label="ideal sources")
    ok = [r for r in study if r["works"]]
    ax.plot([r["S"] for r in ok], [r["d"]["ID"] * 1e3 for r in ok], "-o", color="#1f4e79", markerfacecolor="none", label="transistor tail and loads")
    bad = [r for r in study if r["d"] is not None and not r["works"]]
    if bad:
        last = ok[-1]
        ax.plot([last["S"]] + [r["S"] for r in bad], [last["d"]["ID"] * 1e3] + [r["d"]["ID"] * 1e3 for r in bad], ":", color="#1f4e79", linewidth=1.0)
        ax.plot([r["S"] for r in bad], [r["d"]["ID"] * 1e3 for r in bad], "x", color="#c55a11", label="design exists, loads take too much of the loop gain")
    chosen = [r for r in study if r["S"] == S_c][0]
    ax.plot([S_c], [chosen["d"]["ID"] * 1e3], "o", color="#1f4e79", markersize=7, label=f"chosen: {S_c:g} V")
    ax.axvline(0.8, color="gray", linestyle=":", linewidth=1.0)
    ax.text(0.797, ax.get_ylim()[1] * 0.9, "book's swing", rotation=90, ha="right", va="top", color="gray", fontsize=8)
    ax.set_xlabel("Differential output swing (V)")
    ax.set_ylabel("Least ID of each input device (mA)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left")
    rep.figure(fig, "swing", "The cost of swing: the least drain current per input device that meets ts = 1.1 ns, 100 µV and the swing, against the swing, for ideal sources and for transistor tail and loads. "
                             "The transistor curve ends where the loads can no longer keep the loop gain or be given a VDSAT that fits above the highest output.")

    # the load length: the figure of merit
    plan_c = ota.room_for_loads(vs_t, S_c, pair_vdsat, margin)
    vocm_c = plan_c["vocm"]
    lstudy = ota.load_length_study(pch, LOAD_LENGTHS, plan_c["vsd"], plan_c["vsd_min"],
                                   lambda spec: ota.design_for_settling(nch, L, vs_t, vocm_c, spec, tail_spec, S_c, ota.TS)[:2])
    pick = ota.pick_load(lstudy)
    c, real = pick["d"], pick["real"]
    tail, load = real["tail"], real["load"]
    load_name, tail_name = real["load_mos"].name, real["tail_mos"].name
    others = ota.other_devices(real, c)
    rows = {}
    for r in lstudy:
        key = f"{load_name}, L = {r['L'] * 1e6:.2f} µm"
        if r["d"] is None:
            rows[key] = {"gm/ID (S/A)": float("nan"), "verdict": "no design"}
            continue
        ld, dd = r["real"]["load"], r["d"]
        verdict = (f"least current of the lengths that keep the loads' conductance at or below {100 * ota.LOAD_GDS_FRACTION:.0f} % of the pair's" if r is pick else
                   f"ID × {dd['ID'] / c['ID']:.2f}: the loads take {100 * ld['gds_ratio']:.0f} % of the pair's conductance" if ld["gds_ratio"] > ota.LOAD_GDS_FRACTION else
                   f"ID × {dd['ID'] / c['ID']:.2f}: longer channel")
        rows[key] = {"gm/ID (S/A)": ld["gm_id"], "VDSAT (V)": ld["VDSAT"], "gds / gds of the pair": ld["gds_ratio"], "noise power / the pair's": ld["noise_ratio"],
                     "Cdd (fF)": ld["Cdd"] * 1e15, "pair gm/ID (S/A)": dd["gm_id"], "OTA ID (mA)": dd["ID"] * 1e3, "static error (%)": 100 * dd["eps_s_exact"], "verdict": verdict}
    rep.candidates(rows, f"{load_name}, L = {pick['L'] * 1e6:.2f} µm",
                   caption=(f"Loads for the {S_c:g} V swing: the p-channel device at VSD = {plan_c['vsd']:.3f} V (common mode {vocm_c:.3f} V), at the strongest inversion whose VDSAT fits above the highest output ({plan_c['vsd_min']:.3f} V of VSD "
                            f"with {margin * 1e3:.0f} mV of margin), for each length; the last columns are the whole OTA re-sized for ts, the noise and the swing with that load. The load carries ID."))
    rows = {name: ota.role_row(r, "load", c) for name, r in others["load"].items()}
    for name, row in rows.items():
        r = others["load"][name]
        row["verdict"] = ("same design; the RF layout gains nothing at 1 GHz" if "_rf_" in name and name != load_name else
                          f"needs a 3.3 V supply (thick oxide), here at its own VSD = {r['VDS']:.2f} V: area × {r['area'] / load['area']:.1f}, noise × {r['noise_ratio'] / load['noise_ratio']:.2f}" if "_hv_" in name else
                          "least current that keeps the loop gain")
    rep.candidates(rows, load_name, caption=f"The load role: the chosen device and the PDK's variants at ID = {eng(load['ID'], 'A')}. The 3.3 V device is shown for information.")
    rows = {name: ota.role_row(r, "tail", c) for name, r in others["tail"].items()}
    for name, row in rows.items():
        r = others["tail"][name]
        row["verdict"] = ("same design; the RF layout gains nothing at 1 GHz" if "_rf_" in name and name != tail_name else
                          f"needs a 3.3 V supply (thick oxide), here at its own VDS = {r['VDS']:.2f} V: area × {r['area'] / tail['area']:.1f}, Cdd × {r['Cdd'] / tail['Cdd']:.1f}" if "_hv_" in name else
                          "smallest device that keeps its headroom")
    rep.candidates(rows, tail_name, caption=f"The tail role: 2 ID = {eng(tail['ID'], 'A')} with its drain at {vs_t:.2f} V, at the strongest inversion that keeps {margin * 1e3:.0f} mV above VDSAT, at the shortest L.")

    swing_scale = S_c / 0.8
    nxt = study[[r['S'] for r in study].index(S_c) + 1]
    nxt_text = ("there is no load whose VDSAT fits" if nxt["g_l"] is None else
                "no inversion level of the pair meets ts and the noise" if nxt["d"] is None else
                f"the loads need gm/ID = {nxt['g_l']:.1f} S/A, the current rises to {eng(nxt['d']['ID'], 'A')} and the loads would take {100 * nxt['real']['load']['gds_ratio']:.0f} % of the pair's conductance")
    rep.text(f"""
        **The swing is scaled from 0.8 V to {S_c:g} V ({100 * (1 - swing_scale):.1f} % less), the largest of the swings studied at which a design exists.** At {nxt['S']:g} V {nxt_text}; at 0.8 V there is no load. The price is in the table: the loads' noise
        ({100 * load['noise_ratio']:.0f} % of an input device's, at gm/ID = {load['gm_id']:.1f} S/A) and their capacitance ({eng(load['Cdd'], 'F')} per output), the tail's capacitance at the source node
        ({eng(tail['Cdd'], 'F')}), and the pair's lowered VDS at the lowest output make the current {c['ID'] / [r for r in study if r['S'] == S_c][0]['ideal']['ID']:.1f} times what the ideal-source circuit needs for the same swing and
        {c['ID'] / d['ID']:.2f} times the book flow's ({eng(c['ID'], 'A')} against {eng(d['ID'], 'A')}). A smaller swing is cheaper (figure): the swing is the least scaling that works,
        not the best compromise. The load length is the shortest at which the loads' conductance stays at or below {100 * ota.LOAD_GDS_FRACTION:.0f} % of the pair's, **L = {eng(load['L'], 'm')}**; the table lists the lengths. The
        tail is the n-channel device at the shortest channel; the RF variants give the same devices and the 3.3 V devices are listed for information only.
    """)

    # ---- the design to build -------------------------------------------------------------------------------------------------------
    rep.heading("Design of the transistor circuit")
    rows = [
        ["Swing (V)", 0.8, S_c],
        ["Tail node, output common mode (V)", f"{ota.VTAIL:.2f}, {vocm_a:.2f}", f"{vs_t:.2f}, {vocm_c:.3f}"],
        ["gm/ID (S/A)", d["gm_id"], c["gm_id"]],
        ["β/βmax", d["beta_rel"], c["beta_rel"]],
        ["ID of each input device (mA)", d["ID"] * 1e3, c["ID"] * 1e3],
        ["Input pair W (µm)", d["W"] * 1e6, c["W"] * 1e6],
        ["CS = CL (pF)", d["CS"] * 1e12, c["CS"] * 1e12],
        ["CF (fF)", d["CF"] * 1e15, c["CF"] * 1e15],
        ["Tail: 2 ID (mA), W (µm)", f"ideal, {2 * d['ID'] * 1e3:.2f}", f"{tail['ID'] * 1e3:.2f} mA, {tail['W'] * 1e6:.0f} µm ({tail_name}, L = {tail['L'] * 1e6:.2f} µm, gm/ID = {tail['gm_id']:.1f} S/A)"],
        ["Loads: ID each (mA), W (µm)", f"ideal, {d['ID'] * 1e3:.2f}", f"{load['ID'] * 1e3:.2f} mA, {load['W'] * 1e6:.0f} µm ({load_name}, L = {load['L'] * 1e6:.2f} µm, gm/ID = {load['gm_id']:.1f} S/A)"],
    ]
    rep.table(["", "Book's design (ideal sources)", "Transistor circuit"], rows,
              caption="The book's 800 mV design and the circuit with transistors, sized for the largest swing that works.", digits=4, align="lrr")
    rb_c = ota.real_bias("ex6_03_real_dc", nch, c, nch, tail, pch, load)
    model_c = c["refined"]
    a0_c = model_c["A0"]
    sc = simulate_design("real", nch, c, c["vstep"] if "vstep" in c else S_c / a0_c, real=rb_c, step_to=S_c)
    sci = simulate_design("c_ideal", nch, c, sc["vstep"])
    op_c = sc["op"]
    ode_c = ota.TableOta(nch, c, real)
    rc = ode_c.step(sc["vstep"])
    vod_c = rc["vop"] - rc["vom"]
    res_c = ota.ode_settling(nch, c, real, S_c, a0_c)       # the input step the tables predict for the swing
    wf_ng, wf_ode = waveform_figures(sc["t"], sc["vod"]), waveform_figures(rc["t"], vod_c)
    v0c, vfc, errc, ts_c_ode = ota.settling_time(rc["t"], vod_c)
    hm_ng = ota.headroom_margins(nch, real, c, sc["tr"]["v(op)"].real, sc["tr"]["v(om)"].real, sc["tr"]["v(ip)"].real, sc["tr"]["v(im)"].real, sc["tr"]["v(s)"].real)
    x = rc["x"]
    hm_ode = ota.headroom_margins(nch, real, c, x[:, 2], x[:, 3], x[:, 0], x[:, 1], x[:, 4])
    rep.text(f"""
        **ngspice.** Figure 6.8 with the transistor design: the pair M1A and M1B of W = {eng(c['W'], 'm')} ({c['ng']} fingers), the tail ({tail_name}, W = {eng(tail['W'], 'm')}, {tail['ng']} fingers, gate at {rb_c['vgt']:.3f} V so that it carries {eng(op_c['mt_id'], 'A')})
        and the two loads ({load_name}, W = {eng(load['W'], 'm')}, gate at {rb_c['vgl']:.3f} V, {eng(op_c['mla_id'], 'A')} each); CS = CL = {eng(c['CS'], 'F')}, CF = {eng(c['CF'], 'F')}; the pair's gate bias is solved so that the source node sits at
        {op_c['v(s)']:.3f} V; the output common mode is held at {vocm_c:.3f} V by the ideal feedback of Example 6.2. The differential input step of {sc['vstep']:.3f} V at 1 ns was found by iteration to give the {S_c:g} V output step
        (the tables' transient predicts {res_c['vstep']:.3f} V, {100 * (res_c['vstep'] / sc['vstep'] - 1):+.1f} % from it).
    """)
    rep.compare([
        ("Pair: VGS (V)", c["VGS"], op_c["m1a_vgs"]),
        ("Pair: ID (mA)", c["ID"] * 1e3, op_c["m1a_id"] * 1e3),
        ("Pair: gm (mS)", c["gm"] * 1e3, op_c["m1a_gm"] * 1e3),
        ("Pair: gm/gds", c["gm_gds"], op_c["m1a_gm"] / op_c["m1a_gds"]),
        ("Pair: Cgs (fF)", c["Cgs"] * 1e15, op_c["m1a_cgs"] * 1e15),
        ("Pair: Cgd (fF)", c["Cgd"] * 1e15, op_c["m1a_cgd"] * 1e15),
        ("Pair: Cdb = Cdd − Cgd (fF)", c["Cdb"] * 1e15, (op_c["m1a_cdd"] - op_c["m1a_cgd"]) * 1e15),
        ("Tail: VGS for 2 ID (V)", tail["VGS"], rb_c["vgt"]),
        ("Tail: gm/gds", tail["gm"] / tail["gds"], op_c["mt_gm"] / op_c["mt_gds"]),
        ("Tail: Cdd (fF)", tail["Cdd"] * 1e15, op_c["mt_cdd"] * 1e15),
        ("Load: ID at the lookup's VSG (mA)", load["ID"] * 1e3, op_c["mla_id"] * 1e3),
        ("Load: gm/gds", load["gm"] / load["gds"], op_c["mla_gm"] / op_c["mla_gds"]),
        ("Load: VDSAT (V)", load["VDSAT"], op_c["mla_vdsat"]),
        ("Load: Cdd (fF)", load["Cdd"] * 1e15, op_c["mla_cdd"] * 1e15),
    ], caption="Operating point of the transistor design: lookups against ngspice, for the three roles.")
    h_c = model_c["A0"] * (1 - 1j * sc["f"] / model_c["fz"]) / (1 + 1j * sc["f"] / model_c["fp"])
    rep.compare([
        ("Low-frequency gain |vod/vsd|", model_c["A0"], sc["A0"]),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(sc["f"], h_c)[1] / 1e9, sc["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model_c["noise"] * 1e6, sc["noise"] * 1e6),
        ("Final output step for the same input step (V)", wf_ode["vf"], wf_ng["vf"]),
        ("Settling time to 0.1 % of the final value (ns)", ts_c_ode * 1e9, sc["ts"] * 1e9),
        ("Slew rate (V/ns): average slope between 20 % and 60 % of the final value", wf_ode["slope"] / 1e9, wf_ng["slope"] / 1e9),
        ("Time to 90 % of the final value (ns)", wf_ode["t90"] * 1e9, wf_ng["t90"] * 1e9),
        ("Highest voltage of the tail node (V)", float(rc["vs"].max()), float(sc["tr"]["v(s)"].real.max())),
        (f"Input step that gives the {S_c:g} V output step (V)", res_c["vstep"], sc["vstep"]),
    ], labels=("Tables: refined model and transient", "ngspice"),
        caption="The transistor design analysed from the tables alone, against ngspice for the same input step: the refined small-signal model with the loads' conductance, drain capacitance and "
                "thermal noise (first three rows) and the table-driven transient with the tail and the loads as transistors (the rest).")
    rep.circuits([
        ("Final output step for the same input step (V)", sci["vf"], sc["vf"]),
        ("Settling time to 0.1 % of the final value (ns)", sci["ts"] * 1e9, sc["ts"] * 1e9),
        ("Closed-loop −3 dB frequency (GHz)", sci["fc"] / 1e9, sc["fc"] / 1e9),
        ("Low-frequency gain |vod/vsd|", sci["A0"], sc["A0"]),
        ("Integrated output noise from 1 MHz (µV)", sci["noise"] * 1e6, sc["noise"] * 1e6),
    ], labels=("Ideal current sources", "Transistor tail and loads"),
        caption="The transistor design's pair and capacitors with ideal sources and with the transistors, at the same input step (two ngspice circuits compared with each other).")
    rep.table(["Saturation margin (V)", "tables: transient", "ngspice", "required"],
              [["Loads: VSD − VDSAT, smallest over the step", hm_ode["min_load"], hm_ng["min_load"], "> 0"],
               ["Pair: VDS − VDSAT of the lower output, smallest", hm_ode["min_pair"], hm_ng["min_pair"], "> 0"],
               ["Tail: VDS − VDSAT, smallest", hm_ode["min_tail"], hm_ng["min_tail"], "> 0"]],
              caption=f"Whether the three roles stay saturated through the whole step: each margin is the drain-source voltage minus the VDSAT that the tables give at the instantaneous gate and drain voltages. The design aims at {margin * 1e3:.0f} mV at the extremes.",
              digits=3, align="lrrr")

    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.2))
    tn_c = (sc["t"] - ota.T_STEP) * 1e9 + 1.0
    ax1.plot(tn_c, sc["vod"] * 1e3, color="#1f4e79", label="ngspice, transistors")
    ax1.plot((rc["t"] - ota.T_STEP) * 1e9 + 1.0, vod_c * 1e3, "--", color="#c55a11", linewidth=1.0, label="tables: transient")
    ax1.plot((sci["t"] - ota.T_STEP) * 1e9 + 1.0, sci["vod"] * 1e3, ":", color="#548235", linewidth=1.2, label="ngspice, ideal sources")
    ax1.plot([t_step * 1e9 + sc["ts"] * 1e9], [sc["vod"][np.argmin(abs(sc["t"] - t_step - sc["ts"]))] * 1e3], "o", color="#c55a11", markerfacecolor="none")
    ax1.annotate(f"ts = {sc['ts'] * 1e9:.2f} ns", ((t_step + sc["ts"]) * 1e9, sc["vod"][np.argmin(abs(sc["t"] - t_step - sc["ts"]))] * 1e3), textcoords="offset points", xytext=(-52, -22), fontsize=8)
    ax1.set_ylabel("vod (mV)")
    ax1.set_xlim(0.8, 2.4)
    ax1.legend(fontsize=7, loc="lower right")
    tr_c = sc["tr"]
    ax2.plot(tn_c, (tr_c["v(op)"].real), color="#1f4e79", label="op, ngspice")
    ax2.plot(tn_c, (tr_c["v(om)"].real), color="#548235", label="om, ngspice")
    ax2.plot((rc["t"] - ota.T_STEP) * 1e9 + 1.0, rc["vop"], "--", color="#c55a11", linewidth=1.0, label="tables: transient")
    ax2.plot((rc["t"] - ota.T_STEP) * 1e9 + 1.0, rc["vom"], "--", color="#c55a11", linewidth=1.0)
    ax2.axhline(ota.VDD - load["VDSAT"] - margin, color="gray", linestyle=":", linewidth=1.0)
    ax2.text(2.38, ota.VDD - load["VDSAT"] - margin + 0.012, "highest output at which the load keeps its margin", fontsize=7, color="gray", ha="right")
    ax2.axhline(vs_t + c["VDSAT"] + margin, color="gray", linestyle=":", linewidth=1.0)
    ax2.text(0.82, vs_t + c["VDSAT"] + margin + 0.012, "lowest output at which the pair keeps its margin", fontsize=7, color="gray", ha="left")
    ax2.set_ylabel("Output voltages (V)")
    ax2.set_xlim(0.8, 2.4)
    ax2.legend(fontsize=7, loc="center right")
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "real", f"The transistor design's {S_c:g} V step in ngspice and in the tables' transient. Top: differential output (the ideal-source circuit for the same pair and input step dotted). Bottom: the two outputs against "
                            f"the voltages at which the load and the pair would leave saturation with the margin of the design.")
    rep.text(f"""
        **The circuit with transistors meets the specification at the scaled swing.** The output step is {sc['vf']:.3f} V (the swing, by the choice of the input step), the 0.1 % settling time {eng(sc['ts'], 's')}
        ({100 * (sc['ts'] / ota.TS - 1):+.1f} % from the specified {eng(ota.TS, 's')}; the tables' transient says {eng(ts_c_ode, 's')} for the same input step) and the integrated output noise {sc['noise'] * 1e6:.0f} µV
        ({100 * (sc['noise'] / ota.VN - 1):+.1f} % from {ota.VN * 1e6:g} µV; the tables predict {model_c['noise'] * 1e6:.0f} µV: from 3 GHz upwards the simulated p-channel loads have more noise than the tables' thermal
        density, which the prediction does not contain; Example 6.2 shows that the excess comes with the loads). All three roles stay saturated through the step (second table of margins). The transistor circuit needs {eng(c['ID'], 'A')} per input device and
        {eng(tail['ID'], 'A')} in the tail, in {eng(c['W'], 'm')} of pair, {eng(tail['W'], 'm')} of tail and {eng(2 * load['W'], 'm')} of load; the same pair with ideal sources
        has {abs(100 * (sci['noise'] / sc['noise'] - 1)):.0f} % less noise and settles {abs(100 * (sci['ts'] / sc['ts'] - 1)):.0f} % faster: the loads cost bandwidth and add noise, and the sizing has them in it.
    """)

    # ---- differences ----------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The device is the LV n-channel transistor at L = {eng(L, 'm')} (100 nm in the book); G, FO, ts and the noise are the book's.",
        f"**The swing is scaled** (0.8 V to {S_c:g} V) for the circuit with transistors, because no p-channel load can keep its saturation voltage within the {ota.VDD:g} V supply at 0.8 V (swing study); the book's ideal sources allow it. "
        f"The largest swing that works depends on two rules of this study, the {ota.SATURATION_MARGIN * 1e3:.0f} mV margin above VDSAT and the {100 * ota.LOAD_GDS_FRACTION:.0f} % conductance limit of the loads: a larger margin lowers it, a smaller one raises it a little. "
        f"The book's design (ideal sources, 0.8 V) is sized and simulated as well. ts is not scaled: the specification is feasible.",
        f"The noise factor γn is the table's value at the optimum ({d['gamma']:.3f} for 0.8 V, found by iterating the search; the book fixes 0.7). The self-consistent β is interpolated between the grid points where β(actual) crosses β(assumed) "
        "in place of the book's nearest grid point; the grids are the book's (gm/ID in steps of 0.01 S/A, β from 0.25 βmax in steps of 0.001), so the minima agree with the book's method to its resolution.",
        "The corrected (6.34), (6.35) and (6.37) of the errata are used (the book's own Matlab code has the corrected sign, `X - 1 - log(ed*X)`).",
        f"The 1.6 V swing is sized but not simulated (its output swings through the whole 1.2 V supply, as the book notes). The small-signal case reproduces the design of Example 6.2's book flow ({designs[0.01]['ID'] * 1e3:.3f} mA against {1e3 * ota.design_at_optimum(nch, L, 1 / (2 * np.pi * designs[0.01]['tau']))['ID']:.3f} mA at its fu).",
        "The input step is sized by iteration to give exactly the swing at the output, and the settling time is measured from the step to the last instant at which the output is more than 0.1 % of its step away from its final value.",
        "The 50 MΩ gate bias resistors are noiseless (they set DC only); the DC gate level and the tail source are as in Example 6.2.",
        f"The circuit with transistors is sized by the table-driven transient (nonlinear drain currents and the tables' capacitances: `TableOta`), not by the closed forms of the book, which the comparison above shows to err by {book_err:.0f} % at worst (bandwidth, slew rate, end of slewing, noise): "
        f"the search for each inversion level finds the feedback factor at which the transient settles in {eng(ota.TS, 's')}, then the current at which the noise is {eng(ota.VN, 'V')}, then the minimum along gm/ID.",
        "The common-mode feedback of the transistor circuit is the ideal one of the book (a current into both outputs), in parallel with the load transistors, whose gates have a fixed bias; Example 6.2 gives the reason.",
        "The tables hold thermal noise at DC; the simulated p-channel loads have more noise above a few GHz (probably non-quasi-static noise of the PSP model; Example 6.2 shows that the excess comes with the loads), which the prediction of the noise with transistor loads does not contain.",
    ])

    rep.value("device", "sg13_lv_nmos")
    for key, val, unit in (("ID", c["ID"], "A"), ("W", c["W"], "m"), ("L", L, "m"), ("gm_id", c["gm_id"], "S/A"), ("beta", c["beta"], ""), ("CLtot", c["CLtot"], "F"), ("CFtot", c["CFtot"], "F"),
                           ("CS", c["CS"], "F"), ("CL", c["CL"], "F"), ("CF", c["CF"], "F"), ("swing", S_c, "V"),
                           ("ts_ngspice", sc["ts"], "s"), ("noise_ngspice", sc["noise"], "V"), ("ID_book_flow", d["ID"], "A"), ("SR_book_flow", d["SR"], "V/s"), ("tslew_book_flow", d["tslew"], "s"),
                           ("ts_ngspice_book_flow", ts_sim, "s"), ("SR_ngspice_book_flow", obs["SR"], "V/s"), ("ID_ss", designs[0.01]["ID"], "A"), ("ID_1v6", designs[1.6]["ID"], "A")):
        rep.value(key, val, unit)
    rep.summary(
        f"Basic OTA with slewing: ts = 1.1 ns, {S_c:g} V output step (0.8 V scaled: transistor loads), 100 µV",
        devices=list(dict.fromkeys(["sg13_lv_nmos", tail_name, load_name])),
        headline=
        f"transistor circuit: W = {c['W'] * 1e6:.0f} µm in {c['ng']} fingers, L = {L * 1e6:.2f} µm, ID = {eng(c['ID'], 'A')} at gm/ID = {c['gm_id']:.1f} S/A, CS = CL = {eng(c['CS'], 'F')}, CF = {eng(c['CF'], 'F')}, tail {tail['W'] * 1e6:.0f} µm, "
        f"loads {load['W'] * 1e6:.0f} µm (L = {load['L'] * 1e6:.2f} µm); ngspice: {sc['vf']:.2f} V in ts = {eng(sc['ts'], 's')}, {sc['noise'] * 1e6:.0f} µV; the book's 0.8 V design with ideal sources: ID = {eng(d['ID'], 'A')}, "
        f"ts = {eng(ts_sim, 's')}, SR {obs['SR'] / 1e9:.2f} V/ns (closed form {d['SR'] / 1e9:.2f}); with transistors it gives {sar['vf']:.2f} V",
    )
    rep.save()


if __name__ == "__main__":
    main()
