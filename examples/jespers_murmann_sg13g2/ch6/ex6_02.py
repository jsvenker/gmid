"""Example 6.2: sizing of the basic OTA (Figures 6.8, 6.9, 6.10).

Book: size the basic n-channel OTA for fu = 1 GHz and 100 uVrms of integrated output noise at minimum current
(G = 2, FO = 1, L = 100 nm): device width, all capacitors, the static gain error and the time for the dynamic
settling error to decay below 0.1 %; validate with SPICE (Figure 6.8: 50 Mohm gate bias, ideal CMFB at 0.8 V).
(65 nm: beta = 0.275, CLtot = 2.1 pF, gm = 48.2 mS, ID = 2.36 mA, W = 783 um, CFtot = 774 fF, CS = CL = 1.55 pF,
CF = 515 fF, gain error -15 %, ts = 1.10 ns; simulated fc = 1.05 GHz, noise 90.4 uV, ts = 1.06 ns.)
"""

import numpy as np

import _basic_ota as ota
from bookkit import Report, eng, figure, tech

Q = 1.602176634e-19
VSTEP = 0.01           # V, the book's differential input step
# the book's results (65 nm, L = 100 nm)
BOOK = {"beta": 0.275, "CLtot": 2.1e-12, "gm": 48.2e-3, "ID": 2.36e-3, "JD": 3.02, "W": 783e-6, "CFtot": 774e-15, "CS": 1.55e-12,
        "Cgd": 259e-15, "CF": 515e-15, "gm_gds": 24.2, "eps_s": -0.15, "ts": 1.10e-9, "gamma": 0.7, "gm_id": 20.4,
        "fc_sim": 1.05e9, "noise_sim": 90.4e-6, "ts_sim": 1.06e-9}
LENGTHS = {"sg13_lv_nmos": [0.13e-6, 0.2e-6, 0.3e-6], "sg13_lv_pmos": [0.13e-6, 0.2e-6]}


def analyse(tag, mos, d, vstep=VSTEP, real=None):
    """Simulate a design in Figure 6.8 (operating point, closed-loop AC, noise, step) and extract the figures of merit."""
    run = ota.simulate_frequency(f"ex6_02_{tag}_f", mos, d, real=real)
    ac = run.raw(f"ex6_02_{tag}_f_ac.raw")
    f = ac["frequency"].real
    h = ac["v(op)"] - ac["v(om)"]
    a0, fc = ota.closed_loop_bandwidth(f, h)
    a0_fit, fp, fz = ota.fit_pole_zero(f, h, 2e10)
    nz = run.raw(f"ex6_02_{tag}_f_noise.raw")
    fn, sn = nz["frequency"].real, nz["noise1.onoise_spectrum"].real
    step = ota.simulate_step(f"ex6_02_{tag}_t", mos, d, vstep, real=real)
    tr = step.raw(f"ex6_02_{tag}_t_tran.raw")
    t = tr["time"].real
    v = (tr["v(op)"] - tr["v(om)"]).real
    v0, vf, err, ts = ota.settling_time(t, v)
    return {"op": run, "f": f, "h": h, "A0": a0, "fc": fc, "fp": fp, "fz": fz, "fn": fn, "sn": sn,
            "noise": ota.integrate_noise(fn, sn, 1e6), "noise_1k": ota.integrate_noise(fn, sn, 1e3),
            "t": t, "v": v, "v0": v0, "vf": vf, "err": err, "ts": ts, "ig": abs(run["v(vb)"] - run["v(ip)"]) / ota.R_BIAS}


def main():
    rep = Report("6.2", "Sizing of the basic OTA", pages="326-331")
    nch = tech.device("sg13_lv_nmos")
    pch = tech.device("sg13_lv_pmos")
    L = nch.lmin
    kt = tech.kB * nch.TEMP

    rep.text(f"""
        Book: size the basic OTA (Figure 6.2) for fu = {eng(ota.FU, 'Hz')} and {eng(ota.VN, 'V')}rms of total integrated differential output noise at
        minimum current, with G = 2, FO = 1 and L = 100 nm: device width, all capacitors, the static gain error and the time for the dynamic
        settling error to decay below 0.1 %, validated in SPICE (Figure 6.8: 50 MΩ gate bias, an ideal common-mode feedback). The book's
        65 nm design: β = {BOOK['beta']}, CLtot = {eng(BOOK['CLtot'], 'F')}, gm = {eng(BOOK['gm'], 'S')}, ID = {eng(BOOK['ID'], 'A')}, W = {eng(BOOK['W'], 'm')},
        CFtot = {eng(BOOK['CFtot'], 'F')}, CS = CL = {eng(BOOK['CS'], 'F')}, static error {100 * BOOK['eps_s']:.0f} %, ts = {eng(BOOK['ts'], 's')};
        simulated: fc = {eng(BOOK['fc_sim'], 'Hz')}, {BOOK['noise_sim'] * 1e6:.1f} µV, ts = {eng(BOOK['ts_sim'], 's')}.
    """)

    # ---- device choice -----------------------------------------------------------------------------
    rep.heading("Device choice")
    designs = {(name, length): ota.design_at_optimum(tech.device(name), length, ota.FU) for name, lengths in LENGTHS.items() for length in lengths}
    d = designs[("sg13_lv_nmos", L)]
    dp = designs[("sg13_lv_pmos", L)]
    sims = {"n": analyse("nmos", nch, d), "p": analyse("pmos", pch, dp)}
    rows = {}
    for (name, length), dd in designs.items():
        mos = tech.device(name)
        key = f"{name}, L = {length * 1e6:.2f} µm"
        row = {"gm/ID (S/A)": dd["gm_id"], "ID (mA)": dd["ID"] * 1e3, "W (µm)": dd["W"] * 1e6, "CLtot (pF)": dd["CLtot"] * 1e12, "CS = CL (pF)": dd["CS"] * 1e12,
               "static error (%)": 100 * dd["eps_s_exact"]}
        tag = None if length != L else ("n" if ota.is_n(mos) else "p")
        s = sims.get(tag)
        row["fc (GHz)"] = f"{s['fc'] / 1e9:.3f}" if s else "not simulated"
        row["noise (µV)"] = f"{s['noise'] * 1e6:.1f}" if s else "not simulated"
        row["ts (ns)"] = f"{s['ts'] * 1e9:.3f}" if s else "not simulated"
        ratio = dd["ID"] / d["ID"]
        row["verdict"] = ("least current; meets fu, noise and settling in ngspice" if (name, length) == ("sg13_lv_nmos", L) else
                          f"ID × {ratio:.2f}" + (": meets the specification, at the price of the current" if s else ": longer channel" if length > L else ""))
        rows[key] = row
    rep.candidates(rows, f"sg13_lv_nmos, L = {L * 1e6:.2f} µm",
                   caption=(f"Minimum-current designs for fu = {eng(ota.FU, 'Hz')}, {eng(ota.VN, 'V')}rms, G = 2, FO = 1 (every sizing step of Example 6.2); fc is the closed-loop "
                            f"−3 dB frequency, noise the output noise from 1 MHz and ts the 0.1 % settling time of a {VSTEP * 1e3:g} mV step in ngspice, run for the two shortest-channel designs."))
    rep.text(f"""
        The 3.3 V devices do not fit the 1.2 V supply and the RF variants save no current worth a different layout (Example 6.1 tabulates both with numbers),
        so the candidates are the LV pairs. The deciding quantity is the drain current at the specified noise and bandwidth. Both shortest-channel pairs
        meet fu, noise and settling in ngspice, the p-channel pair with {dp['ID'] / d['ID']:.1f} times the current and {dp['W'] / d['W']:.1f} times the width
        (γn = {dp['gamma']:.2f} against {d['gamma']:.2f} in the tables, so CLtot is {dp['CLtot'] / d['CLtot']:.1f} times larger for the same noise). Longer channels raise
        gm/gds and lower fTi: at L = 0.3 µm the current is {designs[('sg13_lv_nmos', 0.3e-6)]['ID'] / d['ID']:.1f} times as large. The pair is the
        **LV n-channel device at L = {L * 1e6:.2f} µm**; the specification (fu, noise, G, FO) is the book's, unscaled.
    """)

    # the tail and the loads, which the book draws as ideal sources
    roles = ota.report_roles(rep, d, "6.2")
    (tail_name, tail), (load_name, load) = roles["tail"], roles["load"]
    hv_load = ota.role_design(tech.device("sg13_hv_pmos"), "load", d)
    rep.text(f"""
        **Tail and loads.** The book's Figure 6.2 draws them as ideal current sources and the examples never size them, but they set what the circuit can reach, so they get a device each.
        The tail is an n-channel device (its source is at ground): the source node of the pair sits only {ota.VTAIL:g} V above ground, so for {eng(tail['ID'], 'A')} it must work at gm/ID = {tail['gm_id']:.1f} S/A, in weak
        to moderate inversion, and that takes {eng(tail['W'], 'm')} of width in {tail['ng']} fingers even at the shortest channel; the shortest channel is also the smallest tail capacitance
        (Cdd = {eng(tail['Cdd'], 'F')} at the source node, which only the common mode and the slewing spike see). Its output conductance matters for the common-mode rejection only:
        2 gm1/gds = {tail['cm_ratio']:.0f} at this L. The loads must be p-channel (pull-up devices) and sit at VSD = {load['VDS']:.1f} V; at that headroom they run in strong inversion, gm/ID = {load['gm_id']:.1f} S/A, and L = {eng(load['L'], 'm')}
        keeps their conductance at {100 * load['gds_ratio']:.0f} % of the pair's. What the book neglects here is their noise: a load at gm/ID = {load['gm_id']:.1f} S/A still has {100 * load['noise_ratio']:.0f} % of the noise power of an input device
        (its gm is {load['gm'] / d['gm']:.2f} times the pair's, with γ = {float(tech.device(load_name).lookup('STH_GM', GM_ID=load['gm_id'], L=load['L'], VDS=load['VDS'], VSB=0.0)) / (4 * tech.kB * tech.device(load_name).TEMP):.2f} against {d['gamma']:.2f}), which the transistor-level
        simulation below puts into numbers. The RF variants give the same devices and nothing in a 1 GHz circuit asks for their layout. The 3.3 V p-channel device would add less noise
        ({hv_load['noise_ratio']:.2f} of the pair's) but takes {hv_load['area'] / load['area']:.1f} times the area and is a 3.3 V device; at {ota.VDD:g} V supply it is not chosen.
    """)

    # ---- design -----------------------------------------------------------------------------------------
    rep.heading("Design")
    wu = 2 * np.pi * ota.FU
    rows = [
        ["Optimum of Example 6.1: gm/ID, β = (β/βmax) βmax", f"{d['gm_id']:.2f} S/A, {d['beta']:.3f} = {d['beta_rel']:.3f} / 3", f"{BOOK['gm_id']} S/A, {BOOK['beta']}"],
        ["Noise factor γn of the table at that gm/ID", f"{d['gamma']:.3f}", f"{BOOK['gamma']} (Figure 4.2)"],
        ["CLtot = 2 γn kT / (β v²od)  (6.15)", eng(d["CLtot"], "F"), eng(BOOK["CLtot"], "F")],
        ["gm = CLtot ωu / β  (6.8)", eng(d["gm"], "S"), eng(BOOK["gm"], "S")],
        ["ID = gm / (gm/ID)", eng(d["ID"], "A"), eng(BOOK["ID"], "A")],
        ["JD = lookup(ID_W, gm/ID, L)", f"{d['JD']:.3g} A/m", f"{BOOK['JD']} A/m"],
        ["W = ID / JD", f"{eng(d['W'], 'm')} in {d['ng']} fingers", eng(BOOK["W"], "m")],
        ["CFtot = CLtot / (FO·G + 1 − β)", eng(d["CFtot"], "F"), eng(BOOK["CFtot"], "F")],
        ["CS = G CFtot, CL = FO CS", eng(d["CS"], "F"), eng(BOOK["CS"], "F")],
        ["Cgd = W lookup(CGD_W)", eng(d["Cgd"], "F"), eng(BOOK["Cgd"], "F")],
        ["CF = CFtot − Cgd", eng(d["CF"], "F"), eng(BOOK["CF"], "F")],
        ["gm/gds = lookup(GM_GDS)", f"{d['gm_gds']:.1f}", f"{BOOK['gm_gds']}"],
        ["Static gain error εs ≈ −1/(β gm/gds)  (6.14)", f"{100 * d['eps_s']:.1f} % ({100 * d['eps_s_exact']:.1f} % with εs = L0/(1 + L0) − 1)", f"{100 * BOOK['eps_s']:.0f} %"],
        ["Time to dynamic settling error 0.1 %: ts = ln(1/εd)/ωu  (6.12)", eng(d["ts"], "s"), eng(BOOK["ts"], "s")],
    ]
    rep.table(["Step", "This design (LV n-channel, L = 0.13 µm)", "Book (65 nm)"], rows,
              caption=f"The sizing flow of Example 6.2; VDS = {ota.VDS:g} V, VSB = {ota.VTAIL:g} V, fu = {eng(ota.FU, 'Hz')}, {eng(ota.VN, 'V')}rms, G = 2, FO = 1.")

    # ---- ngspice check -------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    sim = sims["n"]
    op = sim["op"]
    bias = ota.bias_voltages(nch, d)
    deck_text = (f"Figure 6.8 as simulated: M1A and M1B of W = {eng(d['W'], 'm')} ({d['ng']} fingers) and L = {eng(L, 'm')}, an ideal tail source of 2 ID = {eng(2 * d['ID'], 'A')} "
                 f"(the source node settles at {op['v(s)']:.3f} V), ideal load sources of ID with an ideal CMFB at {bias['vocm']:.1f} V (the book's 0.8 V), CS = CL = {eng(d['CS'], 'F')}, "
                 f"CF = {eng(d['CF'], 'F')}, 50 MΩ gate bias resistors at {bias['vb']:.3f} V that set DC only (they are noiseless here), and a differential source.")
    rep.text(deck_text)
    rep.compare([
        ("VGS (V)", d["VGS"], op["m1a_vgs"]),
        ("VDS (V)", ota.VDS, op["m1a_vds"]),
        ("VSB (V)", ota.VTAIL, op["m1a_vsb"]),
        ("ID (mA)", d["ID"] * 1e3, op["m1a_id"] * 1e3),
        ("gm (mS)", d["gm"] * 1e3, op["m1a_gm"] * 1e3),
        ("gm/gds", d["gm_gds"], op["m1a_gm"] / op["m1a_gds"]),
        ("Cgs (fF)", d["Cgs"] * 1e15, op["m1a_cgs"] * 1e15),
        ("Cgd (fF)", d["Cgd"] * 1e15, op["m1a_cgd"] * 1e15),
        ("Cdb = Cdd − Cgd (fF)", d["Cdb"] * 1e15, (op["m1a_cdd"] - op["m1a_cgd"]) * 1e15),
        ("Cgg − Cgs − Cgd, the gate-bulk capacitance (fF)", (d["Cgg"] - d["Cgs"] - d["Cgd"]) * 1e15, (op["m1a_cgg"] - op["m1a_cgs"] - op["m1a_cgd"]) * 1e15),
    ], caption="Operating point of the sized pair: lookups against ngspice.")

    # the circuit with what the book neglects, from the tables
    model = ota.refined_model(nch, L, d)
    fl, closed_lin, loop = ota.simulate_loop("ex6_02_lin", op, d)
    a0_lin, fc_lin = ota.closed_loop_bandwidth(fl, closed_lin)
    l0_lin = float(np.abs(loop[np.argmin(np.abs(fl - 1e6))]))
    fu_lin = float(np.exp(ota.crossing(np.log(fl), np.abs(loop), 1.0)))
    phase = np.degrees(np.unwrap(np.angle(loop)))
    pm = 180 + float(np.interp(np.log(fu_lin), np.log(fl), phase))

    rep.compare([
        ("Low-frequency gain |vod/vsd|: G L0/(1 + L0)  (6.13)", d["g"] * d["L0"] / (1 + d["L0"]), sim["A0"]),
        ("Closed-loop −3 dB frequency (GHz): fu = β gm / (2π CLtot)  (6.8)", ota.FU / 1e9, sim["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV): 2 γn kT / (β CLtot)  (6.15)", ota.VN * 1e6, sim["noise"] * 1e6),
        ("0.1 % settling time of a 10 mV step (ns): ln(1/εd)/ωu  (6.12)", d["ts"] * 1e9, sim["ts"] * 1e9),
    ], caption="The design equations of the book against ngspice (the book neglects Cdb, Cgb and rds in them).")
    h_model = model["A0"] * (1 - 1j * sim["f"] / model["fz"]) / (1 + 1j * sim["f"] / model["fp"])
    rep.compare([
        ("Low-frequency gain |vod/vsd|", model["A0"], sim["A0"]),
        ("Closed-loop pole fp (GHz): (gds + β gm)/(2π CLtot)", model["fp"] / 1e9, sim["fp"] / 1e9),
        ("Right-half-plane zero fz (GHz): gm/(2π CFtot)", model["fz"] / 1e9, sim["fz"] / 1e9),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(sim["f"], h_model)[1] / 1e9, sim["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model["noise"] * 1e6, sim["noise"] * 1e6),
        ("0.1 % settling time (ns)", ota.refined_settling_time(model) * 1e9, sim["ts"] * 1e9),
    ], labels=("Refined model from the tables", "ngspice"),
        caption="The same circuit with the drain junction (Cdb), the gate-bulk capacitance and rds kept, from the tables only: "
                "vod/vsd = −(CS/Ctot)(gm − s CFt)/(gds + β gm + s CLtot), one pole and one right-half-plane zero, and v²od = 2 γn kT/(β CLtot) · L0/(1 + L0).")

    # AC, noise
    f, h = sim["f"], sim["h"]
    fig, (ax1, ax2, ax3) = figure(3, 1, size=(6.4, 8.4))
    m = (f >= 1e6) & (f <= 1e11)
    ax1.semilogx(f[m], 20 * np.log10(np.abs(h[m])), color="#1f4e79", label="ngspice")
    ax1.semilogx(f[m], 20 * np.log10(np.abs(h_model[m])), "--", color="#c55a11", linewidth=1.0, label="refined model from the tables")
    ax1.plot([sim["fc"]], [20 * np.log10(sim["A0"] / np.sqrt(2))], "o", color="#1f4e79", markerfacecolor="none")
    ax1.annotate(f"{eng(sim['fc'], 'Hz')}", (sim["fc"], 20 * np.log10(sim["A0"] / np.sqrt(2))), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax1.text(1.3e6, 20 * np.log10(sim["A0"]) + 1.0, f"{20 * np.log10(sim['A0']):.2f} dB", fontsize=8)
    ax1.set_ylabel("|vod/vsd| (dB)")
    ax1.set_ylim(-16, 8)
    ax1.legend(fontsize=7, loc="lower left")
    mn = (sim["fn"] >= 1e6) & (sim["fn"] <= 1e11)
    ax2.loglog(sim["fn"][mn], sim["sn"][mn] * 1e9, color="#1f4e79", label="ngspice")
    s_model = np.sqrt(2 * 4 * kt * d["gamma"] * model["gm"]) / np.abs(model["gt"] + 1j * 2 * np.pi * sim["fn"] * model["CLtot"])
    ax2.loglog(sim["fn"][mn], s_model[mn] * 1e9, "--", color="#c55a11", linewidth=1.0, label="refined model, thermal noise of M1A and M1B")
    ax2.set_ylabel("Output noise (nV/√Hz)")
    ax2.set_ylim(1e-2, 20)
    ax2.legend(fontsize=7, loc="lower left")
    fr, running = ota.running_noise(sim["fn"], sim["sn"], 1e6)
    ax3.semilogx(fr[fr <= 1e11], running[fr <= 1e11] * 1e6, color="#1f4e79")
    ax3.axhline(ota.VN * 1e6, color="gray", linestyle="--", linewidth=1.0)
    ax3.text(1.3e6, ota.VN * 1e6 + 2, f"specification {ota.VN * 1e6:g} µV", fontsize=8, color="gray")
    ax3.annotate(f"{sim['noise'] * 1e6:.1f} µV", (1e11, sim["noise"] * 1e6), textcoords="offset points", xytext=(-48, -14), fontsize=8)
    ax3.set_ylabel("Output noise integral (µV)")
    ax3.set_ylim(0, 115)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(1e6, 1e11)
    rep.figure(fig, "fig6_9", "Cf. the book's Figure 6.9, from ngspice (solid) and from the refined model of the tables (dashed). Top: closed-loop differential gain with its −3 dB point. "
                              "Middle: noise voltage density at the output. Bottom: rms noise accumulated from 1 MHz upwards, against the specification.")

    # transient
    t, v, err = sim["t"], sim["v"], sim["err"]
    t_step = ota.T_STEP + ota.T_RISE / 2
    v_model = np.where(t >= t_step, model["A0"] * VSTEP * (1 - model["ts_factor"] * np.exp(-(t - t_step) / model["tau"])), 0.0)
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.6))
    ax1.plot(t * 1e9, v * 1e3, color="#1f4e79", label="ngspice")
    ax1.plot(t * 1e9, v_model * 1e3, "--", color="#c55a11", linewidth=1.0, label="refined model from the tables")
    ax1.annotate(f"{sim['vf'] * 1e3:.2f} mV", (3.0, sim["vf"] * 1e3), textcoords="offset points", xytext=(-48, -14), fontsize=8)
    ax1.set_ylabel("vod (mV)")
    ax1.set_xlim(0, 3)
    ax1.legend(fontsize=7, loc="lower right")
    ax2.semilogy(t * 1e9, np.maximum(err, 1e-5), color="#1f4e79")
    ax2.plot([(t_step + sim["ts"]) * 1e9], [ota.ED], "o", color="#c55a11", markerfacecolor="none")
    ax2.annotate(f"{(t_step + sim['ts']) * 1e9:.2f} ns", ((t_step + sim["ts"]) * 1e9, ota.ED), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax2.axhline(ota.ED, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Dynamic settling error")
    ax2.set_ylim(1e-4, 3)
    ax2.set_xlim(0, 3)
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "fig6_10", f"Cf. the book's Figure 6.10: response to a {VSTEP * 1e3:g} mV differential input step applied at 1 ns. Top: differential output, ngspice and the refined model. "
                               f"Bottom: its distance from the final value relative to the step on a log axis; the circle is where it falls to 0.1 %.")

    # loop gain
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.8))
    ax1.semilogx(fl, 20 * np.log10(np.abs(loop)), color="#548235", label="loop gain T (return ratio of gm)")
    ax1.semilogx(f[(f >= 1e5) & (f <= 1e12)], 20 * np.log10(np.abs(h[(f >= 1e5) & (f <= 1e12)])), color="#1f4e79", label="closed-loop gain, transistor-level ngspice")
    ax1.semilogx(fl, 20 * np.log10(np.abs(closed_lin)), "--", color="#c55a11", linewidth=1.0, label="closed-loop gain, small-signal circuit")
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.axvline(fu_lin, color="#548235", linestyle=":", linewidth=1.0)
    ax1.annotate(f"fu of the loop: {eng(fu_lin, 'Hz')}", (fu_lin, 0), textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax1.set_xlim(1e6, 1e12)
    ax1.set_ylabel("Magnitude (dB)")
    ax1.legend(fontsize=7, loc="lower left")
    ax2.semilogx(fl, phase, color="#548235")
    ax2.axvline(fu_lin, color="#548235", linestyle=":", linewidth=1.0)
    ax2.annotate(f"phase margin {pm:.0f}°", (fu_lin, pm - 180), textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax2.set_xlim(1e6, 1e12)
    ax2.set_ylabel("Loop-gain phase (°)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Frequency (Hz)")
    rep.figure(fig, "loop", "Closed-loop gain and loop gain (the book's Figure 6.4, simulated). The loop gain is the return ratio of the transconductance of the "
                            "small-signal circuit of Figure 6.3 built from the simulated operating point.")

    mo = ota.refined_from_elements(op["m1a_gm"], op["m1a_gds"], op["m1a_cgg"], op["m1a_cgd"], op["m1a_cdd"], d["CS"], d["CF"], d["CL"], d["gamma"], nch.TEMP)
    # a current injected into the floating gate node returns gm/(s Ctot (gds + beta gm)) as output voltage; the model's shot noise of the
    # gate-source and gate-drain currents (igs, igd) of both devices adds in power
    s_gate = np.sqrt(2 * (op["m1a_sigs"] + op["m1a_sigd"])) * abs(mo["gm"] / (2 * np.pi * 1e4 * mo["Ctot"] * mo["gt"]))
    # the drain current's flicker noise (SFL at 1 Hz, 1/f), seen at the output through 1/gt
    s_flicker = np.sqrt(2 * op["m1a_sfl"] / 1e4) / mo["gt"]
    s_low = float(np.hypot(s_gate, s_flicker))
    rep.compare([("Output noise density at 10 kHz (nV/√Hz): shot noise of the model's gate currents", s_gate * 1e9, float(np.interp(1e4, sim["fn"], sim["sn"])) * 1e9),
                 ("The same with the flicker noise of the drain currents added", s_low * 1e9, float(np.interp(1e4, sim["fn"], sim["sn"])) * 1e9)],
                labels=("Estimate", "ngspice"), caption="The rise of the noise spectrum below 1 MHz in the simulated noise figure: two contributions that the thermal-noise equations of the book do not contain.")
    rep.text(f"""
        **What the book's equations leave out explains the differences.** The closed-loop bandwidth is {100 * (sim['fc'] / ota.FU - 1):+.0f} %, the noise
        {100 * (sim['noise'] / ota.VN - 1):+.0f} % and the settling time {100 * (sim['ts'] / d['ts'] - 1):+.0f} % from the design values, the same directions as in the book
        ({100 * (BOOK['fc_sim'] / ota.FU - 1):+.0f} %, {100 * (BOOK['noise_sim'] / ota.VN - 1):+.0f} %, {100 * (BOOK['ts_sim'] / BOOK['ts'] - 1):+.0f} %) and larger because the loop gain is smaller:
        L0 = β gm/gds = {d['L0']:.1f} here against {BOOK['beta'] * BOOK['gm_gds']:.1f} there. The drain junction capacitance Cdb adds {100 * (model['CLtot'] / d['CLtot'] - 1):.0f} % to CLtot
        and lowers the bandwidth and the noise by that much; rds raises the pole by 1/L0 = {100 / model['L0']:.0f} % and lowers the noise by the factor L0/(1 + L0) = {model['L0'] / (1 + model['L0']):.2f}; the
        gate-bulk capacitance, which the book's β leaves out, lowers β. With these three kept, the tables alone predict the pole to
        {100 * abs(model['fp'] / sim['fp'] - 1):.1f} %, the noise to {100 * abs(model['noise'] / sim['noise'] - 1):.1f} % and the settling time to {100 * abs(ota.refined_settling_time(model) / sim['ts'] - 1):.1f} %.
        The right-half-plane zero at {eng(sim['fz'], 'Hz')} makes the output dip at the step (Figure 6.10(a)) and adds {eng(model['tau'] * np.log(model['ts_factor']), 's')} to the 0.1 % settling time.
    """)
    rep.text(f"""
        The loop gain cannot be opened in the transistor-level circuit, because Cgd is a feedback path inside the device. It is measured instead on
        Figure 6.3 built from the simulated operating point (gm, gds, Cgs + Cgb, Cgd, Cdb), whose closed-loop response
        ({eng(fc_lin, 'Hz')}, {a0_lin:.3f}) matches the transistor-level one ({eng(sim['fc'], 'Hz')}, {sim['A0']:.3f}): L0 = {l0_lin:.2f} (β gm/gds = {model['L0']:.2f}), unity gain at {eng(fu_lin, 'Hz')}
        (fp sqrt((L0 − 1)/(L0 + 1)) = {eng(model['fu_loop_exact'], 'Hz')}; the book's (6.8) takes fp ≈ fu ≈ β gm/(2π CLtot)), phase margin {pm:.0f}°.
        The static gain error of the circuit, A0/G − 1 with the simulated Cgd in CFtot, is {100 * (sim['A0'] / (d['CS'] / (d['CF'] + op['m1a_cgd'])) - 1):.1f} %
        ({100 * d['eps_s_exact']:.1f} % by (6.14)); the final value of the step is {sim['vf'] * 1e3:.3f} mV for {VSTEP * 1e3:g} mV ({sim['vf'] / VSTEP:.3f}).
        Below 1 MHz the simulated output noise climbs above the thermal plateau, for two reasons that the book's thermal-noise equations leave out. The DC solution shows {sim['ig'] * 1e12:.0f} pA of gate leakage
        in each device of the PSP model, whose shot noise the gate capacitances integrate (the 50 MΩ resistors leave the gates floating above their {1 / (2 * np.pi * ota.R_BIAS * model['Ctot']) / 1e3:.1f} kHz corner); and the model has flicker noise. Together they
        account for the density at 10 kHz (table above). Both belong to the test bench and the device model rather than to the switched-capacitor circuit, so the integrals start at 1 MHz as in the book's Figure 6.9(c)
        (from 1 kHz the total would be {sim['noise_1k'] * 1e6:.1f} µV).
    """)

    # ---- tail and loads as transistors -------------------------------------------------------------------------
    nch_load, nch_tail = tech.device(load_name), tech.device(tail_name)
    real = ota.real_bias("ex6_02_real_dc", nch, d, nch_tail, tail, nch_load, load)
    rl = analyse("real", nch, d, real=real)
    op_r = rl["op"]
    mod_r = ota.refined_from_elements(op_r["m1a_gm"], op_r["m1a_gds"], op_r["m1a_cgg"], op_r["m1a_cgd"], op_r["m1a_cdd"], d["CS"], d["CF"], d["CL"], d["gamma"], nch.TEMP)
    # the loads add their conductance and drain capacitance at the output and their thermal noise, through the same impedance as the pair's
    gds_l, cdd_l = op_r["mla_gds"], op_r["mla_cdd"]
    gds_1 = op_r["m1a_gds"]
    gt_r = gds_1 + gds_l + mod_r["beta"] * mod_r["gm"]
    cl_r = mod_r["CLtot"] + cdd_l
    l0_r = mod_r["beta"] * mod_r["gm"] / (gds_1 + gds_l)
    a0_r = d["CS"] / mod_r["CFt"] * l0_r / (1 + l0_r)
    noise_r = np.sqrt(2 * d["gamma"] * kt / (mod_r["beta"] * cl_r) * l0_r / (1 + l0_r) * (1 + op_r["mla_sth"] / op_r["m1a_sth"]))
    rep.heading("Tail and loads as transistors")
    rep.text(f"""
        Figure 6.8 again with the tail ({tail_name}, W = {eng(tail['W'], 'm')}, L = {eng(tail['L'], 'm')}) and the two loads ({load_name}, W = {eng(load['W'], 'm')}, L = {eng(load['L'], 'm')}) as PSP transistors,
        the gate of the tail and the bias of the pair solved for 2 ID and a source node at {ota.VTAIL:g} V (tail current {eng(op_r['mt_id'], 'A')}, source node {op_r['v(s)']:.3f} V), and an ideal common-mode feedback
        on the load gates (a gain of {ota.CMFB_GAIN:g} behind a 1 µs filter; unfiltered, the gain times Cgd/Ctot of the load makes the loop unstable). The output common mode is {op_r['v(op)']:.3f} V.
    """)
    rep.compare([
        ("Low-frequency gain |vod/vsd|", a0_r, rl["A0"]),
        ("Closed-loop pole fp (GHz): (gds + gds,load + β gm)/(2π (CLtot + Cdd,load))", gt_r / cl_r / (2 * np.pi) / 1e9, rl["fp"] / 1e9),
        ("Integrated output noise from 1 MHz (µV): the pair's, times 1 + the load's share", noise_r * 1e6, rl["noise"] * 1e6),
    ], labels=("Refined model with the loads", "ngspice, transistors"),
        caption="The refined model of this example with the loads' conductance, drain capacitance and thermal noise (their operating point from the simulation) against the transistor-level circuit.")
    rep.compare([
        ("Low-frequency gain |vod/vsd|", sim["A0"], rl["A0"]),
        ("Closed-loop −3 dB frequency (GHz)", sim["fc"] / 1e9, rl["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", sim["noise"] * 1e6, rl["noise"] * 1e6),
        ("0.1 % settling time of a 10 mV step (ns)", sim["ts"] * 1e9, rl["ts"] * 1e9),
    ], labels=("Ideal current sources", "Transistor tail and loads"),
        caption="The same pair with ideal sources (above) and with the transistors.")
    rep.text(f"""
        The loads cost {abs(100 * (rl['A0'] / sim['A0'] - 1)):.1f} % of the low-frequency gain (their conductance, {100 * gds_l / gds_1:.0f} % of the pair's, lowers L0 from {d['L0']:.1f} to {l0_r:.1f}) and add
        {100 * (rl['noise'] / sim['noise'] - 1):.0f} % to the output noise, {rl['noise'] * 1e6:.0f} µV against the specified {ota.VN * 1e6:g} µV; bandwidth and settling time hardly change ({100 * (rl['fc'] / sim['fc'] - 1):+.1f} % and {100 * (rl['ts'] / sim['ts'] - 1):+.1f} %),
        because the load's conductance and capacitance act in opposite directions. The refined model predicts gain, pole and noise to {max(abs(100 * (a / b - 1)) for a, b in ((a0_r, rl['A0']), (gt_r / cl_r / (2 * np.pi), rl['fp']), (noise_r, rl['noise']))):.1f} %.
        The noise of the load is what the book's ideal sources hide. With them, the book's noise remedy (next section) scales the pair by S = {(sim['noise'] / ota.VN) ** 2:.2f} to {eng(d['ID'] * (sim['noise'] / ota.VN) ** 2, 'A')};
        with the transistor loads the same remedy asks for S = {(rl['noise'] / ota.VN) ** 2:.2f}, {eng(d['ID'] * (rl['noise'] / ota.VN) ** 2, 'A')} per side (the loads and the tail scaled with it).
    """)

    # ---- noise scaling -------------------------------------------------------------------------------------
    rep.heading("Noise scaling (the book's remedy, page 330)")
    S = (sim["noise"] / ota.VN) ** 2
    scaled = dict(d)
    for key in ("CLtot", "gm", "ID", "W", "CFtot", "CS", "CL", "Cgd", "CF", "Cgs", "Cgg", "Cdb", "Cdd"):
        scaled[key] = d[key] * S
    scaled["ng"] = nch.fingers(scaled["W"])
    sc = analyse("scaled", nch, scaled)
    rep.table(["", "ID", "W", "CS = CL", "CF", "fc (ngspice)", "noise (ngspice)", "ts (ngspice)"],
              [["Design above", eng(d["ID"], "A"), eng(d["W"], "m"), eng(d["CS"], "F"), eng(d["CF"], "F"), eng(sim["fc"], "Hz"), eng(sim["noise"], "V"), eng(sim["ts"], "s")],
               [f"Scaled by S = {S:.3f}", eng(scaled["ID"], "A"), eng(scaled["W"], "m"), eng(scaled["CS"], "F"), eng(scaled["CF"], "F"), eng(sc["fc"], "Hz"), eng(sc["noise"], "V"), eng(sc["ts"], "s")]],
              caption=f"Multiplying every capacitance, the width and the current by S = (v_sim/v_spec)² keeps gm/C, so the response does not change, and lowers the noise to the specification: "
                      f"the current falls by {100 * (1 - S):.0f} % (the book: 19 %).")
    rep.text(f"""
        The scaled design has the noise of the specification ({sc['noise'] * 1e6:.1f} µV against {ota.VN * 1e6:g} µV) with the same bandwidth ({100 * (sc['fc'] / sim['fc'] - 1):+.1f} %) and settling
        time ({100 * (sc['ts'] / sim['ts'] - 1):+.1f} %), so it is the design to build: W = {eng(scaled['W'], 'm')} and ID = {eng(scaled['ID'], 'A')}.
    """)

    # ---- alternatives -----------------------------------------------------------------------------------------
    rows = []
    gamma = d["gamma"]
    entries = [("K minimum (Example 6.1)", d)]
    for label, rel in (("β = 2/3 βmax, first-order optimum (6.29)", 2 / 3), ("β = 3/4 βmax, the book's design flow (page 331)", 0.75)):
        entries.append((label, ota.design_fixed_beta(nch, L, ota.FU, rel, gamma=gamma)))
    for gm_id in (17.0, 15.0, 13.0, 11.0):
        wti = float(nch.lookup("GM_CGS", GM_ID=gm_id, L=L, **ota.condition(nch)))
        beta = float(ota.beta_of(wu / wti))
        entries.append((f"gm/ID = {gm_id:g} S/A on the K curve: smaller W for more current", ota.design(nch, L, ota.FU, gm_id, beta, gamma=gamma)))
    for label, dd in entries:
        rows.append([label, dd["gm_id"], dd["beta_rel"], dd["ID"] * 1e3, dd["ID"] / d["ID"], dd["W"] * 1e6, dd["W"] / d["W"]])
    rep.table(["Design", "gm/ID (S/A)", "β/βmax", "ID (mA)", "ID / minimum", "W (µm)", "W / minimum"], rows,
              caption=f"Other design points for the same specification (γn = {gamma:.3f} held constant, as the book assumes): the flows of the book and, as page 330 "
                      "suggests, a lower inversion level that trades a little current for a much smaller device.", digits=4)

    # ---- differences -------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The device is the LV n-channel transistor at L = {eng(L, 'm')} (100 nm in the book); G, FO, fu, the noise and the settling accuracy are the book's.",
        f"The design is larger than the book's: ID = {eng(d['ID'], 'A')} against {eng(BOOK['ID'], 'A')}, W = {eng(d['W'], 'm')} against {eng(BOOK['W'], 'm')}. Of the "
        f"{100 * (d['ID'] / BOOK['ID'] - 1):.0f} % in current, {100 * (d['gamma'] / BOOK['gamma'] - 1):.0f} % is γn ({d['gamma']:.2f} from the tables against the book's assumed 0.7) and "
        f"{100 * ((1 / d['beta'] ** 2 / d['gm_id']) / (1 / BOOK['beta'] ** 2 / BOOK['gm_id']) - 1):.0f} % is the K factor (6.18): the optimum moves to {d['gm_id']:.1f} S/A with β = {d['beta']:.3f} because fTi is lower (Example 6.1).",
        f"The intrinsic gain is lower (gm/gds = {d['gm_gds']:.1f} against {BOOK['gm_gds']}), so the static gain error is {100 * d['eps_s_exact']:.0f} % (εs = −1/L0: {100 * d['eps_s']:.0f} %) against {100 * BOOK['eps_s']:.0f} %; "
        "the book's remark that such an error is not practical for a real application applies more strongly. The loop gain is small enough (L0 = "
        f"{d['L0']:.1f}) that the approximations fp ≈ fu and εs ≈ −1/L0 are no longer good, which is where the 9 to 13 % differences of the first table come from.",
        f"Cgd is {d['Cgd'] / d['W'] * 1e9:.2f} fF/µm of width against the book's {BOOK['Cgd'] / BOOK['W'] * 1e9:.2f}, so CF = CFtot − Cgd is only {eng(d['CF'], 'F')}.",
        "The book's text writes the expected low-frequency gain as CS/CF (1 + εs) = 1.7; it is G (1 + εs) with G = CS/CFtot = 2 and εs = −15 %.",
        "The bias of the test bench has no counterpart in the book's text: the PSP model's gate leakage and the 50 MΩ resistors give the noise rise below 1 MHz (above); the 50 MΩ resistors are made noiseless.",
        "The loop gain is measured on the small-signal circuit built from the simulated operating point, not on the transistor-level circuit (Cgd cannot be cut out of the device).",
        f"The tail ({tail_name}, L = {eng(tail['L'], 'm')}) and the loads ({load_name}, L = {eng(load['L'], 'm')}) are devices of the PDK, chosen in Device choice, where the book keeps them ideal; with them the "
        f"gain falls by {abs(100 * (rl['A0'] / sim['A0'] - 1)):.1f} % and the noise rises by {100 * (rl['noise'] / sim['noise'] - 1):.0f} %. Their common-mode feedback is a gain of {ota.CMFB_GAIN:g} behind a 1 µs filter.",
    ])

    rep.value("device", "sg13_lv_nmos")
    for key, val, unit in (("ID", d["ID"], "A"), ("W", d["W"], "m"), ("L", L, "m"), ("gm", d["gm"], "S"), ("gm_id", d["gm_id"], "S/A"), ("beta", d["beta"], ""),
                           ("CLtot", d["CLtot"], "F"), ("CFtot", d["CFtot"], "F"), ("CS", d["CS"], "F"), ("CL", d["CL"], "F"), ("CF", d["CF"], "F"),
                           ("fc_ngspice", sim["fc"], "Hz"), ("noise_ngspice", sim["noise"], "V"), ("ts_ngspice", sim["ts"], "s"),
                           ("ID_scaled", scaled["ID"], "A"), ("W_scaled", scaled["W"], "m")):
        rep.value(key, val, unit)
    rep.summary(
        "Basic OTA sized for fu = 1 GHz and 100 µV noise (SC gain stage)",
        devices=list(dict.fromkeys(["sg13_lv_nmos", tail_name, load_name])),
        headline=
        f"W = {d['W'] * 1e6:.0f} µm in {d['ng']} fingers, L = {L * 1e6:.2f} µm, ID = {eng(d['ID'], 'A')}, CS = CL = {eng(d['CS'], 'F')}, CF = {eng(d['CF'], 'F')}; ngspice: fc = {eng(sim['fc'], 'Hz')}, "
        f"{sim['noise'] * 1e6:.0f} µV, 0.1 % settling in {eng(sim['ts'], 's')}; scaled by {S:.2f} to meet 100 µV: ID = {eng(scaled['ID'], 'A')}, {sc['noise'] * 1e6:.0f} µV; with transistor tail ({tail_name}) and loads ({load_name}) the noise is {rl['noise'] * 1e6:.0f} µV",
    )
    rep.save()


if __name__ == "__main__":
    main()
