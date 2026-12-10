"""Example 6.2: sizing of the basic OTA (Figures 6.8, 6.9, 6.10).

Book: size the basic n-channel OTA for fu = 1 GHz and 100 uVrms of integrated output noise at minimum current
(G = 2, FO = 1, L = 100 nm): device width, all capacitors, the static gain error and the time for the dynamic
settling error to decay below 0.1 %; validate with SPICE (Figure 6.8: 50 Mohm gate bias, ideal CMFB at 0.8 V).
(65 nm: beta = 0.275, CLtot = 2.1 pF, gm = 48.2 mS, ID = 2.36 mA, W = 783 um, CFtot = 774 fF, CS = CL = 1.55 pF,
CF = 515 fF, gain error -15 %, ts = 1.10 ns; simulated fc = 1.05 GHz, noise 90.4 uV, ts = 1.06 ns.)

Three designs are compared: the book's flow with ideal sources (its closed forms miss the drain junction, the gate-bulk
capacitance and rds), the same flow with those kept (the refined model of the tables), and the refined flow with the tail and the
loads as transistors, whose noise and conductance the book's ideal sources hide.
"""

import numpy as np

import _basic_ota as ota
from bookkit import Report, eng, figure, tech

VSTEP = 0.01           # V, the book's differential input step
# the book's results (65 nm, L = 100 nm)
BOOK = {"beta": 0.275, "CLtot": 2.1e-12, "gm": 48.2e-3, "ID": 2.36e-3, "JD": 3.02, "W": 783e-6, "CFtot": 774e-15, "CS": 1.55e-12,
        "Cgd": 259e-15, "CF": 515e-15, "gm_gds": 24.2, "eps_s": -0.15, "ts": 1.10e-9, "gamma": 0.7, "gm_id": 20.4,
        "fc_sim": 1.05e9, "noise_sim": 90.4e-6, "ts_sim": 1.06e-9}
LENGTHS = {"sg13_lv_nmos": [0.13e-6, 0.2e-6, 0.3e-6], "sg13_lv_pmos": [0.13e-6, 0.2e-6]}
LOAD_LENGTHS = [0.13e-6, 0.2e-6, 0.3e-6, 0.5e-6, 0.8e-6, 1.0e-6, 1.5e-6, 2.0e-6]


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


def bode_noise_figure(rep, name, sim, h_model, s_model, kt, caption, labels=("refined model from the tables", "refined model, thermal noise")):
    """The closed-loop gain, the noise density and the accumulated noise of a simulated design against the refined model (Figure 6.9)."""
    f = sim["f"]
    fig, (ax1, ax2, ax3) = figure(3, 1, size=(6.4, 8.4))
    m = (f >= 1e6) & (f <= 1e11)
    ax1.semilogx(f[m], 20 * np.log10(np.abs(sim["h"][m])), color="#1f4e79", label="ngspice")
    ax1.semilogx(f[m], 20 * np.log10(np.abs(h_model[m])), "--", color="#c55a11", linewidth=1.0, label=labels[0])
    ax1.plot([sim["fc"]], [20 * np.log10(sim["A0"] / np.sqrt(2))], "o", color="#1f4e79", markerfacecolor="none")
    ax1.annotate(f"{eng(sim['fc'], 'Hz')}", (sim["fc"], 20 * np.log10(sim["A0"] / np.sqrt(2))), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax1.text(1.3e6, 20 * np.log10(sim["A0"]) + 1.0, f"{20 * np.log10(sim['A0']):.2f} dB", fontsize=8)
    ax1.set_ylabel("|vod/vsd| (dB)")
    ax1.set_ylim(-16, 8)
    ax1.legend(fontsize=7, loc="lower left")
    mn = (sim["fn"] >= 1e6) & (sim["fn"] <= 1e11)
    ax2.loglog(sim["fn"][mn], sim["sn"][mn] * 1e9, color="#1f4e79", label="ngspice")
    ax2.loglog(sim["fn"][mn], s_model[mn] * 1e9, "--", color="#c55a11", linewidth=1.0, label=labels[1])
    ax2.set_ylabel("Output noise (nV/√Hz)")
    ax2.set_ylim(1e-2, 20)
    ax2.legend(fontsize=7, loc="lower left")
    fr, running = ota.running_noise(sim["fn"], sim["sn"], 1e6)
    ax3.semilogx(fr[fr <= 1e11], running[fr <= 1e11] * 1e6, color="#1f4e79")
    ax3.axhline(ota.VN * 1e6, color="gray", linestyle="--", linewidth=1.0)
    ax3.text(1.3e6, ota.VN * 1e6 + 2, f"specification {ota.VN * 1e6:g} µV", fontsize=8, color="gray")
    ax3.annotate(f"{sim['noise'] * 1e6:.1f} µV", (1e11, sim["noise"] * 1e6), textcoords="offset points", xytext=(-48, -14), fontsize=8)
    ax3.set_ylabel("Output noise integral (µV)")
    ax3.set_ylim(0, 125)
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Frequency (Hz)")
        ax.set_xlim(1e6, 1e11)
    rep.figure(fig, name, caption)


def main():
    rep = Report("6.2", "Sizing of the basic OTA", pages="326-331")
    nch = tech.device("sg13_lv_nmos")
    pch = tech.device("sg13_lv_pmos")
    L = nch.lmin
    kt = tech.kB * nch.TEMP
    wu = 2 * np.pi * ota.FU
    vs, vocm = ota.VTAIL, ota.VTAIL + ota.VDS          # the book's source node and output common mode
    margin = ota.SATURATION_MARGIN

    # ---- the three designs ------------------------------------------------------------------------------------------
    book = ota.design_at_optimum(nch, L, ota.FU)       # the book's flow with the table's noise factor, ideal sources
    refined = {}                                       # the refined flow, ideal sources: every candidate pair
    for name, lengths in LENGTHS.items():
        for length in lengths:
            refined[(name, length)] = ota.design_for_bandwidth(tech.device(name), length, None, None, ota.FU)[0]
    b, bp = refined[("sg13_lv_nmos", L)], refined[("sg13_lv_pmos", L)]
    sims = {"book": analyse("book", nch, book), "n": analyse("nmos", nch, b), "p": analyse("pmos", pch, bp)}
    sa, sb = sims["book"], sims["n"]

    # the tail and the loads as transistors: the tail at the lowest inversion level its 0.2 V allows, the load at the strongest inversion the book's
    # 0.4 V of VSD allows, and the length by the figure of merit (least current) under a limit on the conductance the loads add
    g_tail = ota.tail_inversion(nch, L, vs)
    tail_spec = (nch, L, g_tail)
    vsd = ota.VDD - vocm
    study = ota.load_length_study(pch, LOAD_LENGTHS, vsd, vsd, lambda spec: ota.design_for_bandwidth(nch, L, vs, vocm, ota.FU, spec, tail_spec)[:2])
    pick = ota.pick_load(study)
    c, real = pick["d"], pick["real"]
    tail, load = real["tail"], real["load"]
    load_name, tail_name = real["load_mos"].name, real["tail_mos"].name
    rb = ota.real_bias("ex6_02_real_dc", nch, c, nch, tail, pch, load)
    sc = analyse("real", nch, c, real=rb)                # transistor tail and loads
    sci = analyse("c_ideal", nch, c)                     # the same pair and capacitors with ideal sources
    sct = analyse("c_tail", nch, c, real=dict(rb, ideal_loads=True))   # the transistor tail only
    op_c = sc["op"]
    model_c = c["refined"]
    others = ota.other_devices(real, c)

    rep.text(f"""
        Book: size the basic OTA (Figure 6.2) for fu = {eng(ota.FU, 'Hz')} and {eng(ota.VN, 'V')}rms of total integrated differential output noise at
        minimum current, with G = 2, FO = 1 and L = 100 nm: device width, all capacitors, the static gain error and the time for the dynamic
        settling error to decay below 0.1 %, validated in SPICE (Figure 6.8: 50 MΩ gate bias, an ideal common-mode feedback). The book's
        65 nm design: β = {BOOK['beta']}, CLtot = {eng(BOOK['CLtot'], 'F')}, gm = {eng(BOOK['gm'], 'S')}, ID = {eng(BOOK['ID'], 'A')}, W = {eng(BOOK['W'], 'm')},
        CFtot = {eng(BOOK['CFtot'], 'F')}, CS = CL = {eng(BOOK['CS'], 'F')}, static error {100 * BOOK['eps_s']:.0f} %, ts = {eng(BOOK['ts'], 's')};
        simulated: fc = {eng(BOOK['fc_sim'], 'Hz')}, {BOOK['noise_sim'] * 1e6:.1f} µV, ts = {eng(BOOK['ts_sim'], 's')}.
    """)
    rep.text("""
        This section keeps three designs apart. **Book flow**: the sizing steps of the book on the tables, with ideal current sources (closed forms for
        the bandwidth and the noise). **Refined flow**: the same specification met in the circuit with what those forms neglect (the drain junction Cdb,
        the gate-bulk capacitance Cgb and the output conductance rds), computed from the tables by nodal analysis of the small-signal circuit.
        **Transistor circuit**: the refined flow with the tail and the loads as PSP transistors, so that their noise, conductance and capacitance are in the
        sizing; this is the design to build.
    """)

    # ---- device choice ---------------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rows = {}
    for (name, length), dd in refined.items():
        key = f"{name}, L = {length * 1e6:.2f} µm"
        row = {"gm/ID (S/A)": dd["gm_id"], "β/βmax": dd["beta_rel"], "ID (mA)": dd["ID"] * 1e3, "W (µm)": dd["W"] * 1e6, "CS = CL (pF)": dd["CS"] * 1e12,
               "static error (%)": 100 * dd["eps_s_exact"]}
        tag = None if length != L else ("n" if ota.is_n(tech.device(name)) else "p")
        s = sims.get(tag)
        row["fc (GHz)"] = f"{s['fc'] / 1e9:.3f}" if s else "not simulated"
        row["noise (µV)"] = f"{s['noise'] * 1e6:.1f}" if s else "not simulated"
        row["ts (ns)"] = f"{s['ts'] * 1e9:.3f}" if s else "not simulated"
        ratio = dd["ID"] / b["ID"]
        row["verdict"] = ("least current; meets fc, noise and settling in ngspice" if (name, length) == ("sg13_lv_nmos", L) else
                          f"ID × {ratio:.2f}" + (": meets the specification, at the price of the current" if s else ": longer channel" if length > L else ""))
        rows[key] = row
    rep.candidates(rows, f"sg13_lv_nmos, L = {L * 1e6:.2f} µm",
                   caption=(f"Minimum-current designs for fc = {eng(ota.FU, 'Hz')}, {eng(ota.VN, 'V')}rms, G = 2, FO = 1 by the refined flow (ideal sources; Design explains it); fc is the "
                            f"closed-loop −3 dB frequency, noise the output noise from 1 MHz and ts the 0.1 % settling time of a {VSTEP * 1e3:g} mV step in ngspice, run for the two "
                            f"shortest-channel designs."))
    rep.text(f"""
        The 3.3 V devices do not fit the 1.2 V supply and the RF variants save no current worth a different layout (Example 6.1 tabulates both with numbers),
        so the candidates are the LV pairs. The deciding quantity is the drain current at the specified noise and bandwidth. Both shortest-channel pairs
        meet fc, noise and settling in ngspice, the p-channel pair with {bp['ID'] / b['ID']:.1f} times the current and {bp['W'] / b['W']:.1f} times the width
        (γn = {bp['gamma']:.2f} against {b['gamma']:.2f} in the tables, so CLtot is {bp['refined']['CLtot'] / b['refined']['CLtot']:.1f} times larger for the same noise). Longer channels raise
        gm/gds and lower fTi: at L = 0.3 µm the current is {refined[('sg13_lv_nmos', 0.3e-6)]['ID'] / b['ID']:.1f} times as large. The pair is the
        **LV n-channel device at L = {L * 1e6:.2f} µm**; the specification (fu, noise, G, FO) is the book's, unscaled.
    """)

    # the tail and the loads, which the book draws as ideal sources
    rows = {}
    for r in study:
        key = f"{load_name}, L = {r['L'] * 1e6:.2f} µm"
        if r["d"] is None:
            rows[key] = {"gm/ID (S/A)": float("nan"), "verdict": "no design"}
            continue
        ld, dd = r["real"]["load"], r["d"]
        verdict = ("least current of the lengths that keep the loads' conductance at or below "
                   f"{100 * ota.LOAD_GDS_FRACTION:.0f} % of the pair's" if r is pick else
                   f"ID × {dd['ID'] / c['ID']:.2f}: the loads take {100 * ld['gds_ratio']:.0f} % of the pair's conductance" if ld["gds_ratio"] > ota.LOAD_GDS_FRACTION else
                   f"ID × {dd['ID'] / c['ID']:.2f}: longer channel")
        rows[key] = {"gm/ID (S/A)": ld["gm_id"], "VDSAT (V)": ld["VDSAT"], "gds / gds of the pair": ld["gds_ratio"], "noise power / the pair's": ld["noise_ratio"],
                     "Cdd (fF)": ld["Cdd"] * 1e15, "pair gm/ID (S/A)": dd["gm_id"], "OTA ID (mA)": dd["ID"] * 1e3, "static error (%)": 100 * dd["eps_s_exact"], "verdict": verdict}
    rep.candidates(rows, f"{load_name}, L = {pick['L'] * 1e6:.2f} µm",
                   caption=(f"Loads: the p-channel device at VSD = {vsd:.1f} V (the book's output common mode of {vocm:.1f} V), at the strongest inversion that keeps {margin * 1e3:.0f} mV above its VDSAT, "
                            f"for each length; the last columns are the whole OTA re-sized for fc and the noise with that load. The load carries ID."))
    rows = {name: ota.role_row(r, "load", c) for name, r in others["load"].items()}
    for name, row in rows.items():
        r = others["load"][name]
        row["verdict"] = ("same design; the RF layout gains nothing at 1 GHz" if "_rf_" in name and name != load_name else
                          f"needs a 3.3 V supply (thick oxide), here at its own VSD = {r['VDS']:.2f} V: area × {r['area'] / load['area']:.1f}, noise × {r['noise_ratio'] / load['noise_ratio']:.2f}" if "_hv_" in name else
                          "smallest device that keeps its headroom and its conductance")
    rep.candidates(rows, load_name, caption=f"The load role: the chosen device and the PDK's variants at ID = {eng(load['ID'], 'A')}. The 3.3 V device is shown for information.")
    rows = {name: (ota.role_row(r, "tail", c)) for name, r in others["tail"].items()}
    for name, row in rows.items():
        r = others["tail"][name]
        row["verdict"] = ("same design; the RF layout gains nothing at 1 GHz" if "_rf_" in name and name != tail_name else
                          f"needs a 3.3 V supply (thick oxide), here at its own VDS = {r['VDS']:.2f} V: area × {r['area'] / tail['area']:.1f}, Cdd × {r['Cdd'] / tail['Cdd']:.1f}" if "_hv_" in name else
                          "smallest device that keeps its headroom")
    rep.candidates(rows, tail_name, caption=f"The tail role: 2 ID = {eng(tail['ID'], 'A')} with its drain at the book's source node, {vs:.1f} V, at the strongest inversion that keeps {margin * 1e3:.0f} mV above VDSAT, at the shortest L.")
    gamma_l = float(real["load_mos"].lookup("STH_GM", GM_ID=load["gm_id"], L=load["L"], VDS=load["VDS"], VSB=0.0)) / (4 * tech.kB * real["load_mos"].TEMP)
    rep.text(f"""
        **Tail and loads.** The book's Figure 6.2 draws them as ideal current sources and the examples never size them, but they set what the circuit can reach, so they get a device
        each, at the bias of Figure 6.8 (source node {vs:.1f} V, output common mode {vocm:.1f} V). The tail is an n-channel device whose drain sits only {vs:.1f} V above ground: for
        {eng(tail['ID'], 'A')} it works at gm/ID = {tail['gm_id']:.4g} S/A and takes {eng(tail['W'], 'm')} of width in {tail['ng']} fingers at the shortest channel; its output conductance matters for
        the common mode only (2 gm1/gds = {tail['cm_ratio']:.0f}) and its noise is common-mode too. The loads must be p-channel (pull-up devices) with {vsd:.1f} V across them; the strongest inversion that
        keeps {margin * 1e3:.0f} mV above VDSAT is gm/ID = {load['gm_id']:.3g} S/A. What the book neglects here is their noise: such a load still has {100 * load['noise_ratio']:.0f} % of the noise power of an
        input device (gm = {load['gm'] / c['gm']:.2f} times the pair's, γ = {gamma_l:.2f} against {c['gamma']:.2f}), their conductance (it joins the pair's in the loop) and their drain capacitance
        ({eng(load['Cdd'], 'F')}, which joins the output node). A shorter load needs less current for the same noise and bandwidth because it adds output conductance, which speeds the loop and lowers the
        noise, but it lowers the loop gain and the static accuracy: the length is the shortest at which the load's conductance stays at or below {100 * ota.LOAD_GDS_FRACTION:.0f} % of the pair's,
        **L = {eng(load['L'], 'm')}**, W = {eng(load['W'], 'm')}. The RF variants give the same devices and nothing in a 1 GHz circuit asks for their layout; the 3.3 V devices
        are listed for information only.
    """)

    # ---- design -----------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    rows = [
        ["Optimum of Example 6.1: gm/ID, β = (β/βmax) βmax", f"{book['gm_id']:.2f} S/A, {book['beta']:.3f} = {book['beta_rel']:.3f} / 3", f"{BOOK['gm_id']} S/A, {BOOK['beta']}"],
        ["Noise factor γn of the table at that gm/ID", f"{book['gamma']:.3f}", f"{BOOK['gamma']} (Figure 4.2)"],
        ["CLtot = 2 γn kT / (β v²od)  (6.15)", eng(book["CLtot"], "F"), eng(BOOK["CLtot"], "F")],
        ["gm = CLtot ωu / β  (6.8)", eng(book["gm"], "S"), eng(BOOK["gm"], "S")],
        ["ID = gm / (gm/ID)", eng(book["ID"], "A"), eng(BOOK["ID"], "A")],
        ["JD = lookup(ID_W, gm/ID, L)", f"{book['JD']:.3g} A/m", f"{BOOK['JD']} A/m"],
        ["W = ID / JD", f"{eng(book['W'], 'm')} in {book['ng']} fingers", eng(BOOK["W"], "m")],
        ["CFtot = CLtot / (FO·G + 1 − β)", eng(book["CFtot"], "F"), eng(BOOK["CFtot"], "F")],
        ["CS = G CFtot, CL = FO CS", eng(book["CS"], "F"), eng(BOOK["CS"], "F")],
        ["Cgd = W lookup(CGD_W)", eng(book["Cgd"], "F"), eng(BOOK["Cgd"], "F")],
        ["CF = CFtot − Cgd", eng(book["CF"], "F"), eng(BOOK["CF"], "F")],
        ["gm/gds = lookup(GM_GDS)", f"{book['gm_gds']:.1f}", f"{BOOK['gm_gds']}"],
        ["Static gain error εs ≈ −1/(β gm/gds)  (6.14)", f"{100 * book['eps_s']:.1f} % ({100 * book['eps_s_exact']:.1f} % with εs = L0/(1 + L0) − 1)", f"{100 * BOOK['eps_s']:.0f} %"],
        ["Time to dynamic settling error 0.1 %: ts = ln(1/εd)/ωu  (6.12)", eng(book["ts"], "s"), eng(BOOK["ts"], "s")],
    ]
    rep.table(["Step", "Book flow (LV n-channel, L = 0.13 µm, ideal sources)", "Book (65 nm)"], rows,
              caption=f"The sizing flow of Example 6.2; VDS = {ota.VDS:g} V, VSB = {ota.VTAIL:g} V, fu = {eng(ota.FU, 'Hz')}, {eng(ota.VN, 'V')}rms, G = 2, FO = 1.")
    rep.text(f"""
        **Where the book's closed forms stop being good.** (6.8) takes the closed-loop bandwidth as β gm/(2π CLtot) and (6.15) the noise as 2 γn kT/(β CLtot); both
        neglect the drain junction capacitance Cdb (it adds to CLtot), the gate-bulk capacitance Cgb (it lowers β) and the output conductance rds (it raises the pole by 1/L0 and
        lowers the noise by L0/(1 + L0)). With the book's 65 nm devices L0 = {BOOK['beta'] * BOOK['gm_gds']:.1f} and the book's own simulation lands {100 * (BOOK['fc_sim'] / ota.FU - 1):+.0f} % from the bandwidth and {100 * (BOOK['noise_sim'] / ota.VN - 1):+.0f} % from the noise; here L0 = {book['L0']:.1f},
        and the book flow's circuit comes out {100 * (sa['fc'] / ota.FU - 1):+.0f} % in bandwidth, {100 * (sa['noise'] / ota.VN - 1):+.0f} % in noise (ngspice, below). The refined flow keeps the three terms.
        Along gm/ID it asks, per ampere, for the feedback factor β at which vod/vsd = −(CS/Ctot)(gm − s CFt)/(gds + β gm + s CLtot) has its −3 dB point at fu
        (CFt = CF + Cgd, Ctot = CS + CFt + Cgs + Cgb; with the loads as transistors their gds, Cdd and noise join the output node), then for the current at which the integrated noise
        (the pair's and the loads' thermal noise through the same pole) is {eng(ota.VN, 'V')}, and takes the minimum along gm/ID. Everything scales with the current at a given β and inversion level, so
        the two requirements fix β and the current separately.
    """)
    # (the three designs side by side)
    rows = [
        ["gm/ID (S/A)", book["gm_id"], b["gm_id"], c["gm_id"]],
        ["β/βmax", book["beta_rel"], b["beta_rel"], c["beta_rel"]],
        ["ID of each input device (mA)", book["ID"] * 1e3, b["ID"] * 1e3, c["ID"] * 1e3],
        ["Input pair W (µm)", book["W"] * 1e6, b["W"] * 1e6, c["W"] * 1e6],
        ["CS = CL (pF)", book["CS"] * 1e12, b["CS"] * 1e12, c["CS"] * 1e12],
        ["CF (fF)", book["CF"] * 1e15, b["CF"] * 1e15, c["CF"] * 1e15],
        ["Tail: 2 ID (mA), W (µm)", f"ideal, {2 * book['ID'] * 1e3:.2f}", f"ideal, {2 * b['ID'] * 1e3:.2f}", f"{tail['ID'] * 1e3:.2f} mA, {tail['W'] * 1e6:.0f} µm ({tail_name}, L = {tail['L'] * 1e6:.2f} µm)"],
        ["Loads: ID each (mA), W (µm)", f"ideal, {book['ID'] * 1e3:.2f}", f"ideal, {b['ID'] * 1e3:.2f}", f"{load['ID'] * 1e3:.2f} mA, {load['W'] * 1e6:.0f} µm ({load_name}, L = {load['L'] * 1e6:.2f} µm)"],
        ["fc, ngspice (GHz)", sa["fc"] / 1e9, sb["fc"] / 1e9, sc["fc"] / 1e9],
        ["Output noise, ngspice (µV)", sa["noise"] * 1e6, sb["noise"] * 1e6, sc["noise"] * 1e6],
        ["0.1 % settling time, ngspice (ns)", sa["ts"] * 1e9, sb["ts"] * 1e9, sc["ts"] * 1e9],
    ]
    rep.table(["", "Book flow, ideal sources", "Refined flow, ideal sources", "Refined flow, transistor tail and loads"], rows,
              caption=f"The three designs for fu = {eng(ota.FU, 'Hz')} and {eng(ota.VN, 'V')}rms and what ngspice gives for each. The refined flow lands on the specification; the "
                      f"book flow overshoots the bandwidth and, as a result, the noise; the transistor circuit needs {100 * (c['ID'] / b['ID'] - 1):.0f} % more current than its ideal-source "
                      f"counterpart because of the loads (their noise, conductance and capacitance).", digits=4, align="lrrr")

    # ---- ngspice check: the book flow with ideal sources ------------------------------------------------------------------------------
    rep.heading("ngspice check")
    op = sa["op"]
    d = book
    bias = ota.bias_voltages(nch, d)
    rep.text(f"""
        Figure 6.8 as simulated for the book flow: M1A and M1B of W = {eng(d['W'], 'm')} ({d['ng']} fingers) and L = {eng(L, 'm')}, an ideal tail source of 2 ID = {eng(2 * d['ID'], 'A')}
        (the source node settles at {op['v(s)']:.3f} V), ideal load sources of ID with an ideal CMFB at {bias['vocm']:.1f} V (the book's 0.8 V), CS = CL = {eng(d['CS'], 'F')},
        CF = {eng(d['CF'], 'F')}, 50 MΩ gate bias resistors at {bias['vb']:.3f} V that set DC only (they are noiseless here), and a differential source.
    """)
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
    ], caption="Operating point of the book-flow pair: lookups against ngspice.")

    # the book flow's closed forms against ngspice, and the refined model
    model = ota.refined_model(nch, L, d)
    fl, closed_lin, loop = ota.simulate_loop("ex6_02_lin", op, d)
    a0_lin, fc_lin = ota.closed_loop_bandwidth(fl, closed_lin)
    l0_lin = float(np.abs(loop[np.argmin(np.abs(fl - 1e6))]))
    fu_lin = float(np.exp(ota.crossing(np.log(fl), np.abs(loop), 1.0)))
    phase = np.degrees(np.unwrap(np.angle(loop)))
    pm = 180 + float(np.interp(np.log(fu_lin), np.log(fl), phase))
    rep.book_formula([
        ("Low-frequency gain |vod/vsd|: G L0/(1 + L0)  (6.13)", d["g"] * d["L0"] / (1 + d["L0"]), sa["A0"]),
        ("Closed-loop −3 dB frequency (GHz): fu = β gm / (2π CLtot)  (6.8)", ota.FU / 1e9, sa["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV): 2 γn kT / (β CLtot)  (6.15)", ota.VN * 1e6, sa["noise"] * 1e6),
        ("0.1 % settling time of a 10 mV step (ns): ln(1/εd)/ωu  (6.12)", d["ts"] * 1e9, sa["ts"] * 1e9),
    ], caption=f"The book's closed forms against ngspice for the book-flow design (not counted in the section's agreement: they are formulas of the book that neglect Cdb, Cgb and rds). "
               f"Here L0 = {d['L0']:.1f}, against {BOOK['beta'] * BOOK['gm_gds']:.1f} for the 65 nm devices, so what they neglect is {100 / d['L0']:.0f} % in the pole alone.")
    h_model = model["A0"] * (1 - 1j * sa["f"] / model["fz"]) / (1 + 1j * sa["f"] / model["fp"])
    rep.compare([
        ("Low-frequency gain |vod/vsd|", model["A0"], sa["A0"]),
        ("Closed-loop pole fp (GHz): (gds + β gm)/(2π CLtot)", model["fp"] / 1e9, sa["fp"] / 1e9),
        ("Right-half-plane zero fz (GHz): gm/(2π CFtot)", model["fz"] / 1e9, sa["fz"] / 1e9),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(sa["f"], h_model)[1] / 1e9, sa["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model["noise"] * 1e6, sa["noise"] * 1e6),
        ("0.1 % settling time (ns)", ota.refined_settling_time(model) * 1e9, sa["ts"] * 1e9),
    ], labels=("Refined model from the tables", "ngspice"),
        caption="The same circuit with the drain junction (Cdb), the gate-bulk capacitance and rds kept, from the tables only: "
                "vod/vsd = −(CS/Ctot)(gm − s CFt)/(gds + β gm + s CLtot), one pole and one right-half-plane zero, and v²od = 2 γn kT/(β CLtot) · L0/(1 + L0).")

    s_model = np.sqrt(2 * 4 * kt * d["gamma"] * model["gm"]) / np.abs(model["gt"] + 1j * 2 * np.pi * sa["fn"] * model["CLtot"])
    bode_noise_figure(rep, "fig6_9", sa, h_model, s_model, kt,
                      "Cf. the book's Figure 6.9, for the book-flow design, from ngspice (solid) and from the refined model of the tables (dashed). Top: closed-loop differential gain with its −3 dB point. "
                      "Middle: noise voltage density at the output. Bottom: rms noise accumulated from 1 MHz upwards, against the specification.",
                      labels=("refined model from the tables", "refined model, thermal noise of M1A and M1B"))

    # transient
    t, v, err = sa["t"], sa["v"], sa["err"]
    t_step = ota.T_STEP + ota.T_RISE / 2
    v_model = np.where(t >= t_step, model["A0"] * VSTEP * (1 - model["ts_factor"] * np.exp(-(t - t_step) / model["tau"])), 0.0)
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 5.6))
    ax1.plot(t * 1e9, v * 1e3, color="#1f4e79", label="ngspice")
    ax1.plot(t * 1e9, v_model * 1e3, "--", color="#c55a11", linewidth=1.0, label="refined model from the tables")
    ax1.annotate(f"{sa['vf'] * 1e3:.2f} mV", (3.0, sa["vf"] * 1e3), textcoords="offset points", xytext=(-48, -14), fontsize=8)
    ax1.set_ylabel("vod (mV)")
    ax1.set_xlim(0, 3)
    ax1.legend(fontsize=7, loc="lower right")
    ax2.semilogy(t * 1e9, np.maximum(err, 1e-5), color="#1f4e79")
    ax2.plot([(t_step + sa["ts"]) * 1e9], [ota.ED], "o", color="#c55a11", markerfacecolor="none")
    ax2.annotate(f"{(t_step + sa['ts']) * 1e9:.2f} ns", ((t_step + sa["ts"]) * 1e9, ota.ED), textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax2.axhline(ota.ED, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Dynamic settling error")
    ax2.set_ylim(1e-4, 3)
    ax2.set_xlim(0, 3)
    for ax in (ax1, ax2):
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "fig6_10", f"Cf. the book's Figure 6.10: response of the book-flow design to a {VSTEP * 1e3:g} mV differential input step applied at 1 ns. Top: differential output, ngspice and the refined model. "
                               f"Bottom: its distance from the final value relative to the step on a log axis; the circle is where it falls to 0.1 %.")

    # loop gain
    f, h = sa["f"], sa["h"]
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
    rep.figure(fig, "loop", "Closed-loop gain and loop gain of the book-flow design (the book's Figure 6.4, simulated). The loop gain is the return ratio of the transconductance of the "
                            "small-signal circuit of Figure 6.3 built from the simulated operating point.")

    mo = ota.refined_from_elements(op["m1a_gm"], op["m1a_gds"], op["m1a_cgg"], op["m1a_cgd"], op["m1a_cdd"], d["CS"], d["CF"], d["CL"], d["gamma"], nch.TEMP)
    # a current injected into the floating gate node returns gm/(s Ctot (gds + beta gm)) as output voltage; the model's shot noise of the
    # gate-source and gate-drain currents (igs, igd) of both devices adds in power
    s_gate = np.sqrt(2 * (op["m1a_sigs"] + op["m1a_sigd"])) * abs(mo["gm"] / (2 * np.pi * 1e4 * mo["Ctot"] * mo["gt"]))
    # the drain current's flicker noise (SFL at 1 Hz, 1/f), seen at the output through 1/gt
    s_flicker = np.sqrt(2 * op["m1a_sfl"] / 1e4) / mo["gt"]
    s_low = float(np.hypot(s_gate, s_flicker))
    rep.compare([("Output noise density at 10 kHz (nV/√Hz): shot noise of the model's gate currents", s_gate * 1e9, float(np.interp(1e4, sa["fn"], sa["sn"])) * 1e9),
                 ("The same with the flicker noise of the drain currents added", s_low * 1e9, float(np.interp(1e4, sa["fn"], sa["sn"])) * 1e9)],
                labels=("Estimate", "ngspice"), caption="The rise of the noise spectrum below 1 MHz in the simulated noise figure: two contributions that the thermal-noise equations of the book do not contain.")
    rep.text(f"""
        **What the book's equations leave out explains the differences.** The closed-loop bandwidth is {100 * (sa['fc'] / ota.FU - 1):+.0f} %, the noise
        {100 * (sa['noise'] / ota.VN - 1):+.0f} % and the settling time {100 * (sa['ts'] / d['ts'] - 1):+.0f} % from the design values, the same directions as in the book
        ({100 * (BOOK['fc_sim'] / ota.FU - 1):+.0f} %, {100 * (BOOK['noise_sim'] / ota.VN - 1):+.0f} %, {100 * (BOOK['ts_sim'] / BOOK['ts'] - 1):+.0f} %) and larger because the loop gain is smaller:
        L0 = β gm/gds = {d['L0']:.1f} here against {BOOK['beta'] * BOOK['gm_gds']:.1f} there. The drain junction capacitance Cdb adds {100 * (model['CLtot'] / d['CLtot'] - 1):.0f} % to CLtot
        and lowers the bandwidth and the noise by that much; rds raises the pole by 1/L0 = {100 / model['L0']:.0f} % and lowers the noise by the factor L0/(1 + L0) = {model['L0'] / (1 + model['L0']):.2f}; the
        gate-bulk capacitance, which the book's β leaves out, lowers β. With these three kept, the tables alone predict the pole to
        {100 * abs(model['fp'] / sa['fp'] - 1):.1f} %, the noise to {100 * abs(model['noise'] / sa['noise'] - 1):.1f} % and the settling time to {100 * abs(ota.refined_settling_time(model) / sa['ts'] - 1):.1f} %.
        The right-half-plane zero at {eng(sa['fz'], 'Hz')} makes the output dip at the step (Figure 6.10(a)) and adds {eng(model['tau'] * np.log(model['ts_factor']), 's')} to the 0.1 % settling time.
    """)
    rep.text(f"""
        The loop gain cannot be opened in the transistor-level circuit, because Cgd is a feedback path inside the device. It is measured instead on
        Figure 6.3 built from the simulated operating point (gm, gds, Cgs + Cgb, Cgd, Cdb), whose closed-loop response
        ({eng(fc_lin, 'Hz')}, {a0_lin:.3f}) matches the transistor-level one ({eng(sa['fc'], 'Hz')}, {sa['A0']:.3f}): L0 = {l0_lin:.2f} (β gm/gds = {model['L0']:.2f}), unity gain at {eng(fu_lin, 'Hz')}
        (fp sqrt((L0 − 1)/(L0 + 1)) = {eng(model['fu_loop_exact'], 'Hz')}; the book's (6.8) takes fp ≈ fu ≈ β gm/(2π CLtot)), phase margin {pm:.0f}°.
        The static gain error of the circuit, A0/G − 1 with the simulated Cgd in CFtot, is {100 * (sa['A0'] / (d['CS'] / (d['CF'] + op['m1a_cgd'])) - 1):.1f} %
        ({100 * d['eps_s_exact']:.1f} % by (6.14)); the final value of the step is {sa['vf'] * 1e3:.3f} mV for {VSTEP * 1e3:g} mV ({sa['vf'] / VSTEP:.3f}).
        Below 1 MHz the simulated output noise climbs above the thermal plateau, for two reasons that the book's thermal-noise equations leave out. The DC solution shows {sa['ig'] * 1e12:.0f} pA of gate leakage
        in each device of the PSP model, whose shot noise the gate capacitances integrate (the 50 MΩ resistors leave the gates floating above their {1 / (2 * np.pi * ota.R_BIAS * model['Ctot']) / 1e3:.1f} kHz corner); and the model has flicker noise. Together they
        account for the density at 10 kHz (table above). Both belong to the test bench and the device model rather than to the switched-capacitor circuit, so the integrals start at 1 MHz as in the book's Figure 6.9(c)
        (from 1 kHz the total would be {sa['noise_1k'] * 1e6:.1f} µV).
    """)

    # ---- the transistor circuit ------------------------------------------------------------------------------------------------------
    rep.heading("Tail and loads as transistors")
    rep.text(f"""
        Figure 6.8 again for the transistor design: the pair M1A and M1B of W = {eng(c['W'], 'm')} ({c['ng']} fingers), the tail ({tail_name}, W = {eng(tail['W'], 'm')}, L = {eng(tail['L'], 'm')}, gate at
        {rb['vgt']:.3f} V so that it carries {eng(op_c['mt_id'], 'A')}) and the two loads ({load_name}, W = {eng(load['W'], 'm')}, L = {eng(load['L'], 'm')}, gate at {rb['vgl']:.3f} V, {eng(op_c['mla_id'], 'A')} each)
        as PSP transistors; CS = CL = {eng(c['CS'], 'F')}, CF = {eng(c['CF'], 'F')}; the pair's gate bias is solved so that the source node sits at {op_c['v(s)']:.3f} V. The common-mode feedback is the
        ideal one of the book (a current into both outputs that holds their average at {vocm:.1f} V; the output settles at {op_c['v(op)']:.3f} V), in parallel with the loads: no gate loop that has to be kept stable.
    """)
    rep.compare([
        ("Pair: VGS (V)", c["VGS"], op_c["m1a_vgs"]),
        ("Pair: ID (mA)", c["ID"] * 1e3, op_c["m1a_id"] * 1e3),
        ("Pair: gm (mS)", c["gm"] * 1e3, op_c["m1a_gm"] * 1e3),
        ("Pair: gm/gds", c["gm_gds"], op_c["m1a_gm"] / op_c["m1a_gds"]),
        ("Pair: Cgs (fF)", c["Cgs"] * 1e15, op_c["m1a_cgs"] * 1e15),
        ("Pair: Cgd (fF)", c["Cgd"] * 1e15, op_c["m1a_cgd"] * 1e15),
        ("Pair: Cdb = Cdd − Cgd (fF)", c["Cdb"] * 1e15, (op_c["m1a_cdd"] - op_c["m1a_cgd"]) * 1e15),
        ("Tail: VGS for 2 ID (V)", tail["VGS"], rb["vgt"]),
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
        ("Closed-loop pole fp (GHz)", model_c["fp"] / 1e9, sc["fp"] / 1e9),
        ("Closed-loop −3 dB frequency (GHz)", ota.closed_loop_bandwidth(sc["f"], h_c)[1] / 1e9, sc["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", model_c["noise"] * 1e6, sc["noise"] * 1e6),
        ("0.1 % settling time of a 10 mV step (ns)", ota.refined_settling_time(model_c) * 1e9, sc["ts"] * 1e9),
    ], labels=("Refined model with the loads", "ngspice, transistors"),
        caption="The refined model of the tables for the transistor design, with the loads' conductance, drain capacitance and thermal noise added at the output node (all from the tables at the designed bias).")
    lo = lambda s: ota.integrate_noise(sc["fn"], s, 1e6, 3e9)  # noqa: E731  (noise from 1 MHz to 3 GHz, V)
    hi = lambda s: ota.integrate_noise(sc["fn"], s, 3e9)  # noqa: E731  (noise above 3 GHz, V)
    l0_pair = c["gm"] * model_c["beta"] / op_c["m1a_gds"]      # beta gm/gds of the pair alone, the loop gain with ideal sources
    rep.circuits([
        ("Low-frequency gain |vod/vsd|", sci["A0"], sc["A0"]),
        ("Closed-loop −3 dB frequency (GHz)", sci["fc"] / 1e9, sc["fc"] / 1e9),
        ("Integrated output noise from 1 MHz (µV)", sci["noise"] * 1e6, sc["noise"] * 1e6),
        ("0.1 % settling time of a 10 mV step (ns)", sci["ts"] * 1e9, sc["ts"] * 1e9),
    ], labels=("Ideal current sources", "Transistor tail and loads"),
        caption="The transistor design's pair and capacitors with the book's ideal sources and with the transistors (two simulations compared with each other, not a prediction).")
    s_model_c = np.sqrt(2 * (c["sth"] + load["sth"])) / np.abs(model_c["gt"] + 1j * 2 * np.pi * sc["fn"] * model_c["CLtot"])
    bode_noise_figure(rep, "fig_real", sc, h_c, s_model_c, kt,
                      "The transistor design: closed-loop gain, output noise density and accumulated noise from ngspice (solid) and from the refined model with the loads (dashed). Above a few GHz the simulated "
                      "noise leaves the model, which has the loads' thermal noise at DC only (the excess comes with the loads, text below).",
                      labels=("refined model with the loads", "refined model, thermal noise of the pair and the loads"))
    rep.text(f"""
        The loads cost {abs(100 * (sc['A0'] / sci['A0'] - 1)):.1f} % of the low-frequency gain (their conductance, {100 * load['gds_ratio']:.0f} % of the pair's, lowers L0 from
        {l0_pair:.1f} to {model_c['L0']:.1f}) and add {100 * (sc['noise'] / sci['noise'] - 1):.0f} % to the output noise, which the refined flow has sized for: {sc['noise'] * 1e6:.0f} µV against the
        specified {ota.VN * 1e6:g} µV, at {c['ID'] / b['ID']:.2f} times the current of the ideal-source design ({eng(c['ID'], 'A')} against {eng(b['ID'], 'A')} per side; W = {eng(c['W'], 'm')} against {eng(b['W'], 'm')}).
        The book's remedy of scaling the book-flow design to the specified noise cannot do this: it ignores the loads' share. The simulated noise is {100 * (sc['noise'] / model_c['noise'] - 1):+.1f} % from the
        prediction: from 1 MHz to 3 GHz ngspice gives {lo(sc['sn']) * 1e6:.1f} µV against {lo(np.abs(s_model_c)) * 1e6:.1f} µV from the tables, above 3 GHz {hi(sc['sn']) * 1e6:.1f} µV against {hi(np.abs(s_model_c)) * 1e6:.1f} µV (figure above). With the
        loads replaced by ideal sources and only the tail left as a transistor the noise is {sct['noise'] * 1e6:.1f} µV, as with every source ideal ({sci['noise'] * 1e6:.1f} µV), so the excess comes with the loads: the drain noise of the p-channel
        device rises with frequency in the PSP model (its cause, probably non-quasi-static noise, is not examined here), a frequency dependence that the tables, which hold the thermal noise density at DC, do not carry.
        Bandwidth and settling time are what the flow aimed for ({100 * (sc['fc'] / ota.FU - 1):+.1f} % and {sc['ts'] * 1e9:.2f} ns).
    """)

    # ---- noise scaling (the book flow) ---------------------------------------------------------------------------------------------------
    rep.heading("Noise scaling (the book's remedy, page 330)")
    S = (sa["noise"] / ota.VN) ** 2
    scaled = dict(book)
    for key in ("CLtot", "gm", "ID", "W", "CFtot", "CS", "CL", "Cgd", "CF", "Cgs", "Cgg", "Cdb", "Cdd"):
        scaled[key] = book[key] * S
    scaled["ng"] = nch.fingers(scaled["W"])
    scn = analyse("scaled", nch, scaled)
    rep.table(["", "ID", "W", "CS = CL", "CF", "fc (ngspice)", "noise (ngspice)", "ts (ngspice)"],
              [["Book flow", eng(book["ID"], "A"), eng(book["W"], "m"), eng(book["CS"], "F"), eng(book["CF"], "F"), eng(sa["fc"], "Hz"), eng(sa["noise"], "V"), eng(sa["ts"], "s")],
               [f"Scaled by S = {S:.3f}", eng(scaled["ID"], "A"), eng(scaled["W"], "m"), eng(scaled["CS"], "F"), eng(scaled["CF"], "F"), eng(scn["fc"], "Hz"), eng(scn["noise"], "V"), eng(scn["ts"], "s")]],
              caption=f"Multiplying every capacitance, the width and the current of the book-flow design by S = (v_sim/v_spec)² keeps gm/C, so the response does not change, and lowers the noise to the specification: "
                      f"the current falls by {100 * (1 - S):.0f} % (the book: 19 %). The refined flow does this in one step and also puts the bandwidth on its specification.")
    rep.text(f"""
        The scaled design has the noise of the specification ({scn['noise'] * 1e6:.1f} µV against {ota.VN * 1e6:g} µV) with the same bandwidth ({100 * (scn['fc'] / sa['fc'] - 1):+.1f} %) and settling
        time ({100 * (scn['ts'] / sa['ts'] - 1):+.1f} %), but its bandwidth stays {100 * (scn['fc'] / ota.FU - 1):.0f} % above the specification: the refined flow's ideal-source design needs
        {eng(b['ID'], 'A')} against this one's {eng(scaled['ID'], 'A')}.
    """)

    # ---- alternatives ---------------------------------------------------------------------------------------------------------------------
    rows = []
    gamma = book["gamma"]
    entries = [("K minimum (Example 6.1)", book)]
    for label, rel in (("β = 2/3 βmax, first-order optimum (6.29)", 2 / 3), ("β = 3/4 βmax, the book's design flow (page 331)", 0.75)):
        entries.append((label, ota.design_fixed_beta(nch, L, ota.FU, rel, gamma=gamma)))
    for gm_id in (17.0, 15.0, 13.0, 11.0):
        wti = float(nch.lookup("GM_CGS", GM_ID=gm_id, L=L, **ota.condition(nch)))
        beta = float(ota.beta_of(wu / wti))
        entries.append((f"gm/ID = {gm_id:g} S/A on the K curve: smaller W for more current", ota.design(nch, L, ota.FU, gm_id, beta, gamma=gamma)))
    for label, dd in entries:
        rows.append([label, dd["gm_id"], dd["beta_rel"], dd["ID"] * 1e3, dd["ID"] / book["ID"], dd["W"] * 1e6, dd["W"] / book["W"]])
    rep.table(["Design", "gm/ID (S/A)", "β/βmax", "ID (mA)", "ID / minimum", "W (µm)", "W / minimum"], rows,
              caption=f"Other design points of the book's flow for the same specification (γn = {gamma:.3f} held constant, as the book assumes): the flows of the book and, as page 330 "
                      "suggests, a lower inversion level that trades a little current for a much smaller device.", digits=4)

    # ---- differences ----------------------------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The device is the LV n-channel transistor at L = {eng(L, 'm')} (100 nm in the book); G, FO, fu, the noise and the settling accuracy are the book's.",
        f"The book flow is larger than the book's: ID = {eng(book['ID'], 'A')} against {eng(BOOK['ID'], 'A')}, W = {eng(book['W'], 'm')} against {eng(BOOK['W'], 'm')}. Of the "
        f"{100 * (book['ID'] / BOOK['ID'] - 1):.0f} % in current, {100 * (book['gamma'] / BOOK['gamma'] - 1):.0f} % is γn ({book['gamma']:.2f} from the tables against the book's assumed 0.7) and "
        f"{100 * ((1 / book['beta'] ** 2 / book['gm_id']) / (1 / BOOK['beta'] ** 2 / BOOK['gm_id']) - 1):.0f} % is the K factor (6.18): the optimum moves to {book['gm_id']:.1f} S/A with β = {book['beta']:.3f} because fTi is lower (Example 6.1).",
        f"The intrinsic gain is lower (gm/gds = {book['gm_gds']:.1f} against {BOOK['gm_gds']}), so the static gain error is {100 * book['eps_s_exact']:.0f} % (εs = −1/L0: {100 * book['eps_s']:.0f} %) against {100 * BOOK['eps_s']:.0f} %; "
        "the book's remark that such an error is not practical for a real application applies more strongly. The loop gain is small enough (L0 = "
        f"{book['L0']:.1f}) that the approximations fp ≈ fu and εs ≈ −1/L0 are no longer good, which is where the {abs(100 * (sa['noise'] / ota.VN - 1)):.0f} % and {100 * (sa['fc'] / ota.FU - 1):.0f} % of the closed forms come from "
        "(they are shown as the book's formulas, not counted in the agreement).",
        f"Cgd is {book['Cgd'] / book['W'] * 1e9:.2f} fF/µm of width against the book's {BOOK['Cgd'] / BOOK['W'] * 1e9:.2f}, so CF = CFtot − Cgd is only {eng(book['CF'], 'F')}.",
        "The book's text writes the expected low-frequency gain as CS/CF (1 + εs) = 1.7; it is G (1 + εs) with G = CS/CFtot = 2 and εs = −15 %.",
        "The bias of the test bench has no counterpart in the book's text: the PSP model's gate leakage and the 50 MΩ resistors give the noise rise below 1 MHz (above); the 50 MΩ resistors are made noiseless.",
        "The loop gain is measured on the small-signal circuit built from the simulated operating point, not on the transistor-level circuit (Cgd cannot be cut out of the device).",
        f"The design to build is the transistor circuit: the tail ({tail_name}, L = {eng(tail['L'], 'm')}) and the loads ({load_name}, L = {eng(load['L'], 'm')}) are PDK devices chosen in Device choice, where the book keeps them ideal. "
        f"The refined flow sizes the whole OTA with their noise, conductance and capacitance in it: ID = {eng(c['ID'], 'A')} (the book flow with ideal sources: {eng(book['ID'], 'A')}, its noise remedy {eng(scaled['ID'], 'A')}), "
        f"{sc['noise'] * 1e6:.0f} µV and {eng(sc['fc'], 'Hz')} in ngspice. The output common mode is the book's {vocm:.1f} V.",
        "The tables hold thermal noise at DC; the simulated p-channel loads have more noise above a few GHz (probably non-quasi-static noise of the PSP model; the section shows that the excess comes with the loads), which the prediction of the noise with transistor loads does not contain.",
    ])

    rep.value("device", "sg13_lv_nmos")
    for key, val, unit in (("ID", c["ID"], "A"), ("W", c["W"], "m"), ("L", L, "m"), ("gm", c["gm"], "S"), ("gm_id", c["gm_id"], "S/A"), ("beta", c["beta"], ""),
                           ("CLtot", c["CLtot"], "F"), ("CFtot", c["CFtot"], "F"), ("CS", c["CS"], "F"), ("CL", c["CL"], "F"), ("CF", c["CF"], "F"),
                           ("fc_ngspice", sc["fc"], "Hz"), ("noise_ngspice", sc["noise"], "V"), ("ts_ngspice", sc["ts"], "s"),
                           ("ID_book_flow", book["ID"], "A"), ("W_book_flow", book["W"], "m"), ("ID_ideal_refined", b["ID"], "A"),
                           ("ID_scaled", scaled["ID"], "A"), ("W_scaled", scaled["W"], "m")):
        rep.value(key, val, unit)
    rep.summary(
        "Basic OTA sized for fu = 1 GHz and 100 µV noise (SC gain stage)",
        devices=list(dict.fromkeys(["sg13_lv_nmos", tail_name, load_name])),
        headline=
        f"W = {c['W'] * 1e6:.0f} µm in {c['ng']} fingers, L = {L * 1e6:.2f} µm, ID = {eng(c['ID'], 'A')}, CS = CL = {eng(c['CS'], 'F')}, CF = {eng(c['CF'], 'F')} with tail ({tail_name}, {tail['W'] * 1e6:.0f} µm) and loads "
        f"({load_name}, L = {load['L'] * 1e6:.2f} µm, {load['W'] * 1e6:.0f} µm) as transistors; ngspice: fc = {eng(sc['fc'], 'Hz')}, {sc['noise'] * 1e6:.0f} µV, 0.1 % settling in {eng(sc['ts'], 's')}; "
        f"the book flow with ideal sources needs {eng(book['ID'], 'A')} ({sa['fc'] / 1e9:.2f} GHz, {sa['noise'] * 1e6:.0f} µV), the refined flow with ideal sources {eng(b['ID'], 'A')}",
    )
    rep.save()


if __name__ == "__main__":
    main()
