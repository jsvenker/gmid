"""Example 4.1: sizing of a low-noise intrinsic gain stage (book p. 179-180).

Book: size the circuit of Figure 4.3 for an input-referred thermal noise of 1 nV/rtHz, with the
inversion level at the optimum of noise, gain-bandwidth product and current, the maximum of
fT x gm/ID (eq. 4.4, Figure 4.4). In the book's 65 nm process: gm/ID = 7 S/A, L = 60 nm,
gamma = 0.8, gm = 13.2 mS, ID = 1.9 mA, ID/W = 84.4 uA/um, W = 22.4 um.
"""

import numpy as np

from _ch4 import KB, book_lengths, fit_white_and_flicker, gamma, gate_resistance, igs_lines, parasitic_noise, psp_value, snap_length
from bookkit import Report, eng, figure, spice, tech

VN = 1e-9  # input-referred thermal noise, V/rtHz
FO = 10.0  # fan-out CL/Cgg of the stage's simulation: its gain-bandwidth product is fT/FO (eq. 4.4)
G = np.arange(3.0, 29.0, 0.1)  # the gm/ID grid of the optimum search and of the plots (S/A)


def reachable(mos, L, g=G):
    """The part of the gm/ID grid below 97 % of the device's maximum: lookups closer to it are ill defined."""
    return g[g <= 0.97 * np.nanmax(mos.lookup("GM_ID", L=L))]


def merit(mos, L, g=G):
    """fT, gamma and the figures of merit of eq. (4.4) along gm/ID: fT x gm/ID, and divided by
    gamma, which the book keeps constant and that differs a lot between the IHP devices."""
    fT = mos.lookup("GM_CGG", GM_ID=g, L=L) / (2 * np.pi)
    gam = gamma(mos, GM_ID=g, L=L)
    return fT, gam, fT * g, fT * g / gam


def optimum(mos, L):
    """The gm/ID that maximizes fT x gm/ID / gamma at this L, and everything at that point."""
    fT, gam, fom, fom_gamma = merit(mos, L)
    k = int(np.nanargmax(fom_gamma))
    g = float(G[k])
    gm = 4 * KB * mos.TEMP * gam[k] / VN**2
    ID = gm / g
    at = dict(GM_ID=g, L=L)
    jd = mos.lookup("ID_W", **at)
    W = ID / jd
    return dict(L=L, vds=mos.vdd / 2, g=g, gamma=float(gam[k]), fT=float(fT[k]), fom=float(fom[k]), fom_gamma=float(fom_gamma[k]),
                gm=gm, ID=ID, JD=jd, W=W, ng=mos.fingers(W), VGS=mos.lookup_vgs(**at),
                Cgg=W * mos.lookup("CGG_W", **at), sth=mos.lookup("STH_W", **at) * W, sfl=mos.lookup("SFL_W", **at) * W)


def simulate(mos, d):
    """Figure 4.3 in ngspice: the stage with an ideal current source, CL = FO x Cgg, and a noise
    analysis from 1 Hz to 10 GHz of the input-referred noise; a second one over 10 MHz at 1 GHz
    that gives the contribution of every noise source of the model."""
    CL = FO * d["Cgg"]
    deck = [
        "* Example 4.1: low-noise intrinsic gain stage",
        *tech.header(mos),
        *igs_lines(mos, d["W"], d["L"], d["ID"], CL),
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        "noise v(out) vin dec 20 1 10G",
        "setplot noise1",
        "write ex4_01_noise.raw onoise_spectrum inoise_spectrum",
        "ac lin 1 1G 1G",
        "let gain1g = abs(v(out))",
        "print gain1g",
        "noise v(out) vin lin 2 1G 1.01G 1",
        "setplot noise4",
        "print all",
        ".endc",
        ".end",
    ]
    return spice.run("ex4_01", deck), CL


def main():
    rep = Report("4.1", "Sizing of a low-noise IGS", pages="179-180")
    rep.text(f"""
        Book: size the intrinsic gain stage of Figure 4.3 for an input-referred thermal noise of
        {VN * 1e9:g} nV/rtHz, with the inversion level at the best tradeoff between noise,
        gain-bandwidth product and supply current, the maximum of fT x gm/ID (eq. 4.4, Figure 4.4).
        In the book's 65 nm process the maximum lies at gm/ID = 7 S/A with L = 60 nm, where
        gamma = 0.8: gm = 4kT gamma / vn^2 = 13.2 mS, ID = 1.9 mA, ID/W = 84.4 µA/µm, W = 22.4 µm.
    """)

    # ---- the book's Figures 4.2 and 4.4 for the IHP devices
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    fig, axes = figure(1, 2, size=(9.0, 3.6), sharey=True)
    for ax, mos, label in zip(axes, (nch, pch), ("(a) n-channel", "(b) p-channel")):
        for L in book_lengths(mos):
            g = reachable(mos, L)
            ax.plot(g, gamma(mos, GM_ID=g, L=L), label=f"L = {L * 1e9:.0f} nm")
        ax.set_xlabel("gm/ID (S/A)")
        ax.set_title(f"{label}, {mos.name}", fontsize=9)
        ax.set_ylim(0.4, 2.4)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("gamma")
    rep.figure(fig, "gamma", "Noise parameter gamma = STH / (4kT gm) of the 1.2 V devices (the book's Figure 4.2), VDS = 0.6 V.")

    lengths_fom = [snap_length(nch, f * nch.lmin) for f in (1.0, 1.5, 4.0)]  # the book's 60, 100 and 250 nm
    fig, ax = figure()
    for L in lengths_fom:
        g = reachable(nch, L)
        fT, gam, fom, fom_gamma = merit(nch, L, g)
        line, = ax.plot(g, fom / 1e9, label=f"L = {L * 1e9:.0f} nm")
        k = int(np.nanargmax(fom))
        ax.plot(g[k], fom[k] / 1e9, "o", color=line.get_color())
    ax.set_xlim(4, 26)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("fT x gm/ID (GHz S/A)")
    ax.legend()
    rep.figure(fig, "fom", f"Product of transit frequency and transconductance efficiency of {nch.name} (the book's Figure 4.4), VDS = 0.6 V; the dots mark the maxima.")

    # ---- device choice
    candidates = {}
    rows = {}
    for name in tech.STANDARD + tech.RF:
        mos = tech.device(name)
        lengths = [mos.lmin]
        if name == "sg13_lv_nmos":
            lengths += [snap_length(mos, 1.5 * mos.lmin), snap_length(mos, 4 * mos.lmin)]
        for L in lengths:
            rows[f"{name}, L = {L * 1e6:.2f} µm"] = (mos, optimum(mos, L))
    # the 1.2 V standard devices are the candidates; the 3.3 V and RF ones are listed for information
    best = max((key for key in rows if "_lv_" in key and "_rf_" not in key), key=lambda key: rows[key][1]["fom_gamma"])
    best_standard = rows[best][1]
    for key, (mos, d) in rows.items():
        rf = "_rf_" in key
        verdict = ""
        if key != best:
            verdict = f"{best_standard['fom_gamma'] / d['fom_gamma']:.2f}x the current at equal noise and GBW"
            if "_hv_" in key:
                verdict = f"needs a 3.3 V supply (VDS = {d['vds']:g} V); " + verdict
        if rf:
            verdict += " (RF layout, not asked for)"
        candidates[key] = {
            "L (µm)": d["L"] * 1e6, "VDS (V)": d["vds"], "(gm/ID) at optimum (S/A)": d["g"], "gamma": d["gamma"],
            "fT (GHz)": d["fT"] / 1e9, "fT gm/ID / gamma (GHz S/A)": d["fom_gamma"] / 1e9,
            "ID for 1 nV/rtHz (mA)": d["ID"] * 1e3, "W (µm)": d["W"] * 1e6, "verdict": verdict.strip("; "),
        }
    rep.heading("Device choice")
    rep.candidates(candidates, best,
                   caption="Every device at the maximum of fT x gm/ID / gamma (eq. 4.4 with the device's own gamma) along gm/ID, "
                           "VDS = half its supply. The current is that of the noise specification at that point; relative to "
                           "the best device it is also the current needed for the same noise and the same gain-bandwidth product.")
    mos, d = rows[best]
    pmos_row = rows[f"sg13_lv_pmos, L = {mos.lmin * 1e6:.2f} µm"][1]
    hv = [rows[key][1] for key in rows if "_hv_" in key and "_rf_" not in key]
    rf_twin = rows[f"{mos.name.replace('_lv_', '_lv_rf_')}, L = {mos.lmin * 1e6:.2f} µm"][1]
    fig, ax = figure()
    for name in tech.STANDARD:
        m2 = tech.device(name)
        g = reachable(m2, m2.lmin)
        line, = ax.plot(g, merit(m2, m2.lmin, g)[3] / 1e9, label=f"{name}, L = {m2.lmin * 1e6:.2f} µm")
        rf = tech.device(name.replace("_lv_", "_lv_rf_").replace("_hv_", "_hv_rf_"))
        ax.plot(g, merit(rf, rf.lmin, g)[3] / 1e9, "--", color=line.get_color(), linewidth=0.9)
    ax.set_xlim(3, 28)
    ax.set_ylim(10, 800)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("fT x gm/ID / gamma (GHz S/A)")
    ax.set_yscale("log")
    ax.legend(loc="lower left")
    rep.figure(fig, "choice", "Figure of merit of eq. (4.4), with the device's own gamma, along gm/ID for the two 1.2 V and the two 3.3 V devices at their shortest channels; dashed: their RF variants.")
    rep.text(f"""
        {mos.name} at its shortest channel is the device: it has the highest figure of merit, so for one noise
        and one gain-bandwidth product it needs the least current. The p-channel LV device has a larger gamma
        ({pmos_row['gamma']:.2f} against {d['gamma']:.2f}) and a lower fT ({pmos_row['fT'] / 1e9:.0f} against {d['fT'] / 1e9:.0f} GHz), so it needs
        {d['fom_gamma'] / pmos_row['fom_gamma']:.1f} times the current; the 3.3 V devices are slow, with at most
        {max(h['fom_gamma'] for h in hv) / 1e9:.0f} GHz S/A against {d['fom_gamma'] / 1e9:.0f}. A longer channel lowers the figure of merit, as in the
        book's Figure 4.4. The RF variant of the same transistor has {100 * (rf_twin['fom_gamma'] / d['fom_gamma'] - 1):.0f} % more, from its lower extrinsic
        capacitance; it would be the choice for a stage that runs near fT/10, which the example does not ask for.
    """)

    # ---- design
    rep.heading("Design")
    rep.table(
        ["gm/ID (S/A)", "gamma", "gm (mS)", "ID (mA)", "JD (µA/µm)", "W (µm)", "Fingers", "VGS (V)", "fT (GHz)", "Cgg (fF)"],
        [[d["g"], d["gamma"], d["gm"] * 1e3, d["ID"] * 1e3, d["JD"], d["W"] * 1e6, d["ng"], d["VGS"], d["fT"] / 1e9, d["Cgg"] * 1e15]],
        caption=f"{mos.name}, L = {eng(d['L'], 'm')}, VDS = {d['vds']:g} V: gm = 4kT gamma / vn^2 with vn = {VN * 1e9:g} nV/rtHz, ID = gm / (gm/ID), W = ID / JD.",
    )
    rep.text(f"""
        The optimum is at gm/ID = {d['g']:.1f} S/A; the book reads 7 S/A off its plot, and the curve is flat: 7 S/A is within
        {100 * (1 - merit(mos, d['L'], np.array([7.0]))[3][0] / d['fom_gamma']):.1f} % of the maximum here. gamma = {d['gamma']:.3f} (the book's 0.8) gives
        gm = {d['gm'] * 1e3:.1f} mS (the book's 13.2 mS) and ID = {eng(d['ID'], 'A')} (the book's 1.9 mA).
    """)

    # ---- ngspice
    rep.heading("ngspice check")
    sim, CL = simulate(mos, d)
    spectrum = sim.raw("ex4_01_noise.raw")
    f = spectrum["frequency"].real
    s_in = spectrum["inoise_spectrum"].real ** 2
    kT4 = 4 * KB * mos.TEMP
    gm_sim, id_sim = sim["m1_gm"], sim["m1_id"]
    gam_sim = sim["m1_sth"] / (kT4 * gm_sim)
    # noise density of every source of the model, referred to the input at 1 GHz: its output noise
    # (a noise analysis over 1.00 to 1.01 GHz) divided by the gain at that frequency
    prefix = f"onoise_total_{mos.probe('M1')}"
    band = 1.01e9 - 1e9
    share = {key: (sim[f"{prefix}_{key}"] / sim["gain1g"]) ** 2 / band for key in ("idid", "igig", "rgate", "flicker", "igd", "igs", "ibd")}
    total_1g = sim["inoise_total"] ** 2 / band
    thermal = share["idid"] + share["igig"]
    fmax_fit = 3e9
    sw, sf, fco_sim, _ = fit_white_and_flicker(f, s_in, fmax_fit)
    fco_table = d["sfl"] / d["sth"]
    # what the tables and the PDK's parameters say about the noise of the sized stage (nothing of it taken from the simulated spectrum): the channel's STH/gm² (the specification),
    # the thermal noise of the model's gate resistance (RINT/(W L) of the card, `parasitic_noise`) and the flicker noise SFL/(gm² f)
    gmb_gm = float(mos.lookup("GMB_GM", GM_ID=d["g"], L=d["L"]))
    r_gate = gate_resistance(mos, d["W"], d["L"], d["ng"])
    rint = psp_value(mos, "rint", d["W"], d["L"], d["ng"])
    s_par = parasitic_noise(mos, d["W"], d["L"], d["ng"], gmb_gm)
    sth_in, sfl_in = d["sth"] / d["gm"] ** 2, d["sfl"] / d["gm"] ** 2
    pred_1g = sth_in + s_par + sfl_in / 1e9
    fco_pred = sfl_in / (sth_in + s_par)
    rep.compare([
        ("VGS (V)", d["VGS"], sim["m1_vgs"]),
        ("VDS (V)", d["vds"], sim["m1_vds"]),
        ("ID (mA)", d["ID"] * 1e3, id_sim * 1e3),
        ("gm (mS)", d["gm"] * 1e3, gm_sim * 1e3),
        ("gm/ID (S/A)", d["g"], gm_sim / id_sim),
        ("gamma = STH / (4kT gm)", d["gamma"], gam_sim),
        ("STH, drain-current thermal noise (A²/Hz)", d["sth"], sim["m1_sth"]),
        ("SFL, flicker noise at 1 Hz (A²/Hz)", d["sfl"], sim["m1_sfl"]),
        ("fT = gm / (2 pi Cgg) (GHz)", d["fT"] / 1e9, gm_sim / (2 * np.pi * sim["m1_cgg"]) / 1e9),
        ("vn at 1 GHz, channel thermal noise: idid + igig (nV/rtHz)", np.sqrt(sth_in) * 1e9, np.sqrt(thermal) * 1e9),
        ("vn at 1 GHz, thermal noise of the gate resistance (nV/rtHz)", np.sqrt(s_par) * 1e9, np.sqrt(share["rgate"]) * 1e9),
        ("vn at 1 GHz, flicker noise (nV/rtHz)", np.sqrt(sfl_in / 1e9) * 1e9, np.sqrt(share["flicker"]) * 1e9),
        ("vn at 1 GHz, all noise sources (nV/rtHz)", np.sqrt(pred_1g) * 1e9, np.sqrt(total_1g) * 1e9),
        ("flicker corner fco = SFL / (STH + gm² 4kT Rg) (MHz)", fco_pred / 1e6, fco_sim / 1e6),
    ], caption=f"W = {d['W'] * 1e6:.2f} µm in {d['ng']} fingers, L = {eng(d['L'], 'm')}, ID = {eng(d['ID'], 'A')}, CL = {eng(CL, 'F')} (FO = {FO:g}). "
               "The gate resistance is the PDK's RINT/(W L) (parameter of the model card; the bulk of this device has no resistance); the corner of the last row is fitted to the ngspice spectrum (S = Sw + Sf/f).")
    rep.book_formula([
        ("vn at 1 GHz, all noise sources: the specification (nV/rtHz)", VN * 1e9, np.sqrt(total_1g) * 1e9),
        ("flicker corner fco = SFL / STH (MHz)", fco_table / 1e6, fco_sim / 1e6),
    ], caption="The specification (the channel's thermal noise alone) and the book's corner, eq. (4.16), against ngspice's total noise at 1 GHz and the corner fitted to its spectrum.")
    names = {"idid": "idid: channel thermal noise", "igig": "igig: the part of it that the model correlates with the gate",
             "rgate": "rgate: thermal noise of the gate resistance", "flicker": "flicker noise",
             "igd": "igd: gate-drain tunnelling", "igs": "igs: gate-source tunnelling", "ibd": "ibd: drain-bulk junction"}
    other = total_1g - sum(share.values())
    rep.table(["Noise source of the PSP model", "At 1 GHz (nV/rtHz)", "Share of the total power (%)"],
              [[names[k], np.sqrt(v) * 1e9, 100 * v / total_1g] for k, v in share.items()]
              + [["cross terms between the sources", float("nan"), 100 * other / total_1g],
                 ["total", np.sqrt(total_1g) * 1e9, 100.0]],
              caption="Input-referred noise of every source of the transistor in ngspice at 1 GHz: each source's output noise in a noise analysis "
                      "between 1.00 and 1.01 GHz divided by the gain at 1 GHz.")
    fig, ax = figure()
    ax.loglog(f, np.sqrt(s_in) * 1e9, label="ngspice, total")
    ax.loglog(f, np.sqrt(d["sth"] + d["sfl"] / f) / gm_sim * 1e9, "--", label="tables: (STH + SFL/f)^0.5 / gm")
    ax.axhline(np.sqrt(d["sth"]) / gm_sim * 1e9, color="gray", linewidth=0.8, linestyle=":", label="tables: thermal noise")
    ax.axvline(fco_table, color="gray", linewidth=0.8, linestyle="-.", label=f"fco = {eng(fco_table, 'Hz', 3)}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Input-referred noise (nV/rtHz)")
    ax.set_ylim(0.5, 1e3)
    ax.legend(loc="upper right")
    rep.figure(fig, "spectrum", "Input-referred noise spectrum of the sized stage: ngspice noise analysis against the lookup tables (the book's Figure 4.7).")
    excess = np.sqrt(total_1g / (d["sth"] / gm_sim**2)) - 1
    model = np.sqrt(d["sth"] + d["sfl"] / f) / gm_sim
    low = f <= 1e6
    rep.text(f"""
        The operating point lands on the lookup values, and the table's noise densities are the PSP model's
        own outputs `sid` and `sfl`: below 1 MHz the ngspice spectrum follows (STH + SFL/f)^0.5 / gm within
        {100 * np.max(np.abs(np.sqrt(s_in[low]) / model[low] - 1)):.2f} %. At 1 GHz the model splits the channel's thermal noise between two sources, idid and igig,
        which add up to {np.sqrt(thermal) * 1e9:.3f} nV/rtHz, the specification. The total is {100 * excess:.1f} % above it, from two
        contributions that the specification leaves out: the thermal noise of the model's gate resistance, {np.sqrt(share['rgate']) * 1e9:.2f} nV/rtHz
        (a resistor of {r_gate:.1f} Ω in series with the gate: the PDK's RINT of {rint * 1e12:.1f} Ω µm² over the gate area W L, the {d['ng']} fingers in parallel; predicted {np.sqrt(s_par) * 1e9:.2f} nV/rtHz),
        and the flicker noise still present at 1 GHz, {np.sqrt(share['flicker']) * 1e9:.2f} nV/rtHz (the tables' SFL/(gm² f): {np.sqrt(sfl_in / 1e9) * 1e9:.2f} nV/rtHz). Added to the channel's noise they give a total
        {100 * (np.sqrt(pred_1g / sth_in) - 1):.1f} % above the specification, {100 * abs(np.sqrt(pred_1g / total_1g) - 1):.1f} % from ngspice's total. The gate resistance also lowers the corner: the fitted corner is {100 * (fco_sim / fco_table - 1):+.1f} %
        from the table's SFL/STH, because the white noise in ngspice is {100 * (sw * gm_sim**2 / d['sth'] - 1):.1f} % above the channel's, and {100 * (fco_sim / fco_pred - 1):+.2f} % from SFL/(STH + gm² 4kT Rg), the corner of the channel with the gate resistance's noise added.
    """)

    rep.heading("Differences from the book")
    pch = tech.device("sg13_lv_pmos")
    gamma_range = {m.name: (min(float(np.nanmin(gamma(m, GM_ID=reachable(m, L), L=L))) for L in book_lengths(m)),
                            max(float(np.nanmax(gamma(m, GM_ID=reachable(m, L), L=L))) for L in book_lengths(m))) for m in (mos, pch)}
    rep.text(f"""
        The IHP device reaches its optimum at gm/ID = {d['g']:.1f} S/A against 7 S/A, with fT x gm/ID of {d['fom'] / 1e9:.0f} GHz S/A at
        L = {d['L'] * 1e6:.2f} µm, its shortest channel (the book's Figure 4.4 reads about 630 GHz S/A at 60 nm): fT is {d['fT'] / 1e9:.0f} GHz at the optimum.
        gamma = {d['gamma']:.2f} equals the book's 0.8, and the current density, {d['JD']:.1f} µA/µm against 84.4 µA/µm, makes the
        transistor {d['W'] * 1e6:.0f} µm wide instead of 22.4 µm. The p-channel 1.2 V device of this process has a much larger gamma ({gamma_range[pch.name][0]:.1f} to {gamma_range[pch.name][1]:.1f} over the plotted
        range, Figure {rep.example}-1b, against {gamma_range[mos.name][0]:.1f} to {gamma_range[mos.name][1]:.1f} for the n-channel one), which makes it a poor input device at this noise level; the p-channel gamma in the book's
        Figure 4.2 is close to its n-channel one. The 1 nV/rtHz is the channel's noise; the simulated total is {100 * excess:.1f} % higher because the PSP model also has the gate
        resistance's thermal noise and a flicker contribution at 1 GHz.
    """)

    for key, unit in (("g", "S/A"), ("gamma", ""), ("gm", "S"), ("ID", "A"), ("W", "m"), ("L", "m"), ("VGS", "V"), ("fT", "Hz"), ("fom", "Hz S/A")):
        rep.value(key, d[key], unit)
    rep.value("device", mos.name)
    rep.value("vn_ngspice_1GHz", float(np.sqrt(total_1g)), "V/rtHz")
    rep.value("fco_table", fco_table, "Hz")
    rep.summary(
        f"Low-noise intrinsic gain stage, {VN * 1e9:g} nV/rtHz at the optimum of fT x gm/ID",
        f"W = {d['W'] * 1e6:.1f} µm in {d['ng']} fingers, L = {d['L'] * 1e6:.2f} µm, gm/ID = {d['g']:.1f} S/A, ID = {eng(d['ID'], 'A')}, "
        f"gm = {eng(gm_sim, 'S')}; {np.sqrt(thermal) * 1e9:.2f} nV/rtHz channel noise, {np.sqrt(total_1g) * 1e9:.2f} nV/rtHz in total in ngspice",
        devices=mos.name,
    )
    rep.save()


if __name__ == "__main__":
    main()
