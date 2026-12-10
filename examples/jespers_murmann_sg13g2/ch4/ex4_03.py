"""Example 4.3: estimation of the flicker noise corner frequency (book p. 188-189).

Book: with the flicker noise of the drain current at 1 Hz in the lookup tables (SFL, eq. 4.15) and
its thermal noise (STH), the corner is fco = SFL/STH (eq. 4.16) and follows from the tables as
lookup(nch, 'SFL_STH', ...). Plot it versus gm/ID for an n-channel device with L = 60, 100, 200
and 400 nm (the book prints 40 nm; its code uses 0.4 um), Figure 4.11: it falls with gm/ID and with L;
for the shortest channel in strong inversion it approaches 50 MHz.
"""

import numpy as np

from _ch4 import (bulk_resistance, fit_white_and_flicker, flicker_exponent, gate_resistance, igs_lines, parasitic_noise, psp_value, run_parallel,
                   snap_length)
from bookkit import Report, figure, spice, tech

G = np.arange(3.0, 29.0, 0.1)
WIDTH = 20e-6  # width of the simulated devices
FT_TARGETS = (1e9, 3e9, 10e9)  # the speeds at which the devices are compared
G_COMPARE = 10.0  # moderate inversion
SPICE_G = (8.0, 15.0)


def reachable(mos, L):
    return G[G <= 0.97 * np.nanmax(mos.lookup("GM_ID", L=L))]


ALPHA = {}  # flicker exponent of each device: the EFO of its model card in the PDK (1 where the model has an exact 1/f)


def fco(mos, L, g, book=False):
    """The flicker corner: SFL/STH (the book's eq. 4.16, exact 1/f) or, as the model's own exponent
    alpha is not 1 for one device, the frequency where SFL/f^alpha equals STH."""
    ratio = mos.lookup("SFL_STH", GM_ID=g, L=L)
    return ratio if book else ratio ** (1.0 / ALPHA.get(mos.name, 1.0))


def lengths_of(mos):
    """The book's four lengths scaled to the device: Lmin and 1.5, 3 and 6 times it (nearest table lengths)."""
    return [snap_length(mos, f * mos.lmin) for f in (1.0, 1.5, 3.0, 6.0)]


def fco_at_ft(mos, g, target):
    """The L at which fT = target and the corner there, along the table's lengths at this gm/ID;
    NaN where the device is not that fast."""
    fT = mos.lookup("GM_CGG", GM_ID=g, L=mos.L) / (2 * np.pi)
    corner = fco(mos, mos.L, g)
    if not (np.nanmin(fT) <= target <= np.nanmax(fT)):
        return float("nan"), float("nan")
    order = np.argsort(fT)
    L = float(np.exp(np.interp(np.log(target), np.log(fT[order]), np.log(mos.L[order]))))
    return L, float(np.exp(np.interp(np.log(target), np.log(fT[order]), np.log(corner[order]))))


def white_excess(mos, L, g, W=WIDTH):
    """The white noise of the model's parasitic resistances (`parasitic_noise`) relative to the channel's STH/gm² for a device W wide
    at gm/ID = g, from the tables and the PDK's parameters."""
    at = dict(L=L, GM_ID=g)
    scale = W / mos.W
    gm, sth = mos.lookup("GM", **at) * scale, mos.lookup("STH", **at) * scale
    return parasitic_noise(mos, W, L, mos.fingers(W), float(mos.lookup("GMB_GM", **at))) * gm**2 / sth


def simulate(mos, L, g, tag):
    """The IGS biased at gm/ID = g with a noise analysis from 1 Hz to 10 GHz, the white level and the corner fitted to the
    input-referred spectrum, and the prediction of both from the tables and the PDK's parameters: the channel's STH/gm²
    plus the thermal noise of the model's parasitic resistances (`parasitic_noise`), and the flicker noise SFL/gm², at the
    gm/ID that ngspice finds."""
    ID = WIDTH * mos.lookup("ID_W", GM_ID=g, L=L)
    CL = 100e-15
    deck = [
        f"* Example 4.3: {mos.name} L = {L * 1e6:g} um gm/ID = {g:g}", *tech.header(mos),
        *igs_lines(mos, WIDTH, L, ID, CL, vgs=mos.lookup_vgs(GM_ID=g, L=L)),
        ".control", "op", *spice.operating_point("M1", mos, ["id", "gm", "cgg", "sth", "sfl"]),
        "noise v(out) vin dec 20 1 10G", "setplot noise1", f"write ex4_03_{tag}.raw inoise_spectrum",
        ".endc", ".end",
    ]
    sim = spice.run(f"ex4_03_{tag}", deck)
    spectrum = sim.raw(f"ex4_03_{tag}.raw")
    f, s = spectrum["frequency"].real, spectrum["inoise_spectrum"].real ** 2
    fT = sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"])
    sw, sf, corner, alpha = fit_white_and_flicker(f, s, min(fT / 20, 3e9), free_exponent=True)
    g_sim = sim["m1_gm"] / sim["m1_id"]
    at = dict(L=L, GM_ID=g_sim)
    scale = WIDTH / mos.W
    gm_t, sth_t, sfl_t = (mos.lookup(name, **at) * scale for name in ("GM", "STH", "SFL"))
    s_par = parasitic_noise(mos, WIDTH, L, mos.fingers(WIDTH), float(mos.lookup("GMB_GM", **at)))
    return dict(sim=sim, f=f, s=s, sw=sw, sf=sf, fco=corner, alpha=alpha, g=g_sim, fT=fT,
                sf_ratio=sf / (sfl_t / gm_t**2), fco_op=sim["m1_sfl"] / sim["m1_sth"], white_excess=sw * gm_t**2 / sth_t - 1,
                white_excess_pred=s_par * gm_t**2 / sth_t, fco_pred=(sfl_t / gm_t**2 / (sth_t / gm_t**2 + s_par)) ** (1.0 / flicker_exponent(mos)))


def main():
    rep = Report("4.3", "Estimation of the flicker noise corner frequency", pages="184-189")
    rep.text("""
        Book: the flicker noise corner follows from the drain-current flicker noise at 1 Hz stored in the lookup
        tables (SFL) and the thermal noise (STH), fco = SFL/STH (eqs. 4.15 and 4.16), assuming an exact 1/f roll-off.
        Figure 4.11 plots it for an n-channel device against gm/ID for L = 60, 100, 200 and 400 nm: it falls
        with gm/ID and with L, and for the shortest channel in strong inversion it approaches 50 MHz.
    """)

    devices = {name: tech.device(name) for name in tech.STANDARD}
    nch = devices["sg13_lv_nmos"]

    # ---- the flicker exponent is a parameter of the PDK's model cards; ngspice runs follow
    for name, mos in devices.items():
        ALPHA[name] = flicker_exponent(mos)
    cases = [(name, L, g) for name, mos in devices.items() for L in lengths_of(mos)[::2] for g in SPICE_G]
    runs = run_parallel(lambda case: simulate(devices[case[0]], case[1], case[2], f"{case[0][5:]}_{case[1] * 1e6:g}_{case[2]:g}"), cases, workers=2)
    results = dict(zip(cases, runs))
    alpha_fit = {name: [r["alpha"] for (n2, _, _), r in results.items() if n2 == name] for name in devices}

    # ---- the book's Figure 4.11 for the n-channel device, then the other three
    fig, ax = figure()
    for L in lengths_of(nch):
        g = reachable(nch, L)
        ax.semilogy(g, fco(nch, L, g), label=f"L = {L * 1e9:.0f} nm")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("fco (Hz)")
    ax.set_xlim(3, 30)
    ax.set_ylim(1e4, 1e8)
    ax.legend()
    rep.figure(fig, "fco_n", f"Flicker noise corner frequency of {nch.name} versus gm/ID (the book's Figure 4.11), VDS = 0.6 V, VSB = 0 V; the lengths are the book's 60, 100, 200 and 400 nm scaled to this device's shortest channel.")

    fig, axes = figure(2, 2, size=(9.4, 6.6), sharex=True)
    for ax, (name, mos) in zip(axes.ravel(), devices.items()):
        for L in lengths_of(mos):
            g = reachable(mos, L)
            line, = ax.semilogy(g, fco(mos, L, g), label=f"L = {L * 1e6:.2f} µm")
            if ALPHA[name] != 1.0:
                ax.semilogy(g, fco(mos, L, g, book=True), "--", color=line.get_color(), linewidth=0.8)
            for (n2, L2, g2), r in results.items():
                if n2 == name and L2 == L:
                    ax.semilogy(r["g"], r["fco"], "o", color=line.get_color(), markersize=4.5, markerfacecolor="none")
                    ax.semilogy(r["g"], r["fco_pred"], "x", color=line.get_color(), markersize=4)
        ax.set_title(name + (f" (flicker exponent {ALPHA[name]:.2f}; dashed: SFL/STH)" if ALPHA[name] != 1.0 else ""), fontsize=9)
        ax.set_xlim(3, 30)
        ax.set_ylim(1e3, 3e8)
        ax.legend(loc="lower left", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("gm/ID (S/A)")
    for ax in axes[:, 0]:
        ax.set_ylabel("fco (Hz)")
    rep.figure(fig, "fco_all", f"Flicker noise corner of the four devices at the book's lengths scaled to each one's shortest channel (lines: tables; circles: the corner fitted to an ngspice noise analysis of a {WIDTH * 1e6:g} µm wide device; "
                              "crosses: the tables' prediction with the PDK's parasitic resistances for that device).")

    # ---- device choice: the corner at equal speed
    rows = {}
    for name, mos in devices.items():
        row = {"Lmin (µm)": mos.lmin * 1e6, "fT at Lmin (GHz)": mos.lookup("GM_CGG", GM_ID=G_COMPARE, L=mos.lmin) / (2 * np.pi) / 1e9,
               "fco at Lmin (MHz)": fco(mos, mos.lmin, G_COMPARE) / 1e6}
        for target in FT_TARGETS:
            L, corner = fco_at_ft(mos, G_COMPARE, target)
            row[f"fco at fT = {target / 1e9:g} GHz (MHz)"] = corner / 1e6
            row[f"L at fT = {target / 1e9:g} GHz (µm)"] = L * 1e6
        rows[name] = row
    column = {t: f"fco at fT = {t / 1e9:g} GHz (MHz)" for t in FT_TARGETS}
    winners = {}  # per speed: the device with the lowest corner among all that reach it, and among the 1.2 V ones
    for target in FT_TARGETS:
        reach = {n: r[column[target]] for n, r in rows.items() if np.isfinite(r[column[target]])}
        winners[target] = dict(all=min(reach, key=reach.get), lv=min((n for n in reach if "_lv_" in n), key=reach.get), reach=reach)
    chosen = winners[FT_TARGETS[-1]]["lv"]  # the 1.2 V device with the lowest corner at the highest speed that any device reaches
    hv_best = winners[FT_TARGETS[0]]["all"]
    for name, row in rows.items():
        wins = [f"{t / 1e9:g}" for t in FT_TARGETS if winners[t]["all"] == name]
        wins_lv = [f"{t / 1e9:g}" for t in FT_TARGETS if winners[t]["lv"] == name]
        if name == chosen:
            row["verdict"] = f"lowest corner of the 1.2 V devices at {', '.join(wins_lv)} GHz"
            if wins:
                row["verdict"] += f", of all at {', '.join(wins)} GHz"
        elif "_hv_" in name:
            reach = [t for t in FT_TARGETS if np.isfinite(row[column[t]])]
            top = row["fT at Lmin (GHz)"]
            row["verdict"] = (f"3.3 V device, fT at most {top:.1f} GHz; " + (f"the lowest corner of all at {', '.join(wins)} GHz" if wins else "not the lowest at any speed")
                              + " (needs a 3.3 V supply)")
        else:
            row["verdict"] = f"{row[column[FT_TARGETS[-1]]] / rows[chosen][column[FT_TARGETS[-1]]]:.1f}x the corner of {chosen} at {FT_TARGETS[-1] / 1e9:g} GHz"
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"gm/ID = {G_COMPARE:g} S/A, VDS = half the supply. The flicker corner (with the model's flicker exponent) of each device at its shortest channel, and at equal transit frequency: "
                                         "the length at which fT reaches the value (interpolated along the table's lengths) and the corner there; n/a where the device is not that fast.", digits=3)
    n_best, p_best, hv_n, hv_p = rows[chosen], rows["sg13_lv_pmos"], rows["sg13_hv_nmos"], rows["sg13_hv_pmos"]
    ratio_l = {L: fco(devices["sg13_lv_pmos"], L, G_COMPARE) / fco(nch, L, G_COMPARE) for L in (0.13e-6, 0.2e-6, 0.4e-6)}
    slow, mid, fast = FT_TARGETS
    fast_reach = [name for name in devices if np.isfinite(rows[name][column[fast]])]
    lv_every = all(winners[t]["lv"] == chosen for t in FT_TARGETS)
    rep.text(f"""
        Length is a free variable that moves the corner and the speed together, so the devices are compared at equal fT. At the same length the p-channel LV device has {ratio_l[0.13e-6]:.1f} times the
        n-channel corner at 0.13 µm, {ratio_l[0.2e-6]:.1f} times at 0.2 µm and {ratio_l[0.4e-6]:.1f} times at 0.4 µm, but it is also slower; at equal fT it is above the n-channel device
        throughout: {p_best[column[fast]]:.1f} against {n_best[column[fast]]:.1f} MHz at {fast / 1e9:g} GHz and {p_best[column[mid]]:.2f} against {n_best[column[mid]]:.2f} MHz at {mid / 1e9:g} GHz. Among the 1.2 V
        devices {chosen} has the lowest corner {'at every speed' if lv_every else 'at ' + ', '.join(f'{t / 1e9:g}' for t in FT_TARGETS if winners[t]['lv'] == chosen) + ' GHz'}, and of the {len(fast_reach)} devices that reach {fast / 1e9:g} GHz ({', '.join(fast_reach)}) {'it has the lowest corner' if winners[fast]['all'] == chosen else 'the lowest corner is that of ' + winners[fast]['all']}. The 3.3 V devices are slow (fT at their shortest channel: {hv_n['fT at Lmin (GHz)']:.1f} GHz, n-channel,
        and {hv_p['fT at Lmin (GHz)']:.1f} GHz, p-channel) but have a lower corner at equal fT where they reach it: at {mid / 1e9:g} GHz the n-channel one has {hv_n[column[mid]]:.2f} MHz against {n_best[column[mid]]:.2f} MHz,
        and at {slow / 1e9:g} GHz the p-channel one has {hv_p[column[slow]]:.2f} MHz, the lowest of all, against {hv_n[column[slow]]:.2f} MHz (n-channel, 3.3 V) and {n_best[column[slow]]:.2f} MHz ({chosen}): its model's
        flicker noise falls as 1/f^{ALPHA['sg13_hv_pmos']:.2f}, which brings the corner down. Of those, only the 1.2 V device runs on this chapter's supply; a design on 3.3 V would take
        {hv_best} for fT up to {hv_p['fT at Lmin (GHz)']:.1f} GHz and the 3.3 V n-channel device up to {hv_n['fT at Lmin (GHz)']:.1f} GHz.
    """)
    at_compare = {name: white_excess(m, m.lmin, G_COMPARE) for name, m in devices.items()}
    rep.text(f"""
        The corners above are those of the channel and of its flicker noise, which the tables hold. The model's own gate, bulk and well resistances add white noise (see the check below) and lower the corner of a real layout:
        for a device {WIDTH * 1e6:g} µm wide at {G_COMPARE:g} S/A and its shortest channel by {', '.join(f'{100 * (1 - 1 / (1 + at_compare[n]) ** (1 / ALPHA[n])):.1f} % for {n}' for n in devices)}.
        That white noise is added to the device and depends on the layout, so it is no merit of the device and is left out of the comparison.
    """)
    fig, ax = figure(1, 2, size=(9.2, 3.8), sharey=True)
    for ax_i, g_i in zip(ax, (10.0, 20.0)):
        for name, mos in devices.items():
            fT = mos.lookup("GM_CGG", GM_ID=g_i, L=mos.L) / (2 * np.pi)
            ax_i.loglog(fT / 1e9, fco(mos, mos.L, g_i) / 1e6, label=name)
        ax_i.set_xlabel("fT (GHz)")
        ax_i.set_title(f"gm/ID = {g_i:g} S/A", fontsize=9)
        ax_i.set_xlim(1e-3, 100)
        ax_i.set_ylim(1e-4, 100)
        ax_i.legend(loc="upper left", fontsize=8)
    ax[0].set_ylabel("fco (MHz)")
    rep.figure(fig, "fco_ft", "Flicker corner against transit frequency along each device's lengths: at a given fT the lower curve has the lower corner.")

    # ---- table of the book's lengths
    rep.heading("Design")
    table = []
    for L in lengths_of(nch):
        table.append([L * 1e6] + [fco(nch, L, g) / 1e6 for g in (5.0, 10.0, 15.0, 20.0, 25.0)])
    rep.table(["L (µm)", "fco at 5 S/A (MHz)", "10 S/A", "15 S/A", "20 S/A", "25 S/A"], table, digits=3,
              caption=f"{nch.name}: the corner at the book's lengths and a few inversion levels, VDS = 0.6 V.")
    corner_min = fco(nch, nch.lmin, 5.0)
    rep.text(f"""
        As in the book, the corner falls with gm/ID and with L; for the shortest channel in strong inversion (gm/ID = 5 S/A) it reaches {corner_min / 1e6:.0f} MHz
        (the book's 65 nm device: about 50 MHz). From gm/ID = 5 to 25 S/A it falls by a factor {fco(nch, nch.lmin, 5.0) / fco(nch, nch.lmin, 25.0):.0f} at L = {nch.lmin * 1e6:.2f} µm,
        and from L = {lengths_of(nch)[0] * 1e6:.2f} to {lengths_of(nch)[3] * 1e6:.2f} µm by {fco(nch, lengths_of(nch)[0], 10.0) / fco(nch, lengths_of(nch)[3], 10.0):.0f} at gm/ID = 10 S/A.
    """)

    # ---- ngspice
    rep.heading("ngspice check")
    rows_cmp, spice_rows, formula_rows, resistor_rows = [], [], [], []
    for (name, L, g), r in results.items():
        mos = devices[name]
        book_fco = float(fco(mos, L, r["g"], book=True))
        table_fco = float(fco(mos, L, r["g"]))
        r["table_fco"] = table_fco
        label = f"{name[5:]}, L = {L * 1e6:.2f} µm, gm/ID = {g:g}"
        rows_cmp.append((f"{label}: fco (MHz)", r["fco_pred"] / 1e6, r["fco"] / 1e6))
        formula_rows.append((f"{label}: fco = SFL/STH (MHz)", book_fco / 1e6, r["fco"] / 1e6))
        spice_rows.append([name, L * 1e6, g, r["g"], book_fco / 1e6, table_fco / 1e6, r["fco_pred"] / 1e6, r["fco"] / 1e6, r["alpha"], ALPHA[name], r["sf_ratio"],
                           100 * r["white_excess_pred"], 100 * r["white_excess"], 100 * (r["fco"] / r["fco_pred"] - 1)])
    for name, mos in devices.items():
        for L in lengths_of(mos)[::2]:
            ng = mos.fingers(WIDTH)
            rbulk, rwell = bulk_resistance(mos, WIDTH, L, ng)
            ratios = [float(mos.lookup("GMB_GM", GM_ID=g, L=L)) for g in SPICE_G]
            resistor_rows.append([name, L * 1e6, ng, psp_value(mos, "rint", WIDTH, L, ng) * 1e12, psp_value(mos, "rshg", WIDTH, L, ng), psp_value(mos, "rgo", WIDTH, L, ng),
                                  gate_resistance(mos, WIDTH, L, ng), rbulk, rwell, *ratios])
    rep.compare(rows_cmp, caption=f"Corner frequency from the tables with the PDK's parasitic resistances (the tables' SFL and STH at the simulated gm/ID, the white noise of the model's gate, bulk and well resistances from the PDK's parameters, "
                                  f"and the flicker exponent of the model card) and from the ngspice noise analysis of the IGS (W = {WIDTH * 1e6:g} µm, VDS = half the supply): the input-referred spectrum from 1 Hz to 10 GHz "
                                  "fitted with S = Sw + Sf/f^alpha up to fT/20; fco = (Sf/Sw)^(1/alpha).")
    rep.book_formula(formula_rows, caption="The book's closed form, fco = SFL/STH (eq. 4.16, an exact 1/f roll-off and the channel's noise alone), at the simulated gm/ID, against the same fitted corners.")
    rep.table(["Device", "L (µm)", "gm/ID design (S/A)", "gm/ID ngspice (S/A)", "SFL/STH (MHz)", "fco with the exponent (MHz)", "fco with the exponent and the parasitic resistances (MHz)", "fco, fitted spectrum (MHz)",
               "Fitted exponent alpha", "Exponent of the model card", "Fitted Sf / table SFL", "White noise above STH/gm², predicted (%)", "White noise above STH/gm², fitted (%)", "Difference of the corner from the prediction (%)"],
              spice_rows, digits=3, caption="Each ngspice run: the book's SFL/STH, the corner with the model's flicker exponent, the corner with the parasitic resistances as well (the prediction), and the fit of the spectrum; the fitted flicker coefficient "
                                           "Sf over the table's SFL/gm² (the tables' SFL is the model's own value at 1 Hz); the white input-referred noise of the spectrum above the channel's thermal noise, predicted and fitted.")
    rep.table(["Device", "L (µm)", "Fingers", "RINT (Ω µm²)", "RSHG (Ω/sq)", "RGO (Ω)", "Gate resistance (Ω)", "Bulk resistance (Ω)", "Well resistance (Ω)", *[f"gmb/gm at {g:g} S/A" for g in SPICE_G]], resistor_rows, digits=4,
              caption=f"The model's parasitic resistances for the simulated layout (W = {WIDTH * 1e6:g} µm): the PDK's model-card parameters and the resistances that PSP103 builds from them (gate: RSHG (Wf/(3 NGCON) + XGW)/(NGCON L) + RINT/(Wf L) + NF RGO per finger, divided by the NF fingers; "
                      "bulk and well: RBULKO and RWELLO), and gmb/gm from the tables, which refers the bulk resistances to the input.")
    residual = np.array([row[13] for row in spice_rows])
    book_diffs = np.array([100 * (r["fco"] / float(fco(devices[k[0]], k[1], r["g"], book=True)) - 1) for k, r in results.items()])
    excess = np.array([row[12] for row in spice_rows])
    excess_pred = np.array([row[11] for row in spice_rows])
    sf_agree = np.array([abs(row[10] - 1) for row in spice_rows])
    others = [n for n in devices if ALPHA[n] == 1.0]
    odd = [n for n in devices if ALPHA[n] != 1.0]
    worst_book = max(results.items(), key=lambda item: abs(100 * (item[1]["fco"] / float(fco(devices[item[0][0]], item[0][1], item[1]["g"], book=True)) - 1)))
    rep.text(f"""
        The 1/f part of every simulated spectrum has the table's SFL ({100 * sf_agree.max():.2f} % at worst) and the exponent of the model card: an exact 1/f for {', '.join(others)}{'; for ' + ', '.join(odd) + ' the card sets 1/f^' + format(ALPHA[odd[0]], '.3f') + ' (the fits give ' + (format(min(alpha_fit[odd[0]]), '.3f') if round(min(alpha_fit[odd[0]]), 3) == round(max(alpha_fit[odd[0]]), 3) else format(min(alpha_fit[odd[0]]), '.3f') + ' to ' + format(max(alpha_fit[odd[0]]), '.3f')) + ')' if odd else ''}.
        The white level of the spectrum lies {max(excess.min(), 0.0):.1f} to {excess.max():.1f} % above the channel's thermal noise STH/gm², which the book's SFL/STH leaves out: the thermal noise of the parasitic resistances of the model, which the tables do not hold. Every device has a
        gate resistance, and the 3.3 V devices also have bulk and well resistances, which act on the input through gmb/gm (table above). Their values follow from the PDK's model cards and the layout (W = {WIDTH * 1e6:g} µm in {devices['sg13_lv_nmos'].fingers(WIDTH)} fingers),
        and with the tables' STH, gm, gmb and SFL they predict the white excess within {np.max(np.abs(excess - excess_pred)):.2f} percentage points of the fitted one and the corner within {np.max(np.abs(residual)):.2f} %; no fitted level of the simulated spectrum enters the prediction.
        The book's SFL/STH is {book_diffs.min():+.1f} to {book_diffs.max():+.1f} % from the fitted corners; its largest miss, {worst_book[0][0][5:]} at {worst_book[0][1] * 1e6:.2f} µm and {worst_book[0][2]:g} S/A, is {100 * (worst_book[1]['fco'] / float(fco(devices[worst_book[0][0]], worst_book[0][1], worst_book[1]['g'], book=True)) - 1):+.0f} %.
        {'For ' + ', '.join(odd) + ' that is mostly the exponent: its SFL/STH overstates the corner by ' + format(float(np.mean([float(fco(devices[odd[0]], k[1], r["g"], book=True)) / r["fco"] for k, r in results.items() if k[0] == odd[0]])), '.0f') + ' times, and the figures use the corner of the exponent, (SFL/STH)^(1/alpha).' if odd else ''}
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The IHP n-channel device has {fco(nch, nch.lmin, 5.0) / 1e6:.0f} MHz at 0.13 µm and gm/ID = 5 S/A (the book: about 50 MHz at 60 nm) and falls with gm/ID and L as the book shows; its curves
        end at {np.nanmax(nch.lookup('GM_ID', L=0.13e-6)):.0f} S/A, the maximum of gm/ID, where the corner is cut off. The p-channel device of this process has the higher corner at its shortest length ({fco(devices['sg13_lv_pmos'], 0.13e-6, 5.0) / 1e6:.0f} MHz
        at 5 S/A) and the lower one at longer lengths, a difference the book's pair does not show. The book assumes an exact 1/f roll-off (eq. 4.16); the model card of the 3.3 V p-channel device sets a flicker exponent of
        {ALPHA['sg13_hv_pmos']:.3f}, so for it the corner needs the exponent (dashed lines in Figure {rep.example}-2 are SFL/STH). The book's caption has 40 nm for the fourth length; its code uses 0.4 µm.
    """)

    rep.value("fco_lv_nmos_Lmin_5SA", float(fco(nch, nch.lmin, 5.0)), "Hz")
    rep.value("fco_lv_nmos_Lmin_10SA", float(fco(nch, nch.lmin, 10.0)), "Hz")
    rep.value("device", chosen)
    rep.value("max_fit_difference_percent", float(np.max(np.abs(residual))))
    rep.value("flicker_exponent_hv_pmos", ALPHA["sg13_hv_pmos"])
    rep.summary(
        "Flicker noise corner versus gm/ID and L, four devices",
        f"{chosen}: fco = {fco(nch, nch.lmin, 5.0) / 1e6:.0f} MHz at L = 0.13 µm and 5 S/A, {fco(nch, nch.lmin, 15.0) / 1e6:.1f} MHz at 15 S/A; lowest corner at equal fT; "
        f"ngspice corner within {np.max(np.abs(residual)):.2f} % of the tables' prediction with the model's parasitic resistances (the book's SFL/STH alone: within "
        f"{max(abs(100 * (r['fco'] / float(fco(devices[chosen], k[1], r['g'], book=True)) - 1)) for k, r in results.items() if k[0] == chosen):.1f} % for {chosen}, up to {np.max(np.abs(book_diffs)):.0f} % for {worst_book[0][0]})",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
