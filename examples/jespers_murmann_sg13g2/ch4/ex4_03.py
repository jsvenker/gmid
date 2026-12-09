"""Example 4.3: estimation of the flicker noise corner frequency (book p. 188-189).

Book: with the flicker noise of the drain current at 1 Hz in the lookup tables (SFL, eq. 4.15) and
its thermal noise (STH), the corner is fco = SFL/STH (eq. 4.16) and follows from the tables as
lookup(nch, 'SFL_STH', ...). Plot it versus gm/ID for an n-channel device with L = 60, 100, 200
and 400 nm (the book prints 40 nm; its code uses 0.4 um), Figure 4.11: it falls with gm/ID and with L;
for the shortest channel in strong inversion it approaches 50 MHz.
"""

import numpy as np

from _ch4 import fit_white_and_flicker, igs_lines, run_parallel, snap_length
from bookkit import Report, figure, spice, tech

G = np.arange(3.0, 29.0, 0.1)
WIDTH = 20e-6  # width of the simulated devices
FT_TARGETS = (1e9, 3e9, 10e9)  # the speeds at which the devices are compared
G_COMPARE = 10.0  # moderate inversion
SPICE_G = (8.0, 15.0)


def reachable(mos, L):
    return G[G <= 0.97 * np.nanmax(mos.lookup("GM_ID", L=L))]


ALPHA = {}  # flicker exponent of each device, measured in ngspice (1 where the model has an exact 1/f)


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


def simulate(mos, L, g, tag):
    """The IGS biased at gm/ID = g with a noise analysis from 1 Hz to 10 GHz."""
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
    return dict(sim=sim, f=f, s=s, sw=sw, sf=sf, fco=corner, alpha=alpha, g=sim["m1_gm"] / sim["m1_id"], fT=fT,
                sf_ratio=sf / (sim["m1_sfl"] / sim["m1_gm"] ** 2),
                fco_op=sim["m1_sfl"] / sim["m1_sth"], white_excess=sw * sim["m1_gm"] ** 2 / sim["m1_sth"] - 1)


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

    # ---- ngspice runs first: they give the flicker exponent of each device
    cases = [(name, L, g) for name, mos in devices.items() for L in lengths_of(mos)[::2] for g in SPICE_G]
    runs = run_parallel(lambda case: simulate(devices[case[0]], case[1], case[2], f"{case[0][5:]}_{case[1] * 1e6:g}_{case[2]:g}"), cases, workers=2)
    results = dict(zip(cases, runs))
    for name in devices:
        alphas = [r["alpha"] for (n2, _, _), r in results.items() if n2 == name]
        ALPHA[name] = float(np.mean(alphas))
        if abs(ALPHA[name] - 1) < 0.01:  # an exact 1/f within the fit's accuracy
            ALPHA[name] = 1.0
    alpha_spread = {name: float(np.ptp([r["alpha"] for (n2, _, _), r in results.items() if n2 == name])) for name in devices}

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
        ax.set_title(name + (f" (flicker exponent {ALPHA[name]:.2f}; dashed: SFL/STH)" if ALPHA[name] != 1.0 else ""), fontsize=9)
        ax.set_xlim(3, 30)
        ax.set_ylim(1e3, 3e8)
        ax.legend(loc="lower left", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("gm/ID (S/A)")
    for ax in axes[:, 0]:
        ax.set_ylabel("fco (Hz)")
    rep.figure(fig, "fco_all", "Flicker noise corner of the four devices at the book's lengths scaled to each one's shortest channel (lines: tables, circles: the corner fitted to an ngspice noise analysis).")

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
    rows_cmp, spice_rows = [], []
    for (name, L, g), r in results.items():
        mos = devices[name]
        table_fco = float(fco(mos, L, r["g"]))
        book_fco = float(fco(mos, L, r["g"], book=True))
        r["table_fco"] = table_fco
        r["predicted"] = table_fco * (1 + r["white_excess"]) ** (-1.0 / r["alpha"])
        rows_cmp.append((f"{name[5:]}, L = {L * 1e6:.2f} µm, gm/ID = {g:g}: fco (MHz)", table_fco / 1e6, r["fco"] / 1e6))
        spice_rows.append([name, L * 1e6, g, r["g"], book_fco / 1e6, table_fco / 1e6, r["fco"] / 1e6, r["alpha"], r["sf_ratio"],
                           100 * (r["fco"] / table_fco - 1), 100 * r["white_excess"]])
    rep.compare(rows_cmp, caption=f"Corner frequency from the tables (SFL/STH, with the flicker exponent below for the one device whose model is not an exact 1/f, at the simulated gm/ID) "
                                  f"and from the ngspice noise analysis of the IGS (W = {WIDTH * 1e6:g} µm, VDS = half the supply): the input-referred spectrum from 1 Hz to 10 GHz "
                                  "fitted with S = Sw + Sf/f^alpha up to fT/20; fco = (Sf/Sw)^(1/alpha).")
    rep.table(["Device", "L (µm)", "gm/ID design (S/A)", "gm/ID ngspice (S/A)", "SFL/STH (MHz)", "fco with the exponent (MHz)", "fco, fitted spectrum (MHz)", "Fitted exponent alpha",
               "Fitted Sf / table SFL", "Difference (%)", "White noise above STH/gm² (%)"],
              spice_rows, digits=3, caption="Each ngspice run: the book's SFL/STH, the corner with the device's flicker exponent, and the fit of the spectrum; the fitted flicker coefficient "
                                           "Sf over the table's SFL/gm² (the tables' SFL is the model's own value at 1 Hz); the white input-referred noise of the spectrum above the channel's thermal noise.")
    residual = np.array([abs(r["fco"] / r["predicted"] - 1) for r in results.values()])
    diffs = np.array([row[9] for row in spice_rows])
    excess = np.array([row[10] for row in spice_rows])
    sf_agree = np.array([abs(row[8] - 1) for row in spice_rows])
    {name: (ALPHA[name], alpha_spread[name]) for name in devices}
    others = [n for n in devices if ALPHA[n] == 1.0]
    odd = [n for n in devices if ALPHA[n] != 1.0]
    rep.text(f"""
        The 1/f part of every simulated spectrum has the table's SFL ({100 * sf_agree.max():.2f} % at worst) and, for {', '.join(others)}, an exact 1/f exponent, so
        the corner is SFL/STH as the book has it. The corner fitted to the spectrum is {np.max(np.abs(diffs)):.0f} % from the table's at worst because the white input-referred
        noise of the model is {excess.min():.1f} to {excess.max():.1f} % above the channel's thermal noise STH/gm²: the thermal noise of the model's gate resistance (Example 4.1),
        which STH does not contain, and it is largest for the 3.3 V n-channel device. Correcting the table's corner for that white
        excess, fco (1 + excess)^(-1/alpha), reproduces the fitted corner within {100 * residual.max():.1f} %.
        {'The flicker noise of ' + ', '.join(odd) + ' follows 1/f^' + format(ALPHA[odd[0]], '.2f') + ' in the model (fitted ' + format(ALPHA[odd[0]] - alpha_spread[odd[0]] / 2, '.3f') + ' to ' + format(ALPHA[odd[0]] + alpha_spread[odd[0]] / 2, '.3f') + ' in all runs), not 1/f: its SFL at 1 Hz is right, but SFL/STH overstates its corner by ' + format(float(np.mean([r["table_fco"] and fco(devices[odd[0]], k[1], r["g"], book=True) / r["table_fco"] for k, r in results.items() if k[0] == odd[0]])), '.0f') + ' times, and the figures use the corner of the exponent, (SFL/STH)^(1/alpha), with alpha from the simulations.' if odd else ''}
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The IHP n-channel device has {fco(nch, nch.lmin, 5.0) / 1e6:.0f} MHz at 0.13 µm and gm/ID = 5 S/A (the book: about 50 MHz at 60 nm) and falls with gm/ID and L as the book shows; its curves
        end at {np.nanmax(nch.lookup('GM_ID', L=0.13e-6)):.0f} S/A, the maximum of gm/ID, where the corner is cut off. The p-channel device of this process has the higher corner at its shortest length ({fco(devices['sg13_lv_pmos'], 0.13e-6, 5.0) / 1e6:.0f} MHz
        at 5 S/A) and the lower one at longer lengths, a difference the book's pair does not show. The book assumes an exact 1/f roll-off (eq. 4.16); the model of the 3.3 V p-channel device has a flicker exponent of
        {ALPHA['sg13_hv_pmos']:.2f}, so for it the corner needs the exponent (dashed lines in Figure {rep.example}-2 are SFL/STH). The book's caption has 40 nm for the fourth length; its code uses 0.4 µm.
    """)

    rep.value("fco_lv_nmos_Lmin_5SA", float(fco(nch, nch.lmin, 5.0)), "Hz")
    rep.value("fco_lv_nmos_Lmin_10SA", float(fco(nch, nch.lmin, 10.0)), "Hz")
    rep.value("device", chosen)
    rep.value("max_fit_difference_percent", float(np.max(np.abs(diffs))))
    rep.value("flicker_exponent_hv_pmos", ALPHA["sg13_hv_pmos"])
    rep.summary(
        "Flicker noise corner versus gm/ID and L, four devices",
        f"{chosen}: fco = {fco(nch, nch.lmin, 5.0) / 1e6:.0f} MHz at L = 0.13 µm and 5 S/A, {fco(nch, nch.lmin, 15.0) / 1e6:.1f} MHz at 15 S/A; lowest corner at equal fT; "
        f"ngspice corner within {np.max(np.abs(diffs)):.0f} % of the tables (white-noise excess of the model's gate resistance)",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
