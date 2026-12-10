"""Example 6.1: optimization of the basic OTA (Figures 6.5, 6.6, 6.7 and Tables 6.1, 6.2).

Book: plot the feedback factor (6.24) and the K factor (6.25) of a basic OTA for fu = 1 GHz at L = 100 nm,
(i) G = 2 with FO = 0.5, 1, 2, 4 and (ii) G = 1, 2, 4, 8 with FO*G = 2, and tabulate gm/ID, fTi,
beta/beta_max and Cgs/(CS + CFtot) at the minimum-current points. (65 nm, FO = 1: gm/ID = 20.4 S/A,
fTi = 15.6 GHz, beta/beta_max = 0.825, Cgs/(CS + CFtot) = 0.212.)
"""

import numpy as np

import _basic_ota as ota
from bookkit import Report, eng, figure, spice, tech

L_BOOK = 100e-9
GM_ID_BOOK = 20.4          # the book's optimum for FO = 1 (Table 6.1)
FTI_BOOK = 15.6e9
ID_BOOK = 2.36e-3          # the book's Example 6.2
FOS = [0.5, 1.0, 2.0, 4.0]
GS = [1.0, 2.0, 4.0, 8.0]
# the book's Tables 6.1 and 6.2 (65 nm, L = 100 nm): gm/ID (S/A), fTi (GHz), beta/beta_max, Cgs/(CS + CFtot)
BOOK_T61 = {0.5: (22.6, 12.0, 0.857, 0.167), 1.0: (20.4, 15.6, 0.825, 0.212), 2.0: (17.1, 22.3, 0.788, 0.270), 4.0: (12.9, 35.6, 0.755, 0.325)}
BOOK_T62 = {1.0: (20.6, 15.2, 0.830, 0.204), 2.0: (20.4, 15.6, 0.825, 0.211), 4.0: (20.2, 15.9, 0.822, 0.216), 8.0: (20.1, 16.1, 0.819, 0.220)}

LENGTHS = {"sg13_lv_nmos": [0.13e-6, 0.2e-6, 0.3e-6], "sg13_lv_pmos": [0.13e-6, 0.2e-6]}


def candidate_designs(fu):
    """Every device the pair could use at the book's specification (fu, G = 2, FO = 1, 100 uV): its
    minimum-current design, keyed by (device, L)."""
    designs = {}
    for name, lengths in LENGTHS.items():
        for L in lengths:
            designs[(name, L)] = ota.design_at_optimum(tech.device(name), L, fu)
    for name in ("sg13_hv_nmos", "sg13_hv_pmos", "sg13_lv_rf_nmos", "sg13_lv_rf_pmos"):
        mos = tech.device(name)
        designs[(name, mos.lmin)] = ota.design_at_optimum(mos, mos.lmin, fu)
    return designs


def label(name, L):
    return f"{name}, L = {L * 1e6:.2f} µm"


def book_curve_figure(sweeps, labels, k_ref, ylim_k):
    """The two stacked panels of Figures 6.5 and 6.6: beta/beta_max and K normalized to k_ref."""
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6.4))
    for i, (sweep, text) in enumerate(zip(sweeps, labels)):
        style, width = ota.STYLES[i]
        color = ota.COLORS[i]
        best = ota.minimum(sweep)
        ax1.plot(sweep["gm_id"], sweep["beta_rel"], style, linewidth=width, color=color, label=text)
        ax1.plot(best["gm_id"], best["beta_rel"], "o", color=color, markerfacecolor="none", markersize=6)
        ax2.plot(sweep["gm_id"], sweep["K"] / k_ref, style, linewidth=width, color=color, label=text)
        ax2.plot(best["gm_id"], best["K"] / k_ref, "o", color=color, markerfacecolor="none", markersize=6)
    ax1.set_ylabel(r"$\beta/\beta_{max}$")
    ax1.set_ylim(0, 1)
    ax1.legend(loc="lower left")
    ax2.set_ylabel("K (normalized to minimum)")
    ax2.set_ylim(0, ylim_k)
    for ax in (ax1, ax2):
        ax.set_xlabel(r"$g_m/I_D$ (S/A)")
        ax.set_xlim(3, 29)
    return fig


def main():
    rep = Report("6.1", "Optimization of the basic OTA", pages="322-326")
    nch = tech.device("sg13_lv_nmos")
    pch = tech.device("sg13_lv_pmos")
    hvn = tech.device("sg13_hv_nmos")
    L = nch.lmin
    kt = tech.kB * nch.TEMP

    rep.text(f"""
        Book: the feedback factor β (6.24) and the K factor (6.25), which decides the drain current of a basic
        differential OTA at given noise and bandwidth (6.17), are plotted against gm/ID for fu = {eng(ota.FU, 'Hz')} and
        L = {eng(L_BOOK, 'm')}, with (i) G = 2 and FO = 0.5, 1, 2, 4 and (ii) G = 1, 2, 4, 8 with FO·G = 2, and tabulated at their minima.
        In the book's 65 nm process the minimum for G = 2, FO = 1 lies at gm/ID = {BOOK_T61[1.0][0]} S/A with
        fTi = {BOOK_T61[1.0][1]} GHz and β/βmax = {BOOK_T61[1.0][2]}. The equations are the book's as corrected by its errata:
        (6.21) has no ωu/ωTi factor, and the first-order optimum (6.28), (6.29) is Cgs = (CS + CFtot)/2 and β/βmax = 2/3.
    """)

    # ---- device choice ---------------------------------------------------------------------------
    rep.heading("Device choice")
    designs = candidate_designs(ota.FU)
    chosen_key = ("sg13_lv_nmos", L)
    best = designs[chosen_key]
    best_p = designs[("sg13_lv_pmos", L)]
    hv_n = designs[("sg13_hv_nmos", hvn.lmin)]
    hv_p = designs[("sg13_hv_pmos", tech.device("sg13_hv_pmos").lmin)]
    rows = {}
    for (name, length), d in designs.items():
        mos = tech.device(name)
        key = label(name, length)
        if d is None:
            rows[key] = {"gm/ID (S/A)": float("nan"), "verdict": "cannot meet fu"}
            continue
        v_gate = ota.bias_voltages(mos, d)["vb"]
        (ota.VDD - v_gate) if ota.is_n(mos) else v_gate
        ratio = d["ID"] / best["ID"]
        if (name, length) == chosen_key:
            verdict = "least current of the 1.2 V devices"
        elif "_hv_" in name:
            verdict = (f"3.3 V device, ID × {ratio:.1f}: threshold {mos.lookup('VT', GM_ID=d['gm_id'], L=length, **ota.condition(mos)):.2f} V, "
                       f"gate bias {v_gate:.2f} V on a {ota.VDD:g} V supply")
        elif "_rf_" in name:
            verdict = f"ID × {ratio:.2f}: no gain from the RF layout"
        elif length > L:
            verdict = f"ID × {ratio:.2f}: longer channel"
        else:
            verdict = f"ID × {ratio:.2f}"
        rows[key] = {
            "gm/ID (S/A)": d["gm_id"], "fTi (GHz)": d["fTi"] / 1e9, "β/βmax": d["beta_rel"], "γn": d["gamma"],
            "ID (mA)": d["ID"] * 1e3, "W (µm)": d["W"] * 1e6, "VGS (V)": d["VGS"], "gate bias (V)": v_gate,
            "gm/gds": d["gm_gds"], "static error (%)": 100 * d["eps_s_exact"], "verdict": verdict,
        }
    rep.candidates(
        rows, label(*chosen_key),
        caption=(f"Minimum-current design of the basic OTA at the book's specification (fu = {eng(ota.FU, 'Hz')}, G = 2, FO = 1, "
                 f"{eng(ota.VN, 'V')}rms output noise), VDS = {ota.VDS:g} V. The n-channel pair's source sits {ota.VTAIL:g} V above the "
                 f"grounded bulk (the tail current source), the p-channel pair's well is at its source (its tail {ota.VTAIL:g} V below the supply). "
                 f"Gate bias: the DC level of the input nodes."),
    )

    # the book's operating point against what the LV devices offer there; the speed at which this device's optimum
    # sits at the book's inversion level
    fti_at_book = {n: tech.device(n).lookup("GM_CGS", GM_ID=GM_ID_BOOK, L=L, **ota.condition(tech.device(n))) / (2 * np.pi)
                   for n in ("sg13_lv_nmos", "sg13_lv_pmos")}
    ft_at_book = {n: tech.device(n).lookup("GM_CGG", GM_ID=GM_ID_BOOK, L=L, **ota.condition(tech.device(n))) / (2 * np.pi)
                  for n in ("sg13_lv_nmos", "sg13_lv_pmos")}
    wti_n = nch.lookup("GM_CGS", GM_ID=ota.GM_ID_GRID, L=L, **ota.condition(nch))
    fus = np.arange(0.3e9, 1.6e9, 0.01e9)
    opt_gm_id = np.array([ota.minimum(ota.k_sweep(nch, L, fu, wti=wti_n))["gm_id"] for fu in fus])
    fu_same_inversion = float(np.interp(GM_ID_BOOK, opt_gm_id[::-1], fus[::-1]))
    # the effect of the body bias that the tail source's headroom puts on the n-channel pair
    wti_0 = nch.lookup("GM_CGS", GM_ID=ota.GM_ID_GRID, L=L, VDS=ota.VDS, VSB=0.0)
    k_vsb0 = ota.minimum(ota.k_sweep(nch, L, ota.FU, wti=wti_0))["K"]
    vsb_effect = best["K"] / k_vsb0 - 1
    rf_n = designs[("sg13_lv_rf_nmos", L)]["ID"] / best["ID"] - 1
    rf_p = designs[("sg13_lv_rf_pmos", L)]["ID"] / best_p["ID"] - 1
    rep.text(f"""
        **The book's operating point cannot be reached; its specification can, so no specification is scaled.** The book's optimum needs
        fTi = {eng(FTI_BOOK, 'Hz')} at gm/ID = {GM_ID_BOOK} S/A. At that inversion level the LV n-channel device offers fTi = {eng(fti_at_book['sg13_lv_nmos'], 'Hz')}
        (fT = {eng(ft_at_book['sg13_lv_nmos'], 'Hz')}) and the p-channel device {eng(fti_at_book['sg13_lv_pmos'], 'Hz')} (fT = {eng(ft_at_book['sg13_lv_pmos'], 'Hz')}).
        But the loop only needs fTi above (1 + FO·G) fu = {eng(3 * ota.FU, 'Hz')} for a positive β, and the K curves of Figure 6.5 rise smoothly towards that
        limit, so the optimum of the n-channel device at fu = {eng(ota.FU, 'Hz')} simply moves to gm/ID = {best['gm_id']:.1f} S/A, where
        fTi = {eng(best['fTi'], 'Hz')}. With G = 2, FO = 1 and 100 µVrms (Example 6.2) it needs ID = {eng(best['ID'], 'A')}, against the book's {eng(ID_BOOK, 'A')} in 65 nm.
        Only a speed of {eng(fu_same_inversion, 'Hz')} would put this device's optimum at the book's {GM_ID_BOOK} S/A.
    """)
    rep.text(f"""
        The deciding quantity is the drain current at the specified noise and bandwidth, ID = 2 kT γn ωu K / v²od (6.17). The n-channel pair wins on both
        factors: γn = {best['gamma']:.2f} in the tables against {best_p['gamma']:.2f} for the p-channel device, and a higher fTi at the same gm/ID, so the p-channel
        pair needs {eng(best_p['ID'], 'A')}, {best_p['ID'] / best['ID']:.1f} times as much. Longer channels raise the intrinsic gain and lower fTi: at L = 0.3 µm the
        n-channel pair needs {eng(designs[('sg13_lv_nmos', 0.3e-6)]['ID'], 'A')} for a static error of
        {abs(100 * designs[('sg13_lv_nmos', 0.3e-6)]['eps_s_exact']):.0f} % against {abs(100 * best['eps_s_exact']):.0f} % at the shortest channel, which stays (the book fixes
        L by the loop-gain requirement, and this example has none). The RF variants save nothing worth a different layout: the n-channel one needs {100 * rf_n:+.0f} % current, the p-channel one {100 * rf_p:+.0f} % (still
        {designs[('sg13_lv_rf_pmos', L)]['ID'] / best['ID']:.1f} times the n-channel pair's), so the standard layout is kept. The 3.3 V devices do not fit a 1.2 V supply: the n-channel one has a threshold of
        {hvn.lookup('VT', GM_ID=hv_n['gm_id'], L=hvn.lmin, **ota.condition(hvn)):.2f} V and its optimum needs VGS = {hv_n['VGS']:.2f} V, a gate bias of
        {ota.bias_voltages(hvn, hv_n)['vb']:.2f} V on {ota.VDD:g} V, at {eng(hv_n['ID'], 'A')}; the p-channel one would need a gate bias of
        {ota.bias_voltages(tech.device('sg13_hv_pmos'), hv_p)['vb']:.2f} V. The pair is the **LV n-channel device at L = {L * 1e6:.2f} µm**.
    """)

    # ---- figure: the candidates --------------------------------------------------------------------
    fig, (ax1, ax2) = figure(1, 2, size=(9.2, 3.8))
    curves = [(nch, L, "-", "#1f4e79"), (nch, 0.2e-6, "--", "#1f4e79"), (pch, L, "-", "#c55a11"), (pch, 0.2e-6, "--", "#c55a11")]
    fu_axis = np.arange(0.1e9, 3.2001e9, 0.02e9)
    for mos, length, style, color in curves:
        wti = mos.lookup("GM_CGS", GM_ID=ota.GM_ID_GRID, L=length, **ota.condition(mos))
        sweep = ota.k_sweep(mos, length, ota.FU, wti=wti)
        opt = ota.minimum(sweep)
        gamma = float(ota.gamma_n(mos, length, opt["gm_id"]))
        current = 2 * kt * gamma * 2 * np.pi * ota.FU * sweep["K"] / ota.VN ** 2
        name = f"{'n' if ota.is_n(mos) else 'p'}-channel, L = {length * 1e6:.2f} µm"
        ax1.plot(ota.GM_ID_GRID, current * 1e3, style, color=color, label=name)
        ax1.plot(opt["gm_id"], current[opt["i"]] * 1e3, "o", color=color, markerfacecolor="none")
        id_min = []
        for fu in fu_axis:
            m = ota.minimum(ota.k_sweep(mos, length, fu, wti=wti))
            id_min.append(np.nan if m is None else ota.noise_current_factor(mos, length, m["gm_id"], fu, m["K"]))
        ax2.semilogy(fu_axis / 1e9, np.array(id_min) * 1e3, style, color=color, label=name)
    ax1.axvline(GM_ID_BOOK, color="gray", linestyle=":", linewidth=1)
    ax1.text(GM_ID_BOOK - 0.2, 17, "book's optimum", rotation=90, color="gray", ha="right", va="top", fontsize=8)
    ax1.set_xlabel(r"$g_m/I_D$ (S/A)")
    ax1.set_ylabel(f"$I_D$ for {ota.FU / 1e9:g} GHz and {ota.VN * 1e6:g} µV (mA)")
    ax1.set_xlim(3, 28)
    ax1.set_ylim(0, 24)
    ax1.legend(fontsize=7, loc="upper center", ncol=2)
    ax2.axvline(ota.FU / 1e9, color="gray", linestyle=":", linewidth=1)
    ax2.plot([ota.FU / 1e9], [ID_BOOK * 1e3], "k*", markersize=9, label="book, 65 nm, n-channel")
    ax2.set_xlabel("$f_u$ (GHz)")
    ax2.set_ylabel("minimum $I_D$ for 100 µV (mA)")
    ax2.set_xlim(0.1, 3.2)
    ax2.set_ylim(0.2, 1000)
    ax2.legend(fontsize=7, loc="upper left")
    rep.figure(fig, "candidates", "The candidates. (a) Drain current for the specified bandwidth and noise against gm/ID; the circles mark the minima of the K factor, "
                                  "with γn held at its value there. (b) The minimum current against fu; a curve ends where the device can no longer meet fu.")

    # ---- Design: Figure 6.5, Table 6.1 -----------------------------------------------------------------
    rep.heading("Design")
    sweeps_fo = [ota.k_sweep(nch, L, ota.FU, 2.0, fo, wti=wti_n) for fo in FOS]
    minima_fo = [ota.minimum(s) for s in sweeps_fo]
    k_norm = min(m["K"] for m in minima_fo)
    fig = book_curve_figure(sweeps_fo, [f"FO = {fo:g}" for fo in FOS], k_norm, 10)
    rep.figure(fig, "fig6_5", "Cf. the book's Figure 6.5, for the LV n-channel pair with G = 2 and four fan-outs. Top: β/βmax along gm/ID. Bottom: the factor K of (6.25), which "
                              "the drain current is proportional to, divided by its smallest value for FO = 0.5. Circles: the minimum of each K curve.")
    table = []
    for fo, m in zip(FOS, minima_fo):
        bk = BOOK_T61[fo]
        table.append([fo, m["gm_id"], bk[0], m["fTi"] / 1e9, bk[1], m["beta_rel"], bk[2], m["cgs_ratio"], bk[3]])
    rep.table(["FO", "gm/ID (S/A)", "book", "fTi (GHz)", "book", "β/βmax", "book", "Cgs/(CS + CFtot)", "book"], table,
              caption=f"Cf. the book's Table 6.1: the minimum of K for each fan-out at G = 2, LV n-channel, L = {L * 1e6:.2f} µm, fu = {eng(ota.FU, 'Hz')}. "
                      "The 'book' columns repeat the book's 65 nm numbers at L = 100 nm.", digits=3)

    # ---- Figure 6.6, Table 6.2 --------------------------------------------------------------------------
    sweeps_g = [ota.k_sweep(nch, L, ota.FU, g, 2.0 / g, wti=wti_n) for g in GS]
    minima_g = [ota.minimum(s, g) for s, g in zip(sweeps_g, GS)]
    k_norm_g = min(m["K"] for m in minima_g)
    fig = book_curve_figure(sweeps_g, [f"G = {g:g}" for g in GS], k_norm_g, 30)
    rep.figure(fig, "fig6_6", "Cf. the book's Figure 6.6, same quantities as the previous figure for the LV n-channel pair, now for four closed-loop gains with the product FO·G kept at 2; "
                              "K is divided by its smallest value, at G = 1.")
    table = []
    for g, m in zip(GS, minima_g):
        bk = BOOK_T62[g]
        table.append([g, m["gm_id"], bk[0], m["fTi"] / 1e9, bk[1], m["beta_rel"], bk[2], m["cgs_ratio"], bk[3], m["K"] / k_norm_g])
    rep.table(["G", "gm/ID (S/A)", "book", "fTi (GHz)", "book", "β/βmax", "book", "Cgs/(CS + CFtot)", "book", "K at minimum"], table,
              caption="Cf. the book's Table 6.2: the minimum of K for each closed-loop gain with FO·G = 2. The last column is K at the minimum relative to G = 1, the price of gain.",
              digits=3)

    # ---- Figure 6.7 --------------------------------------------------------------------------------------
    fig, ax = figure(1, 1, size=(6.0, 4.4))
    for i, (sweep, fo) in enumerate(zip(sweeps_fo, FOS)):
        style, width = ota.STYLES[i]
        ax.plot(sweep["beta_rel"], sweep["K"] / k_norm, style, linewidth=width, color=ota.COLORS[i], label=f"FO = {fo:g}")
        m = minima_fo[i]
        ax.plot(m["beta_rel"], m["K"] / k_norm, "o", color=ota.COLORS[i], markerfacecolor="none", markersize=6)
    ax.axvline(2 / 3, color="gray", linewidth=2.2, label="2/3: first-order optimum (6.29)")
    ax.axvline(0.75, color="gray", linewidth=1.0, linestyle="--", label="3/4: as the book's figure draws it")
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0, 8)
    ax.set_xlabel(r"$\beta/\beta_{max}$")
    ax.set_ylabel("K (normalized to minimum)")
    ax.legend(loc="upper right", fontsize=7)
    rep.figure(fig, "fig6_7", "Cf. the book's Figure 6.7: the same K curves as in the first figure, now plotted against β/βmax instead of gm/ID. The thick gray line marks the first-order optimum "
                              "2/3 of the corrected (6.29); the dashed line marks 3/4, where the uncorrected equation puts it.")

    table = []
    for fo, m in zip(FOS, minima_fo):
        table.append([fo, 3 * (fo * 2 + 1), m["fTi"] / ota.FU, 2 / 3, m["beta_rel"], 0.5, m["cgs_ratio"]])
    rep.table(["FO", "ωTi/ωu (6.27)", "exact", "β/βmax (6.29)", "exact", "Cgs/(CS + CFtot) (6.28)", "exact"], table,
              caption="The first-order optimum of (6.26) to (6.29), with the book's corrected (6.28) and (6.29), against the minima of the exact K factor (G = 2).", digits=3)
    betas = [m["beta_rel"] for m in minima_fo]
    fti_ratio = [m["fTi"] / ota.FU for m in minima_fo]
    rep.text(f"""
        As in the book, the minima are shallow and move towards strong inversion as FO grows (gm/ID = {minima_fo[0]['gm_id']:.1f} S/A at FO = 0.5 to
        {minima_fo[3]['gm_id']:.1f} S/A at FO = 4), and K at the minimum for FO = 4 is {minima_fo[3]['K'] / k_norm:.1f} times that for FO = 0.5. In case (ii) the
        normalized β curves nearly coincide (the minima lie at {min(m['gm_id'] for m in minima_g):.1f} to {max(m['gm_id'] for m in minima_g):.1f} S/A), and the cost of
        closed-loop gain is large: the minimum current for G = 8 is {minima_g[3]['K'] / k_norm_g:.0f} times that for G = 1 at the same FO·G. The exact minima sit
        at β/βmax = {min(betas):.2f} to {max(betas):.2f} with fTi/fu = {min(fti_ratio):.0f} to {max(fti_ratio):.0f}, against 2/3 and 3(FO·G + 1) = 6 to 27 for
        the first-order theory: the theory assumes gm/ID ∝ 1/ωTi (strong inversion), and the optima lie in moderate inversion.
    """)

    # ---- ngspice check ---------------------------------------------------------------------------------
    rep.heading("ngspice check")
    designs_fo = {fo: ota.design(nch, L, ota.FU, m["gm_id"], m["beta"], 2.0, fo) for fo, m in zip(FOS, minima_fo)}
    lines = ["* Example 6.1: the four minima of Figure 6.5 as sized devices, operating points", *tech.header(nch)]
    for i, d in enumerate(designs_fo.values(), start=1):
        lines += [f"VG{i} g{i} 0 {ota.VTAIL + d['VGS']:.6g}", f"VD{i} d{i} 0 {ota.VTAIL + ota.VDS:.6g}", f"VS{i} s{i} 0 {ota.VTAIL:.6g}",
                  nch.instance(f"M{i}", f"d{i}", f"g{i}", f"s{i}", "0", W=d["W"], L=d["L"])]
    # the tables' reference device (40 um in 20 fingers) at the bias of the FO = 1 design, to show what the finger count does
    d1 = designs_fo[1.0]
    ref_index = len(FOS) + 1
    lines += [f"VG{ref_index} g{ref_index} 0 {ota.VTAIL + d1['VGS']:.6g}", f"VD{ref_index} d{ref_index} 0 {ota.VTAIL + ota.VDS:.6g}",
              f"VS{ref_index} s{ref_index} 0 {ota.VTAIL:.6g}",
              nch.instance(f"M{ref_index}", f"d{ref_index}", f"g{ref_index}", f"s{ref_index}", "0", W=nch.W, L=L, ng=nch.NFING)]
    lines += [".control", "op"]
    for i in range(1, ref_index + 1):
        lines += spice.operating_point(f"M{i}", nch)
    lines += [".endc", ".end"]
    sim = spice.run("ex6_01_op", lines)
    compare = []
    for i, (fo, d) in enumerate(designs_fo.items(), start=1):
        p = f"m{i}_"
        cft = d["CF"] + sim[p + "cgd"]
        beta_sim = cft / (cft + d["CS"] + sim[p + "cgs"])
        compare += [(f"gm/ID, FO = {fo:g} (S/A)", d["gm_id"], sim[p + "gm"] / sim[p + "id"]),
                    (f"fTi, FO = {fo:g} (GHz)", d["fTi"] / 1e9, sim[p + "gm"] / (2 * np.pi * sim[p + "cgs"]) / 1e9),
                    (f"β/βmax with the simulated Cgd and Cgs, FO = {fo:g}", d["beta_rel"], beta_sim * 3)]
    rep.compare(compare, caption=f"The four optima of Table 6.1 as sized devices (W = {eng(min(d['W'] for d in designs_fo.values()), 'm')} to "
                                 f"{eng(max(d['W'] for d in designs_fo.values()), 'm')}, ID for the noise of Example 6.2) in an ngspice operating point at "
                                 f"VGS from the tables, VDS = {ota.VDS:g} V, VSB = {ota.VTAIL:g} V.")
    worst = max(abs(s / e - 1) for _, e, s in compare)
    cgs_ref, cgd_ref = sim[f"m{ref_index}_cgs"] / nch.W, sim[f"m{ref_index}_cgd"] / nch.W
    cgs_big, cgd_big = sim["m2_cgs"] / d1["W"], sim["m2_cgd"] / d1["W"]
    rep.text(f"""
        Figures 6.5 to 6.7 are evaluations of the book's equations on the tables, as in the book. What they rest on, gm/ID, ωTi = gm/Cgs and the β that
        (6.5) gives with the device's Cgd and Cgs, is checked against ngspice on the sized devices; the largest difference is {100 * worst:.1f} %. The 1 to 2 %
        higher fTi in ngspice is Cgs: per micrometre of width the sized devices, with {d1['ng']} to {max(nch.fingers(d['W']) for d in designs_fo.values())} fingers, have less capacitance than the
        {nch.NFING}-finger reference device of the tables (Cgs = {cgs_big * 1e9:.3f} against {cgs_ref * 1e9:.3f} fF/µm and Cgd = {cgd_big * 1e9:.3f} against {cgd_ref * 1e9:.3f} fF/µm at
        the FO = 1 bias, {100 * (cgs_big / cgs_ref - 1):+.1f} % and {100 * (cgd_big / cgd_ref - 1):+.1f} %), a constant part of the model's capacitances that the table, made at one finger count, cannot show.
        The closed loop built from such a design, with its noise and step response, is simulated in Example 6.2.
    """)

    # ---- Differences from the book -----------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"L = {eng(L, 'm')}, the shortest channel of the device, in place of {eng(L_BOOK, 'm')}; the n-channel device is kept because it needs the least current (Device choice).",
        f"Every lookup is made at VDS = {ota.VDS:g} V as in the book and at VSB = {ota.VTAIL:g} V (the grounded bulk of the n-channel pair, whose tail source needs {ota.VTAIL:g} V) in place of 0; this changes the minimum current by {100 * vsb_effect:+.1f} %.",
        "Equations (6.21), (6.28) and (6.29) are used as corrected in the book's errata. The book's text says that the exact optima need ωTi/ωu of 7.6 to 8, while its own Table 6.2 gives fTi = 15.2 to 16.1 GHz for fu = 1 GHz, "
        f"15 to 16 times fu; the same ratio here is {min(m['fTi'] for m in minima_g) / ota.FU:.0f} to {max(m['fTi'] for m in minima_g) / ota.FU:.0f}.",
        "Only the input pair enters the K optimization of this example; the tail and the load devices of Figure 6.2 are chosen in Example 6.2.",
        "(6.24) has a second branch for ωu/ωTi > 1 + G where β exceeds βmax; it is not a circuit and is left out.",
        f"The book's optimum sits at {GM_ID_BOOK} S/A with fTi = {eng(FTI_BOOK, 'Hz')}; this device's sits at {best['gm_id']:.1f} S/A with {eng(best['fTi'], 'Hz')}, and fu is not scaled (Device choice).",
    ])

    rep.value("device", "sg13_lv_nmos")
    for key, val, unit in (("gm_id_opt", best["gm_id"], "S/A"), ("fTi_opt", best["fTi"], "Hz"), ("beta_rel_opt", best["beta_rel"], ""),
                           ("ID_at_noise_spec", best["ID"], "A"), ("fu_same_inversion", fu_same_inversion, "Hz")):
        rep.value(key, val, unit)
    rep.summary(
        "Basic OTA optimization: β and K curves, Tables 6.1 and 6.2",
        f"LV n-channel, L = {L * 1e6:.2f} µm: minimum current at gm/ID = {best['gm_id']:.1f} S/A, fTi = {best['fTi'] / 1e9:.1f} GHz and β/βmax = {best['beta_rel']:.2f} "
        f"for G = 2, FO = 1, fu = 1 GHz ({eng(best['ID'], 'A')} for 100 µV); no scaling needed; ngspice agrees within {100 * worst:.1f} %",
    )
    rep.save()


if __name__ == "__main__":
    main()
