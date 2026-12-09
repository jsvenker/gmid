"""Example 6.7: optimization of the two-stage OTA (Figures 6.25 to 6.28, 6.34 and Table 6.7).

Book: size the two-stage Miller OTA of Figure 6.24 for minimum current at L0 > 50, G = 2, FO = 0.5, 400 uV
integrated output noise and 0.1 % settling in 5 ns (fu1 = 220 MHz, fp2 = 6 fu1), with gm3/gm1 = 1, gm4/gm2 = 0.5,
gamma = 0.8 and, in 65 nm, L1 = L4 = 150 nm, L2 = L3 = 200 nm. A sweep over beta/beta_max and CLtot/CC with
Cgs2/CC = 0.5 gives 318 uA; the self-loading iteration raises it to 387 uA; the sweep over Cgs2/CC is flat and
Cgs2/CC = 0.3 gives Table 6.7 (ID1 = 157 uA, ID2 = 196 uA, CC = 416 fF).
"""

import math

import numpy as np

import _two_stage as ts
from bookkit import Report, figure, tech

SPEC = ts.Spec()
L0_REQ = 1.1 * SPEC.L0_min   # the loop gain the sweep must reach: the specification plus 10 % for the model-to-simulation spread
RHO_FIRST = 0.5              # the book's first guess of Cgs2/CC
RHO_BOOK = 0.3               # the book's final choice; kept unless another value saves more than RHO_GAIN
RHO_GAIN = 0.02
RHOS = [round(x, 3) for x in np.arange(0.1, 0.6001, 0.05)]
RF_GAIN = 0.10               # an RF variant must save this share of the current to justify its different layout
ALL_ROLES = tuple(ts.ROLES)
BOOK = ts.BOOK
BLUE, ORANGE, GREEN, PURPLE = "#1f4e79", "#c55a11", "#548235", "#7030a0"


def lengths_text(L):
    return " / ".join(f"{L[r] * 1e6:.2f}" for r in ts.ROLES)


def nice_levels(low, high, count=8):
    """Round contour levels between low and high, at most `count` of them."""
    for step in (0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if (high - low) / step <= count:
            break
    first = math.ceil(low / step) * step
    return list(np.arange(first, high + 1e-9, step))


def candidate_row(cfg, L, rho=RHO_BOOK):
    """The sweep minimum of the devices `cfg` at lengths L, sized, with the noise correction."""
    opt = ts.optimize(cfg, SPEC, L, rho, L0_req=L0_REQ)
    if not opt["feasible"]:
        return {"feasible": False, "cfg": cfg, "L": L}
    d = ts.size(cfg, SPEC, opt)
    scale = ts.noise_scale(d)
    p = opt["point"]
    return {"feasible": True, "cfg": cfg, "L": L, "opt": opt, "d": d, "scale": scale, "ID": p["ID"], "ID_corrected": p["ID"] * scale,
            "p": p, "area": ts.area(ts.size(cfg, SPEC, opt, scale=scale))}


def rf_capacitance_ratio(row):
    """Range of the tabulated Cgs of the RF devices of a candidate over that of the standard devices, at the design point of each."""
    ratios = []
    for role in ts.ROLES:
        name = row["cfg"].device_name(role)
        if "_rf_" not in name:
            continue
        x = row["d"]["devices"][role]
        at = dict(GM_ID=x["gm_id"], L=x["L"], VDS=x["VDS"], VSB=x["VSB"])
        ratios.append(float(tech.device(name).lookup("CGS_W", **at) / tech.device(name.replace("_rf_", "_")).lookup("CGS_W", **at)))
    return min(ratios), max(ratios)


def device_choice(rep):
    """The candidate table of the example: both polarities, standard and RF variants at 1.2 V, the HV devices for information.
    Returns the chosen key, the rows and the grouped scans."""
    LP = [l * 1e-6 for l in (0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.4, 0.5)]
    scans, grouped = {}, {}
    results = {}
    for polarity in ("n", "p"):
        cfg = ts.configuration(polarity)
        scans[polarity] = ts.grouped_scan(cfg, SPEC, RHO_BOOK, L0_REQ, LP, LP)
        i, j = np.unravel_index(np.nanargmin(scans[polarity]["ID"]), scans[polarity]["ID"].shape)
        grouped[polarity] = (LP[i], LP[j], float(scans[polarity]["ID"][i, j]))
        seeds = [ts.lengths(cfg, LP[i], LP[j]), {r: cfg.device(r).lmin for r in ts.ROLES},
                 {r: (0.18e-6 if "pmos" in cfg.device_name(r) else 0.13e-6) for r in ts.ROLES},
                 {r: (0.15e-6 if "pmos" in cfg.device_name(r) else 0.13e-6) for r in ts.ROLES}]
        best = None
        for seed in seeds:
            # the coordinate search can be trapped where one length alone breaks L0 -> several seeds
            thermal = ts.free_search(cfg, SPEC, RHO_BOOK, L0_REQ, seed)
            corrected = ts.free_search(cfg, SPEC, RHO_BOOK, L0_REQ, thermal["L"], score=ts.noise_corrected_current)
            if best is None or corrected["score"] < best["score"]:
                best = corrected
        L_standard = best["L"]
        results[f"{polarity}-input, standard LV"] = candidate_row(cfg, L_standard)
        flavours = []
        for rf in ts.rf_assignments():
            if rf:
                o = ts.optimize(ts.configuration(polarity, rf=rf), SPEC, L_standard, RHO_BOOK, *ts.COARSE_GRIDS, L0_REQ)
                if o["feasible"]:
                    flavours.append((ts.noise_corrected_current(o), rf))
        for rf in (min(flavours)[1], ALL_ROLES):
            c = ts.configuration(polarity, rf=rf)
            refined = ts.free_search(c, SPEC, RHO_BOOK, L0_REQ, L_standard, score=ts.noise_corrected_current)
            results[f"{polarity}-input, RF " + ("all four" if rf == ALL_ROLES else " + ".join(rf))] = candidate_row(c, refined["L"])
    for polarity in ("n", "p"):
        cfg = ts.configuration(polarity, family="hv")
        best = None
        for l in (0.45, 0.6, 0.8, 1.0):
            o = ts.optimize(cfg, SPEC, {r: l * 1e-6 for r in ts.ROLES}, RHO_BOOK, *ts.COARSE_GRIDS, L0_REQ)
            if o["feasible"] and (best is None or o["point"]["ID"] < best["point"]["ID"]):
                best = o
        search = ts.free_search(cfg, SPEC, RHO_BOOK, L0_REQ, best["L"], family="hv", score=ts.noise_corrected_current)
        results[f"{polarity}-input, HV (3.3 V)"] = candidate_row(cfg, search["L"])

    standard = {k: r for k, r in results.items() if k.endswith("standard LV")}
    best_standard = min(standard, key=lambda k: standard[k]["ID_corrected"])
    rf_rows = {k: r for k, r in results.items() if ", RF" in k and r["feasible"]}
    best_rf = min(rf_rows, key=lambda k: rf_rows[k]["ID_corrected"])
    saving = 1 - rf_rows[best_rf]["ID_corrected"] / standard[best_standard]["ID_corrected"]
    chosen = best_rf if saving > RF_GAIN else best_standard
    ref = results[chosen]["ID_corrected"]
    table = {}
    for key, r in results.items():
        polarity = key[0]
        if key == chosen:
            verdict = "lowest current at the 1.2 V supply"
        elif "HV" in key:
            verdict = (f"needs a 3.3 V supply; {r['ID_corrected'] / ref:.1f} times the current, "
                       f"{3.3 * r['ID_corrected'] / (1.2 * ref):.1f} times the power")
        elif "RF" in key:
            lo, hi = rf_capacitance_ratio(r)
            own = standard[f"{polarity}-input, standard LV"]["ID_corrected"]
            benefit = 100 * (1 - r["ID_corrected"] / own)
            tail = (f"; {benefit:.1f} % below the standard {polarity}-input circuit, but its layout would only be justified by a saving over "
                    f"{RF_GAIN * 100:.0f} % in the best circuit, so it is not chosen"
                    if polarity == chosen[0] else
                    f"; {benefit:.1f} % below the standard {polarity}-input circuit, {100 * (r['ID_corrected'] / ref - 1):.1f} % above the chosen one")
            verdict = f"tabulated Cgs {lo:.2f} to {hi:.2f} times the standard device's" + tail
        else:
            verdict = f"{100 * (r['ID_corrected'] / ref - 1):.1f} % more current"
        p = r["p"]
        table[key] = {
            "L1/L2/L3/L4 (µm)": lengths_text(r["L"]), "ID1 + ID2 by (6.70) (µA)": p["ID"] * 1e6, "noise scale": r["scale"],
            "ID1 + ID2 at 400 µV incl. flicker (µA)": r["ID_corrected"] * 1e6, "(gm/ID)1 / (gm/ID)2": f"{p['gm_id1']:.1f} / {p['gm_id2']:.1f}",
            "β/βmax": p["beta_rel"], "L0": p["L0"], "gate area (µm²)": r["area"] * 1e12, "supply (V)": r["cfg"].vdd, "verdict": verdict}
    return chosen, results, table, scans, grouped, LP, saving


def contour_map(ax, opt, key, levels, scale=1.0, label_format="%.0f", mark=None, marker_text=None):
    """Contours of one result of the sweep `opt` over beta/beta_max (x) and CLtot/CC (y); the points whose loop gain is
    below the requirement are shaded."""
    grid = opt["grid"]
    x, y = opt["beta_rel_axis"], opt["ratio_axis"]
    z = np.ma.masked_invalid(grid[key] * scale)
    bad = np.ma.masked_invalid(np.where(grid["L0"] < L0_REQ, 1.0, np.nan))
    ax.contourf(x, y, bad, levels=[0.5, 1.5], colors=["0.86"])
    cs = ax.contour(x, y, z, levels=levels, colors="k", linewidths=0.8)
    ax.clabel(cs, fmt=label_format, fontsize=7)
    if mark is not None:
        ax.plot(x[mark[1]], y[mark[0]], "o", color=ORANGE, markerfacecolor="none", markersize=6)
        if marker_text:
            ax.annotate(marker_text, (x[mark[1]], y[mark[0]]), textcoords="offset points", xytext=(6, 4), fontsize=8, color=ORANGE)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_xlabel(r"$\beta/\beta_{max}$")
    ax.set_ylabel(r"$C_{Ltot}/C_C$")


def feasible_range(opt, key, scale=1.0):
    values = np.where(opt["grid"]["L0"] >= L0_REQ, opt["grid"][key] * scale, np.nan)
    return float(np.nanmin(values)), float(np.nanmax(values))


def main():
    rep = Report("6.7", "Optimization of the two-stage OTA", pages="371-376")
    b1, b7, bi = BOOK["first_sweep"], BOOK["table_6_7"], BOOK["iterated"]

    # --- what the book asks
    rep.text(f"""
    The circuit is the fully differential two-stage OTA of the book's Figure 6.24: an input pair M1 with load M3,
    a common-source second stage M2 with load M4, the Miller capacitor CC in series with RZ = 1/gm2 and the neutralization
    capacitors Cn = Cgd1. It sits in the switched-capacitor gain stage of Figure 6.1, with the specification of Table 6.6:
    L0 > {SPEC.L0_min:.0f}, G = CS/CF = {SPEC.G:.0f}, FO = CL/CS = {SPEC.FO}, {SPEC.vod_noise * 1e6:.0f} µV rms of integrated
    differential output noise and 0.1 % settling in {SPEC.ts * 1e9:.0f} ns. The first-order rule (6.11) turns the settling time into a
    unity-gain frequency fu1 = {SPEC.fu1 / 1e6:.0f} MHz of the loop, and the book puts the non-dominant pole at {SPEC.pole_ratio:.0f} fu1
    (phase margin about 80°). The design decisions of the example are gm3/gm1 = {SPEC.gm3_gm1:.0f}, gm4/gm2 = {SPEC.gm4_gm2},
    a thermal-noise factor of 0.8 for every transistor and, as the first guess, Cgs2/CC = {RHO_FIRST}; for its 65 nm devices it also
    fixes L1 = L4 = 150 nm and L2 = L3 = 200 nm.
    """)
    rep.text(f"""
    The book's numbers (65 nm, p-channel input pair): the first sweep has its minimum of {b1['ID'] * 1e6:.0f} µA
    (ID1 = {b1['ID1'] * 1e6:.0f} µA, ID2 = {b1['ID2'] * 1e6:.0f} µA) at β/βmax = {b1['beta_rel']} and CLtot/CC = {b1['ratio']}, with self-loading
    ratios rself1 = {b1['rself1']} and rself2 = {b1['rself2']}; iterating on the self-loading ends at rself1 = {bi['rself1']}, rself2 = {bi['rself2']}
    and {bi['ID'] * 1e6:.0f} µA; with Cgs2/CC = {b7['rho']} the design is Table 6.7: ID1 = {b7['ID1'] * 1e6:.0f} µA, ID2 = {b7['ID2'] * 1e6:.0f} µA,
    CC = {b7['CC'] * 1e15:.0f} fF, CS = {b7['CS'] * 1e15:.0f} fF.
    """)

    rep.heading("Design equations")
    rep.table(["Equation", "Content"], [
        ["(6.60)", "β = CF / (CF + CS + Cgg1): feedback factor, Cn cancels the Miller effect of Cgd1"],
        ["(6.61), (6.62)", "L0 = β gm1R1 gm2R2 with R1 = 1/(gds1 + gds3), R2 = 1/(gds2 + gds4)"],
        ["(6.63), (6.64)", "CLtot = [CL + (1 − β) CF] (1 + rself2): load of the output node with the self-loading of stage 2"],
        ["(6.65), (6.66)", "C1 = Cgs2 (1 + rself1): load of the first-stage output, rself1 = (Cdd1 + Cdd3) / Cgs2"],
        ["(6.67)", "ωu1 = β gm1R1 gm2R2 / [R1 (C1 + CC (1 + gm2R2)) + R2 (CLtot + CC)]"],
        ["(6.68), (6.69)", "ωp2 = gm2 / (C1 + C1 CLtot/CC + CLtot), ωp3 = gm2/C1"],
        ["(6.70)", "vod² = 2 (kT/βCC) γ1 (1 + γ3 gm3/γ1gm1) + 2 (kT/CLtot) γ2 (1 + γ4 gm4/γ2gm2); the printed second term has one more 1 (see the last section)"],
    ], caption="The equations of Section 6.3.1 that the sweep uses; every gm, gds, γ and capacitance comes from the lookup tables of the device at its bias.", align="ll")
    beta_axis, ratio_axis = ts.default_grids()
    rep.text(f"""
    The flow of Section 6.3.2 is followed. For each pair (β, CLtot/CC) the noise fixes CC and with it CLtot, CF, CS, CL, Cgs2 and C1;
    (6.67) gives gm1, the transit frequency gm1/Cgg1 gives (gm/ID)1 and ID1; (6.68) gives gm2, and gm2/Cgs2 gives (gm/ID)2 and ID2. The sweep
    covers β/βmax from {beta_axis[0]:.1f} to {beta_axis[-1]:.2f} and CLtot/CC from {ratio_axis[0]:.1f} to {ratio_axis[-1]:.1f}. Each point finds its own thermal-noise factors, gm/gds values
    (so that gm1R1 and gm2R2 are those of the devices, not an estimate from L0) and self-loading by repeating the steps until they agree;
    the minimum of the sweep is therefore the design on which the book's outer iteration converges. Every device is looked up at its own
    drain-source and source-bulk voltage (VGS2 sets the first-stage output node, the tail node sits a fifth of the supply from its rail), not at VDS = VDD/2 for all.
    """)

    # the machinery with the book's assumptions (gamma = 0.8, 150 nm and 200 nm, p-input, Cn neglected)
    book_spec = ts.Spec(gamma=0.8, cn_loads=False)
    reproduction = ts.book_iteration(ts.P_INPUT, book_spec, ts.lengths(ts.P_INPUT, 0.15e-6, 0.2e-6), RHO_FIRST)
    r_first, r_last = reproduction["first"]["point"], reproduction["final"]["point"]

    # --- the choice of devices and lengths
    rep.heading("Device choice")
    chosen, results, table, scans, grouped, LP, rf_saving = device_choice(rep)
    n_row, p_row = results["n-input, standard LV"], results["p-input, standard LV"]
    cfg_c = results[chosen]["cfg"]
    gammas = {r: results[chosen]["p"][f"gamma{i + 1}"] for i, r in enumerate(ts.ROLES)}
    g_n = [gammas[r] for r in ts.ROLES if "nmos" in cfg_c.device_name(r)]
    g_p = [gammas[r] for r in ts.ROLES if "pmos" in cfg_c.device_name(r)]
    L_gg = np.array([0.13e-6, 0.2e-6])
    gg_n = tech.device("sg13_lv_nmos").lookup("GM_GDS", GM_ID=15.0, L=L_gg)
    gg_p = tech.device("sg13_lv_pmos").lookup("GM_GDS", GM_ID=15.0, L=L_gg)
    rep.text(f"""
    The figure of merit is the one the book uses for this circuit: the least supply current that meets the noise, speed and loop-gain
    specification. The candidates are both polarities of the input pair (M1 and M4 share one polarity, M2 and M3 the other), the standard and
    the RF variant of each device and, for information, the 3.3 V devices; the 1.2 V supply of the example excludes the HV devices as
    a choice. Two properties of IHP's transistors differ from the book's. First, the thermal-noise factors of the tables at the operating points of this circuit are
    γ = {min(g_n):.2f} to {max(g_n):.2f} for the n-channel and {min(g_p):.2f} to {max(g_p):.2f} for the p-channel devices (the book assumes 0.8 for all). Second, at gm/ID = 15 S/A and L = 0.13 to 0.20 µm the n-channel
    gm/gds is only {gg_n.min():.0f} to {gg_n.max():.0f} (the p-channel device {gg_p.min():.0f} to {gg_p.max():.0f}), so that L0 > {SPEC.L0_min:.0f}
    cannot hold with the book's 150 nm and 200 nm: the lengths are a result here, searched among the tabulated lengths, one per device,
    with the loop gain held at {L0_REQ:.0f} (10 % above the specification). Each design is then scaled for the noise that (6.70) leaves out, the
    flicker noise of the devices and the thermal noise of RZ, so that every candidate meets {SPEC.vod_noise * 1e6:.0f} µV the way the simulation counts it
    (integrated from 1 MHz); the table ranks the candidates by that current.
    """)
    rep.candidates(table, chosen, caption=f"Minimum total drain current per half circuit of every candidate with Cgs2/CC = {RHO_BOOK}, lengths in the order L1/L2/L3/L4. The noise scale is the "
                   "factor by which currents, widths and capacitances must grow for the integrated noise of the small-signal model, flicker noise and RZ included, to meet the specification.")
    cfg, L = results[chosen]["cfg"], results[chosen]["L"]
    other = "p-input" if cfg.n_input else "n-input"
    own, other_row = results[chosen], results[f"{other}, standard LV"]
    cost_p = 100 * (other_row["ID_corrected"] / own["ID_corrected"] - 1)
    ft_own = ts.device_values(own["d"])["M1"]["fT"] / 1e9
    ft_other = ts.device_values(other_row["d"])["M1"]["fT"] / 1e9
    hv_rows = [r for k_, r in results.items() if "HV" in k_]
    rep.text(f"""
    The {chosen.split(',')[0]} circuit needs the least current: {own['ID_corrected'] * 1e6:.0f} µA per half circuit against {other_row['ID_corrected'] * 1e6:.0f} µA for the
    {other} circuit ({cost_p:.1f} % more). Without the noise correction the order is the same ({own['ID'] * 1e6:.0f} against {other_row['ID'] * 1e6:.0f} µA).
    The input pair explains the difference: M1 of the {chosen.split(',')[0]} circuit has a transit frequency of {ft_own:.1f} GHz at its operating point ((gm/ID)1 = {own['p']['gm_id1']:.1f} S/A) and that of the {other} circuit
    {ft_other:.1f} GHz ({other_row['p']['gm_id1']:.1f} S/A), so the first stage meets its gm1/Cgg1 requirement with ID1 = {own['p']['ID1'] * 1e6:.0f} µA instead of {other_row['p']['ID1'] * 1e6:.0f} µA, while the second stage takes
    {own['p']['ID2'] * 1e6:.0f} µA against {other_row['p']['ID2'] * 1e6:.0f} µA because its M2 has the other polarity. Choosing one length per device, instead of the book's one per polarity, lowers the current of the
    {chosen.split(',')[0]} circuit from {grouped[chosen.split('-')[0]][2] * 1e6:.0f} µA (grouped optimum, Figure 6.7-1, at {grouped[chosen.split('-')[0]][0] * 1e6:.2f} µm for the p-channel and
    {grouped[chosen.split('-')[0]][1] * 1e6:.2f} µm for the n-channel devices) to {own['ID'] * 1e6:.0f} µA by (6.70): the loads M3 and M4 are long ({L['M3'] * 1e6:.2f} and {L['M4'] * 1e6:.2f} µm), which raises their gm/gds and with it the loop gain
    at the price of drain capacitance (rself1 = {own['p']['rself1']:.2f}, rself2 = {own['p']['rself2']:.2f} in the converged design), and the devices of the signal path, M1 and M2, stay at {L['M1'] * 1e6:.2f} and {L['M2'] * 1e6:.2f} µm. The RF variants save at most
    {100 * rf_saving:.1f} % and only through a smaller tabulated gate capacitance, in a layout that an OTA at {SPEC.fu1 / 1e6:.0f} MHz would not use, so the standard devices are kept. The 3.3 V devices reach the specification only at strong inversion
    ((gm/ID)1 and (gm/ID)2 from {min(min(r['p']['gm_id1'], r['p']['gm_id2']) for r in hv_rows):.1f} to {max(max(r['p']['gm_id1'], r['p']['gm_id2']) for r in hv_rows):.1f} S/A) and with {min(r['ID_corrected'] for r in hv_rows) / own['ID_corrected']:.1f} to {max(r['ID_corrected'] for r in hv_rows) / own['ID_corrected']:.1f} times the current.
    """)
    fig, axes = figure(1, 2, size=(9.6, 4.0), constrained_layout=True)
    for ax, polarity in zip(axes, ("n", "p")):
        z = scans[polarity]["ID"] * 1e6
        ax.imshow(np.ma.masked_invalid(z), origin="lower", cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(LP)), [f"{l * 1e6:.2f}" for l in LP], fontsize=7)
        ax.set_yticks(range(len(LP)), [f"{l * 1e6:.2f}" for l in LP], fontsize=7)
        for i in range(len(LP)):
            for j in range(len(LP)):
                ax.text(j, i, "–" if not np.isfinite(z[i, j]) else f"{z[i, j]:.0f}", ha="center", va="center", fontsize=6.3,
                        color="w" if np.isfinite(z[i, j]) and z[i, j] > np.nanmedian(z) else "k")
        a, c, _ = grouped[polarity]
        ax.plot(LP.index(c), LP.index(a), "s", markerfacecolor="none", markeredgecolor=ORANGE, markersize=14)
        ax.set_xlabel("L of the n-channel devices (µm)")
        ax.set_ylabel("L of the p-channel devices (µm)")
        ax.set_title(f"{polarity}-input", fontsize=10)
    rep.figure(fig, "lengths", f"Minimum ID1 + ID2 (µA, by (6.70)) with one length for the p-channel and one for the n-channel devices, as the book groups them (Cgs2/CC = {RHO_BOOK}, "
               f"L0 ≥ {L0_REQ:.0f}); a dash marks lengths at which no point of the sweep reaches that loop gain, the square the optimum.")

    # --- the first sweep (Figures 6.25, 6.26) and the self-loading iteration (6.27)
    rep.heading("Design")
    it = ts.book_iteration(cfg, SPEC, L, RHO_FIRST, L0_req=L0_REQ)
    first, k0 = it["first"], it["first"]["k"]
    fp = first["point"]
    rep.text(f"""
    The first sweep (rself1 = rself2 = 0, Cgs2/CC = {RHO_FIRST} as in the book) is Figures 6.25 and 6.26, for the devices and lengths chosen above; the shaded part is where
    L0 stays below {L0_REQ:.0f}. Its minimum is {fp['ID'] * 1e6:.0f} µA (ID1 = {fp['ID1'] * 1e6:.0f} µA, ID2 = {fp['ID2'] * 1e6:.0f} µA) at β/βmax = {fp['beta_rel']:.2f},
    CLtot/CC = {fp['ratio']:.2f}, (gm/ID)1 = {fp['gm_id1']:.1f} S/A and (gm/ID)2 = {fp['gm_id2']:.1f} S/A; its loop gain is {fp['L0']:.1f}{' and the L0 requirement is active at the minimum' if fp['L0'] < 1.02 * L0_REQ else ', above the requirement, so the L0 limit is not active at this minimum'}.
    """)
    fig, ax = figure(size=(6.4, 4.4))
    lo, hi = feasible_range(first, "ID", 1e6)
    contour_map(ax, first, "ID", [round(fp["ID"] * 1e6 * f) for f in (1.03, 1.1, 1.2, 1.35, 1.55, 1.85, 2.3)], 1e6, mark=k0, marker_text=f"{fp['ID'] * 1e6:.0f}")
    ax.set_title(r"Contours of $I_{D1}+I_{D2}$ (µA)", fontsize=10)
    rep.figure(fig, "fig6_25", f"Cf. the book's Figure 6.25: total drain current of one half circuit over the sweep parameters in the first round (no self-loading, Cgs2/CC = {RHO_FIRST}); "
               f"the shaded area has L0 < {L0_REQ:.0f}.")
    fig, axes = figure(2, 2, size=(8.8, 6.6), constrained_layout=True)
    for ax, (key, scale, title) in zip(axes.flat, (("ID1", 1e6, r"Contours of $I_{D1}$ (µA)"), ("gm_id1", 1.0, r"Contours of $(g_m/I_D)_1$ (S/A)"),
                                                   ("ID2", 1e6, r"Contours of $I_{D2}$ (µA)"), ("gm_id2", 1.0, r"Contours of $(g_m/I_D)_2$ (S/A)"))):
        lo, hi = feasible_range(first, key, scale)
        contour_map(ax, first, key, nice_levels(lo, hi, 9), scale, mark=k0, marker_text=f"{first['grid'][key][k0] * scale:.1f}")
        ax.set_title(title, fontsize=10)
    rep.figure(fig, "fig6_26", "Cf. the book's Figure 6.26: the stage currents and the transconductance efficiencies over the same plane (first round); the marker is the minimum of the total current.")
    rep.text(f"""
    Where CLtot/CC is small the second stage takes much of the noise budget, CC must grow, and gm1 and ID1 with it; a larger CLtot demands a larger gm2/Cgs2 for the
    pole (6.68), so ID2 rises and (gm/ID)2 falls, independent of β, which does not appear in (6.68). The first-stage current is lowest at a middle β:
    a small β needs a large gm1 for the speed, a large β leaves only a small gate capacitance, which asks for a high transit frequency and thus a low (gm/ID)1.
    The self-loading ratios of this first minimum are rself1 = {it['history'][0]['implied'][0]:.2f} and rself2 = {it['history'][0]['implied'][1]:.2f}; they are fed back round after round (Figure 6.27).
    """)
    rounds = np.arange(1, len(it["history"]) + 1)
    fig, ax = figure(size=(6.0, 3.8))
    ax.plot(rounds, [h["rself1"] for h in it["history"]], "o-", color=BLUE, markerfacecolor="none", label=r"$r_{self1}$")
    ax.plot(rounds, [h["rself2"] for h in it["history"]], "s-", color=ORANGE, markerfacecolor="none", label=r"$r_{self2}$")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Self-loading factor")
    ax.set_ylim(bottom=0)
    ax.legend()
    rep.figure(fig, "fig6_27", f"Cf. the book's Figure 6.27: the self-loading factors assumed in each round of the outer iteration (Cgs2/CC = {RHO_FIRST}); "
               "the plain iteration cycles between two self-consistent design points instead of settling.")
    lo1 = sorted(it["history"][-6:], key=lambda h: h["rself1"])
    settled_indices = tuple(f"rself1 = {h['rself1']:.2f}, rself2 = {h['rself2']:.2f}" for h in (lo1[0], lo1[-1]))
    settled_currents = (lo1[0]["ID"], lo1[-1]["ID"])
    rep.text(f"""
    Starting from zero the plain iteration does not settle: the assumed factors alternate between {settled_indices[0]} and {settled_indices[1]}, and the current between
    {settled_currents[0] * 1e6:.0f} and {settled_currents[1] * 1e6:.0f} µA, because the minimum of the plane jumps from one region to another as the assumption changes. The book's iteration converges with its own assumptions (checked below); here the design
    point is taken from the sweep in which every point finds its own self-loading ({ts.CONSISTENT_PASSES} passes of the flow for each point), and its minimum reproduces the self-loading exactly (Table 6.7 below). The plain iteration is plotted
    for comparison with the book's Figure 6.27; its first round, {fp['ID'] * 1e6:.0f} µA, is {100 * (1 - fp['ID'] / max(settled_currents)):.0f} % below the higher of the two currents between which it alternates, where the book's rises by {100 * (bi['ID'] / b1['ID'] - 1):.0f} %.
    As a check of the machinery, the same flow with the book's assumptions (γ = 0.8, 150 nm and 200 nm, Cn neglected, p-channel input, IHP LV devices, no loop-gain limit) converges
    and gives {r_first['ID'] * 1e6:.0f} µA at β/βmax = {r_first['beta_rel']:.3f}, CLtot/CC = {r_first['ratio']:.2f} for the first sweep, against the book's {b1['ID'] * 1e6:.0f} µA at {b1['beta_rel']} and {b1['ratio']};
    after the iteration {r_last['ID'] * 1e6:.0f} µA against {bi['ID'] * 1e6:.0f} µA, with rself1 = {reproduction['rself'][0]:.2f} and rself2 = {reproduction['rself'][1]:.2f} against {bi['rself1']} and {bi['rself2']}.
    Its loop gain is only {r_first['L0']:.0f}, which is why the lengths could not stay.
    """)

    # --- Cgs2/CC (Figure 6.28)
    sweep = []
    for rho in RHOS:
        o = ts.optimize(cfg, SPEC, L, rho, L0_req=L0_REQ)
        free = ts.optimize(cfg, SPEC, L, rho)
        sweep.append({"rho": rho, "feasible": o["feasible"], "ID": o["point"]["ID"] if o["feasible"] else math.nan,
                      "IDc": ts.noise_corrected_current(o) if o["feasible"] else math.nan,
                      "free": free["point"]["ID"] if free["feasible"] else math.nan,
                      "freec": ts.noise_corrected_current(free) if free["feasible"] else math.nan,
                      "free_L0": free["point"]["L0"] if free["feasible"] else math.nan})
    rho_values = np.array(RHOS)
    id_corrected = np.array([s["IDc"] for s in sweep])
    best_rho = float(rho_values[np.nanargmin(id_corrected)])
    at_book = float(id_corrected[RHOS.index(RHO_BOOK)])
    saving = 1 - float(np.nanmin(id_corrected)) / at_book
    rho = best_rho if saving > RHO_GAIN else RHO_BOOK
    free_best = int(np.nanargmin([s["freec"] for s in sweep]))
    fig, ax = figure(size=(6.4, 3.9))
    ax.plot(rho_values, [s["ID"] * 1e6 for s in sweep], "o-", color=BLUE, markerfacecolor="none", label=f"by (6.70), L0 ≥ {L0_REQ:.0f}")
    ax.plot(rho_values, id_corrected * 1e6, "s-", color=ORANGE, markerfacecolor="none", label="at 400 µV including flicker and RZ")
    ax.plot(rho_values, [s["free"] * 1e6 for s in sweep], "^--", color=GREEN, markerfacecolor="none", label="by (6.70), no L0 limit")
    ax.axvline(rho, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"$C_{gs2}/C_C$")
    ax.set_ylabel(r"$I_{D1}+I_{D2}$ (µA)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="lower right")
    rep.figure(fig, "fig6_28", "Cf. the book's Figure 6.28: minimum current (converged self-loading) against Cgs2/CC; at small values no point of the sweep reaches the loop gain. The dotted line marks the value used.")
    infeasible = [s["rho"] for s in sweep if not s["feasible"]]
    rep.text(f"""
    The curve is flat, as in the book. The least noise-corrected current is {np.nanmin(id_corrected) * 1e6:.0f} µA at Cgs2/CC = {best_rho}, {100 * saving:.1f} % below
    the book's {RHO_BOOK}; {'the book value is kept' if rho == RHO_BOOK else 'the minimum is used'}, since the difference is {'under' if rho == RHO_BOOK else 'over'} {RHO_GAIN * 100:.0f} %.
    {('Below ' + str(min(s['rho'] for s in sweep if s['feasible'])) + ' no point of the sweep reaches L0 = ' + str(round(L0_REQ)) + ': a small Cgs2 leaves the first-stage self-loading too large.') if infeasible else ''}
    {('At these lengths the minimum without the loop-gain limit is the same, because it already reaches L0 = ' + f"{sweep[free_best]['free_L0']:.0f}" + '.') if np.nanmin(id_corrected) <= 1.001 * np.nanmin([s['freec'] for s in sweep]) else ('The loop-gain requirement costs ' + f"{100 * (np.nanmin(id_corrected) / np.nanmin([s['freec'] for s in sweep]) - 1):.0f} %" + ' against the unconstrained minimum at these lengths, which would only reach L0 = ' + f"{sweep[free_best]['free_L0']:.0f}" + '.')}
    """)

    # --- final design (Table 6.7)
    final = candidate_row(cfg, L, rho)
    opt, p, d = final["opt"], final["p"], final["d"]
    grid = opt["grid"]
    slew_ok = ts.slewing_ok(grid)
    feasible = grid["L0"] >= L0_REQ
    constrained = float(np.nanmin(np.where(slew_ok & feasible, grid["ID"], np.nan)))
    implied = ts.implied_self_loading(opt)
    rep.table(["Parameter", "Book (65 nm, p-input)", f"Here (130 nm, {chosen.split(',')[0]})"], [
        ["ID1 (µA)", b7["ID1"] * 1e6, p["ID1"] * 1e6], ["ID2 (µA)", b7["ID2"] * 1e6, p["ID2"] * 1e6],
        ["ID1 + ID2 (µA)", (b7["ID1"] + b7["ID2"]) * 1e6, p["ID"] * 1e6],
        ["(gm/ID)1 (S/A)", b7["gm_id1"], p["gm_id1"]], ["(gm/ID)2 (S/A)", b7["gm_id2"], p["gm_id2"]],
        ["CC (fF)", b7["CC"] * 1e15, p["Cc"] * 1e15], ["CS (fF)", b7["CS"] * 1e15, p["CS"] * 1e15],
        ["Cgs2/CC", b7["rho"], rho], ["CLtot/CC", b7["ratio"], p["ratio"]], ["β/βmax", b7["beta_rel"], p["beta_rel"]],
        ["rself1", b7["rself1"], p["rself1"]], ["rself2", b7["rself2"], p["rself2"]],
        ["L0 (6.61)", "above 50 (93 simulated)", p["L0"]],
        ["gm1R1, gm2R2", "not given", f"{p['gm1R1']:.1f}, {p['gm2R2']:.1f}"],
        ["γ1, γ2, γ3, γ4", "0.8 each", f"{p['gamma1']:.2f}, {p['gamma2']:.2f}, {p['gamma3']:.2f}, {p['gamma4']:.2f}"],
        ["L1, L2, L3, L4 (µm)", "0.15, 0.20, 0.20, 0.15", lengths_text(L).replace(" / ", ", ")],
    ], caption="Cf. the book's Table 6.7: the final design parameters of the sweep (before the noise correction), with the book's values for comparison.", digits=3)
    rep.text(f"""
    The self-loading of the converged design is consistent: the sweep assumed rself1 = {p['rself1']:.3f} and rself2 = {p['rself2']:.3f}, and the devices sized for the minimum
    give {implied[0]:.3f} and {implied[1]:.3f}. The noise of (6.70) is {SPEC.vod_noise * 1e6:.0f} µV by construction; with flicker noise and RZ the small-signal model of the sized circuit
    (Example 6.8) gives {ts.noise_estimate(d) * 1e6:.0f} µV, so the currents, widths and capacitances of the circuit built in Example 6.8 are {final['scale']:.2f} times those of this
    table: {final['ID_corrected'] * 1e6:.0f} µA per half circuit in all.
    """)

    # --- Figure 6.34: where the half circuits slew alike
    fig, ax = figure(size=(6.4, 4.4))
    lo, hi = feasible_range(opt, "ID", 1e6)
    contour_map(ax, opt, "ID", [round(p["ID"] * 1e6 * f) for f in (1.03, 1.1, 1.2, 1.35, 1.55, 1.85, 2.3, 3.0)], 1e6, mark=opt["k"], marker_text=f"{p['ID'] * 1e6:.0f}")
    x, y = opt["beta_rel_axis"], opt["ratio_axis"]
    bad = np.isfinite(grid["ID"]) & feasible & ~slew_ok
    jj, ii = np.meshgrid(np.arange(len(x)), np.arange(len(y)))
    pick = bad & (ii % 3 == 0) & (jj % 3 == 0)
    ax.plot(x[jj[pick]], y[ii[pick]], "x", color=PURPLE, markersize=3.5, markeredgewidth=0.6)
    ax.set_title(r"Contours of $I_{D1}+I_{D2}$ (µA), final design", fontsize=10)
    rep.figure(fig, "fig6_34", "Cf. the book's Figure 6.34: contours of the final design with a cross where (6.73) does not hold, that is where ID2 < ID1 (1 + CLtot/CC) and the two half circuits "
               f"would slew at different rates; the shaded area has L0 < {L0_REQ:.0f}.")
    rep.text(f"""
    The minimum has ID2/ID1 = {p['ID2'] / p['ID1']:.2f}, below 1 + CLtot/CC = {1 + p['ratio']:.2f}, so it lies in the region where (6.73) fails, as the book's does ({b7['ID2'] / b7['ID1']:.2f}
    against {1 + b7['ratio']:.2f}). The cheapest point of the sweep that satisfies (6.73) draws {constrained * 1e6:.0f} µA, {100 * (constrained / p['ID'] - 1):.1f} % more. The book
    calls (6.73) mandatory for a robust design but sizes Example 6.8 at the minimum of Figure 6.25, which violates it; this example does the same, and Example 6.8 shows the consequence in a large-signal step.
    """)

    # --- ngspice: the equations behind the sweep and the ranking of the two polarities
    rep.heading("ngspice check")
    sims = {}
    for polarity, row_pol in (("n", n_row), ("p", p_row)):
        d_pol = row_pol["d"]
        nz_pol = ts.simulate_noise(f"ex6_07_{polarity}_noise", d_pol)
        sims[polarity] = {"be": ts.book_equations(d_pol), "lg": ts.simulate_loop_gain(f"ex6_07_{polarity}_loop", d_pol), "vn": ts.noise_integral(nz_pol["f"], nz_pol["onoise"]),
                          "model": ts.noise_estimate(d_pol), "row": row_pol}
    rows_sim = []
    for polarity in ("n", "p"):
        s_ = sims[polarity]
        rows_sim += [(f"{polarity}-input: L0 (6.61)", s_["be"]["L0"], s_["lg"]["T0"]), (f"{polarity}-input: fu1 (6.67) (MHz)", s_["be"]["fu1"] / 1e6, s_["lg"]["fu"] / 1e6),
                     (f"{polarity}-input: noise by (6.70) (µV)", s_["be"]["vn"] * 1e6, s_["vn"] * 1e6),
                     (f"{polarity}-input: noise of the model with flicker noise and RZ (µV)", s_["model"] * 1e6, s_["vn"] * 1e6)]
    rep.compare(rows_sim, caption="The sized circuits of both polarities at their sweep minima (before the noise scaling), in the feedback network of Figure 6.1: the equations behind the sweep against ngspice.")
    after = {pol: sims[pol]["row"]["ID"] * (sims[pol]["vn"] / SPEC.vod_noise) ** 2 for pol in sims}
    own_pol, other_pol = ("n", "p") if cfg.n_input else ("p", "n")
    rep.text(f"""
    The loop gain and the unity-gain frequency of both circuits follow the equations. The noise is above (6.70) in both, by the flicker noise and the noise of RZ that the model includes and by a
    high-frequency excess that Example 6.8 breaks down; the excess is larger for the n-input circuit ({100 * (sims['n']['vn'] / sims['n']['model'] - 1):+.1f} % against {100 * (sims['p']['vn'] / sims['p']['model'] - 1):+.1f} % for the p-input circuit). Scaling each circuit by
    its own simulated noise to {SPEC.vod_noise * 1e6:.0f} µV, the {own_pol}-input circuit draws {after[own_pol] * 1e6:.0f} µA per half circuit and the {other_pol}-input circuit {after[other_pol] * 1e6:.0f} µA, which is
    {100 * (after[other_pol] / after[own_pol] - 1):.1f} % more, against {cost_p:.1f} % by the lookups. The order of the two circuits is the same in the simulation but the margin shrinks to a size that
    is within the accuracy of the models, so the two polarities are about equal in current; the {own_pol}-input circuit stays the choice because it is not worse by either measure. Example 6.8 simulates the chosen circuit in full (the step response included).
    """)

    # --- (6.70) against the book's own numbers
    forms = ts.book_noise_forms()
    rep.heading("Equation (6.70) and the book's Table 6.7")
    rep.text(f"""
    Table 6.7 does not agree with (6.70) as printed. With the book's numbers (β = {b7['beta_rel']}/3, CC = {b7['CC'] * 1e15:.0f} fF, CLtot = {b7['ratio']} CC,
    gm1 = {b7['gm_id1'] * b7['ID1'] * 1e3:.2f} mS, gm2 = {b7['gm_id2'] * b7['ID2'] * 1e3:.2f} mS, gm3 = gm1, gm4 = gm2/2, γ = 0.8 everywhere) the printed form, whose second term has
    an extra 1 beside γ2, gives {forms['printed'] * 1e6:.0f} µV and would need CC = {forms['Cc_printed'] * 1e15:.0f} fF for {SPEC.vod_noise * 1e6:.0f} µV; the form without that 1 gives {forms['without_one'] * 1e6:.0f} µV
    and CC = {forms['Cc_without_one'] * 1e15:.0f} fF, which is the table's {b7['CC'] * 1e15:.0f} fF. Integrating the noise of the linear network of the two stages gives {forms['exact'] * 1e6:.0f} µV for
    the same numbers (gm·R = 18.6 per stage, which is what the book's simulated loop gain of 93 implies); the book's simulation gives {BOOK['spice']['noise'] * 1e6:.1f} µV. The sweep therefore uses the form without
    the extra 1, and Example 6.8 compares it with the simulation.
    """)

    for key, value, unit in (("rho", rho, ""), ("L0_req", L0_REQ, ""), ("ID1", p["ID1"], "A"), ("ID2", p["ID2"], "A"), ("ID_total", p["ID"], "A"),
                             ("ID_total_corrected", final["ID_corrected"], "A"), ("noise_scale", final["scale"], ""), ("beta_rel", p["beta_rel"], ""),
                             ("ratio", p["ratio"], ""), ("gm_id1", p["gm_id1"], "S/A"), ("gm_id2", p["gm_id2"], "S/A"), ("L0", p["L0"], ""), ("Cc", p["Cc"], "F"),
                             ("rself1", p["rself1"], ""), ("rself2", p["rself2"], ""), ("current_with_6_73", constrained, "A")):
        rep.value(key, value, unit)
    rep.value("lengths", {r: float(L[r]) for r in ts.ROLES}, "m")
    rep.value("rf_roles", [r for r in ts.ROLES if "_rf_" in cfg.device_name(r)])
    rep.value("polarity", "n" if cfg.n_input else "p")
    rep.value("devices", {r: cfg.device_name(r) for r in ts.ROLES})
    rep.summary("Two-stage Miller OTA, minimum current for 400 µV, 5 ns, L0 > 50",
                f"{cfg.name}, L1 to L4 = {lengths_text(L)} µm; ID1 = {p['ID1'] * 1e6:.0f} µA, ID2 = {p['ID2'] * 1e6:.0f} µA per half circuit by (6.70), "
                f"{final['ID_corrected'] * 1e6:.0f} µA with the noise correction; β/βmax = {p['beta_rel']:.2f}, CLtot/CC = {p['ratio']:.2f}, Cgs2/CC = {rho}, CC = {p['Cc'] * 1e15:.0f} fF",
                devices=sorted(set(cfg.device_name(r) for r in ts.ROLES)))

    rep.heading("Differences from the book")
    rep.bullets([
        f"Technology: IHP LV devices at 1.2 V in place of 65 nm. The lengths are searched per device (L1 to L4 = {lengths_text(L)} µm) because L0 > {SPEC.L0_min:.0f} fixes them; "
        f"the book's 150 nm and 200 nm give L0 = {r_first['L0']:.0f} here.",
        f"Polarity: the {own_pol}-channel input pair needs {own['ID_corrected'] * 1e6:.0f} against {other_row['ID_corrected'] * 1e6:.0f} µA by the lookups (the {other_pol}-channel pair {cost_p:.1f} % more) and the "
        f"{other_pol}-channel pair {100 * (after[other_pol] / after[own_pol] - 1):.1f} % more in ngspice; "
        + ("the book's p-channel pair is the slightly dearer circuit in this technology, by a margin within the accuracy of the models." if cfg.n_input else "the book's polarity is the cheaper one here."),
        f"Thermal noise: the tables' γ at each device's bias in place of 0.8 (n-channel {min(g_n):.2f} to {max(g_n):.2f}, p-channel {min(g_p):.2f} to {max(g_p):.2f}).",
        "Neutralization capacitors: Cn = Cgd1 adds to the input capacitance and to the first-stage output node, which (6.60) and (6.66) leave out; "
        f"at these lengths Cgd1 is {100 * float(cfg.device('M1').lookup('CGD_CGG', GM_ID=p['gm_id1'], L=L['M1'], VDS=d['cond']['M1'][0], VSB=d['cond']['M1'][1])):.0f} % of Cgg1.",
        "Equation (6.70): the form without the extra 1, which reproduces Table 6.7. The noise that the simulation counts also contains flicker noise from 1 MHz and the thermal noise of RZ, "
        f"so the sized circuit is scaled by {final['scale']:.2f}; the book scales after its simulation as well.",
        (f"Cgs2/CC: the book's {RHO_BOOK} is kept because the minimum of the sweep is within {RHO_GAIN * 100:.0f} % of it." if rho == RHO_BOOK
         else f"Cgs2/CC: {rho}, the minimum of the sweep, in place of the book's {RHO_BOOK}."),
        "Operating points: each device is looked up at its own VDS and VSB (the tail node a fifth of the supply from its rail), not at VDS = 0.6 V for all.",
    ])
    rep.save()


if __name__ == "__main__":
    main()
