"""Example 6.4: sizing of the folded-cascode output branch (Figure 6.17).

Book: pick the inversion levels and the channel lengths of M2 to M5 of the folded-cascode OTA of Figure 6.15 so that the
output can swing 0.8 V peak to peak on 1.2 V with a low-frequency loop gain L0 > 50 at G = CS/CF = 2, and estimate the
non-dominant pole. (65 nm: gm/ID = 15 S/A for all four, L2,3 = L4,5 = 0.4 um, fp2 = 1.45 GHz, fT3 = 1.96 GHz.)

Here L0 and the pole come from the small-signal analysis of the stack with the input pair of Example 6.5 in it (the flow
of `_folded_cascode`), not from the closed forms (6.52) and (6.38), which are shown against ngspice as the book's formulas.
"""

import dataclasses
import math

import numpy as np

import _folded_cascode as fc
from bookkit import Report, eng, figure, spice, tech

BOOK = {"gm_id": 15.0, "L": 0.4e-6, "fp2": 1.45e9, "fT3": 1.96e9, "kappa": fc.BOOK_KAPPA, "beta_rel": fc.FIRST_PASS_BETA}
GM_ID_SCAN = (9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
P_INPUT = fc.Config("p-input", "sg13_lv_pmos", "sg13_lv_nmos", "sg13_lv_pmos")


def corner_frequency(f, mag):
    """Frequency (log interpolation) where a low-pass magnitude has fallen 3 dB below its first value."""
    level = mag[0] / math.sqrt(2)
    k = int(np.nonzero((mag[:-1] >= level) & (mag[1:] < level))[0][0])
    w = (math.log(level) - math.log(mag[k])) / (math.log(mag[k + 1]) - math.log(mag[k]))
    return float(math.exp(math.log(f[k]) + w * (math.log(f[k + 1]) - math.log(f[k]))))


def stack_check(cfg, d):
    """The output branch in the sized OTA: operating point of the a side and the pole of the fold node, found with the
    outputs at AC ground (a 1 F capacitor on each) and a test current into the fold node."""
    op = fc.simulate_op("ex6_04_op", cfg, d)
    deck = ["* Example 6.4: pole of the fold node, outputs at AC ground", *fc.circuit(cfg, d, drive="DC 0 AC 0"),
            "CBIGA outp 0 1", "CBIGB outm 0 1", "ITEST xa 0 DC 0 AC 1",
            ".control", "op", "ac dec 60 1e6 1e11", "write ex6_04_fold.raw v(xa)", ".endc", ".end"]
    raw = spice.run("ex6_04_fold", deck).raw("ex6_04_fold.raw")
    f, z = raw["frequency"].real, np.abs(raw["v(xa)"])
    return op, {"f": f, "z": z, "f_pole": corner_frequency(f, z), "z0": float(z[0])}


def ngspice_noise(tag, cfg, d):
    """Integrated output noise (V rms from 1 MHz) of a sized design in ngspice."""
    nz = fc.simulate_noise(f"ex6_04_{tag}_noise", cfg, d)
    return float(fc.integrate_noise(nz["f"], nz["onoise"], 1e6)[1][-1])


def main():
    rep = Report("6.4", "Sizing of the folded-cascode output branch", pages="348-351")
    s0 = fc.Spec()
    cfg = fc.CHOSEN
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    g_cas = s0.gm_id_cas
    c = fc.choose(cfg, s0)  # the whole chain of Examples 6.4 to 6.6 for the chosen configuration, by the exact analysis
    s, pick, L1 = c["spec"], c["pick"], c["L1"]
    d, opt = c["design"], c["opt"]
    p = fc.predict(cfg, s, d)
    c_tab = fc.choose(cfg, s0, flow="book")  # the book's closed forms (6.52) and (6.38), kappa from the tables
    c_lit = fc.choose(cfg, s0, flow="book", kappa=fc.BOOK_KAPPA)  # and with the book's kappa = 0.7
    ref = opt["ID1"]

    # ---- the candidates: polarity, standard and RF devices, and the 3.3 V devices for information -------------------
    results = {}
    for cand in fc.configs("lv", rf=True) + fc.configs("hv", rf=False):
        lv = cand.vdd == 1.2
        flow = "exact" if lv or cand.n_input else "book"  # the 3.3 V p-channel input pair has no design the exact analysis can use
        results[cand.label] = (cand, *fc.stack_choice(cand, s0, L1 if lv else float(cand.device("M1").L[0]), flow=flow))
    n_rows = [r for r in results.values() if r[0].n_input and r[0].vdd == 1.2]
    p_rows = [r for r in results.values() if not r[0].n_input and r[0].vdd == 1.2]
    p_std = results[P_INPUT.label]
    p_best = max(p_rows, key=lambda r: r[2]["ratio"])
    p_ratios = [r[2]["ratio"] for r in p_rows]
    hv_n = next(r for r in results.values() if r[0].vdd != 1.2 and r[0].n_input)
    hv_p = next(r for r in results.values() if r[0].vdd != 1.2 and not r[0].n_input)
    ts_at_four = math.log(1 / s.ed) / (2 * math.pi * (p_best[2]["fp2"] / s.ratio_min))

    rep.text(f"""
        Book: choose the inversion levels and the channel lengths of the devices M2 to M5 of the folded-cascode OTA of
        Figure 6.15 so that the output can swing {cfg.swing_pp:g} V peak to peak, differentially, on a 1.2 V supply, with a low-frequency
        loop gain L0 > {s.L0_min:g} at G = CS/CF = {s.G:g}; then estimate the non-dominant pole. With the output common mode at VDD/2 = {cfg.v_out:g} V
        each half circuit swings between {cfg.v_out - cfg.swing_pp / 4:g} V and {cfg.v_out + cfg.swing_pp / 4:g} V, which leaves {2 * cfg.v_cas:g} V for the two devices of
        each stack, {cfg.v_cas:g} V of VDS apiece. In the book's 65 nm process the answer is gm/ID = {BOOK['gm_id']:g} S/A for all four, L = {eng(BOOK['L'], 'm')} for all four (read off the contours
        of (6.52), computed with κ = {BOOK['kappa']:g} and β = {BOOK['beta_rel']:g} βmax), fp2 = {eng(BOOK['fp2'], 'Hz')} and fT3 = {eng(BOOK['fT3'], 'Hz')}. The pole must also
        lie at least {s.ratio_min:g} times above the unity-gain frequency fu1 = {eng(s.fu1, 'Hz')} that the settling specification of Example 6.5
        (ts = {eng(s.ts, 's')} to {100 * s.ed:g} %) requires, so that the step response does not overshoot.
    """)
    rep.text(f"""
        **Method.** The closed forms (6.52) for L0 and (6.38) for the pole leave out terms that matter in these devices (their errors against ngspice are in the last section of this example and in
        Example 6.6). The lengths are therefore chosen with the small-signal analysis of the whole stack, the input pair included (`_folded_cascode.loop_exact`): for every pair of lengths L2,3 and L4,5
        the input pair of Example 6.5 is sized for the same specification (self-consistent design, self-loading iterated, noise at its specified value as the analysis of the stack counts it), and L0 and the pole
        of the fold node are those of that circuit, from the conductances and capacitances of the lookups. The input pair's inversion level follows from the lengths and the lengths from it: the scan is repeated
        until the two agree. The pair picked is the one with the least current among those with L0 ≥ {s.L0_target:g} (the specification and a {100 * s.L0_margin:g} % margin for the analysis's error and
        the discrete lengths) and fp2/fu1 ≥ {s.ratio_min:g}.
    """)

    # ---- device choice ---------------------------------------------------------------------------------------------
    rep.heading("Device choice")

    def describe(cand, pk):
        meets = pk["rule"] == "meets both"
        by_exact = pk["flow"] == "exact"
        ratio = pk["ratio"] if by_exact else pk["ratio_book"]
        current = pk["ID1"]
        row = {"L2,3 (µm)": pk["L23"] * 1e6, "L4,5 (µm)": pk["L45"] * 1e6, "L0 (exact)": pk["L0"] if by_exact else float("nan"),
               "fp2 (GHz)": (pk["fp2"] if by_exact else pk["fp2_book"]) / 1e9, "fp2/fu1": ratio,
               "ID1 (µA)": current * 1e6 if np.isfinite(current) else float("nan")}
        if cand.label == cfg.label:
            row["verdict"] = "least current of the designs that meet L0 and the pole limit"
        elif cand.vdd != 1.2:
            if not by_exact:
                edge = fc.edge_current(cand, s0, pk)
                row["ID1 (µA)"] = edge * 1e6
                tail = (f"by the closed forms (the input pair has no self-consistent design at its own optimum) the stack meets both limits (fp2/fu1 = {ratio:.2f}), but the input pair's designs end at the "
                        f"current shown ({edge / ref:.1f} times the chosen design's), where their curve is still falling: there is no optimum")
            elif meets:
                tail = "meets both limits"
            else:
                tail = f"the best pole ratio among the pairs with L0 ≥ {s.L0_target:g} is {ratio:.2f}, below the limit of {s.ratio_min:g}"
            row["verdict"] = f"needs a {cand.vdd:g} V supply (thick oxide); at that supply, with the same swing and VDS = {cand.v_cas:g} V: {tail}"
        elif meets:
            row["verdict"] = f"{100 * (current / ref - 1):+.1f} % current"
        else:
            row["verdict"] = (f"no length pair has L0 ≥ {s.L0_target:g} and fp2/fu1 ≥ {s.ratio_min:g}: the best pole ratio at L0 ≈ {s.L0_target:g} is {ratio:.2f}, "
                              f"with {current / ref:.2f} times the current of the chosen design")
        return row

    rf_all_n = next(r for r in n_rows if all("_rf_" in name for name in r[0].flavours.values()))
    topology = {
        "n-input, standard devices (M1 / M2, M3 / M4, M5: lv_nmos / lv_pmos / lv_nmos)": describe(cfg, pick),
        "n-input, RF layout of every device": describe(rf_all_n[0], rf_all_n[2]),
        "p-input, standard devices (lv_pmos / lv_nmos / lv_pmos)": describe(P_INPUT, p_std[2]),
        f"p-input, the RF combination with the best pole ratio ({p_best[0].label.split(': ')[1]})": describe(p_best[0], p_best[2]),
        "n-input, 3.3 V devices (hv_nmos / hv_pmos / hv_nmos)": describe(hv_n[0], hv_n[2]),
        "p-input, 3.3 V devices (hv_pmos / hv_nmos / hv_pmos)": describe(hv_p[0], hv_p[2]),
    }
    topology[next(iter(topology))]["ID1 (µA)"] = ref * 1e6
    rep.candidates(topology, next(iter(topology)), digits=4,
                   caption=(f"Polarity and technology of the circuit, all at gm/ID = {g_cas:g} S/A: the lengths are the pair of the scan with L0 ≥ {s.L0_target:g} and fp2/fu1 ≥ {s.ratio_min:g} that needs the least current "
                            f"(Example 6.5's flow; the input pair has the length that Example 6.5 finds best, {eng(L1, 'm')}, and the 3.3 V devices their shortest length). L0 and the pole are those of the small-signal "
                            f"analysis, the current is that at the specified noise. The 3.3 V devices are shown for information, at their own supply."))

    gn = float(nch.lookup("GM_GDS", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2))
    gp = float(pch.lookup("GM_GDS", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2))
    ftn = float(nch.lookup("GM_CGG", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2)) / (2 * math.pi)
    ftp = float(pch.lookup("GM_CGG", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2)) / (2 * math.pi)
    hv_edge = fc.edge_current(hv_p[0], s0, hv_p[2])
    rep.text(f"""
        **Polarity.** The book's circuit has a p-channel input pair, n-channel M2 and M3 and p-channel M4 and M5. IHP's LV devices behave the other way round: at the same
        inversion level (gm/ID = {g_cas:g} S/A, L = {eng(BOOK['L'], 'm')}, VDS = 0.4 V) the p-channel transistor has gm/gds = {gp:.0f} and fT = {eng(ftp, 'Hz')}, the n-channel one only gm/gds = {gn:.0f}
        at fT = {eng(ftn, 'Hz')} (Figure 6.4-1). The n-channel devices of a stack therefore need a much longer channel for the same loop gain, and the devices M2 and M3 set the
        non-dominant pole. With the book's polarity (p-channel input pair, n-channel M2 and M3) no pair of lengths has L0 ≥ {s.L0_target:g} together with fp2/fu1 ≥ {s.ratio_min:g}: the best ratio at L0 ≈ {s.L0_target:g} is
        {p_std[2]['ratio']:.2f} with standard devices and {p_best[2]['ratio']:.2f} with the best RF combination (the eight p-input combinations give {min(p_ratios):.2f} to {max(p_ratios):.2f}),
        and the inversion-level table below shows what a different common inversion level of the stack does. A ratio of {s.ratio_min:g} would need ts of about {eng(ts_at_four, 's')} instead of {eng(s.ts, 's')}.
        And even a p-input stack that met the limit would need {p_std[2]['ID1'] / ref:.1f} times the current, because the p-channel input pair has the lower transconductance per current and the higher gate capacitance (fT1 of the input pair at its optimum: {eng(float(fc.input_pair(P_INPUT, L1, np.array([p_std[2]['gm_id1']]))['wt'][0]) / (2 * math.pi), 'Hz')}).
        **The OTA is therefore built with an n-channel input pair**, p-channel M2 and M3 (short, fast: they define the pole) and n-channel M4 and M5 (they deliver the loop gain together with M2 and M3).
        The book remarks that an n-channel input is an option; at the book's inversion level it is the only one that meets both limits, and the inversion-level table below shows that it also needs less current than the p-channel input at every level where that one meets them. The 3.3 V devices do
        not fit a 1.2 V supply. Evaluated at their own supply, the stack with an n-channel input reaches fp2/fu1 = {hv_n[2]['ratio']:.2f} at best, and the one with a p-channel input {hv_p[2]['ratio_book']:.1f} by the closed forms, but the p-channel input pair
        needs at least {eng(hv_edge, 'A')} ({hv_edge / ref:.1f} times the LV design's), so neither is a competitor.
    """)

    # per role: the RF variant of each device on its own, designed by the whole flow and checked in ngspice for noise
    base_flavour = {role: cfg.flavours[role] for role in fc.ALL_ROLES}
    gm_id_of = {"M1": opt["gm_id1"], **{r: g_cas for r in fc.ROLES}}
    length_of = {"M1": L1, **{r: c["Lcas"][r] for r in fc.ROLES}}

    def flavour_change(role, rf_device, quantity):
        vds, vsb = cfg.bias(role)
        at = dict(GM_ID=gm_id_of[role], L=length_of[role], VDS=vds, VSB=vsb)
        return float(tech.device(rf_device).lookup(quantity, **at)) / float(tech.device(base_flavour[role]).lookup(quantity, **at)) - 1

    v_std = ngspice_noise("std", cfg, d)
    std_row = {"Cgg": "", "Cdd": "", "Css": "", "fT": "", "L2,3 (µm)": pick["L23"] * 1e6, "L4,5 (µm)": pick["L45"] * 1e6, "fp2/fu1": pick["ratio"], "ID1 (µA)": ref * 1e6,
               "noise in ngspice (µV)": v_std * 1e6, "ID1 at 400 µV (µA)": ref * (v_std / s.vod_noise) ** 2 * 1e6}
    ref_corr = std_row["ID1 at 400 µV (µA)"]
    per_role = {"all devices standard": {**std_row, "verdict": "least current at the specified noise in ngspice"}}
    swaps = {}
    for tag, roles in [(role.lower(), (role,)) for role in fc.ALL_ROLES] + [("all", ())]:
        cand = cfg.rf(*roles)
        cv = fc.choose(cand, s0, L1=L1)
        v = ngspice_noise(tag, cand, cv["design"])
        o_v, pk_v = cv["opt"], cv["pick"]
        corrected = o_v["ID1"] * (v / s.vod_noise) ** 2 * 1e6
        row = {"Cgg": "", "Cdd": "", "Css": "", "fT": "", "L2,3 (µm)": pk_v["L23"] * 1e6, "L4,5 (µm)": pk_v["L45"] * 1e6, "fp2/fu1": pk_v["ratio"], "ID1 (µA)": o_v["ID1"] * 1e6,
               "noise in ngspice (µV)": v * 1e6, "ID1 at 400 µV (µA)": corrected}
        if roles:
            rf_device = cand.flavours[roles[0]]
            row.update({"Cgg": f"{100 * flavour_change(roles[0], rf_device, 'CGG_W'):+.0f} %", "Cdd": f"{100 * flavour_change(roles[0], rf_device, 'CDD_W'):+.0f} %",
                        "Css": f"{100 * flavour_change(roles[0], rf_device, 'CSS_W'):+.0f} %", "fT": f"{100 * flavour_change(roles[0], rf_device, 'GM_CGG'):+.0f} %"})
        row["verdict"] = (f"{100 * (o_v['ID1'] / ref - 1):+.1f} % current in the analysis, {100 * (corrected / ref_corr - 1):+.1f} % at the specified noise in ngspice")
        name = f"RF layout of {roles[0]} only ({cand.flavours[roles[0]].removeprefix('sg13_')})" if roles else "RF layout of all five"
        per_role[name] = row
        swaps[roles[0] if roles else "all"] = {"row": row, "pick": pk_v, "opt": o_v, "corrected": corrected, "noise": v, "cfg": cand, "design": cv["design"]}
    rep.candidates(per_role, "all devices standard", digits=4,
                   caption=("Standard or RF layout, role by role (n-channel input pair, p-channel M2 and M3, n-channel M4 and M5; M1 is the input pair, M2 and M5 the current sources, M3 and M4 the cascodes). "
                            "Each row replaces the device of one role by its RF variant and runs the whole flow of Examples 6.4 to 6.6 again. The first four columns are what the RF model changes at that device's operating "
                            "point (gate, drain and source capacitance per width, transit frequency), relative to the standard device. The current of the flow is at the noise that the small-signal analysis gives; "
                            "the last two columns simulate that design's noise in ngspice and scale the current as 1/noise² to the specified 400 µV (the tables hold the noise of the model's channel, not that of the RF layout's extra parasitics)."))
    corrected_all = {role: v["corrected"] for role, v in swaps.items()}
    best_swap = min(corrected_all, key=corrected_all.get)
    saving = {role: 100 * (v["opt"]["ID1"] / ref - 1) for role, v in swaps.items()}
    gain_swap = {role: 100 * (corr / ref_corr - 1) for role, corr in corrected_all.items()}
    paper_best = min(saving, key=saving.get)
    cdd_changes = [float(v["row"]["Cdd"].split()[0]) for role, v in swaps.items() if role != "all"]
    css3 = float(swaps["M3"]["row"]["Css"].split()[0])
    ft3 = float(swaps["M3"]["row"]["fT"].split()[0])
    assert gain_swap[best_swap] > -1.5, "an RF swap would now be adopted: rewrite the choice"
    src_rf = fc.simulate_noise_sources("ex6_04_rf_src", swaps[paper_best]["cfg"], swaps[paper_best]["design"])
    rf_extra = {name: v for (role, name), v in src_rf["by_source"].items() if name.startswith("r") and v > 0}
    rf_extra_names = ", ".join(sorted(rf_extra))
    rf_extra_share = 100 * sum(v**2 for v in rf_extra.values()) / src_rf["total"] ** 2
    rep.text(f"""
        **Standard or RF.** The pole sits at fp2 = {eng(pick['fp2'], 'Hz')}, {pick['ratio']:.1f} times fu1 = {eng(s.fu1, 'Hz')}, and fu1 is {100 * s.fu1 / pick['fT3']:.0f} % of fT3 = {eng(pick['fT3'], 'Hz')}, so RF variants are
        candidates. In the models of the RF layout the source capacitance Css of M3 is {abs(css3):.0f} % smaller (fT +{ft3:.0f} %), but the drain capacitance Cdd per width is {min(cdd_changes):.0f} to {max(cdd_changes):.0f} % larger at
        every role, which adds to the self-loading of the output (M3, M4) and to the load of the fold node (M1, M2). In the analysis alone the RF layout of {paper_best} would save {-saving[paper_best]:.1f} % of the current (the other swaps change it by
        {min(v for r, v in saving.items() if r != paper_best):+.1f} to {max(saving.values()):+.1f} %). But the tables hold the quantities of the PSP device, and the RF layout's model has resistors of its own that they do not carry ({rf_extra_names}: their noise is
        {rf_extra_share:.1f} % of the noise power of that design): in ngspice the design has {swaps[paper_best]['noise'] * 1e6:.0f} µV, {100 * (swaps[paper_best]['noise'] / v_std - 1):+.1f} % against the standard design's {v_std * 1e6:.1f} µV, and the current that meets {s.vod_noise * 1e6:g} µV is
        {swaps[paper_best]['corrected']:.1f} µA against {ref_corr:.1f} µA ({gain_swap[paper_best]:+.1f} %): the gain is gone. At the specified noise no swap costs less current than the standard devices
        ({min(gain_swap.values()):+.1f} to {max(gain_swap.values()):+.1f} % over them, all five RF {gain_swap['all']:+.1f} %), and the standard device is the model of the layout one would draw, so **M1: LV n-channel; M2, M3: LV p-channel; M4, M5: LV n-channel,
        all standard layout.** Example 6.6 repeats the comparison with the same ngspice measures (loop gain, settling, noise) and chooses the tail source.
    """)

    fig, (ax1, ax2) = figure(1, 2, size=(8.6, 3.6))
    Lg = np.geomspace(0.13e-6, 5e-6, 60)
    for mos, name, style in ((nch, "n-channel", "-"), (pch, "p-channel", "--")):
        gain = mos.lookup("GM_GDS", GM_ID=g_cas, L=Lg, VDS=0.4, VSB=0.2)
        ft = mos.lookup("GM_CGG", GM_ID=g_cas, L=Lg, VDS=0.4, VSB=0.2) / (2 * math.pi)
        ax1.loglog(Lg * 1e6, gain, style, label=name)
        ax2.loglog(Lg * 1e6, ft / 1e9, style, label=name)
    ax2.axhline(s.fu1 / 1e9, color="0.4", linestyle=":", linewidth=1)
    ax2.text(0.14, s.fu1 / 1e9 * 1.15, "fu1", color="0.3", fontsize=8)
    ax1.set_xlabel("L (µm)")
    ax2.set_xlabel("L (µm)")
    ax1.set_ylabel(r"$g_m/g_{ds}$")
    ax2.set_ylabel(r"$f_T$ (GHz)")
    ax1.legend()
    fc.plain_ticks(ax1, "x", [0.15, 0.2, 0.3, 0.5, 1, 2, 3, 5])
    fc.plain_ticks(ax2, "x", [0.15, 0.2, 0.3, 0.5, 1, 2, 3, 5])
    fc.plain_ticks(ax1, "y", [15, 20, 30, 50, 100, 200, 300])
    fc.plain_ticks(ax2, "y", [0.03, 0.1, 0.3, 1, 3, 10])
    rep.figure(fig, "polarity", f"Intrinsic gain and transit frequency of the LV devices at gm/ID = {g_cas:g} S/A, VDS = 0.4 V, VSB = 0.2 V (the bias of M3 and M4): the p-channel device has the higher gain, "
                                f"the n-channel device the higher fT.")

    # ---- design: the inversion level -------------------------------------------------------------------------------
    rep.heading("Design")
    gm_rows = []
    gm_picks = {}
    for g in GM_ID_SCAN:
        sg = dataclasses.replace(s0, gm_id_cas=float(g))
        _, pk, _ = fc.stack_choice(cfg, sg, L1)
        gm_picks[g] = pk
        _, p_pick, _ = fc.stack_choice(P_INPUT, sg, L1)
        vdsat = max(float(cfg.look(r, "VDSAT", GM_ID=float(g), L=pk["L23"] if r in ("M2", "M3") else pk["L45"])) for r in fc.ROLES)
        gm_rows.append([g, vdsat, 1e3 * (cfg.v_cas - vdsat), pk["L23"] * 1e6, pk["L45"] * 1e6, pk["L0"], pk["ratio"],
                        pk["ID1"] * 1e6 if np.isfinite(pk["ID1"]) else float("nan"), "yes" if pk["rule"] == "meets both" else "no",
                        p_pick["ratio"], p_pick["ID1"] * 1e6, "yes" if p_pick["rule"] == "meets both" else "no"])
    p_meets = [row for row in gm_rows if row[11] == "yes"]
    p_cheapest = min(p_meets, key=lambda row: row[10]) if p_meets else None
    p_vs_n = min(row[10] / row[7] for row in p_meets) if p_meets else float("nan")
    rep.text(f"""
        **Inversion level.** The devices of each stack have {cfg.v_cas:g} V of VDS at the ends of the swing, so VDSAT must stay below it with a margin; a lower gm/ID raises the
        transit frequency of M3 (the pole) but needs a longer channel for the same loop gain and, below about 11 S/A, leaves too little room. The table repeats the length scan of this section for
        other inversion levels of all four devices (n-channel input pair) and, for the p-channel input pair, gives the best pole ratio at L0 ≈ {s.L0_target:g} that each common inversion level reaches, with the current of that design.
    """)
    rep.table(["gm/ID (S/A)", "largest VDSAT (V)", f"margin to {cfg.v_cas:g} V (mV)", "L2,3 (µm)", "L4,5 (µm)", "L0 (exact)", "fp2/fu1", "ID1 (µA)", "meets both limits",
               "p-input: best fp2/fu1", "p-input: ID1 (µA)", "p-input meets both"], gm_rows,
              caption=(f"Output branch at other inversion levels: the pair of lengths that the least current picks among the ones that satisfy L0 ≥ {s.L0_target:g} and fp2/fu1 ≥ {s.ratio_min:g} "
                       f"(the pair with the best pole ratio at L0 ≈ {s.L0_target:g} where none does), for the n-input circuit and, in the last three columns, for the p-input circuit (same flow, current at the specified noise)."),
              digits=4, align="rrrrrrrrlrrl")
    enough = [row for row in gm_rows if row[8] == "yes" and row[2] >= 0.15 * 1e3 * cfg.v_cas]  # levels that keep 15 % of VDS as margin
    best_g = min(enough, key=lambda row: row[7])
    if p_cheapest is None:
        p_text = "The p-channel input pair meets both limits at no level."
    else:
        assert p_vs_n > 1, "the p-input would win at some level: rewrite the polarity choice"
        where = (f"only at {p_cheapest[0]:g} S/A, with {eng(p_cheapest[10] * 1e-6, 'A')}" if len(p_meets) == 1
                 else f"at {', '.join(f'{row[0]:g}' for row in p_meets)} S/A, its least current being {eng(p_cheapest[10] * 1e-6, 'A')} at {p_cheapest[0]:g} S/A")
        p_text = (f"The p-channel input pair meets both limits {where}: {100 * (p_cheapest[10] / (ref * 1e6) - 1):+.0f} % against the chosen design and at least {100 * (p_vs_n - 1):.0f} % more than the n-channel circuit at the same level, "
                  f"so the polarity does not change.")
    margin_15 = 1e3 * (cfg.v_cas - max(float(cfg.look(r, 'VDSAT', GM_ID=g_cas, L=pick['L23'] if r in ('M2', 'M3') else pick['L45'])) for r in fc.ROLES))
    rep.text(f"""
        The current falls with the inversion level of the stack: M2 and M5 are the current sources whose noise the input pair's transconductance has to outweigh, and at a lower gm/ID they have less of it. It would be {eng(best_g[7] * 1e-6, 'A')} at {best_g[0]:g} S/A
        ({100 * (best_g[7] * 1e-6 / ref - 1):+.0f} % against {eng(ref, 'A')} at {g_cas:g} S/A), the lowest level that keeps 15 % of the {cfg.v_cas:g} V of VDS as margin ({best_g[2]:.0f} mV), and the headroom is gone near {GM_ID_SCAN[int(np.argmax([row[2] < 0 for row in gm_rows]))]:g} S/A.
        The book picks {g_cas:g} S/A as a compromise that leaves margin and says that the level can only be lowered at the cost of that margin: it is kept here, with {margin_15:.0f} mV of headroom at the ends of the swing, and the table shows what a lower level
        would trade for current. {p_text}
    """)

    # ---- design: the lengths ----------------------------------------------------------------------------------------
    Lf23 = np.geomspace(0.13e-6, 1.0e-6, 50)
    Lf45 = np.geomspace(0.13e-6, 3e-6, 60)
    fine = fc.length_scan(cfg, s, Lf23, Lf45, L1, gm_id1=opt["gm_id1"])
    literal = fc.length_scan(cfg, s, Lf23, Lf45, L1, gm_id1=opt["gm_id1"], kappa=fc.BOOK_KAPPA)
    fig, ax = figure(size=(6.2, 4.6))
    levels = [10, 20, 30, 40, 60, 80, 100, 150]
    cs = ax.contour(Lf23 * 1e6, Lf45 * 1e6, fine["L0"].T, levels=levels, colors="k", linewidths=0.9)
    ax.clabel(cs, fmt="%d", fontsize=8)
    ax.contour(Lf23 * 1e6, Lf45 * 1e6, fine["L0"].T, levels=[s.L0_target], colors="k", linewidths=2.2)
    ax.plot([], [], "-", color="k", linewidth=2.2, label=f"L0 = {s.L0_target:g}, small-signal analysis")
    ax.contour(Lf23 * 1e6, Lf45 * 1e6, literal["L0_652"].T, levels=[s.L0_min], colors="#c55a11", linestyles="--", linewidths=1.2)
    ax.plot([], [], "--", color="#c55a11", label=f"L0 = {s.L0_min:g}, (6.52) with κ = {fc.BOOK_KAPPA:g}")
    ax.plot(pick["L23"] * 1e6, pick["L45"] * 1e6, "k+", markersize=12, markeredgewidth=2.2, label="chosen")
    ax.plot(c_tab["pick"]["L23"] * 1e6, c_tab["pick"]["L45"] * 1e6, "o", color="#1f4e79", markerfacecolor="none", markersize=8, markeredgewidth=1.6, label="closed forms, κ from the tables")
    ax.plot(c_lit["pick"]["L23"] * 1e6, c_lit["pick"]["L45"] * 1e6, "x", color="#c55a11", markersize=9, markeredgewidth=1.8, label=f"closed forms, κ = {fc.BOOK_KAPPA:g}")
    limit_exact = float(Lf23[np.nonzero(fine["ratio"][:, 0] >= s.ratio_min)[0][-1]])
    limit_book = float(Lf23[np.nonzero(fine["ratio_book"][:, 0] >= s.ratio_min)[0][-1]])
    ax.axvline(limit_exact * 1e6, color="#1f4e79", linestyle=":", linewidth=1.2)
    ax.axvline(limit_book * 1e6, color="#1f4e79", linestyle="-.", linewidth=1.0)
    ax.text(limit_exact * 1e6 * 1.03, 0.14, f"fp2/fu1 < {s.ratio_min:g}\nto the right\n(analysis)", color="#1f4e79", fontsize=7, ha="left", va="bottom")
    ax.text(limit_book * 1e6 * 0.97, 2.8, "(6.38)", color="#1f4e79", fontsize=7, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$L_{2,3}$ (µm)")
    ax.set_ylabel(r"$L_{4,5}$ (µm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7, frameon=False)
    fc.plain_ticks(ax, "x", [0.15, 0.2, 0.3, 0.4, 0.6, 1.0])
    fc.plain_ticks(ax, "y", [0.15, 0.2, 0.3, 0.5, 1, 2, 3])
    rep.figure(fig, "l0", f"Cf. the book's Figure 6.17: low-frequency loop gain of the n-input folded cascode from the small-signal analysis (thin lines; the thick one is the target {s.L0_target:g}) against the lengths of the p-channel pair (M2, M3) "
                          f"and the n-channel pair (M4, M5), gm/ID = {g_cas:g} S/A, with the input pair of Example 6.5 at {opt['gm_id1']:.1f} S/A. The plus is the chosen design; the dashed line is the book's L0 = {s.L0_min:g} contour (6.52) with κ = {fc.BOOK_KAPPA:g}. "
                          f"The dotted line is the longest L2,3 whose pole stays {s.ratio_min:g} times above fu1 (analysis), the dash-dotted line the same by (6.38) with Cdd1 = Cdd2. The circle and the cross are the pairs that the closed forms of the book pick (κ from the tables, κ = {fc.BOOK_KAPPA:g}).")

    fig, ax = figure(size=(6.2, 3.6))
    sel = Lf23 <= 1.0e-6
    ax.loglog(Lf23[sel] * 1e6, fine["fp2"][sel] / 1e9, "-", label="fp2, analysis (all conductances, actual Cdd1)")
    ax.loglog(Lf23[sel] * 1e6, fine["fp2_book"][sel] / 1e9, "-.", label="fp2, (6.38) with Cdd1 = Cdd2")
    ax.loglog(Lf23[sel] * 1e6, fine["fT3"][sel] / 1e9, "--", label="fT of M3")
    ax.axhline(s.fu1 / 1e9, color="0.4", linestyle=":", linewidth=1)
    ax.axhline(s.ratio_min * s.fu1 / 1e9, color="#c55a11", linestyle="-.", linewidth=1)
    ax.text(0.14, s.fu1 / 1e9 * 1.1, "fu1", fontsize=8, color="0.3")
    ax.text(0.14, s.ratio_min * s.fu1 / 1e9 * 1.1, f"{s.ratio_min:g} fu1", fontsize=8, color="#c55a11")
    ax.plot(pick["L23"] * 1e6, pick["fp2"] / 1e9, "ko", markerfacecolor="none", markersize=8)
    ax.set_xlabel(r"$L_{2,3}$ (µm)")
    ax.set_ylabel("frequency (GHz)")
    ax.legend(loc="upper right", fontsize=8)
    fc.plain_ticks(ax, "x", [0.15, 0.2, 0.3, 0.4, 0.6, 1.0])
    fc.plain_ticks(ax, "y", [0.2, 0.3, 0.5, 1, 2, 3, 5])
    rep.figure(fig, "pole", f"Non-dominant pole of the fold node against the length of M2 and M3, gm/ID = {g_cas:g} S/A: the analysis with the input pair of Example 6.5, the closed form (6.38) with Cdd1 = Cdd2 that the book uses before M1 is sized, "
                            f"and the transit frequency of M3. The circle marks the chosen length; the pole may not fall below {s.ratio_min:g} fu1.")

    # ---- design: the result against the book's, and the flows -----------------------------------------------------------------
    _gm_id_cas, Lcas = c["gm_id_cas"], c["Lcas"]
    b = {r: fc.branch(cfg, r, g_cas, Lcas[r]) for r in fc.ROLES}
    pm = float(fc.pole_ratio_metrics(p["ratio"])[2])
    book_fp2 = fc.fp2_638(g_cas, b["M2"], b["M3"])
    rows = [
        ["gm/ID of M2 to M5 (S/A)", g_cas, BOOK["gm_id"]],
        ["L2,3 (µm)", pick["L23"] * 1e6, BOOK["L"] * 1e6],
        ["L4,5 (µm)", pick["L45"] * 1e6, BOOK["L"] * 1e6],
        ["L0, small-signal analysis", p["L0"], float("nan")],
        ["L0, (6.52) with the actual β and κ", p["L0_652"], float("nan")],
        ["fp2 (GHz), small-signal analysis", p["fp2"] / 1e9, BOOK["fp2"] / 1e9],
        ["fp2 (GHz), (6.38) with Cdd1 = Cdd2", book_fp2 / 1e9, BOOK["fp2"] / 1e9],
        ["fT3 (GHz)", float(b["M3"]["fT"]) / 1e9, BOOK["fT3"] / 1e9],
        ["fp2/fT3 (analysis)", p["fp2"] / float(b["M3"]["fT"]), BOOK["fp2"] / BOOK["fT3"]],
        ["fp2/fu1 (fu1 = 220 MHz), analysis", p["ratio"], 6.6],
        ["phase margin of the two-pole loop (Table 6.4) (°)", pm, 81.0],
        ["VDSAT of M2 to M5 at their bias (V)", f"{min(float(b[r]['vdsat']) for r in fc.ROLES):.3f} to {max(float(b[r]['vdsat']) for r in fc.ROLES):.3f}", "< 0.2"],
        ["gm/gds of M2, M3, M4, M5", ", ".join(f"{float(b[r]['gm_gds']):.0f}" for r in fc.ROLES), float("nan")],
    ]
    rep.table(["Quantity", "This design", "Book (65 nm)"], rows, caption="The sized output branch against the book's.", digits=4, align="lrr")
    flow_rows = []
    for label, cx in (("small-signal analysis (this design)", c), ("closed forms (6.52), (6.38), κ from the tables", c_tab), (f"closed forms (6.52), (6.38), κ = {fc.BOOK_KAPPA:g}", c_lit)):
        px = fc.predict(cx["cfg"], cx["spec"], cx["design"])
        fs = cx["pick"]["first_scan"]
        flow_rows.append([label, cx["pick"]["L23"] * 1e6, cx["pick"]["L45"] * 1e6, cx["opt"]["ID1"] * 1e6, fs["L0"] if cx["flow"] == "exact" else fs["L0_652"], px["L0"], px["ratio"], px["fp2_638"] / px["fu1"]])
    rep.table(["Flow", "L2,3 (µm)", "L4,5 (µm)", "ID1 (µA)", "L0 the flow used", "L0, analysis of the design", "fp2/fu1, analysis", "fp2/fu1, (6.38)"], flow_rows,
              caption=(f"The same specification sized with the analysis and with the book's closed forms: the closed forms read the lengths off L0 by (6.52) with the first-pass κ and β = {fc.FIRST_PASS_BETA:g} βmax and the pole by (6.38) with Cdd1 = Cdd2. "
                       f"Every design is then sized by Examples 6.5 and 6.6's flow at the specified noise; the last two columns evaluate the finished design."),
              digits=4, align="lrrrrrrr")
    first = pick["first_scan"]
    scan_main = results[cfg.label][1]
    both = (scan_main["L0"] >= s.L0_target) & (scan_main["ratio"] >= s.ratio_min) & np.isfinite(scan_main["ID1"])
    ID1_both, nu_both = scan_main["ID1"][both], scan_main["nu"][both]
    nu_note = f"ν = {float(np.min(nu_both)):.2f} to {float(np.max(nu_both)):.2f}; the design curve is scaled by it"
    rep.text(f"""
        **Design.** The pair that the flow picks is L2,3 = {eng(pick['L23'], 'm')} and L4,5 = {eng(pick['L45'], 'm')}, with L0 = {p['L0']:.1f} and fp2 = {eng(p['fp2'], 'Hz')} ({p['ratio']:.1f} fu1, {pm:.0f}° of phase margin from the two-pole loop of Table 6.4). The loop-gain
        target is binding (the plus sits on its thick line in Figure 6.4-2) and the pole is not: lengths beyond L0 = {s.L0_target:g} only add gate capacitance, and the pole limit would allow L2,3 up to {eng(limit_exact, 'm')}. Over the {int(both.sum())} pairs of the scan that meet both limits the current spans {eng(float(np.min(ID1_both)), 'A')} to {eng(float(np.max(ID1_both)), 'A')}, and the factor between the noise that the analysis gives and (6.53)'s ({nu_note}) differs
        from pair to pair, so the ranking among them is that of the current at the noise the analysis gives. The design-time estimate of the first pass
        (input pair assumed at {fc.FIRST_PASS_GM_ID1:g} S/A) gave L0 = {first['L0']:.1f} and fp2 = {eng(first['fp2'], 'Hz')} for the pair it picked ({eng(first['L23'], 'm')}, {eng(first['L45'], 'm')}); the repeat with the input pair of Example 6.5 ({opt['gm_id1']:.1f} S/A) found the same pair.
        The book's closed forms (6.52) and (6.38) put the pair elsewhere ({eng(c_tab['pick']['L23'], 'm')} and {eng(c_tab['pick']['L45'], 'm')} with κ from the tables, {eng(c_lit['pick']['L23'], 'm')} and {eng(c_lit['pick']['L45'], 'm')} with the book's κ = {fc.BOOK_KAPPA:g}, which it assumes because its devices have an intrinsic gain of about 10):
        (6.52) is {100 * (1 - p['L0_652'] / p['L0']):.0f} % below the analysis at the chosen pair, and (6.38) with Cdd1 = Cdd2 is {100 * (1 - book_fp2 / p['fp2']):.0f} % below. Their designs need {100 * (c_tab['opt']['ID1'] / ref - 1):+.0f} % and {100 * (c_lit['opt']['ID1'] / ref - 1):+.0f} % current.
    """)

    # ---- ngspice ---------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    op, fold = stack_check(cfg, d)
    dv = p["devices"]
    gmm = lambda role: op[f"{role.lower()}a_gm"]
    z0_pred = 1 / (dv["M3"]["gm"] + dv["M3"]["gmb"] + dv["M3"]["gds"] + dv["M1"]["gds"] + dv["M2"]["gds"])
    rep.text(f"""
        The book does not simulate this step; the stack is checked here in the OTA that Examples 6.5 and 6.6 size around it (input pair of L = {eng(L1, 'm')} at {eng(opt['ID1'], 'A')}, ideal tail source and common-mode feedback, see
        Example 6.6): operating point of M2 to M5 against the lookups, and the pole of the fold node with both outputs held at AC ground by a 1 F capacitor, found as the −3 dB corner of the node's impedance to a test current.
    """)
    rows = []
    for role in ("M2", "M3", "M4", "M5"):
        rows.append((f"{role}: gm/gds", dv[role]["gm"] / dv[role]["gds"], gmm(role) / op[f"{role.lower()}a_gds"]))
    for role in ("M2", "M3", "M4", "M5"):
        rows.append((f"{role}: VGS (V)", dv[role]["vgs"], op[f"{role.lower()}a_vgs"]))
    rows += [
        ("M3: gmb/gm", dv["M3"]["gmb"] / dv["M3"]["gm"], op["m3a_gmb"] / op["m3a_gm"]),
        ("M3: fT = gm/(2π Cgg) (GHz)", dv["M3"]["fT"] / 1e9, op["m3a_gm"] / (2 * math.pi * op["m3a_cgg"]) / 1e9),
        ("Cdd of M2 (fF)", dv["M2"]["cdd"] * 1e15, op["m2a_cdd"] * 1e15),
        ("Css of M3 (fF)", dv["M3"]["css"] * 1e15, op["m3a_css"] * 1e15),
        ("Cdd of M1 (fF)", dv["M1"]["cdd"] * 1e15, op["m1a_cdd"] * 1e15),
        ("impedance at the fold node, DC: 1/(gm3 + gmb3 + gds3 + gds1 + gds2) (Ω)", z0_pred, fold["z0"]),
        ("fp2 (GHz): small-signal analysis of the sized circuit", p["fp2"] / 1e9, fold["f_pole"] / 1e9),
        ("fp2 (GHz): the flow's first-pass estimate, before M1 was sized (input pair at 20 S/A)", first["fp2"] / 1e9, fold["f_pole"] / 1e9),
    ]
    rep.compare(rows, caption="Operating point of the output branch and its pole: lookups against ngspice.")
    rep.book_formula([
        ("fp2 (GHz): (6.38) with the actual Cdd1 and Cdd2", p["fp2_638"] / 1e9, fold["f_pole"] / 1e9),
        ("fp2 (GHz): (6.38) with Cdd1 = Cdd2, the estimate that the book makes before M1 exists", book_fp2 / 1e9, fold["f_pole"] / 1e9),
    ], caption="The book's closed form for the pole of the fold node, (6.38), against the pole in ngspice.")
    rep.text(f"""
        The lookups reproduce the operating point of the stack to a fraction of a percent, and the analysis puts the pole of the fold node within {abs(100 * (fold['f_pole'] / p['fp2'] - 1)):.1f} % of ngspice's, with the first-pass estimate of the flow
        (made before M1 is sized, with the input pair at its assumed inversion level) {abs(100 * (fold['f_pole'] / first['fp2'] - 1)):.1f} % from it. The book's (6.38) is {100 * (fold['f_pole'] / p['fp2_638'] - 1):+.0f} % from the simulated pole with the actual capacitances:
        it takes the node's conductance as gm3 + gmb3 and leaves out gds1, gds2 and gds3, which add {100 * (1 / (1 - (dv['M1']['gds'] + dv['M2']['gds'] + dv['M3']['gds']) / (dv['M3']['gm'] + dv['M3']['gmb'] + dv['M1']['gds'] + dv['M2']['gds'] + dv['M3']['gds']) ) - 1):.0f} % to it
        in these devices (gm/gds of M1, M2 and M3 are {dv['M1']['gm'] / dv['M1']['gds']:.0f}, {dv['M2']['gm'] / dv['M2']['gds']:.0f} and {dv['M3']['gm'] / dv['M3']['gds']:.0f} at the lengths that the pole asks for). With the book's own assumption Cdd1 = Cdd2 it is {100 * (fold['f_pole'] / book_fp2 - 1):+.0f} % off: the drain capacitance of M1 ({eng(dv['M1']['cdd'], 'F')}) is smaller than that of M2 ({eng(dv['M2']['cdd'], 'F')}),
        so the estimate is on the safe side.
    """)

    fig, ax = figure(size=(6.2, 3.4))
    ax.semilogx(fold["f"] / 1e6, 20 * np.log10(fold["z"] / fold["z0"]), label="ngspice")
    fz = fold["f"]
    ax.semilogx(fz / 1e6, -10 * np.log10(1 + (fz / p["fp2"]) ** 2), "--", label=f"analysis: fp2 = {p['fp2'] / 1e9:.2f} GHz")
    ax.semilogx(fz / 1e6, -10 * np.log10(1 + (fz / p["fp2_638"]) ** 2), ":", label=f"(6.38): fp2 = {p['fp2_638'] / 1e9:.2f} GHz")
    ax.axhline(-3, color="0.5", linewidth=0.8)
    ax.set_xlim(10, 1e5)
    ax.set_ylim(-30, 3)
    ax.set_xlabel("frequency (MHz)")
    ax.set_ylabel("|Z at the fold node| (dB re DC)")
    ax.legend(loc="lower left")
    rep.figure(fig, "fold", "Impedance at the fold node with the outputs at AC ground, from ngspice, against the single pole of the analysis and of the book's (6.38) with the actual capacitances.")

    # ---- what differs ----------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        "The input pair is n-channel, M2 and M3 are p-channel and M4 and M5 n-channel (the book's circuit mirrored). The book's polarity cannot meet L0 and the pole limit in IHP's LV devices, whose n-channel transistor has a low output resistance.",
        f"The lengths are L2,3 = {eng(pick['L23'], 'm')} and L4,5 = {eng(pick['L45'], 'm')} instead of {eng(BOOK['L'], 'm')} for all four, and fp2 is {eng(p['fp2'], 'Hz')} instead of {eng(BOOK['fp2'], 'Hz')}: the p-channel device that sets the pole is slower than the book's n-channel one at a given length.",
        f"L0 and the pole come from the small-signal analysis of the stack with the input pair in it, not from (6.52) with κ = {BOOK['kappa']:g} and β = {BOOK['beta_rel']:g} βmax and (6.38) with Cdd1 = Cdd2: they are {100 * (1 - p['L0_652'] / p['L0']):.0f} % and {100 * (1 - book_fp2 / p['fp2']):.0f} % low here. β and gm/ID = {g_cas:g} S/A are otherwise the book's.",
        f"The inversion level is the book's, {g_cas:g} S/A; the margin of VDSAT below the {cfg.v_cas:g} V of VDS is {margin_15:.0f} mV or more.",
        "No erratum of the book touches this example (the corrected equations (6.58) and (6.34) to (6.37) belong to the slewing analysis).",
    ])

    rep.value("polarity", "n-input")
    rep.value("gm_id_cas", g_cas, "S/A")
    rep.value("L23", pick["L23"], "m")
    rep.value("L45", pick["L45"], "m")
    rep.value("L0_analysis", p["L0"])
    rep.value("L0_652", p["L0_652"])
    rep.value("fp2_analysis", p["fp2"], "Hz")
    rep.value("fp2_638", p["fp2_638"], "Hz")
    rep.value("fp2_over_fu1", p["ratio"])
    rep.value("fp2_sim", fold["f_pole"], "Hz")
    rep.value("L45_closed_forms", c_tab["pick"]["L45"], "m")
    rep.value("L45_closed_forms_book_kappa", c_lit["pick"]["L45"], "m")
    rep.summary("folded-cascode output branch (M2 to M5)",
                f"n-input; M2, M3 p-channel L = {eng(pick['L23'], 'm')}, M4, M5 n-channel L = {eng(pick['L45'], 'm')}, gm/ID = {g_cas:g} S/A; "
                f"L0 {p['L0']:.0f} (> {s.L0_min:g}), fp2 {eng(fold['f_pole'], 'Hz')} simulated ({eng(p['fp2'], 'Hz')} analysis, {eng(book_fp2, 'Hz')} by (6.38))",
                devices=["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.save()


if __name__ == "__main__":
    main()
