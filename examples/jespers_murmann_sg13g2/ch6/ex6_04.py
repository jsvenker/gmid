"""Example 6.4: sizing of the folded-cascode output branch (Figure 6.17).

Book: pick the inversion levels and the channel lengths of M2 to M5 of the folded-cascode OTA of Figure 6.15 so that the
output can swing 0.8 V peak to peak on 1.2 V with a low-frequency loop gain L0 > 50 at G = CS/CF = 2, and estimate the
non-dominant pole. (65 nm: gm/ID = 15 S/A for all four, L2,3 = L4,5 = 0.4 um, fp2 = 1.45 GHz, fT3 = 1.96 GHz.)
"""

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


def scan_pick(c, s, with_current=True, kappa=None, L1=None):
    """The length scan of a configuration (L2 = L3 and L4 = L5 over the tables' lengths, input pair of length L1: the
    shortest one unless given) and the pair of lengths that the book's requirements and the current pick."""
    lengths = fc.length_grid(c)
    L1 = float(c.device("M1").L[0]) if L1 is None else L1
    scan = fc.length_scan(c, s, lengths, lengths, L1, kappa=kappa, with_current=with_current)
    return scan, fc.pick_lengths(scan, s)


def main():
    rep = Report("6.4", "Sizing of the folded-cascode output branch", pages="348-351")
    s = fc.Spec()
    cfg = fc.CHOSEN
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    g_cas = s.gm_id_cas
    c = fc.choose(cfg, s)  # the whole chain of Examples 6.4 to 6.6 for the chosen configuration

    # ---- the candidates: polarity, standard and RF devices, and the 3.3 V devices for information -------------------
    results = {}
    for cand in fc.configs("lv", rf=True) + fc.configs("hv", rf=False):
        results[cand.label] = (cand, *scan_pick(cand, s, L1=c["L1"] if cand.vdd == 1.2 else None))
    chosen_pick = results[cfg.label][2]
    std_best = chosen_pick
    n_rows = [r for r in results.values() if r[0].n_input and r[0].vdd == 1.2]
    p_rows = [r for r in results.values() if not r[0].n_input and r[0].vdd == 1.2]
    p_std = results[P_INPUT.label]
    p_best = max(p_rows, key=lambda r: r[2]["ratio"])
    p_ratios = [r[2]["ratio"] for r in p_rows]
    hv_n = next(r for r in results.values() if r[0].vdd != 1.2 and r[0].n_input)
    hv_p = next(r for r in results.values() if r[0].vdd != 1.2 and not r[0].n_input)
    ts_at_four = math.log(1 / s.ed) / (2 * math.pi * (p_best[2]["fp2"] / s.ratio_min))
    ref = chosen_pick["ID1"]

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

    # ---- device choice ---------------------------------------------------------------------------------------------
    rep.heading("Device choice")

    def describe(cand, pick):
        meets = pick["rule"] == "meets both"
        ratio_text = f"{pick['ratio']:.2f}"
        current = pick["ID1"]
        row = {"L2,3 (µm)": pick["L23"] * 1e6, "L4,5 (µm)": pick["L45"] * 1e6, "κ (first pass)": pick["kappa"], "L0 (6.52)": pick["L0"],
               "fp2 (GHz)": pick["fp2"] / 1e9, "fp2/fu1": pick["ratio"]}
        if cand.label == cfg.label:
            row["ID1 (µA)"] = current * 1e6
            row["verdict"] = "least current of the designs that meet L0 and the pole limit"
        elif cand.vdd != 1.2:
            if not np.isfinite(current) and pick["ratio"] >= s.ratio_min:
                current = fc.edge_current(cand, s, pick)
                tail = (f"the stack meets both limits (fp2/fu1 = {ratio_text}), but the input pair's self-consistent designs end at the current "
                        f"shown ({current / ref:.1f} times the chosen design's), where their curve is still falling: there is no optimum")
            elif meets:
                tail = "meets both limits"
            else:
                tail = f"the best pole ratio among the pairs with L0 ≥ {s.L0_min:g} is {ratio_text}, below the limit of {s.ratio_min:g}"
            row["ID1 (µA)"] = current * 1e6
            row["verdict"] = f"needs a {cand.vdd:g} V supply (thick oxide); at that supply, with the same swing and VDS = {cand.v_cas:g} V: {tail}"
        elif meets:
            row["ID1 (µA)"] = current * 1e6
            row["verdict"] = f"{100 * (current / ref - 1):+.1f} % current"
        else:
            row["ID1 (µA)"] = float("nan")
            row["verdict"] = f"no length pair has L0 ≥ {s.L0_min:g} and fp2/fu1 ≥ {s.ratio_min:g}: the best pole ratio at L0 ≈ {s.L0_min:g} is {ratio_text}"
        return row

    rf_all_n = next(r for r in n_rows if all("_rf_" in name for name in r[0].flavours.values()))
    topology = {
        "n-input, standard devices (M1 / M2, M3 / M4, M5: lv_nmos / lv_pmos / lv_nmos)": describe(cfg, chosen_pick),
        "n-input, RF layout of every device": describe(rf_all_n[0], rf_all_n[2]),
        "p-input, standard devices (lv_pmos / lv_nmos / lv_pmos)": describe(P_INPUT, p_std[2]),
        f"p-input, the RF combination with the best pole ratio ({p_best[0].label.split(': ')[1]})": describe(p_best[0], p_best[2]),
        "n-input, 3.3 V devices (hv_nmos / hv_pmos / hv_nmos)": describe(hv_n[0], hv_n[2]),
        "p-input, 3.3 V devices (hv_pmos / hv_nmos / hv_pmos)": describe(hv_p[0], hv_p[2]),
    }
    topology[next(iter(topology))]["verdict"] = "least current of the designs that meet L0 and the pole limit"
    rep.candidates(topology, next(iter(topology)), digits=4,
                   caption=(f"Polarity and technology of the circuit, all at gm/ID = {g_cas:g} S/A: the lengths are the pair of the scan with L0 ≥ {s.L0_min:g} and fp2/fu1 ≥ {s.ratio_min:g} that needs the least current "
                            f"(Example 6.5's flow; the input pair has the length that Example 6.5 finds best, {eng(c['L1'], 'm')}, and the 3.3 V devices their shortest length), κ and β are the first-pass values "
                            f"({100 * fc.FIRST_PASS_BETA:g} % of βmax), L0 by (6.52). The 3.3 V devices are shown for information, at their own supply."))

    gn = float(nch.lookup("GM_GDS", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2))
    gp = float(pch.lookup("GM_GDS", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2))
    ftn = float(nch.lookup("GM_CGG", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2)) / (2 * math.pi)
    ftp = float(pch.lookup("GM_CGG", GM_ID=g_cas, L=BOOK["L"], VDS=0.4, VSB=0.2)) / (2 * math.pi)
    hv_edge = fc.edge_current(hv_p[0], s, hv_p[2])
    rep.text(f"""
        **Polarity.** The book's circuit has a p-channel input pair, n-channel M2 and M3 and p-channel M4 and M5. IHP's LV devices behave the other way round: at the same
        inversion level (gm/ID = {g_cas:g} S/A, L = {eng(BOOK['L'], 'm')}, VDS = 0.4 V) the p-channel transistor has gm/gds = {gp:.0f} and fT = {eng(ftp, 'Hz')}, the n-channel one only gm/gds = {gn:.0f}
        at fT = {eng(ftn, 'Hz')} (Figure 6.4-1). The n-channel devices of a stack therefore need a much longer channel for the same loop gain, and the devices M2 and M3 set the
        non-dominant pole. With the book's polarity (p-channel input pair, n-channel M2 and M3) no pair of lengths has L0 ≥ {s.L0_min:g} together with fp2/fu1 ≥ {s.ratio_min:g}: the best ratio at L0 ≈ {s.L0_min:g} is
        {p_std[2]['ratio']:.2f} with standard devices and {p_best[2]['ratio']:.2f} with the best RF combination (the eight p-input combinations give {min(p_ratios):.2f} to {max(p_ratios):.2f}),
        and the inversion-level table below shows what a different common inversion level of the stack does. A ratio of {s.ratio_min:g} would need ts of about {eng(ts_at_four, 's')} instead of {eng(s.ts, 's')}. **The OTA is therefore built with an n-channel input pair**, p-channel M2 and M3
        (short, fast: they define the pole) and n-channel M4 and M5 (long: they only have to deliver the loop gain). The book remarks that an n-channel input is an option; here it is the only one that meets the specification.
        The 3.3 V devices do not fit a 1.2 V supply. Evaluated at their own supply, the stack with an n-channel input reaches fp2/fu1 = {hv_n[2]['ratio']:.2f} at best, and the one with a p-channel input {hv_p[2]['ratio']:.1f}, but the p-channel input pair
        needs at least {eng(hv_edge, 'A')} ({hv_edge / ref:.1f} times the LV design's), so neither is a competitor.
    """)

    # per role: the RF variant of each device on its own
    base_flavour = {role: cfg.flavours[role] for role in fc.ALL_ROLES}
    gm_id_of = {"M1": c["opt"]["gm_id1"], **{r: g_cas for r in fc.ROLES}}
    length_of = {"M1": c["L1"], **{r: c["Lcas"][r] for r in fc.ROLES}}

    def flavour_change(role, rf_device, quantity):
        vds, vsb = cfg.bias(role)
        at = dict(GM_ID=gm_id_of[role], L=length_of[role], VDS=vds, VSB=vsb)
        return float(tech.device(rf_device).lookup(quantity, **at)) / float(tech.device(base_flavour[role]).lookup(quantity, **at)) - 1

    per_role = {"all devices standard": describe(cfg, chosen_pick)}
    per_role["all devices standard"].update({"Cgg": "", "Cdd": "", "Css": "", "fT": ""})
    swap_rows = {}
    for role in fc.ALL_ROLES:
        cand = cfg.rf(role)
        _, pick = scan_pick(cand, s, L1=c["L1"])
        rf_device = cand.flavours[role]
        row = {"Cgg": f"{100 * flavour_change(role, rf_device, 'CGG_W'):+.0f} %", "Cdd": f"{100 * flavour_change(role, rf_device, 'CDD_W'):+.0f} %",
               "Css": f"{100 * flavour_change(role, rf_device, 'CSS_W'):+.0f} %", "fT": f"{100 * flavour_change(role, rf_device, 'GM_CGG'):+.0f} %",
               "L2,3 (µm)": pick["L23"] * 1e6, "L4,5 (µm)": pick["L45"] * 1e6, "fp2/fu1": pick["ratio"], "ID1 (µA)": pick["ID1"] * 1e6}
        row["verdict"] = f"{100 * (pick['ID1'] / ref - 1):+.1f} % current" + (f", the pole rises to {pick['ratio']:.2f} fu1" if pick["ratio"] > chosen_pick["ratio"] * 1.001 else "")
        swap_rows[role] = (pick, row)
        per_role[f"RF layout of {role} only ({rf_device.removeprefix('sg13_')})"] = row
    all_rf = describe(rf_all_n[0], rf_all_n[2])
    per_role["RF layout of all five"] = {"Cgg": "", "Cdd": "", "Css": "", "fT": "", "L2,3 (µm)": all_rf["L2,3 (µm)"], "L4,5 (µm)": all_rf["L4,5 (µm)"], "fp2/fu1": all_rf["fp2/fu1"],
                                         "ID1 (µA)": all_rf["ID1 (µA)"], "verdict": all_rf["verdict"]}
    per_role = {key: {k: row.get(k, "") for k in ("Cgg", "Cdd", "Css", "fT", "L2,3 (µm)", "L4,5 (µm)", "fp2/fu1", "ID1 (µA)")} | {"verdict": row["verdict"]} for key, row in per_role.items()}
    rep.candidates(per_role, "all devices standard", digits=4,
                   caption=("Standard or RF layout, role by role (n-channel input pair, p-channel M2 and M3, n-channel M4 and M5; M1 is the input pair, M2 and M5 the current sources, M3 and M4 the cascodes). "
                            "Each row replaces the device of one role by its RF variant and repeats the length scan and the current of Example 6.5. The first four columns are what the RF model changes at that device's operating point "
                            "(gate, drain and source capacitance per width, transit frequency), relative to the standard device."))
    swaps = [(role, row) for role, (pick, row) in swap_rows.items()]
    cost = {role: 100 * (pick["ID1"] / ref - 1) for role, (pick, row) in swap_rows.items()}
    cdd_changes = [float(row["Cdd"].split()[0]) for _, row in swaps]
    css3 = float(swap_rows["M3"][1]["Css"].split()[0])
    ft3 = float(swap_rows["M3"][1]["fT"].split()[0])
    all_rf_cost = 100 * (rf_all_n[2]["ID1"] / ref - 1)
    ties = [role for role, v in cost.items() if abs(v) <= 0.05]
    paid = {role: v for role, v in cost.items() if abs(v) > 0.05}
    saving = {role: v for role, v in cost.items() if v < -0.05}
    verdict_swaps = (f"No swap saves current: the RF layout of {' and '.join(ties)} leaves it unchanged ({', '.join(f'{cost[r]:+.2f} %' for r in ties)}) and every other swap costs "
                     f"{min(paid.values()):+.1f} to {max(paid.values()):+.1f} %; the all-RF circuit costs {all_rf_cost:+.1f} %." if not saving else
                     f"The RF layout of {min(saving, key=saving.get)} saves {-min(saving.values()):.1f} % of the current.")
    rep.text(f"""
        **Standard or RF.** The pole sits at fp2 = {eng(std_best['fp2'], 'Hz')} and fu1 = {eng(s.fu1, 'Hz')} is {100 * s.fu1 / std_best['fT3']:.0f} % of fT3 = {eng(std_best['fT3'], 'Hz')}, so RF variants are
        candidates. In the models of the RF layout the source capacitance Css of M3 is {abs(css3):.0f} % smaller (fT +{ft3:.0f} %), but the drain capacitance Cdd per width is {min(cdd_changes):.0f} to {max(cdd_changes):.0f} % larger at
        every role, which adds to the self-loading of the output (M3, M4) and to the load of the fold node (M1, M2). {verdict_swaps} The RF layout of M3 does raise fp2/fu1 (to {swap_rows['M3'][0]['ratio']:.2f}), and the flow
        spends the gain on a longer M2, M3 ({eng(swap_rows['M3'][0]['L23'], 'm')}) and a shorter M4, M5 ({eng(swap_rows['M3'][0]['L45'], 'm')}) at the same current: the figure of merit, the least current, does not prefer it, and the standard device
        is the model of the layout one would draw, so **M1: LV n-channel; M2, M3: LV p-channel; M4, M5: LV n-channel, all standard layout.** Example 6.6 repeats the comparison in simulation and chooses the tail source.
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
    lengths = fc.length_grid(cfg)
    for g in GM_ID_SCAN:
        sg = fc.Spec(gm_id_cas=float(g))
        pick = fc.pick_lengths(fc.length_scan(cfg, sg, lengths, lengths, c["L1"]), sg)
        gm_picks[g] = pick
        p_pick = scan_pick(P_INPUT, sg, with_current=False)[1]
        vdsat = max(float(cfg.look(r, "VDSAT", GM_ID=float(g), L=pick["L23"] if r in ("M2", "M3") else pick["L45"])) for r in fc.ROLES)
        gm_rows.append([g, vdsat, 1e3 * (cfg.v_cas - vdsat), pick["L23"] * 1e6, pick["L45"] * 1e6, pick["L0"], pick["ratio"],
                        pick["ID1"] * 1e6 if np.isfinite(pick["ID1"]) else float("nan"), "yes" if pick["rule"] == "meets both" else "no", p_pick["ratio"]])
    p_over = max(row[-1] for row in gm_rows)
    g_over = GM_ID_SCAN[int(np.argmax([row[-1] for row in gm_rows]))]
    p_verdict = (f"the p-channel input stays below the limit of {s.ratio_min:g} at every level" if p_over < s.ratio_min
                 else f"the p-channel input reaches the limit of {s.ratio_min:g} at {g_over:g} S/A")
    rep.text(f"""
        **Inversion level.** The devices of each stack have {cfg.v_cas:g} V of VDS at the ends of the swing, so VDSAT must stay below it with a margin; a lower gm/ID raises the
        transit frequency of M3 (the pole) but needs a longer channel for the same loop gain and, below about 11 S/A, leaves too little room. The table repeats the length scan of this section for
        other inversion levels of all four devices, and gives for the p-channel input pair the best pole ratio at L0 ≈ {s.L0_min:g} that each common inversion level reaches (at most {p_over:.2f}: {p_verdict}).
    """)
    rep.table(["gm/ID (S/A)", "largest VDSAT (V)", f"margin to {cfg.v_cas:g} V (mV)", "L2,3 (µm)", "L4,5 (µm)", "L0 (6.52)", "fp2/fu1", "ID1 (µA)", "meets both limits", "p-input: best fp2/fu1"], gm_rows,
              caption="Output branch of the n-input circuit at other inversion levels: the pair of lengths that the least current picks among the ones that satisfy L0 ≥ 50 and fp2/fu1 ≥ 4 (the pair with the best pole ratio at L0 ≈ 50 where none does); last column: the best pole ratio of the p-input circuit at that level.",
              digits=4, align="rrrrrrrrlr")
    g12 = gm_picks[12]
    rep.text(f"""
        The least current is at about 12 S/A ({eng(g12['ID1'], 'A')} against {eng(chosen_pick['ID1'], 'A')} at {g_cas:g} S/A), but there the margin below {cfg.v_cas:g} V of VDS is only
        {1e3 * (cfg.v_cas - max(float(cfg.look(r, 'VDSAT', GM_ID=12.0, L=g12['L23'] if r in ('M2', 'M3') else g12['L45'])) for r in fc.ROLES)):.0f} mV and the optimum is shallow.
        As in the book, **gm/ID = {g_cas:g} S/A** is kept for all four devices: a few percent of the current is traded for {1e3 * (cfg.v_cas - max(float(cfg.look(r, 'VDSAT', GM_ID=g_cas, L=chosen_pick['L23'] if r in ('M2', 'M3') else chosen_pick['L45'])) for r in fc.ROLES)):.0f} mV of headroom.
    """)

    # ---- design: the lengths ----------------------------------------------------------------------------------------
    L1 = c["L1"]
    Lf23 = np.geomspace(0.13e-6, 1.5e-6, 60)
    Lf45 = np.geomspace(0.13e-6, 5e-6, 70)
    fine = fc.length_scan(cfg, s, Lf23, Lf45, L1, with_current=False)
    literal = fc.length_scan(cfg, s, Lf23, Lf45, L1, kappa=fc.BOOK_KAPPA, with_current=False)
    book_scan = fc.length_scan(cfg, s, lengths, lengths, L1, kappa=fc.BOOK_KAPPA)
    book_pick = fc.pick_lengths(book_scan, s)
    fig, ax = figure(size=(6.2, 4.6))
    levels = [10, 20, 30, 40, 50, 60, 80, 100, 150]
    cs = ax.contour(Lf23 * 1e6, Lf45 * 1e6, fine["L0"].T, levels=levels, colors="k", linewidths=0.9)
    ax.clabel(cs, fmt="%d", fontsize=8)
    ax.contour(Lf23 * 1e6, Lf45 * 1e6, literal["L0"].T, levels=[s.L0_min], colors="#c55a11", linestyles="--", linewidths=1.2)
    ax.plot([], [], "--", color="#c55a11", label=f"L0 = {s.L0_min:g} with the book's κ = {fc.BOOK_KAPPA:g}")
    ax.plot(chosen_pick["L23"] * 1e6, chosen_pick["L45"] * 1e6, "k+", markersize=12, markeredgewidth=2.2, label="chosen")
    ax.plot(book_pick["L23"] * 1e6, book_pick["L45"] * 1e6, "x", color="#c55a11", markersize=9, markeredgewidth=1.8, label=f"chosen with κ = {fc.BOOK_KAPPA:g}")
    ax.axvline(float(Lf23[np.nonzero(fine['ratio'][:, 0] >= s.ratio_min)[0][-1]]) * 1e6, color="#1f4e79", linestyle=":", linewidth=1.2)
    ax.text(0.325, 0.16, f"fp2/fu1 < {s.ratio_min:g}\nto the right", color="#1f4e79", fontsize=8, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$L_{2,3}$ (µm)")
    ax.set_ylabel(r"$L_{4,5}$ (µm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=False)
    fc.plain_ticks(ax, "x", [0.15, 0.2, 0.3, 0.4, 0.6, 1.0, 1.5])
    fc.plain_ticks(ax, "y", [0.15, 0.2, 0.3, 0.5, 1, 2, 3, 5])
    rep.figure(fig, "l0", f"Cf. the book's Figure 6.17: low-frequency loop gain (6.52) of the n-input folded cascode against the lengths of the p-channel pair (M2, M3) and the n-channel pair (M4, M5), "
                          f"gm/ID = {g_cas:g} S/A, first-pass κ = {chosen_pick['kappa']:.2f} (from the tables) and β = {fc.FIRST_PASS_BETA:g} βmax. The plus is the chosen design, the dashed line the L0 = {s.L0_min:g} contour "
                          f"with the book's κ = {fc.BOOK_KAPPA:g}; the dotted line is the longest L2,3 whose pole stays {s.ratio_min:g} times above fu1.")

    fig, ax = figure(size=(6.2, 3.6))
    sel = Lf23 <= 1.0e-6
    ax.loglog(Lf23[sel] * 1e6, fine["fp2"][sel] / 1e9, "-", label="fp2, (6.38) with Cdd1 = Cdd2")
    ax.loglog(Lf23[sel] * 1e6, fine["fT3"][sel] / 1e9, "--", label="fT of M3")
    ax.axhline(s.fu1 / 1e9, color="0.4", linestyle=":", linewidth=1)
    ax.axhline(s.ratio_min * s.fu1 / 1e9, color="#c55a11", linestyle="-.", linewidth=1)
    ax.text(0.14, s.fu1 / 1e9 * 1.1, "fu1", fontsize=8, color="0.3")
    ax.text(0.14, s.ratio_min * s.fu1 / 1e9 * 1.1, f"{s.ratio_min:g} fu1", fontsize=8, color="#c55a11")
    ax.plot(chosen_pick["L23"] * 1e6, chosen_pick["fp2"] / 1e9, "ko", markerfacecolor="none", markersize=8)
    ax.set_xlabel(r"$L_{2,3}$ (µm)")
    ax.set_ylabel("frequency (GHz)")
    ax.legend(loc="upper right", fontsize=8)
    fc.plain_ticks(ax, "x", [0.15, 0.2, 0.3, 0.4, 0.6, 1.0])
    fc.plain_ticks(ax, "y", [0.2, 0.3, 0.5, 1, 2, 3, 5])
    rep.figure(fig, "pole", f"Non-dominant pole of the fold node (6.38) and transit frequency of M3 against the length of M2 and M3, gm/ID = {g_cas:g} S/A. "
                            f"The circle marks the chosen length; the pole may not fall below {s.ratio_min:g} fu1.")

    # ---- design: the pole of the chosen stack ------------------------------------------------------------------------
    gm_id_cas, Lcas = fc.stack(s, chosen_pick["L23"], chosen_pick["L45"])
    b = {r: fc.branch(cfg, r, g_cas, Lcas[r]) for r in fc.ROLES}
    ratio, pm = chosen_pick["ratio"], float(fc.pole_ratio_metrics(chosen_pick["ratio"])[2])
    book_fp2_check = fc.fp2_638(g_cas, b["M2"], b["M3"])
    rows = [
        ["gm/ID of M2 to M5 (S/A)", g_cas, BOOK["gm_id"]],
        ["L2,3 (µm)", chosen_pick["L23"] * 1e6, BOOK["L"] * 1e6],
        ["L4,5 (µm)", chosen_pick["L45"] * 1e6, BOOK["L"] * 1e6],
        ["first-pass κ", chosen_pick["kappa"], BOOK["kappa"]],
        ["L0 (6.52) at the chosen point", chosen_pick["L0"], float("nan")],
        ["fp2 (GHz), (6.38) with Cdd1 = Cdd2", book_fp2_check / 1e9, BOOK["fp2"] / 1e9],
        ["fT3 (GHz)", float(b["M3"]["fT"]) / 1e9, BOOK["fT3"] / 1e9],
        ["fp2/fT3", book_fp2_check / float(b["M3"]["fT"]), BOOK["fp2"] / BOOK["fT3"]],
        ["fp2/fu1 (fu1 = 220 MHz)", ratio, 6.6],
        ["phase margin of the two-pole loop (Table 6.4) (°)", pm, 81.0],
        ["VDSAT of M2 to M5 at their bias (V)", f"{min(float(b[r]['vdsat']) for r in fc.ROLES):.3f} to {max(float(b[r]['vdsat']) for r in fc.ROLES):.3f}", "< 0.2"],
        ["gm/gds of M2, M3, M4, M5", ", ".join(f"{float(b[r]['gm_gds']):.0f}" for r in fc.ROLES), float("nan")],
    ]
    rep.table(["Quantity", "This design", "Book (65 nm)"], rows, caption="The sized output branch against the book's.", digits=4, align="lrr")
    rep.text(f"""
        **Design.** The pair that the flow picks is L2,3 = {eng(chosen_pick['L23'], 'm')} and L4,5 = {eng(chosen_pick['L45'], 'm')}: the p-channel pair is as long as the pole allows (any longer and fp2 drops under
        {s.ratio_min:g} fu1), and the n-channel pair takes the loop gain that the short p-channel pair does not provide, up to the L0 = {s.L0_min:g} contour; the least current of the self-loading flow lies on that
        contour, because longer M4 and M5 only add drain capacitance. The first-pass κ is {chosen_pick['kappa']:.2f}: the book assumes κ = {BOOK['kappa']:g} because its devices have an intrinsic gain of about 10, and (6.43) with the intrinsic gains of
        these devices (M1 at {fc.FIRST_PASS_GM_ID1:g} S/A, M2 at {g_cas:g} S/A) gives {chosen_pick['kappa']:.2f}. Taking the book's number literally would move the pick to L4,5 = {eng(book_pick['L45'], 'm')} at the cost of
        {100 * (book_pick['ID1'] / chosen_pick['ID1'] - 1):.0f} % more current (Example 6.6 simulates both). The pole of the chosen pair is fp2 = {eng(book_fp2_check, 'Hz')} ({ratio:.2f} fu1, {pm:.0f}° of phase margin from the two-pole loop of Table 6.4).
    """)

    # ---- ngspice ---------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    d, opt = c["design"], c["opt"]
    p = fc.predict(cfg, s, d)
    op, fold = stack_check(cfg, d)
    dv = p["devices"]
    gmm = lambda role: op[f"{role.lower()}a_gm"]
    fp2_exact = (dv["M3"]["gm"] + dv["M3"]["gmb"] + dv["M1"]["gds"] + dv["M2"]["gds"]) / (dv["M1"]["cdd"] + dv["M3"]["css"] + dv["M2"]["cdd"]) / (2 * math.pi)
    z0_pred = 1 / (dv["M3"]["gm"] + dv["M3"]["gmb"] + dv["M1"]["gds"] + dv["M2"]["gds"])
    rep.text(f"""
        The book does not simulate this step; the stack is checked here in the OTA that Examples 6.5 and 6.6 size around it (input pair of L = {eng(c['L1'], 'm')} at {eng(opt['ID1'], 'A')}, ideal tail source and common-mode feedback, see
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
        ("impedance at the fold node, DC: 1/(gm3 + gmb3 + gds1 + gds2) (Ω)", z0_pred, fold["z0"]),
        ("fp2 (GHz): (6.38) with the actual Cdd1 and Cdd2", p["fp2"] / 1e9, fold["f_pole"] / 1e9),
        ("fp2 (GHz): as above with gds1 + gds2 added to the numerator", fp2_exact / 1e9, fold["f_pole"] / 1e9),
        ("fp2 (GHz): (6.38) with Cdd1 = Cdd2, the estimate of this example", book_fp2_check / 1e9, fold["f_pole"] / 1e9),
    ]
    rep.compare(rows, caption="Operating point of the output branch and its pole: lookups against ngspice.")
    rep.text(f"""
        The lookups reproduce the operating point of the stack to a fraction of a percent. The simulated pole is {100 * (fold['f_pole'] / p['fp2'] - 1):+.1f} % from (6.38) with the actual capacitances; most of that is the conductance
        gds1 + gds2 that (6.38) leaves out of the node's admittance ({100 * (fp2_exact / p['fp2'] - 1):+.1f} %). The estimate of this example, made before M1 exists with Cdd1 = Cdd2, is {100 * (book_fp2_check / fold['f_pole'] - 1):+.0f} % from the simulated pole,
        on the safe side: the drain capacitance of M1 ({eng(dv['M1']['cdd'], 'F')}) is smaller than that of M2 ({eng(dv['M2']['cdd'], 'F')}).
    """)

    fig, ax = figure(size=(6.2, 3.4))
    ax.semilogx(fold["f"] / 1e6, 20 * np.log10(fold["z"] / fold["z0"]), label="ngspice")
    fz = fold["f"]
    ax.semilogx(fz / 1e6, -10 * np.log10(1 + (fz / (p["fp2"])) ** 2), "--", label=f"(6.38): fp2 = {p['fp2'] / 1e9:.2f} GHz")
    ax.axhline(-3, color="0.5", linewidth=0.8)
    ax.set_xlim(10, 1e5)
    ax.set_ylim(-30, 3)
    ax.set_xlabel("frequency (MHz)")
    ax.set_ylabel("|Z at the fold node| (dB re DC)")
    ax.legend(loc="lower left")
    rep.figure(fig, "fold", "Impedance at the fold node with the outputs at AC ground, from ngspice, against the single pole of (6.38) with the actual capacitances.")

    # ---- what differs ----------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        "The input pair is n-channel, M2 and M3 are p-channel and M4 and M5 n-channel (the book's circuit mirrored). The book's polarity cannot meet L0 and the pole limit in IHP's LV devices, whose n-channel transistor has a low output resistance.",
        f"The lengths are L2,3 = {eng(chosen_pick['L23'], 'm')} and L4,5 = {eng(chosen_pick['L45'], 'm')} instead of {eng(BOOK['L'], 'm')} for all four, and fp2 is {eng(book_fp2_check, 'Hz')} instead of {eng(BOOK['fp2'], 'Hz')}: IHP's p-channel device is slower than the book's n-channel one at a given length.",
        f"The first-pass current division is κ = {chosen_pick['kappa']:.2f}, from the tables, instead of the book's 0.7 (a number tied to its 65 nm gain of about 10); β = {fc.FIRST_PASS_BETA:g} βmax and gm/ID = {g_cas:g} S/A are the book's.",
        f"The inversion level is the book's, {g_cas:g} S/A; the margin of VDSAT below the {cfg.v_cas:g} V of VDS is {1e3 * (cfg.v_cas - max(float(b[r]['vdsat']) for r in fc.ROLES)):.0f} mV or more.",
        "No erratum of the book touches this example (the corrected equations (6.58) and (6.34) to (6.37) belong to the slewing analysis).",
    ])

    rep.value("polarity", "n-input")
    rep.value("gm_id_cas", g_cas, "S/A")
    rep.value("L23", chosen_pick["L23"], "m")
    rep.value("L45", chosen_pick["L45"], "m")
    rep.value("L0_first_pass", chosen_pick["L0"])
    rep.value("kappa_first_pass", chosen_pick["kappa"])
    rep.value("fp2_estimate", book_fp2_check, "Hz")
    rep.value("fp2_over_fu1", ratio)
    rep.value("fp2_sim", fold["f_pole"], "Hz")
    rep.value("L45_with_book_kappa", book_pick["L45"], "m")
    rep.summary("folded-cascode output branch (M2 to M5)",
                f"n-input; M2, M3 p-channel L = {eng(chosen_pick['L23'], 'm')}, M4, M5 n-channel L = {eng(chosen_pick['L45'], 'm')}, gm/ID = {g_cas:g} S/A; "
                f"L0 estimate {chosen_pick['L0']:.0f} (> {s.L0_min:g}), fp2 {eng(fold['f_pole'], 'Hz')} simulated ({eng(book_fp2_check, 'Hz')} estimated)",
                devices=["sg13_lv_nmos", "sg13_lv_pmos"])
    rep.save()


if __name__ == "__main__":
    main()
