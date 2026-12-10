"""Example 5.4: sizing the balun LNA of Figure 5.19 for a given noise figure.

Book: NF <= 2.5 dB at Rin = 50 ohm, VDD = 1.2 V, VR1 = VR2 = 0.4 V, L = 100 nm. Table 5.7 (corrected by the erratum)
lists the sizing against (gm/ID)2, Figures 5.20 to 5.22 show NF versus ID2/ID1, the currents and widths for NF = 2.5
to 1.8 dB and the input-node cutoff, Table 5.8 the design at NF = 2.3 dB and (gm/ID)2 = 14 S/A, and Table 5.9 and
Figure 5.23 its SPICE check. (65 nm: ID1 = 1.50 mA, ID2 = 5.24 mA, W1 = 142.7 um, W2 = 448.8 um, Av = 9.08,
fcin = 4.72 GHz; SPICE NF = 2.31 dB, below 2.5 dB from 10 MHz to 2 GHz.)

The noise figure, the input match and the cutoff of the input node come from the exact small-signal analysis of the
circuit with the lookups' values (`_lna.ac_solve`), which also sets ID2/ID1; the book's closed forms stay as a comparison.
"""

import numpy as np

import _lna as lna
from bookkit import Report, eng, figure, tech

L = 0.13e-6  # the shortest LV channel, in place of the book's 100 nm
VDD, RS = lna.VDD, lna.RS
VR = 0.4
NF_SPEC, NF_DESIGN, GM_ID2_DESIGN = 2.5, 2.3, 14.0
TABLE_GM_ID = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
F_APP = 2.4e9  # the carrier of Example 5.5; NF here is also listed at this frequency
POLY_RSQ = 7.0  # ohm per square of the PDK's silicided gate poly (libs.tech/parasitics, typical)
F_GRID = np.geomspace(1e6, 1e11, 221)  # frequencies of the exact analysis behind the cutoff figure
# the book's Table 5.7 as corrected by the erratum (65 nm, L = 100 nm), columns (gm/ID)2 = 10 ... 20 S/A
BOOK_57 = {
    "VGS2 (V)": [0.5838, 0.5397, 0.5054, 0.4777, 0.4542, 0.4333], "abs(Av2)": [3.3657, 3.9632, 4.5422, 5.1050, 5.6539, 6.1907],
    "ID1 (mA)": [1.9749, 1.7006, 1.4999, 1.3463, 1.2243, 1.1246], "R1 (Ω)": [202.5, 235.2, 266.7, 297.1, 326.7, 355.7],
    "RB (Ω)": [295.6, 317.4, 337.0, 354.8, 371.0, 385.3], "VGS1 (V)": [0.6653, 0.6256, 0.5896, 0.5585, 0.5319, 0.5088],
    "W1 (µm)": [93.9, 112.7, 142.7, 185.1, 240.9, 313.1], "Css1 (pF)": [0.0962, 0.1132, 0.1396, 0.1759, 0.2216, 0.2781],
}
# the book's Table 5.8, row VR = 0.4 V (65 nm, L = 100 nm)
BOOK = dict(id1=1.50, id2=5.24, w1=142.7, w2=448.8, r1=267, r2=76.2, rb=337, vb=1.095, av=9.08, fcin=4.72, ft1=22.0)


def tag_of(label):
    return "".join(c if c.isascii() and c.isalnum() else "_" for c in label)[:30]


def pct(predicted, simulated):
    """The size of the difference of a simulated value from the prediction, in percent."""
    return abs(100 * (simulated / predicted - 1))


def main():
    std, rfn = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_rf_nmos")
    pstd, prf = tech.device("sg13_lv_pmos"), tech.device("sg13_lv_rf_pmos")

    # ---- the design flow of Section 5.4.1 with the lookups ------------------------------------------------------
    op = lna.size(std, lna.cs_stage(std, np.array(TABLE_GM_ID), L, VDD - VR), L, VR)

    g_curves = np.arange(8.0, 20.01, 2.0)
    op_curves = lna.size(std, lna.cs_stage(std, g_curves, L, VDD - VR), L, VR)
    ratio_axis = np.linspace(1, 15, 281)
    columns = {k: v[:, None] for k, v in op_curves.items()}
    nf_book_curves = lna.noise_factor(columns, ratio_axis[None, :])["NF"]
    nf_curves = lna.ac_solve(lna.ac_parameters(columns, ratio_axis[None, :]), [lna.LF], flicker=False)["NF"][..., 0]

    g_fine = np.arange(10.0, 20.001, 0.1)
    op_fine = lna.size(std, lna.cs_stage(std, g_fine, L, VDD - VR), L, VR)
    nf_levels = np.round(np.arange(2.5, 1.79, -0.1), 1)
    id2_levels, w2_levels, fcin_levels, fcin_book_levels = [], [], [], []
    for level in nf_levels:
        ratio, _ = lna.ratio_for_nf(op_fine, level)
        ratio = np.where(ratio > 0, ratio, np.nan)
        sec = lna.second_stage(op_fine, ratio)
        id2_levels.append(sec["id2"])
        w2_levels.append(sec["w2"])
        response = lna.ac_solve(lna.ac_parameters(op_fine, ratio), F_GRID, flicker=False)["vin_vs"]
        fcin_levels.append(lna.cutoff_frequency(F_GRID, response))
        ratio_book = lna.ratio_for_nf(op_fine, level, exact=False)[0]
        fcin_book_levels.append(lna.input_cutoff(op_fine, np.where(ratio_book > 0, ratio_book, np.nan)))
    nf_floor = lna.ratio_for_nf(op_fine, 2.0)[1]
    nf_floor_book = lna.ratio_for_nf(op_fine, 2.0, exact=False)[1]
    w_min = [np.nanmin(w) * 1e6 for w in w2_levels]
    g_wmin = [g_fine[int(np.nanargmin(w))] for w in w2_levels]

    designs = {vr: lna.Design(std, std, GM_ID2_DESIGN, L, vr, nf_db=NF_DESIGN) for vr in (0.5, 0.4, 0.3)}
    book_designs = {vr: lna.Design(std, std, GM_ID2_DESIGN, L, vr, nf_db=NF_DESIGN, sizing="book") for vr in (0.5, 0.4, 0.3)}
    d, d_book = designs[VR], book_designs[VR]

    # ---- the book's check in ngspice: the sized design -------------------------------------------------------------
    sim = lna.small_signal(d.testbench(), "ex5_04_main")
    sim_book = lna.small_signal(d_book.testbench(), "ex5_04_booksized", breakdown=False)
    summary = lna.noise_summary(sim, NF_SPEC, F_APP)
    summary_book = lna.noise_summary(sim_book, NF_SPEC, F_APP)
    f_ac, fn = sim["f"], sim["fn"]  # ngspice steps the decades of its AC and noise analyses slightly differently (up to 0.5 % apart)
    noise_keys = ("F", "NF", "F3", "F4", "F12", "f3", "f4", "f12")
    i_min = int(np.argmin(sim["NF"]))
    f_min = fn[i_min]
    ex, ex_ac = d.ac(fn), d.ac(f_ac)  # the exact analysis at the frequencies of the noise and of the AC analysis
    at_sim = lambda key, f0: lna.at_frequency(fn if key in noise_keys else f_ac, sim[key], f0)
    at_ex = lambda key, f0: lna.at_frequency(fn if key in noise_keys else f_ac, (ex if key in noise_keys else ex_ac)[key], f0)
    av1 = lna.at_frequency(f_ac, np.abs(sim["d1"] / sim["vin"]), f_min)
    av2 = lna.at_frequency(f_ac, np.abs(sim["d2"] / sim["vin"]), f_min)
    op_sim = sim["sim"]
    ex_nf_min = float(np.min(ex["NF"]))
    cin_sim, cin_ex = at_sim("cin", 1e8), at_ex("cin", 1e8)
    f_in, f_od = sim["f3_in"], sim["f3_od"]
    f_in_ex, f_od_ex = lna.cutoff_frequency(f_ac, ex_ac["vin_vs"]), lna.cutoff_frequency(f_ac, ex_ac["vod_vs"])
    # the capacitance the source sees: the book's estimate and the two terms it leaves out
    a1_ex, a2_ex = abs(ex_ac["a1"][0]), abs(ex_ac["a2"][0])
    cin_book = d["css1"] + d["cgg2"]
    cin_miller_book = cin_book + d["cgd2"] * d["a2"]
    c_miller = d["cgd2"] * a2_ex  # Cgd2 multiplied by the gain of M2
    c_reflected = d["gds1"] * a1_ex / (1 / d["r1"] + d["gds1"]) * d["cdd1"]  # the drain node of M1 seen through gds1 and the in-phase gain
    cin_terms = cin_book + c_miller + c_reflected
    # what the tables lack (transcapacitances of the drain and source charges), taken from the operating point of the simulator
    ex_tc = d.ac(f_ac, **lna.psp_transcapacitances(d.testbench(), "ex5_04_tc"))
    tc_effect = 100 * max(abs(lna.at_frequency(f_ac, ex_tc["cin"], 1e8) / cin_ex - 1), abs(lna.cutoff_frequency(f_ac, ex_tc["vin_vs"]) / f_in_ex - 1),
                          abs(lna.at_frequency(f_ac, ex_tc["NF"], 1e9) / at_ex("NF", 1e9) - 1), abs(lna.at_frequency(f_ac, ex_tc["NF"], F_APP) / at_ex("NF", F_APP) - 1))

    # ---- device choice ----------------------------------------------------------------------------------------------
    i_total = d["itot"]
    combos = {
        "sg13_lv_nmos (M1 and M2)": (std, std, "n"),
        "sg13_lv_rf_nmos (M1 and M2)": (rfn, rfn, "n"),
        "M1 sg13_lv_nmos, M2 sg13_lv_rf_nmos": (std, rfn, "n"),
        "M1 sg13_lv_rf_nmos, M2 sg13_lv_nmos": (rfn, std, "n"),
        "sg13_lv_pmos (M1 and M2)": (pstd, pstd, "p"),
        "sg13_lv_rf_pmos (M1 and M2)": (prf, prf, "p"),
    }
    winner, rf_label = "sg13_lv_nmos (M1 and M2)", "sg13_lv_rf_nmos (M1 and M2)"
    choice = {}
    for label, (m1, m2, polarity) in combos.items():
        id1 = lna.Design(m1, m2, GM_ID2_DESIGN, L, VR, ratio=1.0)["id1"]
        choice[label] = lna.Design(m1, m2, GM_ID2_DESIGN, L, VR, ratio=i_total / id1 - 1)
    runs = lna.run_parallel([
        (lambda label=label, pol=pol: lna.small_signal(choice[label].testbench("balance", pol), "ex5_04_dev_" + tag_of(label), breakdown=False))
        for label, (_, _, pol) in combos.items()
    ])
    device_run = dict(zip(combos, runs))
    device_sum = {label: lna.noise_summary(run, NF_SPEC, F_APP) for label, run in device_run.items()}
    gate_re = {label: lna.gate_resistance(m2, choice[label]["w2"], L, choice[label]["vgs2"], choice[label]["vds2"], "ex5_04_zg_" + tag_of(label), polarity=pol)
               for label, (m1, m2, pol) in combos.items()}
    nf_1g_ex = {label: lna.at_frequency(fn, c.ac(fn)["NF"], 1e9) for label, c in choice.items()}
    rows = {}
    for label in combos:
        c, sm = choice[label], device_sum[label]
        rows[label] = {
            "L (µm)": L * 1e6, "W1 (µm)": c["w1"] * 1e6, "W2 (µm)": c["w2"] * 1e6, "ID1 (mA)": c["id1"] * 1e3, "ID2 (mA)": c["id2"] * 1e3,
            "VDS1 - VDsat1 (V)": c["headroom"], "NF lookups (dB)": c["NF_lf"], "NF lookups 1 GHz (dB)": nf_1g_ex[label], "Re Zgate of M2 (Ω)": gate_re[label],
            "NF min (dB)": sm["nf_min"], "NF 1 GHz (dB)": sm["nf_1g"], "NF 2.4 GHz (dB)": sm["nf_app"], "f at 2.5 dB (GHz)": sm["hi"] / 1e9,
        }
    for label in combos:
        if label != winner:
            edge = rows[label]["f at 2.5 dB (GHz)"] - rows[winner]["f at 2.5 dB (GHz)"]
            rows[label]["verdict"] = f"band edge {edge:+.2f} GHz against the chosen design" if np.isfinite(edge) else f"NF stays above {NF_SPEC:g} dB at every frequency"

    # what in the RF model costs noise: its four groups of effects, removed one at a time and kept one at a time
    groups = list(lna.RF_EFFECTS)
    rf_design = lna.Design(rfn, rfn, GM_ID2_DESIGN, L, VR, ratio=d.ratio)
    attribution = [("RF nMOS with none of the four", "none", None, tuple(groups))]
    attribution += [(f"RF nMOS without the {g}", "without", g, (g,)) for g in groups]
    attribution += [(f"RF nMOS with only the {g}", "only", g, tuple(x for x in groups if x != g)) for g in groups]

    def rf_variant(k, remove):
        lib = lna.rf_model_variant(f"ex5_04_rfv{k}", remove)
        return lna.small_signal(rf_design.testbench(libdir=lib), f"ex5_04_rfv{k}", breakdown=False)

    att_runs = lna.run_parallel([(lambda k=k, rem=rem: rf_variant(k, rem)) for k, (_, _, _, rem) in enumerate(attribution)])
    for r in att_runs:
        if isinstance(r, Exception):
            raise r
    att_sum = [lna.noise_summary(r, NF_SPEC, F_APP) for r in att_runs]
    nf_std_24, nf_rf_24 = device_sum[winner]["nf_app"], device_sum[rf_label]["nf_app"]
    nf_none = att_sum[0]["nf_app"]
    effect = {}  # NF at 2.4 GHz that a group costs: the RF device minus the case without it, or the case with only it minus the case with none
    for (_, kind, group, _), s in zip(attribution, att_sum):
        if kind == "without":
            effect[kind, group] = nf_rf_24 - s["nf_app"]
        elif kind == "only":
            effect[kind, group] = s["nf_app"] - nf_none
    att_rows = [["standard nMOS", device_sum[winner]["nf_1g"], nf_std_24, device_sum[winner]["hi"] / 1e9, "-"],
                ["RF nMOS as modelled (cells of 40 µm)", device_sum[rf_label]["nf_1g"], nf_rf_24, device_sum[rf_label]["hi"] / 1e9, "-"]]
    for (label, kind, group, _), s in zip(attribution, att_sum):
        att_rows.append([label, s["nf_1g"], s["nf_app"], s["hi"] / 1e9, effect.get((kind, group), "-")])

    # the gate resistance that the standard model leaves out, and what the RF cells have
    rg_re = {cell: (lna.gate_resistance(rfn, d["w1"], L, d["vgs1"], d["vds1"], f"ex5_04_zg1_{int(cell * 1e6)}", cell=cell),
                    lna.gate_resistance(rfn, d["w2"], L, d["vgs2"], d["vds2"], f"ex5_04_zg2_{int(cell * 1e6)}", cell=cell)) for cell in (40e-6, 10e-6)}
    w21 = d["w2"] / d["w1"]
    rg_poly = d.poly_gate_r(POLY_RSQ)
    rg_cases = [("standard, PDK model", {})]
    rg_cases += [("standard, poly of the fingers", {"1": rg_poly["1"], "2": rg_poly["2"]})]
    rg_cases += [(f"standard, {r:g} Ω at M2", {"1": r * w21, "2": r}) for r in (1.0, 2.0, 5.0, 10.0, 20.0)]
    rg_cases += [("standard, gate resistance of the 40 µm RF cells", {"1": rg_re[40e-6][0], "2": rg_re[40e-6][1]})]
    rg_runs = lna.run_parallel([
        (lambda k=k, r=r: lna.small_signal(d.testbench(gate_r=r), f"ex5_04_rg{k}", breakdown=False)) for k, (_, r) in enumerate(rg_cases)
    ] + [
        (lambda cell=cell: lna.small_signal(lna.Design(rfn, rfn, GM_ID2_DESIGN, L, VR, ratio=d.ratio).testbench(cell=cell), f"ex5_04_rgrf{int(cell * 1e6)}", breakdown=False))
        for cell in (40e-6, 10e-6)
    ])
    rg_sum = [lna.noise_summary(r, NF_SPEC, F_APP) for r in rg_runs]
    rg_rows = []
    for (label, r), sm in zip(rg_cases, rg_sum[:len(rg_cases)]):
        rg_rows.append([label, r.get("1", 0.0), r.get("2", 0.0), sm["nf_1g"], sm["nf_app"], sm["hi"] / 1e9, sm["s11_app"]])
    for (cell, (re1, re2)), sm in zip(rg_re.items(), rg_sum[len(rg_cases):]):
        rg_rows.append([f"RF nMOS in cells of {cell * 1e6:.0f} µm ({lna.cells(rfn, d['w2'], cell)} for M2)", re1, re2, sm["nf_1g"], sm["nf_app"], sm["hi"] / 1e9, sm["s11_app"]])
    nf_rf40 = rg_rows[len(rg_cases)][4]
    sweep = sorted((row[2], row[4]) for row in rg_rows[:len(rg_cases) - 1])  # without the RF-cell resistance row
    rg_break = float(np.interp(nf_rf40, [v for _, v in sweep], [r for r, _ in sweep]))
    per_ohm = (rg_rows[3][4] - rg_rows[2][4]) / (rg_rows[3][2] - rg_rows[2][2])
    hv_rows = {}
    for name in ("sg13_hv_nmos", "sg13_hv_pmos"):
        hv = tech.device(name)
        h = lna.Design(hv, hv, GM_ID2_DESIGN, hv.lmin, VR, nf_db=NF_DESIGN)
        hv_rows[name] = (hv, h, {
            "L (µm)": hv.lmin * 1e6, "W1 (µm)": h["w1"] * 1e6 if h.valid else "n/a", "W2 (µm)": h["w2"] * 1e6, "ID1 (mA)": h["id1"] * 1e3,
            "ID2 (mA)": h["id2"] * 1e3, "VDS1 - VDsat1 (V)": h["headroom"] if h.valid else "no solution", "NF lookups (dB)": h["NF_lf"],
            "NF lookups 1 GHz (dB)": lna.at_frequency(fn, h.ac(fn)["NF"], 1e9) if h.valid else "n/a",
            "Re Zgate of M2 (Ω)": "n/a", "NF min (dB)": "n/a", "NF 1 GHz (dB)": "n/a", "NF 2.4 GHz (dB)": "n/a", "f at 2.5 dB (GHz)": "n/a",
            "verdict": f"needs a 3.3 V supply; at {VDD:g} V VDS1 = {h['vds1']:.3f} V and fT2 = {h['ft2'] / 1e9:.1f} GHz; sized for NF = {NF_DESIGN:g} dB, lookups only",
        })

    # ---- channel length -------------------------------------------------------------------------------------------
    lengths = [0.13e-6, 0.15e-6, 0.18e-6, 0.25e-6]
    length_designs = [lna.Design(std, std, GM_ID2_DESIGN, ll, VR, nf_db=NF_DESIGN) for ll in lengths]
    length_runs = lna.run_parallel([
        (lambda dd=dd, k=k: lna.small_signal(dd.testbench(), f"ex5_04_len{k}")) for k, dd in enumerate(length_designs)
    ])
    length_sum = [lna.noise_summary(r, NF_SPEC, F_APP) for r in length_runs]
    length_ex = [dd.ac(r["fn"]) for dd, r in zip(length_designs, length_runs)]
    length_f3_book = [100 * (lna.at_frequency(r["fn"], r["F3"], s["f_min"]) / dd["f3"] - 1) for r, s, dd in zip(length_runs, length_sum, length_designs)]
    length_f3_ex = [100 * (lna.at_frequency(r["fn"], r["F3"], s["f_min"]) / lna.at_frequency(r["fn"], e["f3"], s["f_min"]) - 1)
                    for r, s, e in zip(length_runs, length_sum, length_ex)]

    # ======================================================================================================================
    rep = Report("5.4", "Sizing the LNA for a given noise figure", pages="266-274")
    rep.text(f"""
        Book: the balun LNA of Figure 5.19 (a common-gate stage M1 and a common-source stage M2 that share the input and give a differential output) is sized for
        NF ≤ {NF_SPEC:g} dB at Rin = {RS:g} Ω, VDD = {VDD:g} V, VR1 = VR2 = {VR:g} V and L = 100 nm. When the gains of the two stages are equal the thermal noise and the distortion of M1 reach the
        output as a common-mode signal, so M2 and the resistors are the noise sources that remain. The sizing variable is (gm/ID)2: M2 follows from (5.16), M1 from the
        equal gains (5.17), ID1 from the input match (5.18), and the noise factor is F = 1 + F1 + F2 + F3 + F4 (the erratum of the printed p. 192 adds F4, the noise of RB, and corrects Table 5.7).
        In the book's 65 nm process the design at NF = {NF_DESIGN:g} dB and (gm/ID)2 = {GM_ID2_DESIGN:g} S/A has ID1 = {BOOK['id1']:g} mA, ID2 = {BOOK['id2']:g} mA, W1 = {BOOK['w1']:g} µm,
        W2 = {BOOK['w2']:g} µm, Av = {BOOK['av']:g} and an input cutoff of {BOOK['fcin']:g} GHz; SPICE gives NF = 2.31 dB at 0.9 GHz and NF ≤ 2.5 dB from 10 MHz to 2 GHz.
    """)
    rep.text(f"""
        What differs here: the noise figure, the input match and the input-node cutoff are predicted by the exact small-signal analysis of the circuit, built from the same
        lookups (gm, gmb, gds, the capacitances at the source and drain nodes, the thermal and flicker noise currents, R1, R2, RB and the {RS:g} Ω source), and ID2/ID1 is set with it for
        NF = {NF_DESIGN:g} dB. The book's closed forms are kept and compared with it where they differ.
    """)

    # ---- device choice ----------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rep.candidates(
        {**rows, **{name: {k: v for k, v in row.items()} for name, (_, _, row) in hv_rows.items()}}, winner,
        caption=f"Each LV device at (gm/ID)2 = {GM_ID2_DESIGN:g} S/A, VR = {VR:g} V, its shortest channel and the supply current {eng(i_total, 'A')} of the sizing at NF = {NF_DESIGN:g} dB; "
                f"'NF lookups' is the exact analysis, in the middle of the band and at 1 GHz; the other noise columns are from ngspice with RS as the reference. RF devices are m cells of the tables' 40 µm "
                f"(20 fingers), standard ones one device with fingers of about 2 µm. Re Zgate is the real part of the gate impedance of M2 at 1 GHz; 'f at 2.5 dB' is the upper edge of the band with NF ≤ {NF_SPEC:g} dB.",
    )
    nmos, rfmos = rows[winner], rows[rf_label]
    at_bias = dict(GM_ID=GM_ID2_DESIGN, VDS=VDD - VR, L=L)
    cgd_excess = 100 * (rfn.lookup("CGD_W", **at_bias) / std.lookup("CGD_W", **at_bias) - 1)
    cdd_excess = 100 * (rfn.lookup("CDD_W", **at_bias) / std.lookup("CDD_W", **at_bias) - 1)
    gamma_ratio = lna.gamma(pstd, **at_bias) / lna.gamma(std, **at_bias)
    hv_n = hv_rows["sg13_hv_nmos"]
    vt_hv = hv_n[0].lookup("VT", GM_ID=GM_ID2_DESIGN, VDS=VDD - VR, L=hv_n[0].lmin)
    rf_edge = rfmos["f at 2.5 dB (GHz)"]
    rf_clause = f"the RF nMOS up to {rf_edge:.2f} GHz" if np.isfinite(rf_edge) else f"the RF nMOS never gets there, its lowest NF being {rfmos['NF min (dB)']:.2f} dB"
    rep.text(f"""
        The deciding figure is the width of the band in which NF stays within {NF_SPEC:g} dB (the book itself says that the band's upper edge grows when the capacitances shrink). The supply of {VDD:g} V fixes
        the low-voltage devices: the 3.3 V nMOS has a threshold of {vt_hv:.2f} V, leaves only VDS1 = {hv_n[1]['vds1']:.3f} V for M1 at VR = {VR:g} V and has fT2 = {hv_n[1]['ft2'] / 1e9:.1f} GHz.
        The standard nMOS keeps NF ≤ {NF_SPEC:g} dB up to {nmos['f at 2.5 dB (GHz)']:.2f} GHz; {rf_clause} (at 2.4 GHz, outside the bands, NF = {nmos['NF 2.4 GHz (dB)']:.2f} and
        {rfmos['NF 2.4 GHz (dB)']:.2f} dB); M2 decides, as the mixed rows show. The lookups see the RF device through its tables, which carry {cgd_excess:.0f} % more gate-drain and {cdd_excess:.0f} % more drain capacitance than the
        standard ones but not its gate and substrate resistances: at 1 GHz the exact analysis gives {nmos['NF lookups 1 GHz (dB)']:.2f} dB for the standard and {rfmos['NF lookups 1 GHz (dB)']:.2f} dB for the RF nMOS, ngspice
        {nmos['NF 1 GHz (dB)']:.2f} and {rfmos['NF 1 GHz (dB)']:.2f} dB, so the resistances account for the rest of the gap (next table). The p-channel devices need {choice['sg13_lv_pmos (M1 and M2)']['w2'] / choice[winner]['w2']:.1f} times
        the width for the same ID2 and have {gamma_ratio:.2f} times the thermal-noise factor of the n-channel ones; their NF in the middle of the band is {choice['sg13_lv_pmos (M1 and M2)']['NF_lf']:.2f} dB in the lookups.
    """)
    rep.table(
        ["Case", "NF 1 GHz (dB)", "NF 2.4 GHz (dB)", "f at 2.5 dB (GHz)", "Effect on NF at 2.4 GHz (dB)"], att_rows,
        caption=f"The RF nMOS's four groups of effects removed or kept one at a time (the PDK's model files patched when the script runs; same design, ID2/ID1 = {d['ratio']:.2f}). "
                f"The last column is NF of the RF device as modelled minus the NF of the row for a removal, and the NF of the row minus that of the row with none of the four effects for a group kept alone.",
    )
    rep.text(f"""
        Of the {nf_rf_24 - nf_std_24:.2f} dB that the RF nMOS loses at 2.4 GHz, its capacitance parameters (CFRW, DLQ, DWQ, which the RF card sets for the layout of its PCell) account for
        {effect['without', 'capacitance parameters']:.2f} dB when removed alone, its gate resistance for {effect['without', 'gate resistance']:.2f} dB, its substrate and junction resistances for {effect['without', 'substrate and junction resistances']:.2f} dB and its
        non-quasi-static model for {effect['without', 'non-quasi-static model']:.2f} dB; with all four removed the RF card lands {nf_none - nf_std_24:+.2f} dB from the standard one (the cell geometry). The standard model has no
        such layout parasitics, so what it promises depends on its layout. Each ohm at the gate of M2 (with {w21:.1f} times as much at M1) costs {per_ohm:.2f} dB at 2.4 GHz.
    """)
    rep.table(
        ["Gate resistance of the layout", "Rg of M1 (Ω)", "Rg of M2 (Ω)", "NF 1 GHz (dB)", "NF 2.4 GHz (dB)", "f at 2.5 dB (GHz)", "S11 at 2.4 GHz (dB)"], rg_rows,
        caption=f"The standard nMOS with the gate resistance a layout adds (a resistor in series with each gate; the model has none, and Rg of M1 is that of M2 times W2/W1), "
                f"and the RF nMOS in cells (Re Zgate from an AC analysis at 1 GHz). Same design, ID2/ID1 = {d['ratio']:.2f}; poly: {POLY_RSQ:g} Ω/square, fingers contacted at one end, Rsq Wf/(3 L) per finger.",
    )
    rep.text(f"""
        The standard device wins only if its gates are strapped well, so the layout is part of the decision. The `nmos` PCell draws no gate contact: the designer contacts the fingers and straps them. The poly of the fingers alone gives
        {rg_poly['2']:.3f} Ω at M2 and {rg_poly['1']:.3f} Ω at M1, {rg_rows[1][4] - rg_rows[0][4]:+.3f} dB; the standard nMOS keeps its advantage up to {rg_break:.1f} Ω at M2 ({rg_break * w21:.0f} Ω at M1), where it equals the RF cells of 40 µm that
        the tables describe ({nf_rf40:.2f} dB). Those cells have {rg_re[40e-6][1]:.1f} Ω at M2 ({lna.cells(rfn, d['w2'])} cells in parallel) and {rg_re[40e-6][0]:.1f} Ω at M1, and the standard model with that gate resistance
        added reaches {rg_rows[len(rg_cases) - 1][4]:.2f} dB, which is {rg_rows[len(rg_cases) - 1][4] - nf_std_24:.2f} dB of the RF device's penalty. Smaller RF cells put more of them in parallel and lower the gate resistance ({rg_rows[-1][4]:.2f} dB with cells of
        10 µm), still above the standard nMOS. Layout assumed: the `nmos` PCell, one multi-finger device per transistor (fingers of about 2 µm, even count), its gates contacted and strapped for less than {np.floor(rg_break):.0f} Ω at M2, which the poly's
        {rg_poly['2']:.2f} Ω leaves ample room for; the model has no routing parasitics. The RF `rfnmos` PCell (gate ring and guard ring, at most 40 gates) would need {lna.cells(rfn, d['w2'])} cells for M2. The standard low-voltage nMOS is the device
        of M1 and M2. IHP's SiGe HBTs would beat any MOS device here, but they lie outside the book's method.
    """)

    rep.table(
        ["L (µm)", "W2 (µm)", "ID2 (mA)", "NF min (dB)", "NF min, exact (dB)", "NF 1 GHz (dB)", "NF 2.4 GHz (dB)", "f at 2.5 dB (GHz)", "F3 against the book's formula (%)", "F3 against the exact analysis (%)"],
        [[dd.L * 1e6, dd["w2"] * 1e6, dd["id2"] * 1e3, s["nf_min"], float(np.min(e["NF"])), s["nf_1g"], s["nf_app"], s["hi"] / 1e9, fb, fe]
         for dd, s, e, fb, fe in zip(length_designs, length_sum, length_ex, length_f3_book, length_f3_ex)],
        caption=f"Channel length of the standard nMOS at (gm/ID)2 = {GM_ID2_DESIGN:g} S/A, each sized for NF = {NF_DESIGN:g} dB by the exact analysis; the last two columns are the "
                f"difference of the simulated F3 (R1, R2) from the book's formula and from the exact analysis.",
    )
    rep.text(f"""
        The shortest channel, {eng(L, 'm')}, is the one the process offers nearest to the book's 100 nm, and it also gives the widest band:
        longer channels need more width and capacitance for the same noise and the band below {NF_SPEC:g} dB shrinks from
        {length_sum[0]['hi'] / 1e9:.2f} GHz to {length_sum[-1]['hi'] / 1e9:.2f} GHz at {eng(lengths[-1], 'm')}. The book's F3 is {abs(length_f3_book[0]):.0f} % off at the shortest channel and {abs(length_f3_book[-1]):.0f} % at the longest,
        the exact analysis within {max(abs(x) for x in length_f3_ex):.2f} % at all four.
    """)

    # ---- design ---------------------------------------------------------------------------------------------------
    rep.heading("Design")
    rows57 = [
        ("VGS2 (V)", op["vgs2"]), ("abs(Av2)", op["a2"]), ("ID1 (mA)", op["id1"] * 1e3), ("Css1 (pF)", op["css1"] * 1e12),
        ("abs(Av2), repeated from the row above ID1", op["a2"]), ("(gm/ID)1 (S/A)", op["gm_id1"]), ("W1 (µm)", op["w1"] * 1e6),
        ("Cgs1 (pF)", op["w1"] * std.lookup("CGS_W", VGS=op["vgs1"], VDS=op["vds1"], VSB=op["vgs2"], L=L) * 1e12),
        ("gm1/gds1 of M1", op["gm1"] / op["gds1"]), ("R1 (Ω)", op["r1"]), ("RB (Ω)", op["rb"]), ("VGS1 (V)", op["vgs1"]), ("VDS1 - VDsat1 (V)", op["vds1"] - op["vdsat1"]),
    ]
    headers = ["(gm/ID)2 (S/A)"] + [f"{g:g}" for g in TABLE_GM_ID]
    book57 = [row for name, values in BOOK_57.items() for row in [[name, *values]]]
    gate_bias = np.round(np.asarray(BOOK_57["VGS2 (V)"]) + np.asarray(BOOK_57["VGS1 (V)"]), 4)
    book57.insert(1, ["gate bias VGS2 + VGS1 (V)", *gate_bias])  # M1's gate, the sum of two of the book's rows
    book57.insert(7, ["VB = VGS1 + VGS2 (V)", *gate_bias])  # the same sum under the name that Table 5.8 gives it
    rep.table(headers, [[name, *values] for name, values in rows57],
              caption=f"Table 5.7 for {std.name}: LNA parameters against the transconductance efficiency of M2 (L = {eng(L, 'm')}, VR = {VR:g} V). The capacitances and the intrinsic gain of M1 are added to the book's rows.")
    rep.table(headers, book57,
              caption="The book's Table 5.7 as corrected by the erratum (65 nm, L = 100 nm); its gate-bias row VGS2 + VGS1 is the voltage at the gate of M1, given once by the sum and once under the name VB of Table 5.8.")
    mine = {name: np.asarray(values) for name, values in rows57}
    w_ratio = mine["W1 (µm)"] / np.asarray(BOOK_57["W1 (µm)"])
    rep.text(f"""
        M2 gets VDS2 = VDD - VR2 = {VDD - VR:g} V and its gain (5.16) follows from the lookups of GDS_ID and VGS. M1 sits at VDS1 = VDD - VR1 - VGS2 and
        VSB1 = VGS2, and its VGS1 is found by interpolating the gain (5.17) along VGS until it equals |Av2|. The trend is the book's: VGS2 is within
        {np.max(np.abs(mine['VGS2 (V)'] - BOOK_57['VGS2 (V)'])) * 1e3:.0f} mV, |Av2| within {np.max(np.abs(mine['abs(Av2)'] / BOOK_57['abs(Av2)'] - 1)) * 100:.0f} %, ID1 within
        {np.max(np.abs(mine['ID1 (mA)'] / BOOK_57['ID1 (mA)'] - 1)) * 100:.0f} %, R1 within {np.max(np.abs(mine['R1 (Ω)'] / BOOK_57['R1 (Ω)'] - 1)) * 100:.0f} % and RB within
        {np.max(np.abs(mine['RB (Ω)'] / BOOK_57['RB (Ω)'] - 1)) * 100:.0f} % of the book's at every column. M1 is wider: {w_ratio[0]:.1f} times at {TABLE_GM_ID[0]:g} S/A and {w_ratio[-1]:.1f} times
        at {TABLE_GM_ID[-1]:g} S/A. To match the gain of M2, M1 must run at (gm/ID)1 = {mine['(gm/ID)1 (S/A)'][0]:.1f} to {mine['(gm/ID)1 (S/A)'][-1]:.1f} S/A, near weak
        inversion at the high end, where its current density, and with it ID1/W1, falls quickly. The last row is the headroom of M1 over its VDsat1: it is
        {mine['VDS1 - VDsat1 (V)'][0] * 1e3:.0f} mV at {TABLE_GM_ID[0]:g} S/A, so no (gm/ID)2 below that saturates M1 at VR = {VR:g} V.
    """)

    fig, ax = figure()
    for k, (g, curve) in enumerate(zip(g_curves, nf_curves)):
        ax.plot(ratio_axis, curve, color=f"C{k}", label=f"{g:g}")
        ax.plot(ratio_axis, nf_book_curves[k], color=f"C{k}", linestyle="--", linewidth=0.8)
    ax.axhline(NF_SPEC, color="k", linestyle=":", linewidth=0.9)
    ax.set_xlabel("ID2/ID1")
    ax.set_ylabel("NF (dB)")
    ax.set_ylim(0, 5)
    ax.legend(title="(gm/ID)2 (S/A)", ncol=2)
    rep.figure(fig, "nf_ratio", f"LNA noise figure versus ID2/ID1 for various (gm/ID)2 (the book's Figure 5.20): the exact analysis (solid) and the book's formula (dashed); the dotted line is {NF_SPEC:g} dB.")

    fig, axes = figure(2, 1, size=(6.4, 6.4), sharex=True)
    for level, i2, w2 in zip(nf_levels, id2_levels, w2_levels):
        axes[0].plot(g_fine, i2 * 1e3, label=f"{level:g}")
        axes[1].plot(g_fine, w2 * 1e6)
    axes[0].set_ylabel("ID2 (mA)")
    axes[1].set_ylabel("W2 (µm)")
    axes[1].set_xlabel("(gm/ID)2 (S/A)")
    axes[0].set_ylim(0, 30)
    axes[1].set_ylim(0, 3000)
    axes[0].legend(title="NF (dB)", ncol=2)
    axes[0].set_title("(a)", loc="left")
    axes[1].set_title("(b)", loc="left")
    rep.figure(fig, "id2_w2", f"(a) ID2 and (b) W2 against (gm/ID)2 for noise figures from {nf_levels[0]:g} dB to {nf_levels[-1]:g} dB in steps of 0.1 dB (the book's Figure 5.21), from the exact analysis.")

    fig, ax = figure()
    for k, (level, fc, fb) in enumerate(zip(nf_levels, fcin_levels, fcin_book_levels)):
        ax.plot(g_fine, fc / 1e9, color=f"C{k}", label=f"{level:g}")
        ax.plot(g_fine, fb / 1e9, color=f"C{k}", linestyle="--", linewidth=0.8)
    ax.set_xlabel("(gm/ID)2 (S/A)")
    ax.set_ylabel("Cutoff of the input node (GHz)")
    ax.set_ylim(0, 10)
    ax.legend(title="NF (dB)", ncol=2)
    rep.figure(fig, "fcin", "Cutoff frequency of the input node against (gm/ID)2 for the same noise figures (the book's Figure 5.22): the -3 dB frequency of vin/vs from the exact analysis (solid) and "
                            "the book's estimate, Rin = RS/2 with Cin = Css1 + Cgg2 (dashed, sized with the book's noise formula).")
    rep.text(f"""
        Increasing ID2 lowers the noise figure at every (gm/ID)2, down to a floor that F1, F4 and the R1 term of F3 leave at infinite current:
        {nf_floor[0]:.2f} dB at (gm/ID)2 = {g_fine[0]:g} S/A and {nf_floor[-1]:.2f} dB at {g_fine[-1]:g} S/A with the exact analysis ({nf_floor_book[0]:.2f} and {nf_floor_book[-1]:.2f} dB with the book's formula, which neglects the loading of R1 by gds1).
        For each NF there is a (gm/ID)2 that minimises the width: {g_wmin[0]:.1f} S/A ({w_min[0]:.0f} µm) for {nf_levels[0]:g} dB, {g_wmin[-1]:.1f} S/A ({w_min[-1]:.0f} µm) for {nf_levels[-1]:g} dB. The exact cutoff of the input node
        along the {nf_levels[0]:g} dB curve is {fcin_levels[0][0] / 1e9:.1f} GHz at (gm/ID)2 = {g_fine[0]:g} S/A and {fcin_levels[0][-1] / 1e9:.1f} GHz at {g_fine[-1]:g} S/A, and it is lower at lower NF because ID2, and with it W2 and Cgg2, grow;
        the book's estimate, which leaves out the Miller effect and the drain node of M1, lies {np.nanmean([np.nanmean(b / c) for b, c in zip(fcin_book_levels, fcin_levels)]):.1f} times higher on average.
    """)

    cols = ["VR (V)", "VB (V)", "Av", "VDS1 (V)", "VDS2 (V)", "fT2 (GHz)", "fT1 (GHz)", "fcin (GHz)", "-3 dB of vin/vs (GHz)", "R1 (Ω)", "R2 (Ω)", "RB (Ω)", "ID1 (mA)", "ID2 (mA)", "W1 (µm)", "W2 (µm)", "VDS1 - VDsat1 (V)"]
    rep.table(cols, [[vr, dd["vb"], dd["av"], dd["vds1"], dd["vds2"], dd["ft2"] / 1e9, dd["ft1"] / 1e9, dd["fcin"] / 1e9, lna.cutoff_frequency(F_GRID, dd.ac(F_GRID)["vin_vs"]) / 1e9, dd["r1"], dd["r2"], dd["rb"],
                      dd["id1"] * 1e3, dd["id2"] * 1e3, dd["w1"] * 1e6, dd["w2"] * 1e6, dd["headroom"]] for vr, dd in designs.items()],
              caption=f"Table 5.8: design for NF = {NF_DESIGN:g} dB and (gm/ID)2 = {GM_ID2_DESIGN:g} S/A with three resistor voltage drops, ID2/ID1 from the exact analysis "
                      f"(VB = VGS1 + VGS2 is the gate voltage of M1; the erratum of p. 194 names that column VB; fT2 is a column the book does not give; fcin is the book's estimate and the next column the exact analysis).")
    k14 = TABLE_GM_ID.index(GM_ID2_DESIGN)
    bv = lambda key: BOOK_57[key][k14]  # the book's own value of Table 5.7 at (gm/ID)2 = 14 S/A, the column of its Table 5.8 row
    rep.table(
        ["Quantity", "Book, 65 nm, L = 100 nm", f"{std.name}, L = {eng(L, 'm')}"],
        [["ID1 (mA)", BOOK["id1"], d["id1"] * 1e3], ["W1 / W2", BOOK["w1"] / BOOK["w2"], d["w1"] / d["w2"]], ["ID2 (mA)", BOOK["id2"], d["id2"] * 1e3],
         ["R1 + R2, the load of the two drains (Ω)", BOOK["r1"] + BOOK["r2"], d["r1"] + d["r2"]],
         ["W2 (µm)", BOOK["w2"], d["w2"] * 1e6], ["R2 / R1", BOOK["r2"] / BOOK["r1"], d["r2"] / d["r1"]],
         ["W1 (µm)", BOOK["w1"], d["w1"] * 1e6], ["R2 (Ω)", BOOK["r2"], d["r2"]], ["R1 (Ω)", BOOK["r1"], d["r1"]],
         ["gate bias VGS2 + VGS1 (V)", 0.678 + bv("VGS1 (V)"), d["vb"]], ["RB (Ω)", BOOK["rb"], d["rb"]], ["VGS2 (V)", 0.678, d["vgs2"]],
         ["Av", BOOK["av"], d["av"]], ["fT1 (GHz)", BOOK["ft1"], d["ft1"] / 1e9], ["fcin (GHz)", BOOK["fcin"], d["fcin"] / 1e9]],
        caption=f"The VR = {VR:g} V row of Table 5.8 against the book's; the derived rows are W1/W2, R1 + R2, R2/R1 and the gate bias VGS2 + VGS1 (0.678 V + {bv('VGS1 (V)'):g} V), from the book's own values.",
    )
    rep.text(f"""
        VR = {VR:g} V is kept as in the book: with VR = 0.5 V the drain of M1 is only {designs[0.5]['headroom'] * 1e3:.0f} mV above its VDsat1 and fT1 falls to
        {designs[0.5]['ft1'] / 1e9:.1f} GHz; with 0.3 V the gain falls to Av = {designs[0.3]['av']:.2f} and ID2 rises to {designs[0.3]['id2'] * 1e3:.2f} mA. ID1 and ID2 are close to the book's ({d['id1'] * 1e3:.2f} and
        {d['id2'] * 1e3:.2f} mA against {BOOK['id1']:g} and {BOOK['id2']:g} mA) but W2 is {d['w2'] / (BOOK['w2'] * 1e-6):.1f} times the book's ({d['w2'] * 1e6:.0f} µm): the current density of this process at
        (gm/ID)2 = {GM_ID2_DESIGN:g} S/A is {d['jd2']:.1f} A/m, that of the book's Table 5.8 {BOOK['id2'] * 1e-3 / (BOOK['w2'] * 1e-6):.1f} A/m. fT1 is {d['ft1'] / 1e9:.1f} GHz against {BOOK['ft1']:g} GHz.
    """)
    rep.table(
        ["Quantity", "Sized with the book's formulas", "Sized with the exact analysis"],
        [["ID2/ID1", d_book.ratio, d.ratio], ["ID2 (mA)", d_book["id2"] * 1e3, d["id2"] * 1e3], ["W2 (µm)", d_book["w2"] * 1e6, d["w2"] * 1e6],
         ["Supply current ID1 + ID2 (mA)", d_book["itot"] * 1e3, d["itot"] * 1e3], ["NF in the middle of the band, book's formulas (dB)", d_book["NF"], d["NF"]],
         ["NF in the middle of the band, exact analysis (dB)", d_book["NF_lf"], d["NF_lf"]], ["NF at the minimum, ngspice (dB)", summary_book["nf_min"], summary["nf_min"]],
         ["NF at 1 GHz, ngspice (dB)", summary_book["nf_1g"], summary["nf_1g"]], ["Upper edge of the band with NF ≤ 2.5 dB, ngspice (GHz)", summary_book["hi"] / 1e9, summary["hi"] / 1e9]],
        caption=f"The design at VR = {VR:g} V and (gm/ID)2 = {GM_ID2_DESIGN:g} S/A for NF = {NF_DESIGN:g} dB, sized with the book's formulas and with the exact analysis, before and after.",
    )
    rep.text(f"""
        The book's formulas make the circuit noisier than it is, so they ask for too much current: sized with them the design needs ID2/ID1 = {d_book.ratio:.2f}, and ngspice gives {summary_book['nf_min']:.2f} dB at its
        lowest, {NF_DESIGN - summary_book['nf_min']:.2f} dB under the target. The exact analysis finds {d_book['NF_lf']:.2f} dB at that current and sets ID2/ID1 = {d.ratio:.2f}: ID2 falls from {d_book['id2'] * 1e3:.2f} to {d['id2'] * 1e3:.2f} mA
        ({100 * (1 - d['id2'] / d_book['id2']):.0f} % less) and W2 from {d_book['w2'] * 1e6:.0f} to {d['w2'] * 1e6:.0f} µm, and ngspice gives {summary['nf_min']:.2f} dB at its lowest, {NF_SPEC - summary['nf_min']:.2f} dB ({100 * (1 - summary['nf_min'] / NF_SPEC):.0f} %)
        under the {NF_SPEC:g} dB specification. The band with NF ≤ {NF_SPEC:g} dB ends at {summary['hi'] / 1e9:.2f} GHz instead of {summary_book['hi'] / 1e9:.2f} GHz.
    """)

    # ---- ngspice ------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    rep.text(f"""
        The circuit of Figure 5.19 with {std.name} for both transistors (M1 {eng(d['w1'], 'm')} in {std.fingers(d['w1'])} fingers, M2 {eng(d['w2'], 'm')} in
        {std.fingers(d['w2'])} fingers, L = {eng(L, 'm')}), R1 = {d['r1']:.1f} Ω, R2 = {d['r2']:.1f} Ω, RB = {d['rb']:.1f} Ω and VDD = {VDD:g} V. The op-amp of the figure is a servo
        that sets the gate of M1 so that the differential output is zero at DC and is open at every AC frequency. The source is a 1 V AC source behind
        RS = {RS:g} Ω, a 50 Ω port: S11 = 2 v(vin)/vs - 1, the gain is vod/v(vin) with vod = v(d1) - v(d2). Noise: a noise analysis at vod, referred to the source,
        gives the input-referred noise voltage density, and NF = 10 log10(inoise²/(4 k T RS)) at T = 27 °C, the circuit's temperature, so that the noise of
        RS counts once. Two more runs with R1 and R2, then RB, noiseless give F3 and F4 and, by subtraction, F1 + F2 (the two transistors).
    """)
    rep.text(f"""
        The prediction is the exact analysis: the nodal equations of the small-signal circuit with the unknowns vin, d1 and d2, solved at every frequency of the simulation. M1 (gate and bulk at AC ground) contributes
        gm, gmb, gds and the capacitances Css and Cdd of its source and drain nodes; M2 gm, gds, Cgg, Cgd and Cdd; both their thermal noise current (STH) and flicker noise current (SFL, falling as 1/f); then R1, R2, RB and the source. Every noise source
        is a current injected into the nodes, and its transfer to vod, from the inverse of the nodal matrix, gives its share of F. The tables do not hold the transcapacitances of the drain and source charges
        (the cdg, cds and csd of the PSP model; the drain charge of M2 follows the gate through Cgd2, which the analysis includes). Taking them from the operating point of the simulator instead changes the capacitance at the input,
        its cutoff and the noise figure at 1 and 2.4 GHz by at most {tc_effect:.1f} %, so the analysis uses none.
    """)
    rep.compare([
        ("(gm/ID)2 (S/A)", GM_ID2_DESIGN, op_sim["m2_gm"] / op_sim["m2_id"]),
        ("ID2 (mA)", d["id2"] * 1e3, op_sim["m2_id"] * 1e3),
        ("(gm/ID)1 (S/A)", d["gm_id1"], op_sim["m1_gm"] / op_sim["m1_id"]),
        ("ID1 (mA)", d["id1"] * 1e3, op_sim["m1_id"] * 1e3),
        ("VDS1 (V)", d["vds1"], op_sim["m1_vds"]),
        ("VGS2 (V)", d["vgs2"], op_sim["m2_vgs"]),
        ("VGS1 (V)", d["vgs1"], op_sim["m1_vgs"]),
        ("Av = vod/vin", abs(at_ex("av", f_min)), abs(at_sim("av", f_min))),
        ("abs(Av1), vd1/vin", abs(at_ex("a1", f_min)), av1),
        ("abs(Av2), vd2/vin", abs(at_ex("a2", f_min)), av2),
        ("VB (V)", d["vb"], op_sim["v(g1)"]),
        ("Cin = Css1 + Cgg2 (pF)", cin_book * 1e12, (op_sim["m1_css"] + op_sim["m2_cgg"]) * 1e12),
        ("NF at the minimum (dB)", ex_nf_min, summary["nf_min"]),
        ("F at the minimum", 10 ** (ex_nf_min / 10), 10 ** (summary["nf_min"] / 10)),
        ("F1 + F2 (M1, M2), at the frequency of the simulated minimum", ex["f12"][i_min], sim["F12"][i_min]),
        ("F3 (R1, R2), same frequency", ex["f3"][i_min], sim["F3"][i_min]),
        ("F4 (RB), same frequency", ex["f4"][i_min], sim["F4"][i_min]),
        ("NF at 1 GHz (dB)", at_ex("NF", 1e9), at_sim("NF", 1e9)),
        ("NF at 2.4 GHz (dB)", at_ex("NF", F_APP), at_sim("NF", F_APP)),
        ("Capacitance the source sees at 100 MHz, from S11 (pF)", cin_ex * 1e12, cin_sim * 1e12),
        ("-3 dB frequency of vin/vs (GHz)", f_in_ex / 1e9, f_in / 1e9),
        ("-3 dB frequency of vod/vs (GHz)", f_od_ex / 1e9, f_od / 1e9),
        ("Magnitude of S11 at 1 GHz", abs(at_ex("s11", 1e9)), abs(at_sim("s11", 1e9))),
        ("Magnitude of S11 at 2.4 GHz", abs(at_ex("s11", F_APP)), abs(at_sim("s11", F_APP))),
    ], caption=f"Design at VR = {VR:g} V, (gm/ID)2 = {GM_ID2_DESIGN:g} S/A and ID2/ID1 = {d['ratio']:.2f}: the lookups (the exact analysis for everything that depends on frequency) against ngspice. The noise rows at the minimum are at "
               f"{eng(sim['fn'][i_min], 'Hz')}, where the simulated NF is lowest.")
    rep.book_formula([
        ("NF at the minimum (dB)", d["NF"], summary["nf_min"]),
        ("F at the minimum", d["F"], 10 ** (summary["nf_min"] / 10)),
        ("F1 + F2 (M1, M2)", d["f1"] + d["f2"], sim["F12"][i_min]),
        ("F3 (R1, R2)", d["f3"], sim["F3"][i_min]),
        ("Css1 + Cgg2 (pF), against the capacitance the source sees at 100 MHz", cin_book * 1e12, cin_sim * 1e12),
        ("The same with the Miller effect on Cgd2 (pF)", cin_miller_book * 1e12, cin_sim * 1e12),
        ("fcin (GHz), against the -3 dB frequency of vin/vs", d["fcin"] / 1e9, f_in / 1e9),
        ("fcin with the Miller effect (GHz)", d["fcin_miller"] / 1e9, f_in / 1e9),
    ], caption="The book's closed forms for the same design (the noise terms of p. 270, fcin of p. 272) against ngspice; not part of the lookups' agreement.")

    fig, ax = figure()
    ax.semilogx(fn, sim["NF"], label=f"ngspice, {std.name}, (gm/ID)2 = {GM_ID2_DESIGN:g} S/A, ID2 = {eng(d['id2'], 'A')}")
    ax.semilogx(fn, ex["NF"], "k--", linewidth=1, label="exact analysis, lookups")
    rf_run = device_run[rf_label]
    ax.semilogx(rf_run["fn"], rf_run["NF"], linewidth=1, label=f"ngspice, {rfn.name} in cells of 40 µm")
    ax.axhline(NF_SPEC, color="gray", linestyle=":", linewidth=1, label=f"specification, {NF_SPEC:g} dB")
    ax.set_ylim(0, 5)
    ax.set_xlim(1e6, 1e10)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("NF (dB)")
    ax.legend(loc="upper center", fontsize=7)
    rep.figure(fig, "nf_frequency", f"Noise figure against frequency (the book's Figure 5.23): ngspice, the exact analysis and the RF nMOS for comparison; the book's formula gives {d['NF']:.2f} dB in the middle of the band.")

    fig, axes = figure(2, 1, size=(6.4, 5.6), sharex=True)
    axes[0].semilogx(f_ac, 20 * np.log10(abs(sim["s11"])), label="ngspice")
    axes[0].semilogx(f_ac, 20 * np.log10(abs(ex_ac["s11"])), "k--", linewidth=1, label="exact analysis")
    axes[0].axhline(-10, color="gray", linestyle=":", linewidth=1)
    axes[0].set_ylabel("S11 (dB)")
    axes[0].legend(fontsize=8)
    axes[1].semilogx(f_ac, abs(sim["av"]), color="C0", label="abs(vod/vin)")
    axes[1].semilogx(f_ac, abs(sim["vod"]), color="C1", label="abs(vod/vs)")
    axes[1].semilogx(f_ac, abs(ex_ac["av"]), "k--", linewidth=1)
    axes[1].semilogx(f_ac, abs(ex_ac["vod_vs"]), "k--", linewidth=1)
    axes[1].set_ylabel("Gain")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].legend()
    axes[0].set_xlim(1e6, 3e10)
    rep.figure(fig, "s11_gain", "Input reflection and voltage gain of the sized design: ngspice (solid) and the exact analysis (dashed); dotted: -10 dB.")
    s11_at = lambda f: 20 * np.log10(abs(at_sim("s11", f)))
    rep.text(f"""
        The operating point lands on the lookups (ID1 within {abs(op_sim['m1_id'] / d['id1'] - 1) * 100:.2f} %, ID2 within {abs(op_sim['m2_id'] / d['id2'] - 1) * 100:.2f} %) and the gain is
        {abs(at_sim('av', f_min)):.2f} against {abs(at_ex('av', f_min)):.2f} from the analysis. The input is matched, S11 = {s11_at(1e7):.0f} dB at 10 MHz and {s11_at(1e8):.0f} dB at 100 MHz, and it reaches -10 dB at
        {lna.crossing(f_ac, 20 * np.log10(abs(sim['s11'])), -10, rising=True) / 1e9:.2f} GHz. The simulated NF is lowest at {eng(f_min, 'Hz')}: {summary['nf_min']:.2f} dB
        against {ex_nf_min:.2f} dB from the exact analysis and {d['NF']:.2f} dB from the book's formula (the book: 2.31 dB at 0.9 GHz against 2.30 dB). It stays below {NF_SPEC:g} dB from {eng(summary['lo'], 'Hz')} to
        {eng(summary['hi'], 'Hz')} (the book: 10 MHz to 2 GHz); below the band the flicker noise of the PSP model takes over, above it the capacitances do. The analysis follows the whole curve: its NF at 1 MHz is
        {at_ex('NF', 1e6):.2f} dB against {at_sim('NF', 1e6):.2f} dB, at 10 MHz {at_ex('NF', 1e7):.2f} against {at_sim('NF', 1e7):.2f} dB, at 1 GHz {at_ex('NF', 1e9):.2f} against {at_sim('NF', 1e9):.2f} dB and at 2.4 GHz
        {at_ex('NF', F_APP):.2f} against {at_sim('NF', F_APP):.2f} dB. F4 agrees within {pct(ex['f4'][i_min], sim['F4'][i_min]):.2f} %, F3 within {pct(ex['f3'][i_min], sim['F3'][i_min]):.2f} % and F1 + F2 within {pct(ex['f12'][i_min], sim['F12'][i_min]):.1f} %
        ({sim['F12'][i_min] - ex['f12'][i_min]:+.4f} in F, simulated minus exact).
    """)
    rep.text(f"""
        What the book's formulas neglect, and by how much. The noise term F3 = (R1 + R2)/Denom takes R1 and R2 as the only loads of the drains; the output conductances of the transistors load them too: gds2 R2 = {d['gds_id2'] * d['vr2']:.2f}
        lowers the share of R2 by 1/(1 + gds2 R2)² = {1 / (1 + d['gds_id2'] * d['vr2']) ** 2:.2f}, and gds1 R1 = {d['gds1'] * d['r1']:.2f} acts the same way on R1. That makes the book's F3 {pct(sim['F3'][i_min], d['f3']):.0f} % higher than the simulated one
        and its NF {d['NF'] - summary['nf_min']:.2f} dB higher (in the book's own SPICE check the formula and the simulator differ by 0.01 dB); here the neglected loading is not small. The estimate of the input capacitance, Css1 + Cgg2 = {cin_book * 1e12:.2f} pF, leaves out two things: the Miller multiplication of Cgd2 by the gain of M2, which the
        book itself neglects ('for simplicity') and which adds {c_miller * 1e12:.2f} pF, and the capacitance Cdd1 at the drain of M1, which M1's output conductance reflects into the source node through the in-phase gain |Av1| = {a1_ex:.2f}:
        gds1 |Av1| (R1 ∥ 1/gds1) Cdd1 = {c_reflected * 1e12:.2f} pF. The three terms add up to {cin_terms * 1e12:.2f} pF, against {cin_ex * 1e12:.2f} pF from the exact analysis and {cin_sim * 1e12:.2f} pF from ngspice. With the Miller term alone the estimate
        is {cin_miller_book * 1e12:.2f} pF ({pct(cin_sim, cin_miller_book):.0f} % low), so the book's fcin = {d['fcin'] / 1e9:.2f} GHz becomes {d['fcin_miller'] / 1e9:.2f} GHz, still above the {f_in / 1e9:.2f} GHz of ngspice (exact analysis: {f_in_ex / 1e9:.2f} GHz),
        which also depends on the other poles of the circuit (vod/vs: {f_od / 1e9:.2f} GHz in ngspice, {f_od_ex / 1e9:.2f} GHz exact). The input match and the noise figure degrade with it: at 2.4 GHz S11 = {summary['s11_app']:.1f} dB and NF = {summary['nf_app']:.2f} dB.
        Example 5.5 sizes the circuit for NF ≤ 2.4 dB at 2.4 GHz.
    """)

    # ---- differences ----------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The channel length is {eng(L, 'm')}, the process's shortest, in place of 100 nm. The sizing trend of Table 5.7 and the shape of Figures 5.20 to 5.22 follow the book; the currents are close to the book's, the widths are larger (W2 is {d['w2'] / (BOOK['w2'] * 1e-6):.1f} times the book's) and fT1 is {d['ft1'] / 1e9:.1f} GHz against 22 GHz.",
        f"The corrected Table 5.7 and the erratum F = 1 + F1 + F2 + F3 + F4 are used. The thermal-noise factor γ is taken at each transistor's own bias (M1 at VGS1, VDS1 and VSB = VGS2; M2 at VDS2 = {VDD - VR:g} V); the book's code reads it at the default VDS for both.",
        f"ID2/ID1 is set with the exact analysis instead of the book's noise formula: {d['ratio']:.2f} instead of {d_book.ratio:.2f}, ID2 = {d['id2'] * 1e3:.2f} mA instead of {d_book['id2'] * 1e3:.2f} mA, W2 = {d['w2'] * 1e6:.0f} µm instead of {d_book['w2'] * 1e6:.0f} µm. The design target NF = {NF_DESIGN:g} dB is the book's; "
        f"the specification of {NF_SPEC:g} dB is met by ngspice ({summary['nf_min']:.2f} dB at the minimum) with {NF_SPEC - summary['nf_min']:.2f} dB to spare.",
        f"The simulated band of NF ≤ {NF_SPEC:g} dB ends at {eng(summary['hi'], 'Hz')} against 2 GHz in the book: the 130 nm devices are slower (fT1 = {d['ft1'] / 1e9:.1f} GHz against 22 GHz) and the input node is heavier (Section 'ngspice check').",
        "The book's F3 neglects the loading of R1 and R2 by the output conductances of the transistors, and its fcin (with or without the Miller effect) the capacitance that M1's drain node reflects into the input; the exact analysis, built from the same lookups, has both and reproduces ngspice.",
    ])

    for key, unit in (("w1", "m"), ("w2", "m"), ("id1", "A"), ("id2", "A"), ("r1", "ohm"), ("r2", "ohm"), ("rb", "ohm"), ("vb", "V"), ("av", ""), ("fcin", "Hz"), ("NF", "dB")):
        rep.value(key, d[key], unit)
    rep.value("L", L, "m")
    rep.value("device", std.name)
    rep.value("ratio", d.ratio, "")
    rep.value("ratio_book_sizing", d_book.ratio, "")
    rep.value("id2_book_sizing", d_book["id2"], "A")
    rep.value("nf_exact_min", ex_nf_min, "dB")
    rep.value("nf_ngspice_min", summary["nf_min"], "dB")
    rep.value("nf_ngspice_2g4", summary["nf_app"], "dB")
    rep.value("band_upper_2g5", summary["hi"], "Hz")
    rep.value("fcin_ngspice", f_in, "Hz")
    rep.summary(
        f"Balun LNA, NF ≤ {NF_SPEC:g} dB at 50 Ω, VDD = {VDD:g} V",
        f"W1 = {d['w1'] * 1e6:.0f} µm, W2 = {d['w2'] * 1e6:.0f} µm, L = {L * 1e6:.2f} µm, ID1 = {eng(d['id1'], 'A')}, ID2 = {eng(d['id2'], 'A')}; ngspice: NF = {summary['nf_min']:.2f} dB at "
        f"{eng(fn[i_min], 'Hz')}, ≤ {NF_SPEC:g} dB up to {eng(summary['hi'], 'Hz')}, {summary['nf_app']:.2f} dB at 2.4 GHz",
        devices=std.name,
    )
    rep.save()


if __name__ == "__main__":
    main()
