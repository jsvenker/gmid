"""Example 5.4: sizing the balun LNA of Figure 5.19 for a given noise figure.

Book: NF <= 2.5 dB at Rin = 50 ohm, VDD = 1.2 V, VR1 = VR2 = 0.4 V, L = 100 nm. Table 5.7 (corrected by the erratum)
lists the sizing against (gm/ID)2, Figures 5.20 to 5.22 show NF versus ID2/ID1, the currents and widths for NF = 2.5
to 1.8 dB and the input-node cutoff, Table 5.8 the design at NF = 2.3 dB and (gm/ID)2 = 14 S/A, and Table 5.9 and
Figure 5.23 its SPICE check. (65 nm: ID1 = 1.50 mA, ID2 = 5.24 mA, W1 = 142.7 um, W2 = 448.8 um, Av = 9.08,
fcin = 4.72 GHz; SPICE NF = 2.31 dB, below 2.5 dB from 10 MHz to 2 GHz.)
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


def main():
    std, rfn = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_rf_nmos")
    pstd, prf = tech.device("sg13_lv_pmos"), tech.device("sg13_lv_rf_pmos")

    # ---- the design flow of Section 5.4.1 with the lookups ------------------------------------------------------
    op = lna.size(std, lna.cs_stage(std, np.array(TABLE_GM_ID), L, VDD - VR), L, VR)

    g_curves = np.arange(8.0, 20.01, 2.0)
    op_curves = lna.size(std, lna.cs_stage(std, g_curves, L, VDD - VR), L, VR)
    ratio_axis = np.linspace(1, 15, 281)
    nf_curves = lna.noise_factor({k: v[:, None] for k, v in op_curves.items()}, ratio_axis[None, :])["NF"]

    g_fine = np.arange(10.0, 20.001, 0.1)
    op_fine = lna.size(std, lna.cs_stage(std, g_fine, L, VDD - VR), L, VR)
    nf_levels = np.round(np.arange(2.5, 1.79, -0.1), 1)
    id2_levels, w2_levels, fcin_levels = [], [], []
    for level in nf_levels:
        ratio, _ = lna.ratio_for_nf(op_fine, level)
        ratio = np.where(ratio > 0, ratio, np.nan)
        sec = lna.second_stage(op_fine, ratio)
        id2_levels.append(sec["id2"])
        w2_levels.append(sec["w2"])
        fcin_levels.append(lna.input_cutoff(op_fine, ratio))
    nf_floor = lna.ratio_for_nf(op_fine, 2.0)[1]
    w_min = [np.nanmin(w) * 1e6 for w in w2_levels]
    g_wmin = [g_fine[int(np.nanargmin(w))] for w in w2_levels]

    designs = {vr: lna.Design(std, std, GM_ID2_DESIGN, L, vr, nf_db=NF_DESIGN) for vr in (0.5, 0.4, 0.3)}
    d = designs[VR]

    # ---- the book's check in ngspice: the sized design -------------------------------------------------------------
    sim = lna.small_signal(d.testbench(), "ex5_04_main")
    summary = lna.noise_summary(sim, NF_SPEC, F_APP)
    i_min = int(np.argmin(sim["NF"]))
    av1, av2 = abs(sim["d1"][0] / sim["vin"][0]), abs(sim["d2"][0] / sim["vin"][0])  # the two paths' gains at the lowest frequency
    at = lambda key: lna.at_frequency(sim["fn"], sim[key], sim["fn"][i_min])
    op_sim = sim["sim"]
    ac_f = sim["f"]
    f3db = lambda y: lna.crossing(ac_f, np.abs(y) / abs(y[0]), 10 ** (-3 / 20), rising=False)
    f_in, f_d1, f_d2, f_vod = (f3db(y) for y in (sim["vin"], sim["d1"] / sim["vin"], sim["d2"] / sim["vin"], sim["vod"]))
    zin = RS * (1 + sim["s11"]) / (1 - sim["s11"])
    cin_sim = lna.at_frequency(ac_f, (1 / zin).imag / (2 * np.pi * ac_f), 1e8)  # capacitance the source sees at the input, from S11
    cin_book = d["css1"] + d["cgg2"]
    cin_miller = cin_book + d["cgd2"] * d["a2"]
    f_cin_sim = 1 / (2 * np.pi * (RS / 2) * cin_sim)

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
    rows = {}
    for label in combos:
        c, sm = choice[label], device_sum[label]
        rows[label] = {
            "L (µm)": L * 1e6, "W1 (µm)": c["w1"] * 1e6, "W2 (µm)": c["w2"] * 1e6, "ID1 (mA)": c["id1"] * 1e3, "ID2 (mA)": c["id2"] * 1e3,
            "VDS1 - VDsat1 (V)": c["headroom"], "NF lookups (dB)": c["NF"], "Re Zgate of M2 (Ω)": gate_re[label],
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
            "ID2 (mA)": h["id2"] * 1e3, "VDS1 - VDsat1 (V)": h["headroom"] if h.valid else "no solution", "NF lookups (dB)": h["NF"],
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
    length_f3 = [100 * (lna.at_frequency(r["fn"], r["F3"], s["f_min"]) / dd["f3"] - 1) for r, s, dd in zip(length_runs, length_sum, length_designs)]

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

    # ---- device choice ----------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rep.candidates(
        {**rows, **{name: {k: v for k, v in row.items()} for name, (_, _, row) in hv_rows.items()}}, winner,
        caption=f"Each LV device at (gm/ID)2 = {GM_ID2_DESIGN:g} S/A, VR = {VR:g} V, its shortest channel and the supply current {eng(i_total, 'A')} of the sizing at NF = {NF_DESIGN:g} dB; "
                f"noise from ngspice with RS as the reference. RF devices are m cells of the tables' 40 µm (20 fingers), standard ones one device with fingers of about 2 µm. "
                f"Re Zgate is the real part of the gate impedance of M2 at 1 GHz; 'f at 2.5 dB' is the upper edge of the band with NF ≤ {NF_SPEC:g} dB.",
    )
    nmos, rfmos = rows[winner], rows[rf_label]
    at_bias = dict(GM_ID=GM_ID2_DESIGN, VDS=VDD - VR, L=L)
    100 * (rfn.lookup("CGD_W", **at_bias) / std.lookup("CGD_W", **at_bias) - 1)
    100 * (rfn.lookup("CDD_W", **at_bias) / std.lookup("CDD_W", **at_bias) - 1)
    gamma_ratio = lna.gamma(pstd, **at_bias) / lna.gamma(std, **at_bias)
    hv_n = hv_rows["sg13_hv_nmos"]
    vt_hv = hv_n[0].lookup("VT", GM_ID=GM_ID2_DESIGN, VDS=VDD - VR, L=hv_n[0].lmin)
    rep.text(f"""
        The deciding figure is the width of the band in which NF stays within {NF_SPEC:g} dB (the book itself says that the band's upper edge grows when the capacitances shrink). The lookups cannot rank the n-channel
        variants, because the standard and the RF nMOS have identical DC and noise tables, so the book's formula gives {NF_DESIGN:g} dB for both; the ranking comes from ngspice. The supply of {VDD:g} V fixes the low-voltage devices: the 3.3 V
        nMOS has a threshold of {vt_hv:.2f} V, leaves only VDS1 = {hv_n[1]['vds1']:.3f} V for M1 at VR = {VR:g} V and has fT2 = {hv_n[1]['ft2'] / 1e9:.1f} GHz. The standard nMOS keeps NF ≤ {NF_SPEC:g} dB up to
        {nmos['f at 2.5 dB (GHz)']:.2f} GHz and the RF nMOS up to {rfmos['f at 2.5 dB (GHz)']:.2f} GHz (at 2.4 GHz, outside both bands, NF = {nmos['NF 2.4 GHz (dB)']:.2f} and {rfmos['NF 2.4 GHz (dB)']:.2f} dB). M2 decides, as the mixed rows
        show. The p-channel devices need {choice['sg13_lv_pmos (M1 and M2)']['w2'] / choice[winner]['w2']:.1f} times the width for the same ID2 and have {gamma_ratio:.2f} times the thermal-noise factor of the n-channel ones, so even
        the lookups give NF = {choice['sg13_lv_pmos (M1 and M2)']['NF']:.2f} dB.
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
        ["L (µm)", "W2 (µm)", "ID2 (mA)", "fcin (GHz)", "NF min (dB)", "NF 1 GHz (dB)", "NF 2.4 GHz (dB)", "f at 2.5 dB (GHz)", "F3, ngspice against lookups (%)"],
        [[dd.L * 1e6, dd["w2"] * 1e6, dd["id2"] * 1e3, dd["fcin"] / 1e9, s["nf_min"], s["nf_1g"], s["nf_app"], s["hi"] / 1e9, f3]
         for dd, s, f3 in zip(length_designs, length_sum, length_f3)],
        caption=f"Channel length of the standard nMOS at (gm/ID)2 = {GM_ID2_DESIGN:g} S/A and NF = {NF_DESIGN:g} dB (lookups); the last column is the "
                f"difference of the simulated F3 (R1, R2) from the book's formula.",
    )
    rep.text(f"""
        The shortest channel, {eng(L, 'm')}, is the one the process offers nearest to the book's 100 nm, and it also gives the widest band:
        longer channels need more width and capacitance for the same noise and the band below {NF_SPEC:g} dB shrinks from
        {length_sum[0]['hi'] / 1e9:.2f} GHz to {length_sum[-1]['hi'] / 1e9:.2f} GHz at {eng(lengths[-1], 'm')}.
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
    for g, curve in zip(g_curves, nf_curves):
        ax.plot(ratio_axis, curve, label=f"{g:g}")
    ax.axhline(NF_SPEC, color="k", linestyle="--", linewidth=0.9)
    ax.set_xlabel("ID2/ID1")
    ax.set_ylabel("NF (dB)")
    ax.set_ylim(0, 5)
    ax.legend(title="(gm/ID)2 (S/A)", ncol=2)
    rep.figure(fig, "nf_ratio", f"LNA noise figure versus ID2/ID1 for various (gm/ID)2 (the book's Figure 5.20); the dashed line is {NF_SPEC:g} dB.")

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
    rep.figure(fig, "id2_w2", f"(a) ID2 and (b) W2 against (gm/ID)2 for noise figures from {nf_levels[0]:g} dB to {nf_levels[-1]:g} dB in steps of 0.1 dB (the book's Figure 5.21).")

    fig, ax = figure()
    for level, fc in zip(nf_levels, fcin_levels):
        ax.plot(g_fine, fc / 1e9, label=f"{level:g}")
    ax.set_xlabel("(gm/ID)2 (S/A)")
    ax.set_ylabel("fcin (GHz)")
    ax.set_ylim(0, 10)
    ax.legend(title="NF (dB)", ncol=2)
    rep.figure(fig, "fcin", "Approximate cutoff frequency of the input node, Rin = RS/2 with Cin = Css1 + Cgg2 (the book's Figure 5.22).")
    rep.text(f"""
        Increasing ID2 lowers the noise figure at every (gm/ID)2, down to a floor that F1, F4 and the R1 term of F3 leave at infinite current:
        {nf_floor[0]:.2f} dB at (gm/ID)2 = {g_fine[0]:g} S/A and {nf_floor[-1]:.2f} dB at {g_fine[-1]:g} S/A. For each NF there is a (gm/ID)2 that minimises the width:
        {g_wmin[0]:.1f} S/A ({w_min[0]:.0f} µm) for {nf_levels[0]:g} dB, {g_wmin[-1]:.1f} S/A ({w_min[-1]:.0f} µm) for {nf_levels[-1]:g} dB. The cutoff of the input node falls as
        (gm/ID)2 grows, as in the book: along the {nf_levels[0]:g} dB curve from {np.nanmax(fcin_levels[0]) / 1e9:.1f} GHz to {fcin_levels[0][-1] / 1e9:.1f} GHz at (gm/ID)2 = {g_fine[-1]:g} S/A,
        and it is lower at lower NF because ID2, and with it W2 and Cgg2, grow.
    """)

    cols = ["VR (V)", "VB (V)", "Av", "VDS1 (V)", "VDS2 (V)", "fT2 (GHz)", "fT1 (GHz)", "fcin (GHz)", "R1 (Ω)", "R2 (Ω)", "RB (Ω)", "ID1 (mA)", "ID2 (mA)", "W1 (µm)", "W2 (µm)", "VDS1 - VDsat1 (V)"]
    rep.table(cols, [[vr, dd["vb"], dd["av"], dd["vds1"], dd["vds2"], dd["ft2"] / 1e9, dd["ft1"] / 1e9, dd["fcin"] / 1e9, dd["r1"], dd["r2"], dd["rb"],
                      dd["id1"] * 1e3, dd["id2"] * 1e3, dd["w1"] * 1e6, dd["w2"] * 1e6, dd["headroom"]] for vr, dd in designs.items()],
              caption=f"Table 5.8: design for NF = {NF_DESIGN:g} dB and (gm/ID)2 = {GM_ID2_DESIGN:g} S/A with three resistor voltage drops "
                      f"(VB = VGS1 + VGS2 is the gate voltage of M1; the erratum of p. 194 names that column VB; fT2 is a column the book does not give).")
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
        {designs[0.5]['ft1'] / 1e9:.1f} GHz; with 0.3 V the gain falls to Av = {designs[0.3]['av']:.2f} and ID2 rises to {designs[0.3]['id2'] * 1e3:.2f} mA. W2 is
        {d['w2'] / (BOOK['w2'] * 1e-6):.1f} times the book's ({d['w2'] * 1e6:.0f} µm): the current density of this process at (gm/ID)2 = {GM_ID2_DESIGN:g} S/A is {d['jd2']:.2f} A/m
        and ID2 is {d['id2'] / (BOOK['id2'] * 1e-3):.2f} times larger ({d['id2'] * 1e3:.2f} mA), because the thermal-noise factor γ2 = {d['gam2']:.2f} and the output
        conductance ({d['gds_id2']:.2f} S/A) leave less gain per unit of current. fT1 is {d['ft1'] / 1e9:.1f} GHz against {BOOK['ft1']:g} GHz.
    """)

    # ---- ngspice ------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    rep.text(f"""
        The circuit of Figure 5.19 with {std.name} for both transistors (M1 {eng(d['w1'], 'm')} in {std.fingers(d['w1'])} fingers, M2 {eng(d['w2'], 'm')} in
        {std.fingers(d['w2'])} fingers, L = {eng(L, 'm')}), R1 = {d['r1']:.1f} Ω, R2 = {d['r2']:.1f} Ω, RB = {d['rb']:.1f} Ω and VDD = {VDD:g} V. The op-amp of the figure is a servo
        that sets the gate of M1 so that the differential output is zero at DC and is open at every AC frequency. The source is a 1 V AC source behind
        RS = {RS:g} Ω, a 50 Ω port: S11 = 2 v(vin)/vs - 1, the gain is vod/v(vin) with vod = v(d1) - v(d2). Noise: a noise analysis at vod, referred to the source,
        gives the input-referred noise voltage density, and NF = 10 log10(inoise²/(4 k T RS)) at T = 27 °C, the circuit's temperature, so that the noise of
        RS counts once. Two more runs with R1 and R2, then RB, noiseless give F3 and F4 and, by subtraction, F1 + F2 (the two transistors). The exact rows are the circuit's low-frequency
        noise from its nodal equations with the lookups' gm, gmb and gds, which includes the output conductances.
    """)
    rep.compare([
        ("(gm/ID)2 (S/A)", GM_ID2_DESIGN, op_sim["m2_gm"] / op_sim["m2_id"]),
        ("ID2 (mA)", d["id2"] * 1e3, op_sim["m2_id"] * 1e3),
        ("(gm/ID)1 (S/A)", d["gm_id1"], op_sim["m1_gm"] / op_sim["m1_id"]),
        ("ID1 (mA)", d["id1"] * 1e3, op_sim["m1_id"] * 1e3),
        ("VDS1 (V)", d["vds1"], op_sim["m1_vds"]),
        ("VGS2 (V)", d["vgs2"], op_sim["m2_vgs"]),
        ("VGS1 (V)", d["vgs1"], op_sim["m1_vgs"]),
        ("Av = vod/vin", d["av"], abs(at("av"))),
        ("abs(Av1), vd1/vin", d["a2"], av1),
        ("abs(Av2), vd2/vin", d["a2"], av2),
        ("VB (V)", d["vb"], op_sim["v(g1)"]),
        ("Cin = Css1 + Cgg2 (pF)", cin_book * 1e12, (op_sim["m1_css"] + op_sim["m2_cgg"]) * 1e12),
        ("NF at the minimum, book's formula (dB)", d["NF"], summary["nf_min"]),
        ("NF at the minimum, exact circuit (dB)", d["NF_lf"], summary["nf_min"]),
        ("F at the minimum, book's formula", d["F"], 10 ** (summary["nf_min"] / 10)),
        ("F3 (R1, R2), book's formula", d["f3"], at("F3")),
        ("F1 + F2 (M1, M2), book's formula", d["f1"] + d["f2"], at("F12")),
        ("F1 + F2 (M1, M2), exact circuit", d["f12_lf"], at("F12")),
        ("F3 (R1, R2), exact circuit", d["f3_lf"], at("F3")),
        ("F4 (RB)", d["f4"], at("F4")),
    ], caption=f"Design at VR = {VR:g} V, (gm/ID)2 = {GM_ID2_DESIGN:g} S/A and ID2/ID1 = {d['ratio']:.2f}. The noise rows are at {eng(sim['fn'][i_min], 'Hz')}, where the "
               f"simulated NF is lowest; the book's noise formula is independent of frequency.")
    estimates = [
        ("Capacitance at the input as the source sees it (S11 at 100 MHz), against Css1 + Cgg2 (pF)", cin_book * 1e12, cin_sim * 1e12),
        ("The same against Css1 + Cgg2 with the Miller effect on Cgd2 (pF)", cin_miller * 1e12, cin_sim * 1e12),
        ("fcin against the -3 dB frequency of vin/vs (GHz)", d["fcin"] / 1e9, f_in / 1e9),
        ("fcin with the Miller effect against the same (GHz)", d["fcin_miller"] / 1e9, f_in / 1e9),
    ]
    rep.table(["Hand estimate of the input node", "Estimate", "ngspice", "Difference"], [[q, e, s, f"{100 * (s / e - 1):+.1f} %"] for q, e, s in estimates],
              caption="The book's estimate of the input node (a first-order RC built from the capacitances of the lookups) against the simulation. It is a simplification of the circuit's "
                      "response, not a prediction of the tables, and is kept apart from the lookup-against-ngspice table above.")

    fig, ax = figure()
    ax.semilogx(sim["fn"], sim["NF"], label=f"{std.name}, (gm/ID)2 = {GM_ID2_DESIGN:g} S/A, ID2 = {eng(d['id2'], 'A')}")
    rf_run = device_run[rf_label]
    ax.semilogx(rf_run["fn"], rf_run["NF"], linewidth=1, label=f"{rfn.name} in cells of 40 µm")
    ax.axhline(d["NF"], color="k", linestyle="--", linewidth=1, label=f"lookups, {d['NF']:.2f} dB")
    ax.axhline(NF_SPEC, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(0, 5)
    ax.set_xlim(1e6, 1e10)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("NF (dB)")
    ax.legend(loc="upper center", fontsize=7)
    rep.figure(fig, "nf_frequency", f"Simulated noise figure against frequency (the book's Figure 5.23), with the RF nMOS for comparison; dotted: {NF_SPEC:g} dB.")

    fig, axes = figure(2, 1, size=(6.4, 5.6), sharex=True)
    axes[0].semilogx(ac_f, 20 * np.log10(abs(sim["s11"])))
    axes[0].axhline(-10, color="gray", linestyle=":", linewidth=1)
    axes[0].set_ylabel("S11 (dB)")
    axes[1].semilogx(ac_f, abs(sim["av"]), label="abs(vod/vin)")
    axes[1].semilogx(ac_f, abs(sim["vod"]), label="abs(vod/vs)")
    axes[1].set_ylabel("Gain")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].legend()
    axes[0].set_xlim(1e6, 3e10)
    rep.figure(fig, "s11_gain", "Input reflection and voltage gain of the sized design in ngspice (dotted: -10 dB).")
    s11_at = lambda f: 20 * np.log10(abs(lna.at_frequency(ac_f, sim["s11"], f)))
    rep.text(f"""
        The operating point lands on the lookups (ID1 within {abs(op_sim['m1_id'] / d['id1'] - 1) * 100:.2f} %, ID2 within {abs(op_sim['m2_id'] / d['id2'] - 1) * 100:.2f} %) and the gain is
        {abs(at('av')):.2f} against {d['av']:.2f}. The input is matched, S11 = {s11_at(1e7):.0f} dB at 10 MHz and {s11_at(1e8):.0f} dB at 100 MHz, and it reaches -10 dB at
        {lna.crossing(ac_f, 20 * np.log10(abs(sim['s11'])), -10, rising=True) / 1e9:.2f} GHz. The simulated NF is lowest at {eng(sim['fn'][i_min], 'Hz')}: {summary['nf_min']:.2f} dB
        against {d['NF']:.2f} dB from the lookups (the book: 2.31 dB at 0.9 GHz against 2.30 dB). It stays below {NF_SPEC:g} dB from {eng(summary['lo'], 'Hz')} to
        {eng(summary['hi'], 'Hz')} (the book: 10 MHz to 2 GHz); below the band the flicker noise of the PSP model takes over, above it the capacitances do.
        The noise rows say where the lookups differ: F4 is exact and F1 + F2 agrees within {abs(at('F12') / (d['f1'] + d['f2']) - 1) * 100:.1f} %, but F3 is
        {abs(at('F3') / d['f3'] - 1) * 100:.0f} % lower in ngspice, which is the {d['NF'] - summary['nf_min']:.2f} dB. The book's F3 = (R1 + R2)/Denom takes R1 and R2 as the only loads of
        the drains, whereas the output conductances of the transistors load them: gds2 R2 = {d['gds_id2'] * d['vr2']:.2f} lowers the share of R2 by 1/(1 + gds2 R2)² =
        {1 / (1 + d['gds_id2'] * d['vr2']) ** 2:.2f}, and the conductance of M1 acts on R1. The exact nodal analysis with the lookups' small-signal parameters includes all of that and agrees with
        ngspice: F3 within {abs(at('F3') / d['f3_lf'] - 1) * 100:.1f} %, NF within {abs(d['NF_lf'] - summary['nf_min']):.2f} dB ({d['NF_lf']:.2f} dB against {summary['nf_min']:.2f} dB). The difference shrinks with the channel length
        (last column of the length table).
    """)
    rep.text(f"""
        The cutoff of the input node, which the book's fcin estimates, is {f_in / 1e9:.2f} GHz in ngspice (the -3 dB frequency of vin/vs; vod/vs gives {f_vod / 1e9:.2f} GHz, the outputs d1 and d2 {f_d1 / 1e9:.1f} and {f_d2 / 1e9:.1f} GHz)
        against fcin = {d['fcin'] / 1e9:.2f} GHz, or {d['fcin_miller'] / 1e9:.2f} GHz when the gate-drain capacitance of M2 counts 1 + |Av2| times instead of once. The reason is the capacitance at the input: from S11 the source sees
        {cin_sim * 1e12:.2f} pF at low frequency, {cin_sim / cin_book:.1f} times Css1 + Cgg2 and {cin_sim / cin_miller:.2f} times the Miller-corrected sum, and RS/2 with that capacitance gives {f_cin_sim / 1e9:.2f} GHz. The input match and the noise
        figure degrade with it: at 2.4 GHz S11 = {summary['s11_app']:.1f} dB and NF = {summary['nf_app']:.2f} dB. Example 5.5 sizes the circuit for NF ≤ 2.4 dB at 2.4 GHz.
    """)

    # ---- differences ----------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The channel length is {eng(L, 'm')}, the process's shortest, in place of 100 nm. The sizing trend of Table 5.7 and the shape of Figures 5.20 to 5.22 follow the book; the widths and currents are larger and fT1 is {d['ft1'] / 1e9:.1f} GHz against 22 GHz.",
        f"The corrected Table 5.7 and the erratum F = 1 + F1 + F2 + F3 + F4 are used. The thermal-noise factor γ is taken at each transistor's own bias (M1 at VGS1, VDS1 and VSB = VGS2; M2 at VDS2 = {VDD - VR:g} V); the book's code reads it at the default VDS for both.",
        f"The specification is kept: NF ≤ {NF_SPEC:g} dB is met by the design (lookups {d['NF']:.2f} dB, ngspice {summary['nf_min']:.2f} dB at its lowest). The simulated band of NF ≤ {NF_SPEC:g} dB ends at {eng(summary['hi'], 'Hz')} against 2 GHz in the book, because the 130 nm LV devices are slower than the book's 65 nm ones (fT2 = {d['ft2'] / 1e9:.1f} GHz at this inversion level).",
        "The book's F3 neglects the loading of R1 and R2 by the output conductance of the transistors; the lookup NF is that much higher than ngspice's, and the exact nodal analysis closes the gap.",
        f"The book's fcin neglects the Miller effect. The source sees {cin_sim * 1e12:.2f} pF at the input, {cin_sim / cin_book:.1f} times Css1 + Cgg2 and {cin_sim / cin_miller:.2f} times the sum with the Miller effect; the -3 dB frequency of the input node ({f_in / 1e9:.2f} GHz) is still below the {f_cin_sim / 1e9:.2f} GHz that RS/2 gives with that capacitance, because other poles add to it.",
    ])

    for key, unit in (("w1", "m"), ("w2", "m"), ("id1", "A"), ("id2", "A"), ("r1", "ohm"), ("r2", "ohm"), ("rb", "ohm"), ("vb", "V"), ("av", ""), ("fcin", "Hz"), ("NF", "dB")):
        rep.value(key, d[key], unit)
    rep.value("L", L, "m")
    rep.value("device", std.name)
    rep.value("nf_ngspice_min", summary["nf_min"], "dB")
    rep.value("nf_ngspice_2g4", summary["nf_app"], "dB")
    rep.value("band_upper_2g5", summary["hi"], "Hz")
    rep.value("fcin_ngspice", f_in, "Hz")
    rep.summary(
        f"Balun LNA, NF ≤ {NF_SPEC:g} dB at 50 Ω, VDD = {VDD:g} V",
        f"W1 = {d['w1'] * 1e6:.0f} µm, W2 = {d['w2'] * 1e6:.0f} µm, L = {L * 1e6:.2f} µm, ID1 = {eng(d['id1'], 'A')}, ID2 = {eng(d['id2'], 'A')}; ngspice: NF = {summary['nf_min']:.2f} dB at "
        f"{eng(sim['fn'][i_min], 'Hz')}, ≤ {NF_SPEC:g} dB up to {eng(summary['hi'], 'Hz')}, {summary['nf_app']:.2f} dB at 2.4 GHz",
        devices=std.name,
    )
    rep.save()


if __name__ == "__main__":
    main()
