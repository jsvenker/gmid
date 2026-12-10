"""Example 5.5: the balun LNA of Figure 5.24 sized for minimum second-harmonic distortion.

Book: redesign the LNA of Example 5.4 for the least HD2 while the noise figure stays at 2.4 dB up to 2.4 GHz. L = 80 nm,
VR1 = 0.3 V; VDS2 and with it VR2 follow from the HD2 null of the common-source stage (Example 4.5), the rest of the flow is
that of Example 5.4. With ID2/ID1 = 11 (65 nm): W1 = 163.1 um, W2 = 256.4 um, R1 = 196.5 ohm, R2 = 40.65 ohm, RB = 443.7 ohm,
VG1 = 1.278 V, VGS2 = 0.678 V, VDS2 = 0.515 V, fcin = 7.02 GHz, fT1 = 24.57 GHz, fT2 = 73.4 GHz (Table 5.10); SPICE: ID1 = 1.53 mA,
ID2 = 16.8 mA, (gm/ID)1 = 14.27, (gm/ID)2 = 7.34, Av = 6.96, NF = 2.14 dB at 1 GHz and 2.21 dB at 2.4 GHz, IIP2 = 37.7 dBm (Table 5.11),
P1dB = -8.7 dBm, second harmonic -90.8 dBm next to -23.1 dBm of fundamental for an input of -30 dBm (Figure 5.26).

Here (gm/ID)2 and ID2/ID1 are chosen with the exact small-signal analysis of the circuit (`_lna.ac_solve`, built from the lookups):
along the HD2 null, the pair with the least supply current whose noise figure at 2.4 GHz is NF_DESIGN.
"""

import numpy as np

import _lna as lna
from bookkit import Report, eng, figure, tech

L = 0.13e-6  # the shortest LV channel, in place of the book's 80 nm
VDD, RS = lna.VDD, lna.RS
VR1 = 0.3
NF_SPEC, F_APP = 2.4, 2.4e9
NF_DESIGN = 2.2  # dB at 2.4 GHz that the sizing aims at, from the exact analysis (the book's own SPICE run gives 2.21 dB)
BOOK_RATIO = 11.0  # ID2/ID1 of the book's design: its compromise between noise and bandwidth
BEFORE = dict(g2=7.5, ratio=BOOK_RATIO)  # the sizing of the first version of this section: the book's ratio, (gm/ID)2 at the lowest NF of ngspice for it
HEADROOM_MIN = 0.05  # V that M1's drain keeps above VDsat1 (a margin chosen here; the book only asks for VDS1 > VDsat1)
F_HD, PIN_REF, RREF = 1e8, -30.0, 500.0  # the distortion tone; the book's reference input; the resistance behind its dBm axis
POLY_RSQ = 7.0  # ohm per square of the PDK's silicided gate poly
PINS = np.arange(-40.0, 20.01, 2.5)  # Figure 5.26's range
PINS_CAND = np.array([-30.0, -20.0, -15.0, -10.0, -7.5, -5.0, -2.5, 0.0, 5.0])
FLOOR_LIMIT = -95.0  # dBc: below this the minimum of HD2 against R2 is not resolved (the five points of the fit lie 0.25 % or more from the null)
BOOK = dict(w1=163.1, w2=256.4, r1=196.5, r2=40.65, rb=443.7, vg1=1.278, vgs2=0.678, vds2=0.515, fcin=7.02, ft1=24.57, ft2=73.4,
            id1=1.53, id2=16.8, gm_id1=14.26, gm_id2=7.38, av=6.98, nf=2.29)  # Table 5.10 and the Matlab column of Table 5.11
BOOK_SPICE = dict(id1=1.53, id2=16.8, gm_id1=14.27, gm_id2=7.34, av=6.96, nf_1g=2.14, nf_24=2.21, iip2=37.7, p1db=-8.7,
                  fund_out=-23.1, second_out=-90.8)  # SPICE column of Table 5.11 and Figure 5.26


def tag_of(label):
    return "".join(c if c.isascii() and c.isalnum() else "_" for c in label)[:36]


def pct(predicted, simulated):
    """The size of the difference of a simulated value from the prediction, in percent."""
    return abs(100 * (simulated / predicted - 1))


def design(mos1, mos2, g2, L, itot=None, ratio=None, vr1=VR1):
    """The sizing of the example for (gm/ID)2 = g2: VDS2 from the HD2 null of M2's table, then the flow of Example 5.4.
    Give the ratio ID2/ID1, or the total current (the ratio follows from ID1, which does not depend on it). Returns the
    design (None where M2 has no null) and the null's [VDS2, VGS2, |a1|]."""
    null = lna.hd2_null(mos2, np.array([g2]), L)[0]
    if not np.all(np.isfinite(null)):
        return None, null
    if ratio is None:
        ratio = itot / lna.Design(mos1, mos2, g2, L, vr1, vds2=null[0], ratio=1.0)["id1"] - 1
    return lna.Design(mos1, mos2, g2, L, vr1, vds2=null[0], ratio=ratio), null


def evaluate(label, mos1, mos2, polarity, cell, g2, itot, pins, breakdown=False):
    """One device combination: sized at the HD2 null of its M2 for the supply current `itot`, then simulated: the noise
    figure, the harmonics over `pins` at 100 MHz (fundamental, HD2, P1dB, IIP2 from the point at PIN_REF), and where R2 puts
    the lowest HD2 and how low that is (`lna.hd2_trim`)."""
    d, null = design(mos1, mos2, g2, L, itot=itot)
    kw = {} if cell is None else {"cell": cell}
    tb = d.testbench("drop", polarity, **kw)
    tag = tag_of(label)
    small = lna.small_signal(tb, f"ex5_05_dev_{tag}", breakdown=breakdown)
    sweep = lna.power_sweep(tb, f"ex5_05_devp_{tag}", pins, f0=F_HD)
    trim = lna.hd2_trim(tb, f"ex5_05_devk_{tag}", PIN_REF, f0=F_HD)
    i_ref = int(np.argmin(abs(sweep["pin"] - PIN_REF)))
    hd2 = 20 * np.log10(sweep["h2"][i_ref] / sweep["h1"][i_ref])
    gain_db = lna.dbm(sweep["h1"], RREF) - sweep["pin"]
    # R2 1 % off its optimum: the part that R2 cancels grows linearly with the error, the remainder stays
    off = 10 * np.log10(trim["slope"] ** 2 * 0.01 ** 2 + 10 ** (trim["floor"] / 10))
    return dict(label=label, design=d, null=null, tb=tb, small=small, sm=lna.noise_summary(small, NF_SPEC, F_APP), sweep=sweep, i_ref=i_ref,
                hd2=hd2, iip2=PIN_REF - hd2, p1db=lna.compression_point(sweep["pin"], gain_db), trim=trim, k0=trim["k0"], floor=trim["floor"],
                hd2_off=float(off), sim_id2=small["sim"]["m2_id"], sim_vds2=small["sim"]["m2_vds"])


def main():
    std, rfn = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_rf_nmos")
    pstd, prf = tech.device("sg13_lv_pmos"), tech.device("sg13_lv_rf_pmos")

    # ---- the HD2 null and M1 for a range of (gm/ID)2 (the Matlab loop of p. 276) -----------------------------------------
    g_axis = np.arange(5.0, 14.001, 0.25)
    null_axis = lna.hd2_null(std, g_axis, L)
    ok = np.isfinite(null_axis[:, 0])
    g_ok = g_axis[ok]
    op_axis = lna.size(std, lna.cs_stage(std, g_ok, L, null_axis[ok, 0]), L, VR1)
    head_axis = op_axis["vds1"] - op_axis["vdsat1"]
    g_table = np.array([6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0])
    null_tab = lna.hd2_null(std, g_table, L)
    op_tab = lna.size(std, lna.cs_stage(std, g_table, L, null_tab[:, 0]), L, VR1)
    a1_check = float(np.max(np.abs(op_tab["a2"] / null_tab[:, 2] - 1)))

    # ---- ID2/ID1 for NF = NF_DESIGN at 2.4 GHz from the exact analysis, at every (gm/ID)2 of the null -------------------------
    ratio_nf = lna.ratio_for_nf_at(op_axis, NF_DESIGN, F_APP)
    itot_axis = op_axis["id1"] * (1 + ratio_nf)
    eligible_axis = np.isfinite(head_axis) & (head_axis >= HEADROOM_MIN) & np.isfinite(itot_axis)
    k_best = int(np.nanargmin(np.where(eligible_axis, itot_axis, np.nan)))
    k_free = int(np.nanargmin(np.where(np.isfinite(itot_axis), itot_axis, np.nan)))  # the same without the headroom condition
    g2, ratio2 = float(g_ok[k_best]), float(ratio_nf[k_best])
    g_reach = float(g_ok[np.isfinite(ratio_nf)][-1])  # the highest (gm/ID)2 at which some ID2/ID1 reaches NF_DESIGN

    d, null = design(std, std, g2, L, ratio=ratio2)
    itot = d["itot"]
    d_before, _ = design(std, std, BEFORE["g2"], L, ratio=BEFORE["ratio"])

    # the noise figure against ID2/ID1 for some (gm/ID)2 along the null: the book's formula, the exact analysis at low frequency and at 2.4 GHz
    ratio_axis = np.linspace(1, 20, 191)
    g_curves = np.array([6.5, 7.0, 7.5, 8.0, 9.0, 10.0])
    op_curves = lna.size(std, lna.cs_stage(std, g_curves, L, lna.hd2_null(std, g_curves, L)[:, 0]), L, VR1)
    columns = {k: v[:, None] for k, v in op_curves.items()}
    p_curves = lna.ac_parameters(columns, ratio_axis[None, :])
    nf_book_curves = lna.noise_factor(columns, ratio_axis[None, :])["NF"]
    nf_lf_curves = lna.ac_solve(p_curves, [lna.LF], flicker=False)["NF"][..., 0]
    nf_24_curves = lna.ac_solve(p_curves, [F_APP])["NF"][..., 0]
    head_curves = op_curves["vds1"] - op_curves["vdsat1"]

    # ngspice on a grid of the same plane, to check the exact analysis at 2.4 GHz (12 points per decade: a check, not a basis of the choice)
    g_scan = np.unique(np.append(np.arange(6.0, 10.01, 0.5), g2))
    ratio_scan = np.unique(np.round(np.append([3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0], ratio2), 3))
    null_scan = lna.hd2_null(std, g_scan, L)
    op_scan = lna.size(std, lna.cs_stage(std, g_scan, L, null_scan[:, 0]), L, VR1)
    nf_scan = lna.scan(std, std, op_scan, ratio_scan, L, "drop", "ex5_05_scan", freqs=(F_APP,))[:, :, 0]
    nf_scan_ex = lna.ac_solve(lna.ac_parameters({k: v[:, None] for k, v in op_scan.items()}, ratio_scan[None, :]), [F_APP])["NF"][..., 0]
    head_scan = op_scan["vds1"] - op_scan["vdsat1"]
    eligible_scan = np.isfinite(head_scan) & (head_scan >= HEADROOM_MIN)
    usable = eligible_scan[:, None] & np.isfinite(nf_scan) & np.isfinite(nf_scan_ex)
    scan_diff = np.where(usable, np.abs(nf_scan / nf_scan_ex - 1), 0.0)
    k_worst, j_worst = np.unravel_index(int(np.argmax(scan_diff)), scan_diff.shape)

    # ---- every device combination the circuit could use, at the same supply current ------------------------------------------
    combos = {
        "sg13_lv_nmos (M1 and M2)": (std, std, "n", None),
        "sg13_lv_rf_nmos, cells of 40 µm (M1 and M2)": (rfn, rfn, "n", 40e-6),
        "sg13_lv_rf_nmos, cells of 10 µm (M1 and M2)": (rfn, rfn, "n", 10e-6),
        "M1 sg13_lv_nmos, M2 sg13_lv_rf_nmos (40 µm)": (std, rfn, "n", 40e-6),
        "M1 sg13_lv_rf_nmos (40 µm), M2 sg13_lv_nmos": (rfn, std, "n", 40e-6),
        "sg13_lv_pmos (M1 and M2)": (pstd, pstd, "p", None),
        "sg13_lv_rf_pmos, cells of 40 µm (M1 and M2)": (prf, prf, "p", 40e-6),
        "sg13_lv_rf_pmos, cells of 10 µm (M1 and M2)": (prf, prf, "p", 10e-6),
    }
    base = "sg13_lv_nmos (M1 and M2)"
    cand = {}
    for label, (m1, m2, pol, cell) in combos.items():
        cand[label] = evaluate(label, m1, m2, pol, cell, g2, itot, PINS if label == base else PINS_CAND, breakdown=label == base)
    before = evaluate("sizing of the first version", std, std, "n", None, BEFORE["g2"], d_before["itot"], PINS)
    hv = {}
    for name in ("sg13_hv_nmos", "sg13_hv_pmos"):
        mos = tech.device(name)
        h, h_null = design(mos, mos, g2, mos.lmin, itot=itot)
        hv[name] = (mos, h, h_null, lna.cs_stage(mos, g2, mos.lmin, h_null[0]) if np.isfinite(h_null[0]) else None)
    feasible = {label: c for label, c in cand.items() if c["sm"]["nf_app"] <= NF_SPEC}
    winner = min(feasible, key=lambda label: feasible[label]["sm"]["nf_app"])

    main_run = cand[base]
    tb, sim, sweep, sm = main_run["tb"], main_run["small"], main_run["sweep"], main_run["sm"]
    ops = sim["sim"]
    f_ac, fn = sim["f"], sim["fn"]  # ngspice steps the decades of its AC and noise analyses slightly differently (up to 0.5 % apart)
    noise_keys = ("F", "NF", "F3", "F4", "F12", "f3", "f4", "f12")
    i_min = int(np.argmin(sim["NF"]))
    f_min = fn[i_min]
    ex, ex_ac = d.ac(fn), d.ac(f_ac)  # the exact analysis at the frequencies of the noise and of the AC analysis
    at_sim = lambda key, f0: lna.at_frequency(fn if key in noise_keys else f_ac, sim[key], f0)
    at_ex = lambda key, f0: lna.at_frequency(fn if key in noise_keys else f_ac, (ex if key in noise_keys else ex_ac)[key], f0)
    fs11, s11_sp = lna.sp_s11(tb, "ex5_05_sp")
    av1 = lna.at_frequency(f_ac, np.abs(sim["d1"] / sim["vin"]), f_min)
    av2 = lna.at_frequency(f_ac, np.abs(sim["d2"] / sim["vin"]), f_min)
    f3db = lambda y: lna.crossing(f_ac, np.abs(y) / abs(y[0]), 10 ** (-3 / 20), rising=False)
    f_d1, f_d2 = f3db(sim["d1"] / sim["vin"]), f3db(sim["d2"] / sim["vin"])
    f_in, f_od = sim["f3_in"], sim["f3_od"]
    f_in_ex, f_od_ex = lna.cutoff_frequency(f_ac, ex_ac["vin_vs"]), lna.cutoff_frequency(f_ac, ex_ac["vod_vs"])
    cin_sim, cin_ex = at_sim("cin", 1e8), at_ex("cin", 1e8)  # the capacitance the source sees at the input, from S11
    ex_nf_min = float(np.min(ex["NF"]))
    # the capacitance the source sees: the book's estimate and the two terms it leaves out
    a1_ex, a2_ex = abs(ex_ac["a1"][0]), abs(ex_ac["a2"][0])
    cin_book = d["css1"] + d["cgg2"]
    cin_miller = cin_book + d["cgd2"] * d["a2"]
    c_miller = d["cgd2"] * a2_ex  # Cgd2 multiplied by the gain of M2
    c_reflected = d["gds1"] * a1_ex / (1 / d["r1"] + d["gds1"]) * d["cdd1"]  # the drain node of M1 seen through gds1 and the in-phase gain
    cin_terms = cin_book + c_miller + c_reflected
    # what the tables lack (transcapacitances of the drain and source charges), taken from the operating point of the simulator
    ex_tc = d.ac(f_ac, **lna.psp_transcapacitances(tb, "ex5_05_tc"))
    tc_effect = 100 * max(abs(lna.at_frequency(f_ac, ex_tc["cin"], 1e8) / cin_ex - 1), abs(lna.cutoff_frequency(f_ac, ex_tc["vin_vs"]) / f_in_ex - 1),
                          abs(lna.at_frequency(f_ac, ex_tc["NF"], 1e9) / at_ex("NF", 1e9) - 1), abs(lna.at_frequency(f_ac, ex_tc["NF"], F_APP) / at_ex("NF", F_APP) - 1))
    nf_before_ex = lna.at_frequency(fn, d_before.ac(fn)["NF"], F_APP)

    # ---- distortion of the sized design: M2 alone, M1 linearized, the load resistor around the null --------------------------------
    p_fund, p_second = lna.dbm(sweep["h1"], RREF), lna.dbm(sweep["h2"], RREF)
    i_ref = main_run["i_ref"]
    hd2_ref, iip2, p1db = main_run["hd2"], main_run["iip2"], main_run["p1db"]
    hd3_ref = 20 * np.log10(sweep["h3"][i_ref] / sweep["h1"][i_ref])
    pin = sweep["pin"]
    line1 = pin + (p_fund[i_ref] - pin[i_ref])  # first-order line through the point at PIN_REF
    line2 = 2 * pin + (p_second[i_ref] - 2 * pin[i_ref])  # second-order line through it
    above = np.nonzero(p_second - line2 > 3.0)[0]
    pin_dev = float(pin[above[0] - 1]) if len(above) and above[0] > 0 else float("nan")  # last power on the second-order line (3 dB)
    vin_ref = sweep["vin1"][i_ref]
    alone = lna.stage_harmonics(std, d["w2"], L, d["vgs2"], d["vds2"], d["r2"], vin_ref, "ex5_05_alone", f0=F_HD)
    hd2_alone = 20 * np.log10(alone["h"][2] / alone["h"][1])
    lin = lna.transient_harmonics(d.testbench("drop", linear_m1=True), "ex5_05_lin", PIN_REF, f0=F_HD)
    hd2_lin = 20 * np.log10(lin["vod"][2] / lin["vod"][1])
    kappa = np.round(np.arange(0.85, 1.1501, 0.01), 2)
    a1_k, a2_k = lna.hd2_terms(std, L, d["vgs2"], d["vds2"], d["vr2"] * kappa)
    hd2_lookup = 20 * np.log10(np.maximum(abs(a2_k), 1e-12) * vin_ref / (2 * abs(a1_k)))
    hd2_look1 = float(hd2_lookup[int(np.argmin(abs(kappa - 1)))])
    jobs = [(lambda k=k: lna.stage_harmonics(std, d["w2"], L, d["vgs2"], d["vds2"], d["r2"] * k, vin_ref, f"ex5_05_k{int(round(k * 100))}", f0=F_HD)) for k in kappa]
    jobs += [(lambda k=k: lna.transient_harmonics(tb.scaled(k), f"ex5_05_kl{int(round(k * 100))}", PIN_REF, f0=F_HD)) for k in kappa]
    runs = lna.run_parallel(jobs)
    for r in runs:
        if isinstance(r, Exception):
            raise r
    hd2_stage = np.array([20 * np.log10(r["h"][2] / r["h"][1]) for r in runs[:len(kappa)]])
    hd2_full = np.array([20 * np.log10(r["vod"][2] / r["vod"][1]) for r in runs[len(kappa):]])
    # the same measurement with the tight tolerances of the standard model (the RF cells do not run with them)
    tight = lna.transient_harmonics(tb, "ex5_05_tight", PIN_REF, f0=F_HD, options=".options reltol=1e-6 abstol=1e-12 vntol=1e-9 trtol=1")
    hd2_tight = 20 * np.log10(tight["vod"][2] / tight["vod"][1])
    leak = d["leak"]

    # ---- the layout of the standard device: gate resistance that the model does not have --------------------------------------
    w21 = d["w2"] / d["w1"]  # Rg of M1 is that of M2 times W2/W1 for the same layout
    rg_poly = d.poly_gate_r(POLY_RSQ)
    rf_cells = {cell: lna.Design(rfn, rfn, g2, L, VR1, vds2=null[0], ratio=d.ratio) for cell in (40e-6, 10e-6)}
    rg_re = {cell: (lna.gate_resistance(rfn, dd["w1"], L, dd["vgs1"], dd["vds1"], f"ex5_05_zg1_{int(cell * 1e6)}", cell=cell),
                    lna.gate_resistance(rfn, dd["w2"], L, dd["vgs2"], dd["vds2"], f"ex5_05_zg2_{int(cell * 1e6)}", cell=cell)) for cell, dd in rf_cells.items()}
    rg_cases = [("standard, PDK model (no gate resistance)", {})]
    rg_cases += [("standard, poly of the fingers", {"1": rg_poly["1"], "2": rg_poly["2"]})]
    rg_cases += [(f"standard, {r:g} Ω at M2", {"1": r * w21, "2": r}) for r in (0.5, 1.0, 2.0, 5.0, 10.0)]
    rg_runs = lna.run_parallel([(lambda k=k, r=r: lna.small_signal(d.testbench("drop", gate_r=r), f"ex5_05_rg{k}", breakdown=False)) for k, (_, r) in enumerate(rg_cases)])
    for r in rg_runs:
        if isinstance(r, Exception):
            raise r
    rg_rows = []
    for (label, r), res in zip(rg_cases, rg_runs):
        s = lna.noise_summary(res, NF_SPEC, F_APP)
        rg_rows.append([label, r.get("1", 0.0), r.get("2", 0.0), s["nf_1g"], s["nf_app"], s["hi"] / 1e9, s["s11_app"]])
    for cell in rg_re:
        c = cand[f"sg13_lv_rf_nmos, cells of {int(cell * 1e6)} µm (M1 and M2)"]
        rg_rows.append([f"RF nMOS in cells of {cell * 1e6:.0f} µm ({lna.cells(rfn, d['w2'], cell)} for M2)", rg_re[cell][0], rg_re[cell][1],
                        c["sm"]["nf_1g"], c["sm"]["nf_app"], c["sm"]["hi"] / 1e9, c["sm"]["s11_app"]])
    sweep_rows = sorted((row[2], row[4]) for row in rg_rows[:len(rg_cases)])
    rg_limit = float(np.interp(NF_SPEC, [v for _, v in sweep_rows], [r for r, _ in sweep_rows])) if sweep_rows[-1][1] > NF_SPEC else float("nan")

    # ======================================================================================================================
    rep = Report("5.5", "Sizing the LNA for minimum HD2", pages="275-279")
    rep.text(f"""
        Book: the LNA of Example 5.4 is sized again for the lowest second-harmonic distortion of its common-source stage M2, with
        NF ≤ {NF_SPEC:g} dB up to 2.4 GHz. The channels shrink to 80 nm for bandwidth and VR1 = {VR1:g} V leaves the drain of M1 room to swing. VR2, and with
        it VDS2, is no longer free: it is the load drop that nulls HD2 of M2 (the conditions (5.19) and (5.20) of Example 4.5). Because VR1 ≠ VR2 now, the
        circuit of Figure 5.24 couples the outputs through capacitors to buffers and uses a replica of the common-gate stage to keep the differential output
        at zero DC. Everything else follows Example 5.4. The book's 65 nm design at ID2/ID1 = {BOOK_RATIO:g} has VDS2 = {BOOK['vds2']:g} V, VGS2 = {BOOK['vgs2']:g} V and VG1 = {BOOK['vg1']:g} V, R2 = {BOOK['r2']:g} Ω,
        RB = {BOOK['rb']:g} Ω, R1 = {BOOK['r1']:g} Ω, fcin = {BOOK['fcin']:g} GHz, W2 = {BOOK['w2']:g} µm and W1 = {BOOK['w1']:g} µm (Table 5.10). SPICE gives
        NF = {BOOK_SPICE['nf_1g']:g} dB at 1 GHz and {BOOK_SPICE['nf_24']:g} dB at 2.4 GHz, IIP2 = {BOOK_SPICE['iip2']:g} dBm (Table 5.11), P1dB = {BOOK_SPICE['p1db']:g} dBm, and for an input of
        -30 dBm at 100 MHz a second harmonic of {BOOK_SPICE['second_out']:g} dBm next to a fundamental of {BOOK_SPICE['fund_out']:g} dBm (Figure 5.26).
    """)
    rep.text(f"""
        What differs here: as in Example 5.4 the noise figure, the input match and the input-node cutoff are predicted by the exact small-signal analysis of the circuit, built from the lookups, and the design
        is chosen with it. The book fixes ID2/ID1 = {BOOK_RATIO:g} and takes (gm/ID)2 where the noise at that ratio is lowest. Here the pair (gm/ID)2, ID2/ID1 is the one on the HD2 null with the least supply current for which the
        exact analysis gives NF = {NF_DESIGN:g} dB at 2.4 GHz (the book's own SPICE run gives {BOOK_SPICE['nf_24']:g} dB) and M1 keeps {HEADROOM_MIN * 1e3:.0f} mV above its VDsat1. The first version of this section used the book's
        ratio; its design is the 'before' in the table of the Design part.
    """)

    # ---- device choice --------------------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    rows = {}
    for label, c in cand.items():
        dd, s = c["design"], c["sm"]
        rows[label] = {
            "W1 (µm)": dd["w1"] * 1e6, "W2 (µm)": dd["w2"] * 1e6, "VDS2 (V)": dd["vds2"], "VDS1 - VDsat1 (V)": dd["headroom"],
            "NF 2.4 GHz lookups (dB)": float(dd.ac([F_APP])["NF"][0]), "NF 2.4 GHz (dB)": s["nf_app"], "f at 2.4 dB (GHz)": s["hi"] / 1e9, "HD2 as sized (dBc)": c["hd2"],
            "R2 at the HD2 minimum (x nominal)": c["k0"], "HD2 at the minimum (dBc)": c["floor"] if c["floor"] >= FLOOR_LIMIT else f"< {FLOOR_LIMIT:g}",
            "P1dB (dBm)": c["p1db"], "IIP2 (dBm)": c["iip2"],
        }
        if c["sm"]["nf_app"] > NF_SPEC:
            rows[label]["verdict"] = f"NF {s['nf_app']:.2f} dB at 2.4 GHz, over {NF_SPEC:g} dB"
        elif label != winner:
            rows[label]["verdict"] = f"meets {NF_SPEC:g} dB, NF {s['nf_app'] - cand[winner]['sm']['nf_app']:+.2f} dB against the chosen design"
        else:
            rows[label]["verdict"] = f"NF {NF_SPEC - s['nf_app']:.2f} dB under the limit at 2.4 GHz"
    for name, (mos, h, h_null, cs) in hv.items():
        rows[name] = {key: "n/a" for key in rows[base]}
        rows[name]["VDS2 (V)"] = h_null[0]
        if h.valid:
            rows[name]["VDS1 - VDsat1 (V)"] = h["headroom"]
            reason = f"M1 is {-h['headroom'] * 1e3:.0f} mV out of saturation"
        else:
            reason = f"no VGS1 of M1 matches the gain of M2 (VDS1 = {VDD - VR1 - cs['vgs']:.2f} V)"
        rows[name]["verdict"] = f"needs a 3.3 V supply; at 1.2 V {reason}, fT2 = {cs['ft'] / 1e9:.1f} GHz; lookups only"
    rep.candidates(
        rows, winner,
        caption=f"Every device combination the circuit can use, each at (gm/ID)2 = {g2:g} S/A, at the HD2 null of its own M2, with VR1 = {VR1:g} V, L = {eng(L, 'm')} "
                f"(HV: shortest channel) and the supply current {eng(itot, 'A')} of the chosen design (ID2/ID1 = {d.ratio:.2f} for the standard nMOS). 'NF 2.4 GHz lookups' is the exact analysis; "
                f"the other noise and distortion columns are from ngspice at 100 MHz (HD2 for -30 dBm into 50 Ω; the dBm axes refer vod to {RREF:g} Ω). The last HD2 columns come from scaling R2: "
                f"the factor at which HD2 is lowest and the HD2 there, from a parabola through the amplitude squared. RF devices are m cells of the tables' 40 µm (20 fingers) or of 10 µm, "
                f"standard ones one device with fingers of about 2 µm.",
    )
    c_std, c_rf10, c_rf40 = cand[base], cand["sg13_lv_rf_nmos, cells of 10 µm (M1 and M2)"], cand["sg13_lv_rf_nmos, cells of 40 µm (M1 and M2)"]
    c_mix = cand["M1 sg13_lv_nmos, M2 sg13_lv_rf_nmos (40 µm)"]
    c_pmos = cand["sg13_lv_pmos (M1 and M2)"]
    assert winner == base  # what the text says
    meets = lambda c: "meets" if c["sm"]["nf_app"] <= NF_SPEC else "misses"
    nmos_all = [label for label in cand if "pmos" not in label]
    spread = lambda key: (min(cand[label][key] for label in nmos_all), max(cand[label][key] for label in nmos_all))
    floors = [max(cand[label]["floor"], FLOOR_LIMIT) for label in nmos_all]
    rep.text(f"""
        HD2 does not separate the devices: every one has a null at this inversion level, and the sizing places its bias there. The constraint that remains, NF at 2.4 GHz, does.
        The standard nMOS reaches {c_std['sm']['nf_app']:.2f} dB and keeps NF ≤ {NF_SPEC:g} dB up to {c_std['sm']['hi'] / 1e9:.2f} GHz. The RF nMOS in cells of 40 µm gets {c_rf40['sm']['nf_app']:.2f} dB and {meets(c_rf40)}
        the specification (its model carries the layout's capacitances and the resistances of gate and substrate; the exact analysis from its tables, which hold only the capacitances, gives
        {rows['sg13_lv_rf_nmos, cells of 40 µm (M1 and M2)']['NF 2.4 GHz lookups (dB)']:.2f} dB); cells of 10 µm give {c_rf10['sm']['nf_app']:.2f} dB, which {meets(c_rf10)} it. As in Example 5.4, M2
        decides: an RF M2 with a standard M1 gives {c_mix['sm']['nf_app']:.2f} dB. The p-channel devices miss by far ({c_pmos['sm']['nf_app']:.2f} dB for the standard one, whose M2 needs
        {c_pmos['design']['w2'] / c_std['design']['w2']:.1f} times the width for the same current), and the 3.3 V devices have no usable M1 at 1.2 V (last rows).
    """)
    rep.text(f"""
        Among the n-channel variants HD2 as sized lies within {spread('hd2')[1] - spread('hd2')[0]:.1f} dB, and the cause is the bias and not the device. The R2 that gives the lowest HD2
        sits at {spread('k0')[0]:.3f} to {spread('k0')[1]:.3f} of the nominal value, and the RF cells of 10 µm draw {abs(c_rf10['sim_id2'] / c_std['sim_id2'] - 1) * 100:.1f} % less current at the same gate voltage, which puts
        VDS2 {abs(c_rf10['sim_vds2'] - c_std['sim_vds2']) * 1e3:.0f} mV off the standard device's. At the best R2 the second harmonic reaches {max(floors):.0f} dBc or lower, but R2 1 % away from the optimum already gives
        {spread('hd2_off')[0]:.0f} to {spread('hd2_off')[1]:.0f} dBc for every one of them. What a design can count on is set by the tolerance of the resistor, not by the device, so the noise figure decides: the
        standard nMOS has the lowest NF at 2.4 GHz, {NF_SPEC - c_std['sm']['nf_app']:.2f} dB under the limit, and the widest band. It is the device of M1 and M2. Sizing the circuit with the exact analysis
        lowers the supply current from {d_before['itot'] * 1e3:.1f} to {itot * 1e3:.1f} mA and does not change this choice.
    """)
    rep.table(
        ["Gate resistance of the layout", "Rg of M1 (Ω)", "Rg of M2 (Ω)", "NF 1 GHz (dB)", "NF 2.4 GHz (dB)", "f at 2.4 dB (GHz)", "S11 at 2.4 GHz (dB)"], rg_rows,
        caption=f"The standard nMOS with the gate resistance a layout adds (a resistor in series with each gate; the model has none, and Rg of M1 is that of M2 times W2/W1), "
                f"and the RF nMOS in cells (Re Zgate from an AC analysis at 1 GHz). Poly: {POLY_RSQ:g} Ω/square, fingers contacted at one end, Rsq Wf/(3 L) per finger.",
    )
    rep.text(f"""
        The standard device only counts as the winner if its layout straps the gates: the model has no gate resistance, and the poly of the fingers alone gives {rg_poly['2']:.3f} Ω at M2. NF at 2.4 GHz stays
        within {NF_SPEC:g} dB up to {rg_limit:.1f} Ω at M2 ({rg_limit * w21:.1f} Ω at M1); the RF cells of 40 µm come with {rg_re[40e-6][1]:.1f} Ω at M2 and those of 10 µm with {rg_re[10e-6][1]:.1f} Ω. With the margin of
        {NF_SPEC - c_std['sm']['nf_app']:.2f} dB that the exact analysis leaves (the first version had {NF_SPEC - before['sm']['nf_app']:.2f} dB), this is the tighter condition. Layout assumed: the `nmos` PCell, one
        multi-finger device per transistor with fingers of about 2 µm, its gates contacted and strapped to less than {np.floor(rg_limit * 10) / 10:g} Ω at M2. Example 5.4 treats the same assumption.
    """)

    # ---- design ---------------------------------------------------------------------------------------------------------------
    rep.heading("Design")
    rep.text(f"""
        The HD2 null of M2 (Matlab loop of p. 276): for each (gm/ID)2 the VDS2 at which the load drop U that (5.20) demands for the null of (5.19) leaves
        exactly VDS2 across the transistor (VDD - VDS2 - U = 0) gives VDS2, VGS2 and |a1|, which is also M2's gain |Av2|, so that (5.16) with
        VR2 = VDD - VDS2 reproduces it to {a1_check * 100:.2g} %. The rest is the flow of Example 5.4 with VR1 = {VR1:g} V.
    """)
    cols = [f"{g:g}" for g in g_table]
    head_tab = op_tab["vds1"] - op_tab["vdsat1"]
    rep.table(["(gm/ID)2 (S/A)"] + cols, [
        ["VDS2 (V)", *op_tab["vds2"]], ["VGS2 (V)", *op_tab["vgs2"]], ["abs(Av2) = abs(a1)", *op_tab["a2"]], ["ID1 (mA)", *op_tab["id1"] * 1e3],
        ["R1 (Ω)", *op_tab["r1"]], ["RB (Ω)", *op_tab["rb"]], ["VGS1 (V)", *op_tab["vgs1"]], ["VG1 = VGS1 + VGS2 (V)", *op_tab["vb"]], ["W1 (µm)", *op_tab["w1"] * 1e6],
        ["(gm/ID)1 (S/A)", *op_tab["gm_id1"]], ["VDS1 - VDsat1 (mV)", *head_tab * 1e3],
    ], caption=f"The sizing of Example 5.4 along the HD2 null of {std.name} (L = {eng(L, 'm')}, VR1 = {VR1:g} V): the null fixes VDS2 for each (gm/ID)2.")

    fig, axes = figure(1, 2, size=(8.4, 3.6))
    axes[0].plot(g_ok, null_axis[ok, 0], label="VDS2")
    axes[0].plot(g_ok, null_axis[ok, 1], label="VGS2")
    axes[0].set_xlabel("(gm/ID)2 (S/A)")
    axes[0].set_ylabel("Voltage at the HD2 null (V)")
    axes[0].legend()
    axes[0].set_title("(a)", loc="left")
    ax2 = axes[1]
    ax2.plot(g_ok, head_axis * 1e3, color="C2", label="VDS1 - VDsat1")
    ax2.axhline(HEADROOM_MIN * 1e3, color="k", linestyle="--", linewidth=0.9)
    ax2.axvline(g2, color="gray", linestyle="-.", linewidth=0.9)
    ax2.set_xlabel("(gm/ID)2 (S/A)")
    ax2.set_ylabel("Headroom of M1 (mV)")
    ax2.set_ylim(-100, 400)
    ax3 = ax2.twinx()
    ax3.plot(g_ok, op_axis["a2"], color="C3", label="abs(Av2)")
    ax3.set_ylabel("abs(Av2)")
    ax2.set_title("(b)", loc="left")
    ax2.legend(loc="upper left")
    ax3.legend(loc="lower right")
    rep.figure(fig, "null", f"(a) VDS2 and VGS2 at the HD2 null of M2 and (b) the headroom VDS1 - VDsat1 of M1 and the gain of M2 against (gm/ID)2 at VR1 = {VR1:g} V; "
                            f"dashed: the {HEADROOM_MIN * 1e3:.0f} mV margin, dash-dotted: the chosen (gm/ID)2.")

    fig, axes = figure(1, 2, size=(8.4, 3.6))
    for ax, y, label in ((axes[0], ratio_nf, "ID2/ID1"), (axes[1], itot_axis * 1e3, "ID1 + ID2 (mA)")):
        ax.plot(g_ok, y, "--", color="C0", linewidth=0.9)
        ax.plot(g_ok, np.where(eligible_axis, y, np.nan), color="C0")
        ax.set_xlabel("(gm/ID)2 (S/A)")
        ax.set_ylabel(label)
    axes[0].plot(g2, ratio2, "ko")
    axes[1].plot(g2, itot * 1e3, "ko")
    axes[0].set_ylim(0, 30)
    axes[1].set_ylim(0, 40)
    axes[0].set_title("(a)", loc="left")
    axes[1].set_title("(b)", loc="left")
    rep.figure(fig, "sizing", f"(a) ID2/ID1 and (b) the supply current at which the exact analysis gives NF = {NF_DESIGN:g} dB at 2.4 GHz, for each (gm/ID)2 of the HD2 null; dashed: M1 with "
                              f"less than {HEADROOM_MIN * 1e3:.0f} mV of headroom; the dot is the chosen design.")

    fig, axes = figure(1, 2, size=(8.4, 3.8), sharey=True)
    for k, g in enumerate(g_curves):
        axes[0].plot(ratio_axis, nf_lf_curves[k], color=f"C{k}", label=f"{g:g}")
        axes[0].plot(ratio_axis, nf_book_curves[k], color=f"C{k}", linestyle="--", linewidth=0.8)
        style = "-" if head_curves[k] >= HEADROOM_MIN else "--"
        axes[1].plot(ratio_axis, nf_24_curves[k], style, color=f"C{k}", label=f"{g:g}")
        j = np.nonzero(g_scan == g)[0]
        if len(j):
            axes[1].plot(ratio_scan, nf_scan[j[0]], "o", color=f"C{k}", markersize=3.5)
    for ax in axes:
        ax.axhline(NF_SPEC, color="k", linestyle="--", linewidth=0.9)
        ax.axvline(d.ratio, color="gray", linestyle="-.", linewidth=0.9)
        ax.set_xlabel("ID2/ID1")
    axes[0].set_ylabel("NF (dB)")
    axes[0].set_ylim(1, 5)
    axes[0].set_xlim(0, 20)
    axes[1].set_xlim(0, 20)
    axes[0].set_title("(a) low frequency", loc="left", fontsize=9)
    axes[1].set_title("(b) 2.4 GHz", loc="left", fontsize=9)
    axes[0].legend(title="(gm/ID)2 (S/A)", ncol=2, fontsize=7)
    rep.figure(fig, "nf_ratio", f"Noise figure against ID2/ID1 along the HD2 null for various (gm/ID)2: (a) in the middle of the band, the exact analysis (solid) and the book's formula (dashed); "
                                f"(b) at 2.4 GHz, the exact analysis (lines; dashed with less than {HEADROOM_MIN * 1e3:.0f} mV of headroom) and ngspice (dots). Dashed horizontal: {NF_SPEC:g} dB; dash-dotted: the chosen ID2/ID1.")
    if k_free == k_best:
        choice_note = f"is lowest at (gm/ID)2 = {g2:g} S/A, where M1 keeps {head_axis[k_best] * 1e3:.0f} mV, so the margin of {HEADROOM_MIN * 1e3:.0f} mV does not change the choice"
    else:
        choice_note = (f"is lowest at (gm/ID)2 = {g_ok[k_free]:g} S/A ({itot_axis[k_free] * 1e3:.1f} mA), but M1 keeps only {head_axis[k_free] * 1e3:.0f} mV there, short of the "
                       f"{HEADROOM_MIN * 1e3:.0f} mV required, so the design is at {g2:g} S/A")
    rep.text(f"""
        For each (gm/ID)2 of the null the exact analysis gives the smallest ID2/ID1 at which NF at 2.4 GHz is {NF_DESIGN:g} dB (Figure 5.5-2 a). Because W2 and its capacitance grow with ID2, NF at
        2.4 GHz has a minimum in ID2/ID1 (Figure 5.5-3 b) and no ratio reaches {NF_DESIGN:g} dB above (gm/ID)2 = {g_reach:g} S/A. Along the null, (gm/ID)2 trades gain for speed: a higher value gives a larger |Av2| = |a1| and less noise from
        the resistors, but a lower fT2 and more capacitance per unit of gm; a lower value is faster, but the null then allows less gain and leaves M1 less headroom (VDS1 - VDsat1 = {head_tab[0] * 1e3:.0f} mV at {g_table[0]:g} S/A, Figure 5.5-1 b). The supply current
        (Figure 5.5-2 b) {choice_note}: the design is (gm/ID)2 = {g2:g} S/A, ID2/ID1 = {d.ratio:.2f}, {itot * 1e3:.1f} mA. The exact analysis gives NF = {float(d.ac([F_APP])['NF'][0]):.2f} dB at 2.4 GHz for it;
        the book's ID2/ID1 = {BOOK_RATIO:g} would cost {d_before['itot'] * 1e3:.1f} mA and give {nf_before_ex:.2f} dB there (table below). ngspice on the grid of the dots (Figure 5.5-3 b) differs from the exact analysis by at most
        {np.max(scan_diff) * 100:.1f} % ({nf_scan_ex[k_worst, j_worst]:.3f} against {nf_scan[k_worst, j_worst]:.3f} dB at (gm/ID)2 = {g_scan[k_worst]:g} S/A, ID2/ID1 = {ratio_scan[j_worst]:g}) over the {int(usable.sum())} points with at least
        {HEADROOM_MIN * 1e3:.0f} mV of headroom; the noise analysis of the scan has 12 points per decade, so part of that is interpolation.
    """)
    cols = ["Quantity", "Book, 65 nm, L = 80 nm", f"{std.name}, L = {eng(L, 'm')}"]
    rep.table(cols, [
        ["VDS2 (V)", BOOK["vds2"], d["vds2"]], ["VGS2 (V)", BOOK["vgs2"], d["vgs2"]], ["VG1 (V)", BOOK["vg1"], d["vb"]], ["VDS1 (V)", VDD - VR1 - BOOK["vgs2"], d["vds1"]],
        ["W2 (µm)", BOOK["w2"], d["w2"] * 1e6], ["W1 (µm)", BOOK["w1"], d["w1"] * 1e6],
        ["R2 (Ω)", BOOK["r2"], d["r2"]], ["R1 (Ω)", BOOK["r1"], d["r1"]], ["RB (Ω)", BOOK["rb"], d["rb"]], ["fT2 (GHz)", BOOK["ft2"], d["ft2"] / 1e9],
        ["fT1 (GHz)", BOOK["ft1"], d["ft1"] / 1e9], ["fcin (GHz)", BOOK["fcin"], d["fcin"] / 1e9], ["(gm/ID)2 (S/A)", BOOK["gm_id2"], g2],
        ["ID2 (mA)", BOOK["id2"], d["id2"] * 1e3], ["ID1 (mA)", BOOK["id1"], d["id1"] * 1e3], ["ID2/ID1", BOOK_RATIO, d.ratio],
    ], caption=f"Table 5.10: the design (ID2/ID1 = {d.ratio:.2f}) against the book's (ID2/ID1 = {BOOK_RATIO:g}); VDS1 = VDD - VR1 - VGS2 is implied by the book's values; fcin is the book's estimate.")
    rep.text(f"""
        VG1 = {d['vb']:.3f} V is above the {VDD:g} V supply, as in the book, so the gate of M1 comes from a separate rail; the LV devices tolerate 1.5 V. M1 is {d['w1'] / (BOOK['w1'] * 1e-6):.1f} times the book's width ({d['w1'] * 1e6:.0f} µm): to
        match the gain of M2 it must run at (gm/ID)1 = {d['gm_id1']:.1f} S/A, where the current density of {std.name} is low. M2 is {d['w2'] / (BOOK['w2'] * 1e-6):.2f} times as wide and draws {d['id2'] / (BOOK['id2'] * 1e-3):.2f} times the current.
        fT1 = {d['ft1'] / 1e9:.1f} GHz and fT2 = {d['ft2'] / 1e9:.1f} GHz are well below the book's {BOOK['ft1']:g} and {BOOK['ft2']:g} GHz, the process being slower. The gain at the null, |Av2| = {d['a2']:.2f}, is larger than the book's
        {BOOK['av'] / 2:.2f} (half of its Av = {BOOK['av']:g}).
    """)
    rep.table(
        ["Quantity", f"Book's ID2/ID1 = {BOOK_RATIO:g}, (gm/ID)2 = {BEFORE['g2']:g} S/A", f"Exact analysis, ID2/ID1 = {d.ratio:.2f}, (gm/ID)2 = {g2:g} S/A"],
        [["ID1 (mA)", d_before["id1"] * 1e3, d["id1"] * 1e3], ["ID2 (mA)", d_before["id2"] * 1e3, d["id2"] * 1e3], ["Supply current ID1 + ID2 (mA)", d_before["itot"] * 1e3, itot * 1e3],
         ["W1 (µm)", d_before["w1"] * 1e6, d["w1"] * 1e6], ["W2 (µm)", d_before["w2"] * 1e6, d["w2"] * 1e6], ["R2 (Ω)", d_before["r2"], d["r2"]],
         ["NF at 2.4 GHz, exact analysis (dB)", nf_before_ex, float(d.ac([F_APP])["NF"][0])], ["NF at 2.4 GHz, ngspice (dB)", before["sm"]["nf_app"], sm["nf_app"]],
         ["NF at 1 GHz, ngspice (dB)", before["sm"]["nf_1g"], sm["nf_1g"]], ["Upper edge of the band with NF ≤ 2.4 dB, ngspice (GHz)", before["sm"]["hi"] / 1e9, sm["hi"] / 1e9],
         ["HD2 at -30 dBm (dBc)", before["hd2"], hd2_ref], ["IIP2 (dBm)", before["iip2"], iip2], ["P1dB (dBm)", before["p1db"], p1db],
         ["Lowest HD2 against R2 (dBc)", before["floor"], main_run["floor"]]],
        caption=f"The design sized with the book's ID2/ID1 = {BOOK_RATIO:g} (the first version of this section) and with the exact analysis (NF = {NF_DESIGN:g} dB at 2.4 GHz), both simulated here.",
    )
    rep.text(f"""
        With the book's ID2/ID1 = {BOOK_RATIO:g} the circuit draws {d_before['itot'] * 1e3:.1f} mA and ngspice gives {before['sm']['nf_app']:.2f} dB at 2.4 GHz, {NF_SPEC - before['sm']['nf_app']:.2f} dB ({100 * (1 - before['sm']['nf_app'] / NF_SPEC):.0f} %) under the specification;
        the exact analysis found {nf_before_ex:.2f} dB for that design and asks for ID2/ID1 = {d.ratio:.2f}: {itot * 1e3:.1f} mA ({100 * (1 - itot / d_before['itot']):.0f} % less), ID2 = {d['id2'] * 1e3:.2f} mA instead of {d_before['id2'] * 1e3:.2f} mA, W2 = {d['w2'] * 1e6:.0f} µm instead of {d_before['w2'] * 1e6:.0f} µm,
        and ngspice gives {sm['nf_app']:.2f} dB, {NF_SPEC - sm['nf_app']:.2f} dB ({100 * (1 - sm['nf_app'] / NF_SPEC):.0f} %) under the specification. The distortion follows the bias, which the null fixes: HD2 at -30 dBm is {hd2_ref:.1f} dBc against {before['hd2']:.1f} dBc.
    """)

    # ---- ngspice check -----------------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    rep.text(f"""
        The circuit of Figure 5.19 with {std.name} for M1 ({eng(d['w1'], 'm')} in {std.fingers(d['w1'])} fingers) and M2 ({eng(d['w2'], 'm')} in {std.fingers(d['w2'])} fingers), R1 = {d['r1']:.1f} Ω, R2 = {d['r2']:.2f} Ω,
        RB = {d['rb']:.1f} Ω and VDD = {VDD:g} V, with the testbench of Example 5.4. The replica of Figure 5.24 is a servo that sets the gate of M1 so that R1 drops VR1 = {VR1:g} V; it is closed at DC and open at
        every AC frequency, and the output buffers and coupling capacitors are left out, because the quantities below are at the core's outputs. Distortion: a sine of
        available power Pin at 100 MHz behind RS, a transient of {lna.CYCLES} periods after {lna.SETTLE} periods of settling, harmonics by FFT of the differential output vod. The dBm axes
        refer vod to {RREF:g} Ω, which reproduces the book's fundamental of {BOOK_SPICE['fund_out']:g} dBm at an input of -30 dBm; IIP2 is Pin minus HD2 (in dBc) at -30 dBm, the intersection of
        the first-order line and the second-order line through that point. The coupling capacitor at the input (1 µF) does not discharge within the run, so the bias of the input stays at the operating point's
        while the signal swings, as it would with an ideal bias source.
    """)
    rep.text(f"""
        The prediction is the exact small-signal analysis of Example 5.4: the nodal equations of the circuit with the unknowns vin, d1 and d2, from gm, gmb, gds, the capacitances at the source and drain nodes and the noise
        currents of the lookups, solved at every frequency of the simulation. The tables do not hold the transcapacitances of the drain and source charges; taking them from the operating point of the simulator
        instead changes the capacitance at the input, its cutoff and the noise figure at 1 and 2.4 GHz by at most {tc_effect:.1f} %, so the analysis uses none.
    """)
    i_k90, i_k110 = int(np.argmin(abs(kappa - 0.9))), int(np.argmin(abs(kappa - 1.1)))
    lin_amp = lambda dbc: 10 ** (dbc / 20)
    rep.compare([
        ("(gm/ID)2 (S/A)", g2, ops["m2_gm"] / ops["m2_id"]),
        ("ID2 (mA)", d["id2"] * 1e3, ops["m2_id"] * 1e3),
        ("(gm/ID)1 (S/A)", d["gm_id1"], ops["m1_gm"] / ops["m1_id"]),
        ("ID1 (mA)", d["id1"] * 1e3, ops["m1_id"] * 1e3),
        ("VGS2 (V)", d["vgs2"], ops["m2_vgs"]),
        ("VGS1 (V)", d["vgs1"], ops["m1_vgs"]),
        ("VDS1 (V)", d["vds1"], ops["m1_vds"]),
        ("VDS2 (V)", d["vds2"], ops["m2_vds"]),
        ("VG1 (V)", d["vb"], ops["v(g1)"]),
        ("Av = vod/vin", abs(at_ex("av", f_min)), abs(at_sim("av", f_min))),
        ("abs(Av1), vd1/vin", abs(at_ex("a1", f_min)), av1),
        ("abs(Av2), vd2/vin", abs(at_ex("a2", f_min)), av2),
        ("Cin = Css1 + Cgg2 (pF)", cin_book * 1e12, (ops["m1_css"] + ops["m2_cgg"]) * 1e12),
        ("NF at the minimum (dB)", ex_nf_min, sm["nf_min"]),
        ("F at the minimum", 10 ** (ex_nf_min / 10), 10 ** (sm["nf_min"] / 10)),
        ("F1 + F2 (M1, M2), at the frequency of the simulated minimum", ex["f12"][i_min], sim["F12"][i_min]),
        ("F3 (R1, R2), same frequency", ex["f3"][i_min], sim["F3"][i_min]),
        ("F4 (RB), same frequency", ex["f4"][i_min], sim["F4"][i_min]),
        ("NF at 1 GHz (dB)", at_ex("NF", 1e9), at_sim("NF", 1e9)),
        ("NF at 2.4 GHz (dB)", at_ex("NF", F_APP), at_sim("NF", F_APP)),
        (f"NF at 2.4 GHz at the worst of the {int(usable.sum())} points of the scan (dB)", nf_scan_ex[k_worst, j_worst], nf_scan[k_worst, j_worst]),
        ("Capacitance the source sees at 100 MHz, from S11 (pF)", cin_ex * 1e12, cin_sim * 1e12),
        ("-3 dB frequency of vin/vs (GHz)", f_in_ex / 1e9, f_in / 1e9),
        ("-3 dB frequency of vod/vs (GHz)", f_od_ex / 1e9, f_od / 1e9),
        ("Magnitude of S11 at 1 GHz", abs(at_ex("s11", 1e9)), abs(at_sim("s11", 1e9))),
        ("Magnitude of S11 at 2.4 GHz", abs(at_ex("s11", F_APP)), abs(at_sim("s11", F_APP))),
        ("HD2 of M2 alone with R2 at 0.90 of the null's value (amplitude ratio)", lin_amp(hd2_lookup[i_k90]), lin_amp(hd2_stage[i_k90])),
        ("HD2 of M2 alone with R2 at 1.10 of the null's value (amplitude ratio)", lin_amp(hd2_lookup[i_k110]), lin_amp(hd2_stage[i_k110])),
    ], caption=f"Design at (gm/ID)2 = {g2:g} S/A, VR1 = {VR1:g} V and ID2/ID1 = {d.ratio:.2f}: the lookups (the exact analysis for everything that depends on frequency; the derivatives of the tables for HD2) "
               f"against ngspice. The noise rows at the minimum are at {eng(f_min, 'Hz')}, where the simulated NF is lowest; the point of the scan is the one where ngspice and the analysis differ most.")
    rep.book_formula([
        ("NF at the minimum (dB)", d["NF"], sm["nf_min"]),
        ("F at the minimum", d["F"], 10 ** (sm["nf_min"] / 10)),
        ("F1 + F2 (M1, M2)", d["f1"] + d["f2"], sim["F12"][i_min]),
        ("F3 (R1, R2)", d["f3"], sim["F3"][i_min]),
        ("Css1 + Cgg2 (pF), against the capacitance the source sees at 100 MHz", cin_book * 1e12, cin_sim * 1e12),
        ("The same with the Miller effect on Cgd2 (pF)", cin_miller * 1e12, cin_sim * 1e12),
        ("fcin (GHz), against the -3 dB frequency of vin/vs", d["fcin"] / 1e9, f_in / 1e9),
        ("fcin with the Miller effect (GHz)", d["fcin_miller"] / 1e9, f_in / 1e9),
    ], caption="The book's closed forms for the same design (the noise terms of p. 270, fcin of p. 272) against ngspice; not part of the lookups' agreement.")
    rep.table(["Quantity", "Book, SPICE", f"{std.name}, ngspice"], [
        ["(gm/ID)2 (S/A)", BOOK_SPICE["gm_id2"], ops["m2_gm"] / ops["m2_id"]], ["(gm/ID)1 (S/A)", BOOK_SPICE["gm_id1"], ops["m1_gm"] / ops["m1_id"]],
        ["ID2 (mA)", BOOK_SPICE["id2"], ops["m2_id"] * 1e3], ["ID1 (mA)", BOOK_SPICE["id1"], ops["m1_id"] * 1e3],
        ["Av", BOOK_SPICE["av"], abs(at_sim("av", f_min))], ["NF at 1 GHz (dB)", BOOK_SPICE["nf_1g"], sm["nf_1g"]], ["NF at 2.4 GHz (dB)", BOOK_SPICE["nf_24"], sm["nf_app"]],
        ["IIP2 (dBm)", BOOK_SPICE["iip2"], iip2], ["P1dB (dBm)", BOOK_SPICE["p1db"], p1db],
        ["Fundamental out at -30 dBm in (dBm)", BOOK_SPICE["fund_out"], p_fund[i_ref]], ["Second harmonic out at -30 dBm in (dBm)", BOOK_SPICE["second_out"], p_second[i_ref]],
        ["HD2 at -30 dBm (dBc)", BOOK_SPICE["second_out"] - BOOK_SPICE["fund_out"], hd2_ref],
    ], caption="Table 5.11: the book's SPICE results and ngspice for this design. The book's text calls the second harmonic's power of -90.8 dBm 'HD2 = -90.8 dB'; "
               "relative to its fundamental it is -67.7 dBc, which is what its IIP2 of 37.7 dBm corresponds to.")

    fig, ax = figure()
    for label, color, width in ((base, "C0", 1.8), ("sg13_lv_rf_nmos, cells of 10 µm (M1 and M2)", "C1", 1.0),
                                ("sg13_lv_rf_nmos, cells of 40 µm (M1 and M2)", "C3", 1.0), ("sg13_lv_pmos (M1 and M2)", "C2", 1.0)):
        s = cand[label]["small"]
        ax.semilogx(s["fn"], s["NF"], color=color, linewidth=width, label=label.replace(" (M1 and M2)", ""))
    ax.semilogx(fn, ex["NF"], "k--", linewidth=1, label="exact analysis, standard nMOS")
    ax.axhline(NF_SPEC, color="gray", linestyle=":", linewidth=1)
    ax.axvline(F_APP, color="gray", linestyle="-.", linewidth=0.8)
    ax.set_ylim(0, 5)
    ax.set_xlim(1e6, 1e10)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("NF (dB)")
    ax.legend(loc="upper center", fontsize=7)
    rep.figure(fig, "nf_frequency", f"Simulated noise figure against frequency (the book's Figure 5.25), with the main alternatives and the exact analysis of the standard design; dotted: {NF_SPEC:g} dB, dash-dotted: 2.4 GHz.")

    fig, ax = figure(size=(6.4, 4.2))
    ax.plot(pin, p_fund, linewidth=2.2, label="Fundamental")
    ax.plot(pin, p_second, linewidth=1.2, label="Second harmonic")
    ax.plot(pin, line1, "k--", linewidth=0.8)
    ax.plot(pin, line2, "k--", linewidth=0.8)
    ax.plot([pin[i_ref]] * 2, [p_fund[i_ref], p_second[i_ref]], "ko", markersize=4, fillstyle="none")
    ax.annotate(f"{p_fund[i_ref]:.1f}", (pin[i_ref], p_fund[i_ref]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.annotate(f"{p_second[i_ref]:.1f}", (pin[i_ref], p_second[i_ref]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlim(pin[0], pin[-1])
    ax.set_ylim(-140, 40)
    ax.set_xlabel("Input power (dBm)")
    ax.set_ylabel("Output power (dBm)")
    ax.set_title(f"P1dB = {p1db:.1f} dBm, IIP2 = {iip2:.1f} dBm", fontsize=9)
    ax.legend(loc="lower right")
    rep.figure(fig, "distortion", f"Fundamental and second harmonic of vod (referred to {RREF:g} Ω) against input power for a 100 MHz tone (the book's Figure 5.26); dashed: "
                                  f"extrapolations of the first-order and second-order lines through the point at -30 dBm.")

    fig, ax = figure()
    ax.plot(kappa, hd2_lookup, "k--", label="M2 alone, lookups")
    ax.plot(kappa, hd2_stage, label="M2 alone, ngspice")
    ax.plot(kappa, hd2_full, label="complete LNA, ngspice")
    ax.axvline(1.0, color="gray", linestyle="-.", linewidth=0.8)
    ax.set_ylim(-120, -40)
    ax.set_xlabel("R2 / (R2 of the null)")
    ax.set_ylabel("HD2 at -30 dBm (dBc)")
    ax.legend(fontsize=8)
    rep.figure(fig, "hd2_r2", "HD2 for an input of -30 dBm against the value of the load resistor R2, relative to the one that nulls M2's second harmonic (the lookups' prediction is "
                              "-∞ at 1; the dashed curve is limited by the resolution of the tables).")
    rep.table(["Case at -30 dBm and 100 MHz", "HD2 (dBc)"], [
        ["M2 alone, from the lookups (a1, a2 of the tables)", hd2_look1],
        ["M2 alone, ngspice", hd2_alone],
        ["Complete LNA with a linear M1 (controlled source with M1's gm, gmb, gds), ngspice", hd2_lin],
        ["Complete LNA, ngspice", hd2_ref],
        [f"Complete LNA, R2 at {main_run['k0']:.3f} of its value (lowest HD2, parabola through the points around it), ngspice", main_run["floor"]],
    ], caption="Where the second harmonic comes from.")
    rep.text(f"""
        The operating point lands on the lookups (ID1 within {abs(ops['m1_id'] / d['id1'] - 1) * 100:.2f} %, ID2 within {abs(ops['m2_id'] / d['id2'] - 1) * 100:.2f} %). The simulated gain is {abs(at_sim('av', f_min)):.2f} against {abs(at_ex('av', f_min)):.2f} from the analysis, with
        the two paths at |Av1| = {av1:.2f} and |Av2| = {av2:.2f}. NF reaches {sm['nf_min']:.2f} dB at {eng(f_min, 'Hz')} (exact analysis: {ex_nf_min:.2f} dB) and is {sm['nf_1g']:.2f} dB at 1 GHz and {sm['nf_app']:.2f} dB at 2.4 GHz ({at_ex('NF', 1e9):.2f} and {at_ex('NF', F_APP):.2f} dB from
        the analysis), below {NF_SPEC:g} dB from {eng(sm['lo'], 'Hz')} to {eng(sm['hi'], 'Hz')}. F4 agrees within {pct(ex['f4'][i_min], sim['F4'][i_min]):.2f} %, F3 within {pct(ex['f3'][i_min], sim['F3'][i_min]):.2f} % and F1 + F2 within {pct(ex['f12'][i_min], sim['F12'][i_min]):.1f} % ({sim['F12'][i_min] - ex['f12'][i_min]:+.4f} in F, simulated minus exact).
        The book's formula gives {d['NF']:.2f} dB, {d['NF'] - sm['nf_min']:.2f} dB higher than ngspice at the minimum: as in Example 5.4 its F3 ({d['f3']:.3f} against {sim['F3'][i_min]:.3f}) leaves out the loading of R1 and R2
        by the transistors' output conductances (gds2 R2 = {d['gds_id2'] * d['vr2']:.2f}, gds1 R1 = {d['gds1'] * d['r1']:.2f}). The input node's -3 dB frequency is {f_in / 1e9:.2f} GHz in ngspice and {f_in_ex / 1e9:.2f} GHz from the analysis, below the book's
        fcin ({d['fcin'] / 1e9:.2f} GHz) and below its Miller-corrected value ({d['fcin_miller'] / 1e9:.2f} GHz). From S11 the source sees {cin_sim * 1e12:.2f} pF at 100 MHz ({cin_ex * 1e12:.2f} pF from the analysis), {cin_sim / cin_book:.1f} times Css1 + Cgg2 = {cin_book * 1e12:.2f} pF: the Miller
        multiplication of Cgd2 by |Av2| adds {c_miller * 1e12:.2f} pF, which the book neglects, and the capacitance at the drain of M1, which gds1 reflects into the source node through the in-phase gain |Av1| = {a1_ex:.2f}, another {c_reflected * 1e12:.2f} pF; together {cin_terms * 1e12:.2f} pF.
        The outputs d1 and d2 have their -3 dB at {f_d1 / 1e9:.1f} and {f_d2 / 1e9:.1f} GHz (vod/vs: {f_od / 1e9:.2f} GHz). S11 is
        {20 * np.log10(abs(lna.at_frequency(f_ac, sim['s11'], 1e8))):.0f} dB at 100 MHz and {sm['s11_app']:.1f} dB at 2.4 GHz; the sp analysis gives {20 * np.log10(abs(lna.at_frequency(fs11, s11_sp, F_APP))):.1f} dB at 2.4 GHz.
    """)
    rep.text(f"""
        Distortion. At -30 dBm the second harmonic is {hd2_ref:.1f} dBc ({p_second[i_ref]:.1f} dBm at the output) and the third {hd3_ref:.1f} dBc; the first-order and second-order lines through that point give IIP2 = {iip2:.1f} dBm,
        and the gain has fallen by 1 dB at {p1db:.1f} dBm. The second harmonic follows its second-order line up to about {pin_dev:g} dBm; above that the uncancelled higher-order terms take over, so the cancellation does not help against
        large blockers, as in the book. The decomposition table separates the sources. M2 alone, biased at the null, is down at {hd2_alone:.1f} dBc in ngspice (the lookups give {hd2_look1:.0f} dBc, an exact null within the tables' resolution), and the R2 at which
        M2 alone is lowest is {kappa[int(np.argmin(hd2_stage))]:.2f} times the lookups' value, so the lookups place the null correctly; away from the null, with R2 at 0.90 and 1.10 times its value, the lookups' second harmonic of M2 is
        {hd2_lookup[i_k90]:.1f} and {hd2_lookup[i_k110]:.1f} dBc against {hd2_stage[i_k90]:.1f} and {hd2_stage[i_k110]:.1f} dBc in ngspice. In the complete LNA the residual comes from M1: with M1 replaced by a linear source the circuit is at {hd2_lin:.1f} dBc.
        M1's channel current reaches vod only through the imperfect cancellation between the two paths: RB shunts the input node, R1 and |Av2| RS differ, and {leak * 100:.0f} % of the transfer that the current would have without the balun remains
        (the same imbalance gives F1 > 0). Its second-order products therefore raise the HD2 of the circuit, and as R2 is scaled (figure) the lowest HD2 lies at {main_run['k0']:.3f} of the lookups' R2, {main_run['floor']:.1f} dBc, where M2's null and M1's
        residual cancel. The notch is narrow: R2 1 % from its best value leaves {main_run['hd2_off']:.0f} dBc, and the as-sized R2, {abs(1 - main_run['k0']) * 100:.1f} % from it, {hd2_ref:.0f} dBc, so a real design trims it, which is the stringent
        tolerance of Example 4.5.
    """)

    # ---- differences ----------------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.bullets([
        f"The channel length is {eng(L, 'm')}, the process's shortest, in place of 80 nm: W1 is {d['w1'] / (BOOK['w1'] * 1e-6):.1f} times and W2 {d['w2'] / (BOOK['w2'] * 1e-6):.2f} times the book's, and fT1 and fT2 are {d['ft1'] / 1e9:.1f} and {d['ft2'] / 1e9:.1f} GHz against 24.6 and 73.4 GHz.",
        f"(gm/ID)2 = {g2:g} S/A (the book: 7.38) and ID2/ID1 = {d.ratio:.2f} (the book: {BOOK_RATIO:g}) come from the exact analysis: the pair on the HD2 null with the least supply current ({itot * 1e3:.1f} mA, the book's ratio would need {d_before['itot'] * 1e3:.1f} mA) "
        f"for which NF is {NF_DESIGN:g} dB at 2.4 GHz and M1 is at least {HEADROOM_MIN * 1e3:.0f} mV above VDsat1; the book states only VDS1 > VDsat1 and does not say how 7.38 was chosen. ngspice gives {sm['nf_app']:.2f} dB, {NF_SPEC - sm['nf_app']:.2f} dB under the {NF_SPEC:g} dB specification.",
        f"The HD2 null is found with the same loop as the book's (VDS2 from VDD - VDS - U = 0); the lookups' derivatives (GM2, GDS2, X11) replace its blkm. HD2 of the circuit is higher than M2's own because of the residual of M1, and its lowest value against R2 lies at {main_run['k0']:.3f} of the lookups' R2.",
        f"The book's text quotes HD2 = -90.8 dB for the second harmonic's power in dBm; relative to the fundamental it is -67.7 dBc, against {hd2_ref:.1f} dBc here ({iip2:.1f} dBm IIP2 against 37.7 dBm).",
        f"The transient analyses use reltol = 1e-4: the RF models' non-quasi-static states make ngspice's time step collapse at 1e-5 or less, and at some bias points and signal levels even at 1e-4; a run that does not finish "
        f"in {lna.TRAN_TIMEOUT} s is repeated with reltol = 3e-4 and then 1e-3 ({len(lna.RETRIED)} runs of this section, {sum(1 for name in lna.RETRIED if not any(tag in name for tag in ('rf_', 'pmos')))} of them for a standard nMOS design). "
        f"For the standard design the result is the same as with 1e-6 to {abs(hd2_tight - hd2_ref):.2f} dB.",
        "The book's F3 neglects the loading of R1 and R2 by the output conductances of the transistors, and its fcin (with or without the Miller effect) the capacitance that M1's drain node reflects into the input; the exact analysis, built from the same lookups, has both and reproduces ngspice.",
    ])

    for key, unit in (("w1", "m"), ("w2", "m"), ("id1", "A"), ("id2", "A"), ("r1", "ohm"), ("r2", "ohm"), ("rb", "ohm"), ("vb", "V"), ("vds2", "V"), ("vgs2", "V"), ("av", ""), ("fcin", "Hz"), ("NF", "dB")):
        rep.value(key, d[key], unit)
    rep.value("L", L, "m")
    rep.value("device", std.name)
    rep.value("gm_id2", g2, "S/A")
    rep.value("ratio", d.ratio, "")
    rep.value("supply_current", itot, "A")
    rep.value("supply_current_book_ratio", d_before["itot"], "A")
    rep.value("nf_exact_2g4", float(d.ac([F_APP])["NF"][0]), "dB")
    rep.value("nf_ngspice_1g", sm["nf_1g"], "dB")
    rep.value("nf_ngspice_2g4", sm["nf_app"], "dB")
    rep.value("band_upper_2g4dB", sm["hi"], "Hz")
    rep.value("hd2_minus30dBm", hd2_ref, "dBc")
    rep.value("hd2_after_trim", main_run["floor"], "dBc")
    rep.value("iip2", iip2, "dBm")
    rep.value("p1db", p1db, "dBm")
    rep.summary(
        f"Balun LNA for minimum HD2 with NF ≤ {NF_SPEC:g} dB up to 2.4 GHz, VDD = {VDD:g} V",
        f"W1 = {d['w1'] * 1e6:.0f} µm, W2 = {d['w2'] * 1e6:.0f} µm, L = {L * 1e6:.2f} µm, ID1 = {eng(d['id1'], 'A')}, ID2 = {eng(d['id2'], 'A')}, VDS2 = {d['vds2']:.3f} V at the HD2 null; ngspice: "
        f"NF = {sm['nf_1g']:.2f} dB at 1 GHz and {sm['nf_app']:.2f} dB at 2.4 GHz, HD2 = {hd2_ref:.1f} dBc at -30 dBm (IIP2 = {iip2:.1f} dBm), P1dB = {p1db:.1f} dBm",
        devices=std.name,
    )
    rep.save()


if __name__ == "__main__":
    main()
