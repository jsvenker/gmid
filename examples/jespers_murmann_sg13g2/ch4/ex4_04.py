"""Example 4.4: sizing of a differential amplifier from a distortion specification (book p. 198-204).

Book: the amplifier of Figure 4.20 (a differential pair, 200 ohm load resistors, an ideal tail current) is to
have a differential gain of 2 and a third-harmonic distortion of -60 dB, and then of -70 dB, for input amplitudes
of 10 to 40 mV at L = 100 nm: tail current and width against the amplitude (Figure 4.21), checked in SPICE at the
extreme points (Table 4.1). In the book's 65 nm process the pair needs gm = 10 mS; at 10 mV and -60 dB that is
gm/ID = 24.2 S/A, I0 = 0.826 mA and W = 321 um.
"""

import numpy as np

from _ch4 import diff_pair_hd, grounded_pair_hd, hd3_pair_ekv, hd3_pair_table, n_slope, q_for_hd3_pair, ut
from bookkit import Report, eng, figure, tech
from bookkit.spice import SimulationError

RL = 200.0  # the load resistors of Figure 4.20
AV = 2.0  # the differential gain asked for
SPECS = (-60.0, -70.0)  # HD3 targets, dB
AMPLITUDES = (10e-3, 40e-3)  # the extreme input amplitudes of the book's Table 4.1, V
VID = np.linspace(10e-3, 40e-3, 61)  # the amplitudes of the book's Figure 4.21
POINTS = [(hd, vid) for hd in SPECS for vid in AMPLITUDES]
# the book's Table 4.1 at each of POINTS: tail current (mA), width (um), gm/ID from SPICE (S/A), HD3 from SPICE (dB), and its gm/ID by theory
BOOK = {(-60.0, 10e-3): (0.826, 321.0, 25.7, -61.0, 24.2), (-60.0, 40e-3): (2.51, 25.7, 8.7, -60.4, 8.0),
        (-70.0, 10e-3): (1.26, 82.7, 17.2, -70.6, 15.8), (-70.0, 40e-3): (4.25, 16.1, 5.53, -67.5, 4.7)}
TIE = 0.03  # tail currents within this fraction of the lowest one are a tie (see the device choice)
SWEEP_G = (4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 19.0, 22.0, 24.5, 26.0)  # gm/ID of the HD3 curve of the amplifier (S/A)
VCM_BOOK = 1.0  # the common-mode input voltage of the book's SPICE runs, V
RL_SCAN = (200.0, 100.0, 50.0, 20.0, 10.0)  # load resistances of the check on the drain swing, ohm


def size(mos, L, hd3_db, vid, with_gds=False):
    """The book's flow for one device: n from the largest gm/ID, q from eq. (4.31) for the HD3 asked for at
    the amplitude vid, gm/ID = 1/(n UT (1 + q)), gm = Av/RL (with `with_gds`: the gm that gives Av with the
    transistor's output conductance, gm RL / (1 + gds RL) = Av, gds from the table), ID = gm / (gm/ID) and W = ID / JD."""
    G = float(np.nanmax(mos.lookup("GM_ID", L=L)))  # = 1/(n UT)
    q = q_for_hd3_pair(G, hd3_db, vid)
    g = G / (1 + q)
    gm = AV / RL
    if with_gds:
        gm = AV / (RL * (1 - AV / mos.lookup("GM_GDS", GM_ID=g, L=L)))
    ID = gm / g
    W = ID / mos.lookup("ID_W", GM_ID=g, L=L)
    return dict(G=G, n=n_slope(mos, L), q=q, g=g, gm=gm, ID=ID, I0=2 * ID, W=W, ng=mos.fingers(W),
                VGS=mos.lookup_vgs(GM_ID=g, L=L), hd3=hd3_db, vid=vid)


def drain_dc(mos, ID):
    """DC voltage of the drains of the loaded pair: the supply less ID RL (n-channel), or ID RL above ground (p-channel)."""
    return mos.vdd - ID * RL if mos.polarity == "n" else ID * RL


def simulate(mos, L, d, tag, book_common_mode=False):
    """The pair of Figure 4.20 in ngspice (HD3 of the differential output voltage, a transient and an FFT), and the
    same pair with its drains on ideal voltage sources at the DC level they have in the amplifier, for the HD3 that the
    lookup tables predict (eq. 4.31 from gm, gm2 and gm3 at the simulated operating point). `book_common_mode` adds the
    run with the gate common mode fixed at the book's 1 V."""
    r = diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], RL, tag, vgs=d["VGS"])
    s = r["sim"]
    at = dict(L=L, VGS=s["m1_vgs"], VDS=s["m1_vds"], VSB=s["m1_vsb"])
    scale = d["W"] / mos.W
    r["table_hd3"] = 20 * np.log10(hd3_pair_table(mos, **at) * d["vid"] ** 2)
    r["table_g"] = mos.lookup("GM_ID", L=L, VDS=s["m1_vds"], VSB=s["m1_vsb"], ID_W=s["m1_id"] / d["W"])
    gm, gds = mos.lookup("GM", **at) * scale, mos.lookup("GDS", **at) * scale
    r["table_av"] = gm * RL / (1 + gds * RL)
    r["grounded"] = grounded_pair_hd(mos, d["W"], L, d["I0"], d["vid"], r["vcm"], drain_dc(mos, s["m1_id"]), tag + "_gd")
    r["ekv_hd3"] = 20 * np.log10(hd3_pair_ekv(d["G"], d["G"] / r["g"] - 1, d["vid"]))
    if book_common_mode:
        r["book_cm"] = diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], RL, tag + "_cm", vcm=VCM_BOOK)
    return r


def load_scan(mos, L, d, base, tag):
    """HD3 of the pair at the operating point of `base` (the result of `simulate`) for other load resistors, the far ends
    of the loads moved so that the drains keep their DC voltage: the HD3 tends to that of ideal drain voltages as RL -> 0."""
    s = base["sim"]
    rows = []
    for k, resistance in enumerate(RL_SCAN):
        drop = s["m1_id"] * resistance
        vload = drain_dc(mos, s["m1_id"]) + (drop if mos.polarity == "n" else -drop)
        r = diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], resistance, f"{tag}_{k}", vcm=base["vcm"], vsource=s["vtail"], vload=vload)
        rows.append((resistance, r["gain"], r["hd3"]))
    return rows


def figure_curves(mos, L):
    """The HD3 of the pair against gm/ID at an amplitude of 10 mV (Figure 4.19a of the book), from ngspice with ideal
    drain voltages (VGB = VDB = VDD) and, with the 200 ohm loads, for the amplifier of this example (gm = Av/RL)."""
    rows = []
    n_channel = mos.polarity == "n"
    vid = AMPLITUDES[0]
    width = 100e-6
    for k, g in enumerate(SWEEP_G):
        vgs = mos.lookup_vgs(GM_ID=g, L=L, VGB=mos.vdd, VDB=mos.vdd)  # the source sits where the pair reaches gm/ID
        vsb = mos.vdd - vgs
        vds = mos.vdd - vsb
        ID = width * mos.lookup("ID_W", GM_ID=g, L=L, VDS=vds, VSB=vsb)
        vg, vd = (mos.vdd, mos.vdd) if n_channel else (0.0, 0.0)
        gp = grounded_pair_hd(mos, width, L, 2 * ID, vid, vg, vd, f"ex4_04_curve{k}_gd")
        at = dict(L=L, VGS=gp["sim"]["m1_vgs"], VDS=gp["sim"]["m1_vds"], VSB=gp["sim"]["m1_vsb"])
        # the amplifier of the example at this gm/ID: gm = Av/RL fixes the current, the width follows
        ID_amp = AV / RL / g
        W_amp = ID_amp / mos.lookup("ID_W", GM_ID=g, L=L)
        amp = diff_pair_hd(mos, W_amp, L, 2 * ID_amp, vid, RL, f"ex4_04_curve{k}", vgs=mos.lookup_vgs(GM_ID=g, L=L))
        rows.append(dict(g_sim=gp["g"], hd3_sim=gp["hd3"], hd3_table=20 * np.log10(hd3_pair_table(mos, **at) * vid**2),
                         g_amp=amp["g"], hd3_amp=amp["hd3"]))
    return rows


def main():
    rep = Report("4.4", "Sizing a differential amplifier from distortion specifications", pages="198-204")
    book_g_error = [100 * (BOOK[p][2] / BOOK[p][4] - 1) for p in POINTS]
    rep.text(f"""
        Book: the differential amplifier of Figure 4.20 (a pair M1, M2 with a load resistor of {RL:g} Ω on each drain and an ideal
        tail current I0) is to give a differential gain of {AV:g} with HD3 = {SPECS[0]:g} dB, and again with
        {SPECS[1]:g} dB, for input amplitudes between 10 and 40 mV, with L = 100 nm. The tail current and the transistor
        width are to be plotted against the amplitude and checked in SPICE at the extreme points (Table 4.1). In the
        book's 65 nm process n = 1.29 and gm = Av/RL = 10 mS; at 10 mV and {SPECS[0]:g} dB the pair is biased at gm/ID = {BOOK[POINTS[0]][4]:g} S/A
        with I0 = {BOOK[POINTS[0]][0]:g} mA and W = {BOOK[POINTS[0]][1]:g} µm, at 40 mV at {BOOK[POINTS[1]][4]:g} S/A with {BOOK[POINTS[1]][0]:g} mA and {BOOK[POINTS[1]][1]:g} µm.
    """)

    # ---- the book's flow for the four standard devices
    devices = {name: tech.device(name) for name in tech.STANDARD}
    lengths = {name: mos.lmin for name, mos in devices.items()}  # the book's 100 nm is shorter than any device offers
    sizes = {name: {point: size(mos, lengths[name], *point) for point in POINTS} for name, mos in devices.items()}
    sims = {}
    for name, mos in devices.items():
        for k, point in enumerate(POINTS):
            sims[name, point] = simulate(mos, lengths[name], sizes[name][point], f"ex4_04_{name[5:]}_{k}", book_common_mode=(name == "sg13_lv_nmos"))

    # the book's fixed common mode of 1 V cannot be applied to the p-channel pair (its sources would be above the supply):
    # the attempt documents what ngspice does with it
    k_first = POINTS.index((SPECS[0], AMPLITUDES[0]))
    try:
        diff_pair_hd(devices["sg13_lv_pmos"], sizes["sg13_lv_pmos"][POINTS[k_first]]["W"], lengths["sg13_lv_pmos"], sizes["sg13_lv_pmos"][POINTS[k_first]]["I0"],
                     AMPLITUDES[0], RL, "ex4_04_pmos_cm1v", vcm=VCM_BOOK)
        pmos_cm_failure = "converges"
    except SimulationError as error:
        pmos_cm_failure = "stops with " + next((line.strip().split(";")[0].split(": ")[-1].lower() for line in str(error).splitlines() if "Timestep too small" in line), "an error")

    # ---- device choice
    lv = [name for name in devices if "_lv_" in name]
    first, second = (SPECS[0], AMPLITUDES[0]), (SPECS[0], AMPLITUDES[1])  # the candidates are compared at -60 dB, at both amplitudes
    rows = {}
    for name in devices:
        row = {"L (µm)": lengths[name] * 1e6, "n": sizes[name][first]["n"], "max gm/ID (S/A)": sizes[name][first]["G"]}
        for point in (first, second):
            d, r = sizes[name][point], sims[name, point]
            tag = f"{point[1] * 1e3:g} mV"
            row[f"I0 at {tag} (mA)"] = d["I0"] * 1e3
            row[f"W at {tag} (µm)"] = d["W"] * 1e6
            row[f"HD3 ngspice at {tag} (dB)"] = r["hd3"]
        rows[name] = row
    total = {name: sizes[name][first]["I0"] + sizes[name][second]["I0"] for name in devices}
    low_current = min(total[name] for name in lv)
    tied = [name for name in lv if total[name] <= (1 + TIE) * low_current]
    chosen = min(tied, key=lambda name: sizes[name][first]["W"])
    mos, L = devices[chosen], lengths[chosen]
    for name in devices:
        relative = f"{100 * (total[name] / low_current - 1):+.1f} % current, {sizes[name][first]['W'] / sizes[chosen][first]['W']:.1f}x the width of {chosen}"
        if name == chosen:
            rows[name]["verdict"] = f"narrowest of the 1.2 V devices whose current is within {100 * TIE:.0f} % of the lowest"
        elif "_hv_" in name:
            rows[name]["verdict"] = f"needs a 3.3 V supply (VDS = 1.65 V); {relative}"
        else:
            rows[name]["verdict"] = relative
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"The four standard devices sized with the book's flow for gm = Av/RL = {eng(AV / RL, 'S')} and HD3 = {SPECS[0]:g} dB, at their shortest channels and "
                   "VDS = half their supply, with the HD3 that ngspice gives for the pair with its load resistors.", digits=4)
    c10, c40 = sizes[chosen][first], sizes[chosen][second]
    percent_per_dB = 100 * (sizes[chosen][(SPECS[1], AMPLITUDES[0])]["I0"] / c10["I0"] - 1) / (SPECS[0] - SPECS[1])
    scatter = max(abs(sims[chosen, p]["hd3"] - p[0]) for p in POINTS)
    spread = 100 * (max(sizes[n][first]["I0"] for n in lv) / min(sizes[n][first]["I0"] for n in lv) - 1)
    g_max = [sizes[n][first]["G"] for n in devices]
    ratio = {n: sizes[n][first]["W"] / c10["W"] for n in devices}
    rep.text(f"""
        With gm fixed by the gain, eq. (4.31) depends on the device only through n, that is through its largest gm/ID, which lies between
        {min(g_max):.1f} and {max(g_max):.1f} S/A for the four devices. Their tail currents therefore agree: the two 1.2 V devices differ by {spread:.1f} % at {AMPLITUDES[0] * 1e3:g} mV.
        A change of the HD3 target by 1 dB moves the current by {percent_per_dB:.1f} % at {AMPLITUDES[0] * 1e3:g} mV, and the simulated HD3 of {chosen} misses its target by up to {scatter:.1f} dB,
        so a current difference of this size is below what the sizing can resolve. The width decides: {chosen} needs {c10['W'] * 1e6:.0f} µm at {AMPLITUDES[0] * 1e3:g} mV and
        {c40['W'] * 1e6:.0f} µm at {AMPLITUDES[1] * 1e3:g} mV, the p-channel 1.2 V device {ratio['sg13_lv_pmos']:.1f} times as much (its current density is lower), and the 3.3 V devices
        {ratio['sg13_hv_nmos']:.1f} and {ratio['sg13_hv_pmos']:.0f} times as much besides needing a 3.3 V supply. {chosen} is the device. The RF variants have the same DC behaviour and are not
        considered, since the circuit runs at low frequency.
    """)
    fig, axes = figure(1, 2, size=(9.2, 3.8))
    for name, mos_i in devices.items():
        designs = [size(mos_i, lengths[name], SPECS[0], vid) for vid in VID]
        axes[0].plot(VID * 1e3, [d["I0"] * 1e3 for d in designs], label=name)
        axes[1].plot(VID * 1e3, [d["W"] * 1e6 for d in designs], label=name)
    axes[0].set_ylabel("Tail current I0 (mA)")
    axes[1].set_ylabel("Width of each transistor W (µm)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Input amplitude vid,pk (mV)")
    axes[1].legend(loc="upper right")
    rep.figure(fig, "devices", f"Tail current (left) and width (right) that the four standard devices need for HD3 = {SPECS[0]:g} dB and a gain of {AV:g} as the input amplitude grows; the four current curves overlap.")

    # ---- design
    rep.heading("Design")
    n_chosen = c10["n"]
    table = []
    for point in POINTS:
        d, b = sizes[chosen][point], BOOK[point]
        table.append([point[0], point[1] * 1e3, d["q"], d["g"], d["I0"] * 1e3, d["W"] * 1e6, d["ng"], d["VGS"], b[4], b[0], b[1]])
    rep.table(["HD3 (dB)", "vid,pk (mV)", "q", "gm/ID (S/A)", "I0 (mA)", "W (µm)", "Fingers", "VGS (V)", "Book: gm/ID (S/A)", "Book: I0 (mA)", "Book: W (µm)"], table,
              caption=f"{chosen}, L = {eng(L, 'm')}: n = {n_chosen:.3f} from the largest gm/ID ({c10['G']:.2f} S/A at VDS = {mos.vdd / 2:g} V; UT = {ut(mos) * 1e3:.2f} mV), "
                      f"q from eq. (4.31), gm/ID = 1/(n UT (1 + q)), gm = Av/RL = {eng(AV / RL, 'S')}, ID = gm/(gm/ID), I0 = 2 ID, W = ID/JD. The last three columns are the book's values for its 65 nm device.", digits=4)
    fig, axes = figure(2, 1, size=(6.4, 6.0), sharex=True)
    for hd, style in zip(SPECS, ("-", "--")):
        designs = [size(mos, L, hd, vid) for vid in VID]
        axes[0].plot(VID * 1e3, [d["I0"] * 1e3 for d in designs], style, color="C0", label=f"HD3 = {hd:g} dB")
        axes[1].plot(VID * 1e3, [d["W"] * 1e6 for d in designs], style, color="C0", label=f"HD3 = {hd:g} dB")
    for point in POINTS:
        d, b = sizes[chosen][point], BOOK[point]
        axes[0].plot(point[1] * 1e3, d["I0"] * 1e3, "o", color="C0")
        axes[1].plot(point[1] * 1e3, d["W"] * 1e6, "o", color="C0")
        axes[0].plot(point[1] * 1e3, b[0], "x", color="gray")
        axes[1].plot(point[1] * 1e3, b[1], "x", color="gray", label="book, 65 nm" if point == POINTS[0] else None)
    axes[0].set_ylabel("Tail current I0 (mA)")
    axes[1].set_ylabel("Width of each transistor W (µm)")
    axes[1].set_xlabel("Input amplitude vid,pk (mV)")
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper right")
    rep.figure(fig, "sizing", f"{chosen}: tail current (top) and width (bottom) that the amplifier needs for each distortion target as the input amplitude grows (cf. the book's Figure 4.21); "
                              "dots: the four points simulated, crosses: the book's values at the same points.")
    q_ratio = c40["q"] / c10["q"]
    current_ratio = [sizes[chosen][(hd, AMPLITUDES[1])]["I0"] / sizes[chosen][(hd, AMPLITUDES[0])]["I0"] for hd in SPECS]
    book_ratio = [BOOK[(hd, AMPLITUDES[1])][0] / BOOK[(hd, AMPLITUDES[0])][0] for hd in SPECS]
    rep.text(f"""
        When the amplitude grows fourfold, q rises from {c10['q']:.2f} to {c40['q']:.2f} at {SPECS[0]:g} dB ({q_ratio:.0f} times) and gm/ID falls from {c10['g']:.1f} to {c40['g']:.1f} S/A: for the same
        distortion a larger signal needs a more strongly inverted transistor (the book's text says "lower q" here; its errata correct this to "higher q"). The current grows
        {current_ratio[0]:.2f} times at {SPECS[0]:g} dB and {current_ratio[1]:.2f} times at {SPECS[1]:g} dB (the book: {book_ratio[0]:.2f} and {book_ratio[1]:.2f}); the width falls
        {c10['W'] / c40['W']:.0f} times, because the current density rises faster than the current.
    """)

    # ---- ngspice
    rep.heading("ngspice check")
    gain_rows, g_rows, hd_rows = [], [], []
    for point in POINTS:
        d, r = sizes[chosen][point], sims[chosen, point]
        label = f"{point[0]:g} dB, {point[1] * 1e3:g} mV"
        g_rows += [(f"gm/ID, {label} (S/A)", d["g"], r["g"]), (f"gm/ID from the tables at the simulated VDS and VSB, {label} (S/A)", r["table_g"], r["g"])]
        gain_rows += [(f"Differential gain, {label}", AV, r["gain"]), (f"Differential gain from gm and gds of the tables, {label}", r["table_av"], r["gain"])]
        hd_rows.append([point[0], point[1] * 1e3, r["ekv_hd3"], r["table_hd3"], r["grounded"]["hd3"], r["hd3"], r["book_cm"]["hd3"], r["hd3"] - r["grounded"]["hd3"], BOOK[point][3]])
    book_g = ", ".join(f"{BOOK[p][2]:g}" for p in POINTS)
    book_design = ", ".join(f"{BOOK[p][4]:g}" for p in POINTS)
    rep.compare(g_rows + gain_rows, labels=("Design / tables", "ngspice"),
                caption=f"The four design points of {chosen} in ngspice (W and I0 of the design table, VDD = {mos.vdd:g} V, the gate common mode set so that VDS = {mos.vdd / 2:g} V, {RL:g} Ω loads). "
                        f"For comparison the book's SPICE gm/ID are {book_g} S/A against its design values {book_design} S/A.", digits=4)
    rep.table(["HD3 target (dB)", "vid,pk (mV)", "Eq. (4.31) at the simulated gm/ID (dB)", "Tables: gm, gm2, gm3 at the simulated bias (dB)", "ngspice, ideal drains (dB)",
               "ngspice, 200 Ω loads (dB)", "Same, gate common mode 1 V (dB)", "Loads minus ideal drains (dB)", "Book: SPICE (dB)"], hd_rows, digits=4,
              caption="HD3 at the four design points. The tables' column is eq. (4.31) written with the transistor's own gm, gm2 and gm3 at the operating point that ngspice finds "
                      "(the third-order coefficient of the differential current is gm3/24 - gm2²/(8 gm1)); the circuit with ideal drain voltages checks it. "
                      "The loaded amplifier is the circuit of Figure 4.20; its common mode is set for VDS = VDD/2, and in the next-to-last column fixed at the book's 1 V.")
    gd_gap = max(abs(sims[chosen, p]["table_hd3"] - sims[chosen, p]["grounded"]["hd3"]) for p in POINTS)
    load_gap = [sims[chosen, p]["hd3"] - sims[chosen, p]["grounded"]["hd3"] for p in POINTS]
    ekv_gap = [sims[chosen, p]["grounded"]["hd3"] - sims[chosen, p]["ekv_hd3"] for p in POINTS]
    cm_gap = max(abs(sims[chosen, p]["book_cm"]["hd3"] - sims[chosen, p]["hd3"]) for p in POINTS)
    scan_point = (SPECS[1], AMPLITUDES[0])  # the point where the loads change the HD3 most
    scan = load_scan(mos, L, sizes[chosen][scan_point], sims[chosen, scan_point], "ex4_04_scan")
    curves = figure_curves(mos, L)
    fig, ax = figure()
    g_axis = np.linspace(3.5, c10["G"] * 0.97, 200)
    for n_book, style, label in ((1.0, ":", "eq. (4.31), n = 1"), (1.5, "--", "eq. (4.31), n = 1.5")):
        G = 1 / (n_book * ut(mos))
        ax.plot(g_axis, 20 * np.log10(hd3_pair_ekv(G, G / g_axis - 1, AMPLITUDES[0])), style, color="gray", label=label)
    ax.plot(g_axis, 20 * np.log10(hd3_pair_ekv(c10["G"], c10["G"] / g_axis - 1, AMPLITUDES[0])), "-", color="C1", label=f"eq. (4.31), n = {c10['n']:.2f} of {chosen}")
    ax.plot([c["g_sim"] for c in curves], [c["hd3_table"] for c in curves], "-", color="C2", label="tables (gm, gm2, gm3 at the bias)")
    ax.plot([c["g_sim"] for c in curves], [c["hd3_sim"] for c in curves], "o", color="C0", label="ngspice, ideal drain voltages")
    ax.plot([c["g_amp"] for c in curves], [c["hd3_amp"] for c in curves], "s", color="C3", markerfacecolor="none", label=f"ngspice, amplifier with {RL:g} Ω loads (gm = {eng(AV / RL, 'S')})")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("HD3 at vid,pk = 10 mV (dB)")
    ax.set_ylim(-130, -40)
    ax.legend(loc="lower left", fontsize=7)
    rep.figure(fig, "hd3_gmid", f"HD3 of the pair of {chosen} against gm/ID for a 10 mV amplitude: eq. (4.31) for n = 1, 1.5 and the device's own slope factor, the tables, and ngspice "
                                "with ideal drain voltages and with the loaded amplifier (cf. the book's Figure 4.19a).")
    rep.text(f"""
        The gm/ID of the sized circuits lands within {max(abs(100 * (sims[chosen, p]['g'] / sizes[chosen][p]['g'] - 1)) for p in POINTS):.1f} % of the design value (the book's SPICE is {min(book_g_error):.0f} to
        {max(book_g_error):.0f} % above its design values), and the tables reproduce it within {max(abs(100 * (sims[chosen, p]['table_g'] / sims[chosen, p]['g'] - 1)) for p in POINTS):.1f} % once the VDS and the source-bulk voltage of the operating point are used:
        the design looks gm/ID up at VSB = 0, whereas the sources of the pair sit {min(sims[chosen, p]['sim']['m1_vsb'] for p in POINTS):.2f} to {max(sims[chosen, p]['sim']['m1_vsb'] for p in POINTS):.2f} V above the bulk.
        The HD3 that the tables give at the simulated bias agrees with ngspice for ideal drain voltages within {gd_gap:.2f} dB, which validates the third-order coefficient gm3/24 - gm2²/(8 gm1) and the
        tables' derivatives. The loaded amplifier is {min(load_gap):+.1f} to {max(load_gap):+.1f} dB away from that ideal-drain value, so that its HD3 is up to {scatter:.1f} dB from the target. The check below shows
        why: at the point that departs most ({scan_point[0]:g} dB, {scan_point[1] * 1e3:g} mV) the difference shrinks as the load resistance falls, and the drain swing it brings is the effect that the
        book's Section 4.2.3 and its comment on this example describe. Eq. (4.31) with the device's own n is {min(ekv_gap):+.1f} to {max(ekv_gap):+.1f} dB from the ideal-drain simulation at these points, and the curves for n = 1 and 1.5
        in Figure {rep.example}-3 enclose it. Fixing the gate common mode at the book's 1 V instead of setting VDS changes the HD3 by at most {cm_gap:.1f} dB (n-channel pair only: with the gates of the p-channel pair at 1 V its sources would have
        to sit {sizes['sg13_lv_pmos'][first]['VGS']:.2f} V above them, at {VCM_BOOK + sizes['sg13_lv_pmos'][first]['VGS']:.2f} V on a {devices['sg13_lv_pmos'].vdd:g} V supply, a bias that no 1.2 V design can use, and ngspice's transient of that circuit {pmos_cm_failure}).
    """)
    rep.table(["RL (Ω)", "Differential gain", "HD3, ngspice (dB)", "Minus the ideal-drain HD3 (dB)"],
              [[resistance, gain, hd3, hd3 - sims[chosen, scan_point]["grounded"]["hd3"]] for resistance, gain, hd3 in scan], digits=4,
              caption=f"{chosen}, {scan_point[0]:g} dB and {scan_point[1] * 1e3:g} mV design: the same transistors, current and DC drain voltage with load resistors of other values "
                      f"(ideal drain voltages: {sims[chosen, scan_point]['grounded']['hd3']:.2f} dB).")

    # the gain: the book neglects gds; the pair has a gain below the specification
    corrected = {point: size(mos, L, *point, with_gds=True) for point in POINTS}
    sims_gds = {point: simulate(mos, L, corrected[point], f"ex4_04_gds{k}") for k, point in enumerate(POINTS)}
    gain_shortfall = [100 * (sims[chosen, p]["gain"] / AV - 1) for p in POINTS]
    gds_rl = RL * mos.lookup("GDS", GM_ID=c10["g"], L=L) * c10["W"] / mos.W
    rep.text(f"""
        The differential gain misses the specification by {-max(gain_shortfall):.1f} to {-min(gain_shortfall):.1f} %. The book sets gm = Av/RL and neglects the output conductance, which is acceptable for its
        device; here gds RL is {gds_rl:.2f} at {c10['g']:.1f} S/A (gm/gds = {mos.lookup('GM_GDS', GM_ID=c10['g'], L=L):.0f}) and the gain is gm RL / (1 + gds RL), as the tables' gm and gds confirm in the table above.
        Sizing for the gain with gds included, gm = Av / (RL (1 - Av gds/gm)) with gm/gds from the table, gives the pairs below.
    """)
    rows = []
    for point in POINTS:
        d, r = corrected[point], sims_gds[point]
        rows.append([point[0], point[1] * 1e3, d["gm"] * 1e3, d["g"], d["I0"] * 1e3, d["W"] * 1e6, r["gain"], r["hd3"]])
    rep.table(["HD3 target (dB)", "vid,pk (mV)", "gm (mS)", "gm/ID (S/A)", "I0 (mA)", "W (µm)", "Gain, ngspice", "HD3, ngspice (dB)"], rows, digits=4,
              caption=f"The four design points sized for a gain of {AV:g} including gds: the same gm/ID, a larger gm.")
    gds_gain = [r["gain"] for r in sims_gds.values()]

    # ---- differences from the book
    rep.heading("Differences from the book")
    book_jd = BOOK[first][0] * 1e-3 / 2 / (BOOK[first][1] * 1e-6)  # A/m, numerically µA/µm
    jd = c10["ID"] / c10["W"]  # A/m
    rep.text(f"""
        The shortest channel of {chosen} is {L * 1e6:.2f} µm, not 100 nm; its largest gm/ID, {c10['G']:.1f} S/A, gives n = {n_chosen:.2f} against the book's 1.29 (29.8 S/A), so that for the same HD3 the
        pair is biased at a slightly lower gm/ID ({c10['g']:.1f} against {BOOK[first][4]:g} S/A at 10 mV) and takes {c10['I0'] * 1e3:.3f} mA against {BOOK[first][0]:g} mA. The width, {c10['W'] * 1e6:.0f} µm against
        {BOOK[first][1]:g} µm, is larger because the current density at this inversion level is lower in this process ({jd:.2f} against {book_jd:.2f} µA/µm). The conclusions are the book's: distortion costs current, the cost
        grows faster than the amplitude, and larger signals need stronger inversion. The simulated HD3 of the highest-inversion point ({POINTS[3][0]:g} dB, {POINTS[3][1] * 1e3:g} mV) is {sims[chosen, POINTS[3]]['hd3'] - POINTS[3][0]:+.1f} dB from its target
        (the book: {BOOK[POINTS[3]][3] - POINTS[3][0]:+.1f} dB, which it attributes to the drain swing), that of the {POINTS[2][0]:g} dB, {POINTS[2][1] * 1e3:g} mV point {sims[chosen, POINTS[2]]['hd3'] - POINTS[2][0]:+.1f} dB
        (the book: {BOOK[POINTS[2]][3] - POINTS[2][0]:+.1f} dB); the scan of the load resistance above shows that these departures come from the drain swing, which the ideal-drain simulation lacks. After the gain is
        corrected for gds the amplifier reaches {min(gds_gain):.2f} to {max(gds_gain):.2f}.
    """)

    for key, unit in (("n", ""), ("g", "S/A"), ("q", ""), ("I0", "A"), ("W", "m")):
        rep.value(f"{key}_{abs(SPECS[0]):g}dB_10mV", c10[key], unit)
        rep.value(f"{key}_{abs(SPECS[0]):g}dB_40mV", c40[key], unit)
    rep.value("device", chosen)
    for point in POINTS:
        rep.value(f"hd3_ngspice_{abs(point[0]):g}dB_{point[1] * 1e3:g}mV", sims[chosen, point]["hd3"], "dB")
    best = sims[chosen, first]
    rep.summary(
        f"Differential pair for Av = {AV:g}, RL = {RL:g} Ω, HD3 = {SPECS[0]:g} dB at 10 to 40 mV",
        f"W = {c10['W'] * 1e6:.0f} µm, I0 = {c10['I0'] * 1e3:.2f} mA at 10 mV ({c40['W'] * 1e6:.0f} µm, {c40['I0'] * 1e3:.2f} mA at 40 mV), L = {L * 1e6:.2f} µm, gm/ID = {c10['g']:.1f} S/A; "
        f"HD3 = {best['hd3']:.1f} dB and Av = {best['gain']:.2f} in ngspice at 10 mV",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
