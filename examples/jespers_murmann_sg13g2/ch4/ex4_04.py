"""Example 4.4: sizing of a differential amplifier from a distortion specification (book p. 198-204).

Book: the amplifier of Figure 4.20 (a differential pair, 200 ohm load resistors, an ideal tail current) is to
have a differential gain of 2 and a third-harmonic distortion of -60 dB, and then of -70 dB, for input amplitudes
of 10 to 40 mV at L = 100 nm: tail current and width against the amplitude (Figure 4.21), checked in SPICE at the
extreme points (Table 4.1). In the book's 65 nm process the pair needs gm = 10 mS; at 10 mV and -60 dB that is
gm/ID = 24.2 S/A, I0 = 0.826 mA and W = 321 um.

Here the amplifier is sized as the circuit it is. The book's flow takes gm = Av/RL and gm/ID from the HD3 of the pair with
ideal drain voltages (eq. 4.31); the output conductance of the transistors loads RL (the gain is gm RL / (1 + gds RL)) and
the swing of the drains changes the distortion. The tables hold all that is needed to include both: gm and gds give the
gain, and the derivatives of the drain current up to the third order give the cubic coefficient of the loaded pair
(`pair_series` of _ch4.py). The flow of `size` solves for the gm/ID at which that coefficient gives the HD3 asked for, with
the gm that gives the gain, at the VDS and VSB of the circuit. The book's flow is kept (`book_size`) and its numbers
are shown next to the new ones.
"""

import numpy as np

from _ch4 import diff_pair_hd, grounded_pair_hd, hd3_pair_ekv, n_slope, pair_hd3, pair_series, q_for_hd3_pair, run_parallel, ut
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
SWEEP_G = (4.5, 6.0, 8.0, 10.0, 13.0, 16.0, 19.0, 22.0, 24.5, 26.0)  # gm/ID of the HD3 curve of the amplifier (S/A)
VCM_BOOK = 1.0  # the common-mode input voltage of the book's SPICE runs, V
RL_SCAN = (200.0, 100.0, 50.0, 20.0, 10.0)  # load resistances of the check on the drain swing, ohm
G_LOW, G_STEP = 3.0, 0.05  # the grid of gm/ID of the design curves (S/A)
G_FLOOR_MAX = 14.0  # the search for the lowest distortion of the loaded pair runs over gm/ID up to this value (S/A)
VDS_FLOOR = (0.4, 0.5, 0.6, 0.65, 0.7, 0.75)  # the drain-source voltages of the search for the HD3 floor at 40 mV, V

# the transient of the very wide transistors of the weak-inversion points chases picoamperes of noise in the gate currents with the
# default absolute current tolerance of the distortion runs (1e-14 A, "timestep too small"); 1e-12 A is still 1e-8 of the signal currents
ABSTOL = [".options abstol=1e-12"]


def ppm(db):
    """A level in dB as a ratio in parts per million (-60 dB is 1000 ppm)."""
    return 1e6 * 10 ** (np.asarray(db, dtype=float) / 20)


def db_of(ratio):
    return 20 * np.log10(ratio)


# ---- the book's flow ------------------------------------------------------------------------------------

def book_size(mos, L, hd3_db, vid):
    """The book's flow for one device: n from the largest gm/ID, q from eq. (4.31) for the HD3 asked for at
    the amplitude vid, gm/ID = 1/(n UT (1 + q)), gm = Av/RL, ID = gm / (gm/ID) and W = ID / JD (tables at VSB = 0)."""
    G = float(np.nanmax(mos.lookup("GM_ID", L=L)))  # = 1/(n UT)
    q = q_for_hd3_pair(G, hd3_db, vid)
    g = G / (1 + q)
    gm = AV / RL
    ID = gm / g
    W = ID / mos.lookup("ID_W", GM_ID=g, L=L)
    return dict(G=G, n=n_slope(mos, L), q=q, g=g, gm=gm, ID=ID, I0=2 * ID, W=W, ng=mos.fingers(W),
                VGS=mos.lookup_vgs(GM_ID=g, L=L), hd3=hd3_db, vid=vid)


# ---- the flow with the loads ----------------------------------------------------------------------------

def pair_bias(mos, L, g, vds=None):
    """The amplifier of Figure 4.20 at gm/ID = g (a number or an array) and VDS = vds (default: half the supply), sized for
    the small-signal gain AV with the transistor's own output conductance: gm RL / (1 + gds RL) = AV, so gm = AV / (RL (1 -
    AV gds/gm)) with gm/gds from the table at the operating point, ID = gm / g, W = ID / JD. The source of the pair sits at
    VSB = VDD - VDS - ID RL above the bulk, which the lookups need, so the three are iterated. Arrays (length of g) of the
    gm, ID, W, VGS, VSB and of the coefficients a1 and a3 of the loaded pair (`pair_series`); NaN where the gm/ID is beyond
    the table's or the source would have to be below the bulk."""
    g = np.atleast_1d(np.asarray(g, dtype=float))
    vds = mos.vdd / 2 if vds is None else vds
    vsb = np.zeros_like(g)
    for _ in range(8):
        gm_gds = mos.lookup("GM_GDS", GM_ID=g, L=L, VDS=vds, VSB=vsb)
        gm = AV / (RL * (1 - AV / gm_gds))
        ID = gm / g
        raw = mos.vdd - vds - ID * RL
        vsb = np.maximum(raw, 0.0)
    vsb = np.where(raw >= 0.0, vsb, np.nan)
    W = ID / mos.lookup("ID_W", GM_ID=g, L=L, VDS=vds, VSB=vsb)
    vgs = mos.lookup_vgs(GM_ID=g, L=L, VDS=vds, VSB=vsb)
    a1, a3 = pair_series(mos, W, RL, L=L, VGS=vgs, VDS=vds, VSB=vsb)
    return dict(g=g, vds=vds, vsb=vsb, gm=gm, ID=ID, W=W, vgs=vgs, a1=a1, a3=a3)


_curves = {}


def pair_curves(mos, L):
    """`pair_bias` along a fine grid of gm/ID up to the end of the table's range (computed once per device)."""
    key = (mos.name, mos.corner, mos.temperature, L)
    if key not in _curves:
        gmax = float(np.nanmax(mos.lookup("GM_ID", L=L)))
        _curves[key] = pair_bias(mos, L, np.arange(G_LOW, 1.06 * gmax, G_STEP))
    return _curves[key]


def target_gmid(curves, hd3_db, vid):
    """The gm/ID of the flow with the loads for the HD3 asked for at the amplitude vid, on the design curves, and whether
    the HD3 is reachable: the largest gm/ID (the weakest inversion, so the least current for the gain) at which the HD3 of
    the loaded pair is at most `hd3_db`, found by interpolating where it crosses the target. Where no gm/ID of the table
    reaches it (the loaded pair has a floor, see the section), the gm/ID of the lowest HD3."""
    h = db_of(pair_hd3(curves["a1"], curves["a3"], vid))
    valid = np.isfinite(h)
    met = np.nonzero(valid & (h <= hd3_db))[0]
    if len(met) == 0:
        return float(curves["g"][int(np.nanargmin(np.where(valid, h, np.inf)))]), False
    k = int(met[-1])
    g = curves["g"]
    if k + 1 < len(g) and valid[k + 1]:
        return float(g[k] + (hd3_db - h[k]) / (h[k + 1] - h[k]) * (g[k + 1] - g[k])), True
    return float(g[k]), True


def size(mos, L, hd3_db, vid):
    """The flow with the loads for one device: see `pair_bias` and `target_gmid`. Returns the design (its keys include the
    HD3 that the tables give for it, `hd3_pred`, and `reachable`)."""
    G = float(np.nanmax(mos.lookup("GM_ID", L=L)))
    g, reachable = target_gmid(pair_curves(mos, L), hd3_db, vid)
    p = pair_bias(mos, L, g)
    ID, W = float(p["ID"][0]), float(p["W"][0])
    return dict(G=G, n=n_slope(mos, L), q=G / g - 1, g=g, gm=float(p["gm"][0]), ID=ID, I0=2 * ID, W=W, ng=mos.fingers(W), VGS=float(p["vgs"][0]),
                VSB=float(p["vsb"][0]), hd3=hd3_db, vid=vid, reachable=reachable, hd3_pred=float(db_of(pair_hd3(p["a1"][0], p["a3"][0], vid))))


def size_curve(mos, L, hd3_db, vids):
    """I0 (A) and W (m) of `size` along the amplitudes vids, read from the design curves (NaN where the HD3 is out of reach)."""
    curves = pair_curves(mos, L)
    i0, width = np.full(len(vids), np.nan), np.full(len(vids), np.nan)
    for k, vid in enumerate(vids):
        g, reachable = target_gmid(curves, hd3_db, vid)
        if reachable:
            i0[k] = 2 * np.interp(g, curves["g"], curves["ID"])
            width[k] = np.exp(np.interp(g, curves["g"], np.log(curves["W"])))
    return i0, width


def hd3_floor(mos, L, vid, vds):
    """The lowest HD3 (dB) of the loaded pair over gm/ID at the amplitude vid and VDS = vds, with the gm/ID, the source voltage
    VSB, the tail current and the HD3 that the same transistors would have with ideal drain voltages at that point."""
    g = np.arange(G_LOW, G_FLOOR_MAX, 0.1)
    p = pair_bias(mos, L, g, vds)
    h = db_of(pair_hd3(p["a1"], p["a3"], vid))
    k = int(np.nanargmin(np.where(np.isfinite(h), h, np.inf)))
    a1, a3 = pair_series(mos, p["W"][k], 0.0, L=L, VGS=p["vgs"][k], VDS=vds, VSB=p["vsb"][k])
    return dict(hd3=float(h[k]), g=float(g[k]), vsb=float(p["vsb"][k]), I0=2 * float(p["ID"][k]), ideal=float(db_of(pair_hd3(a1, a3, vid))))


def drain_dc(mos, ID):
    """DC voltage of the drains of the loaded pair: the supply less ID RL (n-channel), or ID RL above ground (p-channel)."""
    return mos.vdd - ID * RL if mos.polarity == "n" else ID * RL


def simulate(mos, L, d, tag, book_common_mode=False):
    """The pair of Figure 4.20 in ngspice (HD3 of the differential output voltage, a transient and an FFT), and the
    same pair with its drains on ideal voltage sources at the DC level they have in the amplifier. The tables' prediction
    for both comes from the derivatives at the operating point that ngspice finds (`pair_series`, with the loads and without).
    `book_common_mode` adds the run with the gate common mode fixed at the book's 1 V."""
    r = diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], RL, tag, vgs=d["VGS"], extra=ABSTOL)
    s = r["sim"]
    at = dict(L=L, VGS=s["m1_vgs"], VDS=s["m1_vds"], VSB=s["m1_vsb"])
    a1, a3 = pair_series(mos, d["W"], RL, **at)
    r["series_hd3"] = float(db_of(pair_hd3(a1, a3, d["vid"])))
    r["series_gain"] = float(RL * (a1 + 3 * a3 * d["vid"] ** 2 / 16))  # the fundamental per volt of vid, as ngspice's FFT gives it
    r["ideal_series_hd3"] = float(db_of(pair_hd3(*pair_series(mos, d["W"], 0.0, **at), d["vid"])))
    r["table_g"] = mos.lookup("GM_ID", L=L, VDS=s["m1_vds"], VSB=s["m1_vsb"], ID_W=s["m1_id"] / d["W"])
    r["grounded"] = grounded_pair_hd(mos, d["W"], L, d["I0"], d["vid"], r["vcm"], drain_dc(mos, s["m1_id"]), tag + "_gd", extra=ABSTOL)
    r["ekv_hd3"] = float(db_of(hd3_pair_ekv(d["G"], d["G"] / r["g"] - 1, d["vid"])))
    if book_common_mode:
        r["book_cm"] = diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], RL, tag + "_cm", vcm=VCM_BOOK, extra=ABSTOL)
    return r


def load_scan(mos, L, d, base, tag):
    """HD3 of the pair at the operating point of `base` (the result of `simulate`) for other load resistors, the far ends
    of the loads moved so that the drains keep their DC voltage: the HD3 tends to that of ideal drain voltages as RL -> 0.
    Returns (RL, gain, HD3 of ngspice in dB, gain and HD3 of the tables' series for that RL) rows."""
    s = base["sim"]
    at = dict(L=L, VGS=s["m1_vgs"], VDS=s["m1_vds"], VSB=s["m1_vsb"])

    def run(item):
        k, resistance = item
        drop = s["m1_id"] * resistance
        vload = drain_dc(mos, s["m1_id"]) + (drop if mos.polarity == "n" else -drop)
        return diff_pair_hd(mos, d["W"], L, d["I0"], d["vid"], resistance, f"{tag}_{k}", vcm=base["vcm"], vsource=s["vtail"], vload=vload, extra=ABSTOL)

    rows = []
    for resistance, r in zip(RL_SCAN, run_parallel(run, list(enumerate(RL_SCAN)), workers=3)):
        a1, a3 = pair_series(mos, d["W"], resistance, **at)
        rows.append((resistance, r["gain"], r["hd3"], float(resistance * (a1 + 3 * a3 * d["vid"] ** 2 / 16)), float(db_of(pair_hd3(a1, a3, d["vid"])))))
    return rows


def figure_curves(mos, L):
    """The HD3 of the pair against gm/ID at an amplitude of 10 mV (Figure 4.19a of the book), from ngspice with ideal
    drain voltages (VGB = VDB = VDD) and for the amplifier of this example sized for the gain at each gm/ID (`pair_bias`),
    each with the tables' prediction at the operating point that ngspice finds."""
    n_channel = mos.polarity == "n"
    vid = AMPLITUDES[0]
    width = 100e-6

    def run(item):
        k, g = item
        vgs = mos.lookup_vgs(GM_ID=g, L=L, VGB=mos.vdd, VDB=mos.vdd)  # the source sits where the pair reaches gm/ID
        vsb = mos.vdd - vgs
        ID = width * mos.lookup("ID_W", GM_ID=g, L=L, VDS=mos.vdd - vsb, VSB=vsb)
        vg, vd = (mos.vdd, mos.vdd) if n_channel else (0.0, 0.0)
        gp = grounded_pair_hd(mos, width, L, 2 * ID, vid, vg, vd, f"ex4_04_curve{k}_gd", extra=ABSTOL)
        at = dict(L=L, VGS=gp["sim"]["m1_vgs"], VDS=gp["sim"]["m1_vds"], VSB=gp["sim"]["m1_vsb"])
        row = dict(g_sim=gp["g"], hd3_sim=gp["hd3"], hd3_table=float(db_of(pair_hd3(*pair_series(mos, width, 0.0, **at), vid))))
        p = pair_bias(mos, L, g)
        if np.isfinite(p["W"][0]):
            amp = diff_pair_hd(mos, float(p["W"][0]), L, 2 * float(p["ID"][0]), vid, RL, f"ex4_04_curve{k}", vgs=float(p["vgs"][0]), extra=ABSTOL)
            at = dict(L=L, VGS=amp["sim"]["m1_vgs"], VDS=amp["sim"]["m1_vds"], VSB=amp["sim"]["m1_vsb"])
            row.update(g_amp=amp["g"], hd3_amp=amp["hd3"], hd3_amp_table=float(db_of(pair_hd3(*pair_series(mos, float(p["W"][0]), RL, **at), vid))))
        return row

    return run_parallel(run, list(enumerate(SWEEP_G)), workers=3)


def main():
    rep = Report("4.4", "Sizing a differential amplifier from distortion specifications", pages="198-204")
    [100 * (BOOK[p][2] / BOOK[p][4] - 1) for p in POINTS]
    rep.text(f"""
        Book: the differential amplifier of Figure 4.20 (a pair M1, M2 with a load resistor of {RL:g} Ω on each drain and an ideal
        tail current I0) is to give a differential gain of {AV:g} with HD3 = {SPECS[0]:g} dB, and again with
        {SPECS[1]:g} dB, for input amplitudes between 10 and 40 mV, with L = 100 nm. The tail current and the transistor
        width are to be plotted against the amplitude and checked in SPICE at the extreme points (Table 4.1). In the
        book's 65 nm process n = 1.29 and gm = Av/RL = 10 mS; at 10 mV and {SPECS[0]:g} dB the pair is biased at gm/ID = {BOOK[POINTS[0]][4]:g} S/A
        with I0 = {BOOK[POINTS[0]][0]:g} mA and W = {BOOK[POINTS[0]][1]:g} µm, at 40 mV at {BOOK[POINTS[1]][4]:g} S/A with {BOOK[POINTS[1]][0]:g} mA and {BOOK[POINTS[1]][1]:g} µm.
    """)

    # ---- both flows for the four standard devices, and the simulations of the new one
    devices = {name: tech.device(name) for name in tech.STANDARD}
    lengths = {name: mos.lmin for name, mos in devices.items()}  # the book's 100 nm is shorter than any device offers
    books = {name: {point: book_size(mos, lengths[name], *point) for point in POINTS} for name, mos in devices.items()}
    sizes = {name: {point: size(mos, lengths[name], *point) for point in POINTS} for name, mos in devices.items()}
    jobs = [(name, k, point) for name in devices for k, point in enumerate(POINTS)]
    results = run_parallel(lambda job: simulate(devices[job[0]], lengths[job[0]], sizes[job[0]][job[2]], f"ex4_04_{job[0][5:]}_{job[1]}",
                                                book_common_mode=(job[0] == "sg13_lv_nmos")), jobs, workers=3)
    sims = {(job[0], job[2]): r for job, r in zip(jobs, results)}

    # the book's fixed common mode of 1 V cannot be applied to the p-channel pair (its sources would be above the supply):
    # the attempt documents what ngspice does with it
    k_first = POINTS.index((SPECS[0], AMPLITUDES[0]))
    d_p = sizes["sg13_lv_pmos"][POINTS[k_first]]
    try:
        pm = diff_pair_hd(devices["sg13_lv_pmos"], d_p["W"], lengths["sg13_lv_pmos"], d_p["I0"], AMPLITUDES[0], RL, "ex4_04_pmos_cm1v", vcm=VCM_BOOK, extra=ABSTOL)
        pmos_cm_text = (f"with its gates at {VCM_BOOK:g} V the sources of the pair sit at {pm['sim']['vtail']:.2f} V in ngspice, {pm['sim']['vtail'] - devices['sg13_lv_pmos'].vdd:.2f} V above the {devices['sg13_lv_pmos'].vdd:g} V supply, a bias that no 1.2 V design can use "
                        "(the simulation converges only because the ideal tail current source has no voltage limit)")
    except SimulationError as error:
        pmos_cm_text = (f"with its gates at {VCM_BOOK:g} V its sources would have to sit above the {devices['sg13_lv_pmos'].vdd:g} V supply, a bias that no 1.2 V design can use, and ngspice's transient of that circuit stops with "
                        + next((line.strip().split(";")[0].split(": ")[-1].lower() for line in str(error).splitlines() if "Timestep too small" in line), "an error"))

    # ---- device choice
    lv = [name for name in devices if "_lv_" in name]
    first, second = POINTS[0], POINTS[1]  # the candidates are compared at -60 dB, at both amplitudes
    rows = {}
    for name in devices:
        row = {"L (µm)": lengths[name] * 1e6, "n": sizes[name][first]["n"], "max gm/ID (S/A)": sizes[name][first]["G"]}
        for point in (first, second):
            d, r = sizes[name][point], sims[name, point]
            tag = f"{point[1] * 1e3:g} mV"
            row[f"gm/ID at {tag} (S/A)"] = d["g"]
            row[f"I0 at {tag} (mA)"] = d["I0"] * 1e3
            row[f"W at {tag} (µm)"] = d["W"] * 1e6
            row[f"HD3 ngspice at {tag} (dB)"] = r["hd3"]
            row[f"gain ngspice at {tag}"] = r["gain"]
        rows[name] = row
    total = {name: sizes[name][first]["I0"] + sizes[name][second]["I0"] for name in devices}
    book_total = {name: books[name][first]["I0"] + books[name][second]["I0"] for name in devices}
    low_current = min(total[name] for name in lv)
    tied = [name for name in lv if total[name] <= (1 + TIE) * low_current]
    chosen = min(tied, key=lambda name: sizes[name][first]["W"])
    other = [name for name in lv if name != chosen][0]
    book_pick = min([name for name in lv if book_total[name] <= (1 + TIE) * min(book_total[n] for n in lv)], key=lambda name: books[name][first]["W"])
    mos, L = devices[chosen], lengths[chosen]
    for name in devices:
        relative = f"{100 * (total[name] / total[chosen] - 1):+.1f} % current, {sizes[name][first]['W'] / sizes[chosen][first]['W']:.1f}x the width of {chosen}"
        if name == chosen:
            rows[name]["verdict"] = f"lowest tail current of the 1.2 V devices, {total[name] * 1e3:.2f} mA for the two amplitudes together" + (
                f"; within {100 * TIE:.0f} % of the lowest, the narrowest" if len(tied) > 1 else "")
        elif "_hv_" in name:
            rows[name]["verdict"] = f"needs a 3.3 V supply (VDS = {devices[name].vdd / 2:g} V); {relative}"
        else:
            rows[name]["verdict"] = relative
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"The four standard devices at their shortest channels and VDS = half their supply, sized with the tables' analysis of the loaded pair for a gain of {AV:g} and "
                   f"HD3 = {SPECS[0]:g} dB at {AMPLITUDES[0] * 1e3:g} and {AMPLITUDES[1] * 1e3:g} mV, with the gain and the HD3 that ngspice gives for the circuit of Figure 4.20 (gm/ID, I0 and W are the design).", digits=4)
    c10, c40 = sizes[chosen][first], sizes[chosen][second]
    o10, o40 = sizes[other][first], sizes[other][second]
    spread = {tag: (min(sizes[n][point]["I0"] for n in devices), max(sizes[n][point]["I0"] for n in devices)) for tag, point in (("10", first), ("40", second))}
    book_spread = 100 * (max(book_total[n] for n in lv) / min(book_total[n] for n in lv) - 1)
    reason = (f"it meets the target at q = {c40['q']:.1f} (gm/ID = {c40['g']:.1f} S/A) against {o40['q']:.1f} ({o40['g']:.1f} S/A), in line with its smaller largest gm/ID ({c10['G']:.1f} against {o10['G']:.1f} S/A), "
              "which lowers the HD3 of eq. (4.31) at a given q" if c10["G"] < o10["G"] else f"it meets the target at gm/ID = {c40['g']:.1f} S/A against {o40['g']:.1f} S/A for {other}")
    rep.text(f"""
        Both specifications are those of the loaded amplifier, so each device is sized for that circuit: the gain gm RL / (1 + gds RL) = {AV:g} fixes gm with the device's own gds, the HD3 of the pair with its loads,
        from the tables' derivatives of the drain current (the cubic coefficient is given below), fixes gm/ID, and ID = gm / (gm/ID) and W = ID / JD are taken at the VDS and the source voltage VSB = VDD - VDS - ID RL of the circuit.
        The tail currents are close at {AMPLITUDES[0] * 1e3:g} mV ({spread['10'][0] * 1e3:.2f} to {spread['10'][1] * 1e3:.2f} mA for the four devices) and differ at {AMPLITUDES[1] * 1e3:g} mV ({spread['40'][0] * 1e3:.2f} to {spread['40'][1] * 1e3:.2f} mA).
        {chosen} needs {abs(100 * (c40['I0'] / o40['I0'] - 1)):.0f} % {'less' if c40['I0'] < o40['I0'] else 'more'} current than {other} at {AMPLITUDES[1] * 1e3:g} mV and {abs(100 * (c10['I0'] / o10['I0'] - 1)):.1f} % {'less' if c10['I0'] < o10['I0'] else 'more'} at {AMPLITUDES[0] * 1e3:g} mV:
        {reason}. Over the two amplitudes it needs {total[chosen] * 1e3:.2f} mA against {total[other] * 1e3:.2f} mA{' (not a tie within ' + format(100 * TIE, '.0f') + ' %)' if len(tied) == 1 else ''}, in transistors that are
        {c10['W'] / o10['W']:.1f} and {c40['W'] / o40['W']:.1f} times as wide ({c10['W'] * 1e6:.0f} against {o10['W'] * 1e6:.0f} µm and {c40['W'] * 1e6:.0f} against {o40['W'] * 1e6:.0f} µm).
        {"The book's flow, which neglects the loads, put the two 1.2 V devices within " + format(book_spread, '.1f') + " % of each other and took " + book_pick + " for its width; with the loads included " + chosen + " is the choice." if book_pick != chosen else "The choice is that of the book's flow, which neglects the loads."}
        The 3.3 V devices need {sizes['sg13_hv_nmos'][first]['I0'] * 1e3:.2f} and {sizes['sg13_hv_pmos'][first]['I0'] * 1e3:.2f} mA at {AMPLITUDES[0] * 1e3:g} mV and a {devices['sg13_hv_nmos'].vdd:g} V supply (their drains sit at VDS = {devices['sg13_hv_nmos'].vdd / 2:g} V), and are much wider.
        The RF variants have the same DC behaviour and are not considered, since the circuit runs at low frequency.
    """)
    fig, axes = figure(1, 2, size=(9.2, 3.8))
    for name, mos_i in devices.items():
        i0, width = size_curve(mos_i, lengths[name], SPECS[0], VID)
        axes[0].plot(VID * 1e3, i0 * 1e3, label=name)
        axes[1].plot(VID * 1e3, width * 1e6, label=name)
    axes[0].set_ylabel("Tail current I0 (mA)")
    axes[1].set_ylabel("Width of each transistor W (µm)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Input amplitude vid,pk (mV)")
    axes[1].legend(loc="upper right")
    rep.figure(fig, "devices", f"Tail current (left) and width (right) that the four standard devices need for HD3 = {SPECS[0]:g} dB and a gain of {AV:g} in the loaded amplifier as the input amplitude grows.")

    # ---- the bend of the curves above: where the target meets a shoulder of the HD3 along gm/ID the weakest inversion that meets it jumps
    gd = {name: np.array([target_gmid(pair_curves(devices[name], lengths[name]), SPECS[0], v)[0] for v in VID]) for name in devices}
    bend_name = max(gd, key=lambda name: np.abs(np.diff(gd[name])).max())
    kb = int(np.argmax(np.abs(np.diff(gd[bend_name]))))
    bend_mos, bend_L = devices[bend_name], lengths[bend_name]
    bend_vids = [float(VID[k]) for k in (max(kb - 4, 0), kb, kb + 1, min(kb + 5, len(VID) - 1))]
    bend_designs = [size(bend_mos, bend_L, SPECS[0], v) for v in bend_vids]
    bend_sims = run_parallel(lambda item: diff_pair_hd(bend_mos, item[1]["W"], bend_L, item[1]["I0"], item[1]["vid"], RL, f"ex4_04_bend{item[0]}", vgs=item[1]["VGS"], extra=ABSTOL),
                             list(enumerate(bend_designs)), workers=3)
    bend_at = pair_bias(bend_mos, bend_L, [gd[bend_name][kb], gd[bend_name][kb + 1]])
    bend_loaded = db_of(pair_hd3(bend_at["a1"], bend_at["a3"], VID[kb]))
    bend_ideal = [float(db_of(pair_hd3(*pair_series(bend_mos, bend_at["W"][j], 0.0, L=bend_L, VGS=bend_at["vgs"][j], VDS=bend_at["vds"], VSB=bend_at["vsb"][j]), VID[kb]))) for j in range(2)]
    rep.text(f"""
        The curves are smooth except for a bend of {bend_name} at {bend_vids[1] * 1e3:.1f} to {bend_vids[2] * 1e3:.1f} mV, where its design gm/ID falls from {gd[bend_name][kb]:.1f} to {gd[bend_name][kb + 1]:.1f} S/A in one step of {(VID[1] - VID[0]) * 1e3:.1f} mV
        in the amplitude. Along gm/ID the HD3 of its loaded pair has a shoulder: at {bend_vids[1] * 1e3:.1f} mV it changes by only {abs(bend_loaded[1] - bend_loaded[0]):.2f} dB between those two gm/ID (with ideal drain voltages the same two bias points differ by
        {abs(bend_ideal[1] - bend_ideal[0]):.1f} dB), so a target on the shoulder is met by a wide range of inversion levels and the design takes the weakest of them. ngspice confirms the designs on both sides of the bend (table).
    """)
    rep.table(["vid,pk (mV)", "gm/ID (S/A)", "I0 (mA)", "W (µm)", "HD3 of the design, tables (dB)", "HD3, ngspice (dB)", "Differential gain, ngspice"],
              [[d["vid"] * 1e3, d["g"], d["I0"] * 1e3, d["W"] * 1e6, d["hd3_pred"], r["hd3"], r["gain"]] for d, r in zip(bend_designs, bend_sims)], digits=4,
              caption=f"{bend_name}, HD3 target {SPECS[0]:g} dB: designs on both sides of the bend of its curve in Figure {rep.example}-{len(rep._figures)}, sized with the loads and simulated in ngspice.")

    # ---- design
    rep.heading("Design")
    rep.text("""
        The sizing uses the tables' derivatives of the drain current at the bias point: gm = dID/dVGS, gds = dID/dVDS, gm2 and gm3 (the second and third derivatives with respect to VGS), gds2 and gds3 (with respect to VDS) and the mixed ones
        x11 = d²ID/dVGS dVDS, x21 = d³ID/dVGS² dVDS and x12 = d³ID/dVGS dVDS². With u = vid/2 at one gate and -u at the other, each drain current is a1 u + a3 u³: the tail current fixes the sum of the two, so the even terms cancel through a
        movement s2 u² of the common source node, and the differential output is RL (a1 vid + a3 vid³/4). Expanding the drain current in VGS and VDS, with the drain voltage fed back through the load (vds = -RL i - s), and comparing the
        coefficients of equal powers of u gives
    """)
    rep.code("a1 = gm / (1 + gds RL)\n"
             "s2 = (gm2/2 - x11 RL a1 + gds2 RL^2 a1^2/2) / (gm + gds)\n"
             "a3 = (gm3/6 - gm2 s2 + x11 s2 (RL a1 - 1) + gds2 RL a1 s2 - x21 RL a1/2 + x12 RL^2 a1^2/2 - gds3 RL^3 a1^3/6) / (1 + gds RL)\n"
             "HD3 = |a3| vid^2/16 / |a1 + 3 a3 vid^2/16|")
    rep.text("""
        (`pair_series` and `pair_hd3` in `_ch4.py`.) For RL = 0 and a negligible gds, a3 = gm3/6 - gm2²/(2 gm), the book's expression per vid³; the gain per volt of vid is RL a1. The movement of the source node also changes the threshold through the body
        effect; the tables hold no derivatives for it, so it is left out, and the checks below show what that costs.
    """)
    n_chosen = c10["n"]
    table = []
    for point in POINTS:
        d, b = sizes[chosen][point], BOOK[point]
        table.append([point[0], d["hd3_pred"], point[1] * 1e3, d["q"], d["g"], d["gm"] * 1e3, d["I0"] * 1e3, d["W"] * 1e6, d["ng"], d["VGS"], d["VSB"], b[4], b[0], b[1]])
    rep.table(["HD3 target (dB)", "HD3 of the design, tables (dB)", "vid,pk (mV)", "q", "gm/ID (S/A)", "gm (mS)", "I0 (mA)", "W (µm)", "Fingers", "VGS (V)", "VSB (V)", "Book: gm/ID (S/A)", "Book: I0 (mA)", "Book: W (µm)"], table,
              caption=f"{chosen}, L = {eng(L, 'm')}, VDS = {mos.vdd / 2:g} V: gm/ID from the HD3 of the loaded pair, gm from the gain with gds (gm RL / (1 + gds RL) = {AV:g}), ID = gm/(gm/ID), I0 = 2 ID, W = ID/JD and VSB = VDD - VDS - ID RL, "
                      f"q = {c10['G']:.2f} S/A / (gm/ID) - 1 with the largest gm/ID (n = {n_chosen:.3f}, UT = {ut(mos) * 1e3:.2f} mV). The last three columns are the book's values for its 65 nm device.", digits=4)
    fig, axes = figure(2, 1, size=(6.4, 6.0), sharex=True)
    for hd, style in zip(SPECS, ("-", "--")):
        i0, width = size_curve(mos, L, hd, VID)
        axes[0].plot(VID * 1e3, i0 * 1e3, style, color="C0", label=f"HD3 = {hd:g} dB")
        axes[1].plot(VID * 1e3, width * 1e6, style, color="C0", label=f"HD3 = {hd:g} dB")
        book_curve = [book_size(mos, L, hd, vid) for vid in VID]
        axes[0].plot(VID * 1e3, [x["I0"] * 1e3 for x in book_curve], style, color="gray", linewidth=0.8, label="book's flow, same device" if hd == SPECS[0] else None)
        axes[1].plot(VID * 1e3, [x["W"] * 1e6 for x in book_curve], style, color="gray", linewidth=0.8)
    for point in POINTS:
        d, b = sizes[chosen][point], BOOK[point]
        face = "C0" if d["reachable"] else "none"
        axes[0].plot(point[1] * 1e3, d["I0"] * 1e3, "o", color="C0", markerfacecolor=face)
        axes[1].plot(point[1] * 1e3, d["W"] * 1e6, "o", color="C0", markerfacecolor=face)
        axes[0].plot(point[1] * 1e3, b[0], "x", color="gray")
        axes[1].plot(point[1] * 1e3, b[1], "x", color="gray", label="book, 65 nm" if point == POINTS[0] else None)
    axes[0].set_ylabel("Tail current I0 (mA)")
    axes[1].set_ylabel("Width of each transistor W (µm)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Input amplitude vid,pk (mV)")
    axes[0].legend(loc="upper left")
    axes[1].legend(loc="upper right")
    rep.figure(fig, "sizing", f"{chosen}: tail current (top) and width (bottom) that the loaded amplifier needs for each distortion target as the input amplitude grows (cf. the book's Figure 4.21); dots: the four points simulated "
                    "(hollow: the target is out of reach, the design is at the lowest distortion), gray: the book's flow for the same device, crosses: the book's values at the same points.")
    q_ratio = c40["q"] / c10["q"]
    current_ratio = c40["I0"] / c10["I0"]
    book_ratio = BOOK[(SPECS[0], AMPLITUDES[1])][0] / BOOK[(SPECS[0], AMPLITUDES[0])][0]
    rep.text(f"""
        When the amplitude grows fourfold, q rises from {c10['q']:.2f} to {c40['q']:.2f} at {SPECS[0]:g} dB ({q_ratio:.0f} times) and gm/ID falls from {c10['g']:.1f} to {c40['g']:.1f} S/A: for the same
        distortion a larger signal needs a more strongly inverted transistor (the book's text says "lower q" here; its errata correct this to "higher q"). The current grows
        {current_ratio:.2f} times at {SPECS[0]:g} dB (the book: {book_ratio:.2f}); the width falls {c10['W'] / c40['W']:.0f} times, because the current density rises faster than the current.
    """)

    # ---- the specification that is out of reach
    unreachable = [p for p in POINTS if not sizes[chosen][p]["reachable"]]
    if unreachable:
        floor_point = unreachable[0]
        floor_vds = min(VDS_FLOOR, key=lambda v: abs(v - mos.vdd / 2))  # the design's own VDS
        floors = {name: {vds: hd3_floor(devices[name], lengths[name], floor_point[1], vds) for vds in VDS_FLOOR} for name in lv}
        floor_rows = []
        for vds in VDS_FLOOR:
            row = [vds]
            for name in lv:
                f = floors[name][vds]
                row += [f["hd3"], f["g"], f["vsb"], f["I0"] * 1e3, f["ideal"]]
            floor_rows.append(row)
        best = {name: min(floors[name].values(), key=lambda f: f["hd3"]) for name in lv}
        best_vds = {name: [v for v, f in floors[name].items() if f is best[name]][0] for name in lv}
        hv_reach = {name: sizes[name][floor_point] for name in devices if "_hv_" in name}
        fp = sizes[chosen][floor_point]
        fl, fl_o = floors[chosen][floor_vds], floors[other][floor_vds]
        reach = {name: [float(v) for v, i in zip(VID, size_curve(devices[name], lengths[name], floor_point[0], VID)[0]) if np.isfinite(i)] for name in lv}
        v_limit = {name: (max(reach[name]) * 1e3 if reach[name] else float("nan")) for name in lv}
        hv_text = (f"The 3.3 V devices reach {floor_point[0]:g} dB at {floor_point[1] * 1e3:g} mV ({hv_reach['sg13_hv_nmos']['I0'] * 1e3:.2f} and {hv_reach['sg13_hv_pmos']['I0'] * 1e3:.2f} mA, from their {devices['sg13_hv_nmos'].vdd:g} V supply), "
                   "which does not help a 1.2 V design." if all(h["reachable"] for h in hv_reach.values()) else "The 3.3 V devices have the same floor.")
        rep.table(["VDS (V)"] + [f"{name[5:]}: {part}" for name in lv for part in ("lowest HD3 with loads (dB)", "at gm/ID (S/A)", "VSB (V)", "I0 (mA)", "ideal drains at that point (dB)")], floor_rows, digits=4,
                  caption=f"The lowest HD3 that the loaded pair reaches at {floor_point[1] * 1e3:g} mV over gm/ID (tables' series, amplifier sized for the gain at each point), for drain-source voltages around the design's, "
                          "and the HD3 of the same transistors with ideal drain voltages at that point.")
        rep.text(f"""
            The specification of {floor_point[0]:g} dB at {floor_point[1] * 1e3:g} mV is out of reach for the 1.2 V devices with these loads. The HD3 of the loaded pair has a minimum along gm/ID: {fp['hd3_pred']:.1f} dB for {chosen} at
            {fp['g']:.1f} S/A and {fl_o['hd3']:.1f} dB for {other} at {fl_o['g']:.1f} S/A (table). Stronger inversion would lower the distortion of the transistors, but for the gm that the gain asks it takes more current, and ID RL then takes the source of
            the pair down towards the bulk (VDD = VDS + VSB + ID RL = {mos.vdd:g} V): at the minimum it is {fp['VSB']:.2f} V above it ({other}: {fl_o['vsb']:.2f} V). The same transistors with ideal drain voltages would give {fl['ideal']:.1f} dB ({other}: {fl_o['ideal']:.1f} dB)
            there, so the swing of the drains accounts for {fl['hd3'] - fl['ideal']:.1f} dB ({fl_o['hd3'] - fl_o['ideal']:.1f} dB) of the distance to the target and the inversion level that the supply allows for the rest. A different VDS does not remove the floor (table): the best of the
            table is {best['sg13_lv_nmos']['hd3']:.1f} dB for sg13_lv_nmos (VDS = {best_vds['sg13_lv_nmos']:g} V, the source {best['sg13_lv_nmos']['vsb'] * 1e3:.0f} mV above the bulk) and {best['sg13_lv_pmos']['hd3']:.1f} dB for sg13_lv_pmos (VDS = {best_vds['sg13_lv_pmos']:g} V), and with the
            source that close to the bulk the tail current source would have no voltage left. With these loads {floor_point[0]:g} dB can be met up to {v_limit[chosen]:.1f} mV by {chosen} and {v_limit[other]:.1f} mV by {other} (the dashed curve of Figure {rep.example}-{len(rep._figures)} ends
            at the first). {hv_text} The design for {floor_point[1] * 1e3:g} mV takes the lowest HD3 of the loaded pair, which ngspice confirms below, and misses the specification by {fp['hd3_pred'] - floor_point[0]:.1f} dB.
        """)

    # ---- ngspice
    rep.heading("ngspice check")
    gain_rows, g_rows, hd_rows, hd_ppm_rows = [], [], [], []
    for point in POINTS:
        d, r = sizes[chosen][point], sims[chosen, point]
        label = f"{point[0]:g} dB, {point[1] * 1e3:g} mV"
        g_rows += [(f"gm/ID, {label} (S/A)", d["g"], r["g"]), (f"gm/ID from the tables at the simulated VDS and VSB, {label} (S/A)", r["table_g"], r["g"]),
                   (f"VGS, {label} (V)", d["VGS"], r["sim"]["m1_vgs"])]
        gain_rows += [(f"Differential gain, {label}", AV, r["gain"]), (f"Differential gain of the tables' series at the simulated bias, {label}", r["series_gain"], r["gain"])]
        hd_ppm_rows += [(f"HD3 of the amplifier, {label} (ppm){'' if d['reachable'] else ', lowest of the pair'}", float(ppm(d["hd3_pred"])), float(ppm(r["hd3"]))),
                        (f"HD3 of the amplifier from the tables at the simulated bias, {label} (ppm)", float(ppm(r["series_hd3"])), float(ppm(r["hd3"]))),
                        (f"HD3 with ideal drain voltages from the tables at the simulated bias, {label} (ppm)", float(ppm(r["ideal_series_hd3"])), float(ppm(r["grounded"]["hd3"])))]
        hd_rows.append([point[0], point[1] * 1e3, r["ekv_hd3"], r["ideal_series_hd3"], r["grounded"]["hd3"], r["series_hd3"], r["hd3"], BOOK[point][3]])
    book_g = ", ".join(f"{BOOK[p][2]:g}" for p in POINTS)
    book_design = ", ".join(f"{BOOK[p][4]:g}" for p in POINTS)
    rep.compare(g_rows + gain_rows + hd_ppm_rows, labels=("Design / tables", "ngspice"),
                caption=f"The four design points of {chosen} in ngspice (W and I0 of the design table, VDD = {mos.vdd:g} V, the gate common mode set so that VDS = {mos.vdd / 2:g} V, {RL:g} Ω loads); HD3 levels as ratios in parts per million "
                        f"(-60 dB is 1000 ppm). For comparison the book's SPICE gm/ID are {book_g} S/A against its design values {book_design} S/A.", digits=4)
    rep.table(["HD3 target (dB)", "vid,pk (mV)", "Eq. (4.31) at the simulated gm/ID (dB)", "Tables, ideal drains (dB)", "ngspice, ideal drains (dB)", "Tables, with loads (dB)", "ngspice, with loads (dB)", "Book: SPICE (dB)"], hd_rows, digits=4,
              caption=f"HD3 at the four design points of {chosen}. The tables' columns are the series of the drain current at the operating point that ngspice finds (`pair_series`: without loads for ideal drain voltages, "
                      f"with the {RL:g} Ω loads for the amplifier of Figure 4.20); eq. (4.31) uses the device's own n.")
    gd_gap = max(abs(sims[chosen, p]["ideal_series_hd3"] - sims[chosen, p]["grounded"]["hd3"]) for p in POINTS)
    load_gap = max(abs(sims[chosen, p]["series_hd3"] - sims[chosen, p]["hd3"]) for p in POINTS)
    every_gap = max(abs(sims[name, p]["series_hd3"] - sims[name, p]["hd3"]) for name in devices for p in POINTS)
    every_gain = max(abs(100 * (sims[name, p]["series_gain"] / sims[name, p]["gain"] - 1)) for name in devices for p in POINTS)
    swing_gap = [sims[chosen, p]["hd3"] - sims[chosen, p]["grounded"]["hd3"] for p in POINTS]
    ekv_gap = [sims[chosen, p]["grounded"]["hd3"] - sims[chosen, p]["ekv_hd3"] for p in POINTS]
    miss = {p: sims[chosen, p]["hd3"] - p[0] for p in POINTS}
    scan_point = max(POINTS, key=lambda p: abs(sims[chosen, p]["hd3"] - sims[chosen, p]["grounded"]["hd3"]))  # where the loads change the HD3 most
    scan = load_scan(mos, L, sizes[chosen][scan_point], sims[chosen, scan_point], "ex4_04_scan")
    curves = figure_curves(mos, L)
    fig, ax = figure()
    g_axis = np.linspace(3.5, c10["G"] * 0.97, 200)
    for n_book, style, label in ((1.0, ":", "eq. (4.31), n = 1"), (1.5, "--", "eq. (4.31), n = 1.5")):
        G = 1 / (n_book * ut(mos))
        ax.plot(g_axis, 20 * np.log10(hd3_pair_ekv(G, G / g_axis - 1, AMPLITUDES[0])), style, color="gray", label=label)
    ax.plot(g_axis, 20 * np.log10(hd3_pair_ekv(c10["G"], c10["G"] / g_axis - 1, AMPLITUDES[0])), "-", color="C1", label=f"eq. (4.31), n = {c10['n']:.2f} of {chosen}")
    pc = pair_curves(mos, L)
    ax.plot(pc["g"], db_of(pair_hd3(pc["a1"], pc["a3"], AMPLITUDES[0])), "-", color="C3", linewidth=1.0, label="tables, amplifier with loads")
    ax.plot([c["g_sim"] for c in curves], [c["hd3_table"] for c in curves], "-", color="C2", label="tables, ideal drain voltages")
    ax.plot([c["g_sim"] for c in curves], [c["hd3_sim"] for c in curves], "o", color="C0", label="ngspice, ideal drain voltages")
    amp = [c for c in curves if "g_amp" in c]
    ax.plot([c["g_amp"] for c in amp], [c["hd3_amp"] for c in amp], "s", color="C3", markerfacecolor="none", label=f"ngspice, amplifier with {RL:g} Ω loads (sized for the gain)")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("HD3 at vid,pk = 10 mV (dB)")
    ax.set_xlim(3.5, 28)
    ax.set_ylim(-100, -50)
    ax.legend(loc="upper left", fontsize=7)
    rep.figure(fig, "hd3_gmid", f"HD3 of the pair of {chosen} against gm/ID for a 10 mV amplitude: eq. (4.31) for n = 1, 1.5 and the device's own slope factor, the tables' series, and ngspice "
                    "with ideal drain voltages and with the loaded amplifier (cf. the book's Figure 4.19a).")
    amp_gap = max(abs(c["hd3_amp"] - c["hd3_amp_table"]) for c in amp)
    ideal_gap = max(abs(c["hd3_sim"] - c["hd3_table"]) for c in curves)
    rep.text(f"""
        The gm/ID of the sized circuits lands within {max(abs(100 * (sims[chosen, p]['g'] / sizes[chosen][p]['g'] - 1)) for p in POINTS):.2f} % of the design value, the gain within {max(abs(100 * (sims[chosen, p]['gain'] / AV - 1)) for p in POINTS):.1f} % of {AV:g}
        and the HD3 within {max(abs(miss[p]) for p in POINTS if sizes[chosen][p]['reachable']):.2f} dB of its target where the target can be reached ({'; '.join(f'{p[0]:g} dB at {p[1] * 1e3:g} mV' for p in POINTS if sizes[chosen][p]['reachable'])}). The sources of the
        pair sit {min(sims[chosen, p]['sim']['m1_vsb'] for p in POINTS):.2f} to {max(sims[chosen, p]['sim']['m1_vsb'] for p in POINTS):.2f} V above the bulk, which the design takes into account. The tables' series gives the HD3 of the circuit with ideal drain voltages
        within {gd_gap:.2f} dB of ngspice at the four points and within {ideal_gap:.2f} dB along gm/ID (Figure {rep.example}-{len(rep._figures)}); for the amplifier with its loads it is within {load_gap:.2f} dB of ngspice at the four points of {chosen}, within {every_gap:.2f} dB at the
        sixteen points of the four devices and within {amp_gap:.2f} dB along gm/ID, and the gain of the series within {every_gain:.1f} % of ngspice's. The loads change the HD3 by {min(swing_gap):+.1f} to {max(swing_gap):+.1f} dB against the pair with ideal drains,
        which the series reproduces: the drain swing modulates VDS, and the output conductance and its derivatives (gds, gds2, x11, ...) act on the third-order coefficient. Eq. (4.31) with the device's own n is {min(ekv_gap):+.1f} to {max(ekv_gap):+.1f} dB from the
        simulation with ideal drains at these points, and the curves for n = 1 and 1.5 in Figure {rep.example}-{len(rep._figures)} enclose it. The check below changes the load resistance of the point that departs most ({scan_point[0]:g} dB, {scan_point[1] * 1e3:g} mV): the series follows ngspice
        as the HD3 returns to that of ideal drain voltages.
    """)
    rep.table(["RL (Ω)", "Differential gain, ngspice", "Gain, tables", "HD3, ngspice (dB)", "HD3, tables (dB)", "ngspice minus the ideal-drain HD3 (dB)"],
              [[resistance, gain, gain_t, hd3, hd3_t, hd3 - sims[chosen, scan_point]["grounded"]["hd3"]] for resistance, gain, hd3, gain_t, hd3_t in scan], digits=4,
              caption=f"{chosen}, {scan_point[0]:g} dB and {scan_point[1] * 1e3:g} mV design: the same transistors, current and DC drain voltage with load resistors of other values "
                      f"(ideal drain voltages: {sims[chosen, scan_point]['grounded']['hd3']:.2f} dB in ngspice, {sims[chosen, scan_point]['ideal_series_hd3']:.2f} dB in the tables).")
    cm_name = "sg13_lv_nmos"
    cm_rows = []
    for point in POINTS:
        r = sims[cm_name, point]
        cm_rows.append([point[0], point[1] * 1e3, r["sim"]["m1_vds"], r["hd3"], r["book_cm"]["sim"]["m1_vds"], r["book_cm"]["hd3"], r["book_cm"]["hd3"] - r["hd3"]])
    cm_gap = max(abs(row[6]) for row in cm_rows)
    rep.table(["HD3 target (dB)", "vid,pk (mV)", "VDS, set (V)", "HD3, VDS set (dB)", "VDS at the book's 1 V (V)", "HD3, gate at 1 V (dB)", "Difference (dB)"], cm_rows, digits=4,
              caption=f"{cm_name}, the same designs with the gate common mode fixed at the book's {VCM_BOOK:g} V instead of the loop that sets VDS.")
    rep.text(f"""
        Fixing the gate common mode at the book's {VCM_BOOK:g} V instead of setting VDS changes the HD3 of the n-channel pair by at most {cm_gap:.1f} dB. The p-channel pair cannot be biased that way: {pmos_cm_text}.
    """)

    # ---- the book's formulas against ngspice: what they neglect
    book_sims = dict(zip(POINTS, run_parallel(lambda point: simulate(mos, L, books[chosen][point], f"ex4_04_book{POINTS.index(point)}"), POINTS, workers=3)))
    formula_rows = []
    for point in POINTS:
        label = f"{point[0]:g} dB, {point[1] * 1e3:g} mV"
        formula_rows += [(f"Differential gain gm RL of the book's sizing, {label}", AV, book_sims[point]["gain"]),
                         (f"HD3 of the book's sizing, eq. (4.31) with n = {n_chosen:.2f}, {label} (ppm)", float(ppm(point[0])), float(ppm(book_sims[point]["hd3"]))),
                         (f"HD3 with ideal drain voltages, eq. (4.31) at the simulated gm/ID of the sized circuit, {label} (ppm)", float(ppm(sims[chosen, point]["ekv_hd3"])), float(ppm(sims[chosen, point]["grounded"]["hd3"])))]
    rep.book_formula(formula_rows, caption=f"The book's closed forms for {chosen} against ngspice: the gain gm RL of the sizing with gm = Av/RL and the HD3 of eq. (4.31) (n from the largest gm/ID), both for the book's design simulated with its loads, "
                                           "and eq. (4.31) against the pair with ideal drain voltages at the gm/ID of the sized circuit.")
    ba_rows = []
    for point in POINTS:
        b, d, rb, rn = books[chosen][point], sizes[chosen][point], book_sims[point], sims[chosen, point]
        ba_rows.append([point[0], point[1] * 1e3, b["g"], b["I0"] * 1e3, b["W"] * 1e6, rb["gain"], rb["hd3"], d["g"], d["I0"] * 1e3, d["W"] * 1e6, rn["gain"], rn["hd3"],
                        100 * (d["I0"] / b["I0"] - 1), 100 * (d["W"] / b["W"] - 1)])
    rep.table(["HD3 target (dB)", "vid,pk (mV)", "Book's flow: gm/ID (S/A)", "I0 (mA)", "W (µm)", "gain, ngspice", "HD3, ngspice (dB)", "Loaded flow: gm/ID (S/A)", "I0 (mA)", "W (µm)", "gain, ngspice", "HD3, ngspice (dB)", "I0 change (%)", "W change (%)"], ba_rows, digits=4,
              caption=f"{chosen}: the book's flow (gm = Av/RL, eq. 4.31) and the flow with the loads, each simulated in ngspice.")
    gain_book = [book_sims[p]["gain"] for p in POINTS]
    g_book = books[chosen][first]["g"]
    gds_rl = AV / mos.lookup("GM_GDS", GM_ID=g_book, L=L, VDS=mos.vdd / 2)
    book_gain_gap = max(abs(100 * (book_sims[p]["series_gain"] / book_sims[p]["gain"] - 1)) for p in POINTS)
    reached = [p for p in POINTS if sizes[chosen][p]["reachable"]]
    margin = [p[0] - book_sims[p]["hd3"] for p in reached]  # dB by which the book's sizing is better than its target
    rep.text(f"""
        The book's two relations miss in this process. The gain gm RL ignores the output conductance, which is acceptable only if gds RL is small: here gm/gds is {mos.lookup('GM_GDS', GM_ID=g_book, L=L, VDS=mos.vdd / 2):.0f} at {g_book:.1f} S/A, so gds RL is
        {gds_rl:.2f} and the book's sizing gives a gain of {min(gain_book):.2f} to {max(gain_book):.2f} instead of {AV:g} (the tables' gm and gds reproduce that gain within {book_gain_gap:.1f} %). Eq. (4.31) is the HD3 of the pair with ideal drain
        voltages; the drains of the amplifier swing, and the simulated HD3 of the book's sizing is {min(book_sims[p]['hd3'] - p[0] for p in POINTS):+.1f} to {max(book_sims[p]['hd3'] - p[0] for p in POINTS):+.1f} dB from its target. The loaded flow sizes for what ngspice then measures: gain
        {min(sims[chosen, p]['gain'] for p in POINTS):.3f} to {max(sims[chosen, p]['gain'] for p in POINTS):.3f}, HD3 within {max(abs(miss[p]) for p in reached):.2f} dB of its target at the {len(reached)} points that can be reached. Against the book's flow the tail current
        changes by {ba_rows[0][12]:+.0f} % at {SPECS[0]:g} dB and {AMPLITUDES[0] * 1e3:g} mV, {ba_rows[1][12]:+.0f} % at {SPECS[0]:g} dB and {AMPLITUDES[1] * 1e3:g} mV and {ba_rows[2][12]:+.0f} % at {SPECS[1]:g} dB and {AMPLITUDES[0] * 1e3:g} mV, the width by {ba_rows[0][13]:+.0f}, {ba_rows[1][13]:+.0f} and {ba_rows[2][13]:+.0f} %: the gain needs more gm,
        and the book's sizing leaves the HD3 {min(margin):.1f} to {max(margin):.1f} dB better than its target at the reachable points, a margin that the loaded flow spends on weaker inversion.
    """)

    # ---- differences from the book
    rep.heading("Differences from the book")
    book_jd = BOOK[first][0] * 1e-3 / 2 / (BOOK[first][1] * 1e-6)  # A/m, numerically µA/µm
    jd = c10["ID"] / c10["W"]  # A/m
    reach_text = ("; here the same point cannot be met at all by a 1.2 V device (the section above), whereas the other points reach their targets once the sizing includes the loads." if unreachable
                  else "; here every point reaches its target once the sizing includes the loads.")
    rep.text(f"""
        The shortest channel of {chosen} is {L * 1e6:.2f} µm, not 100 nm; its largest gm/ID, {c10['G']:.1f} S/A, gives n = {n_chosen:.2f} against the book's 1.29 (29.8 S/A). With the loads included the pair meets {SPECS[0]:g} dB at 10 mV at
        gm/ID = {c10['g']:.1f} S/A (the book: {BOOK[first][4]:g} S/A) and takes {c10['I0'] * 1e3:.3f} mA against the book's {BOOK[first][0]:g} mA, in a transistor of {c10['W'] * 1e6:.0f} µm against {BOOK[first][1]:g} µm: the current density, {jd:.2f} µA/µm against
        {book_jd:.2f} µA/µm, is lower at this inversion level, which is very weak (q = {c10['q']:.2f}), so the width is large for a small change in current. The conclusions are the book's: a larger signal needs a more strongly inverted transistor and, for the gm
        that the gain fixes, more current in a narrower device. The book's SPICE misses its HD3 target by {BOOK[POINTS[3]][3] - POINTS[3][0]:.1f} dB at the point of {POINTS[3][0]:g} dB and {POINTS[3][1] * 1e3:g} mV, which it attributes to the drain swing{reach_text}
    """)

    for key, unit in (("n", ""), ("g", "S/A"), ("q", ""), ("I0", "A"), ("W", "m")):
        rep.value(f"{key}_{abs(SPECS[0]):g}dB_10mV", c10[key], unit)
        rep.value(f"{key}_{abs(SPECS[0]):g}dB_40mV", c40[key], unit)
    rep.value("device", chosen)
    for point in POINTS:
        rep.value(f"hd3_ngspice_{abs(point[0]):g}dB_{point[1] * 1e3:g}mV", sims[chosen, point]["hd3"], "dB")
    best_sim = sims[chosen, first]
    rep.summary(
        f"Differential pair for Av = {AV:g}, RL = {RL:g} Ω, HD3 = {SPECS[0]:g} dB at 10 to 40 mV",
        f"W = {c10['W'] * 1e6:.0f} µm, I0 = {c10['I0'] * 1e3:.2f} mA at 10 mV ({c40['W'] * 1e6:.0f} µm, {c40['I0'] * 1e3:.2f} mA at 40 mV), L = {L * 1e6:.2f} µm, gm/ID = {c10['g']:.1f} S/A; "
        f"HD3 = {best_sim['hd3']:.1f} dB and Av = {best_sim['gain']:.2f} in ngspice at 10 mV; {SPECS[1]:g} dB at 40 mV is out of reach for the 1.2 V devices (the design for it reaches {sims[chosen, POINTS[3]]['hd3']:.1f} dB)",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
