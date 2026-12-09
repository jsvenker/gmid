"""Example 4.7: random mismatch of a current mirror (book p. 218-227).

Book: an n-channel current mirror with W/L = 50 um / 60 nm at gm/ID = 10 S/A, with A_VT = 3.5 mV um and A_beta = 1 % um,
has the standard deviation of the current error sigma(dID/ID) = sqrt((gm/ID sigma_VT)^2 + sigma_beta^2) (eq. 4.49):
2.02 % from the threshold voltage, 0.58 % from the current factor, 2.10 % in total (the two are equal at gm/ID of about
2.5 S/A). The section around the example plots the mismatch against gm/ID for fixed area (Figure 4.32), against the
width for a fixed current (Figure 4.33) and against gm/ID for fixed currents (Figure 4.34).

The PDK's mismatch models also draw the length and width of each device (absolute spreads dl and dw). Their effect
on the current needs the slope of ID against L, which the standard tables (steps of 20 nm or more in L) do not resolve:
fine tables at L +- 2 nm around every length that is used (the shortest channel of each device, tag xg, and the lengths
of the channel-length study, tag xm) are made with the generator and kept next to the standard ones:

    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families lv --pairs tt:27 --lengths 0.126 0.128 0.130 0.132 0.134 --tag xg
    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families hv --pairs tt:27 --lengths 0.396 0.398 0.400 0.402 0.404 0.446 0.448 0.450 0.452 0.454 --tag xg
    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families lv --pairs tt:27 --lengths 0.198 0.202 0.298 0.302 0.498 0.502 0.998 1.002 1.998 2.002 --tag xm
"""


import numpy as np
from scipy import stats

from _ch4 import mirror_bias, mirror_mc, mirror_sensitivity, run_parallel, ut
from bookkit import Report, eng, figure, tech

# the fine-length tables of this example (and the 17 and 37 C ones of Example 4.8), gmid_luts_extra/ch4
EXTRA = tech.use_extra_tables("ch4")

RUNS = 4000  # Monte Carlo draws of the main runs
RUNS_SWEEP = 2000  # of the runs along gm/ID, at equal current and of the 3.3 V devices
G_BOOK = 10.0  # gm/ID of the example, S/A
AREA = 50e-6 * 0.13e-6  # the book's 50 um x 60 nm, with the 1.2 V devices' shortest channel, m^2
ID_FIX = 100e-6  # the drain current of the equal-current comparison (the book's Figure 4.33), A
G_SWEEP = (5.0, 15.0, 20.0)  # further gm/ID values of the Monte Carlo along the inversion level
SIGMA_GEOMETRY = {"lv": (4e-9, 2e-9), "hv": (3e-9, 3e-9)}  # (dw, dl) of the PDK's mismatch libraries: absolute standard deviations of W and L, m
STEP = 2e-9  # the half-step in L of the slope of ID: the PDK's dl of the 1.2 V devices
BOOK = dict(sigma1=2.02, sigma2=0.58, total=2.10, equal_g=2.5, avt=3.5, abeta=1.0)
VARIANTS = {"all": (), "vt": ("beta", "geometry"), "beta": ("vt", "geometry"), "geometry": ("vt", "beta")}
CURRENTS = (100e-6, 1e-3)  # the drain currents of the book's Figure 4.34
W_AXIS = np.logspace(np.log10(0.25e-6), np.log10(200e-6), 120)  # widths of the book's Figure 4.33
G_AXIS = np.linspace(3.5, 25, 150)
L_STUDY = (0.13e-6, 0.2e-6, 0.3e-6, 0.5e-6, 1e-6, 2e-6)  # the lengths of the channel-length study, m (on the tables' grid; the first is the example's own)
L_ONLY = (0.2e-6, 0.5e-6)  # of them, the lengths with a further run of only the spread of L and W
L_MC = 0.5e-6  # the length quoted in the ngspice check
FINE_TAGS = ("xg", "xm")  # the tags of the fine tables


def length_slope(mos, L, vgs):
    """|d ln ID / dL| (1/m) at the gate voltage vgs and VDS = vgs of the diode-connected mirror: the difference of the fine
    table (tag xg or xm) at L +- 2 nm."""
    ends = (L - STEP, L + STEP)
    for tag in FINE_TAGS:
        try:
            fine = tech.device(mos.name, mos.corner, mos.temperature, tag=tag)
        except FileNotFoundError:
            continue
        if all(np.isclose(fine.L, length, rtol=0, atol=1e-10).any() for length in ends):
            low, high = (fine.lookup("ID", L=length, VGS=vgs, VDS=vgs, VSB=0.0) for length in ends)
            return np.abs(np.log(high / low)) / (2 * STEP)
    raise ValueError(f"no fine table of {mos.name} has the lengths {ends[0] * 1e6:.3f} and {ends[1] * 1e6:.3f} um")


def geometry_sigma(mos, W, L, vgs):
    """Relative standard deviation of the current difference of two transistors that the PDK's spread of L and W causes
    (the absolute standard deviations dl and dw of its mismatch library): sqrt(2) ((|d ln ID/dL| dl)^2 + (dw/W)^2)^0.5."""
    dw, dl = SIGMA_GEOMETRY[mos.family]
    return np.sqrt(2) * np.hypot(length_slope(mos, L, vgs) * dl, dw / W)


def prediction(mos, W, L, g, vgs):
    """The book's eq. (4.49) with the PDK's coefficients, and the geometry term, at gm/ID = g and the diode-connected gate
    voltage vgs: the threshold part (gm/ID times the threshold difference), the current-factor part, the geometry part, the
    first two in quadrature (the book's formula) and all three (all relative standard deviations, ratios)."""
    s_vt = g * mos.sigma_vt(W, L)
    s_beta = mos.sigma_beta(W, L)
    s_geometry = geometry_sigma(mos, W, L, vgs)
    return dict(vt=s_vt, beta=s_beta, geometry=s_geometry, vt_beta=np.hypot(s_vt, s_beta), total=np.sqrt(s_vt**2 + s_beta**2 + s_geometry**2))


def ekv_gmid(G, i):
    """Eq. (4.51): gm/ID of the basic EKV model for the inversion coefficient i = ID L / (ISsq W); G = 1/(n UT)."""
    return G * 2 / (np.sqrt(1 + 4 * i) + 1)


def main():
    rep = Report("4.7", "Random mismatch of a current mirror", pages="218-227")
    rep.text(f"""
        Book: a current mirror of n-channel transistors with W/L = 50 µm / 60 nm, biased at gm/ID = {G_BOOK:g} S/A, with A_VT = {BOOK['avt']:g} mV·µm and A_β = {BOOK['abeta']:g} %·µm. The standard deviation of the current
        error follows from eq. (4.49), σ² = (gm/ID)² σ²(ΔVT) + σ²(Δβ/β) with the Pelgrom laws of eqs. (4.44) and (4.45): {BOOK['sigma1']:.2f} % from ΔVT, {BOOK['sigma2']:.2f} % from Δβ, {BOOK['total']:.2f} % in
        total, so that Δβ plays no role; the two would be equal at gm/ID of about {BOOK['equal_g']:g} S/A. The book then plots the mismatch against gm/ID for a fixed area (Figure 4.32), against the width
        for a fixed current (Figure 4.33) and against gm/ID for fixed currents (Figure 4.34): at a fixed area the mismatch falls with gm/ID, and for a fixed current weak inversion with a large width is the way to good matching.
    """)

    devices = {name: tech.device(name) for name in tech.STANDARD}
    lv = [name for name in devices if "_lv_" in name]
    geometry = {name: dict(L=mos.lmin, W=AREA / mos.lmin) for name, mos in devices.items()}  # the equal-area mirrors
    biases = {name: mirror_bias(mos, geometry[name]["L"], G_BOOK) for name, mos in devices.items()}  # current density (A/m), VGS (V)
    equal_current = {}  # the mirrors of equal current: width and the tables' prediction
    for name, mos in devices.items():
        jd, vgs = biases[name]
        W = ID_FIX / jd
        equal_current[name] = dict(W=W, **prediction(mos, W, geometry[name]["L"], G_BOOK, vgs))

    # ---- Monte Carlo runs
    jobs = []

    def add(kind, name, variant, g, runs):
        """A Monte Carlo job; kind: "area" (the equal-area mirror at the shortest channel), "current" (the equal-current
        mirror) or ("length", L), the equal-area mirror at the length L."""
        mos = devices[name]
        L = kind[1] if isinstance(kind, tuple) else geometry[name]["L"]
        jd, _ = mirror_bias(mos, L, g)
        W = ID_FIX / jd if kind == "current" else AREA / L
        jobs.append(dict(key=(kind, name, variant, g), name=name, variant=variant, L=L, W=W, ID=jd * W, runs=runs))

    for name in lv:
        for variant in VARIANTS:
            add("area", name, variant, G_BOOK, RUNS)
        for g in G_SWEEP:
            add("area", name, "all", g, RUNS_SWEEP)
        add("current", name, "all", G_BOOK, RUNS_SWEEP)
        for L in L_STUDY[1:]:
            add(("length", L), name, "all", G_BOOK, RUNS_SWEEP)
        for L in L_ONLY:
            add(("length", L), name, "geometry", G_BOOK, RUNS_SWEEP)
    for name in devices:
        if name not in lv:
            add("area", name, "all", G_BOOK, RUNS_SWEEP)

    def run_job(args):
        index, job = args
        mos = devices[job["name"]]
        return mirror_mc(mos, job["W"], job["L"], job["ID"], job["runs"], 100 + index, f"ex4_07_{index}_{job['name'][5:]}_{job['variant']}", off=VARIANTS[job["variant"]])

    results = dict(zip([job["key"] for job in jobs], run_parallel(run_job, list(enumerate(jobs)), workers=3)))
    dropped = np.concatenate([r["dropped"] for r in results.values()])  # draws that ngspice returned as absurd currents
    drawn = sum(r["runs"] for r in results.values())

    def mc(name, variant="all", g=G_BOOK, kind="area"):
        return results[(kind, name, variant, g)]

    # ---- predictions at the book's gm/ID, with the gm/ID and gate voltage that ngspice found
    pred = {}
    for name, mos in devices.items():
        op = mc(name)["op"]
        pred[name] = dict(g=op["m1_gm"] / op["m1_id"], **prediction(mos, geometry[name]["W"], geometry[name]["L"], op["m1_gm"] / op["m1_id"], op["m1_vgs"]))
    op_vgs = {name: mc(name)["op"]["m1_vgs"] for name in devices}
    n_name, p_name = "sg13_lv_nmos", "sg13_lv_pmos"
    sens = {name: mirror_sensitivity(devices[name], geometry[name]["W"], geometry[name]["L"], op_vgs[name], f"ex4_07_{name[5:]}_sensitivity") for name in lv}

    # ---- the channel length at equal area: the tables' prediction (slopes of the fine tables at L +- 2 nm) at the lengths of the study
    grid = np.array(L_STUDY)
    study = {}
    for name in lv:
        parts = [prediction(devices[name], AREA / L, L, G_BOOK, mirror_bias(devices[name], L, G_BOOK)[1]) for L in L_STUDY]
        study[name] = {key: np.array([part[key] for part in parts]) for key in parts[0]}
    at = lambda name, key, L: float(study[name][key][L_STUDY.index(L)])
    sd_at = lambda name, L, variant="all": mc(name, variant)["sd"] if L == L_STUDY[0] else mc(name, variant, kind=("length", L))["sd"]

    # ---- device choice
    rows = {}
    for name, mos in devices.items():
        p, e = pred[name], equal_current[name]
        rows[name] = {
            "L (µm)": geometry[name]["L"] * 1e6, "A_VT of the pair (mV µm)": np.sqrt(2) * mos.avt * 1e9,
            "Equal area: σ, tables (%)": 100 * p["total"], "Equal area: σ, ngspice (%)": 100 * mc(name)["sd"],
            f"W for {eng(ID_FIX, 'A')} (µm)": e["W"] * 1e6, "Equal current: σ, tables (%)": 100 * e["total"],
            "Equal current: σ, ngspice (%)": 100 * mc(name, kind="current")["sd"] if name in lv else float("nan"),
        }
    chosen = min(lv, key=lambda name: mc(name)["sd"])
    best_current = min(lv, key=lambda name: mc(name, kind="current")["sd"])
    for name, row in rows.items():
        sd = mc(name)["sd"]
        if name == chosen:
            row["verdict"] = "lowest mismatch of the 1.2 V devices at equal area" + (" and at equal current" if best_current == chosen else "")
        elif "_hv_" in name:
            row["verdict"] = f"needs a 3.3 V supply; {sd / mc(chosen)['sd']:.2f}x the mismatch at equal area"
        else:
            row["verdict"] = f"{sd / mc(chosen)['sd']:.2f}x the mismatch at equal area; the book's polarity"
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"Mirrors at gm/ID = {G_BOOK:g} S/A, each at its shortest channel and with VDS = VGS (diode-connected input). Equal area: W = {AREA * 1e12:.1f} µm² / L, the area of 50 µm / 0.13 µm "
                   f"({RUNS} Monte Carlo draws for the 1.2 V devices, {RUNS_SWEEP} for the others). Equal current: ID = {eng(ID_FIX, 'A')}, W = ID / JD ({RUNS_SWEEP} draws, 1.2 V devices only). The pair's Pelgrom coefficient is √2 times the PDK's per-device value; "
                   "'tables' is eq. (4.49) with it plus the PDK's spread of L and W; ngspice draws all of the PDK's mismatch models.", digits=4)
    n_row = rows[n_name]
    other = [name for name in lv if name != chosen][0]
    sd_by = {name: mc(name)["sd"] for name in lv}
    cur_by = {name: mc(name, kind="current")["sd"] for name in lv}
    more = 100 * (sd_by[other] / sd_by[chosen] - 1)
    polarity = {"n": "sinks current to ground", "p": "sources current from the supply"}
    same_order = all(sd_at(chosen, L) < sd_at(other, L) for L in L_STUDY)
    geometry_larger = min(pred[name]["geometry"] / pred[name]["vt"] for name in lv) > 1
    rep.text(f"""
        The circuit's quality is how well the output current matches the input: the smaller σ(ΔID/ID), the better, at the area or the current the design can afford. The 1.2 V devices differ in two ways. The PDK's coefficients are lower for the
        p-channel device (A_VT of the pair {rows[p_name]['A_VT of the pair (mV µm)']:.1f} against {n_row['A_VT of the pair (mV µm)']:.1f} mV·µm), which makes its ΔVT part {pred[n_name]['vt'] / pred[p_name]['vt']:.2f} times smaller
        at equal area ({100 * pred[p_name]['vt']:.2f} against {100 * pred[n_name]['vt']:.2f} %), and the spread of the drawn length, {SIGMA_GEOMETRY['lv'][1] * 1e9:g} nm for both, adds {100 * pred[p_name]['geometry']:.2f} and {100 * pred[n_name]['geometry']:.2f} %
        ({'more than the ΔVT part of either device' if geometry_larger else 'against the ΔVT parts above'}). The totals in ngspice are {100 * sd_by[p_name]:.2f} % for {p_name} and {100 * sd_by[n_name]:.2f} % for {n_name}: the mismatch of {other}
        is {more:.0f} % higher than that of {chosen} at equal area. At equal current the p-channel device is {equal_current[p_name]['W'] / equal_current[n_name]['W']:.1f} times as wide (its current density is {biases[p_name][0]:.1f} against {biases[n_name][0]:.1f} µA/µm),
        which lowers its ΔVT part to {100 * equal_current[p_name]['vt']:.2f} against {100 * equal_current[n_name]['vt']:.2f} %; ngspice gives {100 * cur_by[p_name]:.2f} and {100 * cur_by[n_name]:.2f} % in total. {chosen} is the choice for the better match in a mirror that
        {polarity[devices[chosen].polarity]}; a mirror that {polarity[devices[other].polarity]} uses {other}, at {more:.0f} % more error at equal area. {'The order of the two devices holds at every length of the study further down.' if same_order else 'The order of the two devices changes with the length, see the study further down.'}
        The 3.3 V devices have larger coefficients (A_VT of the pair {rows['sg13_hv_nmos']['A_VT of the pair (mV µm)']:.1f} and {rows['sg13_hv_pmos']['A_VT of the pair (mV µm)']:.1f} mV·µm) and need a 3.3 V supply. The RF variants are the same subcircuit with its rfmode
        switch and take the same mismatch parameters in the PDK's library; they are not considered separately.
    """)

    # ---- the book's flow, for the book's polarity and the choice
    rep.heading("Design")
    table = []
    for name in (n_name, chosen):
        p = pred[name]
        sim_all = mc(name)
        sim_vt, sim_beta, sim_geo = (mc(name, variant)["sd"] for variant in ("vt", "beta", "geometry"))
        table.append([name, p["g"], 100 * p["vt"], 100 * sim_vt, 100 * p["beta"], 100 * sim_beta, 100 * p["vt_beta"], 100 * p["geometry"], 100 * sim_geo, 100 * p["total"], 100 * sim_all["sd"]])
    rep.table(["Device", "gm/ID (S/A)", "σ1 from ΔVT, eq. (4.49) (%)", "σ1, Monte Carlo (%)", "σ2 from Δβ (%)", "σ2, Monte Carlo (%)", "Book's formula, σ1 and σ2 (%)", "σ from L and W, tables (%)", "σ from L and W, Monte Carlo (%)",
               "Total, tables (%)", "Total, Monte Carlo (%)"], table, digits=4,
              caption=f"W = {geometry[n_name]['W'] * 1e6:g} µm, L = {geometry[n_name]['L'] * 1e6:.2f} µm, the example's mirror (the book: {BOOK['sigma1']:.2f} %, {BOOK['sigma2']:.2f} %, {BOOK['total']:.2f} %). "
                      "Each Monte Carlo column switches off the other parts of the PDK's mismatch (ΔVT: delvto; Δβ: factuo, the mobility factor; L and W: the absolute spreads dl and dw).")

    # ---- figures of the book's section 4.3.2 for both 1.2 V devices
    colors = {"sg13_lv_nmos": "C0", "sg13_lv_pmos": "C1"}
    fig, axes = figure(1, 2, size=(9.2, 3.8))
    for name in lv:
        mos = devices[name]
        L = mos.lmin
        g_axis = np.linspace(5, 25, 100)
        vgs_axis = mos.lookup_vgs(GM_ID=g_axis, L=L, VDS=mos.vdd / 2)
        for W, style in ((10e-6, "-"), (100e-6, "--")):
            sigma = 100 * g_axis * mos.sigma_vt(W, L)
            axes[0].plot(g_axis, sigma, style, color=colors[name], label=f"{name[5:]}, W/L = {W * 1e6:g} µm / {L * 1e6:.2f} µm")
            axes[1].plot(vgs_axis, sigma, style, color=colors[name])
    axes[0].set_xlabel("gm/ID (S/A)")
    axes[1].set_xlabel("VGS (V), VDS = 0.6 V")
    for ax in axes:
        ax.set_ylabel("σ(ΔID/ID) from ΔVT (%)")
    axes[0].legend(fontsize=7, loc="upper left")
    rep.figure(fig, "fixed_area", "Mismatch of a current mirror of two sizes against gm/ID (left) and VGS (right), from eq. (4.50) with the PDK's A_VT of the pair (the book's Figure 4.32).")

    fig, axes = figure(2, 1, size=(6.4, 6.0), sharex=True)
    ekv = {}
    for name in lv:
        mos = devices[name]
        L = mos.lmin
        ID = CURRENTS[0]
        g_real = mos.lookup("GM_ID", ID_W=ID / W_AXIS, L=L)
        G = float(np.nanmax(mos.lookup("GM_ID", L=L)))
        # the specific current per square from the point where the basic model's inversion coefficient is 1 (q(1+q) = 1)
        q1 = (np.sqrt(5) - 1) / 2
        jd1 = float(mos.lookup("ID_W", GM_ID=G / (1 + q1), L=L))
        issq = jd1 * L  # ISsq = ID L / W at IC = 1, A
        g_ekv = ekv_gmid(G, ID * L / (issq * W_AXIS))
        n = 1 / (G * ut(mos))
        # the strong-inversion limit of eq. (4.52), eq. (4.54) with the errata's square root: W drops out
        limit = 100 * (1 / (n * ut(mos))) * np.sqrt(issq / ID) * np.sqrt(2) * mos.avt / L
        curve = 100 * g_real * mos.sigma_vt(W_AXIS, L)
        peak = int(np.nanargmax(curve))
        ekv[name] = dict(G=G, issq=issq, n=n, limit=limit, peak=float(curve[peak]), peak_width=float(W_AXIS[peak]))
        axes[0].semilogx(W_AXIS * 1e6, curve, color=colors[name], label=f"{name[5:]}, tables")
        axes[0].semilogx(W_AXIS * 1e6, 100 * g_ekv * mos.sigma_vt(W_AXIS, L), "--", color=colors[name], label=f"{name[5:]}, basic EKV model, n = {n:.2f}")
        axes[0].axhline(limit, color=colors[name], linestyle=":", linewidth=0.9, label=f"{name[5:]}, eq. (4.54) as corrected")
        axes[1].semilogx(W_AXIS * 1e6, g_real, color=colors[name])
        axes[1].semilogx(W_AXIS * 1e6, g_ekv, "--", color=colors[name])
    axes[0].set_ylabel("σ(ΔID/ID) from ΔVT (%)")
    axes[1].set_ylabel("gm/ID (S/A)")
    axes[1].set_xlabel("W (µm)")
    axes[0].legend(fontsize=7, loc="upper right")
    rep.figure(fig, "fixed_current", f"Mismatch (top) and gm/ID (bottom) against the width for ID = {eng(CURRENTS[0], 'A')} at the shortest channel of each device (the book's Figure 4.33): tables and the basic EKV model of eqs. (4.51) and (4.52), "
                                     "whose specific current is taken at an inversion coefficient of 1; dotted: the strong-inversion limit, eq. (4.54) with the square root of the errata.")

    fig, axes = figure(2, 1, size=(6.4, 6.0), sharex=True)
    for name in lv:
        mos = devices[name]
        L = mos.lmin
        for ID, style in zip(CURRENTS, ("-", "--")):
            W = ID / mos.lookup("ID_W", GM_ID=G_AXIS, L=L)
            axes[0].plot(G_AXIS, 100 * G_AXIS * mos.sigma_vt(W, L), style, color=colors[name], label=f"{name[5:]}, {eng(ID, 'A')}")
            axes[1].plot(G_AXIS, W * 1e6, style, color=colors[name])
    axes[0].set_ylabel("σ(ΔID/ID) from ΔVT (%)")
    axes[1].set_ylabel("W (µm)")
    axes[1].set_xlabel("gm/ID (S/A)")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7, loc="upper right")
    rep.figure(fig, "fixed_current_gmid", "Mismatch (top) and the width that gives the current (bottom) against gm/ID for ID = 100 µA (solid) and 1 mA (dashed), shortest channels (the book's Figure 4.34).")

    # ---- design: the channel length at equal area
    length_rows = []
    for L in L_STUDY:
        row = [L * 1e6, AREA / L * 1e6]
        for name in lv:
            row += [100 * at(name, "geometry", L), 100 * sd_at(name, L, "geometry") if L == L_STUDY[0] or L in L_ONLY else float("nan"), 100 * at(name, "total", L), 100 * sd_at(name, L)]
        length_rows.append(row)
    rep.table(["L (µm)", "W (µm)", *(f"{name[5:]}: {part}" for name in lv for part in ("L and W part, tables (%)", "L and W part, ngspice (%)", "total, tables (%)", "total, ngspice (%)"))], length_rows, digits=4,
              caption=f"The mirror at equal area ({AREA * 1e12:.1f} µm², W = area / L) and gm/ID = {G_BOOK:g} S/A along the length: the part of the mismatch that the spread of L and W causes (the ngspice runs with only that spread switched on) and the total with the "
                      f"two parts of eq. (4.49), which do not depend on L at equal area. ngspice: {RUNS} draws at the shortest channel and {RUNS_SWEEP} at the other lengths.")
    fig, ax = figure(1, 1, size=(6.8, 4.2))
    for name in lv:
        label = name[5:]
        ax.semilogx(grid * 1e6, 100 * study[name]["total"], "-", color=colors[name], label=f"{label}: all parts (tables)")
        ax.semilogx(grid * 1e6, 100 * study[name]["vt_beta"], "--", color=colors[name], label=f"{label}: ΔVT and Δβ, eq. (4.49)")
        ax.semilogx(grid * 1e6, 100 * study[name]["geometry"], ":", color=colors[name], label=f"{label}: L and W only (tables)")
        ax.plot(grid * 1e6, [100 * sd_at(name, L) for L in L_STUDY], "o", color=colors[name], markeredgecolor="k", label=f"{label}: ngspice, all mismatch")
        geometry_lengths = [L for L in L_STUDY if L == L_STUDY[0] or L in L_ONLY]
        ax.plot([L * 1e6 for L in geometry_lengths], [100 * sd_at(name, L, "geometry") for L in geometry_lengths], "s", color=colors[name], markeredgecolor="k", markersize=5, label=f"{label}: ngspice, L and W only")
    ax.set_xticks(grid * 1e6, [f"{L * 1e6:g}" for L in L_STUDY])
    ax.minorticks_off()
    ax.set_xlabel(f"L (µm), W = {AREA * 1e12:.1f} µm² / L")
    ax.set_ylabel("σ(ΔID/ID) (%)")
    ax.legend(fontsize=6, loc="upper right", ncol=2)
    rep.figure(fig, "length", f"Mismatch of the example's mirror at equal area ({AREA * 1e12:.1f} µm²) and gm/ID = {G_BOOK:g} S/A against the channel length: all parts (solid), the book's two terms (dashed), the spread of L and W alone (dotted), and ngspice (dots: all mismatch, squares: only the spread of L and W).")
    ratio = np.array([sd_at(n_name, L) / sd_at(p_name, L) for L in L_STUDY])
    low = {name: int(np.argmin(study[name]["geometry"])) for name in lv}
    again = [name for name in lv if low[name] < len(L_STUDY) - 1]
    agreement = max(abs(100 * (sd_at(name, L) / at(name, "total", L) - 1)) for name in lv for L in L_STUDY)
    better = "the p-channel device matches better at every length of the study" if np.all(ratio > 1) else "the order of the two devices changes with the length"
    trend = ", and more clearly the longer the channel" if np.all(np.diff(ratio) > 0) else ""
    rep.text(f"""
        The two terms of eq. (4.49) depend on the area and gm/ID only, so at equal area they stay at {100 * study[n_name]['vt_beta'][0]:.2f} % ({n_name}) and {100 * study[p_name]['vt_beta'][0]:.2f} % ({p_name}) at every length. The spread of L and W does
        not: the part it causes falls from {100 * at(n_name, 'geometry', L_STUDY[0]):.2f} % and {100 * at(p_name, 'geometry', L_STUDY[0]):.2f} % at {L_STUDY[0] * 1e6:.2f} µm to {100 * at(n_name, 'geometry', L_MC):.2f} % and {100 * at(p_name, 'geometry', L_MC):.2f} % at {L_MC * 1e6:g} µm in the tables
        (ngspice with only that spread switched on: {100 * sd_at(n_name, L_STUDY[0], 'geometry'):.2f} and {100 * sd_at(p_name, L_STUDY[0], 'geometry'):.2f} % at {L_STUDY[0] * 1e6:.2f} µm, {100 * sd_at(n_name, L_MC, 'geometry'):.2f} and {100 * sd_at(p_name, L_MC, 'geometry'):.2f} % at {L_MC * 1e6:g} µm). Its smallest value
        in the table is {100 * study[n_name]['geometry'][low[n_name]]:.2f} % for {n_name} (at {L_STUDY[low[n_name]] * 1e6:g} µm) and {100 * study[p_name]['geometry'][low[p_name]]:.2f} % for {p_name} (at {L_STUDY[low[p_name]] * 1e6:g} µm){'; beyond its minimum it grows again for ' + ' and '.join(again) + ', because the width, area / L, shrinks and the dw term grows' if again else ''}.
        In total ngspice gives {100 * sd_at(n_name, L_STUDY[0]):.2f} and {100 * sd_at(p_name, L_STUDY[0]):.2f} % at {L_STUDY[0] * 1e6:.2f} µm, {100 * sd_at(n_name, L_MC):.2f} and {100 * sd_at(p_name, L_MC):.2f} % at {L_MC * 1e6:g} µm and {100 * sd_at(n_name, L_STUDY[-1]):.2f} and {100 * sd_at(p_name, L_STUDY[-1]):.2f} % at {L_STUDY[-1] * 1e6:g} µm,
        within {agreement:.1f} % of the tables at every length. The mismatch of the n-channel device over that of the p-channel one is {ratio[0]:.2f} at {L_STUDY[0] * 1e6:.2f} µm, {ratio[L_STUDY.index(L_MC)]:.2f} at {L_MC * 1e6:g} µm and {ratio[-1]:.2f} at {L_STUDY[-1] * 1e6:g} µm: {better}{trend}.
        A mirror that has to match takes a longer channel than the minimum at the same area; the price is the speed of the mirror, which this example does not specify (Example 4.3 gives fT against the length).
    """)

    # ---- ngspice check
    rep.heading("ngspice check")
    cmp_rows = []
    by_g = {name: {} for name in lv}  # the tables' prediction at the gm/ID that ngspice found, along G_SWEEP
    for name in (n_name, chosen) if chosen != n_name else (n_name,):
        p, e = pred[name], equal_current[name]
        sim = {variant: mc(name, variant)["sd"] for variant in VARIANTS}
        label = name[5:]
        cmp_rows += [
            (f"{label}: gm/ID of the mirror (S/A)", G_BOOK, p["g"]),
            (f"{label}: σ from ΔVT only (%)", 100 * p["vt"], 100 * sim["vt"]),
            (f"{label}: gm/ID against -d ln ID / d(ΔVT), by altering delvto (S/A)", p["g"], sens[name]["vt"]),
            (f"{label}: σ from Δβ only (%)", 100 * p["beta"], 100 * sim["beta"]),
            (f"{label}: d ln ID / d ln(factuo) by altering factuo, which eq. (4.45) takes as 1", 1.0, sens[name]["beta"]),
            (f"{label}: σ from Δβ only, times that sensitivity (%)", 100 * p["beta"] * sens[name]["beta"], 100 * sim["beta"]),
            (f"{label}: σ from L and W only (%)", 100 * p["geometry"], 100 * sim["geometry"]),
            (f"{label}: σ, all PDK mismatch (%)", 100 * p["total"], 100 * sim["all"]),
            (f"{label}: σ, all PDK mismatch, ID = {eng(ID_FIX, 'A')}, W = {e['W'] * 1e6:.1f} µm (%)", 100 * e["total"], 100 * mc(name, kind="current")["sd"]),
            (f"{label}: σ from L and W only, L = {L_MC * 1e6:g} µm, W = {AREA / L_MC * 1e6:g} µm (%)", 100 * at(name, "geometry", L_MC), 100 * sd_at(name, L_MC, "geometry")),
            (f"{label}: σ, all PDK mismatch, L = {L_MC * 1e6:g} µm, W = {AREA / L_MC * 1e6:g} µm (%)", 100 * at(name, "total", L_MC), 100 * sd_at(name, L_MC)),
        ]
    for g in G_SWEEP:
        for name in lv:
            op = mc(name, g=g)["op"]
            W, L = geometry[name]["W"], geometry[name]["L"]
            by_g[name][g] = prediction(devices[name], W, L, op["m1_gm"] / op["m1_id"], op["m1_vgs"])
            cmp_rows.append((f"{name[5:]}: σ, all PDK mismatch, gm/ID = {g:g} S/A (%)", 100 * by_g[name][g]["total"], 100 * mc(name, g=g)["sd"]))
    rep.compare(cmp_rows, caption=f"Monte Carlo against eq. (4.49) with the PDK's coefficients plus the spread of L and W (slope of ID against L from the fine tables): {RUNS} draws in the rows from 'σ from ΔVT only' to 'σ, all PDK mismatch' "
                                  f"(statistical uncertainty of a standard deviation {100 / np.sqrt(2 * (RUNS - 1)):.1f} % of itself), {RUNS_SWEEP} in the rows that state a current, a length or a gm/ID ({100 / np.sqrt(2 * (RUNS_SWEEP - 1)):.1f} %). "
                                  "The two sensitivity rows are single operating points with one instance parameter of the PSP device altered by ±1 % (factuo) or ±1 mV (delvto). The first row of each device is the gm/ID of the simulated mirror (VDS = VGS).", digits=4)
    fig, axes = figure(1, 2, size=(9.2, 3.8), sharey=True)
    for ax, name in zip(axes, (n_name, chosen) if chosen != n_name else (n_name,)):
        mos = devices[name]
        L, W = geometry[name]["L"], geometry[name]["W"]
        g_axis = np.linspace(3.5, 22, 60)
        _, vgs_axis = mirror_bias(mos, L, g_axis)
        p = prediction(mos, W, L, g_axis, vgs_axis)
        ax.plot(g_axis, 100 * p["vt"], ":", color="gray", label="ΔVT only, eq. (4.50)")
        ax.plot(g_axis, 100 * p["vt_beta"], "--", color="gray", label="ΔVT and Δβ, eq. (4.49)")
        ax.plot(g_axis, 100 * p["total"], "-", color="C2", label="and the spread of L and W (tables)")
        gs = [G_BOOK, *G_SWEEP]
        ax.plot([mc(name, g=g)["op"]["m1_gm"] / mc(name, g=g)["op"]["m1_id"] for g in gs], [100 * mc(name, g=g)["sd"] for g in gs], "o", color="C3", label="Monte Carlo, all mismatch")
        ax.set_xlabel("gm/ID (S/A)")
        ax.set_title(f"{name}, W/L = {W * 1e6:g} µm / {L * 1e6:.2f} µm", fontsize=9)
    axes[0].set_ylabel("σ(ΔID/ID) (%)")
    axes[0].legend(fontsize=7, loc="upper left")
    rep.figure(fig, "mc_gmid", "Mismatch of the example's mirror against gm/ID in ngspice (dots) and from the tables with the PDK's coefficients: the book's ΔVT term, with Δβ, and with the spread of L and W.")
    fig_mc = len(rep._figures)

    fig, axes = figure(1, 2, size=(9.2, 3.6), sharey=True)
    shape = {}
    for ax, name in zip(axes, (n_name, chosen) if chosen != n_name else (n_name,)):
        err = 100 * mc(name)["err"]
        ax.hist(err, bins=50, density=True, color="C0", alpha=0.6, label=f"Monte Carlo, {len(err)} draws")
        x = np.linspace(err.min(), err.max(), 300)
        for sigma, style, label in ((100 * pred[name]["total"], "-", "tables, σ = {:.2f} %"), (100 * pred[name]["vt_beta"], "--", "book's formula, σ = {:.2f} %")):
            ax.plot(x, np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), style, color="C3", label=label.format(sigma))
        shape[name] = dict(skew=float(stats.skew(err)), kurt=float(stats.kurtosis(err)), mean=float(np.mean(err)), n=len(err))
        ax.set_xlabel("ID2/ID1 - 1 (%)")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("Probability density (1/%)")
    rep.figure(fig, "histogram", f"Distribution of the current error of the example's mirror in ngspice ({RUNS} draws of the PDK's mismatch) with the normal distributions of the tables' prediction and of the book's formula.")
    fig_hist = len(rep._figures)
    p_c, p_n = pred[chosen], pred[n_name]
    s_c, s_n = mc(chosen), mc(n_name)
    rss = {name: np.sqrt(sum(mc(name, v)["sd"] ** 2 for v in ("vt", "beta", "geometry"))) / mc(name)["sd"] - 1 for name in (n_name, chosen)}
    sh = shape[n_name]
    unc = 100 / np.sqrt(2 * (RUNS - 1))
    dev = lambda simulated, table: 100 * (simulated / table - 1)
    gm_grid = sorted([G_BOOK, *G_SWEEP])
    table_at = lambda name, g: pred[name] if g == G_BOOK else by_g[name][g]
    sim_at = lambda name, g: mc(name, g=g)["sd"]
    worst = max(abs(dev(sim_at(name, g), table_at(name, g)["total"])) for name in lv for g in gm_grid)
    excess = [dev(sim_at(name, g), table_at(name, g)["vt_beta"]) for name in lv for g in gm_grid]
    geo_n = [100 * table_at(n_name, g)["geometry"] for g in gm_grid]
    geo_p = [100 * table_at(p_name, g)["geometry"] for g in gm_grid]
    rep.text(f"""
        The ΔVT part follows the book: it is {dev(mc(n_name, 'vt')['sd'], p_n['vt']):+.1f} % from eq. (4.49) for {n_name} and {dev(mc(chosen, 'vt')['sd'], p_c['vt']):+.1f} % for {chosen} (the statistical uncertainty of the draws is {unc:.1f} %), and
        the current responds to the threshold shift as gm/ID ({dev(sens[n_name]['vt'], p_n['g']):+.1f} % and {dev(sens[chosen]['vt'], p_c['g']):+.1f} % in the altered-parameter runs). The Δβ part is {dev(mc(n_name, 'beta')['sd'], p_n['beta']):+.1f} % and
        {dev(mc(chosen, 'beta')['sd'], p_c['beta']):+.1f} % from the formula, because the simulated current follows the mobility factor with a sensitivity of {sens[n_name]['beta']:.3f} and {sens[chosen]['beta']:.3f}, not 1 as eq. (4.45) takes it; with that factor the formula is
        {dev(mc(n_name, 'beta')['sd'], p_n['beta'] * sens[n_name]['beta']):+.1f} % and {dev(mc(chosen, 'beta')['sd'], p_c['beta'] * sens[chosen]['beta']):+.1f} % from the draws. The Δβ part is {100 * p_n['beta'] / p_n['vt']:.0f} % of the ΔVT part, negligible as in the book.
        What the book's two terms miss is the PDK's spread of the drawn length and width, absolute rather than relative to the area: {SIGMA_GEOMETRY['lv'][1] * 1e9:g} nm in L is {100 * SIGMA_GEOMETRY['lv'][1] / geometry[n_name]['L']:.1f} % of the shortest channel, and at this bias
        the current of {n_name} changes by {100 * length_slope(devices[n_name], geometry[n_name]['L'], op_vgs[n_name]) * 1e-9:.2f} % and that of {chosen} by {100 * length_slope(devices[chosen], geometry[chosen]['L'], op_vgs[chosen]) * 1e-9:.2f} % per nanometre of L (the fine tables;
        one nanometre is {100 * 1e-9 / geometry[n_name]['L']:.1f} % of {geometry[n_name]['L'] * 1e6:.2f} µm). The simulation gives {100 * mc(n_name, 'geometry')['sd']:.2f} % from the spread of L and W for {n_name} (the tables: {100 * p_n['geometry']:.2f} %) and
        {100 * mc(chosen, 'geometry')['sd']:.2f} % for {chosen} ({100 * p_c['geometry']:.2f} %), against the ΔVT parts of {100 * p_n['vt']:.2f} and {100 * p_c['vt']:.2f} %. The total is {100 * s_n['sd']:.2f} % and {100 * s_c['sd']:.2f} %, {100 * (s_n['sd'] / p_n['vt_beta'] - 1):.0f} % and
        {100 * (s_c['sd'] / p_c['vt_beta'] - 1):.0f} % above what the book's formula gives, and {100 * (s_n['sd'] / p_n['total'] - 1):+.1f} % and {100 * (s_c['sd'] / p_c['total'] - 1):+.1f} % from the tables' prediction with the geometry term. The three parts add in quadrature
        (the root of the sum of the squares of the separate runs is {100 * rss[n_name]:+.1f} % and {100 * rss[chosen]:+.1f} % from the combined run). The error is normally distributed (Figure {rep.example}-{fig_hist}): for {n_name} the skewness is
        {sh['skew']:+.2f} and the excess kurtosis {sh['kurt']:+.2f}, against uncertainties of {np.sqrt(6 / sh['n']):.2f} and {np.sqrt(24 / sh['n']):.2f}. The prediction along gm/ID in Figure {rep.example}-{fig_mc} follows the simulation within {worst:.1f} % at
        {', '.join(f'{g:g}' for g in gm_grid)} S/A. The simulation is {1 + min(excess) / 100:.2f} to {1 + max(excess) / 100:.1f} times the book's formula at these inversion levels; the geometry part of {n_name}
        {'grows' if np.all(np.diff(geo_n) > 0) else 'varies'} with gm/ID, from {geo_n[0]:.2f} % at {gm_grid[0]:g} S/A to {geo_n[-1]:.2f} % at {gm_grid[-1]:g} S/A, whereas that of {p_name} lies between {min(geo_p):.2f} and {max(geo_p):.2f} %.
        {f'{len(dropped)} of the {drawn} draws of all runs returned a current error of {np.max(np.abs(dropped)):.2g} (100 % or more), a failed solution of the operating point and no mismatch effect; they are left out of the statistics.' if len(dropped) else ''}
    """)
    limits = {name: ekv[name]["limit"] for name in lv}
    rep.text(f"""
        The fixed-current plot (Figure {rep.example}-2) follows the book: the mismatch falls with the width in weak inversion, and the basic model flattens towards narrower devices at the plateau of eq. (4.54) with the square root of the errata, √(ISsq/ID):
        {limits['sg13_lv_nmos']:.1f} % for {'sg13_lv_nmos'} and {limits['sg13_lv_pmos']:.1f} % for {'sg13_lv_pmos'} at {eng(CURRENTS[0], 'A')}, independent of the width. The tables pass a maximum of {ekv['sg13_lv_nmos']['peak']:.1f} % at W = {ekv['sg13_lv_nmos']['peak_width'] * 1e6:.1f} µm
        for {'sg13_lv_nmos'} and {ekv['sg13_lv_pmos']['peak']:.1f} % at {ekv['sg13_lv_pmos']['peak_width'] * 1e6:.1f} µm for {'sg13_lv_pmos'}, and bend below the plateau for narrower devices (mobility degradation, as the book notes).
    """)

    rep.heading("Differences from the book")
    g_equal = {name: devices[name].abeta / devices[name].avt for name in lv}
    rep.text(f"""
        The PDK's coefficients are not the book's: for the pair, A_VT = {rows['sg13_lv_pmos']['A_VT of the pair (mV µm)']:.1f} mV·µm (p-channel, 1.2 V) and {n_row['A_VT of the pair (mV µm)']:.1f} mV·µm (n-channel), against 3.5 mV·µm, and
        A_β = {np.sqrt(2) * devices['sg13_lv_pmos'].abeta * 1e8:.2f} and {np.sqrt(2) * devices[n_name].abeta * 1e8:.2f} %·µm against 1 %·µm. With the book's 60 nm replaced by the 1.2 V devices' shortest channel, {geometry[n_name]['L'] * 1e6:.2f} µm, the ΔVT part is {100 * p_n['vt']:.2f} % for the n-channel mirror
        (the book: {BOOK['sigma1']:.2f} %) and the Δβ part {100 * p_n['beta']:.2f} % (the book: {BOOK['sigma2']:.2f} %); the two parts are equal at gm/ID = A_β/A_VT = {g_equal[n_name]:.2f} S/A for {n_name} and {g_equal[chosen]:.2f} S/A for {chosen}
        (the book: {BOOK['equal_g']:g}). The PDK's mismatch library applies the 1/√(WL) law of eqs. (4.44) and (4.45) at every length (delvto and factuo scale with 1/√(m w l)), so the book's guideline of using the shortest length in these equations (eq. 4.46)
        has no counterpart here. The PDK draws L and W with absolute standard deviations, which the book's model does not have, and which make the example's mirror {100 * (s_n['sd'] / p_n['vt_beta'] - 1):.0f} % worse than its formula says: the area needed for a given error does not fall as 1/√(WL) all
        the way down to the shortest length. Eqs. (4.54) and (4.55) print √(ID/ISsq); the errata correct them to √(ISsq/ID), which is what the plateau above uses. The conclusion about the inversion level is the book's: at a fixed area the mismatch falls with gm/ID, and at a fixed
        current the width that weak inversion needs buys it back.
    """)

    for key in ("vt", "beta", "geometry", "total"):
        rep.value(f"sigma_{key}_tables_{chosen[5:]}", 100 * p_c[key], "%")
        rep.value(f"sigma_{key}_tables_{n_name[5:]}", 100 * p_n[key], "%")
    rep.value(f"sigma_mc_{chosen[5:]}", 100 * s_c["sd"], "%")
    rep.value(f"sigma_mc_{n_name[5:]}", 100 * s_n["sd"], "%")
    for name in lv:
        rep.value(f"beta_sensitivity_{name[5:]}", sens[name]["beta"])
        rep.value(f"sigma_mc_L{L_MC * 1e6:g}um_{name[5:]}", 100 * sd_at(name, L_MC), "%")
    rep.value("device", chosen)
    rep.summary(
        f"Current-mirror mismatch, W/L = 50 µm / 0.13 µm, gm/ID = {G_BOOK:g} S/A",
        f"σ(ΔID/ID) in ngspice {100 * s_c['sd']:.2f} % ({chosen}) and {100 * s_n['sd']:.2f} % ({n_name}); ΔVT {100 * p_c['vt']:.2f} / {100 * p_n['vt']:.2f} %, Δβ {100 * p_c['beta']:.2f} / {100 * p_n['beta']:.2f} %, "
        f"L and W spread {100 * p_c['geometry']:.2f} / {100 * p_n['geometry']:.2f} %; at L = {L_MC * 1e6:g} µm and the same area {100 * sd_at(chosen, L_MC):.2f} / {100 * sd_at(n_name, L_MC):.2f} %",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
