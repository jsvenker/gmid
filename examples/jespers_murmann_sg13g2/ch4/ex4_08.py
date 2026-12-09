"""Example 4.8: offset drift of a differential pair with temperature (book p. 228-231).

Book: the input-referred offset of a differential pair from a mismatch of the current factors, d(beta)/beta, is
VOS = (dbeta/beta) ID/gm1 (eq. 4.58); the threshold mismatch does not drift, so the drift is dVOS/dT = (dbeta/beta) d(ID/gm1)/dT
at constant current (eq. 4.59), whose coefficient Figure 4.37 plots for an n-channel device (L = 100 nm). In weak inversion it
is (dbeta/beta) n k/q = VOS/T (eqs. 4.60, 4.61), in strong inversion (a/b) VOS/T (eq. 4.62; mobility ~ T^-a, a = 2..3, gm ~ mobility^(1/b),
b = 1..2). Example 4.8: dbeta/beta = 1 % at 300 K; weak inversion with n = 1.3 gives VOS = 338 uV and 1.1 uV/K, gm/ID = 5 S/A with
a/b = 3 gives 2 mV and 20 uV/K.

The temperature coefficient needs the same device at neighbouring temperatures: the tables at 17 and 37 C (and, for the lengths
0.2 and 0.5 um and the 0.4 um channel of the 3.3 V p-channel device, further ones) are made with the generator and kept next to the
standard tables:

    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families lv hv --pairs tt:17 tt:37
    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families lv --pairs tt:17 tt:37 --lengths 0.2 0.5 --tag xl
    python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts_extra/ch4 --families hv --pairs tt:17 tt:37 --lengths 0.4 0.45 0.5 1.0 --tag xh
"""


import numpy as np

from _ch4 import run_parallel, ut
from bookkit import Report, figure, spice, tech

EXTRA = tech.use_extra_tables("ch4")  # the tables at 17 and 37 C of this example, gmid_luts_extra/ch4

KB, Q = tech.kB, tech.q
T0 = 300.15  # K, 27 C: the centre of the 17 and 37 C tables (the book's 300 K)
DT = 20.0  # K between the two tables
DBETA = 0.01  # the example's current-factor mismatch of the pair
G_STRONG = 5.0  # S/A, the example's strong-inversion point
AREA = 50e-6 * 0.13e-6  # m^2, the gate area of the mirror of Example 4.7, for the comparison at equal area
BOOK = dict(n=1.3, vos_wi=338e-6, drift_wi=1.1e-6, vos_si=2e-3, drift_si=20e-6, a_over_b=3.0, a=(2.0, 3.0))
FIG437_AT_5 = 0.3e-3  # V/K: where the curve of the book's Figure 4.37 meets the top edge of its plot, at 5 S/A (read off the figure)
G_SIM = (5.0, 8.0, 12.0, 18.0, 24.0)  # gm/ID of the ngspice check points
WIDTH = 40e-6  # the tables' reference width, the width of the simulated transistors
VGS_SWEEP = np.arange(0.05, 1.0 + 1e-9, 0.001)  # gate-source voltages of the ngspice sweeps
FIGURE_DEVICES = "sg13_lv_nmos", "sg13_lv_pmos"


def table_at(name, temperature, length):
    """The table of the device `name` at 17, 27 or 37 C that holds `length`: the standard table at 27 C; at the other two
    temperatures the first of the table sets (no tag, tag xl for the 1.2 V devices, tag xh for the 3.3 V ones) that has it."""
    if temperature == 27:
        return tech.device(name, "tt", 27)
    for tag in ("", "xl", "xh"):
        try:
            mos = tech.device(name, "tt", temperature, tag=tag)
        except FileNotFoundError:
            continue  # this set of tables is not made for this family
        if np.min(np.abs(np.log(mos.L / length))) < 1e-6:
            return mos
    raise ValueError(f"there is no table of {name} at {temperature} C with L = {length}")


def current_density(mos, L, g):
    """The drain current density (A/m) of the device at gm/ID = g, VDS = half its supply, VSB = 0."""
    return np.asarray(mos.lookup("ID_W", GM_ID=g, L=L, VDS=mos.vdd / 2, VSB=0.0), dtype=float)


def inverse_gm(mos, L, jd):
    """ID/gm (V) at the current density jd (A/m): the reciprocal of the table's gm/ID by ID/W, VDS = half the supply, VSB = 0."""
    return 1.0 / np.asarray(mos.lookup("GM_ID", ID_W=jd, L=L, VDS=mos.vdd / 2, VSB=0.0), dtype=float)


def drift(name, L, g):
    """d(ID/gm)/dT (V/K) at constant current, for the current density that gives gm/ID = g at 27 C: the difference between the
    17 and 37 C tables over 20 K (g may be an array)."""
    g = np.asarray(g, dtype=float)
    jd = current_density(table_at(name, 27, L), L, g)
    return (inverse_gm(table_at(name, 37, L), L, jd) - inverse_gm(table_at(name, 17, L), L, jd)) / DT


def gmax(mos, L):
    """The largest gm/ID of the device at VDS = half the supply (the weak-inversion plateau), S/A."""
    return float(np.nanmax(mos.lookup("GM_ID", L=L, VSB=0.0)))


def wi_drift(name, L):
    """The weak-inversion limit of the drift, d(n UT)/dT = d(1/max(gm/ID))/dT (V/K), from the 17 and 37 C tables."""
    return (1.0 / gmax(table_at(name, 37, L), L) - 1.0 / gmax(table_at(name, 17, L), L)) / DT


def slope_factor(name, L, temperature):
    """n = 1/(UT max(gm/ID)) of the table at 17, 27 or 37 C."""
    mos = table_at(name, temperature, L)
    return 1.0 / (KB * (temperature + 273.15) / Q * gmax(mos, L))


def sweep_deck(mos, L, vgs, temperature):
    """One transistor, the source and bulk on the rail of its polarity, the drain at half the supply from there, the gate
    swept over the magnitudes `vgs`; after each step the drain current and transconductance are printed (`echo SWP ...`)."""
    n_channel = mos.polarity == "n"
    rail = "0" if n_channel else "vdd"
    gate = vgs if n_channel else mos.vdd - vgs
    values = " ".join(f"{v:.6f}" for v in gate)
    p = "@" + mos.probe("M1")
    return [
        f"* gate sweep at {temperature} C: {mos.name}, W = {WIDTH * 1e6:g} um, L = {L * 1e6:.3f} um",
        f".lib {mos.library} mos_{mos.corner}", f".options TEMP = {temperature} TNOM = {temperature}",
        mos.instance("M1", "d", "g", rail, rail, W=WIDTH, L=L),
        f"VDD vdd 0 {mos.vdd}", f"VD d 0 {mos.vdd / 2}", "VG g 0 0",
        ".control", f"foreach gate {values}", "  alter VG = $gate", "  op",
        f"  let jd = abs({p}[ids])", f"  let gm = abs({p}[gm])", "  echo SWP $&jd $&gm", "end", ".endc", ".end",
    ]


def run_sweep(args):
    """ngspice sweep of one device at one temperature: arrays of ID and gm over VGS_SWEEP."""
    name, temperature = args
    mos = tech.device(name)
    sim = spice.run(f"ex4_08_{name[5:]}_{temperature}", sweep_deck(mos, mos.lmin, VGS_SWEEP, temperature))
    lines = [line for line in sim.log.splitlines() if line.startswith("SWP ")]
    if len(lines) != len(VGS_SWEEP):
        raise ValueError(f"the sweep of {name} at {temperature} C printed {len(lines)} points, not {len(VGS_SWEEP)}")
    values = np.array([[float(x) for x in line.split()[1:3]] for line in lines])
    return np.maximum(values[:, 0], 1e-30), np.maximum(values[:, 1], 1e-30)


def at_current(curves, current):
    """(VGS, gm) of a swept transistor at the drain current `current`, by linear interpolation of ln ID and ln gm over VGS."""
    idd, gm = curves
    x = np.log(current)
    return float(np.interp(x, np.log(idd), VGS_SWEEP)), float(np.exp(np.interp(x, np.log(idd), np.log(gm))))


def main():
    rep = Report("4.8", "Offset drift of a differential pair with temperature", pages="228-231")
    rep.text(f"""
        Book: a differential pair whose current factors differ by Δβ_tot/β_tot has the input-referred offset VOS = (Δβ/β) ID/gm1 (eq. 4.58). The threshold mismatch does not change with temperature,
        so the drift of the offset is dVOS/dT = (Δβ/β) d(ID/gm1)/dT at constant current (eq. 4.59), the coefficient plotted in Figure 4.37 for an n-channel device of 100 nm. In weak inversion ID/gm = n UT,
        and the drift is n k/q times the mismatch, which is VOS/T (eqs. 4.60 and 4.61). In strong inversion the book takes gm to follow the mobility, mobility ∝ T^(-a) with a = 2 to 3 (as corrected by the errata), gm ∝ mobility^(1/b)
        with b between 1 and 2, and obtains (a/b) VOS/T (eq. 4.62). Example 4.8 takes Δβ/β = {DBETA * 100:g} % at 300 K: weak inversion with n = {BOOK['n']:g} gives VOS = {BOOK['vos_wi'] * 1e6:.0f} µV and {BOOK['drift_wi'] * 1e6:.1f} µV/K,
        and gm/ID = {G_STRONG:g} S/A with a/b = {BOOK['a_over_b']:g} gives {BOOK['vos_si'] * 1e3:g} mV and {BOOK['drift_si'] * 1e6:.0f} µV/K.
    """)

    devices = {name: tech.device(name) for name in tech.STANDARD}
    lv = [name for name in devices if "_lv_" in name]
    info = {}
    for name, mos in devices.items():
        L = mos.lmin
        G = gmax(mos, L)
        W = AREA / L
        d5 = float(drift(name, L, G_STRONG))
        wi = wi_drift(name, L)
        n_T = {t: slope_factor(name, L, t) for t in (17, 27, 37)}
        info[name] = dict(L=L, G=G, n=1.0 / (ut(mos) * G), wi=wi, nkq=1.0 / (ut(mos) * G) * KB / Q, d5=d5, ab5=d5 * T0 * G_STRONG, W=W,
                          sigma_beta=mos.sigma_beta(W, L), n_T=n_T)
        info[name]["area_wi"] = info[name]["sigma_beta"] * wi
        info[name]["area_5"] = info[name]["sigma_beta"] * d5

    # ---- curves along gm/ID (the book's Figure 4.37)
    curves = {}
    for name, mos in devices.items():
        g = np.linspace(G_STRONG, 0.97 * info[name]["G"], 90)
        curves[name] = dict(g=g, drift=drift(name, mos.lmin, g))

    # ---- ngspice: gate sweeps of the 1.2 V devices at 17, 27 and 37 C
    jobs = [(name, t) for name in lv for t in (17, 27, 37)]
    sweeps = dict(zip(jobs, run_parallel(run_sweep, jobs, workers=3)))
    sim = {}
    for name in lv:
        mos = devices[name]
        L = mos.lmin
        points = []
        for g in G_SIM:
            current = float(current_density(mos, L, g)) * WIDTH
            row = {t: at_current(sweeps[(name, t)], current) for t in (17, 27, 37)}
            inv = {t: 1.0 / (row[t][1] / current) for t in row}  # ID/gm
            points.append(dict(g=g, current=current, g_sim=row[27][1] / current,
                               drift=(inv[37] - inv[17]) / DT, vgs=row[27][0]))
        gm_ratio = {t: sweeps[(name, t)][1] / sweeps[(name, t)][0] for t in (17, 27, 37)}
        g_peak = {t: float(np.max(gm_ratio[t])) for t in gm_ratio}
        edge = {t: float(VGS_SWEEP[int(np.argmax(gm_ratio[t]))]) for t in gm_ratio}
        sim[name] = dict(points=points, wi=(1.0 / g_peak[37] - 1.0 / g_peak[17]) / DT, g_peak=g_peak, peak_vgs=edge)

    # ---- device choice
    chosen = min(lv, key=lambda name: info[name]["area_wi"])
    best_si = min(lv, key=lambda name: info[name]["area_5"])
    c = info[chosen]
    rows = {}
    for name, i in info.items():
        rows[name] = {
            "L (µm)": i["L"] * 1e6, "n": i["n"], "Weak inversion: d(n UT)/dT (µV/K)": i["wi"] * 1e6, "n k/q (µV/K)": i["nkq"] * 1e6,
            f"{G_STRONG:g} S/A: d(ID/gm)/dT (µV/K)": i["d5"] * 1e6, f"a/b at {G_STRONG:g} S/A": i["ab5"],
            "Δβ/β of the pair at the example's area (%)": 100 * i["sigma_beta"],
            "Drift from Δβ, weak inversion (µV/K)": i["area_wi"] * 1e6, f"Drift from Δβ, {G_STRONG:g} S/A (µV/K)": i["area_5"] * 1e6,
        }
    for name, row in rows.items():
        i = info[name]
        if name == chosen:
            row["verdict"] = "lowest drift at equal area in weak inversion" + (f" and at {G_STRONG:g} S/A" if best_si == chosen else "") + ", of the 1.2 V devices"
        elif "_hv_" in name:
            row["verdict"] = f"needs a 3.3 V supply; {i['area_wi'] / c['area_wi']:.2f}x the weak-inversion drift at equal area"
        else:
            row["verdict"] = (f"{i['area_wi'] / c['area_wi']:.2f}x the drift at equal area; for the same Δβ/β {i['wi'] / c['wi']:.2f}x as much in weak inversion, "
                              f"but Δβ/β is {i['sigma_beta'] / c['sigma_beta']:.2f}x larger")
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"The temperature coefficient of ID/gm at constant current from the 17 and 37 C tables of each device at its shortest channel, VDS = half the supply; weak inversion is the limit d(n UT)/dT with n from the largest "
                   f"gm/ID of each table, to be compared with the book's n k/q. The PDK's current-factor mismatch (A_β of the pair = √2 × the PDK's value per device) of a pair of the area of Example 4.7 ({AREA * 1e12:.1f} µm²) "
                   f"gives the drift of the offset in the last two columns (Δβ/β × the coefficient).", digits=4)
    other = [name for name in lv if name != chosen][0]
    o = info[other]
    # where the other 1.2 V pair drifts less than the chosen one, along gm/ID
    common = np.linspace(G_STRONG, 0.97 * min(c["G"], o["G"]), 400)
    d_chosen = c["sigma_beta"] * drift(chosen, c["L"], common)
    d_other = o["sigma_beta"] * drift(other, o["L"], common)
    other_wins = common[d_other < d_chosen]
    best_other = float(np.max(1 - d_other / d_chosen))
    lowest_wi = min(lv, key=lambda name: info[name]["wi"])
    lowest_5 = min(lv, key=lambda name: info[name]["d5"])
    rep.text(f"""
        For the same Δβ/β the drift is the coefficient d(ID/gm)/dT alone, and the 1.2 V devices split: {lowest_wi} is lower in weak inversion ({info[lowest_wi]['wi'] * 1e6:.0f} against
        {info[[n for n in lv if n != lowest_wi][0]]['wi'] * 1e6:.0f} µV/K; its slope factor is the smaller, {info[lowest_wi]['n']:.3f} against {info[[n for n in lv if n != lowest_wi][0]]['n']:.3f}) and {lowest_5} at {G_STRONG:g} S/A
        ({info[lowest_5]['d5'] * 1e6:.0f} against {info[[n for n in lv if n != lowest_5][0]]['d5'] * 1e6:.0f} µV/K). The mismatch of a real pair is not the same for both, though: the PDK gives the p-channel 1.2 V device A_β = {devices['sg13_lv_pmos'].abeta * 1e8:.2f} %·µm and the
        n-channel one {devices['sg13_lv_nmos'].abeta * 1e8:.2f} %·µm, so that at equal gate area the {chosen} pair has Δβ/β = {100 * c['sigma_beta']:.2f} % against {100 * o['sigma_beta']:.2f} % for {other}, and its offset drifts by {c['area_wi'] * 1e6:.2f} against
        {o['area_wi'] * 1e6:.2f} µV/K in weak inversion and {c['area_5'] * 1e6:.2f} against {o['area_5'] * 1e6:.2f} µV/K at {G_STRONG:g} S/A (Figure {rep.example}-3). Between {other_wins.min():.0f} and {other_wins.max():.0f} S/A the {other} pair is the lower one, by at most {100 * best_other:.0f} %, because its
        coefficient dips in moderate inversion. {chosen} is the choice for the two operating points of the example, weak inversion as the book recommends and {G_STRONG:g} S/A; the 3.3 V devices have larger coefficients ({info['sg13_hv_nmos']['wi'] * 1e6:.0f} and
        {info['sg13_hv_pmos']['wi'] * 1e6:.0f} µV/K in weak inversion) and need a 3.3 V supply. The RF variants are not considered: their tables have the same drain current, gm and gds as the standard ones and differ in the capacitances only.
    """)

    # ---- figures
    rep.heading("Design")
    fig, ax = figure()
    colors = {name: f"C{k}" for k, name in enumerate(devices)}
    for name, mos in devices.items():
        ax.plot(curves[name]["g"], curves[name]["drift"] * 1e3, color=colors[name], label=name)
    for name in lv:
        ax.plot([p["g_sim"] for p in sim[name]["points"]], [p["drift"] * 1e3 for p in sim[name]["points"]], "o", color=colors[name], markerfacecolor="none", label=f"ngspice, {name}")
        ax.axhline(info[name]["nkq"] * 1e3, color=colors[name], linestyle="--", linewidth=0.8, label=f"n k/q of {name}")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("d(ID/gm)/dT at constant current (mV/K)")
    ax.set_ylim(0, 0.6)
    ax.legend(loc="upper right", fontsize=7)
    rep.figure(fig, "drift", "Temperature coefficient of ID/gm at constant current against gm/ID, at 27 C and the shortest channel of each device (the book's Figure 4.37): lines from the 17 and 37 C tables, circles from "
                             "ngspice gate sweeps at the same temperatures; dashed: n k/q of the 1.2 V devices, the book's weak-inversion limit.")

    extra = [0.2e-6, 0.5e-6]  # the lengths besides the shortest that the 17 and 37 C tables hold for the 1.2 V devices
    fig, ax = figure()
    palette = {None: "C0", 0.2e-6: "C1", 0.5e-6: "C2"}
    for name, style in zip(lv, ("-", "--")):
        mos = devices[name]
        for L in [mos.lmin] + extra:
            g = np.linspace(G_STRONG, 0.97 * gmax(table_at(name, 27, L), L), 70)
            ax.plot(g, drift(name, L, g) * T0 * g, style, color=palette[None if L == mos.lmin else L], label=f"{name[5:]}, L = {L * 1e6:.2f} µm")
    ax.axhline(BOOK["a_over_b"], color="gray", linestyle=":", label=f"the example's a/b = {BOOK['a_over_b']:g}")
    ax.set_ylim(0, 3.2)
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("Effective a/b = T gm/ID d(ID/gm)/dT")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    rep.figure(fig, "exponent", "The exponent a/b of eq. (4.62) that the tables imply, T d ln(ID/gm)/dT at constant current, against gm/ID for the 1.2 V devices at three lengths (solid: n-channel, dashed: p-channel); "
                                "the example assumes 3 (dotted).")

    fig, ax = figure()
    for name, mos in devices.items():
        ax.plot(curves[name]["g"], info[name]["sigma_beta"] * curves[name]["drift"] * 1e6, color=colors[name], label=f"{name}, Δβ/β = {100 * info[name]['sigma_beta']:.2f} %")
    ax.set_xlabel("gm/ID (S/A)")
    ax.set_ylabel("Drift of the offset from Δβ (µV/K)")
    ax.set_ylim(0, 1.6)
    ax.legend(loc="upper right", fontsize=8)
    rep.figure(fig, "choice", f"Offset drift of a pair of {AREA * 1e12:.1f} µm² (W/L = 50 µm / 0.13 µm of Example 4.7, with the same area for each device) from the PDK's current-factor mismatch, against gm/ID: "
                              "the coefficient of Figure 4.37 times Δβ/β of the pair.")

    # the example's two cases for the chosen device and for the n-channel one (the book's polarity)
    n_name = "sg13_lv_nmos"
    table = []
    for name in (n_name, chosen) if chosen != n_name else (n_name,):
        i = info[name]
        s = sim[name]
        wi_vos = DBETA / i["G"]
        si_vos = DBETA / G_STRONG
        table.append([name, "weak inversion", i["G"], 1e3 / i["G"], wi_vos * 1e6, DBETA * i["wi"] * 1e6, DBETA * i["nkq"] * 1e6, DBETA * s["wi"] * 1e6, f"{BOOK['vos_wi'] * 1e6:.0f} µV, {BOOK['drift_wi'] * 1e6:.1f} µV/K"])
        table.append([name, f"{G_STRONG:g} S/A", G_STRONG, 1e3 / G_STRONG, si_vos * 1e6, DBETA * i["d5"] * 1e6, BOOK["a_over_b"] * si_vos / T0 * 1e6, DBETA * s["points"][0]["drift"] * 1e6,
                      f"{BOOK['vos_si'] * 1e3:g} mV, {BOOK['drift_si'] * 1e6:.0f} µV/K"])
    rep.table(["Device", "Case", "gm/ID (S/A)", "ID/gm (mV)", "VOS (µV)", "Drift from the tables (µV/K)", "Drift from the book's formula (µV/K)", "Drift from ngspice (µV/K)", "Book"], table, digits=4,
              caption=f"The two cases of the example, Δβ/β = {DBETA * 100:g} %: VOS = (Δβ/β)/(gm/ID) and its drift from the 17 and 37 C tables and from ngspice. The book's formula is n k/q (Δβ/β) with the device's n in weak inversion "
                      f"and 3 VOS/T ({T0:g} K) at {G_STRONG:g} S/A. Weak inversion is the plateau of gm/ID (its largest value).")
    ci = info[n_name]
    pi = info["sg13_lv_pmos"]
    nk = {t: ci["n_T"][t] for t in (17, 27, 37)}
    a_b_figure = FIG437_AT_5 * 300.0 * G_STRONG  # a/b that the book's own plot gives at 5 S/A: (d(ID/gm)/dT) T / (ID/gm)
    rep.text(f"""
        Weak inversion: the offset of the n-channel pair is {DBETA / ci['G'] * 1e6:.0f} µV (the book: {BOOK['vos_wi'] * 1e6:.0f} µV with n = {BOOK['n']:g}) and its drift {DBETA * ci['wi'] * 1e6:.2f} µV/K, {100 * (ci['wi'] / ci['nkq'] - 1):+.0f} % from the {DBETA * ci['nkq'] * 1e6:.2f} µV/K of
        the book's n k/q (the book's own number: {BOOK['drift_wi'] * 1e6:.1f} µV/K). The formula leaves out the change of the slope factor with temperature: n is {nk[17]:.4f}, {nk[27]:.4f} and {nk[37]:.4f} in the 17, 27 and 37 C tables, so that
        d(n UT)/dT = (n + T dn/dT) k/q with T dn/dT = {T0 * (nk[37] - nk[17]) / DT:+.4f}. Strong inversion at {G_STRONG:g} S/A: the offset is {DBETA / G_STRONG * 1e3:.1f} mV as in the book, but the drift is {DBETA * ci['d5'] * 1e6:.2f} µV/K, not {BOOK['drift_si'] * 1e6:.0f} µV/K: the tables imply
        a/b = {ci['ab5']:.2f} for the n-channel device ({pi['ab5']:.2f} for the p-channel one), not {BOOK['a_over_b']:g}. The book's own Figure 4.37 agrees with the tables: at {G_STRONG:g} S/A its curve is at the top edge of the plot, about {FIG437_AT_5 * 1e3:.1f} mV/K,
        which for ID/gm = {1e3 / G_STRONG:.0f} mV and 300 K is a/b = {a_b_figure:.2f}. The example's {BOOK['drift_si'] * 1e6:.0f} µV/K would need {BOOK['drift_si'] / DBETA * 1e3:.0f} mV/K there, {BOOK['drift_si'] / DBETA / ci['d5']:.0f} times what the tables and the book's figure give.
    """)

    # ---- ngspice check
    rep.heading("ngspice check")
    cmp_rows = []
    for name in lv:
        i, s = info[name], sim[name]
        cmp_rows.append((f"{name[5:]}: gm/ID at 27 C, designed for {G_SIM[0]:g} S/A", G_SIM[0], s["points"][0]["g_sim"]))
        for k in (0, 2, 4):
            p = s["points"][k]
            cmp_rows.append((f"{name[5:]}: d(ID/gm)/dT at {p['g']:g} S/A (µV/K)", float(drift(name, i["L"], p["g"])) * 1e6, p["drift"] * 1e6))
        cmp_rows.append((f"{name[5:]}: weak-inversion limit d(n UT)/dT (µV/K)", i["wi"] * 1e6, s["wi"] * 1e6))
    rep.compare(cmp_rows, caption=f"Gate sweeps in ngspice at 17, 27 and 37 C (W = {WIDTH * 1e6:g} µm, shortest channel, VDS = half the supply, 1 mV steps) against the tables: the drain current of each design point is "
                                  "the table's current density at the gm/ID given and the 27 C table's width; ID/gm at that current is read from the sweep at each temperature, and the drift is the difference between 37 and 17 C over 20 K. "
                                  "The weak-inversion limit is that of the largest gm/ID of the sweeps.", digits=4)
    rep.table(["Device", "gm/ID (S/A)", "ID (µA)", "VGS at 27 C (V)", "gm/ID, ngspice 27 C (S/A)", "Drift, tables (µV/K)", "Drift, ngspice (µV/K)", "Difference (%)"],
              [[name, p["g"], p["current"] * 1e6, p["vgs"], p["g_sim"], float(drift(name, info[name]["L"], p["g"])) * 1e6, p["drift"] * 1e6,
                100 * (p["drift"] / float(drift(name, info[name]["L"], p["g"])) - 1)] for name in lv for p in sim[name]["points"]],
              caption="The check points of the 1.2 V devices (the circles of Figure 4.8-1).", digits=4)
    worst = max(abs(p["drift"] / float(drift(name, info[name]["L"], p["g"])) - 1) for name in lv for p in sim[name]["points"])
    worst_g = max(abs(p["g_sim"] / p["g"] - 1) for name in lv for p in sim[name]["points"])
    peak = {name: (sim[name]["g_peak"][27], sim[name]["peak_vgs"][27]) for name in lv}
    rep.text(f"""
        At all {len(lv) * len(G_SIM)} check points the sweeps give the tables' drift within {100 * worst:.2f} % and the gm/ID of the table's current within {100 * worst_g:.2f} %. Weak inversion is the plateau of gm/ID: for {n_name} it reaches {peak[n_name][0]:.1f} S/A at
        VGS = {peak[n_name][1]:.3f} V in the sweep at 27 C, and the temperature dependence of its maximum is the weak-inversion limit of the drift. The mismatch does not change with temperature in the PDK's models, so the drift of the offset is {DBETA * 100:g} % of the drift
        of ID/gm of the input devices alone, as the book assumes. Both come from one simulator and one set of models, so the agreement tests the lookup (a lookup by ID/W on a grid of 10 mV in VGS, at two temperatures) and not the models.
    """)

    rep.heading("Differences from the book")
    minimum = {}
    for name in lv:
        k = int(np.argmin(curves[name]["drift"]))
        minimum[name] = (float(curves[name]["g"][k]), float(curves[name]["drift"][k]))
    ab_range = [f(curves[name]["drift"] * T0 * curves[name]["g"]) for name in lv for f in (np.nanmin, np.nanmax)]
    rep.text(f"""
        Weak inversion: n = {ci['n']:.2f} (n-channel) and {pi['n']:.2f} (p-channel) instead of {BOOK['n']:g} give offsets of {DBETA / ci['G'] * 1e6:.0f} and {DBETA / pi['G'] * 1e6:.0f} µV instead of {BOOK['vos_wi'] * 1e6:.0f} µV, and drifts of {DBETA * ci['wi'] * 1e6:.2f} and {DBETA * pi['wi'] * 1e6:.2f} µV/K
        instead of {BOOK['drift_wi'] * 1e6:.1f} µV/K. Strong inversion: {DBETA * ci['d5'] * 1e6:.1f} and {DBETA * pi['d5'] * 1e6:.1f} µV/K instead of {BOOK['drift_si'] * 1e6:.0f} µV/K, because a/b is {ci['ab5']:.2f} and {pi['ab5']:.2f} against the assumed {BOOK['a_over_b']:g}; it is about {a_b_figure:.2f} in the book's own
        plot. The exponent of the example, mobility ∝ T^(-a) with a = 2 to 3 and gm ∝ mobility^(1/b), gives a/b = {BOOK['a'][0] / 2:g} to {BOOK['a'][1] / 2:g} for the square law (b = 2) and {BOOK['a'][1]:g} only for b = 1 and a = {BOOK['a'][1]:g}; the tables show less than the square law ({min(ab_range):.2f} to {max(ab_range):.2f} over
        5 S/A to the weak-inversion end for the 1.2 V devices, Figure {rep.example}-2) and the data do not say why, so the example's 20 µV/K is not reproduced. The shape of the curve also differs from the book's, which falls to n k/q from above: the minimum of the coefficient of {n_name} is
        {minimum[n_name][1] * 1e6:.0f} µV/K at {minimum[n_name][0]:.0f} S/A, {100 * (minimum[n_name][1] / ci['wi'] - 1):+.0f} % from its weak-inversion limit of {ci['wi'] * 1e6:.0f} µV/K, and that of the p-channel device is {minimum['sg13_lv_pmos'][1] * 1e6:.0f} µV/K at {minimum['sg13_lv_pmos'][0]:.0f} S/A
        ({100 * (minimum['sg13_lv_pmos'][1] / pi['wi'] - 1):+.0f} % from its limit of {pi['wi'] * 1e6:.0f} µV/K).
        The book's conclusion holds in substance: strong inversion costs {ci['d5'] / ci['wi']:.1f} times the drift of weak inversion for the n-channel device and {pi['d5'] / pi['wi']:.1f} times for the p-channel one. The 17 and 37 C tables are made for this example (generator, tags xl and xh).
    """)

    for key, value, unit in (("drift_wi_nmos", ci["wi"], "V/K"), ("drift_5_nmos", ci["d5"], "V/K"), ("ab_5_nmos", ci["ab5"], ""), ("n_nmos", ci["n"], ""), ("drift_wi_chosen", c["wi"], "V/K"),
                             ("drift_5_chosen", c["d5"], "V/K"), ("sigma_beta_chosen", c["sigma_beta"], "")):
        rep.value(key, value, unit)
    rep.value("device", chosen)
    rep.summary(
        f"Offset drift of a differential pair from current-factor mismatch, Δβ/β = {DBETA * 100:g} %",
        f"{chosen}: weak inversion VOS = {DBETA / c['G'] * 1e6:.0f} µV, drift {DBETA * c['wi'] * 1e6:.2f} µV/K (book: {BOOK['vos_wi'] * 1e6:.0f} µV, {BOOK['drift_wi'] * 1e6:.1f} µV/K); {G_STRONG:g} S/A {DBETA / G_STRONG * 1e3:.1f} mV, "
        f"{DBETA * c['d5'] * 1e6:.1f} µV/K (book: {BOOK['vos_si'] * 1e3:g} mV, {BOOK['drift_si'] * 1e6:.0f} µV/K), effective a/b = {c['ab5']:.2f}; ngspice within {100 * worst:.1f} % of the tables",
        devices=chosen,
    )
    rep.save()


if __name__ == "__main__":
    main()
