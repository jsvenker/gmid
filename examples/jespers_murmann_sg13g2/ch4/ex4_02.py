"""Example 4.2: gm/ID of a p-channel load for maximum dynamic range (book p. 182-183).

Book: the dynamic range of the common-source stage with an active load (Figure 4.5) is proportional
to K = (VDD - VDsat1 - VDsat2)^2 / (1 + (gamma_p/gamma_n) gm2/gm1) (eq. 4.10); with VDsat = 2/(gm/ID),
gamma_p = gamma_n and (gm/ID)1 = 7 S/A, K versus (gm/ID)2 for VDD = 1.2 V and 0.9 V, and for
(gm/ID)1 = 5...25 S/A at 1.2 V (Figure 4.6). The maximum lies near (gm/ID)2 = 10 S/A, moves right
for the lower supply and depends little on (gm/ID)1.
"""

import re

import numpy as np

from _ch4 import KB, gamma, source_noise, thermal_noise_lines
from bookkit import Report, eng, figure, spice, tech

G1 = 7.0
VDDS = (1.2, 0.9)
G1S = (5, 10, 15, 20, 25)
G2 = np.arange(1.0, 30.001, 0.05)
ID = 500e-6  # bias current of the simulated stages (K does not depend on it)
FNOISE = 1e9  # frequency of the noise breakdown
TIE = 0.05  # dynamic ranges within 5 % of each other are a tie: the model's accuracy is of that order


def k_book(vdd, g1, g2, ratio=1.0):
    """Eq. (4.10) with VDsat = 2/(gm/ID); zero where the stage has no headroom."""
    headroom = vdd - 2 / g1 - 2 / g2
    return np.where(headroom > 0, headroom**2, 0.0) / (1 + ratio * g2 / g1)


def k_real(m1, m2, vdd, g1, g2):
    """Eq. (4.10) with the devices' own VDsat and gamma from the tables, both at VDS = VDD/2 and
    VSB = 0: M1 the driver at gm/ID = g1, M2 the load at gm/ID = g2 (arrays)."""
    at1 = dict(GM_ID=g1, L=m1.lmin, VDS=vdd / 2)
    at2 = dict(GM_ID=g2, L=m2.lmin, VDS=vdd / 2)
    v1, gam1 = m1.lookup("VDSAT", **at1), gamma(m1, **at1)
    v2, gam2 = m2.lookup("VDSAT", **at2), gamma(m2, **at2)
    headroom = vdd - v1 - v2
    k = np.where(headroom > 0, headroom**2, 0.0) / (1 + gam2 / gam1 * g2 / g1)
    return dict(K=k, vdsat1=v1, vdsat2=v2, gamma1=gam1, gamma2=gam2, headroom=headroom)


def best(g2, k):
    i = int(np.nanargmax(k))
    return float(g2[i]), float(k[i])


def width_within(g2, k, fraction=0.9):
    """The range of (gm/ID)2 over which K stays above `fraction` of its maximum."""
    inside = g2[k >= fraction * np.nanmax(k)]
    return float(inside.min()), float(inside.max())


def stage_deck(m1, m2, d, name, loop=True, vgate=None, sweep=None):
    """The stage of Figure 4.5 in either polarity: driver M1, load M2 with its gate on a DC voltage,
    and a DC loop (open at AC) that sets M1's gate so that the output rests at VDD/2. With
    `sweep` (the gate voltages of M1) the loop is replaced by a gate source and the output is
    followed over them, an `op` at each step."""
    vdd = d["vdd"]
    n_driver = m1.polarity == "n"
    rail1 = "0" if n_driver else "vdd"
    rail2 = "vdd" if n_driver else "0"
    lines = [
        f"* Example 4.2: {m1.name} driver, {m2.name} load, gm/ID2 = {d['g2']:.2f}", *tech.header(m1, m2),
        m1.instance("M1", "out", "g1", rail1, rail1, W=d["W1"], L=m1.lmin),
        m2.instance("M2", "out", "g2", rail2, rail2, W=d["W2"], L=m2.lmin),
        f"VDD vdd 0 {vdd}", f"VB g2 0 {d['vb']}", "CL out 0 200f", f".nodeset v(out)={vdd / 2} v(g1)={d['vg1']}",
    ]
    if sweep is None:
        lines += [f"VREF ref 0 {vdd / 2}", "EFB fb 0 out ref 1000", "RFB fb gdc 1G", "CFB gdc 0 1", "VIN g1 gdc DC 0 AC 1",
                  f".nodeset v(gdc)={d['vg1']} v(fb)={d['vg1']}"]
        control = ["op", *spice.operating_point("M1", m1), *spice.operating_point("M2", m2),
                   *thermal_noise_lines(FNOISE, "noise2"), "print v(g1)"]
    else:
        p1, p2 = f"@{m1.probe('M1')}", f"@{m2.probe('M2')}"
        lines += ["VG g1 0 0"]
        values = " ".join(f"{v:.6f}" for v in sweep)
        control = [f"foreach gate {values}", "  alter VG = $gate", "  op",
                    f"  let vds1 = abs({p1}[vds])", f"  let vdss1 = abs({p1}[vdss])",
                    f"  let vds2 = abs({p2}[vds])", f"  let vdss2 = abs({p2}[vdss])",
                    "  echo SWP $&v(out) $&vds1 $&vdss1 $&vds2 $&vdss2", "end"]
    return lines + [".control", *control, ".endc", ".end"]


def swing_from_sweep(log):
    """Output swing (V) over which both transistors are saturated, from the SWP lines of a sweep."""
    rows = np.array([[float(x) for x in m.split()] for m in re.findall(r"^SWP (.*)$", log, flags=re.M)])
    vout, vds1, vdss1, vds2, vdss2 = rows.T
    saturated = (vds1 > vdss1) & (vds2 > vdss2)
    if saturated.sum() < 2:
        return float("nan"), rows
    return float(vout[saturated].max() - vout[saturated].min()), rows


def design(m1, m2, vdd, g2):
    """Both transistors for the bias current ID, M1 at gm/ID = G1 and M2 at gm/ID = g2."""
    at1, at2 = dict(GM_ID=G1, L=m1.lmin, VDS=vdd / 2), dict(GM_ID=g2, L=m2.lmin, VDS=vdd / 2)
    W1, W2 = ID / m1.lookup("ID_W", **at1), ID / m2.lookup("ID_W", **at2)
    vgs1, vgs2 = m1.lookup_vgs(**at1), m2.lookup_vgs(**at2)
    n_driver = m1.polarity == "n"
    return dict(
        vdd=vdd, g2=g2, W1=W1, W2=W2, ng1=m1.fingers(W1), ng2=m2.fingers(W2), vgs1=vgs1, vgs2=vgs2,
        vg1=vgs1 if n_driver else vdd - vgs1, vb=vdd - vgs2 if n_driver else vgs2,
        gm1=W1 * m1.lookup("GM_W", **at1), gm2=W2 * m2.lookup("GM_W", **at2),
        sth1=W1 * m1.lookup("STH_W", **at1), sth2=W2 * m2.lookup("STH_W", **at2),
        vdsat1=m1.lookup("VDSAT", **at1), vdsat2=m2.lookup("VDSAT", **at2),
    )


def simulate(m1, m2, vdd, g2, tag):
    d = design(m1, m2, vdd, g2)
    sim = spice.run(f"ex4_02_{tag}", stage_deck(m1, m2, d, tag))
    s1 = source_noise(sim, m1.probe("M1"), FNOISE, kinds=("idid", "igig"))
    s2 = source_noise(sim, m2.probe("M2"), FNOISE, kinds=("idid", "igig"))
    thermal1, thermal2 = s1["idid"] + s1["igig"], s2["idid"] + s2["igig"]
    sweep = np.linspace(d["vg1"] - 0.2, d["vg1"] + 0.2, 801)  # 0.5 mV steps: the output moves by the stage gain times that
    deck = stage_deck(m1, m2, d, tag, sweep=sweep)
    swing, _ = swing_from_sweep(spice.run(f"ex4_02_{tag}_dc", deck).log)
    out = dict(
        d=d, sim=sim, thermal1=thermal1, thermal2=thermal2, swing=swing,
        gm1=sim["m1_gm"], gm2=sim["m2_gm"], id=sim["m1_id"], vdsat1=sim["m1_vdsat"], vdsat2=sim["m2_vdsat"],
        sth1=sim["m1_sth"], sth2=sim["m2_sth"], g1=sim["m1_gm"] / sim["m1_id"], g2=sim["m2_gm"] / sim["m2_id"],
    )
    out["headroom"] = vdd - out["vdsat1"] - out["vdsat2"]
    out["K"] = out["headroom"] ** 2 / (1 + out["sth2"] / out["sth1"])
    out["S_in"] = (out["sth1"] + out["sth2"]) / out["gm1"] ** 2  # eq. (4.9) from the simulator's operating point
    out["S_noise"] = thermal1 + thermal2  # the same from the noise analysis
    return out


def main():
    rep = Report("4.2", "Inversion level of a p-channel load for the widest dynamic range", pages="181-183")
    rep.text(f"""
        Book: the common-source stage of Figure 4.5 (driver M1, load M2) has the dynamic range
        K = (VDD - VDsat1 - VDsat2)^2 / (1 + (gamma_p/gamma_n) gm2/gm1) (eq. 4.10), which with
        VDsat = 2/(gm/ID) and gamma_p = gamma_n depends only on VDD and the two gm/ID. For
        (gm/ID)1 = {G1:g} S/A it has a maximum near (gm/ID)2 = 10 S/A at VDD = 1.2 V; a lower supply moves
        it to larger (gm/ID)2, and (gm/ID)1 between 5 and 25 S/A moves it little (Figure 4.6).
        The book's solution: the load is biased in moderate inversion.
    """)
    nch, pch = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")

    # ---- the book's Figure 4.6 (eq. 4.10 as it stands) and the same with the IHP devices' own data
    fig, axes = figure(1, 2, size=(9.2, 3.8), sharey=True)
    book_opt = {}
    for vdd in VDDS:
        k = k_book(vdd, G1, G2)
        g2o, ko = best(G2, k)
        book_opt[("vdd", vdd)] = g2o
        line, = axes[0].plot(G2, k / ko, label=f"VDD = {vdd:g} V")
        axes[0].plot(g2o, 1.0, "*", color=line.get_color(), markersize=9)
    for vdd in VDDS:
        real = k_real(nch, pch, vdd, G1, G2)
        axes[0].plot(G2, real["K"] / np.nanmax(real["K"]), "--", linewidth=0.9, label=f"IHP LV n + p, VDD = {vdd:g} V")
    for g1 in G1S:
        k = k_book(1.2, g1, G2)
        g2o, ko = best(G2, k)
        book_opt[("g1", g1)] = g2o
        line, = axes[1].plot(G2, k / ko, label=f"(gm/ID)1 = {g1} S/A")
        axes[1].plot(g2o, 1.0, "*", color=line.get_color(), markersize=9)
    for ax, label in zip(axes, ("(a) (gm/ID)1 = 7 S/A", "(b) VDD = 1.2 V")):
        ax.set_xlabel("(gm/ID)2 (S/A)")
        ax.set_xlim(0, 30)
        ax.set_ylim(0.2, 1.1)
        ax.set_title(label, fontsize=9)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("K / max(K)")
    rep.figure(fig, "k", "Normalized dynamic-range factor K (eq. 4.10, the book's Figure 4.6): solid, the book's equation (VDsat = 2/(gm/ID), gamma_p = gamma_n); "
                         "dashed in (a), the same with the 1.2 V devices' own VDsat and gamma (tables); stars: maxima.")

    # ---- the IHP devices
    pairs = {
        "sg13_lv_nmos + sg13_lv_pmos, 1.2 V": ("sg13_lv_nmos", "sg13_lv_pmos", 1.2),
        "sg13_lv_pmos + sg13_lv_nmos, 1.2 V": ("sg13_lv_pmos", "sg13_lv_nmos", 1.2),
        "sg13_hv_nmos + sg13_hv_pmos, 1.2 V": ("sg13_hv_nmos", "sg13_hv_pmos", 1.2),
        "sg13_hv_pmos + sg13_hv_nmos, 1.2 V": ("sg13_hv_pmos", "sg13_hv_nmos", 1.2),
        "sg13_hv_nmos + sg13_hv_pmos, 3.3 V": ("sg13_hv_nmos", "sg13_hv_pmos", 3.3),
        "sg13_hv_pmos + sg13_hv_nmos, 3.3 V": ("sg13_hv_pmos", "sg13_hv_nmos", 3.3),
    }
    results = {}
    for key, (n1, n2, vdd) in pairs.items():
        m1, m2 = tech.device(n1), tech.device(n2)
        g2v = G2[G2 >= 2.0]
        real = k_real(m1, m2, vdd, G1, g2v)
        g2o, ko = best(g2v, real["K"])
        i = int(np.argmin(np.abs(g2v - g2o)))
        results[key] = dict(m1=m1, m2=m2, vdd=vdd, g2=g2o, K=ko, vdsat1=float(real["vdsat1"]), vdsat2=float(real["vdsat2"][i]),
                            gamma1=float(real["gamma1"]), gamma2=float(real["gamma2"][i]), curve=(g2v, real["K"]),
                            dr=ko / float(real["gamma1"]), band=width_within(g2v, real["K"]))
    lv_keys = [k for k in pairs if "1.2 V" in k and "_lv_" in k]
    book_key, mirror_key = lv_keys  # the book's arrangement (n-channel driver, p-channel load) and its mirror image
    best_key = max(lv_keys, key=lambda k: results[k]["dr"])
    gain_of_best = results[best_key]["dr"] / results[book_key]["dr"] - 1
    chosen = book_key if gain_of_best < TIE else best_key
    for key, r in results.items():
        gm1 = G1 * ID
        r["noise"] = np.sqrt(4 * KB * r["m1"].TEMP * (r["gamma1"] + r["gamma2"] * r["g2"] / G1) / gm1) * 1e9  # nV/rtHz at ID, eq. (4.9)
        at1, at2 = dict(GM_ID=G1, L=r["m1"].lmin, VDS=r["vdd"] / 2), dict(GM_ID=r["g2"], L=r["m2"].lmin, VDS=r["vdd"] / 2)
        r["width"] = (ID / r["m1"].lookup("ID_W", **at1) + ID / r["m2"].lookup("ID_W", **at2)) * 1e6
    rows = {}
    for key, r in results.items():
        if key == chosen:
            verdict = ""
        elif key in lv_keys:
            verdict = (f"{100 * (r['dr'] / results[chosen]['dr'] - 1):+.1f} % dynamic range: a tie within {100 * TIE:.0f} %, but "
                       f"{100 * (r['noise'] / results[chosen]['noise'] - 1):+.0f} % input noise and {100 * (r['width'] / results[chosen]['width'] - 1):+.0f} % transistor width"
                       if abs(r["dr"] / results[chosen]["dr"] - 1) < TIE else f"{100 * (r['dr'] / results[chosen]['dr'] - 1):+.0f} % dynamic range")
        elif "1.2 V" in key:
            verdict = "3.3 V device family at 1.2 V: below the supply it is specified for"
        else:
            verdict = "needs a 3.3 V supply"
        rows[key] = {
            "VDD (V)": r["vdd"], "gamma driver": r["gamma1"], "gamma load": r["gamma2"], "(gm/ID)2 at the maximum (S/A)": r["g2"],
            "VDsat1 (V)": r["vdsat1"], "VDsat2 (V)": r["vdsat2"], "K (V²)": r["K"], "DR at equal current, K / gamma1 (V²)": r["dr"],
            "Input noise at 500 µA (nV/rtHz)": r["noise"], "W1 + W2 at 500 µA (µm)": r["width"], "verdict": verdict,
        }
    rep.heading("Device choice")
    rep.candidates(rows, chosen, caption=f"Driver + load, the driver at gm/ID = {G1:g} S/A and both at their shortest channel, VDS = VDD/2: the load's gm/ID that maximizes K "
                                         "(VDsat and gamma from the tables), and the dynamic range at equal bias current, proportional to K / gamma1 (the "
                                         "input-referred noise of the driver alone is 4kT gamma1/gm1, and gm1 = (gm/ID)1 x ID).")
    c, b, mirror = results[chosen], results[book_key], results[mirror_key]
    lo, hi = c["band"]
    book_g2 = book_opt[("vdd", 1.2)]
    hv_own = results["sg13_hv_nmos + sg13_hv_pmos, 3.3 V"]
    rep.text(f"""
        The comparison is made at equal current and equal (gm/ID)1, the condition of eq. (4.10), where the dynamic range is
        proportional to K/gamma1. The book's circuit, an n-channel driver with a p-channel load, reaches K = {b['K']:.3f} V² at
        (gm/ID)2 = {b['g2']:.2f} S/A; the book's equation gives {book_g2:.1f} S/A because it takes gamma_p = gamma_n, whereas this p-channel
        device has gamma = {b['gamma2']:.2f} against {b['gamma1']:.2f} for the n-channel one: the load's noise weighs {b['gamma2'] / b['gamma1']:.1f} times as much and the optimum
        moves to stronger inversion. The mirrored arrangement (p-channel driver, n-channel load) swaps the two gammas and has {100 * (mirror['dr'] / b['dr'] - 1):+.1f} %
        dynamic range at the same current, {100 * (mirror['noise'] / b['noise'] - 1):+.0f} % input noise and {100 * (mirror['width'] / b['width'] - 1):+.0f} % transistor width;
        {'that is a tie within ' + format(100 * TIE, '.0f') + ' %, and the book' + chr(39) + 's arrangement, which has the lower noise and the smaller devices, is kept.' if chosen == book_key else 'it is the better one.'}
        The 3.3 V devices are listed once at 1.2 V, below the supply they are specified for; at 3.3 V their headroom
        makes K {hv_own['K'] / b['K']:.0f} times larger, at the price of a 3.3 V supply, which the specification does not give.
    """)

    # ---- figure: K of the IHP pairs
    fig, axes = figure(1, 2, size=(9.2, 3.8))
    for key in lv_keys:
        r = results[key]
        g2v, k = r["curve"]
        line, = axes[0].plot(g2v, k, label=key)
        axes[0].plot(r["g2"], r["K"], "*", color=line.get_color(), markersize=9)
        axes[1].plot(g2v, k / r["gamma1"], color=line.get_color())
        axes[1].plot(r["g2"], r["K"] / r["gamma1"], "*", color=line.get_color(), markersize=9)
    for ax, label in zip(axes, ("K (V²)", "K / gamma1 (V²): dynamic range at equal current")):
        ax.set_xlim(0, 30)
        ax.set_xlabel("(gm/ID)2 (S/A)")
        ax.set_ylabel(label)
    axes[0].legend(loc="lower right", fontsize=7)
    rep.figure(fig, "k_ihp", f"The two 1.2 V arrangements with the tables' VDsat and gamma, (gm/ID)1 = {G1:g} S/A, along (gm/ID)2: K = (VDD - VDsat1 - VDsat2)² / (1 + (gamma2/gamma1) gm2/gm1) (left) and K / gamma1, "
                                f"which is proportional to the dynamic range at equal bias current (right); stars: maxima.")

    # ---- design
    rep.heading("Design")
    m1, m2 = c["m1"], c["m2"]
    g2_design = c["g2"]
    rows = []
    for g1 in G1S:
        real = k_real(m1, m2, 1.2, float(g1), G2[G2 >= 2.0])
        g2o, ko = best(G2[G2 >= 2.0], real["K"])
        rows.append([g1, book_opt[("g1", g1)], g2o, ko, width_within(G2[G2 >= 2.0], real["K"])[0], width_within(G2[G2 >= 2.0], real["K"])[1]])
    rep.table(["(gm/ID)1 (S/A)", "Optimum (gm/ID)2, book's equation (S/A)", "Optimum (gm/ID)2, IHP tables (S/A)", "K at it (V²)", "K > 90 % of max from (S/A)", "... to (S/A)"],
              rows, caption=f"{m1.name} driver and {m2.name} load at VDD = 1.2 V: where the maximum lies for the book's (gm/ID)1 values.")
    vgs2 = m2.lookup_vgs(GM_ID=g2_design, L=m2.lmin, VDS=0.6)
    jd2 = m2.lookup("ID_W", GM_ID=g2_design, L=m2.lmin, VDS=0.6)
    rep.text(f"""
        For (gm/ID)1 = {G1:g} S/A the load is biased at gm/ID = {g2_design:.2f} S/A: |VGS2| = {vgs2:.3f} V, JD = {jd2:.1f} µA/µm, VDsat2 = {c['vdsat2']:.3f} V,
        and K stays above 90 % of its maximum for (gm/ID)2 from {lo:.1f} to {hi:.1f} S/A, a shallow maximum as in the book;
        below {lo:.1f} S/A it falls steeply. With the book's equation the optimum moves from {book_opt[('g1', 5)]:.1f} to {book_opt[('g1', 25)]:.1f} S/A as (gm/ID)1
        goes from 5 to 25 S/A, and with the tables from {rows[0][2]:.1f} to {rows[-1][2]:.1f} S/A. At VDD = 0.9 V the book's optimum is {book_opt[('vdd', 0.9)]:.1f} S/A
        (the lookups of the same pair at 0.9 V: {best(G2[G2 >= 2.0], k_real(m1, m2, 0.9, G1, G2[G2 >= 2.0])['K'])[0]:.1f} S/A); IHP's 1.2 V devices have a nominal supply of 1.2 V, so
        the 0.9 V case is a study of the equation only.
    """)

    # ---- ngspice
    rep.heading("ngspice check")
    cases = {"maximum": c["g2"], "low": 3.5, "high": 20.0}
    sims = {tag: simulate(m1, m2, 1.2, g2, tag) for tag, g2 in cases.items()}
    other_key = mirror_key if chosen == book_key else book_key
    other = results[other_key]
    sim_other = simulate(other["m1"], other["m2"], 1.2, other["g2"], "mirror")
    table = []
    for tag, s_ in list(sims.items()) + [("other arrangement, at its maximum", sim_other)]:
        d = s_["d"]
        pair = (m1, m2) if tag in sims else (other["m1"], other["m2"])
        s_["k_lookup"] = float(k_real(pair[0], pair[1], 1.2, G1, np.array([d["g2"]]))["K"][0])
        s_["k_sat"] = d["vdd"] - d["vdsat1"] - d["vdsat2"]
        table.append([tag, d["g2"], s_["g2"], s_["vdsat1"], d["vdsat1"], s_["vdsat2"], d["vdsat2"], s_["swing"], s_["k_sat"],
                      s_["S_noise"] * 1e18, (d["sth1"] + d["sth2"]) / d["gm1"] ** 2 * 1e18, s_["K"], s_["k_lookup"]])
    first = sims["maximum"]
    rep.compare([
        ("headroom VDD - VDsat1 - VDsat2 (V)", first["k_sat"], first["headroom"]),
        ("output swing with both devices saturated, DC sweep (V)", first["k_sat"], first["swing"]),
        ("input-referred thermal noise (STH1 + STH2) / gm1² (nV²/Hz)", (first["d"]["sth1"] + first["d"]["sth2"]) / first["d"]["gm1"] ** 2 * 1e18, first["S_noise"] * 1e18),
        ("K at the maximum (V²)", first["k_lookup"], first["K"]),
        ("K at (gm/ID)2 = 3.5 S/A (V²)", sims["low"]["k_lookup"], sims["low"]["K"]),
        ("K at (gm/ID)2 = 20 S/A (V²)", sims["high"]["k_lookup"], sims["high"]["K"]),
        ("K of the other arrangement at its maximum (V²)", sim_other["k_lookup"], sim_other["K"]),
    ], caption=f"{m1.name} driver ({first['d']['W1'] * 1e6:.2f} µm in {first['d']['ng1']} fingers) and {m2.name} load ({first['d']['W2'] * 1e6:.2f} µm in {first['d']['ng2']} fingers) "
               f"at ID = {eng(ID, 'A')}, output at VDD/2; K from the simulator's own VDsat (vdss) and STH. Noise: the idid and igig sources of both devices at 1 GHz.")
    rep.table(
        ["Case", "(gm/ID)2 design", "(gm/ID)2 ngspice", "VDsat1 ngspice (V)", "VDsat1 tables (V)", "VDsat2 ngspice (V)", "VDsat2 tables (V)", "Swing ngspice (V)",
         "VDD - VDsat1 - VDsat2 (V)", "Noise ngspice (nV²/Hz)", "Noise eq. 4.9 (nV²/Hz)", "K ngspice (V²)", "K tables (V²)"],
        table, caption="The load at its maximum, at 3.5 and 20 S/A, and the other arrangement at its maximum.", digits=3)
    ratio = {tag: s_["K"] / first["K"] for tag, s_ in sims.items()}
    ratio_lookup = {tag: s_["k_lookup"] / first["k_lookup"] for tag, s_ in sims.items()}
    dr = lambda s_, mos: s_["K"] / (s_["sth1"] / (4 * KB * mos.TEMP * s_["gm1"]))
    rep.text(f"""
        The maximum is confirmed in ngspice: K relative to that of the maximum is {ratio['low']:.2f} at 3.5 S/A and {ratio['high']:.2f} at 20 S/A, and
        {ratio_lookup['low']:.2f} and {ratio_lookup['high']:.2f} from the tables. The noise analysis agrees with eq. (4.9): the thermal noise of the two devices referred to the input is
        {first['S_noise'] / ((first['sth1'] + first['sth2']) / first['gm1'] ** 2):.3f} times the value from the operating point. The swing found with a DC sweep (both devices in saturation) is
        {100 * (first['swing'] / first['k_sat'] - 1):+.1f} % from VDD - VDsat1 - VDsat2: VDsat moves a little as the output moves. The dynamic range at equal current, K/gamma1, is
        {dr(sim_other, other['m1']):.3f} V² for the other arrangement and {dr(first, m1):.3f} V² for this one in ngspice
        ({100 * (dr(sim_other, other['m1']) / dr(first, m1) - 1):+.1f} %; the tables: {100 * (other['dr'] / c['dr'] - 1):+.1f} %).
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The book assumes gamma_p = gamma_n; in this process the p-channel device has gamma = {b['gamma2']:.2f} against {b['gamma1']:.2f} at gm/ID of 7 to 10 S/A,
        so the optimum load gm/ID is {b['g2']:.1f} S/A instead of {book_g2:.1f} S/A, and K is {b['K'] / np.nanmax(k_book(1.2, G1, G2)):.2f} of the book's value (the VDsat of the
        devices, {b['vdsat1']:.2f} and {b['vdsat2']:.2f} V, are below 2/(gm/ID)). The conclusion is the book's: the load is biased in moderate inversion, and the
        maximum is shallow ((gm/ID)2 from {lo:.1f} to {hi:.1f} S/A stays within 10 % of it).
    """)

    for key, unit in (("g2", "S/A"), ("K", "V^2"), ("vdsat1", "V"), ("vdsat2", "V")):
        rep.value(key, c[key], unit)
    rep.value("K_ngspice", first["K"], "V^2")
    rep.value("device_driver", c["m1"].name)
    rep.value("device_load", c["m2"].name)
    rep.summary(
        f"Active-load stage: gm/ID of the load for maximum dynamic range, (gm/ID)1 = {G1:g} S/A, VDD = 1.2 V",
        f"{c['m1'].name} driver + {c['m2'].name} load, (gm/ID)2 = {c['g2']:.1f} S/A (book: about 10); K = {first['K']:.3f} V² in ngspice, "
        f"{100 * (first['K'] / c['K'] - 1):+.1f} % from the tables",
        devices=[c["m1"].name, c["m2"].name],
    )
    rep.save()


if __name__ == "__main__":
    main()
