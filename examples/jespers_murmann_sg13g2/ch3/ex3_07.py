"""Example 3.7: iterative sizing to account for self-loading.

Book: repeat the minimum-current design of Example 3.3 (CL = 1 pF, fu = 1 GHz) with the drain capacitance Cdd of the transistor included in the
load: size for gm = 2π·fu·(CL + Cdd) with the Cdd of the width found in the step before, and iterate (five steps). (65 nm: ID rises from 302.7 µA to 324.0 µA
at the second step and 325.6 µA at the third, a total of 7.60 %; W from 114.2 to 122.8 µm; the scale factor S of (3.10) is 1.076.)
"""

import numpy as np

from _igs_tradeoff import COLORS, SHORT, devices, simulate_igs, size_igs, size_with_cdd
from bookkit import Report, eng, figure, tech
from ex3_03 import CL, FO, FT, FU, study

ITERATIONS = 5


def main():
    gm0 = 2 * np.pi * FU * CL
    rep = Report("3.7", "Iterative sizing to account for self-loading", pages="141-144")
    rep.text(f"""
        Book: in Example 3.3 the unity-gain frequency of the sized stage came out 3 to 7 % low, because the drain capacitance Cdd (the junction of the drain plus the gate-drain overlap and fringe capacitance) adds
        to CL and the sizing ignored it. The cure of Section 3.1.7 keeps gm/ID and L of the design and sizes for gm = 2π·fu·(CL + Cdd) where Cdd is that of the width found before; started from Cdd = 0 and iterated
        ({ITERATIONS} steps). In the minimum-current design of Example 3.3 of the 65 nm process the current rises from 302.7 µA to 324.0 µA, 325.6 µA, and 7.60 % in all, the width from 114.2 to 122.8 µm. The closed form (3.10), S = 1/(1 - Cdd1/CL),
        predicts the same factor, 1.076.
    """)

    mos_all = devices()
    studies = {n: study(m, gm0) for n, m in mos_all.items()}
    feas = [n for n, s in studies.items() if s["feasible"]]

    rep.heading("Device choice")
    hist = {}
    for n in feas:
        s = studies[n]["j"]
        hist[n] = size_with_cdd(mos_all[n], s["g"], s["L"], gm0, CL, iterations=ITERATIONS)
    final = {n: hist[n][-1] for n in feas}
    chosen = min((n for n in feas if mos_all[n].family == "lv"), key=lambda n: final[n]["ID"])  # 1.2 V supply: LV devices only
    rows = {}
    for n in feas:
        s = studies[n]["j"]
        h = hist[n]
        r1 = h[0]["cdd"] / CL
        rows[n] = {
            "VDS (V)": mos_all[n].vdd / 2, "gm/ID (S/A)": s["g"], "L (µm)": s["L"] * 1e6,
            "ID without Cdd (µA)": h[0]["ID"] * 1e6, "Cdd1/CL": r1, "S = 1/(1 - Cdd1/CL)": 1 / (1 - r1),
            f"ID after {ITERATIONS} steps (µA)": final[n]["ID"] * 1e6, "W after (µm)": final[n]["W"] * 1e6,
            "verdict": "least current with Cdd" if n == chosen else "",
        }
    n_unreached = [n for n in studies if not studies[n]["feasible"]]
    for n in n_unreached:
        rows[n] = {k: float("nan") for k in next(iter(rows.values())) if k != "verdict"}
        rows[n]["verdict"] = f"fT = {FT / 1e9:g} GHz not reached"
    for n in rows:  # the book's supply is 1.2 V: an HV device is information only
        if tech.DEVICES[n][0] == "hv":
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    rep.candidates(rows, chosen, caption=f"Each device at its minimum-current point of Example 3.3 (fT = {FT / 1e9:g} GHz), recomputed here, then iterated: the current that gives fu = {eng(FU, 'Hz')} into CL plus its own Cdd. VDS = half the supply.")
    mos = mos_all[chosen]
    s0 = studies[chosen]["j"]
    rep.text(f"""
        The minimum-current design of Example 3.3 is {chosen}, gm/ID = {s0['g']:.1f} S/A and L = {s0['L'] * 1e6:.2f} µm; the correction multiplies every device's current by its S, which is
        {', '.join(f"{1 / (1 - hist[n][0]['cdd'] / CL):.3f} ({n})" for n in feas)}. {'The ranking by current is the one of Example 3.3: ' + chosen + ' still needs the least.' if chosen == min(feas, key=lambda n: studies[n]['j']['ID']) else 'The ranking changes against Example 3.3.'}
    """)

    rep.heading("Design")
    h = hist[chosen]
    rows_it = [[k + 1, x["gm"] * 1e3, x["ID"] * 1e6, x["W"] * 1e6, x["cdd"] * 1e15, 100 * (x["ID"] / h[0]["ID"] - 1)] for k, x in enumerate(h)]
    rep.table(["Iteration", "gm (mS)", "ID (µA)", "W (µm)", "Cdd of the width (fF)", "ID against step 1 (%)"], rows_it,
              caption=f"{chosen}: the iterative sizing; step 1 is the design without Cdd.")
    s_closed = 1 / (1 - h[0]["cdd"] / CL)
    rep.text(f"""
        The current goes from {eng(h[0]['ID'], 'A')} to {eng(h[1]['ID'], 'A')} at step 2 and {eng(h[2]['ID'], 'A')} at step 3, and {100 * (h[-1]['ID'] / h[0]['ID'] - 1):.2f} % in all after {ITERATIONS} steps; the width from {h[0]['W'] * 1e6:.1f} to {h[-1]['W'] * 1e6:.1f} µm.
        The closed form (3.10) with Cdd1 = {eng(h[0]['cdd'], 'F')} gives S = {s_closed:.4f}, i.e. {100 * (s_closed - 1):.2f} %: the iteration {'agrees with it' if abs(h[-1]['ID'] / h[0]['ID'] / s_closed - 1) < 1e-3 else 'is still converging to it'}
        (the {ITERATIONS}th step differs from S by {abs(h[-1]['ID'] / h[0]['ID'] / s_closed - 1) * 100:.3f} %), as the book states.
    """)
    fig, ax = figure()
    for n in feas:
        ax.plot(range(1, ITERATIONS + 1), [x["ID"] * 1e6 for x in hist[n]], "o-", color=COLORS[n], markerfacecolor="none", label=n)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("ID (µA)")
    ax.set_xticks(range(1, ITERATIONS + 1))
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    rep.figure(fig, "fig3_22", "Progression of the drain current as the drain capacitance is factored in (minimum-current design of Example 3.3), for each device that reaches fT = 10 GHz: the book's Figure 3.22.")

    rep.heading("ngspice check")
    designs = {"without Cdd (Example 3.3)": h[0], f"iterated, {ITERATIONS} steps": h[-1], "closed form (3.10)": dict(ID=h[0]["ID"] * s_closed, W=h[0]["W"] * s_closed, gm=gm0 * s_closed)}
    sims = {}
    for k, (name, x) in enumerate(designs.items()):
        sims[name] = simulate_igs(f"ex3_07_d{k + 1}", mos, x["W"], s0["L"], x["ID"], CL, vgs=s0["VGS"])
    rep.table(["Design", "ID (µA)", "W (µm)", "gain, ngspice", "fu, ngspice (MHz)", "error against 1 GHz (%)", "Cdd, ngspice (fF)", "Cdd/CL, ngspice (%)"],
              [[k, x["ID"] * 1e6, x["W"] * 1e6, sims[k]["av0"], sims[k]["fu"] / 1e6, 100 * (sims[k]["fu"] / FU - 1), sims[k]["m1_cdd"] * 1e15, 100 * sims[k]["m1_cdd"] / CL] for k, x in designs.items()],
              caption=f"The three sizings of {chosen} in ngspice (gm/ID = {s0['g']:.2f} S/A and L = {eng(s0['L'], 'm')} in all three).")
    it_sim = sims[f"iterated, {ITERATIONS} steps"]
    base_sim = sims["without Cdd (Example 3.3)"]
    xi = designs[f"iterated, {ITERATIONS} steps"]
    rep.compare([
        ("ID (µA)", xi["ID"] * 1e6, it_sim["m1_id"] * 1e6),
        ("gm/ID (S/A)", s0["g"], it_sim["m1_gm"] / it_sim["m1_id"]),
        ("gm (mS)", xi["gm"] * 1e3, it_sim["m1_gm"] * 1e3),
        ("abs(Av0), AC analysis", s0["gain"], it_sim["av0"]),
        ("Cdd (fF)", xi["cdd"] * 1e15, it_sim["m1_cdd"] * 1e15),
        ("fu (GHz)", FU / 1e9, it_sim["fu"] / 1e9),
    ], caption=f"The iterated design, lookup against ngspice (W = {xi['W'] * 1e6:.2f} µm in {mos.fingers(xi['W'])} fingers, L = {eng(s0['L'], 'm')}).")
    rep.text(f"""
        Without the correction fu is {100 * (base_sim['fu'] / FU - 1):+.1f} % from the target; with it {100 * (it_sim['fu'] / FU - 1):+.1f} % (closed form: {100 * (sims['closed form (3.10)']['fu'] / FU - 1):+.1f} %).
        What is left is the difference of Cdd in ngspice ({eng(it_sim['m1_cdd'], 'F')}) from the tables' ({eng(xi['cdd'], 'F')}). The correction costs
        {100 * (xi['ID'] / h[0]['ID'] - 1):.1f} % in current and width, and the gain is unchanged ({base_sim['av0']:.2f} against {it_sim['av0']:.2f}), since gm/ID, L and VDS are.
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        The design of Example 3.3 (ii) is the IHP one ({chosen}: gm/ID = {s0['g']:.1f} S/A at L = {s0['L'] * 1e6:.2f} µm instead of the book's 20.76 S/A at 70 nm), so Cdd/CL is {100 * h[0]['cdd'] / CL:.1f} % instead of 7.1 % and
        the rise of the current {100 * (h[-1]['ID'] / h[0]['ID'] - 1):.1f} % instead of 7.60 %. The iteration converges as fast as the book's (the third step is within {abs(h[2]['ID'] / h[-1]['ID'] - 1) * 100:.2f} % of the fifth) and equals the closed form (3.10). The extrinsic
        capacitance is the table's CDD (junction of the drain, gate-drain overlap and fringe): in ngspice it is the same set of PSP capacitances of the instance, with the finger geometry of the sized width.
    """)

    for key, unit in (("ID", "A"), ("W", "m"), ("gm", "S")):
        rep.value(f"{key}_iterated", h[-1][key], unit)
        rep.value(f"{key}_initial", h[0][key], unit)
    rep.value("S", s_closed)
    rep.value("device", chosen)
    rep.value("fu_ngspice", it_sim["fu"], "Hz")
    rep.summary(
        f"Self-loading correction of the minimum-current IGS (fu = {eng(FU, 'Hz')} into {eng(CL, 'F')})",
        f"{SHORT[chosen]}: ID {eng(h[0]['ID'], 'A')} → {eng(h[-1]['ID'], 'A')} ({100 * (h[-1]['ID'] / h[0]['ID'] - 1):.1f} %), W = {h[-1]['W'] * 1e6:.0f} µm, fu {100 * (base_sim['fu'] / FU - 1):+.1f} % → {100 * (it_sim['fu'] / FU - 1):+.1f} % in ngspice",
    )
    rep.save()


if __name__ == "__main__":
    main()
