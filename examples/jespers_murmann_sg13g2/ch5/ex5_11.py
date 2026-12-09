"""Example 5.11: design of a charge amplifier with corner awareness.

Book: redo Examples 5.7 and 5.8 so that the specification (fc = 3 GHz, 50 pA/rtHz at fc, CS = 1 pF,
CFtot/C1 = 3, L = 100 nm, constant bias current) holds in the slow/hot (125 C), nominal (27 C) and
fast/cold (-40 C) conditions, by sizing with the nominal tables for a "pre-distorted" bandwidth target and
checking all three conditions in SPICE. (65 nm: gm falls by about 30 % at slow/hot, so the bandwidth target is
raised to 4.2 GHz; the optimum is at 20.5 S/A with fT = 9.08 GHz and the design needs ID = 1.17 mA, W = 395 um,
CF = 1.3 pF, CB = 347 fF; SPICE gives fc = 3.19 / 4.37 / 5.74 GHz and 46.8 / 35.4 / 27.7 pA/rtHz.)
"""

import numpy as np

from bookkit import Report, eng, figure, tech

import _chargeamp as ca

L = 0.13e-6  # the shortest channel in place of the book's 100 nm
RF_CELLS = 25  # parallel cells of the RF layout in the candidate comparison
TIE = 0.03  # currents within this fraction of the least count as equal; the lowest worst-case noise decides among them
NOMINAL = ca.NOMINAL
CONDITIONS = ca.CONDITIONS  # slow/hot, nominal, fast/cold
ALL_CORNERS = [(c, t) for c in ("tt", "ss", "ff", "sf", "fs") for t in (-40, 27, 125)]
# The book's numbers for its 65 nm process (pages 307 to 310)
BOOK = dict(margin=1 / 0.7, fc_nominal=4.2e9, gm_id=20.5, fT=9.08e9, ID=1.17e-3, ID_58=1.09e-3, W=395e-6, W_58=495e-6, cf=1.3e-12, cf_58=2.3e-12,
            cb=347e-15, cb_58=658e-15,
            fc={"slow/hot": 3.19e9, "nominal": 4.37e9, "fast/cold": 5.74e9}, fc_dev={"slow/hot": -27, "nominal": 0, "fast/cold": 31},
            noise={"slow/hot": 46.8e-12, "nominal": 35.4e-12, "fast/cold": 27.7e-12}, noise_dev={"slow/hot": 32, "nominal": 0, "fast/cold": -21})


def percent(new, old):
    return 100 * (new / old - 1)


def simulate(prefix, mos, d, corners, cells=1):
    """Figure 5.33 at the given (corner, temperature) pairs: {key: (Result, measurement)}."""
    return ca.run_corners(prefix, mos, d, corners, cells=cells)


def worst(runs):
    """The lowest bandwidth and the highest noise at 3 GHz over a set of runs."""
    return min(m["fc"] for _, m in runs.values()), max(m["noise"] for _, m in runs.values())


def meets(runs):
    fc, noise = worst(runs)
    return fc >= ca.FC and noise <= ca.NOISE


def constant_id_curves(name, length):
    """gm/ID and fT against the current density ID/W at VDS = half the supply, in the three conditions (the tables of one
    condition at a time are in memory)."""
    out = {}
    for label, key in CONDITIONS.items():
        mos = tech.device(name) if key == NOMINAL else tech.Mos(name, *key)
        grid = mos.VGS[(mos.VGS > 0.1) & (mos.VGS < mos.vdd)]
        jd = np.asarray(mos.lookup("ID_W", VGS=grid, L=length), dtype=float)
        g = np.asarray(mos.lookup("GM_ID", VGS=grid, L=length), dtype=float)
        ft = np.asarray(mos.lookup("GM_CGG", VGS=grid, L=length), dtype=float) / (2 * np.pi)
        good = np.isfinite(jd) & np.isfinite(g) & np.isfinite(ft) & (jd > 0)
        order = np.argsort(jd[good])
        out[label] = (jd[good][order], g[good][order], ft[good][order])
        del mos
        tech._table.cache_clear()
    return out


def at_jd(curves, label, jd, column):
    x, g, ft = curves[label][:3]
    y = g if column == "gm_id" else ft
    return float(np.interp(np.log(jd), np.log(x), y))


def main():
    rep = Report("5.11", "Design of a charge amplifier with corner awareness", pages="307-310")
    spec = f"fc = {eng(ca.FC, 'Hz')}, {eng(ca.NOISE, 'A')}/rtHz at fc, CS = {eng(ca.CS, 'F')}, CFtot/C1 = {ca.FO:g}"
    rep.text(f"""
        Book: Examples 5.7 and 5.8 are repeated so that the specification ({spec}; constant bias current; L = 100 nm) holds across process corners, which the book tests in
        three conditions: a slow, hot one (125 °C), the nominal one (27 °C) and a fast, cold one (-40 °C). The sizing keeps the nominal tables and the targets are "pre-distorted": at constant current gm, and
        with it the bandwidth, falls by about 30 % in the slow/hot corner, so the bandwidth target is raised by 1/0.7 = {BOOK['margin']:.1f} to {eng(BOOK['fc_nominal'], 'Hz')}. The
        optimum is then at gm/ID = {BOOK['gm_id']} S/A (fT = {eng(BOOK['fT'], 'Hz')}) and the sizes of Figure 5.40 follow: ID = {eng(BOOK['ID'], 'A')} (Example 5.8: {eng(BOOK['ID_58'], 'A')}),
        W = {BOOK['W'] * 1e6:.0f} µm ({BOOK['W_58'] * 1e6:.0f} µm), CF = {eng(BOOK['cf'], 'F')} ({eng(BOOK['cf_58'], 'F')}), CB = {eng(BOOK['cb'], 'F')} ({eng(BOOK['cb_58'], 'F')}). SPICE gives (Table 5.16)
        fc = {eng(BOOK['fc']['slow/hot'], 'Hz')}, {eng(BOOK['fc']['nominal'], 'Hz')}, {eng(BOOK['fc']['fast/cold'], 'Hz')} and
        {BOOK['noise']['slow/hot'] * 1e12:.1f}, {BOOK['noise']['nominal'] * 1e12:.1f}, {BOOK['noise']['fast/cold'] * 1e12:.1f} pA/rtHz at 3 GHz in the three conditions.
    """)

    # --- corner data and designs of every candidate ---------------------------------------------------------------
    cands = {}
    for i, (name, length) in enumerate(ca.CANDIDATES):
        key = ca.label(name, length)
        mos = tech.device(name)
        curves = ca.corner_curves(name, length)
        d, history, pred = ca.predistorted_design(mos, length, curves, NOMINAL, with_noise_margin=True)
        c = dict(name=name, mos=mos, L=length, curves=curves, design=d, history=history, pred=pred, flags=[], runs=None)
        if mos.family == "hv":
            c["flags"].append(f"needs a {mos.vdd:g} V supply")
        if d is None:
            c["flags"].append("no inversion level reaches the bandwidth with a buildable buffer")
        else:
            c["flags"] += ca.problems(d)
            if d["cb"] > 0:
                c["runs"] = simulate(f"ex5_11_cand{i}", mos, d, list(CONDITIONS.values()), cells=RF_CELLS if mos.rfmode else 1)
        cands[key] = c

    def misses(c):
        if c["runs"] is None:
            return []
        fc, noise = worst(c["runs"])
        return ([f"ngspice: {fc / 1e9:.2f} GHz < {ca.FC / 1e9:g} at slow/hot"] if fc < ca.FC else []) + \
               ([f"ngspice: {noise * 1e12:.1f} pA/rtHz > {ca.NOISE * 1e12:g}"] if noise > ca.NOISE else [])

    usable = [k for k, c in cands.items() if c["design"] is not None and not c["flags"] and not misses(c)]
    least_all = min(cands[k]["design"]["ID"] for k in usable)
    tied = [k for k in usable if cands[k]["design"]["ID"] <= (1 + TIE) * least_all]
    chosen_key = min(tied, key=lambda k: (worst(cands[k]["runs"])[1], cands[k]["design"]["ID"]))
    chosen = cands[chosen_key]
    name, mos, d, curves, history, pred = chosen["name"], chosen["mos"], chosen["design"], chosen["curves"], chosen["history"], chosen["pred"]
    least = d["ID"]

    rep.heading("Device choice")
    rows = {}
    for key, c in cands.items():
        dd = c["design"]
        ok = dd is not None and np.isfinite(dd["ID"])
        verdict = [] if key == chosen_key or not ok else [f"{dd['ID'] / least:.2f}x the current" + (" (a tie)" if key in tied else "")]
        verdict += c["flags"] + misses(c)
        fc_w, noise_w = worst(c["runs"]) if c["runs"] else (None, None)
        rows[key] = {
            "gm/ID (S/A)": dd["gm_id"] if ok else None, "ID (mA)": dd["ID"] * 1e3 if ok else None, "W (µm)": dd["W"] * 1e6 if ok else None,
            "CF (pF)": dd["cf"] * 1e12 if ok else None, "CB (fF)": dd["cb"] * 1e15 if ok else None, "CF/CB": dd["buffer_fo"] if ok else None,
            "bandwidth target at 27 °C (GHz)": c["history"][-1]["fc_nom"] / 1e9 if ok and c["history"] else None,
            "fc, slow/hot, ngspice (GHz)": fc_w / 1e9 if c["runs"] else None, "noise at 3 GHz, slow/hot, ngspice (pA/rtHz)": noise_w * 1e12 if c["runs"] else None,
            "verdict": "; ".join(verdict),
        }
    rep.candidates(rows, chosen_key, caption=(
        "Every device sized with the corner-aware flow of this example (nominal tables, pre-distorted targets, constant current) and simulated in the three conditions as sized "
        f"(the RF variants as {RF_CELLS} parallel cells; none is simulated where CB would be negative). The worst of the three conditions is listed. The 3.3 V devices are at "
        f"VDS = {tech.device('sg13_hv_nmos').vds_default:g} V, half their supply."), digits=3)
    pm = cands[ca.label("sg13_lv_pmos", 0.13e-6)]
    cands[ca.label("sg13_hv_nmos", 0.45e-6)]
    rf = cands[ca.label("sg13_lv_rf_nmos", 0.13e-6)]
    long_l = cands[ca.label("sg13_lv_nmos", 0.2e-6)]
    rf_fc, rf_noise = worst(rf["runs"])
    pm_note = ("ruled out (" + "; ".join(pm["flags"] + misses(pm)) + ")") if pm["flags"] or misses(pm) else \
        f"needs {pm['design']['ID'] / least:.2f} times the current at W = {pm['design']['W'] * 1e6:.0f} µm, with gm/ID = {pm['design']['gm_id']:.1f} S/A and a worst-case noise of {worst(pm['runs'])[1] * 1e12:.1f} pA/rtHz"
    rep.text(f"""
        The criterion is the least drain current with both targets met in all three conditions, as simulated; currents within {100 * TIE:.0f} % of the least ({eng(least_all, 'A')}) count as equal, and among
        those the design with the lowest worst-case noise is taken: {', '.join(tied)}. {chosen_key} is the choice, at {eng(least, 'A')} and {worst(chosen['runs'])[1] * 1e12:.1f} pA/rtHz in the worst condition.
        The p-channel device {pm_note}. The same n-channel device at L = {long_l['L'] * 1e6:g} µm needs {long_l['design']['ID'] / least:.2f} times the current. The RF n-channel variant needs
        {rf['design']['ID'] / least:.2f} times the current with the gate resistance of its {RF_CELLS}-cell layout and reaches {eng(rf_fc, 'Hz')} and {rf_noise * 1e12:.1f} pA/rtHz in the worst condition; the standard model
        has no gate resistance, so its simulation is the best case and the layout must keep that resistance small (Example 5.8). The 3.3 V devices need a 3.3 V supply and are listed for information.
        All the LV designs end at the buffer's fan-out limit CF/CB = {ca.FO_BUFFER_MAX:g}, which is what bounds the current from below in this flow, so the devices differ little.
        L = {L * 1e6:g} µm is the length nearest to the book's 100 nm.
    """)

    # --- design ---------------------------------------------------------------------------------------------
    rep.heading("Design")
    d58, g58 = ca.design_near_optimum(mos, L)
    jd58 = d58["JD"]
    cid = constant_id_curves(name, L)
    labels = list(CONDITIONS)
    jd_grid = np.geomspace(0.3, 80, 200)
    fig, ax = figure(2, 2, size=(8.0, 6.0))
    colors = {"slow/hot": "C3", "nominal": "k", "fast/cold": "C0"}
    for label in labels:
        gy = np.array([at_jd(cid, label, j, "gm_id") for j in jd_grid])
        fy = np.array([at_jd(cid, label, j, "ft") for j in jd_grid])
        if label == "nominal":
            nom_g, nom_f = gy, fy
        cid[label] = (*cid[label], gy, fy)
    for label in labels:
        gy, fy = cid[label][3], cid[label][4]
        lw = 2.2 if label == "nominal" else 1.2
        ax[0][0].semilogx(jd_grid, gy, color=colors[label], lw=lw, label=label)
        ax[0][1].semilogx(jd_grid, fy / 1e9, color=colors[label], lw=lw, label=label)
        if label != "nominal":
            ax[1][0].semilogx(jd_grid, 100 * (gy / nom_g - 1), color=colors[label], lw=lw, label=label)
            ax[1][1].semilogx(jd_grid, 100 * (fy / nom_f - 1), color=colors[label], lw=lw, label=label)
    for a in ax.ravel():
        a.axvline(jd58, color="gray", linestyle=":", linewidth=1)
        a.set_xlabel("Current density ID/W (A/m)")
    ax[0][0].set_ylabel("gm/ID (S/A)")
    ax[0][1].set_ylabel("fT (GHz)")
    ax[1][0].set_ylabel("Difference of gm/ID from nominal (%)")
    ax[1][1].set_ylabel("Difference of fT from nominal (%)")
    ax[0][0].legend()
    rep.figure(fig, "corners", f"{name} at L = {L * 1e6:g} µm and VDS = {mos.vdd / 2:g} V with the current held constant, in the three conditions: gm/ID (a) and fT (b) against the current "
                               "density, and their percentage differences from the nominal condition (c, d). The dotted line is the current density of the Example 5.8 design "
                               "(the counterpart of the book's Figures 5.36 and 5.38).")
    d_g = {label: at_jd(cid, label, jd58, "gm_id") / at_jd(cid, "nominal", jd58, "gm_id") - 1 for label in labels}
    d_f = {label: at_jd(cid, label, jd58, "ft") / at_jd(cid, "nominal", jd58, "ft") - 1 for label in labels}
    rep.text(f"""
        The margin comes from the corner variation of the device at constant current (the book's Section 5.6.2). At the current density of the Example 5.8 design
        (ID/W = {jd58:.2f} A/m, gm/ID = {d58['gm_id']:.1f} S/A) gm/ID, and with it gm, changes by {100 * d_g['fast/cold']:+.1f} % at fast/cold and {100 * d_g['slow/hot']:+.1f} % at slow/hot, and fT
        by {100 * d_f['fast/cold']:+.1f} % and {100 * d_f['slow/hot']:+.1f} %. The book finds about 30 % for its 65 nm device. The bandwidth margin to ask for is {1 / (1 + d_g['slow/hot']):.2f}
        (book {BOOK['margin']:.1f}).
    """)

    # the three designs
    d_a, hist_a, pred_a = ca.predistorted_design(mos, L, curves, NOMINAL, with_noise_margin=False)
    rep.table(
        ["Pass", "bandwidth target at 27 °C (GHz)", "noise target at its bandwidth (pA/rtHz)", "gm/ID (S/A)", "K optimum at (S/A)", "ID (mA)", "bandwidth loss, worst corner", "noise increase, worst corner"],
        [[i + 1, h["fc_nom"] / 1e9, h["noise_nom"] * 1e12, h["gm_id"], h["gm_id_optimum"], h["ID"] * 1e3, h["bandwidth_loss"], h["noise_gain"]] for i, h in enumerate(history)],
        caption="The pre-distortion loop (Section 5.6.3): each pass sizes with the nominal tables, then evaluates (5.23) and (5.24) for the design's current in the slow/hot and fast/cold tables; "
                "the next pass raises the bandwidth target by the worst bandwidth loss and lowers the noise target by the worst noise increase. The losses depend on the design, so the "
                "passes converge to a fixed point.",
        digits=4)
    bw_loss, n_gain = history[-1]["bandwidth_loss"], history[-1]["noise_gain"]

    # simulations of the three designs in the three conditions
    sims = {
        "Example 5.8 (no margin)": (d58, simulate("ex5_11_naive", mos, d58, list(CONDITIONS.values()))),
        "book's recipe, bandwidth margin only": (d_a, simulate("ex5_11_bw", mos, d_a, list(CONDITIONS.values()))),
        "this design, bandwidth and noise margin": (d, chosen["runs"]),
    }
    ng = mos.fingers(d["W"])
    table_rows = []
    for key, (dd, runs) in sims.items():
        fc_w, noise_w = worst(runs)
        table_rows.append([key, dd["gm_id"], dd["ID"] * 1e3, dd["W"] * 1e6, dd["cf"] * 1e12, dd["cb"] * 1e15, fc_w / 1e9, noise_w * 1e12,
                           "yes" if fc_w >= ca.FC and noise_w <= ca.NOISE else "no"])
    rep.table(["Design", "gm/ID (S/A)", "ID (mA)", "W (µm)", "CF (pF)", "CB (fF)", "lowest fc, ngspice (GHz)", "highest noise at 3 GHz, ngspice (pA/rtHz)", "meets the specification in all three conditions"],
              [["Book, Example 5.8 (65 nm)", 21.9, BOOK["ID_58"] * 1e3, BOOK["W_58"] * 1e6, BOOK["cf_58"] * 1e12, BOOK["cb_58"] * 1e15, None, None, None],
               ["Book, this example (65 nm)", BOOK["gm_id"], BOOK["ID"] * 1e3, BOOK["W"] * 1e6, BOOK["cf"] * 1e12, BOOK["cb"] * 1e15, BOOK["fc"]["slow/hot"] / 1e9, BOOK["noise"]["slow/hot"] * 1e12, "yes"],
               *table_rows],
              caption=f"The three IHP designs, {name} at L = {L * 1e6:g} µm (the book's own rows above them), simulated in the three conditions. Fig. 5.40 of the book annotates these sizes "
                      f"on its schematic. {ng} fingers for the chosen W = {d['W'] * 1e6:.1f} µm.", digits=4)
    fc_a, noise_a = worst(sims["book's recipe, bandwidth margin only"][1])
    fc_n, noise_n = worst(sims["Example 5.8 (no margin)"][1])
    rep.text(f"""
        Sized for the nominal condition alone (Example 5.8) the amplifier keeps its bandwidth (lowest fc {eng(fc_n, 'Hz')}) but its noise at 3 GHz rises to {noise_n * 1e12:.1f} pA/rtHz at slow/hot, above the
        {ca.NOISE * 1e12:g} pA/rtHz asked. The book's recipe, a higher bandwidth target alone ({eng(hist_a[-1]['fc_nom'], 'Hz')}, margin {1 / hist_a[-1]['bandwidth_loss']:.2f}), still leaves {noise_a * 1e12:.1f} pA/rtHz
        in that condition, because the margin the corner spread of IHP's device calls for is smaller than the book's 1.4, which carried the noise with it (the book's noise target is the same {ca.NOISE * 1e12:g} pA/rtHz at the raised
        bandwidth, i.e. {ca.NOISE * 1e12 * ca.FC / BOOK['fc_nominal']:.0f} pA/rtHz at 3 GHz). The noise is therefore pre-distorted as well: the target is lowered by the worst noise increase ({n_gain:.2f}), which in this
        framework shrinks CF (the noise follows the input capacitance CS + CF, (5.25)): CF = {eng(d['cf'], 'F')} against {eng(d58['cf'], 'F')} for Example 5.8. The design takes {eng(d['ID'], 'A')} against
        {eng(d58['ID'], 'A')} for Example 5.8 ({percent(d['ID'], d58['ID']):+.0f} %), with the buffer fan-out CF/CB = {d['buffer_fo']:.2f} near the limit of {ca.FO_BUFFER_MAX:g}. The inversion level is {d['gm_id']:.1f} S/A, the nearest buildable one to the K optimum of {history[-1]['gm_id_optimum']:.1f} S/A for the raised bandwidth
        (book: {BOOK['gm_id']} S/A).
    """)

    # --- ngspice ---------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    sim_runs = chosen["runs"]
    rep.text("""
        The netlist is the one of Example 5.8 (Figure 5.33), run with the corner's model library and temperature. The bias resistor makes VDS = VGS; the current source is the same in every condition.
    """)
    nominal_run = sim_runs[NOMINAL][1]
    rows = []
    for label, key in CONDITIONS.items():
        sim, m = sim_runs[key]
        rows.append([label, f"{key[0]}, {key[1]} °C", m["fc"] / 1e9, percent(m["fc"], nominal_run["fc"]), m["noise"] * 1e12, percent(m["noise"], nominal_run["noise"]),
                     sim["m1_gm"] * 1e3, percent(sim["m1_gm"], sim_runs[NOMINAL][0]["m1_gm"])])
    book_rows = [[f"Book: {label}", "", BOOK["fc"][label] / 1e9, BOOK["fc_dev"][label], BOOK["noise"][label] * 1e12, BOOK["noise_dev"][label], None, None] for label in labels]
    rep.table(["Condition", "corner, temperature", "fc (GHz)", "fc deviation (%)", "noise at 3 GHz (pA/rtHz)", "noise deviation (%)", "gm (mS)", "gm deviation (%)"],
              [*rows, *book_rows], caption="The counterpart of the book's Table 5.16 for the chosen design (and, below it, the book's values).", digits=4)
    compare_rows = []
    for label, key in CONDITIONS.items():
        sim, m = sim_runs[key]
        p = pred[key]["p"]
        gain2, noise2 = ca.small_signal(m["f"], p, d)
        _, fc2 = ca.bandwidth_of(m["f"], gain2)
        compare_rows += [
            (f"{label}: gm (mS)", p["gm"] * 1e3, sim["m1_gm"] * 1e3),
            (f"{label}: gm over its nominal value", pred[key]["gm_ratio"] if key != NOMINAL else None, sim["m1_gm"] / sim_runs[NOMINAL][0]["m1_gm"] if key != NOMINAL else None),
            (f"{label}: fc over its nominal value, (5.23) with the tables", pred[key]["fc_ratio"] if key != NOMINAL else None, m["fc"] / nominal_run["fc"] if key != NOMINAL else None),
            (f"{label}: noise over its nominal value, (5.24) with the tables", pred[key]["noise_ratio"] if key != NOMINAL else None, m["noise"] / nominal_run["noise"] if key != NOMINAL else None),
            (f"{label}: noise at 3 GHz, (5.24) with the tables (pA/rtHz)", pred[key]["noise"] * 1e12, m["noise"] * 1e12),
            (f"{label}: fc, (5.23) with the tables (GHz)", pred[key]["fc"] / 1e9, m["fc"] / 1e9),
            (f"{label}: fc, two-node model with the tables (GHz)", fc2 / 1e9, m["fc"] / 1e9),
        ]
    rep.compare([row if row[1] is not None else (row[0], None, None) for row in compare_rows],
                caption="The tables' predictions at each condition against ngspice; the ratios to the nominal condition are what the pre-distortion is based on. 'Two-node model' is the exact analysis of "
                        "Example 5.8, which keeps the feed-forward through Cgd, gds and the loading of the drain by Cgd.", digits=4)
    fc_formula_dev = {label: percent(sim_runs[key][1]["fc"], pred[key]["fc"]) for label, key in CONDITIONS.items()}
    rep.text(f"""
        The pre-distortion rests on the ratios of gm, fc and noise to their nominal values, and these the tables predict well: the ratios of fc and of the noise follow the simulation within {max(abs(percent(m_['fc'] / nominal_run['fc'], pred[k]['fc_ratio'])) for k, (s_, m_) in sim_runs.items() if k != NOMINAL):.1f} % and {max(abs(percent(m_['noise'] / nominal_run['noise'], pred[k]['noise_ratio'])) for k, (s_, m_) in sim_runs.items() if k != NOMINAL):.1f} %
        (the ratio rows), gm to within {max(abs(percent(sim_runs[k][0]['m1_gm'], pred[k]['p']['gm'])) for k in CONDITIONS.values()):.1f} %. The absolute bandwidth does not: (5.23) gives
        {eng(pred[NOMINAL]['fc'], 'Hz')} at 27 °C where ngspice gives {eng(nominal_run['fc'], 'Hz')} ({fc_formula_dev['nominal']:+.0f} %), the same shortfall as in Example 5.8, which the two-node model, with the
        feed-forward through Cgd and gds that (5.23) drops, accounts for. That is why the simulated bandwidth exceeds the target in every condition.
    """)

    fig, (ax1, ax2) = figure(rows=2, size=(6.6, 6.6))
    for label, key in CONDITIONS.items():
        sim, m = sim_runs[key]
        ax1.semilogx(m["f"], 20 * np.log10(m["h"]), color=colors[label], lw=2.0 if label == "nominal" else 1.2, label=f"{label} ({key[0]}, {key[1]} °C)")
        ax1.plot([m["fc"]], [20 * np.log10(m["mid"] / np.sqrt(2))], "o", color=colors[label], fillstyle="none")
        ax2.loglog(m["fn"], m["i_noise"] * 1e12, color=colors[label], lw=2.0 if label == "nominal" else 1.2, label=f"{label}")
        ax2.plot([ca.FC], [m["noise"] * 1e12], "o", color=colors[label], fillstyle="none")
    _, m_naive = sims["Example 5.8 (no margin)"][1][CONDITIONS["slow/hot"]]
    ax2.loglog(m_naive["fn"], m_naive["i_noise"] * 1e12, "--", color="C3", lw=1.0, label="Example 5.8 design, slow/hot")
    ax1.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax1.set_xlim(1e8, 2e10)
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("abs(vo/vtest) (dB)")
    ax1.legend(loc="lower left", fontsize=8)
    ax2.axvline(ca.FC, color="gray", linestyle=":", linewidth=1)
    ax2.axhline(ca.NOISE * 1e12, color="gray", linestyle=":", linewidth=1)
    ax2.set_xlim(1e8, 2e10)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Input noise (pA/rtHz)")
    ax2.legend(loc="upper left", fontsize=8)
    rep.figure(fig, "corners_response", "ngspice results of the chosen design in the three conditions: (a) magnitude of the transfer function with the -3 dB points, (b) input-referred noise current "
                                         "with its values at 3 GHz; the dotted lines are the target (3 GHz, 50 pA/rtHz), the dashed one the Example 5.8 design at slow/hot (cf. the book's Figure 5.41).")

    # all fifteen conditions
    all_runs = simulate("ex5_11_all", mos, d, ALL_CORNERS)
    temps = (-40, 27, 125)

    def grid_table(runs, caption):
        rep.table(["corner", *[f"fc at {t} °C (GHz)" for t in temps], *[f"noise at {t} °C (pA/rtHz)" for t in temps]],
                  [[c, *[runs[(c, t)][1]["fc"] / 1e9 for t in temps], *[runs[(c, t)][1]["noise"] * 1e12 for t in temps]] for c in ("tt", "ss", "ff", "sf", "fs")],
                  caption=caption, digits=4)

    def extremes(runs):
        k_fc = min(runs, key=lambda k: runs[k][1]["fc"])
        k_noise = max(runs, key=lambda k: runs[k][1]["noise"])
        return k_fc, k_noise

    grid_table(all_runs, "The same design at all five corners and three temperatures (the book's conditions are ss/125 °C, tt/27 °C and ff/-40 °C).")
    fc_all, noise_all = worst(all_runs)
    k_fc, k_noise = extremes(all_runs)
    n_fail = sum(1 for _, m in all_runs.values() if m["noise"] > ca.NOISE or m["fc"] < ca.FC)
    rep.text(f"""
        Over all {len(ALL_CORNERS)} conditions the lowest bandwidth is {eng(fc_all, 'Hz', 3)} ({k_fc[0]}, {k_fc[1]} °C) and the highest noise {noise_all * 1e12:.1f} pA/rtHz ({k_noise[0]}, {k_noise[1]} °C); the
        specification is met in {len(ALL_CORNERS) - n_fail} of them. At constant current the temperature matters far more than the process corner: the worst conditions are the hot ones and not the book's
        ss/125 °C pairing, because the noise (5.24) grows with kT and the corner changes gm little (at 125 °C the five corners differ by {100 * (max(all_runs[(c, 125)][1]['noise'] for c in ('tt', 'ss', 'ff', 'sf', 'fs')) / min(all_runs[(c, 125)][1]['noise'] for c in ('tt', 'ss', 'ff', 'sf', 'fs')) - 1):.1f} % in noise).
    """)

    # the design with all fifteen conditions in the loop
    ALL_KEYS = {f"{c}, {t} °C": (c, t) for c, t in ALL_CORNERS}
    curves15 = ca.corner_curves(name, L, ALL_KEYS)
    d15, hist15, pred15 = ca.predistorted_design(mos, L, curves15, NOMINAL, with_noise_margin=True)
    runs15 = simulate("ex5_11_d15", mos, d15, ALL_CORNERS)
    fc15, noise15 = worst(runs15)
    k_fc15, k_noise15 = extremes(runs15)
    n_gain15, bw_loss15 = hist15[-1]["noise_gain"], hist15[-1]["bandwidth_loss"]
    grid_table(runs15, f"The design of the loop with all {len(ALL_CORNERS)} conditions: {eng(d15['ID'], 'A', 3)}, W = {d15['W'] * 1e6:.0f} µm, CF = {eng(d15['cf'], 'F')}, CB = {eng(d15['cb'], 'F')}.")
    rep.text(f"""
        The loop of Section 5.6.3 does not care how many conditions it evaluates. With all {len(ALL_CORNERS)} in it the worst bandwidth loss is {bw_loss15:.3f} and the worst noise increase {n_gain15:.3f} (they were
        {bw_loss:.3f} and {n_gain:.3f}); the design takes {eng(d15['ID'], 'A', 3)} ({percent(d15['ID'], d['ID']):+.1f} % against the three-condition design), gm/ID = {d15['gm_id']:.1f} S/A, and the simulation gives
        a lowest bandwidth of {eng(fc15, 'Hz', 3)} ({k_fc15[0]}, {k_fc15[1]} °C) and a highest noise of {noise15 * 1e12:.1f} pA/rtHz ({k_noise15[0]}, {k_noise15[1]} °C): the specification is met in
        {'all conditions' if meets(runs15) else 'not all conditions'}. This design is the result of the example.
    """)
    rep.compare([
        ("lowest fc over its nominal value, (5.23) with the tables", min(v["fc_ratio"] for v in pred15.values()), min(m["fc"] for _, m in runs15.values()) / runs15[NOMINAL][1]["fc"]),
        ("highest noise over its nominal value, (5.24) with the tables", max(v["noise_ratio"] for v in pred15.values()), max(m["noise"] for _, m in runs15.values()) / runs15[NOMINAL][1]["noise"]),
        ("lowest gm over its nominal value", min(v["gm_ratio"] for v in pred15.values()), min(s_["m1_gm"] for s_, _ in runs15.values()) / runs15[NOMINAL][0]["m1_gm"]),
        ("highest noise at 3 GHz, (5.24) with the tables (pA/rtHz)", max(v["noise"] for v in pred15.values()) * 1e12, noise15 * 1e12),
    ], caption="The final design: the worst-case changes the tables predict over the 15 conditions against ngspice.", digits=4)

    # how much margin the bandwidth target leaves in ngspice: the cheapest design that still passes in the hot conditions
    HOT = [(c, 125) for c in ("tt", "ss", "ff", "sf", "fs")]

    def trial(fc_nom, tag):
        noise_nom = ca.NOISE * (fc_nom / ca.FC) / n_gain15
        dd, _ = ca.design_near_optimum(mos, L, fc=fc_nom, noise=noise_nom)
        if dd is None:
            return None, None
        return dd, simulate(f"ex5_11_trim{tag}", mos, dd, HOT)

    low, high = 0.5 * ca.FC, hist15[-1]["fc_nom"]
    trim_log = []
    for it in range(7):
        mid = 0.5 * (low + high)
        dd, runs = trial(mid, it)
        good = dd is not None and meets(runs) and bool(ca.feasible(dd))
        low, high = (low, mid) if good else (mid, high)
        if dd is None:
            trim_log.append([it + 1, mid / 1e9, None, None, None, None, "no inversion level builds"])
        else:
            trim_log.append([it + 1, mid / 1e9, dd["gm_id"], dd["ID"] * 1e3, worst(runs)[0] / 1e9, worst(runs)[1] * 1e12, "yes" if good else "no"])
    d_trim, _ = trial(high, 99)
    runs_trim = simulate("ex5_11_trimall", mos, d_trim, ALL_CORNERS)
    rep.table(["Step", "bandwidth target at 27 °C (GHz)", "gm/ID (S/A)", "ID (mA)", "lowest fc at 125 °C, ngspice (GHz)", "highest noise at 125 °C, ngspice (pA/rtHz)", "meets the specification and the fan-out limit"],
              trim_log, caption="Search for the lowest bandwidth target of the flow whose simulation still meets the specification in the five hot conditions (bisection; the noise target follows "
                                "the bandwidth target as in the loop).", digits=4)
    fc_t, noise_t = worst(runs_trim)
    rep.text(f"""
        The simulated bandwidth is {100 * (fc15 / ca.FC - 1):.0f} % above the target in the worst condition, so the book's rule, which trusts (5.23), is conservative here. Lowering the target of the
        flow until the simulation just meets the specification ({eng(high, 'Hz', 3)} at 27 °C) gives ID = {eng(d_trim['ID'], 'A', 3)}, W = {d_trim['W'] * 1e6:.0f} µm, CF = {eng(d_trim['cf'], 'F')} and CB = {eng(d_trim['cb'], 'F')}
        ({percent(d_trim['ID'], d15['ID']):+.0f} % current against the design of the example); over all {len(ALL_CORNERS)} conditions its lowest bandwidth is {eng(fc_t, 'Hz', 3)} and its highest noise
        {noise_t * 1e12:.1f} pA/rtHz ({'the specification holds' if meets(runs_trim) else 'the specification fails'}). It is not the design of this example, whose bandwidth target comes from the book's formulas, but it shows what
        simulating the corners instead of trusting the absolute value of the formula can save.
    """)

    rep.heading("Differences from the book")
    rep.bullets([
        f"Process: IHP SG13G2, device {name} at L = {L * 1e6:g} µm in place of 100 nm. The corner spread at constant current is smaller than in the 65 nm process (gm {100 * d_g['slow/hot']:+.0f} % and {100 * d_g['fast/cold']:+.0f} % at slow/hot and fast/cold against about -30 % and +30 %), so the bandwidth margin is {1 / (1 + d_g['slow/hot']):.2f} and not {BOOK['margin']:.1f}.",
        f"The book pre-distorts the bandwidth only. Here the noise would then miss the specification at slow/hot ({noise_a * 1e12:.1f} pA/rtHz), so the noise target is lowered as well, which the book's framework allows (it checks noise in SPICE across corners).",
        f"The book's three conditions are not the worst case here: the design sized for them fails by {100 * (noise_all / ca.NOISE - 1):.1f} % in noise at {k_noise[0]}, {k_noise[1]} °C. All {len(ALL_CORNERS)} conditions go through the same loop for the final design.",
        f"The bandwidth in ngspice is {100 * (worst(sim_runs)[0] / ca.FC - 1):.0f} % above the target at slow/hot, where the book's SPICE has {100 * (BOOK['fc']['slow/hot'] / ca.FC - 1):.0f} %; Example 5.8 gives the reason (feed-forward and loading through Cgd, gds).",
        "The standard model has no gate resistance; the RF variants are in the candidate comparison with the gate resistance of their layout. RF tables exist only for tt/27 °C, ss/125 °C and ff/-40 °C, so the comparison uses the book's three conditions.",
    ])
    d_final, ng_final = d15, mos.fingers(d15["W"])
    for key, value, unit in (("ID", d_final["ID"], "A"), ("W", d_final["W"], "m"), ("L", L, "m"), ("CF", d_final["cf"], "F"), ("CB", d_final["cb"], "F"), ("gm_id", d_final["gm_id"], "S/A"),
                             ("fc_worst_ngspice", fc15, "Hz"), ("noise_worst_ngspice", noise15, "A/rtHz"), ("ID_trimmed", d_trim["ID"], "A")):
        rep.value(key, value, unit)
    rep.value("device", name)
    rep.summary(
        f"Charge amplifier meeting {spec} across corners",
        f"{name}: W = {d_final['W'] * 1e6:.0f} µm in {ng_final} fingers, L = {L * 1e6:g} µm, ID = {eng(d_final['ID'], 'A', 3)}, CF = {eng(d_final['cf'], 'F')}, CB = {eng(d_final['cb'], 'F')}; "
        f"worst of {len(ALL_CORNERS)} conditions in ngspice: fc = {eng(fc15, 'Hz', 3)}, {noise15 * 1e12:.1f} pA/rtHz at 3 GHz",
    )
    rep.save()


if __name__ == "__main__":
    main()
