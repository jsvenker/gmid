"""Example 3.4: sizing the intrinsic gain stage at constant gain.

Book: an IGS with CL = 1 pF and |Av0| = 50; find the combinations of L and gm/ID that achieve (i) the maximum unity-gain
frequency and (ii) the minimum current for a design with 80 % of that fu; FO = 10, VDS = 0.6 V, VSB = 0; validate in SPICE.
(65 nm: (i) gm/ID = 11.7 S/A, L = 250 nm, fu = 679 MHz, ID = 363.8 µA, W = 41.95 µm; (ii) 16.3 S/A, 200 nm, 543 MHz, 209.5 µA,
54.24 µm; SPICE gain -0.2 % / 0, fu -2.7 % / -3.3 %.)
"""

import numpy as np
from scipy.optimize import minimize_scalar

from _igs_tradeoff import COLORS, SHORT, crossing, devices, fine_lengths, gain_ft, simulate_igs, size_igs
from bookkit import Report, eng, figure

GAIN = 50.0
CL = 1e-12
FO = 10
GM_AXIS = np.arange(1.0, 33.0, 0.1)
LMAX_STUDY = 10e-6  # the gain of 50 needs long channels in the n-channel LV device


def locus_point(mos, L):
    """gm/ID and fT at |Av0| = GAIN for one gate length."""
    gain, _ = gain_ft(mos, GM_AXIS, np.array([L]))
    g = float(crossing(GM_AXIS, gain, GAIN, which="first")[0])
    if not np.isfinite(g):
        return float("nan"), float("nan")
    return g, float(mos.lookup("GM_CGG", GM_ID=g, L=L)) / (2 * np.pi)


def study(mos):
    L = fine_lengths(mos, LMAX_STUDY)
    gain, ft_grid = gain_ft(mos, GM_AXIS, L)
    g = crossing(GM_AXIS, gain, GAIN, which="first")
    ok = np.isfinite(g)
    out = dict(L=L, g=g, ok=ok, feasible=bool(ok.any()), gain_max=float(np.nanmax(gain)))
    if not ok.any():
        return out
    ft = np.full(len(L), np.nan)
    ft[ok] = mos.lookup("GM_CGG", GM_ID=g[ok], L=L[ok]) / (2 * np.pi)
    out["ft"] = ft
    i = int(np.nanargmax(ft))
    if 0 < i < len(L) - 1:
        res = minimize_scalar(lambda x: -np.nan_to_num(locus_point(mos, np.exp(x))[1], nan=0.0),
                              bounds=(np.log(L[i - 1]), np.log(L[i + 1])), method="bounded", options=dict(xatol=1e-6))
        L_i = float(np.exp(res.x))
    else:
        L_i = float(L[i])
    g_i, ft_i = locus_point(mos, L_i)
    out["i"] = dict(L=L_i, g=g_i, ft=ft_i)
    return out


def option_ii(mos, s, ft_target):
    """On the locus the point with fT = ft_target and the largest gm/ID (the least current for the gm that
    fu = ft_target/FO needs); None if the device does not reach it."""
    ok = s["ok"]
    L, ft, g = s["L"][ok], s["ft"][ok], s["g"][ok]
    if np.nanmax(ft) < ft_target:
        return None
    # crossings of the fT(L) curve with the target, on either side of the maximum: the larger gm/ID is the shorter L
    lo = crossing(L, ft[:, None], ft_target, which="first")[0]
    hi = crossing(L, ft[:, None], ft_target, which="last")[0]
    candidates = [x for x in (lo, hi) if np.isfinite(x)]
    best = None
    for l in candidates:
        gg, ff = locus_point(mos, float(l))
        if np.isfinite(gg) and (best is None or gg > best["g"]):
            best = dict(L=float(l), g=gg, ft=ff)
    if best is None and ft[0] >= ft_target:
        gg, ff = locus_point(mos, float(L[0]))
        best = dict(L=float(L[0]), g=gg, ft=ff)
    return best


def sized(mos, d, fu):
    gm = 2 * np.pi * fu * CL
    d.update(size_igs(mos, d["g"], d["L"], gm))
    d["fu"] = fu
    return d


def locus_figures(rep, key, name, mos, s, di, dj):
    L_all, g, ok, ft = s["L"], s["g"], s["ok"], s["ft"]
    ls = np.unique(np.round(np.geomspace(mos.L[0], 1e-6, 5) / 1e-8) * 1e-8)
    gain, ftg = gain_ft(mos, GM_AXIS, ls)
    fig, (a1, a2) = figure(1, 2, size=(11, 4.2))
    for j in range(len(ls)):
        a1.semilogy(GM_AXIS, gain[:, j], "--", color="black", linewidth=0.9)
        a1.semilogy(GM_AXIS, ftg[:, j] / 1e9, color="black", linewidth=0.9)
    a1.semilogy(g[ok], ft[ok] / 1e9, color="black", linewidth=2.5)
    a1.axhline(GAIN, color="gray", linewidth=2.5, alpha=0.6)
    a1.set_ylim(1e-1, 3e2)
    a1.set_xlim(0, 32)
    a1.set_xlabel("gm/ID (S/A)")
    a1.set_ylabel("abs(Av0) (dashed), fT (GHz, solid)")
    a1.set_title(f"(a) {name}; bold gray: abs(Av0) = {GAIN:g}", fontsize=9)
    a2.semilogy(L_all[ok] * 1e6, ft[ok] / 1e9, color="black", label="fT (GHz)")
    a2.semilogy(L_all[ok] * 1e6, g[ok], "--", color="black", label="gm/ID (S/A)")
    a2.set_xlabel("L (µm)")
    a2.legend()
    a2.set_title("(b) along the bold black curve of (a)", fontsize=9)
    rep.figure(fig, f"fig3_13_{key}", f"(a) fT and gain against gm/ID for several L; the bold black curve is the fT where abs(Av0) = {GAIN:g} (bold gray line). (b) That fT and the gm/ID against L: the book's Figure 3.13 for {name}.")
    fig, (a1, a2) = figure(2, 1, size=(6.4, 6))
    a1.plot(g[ok], ft[ok] / 1e9, color="black")
    a2.plot(g[ok], L_all[ok] * 1e6, color="black")
    for d, mark, kw in ((di, "o", dict(mfc="none")), (dj, "*", {})):
        if d is not None and d.get("name", name) == name:
            a1.plot([d["g"]], [d["ft"] / 1e9], mark, color="black", markersize=9, **kw)
            a2.plot([d["g"]], [d["L"] * 1e6], mark, color="black", markersize=9, **kw)
    a2.axhline(mos.L[0] * 1e6, color="gray", linestyle=":")
    a2.annotate("Lmin", (g[ok].min(), mos.L[0] * 1e6), fontsize=8, va="bottom")
    a1.set_ylabel("fT (GHz)")
    a2.set_ylabel("L (µm)")
    a2.set_yscale("log")
    a2.set_xlabel("gm/ID (S/A)")
    a1.set_xlabel("gm/ID (S/A)")
    rep.figure(fig, f"fig3_14_{key}", f"(a) fT and (b) gate length against gm/ID along the abs(Av0) = {GAIN:g} locus of {name}; circles: maximum fT (option i), asterisks: minimum current at 80 % of fu (option ii): the book's Figure 3.14.")


def main():
    rep = Report("3.4", "Sizing at constant gain", pages="124-127")
    rep.text(f"""
        Book: an IGS with CL = {eng(CL, 'F')} and abs(Av0) = {GAIN:g}; find the combinations of L and gm/ID that give (i) the maximum unity-gain frequency, which for a fixed fan-out FO = {FO} is the maximum fT, and (ii) the minimum current
        for a design with 80 % of that fu; VDS = half the supply, VSB = 0; validate in SPICE. In the book's 65 nm process the maximum is fu = 679 MHz (gm/ID = 11.7 S/A, L = 250 nm, ID = 363.8 µA,
        W = 41.95 µm), the 80 % design has ID = 209.5 µA (gm/ID = 16.3 S/A, L = 200 nm) at 543 MHz; SPICE shows gains within 0.2 % and fu 2.7 % and 3.3 % low.
    """)
    mos_all = devices()
    studies = {name: study(mos) for name, mos in mos_all.items()}

    rep.heading("Device choice")
    feas = [n for n, s in studies.items() if s["feasible"]]
    lv_feas = [n for n in feas if mos_all[n].family == "lv"]  # the book's 1.2 V supply: only LV devices can be chosen
    chosen_i = max(lv_feas, key=lambda n: studies[n]["i"]["ft"])
    hv_best_i = max((n for n in feas if mos_all[n].family == "hv"), key=lambda n: studies[n]["i"]["ft"], default=None)
    ft_best = studies[chosen_i]["i"]["ft"]
    ft_ii = 0.8 * ft_best
    ii = {n: option_ii(mos_all[n], studies[n], ft_ii) for n in feas}
    ii = {n: v for n, v in ii.items() if v}
    gm_i, gm_ii = 2 * np.pi * (ft_best / FO) * CL, 2 * np.pi * (ft_ii / FO) * CL
    for n, v in ii.items():
        v["ID"] = gm_ii / v["g"]
    chosen_ii = min((n for n in ii if mos_all[n].family == "lv"), key=lambda n: ii[n]["ID"])
    rows = {}
    for name, s in studies.items():
        mos = mos_all[name]
        if not s["feasible"]:
            rows[name] = {"VDS (V)": mos.vdd / 2, "(i) fT (GHz)": float("nan"), "(i) fu (MHz)": float("nan"), "(i) gm/ID (S/A)": float("nan"), "(i) L (µm)": float("nan"), "(i) ID (µA)": float("nan"),
                          "(ii) gm/ID (S/A)": float("nan"), "(ii) L (µm)": float("nan"), "(ii) ID (µA)": float("nan"),
                          "verdict": ("needs a 3.3 V supply, information only; " if mos.family == "hv" else "") + f"abs(Av0) = {GAIN:g} not reached (best {s['gain_max']:.0f})"}
            continue
        i = s["i"]
        row = {"VDS (V)": mos.vdd / 2, "(i) fT (GHz)": i["ft"] / 1e9, "(i) fu (MHz)": i["ft"] / FO / 1e6, "(i) gm/ID (S/A)": i["g"], "(i) L (µm)": i["L"] * 1e6,
               "(i) ID (µA)": 2 * np.pi * i["ft"] / FO * CL / i["g"] * 1e6}
        if name in ii:
            row.update({"(ii) gm/ID (S/A)": ii[name]["g"], "(ii) L (µm)": ii[name]["L"] * 1e6, "(ii) ID (µA)": ii[name]["ID"] * 1e6})
            note = ""
        else:
            row.update({"(ii) gm/ID (S/A)": float("nan"), "(ii) L (µm)": float("nan"), "(ii) ID (µA)": float("nan")})
            note = f"(ii): fT_max below {ft_ii / 1e9:.2f} GHz"
        row["verdict"] = "needs a 3.3 V supply, information only" if mos.family == "hv" else " ".join(x for x in ("highest fu (i)" if name == chosen_i else "", "least current (ii)" if name == chosen_ii else "", note) if x)
        rows[name] = row
    first = next(n for n in rows if np.isfinite(rows[n]["(i) fT (GHz)"]))
    rows = {first: rows[first], **{k: v for k, v in rows.items() if k != first}}
    rep.candidates(rows, sorted({chosen_i, chosen_ii}),
                   caption=f"Each device on its abs(Av0) = {GAIN:g} locus: (i) the maximum fT (fu = fT/{FO}, ID from gm = 2π·fu·CL), (ii) the largest gm/ID at fu = 80 % of the best LV device's maximum, "
                           f"{eng(ft_ii / FO, 'Hz')}. VDS = half the supply; L up to {LMAX_STUDY * 1e6:g} µm.")
    n_lv = studies["sg13_lv_nmos"]
    rep.text(f"""
        (i) {chosen_i} has the highest fT on the gain-{GAIN:g} locus: {ft_best / 1e9:.2f} GHz (fu = {eng(ft_best / FO, 'Hz')}) at gm/ID = {studies[chosen_i]['i']['g']:.2f} S/A and L = {studies[chosen_i]['i']['L'] * 1e6:.3f} µm.
        {'The LV n-channel device reaches a gain of 50 only at L of ' + f"{n_lv['L'][n_lv['ok']].min() * 1e6:.1f} µm and more (its gain is at most {n_lv['gain_max']:.0f} up to {LMAX_STUDY * 1e6:g} µm, where its fT is {n_lv['i']['ft'] / 1e9:.3f} GHz at best)." if n_lv['feasible'] else 'The LV n-channel device cannot reach a gain of 50.'}
        (ii) At 80 % of that fu, {eng(ft_ii / FO, 'Hz')}, the least current is {eng(ii[chosen_ii]['ID'], 'A')} in {chosen_ii} (gm/ID = {ii[chosen_ii]['g']:.1f} S/A, L = {ii[chosen_ii]['L'] * 1e6:.3f} µm){'' if chosen_ii == chosen_i else ', a different device from (i)'}.
        Only LV devices are candidates, the book's stage running from 1.2 V. {f"For information, {hv_best_i} (VDS = {mos_all[hv_best_i].vdd / 2:g} V, a 3.3 V part) would reach fT = {studies[hv_best_i]['i']['ft'] / 1e9:.2f} GHz on the gain-{GAIN:g} locus (gm/ID = {studies[hv_best_i]['i']['g']:.1f} S/A, L = {studies[hv_best_i]['i']['L'] * 1e6:.2f} µm)." if hv_best_i else ''}
    """)

    rep.heading("Design")
    designs = {}
    di = sized(mos_all[chosen_i], dict(studies[chosen_i]["i"], name=chosen_i), ft_best / FO)
    dj = sized(mos_all[chosen_ii], dict(ii[chosen_ii], name=chosen_ii), ft_ii / FO)
    for key, name in (("i", chosen_i), ("ii", chosen_ii)):
        if key == "ii" and chosen_ii == chosen_i:
            continue
        locus_figures(rep, key, name, mos_all[name], studies[name], di, dj)
    fig, (a1, a2) = figure(1, 2, size=(11, 4))
    for name, s in studies.items():
        if not s["feasible"]:
            continue
        ok = s["ok"]
        a1.semilogy(s["g"][ok], s["ft"][ok] / 1e9, color=COLORS[name], label=name)
        a1.plot([s["i"]["g"]], [s["i"]["ft"] / 1e9], "o", mfc="none", color=COLORS[name])
        a2.loglog(s["L"][ok] * 1e6, s["ft"][ok] / 1e9, color=COLORS[name])
    a1.axhline(ft_ii / 1e9, color="gray", linestyle=":")
    a1.set_xlabel("gm/ID (S/A)")
    a1.set_ylabel(f"fT (GHz) at abs(Av0) = {GAIN:g}")
    a1.legend(fontsize=8)
    a2.set_xlabel("L (µm)")
    a2.set_ylabel(f"fT (GHz) at abs(Av0) = {GAIN:g}")
    rep.figure(fig, "devices", "fT on the gain locus against gm/ID (left) and L (right) for the four devices; circles: maximum fT; dotted: 80 % of the best LV maximum.")
    rep.table(["Option", "Device", "gm/ID (S/A)", "L (nm)", "fu (MHz)", "ID (µA)", "W (µm)", "VGS (V)", "abs(Av0)", "fT (GHz)"],
              [[lab, d["name"], d["g"], d["L"] * 1e9, d["fu"] / 1e6, d["ID"] * 1e6, d["W"] * 1e6, d["VGS"], d["gain"], d["ft"] / 1e9] for lab, d in (("(i) max fu", di), ("(ii) min current, 80 % fu", dj))],
              caption="Design and sizing parameters (the book's Table 3.4).")

    rep.heading("ngspice check")
    sims = {}
    for label, key, d in (("opt1", "i", di), ("opt2", "ii", dj)):
        mos = mos_all[d["name"]]
        sims[key] = simulate_igs(f"ex3_04_{label}", mos, d["W"], d["L"], d["ID"], CL, vgs=d["VGS"])
    for label, key, d in (("(i) maximum fu", "i", di), ("(ii) minimum current", "ii", dj)):
        sim, mos = sims[key], mos_all[d["name"]]
        rep.compare([
            ("VGS (V)", d["VGS"], sim["m1_vgs"]),
            ("ID (µA)", d["ID"] * 1e6, sim["m1_id"] * 1e6),
            ("gm/ID (S/A)", d["g"], sim["m1_gm"] / sim["m1_id"]),
            ("abs(Av0), operating point", GAIN, sim["m1_gm"] / sim["m1_gds"]),
            ("abs(Av0), AC analysis", GAIN, sim["av0"]),
            ("fT (GHz)", d["ft"] / 1e9, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e9),
            ("fu (MHz)", d["fu"] / 1e6, sim["fu"] / 1e6),
        ], caption=f"Option {label}, {d['name']}: W = {d['W'] * 1e6:.2f} µm in {mos.fingers(d['W'])} fingers, L = {eng(d['L'], 'm')}, ID = {eng(d['ID'], 'A')}.")
    rep.table(["Option", "abs(Av0) ngspice", "error (%)", "fu ngspice (MHz)", "error (%)", "Cdd/CL (lookup)"],
              [[lab, sims[k]["av0"], 100 * (sims[k]["av0"] / GAIN - 1), sims[k]["fu"] / 1e6, 100 * (sims[k]["fu"] / d["fu"] - 1), d["W"] * d["cdd_w"] / CL]
               for lab, k, d in (("(i)", "i", di), ("(ii)", "ii", dj))], caption="Simulation summary (the book's Table 3.5).")
    rep.text(f"""
        The gains agree with the lookup to {max(abs(sims[k]['av0'] / GAIN - 1) for k in sims) * 100:.1f} % and the unity-gain frequencies are {abs(100 * (sims['i']['fu'] / di['fu'] - 1)):.1f} % and
        {abs(100 * (sims['ii']['fu'] / dj['fu'] - 1)):.1f} % low, from the drain capacitance the sizing ignores (Cdd/CL = {100 * di['W'] * di['cdd_w'] / CL:.1f} % and {100 * dj['W'] * dj['cdd_w'] / CL:.1f} %), as in the book (2.7 % and 3.3 %).
    """)

    rep.heading("Differences from the book")
    interior = studies[chosen_i]["i"]["L"] > mos_all[chosen_i].L[0] * 1.05
    rep.text(f"""
        In the book one device gives both options, with a gain-50 locus that reaches down to L = 150 nm and a maximum fT at 250 nm (Lmin 60 nm). Here the loci differ by device: a gain of {GAIN:g} needs
        L = {n_lv['L'][n_lv['ok']].min() * 1e6:.1f} µm or more in the n-channel LV device, whose best fu is then {n_lv['i']['ft'] / FO / 1e6:.0f} MHz, against {studies[chosen_i]['i']['ft'] / FO / 1e6:.0f} MHz for {chosen_i}.
        The maximum of {chosen_i} is {'interior to its locus, at L = ' + f"{studies[chosen_i]['i']['L'] * 1e6:.2f}" + ' µm, above the technology minimum, as in the book' if interior else 'at the shortest L'}.
        The simulated fu is {abs(100 * (sims['i']['fu'] / di['fu'] - 1)):.1f} % and {abs(100 * (sims['ii']['fu'] / dj['fu'] - 1)):.1f} % low against the book's 2.7 % and 3.3 %: the same cause (Cdd), here a smaller part of CL.
    """)

    for key, unit in (("g", "S/A"), ("L", "m"), ("ID", "A"), ("W", "m"), ("VGS", "V"), ("fu", "Hz")):
        rep.value(f"opt1_{key}", di[key], unit)
        rep.value(f"opt2_{key}", dj[key], unit)
    rep.value("opt1_device", chosen_i)
    rep.value("opt2_device", chosen_ii)
    rep.summary(
        f"IGS at |Av0| = {GAIN:g} (CL = {eng(CL, 'F')}): maximum fu and minimum current at 80 % fu",
        f"(i) {SHORT[chosen_i]}: L = {di['L'] * 1e6:.2f} µm, gm/ID = {di['g']:.1f}, ID = {eng(di['ID'], 'A')}, fu = {eng(sims['i']['fu'], 'Hz')}; "
        f"(ii) {SHORT[chosen_ii]}: L = {dj['L'] * 1e6:.2f} µm, gm/ID = {dj['g']:.1f}, ID = {eng(dj['ID'], 'A')}, fu = {eng(sims['ii']['fu'], 'Hz')}; |Av0| = {sims['i']['av0']:.1f} / {sims['ii']['av0']:.1f}",
        devices=sorted({chosen_i, chosen_ii}),
    )
    rep.save()


if __name__ == "__main__":
    main()
