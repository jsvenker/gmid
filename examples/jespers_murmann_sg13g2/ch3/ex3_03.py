"""Example 3.3: sizing the intrinsic gain stage at constant fT.

Book: an IGS with CL = 1 pF and fu = 1 GHz; find the combinations of L and gm/ID that achieve (i) the maximum low-frequency
gain and (ii) the minimum current, for FO = 10 (fT = 10 GHz), VDS = 0.6 V, VSB = 0; validate in SPICE.
(65 nm: (i) |Av0| = 40.88 at gm/ID = 10.62, L = 220 nm, W = 45.92 µm, ID = 591.6 µA; (ii) |Av0| = 13.75 at gm/ID = 20.76, L = 70 nm,
W = 114.2 µm, ID = 302.7 µA; SPICE gain +2.9 % / 0, fu -3.3 % / -6.7 %.)
"""

import numpy as np
from scipy.optimize import minimize_scalar

from _igs_tradeoff import COLORS, SHORT, crossing, devices, fine_lengths, ft_locus, gain_ft, simulate_igs, size_igs
from bookkit import Report, eng, figure

FU = 1e9
CL = 1e-12
FO = 10
FT = FO * FU
GM_AXIS = np.arange(1.0, 33.0, 0.1)
LMAX_STUDY = 3e-6


def locus_point(mos, L):
    """gm/ID and gain at fT = FT for one gate length (NaN where fT = FT is out of reach)."""
    g, a = ft_locus(mos, FT, GM_AXIS, np.array([L]))
    return float(g[0]), float(a[0])


def study(mos, gm):
    L = fine_lengths(mos, LMAX_STUDY)
    g, a = ft_locus(mos, FT, GM_AXIS, L)
    ok = np.isfinite(a)
    out = dict(L=L, g=g, a=a, ok=ok, feasible=bool(ok.any()))
    if not ok.any():
        _, ft = gain_ft(mos, GM_AXIS, L[:1])
        out["ft_best"] = float(np.nanmax(gain_ft(mos, GM_AXIS, L[:1])[1]))
        return out
    # (i) maximum gain: refine around the best grid point (the gain along the locus is smooth in ln L)
    i = int(np.nanargmax(a))
    lo, hi = L[max(i - 1, 0)], L[min(i + 1, len(L) - 1)]
    if lo < hi and 0 < i < len(L) - 1:
        res = minimize_scalar(lambda x: -(locus_point(mos, np.exp(x))[1]) if np.isfinite(locus_point(mos, np.exp(x))[1]) else 0.0,
                              bounds=(np.log(lo), np.log(hi)), method="bounded", options=dict(xatol=1e-6))
        L_i = float(np.exp(res.x))
    else:
        L_i = float(L[i])
    g_i, a_i = locus_point(mos, L_i)
    # (ii) minimum current: the largest gm/ID on the locus (the shortest gate length that reaches fT)
    j = int(np.nanargmax(np.where(ok, g, np.nan)))
    out.update(i=dict(L=L_i, g=g_i, gain=a_i), j=dict(L=float(L[j]), g=float(g[j]), gain=float(a[j])))
    for key in ("i", "j"):
        out[key].update(size_igs(mos, out[key]["g"], out[key]["L"], gm))
    return out


def locus_figures(rep, key, name, mos, s, gm):
    """Figures 3.10 to 3.12 for one device."""
    L_all, g, a = s["L"], s["g"], s["a"]
    ls = np.unique(np.round(np.geomspace(mos.L[0], 1.5 * s["L"][s["ok"]].max(), 5) / 5e-9) * 5e-9)
    gain, ft = gain_ft(mos, GM_AXIS, ls)
    fig, (ax1, ax2) = figure(1, 2, size=(11, 4.2))
    for j in range(len(ls)):
        ax1.semilogy(GM_AXIS, gain[:, j], "--", color="black", linewidth=0.9)
        ax1.semilogy(GM_AXIS, ft[:, j] / 1e9, color="black", linewidth=0.9)
    ok = s["ok"]
    ax1.semilogy(g[ok], a[ok], color="black", linewidth=2.5)
    ax1.axhline(FT / 1e9, color="gray", linewidth=2.5, alpha=0.6)
    ax1.set_xlim(0, 32)
    ax1.set_ylim(1e0, 3e2)
    ax1.set_xlabel("gm/ID (S/A)")
    ax1.set_ylabel("abs(Av0) (dashed), fT (GHz, solid)")
    ax1.set_title(f"(a) {name}; bold gray: fT = {FT / 1e9:g} GHz", fontsize=9)
    ax2.semilogy(L_all[ok] * 1e6, a[ok], "--", color="black", label="abs(Av0)")
    ax2.semilogy(L_all[ok] * 1e6, g[ok], color="black", label="gm/ID (S/A)")
    ax2.set_xlabel("L (µm)")
    ax2.set_title("(b) along the bold black curve of (a)", fontsize=9)
    ax2.legend()
    rep.figure(fig, f"fig3_10_{key}", f"(a) fT and gain against gm/ID for several L; the bold black curve is the gain where fT = {FT / 1e9:g} GHz (bold gray line). (b) That gain and the gm/ID against L: the book's Figure 3.10 for {name}.")
    fig, (ax1, ax2) = figure(2, 1, size=(6.4, 6))
    ax1.plot(g[ok], a[ok], color="black")
    ax1.plot([s["i"]["g"]], [s["i"]["gain"]], "o", mfc="none", color="black", markersize=9)
    ax1.plot([s["j"]["g"]], [s["j"]["gain"]], "*", color="black", markersize=9)
    ax1.set_ylabel("abs(Av0)")
    ax1.set_xlabel("gm/ID (S/A)")
    ax2.plot(g[ok], L_all[ok] * 1e6, color="black")
    ax2.plot([s["i"]["g"]], [s["i"]["L"] * 1e6], "o", mfc="none", color="black", markersize=9)
    ax2.plot([s["j"]["g"]], [s["j"]["L"] * 1e6], "*", color="black", markersize=9)
    ax2.axhline(mos.L[0] * 1e6, color="gray", linestyle=":")
    ax2.set_ylabel("L (µm)")
    ax2.set_xlabel("gm/ID (S/A)")
    rep.figure(fig, f"fig3_11_{key}", f"(a) Gain and (b) gate length against gm/ID along the fT = {FT / 1e9:g} GHz locus of {name}; the circle marks the maximum gain (option i), the asterisk the minimum current (option ii); the dotted line is Lmin: the book's Figure 3.11.")
    d = size_igs(mos, g[ok], L_all[ok], gm)
    order = np.argsort(d["ID"])
    fig, ax = figure()
    ax.plot(d["ID"][order] * 1e3, d["W"][order] * 1e6, color="black", label="W (µm)")
    ax.plot(d["ID"][order] * 1e3, d["gain"][order], "--", color="black", label="abs(Av0)")
    for k, mark, kw in (("i", "o", dict(mfc="none")), ("j", "*", {})):
        ax.plot([s[k]["ID"] * 1e3], [s[k]["W"] * 1e6], mark, color="black", markersize=9, **kw)
        ax.plot([s[k]["ID"] * 1e3], [s[k]["gain"]], mark, color="black", markersize=9, **kw)
    ax.set_xlabel("ID (mA)")
    ax.legend()
    rep.figure(fig, f"fig3_12_{key}", f"Gain and device width against drain current along the locus of {name}; circle: option (i), asterisk: option (ii): the book's Figure 3.12.")
    return d


def main():
    gm = 2 * np.pi * FU * CL
    rep = Report("3.3", "Sizing at constant fT", pages="121-124")
    rep.text(f"""
        Book: an IGS with CL = {eng(CL, 'F')} and fu = {eng(FU, 'Hz')}; find the combinations of L and gm/ID that give (i) the maximum low-frequency gain and (ii) the minimum current for FO = {FO}, that is
        fT = {eng(FT, 'Hz')}, VDS = half the supply, VSB = 0, and validate in SPICE. The study is done in the normalized plane first (gain and fT against gm/ID and L), and only then gm = 2π·fu·CL = {eng(gm, 'S')} gives
        the currents and widths. In the book's 65 nm process the maximum gain is 40.88 (gm/ID = 10.62 S/A, L = 220 nm: W = 45.92 µm, ID = 591.6 µA), the minimum current 302.7 µA (gm/ID = 20.76 S/A,
        L = 70 nm, W = 114.2 µm, gain 13.75); SPICE gives gains within 3 % and fu 3.3 % and 6.7 % low.
    """)
    mos_all = devices()
    studies = {name: study(mos, gm) for name, mos in mos_all.items()}

    rep.heading("Device choice")
    feas = [n for n, s in studies.items() if s["feasible"]]
    lv_feas = [n for n in feas if mos_all[n].family == "lv"]  # the book's 1.2 V supply: only LV devices can be chosen
    chosen_i = max(lv_feas, key=lambda n: studies[n]["i"]["gain"])
    chosen_ii = min(lv_feas, key=lambda n: studies[n]["j"]["ID"])
    hv_best_i = max((n for n in feas if mos_all[n].family == "hv"), key=lambda n: studies[n]["i"]["gain"], default=None)
    rows = {}
    for name, s in studies.items():
        if s["feasible"]:
            rows[name] = {
                "VDS (V)": mos_all[name].vdd / 2,
                "(i) max gain": s["i"]["gain"], "(i) gm/ID (S/A)": s["i"]["g"], "(i) L (µm)": s["i"]["L"] * 1e6, "(i) ID (µA)": s["i"]["ID"] * 1e6,
                "(ii) gm/ID (S/A)": s["j"]["g"], "(ii) L (µm)": s["j"]["L"] * 1e6, "(ii) ID (µA)": s["j"]["ID"] * 1e6, "(ii) gain": s["j"]["gain"],
                "verdict": "needs a 3.3 V supply, information only" if mos_all[name].family == "hv" else
                           " ".join(x for x in ("best gain (i)" if name == chosen_i else "", "least current (ii)" if name == chosen_ii else "") if x),
            }
        else:
            rows[name] = {k: float("nan") for k in ("VDS (V)", "(i) max gain", "(i) gm/ID (S/A)", "(i) L (µm)", "(i) ID (µA)", "(ii) gm/ID (S/A)", "(ii) L (µm)", "(ii) ID (µA)", "(ii) gain")}
            rows[name]["VDS (V)"] = mos_all[name].vdd / 2
            rows[name]["verdict"] = ("needs a 3.3 V supply, information only; " if mos_all[name].family == "hv" else "") + f"fT = {FT / 1e9:g} GHz not reached (best {s['ft_best'] / 1e9:.1f} GHz at the shortest L)"
    first = next(iter(rows))
    if not np.isfinite(rows[first]["(i) max gain"]):
        rows = {first: rows[first], **{k: v for k, v in rows.items() if k != first}}
    rep.candidates(rows, [chosen_i] if chosen_i == chosen_ii else [chosen_i, chosen_ii],
                   caption=f"Each device on its fT = {FT / 1e9:g} GHz locus (L from its shortest, gm/ID from the tables): (i) the maximum of the gain, (ii) the largest gm/ID, which is the smallest current "
                           f"for gm = {eng(gm, 'S')}. VDS = half the supply.")
    rep.text(f"""
        Two criteria, one per option, among the LV devices, the only ones that work from the book's 1.2 V supply. (i) Maximum gain at fT = {FT / 1e9:g} GHz: {chosen_i} reaches {studies[chosen_i]['i']['gain']:.1f},
        at gm/ID = {studies[chosen_i]['i']['g']:.2f} S/A and L = {studies[chosen_i]['i']['L'] * 1e6:.3f} µm.
        (ii) Minimum current: {chosen_ii} with ID = {eng(studies[chosen_ii]['j']['ID'], 'A')} (gm/ID = {studies[chosen_ii]['j']['g']:.1f} S/A, the largest that still gives fT = {FT / 1e9:g} GHz,
        at its shortest L = {studies[chosen_ii]['j']['L'] * 1e6:.2f} µm). {'The HV p-channel device does not reach fT = ' + f'{FT / 1e9:g} GHz at any gm/ID or L ' + f"(best {studies['sg13_hv_pmos']['ft_best'] / 1e9:.1f} GHz). " if not studies['sg13_hv_pmos']['feasible'] else ''}
        {f"For information, {hv_best_i} (VDS = {mos_all[hv_best_i].vdd / 2:g} V, a 3.3 V part) would reach a gain of {studies[hv_best_i]['i']['gain']:.1f} in option (i), at gm/ID = {studies[hv_best_i]['i']['g']:.1f} S/A and L = {studies[hv_best_i]['i']['L'] * 1e6:.2f} µm with ID = {eng(studies[hv_best_i]['i']['ID'], 'A')}; it is not a choice for a 1.2 V stage." if hv_best_i else ""}
        {f"The two options need different devices: the minimum-current point is the largest gm/ID at which fT = {FT / 1e9:g} GHz is still reached, which is at the shortest length of the fastest device." if chosen_i != chosen_ii else ""}
    """)
    rep.text(f"No specification is scaled: fT = {FT / 1e9:g} GHz is reached by {len(feas)} of the 4 devices ({', '.join(feas)}), {len(lv_feas)} of them LV.")

    rep.heading("Design")
    figs = {}
    for key, name in (("i", chosen_i), ("ii", chosen_ii)):
        if key == "ii" and chosen_ii == chosen_i:
            continue
        figs[name] = locus_figures(rep, key, name, mos_all[name], studies[name], gm)
    # all four devices
    fig, (a1, a2) = figure(1, 2, size=(11, 4))
    for name, s in studies.items():
        if not s["feasible"]:
            continue
        ok = s["ok"]
        a1.plot(s["g"][ok], s["a"][ok], color=COLORS[name], label=name)
        a1.plot([s["i"]["g"]], [s["i"]["gain"]], "o", mfc="none", color=COLORS[name])
        a1.plot([s["j"]["g"]], [s["j"]["gain"]], "*", color=COLORS[name])
        a2.plot(s["L"][ok] * 1e6, s["a"][ok], color=COLORS[name])
    a1.set_xlabel("gm/ID (S/A)")
    a1.set_ylabel(f"abs(Av0) at fT = {FT / 1e9:g} GHz")
    a1.legend(fontsize=8)
    a2.set_xlabel("L (µm)")
    a2.set_ylabel(f"abs(Av0) at fT = {FT / 1e9:g} GHz")
    rep.figure(fig, "devices", "The gain on the fT locus against gm/ID (left) and L (right) for the four devices; circles: maximum gain, asterisks: minimum current.")
    rows_design = []
    for label, key, name in (("(i) max gain", "i", chosen_i), ("(ii) min current", "j", chosen_ii)):
        s = studies[name][key]
        rows_design.append([label, name, s["gain"], s["g"], s["L"] * 1e9, s["VGS"], gm * 1e3, s["W"] * 1e6, s["ID"] * 1e6, s["ft"] / 1e9])
    rep.table(["Option", "Device", "abs(Av0)", "gm/ID (S/A)", "L (nm)", "VGS (V)", "gm (mS)", "W (µm)", "ID (µA)", "fT (GHz)"], rows_design,
              caption="The two designs (the book's Tables 3.1 and 3.2): the normalized plane gives gain, gm/ID, L and VGS; gm gives W and ID.")
    # the benefit of a little more current for option (ii)
    sj = studies[chosen_ii]
    dj = figs[chosen_ii]
    order = np.argsort(dj["ID"])
    more = 1.1 * sj["j"]["ID"]
    gain_more = float(np.interp(more, dj["ID"][order], dj["gain"][order]))
    rep.text(f"""
        As the book notes for its Figure 3.12, the minimum-current design is at the end of the locus: {chosen_ii} with 10 % more current ({eng(more, 'A')}) has gain {gain_more:.1f}
        instead of {sj['j']['gain']:.1f} ({100 * (gain_more / sj['j']['gain'] - 1):+.0f} %), so running at the absolute minimum current is not necessarily desirable.
    """)

    rep.heading("ngspice check")
    sims = {}
    for label, key, name in (("opt1", "i", chosen_i), ("opt2", "j", chosen_ii)):
        mos, s = mos_all[name], studies[name][key]
        sims[key] = simulate_igs(f"ex3_03_{label}", mos, s["W"], s["L"], s["ID"], CL, vgs=s["VGS"])
    for label, key, name in (("(i) maximum gain", "i", chosen_i), ("(ii) minimum current", "j", chosen_ii)):
        s, sim, mos = studies[name][key], sims[key], mos_all[name]
        rep.compare([
            ("VGS (V)", s["VGS"], sim["m1_vgs"]),
            ("ID (µA)", s["ID"] * 1e6, sim["m1_id"] * 1e6),
            ("gm/ID (S/A)", s["g"], sim["m1_gm"] / sim["m1_id"]),
            ("abs(Av0), operating point", s["gain"], sim["m1_gm"] / sim["m1_gds"]),
            ("abs(Av0), AC analysis", s["gain"], sim["av0"]),
            ("fT (GHz)", s["ft"] / 1e9, sim["m1_gm"] / (2 * np.pi * sim["m1_cgg"]) / 1e9),
            ("fu (GHz)", FU / 1e9, sim["fu"] / 1e9),
        ], caption=f"Option {label}, {name}: W = {s['W'] * 1e6:.2f} µm in {mos.fingers(s['W'])} fingers, L = {eng(s['L'], 'm')}, ID = {eng(s['ID'], 'A')}.")
    rep.table(["Option", "abs(Av0) lookup", "abs(Av0) ngspice", "error (%)", "fu ngspice (GHz)", "error (%)", "Cdd/CL (lookup)"],
              [[label, s["gain"], sims[k]["av0"], 100 * (sims[k]["av0"] / s["gain"] - 1), sims[k]["fu"] / 1e9, 100 * (sims[k]["fu"] / FU - 1), s["W"] * s["cdd_w"] / CL]
               for label, k, s in (("(i)", "i", studies[chosen_i]["i"]), ("(ii)", "j", studies[chosen_ii]["j"]))],
              caption="Simulation summary (the book's Table 3.3).")
    fu_err = {k: 100 * (sims[k]["fu"] / FU - 1) for k in sims}
    rep.text(f"""
        The low-frequency gains are as predicted, the unity-gain frequencies {abs(fu_err['i']):.1f} % and {abs(fu_err['j']):.1f} % below the target: the sizing took CL alone as the
        load, and the drain capacitance of the transistor (Cdd = {eng(studies[chosen_i]['i']['W'] * studies[chosen_i]['i']['cdd_w'], 'F')} and {eng(studies[chosen_ii]['j']['W'] * studies[chosen_ii]['j']['cdd_w'], 'F')} by the tables,
        {100 * studies[chosen_i]['i']['W'] * studies[chosen_i]['i']['cdd_w'] / CL:.1f} % and {100 * studies[chosen_ii]['j']['W'] * studies[chosen_ii]['j']['cdd_w'] / CL:.1f} % of CL) adds to it, as in the book (3.3 % and 6.7 %). Example 3.7 includes it.
    """)

    rep.heading("Differences from the book")
    lv = studies["sg13_lv_nmos"]
    rep.text(f"""
        The book has one device; the two options here go to {chosen_i} (i) and {chosen_ii} (ii){' (the same device)' if chosen_i == chosen_ii else ''}. The n-channel LV device, the book's counterpart, has its
        fT = {FT / 1e9:g} GHz locus between L = {lv['L'][lv['ok']].min() * 1e6:.2f} and {lv['L'][lv['ok']].max() * 1e6:.2f} µm (gm/ID from {np.nanmin(lv['g'][lv['ok']]):.1f} to {np.nanmax(lv['g'][lv['ok']]):.1f} S/A); its maximum gain is
        {lv['i']['gain']:.1f} at gm/ID = {lv['i']['g']:.1f} S/A and L = {lv['i']['L'] * 1e6:.2f} µm, against the book's 40.9 at 10.6 S/A and 220 nm: the IHP LV n-channel device has less gain at the same fT, and its minimum-current point sits at {lv['j']['g']:.1f} S/A, {lv['j']['L'] * 1e6:.2f} µm (book: 20.8 S/A, 70 nm). The simulated fu is {abs(fu_err['i']):.1f} % and {abs(fu_err['j']):.1f} % low, the book's 3.3 % and 6.7 %, for the same
        reason (Cdd; Example 3.7).
    """)

    for key, unit in (("gain", ""), ("g", "S/A"), ("L", "m"), ("ID", "A"), ("W", "m"), ("VGS", "V")):
        rep.value(f"opt1_{key}", studies[chosen_i]["i"][key], unit)
        rep.value(f"opt2_{key}", studies[chosen_ii]["j"][key], unit)
    rep.value("opt1_device", chosen_i)
    rep.value("opt2_device", chosen_ii)
    si, sj = studies[chosen_i]["i"], studies[chosen_ii]["j"]
    rep.summary(
        f"IGS at fT = {FT / 1e9:g} GHz (fu = {eng(FU, 'Hz')}, CL = {eng(CL, 'F')}): maximum gain and minimum current",
        f"(i) {SHORT[chosen_i]}: L = {si['L'] * 1e6:.2f} µm, gm/ID = {si['g']:.1f}, W = {si['W'] * 1e6:.0f} µm, ID = {eng(si['ID'], 'A')}, |Av0| = {sims['i']['av0']:.1f}; "
        f"(ii) {SHORT[chosen_ii]}: L = {sj['L'] * 1e6:.2f} µm, gm/ID = {sj['g']:.1f}, W = {sj['W'] * 1e6:.0f} µm, ID = {eng(sj['ID'], 'A')}, |Av0| = {sims['j']['av0']:.1f}",
        devices=sorted({chosen_i, chosen_ii}),
    )
    rep.save()


if __name__ == "__main__":
    main()
